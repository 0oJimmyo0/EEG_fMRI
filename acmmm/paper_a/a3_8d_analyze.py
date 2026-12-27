"""A3-8D analysis: U/C/NLL diagnostics, training results, controls, frozen A3-8B recalibration."""
from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import t as student_t

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"
STAGE8C = os.path.join(DATA, "paper_a-a3_8c")
STAGE = os.path.join(DATA, "paper_a-a3_8d")
QDIR = os.path.join(STAGE8C, "quartets")
PROTO = os.path.join(P, "A3_8D_FROZEN_PROTOCOL.json")
FREEZE = os.path.join(R, "A3_8D_FROZEN_PROTOCOL_RECEIPT.json")
TRAIN_RECEIPT = os.path.join(R, "A3_8D_TRAINING_RECEIPT.json")
AUDIT8C = os.path.join(R, "A3_8C_PREFLIGHT_AUDIT_RECEIPT.json")
ASSETS8B = os.path.join(R, "A3_8C_FROZEN_A3_8B_ASSETS_RECEIPT.json")
OUT = os.path.join(R, "A3_8D_ANALYSIS_RECEIPT.json")
SEEDS = [42, 1027, 3407, 67, 666]
ARMS = ["ADD2", "ADD7", "ADD7_BIN", "FUSE2", "FUSE7"]
SEVEN = ["ADD7", "ADD7_BIN", "FUSE7"]
INTERACTION = ["ADD7", "ADD7_BIN", "FUSE2", "FUSE7"]
ROLES = ["source_train", "source_select", "source_assess", "development_assess"]
VARIANTS = ["primary", "sentence", "intensity"]
CUES = ["same_speaker", "same_recording", "same_sentence", "same_intensity", "donor_reused"]
EPS = 1e-12
LOG2 = math.log(2.0)

if P not in sys.path:
    sys.path.insert(0, P)
import a3_8b_core as C8  # frozen architecture only


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def logcosh_np(x):
    ax = np.abs(x)
    return ax + np.log1p(np.exp(-2.0 * ax)) - LOG2


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def nll_rows(s, y):
    s = np.asarray(s, dtype=float); y = np.asarray(y, dtype=float)
    return np.logaddexp(0.0, s) - y * s


def wauroc(y, s, w):
    y = np.asarray(y, dtype=int); s = np.asarray(s, dtype=float); w = np.asarray(w, dtype=float)
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    Wp = w[pos].sum(); Wn = w[neg].sum()
    if Wp <= 0 or Wn <= 0:
        return float("nan")
    gt = (s[pos, None] > s[None, neg]).astype(float)
    eq = (s[pos, None] == s[None, neg]).astype(float)
    return float(np.sum(w[pos, None] * w[None, neg] * (gt + 0.5 * eq)) / (Wp * Wn))


def weighted_basic(y, p, w, qid=None):
    y = np.asarray(y, dtype=int); p = np.asarray(p, dtype=float); w = np.asarray(w, dtype=float)
    w = w / w.sum()
    pc = np.clip(p, EPS, 1 - EPS)
    nll = float(np.sum(w * (-(y * np.log(pc) + (1 - y) * np.log(1 - pc)))))
    pred = (p >= 0.5).astype(int)
    acc = float(np.sum(w * (pred == y)))
    pos = y == 1; neg = y == 0
    tpr = float(np.sum(w[pos] * (pred[pos] == 1)) / np.sum(w[pos])) if np.any(pos) else float("nan")
    tnr = float(np.sum(w[neg] * (pred[neg] == 0)) / np.sum(w[neg])) if np.any(neg) else float("nan")
    bal = float(0.5 * (tpr + tnr)) if not (math.isnan(tpr) or math.isnan(tnr)) else float("nan")
    out = {"nll": nll, "u": LOG2 - nll, "acc": acc, "balanced_acc": bal, "quartet_acc": acc,
           "auroc": wauroc(y, p, w), "brier": float(np.sum(w * (p - y) ** 2)),
           "n": int(len(y)), "n_positive": int(pos.sum()), "n_negative": int(neg.sum())}
    if qid is not None:
        qid = np.asarray(qid)
        exact = 0.0; Wq = 0.0
        for q in sorted(set(qid.tolist())):
            m = qid == q; wq = float(w[m].sum())
            exact += wq * (1.0 if np.all(pred[m] == y[m]) else 0.0); Wq += wq
        out["exact4"] = float(exact / Wq)
    return out


def prep_rows(rows):
    y = np.asarray([r["y_bin"] for r in rows], dtype=int)
    sp = np.asarray([r["speaker"] for r in rows])
    qid = np.asarray([r["quartet_index"] for r in rows], dtype=int)
    w = np.asarray([r["weight_speaker_equal"] for r in rows], dtype=float)
    w_neg = np.asarray([r["weight_neg_equal"] for r in rows], dtype=float)
    speakers = sorted(set(sp.tolist()))
    q_speakers = []
    qrows = {}
    for q in sorted(set(qid.tolist())):
        idx = np.where(qid == q)[0]
        assert [int(rows[i]["pair_position"]) for i in idx] == [0, 1, 2, 3]
        qrows[q] = idx
        q_speakers.append(rows[idx[0]]["speaker"])
    return {"y": y, "sp": sp, "qid": qid, "w": w, "w_neg": w_neg,
            "speakers": speakers, "qrows": qrows, "q_speakers": q_speakers}


def metrics_per_speaker(rowinfo, s_eff, logits=None, p_override=None):
    """Speaker-equal metrics from effective logit s_eff (or explicit probabilities p_override)."""
    y = rowinfo["y"]; sp = rowinfo["sp"]; qid = rowinfo["qid"]; w_all = rowinfo["w"]
    out = {}
    for speaker in rowinfo["speakers"]:
        m = sp == speaker
        w = w_all[m]; w = w / w.sum()
        sy = y[m]; ss = s_eff[m]; sq = qid[m]
        p = sigmoid(ss) if p_override is None else np.asarray(p_override, dtype=float)[m]
        basic = weighted_basic(sy, p, w, sq)
        # direct NLL and U from effective logits; if p_override None use logistic loss
        if p_override is None:
            nll_direct = float(np.sum(w * nll_rows(ss, sy)))
            u_direct = LOG2 - nll_direct
        else:
            nll_direct = basic["nll"]; u_direct = LOG2 - nll_direct
        basic["nll"] = nll_direct; basic["u"] = u_direct
        # quartet-level structure
        qlist = sorted(set(sq.tolist()))
        qw = []
        cb, cclass, bvals, mvals, strict = [], [], [], [], []
        for q in qlist:
            idx = np.where(sq == q)[0]
            # find positive/negative columns (fixed normal 1,2 pos; 0,3 neg; generic)
            pos_idx = idx[sy[idx] == 1]; neg_idx = idx[sy[idx] == 0]
            if len(pos_idx) == 2 and len(neg_idx) == 2 and p_override is None:
                sp_pos = ss[pos_idx]; sp_neg = ss[neg_idx]
                Cq = float(np.sum(sp_pos) - np.sum(sp_neg))
                cb.append(Cq)
                bvals.append(Cq / 8.0)
                mvals.append(float(np.mean(logcosh_np(ss[idx] / 2.0))))
                strict.append(1.0 if np.min(sp_pos) > np.max(sp_neg) else 0.0)
                wq = float(np.sum(w[sq == q]))
                qw.append(wq)
            else:
                wq = float(np.sum(w[sq == q]))
                cb.append(0.0); bvals.append(0.0); mvals.append(0.0); strict.append(0.0); qw.append(wq)
        qw = np.asarray(qw, dtype=float); qw = qw / qw.sum()
        basic["strict_rank"] = float(np.sum(qw * np.asarray(strict)))
        basic["c_bin"] = float(np.sum(qw * np.asarray(cb)))
        basic["B"] = float(np.sum(qw * np.asarray(bvals)))
        basic["M"] = float(np.sum(qw * np.asarray(mvals)))
        basic["mean_abs_s"] = float(np.sum(w * np.abs(ss)))
        basic["rms_s"] = float(math.sqrt(float(np.sum(w * ss * ss))))
        # identity check per speaker from direct nll vs formula
        if p_override is None:
            id_err = 0.0
            for q in qlist:
                idx = np.where(sq == q)[0]
                if len(idx) == 4:
                    vals = ss[idx]; yy = sy[idx]
                    Cq = float(np.sum(vals[yy == 1]) - np.sum(vals[yy == 0]))
                    nll_q_direct = float(np.mean(nll_rows(vals, yy)))
                    nll_q_formula = LOG2 - Cq / 8.0 + float(np.mean(logcosh_np(vals / 2.0)))
                    id_err = max(id_err, abs(nll_q_direct - nll_q_formula))
            basic["identity_maxerr"] = float(id_err)
        out[speaker] = basic
    return out


def aggregate(per_seed_speaker, metric, null=0.0, m_bonf=None, one_sided=False, margin=None):
    speakers = sorted(per_seed_speaker[SEEDS[0]].keys())
    vals = [float(np.mean([per_seed_speaker[s][sp][metric] for s in SEEDS])) for sp in speakers]
    a = np.asarray(vals, dtype=float); n = len(a); df = n - 1
    mean = float(a.mean()); sd = float(a.std(ddof=1)); se = sd / math.sqrt(n)
    if se > 0:
        tstat = (mean - null) / se
        p_two = float(2.0 * student_t.sf(abs(tstat), df=df))
        crit = float(student_t.ppf(0.975, df=df))
        ci = [mean - crit * se, mean + crit * se]
        p_dir = float(student_t.sf(tstat, df=df)) if one_sided else p_two
        if one_sided and m_bonf is not None:
            p_dir_b = min(1.0, m_bonf * p_dir)
            lower_b = mean - float(student_t.ppf(1.0 - 0.05 / m_bonf, df=df)) * se
            upper_b = mean + float(student_t.ppf(1.0 - 0.05 / m_bonf, df=df)) * se
        else:
            p_dir_b = None; lower_b = None; upper_b = None
    else:
        tstat = 0.0 if mean == null else math.copysign(float("inf"), mean - null)
        p_two = 1.0 if mean == null else 0.0
        p_dir = p_two; ci = [mean, mean]; p_dir_b = None; lower_b = None; upper_b = None
    res = {"mean": mean, "sd": sd, "se": se, "df": int(df), "null": float(null), "t": tstat,
           "p_two": p_two, "ci95": ci, "per_speaker_means": vals}
    if m_bonf is not None:
        res["m_bonf"] = int(m_bonf)
        res["p_bonf"] = min(1.0, m_bonf * p_two)
    if one_sided:
        res["p_dir"] = p_dir
        if p_dir_b is not None:
            res["p_dir_bonf"] = p_dir_b
            res["one_sided_bonf_ci"] = [lower_b, upper_b]
    return res


def add_primary_decision(agg_u, margin=0.01):
    if agg_u["p_dir_bonf"] < 0.05 and agg_u["mean"] >= margin:
        dec = "SUPPORTED_MEANINGFUL_U"
    elif agg_u["p_dir_bonf"] < 0.05 and 0.0 < agg_u["mean"] < margin:
        dec = "DETECTED_BELOW_MEANINGFUL_MARGIN"
    else:
        dec = "NOT_SUPPORTED"
    return dec


class FeatureStore:
    def __init__(self):
        raw = {}
        for role in ROLES:
            raw[role] = {
                "audio": np.load(os.path.join(DATA, f"paper_a-a1e1a/features/features_v1/audio/{role}_features.npy")).astype(np.float32),
                "video": np.load(os.path.join(DATA, f"paper_a-a1e1a/features/features_v1/video/{role}_features.npy")).astype(np.float32)}
        tr = raw["source_train"]
        mu_a = tr["audio"].mean(0, keepdims=True); sd_a = np.maximum(tr["audio"].std(0, keepdims=True), 1e-6)
        mu_v = tr["video"].mean(0, keepdims=True); sd_v = np.maximum(tr["video"].std(0, keepdims=True), 1e-6)
        self.data = {}
        for role in ROLES:
            self.data[role] = {
                "audio": ((raw[role]["audio"] - mu_a) / sd_a).astype(np.float32),
                "video": ((raw[role]["video"] - mu_v) / sd_v).astype(np.float32)}

    def tensors(self, rows):
        vidx = np.asarray([r["video_feature_index"] for r in rows], dtype=int)
        aidx = np.asarray([r["audio_feature_index"] for r in rows], dtype=int)
        role = rows[0]["role"]
        return (torch.as_tensor(self.data[role]["video"][vidx], dtype=torch.float32),
                torch.as_tensor(self.data[role]["audio"][aidx], dtype=torch.float32))


def binary_score_from_logits(arm, logits):
    if logits.shape[1] == 2:
        return logits[:, 1] - logits[:, 0]
    return logits[:, 6] - np.logaddexp.reduce(logits[:, :6], axis=1)


def forward_selected(store, rows, entry, zero_video=False, zero_audio=False):
    arm = entry["arm"]
    model = C8.ArmModel(arm)
    state = torch.load(os.path.join(DATA, entry["model_relative"]), map_location="cpu")
    model.load_state_dict(state); model.eval()
    xv, xa = store.tensors(rows)
    if zero_video:
        xv = torch.zeros_like(xv)
    if zero_audio:
        xa = torch.zeros_like(xa)
    with torch.no_grad():
        z = model(xv, xa).numpy().astype(np.float64)
    return z, binary_score_from_logits(arm, z)


def forward_frozen8b(store, rows, asset_entry):
    arm = asset_entry["arm"]
    model = C8.ArmModel(arm)
    model.load_state_dict(torch.load(os.path.join(DATA, asset_entry["checkpoint_relative"]), map_location="cpu")); model.eval()
    xv, xa = store.tensors(rows)
    with torch.no_grad():
        z = model(xv, xa).numpy().astype(np.float64)
    return z, binary_score_from_logits(arm, z)


def class_contrast_stats(rowinfo, logits):
    """Return max abs class contrast over quartets and speaker-equal per-class mean."""
    K = logits.shape[1]
    qvals = []
    for q in sorted(rowinfo["qrows"]):
        idx = rowinfo["qrows"][q]
        lq = logits[idx]
        # columns 0 diag y0, 1 off y1, 2 off y1, 3 diag y0
        ck = lq[1] + lq[2] - lq[0] - lq[3]
        qvals.append(ck)
    qvals = np.asarray(qvals, dtype=float)
    maxabs = float(np.max(np.abs(qvals))) if len(qvals) else 0.0
    speaker_means = []
    for speaker in rowinfo["speakers"]:
        qidx = [i for i, q in enumerate(sorted(rowinfo["qrows"])) if rowinfo["q_speakers"][q] == speaker] if False else None
        # q list sorted; map
    qs = sorted(rowinfo["qrows"])
    for speaker in rowinfo["speakers"]:
        idx = [i for i, q in enumerate(qs) if rowinfo["q_speakers"][q] == speaker]
        speaker_means.append(np.mean(qvals[idx], axis=0))
    return {"max_abs_class_mixed_contrast": maxabs,
            "speaker_mean_class_contrast": np.mean(speaker_means, axis=0).tolist()}


def main():
    t0 = time.time(); torch.set_num_threads(4)
    fr = json.load(open(FREEZE)); proto = json.load(open(PROTO))
    tr = json.load(open(TRAIN_RECEIPT)); audit = json.load(open(AUDIT8C)); assets = json.load(open(ASSETS8B))
    assert sha_file(PROTO) == fr["protocol_sha256"]
    assert tr["status"] == "A3_8D_TRAINING_VERIFIED" and tr["protocol_sha256"] == sha_file(PROTO)
    # verify selected model hashes
    for key, ent in tr["selected"].items():
        arm = ent["arm"]; seed = ent["seed"]
        meta = json.load(open(os.path.join(STAGE, "selected", f"seed{seed}_{arm}.json")))
        assert meta["model_sha256"] == ent["model_sha256"]
        assert sha_file(os.path.join(DATA, meta["model_relative"])) == ent["model_sha256"]
    store = FeatureStore()
    manifests = {}
    for role in ROLES:
        for variant in VARIANTS:
            manifests[(role, variant)] = json.load(open(os.path.join(QDIR, f"{role}_{variant}.json")))["rows"]
    rowinfo = {}
    for role in ROLES:
        for variant in VARIANTS:
            rowinfo[(role, variant)] = prep_rows(manifests[(role, variant)])

    # ---- training optimization diagnostics from selected/primary predictions ----
    diag = {a: {"selected_epochs": [], "selected_lrs": [], "n_epochs_run": [], "selected_val_nll": [],
                "train_U": [], "select_U": [], "assess_U": [], "dev_U": []} for a in ARMS}
    identity_max = 0.0; add2_additive_max = -float("inf"); add2_violations = 0
    selected_meta = {}
    for arm in ARMS:
        for seed in SEEDS:
            ent = tr["selected"][f"seed{seed}_{arm}"]
            meta = json.load(open(os.path.join(STAGE, "selected", f"seed{seed}_{arm}.json")))
            selected_meta[(arm, seed)] = meta
            cand = json.load(open(os.path.join(STAGE, "candidates", f"seed{seed}_{arm}_lr{str(meta['selected_lr']).replace('.', 'p')}.json")))
            diag[arm]["selected_epochs"].append(meta["selected_epoch"])
            diag[arm]["selected_lrs"].append(meta["selected_lr"])
            diag[arm]["n_epochs_run"].append(cand["n_epochs_run"])
            diag[arm]["selected_val_nll"].append(meta["selected_val_nll"])
            # selected npz U per role (raw speaker-equal, for primary)
            npz = np.load(os.path.join(DATA, meta["selected_npz_relative"]))
            for role in ROLES:
                ri = rowinfo[(role, "primary")]
                ri_local = ri
                s = npz[f"s_{role}"].astype(np.float64)
                # role arrays use same row order as manifest, weights same manifest speaker weights
                per = metrics_per_speaker(ri_local, s)
                # average over speakers equally
                U = float(np.mean([per[sp]["u"] for sp in ri_local["speakers"]]))
                diag[arm][f"{'select' if role=='source_select' else 'assess' if role=='source_assess' else 'dev' if role=='development_assess' else 'train'}_U"].append(U)
                if arm == "ADD2":
                    for sp in ri_local["speakers"]:
                        add2_additive_max = max(add2_additive_max, per[sp]["u"])
                        if per[sp]["u"] > 1e-5:
                            add2_violations += 1
                identity_max = max(identity_max, max(per[sp]["identity_maxerr"] for sp in ri_local["speakers"]))
    for arm in ARMS:
        d = diag[arm]
        d["selected_epoch_mean"] = float(np.mean(d["selected_epochs"]))
        d["selected_epoch_range"] = [int(min(d["selected_epochs"])), int(max(d["selected_epochs"]))]
        d["selected_lr_counts"] = {str(k): int(v) for k, v in collections.Counter(d["selected_lrs"]).items()}
        d["n_epochs_run_range"] = [int(min(d["n_epochs_run"])), int(max(d["n_epochs_run"]))]
        d["selected_val_nll_mean"] = float(np.mean(d["selected_val_nll"]))
        for rolekey in ("train_U", "select_U", "assess_U", "dev_U"):
            d[f"{rolekey}_mean"] = float(np.mean(d[rolekey]))
        d["select_minus_train_U_gap"] = d["select_U_mean"] - d["train_U_mean"]
    diag["ADD2_additive_U_max"] = float(add2_additive_max)
    diag["ADD2_additive_U_violations"] = int(add2_violations)
    diag["max_identity_error"] = float(identity_max)

    # ---- new A3-8D arm primary/variant metrics ----
    results = {"arms": {}, "arm_contrasts": {}, "controls": {}, "frozen_a3_8b_controls": {}, "diagnostics": diag}
    class_contrast_summary = {}
    identity_dev_max = 0.0
    for arm in ARMS:
        results["arms"][arm] = {"variants": {}}
        for variant in VARIANTS:
            rows = manifests[("development_assess", variant)]
            ri = rowinfo[("development_assess", variant)]
            raw_seed = {s: {} for s in SEEDS}; cal_seed = {s: {} for s in SEEDS}
            hard_seed = {s: {} for s in SEEDS}; lin_seed = {s: {} for s in SEEDS}; lincal_seed = {s: {} for s in SEEDS}
            ck_vals = []
            for seed in SEEDS:
                meta = selected_meta[(arm, seed)]
                T = float(meta["temperature"]); Tlin = meta.get("T_lin")
                z, s = forward_selected(store, rows, {"arm": arm, "model_relative": meta["model_relative"]})
                per_raw = metrics_per_speaker(ri, s)
                per_cal = metrics_per_speaker(ri, s / T)
                raw_seed[seed] = per_raw; cal_seed[seed] = per_cal
                identity_dev_max = max(identity_dev_max, max(per_raw[sp]["identity_maxerr"] for sp in ri["speakers"]))
                if arm in SEVEN:
                    hard = (np.argmax(z, axis=1) == 6).astype(float)
                    hard_seed[seed] = metrics_per_speaker(ri, np.zeros(len(rows)), p_override=hard)
                    s_lin = z[:, 6] - np.mean(z[:, :6], axis=1)
                    lin_seed[seed] = metrics_per_speaker(ri, s_lin)
                    if Tlin is not None:
                        lincal_seed[seed] = metrics_per_speaker(ri, s_lin / float(Tlin))
                cc = class_contrast_stats(ri, z)
                ck_vals.append((cc["max_abs_class_mixed_contrast"], cc["speaker_mean_class_contrast"]))
            # aggregate
            var_block = {"n_quartets": len(rows) // 4, "n_rows": len(rows), "n_speakers": len(ri["speakers"]),
                         "raw": {}, "calibrated": {}, "class_contrast": {}, "weight_sensitivity": {}}
            metric_list = ["nll", "u", "auroc", "balanced_acc", "acc", "quartet_acc", "exact4", "strict_rank",
                           "c_bin", "B", "M", "mean_abs_s", "rms_s"]
            for phase, per_seed in (("raw", raw_seed), ("calibrated", cal_seed)):
                for met in metric_list:
                    null = 0.0 if met in ("u", "c_bin") else (LOG2 if met == "nll" else .5)
                    m_bonf = 4 if (variant == "primary" and phase == "raw" and met == "u" and arm in INTERACTION) else None
                    if met == "u" and variant == "primary" and phase == "raw":
                        agg = aggregate(per_seed, met, null=0.0, m_bonf=4 if arm in INTERACTION else None, one_sided=True)
                        if arm in INTERACTION:
                            agg["margin"] = 0.01
                            agg["decision"] = add_primary_decision(agg)
                        else:
                            agg["note"] = "ADD2 additive non-interaction control; theoretical U<=0"
                    elif met in ("u", "c_bin"):
                        agg = aggregate(per_seed, met, null=0.0)
                    elif met == "nll":
                        agg = aggregate(per_seed, met, null=LOG2)
                    else:
                        agg = aggregate(per_seed, met, null=0.5)
                    if met == "c_bin" and variant == "primary":
                        agg["p_bonf"] = min(1.0, 5 * agg["p_two"])
                        agg["decision"] = "NONZERO_C_BIN" if agg["p_bonf"] < 0.05 else "NOT_DETECTED"
                    var_block[phase][met] = agg
            # class contrast aggregation maxabs & mean vector
            maxabs = max(v[0] for v in ck_vals)
            meanvec = np.mean([v[1] for v in ck_vals], axis=0).tolist()
            var_block["class_contrast"] = {"max_abs_class_mixed_contrast": maxabs,
                                           "speaker_mean_class_contrast": meanvec,
                                           "additive_zero_expected": arm in ("ADD2", "ADD7", "ADD7_BIN"),
                                           "additive_zero_observed": bool(maxabs <= 1e-5)}
            if arm in SEVEN:
                var_block["hard_argmax"] = {met: aggregate(hard_seed, met, null=.5)
                                            for met in ("acc", "balanced_acc", "quartet_acc", "exact4")}
                var_block["linear_collapse_raw"] = {met: aggregate(lin_seed, met, null=0.0 if met == "u" else (LOG2 if met == "nll" else .5))
                                                    for met in ("nll", "u", "auroc", "balanced_acc", "acc", "quartet_acc", "exact4", "strict_rank", "c_bin", "B", "M")}
                if variant == "primary" and arm in ("ADD7", "FUSE7"):
                    var_block["linear_collapse_calibrated"] = {met: aggregate(lincal_seed, met, null=0.0 if met == "u" else (LOG2 if met == "nll" else .5))
                                                               for met in ("nll", "u", "auroc", "balanced_acc", "exact4", "strict_rank")}
            # weight sensitivity (primary only needed, compute all variants cheaply? compute primary only)
            if variant == "primary":
                ws_seed = {s: {} for s in SEEDS}
                for seed in SEEDS:
                    meta = selected_meta[(arm, seed)]
                    z, s = forward_selected(store, rows, {"arm": arm, "model_relative": meta["model_relative"]})
                    # speaker-renormalized negative-emotion-equal weights
                    sp_all = ri["sp"]; wneg = ri["w_neg"]
                    ri2 = dict(ri); ri2["w"] = np.zeros_like(ri["w"])
                    for speaker in ri["speakers"]:
                        m = sp_all == speaker
                        ri2["w"][m] = wneg[m] / wneg[m].sum() * (1.0 / len(ri["speakers"]))
                    ws_seed[seed] = metrics_per_speaker(ri2, s)
                var_block["weight_sensitivity"] = {
                    met: aggregate(ws_seed, met, null=0.0 if met in ("u", "c_bin") else (LOG2 if met == "nll" else .5))
                    for met in ("nll", "u", "auroc", "balanced_acc", "acc", "exact4", "strict_rank", "c_bin", "B", "M")}
            results["arms"][arm]["variants"][variant] = var_block
    # verify primary identity and ADD2 max
    results["diagnostics"]["max_identity_error_dev"] = float(identity_dev_max)
    results["diagnostics"]["max_identity_error_all"] = float(max(identity_max, identity_dev_max))

    # ---- arm contrasts all 10 pairs on primary raw/calibrated U ----
    ri = rowinfo[("development_assess", "primary")]
    # build per-arm per-seed speaker U cache
    Ucache = {"raw": {}, "calibrated": {}}
    for arm in ARMS:
        for phase in ("raw", "calibrated"):
            Ucache[phase][arm] = {s: {} for s in SEEDS}
            rows = manifests[("development_assess", "primary")]
            for seed in SEEDS:
                meta = selected_meta[(arm, seed)]
                z, s = forward_selected(store, rows, {"arm": arm, "model_relative": meta["model_relative"]})
                T = float(meta["temperature"])
                seff = s if phase == "raw" else s / T
                per = metrics_per_speaker(ri, seff)
                Ucache[phase][arm][seed] = {sp: per[sp] for sp in ri["speakers"]}
    contrasts = {"raw": {}, "calibrated": {}}
    for phase in ("raw", "calibrated"):
        for i in range(len(ARMS)):
            for j in range(i + 1, len(ARMS)):
                a, b = ARMS[i], ARMS[j]
                diff_per = {s: {sp: {"diff": Ucache[phase][a][s][sp]["u"] - Ucache[phase][b][s][sp]["u"]} for sp in ri["speakers"]} for s in SEEDS}
                agg = aggregate(diff_per, "diff", null=0.0, m_bonf=10)
                agg["decision"] = "DIFFERS_BONF" if agg["p_bonf"] < 0.05 else "NOT_DETECTED"
                contrasts[phase][f"{a}_minus_{b}"] = agg
    results["arm_contrasts"] = contrasts

    # ---- controls: metadata, chance, orientation null, unimodal ablations ----
    lookup = audit["details"]["metadata_predictor_lookup_source_train_laplace1"]
    controls = {"metadata": {}, "chance": {}, "orientation_null": {}, "unimodal_ablation": {}}
    # metadata on all dev variants
    for variant in VARIANTS:
        rows = manifests[("development_assess", variant)]
        ri_v = rowinfo[("development_assess", variant)]
        y = ri_v["y"]; w = ri_v["w"]; qid = ri_v["qid"]
        counts_a = collections.Counter(r["A_clip"] for r in rows)
        cues = {"same_speaker": np.asarray([r["same_speaker"] for r in rows]),
                "same_recording": np.asarray([r["same_recording"] for r in rows]),
                "same_sentence": np.asarray([r["same_sentence"] for r in rows]),
                "same_intensity": np.asarray([r["same_intensity"] for r in rows]),
                "donor_reused": np.asarray([int(counts_a[r["A_clip"]] > 1) for r in rows])}
        md = {}
        for cue in CUES:
            p = np.asarray([lookup[cue][str(int(v))]["prob"] for v in cues[cue]])
            md[cue] = weighted_basic(y, p, w, qid)
            md[cue]["u"] = LOG2 - md[cue]["nll"]
        p_comb = np.mean([np.asarray([lookup[cue][str(int(v))]["prob"] for v in cues[cue]]) for cue in CUES], axis=0)
        md["combined_equal_weight"] = weighted_basic(y, p_comb, w, qid)
        md["combined_equal_weight"]["u"] = LOG2 - md["combined_equal_weight"]["nll"]
        p_leak = 1.0 - np.asarray([r["video_emotion"] == r["audio_emotion"] for r in rows], dtype=float)
        md["target_leakage_emotion_token_match"] = weighted_basic(y, p_leak, w, qid)
        md["target_leakage_emotion_token_match"]["u"] = LOG2 - md["target_leakage_emotion_token_match"]["nll"]
        controls["metadata"][variant] = md
    controls["chance"] = {"nll": LOG2, "u": 0.0, "auroc": .5, "balanced_acc": .5,
                          "quartet_acc": .5, "exact4_random_independent_reference": 1 / 16,
                          "strict_rank_constant_reference": 0.0, "strict_rank_iid_continuous_reference": 1 / 6,
                          "note": "constant p=0.5 has NLL=ln2,U=0; strict rank iid continuous reference 1/6; additive strict rank impossible 0"}
    # unimodal ablations primary dev
    for arm in ARMS:
        abl = {}
        for abl_name, zv, za in (("video_only", False, True), ("audio_only", True, False)):
            seed_per = {s: {} for s in SEEDS}
            for seed in SEEDS:
                meta = selected_meta[(arm, seed)]
                z, s = forward_selected(store, manifests[("development_assess", "primary")],
                                        {"arm": arm, "model_relative": meta["model_relative"]},
                                        zero_video=zv, zero_audio=za)
                seed_per[seed] = metrics_per_speaker(ri, s)
            abl[abl_name] = {met: aggregate(seed_per, met, null=0.0 if met in ("u", "c_bin") else (LOG2 if met == "nll" else .5))
                             for met in ("nll", "u", "auroc", "balanced_acc", "acc", "exact4", "strict_rank", "c_bin")}
        controls["unimodal_ablation"][arm] = abl
    # orientation randomized negative control
    rows = manifests[("development_assess", "primary")]
    ri = rowinfo[("development_assess", "primary")]
    y = ri["y"]; sp = ri["sp"]; qid = ri["qid"]; w = ri["w"]
    nq = len(rows) // 4
    flip_masks = {r: np.random.default_rng(r + 800000).integers(0, 2, size=nq) for r in SEEDS}
    # precompute model primary scores
    scores_primary = {}
    for arm in ARMS:
        for seed in SEEDS:
            meta = selected_meta[(arm, seed)]
            z, s = forward_selected(store, rows, {"arm": arm, "model_relative": meta["model_relative"]})
            scores_primary[(arm, seed)] = s
    for arm in ARMS:
        # for each orientation r and model seed s, compute speaker metrics under y' and average all 25 combos per speaker
        combo_per_speaker = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in SEEDS:
            flip = flip_masks[r]
            yprime = y.copy()
            for q in range(nq):
                if flip[q]:
                    idx = np.where(qid == q)[0]
                    yprime[idx] = 1 - yprime[idx]
            # build rowinfo copy with yprime; metrics_per_speaker uses labels to choose pos/neg columns; good
            ri_y = dict(ri); ri_y["y"] = yprime
            for seed in SEEDS:
                s = scores_primary[(arm, seed)]
                per = metrics_per_speaker(ri_y, s)
                for speaker in ri["speakers"]:
                    for met in ("nll", "u", "auroc", "balanced_acc", "acc", "exact4", "strict_rank", "c_bin", "B", "M"):
                        combo_per_speaker[speaker][met].append(per[speaker][met])
        # now seed_per with each seed holding same speaker mean over combos
        orient_seed = {}
        for seed in SEEDS:
            orient_seed[seed] = {speaker: {met: float(np.mean(combo_per_speaker[speaker][met])) for met in ("nll", "u", "auroc", "balanced_acc", "acc", "exact4", "strict_rank", "c_bin", "B", "M")}
                                 for speaker in ri["speakers"]}
        controls["orientation_null"][arm] = {met: aggregate(orient_seed, met, null=0.0 if met in ("u", "c_bin") else (LOG2 if met == "nll" else .5))
                                             for met in ("nll", "u", "auroc", "balanced_acc", "acc", "exact4", "strict_rank", "c_bin", "B", "M")}
    results["controls"] = controls

    # ---- frozen A3-8B checkpoint recalibration controls ----
    # pi original source_assess prevalence from cached protocol-R manifest
    orig_rows = [r for r in json.load(open(os.path.join(DATA, "paper_a-a1e0r2/role_dataset/protocol_r_role_manifest_private_v1.json")))["rows"]
                 if r["role"] == "source_assess"]
    pi_orig_assess = float(np.mean([1.0 if int(r["label"]) == 6 else 0.0 for r in orig_rows]))
    ri_assess = rowinfo[("source_assess", "primary")]
    pi_q_assess = float(np.sum(ri_assess["w"] * (ri_assess["y"] == 1)) / np.sum(ri_assess["w"]))
    logit = lambda p: math.log(p / (1.0 - p))
    delta_prior = logit(pi_q_assess) - logit(pi_orig_assess)
    assess_rows = manifests[("source_assess", "primary")]
    dev_rows = manifests[("development_assess", "primary")]
    frozen = {"prior_prevalence": {"pi_original_source_assess": pi_orig_assess, "pi_quartet_source_assess": pi_q_assess,
                                   "delta_prior_logit": delta_prior},
              "arms": {}, "methods": ["raw_uncalibrated", "original_calibration", "prior_odds_correction", "intercept_only", "temperature_plus_intercept"]}
    for arm in ARMS:
        frozen["arms"][arm] = {"methods": {}, "fits": {}}
        # collect per-method per-seed metrics on dev
        method_metric = {m: {s: {} for s in SEEDS} for m in frozen["methods"]}
        for seed in SEEDS:
            e = assets["entries"][f"seed{seed}_{arm}"]
            z_a, s_a = forward_frozen8b(store, assess_rows, e)
            z_d, s_d = forward_frozen8b(store, dev_rows, e)
            T0 = float(e["temperature_T"])
            # fit intercept-only and temp+intercept on source_assess weighted unclipped logistic NLL
            ya = ri_assess["y"]; wa = ri_assess["w"]; wa = wa / wa.sum()

            def obj_intercept(b):
                zz = s_a / T0 + float(b)
                return float(np.sum(wa * nll_rows(zz, ya)))

            res_i = minimize_scalar(obj_intercept, bounds=(-50.0, 50.0), method="bounded", options={"xatol": 1e-12})
            b_i = float(res_i.x)

            def obj_ti(params):
                logT, b = float(params[0]), float(params[1])
                T = math.exp(logT)
                zz = s_a / T + b
                return float(np.sum(wa * nll_rows(zz, ya)))

            res_ti = minimize(obj_ti, x0=np.array([math.log(T0), 0.0]), method="L-BFGS-B",
                              bounds=[(-2.0, 3.0), (-50.0, 50.0)],
                              options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 1000})
            T_ti = float(math.exp(float(res_ti.x[0]))); b_ti = float(res_ti.x[1])
            frozen["arms"][arm]["fits"][str(seed)] = {
                "original_T": T0, "intercept_only_b": b_i, "intercept_success": bool(res_i.success),
                "intercept_assess_nll": float(res_i.fun),
                "temperature_intercept_T": T_ti, "temperature_intercept_b": b_ti,
                "temperature_intercept_success": bool(res_ti.success),
                "temperature_intercept_assess_nll": float(res_ti.fun)}
            transforms = {
                "raw_uncalibrated": s_d,
                "original_calibration": s_d / T0,
                "prior_odds_correction": s_d / T0 + delta_prior,
                "intercept_only": s_d / T0 + b_i,
                "temperature_plus_intercept": s_d / T_ti + b_ti,
            }
            for m in frozen["methods"]:
                method_metric[m][seed] = metrics_per_speaker(rowinfo[("development_assess", "primary")], transforms[m])
        for m in frozen["methods"]:
            frozen["arms"][arm]["methods"][m] = {
                met: aggregate(method_metric[m], met, null=0.0 if met in ("u", "c_bin") else (LOG2 if met == "nll" else .5))
                for met in ("nll", "u", "auroc", "balanced_acc", "acc", "exact4", "strict_rank", "c_bin", "B", "M")}
        # paired differences between calibration methods per speaker
        deltas = {}
        for da, db in (("prior_odds_correction", "original_calibration"),
                       ("intercept_only", "prior_odds_correction"),
                       ("temperature_plus_intercept", "original_calibration")):
            diffs = {s: {sp: {"diff": method_metric[da][s][sp]["nll"] - method_metric[db][s][sp]["nll"]} for sp in rowinfo[("development_assess", "primary")]["speakers"]} for s in SEEDS}
            agg = aggregate(diffs, "diff", null=0.0)
            diffs_u = {s: {sp: {"diff": method_metric[da][s][sp]["u"] - method_metric[db][s][sp]["u"]} for sp in rowinfo[("development_assess", "primary")]["speakers"]} for s in SEEDS}
            aggu = aggregate(diffs_u, "diff", null=0.0)
            deltas[f"{da}_minus_{db}"] = {"nll_diff": agg, "u_diff": aggu}
        frozen["arms"][arm]["paired_method_deltas"] = deltas
    results["frozen_a3_8b_controls"] = frozen
    # rank invariance check across methods per seed/arm (AUROC exact tolerance)
    rank_ok = True; max_rank_diff = 0.0
    for arm in ARMS:
        for m in frozen["methods"]:
            nll_m = frozen["arms"][arm]["methods"][m]
            ref = frozen["arms"][arm]["methods"]["original_calibration"]
            for met in ("auroc", "strict_rank"):
                max_rank_diff = max(max_rank_diff, abs(nll_m[met]["mean"] - ref[met]["mean"]))
                if abs(nll_m[met]["mean"] - ref[met]["mean"]) > 1e-8:
                    rank_ok = False
    frozen["ranking_invariance_observed"] = bool(rank_ok)
    frozen["ranking_max_abs_delta_across_methods"] = float(max_rank_diff)

    status = "A3_8D_ANALYSIS_VERIFIED"
    receipt = {"schema_version": "paper_a_a3_8d_analysis_v1", "status": status,
               "protocol_sha256": sha_file(PROTO), "training_receipt_sha256": sha_file(TRAIN_RECEIPT),
               "arms": ARMS, "seeds": SEEDS, "variants": VARIANTS,
               "results": results, "elapsed_s": time.time() - t0}
    json.dump(receipt, open(OUT, "w"), indent=2, sort_keys=True, default=str)
    print(json.dumps({"status": status,
                      "primary_U": {a: round(results["arms"][a]["variants"]["primary"]["raw"]["u"]["mean"], 4) for a in ARMS},
                      "primary_decisions": {a: results["arms"][a]["variants"]["primary"]["raw"]["u"].get("decision", "baseline") for a in ARMS},
                      "max_identity_error": results["diagnostics"]["max_identity_error_all"],
                      "orientation_null_U": {a: round(controls["orientation_null"][a]["u"]["mean"], 4) for a in ARMS},
                      "elapsed_s": receipt["elapsed_s"]}, indent=2))


if __name__ == "__main__":
    main()
