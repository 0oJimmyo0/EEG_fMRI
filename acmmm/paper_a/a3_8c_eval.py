"""A3-8C evaluation of frozen A3-8B checkpoints on matched quartets and controls.

No training, no checkpoint selection, no new data. Reads the frozen protocol
and manifests only; writes an analysis receipt and private prediction arrays.
"""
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
from scipy.stats import t as student_t
from scipy.special import expit

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"
STAGE = os.path.join(DATA, "paper_a-a3_8c")
QDIR = os.path.join(STAGE, "quartets")
RESDIR = os.path.join(STAGE, "results")
PROTO = os.path.join(P, "A3_8C_FROZEN_PROTOCOL.json")
FREEZE = os.path.join(R, "A3_8C_FROZEN_PROTOCOL_RECEIPT.json")
ASSETS = os.path.join(R, "A3_8C_FROZEN_A3_8B_ASSETS_RECEIPT.json")
AUDIT = os.path.join(R, "A3_8C_PREFLIGHT_AUDIT_RECEIPT.json")
OUT = os.path.join(R, "A3_8C_ANALYSIS_RECEIPT.json")
SEEDS = [42, 1027, 3407, 67, 666]
ARMS = ["ADD2", "ADD7", "ADD7_BIN", "FUSE2", "FUSE7"]
SEVEN = ["ADD7", "ADD7_BIN", "FUSE7"]
ROLES = ["source_train", "source_select", "source_assess", "development_assess"]
VARIANTS = ["primary", "sentence", "intensity"]
CUES = ["same_speaker", "same_recording", "same_sentence", "same_intensity", "donor_reused"]
NLL_EPS = 1e-12
MARGIN = 0.01

if P not in sys.path:
    sys.path.insert(0, P)
import a3_8b_core as C8  # architecture definitions frozen in A3-8B


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def weighted_auroc(y, s, w):
    y = np.asarray(y, dtype=int); s = np.asarray(s, dtype=float); w = np.asarray(w, dtype=float)
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    Wp = float(w[pos].sum()); Wn = float(w[neg].sum())
    if Wp <= 0 or Wn <= 0:
        return float("nan")
    gt = (s[pos, None] > s[None, neg]).astype(float)
    eq = (s[pos, None] == s[None, neg]).astype(float)
    num = float(np.sum(w[pos, None] * w[None, neg] * (gt + 0.5 * eq)))
    return num / (Wp * Wn)


def weighted_metrics(y, p, w, qid=None):
    y = np.asarray(y, dtype=int); p = np.asarray(p, dtype=float); w = np.asarray(w, dtype=float)
    w = w / w.sum()
    pc = np.clip(p, NLL_EPS, 1.0 - NLL_EPS)
    nll = float(np.sum(w * (-(y * np.log(pc) + (1 - y) * np.log(1 - pc)))))
    pred = (p >= 0.5).astype(int)
    acc = float(np.sum(w * (pred == y)))
    pos = y == 1; neg = y == 0
    tpr = float(np.sum(w[pos] * (pred[pos] == 1)) / np.sum(w[pos])) if np.any(pos) else float("nan")
    tnr = float(np.sum(w[neg] * (pred[neg] == 0)) / np.sum(w[neg])) if np.any(neg) else float("nan")
    bal = float(0.5 * (tpr + tnr)) if not (math.isnan(tpr) or math.isnan(tnr)) else float("nan")
    auroc = weighted_auroc(y, p, w)
    brier = float(np.sum(w * (p - y) ** 2))
    out = {"nll": nll, "acc": acc, "balanced_acc": bal, "auroc": auroc, "brier": brier,
           "quartet_acc": acc, "tpr": tpr, "tnr": tnr, "n": int(len(y)),
           "n_positive": int(pos.sum()), "n_negative": int(neg.sum())}
    if qid is not None:
        qid = np.asarray(qid)
        qs = sorted(set(qid.tolist()))
        exact = 0.0; Wq = 0.0
        for q in qs:
            m = qid == q
            correct = bool(np.all(pred[m] == y[m]))
            wq = float(w[m].sum())
            exact += wq * (1.0 if correct else 0.0); Wq += wq
        out["quartet_exact_acc"] = float(exact / Wq) if Wq > 0 else float("nan")
    return out


def aggregate_seed_speaker(per_seed_speaker, metric, null_value, m_bonf=None):
    seeds_speakers = []
    for seed in SEEDS:
        seeds_speakers.append(per_seed_speaker[seed])
    speakers = sorted(seeds_speakers[0].keys())
    per_speaker_vals = []
    for sp in speakers:
        vals = [float(d[sp][metric]) for d in seeds_speakers]
        per_speaker_vals.append(float(np.mean(vals)))
    arr = np.asarray(per_speaker_vals, dtype=float)
    n = len(arr); df = n - 1
    mean = float(np.mean(arr)); sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 0 else 0.0
    if se > 0:
        tstat = (mean - null_value) / se
        p_two = float(2.0 * student_t.sf(abs(tstat), df=df))
        crit = float(student_t.ppf(0.975, df=df))
        ci = [mean - crit * se, mean + crit * se]
    else:
        tstat = 0.0 if mean == null_value else math.copysign(float("inf"), mean - null_value)
        p_two = 1.0 if mean == null_value else 0.0
        ci = [mean, mean]
    res = {"mean": mean, "sd": sd, "se": se, "df": int(df), "null": float(null_value),
           "t": tstat, "p_two": p_two, "ci95": ci, "per_speaker_means": per_speaker_vals,
           "per_seed_means": [float(np.mean([d[sp][metric] for sp in speakers])) for d in seeds_speakers]}
    if m_bonf is not None:
        res["m_bonf"] = int(m_bonf)
        res["p_bonf"] = min(1.0, m_bonf * p_two)
    return res


def main():
    t0 = time.time()
    torch.set_num_threads(4)
    os.makedirs(RESDIR, exist_ok=True)
    fr = json.load(open(FREEZE))
    proto = json.load(open(PROTO))
    assets = json.load(open(ASSETS))
    audit = json.load(open(AUDIT))
    assert sha(PROTO) == fr["protocol_sha256"]
    assert fr["a3_8c_quartet_outcomes_seen"] is False
    assert assets["status"] == "A3_8C_A3_8B_ASSETS_FROZEN"
    # verify construction manifests + asset hashes
    manifest_info = json.load(open(os.path.join(R, "A3_8C_CONSTRUCTION_RECEIPT.json")))["manifest_files"]
    manifests = {}
    for role in ROLES:
        for variant in VARIANTS:
            key = f"{role}_{variant}"
            p = os.path.join(QDIR, f"{role}_{variant}.json")
            assert sha(p) == manifest_info[key]["sha256"]
            manifests[(role, variant)] = json.load(open(p))["rows"]
    for key, e in assets["entries"].items():
        p = os.path.join(DATA, e["checkpoint_relative"])
        assert sha(p) == e["checkpoint_sha256"], f"checkpoint hash mismatch {key}"
    # data + source_train standardization
    DATA_RAW = {}
    for role in ROLES:
        a = np.load(os.path.join(DATA, f"paper_a-a1e1a/features/features_v1/audio/{role}_features.npy")).astype(np.float32)
        v = np.load(os.path.join(DATA, f"paper_a-a1e1a/features/features_v1/video/{role}_features.npy")).astype(np.float32)
        DATA_RAW[role] = {"audio": a, "video": v}
    tr = DATA_RAW["source_train"]
    mu_a = tr["audio"].mean(axis=0, keepdims=True); sd_a = np.maximum(tr["audio"].std(axis=0, keepdims=True), 1e-6)
    mu_v = tr["video"].mean(axis=0, keepdims=True); sd_v = np.maximum(tr["video"].std(axis=0, keepdims=True), 1e-6)
    dev_audio = ((DATA_RAW["development_assess"]["audio"] - mu_a) / sd_a).astype(np.float32)
    dev_video = ((DATA_RAW["development_assess"]["video"] - mu_v) / sd_v).astype(np.float32)
    # original dev metadata from manifest for speaker/rows
    raw_rows = [r for r in json.load(open(os.path.join(DATA, "paper_a-a1e0r2/role_dataset/protocol_r_role_manifest_private_v1.json")))["rows"]
                if r["role"] == "development_assess"]
    raw_rows = sorted(raw_rows, key=lambda x: int(x["row_index_in_role"]))
    orig_speakers = np.asarray([str(r["video_speaker_id"]) for r in raw_rows])
    y_orig = np.asarray([1 if int(r["label"]) == 6 else 0 for r in raw_rows], dtype=int)
    # load model predictions
    results = {"arms": {}, "controls": {}, "shift": {}}
    private_scores = {}
    for arm in ARMS:
        results["arms"][arm] = {"variants": {}}
        primary_seed_metrics = None
        for variant in VARIANTS:
            rows = manifests[("development_assess", variant)]
            n = len(rows)
            vidx = np.asarray([r["video_feature_index"] for r in rows], dtype=int)
            aidx = np.asarray([r["audio_feature_index"] for r in rows], dtype=int)
            xv = torch.as_tensor(dev_video[vidx], dtype=torch.float32)
            xa = torch.as_tensor(dev_audio[aidx], dtype=torch.float32)
            y = np.asarray([r["y_bin"] for r in rows], dtype=int)
            w_primary = np.asarray([r["weight_speaker_equal"] for r in rows], dtype=float)
            w_neg_raw = np.asarray([r["weight_neg_equal"] for r in rows], dtype=float)
            speakers = np.asarray([r["speaker"] for r in rows])
            qid = np.asarray([r["quartet_index"] for r in rows], dtype=int)
            nq = len(rows) // 4
            q_sp = np.asarray([rows[i * 4]["speaker"] for i in range(nq)])
            # speaker-renormalized negative-equal sensitivity weights
            w_neg = np.zeros_like(w_neg_raw)
            for sp in sorted(set(speakers.tolist())):
                m = speakers == sp
                w_neg[m] = w_neg_raw[m] * (1.0 / w_neg_raw[m].sum())
            # seeds
            seed_metrics = {s: {"raw": {}, "cal": {}, "hard": {}, "lin_raw": {}, "lin_cal": {},
                                "mix": {},
                                "ablate_video_raw": {}, "ablate_audio_raw": {},
                                "ablate_video_cal": {}, "ablate_audio_cal": {},
                                "ablate_video_mix": {}, "ablate_audio_mix": {}} for s in SEEDS}
            for seed in SEEDS:
                e = assets["entries"][f"seed{seed}_{arm}"]
                model = C8.ArmModel(arm)
                model.load_state_dict(torch.load(os.path.join(DATA, e["checkpoint_relative"]), map_location="cpu"))
                model.eval()
                with torch.no_grad():
                    logits = model(xv, xa).numpy().astype(np.float64)
                    logits_orig = model(torch.as_tensor(dev_video, dtype=torch.float32),
                                        torch.as_tensor(dev_audio, dtype=torch.float32)).numpy().astype(np.float64)
                s = (logits[:, 6] - np.logaddexp.reduce(logits[:, :6], axis=1)) if logits.shape[1] == 7 else (logits[:, 1] - logits[:, 0])
                T = float(e["temperature_T"])
                p_raw = expit(s); p_cal = expit(s / T)
                private_scores[f"seed{seed}_{arm}_{variant}"] = s.astype(np.float32)
                # vectorized using pair positions 0,1,2,3 contiguous
                assert n % 4 == 0
                for q in range(nq):
                    assert [rows[4 * q + j]["pair_position"] for j in range(4)] == [0, 1, 2, 3]
                s_q = s.reshape(-1, 4)
                c_bin_q = s_q[:, 1] + s_q[:, 2] - s_q[:, 0] - s_q[:, 3]
                logits_q = logits.reshape(-1, 4, logits.shape[1])
                c_class_q = logits_q[:, 1, :] + logits_q[:, 2, :] - logits_q[:, 0, :] - logits_q[:, 3, :]
                # per speaker seed metrics
                for sp in sorted(set(speakers.tolist())):
                    m = speakers == sp
                    sp_w = w_primary[m]; sp_w = sp_w / sp_w.sum()
                    sp_y = y[m]; sp_q = qid[m]
                    mraw = weighted_metrics(sp_y, p_raw[m], sp_w, sp_q)
                    mcal = weighted_metrics(sp_y, p_cal[m], sp_w, sp_q)
                    seed_metrics[seed]["raw"][sp] = mraw
                    seed_metrics[seed]["cal"][sp] = mcal
                    if arm in SEVEN:
                        hard_pred = (np.argmax(logits[m], axis=1) == 6).astype(int)
                        # decision metrics only; use p=hard_pred (threshold 0.5) for acc/bal/exact; no NLL/AUROC
                        hm = weighted_metrics(sp_y, hard_pred.astype(float), sp_w, sp_q)
                        seed_metrics[seed]["hard"][sp] = hm
                        s_lin = (logits[:, 6] - np.mean(logits[:, :6], axis=1))[m]
                        seed_metrics[seed]["lin_raw"][sp] = weighted_metrics(sp_y, expit(s_lin), sp_w, sp_q)
                        Tlin = e.get("temperature_T_lin")
                        if Tlin is not None:
                            seed_metrics[seed]["lin_cal"][sp] = weighted_metrics(sp_y, expit(s_lin / float(Tlin)), sp_w, sp_q)
                    # speaker mixed contrast: quartets belonging to speaker (all rows of quartet same speaker)
                    qm = q_sp == sp
                    seed_metrics[seed]["mix"][sp] = {"c_bin": float(np.mean(c_bin_q[qm]))}
                # ablation controls (unimodal empirical; no retraining), once per seed
                for abl, xv_ab, xa_ab in (("ablate_video", torch.zeros_like(xv), xa),
                                          ("ablate_audio", xv, torch.zeros_like(xa))):
                    with torch.no_grad():
                        z_ab = model(xv_ab, xa_ab).numpy().astype(np.float64)
                    s_ab = (z_ab[:, 6] - np.logaddexp.reduce(z_ab[:, :6], axis=1)) if z_ab.shape[1] == 7 else (z_ab[:, 1] - z_ab[:, 0])
                    c_ab_q = s_ab.reshape(-1, 4)
                    c_ab = c_ab_q[:, 1] + c_ab_q[:, 2] - c_ab_q[:, 0] - c_ab_q[:, 3]
                    for sp in sorted(set(speakers.tolist())):
                        m = speakers == sp
                        sp_w = w_primary[m]; sp_w = sp_w / sp_w.sum()
                        sp_y = y[m]; sp_q = qid[m]; qm = q_sp == sp
                        seed_metrics[seed][f"{abl}_raw"][sp] = weighted_metrics(sp_y, expit(s_ab[m]), sp_w, sp_q)
                        seed_metrics[seed][f"{abl}_cal"][sp] = weighted_metrics(sp_y, expit(s_ab[m] / T), sp_w, sp_q)
                        seed_metrics[seed][f"{abl}_mix"][sp] = {"c_bin": float(np.mean(c_ab[qm]))}
                # original dev per speaker metrics
                s_orig = (logits_orig[:, 6] - np.logaddexp.reduce(logits_orig[:, :6], axis=1)) if logits_orig.shape[1] == 7 else (logits_orig[:, 1] - logits_orig[:, 0])
                p_orig = expit(s_orig); p_orig_cal = expit(s_orig / T)
                for sp in sorted(set(orig_speakers.tolist())):
                    m = orig_speakers == sp
                    ww = np.ones(int(m.sum())); ww /= ww.sum()
                    if "orig" not in seed_metrics[seed]:
                        seed_metrics[seed]["orig"] = {}
                    seed_metrics[seed]["orig"][sp] = {
                        "raw": weighted_metrics(y_orig[m], p_orig[m], ww),
                        "cal": weighted_metrics(y_orig[m], p_orig_cal[m], ww),
                    }
                if seed == SEEDS[0]:
                    # compare saved s from A3-8B npz
                    z8 = np.load(os.path.join(DATA, e["selected_npz_relative"]))
                    max_s_diff = float(np.max(np.abs(s_orig - z8["s_development_assess"].astype(np.float64))))
                    results["arms"][arm].setdefault("_saved_s_maxdiff", {})[str(seed)] = max_s_diff
            # aggregate per arm/variant
            var_block = {"n_quartets": len(rows) // 4, "n_rows": len(rows),
                         "n_speakers": len(set(speakers.tolist())),
                         "metrics": {}, "mixed_contrast": {}, "class_contrast": {},
                         "sensitivity_weight_neg_equal": {}, "ablation": {}}
            raw_metric_names = ["nll", "acc", "balanced_acc", "auroc", "quartet_acc", "quartet_exact_acc"]
            for phase, null_map in (("raw", {"nll": math.log(2), "acc": .5, "balanced_acc": .5, "auroc": .5, "quartet_acc": .5, "quartet_exact_acc": .0625}),
                                    ("cal", {"nll": math.log(2), "acc": .5, "balanced_acc": .5, "auroc": .5, "quartet_acc": .5, "quartet_exact_acc": .0625})):
                if phase == "cal":
                    # use calibrated metrics dict
                    pass
                for met, null in null_map.items():
                    m_bonf = None
                    if variant == "primary" and phase == "raw" and met in ("nll", "auroc", "balanced_acc", "quartet_acc"):
                        m_bonf = 20
                    agg = aggregate_seed_speaker({s: {sp: seed_metrics[s][phase][sp] for sp in seed_metrics[s][phase]} for s in SEEDS},
                                                 met, null, m_bonf=m_bonf)
                    if m_bonf is not None:
                        agg["decision"] = ("DIFFERS_FROM_CHANCE" if agg["p_bonf"] < 0.05
                                           else "NO_STATISTICAL_EVIDENCE_DIFFERENT_FROM_CHANCE")
                        agg["direction"] = ("better" if ((met == "nll" and agg["mean"] < null) or (met != "nll" and agg["mean"] > null)) else "worse") if agg["decision"] == "DIFFERS_FROM_CHANCE" else "na"
                    var_block["metrics"].setdefault(phase, {})[met] = agg
            # hard / linear collapse
            if arm in SEVEN:
                halg = {}
                for met in ("acc", "balanced_acc", "quartet_acc", "quartet_exact_acc"):
                    halg[met] = aggregate_seed_speaker({s: seed_metrics[s]["hard"] for s in SEEDS}, met, .5)
                    halg[met]["note"] = "hard argmax decision metric only; no NLL/AUROC"
                var_block["hard_argmax"] = halg
                lin_raw = {met: aggregate_seed_speaker({s: seed_metrics[s]["lin_raw"] for s in SEEDS}, met,
                                                       math.log(2) if met == "nll" else (.5 if met != "quartet_exact_acc" else .0625))
                           for met in raw_metric_names}
                var_block["linear_collapse_raw"] = lin_raw
                if all(seed_metrics[s]["lin_cal"] for s in SEEDS):
                    var_block["linear_collapse_calibrated"] = {
                        met: aggregate_seed_speaker({s: seed_metrics[s]["lin_cal"] for s in SEEDS}, met,
                                                    math.log(2) if met == "nll" else (.5 if met != "quartet_exact_acc" else .0625))
                        for met in raw_metric_names}
            # mixed contrast aggregation
            mix = aggregate_seed_speaker({s: {sp: {"c_bin": seed_metrics[s]["mix"][sp]["c_bin"]} for sp in seed_metrics[s]["mix"]} for s in SEEDS},
                                         "c_bin", 0.0, m_bonf=5 if variant == "primary" else None)
            if variant == "primary":
                mix["decision"] = "NONZERO_MIXED_CONTRAST" if mix["p_bonf"] < 0.05 else "NOT_DETECTED"
                mix["direction"] = ("positive_ironic_higher" if mix["mean"] > 0 else "negative_congruent_higher") if mix["decision"] == "NONZERO_MIXED_CONTRAST" else "na"
            var_block["mixed_contrast"] = mix
            # class-wise contrast exactness (computed directly from frozen checkpoints/inputs again in compact loop)
            # recompute class contrast max and per-class means across seeds/quartets from saved private? use logits stored? Do per seed forward again cheaply.
            ck_list = []; maxabs = 0.0; per_class_sum = None; nq_total = 0
            for seed in SEEDS:
                e = assets["entries"][f"seed{seed}_{arm}"]
                model = C8.ArmModel(arm)
                model.load_state_dict(torch.load(os.path.join(DATA, e["checkpoint_relative"]), map_location="cpu")); model.eval()
                with torch.no_grad():
                    lg = model(xv, xa).numpy().astype(np.float64).reshape(-1, 4, 2 if arm in ("ADD2", "FUSE2") else 7)
                cq = lg[:, 1, :] + lg[:, 2, :] - lg[:, 0, :] - lg[:, 3, :]
                maxabs = max(maxabs, float(np.max(np.abs(cq))))
                per_class_sum = cq.sum(axis=0) if per_class_sum is None else per_class_sum + cq.sum(axis=0)
                nq_total += cq.shape[0]
            var_block["class_contrast"] = {"max_abs_class_mixed_contrast": maxabs,
                                            "mean_class_contrast": (per_class_sum / max(1, nq_total)).tolist(),
                                            "additive_zero_expected": arm in ("ADD2", "ADD7", "ADD7_BIN"),
                                            "additive_zero_observed": bool(maxabs <= 1e-5)}
            # Descriptive weight sensitivity using speaker-renormalized negative-emotion-equal weights
            sens_metrics = {s: {} for s in SEEDS}
            for seed in SEEDS:
                s = private_scores[f"seed{seed}_{arm}_{variant}"].astype(np.float64)
                T = float(assets["entries"][f"seed{seed}_{arm}"]["temperature_T"])
                for sp in sorted(set(speakers.tolist())):
                    m = speakers == sp; ww = w_neg[m]; ww = ww / ww.sum()
                    wm = weighted_metrics(y[m], expit(s[m]), ww, qid[m])
                    sens_metrics[seed][sp] = {"nll": wm["nll"], "auroc": wm["auroc"],
                                               "balanced_acc": wm["balanced_acc"], "quartet_acc": wm["quartet_acc"]}
            var_block["sensitivity_weight_neg_equal"] = {
                met: aggregate_seed_speaker(sens_metrics, met, math.log(2) if met == "nll" else .5)
                for met in ("nll", "auroc", "balanced_acc", "quartet_acc")}
            # ablation aggregate
            for abl in ("ablate_video", "ablate_audio"):
                var_block["ablation"][abl] = {
                    "raw": {met: aggregate_seed_speaker({s: seed_metrics[s][f"{abl}_raw"] for s in SEEDS}, met,
                                                        math.log(2) if met == "nll" else .5)
                            for met in ("nll", "auroc", "balanced_acc", "quartet_acc", "quartet_exact_acc")},
                    "cal": {met: aggregate_seed_speaker({s: seed_metrics[s][f"{abl}_cal"] for s in SEEDS}, met,
                                                        math.log(2) if met == "nll" else .5)
                            for met in ("nll", "auroc", "balanced_acc", "quartet_acc", "quartet_exact_acc")},
                    "mixed_contrast": aggregate_seed_speaker({s: seed_metrics[s][f"{abl}_mix"] for s in SEEDS}, "c_bin", 0.0),
                }
            results["arms"][arm]["variants"][variant] = var_block
            results["arms"][arm].setdefault("_saved_s_maxdiff", {})
            if variant == "primary":
                primary_seed_metrics = seed_metrics
        # original dev summary and shift primary
        assert primary_seed_metrics is not None
        orig_metrics = {}
        for phase in ("raw", "cal"):
            for met in ("nll", "auroc", "balanced_acc", "acc"):
                orig_metrics.setdefault(phase, {})[met] = aggregate_seed_speaker(
                    {s: {sp: primary_seed_metrics[s]["orig"][sp][phase] for sp in primary_seed_metrics[s]["orig"]} for s in SEEDS},
                    met, math.log(2) if met == "nll" else .5)
        results["arms"][arm]["original_dev"] = orig_metrics
        results["shift"][arm] = {}
        for phase in ("raw", "cal"):
            for met in ("nll", "auroc", "balanced_acc", "acc"):
                # per-seed speaker difference quartet primary - original
                diffs = {}
                for s in SEEDS:
                    orig_d = {sp: primary_seed_metrics[s]["orig"][sp][phase][met] for sp in primary_seed_metrics[s]["orig"]}
                    q_d = {sp: primary_seed_metrics[s]["raw" if phase == "raw" else "cal"][sp][met] for sp in primary_seed_metrics[s]["raw"]}
                    diffs[s] = {sp: {"diff": q_d[sp] - orig_d[sp]} for sp in orig_d}
                agg = aggregate_seed_speaker(diffs, "diff", 0.0)
                agg["note"] = "quartet primary minus original development assess; descriptive distribution-shift sensitivity only, not causal"
                results["shift"][arm][f"{phase}_{met}"] = agg

    # metadata controls on dev variants + chance control
    lookup = audit["details"]["metadata_predictor_lookup_source_train_laplace1"]
    controls = {"metadata_controls": {}, "chance": {}, "unimodal_theoretical": {"unimodal_exact_chance": True}}
    for variant in VARIANTS:
        rows = manifests[("development_assess", variant)]
        y = np.asarray([r["y_bin"] for r in rows], dtype=int)
        w = np.asarray([r["weight_speaker_equal"] for r in rows], dtype=float)
        w = w / w.sum()
        qid = np.asarray([r["quartet_index"] for r in rows], dtype=int)
        counts_a = collections.Counter(r["A_clip"] for r in rows)
        cues = {
            "same_speaker": np.asarray([r["same_speaker"] for r in rows], dtype=int),
            "same_recording": np.asarray([r["same_recording"] for r in rows], dtype=int),
            "same_sentence": np.asarray([r["same_sentence"] for r in rows], dtype=int),
            "same_intensity": np.asarray([r["same_intensity"] for r in rows], dtype=int),
            "donor_reused": np.asarray([int(counts_a[r["A_clip"]] > 1) for r in rows], dtype=int),
        }
        mdict = {}
        for cue in CUES:
            p = np.asarray([lookup[cue][str(int(v))]["prob"] for v in cues[cue]], dtype=float)
            mdict[cue] = weighted_metrics(y, p, w, qid)
        p_comb = np.mean([np.asarray([lookup[cue][str(int(v))]["prob"] for v in cues[cue]], dtype=float) for cue in CUES], axis=0)
        mdict["combined_equal_weight"] = weighted_metrics(y, p_comb, w, qid)
        p_leak = 1.0 - np.asarray([r["video_emotion"] == r["audio_emotion"] for r in rows], dtype=float)
        mdict["target_leakage_emotion_token_match"] = weighted_metrics(y, p_leak, w, qid)
        controls["metadata_controls"][variant] = mdict
    # chance on primary quartets
    rows = manifests[("development_assess", "primary")]
    y = np.asarray([r["y_bin"] for r in rows], dtype=int)
    w = np.asarray([r["weight_speaker_equal"] for r in rows], dtype=float); w /= w.sum()
    qid = np.asarray([r["quartet_index"] for r in rows], dtype=int)
    controls["chance"]["primary_constant_p05"] = weighted_metrics(y, np.full(len(y), 0.5), w, qid)
    controls["chance"]["primary_constant_p05"]["quartet_exact_acc_independent_random_reference"] = 0.0625
    # original dev metadata control reference from audit receipt
    controls["original_metadata_reference"] = audit["details"]["metadata_predictors"]["development_assess"]
    results["controls"] = controls
    results["unimodal_empirical_ablation"] = "included per arm/variant under arms[arm].variants[variant].ablation"
    results["saved_s_maxdiff_a3_8b"] = {arm: results["arms"][arm]["_saved_s_maxdiff"] for arm in ARMS}
    # strip private helper key
    for arm in ARMS:
        results["arms"][arm].pop("_saved_s_maxdiff", None)
    status = "A3_8C_ANALYSIS_VERIFIED"
    receipt = {"schema_version": "paper_a_a3_8c_analysis_v1", "status": status,
               "protocol_sha256": sha(PROTO), "assets_sha256": sha(ASSETS),
               "seeds": SEEDS, "arms": ARMS, "variants": VARIANTS,
               "results": results,
               "notes": {"no_training": True, "frozen_a3_8b_only": True,
                         "shift_interpretation": "original-to-quartet changes are distribution-shift sensitivity, not causal proof of shortcut exploitation"},
               "elapsed_s": time.time() - t0}
    json.dump(receipt, open(OUT, "w"), indent=2, sort_keys=True, default=str)
    np.savez_compressed(os.path.join(RESDIR, "quartet_binary_scores_private_v1.npz"), **private_scores)
    print(json.dumps({"status": status, "elapsed_s": receipt["elapsed_s"],
                      "primary_raw_nll": {a: round(results["arms"][a]["variants"]["primary"]["metrics"]["raw"]["nll"]["mean"], 4) for a in ARMS},
                      "primary_auroc": {a: round(results["arms"][a]["variants"]["primary"]["metrics"]["raw"]["auroc"]["mean"], 4) for a in ARMS},
                      "mixed_c_bin": {a: round(results["arms"][a]["variants"]["primary"]["mixed_contrast"]["mean"], 4) for a in ARMS}}, indent=2))


if __name__ == "__main__":
    main()
