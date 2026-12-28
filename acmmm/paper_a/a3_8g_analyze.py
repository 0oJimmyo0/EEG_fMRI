"""A3-8G frozen analysis: target-specific classifiers, crossed blocks, shared ceiling, controls, verdicts."""
from __future__ import annotations

import collections
import hashlib
import itertools
import json
import math
import os
import sys
import time

import numpy as np
import torch
from scipy.stats import t as student_t

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
if P not in sys.path:
    sys.path.insert(0, P)
import a3_8b_core as C8  # noqa: E402

R = os.path.join(P, "receipts")
DATA = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"
STAGE8F = os.path.join(DATA, "paper_a-a3_8f")
STAGE = os.path.join(DATA, "paper_a-a3_8g")
QDIR = os.path.join(STAGE, "blocks")
PROTO = os.path.join(P, "A3_8G_FROZEN_PROTOCOL.json")
FREEZE = os.path.join(R, "A3_8G_FROZEN_PROTOCOL_RECEIPT.json")
FEAS = os.path.join(R, "A3_8G_FEASIBILITY_RECEIPT.json")
TRAIN = os.path.join(R, "A3_8G_TRAINING_RECEIPT.json")
AUDIT = os.path.join(R, "A3_8G_AUDIT_RECEIPT.json")
OUT = os.path.join(R, "A3_8G_ANALYSIS_RECEIPT.json")
SEEDS = [42, 1027, 3407, 67, 666]
ARMS = ["ADD2", "FUSE2"]
TARGETS = ["color_diff", "texture_diff"]
YKEY = {"color_diff": "y_color_diff", "texture_diff": "y_texture_diff"}
SHAPES = list(range(10))
STATES = ["00", "01", "10", "11"]
LOG2 = math.log(2.0)
CEIL = LOG2 / 2.0
BOOT_B = 2000
BOOT_SEED = 20261227
EPS = 1e-12
METRICS = ["nll", "u", "auroc", "balanced_acc", "acc", "c_bin", "B", "M",
           "mean_abs_s", "rms_s", "identity_maxerr"]


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def logcosh_np(x):
    ax = np.abs(x)
    return ax + np.log1p(np.exp(-2.0 * ax)) - LOG2


def nll_rows(s, y):
    s = np.asarray(s, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    return np.logaddexp(0.0, s) - y * s


def weighted_auc(y, s, w):
    y = np.asarray(y, int); s = np.asarray(s, float); w = np.asarray(w, float)
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    Wp = w[pos].sum(); Wn = w[neg].sum()
    if Wp <= 0 or Wn <= 0:
        return float("nan")
    gt = (s[pos, None] > s[None, neg]).astype(float)
    eq = (s[pos, None] == s[None, neg]).astype(float)
    return float((w[pos, None] * w[None, neg] * (gt + 0.5 * eq)).sum() / (Wp * Wn))


def metrics_by_shape(arr, s, target, mask_override=None, state=False):
    s = np.asarray(s, float)
    y_all = arr["y"][target]
    base = np.ones(len(s), bool) if mask_override is None else np.asarray(mask_override, bool)
    out = {}
    for sh in SHAPES:
        m = base & (arr["shape"] == sh)
        if not np.any(m):
            continue
        ss = s[m]; yy = y_all[m]; ww = arr["w"][m].copy(); ww /= ww.sum()
        nll = float(np.sum(ww * nll_rows(ss, yy)))
        u = LOG2 - nll
        pred = (ss >= 0.0).astype(int)
        pos = yy == 1; neg = yy == 0
        acc = float(np.sum(ww * (pred == yy)))
        tpr = float(np.sum(ww[pos] * (pred[pos] == 1)) / np.sum(ww[pos])) if np.any(pos) else float("nan")
        tnr = float(np.sum(ww[neg] * (pred[neg] == 0)) / np.sum(ww[neg])) if np.any(neg) else float("nan")
        bal = 0.5 * (tpr + tnr) if not (math.isnan(tpr) or math.isnan(tnr)) else float("nan")
        auc = weighted_auc(yy, ss, ww)
        S = float(np.sum(ww * (2.0 * yy - 1.0) * ss))
        cbin = 4.0 * S
        B = 0.5 * S
        M = float(np.sum(ww * logcosh_np(ss / 2.0)))
        # per-block identity error
        id_err = 0.0
        blocks = arr["block"][m]
        for b in sorted(set(blocks.tolist())):
            mb = blocks == b
            wb = ww[mb]; wb = wb / wb.sum()
            sb = ss[mb]; yb = yy[mb]
            nll_b = float(np.sum(wb * nll_rows(sb, yb)))
            Sb = float(np.sum(wb * (2.0 * yb - 1.0) * sb))
            Mb = float(np.sum(wb * logcosh_np(sb / 2.0)))
            id_err = max(id_err, abs(nll_b - (LOG2 - 0.5 * Sb + Mb)))
        d = {"nll": nll, "u": u, "auroc": auc, "balanced_acc": bal, "acc": acc,
             "c_bin": cbin, "B": B, "M": M,
             "mean_abs_s": float(np.sum(ww * np.abs(ss))),
             "rms_s": float(math.sqrt(np.sum(ww * ss * ss))),
             "identity_maxerr": float(id_err)}
        if state:
            sd = {}
            st_all = arr["state"][m]
            for st in STATES:
                ms = st_all == st
                if not np.any(ms):
                    continue
                sww = ww[ms]; sww = sww / sww.sum()
                syy = yy[ms]; sss = ss[ms]
                pp = (sss >= 0.0).astype(int)
                sacc = float(np.sum(sww * (pp == syy)))
                snll = float(np.sum(sww * nll_rows(sss, syy)))
                spos = syy == 1; sneg = syy == 0
                stpr = float(np.sum(sww[spos] * (pp[spos] == 1)) / np.sum(sww[spos])) if np.any(spos) else float("nan")
                stnr = float(np.sum(sww[sneg] * (pp[sneg] == 0)) / np.sum(sww[sneg])) if np.any(sneg) else float("nan")
                sbal = 0.5 * (stpr + stnr) if not (math.isnan(stpr) or math.isnan(stnr)) else float("nan")
                sd[st] = {"acc": sacc, "nll": snll, "u": LOG2 - snll, "balanced_acc": sbal,
                          "mean_p": float(np.sum(sww / (1.0 + np.exp(-np.clip(sss, -50, 50))))),
                          "mean_s": float(np.sum(sww * sss))}
            d["states"] = sd
        out[sh] = d
    return out


def aggregate_shape(vals, null=0.0, one_sided=False, m_bonf=None):
    a = np.asarray(vals, float); n = len(a); df = n - 1
    mean = float(a.mean()); sd = float(a.std(ddof=1)); se = sd / math.sqrt(n)
    if se > 0:
        tstat = (mean - null) / se
        p_two = float(2.0 * student_t.sf(abs(tstat), df=df))
        crit = float(student_t.ppf(0.975, df=df))
        ci = [mean - crit * se, mean + crit * se]
        p_dir = float(student_t.sf(tstat, df=df)) if one_sided else p_two
        if one_sided and m_bonf is not None:
            p_dir_b = min(1.0, m_bonf * p_dir)
            cb = float(student_t.ppf(1.0 - 0.05 / m_bonf, df=df))
            lower_b = mean - cb * se; upper_b = mean + cb * se
        else:
            p_dir_b = lower_b = upper_b = None
    else:
        tstat = 0.0 if mean == null else math.copysign(float("inf"), mean - null)
        p_two = 1.0 if mean == null else 0.0
        p_dir = p_two if not one_sided else (0.0 if mean > null else 1.0)
        ci = [mean, mean]; p_dir_b = lower_b = upper_b = None
    p_sign = None
    if n <= 12:
        if se == 0 and mean == null:
            p_sign = 1.0
        else:
            cnt = sum(1 for signs in itertools.product((-1.0, 1.0), repeat=n)
                      if float(np.mean(np.asarray(signs) * a)) >= mean - 1e-15)
            p_sign = float(cnt / (2 ** n))
    res = {"mean": mean, "sd": sd, "se": se, "df": int(df), "null": float(null), "t": tstat,
           "p_two": p_two, "ci95": ci, "shape_means": [float(x) for x in a]}
    if one_sided:
        res["p_dir"] = p_dir; res["p_signflip_dir"] = p_sign
        if p_dir_b is not None:
            res["m_bonf"] = int(m_bonf); res["p_dir_bonf"] = p_dir_b
            res["one_sided_bonf_ci_lower"] = lower_b; res["one_sided_bonf_ci_upper"] = upper_b
    return res


def aggregate_over_seeds(ps, metric, null=0.0, one_sided=False, m_bonf=None):
    shapes = sorted(ps[SEEDS[0]].keys())
    vals = [float(np.mean([ps[s][sh][metric] for s in SEEDS])) for sh in shapes]
    out = aggregate_shape(vals, null=null, one_sided=one_sided, m_bonf=m_bonf)
    out["seed_overall_means"] = [float(np.mean([ps[s][sh][metric] for sh in shapes])) for s in SEEDS]
    return out


def aggregate_states(ps, target_metric, null=0.0):
    # ps: seed -> shape -> {"states": {state: {metric:val}}}
    res = {}
    for st in STATES:
        vals = []
        for sh in SHAPES:
            seed_vals = [ps[s][sh]["states"][st][target_metric] for s in SEEDS]
            vals.append(float(np.mean(seed_vals)))
        res[st] = aggregate_shape(vals, null=null)
    return res


def states_block(ps, metrics=("acc", "nll", "u", "balanced_acc", "mean_p", "mean_s")):
    out = {st: {} for st in STATES}
    for met in metrics:
        null = LOG2 if met == "nll" else (0.5 if met in ("acc", "balanced_acc") else 0.0)
        tmp = aggregate_states(ps, met, null)
        for st in STATES:
            out[st][met] = tmp[st]
    return out


def primary_decision_u(agg):
    if agg.get("p_dir_bonf") is not None and agg["p_dir_bonf"] < 0.05 and agg["mean"] >= 0.01 and agg["one_sided_bonf_ci_lower"] > 0:
        return "SUPPORTED_MEANINGFUL_U"
    if agg.get("p_dir_bonf") is not None and agg["p_dir_bonf"] < 0.05 and 0.0 < agg["mean"] < 0.01:
        return "DETECTED_BELOW_MEANINGFUL_MARGIN"
    return "NOT_SUPPORTED"


def primary_decision_ceiling(agg):
    if (agg.get("p_dir_bonf") is not None and agg["p_dir_bonf"] < 0.05
            and agg["mean"] >= CEIL + 0.01 and agg["one_sided_bonf_ci_lower"] > CEIL):
        return "SUPPORTED_ABOVE_SHARED_CEILING"
    if agg.get("p_dir_bonf") is not None and agg["p_dir_bonf"] < 0.05 and CEIL < agg["mean"] < CEIL + 0.01:
        return "DETECTED_ABOVE_CEILING_BELOW_MARGIN"
    return "NOT_SUPPORTED"


def main():
    t0 = time.time(); cpu0 = time.process_time()
    proto = json.load(open(PROTO)); fr = json.load(open(FREEZE))
    feas = json.load(open(FEAS)); train = json.load(open(TRAIN)); audit = json.load(open(AUDIT))
    assert sha_file(PROTO) == fr["protocol_sha256"]
    assert feas["status"] == "A3_8G_FEASIBILITY_VERIFIED" and train["status"] == "A3_8G_TRAINING_VERIFIED"
    assert audit["status"] == "A3_8G_AUDIT_VERIFIED"
    for role, m in proto["data"]["manifests"].items():
        assert sha_file(os.path.join(QDIR, f"{role}_blocks.json")) == m["sha256"] == feas["manifests"][role]["sha256"]
    # eval manifest arrays
    rows = json.load(open(os.path.join(QDIR, "evaluation_blocks.json")))["rows"]
    arr = {
        "shape": np.asarray([r["shape"] for r in rows], int),
        "block": np.asarray([r["block_index"] for r in rows], int),
        "paragraph": None,
        "orientation": np.asarray([r["orientation"] for r in rows], int),
        "pair_index": np.asarray([r["pair_index"] for r in rows], int),
        "state": np.asarray([r["state"] for r in rows]),
        "y": {t: np.asarray([r[YKEY[t]] for r in rows], int) for t in TARGETS},
        "w": np.asarray([r["weight_shape_equal"] for r in rows], float),
        "f1": np.asarray([r["slot1_feature_index"] for r in rows], int),
        "f2": np.asarray([r["slot2_feature_index"] for r in rows], int),
        "slot1_id": [r["slot1_image_id"] for r in rows],
        "slot2_id": [r["slot2_image_id"] for r in rows],
        "slot1_seed": None,
    }
    del arr["paragraph"], arr["slot1_seed"]
    n_eval = len(arr["state"])
    # features caches/standardization
    fz = np.load(os.path.join(STAGE8F, "coMM_content_unique_features_private_v1.npz"))
    features = fz["features"].astype(np.float32)
    hash_seed = {str(h): int(s) for h, s in zip(fz["image_hash"], fz["source_seed"])}
    sz = np.load(os.path.join(STAGE, "standardization_fit_unique_private_v1.npz"))
    mu = sz["mu"].astype(np.float32); sd = sz["sd"].astype(np.float32)
    assert sha_file(os.path.join(STAGE, "standardization_fit_unique_private_v1.npz")) == fr["standardization_sha256"]
    std_features = ((features - mu[None, :]) / sd[None, :]).astype(np.float32)
    sz8 = np.load(os.path.join(STAGE8F, "standardization_fit_unique_private_v1.npz"))
    mu8 = sz8["mu"].astype(np.float32); sd8 = sz8["sd"].astype(np.float32)
    std8_features = ((features - mu8[None, :]) / sd8[None, :]).astype(np.float32)
    x1_eval = std_features[arr["f1"]]; x2_eval = std_features[arr["f2"]]
    x1_eval8 = std8_features[arr["f1"]]; x2_eval8 = std8_features[arr["f2"]]

    # load new selected models/scores
    new_scores = {t: {a: {} for a in ARMS} for t in TARGETS}
    sel_meta = {}
    max_forward_err = 0.0
    for t in TARGETS:
        for a in ARMS:
            for s in SEEDS:
                mj = json.load(open(os.path.join(STAGE, "selected", f"seed{s}_{t}_{a}.json")))
                sel_meta[(t, a, s)] = mj
                state_path = os.path.join(DATA, mj["model_relative"])
                assert sha_file(state_path) == mj["model_sha256"]
                npz = np.load(os.path.join(STAGE, "selected", f"seed{s}_{t}_{a}.npz"))
                assert np.array_equal(npz[f"y_{t}_evaluation"].astype(int), arr["y"][t])
                sraw = npz["s_evaluation"].astype(np.float64)
                z = npz["logits_evaluation"].astype(np.float64)
                assert np.max(np.abs((z[:, 1] - z[:, 0]) - sraw)) <= 1e-9
                T = float(mj["temperature"])
                state = torch.load(state_path, map_location="cpu")
                model = C8.ArmModel(a); model.load_state_dict(state); model.eval()
                with torch.no_grad():
                    zr = model(torch.as_tensor(x1_eval), torch.as_tensor(x2_eval)).numpy().astype(np.float64)
                max_forward_err = max(max_forward_err, float(np.max(np.abs(zr - z))))
                new_scores[t][a][s] = {"raw": sraw, "cal": sraw / T, "T": T, "logits": z, "model": model}
    assert max_forward_err <= 1e-5, max_forward_err
    # load frozen A3-8F selected models and evaluate on blocks (A3-8F standardization)
    frozen_scores = {a: {} for a in ARMS}
    frozen_meta = {}
    with torch.no_grad():
        tx1 = torch.as_tensor(x1_eval8); tx2 = torch.as_tensor(x2_eval8)
        for a in ARMS:
            for s in SEEDS:
                mj = json.load(open(os.path.join(STAGE8F, "selected", f"seed{s}_{a}.json")))
                frozen_meta[(a, s)] = mj
                sp = os.path.join(DATA, mj["model_relative"])
                assert sha_file(sp) == mj["model_sha256"]
                state = torch.load(sp, map_location="cpu")
                model = C8.ArmModel(a); model.load_state_dict(state); model.eval()
                z = model(tx1, tx2).numpy().astype(np.float64)
                sraw = z[:, 1] - z[:, 0]
                T = float(mj["temperature"])
                frozen_scores[a][s] = {"raw": sraw, "cal": sraw / T, "T": T}

    # ---- arm metrics per target/phase (new classifiers) ----
    ps_store = {t: {a: {"raw": {}, "calibrated": {}} for a in ARMS} for t in TARGETS}
    arms_out = {t: {a: {"raw": {}, "calibrated": {}} for a in ARMS} for t in TARGETS}
    for t in TARGETS:
        for a in ARMS:
            for phase in ("raw", "calibrated"):
                ps = {}
                for s in SEEDS:
                    sc = new_scores[t][a][s]["raw"] if phase == "raw" else new_scores[t][a][s]["cal"]
                    ps[s] = metrics_by_shape(arr, sc, t, state=True)
                ps_store[t][a][phase] = ps
                block = {}
                for met in METRICS:
                    null = LOG2 if met == "nll" else (0.5 if met in ("auroc", "balanced_acc", "acc") else 0.0)
                    block[met] = aggregate_over_seeds(ps, met, null=null)
                block["states"] = states_block(ps, ("acc", "nll", "u", "balanced_acc", "mean_p", "mean_s"))
                arms_out[t][a][phase] = block

    # ---- primary endpoints P1/P2/P3 ----
    primary = {}
    Pd = {}
    for t in TARGETS:
        Pd[f"P_{t}"] = aggregate_over_seeds(ps_store[t]["FUSE2"]["raw"], "u", null=0.0, one_sided=True, m_bonf=3)
        Pd[f"P_{t}"]["decision"] = primary_decision_u(Pd[f"P_{t}"])
    ps_mean = {s: {} for s in SEEDS}
    for s in SEEDS:
        for sh in SHAPES:
            ps_mean[s][sh] = {"u": 0.5 * (ps_store["color_diff"]["FUSE2"]["raw"][s][sh]["u"] +
                                          ps_store["texture_diff"]["FUSE2"]["raw"][s][sh]["u"])}
    Pd["P_mean_above_shared_ceiling"] = aggregate_over_seeds(ps_mean, "u", null=CEIL, one_sided=True, m_bonf=3)
    Pd["P_mean_above_shared_ceiling"]["decision"] = primary_decision_ceiling(Pd["P_mean_above_shared_ceiling"])
    primary["P1_color_U"] = Pd["P_color_diff"]
    primary["P2_texture_U"] = Pd["P_texture_diff"]
    primary["P3_equal_task_mean_above_shared_ceiling"] = Pd["P_mean_above_shared_ceiling"]
    primary["shared_ceiling_ln2_over_2"] = CEIL
    primary["meaningful_margin"] = 0.01
    primary["multiplicity"] = 3
    # calibrated FUSE2 target U
    calibrated_primary = {t: aggregate_over_seeds(ps_store[t]["FUSE2"]["calibrated"], "u", null=0.0) for t in TARGETS}

    # ---- paired contrasts FUSE2-ADD2 target-specific ----
    contrasts = {}
    for phase in ("raw", "calibrated"):
        for t in TARGETS:
            diffs = [float(np.mean([ps_store[t]["FUSE2"][phase][s][sh]["u"] for s in SEEDS]) -
                           np.mean([ps_store[t]["ADD2"][phase][s][sh]["u"] for s in SEEDS])) for sh in SHAPES]
            agg = aggregate_shape(diffs, null=0.0)
            if phase == "raw":
                agg["p_bonf_m2"] = min(1.0, 2.0 * agg["p_two"])
            contrasts.setdefault(phase, {})[t] = agg

    # ---- frozen A3-8F shared checkpoints on blocks ----
    frozen = {}
    frozen_ps = {}
    for a in ARMS:
        frozen[a] = {"raw": {}, "calibrated": {}}
        for phase in ("raw", "calibrated"):
            for t in TARGETS:
                ps = {}
                for s in SEEDS:
                    sc = frozen_scores[a][s]["raw"] if phase == "raw" else frozen_scores[a][s]["cal"]
                    ps[s] = metrics_by_shape(arr, sc, t, state=True)
                block = {}
                for met in METRICS:
                    null = LOG2 if met == "nll" else (0.5 if met in ("auroc", "balanced_acc", "acc") else 0.0)
                    block[met] = aggregate_over_seeds(ps, met, null=null)
                block["states"] = states_block(ps, ("acc", "nll", "u", "mean_p", "mean_s"))
                frozen_ps[(a, phase, t)] = ps
                frozen[a][phase][t] = block
    # shared mean metrics across both targets per shape/seed (same score shared for both targets)
    frozen_shared_mean = {}
    for a in ARMS:
        frozen_shared_mean[a] = {}
        for phase in ("raw", "calibrated"):
            per_seed_acc = {s: {} for s in SEEDS}; per_seed_nll = {s: {} for s in SEEDS}
            for s in SEEDS:
                for sh in SHAPES:
                    acc = 0.5 * (frozen_ps[(a, phase, "color_diff")][s][sh]["acc"] +
                                 frozen_ps[(a, phase, "texture_diff")][s][sh]["acc"])
                    nll = 0.5 * (frozen_ps[(a, phase, "color_diff")][s][sh]["nll"] +
                                 frozen_ps[(a, phase, "texture_diff")][s][sh]["nll"])
                    per_seed_acc[s][sh] = acc; per_seed_nll[s][sh] = nll
            acc_vals = [float(np.mean([per_seed_acc[s][sh] for s in SEEDS])) for sh in SHAPES]
            nll_vals = [float(np.mean([per_seed_nll[s][sh] for s in SEEDS])) for sh in SHAPES]
            frozen_shared_mean[a][phase] = {
                "mean_acc": aggregate_shape(acc_vals, null=0.75),
                "mean_nll": aggregate_shape(nll_vals, null=CEIL),
            }
    # empirical shared ceiling check on frozen A3-8F raw (and calibrated)
    shared_check = {}
    for a in ARMS:
        for phase in ("raw", "calibrated"):
            acc = frozen_shared_mean[a][phase]["mean_acc"]["mean"]
            nll = frozen_shared_mean[a][phase]["mean_nll"]["mean"]
            shared_check[f"{a}_{phase}"] = {
                "mean_acc": acc, "mean_nll": nll,
                "acc_le_0_75": bool(acc <= 0.75 + 1e-9),
                "nll_ge_ln2_over_2": bool(nll >= CEIL - 1e-6),
            }

    # ---- reciprocal-target evaluation ----
    reciprocal = {}
    for model_target in TARGETS:
        other = "texture_diff" if model_target == "color_diff" else "color_diff"
        reciprocal[model_target] = {}
        for a in ARMS:
            reciprocal[model_target][a] = {}
            for phase in ("raw", "calibrated"):
                ps = {}
                for s in SEEDS:
                    sc = new_scores[model_target][a][s]["raw"] if phase == "raw" else new_scores[model_target][a][s]["cal"]
                    ps[s] = metrics_by_shape(arr, sc, other, state=True)
                block = {}
                for met in ("u", "nll", "auroc", "balanced_acc", "acc", "c_bin", "B", "M", "identity_maxerr"):
                    null = LOG2 if met == "nll" else (0.5 if met in ("auroc", "balanced_acc", "acc") else 0.0)
                    block[met] = aggregate_over_seeds(ps, met, null=null)
                block["states"] = states_block(ps, ("acc",))
                reciprocal[model_target][a][phase] = block

    # ---- nuisance-only metadata lookup (shape + unordered source-seed pair, Laplace+1) ----
    fit_rows = json.load(open(os.path.join(QDIR, "fit_blocks.json")))["rows"]
    eval_seed1 = np.asarray([hash_seed[h] for h in arr["slot1_id"]], int)
    eval_seed2 = np.asarray([hash_seed[h] for h in arr["slot2_id"]], int)
    nuisance = {}
    for t in TARGETS:
        counts = collections.defaultdict(lambda: [0, 0]); glob = [0, 0]
        for r in fit_rows:
            s1 = hash_seed[r["slot1_image_id"]]; s2 = hash_seed[r["slot2_image_id"]]
            key = (int(r["shape"]), min(s1, s2), max(s1, s2))
            y = int(r[YKEY[t]])
            counts[key][0 if y == 1 else 1] += 1
            glob[0 if y == 1 else 1] += 1
        pg = (glob[0] + 1.0) / (glob[0] + glob[1] + 2.0)
        p = np.zeros(n_eval); seen = 0
        for i in range(n_eval):
            key = (int(arr["shape"][i]), min(eval_seed1[i], eval_seed2[i]), max(eval_seed1[i], eval_seed2[i]))
            if key in counts:
                p[i] = (counts[key][0] + 1.0) / (counts[key][0] + counts[key][1] + 2.0); seen += 1
            else:
                p[i] = pg
        p = np.clip(p, 1e-12, 1.0 - 1e-12)
        s_n = np.log(p / (1.0 - p))
        sm = metrics_by_shape(arr, s_n, t, state=True)
        ps_single = {seeds: sm for seeds in SEEDS}  # deterministic metadata control; replicate one score
        block = {}
        for met in ("u", "nll", "auroc", "balanced_acc", "acc", "states"):
            if met == "states":
                block["states"] = states_block(ps_single, ("acc", "nll", "u", "balanced_acc", "mean_p"))
            else:
                null = LOG2 if met == "nll" else (0.5 if met in ("auroc", "balanced_acc", "acc") else 0.0)
                block[met] = aggregate_over_seeds(ps_single, met, null=null, one_sided=(met == "u"))
        block["details"] = {"fit_unique_keys": len(counts), "eval_rows_with_seen_key": int(seen), "eval_rows": n_eval,
                            "global_fallback_p": float(pg), "key": "(shape,min(source_seed),max(source_seed))",
                            "smoothing": "Laplace(+1)"}
        nuisance[t] = block
    nuisance["filename_token_oracle_excluded"] = {
        "status": "EXCLUDED_FROM_MODEL_AND_LEGITIMATE_CONTROLS",
        "audit": "Filename tokens encode shape_texture_color; color/texture targets are deterministic functions of attributes (100% oracle) and are excluded from model inputs and legitimate nuisance controls.",
        "target_oracle_accuracy": 1.0,
    }

    # ---- orientation null (block label flip) for task-specific FUSE2 raw ----
    n_blocks_eval = len(set(arr["block"].tolist()))
    blocks_sorted = sorted(set(arr["block"].tolist()))
    # confirm block index equals canonical global 0..n-1
    assert blocks_sorted == list(range(n_blocks_eval))
    orient_null_vals = {t: {m: {sh: [] for sh in SHAPES} for m in METRICS} for t in TARGETS}
    for mask_seed in SEEDS:
        bits = np.random.default_rng(int(mask_seed) + 800000).integers(0, 2, size=n_blocks_eval)
        flip = bits[arr["block"]] == 1
        for t in TARGETS:
            yp = arr["y"][t].copy()
            yp[flip] = 1 - yp[flip]
            for model_seed in SEEDS:
                sm = metrics_by_shape(arr, new_scores[t]["FUSE2"][model_seed]["raw"], t, state=False)
                # recompute with y_override: use helper via temporary y patch
                arr_tmp = dict(arr); arr_tmp["y"] = dict(arr["y"]); arr_tmp["y"][t] = yp
                sm = metrics_by_shape(arr_tmp, new_scores[t]["FUSE2"][model_seed]["raw"], t, state=False)
                for met in METRICS:
                    for sh in SHAPES:
                        orient_null_vals[t][met][sh].append(sm[sh][met])
    orientation_null = {}
    for t in TARGETS:
        block = {}
        for met in METRICS:
            vals = [float(np.mean(orient_null_vals[t][met][sh])) for sh in SHAPES]
            null = LOG2 if met == "nll" else (0.5 if met in ("auroc", "balanced_acc", "acc") else 0.0)
            block[met] = aggregate_shape(vals, null=null, one_sided=(met == "u"))
        block["details"] = {"masks": SEEDS, "model_seeds": SEEDS, "n_combos": 25,
                            "rule": "numpy.random.default_rng(r+800000).integers(0,2,size=n_blocks_eval), shared flip both target labels per block"}
        orientation_null[t] = block

    # ---- unimodal zero-slot controls for new models ----
    zero_scores = {}
    with torch.no_grad():
        tx1 = torch.as_tensor(x1_eval); tx2 = torch.as_tensor(x2_eval); tz = torch.zeros_like(tx1)
        for t in TARGETS:
            zero_scores[t] = {}
            for a in ARMS:
                zero_scores[t][a] = {}
                for s in SEEDS:
                    model = new_scores[t][a][s]["model"]
                    z1 = model(tz, tx2).numpy(); z2 = model(tx1, tz).numpy()
                    zero_scores[t][a][s] = {
                        "slot1_zero": (z1[:, 1] - z1[:, 0]).astype(np.float64),
                        "slot2_zero": (z2[:, 1] - z2[:, 0]).astype(np.float64),
                    }
    unimodal = {}; unimodal_max_shape_u = -1e9
    for t in TARGETS:
        unimodal[t] = {}
        for a in ARMS:
            unimodal[t][a] = {}
            for which in ("slot1_zero", "slot2_zero"):
                ps = {}
                for s in SEEDS:
                    ps[s] = metrics_by_shape(arr, zero_scores[t][a][s][which], t, state=True)
                block = {}
                maxu = -1e9
                for met in ("u", "nll", "auroc", "balanced_acc", "acc"):
                    null = LOG2 if met == "nll" else (0.5 if met in ("auroc", "balanced_acc", "acc") else 0.0)
                    block[met] = aggregate_over_seeds(ps, met, null=null)
                    if met == "u":
                        maxu = max(block["u"]["shape_means"])
                block["max_shape_u"] = float(maxu)
                unimodal_max_shape_u = max(unimodal_max_shape_u, float(maxu))
                unimodal[t][a][which] = block

    # ---- slot swap diagnostics and orientation-specific metrics ----
    slot_swap = {"gaps": {}, "orientation_metrics": {}}
    with torch.no_grad():
        for t in TARGETS:
            slot_swap["gaps"][t] = {}
            for a in ARMS:
                gaps = []
                for s in SEEDS:
                    model = new_scores[t][a][s]["model"]
                    tx1 = torch.as_tensor(x1_eval); tx2 = torch.as_tensor(x2_eval)
                    zsw = model(tx2, tx1).numpy()
                    ssw = (zsw[:, 1] - zsw[:, 0]).astype(np.float64)
                    gaps.append({"seed": s,
                                 "mean_abs_s_minus_swap": float(np.mean(np.abs(new_scores[t][a][s]["raw"] - ssw))),
                                 "max_abs_s_minus_swap": float(np.max(np.abs(new_scores[t][a][s]["raw"] - ssw)))})
                slot_swap["gaps"][t][a] = gaps
            slot_swap["orientation_metrics"][t] = {}
            for ori in (0, 1):
                mask = arr["orientation"] == ori
                block = {}
                for a in ARMS:
                    ps = {}
                    for s in SEEDS:
                        ps[s] = metrics_by_shape(arr, new_scores[t][a][s]["raw"], t, state=False, mask_override=mask)
                    block[a] = {m: aggregate_over_seeds(ps, m, null=(LOG2 if m == "nll" else (0.5 if m in ("auroc", "balanced_acc", "acc") else 0.0)))
                                for m in ("nll", "u", "auroc", "balanced_acc", "acc")}
                slot_swap["orientation_metrics"][t][f"orientation_{ori}"] = block
    # nuisance source-seed stratification for FUSE2 raw
    same_seed_mask = eval_seed1 == eval_seed2
    nuisance_strat = {}
    for t in TARGETS:
        nuisance_strat[t] = {}
        for label, mask in [("same_source_seed", same_seed_mask), ("different_source_seed", ~same_seed_mask)]:
            ps = {}
            for s in SEEDS:
                ps[s] = metrics_by_shape(arr, new_scores[t]["FUSE2"][s]["raw"], t, state=False, mask_override=mask)
            # only shapes present in all seeds (all should be)
            agg = aggregate_over_seeds(ps, "u", null=0.0)
            nuisance_strat[t][label] = {"n_rows": int(mask.sum()), "u_mean": agg["mean"],
                                         "n_shapes": len(agg["shape_means"])}

    # ---- bootstrap (shape-stratified blocks, shared across targets/arms/seeds/phases) ----
    block_by_shape = {sh: sorted(set(int(b) for b in arr["block"][arr["shape"] == sh])) for sh in SHAPES}
    block_meta = {int(r["block_index"]): (int(r["shape"]),) for r in rows}
    block_shape = {b: block_meta[b][0] for b in blocks_sorted}
    block_pos = {sh: {b: i for i, b in enumerate(block_by_shape[sh])} for sh in SHAPES}
    # compute per-block per-target per-seed U for new arms/phases
    block_u = {}
    for t in TARGETS:
        for a in ARMS:
            for phase in ("raw", "calibrated"):
                block_u[(t, a, phase)] = {}
                for s in SEEDS:
                    sc = new_scores[t][a][s]["raw"] if phase == "raw" else new_scores[t][a][s]["cal"]
                    accum = {sh: np.zeros(len(block_by_shape[sh])) for sh in SHAPES}
                    for sh in SHAPES:
                        for b in block_by_shape[sh]:
                            m = (arr["shape"] == sh) & (arr["block"] == b)
                            ww = arr["w"][m]; ww = ww / ww.sum()
                            u = LOG2 - float(np.sum(ww * nll_rows(sc[m], arr["y"][t][m])))
                            accum[sh][block_pos[sh][b]] = u
                    block_u[(t, a, phase)][s] = accum
    # seed-average per block
    block_u_mean = {}
    for t in TARGETS:
        for a in ARMS:
            for phase in ("raw", "calibrated"):
                block_u_mean[(t, a, phase)] = {
                    sh: np.mean([block_u[(t, a, phase)][s][sh] for s in SEEDS], axis=0) for sh in SHAPES}
    targets_boot = {}
    for t in TARGETS:
        for a in ARMS:
            for phase in ("raw", "calibrated"):
                targets_boot[(t, a, phase)] = np.zeros(BOOT_B)
    for phase in ("raw", "calibrated"):
        targets_boot[("mean", "FUSE2", phase)] = np.zeros(BOOT_B)
        targets_boot[("mean", "ADD2", phase)] = np.zeros(BOOT_B)
        for t in TARGETS:
            targets_boot[("FUSE2_minus_ADD2", t, phase)] = np.zeros(BOOT_B)
        targets_boot[("mean_FUSE2_minus_ADD2", "mean", phase)] = np.zeros(BOOT_B)
    rng = np.random.default_rng(BOOT_SEED)
    for b in range(BOOT_B):
        samples = {}
        for sh in SHAPES:
            n = len(block_by_shape[sh])
            samples[sh] = rng.integers(0, n, size=n)
        def mean_block_u(key):
            return float(np.mean([float(block_u_mean[key][sh][samples[sh]].mean()) for sh in SHAPES]))
        for t in TARGETS:
            for a in ARMS:
                for phase in ("raw", "calibrated"):
                    targets_boot[(t, a, phase)][b] = mean_block_u((t, a, phase))
        for phase in ("raw", "calibrated"):
            for t in TARGETS:
                fc = targets_boot[(t, "FUSE2", phase)][b]
                ac = targets_boot[(t, "ADD2", phase)][b]
                targets_boot[("FUSE2_minus_ADD2", t, phase)][b] = fc - ac
            targets_boot[("mean", "FUSE2", phase)][b] = 0.5 * (targets_boot[("color_diff", "FUSE2", phase)][b] +
                                                               targets_boot[("texture_diff", "FUSE2", phase)][b])
            targets_boot[("mean", "ADD2", phase)][b] = 0.5 * (targets_boot[("color_diff", "ADD2", phase)][b] +
                                                              targets_boot[("texture_diff", "ADD2", phase)][b])
            targets_boot[("mean_FUSE2_minus_ADD2", "mean", phase)][b] = targets_boot[("mean", "FUSE2", phase)][b] - targets_boot[("mean", "ADD2", phase)][b]
    bootstrap = {"B": BOOT_B, "seed": BOOT_SEED, "unit": "block within shape (32 shared rows/targets preserved)",
                 "results": {}}
    def boot_summary(arrb):
        return {"mean": float(arrb.mean()),
                "ci95_percentile": [float(np.percentile(arrb, 2.5)), float(np.percentile(arrb, 97.5))],
                "one_sided_95_lower_p5": float(np.percentile(arrb, 5.0))}
    for t in TARGETS:
        bootstrap["results"].setdefault(t, {})
        for a in ARMS:
            bootstrap["results"][t].setdefault(a, {})
            for phase in ("raw", "calibrated"):
                bootstrap["results"][t][a][phase] = boot_summary(targets_boot[(t, a, phase)])
    for phase in ("raw", "calibrated"):
        bootstrap["results"].setdefault("mean_above_shared_ceiling", {})
        bootstrap["results"]["mean_above_shared_ceiling"][phase] = boot_summary(targets_boot[("mean", "FUSE2", phase)])
        bootstrap["results"].setdefault("mean_FUSE2_minus_ADD2", {})
        bootstrap["results"]["mean_FUSE2_minus_ADD2"][phase] = boot_summary(targets_boot[("mean_FUSE2_minus_ADD2", "mean", phase)])
        for t in TARGETS:
            bootstrap["results"].setdefault("FUSE2_minus_ADD2", {})
            bootstrap["results"]["FUSE2_minus_ADD2"].setdefault(phase, {})[t] = boot_summary(targets_boot[("FUSE2_minus_ADD2", t, phase)])

    # ---- leave-one-shape-out ----
    loso = {}
    def loso_summary(vals):
        loo = [float(np.mean([vals[j] for j in range(10) if j != i])) for i in range(10)]
        return {"full_mean": float(np.mean(vals)), "loo_min": float(min(loo)), "loo_max": float(max(loo)),
                "loo_values": loo, "all_positive": bool(all(v > 0 for v in loo))}
    for phase in ("raw", "calibrated"):
        loso.setdefault(phase, {})
        for t in TARGETS:
            vals_f = [float(np.mean([ps_store[t]["FUSE2"][phase][s][sh]["u"] for s in SEEDS])) for sh in SHAPES]
            vals_a = [float(np.mean([ps_store[t]["ADD2"][phase][s][sh]["u"] for s in SEEDS])) for sh in SHAPES]
            loso[phase][f"FUSE2_{t}"] = loso_summary(vals_f)
            loso[phase][f"FUSE2_minus_ADD2_{t}"] = loso_summary([f - a for f, a in zip(vals_f, vals_a)])
        vals_mean = [float(np.mean([0.5 * (ps_store["color_diff"]["FUSE2"][phase][s][sh]["u"] +
                                           ps_store["texture_diff"]["FUSE2"][phase][s][sh]["u"]) for s in SEEDS])) for sh in SHAPES]
        loso[phase]["FUSE2_mean_above_ceiling"] = loso_summary(vals_mean)
        loso[phase]["FUSE2_mean_ceiling_excess_above_zero"] = loso_summary([v - CEIL for v in vals_mean])

    # ---- ADD2 additive bounds per block/target and aggregate ----
    max_block_nll_violation = 0.0
    add2_agg_u = {}
    for t in TARGETS:
        agg = aggregate_over_seeds(ps_store[t]["ADD2"]["raw"], "u", null=0.0)
        add2_agg_u[t] = agg["mean"]
        for s in SEEDS:
            sc = new_scores[t]["ADD2"][s]["raw"]
            for sh in SHAPES:
                for b in block_by_shape[sh]:
                    m = (arr["shape"] == sh) & (arr["block"] == b)
                    ww = arr["w"][m]; ww = ww / ww.sum()
                    nll = float(np.sum(ww * nll_rows(sc[m], arr["y"][t][m])))
                    max_block_nll_violation = max(max_block_nll_violation, LOG2 - nll)
    add2_checks = {"max_block_nll_violation_below_ln2": float(max_block_nll_violation),
                   "aggregate_u_means": add2_agg_u,
                   "identity_maxerr": float(max(arms_out[t2]["ADD2"][ph]["identity_maxerr"]["mean"]
                                                for t2 in TARGETS for ph in ("raw", "calibrated"))),
                   "pass": bool(max_block_nll_violation <= 1e-6 and all(v <= 1e-6 for v in add2_agg_u.values()))}

    # ---- manifest / metadata isolation checks ----
    manifest_ok = True
    imgsets = {}
    for role in ["fit", "selection", "calibration", "evaluation"]:
        rr = json.load(open(os.path.join(QDIR, f"{role}_blocks.json")))["rows"]
        if len(rr) != proto["data"]["manifests"][role]["n_rows"] or len(rr) % 32 != 0:
            manifest_ok = False
        imgsets[role] = set()
        for r in rr:
            imgsets[role].add(r["slot1_image_id"]); imgsets[role].add(r["slot2_image_id"])
    role_disjoint = all(len(imgsets[a] & imgsets[b]) == 0 for a, b in itertools.combinations(imgsets, 2))
    metadata_isolation = bool(features.shape == (25999, 512) and x1_eval.shape[1] == 512 and
                              sha_file(os.path.join(STAGE, "standardization_fit_unique_private_v1.npz")) == fr["standardization_sha256"] and
                              "model_sha256" in sel_meta[("color_diff", "ADD2", 42)] and
                              "slot1_feature_index" in open(os.path.join(P, "a3_8g_train.py")).read())
    manifest_ok = bool(manifest_ok and role_disjoint)

    # ---- controls / gates ----
    def control_bad(block_targets):
        bad = []
        for t, blk in block_targets.items():
            if isinstance(blk, dict) and "u" in blk:
                u = blk["u"]
                if u.get("p_dir", 1.0) < 0.05 and u["mean"] >= 0.01:
                    bad.append({"target": t, "mean_u": u["mean"], "p_dir": u["p_dir"]})
        return bad
    nuisance_bad = []
    for t in TARGETS:
        blk = nuisance[t]
        if blk["u"].get("p_dir", 1.0) < 0.05 and blk["u"]["mean"] >= 0.01:
            nuisance_bad.append({"target": t, "mean_u": blk["u"]["mean"], "p_dir": blk["u"]["p_dir"]})
    orient_bad = []
    for t in TARGETS:
        blk = orientation_null[t]
        if blk["u"].get("p_dir", 1.0) < 0.05 and blk["u"]["mean"] >= 0.01:
            orient_bad.append({"target": t, "mean_u": blk["u"]["mean"], "p_dir": blk["u"]["p_dir"]})
    shared_bad = [{"model": k, **v} for k, v in shared_check.items()
                  if not (v["acc_le_0_75"] and v["nll_ge_ln2_over_2"])]
    # gate checks
    gates = {
        "F1_feasibility_manifest_certificates": bool(feas["status"] == "A3_8G_FEASIBILITY_VERIFIED" and manifest_ok),
        "F1_metadata_isolation": bool(metadata_isolation),
        "F1_unimodal_zero_slot_bound": bool(unimodal_max_shape_u <= 1e-6),
        "F1_nuisance_only_null": bool(len(nuisance_bad) == 0),
        "F1_randomized_orientation_null": bool(len(orient_bad) == 0),
        "F2_add2_additive_bounds": bool(add2_checks["pass"]),
        "F3_frozen_shared_ceiling_certificate": bool(len(shared_bad) == 0),
    }
    gates["all_pass"] = bool(all(gates.values()))
    control_diag = {"unimodal_max_shape_u": float(unimodal_max_shape_u),
                    "unimodal_tolerance": 1e-6,
                    "nuisance_only_violations": nuisance_bad,
                    "orientation_null_violations": orient_bad,
                    "shared_ceiling_violations": shared_bad}

    # ---- verdict ----
    p1 = primary["P1_color_U"]["decision"]
    p2 = primary["P2_texture_U"]["decision"]
    p3 = primary["P3_equal_task_mean_above_shared_ceiling"]["decision"]
    if not gates["all_pass"]:
        overall = "A3_8G_INVALIDATED_GATE_FAILURE"
    elif p1 == "SUPPORTED_MEANINGFUL_U" and p2 == "SUPPORTED_MEANINGFUL_U" and p3 == "SUPPORTED_ABOVE_SHARED_CEILING":
        overall = "A3_8G_TARGET_SPECIFIC_UTILITY_SUPPORTED"
    elif p1 == "SUPPORTED_MEANINGFUL_U" and p2 == "SUPPORTED_MEANINGFUL_U":
        overall = "A3_8G_BOTH_TARGETS_NOT_ABOVE_SHARED_CEILING"
    elif (p1 == "SUPPORTED_MEANINGFUL_U") ^ (p2 == "SUPPORTED_MEANINGFUL_U"):
        overall = "A3_8G_PARTIAL_TARGET_UTILITY"
    else:
        overall = "A3_8G_PRIMARY_NOT_SUPPORTED"
    verdict = {
        "status": overall,
        "gates": gates,
        "primary_decisions": {"P1_color_U": p1, "P2_texture_U": p2,
                              "P3_equal_task_mean_above_shared_ceiling": p3},
        "calibrated_u_means": {t: calibrated_primary[t]["mean"] for t in TARGETS},
        "equal_task_mean_utility": primary["P3_equal_task_mean_above_shared_ceiling"]["mean"],
        "shared_ceiling_ln2_over_2": CEIL,
        "meaningfully_exceeds_shared_ceiling": bool(p3 == "SUPPORTED_ABOVE_SHARED_CEILING" and gates["all_pass"]),
        "no_causal_shortcut_exploitation_claim": True,
    }

    receipt = {
        "schema_version": "paper_a_a3_8g_analysis_v1",
        "status": "A3_8G_ANALYSIS_VERIFIED",
        "date": "2026-12-27",
        "protocol_sha256": sha_file(PROTO),
        "training_receipt_sha256": sha_file(TRAIN),
        "feasibility_receipt_sha256": sha_file(FEAS),
        "audit_receipt_sha256": sha_file(AUDIT),
        "freeze_receipt_sha256": sha_file(FREEZE),
        "checks": {
            "protocol_hash": True,
            "training_verified": True,
            "manifest_hashes": True,
            "model_forward_max_abs_error": float(max_forward_err),
            "prediction_recompute_ok": bool(max_forward_err <= 1e-5),
            "manifest_roles_disjoint": bool(role_disjoint),
            "manifest_rows_ok": bool(manifest_ok),
            "metadata_isolation": bool(metadata_isolation),
        },
        "primary": primary,
        "calibrated_primary": calibrated_primary,
        "arms": arms_out,
        "contrasts": contrasts,
        "frozen_a3_8f_on_blocks": {"arms": frozen, "shared_mean": frozen_shared_mean,
                                   "shared_ceiling_check": shared_check},
        "reciprocal_target": reciprocal,
        "controls": {"chance": {"nll": LOG2, "u": 0.0, "auroc": 0.5, "balanced_acc": 0.5, "acc": 0.5,
                                 "shared_mean_nll_ceiling": CEIL, "shared_mean_u_ceiling": CEIL,
                                 "conjunction_mean_accuracy": 0.75},
                     "unimodal_zero_slot": unimodal,
                     "nuisance_only": nuisance,
                     "nuisance_sensitivity": nuisance_strat,
                     "slot_swap": slot_swap,
                     "randomized_orientation": orientation_null,
                     "diagnostics": control_diag},
        "add2_additive_checks": add2_checks,
        "bootstrap": bootstrap,
        "leave_one_shape_out": loso,
        "verdict": verdict,
        "selected_models": {f"seed{s}_{t}_{a}": {k: sel_meta[(t, a, s)][k] for k in
                            ("target", "arm", "seed", "selected_lr", "selected_epoch", "selected_val_nll", "temperature")}
                            for t in TARGETS for a in ARMS for s in SEEDS},
        "elapsed_s": time.time() - t0, "cpu_s": time.process_time() - cpu0,
    }
    with open(OUT, "w") as fh:
        json.dump(receipt, fh, indent=2, sort_keys=True)
    print(json.dumps({
        "status": receipt["status"], "verdict": verdict,
        "primary": {k: {kk: v.get(kk) for kk in ("mean", "sd", "t", "p_dir", "p_dir_bonf",
                                                 "one_sided_bonf_ci_lower", "decision")}
                    for k, v in primary.items() if isinstance(v, dict) and "mean" in v},
        "add2": add2_checks, "controls": control_diag,
        "shared_check": shared_check,
        "cost": {"elapsed_s": receipt["elapsed_s"], "cpu_s": receipt["cpu_s"]},
    }, indent=2))


if __name__ == "__main__":
    main()
