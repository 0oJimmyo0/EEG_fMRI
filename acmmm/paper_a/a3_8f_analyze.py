"""A3-8F frozen analysis: metrics, shape-aware inference, controls and verdicts.

Reads frozen protocol/manifests, selected predictions/checkpoints and cached features.
No fitting, no selection changes, no downloads/installs. Evaluation labels are used
only for evaluation metrics/controls/verdicts, never for calibration/selection.
"""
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
STAGE = os.path.join(DATA, "paper_a-a3_8f")
QDIR = os.path.join(STAGE, "quartets")
PROTO = os.path.join(P, "A3_8F_FROZEN_PROTOCOL.json")
FREEZE = os.path.join(R, "A3_8F_FROZEN_PROTOCOL_RECEIPT.json")
FEAS = os.path.join(R, "A3_8F_FEASIBILITY_RECEIPT.json")
TRAIN_RECEIPT = os.path.join(R, "A3_8F_TRAINING_RECEIPT.json")
OUT = os.path.join(R, "A3_8F_ANALYSIS_RECEIPT.json")
SEEDS = [42, 1027, 3407, 67, 666]
ARMS = ["ADD2", "FUSE2"]
TASKS = ["color_mismatch", "texture_mismatch"]
SHAPES = list(range(10))
LOG2 = math.log(2.0)
EPS = 1e-12
BOOT_B = 2000
BOOT_SEED = 20261227
METRICS = ["nll", "u", "auroc", "balanced_acc", "acc", "exact4", "strict_rank",
           "c_bin", "B", "M", "mean_abs_s", "rms_s", "identity_maxerr"]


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


def wauroc(y, s, w):
    y = np.asarray(y, dtype=int); s = np.asarray(s, dtype=np.float64); w = np.asarray(w, dtype=np.float64)
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    Wp = w[pos].sum(); Wn = w[neg].sum()
    if Wp <= 0 or Wn <= 0:
        return float("nan")
    gt = (s[pos, None] > s[None, neg]).astype(float)
    eq = (s[pos, None] == s[None, neg]).astype(float)
    return float(np.sum(w[pos, None] * w[None, neg] * (gt + 0.5 * eq)) / (Wp * Wn))


def load_eval_rows():
    rows = json.load(open(os.path.join(QDIR, "evaluation_rectangles.json")))["rows"]
    arr = {
        "role": [r["role"] for r in rows],
        "task": np.asarray([r["task"] for r in rows]),
        "shape": np.asarray([r["shape"] for r in rows], dtype=int),
        "rect": np.asarray([r["rectangle_index"] for r in rows], dtype=int),
        "orientation": np.asarray([r["orientation"] for r in rows], dtype=int),
        "pair_pos": np.asarray([r["pair_position"] for r in rows], dtype=int),
        "y": np.asarray([r["y_bin"] for r in rows], dtype=int),
        "w": np.asarray([r["weight_shape_equal"] for r in rows], dtype=np.float64),
        "f1": np.asarray([r["slot1_feature_index"] for r in rows], dtype=np.int64),
        "f2": np.asarray([r["slot2_feature_index"] for r in rows], dtype=np.int64),
        "slot1_id": [r["slot1_image_id"] for r in rows],
        "slot2_id": [r["slot2_image_id"] for r in rows],
    }
    return rows, arr


def metrics_by_shape(arr, s, task_filter=None, y_override=None, mask_override=None):
    """Compute shape-level weighted metrics for one task or combined (task_filter=None)."""
    s = np.asarray(s, dtype=np.float64)
    y_all = arr["y"].copy() if y_override is None else np.asarray(y_override, dtype=int)
    base_mask = np.ones(len(s), dtype=bool)
    if task_filter is not None:
        base_mask &= (arr["task"] == task_filter)
    if mask_override is not None:
        base_mask &= np.asarray(mask_override, dtype=bool)
    out = {}
    for shape in SHAPES:
        m = base_mask & (arr["shape"] == shape)
        if not np.any(m):
            continue
        yy = y_all[m]; ss = s[m]; ww = arr["w"][m]
        ww = ww / ww.sum()
        nll = float(np.sum(ww * nll_rows(ss, yy)))
        u = LOG2 - nll
        pred = (ss >= 0.0).astype(int)
        acc = float(np.sum(ww * (pred == yy)))
        pos = yy == 1; neg = yy == 0
        tpr = float(np.sum(ww[pos] * (pred[pos] == 1)) / np.sum(ww[pos])) if np.any(pos) else float("nan")
        tnr = float(np.sum(ww[neg] * (pred[neg] == 0)) / np.sum(ww[neg])) if np.any(neg) else float("nan")
        bal = float(0.5 * (tpr + tnr)) if not (math.isnan(tpr) or math.isnan(tnr)) else float("nan")
        auroc = wauroc(yy, ss, ww)
        # orientation-level 2x2 groups: group key (task, rectangle, orientation)
        task_idx = arr["task"][m]
        rect_idx = arr["rect"][m]
        ori_idx = arr["orientation"][m]
        pp_idx = arr["pair_pos"][m]
        gkey = collections.defaultdict(list)
        for j in range(len(yy)):
            gkey[(str(task_idx[j]), int(rect_idx[j]), int(ori_idx[j]))].append(j)
        c_list = []; b_list = []; m_list = []; strict_list = []; exact_list = []
        acc_g_list = []; bal_g_list = []; wg_list = []; id_err = 0.0
        for key, idxs in gkey.items():
            if len(idxs) != 4:
                raise RuntimeError(f"group size {len(idxs)} {key}")
            idxs = sorted(idxs, key=lambda j: int(pp_idx[j]))
            if [int(pp_idx[j]) for j in idxs] != [0, 1, 2, 3]:
                raise RuntimeError(f"pair positions {key}")
            sg = ss[idxs]; yg = yy[idxs]; wg = ww[idxs]
            wg = wg / wg.sum()
            pos_g = yg == 1; neg_g = yg == 0
            if int(pos_g.sum()) != 2 or int(neg_g.sum()) != 2:
                raise RuntimeError(f"label balance {key} {yg}")
            cq = float(np.sum(sg[pos_g]) - np.sum(sg[neg_g]))
            b = cq / 8.0
            mg = float(np.mean(logcosh_np(sg / 2.0)))
            strict = 1.0 if float(np.min(sg[pos_g])) > float(np.max(sg[neg_g])) else 0.0
            pg = (sg >= 0.0).astype(int)
            exact = 1.0 if np.all(pg == yg) else 0.0
            accg = float(np.mean(pg == yg))
            tprg = float(np.mean(pg[pos_g] == 1)); tnrg = float(np.mean(pg[neg_g] == 0))
            balg = 0.5 * (tprg + tnrg)
            wgroup = float(np.sum(ww[idxs]))
            le_direct = float(np.mean(nll_rows(sg, yg)))
            le_formula = LOG2 - cq / 8.0 + mg
            id_err = max(id_err, abs(le_direct - le_formula))
            c_list.append(cq); b_list.append(b); m_list.append(mg)
            strict_list.append(strict); exact_list.append(exact)
            acc_g_list.append(accg); bal_g_list.append(balg); wg_list.append(wgroup)
        wg_arr = np.asarray(wg_list, dtype=float)
        if wg_arr.sum() <= 0:
            raise RuntimeError("zero group weights")
        wg_arr = wg_arr / wg_arr.sum()
        def wavg(vals):
            return float(np.sum(wg_arr * np.asarray(vals, dtype=float)))
        out[shape] = {
            "nll": nll, "u": u, "auroc": auroc, "balanced_acc": bal, "acc": acc,
            "exact4": wavg(exact_list), "strict_rank": wavg(strict_list),
            "c_bin": wavg(c_list), "B": wavg(b_list), "M": wavg(m_list),
            "mean_abs_s": float(np.sum(ww * np.abs(ss))),
            "rms_s": float(math.sqrt(float(np.sum(ww * ss * ss)))),
            "identity_maxerr": float(id_err),
            "group_acc": wavg(acc_g_list), "group_bal_acc": wavg(bal_g_list),
        }
    return out


def aggregate_shape(shape_vals, null=0.0, one_sided=False, m_bonf=None):
    a = np.asarray(shape_vals, dtype=np.float64)
    n = len(a); df = n - 1
    mean = float(a.mean()); sd = float(a.std(ddof=1)); se = sd / math.sqrt(n)
    if se > 0:
        tstat = (mean - null) / se
        p_two = float(2.0 * student_t.sf(abs(tstat), df=df))
        crit = float(student_t.ppf(0.975, df=df))
        ci = [mean - crit * se, mean + crit * se]
        p_dir = float(student_t.sf(tstat, df=df)) if one_sided else p_two
        if one_sided and m_bonf is not None:
            p_dir_b = min(1.0, m_bonf * p_dir)
            crit_b = float(student_t.ppf(1.0 - 0.05 / m_bonf, df=df))
            lower_b = mean - crit_b * se; upper_b = mean + crit_b * se
        else:
            p_dir_b = None; lower_b = None; upper_b = None
    else:
        tstat = 0.0 if mean == null else math.copysign(float("inf"), mean - null)
        p_two = 1.0 if mean == null else 0.0
        p_dir = p_two if not one_sided else (0.0 if mean > null else (1.0 if mean < null else 1.0))
        ci = [mean, mean]; lower_b = None; upper_b = None; p_dir_b = None
    # exact one-sided sign-flip sensitivity for null=0 (2^10 sign patterns)
    if null == 0.0 and n <= 12:
        if se == 0 and mean == 0:
            p_sign = 1.0
        else:
            cnt = 0; tot = 0
            for signs in itertools.product((-1.0, 1.0), repeat=n):
                val = float(np.mean(np.asarray(signs) * a))
                if val >= mean - 1e-15:
                    cnt += 1
                tot += 1
            p_sign = float(cnt / tot)
    else:
        p_sign = None
    res = {"mean": mean, "sd": sd, "se": se, "df": int(df), "null": float(null), "t": tstat,
           "p_two": p_two, "ci95": ci, "shape_means": [float(x) for x in a]}
    if one_sided:
        res["p_dir"] = p_dir
        res["p_signflip_dir"] = p_sign
        if p_dir_b is not None:
            res["m_bonf"] = int(m_bonf)
            res["p_dir_bonf"] = p_dir_b
            res["one_sided_bonf_ci_lower"] = lower_b
            res["one_sided_bonf_ci_upper"] = upper_b
    else:
        res["p_two"] = p_two
    return res


def aggregate_over_seeds(per_seed_shape, metric, null=0.0, one_sided=False, m_bonf=None):
    # per_seed_shape: seed -> shape -> {metric:value}
    shapes = sorted(per_seed_shape[SEEDS[0]].keys())
    vals = [float(np.mean([per_seed_shape[s][sh][metric] for s in SEEDS])) for sh in shapes]
    out = aggregate_shape(vals, null=null, one_sided=one_sided, m_bonf=m_bonf)
    out["seed_overall_means"] = [float(np.mean([per_seed_shape[s][sh][metric] for sh in shapes])) for s in SEEDS]
    return out


def primary_decision(agg):
    lb = agg.get("one_sided_bonf_ci_lower")
    if agg.get("p_dir_bonf") is not None and agg["p_dir_bonf"] < 0.05 and agg["mean"] >= 0.01 and lb is not None and lb > 0:
        return "SUPPORTED_MEANINGFUL_U"
    if agg.get("p_dir_bonf") is not None and agg["p_dir_bonf"] < 0.05 and 0.0 < agg["mean"] < 0.01:
        return "DETECTED_BELOW_MEANINGFUL_MARGIN"
    return "NOT_SUPPORTED"


def main():
    t0 = time.time(); cpu0 = time.process_time()
    proto = json.load(open(PROTO)); fr = json.load(open(FREEZE)); feas = json.load(open(FEAS))
    tr = json.load(open(TRAIN_RECEIPT))
    assert sha_file(PROTO) == fr["protocol_sha256"]
    assert tr["status"] == "A3_8F_TRAINING_VERIFIED"
    assert feas["status"] == "A3_8F_FEASIBILITY_VERIFIED"
    for role, m in proto["data"]["manifests"].items():
        assert sha_file(os.path.join(STAGE, "quartets", f"{role}_rectangles.json")) == m["sha256"] == \
            feas["manifests"][role]["sha256"]
    rows, arr = load_eval_rows()
    n_eval = len(arr["y"])
    # load selected predictions and verify y alignment
    scores = {arm: {} for arm in ARMS}  # arm -> seed -> {"raw":s, "cal":s/T, "logits":z, "T":T}
    sel_meta = {}
    for arm in ARMS:
        for seed in SEEDS:
            mp = os.path.join(STAGE, "selected", f"seed{seed}_{arm}.json")
            meta = json.load(open(mp))
            sel_meta[(arm, seed)] = meta
            npz = np.load(os.path.join(STAGE, "selected", f"seed{seed}_{arm}.npz"))
            assert np.array_equal(npz["y_bin_evaluation"].astype(int), arr["y"])
            s = npz["s_evaluation"].astype(np.float64)
            z = npz["logits_evaluation"].astype(np.float64)
            assert np.max(np.abs((z[:, 1] - z[:, 0]) - s)) <= 1e-9
            T = float(meta["temperature"])
            scores[arm][seed] = {"raw": s, "cal": s / T, "logits": z, "T": T, "meta": meta}

    # verify predictions recomputed from stored model states on evaluation features
    fz = np.load(os.path.join(STAGE, "coMM_content_unique_features_private_v1.npz"))
    features = fz["features"].astype(np.float32)
    sz = np.load(os.path.join(STAGE, "standardization_fit_unique_private_v1.npz"))
    mu = sz["mu"].astype(np.float32); sd = sz["sd"].astype(np.float32)
    assert sha_file(os.path.join(STAGE, "standardization_fit_unique_private_v1.npz")) == fr["standardization_sha256"]
    std_features = ((features - mu[None, :]) / sd[None, :]).astype(np.float32)
    x1_eval = std_features[arr["f1"]]; x2_eval = std_features[arr["f2"]]

    def load_model(arm, seed):
        meta = sel_meta[(arm, seed)]
        state_path = os.path.join(DATA, meta["model_relative"])
        assert sha_file(state_path) == meta["model_sha256"]
        state = torch.load(state_path, map_location="cpu")
        model = C8.ArmModel(arm); model.load_state_dict(state); model.eval()
        return model

    zero_scores = {arm: {seed: {} for seed in SEEDS} for arm in ARMS}
    swap_scores = {arm: {seed: {} for seed in SEEDS} for arm in ARMS}
    model_forward_maxerr = 0.0
    slot_swap_gaps = {arm: [] for arm in ARMS}
    with torch.no_grad():
        tx1 = torch.as_tensor(x1_eval, dtype=torch.float32)
        tx2 = torch.as_tensor(x2_eval, dtype=torch.float32)
        tz = torch.zeros_like(tx1)
        for arm in ARMS:
            for seed in SEEDS:
                model = load_model(arm, seed)
                z = model(tx1, tx2).numpy().astype(np.float64)
                model_forward_maxerr = max(model_forward_maxerr,
                                           float(np.max(np.abs(z - scores[arm][seed]["logits"]))))
                zs = model(tx2, tx1).numpy().astype(np.float64)
                s_swap = (zs[:, 1] - zs[:, 0]).astype(np.float64)
                zz1 = model(tz, tx2).numpy().astype(np.float64)
                s_z1 = (zz1[:, 1] - zz1[:, 0]).astype(np.float64)
                zz2 = model(tx1, tz).numpy().astype(np.float64)
                s_z2 = (zz2[:, 1] - zz2[:, 0]).astype(np.float64)
                swap_scores[arm][seed]["swap"] = s_swap
                zero_scores[arm][seed]["slot1_zero"] = s_z1
                zero_scores[arm][seed]["slot2_zero"] = s_z2
                slot_swap_gaps[arm].append({
                    "seed": seed,
                    "mean_abs_s_minus_swap": float(np.mean(np.abs(scores[arm][seed]["raw"] - s_swap))),
                    "max_abs_s_minus_swap": float(np.max(np.abs(scores[arm][seed]["raw"] - s_swap))),
                })
    assert model_forward_maxerr <= 1e-5, model_forward_maxerr

    # ---- arm metrics per task/phase, per seed -> shape, then aggregate ----
    arms_out = {}; per_seed_shape_store = {}
    for arm in ARMS:
        arms_out[arm] = {}; per_seed_shape_store[arm] = {}
        for phase in ("raw", "calibrated"):
            arms_out[arm][phase] = {}
            per_seed_shape_store[arm][phase] = {}
            for task_filter in [None] + TASKS:
                tname = "combined" if task_filter is None else task_filter
                ps = {}
                for seed in SEEDS:
                    s = scores[arm][seed]["raw"] if phase == "raw" else scores[arm][seed]["cal"]
                    ps[seed] = metrics_by_shape(arr, s, task_filter=task_filter)
                per_seed_shape_store[arm][phase][tname] = ps
                block = {}
                for met in METRICS:
                    null = LOG2 if met == "nll" else (0.0 if met in ("u", "c_bin", "B", "M") else (0.5 if met in ("auroc", "balanced_acc", "acc", "exact4", "strict_rank") else 0.0))
                    # report aggregate descriptive; primary shape U handled separately
                    block[met] = aggregate_over_seeds(ps, met, null=null, one_sided=False)
                arms_out[arm][phase][tname] = block
    # primary U(FUSE2) raw per task with m=2
    primary = {"arms": {}, "decisions": {}, "margin": 0.01}
    for arm in ARMS:
        primary["arms"][arm] = {}
        for task in TASKS:
            agg = aggregate_over_seeds(per_seed_shape_store[arm]["raw"][task], "u", null=0.0,
                                       one_sided=True, m_bonf=2)
            if arm == "FUSE2":
                agg["decision"] = primary_decision(agg)
            else:
                agg["decision"] = "ADDITIVE_CONTROL_NOT_PRIMARY"
            primary["arms"][arm][task] = agg
        # combined equal-task descriptive
        ps = {seed: {} for seed in SEEDS}
        for seed in SEEDS:
            for sh in SHAPES:
                ps[seed][sh] = {"u": float(np.mean([per_seed_shape_store[arm]["raw"][t][seed][sh]["u"] for t in TASKS]))}
        primary["arms"][arm]["combined"] = aggregate_over_seeds(ps, "u", null=0.0, one_sided=True, m_bonf=None)
        if arm == "FUSE2":
            for task in TASKS:
                primary["decisions"][task] = primary["arms"][arm][task]["decision"]
    # calibrated U FUSE2 per task aggregates (for extension rule)
    for task in TASKS:
        primary["arms"]["FUSE2"].setdefault("calibrated_u", {})[task] = \
            aggregate_over_seeds(per_seed_shape_store["FUSE2"]["calibrated"][task], "u", null=0.0, one_sided=False)

    # ---- FUSE2-ADD2 paired shape contrasts ----
    contrasts = {"FUSE2_minus_ADD2": {"raw": {}, "calibrated": {}}}
    for phase in ("raw", "calibrated"):
        for task_filter in [None] + TASKS:
            tname = "combined" if task_filter is None else task_filter
            diffs = []
            per_seed_seed_avg_diff = []
            for sh in SHAPES:
                v = float(np.mean([per_seed_shape_store["FUSE2"][phase][tname][s][sh]["u"] for s in SEEDS]) -
                          np.mean([per_seed_shape_store["ADD2"][phase][tname][s][sh]["u"] for s in SEEDS]))
                diffs.append(v)
            agg = aggregate_shape(diffs, null=0.0, one_sided=False)
            if tname in TASKS:
                agg["p_bonf_m4"] = min(1.0, 4.0 * agg["p_two"])
            contrasts["FUSE2_minus_ADD2"][phase][tname] = agg

    # ---- orientations, slot-swap control ----
    slot_swap = {"orientation_metrics": {}, "gaps": slot_swap_gaps}
    for arm in ARMS:
        slot_swap["orientation_metrics"][arm] = {}
        for ori in (0, 1):
            mask_ori = arr["orientation"] == ori
            block = {}
            for task in TASKS:
                ps = {}
                for seed in SEEDS:
                    ps[seed] = metrics_by_shape(arr, scores[arm][seed]["raw"], task_filter=task,
                                                mask_override=mask_ori)
                block[task] = {met: aggregate_over_seeds(ps, met, null=0.0 if met in ("u",) else
                                                         (LOG2 if met == "nll" else 0.5))
                               for met in ("nll", "u", "auroc", "balanced_acc", "exact4", "strict_rank", "c_bin")}
            # combined
            ps = {}
            for seed in SEEDS:
                ps[seed] = metrics_by_shape(arr, scores[arm][seed]["raw"], task_filter=None, mask_override=mask_ori)
            block["combined"] = {met: aggregate_over_seeds(ps, met, null=0.0 if met in ("u",) else
                                                           (LOG2 if met == "nll" else 0.5))
                                 for met in ("nll", "u", "auroc", "balanced_acc", "exact4", "strict_rank", "c_bin")}
            slot_swap["orientation_metrics"][arm][f"orientation_{ori}"] = block
    # orientation U difference orientation0 - orientation1 per task
    slot_swap["orientation_u_difference"] = {}
    for arm in ARMS:
        for task in TASKS:
            slot_swap["orientation_u_difference"].setdefault(arm, {})[task] = {
                "mean": float(slot_swap["orientation_metrics"][arm]["orientation_0"][task]["u"]["mean"] -
                              slot_swap["orientation_metrics"][arm]["orientation_1"][task]["u"]["mean"])}

    # ---- unimodal zero-slot controls ----
    unimodal = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for slot in ("slot1_zero", "slot2_zero"):
            block = {}
            max_shape_u = -1e9
            for task_filter in [None] + TASKS:
                tname = "combined" if task_filter is None else task_filter
                ps = {}
                for seed in SEEDS:
                    ps[seed] = metrics_by_shape(arr, zero_scores[arm][seed][slot], task_filter=task_filter)
                agg_u = aggregate_over_seeds(ps, "u", null=0.0, one_sided=False)
                nll = aggregate_over_seeds(ps, "nll", null=LOG2, one_sided=False)
                max_shape_u = max(max_shape_u, max(agg_u["shape_means"]))
                block[tname] = {
                    "u": agg_u, "nll": nll,
                    "auroc": aggregate_over_seeds(ps, "auroc", null=0.5),
                    "balanced_acc": aggregate_over_seeds(ps, "balanced_acc", null=0.5),
                    "exact4": aggregate_over_seeds(ps, "exact4", null=0.5),
                    "strict_rank": aggregate_over_seeds(ps, "strict_rank", null=0.5),
                }
            block["max_shape_u"] = float(max_shape_u)
            unimodal[arm][slot] = block
    unimodal_max_shape_u = max(unimodal[a][slot]["max_shape_u"] for a in ARMS for slot in ("slot1_zero", "slot2_zero"))

    # ---- nuisance-only metadata lookup (shape + unordered source-seed pair; Laplace+1) ----
    fz_hash = [str(x) for x in fz["image_hash"]]
    fz_seed = [int(x) for x in fz["source_seed"]]
    hash_to_seed = {h: s for h, s in zip(fz_hash, fz_seed)}
    fit_rows = json.load(open(os.path.join(QDIR, "fit_rectangles.json")))["rows"]
    counts = collections.defaultdict(lambda: [0, 0])  # pos, neg
    glob = [0, 0]
    for r in fit_rows:
        s1 = hash_to_seed[r["slot1_image_id"]]; s2 = hash_to_seed[r["slot2_image_id"]]
        key = (int(r["shape"]), min(s1, s2), max(s1, s2))
        if int(r["y_bin"]) == 1:
            counts[key][0] += 1; glob[0] += 1
        else:
            counts[key][1] += 1; glob[1] += 1
    p_global = (glob[0] + 1.0) / (glob[0] + glob[1] + 2.0)
    p_nuis = np.zeros(n_eval, dtype=np.float64)
    seen = 0
    for i in range(n_eval):
        s1 = hash_to_seed[arr["slot1_id"][i]]; s2 = hash_to_seed[arr["slot2_id"][i]]
        key = (int(arr["shape"][i]), min(s1, s2), max(s1, s2))
        if key in counts:
            p_nuis[i] = (counts[key][0] + 1.0) / (counts[key][0] + counts[key][1] + 2.0)
            seen += 1
        else:
            p_nuis[i] = p_global
    p_nuis = np.clip(p_nuis, 1e-12, 1.0 - 1e-12)
    s_nuis = np.log(p_nuis / (1.0 - p_nuis))
    nuisance = {}
    for task_filter in [None] + TASKS:
        tname = "combined" if task_filter is None else task_filter
        sm = metrics_by_shape(arr, s_nuis, task_filter=task_filter)
        null = LOG2 if False else None
        block = {}
        for met in ["nll", "u", "auroc", "balanced_acc", "acc", "exact4", "strict_rank", "c_bin", "B", "M"]:
            vals = [sm[sh][met] for sh in SHAPES]
            nullv = 0.0 if met in ("u", "c_bin", "B", "M") else (LOG2 if met == "nll" else 0.5)
            block[met] = aggregate_shape(vals, null=nullv, one_sided=(met == "u"), m_bonf=None)
        nuisance[tname] = block
    nuisance["details"] = {"fit_lookup_key": "(shape, min(source_seed), max(source_seed))",
                           "smoothing": "Laplace(+1)", "global_fallback_p": float(p_global),
                           "fit_unique_keys": len(counts), "eval_rows_with_seen_key": int(seen),
                           "eval_rows": int(n_eval)}
    # excluded filename-token oracle audit: filenames encode shape_texture_color;
    # target attributes determine every pair label exactly. Verify label rule from manifest attrs.
    oracle_correct = 0
    for r in rows:
        # pair label is a deterministic function of target attributes via pair_code:
        # same-color/same-texture pairs are label 0; different-both pairs label 1.
        code = r["pair_code"]
        if r["task"] == "color_mismatch":
            pred = 0 if code in ("AC", "CA", "BD", "DB") else 1
        else:
            pred = 0 if code in ("AB", "BA", "CD", "DC") else 1
        if pred == int(r["y_bin"]):
            oracle_correct += 1
    nuisance["filename_token_oracle_excluded"] = {
        "status": "EXCLUDED_FROM_MODEL_AND_LEGITIMATE_CONTROLS",
        "audit": "Filename tokens encode shape_texture_color; target attributes determine every pair label exactly (100% oracle). Model inputs use only 512-D image features; target metadata/filenames/seed IDs excluded.",
        "target_metadata_oracle_accuracy": float(oracle_correct / n_eval),
    }

    # ---- randomized orientation null ----
    n_rect_eval = int(arr["rect"].max()) + 1
    rect_ids = sorted(set(int(x) for x in arr["rect"]))
    assert len(rect_ids) == n_rect_eval  # canonical global rectangle_index 0..n-1
    task_col = {t: i for i, t in enumerate(TASKS)}
    orient_null_vals = {task: {m: {sh: [] for sh in SHAPES} for m in METRICS} for task in TASKS}
    for mask_seed in SEEDS:
        rng = np.random.default_rng(int(mask_seed) + 800000)
        bits = rng.integers(0, 2, size=(n_rect_eval, len(TASKS)))
        # build y_prime per model seed (same flip mask across model seeds for this mask index)
        for model_seed in SEEDS:
            yp = arr["y"].copy()
            for i in range(n_eval):
                if bits[int(arr["rect"][i]), task_col[str(arr["task"][i])]] == 1:
                    yp[i] = 1 - yp[i]
            for task in TASKS:
                sm = metrics_by_shape(arr, scores["FUSE2"][model_seed]["raw"], task_filter=task, y_override=yp)
                for met in METRICS:
                    for sh in SHAPES:
                        orient_null_vals[task][met][sh].append(sm[sh][met])
    orientation_null = {}
    for task in TASKS:
        block = {}
        for met in METRICS:
            vals = [float(np.mean(orient_null_vals[task][met][sh])) for sh in SHAPES]
            nullv = 0.0 if met in ("u", "c_bin", "B", "M") else (LOG2 if met == "nll" else 0.5)
            block[met] = aggregate_shape(vals, null=nullv, one_sided=(met == "u"), m_bonf=None)
        orientation_null[task] = block
    orientation_null["details"] = {
        "masks": SEEDS, "mask_seed_rule": "numpy.random.default_rng(r+800000).integers(0,2,size=(n_rect_eval,2))",
        "model_seeds": SEEDS, "n_combos": 25, "arm": "FUSE2 raw",
        "preserves": "within rectangle-task flip y->1-y on all 8 oriented rows; each image retains one label-0 and one label-1 pair",
    }

    # ---- quartet/rectangle bootstrap (B=2000, shape-stratified, preserves task dependence) ----
    # precompute per-rectangle per-task per-seed orientation-averaged U for each arm/phase
    rect_by_shape = {sh: sorted(set(int(x) for x in arr["rect"][arr["shape"] == sh])) for sh in SHAPES}
    rect_index = {sh: {r: i for i, r in enumerate(rect_by_shape[sh])} for sh in SHAPES}
    # group by rect-task-orientation once
    group_idx = collections.defaultdict(list)
    for i in range(n_eval):
        group_idx[(str(arr["task"][i]), int(arr["rect"][i]), int(arr["orientation"][i]))].append(i)
    rect_u = {}
    for arm in ARMS:
        rect_u[arm] = {}
        for phase in ("raw", "calibrated"):
            rect_u[arm][phase] = {}
            for seed in SEEDS:
                s = scores[arm][seed]["raw"] if phase == "raw" else scores[arm][seed]["cal"]
                per_task_rect = {t: {sh: np.zeros(len(rect_by_shape[sh]), dtype=float) for sh in SHAPES} for t in TASKS}
                for task in TASKS:
                    # average U over two orientations per rectangle
                    accum = {sh: np.zeros(len(rect_by_shape[sh]), dtype=float) for sh in SHAPES}
                    for ori in (0, 1):
                        for (tk, rid, o), idxs in group_idx.items():
                            if tk != task or o != ori:
                                continue
                            idxs = sorted(idxs, key=lambda j: int(arr["pair_pos"][j]))
                            sg = s[idxs]; yg = arr["y"][idxs]; ww = arr["w"][idxs]; ww = ww / ww.sum()
                            nll = float(np.sum(ww * nll_rows(sg, yg)))
                            u = LOG2 - nll
                            sh = int(arr["shape"][idxs[0]])
                            accum[sh][rect_index[sh][rid]] += 0.5 * u
                    per_task_rect[task] = accum
                rect_u[arm][phase][seed] = per_task_rect
    # seed-average per rectangle
    rect_u_mean = {}
    for arm in ARMS:
        rect_u_mean[arm] = {}
        for phase in ("raw", "calibrated"):
            rect_u_mean[arm][phase] = {}
            for task in TASKS:
                rect_u_mean[arm][phase][task] = {
                    sh: np.mean([rect_u[arm][phase][seed][task][sh] for seed in SEEDS], axis=0)
                    for sh in SHAPES
                }
            rect_u_mean[arm][phase]["combined"] = {
                sh: 0.5 * (rect_u_mean[arm][phase][TASKS[0]][sh] + rect_u_mean[arm][phase][TASKS[1]][sh])
                for sh in SHAPES
            }
    boot_metrics = {}
    for arm in ARMS + ["cont"]:
        for phase in ("raw", "calibrated"):
            for task in TASKS + ["combined"]:
                boot_metrics[(arm, phase, task)] = np.zeros(BOOT_B, dtype=np.float64)
    rng_boot = np.random.default_rng(BOOT_SEED)
    for b in range(BOOT_B):
        # draw shared indices per shape
        samples = {}
        for sh in SHAPES:
            n = len(rect_by_shape[sh])
            idx = rng_boot.integers(0, n, size=n)
            samples[sh] = idx
        def mean_u(arm, phase, task):
            vals = []
            for sh in SHAPES:
                v = rect_u_mean[arm][phase][task][sh][samples[sh]]
                vals.append(float(v.mean()))
            return float(np.mean(vals))
        for phase in ("raw", "calibrated"):
            for task in TASKS + ["combined"]:
                f = mean_u("FUSE2", phase, task)
                a = mean_u("ADD2", phase, task)
                boot_metrics[("FUSE2", phase, task)][b] = f
                boot_metrics[("cont", phase, task)][b] = f - a
    bootstrap = {"B": BOOT_B, "seed": BOOT_SEED, "unit": "rectangle within shape (both tasks/orientations kept together)", "results": {}}
    for arm in ARMS:
        bootstrap["results"][arm] = {}
        for phase in ("raw", "calibrated"):
            bootstrap["results"][arm][phase] = {}
            for task in TASKS + ["combined"]:
                arrb = boot_metrics[(arm, phase, task)]
                bootstrap["results"][arm][phase][task] = {
                    "mean": float(arrb.mean()),
                    "ci95_percentile": [float(np.percentile(arrb, 2.5)), float(np.percentile(arrb, 97.5))],
                    "one_sided_95_lower_p5": float(np.percentile(arrb, 5.0)),
                }
    bootstrap["results"]["FUSE2_minus_ADD2"] = {}
    for phase in ("raw", "calibrated"):
        bootstrap["results"]["FUSE2_minus_ADD2"][phase] = {}
        for task in TASKS + ["combined"]:
            arrb = boot_metrics[("cont", phase, task)]
            bootstrap["results"]["FUSE2_minus_ADD2"][phase][task] = {
                "mean": float(arrb.mean()),
                "ci95_percentile": [float(np.percentile(arrb, 2.5)), float(np.percentile(arrb, 97.5))],
                "one_sided_95_lower_p5": float(np.percentile(arrb, 5.0)),
            }

    # ---- leave-one-shape-out ----
    loso = {}
    for arm in ARMS:
        loso[arm] = {}
        for phase in ("raw", "calibrated"):
            loso[arm][phase] = {}
            for task_filter in [None] + TASKS:
                tname = "combined" if task_filter is None else task_filter
                vals = []
                for sh in SHAPES:
                    vals.append(float(np.mean([per_seed_shape_store[arm][phase][tname][s][sh]["u"] for s in SEEDS])))
                loo = []
                for i in range(10):
                    loo.append(float(np.mean([vals[j] for j in range(10) if j != i])))
                # descriptive t over remaining shapes per left-out? report summary of loo values
                loso[arm][phase][tname] = {
                    "full_mean": float(np.mean(vals)),
                    "loo_min": float(min(loo)), "loo_max": float(max(loo)),
                    "loo_values": loo, "all_positive": bool(all(v > 0 for v in loo)),
                    "all_negative": bool(all(v < 0 for v in loo)),
                }
    # FUSE2-ADD2 LOSO
    loso["FUSE2_minus_ADD2"] = {}
    for phase in ("raw", "calibrated"):
        loso["FUSE2_minus_ADD2"][phase] = {}
        for task_filter in [None] + TASKS:
            tname = "combined" if task_filter is None else task_filter
            diffs = []
            for sh in SHAPES:
                diffs.append(float(np.mean([per_seed_shape_store["FUSE2"][phase][tname][s][sh]["u"] for s in SEEDS]) -
                                   np.mean([per_seed_shape_store["ADD2"][phase][tname][s][sh]["u"] for s in SEEDS])))
            loo = [float(np.mean([diffs[j] for j in range(10) if j != i])) for i in range(10)]
            loso["FUSE2_minus_ADD2"][phase][tname] = {
                "full_mean": float(np.mean(diffs)), "loo_min": float(min(loo)), "loo_max": float(max(loo)),
                "loo_values": loo, "all_positive": bool(all(v > 0 for v in loo)),
            }

    # ---- ADD2 algebraic certificate checks on evaluation ----
    add2_checks = {}
    max_abs_cq = 0.0; max_group_u_add2 = -1e9; max_nll_violation = 0.0
    strict_any = 0.0
    for seed in SEEDS:
        s_add = scores["ADD2"][seed]["raw"]
        for task in TASKS:
            for ori in (0, 1):
                for (tk, rid, o), idxs in group_idx.items():
                    if tk != task or o != ori:
                        continue
                    idxs = sorted(idxs, key=lambda j: int(arr["pair_pos"][j]))
                    sg = s_add[idxs]; yg = arr["y"][idxs]; ww = arr["w"][idxs]; ww = ww / ww.sum()
                    cq = float(np.sum(sg[yg == 1]) - np.sum(sg[yg == 0]))
                    max_abs_cq = max(max_abs_cq, abs(cq))
                    nll_g = float(np.sum(ww * nll_rows(sg, yg)))
                    max_nll_violation = max(max_nll_violation, LOG2 - nll_g)
                    max_group_u_add2 = max(max_group_u_add2, LOG2 - nll_g)
                    pos = yg == 1; neg = yg == 0
                    if float(np.min(sg[pos])) > float(np.max(sg[neg])):
                        strict_any += 1
    add2_u_means = {task: arms_out["ADD2"]["raw"][task]["u"]["mean"] for task in TASKS}
    add2_strict_means = {task: arms_out["ADD2"]["raw"][task]["strict_rank"]["mean"] for task in TASKS}
    add2_checks = {
        "max_abs_per_group_Cq": float(max_abs_cq),
        "max_group_NLL_violation_below_ln2": float(max_nll_violation),
        "max_group_U": float(max_group_u_add2),
        "strict_rank_any_count": float(strict_any),
        "aggregate_u_means": add2_u_means,
        "aggregate_strict_rank_means": add2_strict_means,
        "identity_maxerr_all": float(max(arms_out["ADD2"][ph][tn]["identity_maxerr"]["mean"]
                                         for ph in ("raw", "calibrated") for tn in TASKS + ["combined"])),
        "pass": bool(max_abs_cq <= 1e-5 and max_nll_violation <= 1e-6 and strict_any == 0),
    }

    # ---- manifest / split / metadata isolation checks for gates ----
    manifest_ok = True
    role_imgsets = {}
    for role in ["fit", "selection", "calibration", "evaluation"]:
        rows_role = json.load(open(os.path.join(QDIR, f"{role}_rectangles.json")))["rows"]
        imgs = set()
        for r in rows_role:
            imgs.add(r["slot1_image_id"]); imgs.add(r["slot2_image_id"])
        role_imgsets[role] = imgs
        if len(rows_role) % 16 != 0:
            manifest_ok = False
    role_disjoint = all(len(role_imgsets[a] & role_imgsets[b]) == 0
                        for a, b in itertools.combinations(role_imgsets, 2))
    manifest_ok = bool(manifest_ok and role_disjoint and len(role_imgsets["fit"]) == 4 * 3573
                       and len(role_imgsets["selection"]) == 4 * 1184
                       and len(role_imgsets["calibration"]) == 4 * 1193
                       and len(role_imgsets["evaluation"]) == 4 * 484)
    metadata_isolation = bool(features.shape == (25999, 512) and x1_eval.shape[1] == 512 and
                              "model_sha256" in scores["ADD2"][SEEDS[0]]["meta"] and
                              sha_file(os.path.join(STAGE, "standardization_fit_unique_private_v1.npz")) == fr["standardization_sha256"])
    # static input-key audit of training script: only feature indices/y/weight fields used in load_data
    train_src = open(os.path.join(P, "a3_8f_train.py")).read()
    metadata_isolation = bool(metadata_isolation and
                              "rows = json.load(open(mp))[\"rows\"]" in train_src and
                              "slot1_feature_index" in train_src and "slot2_feature_index" in train_src)

    # ---- controls null-rule checks / gates ----
    def control_positive(block):
        bad = []
        for tname, blk in block.items():
            if not isinstance(blk, dict) or "u" not in blk:
                continue
            u = blk["u"]
            if u.get("p_dir", 1.0) < 0.05 and u["mean"] >= 0.01:
                bad.append({"task": tname, "mean_u": u["mean"], "p_dir": u["p_dir"]})
        return bad
    nuisance_bad = control_positive(nuisance)
    orient_bad = control_positive(orientation_null)
    gates = {
        "F1_manifests_split_certificates": bool(feas["status"] == "A3_8F_FEASIBILITY_VERIFIED" and manifest_ok and metadata_isolation),
        "F1_metadata_isolation": bool(metadata_isolation),
        "F1_unimodal_zero_slot_bound": bool(unimodal_max_shape_u <= 1e-6),
        "F1_nuisance_only_null": bool(len(nuisance_bad) == 0),
        "F1_randomized_orientation_null": bool(len(orient_bad) == 0),
        "F2_additive_bounds": bool(add2_checks["pass"]),
    }
    gates["all_pass"] = bool(all(gates.values()))
    control_diagnostics = {
        "unimodal_max_shape_u": float(unimodal_max_shape_u),
        "unimodal_bound_tolerance": 1e-6,
        "nuisance_only_positive_violations": nuisance_bad,
        "randomized_orientation_positive_violations": orient_bad,
        "control_null_rule": "no one-sided shape t p<0.05 with mean U>=0.01",
    }

    # ---- verdict ----
    primary_decisions = {task: primary["arms"]["FUSE2"][task]["decision"] for task in TASKS}
    supported = [t for t in TASKS if primary_decisions[t] == "SUPPORTED_MEANINGFUL_U"]
    if not gates["all_pass"]:
        overall = "A3_8F_INVALIDATED_GATE_FAILURE"
    elif len(supported) == 2:
        overall = "A3_8F_PRIMARY_SUPPORTED_BOTH_TASKS"
    elif len(supported) == 1:
        overall = "A3_8F_PRIMARY_SUPPORTED_ONE_TASK"
    elif any(primary_decisions[t] == "DETECTED_BELOW_MEANINGFUL_MARGIN" for t in TASKS):
        overall = "A3_8F_DETECTED_BELOW_MEANINGFUL_MARGIN"
    else:
        overall = "A3_8F_PRIMARY_NOT_SUPPORTED"
    cal_u = {task: primary["arms"]["FUSE2"]["calibrated_u"][task]["mean"] for task in TASKS}
    ext = bool(gates["all_pass"] and len(supported) == 2 and all(v > 0 for v in cal_u.values()))
    verdict = {
        "status": overall,
        "gate_checks": gates,
        "primary_decisions": primary_decisions,
        "calibrated_u_means": cal_u,
        "meaningfully_extends_A3_8D": ext,
        "extension_rule": proto["gates_and_verdict"]["extension_statement_rule"],
        "primary_endpoint": "raw U(FUSE2)=ln2-NLL, shape-equal, seeds averaged within shape, one-sided shape t df=9, Bonferroni m=2 tasks, margin 0.01 nats",
        "bootstrap_and_loso_are_sensitivity": True,
        "no_image_text_claim": True,
    }
    status = "A3_8F_ANALYSIS_VERIFIED"
    cpu_s = time.process_time() - cpu0
    elapsed = time.time() - t0
    receipt = {
        "schema_version": "paper_a_a3_8f_analysis_v1",
        "status": status, "date": "2026-12-27",
        "protocol_sha256": sha_file(PROTO),
        "training_receipt_sha256": sha_file(TRAIN_RECEIPT),
        "feasibility_receipt_sha256": sha_file(FEAS),
        "freeze_receipt_sha256": sha_file(FREEZE),
        "checks": {
            "protocol_frozen_hash": True,
            "training_verified": tr["status"] == "A3_8F_TRAINING_VERIFIED",
            "manifest_hashes": True,
            "model_forward_max_abs_error": float(model_forward_maxerr),
            "prediction_recompute_ok": bool(model_forward_maxerr <= 1e-5),
            "manifest_split_disjoint": bool(manifest_ok and role_disjoint),
            "metadata_isolation": bool(metadata_isolation),
            "primary_combinations": True,
        },
        "primary": primary,
        "arms": arms_out,
        "contrasts": contrasts,
        "bootstrap": bootstrap,
        "leave_one_shape_out": loso,
        "controls": {
            "chance": {
                "nll": LOG2, "u": 0.0, "auroc": 0.5, "balanced_acc": 0.5, "acc": 0.5,
                "exact4_random_independent": 1.0 / 16.0,
                "strict_rank_continuous_iid_reference": 1.0 / 6.0,
                "strict_rank_constant_score_reference": 0.0,
            },
            "unimodal_zero_slot": unimodal,
            "nuisance_only_metadata": nuisance,
            "slot_swap": slot_swap,
            "randomized_orientation": orientation_null,
            "control_diagnostics": control_diagnostics,
        },
        "add2_additive_checks": add2_checks,
        "verdict": verdict,
        "selected_models": {
            f"seed{s}_{a}": {k: sel_meta[(a, s)][k] for k in ("arm", "seed", "selected_lr", "selected_epoch",
                                                              "selected_val_nll", "temperature")}
            for a in ARMS for s in SEEDS
        },
        "elapsed_s": elapsed, "cpu_s": cpu_s,
    }
    with open(OUT, "w") as fh:
        json.dump(receipt, fh, indent=2, sort_keys=True)
    print(json.dumps({
        "status": status,
        "verdict": verdict,
        "primary_FUSE2": {t: {k: primary["arms"]["FUSE2"][t].get(k) for k in
                               ("mean", "ci95", "p_dir", "p_dir_bonf", "one_sided_bonf_ci_lower", "decision")}
                           for t in TASKS},
        "primary_ADD2": {t: {"mean": primary["arms"]["ADD2"][t]["mean"]} for t in TASKS},
        "contrast_FUSE2_minus_ADD2": {ph: {t: {"mean": contrasts["FUSE2_minus_ADD2"][ph][t]["mean"],
                                                  "p_two": contrasts["FUSE2_minus_ADD2"][ph][t]["p_two"]}
                                              for t in TASKS + ["combined"]} for ph in ("raw", "calibrated")},
        "controls": control_diagnostics,
        "add2_checks": add2_checks,
        "bootstrap_primary": {ph: {t: bootstrap["results"]["FUSE2"][ph][t] for t in TASKS + ["combined"]}
                              for ph in ("raw", "calibrated")},
        "cost": {"elapsed_s": elapsed, "cpu_s": cpu_s},
    }, indent=2))


if __name__ == "__main__":
    main()
