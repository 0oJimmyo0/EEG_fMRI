#!/usr/bin/env python3
"""PB-R1B Task 1 independent reconstruction and soft-distillation audit (v2 corrected metadata schema handling; v1 preserved unchanged).

Standalone (no production pbr1a/pbr1b imports):
1. Independently reconstruct existing PB-R1A soft-distillation paired/shuffled
   cells, allocation contrasts and participant-bootstrap CIs from stored
   verified predictions + independently rebuilt midpoint labels/metrics.
2. Audit teacher quality, background collapse, class coverage, optimization
   convergence and representation conditioning.

Writes only public-safe aggregate diagnostics.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import resource
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from sklearn.metrics import balanced_accuracy_score, precision_recall_fscore_support

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PUBLIC = os.path.join(REPO, "acmmm", "paper_b")
STAGE_PUBLIC = os.path.join(PUBLIC, "pbr1b")
PAPER_B_PRIVATE = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
PBN3A = os.path.join(PAPER_B_PRIVATE, "pbn3a")
PBN3B = os.path.join(PAPER_B_PRIVATE, "pbn3b")
PRIV_1A = os.path.join(PAPER_B_PRIVATE, "pbr1a")
PROTO_1A = os.path.join(PUBLIC, "pbr1a", "CMJ_PBR1A_PROTOCOL_FROZEN.json")
PROTO_1B = os.path.join(STAGE_PUBLIC, "CMJ_PBR1B_PROTOCOL_FROZEN.json")
RESULTS_1A = os.path.join(PUBLIC, "PB_R1A_RESULTS.json")
ANNOTATION = os.path.join(PBN3A, "annotations", "60fps", "wear_split_1.json")
ANNOTATION_SHA = "83aac59f8a86d863ccd4dc23867bed59c9f6d2f97cb030937bcd33537ad8f793"
OUT_PATH = os.path.join(STAGE_PUBLIC, "CMJ_PBR1B_TASK1_AUDIT.json")

PARTICIPANTS = [f"sbj_{i}" for i in range(1, 18)]
SEEDS = [42, 1027, 3407, 67, 666]
ROLE_POSITIONS = {
    "imu_only": [1, 2, 3, 4, 5], "video_labeled": [6, 7, 8, 9, 10],
    "paired_anchor": [11, 12, 13], "eval": [14, 15, 16, 17],
}
ROLE_ORDER = ("imu_only", "video_labeled", "paired_anchor", "eval")
EXPECTED_T = {
    "sbj_1": 5554, "sbj_2": 7126, "sbj_3": 8340, "sbj_4": 6381, "sbj_5": 4299,
    "sbj_6": 5005, "sbj_7": 5704, "sbj_8": 4988, "sbj_9": 4330, "sbj_10": 7968,
    "sbj_11": 4442, "sbj_12": 6538, "sbj_13": 7954, "sbj_14": 6400, "sbj_15": 5204,
    "sbj_16": 7018, "sbj_17": 6180,
}
NUM_CLASSES = 19
LABELS_ALL = list(range(NUM_CLASSES))
LABELS_FG = list(range(1, NUM_CLASSES))
BLOCK_ROWS = 10
BLOCK_SECONDS = 10
BUDGET_ORDER = ["1m", "3m", "10m", "30m"]
STRATEGIES = ["contiguous", "uniform", "random"]
BLOCKS_PER_ANCHOR = {"1m": 2, "3m": 6, "10m": 20, "30m": 60}
BOOT_METRICS = ["macro_f1", "balanced_accuracy", "foreground_macro_f1"]
BOOT_METRIC_INDEX = {"macro_f1": 1, "balanced_accuracy": 2, "foreground_macro_f1": 3}
BOOTSTRAP_RNG_BASE = 20261229
TOL_ATOL = 1e-8
TOL_RTOL = 1e-6
PBR1A_PROTOCOL_SHA = "97adb0d547cc42cdc06979514bb841ca5f5f11445155e3e4ea0c6f4124b91dbb"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def rng_for(key):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(x) for x in key])))


def rotation_roles(rotation):
    r = int(rotation) % 17
    return {role: [PARTICIPANTS[(p - 1 + r) % 17] for p in ROLE_POSITIONS[role]] for role in ROLE_ORDER}


def feature_path(participant, modality):
    n = int(participant.split("_")[1])
    if n in (1, 2):
        base = os.path.join(PBN3A, "processed")
        sub = ("inertial_features/50hz/60_frames_30_stride" if modality == "inertial"
               else "i3d_features/60fps/60_frames_30_stride")
    else:
        base = os.path.join(PBN3B, "features")
        sub = ("inertial/50hz/60_frames_30_stride" if modality == "inertial"
               else "i3d/60fps/60_frames_30_stride")
    return os.path.join(base, sub, f"{participant}.npy")


def sampled_T(p):
    return (EXPECTED_T[p] + 1) // 2


def load_labels():
    if sha256_file(ANNOTATION) != ANNOTATION_SHA:
        raise RuntimeError("annotation hash mismatch")
    raw = load_json(ANNOTATION)
    label_dict = {str(k): int(v) for k, v in raw["label_dict"].items()}
    out = {}
    for p in PARTICIPANTS:
        ints = []
        for a in raw["database"][p]["annotations"]:
            s, t = float(a["segment"][0]), float(a["segment"][1])
            lab = str(a["label"])
            ints.append((s, t, label_dict[lab] + 1))
        Ts = sampled_T(p)
        labs = np.zeros(Ts, dtype=np.int64)
        for j in range(Ts):
            mid = float(j) + 0.5
            hit = 0
            for s, t, c in ints:
                if s <= mid < t:
                    hit = int(c)
                    break
            labs[j] = hit
        out[p] = labs
    return out


def metrics_indep(y_true, y_pred):
    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS_ALL, average=None, zero_division=0
    )
    return {
        "macro_f1": float(np.mean(f1)),
        "foreground_macro_f1": float(np.mean(f1[LABELS_FG])),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "accuracy": float(np.mean(y_true == y_pred)),
        "per_class": {str(c): {"precision": float(p[c]), "recall": float(r[c]),
                               "f1": float(f1[c]), "support": int(sup[c])} for c in LABELS_ALL},
    }


def close_num(a, b, atol=TOL_ATOL, rtol=TOL_RTOL):
    return abs(float(a) - float(b)) <= atol + rtol * abs(float(b))


def bootstrap(a, b, key):
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    diff = a - b
    rng = rng_for(key)
    idx = rng.integers(0, 17, size=(10000, 17))
    draws = diff[idx].mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975], method="linear")
    return {"diff_mean": float(diff.mean()), "ci95_low": float(lo), "ci95_high": float(hi),
            "positive": int(np.sum(diff > 0)), "negative": int(np.sum(diff < 0)),
            "zero": int(np.sum(diff == 0)), "draws": 10000}


# ---- independent preprocessing / features ----
def fit_preprocess_indep(pool_arrays, pca_dim=16):
    D = pool_arrays[0].shape[1]
    N = sum(a.shape[0] for a in pool_arrays)
    s1 = np.zeros(D); s2 = np.zeros(D)
    for a in pool_arrays:
        a = np.asarray(a, dtype=np.float64)
        s1 += np.sum(a, axis=0); s2 += np.sum(a * a, axis=0)
    mean = s1 / N
    var = np.maximum(s2 / N - mean * mean, 0.0)
    scale = np.sqrt(var)
    active = np.flatnonzero(scale > 1e-12)
    scale_out = scale.copy(); scale_out[scale <= 1e-12] = 1.0
    G = np.zeros((len(active), len(active)), dtype=np.float64)
    for a in pool_arrays:
        X = (np.asarray(a, dtype=np.float64)[:, active] - mean[active]) / scale_out[active]
        G += X.T @ X
    G /= N
    ev, V = np.linalg.eigh(0.5 * (G + G.T))
    order = np.argsort(ev)[::-1]
    ev = np.maximum(ev[order], 0.0); V = V[:, order]
    svals = np.sqrt(ev)
    smax = float(svals[0]) if svals.size else 0.0
    rtol = max(N, len(active)) * np.finfo(np.float64).eps * smax
    valid = int(np.count_nonzero(svals > rtol)) if smax > 0 else 0
    keep = min(int(pca_dim), valid, len(active))
    comps = np.zeros((D, int(pca_dim)), dtype=np.float64)
    cmean = np.zeros(int(pca_dim)); cscale = np.ones(int(pca_dim)); svo = np.zeros(int(pca_dim))
    for j in range(keep):
        v = V[:, j].copy()
        idx = int(np.argmax(np.abs(v)))
        if v[idx] < 0:
            v = -v
        comps[active, j] = v
        svo[j] = svals[j]
    pm = np.zeros(int(pca_dim)); ps = np.zeros(int(pca_dim))
    for a in pool_arrays:
        X = (np.asarray(a, dtype=np.float64) - mean) / scale_out
        P = X @ comps
        pm += np.sum(P, axis=0); ps += np.sum(P * P, axis=0)
    pm /= N
    pv = np.maximum(ps / N - pm * pm, 0.0)
    cs = np.maximum(np.sqrt(pv), 1e-12)
    cs[keep:] = 1.0; pm[keep:] = 0.0
    return {"mean": mean, "scale": scale_out, "components": comps,
            "component_mean": pm, "component_scale": cs,
            "singular_values": svo, "n_train_rows": N,
            "active_dim": int(len(active)), "valid_rank": int(valid),
            "rank_tolerance": float(rtol)}


def transform_native(pre, arr):
    return (np.asarray(arr, dtype=np.float64) - pre["mean"]) / pre["scale"]


def transform_pca(pre, Z_native, d=16):
    return ((Z_native @ pre["components"][:, :d]) - pre["component_mean"][:d]) / pre["component_scale"][:d]


def load_sampled_native_indep(pre, p, modality, rows=None):
    raw = np.load(feature_path(p, modality), allow_pickle=False, mmap_mode="r")
    if rows is None:
        x = np.asarray(raw[::2, :], dtype=np.float64)
    else:
        x = np.asarray(raw[2 * np.asarray(rows, dtype=np.int64), :], dtype=np.float64)
    del raw
    return transform_native(pre, x)


def manifest_rows(m, cond):
    out = {}
    if cond == "all_pair":
        for p in m["anchor_participants"]:
            out[p] = np.arange(int(m["per_anchor_orders"][p]["sampled_T"]), dtype=np.int64)
    else:
        c = m["conditions"][cond]
        for p in m["anchor_participants"]:
            rr = []
            for b in sorted(int(x) for x in c["selected_blocks"][p]):
                rr.extend(range(BLOCK_ROWS * b, BLOCK_ROWS * (b + 1)))
            out[p] = np.asarray(sorted(rr), dtype=np.int64)
    return out


def cond_matrix_stats(X):
    X = np.asarray(X, dtype=np.float64)
    G = X.T @ X / float(X.shape[0])
    ev = np.linalg.eigvalsh(0.5 * (G + G.T))
    ev = np.maximum(ev, 0.0)
    tr = float(np.sum(ev)); tr2 = float(np.sum(ev * ev))
    maxev = float(np.max(ev)); minev = float(np.min(ev))
    pos = ev[ev > 0]
    return {
        "n_rows": int(X.shape[0]), "dim": int(X.shape[1]),
        "condition_number": float(maxev / minev) if minev > 0 else None,
        "effective_rank_participation": float(tr * tr / tr2) if tr2 > 0 else None,
        "eig_max": maxev, "eig_min": minev,
        "trace": tr,
    }


def main():
    t0 = time.perf_counter(); c0 = time.process_time()
    proto1b = load_json(PROTO_1B)
    if proto1b.get("status") != "FROZEN_BEFORE_SCORING":
        raise RuntimeError("PB-R1B protocol not frozen")
    if sha256_file(PROTO_1A) != PBR1A_PROTOCOL_SHA:
        raise RuntimeError("PB-R1A protocol hash mismatch")
    res1a = load_json(RESULTS_1A)
    labels = load_labels()
    annotations = None

    rotations_1a = {}
    preds_1a = {}
    for r in range(17):
        rotations_1a[r] = load_json(os.path.join(PRIV_1A, "rotations", f"rot{r}.json"))
        preds_1a[r] = np.load(os.path.join(PRIV_1A, "predictions", f"rot{r}.npz"))

    # ---------- 1. Reconstruction of existing soft-distill cells ----------
    # Existing cells: soft_distill at all_pair and 3m x 3 strategies; shuffled all_pair.
    recon_units = {}  # (cell, rep, method) -> p -> list metric dicts
    cell_fit_map = []
    for r, rd in rotations_1a.items():
        roles = rotation_roles(r)
        eval_ps = roles["eval"]
        for cell in rd["cells"]:
            method = cell["method"]; budget = cell["budget"]; strategy = cell["strategy"]
            rep = cell["representation"]
            if method == "soft_distill" and not (budget == "all" or budget == "3m"):
                continue
            if method == "soft_distill_shuffled" and budget != "all":
                continue
            if method not in ("soft_distill", "soft_distill_shuffled"):
                continue
            cid = "all_pair" if budget == "all" else f"{budget}_{strategy}"
            fid = cell["fit_id"]
            for seed in cell["seeds"]:
                for p in eval_ps:
                    pred = preds_1a[r][f"{fid}|{p}"].astype(np.int64)
                    met = metrics_indep(labels[p], pred)
                    recon_units.setdefault((cid, rep, method), {}).setdefault(p, []).append(met)
            cell_fit_map.append((r, cid, rep, method, fid))

    recon_pmeans = {}
    recon_agg = {}
    recon_public_checks = []
    max_public_diff = 0.0
    public_ok = True
    for (cid, rep, method), pmap in sorted(recon_units.items()):
        if set(pmap.keys()) != set(PARTICIPANTS):
            raise RuntimeError(f"reconstruction missing participants {cid} {rep} {method}")
        if any(len(v) != 20 for v in pmap.values()):
            raise RuntimeError(f"reconstruction unit count {cid} {rep} {method}: {set(len(v) for v in pmap.values())}")
        pm = {}
        for p in PARTICIPANTS:
            recs = pmap[p]
            rec = {}
            for m in ("macro_f1", "balanced_accuracy", "foreground_macro_f1", "accuracy"):
                rec[m] = float(np.mean([x[m] for x in recs]))
            rec["per_class"] = {str(c): {
                sub: float(np.mean([x["per_class"][str(c)][sub] for x in recs]))
                for sub in ("precision", "recall", "f1", "support")
            } for c in LABELS_ALL}
            pm[p] = rec
        recon_pmeans[(cid, rep, method)] = pm
        # Compare with PB-R1A public aggregate values where present.
        pub = res1a["aggregate"].get(cid, {}).get(rep, {}).get(method)
        if pub is not None:
            for metric in ("macro_f1", "balanced_accuracy", "foreground_macro_f1", "accuracy"):
                a = float(np.mean([pm[p][metric] for p in PARTICIPANTS]))
                b = float(pub["metrics"][metric]["mean"])
                d = abs(a - b)
                max_public_diff = max(max_public_diff, d)
                if not close_num(a, b):
                    public_ok = False
                recon_public_checks.append({"cell": cid, "representation": rep, "method": method,
                                            "metric": metric, "reconstructed": a, "published": b,
                                            "abs_diff": d})
        agg = {}
        for m in ("macro_f1", "balanced_accuracy", "foreground_macro_f1", "accuracy"):
            vals = [pm[p][m] for p in PARTICIPANTS]
            agg[m] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)),
                      "min": float(np.min(vals)), "max": float(np.max(vals))}
        recon_agg[f"{cid}|{rep}|{method}"] = agg

    # Check against PB-R1A private participant means if present.
    priv_path = os.path.join(PRIV_1A, "aggregated", "participant_means_private.json")
    priv_compare = {"available": os.path.isfile(priv_path), "checked": 0, "max_abs_diff": 0.0, "all_close": True}
    if priv_compare["available"]:
        priv = load_json(priv_path)["participant_means"]
        for (cid, rep, method), pm in recon_pmeans.items():
            entry = priv.get(cid, {}).get(rep, {}).get(method)
            if entry is None:
                continue
            for p in PARTICIPANTS:
                for m in ("macro_f1", "balanced_accuracy", "foreground_macro_f1", "accuracy"):
                    d = abs(float(pm[p][m]) - float(entry[p][m]))
                    priv_compare["checked"] += 1
                    priv_compare["max_abs_diff"] = max(priv_compare["max_abs_diff"], d)
                    if not close_num(pm[p][m], entry[p][m]):
                        priv_compare["all_close"] = False

    # Reconstruct contrasts with participant CIs.
    task1_comparisons = []
    for rep in ("native", "pca16"):
        task1_comparisons.extend([
            (f"all_pair_{rep}_soft_minus_shuffled", "all_pair", rep, "soft_distill", "all_pair", rep, "soft_distill_shuffled"),
            (f"3m_{rep}_uniform_minus_contiguous", "3m_uniform", rep, "soft_distill", "3m_contiguous", rep, "soft_distill"),
            (f"3m_{rep}_random_minus_contiguous", "3m_random", rep, "soft_distill", "3m_contiguous", rep, "soft_distill"),
            (f"3m_{rep}_random_minus_uniform", "3m_random", rep, "soft_distill", "3m_uniform", rep, "soft_distill"),
            (f"all_pair_minus_3m_uniform_{rep}", "all_pair", rep, "soft_distill", "3m_uniform", rep, "soft_distill"),
            (f"all_pair_minus_3m_contiguous_{rep}", "all_pair", rep, "soft_distill", "3m_contiguous", rep, "soft_distill"),
            (f"all_pair_minus_3m_random_{rep}", "all_pair", rep, "soft_distill", "3m_random", rep, "soft_distill"),
        ])
    contrasts = {}
    pbidx = 0
    pbr1a_paired_order = list(res1a["paired_differences"].keys())
    for comp_idx, (name, ca, rep, ma, cb, _, mb) in enumerate(task1_comparisons, start=1):
        out = {}
        for metric in BOOT_METRICS:
            va = np.asarray([recon_pmeans[(ca, rep, ma)][p][metric] for p in PARTICIPANTS])
            vb = np.asarray([recon_pmeans[(cb, rep, mb)][p][metric] for p in PARTICIPANTS])
            key = [BOOTSTRAP_RNG_BASE, comp_idx, BOOT_METRIC_INDEX[metric]]
            out[metric] = bootstrap(va, vb, key)
            out[metric]["a_mean"] = float(va.mean()); out[metric]["b_mean"] = float(vb.mean())
        rec = {"a": {"cell": ca, "representation": rep, "method": ma},
               "b": {"cell": cb, "representation": rep, "method": mb},
               "comparison_index": comp_idx, "metrics": out}
        # Exact published CI reconstruction for the existing paired-vs-shuffled contrast.
        if name.startswith("all_pair_") and "soft_minus_shuffled" in name:
            pub_name = f"all_pair_{rep}_soft_distill_vs_soft_distill_shuffled"
            if pub_name in res1a["paired_differences"]:
                old_idx = pbr1a_paired_order.index(pub_name) + 1
                pub_ci = res1a["paired_differences"][pub_name]["metrics"]
                max_ci_diff = 0.0; ok_ci = True
                for metric in BOOT_METRICS:
                    va = np.asarray([recon_pmeans[(ca, rep, ma)][p][metric] for p in PARTICIPANTS])
                    vb = np.asarray([recon_pmeans[(cb, rep, mb)][p][metric] for p in PARTICIPANTS])
                    rci = bootstrap(va, vb, [BOOTSTRAP_RNG_BASE, old_idx, BOOT_METRIC_INDEX[metric]])
                    for field in ("diff_mean", "ci95_low", "ci95_high"):
                        d = abs(rci[field] - float(pub_ci[metric][field]))
                        max_ci_diff = max(max_ci_diff, d)
                        if not close_num(rci[field], pub_ci[metric][field]):
                            ok_ci = False
                rec["pbr1a_published_ci_reconstruction"] = {
                    "name": pub_name, "pbr1a_comparison_index": old_idx,
                    "all_close_atol_1e-8_rtol_1e-6": bool(ok_ci), "max_abs_diff": float(max_ci_diff),
                }
        contrasts[name] = rec

    # ---------- 2. Teacher / background collapse / conditioning / convergence audit ----------
    # Teacher metadata summary.
    teacher_meta = {rep: {"n_rotations": 0, "n_converged": 0, "n_iter_min": 9999, "n_iter_max": 0,
                          "n_iter_values": [], "classes_all19": True, "coef_norm_min": 1e30,
                          "coef_norm_max": 0.0} for rep in ("native", "pca16")}
    soft_meta = {rep: {"n_fits": 0, "n_success": 0, "n_hit_maxiter": 0, "n_converged_status": 0,
                       "nits": [], "grads": [], "funs": [], "status_counts": {}, "message_counts": {},
                       "by_cell": {}} for rep in ("native", "pca16")}
    teacher_eval_units = {rep: {} for rep in ("native", "pca16")}
    # Teacher soft-target and student prediction collapse accumulators.
    teacher_soft_acc = {}   # (cell, rep) -> list of per-rotation dicts weighted over rows
    student_collapse_units = {}  # (cell, rep, method) -> list of participant-unit dicts
    conditioning = {"by_rotation": []}
    cond_values = {"imu_native_cond": [], "imu_pca16_cond": [], "video_native_cond": [], "video_pca16_cond": []}
    conditioning["teacher_logit_gap"] = {}

    for r in range(17):
        rd = rotations_1a[r]
        roles = rotation_roles(r)
        anchors = roles["paired_anchor"]
        eval_ps = roles["eval"]
        # Teacher metadata.
        for rep in ("native", "pca16"):
            tm = rd["teacher"][rep]
            st = teacher_meta[rep]
            st["n_rotations"] += 1
            st["n_converged"] += int(bool(tm["converged"]))
            nits = [int(x) for x in tm["n_iter"]]
            st["n_iter_values"].extend(nits)
            st["n_iter_min"] = min(st["n_iter_min"], min(nits))
            st["n_iter_max"] = max(st["n_iter_max"], max(nits))
            if sorted(tm["classes"]) != LABELS_ALL:
                st["classes_all19"] = False
            st["coef_norm_min"] = min(st["coef_norm_min"], float(tm["coef_norm"]))
            st["coef_norm_max"] = max(st["coef_norm_max"], float(tm["coef_norm"]))

        # Student fit convergence audit from existing rotation metadata.
        for cell in rd["cells"]:
            if cell["method"] not in ("soft_distill", "soft_distill_shuffled"):
                continue
            fid = cell["fit_id"]; rep = cell["representation"]
            meta = rd["fit_metadata"][fid]
            cid = "all_pair" if cell["budget"] == "all" else f"{cell['budget']}_{cell['strategy']}"
            st = soft_meta[rep]
            # count unique fits once
            if fid not in st.setdefault("_seen", set()):
                st["_seen"].add(fid)
                st["n_fits"] += 1
                st["n_success"] += int(bool(meta["success"]))
                st["n_hit_maxiter"] += int(int(meta["nit"]) >= 400)
                if meta.get("status") is not None:
                    st["n_converged_status"] += int(int(meta["status"]) == 0)
                    st["status_counts"][str(meta["status"])] = st["status_counts"].get(str(meta["status"]), 0) + 1
                if meta.get("message") is not None:
                    msg = str(meta["message"])
                    st["message_counts"][msg] = st["message_counts"].get(msg, 0) + 1
                st["nits"].append(int(meta["nit"]))
                if meta.get("grad_inf_norm") is not None:
                    st["grads"].append(float(meta["grad_inf_norm"]))
                st["funs"].append(float(meta["fun"]))
                bkey = f"{cid}|{cell['method']}"
                b = st["by_cell"].setdefault(bkey, {"n_fits": 0, "n_success": 0, "n_hit_maxiter": 0,
                                                    "nit_min": 9999, "nit_max": 0, "grad_max": 0.0,
                                                    "grad_mean": []})
                b["n_fits"] += 1; b["n_success"] += int(bool(meta["success"]))
                b["n_hit_maxiter"] += int(int(meta["nit"]) >= 400)
                b["nit_min"] = min(b["nit_min"], int(meta["nit"]))
                b["nit_max"] = max(b["nit_max"], int(meta["nit"]))
                if meta.get("grad_inf_norm") is not None:
                    b["grad_max"] = max(b["grad_max"], float(meta["grad_inf_norm"]))
                    b["grad_mean"].append(float(meta["grad_inf_norm"]))

        # Teacher supervised_video predictions on evaluation video (privileged).
        for rep in ("native", "pca16"):
            fid = f"supervised_video_{rep}"
            unit_mets = []
            for p in eval_ps:
                pred = preds_1a[r][f"{fid}|{p}"].astype(np.int64)
                unit_mets.append((p, pred))
            # aggregate per participant (4 rotations later combine to 20 units equiv).
            for p, pred in unit_mets:
                met = metrics_indep(labels[p], pred)
                counts = np.bincount(pred, minlength=NUM_CLASSES).astype(np.float64)
                prob = counts / max(counts.sum(), 1)
                nz = prob > 0
                ent = float(-np.sum(prob[nz] * np.log(prob[nz]))) if np.any(nz) else 0.0
                rec = {
                    "macro_f1": met["macro_f1"], "balanced_accuracy": met["balanced_accuracy"],
                    "foreground_macro_f1": met["foreground_macro_f1"], "accuracy": met["accuracy"],
                    "pred_background_fraction": float(prop := np.mean(pred == 0)),
                    "pred_foreground_fraction": float(1.0 - prop),
                    "predicted_classes_present": int(np.count_nonzero(counts)),
                    "predicted_foreground_classes_present": int(np.count_nonzero(counts[1:])),
                    "predicted_effective_classes": float(np.exp(ent)),
                    "predicted_max_class_share": float(np.max(prob)),
                    "true_background_fraction": float(np.mean(labels[p] == 0)),
                }
                teacher_eval_units[rep].setdefault(p, []).append(rec)

        # Student prediction collapse audit from stored predictions, reuse per-fit predictions.
        fit_pred_cache = {}
        for cell in rd["cells"]:
            if cell["method"] not in ("soft_distill", "soft_distill_shuffled"):
                continue
            cid = "all_pair" if cell["budget"] == "all" else f"{cell['budget']}_{cell['strategy']}"
            rep = cell["representation"]; fid = cell["fit_id"]; method = cell["method"]
            if fid not in fit_pred_cache:
                per_p = {}
                for p in eval_ps:
                    pred = preds_1a[r][f"{fid}|{p}"].astype(np.int64)
                    met = metrics_indep(labels[p], pred)
                    per_p[p] = (pred, met)
                fit_pred_cache[fid] = per_p
            for p in eval_ps:
                pred, met = fit_pred_cache[fid][p]
                counts = np.bincount(pred, minlength=NUM_CLASSES).astype(np.float64)
                prob = counts / max(counts.sum(), 1)
                nz = prob > 0
                ent = float(-np.sum(prob[nz] * np.log(prob[nz]))) if np.any(nz) else 0.0
                rec = {
                    "macro_f1": met["macro_f1"],
                    "foreground_macro_f1": met["foreground_macro_f1"],
                    "balanced_accuracy": met["balanced_accuracy"],
                    "pred_background_fraction": float(np.mean(pred == 0)),
                    "true_background_fraction": float(np.mean(labels[p] == 0)),
                    "pred_foreground_fraction": float(np.mean(pred != 0)),
                    "predicted_classes_present": int(np.count_nonzero(counts)),
                    "predicted_foreground_classes_present": int(np.count_nonzero(counts[1:])),
                    "predicted_effective_classes": float(np.exp(ent)),
                    "predicted_max_class_share": float(np.max(prob)),
                    "foreground_zero_f1_classes": int(sum(1 for c in LABELS_FG if met["per_class"][str(c)]["f1"] == 0.0)),
                    "background_recall": float(met["per_class"]["0"]["recall"]),
                }
                for seed in cell["seeds"]:
                    student_collapse_units.setdefault((cid, rep, method), []).append(rec)

        # Recompute preprocessing for teacher soft-target audit and representation conditioning.
        imu_pool = []
        for p in roles["imu_only"]:
            raw = np.load(feature_path(p, "inertial"), allow_pickle=False, mmap_mode="r")
            imu_pool.append(np.asarray(raw[::2, :], dtype=np.float64)); del raw
        pre_imu = fit_preprocess_indep(imu_pool, pca_dim=16); del imu_pool
        vid_pool = []
        for p in roles["video_labeled"]:
            raw = np.load(feature_path(p, "visual"), allow_pickle=False, mmap_mode="r")
            vid_pool.append(np.asarray(raw[::2, :], dtype=np.float64)); del raw
        pre_vid = fit_preprocess_indep(vid_pool, pca_dim=16)
        # Compare PCA16 preprocessing stats to PB-R1A rotation summary.
        for mod, pre in (("inertial", pre_imu), ("visual", pre_vid)):
            st = rd["preprocessing"][mod]
            if not close_num(pre["singular_values"][0], st["singular_values"][0]) or \
                    int(pre["active_dim"]) != int(st["active_dim"]) or int(pre["n_train_rows"]) != int(st["n_train_rows"]):
                raise RuntimeError(f"task1 preprocessing parity failure {r} {mod}")
        # Anchor all_pair IMU native/PCA16 for representation conditioning; anchor blocks for 3m.
        anchor_imu_nat = {}
        for p in anchors:
            anchor_imu_nat[p] = load_sampled_native_indep(pre_imu, p, "inertial", None)
        X_imu_nat_all = np.concatenate([anchor_imu_nat[p] for p in anchors], axis=0)
        X_imu_pca_all = np.concatenate([transform_pca(pre_imu, anchor_imu_nat[p], 16) for p in anchors], axis=0)
        cs_n = cond_matrix_stats(X_imu_nat_all)
        cs_p = cond_matrix_stats(X_imu_pca_all)
        # Video teacher pool conditioning (native and PCA16).
        vid_pool_nat = [transform_native(pre_vid, x) for x in vid_pool]; del vid_pool
        X_vid_nat_all = np.concatenate(vid_pool_nat, axis=0)
        X_vid_pca_all = np.concatenate([transform_pca(pre_vid, z, 16) for z in vid_pool_nat], axis=0)
        vs_n = cond_matrix_stats(X_vid_nat_all)
        vs_p = cond_matrix_stats(X_vid_pca_all)
        del X_imu_nat_all, X_imu_pca_all, X_vid_nat_all, X_vid_pca_all, vid_pool_nat, anchor_imu_nat
        row = {
            "rotation": r,
            "imu_anchor_all_pair_native": cs_n,
            "imu_anchor_all_pair_pca16": cs_p,
            "video_pool_native": vs_n,
            "video_pool_pca16": vs_p,
        }
        conditioning["by_rotation"].append(row)
        cond_values["imu_native_cond"].append(cs_n["condition_number"])
        cond_values["imu_pca16_cond"].append(cs_p["condition_number"])
        cond_values["video_native_cond"].append(vs_n["condition_number"])
        cond_values["video_pca16_cond"].append(vs_p["condition_number"])

        # Teacher soft targets on anchor selected video for existing cells.
        teachers = {}
        models_1a = np.load(os.path.join(PRIV_1A, "models", f"rot{r}.npz"))
        for rep in ("native", "pca16"):
            teachers[rep] = {
                "W": np.asarray(models_1a[f"W__supervised_video_{rep}"], dtype=np.float64),
                "b": np.asarray(models_1a[f"b__supervised_video_{rep}"], dtype=np.float64),
            }
        models_1a.close()
        # manifests needed for 3m cells
        mans = {s: load_json(os.path.join(PRIV_1A, "manifests", f"rot{r}_seed{s}.json")) for s in SEEDS}
        soft_specs = [("all_pair", "all_pair", 42)]
        for strat in ("contiguous", "uniform"):
            soft_specs.append((f"3m_{strat}", f"3m_{strat}", 42))
        for s in SEEDS:
            soft_specs.append((f"3m_random", f"3m_random_seed{s}", s))
        # Cache full anchor video features for all_pair; selected rows for 3m via mmap.
        for cell_id, cond_key, mseed in soft_specs:
            m = mans[mseed]
            rows = manifest_rows(m, cond_key)
            for rep in ("native", "pca16"):
                # accumulate soft target stats over rows
                n_total = 0
                sum_bg = 0.0; sum_entropy = 0.0; sum_maxp = 0.0; sum_bg_gt05 = 0.0; sum_bg_gt09 = 0.0
                hard_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
                for p in anchors:
                    if cond_key == "all_pair":
                        z = load_sampled_native_indep(pre_vid, p, "visual", None)
                    else:
                        z = load_sampled_native_indep(pre_vid, p, "visual", rows[p])
                    Xrep = z if rep == "native" else transform_pca(pre_vid, z, 16)
                    if rep == "native":
                        lg = Xrep @ teachers[rep]["W"].T + teachers[rep]["b"][None, :]
                    else:
                        Wt = teachers[rep]["W"]; bt = teachers[rep]["b"]
                        lg = Xrep @ Wt.T + bt[None, :]
                    mx = np.max(lg, axis=1, keepdims=True)
                    ex = np.exp(lg - mx)
                    P = ex / np.sum(ex, axis=1, keepdims=True)
                    ent = -np.sum(P * np.log(np.maximum(P, 1e-300)), axis=1)
                    n_total += int(P.shape[0])
                    sum_bg += float(np.sum(P[:, 0]))
                    sum_entropy += float(np.sum(ent))
                    sum_maxp += float(np.sum(np.max(P, axis=1)))
                    sum_bg_gt05 += float(np.sum(P[:, 0] > 0.5))
                    sum_bg_gt09 += float(np.sum(P[:, 0] > 0.9))
                    hard_counts += np.bincount(np.argmax(P, axis=1), minlength=NUM_CLASSES).astype(np.int64)
                    del z, Xrep, lg, P, ent
                if n_total == 0:
                    raise RuntimeError("empty teacher soft target audit")
                rec = {
                    "n_rows_rotation_total": n_total,
                    "mean_soft_background_prob": sum_bg / n_total,
                    "mean_soft_foreground_mass": 1.0 - sum_bg / n_total,
                    "mean_normalized_entropy": (sum_entropy / n_total) / math.log(NUM_CLASSES),
                    "effective_classes_from_mean_entropy": float(math.exp(sum_entropy / n_total)),
                    "mean_max_prob": sum_maxp / n_total,
                    "fraction_rows_soft_bg_gt_0.5": sum_bg_gt05 / n_total,
                    "fraction_rows_soft_bg_gt_0.9": sum_bg_gt09 / n_total,
                    "hard_argmax_background_fraction": float(hard_counts[0] / n_total),
                    "hard_argmax_foreground_classes_present": int(np.count_nonzero(hard_counts[1:])),
                    "hard_argmax_classes_present": int(np.count_nonzero(hard_counts)),
                    "hard_argmax_max_class_fraction": float(np.max(hard_counts) / n_total),
                }
                teacher_soft_acc.setdefault((cell_id, rep), []).append(rec)

    # Summarize teacher metadata and convergence.
    teacher_summary = {}
    for rep in ("native", "pca16"):
        st = teacher_meta[rep]
        teacher_summary[rep] = {
            "n_rotations": st["n_rotations"], "n_converged": st["n_converged"],
            "all_converged": bool(st["n_converged"] == st["n_rotations"]),
            "n_iter_min": st["n_iter_min"], "n_iter_max": st["n_iter_max"],
            "n_iter_mean": float(np.mean(st["n_iter_values"])),
            "classes_all19": st["classes_all19"],
            "coef_norm_min": st["coef_norm_min"], "coef_norm_max": st["coef_norm_max"],
        }
    # Teacher eval video aggregate.
    teacher_eval_summary = {}
    for rep in ("native", "pca16"):
        pmeans = {}
        for p in PARTICIPANTS:
            recs = teacher_eval_units[rep].get(p)
            if not recs:
                continue
            pmeans[p] = {k: float(np.mean([x[k] for x in recs])) for k in recs[0].keys()}
        if len(pmeans) != 17:
            raise RuntimeError(f"teacher eval reconstruction missing participants {rep}: {len(pmeans)}")
        teacher_eval_summary[rep] = {
            "n_participant_units": len(pmeans),
            "metrics": {k: {"mean": float(np.mean([pmeans[p][k] for p in PARTICIPANTS])),
                            "std": float(np.std([pmeans[p][k] for p in PARTICIPANTS], ddof=1))}
                        for k in pmeans[PARTICIPANTS[0]].keys()},
        }
    teacher_soft_summary = {}
    for (cell_id, rep), recs in sorted(teacher_soft_acc.items()):
        fields = [k for k in recs[0].keys() if k != "n_rows_rotation_total"]
        teacher_soft_summary.setdefault(rep, {})[cell_id] = {
            "n_rotations": len(recs),
            "n_rows_total": int(sum(int(x["n_rows_rotation_total"]) for x in recs)),
            **{k: {"mean": float(np.mean([float(x[k]) for x in recs])),
                   "min": float(np.min([float(x[k]) for x in recs])),
                   "max": float(np.max([float(x[k]) for x in recs]))} for k in fields},
        }
    # Student collapse summary.
    student_collapse_summary = {}
    for (cid, rep, method), recs in sorted(student_collapse_units.items()):
        # recs has 4 rotations x seeds x 4 eval participants = 80*?; aggregate per participant first
        # recs appended per cell loop order; group by participant not stored; just aggregate all units
        fields = ["macro_f1", "foreground_macro_f1", "balanced_accuracy", "pred_background_fraction",
                  "true_background_fraction", "pred_foreground_fraction", "predicted_classes_present",
                  "predicted_foreground_classes_present", "predicted_effective_classes",
                  "predicted_max_class_share", "foreground_zero_f1_classes", "background_recall"]
        student_collapse_summary.setdefault(rep, {})[f"{cid}|{method}"] = {
            "n_units": len(recs),
            "metrics": {k: {"mean": float(np.mean([x[k] for x in recs])),
                            "min": float(np.min([x[k] for x in recs])),
                            "max": float(np.max([x[k] for x in recs]))} for k in fields},
            "background_overprediction_ratio":
                float(np.mean([x["pred_background_fraction"] for x in recs]) /
                      max(np.mean([x["true_background_fraction"] for x in recs]), 1e-12)),
        }
    # Convergence summary.
    convergence_summary = {}
    for rep in ("native", "pca16"):
        st = soft_meta[rep]
        convergence_summary[rep] = {
            "n_unique_soft_fits": st["n_fits"],
            "n_success_true": st["n_success"],
            "n_status_zero": st["n_converged_status"],
            "n_hit_maxiter_400": st["n_hit_maxiter"],
            "hit_maxiter_fraction": float(st["n_hit_maxiter"] / max(st["n_fits"], 1)),
            "success_fraction": float(st["n_success"] / max(st["n_fits"], 1)),
            "nit_min": int(min(st["nits"])), "nit_max": int(max(st["nits"])),
            "nit_mean": float(np.mean(st["nits"])),
            "grad_inf_norm_min": float(min(st["grads"])), "grad_inf_norm_median": float(np.median(st["grads"])),
            "grad_inf_norm_max": float(max(st["grads"])), "grad_inf_norm_mean": float(np.mean(st["grads"])),
            "fun_mean": float(np.mean(st["funs"])),
            "status_counts": st["status_counts"], "message_counts": st["message_counts"],
            "by_cell_method": {},
        }
        for k, b in sorted(st["by_cell"].items()):
            convergence_summary[rep]["by_cell_method"][k] = {
                "n_fits": b["n_fits"], "n_success": b["n_success"], "n_hit_maxiter": b["n_hit_maxiter"],
                "nit_min": b["nit_min"], "nit_max": b["nit_max"],
                "grad_inf_max": b["grad_max"], "grad_inf_mean": float(np.mean(b["grad_mean"])) if b["grad_mean"] else None,
            }
    conditioning_summary = {}
    for k, vals in cond_values.items():
        arr = np.asarray(vals, dtype=np.float64)
        conditioning_summary[k] = {
            "n_rotations": int(arr.size), "min": float(np.min(arr)), "median": float(np.median(arr)),
            "max": float(np.max(arr)), "mean": float(np.mean(arr)),
        }

    status = bool(public_ok and priv_compare["all_close"] and all(
        contrasts[n].get("pbr1a_published_ci_reconstruction", {}).get("all_close_atol_1e-8_rtol_1e-6", True)
        for n in contrasts))
    result = {
        "schema": "pbr1b-task1-reconstruction-audit-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "PASSED" if status else "FAILED",
        "passed": status,
        "protocol_sha256": sha256_file(PROTO_1B),
        "pbr1a_protocol_sha256": sha256_file(PROTO_1A),
        "pbr1a_results_sha256": sha256_file(RESULTS_1A),
        "tolerances": {"atol": TOL_ATOL, "rtol": TOL_RTOL, "discrete_exact": True},
        "reconstruction": {
            "n_existing_soft_cells_fit_entries": len(cell_fit_map),
            "n_reconstructed_cell_rep_method": len(recon_pmeans),
            "published_aggregate_all_close": bool(public_ok),
            "max_abs_diff_vs_published_aggregate": float(max_public_diff),
            "private_participant_mean_comparison": priv_compare,
            "aggregate_reconstructed": recon_agg,
            "contrasts_with_participant_ci": contrasts,
        },
        "teacher_quality": {
            "teacher_training_metadata": teacher_summary,
            "teacher_eval_video_privileged": teacher_eval_summary,
            "teacher_soft_targets_on_selected_anchor_video": teacher_soft_summary,
        },
        "background_collapse_and_class_coverage": {
            "student_prediction_audit_existing_cells": student_collapse_summary,
        },
        "optimization_convergence": convergence_summary,
        "representation_conditioning": {
            "definition": "condition number and effective rank of uncentered standardized design Gram X^T X / n on all-pair anchor IMU rows (600 native/16 PCA16) and labeled video pool (2048 native/16 PCA16); PCA16 fit independently from unpaired pools; all rotations",
            "summary": conditioning_summary,
            "by_rotation": conditioning["by_rotation"],
        },
        "runtime": {
            "wall_s": float(time.perf_counter() - t0),
            "cpu_s": float(time.process_time() - c0),
            "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
        },
    }
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    tmp = OUT_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    os.replace(tmp, OUT_PATH)
    print(json.dumps({
        "status": result["status"],
        "passed": status,
        "n_reconstructed": len(recon_pmeans),
        "max_abs_diff_vs_published": max_public_diff,
        "private_compare": priv_compare,
        "out": OUT_PATH,
        "wall_s": result["runtime"]["wall_s"],
        "cpu_s": result["runtime"]["cpu_s"],
    }, indent=2))


if __name__ == "__main__":
    main()
