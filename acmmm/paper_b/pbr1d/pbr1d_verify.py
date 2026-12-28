#!/usr/bin/env python3
"""PB-R1D independent verifier (standalone; no production imports)."""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
import os
import resource
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OPENBLAS_CORETYPE"] = "Haswell"
os.environ["FLEXIBLAS"] = "openblas"
os.environ["NPY_DISABLE_CPU_FEATURES"] = "X86_V4,AVX512_ICL,AVX512_SPR"

import numpy as np
from scipy.optimize import brentq
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             precision_recall_fscore_support, roc_auc_score)

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PUBLIC = os.path.join(REPO, "acmmm", "paper_b")
STAGE = os.path.join(PUBLIC, "pbr1d")
STAGE1CR = os.path.join(PUBLIC, "pbr1cr")
STAGE1C = os.path.join(PUBLIC, "pbr1c")
STAGE1A = os.path.join(PUBLIC, "pbr1a")
STAGE1B = os.path.join(PUBLIC, "pbr1b")
STAGE1BR = os.path.join(PUBLIC, "pbr1br")
PAPER_B_PRIVATE = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
PBN3A = os.path.join(PAPER_B_PRIVATE, "pbn3a")
PBN3B = os.path.join(PAPER_B_PRIVATE, "pbn3b")
PRIV_1A = os.path.join(PAPER_B_PRIVATE, "pbr1a")
PRIV_1B = os.path.join(PAPER_B_PRIVATE, "pbr1b")
PRIV_1BR = os.path.join(PAPER_B_PRIVATE, "pbr1br")
PRIV_1C = os.path.join(PAPER_B_PRIVATE, "pbr1c")
PRIV_1CR = os.path.join(PAPER_B_PRIVATE, "pbr1cr")
PRIV_1D = os.path.join(PAPER_B_PRIVATE, "pbr1d")
PROTO = os.path.join(STAGE, "CMJ_PBR1D_PROTOCOL_FROZEN.json")
PROTO_1CR = os.path.join(STAGE1CR, "CMJ_PBR1CR_PROTOCOL_FROZEN.json")
PROTO_1C = os.path.join(STAGE1C, "CMJ_PBR1C_PROTOCOL_FROZEN.json")
PROTO_1A = os.path.join(STAGE1A, "CMJ_PBR1A_PROTOCOL_FROZEN.json")
PROTO_1B = os.path.join(STAGE1B, "CMJ_PBR1B_PROTOCOL_FROZEN.json")
PROTO_1BR = os.path.join(STAGE1BR, "CMJ_PBR1BR_PROTOCOL_FROZEN.json")
RESULTS = os.path.join(PUBLIC, "PB_R1D_RESULTS.json")
CSV_PATH = os.path.join(PUBLIC, "CMJ_PBR1D_COMPARISON_TABLE.csv")
REPORT = os.path.join(PUBLIC, "PB_R1D_REPORT.md")
ACCOUNTING = os.path.join(PUBLIC, "CMJ_PBR1D_RESOURCE_ACCOUNTING.json")
FINAL_RECEIPT = os.path.join(PUBLIC, "CMJ_PBR1D_FINAL_VERIFICATION_RECEIPT.json")
ANNOTATION = os.path.join(PBN3A, "annotations", "60fps", "wear_split_1.json")
ANNOTATION_SHA = "83aac59f8a86d863ccd4dc23867bed59c9f6d2f97cb030937bcd33537ad8f793"
PBR1A_SHA = "97adb0d547cc42cdc06979514bb841ca5f5f11445155e3e4ea0c6f4124b91dbb"
PBR1B_SHA = "c414fe5ba0ae66f6ec92592e0d8f34e210cc114748b480f9c62a0ba973c71a13"
PBR1BR_SHA = "35beab7f83f005fbd42b8a2d3ddff141c9e3f23bb1e82283983e85ce694efc2e"
PBR1C_SHA = "193ba56cbab6746f82d71910979162f85881decb8a6aabe86e401cebbfcad577"
PBR1CR_SHA = "efd038b65ae93ee0f899233880f0c94798f68e7cffb055e1c9da08a1918be41d"
TOL_ATOL = 1e-8
TOL_RTOL = 1e-6
PROB_CLIP = 1e-12
PROB_RESIDUAL_MAX = 1e-10
PARTICIPANTS = [f"sbj_{i}" for i in range(1, 18)]
N_ROTATIONS = 17
SEEDS = [42, 1027, 3407, 67, 666]
ROLE_POSITIONS = {"imu_only": [1, 2, 3, 4, 5], "video_labeled": [6, 7, 8, 9, 10],
                  "paired_anchor": [11, 12, 13], "eval": [14, 15, 16, 17]}
ROLE_ORDER = ("imu_only", "video_labeled", "paired_anchor", "eval")
EXPECTED_T = {"sbj_1": 5554, "sbj_2": 7126, "sbj_3": 8340, "sbj_4": 6381, "sbj_5": 4299,
              "sbj_6": 5005, "sbj_7": 5704, "sbj_8": 4988, "sbj_9": 4330, "sbj_10": 7968,
              "sbj_11": 4442, "sbj_12": 6538, "sbj_13": 7954, "sbj_14": 6400, "sbj_15": 5204,
              "sbj_16": 7018, "sbj_17": 6180}
NUM_CLASSES = 19
LABELS_ALL = list(range(NUM_CLASSES))
LABELS_FG = list(range(1, NUM_CLASSES))
CONDITIONS = ["3m_uniform", "10m_uniform", "30m_uniform", "all_pair"]
TEACHERS = ["native", "pca16_standardized"]
STUDENTS = ["native", "pca16"]
ARMS = ["A", "B", "C", "D", "E"]
CONTROL_ARMS = ["B", "C", "D"]
REF_TEACHER = {"native": "pca16_standardized", "pca16_standardized": "native"}
ORIGINAL = "original"
RAWLOGIT = "bidirectional_bg_logit_match"
CORRECTED = "bidirectional_bg_prob_match"
METHOD = "soft_distill_converged"
CONTINUOUS_METRICS = [
    "macro_f1", "balanced_accuracy", "foreground_macro_f1", "accuracy",
    "nll", "brier", "entropy", "background_mass", "predicted_background_fraction",
    "ece_10bin", "true_background_fraction", "foreground_prevalence",
    "mean_max_prob", "predicted_foreground_classes_present",
    "predicted_effective_classes", "predicted_max_class_share",
    "foreground_coverage_fraction", "background_precision", "background_recall",
    "foreground_vs_background_auroc", "foreground_vs_background_auprc",
]
RESTRICTED_METRICS = [
    "restricted_macro_f1", "restricted_balanced_accuracy",
    "restricted_top1_accuracy", "restricted_nll",
    "restricted_mean_true_class_rank", "restricted_median_true_class_rank",
    "restricted_top3_accuracy", "restricted_top5_accuracy",
]
CELL_SCALAR_METRICS = CONTINUOUS_METRICS + RESTRICTED_METRICS
CONTRAST_METRICS = CELL_SCALAR_METRICS
TRANSITION_METRICS = [
    "n_true_foreground",
    "control_restricted_top1_accuracy", "E_restricted_top1_accuracy",
    "mean_rank_control", "mean_rank_E", "mean_rank_diff_E_minus_control",
    "fraction_rank_improved", "fraction_rank_worsened",
    "fraction_rank_unchanged", "mean_abs_rank_change",
    "correct_to_incorrect_rate", "incorrect_to_correct_rate",
    "correct_to_incorrect_count", "incorrect_to_correct_count",
    "both_correct_rate", "both_incorrect_rate",
]
BOOTSTRAP_BASE = 20261229
BLOCK_ROWS = 10
CHECKS = []
MAX_ERR = {}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def check(name, cond, detail=""):
    ok = bool(cond)
    CHECKS.append({"name": name, "passed": ok, "detail": str(detail)[:1200]})
    print(("PASS " if ok else "FAIL ") + name + (" :: " + str(detail)[:240] if detail else ""), flush=True)
    return ok


def update_err(name, e):
    MAX_ERR[name] = max(float(MAX_ERR.get(name, 0.0)), float(e))


def close_num(a, b, name="", atol=TOL_ATOL, rtol=TOL_RTOL):
    e = abs(float(a) - float(b))
    if name:
        update_err(name, e)
    return bool(e <= atol + rtol * abs(float(b))), e


def close_arr(a, b, name="", atol=TOL_ATOL, rtol=TOL_RTOL, exact=False):
    a = np.asarray(a); b = np.asarray(b)
    if a.shape != b.shape:
        return False, float("inf")
    if exact:
        d = float(np.max(np.abs(a.astype(np.int64) - b.astype(np.int64)))) if a.size else 0.0
        if name:
            update_err(name, d)
        return bool(np.array_equal(a, b)), d
    af = a.astype(float); bf = b.astype(float)
    d = np.abs(af - bf)
    e = float(np.max(d)) if d.size else 0.0
    if name:
        update_err(name, e)
    return bool(np.all(d <= atol + rtol * np.abs(bf))), e


def rotation_roles(r):
    return {role: [PARTICIPANTS[(p - 1 + int(r)) % 17] for p in ROLE_POSITIONS[role]] for role in ROLE_ORDER}


def feature_path(p, mod):
    n = int(p.split("_")[1])
    if n in (1, 2):
        base = os.path.join(PBN3A, "processed")
        sub = ("inertial_features/50hz/60_frames_30_stride" if mod == "inertial"
               else "i3d_features/60fps/60_frames_30_stride")
    else:
        base = os.path.join(PBN3B, "features")
        sub = ("inertial/50hz/60_frames_30_stride" if mod == "inertial"
               else "i3d/60fps/60_frames_30_stride")
    return os.path.join(base, sub, f"{p}.npy")


def load_labels():
    if sha256_file(ANNOTATION) != ANNOTATION_SHA:
        raise RuntimeError("annotation hash mismatch")
    raw = load_json(ANNOTATION)
    ld = {str(k): int(v) for k, v in raw["label_dict"].items()}
    out = {}
    for p in PARTICIPANTS:
        ints = [(float(a["segment"][0]), float(a["segment"][1]), ld[str(a["label"])] + 1)
                for a in raw["database"][p]["annotations"]]
        Ts = (EXPECTED_T[p] + 1) // 2
        labs = np.zeros(Ts, dtype=np.int64)
        for j in range(Ts):
            mid = j + 0.5
            for s, t, c in ints:
                if s <= mid < t:
                    labs[j] = c
                    break
        out[p] = labs
    return out


def softmax(z):
    z = np.asarray(z, dtype=np.float64)
    m = np.max(z, axis=1, keepdims=True)
    e = np.exp(z - m)
    return e / np.sum(e, axis=1, keepdims=True)


def metrics_indep(y, pred):
    p, r, f1, sup = precision_recall_fscore_support(y, pred, labels=LABELS_ALL, average=None, zero_division=0)
    return {"macro_f1": float(np.mean(f1)), "foreground_macro_f1": float(np.mean(f1[1:])),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "accuracy": float(np.mean(y == pred)),
            "per_class": {str(c): {"precision": float(p[c]), "recall": float(r[c]),
                                   "f1": float(f1[c]), "support": int(sup[c])} for c in LABELS_ALL},
            "n_samples": int(len(y))}


def prob_metrics(y, Q):
    y = np.asarray(y, dtype=np.int64); Q = np.asarray(Q, dtype=np.float64)
    pred = np.argmax(Q, axis=1).astype(np.int64)
    met = metrics_indep(y, pred)
    n = y.shape[0]; idx = np.arange(n)
    met["nll"] = float(-np.mean(np.log(np.maximum(Q[idx, y], PROB_CLIP))))
    onehot = np.zeros_like(Q); onehot[idx, y] = 1.0
    met["brier"] = float(np.mean(np.sum((Q - onehot) ** 2, axis=1)))
    ent = -np.sum(Q * np.log(np.maximum(Q, PROB_CLIP)), axis=1)
    met["entropy"] = float(np.mean(ent) / math.log(NUM_CLASSES))
    met["background_mass"] = float(np.mean(Q[:, 0]))
    met["entropy_nats"] = float(np.mean(ent))
    met["predicted_background_fraction"] = float(np.mean(pred == 0))
    met["true_background_fraction"] = float(np.mean(y == 0))
    met["mean_max_prob"] = float(np.mean(np.max(Q, axis=1)))
    counts = np.bincount(pred, minlength=NUM_CLASSES).astype(float)
    prob = counts / max(counts.sum(), 1.0); nz = prob > 0
    entp = float(-np.sum(prob[nz] * np.log(prob[nz]))) if np.any(nz) else 0.0
    met["predicted_foreground_classes_present"] = int(np.count_nonzero(counts[1:]))
    met["predicted_effective_classes"] = float(np.exp(entp))
    met["predicted_max_class_share"] = float(np.max(prob))
    conf = np.max(Q, axis=1); correct = (pred == y).astype(float)
    ece = 0.0; edges = np.linspace(0, 1, 11)
    for j in range(10):
        lo, hi = edges[j], edges[j + 1]
        mask = (conf >= lo) & ((conf <= hi) if j == 9 else (conf < hi))
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))
    met["ece_10bin"] = float(ece)
    return met


def prob_metrics_logits(y, logits):
    return prob_metrics(y, softmax(logits))


def metrics_recursive(a, b, name, atol=TOL_ATOL, rtol=TOL_RTOL):
    ok = True; maxd = 0.0
    if isinstance(b, dict):
        if not isinstance(a, dict) or set(a.keys()) != set(b.keys()):
            return False, float("inf")
        for k in b:
            o, d = metrics_recursive(a[k], b[k], name, atol, rtol)
            ok = ok and o; maxd = max(maxd, d)
        return ok, maxd
    if isinstance(b, (list, tuple)):
        if not isinstance(a, (list, tuple)) or len(a) != len(b):
            return False, float("inf")
        for x, y in zip(a, b):
            o, d = metrics_recursive(x, y, name, atol, rtol)
            ok = ok and o; maxd = max(maxd, d)
        return ok, maxd
    if isinstance(b, (bool, str)) or b is None or isinstance(b, (int, np.integer)):
        if isinstance(b, bool):
            eq = bool(a) == bool(b)
        elif b is None:
            eq = a is None
        else:
            try:
                eq = int(a) == int(b)
            except Exception:
                eq = a == b
        return eq, 0.0 if eq else float("inf")
    d = abs(float(a) - float(b))
    update_err(name, d)
    return bool(d <= atol + rtol * abs(float(b))), d


def bootstrap(vec, key):
    vec = np.asarray(vec, dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(x) for x in key])))
    idx = rng.integers(0, 17, size=(10000, 17))
    draws = vec[idx].mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975], method="linear")
    return {"diff_mean": float(vec.mean()), "ci95_low": float(lo), "ci95_high": float(hi),
            "positive": int(np.sum(vec > 0)), "negative": int(np.sum(vec < 0)),
            "zero": int(np.sum(vec == 0)), "draws": 10000}


# ---------- independent preprocessing / feature transforms ----------
def fit_preprocess(pool_arrays, pca_dim=16):
    D = pool_arrays[0].shape[1]
    N = sum(a.shape[0] for a in pool_arrays)
    s1 = np.zeros(D); s2 = np.zeros(D)
    for a in pool_arrays:
        a = np.asarray(a, dtype=np.float64)
        s1 += np.sum(a, axis=0); s2 += np.sum(a * a, axis=0)
    mean = s1 / N; var = np.maximum(s2 / N - mean * mean, 0.0); scale = np.sqrt(var)
    active = np.flatnonzero(scale > 1e-12); scale_out = scale.copy(); scale_out[scale <= 1e-12] = 1.0
    G = np.zeros((len(active), len(active)))
    for a in pool_arrays:
        X = (np.asarray(a, dtype=np.float64)[:, active] - mean[active]) / scale_out[active]
        G += X.T @ X
    G /= N
    ev, V = np.linalg.eigh(0.5 * (G + G.T))
    order = np.argsort(ev)[::-1]; ev = np.maximum(ev[order], 0.0); V = V[:, order]
    svals = np.sqrt(ev); smax = float(svals[0]) if svals.size else 0.0
    rtol = max(N, len(active)) * np.finfo(np.float64).eps * smax
    valid = int(np.count_nonzero(svals > rtol)) if smax > 0 else 0
    keep = min(int(pca_dim), valid, len(active))
    comps = np.zeros((D, int(pca_dim))); cmean = np.zeros(int(pca_dim))
    cscale = np.ones(int(pca_dim)); svo = np.zeros(int(pca_dim))
    for j in range(keep):
        v = V[:, j].copy(); idx = int(np.argmax(np.abs(v)))
        if v[idx] < 0:
            v = -v
        comps[active, j] = v; svo[j] = svals[j]
    pm = np.zeros(int(pca_dim)); ps = np.zeros(int(pca_dim))
    for a in pool_arrays:
        X = (np.asarray(a, dtype=np.float64) - mean) / scale_out
        P = X @ comps
        pm += np.sum(P, axis=0); ps += np.sum(P * P, axis=0)
    pm /= N; pv = np.maximum(ps / N - pm * pm, 0.0)
    cs = np.maximum(np.sqrt(pv), 1e-12); cs[keep:] = 1.0; pm[keep:] = 0.0
    return {"mean": mean, "scale": scale_out, "components": comps,
            "component_mean": pm, "component_scale": cs, "singular_values": svo,
            "n_train_rows": N, "active_dim": int(len(active)), "valid_rank": int(valid),
            "kept_components": int(keep), "rank_tolerance": float(rtol)}


def transform_native(pre, raw):
    return (np.asarray(raw, dtype=np.float64) - pre["mean"]) / pre["scale"]


def transform_teacher_rep(pre, Z, rep):
    if rep == "native":
        return Z
    if rep == "pca16_unscaled":
        P = Z @ pre["components"][:, :16]
        return P - pre["component_mean"][:16]
    if rep == "pca16_standardized":
        P = Z @ pre["components"][:, :16]
        return (P - pre["component_mean"][:16]) / pre["component_scale"][:16]
    if rep == "pca32_standardized":
        P = Z @ pre["components"][:, :32]
        return (P - pre["component_mean"]) / pre["component_scale"]
    raise ValueError(rep)


def transform_student_pca16(pre, Z):
    return ((Z @ pre["components"]) - pre["component_mean"]) / pre["component_scale"]


def load_pool_raw(participants, mod):
    arrs = []
    for p in participants:
        raw = np.load(feature_path(p, mod), allow_pickle=False, mmap_mode="r")
        arrs.append(np.asarray(raw[::2, :], dtype=np.float64)); del raw
    return arrs


def load_sampled_native(pre, p, mod, rows=None):
    raw = np.load(feature_path(p, mod), allow_pickle=False, mmap_mode="r")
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


def load_manifest(r, seed=42):
    return load_json(os.path.join(PRIV_1A, "manifests", f"rot{r}_seed{seed}.json"))




# ---------- independent direct-softmax offset solver ----------
def _direct_softmax(z):
    z = np.asarray(z, dtype=np.float64)
    mx = np.max(z, axis=1, keepdims=True)
    ex = np.exp(z - mx)
    return ex / np.sum(ex, axis=1, keepdims=True)


def _direct_mean_bg_prob(z, delta):
    za = np.asarray(z, dtype=np.float64).copy()
    za[:, 0] += float(delta)
    return float(np.mean(_direct_softmax(za)[:, 0]))


def _direct_reference_mean_bg_prob(z):
    return float(np.mean(_direct_softmax(z)[:, 0]))


def independent_solve_offset(z, target_q):
    z = np.asarray(z, dtype=np.float64)
    q = float(target_q)
    if z.ndim != 2 or z.shape[1] != NUM_CLASSES or not np.all(np.isfinite(z)):
        raise ValueError("bad logits")
    if not (0.0 < q < 1.0):
        raise ValueError("bad target q")

    def f(delta):
        return _direct_mean_bg_prob(z, delta) - q

    f0 = f(0.0)
    if abs(f0) <= 1e-15:
        return {"delta": 0.0, "residual_abs": abs(f0), "target_q": q, "method": "identity_noop"}
    if f0 < 0.0:
        lo, hi = 0.0, 1.0
        f_lo = f0
        f_hi = f(hi)
        k = 0
        while f_hi < 0.0 and k < 80:
            hi *= 2.0; f_hi = f(hi); k += 1
        if f_hi < 0.0:
            raise RuntimeError("bracket above failed")
    else:
        lo, hi = -1.0, 0.0
        f_lo = f(lo); f_hi = f0
        k = 0
        while f_lo > 0.0 and k < 80:
            lo *= 2.0; f_lo = f(lo); k += 1
        if f_lo > 0.0:
            raise RuntimeError("bracket below failed")
    delta = float(brentq(f, lo, hi, xtol=1e-14, rtol=1e-14, maxiter=200))
    residual = abs(_direct_mean_bg_prob(z, delta) - q)
    if residual > PROB_RESIDUAL_MAX:
        a_lo, a_hi = float(lo), float(hi)
        best_d, best_r = delta, residual
        for _ in range(100):
            mid = 0.5 * (a_lo + a_hi)
            fm = f(mid)
            if abs(fm) < best_r:
                best_d, best_r = mid, abs(fm)
            if fm < 0.0:
                a_lo = mid
            else:
                a_hi = mid
            if a_hi - a_lo <= 1e-14:
                break
        delta = float(best_d)
        residual = abs(_direct_mean_bg_prob(z, delta) - q)
    return {"delta": delta, "residual_abs": float(residual), "target_q": q,
            "method": "direct_softmax_brentq_bracketed"}


def _add_bg(logits, delta):
    za = np.asarray(logits, dtype=np.float64).copy()
    za[:, 0] += float(delta)
    return za


def foreground_invariance_indep(base_logits, adjusted_logits):
    base = np.asarray(base_logits, dtype=np.float64)
    adj = np.asarray(adjusted_logits, dtype=np.float64)
    fg_b = base[:, 1:]
    fg_a = adj[:, 1:]
    pair_b = fg_b[:, None, :] - fg_b[:, :, None]
    pair_a = fg_a[:, None, :] - fg_a[:, :, None]
    arg_b = np.argmax(fg_b, axis=1)
    arg_a = np.argmax(fg_a, axis=1)
    pb = _direct_softmax(fg_b)
    pa = _direct_softmax(fg_a)
    checks = {
        "foreground_logits_exact": bool(np.array_equal(fg_b, fg_a)),
        "foreground_pairwise_differences_exact": bool(np.array_equal(pair_b, pair_a)),
        "foreground_only_argmax_exact": bool(np.array_equal(arg_b, arg_a)),
        "restricted_foreground_probabilities_exact": bool(np.array_equal(pb, pa)),
    }
    details = {
        "foreground_max_abs_diff": float(np.max(np.abs(fg_a - fg_b))) if fg_a.size else 0.0,
        "foreground_pairwise_max_abs_diff": float(np.max(np.abs(pair_a - pair_b))) if pair_a.size else 0.0,
        "foreground_only_argmax_disagreements": int(np.sum(arg_a != arg_b)),
        "restricted_prob_max_abs_diff": float(np.max(np.abs(pa - pb))) if pa.size else 0.0,
    }
    return {"passed": bool(all(checks.values())), "checks": checks, "details": details}


# ---------- independent arm/transition metric reconstruction ----------
def arm_metrics_indep(y_true, logits):
    y = np.asarray(y_true, dtype=np.int64)
    logits = np.asarray(logits, dtype=np.float64)
    Q = softmax(logits)
    met = prob_metrics(y, Q)
    rec = {m: met[m] for m in CONTINUOUS_METRICS_10}
    rec["true_background_fraction"] = float(met["true_background_fraction"])
    rec["foreground_prevalence"] = float(np.mean(y > 0))
    rec["mean_max_prob"] = float(met["mean_max_prob"])
    rec["predicted_foreground_classes_present"] = int(met["predicted_foreground_classes_present"])
    rec["predicted_effective_classes"] = float(met["predicted_effective_classes"])
    rec["predicted_max_class_share"] = float(met["predicted_max_class_share"])
    rec["foreground_coverage_fraction"] = float(met["predicted_foreground_classes_present"] / 18.0)
    rec["background_precision"] = float(met["per_class"]["0"]["precision"])
    rec["background_recall"] = float(met["per_class"]["0"]["recall"])
    y_fg_bin = (y > 0).astype(np.int64)
    score_fg = 1.0 - Q[:, 0]
    rec["foreground_vs_background_auroc"] = float(roc_auc_score(y_fg_bin, score_fg))
    rec["foreground_vs_background_auprc"] = float(average_precision_score(y_fg_bin, score_fg))
    mask = y > 0
    y_f = y[mask]
    fg_logits = logits[mask, 1:]
    probs_f = _direct_softmax(fg_logits)
    pred_f = np.argmax(probs_f, axis=1) + 1
    p_c, r_c, f1_c, sup_c = precision_recall_fscore_support(
        y_f, pred_f, labels=list(range(1, 19)), average=None, zero_division=0)
    rec["restricted_macro_f1"] = float(np.mean(f1_c))
    rec["restricted_balanced_accuracy"] = float(balanced_accuracy_score(y_f, pred_f))
    rec["restricted_top1_accuracy"] = float(np.mean(pred_f == y_f))
    idx = np.arange(y_f.shape[0])
    rec["restricted_nll"] = float(-np.mean(np.log(np.maximum(probs_f[idx, y_f - 1], 1e-12))))
    rec["restricted_per_class_recall"] = [float(x) for x in r_c]
    true_logit = fg_logits[idx, y_f - 1]
    ranks = 1 + np.sum(fg_logits > true_logit[:, None], axis=1)
    rec["restricted_mean_true_class_rank"] = float(np.mean(ranks))
    rec["restricted_median_true_class_rank"] = float(np.median(ranks))
    rec["restricted_top3_accuracy"] = float(np.mean(ranks <= 3))
    rec["restricted_top5_accuracy"] = float(np.mean(ranks <= 5))
    rec["n_eval_rows"] = int(y.shape[0])
    rec["n_true_foreground"] = int(np.sum(mask))
    return rec


def transition_metrics_indep(y_true, logits_control, logits_E):
    y = np.asarray(y_true, dtype=np.int64)
    ctrl = np.asarray(logits_control, dtype=np.float64)
    e = np.asarray(logits_E, dtype=np.float64)
    mask = y > 0
    y_f = y[mask]
    n_fg = int(y_f.shape[0])
    fg_c = ctrl[mask, 1:]
    fg_e = e[mask, 1:]
    pc = _direct_softmax(fg_c)
    pe = _direct_softmax(fg_e)
    pred_c = np.argmax(pc, axis=1) + 1
    pred_e = np.argmax(pe, axis=1) + 1
    idx = np.arange(n_fg)
    tlc = fg_c[idx, y_f - 1]
    tle = fg_e[idx, y_f - 1]
    rc = 1 + np.sum(fg_c > tlc[:, None], axis=1)
    re = 1 + np.sum(fg_e > tle[:, None], axis=1)
    cc = pred_c == y_f
    ce = pred_e == y_f
    c2i = cc & (~ce)
    i2c = (~cc) & ce
    bc = cc & ce
    bi = (~cc) & (~ce)
    return {
        "n_true_foreground": int(n_fg),
        "control_restricted_top1_accuracy": float(np.mean(cc)),
        "E_restricted_top1_accuracy": float(np.mean(ce)),
        "mean_rank_control": float(np.mean(rc)),
        "mean_rank_E": float(np.mean(re)),
        "mean_rank_diff_E_minus_control": float(np.mean(re - rc)),
        "fraction_rank_improved": float(np.mean(re < rc)),
        "fraction_rank_worsened": float(np.mean(re > rc)),
        "fraction_rank_unchanged": float(np.mean(re == rc)),
        "mean_abs_rank_change": float(np.mean(np.abs(re - rc))),
        "correct_to_incorrect_rate": float(np.mean(c2i)),
        "incorrect_to_correct_rate": float(np.mean(i2c)),
        "correct_to_incorrect_count": int(np.sum(c2i)),
        "incorrect_to_correct_count": int(np.sum(i2c)),
        "both_correct_rate": float(np.mean(bc)),
        "both_incorrect_rate": float(np.mean(bi)),
    }


CONTINUOUS_METRICS_10 = [
    "macro_f1", "balanced_accuracy", "foreground_macro_f1", "accuracy",
    "nll", "brier", "entropy", "background_mass", "predicted_background_fraction",
    "ece_10bin",
]


def _expected_env_ok(obj):
    exp = {"OPENBLAS_CORETYPE": "Haswell", "FLEXIBLAS": "openblas",
           "NPY_DISABLE_CPU_FEATURES": "X86_V4,AVX512_ICL,AVX512_SPR",
           "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    return all(obj.get(k) == v for k, v in exp.items())


def compile_checks(proto):
    check("protocol_status_frozen", proto.get("status") == "FROZEN_BEFORE_SCORING", sha256_file(PROTO))
    pins_ok = True
    bad = []
    for rel, sha in proto["pinned_code_sha256"].items():
        pth = os.path.join(REPO, rel)
        if not os.path.isfile(pth) or sha256_file(pth) != sha:
            pins_ok = False; bad.append(rel)
    check("pinned_code_hashes_match", pins_ok, bad)
    check("pbr1a_protocol_hash_preserved", sha256_file(PROTO_1A) == PBR1A_SHA)
    check("pbr1b_protocol_hash_preserved", sha256_file(PROTO_1B) == PBR1B_SHA)
    check("pbr1br_protocol_hash_preserved", sha256_file(PROTO_1BR) == PBR1BR_SHA)
    check("pbr1c_protocol_hash_preserved", sha256_file(PROTO_1C) == PBR1C_SHA)
    check("pbr1cr_protocol_hash_preserved", sha256_file(PROTO_1CR) == PBR1CR_SHA)
    prereq = proto["prerequisites"]
    hp = True
    for rel, sha in prereq["historical_pbr1cr_public_outputs_sha256_preserved"].items():
        if not os.path.isfile(os.path.join(REPO, rel)) or sha256_file(os.path.join(REPO, rel)) != sha:
            hp = False
    check("historical_pbr1cr_public_outputs_preserved", hp,
          len(prereq["historical_pbr1cr_public_outputs_sha256_preserved"]))
    hpr = True
    for rel, sha in prereq["historical_pbr1cr_private_dependencies_sha256_preserved"].items():
        if not os.path.isfile(os.path.join(PRIV_1CR, rel)) or sha256_file(os.path.join(PRIV_1CR, rel)) != sha:
            hpr = False
    check("historical_pbr1cr_private_dependencies_preserved", hpr,
          len(prereq["historical_pbr1cr_private_dependencies_sha256_preserved"]))
    hpc = True
    for rel, sha in prereq["historical_pbr1c_private_dependencies_sha256_preserved"].items():
        if not os.path.isfile(os.path.join(PRIV_1C, rel)) or sha256_file(os.path.join(PRIV_1C, rel)) != sha:
            hpc = False
    check("historical_pbr1c_private_dependencies_preserved", hpc,
          len(prereq["historical_pbr1c_private_dependencies_sha256_preserved"]))
    hbrp = True
    for rel, sha in prereq["historical_pbr1br_private_dependencies_sha256_preserved"].items():
        if not os.path.isfile(os.path.join(PRIV_1BR, rel)) or sha256_file(os.path.join(PRIV_1BR, rel)) != sha:
            hbrp = False
    check("historical_pbr1br_private_dependencies_preserved", hbrp,
          len(prereq["historical_pbr1br_private_dependencies_sha256_preserved"]))
    hbrpub = True
    for rel, sha in prereq["historical_pbr1br_public_outputs_sha256_preserved"].items():
        if not os.path.isfile(os.path.join(REPO, rel)) or sha256_file(os.path.join(REPO, rel)) != sha:
            hbrpub = False
    check("historical_pbr1br_public_outputs_preserved", hbrpub,
          len(prereq["historical_pbr1br_public_outputs_sha256_preserved"]))
    check("deterministic_blas_numpy_environment",
          os.environ.get("OPENBLAS_CORETYPE") == "Haswell" and
          os.environ.get("FLEXIBLAS") == "openblas" and
          os.environ.get("NPY_DISABLE_CPU_FEATURES") == "X86_V4,AVX512_ICL,AVX512_SPR" and
          os.environ.get("OMP_NUM_THREADS") == "1" and
          os.environ.get("OPENBLAS_NUM_THREADS") == "1" and
          os.environ.get("MKL_NUM_THREADS") == "1")
    import ast
    tree = ast.parse(open(__file__, "r", encoding="utf-8").read())
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
    check("verifier_has_no_production_imports",
          not any(x.startswith(("pbr1a_", "pbr1b_", "pbr1br_", "pbr1c_", "pbr1cr_", "pbr1d_")) for x in imports),
          sorted(imports))
    import subprocess
    commits = subprocess.check_output(
        ["git", "-C", REPO, "log", "--all", "--reverse", "--format=%H", "--",
         "acmmm/paper_b/pbr1d/CMJ_PBR1D_PROTOCOL_FROZEN.json"], text=True).strip().splitlines()
    frozen_ok = False; freeze_hash = None
    for commit in commits:
        try:
            blob = subprocess.check_output(
                ["git", "-C", REPO, "show", f"{commit}:acmmm/paper_b/pbr1d/CMJ_PBR1D_PROTOCOL_FROZEN.json"],
                stderr=subprocess.DEVNULL)
            if hashlib.sha256(blob).hexdigest() == sha256_file(PROTO):
                frozen_ok = True; freeze_hash = commit
                for rel in ("acmmm/paper_b/PB_R1D_RESULTS.json",
                            "acmmm/paper_b/CMJ_PBR1D_COMPARISON_TABLE.csv",
                            "acmmm/paper_b/PB_R1D_REPORT.md"):
                    if subprocess.run(["git", "-C", REPO, "cat-file", "-e", f"{commit}:{rel}"],
                                      stderr=subprocess.DEVNULL).returncode == 0:
                        frozen_ok = False
                break
        except subprocess.CalledProcessError:
            continue
    check("protocol_frozen_committed_before_outputs", frozen_ok, freeze_hash)


def stage1(proto):
    t0 = time.perf_counter(); c0 = time.process_time()
    compile_checks(proto)
    imap = proto.get("instruction_to_protocol_map", {})
    req_map = ["step1_reconstruct_and_reuse", "step2_posthoc_controls",
               "step3_foreground_isolation", "step4_paired_effects",
               "step5_independent_verification"]
    check("protocol_instruction_map_complete",
          all(k in imap for k in req_map) and
          set(proto.get("scoring_grid_and_counts", {}).get("arms", [])) == set(ARMS))
    # Independent offset solver identity/no-op/invariance/monotonicity tests.
    rng = np.random.Generator(np.random.PCG64(20261231))
    z = rng.normal(0.0, 2.0, size=(43, NUM_CLASSES))
    z_ref = rng.normal(0.5, 1.7, size=(41, NUM_CLASSES))
    q_ref = _direct_reference_mean_bg_prob(z_ref)
    sol = independent_solve_offset(z, q_ref)
    sol_self = independent_solve_offset(z, _direct_reference_mean_bg_prob(z))
    n = z.shape[0]; idx = np.arange(n, dtype=np.float64)
    offs = np.sin(idx * 0.41) * 5.5 + np.cos(idx * 0.97) * 2.0
    sol_shift = independent_solve_offset(z + offs[:, None], q_ref)
    z_adj = _add_bg(z, sol["delta"])
    z_shift_adj = _add_bg(z + offs[:, None], sol_shift["delta"])
    p1 = _direct_softmax(z_adj); p2 = _direct_softmax(z_shift_adj)
    grid = np.linspace(-5.0, 5.0, 15)
    vals = np.array([_direct_mean_bg_prob(z, d) for d in grid], dtype=np.float64)
    inv = foreground_invariance_indep(z, z_adj)
    z_noop = _add_bg(z, 0.0)
    check("stage1_independent_offset_residual", sol["residual_abs"] <= PROB_RESIDUAL_MAX,
          {"residual": sol["residual_abs"], "delta": sol["delta"]})
    check("stage1_identity_self_match", abs(sol_self["delta"]) <= 1e-12 and sol_self["residual_abs"] <= PROB_RESIDUAL_MAX,
          {"delta": sol_self["delta"], "residual": sol_self["residual_abs"]})
    check("stage1_noop_zero_offset_exact",
          bool(np.array_equal(z, z_noop) and np.array_equal(_direct_softmax(z), _direct_softmax(z_noop))))
    check("stage1_common_logit_offset_invariance",
          abs(sol["delta"] - sol_shift["delta"]) <= 1e-10 and
          float(np.max(np.abs(p1 - p2))) <= 1e-10,
          {"delta_diff": abs(sol["delta"] - sol_shift["delta"]), "prob_diff": float(np.max(np.abs(p1 - p2)))})
    check("stage1_monotonicity", bool(np.all(np.diff(vals) > 0.0)),
          {"min_step": float(np.min(np.diff(vals)))})
    check("stage1_foreground_invariance", bool(inv["passed"]), inv["details"])
    return {"checks": CHECKS, "max_errors": MAX_ERR,
            "runtime": {"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0,
                        "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024}}


def stage2(proto):
    t0 = time.perf_counter(); c0 = time.process_time()
    compile_checks(proto)
    counts_ok = True
    env_ok = True
    map_ok = True
    pre_ok = True
    hist_ok = True
    teacher_ok = True
    offset_ok = True
    control_ok = True
    metrics_ok = True
    trans_ok = True
    n_metric_records = 0
    n_trans_records = 0
    n_orig_pred = 0
    n_corr_pred = 0
    max_hist_err = 0.0
    max_metric_err = 0.0
    max_trans_err = 0.0
    max_teacher_delta_diff = 0.0
    max_teacher_resid = 0.0
    max_offset_resid = 0.0
    max_offset_delta_diff = 0.0
    max_fg_diff = 0.0
    max_pair_diff = 0.0
    max_argmax_dis = 0
    for r in range(N_ROTATIONS):
        rd = load_json(os.path.join(PRIV_1D, "rotations", f"rot{r}.json"))
        if rd.get("protocol_sha256") != sha256_file(PROTO) or int(rd.get("rotation", -1)) != r:
            counts_ok = False
        if not _expected_env_ok(rd.get("numerical_environment", {})):
            env_ok = False
        exp_counts = {
            "n_cell_arms": 80, "n_per_cell_eval_participants": 4,
            "n_arm_metric_records": 320, "n_offset_metadata_entries": 48,
            "n_teacher_delta_checks": 8, "n_foreground_transition_groups": 64,
            "n_foreground_transition_participant_records": 256,
        }
        if rd.get("counts") != exp_counts:
            counts_ok = False
        if (len(rd.get("cells", [])) != 80 or len(rd.get("offset_metadata", {})) != 48 or
                len(rd.get("teacher_delta_checks", {})) != 8 or
                len(rd.get("foreground_transitions", {})) != 64):
            counts_ok = False
        roles = rotation_roles(r)
        anchors = roles["paired_anchor"]; eval_ps = roles["eval"]
        if rd.get("roles") != roles:
            counts_ok = False
        p1cr_rot_path = os.path.join(PRIV_1CR, "rotations", f"rot{r}.json")
        p1cr_rot = load_json(p1cr_rot_path)
        if C_safe_sha(p1cr_rot_path) != rd.get("pbr1cr_rotation_file_sha256"):
            map_ok = False
        p1cr_models_path = os.path.join(PRIV_1CR, "models", f"rot{r}.npz")
        p1cr_preds_path = os.path.join(PRIV_1CR, "predictions", f"rot{r}.npz")
        p1br_models_path = os.path.join(PRIV_1BR, "models", f"rot{r}.npz")
        p1br_preds_path = os.path.join(PRIV_1BR, "predictions", f"rot{r}.npz")
        if C_safe_sha(p1cr_models_path) != rd.get("pbr1cr_models_file_sha256") or \
                C_safe_sha(p1cr_preds_path) != rd.get("pbr1cr_predictions_file_sha256") or \
                C_safe_sha(p1br_models_path) != rd.get("pbr1br_models_file_sha256") or \
                C_safe_sha(p1br_preds_path) != rd.get("pbr1br_predictions_file_sha256"):
            map_ok = False
        ta = load_json(os.path.join(PRIV_1C, "teachers", f"rot{r}.json"))
        tm = np.load(os.path.join(PRIV_1C, "teachers", f"rot{r}.npz"))
        teacher_maps = {}
        for rep in TEACHERS:
            Wt = np.asarray(tm[f"W__{rep}"], dtype=np.float64)
            bt = np.asarray(tm[f"b__{rep}"], dtype=np.float64)
            hh = hashlib.sha256(Wt.tobytes() + bt.tobytes()).hexdigest()
            if hh != ta["teachers"][rep]["map_sha256"] or hh != rd["pbr1c_teacher_map_hashes"][rep] or \
                    hh != p1cr_rot["pbr1c_teacher_map_hashes"][rep]:
                map_ok = False
            teacher_maps[rep] = (Wt, bt)
        tm.close()
        p1cr_models = np.load(p1cr_models_path)
        p1cr_preds = np.load(p1cr_preds_path)
        p1br_models = np.load(p1br_models_path)
        p1br_preds = np.load(p1br_preds_path)
        # Independent preprocessing parity
        imu_pool = load_pool_raw(roles["imu_only"], "inertial")
        pre_imu = fit_preprocess(imu_pool, pca_dim=16); del imu_pool
        vid_pool = load_pool_raw(roles["video_labeled"], "visual")
        pre_vid = fit_preprocess(vid_pool, pca_dim=32); del vid_pool
        r1a = load_json(os.path.join(PRIV_1A, "rotations", f"rot{r}.json"))
        for mod, pre in (("inertial", pre_imu), ("visual", pre_vid)):
            st = r1a["preprocessing"][mod]
            ok_sv, _ = close_arr(pre["singular_values"][:16], st["singular_values"], "stage2_pre_sv")
            ok_cs, _ = close_arr(pre["component_scale"][:16], st["component_scale"], "stage2_pre_cs")
            ok_int = (int(pre["n_train_rows"]) == int(st["n_train_rows"]) and
                      int(pre["active_dim"]) == int(st["active_dim"]) and
                      int(pre["valid_rank"]) == int(st["valid_rank"]))
            if not (ok_sv and ok_cs and ok_int):
                pre_ok = False
        eval_imu = {"native": {}, "pca16": {}}
        for p in eval_ps:
            zi = load_sampled_native(pre_imu, p, "inertial", None)
            eval_imu["native"][p] = zi
            eval_imu["pca16"][p] = transform_student_pca16(pre_imu, zi)
        labels = load_labels()
        cell_by_key = {}
        for cell in rd["cells"]:
            key = (cell["condition_key"], cell["teacher_representation"],
                   cell["student_representation"], cell["arm"])
            cell_by_key[key] = cell
        if len(cell_by_key) != 80:
            counts_ok = False
        orig_cells = {}
        for c in p1cr_rot["reused_original_cells"]:
            if c.get("method") == METHOD and c.get("teacher_variant", "original") == "original":
                orig_cells[(c["condition_key"], c["teacher_representation"], c["student_representation"])] = c
        corr_cells = {}
        for c in p1cr_rot["new_cells"]:
            if c.get("method") == METHOD and c.get("teacher_variant") == CORRECTED:
                corr_cells[(c["condition_key"], c["teacher_representation"], c["student_representation"])] = c
        for cond in CONDITIONS:
            rows_by_p = manifest_rows(load_manifest(r, 42), cond)
            imu_anchor = {p: load_sampled_native(pre_imu, p, "inertial", rows_by_p[p]) for p in anchors}
            vid_anchor = {p: load_sampled_native(pre_vid, p, "visual", rows_by_p[p]) for p in anchors}
            teacher_anchor_logits = {}
            for rep in TEACHERS:
                Z = np.concatenate([transform_teacher_rep(pre_vid, vid_anchor[p], rep) for p in anchors], axis=0)
                Wt, bt = teacher_maps[rep]
                teacher_anchor_logits[rep] = Z @ Wt.T + bt[None, :]
            q_teacher_orig = {rep: _direct_reference_mean_bg_prob(teacher_anchor_logits[rep]) for rep in TEACHERS}
            X_anchor = {
                "native": np.concatenate([imu_anchor[p] for p in anchors], axis=0),
                "pca16": np.concatenate([transform_student_pca16(pre_imu, imu_anchor[p]) for p in anchors], axis=0),
            }
            for trep in TEACHERS:
                meta = p1cr_rot["matching_metadata"].get(f"{cond}|{trep}")
                if meta is None or meta.get("reference_teacher") != REF_TEACHER[trep]:
                    teacher_ok = False; continue
                q_ref = q_teacher_orig[meta["reference_teacher"]]
                sol_t = independent_solve_offset(teacher_anchor_logits[trep], q_ref)
                delta_stored = float(meta["delta"])
                ddiff = abs(sol_t["delta"] - delta_stored)
                q_corr_teacher = _direct_mean_bg_prob(teacher_anchor_logits[trep], delta_stored)
                stored_adj_diff = abs(q_corr_teacher - float(meta["adjusted_mean_bg_prob"]))
                stored_tgt_diff = abs(q_ref - float(meta["target_reference_mean_bg_prob"]))
                if (sol_t["residual_abs"] > PROB_RESIDUAL_MAX or
                        ddiff > TOL_ATOL + TOL_RTOL * abs(delta_stored) or
                        stored_adj_diff > PROB_RESIDUAL_MAX or stored_tgt_diff > TOL_ATOL + TOL_RTOL * abs(q_ref)):
                    teacher_ok = False
                max_teacher_delta_diff = max(max_teacher_delta_diff, ddiff, stored_adj_diff, stored_tgt_diff)
                max_teacher_resid = max(max_teacher_resid, sol_t["residual_abs"])
                tchk = rd["teacher_delta_checks"].get(f"{cond}|{trep}")
                if tchk is None or not tchk.get("checks_passed"):
                    teacher_ok = False
                else:
                    for fld, val in (("delta_abs_diff", ddiff), ("stored_adjusted_prob_abs_diff", stored_adj_diff),
                                     ("recomputed_teacher_delta_residual_abs", sol_t["residual_abs"])):
                        ok, _ = close_num(val, tchk.get(fld), "stage2_teacher_delta_meta")
                        if not ok:
                            teacher_ok = False
                for srep in STUDENTS:
                    oc = orig_cells.get((cond, trep, srep)); ec = corr_cells.get((cond, trep, srep))
                    if oc is None or ec is None:
                        counts_ok = False; continue
                    fidA = oc["fit_id"]; fidE = ec["fit_id"]
                    WA = np.asarray(p1br_models[f"W__{fidA}"], dtype=np.float64)
                    bA = np.asarray(p1br_models[f"b__{fidA}"], dtype=np.float64)
                    WE = np.asarray(p1cr_models[f"W__{fidE}"], dtype=np.float64)
                    bE = np.asarray(p1cr_models[f"b__{fidE}"], dtype=np.float64)
                    zA = {}; zE = {}
                    for p in eval_ps:
                        za = eval_imu[srep][p] @ WA.T + bA[None, :]
                        ze = eval_imu[srep][p] @ WE.T + bE[None, :]
                        zA[p] = za; zE[p] = ze
                        if not np.array_equal(np.argmax(za, axis=1).astype(np.int8), p1br_preds[f"{fidA}|{p}"]):
                            hist_ok = False
                        if not np.array_equal(np.argmax(ze, axis=1).astype(np.int8), p1cr_preds[f"{fidE}|{p}"]):
                            hist_ok = False
                        n_orig_pred += 1; n_corr_pred += 1
                        met_a = prob_metrics_logits(labels[p], za)
                        met_e = prob_metrics_logits(labels[p], ze)
                        ok_a, ea = metrics_recursive(oc["metrics_by_participant"][p], met_a, "stage2_histA")
                        ok_e, ee = metrics_recursive(ec["metrics_by_participant"][p], met_e, "stage2_histE")
                        max_hist_err = max(max_hist_err, ea, ee)
                        if not (ok_a and ok_e):
                            hist_ok = False
                    zA_anchor = X_anchor[srep] @ WA.T + bA[None, :]
                    zE_anchor = X_anchor[srep] @ WE.T + bE[None, :]
                    qE_anchor = _direct_reference_mean_bg_prob(zE_anchor)
                    sol_C = independent_solve_offset(zA_anchor, q_corr_teacher)
                    sol_D = independent_solve_offset(zA_anchor, qE_anchor)
                    for nm, sol in (("C", sol_C), ("D", sol_D)):
                        if sol["residual_abs"] > PROB_RESIDUAL_MAX:
                            offset_ok = False
                        max_offset_resid = max(max_offset_resid, sol["residual_abs"])
                        om = rd["offset_metadata"].get(f"{cond}|{trep}|{srep}|{nm}")
                        if om is None:
                            offset_ok = False; continue
                        ok_d, de = close_num(sol["delta"], om.get("offset_delta"), "stage2_offset_delta")
                        max_offset_delta_diff = max(max_offset_delta_diff, de)
                        ok_r, _ = close_num(sol["residual_abs"], om.get("residual_abs"), "stage2_offset_resid")
                        ok_t, _ = close_num(sol["target_q"], om.get("target_q"), "stage2_offset_target")
                        if not (ok_d and ok_r and ok_t and om.get("foreground_invariance_all_passed") is True and
                                om.get("foreground_max_abs_diff") == 0.0 and
                                om.get("foreground_pairwise_max_abs_diff") == 0.0 and
                                om.get("foreground_only_argmax_disagreements") == 0 and
                                om.get("used_evaluation_observations_for_fit") is False):
                            offset_ok = False
                    # B offset metadata parity.
                    omB = rd["offset_metadata"].get(f"{cond}|{trep}|{srep}|B")
                    if omB is None:
                        offset_ok = False
                    else:
                        ok_b, eb = close_num(delta_stored, omB.get("offset_delta"), "stage2_offset_B")
                        max_offset_delta_diff = max(max_offset_delta_diff, eb)
                        if not (ok_b and omB.get("foreground_invariance_all_passed") is True and
                                omB.get("foreground_max_abs_diff") == 0.0 and
                                omB.get("foreground_pairwise_max_abs_diff") == 0.0 and
                                omB.get("foreground_only_argmax_disagreements") == 0 and
                                omB.get("used_evaluation_observations_for_fit") is False):
                            offset_ok = False
                    # Build arms independently and check foreground invariance.
                    offs_ind = {"B": sol_t["delta"], "C": sol_C["delta"], "D": sol_D["delta"]}
                    arms_eval = {p: {"A": zA[p], "E": zE[p]} for p in eval_ps}
                    for arm in CONTROL_ARMS:
                        for p in eval_ps:
                            arms_eval[p][arm] = _add_bg(zA[p], offs_ind[arm])
                            chk = foreground_invariance_indep(zA[p], arms_eval[p][arm])
                            if not chk["passed"]:
                                control_ok = False
                            max_fg_diff = max(max_fg_diff, chk["details"]["foreground_max_abs_diff"])
                            max_pair_diff = max(max_pair_diff, chk["details"]["foreground_pairwise_max_abs_diff"])
                            max_argmax_dis = max(max_argmax_dis, chk["details"]["foreground_only_argmax_disagreements"])
                        if arm in ("C", "D"):
                            chk_a = foreground_invariance_indep(zA_anchor, _add_bg(zA_anchor, offs_ind[arm]))
                            if not chk_a["passed"]:
                                control_ok = False
                            max_fg_diff = max(max_fg_diff, chk_a["details"]["foreground_max_abs_diff"])
                            max_pair_diff = max(max_pair_diff, chk_a["details"]["foreground_pairwise_max_abs_diff"])
                            max_argmax_dis = max(max_argmax_dis, chk_a["details"]["foreground_only_argmax_disagreements"])
                    # Arm metrics reconstruction.
                    for arm in ARMS:
                        ckey = (cond, trep, srep, arm)
                        cell = cell_by_key.get(ckey)
                        if cell is None:
                            metrics_ok = False; continue
                        for p in eval_ps:
                            met_ind = arm_metrics_indep(labels[p], arms_eval[p][arm])
                            ok, err = metrics_recursive(cell["metrics_by_participant"][p], met_ind, "stage2_arm_metrics")
                            max_metric_err = max(max_metric_err, err)
                            if not ok:
                                metrics_ok = False
                            n_metric_records += 1
                    # Transition/ranking reconstruction.
                    for control in ("A", "B", "C", "D"):
                        tkey = f"{cond}|{trep}|{srep}|E_vs_{control}"
                        tr = rd["foreground_transitions"].get(tkey)
                        if tr is None:
                            trans_ok = False; continue
                        for p in eval_ps:
                            t_ind = transition_metrics_indep(labels[p], arms_eval[p][control], arms_eval[p]["E"])
                            ok, err = metrics_recursive(tr[p], t_ind, "stage2_transitions")
                            max_trans_err = max(max_trans_err, err)
                            if not ok:
                                trans_ok = False
                            n_trans_records += 1
        # Rotation-level summary parity flags
        hp = rd.get("historical_parity", {})
        if not (hp.get("original_predictions_all_exact") is True and
                hp.get("corrected_predictions_all_exact") is True and
                hp.get("original_metrics_all_close") is True and
                hp.get("corrected_metrics_all_close") is True and
                hp.get("original_predictions_checked") == 64 and
                hp.get("corrected_predictions_checked") == 64):
            hist_ok = False
        cc = rd.get("control_checks", {})
        if not (cc.get("all_passed") is True and
                cc.get("max_foreground_abs_diff") == 0.0 and
                cc.get("max_foreground_pairwise_abs_diff") == 0.0 and
                cc.get("max_foreground_only_argmax_disagreements") == 0 and
                float(cc.get("max_offset_fit_residual_abs", 1.0)) <= PROB_RESIDUAL_MAX):
            control_ok = False
        if not (rd.get("offset_self_test", {}).get("passed") is True and
                rd.get("matching_self_test", {}).get("passed") is True):
            offset_ok = False
        p1cr_models.close(); p1cr_preds.close(); p1br_models.close(); p1br_preds.close()
    check("stage2_protocol_env_counts_and_manifests", counts_ok and env_ok and pre_ok)
    check("stage2_teacher_map_and_dependency_hashes", map_ok)
    check("stage2_historical_predictions_and_metrics_parity",
          hist_ok and n_orig_pred == 16 * 4 * 17 and n_corr_pred == 16 * 4 * 17,
          {"orig_pred": n_orig_pred, "corr_pred": n_corr_pred, "max_metric_err": max_hist_err})
    check("stage2_independent_teacher_delta_reconstruction", teacher_ok,
          {"max_delta_or_target_diff": max_teacher_delta_diff, "max_residual": max_teacher_resid})
    check("stage2_independent_C_D_offsets_and_control_metadata", offset_ok,
          {"max_residual": max_offset_resid, "max_delta_diff": max_offset_delta_diff})
    check("stage2_B_to_D_foreground_invariance", control_ok,
          {"max_fg_diff": max_fg_diff, "max_pairwise_diff": max_pair_diff,
           "max_argmax_disagreements": max_argmax_dis})
    check("stage2_arm_metric_reconstruction_all_80_cells",
          metrics_ok and n_metric_records == 80 * 4 * 17,
          {"records": n_metric_records, "max_err": max_metric_err})
    check("stage2_transition_and_ranking_reconstruction",
          trans_ok and n_trans_records == 64 * 4 * 17,
          {"records": n_trans_records, "max_err": max_trans_err})
    return {"checks": CHECKS, "max_errors": MAX_ERR,
            "runtime": {"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0,
                        "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024}}


def C_safe_sha(path):
    return sha256_file(path)


# ---------- stage3 aggregate / contrasts / CSV ----------
def stage3(proto):
    t0 = time.perf_counter(); c0 = time.process_time()
    compile_checks(proto)
    check("results_json_exists", os.path.isfile(RESULTS))
    check("csv_exists", os.path.isfile(CSV_PATH))
    res = load_json(RESULTS)
    check("results_schema_protocol",
          res.get("schema") == "pbr1d-public-results-v1" and
          res.get("protocol_sha256") == sha256_file(PROTO) and
          res.get("pbr1cr_protocol_sha256") == PBR1CR_SHA)
    check("results_deterministic_env", _expected_env_ok(res.get("numerical_environment", {})))
    definitions = res.get("definitions", {})
    check("results_definitions_separate_restricted_from_19class",
          all(k in definitions for k in ("continuous_19class_metrics", "foreground_vs_background_auroc_auprc",
                                         "foreground_coverage", "restricted_foreground_metrics",
                                         "transitions", "offset_verification", "primary_diagnostic",
                                         "all_pair_view")))
    cell_units = collections.defaultdict(lambda: collections.defaultdict(list))
    trans_units = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in range(N_ROTATIONS):
        rd = load_json(os.path.join(PRIV_1D, "rotations", f"rot{r}.json"))
        for cell in rd["cells"]:
            key = (cell["condition_key"], cell["teacher_representation"],
                   cell["student_representation"], cell["arm"])
            for p, met in cell["metrics_by_participant"].items():
                cell_units[key][p].append(met)
        for tk, pmap in rd["foreground_transitions"].items():
            parts = tk.split("|")
            control = parts[3].split("E_vs_")[1]
            key = (parts[0], parts[1], parts[2], control)
            for p, met in pmap.items():
                trans_units[key][p].append(met)
    cell_pm = {}; trans_pm = {}
    for key, pmap in cell_units.items():
        if set(pmap.keys()) != set(PARTICIPANTS) or any(len(v) != 4 for v in pmap.values()):
            raise RuntimeError(f"bad cell units {key}")
        cell_pm[key] = {}
        for p in PARTICIPANTS:
            recs = pmap[p]
            rec = {m: float(np.mean([x[m] for x in recs])) for m in CELL_SCALAR_METRICS}
            rec["restricted_per_class_recall"] = [float(np.mean([x["restricted_per_class_recall"][j] for x in recs])) for j in range(18)]
            cell_pm[key][p] = rec
    for key, pmap in trans_units.items():
        if set(pmap.keys()) != set(PARTICIPANTS) or any(len(v) != 4 for v in pmap.values()):
            raise RuntimeError(f"bad transition units {key}")
        trans_pm[key] = {p: {m: float(np.mean([x[m] for x in pmap[p]])) for m in TRANSITION_METRICS} for p in PARTICIPANTS}
    check("stage3_cell_transition_keys", len(cell_pm) == 80 and len(trans_pm) == 64,
          {"cells": len(cell_pm), "transitions": len(trans_pm)})
    agg_ok = True; max_agg_err = 0.0
    for key, pm in cell_pm.items():
        cond, trep, srep, arm = key
        got = res["cell_aggregate"].get(cond, {}).get(trep, {}).get(srep, {}).get(arm)
        if got is None:
            agg_ok = False; continue
        for m in CELL_SCALAR_METRICS:
            vals = [pm[p][m] for p in PARTICIPANTS]
            for fld, v in (("mean", float(np.mean(vals))), ("std", float(np.std(vals, ddof=1))),
                           ("sem", float(np.std(vals, ddof=1) / math.sqrt(17))),
                           ("median", float(np.median(vals))), ("min", float(np.min(vals))),
                           ("max", float(np.max(vals)))):
                ok, err = close_num(v, got["metrics"][m][fld], "stage3_cell_agg")
                max_agg_err = max(max_agg_err, err); agg_ok = agg_ok and ok
        for cls in range(1, 19):
            vals = [pm[p]["restricted_per_class_recall"][cls - 1] for p in PARTICIPANTS]
            gotc = got["restricted_per_class_recall"].get(str(cls))
            if gotc is None:
                agg_ok = False; continue
            ok, err = close_num(float(np.mean(vals)), gotc["mean"], "stage3_pc_agg")
            max_agg_err = max(max_agg_err, err); agg_ok = agg_ok and ok
            ok, err = close_num(float(np.std(vals, ddof=1)), gotc["std"], "stage3_pc_agg")
            max_agg_err = max(max_agg_err, err); agg_ok = agg_ok and ok
    check("stage3_cell_aggregates_reconstructed", agg_ok, max_agg_err)
    # Offset metadata aggregate basic reconstruction
    off_ok = True; max_off_err = 0.0
    for cond in CONDITIONS:
        for trep in TEACHERS:
            for srep in STUDENTS:
                for arm in CONTROL_ARMS:
                    got = res["offset_metadata_aggregate"].get(cond, {}).get(trep, {}).get(srep, {}).get(arm)
                    recs = []
                    for r in range(N_ROTATIONS):
                        rd = load_json(os.path.join(PRIV_1D, "rotations", f"rot{r}.json"))
                        recs.append(rd["offset_metadata"][f"{cond}|{trep}|{srep}|{arm}"])
                    if got is None or len(recs) != 17:
                        off_ok = False; continue
                    for fld, vals in (("offset_delta", [x["offset_delta"] for x in recs]),
                                      ("foreground_max_abs_diff_max", [x["foreground_max_abs_diff"] for x in recs]),
                                      ("foreground_pairwise_max_abs_diff_max", [x["foreground_pairwise_max_abs_diff"] for x in recs]),
                                      ("foreground_only_argmax_disagreements_max", [x["foreground_only_argmax_disagreements"] for x in recs])):
                        v = float(np.mean(vals)) if fld == "offset_delta" else float(max(vals))
                        if fld == "offset_delta":
                            ok, err = close_num(v, got[fld]["mean"], "stage3_off")
                        else:
                            ok, err = close_num(v, got[fld], "stage3_off")
                        max_off_err = max(max_off_err, err); off_ok = off_ok and ok
                    if not got.get("foreground_invariance_all_passed"):
                        off_ok = False
                    if arm in ("C", "D"):
                        ok, err = close_num(float(max(x["residual_abs"] for x in recs)), got.get("residual_abs_max"), "stage3_off")
                        max_off_err = max(max_off_err, err); off_ok = off_ok and ok
    check("stage3_offset_metadata_aggregate_reconstructed", off_ok, max_off_err)
    # Teacher delta aggregate basic
    td_ok = True; max_td_err = 0.0
    for cond in CONDITIONS:
        for trep in TEACHERS:
            got = res["teacher_delta_parity_aggregate"].get(f"{cond}|{trep}")
            recs = []
            for r in range(N_ROTATIONS):
                rd = load_json(os.path.join(PRIV_1D, "rotations", f"rot{r}.json"))
                recs.append(rd["teacher_delta_checks"][f"{cond}|{trep}"])
            if got is None:
                td_ok = False; continue
            for src, dst in (("delta_abs_diff", "delta_abs_diff_max"),
                             ("stored_adjusted_prob_abs_diff", "stored_adjusted_prob_abs_diff_max"),
                             ("stored_residual_abs_diff", "stored_residual_abs_diff_max"),
                             ("recomputed_teacher_delta_residual_abs", "recomputed_teacher_delta_residual_abs_max")):
                ok, err = close_num(float(max(x[src] for x in recs)), got[dst], "stage3_td")
                max_td_err = max(max_td_err, err); td_ok = td_ok and ok
            if not got.get("all_checks_passed"):
                td_ok = False
    check("stage3_teacher_delta_parity_aggregate_reconstructed", td_ok, max_td_err)
    # Contrasts
    contrasts = res.get("contrasts", {})
    expected_names = []
    for cond in CONDITIONS:
        for trep in TEACHERS:
            for srep in STUDENTS:
                for control in ("A", "B", "C", "D"):
                    expected_names.append(f"E_minus_{control}_{cond}_T{trep}_S{srep}")
    ci_ok = (len(contrasts) == 64 and set(contrasts.keys()) == set(expected_names))
    max_ci_err = 0.0
    for cidx, (cond, trep, srep, control) in enumerate(
            [(c, t, s, ctl) for c in CONDITIONS for t in TEACHERS for s in STUDENTS for ctl in ("A", "B", "C", "D")], start=1):
        name = f"E_minus_{control}_{cond}_T{trep}_S{srep}"
        obj = contrasts.get(name)
        if obj is None:
            ci_ok = False; continue
        if int(obj.get("comparison_index", -1)) != cidx or obj.get("control_arm") != control:
            ci_ok = False
        for midx, metric in enumerate(CONTRAST_METRICS, start=1):
            vecE = np.asarray([cell_pm[(cond, trep, srep, "E")][p][metric] for p in PARTICIPANTS])
            vecC = np.asarray([cell_pm[(cond, trep, srep, control)][p][metric] for p in PARTICIPANTS])
            vec = vecE - vecC
            kkey = [BOOTSTRAP_BASE, cidx, midx]
            if obj.get("bootstrap_keys", {}).get(metric) != kkey:
                ci_ok = False
            b = bootstrap(vec, kkey)
            got = obj["metrics"].get(metric)
            if got is None:
                ci_ok = False; continue
            for fld in ("diff_mean", "ci95_low", "ci95_high"):
                ok, err = close_num(b[fld], got[fld], "stage3_ci")
                max_ci_err = max(max_ci_err, err); ci_ok = ci_ok and ok
            for fld in ("positive", "negative", "zero", "draws"):
                if int(b[fld]) != int(got[fld]):
                    ci_ok = False
            for fld, val in (("a_mean", float(np.mean(vecE))), ("b_mean", float(np.mean(vecC)))):
                if fld in got:
                    ok, err = close_num(val, got[fld], "stage3_ci_mean")
                    max_ci_err = max(max_ci_err, err); ci_ok = ci_ok and ok
        pc = obj.get("restricted_per_class_recall_changes", {})
        for cls in range(1, 19):
            vE = np.asarray([cell_pm[(cond, trep, srep, "E")][p]["restricted_per_class_recall"][cls - 1] for p in PARTICIPANTS])
            vC = np.asarray([cell_pm[(cond, trep, srep, control)][p]["restricted_per_class_recall"][cls - 1] for p in PARTICIPANTS])
            vec = vE - vC
            b = bootstrap(vec, [BOOTSTRAP_BASE, 1000 + cidx, cls])
            got = pc.get(str(cls))
            if got is None:
                ci_ok = False; continue
            for fld in ("diff_mean", "ci95_low", "ci95_high"):
                ok, err = close_num(b[fld], got[fld], "stage3_pc_ci")
                max_ci_err = max(max_ci_err, err); ci_ok = ci_ok and ok
            for fld in ("positive", "negative", "zero"):
                if int(b[fld]) != int(got[fld]):
                    ci_ok = False
    check("stage3_64_contrasts_bootstrap_and_per_class_recall_reconstructed",
          ci_ok, {"n_contrasts": len(contrasts), "max_err": max_ci_err})
    # Transitions aggregate
    t_ok = True; max_t_err = 0.0
    tidx = 0
    for cond in CONDITIONS:
        for trep in TEACHERS:
            for srep in STUDENTS:
                for control in ("A", "B", "C", "D"):
                    tidx += 1
                    name = f"E_vs_{control}_{cond}_T{trep}_S{srep}"
                    obj = res["foreground_transition_aggregate"].get(name)
                    if obj is None or int(obj.get("comparison_index", -1)) != tidx:
                        t_ok = False; continue
                    for midx, metric in enumerate(TRANSITION_METRICS, start=1):
                        vals = np.asarray([trans_pm[(cond, trep, srep, control)][p][metric] for p in PARTICIPANTS])
                        b = bootstrap(vals, [BOOTSTRAP_BASE, 2000 + tidx, midx])
                        got = obj["metrics"].get(metric)
                        if got is None:
                            t_ok = False; continue
                        for fld, val in (("mean", float(np.mean(vals))), ("std", float(np.std(vals, ddof=1))),
                                         ("median", float(np.median(vals))), ("min", float(np.min(vals))),
                                         ("max", float(np.max(vals))),
                                         ("ci95_low", b["ci95_low"]), ("ci95_high", b["ci95_high"])):
                            ok, err = close_num(val, got[fld], "stage3_trans")
                            max_t_err = max(max_t_err, err); t_ok = t_ok and ok
                        if obj.get("bootstrap_keys", {}).get(metric) != [BOOTSTRAP_BASE, 2000 + tidx, midx]:
                            t_ok = False
    check("stage3_transition_ranking_aggregates_reconstructed", t_ok, max_t_err)
    # Primary diagnostic and all-pair naming
    pd = res["definitions"].get("primary_diagnostic", {})
    check("stage3_primary_diagnostic_present",
          pd.get("condition") == "10m_uniform" and pd.get("teacher") == "native" and pd.get("student") == "pca16" and
          all(n in contrasts for n in pd.get("contrasts", [])) and
          sum(1 for n in contrasts if "_all_pair_" in n) == 16)
    # CSV consistency
    with open(CSV_PATH, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    csv_ok = True
    seen_cell = set(); seen_cellpc = set(); seen_con = set(); seen_conpc = set(); seen_tr = set()
    for row in rows:
        rt = row["record_type"]
        if rt == "cell_metric":
            key = (row["condition_key"], row["teacher_representation"], row["student_representation"], row["arm"])
            ent = res["cell_aggregate"].get(row["condition_key"], {}).get(row["teacher_representation"], {}).get(
                row["student_representation"], {}).get(row["arm"])
            st = ent["metrics"].get(row["metric"]) if ent else None
            if st is None or abs(float(row["mean"]) - float(st["mean"])) > 1e-10 + 1e-8 * abs(float(st["mean"])):
                csv_ok = False
            seen_cell.add(key + (row["metric"],))
        elif rt == "cell_per_class_recall":
            key = (row["condition_key"], row["teacher_representation"], row["student_representation"], row["arm"])
            ent = res["cell_aggregate"].get(row["condition_key"], {}).get(row["teacher_representation"], {}).get(
                row["student_representation"], {}).get(row["arm"])
            st = ent["restricted_per_class_recall"].get(row["class_id"]) if ent else None
            if st is None or abs(float(row["mean"]) - float(st["mean"])) > 1e-10 + 1e-8 * abs(float(st["mean"])):
                csv_ok = False
            seen_cellpc.add(key + (row["class_id"],))
        elif rt == "contrast":
            name = row["notes"]
            obj = contrasts.get(name)
            st = obj["metrics"].get(row["metric"]) if obj else None
            if st is None:
                csv_ok = False; continue
            seen_con.add((name, row["metric"]))
            for fld in ("diff_mean", "ci95_low", "ci95_high"):
                if abs(float(row[fld]) - float(st[fld])) > 1e-10 + 1e-8 * abs(float(st[fld])):
                    csv_ok = False
            for fld in ("positive", "negative", "zero"):
                if int(row[fld]) != int(st[fld]):
                    csv_ok = False
        elif rt == "contrast_per_class_recall":
            name = row["notes"]
            obj = contrasts.get(name)
            st = obj["restricted_per_class_recall_changes"].get(row["class_id"]) if obj else None
            if st is None:
                csv_ok = False; continue
            seen_conpc.add((name, row["class_id"]))
            for fld in ("diff_mean", "ci95_low", "ci95_high"):
                if abs(float(row[fld]) - float(st[fld])) > 1e-10 + 1e-8 * abs(float(st[fld])):
                    csv_ok = False
        elif rt == "foreground_transition":
            name = row["notes"]
            obj = res["foreground_transition_aggregate"].get(name)
            st = obj["metrics"].get(row["metric"]) if obj else None
            if st is None:
                csv_ok = False; continue
            seen_tr.add((name, row["metric"]))
            if abs(float(row["mean"]) - float(st["mean"])) > 1e-10 + 1e-8 * abs(float(st["mean"])):
                csv_ok = False
            for fld in ("ci95_low", "ci95_high"):
                if abs(float(row[fld]) - float(st[fld])) > 1e-10 + 1e-8 * abs(float(st[fld])):
                    csv_ok = False
        elif rt == "offset_metadata":
            ent = res["offset_metadata_aggregate"].get(row["condition_key"], {}).get(row["teacher_representation"], {}).get(
                row["student_representation"], {}).get(row["arm"])
            if ent is None:
                csv_ok = False
    for cond in CONDITIONS:
        for trep in TEACHERS:
            for srep in STUDENTS:
                for arm in ARMS:
                    for m in CELL_SCALAR_METRICS:
                        if (cond, trep, srep, arm, m) not in seen_cell:
                            csv_ok = False
                    for cls in range(1, 19):
                        if (cond, trep, srep, arm, str(cls)) not in seen_cellpc:
                            csv_ok = False
    for name in expected_names:
        for m in CONTRAST_METRICS:
            if (name, m) not in seen_con:
                csv_ok = False
        for cls in range(1, 19):
            if (name, str(cls)) not in seen_conpc:
                csv_ok = False
    for cond in CONDITIONS:
        for trep in TEACHERS:
            for srep in STUDENTS:
                for control in ("A", "B", "C", "D"):
                    name = f"E_vs_{control}_{cond}_T{trep}_S{srep}"
                    for m in TRANSITION_METRICS:
                        if (name, m) not in seen_tr:
                            csv_ok = False
    check("stage3_csv_consistency", csv_ok, {"rows": len(rows), "bytes": os.path.getsize(CSV_PATH)})
    # Privacy scan
    res_txt = open(RESULTS, "r", encoding="utf-8").read()
    csv_txt = open(CSV_PATH, "r", encoding="utf-8").read()
    bad = []
    def scan(obj, path=""):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k.startswith("sbj_") or k in ("participant_means", "participant_means_private"):
                    bad.append(path + "/" + k)
                scan(v, path + "/" + str(k))
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                scan(v, path + f"[{i}]")
    scan(res)
    priv_ok = (not bad and "sbj_" not in csv_txt and "/panfs/" not in res_txt and "/panfs/" not in csv_txt and
               all(tok not in res_txt and tok not in csv_txt for tok in ("W__", "predictions/rot", "logits_by_participant")))
    check("stage3_privacy_scan", priv_ok, bad[:3])
    return {"checks": CHECKS, "max_errors": MAX_ERR,
            "runtime": {"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0,
                        "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024}}


def stage4(proto):
    t0 = time.perf_counter(); c0 = time.process_time()
    compile_checks(proto)
    check("results_csv_exist", os.path.isfile(RESULTS) and os.path.isfile(CSV_PATH))
    res = load_json(RESULTS)
    check("results_schema_and_protocol",
          res.get("schema") == "pbr1d-public-results-v1" and
          res.get("protocol_sha256") == sha256_file(PROTO) and
          res.get("pbr1cr_protocol_sha256") == PBR1CR_SHA)
    hist_ok = True
    for rel, sha in proto["prerequisites"]["historical_pbr1cr_public_outputs_sha256_preserved"].items():
        pth = os.path.join(REPO, rel)
        if not os.path.isfile(pth) or sha256_file(pth) != sha:
            hist_ok = False
    check("stage4_historical_pbr1cr_public_outputs_byte_preserved", hist_ok,
          len(proto["prerequisites"]["historical_pbr1cr_public_outputs_sha256_preserved"]))
    hp = True
    for key in ("historical_pbr1cr_private_dependencies_sha256_preserved",
                "historical_pbr1c_private_dependencies_sha256_preserved",
                "historical_pbr1br_private_dependencies_sha256_preserved"):
        root = PRIV_1CR if key == "historical_pbr1cr_private_dependencies_sha256_preserved" else (
            PRIV_1C if key == "historical_pbr1c_private_dependencies_sha256_preserved" else PRIV_1BR)
        for rel, sha in proto["prerequisites"][key].items():
            pth = os.path.join(root, rel)
            if not os.path.isfile(pth) or sha256_file(pth) != sha:
                hp = False
    check("stage4_historical_private_dependencies_byte_preserved", hp)
    res_txt = open(RESULTS, "r", encoding="utf-8").read()
    csv_txt = open(CSV_PATH, "r", encoding="utf-8").read()
    check("stage4_privacy_scan",
          "sbj_" not in csv_txt and "/panfs/" not in res_txt and "/panfs/" not in csv_txt and
          all(tok not in res_txt and tok not in csv_txt for tok in ("W__", "predictions/rot", "logits_by_participant")))
    if os.path.isfile(REPORT):
        rep = open(REPORT, "r", encoding="utf-8").read()
        check("stage4_report_exists_and_protocol_linked",
              "PB_R1D_COMPLETE_VERIFIED" in rep and sha256_file(PROTO) in rep and
              "restricted_macro_f1" in rep and "bidirectional_bg_prob_match" in rep)
    else:
        check("stage4_report_pending_finalizer", True)
    if os.path.isfile(ACCOUNTING):
        acc = load_json(ACCOUNTING)
        actual_priv = sum(os.path.getsize(os.path.join(dp, f))
                          for dp, dn, fs in os.walk(PRIV_1D) for f in fs)
        ok_cap = (float(acc["cpu_core_hours_total"]) <= 10.0 and
                  int(acc["new_private_bytes"]) <= 2147483648 and
                  int(acc["public_additions_bytes"]) <= 12000000 and
                  float(acc["gpu_hours"]) == 0.0 and
                  int(acc["downloads_of_datasets_packages_checkpoints"]) == 0 and
                  int(acc["installations"]) == 0 and
                  bool(acc["within_cpu_cap"]) and bool(acc["within_private_cap"]) and
                  bool(acc["within_public_cap"]) and actual_priv <= 2147483648)
        check("stage4_resource_caps_accounting", ok_cap,
              {"cpu": acc["cpu_core_hours_total"], "private": actual_priv,
               "public": acc["public_additions_bytes"]})
    else:
        check("stage4_resource_accounting_pending_finalizer", True)
    summ = res["summaries"]
    check("stage4_summary_parity_controls_counts",
          summ["historical_parity"]["original_predictions_all_exact"] is True and
          summ["historical_parity"]["corrected_predictions_all_exact"] is True and
          summ["historical_parity"]["original_metrics_all_close"] is True and
          summ["historical_parity"]["corrected_metrics_all_close"] is True and
          summ["control_checks"]["all_passed"] is True and
          summ["control_checks"]["max_foreground_abs_diff"] == 0.0 and
          summ["control_checks"]["max_foreground_pairwise_abs_diff"] == 0.0 and
          summ["control_checks"]["max_foreground_only_argmax_disagreements"] == 0 and
          summ["control_checks"]["max_offset_fit_residual_abs"] <= PROB_RESIDUAL_MAX and
          summ["self_tests"]["offset_self_tests_all_passed"] is True and
          summ["self_tests"]["matching_self_tests_all_passed"] is True and
          len(res["contrasts"]) == 64 and len(res["foreground_transition_aggregate"]) == 64)
    return {"checks": CHECKS, "max_errors": MAX_ERR,
            "runtime": {"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0,
                        "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024}}


def write_receipt(stage, details):
    path = os.path.join(STAGE, f"CMJ_PBR1D_TASK{stage}_VERIFICATION_RECEIPT.json")
    summary = {
        "schema": f"cmj-pbr1d-task{stage}-verification-receipt-v1", "stage": int(stage),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": sha256_file(PROTO),
        "verifier": "acmmm/paper_b/pbr1d/pbr1d_verify.py",
        "verifier_sha256": sha256_file(__file__),
        "tolerances": {"atol": TOL_ATOL, "rtol": TOL_RTOL, "discrete_exact": True,
                       "probability_offset_residual_max": PROB_RESIDUAL_MAX},
        "status": "VERIFIED" if all(c["passed"] for c in details["checks"]) else "FAILED",
        "checks_total": len(details["checks"]),
        "failures": int(sum(1 for c in details["checks"] if not c["passed"])),
        "checks": details["checks"], "max_errors": details["max_errors"],
        "runtime": details["runtime"],
    }
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    os.replace(tmp, path)
    print(f"RECEIPT stage={stage} status={summary['status']} checks={summary['checks_total']} "
          f"failures={summary['failures']} path={path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True, choices=[1, 2, 3, 4])
    args = ap.parse_args()
    proto = load_json(PROTO)
    if args.stage == 1:
        details = stage1(proto)
    elif args.stage == 2:
        details = stage2(proto)
    elif args.stage == 3:
        details = stage3(proto)
    else:
        details = stage4(proto)
    write_receipt(args.stage, details)


if __name__ == "__main__":
    main()
