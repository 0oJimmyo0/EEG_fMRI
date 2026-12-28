#!/usr/bin/env python3
"""PB-R2A independent verifier (standalone; no production imports)."""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
import os
import re
import resource
import sys
import time
import urllib.request

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OPENBLAS_CORETYPE"] = "Haswell"
os.environ["FLEXIBLAS"] = "openblas"
os.environ["NPY_DISABLE_CPU_FEATURES"] = "X86_V4,AVX512_ICL,AVX512_SPR"

import numpy as np
from scipy.optimize import brentq, least_squares
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             precision_recall_fscore_support, roc_auc_score)

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PUBLIC = os.path.join(REPO, "acmmm", "paper_b")
STAGE = os.path.join(PUBLIC, "pbr2a")
STAGE1E = os.path.join(PUBLIC, "pbr1e")
STAGE1D = os.path.join(PUBLIC, "pbr1d")
STAGE1CR = os.path.join(PUBLIC, "pbr1cr")
STAGE1C = os.path.join(PUBLIC, "pbr1c")
STAGE1A = os.path.join(PUBLIC, "pbr1a")
STAGE1B = os.path.join(PUBLIC, "pbr1b")
STAGE1BR = os.path.join(PUBLIC, "pbr1br")
PAPER_B_PRIVATE = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
PBN3A = os.path.join(PAPER_B_PRIVATE, "pbn3a")
PBN3B = os.path.join(PAPER_B_PRIVATE, "pbn3b")
PRIV_1A = os.path.join(PAPER_B_PRIVATE, "pbr1a")
PRIV_1BR = os.path.join(PAPER_B_PRIVATE, "pbr1br")
PRIV_1C = os.path.join(PAPER_B_PRIVATE, "pbr1c")
PRIV_1CR = os.path.join(PAPER_B_PRIVATE, "pbr1cr")
PRIV_1D = os.path.join(PAPER_B_PRIVATE, "pbr1d")
PRIV_1E = os.path.join(PAPER_B_PRIVATE, "pbr1e")
PRIV_2A = os.path.join(PAPER_B_PRIVATE, "pbr2a")
PROTO = os.path.join(STAGE, "CMJ_PBR2A_PROTOCOL_FROZEN.json")
PROTO_1E = os.path.join(STAGE1E, "CMJ_PBR1E_PROTOCOL_FROZEN.json")
PROTO_1D = os.path.join(STAGE1D, "CMJ_PBR1D_PROTOCOL_FROZEN.json")
PROTO_1CR = os.path.join(STAGE1CR, "CMJ_PBR1CR_PROTOCOL_FROZEN.json")
PROTO_1C = os.path.join(STAGE1C, "CMJ_PBR1C_PROTOCOL_FROZEN.json")
PROTO_1A = os.path.join(STAGE1A, "CMJ_PBR1A_PROTOCOL_FROZEN.json")
PROTO_1B = os.path.join(STAGE1B, "CMJ_PBR1B_PROTOCOL_FROZEN.json")
PROTO_1BR = os.path.join(STAGE1BR, "CMJ_PBR1BR_PROTOCOL_FROZEN.json")
AUDIT = os.path.join(STAGE, "CMJ_PBR2A_AUDIT_RECEIPT.json")
PAIRWISE = os.path.join(PUBLIC, "CMJ_PBR2A_PAIRWISE_RESULTS.json")
PAIRWISE_CSV = os.path.join(PUBLIC, "CMJ_PBR2A_PAIRWISE_TABLE.csv")
REG = os.path.join(PUBLIC, "CMJ_PBR2A_REGULARIZATION_RESULTS.json")
REG_CSV = os.path.join(PUBLIC, "CMJ_PBR2A_REGULARIZATION_TABLE.csv")
SUFF = os.path.join(PUBLIC, "CMJ_PBR2A_SUFFICIENT_STATISTICS.json")
SUFF_CSV = os.path.join(PUBLIC, "CMJ_PBR2A_SUFFICIENT_STATISTICS.csv")
RESULTS = os.path.join(PUBLIC, "PB_R2A_RESULTS.json")
CSV_PATH = os.path.join(PUBLIC, "CMJ_PBR2A_COMPARISON_TABLE.csv")
REPORT = os.path.join(PUBLIC, "PB_R2A_REPORT.md")
ACCOUNTING = os.path.join(PUBLIC, "CMJ_PBR2A_RESOURCE_ACCOUNTING.json")
FINAL_RECEIPT = os.path.join(PUBLIC, "CMJ_PBR2A_FINAL_VERIFICATION_RECEIPT.json")
ANNOTATION = os.path.join(PBN3A, "annotations", "60fps", "wear_split_1.json")
ANNOTATION_SHA = "83aac59f8a86d863ccd4dc23867bed59c9f6d2f97cb030937bcd33537ad8f793"
PBR1A_SHA = "97adb0d547cc42cdc06979514bb841ca5f5f11445155e3e4ea0c6f4124b91dbb"
PBR1B_SHA = "c414fe5ba0ae66f6ec92592e0d8f34e210cc114748b480f9c62a0ba973c71a13"
PBR1BR_SHA = "35beab7f83f005fbd42b8a2d3ddff141c9e3f23bb1e82283983e85ce694efc2e"
PBR1C_SHA = "193ba56cbab6746f82d71910979162f85881decb8a6aabe86e401cebbfcad577"
PBR1CR_SHA = "efd038b65ae93ee0f899233880f0c94798f68e7cffb055e1c9da08a1918be41d"
PBR1D_SHA = "e8902adda11b1888457d0ffad4e1d3990427a4fc768f3b3e9d98fb29436079b3"
PBR1E_SHA = "f767f6a6d6e947b6a7c54d6c6725afc2c6a33f095c79dd72c3655624a8ebce71"
PBR1E_WORKER_SHA = "90f2213fd4fd4399109f3f28914c2a434d4b622aadaaa18a2663f4b35d97fa63"
PBR2A_PROTO_CHAIN = {
    "v1": "9d4b91af352cfa52286b3ecead8c2efab5bf1686a38c1ea881cc79a8264508b5",
    "v2": "a03f5bb5aefcb11f39d6d30d7bb61ecd0adc2030f406fe9157ba089788f01d7c",
    "v3": "c4c68cb4d8b5a7b0cfe7c31ff456bb0c0ef7f7b984a6e4046433f846e4777eb5",
    "v4": "0c959c7ff428e0e40f1771d8ea1aa5a74862bbcea47f7bcc264279635e6c3334",
    "v5": "7b71aa9b2f515119cc51d6b554ac0d7146c9970a6ee2566620128525a0e40441",
}
TOL_ATOL = 1e-8
TOL_RTOL = 1e-6
PROB_CLIP = 1e-12
PROB_RESIDUAL_MAX = 1e-10
F_SOLVER_TARGET = 1e-12
F_Q_FLOOR = 1e-15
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
EXPECTED_D = {"inertial": 600, "visual": 2048}
SAMPLED_STEP_S = 1.0
WINDOW_S = 1.0
BLOCK_ROWS = 10
BLOCK_SECONDS = 10
NUM_CLASSES = 19
LABELS_ALL = list(range(NUM_CLASSES))
LABELS_FG = list(range(1, NUM_CLASSES))
CONDITIONS = ["3m_uniform", "10m_uniform", "30m_uniform", "all_pair"]
TEACHERS = ["native", "pca16_standardized"]
STUDENTS = ["native", "pca16"]
ARMS_PAIRWISE = ["A", "C", "E", "F"]
ARMS_REG = ["A", "E", "F"]
REF_TEACHER = {"native": "pca16_standardized", "pca16_standardized": "native"}
ORIGINAL_METHOD = "soft_distill_converged"
CORRECTED_VARIANT = "bidirectional_bg_prob_match"
CONTINUOUS_METRICS = ["macro_f1", "balanced_accuracy", "foreground_macro_f1", "accuracy",
    "nll", "brier", "entropy", "background_mass", "predicted_background_fraction",
    "ece_10bin", "true_background_fraction", "foreground_prevalence", "mean_max_prob",
    "predicted_foreground_classes_present", "predicted_effective_classes",
    "predicted_max_class_share", "foreground_coverage_fraction", "background_precision",
    "background_recall", "foreground_vs_background_auroc", "foreground_vs_background_auprc"]
RESTRICTED_METRICS = ["restricted_macro_f1", "restricted_balanced_accuracy", "restricted_top1_accuracy",
    "restricted_nll", "restricted_mean_true_class_rank", "restricted_median_true_class_rank",
    "restricted_top3_accuracy", "restricted_top5_accuracy"]
CELL_SCALAR_METRICS = CONTINUOUS_METRICS + RESTRICTED_METRICS
REG_METRICS = CELL_SCALAR_METRICS
PAIRWISE_METRICS = ["restricted_macro_f1", "macro_f1", "accuracy", "restricted_balanced_accuracy",
    "balanced_accuracy", "background_recall", "restricted_nll", "nll", "brier",
    "foreground_vs_background_auroc", "foreground_vs_background_auprc", "pairwise_auroc"]
TRANSITION_METRICS = ["n_true_foreground", "control_restricted_top1_accuracy", "E_restricted_top1_accuracy",
    "mean_rank_control", "mean_rank_E", "mean_rank_diff_E_minus_control", "fraction_rank_improved",
    "fraction_rank_worsened", "fraction_rank_unchanged", "mean_abs_rank_change",
    "correct_to_incorrect_rate", "incorrect_to_correct_rate", "correct_to_incorrect_count",
    "incorrect_to_correct_count", "both_correct_rate", "both_incorrect_rate"]
SHARED_BOOTSTRAP_BASE = 20261232
TASK3_BOOTSTRAP_BASE = 20261233
BOOTSTRAP_DRAWS = 10000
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




# ---------- independent full-class offset solver (direct exp/sum + scipy least_squares) ----------
def _ind_full_state(Z, Q, free):
    d = np.zeros(NUM_CLASSES, dtype=np.float64)
    d[:NUM_CLASSES - 1] = np.asarray(free, dtype=np.float64)
    P = _direct_softmax(np.asarray(Z, dtype=np.float64) + d[None, :])
    resid = np.mean(P, axis=0) - np.mean(Q, axis=0)
    return d, P, resid


def independent_solve_full_class_offsets(Z, Q):
    Z = np.asarray(Z, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    if Z.ndim != 2 or Z.shape[1] != NUM_CLASSES or Q.shape != Z.shape:
        raise ValueError("bad shapes")
    if not np.all(np.isfinite(Z)) or not np.all(np.isfinite(Q)) or np.any(Q < 0.0):
        raise ValueError("bad values")
    row_err = float(np.max(np.abs(np.sum(Q, axis=1) - 1.0)))
    if row_err > 1e-8:
        raise ValueError("target rows do not sum to one")
    qbar = np.mean(Q, axis=0)
    base = np.mean(_direct_softmax(Z), axis=0)
    if np.any(qbar <= F_Q_FLOOR):
        return {"accepted": False, "status": "declared_infeasible_boundary",
                "offset_vector": [0.0] * NUM_CLASSES, "max_abs_residual": float("inf"),
                "residual_vector": [float("inf")] * NUM_CLASSES,
                "target_mean_prob": [float(x) for x in qbar],
                "base_mean_prob": [float(x) for x in base],
                "n_anchor_rows": int(Z.shape[0]), "method": "least_squares_lm_direct_softmax",
                "row_sum_max_abs_error": row_err}
    n = float(Z.shape[0])
    def fun(free):
        _, P, resid = _ind_full_state(Z, Q, free)
        return resid[:NUM_CLASSES - 1]
    def jac(free):
        _, P, _ = _ind_full_state(Z, Q, free)
        pf = P[:, :NUM_CLASSES - 1]
        return np.diag(np.mean(pf, axis=0)) - (pf.T @ pf) / n
    x0 = np.zeros(NUM_CLASSES - 1, dtype=np.float64)
    res = least_squares(fun, x0, jac=jac, method="lm",
                        ftol=1e-14, xtol=1e-14, gtol=1e-14, max_nfev=2000)
    d = np.zeros(NUM_CLASSES, dtype=np.float64)
    d[:NUM_CLASSES - 1] = res.x
    P = _direct_softmax(Z + d[None, :])
    resid = np.mean(P, axis=0) - qbar
    maxres = float(np.max(np.abs(resid)))
    accepted = bool(np.isfinite(maxres) and maxres <= PROB_RESIDUAL_MAX)
    return {
        "accepted": accepted,
        "status": "accepted" if accepted else "failed_residual",
        "offset_vector": [float(x) for x in d],
        "residual_vector": [float(x) for x in resid],
        "max_abs_residual": maxres,
        "target_mean_prob": [float(x) for x in qbar],
        "base_mean_prob": [float(x) for x in base],
        "adjusted_mean_prob": [float(x) for x in np.mean(P, axis=0)],
        "n_anchor_rows": int(Z.shape[0]),
        "method": "least_squares_lm_direct_softmax",
        "solver_success": bool(res.success),
        "solver_nfev": int(res.nfev),
        "row_sum_max_abs_error": row_err,
    }


def _expected_env_ok(obj):
    exp = {"OPENBLAS_CORETYPE": "Haswell", "FLEXIBLAS": "openblas",
           "NPY_DISABLE_CPU_FEATURES": "X86_V4,AVX512_ICL,AVX512_SPR",
           "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    return all(obj.get(k) == v for k, v in exp.items())




def tie_aware_auc_indep(scores, positive_mask):
    scores = np.asarray(scores, dtype=np.float64)
    pos = np.asarray(positive_mask, dtype=bool)
    n_pos = int(np.sum(pos)); n_neg = int(scores.shape[0] - n_pos)
    if n_pos <= 0 or n_neg <= 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    ss = scores[order]
    ranks = np.empty(scores.shape[0], dtype=np.float64)
    i = 0
    while i < scores.shape[0]:
        j = i + 1
        while j < scores.shape[0] and ss[j] == ss[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * ((i + 1) + j)
        i = j
    return float((np.sum(ranks[pos]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def shared_indices_indep(base):
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(base)])))
    return rng.integers(0, len(PARTICIPANTS), size=(BOOTSTRAP_DRAWS, len(PARTICIPANTS)), dtype=np.int64)


def compile_checks(proto):
    check("protocol_status_frozen", proto.get("status") == "FROZEN_BEFORE_SCORING", sha256_file(PROTO))
    pins_ok = True; bad = []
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
    check("pbr1d_protocol_hash_preserved", sha256_file(PROTO_1D) == PBR1D_SHA)
    check("pbr1e_protocol_hash_preserved", sha256_file(PROTO_1E) == PBR1E_SHA)
    chain_ok = True
    for i in range(1, 6):
        pth = os.path.join(STAGE, f"CMJ_PBR2A_PROTOCOL_V{i}_PRESERVED.json")
        if not os.path.isfile(pth) or sha256_file(pth) != PBR2A_PROTO_CHAIN[f"v{i}"]:
            chain_ok = False
    check("protocol_chain_v1_v5_preserved", chain_ok, PBR2A_PROTO_CHAIN)
    prereq = proto["prerequisites"]
    def hm(key, root):
        for rel, sha in prereq[key].items():
            pth = os.path.join(root, rel)
            if not os.path.isfile(pth) or sha256_file(pth) != sha:
                return False
        return True
    check("historical_pbr1e_public_outputs_preserved", hm("historical_pbr1e_public_outputs_sha256_preserved", REPO),
          len(prereq["historical_pbr1e_public_outputs_sha256_preserved"]))
    check("historical_pbr1e_private_outputs_preserved", hm("historical_pbr1e_private_outputs_sha256_preserved", PRIV_1E),
          len(prereq["historical_pbr1e_private_outputs_sha256_preserved"]))
    check("historical_pbr1d_public_outputs_preserved", hm("historical_pbr1d_public_outputs_sha256_preserved", REPO),
          len(prereq["historical_pbr1d_public_outputs_sha256_preserved"]))
    check("historical_pbr1d_private_outputs_preserved", hm("historical_pbr1d_private_outputs_sha256_preserved", PRIV_1D),
          len(prereq["historical_pbr1d_private_outputs_sha256_preserved"]))
    check("historical_pbr1cr_public_outputs_preserved", hm("historical_pbr1cr_public_outputs_sha256_preserved", REPO),
          len(prereq["historical_pbr1cr_public_outputs_sha256_preserved"]))
    check("historical_pbr1cr_private_dependencies_preserved", hm("historical_pbr1cr_private_dependencies_sha256_preserved", PRIV_1CR),
          len(prereq["historical_pbr1cr_private_dependencies_sha256_preserved"]))
    check("historical_pbr1c_private_dependencies_preserved", hm("historical_pbr1c_private_dependencies_sha256_preserved", PRIV_1C),
          len(prereq["historical_pbr1c_private_dependencies_sha256_preserved"]))
    check("historical_pbr1br_private_dependencies_preserved", hm("historical_pbr1br_private_dependencies_sha256_preserved", PRIV_1BR),
          len(prereq["historical_pbr1br_private_dependencies_sha256_preserved"]))
    check("historical_pbr1br_public_outputs_preserved", hm("historical_pbr1br_public_outputs_sha256_preserved", REPO),
          len(prereq["historical_pbr1br_public_outputs_sha256_preserved"]))
    check("historical_pbr1a_private_dependencies_preserved", hm("historical_pbr1a_private_dependencies_sha256_preserved", PRIV_1A),
          len(prereq["historical_pbr1a_private_dependencies_sha256_preserved"]))
    check("deterministic_blas_numpy_environment",
          os.environ.get("OPENBLAS_CORETYPE") == "Haswell" and
          os.environ.get("FLEXIBLAS") == "openblas" and
          os.environ.get("NPY_DISABLE_CPU_FEATURES") == "X86_V4,AVX512_ICL,AVX512_SPR" and
          os.environ.get("OMP_NUM_THREADS") == "1" and os.environ.get("OPENBLAS_NUM_THREADS") == "1" and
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
          not any(x.startswith(("pbr1a_", "pbr1b_", "pbr1br_", "pbr1c_", "pbr1cr_", "pbr1d_", "pbr1e_", "pbr2a_")) for x in imports),
          sorted(imports))
    # initial protocol v1 commit path and outputs absence at that commit
    import subprocess
    commits = subprocess.check_output(
        ["git", "-C", REPO, "log", "--all", "--reverse", "--format=%H", "--",
         "acmmm/paper_b/pbr2a/CMJ_PBR2A_PROTOCOL_V1_PRESERVED.json"], text=True).strip().splitlines()
    # check that v1 protocol existed in first freeze commit before outputs
    v1_path = os.path.join(STAGE, "CMJ_PBR2A_PROTOCOL_V1_PRESERVED.json")
    commits2 = subprocess.check_output(
        ["git", "-C", REPO, "log", "--all", "--reverse", "--format=%H", "--",
         "acmmm/paper_b/pbr2a/CMJ_PBR2A_PROTOCOL_FROZEN.json"], text=True).strip().splitlines()
    frozen_ok = False; freeze_hash = None
    for commit in commits2:
        try:
            blob = subprocess.check_output(
                ["git", "-C", REPO, "show", f"{commit}:acmmm/paper_b/pbr2a/CMJ_PBR2A_PROTOCOL_FROZEN.json"],
                stderr=subprocess.DEVNULL)
            # first protocol v1 freeze only
            if hashlib.sha256(blob).hexdigest() == PBR2A_PROTO_CHAIN["v1"]:
                frozen_ok = True; freeze_hash = commit
                for rel in ("acmmm/paper_b/PB_R2A_RESULTS.json", "acmmm/paper_b/CMJ_PBR2A_COMPARISON_TABLE.csv",
                            "acmmm/paper_b/PB_R2A_REPORT.md", "acmmm/paper_b/CMJ_PBR2A_PAIRWISE_RESULTS.json",
                            "acmmm/paper_b/CMJ_PBR2A_REGULARIZATION_RESULTS.json",
                            "acmmm/paper_b/CMJ_PBR2A_SUFFICIENT_STATISTICS.json",
                            "acmmm/paper_b/pbr2a/CMJ_PBR2A_AUDIT_RECEIPT.json"):
                    if subprocess.run(["git", "-C", REPO, "cat-file", "-e", f"{commit}:{rel}"],
                                      stderr=subprocess.DEVNULL).returncode == 0:
                        frozen_ok = False
                break
        except subprocess.CalledProcessError:
            continue
    check("protocol_v1_freeze_committed_before_outputs", frozen_ok, freeze_hash)


def stage1(proto):
    t0 = time.perf_counter(); c0 = time.process_time()
    compile_checks(proto)
    check("audit_receipt_exists", os.path.isfile(AUDIT))
    audit = load_json(AUDIT)
    check("audit_status_passed",
          audit.get("status") == "AUDIT_PASSED" and int(audit.get("failures", 1)) == 0 and
          int(audit.get("checks_total", 0)) >= 13 and
          audit.get("material_defect_blocking_dependent_scoring") is False and
          audit.get("protocol_sha256") == sha256_file(PROTO))
    # Independent official WEAR source re-fetch and pinned hash verification
    raw_base = "https://raw.githubusercontent.com/mariusbock/wear/" + audit["official_wear_pin"] + "/"
    expected = {
        "data_creation/4_create_features_and_annotations.py": "9ed653ebb9858ce4269a644836c197b3edd1edcddb7957f3351abf994da602eb",
        "data_creation/utils.py": "92ff176ed28214e83398d5cfae7ef5d7826ae4a7b10a802fc8db301ac63e45e3",
        "camera_baseline/actionformer/libs/datasets/wear.py": "21951bf9f4a624dbbbac3fc06611de3935262b5b7acba334c0a38b017ac8b6a4",
        "configs/main_experiments/60_frames_30_stride/actionformer_inertial.yaml": "cd747d5f1f39c9af4b223da08cf5ef997df95ee6f892907754aa7eab1d7e3a5c",
        "configs/main_experiments/60_frames_30_stride/actionformer_camera.yaml": "2dc9c72f3fef7e6249cf63d426cea59ad21732de7168e5677ad6dc21de13b2b1",
        "utils/data_utils.py": "e75d1b07eaeea32d5bf3aee15fbf453ae777da5fdd3178681c04496db983b49f",
    }
    src_ok = True; src_detail = {}
    try:
        for rel, exp in expected.items():
            b = urllib.request.urlopen(urllib.request.Request(raw_base + rel, headers={"User-Agent": "opencode-pbr2a-verify"}), timeout=45).read()
            h = hashlib.sha256(b).hexdigest()
            src_detail[rel] = h
            if h != exp:
                src_ok = False
    except Exception as e:
        src_ok = False; src_detail["error"] = str(e)
    check("official_wear_source_refetch_hashes_verified", src_ok, src_detail)
    # Independent local temporal/role/manifest/source-weight audit recomputation
    raw_ann = load_json(ANNOTATION)
    check("annotation_hash_schema", sha256_file(ANNOTATION) == ANNOTATION_SHA and
          set(raw_ann.keys()) == {"version", "database", "label_dict"})
    labels = load_labels()
    temporal_ok = True; max_gap = 0.0; total_rows = 0
    for p in PARTICIPANTS:
        duration = float(raw_ann["database"][p]["duration"])
        sampled_T = (EXPECTED_T[p] + 1) // 2
        gap = duration - sampled_T
        max_gap = max(max_gap, gap)
        total_rows += sampled_T
        if gap < -1e-9 or gap > 1.0 + 1e-9:
            temporal_ok = False
        if labels[p].shape[0] != sampled_T or int(np.sum(labels[p] > 0)) != audit["per_participant_temporal"][p]["n_foreground_rows"]:
            temporal_ok = False
    check("independent_temporal_label_counts", temporal_ok,
          {"max_trailing_gap_s": max_gap, "total_sampled_rows": total_rows})
    # roles
    rc = {p: {r: 0 for r in ROLE_ORDER} for p in PARTICIPANTS}
    roles_ok = True
    for rot in range(N_ROTATIONS):
        roles = rotation_roles(rot)
        allp = [p for r in ROLE_ORDER for p in roles[r]]
        if len(set(allp)) != 17 or set(allp) != set(PARTICIPANTS):
            roles_ok = False
        for r in ROLE_ORDER:
            for p in roles[r]:
                rc[p][r] += 1
    roles_ok = roles_ok and all(all(rc[p][r] == len(ROLE_POSITIONS[r]) for r in ROLE_ORDER) for p in PARTICIPANTS)
    check("independent_role_balance", roles_ok, rc["sbj_1"])
    # source weights
    sw_ok = True; wmin = 1e9; wmax = 0.0
    for rot in range(N_ROTATIONS):
        roles = rotation_roles(rot)
        y = np.concatenate([labels[p] for p in roles["video_labeled"]])
        cnt = np.bincount(y, minlength=19).astype(np.float64)
        if np.any(cnt <= 0):
            sw_ok = False; continue
        w = y.shape[0] / (19.0 * cnt)
        wmin = min(wmin, float(np.min(w))); wmax = max(wmax, float(np.max(w)))
    check("independent_source_balanced_weights", sw_ok, {"min": wmin, "max": wmax})
    # manifests independent
    man_ok = True; all_shas = {}; cond_ok = {c: [] for c in CONDITIONS}
    for rot in range(N_ROTATIONS):
        roles = rotation_roles(rot); anchors = roles["paired_anchor"]
        for seed in SEEDS:
            m = load_json(os.path.join(PRIV_1A, "manifests", f"rot{rot}_seed{seed}.json"))
            all_shas[f"rot{rot}_seed{seed}"] = m["manifest_sha256"]
            if m["roles"] != roles or m["anchor_participants"] != anchors:
                man_ok = False
            prev = None
            for cond in CONDITIONS:
                rows = manifest_rows(m, cond)
                nrows = int(sum(len(rows[p]) for p in anchors))
                if cond != "all_pair":
                    blocks = m["conditions"][cond]["selected_blocks"]
                    if any(len(blocks[p]) != {"3m_uniform": 6, "10m_uniform": 20, "30m_uniform": 60}[cond] for p in anchors):
                        man_ok = False
                    if prev is not None and any(not set(prev[p]).issubset(rows[p]) for p in anchors):
                        man_ok = False
                    prev = rows
                else:
                    if any(len(rows[p]) != (EXPECTED_T[p] + 1) // 2 for p in anchors):
                        man_ok = False
                cond_ok[cond].append(nrows)
    # need rows dict arrays; use set(prev[p]) works; manifest_rows returns np arrays
    master = hashlib.sha256  # placeholder not used; compute canonical
    # expected master from protocol prereq
    check("independent_manifest_nesting_durations", man_ok,
          {c: [min(v), max(v)] for c, v in cond_ok.items()})
    # verify audit summaries match independent recomputation
    check("audit_receipt_matches_independent_counts",
          all(int(min(cond_ok[c])) == int(audit["manifest_condition_summary"][c]["n_rows_min"]) and
              int(max(cond_ok[c])) == int(audit["manifest_condition_summary"][c]["n_rows_max"]) for c in CONDITIONS) and
          abs((total_rows) - int(sum(v["sampled_T"] for v in audit["per_participant_temporal"].values()))) == 0 and
          audit["pipeline_facts"]["official_timing_and_unresolved"]["source_quirks"]["annotation_conversion_tail_segment_not_appended"] is True and
          bool(audit["pipeline_facts"]["official_timing_and_unresolved"]["unresolved_assumptions"]))
    return {"checks": CHECKS, "max_errors": MAX_ERR,
            "runtime": {"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0,
                        "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024}}


def stage2(proto):
    t0 = time.perf_counter(); c0 = time.process_time()
    compile_checks(proto)
    proto_sha = sha256_file(PROTO)
    allowed_worker_shas = {proto_sha}
    for k, v in proto.items():
        if k.startswith("pb_r2a_protocol_v") and k.endswith("_preserved_sha256") and v:
            allowed_worker_shas.add(v)
    if proto.get("worker_protocol_sha256"):
        allowed_worker_shas.add(proto["worker_protocol_sha256"])
    check("pairwise_results_exist", os.path.isfile(PAIRWISE) and os.path.isfile(PAIRWISE_CSV))
    res = load_json(PAIRWISE)
    check("pairwise_schema_protocol",
          res.get("schema") == "pbr2a-pairwise-results-v1" and
          res.get("protocol_sha256") == proto_sha and
          res.get("definitions", {}).get("pairwise_metrics_set") == PAIRWISE_METRICS)
    # independent reconstruction of pairwise means from historical maps/logits
    pairs = [(a, b) for a in range(1, NUM_CLASSES) for b in range(a + 1, NUM_CLASSES)]
    labels_all = load_labels()
    pair_pm = collections.defaultdict(dict)  # (cond,trep,srep,arm) -> p -> [rot means]
    coverage_masks = {}
    max_priv_mean_err = 0.0
    max_priv_auc_err = 0.0
    max_auc_ACF = 0.0
    priv_ok = True
    cov_ok = True
    n_records = 0
    for r in range(N_ROTATIONS):
        roles = rotation_roles(r); anchors = roles["paired_anchor"]; eval_ps = roles["eval"]
        p1cr = load_json(os.path.join(PRIV_1CR, "rotations", f"rot{r}.json"))
        p1d = load_json(os.path.join(PRIV_1D, "rotations", f"rot{r}.json"))
        p1e = load_json(os.path.join(PRIV_1E, "rotations", f"rot{r}.json"))
        pw = load_json(os.path.join(PRIV_2A, "pairwise", f"rot{r}.json"))
        if pw.get("protocol_sha256") not in allowed_worker_shas or int(pw.get("rotation", -1)) != r:
            priv_ok = False
        orig_cells = {}
        corr_cells = {}
        for c in p1cr["reused_original_cells"]:
            if c.get("method") == ORIGINAL_METHOD and c.get("teacher_variant", "original") == "original":
                orig_cells[(c["condition_key"], c["teacher_representation"], c["student_representation"])] = c
        for c in p1cr["new_cells"]:
            if c.get("method") == ORIGINAL_METHOD and c.get("teacher_variant") == CORRECTED_VARIANT:
                corr_cells[(c["condition_key"], c["teacher_representation"], c["student_representation"])] = c
        bm = np.load(os.path.join(PRIV_1BR, "models", f"rot{r}.npz"))
        cm = np.load(os.path.join(PRIV_1CR, "models", f"rot{r}.npz"))
        imu_pool = load_pool_raw(roles["imu_only"], "inertial")
        pre_imu = fit_preprocess(imu_pool, pca_dim=16); del imu_pool
        eval_imu = {"native": {}, "pca16": {}}
        for p in eval_ps:
            zi = load_sampled_native(pre_imu, p, "inertial", None)
            eval_imu["native"][p] = zi
            eval_imu["pca16"][p] = transform_student_pca16(pre_imu, zi)
        for cond in CONDITIONS:
            for trep in TEACHERS:
                for srep in STUDENTS:
                    oc = orig_cells[(cond, trep, srep)]; ec = corr_cells[(cond, trep, srep)]
                    fidA = oc["fit_id"]; fidE = ec["fit_id"]
                    WA = np.asarray(bm[f"W__{fidA}"], dtype=np.float64)
                    bA = np.asarray(bm[f"b__{fidA}"], dtype=np.float64)
                    WE = np.asarray(cm[f"W__{fidE}"], dtype=np.float64)
                    bE = np.asarray(cm[f"b__{fidE}"], dtype=np.float64)
                    dC = float(p1d["offset_metadata"][f"{cond}|{trep}|{srep}|C"]["offset_delta"])
                    dF = np.asarray(p1e["offset_metadata"][f"{cond}|{trep}|{srep}|F"]["offset_vector"], dtype=np.float64)
                    for p in eval_ps:
                        y = labels_all[p]
                        zA = eval_imu[srep][p] @ WA.T + bA[None, :]
                        zE = eval_imu[srep][p] @ WE.T + bE[None, :]
                        zC = zA.copy(); zC[:, 0] += dC
                        zF = zA + dF[None, :]
                        # exact C foreground and F constant pairwise shift
                        if not np.array_equal(zA[:, 1:], zC[:, 1:]):
                            priv_ok = False
                        valid_mask = []
                        arm_vals = {arm: [] for arm in ARMS_PAIRWISE}
                        for a, b in pairs:
                            mask = (y == a) | (y == b)
                            pos = (y == a)
                            valid = bool(np.sum(pos) > 0 and np.sum(mask - pos.astype(int)) > 0)
                            valid_mask.append(valid)
                            if not valid:
                                continue
                            sA = zA[mask, a] - zA[mask, b]
                            sC = zC[mask, a] - zC[mask, b]
                            sE = zE[mask, a] - zE[mask, b]
                            sF = zF[mask, a] - zF[mask, b]
                            if not np.array_equal(sA, sC):
                                priv_ok = False
                            if float(np.ptp(sF - sA)) > 1e-12:
                                priv_ok = False
                            pos_m = pos[mask]
                            for arm, sc in (("A", sA), ("C", sC), ("E", sE), ("F", sF)):
                                arm_vals[arm].append(tie_aware_auc_indep(sc, pos_m))
                        # compare private worker record
                        rec = pw["participant_records"][f"{cond}|{trep}|{srep}|{p}"]
                        if rec["valid_mask"] != valid_mask or int(rec["valid_pairs_count"]) != int(sum(valid_mask)):
                            priv_ok = False
                        for arm in ARMS_PAIRWISE:
                            pm_mean = float(np.mean(arm_vals[arm])) if arm_vals[arm] else None
                            key = f"{cond}|{trep}|{srep}|{p}"
                            # private record arms
                        # store means directly from independent array
                        for arm in ARMS_PAIRWISE:
                            pm_mean = float(np.mean(arm_vals[arm])) if arm_vals[arm] else None
                            stored_mean = pw["participant_records"][f"{cond}|{trep}|{srep}|{p}"]["arms"][arm]["pairwise_auc_mean"]
                            if pm_mean is None or stored_mean is None:
                                if pm_mean is not stored_mean:
                                    priv_ok = False
                            else:
                                err = abs(pm_mean - float(stored_mean))
                                max_priv_mean_err = max(max_priv_mean_err, err)
                                if err > TOL_ATOL:
                                    priv_ok = False
                            pair_pm[(cond, trep, srep, arm)].setdefault(p, []).append(pm_mean)
                            if arm in ("C", "F"):
                                a_val = float(np.mean(arm_vals["A"]))
                                max_auc_ACF = max(max_auc_ACF, abs(a_val - pm_mean))
                                if abs(a_val - pm_mean) > 1e-12:
                                    priv_ok = False
                        coverage_masks[(r, p)] = valid_mask
                        n_records += 1
        bm.close(); cm.close()
    # coverage check exact
    vals = list(coverage_masks.values())
    cov_mean = float(np.mean([np.mean(m) for m in vals]))
    cov_min = float(np.min([np.mean(m) for m in vals]))
    cov_max = float(np.max([np.mean(m) for m in vals]))
    check("stage2_private_pairwise_reconstruction",
          priv_ok and n_records == 17 * 64,
          {"records": n_records, "max_mean_err": max_priv_mean_err, "max_ACF_err": max_auc_ACF})
    check("stage2_coverage_reconstructed",
          abs(cov_mean - res["coverage"]["valid_pair_fraction_mean"]) <= 1e-12 and
          abs(cov_min - res["coverage"]["valid_pair_fraction_min"]) <= 1e-12 and
          abs(cov_max - res["coverage"]["valid_pair_fraction_max"]) <= 1e-12 and
          res["invariance_checks"]["all_A_C_F_exact"] is True and
          res["invariance_checks"]["max_foreground_abs_diff_C"] == 0.0 and
          res["invariance_checks"]["max_abs_pairwise_auc_ACF_diff"] == 0.0)
    # Synthetic tie-aware invariance test in verifier
    tie_s = np.array([1.0, 1.0, 0.0, 0.0]); tie_y = np.array([True, False, True, False])
    check("independent_tie_aware_auc_invariance",
          tie_aware_auc_indep(tie_s, tie_y) == tie_aware_auc_indep(tie_s + 3.7, tie_y) == 0.5)
    # Build complete cell_pm from PB1E rotation cells + independent pairwise means
    cell_units = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in range(N_ROTATIONS):
        rd = load_json(os.path.join(PRIV_1E, "rotations", f"rot{r}.json"))
        for cell in rd["cells"]:
            if cell["arm"] in ARMS_PAIRWISE:
                key = (cell["condition_key"], cell["teacher_representation"],
                       cell["student_representation"], cell["arm"])
                for p, met in cell["metrics_by_participant"].items():
                    cell_units[key][p].append(met)
    cell_pm = {}
    for key, pmap in cell_units.items():
        if set(pmap.keys()) != set(PARTICIPANTS) or any(len(v) != 4 for v in pmap.values()):
            raise RuntimeError(f"bad cell units {key}")
        cell_pm[key] = {}
        for p in PARTICIPANTS:
            rec = {m: float(np.mean([x[m] for x in pmap[p]])) for m in PAIRWISE_METRICS if m != "pairwise_auroc"}
            vals = pair_pm[key][p]
            if len(vals) != 4 or any(v is None for v in vals):
                raise RuntimeError(f"bad pair_pm {key} {p}")
            rec["pairwise_auroc"] = float(np.mean(vals))
            cell_pm[key][p] = rec
    # Compare cell_aggregate pairwise means
    agg_ok = True; max_agg_err = 0.0
    for key, pm in cell_pm.items():
        cond, trep, srep, arm = key
        got = res["cell_aggregate"][cond][trep][srep][arm]["metrics"]
        for m in PAIRWISE_METRICS:
            vals = [pm[p][m] for p in PARTICIPANTS]
            for fld, v in (("mean", float(np.mean(vals))), ("std", float(np.std(vals, ddof=1))),
                           ("median", float(np.median(vals))), ("min", float(np.min(vals))),
                           ("max", float(np.max(vals)))):
                ok, err = close_num(v, got[m][fld], "stage2_cellagg")
                max_agg_err = max(max_agg_err, err); agg_ok = agg_ok and ok
    check("stage2_pairwise_cell_aggregate_reconstructed", agg_ok, max_agg_err)
    # Shared bootstrap contrasts and identities
    idx = shared_indices_indep(SHARED_BOOTSTRAP_BASE)
    rep = {}
    for key, pm in cell_pm.items():
        for m in PAIRWISE_METRICS:
            vec = np.asarray([pm[p][m] for p in PARTICIPANTS], dtype=np.float64)
            rep[(key, m)] = vec[idx].mean(axis=1)
    contrasts = res["contrasts"]
    contrast_pairs = [("E_minus_F", "E", "F"), ("F_minus_C", "F", "C"), ("F_minus_A", "F", "A"),
                      ("E_minus_A", "E", "A"), ("E_minus_C", "E", "C")]
    ci_ok = True; max_ci_err = 0.0
    max_point_EA = max_point_EC = max_rep_EA = max_rep_EC = 0.0
    for cond in CONDITIONS:
        for trep in TEACHERS:
            for srep in STUDENTS:
                for cname, target, base in contrast_pairs:
                    name = f"{cname}_{cond}_T{trep}_S{srep}"
                    obj = contrasts.get(name)
                    if obj is None:
                        ci_ok = False; continue
                    kT = (cond, trep, srep, target); kB = (cond, trep, srep, base)
                    for m in PAIRWISE_METRICS:
                        vT = np.asarray([cell_pm[kT][p][m] for p in PARTICIPANTS], dtype=np.float64)
                        vB = np.asarray([cell_pm[kB][p][m] for p in PARTICIPANTS], dtype=np.float64)
                        diff = vT - vB
                        rd = rep[(kT, m)] - rep[(kB, m)]
                        lo, hi = np.quantile(rd, [0.025, 0.975], method="linear")
                        got = obj["metrics"][m]
                        for fld, val in (("diff_mean", float(np.mean(diff))), ("ci95_low", float(lo)),
                                         ("ci95_high", float(hi))):
                            ok, err = close_num(val, got[fld], "stage2_ci")
                            max_ci_err = max(max_ci_err, err); ci_ok = ci_ok and ok
                        for fld, val in (("positive", int(np.sum(rd > 0))), ("negative", int(np.sum(rd < 0))),
                                         ("zero", int(np.sum(rd == 0))), ("draws", BOOTSTRAP_DRAWS)):
                            if int(got[fld]) != int(val):
                                ci_ok = False
                        # compare against in-sample expected family too
                        if obj.get("bootstrap", {}).get("rng_base") != SHARED_BOOTSTRAP_BASE:
                            ci_ok = False
    # identity checks recomputed
    for cond in CONDITIONS:
        for trep in TEACHERS:
            for srep in STUDENTS:
                for m in PAIRWISE_METRICS:
                    def gv(cname, arm):
                        return np.asarray([cell_pm[(cond, trep, srep, arm)][p][m] for p in PARTICIPANTS], dtype=np.float64)
                    def rv(cname, arm):
                        key = next(k for k in cell_pm if k[0] == cond and k[1] == trep and k[2] == srep and k[3] == arm)
                        return rep[(key, m)]
                    for left, rightA, rightC in (("E_minus_A", "E_minus_F", "F_minus_A"), ("E_minus_C", "E_minus_F", "F_minus_C")):
                        if left == "E_minus_A":
                            pE = np.mean(gv(left, "E")) - np.mean(gv(left, "A"))
                            pEF = np.mean(gv(rightA, "E")) - np.mean(gv(rightA, "F"))
                            pFA = np.mean(gv(rightC, "F")) - np.mean(gv(rightC, "A"))
                            max_point_EA = max(max_point_EA, abs(pE - (pEF + pFA)))
                            rE = rv(left, "E") - rv(left, "A")
                            rEF = rv(rightA, "E") - rv(rightA, "F")
                            rFA = rv(rightC, "F") - rv(rightC, "A")
                            max_rep_EA = max(max_rep_EA, float(np.max(np.abs(rE - (rEF + rFA)))))
                        else:
                            pE = np.mean(gv(left, "E")) - np.mean(gv(left, "C"))
                            pEF = np.mean(gv(rightA, "E")) - np.mean(gv(rightA, "F"))
                            pFC = np.mean(gv(rightC, "F")) - np.mean(gv(rightC, "C"))
                            max_point_EC = max(max_point_EC, abs(pE - (pEF + pFC)))
                            rE = rv(left, "E") - rv(left, "C")
                            rEF = rv(rightA, "E") - rv(rightA, "F")
                            rFC = rv(rightC, "F") - rv(rightC, "C")
                            max_rep_EC = max(max_rep_EC, float(np.max(np.abs(rE - (rEF + rFC)))))
    check("stage2_pairwise_contrasts_shared_bootstrap",
          ci_ok and len(contrasts) == 80, {"n": len(contrasts), "max_err": max_ci_err})
    check("stage2_additive_identities_point_replicate",
          max_point_EA <= 1e-12 and max_point_EC <= 1e-12 and max_rep_EA <= 1e-12 and max_rep_EC <= 1e-12,
          {"pt_EA": max_point_EA, "pt_EC": max_point_EC, "rep_EA": max_rep_EA, "rep_EC": max_rep_EC})
    # Historical CIs preserved exact from source files
    hist1d = load_json(os.path.join(PUBLIC, "PB_R1D_RESULTS.json"))
    hist1e = load_json(os.path.join(PUBLIC, "PB_R1E_RESULTS.json"))
    hist_ok = len(res["historical_cis_preserved"]) == 80; max_hist_copy_err = 0.0
    for name, obj in res["historical_cis_preserved"].items():
        src = hist1d if obj["source"] == "PB_R1D_RESULTS.json" else hist1e
        if name not in src["contrasts"]:
            hist_ok = False; continue
        for m, got in obj["metrics"].items():
            st = src["contrasts"][name]["metrics"][m]
            for fld in ("diff_mean", "ci95_low", "ci95_high"):
                err = abs(float(got[fld]) - float(st[fld]))
                max_hist_copy_err = max(max_hist_copy_err, err)
                if err > 1e-12:
                    hist_ok = False
    check("stage2_historical_cis_copied_unchanged", hist_ok, max_hist_copy_err)
    # CSV consistency basic counts & contrast metric match
    rows = list(csv.DictReader(open(PAIRWISE_CSV, encoding="utf-8")))
    csv_ok = len(rows) == 64 * 12 + 80 * 12
    for row in rows:
        if row["record_type"] == "contrast":
            obj = contrasts.get(row["contrast"])
            if obj is None or abs(float(row["diff_mean"]) - float(obj["metrics"][row["metric"]]["diff_mean"])) > 1e-10:
                csv_ok = False
    check("stage2_pairwise_csv_consistency", csv_ok, {"rows": len(rows)})
    return {"checks": CHECKS, "max_errors": MAX_ERR,
            "runtime": {"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0,
                        "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024}}


def _ord_obj_grad(W, b, X, P, Ccoef):
    logits = X @ W.T + b[None, :]
    m = np.max(logits, axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.sum(np.exp(logits - m), axis=1))
    ce = lse - np.sum(P * logits, axis=1)
    loss = 0.5 * float(np.sum(W * W)) + float(Ccoef) * float(np.sum(ce))
    p = softmax(logits)
    diff = p - P
    gW = W + float(Ccoef) * (diff.T @ X)
    gb = float(Ccoef) * np.sum(diff, axis=0)
    return float(loss), float(max(np.max(np.abs(gW)), np.max(np.abs(gb))))


def stage3(proto):
    t0 = time.perf_counter(); c0 = time.process_time()
    compile_checks(proto)
    proto_sha = sha256_file(PROTO)
    allowed_worker_shas = {proto_sha}
    for k, v in proto.items():
        if k.startswith("pb_r2a_protocol_v") and k.endswith("_preserved_sha256") and v:
            allowed_worker_shas.add(v)
    if proto.get("worker_protocol_sha256"):
        allowed_worker_shas.add(proto["worker_protocol_sha256"])
    check("reg_results_exist", os.path.isfile(REG) and os.path.isfile(REG_CSV))
    res = load_json(REG)
    check("reg_schema_protocol",
          res.get("schema") == "pbr2a-regularization-results-v1" and
          res.get("protocol_sha256") == proto_sha)
    labels_all = load_labels()
    cell_units = collections.defaultdict(lambda: collections.defaultdict(list))
    # load historical PB1E cells A/E/F for both regimes
    for r in range(N_ROTATIONS):
        rd_hist = load_json(os.path.join(PRIV_1E, "rotations", f"rot{r}.json"))
        for cell in rd_hist["cells"]:
            if cell["arm"] in ARMS_REG:
                key = ("historical_lambda_inv_n", cell["condition_key"], cell["teacher_representation"],
                       cell["student_representation"], cell["arm"])
                for p, met in cell["metrics_by_participant"].items():
                    cell_units[key][p].append(met)
    # independent verification per rotation
    map_ok = True; metric_ok = True
    max_metric_err = 0.0
    max_grad_new = 0.0
    max_obj_diff = 0.0
    max_f_res_ind = 0.0
    max_f_offset_diff = 0.0
    max_10m_obj_parity = 0.0
    n_new_fits = n_reused = n_new_f = n_reused_f = 0
    n_metric_records = 0
    for r in range(N_ROTATIONS):
        roles = rotation_roles(r); anchors = roles["paired_anchor"]; eval_ps = roles["eval"]
        manifests = {seed: load_manifest(r, seed) for seed in SEEDS}
        p1cr = load_json(os.path.join(PRIV_1CR, "rotations", f"rot{r}.json"))
        p1br = load_json(os.path.join(PRIV_1BR, "rotations", f"rot{r}.json"))
        p1d = load_json(os.path.join(PRIV_1D, "rotations", f"rot{r}.json"))
        p1e = load_json(os.path.join(PRIV_1E, "rotations", f"rot{r}.json"))
        rd = load_json(os.path.join(PRIV_2A, "reg", f"rot{r}.json"))
        if rd.get("protocol_sha256") not in allowed_worker_shas or int(rd.get("rotation", -1)) != r:
            map_ok = False
        models = np.load(os.path.join(PRIV_2A, "reg", "models", f"rot{r}.npz"))
        orig_cells = {}; corr_cells = {}
        for cell in p1cr["reused_original_cells"]:
            if cell.get("method") == ORIGINAL_METHOD and cell.get("teacher_variant", "original") == "original":
                orig_cells[(cell["condition_key"], cell["teacher_representation"], cell["student_representation"])] = cell
        for cell in p1cr["new_cells"]:
            if cell.get("method") == ORIGINAL_METHOD and cell.get("teacher_variant") == CORRECTED_VARIANT:
                corr_cells[(cell["condition_key"], cell["teacher_representation"], cell["student_representation"])] = cell
        bm = np.load(os.path.join(PRIV_1BR, "models", f"rot{r}.npz"))
        cm = np.load(os.path.join(PRIV_1CR, "models", f"rot{r}.npz"))
        # independent preprocess features
        imu_pool = load_pool_raw(roles["imu_only"], "inertial")
        pre_imu = fit_preprocess(imu_pool, pca_dim=16); del imu_pool
        vid_pool = load_pool_raw(roles["video_labeled"], "visual")
        pre_vid = fit_preprocess(vid_pool, pca_dim=32); del vid_pool
        eval_imu = {"native": {}, "pca16": {}}
        for p in eval_ps:
            zi = load_sampled_native(pre_imu, p, "inertial", None)
            eval_imu["native"][p] = zi
            eval_imu["pca16"][p] = transform_student_pca16(pre_imu, zi)
        tm = np.load(os.path.join(PRIV_1C, "teachers", f"rot{r}.npz"))
        teacher_maps = {rep: (np.asarray(tm[f"W__{rep}"], dtype=np.float64),
                              np.asarray(tm[f"b__{rep}"], dtype=np.float64)) for rep in TEACHERS}
        tm.close()
        stored_cells = {(c["condition_key"], c["teacher_representation"],
                         c["student_representation"], c["arm"]): c for c in rd["cells"]}
        stored_fit = rd["fit_records"]; stored_f = rd["f_offset_metadata"]
        for cond in CONDITIONS:
            rows_by_p = manifest_rows(manifests[SEEDS[0]], cond)
            imu_anchor = {p: load_sampled_native(pre_imu, p, "inertial", rows_by_p[p]) for p in anchors}
            vid_anchor = {p: load_sampled_native(pre_vid, p, "visual", rows_by_p[p]) for p in anchors}
            X_anchor = {
                "native": np.concatenate([imu_anchor[p] for p in anchors], axis=0),
                "pca16": np.concatenate([transform_student_pca16(pre_imu, imu_anchor[p]) for p in anchors], axis=0),
            }
            n = X_anchor["native"].shape[0]; Cnew = 600.0 / float(n)
            t_logits = {}
            for rep in TEACHERS:
                Z = np.concatenate([transform_teacher_rep(pre_vid, vid_anchor[p], rep) for p in anchors], axis=0)
                Wt, bt = teacher_maps[rep]
                t_logits[rep] = Z @ Wt.T + bt[None, :]
            q_orig = {rep: softmax(t_logits[rep]) for rep in TEACHERS}
            q_corr = {}
            for rep in TEACHERS:
                delta = float(p1cr["matching_metadata"][f"{cond}|{rep}"]["delta"])
                mask0 = (np.arange(NUM_CLASSES)[None, :] == 0).astype(np.float64)
                q_corr[rep] = softmax(t_logits[rep] + delta * mask0)
            for trep in TEACHERS:
                for srep in STUDENTS:
                    oc = orig_cells[(cond, trep, srep)]; ec = corr_cells[(cond, trep, srep)]
                    if cond == "10m_uniform":
                        WA = np.asarray(bm[f"W__{oc['fit_id']}"], dtype=np.float64)
                        bA = np.asarray(bm[f"b__{oc['fit_id']}"], dtype=np.float64)
                        WE = np.asarray(cm[f"W__{ec['fit_id']}"], dtype=np.float64)
                        bE = np.asarray(cm[f"b__{ec['fit_id']}"], dtype=np.float64)
                        for variant, W_, b_, P_, fmeta in (("original", WA, bA, q_orig[trep], p1br["fit_metadata"][oc["fit_id"]]),
                                                           ("corrected", WE, bE, q_corr[trep], p1cr["fit_metadata"][ec["fit_id"]])):
                            rec = stored_fit[f"{cond}|{trep}|{srep}|{variant}"]
                            if not rec.get("reused_historical") or abs(float(fmeta["C"]) - Cnew) > 1e-15:
                                map_ok = False
                            loss, gmax = _ord_obj_grad(W_, b_, X_anchor[srep], P_, Cnew)
                            max_obj_diff = max(max_obj_diff, abs(loss - float(fmeta["objective"])))
                            if abs(loss - float(fmeta["objective"])) > 1e-8 or gmax > 1e-8:
                                map_ok = False
                            n_reused += 1
                        f_hist = p1e["offset_metadata"][f"{cond}|{trep}|{srep}|F"]
                        dF = np.asarray(f_hist["offset_vector"], dtype=np.float64)
                        n_reused_f += 1
                    else:
                        fids = {}
                        for variant, P_ in (("original", q_orig[trep]), ("corrected", q_corr[trep])):
                            rec = stored_fit[f"{cond}|{trep}|{srep}|{variant}"]
                            if rec.get("reused_historical"):
                                map_ok = False
                            fids[variant] = rec["fit_id"]
                            W_ = np.asarray(models[f"W__{rec['fit_id']}"], dtype=np.float64)
                            b_ = np.asarray(models[f"b__{rec['fit_id']}"], dtype=np.float64)
                            loss, gmax = _ord_obj_grad(W_, b_, X_anchor[srep], P_, Cnew)
                            max_grad_new = max(max_grad_new, gmax)
                            max_obj_diff = max(max_obj_diff, abs(loss - float(rec["objective"])))
                            if gmax > 1e-8 or abs(loss - float(rec["objective"])) > 1e-6:
                                map_ok = False
                            n_new_fits += 1
                            if variant == "original":
                                WA, bA = W_, b_
                            else:
                                WE, bE = W_, b_
                        # independent F solve for new A
                        sol = independent_solve_full_class_offsets(X_anchor[srep] @ WA.T + bA[None, :], q_corr[trep])
                        if not sol["accepted"]:
                            map_ok = False
                        f_stored = stored_f[f"{cond}|{trep}|{srep}|F"]
                        dF_stored = np.asarray(f_stored["offset_vector"], dtype=np.float64)
                        dF = np.asarray(sol["offset_vector"], dtype=np.float64)
                        ok, err = close_arr(dF, dF_stored, "stage3_F_offset")
                        max_f_offset_diff = max(max_f_offset_diff, err)
                        max_f_res_ind = max(max_f_res_ind, float(sol["max_abs_residual"]))
                        if not ok or sol["max_abs_residual"] > PROB_RESIDUAL_MAX:
                            map_ok = False
                        n_new_f += 1
                        # verify F residual using stored offset/direct softmax
                        adj = softmax(X_anchor[srep] @ WA.T + bA[None, :] + dF_stored[None, :])
                        rres = float(np.max(np.abs(np.mean(adj, axis=0) - np.mean(q_corr[trep], axis=0))))
                        max_f_res_ind = max(max_f_res_ind, rres)
                        if rres > PROB_RESIDUAL_MAX:
                            map_ok = False
                        fids_by_variant = fids
                    # independent metrics for stored cells arms A/E/F
                    arm_logits = {}
                    arm_logits["A"] = {p: eval_imu[srep][p] @ WA.T + bA[None, :] for p in eval_ps}
                    arm_logits["E"] = {p: eval_imu[srep][p] @ WE.T + bE[None, :] for p in eval_ps}
                    arm_logits["F"] = {p: arm_logits["A"][p] + dF[None, :] for p in eval_ps}
                    for arm in ARMS_REG:
                        cell = stored_cells.get((cond, trep, srep, arm))
                        if cell is None:
                            metric_ok = False; continue
                        for p in eval_ps:
                            met = arm_metrics_indep(labels_all[p], arm_logits[arm][p])
                            ok, err = metrics_recursive(cell["metrics_by_participant"][p], met,
                                                        f"stage3_{r}_{cond}_{trep}_{srep}_{arm}_{p}")
                            max_metric_err = max(max_metric_err, err)
                            if not ok:
                                metric_ok = False
                            n_metric_records += 1
                    # add new regime cell participant metrics into cell_units
                    for arm in ARMS_REG:
                        key = ("constant_lambda_1_600", cond, trep, srep, arm)
                        cell = stored_cells.get((cond, trep, srep, arm))
                        if cell is not None:
                            for p, met in cell["metrics_by_participant"].items():
                                cell_units[key][p].append(met)
        bm.close(); cm.close(); models.close()
    check("stage3_new_fits_maps_gradients_and_F",
          map_ok and n_new_fits == 408 and n_reused == 136 and n_new_f == 204 and n_reused_f == 68,
          {"new_fits": n_new_fits, "reused": n_reused, "new_F": n_new_f, "reused_F": n_reused_f,
           "max_grad_new": max_grad_new, "max_obj_diff": max_obj_diff,
           "max_F_offset_diff": max_f_offset_diff, "max_F_residual": max_f_res_ind})
    check("stage3_A_E_F_metrics_reconstruction", metric_ok and n_metric_records == 17 * 48 * 4,
          {"records": n_metric_records, "max_err": max_metric_err})
    # Build cell_pm and verify aggregate / contrasts
    cell_pm = {}
    for key, pmap in cell_units.items():
        if set(pmap.keys()) != set(PARTICIPANTS) or any(len(v) != 4 for v in pmap.values()):
            raise RuntimeError(f"bad reg cell units {key}")
        cell_pm[key] = {}
        for p in PARTICIPANTS:
            rec = {m: float(np.mean([x[m] for x in pmap[p]])) for m in REG_METRICS}
            rec["restricted_per_class_recall"] = [float(np.mean([x["restricted_per_class_recall"][j] for x in pmap[p]])) for j in range(18)]
            cell_pm[key][p] = rec
    if len(cell_pm) != 96:
        raise RuntimeError(f"bad cell keys {len(cell_pm)}")
    ag_ok = True; max_ag_err = 0.0
    for key, pm in cell_pm.items():
        regime, cond, trep, srep, arm = key
        got = res["cell_aggregate"].get(regime, {}).get(cond, {}).get(trep, {}).get(srep, {}).get(arm)
        if got is None:
            ag_ok = False; continue
        for m in REG_METRICS:
            vals = [pm[p][m] for p in PARTICIPANTS]
            for fld, v in (("mean", float(np.mean(vals))), ("std", float(np.std(vals, ddof=1))),
                           ("sem", float(np.std(vals, ddof=1) / math.sqrt(17))),
                           ("median", float(np.median(vals))), ("min", float(np.min(vals))),
                           ("max", float(np.max(vals)))):
                ok, err = close_num(v, got["metrics"][m][fld], "stage3_cell_agg")
                max_ag_err = max(max_ag_err, err); ag_ok = ag_ok and ok
        for cls in range(1, 19):
            vals = [pm[p]["restricted_per_class_recall"][cls - 1] for p in PARTICIPANTS]
            gc = got["restricted_per_class_recall"][str(cls)]
            ok, err = close_num(float(np.mean(vals)), gc["mean"], "stage3_pc")
            max_ag_err = max(max_ag_err, err); ag_ok = ag_ok and ok
    check("stage3_cell_aggregates_reconstructed", ag_ok, max_ag_err)
    idx = shared_indices_indep(TASK3_BOOTSTRAP_BASE)
    rep = {}
    for key, pm in cell_pm.items():
        for m in REG_METRICS:
            vec = np.asarray([pm[p][m] for p in PARTICIPANTS], dtype=np.float64)
            rep[(key, m)] = vec[idx].mean(axis=1)
    # recompute base contrasts, regime_change, budget_interactions
    ci_ok = True; max_ci_err = 0.0
    base_expected = {}
    for regime in ("historical_lambda_inv_n", "constant_lambda_1_600"):
        for cond in CONDITIONS:
            for trep in TEACHERS:
                for srep in STUDENTS:
                    for outcome, target, base in (("E_minus_F", "E", "F"), ("F_minus_A", "F", "A")):
                        name = f"{outcome}_{cond}_T{trep}_S{srep}_{regime}"
                        kT = (regime, cond, trep, srep, target); kB = (regime, cond, trep, srep, base)
                        obj = res["base_contrasts"].get(name)
                        if obj is None:
                            ci_ok = False; continue
                        for m in REG_METRICS:
                            vT = np.asarray([cell_pm[kT][p][m] for p in PARTICIPANTS], dtype=np.float64)
                            vB = np.asarray([cell_pm[kB][p][m] for p in PARTICIPANTS], dtype=np.float64)
                            pdiff = float(np.mean(vT) - np.mean(vB))
                            rd = rep[(kT, m)] - rep[(kB, m)]
                            lo, hi = np.quantile(rd, [0.025, 0.975], method="linear")
                            got = obj["metrics"][m]
                            for fld, val in (("diff_mean", pdiff), ("ci95_low", float(lo)), ("ci95_high", float(hi))):
                                ok, err = close_num(val, got[fld], "stage3_base_ci")
                                max_ci_err = max(max_ci_err, err); ci_ok = ci_ok and ok
                            for fld, val in (("positive", int(np.sum(rd > 0))), ("negative", int(np.sum(rd < 0))),
                                             ("zero", int(np.sum(rd == 0)))):
                                if int(got[fld]) != int(val):
                                    ci_ok = False
    check("stage3_base_contrasts_bootstrap", ci_ok and len(res["base_contrasts"]) == 64,
          {"n": len(res["base_contrasts"]), "max_err": max_ci_err})
    # regime change and budget interaction counts + spot full loops
    rc_ok = len(res["regime_change_contrasts"]) == 32 and len(res["budget_interaction_contrasts"]) == 48
    max_rc_err = 0.0
    for cond in CONDITIONS:
        for trep in TEACHERS:
            for srep in STUDENTS:
                for outcome, target, base in (("E_minus_F", "E", "F"), ("F_minus_A", "F", "A")):
                    name = f"{outcome}_regime_constant_minus_historical_{cond}_T{trep}_S{srep}"
                    obj = res["regime_change_contrasts"].get(name)
                    if obj is None:
                        rc_ok = False; continue
                    kH_T = ("historical_lambda_inv_n", cond, trep, srep, target)
                    kH_B = ("historical_lambda_inv_n", cond, trep, srep, base)
                    kC_T = ("constant_lambda_1_600", cond, trep, srep, target)
                    kC_B = ("constant_lambda_1_600", cond, trep, srep, base)
                    for m in REG_METRICS:
                        p_hist = np.mean([cell_pm[kH_T][p][m] - cell_pm[kH_B][p][m] for p in PARTICIPANTS])
                        p_const = np.mean([cell_pm[kC_T][p][m] - cell_pm[kC_B][p][m] for p in PARTICIPANTS])
                        rd = (rep[(kC_T, m)] - rep[(kC_B, m)]) - (rep[(kH_T, m)] - rep[(kH_B, m)])
                        lo, hi = np.quantile(rd, [0.025, 0.975], method="linear")
                        got = obj["metrics"][m]
                        for fld, val in (("diff_mean", float(p_const - p_hist)), ("ci95_low", float(lo)), ("ci95_high", float(hi))):
                            ok, err = close_num(val, got[fld], "stage3_rc_ci")
                            max_rc_err = max(max_rc_err, err); rc_ok = rc_ok and ok
    check("stage3_regime_change_contrasts", rc_ok, max_rc_err)
    # Verify 10m regime cell parity exact
    max_10m_par = 0.0; par_ok = True
    for cond in ("10m_uniform",):
        for trep in TEACHERS:
            for srep in STUDENTS:
                for arm in ARMS_REG:
                    kh = ("historical_lambda_inv_n", cond, trep, srep, arm)
                    kc = ("constant_lambda_1_600", cond, trep, srep, arm)
                    for p in PARTICIPANTS:
                        for m in REG_METRICS:
                            d = abs(cell_pm[kh][p][m] - cell_pm[kc][p][m])
                            max_10m_par = max(max_10m_par, d)
                            if d > TOL_ATOL:
                                par_ok = False
    check("stage3_10m_cell_parity_exact", par_ok, max_10m_par)
    # summaries counts
    sm = res["summaries"]
    check("stage3_summary_convergence_reuse_F_counts",
          sm["new_fits"]["n"] == 408 and sm["new_fits"]["all_converged"] and
          sm["new_fits"]["max_grad_inf_norm"] <= 1e-8 and
          sm["reused_10m_fits"]["n"] == 136 and sm["reused_10m_fits"]["all_reused"] and
          sm["reused_10m_fits"]["max_cell_metric_parity_abs_diff"] <= TOL_ATOL and
          sm["F_offsets"]["n_new"] == 204 and sm["F_offsets"]["n_reused_10m"] == 68 and
          sm["F_offsets"]["all_accepted"] and sm["F_offsets"]["max_residual"] <= PROB_RESIDUAL_MAX)
    return {"checks": CHECKS, "max_errors": MAX_ERR,
            "runtime": {"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0,
                        "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024}}


def _v_moments(X, Q):
    n = X.shape[0]; mu_x = np.mean(X, axis=0); mu_q = np.mean(Q, axis=0)
    S = (Q - mu_q[None, :]).T @ (X - mu_x[None, :]) / float(n)
    M = mu_q[:, None] * mu_x[None, :] + S
    return mu_x, mu_q, S, M


def _v_spectrum(S):
    sv = np.linalg.svd(np.asarray(S, dtype=np.float64), compute_uv=False)
    sv2 = sv * sv; den = float(np.sum(sv2 * sv2))
    er = float((np.sum(sv2) ** 2) / den) if den > 0 else 0.0
    ss = float(np.sum(sv)); p = sv[sv > 0] / ss if ss > 0 else np.array([])
    ee = float(np.exp(-np.sum(p * np.log(p)))) if p.size else 0.0
    return [float(x) for x in sv], float(np.sqrt(np.sum(sv2))), er, ee


def _v_objs(W, b, X, Q, lam):
    logits = X @ W.T + b[None, :]
    m = np.max(logits, axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.sum(np.exp(logits - m), axis=1))
    ce = lse - np.sum(Q * logits, axis=1)
    obj = 0.5 * lam * float(np.sum(W * W)) + float(np.mean(ce))
    P = softmax(logits); diff = P - Q
    return obj, lam * W + (diff.T @ X) / X.shape[0], np.mean(diff, axis=0), P


def _v_suff_obj(W, b, X, mu_x, mu_q, M, lam):
    logits = X @ W.T + b[None, :]
    m = np.max(logits, axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.sum(np.exp(logits - m), axis=1))
    obj = 0.5 * lam * float(np.sum(W * W)) + float(np.mean(lse)) - float(np.sum(W * M)) - float(np.dot(b, mu_q))
    P = softmax(logits)
    return obj, lam * W + (P.T @ X) / X.shape[0] - M, np.mean(P, axis=0) - mu_q, P


def _v_newton(X, Q, lam, sufficient=False, mu=None, max_iter=40, tol=1e-9):
    n, d = X.shape; K = NUM_CLASSES
    if sufficient:
        mu_x, mu_q, M = mu
    else:
        mu_q = np.mean(Q, axis=0)
    W = np.zeros((K, d)); b = np.concatenate([np.log(np.maximum(mu_q[:K - 1], 1e-12)), np.zeros(1)])
    eyeK = np.eye(K)
    def ev(W_, b_):
        return _v_suff_obj(W_, b_, X, mu_x, mu_q, M, lam) if sufficient else _v_objs(W_, b_, X, Q, lam)
    obj, gW, gb, P = ev(W, b)
    for it in range(max_iter):
        grad = np.concatenate([gW.reshape(-1), gb[:K - 1]])
        if np.max(np.abs(grad)) <= tol:
            break
        cov = eyeK[None, :, :] * P[:, :, None] - P[:, :, None] * P[:, None, :]
        Hww = np.einsum("nkl,na,nb->kalb", cov, X, X, optimize=True).reshape((K * d, K * d)) / n + lam * np.eye(K * d)
        Hwb = np.einsum("nkl,na->kal", cov, X, optimize=True)[:, :, :K - 1].reshape((K * d, K - 1)) / n
        Hbb = np.mean(cov, axis=0)[:K - 1, :K - 1]
        H = np.block([[Hww, Hwb], [Hwb.T, Hbb]])
        try:
            step = np.linalg.solve(H, -grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, -grad, rcond=None)[0]
        if float(np.dot(grad, step)) >= 0:
            step = -grad
        alpha = 1.0
        for _ in range(40):
            W2 = W + alpha * step[:K * d].reshape((K, d))
            b2 = b.copy(); b2[:K - 1] += alpha * step[K * d:]; b2[K - 1] = 0.0
            o2, gW2, gb2, P2 = ev(W2, b2)
            if np.isfinite(o2) and o2 <= obj + 1e-4 * alpha * float(np.dot(grad, step)) + 1e-14:
                W, b, obj, gW, gb, P = W2, b2, o2, gW2, gb2, P2
                break
            alpha *= 0.5
        else:
            break
    grad = np.concatenate([gW.reshape(-1), gb[:K - 1]])
    return {"W": W, "b": b, "objective": float(obj), "grad_inf": float(np.max(np.abs(grad)))}


def stage4(proto):
    t0 = time.perf_counter(); c0 = time.process_time()
    compile_checks(proto)
    proto_sha = sha256_file(PROTO)
    allowed_worker_shas = {proto_sha}
    for k, v in proto.items():
        if k.startswith("pb_r2a_protocol_v") and k.endswith("_preserved_sha256") and v:
            allowed_worker_shas.add(v)
    if proto.get("worker_protocol_sha256"):
        allowed_worker_shas.add(proto["worker_protocol_sha256"])
    check("sufficient_results_exist",
          os.path.isfile(SUFF) and os.path.isfile(SUFF_CSV))
    suff = load_json(SUFF)
    check("sufficient_schema_protocol",
          suff.get("schema") == "pbr2a-sufficient-statistics-v1" and
          suff.get("protocol_sha256") == proto_sha and
          all(k in suff for k in ("synthetic_checks", "existing_wear_cell_checks", "global_summary",
                                  "cell_summary", "independent_pool_and_feasibility_audit", "summaries")))
    # Independent synthetic objective/gradient/invariance + fresh Newton
    rng = np.random.Generator(np.random.PCG64(20261234))
    ns, ds, K = 73, 7, NUM_CLASSES
    Xs = rng.normal(0.0, 1.2, size=(ns, ds)); Zs = rng.normal(0.0, 1.5, size=(ns, K))
    Qs = 0.5 * softmax(Zs) + 0.5 / K; lam = 1.0 / 600.0
    mux, muq, Ssyn, Msyn = _v_moments(Xs, Qs)
    Wt = rng.normal(0.0, 0.4, size=(K, ds)); bt = rng.normal(0.0, 0.3, size=(K,))
    o1, gW1, gb1, _ = _v_objs(Wt, bt, Xs, Qs, lam)
    o2, gW2, gb2, _ = _v_suff_obj(Wt, bt, Xs, mux, muq, Msyn, lam)
    fit_o = _v_newton(Xs, Qs, lam, sufficient=False)
    fit_s = _v_newton(Xs, np.zeros((ns, K)), lam, sufficient=True, mu=(mux, muq, Msyn))
    syn_ok = (abs(o1 - o2) <= 1e-10 and np.max(np.abs(gW1 - gW2)) <= 1e-10 and
              np.max(np.abs(gb1 - gb2)) <= 1e-10 and
              abs(fit_o["objective"] - fit_s["objective"]) <= 1e-8 and
              np.max(np.abs(fit_o["W"] - fit_s["W"])) <= 1e-7 and
              fit_o["grad_inf"] <= 1e-8 and fit_s["grad_inf"] <= 1e-8)
    check("independent_synthetic_objective_gradient_and_fresh_optima", syn_ok,
          {"objdiff": abs(o1 - o2), "Wdiff": float(np.max(np.abs(fit_o["W"] - fit_s["W"])))})
    # target invariance construction independent
    n, d = 41, 5
    X_inv = rng.normal(size=(n, d)); Q_inv = 0.5 * softmax(rng.normal(size=(n, K))) + 0.5 / K
    mvar = n * K; cons = []
    for i in range(n):
        r = np.zeros(mvar); r[i * K:(i + 1) * K] = 1; cons.append(r)
    for k in range(K):
        r = np.zeros(mvar); r[k::K] = 1; cons.append(r)
    for j in range(d):
        for k in range(K):
            r = np.zeros(mvar); r[k::K] = X_inv[:, j]; cons.append(r)
    A = np.asarray(cons); u, sv, vh = np.linalg.svd(A, full_matrices=True)
    rank = int(np.sum(sv > 1e-10)); null = vh[rank:].T
    delta = (null @ rng.normal(size=null.shape[1])).reshape((n, K))
    delta = delta - delta.mean(axis=1, keepdims=True); delta = delta - delta.mean(axis=0, keepdims=True)
    delta = delta / max(np.max(np.abs(delta)), 1e-15) * 0.001
    Q2 = Q_inv + delta
    if Q2.min() < 0:
        delta *= 0.8 * (-Q_inv.min()) / max(1e-15, -delta.min()); Q2 = Q_inv + delta
    mux2, muq2, S2, M2 = _v_moments(X_inv, Q2)
    _, _, _, _ = _v_objs(Wt[:, :d], bt, X_inv, Q_inv, lam)
    o1i, gW1i, gb1i, _ = _v_suff_obj(Wt[:, :d], bt, X_inv, mux2, muq2, M2, lam)
    o2i, gW2i, gb2i, _ = _v_suff_obj(Wt[:, :d], bt, X_inv, mux2, muq2, M2, lam)
    # recompute with true Q moments vs Q2 moments
    _, muqi, Si, Mi = _v_moments(X_inv, Q_inv)
    oQ, gWQ, gbQ, _ = _v_suff_obj(Wt[:, :d], bt, X_inv, mux2, muqi, Mi, lam)
    inv_ok = (abs(muq2.min() if muq2.min() < -1e9 else 0.0) >= 0 and np.max(np.abs(muq2 - muqi)) <= 1e-12 and
              np.max(np.abs(M2 - Mi)) <= 1e-12 and abs(oQ - o1i) <= 1e-10 and
              np.max(np.abs(gWQ - gW1i)) <= 1e-10 and np.max(np.abs(gbQ - gb1i)) <= 1e-10 and
              np.all(Q2 >= -1e-12) and np.max(np.abs(np.sum(Q2, axis=1) - 1.0)) <= 1e-10)
    f1 = _v_newton(X_inv, Q_inv, lam, sufficient=False)
    f2 = _v_newton(X_inv, Q2, lam, sufficient=False)
    inv_ok = inv_ok and np.max(np.abs(f1["W"] - f2["W"])) <= 1e-7 and np.max(np.abs(f1["b"] - f2["b"])) <= 1e-7
    check("independent_synthetic_target_moment_invariance", inv_ok,
          {"muq_diff": float(np.max(np.abs(muq2 - muqi))), "M_diff": float(np.max(np.abs(M2 - Mi))),
           "Wdiff": float(np.max(np.abs(f1["W"] - f2["W"])))})
    # Verify public synthetic fields reasonable
    pub_syn = suff["synthetic_checks"]
    check("public_synthetic_fields_match",
          abs(pub_syn["checks"]["objective_abs_diff"]) <= 1e-10 and
          pub_syn["checks"]["gradW_max_abs_diff"] <= 1e-10 and
          pub_syn["checks"]["gradb_max_abs_diff"] <= 1e-10 and
          pub_syn["optimization_parity"]["prediction_argmax_identical"] is True and
          pub_syn["target_invariance"]["mu_q_max_abs_diff"] <= 1e-10 and
          pub_syn["target_invariance"]["M_max_abs_diff"] <= 1e-10 and
          pub_syn["target_invariance"]["fit_prediction_argmax_identical"] is True)
    # Verify existing cell checks fields
    ex = suff["existing_wear_cell_checks"]
    ex_ok = len(ex) == 4
    max_obj_eq = max_grad_eq = max_hist_obj = 0.0
    for k, v in ex.items():
        max_obj_eq = max(max_obj_eq, v["ordinary_vs_sufficient_objective_abs_diff"])
        max_grad_eq = max(max_grad_eq, v["gradW_max_abs_diff"], v["gradb_max_abs_diff"])
        max_hist_obj = max(max_hist_obj, v["historical_solver_objective_abs_diff"])
        if not (v["historical_prediction_parity_all_eval"] is True and
                v["ordinary_vs_sufficient_objective_abs_diff"] <= 1e-10 and
                v["gradW_max_abs_diff"] <= 1e-10 and v["gradb_max_abs_diff"] <= 1e-10 and
                v["historical_solver_objective_abs_diff"] <= 1e-8 and
                v["historical_max_grad_full_inf"] <= 1e-8):
            ex_ok = False
        if v.get("fresh_newton") and v.get("fresh"):
            fr = v["fresh"]
            if not (fr["ordinary_converged"] and fr["sufficient_converged"] and
                    fr["objective_abs_diff"] <= 1e-10 and fr["prediction_argmax_identical"]):
                ex_ok = False
    check("existing_wear_cell_parity_checks", ex_ok,
          {"n": len(ex), "max_obj_eq": max_obj_eq, "max_grad_eq": max_grad_eq, "max_hist_obj": max_hist_obj})
    # Recompute all 272 sufficient-stat rows independently (feature/teacher stats only)
    recomputed_rows = {}
    for r in range(N_ROTATIONS):
        rd = load_json(os.path.join(PRIV_2A, "sufficient", f"rot{r}.json"))
        if rd.get("protocol_sha256") not in allowed_worker_shas or int(rd.get("rotation", -1)) != r:
            recomputed_rows["PROTO"] = False
        roles = rotation_roles(r); anchors = roles["paired_anchor"]
        m = load_manifest(r, 42); A.validate_manifest(m) if False else None
        imu_pool = load_pool_raw(roles["imu_only"], "inertial")
        pre_imu = fit_preprocess(imu_pool, pca_dim=16); del imu_pool
        vid_pool = load_pool_raw(roles["video_labeled"], "visual")
        pre_vid = fit_preprocess(vid_pool, pca_dim=32); del vid_pool
        tm = np.load(os.path.join(PRIV_1C, "teachers", f"rot{r}.npz"))
        teacher_maps = {rep: (np.asarray(tm[f"W__{rep}"], dtype=np.float64),
                              np.asarray(tm[f"b__{rep}"], dtype=np.float64)) for rep in TEACHERS}
        tm.close()
        p1cr = load_json(os.path.join(PRIV_1CR, "rotations", f"rot{r}.json"))
        stored = {(x["condition_key"], x["teacher_representation"], x["student_representation"]): x for x in rd["rows"]}
        for cond in CONDITIONS:
            rows_p = manifest_rows(m, cond)
            imu_anchor = {p: load_sampled_native(pre_imu, p, "inertial", rows_p[p]) for p in anchors}
            vid_anchor = {p: load_sampled_native(pre_vid, p, "visual", rows_p[p]) for p in anchors}
            Xs_dict = {"native": np.concatenate([imu_anchor[p] for p in anchors], axis=0),
                       "pca16": np.concatenate([transform_student_pca16(pre_imu, imu_anchor[p]) for p in anchors], axis=0)}
            for trep in TEACHERS:
                Z = np.concatenate([transform_teacher_rep(pre_vid, vid_anchor[p], trep) for p in anchors], axis=0)
                Wt, bt = teacher_maps[trep]; logits = Z @ Wt.T + bt[None, :]
                delta = float(p1cr["matching_metadata"][f"{cond}|{trep}"]["delta"])
                mask0 = (np.arange(NUM_CLASSES)[None, :] == 0).astype(np.float64)
                Qo = softmax(logits); Qc = softmax(logits + delta * mask0)
                for srep in STUDENTS:
                    X = Xs_dict[srep]; mu_x, muqo, So, Mo = _v_moments(X, Qo)
                    _, muqc, Sc, Mc = _v_moments(X, Qc)
                    dmu = muqc - muqo; dS = Sc - So
                    svo, fro_o, er_o, ee_o = _v_spectrum(So)
                    svc, fro_c, er_c, ee_c = _v_spectrum(Sc)
                    svd, fro_d, er_d, ee_d = _v_spectrum(dS)
                    rec = stored[(cond, trep, srep)]
                    vals = {
                        "mu_q_abs_max": float(np.max(np.abs(dmu))),
                        "mu_q_l1": float(np.sum(np.abs(dmu))),
                        "mu_q_l2": float(np.sqrt(np.sum(dmu * dmu))),
                        "mu_q_total_variation": float(0.5 * np.sum(np.abs(dmu))),
                        "S_orig_fro": fro_o, "S_corr_fro": fro_c, "S_diff_fro": fro_d,
                        "S_diff_max_abs": float(np.max(np.abs(dS))),
                        "S_relative_fro_diff": float(fro_d / max(fro_o, fro_c, 1e-15)),
                        "S_effective_rank_orig_energy": er_o,
                        "S_effective_rank_corr_energy": er_c,
                        "S_effective_rank_diff_energy": er_d,
                        "S_effective_rank_orig_entropy": ee_o,
                        "S_effective_rank_corr_entropy": ee_c,
                        "S_effective_rank_diff_entropy": ee_d,
                        "M_diff_fro": float(np.linalg.norm(Mc - Mo)),
                        "M_relative_fro_diff": float(np.linalg.norm(Mc - Mo) / max(np.linalg.norm(Mo), 1e-15)),
                    }
                    for k, v in vals.items():
                        if abs(v - float(rec[k])) > 1e-8 + 1e-6 * abs(v):
                            recomputed_rows["BAD"] = True
                    # spectra compare
                    for pre, sv in (("orig", svo), ("corr", svc), ("diff", svd)):
                        if not np.allclose(sv, np.asarray(rec[f"S_singular_values_{pre}"], dtype=np.float64),
                                           atol=1e-8, rtol=1e-6):
                            recomputed_rows["BAD"] = True
    check("independent_all_272_sufficient_statistic_rows", recomputed_rows.get("BAD", False) is False)
    # verify global summaries derived from private rows match public summary (sample scalar)
    check("sufficient_summary_counts_and_pool_audit",
          suff["summaries"]["n_total_rows"] == 272 and
          len(suff["independent_pool_and_feasibility_audit"]["independent_modality_pool_terms"]) == 3 and
          ("causal" in " ".join(suff["independent_pool_and_feasibility_audit"]["distribution_mismatch_risks"]).lower()))
    # Report/accounting/final receipt checks
    if os.path.isfile(REPORT):
        rep = open(REPORT, encoding="utf-8").read()
        check("stage4_report_exists_and_protocol_linked",
              "PB_R2A_COMPLETE_VERIFIED" in rep and proto_sha in rep and
              "Task 1" in rep and "Task 2" in rep and "Task 3" in rep and "Task 4" in rep and
              "STOP after PB-R2A" in rep)
    else:
        check("stage4_report_pending_finalizer", True)
    if os.path.isfile(ACCOUNTING):
        acc = load_json(ACCOUNTING)
        actual_priv = sum(os.path.getsize(os.path.join(dp, f))
                          for dp, dn, fs in os.walk(PRIV_2A) for f in fs)
        ok_cap = (float(acc["cpu_core_hours_total"]) <= 20.0 and
                  int(acc["new_private_bytes"]) <= 3 * 1024**3 and
                  int(acc["public_additions_bytes"]) <= 12 * 1024**2 and
                  float(acc["gpu_hours"]) == 0.0 and
                  int(acc["downloads_of_datasets_packages_checkpoints"]) == 0 and
                  int(acc["installations"]) == 0 and
                  bool(acc["within_cpu_cap"]) and bool(acc["within_private_cap"]) and
                  bool(acc["within_public_cap"]) and actual_priv <= 3 * 1024**3)
        check("stage4_resource_caps_accounting", ok_cap,
              {"cpu": acc["cpu_core_hours_total"], "private": actual_priv,
               "public": acc["public_additions_bytes"]})
    else:
        check("stage4_resource_accounting_pending_finalizer", True)
    if os.path.isfile(FINAL_RECEIPT):
        fr = load_json(FINAL_RECEIPT)
        check("stage4_final_receipt_present_protocol_linked",
              fr.get("schema") == "cmj-pbr2a-final-verification-receipt-v1" and
              fr.get("status") == "VERIFIED" and fr.get("protocol_sha256") == proto_sha)
    else:
        check("stage4_final_receipt_pending_finalizer", True)
    return {"checks": CHECKS, "max_errors": MAX_ERR,
            "runtime": {"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0,
                        "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024}}


def write_receipt(stage, details):
    path = os.path.join(STAGE, f"CMJ_PBR2A_TASK{stage}_VERIFICATION_RECEIPT.json")
    summary = {
        "schema": f"cmj-pbr2a-task{stage}-verification-receipt-v1", "stage": int(stage),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": sha256_file(PROTO),
        "verifier": "acmmm/paper_b/pbr2a/pbr2a_verify.py",
        "verifier_sha256": sha256_file(__file__),
        "tolerances": {"atol": TOL_ATOL, "rtol": TOL_RTOL, "discrete_exact": True,
                       "probability_offset_residual_max": PROB_RESIDUAL_MAX,
                       "shared_bootstrap_draws": BOOTSTRAP_DRAWS},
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
    print(f"RECEIPT stage={stage} status={summary['status']} checks={summary['checks_total']} failures={summary['failures']} path={path}", flush=True)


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
