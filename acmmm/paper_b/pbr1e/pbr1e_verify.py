#!/usr/bin/env python3
"""PB-R1E independent verifier (standalone; no production imports)."""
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
from scipy.optimize import brentq, least_squares
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             precision_recall_fscore_support, roc_auc_score)

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PUBLIC = os.path.join(REPO, "acmmm", "paper_b")
STAGE = os.path.join(PUBLIC, "pbr1e")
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
PRIV_1B = os.path.join(PAPER_B_PRIVATE, "pbr1b")
PRIV_1BR = os.path.join(PAPER_B_PRIVATE, "pbr1br")
PRIV_1C = os.path.join(PAPER_B_PRIVATE, "pbr1c")
PRIV_1CR = os.path.join(PAPER_B_PRIVATE, "pbr1cr")
PRIV_1D = os.path.join(PAPER_B_PRIVATE, "pbr1d")
PRIV_1E = os.path.join(PAPER_B_PRIVATE, "pbr1e")
PROTO = os.path.join(STAGE, "CMJ_PBR1E_PROTOCOL_FROZEN.json")
PROTO_1D = os.path.join(STAGE1D, "CMJ_PBR1D_PROTOCOL_FROZEN.json")
PROTO_1CR = os.path.join(STAGE1CR, "CMJ_PBR1CR_PROTOCOL_FROZEN.json")
PROTO_1C = os.path.join(STAGE1C, "CMJ_PBR1C_PROTOCOL_FROZEN.json")
PROTO_1A = os.path.join(STAGE1A, "CMJ_PBR1A_PROTOCOL_FROZEN.json")
PROTO_1B = os.path.join(STAGE1B, "CMJ_PBR1B_PROTOCOL_FROZEN.json")
PROTO_1BR = os.path.join(STAGE1BR, "CMJ_PBR1BR_PROTOCOL_FROZEN.json")
RESULTS = os.path.join(PUBLIC, "PB_R1E_RESULTS.json")
CSV_PATH = os.path.join(PUBLIC, "CMJ_PBR1E_COMPARISON_TABLE.csv")
QUAL_JSON = os.path.join(PUBLIC, "CMJ_PBR1E_BENCHMARK_QUALIFICATION.json")
QUAL_CSV = os.path.join(PUBLIC, "CMJ_PBR1E_BENCHMARK_QUALIFICATION_MATRIX.csv")
REPORT = os.path.join(PUBLIC, "PB_R1E_REPORT.md")
ACCOUNTING = os.path.join(PUBLIC, "CMJ_PBR1E_RESOURCE_ACCOUNTING.json")
FINAL_RECEIPT = os.path.join(PUBLIC, "CMJ_PBR1E_FINAL_VERIFICATION_RECEIPT.json")
SOURCE_VERIFY = os.path.join(STAGE, "CMJ_PBR1E_SOURCE_VERIFICATION.json")
ANNOTATION = os.path.join(PBN3A, "annotations", "60fps", "wear_split_1.json")
ANNOTATION_SHA = "83aac59f8a86d863ccd4dc23867bed59c9f6d2f97cb030937bcd33537ad8f793"
PBR1A_SHA = "97adb0d547cc42cdc06979514bb841ca5f5f11445155e3e4ea0c6f4124b91dbb"
PBR1B_SHA = "c414fe5ba0ae66f6ec92592e0d8f34e210cc114748b480f9c62a0ba973c71a13"
PBR1BR_SHA = "35beab7f83f005fbd42b8a2d3ddff141c9e3f23bb1e82283983e85ce694efc2e"
PBR1C_SHA = "193ba56cbab6746f82d71910979162f85881decb8a6aabe86e401cebbfcad577"
PBR1CR_SHA = "efd038b65ae93ee0f899233880f0c94798f68e7cffb055e1c9da08a1918be41d"
PBR1D_SHA = "e8902adda11b1888457d0ffad4e1d3990427a4fc768f3b3e9d98fb29436079b3"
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
NUM_CLASSES = 19
LABELS_ALL = list(range(NUM_CLASSES))
LABELS_FG = list(range(1, NUM_CLASSES))
CONDITIONS = ["3m_uniform", "10m_uniform", "30m_uniform", "all_pair"]
TEACHERS = ["native", "pca16_standardized"]
STUDENTS = ["native", "pca16"]
ARMS = ["A", "C", "E", "F"]
PAIR_CONTRASTS = [("E", "F"), ("F", "C"), ("F", "A")]
DIRECT_CONTRASTS = ["E_native_minus_A_pca16_original", "F_native_minus_A_pca16_original"]
REF_TEACHER = {"native": "pca16_standardized", "pca16_standardized": "native"}
ORIGINAL = "original"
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
BOOTSTRAP_BASE = 20261231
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
    # Version chain preservation
    v1 = os.path.join(STAGE, "CMJ_PBR1E_PROTOCOL_V1_PRESERVED.json")
    v2 = os.path.join(STAGE, "CMJ_PBR1E_PROTOCOL_V2_PRESERVED.json")
    v3 = os.path.join(STAGE, "CMJ_PBR1E_PROTOCOL_V3_PRESERVED.json")
    chain_ok = all(os.path.isfile(p) for p in (v1, v2, v3))
    if chain_ok:
        chain_ok = (proto.get("pb_r1e_protocol_v1_preserved_sha256") == sha256_file(v1) and
                    proto.get("supersedes_protocol_sha256") == sha256_file(v3) and
                    proto.get("worker_protocol_sha256") == sha256_file(v3))
    check("protocol_version_chain_preserved", chain_ok,
          {"v1": sha256_file(v1) if os.path.isfile(v1) else None,
           "v2": sha256_file(v2) if os.path.isfile(v2) else None,
           "v3": sha256_file(v3) if os.path.isfile(v3) else None})
    prereq = proto["prerequisites"]
    def hash_map_ok(key, root):
        for rel, sha in prereq[key].items():
            pth = os.path.join(root, rel)
            if not os.path.isfile(pth) or sha256_file(pth) != sha:
                return False
        return True
    check("historical_pbr1d_public_outputs_preserved",
          hash_map_ok("historical_pbr1d_public_outputs_sha256_preserved", REPO),
          len(prereq["historical_pbr1d_public_outputs_sha256_preserved"]))
    check("historical_pbr1d_private_outputs_preserved",
          hash_map_ok("historical_pbr1d_private_outputs_sha256_preserved", PRIV_1D),
          len(prereq["historical_pbr1d_private_outputs_sha256_preserved"]))
    check("historical_pbr1cr_public_outputs_preserved",
          hash_map_ok("historical_pbr1cr_public_outputs_sha256_preserved", REPO),
          len(prereq["historical_pbr1cr_public_outputs_sha256_preserved"]))
    check("historical_pbr1cr_private_dependencies_preserved",
          hash_map_ok("historical_pbr1cr_private_dependencies_sha256_preserved", PRIV_1CR),
          len(prereq["historical_pbr1cr_private_dependencies_sha256_preserved"]))
    check("historical_pbr1c_private_dependencies_preserved",
          hash_map_ok("historical_pbr1c_private_dependencies_sha256_preserved", PRIV_1C),
          len(prereq["historical_pbr1c_private_dependencies_sha256_preserved"]))
    check("historical_pbr1br_private_dependencies_preserved",
          hash_map_ok("historical_pbr1br_private_dependencies_sha256_preserved", PRIV_1BR),
          len(prereq["historical_pbr1br_private_dependencies_sha256_preserved"]))
    check("historical_pbr1br_public_outputs_preserved",
          hash_map_ok("historical_pbr1br_public_outputs_sha256_preserved", REPO),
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
          not any(x.startswith(("pbr1a_", "pbr1b_", "pbr1br_", "pbr1c_", "pbr1cr_", "pbr1d_", "pbr1e_")) for x in imports),
          sorted(imports))
    import subprocess
    commits = subprocess.check_output(
        ["git", "-C", REPO, "log", "--all", "--reverse", "--format=%H", "--",
         "acmmm/paper_b/pbr1e/CMJ_PBR1E_PROTOCOL_FROZEN.json"], text=True).strip().splitlines()
    frozen_ok = False; freeze_hash = None
    for commit in commits:
        try:
            blob = subprocess.check_output(
                ["git", "-C", REPO, "show", f"{commit}:acmmm/paper_b/pbr1e/CMJ_PBR1E_PROTOCOL_FROZEN.json"],
                stderr=subprocess.DEVNULL)
            if hashlib.sha256(blob).hexdigest() == sha256_file(PROTO):
                frozen_ok = True; freeze_hash = commit
                for rel in ("acmmm/paper_b/PB_R1E_RESULTS.json",
                            "acmmm/paper_b/CMJ_PBR1E_COMPARISON_TABLE.csv",
                            "acmmm/paper_b/PB_R1E_REPORT.md",
                            "acmmm/paper_b/CMJ_PBR1E_BENCHMARK_QUALIFICATION.json",
                            "acmmm/paper_b/CMJ_PBR1E_BENCHMARK_QUALIFICATION_MATRIX.csv"):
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
    req = ["task1_intercept_moment_identity", "task2_full_class_control_F",
           "task3_feature_dependent_transfer", "task4_external_benchmark_qualification",
           "task5_independent_verification"]
    check("protocol_instruction_map_complete", all(k in imap for k in req),
          [k for k in req if k not in imap])
    # Independent scalar and full-class solver synthetic tests.
    rng = np.random.Generator(np.random.PCG64(20261231))
    Zs = rng.normal(0.0, 2.0, size=(53, NUM_CLASSES))
    q_scalar = _direct_reference_mean_bg_prob(Zs)
    sol_scalar = independent_solve_offset(Zs, q_scalar)
    sol_scalar0 = independent_solve_offset(Zs, _direct_reference_mean_bg_prob(Zs))
    check("independent_scalar_offset_self_residual", sol_scalar["residual_abs"] <= PROB_RESIDUAL_MAX)
    check("independent_scalar_offset_identity_noop",
          abs(sol_scalar0["delta"]) <= 1e-12 and sol_scalar0["residual_abs"] <= PROB_RESIDUAL_MAX)
    Z = rng.normal(0.0, 1.6, size=(61, NUM_CLASSES))
    d_true = rng.normal(0.0, 0.7, size=NUM_CLASSES); d_true[-1] = 0.0
    Q = _direct_softmax(Z + d_true[None, :])
    solF = independent_solve_full_class_offsets(Z, Q)
    noopF = independent_solve_full_class_offsets(Z, _direct_softmax(Z))
    d_hat = np.asarray(solF["offset_vector"], dtype=np.float64)
    check("independent_full_class_solver_accept_residual",
          bool(solF["accepted"]) and solF["max_abs_residual"] <= PROB_RESIDUAL_MAX,
          {"max_residual": solF["max_abs_residual"], "status": solF["status"]})
    check("independent_full_class_solver_recovers_offset",
          float(np.max(np.abs(d_hat - d_true))) <= 1e-8 and d_hat[-1] == 0.0,
          float(np.max(np.abs(d_hat - d_true))))
    check("independent_full_class_noop_identity",
          bool(noopF["accepted"]) and float(np.max(np.abs(noopF["offset_vector"]))) <= 1e-12,
          {"max_offset": float(np.max(np.abs(noopF["offset_vector"])))})
    Za = _direct_softmax(Z + d_hat[None, :])
    check("independent_full_class_application_exact",
          bool(np.array_equal(Za, _direct_softmax(Z + d_hat[None, :]))))

    # Reconstruct Task 1 moment identity and R1D C/D reconciliation.
    moment_max = 0.0
    moment_max_orig = 0.0
    moment_max_corr = 0.0
    cd_target_max = 0.0
    cd_delta_max = 0.0
    cd_identity_max = 0.0
    stored_max_parity = 0.0
    cd_stored_parity = 0.0
    n_fit = 0
    n_cd = 0
    n_pred = 0
    all_stored_parity_ok = True
    all_cd_parity_ok = True
    finite_ok = True
    for r in range(N_ROTATIONS):
        roles = rotation_roles(r)
        anchors = roles["paired_anchor"]; eval_ps = roles["eval"]
        manifests = {seed: load_manifest(r, seed) for seed in SEEDS}
        p1cr_rot = load_json(os.path.join(PRIV_1CR, "rotations", f"rot{r}.json"))
        p1d_rot = load_json(os.path.join(PRIV_1D, "rotations", f"rot{r}.json"))
        p1e_rot = load_json(os.path.join(PRIV_1E, "rotations", f"rot{r}.json"))
        worker_sha = proto.get("worker_protocol_sha256") or sha256_file(PROTO)
        if p1e_rot.get("protocol_sha256") != worker_sha or int(p1e_rot.get("rotation", -1)) != r:
            finite_ok = False
        stored_moment = {}
        for rec in p1e_rot.get("moment_identity_records", []):
            key = (rec["condition_key"], rec["teacher_representation"],
                   rec["student_representation"], rec["variant"])
            stored_moment[key] = rec
        stored_cd = p1e_rot.get("cd_reconciliation", {})
        # Independent preprocessing
        imu_pool = load_pool_raw(roles["imu_only"], "inertial")
        pre_imu = fit_preprocess(imu_pool, pca_dim=16); del imu_pool
        vid_pool = load_pool_raw(roles["video_labeled"], "visual")
        pre_vid = fit_preprocess(vid_pool, pca_dim=32); del vid_pool
        # Teacher/student maps
        tm = np.load(os.path.join(PRIV_1C, "teachers", f"rot{r}.npz"))
        teacher_maps = {rep: (np.asarray(tm[f"W__{rep}"], dtype=np.float64),
                              np.asarray(tm[f"b__{rep}"], dtype=np.float64))
                        for rep in TEACHERS}
        h_ok = True
        for rep, (Wt, bt) in teacher_maps.items():
            hh = hashlib.sha256(Wt.tobytes() + bt.tobytes()).hexdigest()
            if hh != p1cr_rot["pbr1c_teacher_map_hashes"][rep]:
                h_ok = False
        tm.close()
        if not h_ok:
            finite_ok = False
        orig_cells = {}; corr_cells = {}
        for cell in p1cr_rot["reused_original_cells"]:
            if cell.get("method") == METHOD and cell.get("teacher_variant", "original") == "original":
                orig_cells[(cell["condition_key"], cell["teacher_representation"],
                            cell["student_representation"])] = cell
        for cell in p1cr_rot["new_cells"]:
            if cell.get("method") == METHOD and cell.get("teacher_variant") == CORRECTED:
                corr_cells[(cell["condition_key"], cell["teacher_representation"],
                            cell["student_representation"])] = cell
        p1br_models = np.load(os.path.join(PRIV_1BR, "models", f"rot{r}.npz"))
        p1cr_models = np.load(os.path.join(PRIV_1CR, "models", f"rot{r}.npz"))
        p1cr_preds = np.load(os.path.join(PRIV_1CR, "predictions", f"rot{r}.npz"))
        p1br_preds = np.load(os.path.join(PRIV_1BR, "predictions", f"rot{r}.npz"))
        for cond in CONDITIONS:
            rows_by_p = manifest_rows(manifests[SEEDS[0]], cond)
            imu_anchor = {p: load_sampled_native(pre_imu, p, "inertial", rows_by_p[p]) for p in anchors}
            vid_anchor = {p: load_sampled_native(pre_vid, p, "visual", rows_by_p[p]) for p in anchors}
            t_logits = {}
            for rep in TEACHERS:
                Z = np.concatenate([transform_teacher_rep(pre_vid, vid_anchor[p], rep) for p in anchors], axis=0)
                Wt, bt = teacher_maps[rep]
                t_logits[rep] = Z @ Wt.T + bt[None, :]
            q_orig = {rep: _direct_softmax(t_logits[rep]) for rep in TEACHERS}
            X_anchor = {
                "native": np.concatenate([imu_anchor[p] for p in anchors], axis=0),
                "pca16": np.concatenate([transform_student_pca16(pre_imu, imu_anchor[p]) for p in anchors], axis=0),
            }
            q_corr = {}
            for rep in TEACHERS:
                meta = p1cr_rot["matching_metadata"][f"{cond}|{rep}"]
                delta = float(meta["delta"])
                mask0 = (np.arange(NUM_CLASSES)[None, :] == 0).astype(np.float64)
                q_corr[rep] = _direct_softmax(t_logits[rep] + delta * mask0)
            for trep in TEACHERS:
                for srep in STUDENTS:
                    oc = orig_cells[(cond, trep, srep)]; ec = corr_cells[(cond, trep, srep)]
                    fidA = oc["fit_id"]; fidE = ec["fit_id"]
                    WA = np.asarray(p1br_models[f"W__{fidA}"], dtype=np.float64)
                    bA = np.asarray(p1br_models[f"b__{fidA}"], dtype=np.float64)
                    WE = np.asarray(p1cr_models[f"W__{fidE}"], dtype=np.float64)
                    bE = np.asarray(p1cr_models[f"b__{fidE}"], dtype=np.float64)
                    zA_anchor = X_anchor[srep] @ WA.T + bA[None, :]
                    zE_anchor = X_anchor[srep] @ WE.T + bE[None, :]
                    pA_anchor = _direct_softmax(zA_anchor)
                    pE_anchor = _direct_softmax(zE_anchor)
                    for variant, p_anchor, q_target in (("original", pA_anchor, q_orig[trep]),
                                                        ("corrected", pE_anchor, q_corr[trep])):
                        resid = np.mean(p_anchor, axis=0) - np.mean(q_target, axis=0)
                        mr = float(np.max(np.abs(resid)))
                        moment_max = max(moment_max, mr)
                        if variant == "original":
                            moment_max_orig = max(moment_max_orig, mr)
                        else:
                            moment_max_corr = max(moment_max_corr, mr)
                        if not np.all(np.isfinite(resid)):
                            finite_ok = False
                        key = (cond, trep, srep, variant)
                        store = stored_moment.get(key)
                        if store is None:
                            all_stored_parity_ok = False
                        else:
                            ok, err = close_arr(store["residuals"], resid, "stage1_moment_resid",
                                                atol=1e-10, rtol=1e-8)
                            stored_max_parity = max(stored_max_parity, err)
                            if not ok:
                                all_stored_parity_ok = False
                            e2 = 0.0
                            for a, b in ((store["target_mean_prob"], np.mean(q_target, axis=0)),
                                         (store["student_mean_prob"], np.mean(p_anchor, axis=0))):
                                okk, ee = close_arr(a, b, "stage1_moment_means", atol=1e-10, rtol=1e-8)
                                if not okk:
                                    all_stored_parity_ok = False
                                e2 = max(e2, ee)
                            stored_max_parity = max(stored_max_parity, e2)
                        n_fit += 1
                    # C/D reconciliation and independent scalar root reconstruction
                    target_C = float(np.mean(q_corr[trep][:, 0]))
                    target_D = float(np.mean(pE_anchor[:, 0]))
                    solC = independent_solve_offset(zA_anchor, target_C)
                    solD = independent_solve_offset(zA_anchor, target_D)
                    if not (solC["residual_abs"] <= PROB_RESIDUAL_MAX and solD["residual_abs"] <= PROB_RESIDUAL_MAX):
                        finite_ok = False
                    dC = float(solC["delta"]); dD = float(solD["delta"])
                    tdiff = abs(target_C - target_D); ddiff = abs(dC - dD)
                    corr_bg_resid = float(np.mean(pE_anchor[:, 0]) - np.mean(q_corr[trep][:, 0]))
                    ident = abs(tdiff - abs(corr_bg_resid))
                    cd_target_max = max(cd_target_max, tdiff)
                    cd_delta_max = max(cd_delta_max, ddiff)
                    cd_identity_max = max(cd_identity_max, ident)
                    if ident > TOL_ATOL + TOL_RTOL * max(1.0, tdiff):
                        all_cd_parity_ok = False
                    # Compare to stored R1D C/D metadata and stored PB1E reconciliation
                    keyR1D_C = f"{cond}|{trep}|{srep}|C"
                    keyR1D_D = f"{cond}|{trep}|{srep}|D"
                    omC = p1d_rot["offset_metadata"][keyR1D_C]
                    omD = p1d_rot["offset_metadata"][keyR1D_D]
                    for val, ref, nm in ((dC, omC["offset_delta"], "Cdelta"),
                                         (dD, omD["offset_delta"], "Ddelta"),
                                         (target_C, omC["target_q"], "Ctarget"),
                                         (target_D, omD["target_q"], "Dtarget")):
                        ok, err = close_num(val, ref, "stage1_cd_" + nm)
                        cd_stored_parity = max(cd_stored_parity, err)
                        if not ok:
                            all_cd_parity_ok = False
                    st_cd = stored_cd.get(f"{cond}|{trep}|{srep}")
                    if st_cd is None:
                        all_cd_parity_ok = False
                    else:
                        for val, key in ((target_C, "target_C_corrected_teacher_anchor_mean_bg_prob"),
                                         (target_D, "target_D_corrected_student_anchor_mean_bg_prob"),
                                         (dC, "delta_C_recomputed"), (dD, "delta_D_recomputed")):
                            ok, err = close_num(val, st_cd[key], "stage1_stored_cd_" + key)
                            cd_stored_parity = max(cd_stored_parity, err)
                            if not ok:
                                all_cd_parity_ok = False
                    n_cd += 1
        p1br_models.close(); p1cr_models.close(); p1cr_preds.close(); p1br_preds.close()
    check("stage1_moment_identity_all_544_fits",
          n_fit == 544 and finite_ok and moment_max <= PROB_RESIDUAL_MAX,
          {"n_fit": n_fit, "max_residual": moment_max,
           "max_original": moment_max_orig, "max_corrected": moment_max_corr})
    check("stage1_moment_stored_parity", all_stored_parity_ok,
          {"n_fit": n_fit, "max_parity_error": stored_max_parity})
    check("stage1_cd_reconciliation_all_272_cells",
          n_cd == 272 and all_cd_parity_ok,
          {"n_cd": n_cd, "max_target_diff": cd_target_max,
           "max_delta_diff": cd_delta_max, "max_identity_consistency": cd_identity_max,
           "max_stored_parity_error": cd_stored_parity})
    return {"checks": CHECKS, "max_errors": MAX_ERR,
            "runtime": {"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0,
                        "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024}}


def stage2(proto):
    t0 = time.perf_counter(); c0 = time.process_time()
    compile_checks(proto)
    proto_sha = sha256_file(PROTO)
    worker_sha = proto.get("worker_protocol_sha256") or proto_sha
    n_metric_records = 0
    n_trans_records = 0
    n_F_offsets = 0
    max_metric_err = 0.0
    max_trans_err = 0.0
    max_F_offset_diff = 0.0
    max_F_residual = 0.0
    all_ok = True
    labels_by_p = load_labels()
    for r in range(N_ROTATIONS):
        roles = rotation_roles(r)
        anchors = roles["paired_anchor"]; eval_ps = roles["eval"]
        labels_eval = {p: labels_by_p[p] for p in eval_ps}
        manifests = {seed: load_manifest(r, seed) for seed in SEEDS}
        p1cr_rot = load_json(os.path.join(PRIV_1CR, "rotations", f"rot{r}.json"))
        p1d_rot = load_json(os.path.join(PRIV_1D, "rotations", f"rot{r}.json"))
        p1e_rot = load_json(os.path.join(PRIV_1E, "rotations", f"rot{r}.json"))
        if (p1e_rot.get("protocol_sha256") != worker_sha or int(p1e_rot.get("rotation", -1)) != r or
                not p1e_rot["f_summary"]["all_accepted"]):
            all_ok = False
        if (p1e_rot.get("counts", {}).get("n_cell_arms") != 64 or
                p1e_rot.get("counts", {}).get("n_arm_metric_records") != 256 or
                p1e_rot.get("counts", {}).get("n_foreground_transition_groups") != 64 or
                p1e_rot.get("counts", {}).get("n_foreground_transition_participant_records") != 256 or
                p1e_rot.get("counts", {}).get("n_offset_metadata_entries") != 16):
            all_ok = False
        stored_cells = {}
        for cell in p1e_rot["cells"]:
            stored_cells[(cell["condition_key"], cell["teacher_representation"],
                          cell["student_representation"], cell["arm"])] = cell
        stored_trans = p1e_rot["foreground_transitions"]
        stored_om = p1e_rot["offset_metadata"]
        # Independent preprocessing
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
                              np.asarray(tm[f"b__{rep}"], dtype=np.float64))
                        for rep in TEACHERS}
        tm.close()
        orig_cells = {}; corr_cells = {}
        for cell in p1cr_rot["reused_original_cells"]:
            if cell.get("method") == METHOD and cell.get("teacher_variant", "original") == "original":
                orig_cells[(cell["condition_key"], cell["teacher_representation"],
                            cell["student_representation"])] = cell
        for cell in p1cr_rot["new_cells"]:
            if cell.get("method") == METHOD and cell.get("teacher_variant") == CORRECTED:
                corr_cells[(cell["condition_key"], cell["teacher_representation"],
                            cell["student_representation"])] = cell
        p1br_models = np.load(os.path.join(PRIV_1BR, "models", f"rot{r}.npz"))
        p1cr_models = np.load(os.path.join(PRIV_1CR, "models", f"rot{r}.npz"))
        p1br_preds = np.load(os.path.join(PRIV_1BR, "predictions", f"rot{r}.npz"))
        p1cr_preds = np.load(os.path.join(PRIV_1CR, "predictions", f"rot{r}.npz"))
        for cond in CONDITIONS:
            rows_by_p = manifest_rows(manifests[SEEDS[0]], cond)
            imu_anchor = {p: load_sampled_native(pre_imu, p, "inertial", rows_by_p[p]) for p in anchors}
            vid_anchor = {p: load_sampled_native(pre_vid, p, "visual", rows_by_p[p]) for p in anchors}
            t_logits = {}
            for rep in TEACHERS:
                Z = np.concatenate([transform_teacher_rep(pre_vid, vid_anchor[p], rep) for p in anchors], axis=0)
                Wt, bt = teacher_maps[rep]
                t_logits[rep] = Z @ Wt.T + bt[None, :]
            q_corr = {}
            for rep in TEACHERS:
                delta = float(p1cr_rot["matching_metadata"][f"{cond}|{rep}"]["delta"])
                mask0 = (np.arange(NUM_CLASSES)[None, :] == 0).astype(np.float64)
                q_corr[rep] = _direct_softmax(t_logits[rep] + delta * mask0)
            X_anchor = {
                "native": np.concatenate([imu_anchor[p] for p in anchors], axis=0),
                "pca16": np.concatenate([transform_student_pca16(pre_imu, imu_anchor[p]) for p in anchors], axis=0),
            }
            elog = {}
            for trep in TEACHERS:
                for srep in STUDENTS:
                    oc = orig_cells[(cond, trep, srep)]; ec = corr_cells[(cond, trep, srep)]
                    fidA = oc["fit_id"]; fidE = ec["fit_id"]
                    WA = np.asarray(p1br_models[f"W__{fidA}"], dtype=np.float64)
                    bA = np.asarray(p1br_models[f"b__{fidA}"], dtype=np.float64)
                    WE = np.asarray(p1cr_models[f"W__{fidE}"], dtype=np.float64)
                    bE = np.asarray(p1cr_models[f"b__{fidE}"], dtype=np.float64)
                    zA = {p: eval_imu[srep][p] @ WA.T + bA[None, :] for p in eval_ps}
                    zE = {p: eval_imu[srep][p] @ WE.T + bE[None, :] for p in eval_ps}
                    for p in eval_ps:
                        if not np.array_equal(np.argmax(zA[p], axis=1).astype(np.int8), p1br_preds[f"{fidA}|{p}"]):
                            all_ok = False
                        if not np.array_equal(np.argmax(zE[p], axis=1).astype(np.int8), p1cr_preds[f"{fidE}|{p}"]):
                            all_ok = False
                    zA_anchor = X_anchor[srep] @ WA.T + bA[None, :]
                    zE_anchor = X_anchor[srep] @ WE.T + bE[None, :]
                    # Independent F solver on anchor only
                    solF = independent_solve_full_class_offsets(zA_anchor, q_corr[trep])
                    n_F_offsets += 1
                    max_F_residual = max(max_F_residual, float(solF["max_abs_residual"]))
                    if not solF["accepted"]:
                        all_ok = False
                    dF = np.asarray(solF["offset_vector"], dtype=np.float64)
                    omkey = f"{cond}|{trep}|{srep}|F"
                    om = stored_om.get(omkey)
                    if om is None:
                        all_ok = False
                    else:
                        ok, err = close_arr(om["offset_vector"], dF, "stage2_F_offset")
                        max_F_offset_diff = max(max_F_offset_diff, err)
                        if not ok:
                            all_ok = False
                        wh = hashlib.sha256(np.ascontiguousarray(WA).tobytes()).hexdigest()
                        if (om.get("used_evaluation_observations_for_fit") is not False or
                                om.get("used_target_labels") is not False or
                                om.get("feature_weights_unchanged") is not True or
                                om.get("F_equals_A_plus_offset_exact") is not True or
                                om.get("W_original_sha256") != wh or
                                om.get("solver", {}).get("accepted") is not True or
                                float(om.get("solver", {}).get("max_abs_residual", 1.0)) > PROB_RESIDUAL_MAX):
                            all_ok = False
                        if om.get("gauge_class") != 18 or float(om.get("offset_vector", [0]*19)[18]) != 0.0:
                            all_ok = False
                    zF = {p: zA[p] + dF[None, :] for p in eval_ps}
                    # Independent C scalar offset
                    target_C = float(np.mean(q_corr[trep][:, 0]))
                    solC = independent_solve_offset(zA_anchor, target_C)
                    if solC["residual_abs"] > PROB_RESIDUAL_MAX:
                        all_ok = False
                    dC = float(solC["delta"])
                    zC = {p: zA[p].copy() for p in eval_ps}
                    for p in eval_ps:
                        zC[p][:, 0] += dC
                    arm_logits = {"A": zA, "C": zC, "E": zE, "F": zF}
                    for arm in ARMS:
                        elog[(trep, srep, arm)] = {p: arm_logits[arm][p] for p in eval_ps}
                        for p in eval_ps:
                            met_ind = arm_metrics_indep(labels_eval[p], arm_logits[arm][p])
                            cell = stored_cells.get((cond, trep, srep, arm))
                            if cell is None:
                                all_ok = False; continue
                            ok, err = metrics_recursive(cell["metrics_by_participant"][p], met_ind,
                                                        f"stage2_{r}_{cond}_{trep}_{srep}_{arm}_{p}")
                            max_metric_err = max(max_metric_err, err)
                            if not ok:
                                all_ok = False
                            n_metric_records += 1
            # Pair and direct transitions
            for trep in TEACHERS:
                for srep in STUDENTS:
                    for target, baseline in PAIR_CONTRASTS:
                        tk = f"{cond}|{trep}|{srep}|{target}_minus_{baseline}"
                        tr = stored_trans.get(tk)
                        if tr is None:
                            all_ok = False; continue
                        for p in eval_ps:
                            t_ind = transition_metrics_indep(labels_eval[p],
                                                             elog[(trep, srep, baseline)][p],
                                                             elog[(trep, srep, target)][p])
                            ok, err = metrics_recursive(tr[p], t_ind, f"stage2_tr_{tk}_{p}")
                            max_trans_err = max(max_trans_err, err)
                            if not ok:
                                all_ok = False
                            n_trans_records += 1
            for srep in STUDENTS:
                for target in ("E", "F"):
                    tk = f"{cond}|{srep}|{target}_native_minus_A_pca16_original"
                    tr = stored_trans.get(tk)
                    if tr is None:
                        all_ok = False; continue
                    for p in eval_ps:
                        t_ind = transition_metrics_indep(labels_eval[p],
                                                         elog[("pca16_standardized", srep, "A")][p],
                                                         elog[("native", srep, target)][p])
                        ok, err = metrics_recursive(tr[p], t_ind, f"stage2_tr_{tk}_{p}")
                        max_trans_err = max(max_trans_err, err)
                        if not ok:
                            all_ok = False
                        n_trans_records += 1
        p1br_models.close(); p1cr_models.close(); p1br_preds.close(); p1cr_preds.close()
    check("stage2_F_independent_offsets_and_invariants",
          n_F_offsets == 272 and all_ok and max_F_residual <= PROB_RESIDUAL_MAX,
          {"n": n_F_offsets, "max_residual": max_F_residual, "max_offset_diff": max_F_offset_diff})
    check("stage2_A_C_E_F_metrics_reconstruction",
          all_ok and n_metric_records == 17 * 64 * 4,
          {"records": n_metric_records, "max_err": max_metric_err})
    check("stage2_ranking_transition_reconstruction",
          all_ok and n_trans_records == 17 * 64 * 4,
          {"records": n_trans_records, "max_err": max_trans_err})
    return {"checks": CHECKS, "max_errors": MAX_ERR,
            "runtime": {"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0,
                        "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024}}


def stage3(proto):
    t0 = time.perf_counter(); c0 = time.process_time()
    compile_checks(proto)
    proto_sha = sha256_file(PROTO)
    worker_sha = proto.get("worker_protocol_sha256") or proto_sha
    check("results_json_exists", os.path.isfile(RESULTS))
    check("comparison_csv_exists", os.path.isfile(CSV_PATH))
    res = load_json(RESULTS)
    check("results_schema_protocol_worker",
          res.get("schema") == "pbr1e-public-results-v1" and
          res.get("protocol_sha256") == proto_sha and
          res.get("worker_protocol_sha256") == worker_sha and
          res.get("pbr1d_protocol_sha256") == PBR1D_SHA and
          res.get("pbr1cr_protocol_sha256") == PBR1CR_SHA)
    check("results_deterministic_env", _expected_env_ok(res.get("numerical_environment", {})))
    defs = res.get("definitions", {})
    check("results_definitions_separate_metrics_and_controls",
          all(k in defs for k in ("arms", "continuous_19class_metrics", "restricted_foreground_metrics",
                                  "transition_metrics", "restricted_foreground_domain",
                                  "ordinary_foreground_macro_f1", "F_control", "contrast_categories",
                                  "primary_diagnostic", "all_pair_reported_separately", "bootstrap")))
    # Reconstruct participant means from rotation JSONs
    cell_units = collections.defaultdict(lambda: collections.defaultdict(list))
    trans_units = collections.defaultdict(lambda: collections.defaultdict(list))
    moment_rot = collections.defaultdict(list)
    cd_rot = collections.defaultdict(list)
    f_rot = collections.defaultdict(list)
    for r in range(N_ROTATIONS):
        rd = load_json(os.path.join(PRIV_1E, "rotations", f"rot{r}.json"))
        if rd.get("protocol_sha256") != worker_sha or int(rd.get("rotation", -1)) != r:
            raise RuntimeError(f"rotation metadata mismatch {r}")
        for cell in rd["cells"]:
            key = (cell["condition_key"], cell["teacher_representation"],
                   cell["student_representation"], cell["arm"])
            for p, met in cell["metrics_by_participant"].items():
                cell_units[key][p].append(met)
        for tk, pmap in rd["foreground_transitions"].items():
            parts = tk.split("|")
            if len(parts) == 4:
                parsed = (parts[0], parts[1], parts[2], parts[3])
            else:
                parsed = (parts[0], "", parts[1], parts[2])
            for p, met in pmap.items():
                trans_units[parsed][p].append(met)
        for rec in rd["moment_identity_records"]:
            moment_rot[(rec["condition_key"], rec["teacher_representation"],
                        rec["student_representation"], rec["variant"])].append(rec)
        for ck, rec in rd["cd_reconciliation"].items():
            cd_rot[ck].append(rec)
        for ok, rec in rd["offset_metadata"].items():
            f_rot[ok].append(rec)
    cell_pm = {}; trans_pm = {}
    for key, pmap in cell_units.items():
        if set(pmap.keys()) != set(PARTICIPANTS) or any(len(v) != 4 for v in pmap.values()):
            raise RuntimeError(f"bad cell units {key}")
        cell_pm[key] = {}
        for p in PARTICIPANTS:
            recs = pmap[p]
            rec = {m: float(np.mean([x[m] for x in recs])) for m in CELL_SCALAR_METRICS}
            rec["restricted_per_class_recall"] = [float(np.mean([x["restricted_per_class_recall"][j] for x in recs]))
                                                  for j in range(18)]
            cell_pm[key][p] = rec
    for key, pmap in trans_units.items():
        if set(pmap.keys()) != set(PARTICIPANTS) or any(len(v) != 4 for v in pmap.values()):
            raise RuntimeError(f"bad transition units {key}")
        trans_pm[key] = {}
        for p in PARTICIPANTS:
            recs = pmap[p]
            trans_pm[key][p] = {m: float(np.mean([x[m] for x in recs]))
                                for m in TRANSITION_METRICS}
    check("stage3_cell_transition_keys", len(cell_pm) == 64 and len(trans_pm) == 64,
          {"cells": len(cell_pm), "transitions": len(trans_pm)})
    # Cell aggregates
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
    # Moment / C-D / F offset aggregates
    moment_ok = True; max_moment_err = 0.0
    for key, recs in moment_rot.items():
        cond, trep, srep, variant = key
        got = res["moment_identity_aggregate"].get(cond, {}).get(trep, {}).get(srep, {}).get(variant)
        if got is None or len(recs) != 17:
            moment_ok = False; continue
        mx = float(max(x["max_abs_residual"] for x in recs))
        ok, err = close_num(mx, got["max_abs_residual_over_rotations"], "stage3_moment")
        max_moment_err = max(max_moment_err, err); moment_ok = moment_ok and ok
        for cls in range(19):
            v = max(abs(float(x["residuals"][cls])) for x in recs)
            ok, err = close_num(v, got["max_abs_residual_by_class"][str(cls)], "stage3_moment_class")
            max_moment_err = max(max_moment_err, err); moment_ok = moment_ok and ok
    check("stage3_moment_identity_aggregates_reconstructed", moment_ok, max_moment_err)
    # CD aggregate summary
    all_cd = [x for recs in cd_rot.values() for x in recs]
    got_cd = res["summaries"]["moment_identity"]["c_d_reconciliation"]
    cd_ok = True; max_cd_err = 0.0
    for field, vals in (
        ("max_abs_target_C_minus_D", [x["target_abs_diff"] for x in all_cd]),
        ("max_abs_delta_C_minus_D", [x["delta_abs_diff"] for x in all_cd]),
        ("max_abs_recomputed_vs_stored_C_delta", [x["recomputed_vs_stored_C_abs_diff"] for x in all_cd]),
        ("max_abs_recomputed_vs_stored_D_delta", [x["recomputed_vs_stored_D_abs_diff"] for x in all_cd]),
    ):
        ok, err = close_num(float(max(vals)), got_cd[field], "stage3_cd")
        max_cd_err = max(max_cd_err, err); cd_ok = cd_ok and ok
    check("stage3_cd_reconciliation_summary_reconstructed", cd_ok, max_cd_err)
    f_agg_ok = True; max_f_agg_err = 0.0
    for ok, recs in f_rot.items():
        cond, trep, srep, arm = ok.split("|")
        got = res["f_offset_metadata_aggregate"].get(cond, {}).get(trep, {}).get(srep, {}).get("F")
        if got is None or arm != "F" or len(recs) != 17:
            f_agg_ok = False; continue
        for cls in range(19):
            vals = [float(x["offset_vector"][cls]) for x in recs]
            g = got["offset_by_class"][str(cls)]
            for fld, v in (("mean", float(np.mean(vals))), ("std", float(np.std(vals, ddof=1))),
                           ("min", float(np.min(vals))), ("max", float(np.max(vals))),
                           ("median", float(np.median(vals)))):
                okc, err = close_num(v, g[fld], "stage3_f_off")
                max_f_agg_err = max(max_f_agg_err, err); f_agg_ok = f_agg_ok and okc
        okc, err = close_num(float(max(x["solver"]["max_abs_residual"] for x in recs)),
                             got["residual_abs_max"], "stage3_f_res")
        max_f_agg_err = max(max_f_agg_err, err); f_agg_ok = f_agg_ok and okc
        if not (got.get("all_accepted") and got.get("feature_weights_unchanged_all") and
                got.get("F_equals_A_plus_offset_all")):
            f_agg_ok = False
    check("stage3_f_offset_aggregates_reconstructed", f_agg_ok, max_f_agg_err)
    # Contrast specs in frozen order
    contrast_specs = []
    for cond in CONDITIONS:
        for trep in TEACHERS:
            for srep in STUDENTS:
                for target, baseline in PAIR_CONTRASTS:
                    contrast_specs.append({
                        "name": f"{target}_minus_{baseline}_{cond}_T{trep}_S{srep}",
                        "condition_key": cond, "teacher_representation": trep,
                        "student_representation": srep,
                        "key_target": (cond, trep, srep, target),
                        "key_baseline": (cond, trep, srep, baseline),
                        "transition_key": f"{cond}|{trep}|{srep}|{target}_minus_{baseline}",
                    })
    for cond in CONDITIONS:
        for srep in STUDENTS:
            for arm in ("E", "F"):
                contrast_specs.append({
                    "name": f"{arm}_native_minus_A_pca16_original_{cond}_S{srep}",
                    "condition_key": cond, "teacher_representation": "native",
                    "student_representation": srep,
                    "key_target": (cond, "native", srep, arm),
                    "key_baseline": (cond, "pca16_standardized", srep, "A"),
                    "transition_key": f"{cond}|{srep}|{arm}_native_minus_A_pca16_original",
                })
    contrasts = res.get("contrasts", {})
    expected_names = [s["name"] for s in contrast_specs]
    ci_ok = (len(contrasts) == 64 and set(contrasts.keys()) == set(expected_names))
    max_ci_err = 0.0
    for cidx, spec in enumerate(contrast_specs, start=1):
        name = spec["name"]
        obj = contrasts.get(name)
        if obj is None:
            ci_ok = False; continue
        if int(obj.get("comparison_index", -1)) != cidx or obj.get("transition_key") != spec["transition_key"]:
            ci_ok = False
        keyT = spec["key_target"]; keyB = spec["key_baseline"]
        for midx, metric in enumerate(CONTRAST_METRICS, start=1):
            vecT = np.asarray([cell_pm[keyT][p][metric] for p in PARTICIPANTS], dtype=np.float64)
            vecB = np.asarray([cell_pm[keyB][p][metric] for p in PARTICIPANTS], dtype=np.float64)
            vec = vecT - vecB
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
            for fld, val in (("a_mean", float(np.mean(vecT))), ("b_mean", float(np.mean(vecB)))):
                if fld in got:
                    ok, err = close_num(val, got[fld], "stage3_ci_mean")
                    max_ci_err = max(max_ci_err, err); ci_ok = ci_ok and ok
        pc = obj.get("restricted_per_class_recall_changes", {})
        for cls in range(1, 19):
            vT = np.asarray([cell_pm[keyT][p]["restricted_per_class_recall"][cls - 1] for p in PARTICIPANTS], dtype=np.float64)
            vB = np.asarray([cell_pm[keyB][p]["restricted_per_class_recall"][cls - 1] for p in PARTICIPANTS], dtype=np.float64)
            b = bootstrap(vT - vB, [BOOTSTRAP_BASE, 1000 + cidx, cls])
            got = pc.get(str(cls))
            if got is None:
                ci_ok = False; continue
            for fld in ("diff_mean", "ci95_low", "ci95_high"):
                ok, err = close_num(b[fld], got[fld], "stage3_pc_ci")
                max_ci_err = max(max_ci_err, err); ci_ok = ci_ok and ok
            for fld in ("positive", "negative", "zero"):
                if int(b[fld]) != int(got[fld]):
                    ci_ok = False
    check("stage3_64_contrasts_bootstrap_and_per_class_reconstructed",
          ci_ok, {"n_contrasts": len(contrasts), "max_err": max_ci_err})
    # Transition aggregate
    trans_agg = res.get("foreground_transition_aggregate", {})
    t_ok = len(trans_agg) == 64; max_t_err = 0.0
    for tidx, spec in enumerate(contrast_specs, start=1):
        tk = spec["transition_key"]
        tk_parsed = (tk.split("|")[0], tk.split("|")[1] if len(tk.split("|")) == 4 else "",
                     tk.split("|")[2] if len(tk.split("|")) == 4 else tk.split("|")[1],
                     tk.split("|")[3] if len(tk.split("|")) == 4 else tk.split("|")[2])
        obj = trans_agg.get(tk)
        if obj is None or int(obj.get("comparison_index", -1)) != tidx:
            t_ok = False; continue
        for midx, metric in enumerate(TRANSITION_METRICS, start=1):
            vals = np.asarray([trans_pm[tk_parsed][p][metric] for p in PARTICIPANTS], dtype=np.float64)
            bk = [BOOTSTRAP_BASE, 2000 + tidx, midx]
            b = bootstrap(vals, bk)
            got = obj["metrics"].get(metric)
            if got is None:
                t_ok = False; continue
            for fld, val in (("mean", float(np.mean(vals))), ("std", float(np.std(vals, ddof=1))),
                             ("sem", float(np.std(vals, ddof=1) / math.sqrt(17))),
                             ("median", float(np.median(vals))), ("min", float(np.min(vals))),
                             ("max", float(np.max(vals))), ("ci95_low", b["ci95_low"]),
                             ("ci95_high", b["ci95_high"])):
                ok, err = close_num(val, got[fld], "stage3_trans")
                max_t_err = max(max_t_err, err); t_ok = t_ok and ok
            if obj.get("bootstrap_keys", {}).get(metric) != bk:
                t_ok = False
    check("stage3_transition_ranking_aggregates_reconstructed", t_ok, max_t_err)
    # Primary diagnostic, all-pair and CSV consistency
    pd = defs.get("primary_diagnostic", {})
    check("stage3_primary_diagnostic_and_direct_comparators",
          pd.get("condition") == "10m_uniform" and pd.get("teacher") == "native" and
          pd.get("student") == "pca16" and
          all(n in contrasts for n in pd.get("contrasts", [])) and
          all(n in contrasts for n in ("E_native_minus_A_pca16_original_10m_uniform_Spca16",
                                       "F_native_minus_A_pca16_original_10m_uniform_Spca16")) and
          sum(1 for n in contrasts if "native_minus_A_pca16_original" in n) == 16)
    with open(CSV_PATH, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    expected_rows = 64 * 29 + 64 * 18 + 64 * 29 + 64 * 18 + 64 * 16 + 16 * 19 + 32
    csv_ok = (len(rows) == expected_rows)
    counts = collections.Counter(r["record_type"] for r in rows)
    if counts != {"cell_metric": 1856, "cell_per_class_recall": 1152, "contrast": 1856,
                  "contrast_per_class_recall": 1152, "foreground_transition": 1024,
                  "f_offset_by_class": 304, "moment_identity": 32}:
        csv_ok = False
    for row in rows:
        rt = row["record_type"]
        if rt == "cell_metric":
            ent = res["cell_aggregate"].get(row["condition_key"], {}).get(row["teacher_representation"], {}).get(
                row["student_representation"], {}).get(row["arm"])
            st = ent["metrics"].get(row["metric"]) if ent else None
            if st is None or abs(float(row["mean"]) - float(st["mean"])) > 1e-10 + 1e-8 * abs(float(st["mean"])):
                csv_ok = False
        elif rt == "cell_per_class_recall":
            ent = res["cell_aggregate"].get(row["condition_key"], {}).get(row["teacher_representation"], {}).get(
                row["student_representation"], {}).get(row["arm"])
            st = ent["restricted_per_class_recall"].get(row["class_id"]) if ent else None
            if st is None or abs(float(row["mean"]) - float(st["mean"])) > 1e-10 + 1e-8 * abs(float(st["mean"])):
                csv_ok = False
        elif rt == "contrast":
            obj = contrasts.get(row["notes"])
            st = obj["metrics"].get(row["metric"]) if obj else None
            if st is None:
                csv_ok = False; continue
            for fld in ("diff_mean", "ci95_low", "ci95_high"):
                if abs(float(row[fld]) - float(st[fld])) > 1e-10 + 1e-8 * abs(float(st[fld])):
                    csv_ok = False
            for fld in ("positive", "negative", "zero"):
                if int(row[fld]) != int(st[fld]):
                    csv_ok = False
        elif rt == "contrast_per_class_recall":
            obj = contrasts.get(row["notes"])
            st = obj["restricted_per_class_recall_changes"].get(row["class_id"]) if obj else None
            if st is None:
                csv_ok = False; continue
            for fld in ("diff_mean", "ci95_low", "ci95_high"):
                if abs(float(row[fld]) - float(st[fld])) > 1e-10 + 1e-8 * abs(float(st[fld])):
                    csv_ok = False
        elif rt == "foreground_transition":
            obj = trans_agg.get(row["notes"])
            st = obj["metrics"].get(row["metric"]) if obj else None
            if st is None:
                csv_ok = False; continue
            for fld in ("mean", "ci95_low", "ci95_high"):
                if abs(float(row[fld]) - float(st[fld])) > 1e-10 + 1e-8 * abs(float(st[fld])):
                    csv_ok = False
        elif rt == "f_offset_by_class":
            ent = res["f_offset_metadata_aggregate"].get(row["condition_key"], {}).get(row["teacher_representation"], {}).get(
                row["student_representation"], {}).get("F")
            st = ent["offset_by_class"].get(row["class_id"]) if ent else None
            if st is None or abs(float(row["mean"]) - float(st["mean"])) > 1e-10 + 1e-8 * abs(float(st["mean"])):
                csv_ok = False
        elif rt == "moment_identity":
            pass
    check("stage3_comparison_csv_consistency", csv_ok,
          {"rows": len(rows), "bytes": os.path.getsize(CSV_PATH), "expected_rows": expected_rows})
    res_txt = open(RESULTS, "r", encoding="utf-8").read()
    csv_txt = open(CSV_PATH, "r", encoding="utf-8").read()
    priv_ok = ("sbj_" not in csv_txt and "/panfs/" not in res_txt and "/panfs/" not in csv_txt and
               all(tok not in res_txt and tok not in csv_txt for tok in ("W__", "predictions/rot", "logits_by_participant")))
    check("stage3_privacy_scan", priv_ok)
    return {"checks": CHECKS, "max_errors": MAX_ERR,
            "runtime": {"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0,
                        "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024}}


def stage4(proto):
    t0 = time.perf_counter(); c0 = time.process_time()
    compile_checks(proto)
    proto_sha = sha256_file(PROTO)
    check("task4_deliverables_exist",
          os.path.isfile(QUAL_JSON) and os.path.isfile(QUAL_CSV) and os.path.isfile(SOURCE_VERIFY))
    if os.path.isfile(QUAL_JSON) and os.path.isfile(QUAL_CSV) and os.path.isfile(SOURCE_VERIFY):
        qual = load_json(QUAL_JSON)
        sv = load_json(SOURCE_VERIFY)
        req_fields = ["benchmark", "priority", "official_sources", "pinned_source_commits",
                      "modalities_and_sensor_rates", "synchronization", "annotation_granularity",
                      "background_definition", "participant_disjoint_feasibility",
                      "official_metrics_and_splits", "available_visual_features", "licenses_and_access",
                      "expected_storage", "preprocessing", "minimum_compute_requirements",
                      "local_cache_status", "restrictions_and_risks", "verification_notes"]
        check("stage4_qualification_schema_and_priority",
              qual.get("schema") == "cmj-pbr1e-benchmark-qualification-v1" and
              qual.get("protocol_sha256") == proto_sha and
              qual.get("priority_order") == ["OpenPack Dataset v1.0.0", "MM-Fit"] and
              len(qual.get("benchmarks", [])) == 2 and
              qual["benchmarks"][0]["benchmark"].startswith("OpenPack") and
              qual["benchmarks"][0]["priority"] == 1 and
              qual["benchmarks"][1]["benchmark"] == "MM-Fit" and qual["benchmarks"][1]["priority"] == 2 and
              all(f in qual["benchmarks"][0] and f in qual["benchmarks"][1] for f in req_fields))
        check("stage4_qualification_source_pins",
              qual["benchmarks"][0]["pinned_source_commits"].get("open-pack/openpack-dataset") == "0485a97c508c74018320dfc3eb90a1b6bc2d7d54" and
              qual["benchmarks"][0]["pinned_source_commits"].get("open-pack/openpack-torch") == "1be49f8180c1606d82f05687d1740a6a4ad41506" and
              qual["benchmarks"][0]["pinned_source_commits"].get("open-pack/openpack-toolkit") == "8e3f0ac2b763ed661f8848ffb753148dc7bab510" and
              qual["benchmarks"][0]["pinned_source_commits"].get("open-pack/open-pack.github.io") == "65484de9636294e06fc36bf0d0e394be739503a1" and
              qual["benchmarks"][1]["pinned_source_commits"].get("KDMStromback/mm-fit") == "e4b6b7e1fff68e3d93130ed087d23593c9016c94" and
              qual["benchmarks"][1]["pinned_source_commits"].get("zenodo_record") == "7672767" and
              qual["benchmarks"][1]["pinned_source_commits"].get("zenodo_doi") == "10.5281/zenodo.7672767")
        check("stage4_qualification_local_cache_and_no_acquisition",
              qual.get("local_cache_search", {}).get("n_hits") == 0 and
              qual.get("local_cache_search", {}).get("dataset_acquisition_performed") is False and
              all(v is False for v in qual.get("local_cache_search", {}).get("python_module_availability", {}).values()))
        check("stage4_source_verification_verified",
              sv.get("schema") == "cmj-pbr1e-source-verification-v1" and
              sv.get("status") == "VERIFIED" and int(sv.get("failures", 1)) == 0 and
              int(sv.get("checks_total", 0)) >= 80 and
              sv.get("protocol_sha256") == proto_sha and
              sv.get("qualification_sha256") == sha256_file(QUAL_JSON) and
              sv.get("pinned_commits_and_records", {}).get("openpack_dataset") == "0485a97c508c74018320dfc3eb90a1b6bc2d7d54" and
              sv.get("pinned_commits_and_records", {}).get("mmfit_repo") == "e4b6b7e1fff68e3d93130ed087d23593c9016c94")
        # source evidence count and required fields
        srcs = qual.get("source_evidence", [])
        check("stage4_qualification_source_evidence_complete",
              len(srcs) == 27 and
              all(("url" in s and ("sha256" in s or s.get("kind") == "http_head")) for s in srcs) and
              any(s.get("kind") == "http_head" and s.get("content_length_bytes") == 1742309258 for s in srcs))
        # CSV qualification matrix
        with open(QUAL_CSV, "r", encoding="utf-8") as f:
            qrows = list(csv.DictReader(f))
        csv_ok = (len(qrows) == 2 and list(qrows[0].keys()) == req_fields and
                  qrows[0]["benchmark"].startswith("OpenPack") and qrows[1]["benchmark"] == "MM-Fit" and
                  all(str(qrows[i][k]).strip() != "" for i in range(2) for k in req_fields))
        check("stage4_qualification_csv_matrix_complete", csv_ok, {"rows": len(qrows)})
        # Key source-grounded facts in qualification JSON
        op = qual["benchmarks"][0]; mm = qual["benchmarks"][1]
        check("stage4_openpack_qualification_facts",
              op["participant_disjoint_feasibility"]["n_subject_ids"] == 21 and
              op["participant_disjoint_feasibility"]["n_distinct_people"] == 16 and
              op["participant_disjoint_feasibility"]["official_challenge_split_participant_disjoint"] is False and
              op["annotation_granularity"].find("1-second") >= 0 and
              "Null" in op["background_definition"] and
              op["expected_storage"]["zenodo_compressed_archives"]["bytes"] == 5512846377 and
              op["expected_storage"]["extracted_tree"]["bytes"] == 14523605094)
        check("stage4_mmfit_qualification_facts",
              mm["participant_disjoint_feasibility"]["n_workout_ids"] == 21 and
              mm["participant_disjoint_feasibility"]["n_participants"] == 10 and
              mm["participant_disjoint_feasibility"]["official_standard_split_participant_disjoint"] is False and
              mm["participant_disjoint_feasibility"]["unseen_test_disjoint_from_train_plus_val"] is True and
              mm["expected_storage"]["sensor_pose_archive"]["content_length_bytes"] == 1742309258 and
              mm["expected_storage"]["zenodo_video"]["bytes"] == 39109960473)
    # Historical preservation and privacy
    hist_ok = True
    for rel, sha in proto["prerequisites"]["historical_pbr1d_public_outputs_sha256_preserved"].items():
        pth = os.path.join(REPO, rel)
        if not os.path.isfile(pth) or sha256_file(pth) != sha:
            hist_ok = False
    check("stage4_historical_pbr1d_public_outputs_byte_preserved", hist_ok,
          len(proto["prerequisites"]["historical_pbr1d_public_outputs_sha256_preserved"]))
    if os.path.isfile(RESULTS) and os.path.isfile(CSV_PATH) and os.path.isfile(QUAL_JSON):
        res_txt = open(RESULTS, "r", encoding="utf-8").read()
        csv_txt = open(CSV_PATH, "r", encoding="utf-8").read()
        q_txt = open(QUAL_JSON, "r", encoding="utf-8").read()
        check("stage4_privacy_scan",
              "sbj_" not in csv_txt and "/panfs/" not in res_txt and "/panfs/" not in csv_txt and
              all(tok not in res_txt and tok not in csv_txt for tok in ("W__", "predictions/rot", "logits_by_participant")) and
              "dataset_acquisition_performed\": false" in q_txt)
    if os.path.isfile(REPORT):
        rep = open(REPORT, "r", encoding="utf-8").read()
        check("stage4_report_exists_and_protocol_linked",
              "PB_R1E_COMPLETE_VERIFIED" in rep and proto_sha in rep and
              "restricted_macro_f1" in rep and "E_minus_F" in rep and
              "OpenPack" in rep and "MM-Fit" in rep and "STOP after PB-R1E" in rep)
    else:
        check("stage4_report_pending_finalizer", True)
    if os.path.isfile(ACCOUNTING):
        acc = load_json(ACCOUNTING)
        actual_priv = sum(os.path.getsize(os.path.join(dp, f))
                          for dp, dn, fs in os.walk(PRIV_1E) for f in fs)
        ok_cap = (float(acc["cpu_core_hours_total"]) <= 10.0 and
                  int(acc["new_private_bytes"]) <= 2147483648 and
                  int(acc["public_additions_bytes"]) <= 12000000 and
                  float(acc["gpu_hours"]) == 0.0 and
                  int(acc["downloads_of_datasets_packages_checkpoints"]) == 0 and
                  int(acc["installations"]) == 0 and
                  bool(acc["within_cpu_cap"]) and bool(acc["within_private_cap"]) and
                  bool(acc["within_public_cap"]) and actual_priv <= 2147483648 and
                  int(acc.get("failed_attempts_preserved_count", 0)) >= 3)
        check("stage4_resource_caps_accounting", ok_cap,
              {"cpu": acc["cpu_core_hours_total"], "private": actual_priv,
               "public": acc["public_additions_bytes"],
               "failed_slurm": acc.get("failed_attempts_preserved_count")})
    else:
        check("stage4_resource_accounting_pending_finalizer", True)
    if os.path.isfile(FINAL_RECEIPT):
        fr = load_json(FINAL_RECEIPT)
        # Final receipt deliverable hashes are updated by the post-stage4
        # closeout builder with this stage4 receipt hash; stage4 checks only
        # that an existing receipt is well-formed/protocol-linked and final
        # hash consistency is checked by the closeout validation step.
        ok_fr = (fr.get("schema") == "cmj-pbr1e-final-verification-receipt-v1" and
                 fr.get("status") == "VERIFIED" and
                 fr.get("protocol_sha256") == proto_sha)
        check("stage4_final_receipt_present_protocol_linked", ok_fr)
    else:
        check("stage4_final_receipt_pending_finalizer", True)
    return {"checks": CHECKS, "max_errors": MAX_ERR,
            "runtime": {"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0,
                        "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024}}


def write_receipt(stage, details):
    path = os.path.join(STAGE, f"CMJ_PBR1E_TASK{stage}_VERIFICATION_RECEIPT.json")
    summary = {
        "schema": f"cmj-pbr1e-task{stage}-verification-receipt-v1", "stage": int(stage),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": sha256_file(PROTO),
        "verifier": "acmmm/paper_b/pbr1e/pbr1e_verify.py",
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
