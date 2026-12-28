#!/usr/bin/env python3
"""PB-R1C common paths, constants, feature transforms and metric helpers.

Inherits verified PB-R1A/PB-R1B-R splits, seeds, preprocessing, converged
soft-distillation solver, metrics, bootstrap and information restrictions.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PBR1A_STAGE = os.path.join(REPO_ROOT, "acmmm", "paper_b", "pbr1a")
PBR1B_STAGE = os.path.join(REPO_ROOT, "acmmm", "paper_b", "pbr1b")
PBR1BR_STAGE = os.path.join(REPO_ROOT, "acmmm", "paper_b", "pbr1br")
for _p in (PBR1A_STAGE, PBR1B_STAGE, PBR1BR_STAGE, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import pbr1a_common as A  # noqa: E402
import pbr1a_preprocess as PR  # noqa: E402
import pbr1a_core as CORE  # noqa: E402

PUBLIC_ROOT = A.PUBLIC_ROOT
STAGE_PUBLIC = os.path.join(PUBLIC_ROOT, "pbr1c")
PRIVATE_ROOT = os.path.join(A.PAPER_B_PRIVATE, "pbr1c")
PBR1A_PRIVATE = A.PRIVATE_ROOT
PBR1B_PRIVATE = os.path.join(A.PAPER_B_PRIVATE, "pbr1b")
PBR1BR_PRIVATE = os.path.join(A.PAPER_B_PRIVATE, "pbr1br")
PBR1A_PROTOCOL_PATH = os.path.join(PBR1A_STAGE, "CMJ_PBR1A_PROTOCOL_FROZEN.json")
PBR1B_PROTOCOL_PATH = os.path.join(PBR1B_STAGE, "CMJ_PBR1B_PROTOCOL_FROZEN.json")
PBR1BR_PROTOCOL_PATH = os.path.join(PBR1BR_STAGE, "CMJ_PBR1BR_PROTOCOL_FROZEN.json")
PBR1A_PROTOCOL_SHA = "97adb0d547cc42cdc06979514bb841ca5f5f11445155e3e4ea0c6f4124b91dbb"
PBR1B_PROTOCOL_SHA = "c414fe5ba0ae66f6ec92592e0d8f34e210cc114748b480f9c62a0ba973c71a13"
PBR1BR_PROTOCOL_SHA = "35beab7f83f005fbd42b8a2d3ddff141c9e3f23bb1e82283983e85ce694efc2e"
PROTOCOL_PATH = os.path.join(STAGE_PUBLIC, "CMJ_PBR1C_PROTOCOL_FROZEN.json")
TEACHER_AUDIT_PATH = os.path.join(STAGE_PUBLIC, "CMJ_PBR1C_TEACHER_AUDIT.json")
TEACHERS_DIR = os.path.join(PRIVATE_ROOT, "teachers")

PARTICIPANTS = A.PARTICIPANTS
SEEDS = A.SEEDS
N_ROTATIONS = A.N_ROTATIONS
CONDITIONS = ["3m_uniform", "10m_uniform", "30m_uniform", "all_pair"]
CONDITION_BUDGET = {"3m_uniform": "3m", "10m_uniform": "10m", "30m_uniform": "30m", "all_pair": "all"}
CONDITION_STRATEGY = {"3m_uniform": "uniform", "10m_uniform": "uniform", "30m_uniform": "uniform", "all_pair": "all"}
STUDENT_REPS = ["native", "pca16"]
TEACHERS_TASK2 = ["native", "pca16_unscaled", "pca16_standardized", "pca32_standardized"]
TEACHERS_TASK3 = ["native", "pca16_standardized"]
TEACHER_VARIANTS_TASK3 = ["hard_pseudo_labels", "source_crossfit_temperature",
                          "bidirectional_bg_logit_match"]
ALL_TEACHER_VARIANTS = ["original"] + TEACHER_VARIANTS_TASK3
TEACHER_REP_ALIASES = {"pca16": "pca16_standardized"}
BOOT_METRICS = ["macro_f1", "foreground_macro_f1", "balanced_accuracy",
                "nll", "brier", "entropy", "background_mass"]
CORE_METRICS = ["macro_f1", "balanced_accuracy", "foreground_macro_f1", "accuracy",
                "nll", "brier", "entropy", "background_mass", "predicted_background_fraction",
                "ece_10bin"]
DIAG_FIELDS = ["predicted_foreground_classes_present", "predicted_effective_classes",
               "predicted_max_class_share", "mean_max_prob", "true_background_fraction"]
BOOTSTRAP_RNG_BASE = A.BOOTSTRAP_RNG_BASE
SHUFFLE_RNG_BASE = A.SHUFFLE_RNG_BASE
BOOTSTRAP_DRAWS = 10000
TOL_ATOL = 1e-8
TOL_RTOL = 1e-6
NUM_CLASSES = A.NUM_CLASSES
BLOCK_ROWS = A.BLOCK_ROWS
SOFT_C = 1.0
SOLVER_GTOL = 1e-8
PROB_CLIP = 1e-12
TEMP_BOUNDS = (0.05, 20.0)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json_atomic(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(A.clean_json(obj), f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def verify_protocol():
    if not os.path.isfile(PROTOCOL_PATH):
        raise FileNotFoundError("PB-R1C protocol missing")
    proto = load_json(PROTOCOL_PATH)
    if proto.get("status") != "FROZEN_BEFORE_SCORING":
        raise RuntimeError("PB-R1C protocol not frozen")
    for rel, sha in proto.get("pinned_code_sha256", {}).items():
        if sha256_file(os.path.join(REPO_ROOT, rel)) != sha:
            raise RuntimeError(f"pinned code hash mismatch: {rel}")
    if sha256_file(PBR1A_PROTOCOL_PATH) != PBR1A_PROTOCOL_SHA:
        raise RuntimeError("PB-R1A protocol hash mismatch")
    if sha256_file(PBR1B_PROTOCOL_PATH) != PBR1B_PROTOCOL_SHA:
        raise RuntimeError("PB-R1B protocol hash mismatch")
    if sha256_file(PBR1BR_PROTOCOL_PATH) != PBR1BR_PROTOCOL_SHA:
        raise RuntimeError("PB-R1B-R protocol hash mismatch")
    for rel, sha in proto.get("prerequisites", {}).get("historical_pbr1br_public_outputs_sha256_preserved", {}).items():
        if sha256_file(os.path.join(REPO_ROOT, rel)) != sha:
            raise RuntimeError(f"historical PB-R1B-R output changed: {rel}")
    return proto


def softmax_np(z):
    z = np.asarray(z, dtype=np.float64)
    m = np.max(z, axis=1, keepdims=True)
    e = np.exp(z - m)
    return e / np.sum(e, axis=1, keepdims=True)


def argmax_first(z):
    return np.argmax(np.asarray(z, dtype=np.float64), axis=1)


def fit_visual_preprocessor(pool_raw):
    """Fit visual unpaired-pool preprocessor with top-32 PCA components."""
    return PR.fit_modality_preprocessor(pool_raw, pca_dim=32)


def transform_native(pre, raw):
    return PR.transform_native(pre, raw)


def transform_teacher_rep(pre, Z_native, rep):
    if rep == "native":
        return Z_native
    if rep == "pca16_unscaled":
        P = Z_native @ pre["components"][:, :16]
        return P - pre["component_mean"][:16][None, :]
    if rep == "pca16_standardized":
        P = Z_native @ pre["components"][:, :16]
        return (P - pre["component_mean"][:16][None, :]) / pre["component_scale"][:16][None, :]
    if rep == "pca32_standardized":
        P = Z_native @ pre["components"][:, :32]
        return (P - pre["component_mean"][None, :]) / pre["component_scale"][None, :]
    raise ValueError(f"unknown teacher representation: {rep}")


def transform_student_pca16(pre, Z_native):
    P = Z_native @ pre["components"]
    return (P - pre["component_mean"][None, :]) / pre["component_scale"][None, :]


def compute_prob_metrics(y_true, logits):
    """Core performance + probability metrics on true labels from logits."""
    Q = softmax_np(logits)
    return probability_metrics_from_probs(y_true, Q)


def probability_metrics_from_probs(y_true, Q_in):
    """Core performance + probability metrics from probability matrix."""
    y_true = np.asarray(y_true, dtype=np.int64)
    Q = np.asarray(Q_in, dtype=np.float64)
    pred = np.argmax(Q, axis=1).astype(np.int64)
    met = CORE.compute_metrics(y_true, pred)
    n = y_true.shape[0]
    idx = np.arange(n)
    qy = np.maximum(Q[idx, y_true], PROB_CLIP)
    met["nll"] = float(-np.mean(np.log(qy)))
    onehot = np.zeros_like(Q)
    onehot[idx, y_true] = 1.0
    met["brier"] = float(np.mean(np.sum((Q - onehot) ** 2, axis=1)))
    ent = -np.sum(Q * np.log(np.maximum(Q, PROB_CLIP)), axis=1)
    met["entropy"] = float(np.mean(ent) / math.log(NUM_CLASSES))
    met["entropy_nats"] = float(np.mean(ent))
    met["background_mass"] = float(np.mean(Q[:, 0]))
    met["mean_max_prob"] = float(np.mean(np.max(Q, axis=1)))
    counts = np.bincount(pred, minlength=NUM_CLASSES).astype(np.float64)
    prob = counts / max(counts.sum(), 1.0)
    nz = prob > 0
    ent_pred = float(-np.sum(prob[nz] * np.log(prob[nz]))) if np.any(nz) else 0.0
    met["predicted_background_fraction"] = float(np.mean(pred == 0))
    met["true_background_fraction"] = float(np.mean(y_true == 0))
    met["predicted_foreground_classes_present"] = int(np.count_nonzero(counts[1:]))
    met["predicted_effective_classes"] = float(np.exp(ent_pred))
    met["predicted_max_class_share"] = float(np.max(prob))
    # Expected calibration error, 10 equal-width top-label confidence bins.
    conf = np.max(Q, axis=1)
    correct = (pred == y_true).astype(np.float64)
    ece = 0.0
    edges = np.linspace(0.0, 1.0, 11)
    for j in range(10):
        lo, hi = edges[j], edges[j + 1]
        if j == 9:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))
    met["ece_10bin"] = float(ece)
    met["n_samples"] = int(n)
    return met


def fit_temperature_scalar(logits, y_true):
    """Fit scalar temperature T minimizing source NLL; convex in inverse temperature beta=1/T."""
    logits = np.asarray(logits, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    idx = np.arange(logits.shape[0])
    bmin, bmax = 1.0 / TEMP_BOUNDS[1], 1.0 / TEMP_BOUNDS[0]

    def nll_beta(beta):
        Q = softmax_np(logits * float(beta))
        return float(-np.mean(np.log(np.maximum(Q[idx, y_true], PROB_CLIP))))

    from scipy.optimize import minimize_scalar
    res = minimize_scalar(nll_beta, bounds=(bmin, bmax), method="bounded",
                          options={"xatol": 1e-10})
    beta = float(res.x)
    return {
        "temperature": float(1.0 / beta),
        "beta": beta,
        "nll": float(res.fun),
        "converged": bool(res.success),
        "nfev": int(res.nfev),
        "bounds_T": list(TEMP_BOUNDS),
    }


def participant_mean_metrics(units, metrics_list=None):
    """Aggregate unit records per participant (mean over units)."""
    if metrics_list is None:
        metrics_list = CORE_METRICS
    out = {}
    for p in PARTICIPANTS:
        recs = units[p]
        rec = {}
        for m in metrics_list:
            rec[m] = float(np.mean([x[m] for x in recs]))
        rec["per_class"] = {
            str(c): {sub: float(np.mean([x["per_class"][str(c)][sub] for x in recs]))
                     for sub in ("precision", "recall", "f1", "support")}
            for c in range(NUM_CLASSES)
        }
        out[p] = rec
    return out


def summary_stats(vals):
    v = np.asarray([float(x) for x in vals], dtype=np.float64)
    n = int(v.size)
    std = float(np.std(v, ddof=1)) if n > 1 else 0.0
    return {"n_participants": n, "mean": float(np.mean(v)), "std": std,
            "sem": float(std / math.sqrt(n)) if n > 0 else 0.0,
            "median": float(np.median(v)), "min": float(np.min(v)), "max": float(np.max(v))}


def bootstrap_paired(a, b, key):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.shape[0] != len(PARTICIPANTS):
        raise ValueError("bootstrap participant vector mismatch")
    diff = a - b
    rng = A.rng_for(key)
    idx = rng.integers(0, len(PARTICIPANTS), size=(BOOTSTRAP_DRAWS, len(PARTICIPANTS)))
    draws = np.mean(diff[idx], axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975], method="linear")
    return {"diff_mean": float(np.mean(diff)), "ci95_low": float(lo), "ci95_high": float(hi),
            "positive": int(np.sum(diff > 0)), "negative": int(np.sum(diff < 0)),
            "zero": int(np.sum(diff == 0)), "draws": BOOTSTRAP_DRAWS}


def load_sampled_native(pre, participant, modality, rows=None):
    path = A.feature_path(participant, modality)
    raw = np.load(path, allow_pickle=False, mmap_mode="r")
    T_s = A.sampled_T(participant)
    if rows is None:
        x = np.asarray(raw[::2, :], dtype=np.float64)
    else:
        rows = np.asarray(rows, dtype=np.int64)
        if rows.shape[0] == T_s and np.array_equal(rows, np.arange(T_s, dtype=np.int64)):
            x = np.asarray(raw[::2, :], dtype=np.float64)
        else:
            x = np.asarray(raw[2 * rows, :], dtype=np.float64)
    del raw
    if x.shape[0] != (T_s if rows is None else len(rows)):
        raise RuntimeError("sampled row count mismatch")
    return PR.transform_native(pre, x)


def manifest_rows(manifest, cond_key):
    out = {}
    if cond_key == "all_pair":
        for p in manifest["anchor_participants"]:
            out[p] = np.arange(int(manifest["per_anchor_orders"][p]["sampled_T"]), dtype=np.int64)
    else:
        c = manifest["conditions"][cond_key]
        for p in manifest["anchor_participants"]:
            rr = []
            for b in sorted(int(x) for x in c["selected_blocks"][p]):
                rr.extend(range(BLOCK_ROWS * b, BLOCK_ROWS * (b + 1)))
            out[p] = np.asarray(sorted(rr), dtype=np.int64)
    return out


def load_manifest(rotation, seed=42):
    return load_json(os.path.join(PBR1A_PRIVATE, "manifests", f"rot{rotation}_seed{seed}.json"))
