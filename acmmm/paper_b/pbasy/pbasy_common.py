#!/usr/bin/env python3
"""PB-ASY shared production helpers: frozen protocol, data/splits, delay
trace generation, metrics, bootstrap and stable affine scan.

Official API semantics verified against installed torch 2.12.1 / numpy 2.4.2:
- torch.nn.GRU: https://pytorch.org/docs/stable/generated/torch.nn.GRU.html
- torch.nn.LayerNorm: https://pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html
- torch.optim.AdamW: https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html
- numpy PCG64/Generator: https://numpy.org/doc/stable/reference/random/generator.html
"""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import hashlib
import json
import math
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
PB_DIR = os.path.abspath(os.path.join(HERE, ".."))
for rel in ("pbn3b", "pbn3c", "pbn3d"):
    p = os.path.abspath(os.path.join(PB_DIR, rel))
    if p not in sys.path:
        sys.path.insert(0, p)

from pbn3b_data import EXPECTED_T, WearDevRepository, rotations, sha256_file  # noqa: E402
from pbn3c_data import load_standardized  # noqa: E402

PROTOCOL_PATH = os.path.join(HERE, "CMJ_PBASY_PROTOCOL_FROZEN.json")
PROTOCOL_SHA256 = "8260604a1549ca76a9104708468df55e5c46cfcebe11fc61dd51ce3b01f223a5"
PRIVATE_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbasy"
SEEDS = [42, 1027, 3407, 67, 666]
ROTATIONS = [0, 1, 2, 3]
GROUPS = {
    "G0": ["sbj_1", "sbj_5", "sbj_9", "sbj_13", "sbj_17"],
    "G1": ["sbj_2", "sbj_6", "sbj_10", "sbj_14"],
    "G2": ["sbj_3", "sbj_7", "sbj_11", "sbj_15"],
    "G3": ["sbj_4", "sbj_8", "sbj_12", "sbj_16"],
}
FIXED_DELAYS = [0, 1, 2, 4, 8]
PRIMARY_DELAY = 4
REGIME_NAMES = ["fixed0", "fixed1", "fixed2", "fixed4", "fixed8", "iid_uniform_0_8", "correlated_0_8"]
NUM_CLASSES = 19
HIDDEN = 128
ATOL_F64_ASY0 = 1e-10
RTOL_F64_ASY0 = 1e-8
ATOL_F32_ASY0 = 1e-5
RTOL_F32_ASY0 = 1e-4
ATOL_F32_ASY1 = 1e-5
RTOL_F32_ASY1 = 1e-4
ATOL_F64_METRIC = 1e-10


def verify_protocol() -> str:
    if not os.path.isfile(PROTOCOL_PATH):
        raise FileNotFoundError("PB-ASY frozen protocol missing")
    got = sha256_file(PROTOCOL_PATH)
    if got != PROTOCOL_SHA256:
        raise RuntimeError(f"PB-ASY protocol hash mismatch: {got}")
    with open(PROTOCOL_PATH, "r", encoding="utf-8") as f:
        d = json.load(f)
    if d.get("status") != "FROZEN_BEFORE_SCORING":
        raise RuntimeError("PB-ASY protocol status not frozen")
    return got


def pnum(p: str) -> int:
    n = int(p.split("_")[1])
    if n not in EXPECTED_T:
        raise ValueError("participant outside authorized cohort 1..17")
    return n


def rotation_splits(r: int) -> dict:
    rot = rotations()[int(r)]
    if list(rot["evaluation"]) != GROUPS[f"G{int(r)}"]:
        raise RuntimeError("rotation split mismatch with PB-N3B")
    return rot


def load_labels_and_features(rotation: int, participant: str, repo: WearDevRepository) -> dict:
    n = pnum(participant); T = int(EXPECTED_T[n])
    inertial = np.asarray(load_standardized(rotation, participant, "inertial"), dtype=np.float32)
    visual = np.asarray(load_standardized(rotation, participant, "visual"), dtype=np.float32)
    labels = np.asarray(repo.get_labels(participant), dtype=np.int64)
    if inertial.shape != (T, 600) or visual.shape != (T, 2048) or labels.shape != (T,):
        raise ValueError("participant cache shape mismatch")
    return {"participant": participant, "pnum": n, "T": T,
            "inertial": inertial, "visual": visual, "labels": labels}


def training_delay_trace(seed: int, rotation: int, epoch: int, participant: str, T: int) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(
        np.random.SeedSequence([9100, int(seed), int(rotation), int(epoch), pnum(participant)])))
    return rng.integers(0, 9, size=int(T)).astype(np.int64)


def evaluation_delay_trace(regime: str, rotation: int, participant: str, T: int) -> np.ndarray:
    T = int(T)
    if regime.startswith("fixed"):
        d = int(regime[5:])
        if d not in FIXED_DELAYS:
            raise ValueError("unknown fixed delay regime")
        return np.full(T, d, dtype=np.int64)
    if regime == "iid_uniform_0_8":
        rng = np.random.Generator(np.random.PCG64(
            np.random.SeedSequence([9200, int(rotation), pnum(participant), 5])))
        return rng.integers(0, 9, size=T).astype(np.int64)
    if regime == "correlated_0_8":
        rng = np.random.Generator(np.random.PCG64(
            np.random.SeedSequence([9200, int(rotation), pnum(participant), 6])))
        out = np.empty(T, dtype=np.int64)
        cur = int(rng.integers(0, 9))
        out[0] = cur
        for t in range(1, T):
            u = float(rng.random())
            if u >= 0.8:
                cur = int(rng.integers(0, 9))
            out[t] = cur
        return out
    raise ValueError(f"unknown delay regime {regime}")


def arrival_schedule(delays: np.ndarray) -> dict:
    """Return arrival events sorted by (arrival time, origin row).

    Observations with arrival >= T never arrive (not read).
    """
    d = np.asarray(delays, dtype=np.int64)
    T = int(d.shape[0])
    origins = []
    arrivals = []
    for s in range(T):
        ds = int(d[s])
        if ds < 0:
            continue
        at = s + ds
        if at < T:
            origins.append(s); arrivals.append(at)
    origins = np.asarray(origins, dtype=np.int64)
    arrivals = np.asarray(arrivals, dtype=np.int64)
    if origins.size:
        order = np.lexsort((origins, arrivals))
        origins = origins[order]; arrivals = arrivals[order]
    counts = np.zeros(T, dtype=np.int64)
    if arrivals.size:
        np.add.at(counts, arrivals, 1)
    return {"origins": origins, "arrivals": arrivals, "counts": counts,
            "T": T, "n_arrivals": int(origins.size),
            "n_never": int(T - origins.size),
            "fetch_count_by_row": counts.tolist()}


def trace_sha256(delays: np.ndarray) -> str:
    arr = np.asarray(delays, dtype=np.int64)
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def affine_scan_prefix(a: torch.Tensor, c: torch.Tensor, m_prev: torch.Tensor) -> torch.Tensor:
    """Stable Hillis-Steele inclusive scan for m_t = a_t*m_{t-1}+c_t.

    a: (L,) or (L,1); c: (L,H); m_prev: (H,). Differentiable in torch.
    """
    if a.ndim == 2:
        a = a[:, 0]
    L = int(a.shape[0]); H = int(c.shape[1])
    if a.shape != (L,) or c.shape != (L, H):
        raise ValueError("affine_scan shape mismatch")
    A = a
    B = c
    step = 1
    while step < L:
        # compose right block (A[step:], B[step:]) after left prefix (A[:-step], B[:-step])
        composed_A = A[step:] * A[:-step]
        composed_B = A[step:].unsqueeze(-1) * B[:-step] + B[step:]
        A = torch.cat([A[:step], composed_A], dim=0)
        B = torch.cat([B[:step], composed_B], dim=0)
        step *= 2
    return A.unsqueeze(-1) * m_prev.unsqueeze(0) + B


def log_softmax_np64(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    m = np.max(x, axis=-1, keepdims=True)
    z = x - m
    lse = np.log(np.sum(np.exp(z), axis=-1, keepdims=True))
    return z - lse


def evaluate_logits_independent_style(logits: np.ndarray, labels: np.ndarray) -> dict:
    """19-class metrics matching PB-N3C convention, float64 from logits."""
    x = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if x.ndim != 2 or x.shape[1] != 19 or x.shape[0] != y.shape[0] or y.size == 0:
        raise ValueError("invalid logits/labels")
    logp = log_softmax_np64(x)
    ce = float(-np.mean(logp[np.arange(y.shape[0]), y], dtype=np.float64))
    pred = np.argmax(x, axis=1)
    acc = float(np.mean(pred == y))
    cm = np.zeros((19, 19), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    f1 = []
    for c in range(19):
        tp = float(cm[c, c]); fp = float(cm[:, c].sum() - cm[c, c]); fn = float(cm[c, :].sum() - cm[c, c])
        den = 2.0 * tp + fp + fn
        f1.append(2.0 * tp / den if den > 0 else 0.0)
    fg = []
    for c in range(1, 19):
        tp = float(cm[c, c]); fp = float(cm[:, c].sum() - cm[c, c]); fn = float(cm[c, :].sum() - cm[c, c])
        den = 2.0 * tp + fp + fn
        fg.append(2.0 * tp / den if den > 0 else 0.0)
    return {"ce": ce, "accuracy": acc, "macro_f1_19": float(np.mean(f1)),
            "foreground_macro_f1_18": float(np.mean(fg)), "n_rows": int(y.size),
            "predictions": pred}


def evaluate_with_transition(logits: np.ndarray, labels: np.ndarray) -> dict:
    out = evaluate_logits_independent_style(logits, labels)
    out.pop("predictions", None)
    y = np.asarray(labels, dtype=np.int64)
    tr = np.zeros(y.shape[0], dtype=bool)
    if y.size > 1:
        tr[1:] = y[1:] != y[:-1]
    out["transition_n_rows"] = int(tr.sum())
    if bool(tr.any()):
        mt = evaluate_logits_independent_style(np.asarray(logits)[tr], y[tr])
        out["transition_f1"] = float(mt["macro_f1_19"])
        out["transition_accuracy"] = float(mt["accuracy"])
        out["transition_ce"] = float(mt["ce"])
    else:
        out["transition_f1"] = None; out["transition_accuracy"] = None; out["transition_ce"] = None
    return out


def bootstrap_indices(n: int = 17, draws: int = 10000, seed: int = 42) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed)])))
    return rng.integers(0, int(n), size=(int(draws), int(n)))


def bootstrap_ci(values: np.ndarray, idx: np.ndarray) -> Tuple[float, float]:
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    if v.shape[0] != idx.shape[1]:
        raise ValueError("bootstrap participant count mismatch")
    means = v[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5], method="linear")
    return float(lo), float(hi)


def count_parameters(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def set_determinism():
    torch.use_deterministic_algorithms(True)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def save_json_atomic(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2); f.write("\n")
    os.replace(tmp, path)
