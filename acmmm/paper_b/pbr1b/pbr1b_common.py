#!/usr/bin/env python3
"""PB-R1B common constants and path helpers.

All splits, manifests, preprocessing math, metrics and bootstrap conventions
from verified PB-R1A are reused read-only. PB-R1B adds only exploratory
soft-distillation diagnostics, sensitivity and IMU-only block selection.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PBR1A_STAGE = os.path.join(REPO_ROOT, "acmmm", "paper_b", "pbr1a")
if PBR1A_STAGE not in sys.path:
    sys.path.insert(0, PBR1A_STAGE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import pbr1a_common as A  # noqa: E402

PUBLIC_ROOT = A.PUBLIC_ROOT
STAGE_PUBLIC = os.path.join(PUBLIC_ROOT, "pbr1b")
PRIVATE_ROOT = os.path.join(A.PAPER_B_PRIVATE, "pbr1b")
PBR1A_PRIVATE = A.PRIVATE_ROOT
PBR1A_PROTOCOL_PATH = os.path.join(PBR1A_STAGE, "CMJ_PBR1A_PROTOCOL_FROZEN.json")
PBR1A_PROTOCOL_SHA = "97adb0d547cc42cdc06979514bb841ca5f5f11445155e3e4ea0c6f4124b91dbb"
PBR1A_RESULTS_PATH = os.path.join(PUBLIC_ROOT, "PB_R1A_RESULTS.json")
PROTOCOL_PATH = os.path.join(STAGE_PUBLIC, "CMJ_PBR1B_PROTOCOL_FROZEN.json")
AUDIT_TASK1_PATH = os.path.join(STAGE_PUBLIC, "CMJ_PBR1B_TASK1_AUDIT.json")

PARTICIPANTS = A.PARTICIPANTS
SEEDS = A.SEEDS
N_ROTATIONS = A.N_ROTATIONS
BUDGET_ORDER = ["1m", "3m", "10m", "30m"]
BUDGET_ALL = ["1m", "3m", "10m", "30m", "all"]
STRATEGIES = ["contiguous", "uniform", "random"]
BASE_REPRESENTATIONS = ["native", "pca16"]
LEARNING_BUDGETS = ["1m", "3m", "10m", "30m"]
DIM_LABELS = ["pca8", "pca16", "pca32", "pca64", "pca128", "native"]
DIM_VALUES = {"pca8": 8, "pca16": 16, "pca32": 32, "pca64": 64, "pca128": 128, "native": None}
TEMPERATURES = [1, 2, 4]
SENSITIVITY_BUDGETS = ["3m", "10m"]
SELECTION_METHODS = ["kcenter_imu", "doptimal_imu"]
SELECTION_BUDGETS = ["3m", "10m"]
DOPTIMAL_LAMBDA = 1.0
MAX_SELECTION_BLOCKS = 20
SOFT_C = 1.0
SOFT_MAXITER = 400
SOFT_FTOL = 1e-12
SOFT_GTOL = 1e-7
SHUFFLE_RNG_BASE = A.SHUFFLE_RNG_BASE
BOOTSTRAP_RNG_BASE = A.BOOTSTRAP_RNG_BASE
BOOTSTRAP_DRAWS = 10000
TOL_ATOL = A.TOL_ATOL
TOL_RTOL = A.TOL_RTOL
NUM_CLASSES = A.NUM_CLASSES
BLOCK_ROWS = A.BLOCK_ROWS
BLOCK_SECONDS = A.BLOCK_SECONDS
BLOCKS_PER_ANCHOR = A.BLOCKS_PER_ANCHOR


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json_sha(obj) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json_atomic(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(A.clean_json(obj), f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def cell_key(budget: str, strategy: str) -> str:
    if budget == "all" and strategy == "all":
        return "all_pair"
    return f"{budget}_{strategy}"


def learning_cell_key(budget: str, strategy: str) -> str:
    if budget == "all" or strategy == "all":
        return "all_pair"
    return f"{budget}_{strategy}"


def verify_protocol():
    if not os.path.isfile(PROTOCOL_PATH):
        raise FileNotFoundError("PB-R1B protocol missing")
    proto = load_json(PROTOCOL_PATH)
    if proto.get("status") != "FROZEN_BEFORE_SCORING":
        raise RuntimeError("PB-R1B protocol not frozen")
    for rel, sha in proto.get("pinned_code_sha256", {}).items():
        path = os.path.join(REPO_ROOT, rel)
        if sha256_file(path) != sha:
            raise RuntimeError(f"pinned code hash mismatch for {rel}")
    if sha256_file(PBR1A_PROTOCOL_PATH) != PBR1A_PROTOCOL_SHA:
        raise RuntimeError("PB-R1A protocol hash mismatch")
    return proto


def pca_from_native(pre, Z_native, dim: int):
    """Project standardized native features to PCA dim using prefix of full components."""
    comps = pre["components"][:, :int(dim)]
    P = np.asarray(Z_native, dtype=np.float64) @ comps
    mean = pre["component_mean"][:int(dim)]
    scale = pre["component_scale"][:int(dim)]
    return (P - mean[None, :]) / scale[None, :]


def transform_native(pre, raw):
    return A_transform_native(pre, raw)


def A_transform_native(pre, raw):
    # local import avoids circulars; mirrors PB-R1A pbr1a_preprocess.transform_native
    from pbr1a_preprocess import transform_native as _tn
    return _tn(pre, raw)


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
    return {
        "diff_mean": float(np.mean(diff)),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "positive": int(np.sum(diff > 0)),
        "negative": int(np.sum(diff < 0)),
        "zero": int(np.sum(diff == 0)),
        "draws": BOOTSTRAP_DRAWS,
    }


def summary_stats(vals):
    v = np.asarray([float(x) for x in vals], dtype=np.float64)
    n = int(v.size)
    std = float(np.std(v, ddof=1)) if n > 1 else 0.0
    return {
        "n_participants": n,
        "mean": float(np.mean(v)),
        "std": std,
        "sem": float(std / np.sqrt(n)) if n > 0 else 0.0,
        "median": float(np.median(v)),
        "min": float(np.min(v)),
        "max": float(np.max(v)),
    }
