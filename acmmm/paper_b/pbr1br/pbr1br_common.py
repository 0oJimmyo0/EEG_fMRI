#!/usr/bin/env python3
"""PB-R1B-R common constants/paths.

Inherits verified PB-R1A/PB-R1B splits, seeds, manifests, preprocessing,
metrics, bootstrap and information restrictions. Additive convergence-corrected
solver and 2x2 teacher x student diagnostics only.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PBR1A_STAGE = os.path.join(REPO_ROOT, "acmmm", "paper_b", "pbr1a")
PBR1B_STAGE = os.path.join(REPO_ROOT, "acmmm", "paper_b", "pbr1b")
for _p in (PBR1A_STAGE, PBR1B_STAGE, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pbr1a_common as A  # noqa: E402

PUBLIC_ROOT = A.PUBLIC_ROOT
STAGE_PUBLIC = os.path.join(PUBLIC_ROOT, "pbr1br")
PRIVATE_ROOT = os.path.join(A.PAPER_B_PRIVATE, "pbr1br")
PBR1A_PRIVATE = A.PRIVATE_ROOT
PBR1B_PRIVATE = os.path.join(A.PAPER_B_PRIVATE, "pbr1b")
PBR1A_PROTOCOL_PATH = os.path.join(PBR1A_STAGE, "CMJ_PBR1A_PROTOCOL_FROZEN.json")
PBR1B_PROTOCOL_PATH = os.path.join(PBR1B_STAGE, "CMJ_PBR1B_PROTOCOL_FROZEN.json")
PBR1A_PROTOCOL_SHA = "97adb0d547cc42cdc06979514bb841ca5f5f11445155e3e4ea0c6f4124b91dbb"
PBR1B_PROTOCOL_SHA = "c414fe5ba0ae66f6ec92592e0d8f34e210cc114748b480f9c62a0ba973c71a13"
PROTOCOL_PATH = os.path.join(STAGE_PUBLIC, "CMJ_PBR1BR_PROTOCOL_FROZEN.json")
TASK1_AUDIT_PATH = os.path.join(STAGE_PUBLIC, "CMJ_PBR1BR_TASK1_CONVERGENCE_AUDIT.json")
TASK1_ERRATUM_PATH = os.path.join(STAGE_PUBLIC, "CMJ_PBR1BR_TASK1_ERRATUM.json")

PARTICIPANTS = A.PARTICIPANTS
SEEDS = A.SEEDS
N_ROTATIONS = A.N_ROTATIONS
REPS = ["native", "pca16"]
BUDGETS = ["3m", "10m", "30m", "all"]
UNIFORM_BUDGETS = ["3m", "10m", "30m"]
CONDITIONS = ["3m_uniform", "10m_uniform", "30m_uniform", "all_pair"]
CONDITION_TO_BUDGET = {"3m_uniform": "3m", "10m_uniform": "10m",
                       "30m_uniform": "30m", "all_pair": "all"}
BLOCKS_PER_ANCHOR = A.BLOCKS_PER_ANCHOR
BLOCK_ROWS = A.BLOCK_ROWS
BLOCK_SECONDS = A.BLOCK_SECONDS
SHUFFLE_RNG_BASE = A.SHUFFLE_RNG_BASE
BOOTSTRAP_RNG_BASE = A.BOOTSTRAP_RNG_BASE
BOOTSTRAP_DRAWS = 10000
TOL_ATOL = 1e-8
TOL_RTOL = 1e-6
NUM_CLASSES = 19
SOFT_C = 1.0
SOLVER_GTOL = 1e-8
LBFGS_MAXITER = 800
LBFGS_MAXFUN = 50000
NEWTON_MAXITER = 30
CG_MAXITER = 250
CG_RTOL = 1e-5
SOLVER_METHOD = "scipy_L-BFGS-B_stage_plus_preconditioned_Newton-CG_polish"
OLD_DIAGONAL_CELLS = ["all_pair", "3m_uniform", "10m_uniform", "30m_uniform"]
CORE_METRICS = ["macro_f1", "balanced_accuracy", "foreground_macro_f1", "accuracy"]
BOOT_METRICS = ["macro_f1", "balanced_accuracy", "foreground_macro_f1"]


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


def verify_base_prerequisites(proto=None):
    if sha256_file(PBR1A_PROTOCOL_PATH) != PBR1A_PROTOCOL_SHA:
        raise RuntimeError("PB-R1A protocol hash mismatch")
    if sha256_file(PBR1B_PROTOCOL_PATH) != PBR1B_PROTOCOL_SHA:
        raise RuntimeError("PB-R1B protocol hash mismatch")
    if proto is None:
        if not os.path.isfile(PROTOCOL_PATH):
            raise FileNotFoundError("PB-R1B-R protocol missing")
        proto = load_json(PROTOCOL_PATH)
        if proto.get("status") != "FROZEN_BEFORE_SCORING":
            raise RuntimeError("PB-R1B-R protocol not frozen")
        for rel, sha in proto.get("pinned_code_sha256", {}).items():
            if sha256_file(os.path.join(REPO_ROOT, rel)) != sha:
                raise RuntimeError(f"pinned code hash mismatch for {rel}")
    return proto


def condition_key(budget, strategy):
    if budget == "all":
        return "all_pair"
    return f"{budget}_{strategy}"


def manifest_rows(manifest, cond_key):
    out = {}
    if cond_key == "all_pair":
        for p in manifest["anchor_participants"]:
            out[p] = A.np.arange(int(manifest["per_anchor_orders"][p]["sampled_T"]), dtype=A.np.int64)
    else:
        c = manifest["conditions"][cond_key]
        for p in manifest["anchor_participants"]:
            rr = []
            for b in sorted(int(x) for x in c["selected_blocks"][p]):
                rr.extend(range(BLOCK_ROWS * b, BLOCK_ROWS * (b + 1)))
            out[p] = A.np.asarray(sorted(rr), dtype=A.np.int64)
    return out


def bootstrap_paired(a, b, key):
    a = A.np.asarray(a, dtype=A.np.float64)
    b = A.np.asarray(b, dtype=A.np.float64)
    if a.shape != b.shape or a.shape[0] != len(PARTICIPANTS):
        raise ValueError("bootstrap participant vector mismatch")
    diff = a - b
    rng = A.rng_for(key)
    idx = rng.integers(0, len(PARTICIPANTS), size=(BOOTSTRAP_DRAWS, len(PARTICIPANTS)))
    draws = A.np.mean(diff[idx], axis=1)
    lo, hi = A.np.quantile(draws, [0.025, 0.975], method="linear")
    return {
        "diff_mean": float(A.np.mean(diff)),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "positive": int(A.np.sum(diff > 0)),
        "negative": int(A.np.sum(diff < 0)),
        "zero": int(A.np.sum(diff == 0)),
        "draws": BOOTSTRAP_DRAWS,
    }


def summary_stats(vals):
    v = A.np.asarray([float(x) for x in vals], dtype=A.np.float64)
    n = int(v.size)
    std = float(A.np.std(v, ddof=1)) if n > 1 else 0.0
    return {
        "n_participants": n,
        "mean": float(A.np.mean(v)),
        "std": std,
        "sem": float(std / A.np.sqrt(n)) if n > 0 else 0.0,
        "median": float(A.np.median(v)),
        "min": float(A.np.min(v)),
        "max": float(A.np.max(v)),
    }
