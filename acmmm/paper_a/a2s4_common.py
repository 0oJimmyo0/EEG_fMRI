"""A2-S4 shared constants, scope and preservation checks.

Adapted official CoMM Bimodal Trifeatures benchmark with frozen torchvision
ResNet-18 features and bounded readout comparisons. Synthetic-only official
benchmark generation; no external real datasets, checkpoints, training,
LSMI, confirmation access, or unrelated branches.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

WORKTREE = Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2s3r_common as r3r  # noqa: E402

PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s4")
COMM_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "refs/CoMM"

EXPECTED_START_HEAD = "002b8b2abbe4af812aa92da7eb23fe8504050d96"
EXPECTED_SCOPE_SHA = "806d9c2ba5b91b7ca9c44c762630d9d513eba1db633537d47e7b35a20e9904ad"
EXPECTED_COMMIT = "f1fc87f889892ac6d61ee31659e0f1c46c249d58"
EXPECTED_A2S3R_FINAL_SHA = "91332b8e14e5009d232674114f93245bf75f10efa7193fbb9b8cafeb77e92157"

CPU_CAP_HOURS = 24.0
GPU_CAP_HOURS = 2.0
MAX_A6000_GPUS = 2
SOURCE_WEIGHT_TRANSFER_CAP_BYTES = 500_000_000
STORAGE_CAP_BYTES = 5 * 1024 ** 3

GENERATION_SEEDS = (42, 1042, 2042, 3042, 4042, 5042, 6042, 7042, 8042, 9042)
TASKS = ("share", "unique1", "unique2", "synergy")
DIMS = (8, 32)
BUDGETS = (256, 1024, 4096)
FULL_DESIGN = {"tasks": list(TASKS), "dims": list(DIMS), "budgets": list(BUDGETS), "generation_seeds": list(GENERATION_SEEDS)}
REDUCED_DESIGN = {"tasks": ["synergy", "share"], "dims": [8, 32], "budgets": [256, 1024], "generation_seeds": list(GENERATION_SEEDS)}

LAM_GRID_EXPANDED = (0.01, 0.1, 1.0, 10.0,100.0, 1000.0, 10000.0, 100000.0)
# Matched-search-budget sensitivity: 36 lambdas per shared baseline family so
# F_matched (A36 union B36 = 72 total candidates) matches C's 72-candidate search.
MATCHED_SEARCH_LAM_GRID = tuple(sorted(set(float(x) for x in LAM_GRID_EXPANDED) |
                                       set(float(x) for x in np.geomspace(0.01, 100000.0, 30))))
assert len(MATCHED_SEARCH_LAM_GRID) == 36, len(MATCHED_SEARCH_LAM_GRID)
INTERACTION_GRID = LAM_GRID_EXPANDED + (math.inf,)
C_CANDIDATE_PAIRS = tuple((float(la), float(li)) for la in sorted(LAM_GRID_EXPANDED) for li in list(sorted(LAM_GRID_EXPANDED)) + [math.inf])
OFFDIAG_C_PAIRS = tuple((la, li) for la, li in C_CANDIDATE_PAIRS if math.isfinite(li) and li != la)
D_CANDIDATE_PAIRS = tuple((la, li) for la, li in C_CANDIDATE_PAIRS if math.isfinite(li))
RANKS = (1, 4)
N_VAL_PAIRS = 1024
CV_FOLDS = 3
SOLVER_TOL = 1e-8
GRAD_VALID_TOL = 1e-4
MULTIPLICITY_M = 0  # filled in frozen config

SHAPE_NAMES = ("triangle", "square", "plus", "circle", "tee", "rhombus", "pentagon", "star", "fivesquare", "trapezoid")
COLOR_NAMES = ("red", "green", "blue", "yellow", "pink", "cyan", "purple", "ocean", "orange", "white")
TEXTURE_NAMES = ("solid", "stripes", "grid", "hexgrid", "dots", "noise", "triangles", "zigzags", "rain", "pluses")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(json_safe(obj), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def json_safe(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, float):
        if math.isinf(obj):
            return "inf" if obj > 0 else "-inf"
        if math.isnan(obj):
            return "nan"
        return obj
    if isinstance(obj, (int, str, bool)) or obj is None:
        return obj
    raise TypeError(f"Unsupported JSON-safe type: {type(obj)}")


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(obj), indent=2), encoding="utf-8")


def write_versioned_log(log_dir: Path, base_name: str, text: str) -> Path:
    root = Path(log_dir)
    root.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        p = root / f"{base_name}__v{n:04d}.log"
        if not p.exists():
            with open(p, "x", encoding="utf-8") as f:
                f.write(text)
            return p
        n += 1


def require_scope(stage: Path) -> dict[str, Any]:
    p = Path(stage) / "receipts/a2s4_scope_preflight_v1.json"
    if not p.is_file():
        raise FileNotFoundError("A2-S4 scope preflight receipt missing")
    got = sha256_file(p)
    if got != EXPECTED_SCOPE_SHA:
        raise ValueError(f"A2-S4 scope hash mismatch: {got}")
    scope = json.loads(p.read_text(encoding="utf-8"))
    b = scope["budgets"]
    if float(b["cpu_core_hours"]) != CPU_CAP_HOURS or float(b["gpu_a6000_hours"]) != GPU_CAP_HOURS or int(b["max_a6000_gpus"]) != MAX_A6000_GPUS:
        raise ValueError("A2-S4 compute cap mismatch")
    if int(b["official_source_weight_transfer_bytes"]) != SOURCE_WEIGHT_TRANSFER_CAP_BYTES or int(b["additional_storage_bytes"]) != STORAGE_CAP_BYTES:
        raise ValueError("A2-S4 transfer/storage cap mismatch")
    if scope.get("starting_head") != EXPECTED_START_HEAD or scope.get("branch") != "codex/acmmm-audit":
        raise ValueError("A2-S4 scope starting head/branch mismatch")
    if scope.get("worktree_clean_at_preflight") is not True or scope.get("remote_head_verified") != EXPECTED_START_HEAD:
        raise ValueError("A2-S4 scope preflight identity failed")
    return scope


def verify_historical() -> dict[str, str]:
    # Verify prior stages through A2-S3R helper + final A2-S3R receipt.
    out = r3r.verify_preserved()
    p = PUBLIC_RECEIPT_DIR / "A2S3R_FINAL_VERIFICATION_RECEIPT.json"
    if not p.is_file() or sha256_file(p) != EXPECTED_A2S3R_FINAL_SHA:
        raise ValueError("A2-S3R final verification receipt missing or changed")
    d = json.loads(p.read_text(encoding="utf-8"))
    if d.get("status") != "A2_S3R_COMPLETE_VERIFIED_STOP_AFTER_A2S3R" or d["verification_summary"].get("final_classification") != "REGULARIZATION_DEPENDENT":
        raise ValueError("A2-S3R final status not preserved")
    out["A2S3R_FINAL_VERIFICATION_RECEIPT.json"] = EXPECTED_A2S3R_FINAL_SHA
    return out


def summary_metrics(loss: np.ndarray, y_true: np.ndarray, probs: np.ndarray | None = None) -> dict[str, Any]:
    """Classification metrics for log-loss array and labels."""
    loss = np.asarray(loss, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    out: dict[str, Any] = {"nll_mean": float(np.mean(loss)), "n": int(y.size)}
    if probs is not None:
        probs = np.asarray(probs, dtype=np.float64)
        pred = np.argmax(probs, axis=1)
        K = probs.shape[1]
        bal = []
        for k in range(K):
            mask = y == k
            if np.any(mask):
                bal.append(float(np.mean(pred[mask] == k)))
        out["accuracy"] = float(np.mean(pred == y))
        out["balanced_accuracy"] = float(np.mean(bal))
        if K == 2:
            p1 = probs[:, 1]
            out["brier"] = float(np.mean((p1 - y.astype(np.float64)) ** 2))
            # binary ECE equal-width bins
            bins = np.linspace(0.0, 1.0, 11)
            ece = 0.0
            for b in range(10):
                m = (p1 >= bins[b]) & (p1 < bins[b + 1] if b < 9 else p1 <= bins[b + 1])
                if np.any(m):
                    ece += float(np.mean(m) * abs(np.mean(p1[m]) - np.mean(y[m])))
            out["ece_10bin"] = float(ece)
        else:
            onehot = np.eye(K)[y]
            out["brier"] = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))
            conf = np.max(probs, axis=1); predp = probs[np.arange(y.size), pred]
            bins = np.linspace(0.0, 1.0, 11); ece = 0.0
            for b in range(10):
                m = (conf >= bins[b]) & (conf < bins[b + 1] if b < 9 else conf <= bins[b + 1])
                if np.any(m):
                    ece += float(np.mean(m) * abs(np.mean(predp[m]) - np.mean(pred[m] == y[m])))
            out["ece_10bin"] = float(ece)
    return out
