"""A2-S4D shared constants and public-safe helpers.

Bounded retrospective diagnostic extension of A2-S4. Reuses existing cached
official synthetic CoMM Trifeatures artifacts in the A2-S4 external stage; no
new datasets, feature extraction, model selection, or protocol changes.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

WORKTREE = Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))

PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
SOURCE_STAGE_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s4"
)
STAGE_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s4d"
)

EXPECTED_HEAD = "3e3f9970fe017c6893fcb17b175f780e3b831994"
BRANCH = "codex/acmmm-audit"
REMOTE_NAME = "origin"
EXPECTED_REMOTE_REF = EXPECTED_HEAD

# Input pins from completed A2-S4 public receipts and frozen config.
SOURCE_CONFIG_SHA = "9884be764deaf8e1632330da9e56f45a3eccdebef64945a84264e96637883a65"
SOURCE_FREEZE_RECEIPT_SHA = "d7be837d4ad2bb84e9093e473107dfb58e09cbf638d4ac39d12c0a1e7d129bbb"
SOURCE_TASK1_RECEIPT_SHA = "3762b541c2a9133242872c99c58400fbec55581d388c9fc5e39c32c889e46427"
SOURCE_TASK2_RECEIPT_SHA = "bc45f52d42e6cf73300c6433ac29fe94aaeeabc975bcdece5ff2463333270f80"
SOURCE_PILOT_RECEIPT_SHA = "0b126e65da62b1ba1fdb3b97053513abfc911ae495d1d64a5e579d2a56b6e655"
SOURCE_EXPERIMENT_RECEIPT_SHA = "c173ea2b98becea96c187a7e0df4cea6d987aca4fccc145bc315a0862d29e768"
SOURCE_REPLAY_RECEIPT_SHA = "b2ce600d2354df7cc86f8dd825494967e095c23b9c2582074b537a5534dfef86"
SOURCE_RESOURCE_RECEIPT_SHA = "84100be9d01ba92d5b351a837aa4f457eeb54137586827fbe9aa4e1221bed0d8"
SOURCE_FINAL_RECEIPT_SHA = "e9660da355b03eeec31e2072b4c7661a953b834fa855b4b326ad145d9ca2e995"

# Frozen resource ceilings for A2-S4D.
CPU_CAP_HOURS = 4.0
GPU_CAP_HOURS = 0.0
STORAGE_CAP_BYTES = 1024 ** 3
NO_NEW_TRANSFER_BYTES = 0
SEEDS = (42, 1042, 2042, 3042, 4042, 5042, 6042, 7042, 8042, 9042)
TASKS = ("synergy", "share")
DIMS = (8, 32)
BUDGETS = (256, 1024)
MODEL_ORDER = (
    "U1", "U2", "A", "B", "C", "D", "F",
    "A_matched", "B_matched", "F_matched",
)
RECOVERED_MODELS = tuple(MODEL_ORDER)
MECHANISM_MODELS = ("B", "C", "D")
CONDITION_ORDER = tuple(
    f"{t}_d{d}_n{b}" for t in TASKS for d in DIMS for b in BUDGETS
)


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canon(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def process_cpu_seconds() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return float(ru.ru_utime + ru.ru_stime)


def children_cpu_seconds() -> float:
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    return float(ru.ru_utime + ru.ru_stime)


def cpu_overhead_snapshot() -> dict[str, float]:
    return {
        "parent_cpu_seconds": process_cpu_seconds(),
        "children_cpu_seconds": children_cpu_seconds(),
        "wall_unix_s": float(time.time()),
    }


def versioned_log(log_dir: Path, base_name: str, text: str) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        p = log_dir / f"{base_name}__v{n:04d}.log"
        if not p.exists():
            p.write_text(text, encoding="utf-8")
            return p
        n += 1


def source_config_path() -> Path:
    return WORKTREE / "acmmm/paper_a/A2S4_FROZEN_EXPERIMENT_CONFIG.json"


def source_receipt_path(name: str) -> Path:
    return PUBLIC_RECEIPT_DIR / name


def diagnostic_config_path() -> Path:
    return WORKTREE / "acmmm/paper_a/A2S4D_DIAGNOSTIC_CONFIG.json"


def diagnostic_freeze_receipt_path() -> Path:
    return PUBLIC_RECEIPT_DIR / "A2S4D_PROTOCOL_FREEZE_RECEIPT.json"


def verify_source_inputs() -> dict[str, Any]:
    required = {
        source_config_path(): SOURCE_CONFIG_SHA,
        source_receipt_path("A2S4_TASK1_FIDELITY_RECEIPT.json"): SOURCE_TASK1_RECEIPT_SHA,
        source_receipt_path("A2S4_TASK2_VERIFICATION_RECEIPT.json"): SOURCE_TASK2_RECEIPT_SHA,
        source_receipt_path("A2S4_PROTOCOL_FREEZE_RECEIPT.json"): SOURCE_FREEZE_RECEIPT_SHA,
        source_receipt_path("A2S4_RUNTIME_PILOT_RECEIPT.json"): SOURCE_PILOT_RECEIPT_SHA,
        source_receipt_path("A2S4_EXPERIMENT_RESULTS_RECEIPT.json"): SOURCE_EXPERIMENT_RECEIPT_SHA,
        source_receipt_path("A2S4_INDEPENDENT_REPLAY_RECEIPT.json"): SOURCE_REPLAY_RECEIPT_SHA,
        source_receipt_path("A2S4_RESOURCE_ACCOUNTING_RECEIPT.json"): SOURCE_RESOURCE_RECEIPT_SHA,
        source_receipt_path("A2S4_FINAL_VERIFICATION_RECEIPT.json"): SOURCE_FINAL_RECEIPT_SHA,
    }
    out: dict[str, Any] = {}
    for p, expected in required.items():
        if not p.is_file():
            raise FileNotFoundError(f"Required A2-S4 source artifact missing: {p}")
        got = sha_file(p)
        if got != expected:
            raise ValueError(f"A2-S4 source hash mismatch for {p.name}: {got} != {expected}")
        out[p.name] = got
    return out
