"""A2-S5 shared constants and public-safe helper functions."""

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
STAGE_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s5"
)
SOURCE_A2S4D = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s4d"
)
SOURCE_A2S4 = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s4"
)

EXPECTED_HEAD = "cb7bf98c01a6d8a2b02c934d11893f6f90b7a122"
BRANCH = "codex/acmmm-audit"
REMOTE_NAME = "origin"

# Source A2-S4D closeout pins.
A2S4D_INDEPENDENT_RECEIPT_SHA = "e74f5fa6c5d239a43cdd80ea89736bfd872071723b73f1727484f40f764800e9"
A2S4D_RESOURCE_RECEIPT_SHA = "9bc88cc1a1ff349ffb56ddbd0fdafd9f6af980afd2f10fcba0b839cc5f469cbe"
A2S4D_FINAL_RECEIPT_SHA = "3fee1337d5c4c2e94d65858c452351f4a50d13fc8c9a43d8b2c72f8d4c953eab"

SEEDS = (42, 1042, 2042, 3042, 4042)
MODELS = ("U1", "U2", "A", "B", "C", "D", "F")
DATASET_TASKS = ("mosi_lv", "mosi_la", "enrico_sw", "har_ag")
FULL_DIMS = (4, 8, 16, 32)
FULL_BUDGET_PCTS = (25, 50, 100)
REDUCED_DIMS = (8, 32)
REDUCED_BUDGET_PCTS = (50, 100)
OUTER_FOLDS = 5
INNER_FOLDS = 3
LAM_GRID = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)
import numpy as _np
MATCHED_LAM_GRID = tuple(sorted(set(float(x) for x in LAM_GRID) |
                                set(float(x) for x in _np.geomspace(0.01, 100000.0, 30))))
assert len(MATCHED_LAM_GRID) == 36, len(MATCHED_LAM_GRID)

RESOURCE_CAPS = {
    "cpu_core_hours": 48.0,
    "gpu_hours": 4.0,
    "gpu_count_max": 2,
    "transfer_bytes": 2_000_000_000,
    "storage_bytes": 8 * (1024 ** 3),
}


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canon(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def arr_sha(a: Any) -> str:
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a)).tobytes()).hexdigest()


def process_cpu_seconds() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return float(ru.ru_utime + ru.ru_stime)


def children_cpu_seconds() -> float:
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    return float(ru.ru_utime + ru.ru_stime)


def versioned_log(log_dir: Path, base_name: str, text: str) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        p = log_dir / f"{base_name}__v{n:04d}.log"
        if not p.exists():
            p.write_text(text, encoding="utf-8")
            return p
        n += 1


def stage() -> Path:
    return Path(os.environ.get("A2S5_STAGE", str(STAGE_DEFAULT)))


def public_receipt_path(name: str) -> Path:
    return PUBLIC_RECEIPT_DIR / name


def config_path() -> Path:
    return WORKTREE / "acmmm/paper_a/A2S5_FROZEN_EXPERIMENT_CONFIG.json"
