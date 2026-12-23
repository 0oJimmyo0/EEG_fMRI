"""A2-S6A shared constants and public-safe helper functions."""

from __future__ import annotations

import hashlib
import json
import os
import resource
from pathlib import Path
from typing import Any

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s6a"
)
SOURCE_A2S5_STAGE = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s5"
)

EXPECTED_HEAD = "1a3a87bdd94a89f04502c5c1fff504246f47ba00"
BRANCH = "codex/acmmm-audit"
EMAP_COMMIT = "b14bed3dbb4b2bba417fa4974f113506e596483c"
EMAP_REPO_URL = "https://github.com/jmhessel/EMAP_EMNLP2020/tree/b14bed3dbb4b2bba417fa4974f113506e596483c"
LENGERICH_URL = "https://proceedings.mlr.press/v108/lengerich20a.html"

DATASET_TASKS = ("mosi_lv", "mosi_la", "enrico_sw", "har_ag")
DIMS = (8, 32)
BUDGET_PCT = 100
OUTER_FOLDS = 5
MODEL = "B"
PRACTICAL = 0.005

RESOURCE_CAPS = {
    "cpu_core_hours": 12.0,
    "gpu_hours": 0.0,
    "gpu_count_max": 0,
    "transfer_bytes": 100_000_000,
    "storage_bytes": 2 * (1024 ** 3),
    "package_installs": 0,
}


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canon(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def arr_sha(a: Any) -> str:
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a)).tobytes()).hexdigest()


def stage() -> Path:
    return Path(os.environ.get("A2S6A_STAGE", str(STAGE_DEFAULT)))


def public_receipt_path(name: str) -> Path:
    return PUBLIC_RECEIPT_DIR / name


def config_path() -> Path:
    return WORKTREE / "acmmm/paper_a/A2S6A_FROZEN_ANALYSIS_CONFIG.json"


def process_cpu_seconds() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return float(ru.ru_utime + ru.ru_stime)


def children_cpu_seconds() -> float:
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    return float(ru.ru_utime + ru.ru_stime)
