"""A2-S6B shared constants and public-safe helpers."""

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
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s6b"
)
SOURCE_A2S5_STAGE = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s5"
)
SOURCE_A2S6A_STAGE = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s6a"
)

EXPECTED_HEAD = "92c76d52518dffee9996c3ab4593c1cae3a484af"
BRANCH = "codex/acmmm-audit"
MULTIBENCH_COMMIT = "49f9be224f342de005b7f001281f33df4301eb22"
MULTIBENCH_URL = "https://github.com/pliang279/MultiBench/tree/49f9be224f342de005b7f001281f33df4301eb22"
MULTIBENCH_OFFICIAL_FILE_SHA = "f2ac6316a519cb8d2de98db5d3af0180e3899a6480fb948272f08b126ffcd1fb"
EMAP_COMMIT = "b14bed3dbb4b2bba417fa4974f113506e596483c"
EMAP_PY_SHA = "7596430f0e66883bde53310c8c85ca15809abfdaa5e2f99db638248ebc82014e"
LENGERICH_URL = "https://proceedings.mlr.press/v108/lengerich20a.html"

DATASET_TASKS = ("mosi_lv", "mosi_la", "enrico_sw", "har_ag")
DIMS = (32, 8)
PRIMARY_DIM = 32
BUDGET_PCT = 100
OUTER_FOLDS = 5
INNER_FOLDS = 3
INIT_SEEDS = (42, 1042, 2042)
INNER_SELECTION_SEED = 20261223
ARCHS = ("U1", "U2", "ADD", "CONCAT", "LRTF", "MIF")
FULL_MODELS = ("ADD", "CONCAT", "LRTF", "MIF")
INTERACTION_MODELS = ("CONCAT", "LRTF", "MIF")
PROJECTIONS = ("D1", "D2", "D3", "D4")
HP_GRID = ((1e-2, 0.0), (1e-2, 1e-4), (1e-3, 0.0), (1e-3, 1e-4))
MAX_EPOCHS = 240
PATIENCE = 30
PRACTICAL = 0.005

RESOURCE_CAPS = {
    "cpu_core_hours": 24.0,
    "gpu_hours": 12.0,
    "gpu_count_max": 2,
    "transfer_bytes": 200_000_000,
    "storage_bytes": 4 * (1024 ** 3),
    "package_installs": 0,
}


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def canon(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def arr_sha(a: Any) -> str:
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a)).tobytes()).hexdigest()


def stage() -> Path:
    return Path(os.environ.get("A2S6B_STAGE", str(STAGE_DEFAULT)))


def config_path() -> Path:
    return WORKTREE / "acmmm/paper_a/A2S6B_FROZEN_EXPERIMENT_CONFIG.json"


def process_cpu_seconds() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return float(ru.ru_utime + ru.ru_stime)


def children_cpu_seconds() -> float:
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    return float(ru.ru_utime + ru.ru_stime)
