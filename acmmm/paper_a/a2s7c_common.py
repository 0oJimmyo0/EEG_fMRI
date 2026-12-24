"""A2-S7C shared constants, pins and public-safe helpers.

Scope: matched nonlinear fusion architectures and teacher-quality validation
on existing qualified development data/cached CoMM features only. No new
datasets, feature extraction, backbone training, sealed access, or installs.
"""

from __future__ import annotations

import hashlib
import json
import os
import resource
from pathlib import Path
from typing import Any

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
FIG_DIR = WORKTREE / "acmmm/paper_a/figures"
STAGE_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s7c"
)
SOURCE_A2S4_STAGE = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s4"
)
SOURCE_A2S5_STAGE = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s5"
)
SOURCE_A2S6B_STAGE = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s6b"
)
SOURCE_A2S6B_REFS = SOURCE_A2S6B_STAGE / "refs"

EXPECTED_HEAD = "01634a8aca5cb04c590392a5b5c1e50e30bd708a"
BRANCH = "codex/acmmm-audit"
REMOTE_NAME = "origin"

# Pinned official references.
EMAP_COMMIT = "b14bed3dbb4b2bba417fa4974f113506e596483c"
EMAP_PY_SHA = "7596430f0e66883bde53310c8c85ca15809abfdaa5e2f99db638248ebc82014e"
EMAP_URL = "https://github.com/jmhessel/EMAP_EMNLP2020"
MULTIBENCH_COMMIT = "49f9be224f342de005b7f001281f33df4301eb22"
MULTIBENCH_COMMON_FUSIONS_SHA = "f2ac6316a519cb8d2de98db5d3af0180e3899a6480fb948272f08b126ffcd1fb"
MULTIBENCH_URL = "https://github.com/pliang279/MultiBench/tree/49f9be224f342de005b7f001281f33df4301eb22"
COMM_COMMIT = "f1fc87f889892ac6d61ee31659e0f1c46c249d58"
COMM_URL = "https://github.com/Duplums/CoMM"

# Existing qualified data / initialization design.
A2S5_TASKS = ("mosi_lv", "mosi_la", "enrico_sw", "har_ag")
COMM_TASKS = ("comm_share", "comm_synergy")
COMM_TASK_TO_INNER = {"comm_share": "share", "comm_synergy": "synergy"}
ALL_TASKS = ("comm_share", "comm_synergy", "mosi_lv", "mosi_la", "enrico_sw", "har_ag")
COMM_GENERATION_SEEDS = (42, 1042, 2042, 3042, 4042, 5042, 6042, 7042, 8042, 9042)
COMM_BUDGET = 1024
A2S5_BUDGET = "100"
PRIMARY_DIM = 32
OUTER_FOLDS = 5
INNER_FOLDS = 3
INIT_SEEDS = (42, 1042, 2042)
INNER_SELECTION_SEED = 20261223

ARCHS = ("U1", "U2", "ADD", "CONCAT", "RES", "LRTF", "MIF")
INTERACTION_ARCHS = ("CONCAT", "RES", "LRTF", "MIF")
CONTROL_ARCHS = ("U1", "U2", "ADD")
FULL_MODELS = ("ADD", "CONCAT", "RES", "LRTF", "MIF")
PROJECTIONS = ("D1", "D2", "D3", "D4")
CONDS = ("FULL", "D1", "D2", "D3", "D4")

# Shared training / capacity matching constants.
ENCODER_WIDTH = 11
HP_GRID = ((1e-2, 0.0), (1e-2, 1e-4), (1e-3, 0.0), (1e-3, 1e-4))
MAX_EPOCHS = 240
PATIENCE = 30
PRACTICAL = 0.005
EMAP_MAX_PAIRS = 131072

# Prospective teacher-quality strata from training-only inner-CV validation.
COMPETITIVE_MARGIN = 0.0
UNSTABLE_RANGE_NATS = 0.01
UNSTABLE_EPOCH_CAP_MARGIN = 1

RESOURCE_CAPS = {
    "cpu_core_hours": 24.0,
    "gpu_hours": 12.0,
    "gpu_count_max": 2,
    "transfer_bytes": 200_000_000,
    "storage_bytes": 4 * (1024 ** 3),
    "package_installs": 0,
}

PINNED_HISTORICAL_PUBLIC = {
    "A2S4_FROZEN_EXPERIMENT_CONFIG.json": "9884be764deaf8e1632330da9e56f45a3eccdebef64945a84264e96637883a65",
    "A2S5_FROZEN_EXPERIMENT_CONFIG.json": "ffaccd57571fcbf1419626ffb23b5d685ba96da9c12d9d6f9c6177beba654100",
    "A2S6B_FROZEN_EXPERIMENT_CONFIG.json": "697b5e2711a6f78ae6d88c4e4e330bc7e11174ab3d9e78fed2381130b84eb9cb",
    "A2S7A_FROZEN_ANALYSIS_CONFIG.json": "01be9d6ecaecdd0e112808da070ac81b58bb369f3c8827b030a09b55c58715ba",
    "A2S7B_FROZEN_EXPERIMENT_CONFIG.json": "d21ae303c263ad0f0201fb42bdee157c01cb82df8135efe04f5486b99b8ce447",
    "A2S7B_SCIENTIFIC_REPORT.md": "61a5f2661b564005bf4dd098ffbc072db6f4e81be91f2d2ba53303ad59aee208",
    "receipts/A2S7B_FINAL_VERIFICATION_RECEIPT.json": "9e0dbb13f20e4f768e9a5a0803204d66b09e92771c661825e1fd8c5cd7e2b138",
}

PINNED_OFFICIAL_FILES = {
    "EMAP_EMNLP2020/emap.py": EMAP_PY_SHA,
    "MultiBench_fusion_reference/fusions/common_fusions.py": MULTIBENCH_COMMON_FUSIONS_SHA,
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
    return Path(os.environ.get("A2S7C_STAGE", str(STAGE_DEFAULT)))


def config_path() -> Path:
    return WORKTREE / "acmmm/paper_a/A2S7C_FROZEN_EXPERIMENT_CONFIG.json"


def process_cpu_seconds() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return float(ru.ru_utime + ru.ru_stime)


def children_cpu_seconds() -> float:
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    return float(ru.ru_utime + ru.ru_stime)


def dir_bytes(path: Path) -> int:
    path = Path(path)
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.exists() else 0
