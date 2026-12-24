"""A2-S7E shared constants, paths, guards, and public-safe helpers.

Strict-Budget Interaction Learning and Mechanism Study on existing cached
CoMM/Trifeatures ResNet-18 pooled features only.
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
START_HEAD = "31eeb46267506e8f5fc0a1f09d59c467816b6fd2"
BRANCH = "codex/acmmm-audit"

STAGE_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s7e"
)
SOURCE_A2S4_STAGE = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s4"
)
HIST_A2S7D_STAGE = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s7d"
)
HIST_A2S7DR_STAGE = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s7dr"
)

OFFICIAL_REFS = {
    "CoMM": {
        "path": SOURCE_A2S4_STAGE / "refs/CoMM",
        "commit": "f1fc87f889892ac6d61ee31659e0f1c46c249d58",
    },
    "MultiBench": {
        "path": Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/gt0-refs/MultiBench"),
        "commit": "49f9be224f342de005b7f001281f33df4301eb22",
    },
    "EMAP": {
        "path": Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til-refs/EMAP_EMNLP2020"),
        "commit": "b14bed3dbb4b2bba417fa4974f113506e596483c",
    },
}

PRESERVED_HISTORICAL_FILES = (
    "acmmm/paper_a/A2S7CR2_FROZEN_EXPERIMENT_CONFIG.json",
    "acmmm/paper_a/A2S7D_FROZEN_EXPERIMENT_CONFIG.json",
    "acmmm/paper_a/A2S7D_SCIENTIFIC_REPORT.md",
    "acmmm/paper_a/receipts/A2S7D_SCIENTIFIC_RESULTS_RECEIPT.json",
    "acmmm/paper_a/receipts/A2S7D_INDEPENDENT_VERIFICATION_RECEIPT.json",
    "acmmm/paper_a/A2S7DR_FROZEN_AUDIT_CONFIG.json",
    "acmmm/paper_a/A2S7DR_AUDIT_REPORT.md",
    "acmmm/paper_a/receipts/A2S7DR_TASK1_INFERENCE_AUDIT_RECEIPT.json",
    "acmmm/paper_a/receipts/A2S7DR_TASK2_SUPERVISION_AUDIT_RECEIPT.json",
    "acmmm/paper_a/receipts/A2S7DR_TASK3_NEURAL_AUDIT_RECEIPT.json",
    "acmmm/paper_a/receipts/A2S7DR_INDEPENDENT_VERIFICATION_RECEIPT.json",
)

RESOURCE_CAPS = {
    "cpu_core_hours": 32.0,
    "gpu_hours": 12.0,
    "gpu_count_max": 2,
    "new_storage_bytes": 6 * (1024 ** 3),
    "official_reference_transfer_bytes": 100_000_000,
    "package_installs": 0,
}

COMM_SEEDS = (42, 1042, 2042, 3042, 4042, 5042, 6042, 7042, 8042, 9042)
BUDGETS = (256, 512, 1024, 2048, 4096, 8192)
INIT_SEEDS = (42, 1042, 2042)
INNER_FOLDS = 3
DIM = 32
PRACTICAL_MARGIN = 0.005
ALPHA = 0.05
MIN_FOLD_POS = 2

# Prespecified EMAP budgets (chosen prospectively before outcome observation)
EMAP_BUDGETS = (512, 2048, 8192)
REP_DIAG_BUDGETS = (1024, 4096, 8192)

BILIN_LAM_GRID = (1e-1, 1.0, 10.0, 100.0, 1000.0)
BILIN_SEP_ADD_GRID = (1.0, 10.0, 100.0)
BILIN_SEP_INT_GRID = (1e-1, 1.0, 10.0, 100.0)
RANK_VALUES = (2, 4, 8, 16)
FACTOR_LAM_GRID = (1e-2, 1e-1, 1.0, 10.0)
NEURAL_HP_GRID = ((3e-3, 1e-4), (3e-3, 1e-2), (1e-3, 1e-4), (1e-3, 1e-2))


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def arr_sha(a: Any) -> str:
    import numpy as np

    return hashlib.sha256(np.ascontiguousarray(np.asarray(a)).tobytes()).hexdigest()


def stage(path: Path | None = None) -> Path:
    return Path(path) if path is not None else Path(os.environ.get("A2S7E_STAGE", str(STAGE_DEFAULT)))


def config_path() -> Path:
    return WORKTREE / "acmmm/paper_a/A2S7E_FROZEN_EXPERIMENT_CONFIG.json"


def seed_code(*parts: int) -> int:
    import numpy as np

    return int(np.random.SeedSequence([0xA2, 0x57, 0xE0] + [int(p) for p in parts]).generate_state(1)[0])


def dir_bytes(path: Path) -> int:
    path = Path(path)
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.exists() else 0


def process_cpu_seconds() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return float(ru.ru_utime + ru.ru_stime)
