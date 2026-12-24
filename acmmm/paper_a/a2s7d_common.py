"""A2-S7D shared constants, paths, guards, and public-safe helpers.

Cross-Modal Relationship Learnability and Supervision Audit on existing
qualified CoMM/Trifeatures cached ResNet-18 features and metadata only.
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
START_HEAD = "76a8e718793b48162ce4b53ac44558c9fe59f906"
BRANCH = "codex/acmmm-audit"

STAGE_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s7d"
)
SOURCE_A2S4_STAGE = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s4"
)
SOURCE_A2S7CR2_STAGE = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s7cr2"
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

RESOURCE_CAPS = {
    "cpu_core_hours": 24.0,
    "gpu_hours": 10.0,
    "gpu_count_max": 2,
    "new_storage_bytes": 4 * (1024 ** 3),
    "official_reference_transfer_bytes": 100_000_000,
    "package_installs": 0,
}

COMM_SEEDS = (42, 1042, 2042, 3042, 4042, 5042, 6042, 7042, 8042, 9042)
BUDGETS = (256, 1024, 4096)
INIT_SEEDS = (42, 1042, 2042)
CV_FOLDS = 3
VAL_PAIRS_PER_FOLD = 1024
PRIMARY_DIM = 32
PRACTICAL_MARGIN = 0.005
ATTRS = ("texture", "color", "shape")
N_ATTR_CLASSES = 10
ALPHA = 0.05

ARCHS = ("U1", "U2", "ADD", "CONCAT", "RES", "LRTF", "MIF")
INTERACTION_ARCHS = ("CONCAT", "RES", "LRTF", "MIF")
REGIME_NAMES = ("natural", "balanced_prior_corrected")
SPACES = ("d32", "raw")

# Attribute-probe regularization grid (source-disjoint 3-fold CV on train images)
PROBE_C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)
# Relation-model (10x10 table / bilinear logistic) L2 regularization grid (inner CV)
REL_C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)
# Full feature bilinear logistic L2 grid (inner CV)
FEAT_BILIN_LAM_GRID = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)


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
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def canon(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def arr_sha(a: Any) -> str:
    import numpy as np

    return hashlib.sha256(np.ascontiguousarray(np.asarray(a)).tobytes()).hexdigest()


def stage(path: Path | None = None) -> Path:
    return Path(path) if path is not None else Path(os.environ.get("A2S7D_STAGE", str(STAGE_DEFAULT)))


def config_path() -> Path:
    return WORKTREE / "acmmm/paper_a/A2S7D_FROZEN_EXPERIMENT_CONFIG.json"


def assert_isolated_output(path: Path, allowed_root: Path) -> Path:
    allowed = Path(allowed_root).resolve()
    resolved = Path(path).resolve()
    try:
        resolved.relative_to(allowed)
    except ValueError as exc:
        raise RuntimeError(f"output path outside isolated stage: {resolved} not under {allowed}") from exc
    return resolved


def atomic_npz(path: Path, allowed_root: Path, **arrays: Any) -> None:
    import numpy as np

    p = assert_isolated_output(Path(path), allowed_root)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.stem + f".tmp{os.getpid()}" + p.suffix)
    np.savez(tmp, **arrays)
    os.replace(tmp, p)


def atomic_json(path: Path, obj: Any, allowed_root: Path) -> None:
    p = assert_isolated_output(Path(path), allowed_root)
    write_json(p, obj)


def process_cpu_seconds() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return float(ru.ru_utime + ru.ru_stime)


def children_cpu_seconds() -> float:
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    return float(ru.ru_utime + ru.ru_stime)


def dir_bytes(path: Path) -> int:
    path = Path(path)
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.exists() else 0


def seed_code(*parts: int) -> int:
    import numpy as np

    seq = [0xA2, 0x57, 0xD0] + [int(p) for p in parts]
    return int(np.random.SeedSequence(seq).generate_state(1)[0])
