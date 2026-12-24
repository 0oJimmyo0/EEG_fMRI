"""A2-S7C-R2 shared constants, paths, guards and public-safe helpers."""

from __future__ import annotations

import hashlib
import json
import os
import resource
from pathlib import Path
from typing import Any, Iterable

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
AUDIT_START_HEAD = "36c85dcee5d827bf2f20429374c756605971b89d"
BRANCH = "codex/acmmm-audit"
STAGE_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s7cr2"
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
SOURCE_A2S7C_STAGE = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s7c"
)
SOURCE_A2S7CR_STAGE = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s7cr"
)
SOURCE_A2S7A_STAGE = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s7a"
)

RESOURCE_CAPS = {
    "cpu_core_hours": 24.0,
    "gpu_hours": 8.0,
    "gpu_count_max": 2,
    "new_storage_bytes": 4 * (1024 ** 3),
    "official_reference_transfer_bytes": 100_000_000,
    "package_installs": 0,
}
CORRECTION_VERSION = "a2s7cr2_comm_v2"
PRACTICAL = 0.005
PRIMARY_DIM = 32
INIT_SEEDS = (42, 1042, 2042)
COMM_SEEDS = (42, 1042, 2042, 3042, 4042, 5042, 6042, 7042, 8042, 9042)
COMM_TASKS = ("comm_share", "comm_synergy")
COMM_TASK_TO_INNER = {"comm_share": "share", "comm_synergy": "synergy"}
ARCHS = ("U1", "U2", "ADD", "CONCAT", "RES", "LRTF", "MIF")
HP_GRID = ((1e-2, 0.0), (1e-2, 1e-4), (1e-3, 0.0), (1e-3, 1e-4))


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
    path.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")


def canon(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def arr_sha(a: Any) -> str:
    import numpy as np

    return hashlib.sha256(np.ascontiguousarray(np.asarray(a)).tobytes()).hexdigest()


def stage(path: Path | None = None) -> Path:
    return Path(path) if path is not None else Path(os.environ.get("A2S7CR2_STAGE", str(STAGE_DEFAULT)))


def config_path() -> Path:
    return WORKTREE / "acmmm/paper_a/A2S7CR2_FROZEN_EXPERIMENT_CONFIG.json"


def process_cpu_seconds() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return float(ru.ru_utime + ru.ru_stime)


def children_cpu_seconds() -> float:
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    return float(ru.ru_utime + ru.ru_stime)


def dir_bytes(path: Path) -> int:
    path = Path(path)
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.exists() else 0


def assert_isolated_output(path: Path, allowed_root: Path) -> Path:
    """Fail closed unless output path resolves inside the A2-S7C-R2 stage."""
    allowed = Path(allowed_root).resolve()
    resolved = Path(path).resolve()
    try:
        resolved.relative_to(allowed)
    except ValueError as exc:
        raise RuntimeError(f"output path outside isolated stage: {resolved} not under {allowed}") from exc
    return resolved


def safe_write_json(path: Path, obj: Any, allowed_root: Path) -> None:
    p = assert_isolated_output(Path(path), allowed_root)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")


def setup_torch_determinism_cpu(threads: int = 1) -> None:
    import torch

    torch.set_num_threads(int(threads))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def tree_manifest(root: Path) -> dict[str, str]:
    root = Path(root)
    out: dict[str, str] = {}
    if not root.exists():
        return out
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[str(p.relative_to(root))] = sha_file(p)
    return out
