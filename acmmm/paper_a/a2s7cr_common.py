"""A2-S7C-R shared constants, pins and public-safe helpers."""

from __future__ import annotations

import hashlib
import json
import os
import resource
from pathlib import Path
from typing import Any, Iterable

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
AUDIT_START_HEAD = "42e644cbfd0d1b9f7134f92a35830a767e0dedf2"
BRANCH = "codex/acmmm-audit"
STAGE_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s7cr"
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
SOURCE_A2S7A_STAGE = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a2s7a"
)

RESOURCE_CAPS = {
    "cpu_core_hours": 20.0,
    "gpu_hours": 6.0,
    "gpu_count_max": 2,
    "new_storage_bytes": 3 * (1024 ** 3),
    "official_reference_transfer_bytes": 100_000_000,
}
PRACTICAL = 0.005
PRIMARY_DIM = 32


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
    return Path(path) if path is not None else Path(os.environ.get("A2S7CR_STAGE", str(STAGE_DEFAULT)))


def config_path() -> Path:
    return WORKTREE / "acmmm/paper_a/A2S7CR_FROZEN_AUDIT_CONFIG.json"


def process_cpu_seconds() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return float(ru.ru_utime + ru.ru_stime)


def children_cpu_seconds() -> float:
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    return float(ru.ru_utime + ru.ru_stime)


def dir_bytes(path: Path) -> int:
    path = Path(path)
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.exists() else 0


def manifest_tree(root: Path, rel_base: Path | None = None, skip_dirs: Iterable[str] = ()) -> dict[str, str]:
    root = Path(root)
    out: dict[str, str] = {}
    skip = set(skip_dirs)
    if not root.exists():
        return out
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(rel_base if rel_base is not None else root))
        if any(part in skip for part in p.parts):
            continue
        out[rel] = sha_file(p)
    return out


def setup_torch_determinism() -> None:
    import torch

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
