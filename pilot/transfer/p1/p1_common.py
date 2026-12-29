"""Shared paths, hashing, metadata and verified T1 imports for P1."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Any


WORKTREE = Path(__file__).resolve().parents[3]
ROOT = Path(__file__).resolve().parents[5]
T1_DIR = WORKTREE / "pilot/transfer/t1"
PRIVATE = ROOT / ".work/runs/p1-paired-allocation"
P0_ROLE_MANIFEST_SHA256 = (
    "dc542c4fd490ddb9304e3060a8611cabe709d2770369dbe9fcfdd4e1dc9bc120"
)
DATASET_REVISION = "dcec0d2c7fb2e8902b54f5b0245e847667937ea4"


def _ensure_t1_path() -> None:
    text = str(T1_DIR)
    if text not in sys.path:
        sys.path.insert(0, text)


_ensure_t1_path()


def t1_modules():
    """Load the verified T1 core/data modules without writing any cache."""
    if str(T1_DIR) not in sys.path:
        sys.path.insert(0, str(T1_DIR))
    import core as t1_core  # type: ignore

    spec = importlib.util.spec_from_file_location("p1_t1_verified_data", T1_DIR / "data.py")
    if spec is None or spec.loader is None:
        raise ImportError("cannot load verified T1 data module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return t1_core, module


def sha256_file(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_read(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def write_json(path: Path, payload: Any, mode: int = 0o600) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n")
    os.chmod(temp, mode)
    os.replace(temp, path)


def write_json_public(path: Path, payload: Any) -> None:
    write_json(path, payload, mode=0o644)


def compact_metric(metric: dict[str, Any]) -> dict[str, Any]:
    return {
        key: (value.tolist() if hasattr(value, "tolist") else value)
        for key, value in metric.items()
    }
