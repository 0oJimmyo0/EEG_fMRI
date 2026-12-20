#!/usr/bin/env python3
"""CMJ-0B partition, sealed-access and separate label-file access guards."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_CMJ0A = _HERE.parent / "cmj0a"
if str(_CMJ0A) not in sys.path:
    sys.path.insert(0, str(_CMJ0A))
from sealed_guard import SealedGuard, SealedAccessError, default_manifest_path  # noqa: E402

PROTOCOL_PATH = _HERE / "CMJ_0B_PROTOCOL_FROZEN.json"
DEFAULT_CACHE_ROOT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0b/cache")
DEFAULT_PRIVATE_ROOT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0b")


def load_guard() -> SealedGuard:
    return SealedGuard(default_manifest_path())


def protocol() -> dict:
    return json.loads(PROTOCOL_PATH.read_text())


def protocol_sha256() -> str:
    return hashlib.sha256(PROTOCOL_PATH.read_bytes()).hexdigest()


def assert_authorized_subject(subject_id: str, guard: SealedGuard | None = None) -> str:
    guard = guard or load_guard()
    guard.assert_authorized_subject(subject_id)
    return guard.partition_of(subject_id)


def labels_path(cache_root: str | Path, split: str, subject_id: str) -> Path:
    if split not in ("source_train", "validation", "dev_test"):
        raise SealedAccessError(f"invalid split: {split}")
    return Path(cache_root) / split / "labels" / f"{subject_id}.npy"


def signals_path(cache_root: str | Path, split: str, subject_id: str) -> Path:
    if split not in ("source_train", "validation", "dev_test"):
        raise SealedAccessError(f"invalid split: {split}")
    return Path(cache_root) / split / "signals" / f"{subject_id}.h5"


def read_labels(cache_root: str | Path, split: str, subject_id: str, *, allow_dev_test_labels: bool = False,
                guard: SealedGuard | None = None) -> np.ndarray:
    """Read separate label file; dev_test labels fail closed unless explicit eval flag is supplied."""
    guard = guard or load_guard()
    guard.raise_if_sealed(subject_id)
    if guard.partition_of(subject_id) != split:
        raise SealedAccessError(f"subject {subject_id} is not in partition {split}")
    if split == "dev_test" and not allow_dev_test_labels:
        raise SealedAccessError("DEV_TEST LABELS ISOLATED: explicit allow_dev_test_labels=True required only for frozen evaluation")
    p = labels_path(cache_root, split, subject_id)
    if not p.is_file():
        raise FileNotFoundError(p)
    arr = np.load(p, allow_pickle=False)
    if arr.dtype != np.int8 or arr.ndim != 1:
        raise ValueError(f"unexpected label array shape/dtype {arr.shape}/{arr.dtype}")
    return arr
