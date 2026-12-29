"""Shared paths, hashing and T1-compatible metric helpers for D1."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np


WORKTREE = Path(__file__).resolve().parents[3]
ROOT = Path(__file__).resolve().parents[5]
T1_DIR = WORKTREE / "pilot/transfer/t1"
PRIVATE = ROOT / ".work/runs/d1-supervised-diagnosis"
SUPPORT = np.arange(33, 534, dtype=np.int64)  # frames 33..533 inclusive
SUPPORT_SLICE = slice(33, 534)
CHANNELS = (
    "FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T7", "T8", "P7", "P8", "FPZ", "FZ", "CZ", "PZ",
    "POZ", "OZ", "FT9", "FT10", "TP9", "TP10",
)
CBRAMOD_REVISION = "b9e961003214326972c567eff390e75b0287e32a"
CBRAMOD_CHECKPOINT_SHA256 = "0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178"
LABRAM_CHECKPOINT_SHA256 = "7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c"
DATASET_REVISION = "dcec0d2c7fb2e8902b54f5b0245e847667937ea4"


def _ensure_paths() -> None:
    paths = [
        WORKTREE / "pilot",
        WORKTREE / "pilot/stage_c",
        WORKTREE / "pilot/stage_d",
        WORKTREE / "pilot/icme",
        T1_DIR,
        ROOT / ".work/working/CBraMod",
        ROOT / ".work/env/neurobolt-extras",
        ROOT / ".work/env/unebolt-yaml",
    ]
    # Insert in reverse so the earliest listed directory has highest priority
    # and UnEBOLT's ``models`` package never shadows CBraMod's.
    for path in reversed(paths):
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)


_ensure_paths()


def t1_modules():
    """Import the verified T1 implementation without clobbering D1 modules."""
    if str(T1_DIR) not in sys.path:
        sys.path.insert(0, str(T1_DIR))
    import core as t1_core  # type: ignore
    spec = importlib.util.spec_from_file_location("t1_verified_data", T1_DIR / "data.py")
    if spec is None or spec.loader is None:
        raise ImportError("cannot load verified T1 data module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return t1_core, module


def sha256_file(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_read(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n")
    os.chmod(temp, 0o600)
    os.replace(temp, path)


def write_json_public(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n")
    os.replace(temp, path)


def split_and_files() -> tuple[dict[str, list[str]], dict[str, Any]]:
    split = json_read(ROOT / ".work/runs/neurobolt-round2/split.json")
    metadata = json_read(ROOT / ".work/data/neurobolt-release.json")
    if metadata.get("sha") != DATASET_REVISION:
        raise ValueError("unexpected NeuroBOLT release revision")
    return split, {entry["rfilename"]: entry for entry in metadata["siblings"]}


def seed_everything(seed: int) -> None:
    import random
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def participant_macro_nmse(
    predictions: Mapping[str, np.ndarray],
    scan_ids: Sequence[str],
    targets: Mapping[str, np.ndarray],
    train_mean: np.ndarray,
    train_variance: np.ndarray,
    support: np.ndarray = SUPPORT,
) -> float:
    """Participant-macro, ROI-macro normalized MSE using T1 definitions."""
    by_person: dict[str, list[float]] = {}
    for scan_id in scan_ids:
        pred = np.asarray(predictions[scan_id], dtype=np.float64)
        target = np.asarray(targets[scan_id], dtype=np.float64)[support]
        if pred.shape != target.shape or pred.shape[1] != len(train_mean):
            raise ValueError("prediction/target shape mismatch")
        residual = target - pred
        mse_roi = np.mean(residual ** 2, axis=0)
        value = float(np.mean(mse_roi / train_variance))
        by_person.setdefault(scan_id.split("-", 1)[0], []).append(value)
    if not by_person:
        raise ValueError("no validation scans")
    return float(np.mean([np.mean(rows) for _, rows in sorted(by_person.items())]))
