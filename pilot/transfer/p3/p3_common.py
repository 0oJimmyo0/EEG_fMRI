"""Shared paths, verified imports and receipt helpers for P3."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np

from p3_config import FOLD_SEED

P3_DIR = Path(__file__).resolve().parent
WORKTREE = P3_DIR.parents[2]
ROOT = P3_DIR.parents[4]
P1_DIR = WORKTREE / "pilot/transfer/p1"
P2_DIR = WORKTREE / "pilot/transfer/p2"
T1_DIR = WORKTREE / "pilot/transfer/t1"
PRIVATE = ROOT / ".work/runs/p3-allocation-mechanism"
P1_PRIVATE = ROOT / ".work/runs/p1-paired-allocation"
P2_PRIVATE = ROOT / ".work/runs/p2-allocation-robustness"
P0_ROLE_MANIFEST_SHA256 = (
    "dc542c4fd490ddb9304e3060a8611cabe709d2770369dbe9fcfdd4e1dc9bc120"
)
DATASET_REVISION = "dcec0d2c7fb2e8902b54f5b0245e847667937ea4"


def _ensure_paths() -> None:
    for path in (T1_DIR, P1_DIR, P2_DIR):
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)


_ensure_paths()


def t1_modules():
    """Load verified T1 core/data without writing any cache."""
    _ensure_paths()
    import core as t1_core  # type: ignore

    spec = importlib.util.spec_from_file_location(
        "p3_t1_verified_data", T1_DIR / "data.py"
    )
    if spec is None or spec.loader is None:
        raise ImportError("cannot load verified T1 data module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return t1_core, module


def p2_modules():
    """Load frozen P2 config/sampling modules read-only for the P2-C audit."""
    _ensure_paths()
    import p2_config  # type: ignore
    import p2_sampling  # type: ignore

    return p2_config, p2_sampling


def json_read(path: Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as stream:
        return json.load(stream)


def write_json(path: Path, payload: Any, mode: int = 0o644) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.chmod(temp, mode)
    os.replace(temp, path)
    os.chmod(path, mode)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json_sha256(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return sha256_bytes(text.encode("utf-8"))


def manifest_records_sha256(manifest: dict[str, Any]) -> str:
    payload = json.dumps(
        manifest.get("records"), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return sha256_bytes(payload)


def dependency_versions() -> dict[str, str]:
    import scipy
    import sklearn

    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "interpreter_lexical_path": str(
            ROOT / ".work/env/neurobolt-replication/bin/python"
        ),
    }


def load_training_scans():
    """Load only the authorized 12-participant/15-scan training role.

    A temporary P3-private manifest is used and deleted, so no verified
    P1/P2/D1 manifest is overwritten.
    """
    import uuid

    t1_core, t1_data = t1_modules()
    PRIVATE.mkdir(parents=True, exist_ok=True)
    temporary = PRIVATE / f".p3-recheck-{uuid.uuid4().hex}.json"
    try:
        scans, manifest = t1_data.load_training_scans(ROOT, WORKTREE, temporary)
    finally:
        temporary.unlink(missing_ok=True)
    if t1_data.P0_ROLE_MANIFEST_SHA256 != P0_ROLE_MANIFEST_SHA256:
        raise ValueError("unexpected P0 role manifest revision")
    if len(scans) != 15 or len({s.scan_id for s in scans}) != 15:
        raise ValueError("unexpected training scan count")
    if len({s.participant for s in scans}) != 12:
        raise ValueError("unexpected training participant count")
    t1_core.validate_scan_contract(scans)
    for scan in scans:
        if scan.role != "train":
            raise PermissionError("P3 accepts only training-role scans")
    return scans, manifest


def scans_by_id(scans: Sequence[Any]) -> dict[str, Any]:
    return {scan.scan_id: scan for scan in scans}


def ordered_folds(scans: Sequence[Any]):
    t1_core, _ = t1_modules()
    ids = tuple(scan.scan_id for scan in sorted(scans, key=lambda s: s.scan_id))
    folds = t1_core.outer_folds(ids, seed=FOLD_SEED)
    if len(folds) != 4:
        raise ValueError("P3 requires four outer folds")
    all_people = {s.participant for s in scans}
    seen_held: set[str] = set()
    by_id = scans_by_id(scans)
    for fit_ids, held_ids in folds:
        fit_people = {by_id[sid].participant for sid in fit_ids}
        held_people = {by_id[sid].participant for sid in held_ids}
        if len(fit_people) != 9 or len(held_people) != 3:
            raise ValueError("unexpected outer fold participant counts")
        if fit_people & held_people:
            raise ValueError("outer fold participant leakage")
        if fit_people | held_people != all_people:
            raise ValueError("outer fold participant partition incomplete")
        if seen_held & held_people:
            raise ValueError("held-out participants repeat across folds")
        seen_held |= held_people
        if len(fit_ids) != len(set(fit_ids)) or len(held_ids) != len(set(held_ids)):
            raise ValueError("duplicate scan in outer fold")
    if seen_held != all_people:
        raise ValueError("outer folds do not cover all participants")
    return folds
