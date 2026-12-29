"""ICME-R6 R6.6 shared contract/loaders for E4 matched-random extension.

Reuses the exact frozen E4 B720 public allocation manifest and frozen
p6b1_fitting/e4_temporal_block implementation; adds only random-encoder cache
loading/compatibility verification and the ten existing P6-C random encoder IDs.
No new feature extraction or random initialization.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
import numpy as np

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
OLD = WT / "pilot/transfer/icme_internal"
ICME_DIR = OLD
if str(ICME_DIR) not in sys.path:
    sys.path.insert(0, str(ICME_DIR))
import e4_temporal_block as e4  # noqa: E402

SEEDS = (11, 23, 47, 89, 137)
ARCHS = ("F1", "F2")
ENCODER_IDS = tuple(f"{a}_random_seed{s}" for a in ARCHS for s in SEEDS)
EXPECTED_DIM = 800
SUPPORT_FIRST = 33
SUPPORT_LAST = 533
SUPPORT_COUNT = 501
BUDGET = 720
UNIVERSES = 4
DRAWS = 12
CONDITIONS = ("A", "B", "C")
ARMS = ("A", "C")
E4_PUBLIC_MANIFEST_SHA256 = "17184cc752cac0f672ed276eb2448e1511d8db7371a5ad29a942199331ec8264"
E4_TEMPORAL_BLOCK_SHA256 = "3a8e688a8214d10a6e2b6b179a54e8fa2fcfc01ca950eb3cfd3af57d2b22247f"


class R6Error(RuntimeError):
    pass


def p6c_private_root() -> Path:
    v = os.environ.get("P6C_PRIVATE_ROOT")
    if not v:
        raise R6Error("P6C_PRIVATE_ROOT required")
    p = Path(v).resolve()
    if not p.is_dir():
        raise R6Error("P6C_PRIVATE_ROOT missing")
    return p


def r6_private_root(create: bool = False) -> Path:
    v = os.environ.get("ICME_R6_PRIVATE_ROOT")
    if not v:
        raise R6Error("ICME_R6_PRIVATE_ROOT required")
    p = Path(v)
    if p.exists() and p.is_symlink():
        raise R6Error("private root symlink rejected")
    if create:
        p.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not p.is_dir():
        raise R6Error("ICME_R6_PRIVATE_ROOT missing")
    return p.resolve()


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def verify_frozen_e4_implementation() -> None:
    p = OLD / "e4_temporal_block.py"
    if e4.sha256_file(p) != E4_TEMPORAL_BLOCK_SHA256:
        raise R6Error("frozen e4_temporal_block.py hash mismatch")
    if e4.sha256_file(OLD / "ICME_R2B_R4_E4_ALLOCATIONS.json") != E4_PUBLIC_MANIFEST_SHA256:
        raise R6Error("frozen E4 manifest hash mismatch")


def load_e4_public_manifest() -> dict[str, Any]:
    p = OLD / "ICME_R2B_R4_E4_ALLOCATIONS.json"
    if e4.sha256_file(p) != E4_PUBLIC_MANIFEST_SHA256:
        raise R6Error("frozen E4 public manifest hash mismatch")
    return load_json(p)


def load_private_binding() -> dict[str, Any]:
    v = os.environ.get("ICME_INTERNAL_PRIVATE_ROOT")
    if not v:
        raise R6Error("ICME_INTERNAL_PRIVATE_ROOT required for E4 private binding")
    p = Path(v).resolve() / "e4_allocation_private_binding.json"
    if not p.is_file() or p.is_symlink():
        raise R6Error("frozen E4 private binding missing")
    b = load_json(p)
    if b.get("schema") != "icme-r2b-r4-e4-private-role-binding-v1":
        raise R6Error("E4 private binding schema invalid")
    return b


def load_random_feature_caches(aliases: list[str]) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    """Verify all 15 scans x 10 existing P6-C random encoder caches; load features in memory."""
    root = p6c_private_root() / "features"
    if not root.is_dir():
        raise R6Error("P6-C feature cache root missing")
    out: dict[str, dict[str, np.ndarray]] = {a: {} for a in sorted(aliases)}
    summary = {"scans": 0, "encoders": 0, "files": 0, "bytes": 0, "architectures": {}, "seeds": list(SEEDS)}
    expected_support = np.arange(SUPPORT_FIRST, SUPPORT_LAST + 1, dtype=np.int64)
    for alias in sorted(aliases):
        if not alias.startswith("scan_"):
            raise R6Error("non-anonymized scan alias")
        d = root / alias
        if not d.is_dir() or d.is_symlink():
            raise R6Error(f"feature dir missing {alias}")
        summary["scans"] += 1
        for enc in ENCODER_IDS:
            npz = d / f"{enc}.npz"
            meta_p = d / f"{enc}.meta.json"
            if not npz.is_file() or not meta_p.is_file():
                raise R6Error(f"missing random cache {alias}/{enc}")
            meta = load_json(meta_p)
            required = {
                "schema": "p6c-random-feature-cache-v1", "alias": alias, "encoder_id": enc,
                "architecture": enc.split("_")[0], "seed": int(enc.split("seed")[1]),
                "target_source_opened": False, "checkpoint_loaded": False,
                "pretrained_state_loaded": False, "dtype": "float32",
                "shape": [SUPPORT_COUNT, EXPECTED_DIM],
                "support_frames_first_last": [SUPPORT_FIRST, SUPPORT_LAST],
                "support_start": SUPPORT_FIRST, "support_stop": SUPPORT_LAST,
            }
            for k, v in required.items():
                if meta.get(k) != v:
                    raise R6Error(f"meta {k} mismatch {alias}/{enc}: {meta.get(k)!r} != {v!r}")
            if meta.get("variant") != f"{meta['architecture']}_ordered":
                raise R6Error("random cache variant pooling contract mismatch")
            if npz.stat().st_size != int(meta.get("bytes", -1)) or e4.sha256_file(npz) != meta.get("sha256"):
                raise R6Error(f"cache size/sha mismatch {alias}/{enc}")
            with np.load(npz, allow_pickle=False) as z:
                if set(z.files) != {"features", "support_frames"}:
                    raise R6Error("random cache npz keys invalid")
                feat = np.asarray(z["features"])
                sup = np.asarray(z["support_frames"])
                if feat.shape != (SUPPORT_COUNT, EXPECTED_DIM) or feat.dtype != np.float32 or not np.isfinite(feat).all():
                    raise R6Error("random feature array shape/dtype/finite invalid")
                if sup.shape != (SUPPORT_COUNT,) or not np.array_equal(sup, expected_support):
                    raise R6Error("random support frames mismatch")
                out[alias][enc] = feat
            summary["files"] += 2
            summary["bytes"] += npz.stat().st_size
        summary["encoders"] = len(ENCODER_IDS)
    summary["architectures"] = {a: sum(1 for e in ENCODER_IDS if e.startswith(a + "_")) for a in ARCHS}
    return out, summary


def load_targets_and_reference_variances(private_binding: dict[str, Any]):
    hist = e4.import_historical_modules()
    p6root = e4.p6b1_private_root_from_env()
    reb = e4.role_binding(hist)
    rb = reb["binding"]
    aliases = sorted(private_binding["scan_alias_to_participant_alias"])
    if len(aliases) != 15:
        raise R6Error("expected 15 scan aliases")
    targets = e4.load_training_targets(aliases, hist=hist, reb=reb)
    refs = {}
    for u in range(UNIVERSES):
        fit_scans = sorted(str(a) for a in private_binding["universes"][str(u)]["fit_scans"])
        joined = np.concatenate([targets[a] for a in fit_scans], axis=0)
        v = joined.var(axis=0, ddof=0)
        if not np.isfinite(v).all() or np.any(v <= 1e-12):
            raise R6Error("invalid common reference variance")
        refs[u] = v
    return hist, reb, targets, refs


def encoder_family(enc: str) -> str:
    return enc.split("_")[0]
