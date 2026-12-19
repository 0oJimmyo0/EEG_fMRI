"""Shared P5-B0 paths, hashing, training-only loader and private storage helpers."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from p5b0_config import (
    CONFIG_PATH,
    P0_ROLE_MANIFEST_SHA256,
    P5_DIR,
    PEAK_STORAGE_BYTES_MAX,
    PRIVATE_ROOT,
    READINESS_DIR,
    ROOT,
    TRAINING_CODE_FILES,
    WORKTREE,
)

PROTOCOL_BINDING_FILES = (
    "P5B0_CONFIG.json",
    "P5B0_FROZEN_PROTOCOL.md",
    "P5B0_SOURCE_AUDIT.md",
    "P5B0_EVALUATION_CONFIG.json",
)
READINESS_SCHEMA = "p5b0-readiness-receipt-v1"


def training_code_hashes() -> dict[str, str]:
    result = {}
    for name in TRAINING_CODE_FILES:
        path = P5_DIR / name
        if not path.is_file():
            raise FileNotFoundError(f"required P5-B0 code module missing: {name}")
        result[name] = sha256_file(path)
    return result


def protocol_binding_hashes() -> dict[str, str]:
    result = {}
    for name in PROTOCOL_BINDING_FILES:
        path = P5_DIR / name
        if not path.is_file():
            raise FileNotFoundError(f"required P5-B0 protocol binding missing: {name}")
        if name == "P5B0_CONFIG.json":
            result[name] = sha256_file(CONFIG_PATH)
        else:
            result[name] = sha256_file(path)
    return result


def freeze_digest(code_hashes: dict[str, str] | None = None,
                  protocol_hashes: dict[str, str] | None = None) -> str:
    code_hashes = training_code_hashes() if code_hashes is None else code_hashes
    protocol_hashes = protocol_binding_hashes() if protocol_hashes is None else protocol_hashes
    return canonical_json_sha256({"code_sha256": code_hashes, "protocol_sha256": protocol_hashes})


def require_readiness_receipt(receipt_path: Path | None = None) -> dict[str, Any]:
    """Locate and validate a fresh PASS training-only readiness receipt."""
    if receipt_path is None:
        candidates = sorted(READINESS_DIR.glob("readiness_*.json")) if READINESS_DIR.is_dir() else []
        if not candidates:
            raise PermissionError("P5-B0 readiness receipt missing; refusing training execution")
        matches = []
        current_code = training_code_hashes()
        current_proto = protocol_binding_hashes()
        current_digest = freeze_digest(current_code, current_proto)
        for path in candidates:
            try:
                rec = json_read(path)
            except Exception:
                continue
            if rec.get("schema") == READINESS_SCHEMA and rec.get("freeze_digest") == current_digest:
                matches.append((path, rec))
        if len(matches) != 1:
            raise PermissionError("no unique fresh P5-B0 readiness receipt matching current code/config")
        path, receipt = matches[0]
        receipt = dict(receipt)
        receipt["_path"] = str(path)
        receipt["_sha256"] = sha256_file(path)
        return receipt
    path = Path(receipt_path)
    if not path.is_file():
        raise PermissionError("P5-B0 readiness receipt missing; refusing training execution")
    receipt = json_read(path)
    if not isinstance(receipt, dict) or receipt.get("schema") != READINESS_SCHEMA:
        raise PermissionError("unexpected P5-B0 readiness receipt schema")
    if receipt.get("readiness_verdict") != "PASS":
        raise PermissionError("P5-B0 readiness verdict is not PASS")
    if receipt.get("scientific_outcomes_examined_for_gate") is not False:
        raise PermissionError("readiness receipt must be outcome-independent")
    if receipt.get("code_sha256") != training_code_hashes():
        raise PermissionError("stale P5-B0 readiness: code hashes differ")
    if receipt.get("protocol_sha256") != protocol_binding_hashes():
        raise PermissionError("stale P5-B0 readiness: protocol/config hashes differ")
    if receipt.get("freeze_digest") != freeze_digest():
        raise PermissionError("stale P5-B0 readiness freeze digest")
    if receipt.get("locked_test_access") is not False or receipt.get("development_access") is not False:
        raise PermissionError("P5-B0 readiness must be training-only without dev/test access")
    if int(receipt.get("resource_limits", {}).get("peak_private_storage_bytes_max", -1)) != int(PEAK_STORAGE_BYTES_MAX):
        raise PermissionError("readiness storage cap mismatch")
    receipt = dict(receipt)
    receipt["_path"] = str(path)
    receipt["_sha256"] = sha256_file(path)
    return receipt
from p5b0_guard import (
    assert_private_path,
    assert_training_only_scans,
    canonical_json_sha256,
    json_read,
    load_training_scans_guarded,
    make_private_dir,
    sha256_bytes,
    sha256_file,
    write_json,
)


def scan_records_sha256(manifest: dict[str, Any]) -> str:
    payload = {
        "records": manifest.get("records"),
        "access_flags": manifest.get("access_flags"),
        "role": manifest.get("role"),
        "dataset_revision": manifest.get("dataset_revision"),
        "p0_provenance": manifest.get("p0_provenance"),
    }
    return canonical_json_sha256(payload)


def training_manifest_public_summary(manifest: dict[str, Any]) -> dict[str, Any]:
    records = manifest.get("records", {})
    families: dict[str, int] = {}
    for rec in records.values():
        for fam in rec.get("features", {}):
            families[fam] = families.get(fam, 0) + 1
    return {
        "schema": manifest.get("schema"),
        "dataset_revision": manifest.get("dataset_revision"),
        "official_neurobolt_revision": manifest.get("official_neurobolt_revision"),
        "role": manifest.get("role"),
        "scan_count": manifest.get("scan_count"),
        "participant_count": manifest.get("participant_count"),
        "access_flags": manifest.get("access_flags"),
        "records_sha256": scan_records_sha256(manifest),
        "feature_family_record_counts": families,
        "p0_role_manifest_sha256": P0_ROLE_MANIFEST_SHA256,
    }


def tree_bytes(root: Path) -> int:
    root = Path(root)
    if not root.exists():
        return 0
    total = 0
    for path in root.rglob("*"):
        if path.is_file() and not path.is_symlink():
            total += path.stat().st_size
    return int(total)


def check_storage_cap(path: Path, additional_bytes: int = 0) -> dict[str, int]:
    used = tree_bytes(path)
    projected = used + int(additional_bytes)
    if projected > PEAK_STORAGE_BYTES_MAX:
        raise MemoryError(
            f"P5-B0 peak private storage cap exceeded: used={used} + additional={additional_bytes} > {PEAK_STORAGE_BYTES_MAX}"
        )
    return {"used_bytes": used, "additional_bytes": int(additional_bytes), "projected_bytes": int(projected), "cap_bytes": int(PEAK_STORAGE_BYTES_MAX)}


def save_npz_private(path: Path, arrays: dict[str, np.ndarray], allowed_root: Path = PRIVATE_ROOT) -> tuple[str, int]:
    """Atomically write a private .npz artifact with 0400 permissions."""
    path = Path(path)
    assert_private_path(path, allowed_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    temp = path.with_suffix(path.suffix + ".partial.npz")
    # np.savez requires actual file handle to avoid appending .npz unexpectedly
    with temp.open("wb") as stream:
        np.savez(stream, **arrays)
    os.chmod(temp, 0o400)
    os.replace(temp, path)
    os.chmod(path, 0o400)
    return sha256_file(path), int(path.stat().st_size)


def load_private_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as z:
        return {k: np.asarray(z[k]) for k in z.files}
