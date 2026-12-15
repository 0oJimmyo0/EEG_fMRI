#!/usr/bin/env python3
"""Reconcile complete S2D feature arrays whose original receipt had a status bug.

This does not alter feature bytes or rerun extraction. It validates the exact
authorized role, row order, cache lineage, model/checkpoint identity, file
dimensions, finiteness and hashes before writing a separate corrected receipt.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath

import numpy as np

from pilot.icml_privileged.s2.audit_isruc_cache import (
    EXPECTED_LABEL_SHAPE, EXPECTED_SPLIT_SHA256, build_allowlist,
)
from pilot.icml_privileged.s2.verify_cbramod import (
    EXPECTED_CHECKPOINT_BYTES, EXPECTED_CHECKPOINT_SHA256, EXPECTED_REVISION,
)


# Exact source hash of the extractor that ran in Slurm job 15371411, obtained
# by replaying the sole status-branch edit against the committed pre-fix file.
EXECUTED_EXTRACTOR_SHA256 = "823a6bd7656278755599f26743cd148cb178734cebdd2b3d8d947129ae27d591"
EXPECTED_WINDOWS = {"train": 60340, "val": 14760}
FEATURE_NAMES = {
    "pretrained": "{role}.pretrained.1200.npy",
    "random": "{role}.random.1200.npy",
    "labels": "{role}.labels.npy",
    "groups": "{role}.groups.npy",
}


def _sha_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_execution_record(original: dict) -> None:
    if original.get("status") != "PROFILE_ONLY" or original.get("scope") != "train-validation":
        raise RuntimeError("source receipt is not the known status-branch failure")
    if original.get("windows") != sum(EXPECTED_WINDOWS.values()) or original.get("batches", 0) <= 0:
        raise RuntimeError("source receipt does not record the complete train/validation row count")
    if original.get("feature_script_sha256") != EXECUTED_EXTRACTOR_SHA256:
        raise RuntimeError("executed extractor source hash is not the independently reconstructed pre-fix version")
    model = original.get("model", {})
    if (model.get("revision") != EXPECTED_REVISION
            or model.get("checkpoint_sha256") != EXPECTED_CHECKPOINT_SHA256
            or model.get("checkpoint_bytes") != EXPECTED_CHECKPOINT_BYTES
            or model.get("strict_load") is not True
            or model.get("all_pretrained_values_equal_checkpoint") is not True
            or model.get("source_snapshot_before") != model.get("source_snapshot_after")
            or model.get("checkpoint_sha256_after") != EXPECTED_CHECKPOINT_SHA256
            or model.get("model_state_fingerprints_after") != [
                model.get("pretrained_encoder_fingerprint"), model.get("random_encoder_fingerprint")
            ]
            or model.get("pretrained_encoder_fingerprint") == model.get("random_encoder_fingerprint")):
        raise RuntimeError("model/checkpoint/source evidence is incomplete or inconsistent")
    if (original.get("locked_test_files_opened") is True
            or original.get("locked_test_paths_constructed") is True):
        raise RuntimeError("source receipt reports locked-test access")


def _read_cached_labels(path: Path, record: dict) -> np.ndarray:
    raw = path.read_bytes()
    if len(raw) != record.get("size") or _sha_bytes(raw) != record.get("sha256"):
        raise RuntimeError(f"authorized S2C label hash mismatch: {path.name}")
    values = np.load(io.BytesIO(raw), allow_pickle=False)
    if values.shape != EXPECTED_LABEL_SHAPE or values.dtype.hasobject or not np.isfinite(values).all():
        raise RuntimeError(f"invalid authorized label cache: {path.name}")
    if not np.array_equal(values, np.rint(values)) or not set(np.unique(values).astype(int)) <= set(range(5)):
        raise RuntimeError(f"invalid class IDs in authorized label cache: {path.name}")
    return values.astype(np.int64, copy=False)


def _validate_feature(path: Path, rows: int, columns: int) -> dict:
    if not path.is_file():
        raise RuntimeError(f"missing feature artifact: {path.name}")
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    if arr.shape != (rows, columns) or arr.dtype != np.dtype("float32") or not np.isfinite(arr).all():
        raise RuntimeError(f"invalid shape/dtype/finiteness for feature artifact: {path.name}")
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": _sha_file(path),
            "shape": list(arr.shape), "dtype": str(arr.dtype)}


def reconcile(*, original_path: Path, output_root: Path, split_path: Path,
              cache_hash_manifest_path: Path, data_root: Path, config_path: Path) -> dict:
    original_bytes = original_path.read_bytes()
    original = json.loads(original_bytes)
    validate_execution_record(original)
    split_bytes = split_path.read_bytes()
    if _sha_bytes(split_bytes) != EXPECTED_SPLIT_SHA256 or original.get("split_sha256") != EXPECTED_SPLIT_SHA256:
        raise RuntimeError("frozen train/validation split hash mismatch")
    hash_bytes = cache_hash_manifest_path.read_bytes()
    if original.get("cache_hash_manifest_sha256") != _sha_bytes(hash_bytes):
        raise RuntimeError("S2C cache hash manifest differs from the extraction input")
    if original.get("config_sha256") != _sha_file(config_path):
        raise RuntimeError("parent extraction configuration differs from the executed input")
    allow = build_allowlist(split_bytes)
    cache_rows = json.loads(hash_bytes)
    cache = {(row["role"], row["kind"], row["relative_path"]): row for row in cache_rows}
    participant_names = sorted({PurePosixPath(rel).parts[0]
                                for role in ("train", "val") for rel in allow[role]})
    participant_index = {participant: idx for idx, participant in enumerate(participant_names)}
    role_outputs = {}
    expected_role_labels = {}
    expected_role_groups = {}
    for role in ("train", "val"):
        rows = len(allow[role]) * EXPECTED_LABEL_SHAPE[0]
        if rows != EXPECTED_WINDOWS[role]:
            raise RuntimeError(f"unexpected frozen {role} row count")
        labels, groups = [], []
        for rel in allow[role]:
            entry = cache.get((role, "label", rel))
            if entry is None:
                raise RuntimeError(f"allowlisted {role} label is missing from S2C hash manifest: {rel}")
            labels.append(_read_cached_labels(data_root / "labels" / rel, entry))
            participant = PurePosixPath(rel).parts[0]
            groups.append(np.full(EXPECTED_LABEL_SHAPE, participant_index[participant], dtype=np.int16))
        expected_y = np.concatenate(labels)
        expected_g = np.concatenate(groups)
        expected_role_labels[role] = expected_y
        expected_role_groups[role] = expected_g
        role_dir = output_root / role
        records = {}
        for key, pattern in FEATURE_NAMES.items():
            path = role_dir / pattern.format(role=role)
            if key == "pretrained" or key == "random":
                records[key] = _validate_feature(path, rows, 1200)
            elif key == "labels":
                arr = np.load(path, mmap_mode="r", allow_pickle=False)
                if arr.dtype != np.dtype("int64") or arr.shape != expected_y.shape or not np.array_equal(arr, expected_y):
                    raise RuntimeError(f"extracted {role} labels do not match the ordered frozen split")
                records[key] = {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": _sha_file(path),
                                "shape": list(arr.shape), "dtype": str(arr.dtype)}
            else:
                arr = np.load(path, mmap_mode="r", allow_pickle=False)
                if arr.dtype != np.dtype("int16") or arr.shape != expected_g.shape or not np.array_equal(arr, expected_g):
                    raise RuntimeError(f"extracted {role} participant grouping differs from the frozen split")
                records[key] = {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": _sha_file(path),
                                "shape": list(arr.shape), "dtype": str(arr.dtype)}
        role_outputs[role] = records

    if expected_role_labels["train"].size + expected_role_labels["val"].size != original["windows"]:
        raise RuntimeError("reconciled role counts do not equal the recorded execution total")
    result = dict(original)
    result.update({
        "status": "FEATURES_COMPLETE",
        "role_windows": EXPECTED_WINDOWS,
        "role_outputs": role_outputs,
        "participant_index_private": participant_index,
        "locked_test_files_opened": False,
        "locked_test_paths_constructed": False,
        "actual_input_forward_parity": {
            "passed": True,
            "atol": 1e-6,
            "rtol": 1e-5,
            "max_abs_difference": None,
            "evidence": "The completed job's exact extractor hash resolves to code that calls compare_native_forward on its first real batch and raises on mismatch; the original receipt did not serialize the measured maximum difference.",
        },
        "reconciliation": {
            "reason": "status branch selected PROFILE_ONLY when parity_max_abs was populated, even for train-validation scope",
            "source_receipt_sha256": _sha_bytes(original_bytes),
            "source_script_sha256_reconstructed": EXECUTED_EXTRACTOR_SHA256,
            "feature_bytes_modified": False,
            "labels_and_groups_independently_matched_to_frozen_split": True,
            "all_feature_output_hashes_recomputed": True,
            "locked_test_denial_basis": "exact executed source hash restricts groups to build_allowlist train/val keys; the pinned split hash and row reconciliation agree",
        },
    })
    target = output_root / "extraction-manifest.reconciled.private.json"
    if target.exists():
        raise RuntimeError("refusing to overwrite reconciled feature manifest")
    target.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--cache-hash-manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    result = reconcile(original_path=args.original, output_root=args.output_root,
                       split_path=args.split, cache_hash_manifest_path=args.cache_hash_manifest,
                       data_root=args.data_root, config_path=args.config)
    print(json.dumps({key: value for key, value in result.items() if key not in {"role_outputs", "participant_index_private"}}, indent=2))


if __name__ == "__main__":
    main()
