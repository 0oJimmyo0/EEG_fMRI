"""Atomic, non-pickle, private fold prediction archives and resume checks."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

DEFAULT_ARCHIVE_CAP_BYTES = 2 * 1024**3


def _directory_bytes(directory: Path) -> int:
    return sum(p.stat().st_size for p in directory.rglob("*") if p.is_file())


def sha256_file(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _write_json_atomic(path: Path, value: Mapping) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
    os.replace(tmp, path)


def write_fold_archive(directory: Path, fold: int, records: Sequence[Mapping], *,
                       identity: Mapping, expected_scan_ids: Sequence[str],
                       roi_order: Sequence[str], training_targets: Mapping[str, np.ndarray] | None = None,
                       selection_scores: Mapping[str, object] | None = None,
                       candidate_score_curves: Sequence[Mapping] = (),
                       max_total_bytes: int = DEFAULT_ARCHIVE_CAP_BYTES) -> dict:
    """Write one immutable fold archive; targets are stored once per scan.

    Each record includes a complete-scan prediction (except temporal-shift
    controls, which store their explicit common-support rows), target operator,
    train-only normalization, selection parameters, and source identity.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    data_path = directory / f"fold-{fold:02d}.npz"
    meta_path = directory / f"fold-{fold:02d}.json"
    if data_path.exists() or meta_path.exists():
        raise FileExistsError("completed fold archives are immutable")
    if fold not in (1, 2, 3, 4) or len(roi_order) != 64:
        raise ValueError("invalid T1 archive fold or ROI order")
    arrays: dict[str, np.ndarray] = {}
    training_target_keys = {}
    for scan, target in sorted((training_targets or {}).items()):
        value = np.asarray(target, dtype=np.float64)
        if value.shape != (567, 64) or not np.isfinite(value).all():
            raise ValueError("outer-fit training target archive invalid")
        key = f"fit_target_{len(training_target_keys):02d}"
        arrays[key] = value
        training_target_keys[scan] = key
    target_keys: dict[str, str] = {}
    normalized_records = []
    seen = set()
    for index, record in enumerate(records):
        required = {"scan_id", "participant", "family", "cutoff_hz", "pathway", "prediction",
                    "target", "indices", "train_mean", "train_variance", "alpha", "gamma"}
        if not required <= set(record):
            raise ValueError("prediction archive record is incomplete")
        scan = str(record["scan_id"])
        if scan not in expected_scan_ids:
            raise ValueError("prediction scan is outside the authorized cohort")
        if record["participant"] != scan.split("-", 1)[0]:
            raise ValueError("prediction participant/scan identity mismatch")
        key = (scan, record["family"], float(record["cutoff_hz"]), record["pathway"])
        if key in seen:
            raise ValueError("duplicate prediction endpoint in fold archive")
        seen.add(key)
        pred = np.asarray(record["prediction"], dtype=np.float64)
        target = np.asarray(record["target"], dtype=np.float64)
        indices = np.asarray(record["indices"], dtype=np.int64)
        mean = np.asarray(record["train_mean"], dtype=np.float64)
        variance = np.asarray(record["train_variance"], dtype=np.float64)
        if target.shape != (567, 64) or pred.ndim != 2 or pred.shape[1] != 64:
            raise ValueError("archive target or prediction has invalid dimensions")
        if len(indices) != len(pred) or np.any(indices < 0) or np.any(indices >= 567):
            raise ValueError("archive prediction frame indices are invalid")
        if mean.shape != (64,) or variance.shape != (64,) or np.any(variance <= 0):
            raise ValueError("archive training normalization is invalid")
        if not all(np.isfinite(x).all() for x in (pred, target, mean, variance)):
            raise ValueError("non-finite prediction archive values")
        target_key = target_keys.setdefault(scan, f"target_{len(target_keys):02d}")
        arrays.setdefault(target_key, target)
        pred_key = f"prediction_{index:05d}"
        mean_key = f"train_mean_{index:05d}"
        var_key = f"train_variance_{index:05d}"
        indices_key = f"indices_{index:05d}"
        arrays[pred_key], arrays[mean_key], arrays[var_key], arrays[indices_key] = pred, mean, variance, indices
        normalized_records.append({
            "scan_id": scan, "participant": str(record["participant"]),
            "outer_fold": fold, "family": str(record["family"]),
            "cutoff_hz": float(record["cutoff_hz"]), "pathway": str(record["pathway"]),
            "prediction_key": pred_key, "target_key": target_key,
            "train_mean_key": mean_key, "train_variance_key": var_key,
            "frame_indices_key": indices_key, "roi_order": list(roi_order),
            "alpha": float(record["alpha"]),
            "gamma": None if record["gamma"] is None else np.asarray(record["gamma"], dtype=float).tolist(),
            "selected_from_family": record.get("selected_from_family"),
            "source_hashes": dict(record.get("source_hashes", {})),
        })
    if not normalized_records:
        raise ValueError("empty fold prediction archive")
    projected = sum(int(value.nbytes) for value in arrays.values()) + 1_000_000
    if max_total_bytes <= 0 or _directory_bytes(directory) + projected > max_total_bytes:
        raise OSError("prediction archive would exceed the configured output cap")
    tmp = data_path.with_suffix(data_path.suffix + ".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, data_path)
    if _directory_bytes(directory) > max_total_bytes:
        raise OSError("prediction archive exceeded the configured output cap after serialization")
    meta = {"schema": "t1-fold-prediction-archive-v1", "fold": fold,
            "identity": dict(identity), "expected_scan_ids": list(expected_scan_ids),
            "training_target_keys": training_target_keys,
            "selection_scores": dict(selection_scores or {}),
            "candidate_score_curves": list(candidate_score_curves),
            "roi_order": list(roi_order), "records": normalized_records,
            "array_sha256": sha256_file(data_path), "array_bytes": data_path.stat().st_size,
            "status": "written_unverified"}
    _write_json_atomic(meta_path, meta)
    return meta


def verify_resume(directory: Path, expected_identity: Mapping,
                  expected_fold: int) -> dict:
    """Accept an existing fold only if identity, bytes, and NPZ are intact."""
    directory = Path(directory)
    meta_path = directory / f"fold-{expected_fold:02d}.json"
    data_path = directory / f"fold-{expected_fold:02d}.npz"
    if not meta_path.is_file() or not data_path.is_file():
        raise FileNotFoundError("resume requires an existing complete fold pair")
    meta = json.loads(meta_path.read_text())
    if meta.get("status") != "verified_complete" or meta.get("identity") != dict(expected_identity):
        raise ValueError("resume archive has stale or unverified code/config/cache identity")
    if meta.get("fold") != expected_fold or sha256_file(data_path) != meta.get("array_sha256"):
        raise ValueError("resume archive fold or data hash mismatch")
    with np.load(data_path, allow_pickle=False) as z:
        if not z.files or any(not np.isfinite(z[k]).all() for k in z.files):
            raise ValueError("resume archive arrays are missing or non-finite")
    return meta


def mark_fold_verified(directory: Path, fold: int, identity: Mapping,
                       expected_fold_scan_ids: Sequence[str], expected_endpoints: Sequence[tuple],
                       replay_rows: Sequence[Mapping]) -> dict:
    """Set complete only after independent replay and endpoint coverage pass."""
    path = Path(directory) / f"fold-{fold:02d}.json"
    meta = json.loads(path.read_text())
    records = meta["records"]
    found = {(r["scan_id"], r["family"], r["cutoff_hz"], r["pathway"]) for r in records}
    wanted = set(expected_endpoints)
    if found != wanted or {r["scan_id"] for r in records} != set(expected_fold_scan_ids):
        raise ValueError("fold archive endpoint or scan coverage is incomplete")
    replayed = {(r["scan_id"], r["family"], float(r["cutoff_hz"]), r["pathway"])
                for r in replay_rows}
    if replayed != wanted:
        raise ValueError("independent replay did not verify every expected archive endpoint")
    if meta["identity"] != dict(identity):
        raise ValueError("fold archive identity differs from current execution")
    data_path = Path(directory) / f"fold-{fold:02d}.npz"
    if sha256_file(data_path) != meta["array_sha256"]:
        raise ValueError("fold archive changed before verification")
    meta["status"] = "verified_complete"
    _write_json_atomic(path, meta)
    return meta
