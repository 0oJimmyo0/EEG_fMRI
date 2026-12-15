#!/usr/bin/env python3
"""Extract train/validation-only band-power and log-covariance controls."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.signal import welch
from sklearn.covariance import LedoitWolf

from pilot.icml_privileged.s2.audit_isruc_cache import (
    EXPECTED_LABEL_SHAPE, EXPECTED_SEQ_SHAPE, build_allowlist,
)
from pilot.icml_privileged.s2.verify_cbramod import sha256


BANDS = ((0.5, 4.0), (4.0, 8.0), (8.0, 12.0), (12.0, 16.0), (16.0, 30.0))
TRI = np.triu_indices(6)


def band_power(epoch: np.ndarray) -> np.ndarray:
    x = np.asarray(epoch, dtype=np.float64)
    if x.shape != (6, 6000) or not np.isfinite(x).all():
        raise ValueError("expected finite [6,6000] scaled ISRUC epoch")
    freq, density = welch(x, fs=200.0, nperseg=1000, noverlap=500,
                          detrend="constant", scaling="density", axis=-1)
    features = []
    for lo, hi in BANDS:
        mask = (freq >= lo) & (freq <= hi)
        if mask.sum() < 2:
            raise ValueError("Welch frequency grid cannot resolve a fixed band")
        power = np.trapezoid(density[:, mask], freq[mask], axis=-1)
        features.extend(np.log10(np.maximum(power, 1e-12)).tolist())
    return np.asarray(features, dtype=np.float64)


def log_covariance(epoch: np.ndarray) -> np.ndarray:
    x = np.asarray(epoch, dtype=np.float64)
    if x.shape != (6, 6000) or not np.isfinite(x).all():
        raise ValueError("expected finite [6,6000] scaled ISRUC epoch")
    covariance = LedoitWolf().fit(x.T).covariance_
    covariance = (covariance + covariance.T) / 2.0
    eigenvalues, eigenvectors = eigh(covariance, check_finite=True)
    if eigenvalues.min() <= 0:
        raise ValueError("Ledoit-Wolf covariance is not positive definite")
    log_matrix = (eigenvectors * np.log(eigenvalues)) @ eigenvectors.T
    log_matrix = (log_matrix + log_matrix.T) / 2.0
    result = log_matrix[TRI]
    if result.shape != (21,) or not np.isfinite(result).all():
        raise ValueError("invalid 21-dimensional log-covariance feature")
    return result


def _read(path: Path, manifest: dict, shape: tuple[int, ...]) -> np.ndarray:
    raw = path.read_bytes()
    if len(raw) != manifest["size"] or hashlib.sha256(raw).hexdigest() != manifest["sha256"]:
        raise RuntimeError(f"cache bytes differ from S2C verified manifest: {path.name}")
    arr = np.load(io.BytesIO(raw), allow_pickle=False)
    if arr.shape != shape or arr.dtype.hasobject or not np.issubdtype(arr.dtype, np.number) or not np.isfinite(arr).all():
        raise RuntimeError(f"invalid cache array: {path.name}")
    return arr


def extract(args) -> dict:
    split_bytes = args.split.read_bytes()
    if hashlib.sha256(split_bytes).hexdigest() != args.split_sha256:
        raise RuntimeError("frozen ISRUC split hash mismatch")
    allow = build_allowlist(split_bytes)
    rows = json.loads(args.hash_manifest.read_bytes())
    hashes = {(r["role"], r["kind"], r["relative_path"]): r for r in rows}
    subjects = sorted({Path(rel).parts[0] for role in ("train", "val") for rel in allow[role]})
    subject_idx = {subject: i for i, subject in enumerate(subjects)}
    output_records = {}
    for role in ("train", "val"):
        entries = allow[role]
        n = len(entries) * EXPECTED_LABEL_SHAPE[0]
        role_dir = args.output / role
        role_dir.mkdir(parents=True, exist_ok=True)
        names = {"band_power": f"{role}.band-power.30.npy",
                 "covariance": f"{role}.log-covariance.21.npy",
                 "labels": f"{role}.labels.npy", "groups": f"{role}.groups.npy"}
        if any((role_dir / filename).exists() for filename in names.values()):
            raise RuntimeError(f"refusing to overwrite existing {role} conventional feature cache")
        maps = {
            "band_power": np.lib.format.open_memmap(role_dir / names["band_power"], mode="w+", dtype=np.float32, shape=(n, 30)),
            "covariance": np.lib.format.open_memmap(role_dir / names["covariance"], mode="w+", dtype=np.float32, shape=(n, 21)),
            "labels": np.lib.format.open_memmap(role_dir / names["labels"], mode="w+", dtype=np.int64, shape=(n,)),
            "groups": np.lib.format.open_memmap(role_dir / names["groups"], mode="w+", dtype=np.int16, shape=(n,)),
        }
        cursor = 0
        for rel in entries:
            participant = Path(rel).parts[0]
            seq_manifest = hashes.get((role, "sequence", rel))
            label_manifest = hashes.get((role, "label", rel))
            if seq_manifest is None or label_manifest is None:
                raise RuntimeError("authorized sequence/label absent from S2C manifest")
            seq = _read(args.data_root / "seq" / rel, seq_manifest, EXPECTED_SEQ_SHAPE)
            labels = _read(args.data_root / "labels" / rel, label_manifest, EXPECTED_LABEL_SHAPE)
            if not np.array_equal(labels, np.rint(labels)) or not set(np.unique(labels).astype(int)) <= set(range(5)):
                raise RuntimeError(f"invalid labels in {rel}")
            scaled = seq.astype(np.float64, copy=False) / 100.0
            for epoch_idx, (six_channels, label) in enumerate(zip(scaled, labels)):
                six_by_time = six_channels.reshape(6, 6000)
                maps["band_power"][cursor] = band_power(six_by_time)
                maps["covariance"][cursor] = log_covariance(six_by_time)
                maps["labels"][cursor] = int(label)
                maps["groups"][cursor] = subject_idx[participant]
                cursor += 1
        if cursor != n:
            raise RuntimeError(f"wrong output count for {role}: {cursor} != {n}")
        for value in maps.values():
            value.flush()
        del maps
        output_records[role] = {key: {"path": str(role_dir / name),
                                      "bytes": (role_dir / name).stat().st_size,
                                      "sha256": sha256(role_dir / name)} for key, name in names.items()}
    return {"status": "FEATURES_COMPLETE", "script_sha256": sha256(Path(__file__)),
            "split_sha256": args.split_sha256,
            "cache_hash_manifest_sha256": sha256(args.hash_manifest),
            "config_sha256": sha256(args.config), "participant_index_private": subject_idx,
            "outputs_private": output_records, "train_participants": 70,
            "validation_participants": 15, "locked_test_paths_constructed": False,
            "scaling": "cache sequence / 100 exactly once; same historical loader convention",
            "features": {"band_power": "30 = 6 positional channels x 5 fixed bands", "log_covariance": "21 upper-triangle elements"}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--split-sha256", required=True)
    parser.add_argument("--hash-manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = extract(args)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "conventional-features.private.json"
    if manifest.exists():
        raise SystemExit("refusing to overwrite existing conventional feature manifest")
    manifest.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "outputs_private"}, indent=2))


if __name__ == "__main__":
    main()
