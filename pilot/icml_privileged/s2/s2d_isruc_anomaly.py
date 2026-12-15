#!/usr/bin/env python3
"""Train-only anomaly and descriptive QA for the frozen ISRUC cache.

The existing byte-level S2C manifest and the frozen split are required. This
module never constructs a path from the locked-test role and loads arrays with
allow_pickle=False. Reports are cache-convention diagnostics, not assertions
about physical units or raw-source provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
from scipy.signal import welch

from pilot.icml_privileged.s2.audit_isruc_cache import (
    EXPECTED_SPLIT_SHA256,
    EXPECTED_SEQ_SHAPE,
    EXPECTED_LABEL_SHAPE,
    ISRUCQAError,
    build_allowlist,
)


BANDS = {"delta": (0.5, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 12.0),
         "sigma": (12.0, 16.0), "beta": (16.0, 30.0)}
LABELS = tuple(range(5))


class S2DISRUCError(RuntimeError):
    pass


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _max_exact_run(signal: np.ndarray) -> int:
    if signal.size == 0:
        return 0
    changes = np.flatnonzero(signal[1:] != signal[:-1]) + 1
    bounds = np.concatenate(([0], changes, [signal.size]))
    return int(np.diff(bounds).max())


def _band_powers(epoch: np.ndarray) -> dict[str, float]:
    # Epoch shape is channel x time; preserve the cache's positional channels.
    freq, density = welch(epoch, fs=200.0, nperseg=1000, axis=-1,
                          detrend="constant", scaling="density")
    out: dict[str, float] = {}
    for name, (lo, hi) in BANDS.items():
        mask = (freq >= lo) & (freq < hi)
        if mask.sum() < 2:
            raise S2DISRUCError(f"Welch frequency grid cannot resolve {name}")
        out[name] = float(np.trapezoid(density[:, mask], freq[mask], axis=-1).mean())
    return out


def _load_manifest(private_bytes: bytes) -> dict[tuple[str, str, str], dict[str, Any]]:
    try:
        rows = json.loads(private_bytes)
    except Exception as exc:
        raise S2DISRUCError("invalid existing private S2C hash manifest") from exc
    if not isinstance(rows, list):
        raise S2DISRUCError("S2C hash manifest must be a list")
    manifest: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        if row.get("role") not in {"train", "val"}:
            raise S2DISRUCError("private S2C manifest contains an unexpected role")
        key = (row.get("role"), row.get("kind"), row.get("relative_path"))
        if key in manifest or row.get("kind") not in {"sequence", "label"}:
            raise S2DISRUCError("duplicate or malformed cache hash entry")
        manifest[key] = row
    return manifest


def audit_train_only(*, split_bytes: bytes, private_manifest_bytes: bytes,
                     data_root: Path,
                     expected_split_sha256: str = EXPECTED_SPLIT_SHA256) -> dict[str, Any]:
    """Verify and inspect only train-role arrays from the historical cache."""
    if hashlib.sha256(split_bytes).hexdigest() != expected_split_sha256:
        raise S2DISRUCError("frozen ISRUC split checksum mismatch")
    allowlist = build_allowlist(split_bytes, expected_sha256=expected_split_sha256)
    manifest = _load_manifest(private_manifest_bytes)
    train_entries = allowlist["train"]
    totals = Counter()
    samples = 0
    label_counts = Counter()
    label_summaries: dict[int, dict[str, list[float]]] = {
        label: {"rms": [], "peak_to_peak": [], **{k: [] for k in BANDS}}
        for label in LABELS
    }
    dtype_counts = Counter()
    sequence_records = []

    for rel in train_entries:
        seq_path = PurePosixPath(rel)
        if len(seq_path.parts) != 2 or not seq_path.parts[0].startswith("ISRUC-group1-"):
            raise S2DISRUCError("unsafe train cache path")
        seq_rel = seq_path.as_posix()
        label_rel = seq_rel
        seq_file = data_root / "seq" / seq_rel
        label_file = data_root / "labels" / label_rel
        for kind, path in (("sequence", seq_file), ("label", label_file)):
            row = manifest.get(("train", kind, seq_rel))
            if row is None:
                raise S2DISRUCError("train cache file has no exact S2C hash entry")
            raw = path.read_bytes()
            if len(raw) != row.get("size") or _sha(raw) != row.get("sha256"):
                raise S2DISRUCError(f"train cache checksum changed: {path.name}")
            expected = EXPECTED_SEQ_SHAPE if kind == "sequence" else EXPECTED_LABEL_SHAPE
            arr = np.load(io.BytesIO(raw), allow_pickle=False)
            if arr.shape != expected or arr.dtype.hasobject or not np.issubdtype(arr.dtype, np.number):
                raise S2DISRUCError(f"invalid train cache array: {path.name}")
            if not np.isfinite(arr).all():
                raise S2DISRUCError(f"nonfinite values in train cache: {path.name}")
            if kind == "sequence":
                signal = arr.astype(np.float64, copy=False) / 100.0  # official loader convention exactly once
                dtype_counts[str(arr.dtype)] += 1
            else:
                rounded = np.rint(arr)
                if not np.array_equal(arr, rounded) or not set(map(int, rounded.ravel())) <= set(LABELS):
                    raise S2DISRUCError(f"invalid label IDs in train cache: {path.name}")
                labels = rounded.astype(np.int64, copy=False)
        if len(signal) != len(labels):
            raise S2DISRUCError(f"sequence/label count mismatch in {seq_path.name}")

        record_flags = Counter()
        record_max_abs = float(np.max(np.abs(signal)))
        if record_max_abs > 1000.0:
            record_flags["range_over_1000_historical_units"] += 1
        # Check all epochs for flat channels; spectral/saturation checks use a
        # deterministic first, middle and final epoch as sealed in S2D_CONFIG.
        for epoch in signal:
            if np.any(np.ptp(epoch, axis=-1) < 1e-6):
                record_flags["flat_channel_epoch"] += 1
        selected = sorted({0, len(signal) // 2, len(signal) - 1})
        epoch_summaries = []
        for idx in selected:
            epoch = signal[idx]
            max_run = max(_max_exact_run(channel) for channel in epoch)
            if max_run >= 100:
                record_flags["exact_repeat_run_ge_100"] += 1
            powers = _band_powers(epoch)
            epoch_summaries.append({"epoch_index": idx, "max_exact_repeat_run": max_run,
                                    "band_power_mean_by_channel": powers})
        for idx, (epoch, label) in enumerate(zip(signal, labels)):
            label = int(label)
            label_counts[label] += 1
            label_summaries[label]["rms"].append(float(np.sqrt(np.mean(epoch ** 2))))
            label_summaries[label]["peak_to_peak"].append(float(np.mean(np.ptp(epoch, axis=-1))))
            # Use the sealed deterministic spectral sample only for the main
            # anomaly screen; label association below is descriptive over all
            # epochs using the same deterministic subsampling rule.
            if idx in selected:
                p = _band_powers(epoch)
                for name, value in p.items():
                    label_summaries[label][name].append(value)
        totals.update(record_flags)
        samples += len(labels)
        sequence_records.append({"relative_path": seq_rel, "epoch_count": len(labels),
                                 "max_abs_historical_units": record_max_abs,
                                 "flags": dict(record_flags), "spectral_sample": epoch_summaries})

    descriptive = {}
    for label in LABELS:
        descriptive[str(label)] = {
            key: {"n": len(values), "median": float(np.median(values)) if values else None,
                  "p10": float(np.quantile(values, .1)) if values else None,
                  "p90": float(np.quantile(values, .9)) if values else None}
            for key, values in label_summaries[label].items()
        }
    return {
        "stage": "S2D_ISRUC_TRAIN_ONLY_ANOMALY_QA",
        "split_sha256": _sha(split_bytes),
        "private_s2c_hash_manifest_sha256": _sha(private_manifest_bytes),
        "roles_read": ["train"], "locked_test_paths_constructed": False,
        "validation_arrays_read": False, "allowlisted_train_containers": len(train_entries),
        "training_epochs": samples, "class_counts": {str(k): int(label_counts[k]) for k in LABELS},
        "dtype_counts": dict(dtype_counts), "anomaly_flag_counts": dict(totals),
        "label_associated_descriptive_statistics": descriptive,
        "sequence_records_private": sequence_records,
        "interpretation": "Historical cache-scaled diagnostics only; not physical-unit, channel-semantic, or raw-source verification.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--hash-manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--private-output", type=Path, required=True)
    args = parser.parse_args()
    report = audit_train_only(split_bytes=args.split.read_bytes(),
                              private_manifest_bytes=args.hash_manifest.read_bytes(),
                              data_root=args.data_root)
    args.private_output.parent.mkdir(parents=True, exist_ok=True)
    args.private_output.write_text(json.dumps(report, indent=2) + "\n")
    public = {k: v for k, v in report.items() if k != "sequence_records_private"}
    public["private_report_sha256"] = _sha(args.private_output.read_bytes())
    print(json.dumps(public, indent=2))


if __name__ == "__main__":
    main()
