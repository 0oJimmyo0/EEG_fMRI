"""Prepare the single authorized NATVIEW EEG context for CBraMod Gate A."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

import mne
import numpy as np

from acmmm.qa.cbramod_input import (
    CBRAMOD_TUEG_REF_CHANNELS,
    canonicalize_electrode_names,
    prepare_contiguous_segment,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_safe(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"unsupported evidence value: {type(value).__name__}")


def write_private_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, sort_keys=True, indent=2, default=json_safe) + "\n")
    os.chmod(temporary, 0o600)
    temporary.replace(path)
    os.chmod(path, 0o600)


def prepare(receipt_path: Path) -> dict:
    receipt = json.loads(receipt_path.read_text())
    if receipt.get("schema") != "acmmm-mm2b-cpu-receipt-v1":
        raise RuntimeError("invalid MM-2B CPU receipt schema")
    if receipt.get("status") != "ISSUED_FOR_CPU_INPUT_PREPARATION":
        raise RuntimeError("CPU receipt is stale or already consumed")
    repo = Path(__file__).resolve().parents[2]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    if revision != receipt.get("repository_revision"):
        raise RuntimeError("CPU receipt repository revision mismatch")
    if sha256_file(repo / "acmmm/qa/cbramod_input.py") != receipt.get("preparation_code_sha256"):
        raise RuntimeError("receipt-bound input preparation code changed")

    root = Path(receipt["private_data_root"])
    rows = receipt["data_file_identity"]
    sets = [row for row in rows if Path(row["relative_path"]).suffix.lower() == ".set"]
    if len(sets) != 1:
        raise RuntimeError("allowlist does not identify exactly one EEGLAB file")
    setrow = sets[0]
    setpath = root / setrow["relative_path"]
    if setpath.stat().st_size != setrow["bytes"] or sha256_file(setpath) != setrow["sha256"]:
        raise RuntimeError("EEGLAB file identity differs from the prior verified receipt")

    eeg_json = None
    channel_rows = None
    for row in rows:
        path = root / row["relative_path"]
        if path.suffix.lower() == ".json":
            try:
                candidate = json.loads(path.read_text())
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if candidate.get("EEGChannelCount") == 60 and candidate.get("SamplingFrequency") == 250:
                eeg_json = candidate
        elif path.suffix.lower() == ".tsv":
            with path.open(newline="") as stream:
                header = stream.readline().rstrip("\n").split("\t")
            if {"name", "type", "units", "sampling_frequency"}.issubset(header):
                with path.open(newline="") as stream:
                    channel_rows = list(csv.DictReader(stream, delimiter="\t"))
    if eeg_json is None or channel_rows is None:
        raise RuntimeError("approved EEG JSON/channel sidecars were not found")
    if (eeg_json.get("EEGReference") != "Ave" or
            eeg_json.get("SamplingFrequency") != 250 or
            eeg_json.get("RecordingDuration") != 639.468):
        raise RuntimeError("EEG sidecar differs from the inspected recording contract")
    if {row.get("units") for row in channel_rows} != {"uV"}:
        raise RuntimeError("EEG sidecar does not declare microvolt values")
    if {row.get("sampling_frequency") for row in channel_rows} != {"250"}:
        raise RuntimeError("channel sidecar sampling rate is not 250 Hz")

    raw = mne.io.read_raw_eeglab(setpath, preload=True, verbose="ERROR")
    if raw.info["sfreq"] != 250.0 or raw.n_times != 159867 or len(raw.ch_names) != 60:
        raise RuntimeError("loaded EEG shape or sampling rate differs from the approved contract")
    if [name.casefold() for name in raw.ch_names] != [row["name"].casefold() for row in channel_rows]:
        raise RuntimeError("EEGLAB channel identity/order differs from channels.tsv")
    canonical, selected_names = canonicalize_electrode_names(raw.ch_names)
    if canonical != CBRAMOD_TUEG_REF_CHANNELS:
        raise RuntimeError("canonical CBraMod channel order differs from pinned source")

    boundary_onsets = sorted(
        float(onset)
        for onset, description in zip(raw.annotations.onset, raw.annotations.description)
        if "boundary" in str(description).lower()
    )
    if len(boundary_onsets) != 10 or not math.isclose(boundary_onsets[0], 0.0, abs_tol=1e-9):
        raise RuntimeError("boundary annotation count differs from verified timeline")
    duration = float(raw.n_times / raw.info["sfreq"])
    interval_points = boundary_onsets + [duration]
    intervals = [(left, right) for left, right in zip(interval_points, interval_points[1:]) if right > left]
    start_s, stop_s = max(intervals, key=lambda interval: interval[1] - interval[0])
    if not math.isclose(stop_s - start_s, 358.168, abs_tol=0.005):
        raise RuntimeError("longest continuous interval differs from verified MM-2D result")
    start_sample = math.ceil(start_s * 250)
    stop_sample = math.floor(stop_s * 250)

    # MNE explicitly converts its SI-valued EEG samples to µV once here.
    data_uv = raw.get_data(picks=list(selected_names), units="uV")
    if not np.isfinite(data_uv).all():
        raise RuntimeError("selected EEG channels contain nonfinite values")
    prepared = prepare_contiguous_segment(
        data_uv,
        channel_names=canonical,
        expected_channel_names=CBRAMOD_TUEG_REF_CHANNELS,
        source_sampling_rate_hz=250.0,
        source_unit="uV",
        contiguous_segment_bounds=(start_sample, stop_sample),
        patch_offset_seconds=2.0,
        n_temporal_patches=30,
        samples_per_patch=200,
        edge_margin_seconds=1.0,
    )
    out_dir = Path(receipt["private_output_dir"])
    out_dir.mkdir(parents=True, exist_ok=False, mode=0o700)
    input_path = out_dir / "cbramod_input_19x30x200.npy"
    np.save(input_path, prepared.patches_uv, allow_pickle=False)
    os.chmod(input_path, 0o600)
    input_sha = sha256_file(input_path)
    evidence_path = out_dir / "cpu_input_evidence_private.json"
    evidence = {
        "schema": "acmmm-mm2b-cpu-input-evidence-v1",
        "status": "CPU_INPUT_PREPARED",
        "receipt_id": receipt["receipt_id"],
        "verified_package_file_count": 17,
        "verified_package_total_bytes": 129120194,
        "eeg_file_bytes": int(setrow["bytes"]),
        "eeg_file_sha256": setrow["sha256"],
        "mne_version": mne.__version__,
        "sampling_rate_hz": 250.0,
        "channel_count": 60,
        "sample_count": int(raw.n_times),
        "duration_s": duration,
        "channel_sidecar_unit": "uV",
        "explicit_mne_data_unit": "uV",
        "unit_conversion_count": 1,
        "reference": "average reference, unchanged",
        "model_channel_names_source": list(selected_names),
        "model_channel_names_canonical": list(canonical),
        "boundary_annotation_count": len(boundary_onsets),
        "longest_contiguous_interval_s": float(stop_s - start_s),
        "segment_bounds_half_open_samples": [int(start_sample), int(stop_sample)],
        "selection_rule": "earliest 30-s context beginning 2 s inside the earliest longest continuous segment; 1-s resampling margins",
        "resampling": "polyphase 4/5; 250 Hz to 200 Hz, applied after isolating the single continuous segment",
        "additional_filtering": "none; preserve provider-processed signal",
        "additional_rereferencing": "none",
        "input_shape_channels_patches_samples": list(prepared.patches_uv.shape),
        "input_dtype": str(prepared.patches_uv.dtype),
        "input_sha256": input_sha,
        "median_channel_std_uV": float(np.median(np.std(prepared.patches_uv, axis=(1, 2)))),
        "absolute_max_uV": float(np.max(np.abs(prepared.patches_uv))),
        "finite": bool(np.isfinite(prepared.patches_uv).all()),
        "input_bytes": int(input_path.stat().st_size),
        "cross_modal_calculation": False,
        "fMRI_model_inference": False,
    }
    write_private_json(evidence_path, evidence)
    receipt.update({
        "status": "CPU_INPUT_PREPARED",
        "prepared_input_path": str(input_path),
        "prepared_input_sha256": input_sha,
        "prepared_input_bytes": int(input_path.stat().st_size),
        "cpu_evidence_path": str(evidence_path),
        "cpu_evidence_sha256": sha256_file(evidence_path),
    })
    write_private_json(receipt_path, receipt)
    return {
        "input_shape": list(prepared.patches_uv.shape),
        "input_bytes": int(input_path.stat().st_size),
        "finite": bool(np.isfinite(prepared.patches_uv).all()),
        "duration_seconds": 30,
        "channel_count": len(selected_names),
        "receipt_status": receipt["status"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--receipt", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.receipt), sort_keys=True))


if __name__ == "__main__":
    main()
