#!/usr/bin/env python3
"""Fail-closed S2D train/validation P3 adaptation under the frozen v1 contract."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path, PurePosixPath

from pilot.icml_privileged.s2.s2c_acquisition import (
    EXPECTED_FILES_SHA256,
    EXPECTED_ROLE_SHA256,
    EXPECTED_SOURCE_SHA256,
    RAW_LIMIT_BYTES,
    TOTAL_LIMIT_BYTES,
    S2CError,
    _file_checksum,
    parse_roles,
    tree_bytes,
    validate_acquisition_inputs,
)
from pilot.icml_privileged.s2.s2d_erp_preprocessing import PreprocessError, preprocess_eeglab_recording


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_cumulative_budget(s2c_root: Path, s2d_root: Path, addition: int = 0) -> int:
    total = tree_bytes(s2c_root) + tree_bytes(s2d_root) + addition
    if total > TOTAL_LIMIT_BYTES:
        raise S2CError("cumulative S2C/S2D output would exceed the 10 GiB cap")
    return total


def _load_inputs(metadata: Path):
    source_bytes = (metadata / "erp-core-v1.1.1-manifest.json").read_bytes()
    role_bytes = (metadata / "erp-core-p3-roles.tsv").read_bytes()
    file_bytes = (metadata / "erp-core-p3-train-validation-files.json").read_bytes()
    file_manifest = json.loads(file_bytes)
    if _sha(file_bytes) != EXPECTED_FILES_SHA256:
        raise S2CError("file allowlist differs from the sealed S2B manifest")
    rows = validate_acquisition_inputs(
        source_manifest_bytes=source_bytes,
        role_manifest_bytes=role_bytes,
        file_manifest=file_manifest,
        max_raw_bytes=RAW_LIMIT_BYTES,
        max_total_bytes=TOTAL_LIMIT_BYTES,
        existing_output_bytes=0,
    )
    roles = parse_roles(role_bytes)
    return source_bytes, role_bytes, file_bytes, roles, rows


def _verify_file_rows(rows, dataset_root: Path, roles: dict[str, str],
                      participants: set[str]) -> dict[str, list[dict]]:
    by_participant: dict[str, list[dict]] = {}
    for row in rows:
        rel = PurePosixPath(row["path"])
        participant = rel.parts[0]
        role = roles.get(participant)
        if role not in {"train", "validation"}:
            raise S2CError("S2D attempted to construct a non-train/validation file path")
        if participant not in participants:
            continue
        path = dataset_root.joinpath(*rel.parts)
        if not path.is_file() or path.stat().st_size != row["size"]:
            raise S2CError(f"missing or wrong-sized allowlisted P3 file: {rel.name}")
        actual = _file_checksum(path, row["checksum_algorithm"], row["size"])
        if actual != row["checksum"]:
            raise S2CError(f"pinned NEMAR checksum mismatch: {rel.name}")
        by_participant.setdefault(participant, []).append(row)
    if any(len(items) != 5 for items in by_participant.values()):
        raise S2CError("each approved P3 participant must have the five pinned EEG/event metadata files")
    if set(by_participant) != participants:
        raise S2CError("selected S2D participants do not match the requested allowlisted scope")
    return by_participant


def _process_one(participant: str, role: str, rows: list[dict], dataset_root: Path,
                 output_root: Path, config_sha256: str) -> dict:
    by_suffix = {PurePosixPath(r["path"]).name.rsplit("_", 1)[-1]: r for r in rows}
    prefix = f"{participant}_task-P3_"
    files = {PurePosixPath(r["path"]).name: dataset_root / r["path"] for r in rows}
    set_path = next((p for name, p in files.items() if name == prefix + "eeg.set"), None)
    channels_path = next((p for name, p in files.items() if name == prefix + "channels.tsv"), None)
    events_path = next((p for name, p in files.items() if name == prefix + "events.tsv"), None)
    json_path = next((p for name, p in files.items() if name == prefix + "eeg.json"), None)
    fdt_path = next((p for name, p in files.items() if name == prefix + "eeg.fdt"), None)
    if not all((set_path, channels_path, events_path, json_path, fdt_path)):
        raise S2CError("P3 participant file set does not match exact pinned naming")
    sidecar = json.loads(json_path.read_text())
    if sidecar.get("SamplingFrequency") != 1024 or sidecar.get("EEGReference") != "CMS":
        raise S2CError("P3 sidecar sampling/reference differs from frozen source metadata")
    if sidecar.get("EEGChannelCount") != 30 or sidecar.get("EOGChannelCount") != 3:
        raise S2CError("P3 sidecar channel counts differ from the frozen source metadata")
    result, summary = preprocess_eeglab_recording(set_path, channels_path, events_path)
    if result.eeg.shape[0] != len(result.labels) or result.eog.shape[0] != len(result.labels):
        raise PreprocessError("common epoch/label/EOG row alignment failed")
    dest = output_root / role / f"{participant}.npz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise S2CError("S2D output already exists; refusing implicit overwrite")
    import numpy as np

    np.savez_compressed(dest, eeg_uv=result.eeg, eog_uv=result.eog, labels=result.labels,
                        source_onsets_s=result.source_onsets_s)
    summary.update({"role": role, "participant": participant, "source_files": {
        PurePosixPath(row["path"]).name: {"size": row["size"], "expected_checksum": row["checksum"],
                                           "algorithm": row["checksum_algorithm"]} for row in rows},
        "output_relative_path": str(dest.relative_to(output_root)),
        "output_sha256": _sha(dest.read_bytes()), "output_bytes": dest.stat().st_size,
        "config_sha256": config_sha256, "eeg_units": "microvolts; divide by 100 exactly once during CBraMod extraction"})
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--s2c-budget-root", type=Path, required=True)
    parser.add_argument("--s2d-budget-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scope", choices=("smoke", "train-validation"), required=True)
    parser.add_argument("--download-receipt", type=Path, default=None)
    args = parser.parse_args()

    config_bytes = args.config.read_bytes()
    config = json.loads(config_bytes)
    if config.get("stage") != "ICML-S2D" or config.get("status") != "sealed_before_S2D_validation_signal_inspection":
        raise S2CError("missing or unsealed S2D configuration")
    config_sha = _sha(config_bytes)
    source_bytes, role_bytes, file_bytes, roles, rows = _load_inputs(args.metadata_dir)
    if args.scope == "smoke":
        selected = [sorted(p for p, role in roles.items() if role == "train")[0]]
    else:
        selected = sorted(p for p, role in roles.items() if role in {"train", "validation"})
        if len(selected) != 32:
            raise S2CError("full S2D scope must contain only the frozen 24/8 train/validation participants")
    all_groups = _verify_file_rows(rows, args.dataset_root, roles, set(selected))
    if args.download_receipt:
        receipt = json.loads(args.download_receipt.read_text())
        if receipt.get("source_manifest_sha256") != EXPECTED_SOURCE_SHA256 or receipt.get("role_manifest_sha256") != EXPECTED_ROLE_SHA256:
            raise S2CError("download receipt is bound to different source/role manifests")
        if receipt.get("full_train_validation_file_manifest_sha256") != EXPECTED_FILES_SHA256 or receipt.get("scope") != "train-validation":
            raise S2CError("download receipt does not cover the frozen train/validation file allowlist")
        if receipt.get("verified_bytes") != sum(r["size"] for r in rows):
            raise S2CError("download receipt byte count differs from the frozen allowlist")

    estimate = sum(r["size"] for p in selected for r in all_groups[p])
    _check_cumulative_budget(args.s2c_budget_root, args.s2d_budget_root, estimate)
    args.output_root.mkdir(parents=True, exist_ok=True)
    summaries = []
    for participant in selected:
        _check_cumulative_budget(args.s2c_budget_root, args.s2d_budget_root)
        role = roles[participant]
        if role not in {"train", "validation"}:
            raise S2CError("locked-test role reached the processing loop")
        summaries.append(_process_one(participant, role, all_groups[participant], args.dataset_root,
                                       args.output_root, config_sha))
    output_manifest = {"stage": "S2D", "config_sha256": config_sha,
                       "source_manifest_sha256": _sha(source_bytes),
                       "role_manifest_sha256": _sha(role_bytes),
                       "file_allowlist_sha256": _sha(file_bytes), "scope": args.scope,
                       "participant_count": len(summaries),
                       "participant_details": summaries,
                       "locked_test_files_opened": False}
    manifest_path = args.output_root / f"preprocessing-{args.scope}.private.json"
    if manifest_path.exists():
        raise S2CError("S2D output manifest exists; refusing implicit overwrite")
    manifest_path.write_text(json.dumps(output_manifest, indent=2) + "\n")
    _check_cumulative_budget(args.s2c_budget_root, args.s2d_budget_root)
    # Public aggregate excludes participant labels, paths, and file-level hashes.
    eligible = {k: sum(s["eligible_by_class"][k] for s in summaries) for k in ("non_target", "target")}
    retained = {k: sum(s["retained_by_class"][k] for s in summaries) for k in ("non_target", "target")}
    reasons = {}
    for summary in summaries:
        for reason, count in summary["rejection_counts_overlapping_reasons"].items():
            reasons[reason] = reasons.get(reason, 0) + count
    public = {"stage": "S2D", "scope": args.scope, "participants": len(summaries),
              "role_counts": {r: sum(s["role"] == r for s in summaries) for r in ("train", "validation")},
              "eligible_correct_trials_by_class": eligible, "retained_trials_by_class": retained,
              "rejection_reason_counts_overlapping": reasons,
              "participant_level_private_manifest_sha256": _sha(manifest_path.read_bytes()),
              "locked_test_files_opened": False}
    print(json.dumps(public, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (S2CError, PreprocessError) as exc:
        print(f"S2D P3 preprocessing blocked: {exc}", file=sys.stderr)
        raise SystemExit(2)
