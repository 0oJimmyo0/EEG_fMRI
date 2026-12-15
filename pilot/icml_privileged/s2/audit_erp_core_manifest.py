#!/usr/bin/env python3
"""Qualify the versioned ERP CORE P3 file manifest, without reading EEG data.

The input is NEMAR's versioned manifest.json (metadata only). This helper
never fetches a data-file URL. Source: https://docs.nemar.org/datasets/download
and https://data.nemar.org/nm000132/v1.1.1/manifest.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any


EXPECTED_SUBJECTS = 40
REQUIRED_SUFFIXES = (
    "_task-P3_eeg.set",
    "_task-P3_eeg.fdt",
    "_task-P3_events.tsv",
    "_task-P3_channels.tsv",
    "_task-P3_eeg.json",
)


def summarize_manifest(entries: list[dict[str, Any]], seed: int = 20261214) -> dict[str, Any]:
    """Return a fixed 24/8/8 role split and train/validation-only file list."""
    participant_entries = [
        entry for entry in entries
        if entry.get("path", "").startswith("sub-")
        and "_task-P3_" in entry.get("path", "")
    ]
    by_subject: dict[str, list[dict[str, Any]]] = {}
    for entry in participant_entries:
        subject = entry["path"].split("/", 1)[0]
        by_subject.setdefault(subject, []).append(entry)

    eligible = sorted(
        subject for subject, subject_files in by_subject.items()
        if all(any(row["path"].endswith(suffix) for row in subject_files)
               for suffix in REQUIRED_SUFFIXES)
    )
    if len(eligible) != EXPECTED_SUBJECTS:
        raise ValueError(
            f"expected exactly 40 eligible P3 participants; found {len(eligible)}"
        )

    shuffled = eligible.copy()
    random.Random(seed).shuffle(shuffled)
    participant_roles = {
        subject: ("train" if index < 24 else "validation" if index < 32 else "locked_test")
        for index, subject in enumerate(shuffled)
    }
    train_validation_files = [
        row for row in participant_entries
        if participant_roles[row["path"].split("/", 1)[0]] in ("train", "validation")
    ]
    raw_files = [
        row for row in train_validation_files
        if row["path"].endswith(("_task-P3_eeg.set", "_task-P3_eeg.fdt"))
    ]
    file_types = Counter(row["path"].rsplit(".", 1)[-1] for row in participant_entries)

    return {
        "dataset_version": "v1.1.1",
        "seed": seed,
        "split_algorithm": "sorted subject labels shuffled by Python random.Random(seed); first 24 train, next 8 validation, last 8 locked_test",
        "eligible_participant_count": len(eligible),
        "split_counts": {
            role: sum(value == role for value in participant_roles.values())
            for role in ("train", "validation", "locked_test")
        },
        "participant_roles": participant_roles,
        "participant_p3_file_count_by_extension": dict(sorted(file_types.items())),
        "train_validation_files": sorted(train_validation_files, key=lambda row: row["path"]),
        "train_validation_raw_eeg_bytes": sum(row["size"] for row in raw_files),
        "train_validation_all_p3_file_bytes": sum(row["size"] for row in train_validation_files),
        "all_participant_p3_file_bytes": sum(row["size"] for row in participant_entries),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--roles-output", required=True, type=Path)
    parser.add_argument("--train-validation-files-output", required=True, type=Path)
    args = parser.parse_args()

    raw = args.manifest.read_bytes()
    entries = json.loads(raw)
    result = summarize_manifest(entries)
    args.roles_output.parent.mkdir(parents=True, exist_ok=True)
    args.roles_output.write_text(
        "participant\trole\n" + "".join(
            f"{subject}\t{role}\n" for subject, role in sorted(result["participant_roles"].items())
        )
    )
    file_manifest = {
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "dataset_version": result["dataset_version"],
        "included_roles": ["train", "validation"],
        "files": result["train_validation_files"],
    }
    args.train_validation_files_output.parent.mkdir(parents=True, exist_ok=True)
    args.train_validation_files_output.write_text(json.dumps(file_manifest, indent=2) + "\n")
    public = {key: value for key, value in result.items()
              if key not in ("participant_roles", "train_validation_files")}
    public.update({
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "role_manifest_sha256": hashlib.sha256(args.roles_output.read_bytes()).hexdigest(),
        "train_validation_file_manifest_sha256": hashlib.sha256(
            args.train_validation_files_output.read_bytes()
        ).hexdigest(),
    })
    print(json.dumps(public, indent=2))


if __name__ == "__main__":
    main()
