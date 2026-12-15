#!/usr/bin/env python3
"""Audit only the frozen ISRUC train/validation cache files.

The split manifest also records the historical test role. Data paths are
constructed only from train/val entries; this code never forms, stats, or
opens a test-role path.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np


EXPECTED_SPLIT_SHA256 = "253008f042c7698b17e5e9110c62c776d97238ba09ad6ffe82d75ad7b5839c79"
EXPECTED_SEQ_SHAPE = (20, 6, 6000)
EXPECTED_LABEL_SHAPE = (20,)
LABELS = {0, 1, 2, 3, 4}


class ISRUCQAError(RuntimeError):
    pass


def build_allowlist(
    split_bytes: bytes,
    expected_sha256: str = EXPECTED_SPLIT_SHA256,
    expected_participants: dict[str, int] | None = None,
) -> dict[str, list[str]]:
    if hashlib.sha256(split_bytes).hexdigest() != expected_sha256:
        raise ISRUCQAError("historical ISRUC split manifest hash mismatch")
    try:
        split = json.loads(split_bytes)
    except Exception as exc:
        raise ISRUCQAError(f"invalid split manifest: {exc}") from exc
    if not isinstance(split, dict) or not isinstance(split.get("train"), list) or not isinstance(split.get("val"), list):
        raise ISRUCQAError("split manifest lacks train/val path lists")
    allowlist: dict[str, list[str]] = {}
    participants: dict[str, set[str]] = {}
    for role in ("train", "val"):
        entries = split[role]
        if not entries or len(entries) != len(set(entries)):
            raise ISRUCQAError(f"empty or duplicate paths in {role} split")
        clean = []
        subjects = set()
        for entry in entries:
            if not isinstance(entry, str):
                raise ISRUCQAError("split path is not a string")
            path = PurePosixPath(entry)
            if path.is_absolute() or ".." in path.parts or len(path.parts) != 2 or path.suffix != ".npy":
                raise ISRUCQAError("unsafe or malformed ISRUC split path")
            subject = path.parts[0]
            if not re.fullmatch(r"ISRUC-group1-[0-9]+", subject) or not path.name.startswith(subject + "-"):
                raise ISRUCQAError("ISRUC cache path does not encode its participant")
            clean.append(path.as_posix())
            subjects.add(subject)
        allowlist[role] = sorted(clean)
        participants[role] = subjects
    if participants["train"] & participants["val"]:
        raise ISRUCQAError("train and validation participants overlap")
    expected_participants = expected_participants or {"train": 70, "val": 15}
    if any(len(participants[role]) != expected_participants[role] for role in ("train", "val")):
        raise ISRUCQAError("historical ISRUC role counts differ from 70/15")
    return allowlist


def _read_npy(path: Path, expected_shape: tuple[int, ...], *, labels: bool) -> tuple[str, dict[str, Any]]:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    try:
        value = np.load(io.BytesIO(raw), allow_pickle=False)
    except Exception as exc:
        raise ISRUCQAError(f"invalid NPY file ({path.name}): {exc}") from exc
    if value.shape != expected_shape:
        raise ISRUCQAError(f"incorrect NPY shape for {path.name}: {value.shape}")
    if value.dtype.hasobject or not np.issubdtype(value.dtype, np.number):
        raise ISRUCQAError(f"non-numeric/object NPY dtype for {path.name}")
    if not np.isfinite(value).all():
        raise ISRUCQAError(f"nonfinite values in {path.name}")
    result: dict[str, Any] = {"sha256": digest, "size": len(raw), "dtype": str(value.dtype)}
    if labels:
        rounded = np.rint(value)
        if not np.array_equal(value, rounded):
            raise ISRUCQAError(f"nonintegral class labels in {path.name}")
        label_values = {int(x) for x in rounded.reshape(-1)}
        if not label_values <= LABELS:
            raise ISRUCQAError(f"out-of-range class labels in {path.name}")
        result["class_counts"] = {str(k): int(np.sum(rounded == k)) for k in sorted(LABELS)}
    else:
        flat = value.reshape(-1)
        result["min"] = float(flat.min())
        result["max"] = float(flat.max())
        result["mean"] = float(flat.mean(dtype=np.float64))
        result["std"] = float(flat.std(dtype=np.float64))
    return digest, result


def audit_cache(
    *, split_bytes: bytes, data_root: Path, expected_split_sha256: str = EXPECTED_SPLIT_SHA256,
    expected_participants: dict[str, int] | None = None, workers: int = 1,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    allowlist = build_allowlist(split_bytes, expected_split_sha256, expected_participants)
    if expected_participants is not None:
        # Small synthetic fixtures may override counts; production uses frozen defaults.
        split = json.loads(split_bytes)
        for role in ("train", "val"):
            if len({PurePosixPath(x).parts[0] for x in split[role]}) != expected_participants[role]:
                raise ISRUCQAError(f"unexpected {role} participant count")
    tasks: list[tuple[str, str, Path, tuple[int, ...], bool]] = []
    for role, entries in allowlist.items():
        for rel in entries:
            path = PurePosixPath(rel)
            seq = data_root / "seq" / path
            label = data_root / "labels" / path
            if not seq.is_file() or not label.is_file():
                raise ISRUCQAError(f"missing exact sequence/label pair for authorized {role} entry")
            tasks.append((role, "sequence", seq, EXPECTED_SEQ_SHAPE, False))
            tasks.append((role, "label", label, EXPECTED_LABEL_SHAPE, True))

    if workers < 1 or workers > 8:
        raise ISRUCQAError("workers must be in [1, 8]")
    per_role = {r: Counter() for r in ("train", "val")}
    private_rows: list[dict[str, Any]] = []

    def inspect(task: tuple[str, str, Path, tuple[int, ...], bool]):
        role, kind, path, shape, is_label = task
        _, summary = _read_npy(path, shape, labels=is_label)
        return role, kind, path, summary

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        for role, kind, path, summary in executor.map(inspect, tasks):
            per_role[role][kind + "_files"] += 1
            per_role[role]["bytes"] += summary["size"]
            private_rows.append({"role": role, "kind": kind, "relative_path": str(path.relative_to(data_root / ("seq" if kind == "sequence" else "labels"))), **summary})

    by_role = {}
    for role in ("train", "val"):
        labels_rows = [r for r in private_rows if r["role"] == role and r["kind"] == "label"]
        classes = Counter()
        for row in labels_rows:
            classes.update({int(k): v for k, v in row["class_counts"].items()})
        by_role[role] = {
            "participants": len({PurePosixPath(x).parts[0] for x in allowlist[role]}),
            "containers": len(allowlist[role]),
            "sequence_files": per_role[role]["sequence_files"],
            "label_files": per_role[role]["label_files"],
            "bytes_read": per_role[role]["bytes"],
            "epochs": len(allowlist[role]) * EXPECTED_LABEL_SHAPE[0],
            "class_counts": {str(k): int(classes[k]) for k in sorted(LABELS)},
        }
    public = {
        "split_sha256": hashlib.sha256(split_bytes).hexdigest(),
        "roles_accessed": ["train", "val"],
        "locked_test_files_read": 0,
        "shape": list(EXPECTED_SEQ_SHAPE),
        "label_shape": list(EXPECTED_LABEL_SHAPE),
        "class_ids_allowed": sorted(LABELS),
        "by_role": by_role,
        "verified_sequence_dtype_counts": {
            role: dict(Counter(r["dtype"] for r in private_rows if r["role"] == role and r["kind"] == "sequence"))
            for role in ("train", "val")
        },
        "units_sampling_rate_channel_names": "not stored in derived NPY; unresolved pending raw reconstruction",
    }
    return public, private_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--private-output", type=Path, required=True)
    parser.add_argument("--public-output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    split_bytes = args.split.read_bytes()
    public, private_rows = audit_cache(
        split_bytes=split_bytes, data_root=args.data_root, workers=args.workers,
    )
    args.private_output.parent.mkdir(parents=True, exist_ok=True)
    args.public_output.parent.mkdir(parents=True, exist_ok=True)
    args.private_output.write_text(json.dumps(private_rows, indent=2) + "\n")
    public["private_hash_manifest_sha256"] = hashlib.sha256(args.private_output.read_bytes()).hexdigest()
    args.public_output.write_text(json.dumps(public, indent=2) + "\n")
    print(json.dumps(public, indent=2))


if __name__ == "__main__":
    try:
        main()
    except ISRUCQAError as exc:
        print(f"ISRUC cache QA blocked: {exc}", file=sys.stderr)
        raise SystemExit(2)
