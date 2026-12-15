#!/usr/bin/env python3
"""Fail-closed, exact-file acquisition for the authorized ERP CORE P3 split.

The source manifest and role assignments are metadata. This utility only
downloads paths in the frozen train/validation allowlist; it has no operation
that enumerates or retrieves locked-test files.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse
from typing import Any


EXPECTED_SOURCE_SHA256 = "0d8f05e49bef1c31f0103725a64c42fe38d664327fb44991228a34fc5394e4e7"
EXPECTED_ROLE_SHA256 = "4fa05d4f80b47dfdd2e14de6fc31efaa0fdd6abe19216cf6293d9b27664f21f4"
EXPECTED_FILES_SHA256 = "2dfdc2dc6f3840d986ed75b2996373decf320e6c24f32a1288fb904149bb2e4e"
SOURCE_VERSION = "v1.1.1"
DATASET_PREFIX = "nm000132"
RAW_LIMIT_BYTES = 5 * 1024**3
TOTAL_LIMIT_BYTES = 10 * 1024**3


class S2CError(RuntimeError):
    """An acquisition or access-control verification failed."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_roles(role_manifest_bytes: bytes) -> dict[str, str]:
    try:
        lines = role_manifest_bytes.decode("utf-8").splitlines()
        rows = list(csv.DictReader(lines, delimiter="\t"))
    except Exception as exc:
        raise S2CError(f"invalid role manifest: {exc}") from exc
    if not rows or set(rows[0]) != {"participant", "role"}:
        raise S2CError("role manifest must have participant and role columns")
    roles: dict[str, str] = {}
    for row in rows:
        subject, role = row["participant"], row["role"]
        if not re.fullmatch(r"sub-[0-9]{3}", subject):
            raise S2CError("malformed participant label in frozen role manifest")
        if role not in {"train", "validation", "locked_test"}:
            raise S2CError("unknown participant role")
        if subject in roles:
            raise S2CError("duplicate participant in role manifest")
        roles[subject] = role
    counts = {r: sum(value == r for value in roles.values()) for r in ("train", "validation", "locked_test")}
    if counts != {"train": 24, "validation": 8, "locked_test": 8}:
        raise S2CError("frozen participant split is not the approved 24/8/8 split")
    return roles


def _safe_nemar_url(url: str, source_path: str) -> bool:
    parsed = urlparse(url)
    expected_path = f"/{DATASET_PREFIX}/{SOURCE_VERSION}/{source_path}"
    return (
        parsed.scheme == "https"
        and parsed.hostname == "data.nemar.org"
        and parsed.path == expected_path
        and not parsed.query
        and not parsed.fragment
    )


def validate_acquisition_inputs(
    *,
    source_manifest_bytes: bytes,
    role_manifest_bytes: bytes,
    file_manifest: dict[str, Any],
    max_raw_bytes: int,
    max_total_bytes: int,
    existing_output_bytes: int,
    expected_source_sha256: str = EXPECTED_SOURCE_SHA256,
    expected_role_sha256: str = EXPECTED_ROLE_SHA256,
    expected_files_sha256: str = EXPECTED_FILES_SHA256,
) -> list[dict[str, Any]]:
    """Validate immutable manifests and return only approved train/val rows."""
    source_sha = sha256_bytes(source_manifest_bytes)
    role_sha = sha256_bytes(role_manifest_bytes)
    files_sha = sha256_bytes((json.dumps(file_manifest, indent=2) + "\n").encode())
    # The private S2B files are sealed byte-for-byte. Tests may pass their own
    # explicit expected hashes, but production uses the immutable defaults.
    if source_sha != expected_source_sha256:
        raise S2CError("pinned NEMAR source manifest hash mismatch")
    if role_sha != expected_role_sha256:
        raise S2CError("frozen participant role manifest hash mismatch")
    if files_sha != expected_files_sha256:
        raise S2CError("frozen train/validation file manifest hash mismatch")

    try:
        source_rows = json.loads(source_manifest_bytes)
    except Exception as exc:
        raise S2CError(f"NEMAR manifest is not valid JSON: {exc}") from exc
    if not isinstance(source_rows, list):
        raise S2CError("NEMAR manifest root must be a list")
    source_by_path = {}
    for row in source_rows:
        path = row.get("path")
        if path in source_by_path:
            raise S2CError("duplicate path in source manifest")
        source_by_path[path] = row

    if file_manifest.get("dataset_version") != SOURCE_VERSION:
        raise S2CError("unexpected NEMAR version")
    if file_manifest.get("manifest_sha256") != source_sha:
        raise S2CError("file allowlist is bound to a different NEMAR manifest")
    if file_manifest.get("included_roles") != ["train", "validation"]:
        raise S2CError("file allowlist roles are not exactly train and validation")

    roles = parse_roles(role_manifest_bytes)
    rows = file_manifest.get("files")
    if not isinstance(rows, list) or not rows:
        raise S2CError("empty or malformed train/validation file allowlist")
    paths: set[str] = set()
    total = 0
    for row in rows:
        path = row.get("path")
        if not isinstance(path, str) or path in paths:
            raise S2CError("invalid or duplicate allowlisted path")
        paths.add(path)
        pure = PurePosixPath(path)
        if pure.is_absolute() or ".." in pure.parts or len(pure.parts) != 3 or pure.parts[1] != "eeg":
            raise S2CError("unsafe dataset path")
        role = roles.get(pure.parts[0])
        if role not in {"train", "validation"}:
            raise S2CError("allowlist contains a participant outside train/validation")
        if source_by_path.get(path) != row:
            raise S2CError("allowlisted file metadata differs from pinned source manifest")
        if row.get("url") != row.get("bytes_url"):
            raise S2CError("unreviewed byte URL differs from the pinned file URL")
        if not _safe_nemar_url(row["bytes_url"], path):
            raise S2CError("file URL is outside the pinned NEMAR v1.1.1 endpoint")
        if not isinstance(row.get("size"), int) or row["size"] <= 0:
            raise S2CError("invalid file size in NEMAR manifest")
        if row.get("checksum_algorithm") not in {"sha256", "git"}:
            raise S2CError("unsupported checksum algorithm")
        if not isinstance(row.get("checksum"), str):
            raise S2CError("missing file checksum")
        total += row["size"]

    if total > max_raw_bytes:
        raise S2CError("approved raw-data payload exceeds the per-dataset cap")
    if existing_output_bytes + total > max_total_bytes:
        raise S2CError("planned acquisition would exceed the total S2C storage cap")
    return sorted(rows, key=lambda row: row["path"])


def _file_checksum(path: Path, algorithm: str, expected_size: int) -> str:
    if algorithm == "sha256":
        digest = hashlib.sha256()
    elif algorithm == "git":
        digest = hashlib.sha1()
        digest.update(f"blob {expected_size}\0".encode())
    else:
        raise S2CError(f"unsupported checksum algorithm: {algorithm}")
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_bytes(root: Path) -> int:
    total = 0
    if not root.exists():
        return 0
    for parent, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = [d for d in dirs if not (Path(parent) / d).is_symlink()]
        for name in files:
            path = Path(parent) / name
            if path.is_file() and not path.is_symlink():
                total += path.stat().st_size
    return total


def _fetch_one(row: dict[str, Any], destination_root: Path) -> dict[str, Any]:
    relative = PurePosixPath(row["path"])
    destination = destination_root.joinpath(*relative.parts)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.stat().st_size != row["size"] or _file_checksum(destination, row["checksum_algorithm"], row["size"]) != row["checksum"]:
            raise S2CError(f"existing file failed pinned size/checksum: {relative.name}")
        return {"status": "verified_existing", "size": row["size"], "sha256": hashlib.sha256(destination.read_bytes()).hexdigest()}

    partial = destination.with_name(destination.name + ".s2c-partial")
    if partial.exists():
        raise S2CError("partial artifact exists; preserve and review it before retry")
    command = [
        "curl", "--fail", "--location", "--silent", "--show-error",
        "--max-time", "3600", "--output", str(partial), row["bytes_url"],
    ]
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if result.returncode:
        raise S2CError(f"curl failed for allowlisted file ({result.returncode}): {result.stderr.strip()[:500]}")
    if not partial.is_file() or partial.stat().st_size != row["size"]:
        raise S2CError("downloaded size does not match pinned NEMAR manifest")
    if _file_checksum(partial, row["checksum_algorithm"], row["size"]) != row["checksum"]:
        raise S2CError("downloaded bytes do not match pinned NEMAR checksum")
    partial.replace(destination)
    return {"status": "downloaded_verified", "size": row["size"], "sha256": hashlib.sha256(destination.read_bytes()).hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata-dir", type=Path, default=Path(".work/runs/s2b-feasibility"))
    parser.add_argument("--output-root", type=Path, default=Path(".work/runs/s2c/erp-core"))
    parser.add_argument("--budget-root", type=Path, default=Path(".work/runs/s2c"))
    parser.add_argument("--scope", choices=("smoke", "train-validation"), required=True)
    parser.add_argument("--download", action="store_true", help="fetch only the validated allowlist")
    args = parser.parse_args()

    metadata = args.metadata_dir
    source_bytes = (metadata / "erp-core-v1.1.1-manifest.json").read_bytes()
    roles_bytes = (metadata / "erp-core-p3-roles.tsv").read_bytes()
    file_manifest_bytes = (metadata / "erp-core-p3-train-validation-files.json").read_bytes()
    file_manifest = json.loads(file_manifest_bytes)
    if sha256_bytes(file_manifest_bytes) != EXPECTED_FILES_SHA256:
        raise S2CError("private file-manifest bytes do not match sealed S2B fingerprint")
    rows = validate_acquisition_inputs(
        source_manifest_bytes=source_bytes,
        role_manifest_bytes=roles_bytes,
        file_manifest=file_manifest,
        max_raw_bytes=RAW_LIMIT_BYTES,
        max_total_bytes=TOTAL_LIMIT_BYTES,
        existing_output_bytes=tree_bytes(args.budget_root),
    )

    if args.scope == "smoke":
        roles = parse_roles(roles_bytes)
        first_train = sorted(subject for subject, role in roles.items() if role == "train")[0]
        rows = [row for row in rows if PurePosixPath(row["path"]).parts[0] == first_train]
    raw_bytes = sum(row["size"] for row in rows)
    print(json.dumps({"scope": args.scope, "participant_count": len({PurePosixPath(r['path']).parts[0] for r in rows}), "file_count": len(rows), "planned_raw_bytes": raw_bytes, "download": args.download}))
    if not args.download:
        return

    results = []
    for row in rows:
        if tree_bytes(args.budget_root) + row["size"] > TOTAL_LIMIT_BYTES:
            raise S2CError("download would exceed the total S2C storage cap")
        results.append(_fetch_one(row, args.output_root))
    receipt = {
        "dataset_version": SOURCE_VERSION,
        "source_manifest_sha256": EXPECTED_SOURCE_SHA256,
        "role_manifest_sha256": EXPECTED_ROLE_SHA256,
        "full_train_validation_file_manifest_sha256": EXPECTED_FILES_SHA256,
        "scope": args.scope,
        "participant_count": len({PurePosixPath(r["path"]).parts[0] for r in rows}),
        "file_count": len(rows),
        "planned_bytes": raw_bytes,
        "verified_bytes": sum(result["size"] for result in results),
        "verified_files": results,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    receipt_path = args.output_root / f"acquisition-{args.scope}.private.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"status": "all_files_verified", "participant_count": receipt["participant_count"], "file_count": len(results), "verified_bytes": receipt["verified_bytes"], "receipt_sha256": sha256_bytes(receipt_path.read_bytes())}))


if __name__ == "__main__":
    try:
        main()
    except S2CError as exc:
        print(f"S2C acquisition blocked: {exc}", file=sys.stderr)
        raise SystemExit(2)
