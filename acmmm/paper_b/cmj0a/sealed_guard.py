#!/usr/bin/env python3
"""Fail-closed sealed-partition and acquisition allowlist guard for CMJ-0A."""
from __future__ import annotations

import hashlib
import json
import posixpath
from pathlib import Path

AUTHORIZED_PARTITIONS = ("source_train", "validation", "dev_test")
SEALED_PARTITION = "sealed_final_test"
FILE_SUFFIXES = (".edf", "_sleepscoring.edf", "_sleepscoring.txt")
EXPECTED_COUNTS = {"source_train": 90, "validation": 20, "dev_test": 20, "sealed_final_test": 21}


class SealedAccessError(RuntimeError):
    """Raised when a sealed subject/file or non-allowlisted path is requested."""


def _canonical_payload_sha256(manifest: dict) -> str:
    blob = json.dumps({k: v for k, v in manifest.items() if k != "payload_sha256"},
                      sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


class SealedGuard:
    def __init__(self, manifest_path: str | Path):
        self.manifest_path = Path(manifest_path)
        self.manifest = json.loads(self.manifest_path.read_text())
        if self.manifest.get("schema") != "cmj0a-hmc-frozen-partition-manifest-v1":
            raise ValueError("unexpected partition manifest schema")
        if self.manifest.get("payload_sha256") != _canonical_payload_sha256(self.manifest):
            raise ValueError("partition manifest payload SHA-256 mismatch")
        self.partitions = self.manifest.get("partitions", {})
        if set(self.partitions) != set(EXPECTED_COUNTS):
            raise ValueError("unexpected partition names")
        self.authorized_subjects: set[str] = set()
        self.sealed_subjects: set[str] = set()
        for name, expected in EXPECTED_COUNTS.items():
            ids = list(self.partitions[name].get("subject_ids", []))
            if len(ids) != expected or len(set(ids)) != expected:
                raise ValueError(f"bad count/uniqueness for partition {name}")
            if name == SEALED_PARTITION:
                self.sealed_subjects.update(ids)
            else:
                self.authorized_subjects.update(ids)
        if self.authorized_subjects & self.sealed_subjects:
            raise ValueError("authorized/sealed subject overlap")
        if len(self.authorized_subjects) != 130 or len(self.sealed_subjects) != 21:
            raise ValueError("expected 130 authorized and 21 sealed subjects")
        if len(self.authorized_subjects | self.sealed_subjects) != 151:
            raise ValueError("partition union must be 151 subjects")
        self._allowed_files = {
            f"recordings/{sid}{suffix}" for sid in sorted(self.authorized_subjects) for suffix in FILE_SUFFIXES
        }
        if len(self._allowed_files) != 390:
            raise ValueError("allowlist must contain 390 files")
        # Defensive: no sealed subject string may occur in allowed paths.
        for sid in self.sealed_subjects:
            if any(sid in p for p in self._allowed_files):
                raise ValueError(f"sealed subject leaked into allowlist: {sid}")

    def partition_of(self, subject_id: str) -> str | None:
        for name, rec in self.partitions.items():
            if subject_id in set(rec["subject_ids"]):
                return name
        return None

    def raise_if_sealed(self, subject_id: str) -> None:
        if subject_id in self.sealed_subjects:
            raise SealedAccessError(f"SEALED SUBJECT ACCESS DENIED: {subject_id}")

    def is_authorized_subject(self, subject_id: str) -> bool:
        self.raise_if_sealed(subject_id)
        return subject_id in self.authorized_subjects

    def assert_authorized_subject(self, subject_id: str, partition: str | None = None) -> None:
        self.raise_if_sealed(subject_id)
        if subject_id not in self.authorized_subjects:
            raise SealedAccessError(f"UNKNOWN/UNAUTHORIZED SUBJECT: {subject_id}")
        if partition is not None and self.partition_of(subject_id) != partition:
            raise SealedAccessError(f"subject {subject_id} not in requested partition {partition}")

    def authorized_files(self) -> list[str]:
        return sorted(self._allowed_files)

    def allowed_file_set(self) -> set[str]:
        return set(self._allowed_files)

    def normalize_relative_path(self, path: str | Path) -> str:
        p = str(path).replace("\\", "/")
        if p.startswith("/") or ".." in p.split("/"):
            raise SealedAccessError(f"PATH TRAVERSAL/ABSOLUTE PATH DENIED: {path}")
        norm = posixpath.normpath(p)
        if norm.startswith("../") or norm == "..":
            raise SealedAccessError(f"PATH ESCAPE DENIED: {path}")
        return norm

    def assert_path_allowed(self, path: str | Path) -> str:
        norm = self.normalize_relative_path(path)
        # Check sealed ID substrings explicitly for fail-closed diagnostics.
        for sid in self.sealed_subjects:
            if sid in norm:
                raise SealedAccessError(f"SEALED PATH ACCESS DENIED: {norm}")
        parts = norm.split("/")
        if len(parts) != 2 or parts[0] != "recordings":
            raise SealedAccessError(f"PATH OUTSIDE RECORDINGS ALLOWLIST: {norm}")
        if norm not in self._allowed_files:
            raise SealedAccessError(f"FILE NOT IN FROZEN ALLOWLIST: {norm}")
        return norm

    def assert_subject_paths_allowed(self, subject_id: str) -> list[str]:
        self.assert_authorized_subject(subject_id)
        paths = [f"recordings/{subject_id}{suffix}" for suffix in FILE_SUFFIXES]
        return [self.assert_path_allowed(p) for p in paths]


def default_manifest_path() -> Path:
    return Path(__file__).resolve().with_name("HMC_FROZEN_PARTITION_MANIFEST.json")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(default_manifest_path()))
    ap.add_argument("--check-path", default=None)
    ap.add_argument("--check-subject", default=None)
    args = ap.parse_args()
    guard = SealedGuard(args.manifest)
    if args.check_subject:
        guard.assert_authorized_subject(args.check_subject)
        print("AUTHORIZED", args.check_subject, guard.partition_of(args.check_subject))
    if args.check_path:
        print("ALLOWED", guard.assert_path_allowed(args.check_path))
    if not args.check_subject and not args.check_path:
        print(json.dumps({"authorized_subjects": len(guard.authorized_subjects), "sealed_subjects": len(guard.sealed_subjects),
                          "authorized_files": len(guard.authorized_files())}))
