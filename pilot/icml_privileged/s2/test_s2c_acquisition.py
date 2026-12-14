from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from s2c_acquisition import (  # noqa: E402
    S2CError,
    validate_acquisition_inputs,
)


def git_blob_sha(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


class AcquisitionGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.payload = b"pinned eeg metadata"
        self.train_subjects = [f"sub-{i:03d}" for i in range(1, 25)]
        self.validation_subjects = [f"sub-{i:03d}" for i in range(25, 33)]
        self.locked_subjects = [f"sub-{i:03d}" for i in range(33, 41)]
        self.train_subject = self.train_subjects[0]
        self.locked_subject = self.locked_subjects[0]
        self.rows = [
            {
                "path": f"{self.train_subject}/eeg/{self.train_subject}_task-P3_eeg.json",
                "size": len(self.payload),
                "checksum_algorithm": "sha256",
                "checksum": hashlib.sha256(self.payload).hexdigest(),
                "bytes_url": f"https://data.nemar.org/nm000132/v1.1.1/{self.train_subject}/eeg/{self.train_subject}_task-P3_eeg.json",
                "url": f"https://data.nemar.org/nm000132/v1.1.1/{self.train_subject}/eeg/{self.train_subject}_task-P3_eeg.json",
            }
        ]
        source = [dict(self.rows[0])]
        self.source_bytes = json.dumps(source, separators=(",", ":")).encode()
        self.source_sha = hashlib.sha256(self.source_bytes).hexdigest()
        lines = ["participant\trole"]
        lines.extend(f"{s}\ttrain" for s in self.train_subjects)
        lines.extend(f"{s}\tvalidation" for s in self.validation_subjects)
        lines.extend(f"{s}\tlocked_test" for s in self.locked_subjects)
        self.role_bytes = ("\n".join(lines) + "\n").encode()
        self.files = {
            "manifest_sha256": self.source_sha,
            "dataset_version": "v1.1.1",
            "included_roles": ["train", "validation"],
            "files": self.rows,
        }

    def validate(self, **changes):
        args = {
            "source_manifest_bytes": self.source_bytes,
            "role_manifest_bytes": self.role_bytes,
            "file_manifest": self.files,
            "max_raw_bytes": 5 * 1024**3,
            "max_total_bytes": 10 * 1024**3,
            "existing_output_bytes": 0,
            "expected_source_sha256": hashlib.sha256(self.source_bytes).hexdigest(),
            "expected_role_sha256": hashlib.sha256(self.role_bytes).hexdigest(),
            "expected_files_sha256": hashlib.sha256(
                (json.dumps(self.files, indent=2) + "\n").encode()
            ).hexdigest(),
        }
        args.update(changes)
        return validate_acquisition_inputs(**args)

    def test_allows_exact_train_validation_entry(self):
        result = self.validate()
        self.assertEqual([r["path"] for r in result], [self.rows[0]["path"]])

    def test_rejects_locked_test_paths(self):
        locked = dict(self.rows[0], path=f"{self.locked_subject}/eeg/{self.locked_subject}_task-P3_eeg.json")
        with self.assertRaises(S2CError):
            self.validate(file_manifest=dict(self.files, files=[locked]))

    def test_rejects_stale_source_manifest_hash(self):
        bad = dict(self.files, manifest_sha256="0" * 64)
        with self.assertRaises(S2CError):
            self.validate(file_manifest=bad)

    def test_rejects_source_row_or_size_mismatch(self):
        changed = dict(self.rows[0], size=self.rows[0]["size"] + 1)
        with self.assertRaises(S2CError):
            self.validate(file_manifest=dict(self.files, files=[changed]))

    def test_rejects_unpinned_or_external_urls(self):
        changed = dict(self.rows[0], bytes_url="https://example.com/data")
        source = [changed]
        source_bytes = json.dumps(source, separators=(",", ":")).encode()
        files = dict(self.files, manifest_sha256=hashlib.sha256(source_bytes).hexdigest(), files=[changed])
        with self.assertRaises(S2CError):
            self.validate(source_manifest_bytes=source_bytes, file_manifest=files)

    def test_rejects_path_traversal(self):
        changed = dict(self.rows[0], path=f"{self.train_subject}/../../sub-040/file")
        source_bytes = json.dumps([changed], separators=(",", ":")).encode()
        files = dict(self.files, manifest_sha256=hashlib.sha256(source_bytes).hexdigest(), files=[changed])
        with self.assertRaises(S2CError):
            self.validate(source_manifest_bytes=source_bytes, file_manifest=files)

    def test_enforces_per_dataset_and_total_storage_caps(self):
        with self.assertRaises(S2CError):
            self.validate(max_raw_bytes=len(self.payload) - 1)
        with self.assertRaises(S2CError):
            self.validate(existing_output_bytes=10 * 1024**3)


if __name__ == "__main__":
    unittest.main()
