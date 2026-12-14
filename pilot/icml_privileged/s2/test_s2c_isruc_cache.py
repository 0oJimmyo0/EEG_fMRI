from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from audit_isruc_cache import ISRUCQAError, _read_npy, audit_cache, build_allowlist  # noqa: E402


class ISRUCAllowlistTests(unittest.TestCase):
    def setUp(self):
        self.train_id = "ISRUC-group1-1"
        self.val_id = "ISRUC-group1-2"
        self.test_id = "ISRUC-group1-3"
        self.train_file = f"{self.train_id}/{self.train_id}-0.npy"
        self.val_file = f"{self.val_id}/{self.val_id}-0.npy"
        self.test_file = f"{self.test_id}/{self.test_id}-0.npy"
        self.split = {"train": [self.train_file], "val": [self.val_file], "test": [self.test_file]}
        self.split_bytes = json.dumps(self.split).encode()
        self.expected = hashlib.sha256(self.split_bytes).hexdigest()
        self.participant_counts = {"train": 1, "val": 1}

    def test_allowlist_uses_train_and_validation_only(self):
        allowed = build_allowlist(self.split_bytes, self.expected, self.participant_counts)
        self.assertEqual(allowed, {"train": [self.train_file], "val": [self.val_file]})
        self.assertNotIn(self.test_file, sum(allowed.values(), []))

    def test_rejects_stale_split_hash_and_role_overlap(self):
        with self.assertRaises(ISRUCQAError):
            build_allowlist(self.split_bytes, "0" * 64, self.participant_counts)
        overlap = {"train": [self.train_file], "val": [self.train_file], "test": []}
        data = json.dumps(overlap).encode()
        with self.assertRaises(ISRUCQAError):
            build_allowlist(data, hashlib.sha256(data).hexdigest(), self.participant_counts)

    def test_test_file_is_not_opened(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for role, relative in (("seq", self.train_file), ("labels", self.train_file), ("seq", self.val_file), ("labels", self.val_file)):
                path = root / role / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                shape = (20, 6, 6000) if role == "seq" else (20,)
                value = np.zeros(shape, dtype=np.float32) if role == "seq" else np.zeros(shape, dtype=np.int64)
                np.save(path, value, allow_pickle=False)
            # If the implementation accidentally opens any test-role path, the
            # intentionally invalid object arrays make that access fail.
            path = root / "seq" / self.test_file
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, np.array([object()], dtype=object), allow_pickle=True)
            public, rows = audit_cache(
                split_bytes=self.split_bytes,
                data_root=root,
                expected_split_sha256=self.expected,
                expected_participants=self.participant_counts,
                workers=2,
            )
            self.assertEqual(public["locked_test_files_read"], 0)
            self.assertEqual(len(rows), 4)

    def test_rejects_missing_or_mismatched_sequence_label_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for role, relative in (("seq", self.train_file), ("labels", self.train_file), ("seq", self.val_file)):
                path = root / role / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                shape = (20, 6, 6000) if role == "seq" else (20,)
                np.save(path, np.zeros(shape, dtype=np.float32), allow_pickle=False)
            with self.assertRaises(ISRUCQAError):
                audit_cache(
                    split_bytes=self.split_bytes,
                    data_root=root,
                    expected_split_sha256=self.expected,
                    expected_participants=self.participant_counts,
                )

    def test_rejects_nonfinite_signal_and_out_of_range_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for role, relative in (("seq", self.train_file), ("labels", self.train_file), ("seq", self.val_file), ("labels", self.val_file)):
                path = root / role / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                shape = (20, 6, 6000) if role == "seq" else (20,)
                value = np.zeros(shape, dtype=np.float32)
                if role == "seq" and relative == self.train_file:
                    value[0, 0, 0] = np.nan
                if role == "labels" and relative == self.val_file:
                    value[0] = 9
                np.save(path, value, allow_pickle=False)
            with self.assertRaises(ISRUCQAError):
                audit_cache(
                    split_bytes=self.split_bytes,
                    data_root=root,
                    expected_split_sha256=self.expected,
                    expected_participants=self.participant_counts,
                    workers=2,
                )

    def test_rejects_object_arrays_without_pickle_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "object.npy"
            value = np.empty((20, 6, 6000), dtype=object)
            value.fill(0)
            np.save(path, value, allow_pickle=True)
            with self.assertRaises(ISRUCQAError):
                _read_npy(path, (20, 6, 6000), labels=False)


if __name__ == "__main__":
    unittest.main()
