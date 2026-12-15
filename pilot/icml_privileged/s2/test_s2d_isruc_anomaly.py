import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from pilot.icml_privileged.s2 import s2d_isruc_anomaly as qa


def npy_bytes(array):
    handle = io.BytesIO()
    np.save(handle, array, allow_pickle=False)
    return handle.getvalue()


class S2DISRUCAnomalyTests(unittest.TestCase):
    def test_exact_repeat_run_detects_only_exact_values(self):
        self.assertEqual(qa._max_exact_run(np.array([1, 1, 1, 2, 2])), 3)
        self.assertEqual(qa._max_exact_run(np.array([1.0, 1.0 + 1e-12, 1.0])), 1)

    def test_hash_mismatch_fails_before_loading_any_array(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(qa.S2DISRUCError, "split checksum"):
                qa.audit_train_only(split_bytes=b"wrong", private_manifest_bytes=b"[]",
                                    data_root=Path(tmp))

    def test_synthetic_audit_reads_train_only_and_checks_exact_cache_hashes(self):
        rel = "ISRUC-group1-1/ISRUC-group1-1-0.npy"
        split = b"sealed synthetic fixture"
        rng = np.random.default_rng(7)
        seq = rng.normal(size=qa.EXPECTED_SEQ_SHAPE).astype(np.float32)
        labels = (np.arange(20) % 5).astype(np.int64)
        seq_raw, label_raw = npy_bytes(seq), npy_bytes(labels)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "seq" / Path(rel).parent).mkdir(parents=True)
            (root / "labels" / Path(rel).parent).mkdir(parents=True)
            (root / "seq" / rel).write_bytes(seq_raw)
            (root / "labels" / rel).write_bytes(label_raw)
            rows = [
                {"role": "train", "kind": "sequence", "relative_path": rel,
                 "sha256": hashlib.sha256(seq_raw).hexdigest(), "size": len(seq_raw)},
                {"role": "train", "kind": "label", "relative_path": rel,
                 "sha256": hashlib.sha256(label_raw).hexdigest(), "size": len(label_raw)},
            ]
            manifest = json.dumps(rows).encode()
            with mock.patch.object(qa, "build_allowlist", return_value={"train": [rel], "val": []}):
                result = qa.audit_train_only(split_bytes=split, private_manifest_bytes=manifest,
                                             data_root=root,
                                             expected_split_sha256=hashlib.sha256(split).hexdigest())
            self.assertEqual(result["roles_read"], ["train"])
            self.assertFalse(result["validation_arrays_read"])
            self.assertFalse(result["locked_test_paths_constructed"])
            self.assertEqual(result["training_epochs"], 20)
            self.assertEqual(result["class_counts"], {str(k): 4 for k in range(5)})

    def test_changed_train_cache_is_rejected(self):
        rel = "ISRUC-group1-1/ISRUC-group1-1-0.npy"
        split = b"sealed synthetic fixture"
        seq = np.zeros(qa.EXPECTED_SEQ_SHAPE, dtype=np.float32)
        labels = np.zeros(qa.EXPECTED_LABEL_SHAPE, dtype=np.int64)
        seq_raw, label_raw = npy_bytes(seq), npy_bytes(labels)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "seq" / Path(rel).parent).mkdir(parents=True)
            (root / "labels" / Path(rel).parent).mkdir(parents=True)
            (root / "seq" / rel).write_bytes(seq_raw + b"x")
            (root / "labels" / rel).write_bytes(label_raw)
            rows = [
                {"role": "train", "kind": "sequence", "relative_path": rel,
                 "sha256": hashlib.sha256(seq_raw).hexdigest(), "size": len(seq_raw)},
                {"role": "train", "kind": "label", "relative_path": rel,
                 "sha256": hashlib.sha256(label_raw).hexdigest(), "size": len(label_raw)},
            ]
            with mock.patch.object(qa, "build_allowlist", return_value={"train": [rel], "val": []}):
                with self.assertRaisesRegex(qa.S2DISRUCError, "checksum changed"):
                    qa.audit_train_only(split_bytes=split, private_manifest_bytes=json.dumps(rows).encode(),
                                        data_root=root,
                                        expected_split_sha256=hashlib.sha256(split).hexdigest())


if __name__ == "__main__":
    unittest.main()
