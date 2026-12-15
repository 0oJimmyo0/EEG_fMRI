import unittest

from pilot.icml_privileged.s2.s2d_reconcile_isruc_features import (
    EXECUTED_EXTRACTOR_SHA256, validate_execution_record,
)
from pilot.icml_privileged.s2.verify_cbramod import (
    EXPECTED_CHECKPOINT_BYTES, EXPECTED_CHECKPOINT_SHA256, EXPECTED_REVISION,
)


def valid_execution_record():
    pretrained = "a" * 64
    random = "b" * 64
    snapshot = {"README.md": "c" * 64}
    return {
        "status": "PROFILE_ONLY", "scope": "train-validation", "windows": 75100,
        "batches": 4695, "feature_script_sha256": EXECUTED_EXTRACTOR_SHA256,
        "locked_test_files_opened": False, "locked_test_paths_constructed": False,
        "model": {
            "revision": EXPECTED_REVISION, "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
            "checkpoint_bytes": EXPECTED_CHECKPOINT_BYTES, "strict_load": True,
            "all_pretrained_values_equal_checkpoint": True,
            "pretrained_encoder_fingerprint": pretrained, "random_encoder_fingerprint": random,
            "source_snapshot_before": snapshot, "source_snapshot_after": snapshot,
            "checkpoint_sha256_after": EXPECTED_CHECKPOINT_SHA256,
            "model_state_fingerprints_after": [pretrained, random],
        },
    }


class ReconcileISRUCExtractionTests(unittest.TestCase):
    def test_complete_job_receipt_with_only_status_bug_is_reconcilable(self):
        validate_execution_record(valid_execution_record())

    def test_wrong_extractor_hash_is_rejected(self):
        record = valid_execution_record()
        record["feature_script_sha256"] = "0" * 64
        with self.assertRaisesRegex(RuntimeError, "source hash"):
            validate_execution_record(record)

    def test_missing_checkpoint_load_evidence_is_rejected(self):
        record = valid_execution_record()
        record["model"]["strict_load"] = False
        with self.assertRaisesRegex(RuntimeError, "model/checkpoint/source"):
            validate_execution_record(record)

    def test_locked_test_access_is_rejected(self):
        record = valid_execution_record()
        record["locked_test_paths_constructed"] = True
        with self.assertRaisesRegex(RuntimeError, "locked-test"):
            validate_execution_record(record)

    def test_omitted_locked_test_flags_are_reconciled_from_exact_train_val_scope(self):
        record = valid_execution_record()
        del record["locked_test_files_opened"]
        del record["locked_test_paths_constructed"]
        validate_execution_record(record)


if __name__ == "__main__":
    unittest.main()
