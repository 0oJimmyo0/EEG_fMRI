"""Regression tests for stale, missing, and unauthorized S1 audit evidence."""

import json
from pathlib import Path
import tempfile
import unittest

from s1_data import (
    S1_CODE_INPUTS,
    require_s1_receipt,
    s1_code_hashes,
    sha256_file,
    validate_s1_config,
)


class S1ReceiptTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        base = Path(self.temp.name)
        self.root = base / "project"
        self.worktree = self.root / ".work/icml-s0r"
        self.worktree.mkdir(parents=True)
        for relative in S1_CODE_INPUTS:
            target = self.worktree / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(f"fixture:{relative}\n")
        self.config = {
            "dataset": {"role": "train_only", "participants": 12, "scans": 15,
                        "aligned_windows": 8505, "roi_count": 64,
                        "development_access": False, "locked_test_access": False},
            "resources": {"cpu_only": True, "gpu_hours": 0, "maximum_cpu_cores": 8,
                           "maximum_wall_clock_hours": 4, "maximum_additional_outputs_gib": 2,
                           "development_or_test_access": False, "model_checkpoint_loading": False,
                           "dataset_downloads": 0},
        }
        config_path = self.worktree / "pilot/icml_privileged/S1_CONFIG_V1.json"
        config_path.write_text(json.dumps(self.config, sort_keys=True))
        self.test_log = self.root / ".work/audit/s1-rq1-v1-tests.log"
        self.test_log.parent.mkdir(parents=True, exist_ok=True)
        self.test_log.write_text("Ran 12 tests in 0.1s\n\nOK\n")
        self.input = self.root / ".work/data/neurobolt-release.json"
        self.input.parent.mkdir(parents=True, exist_ok=True)
        self.input.write_text("synthetic manifest\n")
        self.receipt_path = self.root / ".work/audit/s1-rq1-v1-audit-receipt.json"
        self.write_receipt()

    def tearDown(self):
        self.temp.cleanup()

    def write_receipt(self):
        self.receipt_path.write_text(json.dumps({
            "status": "passed",
            "s1_code_sha256": s1_code_hashes(self.worktree),
            "configuration_sha256": sha256_file(
                self.worktree / "pilot/icml_privileged/S1_CONFIG_V1.json"),
            "input_sha256": {".work/data/neurobolt-release.json": sha256_file(self.input)},
            "test_log_sha256": sha256_file(self.test_log),
        }))

    def test_current_receipt_is_accepted(self):
        receipt = require_s1_receipt(self.worktree, self.root)
        self.assertEqual(receipt["status"], "passed")

    def test_code_or_configuration_change_stales_receipt(self):
        target = self.worktree / "pilot/icml_privileged/covariance.py"
        target.write_text("changed implementation\n")
        with self.assertRaisesRegex(RuntimeError, "stale"):
            require_s1_receipt(self.worktree, self.root)

    def test_changed_dependency_or_manifest_stales_receipt(self):
        self.input.write_text("changed manifest\n")
        with self.assertRaisesRegex(RuntimeError, "changed"):
            require_s1_receipt(self.worktree, self.root)

    def test_missing_evidence_log_is_rejected(self):
        self.test_log.unlink()
        with self.assertRaisesRegex(RuntimeError, "missing or changed"):
            require_s1_receipt(self.worktree, self.root)

    def test_missing_receipt_is_rejected(self):
        self.receipt_path.unlink()
        with self.assertRaisesRegex(RuntimeError, "required"):
            require_s1_receipt(self.worktree, self.root)

    def test_unauthorized_config_is_rejected(self):
        bad = json.loads(json.dumps(self.config))
        bad["resources"]["gpu_hours"] = 1
        with self.assertRaisesRegex(ValueError, "unauthorized"):
            validate_s1_config(bad)
        bad = json.loads(json.dumps(self.config))
        bad["dataset"]["locked_test_access"] = True
        with self.assertRaisesRegex(ValueError, "training-only"):
            validate_s1_config(bad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
