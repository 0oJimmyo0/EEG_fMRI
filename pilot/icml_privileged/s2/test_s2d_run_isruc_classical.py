import unittest
import tempfile
from pathlib import Path

from pilot.icml_privileged.s2.s2d_run_isruc_classical import (
    PreflightError, ensure_output_namespace_new, validate_classification_contract,
    validate_manifest_scope,
)


class ISRUCConventionalLaunchGateTests(unittest.TestCase):
    def test_fresh_receipt_does_not_make_absent_output_look_existing(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "new-output"
            ensure_output_namespace_new(output)
            output.mkdir()
            with self.assertRaisesRegex(PreflightError, "overwrite"):
                ensure_output_namespace_new(output)

    def test_locked_test_role_is_rejected_before_data_access(self):
        rows = [
            {"role": "train", "kind": "sequence", "relative_path": "train/a.npy"},
            {"role": "test", "kind": "sequence", "relative_path": "locked/b.npy"},
        ]
        expected = {("train", "sequence", "train/a.npy")}
        with self.assertRaisesRegex(PreflightError, "train/validation allowlist"):
            validate_manifest_scope(rows, expected)

    def test_exact_train_validation_manifest_is_accepted(self):
        rows = [
            {"role": "train", "kind": "sequence", "relative_path": "train/a.npy"},
            {"role": "val", "kind": "label", "relative_path": "val/b.npy"},
        ]
        validate_manifest_scope(rows, {("train", "sequence", "train/a.npy"),
                                       ("val", "label", "val/b.npy")})

    def test_v1_linear_power_contract_is_rejected(self):
        import json
        from pathlib import Path
        root = Path(__file__).parent
        v1 = json.loads((root / "S2D_ISRUC_CLASSIFICATION_CONFIG_V1.json").read_text())
        with self.assertRaisesRegex(PreflightError, "not sealed"):
            validate_classification_contract(v1)

    def test_v2_log_power_contract_is_accepted(self):
        import json
        from pathlib import Path
        root = Path(__file__).parent
        v2 = json.loads((root / "S2D_ISRUC_CLASSIFICATION_CONFIG_V2.json").read_text())
        validate_classification_contract(v2)


if __name__ == "__main__":
    unittest.main()
