import tempfile
import unittest
from pathlib import Path

from pilot.icml_privileged.s2.s2d_run_isruc_fit import (
    PreflightError, _manifest_paths, require_classical_config_binding,
    require_forward_parity,
)
from pilot.icml_privileged.s2.verify_cbramod import EXPECTED_CHECKPOINT_SHA256, EXPECTED_REVISION


class ISRUCFitGateTests(unittest.TestCase):
    def test_locked_test_role_fails_before_feature_file_access(self):
        manifest = {"role_outputs": {"train": {}, "val": {}, "test": {}}}
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(PreflightError, "unexpected data role"):
                _manifest_paths(manifest, {"train", "val"},
                                {"train": set(), "val": set()}, Path(tmp))

    def test_unexpected_feature_family_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "train.npy").write_bytes(b"abc")
            manifest = {"role_outputs": {"train": {"pretrained": {
                "path": str(root / "train.npy"), "bytes": 3,
                "sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}},
                "val": {}}}
            with self.assertRaisesRegex(PreflightError, "unexpected feature families"):
                _manifest_paths(manifest, {"train", "val"},
                                {"train": {"random"}, "val": set()}, root / "worktree")

    def test_missing_or_changed_forward_parity_fails_closed(self):
        receipt = {
            "status": "EXECUTION_COMPLETE", "execution_result_status": "FEATURES_COMPLETE",
            "execution_output_sha256": "manifest-sha", "source_revision": EXPECTED_REVISION,
            "source_checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
            "locked_test_files_opened": False, "locked_test_paths_constructed": False,
            "roles_to_read": ["train", "val"],
        }
        model = {"actual_input_forward_parity": {
            "max_abs_difference": 0.0, "atol": 1e-6, "rtol": 1e-5,
        }}
        require_forward_parity(model, receipt, "manifest-sha")
        with self.assertRaisesRegex(PreflightError, "forward parity"):
            require_forward_parity({}, receipt, "manifest-sha")
        with self.assertRaisesRegex(PreflightError, "forward parity"):
            require_forward_parity(model, receipt, "different-manifest-sha")

    def test_fit_launcher_references_audited_v2_model_and_classical_manifests(self):
        launcher = Path(__file__).with_name("s2d_isruc_fit.sbatch").read_text()
        self.assertIn("corrected-v3.result.private.json", launcher)
        self.assertIn("isruc-feature-extraction-corrected-v3.private.json", launcher)
        self.assertIn("conventional-audited-v2/conventional-features.private.json", launcher)
        self.assertIn("results-audited-v5", launcher)
        self.assertIn("isruc-fit-audited-v5.private.json", launcher)

    def test_only_explicit_v2_classification_binding_is_accepted(self):
        require_classical_config_binding({
            "classification_config_version": "isruc-exploratory-v2",
            "classification_config_sha256": "v2-hash",
        }, "v2-hash")
        with self.assertRaisesRegex(PreflightError, "sealed V2"):
            require_classical_config_binding({"config_sha256": "v2-hash"}, "v2-hash")
        with self.assertRaisesRegex(PreflightError, "sealed V2"):
            require_classical_config_binding({"config_sha256": "v1-hash"}, "v2-hash")


if __name__ == "__main__":
    unittest.main()
