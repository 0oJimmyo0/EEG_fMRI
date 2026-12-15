"""Cross-check public S2D-FIT artifacts without opening private arrays."""
import hashlib
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent


class S2DFitPublicArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.aggregate_path = ROOT / "S2D_FIT_AGGREGATE_RESULTS.json"
        cls.aggregate = json.loads(cls.aggregate_path.read_text())
        cls.summary = json.loads((ROOT / "S2D_FIT_RESULTS_SUMMARY.json").read_text())
        cls.receipt = json.loads((ROOT / "S2D_FIT_AUDIT_RECEIPT.json").read_text())

    def test_receipt_binds_exact_public_aggregate(self):
        actual = hashlib.sha256(self.aggregate_path.read_bytes()).hexdigest()
        self.assertEqual(self.receipt["public_aggregate_results_sha256"], actual)

    def test_all_twenty_candidates_match_detailed_summary(self):
        rows = {(row["arm"], str(row["C"])): row for row in self.aggregate["candidate_results"]}
        detail = self.summary["results"]
        self.assertEqual(len(rows), 20)
        self.assertEqual(detail["candidate_count"], 20)
        fields = {
            "participant_macro_balanced_accuracy": "participant_macro_balanced_accuracy",
            "participant_macro_macro_f1": "participant_macro_macro_f1",
            "participant_macro_cohen_kappa": "participant_macro_cohen_kappa",
            "convergence_warning": "convergence_warning",
            "n_iter_per_class": "n_iter_per_class",
            "confusion_matrix_5x5_rows_true_cols_pred": "aggregate_confusion_matrix_rows_true_cols_pred",
        }
        for arm, model in detail["models"].items():
            for c, candidate in model["candidates"].items():
                row = rows[(arm, c)]
                for detail_key, aggregate_key in fields.items():
                    self.assertEqual(candidate[detail_key], row[aggregate_key], (arm, c, detail_key))
        self.assertEqual(detail["selected_C_by_arm"], self.aggregate["selected_C"])

    def test_public_artifacts_deny_locked_test_and_contain_no_local_paths(self):
        self.assertIs(self.aggregate["locked_test_opened"], False)
        self.assertIs(self.aggregate["s3_executed"], False)
        self.assertIs(self.receipt["scope"]["locked_test_opened"], False)
        receipt_text = (ROOT / "S2D_FIT_AUDIT_RECEIPT.json").read_text()
        self.assertNotRegex(receipt_text, r"/(?:panfs|home|data|tmp)/")


if __name__ == "__main__":
    unittest.main()
