"""Regression tests for A2-S6A reporting correction and interaction-diagnostic generalization."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / "acmmm/paper_a"
RECEIPTS = PAPER / "receipts"


def _read(name: str) -> dict:
    return json.loads((RECEIPTS / name).read_text(encoding="utf-8"))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestA2S6A(unittest.TestCase):
    def test_erratum_math_and_historical_preservation(self) -> None:
        er = _read("A2S6A_ERRATUM_AUDIT_RECEIPT.json")
        ma = _read("A2S6A_MATH_VERIFICATION_RECEIPT.json")
        self.assertEqual(er["status"], "A2S6A_ERRATUM_AUDITED")
        self.assertTrue(er["all_checks_passed"])
        self.assertTrue(all(v["matches_pin"] for v in er["historical_artifacts"].values()))
        self.assertGreaterEqual(len(er["incorrect_sign_prose_occurrences"]), 4)
        self.assertFalse(er["numerical_results_changed"])
        self.assertEqual(ma["status"], "A2S6A_MATH_VERIFIED")
        self.assertTrue(ma["all_checks_passed"])
        self.assertEqual(ma["checks_passed"], ma["checks_total"])
        # Corrected sign convention must be stated and historical hashes unchanged.
        self.assertIn("U < 0", (PAPER / "A2S6A_A2S5_REPORTING_ERRATUM.md").read_text(encoding="utf-8"))
        self.assertEqual(_sha(PAPER / "A2S5_FROZEN_EXPERIMENT_CONFIG.json"),
                         "ffaccd57571fcbf1419626ffb23b5d685ba96da9c12d9d6f9c6177beba654100")
        self.assertEqual(_sha(PAPER / "A2S5_SCIENTIFIC_REPORT.md"),
                         "f95fbcb9f52b164876b03c100f6c990495aa2ce92c037b9f7522ad3d760f60d5")
        self.assertEqual(_sha(RECEIPTS / "A2S5_EXPERIMENT_RESULTS_RECEIPT.json"),
                         "0ff4cd267931e1b585bea47c4130f674d89c3b8893e8965ea32bed31bd7d383c")

    def test_frozen_recovery_and_parity(self) -> None:
        r = _read("A2S6A_RECOVERY_RECEIPT.json")
        self.assertEqual(r["status"], "A2S6A_FROZEN_RECOVERY_VERIFIED")
        self.assertTrue(r["all_checks_passed"])
        self.assertEqual(r["cells"], 8)
        self.assertEqual(r["folds_recovered"], 40)
        g = r["global_max_abs_diffs"]
        self.assertLessEqual(g["eta_A"], 5e-5)
        self.assertLessEqual(g["eta_B"], 5e-5)
        self.assertLessEqual(g["noint_B"], 5e-5)
        self.assertLessEqual(max(g["group_loss_A"], g["group_loss_B"], g["group_loss_noint_B"]), 2e-5)
        self.assertLessEqual(max(g["metric_A"], g["metric_B"], g["metric_noint_B"]), 1e-7)
        self.assertLessEqual(r["max_abs_training_feature_mean_across_all_centers"], 1e-10)
        self.assertEqual(len(r["per_cell"]), 8)
        for cell in r["per_cell"]:
            self.assertEqual(cell["folds"], 5)
            self.assertEqual(len(cell["selected_lambdas_A"]), 5)
            self.assertEqual(len(cell["selected_lambdas_B"]), 5)

    def test_diagnostic_results_structure_and_classification(self) -> None:
        r = _read("A2S6A_DIAGNOSTICS_RESULTS_RECEIPT.json")
        self.assertEqual(r["status"], "A2S6A_DIAGNOSTICS_COMPLETED")
        self.assertEqual(len(r["condition_model_metrics"]), 48)
        self.assertEqual(len(r["diagnostic_inference_rows"]), 64)
        self.assertEqual(len(r["pairwise_projection_disagreement"]), 24)
        self.assertEqual(len(r["cell_diagnostic_classification"]), 8)
        self.assertLessEqual(r["max_abs_D2_minus_D0_logit_across_all_folds"], 1e-8)
        for row in r["diagnostic_inference_rows"]:
            self.assertEqual(row["M"], 16)
            self.assertIn("ci95_adjusted", row)
            self.assertIn("ci95_unadjusted", row)
            if row["estimand"] == "U":
                self.assertIn("U>0 favors B", row["sign_interpretation"])
            if row["estimand"].startswith("L_"):
                self.assertEqual(row["practical_positive"], bool(row["mean"] >= 0.005))
                self.assertIn(row["decision"], {"SIMULTANEOUS_STATISTICAL_AND_PRACTICAL_SUPPORT",
                                                "SIMULTANEOUS_STATISTICAL_SUPPORT_ONLY_PRACTICAL_NOT_BOTH",
                                                "NOT_SUPPORTED_SIMULTANEOUS"})
        for row in r["pairwise_projection_disagreement"]:
            self.assertEqual(row["M"], 24)
            self.assertIn(row["decision"], {"PRACTICAL_DISAGREEMENT_FIRST_WORSE_HIGHER_NLL",
                                            "PRACTICAL_DISAGREEMENT_SECOND_WORSE_HIGHER_NLL", "INCONCLUSIVE"})
        self.assertEqual(r["across_dataset_classification_by_diagnostic"]["D2"],
                         r["across_dataset_classification_by_diagnostic"]["D0"])
        self.assertIn(r["across_dataset_classification_by_diagnostic"]["D1"],
                      {"SUPPORTED_IN_ALL_FOUR_DATASET_TASKS", "SUPPORTED_IN_MULTIPLE_DATASET_TASKS",
                       "SUPPORTED_IN_ONE_DATASET_TASK", "NOT_SUPPORTED"})
        self.assertIn(r["across_dataset_classification_by_diagnostic"]["D3"],
                      {"SUPPORTED_IN_ALL_FOUR_DATASET_TASKS", "SUPPORTED_IN_MULTIPLE_DATASET_TASKS",
                       "SUPPORTED_IN_ONE_DATASET_TASK", "NOT_SUPPORTED"})
        for row in r["cell_diagnostic_classification"]:
            self.assertIn(row["survival_classification"], {
                "SURVIVES_ALL_THREE_DISTINCT_DIAGNOSTICS",
                "SURVIVES_COEFFICIENT_DELETION_AND_OFFICIAL_EMAP_ONLY",
                "SURVIVES_OFFICIAL_EMAP_AND_JOINT_LS_ONLY",
                "SURVIVES_COEFFICIENT_DELETION_AND_JOINT_LS_ONLY",
                "SURVIVES_D0_ONLY", "SURVIVES_D1_ONLY", "SURVIVES_D3_ONLY",
                "NOT_SUPPORTED_BY_ANY_DISTINCT_DIAGNOSTIC"})

    def test_independent_verification_and_controls(self) -> None:
        iv = _read("A2S6A_INDEPENDENT_VERIFICATION_RECEIPT.json")
        self.assertEqual(iv["status"], "A2S6A_INDEPENDENT_VERIFICATION_VERIFIED")
        self.assertTrue(iv["all_checks_passed"])
        self.assertEqual(iv["independent_production_imports"], 0)
        self.assertEqual(iv["production_modules_at_exit"], [])
        self.assertEqual(iv["checks_passed"], iv["checks_total"])
        self.assertEqual(iv["replay_counts"]["cells"], 8)
        self.assertEqual(iv["replay_counts"]["condition_metric_rows"], 48)
        self.assertEqual(iv["replay_counts"]["diagnostic_inference_rows"], 64)
        self.assertEqual(iv["replay_counts"]["pairwise_projection_rows"], 24)
        self.assertTrue(all(r["all_success"] and r["max_abs_prob_diff"] <= 2e-4 for r in iv["representative_refits"]))
        self.assertTrue(all(c["detected"] for c in iv["fail_closed_checks"]))
        self.assertGreaterEqual(len(iv["fail_closed_checks"]), 3)
        controls = {c["check"]: c["passed"] for c in iv["controls_and_negative_controls"]}
        self.assertIn("control_positive_directional_disagreement", controls)
        self.assertIn("control_negative_directional_disagreement_rejected", controls)
        self.assertTrue(all(controls.values()))

    def test_public_safe_artifacts_and_historical_preservation(self) -> None:
        forbidden = (".npz", ".png", ".pth", "weights/torch/hub")
        paths = [PAPER / "A2S6A_FROZEN_ANALYSIS_CONFIG.json", PAPER / "A2S6A_A2S5_REPORTING_ERRATUM.md"] + sorted(RECEIPTS.glob("A2S6A_*.json"))
        report = PAPER / "A2S6A_SCIENTIFIC_REPORT.md"
        if report.is_file():
            paths.append(report)
        for p in paths:
            text = p.read_text(encoding="utf-8")
            for bad in forbidden:
                self.assertNotIn(bad, text, f"forbidden token {bad} in {p.name}")
        self.assertEqual(_sha(RECEIPTS / "A2S5_FINAL_VERIFICATION_RECEIPT.json"),
                         "545e03acb13bb4906989bb3a625d73fd2be91183a865618db5a192f79b65ede2")


if __name__ == "__main__":
    unittest.main()
