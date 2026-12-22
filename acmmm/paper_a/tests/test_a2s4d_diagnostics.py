"""Regression tests for A2-S4D retrospective interaction-utility diagnostics."""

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


class TestA2S4D(unittest.TestCase):
    def test_protocol_freeze_and_inputs(self) -> None:
        cfg = json.loads((PAPER / "A2S4D_DIAGNOSTIC_CONFIG.json").read_text(encoding="utf-8"))
        freeze = _read("A2S4D_PROTOCOL_FREEZE_RECEIPT.json")
        self.assertEqual(cfg["schema_version"], "paper_a_a2s4d_frozen_diagnostic_config_v1")
        self.assertTrue(cfg["retrospective_exploratory"])
        self.assertEqual(cfg["starting_head"], "3e3f9970fe017c6893fcb17b175f780e3b831994")
        self.assertEqual(freeze["status"], "A2S4D_PROTOCOL_FROZEN_BEFORE_DIAGNOSTIC_METRICS")
        self.assertTrue(freeze["all_checks_passed"])
        self.assertTrue(all(freeze["checks"].values()))
        self.assertEqual(freeze["diagnostic_config_sha256"], _sha(PAPER / "A2S4D_DIAGNOSTIC_CONFIG.json"))
        pins = cfg["input_pins"]
        self.assertEqual(pins["source_experiment_results_receipt_sha256"],
                         _sha(RECEIPTS / "A2S4_EXPERIMENT_RESULTS_RECEIPT.json"))
        self.assertEqual(pins["source_independent_replay_receipt_sha256"],
                         _sha(RECEIPTS / "A2S4_INDEPENDENT_REPLAY_RECEIPT.json"))

    def test_task1_recovery_and_public_safe_files(self) -> None:
        task1 = _read("A2S4D_TASK1_RECOVERY_RECEIPT.json")
        self.assertEqual(task1["status"], "A2S4D_TASK1_RECOVERY_PARITY_VERIFIED")
        self.assertTrue(task1["all_checks_passed"])
        self.assertEqual(task1["checks_passed"], task1["checks_total"])
        self.assertEqual(task1["recovered_model_rows"], 800)
        self.assertEqual(task1["recovered_unique_final_fits"], 497)
        self.assertEqual(task1["independent_production_imports"], 0)
        self.assertLessEqual(max(task1["max_abs_diff_per_seed_vs_original_results"].values()), 1e-9)
        self.assertLessEqual(task1["max_abs_diff_public_aggregate_vs_original_receipt"], 1e-9)
        forbidden = (".npz", ".png", ".pth", "weights/torch/hub")
        scan_paths = [PAPER / "A2S4D_DIAGNOSTIC_CONFIG.json"] + sorted(RECEIPTS.glob("A2S4D_*.json"))
        report = PAPER / "A2S4D_SCIENTIFIC_REPORT.md"
        if report.is_file():
            scan_paths.append(report)
        for p in scan_paths:
            text = p.read_text(encoding="utf-8")
            for bad in forbidden:
                self.assertNotIn(bad, text, f"forbidden private payload token {bad} in {p.name}")

    def test_task2_synergy_diagnostics_schema(self) -> None:
        t2 = _read("A2S4D_TASK2_SYNERGY_DIAGNOSTICS_RECEIPT.json")
        self.assertEqual(t2["status"], "A2S4D_TASK2_SYNERGY_DIAGNOSTICS_COMPUTED")
        self.assertEqual(len(t2["metrics_table"]), 40)
        self.assertTrue(all(r["calibration_converged_mean"] == 1.0 for r in t2["metrics_table"]))
        self.assertEqual(len(t2["secondary_contrasts_C_minus_comparator_unadjusted"]), 448)
        for row in t2["metrics_table"]:
            for key in ("positive_prevalence_mean", "training_positive_prevalence_baseline_mean",
                        "auroc_mean", "average_precision_mean", "ap_gain_over_prevalence_mean",
                        "positive_class_recall_mean", "specificity_mean", "precision_mean", "f1_mean",
                        "within_anchor_modality1_auroc_mean", "within_anchor_modality2_auroc_mean",
                        "calibration_slope_mean", "calibration_intercept_mean",
                        "nll_y1_contrib_mean", "nll_y0_contrib_mean",
                        "brier_y1_contrib_mean", "brier_y0_contrib_mean"):
                self.assertIn(key, row)
        self.assertTrue(len(t2["reliability_table_nonempty_bins"]) > 0)
        self.assertTrue(all(0.0 <= r["mean_pred_mean"] <= 1.0 and 0.0 <= r["observed_rate_mean"] <= 1.0
                            for r in t2["reliability_table_nonempty_bins"]))

    def test_task3_mechanism_and_reproduction(self) -> None:
        t3 = _read("A2S4D_TASK3_MECHANISM_RECEIPT.json")
        self.assertEqual(t3["status"], "A2S4D_TASK3_MECHANISM_COMPUTED")
        self.assertEqual(len(t3["mechanism_condition_model_table"]), 24)
        for row in t3["mechanism_condition_model_table"]:
            self.assertGreaterEqual(row["interaction_rms_mean"], 0.0)
            self.assertGreaterEqual(row["full_rms_mean"], 0.0)
            self.assertLessEqual(row["centered_row_sum_max_abs_mean"], 1e-10)
            if row["task"] == "share":
                self.assertIsNone(row["effective_df_mean"])
            else:
                self.assertIsNotNone(row["effective_df_mean"])
        cats = t3["reproduction_summary"]["categories_overall"]
        self.assertEqual(cats["exact_additive_A"], 24)
        self.assertEqual(cats["exact_shared_bilinear_B"], 18)
        self.assertEqual(cats["materially_distinct"], 38)
        self.assertEqual(sum(cats[k] for k in ("exact_additive_A", "exact_shared_bilinear_B",
                                              "exact_both_A_B", "near_not_exact", "materially_distinct",
                                              "other_distinct")), 80)
        self.assertEqual(sum(t3["reproduction_summary"]["C_selected_config_counts_overall"].values()), 80)
        sel = t3["selected_penalty_and_fallback_summary"]
        self.assertEqual(sel["C_config_counts"],
                         {"infinity_additive_fallback": 24, "equal_penalty_diagonal": 18,
                          "separate_finite_nondiagonal": 38})
        self.assertEqual(sel["F_selected_family_frequencies"], {"A": 45, "B": 35})

    def test_task4_primary_inference_and_equivalence(self) -> None:
        t4 = _read("A2S4D_TASK4_STATISTICAL_INTERPRETATION_RECEIPT.json")
        self.assertEqual(t4["status"], "A2S4D_TASK4_STATISTICAL_INTERPRETATION_COMPUTED")
        self.assertEqual(len(t4["primary_model_nll_contrasts"]), 56)
        self.assertEqual(len(t4["primary_mechanism_interaction_reliance"]), 24)
        self.assertEqual(len(t4["primary_synergy_discrimination_contrasts"]), 32)
        self.assertEqual(len(t4["equivalence_tost"]), 16)
        self.assertEqual(t4["primary_model_nll_contrast_counts"]["A"]["C_practical_advantage"], 1)
        self.assertEqual(t4["primary_model_nll_contrast_counts"]["B"]["C_practical_advantage"], 4)
        self.assertEqual(t4["primary_model_nll_contrast_counts"]["F"]["inconclusive"], 8)
        self.assertEqual(t4["primary_mechanism_reliance_counts"]["B"]["interaction_reliance_practical"], 5)
        self.assertEqual(t4["primary_mechanism_reliance_counts"]["C"]["interaction_reliance_practical"], 1)
        self.assertEqual(t4["primary_synergy_discrimination_counts"]["A"]["auroc"]["C_adjusted_advantage"], 3)
        self.assertEqual(t4["primary_synergy_discrimination_counts"]["A"]["average_precision"]["C_adjusted_advantage"], 3)
        self.assertEqual(t4["primary_synergy_discrimination_counts"]["B"]["auroc"]["inconclusive"], 4)
        self.assertEqual(t4["equivalence_summary"]["C_vs_F"]["equivalent_adjusted"], 7)
        self.assertEqual(t4["equivalence_summary"]["C_vs_D"]["equivalent_adjusted"], 8)
        self.assertEqual(t4["equivalence_summary"]["C_vs_F"]["inconclusive"], 1)

    def test_independent_verification_and_controls(self) -> None:
        iv = _read("A2S4D_INDEPENDENT_VERIFICATION_RECEIPT.json")
        self.assertEqual(iv["status"], "A2S4D_INDEPENDENT_VERIFICATION_VERIFIED")
        self.assertTrue(iv["all_checks_passed"])
        self.assertEqual(iv["independent_production_imports"], 0)
        self.assertEqual(iv["production_modules_loaded_at_exit"], [])
        self.assertEqual(iv["checks_passed"], iv["checks_total"])
        self.assertLessEqual(iv["representative_refit_parity"]["max_abs_probability_diff"], 1e-4)
        self.assertLessEqual(iv["representative_refit_parity"]["max_abs_metric_diff"], 1e-4)
        self.assertTrue(iv["representative_refit_parity"]["pca_hash_matches"])
        self.assertTrue(len(iv["fail_closed_checks"]) >= 2)
        self.assertTrue(all(c["detected"] for c in iv["fail_closed_checks"]))
        controls = {c["check"]: c["passed"] for c in iv["controls_and_negative_controls"]}
        self.assertIn("control_auroc_ap_known_values", controls)
        self.assertIn("control_equivalence_degenerate_and_outside", controls)
        self.assertIn("negative_control_random_scores_near_chance", controls)
        self.assertTrue(all(controls.values()))

    def test_historical_receipts_preserved(self) -> None:
        final = _read("A2S4_FINAL_VERIFICATION_RECEIPT.json")
        self.assertEqual(final["status"], "A2_S4_COMPLETE_VERIFIED_WITH_DISCLOSED_CPU_ESTIMATE_OVERRUN_STOP_AFTER_A2S4")
        self.assertTrue(final["all_checks_passed"])
        self.assertEqual(_sha(RECEIPTS / "A2S4_FINAL_VERIFICATION_RECEIPT.json"),
                         "e9660da355b03eeec31e2072b4c7661a953b834fa855b4b326ad145d9ca2e995")
        self.assertEqual(_sha(RECEIPTS / "A2S4_EXPERIMENT_RESULTS_RECEIPT.json"),
                         "c173ea2b98becea96c187a7e0df4cea6d987aca4fccc145bc315a0862d29e768")


if __name__ == "__main__":
    unittest.main()
