"""Regression tests for A2-S7B controlled mechanism validation."""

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


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class TestA2S7B(unittest.TestCase):
    def test_preflight_math_protocol_pilot_and_repetition_freeze(self) -> None:
        cfg = json.loads((PAPER / "A2S7B_FROZEN_EXPERIMENT_CONFIG.json").read_text())
        pre = _read("A2S7B_PREFLIGHT_RECEIPT.json")
        mathr = _read("A2S7B_MATH_VERIFICATION_RECEIPT.json")
        pfreeze = _read("A2S7B_PROTOCOL_FREEZE_RECEIPT.json")
        pilot = _read("A2S7B_BLIND_PILOT_RECEIPT.json")
        rfreeze = _read("A2S7B_REPETITION_FREEZE_RECEIPT.json")
        self.assertEqual(cfg["schema_version"], "paper_a_a2s7b_frozen_experiment_config_v1")
        self.assertEqual(pre["status"], "A2S7B_PREFLIGHT_VERIFIED")
        self.assertTrue(pre["all_checks_passed"])
        self.assertEqual(mathr["status"], "A2S7B_MATH_VERIFIED")
        self.assertEqual(mathr["checks_passed"], mathr["checks_total"])
        self.assertTrue(mathr["all_checks_passed"])
        self.assertEqual(pfreeze["status"], "A2S7B_PROTOCOL_FROZEN_BEFORE_OUTCOME_ANALYSIS")
        self.assertEqual(pfreeze["frozen_config_sha256"], _sha(PAPER / "A2S7B_FROZEN_EXPERIMENT_CONFIG.json"))
        self.assertFalse(pfreeze["new_population_or_finite_sample_outcomes_computed_before_freeze"])
        self.assertEqual(pilot["status"], "A2S7B_BLIND_PILOT_COMPLETED")
        self.assertTrue(pilot["timing_only"])
        self.assertFalse(pilot["outcome_metrics_computed_or_written"])
        self.assertEqual(rfreeze["status"], "A2S7B_REPETITIONS_FROZEN_BEFORE_SCORING")
        self.assertEqual(rfreeze["repetitions_per_condition_n"], 500)
        self.assertFalse(rfreeze["scoring_outcomes_computed_before_freeze"])
        self.assertEqual(len(cfg["distribution_family"]["grid"]), 16)
        self.assertEqual(len(cfg["population_experiments"]["fixed_teacher_grid"]), 15)
        self.assertEqual(len(cfg["finite_sample_design"]["conditions"]), 12)

    def test_math_proposed_values_and_failed_conjectures(self) -> None:
        mathr = _read("A2S7B_MATH_VERIFICATION_RECEIPT.json")
        pp = mathr["proposed_check"]
        self.assertAlmostEqual(pp["NLL_f"], 0.677951175674, places=9)
        self.assertAlmostEqual(pp["L_D2"], 0.015196004886, places=9)
        self.assertAlmostEqual(pp["L_D3"], -0.063341827681, places=9)
        self.assertAlmostEqual(pp["U"], -0.130201073026, places=9)
        self.assertAlmostEqual(pp["D3_slope_X"], 0.45, places=12)
        self.assertEqual(pp["E_XZ"], 0.0)
        self.assertAlmostEqual(pp["E_X2Z"], 0.3, places=12)
        self.assertGreaterEqual(len(mathr["failed_conjectures"]), 4)
        rc = mathr["parameter_region_summary"]["region_counts"]
        self.assertGreater(rc["strict_D2_pos_D3_neg"], 0)
        self.assertEqual(rc["strict_D2_neg_D3_pos"], 0)

    def test_population_grid_receipt(self) -> None:
        pop = _read("A2S7B_POPULATION_RESULTS_RECEIPT.json")
        self.assertEqual(pop["status"], "A2S7B_POPULATION_RESULTS_COMPUTED")
        self.assertTrue(pop["all_checks_passed"])
        self.assertEqual(pop["checks_passed"], pop["checks_total"])
        self.assertEqual(pop["design_counts"]["fixed_rows"], 1440)
        self.assertEqual(pop["design_counts"]["population_optimal_rows"], 96)
        self.assertEqual(pop["proposed_configuration"]["teacher_id"], "alpha0_beta1")
        self.assertTrue(pop["proposed_configuration"]["strict_reversal_D2_to_D3"])
        self.assertTrue(pop["proposed_configuration"]["practical_reversal_D2_to_D3"])
        self.assertEqual(pop["proposed_configuration"]["utility_sign"], "negative")
        self.assertEqual(pop["summary"]["fixed_by_category"]["independent"]["strict_reversals"], 0)
        self.assertEqual(pop["summary"]["fixed_by_category"]["intercept_only_covariance"]["strict_reversals"], 0)
        self.assertEqual(pop["summary"]["fixed_by_gt_type"]["interaction"]["strict_reversals"], 0)
        self.assertEqual(pop["summary"]["fixed_by_gt_type"]["mixed"]["strict_reversals"], 0)
        self.assertEqual(pop["summary"]["fixed_by_gt_type"]["additive"]["strict_reversals"], 68)
        self.assertEqual(pop["summary"]["fixed_by_utility_sign"]["positive"]["strict_reversals"], 0)
        self.assertEqual(pop["summary"]["fixed_by_utility_sign"]["neutral"]["strict_reversals"], 0)
        self.assertEqual(pop["summary"]["fixed_by_teacher_correctness"]["True"]["strict_reversals"], 0)
        for v in pop["summary"]["population_optimal_by_gt_id"].values():
            self.assertEqual(v["strict_reversals"], 0)
            self.assertEqual(v["practical_reversals"], 0)
        self.assertEqual(len(pop["targeted_distribution_grid_teacher_alpha0_beta1_additive_truth"]), 16)

    def test_finite_sample_receipt(self) -> None:
        fs = _read("A2S7B_FINITE_SAMPLE_RESULTS_RECEIPT.json")
        self.assertEqual(fs["status"], "A2S7B_FINITE_SAMPLE_RESULTS_COMPUTED")
        self.assertTrue(fs["all_checks_passed"])
        self.assertEqual(fs["checks_passed"], fs["checks_total"])
        self.assertEqual(fs["repetitions_per_condition_n"], 500)
        self.assertEqual(len(fs["primary_mean_rows"]), 288)
        self.assertEqual(len(fs["strict_reversal_frequency_rows"]), 48)
        self.assertEqual(len(fs["practical_reversal_frequency_rows"]), 48)
        self.assertEqual(len(fs["fixed_teacher_primary_rows"]), 40)
        self.assertEqual(len(fs["moment_predictor_rows"]), 48)
        self.assertLessEqual(fs["max_solver_grad_inf"], 1e-8)
        self.assertEqual(fs["fallback_counts"], {"additive": 0, "bilinear": 0})
        st = {(r["condition_id"], r["n"]): r["proportion"] for r in fs["strict_reversal_frequency_rows"]}
        pr = {(r["condition_id"], r["n"]): r["proportion"] for r in fs["practical_reversal_frequency_rows"]}
        cid = "mixed_a0_b1.35__add_g1.5"
        self.assertGreater(st[(cid, 2048)], 0.2)
        self.assertEqual(pr[(cid, 512)], 0.0)
        self.assertEqual(pr[(cid, 2048)], 0.0)
        fixed = {(r["fixed_condition_id"], r["n"]): r for r in fs["fixed_teacher_summary_rows"]}
        self.assertGreater(fixed[("proposed_mixed_additive", 2048)]["practical_reversal_frequency"], 0.9)
        self.assertLess(fixed[("independent_additive_control", 2048)]["strict_reversal_frequency"], 0.01)
        # Logit vs risk out-of-sample contrast
        logit_r2 = [r["logit_discrepancy_oos"]["holdout_r2"] for r in fs["moment_predictor_rows"]]
        risk_r2 = [r["risk_discrepancy_oos"]["holdout_r2"] for r in fs["moment_predictor_rows"]]
        self.assertGreater(min(logit_r2), 0.9)
        self.assertLess(sum(risk_r2) / len(risk_r2), 0.2)

    def test_independent_verification_and_controls(self) -> None:
        iv = _read("A2S7B_INDEPENDENT_VERIFICATION_RECEIPT.json")
        self.assertEqual(iv["status"], "A2S7B_INDEPENDENT_VERIFICATION_VERIFIED")
        self.assertTrue(iv["all_checks_passed"])
        self.assertEqual(iv["checks_passed"], iv["checks_total"])
        checks = {c["check"]: c for c in iv["checks"]}
        self.assertTrue(checks["zero_production_imports"]["passed"])
        self.assertEqual(checks["zero_production_imports"]["detail"]["production_modules_imported"], [])
        self.assertTrue(checks["independent_representative_refits_all_conditions_n"]["passed"])
        self.assertLessEqual(checks["independent_representative_refits_all_conditions_n"]["detail"]["max_metric_abs_diff"], 2e-5)
        for name in ("fail_closed_coefficient_tamper", "fail_closed_aggregate_tamper",
                     "fail_closed_reversal_tamper", "evaluation_ground_truth_leakage_control",
                     "centering_and_training_EMAP_OLS_controls", "negative_controls_theta_sign_and_independence"):
            self.assertTrue(checks[name]["passed"], name)

    def test_public_safe_artifacts_and_historical_preservation(self) -> None:
        forbidden = (".npz", ".png", ".pth", "weights/torch/hub", "/panfs", "acmmm-data")
        paths = [PAPER / "A2S7B_FROZEN_EXPERIMENT_CONFIG.json",
                 PAPER / "A2S7B_MATHEMATICAL_APPENDIX.md",
                 PAPER / "A2S7B_SCIENTIFIC_REPORT.md",
                 PAPER / "A2S7B_AGGREGATE_TABLES.md"]
        paths += sorted(RECEIPTS.glob("A2S7B_*.json"))
        for p in paths:
            if not p.is_file():
                continue
            text = p.read_text(encoding="utf-8")
            for bad in forbidden:
                self.assertNotIn(bad, text, f"forbidden token {bad} in {p.name}")
        self.assertEqual(_sha(PAPER / "A2S7A_FROZEN_ANALYSIS_CONFIG.json"),
                         "01be9d6ecaecdd0e112808da070ac81b58bb369f3c8827b030a09b55c58715ba")
        self.assertEqual(_sha(PAPER / "A2S7A_SCIENTIFIC_REPORT.md"),
                         "f1a4d36522bbc3046414dcfcfc258c53f3a745ec54086294616a6ffbee2bec1b")
        self.assertEqual(_sha(PAPER / "A2S6B_FROZEN_EXPERIMENT_CONFIG.json"),
                         "697b5e2711a6f78ae6d88c4e4e330bc7e11174ab3d9e78fed2381130b84eb9cb")
        self.assertEqual(_sha(RECEIPTS / "A2S7A_FINAL_VERIFICATION_RECEIPT.json"),
                         "bee4e69eeb72540646a757c133b80cb1218b5852d6569942a8bf9cfe7450fabb")


if __name__ == "__main__":
    unittest.main()
