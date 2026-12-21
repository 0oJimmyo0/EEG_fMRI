"""A2-S2 public-safe screening experiment, verification and resource tests."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import unittest
from pathlib import Path

RECEIPTS = Path(__file__).resolve().parents[1] / "receipts"
PAPER_A = Path(__file__).resolve().parents[1]
WORKTREE = Path(__file__).resolve().parents[3]
SELECTORS = [
    "always_additive", "always_interaction", "random_50_50", "agreement_threshold_0.65",
    "classical_efficient_score_alpha_0.05", "aic", "bic", "five_fold_stratified_cv",
    "proposed_one_step_complexity_adjusted",
]


def _load(name: str) -> dict:
    return json.loads((RECEIPTS / name).read_text(encoding="utf-8"))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canon(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class TestA2S2Qualification(unittest.TestCase):
    def test_freeze_config_task1_methods_and_historical_preservation(self) -> None:
        r = _load("A2S2_PROTOCOL_FREEZE_RECEIPT.json")
        self.assertEqual(r["status"], "A2S2_TASK2_PROTOCOL_FROZEN_BEFORE_PROSPECTIVE_SCORING")
        self.assertTrue(r["all_validation_checks_passed"])
        self.assertTrue(all(r["validation_checks"].values()))
        self.assertTrue(r["frozen_before_any_task3_prospective_scoring"])
        self.assertEqual(r["starting_head"], "9d6c3e254d1071ff1d7c67625edb0b81c76560fc")
        cfg_path = PAPER_A / "A2S2_FROZEN_EXPERIMENT_CONFIG.json"
        self.assertEqual(_sha(cfg_path), r["public_config_sha256"])
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(_canon(cfg), r["config_canonical_sha256"])
        self.assertTrue(cfg["synthetic_only"])
        self.assertEqual(cfg["historical_status_preserved"]["gate_i"], "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET")
        self.assertFalse(cfg["historical_status_preserved"]["gate_d_scientifically_established"])
        self.assertEqual(cfg["historical_status_preserved"]["a2l_final_classification"], "NOT_QUALIFIED")
        self.assertEqual(cfg["historical_status_preserved"]["a2s1_status"], "A2_S1_COMPLETE_VERIFIED_STOP_AFTER_A2S1")
        t1 = cfg["task1_screening_methods"]
        self.assertEqual(t1["a2s1_preserved"]["primary_lambda"], 1.0)
        self.assertIn("z1=2*x1-1", t1["a2s1_preserved"]["centered_binary_coding"])
        self.assertIn("0.5 * g^T inv(H_eff) g", t1["proposed_one_step"]["predicted_improvement"])
        self.assertIn("strictly > 1.0", t1["proposed_one_step"]["complexity_adjusted_rule"])
        self.assertIn("p<0.05", t1["classical_efficient_score_test"]["score_statistic"])
        self.assertIn("fallback selects additive A", t1["classical_efficient_score_test"]["separation_singular_handling"])
        self.assertIn("2*NLL_train + 2*k_model", t1["aic_bic_explicit_likelihood_conventions"]["AIC"])
        self.assertIn("2*NLL_train + k_model*ln(n)", t1["aic_bic_explicit_likelihood_conventions"]["BIC"])
        self.assertEqual(t1["modality_agreement_heuristic"]["threshold"], 0.65)
        self.assertIn("X1_i==X2_i", t1["modality_agreement_heuristic"]["definition"])
        t2 = cfg["task2_experimental_design"]
        self.assertEqual(t2["n_sizes"], [32, 128, 512])
        self.assertEqual(t2["replicates_per_condition"], 500)
        self.assertEqual(t2["families"]["a2s1_matched"]["family_weight_total"], 0.5)
        self.assertEqual(t2["families"]["independent_generator"]["family_weight_total"], 0.5)
        self.assertIn("2026122100", t2["fresh_deterministic_seeds"]["draw_seed_formula"])
        self.assertEqual(cfg["task3_selectors"], SELECTORS)
        prog = cfg["progression_rules_fixed_before_outcomes"]
        self.assertIn("<=0.005", prog["2_excess_nll_vs_cv"])
        self.assertIn(">=2.0x", prog["3_speedup_vs_cv"])
        self.assertTrue(cfg["stop_boundary"].startswith("STOP after A2-S2"))
        self.assertEqual(_sha(RECEIPTS / "A2L_FINAL_VERIFICATION_RECEIPT.json"), "fbcffa5d9208a475df24245081e7df12668591575a5ff1f12eb8d9ab46b59677")
        self.assertEqual(_sha(RECEIPTS / "A2S1_FINAL_VERIFICATION_RECEIPT.json"), "3ae400c3ad525dbfeee71b828cf1d3b35adad8972ec5e77987550cc1ef9b7637")

    def test_task1_math_verification_gradients_schur_score_and_controls(self) -> None:
        r = _load("A2S2_MATH_VERIFICATION_RECEIPT.json")
        self.assertEqual(r["status"], "A2S2_TASK1_SCREENING_METHODS_VERIFIED")
        self.assertTrue(r["all_checks_passed"])
        self.assertTrue(all(r["checks"].values()))
        self.assertEqual(r["starting_head"], "9d6c3e254d1071ff1d7c67625edb0b81c76560fc")
        fd = r["finite_difference"]
        self.assertLessEqual(fd["gradient_max_abs_err"], 1e-5)
        self.assertLessEqual(fd["hessian_max_abs_err"], 1e-4)
        so = r["schur_one_step"]
        self.assertLessEqual(so["max_schur_relative_diff"], 1e-9)
        self.assertLessEqual(so["max_quadratic_relative_diff"], 1e-9)
        self.assertLessEqual(so["max_reparameterization_relative_diff"], 1e-9)
        self.assertLessEqual(so["max_objective_scaling_relative_diff"], 1e-9)
        self.assertLessEqual(so["max_additive_block_gradient"], 1e-7)
        self.assertGreater(so["min_heff"], 0.0)
        self.assertLess(so["max_HAA_condition_number"], 1e12)
        fp = r["fitter_parity"]
        self.assertLessEqual(fp["max_theta_diff_vs_a2s1_fit_draw"], 1e-8)
        self.assertLessEqual(fp["max_objective_diff_vs_a2s1_fit_draw"], 1e-10)
        self.assertLessEqual(fp["max_scipy_obj_diff"], 1e-9)
        self.assertLessEqual(fp["max_scipy_theta_diff"], 1e-5)
        up = r["unpenalized_score_parity"]
        self.assertLessEqual(up["max_theta_diff_vs_scipy"], 1e-5)
        self.assertLessEqual(up["max_score_stat_diff_vs_scipy"], 1e-5)
        sep = r["separation_fallback_cases"]
        self.assertFalse(sep["single_class"]["valid"])
        self.assertEqual(sep["single_class"]["fallback_reason"], "SINGLE_CLASS")
        self.assertFalse(sep["rank_deficient"]["valid"])
        self.assertEqual(sep["rank_deficient"]["fallback_reason"], "RANK_DEFICIENT_DESIGN")
        self.assertFalse(sep["complete_separation_x1"]["valid"])
        ctrls = r["score_test_controls"]
        self.assertGreaterEqual(ctrls["null_rho0_beta0_gamma0_n32"]["rejection_rate"], 0.015)
        self.assertLessEqual(ctrls["null_rho0_beta0_gamma0_n32"]["rejection_rate"], 0.10)
        self.assertGreaterEqual(ctrls["additive_rho0p5_beta1_gamma0_n32"]["rejection_rate"], 0.015)
        self.assertLessEqual(ctrls["additive_rho0p5_beta1_gamma0_n32"]["rejection_rate"], 0.10)
        self.assertGreater(ctrls["interaction_rho0p5_beta0_gamma2_n32"]["rejection_rate"], 0.5)
        self.assertTrue(r["predicted_vs_actual_improvement"]["actual_min"] >= -1e-10)

    def test_prospective_selection_results_diagnostics_progression_and_runtimes(self) -> None:
        r = _load("A2S2_PROSPECTIVE_SELECTION_RECEIPT.json")
        self.assertEqual(r["status"], "A2S2_PROSPECTIVE_SELECTION_COMPLETED_PENDING_INDEPENDENT_REPLAY")
        self.assertTrue(r["all_checks_passed"])
        self.assertTrue(all(r["checks"].values()))
        self.assertEqual(r["starting_head"], "9d6c3e254d1071ff1d7c67625edb0b81c76560fc")
        self.assertEqual(r["n_conditions"], 144)
        self.assertEqual(r["replicates"], 500)
        self.assertEqual(set(r["selector_metrics"]), set(SELECTORS))
        self.assertTrue(all(r["controls"].values()))
        self.assertTrue(r["controls"]["final_refit_matches_reference_within_1e-10"])
        # Aggregate comparison values.
        vals = {s: r["selector_metrics"][s]["aggregate"]["expected_selection_regret"]["mean"] for s in SELECTORS}
        self.assertAlmostEqual(vals["proposed_one_step_complexity_adjusted"], 0.0036403903045686475, places=12)
        self.assertAlmostEqual(vals["always_additive"], 0.061615173256675024, places=12)
        self.assertAlmostEqual(vals["always_interaction"], 0.0024722046062899137, places=12)
        self.assertAlmostEqual(vals["five_fold_stratified_cv"], 0.0035305209843706302, places=12)
        self.assertAlmostEqual(vals["aic"], 0.0035106797693160363, places=12)
        self.assertAlmostEqual(vals["bic"], 0.004893396914225696, places=12)
        self.assertAlmostEqual(vals["classical_efficient_score_alpha_0.05"], 0.004688800257474195, places=12)
        self.assertEqual(r["selector_metrics"]["always_additive"]["aggregate"]["selection_frequency_B"]["mean"], 0.0)
        self.assertAlmostEqual(r["selector_metrics"]["always_interaction"]["aggregate"]["selection_frequency_B"]["mean"], 1.0, places=12)
        # Progression substantive: criterion1 and 4 fail, criterion2 and 3 pass -> does not progress.
        ps = r["progression_substantive"]
        self.assertFalse(ps["criterion1_lower_aggregate_expected_regret_than_both_fixed"])
        self.assertTrue(ps["criterion2_excess_nll_vs_cv_ci_upper_le_0p005"])
        self.assertLessEqual(ps["criterion2_excess_nll_proposed_minus_cv"]["ci95"][1], 0.005)
        self.assertTrue(ps["criterion3_speedup_cpu_ge_2x"])
        self.assertTrue(ps["criterion3_speedup_wall_ge_2x"])
        self.assertGreaterEqual(ps["criterion3_speedup_cpu"], 2.0)
        self.assertFalse(ps["criterion4_independent_generator_improvement"])
        self.assertTrue(ps["criterion5_local_verification_checks_passed"])
        # Diagnostics/fallbacks.
        ds = r["diagnostics_summary"]
        self.assertEqual(ds["solver_failures"], 0)
        self.assertEqual(ds["proposed_valid_draws"], 72000)
        self.assertEqual(ds["proposed_invalid_fallback_draws"], 0)
        self.assertEqual(ds["score_test_valid_draws"] + ds["score_test_invalid_fallback_draws"], 72000)
        self.assertGreater(ds["score_test_invalid_fallback_draws"], 0)
        self.assertEqual(ds["cv_fold_single_class_fallbacks"], {"A": 0, "B": 0})
        self.assertTrue(all(v == 0 for v in ds["final_refit_single_class_fallbacks"].values()))
        self.assertTrue(all(v <= 1e-10 for v in ds["max_refit_vs_reference_abs_diff_by_selector"].values()))
        # Timing values positive and speedup ratios consistent.
        cv_cpu = r["selector_metrics"]["five_fold_stratified_cv"]["timing"]["end_to_end_cpu_s"]
        for s in SELECTORS:
            tm = r["selector_metrics"][s]["timing"]
            self.assertGreater(tm["diagnostic_cpu_s"], 0.0)
            self.assertGreater(tm["final_refit_cpu_s"], 0.0)
            self.assertAlmostEqual(tm["end_to_end_cpu_s"], tm["diagnostic_cpu_s"] + tm["final_refit_cpu_s"], places=9)
            self.assertAlmostEqual(tm["speedup_vs_cv_cpu"], cv_cpu / tm["end_to_end_cpu_s"], places=6)
        self.assertGreater(r["shared_simulation_timing"]["data_generation_cpu_s"], 0.0)
        # Additive-control false positives available.
        for s in SELECTORS:
            ac = r["selector_metrics"][s]["additive_controls"]
            self.assertIn("generator_additive_beta1_gamma0", ac)
            self.assertIn("generator_null_beta0_gamma0", ac)
            self.assertIn("a2s1_P_additive", ac)
            self.assertIn("a2s1_Q_interaction", ac)
            self.assertGreaterEqual(ac["generator_additive_beta1_gamma0"]["selection_frequency_B"], 0.0)
            self.assertLessEqual(ac["generator_additive_beta1_gamma0"]["selection_frequency_B"], 1.0)
        self.assertTrue(r["synthetic_only"])
        self.assertEqual(r["gpu_hours"], 0.0)

    def test_independent_replay_zero_production_imports_verified_and_negative_recommendation(self) -> None:
        r = _load("A2S2_INDEPENDENT_REPLAY_RECEIPT.json")
        self.assertEqual(r["status"], "VERIFIED")
        self.assertTrue(r["all_checks_passed"])
        self.assertTrue(r["replay_zero_production_imports"])
        self.assertGreater(r["total_checks"], 5000)
        self.assertGreater(r["fail_closed_checks"], 30)
        self.assertTrue(all(r["fail_closed_results"].values()))
        self.assertEqual(r["final_progression_recommendation"], "SCREENING_DOES_NOT_PROGRESS")
        pc = r["progression_criteria_final"]
        self.assertFalse(pc["criterion1_lower_aggregate_expected_regret_than_both_fixed"])
        self.assertTrue(pc["criterion2_excess_nll_vs_cv_ci_upper_le_0p005"])
        self.assertTrue(pc["criterion3_speedup_cpu_wall_ge_2x"])
        self.assertFalse(pc["criterion4_independent_generator_improvement"])
        self.assertTrue(pc["criterion5_independent_replay_verified"])
        self.assertFalse(pc["all_five_progression_criteria_met"])
        sf = r["selected_final_values"]
        self.assertAlmostEqual(sf["proposed_aggregate_expected_regret_nats"], 0.0036403903045686475, places=12)
        self.assertAlmostEqual(sf["always_additive_aggregate_expected_regret_nats"], 0.061615173256675024, places=12)
        self.assertAlmostEqual(sf["always_interaction_aggregate_expected_regret_nats"], 0.0024722046062899137, places=12)
        self.assertGreater(sf["proposed_minus_always_interaction_regret_nats"], 0.0)
        self.assertGreaterEqual(sf["speedup_cpu_vs_cv"], 2.0)
        self.assertGreater(sf["speedup_wall_vs_cv"], 2.0)
        self.assertGreater(sf["generator_family_proposed_regret_nats"], sf["generator_family_always_interaction_regret_nats"])
        self.assertTrue(r["a2l_not_qualified_preserved"])
        self.assertEqual(r["gate_i_outcome_preserved"], "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET")
        self.assertFalse(r["gate_d_scientifically_established"])
        self.assertTrue(r["a2s1_preserved"])
        self.assertTrue(r["synthetic_only"])
        self.assertEqual(r["gpu_hours"], 0.0)
        replay_path = PAPER_A / "a2s2_independent_replay.py"
        tree = ast.parse(replay_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    self.assertNotIn(root, {"acmmm", "a2s2", "a2s1", "a2m", "a2l", "a2p", "a1e1c"})
                    self.assertFalse(alias.name.startswith(("a2s2_", "a2s1_", "a2m_")))
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                self.assertNotIn(mod.split(".")[0], {"acmmm", "a2s2", "a2s1", "a2m", "a2l", "a2p", "a1e1c"})
                self.assertFalse(mod.startswith(("a2s2_", "a2s1_", "a2m_")))

    def test_resource_accounting_within_ceiling_and_public_safe_scrub(self) -> None:
        a = _load("A2S2_RESOURCE_ACCOUNTING_RECEIPT.json")
        self.assertEqual(a["status"], "WITHIN_A2S2_CEILINGS")
        self.assertTrue(a["all_caps_passed"])
        self.assertTrue(all(a["checks"].values()))
        t = a["totals"]
        self.assertLessEqual(t["cpu_core_hours"], 8.0)
        self.assertEqual(t["gpu_a6000_hours"], 0.0)
        self.assertLessEqual(t["reference_source_transfer_bytes"], 50_000_000)
        self.assertLessEqual(t["stage_root_apparent_bytes_at_accounting"], 1024 ** 3)
        self.assertEqual(t["real_dataset_bytes_accessed_or_acquired"], 0)
        self.assertEqual(t["new_checkpoint_bytes"], 0)
        self.assertEqual(t["new_package_installs"], 0)
        self.assertFalse(t["backbone_or_model_training_executed"])
        self.assertFalse(t["lsmi_optimization_or_refit_executed"])
        self.assertFalse(t["confirmation_access"])
        self.assertFalse(t["historical_protocol_modified_or_executed"])
        self.assertFalse(t["a2s3_initiated"])
        self.assertEqual(t["attempts_count"], len(a["attempts"]))
        self.assertGreaterEqual(t["attempts_non_completed_included"], 3)
        self.assertEqual(t["final_progression_recommendation"], "SCREENING_DOES_NOT_PROGRESS")
        self.assertFalse(t["progression_criteria_final"]["all_five_progression_criteria_met"])
        self.assertEqual(a["caps"], {"cpu_core_hours": 8.0, "gpu_a6000_hours": 0.0, "reference_source_transfer_bytes": 50_000_000, "additional_storage_bytes": 1024 ** 3})
        for path in RECEIPTS.glob("A2S2_*_RECEIPT.json"):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("/panfs/", text, f"private path leaked in {path.name}")
            self.assertNotIn("jiangm5", text, f"username leaked in {path.name}")
            self.assertNotIn("drivendata.org/user/", text, f"account URL leaked in {path.name}")
            self.assertIsNone(re.search(r"BEGIN (RSA|OPENSSH|EC) PRIVATE KEY", text), path.name)


if __name__ == "__main__":
    unittest.main()
