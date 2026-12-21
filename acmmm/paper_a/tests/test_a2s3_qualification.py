"""A2-S3 public-safe representation-complexity experiment, verification and resource tests."""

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
DISTS = (
    "A2S1_P_primary", "A2S1_Q_primary", "IND_rho0_beta1_gamma0",
    "IND_rho0_beta1_gamma0.5", "IND_rho0_beta1_gamma1",
)
INTERACTION = ("A2S1_Q_primary", "IND_rho0_beta1_gamma0.5", "IND_rho0_beta1_gamma1")
ADDITIVE = ("A2S1_P_primary", "IND_rho0_beta1_gamma0")


def _load(name: str) -> dict:
    return json.loads((RECEIPTS / name).read_text(encoding="utf-8"))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canon(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class TestA2S3Qualification(unittest.TestCase):
    def test_freeze_config_math_learners_pilot_and_historical_preservation(self) -> None:
        freeze = _load("A2S3_PROTOCOL_FREEZE_RECEIPT.json")
        self.assertEqual(freeze["status"], "A2S3_TASK2_PROTOCOL_FROZEN_BEFORE_SUBSTANTIVE_SCORING")
        self.assertTrue(freeze["all_validation_checks_passed"])
        self.assertTrue(all(freeze["validation_checks"].values()))
        self.assertEqual(freeze["starting_head"], "d7d2dbd40bb00c1dc84e61b7b3c9977738c952a9")
        self.assertEqual(freeze["amendment_from_preserved_v1"]["v1_config_sha256"], "47f7c0410a9361f93619e27c98292d1da0988f76921b2f674485ecc0de32d1c1")
        self.assertEqual(freeze["amendment_from_preserved_v1"]["v2_config_sha256"], "40acc5d424bfd4067c199f432560aee9628c2644fec1e49555dfab3d1d4a6a05")
        self.assertFalse(freeze["amendment_from_preserved_v1"]["scoring_outputs_written_before_amendment"])
        cfg_path = PAPER_A / "A2S3_FROZEN_EXPERIMENT_CONFIG.json"
        self.assertEqual(_sha(cfg_path), freeze["public_config_sha256"])
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(_canon(cfg), freeze["config_canonical_sha256"])
        self.assertEqual(cfg["schema_version"], "paper_a_a2s3_frozen_experiment_config_v3")
        self.assertTrue(cfg["synthetic_only"])
        self.assertEqual(cfg["task1_math_verification_receipt_sha256"], _sha(RECEIPTS / "A2S3_MATH_VERIFICATION_RECEIPT.json"))
        self.assertEqual(cfg["historical_status_preserved"]["gate_i"], "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET")
        self.assertFalse(cfg["historical_status_preserved"]["gate_d_scientifically_established"])
        self.assertEqual(cfg["historical_status_preserved"]["a2s2_decision"], "SCREENING_DOES_NOT_PROGRESS")
        self.assertEqual(cfg["historical_status_preserved"]["a2s2_status"], "A2_S2_COMPLETE_VERIFIED_STOP_AFTER_A2S2")
        t3 = cfg["task3_prospective_experiment"]
        self.assertEqual(t3["distributions"], list(DISTS))
        self.assertEqual(t3["dimensions"], [1, 4, 8, 16, 32])
        self.assertEqual(t3["n_sizes"], [64, 256, 1024])
        self.assertEqual(t3["replicates_per_distribution_dimension_n"], 50)
        self.assertEqual(t3["total_scored_draws"], 3750)
        self.assertEqual(t3["evaluation"]["n_eval_per_draw"], 8192)
        self.assertEqual(t3["statistical_procedure"]["multiplicity_M"], 111)
        self.assertEqual(len(t3["primary_rotation_subset"]), 5)
        t2 = cfg["task2_learners_and_controls"]
        self.assertEqual(t2["primary_lambda"], 1.0)
        self.assertEqual(t2["mandatory_tuned_sensitivity"]["lambda_grid"], [0.1, 1.0, 10.0, 100.0])
        self.assertIn("SciPy L-BFGS-B", t2["failure_handling"]["unexpected_failures"])
        self.assertIn("solver_fallback_count", t2["failure_handling"]["unexpected_failures"])
        self.assertTrue(cfg["stop_boundary"].startswith("STOP after A2-S3"))
        for name, sha in (
            ("A2L_FINAL_VERIFICATION_RECEIPT.json", "fbcffa5d9208a475df24245081e7df12668591575a5ff1f12eb8d9ab46b59677"),
            ("A2S1_FINAL_VERIFICATION_RECEIPT.json", "3ae400c3ad525dbfeee71b828cf1d3b35adad8972ec5e77987550cc1ef9b7637"),
            ("A2S2_FINAL_VERIFICATION_RECEIPT.json", "d8246f8cd7735c8118400d6afa87d42378a0bd2c3887a3da9bf2ca84e7ee5ebb"),
        ):
            self.assertEqual(_sha(RECEIPTS / name), sha)

    def test_task1_math_verification_information_pid_bayes_optima_and_rotations(self) -> None:
        r = _load("A2S3_MATH_VERIFICATION_RECEIPT.json")
        self.assertEqual(r["status"], "A2S3_TASK1_MATH_VERIFIED")
        self.assertTrue(r["all_checks_passed"])
        self.assertTrue(all(r["checks"].values()))
        self.assertEqual(len(r["checks"]), 41)
        self.assertEqual(r["starting_head"], "d7d2dbd40bb00c1dc84e61b7b3c9977738c952a9")
        self.assertFalse(r["historical_status_preserved"]["gate_d_scientifically_established"])
        self.assertEqual(r["historical_status_preserved"]["a2s2_decision"], "SCREENING_DOES_NOT_PROGRESS")
        self.assertIn("No discretization", r["official_pid_reference"]["continuous_pid_note"])
        vs = r["verification_summary"]
        self.assertEqual(vs["base_distributions"], list(DISTS))
        self.assertEqual(vs["dimensions"], [1, 4, 8, 16, 32])
        self.assertLessEqual(vs["max_modality_and_joint_info_residual_nats"], 1e-10)
        self.assertLessEqual(vs["max_coupling_pid_info_residual_nats"], 1e-10)
        self.assertLessEqual(vs["max_bayes_risk_residual"], 1e-12)
        self.assertLessEqual(vs["max_embedded_population_risk_residual"], 1e-12)
        self.assertLessEqual(vs["max_official_cross_solver_diff_nats"], 1e-4)
        self.assertLessEqual(vs["max_official_constraint_error"], 1e-5)
        rot = vs["orthogonal_rotation_max_abs_errors"]
        self.assertLessEqual(rot["additive_eta"], 1e-12)
        self.assertLessEqual(rot["bilinear_eta"], 1e-12)
        self.assertLessEqual(rot["additive_slope_norm"], 1e-12)
        self.assertLessEqual(rot["bilinear_slope_norm"], 1e-12)
        pid = vs["complete_broja_pid_by_distribution"]
        for dn in DISTS:
            self.assertEqual(set(pid[dn]), {"R_nats", "U0_nats", "U1_nats", "S_nats", "I_P_nats"})
        self.assertAlmostEqual(pid["A2S1_P_primary"]["R_nats"], pid["A2S1_Q_primary"]["R_nats"], places=12)
        self.assertAlmostEqual(pid["A2S1_P_primary"]["S_nats"], pid["A2S1_Q_primary"]["S_nats"], places=8)
        pop = vs["population_optima_by_distribution"]
        for dn in ADDITIVE:
            self.assertLessEqual(abs(pop[dn]["fusion_advantage_A_minus_B_nats"]), 1e-10)
        for dn in INTERACTION:
            self.assertGreater(pop[dn]["fusion_advantage_A_minus_B_nats"], 0.005)
        self.assertAlmostEqual(pop["A2S1_Q_primary"]["fusion_advantage_A_minus_B_nats"], 0.08629230697489998, places=12)

    def test_task2_learner_verification_and_runtime_pilot(self) -> None:
        l = _load("A2S3_LEARNER_VERIFICATION_RECEIPT.json")
        self.assertEqual(l["status"], "A2S3_TASK2_LEARNERS_VERIFIED_BEFORE_SCORING")
        self.assertTrue(l["all_checks_passed"])
        self.assertTrue(all(l["checks"].values()))
        self.assertEqual(l["frozen_config_sha256"], _sha(PAPER_A / "A2S3_FROZEN_EXPERIMENT_CONFIG.json"))
        self.assertEqual(l["protocol_freeze_receipt_sha256"], _sha(RECEIPTS / "A2S3_PROTOCOL_FREEZE_RECEIPT.json"))
        s = l["verification_summary"]
        self.assertLessEqual(s["finite_difference_max_abs_gradient_error"], 1e-4)
        self.assertEqual(s["representative_fits_total"], 200)
        self.assertLessEqual(s["representative_fits_max_grad_inf"], 1e-4)
        self.assertLessEqual(s["representative_fits_max_objective_recompute_diff"], 1e-10)
        self.assertLessEqual(s["scipy_parity_max_objective_abs_diff"], 1e-7)
        self.assertLessEqual(s["scipy_parity_max_param_abs_diff"], 1e-4)
        self.assertLessEqual(s["d1_parity_max_param_abs_diff"], 1e-4)
        self.assertLessEqual(s["d1_parity_max_objective_abs_diff"], 1e-7)
        self.assertLessEqual(s["d1_parity_max_population_risk_abs_diff"], 1e-8)
        self.assertLessEqual(s["orthogonal_invariance_max_eta_diff"], 1e-4)
        self.assertLessEqual(s["orthogonal_invariance_max_coef_norm_diff"], 1e-4)
        self.assertLessEqual(s["orthogonal_invariance_max_risk_diff"], 1e-6)
        self.assertEqual(s["orthogonal_invariance_lambda_mismatches"], 0)
        self.assertLessEqual(s["oracle_recovery_max_param_diff"], 1e-12)
        self.assertLessEqual(s["oracle_recovery_max_risk_diff"], 1e-12)
        self.assertGreaterEqual(len(s["oracle_recovery_records"]), 8)
        for dn in ADDITIVE:
            self.assertLessEqual(abs(s["population_fusion_gap_A_minus_B_nats"][dn]), 1e-10)
            self.assertLessEqual(s["finite_sample_controls"][dn]["mean_fusion_advantage_A_minus_B_nats"], 0.003)
        for dn in INTERACTION:
            self.assertGreater(s["population_fusion_gap_A_minus_B_nats"][dn], 0.005)
            self.assertGreater(s["finite_sample_controls"][dn]["mean_fusion_advantage_A_minus_B_nats"], 0.005)
        p = _load("A2S3_RUNTIME_PILOT_RECEIPT.json")
        self.assertEqual(p["status"], "A2S3_TASK3_RUNTIME_PILOT_FEASIBLE")
        self.assertTrue(p["synthetic_only"])
        self.assertTrue(p["no_scoring_outcomes_generated_or_used"])
        self.assertTrue(p["pilot_summary"]["within_resource_caps"])
        self.assertEqual(len(p["pilot_summary"]["records"]), 3)
        self.assertLess(p["pilot_summary"]["conservative_with_replay_tests_closeout_cpu_hours"], 12.0)
        self.assertEqual(p["frozen_config_sha256"], _sha(PAPER_A / "A2S3_FROZEN_EXPERIMENT_CONFIG.json"))

    def test_task3_results_diagnostics_rotation_and_fixed_tuned_conclusions(self) -> None:
        r = _load("A2S3_EXPERIMENT_RESULTS_RECEIPT.json")
        self.assertEqual(r["status"], "A2S3_TASK3_EXPERIMENT_COMPLETED_PENDING_INDEPENDENT_REPLAY")
        self.assertTrue(r["synthetic_only"])
        self.assertEqual(r["frozen_config_sha256"], _sha(PAPER_A / "A2S3_FROZEN_EXPERIMENT_CONFIG.json"))
        ds = r["design_summary"]
        self.assertEqual(ds["distributions"], list(DISTS))
        self.assertEqual(ds["dimensions"], [1, 4, 8, 16, 32])
        self.assertEqual(ds["n_sizes"], [64, 256, 1024])
        self.assertEqual(ds["total_draws"], 3750)
        self.assertEqual(ds["n_eval_per_draw"], 8192)
        self.assertEqual(ds["multiplicity_M"], 111)
        self.assertEqual(len(r["fixed_penalty_primary_results"]["conditions"]), 75)
        self.assertEqual(len(r["tuned_penalty_sensitivity_results"]["conditions"]), 75)
        self.assertEqual(len(r["reversal_matrix"]), 60)
        diag = r["optimization_diagnostics"]
        self.assertEqual(diag["n_fits_total"], 105000)
        self.assertEqual(diag["expected_total_fits"], 105000)
        self.assertEqual(diag["total_single_class_fallback_count"], 0)
        self.assertLessEqual(diag["max_grad_inf_all_conditions"], 1e-4)
        self.assertLessEqual(diag["max_grad_inf_tuned_cv_all_conditions"], 1e-4)
        self.assertEqual(diag["rotation_subset_fits_total"], 7000)
        self.assertEqual(diag["rotation_subset_single_class_fallback_count"], 0)
        sfb = diag["solver_fallback_summary"]
        self.assertEqual(sfb["total"], diag["solver_fallback_count_total"])
        self.assertGreaterEqual(sfb["total"], 1)
        self.assertLess(sfb["total"], 50)
        self.assertLessEqual(sfb["max_scipy_grad_inf"], 1e-4)
        self.assertEqual(len(sfb["records"]), sfb["total"])
        # Lambda grid counts and boundaries.
        lam = r["tuning_sensitivity"]
        for model in ("A", "B"):
            counts = lam[f"overall_{model}_tuned"]["counts"]
            self.assertEqual(sum(int(v) for v in counts.values()), 3750)
            self.assertEqual(lam[f"overall_{model}_tuned"]["lower_boundary_count_lambda_0.1"], counts["0.1"])
            self.assertEqual(lam[f"overall_{model}_tuned"]["upper_boundary_count_lambda_100"], counts["100.0"])
        self.assertEqual(lam["overall_B_tuned"]["counts"]["100.0"], 1832)
        self.assertEqual(lam["overall_A_tuned"]["counts"]["10.0"], 2036)
        rot = r["rotation_invariance_summary"]
        self.assertTrue(rot["all_checks_passed"])
        self.assertEqual(rot["lambda_mismatch_count_total"], 0)
        self.assertLessEqual(rot["max_eta_abs_diff"], 1e-4)
        self.assertLessEqual(rot["max_risk_abs_diff"], 1e-6)
        self.assertLessEqual(rot["max_coef_norm_abs_diff"], 1e-4)
        self.assertEqual(len(rot["by_cell"]), 5)
        ep = r["evaluation_precision_summary"]
        self.assertEqual(ep["n_eval_per_draw"], 8192)
        self.assertGreater(ep["mean_se_eval_component_fixed_D_across_conditions"], 0.0)
        self.assertLessEqual(ep["max_se_eval_component_fixed_D_across_conditions"], 0.01)
        prov = r["progression_provisional_excluding_replay"]
        self.assertTrue(prov["criterion1_math_verified"])
        self.assertTrue(prov["criterion2_fixed_at_least_two_sig_opposite"])
        self.assertTrue(prov["criterion3_fixed_both_advantages_ge_0.005"])
        self.assertTrue(prov["criterion4_tuned_reversal_survives_with_magnitude"])
        self.assertTrue(prov["criterion5_prelim_rotation_pass"])
        self.assertEqual(prov["criterion5_independent_replay"], "PENDING")
        self.assertEqual(prov["fixed_penalty_qualifying_distributions_with_magnitude"], list(INTERACTION))
        self.assertEqual(prov["tuned_penalty_qualifying_distributions_with_magnitude"], list(INTERACTION))
        # Key primary reversal numerical values (Q primary, n=64, d=1 vs d=4 fixed).
        qrows = {row["d"]: row for row in r["fixed_penalty_primary_results"]["conditions"] if row["distribution"] == "A2S1_Q_primary" and row["n"] == 64}
        self.assertAlmostEqual(qrows[1]["D_A_minus_B_mean_nats"], 0.08026998057856521, places=12)
        self.assertLess(qrows[4]["D_A_minus_B_mean_nats"], -0.05)
        self.assertGreater(qrows[1]["D_ci95_multiplicity_adjusted"][0], 0.0)
        self.assertLess(qrows[4]["D_ci95_multiplicity_adjusted"][1], 0.0)
        tm = r["timing_summary"]
        self.assertGreater(tm["main_grid_total_cpu_s"], 0.0)
        self.assertGreater(tm["rotation_subset_cpu_s"], 0.0)
        self.assertEqual(tm["gpu_hours"], 0.0)

    def test_task4_independent_replay_verified_final_progression_and_negative_preservation(self) -> None:
        r = _load("A2S3_INDEPENDENT_REPLAY_RECEIPT.json")
        self.assertEqual(r["status"], "VERIFIED")
        self.assertTrue(r["all_checks_passed"])
        self.assertTrue(r["replay_zero_production_imports"])
        self.assertTrue(r["synthetic_only"])
        self.assertGreater(r["total_checks"], 2500)
        self.assertGreaterEqual(r["fail_closed_checks"], 50)
        self.assertTrue(all(r["fail_closed_results"].values()))
        self.assertEqual(r["final_progression_recommendation"], "INFORMATION_PRESERVING_REPRESENTATION_REVERSAL_ESTABLISHED")
        self.assertTrue(r["all_five_progression_criteria_met"])
        pc = r["progression_criteria_final"]
        self.assertEqual(len(pc), 5)
        self.assertTrue(all(pc.values()))
        self.assertIn("ESTABLISHED", r["fixed_penalty_conclusion"])
        self.assertEqual(r["tuned_penalty_conclusion"], "REVERSAL_SURVIVES_TUNED_REGULARIZATION")
        sf = r["selected_final_values"]
        self.assertEqual(sf["fixed_penalty_qualifying_distributions_with_magnitude"], list(INTERACTION))
        self.assertEqual(sf["tuned_penalty_qualifying_distributions_with_magnitude"], list(INTERACTION))
        self.assertEqual(sf["replay_fit_count"], 105000)
        self.assertEqual(sf["replay_rotation_fit_count"], 7000)
        self.assertEqual(sf["replay_selected_lambda_mismatches"], 0)
        self.assertEqual(sf["replay_hash_mismatches_draw_eval"], [0, 0])
        self.assertTrue(sf["replay_rotation_subset_all_pass"])
        self.assertEqual(sf["replay_rotation_lambda_mismatch_total"], 0)
        self.assertLessEqual(max(float(v) for v in sf["max_replay_vs_stored_risk_abs_diffs"].values()), 1e-5)
        hs = r["historical_status_preserved"]
        self.assertTrue(hs["a2s2_negative_decision_preserved"])
        self.assertTrue(hs["a2l_not_qualified_preserved"])
        self.assertEqual(hs["gate_i_outcome_preserved"], "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET")
        self.assertFalse(hs["gate_d_scientifically_established"])
        self.assertTrue(hs["a2s1_preserved"])
        self.assertEqual(r["gpu_hours"] if "gpu_hours" in r else r["resource_summary"]["gpu_hours"], 0.0)
        # Verify replay source imports zero production modules.
        replay_path = PAPER_A / "a2s3_independent_replay.py"
        tree = ast.parse(replay_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    self.assertNotIn(root, {"acmmm", "a2s3", "a2s1", "a2s2", "a2m", "a2l", "a2p", "a1e1c"})
                    self.assertFalse(alias.name.startswith(("a2s3_", "a2s1_", "a2s2_")))
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                self.assertNotIn(mod.split(".")[0], {"acmmm", "a2s3", "a2s1", "a2s2", "a2m", "a2l", "a2p", "a1e1c"})
                self.assertFalse(mod.startswith(("a2s3_", "a2s1_", "a2s2_")))

    def test_resource_accounting_within_ceiling_and_public_safe_scrub(self) -> None:
        a = _load("A2S3_RESOURCE_ACCOUNTING_RECEIPT.json")
        self.assertEqual(a["status"], "WITHIN_A2S3_CEILINGS")
        self.assertTrue(a["all_caps_passed"])
        self.assertTrue(all(a["checks"].values()))
        t = a["totals"]
        self.assertLessEqual(t["cpu_core_hours"], 12.0)
        self.assertEqual(t["gpu_a6000_hours"], 0.0)
        self.assertLessEqual(t["reference_source_transfer_bytes"], 50_000_000)
        self.assertLessEqual(t["stage_root_apparent_bytes_at_accounting"], 2 * 1024 ** 3)
        self.assertEqual(t["real_dataset_bytes_accessed_or_acquired"], 0)
        self.assertEqual(t["new_checkpoint_bytes"], 0)
        self.assertEqual(t["new_package_installs"], 0)
        self.assertFalse(t["backbone_or_model_training_executed"])
        self.assertFalse(t["lsmi_optimization_or_refit_executed"])
        self.assertFalse(t["confirmation_access"])
        self.assertFalse(t["historical_protocol_modified_or_executed"])
        self.assertFalse(t["selector_development_or_a2s2_heuristic_revival"])
        self.assertFalse(t["a2s4_initiated"])
        self.assertEqual(t["attempts_count"], len(a["attempts"]))
        self.assertGreaterEqual(t["attempts_non_completed_included"], 10)
        self.assertGreaterEqual(t["failed_attempts_with_preserved_logs_count"], 10)
        self.assertEqual(t["final_progression_recommendation"], "INFORMATION_PRESERVING_REPRESENTATION_REVERSAL_ESTABLISHED")
        self.assertEqual(t["fixed_penalty_conclusion"], "OPPOSITE_SIGNIFICANT_REVERSAL_ESTABLISHED_WITH_PRACTICAL_ADVANTAGES")
        self.assertEqual(t["tuned_penalty_conclusion"], "REVERSAL_SURVIVES_TUNED_REGULARIZATION")
        # Public-safe scrub on A2-S3 config/receipts/report.
        paths = [PAPER_A / "A2S3_FROZEN_EXPERIMENT_CONFIG.json", PAPER_A / "A2S3_SCIENTIFIC_REPORT.md"] + sorted(RECEIPTS.glob("A2S3_*_RECEIPT.json"))
        for p in paths:
            txt = p.read_text(encoding="utf-8")
            self.assertNotIn("/panfs/", txt)
            self.assertNotIn("jiangm5", txt)
            self.assertIsNone(re.search(r"ghp_[A-Za-z0-9]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----", txt))


if __name__ == "__main__":
    unittest.main()
