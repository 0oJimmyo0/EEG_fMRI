"""A2-S1 public-safe synthetic experiment, verification and resource tests."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
import unittest
from pathlib import Path

RECEIPTS = Path(__file__).resolve().parents[1] / "receipts"
PAPER_A = Path(__file__).resolve().parents[1]
WORKTREE = Path(__file__).resolve().parents[3]


def _load(name: str) -> dict:
    return json.loads((RECEIPTS / name).read_text(encoding="utf-8"))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canon(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class TestA2S1Qualification(unittest.TestCase):
    def test_protocol_freeze_config_future_corrections_and_historical_preservation(self) -> None:
        r = _load("A2S1_PROTOCOL_FREEZE_RECEIPT.json")
        self.assertEqual(r["status"], "A2S1_PART_C_D_PROTOCOL_FROZEN_BEFORE_PRACTICAL_SCORING")
        self.assertTrue(r["all_validation_checks_passed"])
        self.assertTrue(all(r["validation_checks"].values()))
        self.assertTrue(r["frozen_before_any_part_c_scoring"])
        self.assertEqual(r["starting_head"], "6f257528536408dfc8ecf692a8450b1a102b4cf2")
        cfg_path = PAPER_A / "A2S1_FROZEN_EXPERIMENT_CONFIG.json"
        self.assertEqual(_sha(cfg_path), r["public_config_sha256"])
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(_canon(cfg), r["config_canonical_sha256"])
        self.assertTrue(cfg["synthetic_only"])
        self.assertEqual(cfg["historical_status_preserved"]["gate_i"], "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET")
        self.assertFalse(cfg["historical_status_preserved"]["gate_d_scientifically_established"])
        self.assertEqual(cfg["historical_status_preserved"]["a2l_final_classification"], "NOT_QUALIFIED")
        self.assertTrue(cfg["historical_status_preserved"]["til2_blocked"])
        fut = cfg["future_correction_requirements_recorded_not_executed"]
        self.assertFalse(fut["historical_a2p_prospective_protocol_modified_or_executed"])
        self.assertIn("EMAP", fut["emap_sign_interpretation_discrepancy"])
        self.assertIn("analysis.ipynb", fut["dataset_level_pid_candidate_ranking_ambiguity"])
        c = cfg["part_c_practical_protocol"]
        self.assertEqual(c["replicates_per_distribution_n"], 2000)
        self.assertEqual(c["n_sizes"], [32, 64, 128, 256, 512, 2048])
        self.assertTrue(c["paired_between_learners"])
        self.assertEqual(c["models"]["primary_lambda"], 1.0)
        self.assertEqual(c["models"]["secondary_sensitivity_lambdas"], [0.1, 10.0])
        self.assertIn("sum_i NLL_i(theta)", c["models"]["objective"])
        self.assertIn("z1=2*x1-1", c["models"]["centered_binary_coding"])
        self.assertIn("beta0=log((n1+1)/(n0+1))", c["models"]["single_class_draw_fallback"]["common_fallback"])
        self.assertEqual(cfg["part_d_grid_protocol"]["grid_t"], [0.52, 0.53, 0.54, 0.55])
        self.assertEqual(cfg["part_d_grid_protocol"]["grid_u"], [0.65, 0.67, 0.69, 0.71])
        self.assertTrue(cfg["stop_boundary"].startswith("STOP after A2-S1"))
        self.assertEqual(_sha(RECEIPTS / "A2L_FINAL_VERIFICATION_RECEIPT.json"), "fbcffa5d9208a475df24245081e7df12668591575a5ff1f12eb8d9ab46b59677")
        self.assertEqual(_sha(RECEIPTS / "A2M_FINAL_VERIFICATION_RECEIPT.json"), "2c44f5aeac2e99c074251762c93ad2f298e62e59010ef20aee1aeac862de5558")
        self.assertEqual(_sha(RECEIPTS / "A2H_FINAL_VERIFICATION_RECEIPT.json"), "a4787be396921a5be1f84f9b535763f85fdca735fe979e096d795864831ca6c8")

    def test_part_a_math_verification_and_official_pid_parity(self) -> None:
        r = _load("A2S1_MATH_VERIFICATION_RECEIPT.json")
        self.assertEqual(r["status"], "A2S1_MATH_VERIFICATION_PASSED")
        self.assertTrue(r["all_checks_passed"])
        self.assertTrue(all(r["checks"].values()))
        self.assertEqual(r["starting_head"], "6f257528536408dfc8ecf692a8450b1a102b4cf2")
        self.assertEqual(r["primary_pair"]["t"], 0.53)
        self.assertEqual(r["primary_pair"]["u"], 0.69)
        s = r["primary_pair"]["s_root"]
        self.assertGreater(s, 0.5)
        self.assertLess(s, 0.75)
        self.assertAlmostEqual(s, 0.5261384521848657, places=12)
        root = r["root_verification"]
        self.assertTrue(root["unique_root_proved"])
        self.assertLessEqual(root["entropy_residual_nats"], 1e-12)
        self.assertAlmostEqual(root["target_conditional_entropy_nats"], 0.415586972119904, places=12)
        self.assertAlmostEqual(root["H_at_0p5"], 0.5 * math.log(2.0), places=14)
        self.assertAlmostEqual(root["H_at_0p75"], 0.5623351446188083, places=12)
        for name in ("P_primary_symmetric", "Q_primary_t0p53_u0p69"):
            ana = r["analytic_pid"][name]
            self.assertAlmostEqual(ana["R_nats"], 0.130812035941137, places=12)
            self.assertEqual(ana["U_cond_id_0_nats"], 0.0)
            self.assertEqual(ana["U_cond_id_1_nats"], 0.0)
            self.assertAlmostEqual(ana["S_nats"], 0.146748172498904, places=12)
            self.assertAlmostEqual(ana["I_P_X1X2_Y_nats"], 0.277560208440041, places=12)
        off = r["official_pid_verification"]
        self.assertEqual(off["pid_commit"], "a4d9eef88a389da8ac75bd6376c76404988332d0")
        self.assertEqual(off["official_source_hashes"]["synthetic/rus.py"], "03dc67829c8bca496370143d59459dc5cca9df1f5c7ee0e5b1e5d173e2d622d9")
        self.assertLessEqual(off["official_matched_profile_max_abs_diff_nats"], 1e-7)
        for name in ("P_primary_symmetric", "Q_primary_t0p53_u0p69"):
            chk = off["official_checks"][name]
            self.assertTrue(chk["all_valid"])
            self.assertTrue(chk["both_solvers_optimal_and_constraints_ok"])
            self.assertTrue(chk["scs_invoked_false"])
            self.assertTrue(chk["solver_agreement_ok"])
            self.assertLessEqual(chk["identity_error_nats"], 1e-5)
            self.assertLessEqual(off["analytic_residuals"][name]["max_abs_diff_nats"], 1e-7)
            self.assertLessEqual(chk["solver_max_abs_diff_nats"], 1e-4)
        add = r["additive_verification"]
        self.assertAlmostEqual(add["P_additive_fit"]["additive_excess_risk_nats"], 0.0, places=10)
        self.assertAlmostEqual(add["Q_additive_fit"]["additive_excess_risk_nats"], 0.08629230697490003, places=10)
        self.assertGreater(add["Q_additive_fit"]["additive_excess_risk_nats"], 0.05)
        self.assertAlmostEqual(add["Q_log_odds_interaction_contrast_numeric"], 4.708207249803986, places=10)
        self.assertAlmostEqual(add["Q_log_odds_interaction_contrast_numeric"], add["Q_log_odds_interaction_contrast_closed_form"], places=12)

    def test_part_b_analytical_reference_mc_selector_bounds_and_symmetry_restriction(self) -> None:
        r = _load("A2S1_ANALYTICAL_REFERENCE_RECEIPT.json")
        self.assertEqual(r["status"], "A2S1_ANALYTICAL_REFERENCE_VERIFIED")
        self.assertTrue(r["all_checks_passed"])
        self.assertTrue(all(r["checks"].values()))
        self.assertEqual(r["mc_reps_per_condition"], 1000000)
        c = r["conditions"]
        self.assertEqual(len(c), 12)
        self.assertAlmostEqual(c["P_n32"]["exact_expected_nll_A_nats"], 0.4278447400191366, places=12)
        self.assertAlmostEqual(c["P_n32"]["exact_expected_nll_B_nats"], 0.46612697106540885, places=12)
        self.assertAlmostEqual(c["Q_n32"]["exact_expected_nll_A_nats"], 0.5153096936674016, places=12)
        self.assertAlmostEqual(c["Q_n32"]["exact_expected_nll_B_nats"], 0.4596681155355778, places=12)
        self.assertEqual(c["P_n32"]["exact_optimal_learner"], "A")
        self.assertEqual(c["Q_n32"]["exact_optimal_learner"], "B")
        self.assertIn("one Beta(1,1)-smoothed diagonal correctness parameter", c["P_n32"]["exact_A_details"]["additional_symmetry_restriction"])
        self.assertIn("complementary diagonal predictions", c["P_n32"]["exact_A_details"]["additional_symmetry_restriction"])
        for key, rec in c.items():
            self.assertTrue(math.isfinite(rec["exact_expected_nll_A_nats"]))
            self.assertTrue(math.isfinite(rec["exact_expected_nll_B_nats"]))
            if key.startswith("P_"):
                self.assertEqual(rec["exact_optimal_learner"], "A")
            else:
                self.assertEqual(rec["exact_optimal_learner"], "B")
            mc = rec["monte_carlo_replay"]
            self.assertEqual(mc["reps"], 1000000)
            self.assertLessEqual(rec["mc_abs_error_A"], max(5 * mc["mc_se_A_nats"], 1e-4))
            self.assertLessEqual(rec["mc_abs_error_B"], max(5 * mc["mc_se_B_nats"], 1e-4))
        for n in (32, 64, 128, 256, 512, 2048):
            b = r["regret_bounds_by_n"][f"n{n}"]
            self.assertEqual(b["optimal_learner_P"], "A")
            self.assertEqual(b["optimal_learner_Q"], "B")
            self.assertTrue(b["optimal_learner_reverses_across_P_Q"])
            self.assertIn("observes only exact complete population BROJA PID profile", b["selector_information"])
            self.assertGreater(b["deterministic_selector_worst_case_expected_regret_lower_bound_nats"], 0.0)
            self.assertGreater(b["randomized_selector_worst_case_expected_regret_lower_bound_nats"], 0.0)
            self.assertLessEqual(b["randomized_selector_worst_case_expected_regret_lower_bound_nats"], b["deterministic_selector_worst_case_expected_regret_lower_bound_nats"])
            self.assertGreater(b["randomized_selector_probability_on_A_equalizer"], 0.0)
            self.assertLess(b["randomized_selector_probability_on_A_equalizer"], 1.0)

    def test_part_c_practical_logistic_simulation_protocol_results_and_regret(self) -> None:
        r = _load("A2S1_PRACTICAL_SIMULATION_RECEIPT.json")
        self.assertEqual(r["status"], "A2S1_PRACTICAL_LOGISTIC_SIMULATION_COMPLETED")
        self.assertTrue(r["all_checks_passed"])
        self.assertTrue(all(r["checks"].values()))
        self.assertEqual(r["replicates"], 2000)
        self.assertEqual(len(r["condition_records"]), 36)
        self.assertEqual(r["progression"], "ORDINARY_LOGISTIC_REVERSAL_ESTABLISHED")
        self.assertTrue(all(r["controls"].values()))
        p32 = r["progression_criteria_by_n"]["32"]
        self.assertTrue(p32["opposite_signs"])
        self.assertTrue(p32["primary_practical_progression_met_at_n"])
        self.assertGreaterEqual(abs(p32["paired_mean_difference_P_B_minus_A_nats"]), 0.005)
        self.assertGreaterEqual(abs(p32["paired_mean_difference_Q_B_minus_A_nats"]), 0.005)
        self.assertGreater(p32["simultaneous_ci_P"][0], 0.0)
        self.assertLess(p32["simultaneous_ci_Q"][1], 0.0)
        for n in (64, 128, 256, 512, 2048):
            pc = r["progression_criteria_by_n"][str(n)]
            self.assertTrue(pc["opposite_signs"])
            self.assertFalse(pc["primary_practical_progression_met_at_n"])
        for key, rec in r["condition_records"].items():
            self.assertIn("paired_mean_difference_B_minus_A_nats", rec)
            self.assertEqual(len(rec["individual_95_ci_difference_nats"]), 2)
            self.assertEqual(len(rec["simultaneous_95_ci_difference_nats"]), 2)
            self.assertEqual(rec["fallback_count_A"], 0)
            self.assertEqual(rec["fallback_count_B"], 0)
            self.assertEqual(rec["fallback_frequency_A"], 0.0)
            self.assertEqual(rec["fallback_frequency_B"], 0.0)
        for n in (32, 64, 128, 256, 512, 2048):
            rf = r["reversal_frequency_by_n"][str(n)]
            self.assertGreater(rf["reversal_fraction_A_better_P_and_B_better_Q"], 0.8)
            self.assertEqual(rf["reversal_count_primary_orientation"], int(round(rf["reversal_fraction_A_better_P_and_B_better_Q"] * 2000)))
            er = r["expected_selection_regret_by_n"][str(n)]
            self.assertGreaterEqual(er["deterministic_minimax_worst_case_regret"], 0.0)
            self.assertLessEqual(er["randomized_minimax_worst_case_regret"], er["deterministic_minimax_worst_case_regret"] + 1e-15)
        ps = r["parity_summary"]
        self.assertGreaterEqual(ps["n_representative_fits_checked"], 500)
        self.assertLessEqual(ps["max_obj_abs_diff"], 1e-9)
        self.assertLessEqual(ps["max_param_abs_diff"], 1e-5)
        self.assertLessEqual(ps["max_scipy_polished_grad_inf"], 1e-8)
        self.assertLessEqual(ps["finite_difference_max_abs_grad_error"], 1e-5)
        self.assertTrue(r["synthetic_only"])
        self.assertEqual(r["gpu_hours"], 0.0)

    def test_part_d_grid_all_pairs_matched_profile_and_reuse(self) -> None:
        r = _load("A2S1_GRID_VERIFICATION_RECEIPT.json")
        self.assertEqual(r["status"], "A2S1_GRID_VERIFICATION_COMPLETED")
        self.assertTrue(r["all_checks_passed"])
        self.assertTrue(all(r["checks"].values()))
        self.assertEqual(r["grid_total_pairs"], 16)
        self.assertEqual(r["valid_pairs_count"], 16)
        self.assertEqual(r["infeasible_pairs_count"], 0)
        self.assertTrue(r["population_progression_met"])
        self.assertGreaterEqual(r["distinct_valid_pairs_count"], 2)
        self.assertGreaterEqual(r["primary_additive_gap_Q_minus_P_nats"], 0.05)
        prim = [s for s in r["grid_specs"] if s["is_primary_pair"]]
        self.assertEqual(len(prim), 1)
        self.assertTrue(prim[0]["analytical_reference_finite_sample"]["reused_primary_analytical_reference_results"])
        self.assertAlmostEqual(prim[0]["s_root"], 0.5261384521848657, places=12)
        for sp in r["grid_specs"]:
            self.assertTrue(sp["feasible"])
            self.assertGreater(sp["s_root"], 0.5)
            self.assertLess(sp["s_root"], 0.75)
            self.assertGreaterEqual(sp["Q_additive_excess_risk_nats"], 0.0)
            self.assertLessEqual(sp["P_additive_excess_risk_nats"], 1e-10)
            self.assertLessEqual(max(sp["analytic_matched_profile_abs_diffs_nats"].values()), 1e-13)
            off = sp["official_pid"]
            self.assertTrue(off["official_solver_gates_ok"])
            self.assertLessEqual(off["official_matched_profile_max_abs_diff_nats"], 1e-7)
            self.assertLessEqual(off["official_vs_analytic_max_abs_diff_P_nats"], 1e-7)
            self.assertLessEqual(off["official_vs_analytic_max_abs_diff_Q_nats"], 1e-7)
            fin = sp["analytical_reference_finite_sample"]
            for n in (32, 64, 128, 256, 512, 2048):
                self.assertIn(f"n{n}", fin["conditions"])
                self.assertIn(f"n{n}", fin["Q_conditions"])
                self.assertTrue(fin["regret_bounds_by_n"][f"n{n}"]["optimal_learner_reverses_across_P_Q"])

    def test_independent_replay_zero_production_imports_and_fail_closed(self) -> None:
        r = _load("A2S1_INDEPENDENT_REPLAY_RECEIPT.json")
        self.assertEqual(r["status"], "VERIFIED")
        self.assertTrue(r["all_checks_passed"])
        self.assertTrue(r["replay_zero_production_imports"])
        self.assertGreater(r["total_checks"], 1500)
        self.assertGreater(r["fail_closed_checks"], 40)
        self.assertTrue(all(r["fail_closed_results"].values()))
        self.assertEqual(r["classification"], "POPULATION_NONIDENTIFIABILITY_AND_SYMMETRY_REVERSAL_AND_PRACTICAL_REVERSAL_ESTABLISHED")
        self.assertTrue(r["population_progression_established"])
        self.assertTrue(r["symmetry_constrained_finite_sample_reversal_established"])
        self.assertEqual(r["ordinary_logistic_reversal_status"], "ORDINARY_LOGISTIC_REVERSAL_ESTABLISHED")
        self.assertEqual(r["grid_valid_pairs_count"], 16)
        self.assertEqual(r["grid_infeasible_pairs_count"], 0)
        self.assertTrue(r["grid_primary_reused"])
        self.assertTrue(r["a2l_not_qualified_preserved"])
        self.assertEqual(r["gate_i_outcome_preserved"], "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET")
        self.assertFalse(r["gate_d_scientifically_established"])
        self.assertEqual(r["a2m_classification_preserved"], "PARTIALLY_READY")
        self.assertEqual(r["a2h_classification_preserved"], "PARTIALLY_READY")
        self.assertTrue(r["synthetic_only"])
        self.assertEqual(r["gpu_hours"], 0.0)
        # AST check zero production imports of replay script.
        replay_path = PAPER_A / "a2s1_independent_replay.py"
        tree = ast.parse(replay_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    self.assertNotIn(root, {"acmmm", "a2s1", "a2s2", "a2m", "a2l", "a2p", "a1e1c"})
                    self.assertFalse(alias.name.startswith(("a2s1_", "a2m_")))
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                self.assertNotIn(mod.split(".")[0], {"acmmm", "a2s1", "a2s2", "a2m", "a2l", "a2p", "a1e1c"})
                self.assertFalse(mod.startswith(("a2s1_", "a2m_")))

    def test_resource_accounting_within_ceiling_and_public_safe_scrub(self) -> None:
        a = _load("A2S1_RESOURCE_ACCOUNTING_RECEIPT.json")
        self.assertEqual(a["status"], "WITHIN_A2S1_CEILINGS")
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
        self.assertFalse(t["historical_a2p_prospective_protocol_modified_or_executed"])
        self.assertEqual(t["attempts_count"], len(a["attempts"]))
        self.assertGreaterEqual(t["attempts_non_completed_included"], 10)
        self.assertEqual(t["classification"], "POPULATION_NONIDENTIFIABILITY_AND_SYMMETRY_REVERSAL_AND_PRACTICAL_REVERSAL_ESTABLISHED")
        self.assertTrue(t["population_progression_established"])
        self.assertTrue(t["symmetry_reversal_established"])
        self.assertEqual(t["ordinary_logistic_reversal_status"], "ORDINARY_LOGISTIC_REVERSAL_ESTABLISHED")
        self.assertEqual(a["caps"], {"cpu_core_hours": 8.0, "gpu_a6000_hours": 0.0, "reference_source_transfer_bytes": 50_000_000, "additional_storage_bytes": 1024 ** 3})
        for path in RECEIPTS.glob("A2S1_*_RECEIPT.json"):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("/panfs/", text, f"private path leaked in {path.name}")
            self.assertNotIn("jiangm5", text, f"username leaked in {path.name}")
            self.assertNotIn("drivendata.org/user/", text, f"account URL leaked in {path.name}")
            self.assertIsNone(re.search(r"BEGIN (RSA|OPENSSH|EC) PRIVATE KEY", text), path.name)


if __name__ == "__main__":
    unittest.main()
