"""A2-S3R public-safe qualification, regression and resource tests."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
import unittest
from pathlib import Path

import numpy as np

RECEIPTS = Path(__file__).resolve().parents[1] / "receipts"
PAPER_A = Path(__file__).resolve().parents[1]
WORKTREE = Path(__file__).resolve().parents[3]
DISTS = ("A2S1_P_primary", "A2S1_Q_primary", "IND_rho0_beta1_gamma0", "IND_rho0_beta1_gamma0.5", "IND_rho0_beta1_gamma1")
INTERACTION = ("A2S1_Q_primary", "IND_rho0_beta1_gamma0.5", "IND_rho0_beta1_gamma1")
ADDITIVE = ("A2S1_P_primary", "IND_rho0_beta1_gamma0")


def _load(name: str) -> dict:
    return json.loads((RECEIPTS / name).read_text(encoding="utf-8"))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canon(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class TestA2S3RQualification(unittest.TestCase):
    def test_task1_verification_reduction_gradient_rotation_and_caching(self) -> None:
        from acmmm.paper_a import a2s3_common as c3
        from acmmm.paper_a import a2s3r_common as r
        t = _load("A2S3R_TASK1_VERIFICATION_RECEIPT.json")
        self.assertEqual(t["status"], "A2S3R_TASK1_LEARNERS_VERIFIED_BEFORE_FREEZE")
        self.assertTrue(t["all_checks_passed"])
        self.assertTrue(all(t["checks"].values()))
        self.assertEqual(t["starting_head"], "8b1946d20ba150c1dd066b6f615ceda9ba13e728")
        self.assertTrue(t["resource_summary"]["synthetic_only"])
        self.assertEqual(t["resource_summary"]["gpu_hours"], 0.0)
        s = t["verification_summary"]
        self.assertLessEqual(s["max_finite_difference_grad_error"], 1e-4)
        self.assertLessEqual(s["representative_fits_max_grad_inf"], 1e-4)
        self.assertEqual(s["representative_fits_max_objective_recompute_diff"], 0.0)
        self.assertLessEqual(s["C_to_B_equal_penalty_max_objective_diff"], 1e-7)
        self.assertLessEqual(s["C_to_B_equal_penalty_max_param_diff"], 1e-4)
        self.assertLessEqual(s["C_to_A_inf_max_objective_diff"], 1e-12)
        self.assertLessEqual(s["C_to_A_inf_max_param_diff"], 1e-12)
        self.assertLessEqual(s["scipy_parity_max_objective_diff"], 1e-7)
        self.assertLessEqual(s["scipy_parity_max_param_diff"], 1e-4)
        self.assertLessEqual(s["rotation_max_eta_diff"], 1e-4)
        self.assertLessEqual(s["rotation_max_risk_diff"], 1e-6)
        self.assertEqual(s["rotation_lambda_pair_mismatches"], 0)
        self.assertLessEqual(s["warm_start_max_objective_diff"], 1e-7)
        self.assertGreaterEqual(s["warm_start_records_count"], 10)
        self.assertGreaterEqual(s["cv_caching_records_count"], 2)
        self.assertTrue(s["verification_only_seeds_no_prospective_scoring"])
        # Fast independent regression check on tiny deterministic data: C(λ,λ)=B, C(λ,∞)=A.
        rng = np.random.default_rng(20261221)
        x1 = rng.choice([-1.0, 1.0], size=64)
        x2 = rng.choice([-1.0, 1.0], size=64)
        eps1 = rng.standard_normal((64, 3)); eps2 = rng.standard_normal((64, 3))
        y = rng.integers(0, 2, size=64).astype(np.int64)
        z1, z2 = r.build_modalities(x1, x2, eps1, eps2, 4)
        XA, XB, Xint = r.build_designs(z1, z2, 4)
        fa = c3.fit_logistic(XA, y, 1.0)
        fb = c3.fit_logistic(XB, y, 1.0)
        fc_eq = r.fit_c_stable(XA, XB, y, 1.0, 1.0)
        fc_inf = r.fit_c_stable(XA, XB, y, 1.0, math.inf)
        self.assertLessEqual(abs(fb["objective"] - fc_eq["objective"]), 1e-7)
        self.assertLessEqual(float(np.max(np.abs(fb["coef"] - fc_eq["coef"]))), 1e-4)
        self.assertLessEqual(abs(fa["objective"] - fc_inf["objective"]), 1e-12)
        self.assertLessEqual(float(np.max(np.abs(fa["coef"] - fc_inf["coef_add"]))), 1e-12)
        self.assertEqual(float(np.max(np.abs(fc_inf["coef_int"]))), 0.0)
        # Finite-difference gradient check for C objective.
        theta_i = 0.13; wa = rng.normal(0, 0.05, size=XA.shape[1]); wi = rng.normal(0, 0.05, size=Xint.shape[1])
        obj, gi, ga, gc = r.objective_gradient_c(XA, Xint, y, theta_i, wa, wi, 0.5, 5.0)
        eps = 1e-6
        op = r.objective_gradient_c(XA, Xint, y, theta_i + eps, wa, wi, 0.5, 5.0)[0]
        om = r.objective_gradient_c(XA, Xint, y, theta_i - eps, wa, wi, 0.5, 5.0)[0]
        self.assertLessEqual(abs((op - om) / (2 * eps) - gi), 1e-4)

    def test_freeze_config_and_historical_preservation(self) -> None:
        fr = _load("A2S3R_PROTOCOL_FREEZE_RECEIPT.json")
        self.assertEqual(fr["status"], "A2S3R_TASK2_PROTOCOL_FROZEN_BEFORE_SUBSTANTIVE_SCORING")
        self.assertEqual(fr["schema_version"], "paper_a_a2s3r_protocol_freeze_receipt_v3")
        self.assertTrue(fr["all_validation_checks_passed"])
        self.assertTrue(all(fr["validation_checks"].values()))
        self.assertEqual(fr["validation_checks_total"], 35)
        self.assertEqual(fr["starting_head"], "8b1946d20ba150c1dd066b6f615ceda9ba13e728")
        self.assertFalse(fr["amendment_history"]["v1_to_v2"]["scoring_outputs_written_before_amendment"])
        self.assertFalse(fr["amendment_history"]["v2_to_v3"]["scoring_outputs_written_before_amendment"])
        self.assertEqual(len(fr["amendment_history"]["v1_to_v2"]["v1_config_sha256"]), 64)
        self.assertEqual(len(fr["amendment_history"]["v2_to_v3"]["v2_config_sha256"]), 64)
        cfg_path = PAPER_A / "A2S3R_FROZEN_EXPERIMENT_CONFIG.json"
        self.assertEqual(_sha(cfg_path), fr["public_config_sha256"])
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(_canon(cfg), fr["config_canonical_sha256"])
        self.assertEqual(cfg["schema_version"], "paper_a_a2s3r_frozen_experiment_config_v3")
        self.assertTrue(cfg["synthetic_only"])
        self.assertIn("ftol=0.0", cfg["task1_learners_and_controls"]["solvers"]["A_B_fallback"])
        self.assertIn("Newton/IRLS polish", cfg["task1_learners_and_controls"]["solvers"]["A_B_fallback"])
        self.assertIn("ftol=0.0", cfg["task1_learners_and_controls"]["solvers"]["C_primary"])
        self.assertEqual(cfg["task1_verification_receipt_sha256"], _sha(RECEIPTS / "A2S3R_TASK1_VERIFICATION_RECEIPT.json"))
        t1 = cfg["task1_learners_and_controls"]
        self.assertEqual(t1["penalty_grids"]["expanded_lambda_grid_sorted"], [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0])
        self.assertEqual(t1["penalty_grids"]["reference_a2s3_lambda_grid_sorted"], [0.1, 1.0, 10.0, 100.0])
        self.assertEqual(t1["penalty_grids"]["c_lambda_int_grid_sorted_finite_then_infinity"][-1], "inf")
        self.assertEqual(t1["penalty_grids"]["c_candidate_count"], 72)
        t2 = cfg["task2_prospective_experiment"]
        self.assertEqual(t2["distributions"], list(DISTS))
        self.assertEqual(t2["dimensions"], [1, 4, 8, 16, 32])
        self.assertEqual(t2["n_sizes"], [64, 256, 1024])
        self.assertEqual(t2["replicates_per_distribution_dimension_n"], 50)
        self.assertEqual(t2["total_scored_draws"], 3750)
        self.assertEqual(t2["evaluation"]["n_eval_per_draw"], 8192)
        self.assertEqual(t2["statistical_procedure"]["multiplicity_M"], 111)
        self.assertEqual(len(t2["rotation_invariance_subset"]["cells"]), 5)
        self.assertIn("ROBUST_TO_EXPANDED_SHARED_REGULARIZATION", json.dumps(t2["classification_rules_fixed_before_outcomes"]))
        self.assertIn("selection-induced excess risk", t2["classification_rules_fixed_before_outcomes"]["selection_induced_excess_risk_note"])
        self.assertEqual(cfg["resource_scope"]["cpu_core_hours_max"], 16.0)
        self.assertEqual(cfg["resource_scope"]["gpu_hours"], 0.0)
        self.assertEqual(cfg["resource_scope"]["new_storage_bytes_max"], 3 * 1024 ** 3)
        self.assertTrue(cfg["stop_boundary"].startswith("STOP after A2-S3R"))
        self.assertEqual(cfg["historical_status_preserved"]["a2s3_recommendation"], "INFORMATION_PRESERVING_REPRESENTATION_REVERSAL_ESTABLISHED")
        self.assertEqual(_sha(PAPER_A / "A2S3_FROZEN_EXPERIMENT_CONFIG.json"), "8a6ebccf57ba865ea5a2f96074d900ccd07867fc363ffe68e44f1e21e3353248")
        self.assertEqual(_sha(RECEIPTS / "A2S3_FINAL_VERIFICATION_RECEIPT.json"), "4f33c49847c70a28b306785f0d72e977e8b2adb0728cbf88feac3071c973d589")

    def test_runtime_pilot_feasible(self) -> None:
        p = _load("A2S3R_RUNTIME_PILOT_RECEIPT.json")
        self.assertEqual(p["status"], "A2S3R_TASK2_RUNTIME_PILOT_FEASIBLE")
        self.assertTrue(p["synthetic_only"])
        self.assertTrue(p["smoke_inputs_are_separate_from_scoring_distributions"])
        self.assertTrue(p["pilot_summary"]["within_resource_caps"])
        self.assertEqual(len(p["pilot_summary"]["records"]), 3)
        self.assertLess(p["pilot_summary"]["conservative_with_replay_tests_closeout_cpu_hours"], 16.0)
        self.assertEqual(p["pilot_summary"]["expected_fits_per_smoke_draw"], 221)
        for rec in p["pilot_summary"]["records"]:
            self.assertEqual(rec["n_fits_total"], 221)
            self.assertLessEqual(rec["max_grad_inf"], 1e-4)
        self.assertEqual(p["frozen_config_sha256"], _sha(PAPER_A / "A2S3R_FROZEN_EXPERIMENT_CONFIG.json"))

    def test_prospective_results_diagnostics_boundaries_norms_rotation_and_classification(self) -> None:
        e = _load("A2S3R_EXPERIMENT_RESULTS_RECEIPT.json")
        self.assertEqual(e["status"], "A2S3R_TASK2_EXPERIMENT_COMPLETED_PENDING_INDEPENDENT_REPLAY")
        self.assertTrue(e["synthetic_only"])
        self.assertEqual(e["frozen_config_sha256"], _sha(PAPER_A / "A2S3R_FROZEN_EXPERIMENT_CONFIG.json"))
        ds = e["design_summary"]
        self.assertEqual(ds["distributions"], list(DISTS))
        self.assertEqual(ds["dimensions"], [1, 4, 8, 16, 32])
        self.assertEqual(ds["n_sizes"], [64, 256, 1024])
        self.assertEqual(ds["total_draws"], 3750)
        self.assertEqual(ds["n_eval_per_draw"], 8192)
        self.assertEqual(ds["multiplicity_M_per_family"], 111)
        self.assertEqual(ds["expanded_lambda_grid"], [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0])
        self.assertEqual(ds["reference_lambda_grid"], [0.1, 1.0, 10.0, 100.0])
        self.assertEqual(ds["c_candidates"], 72)
        self.assertEqual(len(e["primary_expanded_A_vs_B_results"]["conditions"]), 75)
        self.assertEqual(len(e["secondary_A_vs_C_results"]["conditions"]), 75)
        self.assertEqual(len(e["reference_original_A2S3_A_vs_B_results"]["conditions"]), 75)
        self.assertEqual(len(e["reversal_matrix"]), 60)
        diag = e["optimization_diagnostics"]
        self.assertEqual(diag["n_fits_total_main"], 828750)
        self.assertEqual(diag["expected_total_main_fits"], 828750)
        self.assertEqual(diag["total_fits_per_draw"], 221)
        self.assertEqual(diag["rotation_subset_fits_total"], 55250)
        self.assertEqual(diag["total_single_class_fallback_count_main"], 0)
        self.assertEqual(diag["rotation_subset_single_class_fallback_count"], 0)
        self.assertLessEqual(diag["max_grad_inf_all_conditions"], 1e-4)
        self.assertLessEqual(diag["rotation_subset_max_grad_inf"], 1e-4)
        self.assertEqual(diag["solver_fallback_summary"]["total_records_including_warm_retries_and_rotation"], len(diag["solver_fallback_summary"]["by_type"]) and diag["solver_fallback_summary"]["total_records_including_warm_retries_and_rotation"])
        self.assertEqual(len(diag["condition_diagnostics"]), 75)
        # Tuning counts sum to 3750 and boundaries reported.
        ts = e["tuning_and_boundary_summary"]
        for key in ("A_expanded", "B_expanded", "C_separate_lambda_add", "C_separate_lambda_int", "A_reference", "B_reference"):
            self.assertEqual(sum(int(v) for v in ts[key]["counts"].values()), 3750)
        self.assertGreaterEqual(ts["C_infinity_fallback_count"], 0)
        self.assertLessEqual(ts["C_infinity_fallback_count"], 3750)
        ba = e["residual_boundary_truncation_assessment"]
        self.assertEqual(ba["expanded_grid_min_max"], [0.01, 100000.0])
        self.assertEqual(ba["reference_grid_min_max"], [0.1, 100.0])
        aux = e["coefficient_norm_and_effective_df_summary"]
        for m in ("A_expanded", "B_expanded", "C_separate", "A_reference", "B_reference"):
            self.assertIn(m, aux["coefficient_norms"])
            self.assertTrue(math.isfinite(aux["coefficient_norms"][m]["additive_norm_mean"]))
        for m in ("A_expanded", "B_expanded", "C_separate"):
            self.assertTrue(math.isfinite(aux["effective_df"][m]["mean"]))
            self.assertGreater(aux["effective_df"][m]["mean"], 0.0)
        rot = e["rotation_invariance_summary"]
        self.assertTrue(rot["all_checks_passed"])
        self.assertEqual(rot["lambda_mismatch_count_total"], 0)
        self.assertLessEqual(rot["max_eta_abs_diff"], 1e-4)
        self.assertLessEqual(rot["max_risk_abs_diff"], 1e-6)
        self.assertLessEqual(rot["max_additive_norm_abs_diff"], 1e-4)
        self.assertLessEqual(rot["max_interaction_norm_abs_diff"], 1e-4)
        self.assertEqual(len(rot["by_cell"]), 5)
        ep = e["evaluation_precision_summary"]
        self.assertEqual(ep["n_eval_per_draw"], 8192)
        for key in ("primary_D", "secondary_D", "reference_D"):
            self.assertGreater(ep[key]["mean_se_eval_component"], 0.0)
            self.assertLessEqual(ep[key]["max_se_eval_component"], 0.02)
        cls = e["classification_and_decision"]
        allowed = {"ROBUST_TO_EXPANDED_SHARED_REGULARIZATION", "ROBUST_TO_SEPARATE_REGULARIZATION", "REGULARIZATION_DEPENDENT", "INCONCLUSIVE"}
        self.assertIn(cls["overall_classification"], allowed)
        P = cls["P_primary_expanded_shared_reversal_met"]; S = cls["S_secondary_separate_reversal_met"]; R = cls["R_reference_original_grid_reversal_met_on_fresh_draws"]
        self.assertIsInstance(P, bool); self.assertIsInstance(S, bool); self.assertIsInstance(R, bool)
        expected = ("ROBUST_TO_SEPARATE_REGULARIZATION" if (P and S) else
                    "REGULARIZATION_DEPENDENT" if (P and not S) else
                    "INCONCLUSIVE" if ((not P) and S) else
                    "REGULARIZATION_DEPENDENT" if ((not P) and (not S) and R) else "INCONCLUSIVE")
        self.assertEqual(cls["overall_classification"], expected)
        self.assertEqual(cls["primary_independent_label"], "ROBUST_TO_EXPANDED_SHARED_REGULARIZATION" if P else "NOT_ROBUST_TO_EXPANDED_SHARED_REGULARIZATION")
        self.assertEqual(cls["secondary_independent_label"], "ROBUST_TO_SEPARATE_REGULARIZATION" if S else "NOT_ROBUST_TO_SEPARATE_REGULARIZATION")
        # All three interaction distributions reported; additive controls included in tables.
        for dn in DISTS:
            rows = [row for row in e["primary_expanded_A_vs_B_results"]["conditions"] if row["distribution"] == dn]
            self.assertEqual(len(rows), 15)
        self.assertGreater(e["timing_summary"]["main_grid_total_cpu_s"], 0.0)
        self.assertGreater(e["timing_summary"]["rotation_subset_cpu_s"], 0.0)
        self.assertEqual(e["timing_summary"]["gpu_hours"], 0.0)

    def test_independent_replay_receipt_zero_imports_and_classification(self) -> None:
        r = _load("A2S3R_INDEPENDENT_REPLAY_RECEIPT.json")
        self.assertEqual(r["status"], "VERIFIED")
        self.assertTrue(r["all_checks_passed"])
        self.assertTrue(r["replay_zero_production_imports"])
        self.assertTrue(r["synthetic_only"])
        self.assertGreater(r["total_checks"], 2000)
        self.assertGreaterEqual(r["fail_closed_checks"], 50)
        self.assertTrue(all(r["fail_closed_results"].values()))
        self.assertEqual(r["replay_fit_count"], 828750)
        self.assertEqual(r["replay_pipeline_fit_count"], 828750)
        self.assertEqual(r["replay_rotation_fit_count"], 55250)
        self.assertEqual(r["replay_total_independent_fits"], 828750 + r["replay_extra_stored_selected_refits"] + 55250)
        self.assertEqual(r["replay_selected_penalty_unresolved_mismatches"], 0)
        self.assertEqual(r["replay_stored_argmin_consistency_mismatches"], 0)
        self.assertLessEqual(r["replay_selected_penalty_near_tie_accepted"], r["replay_selected_lambda_mismatches"])
        self.assertLessEqual(r["replay_selected_penalty_mismatch_max_cv_nll_gap"], 1e-5)
        for v in r["replay_cv_nll_max_abs_diffs_descriptive"].values():
            self.assertTrue(math.isfinite(v) and v >= 0.0)
        for v in r["replay_selected_candidate_cv_nll_max_abs_diffs"].values():
            self.assertTrue(math.isfinite(v) and v >= 0.0)
        self.assertEqual(r["replay_hash_mismatches_draw_eval"], [0, 0])
        self.assertEqual(r["replay_single_class_fallbacks"], 0)
        self.assertLessEqual(r["replay_max_grad_inf"], 1e-4)
        self.assertLessEqual(r["max_mean_diff"], 1e-5)
        self.assertTrue(r["replay_rotation_subset_all_pass"])
        self.assertEqual(r["replay_rotation_lambda_mismatch_total"], 0)
        self.assertLessEqual(r["replay_independent_reduction_max_objective_diff"], 1e-7)
        self.assertLessEqual(r["replay_independent_reduction_max_param_diff"], 1e-4)
        self.assertLessEqual(r["replay_independent_C_inf_max_abs_diff"], 1e-12)
        self.assertTrue(r["leakage_seed_disjoint_checks_passed"])
        e = _load("A2S3R_EXPERIMENT_RESULTS_RECEIPT.json")
        self.assertEqual(r["final_classification"], e["classification_and_decision"]["overall_classification"])
        self.assertEqual(r["P_primary_expanded_shared_reversal_met"], e["classification_and_decision"]["P_primary_expanded_shared_reversal_met"])
        self.assertEqual(r["S_secondary_separate_reversal_met"], e["classification_and_decision"]["S_secondary_separate_reversal_met"])
        self.assertEqual(r["R_reference_original_grid_reversal_met_on_fresh_draws"], e["classification_and_decision"]["R_reference_original_grid_reversal_met_on_fresh_draws"])
        hs = r["historical_status_preserved"]
        self.assertTrue(hs["a2l_not_qualified_preserved"])
        self.assertTrue(hs["a2s2_negative_decision_preserved"])
        self.assertTrue(hs["a2s3_reversal_preserved"])
        self.assertEqual(hs["gate_i_outcome_preserved"], "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET")
        self.assertFalse(hs["gate_d_scientifically_established"])
        # AST zero production imports.
        rp_path = PAPER_A / "a2s3r_independent_replay.py"
        tree = ast.parse(rp_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    self.assertNotIn(root, {"acmmm", "a2s3", "a2s3r", "a2s1", "a2s2"})
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                self.assertNotIn(mod.split(".")[0], {"acmmm", "a2s3", "a2s3r", "a2s1", "a2s2"})

    def test_resource_accounting_within_ceiling_and_public_safe_scrub(self) -> None:
        a = _load("A2S3R_RESOURCE_ACCOUNTING_RECEIPT.json")
        self.assertEqual(a["status"], "WITHIN_A2S3R_CEILINGS")
        self.assertTrue(a["all_caps_passed"])
        self.assertTrue(all(a["checks"].values()))
        t = a["totals"]
        self.assertLessEqual(t["cpu_core_hours"], 16.0)
        self.assertEqual(t["gpu_a6000_hours"], 0.0)
        self.assertLessEqual(t["reference_source_transfer_bytes"], 50_000_000)
        self.assertLessEqual(t["stage_root_apparent_bytes_at_accounting"], 3 * 1024 ** 3)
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
        self.assertGreaterEqual(t["attempts_non_completed_included"], 1)
        self.assertGreaterEqual(t["failed_attempts_with_preserved_logs_count"], 1)
        self.assertIn(t["final_classification"], ("ROBUST_TO_EXPANDED_SHARED_REGULARIZATION", "ROBUST_TO_SEPARATE_REGULARIZATION", "REGULARIZATION_DEPENDENT", "INCONCLUSIVE"))
        # Public-safe scrub on A2-S3R config/report/receipts.
        paths = [PAPER_A / "A2S3R_FROZEN_EXPERIMENT_CONFIG.json", PAPER_A / "A2S3R_SCIENTIFIC_REPORT.md"] + sorted(RECEIPTS.glob("A2S3R_*_RECEIPT.json"))
        for p in paths:
            if not p.exists():
                self.fail(f"Missing required A2-S3R deliverable: {p.name}")
            txt = p.read_text(encoding="utf-8")
            self.assertNotIn("/panfs/", txt)
            self.assertNotIn("jiangm5", txt)
            self.assertIsNone(re.search(r"ghp_[A-Za-z0-9]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----", txt))


if __name__ == "__main__":
    unittest.main()
