"""A2-P public-safe receipt, certificate, PID sensitivity, audit/protocol and replay tests."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import unittest
from pathlib import Path

import numpy as np

RECEIPTS = Path(__file__).resolve().parents[1] / "receipts"
PAPER_A = Path(__file__).resolve().parents[1]
WORKTREE = Path(__file__).resolve().parents[3]


def _load(name: str) -> dict:
    return json.loads((RECEIPTS / name).read_text(encoding="utf-8"))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestA2PQualification(unittest.TestCase):
    def test_pre_score_freeze_amendments_and_historical_preservation(self) -> None:
        f = _load("A2P_PRE_SCORE_FREEZE_RECEIPT.json")
        self.assertEqual(f["status"], "A2P_PRE_SCORE_PROTOCOL_FROZEN_VERIFIED")
        self.assertTrue(f["all_pre_score_checks_passed"])
        self.assertTrue(f["no_synthetic_or_certificate_execution_before_freeze"])
        self.assertEqual(f["base_head"], "29d0e02725df66b408259e4cc9354e5265787c4c")
        c = f["frozen_contract"]
        self.assertEqual(hashlib.sha256(json.dumps(c, sort_keys=True, separators=(",", ":")).encode()).hexdigest(), f["frozen_contract_sha256"])
        self.assertEqual(c["resource_caps"]["cpu_core_hours"], 8.0)
        self.assertEqual(c["resource_caps"]["gpu_a6000_hours"], 0.0)
        self.assertEqual(c["resource_caps"]["additional_storage_bytes"], 1024 ** 3)
        for key in ("P1_additive_certificate_protocol", "P2_pid_sensitivity_protocol", "verification_requirements"):
            self.assertIn(key, c)
        self.assertEqual(c["P1_additive_certificate_protocol"]["synthetic_fixtures"]["XOR"], "deterministic p1 in {0,1}; expected INFEASIBLE_FARKAS")
        self.assertTrue(c["P1_additive_certificate_protocol"]["no_population_probability_inference"])
        self.assertEqual(c["P2_pid_sensitivity_protocol"]["synthetic_latent_population"]["E1_E2"], "iid Bernoulli(epsilon=0.125)")
        self.assertIn("123 official PID runs", c["P2_pid_sensitivity_protocol"]["historical_preservation_no_real_data"])
        v2 = _load("A2P_PRE_SCORE_FREEZE_AMENDMENT_V2_RECEIPT.json")
        v3 = _load("A2P_PRE_SCORE_FREEZE_AMENDMENT_V3_RECEIPT.json")
        self.assertEqual(v2["amends_v1_public_receipt_sha256"], _sha(RECEIPTS / "A2P_PRE_SCORE_FREEZE_RECEIPT.json"))
        self.assertEqual(v3["amends_v2_public_receipt_sha256"], _sha(RECEIPTS / "A2P_PRE_SCORE_FREEZE_AMENDMENT_V2_RECEIPT.json"))
        self.assertTrue(v3["no_formal_private_results_exist_at_amendment"])
        for rel, exp in v3["code_hashes_at_freeze_v3"].items():
            self.assertEqual(_sha(WORKTREE / rel), exp, rel)
        # Historical E1B/E1C preserved hashes and outcomes.
        self.assertEqual(_sha(RECEIPTS / "A1E1C_FINAL_VERIFICATION_RECEIPT.json"), "a66f164d1682b6cbabe36c2a2a02f5b245d1f15bd1eb43ff01faf19654e0872c")
        self.assertEqual(_sha(RECEIPTS / "A1E1C_LSMI_INFORMATION_RECEIPT.json"), "8b9d7b989b91a45e05ff9f46b8feca488c4270cd2e167bdc5a74f774b913778e")
        final = _load("A1E1C_FINAL_VERIFICATION_RECEIPT.json")
        self.assertFalse(final["verification_summary"]["gate_d_scientifically_established"])
        self.assertEqual(final["verification_summary"]["gate_i_outcome_preserved"], "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET")

    def test_p1_additive_certificate_receipt_and_independent_margins(self) -> None:
        r = _load("A2P_ADDITIVE_CERTIFICATE_RECEIPT.json")
        self.assertEqual(r["status"], "A2P_ADDITIVE_CERTIFICATE_COMPLETED")
        self.assertTrue(r["no_population_probability_inference"])
        self.assertTrue(r["observed_support_separated_from_unoccupied"])
        self.assertTrue(r["c2_cell_summary_crosscheck_ok"])
        cm = r["construction_metadata"]
        self.assertTrue(cm["all_roles_deterministic_violations_zero"])
        for role in ("source_train", "source_select", "source_assess", "development_assess"):
            rr = cm["roles"][role]
            self.assertEqual(rr["deterministic_map_violations"], 0)
            self.assertEqual(rr["occupied_cells"], 19)
            self.assertEqual(rr["unoccupied_cells"], 17)
            self.assertEqual(rr["occupied_triples"], 19)
            self.assertEqual(rr["total_nominal_cells"], 36)
            cert = r["role_observed_certificates"][role]
            self.assertEqual(cert["status"], "FEASIBLE_PRIMAL")
            b = np.asarray(cert["primal"]["b"], dtype=float)
            U = np.asarray(cert["primal"]["U"], dtype=float)
            V = np.asarray(cert["primal"]["V"], dtype=float)
            margins = []
            for x1, x2, y in cert["cells"]:
                logits = b + U[x1] + V[x2]
                for k in range(cert["n_classes"]):
                    if k != y:
                        margins.append(float(logits[y] - logits[k]))
            self.assertGreaterEqual(min(margins), 1.0 - 1e-8)
            self.assertLessEqual(cert["primal"]["min_constraint_margin_from_linear_system"], 1.0 + 1e-6)
        self.assertEqual(r["union_observed_certificate"]["status"], "FEASIBLE_PRIMAL")
        self.assertEqual(r["nominal_full36_certificate"]["status"], "FEASIBLE_PRIMAL")
        syn = r["synthetic_fixtures"]
        self.assertEqual(syn["OR"]["status"], "FEASIBLE_PRIMAL")
        self.assertEqual(syn["AND"]["status"], "FEASIBLE_PRIMAL")
        self.assertEqual(syn["XOR"]["status"], "INFEASIBLE_FARKAS")
        lam = np.asarray(syn["XOR"]["farkas"]["lambda"], dtype=float)
        self.assertTrue(np.all(lam >= -1e-12))
        self.assertAlmostEqual(float(lam.sum()), 1.0, places=12)
        self.assertLessEqual(syn["XOR"]["farkas"]["max_abs_AT_lambda"], 1e-9)
        self.assertTrue(syn["XOR"]["farkas"]["proves_no_additive_unit_margin_solution"])
        self.assertEqual(syn["NOISY_XOR_0P1"]["status"], "NOT_APPLICABLE_STOCHASTIC")
        self.assertTrue(all(0.0 < v < 1.0 for row in syn["NOISY_XOR_0P1"]["p1"] for v in row))
        add = syn["ADDITIVE_LOGIT_SYNERGY_BETA4"]
        self.assertEqual(add["status"], "ADDITIVE_LOG_ODDS_IDENTITY_CERTIFIED")
        self.assertTrue(add["additive_log_odds_certificate"]["certified"])
        self.assertLessEqual(add["additive_log_odds_certificate"]["max_abs_residual"], 1e-12)
        mc = syn["ADDITIVE_MULTICLASS_SLOPE4"]
        self.assertEqual(mc["status"], "FEASIBLE_PRIMAL")
        self.assertTrue(mc["fixed_witness_primal"]["all_constraints_ge_1"])
        self.assertGreaterEqual(mc["fixed_witness_primal"]["min_margin"], 1.0)
        for key in ("role_observed_certificates", "union_observed_certificate", "nominal_full36_certificate"):
            if key == "role_observed_certificates":
                for role in r[key].values():
                    ex = role["primal"].get("exact_rational_verification", {})
                    if ex.get("exact"):
                        self.assertEqual(len(ex["coefficients"]), role["n_variables"])
            else:
                ex = r[key]["primal"].get("exact_rational_verification", {})
                if ex.get("exact"):
                    self.assertEqual(len(ex["coefficients"]), r[key]["n_variables"])
        self.assertEqual(len(r["private_results_sha256"]), 64)
        self.assertEqual(r["gpu_hours"], 0.0)

    def test_p2_exact_populations_controls_and_negative_preservation(self) -> None:
        r = _load("A2P_PID_SENSITIVITY_RECEIPT.json")
        self.assertEqual(r["status"], "A2P_SYNTHETIC_PID_SENSITIVITY_COMPLETED")
        self.assertTrue(r["no_real_data_used"])
        self.assertTrue(r["no_discretization_tuning_on_predictive_outcomes"])
        self.assertTrue(r["historical_e1c_estimates_preserved"])
        self.assertEqual(r["protocol"]["sample_sizes"], [64, 256, 1024])
        self.assertEqual(r["protocol"]["seeds"], [0, 1, 2, 3, 4])
        self.assertEqual(r["protocol"]["populations"], ["fine_4x4", "coarse_mapA_2x2", "coarse_mapAprime_2x2"])
        self.assertEqual(r["protocol"]["cluster_sizes"], [256, 1024])
        self.assertEqual(r["protocol"]["cluster_init_seeds"], [0, 1, 2, 3, 4])
        self.assertEqual(len(r["all_run_results"]), 123)
        self.assertEqual(len(r["controls"]), 5)
        self.assertTrue(r["control_reference_comparison"]["all_control_reference_checks_ok"])
        self.assertTrue(r["control_reference_comparison"]["a1q_product_conditional_preserved_not_equated"])
        exact = r["exact_population_results"]
        self.assertAlmostEqual(exact["fine_4x4"]["components"]["S_nats"], float(np.log(2.0)), places=6)
        self.assertAlmostEqual(exact["coarse_mapA_2x2"]["components"]["S_nats"], float(np.log(2.0)), places=6)
        self.assertLess(exact["coarse_mapAprime_2x2"]["components"]["S_nats"], 0.5)
        # Exact populations sum to 1 and match analytic latent semantics.
        fine = np.asarray(r["populations_exact_definition"]["fine_4x4"], dtype=float)
        self.assertEqual(fine.shape, (4, 4, 2))
        self.assertAlmostEqual(float(fine.sum()), 1.0, places=15)
        self.assertTrue(np.all(fine >= 0.0))
        # Discretization change matrix exact differences.
        dc = r["discretization_induced_changes"]
        for key in ("coarse_mapA_2x2__minus__fine_4x4", "coarse_mapAprime_2x2__minus__fine_4x4", "coarse_mapAprime_2x2__minus__coarse_mapA_2x2"):
            self.assertIn(key, dc)
            a, b = key.split("__minus__")
            self.assertAlmostEqual(dc[key]["S_nats"], exact[a]["components"]["S_nats"] - exact[b]["components"]["S_nats"], places=12)
        ss = r["solver_error_summary"]
        self.assertEqual(ss["n_runs"], 123)
        self.assertLessEqual(ss["max_abs_ecos_minus_clarabel_component_or_objective_diff_nats"], 1e-4)
        self.assertLessEqual(ss["max_constraint_residual"], 1e-5)
        self.assertLessEqual(ss["max_component_identity_error_nats"], 1e-5)
        self.assertTrue(ss["negative_components_preserved"])
        self.assertFalse(ss["scs_invoked"])
        # E1C negative-component result remains in preserved E1C receipt and P2 does not alter it.
        e1c = _load("A1E1C_LSMI_INFORMATION_RECEIPT.json")
        self.assertTrue(e1c["negative_components_preserved"])
        self.assertEqual(e1c["blocker"], None)
        for role in ("source_select", "source_assess", "development_assess"):
            u1 = e1c["real_data_aggregate_by_role"][role]["U1"]
            u2 = e1c["real_data_aggregate_by_role"][role]["U2"]
            self.assertEqual(u1["n_negative_seeds"], 5)
            self.assertEqual(u2["n_negative_seeds"], 5)

    def test_p2_finite_sample_and_clustering_variability(self) -> None:
        r = _load("A2P_PID_SENSITIVITY_RECEIPT.json")
        fs = r["finite_sample_stats"]
        for pop in ("fine_4x4", "coarse_mapA_2x2", "coarse_mapAprime_2x2"):
            for n in ("64", "256", "1024"):
                rec = fs[pop][n]
                self.assertEqual(rec["N"], int(n))
                self.assertEqual(rec["seeds"], [0, 1, 2, 3, 4])
                for comp in ("R_nats", "U_cond_id_0_nats", "U_cond_id_1_nats", "S_nats", "I_P_X1X2_Y_nats"):
                    st = rec["component_stats"][comp]
                    self.assertEqual(len(st["per_seed"]), 5)
                    self.assertAlmostEqual(st["mean_estimate"], float(np.mean(st["per_seed"])), places=12)
                    self.assertAlmostEqual(st["mean_bias"], float(np.mean(st["errors"])), places=12)
                    self.assertAlmostEqual(st["mae"], float(np.mean(np.abs(st["errors"]))), places=12)
                    self.assertAlmostEqual(st["rmse"], float(np.sqrt(np.mean(np.square(st["errors"])))), places=12)
                    self.assertEqual(st["n_negative"], sum(1 for v in st["per_seed"] if v < 0.0))
                    self.assertEqual(st["n_positive"], sum(1 for v in st["per_seed"] if v > 0.0))
        cl = r["clustering_results"]
        for n in ("256", "1024"):
            stats = cl[n]["stats"]
            self.assertEqual(stats["N"], int(n))
            self.assertEqual(stats["n_sample_seeds"], 5)
            self.assertEqual(stats["n_init_seeds"], 5)
            self.assertEqual(len(stats["S_nats_all"]), 25)
            self.assertAlmostEqual(stats["S_mean_all"], float(np.mean(stats["S_nats_all"])), places=12)
            self.assertAlmostEqual(stats["S_std_all"], float(np.std(stats["S_nats_all"])), places=12)
            self.assertGreaterEqual(stats["within_sample_seed_S_sd_across_init_seeds"][0], 0.0)
            self.assertIn("known_state_S_means", stats)
            self.assertTrue(stats["all_cluster_converged"])
            for sample in cl[n]["per_sample_seed"]:
                self.assertEqual(len(sample["init_seed_results"]), 5)
                for rec in sample["init_seed_results"]:
                    self.assertIn(r["all_run_results"][rec["context"]]["accepted_solver"], ("ECOS", "CLARABEL"))
                    self.assertAlmostEqual(rec["S_nats"], rec["components"]["S_nats"], places=12)

    def test_p3_lsmi_fidelity_generalization_audit_and_future_protocol(self) -> None:
        r = _load("A2P_LSMI_AUDIT_RECEIPT.json")
        self.assertEqual(r["status"], "A2P_LSMI_FIDELITY_GENERALIZATION_AUDIT_COMPLETED")
        self.assertTrue(r["no_real_data_lsmi_refit_performed"])
        self.assertIn("OFFICIAL_IMPLEMENTATION_FAITHFUL", r["evidence_classification"])
        self.assertIn("NOT_ADAPTER_DEFECTS", r["evidence_classification"])
        self.assertTrue(all(r["official_source_static_checks"].values()))
        self.assertTrue(all(r["e1c_adapter_checks"].values()))
        self.assertEqual(r["e1c_controls_reference_comparison"]["max_abs_diff_vs_e0_reference"], 0.0)
        self.assertTrue(r["e1c_controls_reference_comparison"]["all_control_reference_checks_ok"])
        self.assertTrue(r["e1c_units_probe"]["natural_log_nats_verified"])
        self.assertIsNone(r["e1c_blocker"])
        for role in ("source_select", "source_assess", "development_assess"):
            agg = r["e1c_role_component_summary"][role]
            self.assertEqual(agg["U1"]["n_negative_seeds"], 5)
            self.assertEqual(agg["U2"]["n_negative_seeds"], 5)
            self.assertLess(abs(agg["S"]["mean_nats"]), 1e-12)
        self.assertGreater(r["e1c_role_component_summary"]["source_train"]["S"]["mean_nats"], 0.3)
        for row in r["e1c_convergence_summary"]["per_seed"]:
            self.assertTrue(row["state_unchanged_across_all_role_evaluations"])
            self.assertLess(row["final_source_train_ce_uni1_uni2_joint"]["joint"], 0.005)
            self.assertGreater(row["final_source_select_ce_uni1_uni2_joint"]["joint"], 4.5)
            self.assertTrue(row["discriminator_ce_convergence_ok"])
            self.assertTrue(row["entropy_loss_convergence_ok"])
        fp = r["future_qualification_protocol"]
        self.assertEqual(fp["status"], "PROPOSED_NOT_EXECUTED_PENDING_EXPLICIT_APPROVAL")
        grid = fp["proposed_bounded_grid"]
        self.assertEqual(grid["representation_dimension"]["values"], [32, 128, 512])
        self.assertEqual(grid["discriminator_capacity"]["values"], [16, 64])
        self.assertEqual(grid["regularization"]["values"], [0.0, 0.01])
        self.assertEqual(grid["frozen_seeds"], [0, 1, 2])
        self.assertEqual(grid["total_source_train_fits_bound"], 36)
        self.assertIn("source_select only", fp["roles_and_selection_semantics"]["checkpoint_and_hyperparameter_selection"])
        self.assertIn("no real-data LSMI refitting in A2-P", fp["non_goals"])
        self.assertRegex(fp["predeclared_qualification_criteria_for_future_run"]["discriminator_ce_generalization"], "ln\\(n_classes\\)\\+0\\.10")

    def test_p4_prospective_decision_protocol(self) -> None:
        r = _load("A2P_PROSPECTIVE_DECISION_PROTOCOL_RECEIPT.json")
        self.assertEqual(r["status"], "PROSPECTIVE_DECISION_PROTOCOL_PROPOSAL_FROZEN_NOT_EXECUTED")
        self.assertTrue(all(r["validation_checks"].values()))
        self.assertTrue(r["no_confirmation_data_read_or_unsealed"])
        p = r["protocol"]
        self.assertEqual(hashlib.sha256(json.dumps(p, sort_keys=True, separators=(",", ":")).encode()).hexdigest(), r["protocol_canonical_sha256"])
        rules = p["selection_rules"]["rules"]
        self.assertEqual(set(rules), {"SEL_PID", "SEL_LSMI", "SEL_EMAP", "SEL_CAL_UTIL"})
        self.assertEqual(rules["SEL_PID"]["direction"], "maximize")
        self.assertEqual(rules["SEL_CAL_UTIL"]["direction"], "minimize")
        self.assertEqual(p["scope_and_confirmands"]["crema_d_irony"]["excluded_exposed_roles"], ["source_assess", "development_assess"])
        self.assertTrue(p["scope_and_confirmands"]["crema_d_irony"]["exposed_roles_must_never_be_prospective_confirmation"])
        self.assertIn("sealed confirmation_assess", p["scope_and_confirmands"]["crema_d_irony"]["allowed_confirmation_role"])
        self.assertIn("source_assess and development_assess", p["independent_confirmation_requirements"]["crema_d_no_exposed_confirmation_reuse"])
        self.assertEqual(p["diagnostic_thresholds"]["positive_support_threshold_nats"], 0.005)
        self.assertEqual(p["diagnostic_thresholds"]["recommended_rule_success_thresholds"]["mean_confirmation_regret_max_nats"], 0.02)
        self.assertEqual(p["diagnostic_thresholds"]["recommended_rule_success_thresholds"]["group_bootstrap_95pct_ci_upper_regret_max_nats"], 0.05)
        self.assertEqual(len(p["eligible_candidates"]["primary_fusion_pool"]), 6)
        self.assertIn("Regret_rule", p["selection_regret_and_primary_evaluation"]["selection_regret_nats"])
        self.assertIn("cpu_core_hours", p["resource_costs"]["accounting_fields_per_rule_and_candidate"])
        self.assertEqual(p["resource_costs"]["proposed_future_confirmation_caps_requiring_separate_approval"]["new_pretrained_downloads"], 0)
        self.assertGreaterEqual(len(p["positive_and_negative_controls"]["positive_controls"]), 3)
        self.assertGreaterEqual(len(p["positive_and_negative_controls"]["negative_controls"]), 4)
        self.assertIn("single_confirmatory_pass", p["independent_confirmation_requirements"])

    def test_p5_second_benchmark_audit_and_hateful_memes_proposal(self) -> None:
        r = _load("A2P_SECOND_BENCHMARK_AUDIT_RECEIPT.json")
        self.assertEqual(r["status"], "A2P_SECOND_BENCHMARK_METADATA_PROPOSAL_COMPLETED_BLOCKED_ACCESS_ROUTE")
        self.assertTrue(all(r["validation_checks"].values()))
        self.assertTrue(r["no_payload_or_checkpoint_downloaded"])
        self.assertTrue(r["no_confirmation_access"])
        self.assertTrue(all(r["official_hm_source_static_checks"].values()))
        self.assertTrue(all(r["hm_adapter_static_checks"].values()))
        p = r["proposal"]
        self.assertEqual(hashlib.sha256(json.dumps(p, sort_keys=True, separators=(",", ":")).encode()).hexdigest(), r["proposal_canonical_sha256"])
        self.assertEqual(p["dataset"]["access_status"], "BLOCKED_ACCESS_ROUTE_METADATA_ONLY")
        self.assertIn("DrivenData", p["dataset"]["access_route"])
        self.assertIn("Dataset License Agreement", p["dataset"]["access_route"])
        self.assertEqual(p["provenance_and_img_clean"]["primary_required_image_subdir"], "img_clean")
        self.assertIn("img_clean", p["provenance_and_img_clean"]["resolution"])
        self.assertNotIn("test_unseen", p["provenance_and_img_clean"]["labelled_splits"])
        self.assertIn("never enter", p["provenance_and_img_clean"]["test_unseen_rule"])
        enc = p["official_encoder_and_model_requirements"]
        self.assertEqual(enc["vision_encoder"]["checkpoint"], "openai/clip-vit-base-patch16")
        self.assertEqual(enc["text_encoder"]["checkpoint"], "microsoft/deberta-v3-base")
        self.assertEqual(enc["vision_encoder"]["native_dim"], 768)
        self.assertEqual(enc["text_encoder"]["native_dim"], 768)
        self.assertEqual(enc["official_tier"].split(",")[0], "small_tf_deberta (FusionIBModel_Mask")
        self.assertIn("img_clean", enc["documented_deviation_from_phase_a"])
        self.assertEqual(enc["feature_cache"]["defaults"]["max_text_length"], 64)
        rc = p["resource_estimates_and_proposed_future_caps"]
        self.assertEqual(rc["a2p_actual_payload_checkpoint_download_bytes"], 0)
        self.assertEqual(rc["a2p_actual_gpu_hours"], 0.0)
        self.assertGreater(rc["estimated_feature_cache_bytes_per_example_approx"], 0)
        self.assertIn("exact_acquisition_proposal_sequence", p)
        self.assertGreaterEqual(len(p["exact_acquisition_proposal_sequence"]), 7)
        self.assertIn("block", " ".join(p["risks_and_blockers"]).lower())

    def test_independent_replay_and_zero_production_imports(self) -> None:
        r = _load("A2P_INDEPENDENT_REPLAY_RECEIPT.json")
        self.assertEqual(r["status"], "VERIFIED")
        self.assertTrue(r["all_checks_passed"])
        self.assertTrue(r["replay_zero_production_imports"])
        self.assertGreater(r["total_checks"], 5000)
        self.assertGreater(r["numeric_checks"], 2000)
        self.assertGreater(r["provenance_checks"], 2000)
        self.assertGreaterEqual(r["fail_closed_checks"], 8)
        self.assertTrue(all(r["fail_closed_results"].values()))
        for key in ("provenance", "P1_additive_certificate", "P2_pid_sensitivity", "P3_lsmi_audit", "P4_prospective_protocol", "P5_second_benchmark_audit"):
            self.assertEqual(r["results"][key]["status"], "VERIFIED", key)
        self.assertEqual(r["results"]["P1_additive_certificate"]["all_rows_checked"], 4920)
        self.assertEqual(r["results"]["P1_additive_certificate"]["deterministic_map_violations"], 0)
        self.assertEqual(r["results"]["P2_pid_sensitivity"]["n_runs"], 123)
        self.assertEqual(r["results"]["provenance"]["historical_preserved"], True)
        replay_path = PAPER_A / "a2p_independent_replay.py"
        tree = ast.parse(replay_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(alias.name == "acmmm" or alias.name.startswith("acmmm.") or alias.name.startswith("a2p_"))
            elif isinstance(node, ast.ImportFrom):
                self.assertFalse((node.module or "") == "acmmm" or (node.module or "").startswith("acmmm.") or (node.module or "").startswith("a2p_"))
        # Fail-closed helpers from replay.
        from acmmm.paper_a import a2p_independent_replay as replay
        self.assertTrue(replay.imports_are_clean(["numpy", "scipy", "json"]))
        self.assertFalse(replay.imports_are_clean(["acmmm", "numpy"]))
        self.assertFalse(replay.imports_are_clean(replay.ast_import_guard("import acmmm.paper_a.a2p_common\n")))
        self.assertFalse(replay.verify_protocol_core({}))
        p5 = _load("A2P_SECOND_BENCHMARK_AUDIT_RECEIPT.json")
        bad_p5 = json.loads(json.dumps(p5["proposal"]))
        bad_p5["provenance_and_img_clean"]["primary_required_image_subdir"] = "img"
        self.assertFalse(replay.verify_hm_proposal_core(bad_p5))
        with self.assertRaises(AssertionError):
            replay.independent_components(np.ones((2, 2, 2)) / 8.0, np.full((2, 2, 2), -1.0))

    def test_resource_accounting_public_safe_scrub_and_closeout(self) -> None:
        a = _load("A2P_RESOURCE_ACCOUNTING_RECEIPT.json")
        self.assertEqual(a["status"], "WITHIN_A2P_CEILINGS")
        self.assertTrue(a["all_caps_passed"])
        self.assertTrue(all(a["checks"].values()))
        self.assertLessEqual(a["totals"]["cpu_core_hours"], 8.0)
        self.assertEqual(a["totals"]["gpu_a6000_hours"], 0.0)
        self.assertLessEqual(a["totals"]["stage_root_apparent_bytes_at_accounting"], 1024 ** 3)
        self.assertEqual(a["totals"]["new_dataset_download_bytes"], 0)
        self.assertEqual(a["totals"]["new_checkpoint_download_bytes"], 0)
        self.assertEqual(a["totals"]["new_backbone_training_gpu_hours"], 0.0)
        self.assertEqual(a["totals"]["confirmation_access_bytes"], 0)
        self.assertEqual(a["totals"]["new_package_installs"], 0)
        self.assertEqual(a["totals"]["attempts_count"], len(a["attempts"]))
        self.assertGreaterEqual(a["totals"]["attempts_non_completed_included"], 1)
        self.assertEqual(a["totals"]["authorized_a2p_synthetic_pid_runs"], {"controls": 5, "exact_population": 3, "finite_sample": 45, "clustering_known_and_kmeans": 70})
        self.assertTrue(a["totals"]["synthetic_pid_runs_within_scope"])
        self.assertFalse(a["totals"]["real_data_a2_execution_or_scoring_performed"])
        self.assertFalse(a["totals"]["real_data_lsmi_refit_performed"])
        self.assertFalse(a["totals"]["backbone_training_performed"])
        self.assertFalse(a["totals"]["confirmation_access_performed"])
        # Public-safe scrub: no participant/clip IDs or private array fields in A2P public receipts.
        clip_pat = re.compile(r"\b1\d{3}_[A-Z]{3}_[A-Z]{3}_[A-Z]{2}\b")
        for path in RECEIPTS.glob("A2P_*_RECEIPT.json"):
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(clip_pat.search(text), f"clip-like ID leaked in {path.name}")
            for forbidden in ("row_mapping_private", "subset_indices", "pointwise_private", "P_active", "Q_active", "counts_private", "speakers_private"):
                self.assertNotIn(forbidden, text, f"private field {forbidden} leaked in {path.name}")
        # Resource accounting amendment v2 counts preserved post-v1 failed test attempts.
        v2_path = RECEIPTS / "A2P_RESOURCE_ACCOUNTING_AMENDMENT_V2_RECEIPT.json"
        if v2_path.exists():
            a2 = _load("A2P_RESOURCE_ACCOUNTING_AMENDMENT_V2_RECEIPT.json")
            self.assertEqual(a2["status"], "WITHIN_A2P_CEILINGS")
            self.assertTrue(a2["all_caps_passed"])
            self.assertTrue(all(a2["checks"].values()))
            self.assertEqual(a2["amends_v1_resource_receipt_sha256"], _sha(RECEIPTS / "A2P_RESOURCE_ACCOUNTING_RECEIPT.json"))
            self.assertGreater(a2["totals"]["attempts_count"], a["totals"]["attempts_count"])
            self.assertGreater(a2["totals"]["attempts_non_completed_included"], a["totals"]["attempts_non_completed_included"])
            self.assertLessEqual(a2["totals"]["cpu_core_hours"], 8.0)
            self.assertEqual(a2["totals"]["gpu_a6000_hours"], 0.0)
            self.assertLessEqual(a2["totals"]["stage_root_apparent_bytes_at_accounting"], 1024 ** 3)
            self.assertEqual(a2["totals"]["new_dataset_download_bytes"], 0)
            self.assertEqual(a2["totals"]["new_checkpoint_download_bytes"], 0)
            self.assertEqual(a2["totals"]["confirmation_access_bytes"], 0)
        # Closeout receipt is verified when present (created after the initial suite run).
        fp = RECEIPTS / "A2P_FINAL_VERIFICATION_RECEIPT.json"
        if fp.exists():
            f = _load("A2P_FINAL_VERIFICATION_RECEIPT.json")
            self.assertEqual(f["status"], "A2_P_COMPLETE_VERIFIED_STOP_AFTER_A2P")
            self.assertTrue(f["all_checks_passed"])
            self.assertEqual(f["scope"]["stopped_after"], "A2-P")
            self.assertFalse(f["scope"]["a2_real_data_execution"])
            self.assertFalse(f["scope"]["new_benchmark_acquisition"])
            self.assertFalse(f["scope"]["confirmation_unsealing"])
            self.assertFalse(f["scope"]["til2_initiated"])
            self.assertFalse(f["verification_summary"]["gate_d_scientifically_established"])
            self.assertEqual(f["verification_summary"]["gate_i_outcome_preserved"], "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET")
            for name, meta in f["receipt_hashes"].items():
                p = RECEIPTS / name
                self.assertTrue(p.is_file(), name)
                self.assertEqual(meta["sha256"], _sha(p), name)
            for key, meta in f["code_hashes_current"].items():
                p = WORKTREE / key
                self.assertTrue(p.is_file(), key)
                self.assertEqual(meta["sha256"], _sha(p), key)
            for key, meta in f["report_hashes"].items():
                p = PAPER_A / key
                self.assertTrue(p.is_file(), key)
                self.assertEqual(meta["sha256"], _sha(p), key)
            self.assertTrue(f["test_results"]["replay_verified"])


if __name__ == "__main__":
    unittest.main()
