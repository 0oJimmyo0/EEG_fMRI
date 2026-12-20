"""A1-E1C public-safe receipt, audit/freeze, C1-C4, replay, resource, scrub, and fail-closed tests."""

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


class TestA1E1CQualification(unittest.TestCase):
    def test_implementation_audit_and_pre_score_freeze(self) -> None:
        audit = _load("A1E1C_IMPLEMENTATION_AUDIT_RECEIPT.json")
        freeze = _load("A1E1C_PRE_SCORE_FREEZE_RECEIPT.json")
        self.assertEqual(audit["status"], "E1B_METHODOLOGICAL_AUDIT_COMPLETED_NO_MATERIAL_DEFECT")
        self.assertEqual(audit["audit_conclusion"], "NO_MATERIAL_METHODOLOGICAL_DEFECT_FOUND_IN_E1B_SCRIPTS_OR_RECEIPTS")
        self.assertEqual(audit["material_methodological_defects"], [])
        self.assertTrue(audit["all_audit_checks_passed"])
        self.assertEqual(audit["historical_gate_i_outcome_preserved"], "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET")
        self.assertTrue(audit["historical_e1b_results_preserved_unchanged"])
        for key in ("comparator_selection_audit", "calibration_audit", "emap_support_audit", "nuisance_residualization_audit", "donor_intervention_audit", "independent_replay_audit"):
            self.assertIn(key, audit["checks"])
            self.assertEqual(audit["checks"][key]["errors"], [], key)
        self.assertEqual(freeze["status"], "E1C_PRE_SCORE_PROTOCOL_FROZEN_VERIFIED")
        self.assertTrue(freeze["all_pre_score_checks_passed"])
        self.assertTrue(freeze["no_e1c_scoring_fitting_or_pid_lsmi_executed_before_freeze"])
        self.assertEqual(freeze["audit_receipt_sha256"], _sha(RECEIPTS / "A1E1C_IMPLEMENTATION_AUDIT_RECEIPT.json"))
        c = freeze["frozen_contract"]
        self.assertEqual(hashlib.sha256(json.dumps(c, sort_keys=True, separators=(",", ":")).encode()).hexdigest(), freeze["frozen_contract_sha256"])
        self.assertEqual(c["status"], "FROZEN_BEFORE_E1C_SCORING")
        self.assertEqual(c["protocol"]["roles"], ["source_train", "source_select", "source_assess", "development_assess"])
        self.assertEqual(c["protocol"]["outcome_roles"], ["source_assess", "development_assess"])
        self.assertTrue(c["protocol"]["confirmation_role_excluded_and_unacquired"])
        self.assertEqual(c["protocol"]["confirmation_access_bytes"], 0)
        c1 = c["c1_matched_disagreement"]
        self.assertEqual(c1["seeds"], [0, 1, 2, 3, 4])
        self.assertEqual(c1["identity_tolerance"], 1e-12)
        self.assertIn("separate projection-temperature calibration NOT approved", c1["calibration"])
        self.assertIn("NEVER interpreted as non-additive interaction", c1["cc_gc_pairing"]["interpretation_rule"])
        c2 = c["c2_construction_oracle"]
        self.assertEqual(c2["privileged_inputs_only"], ["original video emotion", "donor audio emotion"])
        self.assertEqual(set(c2["excluded_as_inputs"]), {"is_ironic flag", "target label", "speaker identities", "direct swap indicator"})
        self.assertEqual(c2["model_families"]["unimodal_smoothed"].split("[")[1].split("]")[0], "0.001,0.01,0.1,1.0,10.0")
        self.assertIn("NOT true population probabilities", c2["empirical_plugin_population_oracle"]["definition"])
        c3 = c["c3_information_estimators"]
        self.assertIn("no SCS invocation", c3["official_pid"]["solver_policy"])
        self.assertEqual(c3["official_pid"]["units"], "natural-log nats; explicit bits=nats/ln2 reported; negative components preserved")
        self.assertEqual(c3["official_pid"]["representation_discretization"]["seeds"], [0, 1, 2, 3, 4])
        self.assertEqual(c3["official_pid"]["representation_discretization"]["resolution_grid"], [[2, 2], [3, 3], [4, 4]])
        self.assertEqual(c3["official_lsmi"]["config"]["seeds"], [0, 1, 2, 3, 4])
        self.assertEqual(c3["official_lsmi"]["config"]["num_epochs_discriminator"], 30)
        self.assertEqual(c3["official_lsmi"]["config"]["num_epochs_entropy_estimator"], 30)
        self.assertIn("source_train only", c3["official_lsmi"]["real_data"]["fit_role"])
        self.assertTrue(c3["official_lsmi"]["real_data"]["convergence_and_identity_gates"]["returned_vs_independent_recompute_tol"] <= 1e-5)
        self.assertIn("DOES NOT declare Gate D scientifically established", c["c4_gate_d_disagreement"]["gate_d_output_rule"])
        self.assertEqual(c["resource_caps"]["cpu_core_hours"], 24.0)
        self.assertEqual(c["resource_caps"]["gpu_a6000_hours"], 2.0)
        self.assertEqual(c["resource_caps"]["additional_storage_bytes"], 3 * 1024 ** 3)
        self.assertEqual(set(c["verification_gates"]), set(c["verification_gates"]))  # explicit frozen list present
        self.assertGreaterEqual(len(c["verification_gates"]), 8)
        for rel in c["code_hashes_at_freeze"]:
            self.assertTrue((WORKTREE / rel).is_file(), rel)

    def test_c1_matched_support_disagreement_and_pairing(self) -> None:
        d = _load("A1E1C_MATCHED_DISAGREEMENT_RECEIPT.json")
        self.assertEqual(d["status"], "MATCHED_SUPPORT_PREDICTIVE_DISAGREEMENT_COMPLETED")
        self.assertTrue(d["all_identity_checks_pass"])
        self.assertLessEqual(d["max_identity_error"], 1e-12)
        self.assertEqual(d["config"]["seeds"], [0, 1, 2, 3, 4])
        self.assertEqual(d["config"]["outcome_roles"], ["source_assess", "development_assess"])
        self.assertFalse(d["config"]["separate_projection_temperature_calibration_approved"])
        self.assertTrue(d["no_new_model_fitting"])
        self.assertTrue(d["no_independent_speaker_significance_claims"])
        self.assertTrue(d["additive_pairing_not_interpreted_as_non_additive_interaction"])
        for seed in map(str, range(5)):
            for role in ("source_assess", "development_assess"):
                rec = d["per_seed"][seed][role]
                self.assertLessEqual(rec["n_subset"], 300)
                self.assertEqual(len(rec["subset_sha256"]), 64)
                for obj in ("raw",):
                    r = rec["raw"]
                    self.assertLessEqual(abs(r["D"] - (r["E"] - r["I"])), 1e-12)
                    self.assertAlmostEqual(r["D"], r["E"] - r["I"], places=12)
                for obj in ("micro", "group_macro"):
                    r = rec["calibrated"][obj]
                    self.assertLessEqual(abs(r["D"] - (r["E"] - r["I"])), 1e-12)
                    self.assertTrue(r["uses_int_erm_temperature_for_projection"])
                    self.assertFalse(r["separate_projection_temperature_fitted"])
                for mode in ("cc", "gc"):
                    m = rec["cc_gc_paired_risk_changes"][mode]
                    self.assertTrue(m["donor_verification_from_e1b"])
                    self.assertTrue(m["donor_effective_from_e1b"])
                    self.assertGreater(m["changed_pair_count"], 0)
                    self.assertGreater(m["changed_feature_count"], 0)
                    self.assertLessEqual(m["unimodal_a_max_abs_logit_diff"], 1e-12)
                    for obj in ("raw", "micro", "group_macro"):
                        self.assertIn("delta_R_selected_add", m[obj])
                        self.assertIn("delta_R_int_erm", m[obj])
                        self.assertIn("paired_contrast_int_minus_add", m[obj])
                        self.assertAlmostEqual(m[obj]["paired_contrast_int_minus_add"], m[obj]["delta_R_int_erm"] - m[obj]["delta_R_selected_add"], places=12)
                        self.assertIn(obj, m["matched_subset_sensitivity"])
        for role in ("source_assess", "development_assess"):
            ag = d["aggregate"][role]
            self.assertEqual(ag["subset_size"], 300)
            self.assertIn("subset_jaccard_pairwise", ag)
            for name in ("raw_E", "raw_I", "raw_D", "cal_micro_E", "cal_micro_I", "cal_micro_D", "cal_gm_E", "cal_gm_I", "cal_gm_D"):
                self.assertEqual(len(ag[name]["per_seed"]), 5)
                self.assertAlmostEqual(ag[name]["mean"], float(np.mean(ag[name]["per_seed"])), places=12)

    def test_c2_construction_oracle_models_and_determinism(self) -> None:
        d = _load("A1E1C_CONSTRUCTION_ORACLE_RECEIPT.json")
        self.assertEqual(d["status"], "CONSTRUCTION_ORACLE_COMPLETED")
        inp = d["inputs"]
        self.assertEqual(inp["used_privileged_categorical_inputs"], ["original_video_emotion", "donor_audio_emotion"])
        self.assertFalse(inp["is_ironic_used_as_input"])
        self.assertFalse(inp["target_label_used_as_input"])
        self.assertFalse(inp["speaker_identities_used_as_input"])
        self.assertFalse(inp["direct_swap_indicator_used_as_input"])
        self.assertEqual(set(d["config"]["alpha_grid"]), {0.001, 0.01, 0.1, 1.0, 10.0})
        self.assertEqual(d["config"]["lambda_grid"], [0.001, 0.01, 0.1, 1.0, 10.0])
        self.assertIn("source_select", d["config"]["selection_metric"])
        for role in ("source_train", "source_select", "source_assess", "development_assess"):
            cs = d["cell_summary"][role]
            self.assertEqual(cs["deterministic_construction_map_violating_cells"], 0)
            self.assertEqual(cs["occupied_cells"] + cs["empty_cells"], 36)
            self.assertEqual(set(cs["class_coverage"]), set(range(7)))
            self.assertGreater(len(cs["occupied_cell_table"]), 0)
            self.assertTrue(set(cs["occupied_cell_table"][0]["label_counts"].keys()).issubset({str(i) for i in range(7)}))
            for key in ("H_emp_Y_given_X1_nats", "R_uni_empirical_oracle_nats", "R_add_empirical_oracle_nats", "R_joint_empirical_oracle_nats", "U_empirical_oracle_nats", "I_empirical_oracle_nats", "M_empirical_oracle_nats"):
                self.assertIn(key, d["empirical_plugin_population_oracle"][role])
            self.assertIn("NOT true population", d["empirical_plugin_population_oracle"][role]["description"])
            self.assertLessEqual(d["empirical_plugin_population_oracle"][role]["identity_error"], 1e-12)
            self.assertLessEqual(abs(d["empirical_plugin_population_oracle"][role]["M_empirical_oracle_nats"] - d["empirical_plugin_population_oracle"][role]["U_empirical_oracle_nats"] - d["empirical_plugin_population_oracle"][role]["I_empirical_oracle_nats"]), 1e-12)
        self.assertEqual(len(d["joint_counts_file_sha256"]), 64)
        for grid_name in ("additive_grid", "saturated_grid"):
            self.assertEqual([r["lambda"] for r in d[grid_name]], [0.001, 0.01, 0.1, 1.0, 10.0])
            for r in d[grid_name]:
                self.assertTrue(r["optimizer"]["success"] or r["optimizer"]["grad_max_abs"] <= 1e-5)
        self.assertIn(d["selected_unimodal"], ("video_emotion_unimodal", "audio_donor_emotion_unimodal"))
        self.assertIn(d["selected_unimodal_alpha"], [0.001, 0.01, 0.1, 1.0, 10.0])
        self.assertIn(d["selected_additive_lambda"], [0.001, 0.01, 0.1, 1.0, 10.0])
        self.assertIn(d["selected_saturated_lambda"], [0.001, 0.01, 0.1, 1.0, 10.0])
        for obj in ("micro", "group_macro"):
            for model in ("video_emotion_unimodal", "audio_donor_emotion_unimodal", "additive_logit", "saturated_joint_logit"):
                t = d["temperature_objectives"][model][obj]
                self.assertGreater(t["temperature"], 0.0)
                self.assertLessEqual(abs(t["log_temperature"]), 3.0)
        for role in ("source_assess", "development_assess"):
            for obj in ("raw", "micro", "group_macro"):
                dec = d["decomposition"][obj][role]
                self.assertLessEqual(abs(dec["M"] - dec["U"] - dec["I"]), 1e-12)
            for m in ("video_emotion_unimodal", "audio_donor_emotion_unimodal", "additive_logit", "saturated_joint_logit"):
                for obj_key in ("metrics_raw",):
                    mm = d[obj_key][role][m]
                    self.assertEqual(set(mm["per_class"].keys()), {str(i) for i in range(7)})
                    self.assertEqual(mm["irony_class"]["class_index"], 6)
                    for req in ("nll_unclipped_micro", "nll_unclipped_group_macro", "nll_unclipped_class_balanced", "nll_clipped_micro", "nll_clipped_group_macro", "brier_micro", "brier_group_macro", "bacc", "macro_f1", "accuracy"):
                        self.assertIn(req, mm)
                mmc = d["metrics_calibrated"]["micro"][role][m]
                self.assertIn("nll_unclipped_group_macro", mmc)
                self.assertEqual(mmc["irony_class"]["class_index"], 6)

    def test_c3_discretization_and_pid_receipts(self) -> None:
        disc = _load("A1E1C_DISCRETIZATION_RECEIPT.json")
        self.assertEqual(disc["status"], "SOURCE_TRAIN_ONLY_DISCRETIZATION_COMPLETED")
        self.assertEqual(disc["config"]["resolution_grid"], [[2, 2], [3, 3], [4, 4]])
        self.assertEqual(disc["config"]["seeds"], [0, 1, 2, 3, 4])
        self.assertEqual(disc["config"]["fit_role"], "source_train")
        self.assertFalse(disc["config"]["target_labels_used"])
        self.assertFalse(disc["config"]["assessment_role_fitting_or_selection"])
        self.assertEqual(len(disc["determinism_gate"]), 2)
        self.assertTrue(all(x["repeat_bitwise_equal"] for x in disc["determinism_gate"]))
        self.assertEqual(len(disc["configs"]), 15)
        pid = _load("A1E1C_PID_INFORMATION_RECEIPT.json")
        self.assertEqual(pid["status"], "OFFICIAL_PID_INFORMATION_EVALUATION_COMPLETED")
        self.assertFalse(pid["scs_invoked"])
        self.assertTrue(pid["control_reference_comparison"]["all_control_reference_checks_ok"])
        self.assertLessEqual(pid["control_reference_comparison"]["max_abs_component_diff_vs_stored_official_e0r_nats"], 1e-5)
        self.assertEqual(len(pid["controls"]), 5)
        self.assertEqual(set(pid["construction_level_pid"].keys()), {"source_train", "source_select", "source_assess", "development_assess"})
        self.assertEqual(len(pid["representation_level_pid"]), 60)
        all_runs = list(pid["controls"].values()) + list(pid["construction_level_pid"].values()) + list(pid["representation_level_pid"].values())
        for i, run in enumerate(all_runs):
            self.assertFalse(run["scs_invoked"])
            self.assertIn(run["accepted_solver"], ("ECOS", "CLARABEL"))
            self.assertIn(run["solver_ecos"]["status"], ("optimal", "optimal_inaccurate", "ERROR"))
            self.assertIn(run["solver_clarabel"]["status"], ("optimal", "optimal_inaccurate", "ERROR"))
            self.assertTrue(run["solver_ecos"].get("optimal", False) and run["solver_ecos"].get("constraints_ok", False) or run["solver_clarabel"].get("optimal", False) and run["solver_clarabel"].get("constraints_ok", False))
            if run["solver_crosscheck"].get("both_optimal_and_constraints_ok"):
                self.assertTrue(run["solver_crosscheck"]["agreement_ok"])
                self.assertLessEqual(run["solver_crosscheck"]["max_abs_diff"], 1e-4)
            comp = run["components"]
            self.assertLessEqual(comp["identity_error_nats"], 1e-5)
            self.assertAlmostEqual(comp["bits"]["R_bits"], comp["R_nats"] / float(np.log(2.0)), places=12)
            self.assertAlmostEqual(comp["bits"]["S_bits"], comp["S_nats"] / float(np.log(2.0)), places=12)
            self.assertAlmostEqual(comp["bits"]["U_cond_id_0_bits"], comp["U_cond_id_0_nats"] / float(np.log(2.0)), places=12)
            self.assertAlmostEqual(comp["bits"]["U_cond_id_1_bits"], comp["U_cond_id_1_nats"] / float(np.log(2.0)), places=12)
        for role, run in pid["construction_level_pid"].items():
            self.assertIn("occupancy", run)
            self.assertEqual(run["occupancy"]["total_joint_cells"], 36)
            self.assertGreater(run["occupancy"]["occupied_joint_cells"], 0)
        for key, run in pid["representation_level_pid"].items():
            self.assertGreater(run["occupancy"]["total_joint_cells"], 0)
            self.assertGreaterEqual(run["occupancy"]["occupied_triples"], 0)
            self.assertLessEqual(run["occupancy"]["occupied_triples"], run["occupancy"]["total_triples"])

    def test_c3_lsmi_receipt_and_held_out_semantics(self) -> None:
        d = _load("A1E1C_LSMI_INFORMATION_RECEIPT.json")
        self.assertEqual(d["status"], "OFFICIAL_LSMI_INFORMATION_EVALUATION_COMPLETED")
        self.assertTrue(d["all_real_seed_gates_passed"])
        self.assertTrue(d["heldout_scoring_semantics_verified"])
        self.assertTrue(d["negative_components_preserved"])
        self.assertIsNone(d["blocker"])
        self.assertTrue(d["units_probe"]["natural_log_nats_verified"])
        self.assertEqual(d["units_probe"]["abs_diff_vs_ln2"], abs(d["units_probe"]["perfect_deterministic_2class_get_mutual_info_mean"] - float(np.log(2.0))))
        self.assertTrue(d["rus_probe"]["ok"])
        self.assertTrue(d["controls_meta"]["all_gates_passed"])
        self.assertTrue(d["controls_reference_comparison"]["all_control_reference_checks_ok"])
        self.assertLessEqual(d["controls_reference_comparison"]["max_abs_diff_vs_e0_reference"], 1e-5)
        self.assertEqual(d["environment"]["device"], "cpu")
        self.assertEqual(d["environment"]["threads"], 1)
        self.assertTrue(d["environment"]["no_import_stub"])
        cfg = d["config"]
        self.assertEqual(cfg["real"]["seeds"], [0, 1, 2, 3, 4])
        self.assertEqual(cfg["real"]["input_size_1"], 512)
        self.assertEqual(cfg["real"]["input_size_2"], 512)
        self.assertEqual(cfg["real"]["n_classes"], 7)
        self.assertEqual(cfg["real"]["embed_size"], 64)
        self.assertEqual(cfg["real"]["batch_size"], 32)
        self.assertEqual(cfg["real"]["num_epochs_discriminator"], 30)
        self.assertEqual(cfg["real"]["num_epochs_entropy_estimator"], 30)
        self.assertEqual(cfg["fit_role"], "source_train")
        self.assertIn("source_select", cfg["validation_role"])
        self.assertEqual(cfg["heldout_scoring_roles"], ["source_select", "source_assess", "development_assess"])
        self.assertEqual(cfg["all_reported_roles"], ["source_train", "source_select", "source_assess", "development_assess"])
        self.assertEqual(set(d["real_data_per_seed"].keys()), {str(i) for i in range(5)})
        for seed in map(str, range(5)):
            rec = d["real_data_per_seed"][seed]
            self.assertTrue(rec["state_unchanged_across_all_role_evaluations"])
            self.assertTrue(rec["discriminator_ce_convergence_ok"])
            self.assertTrue(rec["entropy_loss_convergence_ok"])
            self.assertLessEqual(rec["identity_max_abs_diff"], 1e-5)
            self.assertLessEqual(rec["identity_sum_error"], 1e-5)
            for role in ("source_train", "source_select", "source_assess", "development_assess"):
                est = rec["estimates_by_role_nats"][role]
                bits = rec["estimates_by_role_bits"][role]
                self.assertEqual(set(est.keys()), {"R", "U1", "U2", "S"})
                for comp in ("R", "U1", "U2", "S"):
                    self.assertAlmostEqual(bits[comp], est[comp] / float(np.log(2.0)), places=12)
                ic = rec["role_results"][role]["identity_check"]
                self.assertTrue(ic["ok"])
                self.assertLessEqual(ic["sum_identity_error"], 1e-5)
                self.assertLessEqual(ic["independent_vs_returned_max_abs_diff"], 1e-5)
        for role in ("source_train", "source_select", "source_assess", "development_assess"):
            for comp in ("R", "U1", "U2", "S"):
                rec = d["real_data_aggregate_by_role"][role][comp]
                self.assertEqual(len(rec["per_seed_nats"]), 5)
                self.assertAlmostEqual(rec["mean_nats"], float(np.mean(rec["per_seed_nats"])), places=12)
                self.assertAlmostEqual(rec["std_readout_seed_nats"], float(np.std(rec["per_seed_nats"])), places=12)
                self.assertEqual(rec["n_negative_seeds"], sum(1 for v in rec["per_seed_nats"] if v < 0))
        self.assertEqual(len(d["control_summaries"]), 30)
        self.assertEqual(d["real_data_meta"]["role_counts"], {"source_train": 2753, "source_select": 628, "source_assess": 661, "development_assess": 878})

    def test_c4_gate_d_matrix_and_mechanisms(self) -> None:
        d = _load("A1E1C_GATE_D_RECEIPT.json")
        self.assertEqual(d["status"], "GATE_D_DIAGNOSTIC_DISAGREEMENT_MATRIX_COMPLETE_PENDING_RESEARCHER_REVIEW")
        self.assertEqual(d["gate_d_outcome"], "GATE_D_TECHNICAL_DIAGNOSTIC_DISAGREEMENT_MATRIX_COMPLETE_PENDING_RESEARCHER_REVIEW")
        self.assertFalse(d["gate_d_scientifically_established"])
        self.assertIn("does not declare Gate D scientifically established", d["gate_d_scientifically_established_note"])
        self.assertEqual(d["gate_i_outcome_preserved"], "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET")
        self.assertTrue(d["all_c4_technical_checks_passed"])
        self.assertTrue(d["no_independent_speaker_significance_claims"])
        self.assertTrue(d["technical_checks"]["no_new_scoring_in_c4"])
        self.assertTrue(d["technical_checks"]["pid_scs_never_invoked"])
        self.assertTrue(d["technical_checks"]["lsmi_controls_ok"])
        self.assertTrue(d["technical_checks"]["lsmi_real_gates_ok"])
        self.assertTrue(d["technical_checks"]["lsmi_heldout_semantics_verified"])
        self.assertEqual(set(d["mechanism_summary"].keys()), {
            "M1_privileged_construction_identity_requirement",
            "M2_pid_synergy_distinct_from_predictive_interaction",
            "M3_estimand_disagreement_on_frozen_roles",
            "M4_estimator_instability_or_representation_limitation",
            "M5_model_selection_consequence",
        })
        for status in d["mechanism_summary"].values():
            self.assertIn(status, ("SUPPORTED", "UNRESOLVED", "CONTRADICTED"))
        for key, mech in d["mechanisms"].items():
            self.assertEqual(mech["status"], d["mechanism_summary"][key])
            self.assertIn("evidence", mech)
        fam_names = [x["name"] for x in d["family_definitions"]]
        self.assertEqual(len(fam_names), 13)
        for role in ("source_assess", "development_assess"):
            rv = d["role_views"][role]
            for fam in fam_names:
                self.assertEqual(len(rv["seed_family_summary"][fam]["per_seed_nats"]), 5)
                self.assertEqual(len(rv["seed_family_summary"][fam]["per_seed_bits"]), 5)
                self.assertIn(fam, rv["seed_family_matrix"]["0"])
            for seed in map(str, range(5)):
                self.assertEqual(set(rv["seed_family_matrix"][seed].keys()), set(fam_names))
            for pair in rv["pairwise_sign_agreement_seed_paired"].values():
                self.assertEqual(sum(pair["counts"].values()), 5)
                self.assertTrue(pair["no_pvalues_or_significance_claims"])
            self.assertFalse(rv["construction_deterministic_values"]["C3_construction_PID_S_nats"] is None)
            self.assertIn("C2_empirical_plugin_oracle_I_nats", rv["construction_deterministic_values"])
            self.assertEqual(len(rv["representation_PID_resolution_summary"]), 3)
        self.assertEqual(d["model_selection_consequences"]["gate_i_outcome"], "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET")
        self.assertTrue(d["model_selection_consequences"]["no_post_hoc_model_reselection_performed"])
        self.assertTrue(d["model_selection_consequences"]["no_positive_control_or_scientific_confirmation_claim"])
        for role in ("source_assess", "development_assess"):
            self.assertEqual(d["representation_limitations"][role]["C1_matched_support_size"], 300)
            self.assertFalse(d["representation_limitations"][role]["matched_support_note"] == "")

    def test_independent_replay_and_zero_production_imports(self) -> None:
        r = _load("A1E1C_INDEPENDENT_REPLAY_RECEIPT.json")
        self.assertEqual(r["status"], "VERIFIED")
        self.assertTrue(r["zero_production_acmmm_imports"])
        self.assertTrue(r["no_new_scoring_or_fitting_executed_by_replay_itself"])
        self.assertTrue(r["no_confirmation_access"])
        self.assertTrue(all(r["fail_closed_negative_checks"].values()))
        self.assertEqual(r["historical_gate_i_outcome_preserved"], "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET")
        self.assertTrue(r["gate_d_status_matches_receipt"])
        self.assertGreater(r["checks"]["core_numeric_checks"], 10000)
        self.assertGreater(r["checks"]["total_checks"], 10000)
        self.assertGreater(r["checks"]["fail_closed_negative_checks"], 5)
        for stage, v in r["stages"].items():
            self.assertTrue(v["passed"], stage)
            self.assertEqual(v["failures"], [], stage)
        tol = r["tolerances"]
        self.assertLessEqual(r["max_abs_diffs"]["c1_matched_disagreement"], tol["core"])
        self.assertLessEqual(r["max_abs_diffs"]["c2_construction_oracle"], max(tol["c2_fit"], tol["c2_oracle"]))
        self.assertLessEqual(r["max_abs_diffs"]["c3_discretization"], 1e-6)
        self.assertLessEqual(r["max_abs_diffs"]["c3_pid"], tol["pid"])
        self.assertLessEqual(r["max_abs_diffs"]["c3_lsmi"], max(tol["lsmi_rus"], tol["lsmi_forward"]))
        self.assertLessEqual(r["max_abs_diffs"]["c4_gate_d"], tol["c4"])
        replay_path = PAPER_A / "a1e1c_independent_replay.py"
        tree = ast.parse(replay_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(alias.name == "acmmm" or alias.name.startswith("acmmm."))
            elif isinstance(node, ast.ImportFrom):
                self.assertFalse((node.module or "") == "acmmm" or (node.module or "").startswith("acmmm."))

    def test_resource_accounting_and_final_receipt(self) -> None:
        a = _load("A1E1C_RESOURCE_ACCOUNTING_RECEIPT.json")
        self.assertEqual(a["status"], "WITHIN_A1E1C_CEILINGS")
        self.assertTrue(a["all_caps_passed"])
        self.assertTrue(all(a["checks"].values()))
        self.assertLessEqual(a["totals"]["cpu_core_hours"], 24.0)
        self.assertLessEqual(a["totals"]["gpu_a6000_hours"], 2.0)
        self.assertEqual(a["totals"]["gpu_a6000_hours"], 0.0)
        self.assertLessEqual(a["totals"]["stage_root_apparent_bytes_at_accounting"], 3 * 1024 ** 3)
        self.assertEqual(a["totals"]["new_dataset_download_bytes"], 0)
        self.assertEqual(a["totals"]["new_checkpoint_download_bytes"], 0)
        self.assertEqual(a["totals"]["new_backbone_training_gpu_hours"], 0.0)
        self.assertEqual(a["totals"]["confirmation_access_bytes"], 0)
        self.assertEqual(a["totals"]["new_package_installs"], 0)
        self.assertEqual(a["totals"]["attempts_count"], len(a["attempts"]))
        self.assertGreaterEqual(a["totals"]["attempts_count"], 8)
        self.assertGreaterEqual(a["totals"]["attempts_non_completed_included"], 1)
        self.assertEqual(a["totals"]["authorized_e1c_pid_counts"], {"controls": 5, "construction": 4, "representation": 60})
        self.assertEqual(a["totals"]["authorized_e1c_lsmi_counts"], {"controls": 30, "real_seeds": 5})
        self.assertTrue(a["totals"]["real_data_pid_lsmi_executions_within_authorized_e1c_scope"])
        f = _load("A1E1C_FINAL_VERIFICATION_RECEIPT.json")
        self.assertEqual(f["status"], "A1_E1C_COMPLETE_VERIFIED_STOP_AFTER_E1C")
        self.assertTrue(f["all_checks_passed"])
        self.assertEqual(f["scope"]["stopped_after"], "A1-E1C")
        self.assertTrue(f["scope"]["e1c_initiated"])
        self.assertFalse(f["scope"]["til2_initiated"])
        self.assertFalse(f["scope"]["additional_training"])
        self.assertFalse(f["scope"]["additional_downloads"])
        self.assertFalse(f["scope"]["confirmation_unsealing"])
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

    def test_public_safe_scrub_and_fail_closed_helpers(self) -> None:
        clip_pat = re.compile(r"\b1\d{3}_[A-Z]{3}_[A-Z]{3}_[A-Z]{2}\b")
        for path in RECEIPTS.glob("A1E1C_*_RECEIPT.json"):
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(clip_pat.search(text), f"clip-like ID leaked in {path.name}")
            for forbidden in ("speakers_private", "speaker_roles_private", "row_mapping_private", "subset_indices", "donor__", "P_active", "Q_active", "pointwise_private_v1"):
                self.assertNotIn(forbidden, text, f"private field {forbidden} leaked in {path.name}")
        from acmmm.paper_a import a1e1c_independent_replay as replay
        with self.assertRaises(ValueError):
            replay._unclipped_nll(np.full((2, 7), np.nan), np.asarray([0, 1], dtype=np.int64))
        with self.assertRaises(ValueError):
            replay._unclipped_nll(np.zeros((2, 7)), np.asarray([0, 7], dtype=np.int64))
        with self.assertRaises(ValueError):
            replay._group_macro_nll(np.zeros((2, 7)), np.asarray([0, 1], dtype=np.int64), np.asarray(["g"], dtype=str))
        self.assertFalse(replay._self_has_zero_production_imports() is False)
        g = np.asarray(["a"] * 400 + ["b"] * 400)
        s1 = replay._select_subset(g, 300, 0)
        s2 = replay._select_subset(g, 300, 0)
        self.assertTrue(np.array_equal(s1, s2))
        self.assertEqual(len(s1), 300)


if __name__ == "__main__":
    unittest.main()
