"""A2-L public-safe receipt, authorization/freeze, L1/L2/L3, resource and closeout tests."""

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


class TestA2LQualification(unittest.TestCase):
    def test_researcher_authorization_and_freeze_v2_preserves_prior_blocker_and_failed_l1(self) -> None:
        auth = _load("A2L_L0_OFFICIAL_CODE_USE_AUTHORIZATION_RECEIPT.json")
        self.assertEqual(auth["status"], "A2L_OFFICIAL_CODE_USE_AUTHORIZATION_RECORDED_LICENSE_GATE_RESOLVED_UNDER_RESEARCHER_CONFIRMED_AUTHOR_PERMISSION")
        self.assertTrue(auth["license_gate_passed_under_researcher_confirmed_authorization"])
        self.assertFalse(auth["public_software_license_claimed"])
        self.assertFalse(auth["private_correspondence_committed"])
        self.assertFalse(auth["official_repository_license_file_present"])
        self.assertTrue(auth["checks"]["researcher_confirmation_recorded"])
        self.assertIn("source code itself", auth["researcher_confirmed_authorization_public_safe_scope"]["statement"])
        self.assertIn("academic research", auth["researcher_confirmed_authorization_public_safe_scope"]["statement"])
        self.assertEqual(auth["pinned_commit"], "13e4db2e033a3721d5ea7c0e31c540b3445a5532")
        # Prior L0 license-block receipts preserved unchanged.
        block = _load("A2L_L0_PREFLIGHT_BLOCKED_RECEIPT.json")
        close = _load("A2L_L0_FINAL_CLOSEOUT_RECEIPT.json")
        self.assertEqual(block["status"], "A2L_L0_BLOCKED_UNRESOLVED_OFFICIAL_CODE_LICENSE_STOP_BEFORE_NEW_EXECUTION")
        self.assertEqual(close["status"], "A2L_L0_BLOCKED_VERIFIED_STOP_BEFORE_EXECUTION")
        self.assertEqual(_sha(RECEIPTS / "A2L_L0_PREFLIGHT_BLOCKED_RECEIPT.json"), "d8468eec6b70533f2cdfdb2e8c6e184078d4e435c366eba25feed32124500242")
        self.assertEqual(_sha(RECEIPTS / "A2L_L0_FINAL_CLOSEOUT_RECEIPT.json"), "cdae3cdc44a7eb4d68d02af829885ce3f3906a5064ebcfdcd7a6d7442450da2e")
        # Freeze v2 binds authorization and preserves superseded v1 + failed L1 v1.
        freeze = _load("A2L_L0_PRE_SCORE_FREEZE_RECEIPT.json")
        self.assertEqual(freeze["status"], "A2L_PRE_SCORE_PROTOCOL_FROZEN_VERIFIED")
        self.assertTrue(freeze["all_pre_score_checks_passed"])
        self.assertTrue(freeze["failed_l1_v1_preserved_and_counted"])
        self.assertTrue(freeze["no_l2_assessment_scoring_before_amendment"])
        self.assertTrue(freeze["prior_failed_parent_v1_preservation"]["selection_not_frozen"])
        self.assertTrue(freeze["prior_failed_parent_v1_preservation"]["assessment_not_scored"])
        self.assertEqual(freeze["authorization_receipt_sha256"], _sha(RECEIPTS / "A2L_L0_OFFICIAL_CODE_USE_AUTHORIZATION_RECEIPT.json"))
        self.assertEqual(hashlib.sha256(json.dumps(freeze["frozen_contract"], sort_keys=True, separators=(",", ":")).encode()).hexdigest(), freeze["frozen_contract_sha256"])
        self.assertEqual(freeze["supersedes_superseded_freeze_v1_public_sha256"], _sha(RECEIPTS / "A2L_L0_PRE_SCORE_FREEZE_RECEIPT_SUPERSEDED_V1.json"))
        self.assertEqual(freeze["supersedes_superseded_freeze_v2_public_sha256"], _sha(RECEIPTS / "A2L_L0_PRE_SCORE_FREEZE_RECEIPT_SUPERSEDED_V2.json"))
        self.assertEqual(freeze["supersedes_superseded_freeze_v3_public_sha256"], _sha(RECEIPTS / "A2L_L0_PRE_SCORE_FREEZE_RECEIPT_SUPERSEDED_V3.json"))
        self.assertEqual(freeze["supersedes_superseded_freeze_v4_public_sha256"], _sha(RECEIPTS / "A2L_L0_PRE_SCORE_FREEZE_RECEIPT_SUPERSEDED_V4.json"))
        self.assertEqual(freeze["supersedes_superseded_freeze_v5_public_sha256"], _sha(RECEIPTS / "A2L_L0_PRE_SCORE_FREEZE_RECEIPT_SUPERSEDED_V5.json"))
        self.assertEqual(freeze["prior_superseded_wrong_xor_l1_receipt_sha256"], _sha(RECEIPTS / "A2L_L1_SYNTHETIC_QUALIFICATION_RECEIPT_SUPERSEDED_WRONG_XOR_REF_V1.json"))
        faulty_l1 = _load("A2L_L1_SYNTHETIC_QUALIFICATION_RECEIPT_SUPERSEDED_WRONG_XOR_REF_V1.json")
        self.assertAlmostEqual(faulty_l1["compression_summary"]["full"]["exact_population_I_X1Y"], float(np.log(2.0)), places=12)
        failed = _load("A2L_L1_SYNTHETIC_QUALIFICATION_RECEIPT_FAILED_V1.json")
        self.assertEqual(failed["status"], "A2L_L1_SYNTHETIC_QUALIFICATION_FAILED_STOP")
        self.assertFalse(failed["all_gates_passed"])
        self.assertFalse(failed["gates"]["controls_e0_epoch30_max_diff_within_tol"])
        self.assertGreater(failed["controls_max_abs_diff_vs_e0_epoch30_nats"], 1e-5)
        contract = freeze["frozen_contract"]
        self.assertEqual(contract["l1_synthetic_qualification_protocol"]["adapted_path_grid"]["weight_decay"], 0.01)
        self.assertEqual(contract["l2_real_data_qualification_protocol"]["grid"]["representation_dimensions"], [32, 128, 512])
        self.assertEqual(contract["l2_real_data_qualification_protocol"]["grid"]["hidden_dimensions"], [16, 64])
        self.assertEqual(contract["l2_real_data_qualification_protocol"]["grid"]["weight_decay"], [0.0, 0.01])
        self.assertEqual(contract["l2_real_data_qualification_protocol"]["grid"]["seeds"], [0, 1, 2])
        self.assertEqual(contract["l2_real_data_qualification_protocol"]["grid"]["checkpoint_epochs"], [5, 10, 20, 30])
        self.assertEqual(contract["l2_real_data_qualification_protocol"]["grid"]["max_real_data_training_trajectories"], 36)
        self.assertEqual(contract["resource_caps"]["cpu_core_hours"], 12.0)
        self.assertEqual(contract["resource_caps"]["gpu_a6000_hours"], 2.0)
        self.assertEqual(contract["resource_caps"]["additional_storage_bytes"], 2 * 1024 ** 3)
        # Historical final receipts/Gate flags preserved.
        self.assertEqual(_sha(RECEIPTS / "A1E1C_FINAL_VERIFICATION_RECEIPT.json"), "a66f164d1682b6cbabe36c2a2a02f5b245d1f15bd1eb43ff01faf19654e0872c")
        self.assertEqual(_sha(RECEIPTS / "A2P_FINAL_VERIFICATION_RECEIPT.json"), "55647dd63f30509d75228c4e44795266fcecb48a1f33463d10dbbe57c184a557")
        e1c = _load("A1E1C_FINAL_VERIFICATION_RECEIPT.json")
        self.assertFalse(e1c["verification_summary"]["gate_d_scientifically_established"])
        self.assertEqual(e1c["verification_summary"]["gate_i_outcome_preserved"], "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET")

    def test_source_only_preprocessing_and_pca_receipt(self) -> None:
        pre = _load("A2L_PREPROCESSING_RECEIPT.json")
        self.assertEqual(pre["status"], "A2L_SOURCE_ROLE_PREPROCESSING_COMPLETED_ASSESSMENT_UNACCESSED")
        self.assertEqual(pre["roles_loaded"], ["source_train", "source_select"])
        self.assertEqual(pre["roles_not_loaded"], ["source_assess", "development_assess"])
        self.assertEqual(pre["assessment_raw_feature_files_opened"], 0)
        self.assertTrue(all(v["bitwise_equal"] for v in pre["e1c_standardized_bitwise_crosscheck"].values()))
        self.assertTrue(all(float(v["max_abs_diff"]) == 0.0 for v in pre["e1c_standardized_bitwise_crosscheck"].values()))
        self.assertIn("source_train-only", pre["pca_convention"])
        self.assertEqual(len(pre["source_feature_hashes"]), 4)
        self.assertEqual(len(pre["array_meta"]), 3 * 2 * 2)
        for key, meta in pre["array_meta"].items():
            self.assertEqual(len(meta["sha256"]), 64)
            self.assertTrue(meta["all_finite"])
            D = int(key.split("__")[0][1:])
            self.assertEqual(meta["shape"], [{"source_train": 2753, "source_select": 628}[key.split("__")[2]], D])
        self.assertEqual(len(pre["private_results_sha256"]), 64)

    def test_l1_synthetic_qualification_pass(self) -> None:
        r = _load("A2L_L1_SYNTHETIC_QUALIFICATION_RECEIPT.json")
        self.assertEqual(r["status"], "A2L_L1_SYNTHETIC_QUALIFICATION_PASSED")
        self.assertTrue(r["all_gates_passed"])
        self.assertTrue(all(r["gates"].values()))
        self.assertTrue(r["units_probe"]["natural_log_nats_verified"])
        self.assertTrue(r["rus_probe"]["ok"])
        self.assertEqual(r["controls_count"], 30)
        self.assertLessEqual(r["controls_max_abs_diff_vs_e0_epoch30_nats"], 1e-5)
        self.assertTrue(r["controls_parity_all_within_tol"])
        self.assertTrue(r["controls_data_hashes_match_e0"])
        self.assertEqual(r["adapted_runs_count"], 10)
        self.assertEqual(r["compression_runs_count"], 18)
        for ci in ("full", "invertible_permutation"):
            self.assertEqual(r["compression_summary"][ci]["exact_population_I_X1Y"], 0.0)
            self.assertEqual(r["compression_summary"][ci]["exact_population_I_X2Y"], 0.0)
            self.assertAlmostEqual(r["compression_summary"][ci]["exact_population_I_X12Y"], float(np.log(2.0)), places=12)
        for comp in ("I_X1Y", "I_X2Y", "I_X12Y"):
            self.assertEqual(r["compression_summary"]["lossy_collapse"][f"exact_population_{comp}"], 0.0)
        self.assertTrue(r["determinism_repeat"]["ok"])
        self.assertLessEqual(r["determinism_repeat"]["max_abs_diff_nats"], 1e-6)
        self.assertEqual(len(r["private_results_sha256"]), 64)

    def test_l2_training_selection_frozen_without_assessment_access(self) -> None:
        s = _load("A2L_L2_TRAINING_SELECTION_RECEIPT.json")
        self.assertEqual(s["status"], "A2L_L2_TRAINING_SELECTION_FROZEN_NO_ASSESSMENT_ACCESSED")
        self.assertFalse(s["assessment_roles_accessed"])
        self.assertEqual(s["assessment_feature_files_opened"], 0)
        self.assertEqual(s["roles_loaded_by_all_workers"], ["source_train", "source_select"])
        self.assertEqual(s["completed_trajectory_count"], 36)
        self.assertEqual(s["valid_for_selection_count"], 36)
        self.assertEqual(s["failed_trajectories"], [])
        self.assertEqual(len(s["grid_specs"]), 36)
        grid = {(int(x["D"]), int(x["H"]), float(x["weight_decay"]), int(x["seed"])) for x in s["grid_specs"]}
        self.assertEqual(len(grid), 36)
        for D in (32, 128, 512):
            for H in (16, 64):
                for wd in (0.0, 0.01):
                    for seed in (0, 1, 2):
                        self.assertIn((D, H, wd, seed), grid)
        self.assertIn(s["primary_selected_trajectory_id"], s["trajectory_records"])
        pr = s["trajectory_records"][s["primary_selected_trajectory_id"]]
        self.assertEqual(int(pr["selected_epoch"]), int(s["primary_selected_epoch"]))
        self.assertAlmostEqual(float(pr["selected_selection_score_sum_ce_nats"]), float(s["primary_selected_selection_score_sum_ce_nats"]), places=12)
        self.assertEqual(len(s["worker_logs"]), 36)
        self.assertTrue(all(int(w["returncode"]) == 0 for w in s["worker_logs"].values()))
        self.assertTrue(all(rec["all_checkpoints_finite"] and rec["all_checkpoints_identity_ok"] and rec["all_checkpoints_state_unchanged"] and rec["selected_objective_fidelity_source_select_ok"] for rec in s["trajectory_records"].values()))
        self.assertTrue(s["e1c_comparator_source_ce_parity"]["passed"])
        self.assertLessEqual(s["e1c_comparator_source_ce_parity"]["max_abs_diff_nats"], s["e1c_comparator_source_ce_parity"]["tolerance_nats"])
        self.assertTrue(s["code_freeze_check"]["all_frozen_code_hashes_match_freeze"])
        self.assertEqual(len(s["private_results_sha256"]), 64)

    def test_l2_real_data_evaluation_baselines_identities_and_classification(self) -> None:
        e = _load("A2L_L2_REAL_DATA_QUALIFICATION_RECEIPT.json")
        self.assertEqual(e["status"], "A2L_L2_REAL_DATA_QUALIFICATION_COMPLETED_PROVISIONAL_CLASSIFICATION_PENDING_L3_REPLAY")
        self.assertTrue(e["selection_verified_before_assessment_raw_feature_open"])
        self.assertEqual(e["assessment_roles_evaluated_exploratory_after_selection_freeze"], ["source_assess", "development_assess"])
        self.assertEqual(e["selection_public_receipt_sha256"], _sha(RECEIPTS / "A2L_L2_TRAINING_SELECTION_RECEIPT.json"))
        self.assertEqual(len(e["trajectory_results"]), 36)
        self.assertEqual(e["primary_selected_trajectory_id"], _load("A2L_L2_TRAINING_SELECTION_RECEIPT.json")["primary_selected_trajectory_id"])
        self.assertIsNotNone(e["primary_selected_trajectory_result"])
        prior = e["source_train_class_prior"]
        self.assertEqual(len(prior), 7)
        self.assertAlmostEqual(sum(prior), 1.0, places=12)
        self.assertIn("QUALIFIED", ("QUALIFIED", "PARTIALLY_QUALIFIED", "NOT_QUALIFIED"))
        self.assertIn(e["provisional_classification_before_L3_replay_verification"], ("QUALIFIED", "PARTIALLY_QUALIFIED", "NOT_QUALIFIED"))
        self.assertTrue(e["classification_requires_L3_replay_confirmation"])
        # No-info baselines and identical sampling/class priors.
        for D in (32, 128, 512):
            for role in ("source_train", "source_select", "source_assess", "development_assess"):
                b = e["noinfo_baselines_by_D_role"][f"D{D}/{role}"]
                self.assertAlmostEqual(b["uniform"]["ce_nats"], float(np.log(7.0)), places=12)
                self.assertEqual(b["uniform"]["official_mi_proxy_mean_nats"], 0.0)
                self.assertTrue(b["prior"]["same_loader_labels_used"])
                self.assertTrue(b["uniform"]["same_loader_labels_used"])
                self.assertLessEqual(b["prior_ce_class_count_formula_diff"], 1e-5)
                self.assertTrue(b["loader_order_labels_exact"])
        # Per-trajectory identities, gaps, baseline-relative CE, negative components and validity.
        for tid, rec in e["trajectory_results"].items():
            self.assertEqual(set(rec["roles"].keys()), {"source_train", "source_select", "source_assess", "development_assess"})
            self.assertTrue(rec["all_roles_finite"])
            self.assertTrue(rec["identity_all_roles_ok"])
            self.assertTrue(rec["state_unchanged_all_roles"])
            self.assertTrue(rec["objective_fidelity_source_select"]["all_ok"])
            self.assertLessEqual(rec["selected_source_select_ce_parity_vs_selection_manifest_max_diff"], 1e-5)
            for role in ("source_train", "source_select", "source_assess", "development_assess"):
                role_rec = rec["roles"][role]
                self.assertTrue(role_rec["identity_check"]["ok"])
                self.assertLessEqual(role_rec["identity_check"]["sum_identity_error"], 1e-5)
                self.assertLessEqual(role_rec["identity_check"]["independent_vs_returned_max_abs_diff"], 1e-5)
                # nats->bits conversion exact
                for comp in ("R", "U1", "U2", "S"):
                    self.assertAlmostEqual(role_rec["estimates_bits"][comp], role_rec["estimates_nats"][comp] / float(np.log(2.0)), places=12)
                # negative components preserved without clipping
                for comp in ("R", "U1", "U2", "S"):
                    expected_neg = 1 if role_rec["estimates_nats"][comp] < 0.0 else 0
                    self.assertEqual(int(role_rec["negative_component_counts"][comp]), expected_neg)
            val = rec["validity"]
            self.assertIn("numerical_ok", val)
            self.assertIn("heldout_joint_ce_ok", val)
            self.assertIn("source_select_minus_train_gap_ok", val)
            self.assertIn("qualified_trajectory", val)
            self.assertEqual(bool(val["qualified_trajectory"]), bool(val["numerical_ok"] and val["heldout_joint_ce_ok"] and val["source_select_minus_train_gap_ok"]))
            # generalisation gap arithmetic
            ce = {r: rec["roles"][r]["ce_acc"]["ce"] for r in ("source_train", "source_select", "source_assess", "development_assess")}
            for comp in ("uni1", "uni2", "joint"):
                self.assertAlmostEqual(rec["generalization_gaps"][comp]["source_select_minus_source_train"], ce["source_select"][comp] - ce["source_train"][comp], places=12)
                self.assertAlmostEqual(rec["generalization_gaps"][comp]["source_assess_minus_source_select"], ce["source_assess"][comp] - ce["source_select"][comp], places=12)
        # Sensitivity aggregates exist for 12 cells + three marginals.
        self.assertEqual(len(e["sensitivity_aggregates"]["cells"]), 12)
        for D in (32, 128, 512):
            self.assertEqual(e["sensitivity_aggregates"]["D"][f"D{D}"]["n_trajectories"], 12)
        for H in (16, 64):
            self.assertEqual(e["sensitivity_aggregates"]["H"][f"H{H}"]["n_trajectories"], 18)
        for wd in (0.0, 0.01):
            self.assertEqual(e["sensitivity_aggregates"]["weight_decay"][f"wd{wd:.2f}"]["n_trajectories"], 18)
        # E1C comparator policy
        ec = e["e1c_comparator_epoch30_all_roles"]
        self.assertTrue(ec["all_ce_within_tol"])
        self.assertLessEqual(ec["max_abs_diff_ce_nats"], ec["ce_tolerance_nats"])
        self.assertFalse(ec["lsmi_estimate_exact_parity_required"])
        self.assertIn("source_train-only", ec["lsmi_estimate_comparison_note"])
        self.assertTrue(e["no_selection_using_I_EMAP_synergy"])
        self.assertTrue(e["no_generalization_beyond_tested_settings"])
        self.assertEqual(len(e["private_results_sha256"]), 64)

    def test_l3_independent_replay_zero_production_imports(self) -> None:
        r = _load("A2L_L3_INDEPENDENT_REPLAY_RECEIPT.json")
        self.assertEqual(r["status"], "VERIFIED")
        self.assertTrue(r["all_checks_passed"])
        self.assertTrue(r["replay_zero_production_imports"])
        self.assertGreater(r["total_checks"], 5000)
        self.assertGreater(r["numeric_checks"], 2000)
        self.assertGreater(r["fail_closed_checks"], 10)
        self.assertTrue(all(r["fail_closed_results"].values()))
        self.assertIn(r["final_classification"], ("QUALIFIED", "PARTIALLY_QUALIFIED", "NOT_QUALIFIED"))
        self.assertEqual(r["primary_selected_trajectory_id"], _load("A2L_L2_TRAINING_SELECTION_RECEIPT.json")["primary_selected_trajectory_id"])
        for key in ("provenance", "preprocessing", "L1_synthetic", "L2_selection", "L2_evaluation"):
            self.assertEqual(r["results"][key]["status"], "VERIFIED", key)
        self.assertTrue(r["results"]["provenance"]["historical_gate_i_not_met_preserved"])
        self.assertTrue(r["results"]["provenance"]["historical_gate_d_false_preserved"])
        self.assertEqual(r["results"]["L2_selection"]["completed_trajectory_count"], 36)
        self.assertEqual(r["results"]["L2_evaluation"]["trajectories_saved_state_forward_replayed"], 36)
        replay_path = PAPER_A / "a2l_independent_replay.py"
        tree = ast.parse(replay_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(alias.name == "acmmm" or alias.name.startswith("acmmm.") or alias.name.startswith("a2l_") or alias.name.startswith("a1e1c_"))
            elif isinstance(node, ast.ImportFrom):
                self.assertFalse((node.module or "") == "acmmm" or (node.module or "").startswith("acmmm.") or (node.module or "").startswith("a2l_") or (node.module or "").startswith("a1e1c_"))

    def test_resource_accounting_public_safe_scrub_and_closeout(self) -> None:
        a = _load("A2L_RESOURCE_ACCOUNTING_RECEIPT.json")
        self.assertEqual(a["status"], "WITHIN_A2L_CEILINGS")
        self.assertTrue(a["all_caps_passed"])
        self.assertTrue(all(a["checks"].values()))
        self.assertLessEqual(a["totals"]["cpu_core_hours"], 12.0)
        self.assertEqual(a["totals"]["gpu_a6000_hours"], 0.0)
        self.assertLessEqual(a["totals"]["stage_root_apparent_bytes_at_accounting"], 2 * 1024 ** 3)
        self.assertEqual(a["totals"]["new_dataset_download_bytes"], 0)
        self.assertEqual(a["totals"]["new_checkpoint_download_bytes"], 0)
        self.assertEqual(a["totals"]["new_backbone_training_gpu_hours"], 0.0)
        self.assertEqual(a["totals"]["confirmation_access_bytes"], 0)
        self.assertEqual(a["totals"]["new_package_installs"], 0)
        self.assertEqual(a["totals"]["attempts_count"], len(a["attempts"]))
        self.assertGreaterEqual(a["totals"]["attempts_non_completed_included"], 1)
        self.assertEqual(a["totals"]["real_data_training_trajectories_completed"], 36)
        self.assertEqual(a["totals"]["real_data_training_trajectories_failed"], 0)
        self.assertEqual(a["totals"]["evaluated_selected_trajectories_count"], 36)
        self.assertIn(a["totals"]["final_classification"], ("QUALIFIED", "PARTIALLY_QUALIFIED", "NOT_QUALIFIED"))
        # Public-safe scrub across A2L public receipts.
        clip_pat = re.compile(r"\b1\d{3}_[A-Z]{3}_[A-Z]{3}_[A-Z]{2}\b")
        for path in RECEIPTS.glob("A2L_*_RECEIPT.json"):
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(clip_pat.search(text), f"clip-like ID leaked in {path.name}")
            for forbidden in ("row_mapping_private", "subset_indices", "P_active", "Q_active", "counts_private", "speakers_private", "state_dicts"):
                self.assertNotIn(forbidden, text, f"private field {forbidden} leaked in {path.name}")
        # Closeout receipt is verified when present (created after the initial suite run).
        fp = RECEIPTS / "A2L_FINAL_VERIFICATION_RECEIPT.json"
        if fp.exists():
            f = _load("A2L_FINAL_VERIFICATION_RECEIPT.json")
            self.assertEqual(f["status"], "A2_L_COMPLETE_VERIFIED_STOP_AFTER_A2L")
            self.assertTrue(f["all_checks_passed"])
            self.assertEqual(f["scope"]["stopped_after"], "A2-L")
            self.assertFalse(f["scope"]["p4_confirmation_executed"])
            self.assertFalse(f["scope"]["p5_acquisition_executed"])
            self.assertFalse(f["scope"]["additional_benchmarks_executed"])
            self.assertFalse(f["scope"]["confirmation_unsealing"])
            self.assertFalse(f["scope"]["til2_initiated"])
            self.assertFalse(f["verification_summary"]["gate_d_scientifically_established"])
            self.assertEqual(f["verification_summary"]["gate_i_outcome_preserved"], "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET")
            self.assertIn(f["verification_summary"]["final_classification"], ("QUALIFIED", "PARTIALLY_QUALIFIED", "NOT_QUALIFIED"))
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
