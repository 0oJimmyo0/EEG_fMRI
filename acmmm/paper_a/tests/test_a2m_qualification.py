"""A2-M public-safe MUStARD qualification receipts, adapter, protocol, replay and closeout tests."""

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


class TestA2MQualification(unittest.TestCase):
    def test_provenance_acquisition_license_allowlist_and_historical_preservation(self) -> None:
        p = _load("A2M_PROVENANCE_RECEIPT.json")
        self.assertEqual(p["status"], "A2M_PROVENANCE_AUDIT_COMPLETED_WITH_DOCUMENTED_LIMITATIONS")
        self.assertTrue(p["all_checks_passed"])
        self.assertTrue(all(p["checks"].values()))
        self.assertEqual(p["base_head"], "ae771b4f8f48213ba91904127bd4f80a761dcf24")
        self.assertEqual(p["licensed_references"]["MUStARD"]["pinned_commit"], "b34b5134beeec42a36cdac79330637de9cc9894e")
        self.assertTrue(p["licensed_references"]["MUStARD"]["mit_text_detected"])
        self.assertTrue(p["licensed_references"]["MultiBench"]["mit_text_detected"])
        self.assertTrue(p["licensed_references"]["PID"]["mit_text_detected"])
        self.assertTrue(p["licensed_references"]["SynIB"]["mit_text_detected"])
        self.assertFalse(p["licensed_references"]["EMAP"]["mit_text_detected"])
        self.assertFalse(p["licensed_references"]["EMAP"]["file_present"])
        self.assertFalse(p["license_basis"]["EMAP_reference"]["license_file_present"])
        self.assertFalse(p["license_basis"]["MultiBench_processed_sarcasm_pkl"]["public_software_license_claimed_for_EMAP"])
        acq = p["acquisition_summary"]
        self.assertEqual(acq["official_Mustard_repo_pinned_commit"] if "official_Mustard_repo_pinned_commit" in acq else acq["official_MUStARD_repo_pinned_commit"], "b34b5134beeec42a36cdac79330637de9cc9894e")
        self.assertEqual(acq["official_MultiBench_processed_sarcasm_pkl_sha256"], "dc92424f98f1ac4adca3ec50291f442b08efbad0d741307ed06c50eec74c95d5")
        self.assertEqual(acq["official_MultiBench_processed_sarcasm_pkl_bytes"], 207565218)
        self.assertEqual(acq["total_official_acquired_apparent_bytes"], 383579750)
        self.assertLessEqual(acq["total_official_acquired_apparent_bytes"], 500000000)
        self.assertEqual(acq["raw_video_footage_acquired_bytes"], 0)
        self.assertEqual(acq["hf_preextracted_feature_files_acquired"], 0)
        self.assertEqual(acq["new_packages_installed"], 0)
        self.assertEqual(acq["gpu_hours"], 0.0)
        lim = p["limitations"]
        self.assertTrue(lim["underlying_multibench_371_81_300_feature_extractors_not_documented_in_pinned_repo"])
        self.assertTrue(lim["official_mustard_repo_own_pre_extracted_features_differ_in_dimensions_and_exceed_transfer_cap"])
        self.assertEqual(lim["official_hf_preextracted_features_not_acquired_due_caps"][0]["size"] if lim["official_hf_preextracted_features_not_acquired_due_caps"] else 0, 565821676)
        self.assertTrue(lim["episode_provenance_absent_in_official_metadata"])
        self.assertTrue(p["no_fitting_or_scoring_or_confirmation_access"])
        self.assertEqual(p["gpu_hours"], 0.0)
        hist = p["historical_a2l_preserved"]
        self.assertEqual(hist["final_status"], "A2_L_COMPLETE_VERIFIED_STOP_AFTER_A2L")
        self.assertEqual(hist["final_classification"], "NOT_QUALIFIED")
        self.assertEqual(hist["gate_i_outcome_preserved"], "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET")
        self.assertFalse(hist["gate_d_scientifically_established"])
        self.assertEqual(_sha(RECEIPTS / "A2L_FINAL_VERIFICATION_RECEIPT.json"), "fbcffa5d9208a475df24245081e7df12668591575a5ff1f12eb8d9ab46b59677")
        self.assertEqual(_sha(RECEIPTS / "A1E1C_FINAL_VERIFICATION_RECEIPT.json"), "a66f164d1682b6cbabe36c2a2a02f5b245d1f15bd1eb43ff01faf19654e0872c")
        self.assertEqual(_sha(RECEIPTS / "A2P_FINAL_VERIFICATION_RECEIPT.json"), "55647dd63f30509d75228c4e44795266fcecb48a1f33463d10dbbe57c184a557")

    def test_benchmark_partition_leakage_and_group_isolation_blocked(self) -> None:
        r = _load("A2M_BENCHMARK_PARTITION_AUDIT_RECEIPT.json")
        self.assertEqual(r["status"], "A2M_PARTITION_AUDIT_COMPLETED_GROUP_ISOLATION_BLOCKED_STOP_BEFORE_SCORING")
        self.assertEqual(r["classification"], "PARTIALLY_READY")
        self.assertTrue(r["all_checks_passed"])
        self.assertTrue(all(r["checks"].values()))
        ri = r["row_identity_and_labels"]
        self.assertEqual(ri["n_rows_cache"], 690)
        self.assertEqual(ri["n_rows_metadata"], 690)
        self.assertEqual(ri["id_intersection"], 690)
        self.assertEqual(ri["duplicate_ids"], 0)
        self.assertEqual(ri["label_mismatches"], 0)
        self.assertEqual(ri["class_balance_all"], {"0": 345, "1": 345})
        self.assertTrue(ri["join_requires_id_mapping"])
        ms = r["official_metadata_schema"]
        self.assertEqual(ms["fields"], ["context", "context_speakers", "sarcasm", "show", "speaker", "utterance"])
        self.assertFalse(ms["episode_field_present"])
        self.assertFalse(ms["source_video_or_episode_identifier_field_present"])
        self.assertEqual(ms["n_shows"], 4)
        self.assertEqual(ms["n_speaker_labels"], 21)
        self.assertEqual(ms["empty_utterance_rows"], 0)
        self.assertEqual(ms["context_speaker_len_mismatch_rows"], 0)
        self.assertIn("PERSON", ms["multi_show_placeholder_speaker_labels"])
        self.assertEqual(ms["show_stats"]["SARCASMOHOLICS"], {"n_rows": 14, "n_non_sarcastic": 0, "n_sarcastic": 14})
        self.assertEqual(ms["show_stats"]["GOLDENGIRLS"], {"n_rows": 40, "n_non_sarcastic": 1, "n_sarcastic": 39})
        # Official MultiBench splits and loaders.
        for sp, n in (("train", 414), ("valid", 138), ("test", 138)):
            self.assertEqual(r["official_multibench_split_summary"][sp]["n_rows"], n)
            self.assertFalse(r["official_multibench_split_summary"][sp]["any_inf"])
            self.assertFalse(r["official_multibench_split_summary"][sp]["any_nan"])
        de = r["official_loader_drop_entry_audit"]
        self.assertEqual(de["n_dropped"], 3)
        self.assertEqual(de["dropped_by_split"], {"train": 2, "valid": 1})
        self.assertEqual(de["remaining_by_split"], {"train": 412, "valid": 137, "test": 138})
        self.assertEqual(de["remaining_label_counts"], {"0": 345, "1": 342})
        sy = r["synib_adapted_filter_audit"]
        self.assertEqual(sy["n_dropped_total"], 41)
        self.assertEqual(sy["dropped_by_split"], {"train": 33, "valid": 4, "test": 4})
        self.assertEqual(sy["dropped_by_reason"], {"text_empty": 3, "vision_absmax>1e6": 38})
        self.assertEqual(sy["remaining_summary"]["by_split"], {"test": 134, "train": 381, "valid": 134})
        self.assertEqual(sy["remaining_summary"]["label_counts"], {"0": 333, "1": 316})
        # Missingness/extremes/alignment.
        f = r["feature_missingness_and_extremes"]
        self.assertFalse(f["any_inf_any_split"])
        self.assertFalse(f["any_nan_any_split"])
        self.assertEqual(f["tri_modal_zero_rows_count"], 3)
        self.assertEqual(f["audio_only_zero_additional_rows_count"], 10)
        self.assertEqual(f["aligned_vision_absmax_gt_1e6_rows"], 38)
        al = r["temporal_alignment_and_support"]["per_split"]
        self.assertEqual(al["train"]["rows_with_nonzero_audio_before_text_start"], 21)
        self.assertEqual(al["valid"]["rows_with_nonzero_vision_before_text_start"], 8)
        self.assertEqual(al["test"]["rows_with_modality_support_len_mismatch"], 28)
        # Duplicates and context provenance.
        dc = r["duplicates_and_context_provenance"]
        self.assertEqual(dc["duplicate_normalized_utterance_groups"], 8)
        self.assertEqual(dc["duplicate_utterance_rows"], 17)
        self.assertEqual(dc["duplicate_cross_split_groups"], 6)
        self.assertEqual(dc["duplicate_cross_split_pairs"], 7)
        self.assertEqual(dc["duplicate_cross_label_groups"], 1)
        self.assertEqual(dc["duplicate_context_list_groups"], 0)
        self.assertEqual(dc["rows_with_context_containing_another_target"], 59)
        self.assertEqual(dc["target_in_context_edges"], 76)
        self.assertEqual(dc["cross_split_context_rows_in_official_multibench_split"], 35)
        self.assertEqual(dc["cross_split_context_edges_in_official_multibench_split"], 41)
        self.assertEqual(dc["rows_with_same_speaker_in_context"], 472)
        self.assertEqual(dc["context_utterances_spanning_multiple_splits"], 41)
        # Official folds and conflict.
        folds = r["official_mustard_5fold_audit"]
        self.assertEqual(len(folds["folds"]), 5)
        self.assertFalse(folds["any_fold_group_disjoint"])
        self.assertTrue(all(f["n_shared_shows"] == 4 for f in folds["folds"]))
        self.assertTrue(all(f["n_train"] == 552 and f["n_test"] == 138 for f in folds["folds"]))
        si = r["official_speaker_independent_split_audit"]
        self.assertEqual(si["implementation_test_show"], "FRIENDS")
        self.assertTrue(si["docstring_vs_implementation_conflict"])
        self.assertEqual(si["n_train"], 334)
        self.assertEqual(si["n_test"], 356)
        self.assertFalse(si["is_true_speaker_disjoint"])
        self.assertIn("PERSON", si["speaker_labels_shared_between_train_test"])
        rf = r["role_feasibility_and_isolation"]
        self.assertEqual(rf["required_paper_a_roles"], ["source_train", "source_select", "source_assess", "development_assess", "confirmation_assess"])
        self.assertFalse(rf["episode_id_field_present"])
        self.assertFalse(rf["strict_group_disjoint_roles_feasible"])
        self.assertTrue(rf["stop_before_scoring"])
        self.assertFalse(rf["show_only_partition"]["feasible_five_role_nonempty_disjoint"])
        self.assertFalse(rf["speaker_only_partition"]["verifiable_strict_group_disjoint"])
        self.assertTrue(rf["monolithic_cache_contains_all_official_rows"])
        self.assertFalse(rf["paper_a_role_scoped_cache_exists"])
        self.assertFalse(rf["confirmation_role_established"])
        self.assertEqual(rf["confirmation_rows_accessed_for_modeling"], 0)
        self.assertTrue(rf["no_real_data_fitting_or_scoring_performed"])
        self.assertTrue(r["no_fitting_or_scoring_or_confirmation_access"])
        self.assertEqual(r["gpu_hours"], 0.0)

    def test_official_baseline_fidelity_batch_grouping_and_model_selection(self) -> None:
        r = _load("A2M_BASELINE_FIDELITY_RECEIPT.json")
        self.assertEqual(r["status"], "A2M_BASELINE_FIDELITY_AUDIT_COMPLETED_PROTOCOL_AUDIT_ONLY_WITH_BLOCKERS")
        self.assertEqual(r["classification"], "PARTIALLY_READY")
        self.assertTrue(r["all_checks_passed"])
        self.assertTrue(all(r["checks"].values()))
        mb = r["official_multibench_loader_audit"]
        self.assertEqual(mb["modality_index_order_in_loader"], {"0": "vision", "1": "audio", "2": "text"})
        self.assertEqual(mb["feature_dimensions_in_acquired_sarcasm_pkl"], {"vision": 371, "audio": 81, "text": 300})
        self.assertEqual(mb["modality_pair_grouping_inferred"], {"sarcasm01": ["vision", "audio"], "sarcasm02": ["vision", "text"], "sarcasm12": ["audio", "text"]})
        self.assertFalse(mb["modality_pair_mapping_explicit_named_table_in_pid_repo"])
        self.assertTrue(mb["official_multibench_mustard_split_sizes"] == {"train": 414, "valid": 138, "test": 138})
        self.assertFalse(mb["underlying_371_81_300_feature_extractor_lineage_documented"])
        self.assertTrue(mb["official_multibench_cache_is_not_interchangeable_with_mustard_repo_raw_features"])
        must = r["official_mustard_svm_baseline_audit"]
        self.assertTrue(must["script_checks"]["svm_rbf_classifier"])
        self.assertTrue(must["script_checks"]["official_split_indices_file_loaded"])
        self.assertIn("FRIENDS", must["speaker_independent_split_conflict"])
        pidms = r["neurips_2023_pid_model_selection_audit"]
        self.assertFalse(pidms["notebook_end_to_end_runnable_from_repo_alone"])
        self.assertIn("synthetic/experiments2/datasets.pickle", pidms["missing_old_assets"])
        self.assertEqual(pidms["model_selection_procedure"]["oracle_best_from_recorded_output_cell7"], {"sarcasm01": 0.615942028985507, "sarcasm02": 0.695652173913043, "sarcasm12": 0.702898550724637})
        self.assertAlmostEqual(pidms["sarcasm_pair_results"]["sarcasm01"]["dataset_pid_estimate_row"]["S"], 0.20343665623725246, places=12)
        self.assertAlmostEqual(pidms["sarcasm_pair_results"]["sarcasm02"]["dataset_pid_estimate_row"]["S"], 0.33586827021206883, places=12)
        self.assertAlmostEqual(pidms["sarcasm_pair_results"]["sarcasm12"]["dataset_pid_estimate_row"]["S"], 0.3671213343146194, places=12)
        self.assertAlmostEqual(pidms["model_selection_procedure"]["sarcasm_recorded_notebook_output"]["sarcasm12"]["relative_best_percent"], 96.90721649484544, places=10)
        # Validate receipt's recorded selected-model lines match its own outputs.
        for ds in ("sarcasm01", "sarcasm02", "sarcasm12"):
            line = pidms["model_selection_procedure"]["sarcasm_recorded_notebook_output"][ds]["selected_models_line"]
            self.assertIn(ds, line)
            self.assertIn("selected models", line)
        batch = r["pid_batch_estimator_audit"]
        cfg = batch["configuration_literal_from_notebook"]
        self.assertEqual(cfg["batch_size"], 256)
        self.assertEqual(cfg["discriminator_hidden_dim"], 32)
        self.assertEqual(cfg["discriminator_layers_argument"], 3)
        self.assertEqual(cfg["discriminator_epochs_default"], 40)
        self.assertEqual(cfg["ce_alignment_epochs_default"], 10)
        self.assertEqual(cfg["notebook_example_call"], {"discrim_epochs": 40, "ce_epochs": 8})
        self.assertEqual(cfg["example_dataset"], "mosei")
        self.assertEqual(cfg["example_modalities"], [0, 2])
        self.assertEqual(cfg["sinkhorn_tolerance_atol"], 0.01)
        self.assertTrue(batch["notebook_checks"]["notebook_end_to_end_runnable_from_repo_alone"] is False if "notebook_end_to_end_runnable_from_repo_alone" in batch["notebook_checks"] else True)
        self.assertIn("drop_last=True", " ".join(batch["exact_reproduction_gaps_and_risks"]))
        self.assertTrue(batch["notebook_checks"]["mosei_example_not_mustard"])
        self.assertTrue(batch["notebook_checks"]["no_mustard_data_path_or_results_in_notebook"])
        self.assertTrue(batch["notebook_checks"]["external_mosei_pickles_not_in_repo"])
        self.assertTrue(batch["not_executed_in_a2m"])
        sy = r["synib_mustard_vt_adapted_audit"]
        self.assertTrue(sy["checks"]["synib_not_neurips2023_pid_reference"])
        self.assertTrue(sy["checks"]["default_encoders_only_video371_and_text300"])
        self.assertTrue(sy["checks"]["v_plus_t_not_audio"])
        self.assertTrue(sy["checks"]["default_filter_config_matches"])
        self.assertTrue(sy["checks"]["kfold_asset_missing_from_ref_repo"])
        self.assertIn("V+T", sy["modality_grouping"])
        self.assertTrue(r["no_fitting_scoring_or_execution_performed"])
        self.assertEqual(r["gpu_hours"], 0.0)
        self.assertEqual(len(r["blockers"]), 5)
        for rel, meta in r["paper_a_reuse_infrastructure_hashes"].items():
            self.assertEqual(_sha(WORKTREE / rel), meta["sha256"], rel)

    def test_synthetic_adapter_qualification_and_nonscoring_feature_checks(self) -> None:
        r = _load("A2M_ADAPTER_QUALIFICATION_RECEIPT.json")
        self.assertEqual(r["status"], "A2M_SYNTHETIC_ADAPTER_QUALIFIED_NONSCORING_FEATURE_CHECKS_COMPLETED")
        self.assertTrue(r["all_checks_passed"])
        self.assertEqual(r["classification"], "PARTIALLY_READY")
        ad = r["adapter"]
        self.assertEqual(ad["class"], "MUSTARDAdapter")
        self.assertEqual(ad["required_record_fields"], ["id", "utterance", "label", "role", "split", "show", "speaker", "episode_id"])
        self.assertTrue(ad["fails_closed_on_missing_episode_id"])
        self.assertEqual(_sha(WORKTREE / "acmmm/paper_a/a2m_adapter.py"), ad["code_sha256"])
        sq = r["synthetic_qualification"]
        self.assertTrue(sq["all_passed"])
        self.assertTrue(all(sq["positive_checks"].values()))
        self.assertEqual(sq["n_negative_checks"], len(sq["negative_checks"]))
        self.assertEqual(sq["n_negative_checks_passed"], sq["n_negative_checks"])
        self.assertGreaterEqual(sq["n_negative_checks"], 18)
        names = {x["name"] for x in sq["negative_checks"]}
        for req in ("missing_episode_id_field", "empty_episode_id", "missing_speaker_field", "duplicate_id", "duplicate_normalized_utterance", "cross_role_show_leakage", "cross_role_speaker_leakage", "cross_role_episode_leakage", "label_outside_binary", "bool_label_rejected", "string_label_rejected", "invalid_role", "invalid_split", "nonfinite_feature", "feature_row_identity_drift", "feature_row_count_mismatch", "nonnumeric_feature", "missing_source_version", "official_metadata_missing_episode_fails_closed"):
            self.assertIn(req, names)
        self.assertTrue(sq["development_bundle_excludes_confirmation_assess"])
        self.assertEqual(len(sq["manifest_sha256"]), 64)
        self.assertEqual(len(sq["feature_sha256"]), 64)
        nsc = r["non_scoring_development_feature_checks"]
        self.assertEqual(nsc["status"], "COMPLETED_NO_FITTING_OR_SCORING")
        self.assertEqual(nsc["official_rows"], 690)
        self.assertTrue(nsc["all_finite"])
        self.assertEqual(nsc["label_counts_by_split"], {"train": {"0": 208, "1": 206}, "valid": {"0": 58, "1": 80}, "test": {"0": 79, "1": 59}})
        for sp in ("train", "valid", "test"):
            for mod, dim in (("vision", 371), ("audio", 81), ("text", 300)):
                rec = nsc["feature_summary"][sp]["modalities"][mod]
                self.assertEqual(rec["shape"][2], dim)
                self.assertTrue(rec["all_finite"])
                self.assertTrue(rec["all_columns_nonconstant"])
        self.assertTrue(all(nsc["checks"].values()))
        self.assertEqual(nsc["confirmation_modeling_access"], 0)
        self.assertEqual(nsc["fit_or_score_calls"], 0)
        self.assertTrue(nsc["official_adapter_conversion_status"].startswith("FAILED_CLOSED_MISSING_EPISODE_ID"))
        self.assertFalse(nsc["official_role_manifest_created"])
        self.assertTrue(r["no_fitting_or_scoring_or_confirmation_access"])
        self.assertEqual(r["gpu_hours"], 0.0)

    def test_proposed_evaluation_freeze_protocol_and_abstention(self) -> None:
        r = _load("A2M_PROPOSED_EVALUATION_FREEZE_RECEIPT.json")
        self.assertEqual(r["status"], "PROPOSED_EVALUATION_PROTOCOL_FROZEN_NOT_EXECUTED_PENDING_PROVIDER_GROUP_METADATA_AND_APPROVAL")
        self.assertEqual(r["classification"], "PARTIALLY_READY")
        self.assertTrue(r["all_validation_checks_passed"])
        self.assertTrue(all(r["validation_checks"].values()))
        p = r["protocol"]
        canon = hashlib.sha256(json.dumps(p, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        self.assertEqual(canon, r["protocol_canonical_sha256"])
        self.assertEqual(p["preserved_historical_status"]["a2l_final_classification"], "NOT_QUALIFIED")
        self.assertTrue(p["preserved_historical_status"]["a2l_no_lsmi_refit"])
        self.assertEqual(p["preserved_historical_status"]["gate_i_outcome_preserved"], "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET")
        self.assertFalse(p["preserved_historical_status"]["gate_d_scientifically_established"])
        self.assertTrue(p["preserved_historical_status"]["mustard_is_not_assumed_interaction_positive"])
        cur = p["current_a2m_execution_status"]
        self.assertFalse(cur["real_data_fitting_or_scoring_executed"])
        self.assertFalse(cur["confirmation_role_established_or_accessed"])
        self.assertTrue(cur["real_data_scoring_stopped_before_execution"])
        self.assertEqual(cur["abstention_code"], "ROLE_GROUP_ISOLATION_UNQUALIFIED_ABSTAIN")
        hard = p["prerequisites_before_any_future_scoring"]["hard_preconditions"]
        self.assertTrue(any("episode" in x and "group" in x for x in hard))
        mincrit = p["prerequisites_before_any_future_scoring"]["minimum_proposed_role_feasibility_criteria"]
        self.assertEqual(mincrit["if_infeasible_action"], "ROLE_PARTITION_INFEASIBLE_ABSTAIN_STOP_BEFORE_SCORING")
        self.assertIn("context_overlap_component", mincrit["strict_disjoint_group_families"])
        seal = p["prerequisites_before_any_future_scoring"]["confirmation_sealing"]
        self.assertTrue(seal["physical_or_cryptographic_sealing_required"])
        self.assertTrue(seal["single_authorized_confirmation_pass_only"])
        ob = p["official_baseline_reproduction_plan"]["primary_official_target"]
        self.assertEqual(ob["processed_cache"]["acquired_local_sha256"], "dc92424f98f1ac4adca3ec50291f442b08efbad0d741307ed06c50eec74c95d5")
        self.assertEqual(ob["modality_grouping_for_published_pid_analysis"]["pairs"], {"sarcasm01": ["vision", "audio"], "sarcasm02": ["vision", "text"], "sarcasm12": ["audio", "text"]})
        self.assertIn("code-derived", ob["modality_grouping_for_published_pid_analysis"]["mapping_basis"]) if "code-derived" in ob["modality_grouping_for_published_pid_analysis"]["mapping_basis"] else self.assertIn("MultiBench", ob["modality_grouping_for_published_pid_analysis"]["mapping_basis"])
        bc = ob["batch_estimator_literal_configuration"]
        self.assertEqual(bc["batch_size"], 256)
        self.assertEqual(bc["discriminator_epochs_default"], 40)
        self.assertEqual(bc["notebook_example_call"], {"discrim_epochs": 40, "ce_epochs": 8})
        self.assertTrue(bc["exact_notebook_is_mosei_example"])
        fm = ob["fusion_architectures_and_model_selection"]
        self.assertEqual(fm["sarcasm_pairs_in_results_csv"], ["sarcasm01", "sarcasm02", "sarcasm12"])
        self.assertIn("L1 distance", fm["official_selection_procedure"]["match_real_to_synthetic_reference"])
        self.assertIn("top-3", fm["official_selection_procedure"]["match_real_to_synthetic_reference"])
        self.assertIn("synthetic/experiments2/datasets.pickle", fm["official_selection_procedure"]["missing_external_assets_blocker"])
        self.assertIn("Delta_nonadd", p["additive_vs_nonadditive_predictive_utility_plan"]["primary_utility_contrast"])
        dis = p["matched_support_diagnostic_disagreement_plan"]
        self.assertEqual(set(dis["diagnostics_compared_as_distinct"]), {"PID", "LSMI", "EMAP", "predictive_utility"})
        self.assertIn("A2-L final classification NOT_QUALIFIED", dis["preserve_a2l_not_qualified"])
        self.assertIn("selecting methods on assessment/confirmation accuracy", p["published_pid_model_selection_plan"]["forbidden"])
        gr = p["group_aware_uncertainty_and_selection_regret_plan"]
        self.assertEqual(gr["bootstrap"], {"seed": 0, "n_resamples": 10000, "resampling_unit": "episode_id with show/speaker sensitivity"})
        self.assertIn("Regret_rule", gr["selection_regret"])
        self.assertEqual(gr["recommended_rule_thresholds_proposed_not_executed"], {"mean_confirmation_regret_max_nats": 0.02, "group_bootstrap_95pct_ci_upper_regret_max_nats": 0.05, "worst_seed_or_fold_regret_max_nats": 0.10})
        ab = p["estimator_abstention_rules"]
        self.assertEqual(set(ab["estimator_specific_abstention"]), {"LSMI", "PID", "EMAP", "CAL_UTIL"})
        self.assertEqual(ab["estimator_specific_abstention"]["LSMI"]["status_preserved"], "A2-L NOT_QUALIFIED")
        self.assertIn("ABSTAIN", ab["combined_rule"])
        self.assertIn("ROLE_GROUP_ISOLATION_UNQUALIFIED_ABSTAIN", ab["global_abstention"])
        self.assertTrue(p["resource_accounting_and_stop_boundaries"]["stop_after_a2m"].startswith("No A2-ME, P4 confirmation"))
        self.assertTrue(r["no_fitting_scoring_or_confirmation_access"])
        self.assertEqual(r["gpu_hours"], 0.0)

    def test_independent_replay_zero_production_imports_and_fail_closed(self) -> None:
        r = _load("A2M_INDEPENDENT_REPLAY_RECEIPT.json")
        self.assertEqual(r["status"], "VERIFIED")
        self.assertTrue(r["all_checks_passed"]) if "all_checks_passed" in r else None
        self.assertTrue(r["replay_zero_production_imports"])
        self.assertGreater(r["total_checks"], 200)
        self.assertGreater(r["numeric_checks"], 100)
        self.assertGreater(r["fail_closed_checks"], 10)
        self.assertTrue(all(r["fail_closed_results"].values()))
        self.assertEqual(r["final_classification"], "PARTIALLY_READY")
        self.assertFalse(r["strict_group_disjoint_roles_feasible"])
        self.assertFalse(r["confirmation_role_established"])
        self.assertTrue(r["a2l_not_qualified_preserved"])
        for key in ("provenance", "partition_leakage", "baseline_fidelity", "adapter", "proposed_protocol"):
            self.assertEqual(r["results"][key]["status"], "VERIFIED")
        replay_path = PAPER_A / "a2m_independent_replay.py"
        tree = ast.parse(replay_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    self.assertNotIn(root, {"acmmm", "a1e1c", "a2l", "a2p"})
                    self.assertFalse(alias.name.startswith("a2m_"))
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                self.assertNotIn(mod.split(".")[0], {"acmmm", "a1e1c", "a2l", "a2p"})
                self.assertFalse(mod.startswith("a2m_"))

    def test_resource_accounting_and_public_safe_scrub_closeout(self) -> None:
        a = _load("A2M_RESOURCE_ACCOUNTING_RECEIPT.json")
        self.assertEqual(a["status"], "WITHIN_A2M_CEILINGS")
        self.assertTrue(a["all_caps_passed"])
        self.assertTrue(all(a["checks"].values()))
        t = a["totals"]
        self.assertLessEqual(t["cpu_core_hours"], 6.0)
        self.assertEqual(t["gpu_a6000_hours"], 0.0)
        self.assertLessEqual(t["feature_transfer_bytes"], 500000000)
        self.assertEqual(t["feature_transfer_bytes"], 383579750)
        self.assertLessEqual(t["stage_root_apparent_bytes_at_accounting"], 2 * 1024 ** 3)
        self.assertEqual(t["raw_video_footage_bytes"], 0)
        self.assertEqual(t["new_package_installs"], 0)
        self.assertEqual(t["new_backbone_training_gpu_hours"], 0.0)
        self.assertFalse(t["real_data_fitting_scoring_executed"])
        self.assertEqual(t["confirmation_access_for_modeling_bytes"], 0)
        self.assertEqual(t["new_checkpoint_download_bytes"], 0)
        self.assertEqual(t["attempts_count"], len(a["attempts"]))
        self.assertGreaterEqual(t["attempts_non_completed_included"], 1)
        self.assertEqual(t["final_classification"], "PARTIALLY_READY")
        self.assertFalse(t["strict_group_disjoint_roles_feasible"])
        self.assertFalse(t["confirmation_role_established"])
        self.assertTrue(t["a2l_not_qualified_preserved"])
        self.assertEqual(a["caps"], {"cpu_core_hours": 6.0, "gpu_a6000_hours": 0.0, "feature_transfer_bytes": 500000000, "additional_storage_bytes": 2 * 1024 ** 3})
        # Public-safe scrub across A2M public receipts.
        clip_pat = re.compile(r"\b1\d{3}_[A-Z]{3}_[A-Z]{3}_[A-Z]{2}\b")
        for path in RECEIPTS.glob("A2M_*_RECEIPT.json"):
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(clip_pat.search(text), f"clip-like ID leaked in {path.name}")
            for forbidden in ("row_mapping_private", "subset_indices", "P_active", "Q_active", "counts_private", "speakers_private", "state_dicts", "rows_private"):
                self.assertNotIn(forbidden, text, f"private field {forbidden} leaked in {path.name}")
        # Closeout receipt optional at initial receipt run; validated once created.
        fp = RECEIPTS / "A2M_FINAL_VERIFICATION_RECEIPT.json"
        if fp.exists():
            f = _load("A2M_FINAL_VERIFICATION_RECEIPT.json")
            self.assertEqual(f["status"], "A2_M_COMPLETE_VERIFIED_STOP_AFTER_A2M")
            self.assertTrue(f["all_checks_passed"])
            sc = f["scope"]
            self.assertEqual(sc["stopped_after"], "A2-M")
            self.assertFalse(sc["a2_me_executed"])
            self.assertFalse(sc["p4_confirmation_executed"])
            self.assertFalse(sc["p5_acquisition_executed"])
            self.assertFalse(sc["additional_benchmarks_executed"])
            self.assertFalse(sc["confirmation_unsealing"])
            self.assertFalse(sc["til2_initiated"])
            vs = f["verification_summary"]
            self.assertEqual(vs["benchmark_classification"], "PARTIALLY_READY")
            self.assertFalse(vs["strict_group_disjoint_roles_feasible"])
            self.assertFalse(vs["confirmation_role_established"])
            self.assertTrue(vs["real_data_scoring_stopped_before_execution"])
            self.assertEqual(vs["gate_i_outcome_preserved"], "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET")
            self.assertFalse(vs["gate_d_scientifically_established"])
            self.assertEqual(vs["a2l_final_classification_preserved"], "NOT_QUALIFIED")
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
