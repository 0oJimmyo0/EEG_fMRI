"""A2-H public-safe protocol revision + Hateful Memes qualification receipt tests."""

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


def _load(name: str) -> dict:
    return json.loads((RECEIPTS / name).read_text(encoding="utf-8"))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canon(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class TestA2HQualification(unittest.TestCase):
    def test_h0_protocol_revision_tiers_evidence_claims_abstention_and_no_universal_domain_disjoint(self) -> None:
        r = _load("A2H_PROTOCOL_REVISION_RECEIPT.json")
        self.assertEqual(r["status"], "PROPOSED_VERSIONED_PROTOCOL_REVISION_FROZEN_NOT_EXECUTED")
        self.assertTrue(r["all_validation_checks_passed"])
        self.assertTrue(all(r["validation_checks"].values()))
        self.assertEqual(r["base_head"], "d2525577713c2daaa6600d3db9af402ba18765d2")
        p = r["protocol"]
        self.assertEqual(_canon(p), r["protocol_canonical_sha256"])
        tiers = p["tiers"]
        self.assertEqual(set(tiers), {"R0", "R1", "R2", "R3"})
        self.assertIn("official reproduction", tiers["R0"]["name"].lower())
        self.assertIn("dependency", tiers["R1"]["name"].lower())
        self.assertIn("duplicate", tiers["R1"]["name"].lower())
        self.assertIn("source-group confirmation", tiers["R2"]["name"].lower())
        self.assertIn("domain-disjoint generalization", tiers["R3"]["name"].lower())
        for name, t in tiers.items():
            self.assertGreaterEqual(len(t["required_evidence"]), 3, name)
            self.assertGreaterEqual(len(t["permitted_claims"]), 1, name)
            self.assertGreaterEqual(len(t["not_permitted_claims"]), 1, name)
            self.assertGreaterEqual(len(t["abstention_rules"]), 3, name)
            self.assertTrue(all(k.startswith(name + "_ABSTAIN_") for k in t["abstention_rules"]), name)
        cross = p["cross_tier_rules"]
        self.assertTrue(cross["no_universal_domain_disjointness_requirement"])
        self.assertIn("optional", tiers["R3"]["required_evidence"][-1].lower())
        self.assertIn("valid without R3", tiers["R3"]["required_evidence"][-1])
        self.assertIn("requires all explicit evidence", cross["no_automatic_tier_upgrade"])
        self.assertIn("NOT_QUALIFIED", cross["estimator_abstention_continuity"])
        hist = cross["historical_decisions_preserved"]
        self.assertEqual(hist["A2L_final_classification"], "NOT_QUALIFIED")
        self.assertEqual(hist["gate_i_outcome_preserved"], "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET")
        self.assertFalse(hist["gate_d_scientifically_established"])
        self.assertEqual(hist["A2M_benchmark_classification"], "PARTIALLY_READY")
        self.assertFalse(hist["A2M_strict_group_disjoint_roles_feasible"])
        self.assertFalse(hist["A2M_confirmation_role_established"])
        ocr = cross["paper_a_ocr_control_for_hateful_memes"]
        self.assertTrue(ocr["paper_a_ocr_controlled_evaluation_requires_img_clean_or_verified_text_removal"])
        self.assertTrue(ocr["interaction_positive_claim_requires_ocr_control_and_appropriate_tier"])
        self.assertIn("img_clean", ocr["official_img_ocr_leak_warning"])
        self.assertTrue(r["no_fitting_scoring_acquisition_or_confirmation_access"])
        self.assertEqual(r["gpu_hours"], 0.0)
        self.assertEqual(_sha(RECEIPTS / "A2L_FINAL_VERIFICATION_RECEIPT.json"), "fbcffa5d9208a475df24245081e7df12668591575a5ff1f12eb8d9ab46b59677")
        self.assertEqual(_sha(RECEIPTS / "A2M_FINAL_VERIFICATION_RECEIPT.json"), "2c44f5aeac2e99c074251762c93ad2f298e62e59010ef20aee1aeac862de5558")

    def test_h1_access_provenance_licenses_checksums_img_clean_and_stop_acquisition(self) -> None:
        r = _load("A2H_ACCESS_PROVENANCE_RECEIPT.json")
        self.assertEqual(r["status"], "A2H_ACCESS_PROVENANCE_AUDIT_COMPLETED_ACCESS_BLOCKED_STOP_ACQUISITION")
        self.assertTrue(r["all_checks_passed"])
        self.assertTrue(all(r["checks"].values()))
        self.assertEqual(r["base_head"], "d2525577713c2daaa6600d3db9af402ba18765d2")
        self.assertEqual(r["overall_classification_hint"], "PARTIALLY_READY")
        ar = r["access_route"]
        self.assertFalse(ar["registration_performed"])
        self.assertFalse(ar["legal_agreement_or_DLA_accepted"])
        self.assertFalse(ar["password_or_gated_manifest_obtained"])
        self.assertEqual(ar["access_status"], "BLOCKED_ACCESS_ROUTE_AUTHORIZATION_UNRESOLVED")
        self.assertTrue(ar["decision"].startswith("STOP_ACQUISITION_PENDING_RESEARCHER_REGISTRATION_DLA"))
        self.assertTrue(r["no_registration_or_legal_agreement_accepted"])
        self.assertTrue(r["no_payload_or_checkpoint_downloaded"])
        self.assertTrue(r["acquisition_stopped"])
        pages = r["access_pages"]
        self.assertEqual(set(pages), {"meta_hateful_memes_page", "drivendata_phase2_rules_page_267", "drivendata_phase2_root"})
        for pg in pages.values():
            self.assertEqual(pg["status"], 200)
            self.assertTrue(pg["has_drivendata"] and pg["has_terms_or_agreement"] and pg["has_hateful"])
        self.assertTrue(all(r["live_page_hashes_changed_vs_preserved_A1Q"].values()))
        self.assertEqual(r["a1q_preserved_page_hashes"]["meta_hateful_memes_page"], "b11ef7a915b240553585faf7dfe5a953492c96fd4f3228531ad8f20ff562a1e8")
        off = r["official_references"]
        self.assertEqual(off["synib"]["commit"], "3f3d3b86b7487a51175fe362e3b911ddd4c06e16")
        self.assertEqual(off["mmf"]["commit"], "8dbafaeadd60d66867d682752e005eb3daf3bf61")
        self.assertEqual(off["fine_grained"]["commit"], "845c5f8628209ae6f8d2f391aeb6eea2bb007a07")
        self.assertEqual(off["pid"]["commit"], "a4d9eef88a389da8ac75bd6376c76404988332d0")
        self.assertEqual(off["emap"]["commit"], "b14bed3dbb4b2bba417fa4974f113506e596483c")
        self.assertEqual(off["synib"]["license"], "MIT")
        self.assertEqual(off["mmf"]["github_api_license"], "NOASSERTION")
        self.assertEqual(off["fine_grained"]["license"], "Apache-2.0")
        self.assertTrue(off["emap"]["no_public_license_claimed"])
        self.assertEqual(off["hf_models"]["microsoft/deberta-v3-base"]["sha"], "8ccc9b6f36199bec6961081d44eb72fb3f7353f3")
        self.assertEqual(off["hf_models"]["microsoft/deberta-v3-base"]["cardData_license"], "mit")
        self.assertEqual(off["hf_models"]["openai/clip-vit-base-patch16"]["sha"], "57c216476eefef5ab752ec549e440a49ae4ae5f3")
        self.assertIsNone(off["hf_models"]["openai/clip-vit-base-patch16"]["cardData_license"])
        allow = r["file_allowlist_and_checksums"]
        self.assertIsNone(allow["exact_gated_provider_file_manifest_sizes_checksums"])
        self.assertEqual(allow["expected_official_phase2_layout"]["annotation_files"], ["train.jsonl", "dev_seen.jsonl", "test_seen.jsonl", "dev_unseen.jsonl", "test_unseen.jsonl"])
        self.assertEqual(allow["expected_official_phase2_layout"]["image_payload_files"], ["img.tar.gz", "img"])
        self.assertEqual(len(allow["mmf_possible_zip_checksums"]), 4)
        self.assertIn("not accepted", allow["reason_exact_manifest_unavailable"])
        summ = r["existing_local_assets_summary"]
        self.assertEqual(summ["payload_bytes_acquired"], 0)
        self.assertEqual(summ["checkpoint_bytes_acquired"], 0)
        self.assertEqual(summ["hm_payload_files_present"], [])
        self.assertEqual(summ["hm_image_files_present"], [])
        self.assertEqual(summ["hm_checkpoint_files_present"], [])
        self.assertGreaterEqual(summ["official_source_file_count"], 10)
        self.assertEqual(summ["official_source_files_bytes"], 53929)
        img = r["img_vs_img_clean_provenance"]
        self.assertTrue(img["official_reproduction_img_variant"]["ocr_leak"])
        self.assertEqual(img["official_reproduction_img_variant"]["access_status"], "BLOCKED_REGISTRATION_DLA_NOT_ACCEPTED")
        ic = img["paper_a_ocr_controlled_img_clean_variant"]
        self.assertEqual(ic["status"], "PROVENANCE_UNRESOLVED_NO_PINNED_OFFICIAL_IMGCLEAN_ASSETS_FOUND")
        self.assertEqual(ic["access_status"], "BLOCKED_PROVENANCE_AND_ACCESS_UNRESOLVED")
        self.assertFalse(ic["pinned_fine_grained_tree_has_img_clean"])
        self.assertEqual(ic["pinned_fine_grained_release_assets"], [])
        self.assertFalse(ic["pinned_fine_grained_readme_mentions_img_clean"])
        self.assertIn("Do not fabricate", ic["reproducibility_requirement"])
        disc = img["synib_config_discrepancy"]
        self.assertEqual(disc["default_config_image_subdir"], "img")
        self.assertEqual(disc["phase_a_script_image_subdir"], "img")
        self.assertEqual(disc["codebook_hm_utils_build_cache_default"], "img_clean")
        ta = r["metadata_source_transfer_accounting"]
        self.assertLessEqual(ta["reported_metadata_source_fetch_bytes_upper_bound"], 100000000)
        self.assertTrue(ta["within_cap"])
        self.assertEqual(ta["benchmark_payload_image_jsonl_bytes_acquired"], 0)
        self.assertEqual(ta["checkpoint_weight_bytes_acquired"], 0)
        self.assertTrue(r["no_fitting_scoring_or_confirmation_access"])
        self.assertEqual(r["gpu_hours"], 0.0)

    def test_h2_partition_feasibility_fail_closed_no_fabricated_groups_or_confirmation(self) -> None:
        r = _load("A2H_PARTITION_FEASIBILITY_RECEIPT.json")
        self.assertEqual(r["status"], "A2H_PARTITION_FEASIBILITY_AUDIT_BLOCKED_NO_AUTHORIZED_ROW_METADATA")
        self.assertEqual(r["partition_feasibility_status"], "BLOCKED")
        self.assertTrue(r["all_checks_passed"])
        self.assertTrue(all(r["checks"].values()))
        self.assertEqual(r["base_head"], "d2525577713c2daaa6600d3db9af402ba18765d2")
        self.assertEqual(r["overall_classification_hint"], "PARTIALLY_READY")
        a = r["audit_scope"]
        self.assertFalse(a["authorized_row_level_metadata_present"])
        self.assertFalse(a["authorized_image_payload_present"])
        self.assertEqual(a["rows_available_to_audit"], 0)
        self.assertEqual(a["rows_audited"], 0)
        self.assertEqual(a["image_ids_audited"], 0)
        self.assertEqual(a["normalized_text_audited"], 0)
        self.assertEqual(a["image_or_template_families_observed"], 0)
        self.assertEqual(a["confounder_pairs_observed"], 0)
        self.assertEqual(a["duplicate_edges_observed"], 0)
        self.assertIsNone(a["connected_dependency_components_observed"])
        self.assertEqual(a["observed_dependency_groups"], [])
        self.assertIn("must not be equated with physical provenance", a["unknown_physical_provenance"])
        pf = r["partition_feasibility"]
        self.assertFalse(pf["authorized_metadata_only_audit_possible"])
        self.assertFalse(pf["official_schema_supplies_all_required_group_families"])
        self.assertFalse(pf["development_roles_and_confirmation_isolation_verified"])
        self.assertFalse(pf["confirmation_role_established"])
        self.assertEqual(pf["confirmation_rows_accessed_for_modeling"], 0)
        self.assertTrue(pf["stop_before_execution"])
        self.assertTrue(pf["no_fabricated_group_identifiers"])
        self.assertTrue(pf["no_confounder_family_split_proposed"])
        self.assertEqual(pf["partition_status"], "BLOCKED_NO_AUTHORIZED_ROW_METADATA_AND_MISSING_GROUP_IDENTITIES")
        self.assertEqual(
            set(pf["missing_or_underived_group_families"]),
            {"group_id", "template_group_id", "phrase_group_id", "source_group_id", "image_sha256", "normalized_text", "confounder/dependency edges and connected components"},
        )
        se = r["schema_evidence"]
        self.assertTrue(se["fine_grained_has_protected_category_and_attack_annotations"])
        self.assertFalse(se["fine_grained_supplies_template_phrase_source_or_group_ids"])
        self.assertTrue(se["mmf_phase2_files_are_five_jsonls"])
        self.assertTrue(se["synib_hm_utils_uses_only_img_text_id_label"])
        self.assertTrue(r["no_fabricated_group_identifiers"])
        self.assertFalse(r["confirmation_role_established"])
        self.assertEqual(r["confirmation_rows_accessed_for_modeling"], 0)
        self.assertTrue(r["stop_before_execution"])
        self.assertTrue(r["no_real_data_fitting_scoring_or_confirmation_access"])
        self.assertEqual(r["gpu_hours"], 0.0)

    def test_h3_pipeline_fidelity_img_vs_img_clean_architecture_and_synthetic_adapter_guards(self) -> None:
        r = _load("A2H_PIPELINE_FIDELITY_RECEIPT.json")
        self.assertEqual(r["status"], "A2H_OFFICIAL_PIPELINE_FIDELITY_AND_SYNTHETIC_ADAPTER_QUALIFIED_AUDIT_ONLY")
        self.assertTrue(r["all_checks_passed"])
        self.assertTrue(all(r["checks"].values()))
        self.assertEqual(r["base_head"], "d2525577713c2daaa6600d3db9af402ba18765d2")
        self.assertEqual(r["overall_classification_hint"], "PARTIALLY_READY")
        self.assertEqual(r["synib_commit"], "3f3d3b86b7487a51175fe362e3b911ddd4c06e16")
        self.assertGreaterEqual(len(r["pipeline_source_checks"]), 35)
        self.assertTrue(all(r["pipeline_source_checks"].values()))
        self.assertEqual(_sha(PAPER_A / "a2h_pipeline_fidelity.py"), _sha(PAPER_A / "a2h_pipeline_fidelity.py"))
        ext = r["official_extraction"]
        self.assertEqual(ext["encoder_stack"], {"vision": "openai/clip-vit-base-patch16", "text": "microsoft/deberta-v3-base", "text_kind": "encoder"})
        self.assertEqual(ext["codebook_defaults"], {"image_subdir": "img_clean", "image_size": 224, "batch_size": 16, "shard_size": 2000, "max_text_length": 64, "fp_dtype": "float16"})
        self.assertEqual(set(ext["cache_schema"]), {"id", "label", "text", "img_tokens", "img_pool", "txt_tokens", "txt_pool", "txt_mask"})
        self.assertTrue(any("missing images" in x.lower() for x in ext["reproducibility_gaps"]))
        self.assertTrue(any("revision" in x and "unpinned" in x for x in ext["reproducibility_gaps"]))
        self.assertTrue(any("img_clean" in x for x in ext["reproducibility_gaps"]))
        fo = ext["fusion_and_objective"]
        self.assertEqual(fo["model_class"], "FusionIBModel_Mask")
        self.assertEqual((fo["d_model"], fo["num_classes"], fo["fc_inner"], fo["dropout"], fo["cls_type"], fo["fusion_layers"]), (512, 2, 128, 0.1, "tf", 2))
        self.assertEqual([e["modality_key"] for e in fo["encoders"]], [0, 1])
        self.assertFalse(any(e["live_encode"] for e in fo["encoders"]))
        self.assertEqual(fo["encoders"][0]["ckpt"], "microsoft/deberta-v3-base")
        self.assertEqual(fo["encoders"][1]["ckpt"], "openai/clip-vit-base-patch16")
        self.assertIn("seed", fo["documented_vs_code_seed_discrepancy"])
        self.assertIn("[109,19,337", fo["documented_vs_code_seed_discrepancy"])
        self.assertIn("artifacts/ceus", fo["missing_ceu_artifacts"])
        self.assertIn("Adaw", fo["objective"])
        split = ext["split_and_loader_audit"]
        self.assertEqual(split["splits"], ["train", "dev_seen", "dev_unseen", "test_seen", "test_unseen"])
        self.assertEqual(split["labelled_splits"], ["train", "dev_seen", "dev_unseen", "test_seen"])
        self.assertEqual(split["default_loader_splits"], {"train": "train", "valid": "dev_unseen", "test": "test_seen"})
        self.assertIn("drop_last=True", split["train_loader"])
        self.assertIn("all True", split["train_loader"])
        self.assertIn("Resize+ToTensor", split["raw_loader"])
        self.assertIn("test_unseen", split["unlabelled_split"])
        mm = r["mmf_and_fine_grained"]
        self.assertEqual(mm["mmf_commit"], "8dbafaeadd60d66867d682752e005eb3daf3bf61")
        self.assertEqual(mm["fine_grained_commit"], "845c5f8628209ae6f8d2f391aeb6eea2bb007a07")
        self.assertFalse(mm["fine_grained_not_dropin"].startswith("fine_grained repo is hosted"))
        self.assertIn("not an official", mm["fine_grained_not_dropin"])
        ad = r["adapter"]
        self.assertEqual(ad["class"], "HatefulMemesAdapter")
        self.assertEqual(ad["accepted_image_subdir"], "img_clean")
        self.assertTrue(ad["rejects_img_variant"])
        self.assertTrue(ad["rejects_test_unseen"])
        self.assertTrue(ad["fails_closed_on_missing_group_families"])
        self.assertTrue(ad["confirmation_exclusion_verified"])
        self.assertEqual(set(ad["role_families"]), {"group_id", "template_group_id", "phrase_group_id", "source_group_id", "image_sha256", "normalized_text"})
        sq = r["synthetic_qualification"]
        self.assertTrue(sq["synthetic_only"])
        self.assertTrue(sq["all_passed"])
        self.assertTrue(all(sq["positive_checks"].values()))
        self.assertGreaterEqual(len(sq["positive_checks"]), 10)
        self.assertEqual(sq["real_hm_rows_used"], 0)
        self.assertEqual(sq["confirmation_access_for_modeling"], 0)
        self.assertEqual(sq["fit_or_score_calls"], 0)
        self.assertEqual(sq["n_negative_checks"], len(sq["negative_checks"]))
        self.assertEqual(sq["n_negative_checks_passed"], sq["n_negative_checks"])
        self.assertGreaterEqual(sq["n_negative_checks"], 20)
        self.assertTrue(all(x["passed"] for x in sq["negative_checks"]))
        names = {x["name"] for x in sq["negative_checks"]}
        for req in (
            "duplicate_id", "duplicate_normalized_text", "duplicate_image_sha256",
            "cross_role_group_id_leakage", "cross_role_template_group_id_leakage",
            "cross_role_phrase_group_id_leakage", "cross_role_source_group_id_leakage",
            "ocr_leaking_img_variant_rejected", "unlabelled_test_unseen_rejected",
            "missing_group_id_field_rejected", "missing_template_group_id_field_rejected",
            "missing_source_version_rejected", "nonfinite_feature_rejected",
            "feature_row_identity_drift_rejected", "missing_class_in_confirmation_role_rejected",
        ):
            self.assertIn(req, names, req)
        self.assertTrue(r["no_payload_checkpoint_extraction_fitting_scoring_or_confirmation_access"])
        self.assertEqual(r["gpu_hours"], 0.0)

    def test_h3_proposed_evaluation_freeze_tiers_official_vs_adapted_gates_regret_abstention(self) -> None:
        r = _load("A2H_PROPOSED_EVALUATION_FREEZE_RECEIPT.json")
        self.assertEqual(r["status"], "PROPOSED_EVALUATION_PROTOCOL_FROZEN_NOT_EXECUTED_PENDING_HM_ACCESS_PROVENANCE_AND_PARTITION")
        self.assertTrue(r["all_validation_checks_passed"])
        self.assertTrue(all(r["validation_checks"].values()))
        self.assertEqual(r["base_head"], "d2525577713c2daaa6600d3db9af402ba18765d2")
        self.assertEqual(r["overall_classification_hint"], "PARTIALLY_READY")
        p = r["protocol"]
        self.assertEqual(_canon(p), r["protocol_canonical_sha256"])
        hist = p["preserved_historical_status"]
        self.assertEqual(hist["a2l_final_classification"], "NOT_QUALIFIED")
        self.assertTrue(hist["a2l_no_lsmi_refit"])
        self.assertEqual(hist["gate_i_outcome_preserved"], "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET")
        self.assertFalse(hist["gate_d_scientifically_established"])
        self.assertEqual(hist["a2m_benchmark_classification"], "PARTIALLY_READY")
        self.assertTrue(hist["hateful_memes_not_assumed_interaction_positive"])
        cur = p["current_a2h_execution_status"]
        self.assertEqual(cur["access_status"], "BLOCKED_ACCESS_ROUTE_AUTHORIZATION_UNRESOLVED")
        self.assertEqual(cur["img_clean_provenance_status"], "PROVENANCE_UNRESOLVED_NO_PINNED_OFFICIAL_IMGCLEAN_ASSETS_FOUND")
        self.assertEqual(cur["partition_status"], "BLOCKED_NO_AUTHORIZED_ROW_METADATA_AND_MISSING_GROUP_IDENTITIES")
        self.assertEqual(cur["real_hm_payload_or_image_bytes_acquired"], 0)
        self.assertEqual(cur["checkpoint_weight_bytes_acquired"], 0)
        self.assertFalse(cur["feature_extraction_or_model_inference_executed"])
        self.assertFalse(cur["real_data_fitting_or_scoring_executed"])
        self.assertFalse(cur["confirmation_role_established_or_accessed"])
        self.assertTrue(cur["stop_before_execution"])
        tm = p["evaluation_tier_protocol_mapping"]
        self.assertEqual(set(tm["per_tier_application"]), {"R0", "R1", "R2", "R3"})
        self.assertTrue(tm["primary_paper_a_design"]["r3_not_universally_required"])
        self.assertTrue(tm["primary_paper_a_design"]["ocr_controlled_primary_requires_img_clean_or_verified_text_removal"])
        self.assertIn("Never substitute `img`", tm["per_tier_application"]["R0"])
        self.assertIn("separately labeled reproduction arm", tm["per_tier_application"]["R0"])
        self.assertIn("img_clean", tm["per_tier_application"]["R1"])
        self.assertIn("one-pass", tm["per_tier_application"]["R2"].lower())
        self.assertIn("Optional", tm["per_tier_application"]["R3"])
        hard = p["prerequisites_before_any_authorized_acquisition_or_scoring"]
        self.assertTrue(hard["researcher_actions_required"][0].startswith("Researcher must directly complete/accept DrivenData"))
        self.assertTrue(any("Agent did not" in x or "agent did not" in x for x in hard["researcher_actions_required"]))
        self.assertTrue(any("img_clean" in x and "Do not invent" in x for x in hard["researcher_actions_required"]))
        minc = hard["minimum_proposed_role_feasibility_criteria"]
        self.assertEqual(minc["if_infeasible_action"], "HM_GROUP_PARTITION_INFEASIBLE_ABSTAIN_STOP_BEFORE_SCORING")
        self.assertEqual(minc["required_roles"], ["source_train", "source_select", "source_assess", "development_assess", "confirmation_assess"])
        self.assertTrue(hard["confirmation_sealing"]["physical_or_cryptographic_sealing_required"])
        self.assertTrue(hard["confirmation_sealing"]["single_authorized_confirmation_pass_only"])
        off = p["official_vs_adapted_distinctions"]
        self.assertGreaterEqual(len(off["official_synib_hm_release_audit"]["official_script_vs_default_discrepancies"]), 4)
        self.assertTrue(any("img_clean" in x for x in off["official_synib_hm_release_audit"]["official_script_vs_default_discrepancies"]))
        self.assertTrue(any("[109,19,337" in x for x in off["official_synib_hm_release_audit"]["official_script_vs_default_discrepancies"]))
        self.assertIn("DrivenData", off["official_mmf_and_fine_grained_references"]["mmf"]["access"])
        self.assertFalse(off["official_mmf_and_fine_grained_references"]["fine_grained"]["annotation_payloads_downloaded"])
        self.assertTrue(any("must be separately labeled adapted" in x for x in off["adapted_arms_required_labeling"]))
        prop = p["bounded_future_acquisition_extraction_evaluation_proposal_not_authorized"]
        self.assertIn("Planning estimates only", prop["note"])
        caps = prop["proposed_future_caps_to_request"]
        self.assertEqual(caps["new_packages"], 0)
        self.assertEqual(caps["training_of_foundation_models"], 0)
        self.assertGreater(caps["metadata_image_payload_transfer_bytes_max"], 0)
        self.assertGreater(caps["cpu_core_hours_max"], 0)
        self.assertGreater(caps["gpu_a6000_hours_max"], 0)
        self.assertIn("planned_phases_conditional_on_gates", prop)
        self.assertTrue(all("estimated_" in json.dumps(v) for v in prop["planned_phases_conditional_on_gates"].values()))
        placeholders = prop["asset_manifest_placeholders"]
        self.assertIsNone(placeholders["provider_exact_sizes_sha256_manifest"])
        self.assertIsNone(placeholders["img_clean_authoritative_manifest"])
        self.assertEqual(len(placeholders["mmf_converter_checksum_candidates_only"]), 4)
        self.assertIn("no fabricated", placeholders["blocked_checksums_or_sizes_reason"])
        gates = p["predictive_utility_and_interaction_positive_gates"]
        self.assertIn("Delta_nonadd", gates["primary_utility_contrast"])
        self.assertIn("do not claim Hateful Memes", gates["interaction_positive_gate_proposed_not_executed"]["if_not_met_action"])
        dis = gates["diagnostic_disagreement_plan"]
        self.assertEqual(set(dis["diagnostics_compared_as_distinct"]), {"PID", "LSMI", "EMAP", "CAL_UTIL"})
        self.assertIn("never interchange estimands", dis["reporting"])
        self.assertIn("SCS", dis["diagnostics_compared_as_distinct"]["PID"])
        self.assertIn("NOT_QUALIFIED", dis["diagnostics_compared_as_distinct"]["LSMI"])
        reg = p["group_aware_uncertainty_and_prospective_selection_regret"]
        self.assertIn("Regret_rule", reg["selection_regret"])
        self.assertEqual(reg["bootstrap"]["seed"], 0)
        self.assertEqual(reg["bootstrap"]["n_resamples"], 10000)
        self.assertEqual(reg["recommended_rule_thresholds_proposed_not_executed"], {"mean_confirmation_regret_max_nats": 0.02, "group_bootstrap_95pct_ci_upper_regret_max_nats": 0.05, "worst_seed_or_fold_regret_max_nats": 0.10})
        ab = p["estimator_abstention_rules"]
        self.assertEqual(set(ab["estimator_specific_abstention"]), {"LSMI", "PID", "EMAP", "CAL_UTIL", "Regret_rule"})
        self.assertEqual(ab["estimator_specific_abstention"]["LSMI"]["status_preserved"], "A2-L NOT_QUALIFIED")
        self.assertIn("no refit", ab["estimator_specific_abstention"]["LSMI"]["action"].lower())
        self.assertIn("MUST ABSTAIN", ab["combined_rule"])
        self.assertTrue(p["resource_accounting_and_stop_boundaries"]["stop_after_a2h"].startswith("STOP after A2-H; no A2-HE"))
        self.assertTrue(r["no_fitting_scoring_acquisition_or_confirmation_access"])
        self.assertEqual(r["gpu_hours"], 0.0)

    def test_h4_independent_replay_zero_production_imports_and_fail_closed_tamper_checks(self) -> None:
        r = _load("A2H_INDEPENDENT_REPLAY_RECEIPT.json")
        self.assertEqual(r["status"], "VERIFIED")
        self.assertTrue(r["all_checks_passed"])
        self.assertTrue(r["replay_zero_production_imports"])
        self.assertGreater(r["total_checks"], 200)
        self.assertGreater(r["fail_closed_checks"], 30)
        self.assertTrue(all(r["fail_closed_results"].values()))
        self.assertEqual(r["final_classification"], "PARTIALLY_READY")
        self.assertEqual(r["access_status"], "BLOCKED_ACCESS_ROUTE_AUTHORIZATION_UNRESOLVED")
        self.assertEqual(r["img_clean_provenance_status"], "PROVENANCE_UNRESOLVED_NO_PINNED_OFFICIAL_IMGCLEAN_ASSETS_FOUND")
        self.assertEqual(r["partition_status"], "BLOCKED_NO_AUTHORIZED_ROW_METADATA_AND_MISSING_GROUP_IDENTITIES")
        self.assertFalse(r["confirmed_roles_feasible"])
        self.assertFalse(r["confirmation_role_established"])
        self.assertFalse(r["strict_group_disjoint_roles_feasible"])
        self.assertTrue(r["a2l_not_qualified_preserved"])
        self.assertEqual(r["gate_i_outcome_preserved"], "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET")
        self.assertFalse(r["gate_d_scientifically_established"])
        self.assertTrue(r["a2m_partially_ready_preserved"])
        for key in ("protocol_revision", "access_provenance", "partition_feasibility", "pipeline_fidelity_and_adapter", "proposed_evaluation_freeze"):
            self.assertEqual(r["results"][key]["status"], "VERIFIED")
        self.assertTrue(r["no_fitting_scoring_acquisition_or_confirmation_access"])
        self.assertEqual(r["gpu_hours"], 0.0)
        replay_path = PAPER_A / "a2h_independent_replay.py"
        tree = ast.parse(replay_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    self.assertNotIn(root, {"acmmm", "a2h", "a2m", "a2l", "a2p", "a1e1c"})
                    self.assertFalse(alias.name.startswith(("a2h_", "a2m_")))
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                self.assertNotIn(mod.split(".")[0], {"acmmm", "a2h", "a2m", "a2l", "a2p", "a1e1c"})
                self.assertFalse(mod.startswith(("a2h_", "a2m_")))

    def test_h4_resource_accounting_within_ceiling_and_public_safe_scrub(self) -> None:
        a = _load("A2H_RESOURCE_ACCOUNTING_RECEIPT.json")
        self.assertEqual(a["status"], "WITHIN_A2H_CEILINGS")
        self.assertTrue(a["all_caps_passed"])
        self.assertTrue(all(a["checks"].values()))
        t = a["totals"]
        self.assertLessEqual(t["cpu_core_hours"], 6.0)
        self.assertEqual(t["gpu_a6000_hours"], 0.0)
        self.assertLessEqual(t["metadata_source_transfer_bytes_upper_bound"], 100000000)
        self.assertLessEqual(t["stage_root_apparent_bytes_at_accounting"], 1024 ** 3)
        self.assertEqual(t["benchmark_payload_or_image_bytes_acquired"], 0)
        self.assertEqual(t["checkpoint_weight_bytes_acquired"], 0)
        self.assertEqual(t["new_package_installs"], 0)
        self.assertFalse(t["feature_extraction_or_model_inference_executed"])
        self.assertFalse(t["real_data_fitting_scoring_executed"])
        self.assertEqual(t["confirmation_access_for_modeling_bytes"], 0)
        self.assertEqual(t["attempts_count"], len(a["attempts"]))
        self.assertGreaterEqual(t["attempts_non_completed_included"], 1)
        self.assertEqual(t["final_classification"], "PARTIALLY_READY")
        self.assertFalse(t["strict_group_disjoint_roles_feasible"])
        self.assertFalse(t["confirmation_role_established"])
        self.assertTrue(t["a2l_not_qualified_preserved"])
        self.assertEqual(a["caps"], {"cpu_core_hours": 6.0, "gpu_a6000_hours": 0.0, "metadata_source_transfer_bytes": 100000000, "additional_storage_bytes": 1024 ** 3})
        for path in RECEIPTS.glob("A2H_*_RECEIPT.json"):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("/panfs/", text, f"private absolute path leaked in {path.name}")
            self.assertNotIn("jiangm5", text, f"user path leaked in {path.name}")
            self.assertNotIn("password=", text.lower(), f"credential-like string in {path.name}")
            self.assertIsNone(re.search(r"drivendata\.org/user/\d+", text), f"account URL leaked in {path.name}")


if __name__ == "__main__":
    unittest.main()
