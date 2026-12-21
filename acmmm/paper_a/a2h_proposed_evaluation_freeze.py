"""A2-H H3 proposed Hateful Memes evaluation/acquisition freeze (proposal only).

Canonical machine-readable proposal covering R0-R3 mapping, access/provenance and
img_clean prerequisites, bounded future acquisition/extraction/evaluation estimates,
official-vs-adapted distinctions, interaction-positive and diagnostic-disagreement
gates, prospective selection regret, and estimator abstention. Not executed.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any

WORKTREE = Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2h_common as common  # noqa: E402


def build_protocol(receipt_hashes: dict[str, str]) -> dict[str, Any]:
    return {
        "schema_version": "paper_a_a2h_proposed_hm_evaluation_protocol_v1",
        "status": "PROPOSED_EVALUATION_PROTOCOL_FROZEN_NOT_EXECUTED_PENDING_HM_ACCESS_PROVENANCE_AND_PARTITION",
        "date": "2026-12-20",
        "base_head": common.EXPECTED_BASE_HEAD,
        "upstream_receipt_hashes": receipt_hashes,
        "preserved_historical_status": {
            "a2l_final_classification": "NOT_QUALIFIED",
            "a2l_no_lsmi_refit": True,
            "gate_i_outcome_preserved": "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET",
            "gate_d_scientifically_established": False,
            "a2m_benchmark_classification": "PARTIALLY_READY",
            "a2m_strict_group_disjoint_roles_feasible": False,
            "a2m_confirmation_role_established": False,
            "hateful_memes_not_assumed_interaction_positive": True,
        },
        "current_a2h_execution_status": {
            "access_status": "BLOCKED_ACCESS_ROUTE_AUTHORIZATION_UNRESOLVED",
            "img_clean_provenance_status": "PROVENANCE_UNRESOLVED_NO_PINNED_OFFICIAL_IMGCLEAN_ASSETS_FOUND",
            "partition_status": "BLOCKED_NO_AUTHORIZED_ROW_METADATA_AND_MISSING_GROUP_IDENTITIES",
            "real_hm_payload_or_image_bytes_acquired": 0,
            "checkpoint_weight_bytes_acquired": 0,
            "feature_extraction_or_model_inference_executed": False,
            "real_data_fitting_or_scoring_executed": False,
            "confirmation_role_established_or_accessed": False,
            "stop_before_execution": True,
            "executable_proposal_prepared": True,
        },
        "evaluation_tier_protocol_mapping": {
            "source_protocol": "A2H_PROTOCOL_REVISION_RECEIPT.json R0-R3 contract (canonical SHA preserved in upstream receipt hashes)",
            "primary_paper_a_design": {
                "ocr_controlled_primary_requires_img_clean_or_verified_text_removal": True,
                "primary_tier_target": "R1 known dependency/duplicate-group isolation plus R2 sealed independent source-group confirmation if reliable source-group metadata support it; R3 only if a predeclared domain-disjoint shift is explicitly part of the claim",
                "r3_not_universally_required": True,
                "no_automatic_tier_upgrade": True,
            },
            "per_tier_application": {
                "R0": "Official reproduction uses the official challenge release image variant (`img`) only as a separately labeled reproduction arm if access/DLA/checksums/pinned encoders/objective/splits/seeds are verified. Never substitute `img` for OCR-controlled evaluation and never call it OCR-controlled interaction evidence.",
                "R1": "OCR-controlled primary evaluation requires verified `img_clean` (or verified text-removal control) and observed dependency-component role isolation over IDs, normalized text, image SHA-256, template/phrase/source families and confounder/dependency edges. Unknown physical provenance disclosed; no fabricated groups.",
                "R2": "Sealed one-pass independent source-group confirmation using predeclared reliable source-group families beyond observed duplicates; requires protocol/code/manifest/seal freeze before development, single authorized pass, group power, controls and independent replay.",
                "R3": "Optional domain-disjoint generalization only when reliable predeclared domain labels/roles are available and target-domain tuning/leakage is excluded; not required for non-R3 Paper A claims.",
            },
        },
        "prerequisites_before_any_authorized_acquisition_or_scoring": {
            "researcher_actions_required": [
                "Researcher must directly complete/accept DrivenData phase-2 registration and Dataset License Agreement (agent did not and must not accept legal terms on researcher behalf), then provide an authorized access route without exposing credentials/password in public artifacts.",
                "Researcher must approve a subsequent acquisition stage and provide/authorize exact provider manifest for each official file: path/name, byte size, SHA-256 checksum, provider revision/date and terms; MMF `hm_convert.py` whole-zip checksum candidates are not a per-file manifest and `--bypass_checksum` must not be used.",
                "Resolve `img_clean` provenance: SynIB claims an inpainted variant from fine_grained_hateful_memes, but pinned fine_grained repo tree/releases/README lack img_clean hosting/version/checksums/license; obtain authoritative release manifest/revision/sizes/checksums/use terms or mark OCR-controlled evaluation blocked. Do not invent or substitute an image directory.",
                "Resolve encoder/use-terms before any weight/feature extraction: DeBERTa-v3-base HF revision/license card (MIT cardData observed) and CLIP-ViT-B/16 HF revision (no explicit HF license field observed; GitHub openai/CLIP MIT observed) require pinned revision, local-only loading, file hashes and license/use-terms verification; zero checkpoint bytes downloaded in A2-H.",
            ],
            "hard_preconditions_for_future_stage": [
                "Fresh scoped/private scope-and-resource receipt before any gated access, transfer, extraction or scoring; persistent storage outside Git worktrees; zero secrets/password/private manifests in public artifacts.",
                "Exact frozen asset allowlist and checksum manifest bound to provider revision and access receipt; verify every acquired file size/SHA-256 before read; fail closed on mismatch; preserve failures.",
                "Authorized row-level metadata/JSONLs only after access is authorized; audit image IDs, normalized text, image SHA-256, template/phrase/source families, confounder pairs, duplicate pairs/edges and connected dependency components; public MMF/SynIB/fine-grained schemas do not supply template/phrase/source/group IDs, so unresolved families must be derived transparently or block.",
                "Frozen role-group manifest assigning whole connected dependency components and declared families atomically across source_train, source_select, source_assess, development_assess and sealed confirmation_assess; all five roles nonempty, both classes, minimum group/class support; zero cross-role edge/family overlap; confirmation physically/cryptographically sealed and never accessed in development/modeling code.",
                "Freeze exact code/config/seed/early-stop/checkpoint-selection/calibration/EMAP/PID/metric/selection-regret/abstention protocol hashes before development scoring; single confirmation pass only under separate approval; any confirmation access/leak/stale seal or group overlap invokes global abstention and stop.",
                "Resolve official pipeline documentation conflicts before claiming exact reproduction: SynIB img vs img_clean defaults/scripts; doc seeds 109/27/3407 vs train.py fold list [109,19,337,...]; missing CEU artifacts; cache meta lacking encoder revision/hash/license; missing-image silent skip; raw HMDataset normalization mismatch; optimizer literal Adaw; CPU/GPU environment.",
            ],
            "minimum_proposed_role_feasibility_criteria": {
                "required_roles": list(common.ROLE_NAMES),
                "each_role_nonempty": True,
                "each_role_both_classes_present": True,
                "each_role_min_rows": 20,
                "each_role_min_rows_per_class": 5,
                "each_role_min_dependency_and_source_groups": 2,
                "strict_disjoint_group_families": ["normalized_text", "image_sha256", "group_id", "template_group_id", "phrase_group_id", "source_group_id", "connected_dependency_components", "source_group_families_for_R2"],
                "if_infeasible_action": "HM_GROUP_PARTITION_INFEASIBLE_ABSTAIN_STOP_BEFORE_SCORING",
            },
            "confirmation_sealing": {
                "physical_or_cryptographic_sealing_required": True,
                "role_scoped_hashed_caches_required": True,
                "manifest_and_cache_hashes_frozen_before_development": True,
                "single_authorized_confirmation_pass_only": True,
                "no_exposed_role_reuse_as_confirmation": True,
                "no_outcome_driven_reruns_or_threshold_edits": True,
                "negative_guards_required": ["wrong_role_row", "confirmation_feature_access", "cross_role_group_overlap", "cross_role_template_phrase_source_leak", "duplicate_id", "duplicate_normalized_text", "duplicate_image_hash", "ocr_img_variant_in_primary", "test_unseen_role_entry", "stale_manifest_hash", "monolithic_cache_access"],
            },
        },
        "official_vs_adapted_distinctions": {
            "official_synib_hm_release_audit": {
                "pinned_commit": common.EXPECTED_SYNIB_COMMIT,
                "official_components": "HM_CodeBook extraction/cache schema, HM_MemmapDataloader cached path, HFTextEncoder/CLIPVisionEncoder modality keys (0 text,1 image), FusionIBModel_Mask small_tf_deberta tier (d_model512, fc_inner128, dropout0.1, tf 2 layers), SynIB/method configs, default_config_hm and run/hateful_memes scripts/docs.",
                "documented_score_targets": "Official README/config/published tables must be read from pinned public docs before any reproduction claim; A2-H does not infer unpublished HM scores or claim official numeric parity.",
                "official_script_vs_default_discrepancies": [
                    "HM_CodeBook/hm_utils/build_cache default image_subdir=img_clean and warn img leaks OCR via baked text; default_config_hm sets image_subdir=img; phase_a_small_tf_deberta.sh passes --image_subdir img.",
                    "docs/REPRODUCE.md lists seeds 109/27/3407 folds 0/1/2 while entrypoints/train.py fold seed list begins [109,19,337,...].",
                    "method configs reference artifacts/ceus/hatefulmemes/*.pkl absent from pinned repository; whether CEU matters depends on method/model path.",
                    "cache metadata lacks encoder revision/hash/license; missing images are silently skipped with warning; training cache loader shuffle lacks local generator seed.",
                    "raw HMDataset Resize+ToTensor path lacks CLIP normalization and differs from cached CLIPImageProcessor path.",
                ],
                "exact_official_reproduction_label": "Requires resolving access/terms, file manifest/checksums, encoder revisions/hashes, documented conflict resolutions, preserving official splits/objective/selection, independent replay and explicit disclosure of any remaining deviation. Otherwise label as released-code bridge/adapted.",
                "official_img_arm_status": "BLOCKED_ACCESS_AND_OCR_LEAKING_REPRODUCTION_ONLY",
            },
            "official_mmf_and_fine_grained_references": {
                "mmf": {"commit": common.EXPECTED_MMF_COMMIT, "role": "Official MMF Hateful Memes configs/converters/dataset builder reference; MMF baselines use Glove/word vocab or Detectron features and original img; not interchangeable with SynIB CLIP/DeBERTa cache or Paper A fusion readouts.", "access": "DrivenData manual registration+DLA required; no auto download; original img.tar.gz/img only"},
                "fine_grained": {"commit": common.EXPECTED_FG_COMMIT, "role": "Fine-grained protected-category/attack annotations and ROC-AUC/F1 scorer reference; schema lacks template/phrase/source/group family IDs; does not host img_clean in pinned tree/releases; not drop-in SynIB/MMF feature extractor", "annotation_payloads_downloaded": False},
            },
            "adapted_arms_required_labeling": [
                "Any changed image variant (`img` vs `img_clean`), split/role construction, comparator pool, feature extraction precision/device, training seed/epoch/early-stop, optimizer/scheduler interpretation, or CPU/fp32 adaptation must be separately labeled adapted and not called exact official reproduction.",
                "Paper A additive/non-additive predictive utility comparators are separate adapted fusion readouts on frozen features, not SynIB official method scores.",
            ],
        },
        "bounded_future_acquisition_extraction_evaluation_proposal_not_authorized": {
            "note": "Planning estimates only; no provider manifest/sizes available in A2-H because access/DLA unresolved. Any future stage requires separate explicit researcher approval and fresh receipts; do not treat these as authorized caps.",
            "proposed_future_caps_to_request": {
                "metadata_image_payload_transfer_bytes_max": 12_000_000_000,
                "encoder_weight_download_bytes_max": 3_000_000_000,
                "additional_storage_bytes_max": 30 * (1024 ** 3),
                "cpu_core_hours_max": 200.0,
                "gpu_a6000_hours_max": 20.0,
                "new_packages": 0,
                "new_checkpoints_other_than_pinned_encoder_weights": 0,
                "training_of_foundation_models": 0,
            },
            "planned_phases_conditional_on_gates": {
                "A2H_follow_on_access_and_manifest": {"description": "Researcher completes DrivenData DLA/registration and authorizes img_clean provenance path; acquire only approved metadata/JSONLs and image archive after exact allowlist/sizes/checksums/terms/password-policy freeze; verify hashes; no model weights yet.", "estimated_cpu_core_hours": "1-4", "estimated_gpu_hours": 0.0},
                "row_metadata_partition_and_seal": {"description": "Audit IDs/text/image hashes/families/confounder pairs/duplicates/connected components on authorized metadata; freeze role-group manifest and sealed confirmation role; fail closed if family/group identities missing or infeasible.", "estimated_cpu_core_hours": "2-8", "estimated_gpu_hours": 0.0},
                "encoder_cache_extraction_if_separately_approved": {"description": "Pin DeBERTa-v3-base and CLIP-ViT-B/16 revisions/hashes/use terms; extract frozen fp16/float32 caches with exact img variant separation, keep all splits/role hashes, no missing-image silent skip, record encoder/processor/preprocess hashes and parity smoke." , "estimated_payload_cache_storage_bytes_range": [2_000_000_000, 8_000_000_000], "estimated_cpu_core_hours_range": [8, 40], "estimated_gpu_hours_range": [0.5, 4.0]},
                "official_and_adapted_training_evaluation": {"description": "Only after R0/R1/R2 prerequisites pass: run bounded official reproduction/method baseline arms and Paper A additive vs non-additive comparators with seeds 0-4, source-only fitting/selection/calibration, OCR-controlled primary using img_clean, sealed confirmation single pass; stop at predeclared regret/abstention gates.", "estimated_cpu_core_hours_range": [20, 120], "estimated_gpu_hours_range": [2, 14]},
            },
            "asset_manifest_placeholders": {
                "official_phase2_expected_annotation_names": ["train.jsonl", "dev_seen.jsonl", "test_seen.jsonl", "dev_unseen.jsonl", "test_unseen.jsonl"],
                "official_phase2_expected_image_payload_names": ["img.tar.gz or img directory (original challenge release; OCR text baked in)"],
                "mmf_converter_checksum_candidates_only": ["d8f1073f5fbf1b08a541cc2325fc8645619ab8ed768091fb1317d5c3a6653a77", "a424c003b7d4ea3f3b089168b5f5ea73b90a3ff043df4b8ff4d7ed87c51cb572", "6e609b8c230faff02426cf462f0c9528957b7884d68c60ebc26ff83846e5f80f", "c1363aae9649c79ae4abfdb151b56d3d170187db77757f3daa80856558ac367c"],
                "provider_exact_sizes_sha256_manifest": None,
                "img_clean_authoritative_manifest": None,
                "blocked_checksums_or_sizes_reason": "No gated provider manifest; no fabricated file sizes/checksums/row IDs/group IDs.",
            },
        },
        "predictive_utility_and_interaction_positive_gates": {
            "reuse_paper_a_infrastructure": ["PaperABundle/Q0 safeguards", "HatefulMemesAdapter fail-closed role/group/OCR guards", "source_train-only fitting/selection/calibration", "group-macro unclipped NLL primary metric", "capacity matching/comparator pools", "EMAP matched-support diagnostics", "PID official discrete estimator with ECOS/CLARABEL (never SCS)", "frozen/calibrated predictive utility"],
            "candidate_pool_proposed": {"additive": ["add_indep", "add_joint", "add_cap", "frozen_selected_add_plus_res"], "nonadditive": ["int_erm", "lowrank_bilinear"], "unimodal_reference_only": ["unimodal_a", "unimodal_b"], "seeds": [0, 1, 2, 3, 4], "selection_rule": "source_select group-macro unclipped NLL; selection frozen before assessment/confirmation"},
            "primary_utility_contrast": "Delta_nonadd = R_select(best_additive) - R_select(best_nonadditive) (positive favors non-additive utility); paired group-bootstrap CIs; all seeds/non-selected candidates reported.",
            "interaction_positive_gate_proposed_not_executed": {
                "preconditions": ["OCR-controlled verified img_clean (or verified text-removal) primary arm", "R1 role-isolated observed dependency components and appropriate R2/R3 tier for claimed scope", "sealed confirmation role and one-pass protocol frozen", "all required controls and diagnostics valid (no global/estimator abstention)"],
                "required_results_for_positive_claim": ["Delta_nonadd positive with predeclared group-bootstrap CI/gate thresholds on sealed confirmation (proposed mean improvement >0 and 95% CI lower bound >0; exact magnitude threshold frozen before confirmation)", "non-additive advantage not explained by unimodal, metadata/OCR/shortcut, label-permutation/null or nuisance controls", "consistent direction with source_select/assessment evidence and no confirmation leakage/tuning"],
                "if_not_met_action": "Report descriptive/negative/inconclusive result; do not claim Hateful Memes is an interaction-positive benchmark or positive control.",
            },
            "diagnostic_disagreement_plan": {
                "diagnostics_compared_as_distinct": {
                    "PID": "Official discrete PID ECOS/CLARABEL only, source_train-only KMeans discretization; abstain on solver/identity/constraint/unqualified-support failure; never SCS.",
                    "LSMI": "Preserve A2-L final classification NOT_QUALIFIED and no LSMI refit; LSMI remains abstained unless separately approved/requalified in a future stage; never recommend model using unqualified LSMI.",
                    "EMAP": "Matched-support calibrated gap using official EMAP code reference; abstain if matched subset <20 rows or <5 groups, non-interior calibration, projection replay or changed-feature control fails.",
                    "CAL_UTIL": "Source-only calibrated predictive utility with boundary/finite/support checks; abstain on |logT|>2.99, non-finite metrics or insufficient coverage.",
                },
                "reporting": "Report diagnostic ranking/sign disagreement and selection regret separately; never interchange estimands or treat diagnostic agreement as interaction-positive proof; if any required diagnostic for a rule abstains, that rule MUST ABSTAIN.",
                "forbidden": ["selecting methods on assessment/confirmation outcomes or diagnostic agreement", "claiming exact official reproduction from adapted pipeline", "treating OCR-leaking img arm as OCR-controlled or Paper A primary evidence"],
            },
        },
        "group_aware_uncertainty_and_prospective_selection_regret": {
            "primary_metric": "group-macro unclipped NLL (nats) with cluster bootstrap over predeclared dependency/source-group unit; sensitivity over template/source families",
            "bootstrap": {"seed": 0, "n_resamples": 10000, "resampling_unit": "predeclared observed dependency/source-group component; report family sensitivities; no significance claim below minimum group count"},
            "selection_regret": "Regret_rule = R_confirmation(selected_candidate_rule) - min_c R_confirmation(c) over eligible fusion candidates; oracle only for evaluation, never selection",
            "recommended_rule_thresholds_proposed_not_executed": {"mean_confirmation_regret_max_nats": 0.02, "group_bootstrap_95pct_ci_upper_regret_max_nats": 0.05, "worst_seed_or_fold_regret_max_nats": 0.10},
            "reporting": ["per-seed and per-group regret", "paired rule regret differences", "win/loss/tie", "oracle-best selection fraction", "all non-selected scores", "cost per rule", "selection-regret abstention if confirmation insufficient"],
        },
        "estimator_abstention_rules": {
            "global_abstention": {
                "HM_ACCESS_OR_DLA_UNRESOLVED_ABSTAIN": "stop acquisition/execution if registration/Dataset License Agreement/access route, provider manifest/checksums, or password/terms handling unresolved",
                "HM_IMG_CLEAN_PROVENANCE_UNRESOLVED_ABSTAIN": "do not claim OCR-controlled evaluation or interaction-positive primary without verified authoritative img_clean/text-removal provenance and guards",
                "HM_GROUP_PARTITION_INFEASIBLE_ABSTAIN": "if required row metadata/families cannot be audited/derived honestly or strict roles/confirmation isolation infeasible, fail closed before scoring",
                "HM_CONFIRMATION_SEAL_FAILURE_ABSTAIN": "any confirmation access/leak/stale seal/group overlap or multi-pass confirmation -> stop/abstain and preserve failure evidence",
            },
            "estimator_specific_abstention": {
                "LSMI": {"status_preserved": "A2-L NOT_QUALIFIED", "abstain_if": ["A2-L qualification status remains NOT_QUALIFIED or not separately approved/requalified", "held-out CE/identity/state/negative-component validity fails", "refit attempted without separate approval"], "action": "ABSTAIN; no refit in A2-H"},
                "PID": {"abstain_if": ["ECOS/CLARABEL solver/identity/constraint failure or SCS fallback required", "source_train-only support/discretization/group support invalid"], "action": "ABSTAIN"},
                "EMAP": {"abstain_if": ["matched subset <20 rows or <5 groups", "non-interior calibration or projection replay failure", "changed-feature control invalid"], "action": "EMAP_DIAGNOSTIC_UNQUALIFIED_ABSTAIN"},
                "CAL_UTIL": {"abstain_if": ["calibration boundary |logT|>2.99", "non-finite metrics", "insufficient group/class coverage"], "action": "CALIBRATION_OR_SUPPORT_ABSTAIN"},
                "Regret_rule": {"abstain_if": ["confirmation groups/seeds/class support below predeclared minimum", "any selected candidate/diagnostic abstained", "missing non-selected scores or stale seal"], "action": "SELECTION_REGRET_UNQUALIFIED_ABSTAIN"},
            },
            "combined_rule": "If any required diagnostic/candidate for a rule abstains, that rule MUST ABSTAIN; report all numeric diagnostics/abstentions/failures without dropping them; no unqualified estimator may select a model or support a positive claim.",
        },
        "resource_accounting_and_stop_boundaries": {
            "current_a2h_caps": {"cpu_core_hours": common.CPU_CAP_HOURS, "gpu_a6000_hours": common.GPU_CAP_HOURS, "metadata_source_transfer_bytes": common.METADATA_SOURCE_TRANSFER_CAP_BYTES, "additional_storage_bytes": common.STORAGE_CAP_BYTES, "benchmark_payload_bytes": 0, "checkpoint_weight_bytes": 0, "new_packages": 0, "real_data_fitting_scoring": 0, "confirmation_access": 0},
            "stop_after_a2h": "STOP after A2-H; no A2-HE, P4 confirmation, P5 acquisition, Hateful Memes payload/image/checkpoint acquisition, feature extraction, real-data fitting/scoring, LSMI refit, confirmation unsealing, additional benchmarks, or TIL-2 without separate explicit approval.",
        },
        "verification_requirements_for_future_execution": [
            "Zero-production-import independent replay of asset access/manifest hashes, img-vs-img_clean provenance, dependency graph/role/confirmation seal, extraction hashes/parity, adapter guards, training/evaluation metrics, diagnostics, regret and abstention logic.",
            "Fail-closed tamper tests across access/checksum mismatch, img_clean provenance missing, cross-role family/edge leakage, confirmation exposure, OCR-leaking img in primary, test_unseen entering roles, stale hashes, diagnostic/estimator abstention triggers.",
            "Complete Paper A + relevant legacy tests before commit/push and after closeout; preserve and count all failures/logs; no Gate I/D/A2-L/A2-M changes.",
        ],
    }


def validate_protocol(p: dict[str, Any]) -> dict[str, bool]:
    cur = p["current_a2h_execution_status"]
    hard = p["prerequisites_before_any_authorized_acquisition_or_scoring"]
    off = p["official_vs_adapted_distinctions"]
    proposal = p["bounded_future_acquisition_extraction_evaluation_proposal_not_authorized"]
    gates = p["predictive_utility_and_interaction_positive_gates"]
    regret = p["group_aware_uncertainty_and_prospective_selection_regret"]
    ab = p["estimator_abstention_rules"]
    checks = {
        "proposal_status_not_executed": p["status"] == "PROPOSED_EVALUATION_PROTOCOL_FROZEN_NOT_EXECUTED_PENDING_HM_ACCESS_PROVENANCE_AND_PARTITION",
        "access_and_img_clean_blocked_preserved": cur["access_status"] == "BLOCKED_ACCESS_ROUTE_AUTHORIZATION_UNRESOLVED" and cur["img_clean_provenance_status"] == "PROVENANCE_UNRESOLVED_NO_PINNED_OFFICIAL_IMGCLEAN_ASSETS_FOUND",
        "partition_blocked_preserved": cur["partition_status"] == "BLOCKED_NO_AUTHORIZED_ROW_METADATA_AND_MISSING_GROUP_IDENTITIES" and cur["stop_before_execution"] is True,
        "no_payload_checkpoint_extraction_fitting_scoring_confirmation": cur["real_hm_payload_or_image_bytes_acquired"] == 0 and cur["checkpoint_weight_bytes_acquired"] == 0 and cur["feature_extraction_or_model_inference_executed"] is False and cur["real_data_fitting_or_scoring_executed"] is False and cur["confirmation_role_established_or_accessed"] is False,
        "a2l_not_qualified_and_no_lsmi_refit_preserved": p["preserved_historical_status"]["a2l_final_classification"] == "NOT_QUALIFIED" and p["preserved_historical_status"]["a2l_no_lsmi_refit"] is True,
        "gate_i_gate_d_a2m_preserved": p["preserved_historical_status"]["gate_i_outcome_preserved"] == "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET" and p["preserved_historical_status"]["gate_d_scientifically_established"] is False and p["preserved_historical_status"]["a2m_benchmark_classification"] == "PARTIALLY_READY",
        "hm_not_assumed_interaction_positive": p["preserved_historical_status"]["hateful_memes_not_assumed_interaction_positive"] is True,
        "tier_mapping_covers_r0_r3_and_no_universal_r3": set(p["evaluation_tier_protocol_mapping"]["per_tier_application"]) == {"R0", "R1", "R2", "R3"} and p["evaluation_tier_protocol_mapping"]["primary_paper_a_design"]["r3_not_universally_required"] is True,
        "ocr_controlled_primary_img_clean_and_r0_img_separate": p["evaluation_tier_protocol_mapping"]["per_tier_application"]["R0"].find("separately labeled reproduction arm") >= 0 and "Never substitute `img`" in p["evaluation_tier_protocol_mapping"]["per_tier_application"]["R0"] and p["evaluation_tier_protocol_mapping"]["primary_paper_a_design"]["ocr_controlled_primary_requires_img_clean_or_verified_text_removal"] is True,
        "researcher_must_complete_dla_agent_not_accept": any("Researcher must directly complete/accept DrivenData" in x and "agent did not" in x for x in hard["researcher_actions_required"]),
        "img_clean_provenance_requirement_documented": any("img_clean" in x and "Do not invent" in x for x in hard["researcher_actions_required"]),
        "encoder_license_use_terms_before_weights_documented": any("CLIP-ViT-B/16" in x and "license/use-terms" in x for x in hard["researcher_actions_required"]),
        "exact_asset_manifest_checksums_not_fabricated": proposal["asset_manifest_placeholders"]["provider_exact_sizes_sha256_manifest"] is None and proposal["asset_manifest_placeholders"]["img_clean_authoritative_manifest"] is None and "no fabricated" in proposal["asset_manifest_placeholders"]["blocked_checksums_or_sizes_reason"],
        "bounded_future_proposal_has_sizes_estimates": all(k in proposal["proposed_future_caps_to_request"] for k in ("metadata_image_payload_transfer_bytes_max", "encoder_weight_download_bytes_max", "additional_storage_bytes_max", "cpu_core_hours_max", "gpu_a6000_hours_max")) and all("estimated_" in json.dumps(v) for v in proposal["planned_phases_conditional_on_gates"].values()),
        "role_feasibility_fail_closed_and_sealing": hard["minimum_proposed_role_feasibility_criteria"]["if_infeasible_action"] == "HM_GROUP_PARTITION_INFEASIBLE_ABSTAIN_STOP_BEFORE_SCORING" and hard["confirmation_sealing"]["physical_or_cryptographic_sealing_required"] is True and hard["confirmation_sealing"]["single_authorized_confirmation_pass_only"] is True,
        "official_img_vs_img_clean_discrepancy_documented": len(off["official_synib_hm_release_audit"]["official_script_vs_default_discrepancies"]) >= 4 and any("img_clean" in x for x in off["official_synib_hm_release_audit"]["official_script_vs_default_discrepancies"]),
        "seed_discrepancy_and_missing_ceu_documented": any("[109,19,337" in x for x in off["official_synib_hm_release_audit"]["official_script_vs_default_discrepancies"]) and any("artifacts/ceus" in x for x in off["official_synib_hm_release_audit"]["official_script_vs_default_discrepancies"]),
        "mmf_and_fine_grained_official_distinctions": off["official_mmf_and_fine_grained_references"]["mmf"]["access"].startswith("DrivenData") and off["official_mmf_and_fine_grained_references"]["fine_grained"]["annotation_payloads_downloaded"] is False,
        "capacity_adapted_arms_separately_labeled": any("must be separately labeled adapted" in x for x in off["adapted_arms_required_labeling"]),
        "delta_nonadd_and_interaction_positive_gate_present": "Delta_nonadd" in gates["primary_utility_contrast"] and "required_results_for_positive_claim" in gates["interaction_positive_gate_proposed_not_executed"] and "do not claim Hateful Memes" in gates["interaction_positive_gate_proposed_not_executed"]["if_not_met_action"],
        "diagnostic_disagreement_distinct_and_not_interchangeable": set(gates["diagnostic_disagreement_plan"]["diagnostics_compared_as_distinct"]) == {"PID", "LSMI", "EMAP", "CAL_UTIL"} and "never interchange estimands" in gates["diagnostic_disagreement_plan"]["reporting"],
        "prospective_selection_regret_rule_present": "Regret_rule" in regret["selection_regret"] and regret["bootstrap"] == {"seed": 0, "n_resamples": 10000, "resampling_unit": "predeclared observed dependency/source-group component; report family sensitivities; no significance claim below minimum group count"} and regret["recommended_rule_thresholds_proposed_not_executed"] == {"mean_confirmation_regret_max_nats": 0.02, "group_bootstrap_95pct_ci_upper_regret_max_nats": 0.05, "worst_seed_or_fold_regret_max_nats": 0.10},
        "estimator_abstention_all_and_lsmi_not_qualified_no_refit": set(ab["estimator_specific_abstention"]) == {"LSMI", "PID", "EMAP", "CAL_UTIL", "Regret_rule"} and "A2-L NOT_QUALIFIED" in ab["estimator_specific_abstention"]["LSMI"]["status_preserved"] and "no refit" in ab["estimator_specific_abstention"]["LSMI"]["action"].lower() and "MUST ABSTAIN" in ab["combined_rule"],
        "stop_after_a2h_boundary_present": p["resource_accounting_and_stop_boundaries"]["stop_after_a2h"].startswith("STOP after A2-H; no A2-HE"),
        "future_verification_requires_replay_and_tamper_tests": any("Zero-production-import independent replay" in x for x in p["verification_requirements_for_future_execution"]) and any("Fail-closed tamper tests" in x for x in p["verification_requirements_for_future_execution"]),
    }
    return checks


def run(stage: Path, public_receipt: Path) -> dict[str, Any]:
    t0 = time.time()
    common.require_scope(stage)
    historical = common.verify_historical_preserved()
    upstream = {}
    for name in (
        "A2H_PROTOCOL_REVISION_RECEIPT.json",
        "A2H_ACCESS_PROVENANCE_RECEIPT.json",
        "A2H_PARTITION_FEASIBILITY_RECEIPT.json",
        "A2H_PIPELINE_FIDELITY_RECEIPT.json",
    ):
        p = common.PUBLIC_RECEIPT_DIR / name
        if not p.is_file():
            raise FileNotFoundError(f"Upstream A2-H receipt missing: {name}")
        upstream[name] = common.sha256_file(p)
    protocol = build_protocol(upstream)
    canon = common.canonical_sha(protocol)
    vchecks = validate_protocol(protocol)
    if not all(vchecks.values()):
        raise RuntimeError(f"Proposed protocol validation failed: {[k for k, v in vchecks.items() if not v]}")
    status = protocol["status"]
    cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
    wall = float(time.time() - t0)
    private = {
        "schema_version": "paper_a_a2h_proposed_evaluation_freeze_private_v1",
        "status": status,
        "date": "2026-12-20",
        "base_head": common.EXPECTED_BASE_HEAD,
        "upstream_receipt_hashes": upstream,
        "protocol": protocol,
        "protocol_canonical_sha256": canon,
        "validation_checks": vchecks,
        "all_validation_checks_passed": True,
        "historical_preserved_hashes": historical,
        "overall_classification_hint": common.CLASSIFICATION_PARTIALLY_READY,
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
        "gpu_hours": 0.0,
    }
    priv = stage / "proposed_freeze_v1/proposed_evaluation_freeze_private_v1.json"
    if priv.exists():
        raise FileExistsError("Refusing to overwrite proposed evaluation freeze private result")
    common.write_json(priv, private)
    public = {
        "schema_version": "paper_a_a2h_proposed_evaluation_freeze_receipt_v1",
        "status": status,
        "date": "2026-12-20",
        "base_head": common.EXPECTED_BASE_HEAD,
        "upstream_receipt_hashes": upstream,
        "protocol": protocol,
        "protocol_canonical_sha256": canon,
        "validation_checks": vchecks,
        "all_validation_checks_passed": True,
        "historical_preserved_hashes": historical,
        "overall_classification_hint": common.CLASSIFICATION_PARTIALLY_READY,
        "no_fitting_scoring_acquisition_or_confirmation_access": True,
        "gpu_hours": 0.0,
        "private_results_sha256": common.sha256_file(priv),
        "private_artifact_namespace": "acmmm-data/paper_a-a2h/proposed_freeze_v1",
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
    }
    if public_receipt.exists():
        raise FileExistsError("Refusing to overwrite proposed evaluation freeze public receipt")
    public_receipt.parent.mkdir(parents=True, exist_ok=True)
    public_receipt.write_text(json.dumps(common.json_safe(public), indent=2), encoding="utf-8")
    log = common.write_versioned_log(stage / "logs_v1", "a2h_proposed_evaluation_freeze_formal_run", json.dumps({
        "status": status,
        "validation_checks_passed": len(vchecks),
        "protocol_canonical_sha256": canon,
        "public_receipt_sha256": common.sha256_file(public_receipt),
        "private_results_sha256": public["private_results_sha256"],
        "cpu_seconds_self": cpu_self,
        "wall_seconds": wall,
    }, indent=2))
    print(json.dumps({
        "status": status,
        "validation_checks_passed": len(vchecks),
        "protocol_canonical_sha256": canon,
        "all_validation_checks_passed": True,
        "public_receipt_sha256": common.sha256_file(public_receipt),
        "private_results_sha256": public["private_results_sha256"],
        "cpu_seconds_self": cpu_self,
        "wall_seconds": wall,
        "log": str(log),
    }, indent=2))
    return public


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=common.STAGE_ROOT_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=common.PUBLIC_RECEIPT_DIR / "A2H_PROPOSED_EVALUATION_FREEZE_RECEIPT.json")
    args = parser.parse_args()
    stage = Path(args.stage_root)
    try:
        run(stage, args.public_receipt)
    except Exception:
        p = common.write_versioned_log(stage / "logs_v1", "a2h_proposed_evaluation_freeze_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()
