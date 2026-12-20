"""A2-M proposed executable evaluation freeze (proposal only; no execution).

Freezes a machine-readable protocol proposal for a later separately approved
MUStARD evaluation, explicitly preserving the role-isolation blocker, official
baseline gaps, A2-L NOT_QUALIFIED and estimator abstention semantics.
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
from acmmm.paper_a import a2m_common as common  # noqa: E402


def _build_protocol(receipt_hashes: dict[str, str]) -> dict[str, Any]:
    return {
        "schema_version": "paper_a_a2m_proposed_evaluation_protocol_v1",
        "status": "PROPOSED_EVALUATION_PROTOCOL_FROZEN_NOT_EXECUTED_PENDING_PROVIDER_GROUP_METADATA_AND_APPROVAL",
        "date": "2026-12-20",
        "base_head": common.EXPECTED_BASE_HEAD,
        "upstream_receipt_hashes": receipt_hashes,
        "preserved_historical_status": {
            "a2l_final_status": "A2_L_COMPLETE_VERIFIED_STOP_AFTER_A2L",
            "a2l_final_classification": "NOT_QUALIFIED",
            "a2l_no_lsmi_refit": True,
            "gate_i_outcome_preserved": "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET",
            "gate_d_scientifically_established": False,
            "mustard_is_not_assumed_interaction_positive": True,
        },
        "current_a2m_execution_status": {
            "real_data_fitting_or_scoring_executed": False,
            "confirmation_role_established_or_accessed": False,
            "real_data_scoring_stopped_before_execution": True,
            "abstention_code": "ROLE_GROUP_ISOLATION_UNQUALIFIED_ABSTAIN",
            "executable_proposal_prepared": True,
        },
        "prerequisites_before_any_future_scoring": {
            "hard_preconditions": [
                "Separate explicit researcher approval and fresh scoped/resource receipts.",
                "Provider/official author-supplied reliable episode and source-video identifiers for every row (or authoritative mapping), with versioned checksum/manifest and license/provenance; zero raw television footage acquisition.",
                "Frozen role-group manifest where source_train, source_select, source_assess, development_assess and sealed confirmation_assess are disjoint across show, speaker, episode_id, normalized utterance, context-overlap component/context fingerprints; role sizes/class/group powers meet predeclared minima; if any family cannot be constructed honestly, block rather than fabricate group IDs.",
                "Role-scoped caches/manifests built and hash-bound per role; monolithic cache must be split so confirmation features/labels never enter modeling code; independent fail-closed guard tests reject wrong-role/cross-role/duplicate/stale/oracle access.",
                "Resolve official baseline fidelity gaps: obtain/provide exact missing PID synthetic/experiments2 datasets.pickle+results.pickle or freeze an official-provider extract with checksums; obtain official BATCH notebook external artifacts or freeze an audited adaptation of the drop_last/batching/CUDA path with parity proof; document MultiBench 371/81/300 feature-extractor lineage or label transcript as released-code bridge with limitations.",
                "Freeze all code/config/seed/calibration/EMAP/PID/model-selection protocol hashes before development scoring; lock confirmation role cryptographically/sealed before any development scoring; single confirmation pass only under separate approval.",
            ],
            "minimum_proposed_role_feasibility_criteria": {
                "required_roles": list(common.ROLE_NAMES),
                "each_role_nonempty": True,
                "each_role_both_classes_present": True,
                "each_role_min_episode_groups": 2,
                "each_role_min_rows": 20,
                "each_role_min_rows_per_class": 5,
                "strict_disjoint_group_families": ["show", "speaker", "episode_id", "normalized_utterance", "context_overlap_component"],
                "if_infeasible_action": "ROLE_PARTITION_INFEASIBLE_ABSTAIN_STOP_BEFORE_SCORING",
            },
            "confirmation_sealing": {
                "physical_or_cryptographic_sealing_required": True,
                "manifest_hash_and_role_cache_hash_frozen_before_development": True,
                "single_authorized_confirmation_pass_only": True,
                "no_exposed_role_reuse_as_confirmation": True,
                "no_outcome_driven_reruns_or_threshold_edits": True,
                "independent_role_guard_negative_tests_required": ["wrong_role_row", "confirmation_feature_access", "cross_role_group_overlap", "duplicate_id", "duplicate_utterance", "context_component_leak", "stale_manifest_hash", "monolithic_cache_access"],
            },
        },
        "official_baseline_reproduction_plan": {
            "primary_official_target": {
                "name": "NeurIPS-2023 PID/MultiBench MUStARD processed-cache baseline",
                "processed_cache": {
                    "file": "MultiBench official sarcasm.pkl (provider Google Drive id 1EMBUmUL5B0PTncGx3L-sBElGOmjFbr_h, official size 207,565,218 B)",
                    "acquired_local_sha256": common.EXPECTED_MUSTARD_PICKLE_SHA,
                    "rows": 690,
                    "official_splits": {"train": 414, "valid": 138, "test": 138},
                    "modality_order": {"0": "vision", "1": "audio", "2": "text"},
                    "feature_dimensions": common.MODALITY_DIMENSIONS,
                    "label_convention": "official MultiBench sarcasm: +1 sarcastic vs -1 non-sarcastic; loader class flag>0 -> 1 else 0; binary classes 0/1",
                    "loader_drops_3_text_empty_rows": True,
                    "official_multibench_loader_has_no_extreme_vision_filter": True,
                },
                "modality_grouping_for_published_pid_analysis": {
                    "pairs": {k: list(v) for k, v in common.MODALITY_PAIR_NAMES.items()},
                    "mapping_basis": "code-derived convention from MultiBench Affectdataset [vision,audio,text] order and PID bounds_real named modality pairs; PID results.csv abbreviates 01/02/12 without explicit named table; label caveat in all outputs",
                    "full_three_modality_group": ["vision", "audio", "text"],
                    "synib_mustard_vt_is_separate_adapted_not_official_pid_baseline": True,
                },
                "batch_estimator_literal_configuration": {
                    "estimator": "official PID CEAlignmentInformation/CEAlignment/critic_ce_alignment (estimators/batch_estimates.ipynb + ce_alignment_information.py)",
                    "batch_size": 256,
                    "discriminator_mlp_hidden_dim": 32,
                    "discriminator_layers_argument": 3,
                    "discriminator_activation": "relu",
                    "discriminator_optimizer": "Adam(lr=1e-3)",
                    "alignment_hidden_dim": 32,
                    "alignment_embed_dim": 10,
                    "alignment_layers_argument": 3,
                    "alignment_activation": "relu",
                    "alignment_optimizer": "Adam(align_parameters, lr=1e-3)",
                    "discriminator_epochs_default": 40,
                    "ce_epochs_default": 10,
                    "notebook_example_call": {"discrim_epochs": 40, "ce_epochs": 8},
                    "sinkhorn_max_iterations": 500,
                    "sinkhorn_atol": 0.01,
                    "exact_notebook_is_mosei_example": True,
                    "must_resolve_before_execution": ["external MOSEI/pickle dependence or documented MUStARD execution wrapper", "drop_last=True test loader incompatibility for split 138<256", "CUDA requirement vs authorized CPU/GPU budget", "seed/initialization/checkpoint/random-state protocol"],
                },
                "fusion_architectures_and_model_selection": {
                    "official_published_results_fixture": "PID synthetic/model_selection/results.csv",
                    "sarcasm_pairs_in_results_csv": ["sarcasm01", "sarcasm02", "sarcasm12"],
                    "methods_present_in_sarcasm_rows": {"sarcasm01": ["additive", "agree", "align", "early_fusion", "elem", "lower", "mi", "outer"], "sarcasm02": ["additive", "agree", "align", "early_fusion", "elem", "lower", "mi", "outer"], "sarcasm12": ["additive", "agree", "align", "early_fusion", "elem", "lower", "mi", "outer"]},
                    "published_dataset_pid_rows": {
                        "sarcasm01": {"R": 0.13897798270621006, "U1": 0.011877762823042586, "U2": 0.014874411390546792, "S": 0.20343665623725246},
                        "sarcasm02": {"R": 0.13867465545033503, "U1": 0.010734627613323378, "U2": 0.015180203579565224, "S": 0.33586827021206883},
                        "sarcasm12": {"R": 0.14303847036997697, "U1": 0.006366768520297835, "U2": 0.007814059491009587, "S": 0.3671213343146194},
                    },
                    "official_model_selection_notebook": "PID synthetic/model_selection/model_selection.ipynb (and analysis.ipynb)",
                    "official_selection_procedure": {
                        "normalize_pid_profiles": "divide each [R,U1,U2,S] profile by its four-component sum",
                        "match_real_to_synthetic_reference": "L1 distance to old synthetic/experiments2 dataset PID profiles; top-3 synthetic datasets' highest-accuracy methods define selected model set",
                        "evaluate": "selected best method test accuracy / oracle-best method test accuracy * 100; official recorded sarcasm relative scores 100.0 (sarcasm01, sarcasm02), 96.90721649484544 (sarcasm12); oracle-best accuracies 0.615942028985507, 0.695652173913043, 0.702898550724637",
                        "missing_external_assets_blocker": ["synthetic/experiments2/datasets.pickle", "synthetic/experiments2/results.pickle"],
                    },
                    "exact_vs_adapted_rule": "Exact official reproduction requires resolving missing external assets and exact loader/estimator parity with independent replay; adapted SynIB V+T / corrupt-filter / drop_last-fixed / CPU variants must be labeled adapted and never substituted silently for the NeurIPS-2023 baseline.",
                },
            },
            "secondary_official_mustard_repo_svm_audit": {
                "status": "SOURCE_AUDITED_NOT_PRIMARY_UNTIL_EXTERNAL_FEATURES_AND_SPLIT_CONFLICT_RESOLVED",
                "external_features_not_acquired": ["BERT_text_features.zip 565,821,676 B", "visual resnet_pool5 HDF5 730,215,544 + 1,928,098,936 B", "raw video mmsd_raw_data.zip 1,403,183,019 B prohibited"],
                "split_conflict": "official data_loader speaker_independent_split code tests show==FRIENDS while docstring says Train Friends/TGG/Sa Test TBBT; do not claim exact speaker-independent reproduction until resolved",
            },
        },
        "additive_vs_nonadditive_predictive_utility_plan": {
            "reuse_paper_a_infrastructure": ["PaperABundle/Q0 safeguards", "benchmark adapter role isolation", "source_train-only fitting and source_select-only selection", "group-macro unclipped NLL primary metric", "capacity matching and calibration contracts"],
            "candidate_pool_proposed": {
                "additive": ["add_indep", "add_joint", "add_cap", "frozen_selected_add_plus_res"],
                "nonadditive": ["int_erm", "lowrank_bilinear"],
                "unimodal_reference_only": ["unimodal_a", "unimodal_b"],
                "seeds": [0, 1, 2, 3, 4],
                "selection_rule": "source_select group-macro unclipped NLL; selection frozen before assessment/confirmation; no selection on assessment outcomes or diagnostic agreement",
            },
            "primary_utility_contrast": "Delta_nonadd = R_select(best_additive) - R_select(best_nonadditive), positive favors non-additive predictive utility; report per-seed/per-group and paired group-bootstrap CIs; no interaction-positive claim without predeclared thresholds/confirmation.",
            "shortcut_nuisance_controls": ["unimodal modality-only", "metadata/show/speaker-only controls where applicable", "label permutation/null", "context-only/text-only/audio-only/vision-only diagnostic controls", "confirmation group leakage negative guards"],
            "no_claim_from_a2m": "A2-M performs no fitting/scoring and makes no predictive utility or positive-control claim.",
        },
        "matched_support_diagnostic_disagreement_plan": {
            "reuse_paper_a_emap": {"official_emap_commit": common.EXPECTED_EMAP_COMMIT, "emap_py_sha256": common.EXPECTED_REFERENCE_HASHES["EMAP/emap.py"], "max_n": 300, "subset_selection": "frozen source_select/group-aware matched support with identical roles/subsets across comparators", "no_license_claim": True},
            "diagnostics_compared_as_distinct": {
                "PID": "official discrete PID ECOS/CLARABEL estimator never SCS; source_train-only KMeans discretization; identity/constraint gates",
                "LSMI": "official continuous LSMI; A2-L real-data qualification preserved NOT_QUALIFIED; no refit in A2-M; future LSMI use requires separate approval and estimator abstention",
                "EMAP": "matched-support calibrated gap; minimum 20 rows/5 groups else abstain",
                "predictive_utility": "source_select/held-out group-macro unclipped NLL calibrated only source_train/source_select",
            },
            "diagnostic_disagreement_reporting": "Report diagnostic ranking agreement, sign/ranking disagreement and regret separately; never treat diagnostics as interchangeable; never select on diagnostic score without predeclared rule.",
            "preserve_a2l_not_qualified": "A2-L final classification NOT_QUALIFIED and receipts hashes preserved; no LSMI refit or claim of positive LSMI result on MUStARD.",
        },
        "published_pid_model_selection_plan": {
            "exact_reproduction_requires": ["missing experiments2 synthetic datasets/results artifacts", "frozen mapping of published results.csv sarcasm01/02/12 rows to modality-pair convention", "no assessment/confirmation tuning of model-selection rule"],
            "adapted_extension": "Apply the same predeclared PID-profile matching/top-3 selection rule to a future frozen MUStARD development protocol only after role freeze, labeling it adapted (not exact paper reproduction); report selection regret vs oracle-best on confirmation.",
            "forbidden": ["selecting methods on assessment/confirmation accuracy", "claiming exact reproduction from results.csv alone without end-to-end artifact parity"],
        },
        "group_aware_uncertainty_and_selection_regret_plan": {
            "primary_metric": "group-macro unclipped NLL (nats) with cluster bootstrap over episode_id primary groups, and show/speaker cluster sensitivity reported separately; no significance claims if independent group count below predeclared threshold",
            "bootstrap": {"seed": 0, "n_resamples": 10000, "resampling_unit": "episode_id with show/speaker sensitivity"},
            "selection_regret": "Regret_rule = R_confirmation(selected_candidate_rule) - min_c R_confirmation(c) over eligible fusion candidates; post-hoc oracle used only for evaluation, never selection",
            "recommended_rule_thresholds_proposed_not_executed": {"mean_confirmation_regret_max_nats": 0.02, "group_bootstrap_95pct_ci_upper_regret_max_nats": 0.05, "worst_seed_or_fold_regret_max_nats": 0.10},
            "reporting": ["per-seed and per-group regret", "paired rule regret differences", "win/loss/tie", "fraction selecting oracle-best", "all non-selected scores", "cost per rule"],
        },
        "estimator_abstention_rules": {
            "global_abstention": {
                "ROLE_GROUP_ISOLATION_UNQUALIFIED_ABSTAIN": "if required show/speaker/episode/context group identities or strict disjoint roles cannot be constructed/verified, abstain and stop before scoring",
                "BASELINE_FIDELITY_BLOCKED_ABSTAIN": "if official baseline artifacts/loader/estimator parity cannot be resolved and labeled exact vs adapted, abstain from official reproduction claims",
                "CONFIRMATION_SEAL_FAILURE_ABSTAIN": "any confirmation access/leak/stale seal or group overlap -> stop/abstain and preserve failure evidence",
            },
            "estimator_specific_abstention": {
                "LSMI": {"status_preserved": "A2-L NOT_QUALIFIED", "abstain_if": ["qualification status remains NOT_QUALIFIED or not separately approved/requalified", "held-out CE ceiling/identity/state/negative-component validity fails", "refit without separate approval"], "action": "ABSTAIN / descriptive-only if separately approved; never recommend model using unqualified LSMI or refit in A2-M"},
                "PID": {"abstain_if": ["ECOS/CLARABEL solver validity fails or constraint/identity tolerances violated", "SCS fallback required", "discretization/group support invalid"], "action": "ABSTAIN"},
                "EMAP": {"abstain_if": ["matched subset <20 rows or <5 groups", "non-interior calibration or projection replay failure", "actual changed feature control invalid"], "action": "EMAP_DIAGNOSTIC_UNQUALIFIED_ABSTAIN"},
                "CAL_UTIL": {"abstain_if": ["calibration boundary |logT|>2.99", "non-finite metrics", "insufficient group/class coverage"], "action": "CALIBRATION_OR_SUPPORT_ABSTAIN"},
            },
            "combined_rule": "If any required diagnostic for a selection rule abstains, that rule MUST ABSTAIN; report all numeric diagnostics/abstentions without dropping failures; no unqualified estimator may select a model or support a positive claim.",
        },
        "resource_accounting_and_stop_boundaries": {
            "current_a2m_caps": {"cpu_core_hours": common.CPU_CAP_HOURS, "gpu_a6000_hours": common.GPU_CAP_HOURS, "feature_transfer_bytes": common.FEATURE_TRANSFER_CAP_BYTES, "additional_storage_bytes": common.STORAGE_CAP_BYTES, "new_packages": 0, "backbone_training": 0, "real_data_fitting_scoring": 0, "confirmation_access": 0},
            "proposed_future_caps_requiring_separate_approval": {"cpu_core_hours_max": 200.0, "gpu_a6000_hours_max": 20.0, "additional_storage_bytes_max": 20 * (1024 ** 3), "new_pretrained_downloads": 0, "new_packages": 0, "confirmation_access": "only after separate explicit authorization and sealed protocol freeze", "raw_video_footage": 0},
            "stop_after_a2m": "No A2-ME, P4 confirmation, P5 acquisition, additional benchmarks, confirmation unsealing, LSMI refit, or TIL-2 in A2-M; stop after closeout.",
        },
        "verification_requirements_for_future_execution": [
            "Zero-production-import independent replay of role/manifest hashes, adapter outputs, features, baselines, diagnostics, model election, uncertainty/regret and abstention logic.",
            "Fail-closed tamper tests on role isolation, confirmation exclusion, duplicate/context leakage, group disjointness, stale hashes, and estimator abstention triggers.",
            "Complete Paper A + relevant legacy tests before commit/push and after closeout; all failures/logs preserved and counted.",
        ],
    }


def _validate_protocol(protocol: dict[str, Any]) -> dict[str, bool]:
    checks = {
        "status_proposal_not_executed": protocol["status"] == "PROPOSED_EVALUATION_PROTOCOL_FROZEN_NOT_EXECUTED_PENDING_PROVIDER_GROUP_METADATA_AND_APPROVAL",
        "a2l_not_qualified_preserved": protocol["preserved_historical_status"]["a2l_final_classification"] == "NOT_QUALIFIED" and protocol["preserved_historical_status"]["a2l_no_lsmi_refit"] is True,
        "gate_i_not_met_preserved": protocol["preserved_historical_status"]["gate_i_outcome_preserved"] == "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET",
        "gate_d_false_preserved": protocol["preserved_historical_status"]["gate_d_scientifically_established"] is False,
        "no_interaction_positive_assumption": protocol["preserved_historical_status"]["mustard_is_not_assumed_interaction_positive"] is True,
        "no_current_fitting_scoring_or_confirmation": protocol["current_a2m_execution_status"]["real_data_fitting_or_scoring_executed"] is False and protocol["current_a2m_execution_status"]["confirmation_role_established_or_accessed"] is False and protocol["current_a2m_execution_status"]["real_data_scoring_stopped_before_execution"] is True,
        "hard_prerequisites_include_episode_metadata_and_role_disjointness": any("episode" in x and "group" in x for x in protocol["prerequisites_before_any_future_scoring"]["hard_preconditions"]),
        "role_feasibility_fail_closed": protocol["prerequisites_before_any_future_scoring"]["minimum_proposed_role_feasibility_criteria"]["if_infeasible_action"] == "ROLE_PARTITION_INFEASIBLE_ABSTAIN_STOP_BEFORE_SCORING",
        "confirmation_sealing_required": protocol["prerequisites_before_any_future_scoring"]["confirmation_sealing"]["physical_or_cryptographic_sealing_required"] is True,
        "modality_pairs_and_caveat_present": protocol["official_baseline_reproduction_plan"]["primary_official_target"]["modality_grouping_for_published_pid_analysis"]["pairs"] == {"sarcasm01": ["vision", "audio"], "sarcasm02": ["vision", "text"], "sarcasm12": ["audio", "text"]},
        "batch_config_literal_present": protocol["official_baseline_reproduction_plan"]["primary_official_target"]["batch_estimator_literal_configuration"]["batch_size"] == 256 and protocol["official_baseline_reproduction_plan"]["primary_official_target"]["batch_estimator_literal_configuration"]["discriminator_epochs_default"] == 40,
        "model_selection_procedure_and_penalty_present": "L1 distance" in protocol["official_baseline_reproduction_plan"]["primary_official_target"]["fusion_architectures_and_model_selection"]["official_selection_procedure"]["match_real_to_synthetic_reference"] and "top-3" in protocol["official_baseline_reproduction_plan"]["primary_official_target"]["fusion_architectures_and_model_selection"]["official_selection_procedure"]["match_real_to_synthetic_reference"],
        "additive_vs_nonadditive_plan_present": "Delta_nonadd" in protocol["additive_vs_nonadditive_predictive_utility_plan"]["primary_utility_contrast"],
        "matched_support_disagreement_plan_present": "diagnostics_compared_as_distinct" in protocol["matched_support_diagnostic_disagreement_plan"] and protocol["matched_support_diagnostic_disagreement_plan"]["preserve_a2l_not_qualified"].startswith("A2-L final classification NOT_QUALIFIED"),
        "pid_model_selection_plan_forbids_assessment_tuning": "selecting methods on assessment/confirmation accuracy" in protocol["published_pid_model_selection_plan"]["forbidden"],
        "group_uncertainty_regret_plan_present": "Regret_rule" in protocol["group_aware_uncertainty_and_selection_regret_plan"]["selection_regret"],
        "estimator_abstention_rules_cover_all": set(protocol["estimator_abstention_rules"]["estimator_specific_abstention"]) == {"LSMI", "PID", "EMAP", "CAL_UTIL"} and "ABSTAIN" in protocol["estimator_abstention_rules"]["combined_rule"],
        "lsmi_abstention_from_not_qualified_present": "A2-L NOT_QUALIFIED" in protocol["estimator_abstention_rules"]["estimator_specific_abstention"]["LSMI"]["status_preserved"],
        "resource_caps_and_stop_boundary_present": protocol["resource_accounting_and_stop_boundaries"]["stop_after_a2m"].startswith("No A2-ME, P4 confirmation"),
    }
    return checks


def run(stage: Path, public_receipt: Path) -> dict[str, Any]:
    t0 = time.time()
    common.require_scope_and_plan(stage)
    upstream = {}
    for name in (
        "A2M_PROVENANCE_RECEIPT.json",
        "A2M_BENCHMARK_PARTITION_AUDIT_RECEIPT.json",
        "A2M_BASELINE_FIDELITY_RECEIPT.json",
        "A2M_ADAPTER_QUALIFICATION_RECEIPT.json",
    ):
        p = common.PUBLIC_RECEIPT_DIR / name
        if not p.is_file():
            raise FileNotFoundError(f"Upstream A2-M receipt missing: {name}")
        upstream[name] = common.sha256_file(p)
    historical = common.preserved_historical_hashes()
    protocol = _build_protocol(upstream)
    protocol_canonical_sha = common.canonical_sha(protocol)
    vchecks = _validate_protocol(protocol)
    if not all(vchecks.values()):
        raise RuntimeError(f"Proposed protocol validation failed: {[k for k, v in vchecks.items() if not v]}")
    cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
    wall = float(time.time() - t0)
    private = {
        "schema_version": "paper_a_a2m_proposed_evaluation_freeze_private_v1",
        "status": protocol["status"],
        "date": "2026-12-20",
        "base_head": common.EXPECTED_BASE_HEAD,
        "upstream_receipt_hashes": upstream,
        "protocol": protocol,
        "protocol_canonical_sha256": protocol_canonical_sha,
        "validation_checks": vchecks,
        "all_validation_checks_passed": True,
        "historical_preserved_hashes": historical,
        "classification": common.CLASSIFICATION_PARTIALLY_READY,
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
        "gpu_hours": 0.0,
    }
    priv_path = stage / "proposed_freeze_v1/proposed_evaluation_freeze_private_v1.json"
    if priv_path.exists():
        raise FileExistsError("Refusing to overwrite proposed evaluation freeze private result")
    common.write_json(priv_path, private)

    public = {
        "schema_version": "paper_a_a2m_proposed_evaluation_freeze_receipt_v1",
        "status": protocol["status"],
        "date": "2026-12-20",
        "base_head": common.EXPECTED_BASE_HEAD,
        "upstream_receipt_hashes": upstream,
        "protocol": protocol,
        "protocol_canonical_sha256": protocol_canonical_sha,
        "validation_checks": vchecks,
        "all_validation_checks_passed": True,
        "historical_preserved_hashes": historical,
        "classification": common.CLASSIFICATION_PARTIALLY_READY,
        "no_fitting_scoring_or_confirmation_access": True,
        "gpu_hours": 0.0,
        "private_results_sha256": common.sha256_file(priv_path),
        "private_artifact_namespace": "acmmm-data/paper_a-a2m/proposed_freeze_v1",
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
    }
    if public_receipt.exists():
        raise FileExistsError("Refusing to overwrite existing A2-M proposed freeze public receipt")
    public_receipt.parent.mkdir(parents=True, exist_ok=True)
    public_receipt.write_text(json.dumps(common.json_safe(public), indent=2), encoding="utf-8")
    log = common.write_versioned_log(stage / "logs_v1", "a2m_proposed_evaluation_freeze_formal_run", json.dumps({
        "status": public["status"],
        "all_validation_checks_passed": True,
        "protocol_canonical_sha256": protocol_canonical_sha,
        "public_receipt_sha256": common.sha256_file(public_receipt),
        "private_results_sha256": public["private_results_sha256"],
        "cpu_seconds_self": cpu_self,
        "wall_seconds": wall,
    }, indent=2))
    print(json.dumps({
        "status": public["status"],
        "all_validation_checks_passed": True,
        "protocol_canonical_sha256": protocol_canonical_sha,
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
    parser.add_argument("--public-receipt", type=Path, default=common.PUBLIC_RECEIPT_DIR / "A2M_PROPOSED_EVALUATION_FREEZE_RECEIPT.json")
    args = parser.parse_args()
    stage = Path(args.stage_root)
    try:
        run(stage, args.public_receipt)
    except Exception:
        p = common.write_versioned_log(stage / "logs_v1", "a2m_proposed_evaluation_freeze_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()
