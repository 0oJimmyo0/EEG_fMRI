"""ICME-R2B-R4 Task 0 freeze: master spec, E4 manifest/config, input manifests, progress.

Run once before any analysis/fitting. Public outputs are public-safe (no
participant identifiers, private paths or private hashes); private binding and
input manifest are written only under ICME_INTERNAL_PRIVATE_ROOT.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import e4_temporal_block as e4  # noqa: E402


PUBLIC_INPUTS = [
    "pilot/transfer/p6/p6b0/P6B0_FROZEN_CONFIG.json",
    "pilot/transfer/p6/p6b0/P6B0_ALLOCATION_MANIFEST.json",
    "pilot/transfer/p6/p6b1/P6B1_FULL_CONFIG.json",
    "pilot/transfer/p6/p6b1/P6B1_SCIENTIFIC_RESULTS.json",
    "pilot/transfer/p6/p6c/P6C_SCIENTIFIC_RESULTS.json",
    "pilot/transfer/p6/p6d/P6DA_GEOMETRY_RESULTS.json",
    "pilot/transfer/p6/p6d/P6DA_INTERVENTION_RESULTS.json",
    "pilot/transfer/p2/P2_RESULTS.json",
    "pilot/transfer/p3/P3_RESULTS.json",
    "pilot/transfer/p4/P4B_BRIDGE_RESULTS.json",
    "pilot/transfer/p5/P5B1_RESULTS.json",
    "pilot/transfer/p6/p6b1/p6b1_fitting.py",
    "pilot/transfer/p6/p6b1/p6b1_common.py",
    "pilot/transfer/p6/p6b1/p6b1_targets.py",
    "pilot/transfer/p6/p6b1/p6b1_full_common.py",
    "pilot/transfer/p6/p6b1/P6B1_IMPLEMENTATION_VERIFICATION_RECEIPT.json",
    "pilot/transfer/p6/p6b1/P6B1_FULL_PILOT_VERIFICATION_RECEIPT.json",
    "pilot/transfer/p6/p6b1/P6B1_FULL_CACHE_VERIFICATION_RECEIPT.json",
    "pilot/transfer/p6/p6b1/P6B1_FULL_EXECUTION_RECEIPT.json",
    "pilot/transfer/p6/p6b1/P6B1_INDEPENDENT_REPLAY_RECEIPT.json",
    "pilot/transfer/p6/p6c/P6C_INDEPENDENT_REPLAY_RECEIPT.json",
    "pilot/transfer/p6/p6d/P6DA_INDEPENDENT_REPLAY_RECEIPT.json",
    "pilot/transfer/icme_r0/ICME_R0_VERIFICATION_RECEIPT.json",
    "pilot/transfer/icme_r2a/ICME_R2A_INDEPENDENT_VERIFICATION_RECEIPT.json",
]

IMPLEMENTATION_FILES = [
    "e4_temporal_block.py",
    "e4_synthetic_tests.py",
    "e4_qualification.py",
    "e4_run.py",
    "e4_independent_replay.py",
    "icme_r2b_r4_freeze.py",
]


def main() -> int:
    wt = e4.worktree()
    pub = e4.public_dir()
    priv = e4.private_root_from_env(create=True)
    for sub in ("e4/records", "e4/results", "e4/attempts", "e4/logs", "e4/tmp", "receipts"):
        (priv / sub).mkdir(parents=True, exist_ok=True, mode=0o700)
    public_manifest = e4.build_public_manifest()
    manifest_path = pub / "ICME_R2B_R4_E4_ALLOCATIONS.json"
    if manifest_path.exists():
        existing = e4.load_json(manifest_path)
        if existing != public_manifest:
            raise SystemExit("frozen E4 public manifest already exists with different content; preserve and version repair")
    else:
        e4.write_json(manifest_path, public_manifest)
    private_binding = e4.build_private_binding()
    e4.write_json(priv / "e4_allocation_private_binding.json", private_binding, mode=0o600)
    manifest_sha = e4.sha256_file(manifest_path)
    code_hashes = {name: e4.sha256_file(pub / name) for name in IMPLEMENTATION_FILES}
    public_input_hashes = {
        rel: {"sha256": e4.sha256_file(wt / rel), "bytes": (wt / rel).stat().st_size}
        for rel in PUBLIC_INPUTS
    }
    structure_counts = {
        "condition_A": sum(1 for e in public_manifest["allocations"] if e["condition"] == "A"),
        "condition_B": sum(1 for e in public_manifest["allocations"] if e["condition"] == "B"),
        "condition_C": sum(1 for e in public_manifest["allocations"] if e["condition"] == "C"),
    }
    e4_config = {
        "schema": "icme-r2b-r4-e4-frozen-config-v1",
        "stage": "ICME-R2B-R4",
        "task": "E4",
        "title": "Matched-temporal-block experiment: temporal fragmentation vs matched-block participant diversity at fixed B720",
        "status": "FROZEN_MANIFEST_BEFORE_PRODUCTION_FITTING",
        "frozen_date_utc": "2026-12-21",
        "starting_commit": "aeeb2e766e05f65a35a1e7976021d4f282fb30ff",
        "authorization": {
            "prompt_stage": "ICME-R2B-R4 all tasks E1-E7 authorized sequentially",
            "experiment_scope": "New CPU Ridge fitting using existing verified discovery feature caches only; exploratory discovery cohort; no external data/new features/neural training/GPU/containers/checkpoints",
            "preserved_blocks": [
                "development CLOSED",
                "former locked test EXPOSED and unavailable; P5 public-safe aggregates only",
                "ICME-R2A three technical pilots preserved as technical-only exposed/blocked with all external technical blockers",
                "prior frozen artifacts/decisions preserved byte-identically",
                "no private data/predictions/targets/identifiers/paths/hashes in public artifacts",
            ],
            "resource_caps": {
                "cpu_cores_max": 16,
                "ram_gb_max": 64,
                "cumulative_cpu_core_hours_max": 64,
                "incremental_private_storage_bytes_max": 10_000_000_000,
                "gpu_hours": 0,
                "downloads": 0,
                "count_failed_attempts_and_verification": True,
            },
        },
        "bindings": {
            "p6b0_manifest_path": "pilot/transfer/p6/p6b0/P6B0_ALLOCATION_MANIFEST.json",
            "p6b0_manifest_sha256": e4.P6B0_MANIFEST_SHA256,
            "e4_public_manifest_path": "pilot/transfer/icme_internal/ICME_R2B_R4_E4_ALLOCATIONS.json",
            "e4_public_manifest_sha256": manifest_sha,
            "p6b1_fitting_path": "pilot/transfer/p6/p6b1/p6b1_fitting.py",
            "p6b1_fitting_sha256": e4.P6B1_FITTING_SHA256,
            "p6b1_common_sha256": e4.P6B1_COMMON_SHA256,
            "p6b1_targets_sha256": e4.P6B1_TARGETS_SHA256,
            "implementation_sha256": code_hashes,
            "public_input_artifact_hashes": public_input_hashes,
            "private_binding_not_in_git": True,
            "private_input_paths_excluded_from_public": True,
        },
        "design": {
            "primary_budget": 720,
            "conditions": public_manifest["conditions"],
            "support_frames_local_0_to_500": 501,
            "support_absolute_frame_indices_inclusive": [33, 533],
            "tr_seconds": 2.1,
            "trigger_step_samples": 420,
            "history_window_samples": 3200,
            "history_min_disjoint_frame_difference": 8,
            "block_layout": public_manifest["block_layout"],
            "source_p6b0_b720_n3_for_A_and_B_participants": True,
            "condition_C_corresponding_n9_universe": True,
            "condition_C_balanced_rotation": "(sorted_slot + draw) mod 3 -> early/middle/late; 3 per position per draw; each slot each position 4/12 draws",
            "scan_selection": "P6-B1 lexicographically first authorized training-role scan per selected participant; same scan for all blocks of a participant in condition B",
            "inner_validation": "frozen P6-B0 participant-grouped 3-fold inner partitions keyed by sorted allocated slots; inner fit 2B/3=480 frames, validation B/3=240 frames; no outer-held participants",
            "representations_primary_19ch_ordered": e4.PRIMARY_VARIANTS,
            "arms": {
                "A": {"readout": "nested 3-fold participant-grouped inner selection on extended 13-point normalized alpha grid; exact tie selects lowest alpha; outer refit on 720 allocated rows"},
                "C": {"readout": "fixed effective-df rho=0.01 -> target_df=0.01*n_fit=7.2; monotone 300-step bisection on outer fitting-partition standardized feature singular values; no inner selection"},
            },
            "alpha_grid_extended_normalized": list(e4.ALPHA_GRID_EXTENDED),
            "fixed_df_rho": 0.01,
            "common_reference": "evaluator-only Var_{fold,r}, ddof=0, from all scans of nine outer-fit participants on full 501-frame support; never used for fitting/scaling/selection",
            "evaluation": "all training-role scans of outer-held participants on full 501-frame support; scans averaged within participant; draws averaged within participant; 12 participants weighted equally",
            "primary_metrics": ["common_reference_nmse", "pearson_r", "r2_eval"],
            "secondary_metrics": ["raw_mse", "bias", "prediction_variance", "target_variance"],
            "reported_gains": {
                "temporal_fragmentation_gain": "NMSE_A - NMSE_B",
                "matched_block_participant_diversity_gain": "NMSE_B - NMSE_C",
                "total_gain": "NMSE_A - NMSE_C",
                "representation_interaction": "(gain_rep) - (gain_C1)",
            },
            "bootstrap_descriptive": {"unit": "participant_cluster", "seed": 20261223, "resamples": 10000},
        },
        "expected_counts": {
            "outer_fit_states": 576,
            "arm_configurations": 1152,
            "inner_partitions": 1728,
            "inner_selection_ridge_solves_or_equivalent": 576 * 3 * 13,
            "outer_arm_solves": 576 * 2,
            "total_ridge_solves_or_equivalent": 576 * 3 * 13 + 576 * 2,
            "held_scan_prediction_arrays": 4320,
            "planned_private_prediction_apparent_bytes_approx": 560_000_000,
        },
        "numerical_tolerances": {
            "source": "P6-B1 frozen verification tolerances reused without relaxation",
            "scaler_mean_max_abs": 1e-10,
            "scaler_scale_max_abs": 1e-10,
            "coefficient_max_abs": 1e-6,
            "intercept_max_abs": 1e-8,
            "prediction_max_abs": 1e-5,
            "prediction_max_rel": 1e-5,
            "selection_curve_max_abs": 1e-6,
            "selected_alpha": "exact equality",
            "achieved_df_max_abs": 1e-8,
            "arm_c_target_df_max_rel": 1e-6,
            "alpha_normalized_max_rel": 1e-7,
            "metric_abs_tol": 1e-8,
            "public_summary_abs_tol": 1e-10,
            "observation_count_equality": "exact integer 720",
            "temporal_overlap": "exact zero 16-s history overlap; minimum frame difference 8 = ceil(3200/420)",
        },
        "qualification_gate": {
            "synthetic_report": "ICME_R2B_R4_E4_SYNTHETIC_TEST_REPORT.json",
            "real_cache_qualification_receipt": "ICME_R2B_R4_E4_QUALIFICATION_RECEIPT.json",
            "required_decision": "E4_QUALIFICATION_PASS",
            "production_must_refuse_if_gate_not_pass": True,
        },
        "resource_plan": {
            "cores_used": 1,
            "gpu": 0,
            "estimated_e4_production_cpu_core_hours": "0.2-1.0",
            "estimated_e4_independent_replay_cpu_core_hours": "0.2-1.0",
            "estimated_other_tasks_cpu_core_hours": "0.2-1.5",
            "estimated_incremental_private_storage_bytes": "0.8-1.5e9 including predictions/receipts/attempts",
            "estimated_public_artifacts_bytes": "< 100e6",
            "quota_check_required_before_writes": True,
            "count_failed_attempts_and_verification": True,
        },
        "deliverables_checklist": {
            "E1": ["CONSOLIDATED_RESULTS.csv", "MASTER_FROZEN_SPEC.json", "TASK_PROGRESS.json"],
            "E2": ["ERROR_DECOMPOSITION.csv", "METRIC_AGREEMENT.csv"],
            "E3": ["PARTICIPANT_ROBUSTNESS.csv"],
            "E4": ["TEMPORAL_BLOCK_RESULTS.csv", "ICME_R2B_R4_E4_* receipts/replay"],
            "E5": ["READOUT_ROBUSTNESS.csv"],
            "E6": ["ALLOCATION_EFFICIENCY.csv", "METRIC_AGREEMENT.csv"],
            "E7": ["figures/*.pdf+*.svg", "tables/*.tex", "REVIEWER_CHECKLIST_UPDATED.md",
                   "CLAIM_EVIDENCE_MATRIX.md", "RESOURCE_LEDGER.md", "independent verification scripts/receipts"],
        },
        "public_private_boundary": {
            "public": "aggregate/anonymized summaries, manifests with universe/draw/slot indices and frame positions, code, receipts without private paths/hashes or predictions",
            "private_only": "private role binding, feature caches, targets (never persisted), individual predictions, per-record private metadata, private absolute paths/hashes",
        },
    }
    e4.write_json(pub / "ICME_R2B_R4_E4_FROZEN_CONFIG.json", e4_config)
    e4_config_sha = e4.sha256_file(pub / "ICME_R2B_R4_E4_FROZEN_CONFIG.json")
    # Private input manifest (never committed).
    private_input_manifest = {
        "schema": "icme-r2b-r4-private-input-manifest-v1",
        "created_date_utc": "2026-12-21",
        "logical_bindings": {
            "p6b1_private_root_label": "P6B1_PRIVATE_ROOT",
            "p6b1_feature_cache_relative_pattern": "full/features/{scan_alias}/{job}.npz",
            "p6b1_artifacts_relative_pattern": "full/artifacts/{variant}/u{universe}.index.json+.bin",
            "p6b1_predictions_relative_pattern": "full/predictions/{variant}/u{universe}.index.json+.bin",
            "neurobolt_data_root_label": "NEUROBOLT_DATA",
            "allowed_role": "training-only 12 participants/15 scans",
            "forbidden_roles": ["development CLOSED", "former locked test EXPOSED/unavailable"],
        },
        "feature_cache_jobs": ["conventional", "f1f2"],
        "feature_variants_required": list(e4.PRIMARY_VARIANTS.values()),
        "all_15_scan_aliases_count": 15,
        "target_loader": "p6b1_targets.load_training_target_support checksum-before-decode; target arrays never persisted",
        "private_root_actual_path": str(priv),
        "p6b1_private_root_actual_path": str(e4.p6b1_private_root_from_env()),
        "data_root_actual_path": str(e4.data_root_from_env()),
    }
    e4.write_json(priv / "input_manifest_private.json", private_input_manifest, mode=0o600)
    # Master frozen spec.
    master = {
        "schema": "icme-r2b-r4-master-frozen-spec-v1",
        "stage": "ICME-R2B-R4",
        "title": "More Subjects or More Samples? Representation-Dependent Supervision Allocation for EEG-to-fMRI Prediction — Complete Internal Experimental Evidence Package",
        "target_venue": "IEEE ICME 2027",
        "central_question": "Under a fixed paired-observation budget, how does participant diversity affect prediction performance across representation pipelines?",
        "frozen_date_utc": "2026-12-21",
        "starting_state": {
            "repository": "https://github.com/0oJimmyo0/EEG_fMRI",
            "branch": "codex/t0-transfer",
            "pr": 3,
            "starting_head": "aeeb2e766e05f65a35a1e7976021d4f282fb30ff",
            "worktree": "authorized .work/t0-transfer",
            "icme_r2a_status": "ACCEPTED_COMPLETE_ALL_EXTERNAL_TECHNICAL_BLOCKERS_PRESERVED",
            "development": "CLOSED",
            "former_locked_test": "EXPOSED_AND_UNAVAILABLE; P5 COMMITTED PUBLIC-SAFE AGGREGATES ONLY",
        },
        "authorization_boundaries": {
            "authorized": "Tasks E1-E7 sequential execution; new CPU Ridge fitting for E4 using existing verified discovery caches ONLY",
            "data_scope": "existing NeuroBOLT training-role discovery data: 12 participants, 15 scans, existing features, predictions, targets, caches; P5 public-safe aggregates only",
            "prohibited": [
                "development/locked-test access", "external datasets", "new feature extraction",
                "neural training/fine-tuning", "GPU", "containers", "new checkpoints", "downloads",
                "shared-environment modifications", "removing existing caches/historical artifacts",
                "literature review", "manuscript drafting", "research-direction selection",
            ],
            "resource_caps": e4_config["authorization"]["resource_caps"],
        },
        "public_input_manifest": public_input_hashes,
        "private_input_manifest": {
            "path_label": "ICME_INTERNAL_PRIVATE_ROOT/input_manifest_private.json",
            "committed": False,
            "contents": "logical private bindings only; no private paths/hashes in public artifacts",
        },
        "recovered_historical_contracts": {
            "common": {
                "cohort": "12 NeuroBOLT discovery participants / 15 training-role scans; 4 participant-grouped outer folds (3 held participants each)",
                "support": "501 contiguous frames support indices 33..533 (0-based) / aligned target rows 41..541; TR 2.1 s; 16-s pre-trigger window 3200 samples at 200 Hz; four 4-s ordered bins",
                "allocation": "B360/B720/B1440 x N3/N6/N9 exact equal observation counts; N3/N6/N9 frames per participant B/N; balanced BIBD N3 12-draw; common-quantile contiguous segments; no concatenation across segments/scans",
                "readout": "multi-output Ridge solver=svd fit_intercept=True; alpha_actual=alpha_normalized*n_fit; train-only StandardScaler ddof=0 zero-variance scale=1; Arm A extended 13-point nested alpha; Arm H historical 11-point sensitivity; Arm C fixed effective df rho=0.01; PCA64/128 train-only sensitivity",
                "scoring": "common-reference participant-macro ROI-macro NMSE; Var_{fold,r} evaluator-only ddof=0 from all scans of 9 outer-fit participants full 501 support; secondary raw_mse, pearson_r, r2_eval, bias, prediction_variance, target_variance",
                "estimands": "G_r(b)=NMSE_r(N3)-NMSE_r(N9); I_r(b)=G_r(b)-G_C1(b); J=G_pretrained-mean_seed(G_random); negative I means smaller diversity benefit relative to C1",
            },
            "sources": {
                "P2": {"contract": "26ch historical bridge (band_power 520, CBraMod/LaBraM 800, random_cbramod); budgets 720/1440; N3/N6/N9; p2b threefold selected alpha and p2c balanced sampling; fixed-alpha sensitivity", "path": "pilot/transfer/p2/P2_RESULTS.json"},
                "P3": {"contract": "26ch bridge band_power vs pretrained CBraMod; B720/B1440 N3/N9; placements anchor/fullsup; policies random/bibd; arms A_selected_alpha/B_fixed_alpha_10/C_selected_complexity/C_fixed_complexity; 32 cells", "path": "pilot/transfer/p3/P3_RESULTS.json"},
                "P4-B0": {"contract": "same-cohort B360 discovery budget-transport bridge on 120-frame support; band_power vs pretrained CBraMod; arms A/C; external NATVIEW P4-B1 blocked/0 eligible; P4-R infeasible; P4-S0 NO-GO", "path": "pilot/transfer/p4/P4B_BRIDGE_RESULTS.json"},
                "P5": {"contract": "locked-test one-shot confirmatory 26ch bridge; EXPOSED/unavailable; public-safe aggregates only; no private access", "path": "pilot/transfer/p5/P5B1_RESULTS.json"},
                "P6-B1": {"contract": "primary 19ch ordered C1/C2/F1/F2/M1/M2; global 19ch C1/C2/F1/F2/M1; PCA64/128 primary ordered; historical 26ch bridge C1/C2/F1/F2; arms A/H/C; B360/B720/B1440 x N3/N6/N9; 432 condition groups / 207 contrasts", "path": "pilot/transfer/p6/p6b1/P6B1_SCIENTIFIC_RESULTS.json"},
                "P6-C": {"contract": "architecture-matched random downstream encoders F1/F2 x seeds 11,23,47,89,137; pretrained reused; budgets B1440/B720 N3/N9 arms A/C; 96 condition groups; J definition", "path": "pilot/transfer/p6/p6c/P6C_SCIENTIFIC_RESULTS.json"},
                "P6-D": {"contract": "descriptive geometry/readout diagnostics (effective rank, ESS, standardization, alpha boundaries) and transductive/UBM-alternative interventions; 28 intervention groups; no causal/confirmatory claim", "path": "pilot/transfer/p6/p6d/P6DA_*_RESULTS.json"},
                "ICME-R0": {"checklist": "pilot/transfer/icme_r0/REVIEWER_CHECKLIST.md", "verification": "205 checks / 0 failures"},
                "ICME-R2A": {"status": "technical qualification complete; external technical blockers preserved (EEG reference Unknown, dummy-volume provenance, preprocessing artifact parameters, no fieldmaps/fMRIPrep/license, physio inconsistency)", "verification": "106 checks / 0 failures"},
            },
            "missing_or_incompatible_cells": [
                "C2 conventional bundle (19ch/26ch) and M1/M2 are absent from P2/P3/P4-B0/P5 (only P6 stages); never pool across contracts",
                "P2/P3/P4-B0/P5 use 26ch historical bridge preprocessing; P6 primary uses 19ch ordered Track-A contracts; P6-B1 also has separate 26ch bridge and global/PCA contracts",
                "P3 has no B360, N6, M1/M2, C2 bundle; P4-B0 is only B360 26ch bridge on 120-frame support; P5 has no N6/B360 and locked-test private predictions unavailable",
                "P6-C has only F1/F2 random controls (no M1/M2 random encoders); F3/F4 blocked",
                "E4 adds new matched-temporal-block conditions only at B720 for C1/C2/F1/F2; not a substitute for P6-B1 cross-budget evidence",
            ],
        },
        "frozen_e4": {
            "config_path": "pilot/transfer/icme_internal/ICME_R2B_R4_E4_FROZEN_CONFIG.json",
            "config_sha256": e4_config_sha,
            "public_manifest_path": "pilot/transfer/icme_internal/ICME_R2B_R4_E4_ALLOCATIONS.json",
            "public_manifest_sha256": manifest_sha,
            "entry_counts": structure_counts,
        },
        "numerical_tolerances": e4_config["numerical_tolerances"],
        "resource_plan": e4_config["resource_plan"],
        "e1_e7_checklist": [
            {"task": "E1", "title": "Consolidate existing experimental evidence", "status": "PENDING", "deliverables": ["CONSOLIDATED_RESULTS.csv"], "evidence": []},
            {"task": "E2", "title": "Prediction-error decomposition", "status": "PENDING", "deliverables": ["ERROR_DECOMPOSITION.csv", "METRIC_AGREEMENT.csv"], "evidence": []},
            {"task": "E3", "title": "Statistical robustness", "status": "PENDING", "deliverables": ["PARTICIPANT_ROBUSTNESS.csv"], "evidence": []},
            {"task": "E4", "title": "New matched-temporal-block experiment", "status": "FROZEN_MANIFEST_QUALIFICATION_PENDING", "deliverables": ["TEMPORAL_BLOCK_RESULTS.csv"], "evidence": ["ICME_R2B_R4_E4_FROZEN_CONFIG.json", "ICME_R2B_R4_E4_ALLOCATIONS.json"]},
            {"task": "E5", "title": "Readout and dimensionality robustness", "status": "PENDING", "deliverables": ["READOUT_ROBUSTNESS.csv"], "evidence": []},
            {"task": "E6", "title": "Practical allocation-efficiency analysis", "status": "PENDING", "deliverables": ["ALLOCATION_EFFICIENCY.csv"], "evidence": []},
            {"task": "E7", "title": "Independent verification and publication-ready results", "status": "PENDING", "deliverables": ["figures", "tables", "REVIEWER_CHECKLIST_UPDATED.md", "CLAIM_EVIDENCE_MATRIX.md", "RESOURCE_LEDGER.md", "verification receipt"], "evidence": []},
        ],
        "governance": {
            "mandatory_skills": ["source-driven-development", "verification-before-completion", "systematic-debugging"],
            "verification_rule": "no completion claims without fresh verification evidence; failed attempts preserved and counted",
            "memory_update_required_after_milestones": True,
            "commit_push_public_safe_milestones_incrementally": True,
            "stop_rule": "stop after E1-E7 complete or genuinely blocked; continue independent work around blockers; never bypass failed methodological gates",
        },
    }
    e4.write_json(pub / "MASTER_FROZEN_SPEC.json", master)
    progress = {
        "schema": "icme-r2b-r4-task-progress-v1",
        "stage": "ICME-R2B-R4",
        "last_updated_utc": "2026-12-21",
        "starting_head": "aeeb2e766e05f65a35a1e7976021d4f282fb30ff",
        "master_spec_sha256": e4.sha256_file(pub / "MASTER_FROZEN_SPEC.json"),
        "tasks": {
            "E1": {"status": "pending", "verified": False, "deliverables": ["CONSOLIDATED_RESULTS.csv"], "verification_receipt": None},
            "E2": {"status": "pending", "verified": False, "deliverables": ["ERROR_DECOMPOSITION.csv", "METRIC_AGREEMENT.csv"], "verification_receipt": None},
            "E3": {"status": "pending", "verified": False, "deliverables": ["PARTICIPANT_ROBUSTNESS.csv"], "verification_receipt": None},
            "E4": {
                "status": "frozen_manifest_created_qualification_pending",
                "verified": False,
                "deliverables": ["TEMPORAL_BLOCK_RESULTS.csv"],
                "steps": {
                    "manifests_formulas_tests_resources_frozen": True,
                    "allocation_arithmetic_support_leakage_verified": False,
                    "synthetic_tests_passed": False,
                    "representative_real_cache_qualification_passed": False,
                    "production_matrix_executed": False,
                    "independent_replay_passed": False,
                },
                "verification_receipts": [
                    "ICME_R2B_R4_E4_SYNTHETIC_TEST_REPORT.json",
                    "ICME_R2B_R4_E4_QUALIFICATION_RECEIPT.json",
                    "ICME_R2B_R4_E4_EXECUTION_RECEIPT.json",
                    "ICME_R2B_R4_E4_INDEPENDENT_REPLAY_RECEIPT.json",
                ],
                "frozen_config_sha256": e4_config_sha,
                "frozen_manifest_sha256": manifest_sha,
            },
            "E5": {"status": "pending", "verified": False, "deliverables": ["READOUT_ROBUSTNESS.csv"], "verification_receipt": None},
            "E6": {"status": "pending", "verified": False, "deliverables": ["ALLOCATION_EFFICIENCY.csv"], "verification_receipt": None},
            "E7": {"status": "pending", "verified": False, "deliverables": ["figures", "tables", "checklist", "claim matrix", "resource ledger"], "verification_receipt": None},
        },
        "milestones": [
            {"milestone": "Task 0 freeze complete", "date_utc": "2026-12-21", "head": "aeeb2e766e05f65a35a1e7976021d4f282fb30ff",
             "evidence": ["MASTER_FROZEN_SPEC.json", "ICME_R2B_R4_E4_FROZEN_CONFIG.json", "ICME_R2B_R4_E4_ALLOCATIONS.json"]}
        ],
        "resource_usage_so_far": {
            "gpu_hours": 0, "downloads": 0, "external_data": 0,
            "private_attempts": 0,
            "note": "Resource ledger updated after each verified task.",
        },
    }
    e4.write_json(pub / "TASK_PROGRESS.json", progress)
    freeze_receipt = {
        "schema": "icme-r2b-r4-freeze-receipt-v1",
        "stage": "ICME-R2B-R4",
        "decision": "TASK0_FREEZE_COMPLETE_BEFORE_ANALYSIS_AND_FITTING",
        "public_manifest_sha256": manifest_sha,
        "e4_frozen_config_sha256": e4_config_sha,
        "master_frozen_spec_sha256": e4.sha256_file(pub / "MASTER_FROZEN_SPEC.json"),
        "task_progress_sha256": e4.sha256_file(pub / "TASK_PROGRESS.json"),
        "implementation_sha256": code_hashes,
        "e4_entry_counts": structure_counts,
        "e4_expected_counts": e4_config["expected_counts"],
        "public_safe": True,
    }
    e4.write_json(pub / "ICME_R2B_R4_FREEZE_RECEIPT.json", freeze_receipt)
    e4.write_json(priv / "freeze_private_receipt.json", {
        "schema": "icme-r2b-r4-freeze-private-receipt-v1",
        "public_manifest_sha256": manifest_sha,
        "e4_frozen_config_sha256": e4_config_sha,
        "private_binding_sha256": e4.sha256_file(priv / "e4_allocation_private_binding.json"),
        "input_manifest_private_sha256": e4.sha256_file(priv / "input_manifest_private.json"),
        "created_utc": "2026-12-21",
    }, mode=0o600)
    print(json.dumps({"decision": freeze_receipt["decision"], "manifest_sha256": manifest_sha,
                      "config_sha256": e4_config_sha, "entries": structure_counts}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
