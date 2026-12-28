#!/usr/bin/env python3
"""Generate frozen additive PB-R1C-R protocol before scoring."""
from __future__ import annotations

import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbr1cr_common as C  # noqa: E402


def main():
    if os.path.exists(C.PROTOCOL_PATH):
        raise RuntimeError("PB-R1C-R protocol already exists; version instead of overwrite")
    if glob.glob(os.path.join(C.PBR1CR_PRIVATE, "rotations", "rot*.json")):
        raise RuntimeError("PB-R1C-R rotation scoring outputs exist before protocol freeze")
    if glob.glob(os.path.join(C.PBR1CR_PRIVATE, "predictions", "*")) or             glob.glob(os.path.join(C.PBR1CR_PRIVATE, "models", "*")):
        raise RuntimeError("PB-R1C-R predictions/models exist before protocol freeze")
    for rel in ("PB_R1C_R_RESULTS.json", "CMJ_PBR1CR_COMPARISON_TABLE.csv", "PB_R1C_R_REPORT.md"):
        if os.path.exists(os.path.join(C.PUBLIC_ROOT, rel)):
            raise RuntimeError(f"PB-R1C-R public output exists before freeze: {rel}")
    if not os.path.isfile(C.ERRATUM_PATH):
        raise RuntimeError("background-match erratum missing before protocol freeze")
    code_files = [
        "acmmm/paper_b/pbr1cr/pbr1cr_common.py",
        "acmmm/paper_b/pbr1cr/pbr1cr_match.py",
        "acmmm/paper_b/pbr1cr/pbr1cr_worker.py",
        "acmmm/paper_b/pbr1cr/pbr1cr_aggregate.py",
    ]
    reused_code = [
        "acmmm/paper_b/pbr1c/pbr1c_common_v2.py",
        "acmmm/paper_b/pbr1a/pbr1a_common.py",
        "acmmm/paper_b/pbr1a/pbr1a_preprocess.py",
        "acmmm/paper_b/pbr1a/pbr1a_core.py",
        "acmmm/paper_b/pbr1br/pbr1br_common_v2.py",
        "acmmm/paper_b/pbr1br/pbr1br_solver_v2.py",
    ]
    code_hashes = {rel: C.sha256_file(os.path.join(C.REPO_ROOT, rel)) for rel in code_files + reused_code}
    # Historical PB-R1C public files
    hist_public_paths = set()
    for pth in glob.glob(os.path.join(C.PBR1C_STAGE_PUBLIC, "*")):
        if os.path.isfile(pth) and "__pycache__" not in pth:
            hist_public_paths.add(os.path.relpath(pth, C.REPO_ROOT))
    for pattern in ("PB_R1C_RESULTS.json", "CMJ_PBR1C_COMPARISON_TABLE.csv", "PB_R1C_REPORT.md",
                    "CMJ_PBR1C_RESOURCE_ACCOUNTING.json", "CMJ_PBR1C_FINAL_VERIFICATION_RECEIPT.json"):
        pth = os.path.join(C.PUBLIC_ROOT, pattern)
        if os.path.isfile(pth):
            hist_public_paths.add(os.path.relpath(pth, C.REPO_ROOT))
    hist_public_hashes = {rel: C.sha256_file(os.path.join(C.REPO_ROOT, rel)) for rel in sorted(hist_public_paths)}
    # Verify PB-R1C historical public set hash against current erratum generation not required; pinned.
    # Historical PB-R1C private dependencies (teachers, rotations, predictions, models)
    hist_priv_hashes = {}
    for r in range(C.N_ROTATIONS):
        for rel in (f"teachers/rot{r}.json", f"teachers/rot{r}.npz", f"rotations/rot{r}.json",
                    f"predictions/rot{r}.npz", f"models/rot{r}.npz"):
            hist_priv_hashes[rel] = C.sha256_file(os.path.join(C.PBR1C_PRIVATE, rel))
    hist_pbr1br_priv = {}
    for r in range(C.N_ROTATIONS):
        for rel in (f"models/rot{r}.npz", f"predictions/rot{r}.npz"):
            hist_pbr1br_priv[rel] = C.sha256_file(os.path.join(C.PBR1BR_PRIVATE, rel))
    pbr1c_proto = C.load_json(C.PBR1C_PROTOCOL_PATH)
    pb1br_public_hashes = pbr1c_proto["prerequisites"]["pbr1br_historical_outputs_sha256_preserved"]
    head = os.popen(f"git -C {C.REPO_ROOT} rev-parse HEAD").read().strip()
    proto = {
        "schema": "cmj-pbr1cr-protocol-v1",
        "campaign": "ACM MM 2027 Paper B PB-R1C-R background probability matching correction",
        "status": "FROZEN_BEFORE_SCORING",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_head": head,
        "branch": "codex/acmmm-robust-fusion",
        "repository": "https://github.com/0oJimmyo0/EEG_FMRI",
        "authorized_worktree": C.REPO_ROOT,
        "public_output": "acmmm/paper_b/pbr1cr/",
        "public_deliverables_root": "acmmm/paper_b/",
        "private_root": C.PBR1CR_PRIVATE,
        "scope_and_prohibitions": {
            "pb_r1cr_only": True, "stop_after": "verified PB-R1C-R closeout",
            "no_pb_r2_or_followon": True, "no_sealed_sbj0_data": True,
            "no_downloads_datasets_packages_checkpoints": True, "no_installations": True,
            "no_gpu": True, "no_new_datasets": True,
            "no_new_methods_or_outcome_driven_changes": True, "no_target_label_tuning": True,
            "preserve_historical_pbr1c_pbr1br_pbr1b_pbr1a_outputs_unchanged": True,
            "inherit_verified_splits_manifests_solver_deterministic_env_metrics_bootstrap_information_restrictions": True,
            "cpu_only_slurm": True, "float64": True, "no_private_payloads_public": True,
        },
        "prerequisites": {
            "pbr1c_protocol_sha256": C.PBR1C_PROTOCOL_SHA,
            "pbr1c_results_sha256": C.sha256_file(C.PBR1C_RESULTS_PATH),
            "pbr1c_teacher_audit_sha256": C.sha256_file(C.PBR1C_TEACHER_AUDIT_PATH),
            "background_match_erratum_sha256": C.sha256_file(C.ERRATUM_PATH),
            "historical_pbr1c_public_outputs_sha256_preserved": hist_public_hashes,
            "historical_pbr1c_private_dependencies_sha256_preserved": hist_priv_hashes,
            "historical_pbr1br_private_dependencies_sha256_preserved": hist_pbr1br_priv,
            "historical_pbr1br_public_outputs_sha256_preserved": pb1br_public_hashes,
            "reused_code_sha256": {rel: code_hashes[rel] for rel in reused_code},
        },
        "pinned_code_sha256": code_hashes,
        "numerical_environment": {
            "required_before_numpy_import": C.DETERMINISTIC_ENV,
            "inherited_from_pb_r1c_v6": True,
            "library_versions": {"numpy": "2.4.2", "scipy": "1.17.0", "scikit-learn": "1.8.0",
                                 "flexiblas": "3.3.1", "openblas": "0.3.24"},
        },
        "spec_audit": {
            "erratum_path": "acmmm/paper_b/pbr1cr/CMJ_PBR1CR_BACKGROUND_MATCH_ERRATUM.json",
            "erratum_sha256": C.sha256_file(C.ERRATUM_PATH),
            "discrepancy_confirmed": True,
            "summary": "PB-R1C v6 bidirectional_bg_logit_match shifted mean raw class-0 logits, not mean background probabilities; historical outputs preserved unchanged as raw-logit intervention evidence.",
            "historical_preserved_variant": C.HIST_RAWLOGIT_VARIANT,
            "corrected_new_variant": C.PROB_MATCH_VARIANT,
        },
        "probability_matching_specification": {
            "variant_name": C.PROB_MATCH_VARIANT,
            "teachers": C.TEACHER_REPS,
            "directions": {
                "native": "solve delta_native for mean(softmax(z_native + delta_native*e0)[:,0]) = mean(softmax(z_pca16_original)[:,0])",
                "pca16_standardized": "solve delta_pca16 for mean(softmax(z_pca16 + delta_pca16*e0)[:,0]) = mean(softmax(z_native_original)[:,0])",
            },
            "target_q": "q = mean(softmax(z_reference)[:,0]) computed on identical selected anchor videos for each rotation and condition, original teacher logits",
            "root_equation": "f(delta)=mean(sigmoid(delta + z_i0 - logsumexp_k>=1 z_ik))-q=0; strictly increasing stable bracketed root finding; brentq on expanded bracket plus bisection safeguard",
            "acceptance": "absolute probability residual |mean(softmax(z+delta*e0)[:,0])-q| <= 1e-10 required for every rotation/condition/direction",
            "foreground_invariance": "classes 1..18 logits unchanged exactly; all foreground pairwise logit differences preserved; only class-0 logit shifted by scalar delta",
            "required_property_checks": [
                "absolute probability residual <= 1e-10",
                "invariance to arbitrary per-example common logit offsets",
                "identity (delta=0 within 1e-12, residual<=1e-10) when self-matched",
                "monotonicity of mean background probability in delta",
                "foreground logits and pairwise foreground differences preserved exactly",
            ],
            "labels": "no target/anchor labels used for adjustment; delta depends only on selected anchor logits and reference mean probability",
        },
        "scoring_grid": {
            "rotations": C.N_ROTATIONS, "seeds": C.SEEDS, "conditions": C.CONDITIONS,
            "teachers": C.TEACHER_REPS, "students": C.STUDENT_REPS, "variant": C.PROB_MATCH_VARIANT,
            "historical_reused_variant": C.HIST_RAWLOGIT_VARIANT,
            "reused_original_cells": "verified PB-R1C/PB-R1BR original native/PCA16-standardized paired cells (16 per rotation) reused after exact prediction/metric parity",
            "reused_historical_rawlogit_cells": "verified PB-R1C raw-logit intervention cells (16 per rotation) preserved and reused after exact prediction/metric parity",
            "new_corrected_cells_per_rotation": 16,
            "new_corrected_fits_per_rotation": 16,
            "new_corrected_fits_total": 272,
            "student_solver": "inherited unchanged converged solver v2 objective 0.5||W||_F^2 + C*sum_rows CE(P,softmax(XW+b)), C=1, T=1, strict full-gradient inf<=1e-8, no silent iteration-limit acceptance",
            "reused_maps": "verified PB-R1C v6 native and PCA16-standardized teacher maps; hashes checked against PB-R1C teacher audit/rotation metadata and protocol private dependency hashes",
            "selection": "identical rotation/condition selected anchor videos from inherited 85 manifests (seed42 rows per condition; all_pair all rows); no label-dependent selection",
            "expected_counts": {
                "per_rotation_new_corrected_cells": 16,
                "per_rotation_new_corrected_fits": 16,
                "per_rotation_new_prediction_keys": 64,
                "per_rotation_new_model_maps": 16,
                "per_rotation_reused_original_cells": 16,
                "per_rotation_reused_historical_rawlogit_cells": 16,
                "per_rotation_matching_metadata_entries": 8,
                "per_rotation_teacher_target_diagnostic_entries": 24,
                "per_rotation_teacher_eval_variant_entries": 24,
                "all_rotations_new_corrected_fits": 272,
                "all_rotations_reused_original_cells": 272,
                "all_rotations_reused_historical_rawlogit_cells": 272,
                "aggregate_student_cells": 48,
                "aggregate_teacher_cells": 24,
                "aggregate_contrasts": 112,
                "direct_scientific_contrasts": 48,
                "interaction_contrasts": 16,
                "teacher_video_minus_student_imu_gap_contrasts": 48,
            },
        },
        "metrics_statistics_and_contrasts": {
            "metrics": C.CORE_METRICS,
            "probability_definitions": {
                "nll": "-mean log(max(Q[y],1e-12))",
                "brier": "mean sum_k (Q_k - 1[y=k])^2",
                "entropy": "mean normalized Shannon entropy H(Q_i)/log(19)",
                "background_mass": "mean class-0 softmax probability on evaluation modality rows",
                "predicted_background_fraction": "fraction rows argmax=0",
            },
            "hierarchy": "student participant mean over 4 eval rotations x5 seeds=20 units; teacher eval-video participant mean over 4 rotations; equal-participant aggregate over 17",
            "bootstrap": {"draws": 10000, "paired": True,
                          "rng": "numpy PCG64 SeedSequence([20261229, comparison_index, metric_index])",
                          "metric_order": C.BOOT_METRICS,
                          "resample": "17 participant indices with replacement; paired difference of participant means; linear 2.5/97.5 percentiles descriptive CI"},
            "direct_contrasts_for_each_student_and_condition": [
                "native corrected minus native original",
                "PCA16 corrected minus PCA16 original",
                "native corrected minus PCA16 original (equal PCA16 original BG mean)",
                "native original minus PCA16 corrected (equal native original BG mean)",
                "native corrected minus historical native raw-logit intervention",
                "PCA16 corrected minus historical PCA16 raw-logit intervention",
            ],
            "teacher_student_interactions_under_equal_bg_means": {
                "interaction_equal_pca16_bg_mean_teacher_x_student": "(native corrected - PCA16 original)|student=PCA16 minus same|student=native",
                "interaction_equal_native_bg_mean_teacher_x_student": "(native original - PCA16 corrected)|student=PCA16 minus same|student=native",
                "secondary_correction_interactions": [
                    "interaction_native_correction_x_student: (native corrected - native original)|student=PCA16 minus same|student=native",
                    "interaction_pca16_correction_x_student: (PCA16 corrected - PCA16 original)|student=PCA16 minus same|student=native",
                ],
            },
            "teacher_video_minus_student_imu_gaps": "separately named category teacher_video_minus_student_imu_gap for every condition x teacher x variant(original/rawlogit/prob_match) x student; privileged diagnostic, not label-free transfer",
            "per_class_changes": "participant-paired per-class precision/recall/F1 differences reported for direct contrasts and teacher-student IMU gaps; full per-class aggregate metric means/stds recorded",
            "no_gates": "exploratory correction diagnostics only; no confirmatory gates, no target-label tuning, no retrospective gate changes",
        },
        "reuse_and_information_guards": {
            "unpaired_pool_only_preprocessing": True,
            "teacher_maps_fixed_verified_pb_r1c": True,
            "original_and_rawlogit_cells_reused_only_after_exact_prediction_and_metric_parity": True,
            "anchor_eval_labels_never_used_for_matching_or_training": True,
            "eval_labels_only_after_predictions_for_metrics": True,
            "no_target_label_tuning": True,
            "historical_pbr1c_outputs_never_overwritten": True,
        },
        "analysis_outputs": {
            "protocol": "acmmm/paper_b/pbr1cr/CMJ_PBR1CR_PROTOCOL_FROZEN.json",
            "erratum": "acmmm/paper_b/pbr1cr/CMJ_PBR1CR_BACKGROUND_MATCH_ERRATUM.json",
            "results_json": "acmmm/paper_b/PB_R1C_R_RESULTS.json",
            "comparison_csv": "acmmm/paper_b/CMJ_PBR1CR_COMPARISON_TABLE.csv",
            "report": "acmmm/paper_b/PB_R1C_R_REPORT.md",
            "task_receipts": "acmmm/paper_b/pbr1cr/CMJ_PBR1CR_TASK{1,2,3,4}_VERIFICATION_RECEIPT.json",
            "final_receipt": "acmmm/paper_b/CMJ_PBR1CR_FINAL_VERIFICATION_RECEIPT.json",
            "resource_accounting": "acmmm/paper_b/CMJ_PBR1CR_RESOURCE_ACCOUNTING.json",
            "checklist": "acmmm/paper_b/pbr1cr/CMJ_PBR1CR_CHECKLIST.json",
            "execution_state": "acmmm/paper_b/pbr1cr/CMJ_PBR1CR_EXECUTION_STATE.json",
            "job_manifest": "acmmm/paper_b/pbr1cr/CMJ_PBR1CR_JOB_MANIFEST.json",
            "resource_ledger": "acmmm/paper_b/pbr1cr/CMJ_PBR1CR_RESOURCE_LEDGER.json",
            "source_matrix": "acmmm/paper_b/pbr1cr/CMJ_PBR1CR_SOURCE_MATRIX.md",
        },
        "independent_verification": {
            "checker": "acmmm/paper_b/pbr1cr/pbr1cr_verify.py (standalone; no production pbr1cr/pbr1c/pbr1a imports)",
            "stages": {
                "task1": "spec audit erratum/protocol/pins/historical PB-R1C preservation; independent probability-matching numerical implementation (separate bisection/analytic sigmoid expression) on deterministic synthetic and actual anchor logits; residual/invariance/identity/monotonicity/foreground tests; historical raw-logit discrepancy confirmation",
                "task2": "all 17 rotation outputs: counts, teacher map hashes, preprocessing/matching independent reconstruction from PB-R1C teacher maps/features, per-direction delta/residual<=1e-10, invariance/identity/monotonicity/foreground exact checks, reuse original/historical parity exact predictions and close metrics, all 272 new fits reconstructed predictions/metrics and independent KKT grad<=1e-8, representative independent reference solver replay",
                "task3": "aggregate/contrasts/bootstrap/interactions/per-class/gaps/CSV consistency from cached participant means; bootstrap exact reconstruction 112 contrasts x7 metrics; teacher x student interactions and separately named teacher-video minus student-IMU gaps; privacy scan",
                "task4": "historical PB-R1C public/private dependency hashes preserved byte-identical; resource accounting caps CPU<=12 core-h, private<=2GiB, public cap, no GPU/downloads/installations; final receipt cross-links all receipts and deliverables",
            },
            "tolerances": {"discrete_integer_bool_string_prediction_exact": True,
                           "float64_atol": 1e-8, "float64_rtol": 1e-6,
                           "student_solver_grad_inf_norm_max": 1e-8,
                           "probability_matching_residual_max": 1e-10,
                           "no_tolerance_relaxation": True},
        },
        "resource_rules": {
            "cpu_core_hours_cap": 12.0, "new_private_bytes_cap": 2147483648,
            "gpu_hours": 0.0, "downloads_datasets_packages_checkpoints": 0,
            "installations": 0, "slurm_required_for_scoring": True,
            "public_bytes_cap": 12000000,
            "accounting": "all attempts including failures counted from Slurm sacct + conservative local accounting; private only under pbr1cr root; public additions public-safe",
        },
        "failure_handling": {
            "preserve_failures": True, "no_tolerance_relaxation": True,
            "no_silent_iteration_limit_acceptance": True, "no_target_label_tuning": True,
            "failed_attempts_logged_in": "public job manifest/accounting, private logs/attempts; no overwrite",
            "historical_outputs_preserved": True,
        },
        "protocol_generation_note": "PB-R1C-R additive protocol v1 frozen after spec-audit erratum and production code drafting, before any PB-R1C-R scoring; PB-R1C v6 protocol and outputs preserved unchanged",
    }
    C.save_json_atomic(C.PROTOCOL_PATH, proto)
    print(json.dumps({
        "protocol_path": C.PROTOCOL_PATH,
        "protocol_sha256": C.sha256_file(C.PROTOCOL_PATH),
        "base_head": head,
        "pinned_code": code_hashes,
        "historical_pbr1c_public_files": len(hist_public_hashes),
        "historical_pbr1c_private_files": len(hist_priv_hashes),
        "historical_pbr1br_private_files": len(hist_pbr1br_priv),
    }, indent=2))


if __name__ == "__main__":
    main()
