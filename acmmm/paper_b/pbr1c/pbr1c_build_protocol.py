#!/usr/bin/env python3
"""Generate the frozen additive PB-R1C teacher-transferability protocol."""
from __future__ import annotations

import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbr1c_common as B  # noqa: E402


def main():
    if os.path.exists(B.PROTOCOL_PATH):
        raise RuntimeError("PB-R1C protocol already exists; preserve and version instead of overwrite")
    if os.path.exists(B.TEACHER_AUDIT_PATH) or glob.glob(os.path.join(B.TEACHERS_DIR, "rot*.json")):
        raise RuntimeError("PB-R1C teacher-audit outputs exist before protocol freeze")
    if glob.glob(os.path.join(B.PRIVATE_ROOT, "rotations", "rot*.json")):
        raise RuntimeError("PB-R1C scoring outputs exist before protocol freeze")
    code_files = [
        "acmmm/paper_b/pbr1c/pbr1c_common.py",
        "acmmm/paper_b/pbr1c/pbr1c_teacher_audit.py",
        "acmmm/paper_b/pbr1c/pbr1c_worker.py",
        "acmmm/paper_b/pbr1c/pbr1c_aggregate.py",
    ]
    code_hashes = {rel: B.sha256_file(os.path.join(B.REPO_ROOT, rel)) for rel in code_files}
    reused_files = [
        "acmmm/paper_b/pbr1a/pbr1a_common.py",
        "acmmm/paper_b/pbr1a/pbr1a_preprocess.py",
        "acmmm/paper_b/pbr1a/pbr1a_core.py",
        "acmmm/paper_b/pbr1br/pbr1br_common_v2.py",
        "acmmm/paper_b/pbr1br/pbr1br_solver_v2.py",
    ]
    reused_hashes = {rel: B.sha256_file(os.path.join(B.REPO_ROOT, rel)) for rel in reused_files}
    hist = [
        "acmmm/paper_b/PB_R1B_R_RESULTS.json",
        "acmmm/paper_b/CMJ_PBR1BR_COMPARISON_TABLE.csv",
        "acmmm/paper_b/PB_R1B_R_REPORT.md",
        "acmmm/paper_b/CMJ_PBR1BR_RESOURCE_ACCOUNTING.json",
        "acmmm/paper_b/CMJ_PBR1BR_FINAL_VERIFICATION_RECEIPT.json",
    ]
    hist += sorted([os.path.relpath(p, B.REPO_ROOT) for p in
                    glob.glob(os.path.join(B.PBR1BR_STAGE, "*")) if os.path.isfile(p)])
    historical_hashes = {rel: B.sha256_file(os.path.join(B.REPO_ROOT, rel))
                         for rel in sorted(set(hist)) if os.path.isfile(os.path.join(B.REPO_ROOT, rel))}
    head = os.popen(f"git -C {B.REPO_ROOT} rev-parse HEAD").read().strip()
    p1a = B.load_json(B.PBR1A_PROTOCOL_PATH)
    p1b = B.load_json(B.PBR1B_PROTOCOL_PATH)
    p1br = B.load_json(B.PBR1BR_PROTOCOL_PATH)
    proto = {
        "schema": "cmj-pbr1c-protocol-v1",
        "campaign": "ACM MM 2027 Paper B PB-R1C teacher transferability diagnostics",
        "status": "FROZEN_BEFORE_SCORING",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_head": head,
        "branch": "codex/acmmm-robust-fusion",
        "repository": "https://github.com/0oJimmyo0/EEG_FMRI",
        "authorized_worktree": B.REPO_ROOT,
        "public_output": "acmmm/paper_b/pbr1c/",
        "public_deliverables_root": "acmmm/paper_b/",
        "private_root": B.PRIVATE_ROOT,
        "scope_and_prohibitions": {
            "pb_r1c_only": True,
            "stop_after": "verified PB-R1C closeout",
            "no_pb_r2_followon": True,
            "no_sealed_sbj0_data": True,
            "no_downloads_datasets_packages_checkpoints": True,
            "no_installations": True,
            "no_gpu": True,
            "no_new_datasets": True,
            "no_method_redesign_or_retrospective_gates": True,
            "no_target_label_tuning": True,
            "preserve_historical_pbr1a_pbr1b_pbr1br_outputs": True,
            "inherit_verified_splits_seeds_solver_metrics_information_restrictions": True,
            "cpu_only_slurm": True,
            "float64": True,
            "no_private_payloads_public": True,
        },
        "prerequisites": {
            "pbr1a_protocol_sha256": B.PBR1A_PROTOCOL_SHA,
            "pbr1b_protocol_sha256": B.PBR1B_PROTOCOL_SHA,
            "pbr1br_protocol_sha256": B.PBR1BR_PROTOCOL_SHA,
            "pbr1a_manifest_master_sha256": p1a["audit_receipt"]["manifest_master_sha256"],
            "pbr1br_results_sha256": B.sha256_file(os.path.join(B.PUBLIC_ROOT, "PB_R1B_R_RESULTS.json")),
            "pbr1br_protocol_v2_sha256": B.PBR1BR_PROTOCOL_SHA,
            "pbr1br_historical_outputs_sha256_preserved": historical_hashes,
            "reused_code_sha256": reused_hashes,
        },
        "pinned_code_sha256": {**code_hashes, **reused_hashes},
        "teacher_representations": {
            "list": B.TEACHERS_TASK2,
            "native": "inherited PB-R1A unpaired-pool per-feature standardized 2048 visual dims",
            "pca16_unscaled": "top-16 centered PCA scores from standardized visual pool; component std division omitted (component_scale effectively 1)",
            "pca16_standardized": "inherited PB-R1A top-16 centered PCA scores divided by unpaired-pool component std ddof=0",
            "pca32_standardized": "top-32 centered PCA scores divided by unpaired-pool component std ddof=0",
            "preprocessing_fit_only_on": "5 labeled video-only participants (role video_labeled) visual pool; no anchor/eval features fit statistics",
            "teacher_training_objective": "sklearn LogisticRegression C=1.0 solver=lbfgs max_iter=1000 tol=1e-4 class_weight=balanced fit_intercept=True; objective (0.5*||W||^2 + C*sum_i sw_i*CE_i)/(C*sum_i sw_i); balanced class weights sw_c = n_source/(19*count_c); sampled video-only rows pooled",
            "reused_maps": "native and pca16_standardized official teacher maps = PB-R1A verified maps, after refit parity at atol=1e-8/rtol=1e-6 in Task1 audit",
            "new_maps": "pca16_unscaled and pca32_standardized fit with the inherited sklearn configuration and audited in Task1",
        },
        "teacher_audit": {
            "training": "record n_iter, convergence flag, classes, coefficient norm/max, raw balanced-weighted L2-loss objective and raw gradient inf/L2 norm, sklearn-scaled objective/gradient; audit explicitly reports inherited sklearn tol stopping behavior (raw gradient is not forced to 1e-8 for inherited teacher logistic training; strict 1e-8 applies to new soft-distillation student solver fits)",
            "weighting": "class counts/weights per rotation, background vs foreground weight, weight min/max/mean/sum, all-19 class support",
            "scaling": "per-rotation active dims/rank/singular values top32, explained variance ratios, component scales, PCA unscaled/standardized covariance condition numbers, pca16 prefix parity vs PB-R1A preprocessing summary, native mean/scale ranges",
            "probabilities": "source labeled video-only pool and privileged eval-video macro/foreground F1, balanced accuracy, accuracy, NLL, Brier, entropy, background mass, predicted background fraction, ECE-10bin; selected-anchor unlabeled soft/hard background and entropy diagnostics; anchor background logit means",
            "source_temperature_calibration": "for native/PCA16-standardized teachers: 5-fold leave-one-source-participant-out temperature fit on other 4 labeled video-only participants by minimizing mean source NLL (bounded T in [0.05,20], convex inverse-temperature beta solve); target temperature T_target = arithmetic mean of the 5 fold temperatures; record fold T, OOF NLL/Brier vs uncalibrated; no anchor/eval labels used",
        },
        "scoring_grid": {
            "rotations": 17, "seeds": B.SEEDS, "conditions": B.CONDITIONS,
            "student_representations": B.STUDENT_REPS,
            "task2_new_teacher_representations": ["pca16_unscaled", "pca32_standardized"],
            "task2_reused_original_teacher_representations": ["native", "pca16_standardized"],
            "student_solver": "inherited checked PB-R1B-R solver v2: unchanged objective 0.5||W||^2 + C*sum_rows CE(P,softmax(XW+b)), C=1, T=1; orthogonal feature eigenbasis, exact feature-block diagonal preconditioner, gauge-fixed bias b[18]=0, L-BFGS-B300 + Newton-CG; strict final full-gradient inf<=1e-8; no silent iteration-limit acceptance",
            "matched_shuffled_controls": "for every task2 teacher representation x native/PCA16 student x condition x 5 seeds: permutation PCG64 SeedSequence([2028,seed,rotation]).permutation(n_rows) applied to selected anchor video rows/soft targets, X unchanged; original native/PCA16-standardized shuffled cells reused from verified PB-R1B-R after parity; new teacher reps get new matched shuffled fits",
            "task3_variants": {
                "teachers": B.TEACHERS_TASK3,
                "students": B.STUDENT_REPS,
                "variants": {
                    "original": "reused verified PB-R1B-R paired cells (teacher T=1 softmax probabilities)",
                    "hard_pseudo_labels": "teacher argmax on selected anchor videos converted to one-hot target distribution (rows sum 1)",
                    "source_crossfit_temperature": "softmax(teacher_logits_on_selected_anchor_videos / T_target) with source-only participant-cross-fitted T_target from Task1",
                    "bidirectional_bg_logit_match": "on selected anchor videos per condition: compute each teacher's mean class-0 logit m_native,m_pca16; shift native class-0 logit by (m_pca16-m_native) and PCA16-standardized class-0 logit by (m_native-m_pca16), leaving other class logits unchanged; apply softmax; no labels used",
                },
                "no_target_label_tuning": True,
            },
            "reused_pbr1br_parity": "all 96 PB-R1B-R original native/PCA16-standardized paired+shuffled cells per rotation reconstructed from stored maps/predictions; predictions exact and core metrics within tolerance before reuse",
            "expected_counts": {
                "task1_teacher_reps": 4,
                "task1_temp_folds_per_teacher": 5,
                "per_rotation_reused_pbr1br_cells": 96,
                "per_rotation_reused_pbr1br_fits": 96,
                "per_rotation_task2_new_paired_cells": 16,
                "per_rotation_task2_new_shuffled_cells": 80,
                "per_rotation_task3_new_variant_cells": 48,
                "per_rotation_new_cells_total": 144,
                "per_rotation_new_fits_total": 144,
                "per_rotation_new_prediction_keys": 576,
                "per_rotation_new_model_maps": 144,
                "per_rotation_teacher_target_diag_entries": 40,
                "per_rotation_teacher_eval_variant_entries": 40,
                "all_rotations_new_fits_total": 2448,
                "aggregate_student_cell_keys": 112,
                "aggregate_teacher_cell_keys": 40,
                "aggregate_contrasts": 284,
            },
        },
        "metrics_statistics_and_contrasts": {
            "student_and_teacher_metrics": ["macro_f1", "foreground_macro_f1", "balanced_accuracy", "accuracy",
                                            "nll", "brier", "entropy (mean normalized H/log19)", "background_mass (mean class-0 softmax prob)",
                                            "predicted_background_fraction", "ece_10bin", "per-class precision/recall/F1/support"],
            "probability_definitions": {
                "nll": "-mean log(max(Q[y],1e-12))",
                "brier": "mean sum_k (Q_k - 1[y=k])^2",
                "entropy": "mean_i H(Q_i)/log(19)",
                "background_mass": "mean_i Q_i,0",
                "ece_10bin": "sum_bins (n_bin/n)*|accuracy_bin-confidence_bin| with 10 equal-width top-label confidence bins",
            },
            "hierarchy": "student: participant mean over 4 eval rotations x5 seeds=20 units; teacher eval-video metrics: participant mean over 4 eval rotations; equal-participant aggregate over17",
            "bootstrap": {"draws": 10000, "paired": True,
                          "rng": "numpy PCG64 SeedSequence([20261229, comparison_index, metric_index])",
                          "metric_order": B.BOOT_METRICS,
                          "resample": "17 participant indices with replacement; linear 2.5/97.5 percentiles descriptive CI"},
            "contrast_categories": [
                "paired_shuffled: paired minus matched shuffled for all task2 teacher representations x students x conditions",
                "teacher_representation: all pairwise teacher representation contrasts within each student/condition",
                "student_representation: native minus PCA16 student within each teacher representation/condition",
                "teacher_student_interaction: difference of teacher representation effects (native/pca16_unscaled/pca32_standardized vs pca16_standardized) across native vs PCA16 student",
                "teacher_variant: each Task3 variant minus original for native/PCA16 teachers x students x conditions",
                "variant_teacher_interaction: difference of variant effects between PCA16-standardized and native teacher",
                "variant_student_interaction: difference of variant effects between native and PCA16 student",
                "residual_teacher_advantage: privileged teacher eval-video metric minus paired student eval-IMU metric for same teacher representation/variant/condition/student, participant-paired",
            ],
            "no_gates": "exploratory diagnostics only; no confirmatory gates, no retrospective gate changes",
        },
        "analysis_outputs": {
            "protocol": "acmmm/paper_b/pbr1c/CMJ_PBR1C_PROTOCOL_FROZEN.json",
            "teacher_audit": "acmmm/paper_b/pbr1c/CMJ_PBR1C_TEACHER_AUDIT.json",
            "results_json": "acmmm/paper_b/PB_R1C_RESULTS.json",
            "comparison_csv": "acmmm/paper_b/CMJ_PBR1C_COMPARISON_TABLE.csv",
            "report": "acmmm/paper_b/PB_R1C_REPORT.md",
            "task_receipts": "acmmm/paper_b/pbr1c/CMJ_PBR1C_TASK{1,2,3,4}_VERIFICATION_RECEIPT.json",
            "final_receipt": "acmmm/paper_b/CMJ_PBR1C_FINAL_VERIFICATION_RECEIPT.json",
            "resource_accounting": "acmmm/paper_b/CMJ_PBR1C_RESOURCE_ACCOUNTING.json",
            "checklist": "acmmm/paper_b/pbr1c/CMJ_PBR1C_CHECKLIST.json",
            "execution_state": "acmmm/paper_b/pbr1c/CMJ_PBR1C_EXECUTION_STATE.json",
            "job_manifest": "acmmm/paper_b/pbr1c/CMJ_PBR1C_JOB_MANIFEST.json",
            "resource_ledger": "acmmm/paper_b/pbr1c/CMJ_PBR1C_RESOURCE_LEDGER.json",
            "source_matrix": "acmmm/paper_b/pbr1c/CMJ_PBR1C_SOURCE_MATRIX.md",
        },
        "independent_verification": {
            "checker": "acmmm/paper_b/pbr1c/pbr1c_verify.py (standalone; no production pbr1a/pbr1b/pbr1br/pbr1c imports)",
            "stages": {
                "task1": "teacher audit: protocol pins/history; independent preprocessing/scaling parity; class-weight audit; independent teacher refit for all rotations/representations (or representative for heavy) comparing maps/probabilities/temperature folds/anchor means/public aggregate",
                "task2": "frozen-before-scoring protocol check; solver self-check/objective-gradient finite differences; new teacher fit metadata/weights/scaling/probabilities; strict grad<=1e-8 metadata check",
                "task3": "all rotation scoring artifacts: counts, model-map prediction reconstruction exact, probability metrics, matched shuffled identities, reused PB-R1B-R parity, independent KKT objective/gradient <=1e-8 for all new fits, independent reference solver replay, teacher eval-variant metrics",
                "task4": "aggregate tables/contrasts/CIs/bootstrap/teacher-student residual advantages/interactions, CSV consistency, privacy, resource caps, historical-preservation",
            },
            "tolerances": {"discrete_integer_bool_string_prediction_exact": True,
                           "float64_atol": 1e-8, "float64_rtol": 1e-6,
                           "student_solver_grad_inf_norm_max": 1e-8,
                           "teacher_sklearn_gradient_reported_not_relaxed": True,
                           "no_tolerance_relaxation": True},
        },
        "resource_rules": {"cpu_core_hours_cap": 25.0, "new_private_bytes_cap": 3221225472,
                           "gpu_hours": 0.0, "downloads_datasets_packages_checkpoints": 0,
                           "installations": 0, "slurm_required_for_scoring": True,
                           "accounting": "all attempts including failures counted from Slurm sacct + conservative local accounting; private only under pbr1c root; public additions public-safe",
                           "public_bytes_cap": 12000000},
        "failure_handling": {"preserve_failures": True, "no_tolerance_relaxation": True,
                             "no_silent_iteration_limit_acceptance": True,
                             "no_target_label_tuning": True,
                             "failed_attempts_logged_in": "public job manifest/accounting, private logs/attempts; no overwrite",
                             "historical_outputs_preserved": True},
        "protocol_generation_note": "additive PB-R1C protocol frozen after production code and synthetic helper checks, before any PB-R1C teacher-audit/scoring output; historical PB-R1B-R outputs hashed for preservation",
    }
    B.save_json_atomic(B.PROTOCOL_PATH, proto)
    print(json.dumps({
        "protocol_path": B.PROTOCOL_PATH, "protocol_sha256": B.sha256_file(B.PROTOCOL_PATH),
        "base_head": head, "pinned_code": {**code_hashes, **reused_hashes},
        "historical_files_hashed": len(historical_hashes),
    }, indent=2))


if __name__ == "__main__":
    main()
