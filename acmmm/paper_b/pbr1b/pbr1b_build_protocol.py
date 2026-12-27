#!/usr/bin/env python3
"""Generate the frozen additive PB-R1B protocol JSON.

Run only after production code is finalized and before any PB-R1B scoring or
task-1 reconstruction output is produced. The protocol pins production code
hashes and PB-R1A provenance.
"""
from __future__ import annotations

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbr1b_common as B  # noqa: E402


def main():
    if os.path.exists(B.AUDIT_TASK1_PATH):
        raise RuntimeError("task1 output exists before protocol freeze")
    proto_1a = B.load_json(B.PBR1A_PROTOCOL_PATH)
    if B.sha256_file(B.PBR1A_PROTOCOL_PATH) != B.PBR1A_PROTOCOL_SHA:
        raise RuntimeError("PB-R1A protocol SHA mismatch")
    # Verify reused PB-R1A pinned modules are unchanged.
    reused = [
        "acmmm/paper_b/pbr1a/pbr1a_common.py",
        "acmmm/paper_b/pbr1a/pbr1a_preprocess.py",
        "acmmm/paper_b/pbr1a/pbr1a_core.py",
    ]
    for rel in reused:
        if B.sha256_file(os.path.join(B.REPO_ROOT, rel)) != proto_1a["pinned_code_sha256"][rel]:
            raise RuntimeError(f"reused PB-R1A code changed: {rel}")
    code_files = [
        "acmmm/paper_b/pbr1b/pbr1b_common.py",
        "acmmm/paper_b/pbr1b/pbr1b_selection.py",
        "acmmm/paper_b/pbr1b/pbr1b_worker.py",
        "acmmm/paper_b/pbr1b/pbr1b_aggregate.py",
        "acmmm/paper_b/pbr1b/pbr1b_task1_audit.py",
    ]
    code_hashes = {rel: B.sha256_file(os.path.join(B.REPO_ROOT, rel)) for rel in code_files}
    reused_hashes = {rel: B.sha256_file(os.path.join(B.REPO_ROOT, rel)) for rel in reused}
    head = os.popen(f"git -C {B.REPO_ROOT} rev-parse HEAD").read().strip()
    manifest_master = proto_1a["audit_receipt"]["manifest_master_sha256"]
    proto = {
        "schema": "cmj-pbr1b-protocol-v1",
        "campaign": "ACM MM 2027 Paper B PB-R1B soft-distillation opportunity diagnostics (exploratory, additive)",
        "status": "FROZEN_BEFORE_SCORING",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_head": head,
        "branch": "codex/acmmm-robust-fusion",
        "repository": "https://github.com/0oJimmyo0/EEG_FMRI",
        "authorized_worktree": B.REPO_ROOT,
        "public_output": "acmmm/paper_b/pbr1b/",
        "public_deliverables_root": "acmmm/paper_b/",
        "private_root": B.PRIVATE_ROOT,
        "authorized_data_access": "PB-R1A verified development cache sbj_1..17 and annotations plus verified read-only PB-R1A manifests/private model maps/predictions; sbj_0/sealed/unacquired never accessed; pbn3a/pbn3b/pbr1a private files unchanged.",
        "prerequisites": {
            "pbr1a_protocol_path": "acmmm/paper_b/pbr1a/CMJ_PBR1A_PROTOCOL_FROZEN.json",
            "pbr1a_protocol_sha256": B.PBR1A_PROTOCOL_SHA,
            "pbr1a_results_path": "acmmm/paper_b/PB_R1A_RESULTS.json",
            "pbr1a_results_sha256": B.sha256_file(B.PBR1A_RESULTS_PATH),
            "pbr1a_manifest_master_sha256": manifest_master,
            "pbr1a_reused_pinned_code_sha256": reused_hashes,
            "pbr1a_historical_preservation": "all PB-R1A public/private artifacts read-only; no PB-R1A file modified",
        },
        "scope_and_prohibitions": {
            "pb_r1b_only": True,
            "stop_after": "verified PB-R1B closeout",
            "no_pb_r2_or_followon": True,
            "no_downloads_datasets_packages_checkpoints": True,
            "no_installations": True,
            "no_external_datasets": True,
            "no_new_datasets": True,
            "no_gpu": True,
            "no_sbj0_sealed_data": True,
            "no_new_methodology_or_novel_algorithm": True,
            "no_retrospective_gate_modification": True,
            "no_evaluation_label_selection_or_tuning": True,
            "preserve_historical_findings_and_failed_gates": True,
            "cpu_only_slurm": True,
            "float64": True,
            "no_private_data_or_participant_outputs_public": True,
            "reuse_verified_splits_five_seeds_preprocessing_metrics_bootstrap_private_storage_information_restrictions": True,
        },
        "pinned_code_sha256": code_hashes,
        "participants": {
            "authorized": B.PARTICIPANTS,
            "seeds": B.SEEDS,
            "n_rotations": B.N_ROTATIONS,
            "rotation_definition": "identical PB-R1A cyclic rotations r=0..16; roles positions 1-5 imu_only, 6-10 video_labeled, 11-13 paired_anchor, 14-17 eval.",
            "role_positions": B.A.ROLE_POSITIONS,
        },
        "temporal_and_label_rules": "identical PB-R1A midpoint 1 s grid, fixed 19 classes (0 background + 1..18 activity); no exclusions; no drops.",
        "preprocessing": {
            "reuse": "identical PB-R1A unpaired-pool per-feature standardization (native) and active-dim covariance eigh PCA with deterministic sign and component standardization ddof=0; float64; no row L2 normalization.",
            "extended_pca_dims": [8, 16, 32, 64, 128],
            "prefix_equivalence": "top-d components/means/scales are exact prefixes of the top-128 eigensystem; PCA16 parity with PB-R1A verified per rotation in worker and independent verifier.",
            "fit_only_on": "5 IMU-only participants for inertial; 5 labeled video-only participants for visual; anchors/eval never fit statistics.",
        },
        "label_access_matrix": {
            "video_labeled_5": "labels read for teacher and supervised-video reference; video pool used for preprocessing/teacher; IMU not loaded.",
            "imu_only_5": "IMU features used for unpaired inertial pool; labels never read except annotations loaded globally for audit/metrics and never passed into preprocessing/fitting.",
            "paired_anchor_3": "IMU features may be used for IMU-only candidate-pool block selection; anchor labels never used by selection, preprocessing, teacher, soft-distillation fits or sensitivity; anchor labels read only for matched-duration labeled IMU references and post-hoc class coverage diagnostics.",
            "eval_4": "IMU features used for deployment prediction; eval labels used only in metric computation after predictions; eval video not used except read-only reused PB-R1A privileged teacher audit in task1.",
            "no_unselected_video_access": "for every budget/selection condition only selected anchor video rows are loaded; task4 block selection reads only anchor IMU candidate features and never unselected video or annotations.",
        },
        "learning_curve": {
            "budgets": B.LEARNING_BUDGETS,
            "all_pair": True,
            "strategies": B.STRATEGIES,
            "representations": ["native", "pca16"],
            "temperature": 1.0,
            "reuse_verified_pbr1a_cells": [
                "all_pair soft_distill paired native/PCA16",
                "all_pair soft_distill_shuffled native/PCA16 (5 seeds)",
                "3m soft_distill paired contiguous/uniform/random native/PCA16",
                "matched_labeled_imu all_pair/all budgets x strategies x seeds native/PCA16 (for matched supervised IMU gaps)",
            ],
            "new_paired_cells": "1m/10m/30m x contiguous/uniform/random x native/PCA16; deterministic contiguous/uniform one fit per rotation with seeds list repeated for aggregation; random 5 seed-level fits per rotation matching PB-R1A manifest seed semantics.",
            "new_matched_shuffled_controls": "every budget in {1m,3m,10m,30m} x strategy contiguous/uniform/random x native/PCA16. Contiguous/uniform: 5 shuffle seeds s with permutation rng PCG64 SeedSequence([2028,s,rotation]).permutation(n_rows) applied to aligned selected video rows/soft targets (X_imu unchanged); random: for each selection seed s use the same s for the matched shuffle permutation; all_pair shuffled reused from PB-R1A.",
            "importance": "all new learning cells use unchanged PB-R1A soft-distillation estimator and 20-unit participant aggregation; reused cells are incorporated only after parity reconstruction.",
        },
        "soft_distillation": {
            "definition": "linear 19-class softmax student on standardized IMU selected anchor rows; targets P_T=softmax(teacher_logits/T); objective 0.5||W||_F^2 + C * mean_rows cross_entropy(P_T, softmax(XW+b)) with C=1.0; init W=0, b=log(mean target prior clipped 1e-12); scipy L-BFGS-B maxiter=400 ftol=1e-12 gtol=1e-7 maxls=50; float64; argmax ties smallest class; no hard labels; no early stopping by evaluation.",
            "convergence_audit": "record success/status/message/nit/fun/grad_inf_norm/function_calls; unchanged maxiter for continuity; hypothesis: native fits may hit maxiter=400; audit reports rather than changes.",
            "teacher": "identical PB-R1A multinomial logistic (sklearn lbfgs C=1.0 balanced class weights max_iter=1000 tol=1e-4 fit_intercept=True) on 5 labeled video-only participants; native/PCA16 teacher maps read from verified PB-R1A private models; PCA8/32/64/128 teachers fit with same configuration on visual unpaired pool transformed to that PCA prefix.",
        },
        "sensitivity": {
            "budgets": B.SENSITIVITY_BUDGETS,
            "strategy": "uniform",
            "dimensions": B.DIM_LABELS,
            "pca_dim_values": B.DIM_VALUES,
            "temperatures": B.TEMPERATURES,
            "grid": "full 2 x 6 x 3 factorial per rotation (36 configs); deterministic uniform selection from verified PB-R1A manifest; one fit per rotation seeds list all five for aggregation.",
            "reuse": "3m uniform T=1 native/PCA16 reused PB-R1A verified cells; 10m uniform T=1 native/PCA16 coincide with new learning-curve cells and are fitted once.",
            "reporting_only": "descriptive sensitivity only; no evaluation-label selection, no tuning, no gate.",
        },
        "selection_comparison": {
            "budgets": B.SELECTION_BUDGETS,
            "blocks_per_anchor": {"3m": int(B.BLOCKS_PER_ANCHOR["3m"]), "10m": int(B.BLOCKS_PER_ANCHOR["10m"])},
            "block_rows": B.BLOCK_ROWS,
            "block_seconds": B.BLOCK_SECONDS,
            "methods": ["uniform", "kcenter_imu", "doptimal_imu"],
            "representation": "pca16",
            "temperature": 1.0,
            "candidate_pool": "for each anchor independently all full nonoverlapping 10-row blocks of its sampled timeline (n_full=floor(T_s/10)); identical candidate pool for all methods; block feature = arithmetic mean of the 10 standardized PCA16 IMU rows of the block fitted only on unpaired IMU pool.",
            "equal_budget": "each of the 3 anchors contributes exactly k=6 (3m) or 20 (10m) distinct blocks; rows from selected blocks sorted ascending across anchors in fixed role order.",
            "kcenter_imu": "per-anchor deterministic greedy farthest-point k-center ordering on 16-d block-mean Euclidean distances: start with block minimizing distance to arithmetic mean of all candidate block features; repeatedly add block maximizing minimum Euclidean distance to selected centers; exact ties smallest block index; select order up to max 20 blocks, 3m prefix of 10m.",
            "doptimal_imu": "per-anchor deterministic greedy regularized D-optimal ordering: augment block feature z with intercept row x=[1,z] in R^17; fixed lambda=1.0; A=lambda*I; repeatedly add candidate maximizing x^T A^{-1} x (exact log-determinant increment); exact ties smallest block index; A<-A+x x^T; select order up to max 20 blocks, 3m prefix of 10m.",
            "information_guards": "selection functions receive only IMU block-mean feature matrices; no video features, teacher outputs, labels or evaluation data; after selection only selected anchor video rows loaded; matched supervised IMU reference fit logistic on exact selected anchor IMU rows with anchor labels (privileged) evaluated on eval IMU.",
            "post_hoc_coverage": "computed after selection: actual duration, 19/18 class counts, coverage fractions, normalized entropy, class redundancy, effective classes, temporal redundancy, IMU/video block feature cosine redundancy; labels/features never used for selection/tuning.",
            "comparisons": "uniform vs kcenter/doptimal and kcenter vs doptimal for soft distillation and matched supervised IMU; soft-minus-matched gaps; participant bootstrap CIs; descriptive no gate.",
        },
        "metrics_and_statistics": {
            "primary": "participant-averaged macro-F1 over fixed 19 classes zero_division=0",
            "secondary": ["balanced_accuracy", "foreground_macro_f1 over fixed 18 activity classes", "accuracy", "per-class precision/recall/F1/support"],
            "hierarchy": "per-participant mean over 4 evaluation rotations x 5 seed units =20 units first; equal-participant aggregate over 17 participants",
            "bootstrap": {
                "draws": B.BOOTSTRAP_DRAWS, "paired": True,
                "rng": "numpy PCG64 SeedSequence([20261229, comparison_index, metric_index]) with comparison_index 1-based deterministic ordered comparison list in pbr1b_aggregate.py / task1 script and metric_index macro_f1=1, balanced_accuracy=2, foreground_macro_f1=3",
                "resample": "17 participant indices with replacement; paired difference of equal-participant means; linear 2.5/97.5 percentiles; descriptive only",
            },
            "task1_existing_contrasts": "all_pair soft_distill - soft_distill_shuffled native/PCA16 with published PB-R1A CI reconstructed under PB-R1A comparison index; 3m uniform-contiguous, random-contiguous, random-uniform and all_pair-3m allocation contrasts with PB-R1B bootstrap keys; existing PB-R1A aggregate/private participant-mean parity checked at atol=1e-8 rtol=1e-6.",
            "task1_audits": "teacher convergence/quality (privileged eval-video metrics), teacher soft-target background/class distribution on selected anchor video, student predicted background collapse/class coverage, soft-fit optimization convergence metadata, representation design Gram condition/effective rank native vs PCA16; no label use for tuning.",
            "coverage_vs_efficiency": "descriptive comparison of post-hoc coverage with soft/shuffled/matched performance; soft-minus-shuffled isolates paired transfer signal at identical coverage; soft-minus-matched supervised IMU gap measures transfer efficiency shortfall; no causal claim.",
            "no_gates": "PB-R1B is exploratory diagnostics only; no new gates and no changes to historical PB-R1A gates/failures.",
        },
        "expected_counts": {
            "rotations": 17,
            "new_conditions_per_rotation": 32,
            "new_paired_learning_fits_per_rotation": 42,
            "new_shuffled_learning_fits_per_rotation": 120,
            "new_sensitivity_fits_per_rotation_excluding_4_reused_cells": 32,
            "new_selection_soft_and_matched_fits_per_rotation": 8,
            "new_total_fits_per_rotation": 202,
            "new_total_fits_all_rotations": 3434,
            "new_cells_per_rotation": 170,
            "new_sensitivity_cells_per_rotation": 36,
            "reused_pbr1a_cells_checked_per_rotation_expected": 84,
            "reused_pbr1a_fit_ids_checked_per_rotation_expected": 84,
        },
        "analysis_outputs": {
            "protocol": "acmmm/paper_b/pbr1b/CMJ_PBR1B_PROTOCOL_FROZEN.json",
            "task1_audit": "acmmm/paper_b/pbr1b/CMJ_PBR1B_TASK1_AUDIT.json",
            "results_json": "acmmm/paper_b/PB_R1B_RESULTS.json",
            "comparison_csv": "acmmm/paper_b/CMJ_PBR1B_COMPARISON_TABLE.csv",
            "report": "acmmm/paper_b/PB_R1B_REPORT.md",
            "task_receipts": "acmmm/paper_b/pbr1b/CMJ_PBR1B_TASK{1,2,3,4,5}_VERIFICATION_RECEIPT.json",
            "final_receipt": "acmmm/paper_b/CMJ_PBR1B_FINAL_VERIFICATION_RECEIPT.json",
            "resource_accounting": "acmmm/paper_b/CMJ_PBR1B_RESOURCE_ACCOUNTING.json",
            "checklist": "acmmm/paper_b/pbr1b/CMJ_PBR1B_CHECKLIST.json",
            "execution_state": "acmmm/paper_b/pbr1b/CMJ_PBR1B_EXECUTION_STATE.json",
            "job_manifest": "acmmm/paper_b/pbr1b/CMJ_PBR1B_JOB_MANIFEST.json",
        },
        "independent_verification": {
            "checker": "acmmm/paper_b/pbr1b/pbr1b_verify.py (standalone; no production pbr1a/pbr1b imports)",
            "stages": [
                "Task1: reconstruction parity, contrasts/CIs, teacher/background/coverage/convergence/conditioning audits",
                "Task2: learning-curve cells/manifests/shuffles/model-map prediction reconstruction/metrics and representative optimization replay",
                "Task3: sensitivity grid/dims/temps/teacher parity/model-map predictions and representative replays",
                "Task4: independent IMU-only selection replay, candidate pool/equal budgets/no video-or-label guard/diagnostics/soft and matched model-map reconstruction/replay",
                "Task5/final: aggregate JSON/CSV/contrast/bootstrap/coverage reconstruction, privacy, caps, historical preservation, final receipt",
            ],
            "tolerances": {
                "discrete_integer_bool_string_prediction_exact": True,
                "float64_atol": 1e-8, "float64_rtol": 1e-6,
                "no_tolerance_relaxation": True,
            },
        },
        "resource_rules": {
            "cpu_core_hours_cap": 50.0,
            "new_private_bytes_cap": 5368709120,
            "gpu_hours": 0.0,
            "downloads_datasets_packages_checkpoints": 0,
            "installations": 0,
            "slurm_required_for_scoring": True,
            "accounting": "all attempts including failures counted from Slurm sacct + conservative local accounting; new private outputs only under pbr1b root; public additions public-safe aggregate/report/code only",
            "public_bytes_cap": 12000000,
        },
        "failure_handling": {
            "preserve_failures": True,
            "no_tolerance_relaxation": True,
            "no_outcome_selection": True,
            "continue_after_verified_negative_results": True,
            "failed_attempts_logged_in": "public job manifest/resource ledger/accounting and private logs; no retrospective overwrite",
        },
        "protocol_generation_note": "additive exploratory PB-R1B protocol generated and committed before any PB-R1B real-data scoring or task1 reconstruction output; PB-R1A historical evidence preserved read-only.",
    }
    out = os.path.join(B.STAGE_PUBLIC, "CMJ_PBR1B_PROTOCOL_FROZEN.json")
    B.save_json_atomic(out, proto)
    print(json.dumps({
        "protocol_path": out,
        "protocol_sha256": B.sha256_file(out),
        "base_head": head,
        "pinned_code": code_hashes,
        "reused_code": reused_hashes,
        "pbr1a_results_sha256": proto["prerequisites"]["pbr1a_results_sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
