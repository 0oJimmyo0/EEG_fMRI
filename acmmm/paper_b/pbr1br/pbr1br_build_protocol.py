#!/usr/bin/env python3
"""Generate the frozen PB-R1B-R additive protocol before any new scoring.

Pins production code (common, solver, worker, aggregate, task1 corrected audit)
and historical PB-R1B output hashes to be preserved unchanged.
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbr1br_common as B  # noqa: E402


def main():
    if os.path.exists(B.PROTOCOL_PATH):
        raise RuntimeError("protocol already exists; preserve and version instead of overwrite")
    for p in (B.TASK1_AUDIT_PATH, B.TASK1_ERRATUM_PATH):
        if os.path.exists(p):
            raise RuntimeError(f"task1 output exists before protocol freeze: {p}")
    if os.path.isdir(os.path.join(B.PRIVATE_ROOT, "rotations")) and \
            glob.glob(os.path.join(B.PRIVATE_ROOT, "rotations", "rot*.json")):
        raise RuntimeError("scoring rotations exist before protocol freeze")
    if B.sha256_file(B.PBR1A_PROTOCOL_PATH) != B.PBR1A_PROTOCOL_SHA:
        raise RuntimeError("PB-R1A protocol hash mismatch")
    if B.sha256_file(B.PBR1B_PROTOCOL_PATH) != B.PBR1B_PROTOCOL_SHA:
        raise RuntimeError("PB-R1B protocol hash mismatch")
    code_files = [
        "acmmm/paper_b/pbr1br/pbr1br_common.py",
        "acmmm/paper_b/pbr1br/pbr1br_solver.py",
        "acmmm/paper_b/pbr1br/pbr1br_worker.py",
        "acmmm/paper_b/pbr1br/pbr1br_aggregate.py",
        "acmmm/paper_b/pbr1br/pbr1br_task1_audit.py",
    ]
    code_hashes = {rel: B.sha256_file(os.path.join(B.REPO_ROOT, rel)) for rel in code_files}
    reused_files = [
        "acmmm/paper_b/pbr1a/pbr1a_common.py",
        "acmmm/paper_b/pbr1a/pbr1a_preprocess.py",
        "acmmm/paper_b/pbr1a/pbr1a_core.py",
    ]
    reused_hashes = {rel: B.sha256_file(os.path.join(B.REPO_ROOT, rel)) for rel in reused_files}
    # Preserve historical PB-R1B public outputs: hash all existing stage files/top deliverables.
    hist_public = [
        "acmmm/paper_b/PB_R1B_RESULTS.json",
        "acmmm/paper_b/CMJ_PBR1B_COMPARISON_TABLE.csv",
        "acmmm/paper_b/PB_R1B_REPORT.md",
        "acmmm/paper_b/CMJ_PBR1B_RESOURCE_ACCOUNTING.json",
        "acmmm/paper_b/CMJ_PBR1B_FINAL_VERIFICATION_RECEIPT.json",
    ]
    hist_public += sorted([os.path.relpath(p, B.REPO_ROOT) for p in
                           glob.glob(os.path.join(B.PBR1B_STAGE, "*")) if os.path.isfile(p)])
    historical_hashes = {rel: B.sha256_file(os.path.join(B.REPO_ROOT, rel))
                         for rel in sorted(set(hist_public)) if os.path.isfile(os.path.join(B.REPO_ROOT, rel))}
    head = os.popen(f"git -C {B.REPO_ROOT} rev-parse HEAD").read().strip()
    proto_1a = B.load_json(B.PBR1A_PROTOCOL_PATH)
    proto_1b = B.load_json(B.PBR1B_PROTOCOL_PATH)
    proto = {
        "schema": "cmj-pbr1br-protocol-v1",
        "campaign": "ACM MM 2027 Paper B PB-R1B-R convergence correction and 2x2 teacher x student transfer saturation diagnostics",
        "status": "FROZEN_BEFORE_SCORING",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_head": head,
        "branch": "codex/acmmm-robust-fusion",
        "repository": "https://github.com/0oJimmyo0/EEG_FMRI",
        "authorized_worktree": B.REPO_ROOT,
        "public_output": "acmmm/paper_b/pbr1br/",
        "public_deliverables_root": "acmmm/paper_b/",
        "private_root": B.PRIVATE_ROOT,
        "scope_and_prohibitions": {
            "pb_r1b_r_only": True,
            "stop_after": "verified PB-R1B-R closeout",
            "no_pb_r2_followon": True,
            "no_sealed_sbj0_data": True,
            "no_downloads_datasets_packages_checkpoints": True,
            "no_installations": True,
            "no_gpu": True,
            "no_new_datasets": True,
            "no_new_methods_or_retrospective_gates": True,
            "no_target_label_tuning": True,
            "preserve_historical_pbr1a_pbr1b_outputs": True,
            "inherit_verified_splits_seeds_metrics_bootstrap_information_restrictions": True,
            "cpu_only_slurm": True,
            "float64": True,
            "no_private_payloads_public": True,
        },
        "prerequisites": {
            "pbr1a_protocol_sha256": B.PBR1A_PROTOCOL_SHA,
            "pbr1b_protocol_sha256": B.PBR1B_PROTOCOL_SHA,
            "pbr1a_manifest_master_sha256": proto_1a["audit_receipt"]["manifest_master_sha256"],
            "pbr1a_reused_pinned_code_sha256": reused_hashes,
            "historical_pbr1b_public_outputs_sha256_preserved": historical_hashes,
            "pbr1b_results_sha256": B.sha256_file(os.path.join(B.PUBLIC_ROOT, "PB_R1B_RESULTS.json")),
            "pbr1b_task1_audit_sha256": B.sha256_file(os.path.join(B.PBR1B_STAGE, "CMJ_PBR1B_TASK1_AUDIT.json")),
            "pbr1b_new_fit_convergence_sha256": B.sha256_file(os.path.join(B.PBR1B_STAGE, "CMJ_PBR1B_NEW_FIT_CONVERGENCE.json")),
            "pbr1b_report_sha256": B.sha256_file(os.path.join(B.PUBLIC_ROOT, "PB_R1B_REPORT.md")),
        },
        "pinned_code_sha256": code_hashes,
        "task1_convergence_erratum": {
            "defect": "pbr1b_task1_audit used a per-representation fit_id set across all rotations, counting only rotation0 (13 fits/rep) instead of (rotation,fit_id) 221/rep; pca16 maxima and group denominators also affected; PB-R1B stage1 verifier replicated same dedup logic.",
            "corrected_key": "(rotation, fit_id)",
            "expected_existing_soft_fits_per_rep": 221,
            "expected_existing_groups_per_rep": {
                "all_pair|soft_distill": 17, "all_pair|soft_distill_shuffled": 85,
                "3m_contiguous|soft_distill": 17, "3m_uniform|soft_distill": 17,
                "3m_random|soft_distill": 85,
            },
            "expected_new_fit_categories": {
                "learning_paired_new": 714, "learning_shuffled_new": 2040,
                "sensitivity_new": 544, "selection_soft_new": 68, "selection_matched_new": 68,
                "total": 3434,
            },
            "historical_outputs_preserved_byte_identical": True,
            "deliverables": {
                "convergence_audit": "acmmm/paper_b/pbr1br/CMJ_PBR1BR_TASK1_CONVERGENCE_AUDIT.json",
                "erratum": "acmmm/paper_b/pbr1br/CMJ_PBR1BR_TASK1_ERRATUM.json",
            },
            "downstream_scope": "no scored prediction/metric/contrast changes; convergence audit denominators/maxima corrected; historical PB-R1B report/audit preserved with erratum pointer",
        },
        "solver": {
            "objective_unchanged": "0.5*||W||_F^2 + C*sum_rows_cross_entropy(P,softmax(XW+b))",
            "C": 1.0,
            "P": "normalized teacher softmax probabilities at T=1",
            "deterministic_init": "W=0; b=log(mean target prior clipped 1e-12)",
            "method": "scipy L-BFGS-B stage (maxiter=800, maxfun=50000, ftol=0.0, gtol=1e-10, maxls=50, maxcor=30) followed by preconditioned Newton-CG polish on the same objective",
            "newton_settings": {"maxiter": 30, "cg_maxiter": 250, "cg_rtol": 1e-5,
                                "line_search": "Armijo backtracking up to 50 halvings", "preconditioner": "diagonal Hessian approximation"},
            "acceptance_rule": "strict final gradient infinity norm <= 1e-8 and finite objective; non-convergence raises RuntimeError; never silently accept iteration-limit failure",
            "objective_gradient_checks": "finite-difference central gradient and directional checks on deterministic synthetic problem at worker start + final recomputed objective/gradient after every fit; independent verifier finite-difference and reference solver replay",
        },
        "scoring_grid": {
            "rotations": 17,
            "seeds": B.SEEDS,
            "conditions": B.CONDITIONS,
            "budgets": {"3m": "uniform selected rows (6 blocks/anchor)", "10m": "uniform selected rows (20 blocks/anchor)",
                        "30m": "uniform selected rows (60 blocks/anchor)", "all": "all available anchor rows all_pair"},
            "teacher_representations": B.REPS,
            "student_representations": B.REPS,
            "temperature": 1.0,
            "primary_method": "soft_distill_converged",
            "matched_shuffled_control": "for each condition x teacher x student x seed in 5 seeds, permutation rng PCG64 SeedSequence([2028,seed,rotation]).permutation(n_rows) applied to aligned selected anchor video rows/soft targets; X_imu unchanged; solver unchanged objective",
            "teacher_source": "verified PB-R1A teacher maps W__supervised_video_{native,pca16} on 5 labeled video-only participants; parity-checked; no refit/change",
            "preprocessing": "identical PB-R1A unpaired-pool standardization + PCA16; parity-checked per rotation against PB-R1A summaries",
            "supervised_references_reused_with_parity": [
                "PB-R1A supervised_video native/PCA16 all_pair (teacher quality)",
                "PB-R1A matched_labeled_imu native/PCA16 all_pair/3m_uniform/10m_uniform/30m_uniform",
                "PB-R1A supervised_imu native/PCA16 all_pair",
                "PB-R1A supervised_fusion native/PCA16 all_pair",
            ],
            "old_iteration_limited_cells_reused_with_parity": [
                "PB-R1A soft_distill native/PCA16 all_pair and 3m_uniform; soft_distill_shuffled all_pair 5 seeds",
                "PB-R1B new soft_distill native/PCA16 10m_uniform/30m_uniform; soft_distill_shuffled native/PCA16 3m/10m/30m_uniform 5 seeds",
            ],
            "expected_counts_per_rotation": {
                "new_cells": 96, "new_fits": 96, "new_prediction_keys": 384, "new_model_maps": 96,
                "paired_cells_fits": 16, "shuffled_cells_fits": 80,
                "old_diagonal_cells_checked": 48, "old_diagonal_unique_fits_checked": 48,
                "supervised_cells_checked": 14, "supervised_unique_fits_checked": 12,
                "total_reused_cells_checked": 62, "total_reused_unique_fits_checked": 60,
            },
            "expected_totals_all_rotations": {"new_cells": 1632, "new_fits": 1632, "new_prediction_keys": 6528},
        },
        "metrics_statistics_and_contrasts": {
            "primary_metric": "participant-averaged macro-F1 over fixed 19 classes zero_division=0",
            "secondary": ["balanced_accuracy", "foreground_macro_f1", "accuracy", "per-class precision/recall/F1/support"],
            "extra_diagnostics": ["predicted background fraction", "predicted foreground classes present", "predicted effective classes", "predicted max class share", "predicted entropy normalized", "student soft background probability/entropy", "teacher target soft background probability/entropy/hard argmax"],
            "hierarchy": "participant mean over 4 eval rotations x 5 seed units =20 units first; equal-participant aggregate across 17",
            "bootstrap": {"draws": 10000, "paired": True,
                          "rng": "numpy PCG64 SeedSequence([20261229, comparison_index, metric_index]); comparison list deterministic in pbr1br_aggregate.py; metric_index macro_f1=1, balanced_accuracy=2, foreground_macro_f1=3",
                          "resample": "17 participant indices with replacement; linear 2.5/97.5 percentiles descriptive CI"},
            "contrasts": [
                "paired minus matched shuffled for all 2x2x4 cells",
                "teacher effect (native - PCA16) within each student representation and budget",
                "student effect (native - PCA16) within each teacher representation and budget",
                "teacher x student interaction (difference-in-differences) per budget",
                "budget gains 10m-3m, 30m-10m, all-30m, all-3m for all 2x2 combos",
                "supervised gaps: converged soft minus matched_labeled_imu at same student representation and condition",
                "optimization effects: converged diagonal minus old PB-R1A/B iteration-limited diagonal paired and shuffled cells per condition/representation",
                "teacher quality supervised_video native - PCA16",
            ],
            "no_gates": "exploratory diagnostics only; no confirmatory gates, no retrospective changes",
        },
        "analysis_outputs": {
            "protocol": "acmmm/paper_b/pbr1br/CMJ_PBR1BR_PROTOCOL_FROZEN.json",
            "task1_audit": "acmmm/paper_b/pbr1br/CMJ_PBR1BR_TASK1_CONVERGENCE_AUDIT.json",
            "task1_erratum": "acmmm/paper_b/pbr1br/CMJ_PBR1BR_TASK1_ERRATUM.json",
            "results_json": "acmmm/paper_b/PB_R1B_R_RESULTS.json",
            "comparison_csv": "acmmm/paper_b/CMJ_PBR1BR_COMPARISON_TABLE.csv",
            "report": "acmmm/paper_b/PB_R1B_R_REPORT.md",
            "task_receipts": "acmmm/paper_b/pbr1br/CMJ_PBR1BR_TASK{1,2,3,4}_VERIFICATION_RECEIPT.json",
            "final_receipt": "acmmm/paper_b/CMJ_PBR1BR_FINAL_VERIFICATION_RECEIPT.json",
            "resource_accounting": "acmmm/paper_b/CMJ_PBR1BR_RESOURCE_ACCOUNTING.json",
            "checklist": "acmmm/paper_b/pbr1br/CMJ_PBR1BR_CHECKLIST.json",
            "execution_state": "acmmm/paper_b/pbr1br/CMJ_PBR1BR_EXECUTION_STATE.json",
            "job_manifest": "acmmm/paper_b/pbr1br/CMJ_PBR1BR_JOB_MANIFEST.json",
            "resource_ledger": "acmmm/paper_b/pbr1br/CMJ_PBR1BR_RESOURCE_LEDGER.json",
            "source_matrix": "acmmm/paper_b/pbr1br/CMJ_PBR1BR_SOURCE_MATRIX.md",
        },
        "independent_verification": {
            "checker": "acmmm/paper_b/pbr1br/pbr1br_verify.py (standalone; no production pbr1a/pbr1b/pbr1br imports)",
            "stages": {
                "task1": "corrected (rotation,fit_id) convergence reconstruction, erratum denominators, new-fit total/categories/builder groups/report scope, historical preservation",
                "task2": "frozen protocol/code pins, solver objective/gradient finite-difference checks, independent reference solver replay, strict convergence checks on all fits",
                "task3": "all 17 rotations grid counts/predictions/model map reconstruction/metrics, shuffled permutation identities, preprocessing/teacher parity, reused cell parity",
                "task4": "aggregate JSON/CSV reconstruction, participant bootstrap CIs, contrasts/effects/interaction/budget/supervised gaps/optimization effects, diagnostics, privacy, resource caps, historical preservation",
            },
            "tolerances": {"discrete_integer_bool_string_prediction_exact": True,
                           "float64_atol": 1e-8, "float64_rtol": 1e-6,
                           "solver_convergence": "grad_inf_norm <= 1e-8 strictly; no relaxation",
                           "no_tolerance_relaxation": True},
        },
        "resource_rules": {
            "cpu_core_hours_cap": 25.0,
            "new_private_bytes_cap": 3221225472,
            "gpu_hours": 0.0,
            "downloads_datasets_packages_checkpoints": 0,
            "installations": 0,
            "slurm_required_for_scoring": True,
            "accounting": "all attempts including failures counted from Slurm sacct + conservative local accounting; private only under pbr1br root; public additions public-safe",
            "public_bytes_cap": 12000000,
        },
        "failure_handling": {
            "preserve_failures": True,
            "no_tolerance_relaxation": True,
            "no_silent_iteration_limit_acceptance": True,
            "no_outcome_or_gate_selection": True,
            "historical_pbr1b_outputs_preserved": True,
            "failed_attempts_logged_in": "public job manifest/accounting, private logs/attempts; no overwrite",
        },
        "protocol_generation_note": "additive PB-R1B-R protocol frozen after code/solver self-check and existing-artifact parity dry runs, before any PB-R1B-R new scoring or task1 audit output; historical PB-R1B public outputs hashed for preservation",
    }
    out = B.PROTOCOL_PATH
    B.save_json_atomic(out, proto)
    print(json.dumps({
        "protocol_path": out, "protocol_sha256": B.sha256_file(out),
        "base_head": head, "pinned_code": code_hashes,
        "pbr1b_historical_files_hashed": len(historical_hashes),
    }, indent=2))


if __name__ == "__main__":
    main()
