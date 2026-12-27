#!/usr/bin/env python3
"""Generate PB-R1A protocol JSON from the outcome-blind audit receipt and code hashes.

Run only after pbr1a_audit.py passes. The resulting protocol is committed before
any real-data prediction/scoring run.
"""
from __future__ import annotations

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbr1a_common as P


def main():
    audit_path = os.path.join(P.STAGE_PUBLIC, "CMJ_PBR1A_AUDIT_RECEIPT.json")
    audit = P.load_json(audit_path)
    if audit.get("status") != "AUDIT_PASSED_AWAITING_PROTOCOL_FREEZE" or not audit.get("passed"):
        raise RuntimeError("audit must pass before protocol freeze")
    code_files = [
        "acmmm/paper_b/pbr1a/pbr1a_preprocess.py",
        "acmmm/paper_b/pbr1a/pbr1a_common.py",
        "acmmm/paper_b/pbr1a/pbr1a_core.py",
        "acmmm/paper_b/pbr1a/pbr1a_audit.py",
        "acmmm/paper_b/pbr1a/pbr1a_run.py",
        "acmmm/paper_b/pbr1a/pbr1a_aggregate.py",
    ]
    code_hashes = {rel: P.sha256_file(os.path.join(REPO, rel)) for rel in code_files}
    head = os.popen(f"git -C {P.REPO_ROOT} rev-parse HEAD").read().strip()
    proto = {
        "schema": "cmj-pbr1a-protocol-v1",
        "campaign": "ACM MM 2027 Paper B PB-R1A real-data recognition, few-pair transfer and temporal allocation feasibility",
        "status": "FROZEN_BEFORE_SCORING",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_head": head,
        "branch": "codex/acmmm-robust-fusion",
        "repository": "https://github.com/0oJimmyo0/EEG_FMRI",
        "authorized_worktree": P.REPO_ROOT,
        "public_output": "acmmm/paper_b/pbr1a/",
        "private_root": P.PRIVATE_ROOT,
        "authorized_data_access": "read-only existing WEAR development cache sbj_1..17 and associated development annotations under pbn3a/pbn3b; sbj_0/sealed/unacquired data never accessed; pbn3a/pbn3b private files unchanged.",
        "audit_receipt": {
            "path": "acmmm/paper_b/pbr1a/CMJ_PBR1A_AUDIT_RECEIPT.json",
            "sha256": P.sha256_file(audit_path),
            "manifest_master_sha256": audit["manifest"]["master_sha256"],
            "status": audit["status"],
        },
        "scope_and_prohibitions": {
            "pb_r1a_only": True,
            "stop_after": "verified PB-R1A closeout",
            "no_pb_r1b_r2_or_dataset_acquisition": True,
            "no_downloads_of_datasets_packages_checkpoints": True,
            "no_installations": True,
            "no_external_datasets": True,
            "no_gpu": True,
            "no_sbj0_sealed_data": True,
            "no_jepa": True,
            "no_new_methodology": True,
            "no_synthetic_campaigns": True,
            "no_historical_changes": True,
            "cpu_only_slurm": True,
            "float64": True,
            "no_private_data_or_participant_outputs_public": True,
            "no_target_labels_for_transfer_or_tuning": True,
        },
        "source_references": {
            "wear": {"repo": "https://github.com/mariusbock/wear", "commit": "65cb6c4fda912dbce9b243e67d8a9bc73f4d87ba"},
            "platonic_reasoning": {"repo": "https://github.com/galilai-group/platonic-reasoning", "commit": "214d2d8e9025b4cea17d89783381f972a8bfdb9d"},
            "lightalign": {"arxiv": "2611.20000", "url": "https://arxiv.org/abs/2611.20000", "note": "ridge-style baseline only; no official reproduction claim"},
            "comodo": {"arxiv": "2503.07259", "url": "https://arxiv.org/abs/2503.07259", "note": "conceptual cross-modal distillation reference; no encoder training or official reproduction claim"},
            "multimodal_active_learning": {"arxiv": "2510.03247", "url": "https://arxiv.org/abs/2510.03247", "note": "selection/coverage context; PB-R1A uses only prespecified label-blind temporal block sampling, not active learning"},
        },
        "pinned_code_sha256": code_hashes,
        "participants": {
            "authorized": P.PARTICIPANTS,
            "seeds": P.SEEDS,
            "n_rotations": P.N_ROTATIONS,
            "rotation_definition": "rotation r=0..16; positions p=1..17 map to sbj_{1+((p-1+r) mod 17)}; positions 1-5 unlabeled IMU-only, 6-10 labeled video-only, 11-13 unlabeled paired anchors, 14-17 held-out evaluation; roles disjoint and cover all 17 in every rotation.",
            "role_positions": P.ROLE_POSITIONS,
            "rotation_role_order": list(P.ROLE_ORDER),
        },
        "temporal_and_label_rules": {
            "feature_grid": "original WEAR rows t cover [0.5*t, 0.5*t+1.0) s; nonoverlapping 1 s rows j use original row 2*j, support [j, j+1] s, center j+0.5 s; T_s=ceil(T_orig/2).",
            "boundary_rule": "continuous recognition including background; assign activity class c=label_id+1 (1..18) iff midpoint j+0.5 lies in half-open annotation interval [start,end); otherwise background class 0; no transition exclusions, no dropping rows.",
            "classes": "fixed 19 classes: 0=background/null, 1..18=official activity label_id+1.",
            "temporal_tail": "available uniform 1 s grid is used; no gap bridging or trajectory boundary crossing.",
        },
        "label_access_matrix": {
            "video_labeled_5": "labels read for video teacher and supervised video reference; video features used as unpaired visual pool; IMU never loaded for these participants.",
            "imu_only_5": "IMU features used as unpaired inertial pool; labels never read.",
            "paired_anchor_3": "paired IMU/video features used for selection/diagnostics and transfer; labels never passed to selection, preprocessing, transfer fitting or tuning; labels read only by privileged supervised IMU/fusion and matched-duration labeled IMU references and by post-hoc selection coverage diagnostics.",
            "eval_4": "IMU lookups/features used for IMU-only deployment prediction; video features used only by privileged video/fusion references; labels used only for metric computation after predictions.",
            "privileged_references": "reported separately from label-free transfer and excluded from transfer gates G2-G4; supervised video uses eval video; supervised IMU/fusion and matched-duration labeled IMU use anchor ground-truth labels only (never evaluation labels).",
        },
        "preprocessing": {
            "fit_only_on": "unpaired modality pools per rotation: 5 IMU-only participants for inertial; 5 labeled video-only participants for visual. Anchors and evaluation never fit statistics.",
            "native_primary": "per-feature mean and population std ddof=0 over stacked sampled rows; std floor 1e-12; constant dims produce zero standardized values; all 600 inertial / 2048 visual dimensions retained.",
            "pca16_diagnostic": "same per-feature standardization; active-dim covariance ddof0; symmetric eigh; top d=16 components with singular value > max(N,D_active)*eps*smax; deterministic sign positive at first max-abs loading (tie smallest index); component standardization ddof0; padded components zero/mean0/scale1.",
            "float64": True,
            "feature_normalization": "no row L2 normalization; deviation from LightAlign paper's embedding normalization explicitly retained for native feature consistency; no official reproduction claim.",
        },
        "selection_manifests": {
            "budgets_seconds_total": P.BUDGETS_SECONDS,
            "block_seconds": P.BLOCK_SECONDS,
            "block_rows": P.BLOCK_ROWS,
            "blocks_per_anchor": P.BLOCKS_PER_ANCHOR,
            "equal_duration_per_anchor": "each of 3 anchor participants contributes equal number of nonoverlapping full 10 s blocks: 2/6/20/60 blocks per anchor for 1/3/10/30 min total budgets.",
            "strategies": {
                "contiguous": "first k full 10 s blocks in chronological order per anchor (prefix nested).",
                "uniform": "nested farthest-point ordering of full block indices on each anchor's one-dimensional timeline, starting at floor((n-1)/2), repeatedly selecting maximum minimum distance with smallest-index tie-break; prefix nested and equal k per anchor.",
                "random": "independent uniform random permutation of full block indices per anchor slot with PCG64 SeedSequence([2027, seed, rotation, anchor_slot]); prefix nested and equal k per anchor; seed-dependent.",
            },
            "all_pair": "all sampled rows of all 3 anchor participants (including leftover tail rows when T_s not multiple of 10); full blocks used only for block-level post-hoc redundancy summary.",
            "label_blind": True,
            "feature_blind_selection": True,
            "no_unselected_video_access_for_selection": True,
            "manifests": "85 private rotation x seed JSON manifests generated before scoring; canonical hashes and master hash recorded in audit receipt and protocol; scorer verifies master hash and reads only selected rows of anchor video for budget conditions.",
            "post_hoc_reporting": "actual duration, 19-class and foreground class coverage, class entropy/redundancy, temporal block proximity, and block-mean native-feature cosine redundancy (IMU/video) reported per cell after selection; labels/features not used to select or tune.",
        },
        "methods": {
            "teacher": "multinomial L2 logistic regression (sklearn lbfgs, C=1.0, balanced class weights, max_iter=1000, tol=1e-4, fit_intercept=True) fit on all sampled rows of the 5 labeled video-only participants; linear logits used as frozen teacher; class argmax ties choose smallest class.",
            "majority": "constant argmax source class count from labeled video-only rows.",
            "privileged_references": {
                "supervised_video": "teacher logistic evaluated on evaluation video features (native/PCA16).",
                "supervised_imu": "same logistic configuration fit on all sampled IMU rows of the 3 paired anchors with anchor labels; evaluated on evaluation IMU.",
                "supervised_fusion": "same logistic configuration fit on concatenated standardized IMU+video rows of the 3 paired anchors with anchor labels; evaluated on concatenated evaluation features.",
                "matched_duration_labeled_imu": "same logistic configuration fit on exactly the selected anchor IMU rows with anchor labels for each budget/strategy/seed; at all_pair identical to supervised_imu; evaluated on evaluation IMU.",
            },
            "lightalign_ridge_primary": "full-feature multi-output ridge from standardized IMU anchor rows to standardized video anchor rows with intercept (centered target), closed-form GCV over fixed alpha grid logspace(-1,5,13) selecting alpha label-free; compose with frozen linear teacher logits for evaluation IMU. Label-free ridge regularization sensitivity reports macro-F1 across all 13 alphas and GCV curves without changing primary selection.",
            "direct_logit_ridge": "same ridge/GCV/intercept conventions regressing standardized IMU anchor rows directly on teacher linear logits (19 targets); separate alpha by GCV on logits.",
            "procrustes": "centered rectangular orthogonal Procrustes minimizing ||XQ-Y||_F via SVD of X_c^T Y_c, Q=U V^T mapping IMU to video; compose with frozen linear teacher logits.",
            "soft_label_distillation": "linear 19-class softmax student on standardized IMU anchor rows trained by soft-target cross-entropy to teacher softmax probabilities T=1 (no hard labels, L2 penalty 0.5||W||^2 with C=1.0, L-BFGS-B maxiter=400, deterministic init), evaluated on IMU.",
            "historical_predictive_alignment": "prior PB-P2A method G operator-commutator alignment: normalized-loss ridge direct temporal operators on unpaired modality pools with horizons {1,2,4,8}, rho=1e-3; anchor+commutator objective lambda=1, gamma=1e-3. PCA16 uses exact dense normal-equation solve. Native uses matrix-free preconditioned CG on same objective (diagonal Hessian preconditioner, maxiter=150, rtol=1e-8, deterministic zero init; convergence/residual recorded, no tolerance relaxation).",
            "shuffled_pair_controls": "for each of the five transfer methods at all_pair, replace anchor paired video rows by a seeded global permutation of the selected anchor video rows (PCG64 SeedSequence([2028, seed, rotation])); refit/evaluate same method. Primary ridge shuffled control repeated over all 5 seeds; other shuffled controls repeated over 5 seeds at all_pair.",
            "linear_ridge_logit_equivalence": "algebraic composition check: ridge X->Y composed with linear teacher logits must equal direct ridge X->teacher-logits when centering, intercept and alpha are matched. Verified on every rotation/representation at all_pair at atol 1e-8 plus independent synthetic check.",
            "transfer_grid": {
                "lightalign_ridge": "all_pair + all 4 budgets x 3 strategies x 5 seeds, native and PCA16, plus shuffled controls all_pair",
                "other_four_transfer_methods": "all_pair + 3-minute x 3 strategies x 5 seeds, native and PCA16, plus shuffled controls all_pair",
                "matched_duration_labeled_imu": "all_pair + all 4 budgets x 3 strategies x 5 seeds, native and PCA16",
                "privileged_supervised_refs": "all_pair, native and PCA16",
            },
            "leakage_guards": "Tuning/alpha selection uses GCV only on paired features/targets, never evaluation labels. Transfer fitting functions never receive activity labels. Evaluation labels used only for metric computation after predictions.",
        },
        "metrics_and_statistics": {
            "primary": "participant-averaged macro-F1 over fixed 19 classes with zero_division=0.",
            "secondary": ["balanced_accuracy (sklearn present-class recall mean)", "foreground_macro_f1 over fixed 18 activity classes", "accuracy", "per-class precision/recall/F1/support for all 19 classes"],
            "hierarchy": "per-participant metric mean over its 4 evaluation rotations x 5 seeds = 20 units first; equal-participant aggregate = unweighted mean across 17 participants; std/sem/median/min/max across participant means.",
            "negative_transfer": "fraction of 17 participants whose participant-mean macro-F1 is strictly below comparator (majority, supervised_imu at all_pair; own shuffled control for transfer methods).",
            "bootstrap": {
                "draws": 10000, "paired": True,
                "rng": "numpy PCG64 SeedSequence([20261229, comparison_index, metric_index])",
                "resample": "sample 17 participant indices with replacement; paired difference of equal-participant means; linear 2.5/97.5 percentiles; descriptive 95% CI, not confirmatory p-value.",
                "metrics": ["macro_f1", "balanced_accuracy", "foreground_macro_f1"],
            },
            "gates": {
                "G1": "native all_pair supervised video macro-F1 > 0.40 AND supervised IMU macro-F1 > 0.40.",
                "G2": "native all_pair LightAlign-style ridge macro-F1 minus its shuffled-pair control macro-F1 >= 0.05.",
                "G3": "native all_pair LightAlign-style ridge macro-F1 minus strongest native 3-minute transfer baseline (max over five transfer methods x three strategies; lexicographic tie-break) >= 0.05.",
                "G4": "native 3-minute random-dispersed LightAlign-style ridge macro-F1 minus contiguous macro-F1 >= 0.03.",
                "uniform_reporting": "uniform-vs-contiguous and random-vs-uniform at 3 min reported separately, not gated.",
                "no_outcome_changes": "thresholds and definitions frozen; negative outcomes reported without changes.",
            },
        },
        "analysis_outputs": {
            "aggregate_json": "acmmm/paper_b/PB_R1A_RESULTS.json",
            "comparison_csv": "acmmm/paper_b/CMJ_PBR1A_COMPARISON_TABLE.csv",
            "report": "acmmm/paper_b/PB_R1A_REPORT.md",
            "independent_receipt": "acmmm/paper_b/pbr1a/CMJ_PBR1A_INDEPENDENT_VERIFICATION_RECEIPT.json",
            "resource_accounting": "acmmm/paper_b/CMJ_PBR1A_RESOURCE_ACCOUNTING.json",
            "final_receipt": "acmmm/paper_b/CMJ_PBR1A_FINAL_VERIFICATION_RECEIPT.json",
            "checklist": "acmmm/paper_b/pbr1a/CMJ_PBR1A_CHECKLIST.json",
            "decision_record": "acmmm/paper_b/pbr1a/CMJ_PBR1A_DECISION_RECORD.md",
            "progress_record": "acmmm/paper_b/pbr1a/CMJ_PBR1A_PROGRESS_RECORD.md",
            "execution_state": "acmmm/paper_b/pbr1a/CMJ_PBR1A_EXECUTION_STATE.json",
            "job_manifest": "acmmm/paper_b/pbr1a/CMJ_PBR1A_JOB_MANIFEST.json",
            "resource_ledger": "acmmm/paper_b/pbr1a/CMJ_PBR1A_RESOURCE_LEDGER.json",
            "source_matrix": "acmmm/paper_b/pbr1a/CMJ_PBR1A_SOURCE_MATRIX.md",
        },
        "independent_verification": {
            "checker": "acmmm/paper_b/pbr1a/indep_verify_pbr1a.py (no production scoring imports)",
            "required_checks": [
                "protocol/code/audit/data/manifest hashes and sbj_0 avoidance",
                "label-access matrix and role/rotation isolation",
                "manifest reconstruction label/feature-blind, nested/equal-duration, no unselected video access in transfer budget conditions, post-hoc coverage/redundancy",
                "preprocessing native/PCA16 independent reconstruction from unpaired pools only",
                "representative model replay and prediction reconstruction (primary all rotations; other methods sampled; shuffled controls; historical solvers residue)",
                "linear ridge/logit equivalence under matched conventions",
                "metrics hierarchy/metrics/per-class/negative-transfer reconstruction",
                "10,000-draw paired participant bootstrap CIs and gate reconstruction",
                "aggregate JSON/CSV consistency and public privacy",
                "resource caps/Slurm accounting/failure preservation and historical evidence unchanged",
            ],
            "tolerances": {
                "discrete_integer_bool_string_prediction_exact": True,
                "float64_atol": 1e-8, "float64_rtol": 1e-6,
                "iterative_pcg_qualification": "relative residual recorded; solver convergence and replay deterministic; no post-hoc tolerance relaxation",
                "no_tolerance_relaxation": True,
            },
        },
        "resource_rules": {
            "cpu_core_hours_cap": 50.0,
            "new_private_bytes_cap": 5368709120,
            "gpu_hours": 0.0,
            "downloads_of_datasets_packages_checkpoints": 0,
            "slurm_required_for_scoring": True,
            "accounting": "all attempts including failures counted from Slurm sacct + conservative local accounting; private outputs only under pbr1a root; public additions public-safe aggregate/report/code only.",
            "public_bytes_cap": 12000000,
        },
        "failure_handling": {
            "preserve_failures": True,
            "no_tolerance_relaxation": True,
            "no_outcome_selection": True,
            "failed_attempts_logged_in": "public job manifest/resource ledger/accounting and private logs; no retrospective overwrite.",
        },
        "protocol_generation_note": "generated after outcome-blind audit pass; no real-data score computed before this freeze commit.",
    }
    out = os.path.join(P.STAGE_PUBLIC, "CMJ_PBR1A_PROTOCOL_FROZEN.json")
    P.save_json_atomic(out, proto)
    print(json.dumps({
        "protocol_path": out,
        "protocol_sha256": P.sha256_file(out),
        "audit_receipt_sha256": proto["audit_receipt"]["sha256"],
        "manifest_master_sha256": proto["audit_receipt"]["manifest_master_sha256"],
        "pinned_code": code_hashes,
    }, indent=2))


if __name__ == "__main__":
    main()
