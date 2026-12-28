#!/usr/bin/env python3
"""Generate frozen additive PB-R1D protocol before any PB-R1D scoring."""
from __future__ import annotations

import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbr1d_common as C  # noqa: E402


def main():
    if os.path.exists(C.PROTOCOL_PATH):
        raise RuntimeError("PB-R1D protocol already exists; version instead of overwrite")
    if glob.glob(os.path.join(C.PBR1D_PRIVATE, "rotations", "rot*.json")):
        raise RuntimeError("PB-R1D rotation outputs exist before protocol freeze")
    for rel in ("PB_R1D_RESULTS.json", "CMJ_PBR1D_COMPARISON_TABLE.csv", "PB_R1D_REPORT.md"):
        if os.path.exists(os.path.join(C.PUBLIC_ROOT, rel)):
            raise RuntimeError(f"PB-R1D public output exists before freeze: {rel}")
    code_files = [
        "acmmm/paper_b/pbr1d/pbr1d_common.py",
        "acmmm/paper_b/pbr1d/pbr1d_offsets.py",
        "acmmm/paper_b/pbr1d/pbr1d_worker.py",
        "acmmm/paper_b/pbr1d/pbr1d_aggregate.py",
    ]
    reused_code = [
        "acmmm/paper_b/pbr1cr/pbr1cr_common.py",
        "acmmm/paper_b/pbr1cr/pbr1cr_match.py",
        "acmmm/paper_b/pbr1c/pbr1c_common_v2.py",
        "acmmm/paper_b/pbr1a/pbr1a_common.py",
        "acmmm/paper_b/pbr1a/pbr1a_preprocess.py",
        "acmmm/paper_b/pbr1a/pbr1a_core.py",
    ]
    code_hashes = {rel: C.sha256_file(os.path.join(C.REPO_ROOT, rel)) for rel in code_files + reused_code}
    # Historical PB-R1C-R public outputs preserved
    hist_pub = set()
    for pth in glob.glob(os.path.join(C.PBR1CR_STAGE_PUBLIC, "*")):
        if os.path.isfile(pth) and "__pycache__" not in pth:
            hist_pub.add(os.path.relpath(pth, C.REPO_ROOT))
    for pattern in ("PB_R1C_R_RESULTS.json", "CMJ_PBR1CR_COMPARISON_TABLE.csv", "PB_R1C_R_REPORT.md",
                    "CMJ_PBR1CR_RESOURCE_ACCOUNTING.json", "CMJ_PBR1CR_FINAL_VERIFICATION_RECEIPT.json"):
        pth = os.path.join(C.PUBLIC_ROOT, pattern)
        if os.path.isfile(pth):
            hist_pub.add(os.path.relpath(pth, C.REPO_ROOT))
    hist_pub_hashes = {rel: C.sha256_file(os.path.join(C.REPO_ROOT, rel)) for rel in sorted(hist_pub)}
    hist_pbr1cr_priv = {}
    for r in range(C.N_ROTATIONS):
        for rel in (f"rotations/rot{r}.json", f"models/rot{r}.npz", f"predictions/rot{r}.npz"):
            hist_pbr1cr_priv[rel] = C.sha256_file(os.path.join(C.PBR1CR_PRIVATE, rel))
    hist_pbr1c_priv = {}
    for r in range(C.N_ROTATIONS):
        for rel in (f"teachers/rot{r}.json", f"teachers/rot{r}.npz"):
            hist_pbr1c_priv[rel] = C.sha256_file(os.path.join(C.PBR1C_PRIVATE, rel))
    hist_pbr1br_priv = {}
    for r in range(C.N_ROTATIONS):
        for rel in (f"models/rot{r}.npz", f"predictions/rot{r}.npz"):
            hist_pbr1br_priv[rel] = C.sha256_file(os.path.join(C.PBR1BR_PRIVATE, rel))
    pbr1cr_proto = C.load_json(C.PBR1CR_PROTOCOL_PATH)
    pbr1c_proto = C.load_json(C.PBR1C_PROTOCOL_PATH)
    pb1br_public = pbr1cr_proto["prerequisites"]["historical_pbr1br_public_outputs_sha256_preserved"]
    head = os.popen(f"git -C {C.REPO_ROOT} rev-parse HEAD").read().strip()
    proto = {
        "schema": "cmj-pbr1d-protocol-v1",
        "campaign": "ACM MM 2027 Paper B PB-R1D teacher-side versus post-hoc adjustment mechanism identification",
        "status": "FROZEN_BEFORE_SCORING",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_head": head,
        "branch": "codex/acmmm-robust-fusion",
        "repository": "https://github.com/0oJimmyo0/EEG_FMRI",
        "authorized_worktree": C.REPO_ROOT,
        "public_output": "acmmm/paper_b/pbr1d/",
        "public_deliverables_root": "acmmm/paper_b/",
        "private_root": C.PBR1D_PRIVATE,
        "scope_and_prohibitions": {
            "pb_r1d_only": True, "stop_after": "verified PB-R1D closeout",
            "no_pb_r2_or_followon": True, "no_sealed_sbj0_data": True,
            "no_downloads_datasets_packages_checkpoints": True, "no_installations": True,
            "no_gpu": True, "no_new_datasets": True, "no_new_methods": True,
            "no_architecture_changes": True, "no_retraining": True,
            "no_target_label_tuning": True, "no_outcome_selection": True,
            "preserve_historical_pbr1cr_pbr1c_pbr1br_pbr1a_outputs_unchanged": True,
            "inherit_verified_rotations_manifests_deterministic_env_solvers_metrics_bootstrap_information_restrictions": True,
            "cpu_only_slurm": True, "float64": True, "no_private_payloads_public": True,
        },
        "prerequisites": {
            "pbr1cr_protocol_sha256": C.PBR1CR_PROTOCOL_SHA,
            "pbr1cr_results_sha256": C.sha256_file(os.path.join(C.PUBLIC_ROOT, "PB_R1C_R_RESULTS.json")),
            "pbr1c_protocol_sha256": C.PBR1C_PROTOCOL_SHA,
            "pbr1a_protocol_sha256": pbr1cr_proto["prerequisites"].get("pbr1a_protocol_sha256"),
            "pbr1b_protocol_sha256": pbr1cr_proto["prerequisites"].get("pbr1b_protocol_sha256"),
            "pbr1br_protocol_sha256": pbr1cr_proto["prerequisites"].get("pbr1br_protocol_sha256"),
            "pbr1a_manifest_master_sha256": pbr1c_proto["prerequisites"]["pbr1a_manifest_master_sha256"],
            "historical_pbr1cr_public_outputs_sha256_preserved": hist_pub_hashes,
            "historical_pbr1cr_private_dependencies_sha256_preserved": hist_pbr1cr_priv,
            "historical_pbr1c_private_dependencies_sha256_preserved": hist_pbr1c_priv,
            "historical_pbr1br_private_dependencies_sha256_preserved": hist_pbr1br_priv,
            "historical_pbr1br_public_outputs_sha256_preserved": pb1br_public,
            "reused_code_sha256": {rel: code_hashes[rel] for rel in reused_code},
        },
        "pinned_code_sha256": code_hashes,
        "numerical_environment": {
            "required_before_numpy_import": C.DETERMINISTIC_ENV,
            "inherited_from_pb_r1c_v6_and_pb_r1cr": True,
            "library_versions": {"numpy": "2.4.2", "scipy": "1.17.0", "scikit-learn": "1.8.0",
                                 "flexiblas": "3.3.1", "openblas": "0.3.24"},
        },
        "instruction_to_protocol_map": {
            "step1_reconstruct_and_reuse": {
                "instruction": "Reconstruct original and corrected student logits from existing model maps for both teacher directions, native/PCA16 students, uniform 3/10/30m and all pairs. Verify historical parity. Reuse existing fits; avoid unnecessary retraining.",
                "frozen_operation": "Original student maps (A baseline) are loaded from PB-R1B-R private models for PB-R1C-R original cell fit_ids; corrected student maps (E) are loaded from PB-R1C-R private models for bidirectional_bg_prob_match fit_ids. Teacher directions are native->PCA16 original mean BG prob and PCA16-standardized->native original mean BG prob from PB-R1C-R matching metadata. Logits are recomputed on evaluation IMU rows and selected-anchor IMU rows; predictions/metrics are checked against PB-R1B-R/PB-R1C-R stored predictions and metrics. No model is fit or updated in PB-R1D.",
                "correspondence_checks": ["predictions exact vs historical stored predictions", "19-class core metrics close at atol=1e-8/rtol=1e-6 vs PB-R1C-R stored cell metrics", "teacher deltas reconstructed from PB-R1C teacher maps and selected-anchor video logits match PB-R1C-R matching metadata", "no writes to historical private artifacts"],
            },
            "step2_posthoc_controls": {
                "instruction": "Evaluate matched post-hoc controls on ORIGINAL students A-E; stable root finding residual<=1e-10; no evaluation observations for fitting offsets; no target labels; verify B-D preserve every foreground logit difference and foreground-only argmax; report controls separately.",
                "arms": C.ARM_LABELS,
                "arm_A": "unmodified original student logits z_A = X_student @ W_original.T + b_original",
                "arm_B": "z_A + delta_teacher*e0 where delta_teacher is the corresponding PB-R1C-R teacher-side scalar delta for same rotation/condition/teacher direction, reconstructed/verified from PB-R1C teacher maps and selected-anchor video logits; no refit",
                "arm_C": "z_A + delta_C*e0 where delta_C solves mean(softmax(z_A_anchor + delta_C*e0)[:,0]) = q_corrected_teacher_anchor; z_A_anchor are original student logits on selected-anchor IMU rows; q_corrected_teacher_anchor is mean BG probability of corrected teacher logits on the identical selected anchor videos; residual<=1e-10",
                "arm_D": "z_A + delta_D*e0 where delta_D solves mean(softmax(z_A_anchor + delta_D*e0)[:,0]) = q_corrected_student_anchor; q_corrected_student_anchor is mean BG probability of corrected student E logits on the selected-anchor IMU rows; residual<=1e-10",
                "arm_E": "corrected retrained student logits z_E = X_student @ W_E.T + b_E from PB-R1C-R bidirectional_bg_prob_match maps; no new training",
                "offset_fitting_data": "selected-anchor IMU rows only for C/D and selected-anchor teacher video logits for B; evaluation IMU observations are never used to fit offsets; no labels used",
                "foreground_invariance_checks": "for every B/C/D logits (evaluation participants; C/D also anchor rows) verify class 1..18 logits exact, all foreground pairwise logit differences exact, foreground-only argmax exact, restricted foreground probabilities exact",
                "identity_noop": "zero-offset identities and offset solver self-match/identity tests recorded per rotation; C/D offsets applied by adding scalar to class-0 logit only",
            },
            "step3_foreground_isolation": {
                "instruction": "On true foreground evaluation observations only, exclude background output and renormalize classes 1-18; report restricted macro-F1, balanced accuracy, top-1 accuracy, NLL and per-class recall; compare original vs teacher-corrected students; measure foreground ranking changes and correct-to-incorrect/incorrect-to-correct transitions; separately report continuous 19-class metrics, background precision/recall, foreground-vs-background AUROC/AUPRC and foreground coverage; do not conflate restricted foreground classification with ordinary foreground macro-F1.",
                "restricted_domain": "only evaluation rows with y_true>0; classes 1..18 renormalized by softmax of logits[:,1:]",
                "restricted_metrics": {
                    "restricted_macro_f1": "fixed 18-class macro F1 over classes 1..18 zero_division=0 on true foreground rows with restricted predictions",
                    "restricted_balanced_accuracy": "sklearn balanced_accuracy_score(true foreground y, restricted top-1 predictions)",
                    "restricted_top1_accuracy": "mean restricted argmax class equals true class on true foreground rows",
                    "restricted_nll": "-mean log(max(renormalized foreground probability of true class,1e-12)) on true foreground rows",
                    "restricted_per_class_recall": "per-class recall over classes 1..18 fixed labels zero_division=0 on true foreground rows",
                    "ranking": "rank true foreground class = 1 + count of foreground classes with strictly greater logit; report mean/median rank, top3/top5 rate; transitions compare E vs A/B/C/D ranks and top-1 correctness",
                },
                "continuous_19class_separate": {
                    "ordinary_19class": "macro_f1, balanced_accuracy, foreground_macro_f1, accuracy, nll, brier, entropy, background_mass, predicted_background_fraction, ece_10bin on all eval rows with all 19 classes",
                    "explicit_separation": "ordinary foreground_macro_f1 is 19-class-model macro-F1 over foreground classes; restricted_macro_f1 is only true-foreground renormalized classification; never substituted for each other",
                    "background_precision_recall": "continuous 19-class class-0 precision and recall",
                    "foreground_vs_background_auroc_auprc": "binary foreground (y>0) positive with score 1-Q[:,0]; AUROC and average precision; foreground_prevalence reported",
                    "foreground_coverage": "predicted_foreground_classes_present (0..18) and foreground_coverage_fraction=count/18",
                },
                "transitions": "per rotation/eval participant on true foreground rows for E vs A/B/C/D: rate/count correct-to-incorrect, incorrect-to-correct, both correct/incorrect, rank improved/worsened/unchanged, mean/abs rank change, mean rank control/E/diff, restricted top1 control/E",
            },
            "step4_paired_effects": {
                "instruction": "Compute participant-paired effects with inherited 10,000 bootstrap CIs for E-A/B/C/D at every budget and representation. Primary diagnostic: native teacher, PCA16 student, 10m uniform. Report all-pair separately. Quantify how much observed gain remains after matched post-hoc controls. No outcome selection.",
                "contrasts": "E_minus_<A|B|C|D>_<condition>_T<teacher>_S<student> for all 4 conditions x2 teachers x2 students x4 controls =64 contrasts",
                "contrast_metrics": C.CONTRAST_METRICS,
                "contrast_order": "condition in [3m_uniform,10m_uniform,30m_uniform,all_pair] x teacher in [native,pca16_standardized] x student in [native,pca16] x control in [A,B,C,D]",
                "bootstrap": {"draws": 10000, "paired": True, "rng": "numpy PCG64 SeedSequence([20261229, comparison_index, metric_index])",
                              "contrast_metric_keys": "[20261229, 1..64, metric_index in CONTRAST_METRICS order]",
                              "per_class_recall_contrast_keys": "[20261229, 1000+comparison_index, class 1..18]",
                              "transition_keys": "[20261229, 2000+transition_index, transition_metric_index]; transition order same 64 condition x teacher x student x control",
                              "resample": "17 participant indices with replacement; paired participant-mean difference; linear 2.5/97.5 percentiles descriptive CI"},
                "primary_diagnostic": {"condition": C.PRIMARY_CONDITION, "teacher": C.PRIMARY_TEACHER, "student": C.PRIMARY_STUDENT,
                                       "contrasts": [f"E_minus_{a}_{C.PRIMARY_CONDITION}_T{C.PRIMARY_TEACHER}_S{C.PRIMARY_STUDENT}" for a in ("A", "B", "C", "D")]},
                "all_pair_reported_separately": True, "no_outcome_selection": True,
                "quantify_remaining_gain": "report E-A/B/C/D point effects with 95% CIs and positive/negative/zero participant-difference counts; compare restricted and continuous metrics and matched control offset metadata without selecting outcomes",
            },
            "step5_independent_verification": {
                "instruction": "Independently reconstruct offsets, probabilities, rankings, metrics and contrasts. Include identity/no-op and foreground invariance tests. Preserve historical evidence unchanged.",
                "frozen_verifier": "acmmm/paper_b/pbr1d/pbr1d_verify.py standalone; no production pbr1d/pbr1cr/pbr1c/pbr1a imports",
                "independent_offset_implementation": "direct exp/sum row-softmax + independent bracketed brentq/bisection solver (different formula path from production sigmoid/logsumexp solver), residual<=1e-10, identity/no-op/monotonicity/offset-invariance tests",
                "reconstruction": "recompute original/corrected logits from PB1B-R/PB1C-R maps; teacher deltas from PB1C maps/anchor videos; C/D offsets from selected-anchor IMU only; all probabilities, foreground ranks/restricted metrics/transitions/contrasts/bootstrap from cached models/features; verify all historical public/private hashes unchanged",
                "tolerances": {"discrete_exact": True, "atol": 1e-8, "rtol": 1e-6, "probability_offset_residual_max": 1e-10},
            },
        },
        "scoring_grid_and_counts": {
            "rotations": C.N_ROTATIONS, "conditions": C.CONDITIONS, "teachers": C.TEACHERS,
            "students": C.STUDENTS, "arms": C.ARMS, "no_new_fits": True,
            "per_rotation_cell_arms": 80, "all_rotations_cell_arms": 1360,
            "per_rotation_arm_metric_records": 320, "all_rotations_arm_metric_records": 5440,
            "per_rotation_offset_metadata_entries": 48, "all_rotations_offset_metadata_entries": 816,
            "per_rotation_teacher_delta_checks": 8, "all_rotations_teacher_delta_checks": 136,
            "per_rotation_transition_groups": 64, "all_rotations_transition_groups": 1088,
            "per_rotation_transition_participant_records": 256, "all_rotations_transition_participant_records": 4352,
            "aggregate_cell_keys": 80, "aggregate_contrasts": 64, "aggregate_contrast_metrics": len(C.CONTRAST_METRICS),
            "aggregate_per_class_recall_contrast_keys": 1152, "aggregate_transition_keys": 64,
            "aggregate_transition_metrics": len(C.TRANSITION_METRICS),
            "eval_participants_per_rotation": 4, "participant_mean_units_per_cell": 4,
        },
        "metrics_definitions": {
            "continuous_19class_metrics": C.CONTINUOUS_METRICS,
            "restricted_foreground_metrics": C.RESTRICTED_METRICS,
            "restricted_per_class_recall_classes": 18,
            "transition_metrics": C.TRANSITION_METRICS,
            "cell_scalar_metrics": C.CELL_SCALAR_METRICS,
            "definitions": {
                "nll_19": "-mean log(max(Q[y],1e-12)) over all 19 classes",
                "brier_19": "mean sum_k (Q_k - 1[y=k])^2",
                "entropy": "mean normalized Shannon entropy H(Q_i)/log(19)",
                "background_mass": "mean class-0 softmax probability",
                "foreground_coverage_fraction": "predicted_foreground_classes_present/18",
                "restricted_balanced_accuracy": "sklearn balanced_accuracy_score on true foreground rows with restricted predictions",
                "restricted_macro_f1": "fixed 18-class macro F1 zero_division=0 on true foreground rows",
                "auprc": "average precision foreground-positive using score 1-Q[:,0]",
            },
        },
        "analysis_outputs": {
            "protocol": "acmmm/paper_b/pbr1d/CMJ_PBR1D_PROTOCOL_FROZEN.json",
            "results_json": "acmmm/paper_b/PB_R1D_RESULTS.json",
            "comparison_csv": "acmmm/paper_b/CMJ_PBR1D_COMPARISON_TABLE.csv",
            "report": "acmmm/paper_b/PB_R1D_REPORT.md",
            "task_receipts": "acmmm/paper_b/pbr1d/CMJ_PBR1D_TASK{1,2,3,4}_VERIFICATION_RECEIPT.json",
            "final_receipt": "acmmm/paper_b/CMJ_PBR1D_FINAL_VERIFICATION_RECEIPT.json",
            "resource_accounting": "acmmm/paper_b/CMJ_PBR1D_RESOURCE_ACCOUNTING.json",
            "checklist": "acmmm/paper_b/pbr1d/CMJ_PBR1D_CHECKLIST.json",
            "execution_state": "acmmm/paper_b/pbr1d/CMJ_PBR1D_EXECUTION_STATE.json",
            "job_manifest": "acmmm/paper_b/pbr1d/CMJ_PBR1D_JOB_MANIFEST.json",
            "resource_ledger": "acmmm/paper_b/pbr1d/CMJ_PBR1D_RESOURCE_LEDGER.json",
            "source_matrix": "acmmm/paper_b/pbr1d/CMJ_PBR1D_SOURCE_MATRIX.md",
        },
        "resource_rules": {
            "cpu_core_hours_cap": 10.0, "new_private_bytes_cap": 2147483648,
            "gpu_hours": 0.0, "downloads_datasets_packages_checkpoints": 0,
            "installations": 0, "slurm_required_for_scoring": True,
            "public_bytes_cap": 12000000,
            "accounting": "all attempts including failures counted from Slurm sacct + conservative local accounting; private only under pbr1d root; public additions public-safe",
        },
        "failure_handling": {
            "preserve_failures": True, "no_tolerance_relaxation": True,
            "no_target_label_tuning": True, "no_outcome_selection": True,
            "failed_attempts_logged_in": "public job manifest/accounting, private logs/attempts; no overwrite",
            "historical_outputs_preserved": True,
        },
        "protocol_generation_note": "PB-R1D additive protocol v1 frozen after explicit instruction-to-protocol mathematical mapping and production/aggregate code drafting, before any PB-R1D scoring output; no training or historical modification",
    }
    C.save_json_atomic(C.PROTOCOL_PATH, proto)
    print(json.dumps({
        "protocol_path": C.PROTOCOL_PATH, "protocol_sha256": C.sha256_file(C.PROTOCOL_PATH),
        "base_head": head, "pinned_code": code_hashes,
        "historical_pbr1cr_public_files": len(hist_pub_hashes),
        "historical_pbr1cr_private_files": len(hist_pbr1cr_priv),
        "historical_pbr1c_private_files": len(hist_pbr1c_priv),
        "historical_pbr1br_private_files": len(hist_pbr1br_priv),
        "contrast_metrics_count": len(C.CONTRAST_METRICS),
        "transition_metrics_count": len(C.TRANSITION_METRICS),
    }, indent=2))


if __name__ == "__main__":
    main()
