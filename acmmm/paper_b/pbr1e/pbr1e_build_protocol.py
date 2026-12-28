#!/usr/bin/env python3
"""Generate frozen additive PB-R1E protocol before any PB-R1E execution."""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbr1e_common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=int, default=1)
    args = ap.parse_args()
    version = int(args.version)
    old_proto = None
    if version == 1:
        if os.path.exists(C.PROTOCOL_PATH):
            raise RuntimeError("PB-R1E protocol already exists; version instead of overwrite")
    else:
        if not os.path.exists(C.PROTOCOL_PATH):
            raise RuntimeError("PB-R1E existing protocol missing for versioning")
        old_proto = C.load_json(C.PROTOCOL_PATH)
        v1_preserved = os.path.join(C.PBR1E_STAGE_PUBLIC, "CMJ_PBR1E_PROTOCOL_V1_PRESERVED.json")
        if not os.path.exists(v1_preserved):
            raise RuntimeError("PB-R1E v1 preserved protocol missing")
        prev_preserved = os.path.join(C.PBR1E_STAGE_PUBLIC,
                                      f"CMJ_PBR1E_PROTOCOL_V{version - 1}_PRESERVED.json")
        if not os.path.exists(prev_preserved):
            import shutil
            shutil.copyfile(C.PROTOCOL_PATH, prev_preserved)
    if glob.glob(os.path.join(C.PBR1E_PRIVATE, "rotations", "rot*.json")) and version < 4:
        raise RuntimeError("PB-R1E rotation outputs exist before protocol freeze")
    for rel in ("PB_R1E_RESULTS.json", "CMJ_PBR1E_COMPARISON_TABLE.csv",
                "CMJ_PBR1E_BENCHMARK_QUALIFICATION.json",
                "CMJ_PBR1E_BENCHMARK_QUALIFICATION_MATRIX.csv",
                "PB_R1E_REPORT.md"):
        if version >= 4 and rel.startswith("CMJ_PBR1E_BENCHMARK_QUALIFICATION"):
            continue
        if os.path.exists(os.path.join(C.PUBLIC_ROOT, rel)):
            raise RuntimeError(f"PB-R1E public output exists before freeze: {rel}")
    code_files = [
        "acmmm/paper_b/pbr1e/pbr1e_common.py",
        "acmmm/paper_b/pbr1e/pbr1e_offsets.py",
        "acmmm/paper_b/pbr1e/pbr1e_worker.py",
        "acmmm/paper_b/pbr1e/pbr1e_aggregate.py",
    ]
    reused_code = [
        "acmmm/paper_b/pbr1d/pbr1d_common.py",
        "acmmm/paper_b/pbr1d/pbr1d_offsets.py",
        "acmmm/paper_b/pbr1d/pbr1d_worker.py",
        "acmmm/paper_b/pbr1cr/pbr1cr_common.py",
        "acmmm/paper_b/pbr1cr/pbr1cr_match.py",
        "acmmm/paper_b/pbr1c/pbr1c_common_v2.py",
        "acmmm/paper_b/pbr1a/pbr1a_common.py",
        "acmmm/paper_b/pbr1a/pbr1a_preprocess.py",
        "acmmm/paper_b/pbr1a/pbr1a_core.py",
    ]
    code_hashes = {rel: C.sha256_file(os.path.join(C.REPO_ROOT, rel)) for rel in code_files + reused_code}

    # Historical public PB-R1D outputs preserved byte-identical.
    hist_pbr1d_pub = set()
    for pth in glob.glob(os.path.join(C.PBR1D_STAGE_PUBLIC, "*")):
        if os.path.isfile(pth) and "__pycache__" not in pth:
            hist_pbr1d_pub.add(os.path.relpath(pth, C.REPO_ROOT))
    for name in ("PB_R1D_RESULTS.json", "CMJ_PBR1D_COMPARISON_TABLE.csv", "PB_R1D_REPORT.md",
                 "CMJ_PBR1D_RESOURCE_ACCOUNTING.json", "CMJ_PBR1D_FINAL_VERIFICATION_RECEIPT.json"):
        pth = os.path.join(C.PUBLIC_ROOT, name)
        if os.path.isfile(pth):
            hist_pbr1d_pub.add(os.path.relpath(pth, C.REPO_ROOT))
    hist_pbr1d_pub_hashes = {rel: C.sha256_file(os.path.join(C.REPO_ROOT, rel))
                             for rel in sorted(hist_pbr1d_pub)}
    hist_pbr1d_priv = {}
    for r in range(C.N_ROTATIONS):
        rel = f"rotations/rot{r}.json"
        hist_pbr1d_priv[rel] = C.sha256_file(os.path.join(C.PBR1D_PRIVATE, rel))
    pm_path = os.path.join(C.PBR1D_PRIVATE, "aggregated", "participant_means_private.json")
    hist_pbr1d_priv["aggregated/participant_means_private.json"] = C.sha256_file(pm_path)

    # Inherited PB-R1C-R/PB1C/PB1BR preservation hashes (same objects as PB-R1D).
    hist_pbr1cr_pub = set()
    for pth in glob.glob(os.path.join(C.D.PBR1CR_STAGE_PUBLIC, "*")):
        if os.path.isfile(pth) and "__pycache__" not in pth:
            hist_pbr1cr_pub.add(os.path.relpath(pth, C.REPO_ROOT))
    for name in ("PB_R1C_R_RESULTS.json", "CMJ_PBR1CR_COMPARISON_TABLE.csv", "PB_R1C_R_REPORT.md",
                 "CMJ_PBR1CR_RESOURCE_ACCOUNTING.json", "CMJ_PBR1CR_FINAL_VERIFICATION_RECEIPT.json",
                 "CMJ_PBR1CR_BACKGROUND_MATCH_ERRATUM.json"):
        pth = os.path.join(C.PUBLIC_ROOT, name)
        if os.path.isfile(pth):
            hist_pbr1cr_pub.add(os.path.relpath(pth, C.REPO_ROOT))
    hist_pbr1cr_pub_hashes = {rel: C.sha256_file(os.path.join(C.REPO_ROOT, rel))
                              for rel in sorted(hist_pbr1cr_pub)}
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
    pbr1d_proto = C.load_json(C.PBR1D_PROTOCOL_PATH)
    pb1br_public = pbr1cr_proto["prerequisites"]["historical_pbr1br_public_outputs_sha256_preserved"]
    pbr1c_proto = C.load_json(C.PBR1C_PROTOCOL_PATH)
    head = old_proto["base_head"] if old_proto is not None else os.popen(f"git -C {C.REPO_ROOT} rev-parse HEAD").read().strip()
    v1_preserved_path = os.path.join(C.PBR1E_STAGE_PUBLIC, "CMJ_PBR1E_PROTOCOL_V1_PRESERVED.json")
    v1_preserved_sha = C.sha256_file(v1_preserved_path) if os.path.isfile(v1_preserved_path) else None

    proto = {
        "schema": f"cmj-pbr1e-protocol-v{version}",
        "protocol_version": version,
        "supersedes_protocol_sha256": (C.sha256_file(C.PBR1E_STAGE_PUBLIC +
            f"/CMJ_PBR1E_PROTOCOL_V{version - 1}_PRESERVED.json") if version > 1 else None),
        "worker_protocol_sha256": (C.sha256_file(C.PBR1E_STAGE_PUBLIC + "/CMJ_PBR1E_PROTOCOL_V3_PRESERVED.json")
                                    if version >= 4 else None),
        "pb_r1e_protocol_v1_preserved_sha256": v1_preserved_sha,
        "campaign": "ACM MM 2027 Paper B PB-R1E full-class intercept control and external benchmark qualification",
        "status": "FROZEN_BEFORE_SCORING",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_head": head,
        "branch": "codex/acmmm-robust-fusion",
        "repository": "https://github.com/0oJimmyo0/EEG_FMRI",
        "authorized_worktree": C.REPO_ROOT,
        "public_output": "acmmm/paper_b/pbr1e/",
        "public_deliverables_root": "acmmm/paper_b/",
        "private_root": C.PBR1E_PRIVATE,
        "scope_and_prohibitions": {
            "pb_r1e_only": True, "stop_after": "verified PB-R1E closeout",
            "no_pb_r2_or_followon": True, "no_sealed_sbj0_data": True,
            "no_downloads_datasets_packages_checkpoints": True, "no_installations": True,
            "no_gpu": True, "no_new_datasets": True, "no_new_model_training": True,
            "no_architecture_changes": True, "no_target_label_tuning": True,
            "no_outcome_selection": True, "public_source_documentation_inspection_allowed": True,
            "no_dataset_acquisition_or_execution": True,
            "preserve_historical_pbr1d_pbr1cr_pbr1c_pbr1br_pbr1a_outputs_unchanged": True,
            "inherit_verified_rotations_manifests_deterministic_env_maps_metrics_bootstrap_information_restrictions": True,
            "cpu_only_slurm": True, "float64": True, "no_private_payloads_public": True,
        },
        "prerequisites": {
            "pbr1d_protocol_sha256": C.PBR1D_PROTOCOL_SHA,
            "pbr1d_results_sha256": C.sha256_file(os.path.join(C.PUBLIC_ROOT, "PB_R1D_RESULTS.json")),
            "pbr1cr_protocol_sha256": C.PBR1CR_PROTOCOL_SHA,
            "pbr1cr_results_sha256": C.sha256_file(os.path.join(C.PUBLIC_ROOT, "PB_R1C_R_RESULTS.json")),
            "pbr1c_protocol_sha256": C.PBR1C_PROTOCOL_SHA,
            "pbr1a_protocol_sha256": pbr1d_proto["prerequisites"].get("pbr1a_protocol_sha256"),
            "pbr1b_protocol_sha256": pbr1d_proto["prerequisites"].get("pbr1b_protocol_sha256"),
            "pbr1br_protocol_sha256": pbr1d_proto["prerequisites"].get("pbr1br_protocol_sha256"),
            "pbr1a_manifest_master_sha256": pbr1c_proto["prerequisites"]["pbr1a_manifest_master_sha256"],
            "historical_pbr1d_public_outputs_sha256_preserved": hist_pbr1d_pub_hashes,
            "historical_pbr1d_private_outputs_sha256_preserved": hist_pbr1d_priv,
            "historical_pbr1cr_public_outputs_sha256_preserved": hist_pbr1cr_pub_hashes,
            "historical_pbr1cr_private_dependencies_sha256_preserved": hist_pbr1cr_priv,
            "historical_pbr1c_private_dependencies_sha256_preserved": hist_pbr1c_priv,
            "historical_pbr1br_private_dependencies_sha256_preserved": hist_pbr1br_priv,
            "historical_pbr1br_public_outputs_sha256_preserved": pb1br_public,
            "reused_code_sha256": {rel: code_hashes[rel] for rel in reused_code},
        },
        "pinned_code_sha256": code_hashes,
        "numerical_environment": {
            "required_before_numpy_import": C.DETERMINISTIC_ENV,
            "inherited_from_pb_r1c_v6_and_pb_r1cr_pb_r1d": True,
            "library_versions": {"numpy": "2.4.2", "scipy": "1.17.0", "scikit-learn": "1.8.0",
                                 "flexiblas": "3.3.1", "openblas": "0.3.24"},
        },
        "instruction_to_protocol_map": {
            "task1_intercept_moment_identity": {
                "instruction": "Verify analytically and empirically that unregularized student intercepts imply mean training probabilities equal mean teacher targets for every class at convergence. Reconcile R1D controls C/D and report maximum residuals across all relevant fits. Preserve historical outputs.",
                "analytic_statement": "In the inherited PB-R1A/R1B-R soft-distillation objective L(W,b)=0.5||W||_F^2 + C*sum_i CE(q_i,softmax(X_iW+b)), C=1, the student intercept/bias b is unregularized and the exact softmax shift gauge fixes b[18]=0 while reconstructing full gradients for all 19 classes. At convergence grad_b L=0 gives C*sum_i(p_ik-q_ik)=0 for every class k; summing and the probability simplex imply mean_i p_ik = mean_i q_ik for all 19 classes, with b[18] implied by the simplex gauge.",
                "empirical_scope": "All 17 rotations x 4 conditions x 2 teacher directions x 2 student representations x 2 variants (original PB-R1B-R fits and corrected PB-R1C-R fits) = 544 fit instances, 19 class residuals each; student probabilities recomputed on selected-anchor IMU rows, teacher targets on identical selected-anchor video rows (original teacher or PB-R1C-R corrected teacher with stored verified delta).",
                "c_d_reconciliation": "PB-R1D C target = corrected teacher selected-anchor mean BG probability; D target = corrected student E selected-anchor IMU mean BG probability. By the corrected-fit class-0 moment identity, D target equals corrected teacher mean BG probability up to empirical moment residual; C and D target/delta differences and corrected moment BG residual are recorded for every rotation/cell and checked against stored PB-R1D metadata and recomputed scalar roots.",
                "outputs": "per-rotation moment_identity_records (32/rotation), cd_reconciliation (16/rotation), aggregated moment_identity_aggregate/cd_reconciliation_aggregate and summaries.",
            },
            "task2_full_class_control_F": {
                "instruction": "Reuse original student weights/intercepts and corrected teacher targets on identical selected anchor observations. For each rotation, representation and budget, freeze W and solve only additive class offsets d minimizing sum_i CE(q_corrected_i, softmax(z_original_i+d)); fix d[18]=0; no regularization or label access; verify all 19 mean probability residuals <=1e-10 where numerically feasible; predeclare finite-solution and failure handling; no evaluation observations in fitting; apply frozen offsets to evaluation logits; compare R1D A/C/E against F; verify W unchanged; do not assume foreground ordering preserved.",
                "target_data": "Corrected teacher probabilities q_corrected_i = softmax(z_teacher_anchor_i + delta_teacher*e0) on the identical selected-anchor video rows, where delta_teacher is the verified PB-R1C-R bidirectional_bg_prob_match scalar for the same rotation/condition/teacher direction.",
                "fit_data": "Original student logits z_original_anchor_i = X_anchor_IMU @ W_original.T + b_original on selected-anchor IMU rows only (paired-anchor participants, manifest rows for condition); evaluation IMU rows and labels never enter fitting.",
                "solver": {
                    "objective": "mean_i CE(q_corrected_i, softmax(z_original_i + d)) over all 19 classes with additive offsets d and d[18]=0 gauge",
                    "algorithm": "damped Newton on 18 free offsets with exact gradient/Hessian of the convex objective, line search, deterministic initial d=0; no objective regularization",
                    "target_residual_max": C.F_SOLVER_TARGET, "accept_residual_max": C.PROB_RESIDUAL_MAX,
                    "max_iter": C.F_MAX_ITER, "gauge_class": 18,
                },
                "feasibility_precheck_and_failure_handling": {
                    "finite_solution_precheck": "Target probability rows must be finite nonnegative and sum to 1 within 1e-8; if any target mean class probability <=1e-15 the cell is declared numerically infeasible at the simplex boundary and no unbounded offset is attempted.",
                    "failure_acceptance": "A cell is accepted only if solver is finite and all 19 mean probability residuals <=1e-10; solver target 1e-12 is used where reachable. If any of 272 F instantiations fails or is infeasible, its failure diagnostic is preserved in the private rotation JSON, no substitute is made, no tolerance is relaxed, and PB-R1E aggregation/scoring halts with explicit failure rather than reporting a verified result.",
                    "no_evaluation_leakage": "F logits on evaluation participants are exactly A_original_eval_logits + frozen d broadcast; W_original/b_original hashes and exact equality are recorded; foreground ordering changes are allowed and never assumed absent.",
                },
                "outputs": "F offset metadata 16/rotation (272 total), F metrics for arms A/C/E/F, F residual/acceptance checks, feature-weight invariance checks; PB-R1D A/C/E parity checks.",
            },
            "task3_feature_dependent_transfer": {
                "instruction": "Report participant-paired E-F, F-C and F-A with inherited 10,000 bootstrap CIs across all budgets and representations. Primary: native teacher/PCA16 student, 10m uniform. Include restricted foreground macro-F1, balanced accuracy, top-1, NLL, 19-class macro-F1, ranking transitions and per-class results. Compare against original PCA16 teacher directly. Distinguish intercept-only from feature-weight effects. No outcome-driven tuning or new training.",
                "contrast_grid": {
                    "pairwise_contrasts": "E_minus_F, F_minus_C, F_minus_A for all 4 conditions x 2 teacher representations x 2 student representations = 48 contrasts",
                    "direct_original_pca16_comparator": "E_native_minus_A_pca16_original and F_native_minus_A_pca16_original for all 4 conditions x 2 student representations = 16 contrasts (native teacher arm minus original PCA16 teacher A at same condition/student)",
                    "total_contrasts": 64,
                    "contrast_order": "first conditions in [3m_uniform,10m_uniform,30m_uniform,all_pair] x teachers [native,pca16_standardized] x students [native,pca16] x pairs [(E,F),(F,C),(F,A)]; then conditions x students [native,pca16] x comparators [E_native_minus_A_pca16_original,F_native_minus_A_pca16_original]",
                    "interpretation": {
                        "F_minus_A": "intercept-only full-class post-hoc effect (original W frozen)",
                        "F_minus_C": "intercept-only full-class adjustment beyond R1D background-only scalar offset C (original W frozen)",
                        "E_minus_F": "feature-weight dependent effect beyond full-class intercept-only F (both fit same corrected targets)",
                        "direct_original_pca16": "native teacher E/F versus original PCA16 teacher student A directly",
                    },
                },
                "metrics": {
                    "continuous_19class_metrics": C.CONTINUOUS_METRICS,
                    "restricted_foreground_metrics": C.RESTRICTED_METRICS,
                    "all_cell_scalar_metrics": C.CELL_SCALAR_METRICS,
                    "restricted_per_class_recall_classes": 18,
                    "transition_metrics": C.TRANSITION_METRICS,
                    "restricted_domain": "only evaluation rows with y_true>0; classes 1..18 renormalized by softmax(logits[:,1:])",
                    "separation": "restricted foreground renormalized classification is never conflated with ordinary 19-class foreground_macro_f1; continuous/background/AUROC/AUPRC/coverage metrics reported separately",
                },
                "bootstrap": {
                    "draws": C.BOOTSTRAP_DRAWS, "paired": True,
                    "rng_base": C.BOOTSTRAP_RNG_BASE,
                    "contrast_metric_keys": "[20261231, 1..64, metric_index in CONTRAST_METRICS order]",
                    "per_class_recall_keys": "[20261231, 1000+comparison_index, class 1..18]",
                    "transition_keys": "[20261231, 2000+transition_index 1..64, transition_metric_index 1..16]",
                    "resample": "17 participant indices with replacement; participant-mean paired difference; linear 2.5/97.5 percentiles descriptive CI",
                },
                "primary_diagnostic": {
                    "condition": C.PRIMARY_CONDITION, "teacher": C.PRIMARY_TEACHER,
                    "student": C.PRIMARY_STUDENT,
                    "contrasts": [
                        f"E_minus_F_{C.PRIMARY_CONDITION}_T{C.PRIMARY_TEACHER}_S{C.PRIMARY_STUDENT}",
                        f"F_minus_C_{C.PRIMARY_CONDITION}_T{C.PRIMARY_TEACHER}_S{C.PRIMARY_STUDENT}",
                        f"F_minus_A_{C.PRIMARY_CONDITION}_T{C.PRIMARY_TEACHER}_S{C.PRIMARY_STUDENT}",
                        f"E_native_minus_A_pca16_original_{C.PRIMARY_CONDITION}_S{C.PRIMARY_STUDENT}",
                        f"F_native_minus_A_pca16_original_{C.PRIMARY_CONDITION}_S{C.PRIMARY_STUDENT}",
                    ],
                },
                "all_pair_reported_separately": True, "no_outcome_selection": True,
            },
            "task4_external_benchmark_qualification": {
                "instruction": "Inspect official OpenPack and MM-Fit documentation, repositories and available local caches. Pin source commits. Report modalities, synchronization, annotation granularity, background definition, participant-disjoint feasibility, official metrics/splits, available visual features, licenses/access, expected storage, preprocessing and minimum compute requirements. Prioritize OpenPack. No dataset acquisition or execution.",
                "inspection_policy": "Only public official documentation, GitHub repositories/API/raw files, Zenodo metadata and HTTP HEAD archive metadata may be inspected; no dataset/checkpoint/package downloads, no installation, no training or execution on external data.",
                "sources_to_inspect": [
                    "OpenPack official dataset repo https://github.com/open-pack/openpack-dataset and official website https://open-pack.github.io/",
                    "OpenPack official toolkit https://github.com/open-pack/openpack-toolkit and PyTorch utilities https://github.com/open-pack/openpack-torch",
                    "MM-Fit official starter repo https://github.com/KDMStromback/mm-fit and website https://mmfit.github.io/",
                    "MM-Fit public archive/video metadata (official website links, Zenodo API, HTTP HEAD size metadata)",
                ],
                "local_cache_search": "Search user/project/data roots for OpenPack/MM-Fit directory/file names and Python import availability only; no sealed-data access.",
                "qualification_matrix_fields": [
                    "benchmark", "priority", "official_sources", "pinned_source_commits", "modalities_and_sensor_rates",
                    "synchronization", "annotation_granularity", "background_definition", "participant_disjoint_feasibility",
                    "official_metrics_and_splits", "available_visual_features", "licenses_and_access", "expected_storage",
                    "preprocessing", "minimum_compute_requirements", "local_cache_status", "restrictions_and_risks",
                    "verification_notes",
                ],
                "outputs": "public qualification JSON and CSV matrix, report section, independent source-claim verification record; no dataset acquisition.",
            },
            "task5_independent_verification": {
                "instruction": "Independently verify numerical controls, offsets, predictions, metrics, source claims and historical preservation. CPU <=10 core-hours, <=2 GiB new private storage. No sealed access, GPU, dataset/checkpoint/package downloads or installations. Maintain state/resources and preserve failures. Deliver report, qualification matrix, CSV/JSON and receipts. Commit/push public-safe artifacts and verify remote HEAD. STOP after PB-R1E.",
                "verifier": "acmmm/paper_b/pbr1e/pbr1e_verify.py standalone, no production pbr1e/pbr1d/pbr1cr/pbr1c/pbr1a imports; stages 1-4 independently reconstruct task1 moments/Task2 F offsets and metrics/transitions, Task3 aggregates/contrasts/bootstrap/CSV, Task4 source-claim artifacts and historical/resource checks.",
                "independent_solver": "direct exp/sum softmax + independent Newton/BFGS or independent direct-gradient solver on the 18 free offsets; reconstructs F from anchor IMU/video maps and corrected teacher delta",
                "tolerances": {"discrete_exact": True, "atol": 1e-8, "rtol": 1e-6,
                               "probability_offset_residual_max": 1e-10},
            },
        },
        "scoring_grid_and_counts": {
            "rotations": C.N_ROTATIONS, "conditions": C.CONDITIONS, "teachers": C.TEACHERS,
            "students": C.STUDENTS, "arms": C.ARMS, "variants": ["original", "corrected"],
            "no_new_model_training": True,
            "moment_identity_fits_per_rotation": 32, "moment_identity_fits_all_rotations": 544,
            "f_offset_fits_per_rotation": 16, "f_offset_fits_all_rotations": 272,
            "cell_arms_per_rotation": 64, "cell_arms_all_rotations": 1088,
            "arm_metric_records_per_rotation": 256, "arm_metric_records_all_rotations": 4352,
            "foreground_transition_groups_per_rotation": 64, "foreground_transition_groups_all_rotations": 1088,
            "foreground_transition_participant_records_per_rotation": 256,
            "foreground_transition_participant_records_all_rotations": 4352,
            "aggregate_cell_keys": 64, "aggregate_contrasts": 64,
            "aggregate_contrast_metrics": len(C.CONTRAST_METRICS),
            "aggregate_per_class_recall_contrast_keys": 1152,
            "aggregate_transition_keys": 64, "aggregate_transition_metrics": len(C.TRANSITION_METRICS),
            "eval_participants_per_rotation": 4, "participant_mean_units_per_cell": 4,
        },
        "metrics_definitions": {
            "continuous_19class_metrics": C.CONTINUOUS_METRICS,
            "restricted_foreground_metrics": C.RESTRICTED_METRICS,
            "transition_metrics": C.TRANSITION_METRICS,
            "cell_scalar_metrics": C.CELL_SCALAR_METRICS,
            "definitions": {
                "restricted_macro_f1": "fixed 18-class macro F1 zero_division=0 on true foreground rows with renormalized classes 1..18",
                "restricted_balanced_accuracy": "sklearn balanced_accuracy_score on true foreground rows with restricted predictions",
                "restricted_top1_accuracy": "argmax renormalized foreground class equals true foreground class",
                "restricted_nll": "-mean log(max(renormalized probability of true class,1e-12)) on true foreground rows",
                "ordinary_19class_macro_f1": "macro F1 over all 19 classes on all evaluation rows",
                "foreground_macro_f1": "19-class model macro F1 over foreground classes only (not restricted renormalized classification)",
                "foreground_vs_background_auroc_auprc": "binary y>0 using score 1-Q[:,0]",
                "foreground_coverage_fraction": "predicted foreground classes present / 18",
                "transitions": "target minus baseline over true foreground rows: correct-to-incorrect/incorrect-to-correct, rank changes, top1 control/E metrics",
            },
        },
        "analysis_outputs": {
            "protocol": "acmmm/paper_b/pbr1e/CMJ_PBR1E_PROTOCOL_FROZEN.json",
            "results_json": "acmmm/paper_b/PB_R1E_RESULTS.json",
            "comparison_csv": "acmmm/paper_b/CMJ_PBR1E_COMPARISON_TABLE.csv",
            "benchmark_qualification_json": "acmmm/paper_b/CMJ_PBR1E_BENCHMARK_QUALIFICATION.json",
            "benchmark_qualification_csv": "acmmm/paper_b/CMJ_PBR1E_BENCHMARK_QUALIFICATION_MATRIX.csv",
            "report": "acmmm/paper_b/PB_R1E_REPORT.md",
            "task_receipts": "acmmm/paper_b/pbr1e/CMJ_PBR1E_TASK{1,2,3,4}_VERIFICATION_RECEIPT.json",
            "final_receipt": "acmmm/paper_b/CMJ_PBR1E_FINAL_VERIFICATION_RECEIPT.json",
            "resource_accounting": "acmmm/paper_b/CMJ_PBR1E_RESOURCE_ACCOUNTING.json",
            "checklist": "acmmm/paper_b/pbr1e/CMJ_PBR1E_CHECKLIST.json",
            "execution_state": "acmmm/paper_b/pbr1e/CMJ_PBR1E_EXECUTION_STATE.json",
            "job_manifest": "acmmm/paper_b/pbr1e/CMJ_PBR1E_JOB_MANIFEST.json",
            "resource_ledger": "acmmm/paper_b/pbr1e/CMJ_PBR1E_RESOURCE_LEDGER.json",
            "source_matrix": "acmmm/paper_b/pbr1e/CMJ_PBR1E_SOURCE_MATRIX.md",
        },
        "resource_rules": {
            "cpu_core_hours_cap": 10.0, "new_private_bytes_cap": 2147483648,
            "gpu_hours": 0.0, "downloads_datasets_packages_checkpoints": 0,
            "installations": 0, "slurm_required_for_scoring": True,
            "public_bytes_cap": 12000000,
            "accounting": "all attempts including failures counted from Slurm sacct + conservative local accounting; private only under pbr1e root; public additions public-safe",
        },
        "failure_handling": {
            "preserve_failures": True, "no_tolerance_relaxation": True,
            "no_target_label_tuning": True, "no_outcome_selection": True,
            "F_failure_policy": "preserve diagnostic and halt aggregation with explicit failure; no substitution/relaxation",
            "failed_attempts_logged_in": "public job manifest/accounting, private logs/attempts; no overwrite",
            "historical_outputs_preserved": True,
        },
        "protocol_generation_note": (
            "PB-R1E additive protocol v1 frozen after explicit instruction-to-protocol mathematical mapping and production/aggregate code drafting, before any PB-R1E scoring output; no training or historical modification"
            if version == 1 else
            "PB-R1E additive protocol v2 frozen after v1 scoring attempt job 15561797 failed before any rotation output with AttributeError missing inherited module alias; only the common-module alias export was fixed; scientific settings, maps, targets, tolerances, metrics, bootstrap and restrictions unchanged; failure log preserved privately"
            if version == 2 else
            "PB-R1E additive protocol v3 frozen after v2 scoring attempt job 15561804 failed before any rotation output during R1D parity metric comparison because the inherited recursive comparator did not handle the restricted per-class recall list; only the PB-R1E local recursive comparator was fixed to handle list/array entries; scientific settings, maps, targets, offsets, tolerances, metrics, bootstrap and restrictions unchanged; failure logs preserved privately"
            if version == 3 else
            "PB-R1E additive protocol v4 frozen after v3 scoring workers succeeded (17 rotations, 64 cells each, 0 F failures) and aggregate attempt job 15561844 failed in transition-key sorting before writing any public aggregate output because direct-comparator keys used None instead of an empty teacher string; only PB-R1E aggregate sorting key normalization was fixed; worker code and 17 rotation artifacts remain v3 protocol scoring artifacts and are accepted as worker_protocol_sha256=V3; no scientific settings, maps, targets, offsets, metrics, tolerances, bootstrap or restrictions changed"
        ),
        "preserved_failure_attempts": ([
            {
                "job_id": "15561797", "stage": "worker_rot0_attempt1",
                "failure": "AttributeError: module pbr1e_common has no attribute B before any rotation output",
                "preserved_private": "acmmm-data/paper-b/pbr1e/attempts/worker_attempt1_failed/",
                "scientific_change": "none; common-module alias export only",
            },
        ] if version >= 2 else []) + ([
            {
                "job_id": "15561804", "stage": "worker_rot0_attempt2",
                "failure": "TypeError inherited metrics comparator expected scalar for restricted_per_class_recall list before any rotation output",
                "preserved_private": "acmmm-data/paper-b/pbr1e/attempts/worker_attempt2_failed/",
                "scientific_change": "none; local PB-R1E recursive list/array metric comparator only",
            },
        ] if version >= 3 else []) + ([
            {
                "job_id": "15561844", "stage": "aggregate_attempt1",
                "failure": "TypeError transition key tuple sorting compared None and str before any public aggregate output",
                "preserved_private": "acmmm-data/paper-b/pbr1e/attempts/aggregate_attempt1_failed/",
                "scientific_change": "none; direct transition key teacher field changed from None to empty string; worker outputs v3 retained",
            },
        ] if version >= 4 else []),
    }
    C.save_json_atomic(C.PROTOCOL_PATH, proto)
    print(json.dumps({
        "protocol_path": C.PROTOCOL_PATH, "protocol_sha256": C.sha256_file(C.PROTOCOL_PATH),
        "base_head": head, "pinned_code": code_hashes,
        "historical_pbr1d_public_files": len(hist_pbr1d_pub_hashes),
        "historical_pbr1d_private_files": len(hist_pbr1d_priv),
        "historical_pbr1cr_public_files": len(hist_pbr1cr_pub_hashes),
        "historical_pbr1cr_private_files": len(hist_pbr1cr_priv),
        "historical_pbr1c_private_files": len(hist_pbr1c_priv),
        "historical_pbr1br_private_files": len(hist_pbr1br_priv),
        "contrast_metrics_count": len(C.CONTRAST_METRICS),
        "transition_metrics_count": len(C.TRANSITION_METRICS),
    }, indent=2))


if __name__ == "__main__":
    main()
