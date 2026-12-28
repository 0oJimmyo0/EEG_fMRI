#!/usr/bin/env python3
"""Generate frozen additive PB-R2A protocol before any PB-R2A scoring/refitting."""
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
import pbr2a_common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=int, default=1)
    args = ap.parse_args()
    version = int(args.version)
    old_proto = None
    if version == 1 and os.path.exists(C.PROTOCOL_PATH):
        raise RuntimeError("PB-R2A protocol already exists; version instead of overwrite")
    if version > 1:
        if not os.path.exists(C.PROTOCOL_PATH):
            raise RuntimeError("PB-R2A existing protocol missing for versioning")
        old_proto = C.load_json(C.PROTOCOL_PATH)
        prev = os.path.join(C.PBR2A_STAGE_PUBLIC, f"CMJ_PBR2A_PROTOCOL_V{version - 1}_PRESERVED.json")
        if not os.path.exists(prev):
            import shutil
            shutil.copyfile(C.PROTOCOL_PATH, prev)
    if version == 1 and (glob.glob(os.path.join(C.PBR2A_PRIVATE, "pairwise", "rot*.json")) or \
       glob.glob(os.path.join(C.PBR2A_PRIVATE, "reg", "rot*.json")) or \
       glob.glob(os.path.join(C.PBR2A_PRIVATE, "sufficient", "rot*.json"))):
        raise RuntimeError("PB-R2A scoring outputs exist before protocol freeze")
    code_files = [
        "acmmm/paper_b/pbr2a/pbr2a_common.py",
        "acmmm/paper_b/pbr2a/pbr2a_audit.py",
        "acmmm/paper_b/pbr2a/pbr2a_pairwise_worker.py",
        "acmmm/paper_b/pbr2a/pbr2a_pairwise_aggregate.py",
        "acmmm/paper_b/pbr2a/pbr2a_reg_worker.py",
        "acmmm/paper_b/pbr2a/pbr2a_reg_aggregate.py",
        "acmmm/paper_b/pbr2a/pbr2a_sufficient_worker.py",
        "acmmm/paper_b/pbr2a/pbr2a_sufficient_aggregate.py",
    ]
    reused_code = [
        "acmmm/paper_b/pbr1a/pbr1a_common.py",
        "acmmm/paper_b/pbr1a/pbr1a_preprocess.py",
        "acmmm/paper_b/pbr1a/pbr1a_core.py",
        "acmmm/paper_b/pbr1b/pbr1b_common.py",
        "acmmm/paper_b/pbr1b/pbr1b_worker.py",
        "acmmm/paper_b/pbr1br/pbr1br_common_v2.py",
        "acmmm/paper_b/pbr1br/pbr1br_solver_v2.py",
        "acmmm/paper_b/pbr1c/pbr1c_common_v2.py",
        "acmmm/paper_b/pbr1cr/pbr1cr_common.py",
        "acmmm/paper_b/pbr1cr/pbr1cr_match.py",
        "acmmm/paper_b/pbr1d/pbr1d_common.py",
        "acmmm/paper_b/pbr1d/pbr1d_offsets.py",
        "acmmm/paper_b/pbr1d/pbr1d_worker.py",
        "acmmm/paper_b/pbr1e/pbr1e_common.py",
        "acmmm/paper_b/pbr1e/pbr1e_offsets.py",
    ]
    code_hashes = {rel: C.sha256_file(os.path.join(C.REPO_ROOT, rel))
                   for rel in code_files + reused_code}

    # Historical public/private preservation hashes
    hist_pbr1e_pub = set()
    for pth in glob.glob(os.path.join(C.PUBLIC_ROOT, "pbr1e", "*")):
        if os.path.isfile(pth) and "__pycache__" not in pth:
            hist_pbr1e_pub.add(os.path.relpath(pth, C.REPO_ROOT))
    for name in ("PB_R1E_RESULTS.json", "CMJ_PBR1E_COMPARISON_TABLE.csv",
                 "CMJ_PBR1E_BENCHMARK_QUALIFICATION.json",
                 "CMJ_PBR1E_BENCHMARK_QUALIFICATION_MATRIX.csv",
                 "CMJ_PBR1E_RESOURCE_ACCOUNTING.json",
                 "CMJ_PBR1E_FINAL_VERIFICATION_RECEIPT.json", "PB_R1E_REPORT.md"):
        p = os.path.join(C.PUBLIC_ROOT, name)
        if os.path.isfile(p):
            hist_pbr1e_pub.add(os.path.relpath(p, C.REPO_ROOT))
    hist_pbr1e_pub_hashes = {rel: C.sha256_file(os.path.join(C.REPO_ROOT, rel))
                             for rel in sorted(hist_pbr1e_pub)}
    hist_pbr1e_priv = {}
    for r in range(C.N_ROTATIONS):
        rel = f"rotations/rot{r}.json"
        hist_pbr1e_priv[rel] = C.sha256_file(os.path.join(C.PBR1E_PRIVATE, rel))
    pm_e = os.path.join(C.PBR1E_PRIVATE, "aggregated", "participant_means_private.json")
    if os.path.isfile(pm_e):
        hist_pbr1e_priv["aggregated/participant_means_private.json"] = C.sha256_file(pm_e)

    hist_pbr1d_pub = set()
    for pth in glob.glob(os.path.join(C.PUBLIC_ROOT, "pbr1d", "*")):
        if os.path.isfile(pth) and "__pycache__" not in pth:
            hist_pbr1d_pub.add(os.path.relpath(pth, C.REPO_ROOT))
    for name in ("PB_R1D_RESULTS.json", "CMJ_PBR1D_COMPARISON_TABLE.csv",
                 "CMJ_PBR1D_RESOURCE_ACCOUNTING.json",
                 "CMJ_PBR1D_FINAL_VERIFICATION_RECEIPT.json", "PB_R1D_REPORT.md"):
        p = os.path.join(C.PUBLIC_ROOT, name)
        if os.path.isfile(p):
            hist_pbr1d_pub.add(os.path.relpath(p, C.REPO_ROOT))
    hist_pbr1d_pub_hashes = {rel: C.sha256_file(os.path.join(C.REPO_ROOT, rel))
                             for rel in sorted(hist_pbr1d_pub)}
    hist_pbr1d_priv = {}
    for r in range(C.N_ROTATIONS):
        rel = f"rotations/rot{r}.json"
        hist_pbr1d_priv[rel] = C.sha256_file(os.path.join(C.PBR1D_PRIVATE, rel))
    pm_d = os.path.join(C.PBR1D_PRIVATE, "aggregated", "participant_means_private.json")
    if os.path.isfile(pm_d):
        hist_pbr1d_priv["aggregated/participant_means_private.json"] = C.sha256_file(pm_d)

    hist_pbr1cr_pub = set()
    for pth in glob.glob(os.path.join(C.PUBLIC_ROOT, "pbr1cr", "*")):
        if os.path.isfile(pth) and "__pycache__" not in pth:
            hist_pbr1cr_pub.add(os.path.relpath(pth, C.REPO_ROOT))
    for name in ("PB_R1C_R_RESULTS.json", "CMJ_PBR1CR_COMPARISON_TABLE.csv",
                 "PB_R1C_R_REPORT.md", "CMJ_PBR1CR_RESOURCE_ACCOUNTING.json",
                 "CMJ_PBR1CR_FINAL_VERIFICATION_RECEIPT.json",
                 "CMJ_PBR1CR_BACKGROUND_MATCH_ERRATUM.json"):
        p = os.path.join(C.PUBLIC_ROOT, name)
        if os.path.isfile(p):
            hist_pbr1cr_pub.add(os.path.relpath(p, C.REPO_ROOT))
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
    hist_pbr1a_priv = {}
    for rot in range(C.N_ROTATIONS):
        rel = f"rotations/rot{rot}.json"
        hist_pbr1a_priv[rel] = C.sha256_file(os.path.join(C.PBR1A_PRIVATE, rel))
        for seed in C.SEEDS:
            relm = f"manifests/rot{rot}_seed{seed}.json"
            hist_pbr1a_priv[relm] = C.sha256_file(os.path.join(C.PBR1A_PRIVATE, relm))
    pbr1cr_proto = C.load_json(C.PBR1CR_PROTOCOL_PATH)
    pbr1e_proto = C.load_json(C.PBR1E_PROTOCOL_PATH)
    pbr1d_proto = C.load_json(C.PBR1D_PROTOCOL_PATH)
    pb1br_public = pbr1cr_proto["prerequisites"]["historical_pbr1br_public_outputs_sha256_preserved"]
    head = old_proto["base_head"] if old_proto is not None else os.popen(f"git -C {C.REPO_ROOT} rev-parse HEAD").read().strip()
    preserved_paths = {i: os.path.join(C.PBR2A_STAGE_PUBLIC, f"CMJ_PBR2A_PROTOCOL_V{i}_PRESERVED.json") for i in range(1, 6)}
    prev_path = preserved_paths.get(version - 1)

    proto = {
        "schema": f"cmj-pbr2a-protocol-v{version}",
        "protocol_version": version,
        "supersedes_protocol_sha256": (C.sha256_file(prev_path) if prev_path and os.path.isfile(prev_path) else None),
        "worker_protocol_sha256": (C.sha256_file(preserved_paths[2]) if os.path.isfile(preserved_paths[2]) else None),
        **{f"pb_r2a_protocol_v{i}_preserved_sha256": (C.sha256_file(preserved_paths[i]) if os.path.isfile(preserved_paths[i]) else None) for i in range(1, 6)},
        "campaign": "ACM MM 2027 Paper B PB-R2A foundational audit and sufficient-statistic feasibility",
        "status": "FROZEN_BEFORE_SCORING",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_head": head,
        "branch": "codex/acmmm-robust-fusion",
        "repository": "https://github.com/0oJimmyo0/EEG_FMRI",
        "authorized_worktree": C.REPO_ROOT,
        "public_output": "acmmm/paper_b/pbr2a/",
        "public_deliverables_root": "acmmm/paper_b/",
        "private_root": C.PBR2A_PRIVATE,
        "scope_and_prohibitions": {
            "pb_r2a_only": True, "stop_after": "verified PB-R2A closeout",
            "no_pb_r2_or_followon": True, "no_sealed_sbj0_data": True,
            "no_downloads_datasets_packages_checkpoints": True, "no_installations": True,
            "no_gpu": True, "no_new_datasets": True, "no_new_transfer_algorithm": True,
            "no_moment_substitution_on_real_outcomes": True, "no_literature_review": True,
            "no_target_label_fitting_or_selection": True, "no_outcome_selection": True,
            "no_hyperparameter_search_or_selection": True,
            "public_source_documentation_inspection_allowed": True,
            "preserve_historical_pbr1e_pbr1d_pbr1cr_pbr1c_pbr1br_pbr1a_outputs_unchanged": True,
            "inherit_verified_rotations_manifests_deterministic_env_maps_metrics_bootstrap_information_restrictions": True,
            "cpu_only_slurm": True, "float64": True, "no_private_payloads_public": True,
        },
        "prerequisites": {
            "pbr1e_protocol_sha256": C.PBR1E_PROTOCOL_SHA,
            "pbr1e_worker_protocol_sha256": C.PBR1E_WORKER_PROTOCOL_SHA,
            "pbr1e_results_sha256": C.sha256_file(os.path.join(C.PUBLIC_ROOT, "PB_R1E_RESULTS.json")),
            "pbr1d_protocol_sha256": C.PBR1D_PROTOCOL_SHA,
            "pbr1d_results_sha256": C.sha256_file(os.path.join(C.PUBLIC_ROOT, "PB_R1D_RESULTS.json")),
            "pbr1cr_protocol_sha256": C.PBR1CR_PROTOCOL_SHA,
            "pbr1cr_results_sha256": C.sha256_file(os.path.join(C.PUBLIC_ROOT, "PB_R1C_R_RESULTS.json")),
            "pbr1c_protocol_sha256": C.PBR1C_SHA,
            "pbr1a_protocol_sha256": pbr1d_proto["prerequisites"].get("pbr1a_protocol_sha256"),
            "pbr1b_protocol_sha256": pbr1d_proto["prerequisites"].get("pbr1b_protocol_sha256"),
            "pbr1br_protocol_sha256": pbr1d_proto["prerequisites"].get("pbr1br_protocol_sha256"),
            "pbr1a_manifest_master_sha256": pbr1e_proto["prerequisites"]["pbr1a_manifest_master_sha256"],
            "historical_pbr1e_public_outputs_sha256_preserved": hist_pbr1e_pub_hashes,
            "historical_pbr1e_private_outputs_sha256_preserved": hist_pbr1e_priv,
            "historical_pbr1d_public_outputs_sha256_preserved": hist_pbr1d_pub_hashes,
            "historical_pbr1d_private_outputs_sha256_preserved": hist_pbr1d_priv,
            "historical_pbr1cr_public_outputs_sha256_preserved": hist_pbr1cr_pub_hashes,
            "historical_pbr1cr_private_dependencies_sha256_preserved": hist_pbr1cr_priv,
            "historical_pbr1c_private_dependencies_sha256_preserved": hist_pbr1c_priv,
            "historical_pbr1br_private_dependencies_sha256_preserved": hist_pbr1br_priv,
            "historical_pbr1br_public_outputs_sha256_preserved": pb1br_public,
            "historical_pbr1a_private_dependencies_sha256_preserved": hist_pbr1a_priv,
            "reused_code_sha256": {rel: code_hashes[rel] for rel in reused_code},
        },
        "pinned_code_sha256": code_hashes,
        "historical_exposure": {
            "official_wear_source": {
                "repo": "https://github.com/mariusbock/wear",
                "pin": "65cb6c4fda912dbce9b243e67d8a9bc73f4d87ba",
                "inspection": "public documentation/code files fetched read-only for Task 1 audit; no raw dataset/video/inertial download",
                "key_source_files_expected_sha256": {
                    "data_creation/4_create_features_and_annotations.py": "9ed653ebb9858ce4269a644836c197b3edd1edcddb7957f3351abf994da602eb",
                    "data_creation/utils.py": "92ff176ed28214e83398d5cfae7ef5d7826ae4a7b10a802fc8db301ac63e45e3",
                    "camera_baseline/actionformer/libs/datasets/wear.py": "21951bf9f4a624dbbbac3fc06611de3935262b5b7acba334c0a38b017ac8b6a4",
                },
            },
            "inherited_artifacts_read": [
                "PB-R1A manifests/rotations/preprocessing metadata and annotations; PB-N3A source provenance matrix",
                "PB-R1B-R/PB-R1C-R/PB-R1C/PB-R1D/PB-R1E public results and private rotation/map/offset artifacts as needed for audits/reuse",
                "local WEAR processed feature files for SHA-verified cache metadata and sampled rows; no raw sealed/sbj_0 access",
            ],
            "preservation_hashes": "all listed public/private historical files hashed at freeze and verified by worker/verifier",
        },
        "instruction_to_protocol_map": {
            "task1_source_and_implementation_audit": {
                "instruction": "Trace official WEAR extraction code and documentation to verify actual IMU/video feature timing, resampling, receptive fields, stride, padding, row alignment, label timestamps and pretrained feature provenance. Distinguish verified facts from unresolved assumptions. Do not infer timing solely from directory names. Audit participant roles, PCA/statistics fitting, source class weights, anchor selection, label accessibility, temporal coverage, repeated rotation dependence, shuffle controls and evaluation aggregation. Quantify selected duration vs observation span and recording blocks. Report any material defect before dependent scoring.",
                "frozen_implementation": "acmmm/paper_b/pbr2a/pbr2a_audit.py fetches pinned public official WEAR code/docs read-only, verifies SHA against PB-N3A provenance, records exactly verified timing/resampling/window/stride/padding/label-conversion claims and unresolved I3D extraction/receptive-field/normalization facts; audits local annotations, manifests, roles, PCA pool fits, source balanced class weights, label access, shuffle controls, evaluation aggregation, selected durations vs observation spans/10s blocks. Any failed audit check halts dependent scoring as material.",
                "official_source_pin": "mariusbock/wear @ 65cb6c4fda912dbce9b243e67d8a9bc73f4d87ba",
                "source_quirks_to_record": [
                    "official annotation conversion omits terminal segment append and starts next segment at i+1 (one 50Hz sample transition gap) per code inspection; official JSON treated as reference annotation, non-blocking",
                    "official inertial strict while curr < len(data)-win_len excludes trailing partial/nominal window start; local sampled grid uses row 2j from official processed features",
                    "official I3D extraction script/checkpoint not published; receptive field/flow boundary/padding/normalization provenance remains UNVERIFIED and flagged",
                ],
            },
            "task2_omitted_r1e_diagnostics": {
                "instruction": "Reuse historical A/C/E/F maps and logits. For each participant within rotation and each foreground pair a<b, restrict to labels {a,b}; positive=a; tie-aware AUROC of raw z_a-z_b. Require both labels. Average valid pairs within participant/rotation before participant aggregation. Verify A/C/F invariance including numerical ties. Report coverage and E-A/E-F across cells. Use shared 10,000-draw participant bootstrap indices across related contrasts. Verify E-A=(E-F)+(F-A) and E-C=(E-F)+(F-C) at point and replicate levels. Report restricted and 19-class macro-F1, accuracy, balanced accuracy, background recall, NLL, Brier, FG/BG AUROC/AUPRC and pairwise AUROC together. Preserve historical CIs; mark all new analyses exploratory.",
                "pairwise_definition": {
                    "pairs": "all 153 foreground class pairs a<b from 1..18",
                    "rows": "eval participant rows with y_true in {a,b}; include pair only if both classes present",
                    "score": "raw logit difference z_a - z_b (no background normalization)",
                    "orientation": "positive class a; higher score predicts a",
                    "tie_aware_auc": "exact Mann-Whitney with average ranks -> 0.5 credit for tied scores",
                    "aggregation": "mean over valid pairs within each participant/rotation and cell; then participant mean over its 4 eval rotations; bootstrap across 17 participants",
                    "coverage": "valid-pair count/fraction per participant/rotation; report distribution and per-pair counts; coverage is labels-only identical across cells/arms",
                    "invariance": "A/C/F share exact foreground logits/pairwise scores/AUROCs including ties; check exact equality plus tie counts",
                },
                "metrics": C.PAIRWISE_METRICS,
                "contrasts": "E_minus_F, F_minus_C, F_minus_A, E_minus_A, E_minus_C for 16 cells = 80 new exploratory contrasts",
                "bootstrap": {
                    "draws": C.BOOTSTRAP_DRAWS, "rng_base": C.SHARED_BOOTSTRAP_BASE,
                    "generation": "fixed 10,000x17 integer matrix PCG64 SeedSequence([20261232]) shared across all metrics/cells/contrasts",
                    "replicates": "contrast replicate = target replicate mean - baseline replicate mean; percentile 2.5/97.5; positive/negative/zero counts",
                    "identities": "E-A=(E-F)+(F-A) and E-C=(E-F)+(F-C) verified point and replicate levels tolerance<=1e-12",
                },
                "historical_cis": "copy raw historical CI objects unchanged from PB_R1D_RESULTS (E-A,E-C) and PB_R1E_RESULTS (E-F,F-C,F-A); new pairwise AUROC/shared-index results explicitly exploratory",
            },
            "task3_regularization_confound": {
                "instruction": "Historical student objective 0.5||W||^2 + C sum CE, C=1, effective lambda=1/n. Compare against constant effective regularization lambda=1/600, implemented with C=600/n for n actual selected anchors. Verify algebra and exact 10m objective parity before scoring. Use inherited 17 rotations, 3m/10m/30m/all uniform, native and PCA16 teachers/students. Refit only required A/E students using historical teacher targets, then reconstruct F for each matched A. Reuse verified identical fits when applicable. Report E-F and F-A across both regularization regimes, paired budget interactions, representation dependence, convergence and practical metric trade-offs. No hyperparameter search or selection.",
                "algebra": "Divide 0.5||W||^2 + C sum CE by C*n -> (1/(2 C n))||W||^2 + mean CE; effective lambda=1/(C*n). For constant lambda=1/600 set C=600/n. 10m uniform has n=600 so C=1 and objective is identical to historical C=1; these fits and F offsets are reused only after objective/gradient/metric parity checks.",
                "grid": "17 rotations x 4 conditions x 2 teacher reps x 2 student reps x variants A(original target)/E(corrected target); 544 fit instances: 408 new fits (3m,30m,all_pair; C=600/n) and 136 reused 10m fits; F reconstruction: 204 new F for non-10m matched A and 68 reused 10m F offsets",
                "solver": "inherited PB-R1B-R v2 exact objective solver with C=C_new=600/n, strict full-gradient <=1e-8, gauge b[18]=0; no tolerance relaxation/no iteration-limit acceptance",
                "contrasts": "2 regimes x {E-F,F-A} x16 cells =64 base; regime change constant-minus-historical x {E-F,F-A} x16 =32; paired budget interactions over 6 condition pairs x{EF,FA}x2 teachersx2 students=48; total 144 contrasts x29 inherited cell metrics; shared Task3 bootstrap matrix base 20261233; no per-class contrast bootstrap (cell per-class recall summaries reported)",
                "convergence_reporting": "all new fit grad_inf<=1e-8, iteration/objective metadata, max 10m objective/metric parity errors, F residual<=1e-10",
            },
            "task4_exact_sufficient_statistic_feasibility": {
                "instruction": "For fixed X and teacher probabilities Q define mu_x=mean(X), mu_q=mean(Q), S=(Q-mu_q)^T(X-mu_x)/n, M=mu_q mu_x^T+S. Independently verify exact normalized objective lambda/2||W||^2 + mean LSE(XW^T+b) - <W,M> - b^T mu_q. Verify objective, full gradients, fitted optima/predictions and historical parity against ordinary soft distillation on synthetic and representative existing WEAR cells. Verify invariance under target changes preserving mu_q and M on synthetic examples. Quantify how original vs corrected teacher changes mu_q and S, including normalized differences, effective rank and spectrum. Audit which terms can use independent modality pools, assumptions required, support/feasibility and distribution mismatch risks. Do not claim causal isolation from E-F.",
                "math": "M=mu_q mu_x^T+S = Q^T X/n; normalized CE = mean LSE(logits) - <W,M> - b^T mu_q; gradient equivalence and target-change invariance checks in pbr2a_sufficient_worker.py",
                "synthetic_tests": "fixed seed 20261234: n=73,d=7,K=19,lambda=1/600 objective/gradient equality, ordinary vs sufficient fresh Newton optimum/prediction parity, and Q'=Q+Delta preserving row sums/nonnegativity/mu_q/X^T Delta (hence S,M) with objective/gradient/optimum/prediction invariance",
                "existing_wear_cells": [
                    "rot0 10m_uniform native teacher PCA16 student corrected E: fresh ordinary and sufficient Newton fits + historical map parity",
                    "rot0 3m_uniform native teacher PCA16 student original A: fresh ordinary and sufficient Newton fits + historical map parity",
                    "rot0 30m_uniform native teacher native student original A: historical map objective/gradient/prediction parity",
                    "rot0 all_pair pca16_standardized teacher PCA16 student corrected E: historical map objective/gradient/prediction parity",
                ],
                "teacher_shift_quantification": "all 17 rotations x4 conditions x2 teacher reps x2 student feature reps =272 rows: mu_q differences (max/L1/L2/TV/relative L2), S differences (Fro/max/relative Fro), spectrum singular values (full 19 vector, top5 CSV), energy participation and entropy effective rank, M difference and exact M identity errors",
                "independent_pool_audit": "structured statement of mu_x / mu_q / S-M independent-pool feasibility, exchangeability/transport assumptions, simplex/support constraints, and distribution mismatch risks; no moment substitution on real outcomes; no causal isolation claim from E-F",
            },
            "task5_independent_verification_and_closeout": {
                "instruction": "Independently verify each task without production scoring imports. Preserve historical artifacts, failed attempts and versioned errata. Continue after negative outcomes; stop dependent work on genuine validity blockers. Deliver concise scientific report, comparison tables, audit/verification receipts and resource accounting. Update governance, commit/push public-safe artifacts, verify remote HEAD and clean worktree. STOP after PB-R2A.",
                "verifier": "acmmm/paper_b/pbr2a/pbr2a_verify.py standalone no production imports; 4 stages: audit/source/task1; pairwise AUROC/task2; reg fits/task3; sufficient stats/task4+historical/resources/report",
                "tolerances": {"discrete_exact": True, "atol": C.TOL_ATOL, "rtol": C.TOL_RTOL,
                               "offset_residual_max": C.PROB_RESIDUAL_MAX,
                               "solver_gtol": 1e-8, "shared_bootstrap_draws": C.BOOTSTRAP_DRAWS},
            },
        },
        "scoring_grid_and_counts": {
            "rotations": C.N_ROTATIONS, "conditions": C.CONDITIONS, "teachers": C.TEACHERS,
            "students": C.STUDENTS, "variants": C.VARIANTS,
            "task2_cells": 64, "task2_pairs": 153,
            "task2_participant_rotation_units": 68,
            "task2_contrasts": 80, "task2_metrics": len(C.PAIRWISE_METRICS),
            "task3_new_fits": 408, "task3_reused_10m_fits": 136,
            "task3_total_fit_instances": 544,
            "task3_f_new": 204, "task3_f_reused_10m": 68,
            "task3_cells_per_regime": 48, "task3_aggregate_cell_keys_both_regimes": 96,
            "task3_contrasts_base": 64, "task3_regime_change_contrasts": 32,
            "task3_budget_interaction_contrasts": 48, "task3_total_contrasts": 144,
            "task3_metrics": len(C.REG_METRICS),
            "task4_rows_per_rotation": 16, "task4_rows_total": 272,
            "task4_aggregate_cells": 16,
        },
        "analysis_outputs": {
            "protocol": "acmmm/paper_b/pbr2a/CMJ_PBR2A_PROTOCOL_FROZEN.json",
            "audit_receipt": "acmmm/paper_b/pbr2a/CMJ_PBR2A_AUDIT_RECEIPT.json",
            "pairwise_results_json": "acmmm/paper_b/CMJ_PBR2A_PAIRWISE_RESULTS.json",
            "pairwise_table_csv": "acmmm/paper_b/CMJ_PBR2A_PAIRWISE_TABLE.csv",
            "regularization_results_json": "acmmm/paper_b/CMJ_PBR2A_REGULARIZATION_RESULTS.json",
            "regularization_table_csv": "acmmm/paper_b/CMJ_PBR2A_REGULARIZATION_TABLE.csv",
            "sufficient_statistics_json": "acmmm/paper_b/CMJ_PBR2A_SUFFICIENT_STATISTICS.json",
            "sufficient_statistics_csv": "acmmm/paper_b/CMJ_PBR2A_SUFFICIENT_STATISTICS.csv",
            "results_json": "acmmm/paper_b/PB_R2A_RESULTS.json",
            "comparison_csv": "acmmm/paper_b/CMJ_PBR2A_COMPARISON_TABLE.csv",
            "report": "acmmm/paper_b/PB_R2A_REPORT.md",
            "task_receipts": "acmmm/paper_b/pbr2a/CMJ_PBR2A_TASK{1,2,3,4}_VERIFICATION_RECEIPT.json",
            "final_receipt": "acmmm/paper_b/CMJ_PBR2A_FINAL_VERIFICATION_RECEIPT.json",
            "resource_accounting": "acmmm/paper_b/CMJ_PBR2A_RESOURCE_ACCOUNTING.json",
        },
        "resource_rules": {
            "cpu_core_hours_cap": 20.0, "new_private_bytes_cap": 3 * 1024**3,
            "public_bytes_cap": 12 * 1024**2, "gpu_hours": 0.0,
            "downloads_datasets_packages_checkpoints": 0, "installations": 0,
            "slurm_required_for_scoring": True,
            "accounting": "all Slurm attempts plus conservative local CPU; private only under pbr2a root; public additions public-safe",
        },
        "failure_handling": {
            "preserve_failures": True, "no_tolerance_relaxation": True,
            "no_target_label_fitting_or_selection": True, "no_outcome_selection": True,
            "no_hyperparameter_search_or_selection": True,
            "material_defect_policy": "Task 1 audit failure halts dependent scoring; other failures preserved and protocol versioned before any scientific change",
            "historical_outputs_preserved": True,
        },
        "protocol_generation_note": (
            "PB-R2A additive protocol v1 frozen after explicit instruction-to-protocol mathematical mapping and production/aggregate code drafting, before any PB-R2A scoring, refitting, pairwise calculation or sufficient-statistic analysis; no training on new target labels and no historical modification"
            if version == 1 else
            "PB-R2A additive protocol v6 frozen after preserving the complete v1-v5 chain and fixing Task4 sufficient-worker key-order (srep,cond) only plus reporting/aggregate acceptance of all preserved protocol-chain hashes; scoring workers v2-v6 share identical scientific settings/targets/metrics/tolerances; all failed attempts preserved privately; no outcome/target-label selection or method change"
            if version == 6 else
            "PB-R2A additive protocol version frozen after audit/pairwise/sufficient script or verifier/aggregate reporting corrections only; scientific settings unchanged; failed attempts preserved"
        ),
        "preserved_failure_attempts": [
            {
                "attempt": "task1_audit_attempt1",
                "failure": "audit script self-checks: reversed manifest nesting subset direction (170 false flags) and P08 Kinetics-400 notes-vs-claim search; no scoring executed",
                "preserved_private": "acmmm-data/paper-b/pbr2a/attempts/audit_attempt1_failed/",
                "scientific_change": "none; audit script only",
            },
            {
                "attempt": "task2_pairwise_attempt1",
                "failure": "pairwise worker job array failed before any rotation output: invariance check incorrectly required F foreground logits equal A; F preserves pairwise AUROC via constant per-pair score shift",
                "preserved_private": "acmmm-data/paper-b/pbr2a/attempts/pairwise_attempt1_failed/",
                "scientific_change": "none; pairwise invariance verification corrected; no scoring settings changed",
            },
            {
                "attempt": "task4_sufficient_attempt1_rot0",
                "failure": "sufficient worker rotation0 existing-cell check KeyError swapped (srep,cond) key order; no rotation0 output; rotations1-16 completed under v4",
                "preserved_private": "acmmm-data/paper-b/pbr2a/attempts/sufficient_attempt1_rot0_failed/",
                "scientific_change": "none; sufficient worker key order fix only",
            },
            {
                "attempt": "task4_sufficient_attempt2_rot0_after_v4",
                "failure": "v4 build did not include sufficient-worker key-order patch; rot0 failed again with key order KeyError; v5/v6 fixes code and aggregate chain acceptance",
                "preserved_private": "acmmm-data/paper-b/pbr2a/attempts/sufficient_attempt2_rot0_failed/",
                "scientific_change": "none; sufficient worker key order only",
            },
            {
                "attempt": "pre_reg_parity_local_attempt1",
                "failure": "local pre-scoring algebra check used 7 rows with n=180 label; corrected test used matching row counts; no model output/scoring executed",
                "preserved_private": "acmmm-data/paper-b/pbr2a/attempts/pre_reg_parity_attempt1_failed/",
                "scientific_change": "none; check script only",
            },
        ],
    }
    C.save_json_atomic(C.PROTOCOL_PATH, proto)
    print(json.dumps({
        "protocol_path": C.PROTOCOL_PATH,
        "protocol_sha256": C.sha256_file(C.PROTOCOL_PATH),
        "base_head": head,
        "pinned_code_count": len(code_hashes),
        "historical_pbr1e_public_files": len(hist_pbr1e_pub_hashes),
        "historical_pbr1e_private_files": len(hist_pbr1e_priv),
        "historical_pbr1d_public_files": len(hist_pbr1d_pub_hashes),
        "historical_pbr1d_private_files": len(hist_pbr1d_priv),
        "historical_pbr1cr_public_files": len(hist_pbr1cr_pub_hashes),
        "historical_pbr1cr_private_files": len(hist_pbr1cr_priv),
        "historical_pbr1c_private_files": len(hist_pbr1c_priv),
        "historical_pbr1br_private_files": len(hist_pbr1br_priv),
        "historical_pbr1a_private_dep_files": len(hist_pbr1a_priv),
    }, indent=2))


if __name__ == "__main__":
    main()
