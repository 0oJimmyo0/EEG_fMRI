"""A2-S7A Task 2: freeze the retrospective mechanism analysis protocol.

Must run after Task 1 math gate and before computing any new A2-S7A empirical
mechanism outcomes.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from acmmm.paper_a import a2s7a_common as c


def main() -> None:
    t0 = time.time()
    preflight = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S7A_PREFLIGHT_RECEIPT.json")
    math = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S7A_MATH_VERIFICATION_RECEIPT.json")
    if preflight.get("status") != "A2S7A_PREFLIGHT_VERIFIED" or not preflight.get("all_checks_passed"):
        raise RuntimeError("A2-S7A preflight not verified")
    if math.get("status") != "A2S7A_MATH_VERIFIED" or not math.get("all_checks_passed"):
        raise RuntimeError("A2-S7A math gate not verified")

    # Hashes of frozen inputs (public-safe hashes only; no private payloads).
    hist_files = {}
    for name in sorted(c.PINNED_PUBLIC_HASHES):
        p = c.PUBLIC_RECEIPT_DIR / name
        if not p.is_file():
            p = c.WORKTREE / "acmmm/paper_a" / name
        hist_files[name] = c.sha_file(p) if p.is_file() else None
    private_hashes = {
        "a2s6a_recovered_models_npz_sha256": c.sha_file(c.SOURCE_A2S6A_STAGE / "experiments_v1/recovered_models_private_v1.npz"),
        "a2s6a_recovered_models_metadata_sha256": c.sha_file(c.SOURCE_A2S6A_STAGE / "experiments_v1/recovered_models_metadata_private_v1.json"),
        "a2s6a_diagnostic_logits_sha256": c.sha_file(c.SOURCE_A2S6A_STAGE / "experiments_v1/diagnostic_logits_private_v1.npz"),
        "a2s6a_diagnostic_results_sha256": c.sha_file(c.SOURCE_A2S6A_STAGE / "experiments_v1/diagnostic_results_private_v1.json"),
        "a2s6b_statistical_results_private_sha256": c.sha_file(c.SOURCE_A2S6B_STAGE / "experiments_v1/statistical_results_private_v1.json"),
        "a2s6b_projection_case_manifest_sha256": c.canon(sorted(
            (p.name, c.sha_file(p)) for p in sorted((c.SOURCE_A2S6B_STAGE / "experiments_v1/projection_cases").glob("*.npz")))),
        "a2s6b_supervised_model_manifest_sha256": c.canon(sorted(
            (p.name, c.sha_file(p)) for p in sorted((c.SOURCE_A2S6B_STAGE / "models_v1/supervised").glob("*.pt")))),
        "a2s5_splits_sha256": c.sha_file(c.SOURCE_A2S5_STAGE / "prepared/splits_private_v1.json"),
    }

    cfg: dict[str, Any] = {
        "schema_version": "paper_a_a2s7a_frozen_mechanism_analysis_config_v1",
        "campaign": "A2-S7A Mathematical Mechanism and Retrospective Projection Audit",
        "date": "2026-12-23",
        "starting_head": c.EXPECTED_HEAD,
        "branch": c.BRANCH,
        "scope": (
            "Retrospective mechanism audit of frozen A2-S6A and A2-S6B full-budget development artifacts. "
            "No new supervised training, datasets, sealed evaluation, reserve access, backbone training, "
            "package installation, selector revival, historical modification, or A2-S7B. CPU only."
        ),
        "prior_outcome_exposure_acknowledgment": (
            "All A2-S6A and A2-S6B public reports/receipts were previously visible before this audit; all "
            "analyses in A2-S7A are retrospective and exploratory, not confirmatory. No new outcomes were "
            "computed before this protocol freeze."
        ),
        "input_pins": {"historical_public_sha256": hist_files, "private_frozen_sha256": private_hashes,
                       "official_emap_commit": c.OFFICIAL_EMAP_COMMIT,
                       "official_emap_sha256": c.OFFICIAL_EMAP_SHA,
                       "official_multibench_commit": c.OFFICIAL_MULTIBENCH_COMMIT,
                       "official_multibench_fusions_sha256": c.OFFICIAL_MULTIBENCH_FUSIONS_SHA,
                       "official_transfer_policy": "reuse existing pinned local reference files; zero new network transfer"},
        "conditions": {
            "a2s6b": {
                "tasks": list(c.DATASET_TASKS), "dims": list(c.DIMS), "primary_dim": c.PRIMARY_DIM,
                "budget_pct": 100, "outer_folds": 5, "init_seeds": list(c.INIT_SEEDS),
                "full_models": list(c.FULL_MODELS), "interaction_models": list(c.INTERACTION_MODELS),
                "eligible_bilinear_models": list(c.BILINEAR_NEURAL),
                "projections_all_interaction": list(c.ALL_PROJECTIONS),
                "projections_bilinear_only_extra": ["D2-I", "D2-S"],
                "projections_add_control": list(c.HIST_PROJECTIONS),
                "all_conditions_preserved": True,
                "no_historical_condition_changed": True,
            },
            "a2s6a": {
                "tasks": list(c.DATASET_TASKS), "dims": list(c.DIMS), "primary_dim": c.PRIMARY_DIM,
                "budget_pct": 100, "model": "historical full bilinear B",
                "comparator": "historical supervised additive A",
                "projections": ["D0", "D1", "D2-I", "D2-S", "D3"],
                "alias_note": "D0 historical coefficient deletion equals D2 training-reference product-marginal EMAP in centered coordinates; only one entry counted in multiplicity families.",
            },
            "d32_primary_vs_d8_sensitivity": True,
        },
        "estimands_and_conventions": {
            "L": "NLL(P f) - NLL(f) per independent group; positive means projection worse than frozen predictor",
            "U": "NLL(A) - NLL(f) per independent group; for A2-S6B A=retrained ADD; for A2-S6A A=historical additive A; U<0 means additive A has lower NLL than f",
            "G": "NLL(P f) - NLL(A) = L - U; positive means projection worse than supervised additive comparator",
            "practical_margin_nats": c.PRACTICAL,
            "group_aggregation": "A2-S6B averages three initialization seeds per independent group before paired group-level inference; folds and seeds are never treated as independent subjects. A2-S6A has one deterministic model per fold; pooled out-of-fold group losses are paired by development group.",
            "uncertainty": "two-sided paired t interval on independent group loss differences, df=n_groups-1, Bonferroni multiplicity-adjusted within declared family; unadjusted intervals also retained",
            "decision_rules": {
                "simultaneous_LU": "L adjusted 95% CI lower bound > 0 and U adjusted 95% CI upper bound < 0",
                "practical_both_LU": "L mean >= 0.005 and U mean <= -0.005",
                "practical_G_positive": "G mean >= 0.005 and G adjusted 95% CI lower bound > 0",
                "practical_G_negative": "G mean <= -0.005 and G adjusted 95% CI upper bound < 0",
                "sign_decisions": "sign support in an adjusted interval; nonsignificance is inconclusive and never equivalence; observational associations are not causal",
            },
        },
        "effective_bilinear_model_spec": {
            "functional_form": "centered softmax logits f_k(z1,z2)=b_k + a1_{:,k}^T z1 + a2_{:,k}^T z2 + sum_{i,j} W_{i,j,k} z1_i z2_j; class-centered across k",
            "lrtf_effective_coefficients": "F1,F2 in R^{r x (d+1) x H}; factor_0/factor_1; fw in R^r; fusion_bias in R^H; head W_h in R^{K x H}, head b_h in R^K. s_{k,r,l}=W_h[k,l]*fw[r]; W_{i,j,k}=sum_{r,l}s_{k,r,l} F1[r,i+1,l] F2[r,j+1,l]; a1_{i,k}=sum_{r,l}s_{k,r,l}F1[r,i+1,l]F2[r,0,l]; a2_{j,k}=sum_{r,l}s_{k,r,l}F1[r,0,l]F2[r,j+1,l]; b_k=b_h[k]+sum_l W_h[k,l]fb[l]+sum_{r,l}s_{k,r,l}F1[r,0,l]F2[r,0,l].",
            "mif_effective_coefficients": "W in R^{d x d x H}, U in R^{d x H}, V in R^{d x H}, b in R^H, head W_h in R^{K x H}, head b_h in R^K. W_eff_{i,j,k}=sum_l W_h[k,l] W_{i,j,l}; a1_{i,k}=sum_l W_h[k,l]U_{i,l}; a2_{j,k}=sum_l W_h[k,l]V_{j,l}; b_k=b_h[k]+sum_l W_h[k,l]b_l.",
            "a2s6a_historical_b": "full bilinear coefficients b,a1,a2,W recovered from frozen shared logistic fits; binary scalar or multiclass K-vector per class-centered gauge",
            "capacity_interpretation": "LRTF and MIF are factorized/bottlenecked affine+bilinear functions with no hidden nonlinear activation; ADD is nonlinear additive (two ReLU MLPs); CONCAT is a capacity-matched nonlinear MLP on concatenated features. LRTF/MIF must not be classified as general nonlinear interaction models.",
            "parity_tolerances": {
                "effective_logit_max_abs": 5e-4, "effective_logit_rms": 5e-5,
                "d2_formula_logit_max_abs": 5e-4, "d3_fit_logit_max_abs": 5e-4,
                "d3_coefficient_max_abs": 1e-4,
            },
        },
        "projection_definitions": {
            "D1": "historical official evaluation-reference product-marginal EMAP (retained, not recomputed)",
            "D2": "historical training-reference product-marginal EMAP; for bilinear f with outer-training means (m1,m2) and X1=Z1-m1, X2=Z2-m2: D2(X)=b_c + a1_c^T X1 + a2_c^T X2, with b_c=b+a1^T m1+a2^T m2+m1^T W m2, a1_c=a1+W m2, a2_c=a2+W^T m1; verified against stored D2",
            "D3": "full joint-distribution linear additive least-squares projection fitted on outer-training features and frozen centered teacher logits only: D3(X)=c3+A1^T X1+A2^T X2 with design [1,X1,X2]; no evaluation labels",
            "D2-I": "joint intercept correction only in outer-training-centered coordinates: D2-I(X)=c3 + a1_c^T X1 + a2_c^T X2 (replace D2 intercept with D3 intercept, keep D2 slopes)",
            "D2-S": "joint slope correction only in outer-training-centered coordinates: D2-S(X)=b_c + A1^T X1 + A2^T X2 (replace D2 slopes with D3 slopes, keep D2 intercept)",
            "identity": "D3 = D2-I + D2-S - D2 exactly",
            "D4": "historical nonlinear additive logit distillation; retained and explicitly distinct from forward-KL projection",
            "training_only_fit": "D2/D2-I/D2-S/D3 coefficients use outer-training features and frozen teacher logits/params only; outer-evaluation labels or features never enter projection fitting",
            "moment_identity": "for centered X, Sigma=X^T X/n and h_k=X1^T W_k X2, D3-D2 = E[h] + X^T Sigma^dagger E[X h], with pinv rcond=1e-12; verify numerically",
            "historical_A2S6A": "D0=historical coefficient deletion, D2=D0 identity retained; new D2-I/D2-S use frozen A2-S6A B params and deterministic OLS D3 on outer-training rows",
        },
        "multiplicity_families": {
            "a2s6b_LU_main_by_dim": {"cells_per_dim": 64, "M_per_dim": 128, "components": ["L","U"],
                "cells": "4 tasks x [CONCAT D1/D2/D3/D4 + LRTF D1/D2/D2-I/D2-S/D3/D4 + MIF D1/D2/D2-I/D2-S/D3/D4]",
                "note": "U is repeated for each projection cell under the simultaneous conjunction convention; family includes both L and U rows."},
            "a2s6b_G_main_by_dim": {"cells_per_dim": 64, "M_per_dim": 64},
            "a2s6b_D3_minus_D2_by_dim": {"cells_per_dim": 16, "M_per_dim": 16, "models": ["ADD","CONCAT","LRTF","MIF"], "tasks": 4},
            "a2s6b_bilinear_sequential_contrasts_by_dim": {"cells_per_dim": 48, "M_per_dim": 48,
                "models": ["LRTF","MIF"], "tasks": 4,
                "contrasts": ["D2-I_minus_D2", "D2-S_minus_D2", "D3_minus_D2-I", "D3_minus_D2-S", "D3_minus_D2", "D2-S_minus_D2-I"]},
            "a2s6b_symmetric_attribution_components_by_dim": {"cells_per_dim": 16, "M_per_dim": 16,
                "models": ["LRTF","MIF"], "tasks": 4, "components": ["C_intercept","C_slope"]},
            "a2s6a_B_LU_main_by_dim": {"cells_per_dim": 20, "M_per_dim": 40,
                "projections": ["D0","D1","D2-I","D2-S","D3"], "tasks": 4},
            "a2s6a_B_G_main_by_dim": {"cells_per_dim": 20, "M_per_dim": 20},
            "a2s6a_B_D3_minus_D0_by_dim": {"cells_per_dim": 4, "M_per_dim": 4},
            "a2s6a_B_sequential_contrasts_by_dim": {"cells_per_dim": 24, "M_per_dim": 24,
                "tasks": 4, "contrasts": ["D2-I_minus_D0", "D2-S_minus_D0", "D3_minus_D2-I", "D3_minus_D2-S", "D3_minus_D0", "D2-S_minus_D2-I"]},
            "a2s6a_B_symmetric_attribution_components_by_dim": {"cells_per_dim": 8, "M_per_dim": 8,
                "tasks": 4, "components": ["C_intercept","C_slope"]},
            "add_control_supplemental": {"tasks": 4, "projections": ["D1","D2","D3","D4"], "M": 16, "not_primary": True},
            "note": "No additional unpreregistered inferential families. All historical A2-S6A/A2-S6B rows are retained in report tables.",
        },
        "sequential_order_and_symmetric_attribution_definitions": {
            "sequential_order_A": "D2 -> D2-I (intercept correction; difference NLL(D2-I)-NLL(D2)) -> D3 (slope correction; NLL(D3)-NLL(D2-I))",
            "sequential_order_B": "D2 -> D2-S (slope correction; NLL(D2-S)-NLL(D2)) -> D3 (intercept correction; NLL(D3)-NLL(D2-S))",
            "C_intercept_group": "0.5*[(NLL(D2-I)-NLL(D2)) + (NLL(D3)-NLL(D2-S))] per group",
            "C_slope_group": "0.5*[(NLL(D2-S)-NLL(D2)) + (NLL(D3)-NLL(D2-I))] per group",
            "identity": "C_intercept + C_slope = NLL(D3)-NLL(D2) per group = L_D3 - L_D2",
        },
        "supported_sign_reversal_definition": {
            "lhs": "D2-vs-D3 reliance sign reversal for a fixed f/A cell",
            "criterion": "L_D2 adjusted CI excludes 0, L_D3 adjusted CI excludes 0 with opposite signs, and paired group-level D3-minus-D2 NLL difference in its own declared adjusted family excludes 0 in the direction implied by the reversal",
            "note": "Report cell counts and explicitly name Enrico LRTF if supported; inconclusive cells are retained.",
        },
        "architecture_sensitivity_sets": {
            "all_interaction": ["CONCAT","LRTF","MIF"],
            "exclude_MIF": ["CONCAT","LRTF"],
            "exclude_both_bilinear_neural_parameterizations": ["CONCAT"],
            "note": "Retrospective sensitivity summaries reuse main-family adjusted intervals; no new multiplicity or causal claims. Stratify by architecture, task, dimension, and projection.",
        },
        "descriptive_mechanism_associations": {
            "teacher_quality_calibration": "Use historical A2-S6B condition_metrics for full predictors (NLL group/obs, accuracy, balanced accuracy, Brier, ECE10, binary calibration intercept/slope, NLL seed SD) and recompute seed-specific group losses; report descriptive Pearson/Spearman correlations across full-model cells and interaction-only cells, with n, no p-values or causal claims.",
            "initialization_sensitivity": "Seed SD and sign-flip counts of L/G across the three initialization seeds within fold/task/architecture/projection; seeds are not independent replicates.",
            "cross_modal_moments": "Per eligible bilinear case compute ||E[h]||, ||Sigma^dagger E[Xh]||, covariance rank, and reconstruction residual; relate descriptively to D3-minus-D2 loss differences and projection gaps.",
            "dependence_and_support_diagnostics": "Recompute outer-training CCA top canonical correlation and mean squared canonical correlation per task/dim/fold; reuse historical cross-pair support diagnostics and projection-meta crossed-minus-observed NLL; report descriptive cell/fold-level correlations with projection disagreement/gaps.",
            "no_causal_inference": True,
        },
        "verification_plan": {
            "effective_coefficients_and_original_logit_parity_all_models": True,
            "independent_projection_and_mechanism_reconstruction": True,
            "independent_metric_and_statistical_replay": True,
            "standalone_verifier_zero_production_imports": True,
            "synthetic_positive_negative_controls": "A2S7A_MATH_VERIFICATION_RECEIPT.json (20/20 passed, 0 failed)",
            "fail_closed_tamper_tests": ["effective coefficient tamper", "sign/decision tamper", "centering and evaluation-label leakage tamper"],
            "tolerances": {
                "historical_group_loss_replay_max_abs": 1e-8,
                "historical_inference_replay_mean_ci_max_abs": 1e-8,
                "D2_D3_logit_reconstruction_max_abs": 5e-4,
                "D3_equals_D2I_plus_D2S_minus_D2_max_abs": 1e-10,
                "joint_product_moment_identity_max_abs": 1e-8,
                "G_equals_L_minus_U_max_abs": 1e-12,
                "attribution_sum_equals_D3_minus_D2_max_abs": 1e-12,
                "independent_metric_replay_max_abs": 1e-8,
            },
        },
        "resource_caps": c.RESOURCE_CAPS,
        "planned_outputs": [
            "A2S7A_FROZEN_ANALYSIS_CONFIG.json",
            "A2S7A_MATHEMATICAL_APPENDIX.md",
            "A2S7A_SCIENTIFIC_REPORT.md",
            "A2S7A_AGGREGATE_TABLES.md",
            "public receipts A2S7A_*.json",
            "vector PDF figures A2S7A_fig1..fig3*.pdf",
            "private stage paper_a-a2s7a for raw mechanism arrays/logs only",
        ],
        "stop_boundary": "STOP after A2-S7A; no A2-S7B, additional neural experiments, sealed evaluation, reserve access, or manuscript preparation.",
    }
    cfg_path = c.config_path()
    c.write_json(cfg_path, cfg)
    cfg_sha = c.sha_file(cfg_path)
    receipt = {
        "schema_version": "paper_a_a2s7a_protocol_freeze_receipt_v1",
        "status": "A2S7A_PROTOCOL_FROZEN_BEFORE_NEW_MECHANISM_OUTCOMES",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD,
        "frozen_config_sha256": cfg_sha,
        "preflight_receipt_sha256": c.sha_file(c.PUBLIC_RECEIPT_DIR / "A2S7A_PREFLIGHT_RECEIPT.json"),
        "math_verification_receipt_sha256": c.sha_file(c.PUBLIC_RECEIPT_DIR / "A2S7A_MATH_VERIFICATION_RECEIPT.json"),
        "prior_outcome_exposure_acknowledged": True,
        "new_mechanism_outcomes_computed_before_freeze": False,
        "frozen_script_sha256": {
            "a2s7a_common.py": c.sha_file(c.WORKTREE / "acmmm/paper_a/a2s7a_common.py"),
            "a2s7a_math_verify.py": c.sha_file(c.WORKTREE / "acmmm/paper_a/a2s7a_math_verify.py"),
        },
        "all_checks_passed": True,
        "timing": {"protocol_freeze_cpu_s": c.process_cpu_seconds(), "protocol_freeze_wall_s": float(time.time() - t0)},
        "stop_boundary": cfg["stop_boundary"],
    }
    out = c.PUBLIC_RECEIPT_DIR / "A2S7A_PROTOCOL_FREEZE_RECEIPT.json"
    c.write_json(out, receipt)
    print({"status": receipt["status"], "config_sha256": cfg_sha, "receipt_sha256": c.sha_file(out)})


if __name__ == "__main__":
    main()
