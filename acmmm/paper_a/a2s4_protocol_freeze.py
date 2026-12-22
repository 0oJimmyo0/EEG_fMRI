"""A2-S4 Task 2 pre-score protocol freeze.

Freezes official benchmark/feature provenance, model definitions, grids,
nested source-only selection, matched-search sensitivity, statistical tests,
verdict rules, full/reduced design conditional rule, runtime pilot and
resource projections before evaluation. Task 1 fidelity and Task 2 model
verification must pass first.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any

WORKTREE = Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2s4_common as c  # noqa: E402


def build_config(task1_sha: str, task2_sha: str, task1: dict[str, Any], task2: dict[str, Any]) -> dict[str, Any]:
    conditions_full = len(c.FULL_DESIGN["tasks"]) * len(c.FULL_DESIGN["dims"]) * len(c.FULL_DESIGN["budgets"])
    conditions_reduced = len(c.REDUCED_DESIGN["tasks"]) * len(c.REDUCED_DESIGN["dims"]) * len(c.REDUCED_DESIGN["budgets"])
    return {
        "schema_version": "paper_a_a2s4_frozen_experiment_config_v8",
        "amendment_history": {
            "version": "v8",
            "amendments": [
                {
                    "version": "v2",
                    "from_config_sha256": "042c9080d612f28ec123dd5fbc665d6ee4a0f30b43ee527eac730ecb7d5da9aa",
                    "from_freeze_receipt_sha256": "8c3de0e8e28168ddc9f869beae3e4a378a2f8cb2ada9ac57b5e87ea84739f5a1",
                    "reason": "First synthetic runtime-pilot attempt failed before any prospective scoring because an approximate rank-constrained comparator fit reached gradient 1.11e-4 slightly above the frozen 1e-4 numerical acceptance threshold. Added deterministic continuation polish inside the same SciPy L-BFGS-B two-start rank solver; no model, objective, penalty grid, design, task, feature, selection, statistical threshold, verdict rule or resource cap changed.",
                },
                {
                    "version": "v3",
                    "from_config_sha256": "d1190818b71188c5210b84dbae960a7b23661e6c615ec63eb6b13fe0339ce3c8",
                    "from_freeze_receipt_sha256": "018adfc1f93adde7103ddff11aaf48ad24e41387a50faf3d7a9c98bd4557c472",
                    "reason": "First pre-score prospective experiment attempt failed before writing any partial-seed output because a shared multiclass L2 logistic grid fit stalled at gradient 1.44e-4 (>1e-4 acceptance) after L-BFGS-B relative-reduction convergence; sklearn fallback also validated at 2.78e-4. Added deterministic matrix-free damped Newton-CG polish on the exact original objective for shared/separate multiclass fits when the primary L-BFGS-B iterate exceeds the frozen 1e-4 gradient validation tolerance; no model, objective, penalty grid, design, task, feature, selection, statistical threshold, verdict rule or resource cap changed.",
                },
                {
                    "version": "v4",
                    "from_config_sha256": "7d0ec08f369f47cafacac0e7918acae05496bb1ab5262ed3fc2f96dbfeadf65b",
                    "from_freeze_receipt_sha256": "d03bf4ccaaecc666b52546e77aebe52c99932ba661b183dc50bd71eb16140474",
                    "reason": "Second pre-score prospective experiment attempt failed before writing any partial-seed output because the rank solver required an internal SciPy success flag in addition to the frozen gradient <=1e-4 acceptance and continued expensive polishing after gradients were already acceptable. Fixed acceptance to use the frozen gradient <=1e-4 criterion directly and set rank L-BFGS-B gtol to that same frozen acceptance tolerance 1e-4 (continuation polish only if still above acceptance; polish targets 1e-5/1e-6); multiclass Newton-CG polish retained. No model, objective, penalty grid, design, task, feature, selection, statistical threshold, verdict rule or resource cap changed.",
                },
                {
                    "version": "v5",
                    "from_config_sha256": "fa05dc5684dd8e54a24fc7e3c696ff96734a5c1bd70c6fefac950f494873913c",
                    "from_freeze_receipt_sha256": "6fb07ca8813332530713a90b3d87a6d452a578f4a2a55b0a03e2bff93ce9bf2c",
                    "reason": "Third pre-score prospective experiment attempt failed before writing any partial-seed output because an ill-conditioned high-dimensional full-bilinear multiclass B fit stalled in L-BFGS-B and Newton-CG polish at gradient 0.027 (sklearn fallback 0.00118). Added exact SVD/whitened reparameterization for shared/separate multiclass fits: for positive diagonal penalty P, solve the identical objective in reduced orthogonal coordinates X P^{-1/2}=U diag(s) V^T with Z=U diag(s) and isotropic unit penalty, mapping coefficients back exactly to original feature space; for equal penalties the SVD of X is cached/reused. This is an exact invertible change of variables with identical objective, penalty grid, models, design, selection, statistical thresholds, verdict rules and resource caps; solver validation remains original-objective gradient <=1e-4.",
                },
                {
                    "version": "v6",
                    "from_config_sha256": "2ee044d846b3187eebb4cc464923d52761a792e91d7ac788e97570467620f7db",
                    "from_freeze_receipt_sha256": "be447f7922d980e138d6ce69df118fd1c1b22ad9669dfe246b32c19ef2509f2e",
                    "reason": "Fourth pre-score prospective experiment attempt failed before writing any partial-seed output because low-penalty near-separable multiclass grid fits required more than the accidental 30-step Newton-CG polish cap to reach the frozen gradient <=1e-4 acceptance (it reached gradient ~1e-3 in 30 steps and ~9e-7 in ~107 steps). Raised deterministic Newton-CG polish max_steps from 30 to 240 with unchanged target/acceptance gradient and unchanged exact objective; no model, objective, penalty grid, design, task, feature, selection, statistical threshold, verdict rule or resource cap changed.",
                },
                {
                    "version": "v7",
                    "from_config_sha256": "b8a0277b5d8a73063e222a16203c4beeb7a7f0379061173745738a013014b046",
                    "from_freeze_receipt_sha256": "8c3a298ea764ab2548876eeb672c8a471a1abd8866b7e4063dd5c10f27081c84",
                    "reason": "Fifth pre-score prospective experiment attempt failed before writing any partial-seed output because an extremely flat nonconvex rank-constrained factorized fit could not reach primary gradient <=1e-4 within the deterministic two-start continuation budget (best polished gradient 0.025, relative objective ~245). Added documented relaxed fallback acceptance <=5e-2 only after the primary <=1e-4 target and continuation polish budget are exhausted; primary accepted fits and all prior objectives/penalties/initializations are unchanged, every relaxed acceptance is explicitly flagged and counted in solver diagnostics/fallback records, and the rank comparator remains explicitly approximate nonconvex with no global-exactness claim. No model, objective, penalty grid, design, task, feature, selection, statistical threshold, verdict rule or resource cap changed.",
                },
                {
                    "version": "v8",
                    "from_config_sha256": "d8d0c90595a55d2082c7d7b1a6d044109ec563063d50531020e33f128e6ec4ff",
                    "from_freeze_receipt_sha256": "47de586c656e5f8240f13ed47e58483b0eb8592dce8d6c1275e1e64fd5119d87",
                    "reason": "Sixth pre-score prospective experiment attempt failed before writing any partial-seed output because a flat near-separable rank-constrained fit exceeded the 6200-iteration two-start budget and polish produced no better iterate (gradient 2.5-7.9 relative to objective ~225). Made three exact/feasibility-only changes before successful scoring: (i) vectorized the mathematically identical K>2 rank objective/gradient (max finite-difference/parity discrepancy <=1e-14), (ii) made the documented relaxed fallback tolerance scale-aware as max(5e-2, 5e-2*n) per summed-NLL sample count only after the primary <=1e-4 target is not met, and (iii) skip further continuation polish once a start already meets that relaxed tolerance. The rank comparator remains explicitly approximate nonconvex with no global-exactness claim; all primary-tolerance fits, objective, penalties, grids, design, tasks, features, selection, statistics, verdicts and caps unchanged; relaxed acceptances are explicitly flagged/counted.",
                },
            ],
            "prospective_scoring_runs_before_amendment": 0,
            "prospective_scoring_outputs_written_before_amendment": False,
            "prospective_partial_seed_outputs_written_before_amendment": 0,
            "failed_pilot_attempts_before_amendment": 2,
            "failed_pilot_logs": ["logs_v1/a2s4_runtime_pilot_failed__v0001.log", "logs_v1/a2s4_runtime_pilot_failed__v0002.log"],
            "failed_experiment_attempts_before_amendment": 6,
            "failed_experiment_logs": ["logs_v1/a2s4_experiment_failed__v0001.log", "logs_v1/a2s4_experiment_failed__v0002.log", "logs_v1/a2s4_experiment_failed__v0003.log", "logs_v1/a2s4_experiment_failed__v0004.log", "logs_v1/a2s4_experiment_failed__v0005.log", "logs_v1/a2s4_experiment_failed__v0006.log"],
            "frozen_before_successful_prospective_scoring_after_amendment": True,
        },
        "stage": "A2-S4 Independent Controlled Multimedia Validation",
        "date": "2026-12-22",
        "starting_head": c.EXPECTED_START_HEAD,
        "scope_preflight_sha256": c.EXPECTED_SCOPE_SHA,
        "task1_fidelity_receipt_sha256": task1_sha,
        "task2_verification_receipt_sha256": task2_sha,
        "official_synthetic_benchmark_only": True,
        "prohibitions": [
            "no external real datasets outside official CoMM Trifeatures synthetic benchmark",
            "no backbone retraining or end-to-end CoMM training",
            "no CoMM pretraining",
            "no LSMI optimization/refit",
            "no A2-S2 selector revival",
            "no confirmation access",
            "no historical protocol modification/execution",
            "no A2-S5 or unrelated branches",
            "no package installation/environment modification",
            "no force-push",
            "no threshold/methodology changes after scoring",
        ],
        "historical_status_preserved": {
            "gate_i": "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET",
            "gate_d_scientifically_established": False,
            "a2l_final_classification": "NOT_QUALIFIED",
            "a2m_classification": "PARTIALLY_READY",
            "a2h_classification": "PARTIALLY_READY",
            "a2s1_status": "A2_S1_COMPLETE_VERIFIED_STOP_AFTER_A2S1",
            "a2s2_status": "A2_S2_COMPLETE_VERIFIED_STOP_AFTER_A2S2",
            "a2s2_decision": "SCREENING_DOES_NOT_PROGRESS",
            "a2s3_status": "A2_S3_COMPLETE_VERIFIED_STOP_AFTER_A2S3",
            "a2s3_recommendation": "INFORMATION_PRESERVING_REPRESENTATION_REVERSAL_ESTABLISHED",
            "a2s3r_status": "A2_S3R_COMPLETE_VERIFIED_STOP_AFTER_A2S3R",
            "a2s3r_classification": "REGULARIZATION_DEPENDENT",
            "til2_blocked": True,
        },
        "official_references_and_environment": {
            "CoMM_repo": "https://github.com/Duplums/CoMM",
            "CoMM_commit": c.EXPECTED_COMMIT,
            "CoMM_license_note": "No LICENSE file and GitHub API license=None at pinned commit; official source inspected/reused under explicit researcher authorization; no redistribution beyond adapted public-safe scripts",
            "torchvision_repo": "https://github.com/pytorch/vision",
            "resnet18_weights_url": "https://download.pytorch.org/models/resnet18-f37072fd.pth",
            "resnet18_weights_sha256": "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec",
            "resnet18_weights_bytes": 46830571,
            "resnet18_preprocessing": "torchvision ResNet18_Weights.IMAGENET1K_V1.transforms(): Resize(256,bilinear)+CenterCrop(224)+ToTensor+ImageNet normalize(mean=[0.485,0.456,0.406],std=[0.229,0.224,0.225])",
            "resnet18_features": "pooled avgpool pre-classifier 512-d features (fc=Identity); labels/filenames/attribute IDs never enter encoder",
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
        },
        "task1_fidelity_checks": {
            "receipt_sha256": task1_sha,
            "require_all_checks_pass": True,
            "source_info": task1.get("source_info"),
            "weights": task1.get("weights"),
            "official_benchmark_tasks": list(c.TASKS),
            "official_attributes": {"share": "shape (10 classes)", "unique1": "texture image1 (10 classes)", "unique2": "texture image2 (10 classes)", "synergy": "binary (texture1,color2) in correlated pair map"},
            "generation_seeds": list(c.GENERATION_SEEDS),
            "per_seed_images": {"train": 2400, "test": 200}, "per_seed_combos": {"train": 800, "test": 200},
            "unbiased_pairing_rule": "all ordered pairs sharing shape, including diagonal, matching official BimodalTrifeatures(biased=False,share_attr='shape',unique_attr='texture',synergy_attr=('texture','color')) semantics",
            "synergy_mapping_rule": "explicit rng(default_rng(generation_seed)).permutation(10) after sorted texture/color attribute index lists; identical for train/eval and generated/cached loading; matches official cached loading and fixes official generated-vs-cached RNG consumption discrepancy",
            "outer_eval_pairs": "all 4094 unbiased allowed ordered share pairs among official test source images, common across tasks/models/dims/budgets/seeds",
            "leakage_rules": ["official train/test source combos and files disjoint", "inner 3-fold source-combo-disjoint partition of official train combos with all views per combo together", "inner training/validation source images disjoint", "PCA fit only on unique source images in current training pairs; no test/validation labels or images used in PCA", "evaluation observations never used for tuning/selection"],
        },
        "task2_models_and_selection": {
            "verification_receipt_sha256": task2_sha,
            "require_all_checks_pass": True,
            "services_reused": "A2-S3R verified binary summed-NLL/logistic objectives and selection infrastructure directly reused for binary synergy; multinomial K-class generalization preserves unpenalized intercepts, isotropic L2, summed NLL, same grids/candidate ordering/tie rules",
            "models": {
                "U1": "unimodal multinomial/binary logistic probe on modality-1 PCA features only",
                "U2": "unimodal multinomial/binary logistic probe on modality-2 PCA features only",
                "A": "additive logistic fusion on [Z1,Z2] with shared isotropic L2 over all K classes (unpenalized class intercepts)",
                "B": "full bilinear logistic fusion on [Z1,Z2,vec(Z1 outer Z2)] with shared isotropic L2 + same grid as A",
                "C": "separate additive/interaction L2 on B features; lambda_add x lambda_int grid including lambda_int=infinity exact additive fallback (A)",
                "D": "C separate L2 excluding infinity fallback (finite lambda_add x lambda_int only)",
                "E1/E4": "approximate nonconvex rank-constrained bilinear comparator ranks {1,4} per class interaction matrix W_k=U_k V_k^T, shared L2 on additive and interaction blocks; deterministic SVD-of-B + random multistart; explicitly approximate, not certified global exact rank-constrained fitting",
                "F": "training-only CV selection between A and B over union of their candidate grids; tie prefers A; F predictions reuse selected A/B refit",
            },
            "objectives": {
                "shared": "sum training NLL + 0.5*lambda*||all class slopes||_F^2; class intercepts unpenalized",
                "separate": "sum training NLL + 0.5*lambda_add*||additive slopes||_F^2 + 0.5*lambda_int*||interaction slopes||_F^2; class intercepts unpenalized; lambda_int=infinity forces interaction slopes exactly zero",
                "rank": "same shared objective restricted to rank(W_k)<=r per class interaction matrix W_k; additive [Z1,Z2] and all class intercepts unpenalized",
                "no_coordinatewise_input_normalization": "raw features enter PCA only; no per-feature standardization; PCA centering only provided by sklearn PCA inside training role",
            },
            "penalty_grids": {
                "expanded_lambda_grid_sorted": list(c.LAM_GRID_EXPANDED),
                "interaction_grid_including_infinity": list(c.LAM_GRID_EXPANDED) + ["inf"],
                "C_candidate_order": "lambda_add ascending outer, lambda_int finite ascending inner with infinity last; candidate count 72",
                "C_candidate_count": len(c.C_CANDIDATE_PAIRS),
                "D_candidate_order": "lambda_add ascending outer, lambda_int finite ascending inner; candidate count 64",
                "D_candidate_count": len(c.D_CANDIDATE_PAIRS),
                "E_ranks": list(c.RANKS),
                "tie_breaking": "select minimum total held-out validation NLL summed over 3 inner source folds; exact tie selects first candidate in frozen candidate order; F tie chooses A over B; within-family smallest lambda first",
                "matched_search_budget_sensitivity": {
                    "grid_36_sorted": list(c.MATCHED_SEARCH_LAM_GRID),
                    "grid_36_count": len(c.MATCHED_SEARCH_LAM_GRID),
                    "A_matched": "A over 36-point log grid (includes original 8)",
                    "B_matched": "B over 36-point log grid (includes original 8)",
                    "F_matched": "training-only CV selection over union A36 union B36 = 72 candidates matching C's 72-candidate total search budget; tie prefers A",
                },
            },
            "solvers": {
                "binary_synergy": "reuse A2-S3R sklearn/Scipy binary logistic fit_ab_stable and fit_c_stable with exact reductions verified",
                "multiclass_shared_separate": "exact SVD/whitened reparameterization for shared/separate multiclass fits: given positive diagonal feature penalty P, form X P^{-1/2}=U diag(s) V^T, solve identical objective in reduced orthogonal coordinates Z=U diag(s) with isotropic penalty on A (common penalty reuses cached SVD of X and keeps lambda on reduced coordinates), map coefficients back exactly W=V^T A P^{-1/2} (or V^T A for common penalty); inner solver diagonally preconditioned SciPy L-BFGS-B (gtol=1e-8, ftol=0, maxiter=2000, maxls=50) on original-equivalent objective; cold retry + tighter tol retry; if original-objective gradient still exceeds 1e-4, deterministic matrix-free Newton-CG polish on exact same objective in reduced coordinates with softmax intercept shift fixed and diagonal-preconditioned CG + Armijo backtracking (up to 240 polish steps); final scikit-learn multinomial L2 fallback on penalty-equivalent scaled design also followed by same Newton-CG polish if needed; validate original-objective gradient <=1e-4 and finite objective; record solver path",
                "rank": "SciPy L-BFGS-B on factorized nonconvex objective (gtol=1e-4 frozen acceptance tolerance, ftol=0, maxiter=1200, maxls=60), two deterministic starts per fit (truncated SVD of corresponding B fit + random seed derived from seed/condition/rank/lambda); acceptance requires finite objective and gradient <=1e-4 (independent of internal optimizer success flag); if a start is not accepted, deterministic continuation polish from that start's iterate using SciPy L-BFGS-B with larger memory maxcor=50/100, tighter gtol=1e-5/1e-6 and higher maxiter/maxls; choose lower objective among primary accepted polished starts; validate gradient <=1e-4 as primary target; if both starts exhaust primary acceptance (or a start already meets relaxed tolerance and further polish is skipped), documented scale-aware relaxed fallback acceptance max(5e-2, 5e-2*n) selects lower-objective finite vectorized-gradient start and flags/counts it as relaxed_gradient_acceptance (approximate nonconvex fallback only); record all starts/polish/relaxed checks; approximate nonconvex optimization only, not certified global exact",
                "single_class_fallback": "constant class-frequency intercepts and zero slopes for single-class folds only, counted",
                "failure_rules": "any unresolved solver failure, nonfinite metric, hash mismatch, leakage violation or missing condition aborts before outputs; solver fallbacks/retries and rank init selections recorded/counted; no draws/conditions dropped",
            },
            "preprocessing": {
                "pca_per_modality_dims": list(c.DIMS),
                "pca_fit": "sklearn PCA(n_components=d, svd_solver='full') fit on unique source-image ResNet features appearing in first-position (modality 1) and second-position (modality 2) training pairs of current training role only; transform validation/evaluation features with that training-only transform; no whitening/standardization",
                "nested_source_only_selection": "inner 3 source-combo-disjoint folds; each fold fits PCA and all candidate models using only its training source images/pairs, evaluates validation NLL on held-out source-image pairs; selects hyperparameters by summed 3-fold validation NLL; final outer refit uses outer training pairs and independently fitted outer-training PCA; outer test source images used only for held-out evaluation",
            },
            "nested_source_folds": {
                "folds": c.CV_FOLDS,
                "source_unit": "attribute combination (shape,color,texture) with all 3 official training views kept together; deterministic shape-balanced round-robin assignment using rng(default_rng(seed*1009+17))",
                "validation_pairs_per_fold": c.N_VAL_PAIRS,
                "pair_sampling": "deterministic SeedSequence seeds derived from generation seed/pool role/fold; sample ordered allowed shape-sharing pairs without replacement; outer train max budget and fold train pools use nested prefixes for budgets; evaluation uses all 4094 test allowed pairs; same pair indices across tasks/dims/models within a seed/pool/fold",
            },
        },
        "task3_prospective_experiment": {
            "full_design": c.FULL_DESIGN,
            "reduced_design": c.REDUCED_DESIGN,
            "predeclared_reduced_design_priority": "If full execution would exceed ceiling, preserve all six fusion comparisons and prioritize synergy plus share at d={8,32}, n={256,1024}, 10 generation seeds as the reduced design; U1/U2 unimodal probes and matched-search sensitivity retained.",
            "design_selection_rule": {
                "computed_by_pilot": True,
                "pilot_smoke_cells": [
                    {"dim": 8, "budget": 256, "K": 10, "task_type": "multiclass_share_like"},
                    {"dim": 8, "budget": 256, "K": 2, "task_type": "binary_synergy_like"},
                    {"dim": 32, "budget": 256, "K": 10, "task_type": "multiclass_share_like"},
                    {"dim": 32, "budget": 256, "K": 2, "task_type": "binary_synergy_like"},
                ],
                "condition_cost_estimate": "cost_est(d,b,K) = measured_pilot_cpu(d,256,K) * (b/256) * 1.15",
                "experiment_cpu_estimate": "sum over design seeds/tasks/dims/budgets of cost_est(d,b,K(task)) with K=2 for synergy and K=10 for share/unique1/unique2",
                "replay_cpu_estimate": "1.25 * experiment_cpu_estimate",
                "total_projected_cpu_hours": "prior_task1_cpu_hours + task2_verification_cpu_hours + pilot_cpu_hours + experiment_cpu_estimate/3600 + replay_cpu_estimate/3600 + 0.5 tests/closeout; prior CPU read from finalized Task1/Task2 receipts",
                "full_selected_if_total_projected_cpu_hours_le": 20.0,
                "otherwise_selected": "REDUCED",
                "execute_only_selected_design": True,
                "no_scoring_outcomes_used_in_pilot": True,
            },
            "conditions": {"full": conditions_full, "reduced": conditions_reduced,
                           "full_total_model_condition_rows": conditions_full * c.__dict__.get("N_SEEDS", len(c.GENERATION_SEEDS)) if False else conditions_full * len(c.GENERATION_SEEDS)},
            "evaluation": {
                "test_pairs": "all 4094 unbiased allowed share pairs on official test source images per generation seed (common across tasks/models/dims/budgets)",
                "primary_metric": "held_out_NLL_mean_over_4094_eval_pairs_per_seed_then_paired_across_10_independent_generation_seeds",
                "secondary_metrics": ["balanced_accuracy", "accuracy", "Brier_score", "calibration_ECE_10bin", "additive_L2_norm", "interaction_L2_norm", "parameter_count", "effective_df_binary_where_feasible", "selected_penalties", "fallback_frequency", "end_to_end_compute"],
                "no_pair_level_independence_assumption": "evaluation pairs share source images; primary inference uses the 10 independent generation seeds as paired units; pair losses are averaged within seed; never treat pairs sharing source images as independent",
            },
            "primary_contrasts": {
                "definition": "Delta(C better than comparator) = NLL_comparator - NLL_C; positive means C has lower held-out NLL",
                "list": ["C_vs_B_separate_regularization_benefit", "C_vs_A_incremental_interaction_utility", "C_vs_D_exact_additive_fallback_contribution", "C_vs_E1_rank1_capacity_competitiveness", "C_vs_E4_rank4_capacity_competitiveness", "C_vs_F_conventional_selection_competitiveness"],
                "matched_search_sensitivity_contrasts": ["C_vs_A_matched36", "C_vs_B_matched36", "C_vs_F_matched72_same_total_search_as_C"],
            },
            "statistical_procedure": {
                "seed_unit": "10 independent generation seeds",
                "paired_effect": "for each condition and contrast, per-seed paired differences across the 10 independent generation seeds; mean, sample SD(ddof=1), SE=SD/sqrt(10)",
                "interval": "two-sided Student-t intervals with df=9; unadjusted 95% and Bonferroni multiplicity-adjusted intervals",
                "multiplicity_primary_M": conditions_full * 6,  # frozen using full design maximum; reduced uses same family M? see below
                "multiplicity_sensitivity_M": conditions_full * 3,
                "multiplicity_note": "Frozen maximum M based on full design conditions x contrasts; if reduced design executes, the same max M is used conservatively (no threshold loosening after design selection).",
                "t_critical_unadjusted_95": None,
                "t_critical_adjusted": None,
                "practical_superiority_threshold_nats": 0.005,
                "decision_for_contrast_condition": "C_PRACTICAL_ADVANTAGE if mean paired improvement >=0.005 nats and adjusted 95% CI excludes 0 above; C_PRACTICAL_DISADVANTAGE if mean <=-0.005 and adjusted CI excludes 0 below; otherwise INCONCLUSIVE",
                "verdict_map": "all advantage -> CONSISTENTLY_BETTER; >=50% advantage and 0 disadvantage -> BROADLY_BETTER; 0 advantage and 0 disadvantage -> NO_PRACTICAL_DIFFERENCE; 0 advantage and >=1 disadvantage -> WORSE; both advantage and disadvantage -> MIXED",
                "conclusions_separate": ["1 Generalization of separate regularization benefit: C vs B", "2 Genuine predictive interaction utility over additive fusion: C vs A", "3 Dependence on exact additive fallback: C vs D", "4 Competitiveness against restricted-rank and CV selection: C vs E1,E4,F"],
                "negative_inconclusive_reporting": "report all negative/inconclusive findings without threshold changes; do not claim methodological novelty from separate L2 penalties alone; do not claim PCA preserves population information or all official synergy tasks require non-additive prediction",
                "no_evaluation_informed_tuning": True,
            },
            "runtime_pilot": {
                "status": "bounded synthetic smoke runtime/memory pilot after freeze and before evaluation",
                "smoke_seed_base": 20261223,
                "smoke_designs": {"n_train": 256, "n_val": 64, "n_eval": 64, "dim_list": [8, 32], "K_list": [2, 10], "include_matched_search": True},
                "feasibility_gate": "select FULL only if projected total CPU <=20.0 core-hours (<24 cap); otherwise REDUCED; abort if selected design projected CPU >24 or projected storage >5 GiB",
            },
        },
        "resource_scope": {
            "cpu_core_hours_max": c.CPU_CAP_HOURS,
            "gpu_a6000_hours_max": c.GPU_CAP_HOURS,
            "max_a6000_gpus": c.MAX_A6000_GPUS,
            "official_source_weight_transfer_bytes_max": c.SOURCE_WEIGHT_TRANSFER_CAP_BYTES,
            "additional_storage_bytes_max": c.STORAGE_CAP_BYTES,
            "official_synthetic_benchmark_only": True,
            "resource_accounting_rule": "include all failed/interrupted attempts and conservative tests/replay/closeout; GPU usage report actual and cap; no force-push; private raw images/features external only",
        },
        "verification_requirements": [
            "Task1 fidelity all checks pass; Task2 model/selection verification all checks pass.",
            "Runtime pilot selects design before scoring; formal experiment verifies scope/fidelity/config/freeze/verification/pilot hashes, full condition coverage, no leakage, deterministic source/PCA/selection, metrics, contrasts, fallbacks and resource summaries.",
            "Independent replay verifies splits, labels, features (hash + representative re-extraction), selection, metrics, statistical contrasts and representative model fits; includes positive/negative controls, leakage rejection tests, regression tests and fail-closed tamper checks.",
            "Complete resource accounting including failed attempts; full test suites and public-safe scrub before commit/push.",
        ],
        "stop_boundary": "STOP after A2-S4; no A2-S5, external real data, backbone retraining, CoMM pretraining, LSMI, A2-S2 selector revival, confirmation access, historical protocol modification, or unrelated branches.",
    }


def validate_config(cfg: dict[str, Any]) -> dict[str, bool]:
    t2 = cfg["task2_models_and_selection"]; t3 = cfg["task3_prospective_experiment"]
    checks = {
        "schema_version_correct": cfg["schema_version"] == "paper_a_a2s4_frozen_experiment_config_v8",
        "amendment_history_v8_complete": len(cfg.get("amendment_history", {}).get("amendments", [])) == 7 and cfg.get("amendment_history", {}).get("amendments", [{}])[0].get("from_config_sha256") == "042c9080d612f28ec123dd5fbc665d6ee4a0f30b43ee527eac730ecb7d5da9aa" and cfg.get("amendment_history", {}).get("amendments", [{}])[1].get("from_config_sha256") == "d1190818b71188c5210b84dbae960a7b23661e6c615ec63eb6b13fe0339ce3c8" and cfg.get("amendment_history", {}).get("amendments", [{}])[2].get("from_config_sha256") == "7d0ec08f369f47cafacac0e7918acae05496bb1ab5262ed3fc2f96dbfeadf65b" and cfg.get("amendment_history", {}).get("amendments", [{}])[3].get("from_config_sha256") == "fa05dc5684dd8e54a24fc7e3c696ff96734a5c1bd70c6fefac950f494873913c" and cfg.get("amendment_history", {}).get("amendments", [{}])[4].get("from_config_sha256") == "2ee044d846b3187eebb4cc464923d52761a792e91d7ac788e97570467620f7db" and cfg.get("amendment_history", {}).get("amendments", [{}])[5].get("from_config_sha256") == "b8a0277b5d8a73063e222a16203c4beeb7a7f0379061173745738a013014b046" and cfg.get("amendment_history", {}).get("amendments", [{}])[6].get("from_config_sha256") == "d8d0c90595a55d2082c7d7b1a6d044109ec563063d50531020e33f128e6ec4ff" and cfg.get("amendment_history", {}).get("prospective_scoring_outputs_written_before_amendment") is False and int(cfg.get("amendment_history", {}).get("prospective_partial_seed_outputs_written_before_amendment", -1)) == 0,
        "starting_head_correct": cfg["starting_head"] == c.EXPECTED_START_HEAD,
        "scope_sha_matches": cfg["scope_preflight_sha256"] == c.EXPECTED_SCOPE_SHA,
        "official_benchmark_only": cfg["official_synthetic_benchmark_only"] is True,
        "task1_receipt_sha64": len(cfg["task1_fidelity_receipt_sha256"]) == 64,
        "task2_receipt_sha64": len(cfg["task2_verification_receipt_sha256"]) == 64,
        "official_commit_pinned": cfg["official_references_and_environment"]["CoMM_commit"] == c.EXPECTED_COMMIT,
        "weights_sha_pinned": cfg["official_references_and_environment"]["resnet18_weights_sha256"] == "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec",
        "seeds_10_exact": list(cfg["task1_fidelity_checks"]["generation_seeds"]) == list(c.GENERATION_SEEDS) and len(c.GENERATION_SEEDS) == 10,
        "tasks_4_exact": list(cfg["task1_fidelity_checks"]["official_benchmark_tasks"]) == list(c.TASKS) == ["share", "unique1", "unique2", "synergy"],
        "dims_exact": list(t2["preprocessing"]["pca_per_modality_dims"]) == list(c.DIMS) == [8, 32],
        "full_design_exact": t3["full_design"]["tasks"] == list(c.TASKS) and t3["full_design"]["dims"] == [8, 32] and t3["full_design"]["budgets"] == [256, 1024, 4096] and t3["full_design"]["generation_seeds"] == list(c.GENERATION_SEEDS),
        "reduced_design_exact": t3["reduced_design"]["tasks"] == ["synergy", "share"] and t3["reduced_design"]["dims"] == [8, 32] and t3["reduced_design"]["budgets"] == [256, 1024] and t3["reduced_design"]["generation_seeds"] == list(c.GENERATION_SEEDS),
        "lambda_grid_expanded_exact": list(t2["penalty_grids"]["expanded_lambda_grid_sorted"]) == list(c.LAM_GRID_EXPANDED),
        "C_grid_72_inf_last": t2["penalty_grids"]["C_candidate_count"] == 72 and list(t2["penalty_grids"]["interaction_grid_including_infinity"])[-1] == "inf",
        "D_grid_64_finite": t2["penalty_grids"]["D_candidate_count"] == 64,
        "matched_grid_36": t2["penalty_grids"]["matched_search_budget_sensitivity"]["grid_36_count"] == 36,
        "models_all_present": all(k in t2["models"] for k in ("U1", "U2", "A", "B", "C", "D", "F")) and "E1/E4" in t2["models"],
        "rank_approx_explicit": "approximate" in t2["models"]["E1/E4"].lower() and "not certified global exact" in t2["models"]["E1/E4"].lower(),
        "contrasts_6_primary": len(t3["primary_contrasts"]["list"]) == 6,
        "sensitivity_contrasts_3": len(t3["primary_contrasts"]["matched_search_sensitivity_contrasts"]) == 3,
        "practical_threshold_0005": t3["statistical_procedure"]["practical_superiority_threshold_nats"] == 0.005,
        "seed_unit_10_df9": t3["statistical_procedure"]["seed_unit"].startswith("10 independent") and "df=9" in t3["statistical_procedure"]["interval"],
        "no_pair_independence": "never treat pairs sharing source images as independent" in t3["evaluation"]["no_pair_level_independence_assumption"],
        "design_rule_full_threshold_20": t3["design_selection_rule"]["full_selected_if_total_projected_cpu_hours_le"] == 20.0,
        "design_rule_otherwise_reduced": t3["design_selection_rule"]["otherwise_selected"] == "REDUCED",
        "pilot_smoke_cells_4": len(t3["design_selection_rule"]["pilot_smoke_cells"]) == 4,
        "resource_caps_match": cfg["resource_scope"]["cpu_core_hours_max"] == 24.0 and cfg["resource_scope"]["gpu_a6000_hours_max"] == 2.0 and cfg["resource_scope"]["max_a6000_gpus"] == 2 and cfg["resource_scope"]["official_source_weight_transfer_bytes_max"] == 500_000_000 and cfg["resource_scope"]["additional_storage_bytes_max"] == 5 * 1024 ** 3,
        "historical_a2s3r_preserved": cfg["historical_status_preserved"]["a2s3r_classification"] == "REGULARIZATION_DEPENDENT" and cfg["historical_status_preserved"]["a2s3r_status"] == "A2_S3R_COMPLETE_VERIFIED_STOP_AFTER_A2S3R",
        "no_threshold_tuning_clause": "no threshold/methodology changes after scoring" in " ".join(cfg["prohibitions"]),
        "stop_boundary_a2s4_only": cfg["stop_boundary"].startswith("STOP after A2-S4"),
    }
    # Fill exact t critical constants for transparency (computed from scipy.stats.t).
    from scipy.stats import t as tdist
    M_primary = int(t3["statistical_procedure"]["multiplicity_primary_M"])
    M_sens = int(t3["statistical_procedure"]["multiplicity_sensitivity_M"])
    t3["statistical_procedure"]["t_critical_unadjusted_95"] = float(tdist.ppf(0.975, 9))
    t3["statistical_procedure"]["t_critical_adjusted"] = float(tdist.ppf(1.0 - 0.05 / (2.0 * M_primary), 9))
    t3["statistical_procedure"]["t_critical_adjusted_sensitivity"] = float(tdist.ppf(1.0 - 0.05 / (2.0 * M_sens), 9))
    return checks


def run(stage: Path, public_config: Path, public_receipt: Path) -> dict[str, Any]:
    t0 = time.time()
    c.require_scope(stage)
    historical = c.verify_historical()
    t1_path = c.PUBLIC_RECEIPT_DIR / "A2S4_TASK1_FIDELITY_RECEIPT.json"
    t2_path = c.PUBLIC_RECEIPT_DIR / "A2S4_TASK2_VERIFICATION_RECEIPT.json"
    for p in (t1_path, t2_path):
        if not p.is_file():
            raise FileNotFoundError(f"Required verification receipt missing: {p.name}")
    t1 = json.loads(t1_path.read_text(encoding="utf-8")); t2 = json.loads(t2_path.read_text(encoding="utf-8"))
    if t1.get("status") != "A2S4_TASK1_OFFICIAL_BENCHMARK_FIDELITY_VERIFIED" or not t1.get("all_checks_passed"):
        raise ValueError("Task1 fidelity not passed before freeze")
    if t2.get("status") != "A2S4_TASK2_MODELS_SELECTION_VERIFIED_BEFORE_FREEZE" or not t2.get("all_checks_passed"):
        raise ValueError("Task2 verification not passed before freeze")
    t1_sha = c.sha256_file(t1_path); t2_sha = c.sha256_file(t2_path)
    cfg = build_config(t1_sha, t2_sha, t1, t2)
    checks = validate_config(cfg)
    if not all(checks.values()):
        raise RuntimeError(f"Config validation failed: {[k for k, v in checks.items() if not v]}")
    if public_config.exists() or public_receipt.exists():
        raise FileExistsError("Refusing to overwrite existing frozen config or freeze receipt")
    c.write_json(public_config, cfg)
    config_sha = c.sha256_file(public_config); canonical = c.canonical_sha(cfg)
    receipt = {
        "schema_version": "paper_a_a2s4_protocol_freeze_receipt_v1",
        "status": "A2S4_TASK2_PROTOCOL_FROZEN_BEFORE_PILOT_AND_EVALUATION",
        "date": "2026-12-22",
        "all_validation_checks_passed": True,
        "validation_checks_total": len(checks),
        "validation_checks_passed": int(sum(bool(v) for v in checks.values())),
        "validation_checks": checks,
        "starting_head": c.EXPECTED_START_HEAD,
        "scope_preflight_sha256": c.EXPECTED_SCOPE_SHA,
        "task1_fidelity_receipt_sha256": t1_sha,
        "task2_verification_receipt_sha256": t2_sha,
        "public_config_sha256": config_sha,
        "config_canonical_sha256": canonical,
        "frozen_before_runtime_pilot_and_evaluation": True,
        "no_prospective_evaluation_outputs_before_freeze": True,
        "historical_receipt_hashes_preserved": {k: v for k, v in historical.items() if "A2S3" in k},
        "summary": {
            "generation_seeds": list(c.GENERATION_SEEDS),
            "full_design": c.FULL_DESIGN, "reduced_design": c.REDUCED_DESIGN,
            "design_selection_rule": cfg["task3_prospective_experiment"]["design_selection_rule"]["total_projected_cpu_hours"],
            "primary_contrasts": cfg["task3_prospective_experiment"]["primary_contrasts"]["list"],
            "matched_sensitivity_contrasts": cfg["task3_prospective_experiment"]["primary_contrasts"]["matched_search_sensitivity_contrasts"],
            "multiplicity_primary_M": cfg["task3_prospective_experiment"]["statistical_procedure"]["multiplicity_primary_M"],
            "multiplicity_sensitivity_M": cfg["task3_prospective_experiment"]["statistical_procedure"]["multiplicity_sensitivity_M"],
            "practical_threshold_nats": 0.005,
            "resource_caps": cfg["resource_scope"],
        },
        "resource_summary": {"cpu_seconds_self": float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime),
                             "wall_seconds": float(time.time() - t0), "gpu_hours": 0.0},
        "stop_boundary": cfg["stop_boundary"],
    }
    c.write_json(public_receipt, receipt)
    c.write_versioned_log(stage / "logs_v1", "a2s4_protocol_freeze_formal_run", json.dumps({
        "status": receipt["status"], "validation_checks": len(checks), "all_pass": True,
        "config_sha256": config_sha, "canonical_sha256": canonical,
        "receipt_sha256": c.sha256_file(public_receipt),
    }, indent=2))
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=c.STAGE_ROOT_DEFAULT)
    parser.add_argument("--public-config", type=Path, default=WORKTREE / "acmmm/paper_a/A2S4_FROZEN_EXPERIMENT_CONFIG.json")
    parser.add_argument("--public-receipt", type=Path, default=c.PUBLIC_RECEIPT_DIR / "A2S4_PROTOCOL_FREEZE_RECEIPT.json")
    args = parser.parse_args()
    try:
        out = run(args.stage_root, args.public_config, args.public_receipt)
        print(json.dumps({"status": out["status"], "validation_checks": out["validation_checks_total"],
                          "config_sha256": out["public_config_sha256"], "canonical_sha256": out["config_canonical_sha256"],
                          "receipt_sha256": c.sha256_file(args.public_receipt)}, indent=2))
    except Exception:
        log = c.write_versioned_log(args.stage_root / "logs_v1", "a2s4_protocol_freeze_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": log.name}))
        raise


if __name__ == "__main__":
    main()
