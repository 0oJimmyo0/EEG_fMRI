"""A2-S3R Task 2 pre-score protocol freeze.

Produces the frozen configuration and freeze receipt for stronger shared
regularization (expanded A vs B), separate interaction-capacity control (A
vs C), paired original A2-S3 tuning reference on fresh draws, uncertainty,
multiplicity, tie-breaking, classification rules, runtime pilot and resource
projections. Built after Task 1 verification and before runtime pilot and any
prospective scoring. Synthetic-only.
"""

from __future__ import annotations

import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import platform
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import scipy
import sklearn
from scipy.stats import norm

WORKTREE = Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2s3r_common as r  # noqa: E402

ROTATION_SUBSET = [
    {"distribution": "A2S1_P_primary", "n": 64, "d": 32},
    {"distribution": "A2S1_Q_primary", "n": 256, "d": 8},
    {"distribution": "IND_rho0_beta1_gamma0", "n": 256, "d": 4},
    {"distribution": "IND_rho0_beta1_gamma0.5", "n": 1024, "d": 16},
    {"distribution": "IND_rho0_beta1_gamma1", "n": 256, "d": 32},
]
MULTIPLICITY_PRIMARY_COMPARISONS = 75 + 36


def build_config(task1_receipt_sha: str) -> dict[str, Any]:
    z_multi = float(norm.ppf(1.0 - 0.05 / (2.0 * MULTIPLICITY_PRIMARY_COMPARISONS)))
    return {
        "schema_version": "paper_a_a2s3r_frozen_experiment_config_v3",
        "stage": "A2-S3R Regularization and Interaction-Capacity Robustness",
        "date": "2026-12-21",
        "starting_head": r.EXPECTED_START_HEAD,
        "scope_preflight_sha256": r.EXPECTED_SCOPE_SHA,
        "task1_verification_receipt_sha256": task1_receipt_sha,
        "synthetic_only": True,
        "prohibitions": [
            "no real datasets/participants/benchmark payloads",
            "no new checkpoints/backbone training",
            "no new package installation/environment modification",
            "no LSMI optimization/refit",
            "no confirmation access",
            "no selector development or revival of A2-S2 heuristic",
            "no A2-S4 or unrelated branches",
            "no historical protocol modification/execution",
            "no GPU work",
            "no post-scoring threshold changes",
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
            "a2s3_fixed_conclusion": "OPPOSITE_SIGNIFICANT_REVERSAL_ESTABLISHED_WITH_PRACTICAL_ADVANTAGES",
            "a2s3_tuned_conclusion": "REVERSAL_SURVIVES_TUNED_REGULARIZATION",
            "til2_blocked": True,
        },
        "official_references_and_environment": {
            "scipy_reference": "https://github.com/scipy/scipy",
            "scipy_docs": "https://docs.scipy.org/doc/scipy-1.17.0/reference/optimize.minimize-lbfgsb.html",
            "scipy_version": str(scipy.__version__),
            "sklearn_reference": "https://github.com/scikit-learn/scikit-learn",
            "sklearn_docs": "https://scikit-learn.org/1.8/modules/generated/sklearn.linear_model.LogisticRegression.html",
            "sklearn_version": str(sklearn.__version__),
            "numpy_version": str(np.__version__),
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "thread_policy": "single-thread BLAS/OpenMP/MKL/NUMEXPR=1 for deterministic CPU accounting",
            "source_notes": [
                "SciPy minimize(method='L-BFGS-B', jac=True, options gtol/ftol/maxiter/maxls) objective+gradient API verified from official SciPy 1.17.0 docs and installed source.",
                "scikit-learn LogisticRegression C=1/lambda, solver='lbfgs', fit_intercept=True, tol/max_iter/random_state API verified from official 1.8 docs and installed source; A2-S3 mean-NLL equivalence reused.",
                "A2-S3 historical environment versions in its frozen config are preserved unchanged; A2-S3R records actual runtime versions above.",
            ],
            "historical_a2s3_config_sha256": "8a6ebccf57ba865ea5a2f96074d900ccd07867fc363ffe68e44f1e21e3353248",
        },
        "task1_learners_and_controls": {
            "reuse_verified_generators_and_designs": "A2-S3 base distributions, Q/P and independent generators, nested Gaussian nuisance construction, feature coding, summed NLL and evaluation loss reused unchanged.",
            "models": {
                "A_additive": {
                    "features": "intercept unpenalized plus slopes [Z1,Z2] (length 2d)",
                    "objective": "J_A = summed training NLL + (lambda/2)||w_add||_2^2",
                },
                "B_bilinear_shared": {
                    "features": "intercept unpenalized plus slopes [Z1,Z2,vec(Z1 outer Z2)] row-major cross terms (length 2d+d^2)",
                    "objective": "J_B = summed training NLL + (lambda/2)(||w_add||_2^2 + ||W_int||_F^2)",
                },
                "C_bilinear_separate": {
                    "features": "same as B; blocks additive=[Z1,Z2] length 2d and interaction=vec(Z1 outer Z2) length d^2",
                    "objective": "J_C = summed training NLL + (lambda_add/2)||w_add||_2^2 + (lambda_int/2)||W_int||_F^2",
                    "additive_fallback": "lambda_int=+infinity forces W_int=0 exactly and fits additive objective with lambda_add (exact A learner fallback)",
                },
                "common": "summed NLL, unpenalized intercept, frozen feature coding, no coordinate-wise normalization/preprocessing of inputs",
                "parameter_counts": "A total 1+2d; B/C total 1+2d+d^2=(d+1)^2",
            },
            "penalty_grids": {
                "expanded_lambda_grid_sorted": list(r.LAM_GRID_EXPANDED),
                "reference_a2s3_lambda_grid_sorted": list(r.LAM_GRID_REFERENCE),
                "c_lambda_add_grid_sorted": list(r.LAM_GRID_EXPANDED),
                "c_lambda_int_grid_sorted_finite_then_infinity": list(r.LAM_GRID_EXPANDED) + ["inf"],
                "c_candidate_order": "lambda_add ascending outer; lambda_int ascending finite inner with infinity last",
                "c_candidate_count": len(r.C_CANDIDATE_PAIRS),
                "tie_breaking": "select minimum total held-out CV NLL; exact tie selects first candidate in frozen sorted order (A/B smallest lambda; C smallest lambda_add then smallest finite lambda_int before infinity)",
            },
            "solvers": {
                "A_B_primary": "sklearn LogisticRegression(penalty='l2', C=1/lambda, solver='lbfgs', fit_intercept=True, tol=1e-10, max_iter=5000, random_state=0) on summed objective equivalent to (1/(lambda*n)) J",
                "A_B_fallback": "if ConvergenceWarning or nonfinite or summed-gradient infinity-norm > 1e-4, refit same objective with frozen SciPy L-BFGS-B from zero: method='L-BFGS-B', jac=True, gtol=1e-11, ftol=0.0 (gtol-only termination), maxiter=5000, maxls=100; if that result is not valid (nonfinite or summed grad_inf>1e-4), run deterministic Newton/IRLS polish on the same exact objective from the fallback solution until grad_inf<=1e-8; validate final finite success and grad_inf<=1e-4; record every occurrence including polish iterations",
                "C_primary": "direct SciPy L-BFGS-B on exact penalty-equivalent scalar reparameterization u_add=w_add, w_int=scale*u_int, scale=sqrt(lambda_add/lambda_int), objective sum NLL + (lambda_add/2)(||u_add||^2+||u_int||^2), analytic gradient, same gtol=1e-11, ftol=0.0 (gtol-only termination), maxiter=5000, maxls=100; recovered original coefficients and validation use exact separate-penalty objective/gradient; input features are not copied/normalized; this is a scalar solver preconditioner only",
                "C_lambda_int_inf": "exact additive fallback through frozen A learner fitter (no interaction parameters; W_int exactly zero)",
                "C_failures": "warm-start failure retries cold init; if cold SciPy fails, exact penalty-equivalent transformed-design sklearn LogisticRegression fallback with solver='newton-cholesky' then solver='lbfgs', tol=1e-12, max_iter=500; validate original objective/gradient; record every retry/fallback; abort if unresolved",
                "gradient_valid_tolerance_inf_norm": r.GRAD_VALID_TOL,
                "single_class_allowed_fallback": "for single-class training/fold subset only: intercept=log((n1+1)/(n0+1)), slopes=0, converged=True recorded fallback; count by stage/family",
                "caching": "within each draw A/B CV fold fits computed once and reused exactly for original-grid reference selection and for C lambda_int=inf (A) / lambda_int=lambda_add (B) candidate CV NLL; diagonal/infinity identities verified in Task 1",
                "warm_starts": "C off-diagonal finite penalty pairs use snake traversal per fold from strong to weak penalties with adjacent factor<=10 moves; warm-vs-cold equivalence verified in Task 1 (objective<=1e-7, param<=1e-4, risk<=1e-5); cold retry on failure",
            },
            "effective_degrees_of_freedom": "trace(G (G+Lambda)^-1) with G=X_d^T W X_d, W=diag(p_i(1-p_i)), unpenalized intercept, Lambda penalty diagonal matching fitted model; C infinity uses additive design with additive penalty; computed on fitted selected full-training models",
            "coefficient_norms": "report L2 norms of additive block [w1,w2] and interaction block vec(W) separately for selected models A/B/C",
            "verification_evidence": "Task 1 verification receipt all checks must pass before freeze; independent replay re-verifies selected models and reduction identities",
        },
        "task2_prospective_experiment": {
            "distributions": list(r.DIST_NAMES),
            "interaction_generating_distributions": list(r.INTERACTION_GENERATING),
            "additive_control_distributions": list(r.ADDITIVE_CONTROLS),
            "n_sizes": list(r.N_SIZES),
            "dimensions": list(r.DIMS),
            "replicates_per_distribution_dimension_n": r.REPS,
            "total_scored_draws": 3750,
            "paired_nested_design": "For each (dist,n,rep) one base sample (X1,X2,Y) and nested Gaussian nuisance matrix (31 coords/modality) generated once from fresh data seed; all d use same rows/labels and prefix eps[:,:d-1]; independent common 8192 evaluation sample shared across d/models/regimes within draw.",
            "seeds": {
                "data_seed_base": r.DATA_SEED_BASE,
                "eval_seed_base": r.EVAL_SEED_BASE,
                "fold_seed_base": r.FOLD_SEED_BASE,
                "rotation_seed_base": r.ROTATION_SEED_BASE,
                "pilot_seed_base": r.PILOT_SEED_BASE,
                "verification_seed_base": r.VERIFY_SEED_BASE,
                "base_cell_offset_formula": "offset(dist_idx,n_idx,rep_idx)=100000*dist_idx+1000*n_idx+rep_idx; seed=base+offset; all fresh and disjoint from A2-S1/S2/S3 seed ranges",
                "training_sampling": "same verified A2-S3 generator: rng.choice(8,size=n,p=P.reshape(-1)), decode x1_bit=idx//4,x2_bit=(idx//2)%2,y=idx%2, x_i=2bit-1; eps1=standard_normal((n,31)), eps2=standard_normal((n,31))",
                "evaluation_sampling": "same generator with independent EVAL seed and n=8192",
                "fold_sampling": "same stratified 3-fold assignment: per class permute indices, fold_id=rank mod 3; identical folds across all candidates/families/dimensions within base cell",
                "rotation_matrices": "deterministic QR orthogonal Q1,Q2 per d from ROTATION_SEED_BASE+100*d and +1",
            },
            "evaluation": {
                "n_eval_per_draw": r.N_EVAL,
                "common_mc_observations": "8192 independent observations per draw, common across all models/regimes/dimensions; never used for fitting/tuning/selection",
                "loss": "per-observation Bernoulli NLL logaddexp(0,eta)-y*eta",
                "comparison_definitions": {
                    "primary_expanded_A_vs_B": "D_AB = R_A_expanded - R_B_expanded; positive favors bilinear B, negative favors additive A",
                    "secondary_A_vs_C": "D_AC = R_A_expanded - R_C_separate; positive favors C bilinear, negative favors additive A (possible selection-induced excess risk because C contains A and B)",
                    "reference_original_A2S3_A_vs_B": "D_ref = R_A_reference - R_B_reference on same fresh draws using original A2S3 grid {0.1,1,10,100} selected by identical folds/criterion",
                },
            },
            "tuning": {
                "training_only": True,
                "folds": 3,
                "criterion": "fit on 2 folds, sum held-out NLL over all training observations for each candidate; minimize total CV NLL; exact tie by frozen order",
                "primary_expanded_A": "tune lambda over expanded grid for A",
                "primary_expanded_B": "tune lambda over expanded grid for B independently",
                "secondary_C": "tune (lambda_add, lambda_int) over 8 x (8 finite + infinity) candidates independently for C using identical folds and candidate order",
                "reference_A2S3": "A and B tuned over reference grid {0.1,1,10,100} using exact cached subset of expanded CV NLL arrays with identical folds on same fresh draws",
                "refit": "refit selected penalty/penalty pair on all training observations for each family; C selected finite uses C solver, C selected infinity uses exact additive fallback",
            },
            "statistical_procedure": {
                "replicates": r.REPS,
                "condition": "(distribution,n,d); 50 independent paired training draws each with independent 8192 evaluation sample",
                "point_estimate": "mean over 50 draws of paired evaluation-sample mean loss difference",
                "uncertainty_total": "for contrast per draw D_i with within-draw eval variance v_i (ddof=1): eval_var_component=mean_i(v_i)/(50*8192); across_var=sample_var_i(D_i,ddof=1)/50; train_var_component=max(across_var-eval_var_component,0); SE_total=sqrt(train_var+eval_var); report SE_eval and SE_train separately; same formula for marginal risks and reversal contrasts D_high-D_low using paired per-evaluation-observation contrasts across dimensions",
                "multiplicity_families": "separate primary (expanded A vs B), secondary (A vs C), and reference (original A2S3 A vs B) families each with M=111 comparisons: 75 distribution x n x d level fusion advantages plus 36 reversal contrasts (3 interaction distributions x 3 n x 4 high d vs d=1)",
                "multiplicity_M": MULTIPLICITY_PRIMARY_COMPARISONS,
                "z_multiplicity_adjusted": z_multi,
                "z_unadjusted_95": float(norm.ppf(0.975)),
                "multiplicity_rule": "two-sided Bonferroni simultaneous 95% intervals z=norm.ppf(1-0.05/(2*111)); unadjusted intervals descriptive only",
                "significance_and_practical_threshold": "significant directional advantage requires multiplicity-adjusted 95% CI excluding zero; practical threshold requires both directional absolute advantages >=0.005 nats",
                "no_evaluation_informed_tuning_or_condition_selection": True,
                "no_generalization_claim": "CIs quantify training-draw and evaluation MC uncertainty for frozen synthetic conditions only; report all nulls/controls/failures",
            },
            "reversal_qualification_criterion": {
                "definition": "For a comparison family (primary, secondary, or reference): at least two distinct interaction-generating distributions each have at least one pair (same n in {64,256,1024}, d_high in {4,8,16,32} vs d=1) with: advantages D(d=1) and D(d_high) opposite signs; both family multiplicity-adjusted 95% CIs exclude zero; reversal contrast D(d_high)-D(d=1) adjusted 95% CI excludes zero in direction of reversal; and both |advantages| >=0.005 nats.",
                "thresholds_frozen_unchanged_from_a2s3": True,
            },
            "classification_rules_fixed_before_outcomes": {
                "independent_flags": {
                    "P": "expanded-grid A vs expanded-grid B reversal criterion met",
                    "S": "expanded-grid A vs separately regularized C reversal criterion met",
                    "R": "original A2S3-grid A vs B reversal criterion met on these fresh paired draws",
                },
                "independent_comparison_labels": {
                    "primary_expanded_shared": "ROBUST_TO_EXPANDED_SHARED_REGULARIZATION if P else NOT_ROBUST_TO_EXPANDED_SHARED_REGULARIZATION",
                    "secondary_separate": "ROBUST_TO_SEPARATE_REGULARIZATION if S else NOT_ROBUST_TO_SEPARATE_REGULARIZATION",
                },
                "overall_classification": [
                    "if P and S: ROBUST_TO_SEPARATE_REGULARIZATION",
                    "elif P and not S: REGULARIZATION_DEPENDENT",
                    "elif (not P) and S: INCONCLUSIVE",
                    "elif (not P) and (not S) and R: REGULARIZATION_DEPENDENT",
                    "else: INCONCLUSIVE",
                ],
                "selection_induced_excess_risk_note": "C contains A (lambda_int=infinity) and B (equal penalties); report per-condition R_C vs R_A and selected penalties; negative D_AC (C worse than A) is selection-induced excess risk, not failure of C implementation; disappearance of reversal because C selects additive/shrunk interactions at high d is separate interaction shrinkage. Never treat disappearance as implementation failure.",
                "residual_boundary_truncation_reporting": "report selected penalty boundary frequencies at min/max for A/B/C and reference, infinity/diagonal C selection frequencies, and per-dimension/n/distribution boundary patterns; do not alter decision thresholds for boundary reasons",
                "no_threshold_changes_after_scoring": True,
            },
            "rotation_invariance_subset": {
                "cells": ROTATION_SUBSET,
                "draws": "all 50 paired draws per frozen cell",
                "comparisons": "fit original and rotated training data with identical frozen pipeline for A/B/C tuned; evaluate on correspondingly rotated evaluation sample; separate penalties preserve additive and interaction L2 norms",
                "tolerances": "selected lambda/pair exact match; max abs eta diff <=1e-4; coefficient norm diff <=1e-4; additive norm diff <=1e-4; interaction norm diff <=1e-4; risk diff <=1e-6 nats; orthogonal matrix orthogonality <=1e-12",
            },
            "reporting_required": [
                "primary expanded-grid A vs B, secondary A vs C, and paired original A2S3 reference: condition-level population NLL means, paired adjusted CIs, SE_train and SE_eval separately",
                "selected penalty frequencies and boundary counts/frequencies for A/B/C/reference, including C infinity and diagonal frequencies",
                "additive and interaction coefficient L2 norms and effective degrees of freedom per condition/model where feasible",
                "solver convergence diagnostics, single-class and solver fallback/retry counts, failed attempts and computational costs including training/tuning/refit/evaluation/effective-df timings",
                "reversal matrices across all distributions x n x high-d for all three comparison families including nulls",
                "residual boundary truncation assessment and selection-induced excess risk vs population approximation distinction",
                "all results including failures/limitations; no threshold changes after scoring",
            ],
            "runtime_pilot": {
                "status": "bounded smoke runtime pilot on separate synthetic Gaussian inputs after freeze and before substantive scoring",
                "seed_base": r.PILOT_SEED_BASE,
                "smoke_cells": [
                    {"d": 1, "n": 64}, {"d": 16, "n": 256}, {"d": 32, "n": 1024},
                ],
                "procedure": "for each smoke cell run full primary/secondary/reference pipeline once: A/B expanded CV+refit, C full 72-candidate cv with caching/warm starts+refit, original reference selection, common 8192 evaluation, norms and effective df, measure CPU/wall/fit counts/memory; separate smoke inputs never scoring distributions/outcomes",
                "feasibility_gate": "projected full grid + replay + tests/closeout CPU < 16.0 core-hours and projected storage < 3 GiB; else stop before scoring without design reduction",
            },
        },
        "resource_scope": {
            "cpu_core_hours_max": r.CPU_CAP_HOURS,
            "gpu_hours": r.GPU_CAP_HOURS,
            "new_storage_bytes_max": r.STORAGE_CAP_BYTES,
            "reference_source_transfer_bytes_max": r.REFERENCE_TRANSFER_CAP_BYTES,
            "synthetic_only": True,
            "resource_accounting_rule": "include all failed/interrupted attempts and conservative tests/replay/reports/closeout; zero GPU hours; existing local references reused (zero new reference transfer); private stage outputs external only",
        },
        "verification_requirements": [
            "Task 1 verification receipt status A2S3R_TASK1_LEARNERS_VERIFIED_BEFORE_FREEZE all checks; independent replay re-verifies Task 1 artifact hashes and selected-model reduction/rotation checks.",
            "Runtime pilot separate synthetic smoke inputs; report measured/projected feasibility before scoring.",
            "Formal run verifies scope/config/task1 receipt hashes, full grid coverage, determinism/draw hashes, solver diagnostics, selected penalty refits, evaluation precision, rotation subset, norms/effective df, all results including nulls/failures.",
            "Independent zero-production-import replay reconstructs distributions/seeds/draws/hashes/folds/designs, refits A/B/C models independently with SciPy, recomputes risks/aggregates/CIs/classifications/rotation/norms/effective-df checks, and rejects tampered artifacts fail-closed.",
            "Tests Paper A complete suite, legacy acmmm tests, legacy TIL tests; public-safe scrub; resource accounting within ceilings.",
        ],
        "stop_boundary": "STOP after A2-S3R; no A2-S4, no real data/checkpoints/packages/GPU training/LSMI/confirmation/selector development/unrelated branches/historical protocol modification.",
    }


def validate_config(cfg: dict[str, Any]) -> dict[str, bool]:
    t1 = cfg["task1_learners_and_controls"]
    t2 = cfg["task2_prospective_experiment"]
    seeds = t2["seeds"]
    seed_set = set()
    for base_key in ("data_seed_base", "eval_seed_base", "fold_seed_base"):
        b = int(seeds[base_key])
        for di in range(len(r.DIST_NAMES)):
            for ni in range(len(r.N_SIZES)):
                for ri in range(r.REPS):
                    seed_set.add(b + r.base_cell_seed_offset(di, ni, ri))
    a2s3_seeds = set()
    for base in (2_031_122_400, 2_032_122_400, 2_033_122_400):
        for di in range(5):
            for ni in range(3):
                for ri in range(50):
                    a2s3_seeds.add(base + r.base_cell_seed_offset(di, ni, ri))
    a2s1_seeds = {20261220 + 10000 * di + n for di in (0, 1) for n in (32, 64, 128, 256, 512, 2048)}
    a2s2_seeds = set()
    for base in (2_026_122_100, 2_027_122_100, 2_028_122_100):
        for ci in range(144):
            a2s2_seeds.add(base + 1000 * ci)
    overlap = (seed_set & a2s3_seeds) | (seed_set & a2s1_seeds) | (seed_set & a2s2_seeds)
    checks = {
        "schema_version_correct": cfg["schema_version"] == "paper_a_a2s3r_frozen_experiment_config_v3",
        "synthetic_only": cfg["synthetic_only"] is True,
        "starting_head_correct": cfg["starting_head"] == r.EXPECTED_START_HEAD,
        "scope_sha_matches_common": cfg["scope_preflight_sha256"] == r.EXPECTED_SCOPE_SHA,
        "task1_receipt_sha_present": isinstance(cfg["task1_verification_receipt_sha256"], str) and len(cfg["task1_verification_receipt_sha256"]) == 64,
        "distributions_5_exact": list(t2["distributions"]) == list(r.DIST_NAMES) and len(t2["distributions"]) == 5,
        "interaction_dists_3_exact": list(t2["interaction_generating_distributions"]) == list(r.INTERACTION_GENERATING),
        "additive_controls_2_exact": list(t2["additive_control_distributions"]) == list(r.ADDITIVE_CONTROLS),
        "dims_exact": list(t2["dimensions"]) == list(r.DIMS) == [1, 4, 8, 16, 32],
        "n_sizes_exact": list(t2["n_sizes"]) == list(r.N_SIZES) == [64, 256, 1024],
        "reps_50_total_3750": int(t2["replicates_per_distribution_dimension_n"]) == r.REPS == 50 and int(t2["total_scored_draws"]) == 3750,
        "n_eval_8192": int(t2["evaluation"]["n_eval_per_draw"]) == r.N_EVAL == 8192,
        "expanded_grid_exact": list(t1["penalty_grids"]["expanded_lambda_grid_sorted"]) == list(r.LAM_GRID_EXPANDED) == [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0],
        "reference_grid_exact": list(t1["penalty_grids"]["reference_a2s3_lambda_grid_sorted"]) == list(r.LAM_GRID_REFERENCE) == [0.1, 1.0, 10.0, 100.0],
        "c_grid_includes_inf_exact": list(t1["penalty_grids"]["c_lambda_int_grid_sorted_finite_then_infinity"]) == list(r.LAM_GRID_EXPANDED) + ["inf"],
        "c_candidate_count_72": int(t1["penalty_grids"]["c_candidate_count"]) == len(r.C_CANDIDATE_PAIRS) == 72,
        "c_offdiag_56_diag_8_inf_8": len(r.OFFDIAG_C_PAIRS) == 56 and len(r.DIAGONAL_C_PAIRS) == 8 and len(r.INF_C_PAIRS) == 8,
        "three_comparison_families_declared": all(k in t2["evaluation"]["comparison_definitions"] for k in ("primary_expanded_A_vs_B", "secondary_A_vs_C", "reference_original_A2S3_A_vs_B")),
        "seeds_from_common": int(seeds["data_seed_base"]) == r.DATA_SEED_BASE and int(seeds["eval_seed_base"]) == r.EVAL_SEED_BASE and int(seeds["fold_seed_base"]) == r.FOLD_SEED_BASE and int(seeds["rotation_seed_base"]) == r.ROTATION_SEED_BASE and int(seeds["pilot_seed_base"]) == r.PILOT_SEED_BASE and int(seeds["verification_seed_base"]) == r.VERIFY_SEED_BASE,
        "seed_uniqueness_750x3": len(seed_set) == 750 * 3,
        "seed_disjoint_from_a2s1_s2_s3": len(overlap) == 0,
        "multiplicity_111_each_family": int(t2["statistical_procedure"]["multiplicity_M"]) == 111 and "separate primary" in t2["statistical_procedure"]["multiplicity_families"],
        "multiplicity_z_computed": abs(float(t2["statistical_procedure"]["z_multiplicity_adjusted"]) - float(norm.ppf(1.0 - 0.05 / (2.0 * 111)))) < 1e-14,
        "practical_threshold_0005": "0.005" in t2["statistical_procedure"]["significance_and_practical_threshold"],
        "rotation_subset_5_valid": len(t2["rotation_invariance_subset"]["cells"]) == 5 and all(c["distribution"] in r.DIST_NAMES and c["n"] in r.N_SIZES and c["d"] in r.DIMS for c in t2["rotation_invariance_subset"]["cells"]),
        "classification_rules_and_labels": all(label in " ".join(t2["classification_rules_fixed_before_outcomes"]["overall_classification"]) for label in ("ROBUST_TO_SEPARATE_REGULARIZATION", "REGULARIZATION_DEPENDENT", "INCONCLUSIVE")) and "ROBUST_TO_EXPANDED_SHARED_REGULARIZATION" in t2["classification_rules_fixed_before_outcomes"]["independent_comparison_labels"]["primary_expanded_shared"],
        "selection_excess_risk_distinction": "selection-induced excess risk" in t2["classification_rules_fixed_before_outcomes"]["selection_induced_excess_risk_note"],
        "no_threshold_changes_clause": "no_threshold_changes_after_scoring" in t2["classification_rules_fixed_before_outcomes"] and "no post-scoring threshold changes" in " ".join(cfg["prohibitions"]),
        "verification_controls_declared": any("Task 1 verification" in x for x in cfg["verification_requirements"]),
        "runtime_pilot_declared_3_cells": len(t2["runtime_pilot"]["smoke_cells"]) == 3,
        "scipy_fallback_and_c_ftol_zero_declared": "ftol=0.0" in t1["solvers"]["A_B_fallback"] and "ftol=0.0" in t1["solvers"]["C_primary"],
        "ab_scipy_precision_newton_polish_declared": "Newton/IRLS polish" in t1["solvers"]["A_B_fallback"] and "grad_inf<=1e-8" in t1["solvers"]["A_B_fallback"],
        "resource_caps_match": float(cfg["resource_scope"]["cpu_core_hours_max"]) == 16.0 and float(cfg["resource_scope"]["gpu_hours"]) == 0.0 and int(cfg["resource_scope"]["new_storage_bytes_max"]) == 3 * 1024 ** 3 and int(cfg["resource_scope"]["reference_source_transfer_bytes_max"]) == 50_000_000,
        "historical_a2s3_preserved": cfg["historical_status_preserved"]["a2s3_recommendation"] == "INFORMATION_PRESERVING_REPRESENTATION_REVERSAL_ESTABLISHED" and cfg["historical_status_preserved"]["a2s2_decision"] == "SCREENING_DOES_NOT_PROGRESS",
        "stop_boundary_a2s3r_only": cfg["stop_boundary"].startswith("STOP after A2-S3R"),
    }
    return checks


def run(stage: Path, public_config: Path, public_receipt: Path) -> dict[str, Any]:
    t0 = time.time()
    r.require_scope(stage)
    historical = r.verify_preserved()
    task1_path = r.PUBLIC_RECEIPT_DIR / "A2S3R_TASK1_VERIFICATION_RECEIPT.json"
    if not task1_path.is_file():
        raise FileNotFoundError("Task 1 verification receipt missing")
    task1 = json.loads(task1_path.read_text(encoding="utf-8"))
    if task1.get("status") != "A2S3R_TASK1_LEARNERS_VERIFIED_BEFORE_FREEZE" or not task1.get("all_checks_passed"):
        raise ValueError("Task 1 verification not passed before freeze")
    task1_sha = r.sha256_file(task1_path)
    cfg = build_config(task1_sha)
    checks = validate_config(cfg)
    if not all(checks.values()):
        raise RuntimeError(f"Config validation failed: {[k for k, v in checks.items() if not v]}")
    # Preserved v1 artifacts for transparent pre-score amendment provenance.
    v1_cfg = stage / "freeze_v1_preserved/A2S3R_FROZEN_EXPERIMENT_CONFIG_v1.json"
    v1_rcpt = stage / "freeze_v1_preserved/A2S3R_PROTOCOL_FREEZE_RECEIPT_v1.json"
    v1_t1 = stage / "task1_verification_v1_preserved/A2S3R_TASK1_VERIFICATION_RECEIPT_v1.json"
    v1_pilot = stage / "runtime_pilot_v1_preserved/A2S3R_RUNTIME_PILOT_RECEIPT_v1.json"
    v2_cfg = stage / "freeze_v2_preserved/A2S3R_FROZEN_EXPERIMENT_CONFIG_v2.json"
    v2_rcpt = stage / "freeze_v2_preserved/A2S3R_PROTOCOL_FREEZE_RECEIPT_v2.json"
    v2_t1 = stage / "task1_verification_v2_preserved/A2S3R_TASK1_VERIFICATION_RECEIPT_v2.json"
    v2_pilot = stage / "runtime_pilot_v2_preserved/A2S3R_RUNTIME_PILOT_RECEIPT_v2.json"
    for p in (v1_cfg, v1_rcpt, v1_t1, v1_pilot, v2_cfg, v2_rcpt, v2_t1, v2_pilot):
        if not p.is_file():
            raise FileNotFoundError(f"Preserved v1/v2 artifact missing for amendment provenance: {p.name}")
    if public_config.exists() or public_receipt.exists():
        raise FileExistsError("Refusing to overwrite existing frozen config or freeze receipt")
    r.write_json(public_config, cfg)
    config_sha = r.sha256_file(public_config)
    canonical = r.canonical_sha(cfg)
    receipt = {
        "schema_version": "paper_a_a2s3r_protocol_freeze_receipt_v3",
        "status": "A2S3R_TASK2_PROTOCOL_FROZEN_BEFORE_SUBSTANTIVE_SCORING",
        "date": "2026-12-21",
        "all_validation_checks_passed": True,
        "validation_checks_total": len(checks),
        "validation_checks_passed": int(sum(bool(v) for v in checks.values())),
        "validation_checks": checks,
        "starting_head": r.EXPECTED_START_HEAD,
        "scope_preflight_sha256": r.EXPECTED_SCOPE_SHA,
        "task1_verification_receipt_sha256": task1_sha,
        "public_config_sha256": config_sha,
        "config_canonical_sha256": canonical,
        "frozen_before_runtime_pilot_and_substantive_scoring": True,
        "no_prospective_scoring_performed_before_freeze": True,
        "amendment_history": {
            "v1_to_v2": {
                "reason": "v2 changed SciPy L-BFGS-B fallback/A-B and C primary ftol from 1e-15 to 0.0 (gtol-only termination) after formal experiment v1 failed before writing any outputs: at distribution A2S1_P_primary n=1024 rep=19 fold=2, A expanded lambda=100000, summed objective ~473 caused sklearn gradient 1.213e-4 > frozen 1e-4 and SciPy L-BFGS-B stopped prematurely at ftol relative floor with gradient 1.213e-4; ftol=0.0 converged in 12 iterations with gradient 5.85e-9.",
                "v1_config_sha256": r.sha256_file(v1_cfg),
                "v1_freeze_receipt_sha256": r.sha256_file(v1_rcpt),
                "v1_task1_verification_receipt_sha256": r.sha256_file(v1_t1),
                "v1_runtime_pilot_receipt_sha256": r.sha256_file(v1_pilot),
                "scoring_outputs_written_before_amendment": False,
                "failed_attempt_preserved_log": "logs_v1/a2s3r_experiment_failed__v0001.log",
            },
            "v2_to_v3": {
                "reason": "v3 adds deterministic Newton/IRLS polish on the same exact A/B objective when the SciPy L-BFGS-B fallback itself stops at floating-point objective resolution with grad_inf slightly >1e-4 (formal experiment v2 failed before writing any outputs at a high-n extreme-lambda fold with objective ~470.6 and gradient 1.1775e-4 even with ftol=0.0; objective-level reduction became numerically zero). Newton polish does not change objective, model, thresholds, seeds, grids, tuning, multiplicity, classification rules or caps; no scoring outputs were written before amendment; Task1 verification and runtime pilot are rerun against v3 and v1/v2 artifacts/failed logs preserved externally.",
                "v2_config_sha256": r.sha256_file(v2_cfg),
                "v2_freeze_receipt_sha256": r.sha256_file(v2_rcpt),
                "v2_task1_verification_receipt_sha256": r.sha256_file(v2_t1),
                "v2_runtime_pilot_receipt_sha256": r.sha256_file(v2_pilot),
                "scoring_outputs_written_before_amendment": False,
                "failed_attempt_preserved_log": "logs_v1/a2s3r_experiment_failed__v0002.log",
                "preserved_copy": "freeze_v2_preserved/preserved_experiment_failed_v0002.log",
            },
        },
        "historical_receipt_hashes_preserved": {k: v for k, v in historical.items() if "A2S3_" in k},
        "summary": {
            "distributions": list(r.DIST_NAMES), "dimensions": list(r.DIMS), "n_sizes": list(r.N_SIZES),
            "replicates": r.REPS, "total_scored_draws": 3750, "n_eval": r.N_EVAL,
            "expanded_lambda_grid": list(r.LAM_GRID_EXPANDED), "reference_lambda_grid": list(r.LAM_GRID_REFERENCE),
            "c_candidates": len(r.C_CANDIDATE_PAIRS), "multiplicity_comparisons_per_family": MULTIPLICITY_PRIMARY_COMPARISONS,
            "rotation_subset_cells": len(ROTATION_SUBSET), "cpu_cap_hours": r.CPU_CAP_HOURS,
            "gpu_cap_hours": r.GPU_CAP_HOURS, "storage_cap_bytes": r.STORAGE_CAP_BYTES,
            "reference_transfer_cap_bytes": r.REFERENCE_TRANSFER_CAP_BYTES,
            "classification_rule": cfg["task2_prospective_experiment"]["classification_rules_fixed_before_outcomes"]["overall_classification"],
        },
        "resource_summary": {
            "cpu_seconds_self": float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime),
            "wall_seconds": float(time.time() - t0), "gpu_hours": 0.0, "synthetic_only": True,
        },
        "stop_boundary": "STOP after A2-S3R; no A2-S4, real data, checkpoints, packages, GPU training, LSMI, confirmation, selector development or historical protocol modification.",
    }
    r.write_json(public_receipt, receipt)
    r.write_versioned_log(stage / "logs_v1", "a2s3r_protocol_freeze_formal_run", json.dumps({
        "status": receipt["status"], "validation_checks": len(checks), "all_pass": True,
        "config_sha256": config_sha, "canonical_sha256": canonical,
        "receipt_sha256": r.sha256_file(public_receipt),
    }, indent=2))
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=r.STAGE_ROOT_DEFAULT)
    parser.add_argument("--public-config", type=Path, default=WORKTREE / "acmmm/paper_a/A2S3R_FROZEN_EXPERIMENT_CONFIG.json")
    parser.add_argument("--public-receipt", type=Path, default=r.PUBLIC_RECEIPT_DIR / "A2S3R_PROTOCOL_FREEZE_RECEIPT.json")
    args = parser.parse_args()
    try:
        out = run(args.stage_root, args.public_config, args.public_receipt)
        print(json.dumps({
            "status": out["status"], "validation_checks": out["validation_checks_total"],
            "config_sha256": out["public_config_sha256"], "canonical_sha256": out["config_canonical_sha256"],
            "receipt_sha256": r.sha256_file(args.public_receipt),
        }, indent=2))
    except Exception:
        log = r.write_versioned_log(args.stage_root / "logs_v1", "a2s3r_protocol_freeze_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": log.name}))
        raise


if __name__ == "__main__":
    main()
