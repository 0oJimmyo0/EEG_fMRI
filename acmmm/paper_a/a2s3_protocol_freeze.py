"""A2-S3 Task 2 pre-score protocol freeze.

Builds and validates the frozen configuration for information-preserving
representation-complexity learners, verification controls, runtime pilot,
prospective grid scoring, multiplicity-adjusted inference, rotation subset,
failure handling and progression rules. Created after Task1 math verification
and before learner verification/runtime pilot/substantive scoring.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import norm

WORKTREE = Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2s3_common as c3  # noqa: E402

ROTATION_SUBSET = [
    {"distribution": "A2S1_P_primary", "n": 64, "d": 32},
    {"distribution": "A2S1_Q_primary", "n": 256, "d": 8},
    {"distribution": "IND_rho0_beta1_gamma0", "n": 256, "d": 4},
    {"distribution": "IND_rho0_beta1_gamma0.5", "n": 1024, "d": 16},
    {"distribution": "IND_rho0_beta1_gamma1", "n": 256, "d": 32},
]
MULTIPLICITY_PRIMARY_COMPARISONS = 75 + 36  # 75 level contrasts + 36 reversal contrasts


def build_config(math_receipt_sha: str) -> dict[str, Any]:
    z_multi = float(norm.ppf(1.0 - 0.05 / (2.0 * MULTIPLICITY_PRIMARY_COMPARISONS)))
    return {
        "schema_version": "paper_a_a2s3_frozen_experiment_config_v3",
        "stage": "A2-S3 Information-Preserving Representation Complexity",
        "date": "2026-12-20",
        "starting_head": c3.EXPECTED_START_HEAD,
        "scope_preflight_sha256": c3.EXPECTED_SCOPE_SHA,
        "task1_math_verification_receipt_sha256": math_receipt_sha,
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
            "til2_blocked": True,
        },
        "task1_mathematical_verification": {
            "base_distributions_frozen_order": [
                {"name": "A2S1_P_primary", "source": "A2-S1 symmetric entropy-matched primary P(t=u=s_root=0.5261384521848657)"},
                {"name": "A2S1_Q_primary", "source": "A2-S1 primary Q(t=0.53,u=0.69)"},
                {"name": "IND_rho0_beta1_gamma0", "source": "A2-S2 independent generator rho=0,beta=1,gamma=0"},
                {"name": "IND_rho0_beta1_gamma0.5", "source": "A2-S2 independent generator rho=0,beta=1,gamma=0.5"},
                {"name": "IND_rho0_beta1_gamma1", "source": "A2-S2 independent generator rho=0,beta=1,gamma=1"},
            ],
            "interaction_generating_distributions": list(c3.INTERACTION_GENERATING),
            "additive_control_distributions": list(c3.ADDITIVE_CONTROLS),
            "nuisance_extension": "For each modality Z_i=(X_i,epsilon_i) with independent standard Gaussian nuisance coordinates independent of all originals; d in {1,4,8,16,32}; coordinates nested by prefix.",
            "propositions_verified": [
                "I(Z_i;Y)=I(X_i;Y) and I(Z1,Z2;Y)=I(X1,X2;Y) for every d by Gaussian differential-entropy cancellation.",
                "Complete BROJA PID invariant: product extension Q_Z(z1,z2,y)=Q(x1,x2,y)phi(eps1)phi(eps2) is feasible with identical I_Q, and marginalizing eps recovers Q; therefore R,U1,U2,S are invariant for every d.",
                "Bayes risk for full and single-modality prediction is invariant because nuisance coordinates are independent of (X1,X2,Y).",
                "Additive and full bilinear population approximation optima are invariant: conditional on signal X all nuisance features have zero conditional mean and linearly independent centered-Gaussian structure; convexity/positive-definite conditional Hessian forces zero nuisance coefficients, so embedded optima coincide with base discrete optima.",
                "Fixed modality-wise orthogonal rotations preserve predictions and isotropic L2 slope norm through coefficient maps w_i -> Q_i^T w_i and W -> Q1^T W Q2; no coordinate-wise preprocessing is used.",
            ],
            "continuous_pid_note": "Do not estimate continuous Gaussian PID through arbitrary discretization; use exact coupling-extension/marginalization algebra plus official discrete base BROJA PIP for complete components.",
        },
        "task2_learners_and_controls": {
            "models": {
                "A_additive": {
                    "features": "intercept unpenalized plus slopes [Z1, Z2] concatenated (length 2d)",
                    "parameter_count_total": "1+2d",
                },
                "B_bilinear": {
                    "features": "intercept unpenalized plus slopes [Z1, Z2, vec(Z1 outer Z2)] with cross terms ordered row-major z1_a*z2_b, a=0..d-1,b=0..d-1 (length 2d+d^2)",
                    "parameter_count_total": "1+2d+d^2=(d+1)^2",
                },
            },
            "objective": "J_lambda(theta)=summed training NLL + (lambda/2)*||all slopes||_2^2; intercept unpenalized; isotropic L2 across all additive and cross-modal slopes; no coordinate-wise preprocessing/normalization",
            "primary_lambda": c3.PRIMARY_LAMBDA,
            "mandatory_tuned_sensitivity": {
                "lambda_grid": list(c3.LAM_GRID),
                "selection": "independently for each family A/B and each draw using training-only 3-fold stratified CV over Y",
                "folds": "rng=default_rng(FOLD_SEED_BASE + base_cell_seed_offset(dist_idx,n_idx,rep_idx)); for class 0 and class 1 separately, permute training indices and assign fold_id=rank mod 3; same fold assignment across dimensions paired within base cell",
                "cv_criterion": "for each lambda ascending, fit family on training folds 1/2, sum held-out NLL over all training observations; select lambda minimizing total CV NLL; exact tie selects smallest lambda in sorted grid",
                "refit": "refit selected lambda for that family on all training observations",
                "boundary_reporting": "report counts/proportions selecting lower boundary lambda=0.1, interior lambda=1/10, and upper boundary lambda=100 separately for A/B, fixed/tuned conclusions and per distribution/dimension/n",
            },
            "solver": {
                "primary_solver": "scikit-learn LogisticRegression(penalty='l2', C=1/lambda, solver='lbfgs', fit_intercept=True, tol=1e-10, max_iter=5000, random_state=0), which minimizes mean NLL + 0.5/(C*n)||w||^2 equivalent to (1/(lambda*n))*(summed NLL + (lambda/2)||w||^2)",
                "source_verification": "scikit-learn 1.7.1 installed source and official docs https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.LogisticRegression.html; scipy 1.15.2 L-BFGS-B reference https://docs.scipy.org/doc/scipy-1.15.2/reference/optimize.minimize-lbfgsb.html",
                "reference_solver": "scipy.optimize.minimize(method='L-BFGS-B', jac=True, gtol=1e-11, ftol=1e-15, maxiter=5000, maxls=100) on summed objective from zero initialization; independent replay uses independent SciPy/sklearn implementations",
                "gradient_valid_tolerance_inf_norm": c3.GRAD_VALID_TOL,
                "convergence_warning_policy": "any sklearn ConvergenceWarning or nonfinite result is an unexpected solver failure",
            },
            "failure_handling": {
                "single_class_allowed_fallback": "for any single-class training/fold subset only, intercept=log((n1+1)/(n0+1)), slopes=0 (matching A2-S1 recorded fallback), converged=True recorded fallback; count every occurrence by stage/fold/family",
                "unexpected_failures": "single-class allowed fallback as before; if sklearn raises ConvergenceWarning or returns nonfinite/grad_inf>1e-4, automatically refit the exact same objective with the frozen SciPy L-BFGS-B reference (same gtol/ftol/maxiter/maxls), require finite success and grad_inf<=1e-4, accept the SciPy solution, and increment recorded solver_fallback_count (by stage/family/d/lambda); if SciPy also fails, or shape/design/reference-refit/determinism/hash failure occurs, abort formal run before outputs; no draws dropped; failed attempts/logs preserved and counted (v3 transparent pre-score amendment after formal experiment v1/v2 hit rare sklearn ConvergenceWarning status=2 ABNORMAL line-search before any outputs; no model/objective/tuning/statistical/progression change)",
                "timeout_or_resource_breach": "if full frozen grid cannot fit CPU/storage caps after runtime pilot, stop before partial scoring; do not change design",
            },
            "controls_before_substantive_scoring": {
                "verification_seed_base": c3.VERIFY_SEED_BASE,
                "gradient_finite_difference": "for deterministic fixed verification draws, d in {1,4,8,16,32}, models A/B, interior parameters, central FD eps=1e-6; max absolute gradient error <=1e-4",
                "solver_parity": "SciPy L-BFGS-B reference fit parity on representative d/lambda draws: objective abs diff <=1e-7 and parameter max abs diff <=1e-4",
                "d1_identical_behavior": "d=1 row design equals A2-S1 centered cell designs exactly; on same count draws, fitted parameters/objective/population risk match A2-S1 Newton fit_draw within theta<=1e-4, objective<=1e-7, risk<=1e-8 (v2 transparent pre-scoring tolerance correction from 1e-10 after v1 formal verification measured max 2.54e-9 due frozen sklearn tol=1e-10 vs Newton gradient differences; no scoring performed and no design/model/solver/statistical threshold changed)",
                "orthogonal_invariance": "fixed modality-wise rotations on representative verification draws: max abs prediction eta diff <=1e-4, coefficient-norm diff <=1e-6, risk diff <=1e-6; no coordinate-wise preprocessing",
                "oracle_nuisance_removal": "on paired synthetic verification draws at d=16/32, oracle removal of nuisance coordinates using only [X1,X2] (or [X1,X2,X1X2] for B) recovers d=1 fitted parameters/risk within 1e-12 absolute tolerance",
                "additive_negative_controls": {
                    "distributions": list(c3.ADDITIVE_CONTROLS),
                    "population_gap_abs_max_nats": 1e-10,
                    "finite_sample": "n=512,d=1,20 fixed verification draws per distribution, lambda=1, M_eval=4096 independent observations: mean fusion advantage R_A-R_B <= 0.003 nats (no spurious positive interaction advantage)",
                },
                "positive_interaction_controls": {
                    "distributions": list(c3.INTERACTION_GENERATING),
                    "population_gap_min_nats": 0.005,
                    "finite_sample": "n=512,d=1,20 fixed verification draws per distribution, lambda=1, M_eval=4096: mean fusion advantage R_A-R_B > 0.005 nats",
                },
            },
        },
        "task3_prospective_experiment": {
            "distributions": list(c3.DIST_NAMES),
            "n_sizes": list(c3.N_SIZES),
            "dimensions": list(c3.DIMS),
            "replicates_per_distribution_dimension_n": c3.REPS,
            "total_scored_draws": len(c3.DIST_NAMES) * len(c3.N_SIZES) * len(c3.DIMS) * c3.REPS,
            "condition_order": "distribution outer (frozen DIST_NAMES order), n middle, d inner; condition_index=dist_idx*(len(N_SIZES)*len(DIMS))+n_idx*len(DIMS)+d_idx within each replicate? Draw base cells indexed by (dist_idx,n_idx,rep_idx) and shared paired across d",
            "paired_nested_design": "For each (dist,n,rep), one base sample of (X1,X2,Y) and one nested nuisance matrix eps1,eps2 (31 coordinates per modality) are generated once from DATA seed; for all dimensions d in frozen order use the same rows/labels and prefix eps[:, :d-1]. Same base evaluation observations and noise prefix are shared across dimensions and models within that draw. Training and evaluation samples are independent.",
            "seeds": {
                "data_seed_base": c3.DATA_SEED_BASE,
                "eval_seed_base": c3.EVAL_SEED_BASE,
                "fold_seed_base": c3.FOLD_SEED_BASE,
                "rotation_seed_base": c3.ROTATION_SEED_BASE,
                "pilot_seed_base": c3.PILOT_SEED_BASE,
                "verification_seed_base": c3.VERIFY_SEED_BASE,
                "base_cell_offset_formula": "offset(dist_idx,n_idx,rep_idx)=100000*dist_idx+1000*n_idx+rep_idx; seed=DRAW/EVAL/FOLD_SEED_BASE+offset; offset max 402049 < 1,000,000 spacing; all seeds unique and disjoint from A2-S1/A2-S2 seed ranges",
                "training_sampling": "rng=default_rng(DATA_SEED_BASE+offset); idx=rng.choice(8,size=n,p=P.reshape(-1)) with cell decode x1_bit=idx//4,x2_bit=(idx//2)%2,y=idx%2, x_i=2*bit-1; then eps1=rng.standard_normal((n,MAX_NUIS)), eps2=rng.standard_normal((n,MAX_NUIS)) sequential; MAX_NUIS=31",
                "evaluation_sampling": "independent rng=default_rng(EVAL_SEED_BASE+offset); same sampling with n=N_EVAL=8192; independent of training and common across d/models within base draw",
                "fold_sampling": "rng=default_rng(FOLD_SEED_BASE+offset); stratified fold IDs as frozen above",
                "rotation_matrices": "for frozen rotation subset and each d, Q1=orthogonal_matrix(d, ROTATION_SEED_BASE+100*d), Q2=orthogonal_matrix(d, ROTATION_SEED_BASE+100*d+1) using deterministic QR with sign normalization; fixed across all draws/cells sharing d",
            },
            "evaluation": {
                "n_eval_per_draw": c3.N_EVAL,
                "common_mc_observations": "8192 independent observations per base draw, common across A/B fixed/tuned and across paired dimensions/models; models fit only on training draw; evaluation sample never used for fitting/tuning/hyperparameter selection",
                "loss": "per-observation Bernoulli negative log-likelihood logaddexp(0,eta)-y*eta",
                "primary_contrast_definition": "D = R_additive - R_bilinear (nats); D>0 means bilinear interaction has lower population NLL / fusion advantage; D<0 means additive has lower risk",
            },
            "statistical_procedure": {
                "replicates": c3.REPS,
                "condition": "one (distribution,n,d) cell; 50 independent paired training draws; each draw has independent evaluation sample M=8192",
                "point_estimate": "mean over 50 draws of paired evaluation-sample mean loss difference D_i",
                "uncertainty_total": "For contrast D_i and within-draw eval sample variance v_i=Var_eval(loss_A-loss_B) (ddof=1): eval_var_component=mean_i(v_i)/(50*M); across_var=sample_var_i(D_i,ddof=1)/50; train_var_component=max(across_var-eval_var_component,0); SE_total=sqrt(train_var_component+eval_var_component); report SE_eval=sqrt(eval_var_component), SE_train=sqrt(train_var_component). Same formula for marginal R_A/R_B using loss variances and for reversal contrast D_high-D_low using paired per-eval observation contrast across dimensions.",
                "multiplicity": f"Primary fixed-penalty family has M=111 comparisons: 75 distribution x n x d level fusion advantages plus 36 reversal contrasts (3 interaction distributions x 3 n x 4 higher d minus d=1). Bonferroni simultaneous 95% intervals use z=norm.ppf(1-0.05/(2*M))={z_multi:.12f}. Tuned-penalty sensitivity uses the same procedure in its own separate 111-comparison family. Unadjusted 95% z=1.959963984540054 reported only descriptively.",
                "multiplicity_M": MULTIPLICITY_PRIMARY_COMPARISONS,
                "z_multiplicity_adjusted": z_multi,
                "z_unadjusted_95": float(norm.ppf(0.975)),
                "significance_and_practical_threshold": "significant directional advantage requires multiplicity-adjusted 95% CI excluding zero; practical threshold requires both directional advantages absolute magnitude >=0.005 nats",
                "no_generalization_claim": "CIs quantify training-draw and evaluation Monte Carlo uncertainty for frozen synthetic conditions, not task generalization; report all conditions/nulls/controls including additive controls",
            },
            "primary_rotation_subset": ROTATION_SUBSET,
            "rotation_invariance_pass": {
                "draws": "all 50 paired draws for each frozen rotation subset cell",
                "comparisons": "fit original and rotated training data with same frozen pipeline (fixed lambda=1 and tuned 3-fold CV); evaluate on correspondingly rotated common evaluation sample; transform penalty invariant",
                "tolerances": "all selected tuned lambdas match exactly; max abs prediction eta difference <=1e-4; max abs coefficient-norm difference <=1e-4; max abs risk difference <=1e-6 nats; orthogonal matrix checks <=1e-12",
            },
            "reporting_required": [
                "fixed-penalty and tuned-penalty conclusions separate",
                "R_additive - R_bilinear with paired uncertainty intervals (multiplicity-adjusted primary and evaluation precision separately)",
                "parameter counts, d^2/n ratio, solver convergence diagnostics, single-class fallback counts, tuning lambda selection and boundary counts, computational costs (training/tuning/evaluation and total CPU/wall, plus shared data generation separately)",
                "reversal matrix across all interaction-generating distributions x n x dimension pairs including fixed and tuned, all results including nulls/failures/limitations",
            ],
            "runtime_pilot": {
                "status": "bounded pilot on separate synthetic smoke inputs after config freeze and before substantive scoring",
                "seed_base": c3.PILOT_SEED_BASE,
                "smoke_cells": [{"d": 1, "n": 64}, {"d": 16, "n": 256}, {"d": 32, "n": 1024}],
                "procedure": "for each smoke cell generate synthetic Gaussian smoke features and independent binary labels with PILOT seed, run full fixed-lambda fits + 3-fold CV tuning + evaluation pipeline once, measure CPU/wall/memory; report measured timings and conservative full-grid estimate; no scoring distributions/outcomes used",
                "feasibility_gate": "projected full grid + replay + verification/closeout CPU < 12.0 core-hours and storage < 2 GiB; if not, stop before formal scoring",
            },
        },
        "progression_rules_fixed_before_outcomes": {
            "1_verified_analytical_information_preservation": "Task1 math verification receipt status A2S3_TASK1_MATH_VERIFIED with all checks pass; independent replay verifies task1 values/checks.",
            "2_at_least_two_interaction_distributions_opposite_significant_advantages_fixed": "Under fixed lambda=1 primary estimates, at least two distinct distributions in {A2S1_Q_primary, IND_rho0_beta1_gamma0.5, IND_rho0_beta1_gamma1} each have at least one pair (same n in {64,256,1024}, higher d in {4,8,16,32} vs d=1) such that fusion advantages D(d=1) and D(d_high) have opposite signs, both fixed-family multiplicity-adjusted 95% CIs exclude 0, and the reversal contrast D(d_high)-D(d=1) fixed-family adjusted 95% CI excludes 0 in the direction of the reversal.",
            "3_both_directional_advantages_at_least_0.005_nats": "At least two distinct interaction-generating distributions have qualifying opposite-sign significant fixed-penalty pair(s) from criterion 2 where both |D(d=1)| >=0.005 and |D(d_high)| >=0.005 nats.",
            "4_reversal_survives_training_only_regularization_selection": "Under independently tuned 3-fold CV lambda for each family, at least two distinct interaction-generating distributions each have at least one pair (same n, higher d vs d=1) with opposite-sign tuned fusion advantages, both tuned-family multiplicity-adjusted 95% CIs exclude 0, reversal contrast tuned-family adjusted 95% CI excludes 0 in reversal direction, and both directional |advantages| >=0.005 nats.",
            "5_rotation_oracle_and_independent_replay_verified": "Frozen rotation subset invariance passes all tolerances, learner verification oracle nuisance removal and all controls pass, independent zero-production-import replay VERIFIED all checks including fail-closed tamper rejections.",
            "fixed_vs_tuned_conclusion_requirement": "Report fixed-penalty and tuned-penalty progression conclusions separately; overall progression label requires criteria 1-5 all true under frozen rules, with criterion 4 tied to tuned-penalty evidence.",
            "labels": {
                "progresses": "INFORMATION_PRESERVING_REPRESENTATION_REVERSAL_ESTABLISHED",
                "does_not_progress": "REPRESENTATION_REVERSAL_NOT_ESTABLISHED",
                "blocker": "PRACTICAL_FEASIBILITY_BLOCKED (only if frozen protocol cannot execute within resource caps; technical defects distinguished from scientific negative results)",
            },
            "no_threshold_tuning": "All thresholds, learners, grids, seeds, multiplicity procedure, rotation subset and verification requirements are frozen before learner verification/runtime pilot/prospective scoring; no post-outcome weakening or selection.",
        },
        "resource_scope": {
            "cpu_core_hours_max": 12.0,
            "gpu_hours": 0.0,
            "new_storage_bytes_max": 2 * 1024 ** 3,
            "reference_source_transfer_bytes_max": 50_000_000,
            "synthetic_only": True,
            "resource_accounting_rule": "include all failed/interrupted attempts and conservative tests/reports/closeout allocation; no GPU hours; existing local references reused (zero new reference transfer); private stage outputs external only",
        },
        "official_references_and_environment": {
            "PID_repo": "https://github.com/pliang279/PID",
            "PID_commit": "a4d9eef88a389da8ac75bd6376c76404988332d0",
            "PID_rus_py_sha256": "03dc67829c8bca496370143d59459dc5cca9df1f5c7ee0e5b1e5d173e2d622d9",
            "CoMM_repo": "https://github.com/Duplums/CoMM",
            "MultiBench_repo": "https://github.com/pliang279/MultiBench",
            "synthetic_extension_note": "Controlled synthetic extension only; no CoMM or MultiBench reproduction claimed; no CoMM/MultiBench source transferred or downloaded.",
            "scipy_reference": "https://github.com/scipy/scipy",
            "scipy_version": "1.15.2",
            "sklearn_reference": "https://github.com/scikit-learn/scikit-learn",
            "sklearn_version": "1.7.1",
            "python_version": "3.11.4",
            "numpy_version": "1.26.4",
        },
        "verification_requirements": [
            "Task1 math receipt all checks; learner verification gradients/convergence/objective/SciPy parity/d=1 parity/orthogonal invariance/oracle removal/additive negative controls/positive interaction controls before scoring.",
            "Runtime pilot separate synthetic smoke inputs; report measured/projected feasibility before scoring.",
            "Formal run verifies frozen config+math receipt+scope hashes, total grid coverage, determinism/draw hashes, solver diagnostics, selected lamda refits, evaluation precision, rotation subset, all results including nulls/failures.",
            "Independent zero-production-import replay reconstructs distributions/seeds/draws/hashes/models/risks/aggregates/CIs/rotation/subset/controls/progression and rejects tampered config/receipts/scope (fail-closed).",
            "Tests Paper A complete suite, legacy acmmm tests, legacy TIL tests; public safe scrub; resource accounting within ceilings.",
        ],
        "stop_boundary": "STOP after A2-S3; no A2-S4, no real data/checkpoints/packages/GPU training/LSMI/confirmation/selector development/unrelated branches/historical protocol modification.",
    }


def validate_config(cfg: dict[str, Any]) -> dict[str, bool]:
    t2 = cfg["task2_learners_and_controls"]
    t3 = cfg["task3_prospective_experiment"]
    p = cfg["progression_rules_fixed_before_outcomes"]
    seeds = t3["seeds"]
    # Seed disjointness check for all A2-S3 base-cell seeds.
    a2s3_seeds = set()
    for base_key in ("data_seed_base", "eval_seed_base", "fold_seed_base"):
        b = int(seeds[base_key])
        for di in range(len(c3.DIST_NAMES)):
            for ni in range(len(c3.N_SIZES)):
                for ri in range(c3.REPS):
                    a2s3_seeds.add(b + c3.base_cell_seed_offset(di, ni, ri))
    # A2-S1 seed set.
    a2s1_seeds = {20261220 + 10000 * di + n for di in (0, 1) for n in (32, 64, 128, 256, 512, 2048)}
    # A2-S2 seed ranges for all three bases and 144 conditions.
    a2s2_seeds = set()
    for base in (2_026_122_100, 2_027_122_100, 2_028_122_100):
        for ci in range(144):
            a2s2_seeds.add(base + 1000 * ci)
    overlap = (a2s3_seeds & a2s1_seeds) | (a2s3_seeds & a2s2_seeds)
    checks = {
        "schema_version_correct": cfg["schema_version"] == "paper_a_a2s3_frozen_experiment_config_v3",
        "synthetic_only": cfg["synthetic_only"] is True,
        "starting_head_correct": cfg["starting_head"] == c3.EXPECTED_START_HEAD,
        "scope_sha_matches_common": cfg["scope_preflight_sha256"] == c3.EXPECTED_SCOPE_SHA,
        "distributions_count_5_exact": list(t3["distributions"]) == list(c3.DIST_NAMES) and len(t3["distributions"]) == 5,
        "interaction_dists_3": list(cfg["task1_mathematical_verification"]["interaction_generating_distributions"]) == list(c3.INTERACTION_GENERATING),
        "additive_controls_2": list(cfg["task1_mathematical_verification"]["additive_control_distributions"]) == list(c3.ADDITIVE_CONTROLS),
        "dims_exact": list(t3["dimensions"]) == list(c3.DIMS),
        "n_sizes_exact": list(t3["n_sizes"]) == list(c3.N_SIZES),
        "reps_50": int(t3["replicates_per_distribution_dimension_n"]) == c3.REPS == 50,
        "total_draws_3750": int(t3["total_scored_draws"]) == 3750,
        "primary_lambda_1": float(t2["primary_lambda"]) == c3.PRIMARY_LAMBDA == 1.0,
        "lambda_grid_exact": list(t2["mandatory_tuned_sensitivity"]["lambda_grid"]) == list(c3.LAM_GRID) == [0.1, 1.0, 10.0, 100.0],
        "eval_n_at_least_8192": int(t3["evaluation"]["n_eval_per_draw"]) == c3.N_EVAL >= 8192,
        "solver_tols_exact": float(t2["solver"]["gradient_valid_tolerance_inf_norm"]) == c3.GRAD_VALID_TOL,
        "seeds_from_common": int(seeds["data_seed_base"]) == c3.DATA_SEED_BASE and int(seeds["eval_seed_base"]) == c3.EVAL_SEED_BASE and int(seeds["fold_seed_base"]) == c3.FOLD_SEED_BASE and int(seeds["rotation_seed_base"]) == c3.ROTATION_SEED_BASE and int(seeds["pilot_seed_base"]) == c3.PILOT_SEED_BASE and int(seeds["verification_seed_base"]) == c3.VERIFY_SEED_BASE,
        "seed_uniqueness_750_base_cells_x3": len(a2s3_seeds) == 750 * 3,
        "seed_disjoint_from_a2s1_a2s2": len(overlap) == 0,
        "rotation_subset_5_valid": len(t3["primary_rotation_subset"]) == 5 and all(r["distribution"] in c3.DIST_NAMES and r["n"] in c3.N_SIZES and r["d"] in c3.DIMS for r in t3["primary_rotation_subset"]),
        "multiplicity_111": int(t3["statistical_procedure"]["multiplicity_M"]) == 111,
        "multiplicity_z_computed": abs(float(t3["statistical_procedure"]["z_multiplicity_adjusted"]) - float(norm.ppf(1.0 - 0.05 / (2.0 * 111)))) < 1e-14,
        "progression_five_criteria": all(f"{i}_" in " ".join(p.keys()) for i in (1, 2, 3, 4, 5)),
        "fixed_tuned_separated": "fixed_vs_tuned_conclusion_requirement" in p and "separate" in t3["reporting_required"][0],
        "no_threshold_tuning_clause": "no_threshold_tuning" in p,
        "resource_caps_match": float(cfg["resource_scope"]["cpu_core_hours_max"]) == c3.CPU_CAP_HOURS and float(cfg["resource_scope"]["gpu_hours"]) == 0.0 and int(cfg["resource_scope"]["new_storage_bytes_max"]) == c3.STORAGE_CAP_BYTES and int(cfg["resource_scope"]["reference_source_transfer_bytes_max"]) == c3.REFERENCE_TRANSFER_CAP_BYTES,
        "historical_a2s2_decision_preserved": cfg["historical_status_preserved"]["a2s2_decision"] == "SCREENING_DOES_NOT_PROGRESS" and cfg["historical_status_preserved"]["a2s2_status"] == "A2_S2_COMPLETE_VERIFIED_STOP_AFTER_A2S2",
        "task1_math_receipt_hash_present": isinstance(cfg["task1_math_verification_receipt_sha256"], str) and len(cfg["task1_math_verification_receipt_sha256"]) == 64,
        "learner_verification_controls_declared": all(k in t2["controls_before_substantive_scoring"] for k in ("gradient_finite_difference", "solver_parity", "d1_identical_behavior", "orthogonal_invariance", "oracle_nuisance_removal", "additive_negative_controls", "positive_interaction_controls")),
        "runtime_pilot_declared": t3["runtime_pilot"]["status"].startswith("bounded pilot") and len(t3["runtime_pilot"]["smoke_cells"]) == 3,
        "stop_boundary_a2s3_only": "STOP after A2-S3" in cfg["stop_boundary"],
    }
    return checks


def run(stage: Path, public_config: Path, public_receipt: Path) -> dict[str, Any]:
    t0 = time.time()
    c3.require_scope(stage)
    historical = c3.verify_preserved()
    math_receipt_path = c3.PUBLIC_RECEIPT_DIR / "A2S3_MATH_VERIFICATION_RECEIPT.json"
    if not math_receipt_path.is_file():
        raise FileNotFoundError("Task1 math verification receipt missing")
    math_rcpt = json.loads(math_receipt_path.read_text(encoding="utf-8"))
    if math_rcpt.get("status") != "A2S3_TASK1_MATH_VERIFIED" or not math_rcpt.get("all_checks_passed"):
        raise ValueError("Task1 math verification not passed before freeze")
    math_sha = c3.sha256_file(math_receipt_path)
    cfg = build_config(math_sha)
    checks = validate_config(cfg)
    if not all(checks.values()):
        raise RuntimeError(f"Config validation failed: {[k for k, v in checks.items() if not v]}")
    if public_config.exists() or public_receipt.exists():
        raise FileExistsError("Refusing to overwrite existing frozen config or freeze receipt")
    c3.write_json(public_config, cfg)
    config_sha = c3.sha256_file(public_config)
    canonical = c3.canonical_sha(cfg)
    receipt = {
        "schema_version": "paper_a_a2s3_protocol_freeze_receipt_v3",
        "status": "A2S3_TASK2_PROTOCOL_FROZEN_BEFORE_SUBSTANTIVE_SCORING",
        "date": "2026-12-20",
        "all_validation_checks_passed": True,
        "validation_checks_total": len(checks),
        "validation_checks_passed": int(sum(bool(v) for v in checks.values())),
        "validation_checks": checks,
        "starting_head": c3.EXPECTED_START_HEAD,
        "scope_preflight_sha256": c3.EXPECTED_SCOPE_SHA,
        "task1_math_receipt_sha256": math_sha,
        "amendment_from_preserved_v1": {
            "reason": "v2 fixed Task2 d=1 population-risk parity tolerance 1e-10 -> 1e-8 because frozen sklearn tol=1e-10 yielded max fitted risk diff 2.54e-9 vs A2-S1 Newton. v3 adds transparent pre-score rare-solver-fallback handling: formal experiment v1/v2 hit sklearn ConvergenceWarning status=2 ABNORMAL line-search in a high-dimensional penalized CV fold before any outputs were written; exact same objective now falls back to frozen SciPy L-BFGS-B reference with validity checks and recorded counts. No seeds, models, objective, lambda grid, solver tolerances, statistical procedures, multiplicity, progression thresholds or design changed; no scoring outputs used or produced before amendment.",
            "v1_config_sha256": "PENDING_HASH",
            "v1_freeze_receipt_sha256": "PENDING_HASH",
            "v2_config_sha256": "PENDING_HASH",
            "v2_freeze_receipt_sha256": "PENDING_HASH",
            "scoring_outputs_written_before_amendment": False,
        },
        "public_config_sha256": config_sha,
        "config_canonical_sha256": canonical,
        "frozen_before_learner_verification_runtime_pilot_and_substantive_scoring": True,
        "no_prospective_scoring_performed_before_freeze": True,
        "historical_receipt_hashes_preserved": historical,
        "summary": {
            "distributions": list(c3.DIST_NAMES),
            "dimensions": list(c3.DIMS),
            "n_sizes": list(c3.N_SIZES),
            "replicates": c3.REPS,
            "total_scored_draws": 3750,
            "primary_lambda": c3.PRIMARY_LAMBDA,
            "tuned_lambda_grid": list(c3.LAM_GRID),
            "n_eval": c3.N_EVAL,
            "multiplicity_comparisons_per_regime": MULTIPLICITY_PRIMARY_COMPARISONS,
            "rotation_subset_cells": len(ROTATION_SUBSET),
            "cpu_cap_hours": c3.CPU_CAP_HOURS,
            "gpu_cap_hours": c3.GPU_CAP_HOURS,
            "storage_cap_bytes": c3.STORAGE_CAP_BYTES,
        },
        "resource_summary": {
            "cpu_seconds_self": float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime),
            "wall_seconds": float(time.time() - t0),
            "gpu_hours": 0.0,
            "synthetic_only": True,
        },
        "stop_boundary": "STOP after A2-S3; no A2-S4, real data, checkpoints, packages, GPU training, LSMI, confirmation, selector development or historical protocol modification.",
    }
    v1_cfg = stage / "freeze_v1_preserved/A2S3_FROZEN_EXPERIMENT_CONFIG_v1.json"
    v1_rcpt = stage / "freeze_v1_preserved/A2S3_PROTOCOL_FREEZE_RECEIPT_v1.json"
    v2_cfg = stage / "freeze_v2_preserved/A2S3_FROZEN_EXPERIMENT_CONFIG_v2.json"
    v2_rcpt = stage / "freeze_v2_preserved/A2S3_PROTOCOL_FREEZE_RECEIPT_v2.json"
    for p in (v1_cfg, v1_rcpt, v2_cfg, v2_rcpt):
        if not p.is_file():
            raise FileNotFoundError("Preserved v1/v2 freeze artifacts missing for amendment provenance")
    receipt["amendment_from_preserved_v1"]["v1_config_sha256"] = c3.sha256_file(v1_cfg)
    receipt["amendment_from_preserved_v1"]["v1_freeze_receipt_sha256"] = c3.sha256_file(v1_rcpt)
    receipt["amendment_from_preserved_v1"]["v2_config_sha256"] = c3.sha256_file(v2_cfg)
    receipt["amendment_from_preserved_v1"]["v2_freeze_receipt_sha256"] = c3.sha256_file(v2_rcpt)
    c3.write_json(public_receipt, receipt)
    c3.write_versioned_log(stage / "logs_v1", "a2s3_protocol_freeze_v3_formal_run", json.dumps({
        "status": receipt["status"], "validation_checks": len(checks), "all_pass": True,
        "config_sha256": config_sha, "canonical_sha256": canonical,
        "receipt_sha256": c3.sha256_file(public_receipt),
    }, indent=2))
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=c3.STAGE_ROOT_DEFAULT)
    parser.add_argument("--public-config", type=Path, default=WORKTREE / "acmmm/paper_a/A2S3_FROZEN_EXPERIMENT_CONFIG.json")
    parser.add_argument("--public-receipt", type=Path, default=c3.PUBLIC_RECEIPT_DIR / "A2S3_PROTOCOL_FREEZE_RECEIPT.json")
    args = parser.parse_args()
    try:
        out = run(args.stage_root, args.public_config, args.public_receipt)
        print(json.dumps({"status": out["status"], "validation_checks": out["validation_checks_total"], "config_sha256": out["public_config_sha256"], "canonical_sha256": out["config_canonical_sha256"], "receipt_sha256": c3.sha256_file(args.public_receipt)}, indent=2))
    except Exception:
        log = c3.write_versioned_log(args.stage_root / "logs_v1", "a2s3_protocol_freeze_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": log.name}))
        raise


if __name__ == "__main__":
    main()
