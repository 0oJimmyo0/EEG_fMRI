"""A2-S1 Part C/D pre-score protocol freeze.

Freezes the complete simulation/verification protocol before any practical
ordinary-logistic scoring: models, centered coding, penalty convention, single-class
fallback, optimization/convergence/parity rules, randomness/seeds/replication,
exact population NLL evaluation, paired uncertainty/simultaneous intervals,
reversal frequency, expected selection regret, failure/resource rules, progression
thresholds and Part D grid. Writes a public configuration JSON + public receipt.
Synthetic-only; no real data.
"""

from __future__ import annotations

import argparse
import json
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
from acmmm.paper_a import a2s1_common as common  # noqa: E402


def build_config() -> dict[str, Any]:
    return {
        "schema_version": "paper_a_a2s1_frozen_experiment_config_v1",
        "stage": "A2-S1 Matched-PID Fusion Selection Counterexamples and Finite-Sample Verification",
        "date": "2026-12-20",
        "starting_head": common.EXPECTED_START_HEAD,
        "scope_preflight_sha256": common.EXPECTED_SCOPE_PREFLIGHT_SHA,
        "synthetic_only": True,
        "prohibitions": [
            "no real datasets/participants/benchmark payloads",
            "no new checkpoints, backbone training, package installation, GPU work",
            "no LSMI refits, Hateful Memes acquisition, MUStARD scoring, CREMA-D confirmation, A2-S2, selector development, TIL-2",
            "no modification or execution of the historical A2-P prospective protocol",
            "no modification of historical Gate I/Gate D/A2-L/A2-M/A2-H/TIL-2 decisions or artifacts",
        ],
        "historical_status_preserved": {
            "gate_i": "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET",
            "gate_d_scientifically_established": False,
            "a2l_final_classification": "NOT_QUALIFIED",
            "a2m_classification": "PARTIALLY_READY",
            "a2h_classification": "PARTIALLY_READY",
            "til2_blocked": True,
        },
        "future_correction_requirements_recorded_not_executed": {
            "historical_a2p_prospective_protocol_modified_or_executed": False,
            "emap_sign_interpretation_discrepancy": "Record for future correction before any reuse: the A2-P prospective protocol's EMAP selector text defines gap as projected predictor risk minus frozen additive comparator risk and says positive gap favors projected predictor; that sign convention must be re-verified against the actual EMAP implementation/calibration objective before any future use. No historical protocol edit/execution in A2-S1; no EMAP computation is performed here.",
            "dataset_level_pid_candidate_ranking_ambiguity": "Record for future correction before any reuse: official PID `synthetic/model_selection/analysis.ipynb` applies PID decomposition to dataset-level/clustered test distributions (`P` from clustered `(X1,X2,Y)`), while candidate-ranking use in A2-P mixes dataset-level PID profiles with method-level candidate scores. The exact object ranked (dataset profile vs per-candidate method PID) and aggregation must be clarified/frozen in a future protocol; no historical A2-P protocol edit/execution in A2-S1.",
        },
        "primary_pair": {
            "t": common.PRIMARY_T,
            "u": common.PRIMARY_U,
            "P_symmetric_root_equation": "H_P(Y|X1,X2)=H_Q(Y|X1,X2) on s in (0.5,0.75); unique root s=0.5261384521848657",
            "s_root": 0.5261384521848657,
        },
        "part_a_math_verification_protocol": {
            "root_interval": [0.5, 0.75],
            "analytic_matched_profile_residual_tol_nats": common.ANALYTIC_MATCHED_PROFILE_TOL,
            "official_solver_policy": "reuse existing E1C official PID ECOS primary max_iters=10000 + CLARABEL crosscheck/fallback; SCS never invoked; existing constraints/identity/agreement gates; solver deviations recorded separately",
            "required_checks": [
                "full support valid distributions",
                "identical modality-target marginals",
                "all four population BROJA PID components equal analytically and official residual <=1e-7",
                "P additive conditional-logit contrast zero and zero excess risk",
                "Q strictly nonzero log-odds interaction contrast and positive additive excess risk",
                "population saturated conditional entropy vs additive minimum NLL verified with independent optimizer",
            ],
        },
        "part_b_analytical_reference_protocol": {
            "n_sizes": list(common.N_SIZES),
            "learner_A": "pool diagonal cells (00,11) by correct-vs-incorrect target; theta_hat=(C+1)/(M+2) Beta(1,1) smoothing; impose complementary diagonal predictions q(correct|00)=q(correct|11)=theta_hat and predict 0.5 off-diagonal",
            "learner_B": "independently estimate each cell conditional probability with Beta(1,1) smoothing q=(K+1)/(N+2)",
            "exact_evaluation": "exact binomial/beta expectations over training counts with stable log-sum-exp; no sampled test set",
            "monte_carlo_replay": {"reps_per_condition": 1_000_000, "seed_formula": "20261220 + 1009*condition_index (P n=32 index 0, P n=64 index1, ..., Q n=2048 index11)", "agreement_rule": "|MC-exact| <= max(5*MC_SE, 1e-4) and <= 1e-3 nats"},
            "selector_regret_protocol": "selector observes only exact complete population BROJA PID profile and n; deterministic and randomized worst-case expected-regret lower bounds computed at each common n using exact expected learner risks; no raw samples/statistics assumed",
            "A_additional_symmetry_restriction": "single pooled Beta(1,1)-smoothed diagonal-correctness parameter plus complementary diagonal predictions and fixed off-diagonal 0.5; not an unrestricted additive learner",
        },
        "part_c_practical_protocol": {
            "distributions": {"P": "primary symmetric entropy-matched s root", "Q": "t=0.53,u=0.69"},
            "n_sizes": list(common.N_SIZES),
            "replicates_per_distribution_n": 2000,
            "paired_between_learners": True,
            "randomness": {
                "generator": "numpy.random.default_rng PCG64",
                "draw_mechanism": "iid multinomial sufficient counts shape (2000,8) from exact 2x2x2 probabilities per distribution,n via rng.multinomial(n, probs_flat, size=2000)",
                "seed_formula": "20261220 + 10000*dist_index + n; dist_index P=0, Q=1; n in [32,64,128,256,512,2048]",
                "numpy_environment": "native_preproc environment NumPy 1.26.4 pinned for simulation; independent replay checks exact arrays/hashes and re-fit parity",
                "same_draws_used_for_all_lambdas_and_both_learners": True,
            },
            "models": {
                "centered_binary_coding": "z1=2*x1-1 in {-1,+1}, z2=2*x2-1 in {-1,+1}; identical coding for both models; interaction z1*z2",
                "A_ordinary_additive_logistic": "features [1, z1, z2]; intercept beta0 + slopes (beta1,beta2); unpenalized intercept",
                "B_interaction_logistic": "features [1, z1, z2, z1*z2]; intercept beta0 + slopes (beta1,beta2,beta12); unpenalized intercept",
                "objective": "J_lambda(theta)=sum_i NLL_i(theta) + (lambda/2)*||slope_parameters||^2_2, intercept unpenalized; squared L2 on all nonintercept coefficients of the model",
                "primary_lambda": 1.0,
                "secondary_sensitivity_lambdas": [0.1, 10.0],
                "no_outcome_dependent_tuning": True,
                "single_class_draw_fallback": {
                    "condition": "all n training labels identical (all Y=0 or all Y=1), separately for either model/lambda",
                    "common_fallback": "both learners use intercept-only Beta(1,1) smoothed predictor: beta0=log((n1+1)/(n0+1)) (= -log(n+1) for all-zero, +log(n+1) for all-one), all nonintercept coefficients exactly 0",
                    "frequency_recorded": True,
                    "not_a_solver_failure": True,
                },
            },
            "optimization": {
                "primary_algorithm": "deterministic damped Newton-Raphson from theta=0 with analytic gradient/Hessian and backtracking line search on regularized objective; stable log-sigmoid/softplus; solve linear systems with numpy.linalg.solve",
                "convergence_criterion": "max abs gradient <= 1e-9 and finite objective/parameters; Hessian positive definite for every non-fallback fit; max iterations 200",
                "failure_rule": "any non-finite count/objective/gradient, line-search failure, non-convergence, singular Hessian or parity mismatch aborts the whole frozen run before reporting/using partial results; preserve failure log and count attempt; no silent dropping of draws",
                "independent_verification": "representative deterministic subset: for every distribution,n,lambda include draw indices 0..4 plus draw with largest primary paired absolute risk gap and draw with largest gradient norm; compare fitted objective/gradient/parameters against SciPy 1.15.2 optimize.minimize L-BFGS-B analytic gradient (objective <=1e-9, max param diff <=1e-5, gradient <=1e-8); also finite-difference gradient check on a representative fit",
                "objective_gradient_convergence_checks": "record per-condition max gradient, max iterations, all finite; decline/abort on violations",
            },
            "risk_evaluation": {
                "population_nll": "for each fitted draw evaluate exact expected population NLL sum_{x,y} P_true(x,y) * (-log q_model(y|x; theta_hat)) on all four cells using known P/Q; no sampled test set",
                "paired_difference_definition": "d_i = R_B_i - R_A_i on identical training draw i within each distribution,n,lambda; positive d means A better",
                "primary_analysis_conditions": "lambda=1.0, both distributions, all six n = 12 primary distribution x n paired comparisons",
                "sensitivity_conditions": "lambda in {0.1,10.0} with identical frozen evaluation and fixed multipliers; no tuning selection",
            },
            "uncertainty_and_intervals": {
                "monte_carlo_error": "paired sample SD(d_i, ddof=1)/sqrt(2000) and per-learner SE(sd/sqrt(2000))",
                "individual_95_interval": "mean +/- t_{0.975,1999} * paired SE",
                "simultaneous_95_intervals": "Bonferroni family of all 12 primary lambda=1 distribution x n paired mean differences (P/Q x six n), using t_{1-0.05/(2*12), 1999} times paired SE; report both individual and simultaneous intervals",
                "sensitivity_intervals": "report individual 95% intervals and Bonferroni simultaneous intervals across 24 sensitivity distribution x n comparisons for each sensitivity lambda separately; no outcome-based selection",
            },
            "reversal_frequency_definition": "at each n (lambda=1 primary), with independent training draws per distribution but replicate index paired 0..1999, count fraction of replicate pairs where (draw-level R_A<R_B on P) AND (R_A>R_B on Q) (the primary reversal orientation A-better-P/B-better-Q); also report P(A beats B) on P and Q separately; no estimator/selector development or tuning",
            "expected_selection_regret_definition": {
                "selector_information": "selector observes only exact complete population PID profile and n; must choose same fixed learner (or fixed A/B mixing probability) for P and Q; no raw samples or other statistics",
                "per_distribution_fixed_learner_regret": "for d in {P,Q}, R_fixed_L(d,n)=mean(R_L_i over 2000 draws); regret_A(d,n)=max(0, R_A-R_B), regret_B(d,n)=max(0, R_B-R_A)",
                "deterministic_minimax_worst_case_regret": "min over fixed action L in {A,B} of max(regret_L(P,n), regret_L(Q,n)) using 2000-draw MC means",
                "randomized_minimax_worst_case_regret": "min over mixing probability alpha on A in [0,1] of max((1-alpha)*regret_A? formal: expected regret under P=(1-alpha)*regret_B(P? if A preferred P) general formula using mean risk gaps; compute by exact convex minimization/equalizer of linear regrets over alpha partition; report alpha* and minimax value",
                "note": "computed empirically from MC means (Monte Carlo uncertainty of mean risks reported); no new selector/algorithm is developed or tuned",
            },
            "verification_and_controls": {
                "positive_controls": [
                    "population additive P has equal minimum NLL for model A and interaction model B with beta12=0 and zero excess risk; model A risk at fitted population optimum equals conditional entropy",
                    "population Q interaction model B attains saturated conditional entropy and strictly lowers NLL vs model A by 0.086292 nats",
                    "exact oracle risk arithmetic and single-class fallback behavior verified in automated tests",
                ],
                "negative_controls": [
                    "malformed distributions (non-full-support, wrong shape, non-unit sum), invalid n/lambda, malformed counts fail closed",
                    "invalid/foreign feature coding or mismatched theta dimension rejected",
                    "determinism: repeat simulation draw-generation/fit on fixed subset reproduces exact same parameters/risks",
                ],
                "numerical_parity": "SciPy independent optimizer representative subset and finite-difference gradient check; numerical equality only from verified tolerances, not manufactured",
            },
            "resource_estimate_and_stop_rule": {
                "expected_cpu_core_hours": "<0.5 (well below 8.0 cap)",
                "expected_storage_bytes": "<50 MB (well below 1 GiB cap)",
                "if_design_exceeds_cap": "stop before partial results are used to change experimental design; include failed/interrupted attempts in resource accounting",
            },
        },
        "part_d_grid_protocol": {
            "grid_t": list(common.GRID_T),
            "grid_u": list(common.GRID_U),
            "root_solver": "for each (t,u) solve symmetric P root on s in (0.5,0.75) of H_P=H_Q(t,u); record infeasible roots explicitly as null/reason and do not substitute grid values",
            "analytical_checks": "full support, identical modality-target marginals, exact analytic BROJA R/U/S equality, additive risk P=0, Q excess risk, official PID verification residual <=1e-7 and solver gates for all valid pairs",
            "analytical_reference_finite_sample": "compute exact learners A/B expected NLL for all six n and deterministic/randomized selector regret bounds for every valid pair; reuse primary pair results; no additional ordinary-logistic simulations required in A2-S1 grid stage",
            "primary_pair_reuse": "t=0.53,u=0.69 results reused from primary A/B receipts, not recomputed with different conventions; grid includes it as consistency check",
        },
        "progression_rules_fixed_before_outcomes": {
            "1_population_matched_pid_nonidentifiability": "established if matched-profile verification residual <=1e-7 nats, primary additive gap separation |excess_Q-excess_P| >=0.05 nats, and at least two valid distinct matched pairs (primary plus at least one distinct grid pair) satisfy analytic equality/additivity checks; else rejected/inconclusive as reported",
            "2_symmetry_constrained_finite_sample_reversal": "established if exact analytical-reference expected risks (learners A/B) have opposite optimal learner choices at a common n, with positive advantages each direction; values/uncertainty reported; else rejected",
            "3_ordinary_logistic_reversal": "primary practical progression established if at a common n (lambda=1 primary) paired expected-risk signs are opposite across P/Q, relevant Bonferroni simultaneous 95% intervals exclude zero, and absolute expected advantages >=0.005 nats in each direction; inconclusive if sign reversal occurs but intervals/criteria fail; rejected if no opposite-sign reversal at any common n; thresholds never changed after outcomes",
            "4_generality_grid": "report number/identity of valid pairs, infeasible roots, matched PID residual, additive gap, analytic-reference reversal at common n(s), and whether population progression >=2 valid distinct pairs satisfied; no post hoc grid substitution",
            "negative_result_rule": "a negative practical result must not erase a valid population theorem; report all outcomes separately",
        },
        "stop_boundary": "STOP after A2-S1; no A2-S2, selector development, real datasets, checkpoints, training, packages, GPU, LSMI refit, Hateful Memes/MUStARD/CREMA-D confirmation, historical A2-P prospective protocol execution/modification, or TIL-2.",
    }


def validate_config(cfg: dict[str, Any]) -> dict[str, bool]:
    c = cfg["part_c_practical_protocol"]
    checks = {
        "synthetic_only": cfg["synthetic_only"] is True,
        "historical_preserved": cfg["historical_status_preserved"]["gate_i"] == "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET" and cfg["historical_status_preserved"]["gate_d_scientifically_established"] is False and cfg["historical_status_preserved"]["a2l_final_classification"] == "NOT_QUALIFIED",
        "future_corrections_recorded_not_executed": cfg["future_correction_requirements_recorded_not_executed"]["historical_a2p_prospective_protocol_modified_or_executed"] is False and "EMAP" in cfg["future_correction_requirements_recorded_not_executed"]["emap_sign_interpretation_discrepancy"] and "analysis.ipynb" in cfg["future_correction_requirements_recorded_not_executed"]["dataset_level_pid_candidate_ranking_ambiguity"],
        "n_sizes_exact": list(c["n_sizes"]) == [32, 64, 128, 256, 512, 2048],
        "replicates_2000": c["replicates_per_distribution_n"] == 2000,
        "paired_between_learners": c["paired_between_learners"] is True,
        "centered_coding_defined": "z1=2*x1-1" in c["models"]["centered_binary_coding"] and "z1*z2" in c["models"]["centered_binary_coding"],
        "models_defined": "features [1, z1, z2]" in c["models"]["A_ordinary_additive_logistic"] and "features [1, z1, z2, z1*z2]" in c["models"]["B_interaction_logistic"],
        "objective_summed_nll_plus_half_l2": "J_lambda(theta)=sum_i NLL_i(theta) + (lambda/2)*||slope_parameters||^2_2" in c["models"]["objective"] and c["models"]["primary_lambda"] == 1.0,
        "secondary_lambdas": c["models"]["secondary_sensitivity_lambdas"] == [0.1, 10.0],
        "unpenalized_intercept": "unpenalized intercept" in c["models"]["objective"].lower() or "intercept unpenalized" in c["models"]["objective"],
        "single_class_fallback_predeclared": "beta0=log((n1+1)/(n0+1))" in c["models"]["single_class_draw_fallback"]["common_fallback"],
        "optimization_convergence_and_failure_rules": "<= 1e-9" in c["optimization"]["convergence_criterion"] and "aborts the whole frozen run" in c["optimization"]["failure_rule"],
        "independent_scipy_verification_defined": "SciPy" in c["optimization"]["independent_verification"] and "<=1e-9" in c["optimization"]["independent_verification"],
        "randomness_seed_formula_defined": "20261220 + 10000*dist_index + n" in c["randomness"]["seed_formula"],
        "paired_difference_definition": c["risk_evaluation"]["paired_difference_definition"].startswith("d_i = R_B_i - R_A_i"),
        "simultaneous_intervals_family_12": "Bonferroni family of all 12" in c["uncertainty_and_intervals"]["simultaneous_95_intervals"],
        "reversal_frequency_defined": "R_A<R_B on P" in c["reversal_frequency_definition"] and "R_A>R_B on Q" in c["reversal_frequency_definition"],
        "expected_selection_regret_defined": "selector observes only exact complete population PID profile and n" in c["expected_selection_regret_definition"]["selector_information"],
        "resource_stop_rule": "stop before partial results are used to change experimental design" in c["resource_estimate_and_stop_rule"]["if_design_exceeds_cap"],
        "grid_frozen": list(cfg["part_d_grid_protocol"]["grid_t"]) == [0.52, 0.53, 0.54, 0.55] and list(cfg["part_d_grid_protocol"]["grid_u"]) == [0.65, 0.67, 0.69, 0.71] and "infeasible roots explicitly" in cfg["part_d_grid_protocol"]["root_solver"],
        "progression_thresholds_fixed": ">=0.05" in cfg["progression_rules_fixed_before_outcomes"]["1_population_matched_pid_nonidentifiability"] and ">=0.005" in cfg["progression_rules_fixed_before_outcomes"]["3_ordinary_logistic_reversal"],
        "stop_boundary_present": cfg["stop_boundary"].startswith("STOP after A2-S1"),
    }
    return checks


def run(stage: Path, public_receipt: Path, public_config: Path) -> dict[str, Any]:
    t0 = time.time()
    common.require_scope(stage)
    historical = common.check_preserved_history()
    cfg = build_config()
    vchecks = validate_config(cfg)
    if not all(vchecks.values()):
        raise RuntimeError(f"Frozen config validation failed: {[k for k, v in vchecks.items() if not v]}")
    cfg_sha = common.canonical_sha(cfg)
    if public_config.exists() or public_receipt.exists():
        raise FileExistsError("Refusing to overwrite frozen config/receipt")
    public_config.parent.mkdir(parents=True, exist_ok=True)
    public_config.write_text(json.dumps(common.json_safe(cfg), indent=2), encoding="utf-8")
    cfg_file_sha = common.sha256_file(public_config)
    cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
    wall = float(time.time() - t0)
    private = {
        "schema_version": "paper_a_a2s1_protocol_freeze_private_v1",
        "status": "A2S1_PART_C_D_PROTOCOL_FROZEN_BEFORE_PRACTICAL_SCORING",
        "date": "2026-12-20",
        "starting_head": common.EXPECTED_START_HEAD,
        "scope_preflight_sha256": common.EXPECTED_SCOPE_PREFLIGHT_SHA,
        "config": cfg,
        "config_canonical_sha256": cfg_sha,
        "public_config_path_relative": "acmmm/paper_a/A2S1_FROZEN_EXPERIMENT_CONFIG.json",
        "public_config_sha256": cfg_file_sha,
        "validation_checks": vchecks,
        "all_validation_checks_passed": True,
        "historical_preserved_hashes": historical,
        "python_version": platform.python_version(),
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
        "gpu_hours": 0.0,
    }
    priv = stage / "freeze_v1/protocol_freeze_private_v1.json"
    if priv.exists():
        raise FileExistsError("Refusing to overwrite protocol freeze private result")
    common.write_json(priv, private)
    public = {
        "schema_version": "paper_a_a2s1_protocol_freeze_receipt_v1",
        "status": "A2S1_PART_C_D_PROTOCOL_FROZEN_BEFORE_PRACTICAL_SCORING",
        "date": "2026-12-20",
        "starting_head": common.EXPECTED_START_HEAD,
        "scope_preflight_sha256": common.EXPECTED_SCOPE_PREFLIGHT_SHA,
        "public_config_path_relative": "acmmm/paper_a/A2S1_FROZEN_EXPERIMENT_CONFIG.json",
        "public_config_sha256": cfg_file_sha,
        "config_canonical_sha256": cfg_sha,
        "validation_checks": vchecks,
        "all_validation_checks_passed": True,
        "historical_preserved_hashes": historical,
        "frozen_before_any_part_c_scoring": True,
        "synthetic_only": True,
        "no_historical_protocol_execution_or_real_data": True,
        "gpu_hours": 0.0,
        "private_results_sha256": common.sha256_file(priv),
        "private_artifact_namespace": "acmmm-data/paper_a-a2s1/freeze_v1",
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
    }
    public_receipt.parent.mkdir(parents=True, exist_ok=True)
    public_receipt.write_text(json.dumps(common.json_safe(public), indent=2), encoding="utf-8")
    log = common.write_versioned_log(stage / "logs_v1", "a2s1_protocol_freeze_formal_run", json.dumps({
        "status": public["status"],
        "public_config_sha256": cfg_file_sha,
        "config_canonical_sha256": cfg_sha,
        "all_validation_checks_passed": True,
        "public_receipt_sha256": common.sha256_file(public_receipt),
        "private_results_sha256": public["private_results_sha256"],
        "cpu_seconds_self": cpu_self,
        "wall_seconds": wall,
    }, indent=2))
    print(json.dumps({
        "status": public["status"],
        "public_config_sha256": cfg_file_sha,
        "config_canonical_sha256": cfg_sha,
        "validation_checks_passed": len(vchecks),
        "all_validation_checks_passed": True,
        "public_receipt_sha256": common.sha256_file(public_receipt),
        "private_results_sha256": public["private_results_sha256"],
        "cpu_seconds_self": cpu_self,
        "wall_seconds": wall,
        "log": str(log),
    }, indent=2))
    return public


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=common.STAGE_ROOT_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=common.PUBLIC_RECEIPT_DIR / "A2S1_PROTOCOL_FREEZE_RECEIPT.json")
    parser.add_argument("--public-config", type=Path, default=WORKTREE / "acmmm/paper_a/A2S1_FROZEN_EXPERIMENT_CONFIG.json")
    args = parser.parse_args()
    stage = Path(args.stage_root)
    try:
        run(stage, args.public_receipt, args.public_config)
    except Exception:
        p = common.write_versioned_log(stage / "logs_v1", "a2s1_protocol_freeze_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()
