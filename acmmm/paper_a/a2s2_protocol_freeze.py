"""A2-S2 Task 2 pre-score protocol freeze.

Freezes complete experimental design before prospective Task 3 scoring:
condition generation/ordering/seeds, screening estimators and fallback rules,
selector definitions, weighting/aggregation/ties/uncertainty, runtime measurement,
resource accounting and progression thresholds. Writes public config + receipt.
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
from acmmm.paper_a import a2s2_common as c2  # noqa: E402


def build_config(math_receipt_sha: str) -> dict[str, Any]:
    return {
        "schema_version": "paper_a_a2s2_frozen_experiment_config_v1",
        "stage": "A2-S2 Efficient Predictive Interaction Screening",
        "date": "2026-12-20",
        "starting_head": c2.EXPECTED_START_HEAD,
        "scope_preflight_sha256": c2.EXPECTED_SCOPE_SHA,
        "task1_math_verification_receipt_sha256": math_receipt_sha,
        "synthetic_only": True,
        "prohibitions": [
            "no real datasets/participants/benchmark payloads",
            "no new checkpoints or backbone/model training",
            "no new packages/environment modification",
            "no LSMI optimization/refit",
            "no confirmation access",
            "no historical protocol modification/execution",
            "no A2-S3 or unrelated branches",
            "no GPU work",
        ],
        "historical_status_preserved": {
            "gate_i": "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET",
            "gate_d_scientifically_established": False,
            "a2l_final_classification": "NOT_QUALIFIED",
            "a2m_classification": "PARTIALLY_READY",
            "a2h_classification": "PARTIALLY_READY",
            "a2s1_status": "A2_S1_COMPLETE_VERIFIED_STOP_AFTER_A2S1",
            "a2s1_progression": "POPULATION_NONIDENTIFIABILITY_AND_SYMMETRY_REVERSAL_AND_PRACTICAL_REVERSAL_ESTABLISHED",
            "til2_blocked": True,
        },
        "task1_screening_methods": {
            "a2s1_preserved": {
                "centered_binary_coding": "z1=2*x1-1 in {-1,+1}, z2=2*x2-1 in {-1,+1}; identical for both models",
                "A_features": "[1,z1,z2]",
                "B_features": "[1,z1,z2,z1*z2]",
                "objective": "J_lambda(theta)=summed NLL + (lambda/2)*||nonintercept_slopes||^2; intercept unpenalized",
                "primary_lambda": 1.0,
                "parameter_splits": "additive block AA=(intercept,z1,z2) dimension 3; interaction block B=(z1*z2) dimension 1",
            },
            "proposed_one_step": {
                "fitted_solution": "A2-S1 penalized additive solution theta_A at lambda=1; extended theta_B0=(theta_A,0)",
                "interaction_gradient_g": "component of penalized B-objective gradient at theta_B0 wrt beta12; additive block gradient verified <=1e-7",
                "hessian_blocks": "H_BB scalar, H_BA row (1x3), H_AA (3x3), H_AB (3x1), all from penalized B-objective Hessian at theta_B0; H_AA includes lambda on additive slopes, H_BB includes lambda on beta12",
                "effective_curvature": "H_eff = H_BB - H_BA inv(H_AA) H_AB",
                "predicted_improvement": "0.5 * g^T inv(H_eff) g = 0.5 * g^2 / H_eff",
                "complexity_adjusted_rule": "select interaction B iff fit is nonfallback, H_AA finite/PD/condition <=1e12, H_eff finite >1e-10, predicted_improvement finite and strictly > 1.0 summed NLL unit; otherwise fallback select additive A and record reason",
                "experimental_heuristic_note": "Treat as experimental heuristic only; no methodological novelty or statistical guarantee claimed from one-step approximation.",
            },
            "classical_efficient_score_test": {
                "null_fit": "unpenalized additive logistic MLE with intercept,z1,z2; damped Newton max 100 iterations",
                "validity": "mixed classes, >=3 occupied feature rows and rank 3 design, convergence gradient_inf <=1e-7, Hessian min eig >1e-10, max|theta|<=30, max|eta on occupied cells|<=25, fitted p in [1e-9,1-1e-9]",
                "separation_singular_handling": "explicitly flag single class, rank-deficient design, singular Hessian, non-descent/line-search failure, nonconvergence/separation, large coefficients/eta/probability boundary, or nonpositive/nonfinite efficient information; fallback selects additive A, records reason, does not drop draw",
                "score_statistic": "U=g_interaction at unpenalized null MLE; I_eff=H_BB-H_BA inv(H_AA)H_AB using unpenalized B-design Hessian; T=U^2/I_eff; p=chi2.sf(T,1); select B iff p<0.05 (alpha=.05); tie/boundary alpha exact not selection",
                "statement": "classical asymptotic formula implemented as comparator; no statistical guarantee claimed.",
            },
            "aic_bic_explicit_likelihood_conventions": {
                "fits": "A and B full training fits using primary lambda=1 penalized objective",
                "likelihood": "training negative log-likelihood NLL_train(theta)=sum_i [-y_i log sigma(eta_i) - (1-y_i) log(1-sigma(eta_i))] evaluated at fitted regularized estimates, excluding L2 penalty term",
                "complexity": "k_A=3, k_B=4 including intercept",
                "AIC": "AIC_model = 2*NLL_train + 2*k_model; select B iff AIC_B < AIC_A (exact tie selects additive A)",
                "BIC": "BIC_model = 2*NLL_train + k_model*ln(n); select B iff BIC_B < BIC_A (exact tie selects additive A)",
                "note": "Explicit convention uses regularized primary-lambda estimates with unpenalized likelihood evaluation; not claimed exact unpenalized MLE AIC/BIC.",
            },
            "five_fold_stratified_cv": {
                "folds": "K=5 stratified by binary label Y using training observations only; within each class randomly permute indices with per-condition fold RNG and assign fold_id=rank mod 5; fold assignment deterministic and frozen",
                "fits": "within each fold fit both A and B on the other 4 folds using primary lambda=1 penalized objective (A2-S1 fallback per fold if single class)",
                "criterion": "sum held-out fold training-observation NLL for each model; select B iff total_CV_NLL_B < total_CV_NLL_A (exact tie additive A)",
            },
            "modality_agreement_heuristic": {
                "definition": "training-only empirical input modality agreement A_hat=(1/n) sum 1[X1_i==X2_i] (equivalently fraction diagonal cells 00 or 11 using training observations only)",
                "threshold": 0.65,
                "rule": "select interaction B iff A_hat > 0.65; otherwise additive A; treat threshold as A2-S1-informed diagnostic only",
            },
            "random_50_50": {
                "definition": "fair independent coin on training draw only: rng=default_rng(RANDOM_SELECTOR_SEED_BASE+1000*condition_index), rng.integers(0,2,size=500) sequential; 0->additive A, 1->interaction B; unbiased 50/50",
                "seed_base": c2.RANDOM_SELECTOR_SEED_BASE,
            },
            "fixed_policies": {"always_additive": "select A always", "always_interaction": "select B always"},
            "final_refit_and_evaluation": "all selectors receive training observations only; after selection, refit selected candidate on identical full training draw using primary lambda=1 penalized objective; evaluate exact population NLL sum_{x,y} P_true(x,y)*(-log q_sel(y|x;theta_sel)) for each draw; oracle risk min(R_A,R_B) used only retrospectively; no population probabilities/generator identity/evaluation outcomes given to selectors",
            "single_class_common_fallback": "for any penalized fit (full, fold, diagnostic, final refit) with all labels identical, use intercept-only Beta(1,1) smoothed theta0=log((n1+1)/(n0+1)), all slopes 0, exactly as A2-S1; record frequency; not solver failure. Score-test and proposed diagnostics additionally fall back to additive A on single-class and record reason.",
        },
        "task2_experimental_design": {
            "families": {
                "a2s1_matched": {
                    "pairs": "all 16 A2-S1 Part D grid pairs (t in {0.52,0.53,0.54,0.55}, u in {0.65,0.67,0.69,0.71}), each pair produces symmetric entropy-matched P distribution and original Q(t,u) distribution (32 distributions total)",
                    "pair_order": "t outer ascending, u inner ascending; within pair distribution order P then Q; n order [32,128,512]; sequential condition_index 0..95",
                    "family_weight_total": 0.5,
                    "distribution_weight_within_family": "each of 32 distributions weight 0.5/32; each n equal 1/3 within distribution; cell weight 0.5/(32*3)",
                },
                "independent_generator": {
                    "input_distribution": "X1,X2 in {-1,+1} balanced marginals, correlation rho in {0,0.5}: P(same)=(1+rho)/4 each diagonal, P(diff)=(1-rho)/4 each off-diagonal; identical input dependence across all beta/gamma for fixed rho",
                    "logit": "logit P(Y=1|X1,X2)=beta*(X1+X2)+gamma*X1*X2",
                    "grid": "rho in {0,0.5}, beta in {0,1}, gamma in {0,0.5,1,2}; 16 distributions total (includes additive, pure interaction, mixed and null controls)",
                    "distribution_order": "rho outer ascending, beta middle ascending, gamma inner ascending; n order [32,128,512]; sequential condition_index 96..143",
                    "family_weight_total": 0.5,
                    "distribution_weight_within_family": "each of 16 distributions weight 0.5/16; each n equal 1/3 within distribution; cell weight 0.5/(16*3)",
                },
            },
            "n_sizes": [32, 128, 512],
            "replicates_per_condition": 500,
            "paired_design": "all selectors share the same 500 independent training draws within each condition; condition draws independent across conditions; fixed policies and diagnostics paired within draw",
            "fresh_deterministic_seeds": {
                "draw_seed_formula": "np.random.default_rng(DRAW_SEED_BASE + 1000*condition_index).multinomial(n, P_flat, size=500); DRAW_SEED_BASE=2026122100; independent of A2-S1 (A2-S1 seeds ~20261220..20273268)",
                "fold_seed_formula": "np.random.default_rng(FOLD_SEED_BASE + 1000*condition_index); FOLD_SEED_BASE=2027122100; used sequentially for draw=0..499 stratified permutations",
                "random_selector_seed_formula": "np.random.default_rng(RANDOM_SELECTOR_SEED_BASE + 1000*condition_index); base=2028122100; integers(0,2,size=500) sequential",
                "overlap_check": "all three bases separated by >=1,000,000 and >2e9 away from A2-S1 seed values; assert all 144*3 condition seeds unique and disjoint from A2-S1 seed ranges",
            },
        },
        "task3_selectors": [
            "always_additive", "always_interaction", "random_50_50", "agreement_threshold_0.65",
            "classical_efficient_score_alpha_0.05", "aic", "bic", "five_fold_stratified_cv", "proposed_one_step_complexity_adjusted",
        ],
        "aggregation_uncertainty_runtime": {
            "primary_aggregate_weights": "sum over all 144 conditions with each family total weight 0.5, equal distribution weight within family and equal n weight within distribution; cell weights a2s1=0.5/96 and independent=0.5/48; sum=1",
            "per_family_weights": "normalize weights within each family to sum 1 (family A2-S1 96 conditions; independent generator 48 conditions)",
            "per_n_weights": "within each family and fixed n normalize distribution weights to sum 1; report family x n table and overall n (0.5 family each)",
            "additive_control_false_positive_definition": "report separately: generator additive controls beta=1,gamma=0 (6 conditions rho x n; equal weight), generator null controls beta=0,gamma=0 (6 conditions), and A2-S1 P distributions (48 conditions true additive); false positive = selector chooses B",
            "per_generator_breakdown": "report equal-n averages for each (rho,beta,gamma) cell and family/n summaries; report A2-S1 P vs Q separately",
            "paired_difference_and_uncertainty": "for metric/difference D_{c,i} and weight set w_c summing 1: aggregate mean=sum_c w_c*mean_i D; stratified paired Monte Carlo variance=sum_c w_c^2*Var_i(D_c)/500 (sample variance ddof=1); paired 95% CI=mean +/- z_0.975*SE with z_0.975=1.959963984540054; same formula for binary selection frequency/regret/NLL differences; no significance claim beyond simulation conditions",
            "task_variation_separation": "report between-condition mean range/SD/quantiles descriptively separately from simulation 95% CI; CIs quantify finite 500-draw simulation uncertainty for frozen synthetic conditions, not generalization across real tasks",
            "expected_selection_regret": "per draw regret=risk_selected - min(risk_A,risk_B) using exact population NLL of final refit selected candidate and full-draw reference fits; nonnegative with zero for oracle-optimal choice; aggregate weighted as above",
            "paired_nll_differences": "report for every selector vs CV, always-additive, always-interaction: weighted paired mean NLL difference, SE, 95% CI, per-family and per-n; also raw aggregate expected NLL and regret",
            "runtime_measurement": "time.process_time_ns for CPU core-seconds and time.perf_counter_ns for wall seconds; per selector accumulate diagnostic (all selector-specific training-only computation before final refit) and final refit (actual fitting selected candidate on identical full training draw + exact population risk evaluation) separately and end-to-end=diagnostic+refit; shared simulation cost=data generation/condition provisioning measured separately, reported independently; oracle retrospective risk computation excluded from selector refit timing; speedup primary=cv_end_to_end_cpu/proposed_end_to_end_cpu and also report wall ratio",
            "ties": "all strict comparison rules choose additive A on exact equality; no random tie-breaking",
            "solver_failures": "any nonfinite/unexpected nonconvergence/singularity outside predeclared single-class or score separation/singular fallback aborts entire run before outputs; final-refit selected risk must match corresponding full reference risk within 1e-10; failures/failed attempts preserved and counted",
        },
        "progression_rules_fixed_before_outcomes": {
            "1_lower_aggregate_expected_regret_than_both_fixed": "primary weighted aggregate expected selection regret of proposed one-step strictly lower than both always_additive and always_interaction point estimates (paired CIs reported; no threshold change)",
            "2_excess_nll_vs_cv": "primary weighted paired difference NLL_proposed - NLL_CV has upper endpoint of paired 95% CI <=0.005 nats (two-sided 95% CI upper bound using frozen stratified paired SE formula)",
            "3_speedup_vs_cv": "end-to-end selector CPU core-seconds speedup cv/proposed >=2.0x and wall-clock end-to-end speedup >=2.0x, including final refitting",
            "4_independent_generator_improvement": "on independent generator family (normalized family weights), proposed aggregate expected selection regret strictly lower than both always-additive and always-interaction point estimates",
            "5_verification_checks": "Task1 math verification all checks pass, independent mathematical/implementation/numerical replay VERIFIED, all tests/controls/fail-closed checks pass, resource caps met, historical decisions preserved",
            "labels": {
                "progresses": "SCREENING_PROGRESSES_TO_FUTURE_EVALUATION",
                "not_progresses": "SCREENING_DOES_NOT_PROGRESS",
                "blocker": "PRACTICAL_FEASIBILITY_BLOCKED (only if frozen protocol cannot execute within resource caps; technical defects distinguished from scientific negative results)",
            },
            "no_threshold_tuning": "All thresholds/estimators/selectors/weights/intervals fixed before Task 3; no post-outcome weakening, no selector changes.",
        },
        "resource_scope": {
            "cpu_core_hours_max": 8.0,
            "gpu_hours": 0.0,
            "new_storage_bytes_max": 1024 ** 3,
            "reference_source_transfer_bytes_max": 50_000_000,
            "synthetic_only": True,
            "zero_real_datasets_checkpoints_packages_training_lsmi_confirmation_historical_protocol_a2s3": True,
            "resource_accounting_rule": "include all failed/interrupted attempts and conservative final tests/reports/closeout allocation; if full frozen design cannot fit cap, stop before partial results change design",
        },
        "official_references_and_environment": {
            "PID_pinned_commit": "a4d9eef88a389da8ac75bd6376c76404988332d0",
            "PID_rus_sha256": "03dc67829c8bca496370143d59459dc5cca9df1f5c7ee0e5b1e5d173e2d622d9",
            "scipy_version": "1.15.2",
            "scipy_reference": "https://github.com/scipy/scipy",
            "statsmodels_reference": "https://github.com/statsmodels/statsmodels",
            "statsmodels_available": False,
            "statsmodels_adaptation_note": "statsmodels not installed in existing environments; no packages installed; SciPy established nonlinear/optimization routines and independent parity checks used. Documented adaptation, not official statsmodels execution.",
            "numpy_version": "1.26.4",
            "python_version": "3.11.4",
            "perrone_ay_reference": "https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2015.00035/full",
        },
        "verification_requirements": [
            "Task1 finite-difference gradient/Hessian, batch parity, Schur complement identity, one-step predicted improvement identity, reparameterization/objective scaling, positivity/stability, vectorized fit parity with A2-S1/SciPy, unpenalized score parity and separation/singular controls, null calibration/power controls.",
            "Prospective run confirms final selected refits identical to reference fits within 1e-10 and oracle regret nonnegative; records all solver/fallback counts and timing; draw hashes/seed uniqueness; tests and independent zero-production-import replay with fail-closed tamper checks.",
            "Separate simulation uncertainty from task generalization; report all comparisons regardless outcome including score/AIC/BIC/CV; preserve failures.",
        ],
        "stop_boundary": "STOP after A2-S2; no A2-S3, no new real data/checkpoints/packages/GPU training/LSMI optimization/confirmation/unrelated branches/historical protocol modification.",
    }


def validate_config(cfg: dict[str, Any]) -> dict[str, bool]:
    c = cfg["task2_experimental_design"]
    s = cfg["task1_screening_methods"]
    p = cfg["progression_rules_fixed_before_outcomes"]
    checks = {
        "synthetic_only": cfg["synthetic_only"] is True,
        "historical_preserved": cfg["historical_status_preserved"]["gate_i"] == "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET" and cfg["historical_status_preserved"]["gate_d_scientifically_established"] is False and cfg["historical_status_preserved"]["a2l_final_classification"] == "NOT_QUALIFIED",
        "task1_preserves_a2s1": s["a2s1_preserved"]["primary_lambda"] == 1.0 and "z1=2*x1-1" in s["a2s1_preserved"]["centered_binary_coding"] and "[1,z1,z2,z1*z2]" in s["a2s1_preserved"]["B_features"],
        "one_step_formula_frozen": "0.5 * g^T inv(H_eff) g" in s["proposed_one_step"]["predicted_improvement"] and "strictly > 1.0" in s["proposed_one_step"]["complexity_adjusted_rule"],
        "score_test_alpha_and_fallback": "p<0.05" in s["classical_efficient_score_test"]["score_statistic"] and "fallback selects additive A" in s["classical_efficient_score_test"]["separation_singular_handling"],
        "aic_bic_conventions": "2*NLL_train + 2*k_model" in s["aic_bic_explicit_likelihood_conventions"]["AIC"] and "2*NLL_train + k_model*ln(n)" in s["aic_bic_explicit_likelihood_conventions"]["BIC"],
        "agreement_definition": "X1_i==X2_i" in s["modality_agreement_heuristic"]["definition"] and s["modality_agreement_heuristic"]["threshold"] == 0.65 and "A_hat > 0.65" in s["modality_agreement_heuristic"]["rule"],
        "grid_design": c["families"]["a2s1_matched"]["pair_order"].count("P then Q") == 1 and c["families"]["independent_generator"]["grid"].startswith("rho in {0,0.5}, beta in {0,1}, gamma in {0,0.5,1,2}"),
        "n_and_reps": c["n_sizes"] == [32, 128, 512] and c["replicates_per_condition"] == 500,
        "fresh_seeds": "2026122100" in c["fresh_deterministic_seeds"]["draw_seed_formula"] and "2027122100" in c["fresh_deterministic_seeds"]["fold_seed_formula"] and "2028122100" in c["fresh_deterministic_seeds"]["random_selector_seed_formula"],
        "equal_family_weighting": c["families"]["a2s1_matched"]["family_weight_total"] == 0.5 and c["families"]["independent_generator"]["family_weight_total"] == 0.5 and "0.5/(32*3)" in c["families"]["a2s1_matched"]["distribution_weight_within_family"] and "0.5/(16*3)" in c["families"]["independent_generator"]["distribution_weight_within_family"],
        "all_selectors_listed": len(cfg["task3_selectors"]) == 9 and "proposed_one_step_complexity_adjusted" in cfg["task3_selectors"],
        "uncertainty_and_runtime_frozen": "z_0.975=1.959963984540054" in cfg["aggregation_uncertainty_runtime"]["paired_difference_and_uncertainty"] and "cv_end_to_end_cpu/proposed_end_to_end_cpu" in cfg["aggregation_uncertainty_runtime"]["runtime_measurement"],
        "progression_criteria_exact": "<=0.005" in p["2_excess_nll_vs_cv"] and ">=2.0x" in p["3_speedup_vs_cv"] and "strictly lower than both" in p["1_lower_aggregate_expected_regret_than_both_fixed"] and "strictly lower than both" in p["4_independent_generator_improvement"],
        "resource_caps": cfg["resource_scope"]["cpu_core_hours_max"] == 8.0 and cfg["resource_scope"]["gpu_hours"] == 0.0 and cfg["resource_scope"]["new_storage_bytes_max"] == 1024 ** 3 and cfg["resource_scope"]["reference_source_transfer_bytes_max"] == 50_000_000,
        "stop_boundary": cfg["stop_boundary"].startswith("STOP after A2-S2"),
    }
    return checks


def run(stage: Path, public_receipt: Path, public_config: Path) -> dict[str, Any]:
    t0 = time.time()
    c2.require_scope(stage)
    historical = c2.verify_preserved()
    math_path = c2.PUBLIC_RECEIPT_DIR / "A2S2_MATH_VERIFICATION_RECEIPT.json"
    if not math_path.is_file():
        raise FileNotFoundError("Task1 math verification receipt missing before freeze")
    math = json.loads(math_path.read_text(encoding="utf-8"))
    if math.get("status") != "A2S2_TASK1_SCREENING_METHODS_VERIFIED" or not math.get("all_checks_passed"):
        raise ValueError("Task1 math verification not passed; cannot freeze prospective protocol")
    math_sha = c2.sha256_file(math_path)
    cfg = build_config(math_sha)
    vchecks = validate_config(cfg)
    if not all(vchecks.values()):
        raise RuntimeError(f"Frozen config validation failed: {[k for k, v in vchecks.items() if not v]}")
    cfg_canon = c2.canonical_sha(cfg)
    if public_config.exists() or public_receipt.exists():
        raise FileExistsError("Refusing to overwrite frozen config/receipt")
    public_config.parent.mkdir(parents=True, exist_ok=True)
    public_config.write_text(json.dumps(c2.json_safe(cfg), indent=2), encoding="utf-8")
    cfg_sha = c2.sha256_file(public_config)
    cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
    wall = float(time.time() - t0)
    private = {
        "schema_version": "paper_a_a2s2_protocol_freeze_private_v1",
        "status": "A2S2_TASK2_PROTOCOL_FROZEN_BEFORE_PROSPECTIVE_SCORING",
        "date": "2026-12-20",
        "starting_head": c2.EXPECTED_START_HEAD,
        "scope_preflight_sha256": c2.EXPECTED_SCOPE_SHA,
        "math_verification_receipt_sha256": math_sha,
        "config": cfg,
        "public_config_path_relative": "acmmm/paper_a/A2S2_FROZEN_EXPERIMENT_CONFIG.json",
        "public_config_sha256": cfg_sha,
        "config_canonical_sha256": cfg_canon,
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
    c2.write_json(priv, private)
    public = {
        "schema_version": "paper_a_a2s2_protocol_freeze_receipt_v1",
        "status": "A2S2_TASK2_PROTOCOL_FROZEN_BEFORE_PROSPECTIVE_SCORING",
        "date": "2026-12-20",
        "starting_head": c2.EXPECTED_START_HEAD,
        "scope_preflight_sha256": c2.EXPECTED_SCOPE_SHA,
        "math_verification_receipt_sha256": math_sha,
        "public_config_path_relative": "acmmm/paper_a/A2S2_FROZEN_EXPERIMENT_CONFIG.json",
        "public_config_sha256": cfg_sha,
        "config_canonical_sha256": cfg_canon,
        "validation_checks": vchecks,
        "all_validation_checks_passed": True,
        "historical_preserved_hashes": historical,
        "frozen_before_any_task3_prospective_scoring": True,
        "synthetic_only": True,
        "no_real_data_checkpoints_gpu_or_historical_protocol_execution": True,
        "gpu_hours": 0.0,
        "private_results_sha256": c2.sha256_file(priv),
        "private_artifact_namespace": "acmmm-data/paper_a-a2s2/freeze_v1",
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
    }
    public_receipt.parent.mkdir(parents=True, exist_ok=True)
    public_receipt.write_text(json.dumps(c2.json_safe(public), indent=2), encoding="utf-8")
    log = c2.write_versioned_log(stage / "logs_v1", "a2s2_protocol_freeze_formal_run", json.dumps({
        "status": public["status"],
        "public_config_sha256": cfg_sha,
        "config_canonical_sha256": cfg_canon,
        "all_validation_checks_passed": True,
        "public_receipt_sha256": c2.sha256_file(public_receipt),
        "private_results_sha256": public["private_results_sha256"],
        "cpu_seconds_self": cpu_self,
        "wall_seconds": wall,
    }, indent=2))
    print(json.dumps({
        "status": public["status"],
        "public_config_sha256": cfg_sha,
        "config_canonical_sha256": cfg_canon,
        "validation_checks_passed": len(vchecks),
        "all_validation_checks_passed": True,
        "public_receipt_sha256": c2.sha256_file(public_receipt),
        "private_results_sha256": public["private_results_sha256"],
        "cpu_seconds_self": cpu_self,
        "wall_seconds": wall,
        "log": str(log),
    }, indent=2))
    return public


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=c2.STAGE_ROOT_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=c2.PUBLIC_RECEIPT_DIR / "A2S2_PROTOCOL_FREEZE_RECEIPT.json")
    parser.add_argument("--public-config", type=Path, default=WORKTREE / "acmmm/paper_a/A2S2_FROZEN_EXPERIMENT_CONFIG.json")
    args = parser.parse_args()
    stage = Path(args.stage_root)
    try:
        run(stage, args.public_receipt, args.public_config)
    except Exception:
        p = c2.write_versioned_log(stage / "logs_v1", "a2s2_protocol_freeze_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()
