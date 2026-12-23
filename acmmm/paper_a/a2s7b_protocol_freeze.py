"""A2-S7B Task 2: freeze the synthetic controlled-experiment protocol.

Protocol, grids, estimands, tolerances, and decision rules are frozen before any
Task 2/3 outcome computation. Repetition count is frozen after a blind timing pilot.
"""

from __future__ import annotations

import time
from typing import Any

from acmmm.paper_a import a2s7b_common as c


def main() -> None:
    t0 = time.time()
    pre = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S7B_PREFLIGHT_RECEIPT.json")
    mathr = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S7B_MATH_VERIFICATION_RECEIPT.json")
    if pre.get("status") != "A2S7B_PREFLIGHT_VERIFIED" or not pre.get("all_checks_passed"):
        raise RuntimeError("A2-S7B preflight not verified")
    if mathr.get("status") != "A2S7B_MATH_VERIFIED" or not mathr.get("all_checks_passed"):
        raise RuntimeError("A2-S7B math gate not verified")

    def dist_cells(a: float, b: float) -> list[dict[str, Any]]:
        return [{"x": x, "z": z, "p": (1.0 + z * (a * x + b * (x * x - 2.0 / 3.0))) / 6.0}
                for x in (-1, 0, 1) for z in (-1, 1)]

    dist_grid = []
    for a in (-0.5, 0.0, 0.5):
        for b in (-1.2, -0.6, 0.0, 0.6, 1.2):
            if a == 0.0 and b == 0.0:
                category = "independent"
            elif b == 0.0:
                category = "intercept_only_covariance"
            elif a == 0.0:
                category = "slope_only_mixed_third_moment"
            else:
                category = "combined"
            dist_grid.append({"a": a, "b": b, "id": f"a{a:g}_b{b:g}", "category": category,
                              "E_XZ": 2.0 * a / 3.0, "E_X2Z": 2.0 * b / 9.0})
    # Proposed distribution point is added if not already present.
    if not any(d["a"] == 0.0 and d["b"] == 1.35 for d in dist_grid):
        dist_grid.append({"a": 0.0, "b": 1.35, "id": "a0_b1.35_proposed",
                          "category": "slope_only_mixed_third_moment",
                          "E_XZ": 0.0, "E_X2Z": 0.3})

    ground_truth_grid = [
        {"id": "additive_gamma1.5", "type": "additive", "gamma": 1.5, "delta": 0.0, "pure_interaction": False},
        {"id": "additive_gamma0.75", "type": "additive", "gamma": 0.75, "delta": 0.0, "pure_interaction": False},
        {"id": "neutral_gamma0", "type": "additive", "gamma": 0.0, "delta": 0.0, "pure_interaction": False},
        {"id": "interaction_pure_gamma1.0", "type": "interaction", "gamma": 1.0, "delta": 0.0, "pure_interaction": True},
        {"id": "mixed_pos_gamma1.5_delta0.8", "type": "mixed", "gamma": 1.5, "delta": 0.8, "pure_interaction": False},
        {"id": "mixed_neg_gamma1.5_delta-0.8", "type": "mixed", "gamma": 1.5, "delta": -0.8, "pure_interaction": False},
    ]
    teacher_grid = [{"alpha": alpha, "beta": beta, "id": f"alpha{alpha:g}_beta{beta:g}"}
                    for alpha in (0.0, 0.75, 1.5) for beta in (-1.0, -0.5, 0.0, 0.5, 1.0)]

    fs_conditions = []
    for dist in ({"id": "indep_a0_b0", "a": 0.0, "b": 0.0},
                 {"id": "cov_a0.5_b0", "a": 0.5, "b": 0.0},
                 {"id": "mixed_a0_b1.35", "a": 0.0, "b": 1.35},
                 {"id": "combined_a0.5_b1.2", "a": 0.5, "b": 1.2}):
        for gt in ({"id": "add_g1.5", "type": "additive", "gamma": 1.5, "delta": 0.0, "pure_interaction": False},
                   {"id": "int_pure_g1.0", "type": "interaction", "gamma": 1.0, "delta": 0.0, "pure_interaction": True},
                   {"id": "mixed_g1.5_d0.8", "type": "mixed", "gamma": 1.5, "delta": 0.8, "pure_interaction": False}):
            fs_conditions.append({"id": f"{dist['id']}__{gt['id']}",
                                  "distribution": dist, "ground_truth": gt})
    if len(fs_conditions) != 12:
        raise RuntimeError("unexpected finite-sample condition count")

    cfg: dict[str, Any] = {
        "schema_version": "paper_a_a2s7b_frozen_experiment_config_v1",
        "campaign": "A2-S7B Controlled Mechanism Validation",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD, "branch": c.BRANCH,
        "scope": "Synthetic-only controlled mechanism validation of the A2-S7A mixed-moment projection mechanism; CPU only, no real-data experiments, neural training, sealed access, new datasets, installations, or historical modifications.",
        "prior_exposure_acknowledgment": "A2-S7A mathematical appendix, report, implementation, and receipts were visible before protocol freeze. A2-S7B Task 1 mathematical qualification was completed before this protocol freeze; no Task 2 population-grid or Task 3 finite-sample outcomes were computed before freeze.",
        "math_gate": {"status": mathr["status"], "receipt_sha256": c.sha_file(c.PUBLIC_RECEIPT_DIR / "A2S7B_MATH_VERIFICATION_RECEIPT.json"),
                      "checks_passed": mathr["checks_passed"], "checks_total": mathr["checks_total"]},
        "distribution_family": {
            "formula": "P_{a,b}(x,z) = [1 + z*(a*x + b*(x^2 - 2/3))]/6 for x in {-1,0,1}, z in {-1,+1}",
            "full_support_conditions": "|a| + |b|/3 < 1 and |2b/3| < 1",
            "fixed_marginals": "P(X=x)=1/3, P(Z=z)=1/2",
            "moments": "E[X]=E[Z]=0; E[XZ]=2a/3; E[X^2Z]=2b/9",
            "proposed_point": {"a": 0.0, "b": 1.35, "beta": 1.0, "gamma": 1.5,
                               "ground_truth": "P(Y=1|X,Z)=sigmoid(1.5*X), fixed teacher f=1.0*X*Z"},
            "grid": dist_grid,
            "n_distributions": len(dist_grid),
            "categories": ["independent", "intercept_only_covariance", "slope_only_mixed_third_moment", "combined"],
        },
        "projection_definitions": {
            "product_marginal_D2": "eta_D2(x,z) = []P x E_Z f(x,Z) + E_X f(X,z) - E_{X,Z~product} f(X,Z) using fixed uniform marginals",
            "joint_linear_additive_D3": "Weighted least-squares projection of teacher logits onto span{1, X, Z} under the actual joint P_{a,b}; includes joint intercept and joint X,Z slopes",
            "D2-I": "D3 intercept plus D2 X,Z slopes (in population training means zero)",
            "D2-S": "D2 intercept plus D3 X,Z slopes",
            "identity": "D3 = D2-I + D2-S - D2 exactly for affine logits",
            "D4_not_used": "No D4 nonlinear distillation in synthetic linear-logistic design; D1/D4 real-data projections are out of scope.",
        },
        "population_experiments": {
            "ground_truth_grid": ground_truth_grid,
            "fixed_teacher_grid": teacher_grid,
            "teacher_logit_formula": "f_{alpha,beta}(x,z) = alpha*x + beta*x*z",
            "exact_enumeration_cells": 6,
            "population_optimal_predictors": {
                "A_star": "population-optimal additive logistic regression on [1,X,Z] to true soft labels sigmoid(g_true) under P_{a,b}",
                "B_star": "population-optimal bilinear logistic regression on [1,X,Z,XZ] to true soft labels under P_{a,b}; since all ground-truth logits lie in this span, verified B_star == g_true",
            },
            "estimands": {
                "L_P": "NLL(P f) - NLL(f) for P in {D2,D2-I,D2-S,D3}",
                "U": "NLL(A*) - NLL(f); positive means teacher f beats oracle additive predictor; negative means oracle additive beats f; neutral |U|<=1e-9",
                "G_P": "NLL(P f) - NLL(A*) = L_P - U",
                "D3_minus_D2": "NLL(D3) - NLL(D2) in predictive risk, not logit distance",
                "interaction_utility_sign": "positive if U>1e-9; neutral if |U|<=1e-9; negative if U<-1e-9",
            },
            "reversal_definitions": {
                "strict_D2_to_D3": "L_D2 > 0 and L_D3 < 0",
                "practical_D2_to_D3": "L_D2 >= 0.005 and L_D3 <= -0.005 (nats)",
                "opposite_sign_any": "L_D2 * L_D3 < 0; direction recorded",
                "projection_sensitivity": "same reversal definitions comparing D2-I or D2-S against D2 or D3 as generated",
            },
            "teacher_misspecification": {
                "definition": "teacher f_{alpha,beta} is correctly specified if its logits equal g_true on all six cells within 1e-9; otherwise misspecified",
                "report": "counts and summaries stratified by truth type, mechanism category, utility sign, and teacher correct/misspecified",
            },
            "tolerances": {"normalization": 1e-14, "moment_identity": 1e-13, "projection_identity": 1e-12,
                           "A_star_gradient_inf": 1e-8, "B_star_equals_g_true_max_abs": 1e-8},
        },
        "finite_sample_design": {
            "conditions": fs_conditions,
            "n_grid": [32, 128, 512, 2048],
            "planned_min_repetitions_per_condition_n": 500,
            "repetitions_status": "pending_blind_timing_pilot_freeze",
            "seed_recipe": "numpy default_rng([20261223, condition_index, n, draw_index]) for scoring draws; pilot uses 20261224 and is timing-only",
            "data_generation": "Draw n i.i.d. (X,Z) samples from exact P_{a,b}; conditional Y~Bernoulli(sigmoid(g_true(X,Z))); independent across draws.",
            "models": {
                "additive": "binary logistic regression on design [1, X, Z]",
                "bilinear": "binary logistic regression on design [1, X, Z, X*Z]",
                "objective": "sum_i binary cross-entropy + 0.5 * lambda * sum of squared non-intercept coefficients; intercept unpenalized; repository linear-model ridge convention",
                "lambda_grid": [0.01, 0.1, 1.0, 10.0],
                "tuning": "3-fold train-only cross-validation on the n training rows with deterministic fold assignment index mod 3; select lambda minimizing mean validation binary NLL; tie break smallest lambda; refit on full training sample with selected lambda",
                "solver": "deterministic damped Newton on the convex ridge-logistic objective; gradient tolerance 1e-9, max 50 steps; if all training labels identical, return intercept log((sum_y+0.5)/(n-sum_y+0.5)) and zero slopes as a documented numerical boundary fallback",
                "matching": "additive and bilinear models use identical lambda grid, CV folds, objective convention and solver on the same training draw",
            },
            "projection_estimation_training_only": {
                "fit_means": "xbar=mean_train X, zbar=mean_train Z",
                "D2_train": "training-reference product-marginal EMAP of fitted bilinear logits: b_c + aX_c (x-xbar) + aZ_c (z-zbar), where b_c=b+aX*xbar+aZ*zbar+W*xbar*zbar, aX_c=aX+W*zbar, aZ_c=aZ+W*xbar",
                "D3_train": "OLS fit of fitted bilinear logits on [1, X-xbar, Z-zbar] over training rows only",
                "D2I_train": "D3_train intercept with D2_train slopes",
                "D2S_train": "D2_train intercept with D3_train slopes",
                "evaluation": "exact population risk under true P_{a,b} and true conditional g_true; no held-out sample or true labels used to fit projections",
            },
            "estimands_per_draw": {
                "R_B": "exact population NLL of fitted bilinear model logits",
                "R_A": "exact population NLL of fitted additive model logits",
                "L_D2": "R(D2_train) - R_B",
                "L_D2I": "R(D2I_train) - R_B",
                "L_D2S": "R(D2S_train) - R_B",
                "L_D3": "R(D3_train) - R_B",
                "U": "R_A - R_B (matched fitted additive comparator; historical A2-S5/S6B convention)",
                "G_D2": "L_D2 - U = R(D2_train) - R_A",
                "G_D3": "L_D3 - U = R(D3_train) - R_A",
                "D3_minus_D2_risk": "R(D3_train) - R(D2_train)",
                "U_oracle_auxiliary": "R(A_star_population_optimal_additive) - R_B",
                "teacher_excess_risk": "R_B - R(g_true)",
                "teacher_additive_excess_risk": "R_A - R(A_star_population_optimal_additive)",
                "logit_discrepancy_D3_D2": "sqrt(E_{P_{a,b}}[(D3_train(x,z)-D2_train(x,z))^2]) (weighted population logit RMS)",
                "logit_estimation_error_D2": "sqrt(E_{P_{a,b}}[(D2_train-D2_population_for_fitted_B)^2])",
                "logit_estimation_error_D3": "sqrt(E_{P_{a,b}}[(D3_train-D3_population_for_fitted_B)^2])",
                "teacher_logit_RMSE": "sqrt(E_{P_{a,b}}[(fitted_B_logit - g_true)^2])",
            },
            "reversal_frequencies": {
                "strict": "fraction of draws with L_D2>0 and L_D3<0",
                "practical": "fraction of draws with L_D2>=0.005 and L_D3<=-0.005",
                "also_report": "raw draw-level sign consistency; distinguish logit discrepancy vs risk discrepancy",
            },
            "moment_predictor_analysis": {
                "training_only_moment_features": [
                    "hat_Eh = mean_train h_i, h_i=W_hat*x_i*z_i",
                    "hat_slope_x, hat_slope_z = components of Sigma_hat^dagger * E_hat[[X,Z] h]",
                    "hat_cov_XZ = mean_train(x_i*z_i)",
                    "hat_E_X2Z = mean_train(x_i^2*z_i)",
                    "train_logit_RMS_D3_D2 = sqrt(mean_train((D3_train_i-D2_train_i)^2))",
                ],
                "targets": ["out_risk_D3_minus_D2 = R(D3_train)-R(D2_train)",
                            "out_logit_RMS_D3_D2 = sqrt(E_{P_{a,b}}[(D3_train-D2_train)^2])"],
                "evaluation": "deterministic half split of draws: first half fits OLS with intercept from moment features to target, second half evaluates held-out R^2, MAE, Pearson and Spearman correlations; per condition x n.",
                "note": "Out-of-sample here means exact population evaluation of training-derived functions and held-out independent Monte Carlo draws for predictive regression; no population data used to fit projections.",
            },
            "multiplicity_and_uncertainty": {
                "primary_mean_family": "12 conditions x 4 n x 6 endpoints {L_D2,L_D3,U,G_D2,G_D3,D3_minus_D2_risk} = M=288; paired t intervals across independent draws with Bonferroni-adjusted 95% CIs; unadjusted CIs also retained",
                "strict_reversal_frequency_family": "12 conditions x 4 n = M=48; exact Clopper-Pearson 95% CIs with Bonferroni adjustment across 48; unadjusted retained",
                "practical_reversal_frequency_family": "12 conditions x 4 n = M=48; exact Clopper-Pearson adjusted 95% CIs",
                "fixed_teacher_auxiliary_family": "2 fixed-teacher conditions x 4 n x 5 endpoints {L_D2,L_D3,D3_minus_D2_risk,logit_error_D3_D2,risk_error_D3_D2} = M=40; paired t adjusted CIs",
                "secondary_metrics": "estimation errors, teacher quality, moment predictions, and all other contrasts reported descriptively with unadjusted intervals and n; no additional unregistered primary claims",
                "decision_rules": {
                    "sign_supported": "adjusted 95% CI excludes 0; positive if lower>0, negative if upper<0, else INCONCLUSIVE",
                    "practical_supported": "mean >= 0.005 and adjusted lower>0 (positive) or mean <= -0.005 and adjusted upper<0 (negative), else INCONCLUSIVE",
                    "reversal_frequency_support": "adjusted Clopper-Pearson lower bound > 0; report point estimate and both adjusted/unadjusted intervals; zero/near-zero frequencies retained",
                },
            },
            "fixed_teacher_auxiliary_track": {
                "conditions": [
                    {"id": "proposed_mixed_additive", "distribution": {"a": 0.0, "b": 1.35},
                     "ground_truth": {"gamma": 1.5, "delta": 0.0, "pure_interaction": False},
                     "fixed_teacher": {"alpha": 0.0, "beta": 1.0}},
                    {"id": "independent_additive_control", "distribution": {"a": 0.0, "b": 0.0},
                     "ground_truth": {"gamma": 1.5, "delta": 0.0, "pure_interaction": False},
                     "fixed_teacher": {"alpha": 0.0, "beta": 1.0}},
                ],
                "purpose": "Training-only projection estimation for the fixed misspecified teacher f=beta*XZ from Task 1; population-optimal additive A*=gamma*X is fixed as comparator; no learner fit.",
                "estimands": "L_P_train=R(P_train)-R(f_fixed); U_fixed=R(A*)-R(f_fixed) constant; G_P_train=L_P_train-U_fixed; D3-D2 risk and logit errors vs population fixed projections D2=0, D3=beta*theta/3 X; reversal frequency across draws.",
                "estimand_distinction": "Auxiliary fixed-teacher track is never pooled or conflated with the primary fitted-learner track.",
            },
        },
        "blind_pilot": {
            "status": "pending",
            "seed_base": 20261224,
            "draws_per_condition_n": 2,
            "timing_only": True,
            "outcome_metrics_not_computed_or_written": True,
            "rule": "If blind pilot projects learner+fixed-track CPU for 500 repetitions <= 6.0 core-hours (0.5 of the 12 core-hour cap), freeze repetitions=500. If 500 repetitions are projected above the cap, stop and report blocker without reducing below 500.",
        },
        "resource_caps": {"cpu_core_hours": 12.0, "gpu_hours": 0.0, "gpu_count_max": 0,
                          "storage_bytes": 2 * 1024 ** 3, "transfer_bytes": 100_000_000, "package_installs": 0},
        "planned_outputs": ["A2S7B_FROZEN_EXPERIMENT_CONFIG.json", "A2S7B_REPETITION_FREEZE_RECEIPT.json",
                            "A2S7B_MATHEMATICAL_APPENDIX.md", "A2S7B_SCIENTIFIC_REPORT.md",
                            "A2S7B_AGGREGATE_TABLES.md", "A2S7B_* receipts", "3 vector PDF figures"],
        "stop_boundary": "STOP after A2-S7B; no A2-S7C or additional experiments.",
    }
    out = c.config_path()
    c.write_json(out, cfg)
    receipt = {
        "schema_version": "paper_a_a2s7b_protocol_freeze_receipt_v1",
        "status": "A2S7B_PROTOCOL_FROZEN_BEFORE_OUTCOME_ANALYSIS",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD,
        "frozen_config_sha256": c.sha_file(out),
        "preflight_receipt_sha256": c.sha_file(c.PUBLIC_RECEIPT_DIR / "A2S7B_PREFLIGHT_RECEIPT.json"),
        "math_verification_receipt_sha256": c.sha_file(c.PUBLIC_RECEIPT_DIR / "A2S7B_MATH_VERIFICATION_RECEIPT.json"),
        "new_population_or_finite_sample_outcomes_computed_before_freeze": False,
        "repetitions_pending_blind_pilot": True,
        "all_checks_passed": True,
        "timing": {"protocol_freeze_cpu_s": c.process_cpu_seconds(), "protocol_freeze_wall_s": float(time.time() - t0)},
        "stop_boundary": cfg["stop_boundary"],
    }
    rout = c.PUBLIC_RECEIPT_DIR / "A2S7B_PROTOCOL_FREEZE_RECEIPT.json"
    c.write_json(rout, receipt)
    print({"status": receipt["status"], "config_sha256": receipt["frozen_config_sha256"],
           "receipt_sha256": c.sha_file(rout), "distributions": len(dist_grid),
           "ground_truths": len(ground_truth_grid), "teachers": len(teacher_grid),
           "finite_conditions": len(fs_conditions)})


if __name__ == "__main__":
    main()
