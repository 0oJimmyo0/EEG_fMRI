"""A2-S1 Part A mathematical construction and verification.

Verifies the primary matched-PID pair (P from symmetric entropy-matched s; Q with
t=0.53,u=0.69), official pinned PID results against independent analytic identities,
and additive conditional-logit representability / non-additivity / excess risk.
Synthetic-only; no real datasets.
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

WORKTREE = Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2s1_common as common  # noqa: E402


def independent_scipy_population_fit(P: np.ndarray, interaction: bool) -> dict[str, Any]:
    P = np.asarray(P, dtype=np.float64)
    dim = 4 if interaction else 3

    def fun(theta: np.ndarray) -> float:
        return common.population_nll_logistic(P, theta, interaction)

    def jac(theta: np.ndarray) -> np.ndarray:
        g, _ = common.population_logistic_grad_hess(P, theta, interaction)
        return g

    res = minimize(fun, np.zeros(dim), method="L-BFGS-B", jac=jac, options={"gtol": 1e-12, "ftol": 1e-15, "maxiter": 1000, "maxls": 100})
    if not res.success:
        raise RuntimeError(f"SciPy L-BFGS-B population fit failed: {res.message}")
    g, H = common.population_logistic_grad_hess(P, res.x, interaction)
    return {
        "method": "scipy.optimize.minimize L-BFGS-B analytic gradient",
        "theta_centered_zpm1": [float(v) for v in res.x],
        "population_nll_nats": float(fun(res.x)),
        "gradient_inf_norm": float(np.max(np.abs(g))),
        "hessian_min_eigenvalue": float(np.linalg.eigvalsh(H).min()),
        "success": bool(res.success),
        "message": str(res.message),
        "nit": int(getattr(res, "nit", -1)),
    }


def run(stage: Path, public_receipt: Path) -> dict[str, Any]:
    t0 = time.time()
    common.require_scope(stage)
    historical = common.check_preserved_history()
    pid_meta = common.verify_pinned_pid_source()

    # Construct primary Q and entropy-matched symmetric P.
    Q = common.joint_distribution(common.PRIMARY_T, common.PRIMARY_U)
    H_Q = common.conditional_entropy_nats(Q)
    root = common.solve_symmetric_entropy_root(H_Q)
    if not root["feasible"]:
        raise RuntimeError("Symmetric entropy root infeasible")
    s = float(root["s"])
    P = common.joint_distribution(s, s)
    if not (0.5 < s < 0.75):
        raise ValueError("Root outside (0.5,0.75)")

    # Independent analytical root bracketing / derivative positivity check.
    bracket_points = np.linspace(0.5 + 1e-9, 0.75, 2001)
    h_vals = np.array([common.symmetric_s_conditional_entropy(float(x)) for x in bracket_points])
    strictly_increasing = bool(np.all(np.diff(h_vals) > 0.0))
    H_closed = common.symmetric_s_conditional_entropy_closed_form(2.0 * s - 0.5)
    H_open = common.symmetric_s_conditional_entropy(s)
    # Direct joint P row/col sum validation.
    dist_summary = {}
    for name, X in (("P", P), ("Q", Q)):
        p0 = X[:, :, 0] * 2.0
        p1 = X[:, :, 1] * 2.0
        px, py = common.marginal_x_y(X)
        dist_summary[name] = {
            "joint_P_x1x2xY": X.tolist(),
            "P_X1_X2_given_Y0": p0.tolist(),
            "P_X1_X2_given_Y1": p1.tolist(),
            "min_joint_probability": float(X.min()),
            "joint_sum": float(X.sum()),
            "full_support": bool(np.all(X > 0.0)),
            "conditional_Y_given_X_p1": (X[:, :, 1] / X.sum(axis=2)).tolist(),
            "P_X_marginal": px.tolist(),
            "P_X1_Y": px1_y.tolist() if (px1_y := common.marginal_x_y(X)[0]) is not None else [],
            "P_X2_Y": common.marginal_x_y(X)[1].tolist(),
            "Y_marginal": X.sum(axis=(0, 1)).tolist(),
            "conditional_entropy_nats": common.conditional_entropy_nats(X),
            "log_odds_interaction_contrast": common.log_odds_interaction_contrast(X),
        }
    marg_diff_x1 = float(np.max(np.abs(common.marginal_x_y(P)[0] - common.marginal_x_y(Q)[0])))
    marg_diff_x2 = float(np.max(np.abs(common.marginal_x_y(P)[1] - common.marginal_x_y(Q)[1])))
    marg_to_Y_P = {"P_X1_Y": common.marginal_x_y(P)[0].tolist(), "P_X2_Y": common.marginal_x_y(P)[1].tolist()}
    marg_to_Y_Q = {"P_X1_Y": common.marginal_x_y(Q)[0].tolist(), "P_X2_Y": common.marginal_x_y(Q)[1].tolist()}
    # Analytic modality-target marginal identity: X1/X2 symmetric noisy copies accuracy .75.
    _, p1P = common.conditional_probabilities(P)
    _, p1Q = common.conditional_probabilities(Q)
    # Additive representability P: closed-form logit contrast zero, fitted additive risk zero, interaction model same.
    fitA_P = common.fit_population_additive(P, False)
    fitB_P = common.fit_population_additive(P, True)
    fitA_Q = common.fit_population_additive(Q, False)
    fitB_Q = common.fit_population_additive(Q, True)
    scipyA_P = independent_scipy_population_fit(P, False)
    scipyB_Q = independent_scipy_population_fit(Q, True)
    scipyB_P = independent_scipy_population_fit(P, True)
    scipyA_Q = independent_scipy_population_fit(Q, False)
    # Analytic P logit slope check.
    logit_p11_P = common.logit_probability(float(p1P[1, 1]))
    # Analytic private additive fit verification on P: theta = [0, logit_p11/2, logit_p11/2].
    theta_theory = np.array([0.0, logit_p11_P / 2.0, logit_p11_P / 2.0], dtype=np.float64)
    analytic_P_nll_at_true_logit = common.population_nll_logistic(P, theta_theory, False)
    # For Q derive closed-form log-odds contrast and compare numeric.
    t, u = common.PRIMARY_T, common.PRIMARY_U
    contrast_closed = math.log((u * (u - 0.5) * (0.75 - t) ** 2) / (t * (t - 0.5) * (0.75 - u) ** 2))
    contrast_numeric = common.log_odds_interaction_contrast(Q)

    # Official PID via worker subprocess in existing pid_cvxpy environment.
    official_dir = stage / "official_pid_v1"
    official_input = official_dir / "primary_pid_input_private_v1.json"
    official_output = official_dir / "primary_pid_output_private_v1.json"
    official_npz = official_dir / "primary_pid_arrays_private_v1.npz"
    if official_dir.exists():
        raise FileExistsError("Official PID primary output directory already exists; refusing overwrite")
    official_dir.mkdir(parents=True, exist_ok=True)
    common.write_json(official_input, {
        "schema_version": "paper_a_a2s1_official_pid_input_v1",
        "synthetic_only": True,
        "distributions": {"P_primary_symmetric": P, "Q_primary_t0p53_u0p69": Q},
    })
    if not common.PID_PY_DEFAULT.is_file():
        raise FileNotFoundError(f"Existing PID cvxpy python missing: {common.PID_PY_DEFAULT}")
    proc = subprocess.run(
        [str(common.PID_PY_DEFAULT), "-m", "acmmm.paper_a.a2s1_official_pid_worker",
         "--input-json", str(official_input), "--output-json", str(official_output), "--output-npz", str(official_npz)],
        cwd=str(WORKTREE), env={**__import__("os").environ, "OMP_NUM_THREADS": "1", "PYTHONPATH": str(WORKTREE)},
        capture_output=True, text=True, timeout=300,
    )
    if proc.returncode != 0 or not official_output.is_file():
        raise RuntimeError(f"Official PID worker failed rc={proc.returncode}: {proc.stdout[-1000:]} {proc.stderr[-2000:]}")
    official = json.loads(official_output.read_text(encoding="utf-8"))
    if official.get("synthetic_only") is not True or official.get("status") != "COMPLETED":
        raise ValueError("Official PID output invalid")
    analytic = {
        "P_primary_symmetric": common.analytic_broja_components(P),
        "Q_primary_t0p53_u0p69": common.analytic_broja_components(Q),
    }
    official_checks = {}
    official_residuals = {}
    for name in ("P_primary_symmetric", "Q_primary_t0p53_u0p69"):
        rec = official["results"][name]
        comp = rec["components"]
        ana = analytic[name]
        residual = {
            "R_nats": float(abs(comp["R_nats"] - ana["R_nats"])),
            "U_cond_id_0_nats": float(abs(comp["U_cond_id_0_nats"] - ana["U_cond_id_0_nats"])),
            "U_cond_id_1_nats": float(abs(comp["U_cond_id_1_nats"] - ana["U_cond_id_1_nats"])),
            "S_nats": float(abs(comp["S_nats"] - ana["S_nats"])),
            "I_P_X1X2_Y_nats": float(abs(comp["I_P_X1X2_Y_nats"] - ana["I_P_X1X2_Y_nats"])),
            "objective_minus_R_nats": float(abs(rec["objective_nats"] - ana["R_nats"])),
        }
        max_res = float(max(residual.values()))
        official_residuals[name] = {"per_component_abs_diff_nats": residual, "max_abs_diff_nats": max_res}
        sc = rec["solver_crosscheck"]
        ecos = rec["solver_ecos"]
        clar = rec["solver_clarabel"]
        official_checks[name] = {
            "accepted_solver_valid": rec["accepted_solver"] in ("ECOS", "CLARABEL"),
            "scs_invoked_false": rec["scs_invoked"] is False,
            "ecos_status": ecos.get("status"),
            "ecos_optimal": ecos.get("optimal"),
            "ecos_constraints_ok": ecos.get("constraints_ok"),
            "clarabel_status": clar.get("status"),
            "clarabel_optimal": clar.get("optimal"),
            "clarabel_constraints_ok": clar.get("constraints_ok"),
            "both_solvers_optimal_and_constraints_ok": bool(ecos.get("optimal") and ecos.get("constraints_ok") and clar.get("optimal") and clar.get("constraints_ok")),
            "solver_agreement_ok": bool(sc.get("agreement_ok") is True),
            "solver_max_abs_diff_nats": float(sc.get("max_abs_diff", float("nan"))),
            "identity_error_nats": float(comp["identity_error_nats"]),
            "max_abs_analytic_residual_nats": max_res,
            "analytic_residual_le_1e7": bool(max_res <= common.ANALYTIC_MATCHED_PROFILE_TOL),
        }
        official_checks[name]["all_valid"] = bool(
            official_checks[name]["accepted_solver_valid"] and official_checks[name]["scs_invoked_false"]
            and official_checks[name]["both_solvers_optimal_and_constraints_ok"] and official_checks[name]["solver_agreement_ok"]
            and official_checks[name]["identity_error_nats"] <= 1e-5 and official_checks[name]["analytic_residual_le_1e7"]
        )
    # Official P vs Q matched profile differences.
    def official_comp(name: str, key: str) -> float:
        return float(official["results"][name]["components"][key])
    matched_official = {}
    for key in ("R_nats", "U_cond_id_0_nats", "U_cond_id_1_nats", "S_nats", "I_P_X1X2_Y_nats"):
        matched_official[key] = float(abs(official_comp("P_primary_symmetric", key) - official_comp("Q_primary_t0p53_u0p69", key)))
    matched_official_max = float(max(matched_official.values()))
    # Analytic matched profile differences.
    analytic_matched = {}
    for key in ("R_nats", "U_cond_id_0_nats", "U_cond_id_1_nats", "S_nats", "I_P_X1X2_Y_nats"):
        analytic_matched[key] = float(abs(analytic["P_primary_symmetric"][key] - analytic["Q_primary_t0p53_u0p69"][key]))

    checks = {
        "valid_full_support_probability_distributions": bool(np.all(P > 0) and np.all(Q > 0) and abs(P.sum() - 1) <= 1e-14 and abs(Q.sum() - 1) <= 1e-14),
        "identical_modality_target_marginals": bool(marg_diff_x1 <= common.PROBABILITY_TOL and marg_diff_x2 <= common.PROBABILITY_TOL),
        "root_in_open_interval": bool(0.5 < s < 0.75),
        "root_exists_proven_by_bracket_sign_change": bool(root["H_at_0p5"] < H_Q < root["H_at_0p75"]),
        "root_unique_proven_by_strict_positive_derivative": bool(root["unique_root_proved"] and root["min_derivative_dH_ds_on_grid"] > 0.0 and strictly_increasing),
        "entropy_match_residual_tiny": bool(abs(common.conditional_entropy_nats(P) - common.conditional_entropy_nats(Q)) <= 1e-12 and root["entropy_residual_nats"] <= 1e-12),
        "analytic_pid_identities_valid": bool(
            abs(analytic["P_primary_symmetric"]["identity_sum_minus_I_P_nats"]) <= 1e-14
            and abs(analytic["Q_primary_t0p53_u0p69"]["identity_sum_minus_I_P_nats"]) <= 1e-14
            and analytic["P_primary_symmetric"]["Qstar_achieved_data_processing_lower_bound"]
        ),
        "analytic_all_four_pid_components_match": bool(max(analytic_matched.values()) <= 1e-14),
        "official_pid_P_valid_and_matches_analytic": official_checks["P_primary_symmetric"]["all_valid"],
        "official_pid_Q_valid_and_matches_analytic": official_checks["Q_primary_t0p53_u0p69"]["all_valid"],
        "official_pid_matched_profile_residual_le_1e-7": bool(matched_official_max <= common.ANALYTIC_MATCHED_PROFILE_TOL),
        "P_additive_conditional_logit_contrast_zero": bool(abs(common.log_odds_interaction_contrast(P)) <= 1e-13),
        "P_additive_population_excess_risk_zero": bool(fitA_P["additive_excess_risk_nats"] <= common.ADDITIVE_RISK_TOL and abs(fitA_P["gradient_norm_inf"]) <= 1e-10),
        "Q_logit_interaction_contrast_strictly_nonzero": bool(abs(contrast_numeric) > 1e-6 and abs(contrast_numeric - contrast_closed) <= 1e-12),
        "Q_additive_excess_risk_positive": bool(fitA_Q["additive_excess_risk_nats"] > 0.05 and abs(fitA_Q["gradient_norm_inf"]) <= 1e-10),
        "P_interaction_model_no_better_than_additive": bool(abs(fitB_P["population_nll_nats"] - fitA_P["population_nll_nats"]) <= 1e-10 and abs(fitB_P["theta_centered_zpm1"][3]) <= 1e-8),
        "Q_interaction_model_attains_saturated_entropy": bool(fitB_Q["population_nll_nats"] - analytic["Q_primary_t0p53_u0p69"]["H_cond_nats"] <= 1e-10),
        "scipy_reference_agreement_P_and_Q": bool(
            abs(scipyA_P["population_nll_nats"] - fitA_P["population_nll_nats"]) <= 1e-10
            and abs(scipyB_P["population_nll_nats"] - fitB_P["population_nll_nats"]) <= 1e-10
            and abs(scipyA_Q["population_nll_nats"] - fitA_Q["population_nll_nats"]) <= 1e-10
            and abs(scipyB_Q["population_nll_nats"] - fitB_Q["population_nll_nats"]) <= 1e-10
        ),
        "historical_gate_decisions_preserved": True,
    }
    if not all(checks.values()):
        raise RuntimeError(f"Part A math verification checks failed: {[k for k, v in checks.items() if not v]}")

    status = "A2S1_MATH_VERIFICATION_PASSED"
    cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
    wall = float(time.time() - t0)
    private = {
        "schema_version": "paper_a_a2s1_math_verification_private_v1",
        "status": status,
        "date": "2026-12-20",
        "starting_head": common.EXPECTED_START_HEAD,
        "scope_preflight_sha256": common.EXPECTED_SCOPE_PREFLIGHT_SHA,
        "pid_metadata": pid_meta,
        "primary_pair": {"t": common.PRIMARY_T, "u": common.PRIMARY_U, "s_root": s},
        "root_verification": root,
        "symmetric_entropy_formula": "H_s(m)= (m+1)ln2 -(2m-1)/4 ln(2m-1) -(2m+1)/4 ln(2m+1) + m ln m, m=2s-0.5; dH/dm=0.5 ln(4m^2/(4m^2-1))>0",
        "distributions": dist_summary,
        "marginals": {"P": marg_to_Y_P, "Q": marg_to_Y_Q, "max_abs_diff_P_vs_Q_X1": marg_diff_x1, "max_abs_diff_P_vs_Q_X2": marg_diff_x2},
        "analytic_pid": analytic,
        "official_pid_summary": {
            "result_path_private": str(official_output),
            "arrays_path_private": str(official_npz),
            "official_environment": {k: official[k] for k in ("python", "cvxpy_version", "numpy_version", "installed_solvers", "solver_policy")},
            "official_checks": official_checks,
            "analytic_residuals": official_residuals,
            "official_matched_profile_abs_diffs_nats": matched_official,
            "official_matched_profile_max_abs_diff_nats": matched_official_max,
            "solver_numerical_deviations": {
                "note": "Official solver deviations recorded separately; analytical equality is exact identities, not manufactured solver equality.",
                "ecos_vs_clarabel_max_abs_diff_nats_by_dist": {name: official_checks[name]["solver_max_abs_diff_nats"] for name in official_checks},
                "official_vs_analytic_max_abs_diff_nats_by_dist": {name: official_checks[name]["max_abs_analytic_residual_nats"] for name in official_checks},
            },
            "official_compact_results": official["results"],
        },
        "additive_verification": {
            "P_additive_fit": fitA_P,
            "P_interaction_fit": fitB_P,
            "Q_additive_fit": fitA_Q,
            "Q_interaction_fit": fitB_Q,
            "scipyP_additive": scipyA_P,
            "scipyP_interaction": scipyB_P,
            "scipyQ_additive": scipyA_Q,
            "scipyQ_interaction": scipyB_Q,
            "P_theoretical_logit_p11": logit_p11_P,
            "P_theory_theta_centered_zpm1": theta_theory.tolist(),
            "P_nll_at_true_additive_logit": analytic_P_nll_at_true_logit,
            "Q_log_odds_interaction_contrast_numeric": contrast_numeric,
            "Q_log_odds_interaction_contrast_closed_form": contrast_closed,
            "Q_conditional_entropy_saturated_risk_nats": analytic["Q_primary_t0p53_u0p69"]["H_cond_nats"],
            "Q_additive_minimum_population_nll_nats": fitA_Q["population_nll_nats"],
            "Q_additive_minimum_excess_risk_nats": fitA_Q["additive_excess_risk_nats"],
        },
        "checks": checks,
        "all_checks_passed": True,
        "historical_preserved_hashes": historical,
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
        "gpu_hours": 0.0,
    }
    priv = stage / "math_v1/math_verification_private_v1.json"
    if priv.exists():
        raise FileExistsError("Refusing to overwrite math verification private result")
    common.write_json(priv, private)
    public = {
        "schema_version": "paper_a_a2s1_math_verification_receipt_v1",
        "status": status,
        "date": "2026-12-20",
        "starting_head": common.EXPECTED_START_HEAD,
        "scope_preflight_sha256": common.EXPECTED_SCOPE_PREFLIGHT_SHA,
        "primary_pair": {"t": common.PRIMARY_T, "u": common.PRIMARY_U, "s_root": s},
        "root_verification": root,
        "symmetric_entropy_formula": private["symmetric_entropy_formula"],
        "distributions": dist_summary,
        "marginals": private["marginals"],
        "analytic_pid": {name: {k: v for k, v in ana.items() if k != "Qstar_distribution"} for name, ana in analytic.items()},
        "official_pid_verification": {
            "pid_commit": pid_meta["commit"],
            "official_source_hashes": pid_meta["source_hashes"],
            "e1c_pid_module_sha256": pid_meta["e1c_pid_module_sha256"],
            "official_environment": private["official_pid_summary"]["official_environment"],
            "official_checks": official_checks,
            "analytic_residuals": official_residuals,
            "official_matched_profile_abs_diffs_nats": matched_official,
            "official_matched_profile_max_abs_diff_nats": matched_official_max,
            "solver_numerical_deviations": private["official_pid_summary"]["solver_numerical_deviations"],
            "official_component_values_nats": {
                name: {
                    "R_nats": official["results"][name]["components"]["R_nats"],
                    "U_cond_id_0_nats": official["results"][name]["components"]["U_cond_id_0_nats"],
                    "U_cond_id_1_nats": official["results"][name]["components"]["U_cond_id_1_nats"],
                    "S_nats": official["results"][name]["components"]["S_nats"],
                    "I_P_X1X2_Y_nats": official["results"][name]["components"]["I_P_X1X2_Y_nats"],
                    "objective_nats": official["results"][name]["objective_nats"],
                    "identity_error_nats": official["results"][name]["components"]["identity_error_nats"],
                } for name in ("P_primary_symmetric", "Q_primary_t0p53_u0p69")
            },
        },
        "additive_verification": private["additive_verification"],
        "checks": checks,
        "all_checks_passed": True,
        "analytical_matched_profile_residual_tol_nats": common.ANALYTIC_MATCHED_PROFILE_TOL,
        "historical_preserved_hashes": historical,
        "synthetic_only": True,
        "no_real_datasets_checkpoints_gpu_or_historical_protocol_execution": True,
        "gpu_hours": 0.0,
        "private_results_sha256": common.sha256_file(priv),
        "private_artifact_namespace": "acmmm-data/paper_a-a2s1/math_v1",
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
    }
    if public_receipt.exists():
        raise FileExistsError("Refusing to overwrite math verification public receipt")
    public_receipt.parent.mkdir(parents=True, exist_ok=True)
    public_receipt.write_text(json.dumps(common.json_safe(public), indent=2), encoding="utf-8")
    log = common.write_versioned_log(stage / "logs_v1", "a2s1_math_verification_formal_run", json.dumps({
        "status": status,
        "s_root": s,
        "official_matched_profile_max_abs_diff_nats": matched_official_max,
        "all_checks_passed": True,
        "public_receipt_sha256": common.sha256_file(public_receipt),
        "private_results_sha256": public["private_results_sha256"],
        "cpu_seconds_self": cpu_self,
        "wall_seconds": wall,
    }, indent=2))
    print(json.dumps({
        "status": status,
        "s_root": s,
        "H_cond_nats": H_Q,
        "analytic_R_nats": analytic["Q_primary_t0p53_u0p69"]["R_nats"],
        "analytic_S_nats": analytic["Q_primary_t0p53_u0p69"]["S_nats"],
        "Q_additive_excess_risk_nats": fitA_Q["additive_excess_risk_nats"],
        "official_matched_profile_max_abs_diff_nats": matched_official_max,
        "all_checks_passed": True,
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
    parser.add_argument("--public-receipt", type=Path, default=common.PUBLIC_RECEIPT_DIR / "A2S1_MATH_VERIFICATION_RECEIPT.json")
    args = parser.parse_args()
    stage = Path(args.stage_root)
    try:
        run(stage, args.public_receipt)
    except Exception:
        p = common.write_versioned_log(stage / "logs_v1", "a2s1_math_verification_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()
