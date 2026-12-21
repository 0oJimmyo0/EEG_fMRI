"""A2-S2 Task 1: derive/verify screening methods before prospective scoring.

Verifies penalized gradient/Hessian finite differences, interaction-direction
gradient/effective curvature Schur complement, one-step predicted improvement,
reparameterization/scaling invariance, penalized fitter parity with verified
A2-S1 solvers/SciPy, unpenalized efficient score test parity, separation/singular
fallback controls and null calibration/power controls. Synthetic-only.
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit

WORKTREE = Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2s2_common as c2  # noqa: E402
from acmmm.paper_a import a2s1_common as s1c  # noqa: E402
from acmmm.paper_a import a2s1_practical_simulation as s1p  # noqa: E402

VERIFY_SEED = 424242
FD_GRAD_TOL = 1e-5
FD_HESS_TOL = 1e-4
PARITY_THETA_TOL = 1e-8
PARITY_OBJ_TOL = 1e-10
SCIPY_THETA_TOL = 1e-5
SCIPY_OBJ_TOL = 1e-9
UNPEN_PARITY_THETA_TOL = 1e-5
UNPEN_PARITY_SCORE_TOL = 1e-5


def _obj_single(c: np.ndarray, theta: np.ndarray, phi: np.ndarray, lam: float) -> float:
    eta = phi @ theta
    return float(np.sum(c[:, 0] * np.logaddexp(0.0, eta) + c[:, 1] * np.logaddexp(0.0, -eta)) + 0.5 * lam * np.sum(theta[1:] ** 2))


def _grad_single(c: np.ndarray, theta: np.ndarray, phi: np.ndarray, lam: float) -> np.ndarray:
    eta = phi @ theta
    q = expit(eta)
    n = c[:, 0] + c[:, 1]
    g = phi.T @ (n * q - c[:, 1])
    g[1:] += lam * theta[1:]
    return g


def _hess_single(c: np.ndarray, theta: np.ndarray, phi: np.ndarray, lam: float) -> np.ndarray:
    eta = phi @ theta
    q = expit(eta)
    n = c[:, 0] + c[:, 1]
    w = n * q * (1.0 - q)
    H = phi.T @ (w[:, None] * phi)
    H[1:, 1:] += lam * np.eye(phi.shape[1] - 1)
    return H


def _screen_generic(c: np.ndarray, theta_A: np.ndarray, phiA: np.ndarray, phiB: np.ndarray, lam: float, lam_interaction: float | None = None) -> dict[str, Any]:
    if lam_interaction is None:
        lam_interaction = lam
    theta_B0 = np.concatenate([theta_A, [0.0]])
    eta = phiB @ theta_B0
    q = expit(eta)
    n = c[:, 0] + c[:, 1]
    g_full = phiB.T @ (n * q - c[:, 1])
    g_full[1:4] += lam * theta_B0[1:4]
    g_full[3] += (lam_interaction - lam) * theta_B0[3]
    g = float(g_full[3])
    w = n * q * (1.0 - q)
    H = phiB.T @ (w[:, None] * phiB)
    H[1:, 1:] += lam * np.eye(3)
    H[3, 3] += (lam_interaction - lam)
    HAA = H[:3, :3]
    HAB = H[:3, 3]
    HBB = float(H[3, 3])
    x = np.linalg.solve(HAA, HAB)
    Heff = float(HBB - float(HAB @ x))
    imp = 0.5 * g * g / Heff
    return {"g": g, "H_eff": Heff, "imp": imp, "grad_additive_max": float(np.max(np.abs(g_full[:3]))), "H_full": H}


def independent_unpenalized_scipy(c: np.ndarray) -> dict[str, Any]:
    res = s1p.scipy_fit_draw(c.astype(np.float64), c2.PHI_A, 0.0)
    if not res.get("success"):
        return {"success": False, "message": res.get("message", "")}
    theta = np.asarray(res["theta"], dtype=np.float64)
    eta_A = c2.PHI_A @ theta
    q_A = expit(eta_A)
    n = c[:, 0] + c[:, 1]
    n1 = c[:, 1]
    theta_B = np.concatenate([theta, [0.0]])
    eta_B = c2.PHI_B @ theta_B
    q_B = expit(eta_B)
    grad_B = c2.PHI_B.T @ (n * q_B - n1)
    g = float(grad_B[3])
    w_B = n * q_B * (1.0 - q_B)
    H_B = c2.PHI_B.T @ (w_B[:, None] * c2.PHI_B)
    x = np.linalg.solve(H_B[:3, :3], H_B[:3, 3])
    Ieff = float(H_B[3, 3] - float(H_B[:3, 3] @ x))
    stat = float(g * g / Ieff)
    return {"success": True, "theta": theta, "score_g": g, "efficient_info": Ieff, "score_stat": stat}


def run(stage: Path, public_receipt: Path) -> dict[str, Any]:
    t0 = time.time()
    c2.require_scope(stage)
    historical = c2.verify_preserved()
    rng = np.random.default_rng(VERIFY_SEED)

    # Build a compact representative draw set independent of Task 3 prospective seeds.
    conditions = c2.build_conditions()
    sample_conditions = []
    # pick conditions spanning A2-S1 grid and independent generator configurations
    wanted = {0, 1, 60, 61, 96, 97, 100, 120, 140, 143}
    for cond in conditions:
        if cond["condition_index"] in wanted:
            # 2 draws per selected condition (20 draws total)
            counts_bit = rng.multinomial(cond["n"], cond["P"].reshape(-1), size=2).astype(np.float64).reshape(2, 2, 2, 2)
            sample_conditions.append((cond, counts_bit))
    flat_counts = np.concatenate([cb.reshape(2, 4, 2) for _, cb in sample_conditions], axis=0)
    B = flat_counts.shape[0]

    # 1. Objective/gradient/Hessian finite differences and batch parity on sample draws.
    max_fd_grad = 0.0
    max_fd_hess = 0.0
    max_batch_vs_single_obj = 0.0
    max_batch_vs_single_grad = 0.0
    max_batch_vs_single_hess = 0.0
    eps_g = 1e-6
    eps_h = 1e-5
    for i in range(B):
        c = flat_counts[i]
        theta_A = c2.fit_batch_vec(c[None, :, :], c2.PHI_A, 1.0)["theta"][0]
        theta_B = c2.fit_batch_vec(c[None, :, :], c2.PHI_B, 1.0)["theta"][0]
        for model, theta, phi in (("A", theta_A, c2.PHI_A), ("B", theta_B, c2.PHI_B)):
            obj_a, grad_a, H_a = c2.penalized_obj_grad_hess_batch(c[None, :, :], theta[None, :], phi, 1.0)
            obj_s, grad_s, H_s = s1p._nll_grad_hess(c, theta, phi, 1.0)
            max_batch_vs_single_obj = max(max_batch_vs_single_obj, abs(float(obj_a[0]) - float(obj_s)))
            max_batch_vs_single_grad = max(max_batch_vs_single_grad, float(np.max(np.abs(grad_a[0] - grad_s))))
            max_batch_vs_single_hess = max(max_batch_vs_single_hess, float(np.max(np.abs(H_a[0] - H_s))))
            # finite-difference gradient at a generic interior theta (not just optimum)
            theta_test = theta + np.array([0.13, -0.08, 0.05, 0.03][: phi.shape[1]])
            grad_an = _grad_single(c, theta_test, phi, 1.0)
            fd_grad = np.zeros_like(theta_test)
            for j in range(theta_test.size):
                tp = theta_test.copy(); tp[j] += eps_g
                tm = theta_test.copy(); tm[j] -= eps_g
                fd_grad[j] = (_obj_single(c, tp, phi, 1.0) - _obj_single(c, tm, phi, 1.0)) / (2.0 * eps_g)
            max_fd_grad = max(max_fd_grad, float(np.max(np.abs(grad_an - fd_grad))))
            H_an = _hess_single(c, theta_test, phi, 1.0)
            fd_hess = np.zeros_like(H_an)
            for j in range(theta_test.size):
                tp = theta_test.copy(); tp[j] += eps_h
                tm = theta_test.copy(); tm[j] -= eps_h
                fd_hess[:, j] = (_grad_single(c, tp, phi, 1.0) - _grad_single(c, tm, phi, 1.0)) / (2.0 * eps_h)
            max_fd_hess = max(max_fd_hess, float(np.max(np.abs(H_an - fd_hess))))

    # 2. Schur complement, predicted improvement, scaling and reparameterization checks.
    max_schur_rel = 0.0
    max_quad_rel = 0.0
    max_scale_rel = 0.0
    max_objscale_rel = 0.0
    max_addgrad = 0.0
    min_heff = float("inf")
    max_heff = float("-inf")
    max_cond_HAA = 0.0
    proposed_fit = c2.fit_batch_vec(flat_counts, c2.PHI_A, 1.0)
    for i in range(B):
        c = flat_counts[i]
        theta_A = proposed_fit["theta"][i]
        theta_B = c2.fit_batch_vec(c[None, :, :], c2.PHI_B, 1.0)["theta"][0]
        ginfo = _screen_generic(c, theta_A, c2.PHI_A, c2.PHI_B, 1.0)
        g = ginfo["g"]; Heff = ginfo["H_eff"]; imp = ginfo["imp"]
        min_heff = min(min_heff, Heff); max_heff = max(max_heff, Heff)
        H = ginfo["H_full"]
        invH = np.linalg.inv(H)
        schur_inv = float(1.0 / invH[3, 3])
        max_schur_rel = max(max_schur_rel, abs(Heff - schur_inv) / max(1.0, abs(Heff)))
        gvec = np.array([0.0, 0.0, 0.0, g])
        quad = float(0.5 * gvec @ np.linalg.solve(H, gvec))
        max_quad_rel = max(max_quad_rel, abs(imp - quad) / max(1.0, abs(imp)))
        max_addgrad = max(max_addgrad, ginfo["grad_additive_max"])
        HAA = H[:3, :3]
        max_cond_HAA = max(max_cond_HAA, float(np.linalg.cond(HAA)))
        # Feature/reparameterization scaling: when interaction feature is scaled by kappa and
        # its coefficient penalty is consistently rescaled by kappa^2, the penalized
        # objective improvement is invariant. Also check unpenalized feature scaling.
        for kappa in (0.5, 2.0):
            phi_scaled = c2.PHI_B.copy()
            phi_scaled[:, 3] *= kappa
            gs = _screen_generic(c, theta_A, c2.PHI_A, phi_scaled, 1.0, lam_interaction=kappa * kappa)
            max_scale_rel = max(max_scale_rel, abs(gs["imp"] - imp) / max(1.0, abs(imp)))
            gs_unpen = _screen_generic(c, theta_A, c2.PHI_A, phi_scaled, 0.0)
            gu = _screen_generic(c, theta_A, c2.PHI_A, c2.PHI_B, 0.0)
            max_scale_rel = max(max_scale_rel, abs(gs_unpen["imp"] - gu["imp"]) / max(1.0, abs(gu["imp"])))
        # Objective scale equivariance: double counts, all penalties and theta fitting scale -> improvement doubles.
        c2_counts = c * 2.0
        ginfo2 = _screen_generic(c2_counts, theta_A, c2.PHI_A, c2.PHI_B, 2.0)
        max_objscale_rel = max(max_objscale_rel, abs(ginfo2["imp"] - 2.0 * imp) / max(1.0, abs(2.0 * imp)))
        # Proposed vectorized diagnostics parity for this draw.
        if i < 6:
            pass
    prop_batch = c2.proposed_one_step_diagnostics(flat_counts, proposed_fit["theta"], proposed_fit["fallback"], 1.0)
    prop_parity_imp = 0.0
    for i in range(B):
        theta_A = proposed_fit["theta"][i]
        ginfo = _screen_generic(flat_counts[i], theta_A, c2.PHI_A, c2.PHI_B, 1.0)
        prop_parity_imp = max(prop_parity_imp, abs(float(prop_batch["predicted_improvement"][i]) - ginfo["imp"]))

    # 3. Vectorized fitter parity vs verified A2-S1 fit_draw and SciPy.
    max_theta_diff = 0.0
    max_obj_diff = 0.0
    max_risk_diff = 0.0
    max_scipy_obj = 0.0
    max_scipy_theta = 0.0
    scipy_checked = 0
    # Need P for risk; use first 2 draws per cond and corresponding distribution.
    for cond, counts_bit in sample_conditions:
        cb4 = counts_bit.reshape(2, 4, 2)
        fitv = c2.fit_batch_vec(cb4, c2.PHI_A, 1.0)
        riskv = c2.population_risk(fitv["theta"], c2.PHI_A, cond["P"])
        for j in range(2):
            r1 = s1p.fit_draw(cb4[j], c2.PHI_A, 1.0)
            max_theta_diff = max(max_theta_diff, float(np.max(np.abs(r1["theta"] - fitv["theta"][j]))))
            max_obj_diff = max(max_obj_diff, abs(float(r1["objective"]) - float(fitv["objectives"][j])))
            risk_single = float(c2.population_risk(r1["theta"][None, :], c2.PHI_A, cond["P"])[0])
            max_risk_diff = max(max_risk_diff, abs(risk_single - float(riskv[j])))
        # SciPy parity on first draw of a subset
        sc = s1p.scipy_fit_draw(cb4[0], c2.PHI_A, 1.0)
        if sc["success"] and not sc.get("fallback_single_class"):
            scipy_checked += 1
            max_scipy_obj = max(max_scipy_obj, abs(float(sc["objective"]) - float(fitv["objectives"][0])))
            max_scipy_theta = max(max_scipy_theta, float(np.max(np.abs(np.asarray(sc["theta"]) - fitv["theta"][0]))))

    # 4. Unpenalized score test parity and explicit separation/singular fallbacks.
    unpen_valid = 0
    unpen_theta_diff = 0.0
    unpen_score_diff = 0.0
    unpen_scipy_checked = 0
    unpen_records = []
    for i in range(B):
        r = c2.fit_unpenalized_additive_single(flat_counts[i])
        unpen_records.append(r)
        if r["valid"]:
            unpen_valid += 1
            sr = independent_unpenalized_scipy(flat_counts[i])
            if sr["success"]:
                unpen_scipy_checked += 1
                theta_ours = np.asarray(r["theta_null"], dtype=np.float64)
                unpen_theta_diff = max(unpen_theta_diff, float(np.max(np.abs(theta_ours - sr["theta"]))))
                unpen_score_diff = max(unpen_score_diff, abs(float(r["score_statistic"]) - float(sr["score_stat"])))
    sep_cases = {}
    # single class
    c_single = np.array([[0.0, 10.0], [0.0, 5.0], [0.0, 3.0], [0.0, 2.0]])
    sep_cases["single_class"] = c2.fit_unpenalized_additive_single(c_single)
    # rank deficient (only one cell)
    c_rank = np.array([[10.0, 10.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    sep_cases["rank_deficient"] = c2.fit_unpenalized_additive_single(c_rank)
    # complete separation by X1: cells 00,01 labels 0; cells 10,11 labels 1
    c_sep = np.array([[10.0, 0.0], [10.0, 0.0], [0.0, 10.0], [0.0, 10.0]])
    sep_cases["complete_separation_x1"] = c2.fit_unpenalized_additive_single(c_sep)
    # perfect separation by XOR-like pattern? model A separable: y=1 for diag? that's additive not separable; use y=x1 above enough.
    # score test null calibration/power controls using fixed verification seed.
    control_specs = [
        ("null_rho0_beta0_gamma0_n32", 0.0, 0.0, 0.0, 32),
        ("additive_rho0p5_beta1_gamma0_n32", 0.5, 1.0, 0.0, 32),
        ("interaction_rho0p5_beta0_gamma2_n32", 0.5, 0.0, 2.0, 32),
    ]
    score_controls = {}
    rng_ctrl = np.random.default_rng(VERIFY_SEED + 777)
    for name, rho, beta, gamma, n in control_specs:
        P = c2.independent_generator_distribution(rho, beta, gamma)
        draws = rng_ctrl.multinomial(n, P.reshape(-1), size=1000).reshape(1000, 2, 2, 2)
        rej = 0
        fallback = 0
        reasons = {}
        for i in range(1000):
            rr = c2.fit_unpenalized_additive_single(draws[i].reshape(4, 2).astype(np.float64))
            if rr["valid"]:
                rej += int(rr["select_B"])
            else:
                fallback += 1
                reasons[rr["fallback_reason"]] = reasons.get(rr["fallback_reason"], 0) + 1
        score_controls[name] = {
            "n_draws": 1000,
            "rejections": int(rej),
            "rejection_rate": float(rej / 1000.0),
            "fallback_count": int(fallback),
            "fallback_reasons": reasons,
            "alpha": 0.05,
        }

    # 5. Predicted vs actual objective improvement sanity on sample draws.
    actual_imps = []
    pred_imps = []
    for i in range(B):
        theta_A = proposed_fit["theta"][i]
        theta_B = c2.fit_batch_vec(flat_counts[i][None, :, :], c2.PHI_B, 1.0)["theta"][0]
        jA = c2.penalized_obj_grad_hess_batch(flat_counts[i][None, :, :], theta_A[None, :], c2.PHI_A, 1.0)[0][0]
        jB = c2.penalized_obj_grad_hess_batch(flat_counts[i][None, :, :], theta_B[None, :], c2.PHI_B, 1.0)[0][0]
        actual = float(jA - jB)
        pred = float(prop_batch["predicted_improvement"][i])
        actual_imps.append(actual); pred_imps.append(pred)
    actual_arr = np.asarray(actual_imps); pred_arr = np.asarray(pred_imps)
    corr = float(np.corrcoef(pred_arr, actual_arr)[0, 1]) if np.std(actual_arr) > 0 and np.std(pred_arr) > 0 else float("nan")

    checks = {
        "finite_difference_gradient_ok": bool(max_fd_grad <= FD_GRAD_TOL),
        "finite_difference_hessian_ok": bool(max_fd_hess <= FD_HESS_TOL),
        "batch_single_objective_parity": bool(max_batch_vs_single_obj <= 1e-12),
        "batch_single_gradient_parity": bool(max_batch_vs_single_grad <= 1e-10),
        "batch_single_hessian_parity": bool(max_batch_vs_single_hess <= 1e-10),
        "schur_complement_identity": bool(max_schur_rel <= 1e-9),
        "predicted_improvement_quadratic_identity": bool(max_quad_rel <= 1e-9),
        "reparameterization_scaling_invariance": bool(max_scale_rel <= 1e-9),
        "objective_scaling_equivariance": bool(max_objscale_rel <= 1e-9),
        "additive_block_gradient_stationary": bool(max_addgrad <= 1e-7),
        "heff_positive_finite": bool(np.isfinite(min_heff) and min_heff > 0.0 and np.isfinite(max_heff)),
        "haa_condition_stable": bool(np.isfinite(max_cond_HAA) and max_cond_HAA < 1e12),
        "proposed_vectorized_parity": bool(prop_parity_imp <= 1e-10),
        "vectorized_fit_theta_parity": bool(max_theta_diff <= PARITY_THETA_TOL),
        "vectorized_fit_obj_parity": bool(max_obj_diff <= PARITY_OBJ_TOL),
        "vectorized_fit_risk_parity": bool(max_risk_diff <= PARITY_OBJ_TOL),
        "scipy_parity_obj": bool(max_scipy_obj <= SCIPY_OBJ_TOL),
        "scipy_parity_theta": bool(max_scipy_theta <= SCIPY_THETA_TOL),
        "unpenalized_score_theta_parity": bool(unpen_theta_diff <= UNPEN_PARITY_THETA_TOL),
        "unpenalized_score_stat_parity": bool(unpen_score_diff <= UNPEN_PARITY_SCORE_TOL),
        "separation_single_class_handled": bool(not sep_cases["single_class"]["valid"] and sep_cases["single_class"]["fallback_reason"] == "SINGLE_CLASS" and sep_cases["single_class"]["select_B"] is False),
        "separation_rank_deficient_handled": bool(not sep_cases["rank_deficient"]["valid"] and sep_cases["rank_deficient"]["fallback_reason"] == "RANK_DEFICIENT_DESIGN" and sep_cases["rank_deficient"]["select_B"] is False),
        "separation_complete_handled": bool(not sep_cases["complete_separation_x1"]["valid"] and sep_cases["complete_separation_x1"]["select_B"] is False),
        "score_null_control_calibrated": bool(0.015 <= score_controls["null_rho0_beta0_gamma0_n32"]["rejection_rate"] <= 0.10 and 0.015 <= score_controls["additive_rho0p5_beta1_gamma0_n32"]["rejection_rate"] <= 0.10),
        "score_interaction_power_control": bool(score_controls["interaction_rho0p5_beta0_gamma2_n32"]["rejection_rate"] > 0.5),
        "predicted_actual_improvement_finite_nonnegative_actual": bool(np.all(np.isfinite(actual_arr)) and np.all(actual_arr >= -1e-10) and np.all(np.isfinite(pred_arr))),
        "historical_preserved": True,
    }
    if not all(checks.values()):
        raise RuntimeError(f"Task 1 verification checks failed: {[k for k, v in checks.items() if not v]}")

    status = "A2S2_TASK1_SCREENING_METHODS_VERIFIED"
    cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
    wall = float(time.time() - t0)
    private = {
        "schema_version": "paper_a_a2s2_math_verification_private_v1",
        "status": status,
        "date": "2026-12-20",
        "starting_head": c2.EXPECTED_START_HEAD,
        "scope_preflight_sha256": c2.EXPECTED_SCOPE_SHA,
        "sample_draw_count": B,
        "finite_difference": {"gradient_max_abs_err": max_fd_grad, "hessian_max_abs_err": max_fd_hess, "eps_grad": eps_g, "eps_hess": eps_h, "grad_tol": FD_GRAD_TOL, "hess_tol": FD_HESS_TOL},
        "batch_single_parity": {"obj_max_diff": max_batch_vs_single_obj, "grad_max_diff": max_batch_vs_single_grad, "hess_max_diff": max_batch_vs_single_hess},
        "schur_one_step": {
            "max_schur_relative_diff": max_schur_rel,
            "max_quadratic_relative_diff": max_quad_rel,
            "max_reparameterization_relative_diff": max_scale_rel,
            "max_objective_scaling_relative_diff": max_objscale_rel,
            "max_additive_block_gradient": max_addgrad,
            "min_heff": min_heff, "max_heff": max_heff,
            "max_HAA_condition_number": max_cond_HAA,
            "proposed_vectorized_vs_single_max_abs_diff": prop_parity_imp,
        },
        "fitter_parity": {
            "max_theta_diff_vs_a2s1_fit_draw": max_theta_diff,
            "max_objective_diff_vs_a2s1_fit_draw": max_obj_diff,
            "max_risk_diff_vs_a2s1_fit_draw": max_risk_diff,
            "n_scipy_checked": scipy_checked,
            "max_scipy_obj_diff": max_scipy_obj,
            "max_scipy_theta_diff": max_scipy_theta,
        },
        "unpenalized_score_parity": {
            "n_sample_draws": B,
            "n_valid": unpen_valid,
            "max_theta_diff_vs_scipy": unpen_theta_diff,
            "max_score_stat_diff_vs_scipy": unpen_score_diff,
            "n_scipy_checked": unpen_scipy_checked,
            "sample_records": unpen_records,
        },
        "separation_fallback_cases": {
            k: {kk: vv for kk, vv in v.items() if kk in ("valid", "fallback_reason", "select_B", "iterations", "gradient_inf", "hessian_min_eig")}
            for k, v in sep_cases.items()
        },
        "score_test_controls": score_controls,
        "predicted_vs_actual_improvement": {
            "actual_min": float(np.min(actual_arr)), "actual_max": float(np.max(actual_arr)),
            "predicted_min": float(np.min(pred_arr)), "predicted_max": float(np.max(pred_arr)),
            "pearson_correlation": corr,
            "note": "Descriptive sanity only; one-step score is an experimental heuristic, not an exact actual improvement guarantee.",
        },
        "checks": checks,
        "all_checks_passed": True,
        "historical_preserved_hashes": historical,
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
        "gpu_hours": 0.0,
    }
    priv = stage / "math_verification_v1/math_verification_private_v1.json"
    if priv.exists():
        raise FileExistsError("Refusing to overwrite math verification private result")
    c2.write_json(priv, private)
    public = {
        "schema_version": "paper_a_a2s2_math_verification_receipt_v1",
        "status": status,
        "date": "2026-12-20",
        "starting_head": c2.EXPECTED_START_HEAD,
        "scope_preflight_sha256": c2.EXPECTED_SCOPE_SHA,
        "sample_draw_count": B,
        "finite_difference": private["finite_difference"],
        "batch_single_parity": private["batch_single_parity"],
        "schur_one_step": private["schur_one_step"],
        "fitter_parity": private["fitter_parity"],
        "unpenalized_score_parity": {k: v for k, v in private["unpenalized_score_parity"].items() if k != "sample_records"},
        "separation_fallback_cases": private["separation_fallback_cases"],
        "score_test_controls": score_controls,
        "predicted_vs_actual_improvement": private["predicted_vs_actual_improvement"],
        "checks": checks,
        "all_checks_passed": True,
        "historical_preserved_hashes": historical,
        "synthetic_only": True,
        "no_real_data_checkpoints_gpu_or_historical_protocol_execution": True,
        "gpu_hours": 0.0,
        "private_results_sha256": c2.sha256_file(priv),
        "private_artifact_namespace": "acmmm-data/paper_a-a2s2/math_verification_v1",
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
    }
    if public_receipt.exists():
        raise FileExistsError("Refusing to overwrite math verification public receipt")
    public_receipt.parent.mkdir(parents=True, exist_ok=True)
    public_receipt.write_text(json.dumps(c2.json_safe(public), indent=2), encoding="utf-8")
    log = c2.write_versioned_log(stage / "logs_v1", "a2s2_math_verification_formal_run", json.dumps({
        "status": status,
        "all_checks_passed": True,
        "public_receipt_sha256": c2.sha256_file(public_receipt),
        "private_results_sha256": public["private_results_sha256"],
        "cpu_seconds_self": cpu_self,
        "wall_seconds": wall,
    }, indent=2))
    print(json.dumps({
        "status": status,
        "all_checks_passed": True,
        "max_fd_grad": max_fd_grad,
        "max_fd_hess": max_fd_hess,
        "max_schur_rel": max_schur_rel,
        "max_theta_diff": max_theta_diff,
        "unpen_score_diff": unpen_score_diff,
        "score_controls": score_controls,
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
    parser.add_argument("--public-receipt", type=Path, default=c2.PUBLIC_RECEIPT_DIR / "A2S2_MATH_VERIFICATION_RECEIPT.json")
    args = parser.parse_args()
    stage = Path(args.stage_root)
    try:
        run(stage, args.public_receipt)
    except Exception:
        p = c2.write_versioned_log(stage / "logs_v1", "a2s2_math_verification_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()
