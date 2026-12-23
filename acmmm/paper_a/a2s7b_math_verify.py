"""A2-S7B Task 1: independent mathematical qualification and parameter-region audit."""

from __future__ import annotations

import importlib.util
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from acmmm.paper_a import a2s7b_common as c

X_VALUES = (-1, 0, 1)
Z_VALUES = (-1, 1)


def dist_cells(theta_cov: float = 0.0, theta_mix: float = 0.0) -> list[tuple[int, int, float]]:
    """Exact six-cell distribution P_{a,b}(x,z) with fixed uniform marginals."""
    out = []
    for x in X_VALUES:
        for z in Z_VALUES:
            p = (1.0 + z * (theta_cov * x + theta_mix * (x * x - 2.0 / 3.0))) / 6.0
            out.append((x, z, float(p)))
    return out


def C(a: float, b: float) -> float:
    """Binary cross-entropy between sigmoid(a) and sigmoid(b)."""
    return float(np.logaddexp(0.0, b) - expit(a) * b)


def risk_exact(logit_fn, theta_cov: float, theta_mix: float, gamma: float,
               delta: float = 0.0, pure_interaction: bool = False) -> float:
    total = 0.0
    for x, z, p in dist_cells(theta_cov, theta_mix):
        g = gamma * x * z if pure_interaction else gamma * x + delta * x * z
        true_p = float(expit(g))
        f = float(logit_fn(x, z))
        nll = true_p * float(np.logaddexp(0.0, -f)) + (1.0 - true_p) * float(np.logaddexp(0.0, f))
        total += p * nll
    return float(total)


def linear_additive_projection(target_fn, theta_cov: float, theta_mix: float) -> tuple[float, float, float]:
    """Exact population least-squares projection of target logits onto [1, X, Z]."""
    cells = dist_cells(theta_cov, theta_mix)
    X = np.asarray([[1.0, x, z] for x, z, _ in cells], dtype=np.float64)
    p = np.asarray([q for _, _, q in cells], dtype=np.float64)
    y = np.asarray([target_fn(x, z) for x, z, _ in cells], dtype=np.float64)
    # Weighted least squares with design including intercept.
    A = X.T @ (p[:, None] * X)
    b = X.T @ (p * y)
    coef = np.linalg.solve(A, b)
    return float(coef[0]), float(coef[1]), float(coef[2])


def product_marginal_projection(target_fn, theta_cov: float = 0.0, theta_mix: float = 0.0):
    """Product-marginal EMAP of a function with uniform feature marginals."""
    # Marginals are uniform: X in {-1,0,1} prob 1/3, Z in {-1,+1} prob 1/2.
    def proj(x: int, z: int) -> float:
        m1 = float(np.mean([target_fn(x, zp) for zp in Z_VALUES]))
        m2 = float(np.mean([target_fn(xp, z) for xp in X_VALUES]))
        m0 = float(np.mean([target_fn(xp, zp) for xp in X_VALUES for zp in Z_VALUES]))
        return m1 + m2 - m0
    return proj


def gaussian_elimination_solve(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.solve(A, b)


def fit_population_logistic(design_fn, theta_cov: float, theta_mix: float, gamma: float,
                            delta: float = 0.0, pure_interaction: bool = False,
                            ridge: float = 0.0) -> dict[str, Any]:
    """Exact population logistic regression under P_{a,b} and true conditional logit."""
    cells = dist_cells(theta_cov, theta_mix)
    X = np.asarray([design_fn(x, z) for x, z, _ in cells], dtype=np.float64)
    p = np.asarray([q for _, _, q in cells], dtype=np.float64)
    logits_true = np.asarray([gamma * x * z if pure_interaction else gamma * x + delta * x * z
                              for x, z, _ in cells], dtype=np.float64)
    ybar = expit(logits_true)
    k = X.shape[1]

    def obj_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        eta = X @ w
        loss = float(np.sum(p * (np.logaddexp(0.0, eta) - ybar * eta)))
        if ridge > 0:
            loss += 0.5 * ridge * float(np.sum(w[1:] ** 2))
        q = p * (expit(eta) - ybar)
        g = X.T @ q
        if ridge > 0:
            g = g.copy(); g[1:] += ridge * w[1:]
        return float(loss), g

    res = minimize(lambda w: obj_grad(w), np.zeros(k), method="L-BFGS-B", jac=True,
                   options={"gtol": 1e-13, "ftol": 0.0, "maxiter": 5000, "maxls": 100})
    w = np.asarray(res.x, dtype=np.float64)
    obj, g = obj_grad(w)
    return {"w": w, "objective": obj, "grad_inf": float(np.max(np.abs(g))),
            "success": bool(res.success), "cells": cells}


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(20261223)
    checks: list[dict[str, Any]] = []
    failed_conjectures: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: Any = None) -> None:
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    # Official pinned EMAP reference parity on a synthetic 3x3 grid.
    emap_path = c.SOURCE_A2S6A_STAGE / "refs/EMAP_EMNLP2020/emap.py"
    spec = importlib.util.spec_from_file_location("a2s7b_official_emap", emap_path)
    mod = importlib.util.module_from_spec(spec); assert spec.loader is not None
    spec.loader.exec_module(mod)
    official_emap = mod.emap
    grid_vals = rng.normal(size=(3, 3))
    idx2 = {i: {j: float(grid_vals[i, j]) for j in range(3)} for i in range(3)}
    got = np.asarray(official_emap(idx2), dtype=np.float64).reshape(3)
    expected = np.asarray([
        grid_vals[i].mean() + grid_vals[:, i].mean() - grid_vals.mean() for i in range(3)
    ])
    add("official_emap_pin_and_grid_parity",
        c.sha_file(emap_path) == c.OFFICIAL_EMAP_SHA and float(np.max(np.abs(got - expected))) <= 1e-12,
        {"sha256": c.sha_file(emap_path), "max_abs_diff": float(np.max(np.abs(got - expected)))})

    # Proposed distribution properties across theta grid.
    theta_grid = [-1.4, -1.35, -1.0, -0.5, 0.0, 0.5, 1.0, 1.35, 1.4]
    max_marg, max_moment, max_xz, min_prob = 0.0, 0.0, 0.0, 1.0
    for th in theta_grid:
        cells = dist_cells(0.0, th)
        probs = np.asarray([p for _, _, p in cells])
        min_prob = min(min_prob, float(probs.min()))
        px = {x: sum(p for xx, _, p in cells if xx == x) for x in X_VALUES}
        pz = {z: sum(p for _, zz, p in cells if zz == z) for z in Z_VALUES}
        max_marg = max(max_marg, max(abs(px[x] - 1 / 3) for x in X_VALUES),
                       max(abs(pz[z] - 1 / 2) for z in Z_VALUES),
                       abs(float(probs.sum()) - 1.0))
        exz = sum(p * x * z for x, z, p in cells)
        ex2z = sum(p * x * x * z for x, z, p in cells)
        max_xz = max(max_xz, abs(exz))
        max_moment = max(max_moment, abs(ex2z - 2.0 * th / 9.0))
    add("proposed_distribution_full_support_fixed_marginals_zero_correlation",
        min_prob > 0.0 and max_marg <= 1e-14 and max_xz <= 1e-14 and max_moment <= 1e-14,
        {"theta_grid": theta_grid, "min_probability": min_prob, "max_marginal_or_norm_error": max_marg,
         "max_abs_E_XZ": max_xz, "max_abs_E_X2Z_minus_2theta_over_9": max_moment})
    # Boundary failure check: |theta|=1.5 gives a zero cell; |theta|>1.5 negative cell.
    b150 = dist_cells(0.0, 1.5)
    b160 = dist_cells(0.0, 1.6)
    add("proposed_distribution_boundary_strict_theta_lt_1p5",
        min(p for _, _, p in b150) <= 1e-15 and min(p for _, _, p in b160) < 0,
        {"min_prob_theta_1.5": min(p for _, _, p in b150),
         "min_prob_theta_1.6": min(p for _, _, p in b160)})

    # Projection properties and exact formula verification across parameters.
    max_emap_formula = 0.0; max_ls_formula = 0.0; max_risk_formula = 0.0
    n_formula = 0
    beta_grid = [-2.5, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.5]
    theta_fit_grid = [-1.4, -1.0, -0.5, 0.0, 0.5, 1.0, 1.35, 1.4]
    gamma_grid = [-2.5, -1.5, -0.5, 0.0, 0.5, 1.5, 2.5]
    for th in theta_fit_grid:
        f_beta1 = lambda x, z, th=th: 1.0 * x * z
        # Product marginal of beta*XZ at theta (or any theta) is 0.
        proj = product_marginal_projection(f_beta1)
        max_emap_formula = max(max_emap_formula, max(abs(proj(x, z)) for x in X_VALUES for z in Z_VALUES))
        # Exact joint LS projection must be (beta*theta/3) X for all beta.
        for beta in beta_grid:
            fn = lambda x, z, beta=beta: beta * x * z
            c0, c1, c2 = linear_additive_projection(fn, 0.0, th)
            max_ls_formula = max(max_ls_formula, abs(c0), abs(c1 - beta * th / 3.0), abs(c2))
            for gamma in gamma_grid:
                Rf_brute = risk_exact(fn, 0.0, th, gamma)
                # formula with x=0 -> ln2/3; P(x=+-1,z=+1)=(3+theta)/9 etc.
                Rf_formula = (math.log(2.0) / 3.0
                              + (3.0 + th) / 9.0 * C(gamma, beta)
                              + (3.0 - th) / 9.0 * C(gamma, -beta))
                Rf_simplified = (math.log(2.0) / 3.0
                                 + (2.0 / 3.0) * math.log(2.0 * math.cosh(beta / 2.0))
                                 - (beta * th / 9.0) * math.tanh(gamma / 2.0))
                R0 = risk_exact(lambda x, z: 0.0, 0.0, th, gamma)
                RD3 = risk_exact(lambda x, z, beta=beta, th=th: beta * th / 3.0 * x, 0.0, th, gamma)
                RA = risk_exact(lambda x, z, gamma=gamma: gamma * x, 0.0, th, gamma)
                # formulas for D2, D3, oracle additive
                RD3_formula = math.log(2.0) / 3.0 + (2.0 / 3.0) * C(gamma, beta * th / 3.0)
                RA_formula = math.log(2.0) / 3.0 + (2.0 / 3.0) * C(gamma, gamma)
                max_risk_formula = max(max_risk_formula,
                                       abs(Rf_brute - Rf_formula),
                                       abs(Rf_brute - Rf_simplified),
                                       abs(R0 - math.log(2.0)),
                                       abs(RD3 - RD3_formula),
                                       abs(RA - RA_formula))
                n_formula += 1
    add("product_emap_and_joint_projection_formulas_exact",
        max_emap_formula <= 1e-13 and max_ls_formula <= 1e-13,
        {"max_product_emap_abs": max_emap_formula, "max_joint_ls_coefficient_error": max_ls_formula})
    add("exact_population_risk_formulas_verified_exhaustively",
        max_risk_formula <= 1e-12,
        {"n_parameter_combinations": n_formula, "max_abs_risk_error": max_risk_formula})

    # Proposed check beta=1, theta=1.35, gamma=1.5.
    beta = c.PROPOSED_BETA; th = c.PROPOSED_THETA; gamma = c.PROPOSED_GAMMA
    fn = lambda x, z: beta * x * z
    Rf = risk_exact(fn, 0.0, th, gamma)
    R0 = risk_exact(lambda x, z: 0.0, 0.0, th, gamma)
    RD3 = risk_exact(lambda x, z: beta * th / 3.0 * x, 0.0, th, gamma)
    RA = risk_exact(lambda x, z: gamma * x, 0.0, th, gamma)
    c0, c1, c2 = linear_additive_projection(fn, 0.0, th)
    L_D2 = R0 - Rf; L_D3 = RD3 - Rf; U = RA - Rf
    G_D2 = L_D2 - U; G_D3 = L_D3 - U; D3_D2 = RD3 - R0
    proposed = {
        "beta": beta, "theta": th, "gamma": gamma,
        "NLL_f": Rf, "NLL_D2": R0, "NLL_D3": RD3, "NLL_A_oracle_additive": RA,
        "D3_intercept": c0, "D3_slope_X": c1, "D3_slope_Z": c2,
        "L_D2": L_D2, "L_D3": L_D3, "U": U, "G_D2": G_D2, "G_D3": G_D3,
        "D3_minus_D2_risk": D3_D2,
        "E_XZ": sum(p * x * z for x, z, p in dist_cells(0.0, th)),
        "E_X2Z": sum(p * x * x * z for x, z, p in dist_cells(0.0, th)),
    }
    add("proposed_point_beta1_theta1p35_gamma1p5_exact_values",
        abs(c0) <= 1e-13 and abs(c1 - 0.45) <= 1e-13 and abs(c2) <= 1e-13
        and abs(Rf - 0.677951175674) <= 1e-10
        and abs(RD3 - 0.614609347994) <= 1e-10
        and abs(RA - 0.547750102648) <= 1e-10
        and L_D2 > 0 and L_D3 < 0 and U < 0
        and abs(L_D2 - 0.015196004886) <= 1e-8 and abs(L_D3 + 0.063341827681) <= 1e-8
        and abs(U + 0.130201073026) <= 1e-8
        and abs(G_D2 - 0.145397077912) <= 1e-8 and abs(G_D3 - 0.066859245344) <= 1e-8
        and abs(D3_D2 + 0.078537832566) <= 1e-8,
        proposed)

    # Exact parameter-region scan: strict and practical sign reversals for proposed construction.
    region_counts = {
        "grid_beta_theta_gamma": {}, "strict_D2_pos_D3_neg": 0, "practical_D2_pos_D3_neg": 0,
        "strict_D2_neg_D3_pos": 0, "total": 0,
    }
    examples = {}
    for beta_r in np.linspace(-3.0, 3.0, 61):
        for th_r in np.linspace(-1.48, 1.48, 75):
            for gamma_r in np.linspace(-3.0, 3.0, 37):
                # skip exact zero duplicates minimally; evaluate formulas (fast, no need enumeration here)
                Rf_r = (math.log(2.0) / 3.0
                        + (2.0 / 3.0) * math.log(2.0 * math.cosh(beta_r / 2.0))
                        - (beta_r * th_r / 9.0) * math.tanh(gamma_r / 2.0))
                R0_r = math.log(2.0)
                RD3_r = math.log(2.0) / 3.0 + (2.0 / 3.0) * C(gamma_r, beta_r * th_r / 3.0)
                L2 = R0_r - Rf_r; L3 = RD3_r - Rf_r
                region_counts["total"] += 1
                if L2 > 0 and L3 < 0:
                    region_counts["strict_D2_pos_D3_neg"] += 1
                    if L2 >= c.PRACTICAL and L3 <= -c.PRACTICAL:
                        region_counts["practical_D2_pos_D3_neg"] += 1
                elif L2 < 0 and L3 > 0:
                    region_counts["strict_D2_neg_D3_pos"] += 1
    # analytic L_D2>0 threshold check for gamma>0, beta>0: theta > 6 ln cosh(beta/2)/(beta tanh(gamma/2))
    threshold_checks = []
    for beta_r, gamma_r in ((1.0, 1.5), (0.5, 1.5), (1.5, 1.5), (1.0, 0.5), (1.0, 2.5)):
        threshold = 6.0 * math.log(math.cosh(beta_r / 2.0)) / (beta_r * math.tanh(gamma_r / 2.0))
        if threshold < 1.5:
            lo = (threshold + 1.5) / 2.0
            hi = min(1.49, max(lo, threshold + 0.01))
            # Check sign across threshold and formula equality of boundary
            L_side = (beta_r * (threshold - 0.01) * math.tanh(gamma_r / 2.0) / 9.0
                      - (2.0 / 3.0) * math.log(math.cosh(beta_r / 2.0)))
            L_at = (beta_r * threshold * math.tanh(gamma_r / 2.0) / 9.0
                    - (2.0 / 3.0) * math.log(math.cosh(beta_r / 2.0)))
            threshold_checks.append({"beta": beta_r, "gamma": gamma_r, "theta_threshold_L_D2_pos": threshold,
                                     "L_at_threshold": L_at, "L_slightly_below": L_side})
    add("parameter_region_scan_and_L_D2_analytic_threshold",
        region_counts["total"] > 100000 and region_counts["strict_D2_pos_D3_neg"] > 0
        and all(abs(x["L_at_threshold"]) <= 1e-12 and x["L_slightly_below"] < 0 for x in threshold_checks),
        {"region_counts": region_counts, "L_D2_threshold_checks": threshold_checks})

    # Boundary cases.
    cases = {}
    for name, b_r, th_r, g_r in (
        ("theta0_beta1_gamma1.5", 1.0, 0.0, 1.5),
        ("beta0_gamma1.5", 0.0, 1.35, 1.5),
        ("gamma0_beta1_theta1.35", 1.0, 1.35, 0.0),
        ("theta_neg1.35_beta1_gamma1.5", 1.0, -1.35, 1.5),
        ("theta1.4_beta1_gamma1.5", 1.0, 1.4, 1.5),
    ):
        Rf_b = risk_exact(lambda x, z, b=b_r: b * x * z, 0.0, th_r, g_r)
        R0_b = risk_exact(lambda x, z: 0.0, 0.0, th_r, g_r)
        RD3_b = risk_exact(lambda x, z, b=b_r, t=th_r: b * t / 3.0 * x, 0.0, th_r, g_r)
        cases[name] = {"NLL_f": Rf_b, "L_D2": R0_b - Rf_b, "L_D3": RD3_b - Rf_b,
                       "strict_reversal": bool((R0_b - Rf_b) > 0 and (RD3_b - Rf_b) < 0)}
    add("boundary_cases_no_reversal_at_theta0_beta0_gamma0_negative_theta",
        (not cases["theta0_beta1_gamma1.5"]["strict_reversal"])
        and (not cases["beta0_gamma1.5"]["strict_reversal"])
        and (not cases["gamma0_beta1_theta1.35"]["strict_reversal"])
        and (not cases["theta_neg1.35_beta1_gamma1.5"]["strict_reversal"])
        and cases["theta1.4_beta1_gamma1.5"]["strict_reversal"], cases)

    # Equivalent generalized distribution family and population-optimal logistic check.
    max_ls_general = 0.0
    for a_r in (-0.5, 0.0, 0.5):
        for b_r in (-1.2, 0.0, 1.2):
            cells = dist_cells(a_r, b_r)
            if min(p for _, _, p in cells) <= 0:
                continue
            # Covariance/moment predictions
            cov = sum(p * x * z for x, z, p in cells)
            mix = sum(p * x * x * z for x, z, p in cells)
            max_ls_general = max(max_ls_general, abs(cov - 2 * a_r / 3), abs(mix - 2 * b_r / 9))
            # linear projection of beta XZ
            c0g, c1g, c2g = linear_additive_projection(lambda x, z: x * z, a_r, b_r)
    add("generalized_distribution_moment_identities",
        max_ls_general <= 1e-13, {"max_abs_error": max_ls_general,
                                   "family": "P_{a,b}(x,z)=[1+z(a x+b(x^2-2/3))]/6"})

    # Population-optimal additive and bilinear logistic fits at proposed point:
    # oracle additive = gamma X exactly; bilinear class contains true additive logit; residual gradient zero.
    a_star = fit_population_logistic(lambda x, z: [1.0, x, z], 0.0, th, gamma)
    b_star = fit_population_logistic(lambda x, z: [1.0, x, z, x * z], 0.0, th, gamma)
    add("population_optimal_additive_and_bilinear_verification_proposed_point",
        abs(a_star["w"][1] - gamma) <= 1e-6 and abs(a_star["w"][0]) <= 1e-6
        and abs(a_star["w"][2]) <= 1e-6 and a_star["grad_inf"] <= 1e-9
        and abs(b_star["w"][1] - gamma) <= 1e-6 and abs(b_star["w"][3]) <= 1e-6
        and abs(b_star["w"][0]) <= 1e-6 and abs(b_star["w"][2]) <= 1e-6
        and b_star["grad_inf"] <= 1e-9,
        {"A_star_coeff": a_star["w"].tolist(), "B_star_coeff": b_star["w"].tolist(),
         "A_star_grad_inf": a_star["grad_inf"], "B_star_grad_inf": b_star["grad_inf"],
         "NLL_A_star_fit": a_star["objective"], "NLL_B_star_fit": b_star["objective"],
         "NLL_A_star_exact": RA, "NLL_B_star_true_logit": Rf})

    failed_conjectures.extend([
        {"conjecture": "Fixed uniform marginals and zero linear correlation E[XZ]=0 imply zero product-marginal/joint projection discrepancy or no diagnostic sign reversal.",
         "counterexample": "The proposed distribution has E[XZ]=0 and full support yet E[X^2 Z]=2 theta/9 != 0, giving joint LS projection beta theta X/3 and a sign reversal at beta=1, theta=1.35, gamma=1.5.",
         "evidence": proposed},
        {"conjecture": "The mixed-third-moment mechanism produces a D2-to-D3 sign reversal for all nonzero theta, beta, gamma.",
         "counterexample": "The sign depends on the product beta*theta, gamma, and magnitude; boundary cases theta=0, beta=0, gamma=0, or theta<0 do not show the stated positivity pattern, and L_D2>0 requires an explicit magnitude threshold.",
         "evidence": {"region_counts": region_counts, "boundary_cases": cases}},
        {"conjecture": "A joint linear projection D3 of the teacher equals supervised additive retraining or is always predictively better than both f and D2.",
         "counterexample": "D3 is a least-squares logit projection, not risk minimization: at the proposed point NLL(D3)=0.6146 > NLL(A*)=0.5478 (G_D3=+0.0669), and parameter regions exist where L_D3>0 (projection worsens over f) and where D3 is worse than D2.",
         "evidence": {"proposed": proposed, "region_counts": region_counts}},
        {"conjecture": "Finite-sample risk ordering is determined by logit projection geometry alone.",
         "counterexample": "Logit LS projection differs from logistic risk projection; population risk uses sigmoid nonlinearity and true labels, so logit discrepancies and predictive-risk discrepancies must be evaluated separately (deferred to Tasks 2-3 protocol).",
         "evidence": {"D3_vs_oracle_gap": G_D3}},
    ])

    all_ok = all(x["passed"] for x in checks)
    receipt = {
        "schema_version": "paper_a_a2s7b_math_verification_receipt_v1",
        "status": "A2S7B_MATH_VERIFIED" if all_ok else "A2S7B_MATH_FAILED",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD,
        "official_emap": {"commit": c.OFFICIAL_EMAP_COMMIT, "reference_file": "EMAP_EMNLP2020/emap.py",
                          "sha256": c.sha_file(emap_path)},
        "checks_total": len(checks), "checks_passed": sum(1 for x in checks if x["passed"]),
        "all_checks_passed": bool(all_ok), "checks": checks,
        "proposed_check": proposed,
        "parameter_region_summary": {"region_counts": region_counts,
                                     "grid_note": "beta in [-3,3] 61 pts x theta in (-1.5,1.5) 75 pts x gamma in [-3,3] 37 pts",
                                     "L_D2_positive_condition": "for beta,gamma>0: theta > 6*ln(cosh(beta/2))/(beta*tanh(gamma/2)); otherwise sign follows exact formula",
                                     "L_D3_negative_condition": "exact condition C(gamma,beta*theta/3) < (3/2)*ln(2 cosh(beta/2)) - (beta*theta/6)*tanh(gamma/2), equivalently L_D3<0",
                                     "symmetry": "R_f, R_D3, L_D2, L_D3 depend on beta*theta together with |beta|; flipping both beta and theta leaves them unchanged."},
        "boundary_cases": cases,
        "failed_conjectures": failed_conjectures,
        "assumptions_and_limits": [
            "Discrete finite-support distribution on six cells with strict full support |theta|<1.5; boundary theta=1.5 sets one cell probability to zero and |theta|>1.5 is invalid.",
            "f=beta X Z is a fixed scalar-logit binary teacher; ground-truth labels follow sigmoid(gamma X); D2 is product-marginal EMAP under uniform marginals; D3 is exact population least-squares projection onto [1,X,Z]; A* is the population-optimal additive logistic predictor on [1,X,Z] (equal to gamma X here).",
            "L=NLL(D2)-NLL(f); U=NLL(A*)-NLL(f); G=NLL(P)-NLL(A*)=L-U. Fixed teachers, population-optimal predictors, and finite-sample fitted learners are distinct estimands and are not conflated.",
            "The construction is a synthetic diagnostic showing mixed-third-moment projection geometry; it is not evidence about real datasets or a claim of unverified novelty. It extends the A2-S7A joint/product moment identity and is related to product-marginal EMAP (Hessel & Lee) and functional ANOVA scope boundaries (Lengerich et al.).",
        ],
        "timing": {"math_verify_cpu_s": c.process_cpu_seconds(), "math_verify_wall_s": float(time.time() - t0)},
        "stop_boundary": "Task 1 gate only; Task 2 protocol freeze and synthetic experiments follow; STOP after A2-S7B.",
    }
    out = c.PUBLIC_RECEIPT_DIR / "A2S7B_MATH_VERIFICATION_RECEIPT.json"
    if not all_ok and out.exists():
        c.write_json(c.stage() / "logs_v1" / f"math_failed_{int(time.time())}.json", receipt)
    else:
        c.write_json(out, receipt)
    print(json.dumps({"status": receipt["status"], "checks": receipt["checks_passed"],
                      "total": receipt["checks_total"],
                      "failed": [x["check"] for x in checks if not x["passed"]],
                      "proposed_check": {k: proposed[k] for k in ("NLL_f", "L_D2", "L_D3", "U", "G_D2", "G_D3", "D3_slope_X")},
                      "region_counts": region_counts,
                      "receipt_sha256": c.sha_file(out) if all_ok else None}, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
