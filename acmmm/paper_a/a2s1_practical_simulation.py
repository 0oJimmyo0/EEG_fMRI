"""A2-S1 Part C practical unrestricted additive logistic comparison.

Reads the frozen A2-S1 experiment configuration/hash and runs 2,000 paired draws
per distribution and n for primary lambda=1 and sensitivity lambdas {0.1,10}.
Synthetic-only; exact population NLL test risk; no real data.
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
from scipy.optimize import minimize, root
from scipy.special import expit
from scipy.stats import t as student_t

WORKTREE = Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2s1_common as common  # noqa: E402

FIT_GRAD_TOL = 1e-9
FIT_MAX_ITER = 200
SCIPY_OBJ_TOL = 1e-9
SCIPY_PARAM_TOL = 1e-5
SCIPY_GRAD_TOL = 1e-8
FD_GRAD_TOL = 1e-5

SEED_BASE = 20261220
REPS = 2000


def _design_matrices() -> tuple[np.ndarray, np.ndarray]:
    # cell order: index = x1*2 + x2 -> [00,01,10,11]
    cells = [(0, 0), (0, 1), (1, 0), (1, 1)]
    phi_A = np.stack([common.centered_design(x1, x2, False) for x1, x2 in cells], axis=0)
    phi_B = np.stack([common.centered_design(x1, x2, True) for x1, x2 in cells], axis=0)
    return phi_A, phi_B


PHI_A, PHI_B = _design_matrices()


def _nll_grad_hess(counts_cell: np.ndarray, theta: np.ndarray, phi: np.ndarray, lam: float) -> tuple[float, np.ndarray, np.ndarray]:
    """Regularized summed NLL, gradient, Hessian for one draw counts_cell shape (4,2) = [n_y0, n_y1]."""
    eta = phi @ theta
    # NLL = n0*softplus(eta) + n1*softplus(-eta)
    sp_pos = np.logaddexp(0.0, eta)
    sp_neg = np.logaddexp(0.0, -eta)
    nll = float(np.sum(counts_cell[:, 0] * sp_pos + counts_cell[:, 1] * sp_neg))
    q = expit(eta)
    n = counts_cell[:, 0] + counts_cell[:, 1]
    resid = n * q - counts_cell[:, 1]
    grad = phi.T @ resid
    grad_reg = grad.copy()
    grad_reg[1:] += lam * theta[1:]
    w = n * q * (1.0 - q)
    hess = phi.T @ (w[:, None] * phi)
    hess_reg = hess.copy()
    hess_reg[1:, 1:] += lam * np.eye(phi.shape[1] - 1)
    obj = nll + 0.5 * lam * float(np.dot(theta[1:], theta[1:]))
    return float(obj), grad_reg, hess_reg


def fit_draw(counts_cell: np.ndarray, phi: np.ndarray, lam: float) -> dict[str, Any]:
    """Fit one draw using common single-class fallback or damped Newton."""
    counts_cell = np.asarray(counts_cell, dtype=np.float64)
    p = phi.shape[1]
    n0 = float(np.sum(counts_cell[:, 0]))
    n1 = float(np.sum(counts_cell[:, 1]))
    n_total = n0 + n1
    if n_total <= 0:
        raise ValueError("Empty training count draw")
    if n1 == 0.0 or n0 == 0.0:
        # Predeclared common finite single-class fallback: intercept-only Beta(1,1) smoothing, slopes 0.
        theta = np.zeros(p, dtype=np.float64)
        theta[0] = math.log((n1 + 1.0) / (n0 + 1.0))
        # For a single-class draw the fallback is not a fitted optimum; objective/gradient checks do not apply.
        return {
            "theta": theta,
            "fallback_single_class": True,
            "converged": True,
            "iterations": 0,
            "grad_inf": 0.0,
            "objective": float("nan"),
            "hessian_min_eig": float("nan"),
            "fallback_objective": _fallback_objective(counts_cell, theta, phi, lam),
        }
    theta = np.zeros(p, dtype=np.float64)
    converged = False
    it = 0
    obj = float("inf")
    grad = np.zeros(p)
    hess = np.zeros((p, p))
    for it in range(1, FIT_MAX_ITER + 1):
        obj, grad, hess = _nll_grad_hess(counts_cell, theta, phi, lam)
        gnorm = float(np.max(np.abs(grad)))
        if gnorm <= FIT_GRAD_TOL:
            converged = True
            break
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError(f"Singular Hessian in Newton fit at iter {it}") from exc
        direction = -step
        slope = float(grad @ direction)
        if not np.isfinite(slope) or slope >= 0.0:
            raise RuntimeError(f"Non-descent Newton direction at iter {it}: slope={slope}")
        alpha = 1.0
        accepted = False
        obj_floor = 1e-13 * max(1.0, abs(obj))
        for _ in range(80):
            cand = theta + alpha * direction
            cand_obj, cand_grad, _ = _nll_grad_hess(counts_cell, cand, phi, lam)
            cand_gnorm = float(np.max(np.abs(cand_grad)))
            armijo_ok = np.isfinite(cand_obj) and cand_obj <= obj + 1e-4 * alpha * slope + obj_floor
            near_optimal_gradient_ok = bool(
                np.isfinite(cand_obj)
                and cand_gnorm <= FIT_GRAD_TOL
                and cand_obj <= obj + 1e-10 * max(1.0, abs(obj))
            )
            if armijo_ok or near_optimal_gradient_ok:
                theta = cand
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            raise RuntimeError(f"Newton line search failed at iter {it}")
    # Recompute final diagnostics.
    obj, grad, hess = _nll_grad_hess(counts_cell, theta, phi, lam)
    gnorm = float(np.max(np.abs(grad)))
    eigmin = float(np.linalg.eigvalsh(hess).min())
    if not converged or gnorm > FIT_GRAD_TOL or eigmin <= 0.0 or not np.all(np.isfinite(theta)):
        raise RuntimeError(f"Newton fit failed convergence/gradient/Hessian checks: conv={converged}, gnorm={gnorm}, eigmin={eigmin}")
    return {
        "theta": theta,
        "fallback_single_class": False,
        "converged": True,
        "iterations": int(it),
        "grad_inf": gnorm,
        "objective": float(obj),
        "hessian_min_eig": eigmin,
        "fallback_objective": None,
    }


def _fallback_objective(counts_cell: np.ndarray, theta: np.ndarray, phi: np.ndarray, lam: float) -> float:
    # Objective at fallback theta (unbounded optimum not attained for single-class on unpenalized intercept).
    eta = phi @ theta
    sp_pos = np.logaddexp(0.0, eta)
    sp_neg = np.logaddexp(0.0, -eta)
    nll = float(np.sum(counts_cell[:, 0] * sp_pos + counts_cell[:, 1] * sp_neg))
    return float(nll + 0.5 * lam * float(np.dot(theta[1:], theta[1:])))


def _scipy_direct_obj_grad(counts_cell: np.ndarray, theta: np.ndarray, phi: np.ndarray, lam: float) -> tuple[float, np.ndarray]:
    # Independent implementation using expit/logaddexp and explicit count sums for SciPy parity.
    eta = phi @ theta
    q = expit(eta)
    nll = 0.0
    for i in range(4):
        n0 = float(counts_cell[i, 0])
        n1 = float(counts_cell[i, 1])
        # Stable direct: y=0 loss log(1+exp(eta)); y=1 loss log(1+exp(-eta)).
        nll += n0 * float(np.logaddexp(0.0, eta[i])) + n1 * float(np.logaddexp(0.0, -eta[i]))
    obj = nll + 0.5 * lam * float(np.sum(theta[1:] ** 2))
    grad = np.zeros_like(theta)
    for i in range(4):
        n = float(counts_cell[i, 0] + counts_cell[i, 1])
        for j in range(phi.shape[1]):
            grad[j] += (n * q[i] - float(counts_cell[i, 1])) * float(phi[i, j])
    grad[1:] += lam * theta[1:]
    return float(obj), grad


def scipy_fit_draw(counts_cell: np.ndarray, phi: np.ndarray, lam: float) -> dict[str, Any]:
    n0 = float(np.sum(counts_cell[:, 0]))
    n1 = float(np.sum(counts_cell[:, 1]))
    p = phi.shape[1]
    if n1 == 0.0 or n0 == 0.0:
        theta = np.zeros(p)
        theta[0] = math.log((n1 + 1.0) / (n0 + 1.0))
        return {"theta": theta, "fallback_single_class": True, "success": True, "objective": float("nan"), "grad_inf": 0.0}
    res = minimize(
        lambda th: _scipy_direct_obj_grad(counts_cell, th, phi, lam)[0],
        np.zeros(p), method="L-BFGS-B",
        jac=lambda th: _scipy_direct_obj_grad(counts_cell, th, phi, lam)[1],
        options={"gtol": 1e-12, "ftol": 1e-15, "maxiter": 1000, "maxls": 100},
    )
    raw_obj, raw_grad = _scipy_direct_obj_grad(counts_cell, res.x, phi, lam)
    raw_grad_inf = float(np.max(np.abs(raw_grad)))
    if not res.success:
        # Preserve L-BFGS-B failure evidence but still report; caller checks success.
        return {
            "theta": res.x, "fallback_single_class": False, "success": False,
            "objective": float(raw_obj), "grad_inf": raw_grad_inf,
            "raw_lbfgsb_grad_inf": raw_grad_inf, "root_polish_success": False,
            "nit": int(getattr(res, "nit", -1)), "message": str(res.message),
        }
    # L-BFGS-B stops at flat-objective function precision before gradient <=1e-8 on
    # high-count draws; polish the gradient to zero with SciPy root using analytic
    # Jacobian (Hessian), independently of production Newton implementation.
    def grad_fun(th: np.ndarray) -> np.ndarray:
        return _scipy_direct_obj_grad(counts_cell, th, phi, lam)[1]

    def hess_fun(th: np.ndarray) -> np.ndarray:
        _, _, H = _nll_grad_hess(counts_cell, th, phi, lam)
        return H

    rr = root(grad_fun, res.x, jac=hess_fun, method="hybr", options={"xtol": 1e-12})
    obj_p, grad_p = _scipy_direct_obj_grad(counts_cell, rr.x, phi, lam)
    grad_p_inf = float(np.max(np.abs(grad_p)))
    root_polish_ok = bool(np.all(np.isfinite(rr.x)) and np.isfinite(obj_p) and grad_p_inf <= SCIPY_GRAD_TOL)
    return {
        "theta": rr.x,
        "fallback_single_class": False,
        "success": bool(res.success and root_polish_ok),
        "objective": float(obj_p),
        "grad_inf": grad_p_inf,
        "raw_lbfgsb_obj": float(raw_obj),
        "raw_lbfgsb_grad_inf": raw_grad_inf,
        "root_returned_success": bool(rr.success),
        "root_polish_success": root_polish_ok,
        "root_message": str(rr.message),
        "nit": int(getattr(res, "nit", -1)),
        "message": str(res.message),
    }


def population_risk_from_theta(theta_batch: np.ndarray, phi: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Evaluate exact population NLL for a batch of fitted parameter vectors (R,p)."""
    px = P.sum(axis=2)  # (2,2)
    p1 = P[:, :, 1] / px
    px_flat = px.reshape(4)
    p1_flat = p1.reshape(4)
    eta = theta_batch @ phi.T  # (R,4)
    # NLL test: px * [p1*softplus(-eta) + (1-p1)*softplus(eta)]
    loss = px_flat[None, :] * (
        p1_flat[None, :] * np.logaddexp(0.0, -eta)
        + (1.0 - p1_flat[None, :]) * np.logaddexp(0.0, eta)
    )
    return loss.sum(axis=1)


def draw_counts(P: np.ndarray, n: int, reps: int, seed: int) -> np.ndarray:
    probs = P.reshape(-1).astype(np.float64)
    if abs(float(probs.sum()) - 1.0) > 1e-13:
        raise ValueError("Distribution does not sum to 1")
    rng = np.random.default_rng(int(seed))
    draws = rng.multinomial(int(n), probs, size=int(reps))
    return draws.astype(np.int64).reshape(int(reps), 2, 2, 2)


def fit_batch(counts: np.ndarray, model: str, lam: float) -> dict[str, Any]:
    phi = PHI_A if model == "A" else PHI_B
    reps = counts.shape[0]
    p = phi.shape[1]
    thetas = np.zeros((reps, p), dtype=np.float64)
    fallbacks = np.zeros(reps, dtype=bool)
    iterations = np.zeros(reps, dtype=np.int64)
    grads = np.zeros(reps, dtype=np.float64)
    eigmin = np.zeros(reps, dtype=np.float64)
    objectives = np.full(reps, np.nan, dtype=np.float64)
    fallback_objs = np.full(reps, np.nan, dtype=np.float64)
    for i in range(reps):
        c = counts[i].reshape(4, 2).astype(np.float64)
        res = fit_draw(c, phi, lam)
        thetas[i] = res["theta"]
        fallbacks[i] = bool(res["fallback_single_class"])
        iterations[i] = int(res["iterations"])
        grads[i] = float(res["grad_inf"])
        eigmin[i] = float(res["hessian_min_eig"]) if np.isfinite(res["hessian_min_eig"]) else 0.0
        objectives[i] = float(res["objective"])
        if res["fallback_objective"] is not None:
            fallback_objs[i] = float(res["fallback_objective"])
    nonfallback = ~fallbacks
    if np.any(nonfallback) and float(np.max(grads[nonfallback])) > FIT_GRAD_TOL:
        raise RuntimeError(f"Gradient tolerance violation: {np.max(grads[nonfallback])}")
    return {
        "theta": thetas,
        "fallback": fallbacks,
        "iterations": iterations,
        "grad_inf": grads,
        "hessian_min_eig": eigmin,
        "objectives": objectives,
        "fallback_objectives": fallback_objs,
        "n_fallbacks": int(fallbacks.sum()),
        "max_grad_nonfallback": float(np.max(grads[nonfallback])) if np.any(nonfallback) else 0.0,
        "max_iterations": int(iterations.max()),
    }


def _mean_se(x: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, dtype=np.float64)
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    return mean, float(sd / math.sqrt(x.size))


def _individual_ci(mean: float, se: float, df: int) -> tuple[float, float]:
    crit = float(student_t.ppf(0.975, df))
    return float(mean - crit * se), float(mean + crit * se)


def _simultaneous_crit(df: int, family_m: int) -> float:
    return float(student_t.ppf(1.0 - 0.05 / (2.0 * family_m), df))


def _minimax_randomized_regret(dP: float, dQ: float) -> dict[str, Any]:
    """Compute deterministic/randomized minimax worst-case fixed-action regret from mean gaps.

    dP = mean(R_B - R_A) on P; dQ = mean(R_B - R_A) on Q. Positive d means A better.
    Fixed-A regret on P = max(0, dP)? Wait if dP>0, R_B>R_A so A better, regret of A=0;
    regret of B=R_B-R_A=dP. Thus regret_A_P=max(0,-dP), regret_B_P=max(0,dP).
    """
    reg_A_P, reg_B_P = max(0.0, -dP), max(0.0, dP)
    reg_A_Q, reg_B_Q = max(0.0, -dQ), max(0.0, dQ)
    det_A = max(reg_A_P, reg_A_Q)
    det_B = max(reg_B_P, reg_B_Q)
    # alpha = probability on A: f_P(alpha)=alpha*reg_A_P+(1-alpha)*reg_B_P = reg_B_P + alpha*(reg_A_P-reg_B_P)
    aP, bP = reg_A_P - reg_B_P, reg_B_P
    aQ, bQ = reg_A_Q - reg_B_Q, reg_B_Q
    candidates = [0.0, 1.0]
    denom = aP - aQ
    if abs(denom) > 1e-15:
        alpha = (bQ - bP) / denom
        if 0.0 <= alpha <= 1.0:
            candidates.append(float(alpha))
    best = None
    for alpha in candidates:
        fP = aP * alpha + bP
        fQ = aQ * alpha + bQ
        val = max(fP, fQ)
        if best is None or val < best[0] - 1e-15:
            best = (val, alpha, fP, fQ)
    assert best is not None
    return {
        "fixed_A_regret_P": float(reg_A_P),
        "fixed_A_regret_Q": float(reg_A_Q),
        "fixed_B_regret_P": float(reg_B_P),
        "fixed_B_regret_Q": float(reg_B_Q),
        "deterministic_action_A_worst_case": float(det_A),
        "deterministic_action_B_worst_case": float(det_B),
        "deterministic_minimax_worst_case_regret": float(min(det_A, det_B)),
        "randomized_minimax_alpha_on_A": float(best[1]),
        "randomized_minimax_worst_case_regret": float(best[0]),
        "randomized_equalizer_regret_P": float(best[2]),
        "randomized_equalizer_regret_Q": float(best[3]),
    }


def run(stage: Path, public_receipt: Path) -> dict[str, Any]:
    t0 = time.time()
    common.require_scope(stage)
    historical = common.check_preserved_history()
    cfg_path = WORKTREE / "acmmm/paper_a/A2S1_FROZEN_EXPERIMENT_CONFIG.json"
    freeze_receipt_path = common.PUBLIC_RECEIPT_DIR / "A2S1_PROTOCOL_FREEZE_RECEIPT.json"
    if not cfg_path.is_file() or not freeze_receipt_path.is_file():
        raise FileNotFoundError("Frozen config/receipt missing")
    cfg_sha = common.sha256_file(cfg_path)
    freeze = json.loads(freeze_receipt_path.read_text(encoding="utf-8"))
    if freeze.get("status") != "A2S1_PART_C_D_PROTOCOL_FROZEN_BEFORE_PRACTICAL_SCORING" or not freeze.get("all_validation_checks_passed"):
        raise ValueError("Protocol freeze receipt invalid")
    if freeze.get("public_config_sha256") != cfg_sha:
        raise ValueError("Frozen config hash mismatch")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if common.canonical_sha(cfg) != freeze["config_canonical_sha256"]:
        raise ValueError("Frozen config canonical hash mismatch")
    if cfg.get("starting_head") != common.EXPECTED_START_HEAD:
        raise ValueError("Frozen config starting head mismatch")
    c_cfg = cfg["part_c_practical_protocol"]
    if list(c_cfg["n_sizes"]) != list(common.N_SIZES) or int(c_cfg["replicates_per_distribution_n"]) != REPS:
        raise ValueError("Frozen n sizes/reps mismatch")

    math_receipt = common.PUBLIC_RECEIPT_DIR / "A2S1_MATH_VERIFICATION_RECEIPT.json"
    math = json.loads(math_receipt.read_text(encoding="utf-8"))
    if math.get("status") != "A2S1_MATH_VERIFICATION_PASSED" or not math.get("all_checks_passed"):
        raise ValueError("Math verification not passed")
    s = float(math["primary_pair"]["s_root"])
    P = common.joint_distribution(s, s)
    Q = common.joint_distribution(common.PRIMARY_T, common.PRIMARY_U)
    dists = {"P": P, "Q": Q}

    lambdas = [("primary", 1.0), ("sens_0p1", 0.1), ("sens_10", 10.0)]
    all_condition_records: dict[str, Any] = {}
    risks_npz: dict[str, np.ndarray] = {}
    thetas_npz: dict[str, np.ndarray] = {}
    draw_hashes: dict[str, str] = {}
    fit_diagnostics: dict[str, Any] = {}
    count_store: dict[tuple[str, int], np.ndarray] = {}
    # First generate all draws deterministically and fit all conditions.
    for dist_idx, dist_name in enumerate(("P", "Q")):
        for n in common.N_SIZES:
            seed = SEED_BASE + 10000 * dist_idx + int(n)
            counts = draw_counts(dists[dist_name], int(n), REPS, seed)
            count_store[(dist_name, int(n))] = counts
            draw_hashes[f"{dist_name}_n{n}"] = common.sha256_file_bytes if hasattr(common, "sha256_file_bytes") else __import__("hashlib").sha256(counts.tobytes()).hexdigest()
            for lam_tag, lam in lambdas:
                fitA = fit_batch(counts, "A", float(lam))
                fitB = fit_batch(counts, "B", float(lam))
                riskA = population_risk_from_theta(fitA["theta"], PHI_A, dists[dist_name])
                riskB = population_risk_from_theta(fitB["theta"], PHI_B, dists[dist_name])
                if not (np.all(np.isfinite(riskA)) and np.all(np.isfinite(riskB))):
                    raise RuntimeError(f"Nonfinite population risk in {dist_name}, n={n}, lambda={lam}")
                key = f"{dist_name}_n{n}_{lam_tag}"
                meanA, seA = _mean_se(riskA)
                meanB, seB = _mean_se(riskB)
                diff = riskB - riskA
                meanD, seD = _mean_se(diff)
                loD, hiD = _individual_ci(meanD, seD, REPS - 1)
                rec = {
                    "distribution": dist_name,
                    "n": int(n),
                    "lambda_tag": lam_tag,
                    "lambda": float(lam),
                    "seed": int(seed),
                    "replicates": REPS,
                    "mean_risk_A_nats": meanA,
                    "se_risk_A_nats": seA,
                    "mean_risk_B_nats": meanB,
                    "se_risk_B_nats": seB,
                    "paired_mean_difference_B_minus_A_nats": meanD,
                    "paired_se_difference_nats": seD,
                    "individual_95_ci_difference_nats": [loD, hiD],
                    "optimal_learner_by_mean_risk": "A" if meanA < meanB else "B",
                    "mean_advantage_optimal_nats": float(abs(meanB - meanA)),
                    "fallback_count_A": fitA["n_fallbacks"],
                    "fallback_count_B": fitB["n_fallbacks"],
                    "fallback_frequency_A": float(fitA["n_fallbacks"] / REPS),
                    "fallback_frequency_B": float(fitB["n_fallbacks"] / REPS),
                    "max_grad_nonfallback_A": fitA["max_grad_nonfallback"],
                    "max_grad_nonfallback_B": fitB["max_grad_nonfallback"],
                    "max_iterations_A": fitA["max_iterations"],
                    "max_iterations_B": fitB["max_iterations"],
                }
                all_condition_records[key] = rec
                risks_npz[f"risks__{key}__A"] = np.asarray(riskA, dtype=np.float64)
                risks_npz[f"risks__{key}__B"] = np.asarray(riskB, dtype=np.float64)
                thetas_npz[f"theta__{key}__A"] = np.asarray(fitA["theta"], dtype=np.float64)
                thetas_npz[f"theta__{key}__B"] = np.asarray(fitB["theta"], dtype=np.float64)
                fit_diagnostics[key] = {"A": fitA, "B": fitB, "riskA": riskA, "riskB": riskB}
                # Save representative diagnostic arrays for parity subset before dropping diagnostics.
                fit_diagnostics[key]["idx_max_gap"] = int(np.argmax(np.abs(diff)))
                fit_diagnostics[key]["idx_max_grad"] = int(np.argmax(np.maximum(fitA["grad_inf"], fitB["grad_inf"])))

    # Add intervals (primary simultaneous family m=12; sensitivity m=24 across two sensitivity lambdas total).
    primary_family_crit = _simultaneous_crit(REPS - 1, 12)
    sens_family_crit = _simultaneous_crit(REPS - 1, 24)
    for key, rec in all_condition_records.items():
        m, se = float(rec["paired_mean_difference_B_minus_A_nats"]), float(rec["paired_se_difference_nats"])
        if rec["lambda_tag"] == "primary":
            crit = primary_family_crit
            family = 12
        else:
            crit = sens_family_crit
            family = 24
        rec["simultaneous_95_ci_difference_nats"] = [float(m - crit * se), float(m + crit * se)]
        rec["simultaneous_family_size"] = family
        rec["simultaneous_95_critical_t"] = crit
        rec["simultaneous_interval_excludes_zero_positive"] = bool(m - crit * se > 0.0)
        rec["simultaneous_interval_excludes_zero_negative"] = bool(m + crit * se < 0.0)

    # Primary progression evaluation at lambda=1.
    primary_summary_by_n = {}
    progression_criteria_by_n = {}
    for n in common.N_SIZES:
        Pkey = f"P_n{n}_primary"
        Qkey = f"Q_n{n}_primary"
        rp = all_condition_records[Pkey]
        rq = all_condition_records[Qkey]
        dp = float(rp["paired_mean_difference_B_minus_A_nats"])
        dq = float(rq["paired_mean_difference_B_minus_A_nats"])
        p_ci = rp["simultaneous_95_ci_difference_nats"]
        q_ci = rq["simultaneous_95_ci_difference_nats"]
        opposite = bool((dp > 0.0 and dq < 0.0) or (dp < 0.0 and dq > 0.0))
        # Primary required orientation A better P (dP>0) and B better Q (dQ<0); report both orientations separately.
        crit = {
            "n": int(n),
            "paired_mean_difference_P_B_minus_A_nats": dp,
            "paired_mean_difference_Q_B_minus_A_nats": dq,
            "opposite_signs": opposite,
            "orientation_A_better_P_and_B_better_Q": bool(dp > 0.0 and dq < 0.0),
            "orientation_B_better_P_and_A_better_Q": bool(dp < 0.0 and dq > 0.0),
            "simultaneous_ci_P": p_ci,
            "simultaneous_ci_Q": q_ci,
            "simultaneous_P_excludes_zero_in_A_better_direction": bool(p_ci[0] > 0.0 if dp > 0 else p_ci[1] < 0.0),
            "simultaneous_Q_excludes_zero_in_B_better_direction": bool(q_ci[1] < 0.0 if dq < 0 else q_ci[0] > 0.0),
            "absolute_advantage_P_ge_0p005": bool(abs(dp) >= 0.005),
            "absolute_advantage_Q_ge_0p005": bool(abs(dq) >= 0.005),
        }
        crit["primary_practical_progression_met_at_n"] = bool(
            crit["opposite_signs"]
            and crit["simultaneous_P_excludes_zero_in_A_better_direction"]
            and crit["simultaneous_Q_excludes_zero_in_B_better_direction"]
            and crit["absolute_advantage_P_ge_0p005"]
            and crit["absolute_advantage_Q_ge_0p005"]
        )
        progression_criteria_by_n[n] = crit
        primary_summary_by_n[n] = {"P": rp, "Q": rq, "progression": crit}

    # Reversal frequency at lambda=1 per n using replicate index pairing across independent P/Q draws.
    reversal_freq = {}
    for n in common.N_SIZES:
        risksP = risks_npz[f"risks__P_n{n}_primary__A"], risks_npz[f"risks__P_n{n}_primary__B"]
        risksQ = risks_npz[f"risks__Q_n{n}_primary__A"], risks_npz[f"risks__Q_n{n}_primary__B"]
        A_better_P = risksP[0] < risksP[1]
        B_better_P = risksP[0] > risksP[1]
        A_better_Q = risksQ[0] < risksQ[1]
        B_better_Q = risksQ[0] > risksQ[1]
        rev_primary_orientation = A_better_P & B_better_Q
        rev_other_orientation = B_better_P & A_better_Q
        reversal_freq[str(n)] = {
            "n": int(n),
            "P_draw_level_A_better_than_B_fraction": float(np.mean(A_better_P)),
            "Q_draw_level_B_better_than_A_fraction": float(np.mean(B_better_Q)),
            "reversal_fraction_A_better_P_and_B_better_Q": float(np.mean(rev_primary_orientation)),
            "reversal_count_primary_orientation": int(np.sum(rev_primary_orientation)),
            "reversal_fraction_B_better_P_and_A_better_Q": float(np.mean(rev_other_orientation)),
            "fraction_either_reversal_orientation": float(np.mean(rev_primary_orientation | rev_other_orientation)),
            "ties_P": int(np.sum(~(A_better_P | B_better_P))),
            "ties_Q": int(np.sum(~(A_better_Q | B_better_Q))),
            "replicate_index_pairing_note": "distributions drawn independently; replicate index i paired only for reporting frozen draw-level reversal frequency; no coupling/sample reuse across distributions",
        }

    # Expected selection regret (selector observes only exact PID+n; fixed learner choices / randomized minimax) at primary lambda.
    expected_selection_regret = {}
    for n in common.N_SIZES:
        dp = float(all_condition_records[f"P_n{n}_primary"]["paired_mean_difference_B_minus_A_nats"])
        dq = float(all_condition_records[f"Q_n{n}_primary"]["paired_mean_difference_B_minus_A_nats"])
        expected_selection_regret[str(n)] = {
            "n": int(n),
            "dP_mean_RB_minus_RA": dp,
            "dQ_mean_RB_minus_RA": dq,
            **_minimax_randomized_regret(dp, dq),
        }

    # Independent SciPy parity representative subset and finite-difference check.
    parity_records = []
    max_obj_diff = 0.0
    max_param_diff = 0.0
    max_scipy_grad = 0.0
    max_raw_lbfgsb_grad = 0.0
    parity_checked = 0
    finite_diff_done = False
    max_fd_grad_err = 0.0
    for dist_name in ("P", "Q"):
        for n in common.N_SIZES:
            counts = count_store[(dist_name, int(n))]
            for lam_tag, lam in lambdas:
                key = f"{dist_name}_n{n}_{lam_tag}"
                diag = fit_diagnostics[key]
                idx_set = {0, 1, 2, 3, 4, int(diag["idx_max_gap"]), int(diag["idx_max_grad"])}
                for model in ("A", "B"):
                    phi = PHI_A if model == "A" else PHI_B
                    for idx in sorted(idx_set):
                        c = counts[idx].reshape(4, 2).astype(np.float64)
                        th_new = diag[model]["theta"][idx]
                        res_s = scipy_fit_draw(c, phi, float(lam))
                        if bool(diag[model]["fallback"][idx]) != bool(res_s["fallback_single_class"]):
                            raise RuntimeError(f"Fallback parity mismatch {key} {model} idx{idx}")
                        if bool(diag[model]["fallback"][idx]):
                            # Compare fallback theta exactly.
                            pdiff = float(np.max(np.abs(th_new - res_s["theta"])))
                            odiff = 0.0
                            sgrad = 0.0
                        else:
                            obj_new = float(diag[model]["objectives"][idx])
                            obj_s = float(res_s["objective"])
                            odiff = float(abs(obj_new - obj_s))
                            pdiff = float(np.max(np.abs(th_new - res_s["theta"])))
                            sgrad = float(res_s["grad_inf"])
                            if not res_s["success"]:
                                raise RuntimeError(f"SciPy parity fit not successful {key} {model} idx{idx}: {res_s.get('message')}")
                        max_obj_diff = max(max_obj_diff, odiff)
                        max_param_diff = max(max_param_diff, pdiff)
                        max_scipy_grad = max(max_scipy_grad, sgrad)
                        if "raw_lbfgsb_grad_inf" in res_s:
                            max_raw_lbfgsb_grad = max(max_raw_lbfgsb_grad, float(res_s["raw_lbfgsb_grad_inf"]))
                        parity_checked += 1
                        parity_records.append({
                            "key": key, "model": model, "draw_index": int(idx),
                            "fallback": bool(diag[model]["fallback"][idx]),
                            "objective_abs_diff": odiff, "param_max_abs_diff": pdiff,
                            "scipy_grad_inf": sgrad, "scipy_success": bool(res_s["success"]),
                        })
                        if not finite_diff_done and not bool(diag[model]["fallback"][idx]) and dist_name == "P" and n == 32 and lam_tag == "primary":
                            theta = th_new.copy()
                            obj0, grad_analytic, _ = _nll_grad_hess(c, theta, phi, float(lam))
                            eps = 1e-6
                            fd = np.zeros_like(theta)
                            for j in range(theta.size):
                                tp = theta.copy(); tp[j] += eps
                                tm = theta.copy(); tm[j] -= eps
                                fp = _nll_grad_hess(c, tp, phi, float(lam))[0]
                                fm = _nll_grad_hess(c, tm, phi, float(lam))[0]
                                fd[j] = (fp - fm) / (2.0 * eps)
                            max_fd_grad_err = float(np.max(np.abs(fd - grad_analytic)))
                            finite_diff_done = True

    # Positive/negative controls inside formal run.
    controls: dict[str, bool] = {}
    P_fitA = common.fit_population_additive(P, False)
    P_fitB = common.fit_population_additive(P, True)
    Q_fitA = common.fit_population_additive(Q, False)
    Q_fitB = common.fit_population_additive(Q, True)
    controls["population_P_A_equals_conditional_entropy"] = bool(abs(P_fitA["population_nll_nats"] - common.conditional_entropy_nats(P)) <= 1e-10)
    controls["population_P_B_no_better_than_A"] = bool(abs(P_fitB["population_nll_nats"] - P_fitA["population_nll_nats"]) <= 1e-10 and abs(P_fitB["theta_centered_zpm1"][3]) <= 1e-8)
    controls["population_Q_B_attains_conditional_entropy"] = bool(abs(Q_fitB["population_nll_nats"] - common.conditional_entropy_nats(Q)) <= 1e-10)
    controls["population_Q_A_has_positive_excess_risk_0p0863"] = bool(abs(Q_fitA["additive_excess_risk_nats"] - 0.08629230697490003) <= 1e-8)
    # Deterministic repeat fit control.
    c0 = count_store[("P", 32)][0].reshape(4, 2).astype(np.float64)
    rep1 = fit_draw(c0, PHI_A, 1.0)
    rep2 = fit_draw(c0, PHI_A, 1.0)
    controls["deterministic_repeat_fit_exact"] = bool(np.array_equal(rep1["theta"], rep2["theta"]) and rep1["objective"] == rep2["objective"])
    controls["oracle_risk_arithmetic_unit_control"] = bool(abs(_minimax_randomized_regret(0.1, -0.2)["deterministic_minimax_worst_case_regret"] - 0.1) <= 1e-15)
    # Malformed input negative controls.
    malformed_rejected = 0
    for fn in (
        lambda: common.joint_distribution(0.5, 0.6),
        lambda: common.joint_distribution(0.53, 0.76),
        lambda: pop_control_bad_shape(),
        lambda: fit_draw(np.zeros((4, 2)), PHI_A, 1.0),
    ):
        try:
            fn()
        except Exception:
            malformed_rejected += 1
    controls["malformed_inputs_rejected_all"] = bool(malformed_rejected == 4)
    controls["finite_difference_gradient_check"] = bool(finite_diff_done and max_fd_grad_err <= FD_GRAD_TOL)
    controls["scipy_parity_checks_all_pass"] = bool(max_obj_diff <= SCIPY_OBJ_TOL and max_param_diff <= SCIPY_PARAM_TOL and max_scipy_grad <= SCIPY_GRAD_TOL)
    checks = {
        "frozen_config_hash_verified": True,
        "all_condition_model_batches_converged": bool(all(np.max(fit_diagnostics[k][m]["grad_inf"][~fit_diagnostics[k][m]["fallback"]]) <= FIT_GRAD_TOL if np.any(~fit_diagnostics[k][m]["fallback"]) else True for k in fit_diagnostics for m in ("A", "B"))),
        "all_risks_finite": True,
        "fallback_counts_recorded": True,
        "primary_simultaneous_intervals_computed": True,
        "sensitivity_lambdas_computed": True,
        "controls_all_pass": bool(all(controls.values())),
        "scipy_parity_checks_all_pass": controls["scipy_parity_checks_all_pass"],
        "historical_gate_decisions_preserved": True,
    }
    if not all(checks.values()):
        raise RuntimeError(f"Part C checks failed: {[k for k, v in checks.items() if not v]}")

    # Progression summary.
    any_primary_met = any(v["primary_practical_progression_met_at_n"] for v in progression_criteria_by_n.values())
    any_reversal_mean_sign = any(v["opposite_signs"] for v in progression_criteria_by_n.values())
    if any_primary_met:
        progression = "ORDINARY_LOGISTIC_REVERSAL_ESTABLISHED"
    elif any_reversal_mean_sign:
        progression = "ORDINARY_LOGISTIC_REVERSAL_INCONCLUSIVE"
    else:
        progression = "ORDINARY_LOGISTIC_REVERSAL_REJECTED"

    status = "A2S1_PRACTICAL_LOGISTIC_SIMULATION_COMPLETED"
    cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
    wall = float(time.time() - t0)
    # Save private npz + json.
    priv_dir = stage / "practical_v1"
    if priv_dir.exists() and any(priv_dir.iterdir()):
        raise FileExistsError("Refusing to overwrite existing practical_v1 outputs")
    priv_dir.mkdir(parents=True, exist_ok=True)
    npz_path = priv_dir / "practical_risks_thetas_private_v1.npz"
    np.savez_compressed(npz_path, **risks_npz, **thetas_npz)
    private = {
        "schema_version": "paper_a_a2s1_practical_simulation_private_v1",
        "status": status,
        "date": "2026-12-20",
        "starting_head": common.EXPECTED_START_HEAD,
        "scope_preflight_sha256": common.EXPECTED_SCOPE_PREFLIGHT_SHA,
        "protocol_freeze_receipt_sha256": common.sha256_file(freeze_receipt_path),
        "frozen_config_sha256": cfg_sha,
        "frozen_config_canonical_sha256": freeze["config_canonical_sha256"],
        "math_verification_receipt_sha256": common.sha256_file(math_receipt),
        "primary_pair": {"t": common.PRIMARY_T, "u": common.PRIMARY_U, "s_root": s},
        "replicates": REPS,
        "seed_formula": "20261220 + 10000*dist_index + n; dist_index P=0, Q=1",
        "draw_hashes": draw_hashes,
        "condition_records": all_condition_records,
        "primary_summary_by_n": primary_summary_by_n,
        "progression_criteria_by_n": progression_criteria_by_n,
        "reversal_frequency_by_n": reversal_freq,
        "expected_selection_regret_by_n": expected_selection_regret,
        "parity_summary": {
            "n_representative_fits_checked": parity_checked,
            "max_obj_abs_diff": max_obj_diff,
            "max_param_abs_diff": max_param_diff,
            "max_scipy_polished_grad_inf": max_scipy_grad,
            "max_raw_lbfgsb_grad_inf": max_raw_lbfgsb_grad,
            "scipy_note": "L-BFGS-B followed by SciPy root polish of analytic gradient using Hessian Jacobian, because L-BFGS-B function-value line search plateaus at flat-objective machine precision above 1e-8 gradient on high-count draws; raw L-BFGS-B gradient recorded separately.",
            "finite_difference_max_abs_grad_error": max_fd_grad_err,
            "tolerances": {"objective": SCIPY_OBJ_TOL, "param": SCIPY_PARAM_TOL, "scipy_grad": SCIPY_GRAD_TOL, "fd_grad": FD_GRAD_TOL},
        },
        "controls": controls,
        "checks": checks,
        "all_checks_passed": True,
        "progression": progression,
        "historical_preserved_hashes": historical,
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
        "gpu_hours": 0.0,
    }
    priv_json = priv_dir / "practical_simulation_private_v1.json"
    if priv_json.exists():
        raise FileExistsError("Refusing to overwrite private practical JSON")
    common.write_json(priv_json, private)
    public = {
        "schema_version": "paper_a_a2s1_practical_simulation_receipt_v1",
        "status": status,
        "date": "2026-12-20",
        "starting_head": common.EXPECTED_START_HEAD,
        "scope_preflight_sha256": common.EXPECTED_SCOPE_PREFLIGHT_SHA,
        "protocol_freeze_receipt_sha256": common.sha256_file(freeze_receipt_path),
        "frozen_config_sha256": cfg_sha,
        "frozen_config_canonical_sha256": freeze["config_canonical_sha256"],
        "math_verification_receipt_sha256": common.sha256_file(math_receipt),
        "primary_pair": private["primary_pair"],
        "replicates": REPS,
        "seed_formula": private["seed_formula"],
        "draw_hashes": draw_hashes,
        "condition_records": all_condition_records,
        "primary_summary_by_n": primary_summary_by_n,
        "progression_criteria_by_n": progression_criteria_by_n,
        "reversal_frequency_by_n": reversal_freq,
        "expected_selection_regret_by_n": expected_selection_regret,
        "parity_summary": private["parity_summary"],
        "controls": controls,
        "checks": checks,
        "all_checks_passed": True,
        "progression": progression,
        "historical_preserved_hashes": historical,
        "synthetic_only": True,
        "no_real_data_checkpoints_gpu_or_historical_protocol_execution": True,
        "gpu_hours": 0.0,
        "private_results_sha256": common.sha256_file(priv_json),
        "private_artifact_namespace": "acmmm-data/paper_a-a2s1/practical_v1",
        "cpu_seconds_self": cpu_self,
        "cpu_seconds_children": cpu_child,
        "wall_seconds": wall,
    }
    if public_receipt.exists():
        raise FileExistsError("Refusing to overwrite practical public receipt")
    public_receipt.parent.mkdir(parents=True, exist_ok=True)
    public_receipt.write_text(json.dumps(common.json_safe(public), indent=2), encoding="utf-8")
    log = common.write_versioned_log(stage / "logs_v1", "a2s1_practical_simulation_formal_run", json.dumps({
        "status": status,
        "progression": progression,
        "primary_paired_difference_B_minus_A": {f"n{n}": {"P": progression_criteria_by_n[n]["paired_mean_difference_P_B_minus_A_nats"], "Q": progression_criteria_by_n[n]["paired_mean_difference_Q_B_minus_A_nats"]} for n in common.N_SIZES},
        "parity_summary": private["parity_summary"],
        "all_checks_passed": True,
        "public_receipt_sha256": common.sha256_file(public_receipt),
        "private_results_sha256": public["private_results_sha256"],
        "cpu_seconds_self": cpu_self,
        "wall_seconds": wall,
    }, indent=2))
    print(json.dumps({
        "status": status,
        "progression": progression,
        "primary_paired_difference_B_minus_A": {f"n{n}": {"P": progression_criteria_by_n[n]["paired_mean_difference_P_B_minus_A_nats"], "Q": progression_criteria_by_n[n]["paired_mean_difference_Q_B_minus_A_nats"]} for n in common.N_SIZES},
        "parity_summary": private["parity_summary"],
        "all_checks_passed": True,
        "public_receipt_sha256": common.sha256_file(public_receipt),
        "private_results_sha256": public["private_results_sha256"],
        "cpu_seconds_self": cpu_self,
        "wall_seconds": wall,
        "log": str(log),
    }, indent=2))
    return public


def pop_control_bad_shape() -> None:
    # Negative control helper: wrong shape must be rejected by population risk or joint validation.
    X = np.zeros((2, 2, 3), dtype=np.float64)
    common.analytic_broja_components(X)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=common.STAGE_ROOT_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=common.PUBLIC_RECEIPT_DIR / "A2S1_PRACTICAL_SIMULATION_RECEIPT.json")
    args = parser.parse_args()
    stage = Path(args.stage_root)
    try:
        run(stage, args.public_receipt)
    except Exception:
        p = common.write_versioned_log(stage / "logs_v1", "a2s1_practical_simulation_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()
