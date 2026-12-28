#!/usr/bin/env python3
"""Numerically converged solver for the unchanged PB-R1A soft-distillation objective.

Objective (identical to PB-R1A/pbr1a_core.fit_soft_distillation):
    L(W,b) = 0.5 * ||W||_F^2 + C * sum_rows CE(P_row, softmax(XW+b))
with C = 1.0, P normalized teacher soft targets, deterministic initialization
W=0 and b=log(mean target prior clipped at 1e-12).

No objective or regularization term is changed. The solver runs a L-BFGS-B
stage (maxiter 800, ftol=0, gtol=1e-10) and only accepts a final point after
an explicit gradient infinity-norm check <= 1e-8. If the L-BFGS-B stage has
not met the check, a preconditioned Newton-CG polish on the same objective is
applied. Iteration-limit/line-search failures are never silently accepted; a
non-converged final point raises RuntimeError.
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy.optimize import minimize

import pbr1br_common as B

NUM_CLASSES = 19


def softmax_np(z):
    z = np.asarray(z, dtype=np.float64)
    m = np.max(z, axis=1, keepdims=True)
    e = np.exp(z - m)
    return e / np.sum(e, axis=1, keepdims=True)


def objective_gradient(theta, X, P, C=1.0):
    X = np.asarray(X, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    n, d = X.shape
    k = NUM_CLASSES
    if P.shape != (n, k) or theta.shape != (d * k + k,):
        raise ValueError("objective_gradient shape mismatch")
    W = theta[: d * k].reshape((d, k), order="F")
    b = theta[d * k:]
    logits = X @ W + b[None, :]
    m = np.max(logits, axis=1, keepdims=True)
    shifted = logits - m
    lse = m[:, 0] + np.log(np.sum(np.exp(shifted), axis=1))
    ce = lse - np.sum(P * logits, axis=1)
    loss = 0.5 * float(np.sum(W * W)) + float(C) * float(np.sum(ce))
    Q = softmax_np(logits)
    diff = Q - P
    gW = W + float(C) * (X.T @ diff)
    gb = float(C) * np.sum(diff, axis=0)
    grad = np.concatenate([gW.reshape(-1, order="F"), gb])
    return loss, grad


def _unpack(theta, d):
    k = NUM_CLASSES
    return theta[: d * k].reshape((d, k), order="F"), theta[d * k:]


def _init_theta(P, d):
    prior = np.maximum(np.mean(P, axis=0), 1e-12)
    init_W = np.zeros((d, NUM_CLASSES), dtype=np.float64)
    init_b = np.log(prior)
    return np.concatenate([init_W.reshape(-1, order="F"), init_b])


def _hessp_at(theta, X, P, C, v, Q=None):
    n, d = X.shape
    k = NUM_CLASSES
    if Q is None:
        W, b = _unpack(theta, d)
        logits = X @ W + b[None, :]
        Q = softmax_np(logits)
    dW = v[: d * k].reshape((d, k), order="F")
    db = v[d * k:]
    U = X @ dW + db[None, :]
    SU = np.sum(Q * U, axis=1, keepdims=True)
    V = Q * (U - SU)
    hW = dW + float(C) * (X.T @ V)
    hb = float(C) * np.sum(V, axis=0)
    return np.concatenate([hW.reshape(-1, order="F"), hb])


def _newton_polish(theta, X, P, C, gtol, maxiter, cg_maxiter, cg_rtol):
    n, d = X.shape
    k = NUM_CLASSES
    theta = theta.copy()
    f, g = objective_gradient(theta, X, P, C)
    history_obj = [float(f)]
    history_grad = [float(np.max(np.abs(g)))]
    cg_total = 0
    line_steps_total = 0
    newton_iters = 0
    nfev = 0
    for it in range(int(maxiter) + 1):
        gmax = float(np.max(np.abs(g)))
        if gmax <= float(gtol):
            break
        if it >= int(maxiter):
            raise RuntimeError(f"Newton polish failed to reach gtol={gtol}: grad_inf={gmax:.3e}")
        newton_iters += 1
        W, b = _unpack(theta, d)
        logits = X @ W + b[None, :]
        Q = softmax_np(logits)
        qvar = Q * (1.0 - Q)
        colnorm2 = np.sum(X * X, axis=0)
        diag_w = 1.0 + float(C) * np.outer(colnorm2, np.mean(qvar, axis=0))
        diag_b = float(C) * np.sum(qvar, axis=0)
        diag = np.concatenate([diag_w.reshape(-1, order="F"), diag_b])
        diag = np.maximum(diag, 1e-15)
        # Preconditioned conjugate gradient solve of H p = -g.
        x = np.zeros_like(g)
        r = -g.copy()
        z = r / diag
        p = z.copy()
        rz = float(r @ z)
        r0norm = float(np.linalg.norm(r))
        if r0norm == 0.0:
            break
        neg_g = g.copy()
        cg_used = 0
        for cg in range(1, int(cg_maxiter) + 1):
            Ap = _hessp_at(theta, X, P, C, p, Q=Q)
            denom = float(p @ Ap)
            if denom <= 0.0 or not math.isfinite(denom):
                if cg == 1:
                    x = -g / diag
                break
            alpha = rz / denom
            x = x + alpha * p
            r = r - alpha * Ap
            cg_used = cg
            if float(np.linalg.norm(r)) <= max(float(cg_rtol) * r0norm, 1e-12):
                break
            z = r / diag
            rz_new = float(r @ z)
            if rz == 0.0 or not math.isfinite(rz_new):
                break
            p = z + (rz_new / rz) * p
            rz = rz_new
        cg_total += cg_used
        gd = float(g @ x)
        if (not math.isfinite(gd)) or gd >= 0.0:
            x = -g / diag
            gd = float(g @ x)
        step = 1.0
        accepted = False
        theta_new = None
        f_new = None
        g_new = None
        for ls in range(50):
            theta_try = theta + step * x
            f_try, g_try = objective_gradient(theta_try, X, P, C)
            nfev += 1
            line_steps_total += 1
            if math.isfinite(f_try) and f_try <= f + 1e-4 * step * gd:
                theta_new = theta_try
                f_new = f_try
                g_new = g_try
                accepted = True
                break
            step *= 0.5
        if not accepted:
            raise RuntimeError(
                f"Newton line search failed at iter {it}: f={f:.12e} grad_inf={gmax:.3e}"
            )
        theta = theta_new
        f = f_new
        g = g_new
        history_obj.append(float(f))
        history_grad.append(float(np.max(np.abs(g))))
    f_final, g_final = objective_gradient(theta, X, P, C)
    grad_inf = float(np.max(np.abs(g_final)))
    if not (math.isfinite(f_final) and math.isfinite(grad_inf) and grad_inf <= float(gtol)):
        raise RuntimeError(f"Newton polish final convergence failure grad_inf={grad_inf:.3e}")
    return theta, {
        "iterations": int(newton_iters),
        "cg_iterations_total": int(cg_total),
        "cg_maxiter": int(cg_maxiter),
        "cg_rtol": float(cg_rtol),
        "line_search_steps_total": int(line_steps_total),
        "nfev": int(nfev),
        "objective_history": history_obj,
        "grad_inf_norm_history": history_grad,
        "converged": True,
    }


def self_check_objective_gradient(seed=20261228):
    """Independent finite-difference objective/gradient consistency checks."""
    rng = np.random.default_rng(int(seed))
    X = rng.standard_normal((23, 7))
    P = softmax_np(rng.standard_normal((23, NUM_CLASSES)))
    P = P / np.sum(P, axis=1, keepdims=True)
    C = 1.0
    theta = rng.standard_normal(7 * NUM_CLASSES + NUM_CLASSES) * 0.1
    f0, g0 = objective_gradient(theta, X, P, C)
    # objective formula independent recomputation
    W, b = _unpack(theta, 7)
    lg = X @ W + b[None, :]
    m = np.max(lg, axis=1, keepdims=True)
    e = np.exp(lg - m)
    Q = e / np.sum(e, axis=1, keepdims=True)
    ce = -np.sum(P * np.log(np.maximum(Q, 1e-300)))
    f_formula = 0.5 * float(np.sum(W * W)) + float(C) * float(ce)
    # central finite differences on all parameters
    eps = 1e-6
    fd = np.zeros_like(g0)
    for idx in range(theta.size):
        tp = theta.copy(); tp[idx] += eps
        tm = theta.copy(); tm[idx] -= eps
        fp, _ = objective_gradient(tp, X, P, C)
        fm, _ = objective_gradient(tm, X, P, C)
        fd[idx] = (fp - fm) / (2.0 * eps)
    max_abs = float(np.max(np.abs(fd - g0)))
    scale = max(1.0, float(np.max(np.abs(g0))))
    rel = max_abs / scale
    # directional derivative check
    d = rng.standard_normal(theta.size)
    d = d / np.linalg.norm(d)
    fp, _ = objective_gradient(theta + eps * d, X, P, C)
    fm, _ = objective_gradient(theta - eps * d, X, P, C)
    dir_fd = (fp - fm) / (2.0 * eps)
    dir_an = float(g0 @ d)
    return {
        "seed": int(seed),
        "objective_max_abs_diff_formula": abs(f0 - f_formula),
        "gradient_max_abs_diff_central_fd": max_abs,
        "gradient_rel_diff_central_fd": rel,
        "directional_fd": float(dir_fd),
        "directional_analytic": float(dir_an),
        "directional_abs_diff": abs(float(dir_fd - dir_an)),
        "passed": bool(abs(f0 - f_formula) <= 1e-10 and max_abs <= 1e-6 and
                       abs(float(dir_fd - dir_an)) <= 1e-6),
        "eps": eps,
    }


def fit_soft_distillation_converged(X, P, C=1.0, gtol=None, lbfgs_maxiter=None,
                                    lbfgs_maxfun=None, newton_maxiter=None,
                                    cg_maxiter=None, cg_rtol=None):
    """Solve the unchanged PB-R1A soft-distillation objective to gradient tolerance."""
    X = np.asarray(X, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] != NUM_CLASSES or P.shape[0] != X.shape[0]:
        raise ValueError("soft target shape mismatch")
    if not (np.all(np.isfinite(X)) and np.all(np.isfinite(P))):
        raise ValueError("non-finite solver input")
    P = P / np.sum(P, axis=1, keepdims=True)
    n, d = X.shape
    gtol = float(B.SOLVER_GTOL if gtol is None else gtol)
    lbfgs_maxiter = int(B.LBFGS_MAXITER if lbfgs_maxiter is None else lbfgs_maxiter)
    lbfgs_maxfun = int(B.LBFGS_MAXFUN if lbfgs_maxfun is None else lbfgs_maxfun)
    newton_maxiter = int(B.NEWTON_MAXITER if newton_maxiter is None else newton_maxiter)
    cg_maxiter = int(B.CG_MAXITER if cg_maxiter is None else cg_maxiter)
    cg_rtol = float(B.CG_RTOL if cg_rtol is None else cg_rtol)
    t0 = time.perf_counter()
    t_cpu0 = time.process_time()
    x0 = _init_theta(P, d)
    f_calls = {"n": 0}

    def fg(theta):
        f_calls["n"] += 1
        return objective_gradient(theta, X, P, C)

    res = minimize(
        fg, x0, method="L-BFGS-B", jac=True,
        options={"maxiter": lbfgs_maxiter, "maxfun": lbfgs_maxfun,
                 "ftol": 0.0, "gtol": 1e-10, "maxls": 50, "maxcor": 30},
    )
    theta_l = np.asarray(res.x, dtype=np.float64)
    f_l, g_l = objective_gradient(theta_l, X, P, C)
    grad_inf_l = float(np.max(np.abs(g_l)))
    lbfgs_meta = {
        "status": int(res.status),
        "success_flag": bool(res.success),
        "message": str(res.message),
        "nit": int(res.nit),
        "nfev": int(res.nfev),
        "objective": float(f_l),
        "grad_inf_norm": float(grad_inf_l),
        "objective_fun": float(res.fun),
    }
    if grad_inf_l <= gtol:
        theta_final = theta_l
        newton_meta = {
            "iterations": 0, "cg_iterations_total": 0, "cg_maxiter": cg_maxiter,
            "cg_rtol": cg_rtol, "line_search_steps_total": 0, "nfev": 0,
            "objective_history": [float(f_l)], "grad_inf_norm_history": [float(grad_inf_l)],
            "converged": True, "skipped_because_lbfgs_met_gtol": True,
        }
    else:
        theta_final, newton_meta = _newton_polish(
            theta_l, X, P, C, gtol, newton_maxiter, cg_maxiter, cg_rtol
        )
        newton_meta["skipped_because_lbfgs_met_gtol"] = False
    # Final independent recomputation on returned point.
    f_final, g_final = objective_gradient(theta_final, X, P, C)
    grad_inf = float(np.max(np.abs(g_final)))
    grad_l2 = float(np.linalg.norm(g_final))
    if not (math.isfinite(f_final) and math.isfinite(grad_inf) and grad_inf <= gtol):
        raise RuntimeError(
            f"converged solver failed final gradient check: grad_inf={grad_inf:.3e} gtol={gtol}"
        )
    W, b = _unpack(theta_final, d)
    return {
        "W": W, "b": b, "C": float(C),
        "converged": True, "objective": float(f_final),
        "grad_inf_norm": float(grad_inf), "grad_l2_norm": float(grad_l2),
        "gtol": float(gtol),
        "solver": B.SOLVER_METHOD,
        "objective_def": "0.5*||W||_F^2 + C*sum_rows_cross_entropy(P,softmax(XW+b))",
        "regularization_C": float(C),
        "init": "W=0; b=log(mean target prior clipped 1e-12)",
        "lbfgs": lbfgs_meta,
        "newton": newton_meta,
        "function_calls_objective": int(f_calls["n"]),
        "wall_s": float(time.perf_counter() - t0),
        "cpu_s": float(time.process_time() - t_cpu0),
        "n_rows": int(n),
        "n_features": int(d),
        "silent_iteration_limit_acceptance": False,
    }


if __name__ == "__main__":
    import json
    print(json.dumps(self_check_objective_gradient(), indent=2))
