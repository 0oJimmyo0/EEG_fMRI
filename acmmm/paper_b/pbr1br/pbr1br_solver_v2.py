#!/usr/bin/env python3
"""PB-R1B-R numerically converged solver v2 (gauge-fixed, block-preconditioned).

Solves exactly the unchanged PB-R1A soft-distillation objective
    0.5*||W||_F^2 + C * sum_rows CE(P_row, softmax(XW+b)), C=1.0
in an orthogonal feature eigenbasis (regularization invariant) and with the
softmax-invariant bias gauge b[last class] = 0. The objective, regularization,
predictions and W optimum are unchanged; the gauge only removes the exact
constant shift degeneracy of unregularized class biases. Final acceptance is
strict full-gradient infinity norm <= 1e-8 (including the reconstructed last
bias gradient); iteration-limit failures are never silently accepted.
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy.optimize import minimize

import pbr1br_common_v2 as B

NUM_CLASSES = 19


def softmax_np(z):
    z = np.asarray(z, dtype=np.float64)
    m = np.max(z, axis=1, keepdims=True)
    e = np.exp(z - m)
    return e / np.sum(e, axis=1, keepdims=True)


def _unpack_gauge(theta, d):
    k = NUM_CLASSES
    W = theta[: d * k].reshape((d, k), order="F")
    bfree = theta[d * k:]
    b = np.concatenate([bfree, np.zeros(1, dtype=np.float64)])
    return W, b


def _pack_gauge(W, b):
    k = NUM_CLASSES
    return np.concatenate([W.reshape(-1, order="F"), b[: k - 1]])


def _objgrad_gauge(theta, Z, P, C=1.0):
    n, d = Z.shape
    k = NUM_CLASSES
    kk = k - 1
    W, b = _unpack_gauge(theta, d)
    logits = Z @ W + b[None, :]
    m = np.max(logits, axis=1, keepdims=True)
    shifted = logits - m
    lse = m[:, 0] + np.log(np.sum(np.exp(shifted), axis=1))
    ce = lse - np.sum(P * logits, axis=1)
    loss = 0.5 * float(np.sum(W * W)) + float(C) * float(np.sum(ce))
    Q = softmax_np(logits)
    diff = Q - P
    gW = W + float(C) * (Z.T @ diff)
    gb_full = float(C) * np.sum(diff, axis=0)
    gradfree = np.concatenate([gW.reshape(-1, order="F"), gb_full[:kk]])
    full_grad = np.concatenate([gW.reshape(-1, order="F"), gb_full])
    return float(loss), gradfree, full_grad


def _full_gradient_original(theta_gauge, X, P, Q_eig, C=1.0):
    d = X.shape[1]
    k = NUM_CLASSES
    V, b = _unpack_gauge(theta_gauge, d)
    W = Q_eig @ V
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
    full = np.concatenate([gW.reshape(-1, order="F"), gb])
    return float(loss), full, W, b


def _hessp_gauge(theta, Z, P, C, v, Qsoft):
    n, d = Z.shape
    k = NUM_CLASSES
    kk = k - 1
    dW = v[: d * k].reshape((d, k), order="F")
    dbfree = v[d * k:]
    dbfull = np.concatenate([dbfree, np.zeros(1)])
    U = Z @ dW + dbfull[None, :]
    SU = np.sum(Qsoft * U, axis=1, keepdims=True)
    V = Qsoft * (U - SU)
    hW = dW + float(C) * (Z.T @ V)
    hb = float(C) * np.sum(V, axis=0)
    return np.concatenate([hW.reshape(-1, order="F"), hb[:kk]])


def _block_preconditioner(Z, Qsoft, C):
    n, d = Z.shape
    k = NUM_CLASSES
    kk = k - 1
    Z2 = Z * Z
    diagpart = Z2.T @ Qsoft  # d x k
    offs = np.empty((d, k, k), dtype=np.float64)
    for j in range(d):
        Qw = Qsoft * Z2[:, j][:, None]
        offs[j] = Qw.T @ Qsoft
    blocks = -float(C) * offs
    idx = np.arange(k)
    blocks[:, idx, idx] += 1.0 + float(C) * diagpart
    invblocks = np.linalg.inv(blocks)
    Bfull = float(C) * (np.diag(np.sum(Qsoft, axis=0)) - (Qsoft.T @ Qsoft))
    Bsub = Bfull[:kk, :kk] + 1e-12 * np.eye(kk)
    invb = np.linalg.inv(Bsub)

    def apply(v):
        dW = v[: d * k].reshape((d, k), order="F")
        dbf = v[d * k:]
        outW = np.einsum("dij,dj->di", invblocks, dW)
        return np.concatenate([outW.reshape(-1, order="F"), invb @ dbf])

    return apply


def _newton_polish_gauge(theta, Z, P, Qeig, C, gtol, maxiter, cg_maxiter, cg_rtol,
                         X_orig):
    n, d = Z.shape
    k = NUM_CLASSES
    theta = theta.copy()
    f, g, fg_full = _objgrad_gauge(theta, Z, P, C)
    hist_obj = [float(f)]
    hist_grad = [float(np.max(np.abs(fg_full)))]
    cg_total = 0
    line_total = 0
    nfev = 0
    newton_iters = 0
    for it in range(int(maxiter) + 1):
        full_gmax = float(np.max(np.abs(fg_full)))
        if full_gmax <= float(gtol):
            break
        if it >= int(maxiter):
            raise RuntimeError(f"Newton v2 failed to reach full gtol={gtol}: grad_inf={full_gmax:.3e}")
        newton_iters += 1
        W, b = _unpack_gauge(theta, d)
        Qs = softmax_np(Z @ W + b[None, :])
        pre = _block_preconditioner(Z, Qs, C)
        x = np.zeros_like(g)
        r = -g.copy()
        z = pre(r)
        p = z.copy()
        rz = float(r @ z)
        r0norm = float(np.linalg.norm(r))
        if r0norm == 0.0:
            break
        cg_used = 0
        for cg in range(1, int(cg_maxiter) + 1):
            Ap = _hessp_gauge(theta, Z, P, C, p, Qs)
            denom = float(p @ Ap)
            if denom <= 0.0 or not math.isfinite(denom):
                if cg == 1:
                    x = -pre(g)
                break
            alpha = rz / denom
            x = x + alpha * p
            r = r - alpha * Ap
            cg_used = cg
            if float(np.linalg.norm(r)) <= max(float(cg_rtol) * r0norm, 1e-12):
                break
            z = pre(r)
            rz_new = float(r @ z)
            if rz == 0.0 or not math.isfinite(rz_new):
                break
            p = z + (rz_new / rz) * p
            rz = rz_new
        cg_total += cg_used
        gd = float(g @ x)
        if (not math.isfinite(gd)) or gd >= 0.0:
            x = -pre(g)
            gd = float(g @ x)
        step = 1.0
        accepted = False
        theta_new = f_new = g_new = fg_new = None
        for ls in range(50):
            theta_try = theta + step * x
            f_try, g_try, fg_try = _objgrad_gauge(theta_try, Z, P, C)
            nfev += 1
            line_total += 1
            # standard Armijo; tiny machine-scale allowance only for objective rounding
            if math.isfinite(f_try) and f_try <= f + 1e-4 * step * gd + 1e-13 * max(1.0, abs(f)):
                theta_new, f_new, g_new, fg_new = theta_try, f_try, g_try, fg_try
                accepted = True
                break
            step *= 0.5
        if not accepted:
            raise RuntimeError(f"Newton v2 line search failed at iter {it}: f={f:.12e} grad={full_gmax:.3e}")
        theta, f, g, fg_full = theta_new, f_new, g_new, fg_new
        hist_obj.append(float(f))
        hist_grad.append(float(np.max(np.abs(fg_full))))
    # final check in original coordinates
    f_orig, full_orig, W_final, b_final = _full_gradient_original(theta, X_orig, P, Qeig, C)
    gmax_orig = float(np.max(np.abs(full_orig)))
    if not (math.isfinite(f_orig) and math.isfinite(gmax_orig) and gmax_orig <= float(gtol)):
        raise RuntimeError(f"Newton v2 final original-gradient failure grad_inf={gmax_orig:.3e}")
    return theta, {
        "iterations": int(newton_iters), "cg_iterations_total": int(cg_total),
        "cg_maxiter": int(cg_maxiter), "cg_rtol": float(cg_rtol),
        "line_search_steps_total": int(line_total), "nfev": int(nfev),
        "objective_history": hist_obj, "grad_inf_norm_history": hist_grad,
        "converged": True,
        "preconditioner": "exact feature-block diagonal in orthogonal feature eigenbasis + gauge-fixed bias block",
    }


def self_check_objective_gradient(seed=20261228):
    rng = np.random.default_rng(int(seed))
    X = rng.standard_normal((23, 7))
    P = softmax_np(rng.standard_normal((23, NUM_CLASSES)))
    P = P / np.sum(P, axis=1, keepdims=True)
    C = 1.0
    _, Qeig = np.linalg.eigh(X.T @ X)
    Z = X @ Qeig
    d = X.shape[1]
    k = NUM_CLASSES
    kk = k - 1
    W0 = rng.standard_normal((d, k)) * 0.1
    b0 = np.concatenate([rng.standard_normal(kk) * 0.1, np.zeros(1)])
    theta = _pack_gauge(W0, b0)
    f0, gradfree, fullgrad = _objgrad_gauge(theta, Z, P, C)
    # independent objective formula in eigenbasis coordinates (same orthogonal objective)
    logits = Z @ W0 + b0[None, :]
    Q = softmax_np(logits)
    ce = -np.sum(P * np.log(np.maximum(Q, 1e-300)))
    f_formula = 0.5 * float(np.sum(W0 * W0)) + float(C) * float(ce)
    # central finite difference over gauge-free parameters
    eps = 1e-6
    fd = np.zeros_like(gradfree)
    for idx in range(theta.size):
        tp = theta.copy(); tp[idx] += eps
        tm = theta.copy(); tm[idx] -= eps
        fp, _, _ = _objgrad_gauge(tp, Z, P, C)
        fm, _, _ = _objgrad_gauge(tm, Z, P, C)
        fd[idx] = (fp - fm) / (2.0 * eps)
    max_abs = float(np.max(np.abs(fd - gradfree)))
    scale = max(1.0, float(np.max(np.abs(gradfree))))
    rel = max_abs / scale
    v = rng.standard_normal(theta.size)
    v = v / np.linalg.norm(v)
    fp, _, _ = _objgrad_gauge(theta + eps * v, Z, P, C)
    fm, _, _ = _objgrad_gauge(theta - eps * v, Z, P, C)
    dir_fd = (fp - fm) / (2 * eps)
    dir_an = float(gradfree @ v)
    return {
        "seed": int(seed),
        "objective_max_abs_diff_formula": float(abs(f0 - f_formula)),
        "gradient_max_abs_diff_central_fd": max_abs,
        "gradient_rel_diff_central_fd": rel,
        "directional_fd": float(dir_fd),
        "directional_analytic": float(dir_an),
        "directional_abs_diff": abs(float(dir_fd - dir_an)),
        "passed": bool(abs(f0 - f_formula) <= 1e-10 and max_abs <= 1e-6 and
                       abs(float(dir_fd - dir_an)) <= 1e-6),
        "eps": eps,
        "bias_gauge": "last class bias fixed to 0; softmax-invariant feasible gauge",
        "full_gradient_includes_reconstructed_last_bias": True,
        "full_gradient_inf_norm_test_point": float(np.max(np.abs(fullgrad))),
    }


def fit_soft_distillation_converged(X, P, C=1.0, gtol=None, lbfgs_maxiter=None,
                                    lbfgs_maxfun=None, newton_maxiter=None,
                                    cg_maxiter=None, cg_rtol=None):
    X = np.asarray(X, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] != NUM_CLASSES or P.shape[0] != X.shape[0]:
        raise ValueError("soft target shape mismatch")
    if not (np.all(np.isfinite(X)) and np.all(np.isfinite(P))):
        raise ValueError("non-finite solver input")
    P = P / np.sum(P, axis=1, keepdims=True)
    n, d = X.shape
    k = NUM_CLASSES
    kk = k - 1
    gtol = float(B.SOLVER_GTOL if gtol is None else gtol)
    lbfgs_maxiter = int(B.LBFGS_MAXITER if lbfgs_maxiter is None else lbfgs_maxiter)
    lbfgs_maxfun = int(B.LBFGS_MAXFUN if lbfgs_maxfun is None else lbfgs_maxfun)
    newton_maxiter = int(B.NEWTON_MAXITER if newton_maxiter is None else newton_maxiter)
    cg_maxiter = int(B.CG_MAXITER if cg_maxiter is None else cg_maxiter)
    cg_rtol = float(B.CG_RTOL if cg_rtol is None else cg_rtol)
    t0 = time.perf_counter(); t_cpu0 = time.process_time()
    # Orthogonal feature eigenbasis; regularization ||W|| invariant (W = Q V).
    G = X.T @ X
    _, Qeig = np.linalg.eigh(0.5 * (G + G.T))
    Z = X @ Qeig
    prior = np.maximum(np.mean(P, axis=0), 1e-12)
    theta0 = np.concatenate([np.zeros(d * k), np.log(prior[:kk])])
    f_calls = {"n": 0}

    def fg(theta):
        f_calls["n"] += 1
        f, g, _ = _objgrad_gauge(theta, Z, P, C)
        return f, g

    res = minimize(fg, theta0, method="L-BFGS-B", jac=True,
                   options={"maxiter": lbfgs_maxiter, "maxfun": lbfgs_maxfun,
                            "ftol": 0.0, "gtol": 1e-10, "maxls": 50, "maxcor": 30})
    theta_l = np.asarray(res.x, dtype=np.float64)
    f_l, g_l, full_l = _objgrad_gauge(theta_l, Z, P, C)
    grad_inf_l = float(np.max(np.abs(full_l)))
    lbfgs_meta = {
        "status": int(res.status), "success_flag": bool(res.success),
        "message": str(res.message), "nit": int(res.nit), "nfev": int(res.nfev),
        "objective": float(f_l), "grad_inf_norm": float(grad_inf_l),
        "objective_fun": float(res.fun),
    }
    if grad_inf_l <= gtol:
        theta_final = theta_l
        newton_meta = {
            "iterations": 0, "cg_iterations_total": 0, "cg_maxiter": cg_maxiter,
            "cg_rtol": cg_rtol, "line_search_steps_total": 0, "nfev": 0,
            "objective_history": [float(f_l)], "grad_inf_norm_history": [float(grad_inf_l)],
            "converged": True, "skipped_because_lbfgs_met_gtol": True,
            "preconditioner": "unused",
        }
    else:
        theta_final, newton_meta = _newton_polish_gauge(
            theta_l, Z, P, Qeig, C, gtol, newton_maxiter, cg_maxiter, cg_rtol, X
        )
        newton_meta["skipped_because_lbfgs_met_gtol"] = False
    # Final full objective/gradient in original coordinates (includes reconstructed last bias).
    f_final, full_grad, W_final, b_final = _full_gradient_original(theta_final, X, P, Qeig, C)
    grad_inf = float(np.max(np.abs(full_grad)))
    grad_l2 = float(np.linalg.norm(full_grad))
    if not (math.isfinite(f_final) and math.isfinite(grad_inf) and grad_inf <= gtol):
        raise RuntimeError(f"converged solver v2 failed final gradient check: grad_inf={grad_inf:.3e}")
    return {
        "W": W_final, "b": b_final, "C": float(C),
        "converged": True, "objective": float(f_final),
        "grad_inf_norm": float(grad_inf), "grad_l2_norm": float(grad_l2),
        "gtol": float(gtol), "solver": B.SOLVER_METHOD,
        "objective_def": "0.5*||W||_F^2 + C*sum_rows_cross_entropy(P,softmax(XW+b))",
        "regularization_C": float(C),
        "init": "W=0; b_free=log(mean target prior clipped 1e-12)[0:k-1]; b_last=0 gauge",
        "bias_gauge": "last class bias fixed to 0 via exact softmax shift invariance; W/objective/predictions unchanged",
        "orthogonal_feature_basis": True,
        "lbfgs": lbfgs_meta,
        "newton": newton_meta,
        "function_calls_objective": int(f_calls["n"]),
        "wall_s": float(time.perf_counter() - t0), "cpu_s": float(time.process_time() - t_cpu0),
        "n_rows": int(n), "n_features": int(d),
        "silent_iteration_limit_acceptance": False,
    }


if __name__ == "__main__":
    import json
    print(json.dumps(self_check_objective_gradient(), indent=2))
