"""A2-S5 Task 3 real-data experiment execution (frozen full design)."""

from __future__ import annotations

import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import collections
import hashlib
import json
import math
import multiprocessing as mp
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit, softmax, logsumexp
from scipy.stats import t as tdist

from acmmm.paper_a import a2s4_models as m
from acmmm.paper_a import a2s5_common as c
from acmmm.paper_a import a2s5_data as data_mod

# Global worker caches populated by parent before fork.
_DATA_CACHE: dict[str, dict[str, Any]] = {}
_SPLITS: dict[str, Any] = {}
_CONFIG: dict[str, Any] = {}


def _nll_obs(eta: np.ndarray, y: np.ndarray, K: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.int64); eta = np.asarray(eta, dtype=np.float64)
    if K == 2:
        return np.logaddexp(0.0, eta) - y.astype(np.float64) * eta
    from scipy.special import logsumexp
    return logsumexp(eta, axis=1) - eta[np.arange(y.size), y]


def _scaled_binary_objective_fit(X: np.ndarray, y: np.ndarray, pen: np.ndarray, *,
                                 stats: dict[str, Any], fallback_records: list[dict[str, Any]],
                                 context: dict[str, Any], solver_name: str) -> dict[str, Any]:
    """Deterministic numerical fallback on the identical summed-NLL + quadratic objective.

    Used only if an existing verified sklearn/scipy/Newton solver raises a
    convergence/gradient error. Features are column-rescaled for conditioning;
    the original penalty is mapped exactly; no objective term or hyperparameter
    changes.
    """
    from scipy.optimize import minimize
    X = np.asarray(X, dtype=np.float64); y = np.asarray(y, dtype=np.float64); pen = np.asarray(pen, dtype=np.float64)
    mu = X.mean(axis=0); sd = X.std(axis=0, ddof=0); sd_safe = np.where(sd < 1e-12, 1.0, sd)
    Z = (X - mu) / sd_safe
    pen_z = pen * (sd_safe ** 2)  # w = w_z / sd => pen * (w_z/sd)^2 = (pen/sd^2) w_z^2; boundary scaling equivalent
    # Correct mapping: objective 0.5*sum pen*(w_z/sd)^2 -> pen_z = pen/(sd^2); use explicit division for clarity.
    pen_z = pen / (sd_safe ** 2)
    def fun(theta):
        b = float(theta[0]); wz = theta[1:]
        eta = b + Z @ wz
        nll = float(np.sum(np.logaddexp(0.0, eta) - y * eta))
        obj = nll + 0.5 * float(np.sum(pen_z * wz * wz))
        r = expit(eta) - y
        gb = float(np.sum(r)); gwz = Z.T @ r + pen_z * wz
        return obj, np.concatenate([[gb], gwz])
    best = None
    x0 = np.zeros(Z.shape[1] + 1)
    for restart in range(3):
        res = minimize(fun, x0, jac=True, method="L-BFGS-B",
                       options={"maxiter": 10000, "maxls": 100, "ftol": 0.0, "gtol": 1e-12})
        g_inf = float(np.max(np.abs(res.jac)))
        best = res
        if g_inf <= 1e-7:
            break
        x0 = res.x
    theta = np.asarray(best.x, dtype=np.float64)
    bz = float(theta[0]); wz = theta[1:]
    b = bz - float(np.dot(mu / sd_safe, wz))
    w = wz / sd_safe
    eta = b + X @ w
    obj = float(np.sum(np.logaddexp(0.0, eta) - y * eta) + 0.5 * np.sum(pen * w * w))
    r = expit(eta) - y
    grad = np.concatenate([[float(np.sum(r))], X.T @ r + pen * w])
    grad_inf = float(np.max(np.abs(grad)))
    if not (np.isfinite(obj) and np.all(np.isfinite(w)) and math.isfinite(b) and np.isfinite(grad_inf)) or grad_inf > 1e-4:
        raise RuntimeError(f"Robust scaled binary fallback failed grad_inf={grad_inf} obj={obj}")
    if stats is not None:
        m._update_stats(stats, n_iter=int(getattr(best, "nit", 0)), grad_inf=grad_inf,
                        fallback=False, solver_fallback=True)
    if fallback_records is not None:
        fallback_records.append({"type": "solver_fallback_a2s5_scaled_lbfgs_binary",
                                 "context": context or {}, "final_grad_inf": grad_inf,
                                 "final_objective": obj, "lbfgs_nit": int(getattr(best, "nit", 0))})
    return {"intercept": float(b), "coef": np.asarray(w, dtype=np.float64), "objective": obj,
            "grad_inf": grad_inf, "n_iter": int(getattr(best, "nit", 0)),
            "solver_used": solver_name, "fallback_single_class": False, "warm_start_used": False}


def _scaled_multiclass_objective_fit(X: np.ndarray, y: np.ndarray, pen: np.ndarray, K: int, *,
                                     stats: dict[str, Any], fallback_records: list[dict[str, Any]],
                                     context: dict[str, Any], solver_name: str) -> dict[str, Any]:
    from scipy.optimize import minimize
    X = np.asarray(X, dtype=np.float64); y = np.asarray(y, dtype=np.int64); pen = np.asarray(pen, dtype=np.float64)
    n, p = X.shape
    mu = X.mean(axis=0); sd = X.std(axis=0, ddof=0); sd_safe = np.where(sd < 1e-12, 1.0, sd)
    Z = (X - mu) / sd_safe
    pen_z = pen / (sd_safe ** 2)
    def fun(theta):
        W = theta[:p * K].reshape(p, K, order="C")
        b = np.concatenate([[0.0], theta[p * K:]])
        eta = Z @ W + b[None, :]
        lse = np.logaddexp.reduce(eta, axis=1) if False else logsumexp(eta, axis=1)
        nll = float(np.sum(lse - eta[np.arange(n), y]))
        obj = nll + 0.5 * float(np.sum(pen_z[:, None] * W * W))
        P = np.exp(eta - lse[:, None]); R = P.copy(); R[np.arange(n), y] -= 1.0
        gW = Z.T @ R + pen_z[:, None] * W
        gb = np.sum(R, axis=0)[1:]
        return obj, np.concatenate([gW.ravel(order="C"), gb])
    best = None
    x0 = np.zeros(p * K + K - 1)
    for restart in range(1):
        res = minimize(fun, x0, jac=True, method="L-BFGS-B",
                       options={"maxiter": 2500, "maxls": 100, "ftol": 1e-15, "gtol": 1e-8, "maxcor": 20})
        best = res
        if float(np.max(np.abs(res.jac))) <= 1e-6:
            break
        x0 = res.x
    theta = np.asarray(best.x, dtype=np.float64)
    Wz = theta[:p * K].reshape(p, K, order="C"); bz = np.concatenate([[0.0], theta[p * K:]])
    W = Wz / sd_safe[:, None]
    b = bz - (mu / sd_safe) @ Wz
    b = b - b[0]
    obj, gW, gb = m.multiclass_obj_grad(X, y, W, b, pen, K)
    grad_inf = float(max(np.max(np.abs(gW)), np.max(np.abs(gb))))
    nit = int(getattr(best, "nit", 0))
    if (not np.isfinite(obj)) or (not np.all(np.isfinite(W))) or (not np.all(np.isfinite(b))) or grad_inf > 1e-4:
        try:
            pol = m._newton_cg_polish_multiclass(X, y, W, b, pen, K, target_grad=1e-7, max_steps=300)
            W = np.asarray(pol["W"], dtype=np.float64); b = np.asarray(pol["b"], dtype=np.float64)
            obj, gW, gb = m.multiclass_obj_grad(X, y, W, b, pen, K)
            grad_inf = float(max(np.max(np.abs(gW)), np.max(np.abs(gb))))
            nit += int(pol.get("steps", 0))
        except Exception:
            pass
    if (not np.isfinite(obj)) or (not np.all(np.isfinite(W))) or (not np.all(np.isfinite(b))) or grad_inf > 2e-3:
        raise RuntimeError(f"Robust scaled multiclass fallback failed grad_inf={grad_inf} obj={obj}")
    if stats is not None:
        m._update_stats(stats, n_iter=nit, grad_inf=grad_inf, fallback=False, solver_fallback=True)
    if fallback_records is not None:
        fallback_records.append({"type": "solver_fallback_a2s5_scaled_lbfgs_multiclass",
                                 "context": context or {}, "final_grad_inf": grad_inf,
                                 "final_objective": float(obj), "lbfgs_nit": int(getattr(best, "nit", 0))})
    return {"intercept": np.asarray(b, dtype=np.float64), "coef": np.asarray(W, dtype=np.float64),
            "objective": float(obj), "grad_inf": grad_inf, "n_iter": int(nit), "solver_used": solver_name}


def _newton_cg_polish_fast(X: np.ndarray, y: np.ndarray, W: np.ndarray, b: np.ndarray,
                           pen: np.ndarray, K: int, *, target: float = 2e-5,
                           max_steps: int = 8, rtol: float = 1e-3, maxcg: int = 80) -> dict[str, Any]:
    """Bounded deterministic matrix-free damped Newton-CG polish on the identical objective."""
    from scipy.sparse.linalg import LinearOperator, cg
    X = np.asarray(X, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    pen = np.asarray(pen, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64).copy(); b = np.asarray(b, dtype=np.float64).copy()
    if K > 1:
        b = b - b[0]
    n, p = X.shape
    steps = 0; cg_calls = 0
    obj, gW, gb = m.multiclass_obj_grad(X, y, W, b, pen, K)
    gf = float(max(np.max(np.abs(gW)), np.max(np.abs(gb))))
    for _ in range(int(max_steps)):
        if (not np.isfinite(obj)) or (not np.isfinite(gf)) or gf <= target:
            break
        g = np.concatenate([gW.ravel(), gb[1:]])
        P = softmax(X @ W + b[None, :], axis=1); A = P * (1.0 - P)
        diag = np.concatenate([((X * X).T @ A + pen[:, None]).ravel(),
                                np.sum(A, axis=0)[1:]])
        inv = 1.0 / np.maximum(diag, 1e-14)
        def hv(v: np.ndarray) -> np.ndarray:
            Wd = v[:p * K].reshape(p, K); bd = np.zeros(K, dtype=np.float64); bd[1:] = v[p * K:]
            dE = X @ Wd + bd[None, :]
            s = np.sum(P * dE, axis=1, keepdims=True)
            dR = P * (dE - s)
            return np.concatenate([(X.T @ dR + pen[:, None] * Wd).ravel(),
                                   np.sum(dR, axis=0)[1:]])
        Aop = LinearOperator((g.size, g.size), matvec=hv, dtype=np.float64)
        Mop = LinearOperator((g.size, g.size), matvec=lambda v: inv * v, dtype=np.float64)
        try:
            d, _info = cg(Aop, -g, M=Mop, rtol=rtol, atol=0.0, maxiter=int(maxcg))
        except TypeError:
            d, _info = cg(Aop, -g, M=Mop, tol=rtol, atol=0.0, maxiter=int(maxcg))
        cg_calls += 1
        if not np.all(np.isfinite(d)) or float(np.dot(g, d)) >= 0.0:
            d = -inv * g
            if float(np.dot(g, d)) >= 0.0:
                break
        dW = d[:p * K].reshape(p, K); db = np.zeros(K, dtype=np.float64); db[1:] = d[p * K:]
        gdot = float(np.dot(g, d)); alpha = 1.0; accepted = False
        for _ls in range(20):
            Wn = W + alpha * dW; bn = b + alpha * db
            objn, gWn, gbn = m.multiclass_obj_grad(X, y, Wn, bn, pen, K)
            if np.isfinite(objn) and objn <= obj + 1e-4 * alpha * gdot:
                W, b, obj, gW, gb = Wn, bn, float(objn), gWn, gbn
                gf = float(max(np.max(np.abs(gW)), np.max(np.abs(gb))))
                steps += 1; accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break
    return {"W": W, "b": b, "objective": float(obj), "grad_inf": float(gf),
            "steps": int(steps), "cg_calls": int(cg_calls)}


def _fit_multiclass_reduced(X: np.ndarray, y: np.ndarray, pen: np.ndarray, K: int, *,
                            stats: dict[str, Any] | None, context: dict[str, Any] | None) -> dict[str, Any]:
    """Exact row-space SVD reduction for high-dimensional (p>n) weighted L2 multiclass fits.

    With Q = X / sqrt(pen) = U S V^T, write W = (V C) / sqrt(pen). Then X W = U S C
    and 0.5*sum_j pen_j ||W_j||^2 = 0.5*||C||^2, so the identical convex objective is
    solved in r=min(n,p) dimensions with uniform unit penalty, then mapped back to W.
    """
    from scipy.optimize import minimize
    X = np.asarray(X, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    pen = np.asarray(pen, dtype=np.float64)
    n, p = X.shape
    sqrt_pen = np.sqrt(pen); max_sqrt = float(np.max(sqrt_pen))
    Q = np.ascontiguousarray(X / sqrt_pen[None, :], dtype=np.float64)
    U, S, Vt = np.linalg.svd(Q, full_matrices=False)
    if S.size == 0:
        raise RuntimeError("Empty SVD in reduced multiclass solver")
    keep = S > 1e-12 * max(float(S[0]), 1.0)
    if not np.any(keep):
        keep[0] = True
    U = U[:, keep]; S = S[keep]; Vt = Vt[keep]
    Z = np.ascontiguousarray(U * S[None, :], dtype=np.float64)
    r = Z.shape[1]
    pen_red = np.ones(r, dtype=np.float64)
    Sdiag = m._multiclass_diag_scale(Z, pen_red)
    Zt = np.ascontiguousarray(Z * Sdiag[None, :], dtype=np.float64)
    pu = pen_red * Sdiag * Sdiag
    def fun(th: np.ndarray) -> tuple[float, np.ndarray]:
        Wr = th[:r * K].reshape(r, K)
        b = np.concatenate([[0.0], th[r * K:]])
        o, gWr, gb = m.multiclass_obj_grad(Zt, y, Wr, b, pu, K)
        return o, np.concatenate([gWr.ravel(), gb[1:]])
    res = minimize(fun, np.zeros(r * K + K - 1, dtype=np.float64), jac=True,
                   method="L-BFGS-B",
                   options={"gtol": 1e-6, "ftol": 0.0, "maxiter": 800, "maxls": 50, "maxcor": 20})
    W_red = res.x[:r * K].reshape(r, K) * Sdiag[:, None]
    b_red = np.concatenate([[0.0], res.x[r * K:]])
    target = max(1e-9, min(3e-6, 5e-5 / max(max_sqrt, 1e-12)))
    pol = _newton_cg_polish_fast(Z, y, W_red, b_red, pen_red, int(K),
                                 target=float(target), max_steps=50, rtol=1e-3, maxcg=200)
    W_red = np.asarray(pol["W"], dtype=np.float64); b = np.asarray(pol["b"], dtype=np.float64)
    W = (Vt.T @ W_red) / sqrt_pen[:, None]
    b = b - b[0]
    obj, gW, gb = m.multiclass_obj_grad(X, y, W, b, pen, int(K))
    gf = float(max(np.max(np.abs(gW)), np.max(np.abs(gb))))
    if (not np.isfinite(obj)) or (not np.all(np.isfinite(W))) or (not np.all(np.isfinite(b))) or gf > 2e-4:
        raise RuntimeError(f"Reduced multiclass solver failed grad_inf={gf} obj={obj}")
    steps = int(pol.get("steps", 0)); nit = int(res.nit) + int(pol.get("cg_calls", 0))
    used = "a2s5_svd_reduced_preconditioned_lbfgs_multiclass"
    if steps > 0:
        used += "_plus_newton_cg_polish"
    if stats is not None:
        m._update_stats(stats, n_iter=nit, grad_inf=gf, fallback=False)
    return {"intercept": b, "coef": W, "objective": float(obj), "grad_inf": gf,
            "n_iter": nit, "solver_used": used, "warm_start_used": False,
            "reduced_rank": int(r), "newton_polish_steps": steps}


def _fit_multiclass_fast(X: np.ndarray, y: np.ndarray, pen: np.ndarray, K: int, *,
                         stats: dict[str, Any] | None, fallback_records: list[dict[str, Any]] | None,
                         context: dict[str, Any] | None, solver_name: str,
                         x0: dict[str, Any] | None = None, warm: bool = False) -> dict[str, Any]:
    """A2-S5 primary multiclass solver: sklearn L-BFGS on an exact penalty rescaling.

    For uniform penalties lam it uses C=1/lam on X; for general per-feature penalties pen_j
    it solves on F = X / sqrt(pen) with C=1, so sklearn's 0.5||U||^2 + sum NLL objective is
    exactly the frozen objective after U = sqrt(pen)*W. The convex optimum is identical;
    deterministic bounded Newton-CG polish is applied only if the remaining gradient
    exceeds 1e-4, and the existing scaled scipy fallback remains available on exception.
    """
    import warnings
    from sklearn.linear_model import LogisticRegression
    X = np.asarray(X, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    pen = np.asarray(pen, dtype=np.float64)
    n, p = X.shape
    if pen.shape != (p,):
        raise ValueError("penalty vector shape mismatch")
    if not np.all(np.isfinite(pen)) or np.min(pen) <= 0.0:
        raise ValueError("multiclass penalties must be finite and positive")
    if p > n:
        return _fit_multiclass_reduced(X, y, pen, int(K), stats=stats, context=context)
    uniform = bool(np.allclose(pen, pen[0], rtol=1e-12, atol=0.0))
    if uniform:
        F = np.ascontiguousarray(X, dtype=np.float64); C = 1.0 / float(pen[0]); scale = None
    else:
        scale = np.sqrt(pen)
        F = np.ascontiguousarray(X / scale[None, :], dtype=np.float64); C = 1.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lr = LogisticRegression(C=C, solver="lbfgs", tol=1e-8, max_iter=800,
                                fit_intercept=True, warm_start=False)
        lr.fit(F, y)
    if [int(v) for v in lr.classes_] != list(range(int(K))):
        raise RuntimeError(f"Unexpected sklearn class order {lr.classes_}")
    W = np.asarray(lr.coef_, dtype=np.float64).T
    if scale is not None:
        W = W / scale[:, None]
    b = np.asarray(lr.intercept_, dtype=np.float64)
    b = b - b[0]
    obj, gW, gb = m.multiclass_obj_grad(X, y, W, b, pen, int(K))
    gf = float(max(np.max(np.abs(gW)), np.max(np.abs(gb))))
    nit = int(np.asarray(lr.n_iter_).ravel()[0])
    polish_steps = 0
    if (not np.isfinite(obj)) or (not np.all(np.isfinite(W))) or (not np.all(np.isfinite(b))) or gf > 1e-5:
        pol = _newton_cg_polish_fast(X, y, W, b, pen, int(K), target=3e-6, max_steps=8)
        W = pol["W"]; b = pol["b"]; obj = float(pol["objective"]); gf = float(pol["grad_inf"])
        polish_steps = int(pol["steps"]); nit += int(pol["cg_calls"])
    if (not np.isfinite(obj)) or (not np.all(np.isfinite(W))) or (not np.all(np.isfinite(b))) or gf > 2e-4:
        raise RuntimeError(f"Fast multiclass solver failed grad_inf={gf} obj={obj}")
    used = solver_name if polish_steps == 0 else (solver_name + "_plus_newton_cg_polish")
    if stats is not None:
        m._update_stats(stats, n_iter=nit, grad_inf=gf, fallback=False)
    return {"intercept": b, "coef": W, "objective": float(obj), "grad_inf": float(gf),
            "n_iter": int(nit), "solver_used": used, "warm_start_used": False,
            "newton_polish_steps": int(polish_steps)}


def robust_fit_shared(X: np.ndarray, y: np.ndarray, lam: float, K: int, *,
                      stats: dict[str, Any] | None = None,
                      fallback_records: list[dict[str, Any]] | None = None,
                      context: dict[str, Any] | None = None, **kw: Any) -> dict[str, Any]:
    if int(K) > 2:
        X = np.asarray(X, dtype=np.float64); p = X.shape[1]
        warm = bool(kw.get("warm", False) and kw.get("x0") is not None)
        x0_fit = kw.get("x0") if warm else None
        try:
            res = _fit_multiclass_fast(X, np.asarray(y, dtype=np.int64), np.full(p, float(lam)), int(K),
                                       stats=stats, fallback_records=fallback_records, context=context or {},
                                       solver_name="a2s5_sklearn_lbfgs_multiclass_penalty_mapped",
                                       x0=x0_fit, warm=warm)
            return {"kind": "shared", "K": int(K), "p_add": int(p), "p_int": 0,
                    "intercept": np.asarray(res["intercept"], dtype=np.float64),
                    "coef_add": np.asarray(res["coef"], dtype=np.float64),
                    "coef_int": np.zeros((0, int(K)), dtype=np.float64),
                    "objective": float(res["objective"]), "grad_inf": float(res["grad_inf"]),
                    "n_iter": int(res["n_iter"]), "fallback_single_class": False,
                    "solver_used": str(res["solver_used"]), "warm_start_used": bool(res["warm_start_used"])}
        except Exception:
            fb = _scaled_multiclass_objective_fit(X, y, np.full(p, float(lam)), int(K), stats=stats,
                                                  fallback_records=fallback_records, context=context or {},
                                                  solver_name="a2s5_scaled_lbfgs_multiclass_numerical_fallback")
            return {"kind": "shared", "K": int(K), "p_add": int(p), "p_int": 0,
                    "intercept": np.asarray(fb["intercept"], dtype=np.float64),
                    "coef_add": np.asarray(fb["coef"], dtype=np.float64),
                    "coef_int": np.zeros((0, int(K)), dtype=np.float64),
                    "objective": float(fb["objective"]), "grad_inf": float(fb["grad_inf"]),
                    "n_iter": int(fb["n_iter"]), "fallback_single_class": False,
                    "solver_used": fb["solver_used"], "warm_start_used": False}
    try:
        return m.fit_shared_model(X, y, lam, K, stats=stats, fallback_records=fallback_records, context=context, **kw)
    except RuntimeError as exc:
        msg = str(exc)
        if K == 2 and any(tok in msg for tok in ("convergence", "gradient", "Newton polish", "All shared")):
            p = np.asarray(X).shape[1]
            fb = _scaled_binary_objective_fit(X, y, np.full(p, float(lam)), stats=stats, fallback_records=fallback_records,
                                              context=context or {}, solver_name="a2s5_scaled_lbfgs_binary_numerical_fallback")
            return {"kind": "shared", "K": 2, "p_add": int(p), "p_int": 0,
                    "intercept": float(fb["intercept"]), "coef_add": np.asarray(fb["coef"], dtype=np.float64),
                    "coef_int": np.zeros(0, dtype=np.float64), "objective": float(fb["objective"]),
                    "grad_inf": float(fb["grad_inf"]), "n_iter": int(fb["n_iter"]),
                    "fallback_single_class": False, "solver_used": fb["solver_used"], "warm_start_used": False}
        if K > 2 and any(tok in msg for tok in ("multiclass", "Multiclass", "All shared", "All separate", "failed")):
            p = np.asarray(X).shape[1]
            fb = _scaled_multiclass_objective_fit(X, y, np.full(p, float(lam)), K, stats=stats,
                                                  fallback_records=fallback_records, context=context or {},
                                                  solver_name="a2s5_scaled_lbfgs_multiclass_numerical_fallback")
            return {"kind": "shared", "K": int(K), "p_add": int(p), "p_int": 0,
                    "intercept": np.asarray(fb["intercept"], dtype=np.float64),
                    "coef_add": np.asarray(fb["coef"], dtype=np.float64),
                    "coef_int": np.zeros((0, K), dtype=np.float64), "objective": float(fb["objective"]),
                    "grad_inf": float(fb["grad_inf"]), "n_iter": int(fb["n_iter"]),
                    "fallback_single_class": False, "solver_used": fb["solver_used"], "warm_start_used": False}
        raise


def robust_fit_separate(XA: np.ndarray, Xint: np.ndarray, y: np.ndarray, lam_add: float, lam_int: float,
                        K: int, *, stats: dict[str, Any] | None = None,
                        fallback_records: list[dict[str, Any]] | None = None,
                        context: dict[str, Any] | None = None, **kw: Any) -> dict[str, Any]:
    if int(K) > 2:
        XA = np.asarray(XA, dtype=np.float64); Xint = np.asarray(Xint, dtype=np.float64)
        p_add = XA.shape[1]; p_int = Xint.shape[1]; XB = np.concatenate([XA, Xint], axis=1)
        pen = np.concatenate([np.full(p_add, float(lam_add)), np.full(p_int, float(lam_int))])
        warm = bool(kw.get("warm", False) and kw.get("x0") is not None)
        x0_raw = kw.get("x0") if warm else None
        x0_fit = None
        if x0_raw is not None and x0_raw.get("kind") == "separate":
            coef_a = np.asarray(x0_raw["coef_add"], dtype=np.float64); coef_i = np.asarray(x0_raw["coef_int"], dtype=np.float64)
            if coef_a.shape == (p_add, int(K)) and coef_i.shape == (p_int, int(K)):
                x0_fit = {"coef_add": np.vstack([coef_a, coef_i]), "intercept": np.asarray(x0_raw["intercept"], dtype=np.float64)}
            else:
                warm = False
        elif x0_raw is not None and x0_raw.get("kind") == "shared":
            coef = np.asarray(x0_raw["coef_add"], dtype=np.float64)
            if coef.shape == (p_add + p_int, int(K)):
                x0_fit = {"coef_add": coef, "intercept": np.asarray(x0_raw["intercept"], dtype=np.float64)}
            else:
                warm = False
        try:
            res = _fit_multiclass_fast(XB, np.asarray(y, dtype=np.int64), pen, int(K),
                                       stats=stats, fallback_records=fallback_records, context=context or {},
                                       solver_name="a2s5_sklearn_lbfgs_multiclass_penalty_mapped",
                                       x0=x0_fit, warm=warm)
            W = np.asarray(res["coef"], dtype=np.float64)
            return {"kind": "separate", "K": int(K), "p_add": int(p_add), "p_int": int(p_int),
                    "intercept": np.asarray(res["intercept"], dtype=np.float64),
                    "coef_add": W[:p_add].copy(), "coef_int": W[p_add:].copy(),
                    "objective": float(res["objective"]), "grad_inf": float(res["grad_inf"]),
                    "n_iter": int(res["n_iter"]), "fallback_single_class": False,
                    "solver_used": str(res["solver_used"]), "warm_start_used": bool(res["warm_start_used"])}
        except Exception:
            fb = _scaled_multiclass_objective_fit(XB, y, pen, int(K), stats=stats,
                                                  fallback_records=fallback_records, context=context or {},
                                                  solver_name="a2s5_scaled_lbfgs_multiclass_numerical_fallback")
            W = np.asarray(fb["coef"], dtype=np.float64)
            return {"kind": "separate", "K": int(K), "p_add": int(p_add), "p_int": int(p_int),
                    "intercept": np.asarray(fb["intercept"], dtype=np.float64),
                    "coef_add": W[:p_add].copy(), "coef_int": W[p_add:].copy(),
                    "objective": float(fb["objective"]), "grad_inf": float(fb["grad_inf"]),
                    "n_iter": int(fb["n_iter"]), "fallback_single_class": False,
                    "solver_used": fb["solver_used"], "warm_start_used": False}
    try:
        return m.fit_separate_model(XA, Xint, y, lam_add, lam_int, K, stats=stats,
                                    fallback_records=fallback_records, context=context, **kw)
    except RuntimeError as exc:
        msg = str(exc)
        XA = np.asarray(XA, dtype=np.float64); Xint = np.asarray(Xint, dtype=np.float64)
        p_add = XA.shape[1]; p_int = Xint.shape[1]
        XB = np.concatenate([XA, Xint], axis=1)
        pen = np.concatenate([np.full(p_add, float(lam_add)), np.full(p_int, float(lam_int))])
        if K == 2 and any(tok in msg for tok in ("convergence", "gradient", "Newton polish", "failed")):
            fb = _scaled_binary_objective_fit(XB, y, pen, stats=stats, fallback_records=fallback_records,
                                              context=context or {}, solver_name="a2s5_scaled_lbfgs_binary_numerical_fallback")
            return {"kind": "separate", "K": 2, "p_add": int(p_add), "p_int": int(p_int),
                    "intercept": float(fb["intercept"]), "coef_add": np.asarray(fb["coef"])[:p_add].copy(),
                    "coef_int": np.asarray(fb["coef"])[p_add:].copy(), "objective": float(fb["objective"]),
                    "grad_inf": float(fb["grad_inf"]), "n_iter": int(fb["n_iter"]),
                    "fallback_single_class": False, "solver_used": fb["solver_used"], "warm_start_used": False}
        if K > 2 and any(tok in msg for tok in ("multiclass", "Multiclass", "All shared", "All separate", "failed")):
            fb = _scaled_multiclass_objective_fit(XB, y, pen, K, stats=stats, fallback_records=fallback_records,
                                                  context=context or {}, solver_name="a2s5_scaled_lbfgs_multiclass_numerical_fallback")
            W = np.asarray(fb["coef"], dtype=np.float64)
            return {"kind": "separate", "K": int(K), "p_add": int(p_add), "p_int": int(p_int),
                    "intercept": np.asarray(fb["intercept"], dtype=np.float64),
                    "coef_add": W[:p_add].copy(), "coef_int": W[p_add:].copy(),
                    "objective": float(fb["objective"]), "grad_inf": float(fb["grad_inf"]),
                    "n_iter": int(fb["n_iter"]), "fallback_single_class": False,
                    "solver_used": fb["solver_used"], "warm_start_used": False}
        raise


def _preprocess(X1tr: np.ndarray, X2tr: np.ndarray, X1te: np.ndarray, X2te: np.ndarray,
                dim: int, variant: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    from sklearn.decomposition import PCA
    def fit_block(Xtr: np.ndarray, Xte: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        Xtr = np.asarray(Xtr, dtype=np.float64); Xte = np.asarray(Xte, dtype=np.float64)
        med = np.nanmedian(np.where(np.isfinite(Xtr), Xtr, np.nan), axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        def imp(X):
            X2 = X.copy(); bad = ~np.isfinite(X2)
            if bad.any():
                X2[bad] = np.take(med, np.where(bad)[1])
            return X2
        Atr = imp(Xtr); Ate = imp(Xte)
        if variant == "block_zscore_pca":
            mu = Atr.mean(axis=0); sd = Atr.std(axis=0, ddof=0); sd = np.where(sd < 1e-8, 1.0, sd)
            Atr = (Atr - mu) / sd; Ate = (Ate - mu) / sd
        pca = PCA(n_components=int(dim), svd_solver="full").fit(Atr)
        Ztr = pca.transform(Atr).astype(np.float64); Zte = pca.transform(Ate).astype(np.float64)
        # Training-only PCA-score standardization (whitened PC representation):
        # preserves the trained PCA subspace and exactly maps the resulting L2
        # penalty onto these standardized score coordinates.
        score_sd = Ztr.std(axis=0, ddof=0)
        score_sd = np.where(score_sd < 1e-8, 1.0, score_sd)
        Ztr = Ztr / score_sd[None, :]; Zte = Zte / score_sd[None, :]
        meta = {"original_dim": int(Xtr.shape[1]), "dim": int(dim),
                "imputed_train_cells": int(np.sum(~np.isfinite(Xtr))),
                "pca_explained_variance_ratio_sum": float(np.sum(pca.explained_variance_ratio_)),
                "training_score_standardization": "unit training variance per PCA score (ddof=0, floor 1e-8)",
                "block": name}
        return Ztr, Zte, meta
    Z1tr, Z1te, m1 = fit_block(X1tr, X1te, "X1")
    Z2tr, Z2te, m2 = fit_block(X2tr, X2te, "X2")
    return Z1tr, Z1te, Z2tr, Z2te, {"X1": m1, "X2": m2}


def _designs(Z1: np.ndarray, Z2: np.ndarray) -> dict[str, np.ndarray]:
    d = Z1.shape[1]
    Xint = (Z1[:, :, None] * Z2[:, None, :]).reshape(Z1.shape[0], d * d)
    XA = np.concatenate([Z1, Z2], axis=1)
    return {"Z1": Z1, "Z2": Z2, "XA": XA, "Xint": Xint, "XB": np.concatenate([XA, Xint], axis=1)}


def _group_sum_nll(eta: np.ndarray, y: np.ndarray, K: int, codes: np.ndarray, counts: np.ndarray) -> float:
    loss = _nll_obs(eta, y, K)
    sums = np.bincount(codes, weights=loss, minlength=counts.size)
    if np.any(counts <= 0):
        raise RuntimeError("Empty validation group")
    return float(np.sum(sums / counts))


def _fit_components(fit: dict[str, Any], d: int, K: int, XA: np.ndarray, Xint: np.ndarray) -> dict[str, Any]:
    kind = fit["kind"]
    if kind == "shared":
        coef = np.asarray(fit["coef_add"], dtype=np.float64)
        p = coef.shape[0]
        if p == 2 * d + d * d:
            W_add = coef[:2 * d]; W_int = coef[2 * d:]
        elif p == 2 * d:
            W_add = coef; W_int = np.zeros((d * d, K), dtype=np.float64) if K > 2 else np.zeros(d * d, dtype=np.float64)
        elif p == d:
            # unimodal probe is not used for interaction decomposition; no interaction
            W_add = np.zeros((2 * d, K), dtype=np.float64) if K > 2 else np.zeros(2 * d, dtype=np.float64)
            W_int = np.zeros((d * d, K), dtype=np.float64) if K > 2 else np.zeros(d * d, dtype=np.float64)
        else:
            raise ValueError(f"Unexpected shared coefficient length {p}")
    elif kind == "separate":
        W_add = np.asarray(fit["coef_add"], dtype=np.float64)
        W_int = np.asarray(fit["coef_int"], dtype=np.float64)
    else:
        raise ValueError(kind)
    if K == 2:
        b = float(fit["intercept"])
        add_s = np.asarray(XA @ W_add, dtype=np.float64)
        int_s = np.asarray(Xint @ W_int, dtype=np.float64)
        full = b + add_s + int_s; noint = b + add_s
        b_log = np.array([0.0, b]); add_log = np.column_stack([np.zeros_like(add_s), add_s])
        int_log = np.column_stack([np.zeros_like(int_s), int_s])
        b_cent = b_log - b_log.mean(); add_cent = add_log - add_log.mean(axis=1, keepdims=True)
        int_cent = int_log - int_log.mean(axis=1, keepdims=True)
    else:
        b = np.asarray(fit["intercept"], dtype=np.float64)
        add = np.asarray(XA @ W_add, dtype=np.float64); inter = np.asarray(Xint @ W_int, dtype=np.float64)
        full = b[None, :] + add + inter; noint = b[None, :] + add
        b_cent = b - b.mean(); add_cent = add - add.mean(axis=1, keepdims=True)
        int_cent = inter - inter.mean(axis=1, keepdims=True)
    return {
        "eta_full": full, "eta_no_int": noint,
        "interaction_rms_centered": float(np.sqrt(np.mean(np.square(int_cent)))),
        "additive_rms_centered": float(np.sqrt(np.mean(np.square(add_cent)))),
        "intercept_centered_rms": float(np.sqrt(np.mean(np.square(b_cent)))),
        "full_rms_centered": float(np.sqrt(np.mean(np.square(b_cent[None, :] + add_cent + int_cent)))),
    }


def _effective_df(fit: dict[str, Any], X_slopes: np.ndarray, pen: np.ndarray, K: int) -> float:
    X_slopes = np.asarray(X_slopes, dtype=np.float64); pen = np.asarray(pen, dtype=np.float64)
    if K == 2:
        coef = (np.asarray(fit["coef_add"], dtype=np.float64) if fit["kind"] == "shared" else
                np.concatenate([np.asarray(fit["coef_add"], dtype=np.float64), np.asarray(fit["coef_int"], dtype=np.float64)]))
        from acmmm.paper_a import a2s3r_common as r3r
        return float(r3r.effective_df(X_slopes, float(fit["intercept"]), coef, pen))
    eta = m.predict_eta(fit, X=X_slopes) if fit["kind"] == "shared" else m.predict_eta(fit, XB=X_slopes)
    P = m.probs_from_eta(eta, K)
    wbar = np.mean(P * (1.0 - P), axis=1)
    Xd = np.column_stack([np.ones(X_slopes.shape[0]), X_slopes])
    G = Xd.T @ (wbar[:, None] * Xd)
    A = G.copy(); A[np.diag_indices_from(A)] += np.concatenate([[0.0], pen])
    try:
        from scipy.linalg import cho_factor, cho_solve
        cf = cho_factor(A, lower=True, check_finite=False)
        M = cho_solve(cf, G, check_finite=False)
        return float(np.trace(M))
    except Exception:
        return float(np.trace(np.linalg.lstsq(A, G, rcond=None)[0]))


def _mean_sd(vals: list[float]) -> dict[str, Any]:
    a = np.asarray(vals, dtype=np.float64)
    return {"n": int(a.size), "mean": float(a.mean()) if a.size else None,
            "sd": float(a.std(ddof=1)) if a.size > 1 else (0.0 if a.size else None)}


def _selection_meta(name: str, lam: float, idx: int, val_nll: float, **extra: Any) -> dict[str, Any]:
    d = {"model": name, "lambda": float(lam), "index": int(idx), "val_nll": float(val_nll)}
    d.update(extra); return d


def _snake_offdiag_pairs(lambdas: list[float]) -> list[tuple[float, float, int, int]]:
    n = len(lambdas); out = []
    for row_idx, ii in enumerate(range(n - 1, -1, -1)):
        ia_order = list(range(n - 1, -1, -1)) if row_idx % 2 == 0 else list(range(n))
        for ia in ia_order:
            if ia == ii:
                continue
            out.append((float(lambdas[ia]), float(lambdas[ii]), int(ia), int(ii)))
    return out


def _run_job_core(job: dict[str, Any]) -> dict[str, Any]:
    task = job["task"]; fold = int(job["fold"]); dim = int(job["dim"]); budget = int(job["budget_pct"])
    variant = job["variant"]; matched = bool(job.get("matched", False))
    t0 = time.time(); tc0 = time.process_time()
    data = _DATA_CACHE[task]; split = _SPLITS["datasets"][task]
    out_fold = split["outer_folds"][fold]
    bud = out_fold["budgets"][str(budget)]
    groups = data["groups"]; y_all = data["y"]; K = int(data["K"])
    task_class_names = data["class_names"]
    g_to_idx = data["group_to_indices"]
    train_sel = bud["selected_train_groups"]
    eval_groups = out_fold["eval_groups"]
    if not train_sel or not eval_groups:
        raise RuntimeError("Empty split")
    # verify eval groups disjoint from selected training groups
    if set(train_sel) & set(eval_groups):
        raise RuntimeError("Leakage: eval group in train")
    ev_idx = np.sort(np.concatenate([g_to_idx[g] for g in eval_groups]).astype(np.int64))
    tr_idx = np.sort(np.concatenate([g_to_idx[g] for g in train_sel]).astype(np.int64))
    y_ev = y_all[ev_idx]; g_ev = groups[ev_idx]
    y_tr = y_all[tr_idx]
    if np.unique(y_tr).size != K:
        raise RuntimeError(f"Training missing class: {task} fold{fold} budget{budget} {np.unique(y_tr)}")
    lam_grid = [float(x) for x in c.LAM_GRID]
    n_lam = len(lam_grid)
    if len(c.MATCHED_LAM_GRID) != 36:
        raise RuntimeError("matched grid length")
    matched_grid = [float(x) for x in c.MATCHED_LAM_GRID]
    # Selection accumulators over inner validation groups.
    val_A = np.zeros(n_lam); val_B = np.zeros(n_lam)
    val_U1 = np.zeros(n_lam); val_U2 = np.zeros(n_lam)
    val_sep = np.zeros((n_lam, n_lam))
    if matched:
        val_MA = np.zeros(len(matched_grid)); val_MB = np.zeros(len(matched_grid))
    inner_val_groups_total = 0
    stats = m._new_stats(); fallback_records: list[dict[str, Any]] = []
    inner_folds = bud["inner_folds"]
    inner_times = []
    fit_count_inner = 0
    for inf in inner_folds:
        tfi = time.process_time()
        itr_groups = inf["train_groups"]; iva_groups = inf["val_groups"]
        if set(itr_groups) & set(iva_groups) or not set(iva_groups).issubset(set(train_sel)):
            raise RuntimeError("Inner split leakage")
        itr_idx = np.sort(np.concatenate([g_to_idx[g] for g in itr_groups]).astype(np.int64))
        iva_idx = np.sort(np.concatenate([g_to_idx[g] for g in iva_groups]).astype(np.int64))
        ytr = y_all[itr_idx]; yva = y_all[iva_idx]
        if np.unique(ytr).size != K:
            raise RuntimeError(f"Inner training missing class {task} fold{fold} budget{budget} inner{inf['fold']}")
        Z1tr, Z1va, Z2tr, Z2va, prep_meta = _preprocess(
            data["X1"][itr_idx], data["X2"][itr_idx], data["X1"][iva_idx], data["X2"][iva_idx], dim, variant)
        dtr = _designs(Z1tr, Z2tr); dva = _designs(Z1va, Z2va)
        gva = groups[iva_idx]
        uniq_g = sorted(set(gva.tolist())); gmap = {g: j for j, g in enumerate(uniq_g)}
        codes = np.asarray([gmap[g] for g in gva], dtype=np.int64)
        counts = np.bincount(codes, minlength=len(uniq_g)).astype(np.float64)
        inner_val_groups_total += len(uniq_g)
        ctx_base = {"generation_seed": int(job["seed"]), "task": task, "dim": dim, "budget": budget,
                    "fold": inf["fold"], "stage": "inner", "variant": variant}
        # Shared A/B/U1/U2 grid in descending-lambda warm-start order.
        fold_A = np.zeros(n_lam); fold_B = np.zeros(n_lam); fold_U1 = np.zeros(n_lam); fold_U2 = np.zeros(n_lam)
        base_fits_A = {}; base_fits_B = {}
        prevA = prevB = prevU1 = prevU2 = None
        for idx in sorted(range(n_lam), key=lambda j: lam_grid[j], reverse=True):
            lam = lam_grid[idx]
            fitA = robust_fit_shared(dtr["XA"], ytr, lam, K, stats=stats, fallback_records=fallback_records,
                                      context={**ctx_base, "family": "A", "lambda": lam}, x0=prevA, warm=(prevA is not None))
            prevA = fitA; base_fits_A[lam] = fitA
            fold_A[idx] = _group_sum_nll(m.predict_eta(fitA, X=dva["XA"]), yva, K, codes, counts)
            fitB = robust_fit_shared(dtr["XB"], ytr, lam, K, stats=stats, fallback_records=fallback_records,
                                      context={**ctx_base, "family": "B", "lambda": lam}, x0=prevB, warm=(prevB is not None))
            prevB = fitB; base_fits_B[lam] = fitB
            fold_B[idx] = _group_sum_nll(m.predict_eta(fitB, X=dva["XB"]), yva, K, codes, counts)
            fitU1 = robust_fit_shared(dtr["Z1"], ytr, lam, K, stats=stats, fallback_records=fallback_records,
                                       context={**ctx_base, "family": "U1", "lambda": lam}, x0=prevU1, warm=(prevU1 is not None))
            prevU1 = fitU1
            fold_U1[idx] = _group_sum_nll(m.predict_eta(fitU1, X=dva["Z1"]), yva, K, codes, counts)
            fitU2 = robust_fit_shared(dtr["Z2"], ytr, lam, K, stats=stats, fallback_records=fallback_records,
                                       context={**ctx_base, "family": "U2", "lambda": lam}, x0=prevU2, warm=(prevU2 is not None))
            prevU2 = fitU2
            fold_U2[idx] = _group_sum_nll(m.predict_eta(fitU2, X=dva["Z2"]), yva, K, codes, counts)
            fit_count_inner += 4
        val_A += fold_A; val_B += fold_B; val_U1 += fold_U1; val_U2 += fold_U2
        # Separate C/D offdiagonal finite grid in deterministic snake order with warm chain.
        prev_sep = None
        for la, li, ia, ii in _snake_offdiag_pairs(lam_grid):
            fitS = robust_fit_separate(dtr["XA"], dtr["Xint"], ytr, la, li, K,
                                        stats=stats, fallback_records=fallback_records,
                                        context={**ctx_base, "family": "C/D_sep", "lambda_add": la, "lambda_int": li},
                                        x0=prev_sep, warm=(prev_sep is not None))
            prev_sep = fitS
            val_sep[ia, ii] += _group_sum_nll(m.predict_eta(fitS, XB=dva["XB"]), yva, K, codes, counts)
            fit_count_inner += 1
        if matched:
            # base lambdas reuse fold losses and warm from nearest higher base fit; fit extra matched-grid lambdas
            base_idx = {lam: i for i, lam in enumerate(lam_grid)}
            prevMA = prevMB = None
            for mi in sorted(range(len(matched_grid)), key=lambda j: matched_grid[j], reverse=True):
                lam = matched_grid[mi]
                if lam in base_idx:
                    fitMA = base_fits_A.get(lam); fitMB = base_fits_B.get(lam)
                    val_MA[mi] += fold_A[base_idx[lam]]
                    val_MB[mi] += fold_B[base_idx[lam]]
                    if fitMA is not None:
                        prevMA = fitMA
                    if fitMB is not None:
                        prevMB = fitMB
                else:
                    fitMA = robust_fit_shared(dtr["XA"], ytr, lam, K, stats=stats, fallback_records=fallback_records,
                                               context={**ctx_base, "family": "A_matched", "lambda": lam}, x0=prevMA, warm=(prevMA is not None))
                    prevMA = fitMA
                    val_MA[mi] += _group_sum_nll(m.predict_eta(fitMA, X=dva["XA"]), yva, K, codes, counts)
                    fitMB = robust_fit_shared(dtr["XB"], ytr, lam, K, stats=stats, fallback_records=fallback_records,
                                               context={**ctx_base, "family": "B_matched", "lambda": lam}, x0=prevMB, warm=(prevMB is not None))
                    prevMB = fitMB
                    val_MB[mi] += _group_sum_nll(m.predict_eta(fitMB, X=dva["XB"]), yva, K, codes, counts)
                    fit_count_inner += 2
        inner_times.append(float(time.process_time() - tfi))
    if inner_val_groups_total <= 0:
        raise RuntimeError("No inner validation groups")
    n_inner_val_groups = inner_val_groups_total
    val_A /= n_inner_val_groups; val_B /= n_inner_val_groups
    val_U1 /= n_inner_val_groups; val_U2 /= n_inner_val_groups; val_sep /= n_inner_val_groups
    if matched:
        val_MA /= n_inner_val_groups; val_MB /= n_inner_val_groups
    if np.any(~np.isfinite(val_A)) or np.any(~np.isfinite(val_B)) or np.any(~np.isfinite(val_U1)) or np.any(~np.isfinite(val_U2)):
        raise RuntimeError("Nonfinite validation loss shared")
    if np.any(~np.isfinite(val_sep[~np.eye(n_lam, dtype=bool)])):
        raise RuntimeError("Nonfinite validation loss separate")
    # C matrix 8x9 (finite + inf column); D matrix 8x8 finite.
    matC = np.zeros((n_lam, n_lam + 1)); matD = np.zeros((n_lam, n_lam))
    for ia in range(n_lam):
        for ii in range(n_lam):
            if ia == ii:
                matC[ia, ia] = val_B[ia]; matD[ia, ia] = val_B[ia]
            else:
                matC[ia, ii] = val_sep[ia, ii]; matD[ia, ii] = val_sep[ia, ii]
        matC[ia, n_lam] = val_A[ia]
    iaC, iiC = np.unravel_index(int(np.argmin(matC)), matC.shape)
    iaD, iiD = np.unravel_index(int(np.argmin(matD)), matD.shape)
    idxA = int(np.argmin(val_A)); idxB = int(np.argmin(val_B))
    idxU1 = int(np.argmin(val_U1)); idxU2 = int(np.argmin(val_U2))
    sel: dict[str, Any] = {
        "U1": _selection_meta("U1", lam_grid[idxU1], idxU1, float(val_U1[idxU1])),
        "U2": _selection_meta("U2", lam_grid[idxU2], idxU2, float(val_U2[idxU2])),
        "A": _selection_meta("A", lam_grid[idxA], idxA, float(val_A[idxA])),
        "B": _selection_meta("B", lam_grid[idxB], idxB, float(val_B[idxB])),
        "C": {"model": "C", "lambda_add": float(lam_grid[iaC]),
              "lambda_int": ("inf" if iiC == n_lam else float(lam_grid[iiC])),
              "index_add": int(iaC), "index_int": int(iiC), "val_nll": float(matC[iaC, iiC]),
              "is_infinity_fallback": bool(iiC == n_lam),
              "is_diagonal_equal_penalty": bool(iiC < n_lam and iaC == iiC)},
        "D": {"model": "D", "lambda_add": float(lam_grid[iaD]), "lambda_int": float(lam_grid[iiD]),
              "index_add": int(iaD), "index_int": int(iiD), "val_nll": float(matD[iaD, iiD]),
              "is_diagonal_equal_penalty": bool(iaD == iiD)},
    }
    sel["F"] = ({"model": "F", "family": "A", "lambda": sel["A"]["lambda"], "val_nll": sel["A"]["val_nll"]}
                if sel["A"]["val_nll"] <= sel["B"]["val_nll"] else
                {"model": "F", "family": "B", "lambda": sel["B"]["lambda"], "val_nll": sel["B"]["val_nll"]})
    if matched:
        idxMA = int(np.argmin(val_MA)); idxMB = int(np.argmin(val_MB))
        sel["A_matched"] = {"model": "A_matched", "lambda": float(matched_grid[idxMA]), "index": idxMA,
                            "val_nll": float(val_MA[idxMA]), "candidate_count": len(matched_grid)}
        sel["B_matched"] = {"model": "B_matched", "lambda": float(matched_grid[idxMB]), "index": idxMB,
                            "val_nll": float(val_MB[idxMB]), "candidate_count": len(matched_grid)}
        sel["F_matched"] = ({"model": "F_matched", "family": "A", "lambda": float(matched_grid[idxMA]),
                             "val_nll": float(val_MA[idxMA]), "candidate_count": 72}
                            if val_MA[idxMA] <= val_MB[idxMB] else
                            {"model": "F_matched", "family": "B", "lambda": float(matched_grid[idxMB]),
                             "val_nll": float(val_MB[idxMB]), "candidate_count": 72})
    inner_selection_cpu_s = float(sum(inner_times))
    # Outer refit preprocessing on selected training groups only.
    t_out_start = time.process_time()
    Z1tr, Z1ev, Z2tr, Z2ev, outer_prep_meta = _preprocess(
        data["X1"][tr_idx], data["X2"][tr_idx], data["X1"][ev_idx], data["X2"][ev_idx], dim, variant)
    dtr = _designs(Z1tr, Z2tr); dev = _designs(Z1ev, Z2ev)
    shared_cache: dict[tuple[str, float], tuple[dict[str, Any], float]] = {}
    sep_cache: dict[tuple[float, float], tuple[dict[str, Any], float]] = {}
    ctx_outer_base = {"generation_seed": int(job["seed"]), "task": task, "dim": dim, "budget": budget,
                      "stage": "outer_refit", "variant": variant}
    def get_shared(design_key: str, lam: float, family: str) -> tuple[dict[str, Any], float]:
        k = (design_key, float(lam))
        if k not in shared_cache:
            tf = time.process_time()
            fit = robust_fit_shared(dtr[design_key], y_tr, float(lam), K, stats=stats,
                                     fallback_records=fallback_records,
                                     context={**ctx_outer_base, "family": family, "lambda": float(lam)})
            shared_cache[k] = (fit, float(time.process_time() - tf))
        return shared_cache[k]
    def get_sep(la: float, li: float, family: str) -> tuple[dict[str, Any], float]:
        k = (float(la), float(li))
        if k not in sep_cache:
            if math.isinf(float(li)):
                fit, ft = get_shared("XA", float(la), family + "_inf_wrap")
            elif abs(float(la) - float(li)) == 0.0:
                fit, ft = get_shared("XB", float(la), family + "_diag_wrap")
            else:
                tf = time.process_time()
                fit = robust_fit_separate(dtr["XA"], dtr["Xint"], y_tr, float(la), float(li), K,
                                           stats=stats, fallback_records=fallback_records,
                                           context={**ctx_outer_base, "family": family, "lambda_add": float(la), "lambda_int": float(li)})
                ft = float(time.process_time() - tf)
            sep_cache[k] = (fit, ft)
        return sep_cache[k]
    def meta_from_fit(name: str, fit: dict[str, Any], design_key: str, selected: dict[str, Any],
                      X_slopes: np.ndarray, pen: np.ndarray, fit_cpu_s: float, reused: bool = False) -> dict[str, Any]:
        if design_key in ("Z1", "Z2"):
            norms = {"additive_l2_norm": float(np.linalg.norm(np.asarray(fit["coef_add"], dtype=np.float64))),
                     "interaction_l2_norm": 0.0,
                     "shared_l2_norm": float(np.linalg.norm(np.asarray(fit["coef_add"], dtype=np.float64)))}
        else:
            norms = m.coefficient_norms(fit, dim)
        edf = _effective_df(fit, X_slopes, pen, K)
        edf_meta = None
        return {
            "model": name, "selected": selected, "fit_kind": fit["kind"], "design_key": design_key,
            "solver_used": str(fit.get("solver_used", "unknown")),
            "n_iter": int(fit.get("n_iter", 0)), "grad_inf": float(fit.get("grad_inf", float("nan"))),
            "fallback_single_class": bool(fit.get("fallback_single_class", False)),
            "parameter_count": int(m.parameter_count(fit, dim)),
            "coefficient_norms": norms, "effective_df": float(edf),
            "fit_cpu_s": float(fit_cpu_s), "reused_fit": bool(reused),
        }
    fit_models: dict[str, dict[str, Any]] = {}
    # retrieve/fit U1,U2,A,B,C,D
    fitU1, tU1 = get_shared("Z1", sel["U1"]["lambda"], "U1")
    fitU2, tU2 = get_shared("Z2", sel["U2"]["lambda"], "U2")
    fitA, tA = get_shared("XA", sel["A"]["lambda"], "A")
    fitB, tB = get_shared("XB", sel["B"]["lambda"], "B")
    c_sel, d_sel = sel["C"], sel["D"]
    fitC, tC = get_sep(c_sel["lambda_add"], c_sel["lambda_int"], "C")
    fitD, tD = get_sep(d_sel["lambda_add"], d_sel["lambda_int"], "D")
    # Determine design mapping for C/D and pen vectors.
    def cd_design(model, fit, s):
        if fit["kind"] == "shared":
            p_add = int(fit["p_add"])
            if model == "C" and s.get("is_infinity_fallback"):
                return "XA"
            if p_add == 2 * dim:
                return "XA"
            return "XB"
        return "XB"
    designC = cd_design("C", fitC, c_sel); designD = cd_design("D", fitD, d_sel)
    def pen_for(design_key: str, fit: dict[str, Any], s: dict[str, Any]):
        if fit["kind"] == "separate":
            return np.concatenate([np.full(2 * dim, float(s["lambda_add"])), np.full(dim * dim, float(s["lambda_int"]))])
        return np.full(2 * dim if design_key == "XA" else (dim if design_key in ("Z1", "Z2") else 2 * dim + dim * dim),
                       float(s.get("lambda_add", s.get("lambda"))))
    fit_models["U1"] = meta_from_fit("U1", fitU1, "Z1", sel["U1"], dtr["Z1"], pen_for("Z1", fitU1, sel["U1"]), tU1)
    fit_models["U2"] = meta_from_fit("U2", fitU2, "Z2", sel["U2"], dtr["Z2"], pen_for("Z2", fitU2, sel["U2"]), tU2)
    fit_models["A"] = meta_from_fit("A", fitA, "XA", sel["A"], dtr["XA"], pen_for("XA", fitA, sel["A"]), tA)
    fit_models["B"] = meta_from_fit("B", fitB, "XB", sel["B"], dtr["XB"], pen_for("XB", fitB, sel["B"]), tB)
    fit_models["C"] = meta_from_fit("C", fitC, designC, sel["C"], dtr[designC], pen_for(designC, fitC, sel["C"]), tC)
    fit_models["D"] = meta_from_fit("D", fitD, designD, sel["D"], dtr[designD], pen_for(designD, fitD, sel["D"]), tD)
    if sel["F"]["family"] == "A":
        fitF, designF, selF = fitA, "XA", {"model": "F", "family": "A", "lambda": sel["A"]["lambda"], "val_nll": sel["A"]["val_nll"]}
        fit_models["F"] = meta_from_fit("F", fitF, designF, selF, dtr["XA"], pen_for("XA", fitA, sel["A"]), 0.0, reused=True)
    else:
        fitF, designF, selF = fitB, "XB", {"model": "F", "family": "B", "lambda": sel["B"]["lambda"], "val_nll": sel["B"]["val_nll"]}
        fit_models["F"] = meta_from_fit("F", fitF, designF, selF, dtr["XB"], pen_for("XB", fitB, sel["B"]), 0.0, reused=True)
    fits_for_pred = {"U1": (fitU1, "Z1"), "U2": (fitU2, "Z2"), "A": (fitA, "XA"), "B": (fitB, "XB"),
                     "C": (fitC, designC), "D": (fitD, designD), "F": (fitF, designF)}
    if matched:
        fitAM, tAM = get_shared("XA", sel["A_matched"]["lambda"], "A_matched")
        fitBM, tBM = get_shared("XB", sel["B_matched"]["lambda"], "B_matched")
        fit_models["A_matched"] = meta_from_fit("A_matched", fitAM, "XA", sel["A_matched"], dtr["XA"], pen_for("XA", fitAM, sel["A_matched"]), tAM)
        fit_models["B_matched"] = meta_from_fit("B_matched", fitBM, "XB", sel["B_matched"], dtr["XB"], pen_for("XB", fitBM, sel["B_matched"]), tBM)
        if sel["F_matched"]["family"] == "A":
            fitFM, designFM = fitAM, "XA"
            selFM = {"model": "F_matched", "family": "A", "lambda": sel["A_matched"]["lambda"], "val_nll": sel["A_matched"]["val_nll"]}
            fit_models["F_matched"] = meta_from_fit("F_matched", fitFM, designFM, selFM, dtr["XA"], pen_for("XA", fitAM, sel["A_matched"]), 0.0, reused=True)
        else:
            fitFM, designFM = fitBM, "XB"
            selFM = {"model": "F_matched", "family": "B", "lambda": sel["B_matched"]["lambda"], "val_nll": sel["B_matched"]["val_nll"]}
            fit_models["F_matched"] = meta_from_fit("F_matched", fitFM, designFM, selFM, dtr["XB"], pen_for("XB", fitBM, sel["B_matched"]), 0.0, reused=True)
        fits_for_pred["A_matched"] = (fitAM, "XA"); fits_for_pred["B_matched"] = (fitBM, "XB")
        fits_for_pred["F_matched"] = (fitFM, designFM)
    outer_fit_cpu_s = float(time.process_time() - t_out_start)
    # Predictions and interaction decomposition
    tp = time.process_time(); tw = time.time()
    arrays: dict[str, np.ndarray] = {
        "eval_indices": ev_idx.astype(np.int32), "y": y_ev.astype(np.int8),
        "groups": g_ev.astype("U"),
    }
    interaction_meta: dict[str, dict[str, Any]] = {}
    for name, (fit, dkey) in fits_for_pred.items():
        if fit["kind"] == "shared":
            eta = m.predict_eta(fit, X=dev[dkey])
        else:
            eta = m.predict_eta(fit, XB=dev["XB"])
        if K == 2:
            eta = np.asarray(eta, dtype=np.float64).reshape(-1)
        else:
            eta = np.asarray(eta, dtype=np.float64)
        arrays[f"eta__{name}"] = eta
        if name in ("B", "C", "D", "B_matched"):
            comp = _fit_components(fit, dim, K, dev["XA"], dev["Xint"])
            noint_eta = comp["eta_no_int"]
            if K == 2:
                noint_eta = np.asarray(noint_eta, dtype=np.float64).reshape(-1)
                if not np.allclose(comp["eta_full"], eta, rtol=0, atol=1e-8):
                    raise RuntimeError(f"Component full mismatch {name}")
            else:
                if not np.allclose(comp["eta_full"], eta, rtol=0, atol=1e-8):
                    raise RuntimeError(f"Component full mismatch {name}")
            arrays[f"noint_eta__{name}"] = np.asarray(noint_eta, dtype=np.float64)
            interaction_meta[name] = {
                "interaction_rms_centered": comp["interaction_rms_centered"],
                "additive_rms_centered": comp["additive_rms_centered"],
                "intercept_centered_rms": comp["intercept_centered_rms"],
                "full_rms_centered": comp["full_rms_centered"],
                "interaction_rms_fraction": float(comp["interaction_rms_centered"] / max(1e-15, comp["full_rms_centered"])),
            }
    prediction_cpu_s = float(time.process_time() - tp); prediction_wall_s = float(time.time() - tw)
    total_cpu_s = float(time.process_time() - tc0)
    fallback_counts = dict(collections.Counter(str(r.get("type", "unknown")) for r in fallback_records))
    # Selection validation matrices stored compactly for verification.
    return {
        "status": "complete", "job_key": job["job_key"], "task": task, "dataset": data["dataset"],
        "fold": fold, "seed": int(job["seed"]), "dim": dim, "budget_pct": budget, "variant": variant,
        "matched_enabled": matched, "K": K, "class_names": task_class_names,
        "n_eval": int(ev_idx.size), "n_eval_groups": len(eval_groups), "n_train": int(tr_idx.size),
        "n_train_groups": len(train_sel), "n_train_selected_groups": len(train_sel),
        "n_inner_validation_groups": int(n_inner_val_groups),
        "selected": sel, "fit_assembled": fit_models, "interaction_meta": interaction_meta,
        "stats": stats, "fallback_record_counts_by_type": fallback_counts,
        "fit_count_inner": int(fit_count_inner),
        "selection_validation_losses": {
            "lambda_grid": lam_grid, "U1": val_U1.tolist(), "U2": val_U2.tolist(),
            "A": val_A.tolist(), "B": val_B.tolist(), "C_matrix": matC.tolist(), "D_matrix": matD.tolist(),
            **({"matched_grid": matched_grid, "A_matched": val_MA.tolist(), "B_matched": val_MB.tolist()} if matched else {}),
        },
        "prep_meta": {"inner_last": prep_meta, "outer": outer_prep_meta},
        "timing": {"inner_selection_cpu_s": inner_selection_cpu_s, "outer_refit_cpu_s": outer_fit_cpu_s,
                   "prediction_cpu_s": prediction_cpu_s, "prediction_wall_s": prediction_wall_s,
                   "job_total_cpu_s": total_cpu_s, "job_wall_s": float(time.time() - t0)},
        "arrays": arrays,
    }


def _job_paths(job_key: str) -> tuple[Path, Path]:
    d = c.stage() / "experiments_v1/jobs"
    return d / f"{job_key}.npz", d / f"{job_key}.json"


def _valid_cached_job(job: dict[str, Any]) -> bool:
    npz, js = _job_paths(job["job_key"])
    if not (npz.is_file() and js.is_file()):
        return False
    try:
        meta = c.read_json(js)
        return (meta.get("status") == "complete" and meta.get("job_key") == job["job_key"] and
                meta.get("npz_sha256") == c.sha_file(npz) and
                meta.get("task") == job["task"] and int(meta.get("fold", -1)) == int(job["fold"]) and
                int(meta.get("dim", -1)) == int(job["dim"]) and int(meta.get("budget_pct", -1)) == int(job["budget_pct"]) and
                meta.get("variant") == job["variant"] and bool(meta.get("matched_enabled")) == bool(job["matched"]))
    except Exception:
        return False


def _worker_entry(job: dict[str, Any]) -> dict[str, Any]:
    try:
        if _valid_cached_job(job):
            return {"job_key": job["job_key"], "status": "cached", "cpu_s": 0.0}
        t0 = time.process_time()
        res = _run_job_core(job)
        arrays = res.pop("arrays")
        npz, js = _job_paths(job["job_key"])
        npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez(npz, **arrays)
        res["npz_sha256"] = c.sha_file(npz); res["npz_bytes"] = npz.stat().st_size
        res["job_cpu_reported_s"] = float(time.process_time() - t0)
        # add array hashes for compact provenance
        res["array_hashes"] = {k: c.arr_sha(v) for k, v in arrays.items()}
        c.write_json(js, res)
        return {"job_key": job["job_key"], "status": "complete", "cpu_s": float(time.process_time() - t0),
                "json_path": str(js), "npz_path": str(npz)}
    except Exception as e:
        faildir = c.stage() / "experiments_v1/failures"; faildir.mkdir(parents=True, exist_ok=True)
        n = 1
        while (faildir / f"{job['job_key']}__attempt{n}.log").exists():
            n += 1
        fp = faildir / f"{job['job_key']}__attempt{n}.log"
        fp.write_text(traceback.format_exc(), encoding="utf-8")
        return {"job_key": job["job_key"], "status": "failed", "error": repr(e), "failure_log": str(fp), "cpu_s": 0.0}


def build_jobs(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    jobs = []
    for task in c.DATASET_TASKS:
        for fold in range(c.OUTER_FOLDS):
            seed = int(c.SEEDS[fold])
            for dim in cfg["design"]["dims"]:
                for budget in cfg["design"]["budget_pcts"]:
                    matched = bool(int(budget) == 100 and task in c.DATASET_TASKS)
                    jk = f"{task}__fold{fold}__d{dim}__n{budget}__raw"
                    jobs.append({"job_key": jk, "task": task, "fold": fold, "seed": seed, "dim": int(dim),
                                 "budget_pct": int(budget), "variant": "raw_centered_pca", "matched": matched})
                # block_zscore sensitivity at budget 100
                jk = f"{task}__fold{fold}__d{dim}__n100__zscore"
                jobs.append({"job_key": jk, "task": task, "fold": fold, "seed": seed, "dim": int(dim),
                             "budget_pct": 100, "variant": "block_zscore_pca", "matched": False})
    return jobs


def _init_globals(data: dict[str, dict[str, Any]], splits: dict[str, Any], cfg: dict[str, Any]) -> None:
    global _DATA_CACHE, _SPLITS, _CONFIG
    _DATA_CACHE = data; _SPLITS = splits; _CONFIG = cfg


def load_all_data() -> dict[str, dict[str, Any]]:
    out = {}
    prep = c.stage() / "prepared"
    for task in c.DATASET_TASKS:
        d = data_mod.load_task(task, prep)
        groups = d["groups"]; g_to_idx: dict[str, np.ndarray] = {}
        idx_by_g: dict[str, list[int]] = collections.defaultdict(list)
        for i, g in enumerate(groups.tolist()):
            idx_by_g[str(g)].append(i)
        for g, ids in idx_by_g.items():
            g_to_idx[g] = np.asarray(ids, dtype=np.int64)
        d["group_to_indices"] = g_to_idx
        d["K"] = len(d["class_names"])
        out[task] = d
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    stage = c.stage()
    cfg = c.read_json(c.config_path())
    freeze = c.read_json(c.PUBLIC_RECEIPT_DIR / "A2S5_PROTOCOL_FREEZE_RECEIPT.json")
    if freeze["status"] != "A2S5_PROTOCOL_FROZEN_BEFORE_REAL_OUTCOME_SCORING" or not freeze["all_checks_passed"]:
        raise RuntimeError("A2-S5 protocol freeze not verified")
    if c.sha_file(c.config_path()) != freeze["frozen_config_sha256"]:
        raise RuntimeError("Frozen config hash mismatch")
    splits_path = stage / "prepared/splits_private_v1.json"
    if c.sha_file(splits_path) != freeze["split_manifest_private_sha256"]:
        raise RuntimeError("Split manifest hash mismatch")
    splits = c.read_json(splits_path)
    data = load_all_data()
    jobs = build_jobs(cfg)
    if args.limit > 0:
        jobs = jobs[:args.limit]
    # verify every job references existing split exactly
    for j in jobs:
        f = splits["datasets"][j["task"]]["outer_folds"][int(j["fold"])]["budgets"][str(j["budget_pct"])]
        if not f["selected_train_groups"]:
            raise RuntimeError("Bad split")
    if args.dry_run:
        print(json.dumps({"jobs": len(jobs), "workers": args.workers, "tasks": list(c.DATASET_TASKS)}))
        return
    _init_globals(data, splits, cfg)
    jobs_dir = stage / "experiments_v1/jobs"; jobs_dir.mkdir(parents=True, exist_ok=True)
    pending = [j for j in jobs if not _valid_cached_job(j)]
    print(f"total_jobs={len(jobs)} cached={len(jobs)-len(pending)} pending={len(pending)} workers={args.workers}", flush=True)
    results = []; t_start = time.time(); cpu_sum = 0.0
    progress_path = stage / "experiments_v1/progress_private_v1.json"
    if pending:
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=args.workers) as pool:
            for i, res in enumerate(pool.imap_unordered(_worker_entry, pending, chunksize=1), 1):
                results.append(res); cpu_sum += float(res.get("cpu_s", 0.0))
                if res["status"] == "failed":
                    print("FAILED", res, flush=True)
                if i % 10 == 0 or i == len(pending):
                    elapsed = time.time() - t_start
                    c.write_json(progress_path, {"completed": i, "pending_total": len(pending),
                                                 "job_cpu_sum_s": cpu_sum, "elapsed_wall_s": elapsed,
                                                 "failed": sum(1 for r in results if r["status"] == "failed")})
                    print(f"progress {i}/{len(pending)} cpu={cpu_sum:.1f}s wall={elapsed:.1f}s failed={sum(1 for r in results if r['status'] == 'failed')}", flush=True)
                if float(cpu_sum) > (48.0 - 8.0) * 3600.0:
                    print("RESOURCE_GUARD triggered; terminating remaining workers", flush=True)
                    pool.terminate(); break
    # validate all job outputs now
    invalid = [j["job_key"] for j in jobs if not _valid_cached_job(j)]
    job_meta = []
    total_cpu_jobs = 0.0; total_fit_inner = 0; total_fits_outer = 0
    for j in jobs:
        npz, js = _job_paths(j["job_key"])
        if js.is_file():
            mm = c.read_json(js)
            total_cpu_jobs += float(mm.get("timing", {}).get("job_total_cpu_s", 0.0))
            total_fit_inner += int(mm.get("fit_count_inner", 0) or 0)
            total_fits_outer += len(mm.get("fit_assembled", {}))
            job_meta.append({"job_key": j["job_key"], "json_sha256": c.sha_file(js), "npz_sha256": mm.get("npz_sha256"),
                             "npz_bytes": mm.get("npz_bytes"), "cpu_s": mm.get("timing", {}).get("job_total_cpu_s")})
    run_manifest = {
        "schema_version": "paper_a_a2s5_experiment_run_manifest_private_v1",
        "date": "2026-12-22", "starting_head": c.EXPECTED_HEAD,
        "frozen_config_sha256": freeze["frozen_config_sha256"],
        "split_manifest_private_sha256": freeze["split_manifest_private_sha256"],
        "jobs_total": len(jobs), "jobs_valid": len(jobs) - len(invalid), "invalid_jobs": invalid,
        "jobs_cached_before_run": len(jobs) - len(pending),
        "all_jobs_complete": len(invalid) == 0,
        "attempts_this_run": results,
        "sum_job_cpu_s": total_cpu_jobs, "sum_job_cpu_hours": total_cpu_jobs / 3600.0,
        "sum_inner_selection_fits": total_fit_inner,
        "sum_outer_fit_models": total_fits_outer,
        "run_wall_s": float(time.time() - t_start),
        "job_meta": job_meta,
    }
    manifest_path = stage / "experiments_v1/run_manifest_private_v1.json"
    c.write_json(manifest_path, run_manifest)
    print(json.dumps({"jobs_total": len(jobs), "invalid": len(invalid), "sum_job_cpu_hours": total_cpu_jobs / 3600.0,
                      "run_wall_s": run_manifest["run_wall_s"], "manifest_sha256": c.sha_file(manifest_path)}, indent=2))
    if invalid:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
