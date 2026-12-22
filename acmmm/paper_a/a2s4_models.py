"""A2-S4 multimodal fusion/readout models.

Generalizes the verified A2-S3R summed-NLL, unpenalized-intercept, isotropic-L2
objectives to multinomial K-class logistic regression while reusing A2-S3R
binary learners directly for synergy. Implements:
  U1/U2 unimodal logistic probes
  A additive shared-L2
  B full bilinear shared-L2
  C separate additive/interaction L2 with exact infinity additive fallback
  D separate additive/interaction L2 excluding infinity
  E approximate nonconvex rank-constrained bilinear (ranks 1,4; deterministic
    SVD-of-B and random multistart, gradient/convergence checked; explicitly
    approximate, not certified global exact rank-constrained fitting)
  F training-only CV selection between A and B (selection comparator over
    precomputed A/B candidate losses).

No external data or checkpoints are used here.
"""

from __future__ import annotations

import hashlib
import math
import warnings
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.sparse.linalg import LinearOperator, cg
from scipy.special import expit, logsumexp, softmax

from acmmm.paper_a import a2s3r_common as r3r

GRAD_TOL = 1e-4
MULTI_GTOL = 1e-8
MULTI_MAXITER = 2000
MULTI_MAXLS = 50
RANK_GTOL = 1e-4  # L-BFGS-B stops at the frozen gradient acceptance tolerance
RANK_MAXITER = 1200
RANK_MAXLS = 60
RANK_RELAXED_GRAD_TOL = 5e-2  # documented fallback acceptance for approximate nonconvex rank fits


def _new_stats() -> dict[str, Any]:
    return {"n_fits": 0, "sum_iterations": 0, "max_iterations": 0, "max_grad_inf": 0.0,
            "single_class_fallbacks": 0, "solver_fallbacks": 0, "warm_start_fits": 0, "cold_start_fits": 0,
            "sum_iterations_warm": 0, "sum_iterations_cold": 0}


def _update_stats(stats: dict[str, Any] | None, *, n_iter: int, grad_inf: float, fallback: bool = False,
                  solver_fallback: bool = False, warm: bool = False) -> None:
    if stats is None:
        return
    stats["n_fits"] = int(stats.get("n_fits", 0)) + 1
    stats["sum_iterations"] = int(stats.get("sum_iterations", 0)) + int(n_iter)
    stats["max_iterations"] = max(int(stats.get("max_iterations", 0)), int(n_iter))
    stats["max_grad_inf"] = max(float(stats.get("max_grad_inf", 0.0)), float(grad_inf))
    if fallback:
        stats["single_class_fallbacks"] = int(stats.get("single_class_fallbacks", 0)) + 1
    if solver_fallback:
        stats["solver_fallbacks"] = int(stats.get("solver_fallbacks", 0)) + 1
    if "warm_start_fits" in stats:
        if warm:
            stats["warm_start_fits"] = int(stats.get("warm_start_fits", 0)) + 1
            stats["sum_iterations_warm"] = int(stats.get("sum_iterations_warm", 0)) + int(n_iter)
        else:
            stats["cold_start_fits"] = int(stats.get("cold_start_fits", 0)) + 1
            stats["sum_iterations_cold"] = int(stats.get("sum_iterations_cold", 0)) + int(n_iter)


def merge_stats(dest: dict[str, Any], src: dict[str, Any]) -> None:
    for k in ("n_fits", "sum_iterations", "max_iterations", "single_class_fallbacks", "solver_fallbacks",
              "warm_start_fits", "cold_start_fits", "sum_iterations_warm", "sum_iterations_cold"):
        if k in src or k in dest:
            if k == "max_iterations":
                dest[k] = max(int(dest.get(k, 0)), int(src.get(k, 0)))
            else:
                dest[k] = int(dest.get(k, 0)) + int(src.get(k, 0))
    dest["max_grad_inf"] = max(float(dest.get("max_grad_inf", 0.0)), float(src.get("max_grad_inf", 0.0)))


# ---------------- multinomial/shared objective ----------------

def multiclass_obj_grad(X: np.ndarray, y: np.ndarray, W: np.ndarray, b: np.ndarray,
                        pen: np.ndarray, K: int) -> tuple[float, np.ndarray, np.ndarray]:
    """Sum cross-entropy + 0.5*sum_feature pen_j ||W_j||_F^2; unpenalized intercepts b."""
    X = np.asarray(X, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    W = np.asarray(W, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    n, p = X.shape
    eta = X @ W + b[None, :]
    nll = float(np.sum(logsumexp(eta, axis=1) - eta[np.arange(n), y]))
    P = softmax(eta, axis=1)
    R = P.copy()
    R[np.arange(n), y] -= 1.0
    obj = nll + 0.5 * float(np.sum(pen[:, None] * (W * W)))
    gW = X.T @ R + pen[:, None] * W
    gb = np.sum(R, axis=0)
    return float(obj), gW, gb


def _multiclass_diag_scale(X: np.ndarray, pen: np.ndarray) -> np.ndarray:
    var = np.maximum(np.var(np.asarray(X, dtype=np.float64), axis=0), 1e-6)
    return 1.0 / np.sqrt(np.asarray(pen, dtype=np.float64) + 0.25 * X.shape[0] * var)


def _newton_cg_polish_multiclass(X: np.ndarray, y: np.ndarray, W: np.ndarray, b: np.ndarray,
                                  pen: np.ndarray, K: int, *, target_grad: float = 1e-7,
                                  max_steps: int = 240) -> dict[str, Any]:
    """Deterministic matrix-free damped Newton-CG polish for the convex multiclass L2 objective.

    Fixes the softmax intercept-shift null direction by setting b[0]=0, solves
    Hessian steps with diagonal-preconditioned conjugate gradients, and uses
    Armijo backtracking on the exact original objective. Only used when the
    primary L-BFGS-B iterate is above the frozen gradient acceptance tolerance.
    """
    X = np.asarray(X, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    pen = np.asarray(pen, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64).copy(); b = np.asarray(b, dtype=np.float64).copy()
    n, p = X.shape
    if K > 1:
        b = b - b[0]
    steps = 0; cg_iters_total = 0; line_search_evals = 0; cg_failures = 0
    obj, gW, gb = multiclass_obj_grad(X, y, W, b, pen, K)
    grad_inf = float(max(np.max(np.abs(gW)), np.max(np.abs(gb))))
    for _ in range(max_steps):
        if not np.isfinite(obj) or not np.isfinite(grad_inf) or grad_inf <= target_grad:
            break
        g_free = np.concatenate([gW.ravel(), gb[1:]])
        eta = X @ W + b[None, :]
        P = softmax(eta, axis=1)
        A_diag = P * (1.0 - P)
        diag_W = (X * X).T @ A_diag + pen[:, None]
        diag_b = np.sum(A_diag, axis=0)[1:]
        diag = np.concatenate([diag_W.ravel(), diag_b])
        diag = np.maximum(diag, 1e-14)
        inv_diag = 1.0 / diag

        def hv(v: np.ndarray) -> np.ndarray:
            Wd = v[:p * K].reshape(p, K)
            bd = np.zeros(K, dtype=np.float64)
            bd[1:] = v[p * K:]
            dEta = X @ Wd + bd[None, :]
            sdot = np.sum(P * dEta, axis=1, keepdims=True)
            dR = P * (dEta - sdot)
            HWd = X.T @ dR + pen[:, None] * Wd
            Hbd = np.sum(dR, axis=0)[1:]
            return np.concatenate([HWd.ravel(), Hbd])

        Aop = LinearOperator((g_free.size, g_free.size), matvec=hv, dtype=np.float64)
        Mop = LinearOperator((g_free.size, g_free.size), matvec=lambda v: inv_diag * v, dtype=np.float64)
        try:
            d_free, info = cg(Aop, -g_free, M=Mop, rtol=1e-7, atol=0.0, maxiter=250)
        except TypeError:
            d_free, info = cg(Aop, -g_free, M=Mop, tol=1e-7, atol=0.0, maxiter=250)
        cg_iters_total += 1
        if not np.all(np.isfinite(d_free)) or float(np.dot(g_free, d_free)) >= 0.0:
            cg_failures += 1
            d_free = -inv_diag * g_free
            if float(np.dot(g_free, d_free)) >= 0.0:
                break
        dW = d_free[:p * K].reshape(p, K)
        db = np.zeros(K, dtype=np.float64); db[1:] = d_free[p * K:]
        gdot = float(np.dot(g_free, d_free))
        alpha = 1.0
        accepted = False
        for _ls in range(35):
            line_search_evals += 1
            Wn = W + alpha * dW; bn = b + alpha * db
            objn, gWn, gbn = multiclass_obj_grad(X, y, Wn, bn, pen, K)
            if np.isfinite(objn) and objn <= obj + 1e-4 * alpha * gdot:
                W, b, obj, gW, gb = Wn, bn, float(objn), gWn, gbn
                steps += 1
                accepted = True
                grad_inf = float(max(np.max(np.abs(gW)), np.max(np.abs(gb))))
                break
            alpha *= 0.5
        if not accepted:
            break
    return {"W": W, "b": b, "objective": float(obj), "grad_inf": float(grad_inf),
            "steps": int(steps), "cg_iters_total": int(cg_iters_total),
            "line_search_evals": int(line_search_evals), "cg_failures": int(cg_failures)}


def _fit_multiclass_scipy(X: np.ndarray, y: np.ndarray, pen: np.ndarray, K: int, *,
                          gtol: float = MULTI_GTOL, maxiter: int = MULTI_MAXITER,
                          x0: dict[str, Any] | None = None) -> dict[str, Any]:
    """General per-feature L2 penalty multinomial logistic via diagonally preconditioned L-BFGS-B.

    The optimizer variable is u with w = S u, S_i = 1/sqrt(pen_i + 0.25*n*var_i);
    this is an exact invertible reparameterization of the original objective and
    returned coefficients/gradient are in the original feature coordinates.
    """
    X = np.asarray(X, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    n, p = X.shape
    pen = np.asarray(pen, dtype=np.float64)
    if pen.shape != (p,):
        raise ValueError("penalty vector shape mismatch")
    S = _multiclass_diag_scale(X, pen)
    Xt = X * S[None, :]
    pen_u = pen * S * S
    if x0 is not None and np.asarray(x0.get("coef_add")).shape == (p, K):
        theta0 = np.concatenate([(np.asarray(x0["coef_add"], dtype=np.float64) / S[:, None]).ravel(),
                                 np.asarray(x0["intercept"], dtype=np.float64)])
        used_warm = True
    else:
        theta0 = np.zeros(p * K + K, dtype=np.float64)
        used_warm = False

    def fun(theta: np.ndarray) -> tuple[float, np.ndarray]:
        U = theta[:p * K].reshape(p, K)
        b = theta[p * K:]
        obj, gU, gb = multiclass_obj_grad(Xt, y, U, b, pen_u, K)
        return obj, np.concatenate([gU.ravel(), gb])

    res = minimize(fun, theta0, method="L-BFGS-B", jac=True,
                   options={"gtol": float(gtol), "ftol": 0.0, "maxiter": int(maxiter), "maxls": MULTI_MAXLS})
    theta = np.asarray(res.x, dtype=np.float64)
    if not np.all(np.isfinite(theta)):
        raise RuntimeError("Nonfinite multiclass solution")
    U = theta[:p * K].reshape(p, K); b = theta[p * K:]
    W = U * S[:, None]
    obj, gW, gb = multiclass_obj_grad(X, y, W, b, pen, K)
    grad_inf = float(max(np.max(np.abs(gW)), np.max(np.abs(gb))))
    solver_used = "scipy_lbfgsb_multiclass_preconditioned"
    nit_total = int(getattr(res, "nit", -1))
    polish_info = None
    if not np.isfinite(obj) or not np.isfinite(grad_inf) or grad_inf > GRAD_TOL:
        if np.all(np.isfinite(W)) and np.all(np.isfinite(b)) and np.isfinite(obj):
            polish_info = _newton_cg_polish_multiclass(X, y, W, b, pen, K)
            W = polish_info["W"]; b = polish_info["b"]
            obj = float(polish_info["objective"]); grad_inf = float(polish_info["grad_inf"])
            nit_total += int(polish_info["steps"]) * 1
            solver_used = "scipy_lbfgsb_multiclass_preconditioned_plus_newton_cg_polish"
    if not np.isfinite(obj) or not np.isfinite(grad_inf) or grad_inf > GRAD_TOL:
        raise RuntimeError(f"Multiclass scipy fit failed success={res.success} msg={res.message} grad={grad_inf} obj={obj}")
    return {"intercept": b, "coef_add": W, "coef_int": np.zeros((0, K)), "objective": float(obj),
            "grad_inf": grad_inf, "n_iter": int(nit_total),
            "fallback_single_class": False, "solver_used": solver_used,
            "warm_start_used": used_warm, "scipy_success_flag": bool(res.success),
            "scipy_message": str(res.message), "newton_cg_polish_info": polish_info}


def _fit_multiclass_sklearn(X: np.ndarray, y: np.ndarray, pen: np.ndarray, K: int) -> dict[str, Any]:
    from sklearn.linear_model import LogisticRegression
    X = np.asarray(X, dtype=np.float64); pen = np.asarray(pen, dtype=np.float64)
    lam_ref = float(np.max(pen))
    scale = np.sqrt(lam_ref / pen)
    Xs = X * scale[None, :]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf = LogisticRegression(C=1.0 / lam_ref, solver="lbfgs", fit_intercept=True,
                                 tol=1e-10, max_iter=5000, random_state=0)
        clf.fit(Xs, y)
    coef = np.asarray(clf.coef_, dtype=np.float64)
    if coef.shape[0] != K:
        raise RuntimeError(f"Unexpected sklearn multiclass coef shape {coef.shape}")
    U = coef.T.copy()
    W = U * scale[:, None]
    b = np.asarray(clf.intercept_, dtype=np.float64).ravel()
    obj, gW, gb = multiclass_obj_grad(X, y, W, b, pen, K)
    grad_inf = float(max(np.max(np.abs(gW)), np.max(np.abs(gb))))
    solver_used = "sklearn_lbfgs_multiclass_fallback"
    nit_total = int(np.asarray(clf.n_iter_).ravel()[0])
    polish_info = None
    if np.isfinite(obj) and grad_inf > GRAD_TOL:
        polish_info = _newton_cg_polish_multiclass(X, y, W, b, pen, K)
        W = polish_info["W"]; b = polish_info["b"]
        obj = float(polish_info["objective"]); grad_inf = float(polish_info["grad_inf"])
        nit_total += int(polish_info["steps"])
        solver_used = "sklearn_lbfgs_multiclass_fallback_plus_newton_cg_polish"
    if not np.isfinite(obj) or grad_inf > GRAD_TOL:
        raise RuntimeError(f"Multiclass sklearn fallback validation failed: obj={obj} grad={grad_inf}")
    return {"intercept": b, "coef_add": W, "coef_int": np.zeros((0, K)), "objective": float(obj),
            "grad_inf": grad_inf, "n_iter": int(nit_total),
            "fallback_single_class": False, "solver_used": solver_used,
            "warm_start_used": False, "newton_cg_polish_info": polish_info}


_SVD_CACHE: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
_SVD_CACHE_ORDER: list[str] = []


def _cached_svd(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    Xc = np.ascontiguousarray(X, dtype=np.float64)
    key = hashlib.sha256(Xc.tobytes()).hexdigest()
    if key in _SVD_CACHE:
        return _SVD_CACHE[key]
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    _SVD_CACHE[key] = (U, s, Vt)
    _SVD_CACHE_ORDER.append(key)
    if len(_SVD_CACHE_ORDER) > 12:
        old = _SVD_CACHE_ORDER.pop(0)
        _SVD_CACHE.pop(old, None)
    return U, s, Vt


def _fit_multiclass_svd_whitened(X: np.ndarray, y: np.ndarray, pen: np.ndarray, K: int, *,
                                 x0: dict[str, Any] | None = None) -> dict[str, Any]:
    X = np.asarray(X, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    pen = np.asarray(pen, dtype=np.float64)
    n, p = X.shape
    equal = bool(np.all(pen == pen[0]))
    if equal:
        U, sv, Vt = _cached_svd(X)
        Xeff = U * sv[None, :]
        pen_eff = np.full(sv.size, float(pen[0]), dtype=np.float64)
        sqrt_pen = None
    else:
        sqrt_pen = np.sqrt(pen)
        Xs = X / sqrt_pen[None, :]
        U, sv, Vt = np.linalg.svd(Xs, full_matrices=False)
        Xeff = U * sv[None, :]
        pen_eff = np.ones(sv.size, dtype=np.float64)
    x0_red = None
    if x0 is not None and np.asarray(x0.get("coef_add")).shape == (p, K):
        W0 = np.asarray(x0["coef_add"], dtype=np.float64)
        b0 = np.asarray(x0["intercept"], dtype=np.float64)
        if equal:
            A0 = Vt @ W0
        else:
            A0 = Vt @ (sqrt_pen[:, None] * W0)
        x0_red = {"coef_add": A0, "intercept": b0}

    def map_coef(A: np.ndarray) -> np.ndarray:
        if equal:
            return Vt.T @ A
        return (Vt.T @ A) / sqrt_pen[:, None]

    res = _fit_multiclass_scipy(Xeff, y, pen_eff, K, x0=x0_red)
    A = np.asarray(res["coef_add"], dtype=np.float64)
    b = np.asarray(res["intercept"], dtype=np.float64)
    W = map_coef(A)
    obj, gW, gb = multiclass_obj_grad(X, y, W, b, pen, K)
    grad_inf = float(max(np.max(np.abs(gW)), np.max(np.abs(gb))))
    extra_info = None
    if not np.isfinite(obj) or not np.isfinite(grad_inf) or grad_inf > GRAD_TOL:
        pol = _newton_cg_polish_multiclass(Xeff, y, A, b, pen_eff, K, target_grad=1e-7, max_steps=240)
        A = np.asarray(pol["W"], dtype=np.float64); b = np.asarray(pol["b"], dtype=np.float64)
        W = map_coef(A)
        obj, gW, gb = multiclass_obj_grad(X, y, W, b, pen, K)
        grad_inf = float(max(np.max(np.abs(gW)), np.max(np.abs(gb))))
        extra_info = pol
    if not np.isfinite(obj) or not np.isfinite(grad_inf) or grad_inf > GRAD_TOL:
        raise RuntimeError(f"SVD-whitened multiclass fit failed grad={grad_inf} obj={obj}")
    out = dict(res)
    out.update({
        "intercept": b, "coef_add": W, "coef_int": np.zeros((0, K)), "objective": float(obj),
        "grad_inf": grad_inf, "solver_used": str(res.get("solver_used", "scipy_lbfgsb")) + "_svd_whitened",
        "svd_shape": [int(n), int(p), int(sv.size)], "svd_whitened_common_penalty": equal,
    })
    if extra_info is not None:
        out["svd_extra_newton_polish"] = {k: extra_info[k] for k in ("steps", "objective", "grad_inf", "cg_failures")}
    return out


def fit_shared_model(X: np.ndarray, y: np.ndarray, lam: float, K: int, *,
                     stats: dict[str, Any] | None = None,
                     fallback_records: list[dict[str, Any]] | None = None,
                     context: dict[str, Any] | None = None,
                     x0: dict[str, Any] | None = None,
                     warm: bool = False) -> dict[str, Any]:
    """Shared isotropic L2 multinomial/binary logistic fit on slopes X."""
    X = np.asarray(X, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    if K == 2:
        # Reuse verified A2-S3R binary learner and selection infrastructure directly.
        f = r3r.fit_ab_stable(X, y, float(lam), stats, fallback_records, context)
        return {"kind": "shared", "K": 2, "p_add": X.shape[1], "p_int": 0,
                "intercept": float(f["intercept"]), "coef_add": np.asarray(f["coef"], dtype=np.float64).copy(),
                "coef_int": np.zeros(0, dtype=np.float64), "objective": float(f["objective"]),
                "grad_inf": float(f["grad_inf"]), "n_iter": int(f["n_iter"]),
                "fallback_single_class": bool(f.get("fallback_single_class", False)),
                "solver_used": f.get("solver_used", "sklearn_lbfgs_binary"),
                "warm_start_used": False}
    n, p = X.shape
    pen = np.full(p, float(lam), dtype=np.float64)
    uniq = np.unique(y)
    if uniq.size < K:
        counts = np.bincount(y, minlength=K).astype(np.float64)
        b = np.log((counts + 1.0) / (n + K))
        W = np.zeros((p, K), dtype=np.float64)
        obj, gW, gb = multiclass_obj_grad(X, y, W, b, pen, K)
        grad_inf = float(max(np.max(np.abs(gW)), np.max(np.abs(gb))))
        _update_stats(stats, n_iter=0, grad_inf=grad_inf, fallback=True, warm=False)
        return {"kind": "shared", "K": K, "p_add": p, "p_int": 0, "intercept": b, "coef_add": W,
                "coef_int": np.zeros((0, K)), "objective": float(obj), "grad_inf": grad_inf, "n_iter": 0,
                "fallback_single_class": True, "solver_used": "single_class_fallback", "warm_start_used": False}
    used_warm = bool(warm and x0 is not None and x0.get("kind") == "shared" and np.asarray(x0.get("coef_add")).shape == (p, K))
    last_err: Any = None
    if used_warm:
        try:
            f = _fit_multiclass_svd_whitened(X, y, pen, K, x0=x0)
            f["warm_start_used"] = True
            _update_stats(stats, n_iter=int(f["n_iter"]), grad_inf=float(f["grad_inf"]), warm=True)
            f.update({"kind": "shared", "K": K, "p_add": p, "p_int": 0})
            return f
        except RuntimeError as exc:
            last_err = exc
    try:
        f = _fit_multiclass_svd_whitened(X, y, pen, K, x0=None)
        f["warm_start_used"] = False
        _update_stats(stats, n_iter=int(f["n_iter"]), grad_inf=float(f["grad_inf"]), warm=False)
        f.update({"kind": "shared", "K": K, "p_add": p, "p_int": 0})
        return f
    except RuntimeError as exc_cold:
        last_err = exc_cold
    try:
        f = _fit_multiclass_scipy(X, y, pen, K, gtol=min(1e-9, MULTI_GTOL * 0.1), maxiter=max(4000, MULTI_MAXITER), x0=None)
        _update_stats(stats, n_iter=int(f["n_iter"]), grad_inf=float(f["grad_inf"]), solver_fallback=True, warm=False)
        f.update({"kind": "shared", "K": K, "p_add": p, "p_int": 0})
        return f
    except RuntimeError as exc_tight:
        last_err = exc_tight
    try:
        f = _fit_multiclass_sklearn(X, y, pen, K)
        _update_stats(stats, n_iter=int(f["n_iter"]), grad_inf=float(f["grad_inf"]), solver_fallback=True, warm=False)
        if fallback_records is not None:
            fallback_records.append({"type": "solver_fallback_multiclass_to_sklearn_lbfgs",
                                     "context": context or {}, "lambda": float(lam), "K": int(K),
                                     "scipy_error": str(last_err).splitlines()[0] if str(last_err) else "",
                                     "grad_inf": float(f["grad_inf"]), "objective": float(f["objective"])})
        f.update({"kind": "shared", "K": K, "p_add": p, "p_int": 0})
        return f
    except RuntimeError as exc_final:
        raise RuntimeError(f"All shared multiclass solvers failed: scipy={last_err}; sklearn={exc_final}") from exc_final


def fit_separate_model(XA: np.ndarray, Xint: np.ndarray, y: np.ndarray, lam_add: float, lam_int: float, K: int, *,
                       stats: dict[str, Any] | None = None,
                       fallback_records: list[dict[str, Any]] | None = None,
                       context: dict[str, Any] | None = None,
                       x0: dict[str, Any] | None = None,
                       warm: bool = False) -> dict[str, Any]:
    """Separate additive/interaction L2 fit; lambda_int=inf exact additive fallback."""
    XA = np.asarray(XA, dtype=np.float64); Xint = np.asarray(Xint, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    p_add = XA.shape[1]; p_int = Xint.shape[1]
    if K == 2:
        XB = np.concatenate([XA, Xint], axis=1)
        warm_ok = bool(warm and x0 is not None and x0.get("kind") == "separate" and np.asarray(x0.get("coef_int")).shape == (p_int,))
        f = r3r.fit_c_stable(XA, XB, y, float(lam_add), float(lam_int), stats, fallback_records, context,
                             x0=(np.concatenate([[x0["intercept"]], np.asarray(x0["coef_add"]), np.asarray(x0["coef_int"])]) if warm_ok else None),
                             warm=warm_ok)
        return {"kind": "separate", "K": 2, "p_add": p_add, "p_int": p_int,
                "intercept": float(f["intercept"]), "coef_add": np.asarray(f["coef_add"], dtype=np.float64).copy(),
                "coef_int": np.asarray(f["coef_int"], dtype=np.float64).copy(),
                "objective": float(f["objective"]), "grad_inf": float(f["grad_inf"]), "n_iter": int(f["n_iter"]),
                "fallback_single_class": bool(f.get("fallback_single_class", False)),
                "solver_used": f.get("solver_used", "scipy_lbfgsb_c"),
                "warm_start_used": bool(f.get("warm_start_used", False)),
                "interaction_penalty_infinite": bool(math.isinf(float(lam_int)))}
    if math.isinf(float(lam_int)):
        f_shared = fit_shared_model(XA, y, float(lam_add), K, stats=stats, fallback_records=fallback_records,
                                    context=context, x0=None, warm=False)
        return {"kind": "separate", "K": K, "p_add": p_add, "p_int": p_int,
                "intercept": np.asarray(f_shared["intercept"], dtype=np.float64).copy(),
                "coef_add": np.asarray(f_shared["coef_add"], dtype=np.float64).copy(),
                "coef_int": np.zeros((p_int, K), dtype=np.float64),
                "objective": float(f_shared["objective"]), "grad_inf": float(f_shared["grad_inf"]),
                "n_iter": int(f_shared["n_iter"]), "fallback_single_class": bool(f_shared["fallback_single_class"]),
                "solver_used": "exact_additive_fallback_multiclass", "warm_start_used": False,
                "interaction_penalty_infinite": True}
    XB = np.concatenate([XA, Xint], axis=1)
    pen = np.concatenate([np.full(p_add, float(lam_add)), np.full(p_int, float(lam_int))])
    warm_ok = bool(warm and x0 is not None and x0.get("kind") == "separate"
                   and np.asarray(x0.get("coef_add")).shape == (p_add, K)
                   and np.asarray(x0.get("coef_int")).shape == (p_int, K))
    x0_full = None
    if warm_ok:
        x0_full = {"kind": "separate", "coef_add": np.concatenate([np.asarray(x0["coef_add"], dtype=np.float64),
                                                                   np.asarray(x0["coef_int"], dtype=np.float64)], axis=0),
                   "intercept": np.asarray(x0["intercept"], dtype=np.float64).copy()}
    last_err: Any = None
    if x0_full is not None:
        try:
            f = _fit_multiclass_svd_whitened(XB, y, pen, K, x0=x0_full)
            f["warm_start_used"] = True
            _update_stats(stats, n_iter=int(f["n_iter"]), grad_inf=float(f["grad_inf"]), warm=True)
            f.update({"kind": "separate", "K": K, "p_add": p_add, "p_int": p_int,
                      "coef_add": f["coef_add"][:p_add].copy(), "coef_int": f["coef_add"][p_add:].copy(),
                      "interaction_penalty_infinite": False})
            return f
        except RuntimeError as exc:
            last_err = exc
    try:
        f = _fit_multiclass_svd_whitened(XB, y, pen, K, x0=None)
        f["warm_start_used"] = False
        _update_stats(stats, n_iter=int(f["n_iter"]), grad_inf=float(f["grad_inf"]), warm=False)
        f.update({"kind": "separate", "K": K, "p_add": p_add, "p_int": p_int,
                  "coef_add": f["coef_add"][:p_add].copy(), "coef_int": f["coef_add"][p_add:].copy(),
                  "interaction_penalty_infinite": False})
        return f
    except RuntimeError as exc_cold:
        last_err = exc_cold
    try:
        f = _fit_multiclass_scipy(XB, y, pen, K, gtol=min(1e-9, MULTI_GTOL * 0.1), maxiter=max(4000, MULTI_MAXITER), x0=None)
        _update_stats(stats, n_iter=int(f["n_iter"]), grad_inf=float(f["grad_inf"]), solver_fallback=True, warm=False)
        f.update({"kind": "separate", "K": K, "p_add": p_add, "p_int": p_int,
                  "coef_add": f["coef_add"][:p_add].copy(), "coef_int": f["coef_add"][p_add:].copy(),
                  "interaction_penalty_infinite": False})
        return f
    except RuntimeError as exc_tight:
        last_err = exc_tight
    try:
        f = _fit_multiclass_sklearn(XB, y, pen, K)
        _update_stats(stats, n_iter=int(f["n_iter"]), grad_inf=float(f["grad_inf"]), solver_fallback=True, warm=False)
        if fallback_records is not None:
            fallback_records.append({"type": "solver_fallback_separate_multiclass_to_sklearn_lbfgs",
                                     "context": context or {}, "lambda_add": float(lam_add), "lambda_int": float(lam_int),
                                     "K": int(K), "scipy_error": str(last_err).splitlines()[0] if str(last_err) else "",
                                     "grad_inf": float(f["grad_inf"]), "objective": float(f["objective"])})
        f.update({"kind": "separate", "K": K, "p_add": p_add, "p_int": p_int,
                  "coef_add": f["coef_add"][:p_add].copy(), "coef_int": f["coef_add"][p_add:].copy(),
                  "interaction_penalty_infinite": False})
        return f
    except RuntimeError as exc_final:
        raise RuntimeError(f"All separate multiclass solvers failed: scipy={last_err}; sklearn={exc_final}") from exc_final


# ---------------- predictions and losses ----------------

def predict_eta(fit: dict[str, Any], *, X: np.ndarray | None = None, Xint: np.ndarray | None = None,
                Z1: np.ndarray | None = None, Z2: np.ndarray | None = None,
                XB: np.ndarray | None = None) -> np.ndarray:
    kind = fit["kind"]
    if kind == "shared":
        if X is None:
            raise ValueError("shared fit needs X")
        X = np.asarray(X, dtype=np.float64)
        if fit["K"] == 2:
            return float(fit["intercept"]) + X @ np.asarray(fit["coef_add"], dtype=np.float64)
        return np.asarray(fit["intercept"], dtype=np.float64)[None, :] + X @ np.asarray(fit["coef_add"], dtype=np.float64)
    if kind == "separate":
        p_add = int(fit["p_add"])
        if XB is None:
            if X is None or Xint is None:
                raise ValueError("separate fit needs XB or X/Xint")
            XB = np.concatenate([np.asarray(X, dtype=np.float64), np.asarray(Xint, dtype=np.float64)], axis=1)
        XB = np.asarray(XB, dtype=np.float64)
        XA = XB[:, :p_add]; XI = XB[:, p_add:]
        if fit["K"] == 2:
            return float(fit["intercept"]) + XA @ np.asarray(fit["coef_add"], dtype=np.float64) + XI @ np.asarray(fit["coef_int"], dtype=np.float64)
        return np.asarray(fit["intercept"], dtype=np.float64)[None, :] + XA @ np.asarray(fit["coef_add"], dtype=np.float64) + XI @ np.asarray(fit["coef_int"], dtype=np.float64)
    if kind == "rank":
        if Z1 is None or Z2 is None:
            raise ValueError("rank fit needs Z1,Z2")
        Z1 = np.asarray(Z1, dtype=np.float64); Z2 = np.asarray(Z2, dtype=np.float64)
        d = Z1.shape[1]; r = int(fit["rank"])
        b = fit["intercept"]
        Wadd = np.asarray(fit["coef_add"], dtype=np.float64)
        if fit["K"] == 2:
            w1 = Wadd[:d]; w2 = Wadd[d:]
            U = np.asarray(fit["U"], dtype=np.float64); V = np.asarray(fit["V"], dtype=np.float64)
            A = Z1 @ U; B = Z2 @ V
            inter = np.sum(A * B, axis=1)
            return float(b) + Z1 @ w1 + Z2 @ w2 + inter
        K = int(fit["K"])
        W1 = Wadd[:d]; W2 = Wadd[d:]
        U = np.asarray(fit["U"], dtype=np.float64); V = np.asarray(fit["V"], dtype=np.float64)
        # U,V shape (K,d,r)
        A = np.einsum("nd,kdr->nkr", Z1, U)
        B = np.einsum("nd,kdr->nkr", Z2, V)
        inter = np.einsum("nkr,nkr->nk", A, B)
        return np.asarray(b, dtype=np.float64)[None, :] + Z1 @ W1 + Z2 @ W2 + inter
    raise ValueError(f"Unknown fit kind {kind}")


def nll_obs_from_eta(eta: np.ndarray, y: np.ndarray, K: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.int64)
    if K == 2:
        eta = np.asarray(eta, dtype=np.float64)
        return np.logaddexp(0.0, eta) - y.astype(np.float64) * eta
    eta = np.asarray(eta, dtype=np.float64)
    return logsumexp(eta, axis=1) - eta[np.arange(y.size), y]


def probs_from_eta(eta: np.ndarray, K: int) -> np.ndarray:
    if K == 2:
        p1 = expit(np.asarray(eta, dtype=np.float64))
        return np.column_stack([1.0 - p1, p1])
    return softmax(np.asarray(eta, dtype=np.float64), axis=1)


def fit_nll(fit: dict[str, Any], y: np.ndarray, **kw: Any) -> np.ndarray:
    eta = predict_eta(fit, **kw)
    return nll_obs_from_eta(eta, y, int(fit["K"]))


def fit_probs(fit: dict[str, Any], **kw: Any) -> np.ndarray:
    return probs_from_eta(predict_eta(fit, **kw), int(fit["K"]))


# ---------------- rank-constrained approximate E ----------------

def _pack_rank(fit_parts: dict[str, Any], K: int, d: int, r: int) -> np.ndarray:
    if K == 2:
        return np.concatenate([[float(fit_parts["b"])], np.asarray(fit_parts["wadd"]).ravel(),
                               np.asarray(fit_parts["U"]).ravel(), np.asarray(fit_parts["V"]).ravel()])
    return np.concatenate([np.asarray(fit_parts["b"]).ravel(), np.asarray(fit_parts["wadd"]).ravel(),
                           np.asarray(fit_parts["U"]).ravel(), np.asarray(fit_parts["V"]).ravel()])


def _unpack_rank(theta: np.ndarray, K: int, d: int, r: int) -> dict[str, Any]:
    if K == 2:
        b = float(theta[0]); wadd = theta[1:1 + 2 * d]; off = 1 + 2 * d
        U = theta[off:off + d * r].reshape(d, r); V = theta[off + d * r:off + 2 * d * r].reshape(d, r)
        return {"b": b, "wadd": wadd, "U": U, "V": V}
    p_add = 2 * d
    b = theta[:K]; wadd = theta[K:K + p_add * K].reshape(p_add, K); off = K + p_add * K
    U = theta[off:off + K * d * r].reshape(K, d, r); V = theta[off + K * d * r:off + 2 * K * d * r].reshape(K, d, r)
    return {"b": b, "wadd": wadd, "U": U, "V": V}


def rank_obj_grad(Z1: np.ndarray, Z2: np.ndarray, y: np.ndarray, theta: np.ndarray,
                  lam: float, K: int, d: int, r: int) -> tuple[float, np.ndarray]:
    Z1 = np.asarray(Z1, dtype=np.float64); Z2 = np.asarray(Z2, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    n = y.size
    parts = _unpack_rank(theta, K, d, r)
    wadd = parts["wadd"]; U = parts["U"]; V = parts["V"]; b = parts["b"]
    if K == 2:
        w1 = wadd[:d]; w2 = wadd[d:]
        A = Z1 @ U; B = Z2 @ V
        inter = np.sum(A * B, axis=1)
        eta = float(b) + Z1 @ w1 + Z2 @ w2 + inter
        lin = np.logaddexp(0.0, eta) - y * eta
        nll = float(np.sum(lin))
        W = U @ V.T
        obj = nll + 0.5 * float(lam) * (float(np.dot(wadd, wadd)) + float(np.sum(W * W)))
        rr = expit(eta) - y
        gb = np.array([np.sum(rr)])
        gwadd = np.concatenate([Z1.T @ rr + lam * w1, Z2.T @ rr + lam * w2])
        gU = Z1.T @ (rr[:, None] * B) + lam * (W @ V)
        gV = Z2.T @ (rr[:, None] * A) + lam * (W.T @ U)
        return float(obj), np.concatenate([gb, gwadd, gU.ravel(), gV.ravel()])
    W1 = wadd[:d]; W2 = wadd[d:]
    Ut = np.ascontiguousarray(U.transpose(1, 0, 2)).reshape(d, K * r)
    Vt = np.ascontiguousarray(V.transpose(1, 0, 2)).reshape(d, K * r)
    A = (Z1 @ Ut).reshape(n, K, r)
    B = (Z2 @ Vt).reshape(n, K, r)
    inter = np.sum(A * B, axis=2)
    eta = np.asarray(b, dtype=np.float64)[None, :] + Z1 @ W1 + Z2 @ W2 + inter
    nll = float(np.sum(logsumexp(eta, axis=1) - eta[np.arange(n), y]))
    Wk = np.matmul(U, V.transpose(0, 2, 1))
    obj = nll + 0.5 * float(lam) * (float(np.sum(wadd * wadd)) + float(np.sum(Wk * Wk)))
    P = softmax(eta, axis=1); R = P.copy(); R[np.arange(n), y] -= 1.0
    gb = np.sum(R, axis=0)
    gWadd = np.concatenate([Z1, Z2], axis=1).T @ R + lam * wadd
    gU = np.empty_like(U); gV = np.empty_like(V)
    for k in range(K):
        rk = R[:, k]
        gU[k] = Z1.T @ (rk[:, None] * B[:, k, :])
        gV[k] = Z2.T @ (rk[:, None] * A[:, k, :])
    gU += lam * np.matmul(Wk, V)
    gV += lam * np.matmul(Wk.transpose(0, 2, 1), U)
    return float(obj), np.concatenate([gb, gWadd.ravel(), gU.ravel(), gV.ravel()])


def _rank_init_from_B(Z1: np.ndarray, Z2: np.ndarray, init_B: dict[str, Any], rank: int, K: int, d: int) -> dict[str, Any]:
    if K == 2:
        wadd = np.asarray(init_B["coef_add"], dtype=np.float64)[:2 * d].copy()
        b = float(init_B["intercept"])
        wint = np.asarray(init_B["coef_add"], dtype=np.float64)[2 * d:]
        W = wint.reshape(d, d)
        Uu, s, Vt = np.linalg.svd(W, full_matrices=False)
        r = min(rank, s.size)
        U = np.zeros((d, rank), dtype=np.float64); V = np.zeros((d, rank), dtype=np.float64)
        U[:, :r] = Uu[:, :r] * np.sqrt(np.maximum(s[:r], 0.0))[None, :]
        V[:, :r] = Vt[:r, :].T * np.sqrt(np.maximum(s[:r], 0.0))[None, :]
        return {"b": b, "wadd": wadd, "U": U, "V": V}
    wadd = np.asarray(init_B["coef_add"], dtype=np.float64)[:2 * d].copy()
    b = np.asarray(init_B["intercept"], dtype=np.float64).copy()
    wint = np.asarray(init_B["coef_add"], dtype=np.float64)[2 * d:]  # p_int x K
    U = np.zeros((K, d, rank), dtype=np.float64); V = np.zeros((K, d, rank), dtype=np.float64)
    for k in range(K):
        W = wint[:, k].reshape(d, d)
        Uu, s, Vt = np.linalg.svd(W, full_matrices=False)
        r = min(rank, s.size)
        U[k, :, :r] = Uu[:, :r] * np.sqrt(np.maximum(s[:r], 0.0))[None, :]
        V[k, :, :r] = Vt[:r, :].T * np.sqrt(np.maximum(s[:r], 0.0))[None, :]
    return {"b": b, "wadd": wadd, "U": U, "V": V}


def fit_rank_model(Z1: np.ndarray, Z2: np.ndarray, y: np.ndarray, lam: float, K: int, rank: int,
                   init_B: dict[str, Any], *, seed: int, stats: dict[str, Any] | None = None,
                   fallback_records: list[dict[str, Any]] | None = None,
                   context: dict[str, Any] | None = None) -> dict[str, Any]:
    """Approximate rank-constrained bilinear fit with two deterministic starts."""
    Z1 = np.asarray(Z1, dtype=np.float64); Z2 = np.asarray(Z2, dtype=np.float64); y = np.asarray(y, dtype=np.int64)
    d = Z1.shape[1]
    n_eff = int(y.size)
    relaxed_tol = max(RANK_RELAXED_GRAD_TOL, 0.05 * float(n_eff))
    # Single-class fallback (rare).
    if K == 2 and np.unique(y).size < 2:
        b = float(math.log((np.sum(y) + 1.0) / (y.size - np.sum(y) + 1.0)))
        wadd = np.zeros(2 * d); U = np.zeros((d, rank)); V = np.zeros((d, rank))
        th = _pack_rank({"b": b, "wadd": wadd, "U": U, "V": V}, K, d, rank)
        obj, g = rank_obj_grad(Z1, Z2, y, th, float(lam), K, d, rank)
        _update_stats(stats, n_iter=0, grad_inf=float(np.max(np.abs(g))), fallback=True)
        return {"kind": "rank", "K": 2, "rank": int(rank), "d": int(d), "intercept": b, "coef_add": wadd,
                "U": U, "V": V, "objective": float(obj), "grad_inf": float(np.max(np.abs(g))), "n_iter": 0,
                "fallback_single_class": True, "solver_used": "single_class_fallback", "init_used": "none"}
    init1 = _rank_init_from_B(Z1, Z2, init_B, rank, K, d)
    theta1 = _pack_rank(init1, K, d, rank)
    rng = np.random.default_rng(int(seed))
    if K == 2:
        U2 = rng.normal(0.0, 0.05 / math.sqrt(max(1, d * rank)), size=(d, rank))
        V2 = rng.normal(0.0, 0.05 / math.sqrt(max(1, d * rank)), size=(d, rank))
    else:
        U2 = rng.normal(0.0, 0.05 / math.sqrt(max(1, d * rank)), size=(K, d, rank))
        V2 = rng.normal(0.0, 0.05 / math.sqrt(max(1, d * rank)), size=(K, d, rank))
    init2 = {"b": init1["b"], "wadd": init1["wadd"], "U": U2, "V": V2}
    theta2 = _pack_rank(init2, K, d, rank)
    starts = [("svd_B", theta1), ("random", theta2)]
    best = None; best_relaxed = None; errors = []; init_stats = []
    for name, th0 in starts:
        try:
            fun = lambda th: rank_obj_grad(Z1, Z2, y, th, float(lam), K, d, rank)
            res = minimize(fun, th0, method="L-BFGS-B", jac=True,
                           options={"gtol": RANK_GTOL, "ftol": 0.0, "maxiter": RANK_MAXITER, "maxls": RANK_MAXLS})
            th = np.asarray(res.x, dtype=np.float64)
            obj, g = rank_obj_grad(Z1, Z2, y, th, float(lam), K, d, rank)
            grad_inf = float(np.max(np.abs(g)))
            finite = bool(np.all(np.isfinite(th)) and np.isfinite(obj) and np.isfinite(grad_inf))
            ok = bool(finite and grad_inf <= GRAD_TOL)
            relaxed_ok = bool(finite and grad_inf <= relaxed_tol)
            rec_stat = {"init": name, "success": bool(res.success), "nit": int(getattr(res, "nit", -1)),
                        "objective": float(obj), "grad_inf": grad_inf, "accepted": ok,
                        "relaxed_acceptable": relaxed_ok, "relaxed_tolerance": float(relaxed_tol)}
            n_iter_total = int(getattr(res, "nit", -1))
            if (not ok) and finite and (not relaxed_ok):
                # Deterministic continuation polish from the returned iterate with larger L-BFGS memory.
                res2 = minimize(fun, th, method="L-BFGS-B", jac=True,
                                options={"gtol": min(1e-5, RANK_GTOL * 0.1), "ftol": 0.0,
                                         "maxiter": max(2000, RANK_MAXITER), "maxls": max(100, RANK_MAXLS),
                                         "maxcor": 50})
                th2 = np.asarray(res2.x, dtype=np.float64)
                obj2, g2 = rank_obj_grad(Z1, Z2, y, th2, float(lam), K, d, rank)
                grad2 = float(np.max(np.abs(g2)))
                finite2 = bool(np.all(np.isfinite(th2)) and np.isfinite(obj2) and np.isfinite(grad2))
                ok2 = bool(finite2 and grad2 <= GRAD_TOL)
                relaxed2 = bool(finite2 and grad2 <= relaxed_tol)
                rec_stat.update({"polish_success": bool(res2.success), "polish_nit": int(getattr(res2, "nit", -1)),
                                 "polish_objective": float(obj2), "polish_grad_inf": grad2, "polish_accepted": ok2,
                                 "polish_relaxed_acceptable": relaxed2})
                n_iter_total += int(getattr(res2, "nit", -1))
                if (ok2 or relaxed2) and (not ok or obj2 <= obj):
                    th = th2; obj = obj2; grad_inf = grad2; ok = ok2; relaxed_ok = relaxed2
                if (not ok) and (not relaxed2):
                    th2_use = th2 if finite2 else th
                    res3 = minimize(fun, th2_use, method="L-BFGS-B", jac=True,
                                    options={"gtol": 1e-6, "ftol": 0.0,
                                             "maxiter": max(3000, RANK_MAXITER), "maxls": 150, "maxcor": 100})
                    th3 = np.asarray(res3.x, dtype=np.float64)
                    obj3, g3 = rank_obj_grad(Z1, Z2, y, th3, float(lam), K, d, rank)
                    grad3 = float(np.max(np.abs(g3)))
                    finite3 = bool(np.all(np.isfinite(th3)) and np.isfinite(obj3) and np.isfinite(grad3))
                    ok3 = bool(finite3 and grad3 <= GRAD_TOL)
                    relaxed3 = bool(finite3 and grad3 <= relaxed_tol)
                    rec_stat.update({"polish2_success": bool(res3.success), "polish2_nit": int(getattr(res3, "nit", -1)),
                                     "polish2_objective": float(obj3), "polish2_grad_inf": grad3, "polish2_accepted": ok3,
                                     "polish2_relaxed_acceptable": relaxed3})
                    n_iter_total += int(getattr(res3, "nit", -1))
                    if ok3 or (relaxed3 and (grad3 < grad_inf)):
                        th = th3; obj = obj3; grad_inf = grad3; ok = ok3; relaxed_ok = relaxed3
            if not ok and relaxed_ok and not bool(rec_stat.get("accepted")):
                # retained as relaxed candidate below; no further polishing to avoid wasting CPU past objective-equivalent tolerance
                rec_stat["reason"] = "relaxed_gradient_acceptance_without_further_polish"
            rec_stat["accepted"] = bool(ok); rec_stat["relaxed_accepted"] = bool((not ok) and relaxed_ok and grad_inf <= relaxed_tol)
            rec_stat["objective"] = float(obj); rec_stat["grad_inf"] = grad_inf
            rec_stat["nit_total_with_polish"] = int(n_iter_total)
            init_stats.append(rec_stat)
            parts = _unpack_rank(th, K, d, rank) if np.all(np.isfinite(th)) else None
            cand = {"intercept": parts["b"], "coef_add": parts["wadd"], "U": parts["U"], "V": parts["V"],
                    "objective": float(obj), "grad_inf": float(grad_inf), "n_iter": int(n_iter_total), "init_used": name} if parts is not None else None
            if ok and cand is not None and (best is None or cand["objective"] < best["objective"]):
                best = cand
            if (not ok) and cand is not None and finite and grad_inf <= relaxed_tol:
                if best_relaxed is None or cand["objective"] < best_relaxed["objective"]:
                    best_relaxed = cand
        except Exception as exc:
            errors.append(f"{name}:{exc}")
    relaxed_accept = False
    if best is None and best_relaxed is not None:
        best = best_relaxed; relaxed_accept = True
    if best is None:
        if fallback_records is not None:
            fallback_records.append({"type": "rank_fit_all_starts_failed", "context": context or {},
                                     "lambda": float(lam), "rank": int(rank), "init_stats": init_stats, "errors": errors})
        raise RuntimeError(f"Rank-constrained fit failed all starts: {init_stats} errors={errors}")
    if relaxed_accept and fallback_records is not None:
        fallback_records.append({"type": "rank_fit_relaxed_gradient_acceptance", "context": context or {},
                                 "lambda": float(lam), "rank": int(rank), "init_used": best["init_used"],
                                 "objective": float(best["objective"]), "grad_inf": float(best["grad_inf"]),
                                 "relaxed_tolerance": float(relaxed_tol), "relaxed_tolerance_formula": "max(0.05, 0.05*n)", "primary_tolerance": float(GRAD_TOL)})
    _update_stats(stats, n_iter=int(best["n_iter"]), grad_inf=float(best["grad_inf"]), warm=False)
    if stats is not None:
        stats["rank_fits"] = int(stats.get("rank_fits", 0)) + 1
        stats["rank_init_svd_chosen"] = int(stats.get("rank_init_svd_chosen", 0)) + int(best["init_used"] == "svd_B")
        stats["rank_init_random_chosen"] = int(stats.get("rank_init_random_chosen", 0)) + int(best["init_used"] == "random")
        stats["rank_relaxed_gradient_accepts"] = int(stats.get("rank_relaxed_gradient_accepts", 0)) + int(relaxed_accept)
    if fallback_records is not None and bool((context or {}).get("record_rank_init", False)):
        fallback_records.append({"type": "rank_fit_init_check", "context": context or {}, "lambda": float(lam),
                                 "rank": int(rank), "init_stats": init_stats, "selected_init": best["init_used"]})
    return {"kind": "rank", "K": K, "rank": int(rank), "d": int(d),
            "intercept": best["intercept"], "coef_add": np.asarray(best["coef_add"], dtype=np.float64),
            "U": np.asarray(best["U"], dtype=np.float64), "V": np.asarray(best["V"], dtype=np.float64),
            "objective": float(best["objective"]), "grad_inf": float(best["grad_inf"]), "n_iter": int(best["n_iter"]),
            "fallback_single_class": False,
            "solver_used": "approx_rank_multistart_lbfgsb_relaxed_gradient" if relaxed_accept else "approx_rank_multistart_lbfgsb",
            "relaxed_gradient_acceptance": bool(relaxed_accept),
            "relaxed_gradient_tolerance_used": float(relaxed_tol) if relaxed_accept else None,
            "approx_exact_note": "approximate nonconvex multistart; not certified global exact rank-constrained optimum",
            "init_used": best["init_used"], "init_stats": init_stats}


# ---------------- model summaries ----------------

def interaction_matrix(fit: dict[str, Any], d: int) -> np.ndarray:
    K = int(fit["K"])
    if fit["kind"] == "rank":
        U = np.asarray(fit["U"], dtype=np.float64); V = np.asarray(fit["V"], dtype=np.float64)
        if K == 2:
            return (U @ V.T).reshape(-1)
        Wk = np.einsum("kdr,kvr->kdv", U, V)
        return Wk.reshape(K, d * d).T  # d*d x K matching full interaction coef layout
    if fit["kind"] == "shared":
        coef = np.asarray(fit["coef_add"], dtype=np.float64)
        if K == 2:
            return coef[2 * d:].copy() if coef.size > 2 * d else np.zeros(0)
        return coef[2 * d:].copy() if coef.shape[0] > 2 * d else np.zeros((0, K))
    if fit["kind"] == "separate":
        return np.asarray(fit["coef_int"], dtype=np.float64).copy()
    raise ValueError(fit["kind"])


def coefficient_norms(fit: dict[str, Any], d: int) -> dict[str, float]:
    K = int(fit["K"])
    if fit["kind"] == "rank":
        wadd = np.asarray(fit["coef_add"], dtype=np.float64)
        Wint = interaction_matrix(fit, d)
        return {"additive_l2_norm": float(np.linalg.norm(wadd)), "interaction_l2_norm": float(np.linalg.norm(Wint)),
                "shared_l2_norm": float(math.sqrt(float(np.sum(wadd * wadd) + np.sum(Wint * Wint))))}
    if fit["kind"] == "shared":
        coef = np.asarray(fit["coef_add"], dtype=np.float64)
        if K == 2:
            return {"additive_l2_norm": float(np.linalg.norm(coef[:2 * d])), "interaction_l2_norm": float(np.linalg.norm(coef[2 * d:])) if coef.size > 2 * d else 0.0,
                    "shared_l2_norm": float(np.linalg.norm(coef))}
        return {"additive_l2_norm": float(np.linalg.norm(coef[:2 * d])) if coef.shape[0] >= 2 * d else 0.0,
                "interaction_l2_norm": float(np.linalg.norm(coef[2 * d:])) if coef.shape[0] > 2 * d else 0.0,
                "shared_l2_norm": float(np.linalg.norm(coef))}
    if fit["kind"] == "separate":
        return {"additive_l2_norm": float(np.linalg.norm(fit["coef_add"])),
                "interaction_l2_norm": float(np.linalg.norm(fit["coef_int"])),
                "shared_l2_norm": float(math.sqrt(float(np.sum(np.asarray(fit["coef_add"]) ** 2) + np.sum(np.asarray(fit["coef_int"]) ** 2))))}
    raise ValueError(fit["kind"])


def parameter_count(fit: dict[str, Any], d: int) -> int:
    K = int(fit["K"])
    kind = fit["kind"]
    if kind == "rank":
        r = int(fit["rank"])
        return int((1 if K == 2 else K) + (2 * d if K == 2 else 2 * d * K) + (2 * d * r if K == 2 else 2 * K * d * r))
    if kind == "shared":
        p = int(fit["p_add"])
        return int((1 + p) if K == 2 else K * (p + 1))
    if kind == "separate":
        p_add = int(fit["p_add"]); p_int = int(fit["p_int"])
        return int((1 + p_add + p_int) if K == 2 else K * (1 + p_add + p_int))
    raise ValueError(kind)


def binary_effective_df(fit: dict[str, Any], X: np.ndarray | None = None, XB: np.ndarray | None = None,
                        Z1: np.ndarray | None = None, Z2: np.ndarray | None = None, d: int | None = None,
                        lam_add: float | None = None, lam_int: float | None = None) -> float | None:
    if int(fit["K"]) != 2:
        return None
    if fit["kind"] == "shared":
        if lam_add is None or d is None or X is None:
            return None
        pen = np.full(X.shape[1], float(lam_add))
        return r3r.effective_df(X, float(fit["intercept"]), np.asarray(fit["coef_add"]), pen)
    if fit["kind"] == "separate":
        if lam_add is None or d is None or XB is None:
            return None
        pen = np.concatenate([np.full(2 * d, float(lam_add)), np.full(d * d, float("inf") if (lam_int is None or math.isinf(float(lam_int))) else float(lam_int))])
        # finite L2 only for effective-df trace; infinity fallback uses additive design
        if lam_int is None or math.isinf(float(lam_int)):
            XA = XB[:, :2 * d]
            pen_add = np.full(2 * d, float(lam_add))
            return r3r.effective_df(XA, float(fit["intercept"]), np.asarray(fit["coef_add"]), pen_add)
        return r3r.effective_df(XB, float(fit["intercept"]), np.concatenate([np.asarray(fit["coef_add"]), np.asarray(fit["coef_int"])]), pen)
    return None
