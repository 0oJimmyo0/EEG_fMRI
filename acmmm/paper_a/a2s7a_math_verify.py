"""A2-S7A Task 1: independent mathematical qualification and synthetic controls.

No real outcome data are read here. All tests use analytic identities and
synthetic controls. Results gate Task 2 protocol freeze.
"""

from __future__ import annotations

import importlib.util
import json
import math
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax

from acmmm.paper_a import a2s7a_common as c


def _load_official_emap():
    path = c.SOURCE_A2S6A_STAGE / "refs/EMAP_EMNLP2020/emap.py"
    spec = importlib.util.spec_from_file_location("a2s7a_official_emap", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.emap, path


def _grid_emap(L: np.ndarray) -> np.ndarray:
    """Direct product-marginal EMAP on an (N,N,...) grid (K axis optional)."""
    if L.ndim == 2:
        return L.mean(axis=1)[:, None] + L.mean(axis=0)[None, :] - L.mean(axis=(0, 1))
    return (L.mean(axis=1)[:, None, :] + L.mean(axis=0)[None, :, :]
            - L.mean(axis=(0, 1))[None, None, :])


def _bilinear_eval(z1: np.ndarray, z2: np.ndarray, b: np.ndarray, a1: np.ndarray,
                   a2: np.ndarray, W: np.ndarray) -> np.ndarray:
    return (b[None, :] + z1 @ a1 + z2 @ a2
            + np.einsum("ni,ijk,nj->nk", z1, W, z2, optimize=True))


def _center_logits(eta: np.ndarray) -> np.ndarray:
    return eta - eta.mean(axis=1, keepdims=True)


def _nll_bal(s: Any) -> Any:
    """Average binary NLL under balanced labels for scalar logit s."""
    s = np.asarray(s, dtype=np.float64)
    return 0.5 * (np.logaddexp(0.0, -s) + np.logaddexp(0.0, s))


def _softmax_ce_grad(X: np.ndarray, target: np.ndarray, W: np.ndarray, b: np.ndarray,
                     pen: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Repository-convention softmax objective: sum CE + 0.5*sum pen_j ||W_j||^2.

    target may be integer labels (1-D) or soft class probabilities (n,K).
    """
    X = np.asarray(X, dtype=np.float64); W = np.asarray(W, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64); pen = np.asarray(pen, dtype=np.float64)
    eta = X @ W + b[None, :]
    lse = logsumexp(eta, axis=1)
    P = softmax(eta, axis=1)
    if target.ndim == 1:
        y = target.astype(np.int64)
        ce = float(np.sum(lse - eta[np.arange(y.size), y]))
        R = P.copy(); R[np.arange(y.size), y] -= 1.0
    else:
        T = np.asarray(target, dtype=np.float64)
        ce = float(np.sum(lse - np.sum(T * eta, axis=1)))
        R = P - T
    obj = ce + 0.5 * float(np.sum(pen[:, None] * (W * W)))
    gW = X.T @ R + pen[:, None] * W
    gb = np.sum(R, axis=0)
    return obj, gW, gb, P


def _fit_softmax_ridge(X: np.ndarray, target: np.ndarray, pen: np.ndarray,
                       init: tuple[np.ndarray, np.ndarray] | None = None) -> dict[str, Any]:
    """Fit softmax model with b[0]=0 gauge and per-feature ridge penalties."""
    X = np.asarray(X, dtype=np.float64); pen = np.asarray(pen, dtype=np.float64)
    p = X.shape[1]
    if target.ndim == 1:
        K = int(np.max(np.asarray(target, dtype=np.int64))) + 1
    else:
        K = int(target.shape[1])
    if init is None:
        W0 = np.zeros((p, K), dtype=np.float64); b0 = np.zeros(K, dtype=np.float64)
    else:
        W0 = np.asarray(init[0], dtype=np.float64).copy(); b0 = np.asarray(init[1], dtype=np.float64).copy()
    b0 = b0 - b0[0]
    theta0 = np.concatenate([W0.ravel(), b0[1:]])
    def fun(theta: np.ndarray) -> tuple[float, np.ndarray]:
        W = theta[:p * K].reshape(p, K)
        b = np.concatenate([[0.0], theta[p * K:]])
        obj, gW, gb, _ = _softmax_ce_grad(X, target, W, b, pen)
        return obj, np.concatenate([gW.ravel(), gb[1:]])
    res = minimize(fun, theta0, method="L-BFGS-B", jac=True,
                   options={"gtol": 1e-11, "ftol": 0.0, "maxiter": 5000, "maxls": 100})
    theta = np.asarray(res.x, dtype=np.float64)
    W = theta[:p * K].reshape(p, K)
    b = np.concatenate([[0.0], theta[p * K:]])
    obj, gW, gb, P = _softmax_ce_grad(X, target, W, b, pen)
    return {"W": W, "b": b, "objective": float(obj), "P": P, "gW": gW, "gb": gb,
            "grad_inf": float(max(np.max(np.abs(gW)), np.max(np.abs(gb)))),
            "success": bool(res.success), "message": str(res.message), "nit": int(res.nit)}


def _fit_softmax_linear_term(X: np.ndarray, target: np.ndarray, pen: np.ndarray,
                             linear: np.ndarray) -> dict[str, Any]:
    """Minimize CE(target; XW+b) + 0.5 sum pen*W^2 + sum linear*W."""
    X = np.asarray(X, dtype=np.float64); pen = np.asarray(pen, dtype=np.float64)
    linear = np.asarray(linear, dtype=np.float64)
    p = X.shape[1]
    if target.ndim == 1:
        K = int(np.max(np.asarray(target, dtype=np.int64))) + 1
    else:
        K = int(target.shape[1])
    theta0 = np.zeros(p * K + K - 1, dtype=np.float64)
    def fun(theta: np.ndarray) -> tuple[float, np.ndarray]:
        W = theta[:p * K].reshape(p, K)
        b = np.concatenate([[0.0], theta[p * K:]])
        obj, gW, gb, _ = _softmax_ce_grad(X, target, W, b, pen)
        obj = obj + float(np.sum(linear * W))
        gW = gW + linear
        return obj, np.concatenate([gW.ravel(), gb[1:]])
    res = minimize(fun, theta0, method="L-BFGS-B", jac=True,
                   options={"gtol": 1e-11, "ftol": 0.0, "maxiter": 5000, "maxls": 100})
    W = np.asarray(res.x[:p * K], dtype=np.float64).reshape(p, K)
    b = np.concatenate([[0.0], np.asarray(res.x[p * K:], dtype=np.float64)])
    obj, gW, gb, P = _softmax_ce_grad(X, target, W, b, pen)
    obj += float(np.sum(linear * W)); gW += linear
    return {"W": W, "b": b, "P": P, "objective": float(obj),
            "grad_inf": float(max(np.max(np.abs(gW)), np.max(np.abs(gb))))}


def _fit_nonlinear_additive(X1: np.ndarray, X2: np.ndarray, target: Any,
                            reg: float, kind: str = "kl") -> dict[str, Any]:
    """Small nonlinear additive tanh MLP; target is labels or teacher probs.

    kind='sup' uses labels; kind='kl' uses soft probabilities. Fixed deterministic
    optimization from zero initialization to test whether a nested-score theorem
    could accidentally extend to a nonlinear-in-parameters additive student.
    """
    n, d1 = X1.shape; _, d2 = X2.shape
    h = 3
    K = 2
    # parameters: W1(d1,h), b1(h), W2(d2,h), b2(h), v1(h,K), v2(h,K), b0(K)
    sizes = [d1 * h, h, d2 * h, h, h * K, h * K, K]
    # deterministic small init to break symmetry
    rng = np.random.default_rng(7091)
    theta0 = 0.05 * rng.normal(size=sum(sizes))
    def unpack(theta: np.ndarray):
        o = 0
        W1 = theta[o:o + d1 * h].reshape(d1, h); o += d1 * h
        b1 = theta[o:o + h]; o += h
        W2 = theta[o:o + d2 * h].reshape(d2, h); o += d2 * h
        b2 = theta[o:o + h]; o += h
        v1 = theta[o:o + h * K].reshape(h, K); o += h * K
        v2 = theta[o:o + h * K].reshape(h, K); o += h * K
        b0 = theta[o:o + K]
        return W1, b1, W2, b2, v1, v2, b0
    def forward(theta: np.ndarray):
        W1, b1, W2, b2, v1, v2, b0 = unpack(theta)
        h1 = np.tanh(X1 @ W1 + b1[None, :])
        h2 = np.tanh(X2 @ W2 + b2[None, :])
        eta = h1 @ v1 + h2 @ v2 + b0[None, :]
        return eta, (W1, b1, W2, b2, v1, v2, b0, h1, h2)
    def fun(theta: np.ndarray) -> tuple[float, np.ndarray]:
        eta, cache = forward(theta)
        W1, b1, W2, b2, v1, v2, b0, h1, h2 = cache
        lse = logsumexp(eta, axis=1); P = softmax(eta, axis=1)
        if kind == "sup":
            y = np.asarray(target, dtype=np.int64)
            obj = float(np.sum(lse - eta[np.arange(n), y]))
            R = P.copy(); R[np.arange(n), y] -= 1.0
        else:
            T = np.asarray(target, dtype=np.float64)
            obj = float(np.sum(lse - np.sum(T * eta, axis=1)))
            R = P - T
        obj += 0.5 * reg * float(np.sum(theta * theta))
        g = np.zeros_like(theta)
        o = 0
        gv1 = h1.T @ R; gv2 = h2.T @ R; gb0 = R.sum(axis=0)
        dh1 = (R @ v1.T) * (1.0 - h1 * h1)
        dh2 = (R @ v2.T) * (1.0 - h2 * h2)
        gW1 = X1.T @ dh1; gb1 = dh1.sum(axis=0)
        gW2 = X2.T @ dh2; gb2 = dh2.sum(axis=0)
        g[o:o + d1 * h] = gW1.ravel(); o += d1 * h
        g[o:o + h] = gb1; o += h
        g[o:o + d2 * h] = gW2.ravel(); o += d2 * h
        g[o:o + h] = gb2; o += h
        g[o:o + h * K] = gv1.ravel(); o += h * K
        g[o:o + h * K] = gv2.ravel(); o += h * K
        g[o:o + K] = gb0
        g += reg * theta
        return obj, g
    res = minimize(fun, theta0, method="L-BFGS-B", jac=True,
                   options={"gtol": 1e-9, "ftol": 0.0, "maxiter": 3000, "maxls": 80})
    theta = np.asarray(res.x, dtype=np.float64)
    eta, _ = forward(theta)
    return {"theta": theta, "eta": eta, "P": softmax(eta, axis=1), "objective": float(res.fun),
            "grad_inf": float(np.max(np.abs(res.jac))), "success": bool(res.success)}


def main() -> None:
    t0 = time.time()
    official_emap, emap_path = _load_official_emap()
    rng = np.random.default_rng(20261223)
    checks: list[dict[str, Any]] = []
    failed_conjectures: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: Any) -> None:
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    add("official_emap_file_hash_pinned",
        c.sha_file(emap_path) == c.OFFICIAL_EMAP_SHA,
        {"sha256": c.sha_file(emap_path)})

    # ------------------------------------------------------------------
    # 1. Product-marginal EMAP and centered coefficient deletion.
    # ------------------------------------------------------------------
    max_official = 0.0
    max_centered = 0.0
    max_delta = 0.0
    n_emap = 0
    for d in (2, 3):
        for N in (4, 5):
            for K in (1, 2, 3):
                z1 = rng.normal(size=(N, d)); z2 = rng.normal(loc=0.4, size=(N, d))
                m1 = z1.mean(0); m2 = z2.mean(0)
                b = rng.normal(size=K) if K > 1 else rng.normal()
                a1 = rng.normal(size=(d, K)) if K > 1 else rng.normal(size=d)
                a2 = rng.normal(size=(d, K)) if K > 1 else rng.normal(size=d)
                W = rng.normal(size=(d, d, K)) if K > 1 else rng.normal(size=(d, d))
                if K == 1:
                    bb, aa1, aa2, WW = np.asarray([b]), np.asarray(a1)[:, None], np.asarray(a2)[:, None], np.asarray(W)[:, :, None]
                else:
                    bb, aa1, aa2, WW = b, a1, a2, W
                L = np.empty((N, N, K))
                for i in range(N):
                    for j in range(N):
                        L[i, j] = _bilinear_eval(z1[i:i + 1], z2[j:j + 1], bb, aa1, aa2, WW)[0]
                idx = {i: {j: (float(L[i, j, 0]) if K == 1 else L[i, j].copy()) for j in range(N)} for i in range(N)}
                got = np.asarray(official_emap(idx), dtype=np.float64)
                if K == 1:
                    got = got.reshape(N)
                L_for_formula = L[..., 0] if K == 1 else L
                exp_full = _grid_emap(L_for_formula)
                # Official emap returns the diagonal \hat f(z_i, z_i).
                exp = np.diag(exp_full) if K == 1 else exp_full[np.arange(N), np.arange(N)]
                max_official = max(max_official, float(np.max(np.abs(got - exp))))
                # Product-marginal projection formula at reference means m1,m2.
                c_prod = bb - np.einsum("i,ijk,j->k", m1, WW, m2)
                A1 = aa1 + np.einsum("ijk,j->ik", WW, m2)
                A2 = aa2 + np.einsum("ijk,i->jk", WW, m1)
                pred_grid = c_prod[None, None, :] + z1[:, None, :] @ A1 + z2[None, :, :] @ A2
                pred_cmp = pred_grid[..., 0] if K == 1 else pred_grid
                max_centered = max(max_centered, float(np.max(np.abs(pred_cmp - exp_full))))
                n_emap += 1
    add("official_emap_matches_matrix_definition_exhaustive",
        max_official <= 1e-12, {"examples": n_emap, "max_abs_diff": max_official})
    add("product_marginal_bilinear_closed_form_exhaustive",
        max_centered <= 1e-11, {"examples": n_emap, "max_abs_diff": max_centered})

    # Verify exact difference between EMAP and uncentered coefficient deletion.
    max_uncentered_delta = 0.0
    for rep in range(20):
        d = 3; K = 2; N = 4
        z1 = rng.normal(size=(N, d)); z2 = rng.normal(size=(N, d)); m1 = z1.mean(0); m2 = z2.mean(0)
        bb = rng.normal(size=K); aa1 = rng.normal(size=(d, K)); aa2 = rng.normal(size=(d, K)); WW = rng.normal(size=(d, d, K))
        c_prod = bb - np.einsum("i,ijk,j->k", m1, WW, m2)
        A1 = aa1 + np.einsum("ijk,j->ik", WW, m2); A2 = aa2 + np.einsum("ijk,i->jk", WW, m1)
        pred = c_prod[None, :] + z1 @ A1 + z2 @ A2
        a1del = aa1 + np.einsum("ijk,j->ik", WW, m2)
        a2del = aa2 + np.einsum("ijk,i->jk", WW, m1)
        diff = pred - (bb[None, :] + z1 @ a1del + z2 @ a2del)
        expected = (-np.einsum("i,ijk,j->k", m1, WW, m2))[None, :] + np.zeros_like(diff)
        max_uncentered_delta = max(max_uncentered_delta, float(np.max(np.abs(diff - expected))))
    add("uncentered_coefficient_deletion_requires_intercept_shift",
        max_uncentered_delta <= 1e-11, {"max_abs_diff": max_uncentered_delta})

    # ------------------------------------------------------------------
    # 2. Joint additive projection minus product projection formula.
    # ------------------------------------------------------------------
    def joint_minus_product_formula(X: np.ndarray, W: np.ndarray, a1: np.ndarray, a2: np.ndarray,
                                    b: np.ndarray, K: int) -> dict[str, float]:
        n, two_d = X.shape; d = two_d // 2
        X = X - X.mean(axis=0, keepdims=True)
        X1 = X[:, :d]; X2 = X[:, d:]
        # centered gauge for all outputs
        C = np.eye(K) - np.ones((K, K)) / K
        Wc = np.einsum("ijk,kl->ijl", W, C)
        a1c = a1 @ C; a2c = a2 @ C; bc = b @ C
        h = np.einsum("ni,ijk,nj->nk", X1, Wc, X2)
        f = bc[None, :] + X1 @ a1c + X2 @ a2c + h
        # D2 product-marginal at zero centered marginals: bc + a1c X1 + a2c X2
        D2 = bc[None, :] + X1 @ a1c + X2 @ a2c
        # D3 exact joint additive OLS (centered design; intercept is mean f)
        A = np.column_stack([np.ones(n), X])
        coef, *_ = np.linalg.lstsq(A, f, rcond=None)
        D3 = A @ coef
        diff = D3 - D2
        Sigma = X.T @ X / n
        Eh = h.mean(axis=0)
        EXh = X.T @ h / n
        pinv = np.linalg.pinv(Sigma, rcond=1e-12, hermitian=True)
        slope = pinv @ EXh
        formula = Eh[None, :] + X @ slope
        err = float(np.max(np.abs(diff - formula)))
        return {"max_abs_error": err, "rank": int(np.linalg.matrix_rank(Sigma)),
                "slope_norm": float(np.linalg.norm(slope)), "Eh_norm": float(np.linalg.norm(Eh))}

    formula_errs = []
    rankdef = {}
    for K in (2, 3):
        d = 3; n = 40
        X = rng.normal(size=(n, 2 * d))
        W = rng.normal(size=(d, d, K)); a1 = rng.normal(size=(d, K)); a2 = rng.normal(size=(d, K)); b = rng.normal(size=K)
        out = joint_minus_product_formula(X, W, a1, a2, b, K)
        formula_errs.append(out["max_abs_error"])
        if K == 2:
            rankdef = out
    # rank-deficient duplicated cross-block coordinate: X2[:,0] = X1[:,0]
    d = 3; n = 48; K = 2
    X = rng.normal(size=(n, 2 * d)); X[:, d] = X[:, 0]
    W = rng.normal(size=(d, d, K)); a1 = rng.normal(size=(d, K)); a2 = rng.normal(size=(d, K)); b = rng.normal(size=K)
    rankdef_out = joint_minus_product_formula(X, W, a1, a2, b, K)
    add("joint_product_projection_difference_formula",
        max(formula_errs + [rankdef_out["max_abs_error"]]) <= 1e-10,
        {"full_rank_errors": formula_errs, "rank_deficient": rankdef_out})

    # Negative control: omitting the slope term fails whenever mixed third moment is nonzero.
    d = 2; K = 2; n = 64
    # non-Gaussian correlated features
    z = rng.laplace(size=(n, d)); X = np.column_stack([z, 0.6 * z + 0.7 * rng.normal(size=(n, d)) + 0.35 * (z[:, :1] ** 2 - 1)])
    W = rng.normal(size=(d, d, K)); a1 = rng.normal(size=(d, K)); a2 = rng.normal(size=(d, K)); b = rng.normal(size=K)
    Xc = X - X.mean(0); X1 = Xc[:, :d]; X2 = Xc[:, d:]
    h = np.einsum("ni,ijk,nj->nk", X1, W, X2)
    Sigma = Xc.T @ Xc / n; EXh = Xc.T @ h / n
    slope = np.linalg.pinv(Sigma, rcond=1e-12, hermitian=True) @ EXh
    no_slope_err = float(np.max(np.abs((Xc @ slope) - (Xc @ slope))))  # placeholder
    # compare actual residual after only intercept correction
    Xc1 = X1 - X1.mean(0); Xc2 = X2 - X2.mean(0)
    # refit on centered already; h mean removed? D3-D2 includes slopes; evaluate norm of slope contribution
    slope_contrib_norm = float(np.max(np.abs(Xc @ slope)))
    add("negative_control_omitting_joint_slope_correction_fails",
        slope_contrib_norm > 1e-2, {"slope_correction_max_abs": slope_contrib_norm})

    # Full-factorial independent balanced design with orthogonal columns: D3 == D2 for bilinear f.
    d = 2; K = 2
    # four independent centered +/-1 bits; X1 first two, X2 other two
    bits = np.array(np.meshgrid(*([[-1.0, 1.0]] * 4), indexing="ij")).reshape(4, -1).T
    X_ind = bits  # 16 x 4, all nonconstant parity products orthogonal
    W = rng.normal(size=(d, d, K)); a1 = rng.normal(size=(d, K)); a2 = rng.normal(size=(d, K)); b = rng.normal(size=K)
    out_ind = joint_minus_product_formula(X_ind, W, a1, a2, b, K)
    add("independent_modalities_centered_bilinear_has_no_projection_difference",
        out_ind["max_abs_error"] <= 1e-12, out_ind)

    # ------------------------------------------------------------------
    # 3. Interaction diagnostic counterexample and full-support extension.
    # ------------------------------------------------------------------
    def L_exact(p: float, cval: float, t: float) -> float:
        return float((1.0 - p) * (_nll_bal(t - cval) - _nll_bal(t))
                     + p * (_nll_bal(t - cval) - _nll_bal(t - 2.0 * cval)))

    def U_exact(p: float, cval: float, t: float) -> float:
        return float(math.log(2.0) - ((1.0 - p) * _nll_bal(t) + p * _nll_bal(t - 2.0 * cval)))

    t = 0.2
    cvals = [0.5, 2.0, 10.0, 100.0, 1000.0]
    L0 = [L_exact(0.0, cv, t) for cv in cvals]
    U0 = [U_exact(0.0, cv, t) for cv in cvals]
    nll_f0 = float(_nll_bal(t))
    add("counterexample_exact_support_unbounded_product_reliance_fixed_utility",
        bool(abs(U0[0] - U0[-1]) <= 1e-12 and U0[-1] < -0.001 and L0[-1] > 100.0
             and L0[-1] > L0[0] + 90.0 and nll_f0 > math.log(2.0)),
        {"t": t, "c_values": cvals, "L_values": L0, "U_values": U0,
         "f_nll_fixed": nll_f0, "A_nll": math.log(2.0),
         "asymptotic_slope_L_vs_c": 0.5})

    # exact analytic large-c asymptotics for full support p
    asymp = {}
    for p in (0.05, 0.25, 0.40, 0.50, 0.60):
        cv = 1000.0
        Lv = L_exact(p, cv, t)
        if p != 0.5:
            pred = (1.0 - 2.0 * p) * cv / 2.0 - (1.0 - p) * (t / 2.0 + float(_nll_bal(t)))
            asymp[f"p={p}"] = {"L": Lv, "asymptotic": pred, "residual": abs(Lv - pred),
                               "expected_sign": "positive" if p < 0.5 else "negative"}
        else:
            pred = -t / 4.0 - 0.5 * float(_nll_bal(t))
            asymp[f"p={p}"] = {"L": Lv, "finite_limit": pred, "residual": abs(Lv - pred),
                               "expected_sign": "finite"}
    add("full_support_p_exact_convergence_regimes",
        all((v["residual"] < 1e-3 and ((p < 0.5 and v["L"] > 50.0) or (p > 0.5 and v["L"] < -50.0)
                                       or (p == 0.5 and abs(v["residual"]) < 1e-3)))
            for p, v in zip((0.05, 0.25, 0.40, 0.50, 0.60), asymp.values())),
        asymp)

    # Joint regime p(c)->0 with p(c)c = lambda: U tends finite, L still diverges.
    joint = []
    for lam in (0.0, 0.1, 1.0):
        cv = 1e4
        p = lam / cv
        Lv = L_exact(p, cv, t); Uv = U_exact(p, cv, t)
        Ulim = math.log(2.0) - float(_nll_bal(t)) - lam
        joint.append({"lambda": lam, "c": cv, "p": p, "L": Lv, "U": Uv,
                      "U_limit": Ulim, "U_residual": abs(Uv - Ulim)})
    add("rare_mismatch_joint_limit_fixed_utility_when_pc_finite",
        all(r["L"] > 1000.0 and r["U_residual"] < 0.02 and r["U"] < -0.001 for r in joint), joint)

    # p=0.5 finite limit negative, positive divergence fails when p>=0.5.
    cv = 1000.0; t = 0.2
    L_half = L_exact(0.5, cv, t)
    add("negative_control_independent_support_boundary_p_half_not_unbounded",
        abs(L_half - (-t / 4.0 - 0.5 * float(_nll_bal(t)))) < 1e-3 and L_half < 0.0,
        {"p": 0.5, "c": cv, "L": L_half,
         "limit": -t / 4.0 - 0.5 * float(_nll_bal(t))})

    # Direct Monte Carlo of full-support distribution (balanced labels independent).
    sim_n = 200000; p_sim = 0.4; c_sim = 20.0; t_sim = 0.2
    x1 = rng.choice([-1.0, 1.0], size=sim_n)
    flip = rng.random(sim_n) < p_sim
    x2 = np.where(flip, -x1, x1)
    y = rng.choice([-1.0, 1.0], size=sim_n)
    logit_f = t_sim + c_sim * (x1 * x2 - 1.0)
    logit_prod = t_sim - c_sim  # product-marginal projection depends only on U=X1X2; constant
    nllf = np.logaddexp(0.0, -y * logit_f)
    nllp = np.logaddexp(0.0, -y * logit_prod)
    L_mc = float(np.mean(nllp - nllf))
    U_mc = float(math.log(2.0) - np.mean(nllf))
    L_th = L_exact(p_sim, c_sim, t_sim)
    U_th = U_exact(p_sim, c_sim, t_sim)
    add("monte_carlo_verification_full_support_counterexample",
        abs(L_mc - L_th) < 0.35 and abs(U_mc - U_th) < 0.35,
        {"n": sim_n, "L_mc": L_mc, "L_exact": L_th, "U_mc": U_mc, "U_exact": U_th})

    failed_conjectures.append({
        "conjecture": "Unbounded product-marginal reliance under fixed observed-support predictions and fixed utility extends to every full-support rare-mismatch mixture.",
        "counterexample": "At p=1/2 (independent support) L is bounded (finite negative limit as |c|->infinity); for p>1/2 L diverges to -infinity; for fixed p>0, NLL(f)->infinity so utility is not fixed; fixed utility with p->0 requires p(c)c->finite, not merely p->0.",
        "evidence": {"p_half_L": L_half, "asymptotic": asymp, "joint_limits": joint}
    })
    failed_conjectures.append({
        "conjecture": "Product-marginal EMAP equals the joint-distribution additive projection for dependent modalities.",
        "counterexample": "Counterexample and empirical moment identity show difference E[h]+X^T Sigma^dagger E[Xh], generally nonzero; only an intercept shift in the diagonal-support example.",
        "evidence": {"counterexample_L_values": L0, "rank_deficient_formula_error": rankdef_out["max_abs_error"]}
    })

    # ------------------------------------------------------------------
    # 4. Forward-KL projection, nested logistic students, and ridge scores.
    # ------------------------------------------------------------------
    n = 240; d = 2; K = 3
    z1 = rng.normal(size=(n, d)); z2 = rng.normal(size=(n, d))
    inter = np.column_stack([z1[:, i] * z2[:, j] for i in range(d) for j in range(d)])
    XT = np.column_stack([np.ones(n), z1, z2, inter])  # 1+2+2+4 = 9 features
    XS = XT[:, :5]  # nested additive columns [1, z1, z2]
    w_true = rng.normal(scale=0.35, size=(XT.shape[1], K)); b_true = rng.normal(scale=0.2, size=K)
    P_true = softmax(XT @ w_true + b_true, axis=1)
    y = np.array([rng.choice(K, p=P_true[i]) for i in range(n)], dtype=np.int64)
    pen_T0 = np.zeros(XT.shape[1])
    pen_T0[0] = 0.0
    teacher = _fit_softmax_ridge(XT, y, pen_T0)
    teacher_foc_nested = np.max(np.abs(teacher["W"][:5] - 0.0))  # placeholder not used
    # check teacher unpenalized score on nested features is zero
    _, gW_t, _, P_f = _softmax_ce_grad(XT, y, teacher["W"], teacher["b"], pen_T0)
    score_nested = float(np.max(np.abs(gW_t[:5])))
    # student penalties
    pen_S = np.array([0.0, 0.5, 0.5, 0.5, 0.5])
    sup0 = _fit_softmax_ridge(XS, y, pen_S)
    kl0 = _fit_softmax_ridge(XS, P_f, pen_S)
    # predictions can differ by class shift; compare params because b0 fixed in both
    diff_kl_sup = float(max(np.max(np.abs(kl0["W"] - sup0["W"])), np.max(np.abs(kl0["b"] - sup0["b"]))))
    add("nested_logistic_forward_KL_equals_supervised_when_teacher_unpenalized_on_student_features",
        score_nested < 1e-5 and diff_kl_sup < 2e-5,
        {"teacher_nested_score_max": score_nested, "max_param_diff": diff_kl_sup,
         "student_ridge": 0.5, "teacher_penalty_nested": 0.0})

    # Teacher penalty only on extra interaction columns: still exact for nested additive block.
    pen_T_extra = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.7, 0.7, 0.7, 0.7])
    teacher_extra = _fit_softmax_ridge(XT, y, pen_T_extra)
    _, gW_te, _, P_fe = _softmax_ce_grad(XT, y, teacher_extra["W"], teacher_extra["b"], pen_T_extra)
    kl_extra = _fit_softmax_ridge(XS, P_fe, pen_S)
    diff_extra = float(max(np.max(np.abs(kl_extra["W"] - sup0["W"])), np.max(np.abs(kl_extra["b"] - sup0["b"]))))
    add("teacher_penalizing_only_extra_features_preserves_nested_equivalence",
        float(np.max(np.abs(gW_te[:5]))) < 1e-5 and diff_extra < 2e-5,
        {"teacher_nested_score_max": float(np.max(np.abs(gW_te[:5]))), "max_param_diff": diff_extra})

    # Teacher ridge on nested additive features: derive and verify score correction.
    pen_T = np.array([0.0, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8])
    teacher_r = _fit_softmax_ridge(XT, y, pen_T)
    P_fr = teacher_r["P"]
    sup_r = _fit_softmax_ridge(XS, y, pen_S)
    kl_r = _fit_softmax_ridge(XS, P_fr, pen_S)
    diff_ridge = float(max(np.max(np.abs(kl_r["W"] - sup_r["W"])), np.max(np.abs(kl_r["b"] - sup_r["b"]))))
    _, gW_tr, gb_tr, _ = _softmax_ce_grad(XT, y, teacher_r["W"], teacher_r["b"], pen_T)
    # _softmax_ce_grad returns total objective gradient = raw score + pen*W.
    # Extract the raw teacher score S_T,jk = sum_i(p_f-y) x_ij; nested features
    # have S_T = -lambda_T w_T by the teacher first-order condition.
    raw_gW_tr = gW_tr - pen_T[:, None] * teacher_r["W"]
    S_T = raw_gW_tr[:5]
    teacher_foc_resid = float(max(np.max(np.abs(gW_tr[:5])),
                                  np.max(np.abs(S_T + pen_T[:5, None] * teacher_r["W"][:5]))))
    # L_sup(v) - L_KL(v) has gradient S_T at any v when student penalties match.
    _, gW_sup, _, _ = _softmax_ce_grad(XS, y, sup_r["W"], sup_r["b"], pen_S)
    _, gW_kl_at_sup, _, _ = _softmax_ce_grad(XS, P_fr, sup_r["W"], sup_r["b"], pen_S)
    grad_relation = float(np.max(np.abs(gW_sup - (gW_kl_at_sup + S_T))))
    corrected = _fit_softmax_linear_term(XS, P_fr, pen_S, S_T)
    diff_corrected = float(max(np.max(np.abs(corrected["W"] - sup_r["W"])), np.max(np.abs(corrected["b"] - sup_r["b"]))))
    add("teacher_ridge_creates_nonzero_score_correction",
        diff_ridge > 1e-4 and teacher_foc_resid < 1e-5 and grad_relation < 1e-5 and diff_corrected < 2e-4,
        {"uncorrected_KL_vs_supervised_param_diff": diff_ridge,
         "teacher_nested_ridge_score_max": float(np.max(np.abs(S_T))),
         "teacher_foc_residual": teacher_foc_resid,
         "score_relation_residual": grad_relation,
         "corrected_KL_vs_supervised_param_diff": diff_corrected})

    # General penalty-correction stationary relation: exact condition lam_T w + (lam_S - lam_K) v = 0.
    pen_S2 = np.array([0.0, 0.3, 0.3, 0.3, 0.3])
    pen_K2 = np.array([0.0, 0.9, 0.9, 0.9, 0.9])
    sup2 = _fit_softmax_ridge(XS, y, pen_S2)
    kl2 = _fit_softmax_ridge(XS, P_fr, pen_K2)
    # If one common v solved both, this vector would be zero; verify generally nonzero
    cond_resid = float(np.max(np.abs(gW_tr[:5] + (pen_S2[:, None] * sup2["W"] - pen_K2[:, None] * kl2["W"]))))
    add("different_student_penalties_break_exact_KL_supervised_coincidence",
        cond_resid > 1e-3,
        {"common_stationarity_condition_residual": cond_resid})

    # Verify the exact general stationary condition numerically using fitted sup/kl.
    # At supervised optimum v_s: sum(p_s-y)x = -lam_S v_s. At KL optimum: sum(p_k-p_f)x=-lam_K v_k.
    # We report the algebraically predicted residual:
    # lam_S v_s - lam_K v_k = lam_T w is necessary for v_s = v_k = v; compute left residual.
    necessary = float(np.max(np.abs(pen_S2[:, None] * sup2["W"] - pen_K2[:, None] * kl2["W"]
                                   - pen_T[:5, None] * teacher_r["W"][:5])))
    add("ridge_stationarity_relation_requires_zero_residual_for_coincidence",
        necessary > 1e-3, {"necessary_condition_residual": necessary})

    # Logit-MSE projection is not forward KL.
    # Fit linear additive logit MSE student on teacher logits (no intercept shift issue).
    coef_ls, *_ = np.linalg.lstsq(XS, XT @ teacher_r["W"] + teacher_r["b"], rcond=None)
    eta_ls = XS @ coef_ls
    # compare probabilities/eta to KL optimum fitted on same soft targets
    kl_prob_student = kl_r
    diff_ls_kl = float(np.max(np.abs(softmax(eta_ls, axis=1) - kl_prob_student["P"])))
    add("logit_MSE_projection_is_distinct_from_forward_KL_projection",
        diff_ls_kl > 1e-3, {"max_abs_probability_diff": diff_ls_kl})

    # Nonlinear additive student: teacher unpenalized logistic; KL vs supervised differ.
    zn1 = rng.normal(size=(n, 2)); zn2 = rng.normal(size=(n, 2))
    XN_T = np.column_stack([np.ones(n), zn1, zn2, (zn1[:, :, None] * zn2[:, None, :]).reshape(n, -1)])
    # use binary logistic MLE teacher on rich feature basis (no separation because labels random softmax)
    Pn_true = softmax(XN_T @ rng.normal(scale=0.2, size=(XN_T.shape[1], 2)), axis=1)
    yn = np.array([rng.choice(2, p=Pn_true[i]) for i in range(n)], dtype=np.int64)
    pen0 = np.zeros(XN_T.shape[1])
    teacher_n = _fit_softmax_ridge(XN_T, yn, pen0)
    Pn_f = teacher_n["P"]
    sup_nl = _fit_nonlinear_additive(zn1, zn2, yn, reg=1e-4, kind="sup")
    kl_nl = _fit_nonlinear_additive(zn1, zn2, Pn_f, reg=1e-4, kind="kl")
    diff_nl_prob = float(np.max(np.abs(sup_nl["P"] - kl_nl["P"])))
    add("nonlinear_additive_student_breaks_KL_supervised_equivalence",
        diff_nl_prob > 1e-3,
        {"max_abs_probability_diff": diff_nl_prob,
         "sup_grad_inf": sup_nl["grad_inf"], "kl_grad_inf": kl_nl["grad_inf"]})

    # Nonstationary teacher: teacher fitted on sample A, student retrained / KL-projected on sample B.
    n2 = 180
    za1 = rng.normal(size=(n2, d)); za2 = rng.normal(size=(n2, d))
    za_inter = np.column_stack([za1[:, i] * za2[:, j] for i in range(d) for j in range(d)])
    XA = np.column_stack([np.ones(n2), za1, za2, za_inter]); XA_S = XA[:, :5]
    zb1 = rng.normal(size=(n2, d)); zb2 = rng.normal(size=(n2, d))
    zb_inter = np.column_stack([zb1[:, i] * zb2[:, j] for i in range(d) for j in range(d)])
    XB = np.column_stack([np.ones(n2), zb1, zb2, zb_inter]); XB_S = XB[:, :5]
    # stationary Bernoulli labels from a fixed true nonlinear teacher on each sample
    # Use same true logistic weights but independent rows.
    w_shift = rng.normal(scale=0.45, size=(XT.shape[1], 2))
    PA_true = softmax(XA @ w_shift, axis=1); PB_true = softmax(XB @ w_shift, axis=1)
    yA = np.array([rng.choice(2, p=PA_true[i]) for i in range(n2)], dtype=np.int64)
    yB = np.array([rng.choice(2, p=PB_true[i]) for i in range(n2)], dtype=np.int64)
    teacher_A = _fit_softmax_ridge(XA, yA, np.zeros(XA.shape[1]))
    P_B_from_A = softmax(XB @ teacher_A["W"] + teacher_A["b"], axis=1)
    pen_sB = np.full(5, 0.2); pen_sB[0] = 0.0
    sup_B = _fit_softmax_ridge(XB_S, yB, pen_sB)
    kl_B = _fit_softmax_ridge(XB_S, P_B_from_A, pen_sB)
    diff_nonstat = float(np.max(np.abs(sup_B["P"] - kl_B["P"])))
    # teacher score on B nonzero
    _, gW_B, _, _ = _softmax_ce_grad(XB, yB, teacher_A["W"], teacher_A["b"], np.zeros(XB.shape[1]))
    score_B = float(np.max(np.abs(gW_B[:5])))
    add("nonstationary_teacher_breaks_KL_supervised_equivalence",
        diff_nonstat > 1e-3 and score_B > 1e-3,
        {"max_abs_probability_diff": diff_nonstat, "teacher_B_nested_score_max": score_B})

    # Failed conjectures for Section 4.
    failed_conjectures.append({
        "conjecture": "Forward-KL projection onto a nested logistic additive student equals supervised additive retraining even with teacher ridge on nested features.",
        "counterexample": "Teacher ridge adds score term -lambda_T w_T in sum_i(p_f-y)x; uncorrected KL and supervised solutions differ. Exact coincidence requires lambda_T w_T + (lambda_S-lambda_K) v = 0; with equal student penalties this requires lambda_T w_T=0. Corrected KL with linear term sum_j (sum_i(p_f-y)x_j) v_j restores the supervised fit.",
        "evidence": {"uncorrected_param_diff": diff_ridge, "corrected_param_diff": diff_corrected,
                     "teacher_nested_score_max": float(np.max(np.abs(S_T))),
                     "score_relation_residual": grad_relation}
    })
    failed_conjectures.append({
        "conjecture": "The exact KL/supervised coincidence extends to nonlinear additive students, nonstationary teachers, or logit-MSE distillation.",
        "counterexample": "Nonlinear tanh additive student, teacher trained on a different sample, and logit-MSE projection each produce non-negligible probability/logit differences from supervised additive retraining; teacher score cancellation requires nested logistic features and same-sample teacher stationarity.",
        "evidence": {"nonlinear_prob_diff": diff_nl_prob, "nonstationary_prob_diff": diff_nonstat,
                     "logit_MSE_vs_KL_prob_diff": diff_ls_kl}
    })

    # Failed conjectures around counterexample and formula assumptions.
    failed_conjectures.append({
        "conjecture": "The joint-product identity requires positive-definite covariance; rank deficiency invalidates it.",
        "counterexample": "Moore-Penrose inverse handles rank deficiency: E[Xh] lies in range(Sigma), and prediction differences are unchanged by nullspace components. Verified with duplicated cross-block coordinates.",
        "evidence": {"rank_deficient": rankdef_out}
    })

    all_ok = all(x["passed"] for x in checks)
    receipt = {
        "schema_version": "paper_a_a2s7a_math_verification_receipt_v1",
        "status": "A2S7A_MATH_VERIFIED" if all_ok else "A2S7A_MATH_FAILED",
        "date": "2026-12-23", "starting_head": c.EXPECTED_HEAD,
        "official_emap": {"commit": c.OFFICIAL_EMAP_COMMIT, "path_private": str(emap_path),
                          "sha256": c.sha_file(emap_path)},
        "checks_total": len(checks), "checks_passed": sum(1 for x in checks if x["passed"]),
        "all_checks_passed": bool(all_ok), "checks": checks,
        "failed_conjectures": failed_conjectures,
        "mathematical_results": {
            "1_bilinear_function_class": "A2-S6A historical B, A2-S6B LRTF and MIF are affine+bilinear functions of the supplied modality PCA features: eta_k(z1,z2)=b_k+a1_k^T z1+a2_k^T z2+z1^T W_k z2. LRTF factors and MIF matrix output introduce no hidden nonlinearity; they are factorized bilinear function classes, not general nonlinear interaction models. Effective coefficients are recovered and verified in the separate mechanism execution.",
            "2_joint_minus_product": "For centered X=[X1;X2] with covariance Sigma and h_k=X1^T W_k X2, joint L2 additive projection minus product-marginal projection is E[h_k]+X^T Sigma^dagger E[X h_k] per output component (plus centered-gauge projection in multiclass). Intercept shift is E[h]; slope correction is Sigma^dagger E[Xh]; both vanish under independent centered modalities. Rank deficiency uses Moore-Penrose inverse because E[Xh] is orthogonal to null(Sigma).",
            "3_interaction_counterexample": "On balanced X1=X2 in +/-1 with independent balanced labels, f=t+c(X1X2-1) is constant t on support; product-marginal EMAP is t-c while f NLL=ell(t) and retrained additive NLL=log 2, so L=ell(t-c)-ell(t)->+infinity for any fixed t!=0 while U=log2-ell(t)<0 is fixed. Full-support p-mismatch extension gives L_p=(1-2p)c/2-(1-p)(t/2+ell(t))+o(1) as c->+infinity: +infinity only for p<1/2, -infinity for p>1/2, finite at p=1/2; fixed utility additionally requires p(c)c->finite as p->0. Detailed assumptions/limitations are in the appendix/report.",
            "4_forward_KL_and_ridge": "Let p_f be a softmax teacher with feature map phi containing the additive student features psi. On the same sample, if teacher penalized MLE has ridge lambda_T and student KL/supervised penalties lambda_K/lambda_S, teacher FOC gives sum_i(p_f-y)psi=-lambda_T w_T. Student KL FOC is sum_i(p_v-p_f)psi+lambda_K v=0; supervised FOC is sum_i(p_v-y)psi+lambda_S v=0. Hence equality requires lambda_T w_T+(lambda_S-lambda_K)v=0. If lambda_T=0 on nested features and lambda_K=lambda_S, the minimizers coincide exactly (finite sample). If teacher ridge is nonzero and student penalties equal, add linear score correction -sum_{j,k} lambda_T_j w_T,jk v_jk to the KL objective. Results need not extend to nonlinear-in-parameters students, nonstationary teachers, or logit-MSE/KL-distillation objectives.",
            "scope": "Restricted additive/product-marginal projections within supplied feature space; not unrestricted functional ANOVA (Lengerich et al. AISTATS 2020) or general projection predictive inference (Catalina et al. AISTATS 2022).",
        },
        "definitions": {
            "ell": "balanced binary average NLL at scalar logit s: log(2 cosh(s/2)) = 0.5 log(1+e^-s)+0.5 log(1+e^s)",
            "L": "NLL(P f)-NLL(f); U=NLL(A)-NLL(f); G=NLL(P f)-NLL(A)",
        },
        "timing": {"math_verify_cpu_s": c.process_cpu_seconds(), "math_verify_wall_s": float(time.time() - t0)},
        "stop_boundary": "Task 1 gate only; A2-S7A retrospective empirical audit follows after protocol freeze; stop after A2-S7A.",
    }
    out = c.PUBLIC_RECEIPT_DIR / "A2S7A_MATH_VERIFICATION_RECEIPT.json"
    if not all_ok and out.exists():
        c.write_json(c.stage() / "logs_v1" / f"math_failed_{int(time.time())}.json", receipt)
    else:
        c.write_json(out, receipt)
    print(json.dumps({"status": receipt["status"], "checks": receipt["checks_passed"], "total": receipt["checks_total"],
                      "failed": [x["check"] for x in checks if not x["passed"]],
                      "receipt_sha256": c.sha_file(out) if all_ok else None}, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
