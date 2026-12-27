#!/usr/bin/env python3
"""PB-R1A production models, metrics and linear solvers (CPU, float64).

Methods:
- supervised multinomial logistic references / teacher (sklearn L-BFGS)
- LightAlign-style full-feature ridge with label-free GCV alpha selection
- direct teacher-logit ridge (same GCV rule)
- orthogonal Procrustes with rectangular canonical solution
- standard soft-label distillation (linear softmax student, teacher T=1)
- historical predictive alignment (prior PB-P2A G operator-commutator math),
  dense solve in PCA16 and matrix-free preconditioned CG in native space
"""
from __future__ import annotations

import math
import os
import time

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, precision_recall_fscore_support

from pbr1a_common import (
    LABELS_ALL, LABELS_FG, NUM_CLASSES, RIDGE_ALPHAS,
    OPERATOR_RHO, HISTORICAL_LAMBDA, HISTORICAL_GAMMA, HISTORICAL_HORIZONS,
    PCG_MAXITER, PCG_RTOL,
)


def softmax_np(z):
    z = np.asarray(z, dtype=np.float64)
    m = np.max(z, axis=1, keepdims=True)
    e = np.exp(z - m)
    return e / np.sum(e, axis=1, keepdims=True)


def argmax_first(logits):
    return np.argmax(np.asarray(logits, dtype=np.float64), axis=1).astype(np.int64)


def compute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.shape != y_pred.shape:
        raise ValueError("metric shape mismatch")
    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS_ALL, average=None, zero_division=0
    )
    per_class = {}
    for c in LABELS_ALL:
        per_class[str(c)] = {
            "precision": float(p[c]),
            "recall": float(r[c]),
            "f1": float(f1[c]),
            "support": int(sup[c]),
        }
    macro_f1 = float(np.mean(f1[LABELS_ALL]))
    foreground_macro_f1 = float(np.mean(f1[LABELS_FG]))
    bacc = float(balanced_accuracy_score(y_true, y_pred))
    acc = float(np.mean(y_true == y_pred))
    return {
        "macro_f1": macro_f1,
        "foreground_macro_f1": foreground_macro_f1,
        "balanced_accuracy": bacc,
        "accuracy": acc,
        "per_class": per_class,
        "n_samples": int(y_true.shape[0]),
    }


def fit_logistic(X, y, C=1.0, max_iter=1000, tol=1e-4, class_weight="balanced"):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    uniq = np.unique(y)
    if X.ndim != 2 or X.shape[0] != y.shape[0]:
        raise ValueError("logistic shape mismatch")
    if uniq.size == 1:
        W = np.zeros((NUM_CLASSES, X.shape[1]), dtype=np.float64)
        b = np.full(NUM_CLASSES, -1e9, dtype=np.float64)
        b[int(uniq[0])] = 0.0
        return {
            "W": W, "b": b, "classes": [int(c) for c in uniq],
            "n_iter": [0], "converged": True, "coef_norm": 0.0,
            "solver": "constant_single_class",
        }
    clf = LogisticRegression(
        C=float(C), solver="lbfgs", max_iter=int(max_iter), tol=float(tol),
        class_weight=class_weight, fit_intercept=True,
    )
    clf.fit(X, y)
    W = np.full((NUM_CLASSES, X.shape[1]), 0.0, dtype=np.float64)
    b = np.full(NUM_CLASSES, -1e9, dtype=np.float64)
    classes = [int(c) for c in clf.classes_]
    if len(classes) == 2:
        # sklearn binary lbfgs stores one coefficient row for classes_[1] vs classes_[0].
        coef_bin = np.asarray(clf.coef_[0], dtype=np.float64)
        int_bin = float(np.asarray(clf.intercept_).reshape(-1)[0])
        W[classes[0], :] = -0.5 * coef_bin
        b[classes[0]] = -0.5 * int_bin
        W[classes[1], :] = 0.5 * coef_bin
        b[classes[1]] = 0.5 * int_bin
    else:
        for idx, c in enumerate(classes):
            W[c, :] = clf.coef_[idx, :]
            b[c] = float(np.asarray(clf.intercept_).reshape(-1)[idx])
    n_iter = [int(v) for v in np.ravel(clf.n_iter_)]
    return {
        "W": W, "b": b, "classes": [int(c) for c in clf.classes_],
        "n_iter": n_iter,
        "converged": bool(all(v < int(max_iter) for v in n_iter)),
        "coef_norm": float(np.linalg.norm(clf.coef_)),
        "solver": "sklearn_LogisticRegression_lbfgs",
    }


def predict_logits(model, X):
    X = np.asarray(X, dtype=np.float64)
    return X @ model["W"].T + model["b"][None, :]


def fit_ridge_gcv(X, Y, alphas=None):
    """Full-feature ridge with closed-form GCV over a fixed alpha grid (label-free)."""
    if alphas is None:
        alphas = RIDGE_ALPHAS
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    n, d = X.shape
    if n == 0 or d == 0:
        raise ValueError("empty ridge fit")
    mx = np.mean(X, axis=0)
    my = np.mean(Y, axis=0)
    Xc = X - mx[None, :]
    Yc = Y - my[None, :]
    G = Xc.T @ Xc
    G = 0.5 * (G + G.T)
    eigvals, V = np.linalg.eigh(G)
    s = np.maximum(eigvals, 0.0)
    XtY = Xc.T @ Yc
    C = V.T @ XtY
    y_norm2 = float(np.sum(Yc * Yc))
    c_norms2 = np.sum(C * C, axis=1)
    gcv = {}
    best_alpha = None
    best_score = None
    for alpha in [float(a) for a in alphas]:
        denom_s = s + alpha
        df = float(np.sum(s / denom_s))
        rss = y_norm2 - float(np.sum(c_norms2 * (s + 2.0 * alpha) / (denom_s * denom_s)))
        if rss < 0.0 and abs(rss) < 1e-8 * max(y_norm2, 1.0):
            rss = 0.0
        rss = max(rss, 0.0)
        shrink = 1.0 - df / float(n)
        score = float((rss / float(n * Y.shape[1])) / (shrink * shrink)) if shrink > 1e-15 else float("inf")
        gcv[str(alpha)] = score
        if best_score is None or score < best_score:
            best_score = score
            best_alpha = alpha
    return {
        "mx": mx, "my": my, "V": V, "s": s, "C": C,
        "alpha": float(best_alpha), "alphas": [float(a) for a in alphas],
        "gcv": gcv, "n_rows": int(n), "n_targets": int(Y.shape[1]),
        "y_norm2": y_norm2,
    }


def ridge_coef_at_alpha(fit, alpha=None):
    alpha = float(fit["alpha"] if alpha is None else alpha)
    return fit["V"] @ (fit["C"] / (fit["s"] + alpha)[:, None])


def ridge_map_at_alpha(fit, alpha=None):
    B = ridge_coef_at_alpha(fit, alpha)
    return B, fit["mx"], fit["my"]


def ridge_composite_map(fit, teacher_W, teacher_b, alpha=None):
    alpha = float(fit["alpha"] if alpha is None else alpha)
    Cwt = fit["C"] @ teacher_W.T  # d x 19
    M = fit["V"] @ (Cwt / (fit["s"] + alpha)[:, None])
    bias = fit["my"] @ teacher_W.T + teacher_b
    return M, bias


def ridge_logits_via_teacher(fit, X_eval, teacher_W, teacher_b, alpha=None):
    """Compose ridge IMU->video map with frozen linear teacher logits."""
    M, bias = ridge_composite_map(fit, teacher_W, teacher_b, alpha)
    return (np.asarray(X_eval, dtype=np.float64) - fit["mx"][None, :]) @ M + bias[None, :]


def direct_logit_ridge_logits(fit, X_eval, alpha=None):
    B, mx, my = ridge_map_at_alpha(fit, alpha)
    return (np.asarray(X_eval, dtype=np.float64) - mx[None, :]) @ B + my[None, :]


def fit_procrustes(X, Y):
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    mx = np.mean(X, axis=0)
    my = np.mean(Y, axis=0)
    Xc = X - mx[None, :]
    Yc = Y - my[None, :]
    cross = Xc.T @ Yc
    U, sv, Vt = np.linalg.svd(cross, full_matrices=False)
    Q = U @ Vt  # shape (d_x, d_y), Q Q^T = I when rank permits
    return {
        "Q": Q, "mx": mx, "my": my, "singular_values": sv,
        "n_rows": int(X.shape[0]),
        "orthogonality_error": float(np.max(np.abs(Q @ Q.T - np.eye(Q.shape[0]))))
        if Q.shape[0] <= Q.shape[1] else None,
        "row_orthogonality_error": float(np.max(np.abs(Q @ Q.T - np.eye(Q.shape[0]))))
        if Q.shape[0] <= Q.shape[1] else None,
    }


def procrustes_logits_via_teacher(fit, X_eval, teacher_W, teacher_b):
    Q = fit["Q"]
    M = Q @ teacher_W.T
    bias = fit["my"] @ teacher_W.T + teacher_b
    return (np.asarray(X_eval, dtype=np.float64) - fit["mx"][None, :]) @ M + bias[None, :]


def fit_soft_distillation(X, P, C=1.0, maxiter=400, ftol=1e-12, gtol=1e-7):
    """Linear softmax student trained by KL/soft cross-entropy to teacher probabilities."""
    X = np.asarray(X, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    n, d = X.shape
    k = NUM_CLASSES
    if P.shape != (n, k):
        raise ValueError("soft target shape mismatch")
    P = P / np.sum(P, axis=1, keepdims=True)
    init_W = np.zeros((d, k), dtype=np.float64)
    prior = np.maximum(np.mean(P, axis=0), 1e-12)
    init_b = np.log(prior)
    x0 = np.concatenate([init_W.reshape(-1, order="F"), init_b])
    f_calls = {"n": 0}

    def unpack(theta):
        W = theta[: d * k].reshape((d, k), order="F")
        b = theta[d * k:]
        return W, b

    def objective(theta):
        f_calls["n"] += 1
        W, b = unpack(theta)
        logits = X @ W + b[None, :]
        m = np.max(logits, axis=1, keepdims=True)
        shifted = logits - m
        lse = m[:, 0] + np.log(np.sum(np.exp(shifted), axis=1))
        ce = lse - np.sum(P * logits, axis=1)
        loss = 0.5 * float(np.sum(W * W)) + float(C) * float(np.sum(ce))
        Q = softmax_np(logits)
        diff = Q - P
        grad_W = W + float(C) * (X.T @ diff)
        grad_b = float(C) * np.sum(diff, axis=0)
        grad = np.concatenate([grad_W.reshape(-1, order="F"), grad_b])
        return loss, grad

    res = minimize(
        objective, x0, method="L-BFGS-B", jac=True,
        options={"maxiter": int(maxiter), "ftol": float(ftol), "gtol": float(gtol), "maxls": 50},
    )
    W, b = unpack(res.x)
    gnorm = float(np.max(np.abs(res.jac))) if res.jac is not None else None
    return {
        "W": W, "b": b, "C": float(C),
        "success": bool(res.success), "status": int(res.status),
        "message": str(res.message), "nit": int(res.nit),
        "fun": float(res.fun), "grad_inf_norm": gnorm,
        "function_calls": int(f_calls["n"]),
    }


def predict_soft_distill(model, X):
    return np.asarray(X, dtype=np.float64) @ model["W"] + model["b"][None, :]


def fit_direct_operators(trajs, horizons=None, rho=OPERATOR_RHO):
    """Normalized-loss ridge direct temporal operators within unpaired modality pools."""
    if horizons is None:
        horizons = HISTORICAL_HORIZONS
    if not trajs:
        raise ValueError("no trajectories")
    d = int(trajs[0].shape[1])
    ops = {}
    for h in [int(x) for x in horizons]:
        G = np.zeros((d, d), dtype=np.float64)
        RHS = np.zeros((d, d), dtype=np.float64)
        N = 0
        for x in trajs:
            x = np.asarray(x, dtype=np.float64)
            if x.shape[0] <= h:
                continue
            prev = x[:-h]
            nxt = x[h:]
            G += prev.T @ prev
            RHS += prev.T @ nxt
            N += int(prev.shape[0])
        if N <= 0:
            raise ValueError("no lag pairs")
        G[np.diag_indices(d)] += float(N * rho)
        B = np.linalg.solve(G, RHS)
        ops[h] = B.T
    return ops


def historical_objective_terms(W, ops_x, ops_y, X_cols, Y_cols,
                               lam=HISTORICAL_LAMBDA, gamma=HISTORICAL_GAMMA):
    W = np.asarray(W, dtype=np.float64)
    X = np.asarray(X_cols, dtype=np.float64)
    Y = np.asarray(Y_cols, dtype=np.float64)
    m = X.shape[1]
    anchor = float(np.sum((W @ X - Y) ** 2) / float(m))
    op_sum = 0.0
    hs = sorted(ops_x.keys())
    for h in hs:
        Ax = np.asarray(ops_x[h], dtype=np.float64)
        Ay = np.asarray(ops_y[h], dtype=np.float64)
        op_sum += float(np.sum((Ay @ W - W @ Ax) ** 2))
    operator = float(op_sum / max(len(hs), 1))
    ridge = float(np.sum(W * W))
    total = anchor + float(lam) * operator + float(gamma) * ridge
    return {"anchor": anchor, "operator": operator, "ridge": ridge, "total": total}


def historical_solve_dense_pca16(ops_x, ops_y, X_cols, Y_cols,
                                 lam=HISTORICAL_LAMBDA, gamma=HISTORICAL_GAMMA):
    """Exact prior PB-P2A G normal-equation solve in low-dimensional space."""
    X = np.asarray(X_cols, dtype=np.float64)
    Y = np.asarray(Y_cols, dtype=np.float64)
    dx, m = X.shape
    dy = Y.shape[0]
    hs = sorted(ops_x.keys())
    I_dx = np.eye(dx, dtype=np.float64)
    I_dy = np.eye(dy, dtype=np.float64)
    K = np.kron((X @ X.T) / float(m), I_dy)
    for h in hs:
        Ax = np.asarray(ops_x[h], dtype=np.float64)
        Ay = np.asarray(ops_y[h], dtype=np.float64)
        K += (float(lam) / len(hs)) * (
            np.kron(I_dx, Ay.T @ Ay)
            + np.kron(Ax @ Ax.T, I_dy)
            - np.kron(Ax.T, Ay.T)
            - np.kron(Ax, Ay)
        )
    K += float(gamma) * np.eye(dx * dy)
    b = (Y @ X.T).reshape(-1, order="F") / float(m)
    w = np.linalg.solve(K, b)
    W = w.reshape((dy, dx), order="F")
    terms = historical_objective_terms(W, ops_x, ops_y, X, Y, lam, gamma)
    return {
        "W": W, "converged": True, "solver": "dense_normal_equations",
        "iterations": 1, "relative_residual": 0.0, "objective_terms": terms,
        "condition_number": None,
    }


def historical_solve_native_pcg(ops_x, ops_y, X_cols, Y_cols,
                                lam=HISTORICAL_LAMBDA, gamma=HISTORICAL_GAMMA,
                                maxiter=PCG_MAXITER, rtol=PCG_RTOL):
    """Matrix-free preconditioned CG for the same operator-commutator objective."""
    X = np.asarray(X_cols, dtype=np.float64)
    Y = np.asarray(Y_cols, dtype=np.float64)
    dx, m = X.shape
    dy = Y.shape[0]
    hs = sorted(ops_x.keys())
    xxT = X @ X.T
    rhs = (Y @ X.T) / float(m)
    ops = [(np.asarray(ops_x[h], dtype=np.float64),
            np.asarray(ops_y[h], dtype=np.float64)) for h in hs]
    diag = np.tile((np.diag(xxT) / float(m))[None, :], (dy, 1))
    diag += float(gamma)
    for Ax, Ay in ops:
        diag_ay = np.sum(Ay * Ay, axis=0)
        diag_ax = np.sum(Ax * Ax, axis=0)
        diag += (float(lam) / len(ops)) * (
            diag_ay[:, None] + diag_ax[None, :]
            - 2.0 * np.diag(Ay)[:, None] * np.diag(Ax)[None, :]
        )
    diag = np.maximum(diag, 1e-15)

    def matvec(V):
        out = (V @ xxT) / float(m)
        for Ax, Ay in ops:
            diff = Ay @ V - V @ Ax
            out += (float(lam) / len(ops)) * (Ay.T @ diff - diff @ Ax.T)
        out += float(gamma) * V
        return out

    W = np.zeros((dy, dx), dtype=np.float64)
    r = rhs.copy()
    z = r / diag
    p = z.copy()
    rz = float(np.sum(r * z))
    bnorm = float(np.linalg.norm(rhs))
    rel = 1.0 if bnorm > 0 else 0.0
    it = 0
    for it in range(1, int(maxiter) + 1):
        Ap = matvec(p)
        denom = float(np.sum(p * Ap))
        if denom <= 0.0 or not math.isfinite(denom):
            break
        alpha = rz / denom
        W += alpha * p
        r -= alpha * Ap
        rel = float(np.linalg.norm(r) / bnorm) if bnorm > 0 else 0.0
        if rel <= float(rtol):
            break
        z = r / diag
        rz_new = float(np.sum(r * z))
        if rz == 0.0 or not math.isfinite(rz_new):
            break
        beta = rz_new / rz
        p = z + beta * p
        rz = rz_new
    # recompute residual from final W for an honest certificate
    final_res = rhs - matvec(W)
    final_rel = float(np.linalg.norm(final_res) / bnorm) if bnorm > 0 else 0.0
    terms = historical_objective_terms(W, ops_x, ops_y, X, Y, lam, gamma)
    return {
        "W": W, "converged": bool(final_rel <= float(rtol)),
        "solver": "preconditioned_conjugate_gradient_matrix_free",
        "iterations": int(it), "relative_residual": float(final_rel),
        "requested_rtol": float(rtol), "maxiter": int(maxiter),
        "objective_terms": terms, "condition_number": None,
    }
