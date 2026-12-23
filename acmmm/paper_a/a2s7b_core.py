"""A2-S7B synthetic distribution, exact-risk, fitting, and projection core."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import expit

X_VALUES = (-1, 0, 1)
Z_VALUES = (-1, 1)
CELLS = [(x, z) for x in X_VALUES for z in Z_VALUES]
CELL_X = np.asarray([x for x, _ in CELLS], dtype=np.float64)
CELL_Z = np.asarray([z for _, z in CELLS], dtype=np.float64)
CELL_XZ = CELL_X * CELL_Z
N_CELLS = len(CELLS)


def dist_probs(a: float, b: float) -> np.ndarray:
    p = (1.0 + CELL_Z * (a * CELL_X + b * (CELL_X ** 2 - 2.0 / 3.0))) / 6.0
    return np.asarray(p, dtype=np.float64)


def true_logit_cells(gt: dict[str, Any]) -> np.ndarray:
    if gt.get("pure_interaction", False):
        return gt["gamma"] * CELL_XZ
    return gt["gamma"] * CELL_X + gt.get("delta", 0.0) * CELL_XZ


def sample_features(rng: np.random.Generator, n: int, a: float, b: float):
    probs = dist_probs(a, b)
    idx = rng.choice(N_CELLS, size=int(n), p=probs)
    return CELL_X[idx].copy(), CELL_Z[idx].copy()


def sample_labels(rng: np.random.Generator, x: np.ndarray, z: np.ndarray, gt: dict[str, Any]) -> np.ndarray:
    if gt.get("pure_interaction", False):
        g = gt["gamma"] * x * z
    else:
        g = gt["gamma"] * x + gt.get("delta", 0.0) * x * z
    return (rng.random(x.size) < expit(g)).astype(np.int64)


def design(x: np.ndarray, z: np.ndarray, kind: str) -> np.ndarray:
    if kind == "additive":
        return np.column_stack([np.ones(x.size), x, z])
    if kind == "bilinear":
        return np.column_stack([np.ones(x.size), x, z, x * z])
    raise ValueError(kind)


def pred_cells(w: np.ndarray, kind: str) -> np.ndarray:
    if kind == "additive":
        return w[0] + w[1] * CELL_X + w[2] * CELL_Z
    if kind == "bilinear":
        return w[0] + w[1] * CELL_X + w[2] * CELL_Z + w[3] * CELL_XZ
    raise ValueError(kind)


def risk_cells(eta_cells: np.ndarray, probs: np.ndarray, gt: dict[str, Any]) -> float:
    """Exact population NLL for six-cell logit vector eta_cells."""
    p_y = expit(true_logit_cells(gt))
    eta = np.asarray(eta_cells, dtype=np.float64)
    loss = p_y * np.logaddexp(0.0, -eta) + (1.0 - p_y) * np.logaddexp(0.0, eta)
    return float(np.sum(probs * loss))


def logit_rmse_cells(eta_a: np.ndarray, eta_b: np.ndarray, probs: np.ndarray) -> float:
    return float(np.sqrt(np.sum(probs * (np.asarray(eta_a) - np.asarray(eta_b)) ** 2)))


def _logistic_obj_grad(w: np.ndarray, X: np.ndarray, y: np.ndarray, lam: float):
    eta = X @ w
    loss = float(np.sum(np.logaddexp(0.0, eta) - y * eta) + 0.5 * lam * np.sum(w[1:] ** 2))
    p = expit(eta)
    grad = X.T @ (p - y)
    grad[1:] += lam * w[1:]
    return loss, grad


def fit_logistic_ridge(X: np.ndarray, y: np.ndarray, lam: float, *,
                       tol: float = 1e-9, max_iter: int = 50) -> dict[str, Any]:
    """Deterministic damped Newton fit of ridge logistic objective (unpenalized intercept)."""
    X = np.asarray(X, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    p_dim = X.shape[1]
    n = X.shape[0]
    sum_y = float(y.sum())
    if sum_y == 0.0 or sum_y == float(n):
        # Documented numerical boundary fallback for identical training labels.
        b = math.log((sum_y + 0.5) / (n - sum_y + 0.5))
        w = np.zeros(p_dim, dtype=np.float64); w[0] = b
        return {"w": w, "fallback_constant_labels": True, "iterations": 0,
                "grad_inf": float(np.max(np.abs(_logistic_obj_grad(w, X, y, lam)[1]))), "converged": True}
    w = np.zeros(p_dim, dtype=np.float64)
    obj, grad = _logistic_obj_grad(w, X, y, lam)
    iterations = 0
    for it in range(1, int(max_iter) + 1):
        iterations = it
        g_inf = float(np.max(np.abs(grad)))
        if g_inf <= tol:
            break
        eta = X @ w
        prob = expit(eta)
        wgt = np.maximum(prob * (1.0 - prob), 1e-12)
        H = X.T @ (X * wgt[:, None])
        H[1:, 1:] += lam * np.eye(p_dim - 1)
        H[0, 0] += 1e-12
        try:
            step = np.linalg.solve(H, -grad)
        except np.linalg.LinAlgError:
            step = -grad / np.maximum(np.diag(H), 1e-12)
        dirderiv = float(np.dot(grad, step))
        if not np.isfinite(dirderiv) or dirderiv >= 0:
            step = -grad / np.maximum(np.diag(H), 1e-12)
            dirderiv = float(np.dot(grad, step))
        alpha = 1.0
        accepted = False
        gnorm_current = float(np.max(np.abs(grad)))
        for _ in range(50):
            w_new = w + alpha * step
            obj_new, grad_new = _logistic_obj_grad(w_new, X, y, lam)
            armijo = bool(np.isfinite(obj_new) and obj_new <= obj + 1e-4 * alpha * dirderiv)
            gnorm_new = float(np.max(np.abs(grad_new)))
            # At the float64 objective plateau, an objective decrease can be below
            # machine resolution while the full Newton step still reduces the score
            # gradient to tolerance. Accept such a near-optimum step only if alpha=1
            # and the gradient norm strictly decreases without material objective rise.
            near_plateau = bool(alpha == 1.0 and np.isfinite(obj_new) and gnorm_new < gnorm_current
                                and obj_new <= obj + 1e-11 * max(1.0, abs(obj)))
            if armijo or near_plateau:
                w, obj, grad = w_new, obj_new, grad_new
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break
        if float(np.max(np.abs(grad))) <= tol:
            break
    g_inf = float(np.max(np.abs(grad)))
    return {"w": w, "iterations": iterations, "grad_inf": g_inf,
            "converged": bool(g_inf <= 1e-8), "fallback_constant_labels": False,
            "objective": float(obj)}


def fit_with_tuning(x: np.ndarray, z: np.ndarray, y: np.ndarray, kind: str,
                    lambda_grid: list[float], n_folds: int = 3) -> dict[str, Any]:
    """3-fold train-only CV tuning + full refit; deterministic folds = row index mod 3."""
    X = design(x, z, kind)
    n = X.shape[0]
    folds = np.arange(n, dtype=np.int64) % int(n_folds)
    records = []
    best_lam = None; best_val = float("inf"); best_details = None
    for lam in lambda_grid:
        val_nlls = []
        grad_infs = []
        for k in range(int(n_folds)):
            tr = folds != k; va = folds == k
            if not np.any(va) or not np.any(tr):
                continue
            fit = fit_logistic_ridge(X[tr], y[tr], float(lam))
            eta_va = X[va] @ fit["w"]
            nll = float(np.mean(np.logaddexp(0.0, eta_va) - y[va] * eta_va))
            val_nlls.append(nll); grad_infs.append(fit["grad_inf"])
        mean_val = float(np.mean(val_nlls))
        rec = {"lambda": float(lam), "fold_val_nll": [float(v) for v in val_nlls],
               "mean_val_nll": mean_val, "max_grad_inf": float(max(grad_infs))}
        records.append(rec)
        if mean_val < best_val - 1e-12:
            best_val = mean_val; best_lam = float(lam); best_details = rec
    fit_full = fit_logistic_ridge(X, y, float(best_lam))
    return {"w": fit_full["w"], "selected_lambda": float(best_lam),
            "mean_val_nll": float(best_val), "fit": fit_full, "cv_records": records,
            "kind": kind, "fallback_constant_labels": fit_full["fallback_constant_labels"]}


def affine_centered_cells(coef: np.ndarray, xbar: float, zbar: float) -> np.ndarray:
    """Evaluate coef[0]+coef[1]*(x-xbar)+coef[2]*(z-zbar) on six cells."""
    return coef[0] + coef[1] * (CELL_X - xbar) + coef[2] * (CELL_Z - zbar)


def training_projections_bilinear(w: np.ndarray, x_train: np.ndarray, z_train: np.ndarray,
                                  a_true: float, b_true: float, gt: dict[str, Any]) -> dict[str, Any]:
    """Training-only D2, D2-I, D2-S, D3 projections plus population projections/targets.

    Returns coefficients in centered training coordinates and six-cell logit vectors,
    plus exact population risk values and logit/risk estimation errors.
    """
    b, aX, aZ, W = [float(v) for v in w]
    xbar = float(np.mean(x_train)); zbar = float(np.mean(z_train))
    bc = b + aX * xbar + aZ * zbar + W * xbar * zbar
    aXc = aX + W * zbar
    aZc = aZ + W * xbar
    D2_coef = np.asarray([bc, aXc, aZc], dtype=np.float64)
    X_fit = design(x_train, z_train, "bilinear")
    eta_train = X_fit @ w
    U = np.column_stack([np.ones(x_train.size), x_train - xbar, z_train - zbar])
    D3_coef, *_ = np.linalg.lstsq(U, eta_train, rcond=None)
    D2I_coef = np.asarray([D3_coef[0], aXc, aZc], dtype=np.float64)
    D2S_coef = np.asarray([bc, D3_coef[1], D3_coef[2]], dtype=np.float64)
    probs = dist_probs(a_true, b_true)
    D2_cells = affine_centered_cells(D2_coef, xbar, zbar)
    D2I_cells = affine_centered_cells(D2I_coef, xbar, zbar)
    D2S_cells = affine_centered_cells(D2S_coef, xbar, zbar)
    D3_cells = affine_centered_cells(D3_coef, xbar, zbar)
    f_cells = pred_cells(w, "bilinear")
    # True population product marginal for this bilinear function under uniform marginals:
    D2_pop_cells = b + aX * CELL_X + aZ * CELL_Z
    # True population joint LS additive projection under P_{a,b}
    Bmat = np.column_stack([np.ones(N_CELLS), CELL_X, CELL_Z])
    A = Bmat.T @ (probs[:, None] * Bmat)
    rhs = Bmat.T @ (probs * f_cells)
    coef3_pop = np.linalg.solve(A, rhs)
    D3_pop_cells = Bmat @ coef3_pop
    return {
        "xbar": xbar, "zbar": zbar,
        "D2_coef": D2_coef, "D2I_coef": D2I_coef, "D2S_coef": D2S_coef, "D3_coef": D3_coef,
        "D2_cells": D2_cells, "D2I_cells": D2I_cells, "D2S_cells": D2S_cells, "D3_cells": D3_cells,
        "f_cells": f_cells,
        "D2_pop_cells": D2_pop_cells, "D3_pop_cells": D3_pop_cells,
        "population_coef3": coef3_pop,
    }


def fixed_teacher_metrics(w_fixed: np.ndarray, x_train: np.ndarray, z_train: np.ndarray,
                          a_true: float, b_true: float, gt: dict[str, Any],
                          A_star_logits_cells: np.ndarray) -> dict[str, Any]:
    """Fixed-teacher training-only projection risk metrics on exact population."""
    proj = training_projections_bilinear(w_fixed, x_train, z_train, a_true, b_true, gt)
    probs = dist_probs(a_true, b_true)
    eta_f = pred_cells(w_fixed, "bilinear")
    R_f = risk_cells(eta_f, probs, gt)
    R_Astar = risk_cells(A_star_logits_cells, probs, gt)
    R = {name: risk_cells(proj[f"{name}_cells"], probs, gt)
         for name in ("D2", "D2I", "D2S", "D3")}
    U = R_Astar - R_f
    return {
        "R_f": R_f, "R_Astar": R_Astar, "U_fixed": U,
        "R_D2": R["D2"], "R_D2I": R["D2I"], "R_D2S": R["D2S"], "R_D3": R["D3"],
        "L_D2": R["D2"] - R_f, "L_D2I": R["D2I"] - R_f,
        "L_D2S": R["D2S"] - R_f, "L_D3": R["D3"] - R_f,
        "G_D2": R["D2"] - R_Astar, "G_D3": R["D3"] - R_Astar,
        "D3_minus_D2_risk": R["D3"] - R["D2"],
        "logit_error_D2": logit_rmse_cells(proj["D2_cells"], proj["D2_pop_cells"], probs),
        "logit_error_D3": logit_rmse_cells(proj["D3_cells"], proj["D3_pop_cells"], probs),
        "logit_rms_D3_D2": logit_rmse_cells(proj["D3_cells"], proj["D2_cells"], probs),
        "logit_D3_table": proj["D3_cells"].tolist(), "logit_D2_table": proj["D2_cells"].tolist(),
    }
