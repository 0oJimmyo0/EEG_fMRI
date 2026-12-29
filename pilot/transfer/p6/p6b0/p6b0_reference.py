#!/usr/bin/env python3
"""P6-B0 independent reference formulas for synthetic verification utilities.

Public-safe and synthetic-only: no real participant/scan data or BOLD values.
Implements the frozen P6-B0 readout/metric/uncertainty arithmetic as a clean
reference for tests and the independent verifier. Official API semantics
follow scikit-learn 1.8.0 documentation:
- Ridge: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html
  (objective ||y-Xw||^2 + alpha||w||^2, fit_intercept=True, solver='svd')
- StandardScaler: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html
  (biased ddof=0 standard deviation; zero-variance features handled explicitly)
- PCA: https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html
  (SVD linear projection; train-only fit, fixed component count)
Ridge effective-df formula uses singular values of the centered standardized
design; the project convention excludes the unpenalized intercept from reported
feature df (historical P3/P5/P6-A0 contracts).
"""
from __future__ import annotations

import itertools
import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats


def standardize_fit(X_train: np.ndarray):
    """Fit StandardScaler-equivalent mean and ddof=0 scale on training rows only."""
    X = np.asarray(X_train, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError("X_train must be 2D")
    if not np.isfinite(X).all():
        raise ValueError("non-finite X_train")
    mean = X.mean(axis=0)
    scale = X.std(axis=0, ddof=0)
    # Frozen zero-variance rule: keep column centered at zero with unit scale.
    zero_var = scale <= 0.0
    scale = np.where(zero_var, 1.0, scale)
    return mean, scale, zero_var


def standardize_transform(X: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    Xa = np.asarray(X, dtype=np.float64)
    if Xa.ndim != 2 or Xa.shape[1] != mean.shape[0]:
        raise ValueError("feature dimension mismatch")
    if not np.isfinite(Xa).all():
        raise ValueError("non-finite X")
    return (Xa - mean[None, :]) / scale[None, :]


def ridge_fit_standardized(X_train: np.ndarray, Y_train: np.ndarray, alpha_normalized: float):
    """Train-only StandardScaler + multi-output Ridge(solver='svd', intercept).

    Penalty convention: alpha_actual = alpha_normalized * n_fit_rows.
    Returns coefficients/intercept/scaler/singular values plus df.
    """
    X = np.asarray(X_train, dtype=np.float64)
    Y = np.asarray(Y_train, dtype=np.float64)
    if X.ndim != 2 or Y.ndim != 2 or X.shape[0] != Y.shape[0]:
        raise ValueError("X/Y shape mismatch")
    if X.shape[0] < 1 or not np.isfinite(Y).all():
        raise ValueError("invalid training data")
    if alpha_normalized <= 0 or not np.isfinite(alpha_normalized):
        raise ValueError("alpha_normalized must be positive finite")
    mean, scale, zero_var = standardize_fit(X)
    Xs = standardize_transform(X, mean, scale)
    X_centered = Xs - Xs.mean(axis=0, keepdims=True)
    Y_mean = Y.mean(axis=0)
    Y_centered = Y - Y_mean[None, :]
    U, s, Vt = np.linalg.svd(X_centered, full_matrices=False)
    alpha_actual = float(alpha_normalized) * float(X.shape[0])
    shrink = s / (s * s + alpha_actual)
    # beta = V diag(s/(s^2+alpha)) U^T Y_centered
    beta = Vt.T @ (shrink[:, None] * (U.T @ Y_centered))
    intercept = Y_mean - Xs.mean(axis=0) @ beta
    pred_train = Xs @ beta + intercept
    return {
        "coefficients": beta,
        "intercept": intercept,
        "feature_mean": mean,
        "feature_scale": scale,
        "zero_variance_columns": zero_var,
        "singular_values": s,
        "alpha_normalized": float(alpha_normalized),
        "alpha_actual": alpha_actual,
        "n_fit_rows": int(X.shape[0]),
        "effective_df": effective_df(s, alpha_actual),
        "train_predictions": pred_train,
    }


def ridge_predict(fit: Mapping[str, Any], X_test: np.ndarray) -> np.ndarray:
    X = np.asarray(X_test, dtype=np.float64)
    Xs = standardize_transform(X, fit["feature_mean"], fit["feature_scale"])
    return Xs @ fit["coefficients"] + fit["intercept"][None, :]


def effective_df(singular_values: np.ndarray, alpha_actual: float) -> float:
    s = np.asarray(singular_values, dtype=np.float64)
    if s.ndim != 1 or not np.isfinite(s).all() or np.any(s < 0):
        raise ValueError("invalid singular values")
    if alpha_actual <= 0 or not np.isfinite(alpha_actual):
        raise ValueError("alpha_actual must be positive finite")
    s2 = s * s
    return float(np.sum(s2 / (s2 + alpha_actual)))


def solve_alpha_for_target_df(singular_values: np.ndarray, target_df: float, iterations: int = 300) -> dict[str, Any]:
    """Monotone bisection inversion on fitting-partition singular values only."""
    s = np.asarray(singular_values, dtype=np.float64)
    s2 = s * s
    rank = int(np.sum(s > 0))
    if not (0.0 < target_df < rank):
        raise ValueError(f"target_df={target_df} must lie strictly in (0, rank={rank})")
    # df(0+)=rank; df(inf)=0 over positive directions. Bracket multiplicatively.
    lo, hi = 1e-18, 1e18
    df_lo = effective_df(s, lo)
    df_hi = effective_df(s, hi)
    if df_lo < target_df:
        lo = 0.0
    if df_hi > target_df:
        hi = 1e30
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi:
            break
        df_mid = float(np.sum(s2 / (s2 + mid))) if mid > 0 else float(rank)
        if df_mid > target_df:
            lo = mid
        else:
            hi = mid
    alpha = 0.5 * (lo + hi)
    return {"alpha_actual": float(alpha), "achieved_df": effective_df(s, alpha), "target_df": float(target_df), "iterations": iterations}


def pca_fit_standardized(X_train: np.ndarray, n_components: int):
    """Train-only StandardScaler + SVD PCA reference with deterministic signs.

    Returns scaler, PCA mean/components, explained variance ratios, realized
    rank, and transformed training scores. Raises fail-closed if n_components
    exceeds centered training rank cap min(n-1, d).
    """
    X = np.asarray(X_train, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError("X_train must be 2D")
    n, d = X.shape
    cap = min(max(n - 1, 0), d)
    if n_components < 1 or n_components > cap:
        raise ValueError(f"n_components={n_components} exceeds centered training rank cap {cap}")
    mean, scale, zero_var = standardize_fit(X)
    Xs = standardize_transform(X, mean, scale)
    pca_mean = Xs.mean(axis=0)
    Xc = Xs - pca_mean[None, :]
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    total_var = float(np.sum(s * s))
    components = Vt[:n_components].copy()
    # Deterministic sign convention like sklearn svd_flip: max-abs loading positive.
    for k in range(components.shape[0]):
        idx = int(np.argmax(np.abs(components[k])))
        if components[k, idx] < 0:
            components[k] *= -1.0
    scores = Xc @ components.T
    explained = (s[:n_components] ** 2) / total_var if total_var > 0 else np.zeros(n_components)
    return {
        "feature_mean": mean,
        "feature_scale": scale,
        "zero_variance_columns": zero_var,
        "pca_mean": pca_mean,
        "components": components,
        "explained_variance_ratio": explained,
        "total_explained_variance_ratio": float(np.sum(explained)),
        "realized_rank_cap": int(cap),
        "n_components": int(n_components),
        "train_scores": scores,
    }


def pca_transform(pca: Mapping[str, Any], X: np.ndarray) -> np.ndarray:
    Xs = standardize_transform(X, pca["feature_mean"], pca["feature_scale"])
    Xc = Xs - pca["pca_mean"][None, :]
    return Xc @ pca["components"].T


def scan_metrics(pred: np.ndarray, target: np.ndarray, reference_variance: np.ndarray | None = None) -> dict[str, Any]:
    """Primary/secondary metrics for one scan on support frames.

    Shapes pred/target: (T, R). If reference_variance is provided, computes
    primary common-reference ROI-macro NMSE = mean_r(mean_t((y-p)^2)/var_ref_r).
    """
    P = np.asarray(pred, dtype=np.float64)
    Y = np.asarray(target, dtype=np.float64)
    if P.shape != Y.shape or P.ndim != 2:
        raise ValueError("pred/target shape mismatch")
    if not (np.isfinite(P).all() and np.isfinite(Y).all()):
        raise ValueError("non-finite pred/target")
    if P.shape[0] < 2:
        raise ValueError("need at least 2 frames")
    T, R = P.shape
    err = Y - P
    mse_roi = np.mean(err * err, axis=0)
    raw_mse = float(np.mean(mse_roi))
    bias_roi = np.mean(P - Y, axis=0)
    pvar_roi = np.var(P, axis=0, ddof=0)
    yvar_roi = np.var(Y, axis=0, ddof=0)
    r_list = []
    r2_roi = []
    for k in range(R):
        if yvar_roi[k] <= 1e-12:
            raise ValueError("near-constant target ROI fails closed")
        if pvar_roi[k] <= 1e-24:
            r = 0.0
            r2 = float(1.0 - np.sum((Y[:, k] - P[:, k]) ** 2) / np.sum((Y[:, k] - Y[:, k].mean()) ** 2))
        else:
            p_c = P[:, k] - P[:, k].mean()
            y_c = Y[:, k] - Y[:, k].mean()
            r = float(np.sum(p_c * y_c) / math.sqrt(np.sum(p_c * p_c) * np.sum(y_c * y_c)))
            r2 = float(1.0 - np.sum((Y[:, k] - P[:, k]) ** 2) / np.sum(y_c * y_c))
        r_list.append(r)
        r2_roi.append(r2)
        if reference_variance is None and yvar_roi[k] <= 1e-12:
            raise ValueError("target variance zero")
    out = {
        "raw_mse": raw_mse,
        "pearson_r_roi_macro": float(np.mean(r_list)),
        "r2_eval_roi_macro": float(np.mean(r2_roi)),
        "bias": float(np.mean(bias_roi)),
        "prediction_variance": float(np.mean(pvar_roi)),
        "target_variance": float(np.mean(yvar_roi)),
        "n_frames": int(T),
        "n_rois": int(R),
    }
    if reference_variance is not None:
        ref = np.asarray(reference_variance, dtype=np.float64)
        if ref.shape != (R,) or not np.isfinite(ref).all() or np.any(ref <= 1e-12):
            raise ValueError("invalid reference variance")
        nmse_roi = mse_roi / ref
        out["common_reference_nmse_roi_macro"] = float(np.mean(nmse_roi))
        out["common_reference_nmse_roi"] = nmse_roi.tolist()
    return out


def budget_local_nmse(pred: np.ndarray, target: np.ndarray, fit_target_allocated: np.ndarray) -> float:
    """Secondary budget-local NMSE using variance of exact allocated fit targets."""
    F = np.asarray(fit_target_allocated, dtype=np.float64)
    if F.ndim != 2 or F.shape[0] < 2:
        raise ValueError("allocated fit targets must be 2D with >=2 frames")
    var = np.var(F, axis=0, ddof=0)
    if not np.isfinite(var).all() or np.any(var <= 1e-12):
        raise ValueError("allocated fit target variance too small")
    P = np.asarray(pred, dtype=np.float64)
    Y = np.asarray(target, dtype=np.float64)
    if P.shape != Y.shape or P.ndim != 2:
        raise ValueError("pred/target shape mismatch")
    mse = np.mean((Y - P) ** 2, axis=0)
    return float(np.mean(mse / var))


def participant_aggregate(scan_values: Sequence[float]) -> float:
    vals = np.asarray(scan_values, dtype=np.float64)
    if vals.size == 0 or not np.isfinite(vals).all():
        raise ValueError("invalid scan values")
    return float(np.mean(vals))


def G_estimate(nmse_n3: float, nmse_n9: float) -> float:
    """Historical P5 diversity benefit: NMSE(N3) - NMSE(N9); positive => N9 better."""
    return float(nmse_n3) - float(nmse_n9)


def I_estimate(G_r: float, G_C1: float) -> float:
    """Representation-by-allocation interaction relative to C1.

    Negative I_r means a smaller diversity benefit for representation r than
    for C1; it does not by itself mean better absolute prediction.
    """
    return float(G_r) - float(G_C1)


def participant_interaction(nmse: Mapping[str, np.ndarray | Sequence[float]], family: str, reference: str = "C1"):
    """Compute per-participant G and I arrays from condition arrays of length P."""
    def arr(x):
        a = np.asarray(x, dtype=np.float64)
        if a.ndim != 1 or not np.isfinite(a).all():
            raise ValueError("condition must be finite 1D participant vector")
        return a
    n3_r = arr(nmse[f"{family}_N3"])
    n9_r = arr(nmse[f"{family}_N9"])
    n3_c = arr(nmse[f"{reference}_N3"])
    n9_c = arr(nmse[f"{reference}_N9"])
    G_r = n3_r - n9_r
    G_c = n3_c - n9_c
    I = G_r - G_c
    return {"G_r": G_r, "G_C1": G_c, "I": I}


def exact_sign_flip_p(participant_interactions: Sequence[float]) -> dict[str, Any]:
    """Exact one/two-sided sign-flip test on participant mean (n<=16 feasible)."""
    x = np.asarray(participant_interactions, dtype=np.float64)
    if x.ndim != 1 or x.size < 2 or x.size > 16 or not np.isfinite(x).all():
        raise ValueError("need 2..16 finite participant interactions")
    n = int(x.size)
    obs_sum = float(np.sum(x))
    total = 1 << n
    count_le = 0
    count_abs_ge = 0
    tol = 1e-12 * max(1.0, abs(obs_sum))
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        s = float(np.dot(np.asarray(signs, dtype=np.float64), x))
        if s <= obs_sum + tol:
            count_le += 1
        if abs(s) >= abs(obs_sum) - tol:
            count_abs_ge += 1
    return {
        "n_participants": n,
        "n_sign_patterns": total,
        "observed_mean": float(np.mean(x)),
        "observed_sum": obs_sum,
        "one_sided_p_negative": float(count_le / total),
        "two_sided_p": float(count_abs_ge / total),
        "minimum_attainable_one_sided_p": float(1.0 / total),
        "minimum_attainable_two_sided_p": float(2.0 / total),
        "count_le": int(count_le),
        "count_abs_ge": int(count_abs_ge),
        "assumption": "symmetric/exchangeable participant-level paired interaction distribution under null; training-universe overlap does not make folds independent",
    }


def holm_bonferroni(pvals: Mapping[str, float], alpha: float = 0.05) -> dict[str, Any]:
    """Holm-Bonferroni step-down FWER control with stable name tie order."""
    items = sorted(((float(p), str(k)) for k, p in pvals.items()), key=lambda t: (t[0], t[1]))
    m = len(items)
    if m == 0:
        raise ValueError("empty p-value family")
    if any((not np.isfinite(p)) or p < 0 or p > 1 for p, _ in items):
        raise ValueError("invalid p-value")
    rejected: dict[str, bool] = {k: False for _, k in items}
    adjusted: dict[str, float] = {}
    still_reject = True
    running_max = 0.0
    for idx, (p, k) in enumerate(items):
        mult = m - idx
        adj = min(1.0, mult * p)
        running_max = max(running_max, adj)
        adjusted[k] = float(running_max)
        if still_reject and p <= alpha / mult:
            rejected[k] = True
        else:
            still_reject = False
    return {
        "alpha": float(alpha),
        "family_size": m,
        "p_values": {k: float(p) for p, k in items},
        "adjusted_p_values": adjusted,
        "rejected": rejected,
        "ordered_names": [k for _, k in items],
    }


def participant_bootstrap_ci(values: Sequence[float], n_resamples: int = 10000, seed: int = 20261222) -> dict[str, Any]:
    v = np.asarray(values, dtype=np.float64)
    if v.ndim != 1 or v.size < 2 or not np.isfinite(v).all():
        raise ValueError("invalid participant values")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_resamples, v.size))
    means = v[idx].mean(axis=1)
    return {
        "n_participants": int(v.size),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "observed_mean": float(v.mean()),
        "ci95_percentile": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
        "descriptive_only": True,
    }


def paired_t_ci(values: Sequence[float], confidence: float = 0.95) -> dict[str, Any]:
    v = np.asarray(values, dtype=np.float64)
    if v.ndim != 1 or v.size < 2 or not np.isfinite(v).all():
        raise ValueError("need >=2 finite values")
    n = v.size
    mean = float(v.mean())
    sd = float(v.std(ddof=1))
    se = sd / math.sqrt(n)
    crit = float(stats.t.ppf(0.5 + confidence / 2.0, df=n - 1))
    return {"n": int(n), "mean": mean, "sd_sample": sd, "se": se, "ci": [mean - crit * se, mean + crit * se], "df": int(n - 1), "assumption_caveat": "normal iid participant values; descriptive/sensitivity only"}
