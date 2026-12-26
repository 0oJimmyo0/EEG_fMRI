#!/usr/bin/env python3
"""ICME-R12 readout, analytic prediction-energy and synthetic-fixture engine.

Exact production semantics (StandardScaler ddof=0, centered-design SVD,
Ridge fit_intercept, alpha_actual=alpha_normalized*n_fit, 3-fold
participant-grouped inner CV, fixed-df bisection). All diagnostics are
target-free at deployment (train-only) unless explicitly named otherwise.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

ALPHA_GRID_EXTENDED = (
    1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0,
    100.0, 1000.0, 10000.0, 100000.0,
)


def _as2d(X, name: str) -> np.ndarray:
    A = np.asarray(X, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] < 2 or A.shape[1] < 1:
        raise ValueError(f"{name} must be 2D with >=2 rows")
    if not np.isfinite(A).all():
        raise ValueError(f"{name} non-finite")
    return A


def standardize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = _as2d(X, "X")
    mean = X.mean(axis=0)
    scale = X.std(axis=0, ddof=0)
    zero_var = scale <= 0.0
    scale = np.where(zero_var, 1.0, scale)
    return mean, scale, zero_var


def standardize_transform(X: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != len(mean) or X.shape[1] != len(scale):
        raise ValueError("standardize transform dimension mismatch")
    return (X - mean[None, :]) / scale[None, :]


def prepare_state(X: np.ndarray, Y: np.ndarray | None = None) -> dict[str, Any]:
    """Train-only StandardScaler + centered-design SVD (matches p6b1_fitting)."""
    X = _as2d(X, "X")
    mean, scale, zero_var = standardize_fit(X)
    Z = standardize_transform(X, mean, scale)
    design_mean = Z.mean(axis=0)
    design_c = Z - design_mean[None, :]
    U, s, vt = np.linalg.svd(design_c, full_matrices=False)
    n, d = X.shape
    state: dict[str, Any] = {
        "feature_mean": mean,
        "feature_scale": scale,
        "zero_variance_columns": zero_var,
        "design_mean": design_mean,
        "singular_values": s,
        "U": U,
        "vt": vt,
        "n_train": int(n),
        "n_features": int(d),
        "design_dimension": int(design_c.shape[1]),
        "rank": int(np.sum(s > 0.0)),
    }
    if Y is not None:
        Y = _as2d(Y, "Y")
        if Y.shape[0] != n:
            raise ValueError("X/Y row mismatch")
        y_mean = Y.mean(axis=0)
        Yc = Y - y_mean[None, :]
        state["target_mean"] = y_mean
        state["projection"] = U.T @ Yc
        state["target_var"] = Y.var(axis=0, ddof=0)
    return state


def effective_df_from_singular(s: np.ndarray, alpha_actual: float) -> float:
    s = np.asarray(s, dtype=np.float64)
    if alpha_actual <= 0 or not np.isfinite(alpha_actual):
        raise ValueError("alpha_actual must be positive finite")
    s2 = s * s
    return float(np.sum(s2 / (s2 + alpha_actual)))


def ridge_factor(state: Mapping[str, Any], alpha_actual: float) -> np.ndarray:
    s = np.asarray(state["singular_values"], dtype=np.float64)
    if alpha_actual <= 0 or not np.isfinite(alpha_actual):
        raise ValueError("alpha_actual must be positive finite")
    s2 = s * s
    f = np.zeros_like(s)
    pos = s > 0.0
    f[pos] = s[pos] / (s2[pos] + float(alpha_actual))
    return f


def fit_params(state: Mapping[str, Any], alpha_actual: float, Y: np.ndarray | None = None) -> dict[str, np.ndarray]:
    if Y is not None:
        y_mean = Y.mean(axis=0)
        proj = state["U"].T @ (Y - y_mean[None, :])
    else:
        y_mean = state["target_mean"]
        proj = state["projection"]
    f = ridge_factor(state, alpha_actual)
    coef = np.asarray(state["vt"], dtype=np.float64).T @ (f[:, None] * proj)
    intercept = y_mean - np.asarray(state["design_mean"], dtype=np.float64) @ coef
    return {"coef": coef, "intercept": intercept, "alpha_actual": float(alpha_actual)}


def predict_params(state: Mapping[str, Any], params: Mapping[str, np.ndarray], X_eval: np.ndarray) -> np.ndarray:
    Z = standardize_transform(X_eval, state["feature_mean"], state["feature_scale"])
    return Z @ np.asarray(params["coef"], dtype=np.float64) + np.asarray(params["intercept"], dtype=np.float64)[None, :]


def eval_operator(state: Mapping[str, Any], X_eval: np.ndarray) -> np.ndarray:
    """Return Q = (standardized eval design - train design_mean) @ V (m x k)."""
    Z = standardize_transform(X_eval, state["feature_mean"], state["feature_scale"])
    Zc = Z - np.asarray(state["design_mean"], dtype=np.float64)[None, :]
    return Zc @ np.asarray(state["vt"], dtype=np.float64).T


def predict_from_Q(state: Mapping[str, Any], Q: np.ndarray, alpha_actual: float,
                   Y: np.ndarray | None = None) -> np.ndarray:
    if Y is not None:
        y_mean = Y.mean(axis=0)
        proj = state["U"].T @ (Y - y_mean[None, :])
    else:
        y_mean = state["target_mean"]
        proj = state["projection"]
    f = ridge_factor(state, alpha_actual)
    return Q @ (f[:, None] * proj) + y_mean[None, :]


def fixed_df_alpha_from_singular(s: np.ndarray, target_df: float, iterations: int = 200) -> dict[str, float]:
    s = np.asarray(s, dtype=np.float64)
    if not (np.isfinite(target_df) and target_df > 0.0):
        raise ValueError("target_df must be positive")
    rank = int(np.sum(s > 0.0))
    if target_df >= rank:
        raise ValueError(f"target_df {target_df} >= rank {rank}")
    s2 = s * s

    def df_at(t: float) -> float:
        return float(np.sum(s2 / (s2 + t))) if t > 0 else float(rank)

    lo, hi = 0.0, 1.0
    while df_at(hi) > target_df:
        hi *= 4.0
        if hi > 1e300:
            raise ValueError("failed to bracket target df")
    for _ in range(int(iterations)):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi:
            break
        if df_at(mid) > target_df:
            lo = mid
        else:
            hi = mid
    alpha = 0.5 * (lo + hi)
    achieved = df_at(alpha)
    rel_err = abs(achieved - target_df) / target_df
    if not np.isfinite(alpha) or alpha <= 0 or rel_err > 1e-6:
        raise ValueError(f"fixed-df bisection failed (rel={rel_err})")
    return {
        "alpha_actual": float(alpha),
        "target_df": float(target_df),
        "achieved_df": float(achieved),
        "target_rel_error": float(rel_err),
    }


def fixed_df_mapping(state: Mapping[str, Any], rho: float, iterations: int = 200) -> dict[str, float]:
    n = int(state["n_train"])
    target = float(rho) * n
    sol = fixed_df_alpha_from_singular(state["singular_values"], target, iterations=iterations)
    out = dict(sol)
    out["rho"] = float(rho)
    out["n_fit_rows"] = n
    out["alpha_normalized"] = float(out["alpha_actual"] / n)
    out["achieved_df_fraction"] = float(out["achieved_df"] / n)
    return out


def linear_map(state: Mapping[str, Any], X_eval: np.ndarray, alpha_actual: float) -> np.ndarray:
    """Exact linear map L (m x n) from training targets Y to eval predictions P = L Y."""
    Q = eval_operator(state, X_eval)
    m = Q.shape[0]
    n = int(state["n_train"])
    f = ridge_factor(state, alpha_actual)
    M = (Q * f[None, :]) @ np.asarray(state["U"], dtype=np.float64).T
    L = np.full((m, n), 1.0 / float(n), dtype=np.float64) + M
    return L


def analytic_energy_iid_from_Q(Q: np.ndarray, s: np.ndarray, alpha_actual: float,
                               n_train: int, include_intercept: bool = True) -> float:
    """Conditional null prediction energy per unit target variance (i.i.d. rows).

    K = ||L||_F^2 / m = 1/n + (1/m) sum_i ||Q[:,i]||^2 * s_i^2/(s_i^2+alpha)^2.
    """
    m = Q.shape[0]
    s = np.asarray(s, dtype=np.float64)
    s2 = s * s
    x2 = np.zeros_like(s)
    pos = s > 0.0
    x2[pos] = s2[pos] / (s2[pos] + float(alpha_actual)) ** 2
    q2 = np.sum(Q * Q, axis=0)
    g = float(np.sum(q2 * x2)) / float(m)
    return (1.0 / float(n_train) if include_intercept else 0.0) + g


def analytic_energy_iid(state: Mapping[str, Any], X_eval: np.ndarray, alpha_actual: float,
                        include_intercept: bool = True) -> dict[str, float]:
    Q = eval_operator(state, X_eval)
    k = analytic_energy_iid_from_Q(Q, state["singular_values"], alpha_actual,
                                   int(state["n_train"]), include_intercept)
    n = int(state["n_train"])
    return {
        "K_total_per_unit_variance": float(k),
        "K_intercept": float(1.0 / n if include_intercept else 0.0),
        "K_centered": float(k - (1.0 / n if include_intercept else 0.0)),
        "effective_df": effective_df_from_singular(state["singular_values"], alpha_actual),
    }


def analytic_energy_general(state: Mapping[str, Any], X_eval: np.ndarray, alpha_actual: float,
                            cov_by_roi: Sequence[np.ndarray], V: np.ndarray,
                            means_by_roi: Sequence[float] | None = None) -> float:
    """Exact conditional expected energy for general per-ROI train covariance.

    cov_by_roi[r] is n_train x n_train covariance of ROI r training targets.
    means_by_roi[r] is scalar common training/eval mean for ROI r.
    V is common-reference variance per ROI.
    """
    L = linear_map(state, X_eval, alpha_actual)
    m = L.shape[0]
    q = len(cov_by_roi)
    V = np.asarray(V, dtype=np.float64)
    if V.shape != (q,):
        raise ValueError("V shape mismatch")
    total = 0.0
    for r in range(q):
        Sig = np.asarray(cov_by_roi[r], dtype=np.float64)
        mu = 0.0 if means_by_roi is None else float(means_by_roi[r])
        val = (m * mu * mu + float(np.trace(L @ Sig @ L.T))) / V[r]
        total += val
    return float(total / (m * q))


def analytic_energy_ar1_blocks(state: Mapping[str, Any], X_eval: np.ndarray, alpha_actual: float,
                               block_lengths: Sequence[int], phi: float, sigma2: float,
                               V: np.ndarray, include_intercept: bool = True,
                               means: Sequence[float] | None = None) -> float:
    """Exact expectation for block-diagonal AR(1) target covariance per ROI."""
    n = int(state["n_train"])
    if sum(block_lengths) != n:
        raise ValueError("block lengths do not sum to n_train")
    L = linear_map(state, X_eval, alpha_actual)
    m = L.shape[0]
    q = len(V)
    # Build one block correlation matrix and trace by summing over blocks.
    tr_sum = 0.0
    start = 0
    for B in block_lengths:
        idx = np.arange(B)
        R = float(phi) ** np.abs(idx[:, None] - idx[None, :])
        Lb = L[:, start:start + B]
        tr_sum += float(np.sum((Lb @ R) * Lb))
        start += B
    # Energy = (1/q) sum_r (1/V_r) [mu_r^2 + sigma2 * tr_sum/m].
    V = np.asarray(V, dtype=np.float64)
    if V.shape != (q,):
        raise ValueError("V shape mismatch")
    # sigma2 may be scalar (common ROI noise scale) or vector length q.
    if np.ndim(sigma2) == 0:
        energy = float(np.mean(1.0 / V) * float(sigma2) * tr_sum / float(m))
    else:
        sig = np.asarray(sigma2, dtype=np.float64)
        energy = float(np.mean(sig / V) * tr_sum / float(m))
    if means is None:
        mean_term = 0.0
    else:
        mean_term = float(np.mean(np.asarray(means, dtype=np.float64) ** 2 / V))
    return energy + mean_term


def scaled_nmse_roi_macro(pred: np.ndarray, target: np.ndarray, variance: np.ndarray) -> float:
    P = np.asarray(pred, dtype=np.float64)
    Y = np.asarray(target, dtype=np.float64)
    V = np.asarray(variance, dtype=np.float64)
    if P.shape != Y.shape or P.ndim != 2 or P.shape[1] != len(V):
        raise ValueError("scaled nmse shape mismatch")
    mse_roi = np.mean((Y - P) ** 2, axis=0)
    return float(np.mean(mse_roi / V))


def make_inner_folds(n_participants: int, universe: int, pids: Sequence[str]) -> list[dict[str, Any]]:
    """Exact R10/P6-B1 participant-grouped 3-fold partition."""
    pids = sorted(str(p) for p in pids)
    n = len(pids)
    if n not in (3, 6, 9) or len(pids) != n_participants:
        raise ValueError("inner fold participant count must be 3, 6 or 9")
    payload = f"r10-inner3|20261222|{int(universe)}|" + "|".join(pids)
    rng = np.random.default_rng(int.from_bytes(
        __import__("hashlib").sha256(payload.encode()).digest()[:8], "big"))
    perm = [int(x) for x in rng.permutation(np.arange(n, dtype=np.int64))]
    chunk = n // 3
    folds = []
    for k in range(3):
        val = sorted(perm[k * chunk:(k + 1) * chunk])
        fit = sorted(set(range(n)) - set(val))
        folds.append({"inner_fold": k, "fit_slots": fit, "validation_slots": val})
    return folds


def make_synthetic_folds(n_participants: int, seed_u64: int) -> list[dict[str, Any]]:
    n = int(n_participants)
    if n not in (3, 6, 9):
        raise ValueError("n must be 3, 6 or 9")
    rng = np.random.default_rng(int(seed_u64) & ((1 << 63) - 1))
    perm = [int(x) for x in rng.permutation(np.arange(n))]
    chunk = n // 3
    folds = []
    for k in range(3):
        val = sorted(perm[k * chunk:(k + 1) * chunk])
        fit = sorted(set(range(n)) - set(val))
        folds.append({"inner_fold": k, "fit_slots": fit, "validation_slots": val})
    return folds


def _concat_slots(segments: Mapping[int, Mapping[str, Any]], slots: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for slot in sorted(int(s) for s in slots):
        rec = segments[slot]
        xs.append(rec["x"])
        ys.append(rec["y"])
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def inner_selection(segments: Mapping[int, Mapping[str, Any]],
                    folds: Sequence[Mapping[str, Any]],
                    alpha_grid: Sequence[float] = ALPHA_GRID_EXTENDED,
                    budget: int | None = None) -> dict[str, Any]:
    """Exact Arm A inner selection (participant-grouped 3-fold, var_in scaling)."""
    grid = [float(a) for a in alpha_grid]
    if len(folds) != 3:
        raise ValueError("inner selection requires exactly 3 folds")
    per_alpha = {a: [] for a in grid}
    fold_records = []
    fold_cache = []
    for f in folds:
        fit_slots = [int(s) for s in f["fit_slots"]]
        val_slots = [int(s) for s in f["validation_slots"]]
        if set(fit_slots) & set(val_slots):
            raise ValueError("fold overlap")
        X_fit, Y_fit = _concat_slots(segments, fit_slots)
        if budget is not None and X_fit.shape[0] != (2 * int(budget)) // 3:
            raise ValueError("inner fit frame count differs from 2B/3")
        state = prepare_state(X_fit, Y_fit)
        n_f = int(state["n_train"])
        var_in = Y_fit.var(axis=0, ddof=0)
        if np.any(var_in <= 1e-12):
            raise ValueError("invalid inner target variance")
        s = state["singular_values"]
        s2 = s * s
        proj = state["projection"]
        y_mean = state["target_mean"]
        val_slots_data = []
        n_val = 0
        for slot in val_slots:
            xv = segments[slot]["x"]
            yv = segments[slot]["y"]
            Q = eval_operator(state, xv)
            val_slots_data.append((Q, yv))
            n_val += xv.shape[0]
        # For train-only fold energy cache, concatenate validation rows (Q and lengths)
        Q_all = np.concatenate([q for q, _ in val_slots_data], axis=0)
        q2_cols = np.sum(Q_all * Q_all, axis=0) / float(n_val)
        fold_cache.append({
            "n_train": n_f,
            "n_val": int(n_val),
            "s2": s2,
            "q2_cols": q2_cols,
            "positive": s > 0.0,
        })
        scores = {}
        for alpha in grid:
            alpha_actual = alpha * n_f
            fvec = np.zeros_like(s)
            pos = s > 0.0
            fvec[pos] = s[pos] / (s2[pos] + alpha_actual)
            coeff = fvec[:, None] * proj
            vals = []
            for Q, yv in val_slots_data:
                P = Q @ coeff + y_mean[None, :]
                vals.append(scaled_nmse_roi_macro(P, yv, var_in))
            score = float(np.mean(vals))
            if not np.isfinite(score):
                raise ValueError("non-finite inner score")
            scores[alpha] = score
            per_alpha[alpha].append(score)
        fold_records.append({
            "inner_fold": int(f.get("inner_fold", len(fold_records))),
            "fit_slots": fit_slots,
            "validation_slots": val_slots,
            "scores": scores,
        })
    curve = {a: float(np.mean(per_alpha[a])) for a in grid}
    selected = min(grid, key=lambda a: (curve[a], a))
    fold_best = [min(grid, key=lambda a: (rec["scores"][a], a)) for rec in fold_records]
    agreement = float(sum(1 for a in fold_best if a == selected) / len(fold_best))
    return {
        "selected_alpha_normalized": float(selected),
        "alpha_curve": curve,
        "fold_records": fold_records,
        "fold_cache": fold_cache,
        "inner_fold_best_agrees_fraction": agreement,
    }


def fold_geometry_energy(fold_cache: Sequence[Mapping[str, Any]], alpha_normalized: float) -> float:
    """Train-only cross-participant centered prediction-energy factor G(alpha_norm).

    Mean over inner folds of ||M_f||_F^2 / n_val_f using inner-fit state and
    validation features, with lambda_f = alpha_normalized * n_fit_f.
    """
    vals = []
    for fc in fold_cache:
        s2 = fc["s2"]
        alpha = float(alpha_normalized) * float(fc["n_train"])
        pos = fc["positive"]
        term = np.zeros_like(s2)
        term[pos] = s2[pos] / (s2[pos] + alpha) ** 2
        vals.append(float(np.sum(fc["q2_cols"] * term)))
    return float(np.mean(vals))


def solve_alpha_for_energy(fold_cache: Sequence[Mapping[str, Any]], target_G: float,
                           log_lo: float = -12.0, log_hi: float = 14.0,
                           iterations: int = 160) -> float:
    """Solve fold_geometry_energy(alpha) = target_G (monotone decreasing in alpha)."""
    target = float(target_G)
    if not (np.isfinite(target) and target > 0.0):
        raise ValueError("target_G must be positive finite")
    if fold_geometry_energy(fold_cache, 10.0 ** log_hi) > target:
        # increase upper bound until below target
        hi = float(log_hi)
        for _ in range(20):
            hi += 4.0
            if fold_geometry_energy(fold_cache, 10.0 ** hi) <= target:
                break
        else:
            raise ValueError("failed to bracket upper alpha for energy target")
        log_hi = hi
    if fold_geometry_energy(fold_cache, 10.0 ** log_lo) < target:
        lo = float(log_lo)
        for _ in range(20):
            lo -= 4.0
            if fold_geometry_energy(fold_cache, 10.0 ** lo) >= target:
                break
        else:
            raise ValueError("failed to bracket lower alpha for energy target")
        log_lo = lo
    lo, hi = float(log_lo), float(log_hi)
    for _ in range(int(iterations)):
        mid = 0.5 * (lo + hi)
        g = fold_geometry_energy(fold_cache, 10.0 ** mid)
        if g > target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12:
            break
    mid = 0.5 * (lo + hi)
    return float(10.0 ** mid)


def nec_target_G(rho0: float, n_outer: int) -> float:
    """Isotropic-reference centered energy target G0 = rho^2 * n/(n-1)."""
    n = float(n_outer)
    return float(rho0 * rho0 * n / (n - 1.0))


def train_only_diagnostic(state: Mapping[str, Any], fold_cache: Sequence[Mapping[str, Any]],
                          alpha_normalized: float) -> dict[str, float]:
    """Train-only null-energy diagnostic for an outer state/penalty (per unit variance)."""
    n = int(state["n_train"])
    g = fold_geometry_energy(fold_cache, alpha_normalized)
    return {
        "K_train_center": float(g),
        "K_train_total": float(1.0 / n + g),
        "alpha_normalized": float(alpha_normalized),
        "alpha_actual_outer": float(alpha_normalized * n),
        "effective_df_outer": effective_df_from_singular(state["singular_values"], alpha_normalized * n),
    }


def metrics_per_participant(P: np.ndarray, Y: np.ndarray, V: np.ndarray) -> dict[str, np.ndarray]:
    """Per-eval-participant metric arrays matching R10/R11 decomposition semantics.

    P,Y shape (n_eval, T, q), V shape (q,). Returns arrays length n_eval.
    """
    P = np.asarray(P, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    if P.shape != Y.shape or P.ndim != 3 or P.shape[2] != len(V):
        raise ValueError("metric shape mismatch")
    Yc = Y - Y.mean(axis=1, keepdims=True)
    Pc = P - P.mean(axis=1, keepdims=True)
    my = Y.mean(axis=1); mp = P.mean(axis=1)
    vy = Y.var(axis=1); vp = P.var(axis=1)
    cov = (Yc * Pc).mean(axis=1)
    mse = ((Y - P) ** 2).mean(axis=1)  # n_eval,q
    bias = (my - mp) ** 2
    sy = np.sqrt(vy); sp = np.sqrt(vp)
    r = np.where(vp <= 1e-24, 0.0, cov / np.where(vp <= 1e-24, 1.0, sy * sp))
    sst = ((Y - my[:, None, :]) ** 2).sum(axis=1)
    r2 = 1.0 - ((Y - P) ** 2).sum(axis=1) / sst
    slope = cov / vy
    energy = (P * P).mean(axis=1)  # n_eval,q
    align = (-2.0 * Y * P).mean(axis=1)
    zero = (Y * Y).mean(axis=1)
    nmse = (mse / V[None, :]).mean(axis=1)
    energy_nmse = (energy / V[None, :]).mean(axis=1)
    align_nmse = (align / V[None, :]).mean(axis=1)
    zero_nmse = (zero / V[None, :]).mean(axis=1)
    delta = energy_nmse + align_nmse
    closure = np.max(np.abs(nmse - (zero_nmse + delta)))
    return {
        "nmse": nmse,
        "energy_nmse": energy_nmse,
        "alignment_nmse": align_nmse,
        "zero_nmse": zero_nmse,
        "delta_nmse": delta,
        "pearson_r": r.mean(axis=1),
        "r2_eval": r2.mean(axis=1),
        "bias_sq_nmse": (bias / V[None, :]).mean(axis=1),
        "prediction_variance": vp.mean(axis=1),
        "target_variance": vy.mean(axis=1),
        "calibration_slope": slope.mean(axis=1),
        "closure_max_abs": float(closure),
    }


def fixed_normalized_alpha(alpha_norm: float, n_fit: int) -> float:
    return float(alpha_norm) * float(n_fit)


def summarize_array(x: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=np.float64).ravel()
    n = int(x.size)
    if n == 0:
        return {"n": 0}
    mean = float(np.mean(x))
    sd = float(np.std(x, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 0 else float("nan")
    tcrit = 1.959963984540054 if n > 1 else float("nan")
    return {
        "n": n,
        "mean": mean,
        "sd_sample": sd,
        "mc_se": se,
        "ci95_low": float(mean - tcrit * se) if n > 1 else float("nan"),
        "ci95_high": float(mean + tcrit * se) if n > 1 else float("nan"),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
    }
