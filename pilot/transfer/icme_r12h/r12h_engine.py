#!/usr/bin/env python3
"""ICME-R12H production readout engine: exact R10/P6-B1-style Ridge arms plus 1-SE CV.

All feature geometry comes from frozen R10 ds007216 caches (read-only). Target
arrays are synthetic. The engine implements:
  A: 13-point extended-grid participant-grouped 3-fold CV + outer refit
  H: same inner curves restricted to historical 11-point grid
  C_rho0.01: fixed effective df rho=.01 via bisection on outer singular values
  fixed_norm100: fixed normalized penalty alpha_norm=100
  CV_1SE: 13-point inner CV with one-standard-error rule over the 3 folds,
          selecting the largest eligible alpha within best_mean + SE(best)
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

import r12h_common as rc


def standardize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or not np.isfinite(X).all():
        raise ValueError("invalid X")
    mean = X.mean(axis=0)
    scale = X.std(axis=0, ddof=0)
    zero = scale <= 0.0
    scale = np.where(zero, 1.0, scale)
    return mean, scale, zero


def standardize_transform(X: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    return (X - mean[None, :]) / scale[None, :]


def design_svd(X: np.ndarray) -> dict[str, Any]:
    mean, scale, zero = standardize_fit(X)
    Z = standardize_transform(X, mean, scale)
    design_mean = Z.mean(axis=0)
    Zc = Z - design_mean[None, :]
    U, s, vt = np.linalg.svd(Zc, full_matrices=False)
    return {
        "feature_mean": mean,
        "feature_scale": scale,
        "zero_variance_columns": zero,
        "design_mean": design_mean,
        "U": U,
        "singular_values": s,
        "vt": vt,
        "n_train": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "rank": int(np.sum(s > 0.0)),
    }


def effective_df_from_singular(s: np.ndarray, alpha_actual: float) -> float:
    s = np.asarray(s, dtype=np.float64)
    t = float(alpha_actual)
    if not (np.isfinite(t) and t > 0.0):
        raise ValueError("alpha_actual must be positive")
    s2 = s * s
    return float(np.sum(s2 / (s2 + t)))


def fixed_df_alpha(singular_values: np.ndarray, target_df: float, iterations: int = 300) -> dict[str, float]:
    s = np.asarray(singular_values, dtype=np.float64)
    rank = int(np.sum(s > 0.0))
    target = float(target_df)
    if not (np.isfinite(target) and 0.0 < target < rank):
        raise ValueError(f"invalid fixed-df target {target} for rank {rank}")
    s2 = s * s

    def df_at(t: float) -> float:
        return float(np.sum(s2 / (s2 + t))) if t > 0 else float(rank)

    lo, hi = 0.0, 1.0
    while df_at(hi) > target:
        hi *= 4.0
        if hi > 1e300:
            raise RuntimeError("fixed-df bracketing failed")
    for _ in range(int(iterations)):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi:
            break
        if df_at(mid) > target:
            lo = mid
        else:
            hi = mid
    alpha = 0.5 * (lo + hi)
    achieved = df_at(alpha)
    rel = abs(achieved - target) / target
    if not (np.isfinite(alpha) and alpha > 0.0 and rel <= 1e-6):
        raise RuntimeError("fixed-df bisection failed")
    return {
        "alpha_actual": float(alpha),
        "target_df": float(target),
        "achieved_df": float(achieved),
        "target_rel_error": float(rel),
    }


def eval_Q(state: Mapping[str, Any], X_eval: np.ndarray) -> np.ndarray:
    Z = standardize_transform(X_eval, state["feature_mean"], state["feature_scale"])
    Zc = Z - np.asarray(state["design_mean"], dtype=np.float64)[None, :]
    return Zc @ np.asarray(state["vt"], dtype=np.float64).T


def linear_map_exact(state: Mapping[str, Any], X_eval: np.ndarray, alpha_actual: float) -> np.ndarray:
    """Exact affine Ridge linear map from train targets (n,64) to eval rows (m,64)."""
    Q = eval_Q(state, X_eval)
    s = np.asarray(state["singular_values"], dtype=np.float64)
    f = np.zeros_like(s)
    pos = s > 0.0
    f[pos] = s[pos] / (s[pos] ** 2 + float(alpha_actual))
    M = (Q * f[None, :]) @ np.asarray(state["U"], dtype=np.float64).T
    n = int(state["n_train"])
    row_corr = (1.0 - M.sum(axis=1)) / float(n)
    return M + row_corr[:, None]


def inner_linear_maps(X_fit: np.ndarray, X_val: np.ndarray,
                      alpha_grid: Sequence[float]) -> tuple[np.ndarray, list[dict[str, Any]]]:
    st = design_svd(X_fit)
    Qv = eval_Q(st, X_val)
    s = np.asarray(st["singular_values"], dtype=np.float64)
    U = np.asarray(st["U"], dtype=np.float64)
    n_fit = int(st["n_train"])
    n_val = int(X_val.shape[0])
    maps = []
    info = []
    for anorm in alpha_grid:
        alpha_actual = float(anorm) * n_fit
        f = np.zeros_like(s)
        pos = s > 0.0
        f[pos] = s[pos] / (s[pos] ** 2 + alpha_actual)
        M = (Qv * f[None, :]) @ U.T
        row_corr = (1.0 - M.sum(axis=1)) / float(n_fit)
        A = M + row_corr[:, None]
        if A.shape != (n_val, n_fit):
            raise RuntimeError("inner linear map shape invalid")
        maps.append(A)
        info.append({"alpha_normalized": float(anorm), "alpha_actual": alpha_actual,
                     "achieved_df": effective_df_from_singular(s, alpha_actual)})
    return np.concatenate(maps, axis=0), info


def precompute_allocation(alloc: Mapping[str, Any], features_rep: np.ndarray,
                          eval_indices: np.ndarray,
                          signals: Mapping[str, np.ndarray],
                          signal_keys: Sequence[str],
                          universe_core_indices: Sequence[np.ndarray]) -> dict[str, Any]:
    """Precompute all target-independent feature operators for one allocation/rep."""
    nslots = len(alloc["slot_pid_idx"])
    xs = []
    for s in range(nslots):
        pi = int(alloc["slot_pid_idx"][s]); off = int(alloc["offsets"][s]); L = int(alloc["lengths"][s])
        xs.append(features_rep[pi, off:off + L, :])
    X_train = np.concatenate(xs, axis=0)
    if X_train.shape[0] != 360 or not np.isfinite(X_train).all():
        raise RuntimeError("allocation training design invalid")
    outer = design_svd(X_train)
    n = int(outer["n_train"])
    eval_X = features_rep[eval_indices, :, :].reshape(rc.N_EVAL * rc.FRAMES, -1)
    Q_eval = eval_Q(outer, eval_X)
    s = np.asarray(outer["singular_values"], dtype=np.float64)
    U = np.asarray(outer["U"], dtype=np.float64)
    c_map = fixed_df_alpha(s, rc.FIXED_DF_RHO * n)
    c_alpha_norm = float(c_map["alpha_actual"] / n)
    if c_alpha_norm <= 0 or not np.isfinite(c_alpha_norm):
        raise RuntimeError("fixed-df normalized alpha invalid")
    grid = [float(a) for a in rc.ALPHA_GRID]
    candidate_set = set(grid)
    candidate_set.add(float(rc.FIXED_NORM_ALPHA))
    candidate_set.add(c_alpha_norm)
    candidates = sorted(candidate_set)
    cand_index = {float(a): i for i, a in enumerate(candidates)}
    L_maps = []
    for anorm in candidates:
        alpha_actual = float(anorm) * n
        f = np.zeros_like(s)
        pos = s > 0.0
        f[pos] = s[pos] / (s[pos] ** 2 + alpha_actual)
        M = (Q_eval * f[None, :]) @ U.T
        row_corr = (1.0 - M.sum(axis=1)) / float(n)
        L = M + row_corr[:, None]
        if L.shape != (rc.N_EVAL * rc.FRAMES, n) or not np.isfinite(L).all():
            raise RuntimeError("outer linear map invalid")
        L_maps.append(L)
    train_pid = alloc["train_pid_idx"]
    train_frame = alloc["train_frame_idx"]
    nS = len(signal_keys)
    S_train_mean = np.empty((nS, rc.Q_ROIS), dtype=np.float64)
    P_S_outer = np.empty((nS, len(candidates), rc.N_EVAL * rc.FRAMES, rc.Q_ROIS), dtype=np.float64)
    for si, key in enumerate(signal_keys):
        S = np.asarray(signals[key], dtype=np.float64)
        S_train = S[train_pid, train_frame, :]
        S_train_mean[si] = S_train.mean(axis=0)
        for ci, L in enumerate(L_maps):
            P_S_outer[si, ci] = L @ S_train

    folds_pre = []
    for f in alloc["folds"]:
        fit_rows = np.asarray(f["fit_rows"], dtype=np.int64)
        val_rows = np.asarray(f["validation_rows"], dtype=np.int64)
        X_fit = X_train[fit_rows]
        X_val = X_train[val_rows]
        A_all, info = inner_linear_maps(X_fit, X_val, grid)
        n_fit = int(X_fit.shape[0]); n_val = int(X_val.shape[0])
        if n_fit != 240 or n_val != 120:
            raise RuntimeError("unexpected inner fold row counts")
        fit_pid = train_pid[fit_rows]; fit_frame = train_frame[fit_rows]
        val_pid = train_pid[val_rows]; val_frame = train_frame[val_rows]
        R_S_stack = np.empty((nS, len(grid), n_val, rc.Q_ROIS), dtype=np.float64)
        A_roi_stack = np.empty((nS, len(grid), rc.Q_ROIS), dtype=np.float64)
        S_var_stack = np.empty((nS, rc.Q_ROIS), dtype=np.float64)
        S_mean_stack = np.empty((nS, rc.Q_ROIS), dtype=np.float64)
        S_fit_stack = np.empty((nS, n_fit, rc.Q_ROIS), dtype=np.float64)
        for si, key in enumerate(signal_keys):
            S = np.asarray(signals[key], dtype=np.float64)
            S_fit = S[fit_pid, fit_frame, :]
            S_val = S[val_pid, val_frame, :]
            P_S = (A_all @ S_fit).reshape(len(grid), n_val, rc.Q_ROIS)
            R_S = S_val[None, :, :] - P_S
            R_S_stack[si] = R_S
            A_roi_stack[si] = (R_S * R_S).mean(axis=1)
            S_var_stack[si] = S_fit.var(axis=0, ddof=0)
            S_mean_stack[si] = S_fit.mean(axis=0)
            S_fit_stack[si] = S_fit
        folds_pre.append({
            "A_all": A_all,
            "info": info,
            "fit_pid": fit_pid, "fit_frame": fit_frame,
            "val_pid": val_pid, "val_frame": val_frame,
            "n_fit": n_fit, "n_val": n_val,
            "R_S_stack": R_S_stack,
            "A_roi_stack": A_roi_stack,
            "S_var_stack": S_var_stack,
            "S_mean_stack": S_mean_stack,
            "S_fit_stack": S_fit_stack,
        })
    # Core target basis for common-reference V (universe training-core full 120 frames)
    core_idx = np.asarray(universe_core_indices[int(alloc["universe"])], dtype=np.int64)
    S_core_stack = np.empty((nS, len(core_idx) * rc.FRAMES, rc.Q_ROIS), dtype=np.float64)
    S_core_var = np.empty((nS, rc.Q_ROIS), dtype=np.float64)
    S_core_mean = np.empty((nS, rc.Q_ROIS), dtype=np.float64)
    for si, key in enumerate(signal_keys):
        Sc = np.asarray(signals[key], dtype=np.float64)[core_idx, :, :].reshape(-1, rc.Q_ROIS)
        S_core_stack[si] = Sc
        S_core_var[si] = Sc.var(axis=0, ddof=0)
        S_core_mean[si] = Sc.mean(axis=0)
    return {
        "alloc_index": int(alloc["index"]),
        "universe": int(alloc["universe"]),
        "label": str(alloc["label"]),
        "train_pid": train_pid, "train_frame": train_frame,
        "eval_indices": np.asarray(eval_indices, dtype=np.int64),
        "signal_keys": list(signal_keys),
        "signal_index": {k: i for i, k in enumerate(signal_keys)},
        "outer": outer,
        "candidates": candidates,
        "candidate_index": cand_index,
        "grid_indices": np.asarray([cand_index[float(a)] for a in grid], dtype=np.int64),
        "c_alpha_index": int(cand_index[c_alpha_norm]),
        "fixed_norm_index": int(cand_index[float(rc.FIXED_NORM_ALPHA)]),
        "c_alpha_norm": c_alpha_norm,
        "c_achieved_df": float(c_map["achieved_df"]),
        "L_maps": L_maps,
        "S_train_mean": S_train_mean,
        "P_S_outer": P_S_outer,
        "folds": folds_pre,
        "core_idx": core_idx,
        "S_core_stack": S_core_stack,
        "S_core_var": S_core_var,
        "S_core_mean": S_core_mean,
    }


def compute_inner_curves(precomp: Mapping[str, Any], E_tensor: np.ndarray,
                         active_conds: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """Return fold score curves shape (3, n_active, 13) for one residual draw."""
    nC = len(active_conds)
    sig_idx = np.zeros(nC, dtype=np.int64)
    cs = np.zeros(nC, dtype=np.float64)
    ce = np.zeros(nC, dtype=np.float64)
    for i, c in enumerate(active_conds):
        cs[i] = float(c["c_s"]); ce[i] = float(c["c_e"])
        if c["teacher"] is not None:
            sig_idx[i] = precomp["signal_index"][rc.signal_key(c["teacher"], c["mapping"])]
    out = np.empty((3, nC, len(rc.ALPHA_GRID)), dtype=np.float64)
    for fi, fold in enumerate(precomp["folds"]):
        E_fit = E_tensor[fold["fit_pid"], fold["fit_frame"], :]
        E_val = E_tensor[fold["val_pid"], fold["val_frame"], :]
        P_E = (fold["A_all"] @ E_fit).reshape(len(rc.ALPHA_GRID), fold["n_val"], rc.Q_ROIS)
        R_E = E_val[None, :, :] - P_E
        B_roi = (R_E * R_E).mean(axis=1)  # (13,64)
        E_var = E_fit.var(axis=0, ddof=0)
        E_mean = E_fit.mean(axis=0)
        # cross residual term per signal/alpha/roi
        C_roi = np.einsum("savr,avr->sar", fold["R_S_stack"], R_E, optimize=True) / float(fold["n_val"])
        cross_fit = (fold["S_fit_stack"] * E_fit[None, :, :]).mean(axis=1) - fold["S_mean_stack"] * E_mean[None, :]
        A_sel = fold["A_roi_stack"][sig_idx]        # (C,13,64)
        C_sel = C_roi[sig_idx]                       # (C,13,64)
        Svar_sel = fold["S_var_stack"][sig_idx]      # (C,64)
        cross_sel = cross_fit[sig_idx]               # (C,64)
        c2s = (cs * cs)[:, None, None]
        c2e = (ce * ce)[:, None, None]
        cse = (2.0 * cs * ce)[:, None, None]
        numer = c2s * A_sel + c2e * B_roi[None, :, :] + cse * C_sel
        c2s2 = (cs * cs)[:, None]
        c2e2 = (ce * ce)[:, None]
        cse2 = (2.0 * cs * ce)[:, None]
        denom = c2s2 * Svar_sel + c2e2 * E_var[None, :] + cse2 * cross_sel
        if not np.isfinite(denom).all() or np.any(denom <= 1e-14):
            raise RuntimeError("inner-fit target variance invalid")
        out[fi] = np.mean(numer / denom[:, None, :], axis=2)
    if not np.isfinite(out).all():
        raise RuntimeError("inner score curves non-finite")
    return out


def select_arms_from_curves(fold_scores: np.ndarray) -> dict[str, np.ndarray]:
    """Compute A/H/CV_1SE alpha-grid indices for each active condition."""
    if fold_scores.ndim != 3 or fold_scores.shape[0] != 3 or fold_scores.shape[2] != len(rc.ALPHA_GRID):
        raise ValueError("fold_scores shape invalid")
    mean_curve = fold_scores.mean(axis=0)  # (C,13)
    nC = mean_curve.shape[0]
    idx_A = np.argmin(mean_curve, axis=1)
    idx_H = np.argmin(mean_curve[:, :len(rc.ALPHA_GRID_HIST)], axis=1)
    idx_1se = np.empty(nC, dtype=np.int64)
    se_best = np.empty(nC, dtype=np.float64)
    for c in range(nC):
        b = int(idx_A[c])
        vals = fold_scores[:, c, b]
        se = float(np.std(vals, ddof=1) / math.sqrt(3.0))
        se_best[c] = se
        thresh = float(mean_curve[c, b] + se)
        eligible = np.where(mean_curve[c] <= thresh)[0]
        if eligible.size == 0:
            raise RuntimeError("1-SE eligibility set empty")
        idx_1se[c] = int(eligible.max())
    return {
        "A_grid_idx": idx_A.astype(np.int64),
        "H_grid_idx": idx_H.astype(np.int64),
        "CV1SE_grid_idx": idx_1se,
        "se_best": se_best,
        "best_curve_mean": mean_curve[np.arange(nC), idx_A],
    }


def compute_V_and_ybar(precomp: Mapping[str, Any], E_tensor: np.ndarray,
                       active_conds: Sequence[Mapping[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return target common-reference V (C,64) and training-mean ybar (C,64)."""
    nC = len(active_conds)
    sig_idx = np.zeros(nC, dtype=np.int64)
    cs = np.zeros(nC, dtype=np.float64)
    ce = np.zeros(nC, dtype=np.float64)
    for i, c in enumerate(active_conds):
        cs[i] = float(c["c_s"]); ce[i] = float(c["c_e"])
        if c["teacher"] is not None:
            sig_idx[i] = precomp["signal_index"][rc.signal_key(c["teacher"], c["mapping"])]
    E_core = E_tensor[precomp["core_idx"], :, :].reshape(-1, rc.Q_ROIS)
    E_core_var = E_core.var(axis=0, ddof=0)
    E_core_mean = E_core.mean(axis=0)
    S_core = precomp["S_core_stack"]
    cross_core = (S_core * E_core[None, :, :]).mean(axis=1) - precomp["S_core_mean"] * E_core_mean[None, :]
    V = (cs * cs)[:, None] * precomp["S_core_var"][sig_idx] \
        + (ce * ce)[:, None] * E_core_var[None, :] \
        + (2.0 * cs * ce)[:, None] * cross_core[sig_idx]
    if not np.isfinite(V).all() or np.any(V <= 1e-14):
        raise RuntimeError("common-reference V invalid")
    E_train = E_tensor[precomp["train_pid"], precomp["train_frame"], :]
    E_train_mean = E_train.mean(axis=0)
    ybar = cs[:, None] * precomp["S_train_mean"][sig_idx] + ce[:, None] * E_train_mean[None, :]
    return V, ybar, E_train


def evaluate_draw_metrics(precomp: Mapping[str, Any], E_tensor: np.ndarray,
                          active_conds: Sequence[Mapping[str, Any]],
                          signals: Mapping[str, np.ndarray],
                          fold_scores: np.ndarray | None = None) -> dict[str, Any]:
    """Evaluate all 5 arms for active conditions on one target draw.

    Returns metrics array (C,5,11), max closure, selected alpha grid/candidate info.
    """
    if fold_scores is None:
        fold_scores = compute_inner_curves(precomp, E_tensor, active_conds)
    sel = select_arms_from_curves(fold_scores)
    V, ybar, E_train = compute_V_and_ybar(precomp, E_tensor, active_conds)
    nC = len(active_conds)
    sig_idx = np.zeros(nC, dtype=np.int64)
    cs = np.zeros(nC, dtype=np.float64)
    ce = np.zeros(nC, dtype=np.float64)
    for i, c in enumerate(active_conds):
        cs[i] = float(c["c_s"]); ce[i] = float(c["c_e"])
        if c["teacher"] is not None:
            sig_idx[i] = precomp["signal_index"][rc.signal_key(c["teacher"], c["mapping"])]
    grid_cand = precomp["grid_indices"]
    alpha_idx = np.empty((nC, len(rc.ARMS)), dtype=np.int64)
    alpha_idx[:, 0] = grid_cand[sel["A_grid_idx"]]
    alpha_idx[:, 1] = grid_cand[sel["H_grid_idx"]]
    alpha_idx[:, 2] = precomp["c_alpha_index"]
    alpha_idx[:, 3] = precomp["fixed_norm_index"]
    alpha_idx[:, 4] = grid_cand[sel["CV1SE_grid_idx"]]
    # E outer predictions only for unique selected candidate indices
    uniq = np.unique(alpha_idx)
    local = {int(a): k for k, a in enumerate(uniq)}
    P_E_u = np.empty((len(uniq), rc.N_EVAL * rc.FRAMES, rc.Q_ROIS), dtype=np.float64)
    for k, ai in enumerate(uniq):
        P_E_u[k] = precomp["L_maps"][int(ai)] @ E_train
    E_eval = E_tensor[precomp["eval_indices"], :, :].reshape(rc.N_EVAL * rc.FRAMES, rc.Q_ROIS)
    # Y evaluation targets for active conditions (C,1560,64)
    Y = np.empty((nC, rc.N_EVAL * rc.FRAMES, rc.Q_ROIS), dtype=np.float64)
    for i in range(nC):
        if active_conds[i]["teacher"] is None:
            Y[i] = ce[i] * E_eval
        else:
            S_eval = np.asarray(signals[precomp["signal_keys"][int(sig_idx[i])]], dtype=np.float64)[
                precomp["eval_indices"], :, :].reshape(rc.N_EVAL * rc.FRAMES, rc.Q_ROIS)
            Y[i] = cs[i] * S_eval + ce[i] * E_eval
    Y4 = Y.reshape(nC, rc.N_EVAL, rc.FRAMES, rc.Q_ROIS)
    y1 = Y4.mean(axis=2)                      # (C,13,64)
    y2 = (Y4 * Y4).mean(axis=2)               # (C,13,64)
    zero_cp = np.mean(y2 / V[:, None, :], axis=(1, 2))
    tm_roi = y2 - 2.0 * ybar[:, None, :] * y1 + ybar[:, None, :] ** 2
    trainmean_cp = np.mean(tm_roi / V[:, None, :], axis=(1, 2))
    if not (np.isfinite(zero_cp).all() and np.isfinite(trainmean_cp).all()):
        raise RuntimeError("baseline metrics non-finite")
    metrics = np.zeros((nC, len(rc.ARMS), len(rc.METRICS)), dtype=np.float64)
    max_closure = 0.0
    for ai in range(len(rc.ARMS)):
        cand_list = alpha_idx[:, ai]
        c_idx = np.asarray([local[int(x)] for x in cand_list], dtype=np.int64)
        P_S_sel = precomp["P_S_outer"][sig_idx, cand_list]   # (C,1560,64)
        P = cs[:, None, None] * P_S_sel + ce[:, None, None] * P_E_u[c_idx]
        P4 = P.reshape(nC, rc.N_EVAL, rc.FRAMES, rc.Q_ROIS)
        diff = Y4 - P4
        mse_roi = (diff * diff).mean(axis=2)            # (C,13,64)
        nmse = np.mean(mse_roi / V[:, None, :], axis=(1, 2))
        raw_mse = np.mean(mse_roi, axis=(1, 2))
        P2_roi = (P4 * P4).mean(axis=2)
        energy = np.mean(P2_roi / V[:, None, :], axis=(1, 2))
        YP_roi = (Y4 * P4).mean(axis=2)
        alignment = -2.0 * np.mean(YP_roi / V[:, None, :], axis=(1, 2))
        delta = energy + alignment
        p_closure = float(np.max(np.abs(nmse - (zero_cp + delta))))
        max_closure = max(max_closure, p_closure)
        # Pearson r per ROI averaged over eval participants/ROIs
        muP = P4.mean(axis=2)
        varP = np.maximum(P2_roi - muP * muP, 0.0)
        varY = np.maximum(y2 - y1 * y1, 0.0)
        cov = YP_roi - y1 * muP
        denom_r = np.sqrt(varP * varY)
        r_roi = np.where((varP <= 1e-24) | (denom_r <= 1e-24), 0.0, cov / np.where(denom_r <= 1e-24, 1.0, denom_r))
        pearson = np.mean(r_roi, axis=(1, 2))
        r2_roi = np.where(varY <= 1e-24, 0.0, 1.0 - mse_roi / np.where(varY <= 1e-24, 1.0, varY))
        r2_eval = np.mean(r2_roi, axis=(1, 2))
        metrics[:, ai, rc.METRIC_IDX["nmse"]] = nmse
        metrics[:, ai, rc.METRIC_IDX["raw_mse"]] = raw_mse
        metrics[:, ai, rc.METRIC_IDX["energy_nmse"]] = energy
        metrics[:, ai, rc.METRIC_IDX["alignment_nmse"]] = alignment
        metrics[:, ai, rc.METRIC_IDX["zero_nmse"]] = zero_cp
        metrics[:, ai, rc.METRIC_IDX["trainmean_nmse"]] = trainmean_cp
        metrics[:, ai, rc.METRIC_IDX["improvement_zero"]] = zero_cp - nmse
        metrics[:, ai, rc.METRIC_IDX["improvement_trainmean"]] = trainmean_cp - nmse
        metrics[:, ai, rc.METRIC_IDX["pearson_r"]] = pearson
        metrics[:, ai, rc.METRIC_IDX["r2_eval"]] = r2_eval
        metrics[:, ai, rc.METRIC_IDX["delta_nmse"]] = delta
    if not np.isfinite(metrics).all():
        raise RuntimeError("batch metrics non-finite")
    return {
        "metrics": metrics,
        "max_closure": max_closure,
        "alpha_idx": alpha_idx,
        "grid_idx_A": sel["A_grid_idx"],
        "grid_idx_H": sel["H_grid_idx"],
        "grid_idx_CV1SE": sel["CV1SE_grid_idx"],
        "se_best": sel["se_best"],
    }


def participant_metrics(P: np.ndarray, Y: np.ndarray, V: np.ndarray,
                        ybar_train: np.ndarray) -> tuple[np.ndarray, float]:
    """Direct per-participant metrics (13,11) and max NMSE decomposition closure.

    Used for deterministic parity/replay tests; P/Y shape (13,120,64), V (64,).
    """
    P = np.asarray(P, dtype=np.float64); Y = np.asarray(Y, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64); ybar = np.asarray(ybar_train, dtype=np.float64)
    if P.shape != (rc.N_EVAL, rc.FRAMES, rc.Q_ROIS) or Y.shape != P.shape or V.shape != (rc.Q_ROIS,):
        raise ValueError("participant_metrics shape invalid")
    Y4 = Y
    P4 = P
    mse_roi = ((Y4 - P4) ** 2).mean(axis=1)
    nmse = np.mean(mse_roi / V[None, :], axis=1)
    raw_mse = np.mean(mse_roi, axis=1)
    P2 = (P4 * P4).mean(axis=1)
    energy = np.mean(P2 / V[None, :], axis=1)
    Y2 = (Y4 * Y4).mean(axis=1)
    YP = (Y4 * P4).mean(axis=1)
    align = -2.0 * np.mean(YP / V[None, :], axis=1)
    delta = energy + align
    zero = np.mean(Y2 / V[None, :], axis=1)
    y1 = Y4.mean(axis=1); p1 = P4.mean(axis=1)
    tm = np.mean((Y2 - 2.0 * ybar[None, :] * y1 + ybar[None, :] ** 2) / V[None, :], axis=1)
    varY = np.maximum(Y2 - y1 * y1, 0.0)
    varP = np.maximum(P2 - p1 * p1, 0.0)
    cov = YP - y1 * p1
    den = np.sqrt(varY * varP)
    r = np.where((varP <= 1e-24) | (den <= 1e-24), 0.0, cov / np.where(den <= 1e-24, 1.0, den))
    pearson = r.mean(axis=1)
    r2 = np.where(varY <= 1e-24, 0.0, 1.0 - mse_roi / np.where(varY <= 1e-24, 1.0, varY)).mean(axis=1)
    closure = float(np.max(np.abs(nmse - (zero + delta))))
    out = np.zeros((rc.N_EVAL, len(rc.METRICS)), dtype=np.float64)
    out[:, rc.METRIC_IDX["nmse"]] = nmse
    out[:, rc.METRIC_IDX["raw_mse"]] = raw_mse
    out[:, rc.METRIC_IDX["energy_nmse"]] = energy
    out[:, rc.METRIC_IDX["alignment_nmse"]] = align
    out[:, rc.METRIC_IDX["zero_nmse"]] = zero
    out[:, rc.METRIC_IDX["trainmean_nmse"]] = tm
    out[:, rc.METRIC_IDX["improvement_zero"]] = zero - nmse
    out[:, rc.METRIC_IDX["improvement_trainmean"]] = tm - nmse
    out[:, rc.METRIC_IDX["pearson_r"]] = pearson
    out[:, rc.METRIC_IDX["r2_eval"]] = r2
    out[:, rc.METRIC_IDX["delta_nmse"]] = delta
    if not np.isfinite(out).all():
        raise ValueError("participant metrics non-finite")
    return out, closure
