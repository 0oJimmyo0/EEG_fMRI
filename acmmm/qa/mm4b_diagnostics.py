"""MM-4B CPU-only diagnostics for nuisance decomposition, within-subject vs LOSO,
temporal readouts on existing caches, and low-sample PCA estimation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.signal import welch

from acmmm.qa.mm3a_alignment import (
    fit_standardizer,
    regularized_cca_scores,
    ridge_scores,
    score_directions,
    transform_standardizer,
)
from acmmm.qa.mm3a_evaluation import (
    linear_cka,
    random_ranking_mrr_chance,
    require_disjoint_roles,
)
from acmmm.qa.mm4a_diagnostics import _safe_rrr4_scores, residualize_train_fit


def residualize_fold(
    train_x: np.ndarray,
    train_y: np.ndarray,
    eval_x: np.ndarray,
    eval_y: np.ndarray,
    train_nuis: np.ndarray | None,
    eval_nuis: np.ndarray | None,
    *,
    mode: str = "xy_both",
    alpha: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply fold-specific nuisance residualization (none, y_only, or xy_both)."""
    x_tr = np.asarray(train_x, dtype=np.float64)
    y_tr = np.asarray(train_y, dtype=np.float64)
    x_ev = np.asarray(eval_x, dtype=np.float64)
    y_ev = np.asarray(eval_y, dtype=np.float64)
    if mode == "none" or train_nuis is None or eval_nuis is None:
        return x_tr, y_tr, x_ev, y_ev
    if mode == "y_only":
        yr_tr, yr_ev = residualize_train_fit(y_tr, train_nuis, y_ev, eval_nuis, alpha=alpha)
        return x_tr, yr_tr, x_ev, yr_ev
    if mode == "xy_both":
        xr_tr, xr_ev = residualize_train_fit(x_tr, train_nuis, x_ev, eval_nuis, alpha=alpha)
        yr_tr, yr_ev = residualize_train_fit(y_tr, train_nuis, y_ev, eval_nuis, alpha=alpha)
        return xr_tr, yr_tr, xr_ev, yr_ev
    raise ValueError(f"unsupported residualization mode: {mode}")


def fit_apply_train_pca(
    train_arr: np.ndarray,
    eval_arr: np.ndarray,
    n_components: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Standardize and project via SVD PCA fit strictly on training rows."""
    sx = fit_standardizer(train_arr)
    x_tr = transform_standardizer(train_arr, sx)
    x_ev = transform_standardizer(eval_arr, sx)
    k = min(int(n_components), x_tr.shape[0] - 1, x_tr.shape[1])
    if k < 1:
        raise ValueError("PCA rank must be >= 1")
    _, _, vt = np.linalg.svd(x_tr, full_matrices=False)
    basis = vt[:k].T
    return x_tr @ basis, x_ev @ basis


def _score_pair(
    train_x: np.ndarray,
    train_y: np.ndarray,
    eval_x: np.ndarray,
    eval_y: np.ndarray,
    *,
    method: str = "ridge",
    pca_dim: int | None = None,
) -> dict[str, Any]:
    if pca_dim is not None:
        train_x, eval_x = fit_apply_train_pca(train_x, eval_x, pca_dim)
        train_y, eval_y = fit_apply_train_pca(train_y, eval_y, pca_dim)
    scorers = {
        "ridge": ridge_scores,
        "rrr4": _safe_rrr4_scores,
        "cca4": regularized_cca_scores,
    }
    if method not in scorers:
        raise ValueError(f"unsupported method: {method}")
    s_xy, s_yx = scorers[method](train_x, train_y, eval_x, eval_y)
    res = score_directions(s_xy, s_yx)
    k = eval_x.shape[0]
    chance = random_ranking_mrr_chance(k)
    shift_mrrs = []
    for shift in range(1, k):
        s_res = score_directions(np.roll(s_xy, -shift, axis=1), np.roll(s_yx, -shift, axis=0))
        shift_mrrs.append(float(s_res["bidirectional_mrr"]))
    obs = float(res["bidirectional_mrr"])
    return {
        "K": k,
        "chance_mrr": chance,
        "bidirectional_mrr": obs,
        "mrr_minus_chance": obs - chance,
        "eeg_to_fmri_mrr": float(res["query_to_gallery_mrr"]),
        "fmri_to_eeg_mrr": float(res["gallery_to_query_mrr"]),
        "shift_null_mean": float(np.mean(shift_mrrs)),
        "exceeds_shifts": sum(1 for v in shift_mrrs if obs > v),
        "n_shifts": len(shift_mrrs),
    }


def continuous_ridge_prediction(
    train_x: np.ndarray,
    train_y: np.ndarray,
    eval_x: np.ndarray,
    eval_y: np.ndarray,
    *,
    alpha: float = 100.0,
) -> dict[str, float]:
    """Predict standardized Y from standardized X using ridge and evaluate held-out r and R^2."""
    sx = fit_standardizer(train_x)
    sy = fit_standardizer(train_y)
    x_tr = transform_standardizer(train_x, sx)
    x_ev = transform_standardizer(eval_x, sx)
    y_tr = transform_standardizer(train_y, sy)
    y_ev = transform_standardizer(eval_y, sy)
    p = x_tr.shape[1]
    coef = np.linalg.solve(x_tr.T @ x_tr + float(alpha) * np.eye(p), x_tr.T @ y_tr)
    y_pred = x_ev @ coef

    rs = []
    r2s = []
    for j in range(y_ev.shape[1]):
        yt = y_ev[:, j]
        yp = y_pred[:, j]
        yc = yt - yt.mean()
        pc = yp - yp.mean()
        denom = float(np.linalg.norm(yc) * np.linalg.norm(pc))
        rs.append(float(np.dot(yc, pc) / denom) if denom > 0 else 0.0)
        sst = float(np.sum(yc * yc))
        sse = float(np.sum((yt - yp) ** 2))
        r2s.append(1.0 - sse / sst if sst > 0 else 0.0)
    return {
        "mean_roi_r": float(np.mean(rs)),
        "median_roi_r": float(np.median(rs)),
        "mean_roi_r2": float(np.mean(r2s)),
    }


def within_subject_blocked_splits(
    n_windows: int = 44,
    purge_windows: int = 2,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return contiguous 2-block CV splits (train_idx, purge_idx, eval_idx) with boundary purging."""
    if n_windows != 44 or purge_windows < 1 or purge_windows >= 10:
        raise ValueError("expected 44 windows and valid purge_windows")
    half = n_windows // 2
    idx_a_tr = np.arange(0, half - purge_windows, dtype=np.int64)
    idx_a_pu = np.arange(half - purge_windows, half, dtype=np.int64)
    idx_a_ev = np.arange(half, n_windows, dtype=np.int64)

    idx_b_ev = np.arange(0, half, dtype=np.int64)
    idx_b_pu = np.arange(half, half + purge_windows, dtype=np.int64)
    idx_b_tr = np.arange(half + purge_windows, n_windows, dtype=np.int64)
    return [(idx_a_tr, idx_a_pu, idx_a_ev), (idx_b_tr, idx_b_pu, idx_b_ev)]


def evaluate_loso_44(
    x_by_role: Mapping[str, np.ndarray],
    y_by_role: Mapping[str, np.ndarray],
    *,
    nuis_by_role: Mapping[str, np.ndarray] | None = None,
    residualize_mode: str = "none",
    method: str = "ridge",
    pca_dim: int | None = None,
) -> dict[str, Any]:
    """Run LOSO (N_train=88, K_eval=44) with optional fold-specific residualization & PCA."""
    roles = tuple(sorted(x_by_role))
    per_role = {}
    for eval_role in roles:
        fit_roles = tuple(r for r in roles if r != eval_role)
        require_disjoint_roles(fit_roles, (eval_role,))
        tr_x = np.concatenate([x_by_role[r] for r in fit_roles], axis=0)
        tr_y = np.concatenate([y_by_role[r] for r in fit_roles], axis=0)
        ev_x = np.asarray(x_by_role[eval_role], dtype=np.float64)
        ev_y = np.asarray(y_by_role[eval_role], dtype=np.float64)
        tr_n = np.concatenate([nuis_by_role[r] for r in fit_roles], axis=0) if nuis_by_role is not None else None
        ev_n = np.asarray(nuis_by_role[eval_role], dtype=np.float64) if nuis_by_role is not None else None
        tr_x, tr_y, ev_x, ev_y = residualize_fold(tr_x, tr_y, ev_x, ev_y, tr_n, ev_n, mode=residualize_mode)
        per_role[eval_role] = _score_pair(tr_x, tr_y, ev_x, ev_y, method=method, pca_dim=pca_dim)
    return {
        "protocol": "loso_44",
        "method": method,
        "residualize_mode": residualize_mode,
        "pca_dim": pca_dim,
        "macro_mrr": float(np.mean([per_role[r]["bidirectional_mrr"] for r in roles])),
        "macro_chance": float(np.mean([per_role[r]["chance_mrr"] for r in roles])),
        "macro_mrr_minus_chance": float(np.mean([per_role[r]["mrr_minus_chance"] for r in roles])),
        "per_role": per_role,
    }


def evaluate_half_gallery_comparison(
    x_by_role: Mapping[str, np.ndarray],
    y_by_role: Mapping[str, np.ndarray],
    *,
    mode: str,
    nuis_by_role: Mapping[str, np.ndarray] | None = None,
    residualize_mode: str = "none",
    method: str = "ridge",
    pca_dim: int | None = None,
) -> dict[str, Any]:
    """Compare within_22 (N_train=20), loso_matched_22 (N_train=20), and loso_natural_22 (N_train=88)
    on the exact same K_eval=22 half-galleries.
    """
    roles = tuple(sorted(x_by_role))
    splits = within_subject_blocked_splits(44, purge_windows=2)
    even_10 = np.linspace(0, 43, 10, dtype=np.int64)
    per_role: dict[str, Any] = {}
    for eval_role in roles:
        fit_roles = tuple(r for r in roles if r != eval_role)
        require_disjoint_roles(fit_roles, (eval_role,))
        fold_res = []
        for tr_idx, pu_idx, ev_idx in splits:
            assert set(tr_idx.tolist()).isdisjoint(pu_idx.tolist())
            assert set(tr_idx.tolist()).isdisjoint(ev_idx.tolist())
            ev_x = np.asarray(x_by_role[eval_role][ev_idx], dtype=np.float64)
            ev_y = np.asarray(y_by_role[eval_role][ev_idx], dtype=np.float64)
            ev_n = np.asarray(nuis_by_role[eval_role][ev_idx], dtype=np.float64) if nuis_by_role is not None else None
            if mode == "within_22":
                tr_x = np.asarray(x_by_role[eval_role][tr_idx], dtype=np.float64)
                tr_y = np.asarray(y_by_role[eval_role][tr_idx], dtype=np.float64)
                tr_n = np.asarray(nuis_by_role[eval_role][tr_idx], dtype=np.float64) if nuis_by_role is not None else None
            elif mode == "loso_matched_22":
                tr_x = np.concatenate([x_by_role[r][even_10] for r in fit_roles], axis=0)
                tr_y = np.concatenate([y_by_role[r][even_10] for r in fit_roles], axis=0)
                tr_n = (
                    np.concatenate([nuis_by_role[r][even_10] for r in fit_roles], axis=0)
                    if nuis_by_role is not None
                    else None
                )
            elif mode == "loso_natural_22":
                tr_x = np.concatenate([x_by_role[r] for r in fit_roles], axis=0)
                tr_y = np.concatenate([y_by_role[r] for r in fit_roles], axis=0)
                tr_n = np.concatenate([nuis_by_role[r] for r in fit_roles], axis=0) if nuis_by_role is not None else None
            else:
                raise ValueError(f"unsupported comparison mode: {mode}")

            tr_x, tr_y, ev_x_r, ev_y_r = residualize_fold(
                tr_x, tr_y, ev_x, ev_y, tr_n, ev_n, mode=residualize_mode
            )
            res = _score_pair(tr_x, tr_y, ev_x_r, ev_y_r, method=method, pca_dim=pca_dim)
            pred = continuous_ridge_prediction(tr_x, tr_y, ev_x_r, ev_y_r, alpha=100.0)
            res["mean_roi_r"] = pred["mean_roi_r"]
            fold_res.append(res)
        per_role[eval_role] = {
            "K": 22,
            "chance_mrr": fold_res[0]["chance_mrr"],
            "bidirectional_mrr": float(np.mean([f["bidirectional_mrr"] for f in fold_res])),
            "mrr_minus_chance": float(np.mean([f["mrr_minus_chance"] for f in fold_res])),
            "eeg_to_fmri_mrr": float(np.mean([f["eeg_to_fmri_mrr"] for f in fold_res])),
            "fmri_to_eeg_mrr": float(np.mean([f["fmri_to_eeg_mrr"] for f in fold_res])),
            "mean_roi_r": float(np.mean([f["mean_roi_r"] for f in fold_res])),
        }
    return {
        "mode": mode,
        "method": method,
        "residualize_mode": residualize_mode,
        "pca_dim": pca_dim,
        "macro_mrr": float(np.mean([per_role[r]["bidirectional_mrr"] for r in roles])),
        "macro_chance": float(np.mean([per_role[r]["chance_mrr"] for r in roles])),
        "macro_mrr_minus_chance": float(np.mean([per_role[r]["mrr_minus_chance"] for r in roles])),
        "macro_mean_roi_r": float(np.mean([per_role[r]["mean_roi_r"] for r in roles])),
        "per_role": per_role,
    }


def canonical_hrf_weights_20frames(tr: float = 2.0) -> np.ndarray:
    """Fixed normalized SPM-like double-gamma HRF weights over 20 frames (0..38 s)."""
    t = np.arange(20, dtype=np.float64) * float(tr) + 1.0
    a1, a2 = 6.0, 16.0
    h = (t ** (a1 - 1.0)) * np.exp(-t) / 120.0 - (1.0 / 6.0) * (t ** (a2 - 1.0)) * np.exp(-t) / 1e12
    h = np.maximum(h, 0.0)
    return h / np.sum(h)


def hamming_weights_20frames() -> np.ndarray:
    """Normalized symmetric Hamming smoothing weights over 20 frames."""
    w = np.hamming(20).astype(np.float64)
    return w / np.sum(w)


def extract_roi_temporal_readouts(
    roi_ts: np.ndarray,
    starts: Sequence[int],
) -> dict[str, np.ndarray]:
    """Compute global mean, 4x10-s bins, HRF-weighted, Hamming control, and 10-s lagged ROI readouts."""
    arr = np.asarray(roi_ts, dtype=np.float64)
    w_hrf = canonical_hrf_weights_20frames(2.0)
    w_ham = hamming_weights_20frames()
    out_mean, out_bins, out_hrf, out_ham, out_10s = [], [], [], [], []
    for k in starts:
        win = arr[:, k : k + 20]  # [450, 20]
        out_mean.append(win.mean(axis=1))
        out_bins.append(win.reshape(450, 4, 5).mean(axis=2).reshape(-1))
        out_hrf.append(win @ w_hrf)
        out_ham.append(win @ w_ham)
        # Center 10-s EEG (10..20 s of 30-s window = 15..25 s of 40-s window) + 4 s lag -> frames 9..14 (5 frames = 10 s)
        out_10s.append(arr[:, k + 9 : k + 14].mean(axis=1))
    return {
        "roi_global_mean": np.stack(out_mean, axis=0),
        "roi_4bins_raw": np.stack(out_bins, axis=0),
        "roi_hrf_weighted": np.stack(out_hrf, axis=0),
        "roi_hamming_control": np.stack(out_ham, axis=0),
        "roi_10s_lag4s": np.stack(out_10s, axis=0),
    }


def _welch_log_bp_19ch(seg_uv: np.ndarray) -> np.ndarray:
    freqs, psd = welch(seg_uv, fs=200.0, window="hamming", nperseg=min(400, seg_uv.shape[1]), noverlap=min(200, seg_uv.shape[1] // 2), axis=-1)
    bands = ((0.5, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 75.0))
    feats = []
    for lo, hi in bands:
        mask = (freqs >= lo) & (freqs <= hi)
        p = np.trapezoid(psd[:, mask], freqs[mask], axis=-1)
        feats.append(np.log(np.maximum(p, 1e-12)))
    return np.concatenate(feats, axis=0)


def extract_eeg_temporal_readouts(cbramod_centered_scaled: np.ndarray) -> dict[str, np.ndarray]:
    """Compute 30-s global BP, 3x10-s ordered-bin BP, and center 10-s BP from [K, 19, 30, 200] patches."""
    arr = np.asarray(cbramod_centered_scaled, dtype=np.float64) * 100.0
    if arr.ndim != 4 or arr.shape[1:] != (19, 30, 200):
        raise ValueError("expected [K, 19, 30, 200] cbramod_centered_scaled array")
    bp_30, bp_3bins, bp_10c = [], [], []
    for i in range(arr.shape[0]):
        sig30 = arr[i].reshape(19, 6000)
        bp_30.append(_welch_log_bp_19ch(sig30))
        bins = [
            _welch_log_bp_19ch(arr[i, :, 0:10, :].reshape(19, 2000)),
            _welch_log_bp_19ch(arr[i, :, 10:20, :].reshape(19, 2000)),
            _welch_log_bp_19ch(arr[i, :, 20:30, :].reshape(19, 2000)),
        ]
        bp_3bins.append(np.concatenate(bins, axis=0))
        bp_10c.append(bins[1])
    return {
        "eeg_30s_bp": np.stack(bp_30, axis=0),
        "eeg_3x10s_bp_raw": np.stack(bp_3bins, axis=0),
        "eeg_10s_center": np.stack(bp_10c, axis=0),
    }
