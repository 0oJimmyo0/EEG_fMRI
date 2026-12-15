"""Frozen evaluation, nuisance-control, and null-diagnostic utilities for MM-4A.

Reuses the MM-3A linear CKA, bidirectional MRR, and conventional Ridge / RRR /
CCA primitives without hyperparameter selection on evaluation folds.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np
from scipy.signal import welch

from acmmm.qa.mm3a_alignment import (
    _ridge_coefficient,
    _validate_pair,
    cosine_score_matrix,
    fit_standardizer,
    reduced_rank_ridge_scores,
    regularized_cca_scores,
    ridge_scores,
    score_directions,
    transform_standardizer,
)
from acmmm.qa.mm3a_evaluation import (
    cyclic_shift_cka_null,
    linear_cka,
    random_ranking_mrr_chance,
    require_disjoint_roles,
)


def extract_ecg_40s_features(ecg_200hz_uv: np.ndarray) -> np.ndarray:
    """Compute matched 40-s ECG nuisance features (5 log-band-powers + RMS + std + peak-abs)."""
    x = np.asarray(ecg_200hz_uv, dtype=np.float64)
    if x.ndim != 1 or x.size != 40 * 200 or not np.isfinite(x).all():
        raise ValueError("ECG 40-s interval must be finite 1-D [8000]")
    centered = x - x.mean()
    freqs, psd = welch(centered, fs=200.0, window="hamming", nperseg=400, noverlap=200, axis=-1)
    bands = ((0.5, 2.0), (2.0, 5.0), (5.0, 10.0), (10.0, 25.0), (25.0, 45.0))
    bp = [float(np.trapezoid(psd[(freqs >= lo) & (freqs <= hi)], freqs[(freqs >= lo) & (freqs <= hi)]))
          for lo, hi in bands]
    log_bp = np.log(np.maximum(bp, 1e-12))
    rms = float(np.sqrt(np.mean(centered * centered)))
    p99 = float(np.percentile(np.abs(centered), 99))
    out = np.concatenate((log_bp, [np.log(max(rms, 1e-12)), np.log(max(p99, 1e-12))])).astype(np.float32)
    if not np.isfinite(out).all():
        raise ValueError("ECG nuisance features contain nonfinite values")
    return out


def extract_motion_40s_features(mcflirt_par_window: np.ndarray) -> np.ndarray:
    """Summarize 20-frame mcflirt 6-DOF parameters (mean abs, std, mean abs diff -> 18-D)."""
    p = np.asarray(mcflirt_par_window, dtype=np.float64)
    if p.shape != (20, 6) or not np.isfinite(p).all():
        raise ValueError("motion window must be finite [20, 6]")
    dp = np.diff(p, axis=0)
    feats = np.concatenate((np.mean(np.abs(p), axis=0), np.std(p, axis=0), np.mean(np.abs(dp), axis=0)))
    return feats.astype(np.float32)


def extract_feeltrace_40s_features(ft_4ch_200hz: np.ndarray) -> np.ndarray:
    """Summarize 40-s FEELTRACE channels (ft_valance, ft_arousal, ft_x, ft_y: mean, std, abs-diff -> 12-D)."""
    arr = np.asarray(ft_4ch_200hz, dtype=np.float64)
    if arr.shape != (4, 40 * 200) or not np.isfinite(arr).all():
        raise ValueError("FEELTRACE window must be finite [4, 8000]")
    d = np.diff(arr, axis=1)
    feats = np.concatenate((np.mean(arr, axis=1), np.std(arr, axis=1), np.mean(np.abs(d), axis=1)))
    return feats.astype(np.float32)


def residualize_train_fit(
    train_target: np.ndarray,
    train_nuisance: np.ndarray,
    eval_target: np.ndarray,
    eval_nuisance: np.ndarray,
    *,
    alpha: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Regress nuisance out of target using training fold only (with intercept)."""
    y_tr = np.asarray(train_target, dtype=np.float64)
    z_tr = np.asarray(train_nuisance, dtype=np.float64)
    y_ev = np.asarray(eval_target, dtype=np.float64)
    z_ev = np.asarray(eval_nuisance, dtype=np.float64)
    if y_tr.shape[0] != z_tr.shape[0] or y_ev.shape[0] != z_ev.shape[0]:
        raise ValueError("target and nuisance row counts must match")
    z_mean = z_tr.mean(axis=0, keepdims=True)
    z_std = np.where(z_tr.std(axis=0, keepdims=True) > 0, z_tr.std(axis=0, keepdims=True), 1.0)
    zn_tr = (z_tr - z_mean) / z_std
    zn_ev = (z_ev - z_mean) / z_std
    y_mean = y_tr.mean(axis=0, keepdims=True)
    yc_tr = y_tr - y_mean
    yc_ev = y_ev - y_mean
    d = zn_tr.shape[1]
    coef = np.linalg.solve(zn_tr.T @ zn_tr + alpha * np.eye(d), zn_tr.T @ yc_tr)
    return (yc_tr - zn_tr @ coef) + y_mean, (yc_ev - zn_ev @ coef) + y_mean


def _safe_rrr4_scores(
    train_x: np.ndarray, train_y: np.ndarray, eval_x: np.ndarray, eval_y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Use MM-3A RRR-4 directly, falling back to LAPACK gesvd if dgesdd fails to converge."""
    try:
        return reduced_rank_ridge_scores(train_x, train_y, eval_x, eval_y)
    except np.linalg.LinAlgError:
        from scipy.linalg import svd as sp_svd

        x_tr, y_tr, x_ev, y_ev = _validate_pair(train_x, train_y, eval_x, eval_y)
        sx, sy = fit_standardizer(x_tr), fit_standardizer(y_tr)
        xs_tr, ys_tr = transform_standardizer(x_tr, sx), transform_standardizer(y_tr, sy)
        xs_ev, ys_ev = transform_standardizer(x_ev, sx), transform_standardizer(y_ev, sy)

        def _trunc4(mat: np.ndarray) -> np.ndarray:
            u, s, vt = sp_svd(mat, full_matrices=False, lapack_driver="gesvd")
            keep = min(4, s.size)
            return (u[:, :keep] * s[:keep]) @ vt[:keep, :]

        b_xy = _trunc4(_ridge_coefficient(xs_tr, ys_tr, 1.0))
        b_yx = _trunc4(_ridge_coefficient(ys_tr, xs_tr, 1.0))
        return cosine_score_matrix(xs_ev @ b_xy, ys_ev), cosine_score_matrix(ys_ev @ b_yx, xs_ev)


def loso_bidirectional_retrieval(
    features_x_by_role: Mapping[str, np.ndarray],
    features_y_by_role: Mapping[str, np.ndarray],
    *,
    method: str = "ridge",
    nuisance_y_by_role: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run participant-disjoint leave-one-subject-out retrieval and shift nulls."""
    roles = tuple(sorted(features_x_by_role))
    if tuple(sorted(features_y_by_role)) != roles or len(roles) < 2:
        raise ValueError("roles must match across X and Y with >=2 subjects")

    scorers = {
        "ridge": ridge_scores,
        "rrr4": _safe_rrr4_scores,
        "cca4": regularized_cca_scores,
    }
    if method not in scorers:
        raise ValueError(f"unsupported method: {method}")
    scorer = scorers[method]

    per_role: dict[str, Any] = {}
    all_mrrs = []
    all_chance = []
    all_shift_ranks = []
    for eval_role in roles:
        fit_roles = tuple(r for r in roles if r != eval_role)
        require_disjoint_roles(fit_roles, (eval_role,))
        train_x = np.concatenate([features_x_by_role[r] for r in fit_roles], axis=0)
        train_y = np.concatenate([features_y_by_role[r] for r in fit_roles], axis=0)
        eval_x = np.asarray(features_x_by_role[eval_role], dtype=np.float64)
        eval_y = np.asarray(features_y_by_role[eval_role], dtype=np.float64)
        if nuisance_y_by_role is not None:
            train_nuis = np.concatenate([nuisance_y_by_role[r] for r in fit_roles], axis=0)
            eval_nuis = np.asarray(nuisance_y_by_role[eval_role], dtype=np.float64)
            train_y, eval_y = residualize_train_fit(train_y, train_nuis, eval_y, eval_nuis)

        s_xy, s_yx = scorer(train_x, train_y, eval_x, eval_y)
        res = score_directions(s_xy, s_yx)
        k = eval_x.shape[0]
        chance = random_ranking_mrr_chance(k)

        # Autocorrelation-preserving cyclic shift null on evaluation gallery
        # Evaluates the exact same fitted score matrix under all nonzero cyclic shifts of eval_y
        shift_mrrs = []
        for shift in range(1, k):
            rolled_xy = np.roll(s_xy, -shift, axis=1)
            rolled_yx = np.roll(s_yx, -shift, axis=0)
            shift_res = score_directions(rolled_xy, rolled_yx)
            shift_mrrs.append(float(shift_res["bidirectional_mrr"]))
        obs = float(res["bidirectional_mrr"])
        exceed_count = sum(1 for v in shift_mrrs if obs > v)
        # Also block-2 shift null (even shifts only -> preserves 80-s contiguous blocks)
        block2_mrrs = [shift_mrrs[i] for i in range(len(shift_mrrs)) if (i + 1) % 2 == 0]

        per_role[eval_role] = {
            "K": k,
            "chance_mrr": chance,
            "bidirectional_mrr": obs,
            "eeg_to_fmri_mrr": float(res["query_to_gallery_mrr"]),
            "fmri_to_eeg_mrr": float(res["gallery_to_query_mrr"]),
            "shift_null_mean": float(np.mean(shift_mrrs)),
            "shift_null_max": float(np.max(shift_mrrs)),
            "n_shifts": len(shift_mrrs),
            "exceeds_shifts": exceed_count,
            "block2_null_mean": float(np.mean(block2_mrrs)) if block2_mrrs else math.nan,
        }
        all_mrrs.append(obs)
        all_chance.append(chance)
        all_shift_ranks.append(exceed_count / len(shift_mrrs))

    return {
        "method": method,
        "macro_mrr": float(np.mean(all_mrrs)),
        "macro_chance": float(np.mean(all_chance)),
        "macro_shift_null_mean": float(np.mean([per_role[r]["shift_null_mean"] for r in roles])),
        "macro_exceed_fraction": float(np.mean(all_shift_ranks)),
        "per_role": per_role,
    }


def loso_cka_summary(
    features_x_by_role: Mapping[str, np.ndarray],
    features_y_by_role: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """Compute within-participant linear CKA and cyclic-shift null calibration."""
    roles = tuple(sorted(features_x_by_role))
    per_role: dict[str, Any] = {}
    for role in roles:
        x = np.asarray(features_x_by_role[role], dtype=np.float64)
        y = np.asarray(features_y_by_role[role], dtype=np.float64)
        obs = linear_cka(x, y)
        shifts = cyclic_shift_cka_null(x, y)
        per_role[role] = {
            "K": int(x.shape[0]),
            "cka": obs,
            "shift_mean": float(np.mean(shifts)),
            "shift_max": float(np.max(shifts)),
            "cka_minus_shift_mean": obs - float(np.mean(shifts)),
            "exceeds_shifts": sum(1 for s in shifts if obs > s),
            "n_shifts": len(shifts),
        }
    return {
        "macro_cka": float(np.mean([per_role[r]["cka"] for r in roles])),
        "macro_cka_minus_shift_mean": float(np.mean([per_role[r]["cka_minus_shift_mean"] for r in roles])),
        "per_role": per_role,
    }
