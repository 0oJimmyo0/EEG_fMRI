"""Reproducible RA-0 synthetic defect qualification checks."""

from __future__ import annotations

import numpy as np

from acmmm.qa.mm3a_alignment import (
    cosine_score_matrix,
    fit_standardizer,
    reduced_rank_ridge_scores,
    ridge_scores,
    score_directions,
    transform_standardizer,
)


def run_ra0_synthetic_suite(seed: int = 2026) -> dict[str, float]:
    """Run reproducible synthetic checks for RA-0 Defects D1 (raw BOLD) and D2 (truncate-B vs RRR)."""
    rng = np.random.default_rng(seed)

    # D2: _truncate_rank(B_ridge, 4) vs exact RRR (B_ridge @ V_r @ V_r^T)
    n_tr, n_ev, dx, dy = 250, 36, 200, 445
    u_lat = rng.normal(size=(n_tr + n_ev, 4))
    w_x = rng.normal(size=(4, dx)) * 0.2
    w_y = rng.normal(size=(4, dy))
    x = u_lat @ w_x + rng.normal(size=(n_tr + n_ev, dx)) * np.concatenate([np.full(20, 0.3), np.full(180, 3.0)])
    y = u_lat @ w_y + rng.normal(size=(n_tr + n_ev, dy)) * 0.5
    xtr, xev, ytr, yev = x[:n_tr], x[n_tr:], y[:n_tr], y[n_tr:]

    sxy_hist, syx_hist = reduced_rank_ridge_scores(xtr, ytr, xev, yev)
    mrr_hist = float(score_directions(sxy_hist, syx_hist)["bidirectional_mrr"])

    sx, sy = fit_standardizer(xtr), fit_standardizer(ytr)
    xt, yt = transform_standardizer(xtr, sx), transform_standardizer(ytr, sy)
    xe, ye = transform_standardizer(xev, sx), transform_standardizer(yev, sy)
    a_xy = xt.T @ xt + np.eye(xt.shape[1])
    b_xy = np.linalg.solve(a_xy, xt.T @ yt)
    m_xy = yt.T @ xt @ b_xy
    eigvals, eigvecs = np.linalg.eigh(m_xy)
    vr_xy = eigvecs[:, np.argsort(eigvals)[::-1][:4]]
    b_xy_rrr = b_xy @ vr_xy @ vr_xy.T

    a_yx = yt.T @ yt + np.eye(yt.shape[1])
    b_yx = np.linalg.solve(a_yx, yt.T @ xt)
    m_yx = xt.T @ yt @ b_yx
    eigvals_y, eigvecs_y = np.linalg.eigh(m_yx)
    vr_yx = eigvecs_y[:, np.argsort(eigvals_y)[::-1][:4]]
    b_yx_rrr = b_yx @ vr_yx @ vr_yx.T

    mrr_true = float(
        score_directions(cosine_score_matrix(xe @ b_xy_rrr, ye), cosine_score_matrix(ye @ b_yx_rrr, xe))["bidirectional_mrr"]
    )

    # D1: Raw unnormalized BOLD offset (SD=31.77) vs demeaned clean signal in LOSO ROI prediction
    n_subs, n_win, d_eeg, d_roi = 8, 36, 20, 445
    eegs = [rng.normal(size=(n_win, d_eeg)) for _ in range(n_subs)]
    w_true = rng.normal(size=(d_eeg, d_roi)) * 0.15
    rois_clean = [eegs[i] @ w_true + rng.normal(size=(n_win, d_roi)) * 0.5 for i in range(n_subs)]
    offsets = [rng.normal(loc=330.0, scale=31.77, size=(1, d_roi)) for _ in range(n_subs)]
    rois_raw = [rois_clean[i] + offsets[i] for i in range(n_subs)]

    def _loso_r2(xs: list[np.ndarray], ys: list[np.ndarray]) -> float:
        mses_m, mses_0 = [], []
        for ev in range(n_subs):
            xtr_l = np.vstack([xs[i] for i in range(n_subs) if i != ev])
            ytr_l = np.vstack([ys[i] for i in range(n_subs) if i != ev])
            sx_l, sy_l = fit_standardizer(xtr_l), fit_standardizer(ytr_l)
            xt_l, xe_l = transform_standardizer(xtr_l, sx_l), transform_standardizer(xs[ev], sx_l)
            yt_l, ye_l = transform_standardizer(ytr_l, sy_l), transform_standardizer(ys[ev], sy_l)
            w = np.linalg.solve(xt_l.T @ xt_l + 100.0 * np.eye(xt_l.shape[1]), xt_l.T @ yt_l)
            mses_m.append(float(np.mean((ye_l - xe_l @ w) ** 2)))
            mses_0.append(float(np.mean(ye_l**2)))
        return float(1.0 - np.mean(mses_m) / np.mean(mses_0))

    return {
        "d2_hist_mrr": mrr_hist,
        "d2_true_rrr_mrr": mrr_true,
        "d1_raw_unnorm_r2": _loso_r2(eegs, rois_raw),
        "d1_demeaned_clean_r2": _loso_r2(eegs, rois_clean),
    }


if __name__ == "__main__":
    print(run_ra0_synthetic_suite())
