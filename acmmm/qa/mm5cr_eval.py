"""MM-5C-R controlled re-evaluation (R0-R6 ablations, valid null controls, and independent replay)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from acmmm.qa.mm3a_alignment import (
    cosine_score_matrix,
    fit_standardizer,
    ridge_scores,
    score_directions,
    transform_standardizer,
)
from acmmm.qa.mm3a_evaluation import random_ranking_mrr_chance, require_disjoint_roles
from acmmm.qa.mm4a_diagnostics import _safe_rrr4_scores, residualize_train_fit
from acmmm.qa.mm4b_diagnostics import canonical_hrf_weights_20frames, fit_apply_train_pca
from acmmm.qa.mm4c_diagnostics import multi_positive_map_and_pk
from acmmm.qa.mm5a_token_contract import cbramod_temporal_readout, swift_temporal_readout, validate_cbramod_unpooled
from acmmm.qa.mm5cr_roi_prep import MM5CR_ROI_CACHE_VERSION
from acmmm.qa.nc0r_preprocessing import sha256_file
from acmmm.qa.run_mm5c_eval import ROLES, _eval_c1_cls, _summarize, ridge_binary_bacc


ALPHA_GRID: tuple[float, ...] = (1.0, 10.0, 100.0, 1000.0, 10000.0)


def eeg_hrf_observed_weights_30s(window_sec: float = 40.0, dt_grid: float = 0.25) -> np.ndarray:
    """Compute observed-support EEG-side HRF weights for 30 1-s CBraMod tokens at [6.5..35.5] s.

    Under BOLD window averaging over [0, 40] s, neural activity at t_j contributes proportional
    to the integral of the canonical double-gamma HRF h(u - t_j) over u in [t_j, 40].
    Note: [-25, +6) s pre-window history and [36, 40) s tail are unobserved in seg30.
    """
    from scipy.stats import gamma as sp_gamma

    tau = np.arange(0.0, 32.0 + dt_grid, dt_grid, dtype=np.float64)
    hrf = sp_gamma.pdf(tau, 6.0) - sp_gamma.pdf(tau, 16.0) / 6.0
    hrf = np.maximum(hrf, 0.0)
    if np.sum(hrf) > 0:
        hrf /= np.sum(hrf) * dt_grid

    token_centers = np.arange(6.5, 36.0, 1.0, dtype=np.float64)  # 30 tokens in [6, 36] s
    weights = np.zeros(30, dtype=np.float64)
    for idx, t_j in enumerate(token_centers):
        max_lag = max(0.0, window_sec - t_j)
        valid = tau <= max_lag
        weights[idx] = float(np.sum(hrf[valid]) * dt_grid)
    weights /= np.sum(weights)
    return weights


def cbramod_eeg_hrf_readout(tokens: np.ndarray) -> np.ndarray:
    """Apply observed-support EEG-side HRF weighting to CBraMod [N, 19, 30, 200]."""
    arr = validate_cbramod_unpooled(tokens).astype(np.float64)
    ch_mean = arr.mean(axis=1)  # [N, 30, 200]
    w = eeg_hrf_observed_weights_30s()
    return np.tensordot(ch_mean, w, axes=([1], [0]))


def _ridge_coef_any_alpha(x: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    n, d = x.shape
    if n < d:
        gram = x @ x.T
        gram[np.diag_indices(n)] += float(alpha)
        return x.T @ np.linalg.solve(gram, y)
    a_mat = x.T @ x
    a_mat[np.diag_indices(d)] += float(alpha)
    return np.linalg.solve(a_mat, x.T @ y)


def exact_rrr_ridge_coef(x: np.ndarray, y: np.ndarray, alpha: float, rank: int = 4) -> np.ndarray:
    """Exact rank-constrained ridge: B_r = B_lambda V_r V_r^T, V_r = top eigenvectors of Y^T X A^{-1} X^T Y."""
    b_lam = _ridge_coef_any_alpha(x, y, alpha)
    xb = x @ b_lam
    m_mat = y.T @ xb  # Y^T X A^{-1} X^T Y (symmetric PSD)
    m_mat = 0.5 * (m_mat + m_mat.T)
    eigvals, eigvecs = np.linalg.eigh(m_mat)
    keep = min(rank, eigvals.size)
    v_r = eigvecs[:, np.argsort(eigvals)[::-1][:keep]]
    return b_lam @ v_r @ v_r.T


def augmented_svd_rrr_reference(x: np.ndarray, y: np.ndarray, alpha: float, rank: int = 4) -> np.ndarray:
    """Independent augmented least-squares / SVD reference for rank-constrained ridge."""
    n, d = x.shape
    x_aug = np.vstack([x, np.sqrt(float(alpha)) * np.eye(d, dtype=np.float64)])
    y_aug = np.vstack([y, np.zeros((d, y.shape[1]), dtype=np.float64)])
    b_ols, _, _, _ = np.linalg.lstsq(x_aug, y_aug, rcond=None)
    y_hat = x_aug @ b_ols
    _, _, vt = np.linalg.svd(y_hat, full_matrices=False)
    keep = min(rank, vt.shape[0])
    v_r = vt[:keep].T
    return b_ols @ v_r @ v_r.T


def exact_rrr_ridge_scores(
    train_x: np.ndarray,
    train_y: np.ndarray,
    eval_x: np.ndarray,
    eval_y: np.ndarray,
    *,
    alpha: float = 1.0,
    rank: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Bidirectional cosine retrieval using mathematically exact rank-constrained ridge."""
    sx, sy = fit_standardizer(train_x), fit_standardizer(train_y)
    xt, yt = transform_standardizer(train_x, sx), transform_standardizer(train_y, sy)
    xe, ye = transform_standardizer(eval_x, sx), transform_standardizer(eval_y, sy)
    b_xy = exact_rrr_ridge_coef(xt, yt, alpha=alpha, rank=rank)
    b_yx = exact_rrr_ridge_coef(yt, xt, alpha=alpha, rank=rank)
    return cosine_score_matrix(xe @ b_xy, ye), cosine_score_matrix(ye @ b_yx, xe)


def ridge_scores_alpha(
    train_x: np.ndarray,
    train_y: np.ndarray,
    eval_x: np.ndarray,
    eval_y: np.ndarray,
    *,
    alpha: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Bidirectional cosine retrieval using full-rank ridge with specified alpha."""
    sx, sy = fit_standardizer(train_x), fit_standardizer(train_y)
    xt, yt = transform_standardizer(train_x, sx), transform_standardizer(train_y, sy)
    xe, ye = transform_standardizer(eval_x, sx), transform_standardizer(eval_y, sy)
    b_xy = _ridge_coef_any_alpha(xt, yt, alpha=alpha)
    b_yx = _ridge_coef_any_alpha(yt, xt, alpha=alpha)
    return cosine_score_matrix(xe @ b_xy, ye), cosine_score_matrix(ye @ b_yx, xe)


def select_alpha_train_only(
    x_list: list[np.ndarray],
    y_list: list[np.ndarray],
    run_list: list[np.ndarray],
    *,
    method: str,
    pca_dim: int | None,
    alpha_grid: tuple[float, ...] = ALPHA_GRID,
) -> float:
    """Select ridge alpha strictly inside the training set.

    For B >= 2 training subjects: inner participant-held-out LOSO.
    For B == 1 training subject: inner run-disjoint split (run-1 {0,2} vs run-2 {1,3}).
    """
    splits: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    if len(x_list) >= 2:
        for i in range(len(x_list)):
            x_tr = np.concatenate([x_list[j] for j in range(len(x_list)) if j != i], axis=0)
            y_tr = np.concatenate([y_list[j] for j in range(len(y_list)) if j != i], axis=0)
            x_va, y_va = x_list[i], y_list[i]
            if pca_dim is not None:
                eff_d = min(pca_dim, x_tr.shape[0] - 1, x_tr.shape[1])
                eff_dy = min(pca_dim, y_tr.shape[0] - 1, y_tr.shape[1])
                if eff_d >= 2 and eff_dy >= 2:
                    x_tr, x_va = fit_apply_train_pca(x_tr, x_va, eff_d)
                    y_tr, y_va = fit_apply_train_pca(y_tr, y_va, eff_dy)
            splits.append((x_tr, y_tr, x_va, y_va))
    else:
        rid = run_list[0]
        m0 = np.isin(rid, (0, 2))
        m1 = np.isin(rid, (1, 3))
        for tr_m, va_m in ((m0, m1), (m1, m0)):
            if np.sum(tr_m) < 2 or np.sum(va_m) < 2:
                continue
            x_tr, y_tr = x_list[0][tr_m], y_list[0][tr_m]
            x_va, y_va = x_list[0][va_m], y_list[0][va_m]
            if pca_dim is not None:
                eff_d = min(pca_dim, x_tr.shape[0] - 1, x_tr.shape[1])
                eff_dy = min(pca_dim, y_tr.shape[0] - 1, y_tr.shape[1])
                if eff_d >= 2 and eff_dy >= 2:
                    x_tr, x_va = fit_apply_train_pca(x_tr, x_va, eff_d)
                    y_tr, y_va = fit_apply_train_pca(y_tr, y_va, eff_dy)
            splits.append((x_tr, y_tr, x_va, y_va))

    if not splits:
        return alpha_grid[-1]

    best_alpha = alpha_grid[-1]
    best_mrr = -1.0
    for alpha in alpha_grid:
        mrrs = []
        for x_tr, y_tr, x_va, y_va in splits:
            if method == "ridge":
                sxy, syx = ridge_scores_alpha(x_tr, y_tr, x_va, y_va, alpha=alpha)
            else:
                sxy, syx = exact_rrr_ridge_scores(x_tr, y_tr, x_va, y_va, alpha=alpha, rank=4)
            mrrs.append(float(score_directions(sxy, syx)["bidirectional_mrr"]))
        mean_mrr = float(np.mean(mrrs))
        # Break ties conservatively toward larger alpha
        if mean_mrr > best_mrr + 1e-12 or (abs(mean_mrr - best_mrr) <= 1e-12 and alpha > best_alpha):
            best_mrr = mean_mrr
            best_alpha = alpha
    return best_alpha


def eval_retrieval_ablation(
    x_by_role: dict[str, np.ndarray],
    y_by_role: dict[str, np.ndarray],
    task_by_role: dict[str, np.ndarray],
    run_by_role: dict[str, np.ndarray],
    *,
    train_roles_by_ev: dict[str, tuple[str, ...]],
    nuis_by_role: dict[str, np.ndarray] | None = None,
    pca_dim: int | None = None,
    method: str = "ridge",
    rrr_mode: str = "exact",
    tune_alpha: bool = False,
    subset_cond: int | None = None,
) -> dict[str, Any]:
    """Run controlled LOSO retrieval for a single ablation configuration."""
    mrrs, mrr_xy_l, mrr_yx_l, maps, p5s, k_gals, ch_mrrs, alphas_used = [], [], [], [], [], [], [], []
    for ev in ROLES:
        trs = train_roles_by_ev[ev]
        require_disjoint_roles(trs, (ev,))
        xtr_l, ytr_l, rtr_l, ntr_l = [], [], [], []
        for t in trs:
            mt = np.ones(x_by_role[t].shape[0], dtype=bool) if subset_cond is None else (task_by_role[t] == subset_cond)
            xtr_l.append(np.asarray(x_by_role[t][mt], dtype=np.float64))
            ytr_l.append(np.asarray(y_by_role[t][mt], dtype=np.float64))
            rtr_l.append(np.asarray(run_by_role[t][mt], dtype=np.int64))
            if nuis_by_role is not None:
                ntr_l.append(np.asarray(nuis_by_role[t][mt], dtype=np.float64))

        mev = np.ones(x_by_role[ev].shape[0], dtype=bool) if subset_cond is None else (task_by_role[ev] == subset_cond)
        xev = np.asarray(x_by_role[ev][mev], dtype=np.float64)
        yev = np.asarray(y_by_role[ev][mev], dtype=np.float64)

        if nuis_by_role is not None:
            xtr_cat = np.concatenate(xtr_l, axis=0)
            ytr_cat = np.concatenate(ytr_l, axis=0)
            ntr_cat = np.concatenate(ntr_l, axis=0)
            nev = np.asarray(nuis_by_role[ev][mev], dtype=np.float64)
            ytr_res, yev = residualize_train_fit(ytr_cat, ntr_cat, yev, nev, alpha=1.0)
            # Split back into per-subject lists for inner CV
            offs = np.cumsum([0] + [len(a) for a in ytr_l])
            ytr_l = [ytr_res[offs[i] : offs[i + 1]] for i in range(len(ytr_l))]

        if tune_alpha:
            alpha = select_alpha_train_only(xtr_l, ytr_l, rtr_l, method=method, pca_dim=pca_dim)
        else:
            alpha = 1.0
        alphas_used.append(float(alpha))

        xtr = np.concatenate(xtr_l, axis=0)
        ytr = np.concatenate(ytr_l, axis=0)
        if pca_dim is not None:
            xtr, xev = fit_apply_train_pca(xtr, xev, min(pca_dim, xtr.shape[0] - 1, xtr.shape[1]))
            ytr, yev = fit_apply_train_pca(ytr, yev, min(pca_dim, ytr.shape[0] - 1, ytr.shape[1]))

        if method == "ridge":
            s_xy, s_yx = ridge_scores_alpha(xtr, ytr, xev, yev, alpha=alpha)
        elif rrr_mode == "hist":
            assert alpha == 1.0
            s_xy, s_yx = _safe_rrr4_scores(xtr, ytr, xev, yev)
        else:
            s_xy, s_yx = exact_rrr_ridge_scores(xtr, ytr, xev, yev, alpha=alpha, rank=4)

        sc = score_directions(s_xy, s_yx)
        mrrs.append(float(sc["bidirectional_mrr"]))
        mrr_xy_l.append(float(sc["query_to_gallery_mrr"]))
        mrr_yx_l.append(float(sc["gallery_to_query_mrr"]))
        k_ev = int(xev.shape[0])
        k_gals.append(k_ev)
        ch_mrrs.append(random_ranking_mrr_chance(k_ev))
        if subset_cond is None:
            rel = task_by_role[ev][:, None] == task_by_role[ev][None, :]
            m1, p1 = multi_positive_map_and_pk(s_xy, rel, k_top=5)
            m2, p2 = multi_positive_map_and_pk(s_yx, rel.T, k_top=5)
            maps.append(0.5 * (m1 + m2))
            p5s.append(0.5 * (p1 + p2))

    out: dict[str, Any] = {
        "K_per_subject": k_gals,
        "chance_mrr": float(np.mean(ch_mrrs)),
        "mrr": _summarize(mrrs),
        "mrr_xy": _summarize(mrr_xy_l),
        "mrr_yx": _summarize(mrr_yx_l),
        "alphas_used": alphas_used,
    }
    if subset_cond is None:
        out["task_map"] = _summarize(maps)
        out["task_p5"] = _summarize(p5s)
    return out


def eval_roi_prediction_ablation(
    eeg_by_role: dict[str, np.ndarray],
    n1_by_role: dict[str, np.ndarray],
    roi_by_role: dict[str, np.ndarray],
    *,
    tune_alpha: bool = False,
) -> dict[str, Any]:
    """Evaluate C2 continuous ROI prediction with optional nested inner-LOSO alpha selection."""
    res: dict[str, list[float]] = {
        k: [] for k in ("n1_r", "eeg_r", "both_r", "n1_mse", "eeg_mse", "both_mse", "delta_r", "delta_mse")
    }
    for ev in ROLES:
        trs = tuple(r for r in ROLES if r != ev)
        require_disjoint_roles(trs, (ev,))
        ytr = np.concatenate([roi_by_role[t] for t in trs], axis=0)
        yev = roi_by_role[ev]
        sy = fit_standardizer(ytr)
        yt, ye = transform_standardizer(ytr, sy), transform_standardizer(yev, sy)

        metrics_fold = {}
        for tag, x_map in (
            ("n1", n1_by_role),
            ("eeg", eeg_by_role),
            ("both", {r: np.concatenate((n1_by_role[r], eeg_by_role[r]), axis=1) for r in ROLES}),
        ):
            if tune_alpha:
                # Nested inner LOSO on trs
                best_a, best_mse = ALPHA_GRID[-1], float("inf")
                for a in ALPHA_GRID:
                    f_mses = []
                    for va in trs:
                        itr = tuple(r for r in trs if r != va)
                        ixtr = np.concatenate([x_map[r] for r in itr], axis=0)
                        iytr = np.concatenate([roi_by_role[r] for r in itr], axis=0)
                        isy = fit_standardizer(iytr)
                        iyt, iye = transform_standardizer(iytr, isy), transform_standardizer(roi_by_role[va], isy)
                        isx = fit_standardizer(ixtr)
                        ixt, ixe = transform_standardizer(ixtr, isx), transform_standardizer(x_map[va], isx)
                        iw = _ridge_coef_any_alpha(ixt, iyt, alpha=a)
                        f_mses.append(float(np.mean((ixe @ iw - iye) ** 2)))
                    mm = float(np.mean(f_mses))
                    if mm < best_mse - 1e-12:
                        best_mse, best_a = mm, a
                alpha = best_a
            else:
                alpha = 100.0

            xtr_raw = np.concatenate([x_map[t] for t in trs], axis=0)
            xev_raw = x_map[ev]
            sx = fit_standardizer(xtr_raw)
            xt, xe = transform_standardizer(xtr_raw, sx), transform_standardizer(xev_raw, sx)
            w = _ridge_coef_any_alpha(xt, yt, alpha=alpha)
            pred = xe @ w
            mse = float(np.mean((pred - ye) ** 2))
            rs = []
            for j in range(ye.shape[1]):
                sp, se = np.std(pred[:, j]), np.std(ye[:, j])
                rs.append(float(np.corrcoef(pred[:, j], ye[:, j])[0, 1]) if sp > 1e-12 and se > 1e-12 else 0.0)
            metrics_fold[tag] = (float(np.mean(rs)), mse)
            res[f"{tag}_r"].append(metrics_fold[tag][0])
            res[f"{tag}_mse"].append(metrics_fold[tag][1])
        res["delta_r"].append(metrics_fold["both"][0] - metrics_fold["n1"][0])
        res["delta_mse"].append(metrics_fold["both"][1] - metrics_fold["n1"][1])
    return {k: _summarize(v) for k, v in res.items()}


def permutation_null_retrieval(
    x_by_role: dict[str, np.ndarray],
    y_by_role: dict[str, np.ndarray],
    task_by_role: dict[str, np.ndarray],
    nuis_by_role: dict[str, np.ndarray] | None,
    *,
    train_roles_by_ev: dict[str, tuple[str, ...]],
    n_perm: int = 200,
    seed: int = 20261216,
    alpha: float = 1.0,
) -> dict[str, float]:
    """Within-subject, within-task permutation null control for LOSO retrieval."""
    rng = np.random.default_rng(seed)
    null_mrrs = []
    for _ in range(n_perm):
        y_perm = {}
        n_perm_d = {} if nuis_by_role is not None else None
        for r in ROLES:
            yt = task_by_role[r]
            idx = np.arange(len(yt))
            perm_idx = idx.copy()
            for cond in (0, 1):
                c_idx = idx[yt == cond]
                perm_idx[c_idx] = rng.permutation(c_idx)
            y_perm[r] = y_by_role[r][perm_idx]
            if n_perm_d is not None and nuis_by_role is not None:
                n_perm_d[r] = nuis_by_role[r][perm_idx]
        mrrs = []
        for ev in ROLES:
            trs = train_roles_by_ev[ev]
            xtr = np.concatenate([x_by_role[t] for t in trs], axis=0)
            ytr = np.concatenate([y_perm[t] for t in trs], axis=0)
            xev, yev = x_by_role[ev], y_perm[ev]
            if n_perm_d is not None:
                ntr = np.concatenate([n_perm_d[t] for t in trs], axis=0)
                ytr, yev = residualize_train_fit(ytr, ntr, yev, n_perm_d[ev], alpha=1.0)
            s_xy, s_yx = ridge_scores_alpha(xtr, ytr, xev, yev, alpha=alpha)
            mrrs.append(float(score_directions(s_xy, s_yx)["bidirectional_mrr"]))
        null_mrrs.append(float(np.mean(mrrs)))
    arr = np.asarray(null_mrrs, dtype=np.float64)
    return {"n_perm": n_perm, "mean": float(np.mean(arr)), "sd": float(np.std(arr, ddof=1)), "p95": float(np.percentile(arr, 95))}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/ds006040-mm5bo"),
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    derived = args.data_root / "derived"
    cpu_p = derived / "mm5c_cpu_features_private.npz"
    gpu_p = derived / "mm5c_gpu_native_tokens_private.npz"
    roi_p = derived / "mm5cr_roi_psc_detrended_v1_private.npz"

    cpu_npz = np.load(cpu_p, allow_pickle=False)
    gpu_npz = np.load(gpu_p, allow_pickle=False)
    roi_npz = np.load(roi_p, allow_pickle=False)
    assert str(roi_npz["cache_version"].item()) == MM5CR_ROI_CACHE_VERSION
    assert str(roi_npz["cpu_npz_sha256"].item()) == sha256_file(cpu_p)

    y_task, run_id, n1_tech = {}, {}, {}
    eeg_reps: dict[str, dict[str, np.ndarray]] = {
        k: {} for k in ("EEG_bp_cov", "CB_pre_enc_global", "CB_pre_enc_bins16", "CB_pre_enc_eeg_hrf", "CB_rand_enc_global", "CB_rand_enc_bins16")
    }
    fmri_reps: dict[str, dict[str, np.ndarray]] = {
        k: {} for k in ("ROI_raw", "ROI_clean", "SwiFT_pre_global", "SwiFT_pre_bins16", "SwiFT_rand_global", "SwiFT_rand_bins16")
    }

    for r in ROLES:
        p = r.replace("-", "_")
        y_task[r] = np.asarray(cpu_npz[f"{p}_y_task"], dtype=np.int64)
        run_id[r] = np.asarray(cpu_npz[f"{p}_run_id"], dtype=np.int64)
        n1_tech[r] = np.concatenate((cpu_npz[f"{p}_motion_nuisance"], cpu_npz[f"{p}_ecg_nuisance"]), axis=1).astype(np.float64)
        eeg_reps["EEG_bp_cov"][r] = np.asarray(cpu_npz[f"{p}_log_band_power_plus_covariance"], dtype=np.float64)
        cb_pre = gpu_npz[f"{p}_cb_pretrained_enc_tokens"]
        cb_rand = gpu_npz[f"{p}_cb_random_enc_tokens"]
        eeg_reps["CB_pre_enc_global"][r] = cbramod_temporal_readout(cb_pre, "global_avg")
        eeg_reps["CB_pre_enc_bins16"][r] = cbramod_temporal_readout(cb_pre, "ordered_bins")
        eeg_reps["CB_pre_enc_eeg_hrf"][r] = cbramod_eeg_hrf_readout(cb_pre)
        eeg_reps["CB_rand_enc_global"][r] = cbramod_temporal_readout(cb_rand, "global_avg")
        eeg_reps["CB_rand_enc_bins16"][r] = cbramod_temporal_readout(cb_rand, "ordered_bins")

        fmri_reps["ROI_raw"][r] = np.asarray(cpu_npz[f"{p}_roi_common_lag0"], dtype=np.float64)
        fmri_reps["ROI_clean"][r] = np.asarray(roi_npz[f"{p}_roi_psc_detrended"], dtype=np.float64)
        sw_pre = gpu_npz[f"{p}_swift_pretrained_tokens"]
        sw_rand = gpu_npz[f"{p}_swift_random_tokens"]
        fmri_reps["SwiFT_pre_global"][r] = swift_temporal_readout(sw_pre, "global_avg", tr_s=2.0)
        fmri_reps["SwiFT_pre_bins16"][r] = swift_temporal_readout(sw_pre, "ordered_bins", tr_s=2.0)
        fmri_reps["SwiFT_rand_global"][r] = swift_temporal_readout(sw_rand, "global_avg", tr_s=2.0)
        fmri_reps["SwiFT_rand_bins16"][r] = swift_temporal_readout(sw_rand, "ordered_bins", tr_s=2.0)

    full_loso = {ev: tuple(r for r in ROLES if r != ev) for ev in ROLES}

    # C1 Task Observability: compare ROI_raw vs ROI_clean + capacity-matched bins32 vs global32
    c1_results = {
        "ROI_raw": _eval_c1_cls(fmri_reps["ROI_raw"], y_task, run_id, pca_dim=None),
        "ROI_clean": _eval_c1_cls(fmri_reps["ROI_clean"], y_task, run_id, pca_dim=None),
        "EEG_bp_cov": _eval_c1_cls(eeg_reps["EEG_bp_cov"], y_task, run_id, pca_dim=None),
        "CB_pre_enc_global_pca32": _eval_c1_cls(eeg_reps["CB_pre_enc_global"], y_task, run_id, pca_dim=32),
        "CB_pre_enc_bins_pca32": _eval_c1_cls(eeg_reps["CB_pre_enc_bins16"], y_task, run_id, pca_dim=32),
        "SwiFT_pre_global_pca32": _eval_c1_cls(fmri_reps["SwiFT_pre_global"], y_task, run_id, pca_dim=32),
        "SwiFT_pre_bins_pca32": _eval_c1_cls(fmri_reps["SwiFT_pre_bins16"], y_task, run_id, pca_dim=32),
    }

    # C2 Continuous ROI prediction: R0 (raw ROI, alpha=100) vs R1 (clean ROI, alpha=100) vs R6 (clean ROI, nested alpha)
    c2_roi_pred = {
        "R0_raw_alpha100": eval_roi_prediction_ablation(eeg_reps["EEG_bp_cov"], n1_tech, fmri_reps["ROI_raw"], tune_alpha=False),
        "R1_clean_alpha100": eval_roi_prediction_ablation(eeg_reps["EEG_bp_cov"], n1_tech, fmri_reps["ROI_clean"], tune_alpha=False),
        "R6_clean_nested_alpha": eval_roi_prediction_ablation(eeg_reps["EEG_bp_cov"], n1_tech, fmri_reps["ROI_clean"], tune_alpha=True),
        "R6_cb_enc_clean_nested": eval_roi_prediction_ablation(eeg_reps["CB_pre_enc_global"], n1_tech, fmri_reps["ROI_clean"], tune_alpha=True),
    }

    # C2/C3 Retrieval Ablations R0..R6
    ablations: dict[str, Any] = {}
    ablation_specs = (
        ("R0_hist", "EEG_bp_cov", "ROI_raw", None, "ridge", "hist", False, None),
        ("R0_hist_rrr4", "EEG_bp_cov", "ROI_raw", None, "rrr4", "hist", False, None),
        ("R1_clean_roi", "EEG_bp_cov", "ROI_clean", None, "ridge", "exact", False, None),
        ("R1_clean_roi_n1", "EEG_bp_cov", "ROI_clean", None, "ridge", "exact", False, n1_tech),
        ("R2_exact_rrr4", "EEG_bp_cov", "ROI_raw", None, "rrr4", "exact", False, None),
        ("R3_tuned_ridge", "EEG_bp_cov", "ROI_raw", None, "ridge", "exact", True, None),
        ("R4_cap32_global_cb_sw", "CB_pre_enc_global", "SwiFT_pre_global", 32, "ridge", "exact", True, None),
        ("R4_cap32_bins_cb_sw", "CB_pre_enc_bins16", "SwiFT_pre_bins16", 32, "ridge", "exact", True, None),
        ("R5_eeg_hrf_vs_swift", "CB_pre_enc_eeg_hrf", "SwiFT_pre_global", None, "ridge", "exact", True, None),
        ("R5_eeg_hrf_vs_roi_clean", "CB_pre_enc_eeg_hrf", "ROI_clean", None, "ridge", "exact", True, None),
        ("R6_comb_eeg_roi_ridge", "EEG_bp_cov", "ROI_clean", None, "ridge", "exact", True, n1_tech),
        ("R6_comb_eeg_roi_rrr4", "EEG_bp_cov", "ROI_clean", None, "rrr4", "exact", True, n1_tech),
        ("R6_comb_cb_roi_ridge", "CB_pre_enc_global", "ROI_clean", None, "ridge", "exact", True, n1_tech),
        ("R6_comb_cb_sw_ridge", "CB_pre_enc_global", "SwiFT_pre_global", None, "ridge", "exact", True, n1_tech),
        ("R6_comb_rand_sw_ridge", "CB_rand_enc_global", "SwiFT_rand_global", None, "ridge", "exact", True, n1_tech),
    )
    for name, en, fn, pdim, mth, rmode, t_a, nd in ablation_specs:
        res_p = eval_retrieval_ablation(
            eeg_reps[en], fmri_reps[fn], y_task, run_id,
            train_roles_by_ev=full_loso, nuis_by_role=nd, pca_dim=pdim, method=mth, rrr_mode=rmode, tune_alpha=t_a, subset_cond=None
        )
        res_g = eval_retrieval_ablation(
            eeg_reps[en], fmri_reps[fn], y_task, run_id,
            train_roles_by_ev=full_loso, nuis_by_role=nd, pca_dim=pdim, method=mth, rrr_mode=rmode, tune_alpha=t_a, subset_cond=0
        )
        ablations[name] = {"pooled_36": res_p, "grad_18": res_g}
        print(f"[MM-5C-R] {name:26s}: pooled36_MRR={res_p['mrr']['mean']:.4f} (ch={res_p['chance_mrr']:.4f}), grad18_MRR={res_g['mrr']['mean']:.4f} (ch={res_g['chance_mrr']:.4f})", flush=True)

    # C4 Paired-calibration budget curves under R6 (EEG_bp_cov -> ROI_clean, N1_y_only, nested/run-based alpha)
    c4_r6 = []
    for pname, en, fn in (
        ("EEG_bp_cov__ROI_clean", "EEG_bp_cov", "ROI_clean"),
        ("CB_pre_enc_global__ROI_clean", "CB_pre_enc_global", "ROI_clean"),
        ("CB_pre_enc_global__SwiFT_pre_global", "CB_pre_enc_global", "SwiFT_pre_global"),
    ):
        for b in (1, 2, 4, 7):
            orders = (0,) if b == 7 else (0, 1)
            om_p = []
            for oi in orders:
                tr_map = {ev: tuple(([r for r in ROLES if r != ev][oi:] + [r for r in ROLES if r != ev][:oi])[:b]) for ev in ROLES}
                rp = eval_retrieval_ablation(
                    eeg_reps[en], fmri_reps[fn], y_task, run_id,
                    train_roles_by_ev=tr_map, nuis_by_role=n1_tech, method="ridge", tune_alpha=True, subset_cond=None
                )
                om_p.append(rp["mrr"]["mean"])
            c4_r6.append({"pair": pname, "budget_subjects": b, "pooled_36_mrr_mean": float(np.mean(om_p))})

    # Valid permutation null control (200 task-preserving within-subject permutations)
    perm_null = permutation_null_retrieval(
        eeg_reps["EEG_bp_cov"], fmri_reps["ROI_clean"], y_task, n1_tech,
        train_roles_by_ev=full_loso, n_perm=200, alpha=100.0
    )

    # Independent replay of decisive R0_hist and R6_comb_eeg_roi_ridge rows
    replay_max_diff = 0.0
    for rname, en, fn, nd in (
        ("R0_hist", "EEG_bp_cov", "ROI_raw", None),
        ("R6_comb_eeg_roi_ridge", "EEG_bp_cov", "ROI_clean", n1_tech),
    ):
        saved = ablations[rname]["pooled_36"]
        re_mrrs = []
        for idx_ev, ev in enumerate(ROLES):
            trs = full_loso[ev]
            xtr = np.concatenate([eeg_reps[en][t] for t in trs], axis=0)
            ytr = np.concatenate([fmri_reps[fn][t] for t in trs], axis=0)
            xev, yev = eeg_reps[en][ev], fmri_reps[fn][ev]
            if nd is not None:
                ntr = np.concatenate([nd[t] for t in trs], axis=0)
                ytr, yev = residualize_train_fit(ytr, ntr, yev, nd[ev], alpha=1.0)
            alpha = saved["alphas_used"][idx_ev]
            sxy, syx = ridge_scores_alpha(xtr, ytr, xev, yev, alpha=alpha)
            mrr = float(score_directions(sxy, syx)["bidirectional_mrr"])
            replay_max_diff = max(replay_max_diff, abs(mrr - saved["mrr"]["per_subject"][idx_ev]))
            re_mrrs.append(mrr)
        replay_max_diff = max(replay_max_diff, abs(float(np.mean(re_mrrs)) - saved["mrr"]["mean"]))
    assert replay_max_diff < 1e-12, replay_max_diff

    out = {
        "provenance": {
            "cpu_npz_sha256": sha256_file(cpu_p),
            "gpu_npz_sha256": sha256_file(gpu_p),
            "roi_clean_npz_sha256": sha256_file(roi_p),
            "raw_parity_max_diff": float(roi_npz["raw_parity_max_diff"]),
        },
        "c1_task_observability": c1_results,
        "c2_roi_prediction": c2_roi_pred,
        "c2_c3_ablations": ablations,
        "c4_calibration_r6": c4_r6,
        "perm_null_200": perm_null,
        "replay_max_diff": replay_max_diff,
        "elapsed_sec": float(time.perf_counter() - t0),
    }
    out_p = derived / "mm5cr_results_private.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"[MM-5C-R] Done in {out['elapsed_sec']:.1f}s, replay_max_diff={replay_max_diff:.3e}, saved to {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
