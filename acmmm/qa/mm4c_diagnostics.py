"""MM-4C CPU-only functional observability, multi-positive correspondence, and N1 verification."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from acmmm.qa.mm3a_alignment import (
    fit_standardizer,
    ridge_scores,
    transform_standardizer,
)
from acmmm.qa.mm3a_evaluation import require_disjoint_roles
from acmmm.qa.mm4a_diagnostics import residualize_train_fit
from acmmm.qa.mm4b_diagnostics import within_subject_blocked_splits


def continuous_target_ridge(
    train_x: np.ndarray,
    train_y: np.ndarray,
    eval_x: np.ndarray,
    eval_y: np.ndarray,
    *,
    alpha: float = 100.0,
) -> dict[str, float]:
    """Predict 1-D continuous target with train-only standardization and fixed ridge."""
    sx = fit_standardizer(train_x)
    x_tr = transform_standardizer(train_x, sx)
    x_ev = transform_standardizer(eval_x, sx)
    y_tr_raw = np.asarray(train_y, dtype=np.float64).reshape(-1)
    y_ev_raw = np.asarray(eval_y, dtype=np.float64).reshape(-1)
    ym = float(np.mean(y_tr_raw))
    ys = float(np.std(y_tr_raw, ddof=0))
    if ys <= 1e-12:
        ys = 1.0
    y_tr = (y_tr_raw - ym) / ys
    y_ev = (y_ev_raw - ym) / ys

    p = x_tr.shape[1]
    coef = np.linalg.solve(x_tr.T @ x_tr + float(alpha) * np.eye(p), x_tr.T @ y_tr)
    y_pred = x_ev @ coef

    yc = y_ev - np.mean(y_ev)
    pc = y_pred - np.mean(y_pred)
    denom = float(np.linalg.norm(yc) * np.linalg.norm(pc))
    r = float(np.dot(yc, pc) / denom) if denom > 0 else 0.0
    mse = float(np.mean((y_ev - y_pred) ** 2))
    return {"pearson_r": r, "std_mse": mse, "y_pred": y_pred, "y_ev": y_ev}


def evaluate_functional_observability(
    x_by_role: Mapping[str, np.ndarray],
    target_by_role: Mapping[str, np.ndarray],
    *,
    alpha: float = 100.0,
) -> dict[str, Any]:
    """Evaluate LOSO and within-subject blocked prediction of a 1-D continuous functional target."""
    roles = tuple(sorted(x_by_role))
    loso_r, loso_mse, loso_ex = [], [], []
    per_role_loso: dict[str, Any] = {}
    for ev in roles:
        tr_roles = tuple(r for r in roles if r != ev)
        require_disjoint_roles(tr_roles, (ev,))
        x_tr = np.concatenate([x_by_role[r] for r in tr_roles], axis=0)
        y_tr = np.concatenate([target_by_role[r] for r in tr_roles], axis=0)
        res = continuous_target_ridge(x_tr, y_tr, x_by_role[ev], target_by_role[ev], alpha=alpha)
        k = res["y_ev"].size
        shifts = []
        for sh in range(1, k):
            yr = np.roll(res["y_ev"], -sh)
            yc = yr - np.mean(yr)
            pc = res["y_pred"] - np.mean(res["y_pred"])
            den = float(np.linalg.norm(yc) * np.linalg.norm(pc))
            shifts.append(float(np.dot(yc, pc) / den) if den > 0 else 0.0)
        ex = sum(1 for v in shifts if res["pearson_r"] > v) / len(shifts)
        loso_r.append(res["pearson_r"])
        loso_mse.append(res["std_mse"])
        loso_ex.append(ex)
        per_role_loso[ev] = {"r": res["pearson_r"], "std_mse": res["std_mse"], "exceed_frac": ex}

    splits = within_subject_blocked_splits(44, purge_windows=2)
    win_r, win_mse = [], []
    for ev in roles:
        fr, fmse = [], []
        for tr_idx, _, ev_idx in splits:
            res = continuous_target_ridge(
                x_by_role[ev][tr_idx], target_by_role[ev][tr_idx], x_by_role[ev][ev_idx], target_by_role[ev][ev_idx], alpha=alpha
            )
            fr.append(res["pearson_r"])
            fmse.append(res["std_mse"])
        win_r.append(float(np.mean(fr)))
        win_mse.append(float(np.mean(fmse)))

    return {
        "loso_macro_r": float(np.mean(loso_r)),
        "loso_macro_mse": float(np.mean(loso_mse)),
        "loso_exceed_frac": float(np.mean(loso_ex)),
        "within_macro_r": float(np.mean(win_r)),
        "within_macro_mse": float(np.mean(win_mse)),
        "per_role_loso": per_role_loso,
    }


def multi_positive_map_and_pk(
    scores: np.ndarray,
    rel_matrix: np.ndarray,
    *,
    k_top: int = 5,
) -> tuple[float, float]:
    """Compute Mean Average Precision and Precision@k given [N, N] scores and boolean relevance."""
    n = scores.shape[0]
    aps, pks = [], []
    for i in range(n):
        order = np.argsort(-scores[i], kind="mergesort")
        rel_sorted = rel_matrix[i, order].astype(np.float64)
        n_pos = int(np.sum(rel_sorted))
        if n_pos == 0:
            continue
        cum_hits = np.cumsum(rel_sorted)
        ranks = np.arange(1, n + 1, dtype=np.float64)
        aps.append(float(np.sum((cum_hits / ranks) * rel_sorted) / n_pos))
        pks.append(float(np.mean(rel_sorted[:k_top])))
    return float(np.mean(aps)), float(np.mean(pks))


def build_affect_relevance(affect_2d: np.ndarray, *, frac: float = 0.25) -> np.ndarray:
    """Build multi-positive relevance [N, N] from closest frac of standardized 2-D affect."""
    z = np.asarray(affect_2d, dtype=np.float64)
    zm, zs = z.mean(0), np.where(z.std(0) > 1e-12, z.std(0), 1.0)
    zn = (z - zm) / zs
    dists = np.linalg.norm(zn[:, None, :] - zn[None, :, :], axis=-1)
    n = z.shape[0]
    m_pos = max(1, int(np.floor(frac * n)))
    rel = np.zeros((n, n), dtype=bool)
    for i in range(n):
        idx = np.argsort(dists[i], kind="mergesort")[:m_pos]
        rel[i, idx] = True
    return rel


def evaluate_functional_correspondence(
    x_by_role: Mapping[str, np.ndarray],
    y_by_role: Mapping[str, np.ndarray],
    affect_by_role: Mapping[str, np.ndarray],
    *,
    nuis_y_by_role: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Evaluate unsupervised Ridge(alpha=1.0) alignment via multi-positive affect mAP and P@5."""
    roles = tuple(sorted(x_by_role))
    maps, p5s, null_maps, null_p5s, chance_p5s = [], [], [], [], []
    for ev in roles:
        tr_roles = tuple(r for r in roles if r != ev)
        require_disjoint_roles(tr_roles, (ev,))
        tr_x = np.concatenate([x_by_role[r] for r in tr_roles], axis=0)
        tr_y = np.concatenate([y_by_role[r] for r in tr_roles], axis=0)
        ev_x = np.asarray(x_by_role[ev], dtype=np.float64)
        ev_y = np.asarray(y_by_role[ev], dtype=np.float64)
        if nuis_y_by_role is not None:
            tr_n = np.concatenate([nuis_y_by_role[r] for r in tr_roles], axis=0)
            ev_n = np.asarray(nuis_y_by_role[ev], dtype=np.float64)
            tr_y, ev_y = residualize_train_fit(tr_y, tr_n, ev_y, ev_n, alpha=1.0)
        s_xy, s_yx = ridge_scores(tr_x, tr_y, ev_x, ev_y)
        rel = build_affect_relevance(affect_by_role[ev], frac=0.25)
        m1, p1 = multi_positive_map_and_pk(s_xy, rel, k_top=5)
        m2, p2 = multi_positive_map_and_pk(s_yx, rel.T, k_top=5)
        maps.append(0.5 * (m1 + m2))
        p5s.append(0.5 * (p1 + p2))
        chance_p5s.append(float(np.mean(rel)))

        k = ev_x.shape[0]
        sh_m, sh_p = [], []
        for sh in range(1, k):
            r_sh = np.roll(rel, -sh, axis=1)
            sm1, sp1 = multi_positive_map_and_pk(s_xy, r_sh, k_top=5)
            sm2, sp2 = multi_positive_map_and_pk(s_yx, r_sh.T, k_top=5)
            sh_m.append(0.5 * (sm1 + sm2))
            sh_p.append(0.5 * (sp1 + sp2))
        null_maps.append(float(np.mean(sh_m)))
        null_p5s.append(float(np.mean(sh_p)))

    return {
        "macro_map": float(np.mean(maps)),
        "macro_null_map": float(np.mean(null_maps)),
        "macro_p5": float(np.mean(p5s)),
        "macro_null_p5": float(np.mean(null_p5s)),
        "chance_p5": float(np.mean(chance_p5s)),
    }


def block_aware_ridge_roi_prediction(
    train_nuis: np.ndarray,
    train_eeg: np.ndarray | None,
    train_y: np.ndarray,
    eval_nuis: np.ndarray,
    eval_eeg: np.ndarray | None,
    eval_y: np.ndarray,
    *,
    alpha_nuis: float,
    alpha_eeg: float,
) -> dict[str, float]:
    """Predict standardized 450-ROI targets with separate block regularization penalties."""
    sn = fit_standardizer(train_nuis)
    sy = fit_standardizer(train_y)
    n_tr = transform_standardizer(train_nuis, sn)
    n_ev = transform_standardizer(eval_nuis, sn)
    y_tr = transform_standardizer(train_y, sy)
    y_ev = transform_standardizer(eval_y, sy)

    if train_eeg is not None and eval_eeg is not None:
        se = fit_standardizer(train_eeg)
        e_tr = transform_standardizer(train_eeg, se)
        e_ev = transform_standardizer(eval_eeg, se)
        x_tr = np.concatenate((n_tr, e_tr), axis=1)
        x_ev = np.concatenate((n_ev, e_ev), axis=1)
        pen = np.concatenate((np.full(n_tr.shape[1], float(alpha_nuis)), np.full(e_tr.shape[1], float(alpha_eeg))))
    else:
        x_tr, x_ev = n_tr, n_ev
        pen = np.full(n_tr.shape[1], float(alpha_nuis))
    coef = np.linalg.solve(x_tr.T @ x_tr + np.diag(pen), x_tr.T @ y_tr)
    y_pred = x_ev @ coef

    rs, mses, r2s = [], [], []
    for j in range(y_ev.shape[1]):
        yt = y_ev[:, j]
        yp = y_pred[:, j]
        yc = yt - yt.mean()
        pc = yp - yp.mean()
        den = float(np.linalg.norm(yc) * np.linalg.norm(pc))
        rs.append(float(np.dot(yc, pc) / den) if den > 0 else 0.0)
        mses.append(float(np.mean((yt - yp) ** 2)))
        sst = float(np.sum(yc * yc))
        r2s.append(1.0 - float(np.sum((yt - yp) ** 2)) / sst if sst > 0 else 0.0)
    return {
        "mean_roi_r": float(np.mean(rs)),
        "median_roi_r": float(np.median(rs)),
        "mean_roi_mse": float(np.mean(mses)),
        "mean_roi_r2": float(np.mean(r2s)),
    }
