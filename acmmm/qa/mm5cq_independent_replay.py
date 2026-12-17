"""Genuinely independent NumPy replay for MM-5C-Q (zero imports from original evaluation/alignment/ranking modules)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


ROLES = ("sub-001", "sub-002", "sub-004", "sub-005", "sub-006", "sub-007", "sub-008", "sub-009")
ALPHA_GRID = (1.0, 10.0, 100.0, 1000.0, 10000.0)


def _std_fit_apply(x_tr: np.ndarray, x_ev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = x_tr.mean(axis=0)
    sd = x_tr.std(axis=0, ddof=0)
    keep = sd > 0.0
    return (x_tr[:, keep] - mu[keep]) / sd[keep], (x_ev[:, keep] - mu[keep]) / sd[keep]


def _resid_y_only(
    y_tr: np.ndarray,
    n_tr: np.ndarray,
    y_ev: np.ndarray,
    n_ev: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    zm = n_tr.mean(axis=0, keepdims=True)
    zs = np.where(n_tr.std(axis=0, keepdims=True) > 0.0, n_tr.std(axis=0, keepdims=True), 1.0)
    zn_tr = (n_tr - zm) / zs
    zn_ev = (n_ev - zm) / zs
    ym = y_tr.mean(axis=0, keepdims=True)
    yc_tr = y_tr - ym
    yc_ev = y_ev - ym
    d = zn_tr.shape[1]
    coef = np.linalg.solve(zn_tr.T @ zn_tr + np.eye(d), zn_tr.T @ yc_tr)
    return (yc_tr - zn_tr @ coef) + ym, (yc_ev - zn_ev @ coef) + ym


def _avg_rank_mrr(scores: np.ndarray) -> float:
    n = scores.shape[0]
    rrs = []
    for i in range(n):
        diag = scores[i, i]
        row = scores[i]
        gt = int(np.sum(row > diag))
        eq = int(np.sum(row == diag))
        rank = 1.0 + float(gt) + 0.5 * float(eq - 1)
        rrs.append(1.0 / rank)
    return float(np.mean(rrs))


def _ridge_cos(x_tr_r: np.ndarray, y_tr_r: np.ndarray, x_ev_r: np.ndarray, y_ev_r: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, float, float]:
    xt, xe = _std_fit_apply(x_tr_r, x_ev_r)
    yt, ye = _std_fit_apply(y_tr_r, y_ev_r)
    n_tr = xt.shape[0]
    if n_tr < xt.shape[1]:
        bxy = xt.T @ np.linalg.solve(xt @ xt.T + alpha * np.eye(n_tr), yt)
    else:
        bxy = np.linalg.solve(xt.T @ xt + alpha * np.eye(xt.shape[1]), xt.T @ yt)
    if n_tr < yt.shape[1]:
        byx = yt.T @ np.linalg.solve(yt @ yt.T + alpha * np.eye(n_tr), xt)
    else:
        byx = np.linalg.solve(yt.T @ yt + alpha * np.eye(yt.shape[1]), yt.T @ xt)

    px, py = xe @ bxy, ye
    qx, qy = ye @ byx, xe
    sxy = (px @ py.T) / np.linalg.norm(px, axis=1, keepdims=True) / np.linalg.norm(py, axis=1, keepdims=True).T
    syx = (qx @ qy.T) / np.linalg.norm(qx, axis=1, keepdims=True) / np.linalg.norm(qy, axis=1, keepdims=True).T
    return sxy, syx, _avg_rank_mrr(sxy), _avg_rank_mrr(syx)


def _select_alpha(x_l: list[np.ndarray], y_l: list[np.ndarray], n_l: list[np.ndarray] | None) -> float:
    splits = []
    for i in range(len(x_l)):
        x_tr = np.concatenate([x_l[j] for j in range(len(x_l)) if j != i], axis=0)
        y_tr = np.concatenate([y_l[j] for j in range(len(y_l)) if j != i], axis=0)
        x_va, y_va = x_l[i], y_l[i]
        if n_l is not None:
            n_tr = np.concatenate([n_l[j] for j in range(len(n_l)) if j != i], axis=0)
            y_tr, y_va = _resid_y_only(y_tr, n_tr, y_va, n_l[i])
        splits.append((x_tr, y_tr, x_va, y_va))

    best_a = ALPHA_GRID[-1]
    best_m = -1.0
    for a in ALPHA_GRID:
        vals = []
        for x_tr, y_tr, x_va, y_va in splits:
            _, _, m1, m2 = _ridge_cos(x_tr, y_tr, x_va, y_va, a)
            vals.append(0.5 * (m1 + m2))
        mm = float(np.mean(vals))
        if mm > best_m + 1e-12 or (abs(mm - best_m) <= 1e-12 and a > best_a):
            best_m, best_a = mm, a
    return best_a


def replay_mm5cq(data_root: Path) -> float:
    """Replay all 24 MM-5C-Q rows and score matrices from raw caches; return max_abs_diff."""
    derived = data_root / "derived"
    cpu = np.load(derived / "mm5c_cpu_features_private.npz", allow_pickle=False)
    gpu = np.load(derived / "mm5c_gpu_native_tokens_private.npz", allow_pickle=False)
    roi = np.load(derived / "mm5cr_roi_psc_detrended_v1_private.npz", allow_pickle=False)
    saved = json.loads((derived / "mm5cq_results_private.json").read_text())
    saved_scores = np.load(derived / "mm5cq_scores_private.npz", allow_pickle=False)

    max_diff = 0.0
    for cond_name, cond_val in (("GRAD", 0), ("IMGRAD", 1)):
        y_roi, n1_map = {}, {}
        preds = {k: {} for k in ("EEG_bp_cov", "CB_pre_enc", "CB_pre_proj", "CB_rand_enc", "N1_tech_25D", "Timing_2D")}
        for r in ROLES:
            p = r.replace("-", "_")
            mask = np.asarray(cpu[f"{p}_y_task"], dtype=np.int64) == cond_val
            rid = np.asarray(cpu[f"{p}_run_id"], dtype=np.int64)[mask]
            wpos = np.asarray(cpu[f"{p}_within_run_pos"], dtype=np.float64)[mask]
            y_roi[r] = np.asarray(roi[f"{p}_roi_psc_detrended"], dtype=np.float64)[mask]
            n1 = np.concatenate((cpu[f"{p}_motion_nuisance"], cpu[f"{p}_ecg_nuisance"]), axis=1).astype(np.float64)[mask]
            n1_map[r] = n1
            preds["EEG_bp_cov"][r] = np.asarray(cpu[f"{p}_log_band_power_plus_covariance"], dtype=np.float64)[mask]
            preds["CB_pre_enc"][r] = np.asarray(gpu[f"{p}_cb_pretrained_enc_tokens"], dtype=np.float64)[mask].mean(axis=(1, 2))
            preds["CB_pre_proj"][r] = np.asarray(gpu[f"{p}_cb_pretrained_proj_tokens"], dtype=np.float64)[mask].mean(axis=(1, 2))
            preds["CB_rand_enc"][r] = np.asarray(gpu[f"{p}_cb_random_enc_tokens"], dtype=np.float64)[mask].mean(axis=(1, 2))
            preds["N1_tech_25D"][r] = n1
            preds["Timing_2D"][r] = np.column_stack([rid.astype(np.float64), wpos])

        for nuis_lbl, nd in (("N0", None), ("N1_y_only", n1_map)):
            for pname, pmap in preds.items():
                row_saved = saved["conditions"][cond_name]["models"][nuis_lbl][pname]
                m_bi, m_xy, m_yx = [], [], []
                for idx_ev, ev in enumerate(ROLES):
                    trs = [r for r in ROLES if r != ev]
                    x_l = [pmap[t] for t in trs]
                    y_l = [y_roi[t] for t in trs]
                    n_l = [nd[t] for t in trs] if nd is not None else None
                    alpha = _select_alpha(x_l, y_l, n_l)
                    assert alpha == row_saved["alphas_used"][idx_ev], (cond_name, nuis_lbl, pname, ev, alpha, row_saved["alphas_used"][idx_ev])
                    xtr, ytr = np.concatenate(x_l, axis=0), np.concatenate(y_l, axis=0)
                    xev, yev = pmap[ev], y_roi[ev]
                    if nd is not None and n_l is not None:
                        ytr, yev = _resid_y_only(ytr, np.concatenate(n_l, axis=0), yev, nd[ev])
                    sxy, syx, rxy, ryx = _ridge_cos(xtr, ytr, xev, yev, alpha)
                    max_diff = max(
                        max_diff,
                        float(np.max(np.abs(sxy - saved_scores[f"{cond_name}__{nuis_lbl}__{pname}__{ev}__xy"]))),
                        float(np.max(np.abs(syx - saved_scores[f"{cond_name}__{nuis_lbl}__{pname}__{ev}__yx"]))),
                        abs(rxy - row_saved["mrr_xy"]["per_subject"][idx_ev]),
                        abs(ryx - row_saved["mrr_yx"]["per_subject"][idx_ev]),
                        abs(0.5 * (rxy + ryx) - row_saved["mrr"]["per_subject"][idx_ev]),
                    )
                    m_bi.append(0.5 * (rxy + ryx))
                    m_xy.append(rxy)
                    m_yx.append(ryx)
                max_diff = max(
                    max_diff,
                    abs(float(np.mean(m_bi)) - row_saved["mrr"]["mean"]),
                    abs(float(np.mean(m_xy)) - row_saved["mrr_xy"]["mean"]),
                    abs(float(np.mean(m_yx)) - row_saved["mrr_yx"]["mean"]),
                )
    assert max_diff < 1e-11, max_diff
    return max_diff


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--data-root",
        type=Path,
        default=Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/ds006040-mm5bo"),
    )
    args = p.parse_args()
    diff = replay_mm5cq(args.data_root)
    print(f"MM5CQ_INDEPENDENT_REPLAY_PASS max_abs_diff={diff:.3e}")
