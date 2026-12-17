"""Genuinely independent NumPy replay for MM-5D prospective evaluation (zero imports from mm5d/mm5c/mm3a/mm4a)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


DEV_ROLES = ("sub-001", "sub-002", "sub-004", "sub-005", "sub-006", "sub-007", "sub-008", "sub-009")
QUAL_ROLES = ("sub-010", "sub-011", "sub-012", "sub-013", "sub-014", "sub-015", "sub-016", "sub-017")
RAND_SEEDS = (20261215, 20261216, 20261217)
STARTS = (5, 25, 45, 65, 85, 105, 125, 145, 165)
ALPHA_GRID = (1.0, 10.0, 100.0, 1000.0, 10000.0)


def _std_fit_apply(x_tr: np.ndarray, x_ev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = x_tr.mean(axis=0)
    sd = x_tr.std(axis=0, ddof=0)
    keep = sd > 0.0
    return (x_tr[:, keep] - mu[keep]) / sd[keep], (x_ev[:, keep] - mu[keep]) / sd[keep]


def _resid_y_only(y_tr: np.ndarray, n_tr: np.ndarray, y_ev: np.ndarray, n_ev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    zm = n_tr.mean(axis=0, keepdims=True)
    zs = np.where(n_tr.std(axis=0, keepdims=True) > 0.0, n_tr.std(axis=0, keepdims=True), 1.0)
    zn_tr, zn_ev = (n_tr - zm) / zs, (n_ev - zm) / zs
    ym = y_tr.mean(axis=0, keepdims=True)
    yc_tr, yc_ev = y_tr - ym, y_ev - ym
    coef = np.linalg.solve(zn_tr.T @ zn_tr + np.eye(zn_tr.shape[1]), zn_tr.T @ yc_tr)
    return (yc_tr - zn_tr @ coef) + ym, (yc_ev - zn_ev @ coef) + ym


def _avg_rank_mrr(scores: np.ndarray) -> float:
    rrs = []
    for i in range(scores.shape[0]):
        d = scores[i, i]
        row = scores[i]
        rrs.append(1.0 / (1.0 + float(np.sum(row > d)) + 0.5 * float(np.sum(row == d) - 1)))
    return float(np.mean(rrs))


def _ridge_cos_mrr(x_tr_r: np.ndarray, y_tr_r: np.ndarray, x_ev_r: np.ndarray, y_ev_r: np.ndarray, alpha: float) -> float:
    xt, xe = _std_fit_apply(x_tr_r, x_ev_r)
    yt, ye = _std_fit_apply(y_tr_r, y_ev_r)
    n_tr = xt.shape[0]
    bxy = xt.T @ np.linalg.solve(xt @ xt.T + alpha * np.eye(n_tr), yt) if n_tr < xt.shape[1] else np.linalg.solve(xt.T @ xt + alpha * np.eye(xt.shape[1]), xt.T @ yt)
    byx = yt.T @ np.linalg.solve(yt @ yt.T + alpha * np.eye(n_tr), xt) if n_tr < yt.shape[1] else np.linalg.solve(yt.T @ yt + alpha * np.eye(yt.shape[1]), yt.T @ xt)
    px, py = xe @ bxy, ye
    qx, qy = ye @ byx, xe
    sxy = (px @ py.T) / np.linalg.norm(px, axis=1, keepdims=True) / np.linalg.norm(py, axis=1, keepdims=True).T
    syx = (qx @ qy.T) / np.linalg.norm(qx, axis=1, keepdims=True) / np.linalg.norm(qy, axis=1, keepdims=True).T
    return 0.5 * (_avg_rank_mrr(sxy) + _avg_rank_mrr(syx))


def _select_alpha(x_l: list[np.ndarray], y_l: list[np.ndarray], n_l: list[np.ndarray] | None) -> float:
    splits = []
    for i in range(len(x_l)):
        x_tr = np.concatenate([x_l[j] for j in range(len(x_l)) if j != i], axis=0)
        y_tr = np.concatenate([y_l[j] for j in range(len(y_l)) if j != i], axis=0)
        x_va, y_va = x_l[i], y_l[i]
        if n_l is not None:
            y_tr, y_va = _resid_y_only(y_tr, np.concatenate([n_l[j] for j in range(len(n_l)) if j != i], axis=0), y_va, n_l[i])
        splits.append((x_tr, y_tr, x_va, y_va))
    best_a, best_m = ALPHA_GRID[-1], -1.0
    for a in ALPHA_GRID:
        mm = float(np.mean([_ridge_cos_mrr(x_tr, y_tr, x_va, y_va, a) for x_tr, y_tr, x_va, y_va in splits]))
        if mm > best_m + 1e-12 or (abs(mm - best_m) <= 1e-12 and a > best_a):
            best_m, best_a = mm, a
    return best_a


def replay_mm5d(data_root: Path) -> float:
    """Replay all MM-5D GRAD/IMGRAD prospective predictions and gate outcome."""
    derived = data_root / "derived"
    dev_cpu = np.load(derived / "mm5c_cpu_features_private.npz", allow_pickle=False)
    dev_gpu = np.load(derived / "mm5c_gpu_native_tokens_private.npz", allow_pickle=False)
    dev_roi = np.load(derived / "mm5cr_roi_psc_detrended_v1_private.npz", allow_pickle=False)
    qual_cpu = np.load(derived / "mm5d_qual_cpu_features_private.npz", allow_pickle=False)
    cb_tok = np.load(derived / "mm5d_cb_tokens_private.npz", allow_pickle=False)
    saved = json.loads((derived / "mm5d_results_private.json").read_text())

    def _load(roles, cpu_src, roi_src, is_dev):
        d = {}
        for r in roles:
            p = r.replace("-", "_")
            yt = np.asarray(cpu_src[f"{p}_y_task"], dtype=np.int64)
            rid = np.asarray(cpu_src[f"{p}_run_id"], dtype=np.int64)
            sidx = np.asarray(roi_src[f"{p}_kept_start_idx"], dtype=np.int64)
            nuis = np.concatenate((cpu_src[f"{p}_motion_nuisance"], cpu_src[f"{p}_ecg_nuisance"]), axis=1).astype(np.float64)
            sub_d = {
                "y_task": yt,
                "roi_clean": np.asarray(roi_src[f"{p}_roi_psc_detrended"], dtype=np.float64),
                "nuis": nuis,
                "N1_tech_25D": nuis,
                "Timing_2D": np.column_stack([(rid % 2).astype(np.float64), np.array([STARTS[i] * 2.0 for i in sidx], dtype=np.float64)]),
                "EEG_bp_cov": np.asarray(cpu_src[f"{p}_log_band_power_plus_covariance"], dtype=np.float64),
                "CB_pre_enc": np.asarray(dev_gpu[f"{p}_cb_pretrained_enc_tokens"] if is_dev else cb_tok[f"{p}_cb_pre_enc"], dtype=np.float64).mean(axis=(1, 2)),
                "CB_pre_proj": np.asarray(dev_gpu[f"{p}_cb_pretrained_proj_tokens"] if is_dev else cb_tok[f"{p}_cb_pre_proj"], dtype=np.float64).mean(axis=(1, 2)),
            }
            for s in RAND_SEEDS:
                sub_d[f"CB_rand_seed{s}"] = np.asarray(cb_tok[f"{p}_cb_rand_seed{s}"], dtype=np.float64).mean(axis=(1, 2))
            d[r] = sub_d
        return d

    dev_d = _load(DEV_ROLES, dev_cpu, dev_roi, True)
    qual_d = _load(QUAL_ROLES, qual_cpu, qual_cpu, False)

    max_diff = 0.0
    for cond_name, cond_val in (("GRAD", 0), ("IMGRAD", 1)):
        for nuis_lbl, use_n in (("N0", False), ("N1_y_only", True)):
            for pk, row_s in saved["conditions"][cond_name][nuis_lbl].items():
                x_l = [dev_d[r][pk][dev_d[r]["y_task"] == cond_val] for r in DEV_ROLES]
                y_l = [dev_d[r]["roi_clean"][dev_d[r]["y_task"] == cond_val] for r in DEV_ROLES]
                n_l = [dev_d[r]["nuis"][dev_d[r]["y_task"] == cond_val] for r in DEV_ROLES] if use_n else None
                alpha = _select_alpha(x_l, y_l, n_l)
                assert alpha == row_s["chosen_alpha"], (cond_name, nuis_lbl, pk, alpha, row_s["chosen_alpha"])
                x_tr, y_tr = np.concatenate(x_l, axis=0), np.concatenate(y_l, axis=0)
                n_tr = np.concatenate(n_l, axis=0) if n_l is not None else None
                mrrs = []
                for idx_q, qr in enumerate(QUAL_ROLES):
                    mq = qual_d[qr]["y_task"] == cond_val
                    x_ev, y_ev = qual_d[qr][pk][mq], qual_d[qr]["roi_clean"][mq]
                    if n_tr is not None:
                        yt_f, ye_f = _resid_y_only(y_tr, n_tr, y_ev, qual_d[qr]["nuis"][mq])
                    else:
                        yt_f, ye_f = y_tr, y_ev
                    mrr = _ridge_cos_mrr(x_tr, yt_f, x_ev, ye_f, alpha)
                    max_diff = max(max_diff, abs(mrr - row_s["per_subject"][idx_q]))
                    mrrs.append(mrr)
                max_diff = max(max_diff, abs(float(np.mean(mrrs)) - row_s["mrr_mean"]))
    assert max_diff < 1e-11, max_diff
    return max_diff


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, default=Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/ds006040-mm5bo"))
    args = p.parse_args()
    print(f"MM5D_INDEPENDENT_REPLAY_PASS max_abs_diff={replay_mm5d(args.data_root):.3e}")
