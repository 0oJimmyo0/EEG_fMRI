"""Independent NumPy numerical replay for MM-4B diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from acmmm.qa.mm3a_readouts import pool_roi_windows


ROLES = ("sub-01", "sub-02", "sub-04")


def _indep_resid(tr_t: np.ndarray, tr_n: np.ndarray, ev_t: np.ndarray, ev_n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    zm, zs = tr_n.mean(0, keepdims=True), np.where(tr_n.std(0, keepdims=True) > 0, tr_n.std(0, keepdims=True), 1.0)
    ztr, zev = (tr_n - zm) / zs, (ev_n - zm) / zs
    ym = tr_t.mean(0, keepdims=True)
    ytr, yev = tr_t - ym, ev_t - ym
    coef = np.linalg.solve(ztr.T @ ztr + np.eye(ztr.shape[1]), ztr.T @ ytr)
    return (ytr - ztr @ coef) + ym, (yev - zev @ coef) + ym


def _indep_ridge_mrr(tr_x: np.ndarray, tr_y: np.ndarray, ev_x: np.ndarray, ev_y: np.ndarray) -> float:
    xm, xs = tr_x.mean(0), np.where(tr_x.std(0) > 1e-12, tr_x.std(0), 1.0)
    ym, ys = tr_y.mean(0), np.where(tr_y.std(0) > 1e-12, tr_y.std(0), 1.0)
    xt, xe = (tr_x - xm) / xs, (ev_x - xm) / xs
    yt, ye = (tr_y - ym) / ys, (ev_y - ym) / ys
    b_xy = np.linalg.solve(xt.T @ xt + np.eye(xt.shape[1]), xt.T @ yt)
    b_yx = np.linalg.solve(yt.T @ yt + np.eye(yt.shape[1]), yt.T @ xt)
    px, py = xe @ b_xy, ye
    qx, qy = ye @ b_yx, xe
    s_xy = (px @ py.T) / np.linalg.norm(px, axis=1, keepdims=True) / np.linalg.norm(py, axis=1, keepdims=True).T
    s_yx = (qx @ qy.T) / np.linalg.norm(qx, axis=1, keepdims=True) / np.linalg.norm(qy, axis=1, keepdims=True).T

    def _mrr(mat: np.ndarray) -> float:
        return float(np.mean([1.0 / (1.0 + int(np.sum(mat[i] > mat[i, i]))) for i in range(mat.shape[0])]))

    return 0.5 * (_mrr(s_xy) + _mrr(s_yx))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eeg-cache", required=True, type=Path)
    parser.add_argument("--derived-root", required=True, type=Path)
    parser.add_argument("--work-root", required=True, type=Path)
    parser.add_argument("--mm4b-json", required=True, type=Path)
    args = parser.parse_args()

    eeg_npz = np.load(args.eeg_cache, allow_pickle=False)
    starts = tuple(int(x) for x in eeg_npz["candidate_starts"].tolist())
    data = json.loads(args.mm4b_json.read_text())

    conv, roi0, n3 = {}, {}, {}
    for r in ROLES:
        p = r.replace("-", "_")
        conv[r] = np.asarray(eeg_npz[f"{p}_log_band_power_plus_covariance"], dtype=np.float64)
        rts = np.asarray(np.load(args.derived_root / r / f"{r}_roi450_private.npz", allow_pickle=False)["roi"], dtype=np.float64)
        roi0[r] = pool_roi_windows(rts, starts, frame_count=20).astype(np.float64)
        par = np.loadtxt(args.work_root / r / "bold_mc.par", dtype=np.float64)
        mot = np.stack([
            np.concatenate((np.mean(np.abs(par[k:k+20]), 0), np.std(par[k:k+20], 0), np.mean(np.abs(np.diff(par[k:k+20], axis=0)), 0)))
            for k in starts
        ]).astype(np.float64)
        n3[r] = np.concatenate((mot, eeg_npz[f"{p}_ecg_nuisance"], eeg_npz[f"{p}_trial_timing"], eeg_npz[f"{p}_feeltrace_nuisance"]), axis=1).astype(np.float64)

    checks = 0
    max_err = 0.0
    # Replay Task B N3 y_only lag0 ridge
    target_b = [row for row in data["task_b_retrieval"] if row["nuisance"] == "N3_all" and row["residualize_mode"] == "y_only" and row["lag"] == "lag0" and row["method"] == "ridge"][0]
    mrrs = []
    for ev in ROLES:
        tr = [r for r in ROLES if r != ev]
        tx, ty, tn = np.concatenate([conv[r] for r in tr]), np.concatenate([roi0[r] for r in tr]), np.concatenate([n3[r] for r in tr])
        ty_r, ey_r = _indep_resid(ty, tn, roi0[ev], n3[ev])
        mrrs.append(_indep_ridge_mrr(tx, ty_r, conv[ev], ey_r))
    max_err = max(max_err, abs(float(np.mean(mrrs)) - target_b["macro_mrr"]))
    checks += 1

    # Replay Task C within_22 N0 Conv_bp_cov__ROI-450_lag0 ridge
    target_c = [row for row in data["task_c_within_vs_loso"] if row["pair"] == "Conv_bp_cov__ROI-450_lag0" and row["nuisance"] == "N0" and row["mode"] == "within_22" and row["method"] == "ridge"][0]
    splits = [(np.arange(0, 20), np.arange(22, 44)), (np.arange(24, 44), np.arange(0, 22))]
    w_mrrs = []
    for ev in ROLES:
        f_mrrs = [ _indep_ridge_mrr(conv[ev][tr_i], roi0[ev][tr_i], conv[ev][ev_i], roi0[ev][ev_i]) for tr_i, ev_i in splits ]
        w_mrrs.append(float(np.mean(f_mrrs)))
    max_err = max(max_err, abs(float(np.mean(w_mrrs)) - target_c["macro_mrr"]))
    checks += 1

    # Replay Task C loso_matched_22 N0 Conv_bp_cov__ROI-450_lag0 ridge
    target_cm = [row for row in data["task_c_within_vs_loso"] if row["pair"] == "Conv_bp_cov__ROI-450_lag0" and row["nuisance"] == "N0" and row["mode"] == "loso_matched_22" and row["method"] == "ridge"][0]
    even_10 = np.linspace(0, 43, 10, dtype=np.int64)
    lm_mrrs = []
    for ev in ROLES:
        tr = [r for r in ROLES if r != ev]
        tx = np.concatenate([conv[r][even_10] for r in tr])
        ty = np.concatenate([roi0[r][even_10] for r in tr])
        f_mrrs = [ _indep_ridge_mrr(tx, ty, conv[ev][ev_i], roi0[ev][ev_i]) for _, ev_i in splits ]
        lm_mrrs.append(float(np.mean(f_mrrs)))
    max_err = max(max_err, abs(float(np.mean(lm_mrrs)) - target_cm["macro_mrr"]))
    checks += 1

    if max_err > 1e-11:
        raise RuntimeError(f"MM4B independent replay failed: max_err={max_err}")
    print(f"MM4B_INDEPENDENT_REPLAY_PASS: checks={checks}, max_abs_error={max_err:.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
