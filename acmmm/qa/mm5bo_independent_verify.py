"""Independent NumPy numerical replay for MM-5B-O classification and retrieval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


ROLES = ("sub-001", "sub-002")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-cache", required=True, type=Path)
    parser.add_argument("--eval-json", required=True, type=Path)
    args = parser.parse_args()

    cpu_npz = np.load(args.cpu_cache, allow_pickle=False)
    data = json.loads(args.eval_json.read_text())

    checks = 0
    max_err = 0.0

    # Replay 1: EEG_bp_cov GRAD vs IMGRAD LOSO balanced accuracy
    row_cls = [r for r in data["task_classification"] if r["representation"] == "EEG_bp_cov"][0]
    baccs = []
    for ev in ROLES:
        tr = [r for r in ROLES if r != ev][0]
        pt, pe = tr.replace("-", "_"), ev.replace("-", "_")
        xtr = np.asarray(cpu_npz[f"{pt}_log_band_power_plus_covariance"], dtype=np.float64)
        xev = np.asarray(cpu_npz[f"{pe}_log_band_power_plus_covariance"], dtype=np.float64)
        ytr = np.asarray(cpu_npz[f"{pt}_y_task"], dtype=np.int64)
        yev = np.asarray(cpu_npz[f"{pe}_y_task"], dtype=np.int64)
        xm, xs = xtr.mean(0), np.where(xtr.std(0) > 1e-12, xtr.std(0), 1.0)
        xt, xe = (xtr - xm) / xs, (xev - xm) / xs
        w = np.linalg.solve(xt.T @ xt + 100.0 * np.eye(xt.shape[1]), xt.T @ (ytr * 2.0 - 1.0))
        pred = ((xe @ w) >= 0.0).astype(np.int64)
        baccs.append(0.5 * (float(np.mean(pred[yev == 0] == 0)) + float(np.mean(pred[yev == 1] == 1))))
    max_err = max(max_err, abs(float(np.mean(baccs)) - row_cls["loso_bacc"]))
    checks += 1

    # Replay 2: EEG_bp_cov__ROI_common pooled_36 N0 LOSO MRR
    row_ret = [r for r in data["cross_modal_retrieval"] if r["pair"] == "EEG_bp_cov__ROI_common" and r["nuisance"] == "N0" and r["eval_set"] == "pooled_36"][0]
    mrrs = []
    for ev in ROLES:
        tr = [r for r in ROLES if r != ev][0]
        pt, pe = tr.replace("-", "_"), ev.replace("-", "_")
        xtr = np.asarray(cpu_npz[f"{pt}_log_band_power_plus_covariance"], dtype=np.float64)
        xev = np.asarray(cpu_npz[f"{pe}_log_band_power_plus_covariance"], dtype=np.float64)
        ytr = np.asarray(cpu_npz[f"{pt}_roi_common_lag0"], dtype=np.float64)
        yev = np.asarray(cpu_npz[f"{pe}_roi_common_lag0"], dtype=np.float64)
        xm, xs = xtr.mean(0), np.where(xtr.std(0) > 1e-12, xtr.std(0), 1.0)
        ym, ys = ytr.mean(0), np.where(ytr.std(0) > 1e-12, ytr.std(0), 1.0)
        xt, xe = (xtr - xm) / xs, (xev - xm) / xs
        yt, ye = (ytr - ym) / ys, (yev - ym) / ys
        bxy = np.linalg.solve(xt.T @ xt + np.eye(xt.shape[1]), xt.T @ yt)
        byx = np.linalg.solve(yt.T @ yt + np.eye(yt.shape[1]), yt.T @ xt)
        px, py = xe @ bxy, ye
        qx, qy = ye @ byx, xe
        sxy = (px @ py.T) / np.linalg.norm(px, axis=1, keepdims=True) / np.linalg.norm(py, axis=1, keepdims=True).T
        syx = (qx @ qy.T) / np.linalg.norm(qx, axis=1, keepdims=True) / np.linalg.norm(qy, axis=1, keepdims=True).T
        m1 = float(np.mean([1.0 / (1.0 + int(np.sum(sxy[i] > sxy[i, i]))) for i in range(sxy.shape[0])]))
        m2 = float(np.mean([1.0 / (1.0 + int(np.sum(syx[i] > syx[i, i]))) for i in range(syx.shape[0])]))
        mrrs.append(0.5 * (m1 + m2))
    max_err = max(max_err, abs(float(np.mean(mrrs)) - row_ret["loso_macro_mrr"]))
    checks += 1

    if max_err > 1e-11:
        raise RuntimeError(f"MM5BO independent replay failed: max_err={max_err}")
    print(f"MM5BO_INDEPENDENT_REPLAY_PASS: checks={checks}, max_abs_error={max_err:.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
