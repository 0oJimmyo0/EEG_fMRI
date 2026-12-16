"""Comprehensive independent NumPy numerical replay for MM-5C (Experiments C1-C4)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


ROLES = ("sub-001", "sub-002", "sub-004", "sub-005", "sub-006", "sub-007", "sub-008", "sub-009")


def _std_fit_apply(xtr: np.ndarray, xev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = xtr.mean(axis=0)
    s = np.where(xtr.std(axis=0) > 1e-12, xtr.std(axis=0), 1.0)
    return (xtr - m) / s, (xev - m) / s


def _bacc(yt: np.ndarray, yp: np.ndarray) -> float:
    return 0.5 * (float(np.mean(yp[yt == 0] == 0)) + float(np.mean(yp[yt == 1] == 1)))


def _ridge_cls(xtr: np.ndarray, ytr: np.ndarray, xev: np.ndarray, yev: np.ndarray, alpha: float = 100.0) -> float:
    xt, xe = _std_fit_apply(xtr, xev)
    w = np.linalg.solve(xt.T @ xt + alpha * np.eye(xt.shape[1]), xt.T @ (ytr * 2.0 - 1.0))
    return _bacc(yev, ((xe @ w) >= 0.0).astype(np.int64))


def _resid_y_only(ytr: np.ndarray, ntr: np.ndarray, yev: np.ndarray, nev: np.ndarray, alpha: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    nt, ne = _std_fit_apply(ntr, nev)
    ym = ytr.mean(axis=0)
    beta = np.linalg.solve(nt.T @ nt + alpha * np.eye(nt.shape[1]), nt.T @ (ytr - ym))
    return ytr - nt @ beta, yev - ne @ beta


def _ridge_mrr_map(xtr: np.ndarray, ytr: np.ndarray, xev: np.ndarray, yev: np.ndarray, y_task_ev: np.ndarray | None = None) -> tuple[float, float | None]:
    xt, xe = _std_fit_apply(xtr, xev)
    yt, ye = _std_fit_apply(ytr, yev)
    bxy = np.linalg.solve(xt.T @ xt + np.eye(xt.shape[1]), xt.T @ yt)
    byx = np.linalg.solve(yt.T @ yt + np.eye(yt.shape[1]), yt.T @ xt)
    px, py = xe @ bxy, ye
    qx, qy = ye @ byx, xe
    sxy = (px @ py.T) / np.linalg.norm(px, axis=1, keepdims=True) / np.linalg.norm(py, axis=1, keepdims=True).T
    syx = (qx @ qy.T) / np.linalg.norm(qx, axis=1, keepdims=True) / np.linalg.norm(qy, axis=1, keepdims=True).T
    m1 = float(np.mean([1.0 / (1.0 + int(np.sum(sxy[i] > sxy[i, i]))) for i in range(sxy.shape[0])]))
    m2 = float(np.mean([1.0 / (1.0 + int(np.sum(syx[i] > syx[i, i]))) for i in range(syx.shape[0])]))
    mrr = 0.5 * (m1 + m2)
    if y_task_ev is None:
        return mrr, None
    rel = y_task_ev[:, None] == y_task_ev[None, :]
    def _map(sc: np.ndarray, rm: np.ndarray) -> float:
        aps = []
        for i in range(sc.shape[0]):
            order = np.argsort(-sc[i], kind="mergesort")
            hits = rm[i, order].astype(np.float64)
            aps.append(float(np.mean((np.cumsum(hits) / np.arange(1, len(hits) + 1))[hits > 0])))
        return float(np.mean(aps))
    return mrr, 0.5 * (_map(sxy, rel) + _map(syx, rel.T))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-cache", required=True, type=Path)
    parser.add_argument("--gpu-cache", required=True, type=Path)
    parser.add_argument("--eval-json", required=True, type=Path)
    args = parser.parse_args()

    cpu = np.load(args.cpu_cache, allow_pickle=False)
    gpu = np.load(args.gpu_cache, allow_pickle=False)
    data = json.loads(args.eval_json.read_text())

    checks = 0
    max_err = 0.0

    def _get_cls_x(name: str, r: str) -> np.ndarray:
        p = r.replace("-", "_")
        if name == "ROI_common":
            return np.asarray(cpu[f"{p}_roi_common_lag0"], dtype=np.float64)
        if name == "EEG_bp_cov":
            return np.asarray(cpu[f"{p}_log_band_power_plus_covariance"], dtype=np.float64)
        if name == "N1_tech_25D":
            return np.concatenate((cpu[f"{p}_motion_nuisance"], cpu[f"{p}_ecg_nuisance"]), axis=1).astype(np.float64)
        if name == "RunOrder_1D":
            return np.asarray(cpu[f"{p}_run_order"], dtype=np.float64)[:, None]
        if name == "CB_pre_proj_global":
            return np.asarray(gpu[f"{p}_cb_pretrained_proj_tokens"], dtype=np.float64).mean(axis=(1, 2))
        raise ValueError(name)

    # 1. C1 checks: P1 & P2 across 5 key representations (10 checks)
    for cname in ("ROI_common", "EEG_bp_cov", "CB_pre_proj_global", "N1_tech_25D", "RunOrder_1D"):
        row = [r for r in data["c1_task_classification"] if r["representation"] == cname][0]
        p1s, p2s = [], []
        for r in ROLES:
            p = r.replace("-", "_")
            x, y, rid = _get_cls_x(cname, r), np.asarray(cpu[f"{p}_y_task"], dtype=np.int64), np.asarray(cpu[f"{p}_run_id"], dtype=np.int64)
            m0, m1 = np.isin(rid, (0, 2)), np.isin(rid, (1, 3))
            p1s.append(0.5 * (_ridge_cls(x[m0], y[m0], x[m1], y[m1]) + _ridge_cls(x[m1], y[m1], x[m0], y[m0])))
        for ev in ROLES:
            trs = [r for r in ROLES if r != ev]
            xtr = np.concatenate([_get_cls_x(cname, t) for t in trs], axis=0)
            ytr = np.concatenate([np.asarray(cpu[f"{t.replace('-', '_')}_y_task"], dtype=np.int64) for t in trs], axis=0)
            xev = _get_cls_x(cname, ev)
            yev = np.asarray(cpu[f"{ev.replace('-', '_')}_y_task"], dtype=np.int64)
            p2s.append(_ridge_cls(xtr, ytr, xev, yev))
        max_err = max(max_err, abs(float(np.mean(p1s)) - row["p1_run_disjoint"]["mean"]))
        max_err = max(max_err, abs(float(np.mean(p2s)) - row["p2_loso"]["mean"]))
        checks += 2

    # 2. C2 retrieval checks: EEG_bp_cov__ROI_common N0 & N1_y_only, pooled_36 & GRAD_only_18 (4 checks)
    for nuis in ("N0", "N1_y_only"):
        for eset, cond in (("pooled_36", None), ("GRAD_only_18", 0)):
            row = [r for r in data["c2_c3_cross_modal_retrieval"] if r["pair"] == "EEG_bp_cov__ROI_common" and r["method"] == "ridge" and r["nuisance"] == nuis and r["eval_set"] == eset][0]
            mrrs, maps = [], []
            for ev in ROLES:
                trs = [r for r in ROLES if r != ev]
                xtr_l, ytr_l, ntr_l = [], [], []
                for t in trs:
                    pt = t.replace("-", "_")
                    yt_cls = np.asarray(cpu[f"{pt}_y_task"], dtype=np.int64)
                    mt = np.ones(yt_cls.shape[0], dtype=bool) if cond is None else (yt_cls == cond)
                    xtr_l.append(np.asarray(cpu[f"{pt}_log_band_power_plus_covariance"], dtype=np.float64)[mt])
                    ytr_l.append(np.asarray(cpu[f"{pt}_roi_common_lag0"], dtype=np.float64)[mt])
                    ntr_l.append(np.concatenate((cpu[f"{pt}_motion_nuisance"], cpu[f"{pt}_ecg_nuisance"]), axis=1).astype(np.float64)[mt])
                pe = ev.replace("-", "_")
                ye_cls = np.asarray(cpu[f"{pe}_y_task"], dtype=np.int64)
                me = np.ones(ye_cls.shape[0], dtype=bool) if cond is None else (ye_cls == cond)
                xev = np.asarray(cpu[f"{pe}_log_band_power_plus_covariance"], dtype=np.float64)[me]
                yev = np.asarray(cpu[f"{pe}_roi_common_lag0"], dtype=np.float64)[me]
                nev = np.concatenate((cpu[f"{pe}_motion_nuisance"], cpu[f"{pe}_ecg_nuisance"]), axis=1).astype(np.float64)[me]
                xtr, ytr, ntr = np.concatenate(xtr_l), np.concatenate(ytr_l), np.concatenate(ntr_l)
                if nuis == "N1_y_only":
                    ytr, yev = _resid_y_only(ytr, ntr, yev, nev, alpha=1.0)
                mrr, mp = _ridge_mrr_map(xtr, ytr, xev, yev, ye_cls[me] if cond is None else None)
                mrrs.append(mrr)
                if mp is not None:
                    maps.append(mp)
            max_err = max(max_err, abs(float(np.mean(mrrs)) - row["mrr"]["mean"]))
            if cond is None:
                max_err = max(max_err, abs(float(np.mean(maps)) - row["task_map"]["mean"]))
            checks += 1

    # 3. C4 budget check: B=1 order 0 & B=4 order 0 for EEG_bp_cov__ROI_common N1_y_only (2 checks)
    for b in (1, 4):
        row = [r for r in data["c4_calibration_budgets"] if r["pair"] == "EEG_bp_cov__ROI_common" and r["nuisance"] == "N1_y_only" and r["budget_subjects"] == b][0]
        mrrs = []
        for ev in ROLES:
            trs = [r for r in ROLES if r != ev][:b]
            xtr = np.concatenate([np.asarray(cpu[f"{t.replace('-', '_')}_log_band_power_plus_covariance"], dtype=np.float64) for t in trs])
            ytr = np.concatenate([np.asarray(cpu[f"{t.replace('-', '_')}_roi_common_lag0"], dtype=np.float64) for t in trs])
            ntr = np.concatenate([np.concatenate((cpu[f"{t.replace('-', '_')}_motion_nuisance"], cpu[f"{t.replace('-', '_')}_ecg_nuisance"]), axis=1).astype(np.float64) for t in trs])
            pe = ev.replace("-", "_")
            xev = np.asarray(cpu[f"{pe}_log_band_power_plus_covariance"], dtype=np.float64)
            yev = np.asarray(cpu[f"{pe}_roi_common_lag0"], dtype=np.float64)
            nev = np.concatenate((cpu[f"{pe}_motion_nuisance"], cpu[f"{pe}_ecg_nuisance"]), axis=1).astype(np.float64)
            ytr, yev = _resid_y_only(ytr, ntr, yev, nev, alpha=1.0)
            mrr, _ = _ridge_mrr_map(xtr, ytr, xev, yev)
            mrrs.append(mrr)
        max_err = max(max_err, abs(float(np.mean(mrrs)) - row["pooled_36_mrr_orders"][0]))
        checks += 1

    if max_err > 1e-10:
        raise RuntimeError(f"MM5C independent replay failed: max_err={max_err}")
    print(f"MM5C_INDEPENDENT_REPLAY_PASS: checks={checks}, max_abs_error={max_err:.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
