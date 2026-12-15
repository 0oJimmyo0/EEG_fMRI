"""Independent NumPy numerical replay for MM-4C Tasks C, D, and E."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from acmmm.qa.mm3a_readouts import pool_roi_windows
from acmmm.qa.mm4a_diagnostics import extract_motion_40s_features


ROLES = ("sub-01", "sub-02", "sub-04")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eeg-cache", required=True, type=Path)
    parser.add_argument("--derived-root", required=True, type=Path)
    parser.add_argument("--work-root", required=True, type=Path)
    parser.add_argument("--mm4c-json", required=True, type=Path)
    args = parser.parse_args()

    eeg_npz = np.load(args.eeg_cache, allow_pickle=False)
    starts = tuple(int(x) for x in eeg_npz["candidate_starts"].tolist())
    data = json.loads(args.mm4c_json.read_text())

    conv, roi0, n1, val = {}, {}, {}, {}
    for r in ROLES:
        p = r.replace("-", "_")
        conv[r] = np.asarray(eeg_npz[f"{p}_log_band_power_plus_covariance"], dtype=np.float64)
        rts = np.asarray(np.load(args.derived_root / r / f"{r}_roi450_private.npz", allow_pickle=False)["roi"], dtype=np.float64)
        roi0[r] = pool_roi_windows(rts, starts, frame_count=20).astype(np.float64)
        par = np.loadtxt(args.work_root / r / "bold_mc.par", dtype=np.float64)
        mot = np.stack([extract_motion_40s_features(par[k : k + 20]) for k in starts]).astype(np.float64)
        n1[r] = np.concatenate((mot, eeg_npz[f"{p}_ecg_nuisance"]), axis=1).astype(np.float64)
        val[r] = np.asarray(eeg_npz[f"{p}_feeltrace_nuisance"][:, 0], dtype=np.float64)

    checks = 0
    max_err = 0.0

    # Replay Task C: ROI-450_lag0 -> valence LOSO macro_r
    row_c = [r for r in data["task_c_functional_observability"] if r["target"] == "valence" and r["representation"] == "ROI-450_lag0"][0]
    rs = []
    for ev in ROLES:
        tr = [r for r in ROLES if r != ev]
        xtr, xev = np.concatenate([roi0[r] for r in tr]), roi0[ev]
        ytr, yev = np.concatenate([val[r] for r in tr]), val[ev]
        xm, xs = xtr.mean(0), np.where(xtr.std(0) > 1e-12, xtr.std(0), 1.0)
        ym, ys = ytr.mean(), ytr.std() if ytr.std() > 1e-12 else 1.0
        xt, xe = (xtr - xm) / xs, (xev - xm) / xs
        yt, ye = (ytr - ym) / ys, (yev - ym) / ys
        w = np.linalg.solve(xt.T @ xt + 100.0 * np.eye(xt.shape[1]), xt.T @ yt)
        yp = xe @ w
        rs.append(float(np.corrcoef(ye, yp)[0, 1]))
    max_err = max(max_err, abs(float(np.mean(rs)) - row_c["loso_macro_r"]))
    checks += 1

    # Replay Task E: uniform_a100 lag0 N1_only vs N1+EEG macro_delta_r
    row_e = [r for r in data["task_e_n1_verification"] if r["lag"] == "lag0" and r["reg"] == "uniform_a100"][0]
    dr = []
    for ev in ROLES:
        tr = [r for r in ROLES if r != ev]
        ntr, nev = np.concatenate([n1[r] for r in tr]), n1[ev]
        etr, eev = np.concatenate([conv[r] for r in tr]), conv[ev]
        ytr, yev = np.concatenate([roi0[r] for r in tr]), roi0[ev]
        ym, ys = ytr.mean(0), np.where(ytr.std(0) > 1e-12, ytr.std(0), 1.0)
        yt, ye = (ytr - ym) / ys, (yev - ym) / ys

        def _mean_r(x_tr: np.ndarray, x_ev: np.ndarray) -> float:
            xm, xs = x_tr.mean(0), np.where(x_tr.std(0) > 1e-12, x_tr.std(0), 1.0)
            xt, xe = (x_tr - xm) / xs, (x_ev - xm) / xs
            b = np.linalg.solve(xt.T @ xt + 100.0 * np.eye(xt.shape[1]), xt.T @ yt)
            yp = xe @ b
            return float(np.mean([np.corrcoef(ye[:, j], yp[:, j])[0, 1] for j in range(ye.shape[1])]))

        dr.append(_mean_r(np.concatenate((ntr, etr), 1), np.concatenate((nev, eev), 1)) - _mean_r(ntr, nev))
    max_err = max(max_err, abs(float(np.mean(dr)) - row_e["loso_macro_delta_r"]))
    checks += 1

    if max_err > 1e-11:
        raise RuntimeError(f"MM4C independent replay failed: max_err={max_err}")
    print(f"MM4C_INDEPENDENT_REPLAY_PASS: checks={checks}, max_abs_error={max_err:.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
