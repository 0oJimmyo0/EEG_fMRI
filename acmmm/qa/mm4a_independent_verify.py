"""Independent NumPy numerical replay for MM-4A Diagnostic A, B, and C outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import svd as sp_svd

from acmmm.qa.mm3a_readouts import pool_roi_windows
from acmmm.qa.mm4a_diagnostics import extract_motion_40s_features


ROLES = ("sub-01", "sub-02", "sub-04")


def _indep_cka(x: np.ndarray, y: np.ndarray) -> float:
    xc = x - x.mean(axis=0, keepdims=True)
    yc = y - y.mean(axis=0, keepdims=True)
    num = np.sum((xc.T @ yc) ** 2)
    den = np.linalg.norm(xc.T @ xc) * np.linalg.norm(yc.T @ yc)
    return float(num / den)


def _indep_mrr(scores: np.ndarray) -> float:
    n = scores.shape[0]
    rrs = []
    for i in range(n):
        v = scores[i, i]
        gt = int(np.sum(scores[i] > v))
        eq = int(np.sum(scores[i] == v))
        rrs.append(1.0 / (1.0 + gt + (eq - 1) / 2.0))
    return float(np.mean(rrs))


def _indep_loso(x_d: dict[str, np.ndarray], y_d: dict[str, np.ndarray], method: str) -> float:
    mrrs = []
    for ev in ROLES:
        tr = [r for r in ROLES if r != ev]
        x_tr = np.concatenate([x_d[r] for r in tr], axis=0)
        y_tr = np.concatenate([y_d[r] for r in tr], axis=0)
        x_ev, y_ev = x_d[ev], y_d[ev]
        xm, xs = x_tr.mean(0), x_tr.std(0, ddof=0)
        ym, ys = y_tr.mean(0), y_tr.std(0, ddof=0)
        kx, ky = xs > 0, ys > 0
        xt = (x_tr[:, kx] - xm[kx]) / xs[kx]
        yt = (y_tr[:, ky] - ym[ky]) / ys[ky]
        xe = (x_ev[:, kx] - xm[kx]) / xs[kx]
        ye = (y_ev[:, ky] - ym[ky]) / ys[ky]
        if method in ("ridge", "rrr4"):
            b_xy = xt.T @ np.linalg.solve(xt @ xt.T + np.eye(xt.shape[0]), yt)
            b_yx = yt.T @ np.linalg.solve(yt @ yt.T + np.eye(yt.shape[0]), xt)
            if method == "rrr4":
                u, s, vt = sp_svd(b_xy, full_matrices=False, lapack_driver="gesvd")
                b_xy = (u[:, :4] * s[:4]) @ vt[:4, :]
                u2, s2, vt2 = sp_svd(b_yx, full_matrices=False, lapack_driver="gesvd")
                b_yx = (u2[:, :4] * s2[:4]) @ vt2[:4, :]
            px, py = xe @ b_xy, ye
            qx, qy = ye @ b_yx, xe
        else:
            n = xt.shape[0]
            cx = (xt.T @ xt) / (n - 1)
            cy = (yt.T @ yt) / (n - 1)
            cxy = (xt.T @ yt) / (n - 1)
            vx, ux = np.linalg.eigh(cx + 0.1 * (np.trace(cx) / cx.shape[0]) * np.eye(cx.shape[0]))
            vy, uy = np.linalg.eigh(cy + 0.1 * (np.trace(cy) / cy.shape[0]) * np.eye(cy.shape[0]))
            wx = (ux / np.sqrt(vx)) @ ux.T
            wy = (uy / np.sqrt(vy)) @ uy.T
            u, _, vt = np.linalg.svd(wx @ cxy @ wy, full_matrices=False)
            rank = min(4, n - 1, xt.shape[1], yt.shape[1])
            px = xe @ (wx @ u[:, :rank])
            py = ye @ (wy @ vt[:rank, :].T)
            qx, qy = py, px
        s_xy = (px @ py.T) / np.linalg.norm(px, axis=1, keepdims=True) / np.linalg.norm(py, axis=1, keepdims=True).T
        s_yx = (qx @ qy.T) / np.linalg.norm(qx, axis=1, keepdims=True) / np.linalg.norm(qy, axis=1, keepdims=True).T
        mrrs.append(0.5 * (_indep_mrr(s_xy) + _indep_mrr(s_yx)))
    return float(np.mean(mrrs))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eeg-cache", required=True, type=Path)
    parser.add_argument("--gpu-cache", required=True, type=Path)
    parser.add_argument("--derived-root", required=True, type=Path)
    parser.add_argument("--diag-a", required=True, type=Path)
    parser.add_argument("--diag-bc", required=True, type=Path)
    args = parser.parse_args()

    eeg_npz = np.load(args.eeg_cache, allow_pickle=False)
    gpu_npz = np.load(args.gpu_cache, allow_pickle=False)
    starts = tuple(int(x) for x in eeg_npz["candidate_starts"].tolist())

    da = json.loads(args.diag_a.read_text())
    dbc = json.loads(args.diag_bc.read_text())

    roi_d = {}
    for lag, off in (("lag0", 0), ("lag4s", 2), ("lag6s", 3)):
        roi_d[lag] = {}
        for r in ROLES:
            rts = np.asarray(
                np.load(args.derived_root / r / f"{r}_roi450_private.npz", allow_pickle=False)["roi"],
                dtype=np.float64,
            )
            roi_d[lag][r] = pool_roi_windows(rts, [k + off for k in starts], frame_count=20).astype(np.float64)

    max_err = 0.0
    checks = 0

    # Verify all Diagnostic A geometry & retrieval cells
    for row in da["geometry"]:
        x = {r: eeg_npz[f"{r.replace('-', '_')}_{row['eeg_feature']}"].astype(np.float64) for r in ROLES}
        y = roi_d[row["lag"]]
        val = float(np.mean([_indep_cka(x[r], y[r]) for r in ROLES]))
        max_err = max(max_err, abs(val - row["macro_cka"]))
        checks += 1
    for row in da["retrieval"]:
        x = {r: eeg_npz[f"{r.replace('-', '_')}_{row['eeg_feature']}"].astype(np.float64) for r in ROLES}
        y = roi_d[row["lag"]]
        val = _indep_loso(x, y, row["method"])
        max_err = max(max_err, abs(val - row["macro_mrr"]))
        checks += 1

    # Verify all Diagnostic B+C geometry & retrieval cells
    key_map = {
        "Conv_bp_cov": "log_band_power_plus_covariance",
        "CB_pretrained_enc_centered": "cb_pretrained_enc_centered",
        "CB_pretrained_proj_centered": "cb_pretrained_proj_centered",
        "CB_random_enc_centered": "cb_random_enc_centered",
        "CB_random_proj_centered": "cb_random_proj_centered",
        "CB_pretrained_enc_two_context": "cb_pretrained_enc_two_context",
        "CB_pretrained_proj_two_context": "cb_pretrained_proj_two_context",
        "CB_random_enc_two_context": "cb_random_enc_two_context",
        "CB_random_proj_two_context": "cb_random_proj_two_context",
    }
    for row in dbc["geometry"]:
        src = eeg_npz if row["eeg_feature"] == "Conv_bp_cov" else gpu_npz
        x = {r: src[f"{r.replace('-', '_')}_{key_map[row['eeg_feature']]}"].astype(np.float64) for r in ROLES}
        if row["fmri_feature"] == "ROI-450":
            y = roi_d[row["lag"]]
        else:
            ftag = "pretrained" if "pretrained" in row["fmri_feature"] else "random"
            y = {r: gpu_npz[f"{r.replace('-', '_')}_swift_{ftag}_{row['lag']}"].astype(np.float64) for r in ROLES}
        val = float(np.mean([_indep_cka(x[r], y[r]) for r in ROLES]))
        max_err = max(max_err, abs(val - row["macro_cka"]))
        checks += 1
    for row in dbc["retrieval"]:
        src = eeg_npz if row["eeg_feature"] == "Conv_bp_cov" else gpu_npz
        x = {r: src[f"{r.replace('-', '_')}_{key_map[row['eeg_feature']]}"].astype(np.float64) for r in ROLES}
        if row["fmri_feature"] == "ROI-450":
            y = roi_d[row["lag"]]
        else:
            ftag = "pretrained" if "pretrained" in row["fmri_feature"] else "random"
            y = {r: gpu_npz[f"{r.replace('-', '_')}_swift_{ftag}_{row['lag']}"].astype(np.float64) for r in ROLES}
        val = _indep_loso(x, y, row["method"])
        max_err = max(max_err, abs(val - row["macro_mrr"]))
        checks += 1

    if max_err > 1e-11:
        raise RuntimeError(f"Independent replay exceeded tolerance: max_err={max_err}")
    print(f"INDEPENDENT_REPLAY_PASS: checks={checks}, max_abs_error={max_err:.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
