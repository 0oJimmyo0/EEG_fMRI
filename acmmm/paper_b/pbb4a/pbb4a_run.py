#!/usr/bin/env python3
"""PB-B4A — Shared Predictive Subspace Feasibility (CPU-only, float64).

Strict scope: OpenPack v1.0.0 non-RGB only.
  - Visual source: U0101, U0102, U0104 (LOWO CV).
  - Unpaired IMU:  U0106 (IMU ONLY; visual files never opened or required).
  - Paired anchors: U0109, U0111 (two outer folds U0109->U0111 and U0111->U0109).
  - NO U02 evaluation, NO sealed workers, NO GPU.

References (source-driven-development):
  - scipy.optimize.linear_sum_assignment (SciPy 1.17.0, native np.inf forbidden edges):
    https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html
  - numpy.linalg.eigh (NumPy 2.4.2, float64 symmetric eigendecomposition):
    https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigh.html
  - numpy.linalg.svd (NumPy 2.4.2, float64 SVD):
    https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

THIS = os.path.dirname(os.path.abspath(__file__))
PRIV_EX = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb1/extracted"
PRIV_OUT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb4a"
MAN_DIR = os.path.join(PRIV_OUT, "manifests")
os.makedirs(MAN_DIR, exist_ok=True)

VISUAL_SRC_USERS = ["U0101", "U0102", "U0104"]
UNPAIRED_IMU_USER = "U0106"
ANCHOR_USERS = ["U0109", "U0111"]
ALLOWED_USERS = set(VISUAL_SRC_USERS + [UNPAIRED_IMU_USER] + ANCHOR_USERS)
SESSIONS_5 = ["S0100", "S0200", "S0300", "S0400", "S0500"]
ATR_IDS = ["atr01", "atr02", "atr03", "atr04"]
UB_IDX = [5, 6, 7, 8, 9, 10]
MIN_CONF = 0.1
MAX_GAP_MS = 500.0
MIN_SEP_MS = 6000
CIRC_MIN_MS = 30000
SEEDS = [42, 1027, 3407, 67, 666]
ALPHA_GRID = [1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6, "inf"]
CCA_C_GRID = [0.01, 0.1, 1.0, 10.0]
CCA_RANKS = [1, 2, 4, 8]
PAIR_CONTROLS = ["correct", "rand_wrong", "pose_wrong", "circ_shift"]
EIG_TOL = 1e-12


def _assert_allowed(u: str) -> None:
    if u not in ALLOWED_USERS:
        raise RuntimeError(f"Disallowed user access attempt: {u}")


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_arr(a: np.ndarray) -> str:
    return _sha256_bytes(np.ascontiguousarray(a).tobytes())


def _r(d):
    if isinstance(d, dict):
        return {k: _r(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [_r(x) for x in d]
    if isinstance(d, (np.floating, float)):
        v = float(d)
        if not np.isfinite(v):
            return None
        return v if (v != 0.0 and abs(v) < 1e-3) else round(v, 6)
    if isinstance(d, (np.integer,)):
        return int(d)
    if isinstance(d, (np.bool_,)):
        return bool(d)
    return d


# ============================================================
# Data loading (strictly reusing R2 causal window definitions)
# ============================================================
def _available_sessions(u: str, require_kpt: bool) -> list[str]:
    _assert_allowed(u)
    out = []
    for s in SESSIONS_5:
        ok = all(os.path.exists(os.path.join(PRIV_EX, u, "atr", a, f"{s}.csv")) for a in ATR_IDS)
        if require_kpt:
            kp = os.path.join(PRIV_EX, u, "kinect", "2d-kpt", "mmpose-hrnet-w48-posetrack18-384x288-posewarper-stage2", "single", f"{s}.json")
            ok = ok and os.path.exists(kp)
        if ok:
            out.append(s)
    return out


def _load_atr10(u: str, s: str):
    _assert_allowed(u)
    sens = {}
    for aid in ATR_IDS:
        p = os.path.join(PRIV_EX, u, "atr", aid, f"{s}.csv")
        ts_l, vl = [], []
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            r = csv.reader(f)
            next(r, None)
            for row in r:
                if len(row) < 11:
                    continue
                try:
                    ts_l.append(int(float(row[0])))
                    vl.append([float(row[j]) for j in range(1, 11)])
                except ValueError:
                    continue
        order = np.argsort(ts_l)
        sens[aid] = (np.asarray(ts_l, np.int64)[order], np.asarray(vl, np.float64)[order])
    return sens


def _load_kpt(u: str, s: str):
    _assert_allowed(u)
    if u == UNPAIRED_IMU_USER:
        raise RuntimeError("Forbidden: visual kpt access attempted on unpaired IMU user U0106")
    p = os.path.join(PRIV_EX, u, "kinect", "2d-kpt", "mmpose-hrnet-w48-posetrack18-384x288-posewarper-stage2", "single", f"{s}.json")
    anns = json.load(open(p))["annotations"]
    ts_l, kp_l, bb_l = [], [], []
    for a in anns:
        t = int(a["image_id"])
        kps = np.asarray(a["keypoints"], np.float64)
        bb = np.asarray(a["bbox"], np.float64)
        if kps.shape == (17, 3) and bb.shape == (4,) and bb[2] > 1.0 and bb[3] > 1.0:
            ts_l.append(t)
            kp_l.append(kps)
            bb_l.append(bb)
    order = np.argsort(ts_l)
    return (
        np.asarray([ts_l[i] for i in order], np.int64),
        np.asarray([kp_l[i] for i in order], np.float64),
        np.asarray([bb_l[i] for i in order], np.float64),
    )


def _sample_aa_imu(sens, grid_ms, t_lo, t_hi):
    n = len(grid_ms)
    aa = np.zeros((n, 40), np.float64)
    for si, aid in enumerate(ATR_IDS):
        ts_a, vv_a = sens[aid]
        i0 = int(np.searchsorted(ts_a, t_lo, "left"))
        i1 = int(np.searchsorted(ts_a, t_hi, "left"))
        if i1 - i0 < max(10, n):
            return None
        ts = ts_a[i0:i1]
        vv = vv_a[i0:i1]
        if (ts[0] - t_lo > MAX_GAP_MS) or ((t_hi - 1) - ts[-1] > MAX_GAP_MS) or (len(ts) >= 2 and np.max(np.diff(ts)) > MAX_GAP_MS):
            return None
        idx = np.clip(np.searchsorted(ts, grid_ms, "left"), 0, len(ts) - 1)
        ip = np.maximum(idx - 1, 0)
        idx = np.where(np.abs(ts[ip] - grid_ms) < np.abs(ts[idx] - grid_ms), ip, idx)
        for k in range(n):
            b0 = int(np.searchsorted(ts, grid_ms[k], "left"))
            b1 = int(np.searchsorted(ts, min(grid_ms[k] + 100, t_hi), "left"))
            aa[k, si * 10:(si + 1) * 10] = vv[b0:b1].mean(0) if b1 > b0 else vv[idx[k]]
    return aa


def _seq_vis(ts_k, kp_k, bb_k, grid_ms, t_lo, t_hi, ao=None, asc=None):
    i0 = int(np.searchsorted(ts_k, t_lo, "left"))
    i1 = int(np.searchsorted(ts_k, t_hi, "left"))
    n = len(grid_ms)
    if i1 - i0 < max(4, n // 3):
        return None, None, None
    ts = ts_k[i0:i1]
    if (ts[0] - t_lo > MAX_GAP_MS) or ((t_hi - 1) - ts[-1] > MAX_GAP_MS) or (len(ts) >= 2 and np.max(np.diff(ts)) > MAX_GAP_MS):
        return None, None, None
    kp = kp_k[i0:i1]
    bb = bb_k[i0:i1]
    xy = kp[:, :, :2]
    conf = kp[:, :, 2]
    msh = 0.5 * (xy[:, 5, :] + xy[:, 6, :])
    mhp = 0.5 * (xy[:, 11, :] + xy[:, 12, :])
    scales = np.maximum(np.linalg.norm(msh - mhp, axis=1), 0.05 * np.maximum(bb[:, 3], 1.0))
    ou = mhp[-1] if ao is None else ao
    su = float(scales[-1]) if asc is None else float(asc)
    idx = np.clip(np.searchsorted(ts, grid_ms, "left"), 0, len(ts) - 1)
    ip = np.maximum(idx - 1, 0)
    idx = np.where(np.abs(ts[ip] - grid_ms) < np.abs(ts[idx] - grid_ms), ip, idx)
    valid = (np.abs(ts[idx] - grid_ms) <= 250.0).astype(np.float64)
    xr = np.clip((xy[idx] - ou[None, None, :]) / max(su, 1e-4), -5.0, 5.0).astype(np.float64)
    cf = np.clip(conf[idx], 0.0, 1.0).astype(np.float64)
    return np.concatenate([xr.reshape(n, 34), cf, valid[:, None]], axis=1), ou, su


def _vis_features_and_disp(vc, vf):
    """Return d3 (12,), m3 (12,), v0 (12,), v1_raw (360,), v1_mask (360,)."""
    cx = vc[:, :34].reshape(len(vc), 17, 2)[:, UB_IDX, :]
    cm = (vc[:, 34:51][:, UB_IDX] >= MIN_CONF) & (vc[:, -1] > 0.5)[:, None]
    cp = np.zeros((6, 2), np.float64)
    cok = np.zeros(6, bool)
    for j in range(6):
        vj = np.where(cm[:, j])[0]
        if len(vj) > 0:
            cp[j] = cx[vj[-1], j]
            cok[j] = True
        else:
            cp[j] = cx[-1, j]
    fx = vf[:, :34].reshape(len(vf), 17, 2)[:, UB_IDX, :]
    fm = (vf[:, 34:51][:, UB_IDX] >= MIN_CONF) & (vf[:, -1] > 0.5)[:, None]
    d = np.zeros((6, 2), np.float64)
    jm = np.zeros(6, np.float64)
    for j in range(6):
        vj = np.where(fm[:, j])[0]
        if cok[j] and len(vj) > 0:
            d[j] = fx[vj, j].mean(0) - cp[j]
            jm[j] = 1.0
    v1_raw = cx.reshape(-1)
    v1_mask = np.repeat(cm.astype(np.float64), 2, axis=1).reshape(-1)
    return d.ravel(), np.repeat(jm, 2), cp.ravel(), v1_raw, v1_mask


def _hc160(X: np.ndarray) -> np.ndarray:
    return np.concatenate([X.mean(1), X.std(1), X[:, -1, :], X[:, -1, :] - X[:, 0, :]], axis=1)


def _future_imu_stats48(X_fut: np.ndarray) -> np.ndarray:
    """4 sensors x 6 channels (acc 0:3, gyro 3:6) x 2 (mean, std) = 48D."""
    cols = []
    for si in range(4):
        ag = X_fut[:, :, si * 10:si * 10 + 6]
        cols.append(ag.mean(1))
        cols.append(ag.std(1))
    return np.concatenate(cols, axis=1)


def _extract_imu_only(u: str):
    """U0106 IMU-only extraction: visual files never opened or required."""
    _assert_allowed(u)
    out = defaultdict(list)
    for s in _available_sessions(u, require_kpt=False):
        sens = _load_atr10(u, s)
        t0s = max(int(sens[a][0][0]) for a in ATR_IDS)
        t1s = min(int(sens[a][0][-1]) for a in ATR_IDS)
        for tl in range(t0s, t1s - 6000, 3000):
            th = tl + 3000
            aa_c = _sample_aa_imu(sens, tl + 100 * np.arange(30), tl, th)
            if aa_c is None:
                continue
            aa_f = _sample_aa_imu(sens, th + 100 * np.arange(30), th, th + 3000)
            if aa_f is None:
                continue
            out["x0"].append(_hc160(aa_c[None, :, :])[0])
            out["y_imu48"].append(_future_imu_stats48(aa_f[None, :, :])[0])
            out["meta"].append((u, s, th))
    return {k: (v if k == "meta" else np.asarray(v, np.float64)) for k, v in out.items()}


def _extract_paired(users: list[str], include_imu: bool):
    out = defaultdict(list)
    for u in users:
        _assert_allowed(u)
        if u == UNPAIRED_IMU_USER:
            raise RuntimeError("U0106 must use _extract_imu_only")
        for s in _available_sessions(u, require_kpt=True):
            sens = _load_atr10(u, s) if include_imu else None
            tsk, kpk, bbk = _load_kpt(u, s)
            if include_imu:
                t0s = max(max(int(sens[a][0][0]) for a in ATR_IDS), int(tsk[0]))
                t1s = min(min(int(sens[a][0][-1]) for a in ATR_IDS), int(tsk[-1]))
            else:
                t0s = int(tsk[0])
                t1s = int(tsk[-1])
            for tl in range(t0s, t1s - 6000, 3000):
                th = tl + 3000
                if include_imu:
                    aa_c = _sample_aa_imu(sens, tl + 100 * np.arange(30), tl, th)
                    if aa_c is None:
                        continue
                vc, o, sc = _seq_vis(tsk, kpk, bbk, tl + 100 * np.arange(30), tl, th)
                if vc is None:
                    continue
                vf, _, _ = _seq_vis(tsk, kpk, bbk, th + 100 * np.arange(30), th, th + 3000, o, sc)
                if vf is None:
                    continue
                d3, m3, v0, v1_raw, v1_mask = _vis_features_and_disp(vc, vf)
                if include_imu:
                    out["x0"].append(_hc160(aa_c[None, :, :])[0])
                out["v0"].append(v0)
                out["v1_raw"].append(v1_raw)
                out["v1_mask"].append(v1_mask)
                out["d3"].append(d3)
                out["m3"].append(m3)
                out["meta"].append((u, s, th))
    return {k: (v if k == "meta" else np.asarray(v, np.float64)) for k, v in out.items()}


# ============================================================
# Core linear algebra (float64)
# ============================================================
def _std_fit(X: np.ndarray):
    X = np.asarray(X, np.float64)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return mu, sd


def _std_apply(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return (np.asarray(X, np.float64) - mu) / sd


def _impute_v1_fit(V_raw: np.ndarray, V_mask: np.ndarray) -> np.ndarray:
    num = np.sum(V_raw * V_mask, axis=0)
    den = np.sum(V_mask, axis=0)
    return np.where(den > 0.0, num / np.maximum(den, 1.0), 0.0)


def _impute_v1_apply(V_raw: np.ndarray, V_mask: np.ndarray, col_mean: np.ndarray) -> np.ndarray:
    return np.where(V_mask > 0.5, V_raw, col_mean[None, :])


def _fit_ridge_masked(Xtr: np.ndarray, Ytr: np.ndarray, Mtr: np.ndarray, alpha):
    """Fit masked Ridge with train-fold standardization. Returns model dict."""
    mu, sd = _std_fit(Xtr)
    Xn = _std_apply(Xtr, mu, sd)
    Y = np.asarray(Ytr, np.float64)
    M = np.asarray(Mtr, np.float64)
    d = Xn.shape[1]
    p = Y.shape[1]
    W = np.zeros((d, p), np.float64)
    b = np.zeros(p, np.float64)
    for j in range(p):
        w = M[:, j]
        ws = float(w.sum())
        if ws <= 0.0:
            continue
        yb = float((w * Y[:, j]).sum() / ws)
        if alpha == "inf":
            b[j] = yb
            continue
        xb = (w[:, None] * Xn).sum(axis=0) / ws
        Xc = Xn - xb
        yc = Y[:, j] - yb
        G = (Xc * w[:, None]).T @ Xc + float(alpha) * np.eye(d, dtype=np.float64)
        rhs = (Xc * w[:, None]).T @ yc
        wj = np.linalg.solve(G, rhs)
        W[:, j] = wj
        b[j] = yb - float(xb @ wj)
    return {"mu": mu, "sd": sd, "W": W, "b": b, "alpha": alpha}


def _pred_ridge(model: dict, X: np.ndarray) -> np.ndarray:
    Xe = _std_apply(X, model["mu"], model["sd"])
    return Xe @ model["W"] + model["b"][None, :]


def _wmse(pred: np.ndarray, true: np.ndarray, mask: np.ndarray) -> float:
    w = np.asarray(mask, np.float64)
    d = np.asarray(pred, np.float64) - np.asarray(true, np.float64)
    return float(np.sum((d ** 2) * w) / max(float(np.sum(w)), 1.0))


def _wr2(pred: np.ndarray, true: np.ndarray, mask: np.ndarray, ref_mean: np.ndarray) -> float:
    w = np.asarray(mask, np.float64)
    num = float(np.sum(((pred - true) ** 2) * w))
    den = float(np.sum(((true - ref_mean[None, :]) ** 2) * w))
    return float(1.0 - num / den) if den > 1e-30 else 0.0


def _mv_r2_and_per_coord(pred: np.ndarray, true: np.ndarray, tr_mean: np.ndarray):
    num = float(np.sum((pred - true) ** 2))
    den = float(np.sum((true - tr_mean[None, :]) ** 2))
    mv_r2 = float(1.0 - num / den) if den > 1e-30 else 0.0
    p = true.shape[1]
    c_r2, c_pr = [], []
    for j in range(p):
        tj = true[:, j]
        pj = pred[:, j]
        dj = float(np.sum((tj - tr_mean[j]) ** 2))
        c_r2.append(float(1.0 - np.sum((pj - tj) ** 2) / dj) if dj > 1e-30 else 0.0)
        c_pr.append(_safe_pearson(pj, tj))
    return mv_r2, float(np.mean(c_r2)), float(np.mean(c_pr)), c_r2, c_pr


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    ac = a - a.mean()
    bc = b - b.mean()
    na = float(np.sqrt(np.sum(ac ** 2)))
    nb = float(np.sqrt(np.sum(bc ** 2)))
    if na <= 1e-15 or nb <= 1e-15:
        return 0.0
    return float(np.sum(ac * bc) / (na * nb))


def _inv_sqrt_spd(C: np.ndarray, tol: float = EIG_TOL):
    """Symmetric positive (semi-)definite inverse square root via eigh."""
    Cs = 0.5 * (C + C.T)
    evals, evecs = np.linalg.eigh(Cs)
    keep = evals > tol
    ev = evals[keep]
    U = evecs[:, keep]
    isq = (U / np.sqrt(ev)[None, :]) @ U.T
    sq = (U * np.sqrt(ev)[None, :]) @ U.T
    return isq, sq, int(keep.sum()), evals


def _fit_rcca(Xtr: np.ndarray, Vtr: np.ndarray, c: float, max_k: int):
    """Regularized CCA on centered, standardized features. Freezes signs on training rows."""
    mu_x, sd_x = _std_fit(Xtr)
    mu_v, sd_v = _std_fit(Vtr)
    Xs = _std_apply(Xtr, mu_x, sd_x)
    Vs = _std_apply(Vtr, mu_v, sd_v)
    n, dx = Xs.shape
    dv = Vs.shape[1]
    Cxx = (Xs.T @ Xs) / n + c * np.eye(dx, dtype=np.float64)
    Cvv = (Vs.T @ Vs) / n + c * np.eye(dv, dtype=np.float64)
    Cxv = (Xs.T @ Vs) / n
    isq_x, _, rx, _ = _inv_sqrt_spd(Cxx)
    isq_v, _, rv, _ = _inv_sqrt_spd(Cvv)
    # Numerical rank respect
    sx_svd = np.linalg.svd(Xs, compute_uv=False)
    sv_svd = np.linalg.svd(Vs, compute_uv=False)
    num_rank = int(min(
        np.sum(sx_svd > 1e-10 * (sx_svd[0] if len(sx_svd) else 1.0)),
        np.sum(sv_svd > 1e-10 * (sv_svd[0] if len(sv_svd) else 1.0)),
        rx, rv, dx, dv,
    ))
    T = isq_x @ Cxv @ isq_v
    U, s, Vh = np.linalg.svd(T, full_matrices=False)
    k_use = max(1, min(max_k, len(s), num_rank))
    A = isq_x @ U[:, :k_use]
    B = isq_v @ Vh[:k_use, :].T
    # Deterministic sign convention on training fold ONLY (never on outer holdout)
    for j in range(k_use):
        idx = int(np.argmax(np.abs(A[:, j])))
        if A[idx, j] < 0.0:
            A[:, j] = -A[:, j]
            B[:, j] = -B[:, j]
    # Train residuals & effective rank
    w_res_x = float(np.max(np.abs(isq_x @ Cxx @ isq_x - np.eye(dx))))
    w_res_v = float(np.max(np.abs(isq_v @ Cvv @ isq_v - np.eye(dv))))
    svd_res = float(np.max(np.abs((U * s[None, :]) @ Vh - T)))
    p_s = (s[:max(num_rank, 1)] ** 2)
    p_s_sum = float(p_s.sum())
    eff_rank = float(np.exp(-np.sum((p_s / p_s_sum) * np.log(np.maximum(p_s / p_s_sum, 1e-30))))) if p_s_sum > 1e-30 else 0.0
    # Training canonical correlations
    Ux_tr = Xs @ A
    Vv_tr = Vs @ B
    corrs_tr = [_safe_pearson(Ux_tr[:, j], Vv_tr[:, j]) for j in range(k_use)]
    return {
        "mu_x": mu_x, "sd_x": sd_x, "mu_v": mu_v, "sd_v": sd_v,
        "A": A, "B": B, "s": s[:k_use], "s_full": s,
        "k_use": k_use, "num_rank": num_rank, "c": float(c),
        "eff_rank": eff_rank, "corrs_tr": corrs_tr,
        "whitening_res_x": w_res_x, "whitening_res_v": w_res_v, "svd_res": svd_res,
    }


def _eval_rcca(model: dict, Xte: np.ndarray, Vte: np.ndarray, k: int):
    kk = min(k, model["k_use"])
    Xs = _std_apply(Xte, model["mu_x"], model["sd_x"])
    Vs = _std_apply(Vte, model["mu_v"], model["sd_v"])
    Ux = Xs @ model["A"][:, :kk]
    Vv = Vs @ model["B"][:, :kk]
    corrs = [_safe_pearson(Ux[:, j], Vv[:, j]) for j in range(kk)]
    return corrs, float(np.mean(corrs)), Ux


def _fit_pca_proj(Xtr: np.ndarray, k: int):
    mu, sd = _std_fit(Xtr)
    Xs = _std_apply(Xtr, mu, sd)
    _, _, Vh = np.linalg.svd(Xs, full_matrices=False)
    kk = min(k, Vh.shape[0])
    return mu, sd, Vh[:kk, :].T


def _rand_ortho(d: int, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((d, max(d, k))))
    return Q[:, :min(k, d)]


def _fit_rrr_exact_cc(Xtr: np.ndarray, Ytr: np.ndarray, alpha: float, rank: int):
    """Exact supervised reduced-rank regression on complete-case rows."""
    mu, sd = _std_fit(Xtr)
    Xs = _std_apply(Xtr, mu, sd)
    ym = Ytr.mean(axis=0)
    Yc = Ytr - ym[None, :]
    d = Xs.shape[1]
    G = Xs.T @ Xs + float(alpha) * np.eye(d, dtype=np.float64)
    W_ols = np.linalg.solve(G, Xs.T @ Yc)
    Yhat = Xs @ W_ols
    _, _, Vh = np.linalg.svd(Yhat, full_matrices=False)
    r = min(rank, Vh.shape[0])
    V_r = Vh[:r, :].T
    W_rrr = W_ols @ (V_r @ V_r.T)
    return {"mu": mu, "sd": sd, "ym": ym, "W": W_rrr}


def _pred_rrr(model: dict, X: np.ndarray) -> np.ndarray:
    return _std_apply(X, model["mu"], model["sd"]) @ model["W"] + model["ym"][None, :]


# ============================================================
# Pairing controls (Task 3)
# ============================================================
def _build_pairing(meta: list[tuple[str, str, int]], v0: np.ndarray, mode: str, seed: int = 42):
    """Strict one-to-one within (worker, session) pairing controls.

    Enforces |dt| >= 6s (and >= 30s for circ_shift), zero self, zero dup, zero fallback.
    """
    n = len(meta)
    groups = defaultdict(list)
    for i, (u, s, t) in enumerate(meta):
        groups[(u, s)].append(i)
    out = np.full(n, -1, dtype=np.int64)
    infeas = []
    rng = np.random.default_rng(seed)
    for k, idxs in sorted(groups.items()):
        m = len(idxs)
        if m < 3:
            infeas.append({"stratum": f"{k[0]}_{k[1]}", "n": m, "reason": "m<3"})
            continue
        ts = np.asarray([meta[i][2] for i in idxs], dtype=np.int64)
        if mode == "correct":
            for i in idxs:
                out[i] = i
        elif mode == "circ_shift":
            order = np.argsort(ts)
            ts_s = ts[order]
            idxs_s = [idxs[q] for q in order]
            valid_shifts = []
            for sh in range(1, m):
                dt = np.abs(ts_s - np.roll(ts_s, -sh))
                if np.all(dt >= CIRC_MIN_MS) and np.all(dt >= MIN_SEP_MS):
                    valid_shifts.append(sh)
            if not valid_shifts:
                infeas.append({"stratum": f"{k[0]}_{k[1]}", "n": m, "reason": "no_valid_shift"})
                continue
            # Pick deterministic middle shift (or seeded from valid shifts if desired; deterministic median is clean)
            sh_pick = valid_shifts[len(valid_shifts) // 2]
            for pos in range(m):
                out[idxs_s[pos]] = idxs_s[(pos + sh_pick) % m]
        else:
            forb = np.abs(ts[:, None] - ts[None, :]) < MIN_SEP_MS
            if mode == "pose_wrong":
                P = v0[idxs]
                C = np.sum((P[:, None, :] - P[None, :, :]) ** 2, axis=2)
            elif mode == "rand_wrong":
                C = rng.uniform(0.0, 1.0, size=(m, m))
            else:
                raise ValueError(f"Unknown mode: {mode}")
            C = np.where(forb, np.inf, C)
            try:
                ri, ci = linear_sum_assignment(C)
                assert np.all(np.isfinite(C[ri, ci]))
                assert len(set(ci.tolist())) == m
                for r_k, c_k in zip(ri, ci):
                    out[idxs[r_k]] = idxs[c_k]
            except ValueError:
                infeas.append({"stratum": f"{k[0]}_{k[1]}", "n": m, "reason": "infeasible_lsa"})
    vm = out >= 0
    if mode != "correct":
        v_idx = np.where(vm)[0]
        n_dup = int(len(v_idx) - len(set(out[v_idx].tolist())))
        n_self = int(np.sum(out[v_idx] == v_idx))
        min_req = CIRC_MIN_MS if mode == "circ_shift" else MIN_SEP_MS
        n_ov = int(np.sum([abs(meta[i][2] - meta[out[i]][2]) < min_req for i in v_idx]))
        assert n_dup == 0 and n_self == 0 and n_ov == 0
    else:
        n_dup, n_self, n_ov = 0, 0, 0
    return out, vm, {
        "mode": mode, "seed": int(seed), "n_total": int(n), "n_feasible": int(vm.sum()),
        "coverage": float(vm.mean()), "n_infeasible_strata": len(infeas), "infeasible_strata": infeas,
        "dup": n_dup, "self": n_self, "overlap": n_ov,
    }


def _pooled_block_boot_mse(p_ref, p_cnd, y, m, meta, n_boot=1000, seed=2026):
    w = np.asarray(m, np.float64)
    nr = np.sum(((p_ref - y) ** 2) * w, axis=1)
    nc_ = np.sum(((p_cnd - y) ** 2) * w, axis=1)
    den = np.sum(w, axis=1)
    pt = float(nc_.sum() / max(den.sum(), 1.0) - nr.sum() / max(den.sum(), 1.0))
    cl = defaultdict(list)
    for i, (u, s, t) in enumerate(meta):
        cl[(u, s, t // 30000)].append(i)
    carrs = [np.asarray(v, np.int64) for v in cl.values()]
    n_blk = len(carrs)
    rng = np.random.default_rng(seed)
    bs = np.empty(n_boot, np.float64)
    for b in range(n_boot):
        ii = np.concatenate([carrs[k] for k in rng.integers(0, n_blk, size=n_blk)])
        ds = max(float(den[ii].sum()), 1.0)
        bs[b] = float(nc_[ii].sum() / ds - nr[ii].sum() / ds)
    p_fl = float(max(2.0 * min(np.mean(bs <= 0.0), np.mean(bs >= 0.0)), 1.0 / n_boot))
    return {"n_blocks": int(n_blk), "delta": pt, "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))], "p_floor_1_over_B": p_fl}


def _pooled_block_boot_r2(p_ref, p_cnd, y, tr_mean_per_row, meta, n_boot=1000, seed=2026):
    er = np.sum((p_ref - y) ** 2, axis=1)
    ec = np.sum((p_cnd - y) ** 2, axis=1)
    et = np.sum((y - tr_mean_per_row) ** 2, axis=1)
    r2_r = 1.0 - float(er.sum() / max(et.sum(), 1e-30))
    r2_c = 1.0 - float(ec.sum() / max(et.sum(), 1e-30))
    pt = r2_c - r2_r
    cl = defaultdict(list)
    for i, (u, s, t) in enumerate(meta):
        cl[(u, s, t // 30000)].append(i)
    carrs = [np.asarray(v, np.int64) for v in cl.values()]
    n_blk = len(carrs)
    rng = np.random.default_rng(seed)
    bs = np.empty(n_boot, np.float64)
    for b in range(n_boot):
        ii = np.concatenate([carrs[k] for k in rng.integers(0, n_blk, size=n_blk)])
        den = max(float(et[ii].sum()), 1e-30)
        bs[b] = float((1.0 - ec[ii].sum() / den) - (1.0 - er[ii].sum() / den))
    p_fl = float(max(2.0 * min(np.mean(bs <= 0.0), np.mean(bs >= 0.0)), 1.0 / n_boot))
    return {"n_blocks": int(n_blk), "delta": pt, "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))], "p_floor_1_over_B": p_fl}


# ============================================================
# Task 1 — Unimodal frozen representations
# ============================================================
def _run_task1():
    print("[Task 1] Extracting U0106 (IMU only), visual source (U0101/0102/0104), and anchors (U0109/0111)...")
    imu = _extract_imu_only(UNPAIRED_IMU_USER)
    vsrc = _extract_paired(VISUAL_SRC_USERS, include_imu=False)
    anc = _extract_paired(ANCHOR_USERS, include_imu=True)
    print(f"  U0106={len(imu['meta'])}, vsrc={len(vsrc['meta'])}, anc={len(anc['meta'])}")

    # X1: U0106 session-disjoint LOSO Ridge X0 -> next 3s IMU stats48
    u06_sess = np.asarray([m[1] for m in imu["meta"]])
    u06_us = sorted(set(u06_sess.tolist()))
    m_ones = np.ones_like(imu["y_imu48"])
    x1_curve = {}
    best_ax1, best_lx1 = None, float("inf")
    x1_oof_best = None
    for a in ALPHA_GRID:
        oof = np.zeros_like(imu["y_imu48"])
        for sv in u06_us:
            ti = u06_sess != sv
            vi = ~ti
            mdl = _fit_ridge_masked(imu["x0"][ti], imu["y_imu48"][ti], m_ones[ti], a)
            oof[vi] = _pred_ridge(mdl, imu["x0"][vi])
        mse = _wmse(oof, imu["y_imu48"], m_ones)
        x1_curve[str(a)] = mse
        if mse < best_lx1:
            best_lx1 = mse
            best_ax1 = a
            x1_oof_best = oof
    x1_r2_oof, x1_cr2_oof, x1_cpr_oof, _, _ = _mv_r2_and_per_coord(x1_oof_best, imu["y_imu48"], imu["y_imu48"].mean(0))
    x1_model = _fit_ridge_masked(imu["x0"], imu["y_imu48"], m_ones, best_ax1)
    anc_x0 = anc["x0"]
    anc_x1 = _pred_ridge(x1_model, anc_x0)

    # V0, V1, V2, V3 on visual source LOWO (U0101, U0102, U0104)
    src_u = np.asarray([m[0] for m in vsrc["meta"]])
    src_us = sorted(set(src_u.tolist()))
    v0_s = vsrc["v0"]
    v1_raw_s = vsrc["v1_raw"]
    v1_msk_s = vsrc["v1_mask"]
    d3_s = vsrc["d3"]
    m3_s = vsrc["m3"]

    # V2: source-only LOWO masked Ridge V1 -> d3 (with valid-mask-aware train-fold mean imputation)
    v2_curve = {}
    best_av2, best_lv2 = None, float("inf")
    v2_oof = None
    for a in ALPHA_GRID:
        oof = np.zeros_like(d3_s)
        for uv in src_us:
            ti = src_u != uv
            vi = ~ti
            cm = _impute_v1_fit(v1_raw_s[ti], v1_msk_s[ti])
            v1_tr = _impute_v1_apply(v1_raw_s[ti], v1_msk_s[ti], cm)
            v1_va = _impute_v1_apply(v1_raw_s[vi], v1_msk_s[vi], cm)
            mdl = _fit_ridge_masked(v1_tr, d3_s[ti], m3_s[ti], a)
            oof[vi] = _pred_ridge(mdl, v1_va)
        mse = _wmse(oof, d3_s, m3_s)
        v2_curve[str(a)] = mse
        if mse < best_lv2:
            best_lv2 = mse
            best_av2 = a
            v2_oof = oof

    # V0 -> d3 independently via source-only LOWO
    v0p_curve = {}
    best_av0, best_lv0 = None, float("inf")
    v0p_oof = None
    for a in ALPHA_GRID:
        oof = np.zeros_like(d3_s)
        for uv in src_us:
            ti = src_u != uv
            vi = ~ti
            mdl = _fit_ridge_masked(v0_s[ti], d3_s[ti], m3_s[ti], a)
            oof[vi] = _pred_ridge(mdl, v0_s[vi])
        mse = _wmse(oof, d3_s, m3_s)
        v0p_curve[str(a)] = mse
        if mse < best_lv0:
            best_lv0 = mse
            best_av0 = a
            v0p_oof = oof

    # V3 = V2 - V0_pred (incremental contribution)
    v3_oof = v2_oof - v0p_oof
    ybar_s = np.sum(d3_s * m3_s, axis=0) / np.maximum(m3_s.sum(axis=0), 1.0)
    r2_v0p = _wr2(v0p_oof, d3_s, m3_s, ybar_s)
    r2_v2 = _wr2(v2_oof, d3_s, m3_s, ybar_s)
    res_s = d3_s - v0p_oof
    v3_res_corrs = [_safe_pearson(v3_oof[m3_s[:, j] > 0.5, j], res_s[m3_s[:, j] > 0.5, j]) for j in range(12)]
    mse_mean_s = _wmse(np.broadcast_to(ybar_s, d3_s.shape), d3_s, m3_s)

    # Freeze final source maps on ALL visual source users BEFORE anchors
    v1_col_mean_src = _impute_v1_fit(v1_raw_s, v1_msk_s)
    v1_src_imp = _impute_v1_apply(v1_raw_s, v1_msk_s, v1_col_mean_src)
    v2_model = _fit_ridge_masked(v1_src_imp, d3_s, m3_s, best_av2)
    v0p_model = _fit_ridge_masked(v0_s, d3_s, m3_s, best_av0)

    # Apply frozen maps to anchors
    anc_v0 = anc["v0"]
    anc_v1 = _impute_v1_apply(anc["v1_raw"], anc["v1_mask"], v1_col_mean_src)
    anc_v2 = _pred_ridge(v2_model, anc_v1)
    anc_v0p = _pred_ridge(v0p_model, anc_v0)
    anc_v3 = anc_v2 - anc_v0p

    task1_summary = {
        "counts": {
            "u0106_imu_only": len(imu["meta"]),
            "u0106_sessions": u06_us,
            "visual_src": len(vsrc["meta"]),
            "visual_src_by_user": {u: int(np.sum(src_u == u)) for u in src_us},
            "anchors": len(anc["meta"]),
            "anchors_by_user": {u: int(sum(1 for m in anc["meta"] if m[0] == u)) for u in ANCHOR_USERS},
        },
        "X1_u0106_loso": {
            "selected_alpha": str(best_ax1),
            "oof_mse": best_lx1,
            "oof_mv_r2": x1_r2_oof,
            "oof_per_coord_r2_mean": x1_cr2_oof,
            "oof_per_coord_pearson_mean": x1_cpr_oof,
            "curve": x1_curve,
        },
        "visual_src_lowo": {
            "mean_baseline_wmse": mse_mean_s,
            "V0_pred": {"selected_alpha": str(best_av0), "oof_wmse": best_lv0, "oof_wr2": r2_v0p, "curve": v0p_curve},
            "V2_from_V1": {"selected_alpha": str(best_av2), "oof_wmse": best_lv2, "oof_wr2": r2_v2, "curve": v2_curve},
            "V3_incremental": {
                "delta_wmse_v2_minus_v0p": best_lv2 - best_lv0,
                "delta_wr2_v2_minus_v0p": r2_v2 - r2_v0p,
                "v3_oof_std_mean": float(v3_oof.std(0).mean()),
                "v3_vs_v0p_residual_pearson_mean": float(np.mean(v3_res_corrs)),
                "v3_vs_v0p_residual_pearson_per_coord": v3_res_corrs,
            },
        },
        "v1_invalid_frac_src": float(1.0 - v1_msk_s.mean()),
        "v1_invalid_frac_anc": float(1.0 - anc["v1_mask"].mean()),
    }

    # Persist frozen maps and anchor representations privately
    np.savez(
        os.path.join(MAN_DIR, "task1_frozen_maps.npz"),
        x1_mu=x1_model["mu"], x1_sd=x1_model["sd"], x1_W=x1_model["W"], x1_b=x1_model["b"],
        v1_col_mean_src=v1_col_mean_src,
        v2_mu=v2_model["mu"], v2_sd=v2_model["sd"], v2_W=v2_model["W"], v2_b=v2_model["b"],
        v0p_mu=v0p_model["mu"], v0p_sd=v0p_model["sd"], v0p_W=v0p_model["W"], v0p_b=v0p_model["b"],
        u0106_x0=imu["x0"], u0106_y48=imu["y_imu48"], u0106_row_ids=np.asarray([f"{u}_{s}_{t}" for u, s, t in imu["meta"]]),
        vsrc_v0=v0_s, vsrc_v1_raw=v1_raw_s, vsrc_v1_mask=v1_msk_s, vsrc_d3=d3_s, vsrc_m3=m3_s,
        vsrc_row_ids=np.asarray([f"{u}_{s}_{t}" for u, s, t in vsrc["meta"]]),
    )
    anc_data = {
        "X0": anc_x0, "X1": anc_x1,
        "V0": anc_v0, "V1": anc_v1, "V2": anc_v2, "V3": anc_v3,
        "d3": anc["d3"], "m3": anc["m3"],
        "meta": anc["meta"],
        "v1_raw": anc["v1_raw"], "v1_mask": anc["v1_mask"],
    }
    np.savez(
        os.path.join(MAN_DIR, "anchor_representations.npz"),
        X0=anc_x0, X1=anc_x1, V0=anc_v0, V1=anc_v1, V2=anc_v2, V3=anc_v3,
        d3=anc["d3"], m3=anc["m3"],
        v1_raw=anc["v1_raw"], v1_mask=anc["v1_mask"],
        anchor_row_ids=np.asarray([f"{u}_{s}_{t}" for u, s, t in anc["meta"]]),
    )
    return task1_summary, anc_data


# ============================================================
# Task 2 & Task 3 — Outer 2-fold anchor evaluation + controls
# ============================================================
def _eval_fold_pair(
    Xtr, Xte, Vtr, Vte, d3_tr, m3_tr, d3_te, m3_te, sess_tr,
    compute_fixed_grid: bool = False,
):
    """Run Task 2A (Ridge X->V), 2B (RCCA), 2C (downstream forecast) inside one outer fold.

    ALL tuning is session-disjoint LOSO strictly inside Xtr/Vtr/d3_tr.
    """
    u_sess = sorted(set(sess_tr.tolist()))
    # ---------- 2A: Cross-modal Ridge X -> V (standardized V) ----------
    mu_v, sd_v = _std_fit(Vtr)
    Vtr_s = _std_apply(Vtr, mu_v, sd_v)
    Vte_s = _std_apply(Vte, mu_v, sd_v)
    mV_tr = np.ones_like(Vtr_s)

    a_curve = {}
    best_aa, best_la = None, float("inf")
    for a in ALPHA_GRID:
        num, den = 0.0, 0.0
        for sv in u_sess:
            ti = sess_tr != sv
            vi = ~ti
            mu_vs, sd_vs = _std_fit(Vtr[ti])
            Vti_s = _std_apply(Vtr[ti], mu_vs, sd_vs)
            Vvi_s = _std_apply(Vtr[vi], mu_vs, sd_vs)
            mdl = _fit_ridge_masked(Xtr[ti], Vti_s, np.ones_like(Vti_s), a)
            pv = _pred_ridge(mdl, Xtr[vi])
            num += float(np.sum((pv - Vvi_s) ** 2))
            den += float(Vvi_s.size)
        lv = num / max(den, 1.0)
        a_curve[str(a)] = lv
        if lv < best_la:
            best_la = lv
            best_aa = a
    mdl_a = _fit_ridge_masked(Xtr, Vtr_s, mV_tr, best_aa)
    Vhat_te_s = _pred_ridge(mdl_a, Xte)
    Vhat_te_raw = Vhat_te_s * sd_v[None, :] + mu_v[None, :]
    mv_r2, c_r2_m, c_pr_m, _, _ = _mv_r2_and_per_coord(Vhat_te_raw, Vte, mu_v)
    res_2a = {
        "selected_alpha": str(best_aa),
        "inner_cv_std_mse": best_la,
        "mv_r2": mv_r2,
        "per_coord_r2_mean": c_r2_m,
        "per_coord_pearson_mean": c_pr_m,
        "std_mse": float(np.mean((Vhat_te_s - Vte_s) ** 2)),
        "raw_mse": float(np.mean((Vhat_te_raw - Vte) ** 2)),
        "curve": a_curve if compute_fixed_grid else None,
    }

    # ---------- 2B: Regularized CCA (inner LOSO selects c per rank k & overall (c,k)) ----------
    b_surface = {}
    best_ck = None
    best_corr_cv = -np.inf
    sel_c_by_k = {}
    for k in CCA_RANKS:
        best_ck_val = -np.inf
        best_c_for_k = CCA_C_GRID[0]
        for c in CCA_C_GRID:
            fold_corrs = []
            for sv in u_sess:
                ti = sess_tr != sv
                vi = ~ti
                m_cv = _fit_rcca(Xtr[ti], Vtr[ti], c, k)
                _, mc_val, _ = _eval_rcca(m_cv, Xtr[vi], Vtr[vi], k)
                fold_corrs.append(mc_val)
            mcv = float(np.mean(fold_corrs))
            b_surface[f"c={c}_k={k}"] = mcv
            if mcv > best_ck_val:
                best_ck_val = mcv
                best_c_for_k = c
            if mcv > best_corr_cv:
                best_corr_cv = mcv
                best_ck = (c, k)
        sel_c_by_k[str(k)] = {"c": float(best_c_for_k), "inner_cv_mean_corr": best_ck_val}

    # Fit selected RCCA on full outer-train fold
    c_sel, k_sel = best_ck
    m_cca = _fit_rcca(Xtr, Vtr, c_sel, k_sel)
    corrs_te, mean_corr_te, Ux_te = _eval_rcca(m_cca, Xte, Vte, k_sel)
    corrs_tr = m_cca["corrs_tr"]
    res_2b = {
        "selected_c": float(c_sel),
        "selected_k": int(k_sel),
        "actual_k_used": int(m_cca["k_use"]),
        "num_rank": int(m_cca["num_rank"]),
        "eff_rank": float(m_cca["eff_rank"]),
        "inner_cv_mean_corr": float(best_corr_cv),
        "train_corrs": corrs_tr,
        "train_mean_corr": float(np.mean(corrs_tr)),
        "test_corrs": corrs_te,
        "test_mean_corr": float(mean_corr_te),
        "train_test_gap": float(np.mean(corrs_tr) - mean_corr_te),
        "singular_values_top8": [float(x) for x in m_cca["s_full"][:8]],
        "whitening_res_x": float(m_cca["whitening_res_x"]),
        "whitening_res_v": float(m_cca["whitening_res_v"]),
        "svd_res": float(m_cca["svd_res"]),
        "sel_c_by_k": sel_c_by_k,
        "fixed_grid_cv": b_surface if compute_fixed_grid else None,
    }

    # Fixed-grid test surface if requested
    fixed_test_2b = None
    if compute_fixed_grid:
        fixed_test_2b = {}
        for c in CCA_C_GRID:
            mf = _fit_rcca(Xtr, Vtr, c, max(CCA_RANKS))
            for k in CCA_RANKS:
                ck, mck, _ = _eval_rcca(mf, Xte, Vte, k)
                fixed_test_2b[f"c={c}_k={k}"] = {"test_mean_corr": mck, "test_corrs": ck, "eff_rank": mf["eff_rank"]}
        res_2b["fixed_grid_test"] = fixed_test_2b

    # ---------- 2C: Downstream masked Ridge forecast to actual d3 ----------
    # 1) Direct X Ridge
    best_ad, best_ld = None, float("inf")
    for a in ALPHA_GRID:
        num, den = 0.0, 0.0
        for sv in u_sess:
            ti = sess_tr != sv
            vi = ~ti
            mdl = _fit_ridge_masked(Xtr[ti], d3_tr[ti], m3_tr[ti], a)
            pv = _pred_ridge(mdl, Xtr[vi])
            num += float(np.sum(((pv - d3_tr[vi]) ** 2) * m3_tr[vi]))
            den += float(np.sum(m3_tr[vi]))
        lv = num / max(den, 1.0)
        if lv < best_ld:
            best_ld = lv
            best_ad = a
    mdl_dir = _fit_ridge_masked(Xtr, d3_tr, m3_tr, best_ad)
    p_dir = _pred_ridge(mdl_dir, Xte)

    # 2) RCCA projection (tune (c, alpha) at selected k_sel, using actual forecast MSE)
    best_cca_f = None
    best_lcf = float("inf")
    for c in CCA_C_GRID:
        fold_Zx_tr = {}
        fold_Zx_va = {}
        for sv in u_sess:
            ti = sess_tr != sv
            vi = ~ti
            m_cv = _fit_rcca(Xtr[ti], Vtr[ti], c, k_sel)
            fold_Zx_tr[sv] = _std_apply(Xtr[ti], m_cv["mu_x"], m_cv["sd_x"]) @ m_cv["A"][:, :m_cv["k_use"]]
            fold_Zx_va[sv] = _std_apply(Xtr[vi], m_cv["mu_x"], m_cv["sd_x"]) @ m_cv["A"][:, :m_cv["k_use"]]
        for a in ALPHA_GRID:
            num, den = 0.0, 0.0
            for sv in u_sess:
                ti = sess_tr != sv
                vi = ~ti
                mdl = _fit_ridge_masked(fold_Zx_tr[sv], d3_tr[ti], m3_tr[ti], a)
                pv = _pred_ridge(mdl, fold_Zx_va[sv])
                num += float(np.sum(((pv - d3_tr[vi]) ** 2) * m3_tr[vi]))
                den += float(np.sum(m3_tr[vi]))
            lv = num / max(den, 1.0)
            if lv < best_lcf:
                best_lcf = lv
                best_cca_f = (c, a)
    c_f, a_f = best_cca_f
    m_cca_f = _fit_rcca(Xtr, Vtr, c_f, k_sel)
    Zx_tr_f = _std_apply(Xtr, m_cca_f["mu_x"], m_cca_f["sd_x"]) @ m_cca_f["A"][:, :m_cca_f["k_use"]]
    Zx_te_f = _std_apply(Xte, m_cca_f["mu_x"], m_cca_f["sd_x"]) @ m_cca_f["A"][:, :m_cca_f["k_use"]]
    mdl_cca_f = _fit_ridge_masked(Zx_tr_f, d3_tr, m3_tr, a_f)
    p_cca_f = _pred_ridge(mdl_cca_f, Zx_te_f)

    # 3) Same-rank PCA (rank k_sel)
    best_ap, best_lp = None, float("inf")
    fold_Zp_tr, fold_Zp_va = {}, {}
    for sv in u_sess:
        ti = sess_tr != sv
        vi = ~ti
        mp, sp, Pp = _fit_pca_proj(Xtr[ti], k_sel)
        fold_Zp_tr[sv] = _std_apply(Xtr[ti], mp, sp) @ Pp
        fold_Zp_va[sv] = _std_apply(Xtr[vi], mp, sp) @ Pp
    for a in ALPHA_GRID:
        num, den = 0.0, 0.0
        for sv in u_sess:
            ti = sess_tr != sv
            vi = ~ti
            mdl = _fit_ridge_masked(fold_Zp_tr[sv], d3_tr[ti], m3_tr[ti], a)
            pv = _pred_ridge(mdl, fold_Zp_va[sv])
            num += float(np.sum(((pv - d3_tr[vi]) ** 2) * m3_tr[vi]))
            den += float(np.sum(m3_tr[vi]))
        lv = num / max(den, 1.0)
        if lv < best_lp:
            best_lp = lv
            best_ap = a
    mp, sp, Pp = _fit_pca_proj(Xtr, k_sel)
    mdl_pca = _fit_ridge_masked(_std_apply(Xtr, mp, sp) @ Pp, d3_tr, m3_tr, best_ap)
    p_pca = _pred_ridge(mdl_pca, _std_apply(Xte, mp, sp) @ Pp)

    # 4) Same-rank Random Orthonormal Projection (5 seeds)
    p_rands = []
    rand_mses = []
    for sd in SEEDS:
        Q = _rand_ortho(Xtr.shape[1], k_sel, sd)
        best_ar, best_lr = None, float("inf")
        for a in ALPHA_GRID:
            num, den = 0.0, 0.0
            for sv in u_sess:
                ti = sess_tr != sv
                vi = ~ti
                ms_, ss_ = _std_fit(Xtr[ti])
                mdl = _fit_ridge_masked(_std_apply(Xtr[ti], ms_, ss_) @ Q, d3_tr[ti], m3_tr[ti], a)
                pv = _pred_ridge(mdl, _std_apply(Xtr[vi], ms_, ss_) @ Q)
                num += float(np.sum(((pv - d3_tr[vi]) ** 2) * m3_tr[vi]))
                den += float(np.sum(m3_tr[vi]))
            lv = num / max(den, 1.0)
            if lv < best_lr:
                best_lr = lv
                best_ar = a
        ms_, ss_ = _std_fit(Xtr)
        mdl_r = _fit_ridge_masked(_std_apply(Xtr, ms_, ss_) @ Q, d3_tr, m3_tr, best_ar)
        pr = _pred_ridge(mdl_r, _std_apply(Xte, ms_, ss_) @ Q)
        p_rands.append(pr)
        rand_mses.append(_wmse(pr, d3_te, m3_te))

    # 5) Exact Supervised Reduced-Rank Regression on complete-case rows (separate sensitivity)
    cc_tr = m3_tr.all(axis=1)
    cc_te = m3_te.all(axis=1)
    rrr_info = None
    if cc_tr.sum() >= 20 and cc_te.sum() >= 10:
        num_alphas = [a for a in ALPHA_GRID if a != "inf"]
        best_arrr, best_lrrr = None, float("inf")
        for a in num_alphas:
            num, den = 0.0, 0.0
            for sv in u_sess:
                ti = (sess_tr != sv) & cc_tr
                vi = (sess_tr == sv) & cc_tr
                if ti.sum() < 10 or vi.sum() == 0:
                    continue
                mdl = _fit_rrr_exact_cc(Xtr[ti], d3_tr[ti], float(a), k_sel)
                pv = _pred_rrr(mdl, Xtr[vi])
                num += float(np.sum((pv - d3_tr[vi]) ** 2))
                den += float(d3_tr[vi].size)
            lv = num / max(den, 1.0)
            if lv < best_lrrr:
                best_lrrr = lv
                best_arrr = a
        mdl_rrr = _fit_rrr_exact_cc(Xtr[cc_tr], d3_tr[cc_tr], float(best_arrr), k_sel)
        p_rrr_cc = _pred_rrr(mdl_rrr, Xte[cc_te])
        p_cca_cc = p_cca_f[cc_te]
        p_dir_cc = p_dir[cc_te]
        rrr_info = {
            "n_cc_tr": int(cc_tr.sum()), "n_cc_te": int(cc_te.sum()),
            "selected_alpha": float(best_arrr), "rank": int(k_sel),
            "rrr_cc_mse": float(np.mean((p_rrr_cc - d3_te[cc_te]) ** 2)),
            "cca_cc_mse": float(np.mean((p_cca_cc - d3_te[cc_te]) ** 2)),
            "direct_x_cc_mse": float(np.mean((p_dir_cc - d3_te[cc_te]) ** 2)),
        }

    res_2c = {
        "k_matched": int(k_sel),
        "cca_proj": {"selected_c": float(c_f), "selected_alpha": str(a_f), "inner_cv_wmse": best_lcf, "wmse": _wmse(p_cca_f, d3_te, m3_te)},
        "direct_x": {"selected_alpha": str(best_ad), "inner_cv_wmse": best_ld, "wmse": _wmse(p_dir, d3_te, m3_te)},
        "pca_proj": {"selected_alpha": str(best_ap), "inner_cv_wmse": best_lp, "wmse": _wmse(p_pca, d3_te, m3_te)},
        "rand_ortho": {"mean_wmse": float(np.mean(rand_mses)), "std_wmse": float(np.std(rand_mses)), "per_seed_wmse": rand_mses},
        "complete_case_sensitivity": rrr_info,
    }
    preds = {"Vhat_te_raw": Vhat_te_raw, "p_cca_f": p_cca_f, "p_dir": p_dir, "p_pca": p_pca, "mu_v": mu_v}
    return {"2A": res_2a, "2B": res_2b, "2C": res_2c}, preds


def main():
    t0 = time.perf_counter()
    t1, anc = _run_task1()
    meta = anc["meta"]
    u_arr = np.asarray([m[0] for m in meta])
    s_arr = np.asarray([m[1] for m in meta])
    d3 = anc["d3"]
    m3 = anc["m3"]
    v0_all = anc["V0"]

    # Precompute strict pairing controls strictly inside EACH outer training worker
    outer_folds = [("U0109", "U0111"), ("U0111", "U0109")]
    pair_maps = {}
    pair_reports = {}
    common_feas = {}
    for u_tr, u_te in outer_folds:
        fkey = f"{u_tr}->{u_te}"
        ti = np.where(u_arr == u_tr)[0]
        m_ti = [meta[i] for i in ti]
        v0_ti = v0_all[ti]
        pair_maps[fkey] = {}
        pair_reports[fkey] = {}
        feas_local = np.ones(len(ti), dtype=bool)
        for ctrl in PAIR_CONTROLS:
            if ctrl == "rand_wrong":
                pair_maps[fkey][ctrl] = {}
                pair_reports[fkey][ctrl] = {}
                for sd in SEEDS:
                    pm, vm, rep = _build_pairing(m_ti, v0_ti, ctrl, seed=sd)
                    pair_maps[fkey][ctrl][sd] = pm
                    pair_reports[fkey][ctrl][str(sd)] = rep
                    feas_local &= vm
            else:
                pm, vm, rep = _build_pairing(m_ti, v0_ti, ctrl, seed=42)
                pair_maps[fkey][ctrl] = pm
                pair_reports[fkey][ctrl] = rep
                feas_local &= vm
        common_feas[fkey] = feas_local
        print(f"[Pairing {fkey}] common feasible {int(feas_local.sum())}/{len(ti)}")

    # Save pairing manifests privately
    save_pm = {}
    for fkey in pair_maps:
        fk_s = fkey.replace("->", "_to_")
        save_pm[f"{fk_s}_feas"] = common_feas[fkey]
        for ctrl in PAIR_CONTROLS:
            if ctrl == "rand_wrong":
                for sd in SEEDS:
                    save_pm[f"{fk_s}_{ctrl}_s{sd}"] = pair_maps[fkey][ctrl][sd]
            else:
                save_pm[f"{fk_s}_{ctrl}"] = pair_maps[fkey][ctrl]
    np.savez(os.path.join(MAN_DIR, "pairing_manifests.npz"), **save_pm)

    x_names = ["X0", "X1"]
    v_names = ["V0", "V1", "V2", "V3"]
    results_grid = {}
    oof_store = {}

    for xn in x_names:
        for vn in v_names:
            pkey = f"{xn}/{vn}"
            print(f"[Task 2/3] Evaluating {pkey}...")
            results_grid[pkey] = {}
            oof_store[pkey] = {}
            for ctrl in PAIR_CONTROLS:
                seeds_run = SEEDS if ctrl == "rand_wrong" else [42]
                per_seed_folds = []
                # Accumulate pooled OOF predictions for seed 42 (and average across seeds for rand_wrong)
                Vhat_pool = np.zeros_like(anc[vn])
                pcca_pool = np.zeros_like(d3)
                pdir_pool = np.zeros_like(d3)
                ppca_pool = np.zeros_like(d3)
                muv_pool = np.zeros_like(anc[vn])
                for sd in seeds_run:
                    fold_out = {}
                    Vhat_s = np.zeros_like(anc[vn])
                    pcca_s = np.zeros_like(d3)
                    pdir_s = np.zeros_like(d3)
                    ppca_s = np.zeros_like(d3)
                    muv_s = np.zeros_like(anc[vn])
                    for u_tr, u_te in outer_folds:
                        fkey = f"{u_tr}->{u_te}"
                        ti = np.where(u_arr == u_tr)[0]
                        vi = np.where(u_arr == u_te)[0]
                        feas = common_feas[fkey]
                        Xtr = anc[xn][ti][feas]
                        d3_tr = d3[ti][feas]
                        m3_tr = m3[ti][feas]
                        sess_tr = s_arr[ti][feas]
                        # Permute visual alignment inputs ONLY inside training support!
                        pm_full = pair_maps[fkey][ctrl][sd] if ctrl == "rand_wrong" else pair_maps[fkey][ctrl]
                        Vtr = anc[vn][ti][pm_full[feas]]
                        Xte = anc[xn][vi]
                        Vte = anc[vn][vi]
                        d3_te = d3[vi]
                        m3_te = m3[vi]
                        res_f, pr_f = _eval_fold_pair(
                            Xtr, Xte, Vtr, Vte, d3_tr, m3_tr, d3_te, m3_te, sess_tr,
                            compute_fixed_grid=(ctrl == "correct" and sd == 42),
                        )
                        fold_out[fkey] = res_f
                        Vhat_s[vi] = pr_f["Vhat_te_raw"]
                        pcca_s[vi] = pr_f["p_cca_f"]
                        pdir_s[vi] = pr_f["p_dir"]
                        ppca_s[vi] = pr_f["p_pca"]
                        muv_s[vi] = pr_f["mu_v"][None, :]
                    per_seed_folds.append(fold_out)
                    Vhat_pool += Vhat_s / len(seeds_run)
                    pcca_pool += pcca_s / len(seeds_run)
                    pdir_pool += pdir_s / len(seeds_run)
                    ppca_pool += ppca_s / len(seeds_run)
                    muv_pool += muv_s / len(seeds_run)

                # Pooled metrics across both outer folds (mean across seeds for rand_wrong)
                den_v = float(np.sum((anc[vn] - muv_pool) ** 2))
                pooled_mv_r2 = float(1.0 - np.sum((Vhat_pool - anc[vn]) ** 2) / max(den_v, 1e-30))
                pooled_cca_wmse = _wmse(pcca_pool, d3, m3)
                pooled_dir_wmse = _wmse(pdir_pool, d3, m3)
                pooled_pca_wmse = _wmse(ppca_pool, d3, m3)

                seed_r2s, seed_mses = [], []
                if ctrl == "rand_wrong":
                    for f_o in per_seed_folds:
                        seed_r2s.append(float(np.mean([f_o[fk]["2A"]["mv_r2"] for fk in f_o])))
                        seed_mses.append(float(np.mean([f_o[fk]["2C"]["cca_proj"]["wmse"] for fk in f_o])))

                results_grid[pkey][ctrl] = {
                    "pooled_2A_mv_r2": pooled_mv_r2,
                    "pooled_2C_cca_wmse": pooled_cca_wmse,
                    "pooled_2C_direct_x_wmse": pooled_dir_wmse,
                    "pooled_2C_pca_wmse": pooled_pca_wmse,
                    "folds_seed42": per_seed_folds[0],
                    "seed_sensitivity": (
                        {"seeds": SEEDS, "mean_fold_r2": seed_r2s, "mean_fold_cca_wmse": seed_mses}
                        if ctrl == "rand_wrong" else None
                    ),
                }
                oof_store[pkey][ctrl] = {
                    "Vhat": Vhat_pool, "pcca": pcca_pool, "pdir": pdir_pool, "muv": muv_pool,
                }

    # Task 4: Paired 30s block bootstrap (independently within worker/session, pooled recompute)
    boot_comparisons = {}
    for pkey in ["X0/V3", "X1/V3", "X0/V2", "X1/V2", "X0/V0", "X0/V1"]:
        Vtrue = anc[pkey.split("/")[1]]
        c_oof = oof_store[pkey]["correct"]
        boot_comparisons[pkey] = {}
        for ctrl in ["pose_wrong", "rand_wrong", "circ_shift"]:
            r_oof = oof_store[pkey][ctrl]
            boot_comparisons[pkey][f"correct_vs_{ctrl}_2A_mv_r2"] = _pooled_block_boot_r2(
                r_oof["Vhat"], c_oof["Vhat"], Vtrue, c_oof["muv"], meta, n_boot=1000, seed=2026
            )
            boot_comparisons[pkey][f"correct_vs_{ctrl}_2C_cca_wmse"] = _pooled_block_boot_mse(
                r_oof["pcca"], c_oof["pcca"], d3, m3, meta, n_boot=1000, seed=2026
            )

    # Save primary X0/V3 OOF arrays privately for blind verifier
    np.savez(
        os.path.join(MAN_DIR, "oof_primary_and_secondary.npz"),
        **{
            f"{pk.replace('/', '_')}_{ct}_{arrk}": oof_store[pk][ct][arrk]
            for pk in ["X0/V3", "X1/V3", "X0/V2", "X1/V2", "X0/V0", "X0/V1"]
            for ct in PAIR_CONTROLS
            for arrk in ["Vhat", "pcca", "pdir", "muv"]
        }
    )

    elapsed = time.perf_counter() - t0
    out_json = {
        "schema": "pbb4a-results-v1",
        "elapsed_sec": elapsed,
        "task1": t1,
        "pairing_reports": pair_reports,
        "results": results_grid,
        "bootstrap_paired_30s": boot_comparisons,
        "primary_predeclared": {
            "pair": "X0/V3",
            "correct_2A_mv_r2": results_grid["X0/V3"]["correct"]["pooled_2A_mv_r2"],
            "pose_wrong_2A_mv_r2": results_grid["X0/V3"]["pose_wrong"]["pooled_2A_mv_r2"],
            "delta_2A_mv_r2": boot_comparisons["X0/V3"]["correct_vs_pose_wrong_2A_mv_r2"],
            "correct_2C_cca_wmse": results_grid["X0/V3"]["correct"]["pooled_2C_cca_wmse"],
            "pose_wrong_2C_cca_wmse": results_grid["X0/V3"]["pose_wrong"]["pooled_2C_cca_wmse"],
            "delta_2C_cca_wmse": boot_comparisons["X0/V3"]["correct_vs_pose_wrong_2C_cca_wmse"],
        },
    }
    res_path = os.path.join(THIS, "CMJ_PBB4A_RESULTS.json")
    with open(res_path, "w") as f:
        json.dump(_r(out_json), f, indent=2)
    with open(os.path.join(PRIV_OUT, "results_full.json"), "w") as f:
        json.dump(out_json, f, indent=2)
    print(f"[PB-B4A DONE] elapsed={elapsed:.1f}s -> {res_path}")


if __name__ == "__main__":
    main()
