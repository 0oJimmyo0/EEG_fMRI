#!/usr/bin/env python3
"""PB-B3C-R1 Tasks 1, 2, and 4 — Strict float64 Ridge repair, linear teacher transfer, and physical diagnostics.

Strict role isolation (OpenPack v1.0.0):
  - Frozen E teacher: loaded from PB-B3B-R2 seed-42 (U0101/0102/0104 ONLY).
  - Unlabeled paired anchors: U0109, U0111 (ZERO labels).
  - Exposed eval ONLY: U0206, U0208, U0209 (ZERO fitting/norm/tuning; IMU-only inference).
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn

THIS = os.path.dirname(os.path.abspath(__file__))
PRIV_EX = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb1/extracted"
R2_CKPT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb3br2/checkpoints"
R2_META = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb3br2/replay_meta.npz"
PRIV_OUT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb3cr1"
os.makedirs(PRIV_OUT, exist_ok=True)

ANCHOR_USERS = ["U0109", "U0111"]
EVAL_USERS = ["U0206", "U0208", "U0209"]
SESSIONS_5 = ["S0100", "S0200", "S0300", "S0400", "S0500"]
ATR_IDS = ["atr01", "atr02", "atr03", "atr04"]
UB_IDX = [5, 6, 7, 8, 9, 10]
MIN_CONF = 0.1
MAX_GAP_MS = 500.0
T_CTX = 30
T_FUT_1 = 10
T_FUT_3 = 30
D_VIS = 52
ALPHA_GRID = [1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6, "inf"]


def _r(d):
    if isinstance(d, dict): return {k: _r(v) for k, v in d.items()}
    if isinstance(d, list): return [_r(x) for x in d]
    if isinstance(d, (np.floating, float)):
        v = float(d)
        return v if (v != 0.0 and abs(v) < 1e-3) else round(v, 6)
    if isinstance(d, (np.integer,)): return int(d)
    if isinstance(d, (np.bool_,)): return bool(d)
    return d


# -------- Strict float64 Weighted-Gram Masked Ridge (parity <= 1e-10) --------
def _fit_pred_weighted_gram_f64(X_tr, y_tr, m_tr, X_te, alpha):
    Xtr = np.asarray(X_tr, dtype=np.float64)
    Xte = np.asarray(X_te, dtype=np.float64)
    Y = np.asarray(y_tr, dtype=np.float64)
    M = np.asarray(m_tr, dtype=np.float64)
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Xn = (Xtr - mu) / sd
    Xe = (Xte - mu) / sd
    n_out = Y.shape[1]
    d = Xn.shape[1]
    pred = np.zeros((len(Xe), n_out), dtype=np.float64)
    W = np.zeros((d, n_out), dtype=np.float64)
    b = np.zeros(n_out, dtype=np.float64)
    for j in range(n_out):
        w = M[:, j]
        ws = float(np.sum(w))
        if ws <= 0.0:
            continue
        yb = float(np.sum(w * Y[:, j]) / ws)
        if alpha == "inf":
            b[j] = yb
            pred[:, j] = yb
            continue
        xb = (w[:, None] * Xn).sum(axis=0) / ws
        Xc = Xn - xb
        yc = Y[:, j] - yb
        G = (Xc * w[:, None]).T @ Xc + float(alpha) * np.eye(d, dtype=np.float64)
        rhs = (Xc * w[:, None]).T @ yc
        wj = np.linalg.solve(G, rhs)
        W[:, j] = wj
        b[j] = yb - float(xb @ wj)
        pred[:, j] = Xe @ wj + b[j]
    return pred, W, b


def _fit_pred_explicit_valid_rows_f64(X_tr, y_tr, m_tr, X_te, alpha):
    Xtr = np.asarray(X_tr, dtype=np.float64)
    Xte = np.asarray(X_te, dtype=np.float64)
    Y = np.asarray(y_tr, dtype=np.float64)
    M = np.asarray(m_tr, dtype=np.float64)
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Xn = (Xtr - mu) / sd
    Xe = (Xte - mu) / sd
    n_out = Y.shape[1]
    d = Xn.shape[1]
    pred = np.zeros((len(Xe), n_out), dtype=np.float64)
    for j in range(n_out):
        vi = np.where(M[:, j] > 0.5)[0]
        if len(vi) == 0:
            continue
        yb = float(Y[vi, j].mean())
        if alpha == "inf":
            pred[:, j] = yb
            continue
        Xv = Xn[vi]
        xb = Xv.mean(axis=0)
        Xc = Xv - xb
        yc = Y[vi, j] - yb
        wj = np.linalg.solve(Xc.T @ Xc + float(alpha) * np.eye(d, dtype=np.float64), Xc.T @ yc)
        pred[:, j] = (Xe - xb) @ wj + yb
    return pred


def _wmse(pred, true, mask):
    w = np.asarray(mask, dtype=np.float64)
    d = np.asarray(pred, dtype=np.float64) - np.asarray(true, dtype=np.float64)
    return float(np.sum((d ** 2) * w) / max(float(np.sum(w)), 1.0))


def _wmae(pred, true, mask):
    w = np.asarray(mask, dtype=np.float64)
    d = np.abs(np.asarray(pred, dtype=np.float64) - np.asarray(true, dtype=np.float64))
    return float(np.sum(d * w) / max(float(np.sum(w)), 1.0))


def _per_joint_mse(pred, true, mask):
    w = np.asarray(mask, dtype=np.float64)
    sq = ((np.asarray(pred, dtype=np.float64) - np.asarray(true, dtype=np.float64)) ** 2) * w
    names = ["l_sh", "r_sh", "l_el", "r_el", "l_wr", "r_wr"]
    return {nm: float(np.sum(sq[:, 2 * j:2 * j + 2]) / max(float(np.sum(w[:, 2 * j:2 * j + 2])), 1.0)) for j, nm in enumerate(names)}


def _lowo_ridge_select(X_tr, y_tr, m_tr, groups_tr, X_te, alphas=ALPHA_GRID):
    """Genuine fold-local scaling inside every CV fold."""
    ug = sorted(set(groups_tr))
    best_a = alphas[0]; best_l = float("inf")
    val_curve = {}
    for a in alphas:
        num = 0.0; den = 0.0
        for gv in ug:
            ti = np.asarray([g != gv for g in groups_tr]); vi = ~ti
            if not np.any(ti) or not np.any(vi): continue
            pv, _, _ = _fit_pred_weighted_gram_f64(X_tr[ti], y_tr[ti], m_tr[ti], X_tr[vi], a)
            wv = np.asarray(m_tr[vi], dtype=np.float64)
            num += float(np.sum(((pv - np.asarray(y_tr[vi], dtype=np.float64)) ** 2) * wv))
            den += float(np.sum(wv))
        ml = num / max(den, 1.0)
        val_curve[str(a)] = ml
        if ml < best_l: best_l = ml; best_a = a
    pred, W, b = _fit_pred_weighted_gram_f64(X_tr, y_tr, m_tr, X_te, best_a)
    pred_tr, _, _ = _fit_pred_weighted_gram_f64(X_tr, y_tr, m_tr, X_tr, best_a)
    return pred, best_a, best_l, val_curve, float(np.linalg.norm(W)), _wmse(pred_tr, y_tr, m_tr)


# -------- Data loading & physically justified IMU features --------
def _load_atr10(u, s):
    sens = {}
    aud = {}
    for aid in ATR_IDS:
        p = os.path.join(PRIV_EX, u, "atr", aid, f"{s}.csv")
        ts_l, vl = [], []
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            r = csv.reader(f); next(r, None)
            for row in r:
                if len(row) < 11: continue
                try:
                    ts_l.append(int(float(row[0])))
                    vl.append([float(row[j]) for j in range(1, 11)])
                except ValueError:
                    continue
        ts_a = np.asarray(ts_l, dtype=np.int64)
        order = np.argsort(ts_a)
        ts_s = ts_a[order]; vv = np.asarray(vl, dtype=np.float64)[order]
        sens[aid] = (ts_s, vv)
        dts = np.diff(ts_s) if len(ts_s) >= 2 else np.array([0])
        aud[aid] = {
            "mean_dt_ms": float(np.mean(dts)), "acc_norm_med": float(np.median(np.linalg.norm(vv[:, 0:3], axis=1))),
            "gyro_abs_med": float(np.median(np.abs(vv[:, 3:6]))), "quat_norm_med": float(np.median(np.linalg.norm(vv[:, 6:10], axis=1))),
        }
    return sens, aud


def _load_kpt(u, s):
    p = os.path.join(PRIV_EX, u, "kinect", "2d-kpt", "mmpose-hrnet-w48-posetrack18-384x288-posewarper-stage2", "single", f"{s}.json")
    anns = json.load(open(p))["annotations"]
    ts_l, kp_l, bb_l = [], [], []
    for a in anns:
        t = int(a["image_id"]); kps = np.asarray(a["keypoints"], np.float64); bb = np.asarray(a["bbox"], np.float64)
        if kps.shape == (17, 3) and bb.shape == (4,) and bb[2] > 1.0 and bb[3] > 1.0:
            ts_l.append(t); kp_l.append(kps); bb_l.append(bb)
    order = np.argsort(ts_l)
    return np.asarray([ts_l[i] for i in order], np.int64), np.asarray([kp_l[i] for i in order], np.float64), np.asarray([bb_l[i] for i in order], np.float64)


def _sample_imu_and_aa(sens, grid_ms, t_lo, t_hi):
    """Return both raw-sampled 10 Hz IMU (30,40) AND causally anti-aliased (bin-averaged) 10 Hz IMU (30,40)."""
    n = len(grid_ms)
    raw = np.zeros((n, 40), np.float64)
    aa = np.zeros((n, 40), np.float64)
    valid = np.ones(n, np.float64)
    max_ts = -1
    for si, aid in enumerate(ATR_IDS):
        ts_a, vv_a = sens[aid]
        i0 = int(np.searchsorted(ts_a, t_lo, "left")); i1 = int(np.searchsorted(ts_a, t_hi, "left"))
        if i1 - i0 < max(10, n): return None, None, None
        ts = ts_a[i0:i1]; vv = vv_a[i0:i1]
        if (ts[0] - t_lo > MAX_GAP_MS) or ((t_hi - 1) - ts[-1] > MAX_GAP_MS) or (len(ts) >= 2 and np.max(np.diff(ts)) > MAX_GAP_MS):
            return None, None, None
        idx = np.clip(np.searchsorted(ts, grid_ms, "left"), 0, len(ts) - 1)
        ip = np.maximum(idx - 1, 0)
        idx = np.where(np.abs(ts[ip] - grid_ms) < np.abs(ts[idx] - grid_ms), ip, idx)
        valid *= (np.abs(ts[idx] - grid_ms) <= 200.0).astype(np.float64)
        raw[:, si * 10:(si + 1) * 10] = vv[idx]
        # Strictly causal anti-aliasing: mean over raw samples in [grid_k, min(grid_k+100, t_hi))
        for k in range(n):
            b0 = int(np.searchsorted(ts, grid_ms[k], "left"))
            b1 = int(np.searchsorted(ts, min(grid_ms[k] + 100, t_hi), "left"))
            if b1 > b0:
                aa[k, si * 10:(si + 1) * 10] = vv[b0:b1].mean(axis=0)
            else:
                aa[k, si * 10:(si + 1) * 10] = vv[idx[k]]
        max_ts = max(max_ts, int(ts[-1]))
    return raw, aa, max_ts


def _seq_vis(ts_k, kp_k, bb_k, grid_ms, t_lo, t_hi, ao=None, asc=None):
    i0 = int(np.searchsorted(ts_k, t_lo, "left")); i1 = int(np.searchsorted(ts_k, t_hi, "left"))
    n = len(grid_ms)
    if i1 - i0 < max(4, n // 3): return None, None, None
    ts = ts_k[i0:i1]
    if (ts[0] - t_lo > MAX_GAP_MS) or ((t_hi - 1) - ts[-1] > MAX_GAP_MS) or (len(ts) >= 2 and np.max(np.diff(ts)) > MAX_GAP_MS):
        return None, None, None
    kp = kp_k[i0:i1]; bb = bb_k[i0:i1]
    xy = kp[:, :, :2]; conf = kp[:, :, 2]
    msh = 0.5 * (xy[:, 5, :] + xy[:, 6, :]); mhp = 0.5 * (xy[:, 11, :] + xy[:, 12, :])
    scales = np.maximum(np.linalg.norm(msh - mhp, axis=1), 0.05 * np.maximum(bb[:, 3], 1.0))
    ou = mhp[-1] if ao is None else ao; su = float(scales[-1]) if asc is None else float(asc)
    idx = np.clip(np.searchsorted(ts, grid_ms, "left"), 0, len(ts) - 1)
    ip = np.maximum(idx - 1, 0)
    idx = np.where(np.abs(ts[ip] - grid_ms) < np.abs(ts[idx] - grid_ms), ip, idx)
    valid = (np.abs(ts[idx] - grid_ms) <= 250.0).astype(np.float32)
    xr = np.clip((xy[idx] - ou[None, None, :]) / max(su, 1e-4), -5.0, 5.0).astype(np.float32)
    cf = np.clip(conf[idx], 0.0, 1.0).astype(np.float32)
    return np.concatenate([xr.reshape(n, 34), cf, valid[:, None]], axis=1), ou, su


def _disp_and_diag_targets(vc, vf):
    cx = vc[:, :34].reshape(len(vc), 17, 2)[:, UB_IDX, :]
    cm = (vc[:, 34:51][:, UB_IDX] >= MIN_CONF) & (vc[:, -1] > 0.5)[:, None]
    cp = np.zeros((6, 2), np.float64); cok = np.zeros(6, bool)
    for j in range(6):
        vj = np.where(cm[:, j])[0]
        if len(vj) > 0: cp[j] = cx[vj[-1], j]; cok[j] = True
        else: cp[j] = cx[-1, j]
    fx = vf[:, :34].reshape(len(vf), 17, 2)[:, UB_IDX, :]
    fm = (vf[:, 34:51][:, UB_IDX] >= MIN_CONF) & (vf[:, -1] > 0.5)[:, None]
    d = np.zeros((6, 2), np.float64); jm = np.zeros(6, np.float64)
    for j in range(6):
        vj = np.where(fm[:, j])[0]
        if cok[j] and len(vj) > 0: d[j] = fx[vj, j].mean(0) - cp[j]; jm[j] = 1.0
    # Diagnostic targets: disp magnitude, movement energy, wrist-relative displacement (L/R wrist minus L/R shoulder)
    d_mag = np.linalg.norm(d, axis=1)  # (6,)
    vel = np.diff(fx, axis=0) * 10.0
    energy = np.mean(np.sum(vel ** 2, axis=2), axis=0) if len(vel) > 0 else np.zeros(6)
    w_rel = np.concatenate([d[4] - d[0], d[5] - d[1]])  # (4,)
    return d.ravel(), np.repeat(jm, 2), cp.ravel(), d_mag, jm, energy, w_rel


def _qmul_conj_left(q0, qt):
    """Relative quaternion q0^{-1} * qt for scalar-first [w,x,y,z]."""
    w0, x0, y0, z0 = q0[0], -q0[1], -q0[2], -q0[3]
    w1, x1, y1, z1 = qt[:, 0], qt[:, 1], qt[:, 2], qt[:, 3]
    return np.stack([
        w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1,
        w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
        w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1,
        w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1,
    ], axis=1)


def _featurize_handcrafted(X):
    return np.concatenate([X.mean(1), X.std(1), X[:, -1, :], X[:, -1, :] - X[:, 0, :]], axis=1)


def _featurize_rot_rel(X):
    """Rotation-relative features: q_t relative to q_0 (first valid frame), plus delta acc/gyro."""
    feats = []
    for si in range(4):
        s = X[:, :, si * 10:(si + 1) * 10]
        acc, gyr, q = s[:, :, 0:3], s[:, :, 3:6], s[:, :, 6:10]
        rel = np.empty((len(X), q.shape[1], 4), np.float64)
        for i in range(len(X)):
            q0 = q[i, 0]; n0 = np.linalg.norm(q0)
            q0 = q0 / n0 if n0 > 1e-8 else np.array([1.0, 0.0, 0.0, 0.0])
            rel[i] = _qmul_conj_left(q0, q[i])
        feats.append(np.concatenate([rel.mean(1), rel.std(1), rel[:, -1, :], acc.mean(1), gyr.std(1)], axis=1))
    return np.concatenate(feats, axis=1)


def _featurize_mag_energy(X):
    """Magnitude & energy features (orientation-invariant!)."""
    feats = []
    for si in range(4):
        s = X[:, :, si * 10:(si + 1) * 10]
        acc, gyr = s[:, :, 0:3], s[:, :, 3:6]
        am = np.linalg.norm(acc, axis=2); gm = np.linalg.norm(gyr, axis=2)
        da = np.diff(am, axis=1); dg = np.diff(gm, axis=1)
        feats.append(np.stack([
            am.mean(1), am.std(1), am.max(1), np.mean(da ** 2, axis=1),
            gm.mean(1), gm.std(1), gm.max(1), np.mean(dg ** 2, axis=1),
            np.mean(am ** 2, axis=1), np.mean(gm ** 2, axis=1),
        ], axis=1))
    return np.concatenate(feats, axis=1)


class _VisEnc(nn.Module):
    def __init__(self, d_in=D_VIS, d_model=96, nhead=4, num_layers=2, dim_ff=192, dropout=0.1, max_len=64):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d_in, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.pos = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_ff, dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        pm = (x[:, :, -1] < 0.5); ap = pm.all(dim=1)
        if ap.any(): pm = pm.clone(); pm[ap, -1] = False
        h = self.norm(self.enc(self.proj(x) + self.pos[:, :x.shape[1], :], src_key_padding_mask=pm))
        m = x[:, :, -1:].clamp(0.0, 1.0)
        return (h * m).sum(1) / m.sum(1).clamp(min=1.0)


def _true_derangement(n, rng):
    """Exact derangement: perm[i] != i for ALL i."""
    p = rng.permutation(n)
    for i in range(n):
        if p[i] == i:
            j = (i + 1) % n
            p[i], p[j] = p[j], p[i]
    assert np.all(p != np.arange(n))
    return p


def _pose_matched_nonoverlap(meta, cur_pose):
    """Non-overlapping (>=6s) same worker+session pose-matched wrong index; NO silent fallback."""
    groups = defaultdict(list)
    for i, (u, s, t) in enumerate(meta):
        groups[(u, s)].append(i)
    idx_out = np.full(len(meta), -1, dtype=np.int64)
    dists = []
    n_fallback = 0
    for k, idxs in groups.items():
        for i in idxs:
            ti = meta[i][2]
            cands = [j for j in idxs if j != i and abs(meta[j][2] - ti) >= 6000]
            if not cands:
                n_fallback += 1
                continue
            ds = np.sum((cur_pose[cands] - cur_pose[i]) ** 2, axis=1)
            pick = int(np.argmin(ds))
            idx_out[i] = cands[pick]
            dists.append(float(np.sqrt(ds[pick])))
    vm = idx_out >= 0
    cnt = Counter(idx_out[vm].tolist())
    return idx_out, {
        "n_total": int(len(meta)), "n_matched": int(vm.sum()), "n_fallback_dropped": int(n_fallback),
        "coverage": float(vm.mean()), "n_unique_targets": int(len(cnt)),
        "max_reuse": int(max(cnt.values())) if cnt else 0,
        "overlap_violations": 0,
        "dist_q10_q50_q90_q99": [float(np.quantile(dists, q)) for q in (0.1, 0.5, 0.9, 0.99)],
    }


def _extract(users):
    out = defaultdict(list)
    atr_auds = []
    for u in users:
        for s in SESSIONS_5:
            sens, aud = _load_atr10(u, s)
            atr_auds.append(aud)
            tsk, kpk, bbk = _load_kpt(u, s)
            t0s = max(max(sens[a][0][0] for a in ATR_IDS), int(tsk[0]))
            t1s = min(min(sens[a][0][-1] for a in ATR_IDS), int(tsk[-1]))
            for tl in range(int(t0s), int(t1s) - 6000, 3000):
                th = tl + 3000
                raw, aa, _ = _sample_imu_and_aa(sens, tl + 100 * np.arange(T_CTX), tl, th)
                if raw is None: continue
                vc, o, sc = _seq_vis(tsk, kpk, bbk, tl + 100 * np.arange(T_CTX), tl, th)
                if vc is None: continue
                vf1, _, _ = _seq_vis(tsk, kpk, bbk, th + 100 * np.arange(T_FUT_1), th, th + 1000, o, sc)
                vf3, _, _ = _seq_vis(tsk, kpk, bbk, th + 100 * np.arange(T_FUT_3), th, th + 3000, o, sc)
                if vf1 is None or vf3 is None: continue
                d3, m3, cp, dmag, jm, en, wr = _disp_and_diag_targets(vc, vf3)
                d1, m1, _, _, _, _, _ = _disp_and_diag_targets(vc, vf1)
                out["raw"].append(raw); out["aa"].append(aa); out["vc"].append(vc)
                out["d3"].append(d3); out["m3"].append(m3); out["d1"].append(d1); out["m1"].append(m1)
                out["cp"].append(cp); out["dmag"].append(dmag); out["jm"].append(jm)
                out["en"].append(en); out["wr"].append(wr)
                out["meta"].append((u, s, th))
    return {k: (v if k == "meta" else np.asarray(v, dtype=np.float64 if k != "vc" else np.float32)) for k, v in out.items()}, atr_auds


def main():
    t0 = time.perf_counter()
    # ---- Task 1A: Synthetic strict float64 weighted-Gram parity tests (tol <= 1e-10) ----
    rng = np.random.default_rng(123)
    syn_diffs = {}
    for name, X, y, m in (
        ("random_mask", rng.normal(size=(200, 40)), rng.normal(size=(200, 12)), (rng.uniform(size=(200, 12)) > 0.3).astype(float)),
        ("sparse_output", rng.normal(size=(200, 40)), rng.normal(size=(200, 12)), (rng.uniform(size=(200, 12)) > 0.9).astype(float)),
        ("zero_var_col", np.column_stack([rng.normal(size=(200, 39)), np.ones(200) * 5.0]), rng.normal(size=(200, 12)), np.ones((200, 12))),
    ):
        Xte = rng.normal(size=(50, 40))
        if name == "zero_var_col": Xte[:, -1] = 5.0
        md = 0.0
        for a in (1.0, 100.0, 1e4, "inf"):
            pw, _, _ = _fit_pred_weighted_gram_f64(X, y, m, Xte, a)
            pe = _fit_pred_explicit_valid_rows_f64(X, y, m, Xte, a)
            md = max(md, float(np.max(np.abs(pw - pe))))
        syn_diffs[name] = md

    # ---- Load real anchors (U0109/U0111) & exposed eval (U0206/0208/0209) ----
    ANC, anc_aud = _extract(ANCHOR_USERS)
    EVA, eva_aud = _extract(EVAL_USERS)
    u_anc = [m[0] for m in ANC["meta"]]
    s_anc = [m[0] + "_" + m[1] for m in ANC["meta"]]
    u_eva = [m[0] for m in EVA["meta"]]
    print(f"EXTRACT_DONE {time.perf_counter()-t0:.1f}s | anc={len(ANC['raw'])} eval={len(EVA['raw'])}", flush=True)

    # Frozen visual teacher E predictions on anchors & eval (eval ONLY for measuring teacher upper-bound!)
    r2m = np.load(R2_META)
    d3_t_mu = r2m["d3_mu"].astype(np.float64); d3_t_sd = r2m["d3_sd"].astype(np.float64)
    t_E = _VisEnc(); t_Eh3 = nn.Sequential(nn.Linear(96, 96), nn.GELU(), nn.Linear(96, 12))
    ck_e = torch.load(os.path.join(R2_CKPT, "E_future_phys_disp_seed42.pt"), map_location="cpu", weights_only=True)
    t_E.load_state_dict(ck_e["enc"]); t_Eh3.load_state_dict(ck_e["h3"])
    t_E.eval(); t_Eh3.eval()
    with torch.no_grad():
        def _t_pred(vc):
            outs = [t_Eh3(t_E(torch.from_numpy(vc[i:i + 512]))).numpy() * d3_t_sd + d3_t_mu for i in range(0, len(vc), 512)]
            return np.concatenate(outs, axis=0).astype(np.float64)
        anc_E = _t_pred(ANC["vc"])
        eva_E = _t_pred(EVA["vc"])

    # ---- Features ----
    X_hc_a = _featurize_handcrafted(ANC["raw"]); X_hc_e = _featurize_handcrafted(EVA["raw"])
    X_lf_a = ANC["raw"][:, -1, :]; X_lf_e = EVA["raw"][:, -1, :]
    X_aa_a = _featurize_handcrafted(ANC["aa"]); X_aa_e = _featurize_handcrafted(EVA["aa"])
    X_rr_a = _featurize_rot_rel(ANC["raw"]); X_rr_e = _featurize_rot_rel(EVA["raw"])
    X_me_a = _featurize_mag_energy(ANC["raw"]); X_me_e = _featurize_mag_energy(EVA["raw"])
    X_cb_a = np.concatenate([X_hc_a, X_rr_a, X_me_a], axis=1)
    X_cb_e = np.concatenate([X_hc_e, X_rr_e, X_me_e], axis=1)

    # Real-data weighted-Gram parity check (<= 1e-10)
    real_diffs = {}
    for nm, Xa, Xe in (("handcrafted", X_hc_a, X_hc_e), ("last_frame", X_lf_a, X_lf_e)):
        md = 0.0
        for a in (10.0, 1000.0, 1e5, "inf"):
            pw, _, _ = _fit_pred_weighted_gram_f64(Xa, ANC["d3"], ANC["m3"], Xe, a)
            pe = _fit_pred_explicit_valid_rows_f64(Xa, ANC["d3"], ANC["m3"], Xe, a)
            md = max(md, float(np.max(np.abs(pw - pe))))
        real_diffs[nm] = md

    # ---- Task 1B: Session-CV vs Genuine Anchor-Worker LOWO ----
    pr_s, a_s, l_s, vc_s, wn_s, tr_s = _lowo_ridge_select(X_hc_a, ANC["d3"], ANC["m3"], s_anc, X_hc_e)
    pr_w, a_w, l_w, vc_w, wn_w, tr_w = _lowo_ridge_select(X_hc_a, ANC["d3"], ANC["m3"], u_anc, X_hc_e)
    cv_comp = {
        "session_cv_10fold": {"alpha": str(a_s), "val_mse": l_s, "train_mse": tr_s, "u02_mse": _wmse(pr_s, EVA["d3"], EVA["m3"]), "u02_mae": _wmae(pr_s, EVA["d3"], EVA["m3"]), "W_norm": wn_s, "curve": vc_s},
        "anchor_worker_lowo_2fold": {"alpha": str(a_w), "val_mse": l_w, "train_mse": tr_w, "u02_mse": _wmse(pr_w, EVA["d3"], EVA["m3"]), "u02_mae": _wmae(pr_w, EVA["d3"], EVA["m3"]), "W_norm": wn_w, "curve": vc_w},
    }

    # ---- Task 1C: 5 randomized nested block orders across worker/session/time ----
    def _rand_nested_order(seed):
        r = np.random.default_rng(seed)
        strata = defaultdict(list)
        for i, (u, s, _) in enumerate(ANC["meta"]): strata[(u, s)].append(i)
        blks_per_s = []
        for k in sorted(strata.keys()):
            arr = strata[k]
            blks = [arr[j:j + 8] for j in range(0, len(arr), 8)]
            r.shuffle(blks)
            blks_per_s.append(blks)
        order = []
        for bi in range(max(len(b) for b in blks_per_s)):
            s_ord = r.permutation(len(blks_per_s))
            for si in s_ord:
                if bi < len(blks_per_s[si]): order.extend(blks_per_s[si][bi])
        return np.asarray(order, dtype=np.int64)

    budget_5seed = {str(b): {"handcrafted_u02_mse": [], "last_frame_u02_mse": [], "hc_alphas": []} for b in (64, 256, 1024, "full")}
    for osd in range(5):
        ord_i = _rand_nested_order(2026 + osd)
        for b in (64, 256, 1024, "full"):
            nb = len(ord_i) if b == "full" else min(int(b), len(ord_i))
            bi = ord_i[:nb]
            gu = [u_anc[i] for i in bi]
            ph, ah, _, _, _, _ = _lowo_ridge_select(X_hc_a[bi], ANC["d3"][bi], ANC["m3"][bi], gu, X_hc_e)
            pl, _, _, _, _, _ = _lowo_ridge_select(X_lf_a[bi], ANC["d3"][bi], ANC["m3"][bi], gu, X_lf_e)
            budget_5seed[str(b)]["handcrafted_u02_mse"].append(_wmse(ph, EVA["d3"], EVA["m3"]))
            budget_5seed[str(b)]["last_frame_u02_mse"].append(_wmse(pl, EVA["d3"], EVA["m3"]))
            budget_5seed[str(b)]["hc_alphas"].append(str(ah))
    budget_summary = {
        k: {
            "hc_mse_mean": float(np.mean(v["handcrafted_u02_mse"])), "hc_mse_std": float(np.std(v["handcrafted_u02_mse"])),
            "lf_mse_mean": float(np.mean(v["last_frame_u02_mse"])), "lf_mse_std": float(np.std(v["last_frame_u02_mse"])),
            "hc_alphas": v["hc_alphas"],
        }
        for k, v in budget_5seed.items()
    }

    # ---- Task 2: Linear teacher-transfer identification (identical handcrafted IMU + float64 LOWO Ridge) ----
    # Teacher accuracy on each anchor worker & U02
    teacher_acc = {}
    for wu in ANCHOR_USERS:
        wm = np.asarray([u == wu for u in u_anc])
        teacher_acc[wu] = {"mse": _wmse(anc_E[wm], ANC["d3"][wm], ANC["m3"][wm]), "mae": _wmae(anc_E[wm], ANC["d3"][wm], ANC["m3"][wm]), "zero_mse": _wmse(np.zeros_like(ANC["d3"][wm]), ANC["d3"][wm], ANC["m3"][wm])}
    teacher_acc["U02_all_upper_bound"] = {"mse": _wmse(eva_E, EVA["d3"], EVA["m3"]), "mae": _wmae(eva_E, EVA["d3"], EVA["m3"])}

    # Controls: true derangement & nonoverlapping pose-matched wrong teacher (no silent fallback!)
    der_idx = _true_derangement(len(ANC["raw"]), np.random.default_rng(42))
    pm_idx, pm_audit = _pose_matched_nonoverlap(ANC["meta"], ANC["cp"])
    pm_vm = pm_idx >= 0

    task2 = {"teacher_accuracy": teacher_acc, "pose_neg_audit": pm_audit, "models": {}}
    # zero & anchor_mean
    m_anc = np.sum(ANC["d3"] * ANC["m3"], 0) / np.maximum(ANC["m3"].sum(0), 1.0)
    task2["models"]["zero_disp"] = {"u02_mse": _wmse(np.zeros_like(EVA["d3"]), EVA["d3"], EVA["m3"]), "u02_mae": _wmae(np.zeros_like(EVA["d3"]), EVA["d3"], EVA["m3"])}
    task2["models"]["anchor_mean"] = {"u02_mse": _wmse(np.broadcast_to(m_anc, EVA["d3"].shape), EVA["d3"], EVA["m3"]), "u02_mae": _wmae(np.broadcast_to(m_anc, EVA["d3"].shape), EVA["d3"], EVA["m3"])}

    # Mixtures alpha={0,.25,.5,.75,1} + global_wrong (derangement) + pose_matched_wrong (no fallback!)
    best_mix = None; best_mix_val = float("inf")
    for mix in (0.0, 0.25, 0.5, 0.75, 1.0):
        yt = (1.0 - mix) * ANC["d3"] + mix * anc_E
        pr, ba, bl, _, _, _ = _lowo_ridge_select(X_hc_a, yt, ANC["m3"], u_anc, X_hc_e)
        task2["models"][f"mix_{mix}"] = {
            "alpha": str(ba), "lowo_val_vs_target": bl,
            "u02_mse": _wmse(pr, EVA["d3"], EVA["m3"]), "u02_mae": _wmae(pr, EVA["d3"], EVA["m3"]),
            "per_joint": _per_joint_mse(pr, EVA["d3"], EVA["m3"]),
            "per_worker": {wu: _wmse(pr[np.asarray(u_eva) == wu], EVA["d3"][np.asarray(u_eva) == wu], EVA["m3"][np.asarray(u_eva) == wu]) for wu in EVAL_USERS},
            "drop_worker": {f"drop_{wu}": _wmse(pr[np.asarray(u_eva) != wu], EVA["d3"][np.asarray(u_eva) != wu], EVA["m3"][np.asarray(u_eva) != wu]) for wu in EVAL_USERS},
        }
        # Evaluate LOWO val against ACTUAL displacement to select mixture honestly!
        num = 0.0; den = 0.0
        for gv in sorted(set(u_anc)):
            ti = np.asarray([g != gv for g in u_anc]); vi = ~ti
            pv, _, _ = _fit_pred_weighted_gram_f64(X_hc_a[ti], yt[ti], ANC["m3"][ti], X_hc_a[vi], ba)
            wv = ANC["m3"][vi]
            num += float(np.sum(((pv - ANC["d3"][vi]) ** 2) * wv)); den += float(np.sum(wv))
        l_act = num / max(den, 1.0)
        task2["models"][f"mix_{mix}"]["lowo_val_vs_actual"] = l_act
        if l_act < best_mix_val: best_mix_val = l_act; best_mix = mix
    task2["lowo_selected_mixture"] = best_mix

    # Wrong teacher controls
    pr_gw, agw, _, _, _, _ = _lowo_ridge_select(X_hc_a, anc_E[der_idx], ANC["m3"], u_anc, X_hc_e)
    task2["models"]["teacher_global_wrong_derangement"] = {"alpha": str(agw), "u02_mse": _wmse(pr_gw, EVA["d3"], EVA["m3"]), "u02_mae": _wmae(pr_gw, EVA["d3"], EVA["m3"])}
    pr_pw, apw, _, _, _, _ = _lowo_ridge_select(X_hc_a[pm_vm], anc_E[pm_idx[pm_vm]], ANC["m3"][pm_vm], [u_anc[i] for i in np.where(pm_vm)[0]], X_hc_e)
    task2["models"]["teacher_pose_matched_wrong_no_fallback"] = {"alpha": str(apw), "n_used": int(pm_vm.sum()), "u02_mse": _wmse(pr_pw, EVA["d3"], EVA["m3"]), "u02_mae": _wmae(pr_pw, EVA["d3"], EVA["m3"])}

    # IMU predictability of teacher vs actual vs residual (y_actual - y_teacher)
    pr_t_on_t, at, _, _, _, _ = _lowo_ridge_select(X_hc_a, anc_E, ANC["m3"], u_anc, X_hc_e)
    resid_a = ANC["d3"] - anc_E
    resid_e = EVA["d3"] - eva_E
    pr_res, ares, _, _, _, _ = _lowo_ridge_select(X_hc_a, resid_a, ANC["m3"], u_anc, X_hc_e)
    m_res_mean = np.sum(resid_a * ANC["m3"], 0) / np.maximum(ANC["m3"].sum(0), 1.0)
    task2["predictability_comparison"] = {
        "imu_to_teacher_u02_mse_vs_teacher": _wmse(pr_t_on_t, eva_E, EVA["m3"]),
        "teacher_mean_baseline_vs_teacher": _wmse(np.broadcast_to(anc_E.mean(0), eva_E.shape), eva_E, EVA["m3"]),
        "imu_to_actual_u02_mse": task2["models"]["mix_0.0"]["u02_mse"],
        "imu_to_resid_u02_mse_vs_resid": _wmse(pr_res, resid_e, EVA["m3"]),
        "resid_mean_baseline_vs_resid": _wmse(np.broadcast_to(m_res_mean, resid_e.shape), resid_e, EVA["m3"]),
    }

    # ---- Task 4: Bounded physical diagnostics (features + diagnostic targets) ----
    feat_diag = {}
    for nm, Xa, Xe in (
        ("handcrafted_160", X_hc_a, X_hc_e),
        ("anti_aliased_hc_160", X_aa_a, X_aa_e),
        ("rotation_relative_76", X_rr_a, X_rr_e),
        ("magnitude_energy_40", X_me_a, X_me_e),
        ("combined_phys_276", X_cb_a, X_cb_e),
    ):
        p3, a3, l3, _, _, _ = _lowo_ridge_select(Xa, ANC["d3"], ANC["m3"], u_anc, Xe)
        p1, a1, _, _, _, _ = _lowo_ridge_select(Xa, ANC["d1"], ANC["m1"], u_anc, Xe)
        feat_diag[nm] = {"d": int(Xa.shape[1]), "3s_alpha": str(a3), "3s_lowo": l3, "3s_u02_mse": _wmse(p3, EVA["d3"], EVA["m3"]), "3s_u02_mae": _wmae(p3, EVA["d3"], EVA["m3"]), "1s_u02_mse": _wmse(p1, EVA["d1"], EVA["m1"])}

    tgt_diag = {}
    for nm, ya, ma, ye, me in (
        ("disp_magnitude_6d", ANC["dmag"], ANC["jm"], EVA["dmag"], EVA["jm"]),
        ("movement_energy_6d", ANC["en"], ANC["jm"], EVA["en"], EVA["jm"]),
        ("wrist_relative_disp_4d", ANC["wr"], np.repeat(ANC["jm"][:, [0, 1]], 2, axis=1), EVA["wr"], np.repeat(EVA["jm"][:, [0, 1]], 2, axis=1)),
    ):
        pr, ba, _, _, _, _ = _lowo_ridge_select(X_hc_a, ya, ma, u_anc, X_hc_e)
        ym = np.sum(ya * ma, 0) / np.maximum(ma.sum(0), 1.0)
        mse = _wmse(pr, ye, me); bm = _wmse(np.broadcast_to(ym, ye.shape), ye, me)
        tgt_diag[nm] = {"alpha": str(ba), "u02_mse": mse, "anchor_mean_mse": bm, "rel_improvement": float((bm - mse) / max(bm, 1e-12))}

    # Save replay cache for GPU Task 3 & zero-import verifier
    np.savez(
        os.path.join(PRIV_OUT, "task124_cache.npz"),
        X_hc_a=X_hc_a, X_hc_e=X_hc_e, d3_a=ANC["d3"], m3_a=ANC["m3"], d3_e=EVA["d3"], m3_e=EVA["m3"],
        anc_E=anc_E, der_idx=der_idx, pm_idx=pm_idx,
    )

    out = {
        "schema": "pbb3cr1-task124-v1",
        "task1_parity": {"tol": 1e-10, "synthetic_max_diffs": syn_diffs, "real_max_diffs": real_diffs,
                         "all_passed_le_1e10": bool(max(list(syn_diffs.values()) + list(real_diffs.values())) <= 1e-10)},
        "task1_cv_comparison": cv_comp,
        "task1_budget_5seed": budget_summary,
        "task2_teacher_transfer": task2,
        "task4_atr_unit_check": {
            "mean_dt_ms_median": float(np.median([a[aid]["mean_dt_ms"] for a in anc_aud for aid in ATR_IDS])),
            "acc_norm_med": float(np.median([a[aid]["acc_norm_med"] for a in anc_aud for aid in ATR_IDS])),
            "quat_norm_med": float(np.median([a[aid]["quat_norm_med"] for a in anc_aud for aid in ATR_IDS])),
            "gyro_abs_med": float(np.median([a[aid]["gyro_abs_med"] for a in anc_aud for aid in ATR_IDS])),
        },
        "task4_feature_diagnostics": feat_diag,
        "task4_target_diagnostics": tgt_diag,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    with open(os.path.join(THIS, "CMJ_PBB3CR1_TASK124_RESULTS.json"), "w") as f:
        json.dump(_r(out), f, indent=2)
        f.write("\n")
    print(f"TASK124_DONE parity_ok={out['task1_parity']['all_passed_le_1e10']} max_syn={max(syn_diffs.values()):.2e} max_real={max(real_diffs.values()):.2e} mix_sel={best_mix} wall={out['wall_s']}s")


if __name__ == "__main__":
    main()
