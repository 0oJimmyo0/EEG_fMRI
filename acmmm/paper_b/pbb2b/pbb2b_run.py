#!/usr/bin/env python3
"""PB-B2B — Predictive capability and underestimation audit.

Retrospective development on exposed workers ONLY (OpenPack v1.0.0).
Zero access to anchors, IMU-only, or sealed workers. Zero neural training.
Preserves PB-B2A-R2 V3 untouched.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp
from scipy.stats import rankdata

THIS = os.path.dirname(os.path.abspath(__file__))
PBB2A_DIR = os.path.join(os.path.dirname(THIS), "pbb2a")
PRIV_EX = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb1/extracted"
PRIV_OUT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb2b"
os.makedirs(PRIV_OUT, exist_ok=True)
sys.path.insert(0, PBB2A_DIR)

import pbb2a_run as H

SEEDS = [42, 1027, 3407, 67, 666]
N_PERM = 1000
MAX_KPT_GAP_MS = 500.0
MAX_ATR_GAP_MS = 200.0
COARSE_TIME_EDGES = [0.0, 60.0, 120.0, 1e9]
WORKER_PAIRS = [("U0206", "U0208"), ("U0206", "U0209"), ("U0208", "U0209")]


def _coarse_bin(v: float) -> int:
    for i in range(len(COARSE_TIME_EDGES) - 1):
        if COARSE_TIME_EDGES[i] <= v < COARSE_TIME_EDGES[i + 1]:
            return i
    return len(COARSE_TIME_EDGES) - 2


def _tie_aware_rank(a: np.ndarray) -> np.ndarray:
    return rankdata(a, method="average")


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    ac = a - a.mean()
    bc = b - b.mean()
    da = float(np.sqrt(np.dot(ac, ac)))
    db = float(np.sqrt(np.dot(bc, bc)))
    if da <= 1e-15 or db <= 1e-15:
        return 0.0
    return float(np.dot(ac, bc) / (da * db))


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return 0.0
    return _pearson(_tie_aware_rank(a), _tie_aware_rank(b))


def _holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for k, idx in enumerate(order):
        val = (m - k) * pvals[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return [float(x) for x in adj]


# ---------- Raw I/O with pre-sort timestamp audits ----------

def _load_op1hz(u: str, s: str):
    assert u in H.PERMITTED and u not in H.FORBIDDEN
    p = os.path.join(PRIV_EX, u, "annotation", "openpack-operations-1hz", f"{s}.csv")
    rows = []
    with open(p, "r", encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            try:
                rows.append((int(float(r["unixtime"])), int(float(r["box"])), int(float(r["id"]))))
            except (KeyError, ValueError):
                continue
    rows.sort(key=lambda x: x[0])
    return rows


def _extract_runs(rows):
    runs = []
    box_start = {}
    cur = None
    nsb = False
    for t_ms, box, op in rows:
        if op in H.NULL_IDS or op not in H.OP_TO_IDX:
            if cur is not None:
                runs.append(cur)
                cur = None
            nsb = True
            continue
        if box not in box_start:
            box_start[box] = t_ms
        if cur is not None and cur[0] == op and cur[1] == box and not nsb:
            cur = (cur[0], cur[1], cur[2], t_ms, cur[4] + 1, cur[5])
        else:
            if cur is not None:
                runs.append(cur)
            cur = (op, box, t_ms, t_ms, 1, max(0.0, (t_ms - box_start[box]) / 1000.0))
        nsb = False
    if cur is not None:
        runs.append(cur)
    return runs


def _load_kpt(u: str, s: str):
    assert u in H.PERMITTED and u not in H.FORBIDDEN
    p = os.path.join(PRIV_EX, u, "kinect", "2d-kpt", "mmpose-hrnet-w48-posetrack18-384x288-posewarper-stage2", "single", f"{s}.json")
    anns = json.load(open(p))["annotations"]
    ts_l, kp_l, bb_l = [], [], []
    for a in anns:
        t = int(a["image_id"])
        kps = np.asarray(a["keypoints"], dtype=np.float64)
        bb = np.asarray(a["bbox"], dtype=np.float64)
        if kps.shape == (17, 3) and bb.shape == (4,) and bb[2] > 1.0 and bb[3] > 1.0:
            ts_l.append(t); kp_l.append(kps); bb_l.append(bb)
    order = np.argsort(ts_l)
    return (
        np.asarray([ts_l[i] for i in order], dtype=np.int64),
        np.asarray([kp_l[i] for i in order], dtype=np.float64),
        np.asarray([bb_l[i] for i in order], dtype=np.float64),
    )


def _load_atr(u: str, s: str):
    assert u in H.U02_USERS and u not in H.FORBIDDEN
    sens = {}
    for aid in ("atr01", "atr02", "atr03", "atr04"):
        p = os.path.join(PRIV_EX, u, "atr", aid, f"{s}.csv")
        ts_l, vl = [], []
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            r = csv.reader(f); next(r, None)
            for row in r:
                if len(row) < 7:
                    continue
                try:
                    ts_l.append(int(float(row[0])))
                    vl.append([float(row[j]) for j in range(1, 7)])
                except ValueError:
                    continue
        order = np.argsort(ts_l)
        sens[aid] = (
            np.asarray([ts_l[i] for i in order], dtype=np.int64),
            np.asarray([vl[i] for i in order], dtype=np.float64),
        )
    return sens


# ---------- Feature Ladder F0, F1, F2, F3 (strictly causal) ----------

def _body_rel_coords(kp: np.ndarray, bb: np.ndarray):
    """COCO-17 body-relative coordinates centered at mid-hip, scaled by torso length."""
    xy = kp[:, :, :2]  # (n, 17, 2)
    mid_sh = 0.5 * (xy[:, 5, :] + xy[:, 6, :])
    mid_hp = 0.5 * (xy[:, 11, :] + xy[:, 12, :])
    torso = np.linalg.norm(mid_sh - mid_hp, axis=1)
    scale = np.maximum(torso, 0.05 * np.maximum(bb[:, 3], 1.0))
    xr = (xy - mid_hp[:, None, :]) / scale[:, None, None]
    return xr, kp[:, :, 2], mid_sh, mid_hp, scale


def _cos_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    na = np.linalg.norm(a, axis=-1)
    nb = np.linalg.norm(b, axis=-1)
    den = np.maximum(na * nb, 1e-8)
    return np.clip(np.sum(a * b, axis=-1) / den, -1.0, 1.0)


def _lag1_autocorr(x: np.ndarray) -> float:
    if len(x) < 3:
        return 0.0
    xc = x - x.mean()
    den = float(np.dot(xc, xc))
    if den <= 1e-12:
        return 0.0
    return float(np.dot(xc[:-1], xc[1:]) / den)


def _extract_kpt_ladder(ts_a, kp_a, bb_a, t_lo: int, t_hi: int):
    i0 = int(np.searchsorted(ts_a, t_lo, side="left"))
    i1 = int(np.searchsorted(ts_a, t_hi, side="right"))
    n = i1 - i0
    if n < H.MIN_KPT:
        return None
    ts = ts_a[i0:i1]
    if (ts[0] - t_lo > MAX_KPT_GAP_MS) or (t_hi - ts[-1] > MAX_KPT_GAP_MS) or (len(ts) >= 2 and np.max(np.diff(ts)) > MAX_KPT_GAP_MS):
        return None
    kp = kp_a[i0:i1]; bb = bb_a[i0:i1]
    # F0 (26-d exact R2)
    f0, _, _ = H._extract_kpt_feat(ts_a, kp_a, bb_a, t_lo, t_hi)
    if f0 is None:
        return None

    # F1 (26-d body-relative geometry)
    xr, conf, _, _, _ = _body_rel_coords(kp, bb)
    sh_c = 0.5 * (xr[:, 5, :] + xr[:, 6, :])
    lw_r = xr[:, 9, :] - sh_c
    rw_r = xr[:, 10, :] - sh_c
    le_r = xr[:, 7, :] - sh_c
    re_r = xr[:, 8, :] - sh_c
    l_reach = np.linalg.norm(lw_r, axis=1)
    r_reach = np.linalg.norm(rw_r, axis=1)
    w_dist = np.linalg.norm(xr[:, 9, :] - xr[:, 10, :], axis=1)
    l_elb_ang = _cos_angle(xr[:, 5, :] - xr[:, 7, :], xr[:, 9, :] - xr[:, 7, :])
    r_elb_ang = _cos_angle(xr[:, 6, :] - xr[:, 8, :], xr[:, 10, :] - xr[:, 8, :])
    l_sh_ang = _cos_angle(xr[:, 11, :] - xr[:, 5, :], xr[:, 7, :] - xr[:, 5, :])
    r_sh_ang = _cos_angle(xr[:, 12, :] - xr[:, 6, :], xr[:, 8, :] - xr[:, 6, :])
    t_vec = sh_c  # mid-hip is origin
    t_norm = np.maximum(np.linalg.norm(t_vec, axis=1), 1e-8)
    torso_sin = t_vec[:, 0] / t_norm
    torso_cos = t_vec[:, 1] / t_norm
    ub = [5, 6, 7, 8, 9, 10]
    f1 = np.asarray([
        np.mean(lw_r[:, 0]), np.std(lw_r[:, 0]), np.mean(lw_r[:, 1]), np.std(lw_r[:, 1]),
        np.mean(rw_r[:, 0]), np.std(rw_r[:, 0]), np.mean(rw_r[:, 1]), np.std(rw_r[:, 1]),
        np.mean(le_r[:, 1]), np.std(le_r[:, 1]), np.mean(re_r[:, 1]), np.std(re_r[:, 1]),
        np.mean(l_reach), np.std(l_reach), np.mean(r_reach), np.std(r_reach),
        np.mean(w_dist), np.std(w_dist),
        np.mean(l_elb_ang), np.std(l_elb_ang), np.mean(r_elb_ang), np.std(r_elb_ang),
        np.mean(l_sh_ang), np.mean(r_sh_ang),
        np.mean(torso_sin), np.mean(torso_cos),
    ], dtype=np.float64)

    # F2 (30-d ordered temporal pyramids, velocities, directional changes, dynamics)
    dt = np.maximum(np.diff(ts).astype(np.float64) / 1000.0, 1e-3)
    ts_mid = 0.5 * (ts[:-1] + ts[1:])
    t_edges = np.linspace(t_lo, t_hi, 4)
    vel_w = np.diff(xr[:, [9, 10], :], axis=0) / dt[:, None, None]  # (n-1, 2, 2)
    spd_w = np.linalg.norm(vel_w, axis=2)  # (n-1, 2)
    vel_e = np.diff(xr[:, [7, 8], :], axis=0) / dt[:, None, None]
    spd_e = np.linalg.norm(vel_e, axis=2)
    w_spd_m = spd_w.mean(axis=1)
    e_spd_m = spd_e.mean(axis=1)
    w_h_m = 0.5 * (lw_r[:, 1] + rw_r[:, 1])

    pyr = []
    for k in range(3):
        m_v = (ts_mid >= t_edges[k]) & (ts_mid <= t_edges[k + 1] if k == 2 else ts_mid < t_edges[k + 1])
        m_p = (ts >= t_edges[k]) & (ts <= t_edges[k + 1] if k == 2 else ts < t_edges[k + 1])
        pyr.extend([
            float(np.mean(w_spd_m[m_v])) if np.any(m_v) else 0.0,
            float(np.mean(e_spd_m[m_v])) if np.any(m_v) else 0.0,
            float(np.mean(w_h_m[m_p])) if np.any(m_p) else 0.0,
            float(np.mean(w_dist[m_p])) if np.any(m_p) else 0.0,
        ])
    # Direction changes (turning cosine)
    turn_l = _cos_angle(vel_w[1:, 0, :], vel_w[:-1, 0, :]) if n >= 3 else np.zeros(1)
    turn_r = _cos_angle(vel_w[1:, 1, :], vel_w[:-1, 1, :]) if n >= 3 else np.zeros(1)
    # Radial velocity fraction wrt mid-shoulder
    rad_l = np.abs(np.sum(vel_w[:, 0, :] * lw_r[:-1], axis=1)) / np.maximum(spd_w[:, 0] * l_reach[:-1], 1e-6)
    rad_r = np.abs(np.sum(vel_w[:, 1, :] * rw_r[:-1], axis=1)) / np.maximum(spd_w[:, 1] * r_reach[:-1], 1e-6)
    # End-minus-start displacement
    disp_lw = float(np.linalg.norm(xr[-1, 9, :] - xr[0, 9, :]))
    disp_rw = float(np.linalg.norm(xr[-1, 10, :] - xr[0, 10, :]))
    disp_le = float(np.linalg.norm(xr[-1, 7, :] - xr[0, 7, :]))
    disp_re = float(np.linalg.norm(xr[-1, 8, :] - xr[0, 8, :]))
    # Early-to-late energy ratio
    er_w = math.log((pyr[8] ** 2 + 1e-4) / (pyr[0] ** 2 + 1e-4))
    er_e = math.log((pyr[9] ** 2 + 1e-4) / (pyr[1] ** 2 + 1e-4))
    # Acceleration peak / P90
    acc_w = np.linalg.norm(np.diff(vel_w, axis=0) / dt[1:, None, None], axis=2) if n >= 3 else np.zeros((1, 2))
    # Tortuosity (path length / displacement)
    path_lw = float(np.sum(np.linalg.norm(np.diff(xr[:, 9, :], axis=0), axis=1)))
    path_rw = float(np.sum(np.linalg.norm(np.diff(xr[:, 10, :], axis=0), axis=1)))
    f2 = np.asarray(pyr + [
        float(np.mean(turn_l)), float(np.std(turn_l)),
        float(np.mean(turn_r)), float(np.std(turn_r)),
        float(np.mean(rad_l)), float(np.mean(rad_r)),
        disp_lw, disp_rw, disp_le, disp_re,
        er_w, er_e,
        float(np.max(acc_w)), float(np.percentile(acc_w, 90)),
        _lag1_autocorr(spd_w[:, 0]), _lag1_autocorr(spd_w[:, 1]),
        path_lw / max(disp_lw, 1e-3), path_rw / max(disp_rw, 1e-3),
    ], dtype=np.float64)

    if not (np.all(np.isfinite(f1)) and np.all(np.isfinite(f2))):
        return None
    return f0, f1, f2


def _extract_imu_ladder(sens, t_lo: int, t_hi: int):
    # Check coverage on all 4 sensors first
    aids = ("atr01", "atr02", "atr03", "atr04")
    slices = {}
    for aid in aids:
        ts_a, v_a = sens[aid]
        i0 = int(np.searchsorted(ts_a, t_lo, side="left"))
        i1 = int(np.searchsorted(ts_a, t_hi, side="right"))
        if i1 - i0 < H.MIN_ATR:
            return None
        ts = ts_a[i0:i1]
        if (ts[0] - t_lo > MAX_ATR_GAP_MS) or (t_hi - ts[-1] > MAX_ATR_GAP_MS) or (len(ts) >= 2 and np.max(np.diff(ts)) > MAX_ATR_GAP_MS):
            return None
        slices[aid] = (ts, v_a[i0:i1])

    f0, _ = H._extract_imu_feat(sens, t_lo, t_hi)
    if f0 is None:
        return None

    f1_l, f2_l = [], []
    t_edges = np.linspace(t_lo, t_hi, 4)
    # Resample |acc| on a uniform 10 Hz grid inside [t_lo, t_hi] for orientation-invariant inter-sensor corr
    t_grid = np.linspace(t_lo, t_hi, 31)
    am_grids = []

    for aid in aids:
        ts, v = slices[aid]
        acc, gyro = v[:, :3], v[:, 3:]
        am = np.linalg.norm(acc, axis=1)
        ad = np.abs(am - 1.0)
        gm = np.linalg.norm(gyro, axis=1)
        dt = np.maximum(np.diff(ts).astype(np.float64) / 1000.0, 1e-3)
        jk = np.linalg.norm(np.diff(acc, axis=0) / dt[:, None], axis=1)
        aa = np.linalg.norm(np.diff(gyro, axis=0) / dt[:, None], axis=1)
        am_grids.append(np.interp(t_grid, ts.astype(np.float64), am))

        # F1 per-sensor (12-d, purely orientation-robust magnitudes)
        f1_l.extend([
            float(np.mean(am)), float(np.std(am)), float(np.percentile(am, 75) - np.percentile(am, 25)), float(np.mean((am - 1.0) ** 2)),
            float(np.mean(gm)), float(np.std(gm)), float(np.percentile(gm, 75) - np.percentile(gm, 25)), float(np.max(gm)),
            float(np.mean(jk)), float(np.std(jk)),
            float(np.mean(aa)), float(np.std(aa)),
        ])
        # F2 per-sensor (11-d ordered temporal pyramid + dynamics)
        g_bins, a_bins = [], []
        for k in range(3):
            mk = (ts >= t_edges[k]) & (ts <= t_edges[k + 1] if k == 2 else ts < t_edges[k + 1])
            g_bins.append(float(np.mean(gm[mk])) if np.any(mk) else 0.0)
            a_bins.append(float(np.mean(ad[mk])) if np.any(mk) else 0.0)
        er_g = math.log((g_bins[2] ** 2 + 1e-2) / (g_bins[0] ** 2 + 1e-2))
        er_a = math.log((a_bins[2] ** 2 + 1e-4) / (a_bins[0] ** 2 + 1e-4))
        rms_g = float(np.sqrt(np.mean(gm ** 2)))
        crest_g = float(np.max(gm) / max(rms_g, 1e-6))
        f2_l.extend(g_bins + a_bins + [er_g, er_a, _lag1_autocorr(gm), _lag1_autocorr(am), crest_g])

    # Pairwise inter-sensor |acc| correlations (6-d)
    for i in range(4):
        for j in range(i + 1, 4):
            f1_l.append(_pearson(am_grids[i], am_grids[j]))

    f1 = np.asarray(f1_l, dtype=np.float64)
    f2 = np.asarray(f2_l, dtype=np.float64)
    if not (np.all(np.isfinite(f1)) and np.all(np.isfinite(f2))):
        return None
    return f0, f1, f2


# ---------- R2 Errata Corrections: Tie-expected ranking & strictly convex L2(W,b) ----------

def _fit_strict_convex(X: np.ndarray, y: np.ndarray, C: float, n_classes: int = 10):
    """Strictly convex L2 penalty on BOTH weights W and biases b -> unique finite (W*, b*), sum(b*)=0."""
    n, d = X.shape
    lam = 1.0 / (C * n)

    def fg(params):
        W = params[:n_classes * d].reshape(n_classes, d)
        b = params[n_classes * d:]
        Z = X @ W.T + b[None, :]
        lse = logsumexp(Z, axis=1)
        lp = Z - lse[:, None]
        P = np.exp(lp)
        loss = float(-np.mean(lp[np.arange(n), y]) + 0.5 * lam * (np.sum(W * W) + np.sum(b * b)))
        G = P
        G[np.arange(n), y] -= 1.0
        G /= float(n)
        gW = G.T @ X + lam * W
        gb = np.sum(G, axis=0) + lam * b
        return loss, np.concatenate([gW.ravel(), gb])

    x0 = np.zeros(n_classes * d + n_classes, dtype=np.float64)
    res = minimize(fg, x0, jac=True, method="L-BFGS-B", options={"maxiter": 2000, "maxfun": 50000, "ftol": 1e-15, "gtol": 1e-10})
    loss_f, g_f = fg(res.x)
    g_inf = float(np.max(np.abs(g_f)))
    W = res.x[:n_classes * d].reshape(n_classes, d)
    b = res.x[n_classes * d:]
    return W, b, g_inf, bool(res.success or g_inf <= 1e-6), float(loss_f), float(np.abs(np.sum(b)))


def _tie_expected_metrics(P: np.ndarray, y: np.ndarray):
    """Exact uniform tie-expected Top-1/Top-3/mean-rank/MRR + optimistic/pessimistic sensitivity."""
    n, K = P.shape
    p_true = P[np.arange(n), y]
    # Exact tie tolerance 0.0 for deterministic identical probs; use exact float equality
    g = np.sum(P > p_true[:, None], axis=1)
    t = np.sum(P == p_true[:, None], axis=1)
    # Tie-expected
    e_rank = g + 0.5 * (t + 1.0)
    e_top1 = np.where(g == 0, 1.0 / t, 0.0)
    e_top3 = np.where(g + t <= 3, 1.0, np.where(g >= 3, 0.0, (3.0 - g) / t))
    e_mrr = np.empty(n, dtype=np.float64)
    for i in range(n):
        gi, ti = int(g[i]), int(t[i])
        if ti == 1:
            e_mrr[i] = 1.0 / (gi + 1.0)
        else:
            e_mrr[i] = float(np.mean([1.0 / (gi + 1 + j) for j in range(ti)]))
    # Deterministic sensitivities
    opt_rank = g + 1.0
    pes_rank = g + t
    opt_top1 = (g == 0).astype(np.float64)
    opt_top3 = (opt_rank <= 3.0).astype(np.float64)
    opt_mrr = 1.0 / opt_rank
    pes_top3 = (pes_rank <= 3.0).astype(np.float64)
    pes_mrr = 1.0 / pes_rank
    return {
        "n_tied_rows": int(np.sum(t > 1)),
        "tie_exp_top1": float(np.mean(e_top1)),
        "tie_exp_top3": float(np.mean(e_top3)),
        "tie_exp_rank": float(np.mean(e_rank)),
        "tie_exp_mrr": float(np.mean(e_mrr)),
        "opt_top1": float(np.mean(opt_top1)),
        "opt_top3": float(np.mean(opt_top3)),
        "opt_rank": float(np.mean(opt_rank)),
        "opt_mrr": float(np.mean(opt_mrr)),
        "pes_top3": float(np.mean(pes_top3)),
        "pes_mrr": float(np.mean(pes_mrr)),
        "inflation_top3": float(np.mean(opt_top3 - e_top3)),
        "inflation_mrr": float(np.mean(opt_mrr - e_mrr)),
    }


def _eval_logits(Z: np.ndarray, y: np.ndarray, T: float = 1.0) -> dict:
    n = len(y)
    if n == 0:
        return {"n": 0}
    Zt = Z / T
    lse = logsumexp(Zt, axis=1)
    lp = Zt - lse[:, None]
    P = np.exp(lp)
    ll = -lp[np.arange(n), y]
    Y = np.zeros_like(P); Y[np.arange(n), y] = 1.0
    br = np.sum((P - Y) ** 2, axis=1)
    tm = _tie_expected_metrics(P, y)
    return {
        "n": int(n),
        "log_loss": float(np.mean(ll)),
        "ll_p90": float(np.percentile(ll, 90)),
        "ll_max": float(np.max(ll)),
        "brier": float(np.mean(br)),
        "mean_conf": float(np.mean(np.max(P, axis=1))),
        "mean_entropy_bits": float(np.mean(-np.sum(P * lp, axis=1) / math.log(2))),
        "mean_p_true": float(np.mean(P[np.arange(n), y])),
        **tm,
    }


# ---------- Node-level permutation engine (actual within/cross-session/cross-worker) ----------

def _node_perm_stats(
    Xv: np.ndarray, Xi: np.ndarray, ys: np.ndarray,
    strata: list, boxes: list, mode: str,
    sessions: list, workers: list,
    seeds=SEEDS, n_perm: int = N_PERM,
    compute_cm: bool = True,
):
    if len(ys) < 2:
        return {"supported": False, "unsupported_reason": "lt_2_obs", "n_strata": 0, "n_pairs": 0}
    Xv_n = Xv / np.maximum(np.linalg.norm(Xv, axis=1, keepdims=True), 1e-12)
    Xi_n = Xi / np.maximum(np.linalg.norm(Xi, axis=1, keepdims=True), 1e-12)

    groups = defaultdict(list)
    for idx, st in enumerate(strata):
        groups[st].append(idx)

    blocks = []
    u_wks = sorted(set(workers))
    w_to_id = {w: i for i, w in enumerate(u_wks)}
    eff_perm_log_sum = 0.0

    for st, idxs in groups.items():
        if len(idxs) < 2:
            continue
        yg = ys[idxs]
        if len(set(yg.tolist())) < 2:
            continue
        ii, jj, wa, wb = [], [], [], []
        for a in range(len(idxs)):
            ia = idxs[a]
            for b in range(a + 1, len(idxs)):
                ib = idxs[b]
                if boxes[ia] == boxes[ib]:
                    continue
                if mode == "within_session" and (workers[ia] != workers[ib] or sessions[ia] != sessions[ib]):
                    continue
                if mode == "cross_session" and (workers[ia] != workers[ib] or sessions[ia] == sessions[ib]):
                    continue
                if mode == "cross_worker" and workers[ia] == workers[ib]:
                    continue
                ii.append(a); jj.append(b)
                wa.append(w_to_id[workers[ia]]); wb.append(w_to_id[workers[ib]])
        if not ii:
            continue
        ii = np.asarray(ii, dtype=np.int64); jj = np.asarray(jj, dtype=np.int64)
        wa = np.asarray(wa, dtype=np.int64); wb = np.asarray(wb, dtype=np.int64)
        sm = (yg[ii] == yg[jj])
        if np.sum(sm) == 0 or np.sum(~sm) == 0:
            continue
        Sv_g = Xv_n[idxs] @ Xv_n[idxs].T
        Si_g = Xi_n[idxs] @ Xi_n[idxs].T
        sv_obs = Sv_g[ii, jj]; si_obs = Si_g[ii, jj]
        sv_std = float(np.std(sv_obs)); si_std = float(np.std(si_obs))
        zv_obs = (sv_obs - float(np.mean(sv_obs))) / (sv_std if sv_std > 1e-12 else 1.0)
        zi_obs = (si_obs - float(np.mean(si_obs))) / (si_std if si_std > 1e-12 else 1.0)
        jmin_obs = np.minimum(zv_obs, zi_obs)

        ex_g = defaultdict(list)
        for loc_i, g_i in enumerate(idxs):
            ek = sessions[g_i] if mode == "within_session" else (workers[g_i] if mode == "cross_worker" else "ALL")
            ex_g[ek].append(loc_i)
        ex_arrs = [np.asarray(v, dtype=np.int64) for v in ex_g.values()]
        for arr in ex_arrs:
            if len(arr) > 1:
                eff_perm_log_sum += math.lgamma(len(arr) + 1)

        blk_wks = sorted(set(wa.tolist()) | set(wb.tolist()))
        w_masks = {wid: 0.5 * ((wa == wid).astype(np.float64) + (wb == wid).astype(np.float64)) for wid in blk_wks}
        blocks.append({
            "yg": yg, "ii": ii, "jj": jj, "Sv_g": Sv_g, "Si_g": Si_g,
            "sv_obs": sv_obs, "si_obs": si_obs, "jmin_obs": jmin_obs,
            "m": len(idxs), "ex_arrs": ex_arrs, "w_masks": w_masks, "wks": blk_wks,
        })

    if not blocks:
        return {"supported": False, "unsupported_reason": "no_valid_strata", "n_strata": 0, "n_pairs": 0}

    cat_sv = np.concatenate([b["sv_obs"] for b in blocks])
    r_sv = _tie_aware_rank(cat_sv)
    r_sv_c = r_sv - r_sv.mean()
    r_sv_n = float(np.sqrt(np.dot(r_sv_c, r_sv_c)))

    def eval_y(y_list):
        cv_s = ci_s = jm_s = 0.0
        nb = 0
        wv_s = defaultdict(float); wv_c = defaultdict(int)
        wi_s = defaultdict(float); wi_c = defaultdict(int)
        for b, yp in zip(blocks, y_list):
            sm = (yp[b["ii"]] == yp[b["jj"]]); nsm = ~sm
            ans = int(np.sum(sm)); and_ = int(np.sum(nsm))
            if ans > 0 and and_ > 0:
                sv, si, jm = b["sv_obs"], b["si_obs"], b["jmin_obs"]
                cv_s += float(np.mean(sv[sm]) - np.mean(sv[nsm]))
                ci_s += float(np.mean(si[sm]) - np.mean(si[nsm]))
                jm_s += float(np.mean(jm[sm]) - np.mean(jm[nsm]))
                nb += 1
                for wid, pw in b["w_masks"].items():
                    wsw = float(np.sum(pw[sm])); wdw = float(np.sum(pw[nsm]))
                    if wsw > 0 and wdw > 0:
                        wv_s[wid] += float(np.sum(pw[sm] * sv[sm]) / wsw - np.sum(pw[nsm] * sv[nsm]) / wdw)
                        wi_s[wid] += float(np.sum(pw[sm] * si[sm]) / wsw - np.sum(pw[nsm] * si[nsm]) / wdw)
                        wv_c[wid] += 1; wi_c[wid] += 1
        return (
            cv_s / max(nb, 1), ci_s / max(nb, 1), jm_s / max(nb, 1),
            float(np.mean([wv_s[w] / wv_c[w] for w in wv_c])) if wv_c else 0.0,
            float(np.mean([wi_s[w] / wi_c[w] for w in wi_c])) if wi_c else 0.0,
        )

    def eval_cm(p_list):
        if r_sv_n <= 1e-15:
            return 0.0
        parts = [b["Si_g"][p[b["ii"]], p[b["jj"]]] for b, p in zip(blocks, p_list)]
        ri = _tie_aware_rank(np.concatenate(parts))
        ric = ri - ri.mean()
        den = r_sv_n * float(np.sqrt(np.dot(ric, ric)))
        return float(np.dot(r_sv_c, ric) / den) if den > 1e-15 else 0.0

    obs_cv, obs_ci, obs_jm, obs_wbv, obs_wbi = eval_y([b["yg"] for b in blocks])
    obs_cm = eval_cm([np.arange(b["m"]) for b in blocks]) if compute_cm else 0.0

    per_seed = []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        gv = gi = gj = gcm = 0
        for _ in range(n_perm):
            y_p = []
            for b in blocks:
                yp = b["yg"].copy()
                for arr in b["ex_arrs"]:
                    if len(arr) > 1:
                        yp[arr] = yp[arr[rng.permutation(len(arr))]]
                y_p.append(yp)
            cvp, cip, jmp, _, _ = eval_y(y_p)
            if cvp >= obs_cv: gv += 1
            if cip >= obs_ci: gi += 1
            if jmp >= obs_jm: gj += 1
            if compute_cm:
                pu = []
                for b in blocks:
                    pm = np.arange(b["m"])
                    for arr in b["ex_arrs"]:
                        if len(arr) > 1:
                            pm[arr] = arr[rng.permutation(len(arr))]
                    pu.append(pm)
                if eval_cm(pu) >= obs_cm: gcm += 1
        pv = (gv + 1) / (n_perm + 1)
        pi = (gi + 1) / (n_perm + 1)
        pj = (gj + 1) / (n_perm + 1)
        se = {"seed": int(sd), "vis_p": pv, "imu_p": pi, "conj_p": max(pv, pi), "jmin_p": pj}
        if compute_cm:
            se["cm_unrest_p"] = (gcm + 1) / (n_perm + 1)
        per_seed.append(se)

    n_pairs = int(sum(len(b["ii"]) for b in blocks))
    mc = {
        "n_seeds": len(seeds), "n_perm_per_seed": int(n_perm),
        "vis_p_max": max(x["vis_p"] for x in per_seed),
        "imu_p_max": max(x["imu_p"] for x in per_seed),
        "conj_p_max": max(x["conj_p"] for x in per_seed),
        "jmin_p_max": max(x["jmin_p"] for x in per_seed),
    }
    if compute_cm:
        mc["cm_unrest_p_max"] = max(x["cm_unrest_p"] for x in per_seed)
    return {
        "supported": True,
        "n_strata": len(blocks),
        "n_pairs": n_pairs,
        "log10_eff_permutations": round(eff_perm_log_sum / math.log(10), 2),
        "obs": {
            "ctx_vis": obs_cv, "ctx_imu": obs_ci,
            "worker_bal_vis": obs_wbv, "worker_bal_imu": obs_wbi,
            "cm_joint_min_delta": obs_jm, "cm_spearman": obs_cm,
        },
        "mc_seeds_summary": mc,
    }


# ---------- Task 2: Synthetic identification validation on actual paths ----------

def _run_id_synthetics(n_reps: int = 500, n_perm_syn: int = 200):
    out = {}
    conditions = (
        "null_with_nuisance_and_shifts",
        "visual_only_predictive",
        "imu_only_predictive",
        "shared_predictive",
        "complementary_predictive",
    )
    for mode in ("within_worker", "cross_session", "cross_worker"):
        mode_out = {}
        # 3 workers x 2 sessions x 6 boxes = 36 obs
        wks = ["w0"] * 12 + ["w1"] * 12 + ["w2"] * 12
        sess = (["s0"] * 6 + ["s1"] * 6) * 3
        boxes = [f"b{i}" for i in range(36)]
        st = [("S", w) for w in wks] if mode != "cross_worker" else ["S"] * 36
        w_shift = np.repeat(np.array([[-2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]]), 12, axis=0)
        for cond in conditions:
            pv = []; pi = []; pconj = []; pjmin = []
            for i in range(n_reps):
                rn = np.random.default_rng(100000 + 1000 * list(conditions).index(cond) + i)
                # Varying worker prevalence shifts
                y = np.concatenate([rn.binomial(1, 0.35, 12), rn.binomial(1, 0.50, 12), rn.binomial(1, 0.65, 12)])
                Z = 1.5 * rn.standard_normal((36, 3))
                sig = (2.0 * y - 1.0)[:, None] * np.array([[1.4, 0.0, 0.0]])
                sig_orth = (2.0 * y - 1.0)[:, None] * np.array([[0.0, 1.4, 0.0]])
                if cond == "null_with_nuisance_and_shifts":
                    Xv = w_shift + Z + 0.6 * rn.standard_normal((36, 3))
                    Xi = w_shift + Z + 0.6 * rn.standard_normal((36, 3))
                elif cond == "visual_only_predictive":
                    Xv = w_shift + sig + 0.5 * Z + 0.6 * rn.standard_normal((36, 3))
                    Xi = w_shift + 0.5 * Z + 0.8 * rn.standard_normal((36, 3))
                elif cond == "imu_only_predictive":
                    Xv = w_shift + 0.5 * Z + 0.8 * rn.standard_normal((36, 3))
                    Xi = w_shift + sig + 0.5 * Z + 0.6 * rn.standard_normal((36, 3))
                elif cond == "shared_predictive":
                    Xv = w_shift + sig + 0.5 * Z + 0.6 * rn.standard_normal((36, 3))
                    Xi = w_shift + sig + 0.5 * Z + 0.6 * rn.standard_normal((36, 3))
                else:  # complementary_predictive
                    Xv = w_shift + sig + 0.5 * Z + 0.6 * rn.standard_normal((36, 3))
                    Xi = w_shift + sig_orth + 0.5 * Z + 0.6 * rn.standard_normal((36, 3))
                r = _node_perm_stats(Xv, Xi, y, st, boxes, mode, sess, wks, [200000 + i], n_perm_syn, compute_cm=False)
                if r["supported"]:
                    m = r["mc_seeds_summary"]
                    pv.append(m["vis_p_max"]); pi.append(m["imu_p_max"])
                    pconj.append(m["conj_p_max"]); pjmin.append(m["jmin_p_max"])
            mode_out[cond] = {
                "n_reps": len(pv),
                "vis_rej_0p05": float(np.mean(np.array(pv) < 0.05)),
                "imu_rej_0p05": float(np.mean(np.array(pi) < 0.05)),
                "conj_rej_0p05": float(np.mean(np.array(pconj) < 0.05)),
                "jmin_rej_0p05": float(np.mean(np.array(pjmin) < 0.05)),
            }
        out[mode] = mode_out
    return out


# ---------- Causal past-only worker normalization ----------

def _causal_past_norm(X: np.ndarray, events: list, min_past: int = 5) -> np.ndarray:
    """Strictly causal past-only per-worker standardization (zero future leakage)."""
    out = np.zeros_like(X)
    hist = defaultdict(list)
    for i, e in enumerate(events):
        w = e["user"]
        if len(hist[w]) >= min_past:
            arr = np.asarray(hist[w], dtype=np.float64)
            mu = arr.mean(0); sd = np.maximum(arr.std(0), 1e-6)
            out[i] = (X[i] - mu) / sd
        else:
            out[i] = X[i]
        hist[w].append(X[i])
    return out


# ---------- Task 5: Source-only prediction (strictly convex L2(W,b)) ----------

def _smoothed_fit(evs, alpha: float):
    cc = np.zeros((H.K, H.K), dtype=np.float64)
    ch = {}
    for e in evs:
        ci, ni = H.OP_TO_IDX[e["cur"]], H.OP_TO_IDX[e["nxt"]]
        cc[ci, ni] += 1.0
        k = (ci, e["h1"][0] if e["h1"] else -1)
        if k not in ch:
            ch[k] = np.zeros(H.K, dtype=np.float64)
        ch[k][ni] += 1.0
    return {"cc": cc, "ch": ch, "alpha": float(alpha)}


def _smoothed_pred(m, evs, use_h1: bool):
    a = m["alpha"]
    out = np.empty((len(evs), H.K), dtype=np.float64)
    for i, e in enumerate(evs):
        ci = H.OP_TO_IDX[e["cur"]]
        row = m["ch"].get((ci, e["h1"][0] if e["h1"] else -1)) if use_h1 else None
        if row is None or row.sum() == 0:
            row = m["cc"][ci]
        p = (row + a) / (row.sum() + a * H.K)
        out[i] = np.log(p)
    return out


def _fit_temp(Z_lo: np.ndarray, y: np.ndarray) -> float:
    def nll(T):
        Zt = Z_lo / T
        return float(-np.mean(Zt[np.arange(len(y)), y] - logsumexp(Zt, axis=1)))
    return float(minimize_scalar(nll, bounds=(0.1, 20.0), method="bounded").x)


def _source_probe_suite(s1_evs, u02_evs, label: str):
    y_s1 = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in s1_evs], dtype=np.int64)
    y_u = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in u02_evs], dtype=np.int64)
    is_can = np.asarray([e["is_can"] for e in u02_evs], dtype=bool)
    s1_edges = Counter((e["cur"], e["nxt"]) for e in s1_evs)
    s1_cnt = np.asarray([s1_edges[(e["cur"], e["nxt"])] for e in u02_evs], dtype=np.int64)
    s1_seen_cls = set(y_s1.tolist())
    is_absent_cls = np.asarray([int(c) not in s1_seen_cls for c in y_u], dtype=bool)

    arms = {}
    logits_c = {}; temps_c = {}
    for arm, use_h1 in (("smoothed_trans_cur", False), ("smoothed_trans_cur_h1", True)):
        best = (1e9, 0.5, None)
        for alpha in (0.01, 0.1, 0.5, 1.0):
            Zl = np.zeros((len(s1_evs), H.K))
            for wu in H.S1_USERS:
                tr = [i for i, e in enumerate(s1_evs) if e["user"] != wu]
                te = [i for i, e in enumerate(s1_evs) if e["user"] == wu]
                m = _smoothed_fit([s1_evs[i] for i in tr], alpha)
                Zl[te] = _smoothed_pred(m, [s1_evs[i] for i in te], use_h1)
            ll = float(-np.mean(Zl[np.arange(len(s1_evs)), y_s1] - logsumexp(Zl, axis=1)))
            if ll < best[0]:
                best = (ll, alpha, Zl)
        T = _fit_temp(best[2], y_s1)
        Zu = _smoothed_pred(_smoothed_fit(s1_evs, best[1]), u02_evs, use_h1)
        logits_c[arm] = Zu; temps_c[arm] = T
        arms[arm] = {"alpha": best[1], "T_s1": T, "raw": _eval_logits(Zu, y_u, 1.0), "cal": _eval_logits(Zu, y_u, T)}

    specs = [
        ("history", None, False),
        ("history_timing", None, True),
        ("history_visual_F0", "F0", False),
        ("history_visual_F1", "F1", False),
        ("history_visual_F2", "F2", False),
        ("history_visual_F3", "F3", False),
        ("history_timing_visual_F3", "F3", True),
    ]
    for arm, fkey, use_t in specs:
        def mk(evs, sc=None):
            parts = [H._hist_features(evs)]
            if use_t:
                parts.append(np.asarray([[e["cur_el_s"], e["dur_cut"]] for e in evs], dtype=np.float64))
            if fkey is not None:
                parts.append(np.asarray([e["vis"][fkey] for e in evs], dtype=np.float64))
            X = np.concatenate(parts, axis=1)
            if sc is None:
                mu = X.mean(0); sd = np.maximum(X.std(0), 1e-8)
                return (X - mu) / sd, (mu, sd)
            return (X - sc[0]) / sc[1], sc

        best = (1e9, 1.0, None)
        max_fg = 0.0; n_ft = 0; n_fok = 0
        for C in (0.01, 0.1, 1.0, 10.0):
            Zl = np.zeros((len(s1_evs), H.K))
            for wu in H.S1_USERS:
                tr = [i for i, e in enumerate(s1_evs) if e["user"] != wu]
                te = [i for i, e in enumerate(s1_evs) if e["user"] == wu]
                Xtr, sc = mk([s1_evs[i] for i in tr], None)
                Xte, _ = mk([s1_evs[i] for i in te], sc)
                W, b, g, ok, _, _ = _fit_strict_convex(Xtr, y_s1[tr], C)
                n_ft += 1; max_fg = max(max_fg, g)
                if ok and g <= 1e-6: n_fok += 1
                Zl[te] = Xte @ W.T + b[None, :]
            ll = float(-np.mean(Zl[np.arange(len(s1_evs)), y_s1] - logsumexp(Zl, axis=1)))
            if ll < best[0]:
                best = (ll, C, Zl)
        T = _fit_temp(best[2], y_s1)
        Xtr_a, sc_a = mk(s1_evs, None)
        Xte_u, _ = mk(u02_evs, sc_a)
        W, b, g_f, ok_f, obj_f, b_sum = _fit_strict_convex(Xtr_a, y_s1, best[1])
        Zu = Xte_u @ W.T + b[None, :]
        logits_c[arm] = Zu; temps_c[arm] = T

        # Per-worker results
        pw = {}
        for wu in H.U02_USERS:
            mw = np.asarray([e["user"] == wu for e in u02_evs], dtype=bool)
            pw[wu] = {"raw": _eval_logits(Zu[mw], y_u[mw], 1.0), "cal": _eval_logits(Zu[mw], y_u[mw], T)}
        # Absent-class contribution
        ab_ll = float(np.mean(-(Zu[is_absent_cls, y_u[is_absent_cls]] - logsumexp(Zu[is_absent_cls], axis=1)))) if np.any(is_absent_cls) else 0.0
        arms[arm] = {
            "C_s1": best[1], "T_s1": T,
            "kkt": {"n_folds": n_ft, "n_ok": n_fok, "max_fold_g": max_fg, "final_g": g_f, "final_obj": obj_f, "abs_sum_b": b_sum, "all_ok": (n_fok == n_ft and ok_f and g_f <= 1e-6 and b_sum <= 1e-6)},
            "raw": _eval_logits(Zu, y_u, 1.0), "cal": _eval_logits(Zu, y_u, T),
            "absent_cls_n": int(np.sum(is_absent_cls)), "absent_cls_raw_ll": ab_ll,
            "per_worker": pw,
        }

    # Exact 2x3 LL decompositions for key contrasts
    decomps = {}
    for name, ak, bk in (
        ("F0_minus_h", "history", "history_visual_F0"),
        ("F1_minus_h", "history", "history_visual_F1"),
        ("F2_minus_h", "history", "history_visual_F2"),
        ("F3_minus_h", "history", "history_visual_F3"),
        ("F3_minus_F0", "history_visual_F0", "history_visual_F3"),
    ):
        d_out = {}
        for mode_t, tA, tB in (("raw", 1.0, 1.0), ("cal", temps_c[ak], temps_c[bk])):
            Zta, Ztb = logits_c[ak] / tA, logits_c[bk] / tB
            lla = -(Zta[np.arange(len(y_u)), y_u] - logsumexp(Zta, axis=1))
            llb = -(Ztb[np.arange(len(y_u)), y_u] - logsumexp(Ztb, axis=1))
            tot = float(np.mean(llb - lla))
            cells = {}; sc_ = 0.0
            for cn, cm in (("canonical", is_can), ("deviation", ~is_can)):
                for sn, sm in (("common_ge5", s1_cnt >= 5), ("rare_1_to_4", (s1_cnt >= 1) & (s1_cnt <= 4)), ("unseen_0", s1_cnt == 0)):
                    m = cm & sm; nm = int(np.sum(m))
                    c_val = float((nm / len(y_u)) * np.mean(llb[m] - lla[m])) if nm else 0.0
                    sc_ += c_val
                    cells[f"{cn}_x_{sn}"] = {"n": nm, "d_ll_contrib": c_val}
            d_out[mode_t] = {"total_d_ll": tot, "sum_contrib": sc_, "decomp_abs_err": abs(sc_ - tot), "cells": cells}
        decomps[name] = d_out

    return {"label": label, "n_s1": len(s1_evs), "n_u02": len(u02_evs), "n_s1_edges": len(s1_edges), "arms": arms, "decomps_2x3": decomps}


def _round_keep_tiny(d):
    if isinstance(d, dict):
        return {k: _round_keep_tiny(v) for k, v in d.items()}
    if isinstance(d, float):
        if d != 0.0 and abs(d) < 1e-3:
            return d
        return round(d, 6)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast-check", action="store_true")
    args = ap.parse_args()

    seeds = [42] if args.fast_check else SEEDS
    n_perm = 50 if args.fast_check else N_PERM
    syn_reps = 10 if args.fast_check else 500
    syn_perm = 40 if args.fast_check else 200
    t0 = time.perf_counter()

    # ---- Extract & cache raw F0-F3 ladder for h=1,3,5 ----
    events_by_h = {1: [], 3: [], 5: []}
    rep_samples = {}
    for u in H.PERMITTED:
        slist = ["S0100", "S0200", "S0300", "S0400"] if u == "U0104" else H.SESSIONS_5
        for s in slist:
            scen = H._scenario(u, s)
            runs = _extract_runs(_load_op1hz(u, s))
            ts_k, kp_k, bb_k = _load_kpt(u, s)
            sens = _load_atr(u, s) if u in H.U02_USERS else None
            for i in range(len(runs) - 1):
                co, cb, cts, cte, _, cel = runs[i]
                no, nb, nts, _, _, _ = runs[i + 1]
                if nb != cb:
                    continue
                h1 = (runs[i - 1][0],) if i >= 1 and runs[i - 1][1] == cb else ()
                box_start = cts - int(cel * 1000)
                is_can = (no == H.OPS[(H.OP_TO_IDX[co] + 1) % H.K])
                for h in (1, 3, 5):
                    t_hi = nts - h * 1000; t_lo = t_hi - 3000
                    regB = (t_lo >= box_start) and (t_hi >= cts) and (t_hi <= cte + 1000)
                    regC = (t_lo >= cts) and (t_hi <= cte + 1000)
                    if not (regB or regC):
                        continue
                    kl = _extract_kpt_ladder(ts_k, kp_k, bb_k, t_lo, t_hi)
                    if kl is None:
                        continue
                    il = _extract_imu_ladder(sens, t_lo, t_hi) if sens is not None else None
                    if sens is not None and il is None:
                        continue
                    f0v, f1v, f2v = kl
                    vis_d = {"F0": f0v, "F1": f1v, "F2": f2v, "F3": np.concatenate([f1v, f2v])}
                    imu_d = {"F0": il[0], "F1": il[1], "F2": il[2], "F3": np.concatenate([il[1], il[2]])} if il else None
                    ev = {
                        "ev_id": (u, s, cb, co, no, nts),
                        "user": u, "cohort": "S1" if u in H.S1_USERS else "U02",
                        "session": s, "scenario": scen, "box": cb,
                        "cur": co, "nxt": no, "h1": h1, "cur_el_s": cel,
                        "dur_cut": max(0.0, (t_hi - cts) / 1000.0),
                        "is_can": is_can, "regB": regB, "regC": regC,
                        "t_lo": int(t_lo), "t_hi": int(t_hi),
                        "vis": vis_d, "imu": imu_d,
                    }
                    events_by_h[h].append(ev)
                    if h == 3 and regC and u not in rep_samples:
                        rep_samples[u] = {
                            "user": u, "session": s, "t_lo": int(t_lo), "t_hi": int(t_hi),
                            "vis": {k: v.tolist() for k, v in vis_d.items()},
                            "imu": ({k: v.tolist() for k, v in imu_d.items()} if imu_d else None),
                        }

    # Cache metadata counts privately
    common_ids_c = set.intersection(*[set(e["ev_id"] for e in events_by_h[h] if e["cohort"] == "U02" and e["regC"]) for h in (1, 3, 5)])
    common_ids_b = set.intersection(*[set(e["ev_id"] for e in events_by_h[h] if e["cohort"] == "U02" and e["regB"]) for h in (1, 3, 5)])
    print(f"EXTRACT_DONE in {time.perf_counter()-t0:.1f}s | common_C={len(common_ids_c)} common_B={len(common_ids_b)}", flush=True)

    # ---- Task 2: Synthetic identification validation (5 x 500 reps x 3 actual paths) ----
    syn_id = _run_id_synthetics(n_reps=syn_reps, n_perm_syn=syn_perm)
    print(f"SYN_DONE in {time.perf_counter()-t0:.1f}s", flush=True)

    # ---- Task 4: Controlled evaluation across F0-F3 ----
    def eval_pop(evs, fk: str, modes_list, causal_norm: bool = False):
        if len(evs) < 2:
            return {}
        Xv = np.asarray([e["vis"][fk] for e in evs], dtype=np.float64)
        Xi = np.asarray([e["imu"][fk] for e in evs], dtype=np.float64)
        if causal_norm:
            Xv = _causal_past_norm(Xv, evs)
            Xi = _causal_past_norm(Xi, evs)
        Xv = (Xv - Xv.mean(0)) / np.maximum(Xv.std(0), 1e-8)
        Xi = (Xi - Xi.mean(0)) / np.maximum(Xi.std(0), 1e-8)
        ys = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in evs], dtype=np.int64)
        boxes = [(e["user"], e["session"], e["box"]) for e in evs]
        sess = [e["session"] for e in evs]
        wks = [e["user"] for e in evs]
        st_w = [(e["scenario"], e["user"], e["cur"], e["h1"]) for e in evs]
        st_cw = [(e["scenario"], e["cur"], e["h1"]) for e in evs]
        st_wt = [(e["scenario"], e["user"], e["cur"], e["h1"], _coarse_bin(e["cur_el_s"])) for e in evs]
        out = {}
        for mk in modes_list:
            if mk == "within_worker":
                out[mk] = _node_perm_stats(Xv, Xi, ys, st_w, boxes, "within_worker", sess, wks, seeds, n_perm)
            elif mk == "cross_session":
                out[mk] = _node_perm_stats(Xv, Xi, ys, st_w, boxes, "cross_session", sess, wks, seeds, n_perm)
            elif mk == "cross_worker":
                out[mk] = _node_perm_stats(Xv, Xi, ys, st_cw, boxes, "cross_worker", sess, wks, seeds, n_perm)
            elif mk == "within_worker_timing":
                out[mk] = _node_perm_stats(Xv, Xi, ys, st_wt, boxes, "within_worker", sess, wks, seeds, n_perm)
            elif mk == "worker_pairs":
                wp = {}
                for w1, w2 in WORKER_PAIRS:
                    idx = [i for i, e in enumerate(evs) if e["user"] in (w1, w2)]
                    wp[f"{w1}_{w2}"] = _node_perm_stats(Xv[idx], Xi[idx], ys[idx], [st_cw[i] for i in idx], [boxes[i] for i in idx], "cross_worker", [sess[i] for i in idx], [wks[i] for i in idx], seeds, n_perm, compute_cm=False)
                out[mk] = wp
            elif mk == "lowo_u02":
                lo = {}
                for wu in H.U02_USERS:
                    idx = [i for i, e in enumerate(evs) if e["user"] != wu]
                    lo[f"drop_{wu}"] = _node_perm_stats(Xv[idx], Xi[idx], ys[idx], [st_w[i] for i in idx], [boxes[i] for i in idx], "within_worker", [sess[i] for i in idx], [wks[i] for i in idx], seeds, n_perm, compute_cm=False)
                out[mk] = lo
        return out

    primary_modes = ["within_worker", "cross_session", "cross_worker", "within_worker_timing", "worker_pairs", "lowo_u02"]
    sec_modes = ["within_worker", "cross_session", "cross_worker"]

    u02_c3 = [e for e in events_by_h[3] if e["cohort"] == "U02" and e["regC"]]
    u02_b3 = [e for e in events_by_h[3] if e["cohort"] == "U02" and e["regB"]]
    ladder_res = {"regC_h3_natural": {}, "regC_h3_causal_norm": {}, "regB_h3_natural": {}, "common_events_C": {}, "horizons_natural_F0_F3": {}}

    for fk in ("F0", "F1", "F2", "F3"):
        ladder_res["regC_h3_natural"][fk] = eval_pop(u02_c3, fk, primary_modes, causal_norm=False)
        ladder_res["regB_h3_natural"][fk] = eval_pop(u02_b3, fk, sec_modes, causal_norm=False)
    ladder_res["regC_h3_causal_norm"]["F3"] = eval_pop(u02_c3, "F3", sec_modes, causal_norm=True)
    ladder_res["regC_h3_causal_norm"]["F0"] = eval_pop(u02_c3, "F0", sec_modes, causal_norm=True)
    print(f"LADDER_H3_DONE in {time.perf_counter()-t0:.1f}s", flush=True)

    for h in (1, 3, 5):
        uh_c = [e for e in events_by_h[h] if e["cohort"] == "U02" and e["regC"]]
        uh_cc = [e for e in uh_c if e["ev_id"] in common_ids_c]
        ladder_res["horizons_natural_F0_F3"][str(h)] = {
            "n_natural": len(uh_c),
            "F0": eval_pop(uh_c, "F0", sec_modes),
            "F3": eval_pop(uh_c, "F3", sec_modes),
        }
        ladder_res["common_events_C"][str(h)] = {
            "n_common": len(uh_cc),
            "F0": eval_pop(uh_cc, "F0", sec_modes),
            "F3": eval_pop(uh_cc, "F3", sec_modes),
        }
    print(f"HORIZONS_DONE in {time.perf_counter()-t0:.1f}s", flush=True)

    # Incremental effects vs F0 + Holm-Bonferroni on primary regC_h3
    incr = {}
    for mk in ("within_worker", "cross_session", "cross_worker"):
        pvals = []; keys = []; deltas = {}
        for fk in ("F1", "F2", "F3"):
            a = ladder_res["regC_h3_natural"]["F0"][mk]
            b = ladder_res["regC_h3_natural"][fk][mk]
            if a["supported"] and b["supported"]:
                deltas[fk] = {
                    "d_ctx_vis": b["obs"]["ctx_vis"] - a["obs"]["ctx_vis"],
                    "d_ctx_imu": b["obs"]["ctx_imu"] - a["obs"]["ctx_imu"],
                    "d_jmin": b["obs"]["cm_joint_min_delta"] - a["obs"]["cm_joint_min_delta"],
                    "p_jmin_b": b["mc_seeds_summary"]["jmin_p_max"],
                    "p_conj_b": b["mc_seeds_summary"]["conj_p_max"],
                }
                keys.append(fk); pvals.append(b["mc_seeds_summary"]["jmin_p_max"])
        adjs = _holm_adjust(pvals)
        for fk, pa in zip(keys, adjs):
            deltas[fk]["p_jmin_b_holm3"] = pa
        incr[mk] = deltas

    # ---- Task 5: Source-only prediction ----
    s1_c3 = [e for e in events_by_h[3] if e["cohort"] == "S1" and e["regC"]]
    s1_b3 = [e for e in events_by_h[3] if e["cohort"] == "S1" and e["regB"]]
    # Fixed-A S1 events (reconstructed from runs)
    s1_a3 = []
    for u in H.S1_USERS:
        slist = ["S0100", "S0200", "S0300", "S0400"] if u == "U0104" else H.SESSIONS_5
        for s in slist:
            runs = _extract_runs(_load_op1hz(u, s))
            ts_k, kp_k, bb_k = _load_kpt(u, s)
            for i in range(len(runs) - 1):
                co, cb, cts, cte, _, cel = runs[i]
                no, nb, nts, _, _, _ = runs[i + 1]
                if nb != cb: continue
                t_hi = nts - 3000; t_lo = t_hi - 3000
                box_start = cts - int(cel * 1000)
                if t_lo < box_start: continue
                kl = _extract_kpt_ladder(ts_k, kp_k, bb_k, t_lo, t_hi)
                if kl is None: continue
                h1 = (runs[i - 1][0],) if i >= 1 and runs[i - 1][1] == cb else ()
                s1_a3.append({
                    "user": u, "cur": co, "nxt": no, "h1": h1, "cur_el_s": cel,
                    "dur_cut": max(0.0, (t_hi - cts) / 1000.0),
                    "is_can": (no == H.OPS[(H.OP_TO_IDX[co] + 1) % H.K]),
                    "vis": {"F0": kl[0], "F1": kl[1], "F2": kl[2], "F3": np.concatenate([kl[1], kl[2]])},
                })
    probes = {
        "regC_matched_s1": _source_probe_suite(s1_c3, u02_c3, "regC_matched_s1"),
        "regB_matched_s1": _source_probe_suite(s1_b3, u02_b3, "regB_matched_s1"),
        "regC_fixedA_sensitivity": _source_probe_suite(s1_a3, u02_c3, "regC_fixedA_sensitivity"),
        "regB_fixedA_sensitivity": _source_probe_suite(s1_a3, u02_b3, "regB_fixedA_sensitivity"),
    }
    print(f"TASK5_DONE in {time.perf_counter()-t0:.1f}s", flush=True)

    out = {
        "schema": "pbb2b-results-v1",
        "classification": "RETROSPECTIVE_DEVELOPMENT_ON_EXPOSED_WORKERS",
        "fast_check": bool(args.fast_check),
        "protocol_file": "acmmm/paper_b/pbb2b/CMJ_PBB2B_PROTOCOL_FROZEN.json",
        "coverage": {
            "n_s1_c3": len(s1_c3), "n_u02_c3": len(u02_c3),
            "n_s1_b3": len(s1_b3), "n_u02_b3": len(u02_b3),
            "n_s1_a3": len(s1_a3),
            "n_common_u02_C": len(common_ids_c),
            "n_common_u02_B": len(common_ids_b),
        },
        "representative_samples_by_worker": rep_samples,
        "synthetic_identification": _round_keep_tiny(syn_id),
        "feature_ladder_eval": _round_keep_tiny(ladder_res),
        "incremental_vs_F0_regC_h3": _round_keep_tiny(incr),
        "source_only_probes_h3": _round_keep_tiny(probes),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    out_name = "CMJ_PBB2B_FASTCHECK.json" if args.fast_check else "CMJ_PBB2B_RESULTS.json"
    with open(os.path.join(THIS, out_name), "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(f"PBB2B_DONE file={out_name} wall={out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
