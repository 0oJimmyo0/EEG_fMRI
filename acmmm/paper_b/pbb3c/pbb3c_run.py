#!/usr/bin/env python3
"""PB-B3C — First cross-modal predictive transfer pilot.

Strict role isolation (OpenPack v1.0.0):
  - U0101, U0102, U0104: frozen visual teachers (loaded from PB-B3B-R2 seed-42 ckpts; zero anchor exposure).
  - U0106: unlabeled IMU-only SSL pretraining (NEVER loads keypoints or labels).
  - U0109, U0111: unlabeled paired visual/IMU training anchors (NEVER loads labels).
  - U0206, U0208, U0209: exposed diagnostic evaluation ONLY (zero fitting/tuning/norm; IMU-only inference).
  - ALL sealed workers forbidden.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS = os.path.dirname(os.path.abspath(__file__))
PRIV_EX = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb1/extracted"
R2_CKPT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb3br2/checkpoints"
R2_META = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb3br2/replay_meta.npz"
PRIV_OUT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb3c"
CKPT_DIR = os.path.join(PRIV_OUT, "checkpoints")
os.makedirs(CKPT_DIR, exist_ok=True)

TEACHER_USERS = ["U0101", "U0102", "U0104"]
IMU_SSL_USERS = ["U0106"]
ANCHOR_USERS = ["U0109", "U0111"]
EVAL_USERS = ["U0206", "U0208", "U0209"]
ALL_ALLOWED = set(TEACHER_USERS + IMU_SSL_USERS + ANCHOR_USERS + EVAL_USERS)
SESSIONS_5 = ["S0100", "S0200", "S0300", "S0400", "S0500"]
ATR_IDS = ["atr01", "atr02", "atr03", "atr04"]
UB_IDX = [5, 6, 7, 8, 9, 10]
MIN_CONF = 0.1
MAX_GAP_MS = 500.0
T_CTX = 30
T_FUT_1 = 10
T_FUT_3 = 30
D_IMU = 41   # 4 sensors x (3 acc + 3 gyro + 4 quat) + 1 valid mask
D_VIS = 52   # 34 body-rel (x,y) + 17 joint conf + 1 valid mask
SEEDS = [42, 1027, 3407]
ALPHA_GRID = [0.1, 1.0, 10.0, 100.0, 1000.0]
BUDGETS = [64, 256, 1024, "full"]


def _round_keep_tiny(d):
    if isinstance(d, dict):
        return {k: _round_keep_tiny(v) for k, v in d.items()}
    if isinstance(d, list):
        return [_round_keep_tiny(x) for x in d]
    if isinstance(d, (np.floating, float)):
        v = float(d)
        if v != 0.0 and abs(v) < 1e-3:
            return v
        return round(v, 6)
    if isinstance(d, (np.integer,)):
        return int(d)
    if isinstance(d, (np.bool_,)):
        return bool(d)
    return d


def _set_seed(sd: int):
    np.random.seed(sd); torch.manual_seed(sd)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(sd)


def _load_atr10(u: str, s: str):
    assert u in ALL_ALLOWED and u not in TEACHER_USERS
    sens = {}
    audit = {}
    for aid in ATR_IDS:
        p = os.path.join(PRIV_EX, u, "atr", aid, f"{s}.csv")
        ts_l, vl = [], []
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            r = csv.reader(f); next(r, None)
            for row in r:
                if len(row) < 11:
                    continue
                try:
                    ts_l.append(int(float(row[0])))
                    vl.append([float(row[j]) for j in range(1, 11)])
                except ValueError:
                    continue
        ts_raw = np.asarray(ts_l, dtype=np.int64)
        n_nonmono = int(np.sum(np.diff(ts_raw) < 0)) if len(ts_raw) >= 2 else 0
        n_dup = int(len(ts_raw) - len(np.unique(ts_raw)))
        order = np.argsort(ts_raw)
        ts_s = ts_raw[order]
        vv = np.asarray(vl, dtype=np.float32)[order]
        dts = np.diff(ts_s) if len(ts_s) >= 2 else np.array([0])
        acc_norm = np.linalg.norm(vv[:, 0:3], axis=1)
        quat_norm = np.linalg.norm(vv[:, 6:10], axis=1)
        sens[aid] = (ts_s, vv)
        audit[aid] = {
            "n_rows": int(len(ts_s)), "n_nonmono": n_nonmono, "n_dup": n_dup,
            "mean_dt_ms": float(np.mean(dts)), "max_dt_ms": float(np.max(dts)),
            "acc_norm_med": float(np.median(acc_norm)), "quat_norm_med": float(np.median(quat_norm)),
            "t_min": int(ts_s[0]), "t_max": int(ts_s[-1]),
        }
    return sens, audit


def _load_kpt(u: str, s: str):
    assert u in ALL_ALLOWED and u not in IMU_SSL_USERS  # U0106 NEVER loads keypoints!
    p = os.path.join(
        PRIV_EX, u, "kinect", "2d-kpt",
        "mmpose-hrnet-w48-posetrack18-384x288-posewarper-stage2", "single", f"{s}.json",
    )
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


def _sample_imu_ctx(sens, grid_ms: np.ndarray, t_lo: int, t_hi: int):
    """Strictly causal 10 Hz IMU context [t_lo, t_hi) across all 4 ATR sensors."""
    n = len(grid_ms)
    feats = np.zeros((n, 40), dtype=np.float32)
    valid = np.ones(n, dtype=np.float32)
    max_ts_all = -1
    for si, aid in enumerate(ATR_IDS):
        ts_a, vv_a = sens[aid]
        i0 = int(np.searchsorted(ts_a, t_lo, side="left"))
        i1 = int(np.searchsorted(ts_a, t_hi, side="left"))
        if i1 - i0 < max(10, n):
            return None, None
        ts = ts_a[i0:i1]
        if (ts[0] - t_lo > MAX_GAP_MS) or ((t_hi - 1) - ts[-1] > MAX_GAP_MS) or (len(ts) >= 2 and np.max(np.diff(ts)) > MAX_GAP_MS):
            return None, None
        idx = np.clip(np.searchsorted(ts, grid_ms, side="left"), 0, len(ts) - 1)
        ip = np.maximum(idx - 1, 0)
        idx = np.where(np.abs(ts[ip] - grid_ms) < np.abs(ts[idx] - grid_ms), ip, idx)
        dt = np.abs(ts[idx] - grid_ms)
        valid *= (dt <= 200.0).astype(np.float32)
        feats[:, si * 10:(si + 1) * 10] = vv_a[i0:i1][idx]
        max_ts_all = max(max_ts_all, int(ts[-1]))
    seq = np.concatenate([feats, valid[:, None]], axis=1)
    return seq, max_ts_all


def _seq_vis(ts_k, kp_k, bb_k, grid_ms: np.ndarray, t_lo: int, t_hi: int, anchor_orig=None, anchor_scale=None):
    i0 = int(np.searchsorted(ts_k, t_lo, side="left"))
    i1 = int(np.searchsorted(ts_k, t_hi, side="left"))
    n_steps = len(grid_ms)
    if i1 - i0 < max(4, n_steps // 3):
        return None, None, None, None
    ts = ts_k[i0:i1]
    if (ts[0] - t_lo > MAX_GAP_MS) or ((t_hi - 1) - ts[-1] > MAX_GAP_MS) or (len(ts) >= 2 and np.max(np.diff(ts)) > MAX_GAP_MS):
        return None, None, None, None
    kp = kp_k[i0:i1]; bb = bb_k[i0:i1]
    xy = kp[:, :, :2]; conf = kp[:, :, 2]
    mid_sh = 0.5 * (xy[:, 5, :] + xy[:, 6, :])
    mid_hp = 0.5 * (xy[:, 11, :] + xy[:, 12, :])
    torso = np.linalg.norm(mid_sh - mid_hp, axis=1)
    scales = np.maximum(torso, 0.05 * np.maximum(bb[:, 3], 1.0))
    orig_use = mid_hp[-1] if anchor_orig is None else anchor_orig
    scale_use = float(scales[-1]) if anchor_scale is None else float(anchor_scale)
    idx = np.clip(np.searchsorted(ts, grid_ms, side="left"), 0, len(ts) - 1)
    ip = np.maximum(idx - 1, 0)
    idx = np.where(np.abs(ts[ip] - grid_ms) < np.abs(ts[idx] - grid_ms), ip, idx)
    valid = (np.abs(ts[idx] - grid_ms) <= 250.0).astype(np.float32)
    xr = np.clip((xy[idx] - orig_use[None, None, :]) / max(scale_use, 1e-4), -5.0, 5.0).astype(np.float32)
    cf = np.clip(conf[idx], 0.0, 1.0).astype(np.float32)
    seq = np.concatenate([xr.reshape(n_steps, 34), cf, valid[:, None]], axis=1)
    return seq, orig_use, scale_use, (int(ts[0]), int(ts[-1]))


def _disp_target(ctx_vis, fut_vis):
    c_xy = ctx_vis[:, :34].reshape(len(ctx_vis), 17, 2)[:, UB_IDX, :]
    c_cf = ctx_vis[:, 34:51][:, UB_IDX]
    c_m = (c_cf >= MIN_CONF) & (ctx_vis[:, -1] > 0.5)[:, None]
    cur_p = np.zeros((6, 2), dtype=np.float32); cur_ok = np.zeros(6, dtype=bool)
    for j in range(6):
        vj = np.where(c_m[:, j])[0]
        if len(vj) > 0:
            cur_p[j] = c_xy[vj[-1], j]; cur_ok[j] = True
        else:
            cur_p[j] = c_xy[-1, j]
    f_xy = fut_vis[:, :34].reshape(len(fut_vis), 17, 2)[:, UB_IDX, :]
    f_cf = fut_vis[:, 34:51][:, UB_IDX]
    f_m = (f_cf >= MIN_CONF) & (fut_vis[:, -1] > 0.5)[:, None]
    disp = np.zeros((6, 2), dtype=np.float32); jm = np.zeros(6, dtype=np.float32)
    for j in range(6):
        vj = np.where(f_m[:, j])[0]
        if cur_ok[j] and len(vj) > 0:
            disp[j] = f_xy[vj, j].mean(axis=0) - cur_p[j]; jm[j] = 1.0
    return disp.ravel().astype(np.float32), np.repeat(jm, 2).astype(np.float32), cur_p.ravel().astype(np.float32)


def _disp_metrics(pred, true, mask):
    w = mask.astype(np.float64)
    den = max(float(np.sum(w)), 1.0)
    diff = pred.astype(np.float64) - true.astype(np.float64)
    sq = (diff ** 2) * w; ab = np.abs(diff) * w
    rw = np.maximum(w.sum(axis=1), 1.0)
    rl2 = np.sqrt(np.sum(sq, axis=1) / rw * 12.0)
    jnames = ["l_sh", "r_sh", "l_el", "r_el", "l_wr", "r_wr"]
    pj = {nm: float(np.sum(sq[:, 2 * j:2 * j + 2]) / max(float(np.sum(w[:, 2 * j:2 * j + 2])), 1.0)) for j, nm in enumerate(jnames)}
    return {
        "disp_mse": float(np.sum(sq) / den),
        "disp_mae": float(np.sum(ab) / den),
        "l2_q50": float(np.quantile(rl2, 0.50)),
        "l2_q90": float(np.quantile(rl2, 0.90)),
        "l2_q95": float(np.quantile(rl2, 0.95)),
        "per_joint_mse": pj,
    }


def _row_sq_err(pred, true, mask):
    w = mask.astype(np.float64)
    sq = ((pred.astype(np.float64) - true.astype(np.float64)) ** 2) * w
    return sq.sum(axis=1) / np.maximum(w.sum(axis=1), 1.0)


def _paired_session_boot(pred_ref, pred_cand, true, mask, meta, n_boot=1000, seed=2026):
    r_ref = _row_sq_err(pred_ref, true, mask)
    r_cnd = _row_sq_err(pred_cand, true, mask)
    d = r_cnd - r_ref
    clusters = defaultdict(list)
    for i, (u, s, t) in enumerate(meta):
        clusters[(u, s, t // 30000)].append(i)  # 30-second session blocks
    carrs = [np.asarray(v, dtype=np.int64) for v in clusters.values()]
    nc = len(carrs)
    rng = np.random.default_rng(seed)
    bs = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, nc, size=nc)
        ii = np.concatenate([carrs[k] for k in pick])
        bs[b] = float(np.mean(d[ii]))
    return {
        "n_blocks": int(nc),
        "delta_mse": float(np.mean(d)),
        "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
        "p_two_sided": float(2.0 * min(np.mean(bs <= 0), np.mean(bs >= 0))),
    }


def _exact_masked_ridge(X_tr, y_tr, m_tr, groups_tr, X_te, alphas=ALPHA_GRID):
    """Per-output weighted Gram + weighted intercept + fold-local scaling (anchor-only tuning)."""
    ug = sorted(set(groups_tr))
    n_out = y_tr.shape[1]; d = X_tr.shape[1]
    best_a = alphas[0]; best_l = float("inf")
    if len(ug) >= 2:
        for a in alphas:
            Id = a * np.eye(d, dtype=np.float64)
            losses = []
            for gv in ug:
                ti = np.asarray([g != gv for g in groups_tr]); vi = ~ti
                if not np.any(vi) or not np.any(ti): continue
                mf = X_tr[ti].mean(0); sf = np.maximum(X_tr[ti].std(0), 1e-6)
                Xf = ((X_tr[ti] - mf) / sf).astype(np.float64)
                Xv = ((X_tr[vi] - mf) / sf).astype(np.float64)
                num = 0.0; den = 0.0
                for j in range(n_out):
                    w = m_tr[ti, j].astype(np.float64); ws = float(w.sum())
                    if ws <= 0: continue
                    xb = (w[:, None] * Xf).sum(0) / ws; yb = float((w * y_tr[ti, j]).sum() / ws)
                    Xc = Xf - xb; yc = y_tr[ti, j] - yb
                    wj = np.linalg.solve((Xc * w[:, None]).T @ Xc + Id, (Xc * w[:, None]).T @ yc)
                    pv = (Xv - xb) @ wj + yb
                    wv = m_tr[vi, j].astype(np.float64)
                    num += float((((pv - y_tr[vi, j]) ** 2) * wv).sum())
                    den += float(wv.sum())
                if den > 0: losses.append(num / den)
            ml = float(np.mean(losses))
            if ml < best_l: best_l = ml; best_a = a
    else:
        best_a = 10.0

    mu = X_tr.mean(0); sd = np.maximum(X_tr.std(0), 1e-6)
    Xn = ((X_tr - mu) / sd).astype(np.float64); Xe = ((X_te - mu) / sd).astype(np.float64)
    Id = best_a * np.eye(d, dtype=np.float64)
    pred = np.zeros((len(X_te), n_out), dtype=np.float64)
    for j in range(n_out):
        w = m_tr[:, j].astype(np.float64); ws = float(w.sum())
        if ws <= 0: continue
        xb = (w[:, None] * Xn).sum(0) / ws; yb = float((w * y_tr[:, j]).sum() / ws)
        Xc = Xn - xb; yc = y_tr[:, j] - yb
        wj = np.linalg.solve((Xc * w[:, None]).T @ Xc + Id, (Xc * w[:, None]).T @ yc)
        pred[:, j] = (Xe - xb) @ wj + yb
    return pred.astype(np.float32), best_a


class MaskedTemporalTransformer(nn.Module):
    def __init__(self, d_in, d_model=96, nhead=4, num_layers=2, dim_ff=192, dropout=0.1, max_len=64):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d_in, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.pos = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def forward_tokens(self, x):
        pm = (x[:, :, -1] < 0.5)
        ap = pm.all(dim=1)
        if ap.any():
            pm = pm.clone(); pm[ap, -1] = False
        h = self.proj(x) + self.pos[:, :x.shape[1], :]
        return self.norm(self.enc(h, src_key_padding_mask=pm))

    def forward(self, x):
        h = self.forward_tokens(x)
        m = x[:, :, -1:].clamp(min=0.0, max=1.0)
        return (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


@torch.no_grad()
def _encode(enc, X, device, bs=512):
    enc.eval(); outs = []
    for i in range(0, len(X), bs):
        outs.append(enc(torch.from_numpy(X[i:i + bs]).to(device)).cpu().numpy())
    return np.concatenate(outs, axis=0)


def _handcrafted_imu(X_imu):
    """Mean, std, last, last-first per channel across 40 IMU channels -> 160-d."""
    x = X_imu[:, :, :40]
    return np.concatenate([x.mean(1), x.std(1), x[:, -1, :], x[:, -1, :] - x[:, 0, :]], axis=1).astype(np.float32)


def _nested_balanced_order(meta):
    """Interleave chronological 8-window blocks across all (user, session) strata so 64 ⊂ 256 ⊂ 1024 ⊂ full."""
    strata = defaultdict(list)
    for i, (u, s, _) in enumerate(meta):
        strata[(u, s)].append(i)
    blocks = []
    for k in sorted(strata.keys()):
        arr = strata[k]
        blks = [arr[j:j + 8] for j in range(0, len(arr), 8)]
        blocks.append(blks)
    order = []
    max_b = max(len(b) for b in blocks)
    for bi in range(max_b):
        for b in blocks:
            if bi < len(b):
                order.extend(b[bi])
    return np.asarray(order, dtype=np.int64)


def _build_neg_indices(meta, cur_pose, mode, rng):
    n = len(meta)
    if mode == "global_wrong":
        perm = rng.permutation(n)
        for i in range(n):
            if perm[i] == i:
                perm[i] = (i + max(1, n // 2)) % n
        return perm
    # pose_matched_neg: same worker & session, non-self, non-overlapping (>=6s), nearest cur_pose
    groups = defaultdict(list)
    for i, (u, s, t) in enumerate(meta):
        groups[(u, s)].append(i)
    out = np.arange(n, dtype=np.int64)
    for k, idxs in groups.items():
        for i in idxs:
            ti = meta[i][2]
            cands = [j for j in idxs if j != i and abs(meta[j][2] - ti) >= 6000]
            if not cands:
                cands = [j for j in idxs if j != i]
            if not cands:
                cands = [(i + max(1, n // 2)) % n]
            pi = cur_pose[i]
            dists = [float(np.sum((cur_pose[j] - pi) ** 2)) for j in cands]
            out[i] = int(cands[int(np.argmin(dists))])
    return out


def _norm_imu(X, mu, sd):
    out = X.copy()
    out[:, :, :40] = np.clip((out[:, :, :40] - mu[None, None, :]) / sd[None, None, :], -10.0, 10.0)
    return out.astype(np.float32)


def _s1_norm_stats(y, m):
    c = np.maximum(m.sum(0), 1.0)
    mu = (y * m).sum(0) / c
    sd = np.maximum(np.sqrt((((y - mu) ** 2) * m).sum(0) / c), 1e-6)
    return mu.astype(np.float32), sd.astype(np.float32)


def _temporal_eval(enc, X_u_norm, Z_tr, y_tr, m_tr, g_tr, y_u, m_u, device, seed, n_reps=50):
    """Evaluate IMU-only inference under reversal, frame shuffle, block-5 shuffle, last-frame-preserving."""
    Zu_obs = _encode(enc, X_u_norm, device)
    pr_obs, ba = _exact_masked_ridge(Z_tr, y_tr, m_tr, g_tr, Zu_obs)
    obs = _disp_metrics(pr_obs, y_u, m_u)["disp_mse"]
    rev = _disp_metrics(_exact_masked_ridge(Z_tr, y_tr, m_tr, g_tr, _encode(enc, X_u_norm[:, ::-1, :].copy(), device), [ba])[0], y_u, m_u)["disp_mse"]
    rng = np.random.default_rng(seed + 888)
    T = X_u_norm.shape[1]
    fs, bs, ls = [], [], []
    for _ in range(n_reps):
        pf = rng.permutation(T)
        bp = rng.permutation(T // 5)
        pl = np.concatenate([rng.permutation(T - 1), [T - 1]])
        fs.append(_disp_metrics(_exact_masked_ridge(Z_tr, y_tr, m_tr, g_tr, _encode(enc, X_u_norm[:, pf, :], device), [ba])[0], y_u, m_u)["disp_mse"])
        bs.append(_disp_metrics(_exact_masked_ridge(Z_tr, y_tr, m_tr, g_tr, _encode(enc, X_u_norm.reshape(len(X_u_norm), T // 5, 5, D_IMU)[:, bp, :, :].reshape(len(X_u_norm), T, D_IMU), device), [ba])[0], y_u, m_u)["disp_mse"])
        ls.append(_disp_metrics(_exact_masked_ridge(Z_tr, y_tr, m_tr, g_tr, _encode(enc, X_u_norm[:, pl, :], device), [ba])[0], y_u, m_u)["disp_mse"])
    return {
        "n_reps": int(n_reps), "obs": obs, "reversal": rev,
        "frame_shuf_mean": float(np.mean(fs)), "block5_shuf_mean": float(np.mean(bs)),
        "last_frame_pres_mean": float(np.mean(ls)),
    }


def _train_imu_arm(mode, X_tr, tgt, m_tr, init_sd, batch_sd, epochs, device, init_state=None):
    _set_seed(init_sd)
    enc = MaskedTemporalTransformer(d_in=D_IMU).to(device)
    if init_state is not None:
        enc.load_state_dict(init_state)
    n_params = sum(p.numel() for p in enc.parameters() if p.requires_grad)
    if mode == "rand":
        enc.eval()
        return enc, None, n_params

    opt_p = list(enc.parameters())
    head = None
    if mode == "mtr":
        head = nn.Linear(96, 40).to(device); opt_p += list(head.parameters())
    elif mode in ("direct_disp", "vis_phys"):
        head = nn.Sequential(nn.Linear(96, 96), nn.GELU(), nn.Linear(96, tgt.shape[1])).to(device)
        opt_p += list(head.parameters())
    elif mode in ("inst_vis", "jepa_fut"):
        head = nn.Sequential(nn.Linear(96, 192), nn.LayerNorm(192), nn.GELU(), nn.Linear(192, tgt.shape[1])).to(device)
        opt_p += list(head.parameters())

    opt = torch.optim.AdamW(opt_p, lr=1e-3, weight_decay=0.01)
    Xt = torch.from_numpy(X_tr).to(device)
    yt = torch.from_numpy(tgt.astype(np.float32)).to(device) if tgt is not None else None
    mt = torch.from_numpy(m_tr.astype(np.float32)).to(device) if m_tr is not None else None
    rng = np.random.default_rng(batch_sd)
    n = len(X_tr); bs = min(64, n)

    for _ in range(epochs):
        enc.train()
        perm = rng.permutation(n)
        for s0 in range(0, n, bs):
            bi = perm[s0:s0 + bs]
            xb = Xt[bi]
            opt.zero_grad()
            if mode == "mtr":
                mask = torch.rand(xb.shape[0], xb.shape[1], device=device) < 0.4
                xm = xb.clone()
                xm[:, :, :40] = xm[:, :, :40] * (~mask).unsqueeze(-1).float()
                xm[:, :, -1] = xm[:, :, -1] * (~mask).float()
                rec = head(enc.forward_tokens(xm))
                vm = mask & (xb[:, :, -1] > 0.5)
                loss = F.mse_loss(rec[vm], xb[:, :, :40][vm]) if vm.any() else F.mse_loss(rec, xb[:, :, :40])
            elif mode == "direct_disp":
                pr = head(enc(xb))
                loss = (((pr - yt[bi]) ** 2) * mt[bi]).sum() / mt[bi].sum().clamp(min=1.0)
            else:
                loss = F.mse_loss(head(enc(xb)), yt[bi])
            loss.backward(); opt.step()
    enc.eval()
    return enc, head, n_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast-check", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [42] if args.fast_check else SEEDS
    ep_anc = 4 if args.fast_check else 40
    ep_ssl = 4 if args.fast_check else 30
    n_temp = 5 if args.fast_check else 50
    t0 = time.perf_counter()
    print(f"PBB3C START device={device} seeds={seeds} ep_anc={ep_anc} ep_ssl={ep_ssl} n_temp={n_temp}", flush=True)

    # ---- 1. Load frozen visual teachers (U0101/0102/0104 ONLY; zero anchor exposure!) ----
    r2m = np.load(R2_META)
    d3_t_mu = r2m["d3_mu"]; d3_t_sd = r2m["d3_sd"]
    t_E = MaskedTemporalTransformer(d_in=D_VIS).to(device)
    ck_e = torch.load(os.path.join(R2_CKPT, "E_future_phys_disp_seed42.pt"), map_location=device, weights_only=True)
    t_E.load_state_dict(ck_e["enc"])
    t_Eh3 = nn.Sequential(nn.Linear(96, 96), nn.GELU(), nn.Linear(96, 12)).to(device)
    t_Eh3.load_state_dict(ck_e["h3"])
    t_E.eval(); t_Eh3.eval()
    for p in list(t_E.parameters()) + list(t_Eh3.parameters()): p.requires_grad = False

    t_G = MaskedTemporalTransformer(d_in=D_VIS).to(device)
    ck_g = torch.load(os.path.join(R2_CKPT, "G_jepa_token_correct_seed42.pt"), map_location=device, weights_only=True)
    t_G.load_state_dict(ck_g["enc"]); t_G.eval()
    for p in t_G.parameters(): p.requires_grad = False

    # ---- 2. Extract U0106 unlabeled IMU-only SSL windows (ZERO keypoints, ZERO labels!) ----
    ssl_x = []
    sync_audit = {}
    for u in IMU_SSL_USERS:
        sync_audit[u] = {}
        for s in SESSIONS_5:
            sens, aud = _load_atr10(u, s)
            sync_audit[u][s] = aud
            t0s = max(sens[a][0][0] for a in ATR_IDS)
            t1s = min(sens[a][0][-1] for a in ATR_IDS)
            for tl in range(int(t0s), int(t1s) - 3000, 3000):
                xi, _ = _sample_imu_ctx(sens, tl + 100 * np.arange(T_CTX), tl, tl + 3000)
                if xi is not None:
                    ssl_x.append(xi)
    X_ssl_raw = np.asarray(ssl_x, dtype=np.float32)

    # ---- 3. Extract paired anchor (U0109, U0111) & exposed eval (U0206/0208/0209) windows (ZERO labels!) ----
    def _extract_paired(users):
        out = defaultdict(list)
        n_ok = 0; n_fail = 0
        for u in users:
            sync_audit[u] = {}
            for s in SESSIONS_5:
                sens, aud = _load_atr10(u, s)
                ts_k, kp_k, bb_k = _load_kpt(u, s)
                sync_audit[u][s] = {"atr": aud, "kpt_t_min": int(ts_k[0]), "kpt_t_max": int(ts_k[-1]), "kpt_n": int(len(ts_k))}
                t0s = max(max(sens[a][0][0] for a in ATR_IDS), int(ts_k[0]))
                t1s = min(min(sens[a][0][-1] for a in ATR_IDS), int(ts_k[-1]))
                for tl in range(int(t0s), int(t1s) - 6000, 3000):
                    th = tl + 3000
                    xi, imu_max = _sample_imu_ctx(sens, tl + 100 * np.arange(T_CTX), tl, th)
                    if xi is None: continue
                    vc, orig, scl, _ = _seq_vis(ts_k, kp_k, bb_k, tl + 100 * np.arange(T_CTX), tl, th)
                    if vc is None: continue
                    vf1, _, _, _ = _seq_vis(ts_k, kp_k, bb_k, th + 100 * np.arange(T_FUT_1), th, th + 1000, orig, scl)
                    vf3, _, _, r3 = _seq_vis(ts_k, kp_k, bb_k, th + 100 * np.arange(T_FUT_3), th, th + 3000, orig, scl)
                    if vf1 is None or vf3 is None: continue
                    if imu_max < th <= r3[0]: n_ok += 1
                    else: n_fail += 1
                    d3, m3, cp = _disp_target(vc, vf3)
                    d1, m1, _ = _disp_target(vc, vf1)
                    out["imu"].append(xi); out["vc"].append(vc); out["vf3"].append(vf3)
                    out["d3"].append(d3); out["m3"].append(m3); out["d1"].append(d1); out["m1"].append(m1)
                    out["cp"].append(cp); out["meta"].append((u, s, th))
        return {k: (v if k == "meta" else np.asarray(v, dtype=np.float32)) for k, v in out.items()}, n_ok, n_fail

    ANC, a_ok, a_fail = _extract_paired(ANCHOR_USERS)
    EVA, e_ok, e_fail = _extract_paired(EVAL_USERS)
    print(f"EXTRACT DONE {time.perf_counter()-t0:.1f}s | ssl_U0106={len(X_ssl_raw)} anc={len(ANC['imu'])} ({a_ok}/{a_fail}) eval_U02={len(EVA['imu'])} ({e_ok}/{e_fail})", flush=True)

    # ---- Raw post-cutoff mutation leakage test (BOTH IMU & visual!) ----
    sens_t, _ = _load_atr10("U0206", "S0100")
    tsk_t, kpk_t, bbk_t = _load_kpt("U0206", "S0100")
    tl0 = int(max(max(sens_t[a][0][0] for a in ATR_IDS), tsk_t[0])) + 5000
    th0 = tl0 + 3000
    xi0, _ = _sample_imu_ctx(sens_t, tl0 + 100 * np.arange(T_CTX), tl0, th0)
    vc0, o0, s0, _ = _seq_vis(tsk_t, kpk_t, bbk_t, tl0 + 100 * np.arange(T_CTX), tl0, th0)
    vf0, _, _, _ = _seq_vis(tsk_t, kpk_t, bbk_t, th0 + 100 * np.arange(T_FUT_3), th0, th0 + 3000, o0, s0)
    sens_mut = {a: (ts, np.where((ts >= th0)[:, None], vv + 1000.0, vv)) for a, (ts, vv) in sens_t.items()}
    kpk_mut = kpk_t.copy(); kpk_mut[tsk_t >= th0, :, :2] += 1000.0
    xi1, _ = _sample_imu_ctx(sens_mut, tl0 + 100 * np.arange(T_CTX), tl0, th0)
    vf1, _, _, _ = _seq_vis(tsk_t, kpk_mut, bbk_t, th0 + 100 * np.arange(T_FUT_3), th0, th0 + 3000, o0, s0)
    leak_audit = {
        "imu_ctx_diff_after_post_cutoff_mut": float(np.max(np.abs(xi0 - xi1))),
        "vis_fut_diff_after_post_cutoff_mut": float(np.max(np.abs(vf0 - vf1))),
        "passed": bool(np.max(np.abs(xi0 - xi1)) == 0.0 and np.max(np.abs(vf0 - vf1)) > 0.0),
    }

    # Precompute frozen visual teacher embeddings/predictions on ANCHOR ONLY (never U02!)
    with torch.no_grad():
        anc_z_inst = _encode(t_G, ANC["vc"], device)         # instantaneous visual rep on [t_lo, t_hi)
        anc_z_fut = _encode(t_G, ANC["vf3"], device)         # future visual JEPA latent on [t_hi, t_hi+3s)
        anc_e_z = _encode(t_E, ANC["vc"], device)
        anc_vis_phys = (t_Eh3(torch.from_numpy(anc_e_z).to(device)).cpu().numpy() * d3_t_sd + d3_t_mu).astype(np.float32)

    # Pretrain B_imu_ssl_mtr on unlabeled U0106 ONLY (ZERO visual, ZERO labels, ZERO U02!)
    ssl_mu = X_ssl_raw[:, :, :40].mean(axis=(0, 1))
    ssl_sd = np.maximum(X_ssl_raw[:, :, :40].std(axis=(0, 1)), 1e-6)
    X_ssl_n = _norm_imu(X_ssl_raw, ssl_mu, ssl_sd)
    ssl_encs = {}
    for sd in seeds:
        e_ssl, _, _ = _train_imu_arm("mtr", X_ssl_n, None, None, sd, sd + 500, ep_ssl, device)
        ssl_encs[sd] = e_ssl
        if sd == 42 and not args.fast_check:
            torch.save({"enc": e_ssl.state_dict()}, os.path.join(CKPT_DIR, "B_imu_ssl_mtr_U0106_seed42.pt"))
    print(f"SSL_U0106 DONE {time.perf_counter()-t0:.1f}s", flush=True)

    # Nested balanced block order across (U0109, U0111) x sessions
    nest_order = _nested_balanced_order(ANC["meta"])
    budget_results = {}
    for b_spec in BUDGETS:
        n_b = len(nest_order) if b_spec == "full" else min(int(b_spec), len(nest_order))
        bi = nest_order[:n_b]
        b_key = str(b_spec)
        # Anchor-budget-only normalization (ZERO U02 leakage!)
        mu_i = ANC["imu"][bi, :, :40].mean(axis=(0, 1))
        sd_i = np.maximum(ANC["imu"][bi, :, :40].std(axis=(0, 1)), 1e-6)
        X_anc_n = _norm_imu(ANC["imu"][bi], mu_i, sd_i)
        X_eva_n = _norm_imu(EVA["imu"], mu_i, sd_i)
        # Also normalized under SSL U0106 stats for SSL encoder inference
        X_anc_ssl = _norm_imu(ANC["imu"][bi], ssl_mu, ssl_sd)
        X_eva_ssl = _norm_imu(EVA["imu"], ssl_mu, ssl_sd)

        y3_a = ANC["d3"][bi]; m3_a = ANC["m3"][bi]
        y1_a = ANC["d1"][bi]; m1_a = ANC["m1"][bi]
        g_a = [ANC["meta"][i][0] + "_" + ANC["meta"][i][1] for i in bi]  # (user, session) blocks for anchor-only CV
        meta_a = [ANC["meta"][i] for i in bi]
        cp_a = ANC["cp"][bi]
        d3_mu, d3_sd = _s1_norm_stats(y3_a, m3_a)
        d3_n = ((y3_a - d3_mu) / d3_sd).astype(np.float32)

        # Save full-budget replay metadata
        if b_spec == "full":
            np.savez(os.path.join(PRIV_OUT, "replay_meta.npz"), mu_imu=mu_i, sd_imu=sd_i, ssl_mu=ssl_mu, ssl_sd=ssl_sd, d3_mu=d3_mu, d3_sd=d3_sd)

        res_b = {"n_paired": int(n_b), "baselines": {}, "arms": {}}
        # Baselines (A)
        res_b["baselines"]["persistence_zero_disp"] = _disp_metrics(np.zeros_like(EVA["d3"]), EVA["d3"], EVA["m3"])
        res_b["baselines"]["anchor_mean_disp"] = _disp_metrics(np.broadcast_to(d3_mu, EVA["d3"].shape), EVA["d3"], EVA["m3"])
        preds_store = {}
        for nm, Xt, Xe in (
            ("A_static_quat_only_ridge", X_anc_n[:, -1, [6,7,8,9, 16,17,18,19, 26,27,28,29, 36,37,38,39]], X_eva_n[:, -1, [6,7,8,9, 16,17,18,19, 26,27,28,29, 36,37,38,39]]),
            ("A_last_frame_imu_ridge", X_anc_n[:, -1, :40], X_eva_n[:, -1, :40]),
            ("A_handcrafted_imu_ridge", _handcrafted_imu(X_anc_n), _handcrafted_imu(X_eva_n)),
            ("A_full_context_imu_ridge", X_anc_n[:, :, :40].reshape(n_b, -1), X_eva_n[:, :, :40].reshape(len(EVA["imu"]), -1)),
        ):
            pr3, a3 = _exact_masked_ridge(Xt, y3_a, m3_a, g_a, Xe)
            pr1, a1 = _exact_masked_ridge(Xt, y1_a, m1_a, g_a, Xe)
            mm = _disp_metrics(pr3, EVA["d3"], EVA["m3"])
            mm["lowo_alpha"] = a3
            mm["1s_disp_mse"] = _disp_metrics(pr1, EVA["d1"], EVA["m1"])["disp_mse"]
            res_b["baselines"][nm] = mm
            preds_store[nm] = pr3

        # Backbone arms (B, C, D, E, F) + wrong/pose-neg controls (G) at primary budgets 256 & full
        arm_list = [
            ("B_rand_imu", "rand", None, None, None),
            ("B_imu_ssl_mtr", "ssl_frozen", None, None, None),
            ("C_direct_paired_disp", "direct_disp", d3_n, m3_a, None),
            ("D_inst_vis_align", "inst_vis", anc_z_inst[bi], None, None),
            ("E_vis_phys_future_distill", "vis_phys", (anc_vis_phys[bi] - d3_mu) / d3_sd, None, None),
            ("F_vis_jepa_future_latent", "jepa_fut", anc_z_fut[bi], None, None),
        ]
        if b_spec in (256, "full"):
            for base_nm, mode, tg in (
                ("D_inst_vis_align", "inst_vis", anc_z_inst[bi]),
                ("E_vis_phys_future_distill", "vis_phys", (anc_vis_phys[bi] - d3_mu) / d3_sd),
                ("F_vis_jepa_future_latent", "jepa_fut", anc_z_fut[bi]),
            ):
                arm_list.append((f"{base_nm}_global_wrong", mode, tg, None, "global_wrong"))
                arm_list.append((f"{base_nm}_pose_matched_neg", mode, tg, None, "pose_matched_neg"))

        primary_temp_arms = {"C_direct_paired_disp", "D_inst_vis_align", "E_vis_phys_future_distill", "F_vis_jepa_future_latent"}

        for aname, mode, tg_raw, m_tg, neg_mode in arm_list:
            d3p_l, d1p_l, nat_l, t_ctrls, per_w, drop_w = [], [], [], [], defaultdict(list), defaultdict(list)
            s0_pred = None
            for sd in seeds:
                tg_use = tg_raw
                if neg_mode is not None:
                    nidx = _build_neg_indices(meta_a, cp_a, neg_mode, np.random.default_rng(sd + 3000))
                    tg_use = tg_raw[nidx]
                if mode == "ssl_frozen":
                    enc = ssl_encs[sd]; head = None; np_p = sum(p.numel() for p in enc.parameters() if p.requires_grad)
                    Ztr = _encode(enc, X_anc_ssl, device); Zte = _encode(enc, X_eva_ssl, device)
                else:
                    enc, head, np_p = _train_imu_arm(mode, X_anc_n, tg_use, m_tg, sd, sd + 1000, ep_anc, device)
                    Ztr = _encode(enc, X_anc_n, device); Zte = _encode(enc, X_eva_n, device)
                if sd == 42 and b_spec == "full" and neg_mode is None and not args.fast_check:
                    ck = {"enc": enc.state_dict()}
                    if head is not None: ck["head"] = head.state_dict()
                    torch.save(ck, os.path.join(CKPT_DIR, f"{aname}_full_seed42.pt"))

                pr3, a3 = _exact_masked_ridge(Ztr, y3_a, m3_a, g_a, Zte)
                pr1, _ = _exact_masked_ridge(Ztr, y1_a, m1_a, g_a, Zte)
                if s0_pred is None: s0_pred = pr3
                d3p_l.append(_disp_metrics(pr3, EVA["d3"], EVA["m3"]))
                d1p_l.append(_disp_metrics(pr1, EVA["d1"], EVA["m1"])["disp_mse"])

                if mode in ("direct_disp", "vis_phys") and head is not None:
                    with torch.no_grad():
                        pn = head(torch.from_numpy(Zte).to(device)).cpu().numpy() * d3_sd + d3_mu
                    nat_l.append(_disp_metrics(pn, EVA["d3"], EVA["m3"])["disp_mse"])

                if b_spec == "full" and aname in primary_temp_arms:
                    t_ctrls.append(_temporal_eval(enc, X_eva_n, Ztr, y3_a, m3_a, g_a, EVA["d3"], EVA["m3"], device, sd, n_reps=n_temp))
                    # Per-worker & worker-drop
                    for wu in EVAL_USERS:
                        wm = np.asarray([m[0] == wu for m in EVA["meta"]], dtype=bool)
                        per_w[wu].append(_disp_metrics(pr3[wm], EVA["d3"][wm], EVA["m3"][wm])["disp_mse"])
                        drop_w[f"drop_{wu}"].append(_disp_metrics(pr3[~wm], EVA["d3"][~wm], EVA["m3"][~wm])["disp_mse"])

            preds_store[aname] = s0_pred
            entry = {
                "n_params": int(np_p),
                "probe_3s_disp_mse": float(np.mean([x["disp_mse"] for x in d3p_l])),
                "probe_3s_disp_mae": float(np.mean([x["disp_mae"] for x in d3p_l])),
                "probe_3s_l2_q50": float(np.mean([x["l2_q50"] for x in d3p_l])),
                "probe_3s_l2_q90": float(np.mean([x["l2_q90"] for x in d3p_l])),
                "probe_1s_disp_mse": float(np.mean(d1p_l)),
                "native_3s_disp_mse": float(np.mean(nat_l)) if nat_l else None,
            }
            if t_ctrls:
                entry["temporal_controls"] = {
                    k: float(np.mean([t[k] for t in t_ctrls]))
                    for k in ("obs", "reversal", "frame_shuf_mean", "block5_shuf_mean", "last_frame_pres_mean")
                }
                entry["per_worker_3s_mse"] = {k: float(np.mean(v)) for k, v in per_w.items()}
                entry["worker_drop_3s_mse"] = {k: float(np.mean(v)) for k, v in drop_w.items()}
            res_b["arms"][aname] = entry
            print(f"B={b_key:4s} {aname:40s} | p3={entry['probe_3s_disp_mse']:.4f} mae={entry['probe_3s_disp_mae']:.4f} p1={entry['probe_1s_disp_mse']:.4f} nat={str(round(entry['native_3s_disp_mse'],4)) if entry['native_3s_disp_mse'] else '—':>6s} ({time.perf_counter()-t0:.1f}s)", flush=True)

        # Paired session-block bootstrap contrasts at full budget
        if b_spec == "full":
            ctrs = {}
            for cand, ref in (
                ("E_vis_phys_future_distill", "C_direct_paired_disp"),
                ("E_vis_phys_future_distill", "D_inst_vis_align"),
                ("F_vis_jepa_future_latent", "C_direct_paired_disp"),
                ("F_vis_jepa_future_latent", "D_inst_vis_align"),
                ("E_vis_phys_future_distill", "A_static_quat_only_ridge"),
                ("F_vis_jepa_future_latent", "A_full_context_imu_ridge"),
                ("E_vis_phys_future_distill", "E_vis_phys_future_distill_pose_matched_neg"),
                ("F_vis_jepa_future_latent", "F_vis_jepa_future_latent_pose_matched_neg"),
            ):
                ctrs[f"{cand}_vs_{ref}"] = _paired_session_boot(preds_store[ref], preds_store[cand], EVA["d3"], EVA["m3"], EVA["meta"])
            res_b["paired_block_bootstrap_seed42"] = ctrs

        budget_results[b_key] = res_b

    out = {
        "schema": "pbb3c-results-v1",
        "classification": "RETROSPECTIVE_DEVELOPMENT_ON_EXPOSED_WORKERS",
        "device": str(device),
        "protocol_file": "acmmm/paper_b/pbb3c/CMJ_PBB3C_PROTOCOL_FROZEN.json",
        "leakage_audit_raw_post_cutoff": leak_audit,
        "counts": {
            "ssl_U0106": int(len(X_ssl_raw)),
            "anchors_U0109_U0111": int(len(ANC["imu"])),
            "eval_U02": int(len(EVA["imu"])),
            "anchor_disjoint": [int(a_ok), int(a_fail)],
            "eval_disjoint": [int(e_ok), int(e_fail)],
        },
        "sync_audit_summary": {
            u: {s: (v if u in IMU_SSL_USERS else {"atr_max_nonmono": max(a["n_nonmono"] for a in v["atr"].values()), "atr_mean_dt_ms": round(float(np.mean([a["mean_dt_ms"] for a in v["atr"].values()])), 2), "kpt_n": v["kpt_n"]})
                for s, v in sv.items()}
            for u, sv in sync_audit.items()
        },
        "budgets": _round_keep_tiny(budget_results),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    fname = "CMJ_PBB3C_FASTCHECK.json" if args.fast_check else "CMJ_PBB3C_RESULTS.json"
    with open(os.path.join(THIS, fname), "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(f"PBB3C_DONE file={fname} wall={out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
