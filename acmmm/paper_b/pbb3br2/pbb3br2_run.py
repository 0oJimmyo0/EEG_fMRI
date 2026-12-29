#!/usr/bin/env python3
"""PB-B3B-R2 — Final bounded physical mechanism validation.

Retrospective development on exposed workers ONLY (OpenPack v1.0.0).
Trains ONLY on S1 visual (U0101, U0102, U0104).
U0206, U0208, U0209 exposed diagnostic evaluation ONLY.
Preserves PB-B3B and PB-B3B-R1 untouched. Zero downloads or target fitting.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

THIS = os.path.dirname(os.path.abspath(__file__))
PBB3A_DIR = os.path.join(os.path.dirname(THIS), "pbb3a")
PBB2B_DIR = os.path.join(os.path.dirname(THIS), "pbb2b")
PBB2A_DIR = os.path.join(os.path.dirname(THIS), "pbb2a")
PRIV_OUT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb3br2"
CKPT_DIR = os.path.join(PRIV_OUT, "checkpoints")
os.makedirs(CKPT_DIR, exist_ok=True)
sys.path.insert(0, PBB3A_DIR)
sys.path.insert(0, PBB2B_DIR)
sys.path.insert(0, PBB2A_DIR)

import pbb2a_run as H
import pbb2b_run as B
import pbb3a_run as A

SEEDS = [42, 1027, 3407]
ALPHA_GRID = [0.1, 1.0, 10.0, 100.0, 1000.0]
UB_IDX = [5, 6, 7, 8, 9, 10]
WRIST_LOCAL = [4, 5]  # indices inside UB_IDX -> global 9, 10
D_IN = 52             # 34 body-rel (x,y) + 17 joint conf + 1 frame valid mask
MAX_KPT_GAP_MS = 500.0
MIN_CONF = 0.1
N_TEMP_REPS = 100
N_BOOT = 1000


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


def _effective_rank(Z: np.ndarray) -> float:
    Zc = Z - Z.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(Zc, full_matrices=False)
    p = s / max(float(np.sum(s)), 1e-12)
    p = p[p > 1e-12]
    return float(np.exp(-np.sum(p * np.log(p))))


def _seq_disjoint_masked(ts_k, kp_k, bb_k, grid_ms: np.ndarray, t_lo: int, t_hi: int, anchor_orig=None, anchor_scale=None):
    """Explicit 100 ms grid strictly inside [t_lo, t_hi) with actual raw timestamps returned."""
    i0 = int(np.searchsorted(ts_k, t_lo, side="left"))
    i1 = int(np.searchsorted(ts_k, t_hi, side="left"))
    n_steps = len(grid_ms)
    if i1 - i0 < max(4, n_steps // 3):
        return None, None, None, None, None
    ts = ts_k[i0:i1]
    if (ts[0] - t_lo > MAX_KPT_GAP_MS) or ((t_hi - 1) - ts[-1] > MAX_KPT_GAP_MS) or (len(ts) >= 2 and np.max(np.diff(ts)) > MAX_KPT_GAP_MS):
        return None, None, None, None, None
    kp = kp_k[i0:i1]; bb = bb_k[i0:i1]
    xy = kp[:, :, :2]; conf = kp[:, :, 2]
    mid_sh = 0.5 * (xy[:, 5, :] + xy[:, 6, :])
    mid_hp = 0.5 * (xy[:, 11, :] + xy[:, 12, :])
    torso = np.linalg.norm(mid_sh - mid_hp, axis=1)
    scales = np.maximum(torso, 0.05 * np.maximum(bb[:, 3], 1.0))

    if anchor_orig is None:
        orig_use = mid_hp[-1]
        scale_use = float(scales[-1])
    else:
        orig_use = anchor_orig
        scale_use = float(anchor_scale)

    idx = np.clip(np.searchsorted(ts, grid_ms, side="left"), 0, len(ts) - 1)
    idx_prev = np.maximum(idx - 1, 0)
    idx = np.where(np.abs(ts[idx_prev] - grid_ms) < np.abs(ts[idx] - grid_ms), idx_prev, idx)
    dt_miss = np.abs(ts[idx] - grid_ms)
    valid = (dt_miss <= 250.0).astype(np.float32)
    xr_raw = (xy[idx] - orig_use[None, None, :]) / max(scale_use, 1e-4)
    n_clip = int(np.sum(np.abs(xr_raw) > 5.0))
    xr = np.clip(xr_raw, -5.0, 5.0).astype(np.float32)
    cf = np.clip(conf[idx], 0.0, 1.0).astype(np.float32)
    seq = np.concatenate([xr.reshape(n_steps, 34), cf, valid[:, None]], axis=1)
    sel_ts = ts[idx].astype(np.int64)
    stats = {
        "n_dup": int(len(idx) - len(np.unique(idx))),
        "max_dt_miss_ms": float(np.max(dt_miss)),
        "mean_ub_conf": float(np.mean(cf[:, UB_IDX])),
        "frac_low_conf_ub": float(np.mean(cf[:, UB_IDX] < MIN_CONF)),
        "n_clip": n_clip,
        "n_elem": int(xr_raw.size),
        "scale_use": float(scale_use),
        "min_raw_ts": int(ts[0]),
        "max_raw_ts": int(ts[-1]),
    }
    return seq, orig_use, scale_use, sel_ts, stats


def _masked_targets(ctx_seq, ctx_ts, fut_seq, fut_ts):
    """Masked 12-d UB mean displacement + 1-d actual-dt masked mean wrist speed + validity masks + poses + last_vel."""
    c_xy = ctx_seq[:, :34].reshape(len(ctx_seq), 17, 2)[:, UB_IDX, :]
    c_cf = ctx_seq[:, 34:51][:, UB_IDX]
    c_v = ctx_seq[:, -1] > 0.5
    c_m = (c_cf >= MIN_CONF) & c_v[:, None]

    # Reference pose: last valid observation per UB joint (fallback to last frame)
    cur_pose = np.zeros((6, 2), dtype=np.float32)
    cur_ok = np.zeros(6, dtype=bool)
    cur_j_ts = np.full(6, int(ctx_ts[-1]), dtype=np.int64)
    for j in range(6):
        vj = np.where(c_m[:, j])[0]
        if len(vj) > 0:
            cur_pose[j] = c_xy[vj[-1], j]
            cur_ok[j] = True
            cur_j_ts[j] = int(ctx_ts[vj[-1]])
        else:
            cur_pose[j] = c_xy[-1, j]

    # Estimate last velocity per UB joint from actual dt of last two distinct valid context frames
    last_vel = np.zeros((6, 2), dtype=np.float32)
    for j in range(6):
        vj = np.where(c_m[:, j])[0]
        if len(vj) >= 2:
            i2 = vj[-1]
            # Find earlier valid frame with strictly smaller timestamp
            i1 = None
            for k in range(len(vj) - 2, -1, -1):
                if ctx_ts[vj[k]] < ctx_ts[i2]:
                    i1 = vj[k]
                    break
            if i1 is not None:
                dt_s = float(ctx_ts[i2] - ctx_ts[i1]) / 1000.0
                if dt_s >= 0.05:
                    v = (c_xy[i2, j] - c_xy[i1, j]) / dt_s
                    last_vel[j] = np.clip(v, -10.0, 10.0)

    f_xy = fut_seq[:, :34].reshape(len(fut_seq), 17, 2)[:, UB_IDX, :]
    f_cf = fut_seq[:, 34:51][:, UB_IDX]
    f_v = fut_seq[:, -1] > 0.5
    f_m = (f_cf >= MIN_CONF) & f_v[:, None]

    fut_pose = np.zeros((6, 2), dtype=np.float32)
    disp = np.zeros((6, 2), dtype=np.float32)
    j_mask = np.zeros(6, dtype=np.float32)
    for j in range(6):
        vj = np.where(f_m[:, j])[0]
        if cur_ok[j] and len(vj) > 0:
            fut_pose[j] = f_xy[vj, j].mean(axis=0)
            disp[j] = fut_pose[j] - cur_pose[j]
            j_mask[j] = 1.0
    disp_mask = np.repeat(j_mask, 2).astype(np.float32)  # (12,)

    # Actual-dt masked mean wrist speed (secondary / ablation)
    spds = []
    for j in WRIST_LOCAL:
        vj = np.where(f_m[:, j])[0]
        for k in range(len(vj) - 1):
            a, b = vj[k], vj[k + 1]
            dt_s = float(fut_ts[b] - fut_ts[a]) / 1000.0
            if dt_s >= 0.05:
                spds.append(float(np.linalg.norm(f_xy[b, j] - f_xy[a, j]) / dt_s))
    if len(spds) > 0:
        mspd = float(np.mean(spds))
        mspd_mask = 1.0
    else:
        mspd = 0.0
        mspd_mask = 0.0

    return (
        disp.ravel().astype(np.float32),
        disp_mask,
        np.float32(mspd),
        np.float32(mspd_mask),
        cur_pose.ravel().astype(np.float32),
        fut_pose.ravel().astype(np.float32),
        last_vel.ravel().astype(np.float32),
    )


def _disp_metrics(pred: np.ndarray, true: np.ndarray, mask: np.ndarray, mu_s1=None, sd_s1=None):
    w = mask.astype(np.float64)
    denom = max(float(np.sum(w)), 1.0)
    diff = (pred.astype(np.float64) - true.astype(np.float64))
    sq = (diff ** 2) * w
    ab = np.abs(diff) * w
    row_w = np.maximum(w.sum(axis=1), 1.0)
    row_l2 = np.sqrt(np.sum(sq, axis=1) / row_w * 12.0)
    # Per-joint MSE (6 UB joints)
    pj = {}
    jnames = ["l_sh", "r_sh", "l_el", "r_el", "l_wr", "r_wr"]
    for j, nm in enumerate(jnames):
        wj = w[:, 2 * j:2 * j + 2]
        pj[nm] = float(np.sum(sq[:, 2 * j:2 * j + 2]) / max(float(np.sum(wj)), 1.0))
    out = {
        "disp_mse": float(np.sum(sq) / denom),
        "disp_mae": float(np.sum(ab) / denom),
        "l2_q50": float(np.quantile(row_l2, 0.50)),
        "l2_q90": float(np.quantile(row_l2, 0.90)),
        "l2_q95": float(np.quantile(row_l2, 0.95)),
        "l2_q99": float(np.quantile(row_l2, 0.99)),
        "per_joint_mse": pj,
    }
    if mu_s1 is not None and sd_s1 is not None:
        zn = ((pred - mu_s1) / sd_s1) - ((true - mu_s1) / sd_s1)
        out["norm_disp_mse"] = float(np.sum((zn ** 2) * w) / denom)
    return out


class MaskedTemporalTransformer(nn.Module):
    def __init__(self, d_in=D_IN, d_model=96, nhead=4, num_layers=2, dim_ff=192, dropout=0.1, max_len=64):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d_in, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.pos = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def _safe_pad_mask(self, x: torch.Tensor) -> torch.Tensor:
        pm = (x[:, :, -1] < 0.5)
        all_pad = pm.all(dim=1)
        if all_pad.any():
            pm = pm.clone()
            pm[all_pad, -1] = False
        return pm

    def forward_tokens(self, x: torch.Tensor):
        pm = self._safe_pad_mask(x)
        h = self.proj(x) + self.pos[:, :x.shape[1], :]
        return self.norm(self.enc(h, src_key_padding_mask=pm)), pm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.forward_tokens(x)
        m = x[:, :, -1:].clamp(min=0.0, max=1.0)
        return (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


class MaskedTokenJEPAPredictor(nn.Module):
    """Cross-attention temporal-query predictor with explicit key_padding_mask on invalid context tokens."""
    def __init__(self, d_model=96, n_fut=30):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, n_fut, d_model) * 0.02)
        self.attn = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True, dropout=0.1)
        self.mlp = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, d_model))

    def forward(self, z_ctx_toks: torch.Tensor, ctx_pad_mask: torch.Tensor) -> torch.Tensor:
        q = self.queries.expand(z_ctx_toks.shape[0], -1, -1)
        a, _ = self.attn(q, z_ctx_toks, z_ctx_toks, key_padding_mask=ctx_pad_mask)
        return q + self.mlp(a)


def _set_seed(sd: int):
    np.random.seed(sd); torch.manual_seed(sd)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(sd)


def _build_pair_indices(meta_s1: list, cur_pose_s1: np.ndarray, pair_mode: str, rng: np.random.Generator):
    """Build wrong-future pairing indices with NO self-pairs and NO overlapping windows."""
    n = len(meta_s1)
    if pair_mode == "correct":
        return np.arange(n, dtype=np.int64), {"coverage": 1.0, "n_matched": n, "n_total": n}
    if pair_mode == "global_wrong":
        perm = rng.permutation(n)
        # Fix any self-pairs or overlapping same-session pairs cleanly
        for i in range(n):
            j = perm[i]
            if j == i or (meta_s1[i][0] == meta_s1[j][0] and meta_s1[i][1] == meta_s1[j][1] and abs(meta_s1[i][3] - meta_s1[j][3]) < 6000):
                perm[i] = (i + max(1, n // 2)) % n
        return perm, {"coverage": 1.0, "n_matched": n, "n_total": n}

    # Group by (user, session, cur_op) for valid op IDs
    groups = defaultdict(list)
    for i, (u, s, op, t_hi) in enumerate(meta_s1):
        if op >= 0:
            groups[(u, s, op)].append(i)
    idx_out = np.full(n, -1, dtype=np.int64)
    n_matched = 0
    for key, idxs in groups.items():
        if len(idxs) < 2:
            continue
        arr = np.asarray(idxs, dtype=np.int64)
        for i in arr:
            t_i = meta_s1[i][3]
            cands = [j for j in arr if j != i and abs(meta_s1[j][3] - t_i) >= 6000]
            if not cands:
                continue
            if pair_mode == "matched_wrong":
                idx_out[i] = int(rng.choice(cands))
            elif pair_mode == "pose_matched_neg":
                pi = cur_pose_s1[i]
                dists = [float(np.sum((cur_pose_s1[j] - pi) ** 2)) for j in cands]
                idx_out[i] = int(cands[int(np.argmin(dists))])
            n_matched += 1
    valid_mask = idx_out >= 0
    return idx_out, {"coverage": float(n_matched / max(n, 1)), "n_matched": int(n_matched), "n_total": n, "valid_mask": valid_mask}


def _lowo_ridge_fit_pred(X_tr, y_tr, m_tr, users_tr, X_te, alphas=ALPHA_GRID):
    """Source-worker-disjoint LOWO tuning for Ridge regression on masked targets."""
    uniq_u = sorted(set(users_tr))
    mu = X_tr.mean(0); sd = np.maximum(X_tr.std(0), 1e-6)
    Xn = (X_tr - mu) / sd; Xte_n = (X_te - mu) / sd
    best_a = alphas[0]; best_loss = float("inf")
    I_d = np.eye(Xn.shape[1], dtype=np.float64)
    for a in alphas:
        losses = []
        for wu in uniq_u:
            tr_i = np.asarray([u != wu for u in users_tr])
            va_i = ~tr_i
            if not np.any(va_i): continue
            ym = np.sum(y_tr[tr_i] * m_tr[tr_i], axis=0) / np.maximum(np.sum(m_tr[tr_i], axis=0), 1.0)
            Xt = Xn[tr_i].astype(np.float64)
            W = np.linalg.solve(Xt.T @ Xt + a * I_d, Xt.T @ ((y_tr[tr_i] - ym) * m_tr[tr_i]).astype(np.float64))
            pv = Xn[va_i].astype(np.float64) @ W + ym
            w = m_tr[va_i]
            losses.append(float(np.sum(((pv - y_tr[va_i]) ** 2) * w) / max(float(np.sum(w)), 1.0)))
        ml = float(np.mean(losses))
        if ml < best_loss:
            best_loss = ml; best_a = a
    ym_full = np.sum(y_tr * m_tr, axis=0) / np.maximum(np.sum(m_tr, axis=0), 1.0)
    W_full = np.linalg.solve(Xn.T.astype(np.float64) @ Xn.astype(np.float64) + best_a * I_d,
                             Xn.T.astype(np.float64) @ ((y_tr - ym_full) * m_tr).astype(np.float64))
    pred = (Xte_n.astype(np.float64) @ W_full + ym_full).astype(np.float32)
    return pred, best_a, best_loss, W_full, ym_full, mu, sd


def _fit_mlp_probe(Z_tr, y_tr, m_tr, Z_te, seed: int, device: torch.device, epochs: int = 25):
    _set_seed(seed + 555)
    mu = Z_tr.mean(0); sd = np.maximum(Z_tr.std(0), 1e-6)
    Xt = torch.from_numpy(((Z_tr - mu) / sd).astype(np.float32)).to(device)
    Xe = torch.from_numpy(((Z_te - mu) / sd).astype(np.float32)).to(device)
    yt = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    mt = torch.from_numpy(m_tr.astype(np.float32)).to(device)
    net = nn.Sequential(nn.Linear(Xt.shape[1], 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, y_tr.shape[1])).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.01)
    rng = np.random.default_rng(seed + 556)
    bs = 128
    for _ in range(epochs):
        perm = rng.permutation(len(Xt))
        for s0 in range(0, len(Xt), bs):
            bi = perm[s0:s0 + bs]
            opt.zero_grad()
            pr = net(Xt[bi])
            loss = (((pr - yt[bi]) ** 2) * mt[bi]).sum() / mt[bi].sum().clamp(min=1.0)
            loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return net(Xe).cpu().numpy().astype(np.float32)


def _train_arm(arm: str, X_ctx: np.ndarray, X_fut: np.ndarray, y1n, m1, y3n, m3, ms1n, msm1, ms3n, msm3,
               pair_idx: np.ndarray | None, valid_pair_mask: np.ndarray | None,
               seed: int, epochs: int, device: torch.device, ctx_len: int = 30):
    # Independent RNG streams: identical encoder init & minibatch order across paired controls!
    _set_seed(seed)
    enc = MaskedTemporalTransformer(max_len=max(64, ctx_len + 2)).to(device)
    n_params = sum(p.numel() for p in enc.parameters() if p.requires_grad)
    if arm == "B_rand_frozen":
        enc.eval()
        return enc, None, None, {"n_params": n_params, "trained": False}, None

    idx_pool = np.where(valid_pair_mask)[0] if valid_pair_mask is not None else np.arange(len(X_ctx))
    n_tr = len(idx_pool); bs = min(64, n_tr)
    opt_params = list(enc.parameters())
    head1 = head3 = tgt_enc = pred_net = None

    use_spd = (arm == "E_future_phys_disp_spd_ablation")
    d_out = 13 if use_spd else 12
    is_jepa_pooled = arm.startswith("F_jepa_pooled")
    is_jepa_token = arm.startswith("G_jepa_token")

    if arm.startswith("E_future_phys"):
        head1 = nn.Sequential(nn.Linear(96, 96), nn.GELU(), nn.Linear(96, d_out)).to(device)
        head3 = nn.Sequential(nn.Linear(96, 96), nn.GELU(), nn.Linear(96, d_out)).to(device)
        opt_params += list(head1.parameters()) + list(head3.parameters())
    elif is_jepa_pooled:
        tgt_enc = copy.deepcopy(enc).to(device)
        for p in tgt_enc.parameters(): p.requires_grad = False
        tgt_enc.eval()
        pred_net = nn.Sequential(nn.Linear(96, 192), nn.LayerNorm(192), nn.GELU(), nn.Linear(192, 96)).to(device)
        opt_params += list(pred_net.parameters())
    elif is_jepa_token:
        tgt_enc = copy.deepcopy(enc).to(device)
        for p in tgt_enc.parameters(): p.requires_grad = False
        tgt_enc.eval()
        pred_net = MaskedTokenJEPAPredictor(96, X_fut.shape[1]).to(device)
        opt_params += list(pred_net.parameters())

    opt = torch.optim.AdamW(opt_params, lr=1e-3, weight_decay=0.01)
    Xc = torch.from_numpy(X_ctx).to(device)
    Xf = torch.from_numpy(X_fut).to(device)
    t_y1 = torch.from_numpy(np.concatenate([y1n, ms1n[:, None]], axis=1) if use_spd else y1n).to(device)
    t_m1 = torch.from_numpy(np.concatenate([m1, msm1[:, None]], axis=1) if use_spd else m1).to(device)
    t_y3 = torch.from_numpy(np.concatenate([y3n, ms3n[:, None]], axis=1) if use_spd else y3n).to(device)
    t_m3 = torch.from_numpy(np.concatenate([m3, msm3[:, None]], axis=1) if use_spd else m3).to(device)

    # Identical minibatch order stream across controls!
    batch_rng = np.random.default_rng(seed + 1000)
    total_steps = max(1, epochs * math.ceil(n_tr / bs))
    step = 0; enc_grad0 = 0.0; pred_grad0 = 0.0; tgt_nograd = True; ema_err0 = 0.0; last_loss = 0.0
    ema_snap = None

    for _ in range(epochs):
        enc.train()
        perm = batch_rng.permutation(idx_pool)
        for s0 in range(0, n_tr, bs):
            bi = perm[s0:s0 + bs]
            xb = Xc[bi]
            opt.zero_grad()
            if arm.startswith("E_future_phys"):
                z = enc(xb)
                l1 = (((head1(z) - t_y1[bi]) ** 2) * t_m1[bi]).sum() / t_m1[bi].sum().clamp(min=1.0)
                l3 = (((head3(z) - t_y3[bi]) ** 2) * t_m3[bi]).sum() / t_m3[bi].sum().clamp(min=1.0)
                loss = 0.5 * (l1 + l3)
            elif is_jepa_pooled:
                fb = pair_idx[bi]
                z_pred = pred_net(enc(xb))
                with torch.no_grad():
                    z_tgt = tgt_enc(Xf[fb]).detach()
                loss = F.mse_loss(z_pred, z_tgt)
            elif is_jepa_token:
                fb = pair_idx[bi]
                zt_c, pm_c = enc.forward_tokens(xb)
                z_pred_t = pred_net(zt_c, pm_c)  # key_padding_mask applied!
                with torch.no_grad():
                    z_tgt_t, _ = tgt_enc.forward_tokens(Xf[fb])
                    z_tgt_t = z_tgt_t.detach()
                f_valid = (Xf[fb][:, :, -1:] > 0.5).float()  # (B, T_fut, 1) masked target loss!
                sq = ((z_pred_t - z_tgt_t) ** 2) * f_valid
                loss = sq.sum() / (f_valid.sum() * z_pred_t.shape[-1]).clamp(min=1.0)
            loss.backward()
            if step == 0:
                enc_grad0 = float(sum(p.grad.norm().item() ** 2 for p in enc.parameters() if p.grad is not None) ** 0.5)
                if pred_net is not None:
                    pred_grad0 = float(sum(p.grad.norm().item() ** 2 for p in pred_net.parameters() if p.grad is not None) ** 0.5)
                if tgt_enc is not None:
                    tgt_nograd = all(p.grad is None for p in tgt_enc.parameters())
            opt.step()
            if tgt_enc is not None:
                m = 1.0 - (1.0 - 0.996) * (math.cos(math.pi * step / max(total_steps, 1)) + 1.0) / 2.0
                if step == 0:
                    p0_k_before = next(tgt_enc.parameters()).data.clone()
                with torch.no_grad():
                    for pq, pk in zip(enc.parameters(), tgt_enc.parameters()):
                        pk.data.mul_(m).add_((1.0 - m) * pq.detach().data)
                if step == 0:
                    p0_q_after = next(enc.parameters()).detach().data.clone()
                    p0_k_after = next(tgt_enc.parameters()).detach().data.clone()
                    ema_err0 = float((p0_k_after - (m * p0_k_before + (1.0 - m) * p0_q_after)).abs().max().item())
                    ema_snap = {
                        "m": float(m),
                        "k_before": p0_k_before.cpu().numpy(),
                        "q_after": p0_q_after.cpu().numpy(),
                        "k_after": p0_k_after.cpu().numpy(),
                    }
            last_loss = float(loss.item()); step += 1

    enc.eval()
    meta = {
        "n_params": int(n_params), "trained": True, "n_train_used": int(n_tr),
        "final_loss": last_loss, "step0_enc_grad": enc_grad0, "step0_pred_grad": pred_grad0,
        "teacher_grad_is_none": bool(tgt_nograd), "ema_step0_err": ema_err0,
    }
    return enc, head1, head3, meta, ema_snap


@torch.no_grad()
def _encode(enc, X, device, bs=512):
    enc.eval(); outs = []
    for i in range(0, len(X), bs):
        outs.append(enc(torch.from_numpy(X[i:i + bs]).to(device)).cpu().numpy())
    return np.concatenate(outs, axis=0)


def _directed_residual_wrong(Z_prior, Z_res, y):
    pw = np.argmax(Z_prior, axis=1)
    is_uniq_wrong = (pw != y) & (np.sum(Z_prior == np.max(Z_prior, axis=1, keepdims=True), axis=1) == 1)
    if not np.any(is_uniq_wrong):
        return {"n_unique_wrong": 0}
    idx = np.where(is_uniq_wrong)[0]
    gap = Z_prior[idx, pw[idx]] - Z_prior[idx, y[idx]]
    d_r = Z_res[idx, y[idx]] - Z_res[idx, pw[idx]]
    return {
        "n_unique_wrong": int(len(idx)),
        "prior_gap_median": float(np.median(gap)),
        "directed_r_median": float(np.median(d_r)),
        "frac_directed_overcomes_gap": float(np.mean(d_r > gap)),
    }


def _session_box_paired_boot(Z_ref, Z_cand, y, evs, n_boot=N_BOOT, seed=2026):
    """Paired session/box-cluster bootstrap conditional on exposed workers."""
    clusters = defaultdict(list)
    for i, e in enumerate(evs):
        clusters[(e["user"], e["session"], e["box"])].append(i)
    c_keys = sorted(clusters.keys())
    c_arrs = [np.asarray(clusters[k], dtype=np.int64) for k in c_keys]
    n_c = len(c_arrs)

    def _per_row_metrics(Z):
        m = Z - Z.max(axis=1, keepdims=True)
        ez = np.exp(m); P = ez / ez.sum(axis=1, keepdims=True)
        ll = -np.log(np.clip(P[np.arange(len(y)), y], 1e-15, 1.0))
        t1 = np.zeros(len(y), dtype=np.float64)
        mx = P.max(axis=1)
        is_top = P >= (mx[:, None] - 1e-12)
        t_cnt = is_top.sum(axis=1)
        for i in range(len(y)):
            if is_top[i, y[i]]:
                t1[i] = 1.0 / t_cnt[i]
        return t1, ll

    t1_r, ll_r = _per_row_metrics(Z_ref)
    t1_c, ll_c = _per_row_metrics(Z_cand)
    dt1 = t1_c - t1_r; dll = ll_c - ll_r
    rng = np.random.default_rng(seed)
    bt1 = np.empty(n_boot); bll = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, n_c, size=n_c)
        ii = np.concatenate([c_arrs[k] for k in pick])
        bt1[b] = float(np.mean(dt1[ii]))
        bll[b] = float(np.mean(dll[ii]))
    return {
        "n_clusters": int(n_c),
        "d_top1": float(np.mean(dt1)), "d_top1_ci95": [float(np.quantile(bt1, 0.025)), float(np.quantile(bt1, 0.975))],
        "d_ll": float(np.mean(dll)), "d_ll_ci95": [float(np.quantile(bll, 0.025)), float(np.quantile(bll, 0.975))],
    }


def _eval_sem_subgroups(Z_u, Z_prior, y, evs, info_mask):
    masks = {
        "all": np.ones(len(y), dtype=bool),
        "canonical": np.asarray([e["is_can"] for e in evs], dtype=bool),
        "deviation": np.asarray([not e["is_can"] for e in evs], dtype=bool),
        "no1000": np.asarray([e["cur"] != 1000 for e in evs], dtype=bool),
        "unique_prior": np.sum(Z_prior == np.max(Z_prior, axis=1, keepdims=True), axis=1) == 1,
        "informative_multi_succ": info_mask,
        "U0206": np.asarray([e["user"] == "U0206" for e in evs], dtype=bool),
        "U0208": np.asarray([e["user"] == "U0208" for e in evs], dtype=bool),
        "U0209": np.asarray([e["user"] == "U0209" for e in evs], dtype=bool),
        "drop_U0206": np.asarray([e["user"] != "U0206" for e in evs], dtype=bool),
        "drop_U0208": np.asarray([e["user"] != "U0208" for e in evs], dtype=bool),
        "drop_U0209": np.asarray([e["user"] != "U0209" for e in evs], dtype=bool),
    }
    out = {}
    for k, m in masks.items():
        if int(np.sum(m)) == 0:
            continue
        ev = B._eval_logits(Z_u[m], y[m], 1.0)
        out[k] = {
            "n": int(np.sum(m)),
            "top1": ev["tie_exp_top1"],
            "mrr": ev["tie_exp_mrr"],
            "ll": ev["log_loss"],
            "brier": ev["brier"],
        }
    return out


def _temporal_controls_100(enc, head3_disp, p3_mu, p3_sd, X_phys_u, Y_phys_u, M_phys_u, W_pr, ym_pr, mu_pr, sd_pr,
                           X_sem_u, Z_sem_s1, y_sem_s1, y_sem_u, device, seed, n_reps=N_TEMP_REPS):
    """100 repeated temporal controls on BOTH physical 3s displacement AND semantic lambda=0 Top-1."""
    # Fit semantic lambda=0 probe once on real S1 embeddings
    mu_s = Z_sem_s1.mean(0); sd_s = np.maximum(Z_sem_s1.std(0), 1e-6)
    W_s0, b_s0, _, _, _ = A._fit_convex_resid((Z_sem_s1 - mu_s) / sd_s, y_sem_s1, np.zeros((len(y_sem_s1), 10)), 0.1, True)

    def _eval_phys(X_in):
        Z_u = _encode(enc, X_in, device)
        pr_ridge = (((Z_u - mu_pr) / sd_pr) @ W_pr + ym_pr).astype(np.float32)
        d_ridge = _disp_metrics(pr_ridge, Y_phys_u, M_phys_u)["disp_mse"]
        d_nat = None
        if head3_disp is not None:
            with torch.no_grad():
                pn = head3_disp(torch.from_numpy(Z_u).to(device)).cpu().numpy()[:, :12] * p3_sd + p3_mu
            d_nat = _disp_metrics(pn, Y_phys_u, M_phys_u)["disp_mse"]
        return d_ridge, d_nat

    def _eval_sem(X_in):
        Zu = ((_encode(enc, X_in, device) - mu_s) / sd_s) @ W_s0.T + b_s0[None, :]
        return B._eval_logits(Zu, y_sem_u, 1.0)["tie_exp_top1"]

    T = X_phys_u.shape[1]
    obs_pr, obs_pn = _eval_phys(X_phys_u)
    obs_st = _eval_sem(X_sem_u)
    rev_pr, rev_pn = _eval_phys(X_phys_u[:, ::-1, :].copy())
    rev_st = _eval_sem(X_sem_u[:, ::-1, :].copy())

    rng = np.random.default_rng(seed + 9000)
    # 100 reps for frame_shuffle, block5_shuffle, last_frame_preserving_shuffle
    # On physical, evaluate a fixed stratified subset (2000 rows) for fast batched 100-rep runtime?
    # Wait: on A6000, 8600 rows x 158K params is ~5ms per pass -> 100 reps is <3s total! Evaluate ALL rows!
    f_pr, b_pr, l_pr = [], [], []
    f_pn, b_pn, l_pn = [], [], []
    f_st, b_st, l_st = [], [], []
    for _ in range(n_reps):
        pf = rng.permutation(T)
        bp = rng.permutation(T // 5)
        pl = np.concatenate([rng.permutation(T - 1), [T - 1]])
        # Phys
        pr, pn = _eval_phys(X_phys_u[:, pf, :])
        f_pr.append(pr); f_pn.append(pn)
        pr, pn = _eval_phys(X_phys_u.reshape(len(X_phys_u), T // 5, 5, D_IN)[:, bp, :, :].reshape(len(X_phys_u), T, D_IN))
        b_pr.append(pr); b_pn.append(pn)
        pr, pn = _eval_phys(X_phys_u[:, pl, :])
        l_pr.append(pr); l_pn.append(pn)
        # Sem
        f_st.append(_eval_sem(X_sem_u[:, pf, :]))
        b_st.append(_eval_sem(X_sem_u.reshape(len(X_sem_u), T // 5, 5, D_IN)[:, bp, :, :].reshape(len(X_sem_u), T, D_IN)))
        l_st.append(_eval_sem(X_sem_u[:, pl, :]))

    out = {
        "n_reps": int(n_reps),
        "phys_ridge_3s_disp_mse": {
            "obs": obs_pr, "reversal": rev_pr,
            "frame_shuf_mean": float(np.mean(f_pr)), "frame_shuf_std": float(np.std(f_pr)),
            "block5_shuf_mean": float(np.mean(b_pr)), "block5_shuf_std": float(np.std(b_pr)),
            "last_frame_pres_mean": float(np.mean(l_pr)), "last_frame_pres_std": float(np.std(l_pr)),
        },
        "sem_regC_lam0_top1": {
            "obs": obs_st, "reversal": rev_st,
            "frame_shuf_mean": float(np.mean(f_st)), "frame_shuf_std": float(np.std(f_st)),
            "block5_shuf_mean": float(np.mean(b_st)), "block5_shuf_std": float(np.std(b_st)),
            "last_frame_pres_mean": float(np.mean(l_st)), "last_frame_pres_std": float(np.std(l_st)),
        },
    }
    if head3_disp is not None:
        out["phys_native_3s_disp_mse"] = {
            "obs": obs_pn, "reversal": rev_pn,
            "frame_shuf_mean": float(np.mean(f_pn)), "frame_shuf_std": float(np.std(f_pn)),
            "block5_shuf_mean": float(np.mean(b_pn)), "block5_shuf_std": float(np.std(b_pn)),
            "last_frame_pres_mean": float(np.mean(l_pn)), "last_frame_pres_std": float(np.std(l_pn)),
        }
    return out


def _extract_all(ctx_s: float = 3.0, stride_ms: int = 3000):
    t_ctx = int(round(ctx_s * 10))
    ctx_ms = int(round(ctx_s * 1000))
    cont = {"S1": defaultdict(list), "U02": defaultdict(list)}
    audit = {"n_disjoint_ok": 0, "n_disjoint_fail": 0, "dup_ctx": 0, "dup_fut": 0,
             "max_dt_miss_ctx_ms": 0.0, "max_dt_miss_fut_ms": 0.0, "n_clip": 0, "n_elem": 0,
             "scales": [], "ub_conf": [], "frac_low_conf_ub": [], "n_within_op_s1": 0}
    sem_s1_c, sem_s1_b, sem_u_c, sem_u_b = [], [], [], []

    for u in H.PERMITTED:
        slist = ["S0100", "S0200", "S0300", "S0400"] if u == "U0104" else H.SESSIONS_5
        split = "S1" if u in H.S1_USERS else "U02"
        for s in slist:
            scen = H._scenario(u, s)
            rows_op = B._load_op1hz(u, s)
            ts_op_map = {t: op for t, _, op in rows_op}
            runs = B._extract_runs(rows_op)
            ts_k, kp_k, bb_k = B._load_kpt(u, s)
            sens = B._load_atr(u, s) if u in H.U02_USERS else None
            t_start = int(ts_k[0]); t_end = int(ts_k[-1])

            for t_lo in range(t_start, t_end - (ctx_ms + 3000), stride_ms):
                t_hi = t_lo + ctx_ms
                sc, orig, scl, ctx_ts, rs_c = _seq_disjoint_masked(ts_k, kp_k, bb_k, t_lo + 100 * np.arange(t_ctx), t_lo, t_hi)
                if sc is None: continue
                sf1, _, _, f1_ts, _ = _seq_disjoint_masked(ts_k, kp_k, bb_k, t_hi + 100 * np.arange(10), t_hi, t_hi + 1000, orig, scl)
                sf3, _, _, f3_ts, rs_3 = _seq_disjoint_masked(ts_k, kp_k, bb_k, t_hi + 100 * np.arange(30), t_hi, t_hi + 3000, orig, scl)
                if sf1 is None or sf3 is None: continue
                if rs_c["max_raw_ts"] < t_hi <= rs_3["min_raw_ts"]:
                    audit["n_disjoint_ok"] += 1
                else:
                    audit["n_disjoint_fail"] += 1
                audit["dup_ctx"] += rs_c["n_dup"]; audit["dup_fut"] += rs_3["n_dup"]
                audit["max_dt_miss_ctx_ms"] = max(audit["max_dt_miss_ctx_ms"], rs_c["max_dt_miss_ms"])
                audit["max_dt_miss_fut_ms"] = max(audit["max_dt_miss_fut_ms"], rs_3["max_dt_miss_ms"])
                audit["n_clip"] += rs_c["n_clip"]; audit["n_elem"] += rs_c["n_elem"]
                audit["scales"].append(rs_c["scale_use"])
                audit["ub_conf"].append(rs_c["mean_ub_conf"])
                audit["frac_low_conf_ub"].append(rs_c["frac_low_conf_ub"])

                d1, dm1, ms1, msm1, cp, fp1, lv = _masked_targets(sc, ctx_ts, sf1, f1_ts)
                d3, dm3, ms3, msm3, _, fp3, _ = _masked_targets(sc, ctx_ts, sf3, f3_ts)
                kl = B._extract_kpt_ladder(ts_k, kp_k, bb_k, t_lo, t_hi) if ctx_s == 3.0 else None
                f0 = kl[0] if kl is not None else np.zeros(26, dtype=np.float32)

                op_at = ts_op_map.get((t_hi // 1000) * 1000, -1)
                op_idx = H.OP_TO_IDX.get(op_at, -1)
                # Within-operation check
                ops_win = {ts_op_map.get(tt, -1) for tt in range((t_lo // 1000) * 1000, ((t_hi + 3000) // 1000) * 1000, 1000)}
                within_op = (len(ops_win) == 1 and op_idx >= 0)
                if split == "S1" and within_op:
                    audit["n_within_op_s1"] += 1

                c = cont[split]
                c["ctx"].append(sc); c["fut3"].append(sf3)
                c["d1"].append(d1); c["dm1"].append(dm1); c["ms1"].append(ms1); c["msm1"].append(msm1)
                c["d3"].append(d3); c["dm3"].append(dm3); c["ms3"].append(ms3); c["msm3"].append(msm3)
                c["cp"].append(cp); c["fp1"].append(fp1); c["fp3"].append(fp3); c["lv"].append(lv)
                c["f0"].append(f0); c["user"].append(u); c["meta"].append((u, s, op_idx, t_hi))
                c["within_op"].append(within_op)

            if ctx_s == 3.0:
                for i in range(len(runs) - 1):
                    co, cb, cts, cte, _, cel = runs[i]
                    no, nb, nts, _, _, _ = runs[i + 1]
                    if nb != cb: continue
                    t_hi = nts - 3000; t_lo = t_hi - 3000
                    box_start = cts - int(cel * 1000)
                    regB = (t_lo >= box_start) and (t_hi >= cts) and (t_hi <= cte + 1000)
                    regC = (t_lo >= cts) and (t_hi <= cte + 1000)
                    if not (regB or regC): continue
                    kl = B._extract_kpt_ladder(ts_k, kp_k, bb_k, t_lo, t_hi)
                    if kl is None: continue
                    if sens is not None and B._extract_imu_ladder(sens, t_lo, t_hi) is None: continue
                    sc, _, _, _, _ = _seq_disjoint_masked(ts_k, kp_k, bb_k, t_lo + 100 * np.arange(30), t_lo, t_hi)
                    if sc is None: continue
                    h1 = (runs[i - 1][0],) if i >= 1 and runs[i - 1][1] == cb else ()
                    ev = {
                        "user": u, "session": s, "scenario": scen, "box": cb,
                        "cur": co, "nxt": no, "h1": h1,
                        "is_can": (no == H.OPS[(H.OP_TO_IDX[co] + 1) % H.K]),
                        "f0": kl[0], "seq": sc,
                    }
                    if u in H.S1_USERS:
                        if regB: sem_s1_b.append(ev)
                        if regC: sem_s1_c.append(ev)
                    else:
                        if regB: sem_u_b.append(ev)
                        if regC: sem_u_c.append(ev)

    audit_summary = {
        "n_disjoint_ok": audit["n_disjoint_ok"],
        "n_disjoint_fail": audit["n_disjoint_fail"],
        "dup_ctx": audit["dup_ctx"], "dup_fut": audit["dup_fut"],
        "max_dt_miss_ctx_ms": audit["max_dt_miss_ctx_ms"],
        "max_dt_miss_fut_ms": audit["max_dt_miss_fut_ms"],
        "clip_frac": float(audit["n_clip"] / max(audit["n_elem"], 1)),
        "scale_q05_q50_q95": [float(np.quantile(audit["scales"], q)) for q in (0.05, 0.50, 0.95)],
        "mean_ub_conf": float(np.mean(audit["ub_conf"])),
        "frac_low_conf_ub": float(np.mean(audit["frac_low_conf_ub"])),
        "n_within_op_s1": audit["n_within_op_s1"],
    }
    return cont, audit_summary, sem_s1_c, sem_s1_b, sem_u_c, sem_u_b


def _to_arrays(c):
    return {
        "ctx": np.asarray(c["ctx"], dtype=np.float32),
        "fut3": np.asarray(c["fut3"], dtype=np.float32),
        "d1": np.asarray(c["d1"], dtype=np.float32),
        "dm1": np.asarray(c["dm1"], dtype=np.float32),
        "ms1": np.asarray(c["ms1"], dtype=np.float32),
        "msm1": np.asarray(c["msm1"], dtype=np.float32),
        "d3": np.asarray(c["d3"], dtype=np.float32),
        "dm3": np.asarray(c["dm3"], dtype=np.float32),
        "ms3": np.asarray(c["ms3"], dtype=np.float32),
        "msm3": np.asarray(c["msm3"], dtype=np.float32),
        "cp": np.asarray(c["cp"], dtype=np.float32),
        "fp1": np.asarray(c["fp1"], dtype=np.float32),
        "fp3": np.asarray(c["fp3"], dtype=np.float32),
        "lv": np.asarray(c["lv"], dtype=np.float32),
        "f0": np.asarray(c["f0"], dtype=np.float32),
        "user": c["user"], "meta": c["meta"],
        "within_op": np.asarray(c["within_op"], dtype=bool),
    }


def _s1_norm_stats(y, m):
    cnt = np.maximum(m.sum(0), 1.0)
    mu = (y * m).sum(0) / cnt
    var = (((y - mu) ** 2) * m).sum(0) / cnt
    sd = np.maximum(np.sqrt(var), 1e-6)
    return mu.astype(np.float32), sd.astype(np.float32)


def _eval_semantic_regime(s1_evs, u_evs, enc_map, device, label):
    Xs1 = np.asarray([e["seq"] for e in s1_evs], dtype=np.float32)
    Xu = np.asarray([e["seq"] for e in u_evs], dtype=np.float32)
    yn_s1 = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in s1_evs], dtype=np.int64)
    yn_u = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in u_evs], dtype=np.int64)
    F0_s1 = np.asarray([e["f0"] for e in s1_evs], dtype=np.float64)
    F0_u = np.asarray([e["f0"] for e in u_evs], dtype=np.float64)

    off_s1, _, m_pr = A._nested_offsets_and_alpha(s1_evs, True)
    off_u = B._smoothed_pred(m_pr, u_evs, True)
    # Informative multi-successor groups in U02
    g_succ = defaultdict(set)
    for e in u_evs:
        g_succ[(e["user"], e["scenario"], e["cur"], e["h1"])].add(e["nxt"])
    info_mask = np.asarray([len(g_succ[(e["user"], e["scenario"], e["cur"], e["h1"])]) >= 2 for e in u_evs], dtype=bool)

    out = {"n_s1": len(s1_evs), "n_u02": len(u_evs), "n_informative": int(info_mask.sum()), "controls": {}, "arms": {}}
    # Controls: prior_only, intercept_only, history_residual, A_F0_linear
    out["controls"]["prior_only_lam1"] = _eval_sem_subgroups(off_u, off_u, yn_u, u_evs, info_mask)
    Wi, bi, _, _, _ = A._fit_convex_resid(None, yn_s1, off_s1, 0.01, True)
    Zi_u = off_u + bi[None, :]
    out["controls"]["intercept_only_lam1"] = _eval_sem_subgroups(Zi_u, off_u, yn_u, u_evs, info_mask)
    # History residual (cur_op + h1 one-hot)
    Hs1 = np.zeros((len(s1_evs), 20), dtype=np.float64); Hu = np.zeros((len(u_evs), 20), dtype=np.float64)
    for i, e in enumerate(s1_evs):
        Hs1[i, H.OP_TO_IDX[e["cur"]]] = 1.0
        if e["h1"]: Hs1[i, 10 + H.OP_TO_IDX[e["h1"][0]]] = 1.0
    for i, e in enumerate(u_evs):
        Hu[i, H.OP_TO_IDX[e["cur"]]] = 1.0
        if e["h1"]: Hu[i, 10 + H.OP_TO_IDX[e["h1"][0]]] = 1.0
    Wh, bh, _, _, _ = A._fit_convex_resid(Hs1, yn_s1, off_s1, 0.1, True)
    Zh_u = off_u + Hu @ Wh.T + bh[None, :]
    out["controls"]["history_residual_lam1"] = _eval_sem_subgroups(Zh_u, off_u, yn_u, u_evs, info_mask)

    mu0 = F0_s1.mean(0); sd0 = np.maximum(F0_s1.std(0), 1e-8)
    F0_tr = (F0_s1 - mu0) / sd0; F0_te = (F0_u - mu0) / sd0
    Z_f0 = {}
    for lam, c_val in ((0.0, 0.1), (0.5, 0.05), (1.0, 0.01)):
        W0, b0, _, _, _ = A._fit_convex_resid(F0_tr, yn_s1, lam * off_s1, c_val, True)
        Z_f0[lam] = lam * off_u + F0_te @ W0.T + b0[None, :]
        out["controls"][f"A_F0_linear_lam{lam}"] = _eval_sem_subgroups(Z_f0[lam], off_u, yn_u, u_evs, info_mask)
    out["controls"]["A_F0_directed_wrong_lam1"] = _directed_residual_wrong(off_u, Z_f0[1.0] - off_u, yn_u)

    for arm_name, enc_list in enc_map.items():
        arm_res = {lam: [] for lam in (0.0, 0.5, 1.0)}
        boot_vs_f0 = []; boot_vs_pr = []; dir_wr = []
        for enc in enc_list:
            Zs1 = _encode(enc, Xs1, device); Zu = _encode(enc, Xu, device)
            ms = Zs1.mean(0); ss = np.maximum(Zs1.std(0), 1e-6)
            Ztr = (Zs1 - ms) / ss; Zte = (Zu - ms) / ss
            for lam, c_val in ((0.0, 0.1), (0.5, 0.05), (1.0, 0.01)):
                W, b, _, _, _ = A._fit_convex_resid(Ztr, yn_s1, lam * off_s1, c_val, True)
                Zpred = lam * off_u + Zte @ W.T + b[None, :]
                arm_res[lam].append(_eval_sem_subgroups(Zpred, off_u, yn_u, u_evs, info_mask))
                if lam == 1.0:
                    boot_vs_f0.append(_session_box_paired_boot(Z_f0[1.0], Zpred, yn_u, u_evs))
                    boot_vs_pr.append(_session_box_paired_boot(off_u, Zpred, yn_u, u_evs))
                    dir_wr.append(_directed_residual_wrong(off_u, Zpred - off_u, yn_u))
        # Aggregate seed-mean subgroups cleanly
        agg = {}
        for lam in (0.0, 0.5, 1.0):
            keys = arm_res[lam][0].keys()
            agg[f"lam{lam}"] = {
                k: {
                    "n": arm_res[lam][0][k]["n"],
                    "top1": float(np.mean([r[k]["top1"] for r in arm_res[lam]])),
                    "mrr": float(np.mean([r[k]["mrr"] for r in arm_res[lam]])),
                    "ll": float(np.mean([r[k]["ll"] for r in arm_res[lam]])),
                    "brier": float(np.mean([r[k]["brier"] for r in arm_res[lam]])),
                }
                for k in keys
            }
        agg["boot_vs_F0_lam1_seed0"] = boot_vs_f0[0]
        agg["boot_vs_prior_lam1_seed0"] = boot_vs_pr[0]
        agg["directed_wrong_lam1_seed0"] = dir_wr[0]
        out["arms"][arm_name] = agg
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast-check", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [42] if args.fast_check else SEEDS
    epochs = 4 if args.fast_check else 40
    n_temp_reps = 5 if args.fast_check else N_TEMP_REPS
    t0 = time.perf_counter()
    print(f"PBB3BR2 START device={device} seeds={seeds} epochs={epochs} n_temp_reps={n_temp_reps}", flush=True)

    # ---- Raw post-cutoff mutation test BEFORE preprocessing ----
    ts_t, kp_t, bb_t = B._load_kpt("U0206", "S0100")
    t_lo0 = int(ts_t[100]); t_hi0 = t_lo0 + 3000
    sc0, o0, s0, ct0, _ = _seq_disjoint_masked(ts_t, kp_t, bb_t, t_lo0 + 100 * np.arange(30), t_lo0, t_hi0)
    sf0, _, _, ft0, _ = _seq_disjoint_masked(ts_t, kp_t, bb_t, t_hi0 + 100 * np.arange(30), t_hi0, t_hi0 + 3000, o0, s0)
    kp_m = kp_t.copy(); kp_m[ts_t >= t_hi0, :, :2] += 1000.0
    sc1, o1, s1, ct1, _ = _seq_disjoint_masked(ts_t, kp_m, bb_t, t_lo0 + 100 * np.arange(30), t_lo0, t_hi0)
    sf1, _, _, ft1, _ = _seq_disjoint_masked(ts_t, kp_m, bb_t, t_hi0 + 100 * np.arange(30), t_hi0, t_hi0 + 3000, o1, s1)
    leak_audit = {
        "ctx_diff": float(np.max(np.abs(sc0 - sc1))),
        "fut_diff": float(np.max(np.abs(sf0 - sf1))),
        "passed": bool(np.max(np.abs(sc0 - sc1)) == 0.0 and np.max(np.abs(sf0 - sf1)) > 0.0),
    }

    # ---- Extract primary 3s context & semantic windows ----
    cont3_raw, audit3, s1_c, s1_b, u_c, u_b = _extract_all(ctx_s=3.0, stride_ms=3000)
    S1 = _to_arrays(cont3_raw["S1"]); U02 = _to_arrays(cont3_raw["U02"])
    print(f"EXTRACT3 DONE {time.perf_counter()-t0:.1f}s | S1={len(S1['ctx'])} U02={len(U02['ctx'])} disj={audit3['n_disjoint_ok']}/{audit3['n_disjoint_fail']} within_op_S1={audit3['n_within_op_s1']}", flush=True)

    # S1-only target normalization
    d1_mu, d1_sd = _s1_norm_stats(S1["d1"], S1["dm1"])
    d3_mu, d3_sd = _s1_norm_stats(S1["d3"], S1["dm3"])
    ms1_mu, ms1_sd = _s1_norm_stats(S1["ms1"][:, None], S1["msm1"][:, None])
    ms3_mu, ms3_sd = _s1_norm_stats(S1["ms3"][:, None], S1["msm3"][:, None])

    d1n = ((S1["d1"] - d1_mu) / d1_sd).astype(np.float32)
    d3n = ((S1["d3"] - d3_mu) / d3_sd).astype(np.float32)
    ms1n = ((S1["ms1"] - ms1_mu[0]) / ms1_sd[0]).astype(np.float32)
    ms3n = ((S1["ms3"] - ms3_mu[0]) / ms3_sd[0]).astype(np.float32)

    # ---- Static-vs-temporal baselines (primary 3s, secondary 1s; LOWO-tuned!) ----
    baselines = {"3s": {}, "1s": {}}
    for hz, (y_tr, m_tr, y_te, m_te, fp_tr, mu_s, sd_s, hs) in (
        ("3s", (S1["d3"], S1["dm3"], U02["d3"], U02["dm3"], S1["fp3"], d3_mu, d3_sd, 1.5)),
        ("1s", (S1["d1"], S1["dm1"], U02["d1"], U02["dm1"], S1["fp1"], d1_mu, d1_sd, 0.5)),
    ):
        # 1. Persistence (zero disp)
        baselines[hz]["persistence_zero_disp"] = _disp_metrics(np.zeros_like(y_te), y_te, m_te, mu_s, sd_s)
        # 2. Source mean displacement
        baselines[hz]["source_mean_disp"] = _disp_metrics(np.broadcast_to(mu_s, y_te.shape), y_te, m_te, mu_s, sd_s)
        # 3. Source mean future pose minus current pose
        fp_mu = fp_tr.mean(0)
        baselines[hz]["source_mean_fut_pose_minus_cur_pose"] = _disp_metrics(fp_mu[None, :] - U02["cp"], y_te, m_te, mu_s, sd_s)
        # 4. Constant velocity (raw & LOWO-damped)
        baselines[hz]["constant_velocity_raw"] = _disp_metrics(U02["lv"] * hs, y_te, m_te, mu_s, sd_s)
        pv_cv, a_cv, _, _, _, _, _ = _lowo_ridge_fit_pred(S1["lv"], y_tr, m_tr, S1["user"], U02["lv"])
        m_cv = _disp_metrics(pv_cv, y_te, m_te, mu_s, sd_s); m_cv["lowo_alpha"] = a_cv
        baselines[hz]["constant_velocity_lowo_ridge"] = m_cv
        # 5. Last-frame Ridge
        lf_tr = S1["ctx"][:, -1, :34]; lf_te = U02["ctx"][:, -1, :34]
        pv_lf, a_lf, _, _, _, _, _ = _lowo_ridge_fit_pred(lf_tr, y_tr, m_tr, S1["user"], lf_te)
        m_lf = _disp_metrics(pv_lf, y_te, m_te, mu_s, sd_s); m_lf["lowo_alpha"] = a_lf
        baselines[hz]["last_frame_ridge"] = m_lf
        # 6. Last-frame MLP (3 seeds mean)
        mlp_preds = [_fit_mlp_probe(lf_tr, y_tr, m_tr, lf_te, sd, device, epochs=15 if args.fast_check else 25) for sd in seeds]
        mlp_mean = np.mean(mlp_preds, axis=0)
        baselines[hz]["last_frame_mlp"] = _disp_metrics(mlp_mean, y_te, m_te, mu_s, sd_s)
        # 7. Last-3-frame AR Ridge
        l3_tr = S1["ctx"][:, -3:, :34].reshape(len(S1["ctx"]), -1); l3_te = U02["ctx"][:, -3:, :34].reshape(len(U02["ctx"]), -1)
        pv_l3, a_l3, _, _, _, _, _ = _lowo_ridge_fit_pred(l3_tr, y_tr, m_tr, S1["user"], l3_te)
        m_l3 = _disp_metrics(pv_l3, y_te, m_te, mu_s, sd_s); m_l3["lowo_alpha"] = a_l3
        baselines[hz]["last3_ar_ridge"] = m_l3
        # 8. Genuine F0 Ridge
        pv_f0, a_f0, _, _, _, _, _ = _lowo_ridge_fit_pred(S1["f0"], y_tr, m_tr, S1["user"], U02["f0"])
        m_f0 = _disp_metrics(pv_f0, y_te, m_te, mu_s, sd_s); m_f0["lowo_alpha"] = a_f0
        baselines[hz]["genuine_F0_ridge"] = m_f0
        # 9. Full-context Ridge
        fc_tr = S1["ctx"][:, :, :34].reshape(len(S1["ctx"]), -1); fc_te = U02["ctx"][:, :, :34].reshape(len(U02["ctx"]), -1)
        pv_fc, a_fc, _, _, _, _, _ = _lowo_ridge_fit_pred(fc_tr, y_tr, m_tr, S1["user"], fc_te)
        m_fc = _disp_metrics(pv_fc, y_te, m_te, mu_s, sd_s); m_fc["lowo_alpha"] = a_fc
        baselines[hz]["full_context_ridge"] = m_fc

    print(f"BASELINES DONE {time.perf_counter()-t0:.1f}s | 3s zero={baselines['3s']['persistence_zero_disp']['disp_mse']:.4f} mean={baselines['3s']['source_mean_disp']['disp_mse']:.4f} lf_r={baselines['3s']['last_frame_ridge']['disp_mse']:.4f} l3_ar={baselines['3s']['last3_ar_ridge']['disp_mse']:.4f} f0={baselines['3s']['genuine_F0_ridge']['disp_mse']:.4f} fc={baselines['3s']['full_context_ridge']['disp_mse']:.4f}", flush=True)

    # ---- Matched representation arms (3 paired seeds, independent RNG streams) ----
    arm_specs = [
        ("B_rand_frozen", None),
        ("E_future_phys_disp", None),
        ("E_future_phys_disp_spd_ablation", None),
        ("F_jepa_pooled_correct", "correct"),
        ("F_jepa_pooled_global_wrong", "global_wrong"),
        ("F_jepa_pooled_matched_wrong", "matched_wrong"),
        ("F_jepa_pooled_pose_matched_neg", "pose_matched_neg"),
        ("G_jepa_token_correct", "correct"),
        ("G_jepa_token_global_wrong", "global_wrong"),
        ("G_jepa_token_matched_wrong", "matched_wrong"),
        ("G_jepa_token_pose_matched_neg", "pose_matched_neg"),
    ]
    primary_for_sem = ["B_rand_frozen", "E_future_phys_disp", "F_jepa_pooled_correct", "G_jepa_token_correct"]
    sem_enc_map = defaultdict(list)
    arms_out = {}
    pair_coverage = {}
    ema_receipts = {}

    for arm_name, pair_mode in arm_specs:
        sr = []
        for sd in seeds:
            pair_rng = np.random.default_rng(sd + 2000)
            pidx = None; vmask = None
            if pair_mode is not None:
                pidx, cov = _build_pair_indices(S1["meta"], S1["cp"], pair_mode, pair_rng)
                vmask = cov.get("valid_mask", None)
                if sd == seeds[0]:
                    pair_coverage[arm_name] = {k: v for k, v in cov.items() if k != "valid_mask"}

            enc, h1, h3, tmeta, ema_snap = _train_arm(
                arm_name, S1["ctx"], S1["fut3"], d1n, S1["dm1"], d3n, S1["dm3"],
                ms1n, S1["msm1"], ms3n, S1["msm3"], pidx, vmask, sd, epochs, device, ctx_len=30,
            )
            if sd == 42 and not args.fast_check:
                ck = {"enc": enc.state_dict()}
                if h1 is not None: ck["h1"] = h1.state_dict()
                if h3 is not None: ck["h3"] = h3.state_dict()
                torch.save(ck, os.path.join(CKPT_DIR, f"{arm_name}_seed42.pt"))
                if ema_snap is not None:
                    np.savez(os.path.join(CKPT_DIR, f"{arm_name}_ema_step0.npz"), **ema_snap)
                    ema_receipts[arm_name] = {"m": ema_snap["m"], "ema_step0_err": tmeta["ema_step0_err"]}

            if arm_name in primary_for_sem:
                sem_enc_map[arm_name].append(enc)

            Zs1 = _encode(enc, S1["ctx"], device); Zu = _encode(enc, U02["ctx"], device)
            eff_r = _effective_rank(Zu)
            # Linear Ridge probe (LOWO-tuned!)
            pr3_r, a3, _, W3_pr, ym3_pr, mu3_pr, sd3_pr = _lowo_ridge_fit_pred(Zs1, S1["d3"], S1["dm3"], S1["user"], Zu)
            pr1_r, a1, _, _, _, _, _ = _lowo_ridge_fit_pred(Zs1, S1["d1"], S1["dm1"], S1["user"], Zu)
            m3_r = _disp_metrics(pr3_r, U02["d3"], U02["dm3"], d3_mu, d3_sd); m3_r["lowo_alpha"] = a3
            m1_r = _disp_metrics(pr1_r, U02["d1"], U02["dm1"], d1_mu, d1_sd); m1_r["lowo_alpha"] = a1

            # Matched nonlinear MLP probe
            pr3_m = _fit_mlp_probe(Zs1, S1["d3"], S1["dm3"], Zu, sd, device, epochs=12 if args.fast_check else 20)
            m3_m = _disp_metrics(pr3_m, U02["d3"], U02["dm3"], d3_mu, d3_sd)

            # Native end-to-end heads for E_future_phys*
            native = None
            if arm_name.startswith("E_future_phys"):
                with torch.no_grad():
                    Zut = torch.from_numpy(Zu).to(device)
                    p1n = h1(Zut).cpu().numpy()[:, :12] * d1_sd + d1_mu
                    p3n = h3(Zut).cpu().numpy()[:, :12] * d3_sd + d3_mu
                native = {
                    "1s": _disp_metrics(p1n, U02["d1"], U02["dm1"], d1_mu, d1_sd),
                    "3s": _disp_metrics(p3n, U02["d3"], U02["dm3"], d3_mu, d3_sd),
                }

            # 100x temporal controls for ALL primary arms & ALL seeds!
            t_ctrl = None
            if arm_name in primary_for_sem:
                Xs1_sem = np.asarray([e["seq"] for e in s1_c], dtype=np.float32)
                Xu_sem = np.asarray([e["seq"] for e in u_c], dtype=np.float32)
                ys1_sem = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in s1_c], dtype=np.int64)
                yu_sem = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in u_c], dtype=np.int64)
                Z_sem_s1 = _encode(enc, Xs1_sem, device)
                t_ctrl = _temporal_controls_100(
                    enc, h3 if arm_name.startswith("E_future_phys") else None, d3_mu, d3_sd,
                    U02["ctx"], U02["d3"], U02["dm3"], W3_pr, ym3_pr, mu3_pr, sd3_pr,
                    Xu_sem, Z_sem_s1, ys1_sem, yu_sem, device, sd, n_reps=n_temp_reps,
                )

            sr.append({
                "seed": sd, "train_meta": tmeta, "effective_rank": eff_r,
                "phys_3s_ridge": m3_r, "phys_1s_ridge": m1_r, "phys_3s_mlp": m3_m,
                "native": native, "temporal_controls": t_ctrl,
            })

        mean_d3_r = float(np.mean([s["phys_3s_ridge"]["disp_mse"] for s in sr]))
        mean_d1_r = float(np.mean([s["phys_1s_ridge"]["disp_mse"] for s in sr]))
        mean_d3_m = float(np.mean([s["phys_3s_mlp"]["disp_mse"] for s in sr]))
        mean_effr = float(np.mean([s["effective_rank"] for s in sr]))
        mean_nat3 = float(np.mean([s["native"]["3s"]["disp_mse"] for s in sr])) if sr[0]["native"] else None
        arms_out[arm_name] = {
            "mean": {"effR": mean_effr, "phys_3s_ridge": mean_d3_r, "phys_1s_ridge": mean_d1_r,
                     "phys_3s_mlp": mean_d3_m, "phys_3s_native": mean_nat3},
            "per_seed": sr,
        }
        print(f"ARM {arm_name:32s} | d3r={mean_d3_r:.4f} d3m={mean_d3_m:.4f} d1r={mean_d1_r:.4f} nat3={str(round(mean_nat3,4)) if mean_nat3 else '—':>6s} effR={mean_effr:4.1f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # ---- Sensitivities: (1) within-operation sampling, (2) 6s context ----
    sens = {}
    # (1) Within-operation sampling
    wi = S1["within_op"]
    wi_out = {}
    for arm_name, pmode in (("E_future_phys_disp", None), ("G_jepa_token_correct", "correct")):
        d3s = []
        for sd in seeds:
            pidx = np.arange(int(wi.sum()), dtype=np.int64) if pmode else None
            enc, _, h3, _, _ = _train_arm(
                arm_name, S1["ctx"][wi], S1["fut3"][wi], d1n[wi], S1["dm1"][wi], d3n[wi], S1["dm3"][wi],
                ms1n[wi], S1["msm1"][wi], ms3n[wi], S1["msm3"][wi], pidx, None, sd, epochs, device, ctx_len=30,
            )
            Zu = _encode(enc, U02["ctx"], device); Zs1 = _encode(enc, S1["ctx"][wi], device)
            pr3, _, _, _, _, _, _ = _lowo_ridge_fit_pred(Zs1, S1["d3"][wi], S1["dm3"][wi], [u for u, f in zip(S1["user"], wi) if f], Zu)
            d3s.append(_disp_metrics(pr3, U02["d3"], U02["dm3"])["disp_mse"])
        wi_out[arm_name] = {"n_s1_within_op": int(wi.sum()), "mean_3s_ridge_disp_mse": float(np.mean(d3s))}
    sens["within_operation_sampling"] = wi_out

    # (2) 6s-context sensitivity
    cont6_raw, audit6, _, _, _, _ = _extract_all(ctx_s=6.0, stride_ms=6000)
    S1_6 = _to_arrays(cont6_raw["S1"]); U02_6 = _to_arrays(cont6_raw["U02"])
    d1m6, d1s6 = _s1_norm_stats(S1_6["d1"], S1_6["dm1"])
    d3m6, d3s6 = _s1_norm_stats(S1_6["d3"], S1_6["dm3"])
    d1n6 = ((S1_6["d1"] - d1m6) / d1s6).astype(np.float32)
    d3n6 = ((S1_6["d3"] - d3m6) / d3s6).astype(np.float32)
    c6_out = {"n_s1": len(S1_6["ctx"]), "n_u02": len(U02_6["ctx"]), "audit": audit6}
    for arm_name, pmode in (("E_future_phys_disp", None), ("G_jepa_token_correct", "correct")):
        d3s = []
        for sd in seeds:
            pidx = np.arange(len(S1_6["ctx"]), dtype=np.int64) if pmode else None
            enc, _, h3, _, _ = _train_arm(
                arm_name, S1_6["ctx"], S1_6["fut3"], d1n6, S1_6["dm1"], d3n6, S1_6["dm3"],
                np.zeros(len(S1_6["ctx"]), np.float32), np.zeros(len(S1_6["ctx"]), np.float32),
                np.zeros(len(S1_6["ctx"]), np.float32), np.zeros(len(S1_6["ctx"]), np.float32),
                pidx, None, sd, epochs, device, ctx_len=60,
            )
            Zu = _encode(enc, U02_6["ctx"], device); Zs1 = _encode(enc, S1_6["ctx"], device)
            pr3, _, _, _, _, _, _ = _lowo_ridge_fit_pred(Zs1, S1_6["d3"], S1_6["dm3"], S1_6["user"], Zu)
            d3s.append(_disp_metrics(pr3, U02_6["d3"], U02_6["dm3"])["disp_mse"])
        c6_out[arm_name] = {"mean_3s_ridge_disp_mse": float(np.mean(d3s))}
    sens["context_6s"] = c6_out
    print(f"SENS DONE {time.perf_counter()-t0:.1f}s", flush=True)

    # ---- Complete semantic evaluation (regC_h3 AND regB_h3) ----
    sem_regC = _eval_semantic_regime(s1_c, u_c, sem_enc_map, device, "regC_h3")
    sem_regB = _eval_semantic_regime(s1_b, u_b, sem_enc_map, device, "regB_h3")

    # Save replay metadata npz for independent verifier
    np.savez(
        os.path.join(PRIV_OUT, "replay_meta.npz"),
        d1_mu=d1_mu, d1_sd=d1_sd, d3_mu=d3_mu, d3_sd=d3_sd,
        ms1_mu=ms1_mu, ms1_sd=ms1_sd, ms3_mu=ms3_mu, ms3_sd=ms3_sd,
    )

    out = {
        "schema": "pbb3br2-results-v1",
        "classification": "RETROSPECTIVE_DEVELOPMENT_ON_EXPOSED_WORKERS",
        "fast_check": bool(args.fast_check),
        "device": str(device),
        "protocol_file": "acmmm/paper_b/pbb3br2/CMJ_PBB3BR2_PROTOCOL_FROZEN.json",
        "leakage_audit_raw_post_cutoff": leak_audit,
        "raw_audit_3s": audit3,
        "counts": {"cont3_S1": len(S1["ctx"]), "cont3_U02": len(U02["ctx"]),
                   "sem_S1_C": len(s1_c), "sem_S1_B": len(s1_b), "sem_U02_C": len(u_c), "sem_U02_B": len(u_b)},
        "pair_coverage": pair_coverage,
        "ema_step0_receipts": ema_receipts,
        "baselines": _round_keep_tiny(baselines),
        "arms": _round_keep_tiny(arms_out),
        "sensitivities": _round_keep_tiny(sens),
        "semantic": {"regC_h3": _round_keep_tiny(sem_regC), "regB_h3": _round_keep_tiny(sem_regB)},
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    fname = "CMJ_PBB3BR2_FASTCHECK.json" if args.fast_check else "CMJ_PBB3BR2_RESULTS.json"
    with open(os.path.join(THIS, fname), "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(f"PBB3BR2_DONE file={fname} wall={out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
