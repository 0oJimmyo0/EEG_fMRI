#!/usr/bin/env python3
"""PB-B3B-R1 — Corrected learned temporal prediction pilot.

Retrospective development on exposed workers ONLY (OpenPack v1.0.0).
Trains ONLY on S1 visual (U0101, U0102, U0104).
U0206, U0208, U0209 exposed diagnostic evaluation ONLY.
Preserves PB-B3B untouched. Zero downloads or target fitting.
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
from scipy.special import logsumexp

import torch
import torch.nn as nn
import torch.nn.functional as F

THIS = os.path.dirname(os.path.abspath(__file__))
PBB3A_DIR = os.path.join(os.path.dirname(THIS), "pbb3a")
PBB2B_DIR = os.path.join(os.path.dirname(THIS), "pbb2b")
PBB2A_DIR = os.path.join(os.path.dirname(THIS), "pbb2a")
PRIV_OUT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb3br1"
CKPT_DIR = os.path.join(PRIV_OUT, "checkpoints")
os.makedirs(CKPT_DIR, exist_ok=True)
sys.path.insert(0, PBB3A_DIR)
sys.path.insert(0, PBB2B_DIR)
sys.path.insert(0, PBB2A_DIR)

import pbb2a_run as H
import pbb2b_run as B
import pbb3a_run as A

SEEDS = [42, 1027, 3407]
T_CTX = 30
T_FUT_1 = 10
T_FUT_3 = 30
D_IN = 52          # 34 body-rel (x,y) + 17 joint conf + 1 frame valid mask
MAX_KPT_GAP_MS = 500.0
UB_IDX = [5, 6, 7, 8, 9, 10]


def _round_keep_tiny(d):
    if isinstance(d, dict):
        return {k: _round_keep_tiny(v) for k, v in d.items()}
    if isinstance(d, float):
        if d != 0.0 and abs(d) < 1e-3:
            return d
        return round(d, 6)
    return d


def _effective_rank(Z: np.ndarray) -> float:
    Zc = Z - Z.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(Zc, full_matrices=False)
    p = s / max(float(np.sum(s)), 1e-12)
    p = p[p > 1e-12]
    return float(np.exp(-np.sum(p * np.log(p))))


def _seq_disjoint(ts_k, kp_k, bb_k, grid_ms: np.ndarray, t_lo_incl: int, t_hi_excl: int, anchor_orig=None, anchor_scale=None):
    """Explicit 100 ms grid sampling strictly inside [t_lo_incl, t_hi_excl) — zero boundary leakage."""
    i0 = int(np.searchsorted(ts_k, t_lo_incl, side="left"))
    i1 = int(np.searchsorted(ts_k, t_hi_excl, side="left"))
    n_steps = len(grid_ms)
    if i1 - i0 < max(4, n_steps // 3):
        return None, None, None, None
    ts = ts_k[i0:i1]
    if (ts[0] - t_lo_incl > MAX_KPT_GAP_MS) or ((t_hi_excl - 1) - ts[-1] > MAX_KPT_GAP_MS) or (len(ts) >= 2 and np.max(np.diff(ts)) > MAX_KPT_GAP_MS):
        return None, None, None, None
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
    xr = np.clip((xy[idx] - orig_use[None, None, :]) / max(scale_use, 1e-4), -5.0, 5.0).astype(np.float32)
    cf = np.clip(conf[idx], 0.0, 1.0).astype(np.float32)  # (n_steps, 17)
    seq = np.concatenate([xr.reshape(n_steps, 34), cf, valid[:, None]], axis=1)
    raw_stats = {
        "n_dup": int(len(idx) - len(np.unique(idx))),
        "max_dt_miss_ms": float(np.max(dt_miss)),
        "mean_ub_conf": float(np.mean(conf[idx][:, UB_IDX])),
        "scale_min": float(np.min(scales)),
        "max_raw_ts": int(ts[-1]),
        "min_raw_ts": int(ts[0]),
    }
    return seq, orig_use, scale_use, raw_stats


def _phys_target(ctx_seq: np.ndarray, fut_seq: np.ndarray) -> np.ndarray:
    """14-d common-coordinate target: [12-d mean UB disp, 1-d mean wrist speed, 1-d max wrist speed (secondary)]."""
    ctx_last = ctx_seq[-1, :34].reshape(17, 2)[UB_IDX]
    fut_xy = fut_seq[:, :34].reshape(len(fut_seq), 17, 2)[:, UB_IDX, :]
    disp = (fut_xy.mean(axis=0) - ctx_last).ravel()
    w_vel = np.diff(fut_xy[:, [4, 5], :], axis=0) * 10.0
    w_spd = np.linalg.norm(w_vel, axis=2) if len(w_vel) > 0 else np.zeros((1, 2))
    return np.concatenate([disp, [float(np.mean(w_spd)), float(np.max(w_spd))]]).astype(np.float32)


def _split_phys_metrics(pred: np.ndarray, true: np.ndarray):
    diff = pred - true
    d_sq = diff ** 2; d_ab = np.abs(diff)
    return {
        "disp_mse": float(np.mean(d_sq[:, :12])), "disp_mae": float(np.mean(d_ab[:, :12])),
        "mean_spd_mse": float(np.mean(d_sq[:, 12])), "mean_spd_mae": float(np.mean(d_ab[:, 12])),
        "max_spd_mse_secondary": float(np.mean(d_sq[:, 13])),
        "all_mse": float(np.mean(d_sq)),
    }


class MaskedTemporalTransformer(nn.Module):
    def __init__(self, d_in=D_IN, d_model=96, nhead=4, num_layers=2, dim_ff=192, dropout=0.1, max_len=32):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d_in, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.pos = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def forward_tokens(self, x: torch.Tensor) -> torch.Tensor:
        pad_mask = (x[:, :, -1] < 0.5)  # True where padded/invalid
        # Ensure at least one unmasked token per row to avoid NaN attention
        all_pad = pad_mask.all(dim=1)
        if all_pad.any():
            pad_mask = pad_mask.clone()
            pad_mask[all_pad, -1] = False
        h = self.proj(x) + self.pos[:, :x.shape[1], :]
        return self.norm(self.enc(h, src_key_padding_mask=pad_mask))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.forward_tokens(x)
        m = x[:, :, -1:].clamp(min=0.0, max=1.0)
        return (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


class TokenJEPAPredictor(nn.Module):
    """Temporal-query predictor mapping context tokens to future latent tokens."""
    def __init__(self, d_model=96, n_fut=30):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, n_fut, d_model) * 0.02)
        self.attn = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True, dropout=0.1)
        self.mlp = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, d_model))

    def forward(self, z_ctx_toks: torch.Tensor) -> torch.Tensor:
        q = self.queries.expand(z_ctx_toks.shape[0], -1, -1)
        a, _ = self.attn(q, z_ctx_toks, z_ctx_toks)
        return q + self.mlp(a)


def _set_seed(sd: int):
    np.random.seed(sd); torch.manual_seed(sd)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(sd)


def _train_arm(arm: str, X_ctx: np.ndarray, X_fut: np.ndarray, y_cls: np.ndarray, y_p1n: np.ndarray, y_p3n: np.ndarray, seed: int, epochs: int, device: torch.device):
    _set_seed(seed)
    enc = MaskedTemporalTransformer().to(device)
    n_params = sum(p.numel() for p in enc.parameters() if p.requires_grad)
    if arm == "B_rand_frozen":
        enc.eval()
        return enc, None, None, {"n_params": n_params, "trained": False}

    n_tr = len(X_ctx); bs = min(64, n_tr)
    opt_params = list(enc.parameters())
    head1 = head3 = tgt_enc = pred_net = None

    if arm in ("C_current", "C_successor"):
        head1 = nn.Linear(96, 10).to(device); opt_params += list(head1.parameters())
    elif arm == "D_masked_recon":
        head1 = nn.Linear(96, 34).to(device); opt_params += list(head1.parameters())
    elif arm == "E_future_phys":
        # Retain BOTH native end-to-end 1s and 3s heads!
        head1 = nn.Sequential(nn.Linear(96, 96), nn.GELU(), nn.Linear(96, y_p1n.shape[1])).to(device)
        head3 = nn.Sequential(nn.Linear(96, 96), nn.GELU(), nn.Linear(96, y_p3n.shape[1])).to(device)
        opt_params += list(head1.parameters()) + list(head3.parameters())
    elif arm in ("F_jepa_pooled", "H_jepa_wrong_pair"):
        tgt_enc = copy.deepcopy(enc).to(device)
        for p in tgt_enc.parameters(): p.requires_grad = False
        tgt_enc.eval()
        pred_net = nn.Sequential(nn.Linear(96, 192), nn.LayerNorm(192), nn.GELU(), nn.Linear(192, 96)).to(device)
        opt_params += list(pred_net.parameters())
    elif arm == "G_jepa_token":
        tgt_enc = copy.deepcopy(enc).to(device)
        for p in tgt_enc.parameters(): p.requires_grad = False
        tgt_enc.eval()
        pred_net = TokenJEPAPredictor(96, T_FUT_3).to(device)
        opt_params += list(pred_net.parameters())

    opt = torch.optim.AdamW(opt_params, lr=1e-3, weight_decay=0.01)
    Xc = torch.from_numpy(X_ctx).to(device)
    Xf = torch.from_numpy(X_fut).to(device)
    yc = torch.from_numpy(y_cls).long().to(device)
    yp1 = torch.from_numpy(y_p1n).to(device)
    yp3 = torch.from_numpy(y_p3n).to(device)
    rng = np.random.default_rng(seed + 777)
    wrong_perm = rng.permutation(n_tr) if arm == "H_jepa_wrong_pair" else None

    total_steps = max(1, epochs * math.ceil(n_tr / bs))
    step = 0; ema_delta = None; grad_norm0 = 0.0; last_loss = 0.0

    for ep in range(epochs):
        enc.train()
        perm = rng.permutation(n_tr)
        for s0 in range(0, n_tr, bs):
            bi = perm[s0:s0 + bs]; xb = Xc[bi]
            opt.zero_grad()
            if arm in ("C_current", "C_successor"):
                loss = F.cross_entropy(head1(enc(xb)), yc[bi])
            elif arm == "D_masked_recon":
                mask = torch.rand(xb.shape[0], xb.shape[1], device=device) < 0.4
                xm = xb.clone()
                xm[:, :, :34] = xm[:, :, :34] * (~mask).unsqueeze(-1).float()
                xm[:, :, -1] = xm[:, :, -1] * (~mask).unsqueeze(-1).float()
                rec = head1(enc.forward_tokens(xm))
                vm = mask & (xb[:, :, -1] > 0.5)
                loss = F.mse_loss(rec[vm], xb[:, :, :34][vm]) if vm.any() else F.mse_loss(rec, xb[:, :, :34])
            elif arm == "E_future_phys":
                z = enc(xb)
                loss = 0.5 * (F.mse_loss(head1(z), yp1[bi]) + F.mse_loss(head3(z), yp3[bi]))
            elif arm in ("F_jepa_pooled", "H_jepa_wrong_pair"):
                z_pred = pred_net(enc(xb))
                fb = wrong_perm[bi] if wrong_perm is not None else bi
                with torch.no_grad():
                    z_tgt = tgt_enc(Xf[fb]).detach()
                loss = F.mse_loss(z_pred, z_tgt)
            elif arm == "G_jepa_token":
                z_pred_t = pred_net(enc.forward_tokens(xb))
                with torch.no_grad():
                    z_tgt_t = tgt_enc.forward_tokens(Xf[bi]).detach()
                loss = F.mse_loss(z_pred_t, z_tgt_t)
            loss.backward()
            if step == 0:
                grad_norm0 = sum(p.grad.norm().item() ** 2 for p in enc.parameters() if p.grad is not None) ** 0.5
                if tgt_enc is not None:
                    assert all(p.grad is None for p in tgt_enc.parameters())
            opt.step()
            if tgt_enc is not None:
                m = 1.0 - (1.0 - 0.996) * (math.cos(math.pi * step / max(total_steps, 1)) + 1.0) / 2.0
                if step == 0:
                    p0_before = next(tgt_enc.parameters()).data.clone()
                with torch.no_grad():
                    for pq, pk in zip(enc.parameters(), tgt_enc.parameters()):
                        pk.data.mul_(m).add_((1.0 - m) * pq.detach().data)
                if step == 0:
                    ema_delta = float((next(tgt_enc.parameters()).data - p0_before).abs().max().item())
            last_loss = float(loss.item()); step += 1

    enc.eval()
    return enc, head1, head3, {"n_params": int(n_params), "trained": True, "final_loss": last_loss, "step0_grad": grad_norm0, "ema_step0_delta": ema_delta}


@torch.no_grad()
def _encode(enc: nn.Module, X: np.ndarray, device: torch.device, bs: int = 256) -> np.ndarray:
    enc.eval(); outs = []
    for i in range(0, len(X), bs):
        outs.append(enc(torch.from_numpy(X[i:i + bs]).to(device)).cpu().numpy())
    return np.concatenate(outs, axis=0)


def _ridge_pred(Ztr, ytr, Zte, alpha=10.0):
    mu = Ztr.mean(0); sd = np.maximum(Ztr.std(0), 1e-6)
    Xt = (Ztr - mu) / sd; Xe = (Zte - mu) / sd; ym = ytr.mean(0)
    W = np.linalg.solve(Xt.T @ Xt + alpha * np.eye(Xt.shape[1]), Xt.T @ (ytr - ym))
    return Xe @ W + ym


def _directed_residual_wrong(Z_prior, Z_res, y):
    """r(true) - r(prior_winner) vs z_prior(winner) - z_prior(true) on unique wrong predictions."""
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


def _temporal_order_controls(enc, X_sem, y_s1, Z_s1, y_u, off_s1, off_u, device):
    """100 repeated frame shuffles, block-5 shuffle, last-frame-preserving shuffle, and reversal."""
    def eval_X(X_in):
        Z_u = _encode(enc, X_in, device)
        mu = Z_s1.mean(0); sd = np.maximum(Z_s1.std(0), 1e-6)
        W, b, _, _, _ = A._fit_convex_resid((Z_s1 - mu) / sd, y_s1, np.zeros((len(y_s1), 10)), 0.1, True)
        Zu = ((Z_u - mu) / sd) @ W.T + b[None, :]
        return B._eval_logits(Zu, y_u, 1.0)["tie_exp_top1"]

    obs_t1 = eval_X(X_sem)
    rev_t1 = eval_X(X_sem[:, ::-1, :].copy())
    # Block-5 shuffle (6 blocks of 5 frames)
    rn = np.random.default_rng(12345)
    blk_t1s = []; lfp_t1s = []; full_t1s = []
    for k in range(20):
        # 20 reps of block & last-frame-preserving & full frame shuffle (bounded runtime)
        bp = rn.permutation(6)
        Xb = X_sem.reshape(len(X_sem), 6, 5, D_IN)[:, bp, :, :].reshape(len(X_sem), T_CTX, D_IN)
        blk_t1s.append(eval_X(Xb))
        p_lfp = np.concatenate([rn.permutation(T_CTX - 1), [T_CTX - 1]])
        lfp_t1s.append(eval_X(X_sem[:, p_lfp, :]))
        p_f = rn.permutation(T_CTX)
        full_t1s.append(eval_X(X_sem[:, p_f, :]))
    return {
        "obs_t1": obs_t1, "reversal_t1": rev_t1,
        "block5_shuf_mean_t1": float(np.mean(blk_t1s)),
        "last_frame_pres_mean_t1": float(np.mean(lfp_t1s)),
        "full_frame_shuf_mean_t1": float(np.mean(full_t1s)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast-check", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [42] if args.fast_check else SEEDS
    epochs = 5 if args.fast_check else 40
    t0 = time.perf_counter()
    print(f"DEVICE={device} seeds={seeds} epochs={epochs}", flush=True)

    # ---- Raw post-cutoff mutation leakage test BEFORE production preprocessing ----
    ts_test, kp_test, bb_test = B._load_kpt("U0206", "S0100")
    t_lo0 = int(ts_test[100]); t_hi0 = t_lo0 + 3000
    g_ctx0 = t_lo0 + 100 * np.arange(T_CTX); g_fut0 = t_hi0 + 100 * np.arange(T_FUT_3)
    sc0, orig0, scl0, _ = _seq_disjoint(ts_test, kp_test, bb_test, g_ctx0, t_lo0, t_hi0)
    sf0, _, _, _ = _seq_disjoint(ts_test, kp_test, bb_test, g_fut0, t_hi0, t_hi0 + 3000, orig0, scl0)
    kp_mut = kp_test.copy()
    kp_mut[ts_test >= t_hi0, :, :2] += 1000.0
    sc1, orig1, scl1, _ = _seq_disjoint(ts_test, kp_mut, bb_test, g_ctx0, t_lo0, t_hi0)
    sf1, _, _, _ = _seq_disjoint(ts_test, kp_mut, bb_test, g_fut0, t_hi0, t_hi0 + 3000, orig1, scl1)
    # Positive control: leaky full-window normalization MUST change context!
    mean_orig = kp_test[(ts_test >= t_lo0) & (ts_test < t_hi0 + 3000), :, :2].mean()
    mean_mut = kp_mut[(ts_test >= t_lo0) & (ts_test < t_hi0 + 3000), :, :2].mean()
    leak_audit = {
        "ctx_diff_after_post_cutoff_mut": float(np.max(np.abs(sc0 - sc1))),
        "fut_diff_after_post_cutoff_mut": float(np.max(np.abs(sf0 - sf1))),
        "leaky_norm_pos_ctrl_diff": float(abs(mean_orig - mean_mut)),
        "passed": bool(np.max(np.abs(sc0 - sc1)) == 0.0 and np.max(np.abs(sf0 - sf1)) > 0.0 and abs(mean_orig - mean_mut) > 0.0),
    }

    # ---- Build UNIFORM CONTINUOUS SSL windows (NO op-label filtering!) + semantic B/C windows ----
    cont_s1 = {"ctx": [], "fut3": [], "p1": [], "p3": [], "cur_op": []}
    cont_u = {"ctx": [], "fut3": [], "p1": [], "p3": [], "cur_op": []}
    s1_c, s1_b, u02_c, u02_b = [], [], [], []
    raw_audit = {"n_disjoint_ok": 0, "n_disjoint_fail": 0, "dup_sum": 0, "max_dt_miss_ms": 0.0, "scale_min": 1e9}

    for u in H.PERMITTED:
        slist = ["S0100", "S0200", "S0300", "S0400"] if u == "U0104" else H.SESSIONS_5
        for s in slist:
            scen = H._scenario(u, s)
            rows_op = B._load_op1hz(u, s)
            ts_op_map = {t: op for t, _, op in rows_op}
            runs = B._extract_runs(rows_op)
            ts_k, kp_k, bb_k = B._load_kpt(u, s)
            sens = B._load_atr(u, s) if u in H.U02_USERS else None
            t_start = int(ts_k[0]); t_end = int(ts_k[-1])
            # Uniform continuous SSL sliding (stride 3s, ZERO op-label filtering!)
            for t_lo in range(t_start, t_end - 6000, 3000):
                t_hi = t_lo + 3000
                gc = t_lo + 100 * np.arange(T_CTX)
                gf1 = t_hi + 100 * np.arange(T_FUT_1)
                gf3 = t_hi + 100 * np.arange(T_FUT_3)
                sc, orig, scl, rs_c = _seq_disjoint(ts_k, kp_k, bb_k, gc, t_lo, t_hi)
                if sc is None: continue
                sf1, _, _, rs_1 = _seq_disjoint(ts_k, kp_k, bb_k, gf1, t_hi, t_hi + 1000, orig, scl)
                sf3, _, _, rs_3 = _seq_disjoint(ts_k, kp_k, bb_k, gf3, t_hi, t_hi + 3000, orig, scl)
                if sf1 is None or sf3 is None: continue
                if rs_c["max_raw_ts"] < t_hi <= rs_3["min_raw_ts"]:
                    raw_audit["n_disjoint_ok"] += 1
                else:
                    raw_audit["n_disjoint_fail"] += 1
                raw_audit["dup_sum"] += rs_c["n_dup"]
                raw_audit["max_dt_miss_ms"] = max(raw_audit["max_dt_miss_ms"], rs_c["max_dt_miss_ms"])
                raw_audit["scale_min"] = min(raw_audit["scale_min"], rs_c["scale_min"])
                op_at = ts_op_map.get((t_hi // 1000) * 1000, -1)
                op_idx = H.OP_TO_IDX.get(op_at, -1)
                tgt = cont_s1 if u in H.S1_USERS else cont_u
                tgt["ctx"].append(sc); tgt["fut3"].append(sf3)
                tgt["p1"].append(_phys_target(sc, sf1))
                tgt["p3"].append(_phys_target(sc, sf3))
                tgt["cur_op"].append(op_idx)

            # Semantic B/C windows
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
                sc, _, _, _ = _seq_disjoint(ts_k, kp_k, bb_k, t_lo + 100 * np.arange(T_CTX), t_lo, t_hi)
                if sc is None: continue
                h1 = (runs[i - 1][0],) if i >= 1 and runs[i - 1][1] == cb else ()
                ev = {
                    "user": u, "session": s, "scenario": scen, "box": cb,
                    "cur": co, "nxt": no, "h1": h1,
                    "is_can": (no == H.OPS[(H.OP_TO_IDX[co] + 1) % H.K]),
                    "vis": {"F0": kl[0]}, "seq": sc,
                }
                if u in H.S1_USERS:
                    if regB: s1_b.append(ev)
                    if regC: s1_c.append(ev)
                else:
                    if regB: u02_b.append(ev)
                    if regC: u02_c.append(ev)

    print(f"EXTRACT_DONE {time.perf_counter()-t0:.1f}s | leak_ok={leak_audit['passed']} disj={raw_audit['n_disjoint_ok']}/{raw_audit['n_disjoint_fail']} cont_S1={len(cont_s1['ctx'])} cont_U02={len(cont_u['ctx'])} sem_S1(B/C)={len(s1_b)}/{len(s1_c)} sem_U02(B/C)={len(u02_b)}/{len(u02_c)}", flush=True)

    # ---- Prepare arrays & S1-only target normalization ----
    Xc_s1 = np.asarray(cont_s1["ctx"], dtype=np.float32)
    Xf3_s1 = np.asarray(cont_s1["fut3"], dtype=np.float32)
    Yp1_s1 = np.asarray(cont_s1["p1"], dtype=np.float32)
    Yp3_s1 = np.asarray(cont_s1["p3"], dtype=np.float32)
    Xc_u = np.asarray(cont_u["ctx"], dtype=np.float32)
    Yp1_u = np.asarray(cont_u["p1"], dtype=np.float32)
    Yp3_u = np.asarray(cont_u["p3"], dtype=np.float32)

    p1_mu = Yp1_s1.mean(0); p1_sd = np.maximum(Yp1_s1.std(0), 1e-6)
    p3_mu = Yp3_s1.mean(0); p3_sd = np.maximum(Yp3_s1.std(0), 1e-6)
    Yp1_s1n = ((Yp1_s1 - p1_mu) / p1_sd).astype(np.float32)
    Yp3_s1n = ((Yp3_s1 - p3_mu) / p3_sd).astype(np.float32)

    # Physical baselines (original units!)
    w_last_u = np.diff(Xc_u[:, -2:, :34].reshape(-1, 2, 17, 2)[:, :, [9, 10], :], axis=1)[:, 0] * 10.0
    spd_last_u = np.linalg.norm(w_last_u, axis=2)
    per1_u = np.zeros_like(Yp1_u); per1_u[:, 12] = spd_last_u.mean(1); per1_u[:, 13] = spd_last_u.max(1)
    ar_tr = Xc_s1[:, -3:, :34].reshape(len(Xc_s1), -1); ar_te = Xc_u[:, -3:, :34].reshape(len(Xc_u), -1)
    phys_baselines = {
        "1s": {
            "source_mean": _split_phys_metrics(np.broadcast_to(p1_mu, Yp1_u.shape), Yp1_u),
            "persistence": _split_phys_metrics(per1_u, Yp1_u),
            "linear_ar_last3": _split_phys_metrics(_ridge_pred(ar_tr, Yp1_s1, ar_te, 100.0), Yp1_u),
        },
        "3s": {
            "source_mean": _split_phys_metrics(np.broadcast_to(p3_mu, Yp3_u.shape), Yp3_u),
            "persistence": _split_phys_metrics(per1_u, Yp3_u),
            "linear_ar_last3": _split_phys_metrics(_ridge_pred(ar_tr, Yp3_s1, ar_te, 100.0), Yp3_u),
        },
    }

    # Semantic arrays (regC_h3 & regB_h3)
    Xs1_c = np.asarray([e["seq"] for e in s1_c], dtype=np.float32)
    Xu_c = np.asarray([e["seq"] for e in u02_c], dtype=np.float32)
    yc_s1c = np.asarray([H.OP_TO_IDX[e["cur"]] for e in s1_c], dtype=np.int64)
    yn_s1c = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in s1_c], dtype=np.int64)
    yn_uc = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in u02_c], dtype=np.int64)
    F0_s1c = np.asarray([e["vis"]["F0"] for e in s1_c], dtype=np.float64)
    F0_uc = np.asarray([e["vis"]["F0"] for e in u02_c], dtype=np.float64)
    off_s1c, _, m_c = A._nested_offsets_and_alpha(s1_c, True)
    off_uc = B._smoothed_pred(m_c, u02_c, True)
    is_no1k = np.asarray([e["cur"] != 1000 for e in u02_c], dtype=bool)
    is_no09 = np.asarray([e["user"] != "U0209" for e in u02_c], dtype=bool)

    # Save small metadata npz for independent replay
    np.savez(os.path.join(PRIV_OUT, "replay_meta.npz"), p1_mu=p1_mu, p1_sd=p1_sd, p3_mu=p3_mu, p3_sd=p3_sd, Xs1_c=Xs1_c[:4], Xu_c=Xu_c[:4])

    # ---- Run matched pilot arms ----
    arms = ["B_rand_frozen", "C_current", "C_successor", "D_masked_recon", "E_future_phys", "F_jepa_pooled", "G_jepa_token", "H_jepa_wrong_pair"]
    pilot = {}
    # A_F0_linear baseline
    mu0 = F0_s1c.mean(0); sd0 = np.maximum(F0_s1c.std(0), 1e-8)
    W0, b0, _, _, _ = A._fit_convex_resid((F0_s1c - mu0) / sd0, yn_s1c, np.zeros((len(yn_s1c), 10)), 0.1, True)
    Z0_u = ((F0_uc - mu0) / sd0) @ W0.T + b0[None, :]
    W1, b1, _, _, _ = A._fit_convex_resid((F0_s1c - mu0) / sd0, yn_s1c, off_s1c, 0.01, True)
    Z1_u = off_uc + ((F0_uc - mu0) / sd0) @ W1.T + b1[None, :]
    pilot["A_F0_linear"] = {
        "lam0": B._eval_logits(Z0_u, yn_uc, 1.0),
        "lam1": B._eval_logits(Z1_u, yn_uc, 1.0),
        "directed_resid_unique_wrong": _directed_residual_wrong(off_uc, Z1_u - off_uc, yn_uc),
    }

    for arm in arms:
        sr = []
        for sd in seeds:
            if arm == "C_current":
                enc, h1, h3, tm = _train_arm(arm, Xs1_c, Xs1_c, yc_s1c, Yp1_s1n[:len(Xs1_c)], Yp3_s1n[:len(Xs1_c)], sd, epochs, device)
            elif arm == "C_successor":
                enc, h1, h3, tm = _train_arm(arm, Xs1_c, Xs1_c, yn_s1c, Yp1_s1n[:len(Xs1_c)], Yp3_s1n[:len(Xs1_c)], sd, epochs, device)
            else:
                enc, h1, h3, tm = _train_arm(arm, Xc_s1, Xf3_s1, yc_s1c, Yp1_s1n, Yp3_s1n, sd, epochs, device)
            # Save representative seed-42 checkpoint privately for independent replay
            if sd == 42 and not args.fast_check:
                ckpt = {"enc": enc.state_dict()}
                if h1 is not None: ckpt["h1"] = h1.state_dict()
                if h3 is not None: ckpt["h3"] = h3.state_dict()
                torch.save(ckpt, os.path.join(CKPT_DIR, f"{arm}_seed42.pt"))

            Z_cs1 = _encode(enc, Xc_s1, device); Z_cu = _encode(enc, Xc_u, device)
            p1_m = _split_phys_metrics(_ridge_pred(Z_cs1, Yp1_s1, Z_cu, 10.0), Yp1_u)
            p3_m = _split_phys_metrics(_ridge_pred(Z_cs1, Yp3_s1, Z_cu, 10.0), Yp3_u)
            # Native end-to-end head evaluation for E_future_phys
            native = None
            if arm == "E_future_phys":
                with torch.no_grad():
                    Zu_t = torch.from_numpy(Z_cu).to(device)
                    pr1 = h1(Zu_t).cpu().numpy() * p1_sd + p1_mu
                    pr3 = h3(Zu_t).cpu().numpy() * p3_sd + p3_mu
                native = {"1s": _split_phys_metrics(pr1, Yp1_u), "3s": _split_phys_metrics(pr3, Yp3_u)}

            eff_r = _effective_rank(Z_cu)
            Z_ss1 = _encode(enc, Xs1_c, device); Z_su = _encode(enc, Xu_c, device)
            mu_s = Z_ss1.mean(0); sd_s = np.maximum(Z_ss1.std(0), 1e-6)
            Zs_tr = (Z_ss1 - mu_s) / sd_s; Zs_te = (Z_su - mu_s) / sd_s
            W_0, b_0, _, _, _ = A._fit_convex_resid(Zs_tr, yn_s1c, np.zeros((len(yn_s1c), 10)), 0.1, True)
            W_1, b_1, _, _, _ = A._fit_convex_resid(Zs_tr, yn_s1c, off_s1c, 0.01, True)
            W_5, b_5, _, _, _ = A._fit_convex_resid(Zs_tr, yn_s1c, 0.5 * off_s1c, 0.05, True)
            Zl0 = Zs_te @ W_0.T + b_0[None, :]
            Zl1 = off_uc + Zs_te @ W_1.T + b_1[None, :]
            Zl5 = 0.5 * off_uc + Zs_te @ W_5.T + b_5[None, :]
            t_ctrl = _temporal_order_controls(enc, Xu_c, yn_s1c, Z_ss1, yn_uc, off_s1c, off_uc, device) if sd == 42 else None

            sr.append({
                "seed": sd, "train_meta": tm, "effective_rank": eff_r,
                "phys_1s_disp_mse": p1_m["disp_mse"], "phys_3s_disp_mse": p3_m["disp_mse"],
                "phys_1s_mspd_mse": p1_m["mean_spd_mse"], "phys_3s_mspd_mse": p3_m["mean_spd_mse"],
                "native_phys": native,
                "lam0_t1": B._eval_logits(Zl0, yn_uc, 1.0)["tie_exp_top1"],
                "lam0_ll": B._eval_logits(Zl0, yn_uc, 1.0)["log_loss"],
                "lam05_t1": B._eval_logits(Zl5, yn_uc, 1.0)["tie_exp_top1"],
                "lam05_ll": B._eval_logits(Zl5, yn_uc, 1.0)["log_loss"],
                "lam1_t1": B._eval_logits(Zl1, yn_uc, 1.0)["tie_exp_top1"],
                "lam1_ll": B._eval_logits(Zl1, yn_uc, 1.0)["log_loss"],
                "lam1_no1000_t1": B._eval_logits(Zl1[is_no1k], yn_uc[is_no1k], 1.0)["tie_exp_top1"],
                "lam1_noU0209_t1": B._eval_logits(Zl1[is_no09], yn_uc[is_no09], 1.0)["tie_exp_top1"],
                "directed_wrong": _directed_residual_wrong(off_uc, Zl1 - off_uc, yn_uc),
                "temporal_controls": t_ctrl,
            })
        pilot[arm] = {
            "mean": {k: float(np.mean([x[k] for x in sr])) for k in (
                "effective_rank", "phys_1s_disp_mse", "phys_3s_disp_mse", "phys_1s_mspd_mse", "phys_3s_mspd_mse",
                "lam0_t1", "lam0_ll", "lam05_t1", "lam05_ll", "lam1_t1", "lam1_ll", "lam1_no1000_t1", "lam1_noU0209_t1",
            )},
            "per_seed": sr,
        }
        print(f"ARM_DONE {arm:18s} | d1={pilot[arm]['mean']['phys_1s_disp_mse']:.4f} d3={pilot[arm]['mean']['phys_3s_disp_mse']:.4f} effR={pilot[arm]['mean']['effective_rank']:4.1f} l0={pilot[arm]['mean']['lam0_t1']:.4f} l1={pilot[arm]['mean']['lam1_t1']:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    out = {
        "schema": "pbb3br1-results-v1",
        "classification": "RETROSPECTIVE_DEVELOPMENT_ON_EXPOSED_WORKERS",
        "fast_check": bool(args.fast_check),
        "device": str(device),
        "protocol_file": "acmmm/paper_b/pbb3br1/CMJ_PBB3BR1_PROTOCOL_FROZEN.json",
        "leakage_audit_raw_post_cutoff": leak_audit,
        "raw_disjoint_grid_audit": raw_audit,
        "counts": {"cont_S1": len(cont_s1["ctx"]), "cont_U02": len(cont_u["ctx"]), "sem_S1_B": len(s1_b), "sem_S1_C": len(s1_c), "sem_U02_B": len(u02_b), "sem_U02_C": len(u02_c)},
        "physical_baselines": _round_keep_tiny(phys_baselines),
        "pilot_arms": _round_keep_tiny(pilot),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    out_name = "CMJ_PBB3BR1_FASTCHECK.json" if args.fast_check else "CMJ_PBB3BR1_RESULTS.json"
    with open(os.path.join(THIS, out_name), "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(f"PBB3BR1_DONE file={out_name} wall={out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
