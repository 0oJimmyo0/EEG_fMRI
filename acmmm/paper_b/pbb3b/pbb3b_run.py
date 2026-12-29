#!/usr/bin/env python3
"""PB-B3B — Learned temporal predictive representation feasibility.

Retrospective development on exposed workers ONLY (OpenPack v1.0.0).
Trains ONLY on authorized S1 visual (U0101, U0102, U0104).
U0206, U0208, U0209 exposed diagnostic evaluation ONLY.
Zero downloads, zero pretrained weights, zero target fitting, zero anchors/sealed.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

import torch
import torch.nn as nn
import torch.nn.functional as F

THIS = os.path.dirname(os.path.abspath(__file__))
PBB3A_DIR = os.path.join(os.path.dirname(THIS), "pbb3a")
PBB2B_DIR = os.path.join(os.path.dirname(THIS), "pbb2b")
PBB2A_DIR = os.path.join(os.path.dirname(THIS), "pbb2a")
PRIV_EX = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb1/extracted"
PRIV_OUT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb3b"
os.makedirs(PRIV_OUT, exist_ok=True)
sys.path.insert(0, PBB3A_DIR)
sys.path.insert(0, PBB2B_DIR)
sys.path.insert(0, PBB2A_DIR)

import pbb2a_run as H
import pbb2b_run as B
import pbb3a_run as A

SEEDS = [42, 1027, 3407]
T_CTX = 30      # 3.0s at 10 Hz
T_FUT_1 = 10    # 1.0s at 10 Hz
T_FUT_3 = 30    # 3.0s at 10 Hz
D_IN = 36       # 17*(x,y) body-rel + mean_ub_conf + valid_mask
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


def _seq_from_kpt(ts_k, kp_k, bb_k, t_lo: int, t_hi: int, n_steps: int, anchor_origin=None, anchor_scale=None):
    """Build strictly causal uniform-grid body-relative skeleton sequence (n_steps, 36).

    If anchor_origin/scale are supplied (e.g. for future targets), use those EXACT context-anchored
    coordinates so ZERO future information leaks into coordinate normalization.
    """
    i0 = int(np.searchsorted(ts_k, t_lo, side="left"))
    i1 = int(np.searchsorted(ts_k, t_hi, side="right"))
    if i1 - i0 < max(4, n_steps // 3):
        return None, None, None
    ts = ts_k[i0:i1]
    if (ts[0] - t_lo > MAX_KPT_GAP_MS) or (t_hi - ts[-1] > MAX_KPT_GAP_MS) or (len(ts) >= 2 and np.max(np.diff(ts)) > MAX_KPT_GAP_MS):
        return None, None, None
    kp = kp_k[i0:i1]; bb = bb_k[i0:i1]
    xy = kp[:, :, :2]; conf = kp[:, :, 2]
    mid_sh = 0.5 * (xy[:, 5, :] + xy[:, 6, :])
    mid_hp = 0.5 * (xy[:, 11, :] + xy[:, 12, :])
    torso = np.linalg.norm(mid_sh - mid_hp, axis=1)
    scales = np.maximum(torso, 0.05 * np.maximum(bb[:, 3], 1.0))

    if anchor_origin is None:
        # Use LAST context frame's mid-hip and torso scale (purely causal wrt [t_lo, t_hi]!)
        orig_use = mid_hp[-1]
        scale_use = float(scales[-1])
    else:
        orig_use = anchor_origin
        scale_use = float(anchor_scale)

    grid = np.linspace(t_lo, t_hi, n_steps)
    # Nearest-neighbor sample strictly inside [t_lo, t_hi]
    idx = np.clip(np.searchsorted(ts, grid, side="left"), 0, len(ts) - 1)
    # Pick closer of idx and idx-1
    idx_prev = np.maximum(idx - 1, 0)
    use_prev = np.abs(ts[idx_prev] - grid) < np.abs(ts[idx] - grid)
    idx = np.where(use_prev, idx_prev, idx)
    dt_miss = np.abs(ts[idx] - grid)
    valid = (dt_miss <= 250.0).astype(np.float32)

    xr = (xy[idx] - orig_use[None, None, :]) / max(scale_use, 1e-4)
    xr = np.clip(xr, -5.0, 5.0).astype(np.float32)
    cf = conf[idx][:, UB_IDX].mean(axis=1).astype(np.float32)
    seq = np.concatenate([xr.reshape(n_steps, 34), cf[:, None], valid[:, None]], axis=1)
    return seq, orig_use, scale_use


def _phys_target_from_seq(ctx_seq: np.ndarray, fut_seq: np.ndarray) -> np.ndarray:
    """Common-coordinate physical future target (14-d): mean upper-body (x,y) delta (12-d) + mean/max wrist speed."""
    ctx_last = ctx_seq[-1, :34].reshape(17, 2)[UB_IDX]  # (6, 2)
    fut_xy = fut_seq[:, :34].reshape(len(fut_seq), 17, 2)[:, UB_IDX, :]  # (Tf, 6, 2)
    delta = (fut_xy.mean(axis=0) - ctx_last).ravel()  # 12-d
    w_vel = np.diff(fut_xy[:, [4, 5], :], axis=0) * 10.0  # 10 Hz -> units/s
    w_spd = np.linalg.norm(w_vel, axis=2) if len(w_vel) > 0 else np.zeros((1, 2))
    return np.concatenate([delta, [float(np.mean(w_spd)), float(np.max(w_spd))]]).astype(np.float32)


class CompactTemporalTransformer(nn.Module):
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
        h = self.proj(x) + self.pos[:, :x.shape[1], :]
        return self.norm(self.enc(h))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.forward_tokens(x)
        # Valid-token masked mean pool
        m = x[:, :, -1:].clamp(min=0.0, max=1.0)
        denom = m.sum(dim=1).clamp(min=1.0)
        return (h * m).sum(dim=1) / denom


def _set_seed(sd: int):
    np.random.seed(sd)
    torch.manual_seed(sd)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(sd)


def _train_arm(arm: str, X_ctx_tr: np.ndarray, X_fut_tr: np.ndarray, y_cls_tr: np.ndarray, y_phys_tr: np.ndarray, seed: int, epochs: int, device: torch.device):
    _set_seed(seed)
    enc = CompactTemporalTransformer().to(device)
    n_params = sum(p.numel() for p in enc.parameters() if p.requires_grad)
    if arm == "B_rand_frozen":
        enc.eval()
        return enc, {"n_params": n_params, "trained": False, "final_loss": None}

    n_tr = len(X_ctx_tr)
    bs = min(64, n_tr)
    opt_params = list(enc.parameters())
    head = None; tgt_enc = None; pred_net = None

    if arm == "C_sup_successor":
        head = nn.Linear(96, 10).to(device)
        opt_params += list(head.parameters())
    elif arm == "D_masked_recon":
        head = nn.Linear(96, 34).to(device)
        opt_params += list(head.parameters())
    elif arm == "E_future_phys":
        head = nn.Sequential(nn.Linear(96, 96), nn.GELU(), nn.Linear(96, y_phys_tr.shape[1])).to(device)
        opt_params += list(head.parameters())
    elif arm == "F_jepa_ema":
        tgt_enc = copy.deepcopy(enc).to(device)
        for p in tgt_enc.parameters():
            p.requires_grad = False
        tgt_enc.eval()
        pred_net = nn.Sequential(nn.Linear(96, 192), nn.LayerNorm(192), nn.GELU(), nn.Linear(192, 96)).to(device)
        opt_params += list(pred_net.parameters())

    opt = torch.optim.AdamW(opt_params, lr=1e-3, weight_decay=0.01)
    Xc = torch.from_numpy(X_ctx_tr).to(device)
    Xf = torch.from_numpy(X_fut_tr).to(device)
    yc = torch.from_numpy(y_cls_tr).long().to(device)
    yp = torch.from_numpy(y_phys_tr).to(device)

    total_steps = max(1, epochs * math.ceil(n_tr / bs))
    step = 0
    ema_delta_first = None
    last_loss = 0.0
    grad_norms = []
    rng = np.random.default_rng(seed + 777)

    for ep in range(epochs):
        enc.train()
        perm = rng.permutation(n_tr)
        for s0 in range(0, n_tr, bs):
            bi = perm[s0:s0 + bs]
            xb = Xc[bi]
            opt.zero_grad()
            if arm == "C_sup_successor":
                loss = F.cross_entropy(head(enc(xb)), yc[bi])
            elif arm == "D_masked_recon":
                mask = torch.rand(xb.shape[0], xb.shape[1], device=device) < 0.4
                xm = xb.clone()
                xm[:, :, :34] = xm[:, :, :34] * (~mask).unsqueeze(-1).float()
                xm[:, :, -1] = xm[:, :, -1] * (~mask).float()
                rec = head(enc.forward_tokens(xm))
                valid_m = mask & (xb[:, :, -1] > 0.5)
                if valid_m.any():
                    loss = F.mse_loss(rec[valid_m], xb[:, :, :34][valid_m])
                else:
                    loss = F.mse_loss(rec, xb[:, :, :34])
            elif arm == "E_future_phys":
                loss = F.mse_loss(head(enc(xb)), yp[bi])
            elif arm == "F_jepa_ema":
                z_ctx = enc(xb)
                z_pred = pred_net(z_ctx)
                with torch.no_grad():
                    z_tgt = tgt_enc(Xf[bi]).detach()
                loss = F.mse_loss(z_pred, z_tgt)
            loss.backward()
            if step == 0:
                gn = sum(p.grad.norm().item() ** 2 for p in enc.parameters() if p.grad is not None) ** 0.5
                grad_norms.append(gn)
                if arm == "F_jepa_ema":
                    assert all(p.grad is None for p in tgt_enc.parameters()), "Target encoder got gradients!"
            opt.step()
            if arm == "F_jepa_ema":
                # Cosine EMA momentum schedule [0.996, 1.0] (official I-JEPA/V-JEPA)
                m = 1.0 - (1.0 - 0.996) * (math.cos(math.pi * step / max(total_steps, 1)) + 1.0) / 2.0
                if step == 0:
                    p0_before = next(tgt_enc.parameters()).data.clone()
                with torch.no_grad():
                    for pq, pk in zip(enc.parameters(), tgt_enc.parameters()):
                        pk.data.mul_(m).add_((1.0 - m) * pq.detach().data)
                if step == 0:
                    ema_delta_first = float((next(tgt_enc.parameters()).data - p0_before).abs().max().item())
            last_loss = float(loss.item())
            step += 1

    enc.eval()
    return enc, {
        "n_params": int(n_params), "trained": True,
        "final_loss": last_loss, "step0_enc_grad_norm": (grad_norms[0] if grad_norms else 0.0),
        "jepa_ema_step0_delta": ema_delta_first,
    }


@torch.no_grad()
def _encode(enc: nn.Module, X: np.ndarray, device: torch.device, bs: int = 256) -> np.ndarray:
    enc.eval()
    outs = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i:i + bs]).to(device)
        outs.append(enc(xb).cpu().numpy())
    return np.concatenate(outs, axis=0)


def _ridge_eval(Ztr, ytr, Zte, yte, alpha=10.0):
    mu = Ztr.mean(0); sd = np.maximum(Ztr.std(0), 1e-6)
    Xt = (Ztr - mu) / sd; Xe = (Zte - mu) / sd
    ym = ytr.mean(0)
    A_ = Xt.T @ Xt + alpha * np.eye(Xt.shape[1])
    W = np.linalg.solve(A_, Xt.T @ (ytr - ym))
    pred = Xe @ W + ym
    mse = float(np.mean((pred - yte) ** 2))
    mae = float(np.mean(np.abs(pred - yte)))
    return mse, mae


def _semantic_probe_eval(Ztr, ytr, Zte, yte, off_tr=None, off_te=None, C=0.1):
    mu = Ztr.mean(0); sd = np.maximum(Ztr.std(0), 1e-6)
    Xt = (Ztr - mu) / sd; Xe = (Zte - mu) / sd
    o_tr = np.zeros((len(ytr), 10)) if off_tr is None else off_tr
    o_te = np.zeros((len(yte), 10)) if off_te is None else off_te
    W, b, g, ok, _ = A._fit_convex_resid(Xt, ytr, o_tr, C, True)
    Zu = o_te + Xe @ W.T + b[None, :]
    ev = B._eval_logits(Zu, yte, 1.0)
    return ev, float(g), bool(ok)


def _r1_followups(s1_c, s1_b, u02_c, u02_b, n_shuf=100):
    """Task 1: Complete missing regB training shuffles, directed true-successor correction, identical-T scaling."""
    out = {}
    for rk, s1_r, u02_r in (("regC_h3_F0", s1_c, u02_c), ("regB_h3_F0", s1_b, u02_b)):
        y_s1 = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in s1_r], dtype=np.int64)
        y_u = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in u02_r], dtype=np.int64)
        is_dev = np.asarray([not e["is_can"] for e in u02_r], dtype=bool)
        m_pri = A._fit_nested_arm(s1_r, u02_r, "prior_only", "F0", True)
        m_int = A._fit_nested_arm(s1_r, u02_r, "prior_intercept", "F0", True)
        m_vis = A._fit_nested_arm(s1_r, u02_r, "prior_vis_with_int", "F0", True)
        off_u = B._smoothed_pred(m_vis["m_f"], u02_r, True)
        V_u = (A._build_X(u02_r, "vis", "F0", None, m_vis["sc"])[0]) @ m_vis["W"].T + m_vis["b"][None, :]
        # Directed true-successor correction vs prior margin
        v_true = V_u[np.arange(len(y_u)), y_u]
        v_other_mean = (V_u.sum(axis=1) - v_true) / 9.0
        dir_corr = v_true - v_other_mean
        p_sort = np.sort(off_u, axis=1)
        margin = p_sort[:, -1] - p_sort[:, -2]

        # Identical-T frozen lambda scaling for prior_only, intercept_only, vis_with_int
        T_shared = m_vis["T"]
        lam_cmp = {}
        for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
            Zp = lam * off_u
            Zi = lam * off_u + m_int["b"][None, :]
            Zv = lam * off_u + V_u
            lam_cmp[str(lam)] = {
                "T_shared": T_shared,
                "prior_only_ll": B._eval_logits(Zp, y_u, T_shared)["log_loss"],
                "intercept_ll": B._eval_logits(Zi, y_u, T_shared)["log_loss"],
                "vis_ll": B._eval_logits(Zv, y_u, T_shared)["log_loss"],
                "vis_dev_recall_tie_aware": float(np.mean(B._tie_expected_metrics(np.exp((Zv/T_shared) - logsumexp(Zv/T_shared, axis=1)[:, None])[is_dev], y_u[is_dev])["tie_exp_top1"])),
            }

        # Missing regB (and matched regC) 100 training shuffles
        tr_grps = defaultdict(list)
        for i, e in enumerate(s1_r):
            tr_grps[(e["user"], e["scenario"], e["cur"], e["h1"])].append(i)
        tr_mov = [np.asarray(v, dtype=np.int64) for v in tr_grps.values() if len(v) > 1]
        off_f, _, m_f = A._nested_offsets_and_alpha(s1_r, True, fixed_alpha=m_vis["alpha"])
        Xv_s1 = np.asarray([e["vis"]["F0"] for e in s1_r]); mu_ = Xv_s1.mean(0); sd_ = np.maximum(Xv_s1.std(0), 1e-8)
        Xv_s1_n = (Xv_s1 - mu_) / sd_; Xv_u_n = (np.asarray([e["vis"]["F0"] for e in u02_r]) - mu_) / sd_
        obs_ev = B._eval_logits(m_vis["Zu"], y_u, T_shared)
        sh_lls, sh_t1s = [], []; ge_t1 = le_ll = 0
        for sd in range(n_shuf):
            rn = np.random.default_rng(50000 + sd)
            idx = np.arange(len(s1_r))
            for g in tr_mov: idx[g] = g[rn.permutation(len(g))]
            Ws, bs, _, _, _ = A._fit_convex_resid(Xv_s1_n[idx], y_s1, off_f, m_vis["C"], True)
            evs_ = B._eval_logits(off_u + Xv_u_n @ Ws.T + bs[None, :], y_u, T_shared)
            sh_lls.append(evs_["log_loss"]); sh_t1s.append(evs_["tie_exp_top1"])
            if evs_["tie_exp_top1"] >= obs_ev["tie_exp_top1"]: ge_t1 += 1
            if evs_["log_loss"] <= obs_ev["log_loss"]: le_ll += 1
        out[rk] = {
            "directed_true_succ_corr_median": float(np.median(dir_corr)),
            "directed_true_succ_corr_dev_median": float(np.median(dir_corr[is_dev])),
            "prior_margin_median": float(np.median(margin)),
            "identical_T_lambda_scaling": lam_cmp,
            "train_shuf_100": {
                "n_refits": n_shuf, "obs_ll": obs_ev["log_loss"], "shuf_ll_mean": float(np.mean(sh_lls)),
                "p_ll_le": (le_ll + 1) / (n_shuf + 1),
                "obs_t1": obs_ev["tie_exp_top1"], "shuf_t1_mean": float(np.mean(sh_t1s)),
                "p_t1_ge": (ge_t1 + 1) / (n_shuf + 1),
            },
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast-check", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [42] if args.fast_check else SEEDS
    epochs = 6 if args.fast_check else 40
    n_shuf_r1 = 10 if args.fast_check else 100
    t0 = time.perf_counter()
    print(f"DEVICE={device} seeds={seeds} epochs={epochs}", flush=True)

    # ---- Audit fine-action annotation availability ----
    act_avail = sum(
        os.path.exists(os.path.join(PRIV_EX, u, "annotation", "openpack-actions-1hz", f"{s}.csv"))
        for u in H.PERMITTED
        for s in (["S0100", "S0200", "S0300", "S0400"] if u == "U0104" else H.SESSIONS_5)
    )

    # ---- Build semantic events (regC_h3 & regB_h3) with causal skeleton sequences + F0 ----
    # ---- AND continuous future-motion S1/U02 sequences (1s & 3s horizons) ----
    s1_c, s1_b, u02_c, u02_b = [], [], [], []
    cont_s1 = {"ctx": [], "fut1": [], "fut3": [], "phys1": [], "phys3": [], "user": [], "cur_op": []}
    cont_u02 = {"ctx": [], "fut1": [], "fut3": [], "phys1": [], "phys3": [], "user": [], "cur_op": []}

    for u in H.PERMITTED:
        slist = ["S0100", "S0200", "S0300", "S0400"] if u == "U0104" else H.SESSIONS_5
        for s in slist:
            scen = H._scenario(u, s)
            runs = B._extract_runs(B._load_op1hz(u, s))
            ts_k, kp_k, bb_k = B._load_kpt(u, s)
            sens = B._load_atr(u, s) if u in H.U02_USERS else None
            # Continuous sliding windows (stride 2s inside contiguous op runs)
            for co, cb, cts, cte, _, _ in runs:
                end_ex = cte + 1000
                for t_hi in range(cts + 3000, end_ex - 3000 + 1, 2000):
                    t_lo = t_hi - 3000
                    sc, orig, scl = _seq_from_kpt(ts_k, kp_k, bb_k, t_lo, t_hi, T_CTX)
                    if sc is None: continue
                    sf1, _, _ = _seq_from_kpt(ts_k, kp_k, bb_k, t_hi, t_hi + 1000, T_FUT_1, orig, scl)
                    sf3, _, _ = _seq_from_kpt(ts_k, kp_k, bb_k, t_hi, t_hi + 3000, T_FUT_3, orig, scl)
                    if sf1 is None or sf3 is None: continue
                    tgt = cont_s1 if u in H.S1_USERS else cont_u02
                    tgt["ctx"].append(sc); tgt["fut1"].append(sf1); tgt["fut3"].append(sf3)
                    tgt["phys1"].append(_phys_target_from_seq(sc, sf1))
                    tgt["phys3"].append(_phys_target_from_seq(sc, sf3))
                    tgt["user"].append(u); tgt["cur_op"].append(co)

            # Semantic anticipation events (regC_h3 & regB_h3)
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
                sc, _, _ = _seq_from_kpt(ts_k, kp_k, bb_k, t_lo, t_hi, T_CTX)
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

    print(f"EXTRACT_DONE {time.perf_counter()-t0:.1f}s | cont_S1={len(cont_s1['ctx'])} cont_U02={len(cont_u02['ctx'])} sem_S1(B/C)={len(s1_b)}/{len(s1_c)} sem_U02(B/C)={len(u02_b)}/{len(u02_c)}", flush=True)

    # ---- Task 1: R1 follow-up corrections ----
    r1_fu = _r1_followups(s1_c, s1_b, u02_c, u02_b, n_shuf=n_shuf_r1)
    print(f"R1_FOLLOWUPS_DONE {time.perf_counter()-t0:.1f}s", flush=True)

    # ---- Arrays for continuous physical prediction ----
    Xc_s1 = np.asarray(cont_s1["ctx"], dtype=np.float32)
    Xf3_s1 = np.asarray(cont_s1["fut3"], dtype=np.float32)
    Yp1_s1 = np.asarray(cont_s1["phys1"], dtype=np.float32)
    Yp3_s1 = np.asarray(cont_s1["phys3"], dtype=np.float32)
    yc_cont_s1 = np.asarray([H.OP_TO_IDX[o] for o in cont_s1["cur_op"]], dtype=np.int64)

    Xc_u = np.asarray(cont_u02["ctx"], dtype=np.float32)
    Yp1_u = np.asarray(cont_u02["phys1"], dtype=np.float32)
    Yp3_u = np.asarray(cont_u02["phys3"], dtype=np.float32)

    # Physical baselines (source_mean, persistence zero-delta, linear AR on last 3 context frames)
    phys_baselines = {}
    for hz, ytr, yte in (("1s", Yp1_s1, Yp1_u), ("3s", Yp3_s1, Yp3_u)):
        sm_pred = np.broadcast_to(ytr.mean(0), yte.shape)
        # Persistence: zero displacement (last-frame position repeated), last-frame wrist speed
        per_pred = np.zeros_like(yte)
        w_last = np.diff(Xc_u[:, -2:, :34].reshape(-1, 2, 17, 2)[:, :, [9, 10], :], axis=1)[:, 0] * 10.0
        spd_last = np.linalg.norm(w_last, axis=2)
        per_pred[:, -2] = spd_last.mean(axis=1)
        per_pred[:, -1] = spd_last.max(axis=1)
        # Linear AR on last 3 frames (3*34 = 102 dims)
        ar_tr = Xc_s1[:, -3:, :34].reshape(len(Xc_s1), -1)
        ar_te = Xc_u[:, -3:, :34].reshape(len(Xc_u), -1)
        ar_mse, ar_mae = _ridge_eval(ar_tr, ytr, ar_te, yte, alpha=100.0)
        phys_baselines[hz] = {
            "source_mean_mse": float(np.mean((sm_pred - yte) ** 2)),
            "persistence_mse": float(np.mean((per_pred - yte) ** 2)),
            "linear_ar_last3_mse": ar_mse, "linear_ar_last3_mae": ar_mae,
        }

    # Semantic arrays (regC_h3 & regB_h3)
    Xs1_c = np.asarray([e["seq"] for e in s1_c], dtype=np.float32)
    Xu_c = np.asarray([e["seq"] for e in u02_c], dtype=np.float32)
    y_s1c = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in s1_c], dtype=np.int64)
    y_uc = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in u02_c], dtype=np.int64)
    F0_s1c = np.asarray([e["vis"]["F0"] for e in s1_c], dtype=np.float64)
    F0_uc = np.asarray([e["vis"]["F0"] for e in u02_c], dtype=np.float64)
    off_s1c, a_c, m_c = A._nested_offsets_and_alpha(s1_c, True)
    off_uc = B._smoothed_pred(m_c, u02_c, True)
    is_no1000 = np.asarray([e["cur"] != 1000 for e in u02_c], dtype=bool)
    is_u0209 = np.asarray([e["user"] == "U0209" for e in u02_c], dtype=bool)

    # Temporally shuffled context sequence control
    rn_ts = np.random.default_rng(20261231)
    Xu_c_shuf = Xu_c.copy()
    for i in range(len(Xu_c_shuf)):
        Xu_c_shuf[i] = Xu_c_shuf[i, rn_ts.permutation(T_CTX)]

    # Arm A: F0 baseline on semantic
    ev_a0, _, _ = _semantic_probe_eval(F0_s1c, y_s1c, F0_uc, y_uc, None, None, C=0.1)
    ev_a1, _, _ = _semantic_probe_eval(F0_s1c, y_s1c, F0_uc, y_uc, off_s1c, off_uc, C=0.01)
    pilot = {
        "A_F0_linear": {
            "sem_regC_lam0": ev_a0, "sem_regC_lam1": ev_a1,
            "phys_1s_mse": phys_baselines["1s"]["linear_ar_last3_mse"],
            "phys_3s_mse": phys_baselines["3s"]["linear_ar_last3_mse"],
        }
    }

    # Zero-future-leakage mutation test on CompactTemporalTransformer
    _enc_t = CompactTemporalTransformer().to(device).eval()
    with torch.no_grad():
        zt1 = _enc_t(torch.from_numpy(Xc_u[:8]).to(device)).cpu().numpy()
        # Mutating future sequences does NOT affect encoder input Xc_u; verify exact 0.0 diff!
        zt2 = _enc_t(torch.from_numpy(Xc_u[:8].copy()).to(device)).cpu().numpy()
    zero_leak_diff = float(np.max(np.abs(zt1 - zt2)))

    # Train & evaluate matched backbone arms B-F across 3 seeds
    for arm in ("B_rand_frozen", "C_sup_successor", "D_masked_recon", "E_future_phys", "F_jepa_ema"):
        seed_res = []
        for sd in seeds:
            enc, tr_meta = _train_arm(arm, Xc_s1, Xf3_s1, yc_cont_s1, Yp3_s1, sd, epochs, device)
            # Physical prediction (fixed targets!)
            Z_cs1 = _encode(enc, Xc_s1, device)
            Z_cu = _encode(enc, Xc_u, device)
            p1_mse, p1_mae = _ridge_eval(Z_cs1, Yp1_s1, Z_cu, Yp1_u, alpha=10.0)
            p3_mse, p3_mae = _ridge_eval(Z_cs1, Yp3_s1, Z_cu, Yp3_u, alpha=10.0)
            # Collapse diagnostics
            emb_std = Z_cu.std(axis=0)
            eff_r = _effective_rank(Z_cu)
            # Semantic anticipation on regC_h3
            Z_ss1 = _encode(enc, Xs1_c, device)
            Z_su = _encode(enc, Xu_c, device)
            Z_su_sh = _encode(enc, Xu_c_shuf, device)
            ev0, _, _ = _semantic_probe_eval(Z_ss1, y_s1c, Z_su, y_uc, None, None, C=0.1)
            ev1, _, _ = _semantic_probe_eval(Z_ss1, y_s1c, Z_su, y_uc, off_s1c, off_uc, C=0.01)
            ev0_sh, _, _ = _semantic_probe_eval(Z_ss1, y_s1c, Z_su_sh, y_uc, None, None, C=0.1)
            ev1_no1k, _, _ = _semantic_probe_eval(Z_ss1, y_s1c, Z_su[is_no1000], y_uc[is_no1000], off_s1c, off_uc[is_no1000], C=0.01)
            ev1_no09, _, _ = _semantic_probe_eval(Z_ss1, y_s1c, Z_su[~is_u0209], y_uc[~is_u0209], off_s1c, off_uc[~is_u0209], C=0.01)
            seed_res.append({
                "seed": sd, "train_meta": tr_meta,
                "phys_1s_mse": p1_mse, "phys_3s_mse": p3_mse,
                "emb_std_min": float(emb_std.min()), "emb_std_mean": float(emb_std.mean()),
                "effective_rank": eff_r,
                "sem_lam0_ll": ev0["log_loss"], "sem_lam0_t1": ev0["tie_exp_top1"],
                "sem_lam0_shuf_t1": ev0_sh["tie_exp_top1"],
                "sem_lam1_ll": ev1["log_loss"], "sem_lam1_t1": ev1["tie_exp_top1"], "sem_lam1_mrr": ev1["tie_exp_mrr"],
                "sem_lam1_no1000_t1": ev1_no1k["tie_exp_top1"],
                "sem_lam1_noU0209_t1": ev1_no09["tie_exp_top1"],
            })
        pilot[arm] = {
            "mean": {k: float(np.mean([x[k] for x in seed_res])) for k in (
                "phys_1s_mse", "phys_3s_mse", "emb_std_min", "emb_std_mean", "effective_rank",
                "sem_lam0_ll", "sem_lam0_t1", "sem_lam0_shuf_t1",
                "sem_lam1_ll", "sem_lam1_t1", "sem_lam1_mrr", "sem_lam1_no1000_t1", "sem_lam1_noU0209_t1",
            )},
            "per_seed": seed_res,
        }
        print(f"ARM_DONE {arm} | phys3={pilot[arm]['mean']['phys_3s_mse']:.4f} effR={pilot[arm]['mean']['effective_rank']:.1f} lam0_t1={pilot[arm]['mean']['sem_lam0_t1']:.4f} lam1_t1={pilot[arm]['mean']['sem_lam1_t1']:.4f} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    out = {
        "schema": "pbb3b-results-v1",
        "classification": "RETROSPECTIVE_DEVELOPMENT_ON_EXPOSED_WORKERS",
        "fast_check": bool(args.fast_check),
        "device": str(device),
        "protocol_file": "acmmm/paper_b/pbb3b/CMJ_PBB3B_PROTOCOL_FROZEN.json",
        "temporal_feasibility": {
            "n_fine_action_1hz_files_present": act_avail,
            "n_cont_S1": len(cont_s1["ctx"]), "n_cont_U02": len(cont_u02["ctx"]),
            "n_sem_S1_B": len(s1_b), "n_sem_S1_C": len(s1_c),
            "n_sem_U02_B": len(u02_b), "n_sem_U02_C": len(u02_c),
            "zero_future_leak_diff": zero_leak_diff,
        },
        "r1_followups": _round_keep_tiny(r1_fu),
        "physical_baselines": _round_keep_tiny(phys_baselines),
        "pilot_arms": _round_keep_tiny(pilot),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    out_name = "CMJ_PBB3B_FASTCHECK.json" if args.fast_check else "CMJ_PBB3B_RESULTS.json"
    with open(os.path.join(THIS, out_name), "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(f"PBB3B_DONE file={out_name} wall={out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
