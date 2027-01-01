#!/usr/bin/env python3
"""PB-S2D0 Worker — Temporal Evidence Valuation Feasibility.

1. Utility decomposition across d=1..8 and actual arrival schedules (all 7 regimes).
2. Arrival audit (unique, discarded, repeated, out-of-order, reuse, boundary crossings,
   and diagnostic utility of discarded arrivals alone & conditional on newest arrival).
3. Learnability: matched lightweight utility predictors A-G (MSE on Delta(alpha)),
   recognition-NLL gate H, diagnostic oracle I, and original S2B1 references
   (A_imu, C_mix, E_age, F_surv, H_ecep).
Uses 3-fold participant cross-fitting on backbone_train for out-of-fold source fusion logits.
"""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
PB = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(PB, "pbs2b1"))
sys.path.insert(0, os.path.join(PB, "pbs2b2"))
import pbs2b1_run as s2  # noqa: E402
import pbs2b2_run as s2b2  # noqa: E402

PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
S2_CKPT = os.path.join(PRIV, "pbs2b1", "checkpoints")
S2B2_CKPT = os.path.join(PRIV, "pbs2b2", "checkpoints")
PRIV_OUT = os.path.join(PRIV, "pbs2d0")
EVAL_OUT = os.path.join(PRIV_OUT, "eval")
REPLAY_OUT = os.path.join(PRIV_OUT, "replay")
for _d in (PRIV_OUT, EVAL_OUT, REPLAY_OUT):
    os.makedirs(_d, exist_ok=True)

ALPHAS = np.array([0.0, 0.125, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
ALPHAS_NZ = ALPHAS[1:]  # 5 nonzero alphas
MSE_ARMS = ["A", "B", "C", "D", "E", "F", "G"]
ALL_ARMS = ["A", "B", "C", "D", "E", "F", "G", "H", "I"]
REF_ARMS = ["S2B1_A_imu", "S2B1_C_mix", "S2B1_E_age", "S2B1_F_surv", "S2B1_H_ecep"]
EMA_GAMMAS = [0.1, 0.25, 0.5, 0.75, 1.0]
BG_GRID = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
EPS = 1e-15


class UtilityMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 5, hid: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid), nn.ReLU(),
            nn.Linear(hid, hid), nn.ReLU(),
            nn.Linear(hid, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _js_div(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    m = 0.5 * (p + q)
    kl1 = np.sum(np.where(p > 1e-30, p * (np.log(np.maximum(p, 1e-30)) - np.log(np.maximum(m, 1e-30))), 0.0), axis=1)
    kl2 = np.sum(np.where(q > 1e-30, q * (np.log(np.maximum(q, 1e-30)) - np.log(np.maximum(m, 1e-30))), 0.0), axis=1)
    return np.maximum(0.5 * (kl1 + kl2), 0.0)


def _entropy(p: np.ndarray) -> np.ndarray:
    return -np.sum(np.where(p > 1e-30, p * np.log(np.maximum(p, 1e-30)), 0.0), axis=1)


def _binary_auc_ap(y_bin: np.ndarray, scores: np.ndarray):
    pos = int(np.sum(y_bin == 1)); neg = int(np.sum(y_bin == 0))
    if pos == 0 or neg == 0:
        return None, None
    order = np.argsort(-scores, kind="mergesort")
    ys = y_bin[order]; ss = scores[order]
    n = len(ss); ranks = np.empty(n, np.float64); i = 0
    while i < n:
        j = i + 1
        while j < n and ss[j] == ss[i]:
            j += 1
        ranks[i:j] = 0.5 * ((n - i) + (n - j + 1))
        i = j
    auroc = float((np.sum(ranks[ys == 1]) - pos * (pos + 1) / 2.0) / (pos * neg))
    ends = np.flatnonzero(np.r_[ss[:-1] != ss[1:], True])
    tpe = np.cumsum(ys == 1, dtype=np.float64)[ends]
    fpe = np.cumsum(ys == 0, dtype=np.float64)[ends]
    rec = tpe / pos; prec = tpe / np.maximum(tpe + fpe, 1.0)
    auprc = float(np.sum(np.diff(np.r_[0.0, rec]) * prec))
    return auroc, auprc


def build_base_feats(log_pI: np.ndarray, pI: np.ndarray, pIV: np.ndarray,
                     u: np.ndarray, t: np.ndarray, d_norm: np.ndarray,
                     sF_val: np.ndarray) -> dict[str, np.ndarray]:
    """Return compact feature blocks (float32) for arms A..E."""
    pIu = pI[u]; pIt = pI[t]; pIVu = pIV[u]
    c_iv = np.max(pIVu, axis=1)
    h_iv = _entropy(pIVu)
    c_iu = np.max(pIu, axis=1)
    h_iu = _entropy(pIu)
    c_it = np.max(pIt, axis=1)
    h_it = _entropy(pIt)
    js_tu = _js_div(pIt, pIu)
    js_tv = _js_div(pIt, pIVu)
    js_uv = _js_div(pIu, pIVu)
    fA = d_norm[:, None].astype(np.float32)
    fB = np.column_stack([d_norm, sF_val]).astype(np.float32)
    fC = np.column_stack([d_norm, c_iv, h_iv, c_iu, h_iu, c_it, h_it]).astype(np.float32)
    fD = np.column_stack([d_norm, js_tu, js_tv, js_uv]).astype(np.float32)
    fE = np.column_stack([d_norm, sF_val, c_iv, h_iv, c_iu, h_iu, c_it, h_it, js_tu, js_tv, js_uv]).astype(np.float32)
    return {"A": fA, "B": fB, "C": fC, "D": fD, "E": fE}


def compute_utility_targets(log_pI_t: np.ndarray, ell_u: np.ndarray, y_t: np.ndarray):
    """Return (Delta [N, 5] for nonzero alphas, g [N], best_alpha_idx [N] in 0..5, best_gain [N])."""
    N = len(y_t)
    idx = np.arange(N)
    base_lp = log_pI_t[idx, y_t]
    deltas = np.empty((N, len(ALPHAS_NZ)), dtype=np.float64)
    for k, a in enumerate(ALPHAS_NZ):
        lp_a = s2.log_softmax64(log_pI_t + a * ell_u)
        deltas[:, k] = lp_a[idx, y_t] - base_lp
    pI_t = np.exp(log_pI_t)
    g = ell_u[idx, y_t] - np.sum(pI_t * ell_u, axis=1)
    all_d = np.column_stack([np.zeros(N, dtype=np.float64), deltas])
    best_i = np.argmax(all_d, axis=1)  # ties favor smaller alpha
    best_g = all_d[idx, best_i]
    return deltas, g, best_i, best_g


def arrival_audit(delays: np.ndarray, u: np.ndarray, y: np.ndarray,
                  log_pI: np.ndarray, logL: np.ndarray) -> dict:
    """Audit unique, discarded, repeated, out-of-order arrivals & discarded utility."""
    T = len(delays)
    s_all = np.arange(T, dtype=np.int64)
    arr_t = s_all + delays
    in_bounds = (delays >= 0) & (arr_t < T)
    arrived_s = s_all[in_bounds]
    arrived_a = arr_t[in_bounds]
    valid_u = u[u >= 0]
    uniq_sel, counts_sel = np.unique(valid_u, return_counts=True)
    sel_set = set(uniq_sel.tolist())
    n_unique_arr = len(arrived_s)
    n_discarded = int(sum(1 for s in arrived_s.tolist() if s not in sel_set))
    n_rep = int(np.sum(counts_sel >= 2))
    # Out-of-order count: newer source s2 arrives strictly before older source s1
    # Fast suffix min on arrival times sorted by source index s
    n_ooo = 0
    if len(arrived_a) > 1:
        suf_min = np.minimum.accumulate(arrived_a[::-1])[::-1]
        n_ooo = int(np.sum(arrived_a[:-1] > suf_min[1:]))
    # Boundary crossings for selected (u[t], t)
    cp = np.zeros(T, dtype=np.int64)
    if T > 1:
        cp[1:] = np.cumsum(y[1:] != y[:-1])
    has = u >= 0
    bnd_cross = float(np.mean(cp[has] != cp[u[has]])) if np.any(has) else 0.0

    # Diagnostic utility of discarded arrivals (alone & conditional on newest arrival u[t])
    disc_alone, disc_cond05, disc_cond10 = [], [], []
    # Map deadline -> list of arriving sources
    by_arr = defaultdict(list)
    for s, a in zip(arrived_s.tolist(), arrived_a.tolist()):
        if s not in sel_set:
            by_arr[a].append(s)
    for t in range(T):
        if u[t] < 0 or t not in by_arr:
            continue
        lpi_t = log_pI[t:t + 1]
        lu_new = logL[u[t]:u[t] + 1]
        lp_new = s2.log_softmax64(lpi_t + lu_new)[0, y[t]]
        for v in by_arr[t]:
            if t - v > 8:
                continue
            lu_v = logL[v:v + 1]
            lp_v = s2.log_softmax64(lpi_t + lu_v)[0, y[t]]
            lp_c05 = s2.log_softmax64(lpi_t + lu_new + 0.5 * lu_v)[0, y[t]]
            lp_c10 = s2.log_softmax64(lpi_t + lu_new + lu_v)[0, y[t]]
            disc_alone.append(float(lp_v - lpi_t[0, y[t]]))
            disc_cond05.append(float(lp_c05 - lp_new))
            disc_cond10.append(float(lp_c10 - lp_new))
    return {
        "n_unique_arrived": n_unique_arr,
        "n_discarded": n_discarded,
        "discard_rate": float(n_discarded / max(n_unique_arr, 1)),
        "n_repeatedly_selected": n_rep,
        "mean_reuse": float(np.mean(counts_sel)) if len(counts_sel) else 0.0,
        "max_reuse": int(np.max(counts_sel)) if len(counts_sel) else 0,
        "n_out_of_order_sources": n_ooo,
        "boundary_crossing_rate": bnd_cross,
        "disc_n_eval": len(disc_alone),
        "disc_alone_mean_gain": float(np.mean(disc_alone)) if disc_alone else None,
        "disc_cond05_mean_gain": float(np.mean(disc_cond05)) if disc_cond05 else None,
        "disc_cond10_mean_gain": float(np.mean(disc_cond10)) if disc_cond10 else None,
        "disc_cond05_pos_rate": float(np.mean(np.array(disc_cond05) > 0)) if disc_cond05 else None,
    }


def load_s2b1_ckpt(rot: int, seed: int, device: torch.device):
    for cpath in (os.path.join(S2_CKPT, f"rot{rot}_seed{seed}.pt"),
                  os.path.join(S2B2_CKPT, f"rot{rot}_seed{seed}.pt")):
        if os.path.exists(cpath):
            ck = torch.load(cpath, map_location="cpu", weights_only=False)
            f_src = s2.SourceFusionHead().to(device); f_src.load_state_dict(ck["f_src"]); f_src.eval()
            m_F = s2.SurvivalGate().to(device); m_F.load_state_dict(ck["m_F"]); m_F.eval()
            m_H = s2.ECEPNet().to(device); m_H.load_state_dict(ck["m_H"]); m_H.eval()
            T_I, T_IV = float(ck["T_I"]), float(ck["T_IV"])
            # Load w_c, lam_e from pbs2b1 eval json
            s2_ev = json.load(open(os.path.join(PRIV, "pbs2b1", "eval", f"rot{rot}_seed{seed}.json")))
            w_c = float(s2_ev["selected"]["w_c"]); lam_e = float(s2_ev["selected"]["lam_e"])
            return f_src, m_F, m_H, T_I, T_IV, w_c, lam_e
    raise FileNotFoundError(f"Missing ckpt rot={rot} seed={seed}")


def cross_fit_source_oof(h_map, v_map, y_map, tr_parts, rot: int, seed: int, T_IV: float, device: torch.device):
    """3-fold participant cross-fitting on backbone_train for out-of-fold zIV logits."""
    folds = [tr_parts[i::3] for i in range(3)]
    zIV_oof = {}
    for fi in range(3):
        val_p = folds[fi]
        fit_p = [p for j, f in enumerate(folds) if j != fi for p in f]
        torch.manual_seed(seed * 100 + 30 + fi)
        head = s2.SourceFusionHead().to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
        fh = torch.cat([h_map[p] for p in fit_p], dim=0)
        fv = torch.cat([v_map[p] for p in fit_p], dim=0)
        fy = torch.as_tensor(np.concatenate([y_map[p] for p in fit_p]), dtype=torch.long, device=device)
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([3000 + fi, rot, seed])))
        n = fh.shape[0]
        for ep in range(12):
            head.train()
            perm = torch.as_tensor(rng.permutation(n), dtype=torch.long, device=device)
            for a in range(0, n, 512):
                idx = perm[a:a + 512]; opt.zero_grad()
                F.cross_entropy(head(fh[idx], fv[idx]), fy[idx]).backward(); opt.step()
        head.eval()
        with torch.no_grad():
            for p in val_p:
                zIV_oof[p] = head(h_map[p], v_map[p]).cpu().numpy().astype(np.float64)
    return zIV_oof


def select_alpha_from_gains(pred_nz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Include alpha=0 with predicted gain 0; argmax with ties favoring smaller alpha."""
    all_p = np.column_stack([np.zeros(pred_nz.shape[0], dtype=np.float64), pred_nz])
    ai = np.argmax(all_p, axis=1)
    return ALPHAS[ai], ai


def run_config(rot: int, seed: int, ann_db: dict, device: torch.device):
    out_json = os.path.join(EVAL_OUT, f"rot{rot}_seed{seed}.json")
    if os.path.exists(out_json):
        print(f"  SKIP existing rot={rot} seed={seed}", flush=True)
        return
    t0 = time.perf_counter()
    torch.manual_seed(seed); np.random.seed(seed)
    sp = s2.rotation_splits(rot)
    tr_parts, pf_parts, ev_parts = sp["backbone_train"], sp["policy_fit"], sp["evaluation"]
    assert "sbj_0" not in tr_parts and "sbj_0" not in pf_parts and "sbj_0" not in ev_parts

    m_imu = s2.FrozenIMU().to(device)
    m_imu.load_state_dict(torch.load(os.path.join(s2.IMU_CKPT, f"method1_rotation{rot}_seed{seed}.pt"), map_location="cpu", weights_only=False)["state_dict"])
    m_imu.eval()
    f_src, m_F, m_H, T_I, T_IV, w_c, lam_e = load_s2b1_ckpt(rot, seed, device)

    h_map, zI_map, v_map, y_map, meta_map = {}, {}, {}, {}, {}
    with torch.no_grad():
        for p in tr_parts + pf_parts + ev_parts:
            xi = torch.as_tensor(np.asarray(np.load(os.path.join(s2.STD_DIR, f"rotation{rot}", f"{p}_inertial.npy")), np.float32), device=device)
            xv = torch.as_tensor(np.asarray(np.load(os.path.join(s2.STD_DIR, f"rotation{rot}", f"{p}_visual.npy")), np.float32), device=device)
            h, zI = m_imu.extract(xi)
            h_map[p] = h.detach(); zI_map[p] = zI.detach().cpu().numpy().astype(np.float64); v_map[p] = xv
            y = s2.load_labels_raw(ann_db, p, int(xi.shape[0]))
            y_map[p] = y; meta_map[p] = s2.prep_meta(y)

    # Out-of-fold source fusion logits for backbone_train (prevent in-sample utility bias!)
    zIV_oof = cross_fit_source_oof(h_map, v_map, y_map, tr_parts, rot, seed, T_IV, device)
    log_pI, pI, log_pIV, pIV, logL = {}, {}, {}, {}, {}
    with torch.no_grad():
        for p in tr_parts + pf_parts + ev_parts:
            zIV = zIV_oof[p] if p in tr_parts else f_src(h_map[p], v_map[p]).cpu().numpy().astype(np.float64)
            lpi = s2.log_softmax64(zI_map[p] / T_I)
            lpv = s2.log_softmax64(zIV / T_IV)
            log_pI[p] = lpi; pI[p] = np.exp(lpi)
            log_pIV[p] = lpv; pIV[p] = np.exp(lpv)
            logL[p] = lpv - lpi

    # Precompute sF(t, d) for d=1..8 on all participants (fast GPU pass)
    sF_map = {}
    with torch.no_grad():
        for p in tr_parts + pf_parts + ev_parts:
            Tp = len(y_map[p])
            sf = np.zeros((Tp, 8), dtype=np.float32)
            for d in range(1, min(8, Tp - 1) + 1):
                ts = np.arange(d, Tp, dtype=np.int64); us = ts - d
                ut = torch.as_tensor(us, device=device); tt = torch.as_tensor(ts, device=device)
                dn = torch.full((len(ts), 1), d / 8.0, dtype=torch.float32, device=device)
                sf[ts, d - 1] = torch.sigmoid(m_F(h_map[p][ut], h_map[p][tt], dn)).cpu().numpy()
            sF_map[p] = sf

    # Build pair index tables for backbone_train and policy_fit (d in 1..8)
    def build_pairs(parts):
        p_off = {}; cur = 0
        for p in parts:
            p_off[p] = cur; cur += len(y_map[p])
        ps, us, ts, ds, ugs, tgs = [], [], [], [], [], []
        for p in parts:
            Tp = len(y_map[p])
            for d in range(1, min(8, Tp - 1) + 1):
                ta = np.arange(d, Tp, dtype=np.int64); ua = ta - d
                ps.append(np.full(len(ta), p, dtype=object))
                us.append(ua); ts.append(ta); ds.append(np.full(len(ta), d, dtype=np.int64))
                ugs.append(p_off[p] + ua); tgs.append(p_off[p] + ta)
        cat_h = torch.cat([h_map[p] for p in parts], dim=0)
        cat_lpI = np.concatenate([log_pI[p] for p in parts], axis=0)
        cat_pI = np.concatenate([pI[p] for p in parts], axis=0)
        cat_pIV = np.concatenate([pIV[p] for p in parts], axis=0)
        cat_ell = np.concatenate([logL[p] for p in parts], axis=0)
        cat_y = np.concatenate([y_map[p] for p in parts])
        ps = np.concatenate(ps); us = np.concatenate(us); ts = np.concatenate(ts)
        ds = np.concatenate(ds); ugs = np.concatenate(ugs); tgs = np.concatenate(tgs)
        sf_v = np.array([sF_map[p][t, d - 1] for p, t, d in zip(ps, ts, ds)], dtype=np.float32)
        fb = build_base_feats(cat_lpI, cat_pI, cat_pIV, ugs, tgs, ds.astype(np.float32) / 8.0, sf_v)
        deltas, g, bi, bg = compute_utility_targets(cat_lpI[tgs], cat_ell[ugs], cat_y[tgs])
        return {
            "cat_h": cat_h, "cat_ell": torch.as_tensor(cat_ell.astype(np.float32), device=device),
            "cat_lpI": torch.as_tensor(cat_lpI.astype(np.float32), device=device),
            "cat_y": cat_y, "ps": ps, "ds": ds, "ugs": ugs, "tgs": tgs,
            "fb": fb, "deltas": deltas.astype(np.float32), "g": g, "bi": bi, "bg": bg,
        }

    tr_d = build_pairs(tr_parts)
    pf_d = build_pairs(pf_parts)

    # Shuffled utility targets within (participant, age) for control G
    deltas_shuf = tr_d["deltas"].copy()
    rng_sh = np.random.Generator(np.random.PCG64(np.random.SeedSequence([20271, rot, seed])))
    bkt = defaultdict(list)
    for i in range(len(tr_d["ds"])):
        bkt[(tr_d["ps"][i], int(tr_d["ds"][i]))].append(i)
    for idxs in bkt.values():
        if len(idxs) > 1:
            ai = np.asarray(idxs, np.int64)
            deltas_shuf[ai] = tr_d["deltas"][rng_sh.permutation(ai)]

    # Fit StandardScaler on backbone_train base features A..E only
    scalers = {}
    for arm in ("A", "B", "C", "D", "E"):
        mu = tr_d["fb"][arm].mean(axis=0)
        sd = tr_d["fb"][arm].std(axis=0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        scalers[arm] = (mu.astype(np.float32), sd.astype(np.float32))

    def make_batch_x(arm: str, tab: dict, sl: np.ndarray) -> torch.Tensor:
        base_arm = "E" if arm in ("F", "G", "H") else arm
        mu, sd = scalers[base_arm]
        xb = torch.as_tensor((tab["fb"][base_arm][sl] - mu) / sd, dtype=torch.float32, device=device)
        if arm in ("A", "B", "C", "D", "E"):
            return xb
        ug = torch.as_tensor(tab["ugs"][sl], dtype=torch.long, device=device)
        tg = torch.as_tensor(tab["tgs"][sl], dtype=torch.long, device=device)
        hu = tab["cat_h"][ug]; ht = tab["cat_h"][tg]
        eu = tab["cat_ell"][ug]
        return torch.cat([xb, hu, ht, ht - hu, eu], dim=-1)

    age_idx = [np.flatnonzero(tr_d["ds"] == d) for d in range(1, 9)]
    rng_pf = np.random.Generator(np.random.PCG64(np.random.SeedSequence([20272, rot, seed])))
    pf_sub = rng_pf.choice(len(pf_d["ds"]), size=min(20000, len(pf_d["ds"])), replace=False)
    pf_y_t = torch.as_tensor(pf_d["cat_y"][pf_d["tgs"][pf_sub]], dtype=torch.long, device=device)
    pf_dl_t = torch.as_tensor(pf_d["deltas"][pf_sub], dtype=torch.float32, device=device)
    pf_lpi_t = pf_d["cat_lpI"][torch.as_tensor(pf_d["tgs"][pf_sub], device=device)]
    pf_ell_t = pf_d["cat_ell"][torch.as_tensor(pf_d["ugs"][pf_sub], device=device)]

    in_dims = {"A": 1, "B": 2, "C": 7, "D": 4, "E": 11, "F": 414, "G": 414, "H": 414}
    models = {}
    for ai_i, arm in enumerate(MSE_ARMS + ["H"]):
        torch.manual_seed(seed * 100 + 50 + ai_i)
        out_d = 1 if arm == "H" else 5
        net = UtilityMLP(in_dims[arm], out_dim=out_d, hid=64).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        rr = np.random.Generator(np.random.PCG64(np.random.SeedSequence([50 + ai_i, rot, seed])))
        tgt_arr = deltas_shuf if arm == "G" else tr_d["deltas"]
        x_pf = make_batch_x(arm, pf_d, pf_sub)
        best_vl, best_sd = float("inf"), None
        for ep in range(1, 21):
            net.train()
            ep_idx = np.concatenate([rr.choice(ai, size=5000, replace=(len(ai) < 5000)) for ai in age_idx])
            rr.shuffle(ep_idx)
            for a in range(0, len(ep_idx), 1024):
                sl = ep_idx[a:a + 1024]
                xb = make_batch_x(arm, tr_d, sl)
                if arm == "H":
                    g_hat = torch.sigmoid(net(xb)).squeeze(-1)[:, None]
                    ug = torch.as_tensor(tr_d["ugs"][sl], device=device)
                    tg = torch.as_tensor(tr_d["tgs"][sl], device=device)
                    yt = torch.as_tensor(tr_d["cat_y"][tr_d["tgs"][sl]], dtype=torch.long, device=device)
                    loss = F.cross_entropy(tr_d["cat_lpI"][tg] + g_hat * tr_d["cat_ell"][ug], yt)
                else:
                    yb = torch.as_tensor(tgt_arr[sl], dtype=torch.float32, device=device)
                    loss = F.mse_loss(net(xb), yb)
                opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                if arm == "H":
                    gh = torch.sigmoid(net(x_pf)).squeeze(-1)[:, None]
                    vl = float(F.cross_entropy(pf_lpi_t + gh * pf_ell_t, pf_y_t).item())
                else:
                    vl = float(F.mse_loss(net(x_pf), pf_dl_t).item())
            if vl < best_vl:
                best_vl = vl
                best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        net.load_state_dict({k: v.to(device) for k, v in best_sd.items()}); net.eval()
        models[arm] = net

    # Helper: run all arms A..I + S2B1 references on a participant & delay trace
    def eval_trace_preds(p: str, dl: np.ndarray):
        T = len(dl); u = s2.newest_arrived_u(dl); has = u >= 0; us = np.maximum(u, 0)
        d = np.where(has, np.arange(T) - u, 0).astype(np.int64)
        lpi_t = log_pI[p]; pi_t = pI[p]; y = y_map[p]
        ll_u = np.where(has[:, None], logL[p][us], 0.0)
        pv_u = np.where(has[:, None], pIV[p][us], pi_t)
        d0 = np.flatnonzero(has & (d == 0)); vt = np.flatnonzero(has & (d > 0))
        out_lp = {}
        out_alpha = {}
        out_pg1 = {}
        # S2B1 references
        out_lp["S2B1_A_imu"] = lpi_t
        out_lp["S2B1_C_mix"] = np.log(np.maximum(w_c * pv_u + (1.0 - w_c) * pi_t, EPS))
        out_lp["S2B1_E_age"] = s2.log_softmax64(lpi_t + np.where(has, np.exp(-lam_e * d), 0.0)[:, None] * ll_u)
        lpF = lpi_t.copy()
        if d0.size: lpF[d0] = s2.log_softmax64(lpi_t[d0] + ll_u[d0])
        if vt.size:
            sf_v = sF_map[p][vt, np.minimum(d[vt], 8) - 1].astype(np.float64)[:, None]
            lpF[vt] = s2.log_softmax64(lpi_t[vt] + sf_v * ll_u[vt])
        out_lp["S2B1_F_surv"] = lpF
        out_lp["S2B1_H_ecep"], _ = s2.infer_ecep_seq(m_H, h_map[p], u, lpi_t, logL[p], pi_t, device)

        # Initialize arms A..I
        for arm in ALL_ARMS:
            lp_a = lpi_t.copy()
            al_a = np.zeros(T, dtype=np.float64)
            pg1 = np.zeros(T, dtype=np.float64)
            if d0.size:
                lp_a[d0] = s2.log_softmax64(lpi_t[d0] + ll_u[d0])
                al_a[d0] = 1.0
            out_lp[arm] = lp_a
            out_alpha[arm] = al_a
            out_pg1[arm] = pg1

        if vt.size:
            dn = (np.minimum(d[vt], 8).astype(np.float32) / 8.0)
            sf_v = sF_map[p][vt, np.minimum(d[vt], 8) - 1].astype(np.float32)
            fb = build_base_feats(lpi_t, pi_t, pIV[p], u[vt], vt, dn, sf_v)
            with torch.no_grad():
                hu = h_map[p][torch.as_tensor(u[vt], device=device)]
                ht = h_map[p][torch.as_tensor(vt, device=device)]
                eu = torch.as_tensor(logL[p][u[vt]].astype(np.float32), device=device)
                for arm in MSE_ARMS + ["H"]:
                    ba = "E" if arm in ("F", "G", "H") else arm
                    mu, sd = scalers[ba]
                    xb = torch.as_tensor((fb[ba] - mu) / sd, dtype=torch.float32, device=device)
                    if arm in ("F", "G", "H"):
                        xb = torch.cat([xb, hu, ht, ht - hu, eu], dim=-1)
                    if arm == "H":
                        gh = torch.sigmoid(models["H"](xb)).squeeze(-1).cpu().numpy().astype(np.float64)
                        out_lp["H"][vt] = s2.log_softmax64(lpi_t[vt] + gh[:, None] * ll_u[vt])
                        out_alpha["H"][vt] = gh
                        out_pg1["H"][vt] = gh
                    else:
                        pnz = models[arm](xb).cpu().numpy().astype(np.float64)
                        al, _ = select_alpha_from_gains(pnz)
                        out_lp[arm][vt] = s2.log_softmax64(lpi_t[vt] + al[:, None] * ll_u[vt])
                        out_alpha[arm][vt] = al
                        out_pg1[arm][vt] = pnz[:, -1]
            # Oracle I (diagnostic only)
            dl_vt, _, bi_vt, _ = compute_utility_targets(lpi_t[vt], ll_u[vt], y[vt])
            al_i = ALPHAS[bi_vt]
            out_lp["I"][vt] = s2.log_softmax64(lpi_t[vt] + al_i[:, None] * ll_u[vt])
            out_alpha["I"][vt] = al_i
            out_pg1["I"][vt] = dl_vt[:, -1]
        return out_lp, out_alpha, out_pg1, u, has, d, vt

    # Secondary causal EMA selection on policy_fit IID (identical budget for all arms)
    pf_outs = {p: eval_trace_preds(p, s2.eval_delay_trace("iid_uniform_0_8", rot, p, meta_map[p]["T"]))[0] for p in pf_parts}
    ema_sel = {}
    for arm in ALL_ARMS + REF_ARMS:
        if arm == "I":
            ema_sel[arm] = {"gamma": 1.0, "b": 0.0}
            continue
        best = (-1.0, 1.0, 0.0)
        for g in EMA_GAMMAS:
            pm = {p: s2b2.fixed_ema(np.exp(pf_outs[p][arm]), g) for p in pf_parts}
            for b in BG_GRID:
                f1s = [s2b2._macro_f1_19_fast(np.argmax(np.log(np.maximum(pm[p], EPS)) + (np.array([b] + [0.0]*18)), axis=1), y_map[p]) for p in pf_parts]
                mf1 = float(np.mean(f1s))
                if mf1 > best[0]:
                    best = (mf1, g, b)
        ema_sel[arm] = {"gamma": float(best[1]), "b": float(best[2])}

    # Task 1: Utility decomposition across lags d=1..8 on evaluation participants
    decomp_by_lag = {}
    for d in range(1, 9):
        d1_all, g_all, bg_all, bi_all, cont_all, sf_all, st_all, b2f_all, f2b_all = [], [], [], [], [], [], [], [], []
        for p in ev_parts:
            y = y_map[p]; Tp = len(y)
            if Tp <= d: continue
            ts = np.arange(d, Tp, dtype=np.int64); us = ts - d
            deltas, g, bi, bg = compute_utility_targets(log_pI[p][ts], logL[p][us], y[ts])
            d1_all.append(deltas[:, -1]); g_all.append(g); bg_all.append(bg); bi_all.append(bi)
            cont_all.append((y[us] == y[ts]).astype(np.int64))
            sf_all.append(sF_map[p][ts, d - 1])
            st_all.append(meta_map[p]["stable"][ts])
            b2f = np.zeros(len(ts), bool); f2b = np.zeros(len(ts), bool)
            for c, _, _, nxt, _, tt in meta_map[p]["trans"]:
                m = (ts >= c) & (ts < min(nxt, c + 4))
                if tt == "BG_to_FG": b2f |= m
                elif tt == "FG_to_BG": f2b |= m
            b2f_all.append(b2f); f2b_all.append(f2b)
        d1 = np.concatenate(d1_all); g = np.concatenate(g_all); bg = np.concatenate(bg_all)
        cont = np.concatenate(cont_all); sf = np.concatenate(sf_all)
        st = np.concatenate(st_all); b2f = np.concatenate(b2f_all); f2b = np.concatenate(f2b_all)
        strata = {
            "all": np.ones(len(d1), bool),
            "true_same": cont == 1, "true_diff": cont == 0,
            "sF_lt_0.5": sf < 0.5, "sF_0.5_0.8": (sf >= 0.5) & (sf < 0.8),
            "sF_0.8_0.95": (sf >= 0.8) & (sf < 0.95), "sF_ge_0.95": sf >= 0.95,
            "stable": st, "BG_to_FG": b2f, "FG_to_BG": f2b,
        }
        sd = {}
        for sn, m in strata.items():
            if not np.any(m):
                sd[sn] = None; continue
            dm = d1[m]
            q25, q75 = np.percentile(dm, [25, 75])
            sd[sn] = {
                "n": int(m.sum()), "mean_d1": float(np.mean(dm)), "std_d1": float(np.std(dm)),
                "iqr_d1": float(q75 - q25), "mean_g": float(np.mean(g[m])),
                "mean_opt_gain": float(np.mean(bg[m])),
                "n_pos": int(np.sum(dm > 0)), "n_neg": int(np.sum(dm < 0)), "n_zero": int(np.sum(dm == 0)),
            }
        # R^2 of sF predicting Delta(1)
        r2_sf = float(np.corrcoef(sf, d1)[0, 1] ** 2) if (np.std(sf) > 0 and np.std(d1) > 0) else 0.0
        decomp_by_lag[str(d)] = {"strata": sd, "r2_sF_d1": r2_sf}

    # Evaluation across all 7 regimes + Arrival Audit
    metrics = {}
    metrics_ema = {}
    arr_audits = {}
    util_diag = {}
    for reg in s2.REGIMES:
        metrics[reg] = {}; metrics_ema[reg] = {}; arr_audits[reg] = {}; util_diag[reg] = {}
        for p in ev_parts:
            dl = s2.eval_delay_trace(reg, rot, p, meta_map[p]["T"])
            out_lp, out_al, out_pg1, u, has, d_arr, vt = eval_trace_preds(p, dl)
            y = y_map[p]; meta = meta_map[p]
            arr_audits[reg][p] = arrival_audit(dl, u, y, log_pI[p], logL[p])
            # Realized NLL gain vs IMU
            imu_nll = float(-np.mean(log_pI[p][np.arange(len(y)), y]))
            md = {}; me = {}; ud = {}
            for arm in ALL_ARMS + REF_ARMS:
                sc = s2b2.score_full(np.exp(out_lp[arm]), 0.0, y, meta)
                sc["nll_gain_vs_imu"] = float(imu_nll - sc["nll"])
                md[arm] = sc
                if arm != "I":
                    ge, be = ema_sel[arm]["gamma"], ema_sel[arm]["b"]
                    pe = s2b2.fixed_ema(np.exp(out_lp[arm]), ge)
                    me[arm] = s2b2.score_full(pe, be, y, meta)
            # Utility prediction diagnostics on delayed rows vt
            if vt.size > 0:
                dl_vt, _, _, _ = compute_utility_targets(log_pI[p][vt], logL[p][u[vt]], y[vt])
                true_d1 = dl_vt[:, -1]
                y_pos = (true_d1 > 0).astype(np.int64)
                for arm in ALL_ARMS:
                    pg = out_pg1[arm][vt]
                    auroc, auprc = _binary_auc_ap(y_pos, pg)
                    al_v = out_al[arm][vt]
                    hist = [float(np.mean(np.isclose(al_v, a))) for a in ALPHAS]
                    ud[arm] = {
                        "mean_alpha": float(np.mean(al_v)), "alpha_hist": hist,
                        "util_auroc": auroc, "util_auprc": auprc,
                        "util_rmse_d1": float(np.sqrt(np.mean((pg - true_d1) ** 2))),
                        "util_cal_gap_d1": float(np.mean(pg) - np.mean(true_d1)),
                    }
            metrics[reg][p] = md; metrics_ema[reg][p] = me; util_diag[reg][p] = ud
            if seed == 42 and reg in ("fixed0", "fixed4", "iid_uniform_0_8"):
                np.savez_compressed(
                    os.path.join(REPLAY_OUT, f"rot{rot}_{p}_{reg}.npz"),
                    y=y, delays=dl, u_idx=u,
                    lp_I=log_pI[p].astype(np.float32),
                    lp_F_arm=out_lp["F"].astype(np.float32),
                    lp_B_arm=out_lp["B"].astype(np.float32),
                    lp_G_arm=out_lp["G"].astype(np.float32),
                    lp_H_arm=out_lp["H"].astype(np.float32),
                    lp_I_oracle=out_lp["I"].astype(np.float32),
                    alpha_F=out_alpha["F"].astype(np.float32),
                    alpha_I=out_alpha["I"].astype(np.float32),
                    sF=sF_map[p].astype(np.float32),
                )

    rec = {
        "rot": rot, "seed": seed, "elapsed_sec": time.perf_counter() - t0,
        "ema_sel": ema_sel, "decomp_by_lag": decomp_by_lag,
        "arr_audits": arr_audits, "metrics": metrics, "metrics_ema": metrics_ema,
        "util_diag": util_diag,
    }
    tmp_j = out_json + ".tmp"
    with open(tmp_j, "w") as f:
        json.dump(rec, f)
    os.replace(tmp_j, out_json)
    print(f"  DONE rot={rot} seed={seed} elapsed={rec['elapsed_sec']:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    ann_db = json.load(open(s2.ANN_PATH))
    jobs = [(r, s) for r in s2.ROTS for s in s2.SEEDS]
    mine = [j for i, j in enumerate(jobs) if i % args.num_shards == args.shard]
    print(f"[PB-S2D0 shard {args.shard}/{args.num_shards}] {len(mine)} configs on {device}", flush=True)
    for r, s in mine:
        run_config(r, s, ann_db, device)


if __name__ == "__main__":
    main()
