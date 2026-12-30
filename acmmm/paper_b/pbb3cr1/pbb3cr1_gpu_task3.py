#!/usr/bin/env python3
"""PB-B3C-R1 Task 3 — Native-head vs representation-probe reversal & optimizer-step control.

Replays C, D, E, F x (correct, global_wrong derangement, pose_matched_neg nonoverlap)
at full budget x 3 paired seeds [42, 1027, 3407].
Computes: native heads (C, E), float64 anchor-worker LOWO Ridge probes, matched MLP probes,
effR, covariance spectrum, prediction L2 norm/variance, train vs held-out anchor gap,
and bounded 1024 vs full optimizer-step-matched control for C.
Retains SAME-SEED (seed42) checkpoints AND predictions privately for exact verifier replay.
"""
from __future__ import annotations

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
PRIV_OUT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb3cr1"
CKPT_DIR = os.path.join(PRIV_OUT, "checkpoints")
os.makedirs(CKPT_DIR, exist_ok=True)

ANCHOR_USERS = ["U0109", "U0111"]
EVAL_USERS = ["U0206", "U0208", "U0209"]
SESSIONS_5 = ["S0100", "S0200", "S0300", "S0400", "S0500"]
ATR_IDS = ["atr01", "atr02", "atr03", "atr04"]
UB_IDX = [5, 6, 7, 8, 9, 10]
MIN_CONF = 0.1
MAX_GAP_MS = 500.0
T_CTX = 30
T_FUT_3 = 30
D_IMU = 41
D_VIS = 52
SEEDS = [42, 1027, 3407]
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


def _set_seed(sd):
    np.random.seed(sd); torch.manual_seed(sd)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(sd)


def _load_atr10(u, s):
    sens = {}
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
        order = np.argsort(ts_l)
        sens[aid] = (np.asarray(ts_l, np.int64)[order], np.asarray(vl, np.float32)[order])
    return sens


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


def _sample_imu(sens, grid_ms, t_lo, t_hi):
    n = len(grid_ms); feats = np.zeros((n, 40), np.float32); valid = np.ones(n, np.float32)
    for si, aid in enumerate(ATR_IDS):
        ts_a, vv_a = sens[aid]
        i0 = int(np.searchsorted(ts_a, t_lo, "left")); i1 = int(np.searchsorted(ts_a, t_hi, "left"))
        if i1 - i0 < max(10, n): return None
        ts = ts_a[i0:i1]
        if (ts[0] - t_lo > MAX_GAP_MS) or ((t_hi - 1) - ts[-1] > MAX_GAP_MS) or (len(ts) >= 2 and np.max(np.diff(ts)) > MAX_GAP_MS):
            return None
        idx = np.clip(np.searchsorted(ts, grid_ms, "left"), 0, len(ts) - 1)
        ip = np.maximum(idx - 1, 0)
        idx = np.where(np.abs(ts[ip] - grid_ms) < np.abs(ts[idx] - grid_ms), ip, idx)
        valid *= (np.abs(ts[idx] - grid_ms) <= 200.0).astype(np.float32)
        feats[:, si * 10:(si + 1) * 10] = vv_a[i0:i1][idx]
    return np.concatenate([feats, valid[:, None]], axis=1)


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


def _disp(vc, vf):
    cx = vc[:, :34].reshape(len(vc), 17, 2)[:, UB_IDX, :]; cm = (vc[:, 34:51][:, UB_IDX] >= MIN_CONF) & (vc[:, -1] > 0.5)[:, None]
    cp = np.zeros((6, 2), np.float32); cok = np.zeros(6, bool)
    for j in range(6):
        vj = np.where(cm[:, j])[0]
        if len(vj) > 0: cp[j] = cx[vj[-1], j]; cok[j] = True
        else: cp[j] = cx[-1, j]
    fx = vf[:, :34].reshape(len(vf), 17, 2)[:, UB_IDX, :]; fm = (vf[:, 34:51][:, UB_IDX] >= MIN_CONF) & (vf[:, -1] > 0.5)[:, None]
    d = np.zeros((6, 2), np.float32); jm = np.zeros(6, np.float32)
    for j in range(6):
        vj = np.where(fm[:, j])[0]
        if cok[j] and len(vj) > 0: d[j] = fx[vj, j].mean(0) - cp[j]; jm[j] = 1.0
    return d.ravel().astype(np.float32), np.repeat(jm, 2).astype(np.float32), cp.ravel().astype(np.float32)


def _wmse(p, t, m):
    w = np.asarray(m, np.float64); d = np.asarray(p, np.float64) - np.asarray(t, np.float64)
    return float(np.sum((d ** 2) * w) / max(float(np.sum(w)), 1.0))


def _fit_pred_f64(Xtr, ytr, mtr, Xte, alpha):
    X1 = np.asarray(Xtr, np.float64); X2 = np.asarray(Xte, np.float64)
    Y = np.asarray(ytr, np.float64); M = np.asarray(mtr, np.float64)
    mu = X1.mean(0); sd = X1.std(0); sd = np.where(sd > 1e-12, sd, 1.0)
    Xn = (X1 - mu) / sd; Xe = (X2 - mu) / sd
    pred = np.zeros((len(Xe), Y.shape[1]), np.float64)
    for j in range(Y.shape[1]):
        w = M[:, j]; ws = float(w.sum())
        if ws <= 0: continue
        yb = float((w * Y[:, j]).sum() / ws)
        if alpha == "inf": pred[:, j] = yb; continue
        xb = (w[:, None] * Xn).sum(0) / ws
        Xc = Xn - xb; yc = Y[:, j] - yb
        wj = np.linalg.solve((Xc * w[:, None]).T @ Xc + float(alpha) * np.eye(Xn.shape[1]), (Xc * w[:, None]).T @ yc)
        pred[:, j] = (Xe - xb) @ wj + yb
    return pred


def _lowo_ridge_f64(Xtr, ytr, mtr, u_tr, Xte):
    ug = sorted(set(u_tr)); best_a = ALPHA_GRID[0]; best_l = float("inf")
    for a in ALPHA_GRID:
        num = 0.0; den = 0.0
        for gu in ug:
            ti = np.asarray([u != gu for u in u_tr]); vi = ~ti
            pv = _fit_pred_f64(Xtr[ti], ytr[ti], mtr[ti], Xtr[vi], a)
            wv = np.asarray(mtr[vi], np.float64)
            num += float((((pv - ytr[vi]) ** 2) * wv).sum()); den += float(wv.sum())
        ml = num / max(den, 1.0)
        if ml < best_l: best_l = ml; best_a = a
    pr = _fit_pred_f64(Xtr, ytr, mtr, Xte, best_a)
    pr_tr = _fit_pred_f64(Xtr, ytr, mtr, Xtr, best_a)
    return pr, str(best_a), best_l, _wmse(pr_tr, ytr, mtr)


def _spec_stats(Z):
    Zc = Z - Z.mean(0, keepdims=True)
    _, s, _ = np.linalg.svd(Zc, full_matrices=False)
    p = s / max(float(np.sum(s)), 1e-12)
    pp = p[p > 1e-12]
    effr = float(np.exp(-np.sum(pp * np.log(pp))))
    e = s ** 2; es = max(float(e.sum()), 1e-12)
    return effr, float(e[0] / es), float(e[:5].sum() / es)


def _true_derangement(n, rng):
    p = rng.permutation(n)
    for i in range(n):
        if p[i] == i:
            j = (i + 1) % n; p[i], p[j] = p[j], p[i]
    return p


def _pose_neg_nonoverlap(meta, cp):
    groups = defaultdict(list)
    for i, (u, s, t) in enumerate(meta): groups[(u, s)].append(i)
    out = np.full(len(meta), -1, np.int64)
    for _, idxs in groups.items():
        for i in idxs:
            ti = meta[i][2]
            cands = [j for j in idxs if j != i and abs(meta[j][2] - ti) >= 6000]
            if not cands: continue
            out[i] = cands[int(np.argmin(np.sum((cp[cands] - cp[i]) ** 2, axis=1)))]
    return out


class MaskedTemporalTransformer(nn.Module):
    def __init__(self, d_in, d_model=96, nhead=4, num_layers=2, dim_ff=192, dropout=0.1, max_len=64):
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


@torch.no_grad()
def _encode(enc, X, device, bs=512):
    enc.eval()
    return np.concatenate([enc(torch.from_numpy(X[i:i + bs]).to(device)).cpu().numpy() for i in range(0, len(X), bs)], axis=0)


def _train_arm(mode, Xtr, tgt, mtr, sd, max_steps, device):
    _set_seed(sd)
    enc = MaskedTemporalTransformer(D_IMU).to(device)
    if mode in ("direct_disp", "vis_phys"):
        head = nn.Sequential(nn.Linear(96, 96), nn.GELU(), nn.Linear(96, tgt.shape[1])).to(device)
    else:
        head = nn.Sequential(nn.Linear(96, 192), nn.LayerNorm(192), nn.GELU(), nn.Linear(192, tgt.shape[1])).to(device)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=1e-3, weight_decay=0.01)
    Xt = torch.from_numpy(Xtr).to(device); yt = torch.from_numpy(tgt.astype(np.float32)).to(device)
    mt = torch.from_numpy(mtr.astype(np.float32)).to(device) if mtr is not None else None
    rng = np.random.default_rng(sd + 1000)
    n = len(Xtr); bs = min(64, n); steps = 0
    while steps < max_steps:
        perm = rng.permutation(n)
        for s0 in range(0, n, bs):
            if steps >= max_steps: break
            bi = perm[s0:s0 + bs]
            opt.zero_grad()
            pr = head(enc(Xt[bi]))
            if mode == "direct_disp":
                loss = (((pr - yt[bi]) ** 2) * mt[bi]).sum() / mt[bi].sum().clamp(min=1.0)
            else:
                loss = F.mse_loss(pr, yt[bi])
            loss.backward(); opt.step(); steps += 1
    enc.eval(); head.eval()
    return enc, head


def _mlp_probe(Ztr, ytr, mtr, Zte, sd, device):
    _set_seed(sd + 777)
    mu = Ztr.mean(0); sd_s = np.maximum(Ztr.std(0), 1e-6)
    Xt = torch.from_numpy(((Ztr - mu) / sd_s).astype(np.float32)).to(device)
    Xe = torch.from_numpy(((Zte - mu) / sd_s).astype(np.float32)).to(device)
    yt = torch.from_numpy(ytr.astype(np.float32)).to(device)
    mt = torch.from_numpy(mtr.astype(np.float32)).to(device)
    net = nn.Sequential(nn.Linear(Xt.shape[1], 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 12)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.01)
    rng = np.random.default_rng(sd + 778)
    for _ in range(20):
        perm = rng.permutation(len(Xt))
        for s0 in range(0, len(Xt), 128):
            bi = perm[s0:s0 + 128]; opt.zero_grad()
            pr = net(Xt[bi])
            loss = (((pr - yt[bi]) ** 2) * mt[bi]).sum() / mt[bi].sum().clamp(min=1.0)
            loss.backward(); opt.step()
    net.eval()
    with torch.no_grad(): return net(Xe).cpu().numpy().astype(np.float64)


def _extract(users):
    out = defaultdict(list)
    for u in users:
        for s in SESSIONS_5:
            sens = _load_atr10(u, s); tsk, kpk, bbk = _load_kpt(u, s)
            t0s = max(max(sens[a][0][0] for a in ATR_IDS), int(tsk[0]))
            t1s = min(min(sens[a][0][-1] for a in ATR_IDS), int(tsk[-1]))
            for tl in range(int(t0s), int(t1s) - 6000, 3000):
                th = tl + 3000
                xi = _sample_imu(sens, tl + 100 * np.arange(T_CTX), tl, th)
                if xi is None: continue
                vc, o, sc = _seq_vis(tsk, kpk, bbk, tl + 100 * np.arange(T_CTX), tl, th)
                if vc is None: continue
                vf3, _, _ = _seq_vis(tsk, kpk, bbk, th + 100 * np.arange(T_FUT_3), th, th + 3000, o, sc)
                if vf3 is None: continue
                d3, m3, cp = _disp(vc, vf3)
                out["imu"].append(xi); out["vc"].append(vc); out["vf3"].append(vf3)
                out["d3"].append(d3); out["m3"].append(m3); out["cp"].append(cp); out["meta"].append((u, s, th))
    return {k: (v if k == "meta" else np.asarray(v, np.float32)) for k, v in out.items()}


def _block_boot_all_seed(preds_ref, preds_cand, true, mask, meta, n_boot=1000):
    """Paired 30s session-block bootstrap on all-seed averaged predictions (no p=0 claims!)."""
    w = np.asarray(mask, np.float64)
    def _rsq(p):
        return (((p - true) ** 2) * w).sum(1) / np.maximum(w.sum(1), 1.0)
    d = np.mean([_rsq(pc) - _rsq(pr) for pr, pc in zip(preds_ref, preds_cand)], axis=0)
    cl = defaultdict(list)
    for i, (u, s, t) in enumerate(meta): cl[(u, s, t // 30000)].append(i)
    carrs = [np.asarray(v, np.int64) for v in cl.values()]; nc = len(carrs)
    rng = np.random.default_rng(2026)
    bs = np.array([float(np.mean(d[np.concatenate([carrs[k] for k in rng.integers(0, nc, nc)])])) for _ in range(n_boot)])
    return {"n_blocks": int(nc), "delta_mse": float(np.mean(d)), "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))], "p_floor_1_over_B": float(max(2.0 * min(np.mean(bs <= 0), np.mean(bs >= 0)), 1.0 / n_boot))}


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PBB3CR1_GPU START device={device}", flush=True)

    ANC = _extract(ANCHOR_USERS); EVA = _extract(EVAL_USERS)
    u_anc = [m[0] for m in ANC["meta"]]
    mu_i = ANC["imu"][:, :, :40].mean((0, 1)); sd_i = np.maximum(ANC["imu"][:, :, :40].std((0, 1)), 1e-6)
    Xa = ANC["imu"].copy(); Xa[:, :, :40] = np.clip((Xa[:, :, :40] - mu_i) / sd_i, -10, 10)
    Xe = EVA["imu"].copy(); Xe[:, :, :40] = np.clip((Xe[:, :, :40] - mu_i) / sd_i, -10, 10)
    cnt = np.maximum(ANC["m3"].sum(0), 1.0)
    d3_mu = ((ANC["d3"] * ANC["m3"]).sum(0) / cnt).astype(np.float32)
    d3_sd = np.maximum(np.sqrt((((ANC["d3"] - d3_mu) ** 2) * ANC["m3"]).sum(0) / cnt), 1e-6).astype(np.float32)
    d3_n = (ANC["d3"] - d3_mu) / d3_sd

    # Frozen visual teachers (U0101/0102/0104 ONLY)
    r2m = np.load(R2_META)
    t_E = MaskedTemporalTransformer(D_VIS).to(device); t_Eh3 = nn.Sequential(nn.Linear(96, 96), nn.GELU(), nn.Linear(96, 12)).to(device)
    cke = torch.load(os.path.join(R2_CKPT, "E_future_phys_disp_seed42.pt"), map_location=device, weights_only=True)
    t_E.load_state_dict(cke["enc"]); t_Eh3.load_state_dict(cke["h3"]); t_E.eval(); t_Eh3.eval()
    t_G = MaskedTemporalTransformer(D_VIS).to(device)
    ckg = torch.load(os.path.join(R2_CKPT, "G_jepa_token_correct_seed42.pt"), map_location=device, weights_only=True)
    t_G.load_state_dict(ckg["enc"]); t_G.eval()
    with torch.no_grad():
        z_inst = _encode(t_G, ANC["vc"], device)
        z_fut = _encode(t_G, ANC["vf3"], device)
        e_phys = (t_Eh3(torch.from_numpy(_encode(t_E, ANC["vc"], device)).to(device)).cpu().numpy() * r2m["d3_sd"] + r2m["d3_mu"]).astype(np.float32)
    e_phys_n = (e_phys - d3_mu) / d3_sd

    der_idx = _true_derangement(len(Xa), np.random.default_rng(42))
    pm_idx = _pose_neg_nonoverlap(ANC["meta"], ANC["cp"])
    pm_vm = pm_idx >= 0

    full_steps = 40 * math.ceil(len(Xa) / 64)
    specs = [
        ("C_direct_paired_disp", "direct_disp", d3_n, ANC["m3"]),
        ("D_inst_vis_align", "inst_vis", z_inst, None),
        ("E_vis_phys_future_distill", "vis_phys", e_phys_n, None),
        ("F_vis_jepa_future_latent", "jepa_fut", z_fut, None),
    ]
    results = {}
    s42_preds_save = {"mu_imu": mu_i, "sd_imu": sd_i, "d3_mu": d3_mu, "d3_sd": d3_sd}
    all_probe_preds = {}
    all_nat_preds = {}

    for base_nm, mode, tg, m_tg in specs:
        for neg in ("correct", "global_wrong", "pose_matched_neg"):
            aname = f"{base_nm}_{neg}"
            per_seed = []
            pp_list = []; np_list = []
            for sd in SEEDS:
                if neg == "correct":
                    Xtr_u, tg_u, m_u, u_u = Xa, tg, m_tg, u_anc
                    y3_u, m3_u = ANC["d3"], ANC["m3"]
                elif neg == "global_wrong":
                    Xtr_u, tg_u, m_u, u_u = Xa, tg[der_idx], (m_tg[der_idx] if m_tg is not None else None), u_anc
                    y3_u, m3_u = ANC["d3"], ANC["m3"]
                else:
                    Xtr_u, tg_u, m_u, u_u = Xa[pm_vm], tg[pm_idx[pm_vm]], (m_tg[pm_idx[pm_vm]] if m_tg is not None else None), [u_anc[i] for i in np.where(pm_vm)[0]]
                    y3_u, m3_u = ANC["d3"][pm_vm], ANC["m3"][pm_vm]

                enc, head = _train_arm(mode, Xtr_u, tg_u, m_u, sd, full_steps, device)
                Ztr = _encode(enc, Xtr_u, device); Zte = _encode(enc, Xe, device)
                effr, sp1, sp5 = _spec_stats(Zte)
                pr_ridge, ba, lowo_val, tr_mse = _lowo_ridge_f64(Ztr, y3_u, m3_u, u_u, Zte)
                pr_mlp = _mlp_probe(Ztr, y3_u, m3_u, Zte, sd, device)
                pp_list.append(pr_ridge)

                nat_mse = None; nat_norm = None
                if mode in ("direct_disp", "vis_phys"):
                    with torch.no_grad():
                        pn = head(torch.from_numpy(Zte).to(device)).cpu().numpy().astype(np.float64) * d3_sd + d3_mu
                    nat_mse = _wmse(pn, EVA["d3"], EVA["m3"])
                    nat_norm = float(np.mean(np.linalg.norm(pn, axis=1)))
                    np_list.append(pn)
                    if sd == 42:
                        s42_preds_save[f"{aname}_nat"] = pn.astype(np.float32)

                if sd == 42:
                    ck = {"enc": enc.state_dict(), "head": head.state_dict()}
                    torch.save(ck, os.path.join(CKPT_DIR, f"{aname}_seed42.pt"))
                    s42_preds_save[f"{aname}_probe"] = pr_ridge.astype(np.float32)

                per_seed.append({
                    "seed": sd, "probe_alpha": ba, "probe_lowo_mse": lowo_val, "probe_train_mse": tr_mse,
                    "probe_u02_mse": _wmse(pr_ridge, EVA["d3"], EVA["m3"]),
                    "probe_pred_l2_mean": float(np.mean(np.linalg.norm(pr_ridge, axis=1))),
                    "mlp_u02_mse": _wmse(pr_mlp, EVA["d3"], EVA["m3"]),
                    "native_u02_mse": nat_mse, "native_pred_l2_mean": nat_norm,
                    "effR": effr, "spec_top1_frac": sp1, "spec_top5_frac": sp5,
                })
            all_probe_preds[aname] = pp_list
            if np_list: all_nat_preds[aname] = np_list
            results[aname] = {
                "mean": {k: float(np.mean([x[k] for x in per_seed])) for k in (
                    "probe_lowo_mse", "probe_train_mse", "probe_u02_mse", "probe_pred_l2_mean", "mlp_u02_mse", "effR", "spec_top1_frac", "spec_top5_frac"
                )},
                "native_u02_mse_mean": float(np.mean([x["native_u02_mse"] for x in per_seed])) if per_seed[0]["native_u02_mse"] is not None else None,
                "per_seed": per_seed,
            }
            print(f"{aname:44s} | p3={results[aname]['mean']['probe_u02_mse']:.4f} mlp={results[aname]['mean']['mlp_u02_mse']:.4f} nat={str(round(results[aname]['native_u02_mse_mean'],4)) if results[aname]['native_u02_mse_mean'] else '—':>6s} lowo={results[aname]['mean']['probe_lowo_mse']:.4f} tr={results[aname]['mean']['probe_train_mse']:.4f} effR={results[aname]['mean']['effR']:4.1f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Bounded 1024 vs full optimizer-step-matched control for C_direct_paired_disp
    rng1024 = np.random.default_rng(42)
    i1024 = rng1024.choice(len(Xa), size=1024, replace=False)
    step_ctrl = {}
    for label, idxs, nsteps in (
        ("C_1024_ep40_640steps", i1024, 40 * math.ceil(1024 / 64)),
        ("C_1024_matched_full_steps", i1024, full_steps),
    ):
        nat_ms = []; pr_ms = []
        for sd in SEEDS:
            enc, head = _train_arm("direct_disp", Xa[idxs], d3_n[idxs], ANC["m3"][idxs], sd, nsteps, device)
            Ztr = _encode(enc, Xa[idxs], device); Zte = _encode(enc, Xe, device)
            pr, _, _, _ = _lowo_ridge_f64(Ztr, ANC["d3"][idxs], ANC["m3"][idxs], [u_anc[i] for i in idxs], Zte)
            with torch.no_grad():
                pn = head(torch.from_numpy(Zte).to(device)).cpu().numpy() * d3_sd + d3_mu
            nat_ms.append(_wmse(pn, EVA["d3"], EVA["m3"])); pr_ms.append(_wmse(pr, EVA["d3"], EVA["m3"]))
        step_ctrl[label] = {"n_steps": int(nsteps), "native_u02_mse": float(np.mean(nat_ms)), "probe_u02_mse": float(np.mean(pr_ms))}

    # All-seed paired block bootstrap contrasts
    boots = {
        "E_vs_C_native": _block_boot_all_seed(all_nat_preds["C_direct_paired_disp_correct"], all_nat_preds["E_vis_phys_future_distill_correct"], EVA["d3"], EVA["m3"], EVA["meta"]),
        "E_corr_vs_gwrong_native": _block_boot_all_seed(all_nat_preds["E_vis_phys_future_distill_global_wrong"], all_nat_preds["E_vis_phys_future_distill_correct"], EVA["d3"], EVA["m3"], EVA["meta"]),
        "E_corr_vs_pose_neg_native": _block_boot_all_seed(all_nat_preds["E_vis_phys_future_distill_pose_matched_neg"], all_nat_preds["E_vis_phys_future_distill_correct"], EVA["d3"], EVA["m3"], EVA["meta"]),
        "E_vs_D_probe": _block_boot_all_seed(all_probe_preds["D_inst_vis_align_correct"], all_probe_preds["E_vis_phys_future_distill_correct"], EVA["d3"], EVA["m3"], EVA["meta"]),
        "F_vs_D_probe": _block_boot_all_seed(all_probe_preds["D_inst_vis_align_correct"], all_probe_preds["F_vis_jepa_future_latent_correct"], EVA["d3"], EVA["m3"], EVA["meta"]),
    }

    np.savez(os.path.join(PRIV_OUT, "task3_s42_preds.npz"), **s42_preds_save)
    out = {
        "schema": "pbb3cr1-task3-v1",
        "full_steps": int(full_steps),
        "arms": _r(results),
        "optimizer_step_control_1024": _r(step_ctrl),
        "paired_all_seed_block_bootstrap": _r(boots),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    with open(os.path.join(THIS, "CMJ_PBB3CR1_TASK3_RESULTS.json"), "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(f"TASK3_DONE wall={out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
