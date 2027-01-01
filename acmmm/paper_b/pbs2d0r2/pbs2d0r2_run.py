#!/usr/bin/env python3
"""PB-S2D0-R2 Worker — Symmetric Cross-Fitting & Utility Learning Repair.

For each held-out fold in backbone_train (identical 3-fold partition to S2D0-R):
  1. Fit inertial/visual standardization strictly on inner_fit (fit_p \\ inner_val) from raw pbn3b features.
  2. Retrain original FrozenIMU architecture on inner_fit (20 ep, chunk=128 detached, grad clip 1.0).
  3. Train fold-local SourceFusionHead (epoch=1 for R1-matched comparison) & SurvivalGate (inner_val BCE).
  4. Fit T_I_fold and T_IV_fold strictly on inner_val NLL.
  5. Generate OOF IMU, source, survival, hidden states, and utility targets for held-out val_p.

Arms: A (R1 asym), B (both in-sample), C (sym full 414d), D (sym pred-space 87d),
      D_asym (R1 asym pred-space 87d), E (C shuf), F (C NLL gate), G (D shuf), H (D NLL gate).
All MSE arms also evaluated with policy_fit IID-only per-alpha mean bias correction (_biascal).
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
sys.path.insert(0, os.path.join(PB, "pbs2d0"))
import pbs2b1_run as s2  # noqa: E402
import pbs2b2_run as s2b2  # noqa: E402
import pbs2d0_run as s2d0  # noqa: E402

PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
RAW_I_DIR = os.path.join(PRIV, "pbn3b", "features", "inertial", "50hz", "60_frames_30_stride")
RAW_V_DIR = os.path.join(PRIV, "pbn3b", "features", "i3d", "60fps", "60_frames_30_stride")
RAW_I_ALT = os.path.join(PRIV, "pbn3a", "processed", "inertial_features", "50hz", "60_frames_30_stride")
RAW_V_ALT = os.path.join(PRIV, "pbn3a", "processed", "i3d_features", "60fps", "60_frames_30_stride")


def _load_raw(p: str, kind: str) -> np.ndarray:
    d1, d2 = (RAW_I_DIR, RAW_I_ALT) if kind == "i" else (RAW_V_DIR, RAW_V_ALT)
    for d in (d1, d2):
        fp = os.path.join(d, f"{p}.npy")
        if os.path.exists(fp):
            return np.asarray(np.load(fp), np.float64)
    raise FileNotFoundError(f"Missing raw {kind} feature for {p}")
PRIV_OUT = os.path.join(PRIV, "pbs2d0r2")
EVAL_OUT = os.path.join(PRIV_OUT, "eval")
CKPT_OUT = os.path.join(PRIV_OUT, "checkpoints")
REPLAY_OUT = os.path.join(PRIV_OUT, "replay")
for _d in (PRIV_OUT, EVAL_OUT, CKPT_OUT, REPLAY_OUT):
    os.makedirs(_d, exist_ok=True)

ALPHAS = s2d0.ALPHAS
ARMS = ["A", "B", "C", "D", "D_asym", "E", "F", "G", "H"]
BIASCAL_ARMS = ["A", "B", "C", "D", "D_asym"]
EMA_GAMMAS = [0.1, 0.25, 0.5, 0.75, 1.0]
BG_GRID = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
EPS = 1e-15


def fit_norm(arr_list: list[np.ndarray]):
    """float64 mean/std accumulation, std_floor=1e-6, return float32 (mean, std)."""
    n_tot = 0
    s1 = None
    s2_ = None
    for a in arr_list:
        x = np.asarray(a, dtype=np.float64)
        if s1 is None:
            s1 = np.zeros(x.shape[1], dtype=np.float64)
            s2_ = np.zeros(x.shape[1], dtype=np.float64)
        s1 += x.sum(axis=0)
        s2_ += np.sum(x * x, axis=0)
        n_tot += x.shape[0]
    mu = s1 / n_tot
    var = np.maximum(s2_ / n_tot - mu * mu, 0.0)
    sd = np.maximum(np.sqrt(var), 1e-6)
    return mu.astype(np.float32), sd.astype(np.float32)


def apply_norm(x_raw: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return ((x_raw.astype(np.float32) - mu) / sd).astype(np.float32)


def train_fold_imu(xi_fit: dict, y_fit: dict, fit_parts: list[str],
                   rot: int, seed: int, fi: int, device: torch.device):
    """Exact FrozenIMU training recipe (20 ep, chunk=128 detached hidden, grad clip 1.0)."""
    torch.manual_seed(seed * 1000 + fi * 17 + 1)
    model = s2.FrozenIMU().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4, foreach=False)
    for ep in range(20):
        model.train()
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, rot, fi, ep, 0x3C])))
        order = rng.permutation(len(fit_parts))
        for pi in order:
            p = fit_parts[int(pi)]
            xi = xi_fit[p]
            yt = y_fit[p]
            T = int(xi.shape[0])
            h = torch.zeros((1, 1, 128), dtype=torch.float32, device=device)
            for a in range(0, T, 128):
                b = min(T, a + 128)
                x = model.inertial_proj(xi[a:b]).unsqueeze(1)
                y_g, h = model.gru(x, h.detach())
                logits = model.classifier(y_g.squeeze(1))
                loss = F.cross_entropy(logits, yt[a:b])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
    model.eval()
    return model


def train_symmetric_oof(raw_i: dict, raw_v: dict, y_map: dict, tr_parts: list[str],
                        rot: int, seed: int, device: torch.device, save_ckpt: bool):
    """Train 3-fold fully symmetric OOF (norm + IMU + src ep-1 + Surv + inner T_I/T_IV)."""
    folds = [tr_parts[i::3] for i in range(3)]
    h_oof, zI_oof, zIV_oof, sF_oof = {}, {}, {}, {}
    TI_oof, TIV_oof = {}, {}
    fold_prov = []
    fold_ckpts = []

    for fi in range(3):
        val_p = folds[fi]
        fit_p = [p for j, f in enumerate(folds) if j != fi for p in f]
        inner_val = [fit_p[0]]
        inner_fit = fit_p[1:]
        assert not (set(val_p) & set(fit_p))
        assert not (set(val_p) & set(inner_fit))
        assert not (set(inner_val) & set(inner_fit))

        # 1. Fit preprocessing strictly on inner_fit from RAW pbn3b features
        mu_i, sd_i = fit_norm([raw_i[p] for p in inner_fit])
        mu_v, sd_v = fit_norm([raw_v[p] for p in inner_fit])
        all_f = inner_fit + inner_val + val_p
        xi_t = {p: torch.as_tensor(apply_norm(raw_i[p], mu_i, sd_i), device=device) for p in all_f}
        xv_t = {p: torch.as_tensor(apply_norm(raw_v[p], mu_v, sd_v), device=device) for p in all_f}
        yt_t = {p: torch.as_tensor(y_map[p], dtype=torch.long, device=device) for p in inner_fit}

        # 2. Train fold-local FrozenIMU on inner_fit
        m_imu = train_fold_imu(xi_t, yt_t, inner_fit, rot, seed, fi, device)
        hf, zif = {}, {}
        with torch.no_grad():
            for p in all_f:
                hp, zip_ = m_imu.extract(xi_t[p])
                hf[p] = hp.detach()
                zif[p] = zip_.detach().cpu().numpy().astype(np.float64)

        # 3. Fit fold-local T_I strictly on inner_val
        t_i_f = s2.fit_temperature(np.concatenate([zif[p] for p in inner_val]), np.concatenate([y_map[p] for p in inner_val]))

        # 4. Train fold-local SourceFusionHead (epoch=1 for R1-matched comparison)
        torch.manual_seed(seed * 100 + 30 + fi)
        f_src_f = s2.SourceFusionHead().to(device)
        opt_s = torch.optim.AdamW(f_src_f.parameters(), lr=1e-3, weight_decay=1e-4)
        fh = torch.cat([hf[p] for p in inner_fit], dim=0)
        fv = torch.cat([xv_t[p] for p in inner_fit], dim=0)
        fy = torch.as_tensor(np.concatenate([y_map[p] for p in inner_fit]), dtype=torch.long, device=device)
        rng_s = np.random.Generator(np.random.PCG64(np.random.SeedSequence([3200 + fi, rot, seed])))
        perm = torch.as_tensor(rng_s.permutation(fh.shape[0]), dtype=torch.long, device=device)
        f_src_f.train()
        for a in range(0, fh.shape[0], 512):
            idx = perm[a:a + 512]; opt_s.zero_grad()
            F.cross_entropy(f_src_f(fh[idx], fv[idx]), fy[idx]).backward(); opt_s.step()
        f_src_f.eval()
        with torch.no_grad():
            iv_ziv = np.concatenate([f_src_f(hf[p], xv_t[p]).cpu().numpy().astype(np.float64) for p in inner_val])
            t_iv_f = s2.fit_temperature(iv_ziv, np.concatenate([y_map[p] for p in inner_val]))

        # 5. Train fold-local SurvivalGate (20 ep uniform-age d=1..8, select on inner_val BCE)
        all_tr = inner_fit + inner_val
        p_off = {}; cur = 0
        for p in all_tr: p_off[p] = cur; cur += len(y_map[p])
        cat_h = torch.cat([hf[p] for p in all_tr], dim=0)
        def bp(parts):
            us, ts, ds, nb = [], [], [], []
            for p in parts:
                y = y_map[p]; Tp = len(y); cp = np.zeros(Tp, np.int64)
                if Tp > 1: cp[1:] = np.cumsum(y[1:] != y[:-1])
                for d in range(1, min(8, Tp - 1) + 1):
                    ta = np.arange(d, Tp, dtype=np.int64); ua = ta - d
                    us.append(p_off[p] + ua); ts.append(p_off[p] + ta)
                    ds.append(np.full(len(ta), d, dtype=np.int64)); nb.append((cp[ta] == cp[ua]).astype(np.float32))
            return np.concatenate(us), np.concatenate(ts), np.concatenate(ds), np.concatenate(nb)
        tr_u, tr_t, tr_d, tr_nb = bp(inner_fit)
        iv_u, iv_t, iv_d, iv_nb = bp(inner_val)
        age_idx = [np.flatnonzero(tr_d == d) for d in range(1, 9)]
        rr_sv = np.random.Generator(np.random.PCG64(np.random.SeedSequence([3300 + fi, rot, seed])))
        iv_sub = rr_sv.choice(len(iv_d), size=min(10000, len(iv_d)), replace=False)
        iv_ut = torch.as_tensor(iv_u[iv_sub], device=device); iv_tt = torch.as_tensor(iv_t[iv_sub], device=device)
        iv_dn = torch.as_tensor((iv_d[iv_sub].astype(np.float32) / 8.0)[:, None], device=device)
        iv_y = torch.as_tensor(iv_nb[iv_sub], device=device)
        torch.manual_seed(seed * 100 + 70 + fi)
        m_F_f = s2.SurvivalGate().to(device)
        opt_F = torch.optim.AdamW(m_F_f.parameters(), lr=1e-3, weight_decay=1e-4)
        bl, bsd = float("inf"), None
        for ep in range(20):
            m_F_f.train()
            ei = np.concatenate([rr_sv.choice(ai, size=5000, replace=(len(ai) < 5000)) for ai in age_idx])
            rr_sv.shuffle(ei)
            for a in range(0, len(ei), 1024):
                sl = ei[a:a + 1024]
                loss = F.binary_cross_entropy_with_logits(
                    m_F_f(cat_h[torch.as_tensor(tr_u[sl], device=device)],
                          cat_h[torch.as_tensor(tr_t[sl], device=device)],
                          torch.as_tensor((tr_d[sl].astype(np.float32) / 8.0)[:, None], device=device)),
                    torch.as_tensor(tr_nb[sl], device=device))
                opt_F.zero_grad(); loss.backward(); opt_F.step()
            m_F_f.eval()
            with torch.no_grad():
                vl = float(F.binary_cross_entropy_with_logits(m_F_f(cat_h[iv_ut], cat_h[iv_tt], iv_dn), iv_y).item())
            if vl < bl:
                bl = vl; bsd = {k: v.detach().cpu().clone() for k, v in m_F_f.state_dict().items()}
        m_F_f.load_state_dict({k: v.to(device) for k, v in bsd.items()}); m_F_f.eval()

        # 6. Generate strictly OOF predictions/features for held-out val_p
        with torch.no_grad():
            for p in val_p:
                h_oof[p] = hf[p]
                zI_oof[p] = zif[p]
                zIV_oof[p] = f_src_f(hf[p], xv_t[p]).cpu().numpy().astype(np.float64)
                TI_oof[p] = t_i_f; TIV_oof[p] = t_iv_f
                Tp = len(y_map[p]); sf = np.zeros((Tp, 8), dtype=np.float32)
                for d in range(1, min(8, Tp - 1) + 1):
                    ts = np.arange(d, Tp, dtype=np.int64); us = ts - d
                    sf[ts, d - 1] = torch.sigmoid(m_F_f(hf[p][torch.as_tensor(us, device=device)],
                                                        hf[p][torch.as_tensor(ts, device=device)],
                                                        torch.full((len(ts), 1), d / 8.0, device=device))).cpu().numpy()
                sF_oof[p] = sf

        fold_prov.append({"fold": fi, "val_p": val_p, "inner_val": inner_val, "inner_fit": inner_fit,
                          "T_I_fold": t_i_f, "T_IV_fold": t_iv_f, "norm_mu_i_mean": float(mu_i.mean()), "norm_mu_v_mean": float(mu_v.mean())})
        if save_ckpt:
            fold_ckpts.append({
                "fold": fi, "val_p": val_p, "inner_val": inner_val, "inner_fit": inner_fit,
                "mu_i": mu_i, "sd_i": sd_i, "mu_v": mu_v, "sd_v": sd_v,
                "T_I_fold": t_i_f, "T_IV_fold": t_iv_f,
                "imu": {k: v.detach().cpu() for k, v in m_imu.state_dict().items()},
                "f_src": {k: v.detach().cpu() for k, v in f_src_f.state_dict().items()},
                "m_F": bsd,
            })

    return h_oof, zI_oof, zIV_oof, sF_oof, TI_oof, TIV_oof, fold_prov, fold_ckpts


def _build_pair_table(parts, h_m, lpi_m, pi_m, piv_m, ell_m, sf_m, y_m, rot, iid_only=False):
    p_off = {}; cur = 0
    for p in parts: p_off[p] = cur; cur += len(y_m[p])
    ps, us, ts, ds, ugs, tgs = [], [], [], [], [], []
    for p in parts:
        Tp = len(y_m[p])
        if iid_only:
            dl = s2.eval_delay_trace("iid_uniform_0_8", rot, p, Tp)
            u = s2.newest_arrived_u(dl)
            vt = np.flatnonzero((u >= 0) & (u < np.arange(Tp)))
            ta = vt; ua = u[vt]; da = np.minimum(ta - ua, 8)
            ps.append(np.full(len(ta), p, dtype=object))
            us.append(ua); ts.append(ta); ds.append(da)
            ugs.append(p_off[p] + ua); tgs.append(p_off[p] + ta)
        else:
            for d in range(1, min(8, Tp - 1) + 1):
                ta = np.arange(d, Tp, dtype=np.int64); ua = ta - d
                ps.append(np.full(len(ta), p, dtype=object))
                us.append(ua); ts.append(ta); ds.append(np.full(len(ta), d, dtype=np.int64))
                ugs.append(p_off[p] + ua); tgs.append(p_off[p] + ta)
    cat_h = torch.cat([h_m[p] for p in parts], dim=0)
    cat_lpI = np.concatenate([lpi_m[p] for p in parts], axis=0)
    cat_pI = np.concatenate([pi_m[p] for p in parts], axis=0)
    cat_pIV = np.concatenate([piv_m[p] for p in parts], axis=0)
    cat_ell = np.concatenate([ell_m[p] for p in parts], axis=0)
    cat_y = np.concatenate([y_m[p] for p in parts])
    ps = np.concatenate(ps); us = np.concatenate(us); ts = np.concatenate(ts)
    ds = np.concatenate(ds); ugs = np.concatenate(ugs); tgs = np.concatenate(tgs)
    sf_v = np.array([sf_m[p][t, d - 1] for p, t, d in zip(ps, ts, ds)], dtype=np.float32)
    fb_E = s2d0.build_base_feats(cat_lpI, cat_pI, cat_pIV, ugs, tgs, ds.astype(np.float32) / 8.0, sf_v)["E"]
    deltas, _, bi, bg = s2d0.compute_utility_targets(cat_lpI[tgs], cat_ell[ugs], cat_y[tgs])
    return {
        "cat_h": cat_h, "cat_pI": cat_pI.astype(np.float32), "cat_pIV": cat_pIV.astype(np.float32),
        "cat_ell": cat_ell.astype(np.float32), "cat_lpI": cat_lpI.astype(np.float32),
        "cat_y": cat_y, "ps": ps, "ds": ds, "ugs": ugs, "tgs": tgs,
        "fb": fb_E, "deltas": deltas.astype(np.float32), "bi": bi, "bg": bg,
    }


def _split_summary(zI, zIV, T_I, T_IV, y):
    lpi = s2.log_softmax64(zI / T_I); pi = np.exp(lpi)
    lpv = s2.log_softmax64(zIV / T_IV); pv = np.exp(lpv)
    ell = lpv - lpi; idx = np.arange(len(y))
    imu_nll = float(-np.mean(lpi[idx, y])); src_nll = float(-np.mean(lpv[idx, y]))
    return {
        "imu_f1": s2b2._macro_f1_19_fast(np.argmax(lpi, axis=1), y), "imu_nll": imu_nll,
        "imu_conf": float(np.mean(np.max(pi, axis=1))), "imu_ent": float(np.mean(s2d0._entropy(pi))),
        "src_f1": s2b2._macro_f1_19_fast(np.argmax(lpv, axis=1), y), "src_nll": src_nll,
        "src_conf": float(np.mean(np.max(pv, axis=1))), "src_ent": float(np.mean(s2d0._entropy(pv))),
        "src_adv_nll": float(imu_nll - src_nll),
        "ell_mean_abs": float(np.mean(np.abs(ell))), "ell_std": float(np.std(ell)),
    }


def run_config(rot: int, seed: int, ann_db: dict, device: torch.device):
    out_json = os.path.join(EVAL_OUT, f"rot{rot}_seed{seed}.json")
    if os.path.exists(out_json):
        print(f"  SKIP existing rot={rot} seed={seed}", flush=True)
        return
    t0 = time.perf_counter()
    torch.manual_seed(seed); np.random.seed(seed)
    sp = s2.rotation_splits(rot)
    tr_parts, pf_parts, ev_parts = sp["backbone_train"], sp["policy_fit"], sp["evaluation"]

    # Load raw unstandardized features for backbone_train (for strict fold-local preprocessing)
    raw_i = {p: _load_raw(p, "i") for p in tr_parts}
    raw_v = {p: _load_raw(p, "v") for p in tr_parts}

    # Load original full-training experts (for A/B, policy_fit, and evaluation)
    m_imu = s2.FrozenIMU().to(device)
    m_imu.load_state_dict(torch.load(os.path.join(s2.IMU_CKPT, f"method1_rotation{rot}_seed{seed}.pt"), map_location="cpu", weights_only=False)["state_dict"])
    m_imu.eval()
    f_src, m_F, m_H, T_I, T_IV, w_c, lam_e = s2d0.load_s2b1_ckpt(rot, seed, device)

    h_full, zI_full, v_full, zIV_full, y_map, meta_map = {}, {}, {}, {}, {}, {}
    with torch.no_grad():
        for p in tr_parts + pf_parts + ev_parts:
            xi = torch.as_tensor(np.asarray(np.load(os.path.join(s2.STD_DIR, f"rotation{rot}", f"{p}_inertial.npy")), np.float32), device=device)
            xv = torch.as_tensor(np.asarray(np.load(os.path.join(s2.STD_DIR, f"rotation{rot}", f"{p}_visual.npy")), np.float32), device=device)
            h, zI = m_imu.extract(xi)
            h_full[p] = h.detach(); zI_full[p] = zI.detach().cpu().numpy().astype(np.float64); v_full[p] = xv
            zIV_full[p] = f_src(h, xv).cpu().numpy().astype(np.float64)
            y = s2.load_labels_raw(ann_db, p, int(xi.shape[0]))
            y_map[p] = y; meta_map[p] = s2.prep_meta(y)

    # Full SurvivalGate predictions
    sF_full = {}
    with torch.no_grad():
        for p in tr_parts + pf_parts + ev_parts:
            Tp = len(y_map[p]); sf = np.zeros((Tp, 8), dtype=np.float32)
            for d in range(1, min(8, Tp - 1) + 1):
                ts = np.arange(d, Tp, dtype=np.int64); us = ts - d
                sf[ts, d - 1] = torch.sigmoid(m_F(h_full[p][torch.as_tensor(us, device=device)],
                                                  h_full[p][torch.as_tensor(ts, device=device)],
                                                  torch.full((len(ts), 1), d / 8.0, device=device))).cpu().numpy()
            sF_full[p] = sf

    # 1. Historical R1 asymmetric OOF source (epoch=1, transferred T_IV)
    folds = [tr_parts[i::3] for i in range(3)]
    zIV_R1 = {}
    for fi in range(3):
        val_p = folds[fi]; fit_p = [p for j, f in enumerate(folds) if j != fi for p in f]
        torch.manual_seed(seed * 100 + 30 + fi)
        hd = s2.SourceFusionHead().to(device)
        opt = torch.optim.AdamW(hd.parameters(), lr=1e-3, weight_decay=1e-4)
        fh = torch.cat([h_full[p] for p in fit_p], dim=0); fv = torch.cat([v_full[p] for p in fit_p], dim=0)
        fy = torch.as_tensor(np.concatenate([y_map[p] for p in fit_p]), dtype=torch.long, device=device)
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([3000 + fi, rot, seed])))
        perm = torch.as_tensor(rng.permutation(fh.shape[0]), dtype=torch.long, device=device)
        hd.train()
        for a in range(0, fh.shape[0], 512):
            idx = perm[a:a + 512]; opt.zero_grad(); F.cross_entropy(hd(fh[idx], fv[idx]), fy[idx]).backward(); opt.step()
        hd.eval()
        with torch.no_grad():
            for p in val_p: zIV_R1[p] = hd(h_full[p], v_full[p]).cpu().numpy().astype(np.float64)

    # 2. Fully symmetric 3-fold OOF (strict fold-local norm + IMU + src ep-1 + Surv + inner T_I/T_IV)
    h_sym, zI_sym, zIV_sym, sF_sym, TI_sym, TIV_sym, fold_prov, fold_ckpts = train_symmetric_oof(
        raw_i, raw_v, y_map, tr_parts, rot, seed, device, save_ckpt=(seed == 42)
    )

    # Build posterior dicts for all 3 training views: asym_R1, insamp, sym
    def mk_post(parts, zI_m, zIV_m, ti_m, tiv_m):
        lpi, pi, lpv, piv, ell = {}, {}, {}, {}, {}
        for p in parts:
            ti = ti_m[p] if isinstance(ti_m, dict) else ti_m
            tiv = tiv_m[p] if isinstance(tiv_m, dict) else tiv_m
            a = s2.log_softmax64(zI_m[p] / ti); b = s2.log_softmax64(zIV_m[p] / tiv)
            lpi[p] = a; pi[p] = np.exp(a); lpv[p] = b; piv[p] = np.exp(b); ell[p] = b - a
        return lpi, pi, lpv, piv, ell

    lpi_pf, pi_pf, lpv_pf, piv_pf, ell_pf = mk_post(pf_parts + ev_parts, zI_full, zIV_full, T_I, T_IV)
    lpi_A, pi_A, _, piv_A, ell_A = mk_post(tr_parts, zI_full, zIV_R1, T_I, T_IV)
    lpi_B, pi_B, _, piv_B, ell_B = mk_post(tr_parts, zI_full, zIV_full, T_I, T_IV)
    lpi_C, pi_C, _, piv_C, ell_C = mk_post(tr_parts, zI_sym, zIV_sym, TI_sym, TIV_sym)

    # Split diagnostics (participant-first within config)
    diag_splits = {
        "tr_asym_R1": _split_summary(np.concatenate([zI_full[p] for p in tr_parts]), np.concatenate([zIV_R1[p] for p in tr_parts]), T_I, T_IV, np.concatenate([y_map[p] for p in tr_parts])),
        "tr_insamp": _split_summary(np.concatenate([zI_full[p] for p in tr_parts]), np.concatenate([zIV_full[p] for p in tr_parts]), T_I, T_IV, np.concatenate([y_map[p] for p in tr_parts])),
        "tr_sym_OOF": _split_summary(np.concatenate([zI_sym[p] / TI_sym[p] for p in tr_parts]), np.concatenate([zIV_sym[p] / TIV_sym[p] for p in tr_parts]), 1.0, 1.0, np.concatenate([y_map[p] for p in tr_parts])),
        "pf_full": _split_summary(np.concatenate([zI_full[p] for p in pf_parts]), np.concatenate([zIV_full[p] for p in pf_parts]), T_I, T_IV, np.concatenate([y_map[p] for p in pf_parts])),
        "ev_full": _split_summary(np.concatenate([zI_full[p] for p in ev_parts]), np.concatenate([zIV_full[p] for p in ev_parts]), T_I, T_IV, np.concatenate([y_map[p] for p in ev_parts])),
    }

    # Pair tables
    tab_A = _build_pair_table(tr_parts, h_full, lpi_A, pi_A, piv_A, ell_A, sF_full, y_map, rot, iid_only=False)
    tab_B = _build_pair_table(tr_parts, h_full, lpi_B, pi_B, piv_B, ell_B, sF_full, y_map, rot, iid_only=False)
    tab_C = _build_pair_table(tr_parts, h_sym, lpi_C, pi_C, piv_C, ell_C, sF_sym, y_map, rot, iid_only=False)
    tab_pf = _build_pair_table(pf_parts, h_full, lpi_pf, pi_pf, piv_pf, ell_pf, sF_full, y_map, rot, iid_only=True)

    # Shuffled utility targets within (participant, age) for E (sym) and G (sym)
    def shuf_tab(tab):
        ds = tab["deltas"].copy()
        rr = np.random.Generator(np.random.PCG64(np.random.SeedSequence([20273, rot, seed])))
        bkt = defaultdict(list)
        for i in range(len(tab["ds"])): bkt[(tab["ps"][i], int(tab["ds"][i]))].append(i)
        for idxs in bkt.values():
            if len(idxs) > 1:
                ai = np.asarray(idxs, np.int64); ds[ai] = tab["deltas"][rr.permutation(ai)]
        return ds
    shuf_C = shuf_tab(tab_C)

    # Constant alpha selection on policy_fit IID (by NLL)
    best_ca, best_ca_nll = 1.0, float("inf")
    for a in ALPHAS:
        tn = tc = 0.0
        for p in pf_parts:
            dl = s2.eval_delay_trace("iid_uniform_0_8", rot, p, meta_map[p]["T"])
            u = s2.newest_arrived_u(dl); has = u >= 0; us = np.maximum(u, 0)
            lp = s2.log_softmax64(lpi_pf[p] + np.where(has[:, None], a * ell_pf[p][us], 0.0))
            tn += float(-np.sum(lp[np.arange(len(y_map[p])), y_map[p]])); tc += len(y_map[p])
        if tn / tc < best_ca_nll: best_ca_nll = tn / tc; best_ca = float(a)

    # Train all 9 arms (A, B, C, D, D_asym, E, F, G, H)
    def make_x(tab, sl, mode, mu, sd):
        xb = torch.as_tensor((tab["fb"][sl] - mu) / sd, dtype=torch.float32, device=device)
        if mode == "full":
            ug = torch.as_tensor(tab["ugs"][sl], device=device); tg = torch.as_tensor(tab["tgs"][sl], device=device)
            hu = tab["cat_h"][ug]; ht = tab["cat_h"][tg]
            eu = torch.as_tensor(tab["cat_ell"][tab["ugs"][sl]], device=device)
            return torch.cat([xb, hu, ht, ht - hu, eu], dim=-1)
        # pred-space 87d: E(11) + pI_t(19) + pI_u(19) + pIV_u(19) + ell_u(19)
        extra = np.concatenate([tab["cat_pI"][tab["tgs"][sl]], tab["cat_pI"][tab["ugs"][sl]],
                                tab["cat_pIV"][tab["ugs"][sl]], tab["cat_ell"][tab["ugs"][sl]]], axis=1)
        return torch.cat([xb, torch.as_tensor(extra, dtype=torch.float32, device=device)], dim=-1)

    scalers = {}
    for k, tab in (("A", tab_A), ("B", tab_B), ("C", tab_C)):
        mu = tab["fb"].mean(axis=0); sd = np.where(tab["fb"].std(axis=0) < 1e-6, 1.0, tab["fb"].std(axis=0))
        scalers[k] = (mu.astype(np.float32), sd.astype(np.float32))

    arm_spec = {
        "A": ("A", tab_A, "full", False, False),
        "B": ("B", tab_B, "full", False, False),
        "C": ("C", tab_C, "full", False, False),
        "D": ("C", tab_C, "pred", False, False),
        "D_asym": ("A", tab_A, "pred", False, False),
        "E": ("C", tab_C, "full", True, False),
        "F": ("C", tab_C, "full", False, True),
        "G": ("C", tab_C, "pred", True, False),
        "H": ("C", tab_C, "pred", False, True),
    }

    models = {}; bias_corrs = {}; pf_mean_alphas = {}
    pf_idx_all = np.arange(len(tab_pf["ds"]), dtype=np.int64)
    pf_y_t = torch.as_tensor(tab_pf["cat_y"][tab_pf["tgs"]], dtype=torch.long, device=device)
    pf_dl_t = torch.as_tensor(tab_pf["deltas"], dtype=torch.float32, device=device)
    pf_lpi_t = torch.as_tensor(tab_pf["cat_lpI"][tab_pf["tgs"]], dtype=torch.float32, device=device)
    pf_ell_t = torch.as_tensor(tab_pf["cat_ell"][tab_pf["ugs"]], dtype=torch.float32, device=device)

    for ai, arm in enumerate(ARMS):
        sk, tr_tab, mode, is_shuf, is_nll = arm_spec[arm]
        mu, sd = scalers[sk]
        in_d = 414 if mode == "full" else 87
        torch.manual_seed(seed * 100 + 80 + ai)
        net = s2d0.UtilityMLP(in_d, out_dim=(1 if is_nll else 5), hid=64).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        rr = np.random.Generator(np.random.PCG64(np.random.SeedSequence([80 + ai, rot, seed])))
        age_idx = [np.flatnonzero(tr_tab["ds"] == d) for d in range(1, 9)]
        tgt_arr = shuf_C if is_shuf else tr_tab["deltas"]
        x_pf = make_x(tab_pf, pf_idx_all, mode, mu, sd)
        best_vl, best_sd = float("inf"), None
        for ep in range(20):
            net.train()
            ei = np.concatenate([rr.choice(a_, size=5000, replace=(len(a_) < 5000)) for a_ in age_idx])
            rr.shuffle(ei)
            for a in range(0, len(ei), 1024):
                sl = ei[a:a + 1024]
                xb = make_x(tr_tab, sl, mode, mu, sd)
                if is_nll:
                    gh = torch.sigmoid(net(xb)).squeeze(-1)[:, None]
                    lpi_b = torch.as_tensor(tr_tab["cat_lpI"][tr_tab["tgs"][sl]], device=device)
                    ell_b = torch.as_tensor(tr_tab["cat_ell"][tr_tab["ugs"][sl]], device=device)
                    yt_b = torch.as_tensor(tr_tab["cat_y"][tr_tab["tgs"][sl]], dtype=torch.long, device=device)
                    loss = F.cross_entropy(lpi_b + gh * ell_b, yt_b)
                else:
                    loss = F.mse_loss(net(xb), torch.as_tensor(tgt_arr[sl], device=device))
                opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                if is_nll:
                    gh = torch.sigmoid(net(x_pf)).squeeze(-1)[:, None]
                    vl = float(F.cross_entropy(pf_lpi_t + gh * pf_ell_t, pf_y_t).item())
                else:
                    vl = float(F.mse_loss(net(x_pf), pf_dl_t).item())
            if vl < best_vl:
                best_vl = vl; best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        net.load_state_dict({k: v.to(device) for k, v in best_sd.items()}); net.eval()
        models[arm] = (net, sk, mode, is_nll, best_sd)
        with torch.no_grad():
            pr = net(x_pf).cpu().numpy().astype(np.float64)
            if is_nll:
                gh = 1.0 / (1.0 + np.exp(-pr.squeeze(-1)))
                pf_mean_alphas[arm] = float(np.mean(gh))
            else:
                al_pf, _ = s2d0.select_alpha_from_gains(pr)
                pf_mean_alphas[arm] = float(np.mean(al_pf))
                if arm in BIASCAL_ARMS:
                    bias_corrs[arm] = (tab_pf["deltas"].astype(np.float64).mean(axis=0) - pr.mean(axis=0))

    # Helper to run all arms & controls on a participant & delay trace
    def eval_trace(p, dl):
        T = len(dl); u = s2.newest_arrived_u(dl); has = u >= 0; us = np.maximum(u, 0)
        d = np.where(has, np.arange(T) - u, 0).astype(np.int64)
        lpi_t = lpi_pf[p]; pi_t = pi_pf[p]; ll_u = np.where(has[:, None], ell_pf[p][us], 0.0)
        d0 = np.flatnonzero(has & (d == 0)); vt = np.flatnonzero(has & (d > 0))
        y = y_map[p]
        outs = {}; alphas_out = {}; pg1_out = {}
        # S2B1 references
        outs["S2B1_A_imu"] = lpi_t
        outs["S2B1_E_age"] = s2.log_softmax64(lpi_t + np.where(has, np.exp(-lam_e * d), 0.0)[:, None] * ll_u)
        lpF_r = lpi_t.copy()
        if d0.size: lpF_r[d0] = s2.log_softmax64(lpi_t[d0] + ll_u[d0])
        if vt.size: lpF_r[vt] = s2.log_softmax64(lpi_t[vt] + sF_full[p][vt, np.minimum(d[vt], 8) - 1].astype(np.float64)[:, None] * ll_u[vt])
        outs["S2B1_F_surv"] = lpF_r
        outs["S2B1_H_ecep"], _ = s2.infer_ecep_seq(m_H, h_full[p], u, lpi_t, ell_pf[p], pi_t, device)
        for a in ALPHAS:
            outs[f"fixed_alpha_{a}"] = s2.log_softmax64(lpi_t + np.where(has[:, None], a * ll_u, 0.0))
        outs["pf_const_alpha"] = outs[f"fixed_alpha_{best_ca}"]
        for k_ma in ("C", "D"):
            ma = pf_mean_alphas[k_ma]
            outs[f"mean_alpha_const_{k_ma}"] = s2.log_softmax64(lpi_t + np.where(has[:, None], ma * ll_u, 0.0))
        # Oracle I
        lp_I = lpi_t.copy()
        if d0.size: lp_I[d0] = s2.log_softmax64(lpi_t[d0] + ll_u[d0])
        if vt.size:
            _, _, bi, _ = s2d0.compute_utility_targets(lpi_t[vt], ll_u[vt], y[vt])
            lp_I[vt] = s2.log_softmax64(lpi_t[vt] + ALPHAS[bi][:, None] * ll_u[vt])
        outs["oracle_I"] = lp_I

        if vt.size:
            dn = np.minimum(d[vt], 8).astype(np.float32) / 8.0
            sf_v = sF_full[p][vt, np.minimum(d[vt], 8) - 1].astype(np.float32)
            fb_ev = s2d0.build_base_feats(lpi_t, pi_t, piv_pf[p], u[vt], vt, dn, sf_v)["E"]
            hu = h_full[p][torch.as_tensor(u[vt], device=device)]
            ht = h_full[p][torch.as_tensor(vt, device=device)]
            eu = torch.as_tensor(ell_pf[p][u[vt]].astype(np.float32), device=device)
            extra = torch.as_tensor(np.concatenate([pi_t[vt], pi_t[u[vt]], piv_pf[p][u[vt]], ell_pf[p][u[vt]]], axis=1).astype(np.float32), device=device)

        for arm in ARMS:
            net, sk, mode, is_nll, _ = models[arm]
            mu, sd = scalers[sk]
            lp_a = lpi_t.copy()
            al_a = np.zeros(T, dtype=np.float64)
            pg1 = np.zeros(T, dtype=np.float64)
            if d0.size: lp_a[d0] = s2.log_softmax64(lpi_t[d0] + ll_u[d0]); al_a[d0] = 1.0
            if vt.size:
                with torch.no_grad():
                    xb = torch.as_tensor((fb_ev - mu) / sd, dtype=torch.float32, device=device)
                    xb = torch.cat([xb, hu, ht, ht - hu, eu], dim=-1) if mode == "full" else torch.cat([xb, extra], dim=-1)
                    pr = net(xb).cpu().numpy().astype(np.float64)
                if is_nll:
                    gh = 1.0 / (1.0 + np.exp(-pr.squeeze(-1)))
                    lp_a[vt] = s2.log_softmax64(lpi_t[vt] + gh[:, None] * ll_u[vt])
                    al_a[vt] = gh; pg1[vt] = gh
                else:
                    al, _ = s2d0.select_alpha_from_gains(pr)
                    lp_a[vt] = s2.log_softmax64(lpi_t[vt] + al[:, None] * ll_u[vt])
                    al_a[vt] = al; pg1[vt] = pr[:, -1]
                    if arm in BIASCAL_ARMS:
                        pr_b = pr + bias_corrs[arm][None, :]
                        al_b, _ = s2d0.select_alpha_from_gains(pr_b)
                        lp_b = lpi_t.copy()
                        if d0.size: lp_b[d0] = s2.log_softmax64(lpi_t[d0] + ll_u[d0])
                        lp_b[vt] = s2.log_softmax64(lpi_t[vt] + al_b[:, None] * ll_u[vt])
                        outs[f"{arm}_biascal"] = lp_b
                        al_ba = np.zeros(T, dtype=np.float64)
                        if d0.size: al_ba[d0] = 1.0
                        al_ba[vt] = al_b
                        alphas_out[f"{arm}_biascal"] = al_ba
                        pg1_b = np.zeros(T, dtype=np.float64); pg1_b[vt] = pr_b[:, -1]
                        pg1_out[f"{arm}_biascal"] = pg1_b
            outs[arm] = lp_a; alphas_out[arm] = al_a; pg1_out[arm] = pg1
        return outs, alphas_out, pg1_out, u, vt

    # Secondary EMA selection on policy_fit IID
    pf_outs = {p: eval_trace(p, s2.eval_delay_trace("iid_uniform_0_8", rot, p, meta_map[p]["T"]))[0] for p in pf_parts}
    ema_sel = {}
    for arm in ["C", "D", "C_biascal", "D_biascal", "S2B1_F_surv"]:
        best = (-1.0, 1.0, 0.0)
        for g in EMA_GAMMAS:
            pm = {p: s2b2.fixed_ema(np.exp(pf_outs[p][arm]), g) for p in pf_parts}
            for b in BG_GRID:
                f1s = [s2b2._macro_f1_19_fast(np.argmax(np.log(np.maximum(pm[p], EPS)) + np.array([b] + [0.0]*18), axis=1), y_map[p]) for p in pf_parts]
                mf1 = float(np.mean(f1s))
                if mf1 > best[0]: best = (mf1, g, b)
        ema_sel[arm] = {"gamma": float(best[1]), "b": float(best[2])}

    # Evaluation across all 7 regimes + detailed correction/damage diagnostics on fixed4
    metrics = {}; metrics_ema = {}; util_cal = {}
    for reg in s2.REGIMES:
        metrics[reg] = {}; metrics_ema[reg] = {}; util_cal[reg] = {}
        for p in ev_parts:
            dl = s2.eval_delay_trace(reg, rot, p, meta_map[p]["T"])
            outs, al_o, pg_o, u, vt = eval_trace(p, dl)
            y = y_map[p]; meta = meta_map[p]
            imu_pred = np.argmax(lpi_pf[p], axis=1)
            imu_ok = (imu_pred == y)
            md = {}; me = {}; uc = {}
            for ak, lp in outs.items():
                md[ak] = s2b2.score_full(np.exp(lp), 0.0, y, meta)
                if ak in ema_sel:
                    ge, be = ema_sel[ak]["gamma"], ema_sel[ak]["b"]
                    me[ak] = s2b2.score_full(s2b2.fixed_ema(np.exp(lp), ge), be, y, meta)
            if vt.size:
                dl_true, _, _, bg_true = s2d0.compute_utility_targets(lpi_pf[p][vt], ell_pf[p][u[vt]], y[vt])
                y_pos = (dl_true[:, -1] > 0).astype(np.int64)
                for ak in list(al_o.keys()):
                    pred_a = np.argmax(outs[ak][vt], axis=1)
                    a_ok = (pred_a == y[vt])
                    corr = float(np.mean((~imu_ok[vt]) & a_ok))
                    dmg = float(np.mean(imu_ok[vt] & (~a_ok)))
                    pg = pg_o[ak][vt]
                    auc, ap = s2d0._binary_auc_ap(y_pos, pg)
                    is_gate = ak in ("F", "H")
                    uc[ak] = {
                        "mean_alpha": float(np.mean(al_o[ak][vt])),
                        "frac_alpha0": float(np.mean(al_o[ak][vt] == 0.0)),
                        "util_auroc": auc, "util_auprc": ap,
                        "bias_d1": None if is_gate else float(np.mean(pg) - np.mean(dl_true[:, -1])),
                        "rmse_d1": None if is_gate else float(np.sqrt(np.mean((pg - dl_true[:, -1]) ** 2))),
                        "corr_rate": corr, "dmg_rate": dmg,
                        "regret_vs_oracle_nll": float(md[ak]["nll"] - md["oracle_I"]["nll"]),
                    }
            metrics[reg][p] = md; metrics_ema[reg][p] = me; util_cal[reg][p] = uc
            if seed == 42 and reg == "fixed4":
                np.savez_compressed(
                    os.path.join(REPLAY_OUT, f"rot{rot}_{p}_f4.npz"),
                    y=y, delays=dl, u_idx=u,
                    lp_C=outs["C"].astype(np.float32),
                    lp_D=outs["D"].astype(np.float32),
                    lp_C_bc=outs["C_biascal"].astype(np.float32),
                    lp_D_bc=outs["D_biascal"].astype(np.float32),
                    alpha_C=al_o["C"].astype(np.float32),
                    alpha_D=al_o["D"].astype(np.float32),
                )

    if seed == 42:
        torch.save({
            "rot": rot, "seed": seed, "fold_ckpts": fold_ckpts,
            "scalers": scalers, "bias_corrs": bias_corrs,
            "utility_heads": {a: {"sk": models[a][1], "mode": models[a][2], "is_nll": models[a][3], "sd": models[a][4]} for a in ARMS},
        }, os.path.join(CKPT_OUT, f"rot{rot}_seed42_sym.pt"))

    rec = {
        "rot": rot, "seed": seed, "elapsed_sec": time.perf_counter() - t0,
        "fold_prov": fold_prov, "pf_const_alpha": best_ca, "pf_mean_alphas": pf_mean_alphas,
        "ema_sel": ema_sel, "diag_splits": diag_splits,
        "metrics": metrics, "metrics_ema": metrics_ema, "util_cal": util_cal,
    }
    tmp_j = out_json + ".tmp"
    with open(tmp_j, "w") as f:
        json.dump(rec, f)
    os.replace(tmp_j, out_json)
    print(f"  DONE rot={rot} seed={seed} elapsed={rec['elapsed_sec']:.1f}s ca={best_ca} ma_C={pf_mean_alphas['C']:.2f} ma_D={pf_mean_alphas['D']:.2f}", flush=True)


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
    print(f"[PB-S2D0-R2 shard {args.shard}/{args.num_shards}] {len(mine)} configs on {device}", flush=True)
    for r, s in mine:
        run_config(r, s, ann_db, device)


if __name__ == "__main__":
    main()
