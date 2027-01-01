#!/usr/bin/env python3
"""PB-S2D0-R Worker — Source Training Consistency Repair & Failure Diagnosis.

Controlled source OOF regimes (paired init/sampling, identical architectures/budgets):
  R0 : 3-fold OOF (~2/3 backbone_train), epoch 12, transferred full-source T_IV
  R1 : 3-fold OOF (~2/3 backbone_train), epoch 1,  transferred full-source T_IV
  R1m: nested inner_fit OOF (fit_p \\ inner_val), epoch 1, transferred full-source T_IV
  R2 : nested inner_fit OOF (fit_p \\ inner_val), best epoch in 1..12 by inner_val NLL, transferred T_IV
  R3 : same R2 checkpoints, temperature T_IV_inner fitted strictly on inner_val NLL

Utility checkpoint selection modes:
  unif: historical S2D0 uniform-lag policy_fit MSE/NLL (applied to R0 for exact reproduction)
  iid : actual policy_fit iid_uniform_0_8 MSE/NLL (applied to R0, R1, R1m, R2, R3)

Arms per (regime, sel_mode): F, F_biascal, G (shuffled), H (direct NLL gate).
Matched controls: S2B1_A_imu, S2B1_E_age, S2B1_F_surv, S2B1_H_ecep, oracle_I,
fixed alpha=[0,.125,.25,.5,.75,1], pf_const_alpha.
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
PRIV_OUT = os.path.join(PRIV, "pbs2d0r")
EVAL_OUT = os.path.join(PRIV_OUT, "eval")
CKPT_OUT = os.path.join(PRIV_OUT, "checkpoints")
REPLAY_OUT = os.path.join(PRIV_OUT, "replay")
for _d in (PRIV_OUT, EVAL_OUT, CKPT_OUT, REPLAY_OUT):
    os.makedirs(_d, exist_ok=True)

ALPHAS = s2d0.ALPHAS
ALPHAS_NZ = s2d0.ALPHAS_NZ
OOF_REGS = ["R0", "R1", "R1m", "R2", "R3"]
ARMS = ["F", "G", "H"]
EPS = 1e-15


def _ece_10(probs: np.ndarray, y: np.ndarray) -> float:
    conf = np.max(probs, axis=1)
    ok = (np.argmax(probs, axis=1) == y).astype(np.float64)
    bins = np.linspace(0.0, 1.0, 11)
    n = len(y); ece = 0.0
    for b in range(10):
        m = (conf >= bins[b]) & (conf < bins[b + 1]) if b < 9 else (conf >= bins[b]) & (conf <= bins[b + 1])
        c = int(np.sum(m))
        if c > 0:
            ece += (c / n) * abs(float(np.mean(conf[m])) - float(np.mean(ok[m])))
    return float(ece)


def _split_diag(zI, zIV, T_I, T_IV, y):
    lpi = s2.log_softmax64(zI / T_I); pi = np.exp(lpi)
    lpv = s2.log_softmax64(zIV / T_IV); pv = np.exp(lpv)
    ell = lpv - lpi
    idx = np.arange(len(y))
    return {
        "imu_f1": s2b2._macro_f1_19_fast(np.argmax(lpi, axis=1), y),
        "imu_nll": float(-np.mean(lpi[idx, y])),
        "imu_conf": float(np.mean(np.max(pi, axis=1))),
        "imu_ent": float(np.mean(s2d0._entropy(pi))),
        "imu_logit_std": float(np.mean(np.std(zI, axis=1))),
        "src_f1": s2b2._macro_f1_19_fast(np.argmax(lpv, axis=1), y),
        "src_nll": float(-np.mean(lpv[idx, y])),
        "src_conf": float(np.mean(np.max(pv, axis=1))),
        "src_ent": float(np.mean(s2d0._entropy(pv))),
        "src_logit_std": float(np.mean(np.std(zIV, axis=1))),
        "src_ece": _ece_10(pv, y),
        "ell_mean_abs": float(np.mean(np.abs(ell))),
        "ell_std": float(np.std(ell)),
    }


def train_oof_sources(h_map, v_map, y_map, tr_parts, rot: int, seed: int, T_IV_full: float, device: torch.device):
    """Train paired 3-fold OOF source heads producing R0, R1, R1m, R2, R3 + epoch trajectories."""
    folds = [tr_parts[i::3] for i in range(3)]
    zIV_R0, zIV_R1, zIV_R1m, zIV_R2 = {}, {}, {}, {}
    T_R3_map = {}
    traj_outer = []  # inner_val NLL across epochs 1..12
    best_ep_R2 = []
    T_inner_list = []
    eff_sizes = {"outer_fit": [], "inner_fit": [], "inner_val": []}

    for fi in range(3):
        val_p = folds[fi]
        fit_p = [p for j, f in enumerate(folds) if j != fi for p in f]
        inner_val = [fit_p[0]]
        inner_fit = fit_p[1:]
        eff_sizes["outer_fit"].append(len(fit_p))
        eff_sizes["inner_fit"].append(len(inner_fit))
        eff_sizes["inner_val"].append(len(inner_val))

        # --- Outer 3-fold fit (R0 = epoch 12, R1 = epoch 1) ---
        torch.manual_seed(seed * 100 + 30 + fi)
        head = s2.SourceFusionHead().to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
        fh = torch.cat([h_map[p] for p in fit_p], dim=0)
        fv = torch.cat([v_map[p] for p in fit_p], dim=0)
        fy = torch.as_tensor(np.concatenate([y_map[p] for p in fit_p]), dtype=torch.long, device=device)
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([3000 + fi, rot, seed])))
        n = fh.shape[0]
        for ep in range(1, 13):
            head.train()
            perm = torch.as_tensor(rng.permutation(n), dtype=torch.long, device=device)
            for a in range(0, n, 512):
                idx = perm[a:a + 512]; opt.zero_grad()
                F.cross_entropy(head(fh[idx], fv[idx]), fy[idx]).backward(); opt.step()
            if ep == 1:
                head.eval()
                with torch.no_grad():
                    for p in val_p:
                        zIV_R1[p] = head(h_map[p], v_map[p]).cpu().numpy().astype(np.float64)
        head.eval()
        with torch.no_grad():
            for p in val_p:
                zIV_R0[p] = head(h_map[p], v_map[p]).cpu().numpy().astype(np.float64)

        # --- Nested inner_fit / inner_val (R1m = epoch 1, R2 = best inner_val epoch, R3 = R2 + inner T_IV) ---
        torch.manual_seed(seed * 100 + 30 + fi)  # identical init
        h2 = s2.SourceFusionHead().to(device)
        opt2 = torch.optim.AdamW(h2.parameters(), lr=1e-3, weight_decay=1e-4)
        ih = torch.cat([h_map[p] for p in inner_fit], dim=0)
        iv = torch.cat([v_map[p] for p in inner_fit], dim=0)
        iy = torch.as_tensor(np.concatenate([y_map[p] for p in inner_fit]), dtype=torch.long, device=device)
        vh = torch.cat([h_map[p] for p in inner_val], dim=0)
        vv = torch.cat([v_map[p] for p in inner_val], dim=0)
        vy = np.concatenate([y_map[p] for p in inner_val])
        rng2 = np.random.Generator(np.random.PCG64(np.random.SeedSequence([3100 + fi, rot, seed])))
        n2 = ih.shape[0]
        best_vl, best_ep, best_sd = float("inf"), 1, None
        ep_nlls = []
        for ep in range(1, 13):
            h2.train()
            perm = torch.as_tensor(rng2.permutation(n2), dtype=torch.long, device=device)
            for a in range(0, n2, 512):
                idx = perm[a:a + 512]; opt2.zero_grad()
                F.cross_entropy(h2(ih[idx], iv[idx]), iy[idx]).backward(); opt2.step()
            h2.eval()
            with torch.no_grad():
                vlg = h2(vh, vv).cpu().numpy().astype(np.float64)
                vl = float(-np.mean(s2.log_softmax64(vlg)[np.arange(len(vy)), vy]))
                ep_nlls.append(vl)
                if ep == 1:
                    for p in val_p:
                        zIV_R1m[p] = h2(h_map[p], v_map[p]).cpu().numpy().astype(np.float64)
                if vl < best_vl:
                    best_vl = vl; best_ep = ep
                    best_sd = {k: v.detach().cpu().clone() for k, v in h2.state_dict().items()}
        traj_outer.append(ep_nlls)
        best_ep_R2.append(best_ep)
        h2.load_state_dict({k: v.to(device) for k, v in best_sd.items()}); h2.eval()
        with torch.no_grad():
            iv_best_lg = h2(vh, vv).cpu().numpy().astype(np.float64)
            t_in = s2.fit_temperature(iv_best_lg, vy)
            T_inner_list.append(t_in)
            for p in val_p:
                zIV_R2[p] = h2(h_map[p], v_map[p]).cpu().numpy().astype(np.float64)
                T_R3_map[p] = t_in

    meta = {
        "eff_sizes": eff_sizes,
        "traj_inner_val_nll": np.mean(traj_outer, axis=0).tolist(),
        "best_ep_R2": best_ep_R2,
        "T_inner": T_inner_list,
    }
    return {"R0": zIV_R0, "R1": zIV_R1, "R1m": zIV_R1m, "R2": zIV_R2, "R3": zIV_R2}, T_R3_map, meta


def run_config(rot: int, seed: int, ann_db: dict, device: torch.device):
    out_json = os.path.join(EVAL_OUT, f"rot{rot}_seed{seed}.json")
    if os.path.exists(out_json):
        print(f"  SKIP existing rot={rot} seed={seed}", flush=True)
        return
    t0 = time.perf_counter()
    torch.manual_seed(seed); np.random.seed(seed)
    sp = s2.rotation_splits(rot)
    tr_parts, pf_parts, ev_parts = sp["backbone_train"], sp["policy_fit"], sp["evaluation"]

    m_imu = s2.FrozenIMU().to(device)
    m_imu.load_state_dict(torch.load(os.path.join(s2.IMU_CKPT, f"method1_rotation{rot}_seed{seed}.pt"), map_location="cpu", weights_only=False)["state_dict"])
    m_imu.eval()
    f_src, m_F, m_H, T_I, T_IV, w_c, lam_e = s2d0.load_s2b1_ckpt(rot, seed, device)

    h_map, zI_map, v_map, y_map, meta_map, zIV_full = {}, {}, {}, {}, {}, {}
    with torch.no_grad():
        for p in tr_parts + pf_parts + ev_parts:
            xi = torch.as_tensor(np.asarray(np.load(os.path.join(s2.STD_DIR, f"rotation{rot}", f"{p}_inertial.npy")), np.float32), device=device)
            xv = torch.as_tensor(np.asarray(np.load(os.path.join(s2.STD_DIR, f"rotation{rot}", f"{p}_visual.npy")), np.float32), device=device)
            h, zI = m_imu.extract(xi)
            h_map[p] = h.detach(); zI_map[p] = zI.detach().cpu().numpy().astype(np.float64); v_map[p] = xv
            zIV_full[p] = f_src(h, xv).cpu().numpy().astype(np.float64)
            y = s2.load_labels_raw(ann_db, p, int(xi.shape[0]))
            y_map[p] = y; meta_map[p] = s2.prep_meta(y)

    # Precompute sF(t, d) for d=1..8
    sF_map = {}
    with torch.no_grad():
        for p in tr_parts + pf_parts + ev_parts:
            Tp = len(y_map[p])
            sf = np.zeros((Tp, 8), dtype=np.float32)
            for d in range(1, min(8, Tp - 1) + 1):
                ts = np.arange(d, Tp, dtype=np.int64); us = ts - d
                sf[ts, d - 1] = torch.sigmoid(m_F(h_map[p][torch.as_tensor(us, device=device)],
                                                  h_map[p][torch.as_tensor(ts, device=device)],
                                                  torch.full((len(ts), 1), d / 8.0, device=device))).cpu().numpy()
            sF_map[p] = sf

    # Train OOF source heads R0, R1, R1m, R2, R3
    oof_z, T_R3_map, oof_meta = train_oof_sources(h_map, v_map, y_map, tr_parts, rot, seed, T_IV, device)

    # Split diagnostics: backbone_train (in-sample IMU + OOF source per regime), policy_fit, evaluation
    diag_splits = {
        "pf_full": _split_diag(np.concatenate([zI_map[p] for p in pf_parts]), np.concatenate([zIV_full[p] for p in pf_parts]), T_I, T_IV, np.concatenate([y_map[p] for p in pf_parts])),
        "ev_full": _split_diag(np.concatenate([zI_map[p] for p in ev_parts]), np.concatenate([zIV_full[p] for p in ev_parts]), T_I, T_IV, np.concatenate([y_map[p] for p in ev_parts])),
        "tr_imu_insample_fullsrc": _split_diag(np.concatenate([zI_map[p] for p in tr_parts]), np.concatenate([zIV_full[p] for p in tr_parts]), T_I, T_IV, np.concatenate([y_map[p] for p in tr_parts])),
    }
    for rn in OOF_REGS:
        t_list = [T_R3_map[p] if rn == "R3" else T_IV for p in tr_parts]
        ziv_scaled = np.concatenate([oof_z[rn][p] * (T_IV / t_list[i]) for i, p in enumerate(tr_parts)])
        diag_splits[f"tr_{rn}"] = _split_diag(np.concatenate([zI_map[p] for p in tr_parts]), ziv_scaled, T_I, T_IV, np.concatenate([y_map[p] for p in tr_parts]))

    # Evaluation posteriors (always full f_src with T_IV)
    log_pI, pI, log_pIV, pIV, logL = {}, {}, {}, {}, {}
    for p in pf_parts + ev_parts:
        lpi = s2.log_softmax64(zI_map[p] / T_I)
        lpv = s2.log_softmax64(zIV_full[p] / T_IV)
        log_pI[p] = lpi; pI[p] = np.exp(lpi); log_pIV[p] = lpv; pIV[p] = np.exp(lpv); logL[p] = lpv - lpi

    # Helper: build pair table for a subset of participants using given posteriors
    def build_pair_table(parts, lpi_m, pi_m, piv_m, ell_m, iid_only=False):
        p_off = {}; cur = 0
        for p in parts: p_off[p] = cur; cur += len(y_map[p])
        ps, us, ts, ds, ugs, tgs = [], [], [], [], [], []
        for p in parts:
            Tp = len(y_map[p])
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
        cat_h = torch.cat([h_map[p] for p in parts], dim=0)
        cat_lpI = np.concatenate([lpi_m[p] for p in parts], axis=0)
        cat_pI = np.concatenate([pi_m[p] for p in parts], axis=0)
        cat_pIV = np.concatenate([piv_m[p] for p in parts], axis=0)
        cat_ell = np.concatenate([ell_m[p] for p in parts], axis=0)
        cat_y = np.concatenate([y_map[p] for p in parts])
        ps = np.concatenate(ps); us = np.concatenate(us); ts = np.concatenate(ts)
        ds = np.concatenate(ds); ugs = np.concatenate(ugs); tgs = np.concatenate(tgs)
        sf_v = np.array([sF_map[p][t, d - 1] for p, t, d in zip(ps, ts, ds)], dtype=np.float32)
        fb = s2d0.build_base_feats(cat_lpI, cat_pI, cat_pIV, ugs, tgs, ds.astype(np.float32) / 8.0, sf_v)["E"]
        deltas, _, _, _ = s2d0.compute_utility_targets(cat_lpI[tgs], cat_ell[ugs], cat_y[tgs])
        return {
            "cat_h": cat_h, "cat_ell": torch.as_tensor(cat_ell.astype(np.float32), device=device),
            "cat_lpI": torch.as_tensor(cat_lpI.astype(np.float32), device=device),
            "cat_y": cat_y, "ps": ps, "ds": ds, "ugs": ugs, "tgs": tgs,
            "fb": fb, "deltas": deltas.astype(np.float32),
        }

    pf_unif = build_pair_table(pf_parts, log_pI, pI, pIV, logL, iid_only=False)
    pf_iid = build_pair_table(pf_parts, log_pI, pI, pIV, logL, iid_only=True)
    rng_pf = np.random.Generator(np.random.PCG64(np.random.SeedSequence([20272, rot, seed])))
    pf_unif_sub = rng_pf.choice(len(pf_unif["ds"]), size=min(20000, len(pf_unif["ds"])), replace=False)

    # Constant alpha selection on policy_fit IID (by NLL)
    best_ca, best_ca_nll = 1.0, float("inf")
    for a in ALPHAS:
        tot_nll = tot_n = 0.0
        for p in pf_parts:
            dl = s2.eval_delay_trace("iid_uniform_0_8", rot, p, meta_map[p]["T"])
            u = s2.newest_arrived_u(dl); has = u >= 0; us = np.maximum(u, 0)
            lp = s2.log_softmax64(log_pI[p] + np.where(has[:, None], a * logL[p][us], 0.0))
            tot_nll += float(-np.sum(lp[np.arange(len(y_map[p])), y_map[p]])); tot_n += len(y_map[p])
        if tot_nll / tot_n < best_ca_nll:
            best_ca_nll = tot_nll / tot_n; best_ca = float(a)

    # Train utility heads for each (OOF_REG, sel_mode)
    # R0 gets BOTH "unif" (repro) and "iid"; R1/R1m/R2/R3 get "iid".
    combos = [("R0", "unif"), ("R0", "iid"), ("R1", "iid"), ("R1m", "iid"), ("R2", "iid"), ("R3", "iid")]
    trained = {}
    bias_corrs = {}
    tr_cache = {}
    for rn in OOF_REGS:
        lpi_tr, pi_tr, piv_tr, ell_tr = {}, {}, {}, {}
        for p in tr_parts:
            lpi = s2.log_softmax64(zI_map[p] / T_I)
            t_v = T_R3_map[p] if rn == "R3" else T_IV
            lpv = s2.log_softmax64(oof_z[rn][p] / t_v)
            lpi_tr[p] = lpi; pi_tr[p] = np.exp(lpi); piv_tr[p] = np.exp(lpv); ell_tr[p] = lpv - lpi
        tr_tab = build_pair_table(tr_parts, lpi_tr, pi_tr, piv_tr, ell_tr, iid_only=False)
        mu = tr_tab["fb"].mean(axis=0); sd = np.where(tr_tab["fb"].std(axis=0) < 1e-6, 1.0, tr_tab["fb"].std(axis=0))
        d_shuf = tr_tab["deltas"].copy()
        rng_sh = np.random.Generator(np.random.PCG64(np.random.SeedSequence([20271, rot, seed])))
        bkt = defaultdict(list)
        for i in range(len(tr_tab["ds"])):
            bkt[(tr_tab["ps"][i], int(tr_tab["ds"][i]))].append(i)
        for idxs in bkt.values():
            if len(idxs) > 1:
                ai = np.asarray(idxs, np.int64); d_shuf[ai] = tr_tab["deltas"][rng_sh.permutation(ai)]
        tr_cache[rn] = (tr_tab, mu.astype(np.float32), sd.astype(np.float32), d_shuf)

    for rn, sm in combos:
        tr_tab, mu, sd, d_shuf = tr_cache[rn]
        pf_tab = pf_unif if sm == "unif" else pf_iid
        pf_idx = pf_unif_sub if sm == "unif" else np.arange(len(pf_iid["ds"]), dtype=np.int64)
        age_idx = [np.flatnonzero(tr_tab["ds"] == d) for d in range(1, 9)]

        def mx(tab, sl):
            xb = torch.as_tensor((tab["fb"][sl] - mu) / sd, dtype=torch.float32, device=device)
            ug = torch.as_tensor(tab["ugs"][sl], device=device); tg = torch.as_tensor(tab["tgs"][sl], device=device)
            hu = tab["cat_h"][ug]; ht = tab["cat_h"][tg]
            return torch.cat([xb, hu, ht, ht - hu, tab["cat_ell"][ug]], dim=-1)

        x_pf = mx(pf_tab, pf_idx)
        pf_y_t = torch.as_tensor(pf_tab["cat_y"][pf_tab["tgs"][pf_idx]], dtype=torch.long, device=device)
        pf_dl_t = torch.as_tensor(pf_tab["deltas"][pf_idx], dtype=torch.float32, device=device)
        pf_lpi_t = pf_tab["cat_lpI"][torch.as_tensor(pf_tab["tgs"][pf_idx], device=device)]
        pf_ell_t = pf_tab["cat_ell"][torch.as_tensor(pf_tab["ugs"][pf_idx], device=device)]

        ck_arms = {}
        for ai_i, arm in enumerate(ARMS):
            torch.manual_seed(seed * 100 + 50 + (5 if arm == "F" else (6 if arm == "G" else 7)))
            net = s2d0.UtilityMLP(414, out_dim=(1 if arm == "H" else 5), hid=64).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
            rr = np.random.Generator(np.random.PCG64(np.random.SeedSequence([50 + (5 if arm == "F" else (6 if arm == "G" else 7)), rot, seed])))
            tgt_arr = d_shuf if arm == "G" else tr_tab["deltas"]
            best_vl, best_sd = float("inf"), None
            for ep in range(1, 21):
                net.train()
                ep_idx = np.concatenate([rr.choice(ai, size=5000, replace=(len(ai) < 5000)) for ai in age_idx])
                rr.shuffle(ep_idx)
                for a in range(0, len(ep_idx), 1024):
                    sl = ep_idx[a:a + 1024]
                    xb = mx(tr_tab, sl)
                    if arm == "H":
                        gh = torch.sigmoid(net(xb)).squeeze(-1)[:, None]
                        ug = torch.as_tensor(tr_tab["ugs"][sl], device=device)
                        tg = torch.as_tensor(tr_tab["tgs"][sl], device=device)
                        yt = torch.as_tensor(tr_tab["cat_y"][tr_tab["tgs"][sl]], dtype=torch.long, device=device)
                        loss = F.cross_entropy(tr_tab["cat_lpI"][tg] + gh * tr_tab["cat_ell"][ug], yt)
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
            ck_arms[arm] = net
            if arm == "F":
                # policy_fit IID-only per-alpha mean bias correction (alpha=0 gain stays 0)
                with torch.no_grad():
                    x_iid = mx(pf_iid, np.arange(len(pf_iid["ds"]), dtype=np.int64))
                    pr = net(x_iid).cpu().numpy().astype(np.float64)
                bias_corrs[(rn, sm)] = (pf_iid["deltas"].astype(np.float64).mean(axis=0) - pr.mean(axis=0))
        trained[(rn, sm)] = (ck_arms, mu, sd)

    # Evaluate primary fixed4 + all 7 regimes
    metrics = {}
    util_cal = {}
    h_gate_hist_f4 = []
    for reg in s2.REGIMES:
        metrics[reg] = {}; util_cal[reg] = {}
        for p in ev_parts:
            dl = s2.eval_delay_trace(reg, rot, p, meta_map[p]["T"])
            u = s2.newest_arrived_u(dl); has = u >= 0; us = np.maximum(u, 0)
            d = np.where(has, np.arange(len(dl)) - u, 0).astype(np.int64)
            lpi_t = log_pI[p]; pi_t = pI[p]; ll_u = np.where(has[:, None], logL[p][us], 0.0)
            y = y_map[p]; meta = meta_map[p]
            imu_nll = float(-np.mean(lpi_t[np.arange(len(y)), y]))
            d0 = np.flatnonzero(has & (d == 0)); vt = np.flatnonzero(has & (d > 0))
            md = {}
            # References & fixed alphas
            md["S2B1_A_imu"] = s2b2.score_full(pi_t, 0.0, y, meta)
            md["S2B1_E_age"] = s2b2.score_full(np.exp(s2.log_softmax64(lpi_t + np.where(has, np.exp(-lam_e * d), 0.0)[:, None] * ll_u)), 0.0, y, meta)
            lpF_ref = lpi_t.copy()
            if d0.size: lpF_ref[d0] = s2.log_softmax64(lpi_t[d0] + ll_u[d0])
            if vt.size: lpF_ref[vt] = s2.log_softmax64(lpi_t[vt] + sF_map[p][vt, np.minimum(d[vt], 8) - 1].astype(np.float64)[:, None] * ll_u[vt])
            md["S2B1_F_surv"] = s2b2.score_full(np.exp(lpF_ref), 0.0, y, meta)
            lpH_ref, _ = s2.infer_ecep_seq(m_H, h_map[p], u, lpi_t, logL[p], pi_t, device)
            md["S2B1_H_ecep"] = s2b2.score_full(np.exp(lpH_ref), 0.0, y, meta)
            for a in ALPHAS:
                lp_a = s2.log_softmax64(lpi_t + np.where(has[:, None], a * ll_u, 0.0))
                md[f"fixed_alpha_{a}"] = s2b2.score_full(np.exp(lp_a), 0.0, y, meta)
            md["pf_const_alpha"] = md[f"fixed_alpha_{best_ca}"]
            # Oracle I
            lp_I = lpi_t.copy()
            if d0.size: lp_I[d0] = s2.log_softmax64(lpi_t[d0] + ll_u[d0])
            if vt.size:
                _, _, bi, _ = s2d0.compute_utility_targets(lpi_t[vt], ll_u[vt], y[vt])
                lp_I[vt] = s2.log_softmax64(lpi_t[vt] + ALPHAS[bi][:, None] * ll_u[vt])
            md["oracle_I"] = s2b2.score_full(np.exp(lp_I), 0.0, y, meta)
            # Repair combos
            uc = {}
            if vt.size:
                dn = np.minimum(d[vt], 8).astype(np.float32) / 8.0
                sf_v = sF_map[p][vt, np.minimum(d[vt], 8) - 1].astype(np.float32)
                fb_ev = s2d0.build_base_feats(lpi_t, pi_t, pIV[p], u[vt], vt, dn, sf_v)["E"]
                hu = h_map[p][torch.as_tensor(u[vt], device=device)]
                ht = h_map[p][torch.as_tensor(vt, device=device)]
                eu = torch.as_tensor(logL[p][u[vt]].astype(np.float32), device=device)
                dl_true, _, _, _ = s2d0.compute_utility_targets(lpi_t[vt], ll_u[vt], y[vt])
                y_pos = (dl_true[:, -1] > 0).astype(np.int64)
            for rn, sm in combos:
                ck_arms, mu, sd = trained[(rn, sm)]
                bc = bias_corrs[(rn, sm)]
                with torch.no_grad():
                    if vt.size:
                        xb = torch.cat([torch.as_tensor((fb_ev - mu) / sd, dtype=torch.float32, device=device), hu, ht, ht - hu, eu], dim=-1)
                for arm in ("F", "F_biascal", "G", "H"):
                    lp_o = lpi_t.copy()
                    if d0.size: lp_o[d0] = s2.log_softmax64(lpi_t[d0] + ll_u[d0])
                    if vt.size:
                        with torch.no_grad():
                            if arm == "H":
                                gh = torch.sigmoid(ck_arms["H"](xb)).squeeze(-1).cpu().numpy().astype(np.float64)
                                lp_o[vt] = s2.log_softmax64(lpi_t[vt] + gh[:, None] * ll_u[vt])
                                if reg == "fixed4" and rn == "R3":
                                    h_gate_hist_f4.append(np.histogram(gh, bins=np.linspace(0, 1, 11))[0].tolist())
                                auc, ap = s2d0._binary_auc_ap(y_pos, gh)
                                uc[f"{rn}_{sm}_H"] = {"mean_gate": float(np.mean(gh)), "util_auroc": auc, "util_auprc": ap}
                            else:
                                net_a = ck_arms["F" if arm == "F_biascal" else arm]
                                pnz = net_a(xb).cpu().numpy().astype(np.float64)
                                if arm == "F_biascal":
                                    pnz = pnz + bc[None, :]
                                al, _ = s2d0.select_alpha_from_gains(pnz)
                                lp_o[vt] = s2.log_softmax64(lpi_t[vt] + al[:, None] * ll_u[vt])
                                auc, ap = s2d0._binary_auc_ap(y_pos, pnz[:, -1])
                                uc[f"{rn}_{sm}_{arm}"] = {
                                    "mean_alpha": float(np.mean(al)),
                                    "bias_d1": float(np.mean(pnz[:, -1]) - np.mean(dl_true[:, -1])),
                                    "rmse_d1": float(np.sqrt(np.mean((pnz[:, -1] - dl_true[:, -1]) ** 2))),
                                    "util_auroc": auc, "util_auprc": ap,
                                    "frac_alpha0": float(np.mean(al == 0.0)),
                                }
                    sc = s2b2.score_full(np.exp(lp_o), 0.0, y, meta)
                    sc["nll_gain_vs_imu"] = float(imu_nll - sc["nll"])
                    md[f"{rn}_{sm}_{arm}"] = sc
                    # Save seed42 replay for verifier (fixed4)
                    if seed == 42 and reg == "fixed4" and rn == "R3" and sm == "iid" and arm in ("F", "F_biascal", "G", "H"):
                        np.savez_compressed(
                            os.path.join(REPLAY_OUT, f"rot{rot}_{p}_{arm}.npz"),
                            y=y, delays=dl, u_idx=u, lp_out=lp_o.astype(np.float32),
                        )
            metrics[reg][p] = md; util_cal[reg][p] = uc

    # Save seed42 R3_iid heads + scalers privately for zero-import verifier
    if seed == 42:
        ck_arms, mu, sd = trained[("R3", "iid")]
        torch.save({
            "rot": rot, "seed": seed, "mu": mu, "sd": sd, "bias_corr": bias_corrs[("R3", "iid")],
            "F": {k: v.detach().cpu() for k, v in ck_arms["F"].state_dict().items()},
            "G": {k: v.detach().cpu() for k, v in ck_arms["G"].state_dict().items()},
            "H": {k: v.detach().cpu() for k, v in ck_arms["H"].state_dict().items()},
        }, os.path.join(CKPT_OUT, f"rot{rot}_seed42_R3_iid.pt"))

    rec = {
        "rot": rot, "seed": seed, "elapsed_sec": time.perf_counter() - t0,
        "pf_const_alpha": best_ca, "oof_meta": oof_meta, "diag_splits": diag_splits,
        "h_gate_hist_R3_f4": h_gate_hist_f4,
        "metrics": metrics, "util_cal": util_cal,
    }
    tmp_j = out_json + ".tmp"
    with open(tmp_j, "w") as f:
        json.dump(rec, f)
    os.replace(tmp_j, out_json)
    print(f"  DONE rot={rot} seed={seed} elapsed={rec['elapsed_sec']:.1f}s R2_eps={oof_meta['best_ep_R2']} ca={best_ca}", flush=True)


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
    print(f"[PB-S2D0-R shard {args.shard}/{args.num_shards}] {len(mine)} configs on {device}", flush=True)
    for r, s in mine:
        run_config(r, s, ann_db, device)


if __name__ == "__main__":
    main()
