#!/usr/bin/env python3
"""PB-S2D0-R3V Worker — Full Checkpoint Replay/Regeneration, Repaired Controls & Matched Op-Point Audit.

- For seed 42 (4 rotations): REPLAYS saved pbs2d0r3/checkpoints/rot{r}_seed42_heads.pt directly!
- For seeds 1027/3407/67/666: deterministically REGENERATES using frozen R3 settings, saves
  heads privately under pbs2d0r3v/checkpoints/, and verifies exact parity vs pbs2d0r3/eval/*.json.
- Fixes pf_const_alpha selection to enforce alpha=1.0 at d=0 (identical to deployment).
- Runs matched operating-point audit (op_5pct, op_10pct, and FP budgets [10,20,30,40,50,75,100])
  for both causal EMA and bounded-survival memory on policy_fit IID across all 7 audit arms:
  H, D, H_noTime, H_conf, S2B1_F_surv, S2B1_H_ecep, pf_const_alpha_fixed.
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
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
PB = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(PB, "pbs2b1"))
sys.path.insert(0, os.path.join(PB, "pbs2b2"))
sys.path.insert(0, os.path.join(PB, "pbs2d0"))
sys.path.insert(0, os.path.join(PB, "pbs2d0r2"))
sys.path.insert(0, os.path.join(PB, "pbs2d0r3"))
import pbs2b1_run as s2  # noqa: E402
import pbs2b2_run as s2b2  # noqa: E402
import pbs2d0_run as s2d0  # noqa: E402
import pbs2d0r2_run as r2  # noqa: E402
import pbs2d0r3_run as r3  # noqa: E402

PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
R3_CKPT = os.path.join(PRIV, "pbs2d0r3", "checkpoints")
R3_EVAL = os.path.join(PRIV, "pbs2d0r3", "eval")
R3_REPLAY = os.path.join(PRIV, "pbs2d0r3", "replay")
PRIV_OUT = os.path.join(PRIV, "pbs2d0r3v")
EVAL_OUT = os.path.join(PRIV_OUT, "eval")
CKPT_OUT = os.path.join(PRIV_OUT, "checkpoints")
for _d in (PRIV_OUT, EVAL_OUT, CKPT_OUT):
    os.makedirs(_d, exist_ok=True)

ALPHAS = s2d0.ALPHAS
R3_ARMS = r3.ARMS
AUDIT_ARMS = ["H", "D", "H_noTime", "H_conf", "S2B1_F_surv", "S2B1_H_ecep", "pf_const_alpha_fixed"]
EMA_GAMMAS = [0.1, 0.25, 0.5, 0.75, 1.0]
BM_LS = [4, 8]
BM_LAMS = [0.0, 0.1, 0.3]
BM_BETAS = [1, 4, 16]
BG_GRID = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
FP_BUDGETS = [10.0, 20.0, 30.0, 40.0, 50.0, 75.0, 100.0]


def _pick_key_f1(r):
    return (-r["macro_f1_19"], -r["mean_early03_acc"], r["false_changes_per_1k_stable"], abs(r["b"]), repr(tuple(r["params"])), r["b"])


def _pick_key_early(r):
    return (-r["mean_early03_acc"], -r["macro_f1_19"], r["false_changes_per_1k_stable"], abs(r["b"]), repr(tuple(r["params"])), r["b"])


def audit_temporal_grid(pf_probs: dict, pf_sF: dict, pf_parts: list[str], y_map: dict, meta_map: dict, smoother: str):
    """Build full policy_fit IID grid per audit arm and select sel_f1, op_5pct, op_10pct, and FP budgets."""
    all_rows = {}
    for arm in AUDIT_ARMS:
        rows = []
        if smoother == "ema":
            for g in EMA_GAMMAS:
                mm = {p: s2b2.fixed_ema(pf_probs[arm][p], g) for p in pf_parts}
                for b in BG_GRID:
                    rows.append({"params": [g], "b": float(b), **s2b2.score_pf_candidate(mm, b, pf_parts, y_map, meta_map)})
        else:
            for L in BM_LS:
                for lm in BM_LAMS:
                    for bt in BM_BETAS:
                        mm = {p: s2b2.bounded_memory(pf_probs[arm][p], pf_sF[p], L, lm, bt) for p in pf_parts}
                        for b in BG_GRID:
                            rows.append({"params": [L, lm, bt], "b": float(b), **s2b2.score_pf_candidate(mm, b, pf_parts, y_map, meta_map)})
        all_rows[arm] = rows

    ref_op = min(all_rows["S2B1_F_surv"], key=_pick_key_f1)
    ref_fp = ref_op["false_changes_per_1k_stable"]
    ref_f1 = ref_op["macro_f1_19"]
    ref_pbg = ref_op["bg2fg_pre_false_rate"]
    ref_pfg = ref_op["fg2bg_pre_false_rate"]

    sels = {}
    for arm in AUDIT_ARMS:
        rows = all_rows[arm]
        d = {"sel_f1": {"feasible": True, **min(rows, key=_pick_key_f1)}}
        for tag, fp_tol, f1_m in (("op_5pct", 0.05, 0.005), ("op_10pct", 0.10, 0.010)):
            feas = [
                r for r in rows
                if abs(r["false_changes_per_1k_stable"] - ref_fp) <= fp_tol * ref_fp
                and r["macro_f1_19"] >= ref_f1 - f1_m
                and r["bg2fg_pre_false_rate"] <= ref_pbg + 0.02
                and r["fg2bg_pre_false_rate"] <= ref_pfg + 0.02
            ]
            d[tag] = {"feasible": True, "n_feas": len(feas), **min(feas, key=_pick_key_early)} if feas else {"feasible": False, "n_feas": 0, "params": None, "b": None}
        for bud in FP_BUDGETS:
            feas = [r for r in rows if r["false_changes_per_1k_stable"] <= bud]
            d[f"fp_b{int(bud)}"] = {"feasible": True, "n_feas": len(feas), **min(feas, key=_pick_key_f1)} if feas else {"feasible": False, "n_feas": 0, "params": None, "b": None}
        sels[arm] = d

    return sels, {
        "ref_arm": "S2B1_F_surv", "ref_params": ref_op["params"], "ref_b": ref_op["b"],
        "ref_fp1k": ref_fp, "ref_f1": ref_f1, "ref_pbg": ref_pbg, "ref_pfg": ref_pfg,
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
    r3_prev = json.load(open(os.path.join(R3_EVAL, f"rot{rot}_seed{seed}.json")))

    raw_i = {p: r2._load_raw(p, "i") for p in tr_parts}
    raw_v = {p: r2._load_raw(p, "v") for p in tr_parts}
    m_imu = s2.FrozenIMU().to(device)
    m_imu.load_state_dict(torch.load(os.path.join(s2.IMU_CKPT, f"method1_rotation{rot}_seed{seed}.pt"), map_location="cpu", weights_only=False)["state_dict"])
    m_imu.eval()
    f_src, m_F, m_H, T_I, T_IV, w_c, lam_e = s2d0.load_s2b1_ckpt(rot, seed, device)

    h_full, zI_full, v_full, zIV_full, y_map, meta_map = {}, {}, {}, {}, {}, {}
    lpi_pf, pi_pf, piv_pf, ell_pf = {}, {}, {}, {}
    with torch.no_grad():
        for p in tr_parts + pf_parts + ev_parts:
            xi = torch.as_tensor(np.asarray(np.load(os.path.join(s2.STD_DIR, f"rotation{rot}", f"{p}_inertial.npy")), np.float32), device=device)
            xv = torch.as_tensor(np.asarray(np.load(os.path.join(s2.STD_DIR, f"rotation{rot}", f"{p}_visual.npy")), np.float32), device=device)
            h, zI = m_imu.extract(xi)
            h_full[p] = h.detach(); zI_full[p] = zI.detach().cpu().numpy().astype(np.float64); v_full[p] = xv
            zIV_full[p] = f_src(h, xv).cpu().numpy().astype(np.float64)
            y = s2.load_labels_raw(ann_db, p, int(xi.shape[0]))
            y_map[p] = y; meta_map[p] = s2.prep_meta(y)
            if p in pf_parts + ev_parts:
                a = s2.log_softmax64(zI_full[p] / T_I); b = s2.log_softmax64(zIV_full[p] / T_IV)
                lpi_pf[p] = a; pi_pf[p] = np.exp(a); piv_pf[p] = np.exp(b); ell_pf[p] = b - a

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

    # Replay saved R3 heads (seed42) OR deterministically regenerate (1027/3407/67/666)
    cpath = os.path.join(R3_CKPT, f"rot{rot}_seed{seed}_heads.pt")
    if os.path.exists(cpath):
        ck = torch.load(cpath, map_location="cpu", weights_only=False)
        models = {}
        for arm, info in ck["arms"].items():
            net = s2d0.UtilityMLP(info["in_d"], out_dim=(5 if info["is_mse"] else 1), hid=info["hid"]).to(device)
            net.load_state_dict(info["sd"]); net.eval()
            models[arm] = (net, info["sk"], info["is_mse"])
        scalers = ck["scalers"]
        head_src = "replay_saved_r3_ckpt"
    else:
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
        h_sym, zI_sym, zIV_sym, sF_sym, TI_sym, TIV_sym, _, _ = r3.load_or_train_sym_oof(
            rot, seed, raw_i, raw_v, y_map, tr_parts, device
        )
        def mk_p(parts, zI_m, zIV_m, ti_m, tiv_m):
            lpi, pi, piv, ell = {}, {}, {}, {}
            for p in parts:
                ti = ti_m[p] if isinstance(ti_m, dict) else ti_m
                tiv = tiv_m[p] if isinstance(tiv_m, dict) else tiv_m
                a = s2.log_softmax64(zI_m[p] / ti); b = s2.log_softmax64(zIV_m[p] / tiv)
                lpi[p] = a; pi[p] = np.exp(a); piv[p] = np.exp(b); ell[p] = b - a
            return lpi, pi, piv, ell
        lpi_A, pi_A, piv_A, ell_A = mk_p(tr_parts, zI_full, zIV_R1, T_I, T_IV)
        lpi_B, pi_B, piv_B, ell_B = mk_p(tr_parts, zI_full, zIV_full, T_I, T_IV)
        lpi_C, pi_C, piv_C, ell_C = mk_p(tr_parts, zI_sym, zIV_sym, TI_sym, TIV_sym)
        tab_A = r2._build_pair_table(tr_parts, h_full, lpi_A, pi_A, piv_A, ell_A, sF_full, y_map, rot, iid_only=False)
        tab_B = r2._build_pair_table(tr_parts, h_full, lpi_B, pi_B, piv_B, ell_B, sF_full, y_map, rot, iid_only=False)
        tab_C = r2._build_pair_table(tr_parts, h_sym, lpi_C, pi_C, piv_C, ell_C, sF_sym, y_map, rot, iid_only=False)
        tab_pf = r2._build_pair_table(pf_parts, h_full, lpi_pf, pi_pf, piv_pf, ell_pf, sF_full, y_map, rot, iid_only=True)
        scalers = {}
        for k, tab in (("A", tab_A), ("B", tab_B), ("C", tab_C)):
            mu = tab["fb"].mean(axis=0); sd = np.where(tab["fb"].std(axis=0) < 1e-6, 1.0, tab["fb"].std(axis=0))
            scalers[k] = (mu.astype(np.float32), sd.astype(np.float32))
        y_shuf_C = tab_C["cat_y"][tab_C["tgs"]].copy()
        rng_sh = np.random.Generator(np.random.PCG64(np.random.SeedSequence([20275, rot, seed])))
        bkt = defaultdict(list)
        for i in range(len(tab_C["ds"])): bkt[(tab_C["ps"][i], int(tab_C["ds"][i]))].append(i)
        for idxs in bkt.values():
            if len(idxs) > 1:
                ai = np.asarray(idxs, np.int64); y_shuf_C[ai] = y_shuf_C[rng_sh.permutation(ai)]
        arm_cfg = {
            "H": ("C", tab_C, 87, 64, False, False), "D": ("C", tab_C, 87, 64, True, False),
            "H_asym": ("A", tab_A, 87, 64, False, False), "H_in": ("B", tab_B, 87, 64, False, False),
            "H_hidden": ("C", tab_C, 414, 64, False, False), "H_hidden_cap": ("C", tab_C, 414, 22, False, False),
            "H_noS": ("C", tab_C, 86, 64, False, False), "H_noAge": ("C", tab_C, 86, 64, False, False),
            "H_noTime": ("C", tab_C, 85, 64, False, False), "H_conf": ("C", tab_C, 9, 64, False, False),
            "H_shuffle": ("C", tab_C, 87, 64, False, True),
        }
        def bx(tab, sl, sk, arm):
            mu, sd = scalers[sk]
            fb_E = torch.as_tensor((tab["fb"][sl] - mu) / sd, dtype=torch.float32, device=device)
            ug = torch.as_tensor(tab["ugs"][sl], device=device); tg = torch.as_tensor(tab["tgs"][sl], device=device)
            eu = torch.as_tensor(tab["cat_ell"][tab["ugs"][sl]], device=device)
            ex87 = torch.as_tensor(np.concatenate([tab["cat_pI"][tab["tgs"][sl]], tab["cat_pI"][tab["ugs"][sl]],
                                                   tab["cat_pIV"][tab["ugs"][sl]], tab["cat_ell"][tab["ugs"][sl]]], axis=1),
                                   dtype=torch.float32, device=device)
            return r3.slice_arm_x(fb_E, tab["cat_h"][ug], tab["cat_h"][tg], eu, ex87, arm)
        pf_idx = np.arange(len(tab_pf["ds"]), dtype=np.int64)
        pf_y_t = torch.as_tensor(tab_pf["cat_y"][tab_pf["tgs"]], dtype=torch.long, device=device)
        pf_dl_t = torch.as_tensor(tab_pf["deltas"], dtype=torch.float32, device=device)
        pf_lpi_t = torch.as_tensor(tab_pf["cat_lpI"][tab_pf["tgs"]], dtype=torch.float32, device=device)
        pf_ell_t = torch.as_tensor(tab_pf["cat_ell"][tab_pf["ugs"]], dtype=torch.float32, device=device)
        models = {}; saved_sds = {}
        for arm in R3_ARMS:
            sk, tr_tab, in_d, hid, is_mse, is_shuf = arm_cfg[arm]
            torch.manual_seed(seed * 100 + 200)
            net = s2d0.UtilityMLP(in_d, out_dim=(5 if is_mse else 1), hid=hid).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
            rr = np.random.Generator(np.random.PCG64(np.random.SeedSequence([200, rot, seed])))
            age_idx = [np.flatnonzero(tr_tab["ds"] == d) for d in range(1, 9)]
            x_pf = bx(tab_pf, pf_idx, sk, arm)
            bl, bsd = float("inf"), None
            for ep in range(20):
                net.train()
                ei = np.concatenate([rr.choice(a_, size=5000, replace=(len(a_) < 5000)) for a_ in age_idx]); rr.shuffle(ei)
                for a in range(0, len(ei), 1024):
                    sl = ei[a:a + 1024]; xb = bx(tr_tab, sl, sk, arm)
                    if is_mse:
                        loss = F.mse_loss(net(xb), torch.as_tensor(tr_tab["deltas"][sl], device=device))
                    else:
                        gh = torch.sigmoid(net(xb)).squeeze(-1)[:, None]
                        lpi_b = torch.as_tensor(tr_tab["cat_lpI"][tr_tab["tgs"][sl]], device=device)
                        ell_b = torch.as_tensor(tr_tab["cat_ell"][tr_tab["ugs"][sl]], device=device)
                        yt_b = torch.as_tensor(y_shuf_C[sl] if is_shuf else tr_tab["cat_y"][tr_tab["tgs"][sl]], dtype=torch.long, device=device)
                        loss = F.cross_entropy(lpi_b + gh * ell_b, yt_b)
                    opt.zero_grad(); loss.backward(); opt.step()
                net.eval()
                with torch.no_grad():
                    vl = float(F.mse_loss(net(x_pf), pf_dl_t).item()) if is_mse else float(F.cross_entropy(pf_lpi_t + torch.sigmoid(net(x_pf)).squeeze(-1)[:, None] * pf_ell_t, pf_y_t).item())
                if vl < bl: bl = vl; bsd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            net.load_state_dict({k: v.to(device) for k, v in bsd.items()}); net.eval()
            models[arm] = (net, sk, is_mse)
            saved_sds[arm] = {"in_d": in_d, "hid": hid, "sk": sk, "is_mse": is_mse, "sd": bsd}
        torch.save({"rot": rot, "seed": seed, "scalers": scalers, "arms": saved_sds},
                   os.path.join(CKPT_OUT, f"rot{rot}_seed{seed}_heads.pt"))
        head_src = "regenerated_frozen_r3"

    # FIXED pf_const_alpha selection: enforce alpha=1.0 at d=0 (identical to deployment!)
    best_ca_fixed, best_ca_nll = 1.0, float("inf")
    for a in ALPHAS:
        tn = tc = 0.0
        for p in pf_parts:
            dl = s2.eval_delay_trace("iid_uniform_0_8", rot, p, meta_map[p]["T"])
            u = s2.newest_arrived_u(dl); has = u >= 0; us = np.maximum(u, 0)
            d = np.where(has, np.arange(len(dl)) - u, 0)
            w = np.where(~has, 0.0, np.where(d == 0, 1.0, a))[:, None]
            lp = s2.log_softmax64(lpi_pf[p] + w * ell_pf[p][us])
            tn += float(-np.sum(lp[np.arange(len(y_map[p])), y_map[p]])); tc += len(y_map[p])
        if tn / tc < best_ca_nll: best_ca_nll = tn / tc; best_ca_fixed = float(a)

    def infer_seq(p, dl):
        T = len(dl); u = s2.newest_arrived_u(dl); has = u >= 0; us = np.maximum(u, 0)
        d = np.where(has, np.arange(T) - u, 0).astype(np.int64)
        lpi_t = lpi_pf[p]; pi_t = pi_pf[p]; ll_u = np.where(has[:, None], ell_pf[p][us], 0.0)
        d0 = np.flatnonzero(has & (d == 0)); vt = np.flatnonzero(has & (d > 0))
        outs = {}
        # References
        lpF_r = lpi_t.copy()
        if d0.size: lpF_r[d0] = s2.log_softmax64(lpi_t[d0] + ll_u[d0])
        if vt.size: lpF_r[vt] = s2.log_softmax64(lpi_t[vt] + sF_full[p][vt, np.minimum(d[vt], 8) - 1].astype(np.float64)[:, None] * ll_u[vt])
        outs["S2B1_F_surv"] = lpF_r
        outs["S2B1_H_ecep"], _ = s2.infer_ecep_seq(m_H, h_full[p], u, lpi_t, ell_pf[p], pi_t, device)
        lpc = lpi_t.copy()
        if d0.size: lpc[d0] = s2.log_softmax64(lpi_t[d0] + ll_u[d0])
        if vt.size: lpc[vt] = s2.log_softmax64(lpi_t[vt] + best_ca_fixed * ll_u[vt])
        outs["pf_const_alpha_fixed"] = lpc
        if vt.size:
            dn = np.minimum(d[vt], 8).astype(np.float32) / 8.0
            sf_v = sF_full[p][vt, np.minimum(d[vt], 8) - 1].astype(np.float32)
            fb_raw = s2d0.build_base_feats(lpi_t, pi_t, piv_pf[p], u[vt], vt, dn, sf_v)["E"]
            hu = h_full[p][torch.as_tensor(u[vt], device=device)]
            ht = h_full[p][torch.as_tensor(vt, device=device)]
            eu = torch.as_tensor(ell_pf[p][u[vt]].astype(np.float32), device=device)
            ex87 = torch.as_tensor(np.concatenate([pi_t[vt], pi_t[u[vt]], piv_pf[p][u[vt]], ell_pf[p][u[vt]]], axis=1).astype(np.float32), device=device)
        for arm in R3_ARMS:
            net, sk, is_mse = models[arm]
            mu, sd = scalers[sk]
            lpa = lpi_t.copy()
            if d0.size: lpa[d0] = s2.log_softmax64(lpi_t[d0] + ll_u[d0])
            if vt.size:
                with torch.no_grad():
                    fb_s = torch.as_tensor((fb_raw - mu) / sd, dtype=torch.float32, device=device)
                    pr = net(r3.slice_arm_x(fb_s, hu, ht, eu, ex87, arm)).cpu().numpy().astype(np.float64)
                al = s2d0.select_alpha_from_gains(pr)[0] if is_mse else (1.0 / (1.0 + np.exp(-pr.squeeze(-1))))
                lpa[vt] = s2.log_softmax64(lpi_t[vt] + al[:, None] * ll_u[vt])
            outs[arm] = lpa
        return outs

    # Verify parity against ALL 11 original R3 arms across ALL 7 regimes & ALL eval participants!
    max_r3_f1_diff = 0.0
    max_r3_nll_diff = 0.0
    pf_outs = {p: infer_seq(p, s2.eval_delay_trace("iid_uniform_0_8", rot, p, meta_map[p]["T"])) for p in pf_parts}
    pf_probs = {arm: {p: np.exp(pf_outs[p][arm]) for p in pf_parts} for arm in AUDIT_ARMS}
    pf_sF64 = {p: sF_full[p].astype(np.float64) for p in pf_parts}

    ema_sels, ema_ref = audit_temporal_grid(pf_probs, pf_sF64, pf_parts, y_map, meta_map, "ema")
    bm_sels, bm_ref = audit_temporal_grid(pf_probs, pf_sF64, pf_parts, y_map, meta_map, "bm_surv")

    ops_keys = ["sel_f1", "op_5pct", "op_10pct"] + [f"fp_b{int(b)}" for b in FP_BUDGETS]
    metrics_ema = {}; metrics_bm = {}
    for reg in s2.REGIMES:
        metrics_ema[reg] = {}; metrics_bm[reg] = {}
        for p in ev_parts:
            outs = infer_seq(p, s2.eval_delay_trace(reg, rot, p, meta_map[p]["T"]))
            y = y_map[p]; meta = meta_map[p]
            # Exact parity check against pbs2d0r3/eval/*.json for ALL 11 arms
            for arm in R3_ARMS:
                sc = s2b2.score_full(np.exp(outs[arm]), 0.0, y, meta)
                pr = r3_prev["metrics"][reg][p][arm]
                max_r3_f1_diff = max(max_r3_f1_diff, abs(sc["macro_f1_19"] - pr["macro_f1_19"]))
                max_r3_nll_diff = max(max_r3_nll_diff, abs(sc["nll"] - pr["nll"]))
            me = {}; mb = {}
            for arm in AUDIT_ARMS:
                pr_a = np.exp(outs[arm])
                for ok in ops_keys:
                    ee = ema_sels[arm][ok]
                    me[f"{arm}__{ok}"] = None if not ee["feasible"] else s2b2.score_full(s2b2.fixed_ema(pr_a, float(ee["params"][0])), float(ee["b"]), y, meta)
                    eb = bm_sels[arm][ok]
                    mb[f"{arm}__{ok}"] = None if not eb["feasible"] else s2b2.score_full(s2b2.bounded_memory(pr_a, sF_full[p].astype(np.float64), int(eb["params"][0]), float(eb["params"][1]), int(eb["params"][2])), float(eb["b"]), y, meta)
            metrics_ema[reg][p] = me; metrics_bm[reg][p] = mb

    rec = {
        "rot": rot, "seed": seed, "head_src": head_src,
        "elapsed_sec": time.perf_counter() - t0,
        "max_r3_f1_diff": max_r3_f1_diff, "max_r3_nll_diff": max_r3_nll_diff,
        "pf_const_alpha_old": r3_prev["pf_const_alpha"],
        "pf_const_alpha_fixed": best_ca_fixed,
        "ema_ref": ema_ref, "bm_ref": bm_ref,
        "ema_sels": ema_sels, "bm_sels": bm_sels,
        "metrics_ema": metrics_ema, "metrics_bm": metrics_bm,
    }
    tmp_j = out_json + ".tmp"
    with open(tmp_j, "w") as f:
        json.dump(rec, f)
    os.replace(tmp_j, out_json)
    print(f"  DONE rot={rot} seed={seed} src={head_src} elapsed={rec['elapsed_sec']:.1f}s r3_f1_d={max_r3_f1_diff:.2e} ca={r3_prev['pf_const_alpha']}->{best_ca_fixed}", flush=True)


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
    print(f"[PB-S2D0-R3V shard {args.shard}/{args.num_shards}] {len(mine)} configs on {device}", flush=True)
    for r, s in mine:
        run_config(r, s, ann_db, device)


if __name__ == "__main__":
    main()
