#!/usr/bin/env python3
"""PB-S2D0-R3 Worker — Matched Mechanism Identification & Temporal Evaluation.

Reuses saved symmetric fold experts for seed 42 (pbs2d0r2/checkpoints/rot{r}_seed42_sym.pt)
and deterministically reconstructs symmetric fold experts for seeds 1027/3407/67/666.
Trains 11 matched arms (H primary, D comparator, H_asym, H_in, H_hidden, H_hidden_cap,
H_noS, H_noAge, H_noTime, H_conf, H_shuffle), evaluates all 7 delay regimes (raw +
causal EMA + S2B2 bounded-survival memory on policy_fit IID selections), and computes
stratified beneficial-correction / harmful-override tables.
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
sys.path.insert(0, os.path.join(PB, "pbs2d0r2"))
import pbs2b1_run as s2  # noqa: E402
import pbs2b2_run as s2b2  # noqa: E402
import pbs2d0_run as s2d0  # noqa: E402
import pbs2d0r2_run as r2  # noqa: E402

PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
R2_CKPT = os.path.join(PRIV, "pbs2d0r2", "checkpoints")
PRIV_OUT = os.path.join(PRIV, "pbs2d0r3")
EVAL_OUT = os.path.join(PRIV_OUT, "eval")
CKPT_OUT = os.path.join(PRIV_OUT, "checkpoints")
REPLAY_OUT = os.path.join(PRIV_OUT, "replay")
for _d in (PRIV_OUT, EVAL_OUT, CKPT_OUT, REPLAY_OUT):
    os.makedirs(_d, exist_ok=True)

ALPHAS = s2d0.ALPHAS
ARMS = ["H", "D", "H_asym", "H_in", "H_hidden", "H_hidden_cap", "H_noS", "H_noAge", "H_noTime", "H_conf", "H_shuffle"]
TEMPORAL_ARMS = ["H", "D", "H_asym", "H_in", "H_noTime", "S2B1_F_surv", "pf_const_alpha"]
EMA_GAMMAS = [0.1, 0.25, 0.5, 0.75, 1.0]
BM_LS = [4, 8]
BM_LAMS = [0.0, 0.1, 0.3]
BM_BETAS = [1, 4, 16]
BG_GRID = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
EPS = 1e-15


def count_params(m: nn.Module) -> int:
    return int(sum(p.numel() for p in m.parameters()))


def load_or_train_sym_oof(rot: int, seed: int, raw_i, raw_v, y_map, tr_parts, device):
    """Reuse saved seed42 symmetric fold experts when available; else reconstruct deterministically."""
    cpath = os.path.join(R2_CKPT, f"rot{rot}_seed{seed}_sym.pt")
    if os.path.exists(cpath):
        ck = torch.load(cpath, map_location="cpu", weights_only=False)
        h_oof, zI_oof, zIV_oof, sF_oof, TI_oof, TIV_oof = {}, {}, {}, {}, {}, {}
        prov = []
        for fc in ck["fold_ckpts"]:
            val_p = fc["val_p"]
            mu_i, sd_i, mu_v, sd_v = fc["mu_i"], fc["sd_i"], fc["mu_v"], fc["sd_v"]
            im = s2.FrozenIMU().to(device); im.load_state_dict(fc["imu"]); im.eval()
            fs = s2.SourceFusionHead().to(device); fs.load_state_dict(fc["f_src"]); fs.eval()
            mf = s2.SurvivalGate().to(device); mf.load_state_dict(fc["m_F"]); mf.eval()
            with torch.no_grad():
                for p in val_p:
                    xi = torch.as_tensor(r2.apply_norm(raw_i[p], mu_i, sd_i), device=device)
                    xv = torch.as_tensor(r2.apply_norm(raw_v[p], mu_v, sd_v), device=device)
                    hp, zip_ = im.extract(xi)
                    h_oof[p] = hp.detach()
                    zI_oof[p] = zip_.cpu().numpy().astype(np.float64)
                    zIV_oof[p] = fs(hp, xv).cpu().numpy().astype(np.float64)
                    TI_oof[p] = float(fc["T_I_fold"]); TIV_oof[p] = float(fc["T_IV_fold"])
                    Tp = len(y_map[p]); sf = np.zeros((Tp, 8), dtype=np.float32)
                    for d in range(1, min(8, Tp - 1) + 1):
                        ts = np.arange(d, Tp, dtype=np.int64); us = ts - d
                        sf[ts, d - 1] = torch.sigmoid(mf(hp[torch.as_tensor(us, device=device)],
                                                         hp[torch.as_tensor(ts, device=device)],
                                                         torch.full((len(ts), 1), d / 8.0, device=device))).cpu().numpy()
                    sF_oof[p] = sf
            prov.append({"fold": fc["fold"], "val_p": val_p, "inner_val": fc["inner_val"], "inner_fit": fc["inner_fit"],
                         "T_I_fold": float(fc["T_I_fold"]), "T_IV_fold": float(fc["T_IV_fold"])})
        return h_oof, zI_oof, zIV_oof, sF_oof, TI_oof, TIV_oof, prov, "reused_r2_ckpt"
    h_oof, zI_oof, zIV_oof, sF_oof, TI_oof, TIV_oof, prov, _ = r2.train_symmetric_oof(
        raw_i, raw_v, y_map, tr_parts, rot, seed, device, save_ckpt=False
    )
    return h_oof, zI_oof, zIV_oof, sF_oof, TI_oof, TIV_oof, prov, "reconstructed_sym"


def slice_arm_x(fb_E: torch.Tensor, hu, ht, eu, extra87: torch.Tensor, arm: str) -> torch.Tensor:
    """Build exact feature tensor for each ablation arm from base E(11) & extras."""
    if arm in ("H_hidden", "H_hidden_cap"):
        return torch.cat([fb_E, hu, ht, ht - hu, eu], dim=-1)  # 414d
    if arm in ("H", "D", "H_asym", "H_in", "H_shuffle"):
        return torch.cat([fb_E, extra87], dim=-1)  # 87d
    if arm == "H_noS":
        # drop col 1 (sF)
        return torch.cat([fb_E[:, :1], fb_E[:, 2:], extra87], dim=-1)  # 86d
    if arm == "H_noAge":
        # drop col 0 (age)
        return torch.cat([fb_E[:, 1:], extra87], dim=-1)  # 86d
    if arm == "H_noTime":
        # drop cols 0, 1 (age, sF)
        return torch.cat([fb_E[:, 2:], extra87], dim=-1)  # 85d
    if arm == "H_conf":
        # confidence, entropy, JS only (cols 2..10 of E)
        return fb_E[:, 2:]  # 9d
    raise ValueError(arm)


def select_temporal(pf_probs: dict, pf_sF: dict, pf_parts: list[str], y_map: dict, meta_map: dict):
    """Evaluate causal EMA and S2B2 bounded-survival grids on policy_fit IID for TEMPORAL_ARMS."""
    ema_res = {}
    bm_res = {}
    kf = lambda r: (-r["macro_f1_19"], -r["mean_early03_acc"], r["false_changes_per_1k_stable"], abs(r["b"]), repr(tuple(r["params"])), r["b"])
    ks = lambda r: (-r["seg_f1_50_nobg"], -r["macro_f1_19"], r["false_changes_per_1k_stable"], abs(r["b"]), repr(tuple(r["params"])), r["b"])
    ke = lambda r: (-r["mean_early03_acc"], -r["macro_f1_19"], r["false_changes_per_1k_stable"], abs(r["b"]), repr(tuple(r["params"])), r["b"])

    # Compute reference S2B1_F_surv sel_f1 EMA for constrained responsiveness operating point
    ref_rows = []
    for g in EMA_GAMMAS:
        mm = {p: s2b2.fixed_ema(pf_probs["S2B1_F_surv"][p], g) for p in pf_parts}
        for b in BG_GRID:
            ref_rows.append({"params": [g], "b": float(b), **s2b2.score_pf_candidate(mm, b, pf_parts, y_map, meta_map)})
    ref_op = min(ref_rows, key=kf)
    f1_min = ref_op["macro_f1_19"] - 0.01
    fp_max = 1.10 * ref_op["false_changes_per_1k_stable"]
    pbg_max = ref_op["bg2fg_pre_false_rate"] + 0.02
    pfg_max = ref_op["fg2bg_pre_false_rate"] + 0.02

    def pick_all(rows):
        feas = [r for r in rows if r["macro_f1_19"] >= f1_min and r["false_changes_per_1k_stable"] <= fp_max
                and r["bg2fg_pre_false_rate"] <= pbg_max and r["fg2bg_pre_false_rate"] <= pfg_max]
        return {
            "sel_f1": {"feasible": True, **min(rows, key=kf)},
            "sel_seg50": {"feasible": True, **min(rows, key=ks)},
            "sel_early_constrained": ({"feasible": True, **min(feas, key=ke)} if feas else {"feasible": False, "params": None, "b": None}),
        }

    for arm in TEMPORAL_ARMS:
        # EMA grid
        erows = []
        for g in EMA_GAMMAS:
            mm = {p: s2b2.fixed_ema(pf_probs[arm][p], g) for p in pf_parts}
            for b in BG_GRID:
                erows.append({"params": [g], "b": float(b), **s2b2.score_pf_candidate(mm, b, pf_parts, y_map, meta_map)})
        ema_res[arm] = pick_all(erows)
        # S2B2 bounded-survival grid
        brows = []
        for L in BM_LS:
            for lm in BM_LAMS:
                for bt in BM_BETAS:
                    mm = {p: s2b2.bounded_memory(pf_probs[arm][p], pf_sF[p], L, lm, bt) for p in pf_parts}
                    for b in BG_GRID:
                        brows.append({"params": [L, lm, bt], "b": float(b), **s2b2.score_pf_candidate(mm, b, pf_parts, y_map, meta_map)})
        bm_res[arm] = pick_all(brows)
    return ema_res, bm_res


def run_config(rot: int, seed: int, ann_db: dict, device: torch.device):
    out_json = os.path.join(EVAL_OUT, f"rot{rot}_seed{seed}.json")
    if os.path.exists(out_json):
        print(f"  SKIP existing rot={rot} seed={seed}", flush=True)
        return
    t0 = time.perf_counter()
    torch.manual_seed(seed); np.random.seed(seed)
    sp = s2.rotation_splits(rot)
    tr_parts, pf_parts, ev_parts = sp["backbone_train"], sp["policy_fit"], sp["evaluation"]

    raw_i = {p: r2._load_raw(p, "i") for p in tr_parts}
    raw_v = {p: r2._load_raw(p, "v") for p in tr_parts}

    # Load full-training experts for policy_fit, evaluation, and asymmetric/in-sample views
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

    # Asymmetric R1 OOF source (epoch=1)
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

    # Symmetric OOF experts (reused for seed42, reconstructed for others)
    h_sym, zI_sym, zIV_sym, sF_sym, TI_sym, TIV_sym, fold_prov, sym_src = load_or_train_sym_oof(
        rot, seed, raw_i, raw_v, y_map, tr_parts, device
    )

    def mk_post(parts, zI_m, zIV_m, ti_m, tiv_m):
        lpi, pi, piv, ell = {}, {}, {}, {}
        for p in parts:
            ti = ti_m[p] if isinstance(ti_m, dict) else ti_m
            tiv = tiv_m[p] if isinstance(tiv_m, dict) else tiv_m
            a = s2.log_softmax64(zI_m[p] / ti); b = s2.log_softmax64(zIV_m[p] / tiv)
            lpi[p] = a; pi[p] = np.exp(a); piv[p] = np.exp(b); ell[p] = b - a
        return lpi, pi, piv, ell

    lpi_pf, pi_pf, piv_pf, ell_pf = mk_post(pf_parts + ev_parts, zI_full, zIV_full, T_I, T_IV)
    lpi_A, pi_A, piv_A, ell_A = mk_post(tr_parts, zI_full, zIV_R1, T_I, T_IV)
    lpi_B, pi_B, piv_B, ell_B = mk_post(tr_parts, zI_full, zIV_full, T_I, T_IV)
    lpi_C, pi_C, piv_C, ell_C = mk_post(tr_parts, zI_sym, zIV_sym, TI_sym, TIV_sym)

    tab_A = r2._build_pair_table(tr_parts, h_full, lpi_A, pi_A, piv_A, ell_A, sF_full, y_map, rot, iid_only=False)
    tab_B = r2._build_pair_table(tr_parts, h_full, lpi_B, pi_B, piv_B, ell_B, sF_full, y_map, rot, iid_only=False)
    tab_C = r2._build_pair_table(tr_parts, h_sym, lpi_C, pi_C, piv_C, ell_C, sF_sym, y_map, rot, iid_only=False)
    tab_pf = r2._build_pair_table(pf_parts, h_full, lpi_pf, pi_pf, piv_pf, ell_pf, sF_full, y_map, rot, iid_only=True)

    # Shuffled recognition labels within (participant, age) for H_shuffle
    y_shuf_C = tab_C["cat_y"][tab_C["tgs"]].copy()
    rng_sh = np.random.Generator(np.random.PCG64(np.random.SeedSequence([20275, rot, seed])))
    bkt = defaultdict(list)
    for i in range(len(tab_C["ds"])): bkt[(tab_C["ps"][i], int(tab_C["ds"][i]))].append(i)
    for idxs in bkt.values():
        if len(idxs) > 1:
            ai = np.asarray(idxs, np.int64); y_shuf_C[ai] = y_shuf_C[rng_sh.permutation(ai)]

    scalers = {}
    for k, tab in (("A", tab_A), ("B", tab_B), ("C", tab_C)):
        mu = tab["fb"].mean(axis=0); sd = np.where(tab["fb"].std(axis=0) < 1e-6, 1.0, tab["fb"].std(axis=0))
        scalers[k] = (mu.astype(np.float32), sd.astype(np.float32))

    # Constant alpha on policy_fit IID (by NLL)
    best_ca, best_ca_nll = 1.0, float("inf")
    for a in ALPHAS:
        tn = tc = 0.0
        for p in pf_parts:
            dl = s2.eval_delay_trace("iid_uniform_0_8", rot, p, meta_map[p]["T"])
            u = s2.newest_arrived_u(dl); has = u >= 0; us = np.maximum(u, 0)
            lp = s2.log_softmax64(lpi_pf[p] + np.where(has[:, None], a * ell_pf[p][us], 0.0))
            tn += float(-np.sum(lp[np.arange(len(y_map[p])), y_map[p]])); tc += len(y_map[p])
        if tn / tc < best_ca_nll: best_ca_nll = tn / tc; best_ca = float(a)

    arm_cfg = {
        "H":            ("C", tab_C, 87,  64, False, False),
        "D":            ("C", tab_C, 87,  64, True,  False),
        "H_asym":       ("A", tab_A, 87,  64, False, False),
        "H_in":         ("B", tab_B, 87,  64, False, False),
        "H_hidden":     ("C", tab_C, 414, 64, False, False),
        "H_hidden_cap": ("C", tab_C, 414, 22, False, False),
        "H_noS":        ("C", tab_C, 86,  64, False, False),
        "H_noAge":      ("C", tab_C, 86,  64, False, False),
        "H_noTime":     ("C", tab_C, 85,  64, False, False),
        "H_conf":       ("C", tab_C, 9,   64, False, False),
        "H_shuffle":    ("C", tab_C, 87,  64, False, True),
    }

    def build_x(tab, sl, sk, arm):
        mu, sd = scalers[sk]
        fb_E = torch.as_tensor((tab["fb"][sl] - mu) / sd, dtype=torch.float32, device=device)
        ug = torch.as_tensor(tab["ugs"][sl], device=device); tg = torch.as_tensor(tab["tgs"][sl], device=device)
        hu = tab["cat_h"][ug]; ht = tab["cat_h"][tg]
        eu = torch.as_tensor(tab["cat_ell"][tab["ugs"][sl]], device=device)
        extra87 = torch.as_tensor(np.concatenate([tab["cat_pI"][tab["tgs"][sl]], tab["cat_pI"][tab["ugs"][sl]],
                                                  tab["cat_pIV"][tab["ugs"][sl]], tab["cat_ell"][tab["ugs"][sl]]], axis=1),
                                  dtype=torch.float32, device=device)
        return slice_arm_x(fb_E, hu, ht, eu, extra87, arm)

    pf_idx = np.arange(len(tab_pf["ds"]), dtype=np.int64)
    pf_y_t = torch.as_tensor(tab_pf["cat_y"][tab_pf["tgs"]], dtype=torch.long, device=device)
    pf_dl_t = torch.as_tensor(tab_pf["deltas"], dtype=torch.float32, device=device)
    pf_lpi_t = torch.as_tensor(tab_pf["cat_lpI"][tab_pf["tgs"]], dtype=torch.float32, device=device)
    pf_ell_t = torch.as_tensor(tab_pf["cat_ell"][tab_pf["ugs"]], dtype=torch.float32, device=device)

    models = {}; param_counts = {}; saved_sds = {}; pf_mean_alpha_H = 0.0
    for arm in ARMS:
        sk, tr_tab, in_d, hid, is_mse, is_shuf = arm_cfg[arm]
        torch.manual_seed(seed * 100 + 200)  # paired init seed where architectures match
        net = s2d0.UtilityMLP(in_d, out_dim=(5 if is_mse else 1), hid=hid).to(device)
        param_counts[arm] = count_params(net)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        rr = np.random.Generator(np.random.PCG64(np.random.SeedSequence([200, rot, seed])))  # paired minibatch schedule
        age_idx = [np.flatnonzero(tr_tab["ds"] == d) for d in range(1, 9)]
        x_pf = build_x(tab_pf, pf_idx, sk, arm)
        best_vl, best_sd = float("inf"), None
        for ep in range(20):
            net.train()
            ei = np.concatenate([rr.choice(a_, size=5000, replace=(len(a_) < 5000)) for a_ in age_idx])
            rr.shuffle(ei)
            for a in range(0, len(ei), 1024):
                sl = ei[a:a + 1024]
                xb = build_x(tr_tab, sl, sk, arm)
                if is_mse:
                    loss = F.mse_loss(net(xb), torch.as_tensor(tr_tab["deltas"][sl], device=device))
                else:
                    gh = torch.sigmoid(net(xb)).squeeze(-1)[:, None]
                    lpi_b = torch.as_tensor(tr_tab["cat_lpI"][tr_tab["tgs"][sl]], device=device)
                    ell_b = torch.as_tensor(tr_tab["cat_ell"][tr_tab["ugs"][sl]], device=device)
                    yt_arr = y_shuf_C[sl] if is_shuf else tr_tab["cat_y"][tr_tab["tgs"][sl]]
                    yt_b = torch.as_tensor(yt_arr, dtype=torch.long, device=device)
                    loss = F.cross_entropy(lpi_b + gh * ell_b, yt_b)
                opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                if is_mse:
                    vl = float(F.mse_loss(net(x_pf), pf_dl_t).item())
                else:
                    gh = torch.sigmoid(net(x_pf)).squeeze(-1)[:, None]
                    vl = float(F.cross_entropy(pf_lpi_t + gh * pf_ell_t, pf_y_t).item())
            if vl < best_vl:
                best_vl = vl; best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        net.load_state_dict({k: v.to(device) for k, v in best_sd.items()}); net.eval()
        models[arm] = (net, sk, is_mse)
        saved_sds[arm] = {"in_d": in_d, "hid": hid, "sk": sk, "is_mse": is_mse, "sd": best_sd}
        if arm == "H":
            with torch.no_grad():
                pf_mean_alpha_H = float(torch.sigmoid(net(x_pf)).mean().item())

    def infer_seq(p, dl):
        T = len(dl); u = s2.newest_arrived_u(dl); has = u >= 0; us = np.maximum(u, 0)
        d = np.where(has, np.arange(T) - u, 0).astype(np.int64)
        lpi_t = lpi_pf[p]; pi_t = pi_pf[p]; ll_u = np.where(has[:, None], ell_pf[p][us], 0.0)
        pv_u = np.where(has[:, None], piv_pf[p][us], pi_t)
        d0 = np.flatnonzero(has & (d == 0)); vt = np.flatnonzero(has & (d > 0))
        outs = {}
        # S2B1 references (matched d=0 recovery for fusion controls)
        outs["S2B1_A_imu"] = lpi_t
        outs["S2B1_C_mix"] = np.log(np.maximum(w_c * pv_u + (1.0 - w_c) * pi_t, EPS))
        outs["S2B1_E_age"] = s2.log_softmax64(lpi_t + np.where(has, np.exp(-lam_e * d), 0.0)[:, None] * ll_u)
        lpF_r = lpi_t.copy()
        if d0.size: lpF_r[d0] = s2.log_softmax64(lpi_t[d0] + ll_u[d0])
        if vt.size: lpF_r[vt] = s2.log_softmax64(lpi_t[vt] + sF_full[p][vt, np.minimum(d[vt], 8) - 1].astype(np.float64)[:, None] * ll_u[vt])
        outs["S2B1_F_surv"] = lpF_r
        outs["S2B1_H_ecep"], _ = s2.infer_ecep_seq(m_H, h_full[p], u, lpi_t, ell_pf[p], pi_t, device)
        for a in ALPHAS:
            lpa = lpi_t.copy()
            if d0.size: lpa[d0] = s2.log_softmax64(lpi_t[d0] + ll_u[d0])  # matched d=0 recovery
            if vt.size: lpa[vt] = s2.log_softmax64(lpi_t[vt] + a * ll_u[vt])
            outs[f"fixed_alpha_{a}"] = lpa
        outs["pf_const_alpha"] = outs[f"fixed_alpha_{best_ca}"]
        lpm = lpi_t.copy()
        if d0.size: lpm[d0] = s2.log_softmax64(lpi_t[d0] + ll_u[d0])
        if vt.size: lpm[vt] = s2.log_softmax64(lpi_t[vt] + pf_mean_alpha_H * ll_u[vt])
        outs["mean_alpha_const_H"] = lpm
        lp_I = lpi_t.copy()
        if d0.size: lp_I[d0] = s2.log_softmax64(lpi_t[d0] + ll_u[d0])
        if vt.size:
            _, _, bi, _ = s2d0.compute_utility_targets(lpi_t[vt], ll_u[vt], y_map[p][vt])
            lp_I[vt] = s2.log_softmax64(lpi_t[vt] + ALPHAS[bi][:, None] * ll_u[vt])
        outs["oracle_I"] = lp_I

        alphas_o = {}
        if vt.size:
            dn = np.minimum(d[vt], 8).astype(np.float32) / 8.0
            sf_v = sF_full[p][vt, np.minimum(d[vt], 8) - 1].astype(np.float32)
            fb_raw = s2d0.build_base_feats(lpi_t, pi_t, piv_pf[p], u[vt], vt, dn, sf_v)["E"]
            hu = h_full[p][torch.as_tensor(u[vt], device=device)]
            ht = h_full[p][torch.as_tensor(vt, device=device)]
            eu = torch.as_tensor(ell_pf[p][u[vt]].astype(np.float32), device=device)
            ex87 = torch.as_tensor(np.concatenate([pi_t[vt], pi_t[u[vt]], piv_pf[p][u[vt]], ell_pf[p][u[vt]]], axis=1).astype(np.float32), device=device)

        lat_H = 0.0
        for arm in ARMS:
            net, sk, is_mse = models[arm]
            mu, sd = scalers[sk]
            lpa = lpi_t.copy(); ala = np.zeros(T, dtype=np.float64)
            if d0.size: lpa[d0] = s2.log_softmax64(lpi_t[d0] + ll_u[d0]); ala[d0] = 1.0
            if vt.size:
                t_i0 = time.perf_counter()
                with torch.no_grad():
                    fb_s = torch.as_tensor((fb_raw - mu) / sd, dtype=torch.float32, device=device)
                    xb = slice_arm_x(fb_s, hu, ht, eu, ex87, arm)
                    pr = net(xb).cpu().numpy().astype(np.float64)
                if is_mse:
                    al, _ = s2d0.select_alpha_from_gains(pr)
                else:
                    al = 1.0 / (1.0 + np.exp(-pr.squeeze(-1)))
                lpa[vt] = s2.log_softmax64(lpi_t[vt] + al[:, None] * ll_u[vt])
                ala[vt] = al
                if arm == "H": lat_H = time.perf_counter() - t_i0
            outs[arm] = lpa; alphas_o[arm] = ala
        return outs, alphas_o, u, vt, lat_H

    # Temporal selections on policy_fit IID
    pf_outs_all = {p: infer_seq(p, s2.eval_delay_trace("iid_uniform_0_8", rot, p, meta_map[p]["T"]))[0] for p in pf_parts}
    pf_probs_t = {arm: {p: np.exp(pf_outs_all[p][arm]) for p in pf_parts} for arm in TEMPORAL_ARMS}
    pf_sF_64 = {p: sF_full[p].astype(np.float64) for p in pf_parts}
    ema_sel, bm_sel = select_temporal(pf_probs_t, pf_sF_64, pf_parts, y_map, meta_map)

    # Full 7-regime evaluation + temporal evaluation + stratified H vs F/const corrections
    metrics = {}; metrics_ema = {}; metrics_bm = {}; corr_stats = {}; alpha_sum = {}
    tot_lat_H = 0.0
    for reg in s2.REGIMES:
        metrics[reg] = {}; metrics_ema[reg] = {}; metrics_bm[reg] = {}; corr_stats[reg] = {}
        for p in ev_parts:
            dl = s2.eval_delay_trace(reg, rot, p, meta_map[p]["T"])
            outs, alo, u, vt, lat_H = infer_seq(p, dl)
            if reg == "fixed4": tot_lat_H += lat_H
            y = y_map[p]; meta = meta_map[p]
            md = {ak: s2b2.score_full(np.exp(lp), 0.0, y, meta) for ak, lp in outs.items()}
            me = {}; mb = {}
            for arm in TEMPORAL_ARMS:
                pr_a = np.exp(outs[arm])
                for op in ("sel_f1", "sel_seg50", "sel_early_constrained"):
                    ee = ema_sel[arm][op]
                    me[f"{arm}__{op}"] = None if not ee["feasible"] else s2b2.score_full(s2b2.fixed_ema(pr_a, float(ee["params"][0])), float(ee["b"]), y, meta)
                    eb = bm_sel[arm][op]
                    mb[f"{arm}__{op}"] = None if not eb["feasible"] else s2b2.score_full(s2b2.bounded_memory(pr_a, sF_full[p].astype(np.float64), int(eb["params"][0]), float(eb["params"][1]), int(eb["params"][2])), float(eb["b"]), y, meta)
            metrics[reg][p] = md; metrics_ema[reg][p] = me; metrics_bm[reg][p] = mb
            if reg == "fixed4":
                alpha_sum[p] = {arm: float(np.mean(alo[arm][vt])) if vt.size else 1.0 for arm in ARMS}
                # Stratified correction/damage of H vs S2B1_F_surv & pf_const_alpha
                pH = np.argmax(outs["H"], axis=1); okH = (pH == y)
                cp = np.zeros(len(y), np.int64)
                if len(y) > 1: cp[1:] = np.cumsum(y[1:] != y[:-1])
                has = u >= 0; nob = np.zeros(len(y), bool); nob[has] = (cp[has] == cp[u[has]])
                strata = {"all": np.ones(len(y), bool), "stable": meta["stable"], "no_boundary": has & nob, "has_boundary": has & (~nob)}
                cd = {}
                for cname in ("S2B1_F_surv", "pf_const_alpha"):
                    okC = (np.argmax(outs[cname], axis=1) == y)
                    cd[cname] = {sn: {"corr": float(np.mean((~okC[m]) & okH[m])), "dmg": float(np.mean(okC[m] & (~okH[m])))}
                                 for sn, m in strata.items() if np.any(m)}
                corr_stats[reg][p] = cd
                if seed == 42:
                    np.savez_compressed(
                        os.path.join(REPLAY_OUT, f"rot{rot}_{p}_f4.npz"),
                        y=y, delays=dl, u_idx=u,
                        lp_H=outs["H"].astype(np.float32),
                        lp_D=outs["D"].astype(np.float32),
                        lp_H_noTime=outs["H_noTime"].astype(np.float32),
                        alpha_H=alo["H"].astype(np.float32),
                    )
            if seed == 42 and reg in ("fixed0", "iid_uniform_0_8"):
                np.savez_compressed(
                    os.path.join(REPLAY_OUT, f"rot{rot}_{p}_{reg}.npz"),
                    y=y, delays=dl, u_idx=u,
                    lp_H=outs["H"].astype(np.float32),
                    lp_D=outs["D"].astype(np.float32),
                )

    if seed == 42:
        torch.save({"rot": rot, "seed": seed, "scalers": scalers, "arms": saved_sds, "best_ca": best_ca, "pf_mean_alpha_H": pf_mean_alpha_H},
                   os.path.join(CKPT_OUT, f"rot{rot}_seed42_heads.pt"))

    rec = {
        "rot": rot, "seed": seed, "sym_src": sym_src, "elapsed_sec": time.perf_counter() - t0,
        "lat_H_fixed4_sec": tot_lat_H, "param_counts": param_counts, "fold_prov": fold_prov,
        "pf_const_alpha": best_ca, "pf_mean_alpha_H": pf_mean_alpha_H,
        "ema_sel": ema_sel, "bm_sel": bm_sel, "alpha_sum_f4": alpha_sum,
        "corr_stats_f4": corr_stats["fixed4"],
        "metrics": metrics, "metrics_ema": metrics_ema, "metrics_bm": metrics_bm,
    }
    tmp_j = out_json + ".tmp"
    with open(tmp_j, "w") as f:
        json.dump(rec, f)
    os.replace(tmp_j, out_json)
    print(f"  DONE rot={rot} seed={seed} sym={sym_src} elapsed={rec['elapsed_sec']:.1f}s ca={best_ca} maH={pf_mean_alpha_H:.2f}", flush=True)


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
    print(f"[PB-S2D0-R3 shard {args.shard}/{args.num_shards}] {len(mine)} configs on {device}", flush=True)
    for r, s in mine:
        run_config(r, s, ann_db, device)


if __name__ == "__main__":
    main()
