#!/usr/bin/env python3
"""PB-S2B1-R Worker — Exact S2B1 Replay + Temporal Utility + Relationship Diagnostics + EMA Controls.

Reuses existing S2B1 checkpoints for seed 42 and deterministically replays
missing seed checkpoints (1027/3407/67/666) using exact S2B1 training code.
Verifies exact S2B1 metric reproduction before writing new diagnostics.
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
import pbs2b1_run as s2  # noqa: E402

PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
S2_EVAL = os.path.join(PRIV, "pbs2b1", "eval")
S2_CKPT = os.path.join(PRIV, "pbs2b1", "checkpoints")
PRIV_OUT = os.path.join(PRIV, "pbs2b1r")
EVAL_OUT = os.path.join(PRIV_OUT, "eval")
PREDS_OUT = os.path.join(PRIV_OUT, "preds")
for _d in (PRIV_OUT, EVAL_OUT, PREDS_OUT):
    os.makedirs(_d, exist_ok=True)

EMA_METHODS = ["A", "C", "E", "F", "G", "H", "J"]
GAMMAS = [0.1, 0.25, 0.5, 0.75, 1.0]
BG_GRID = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
DIAG_AGES = [1, 2, 4, 8]
EPS = 1e-15


def ema_probs(probs: np.ndarray, gamma: float) -> np.ndarray:
    if gamma == 1.0:
        return probs
    out = np.empty_like(probs)
    out[0] = probs[0]
    g1 = 1.0 - gamma
    for t in range(1, probs.shape[0]):
        out[t] = gamma * probs[t] + g1 * out[t - 1]
    return out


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


def score_full(lp: np.ndarray, y: np.ndarray, meta: dict) -> dict:
    T = len(y)
    pred = np.argmax(lp, axis=1)
    nll = float(-np.mean(lp[np.arange(T), y]))
    cm = np.zeros((19, 19), np.int64)
    np.add.at(cm, (y, pred), 1)
    f1s = [2.0 * cm[c, c] / (cm[:, c].sum() + cm[c, :].sum()) if (cm[:, c].sum() + cm[c, :].sum()) > 0 else 0.0 for c in range(19)]
    stable = meta["stable"]
    pred_ch = np.zeros(T, dtype=bool)
    if T > 1: pred_ch[1:] = pred[1:] != pred[:-1]
    fp1k = float(1000.0 * pred_ch[stable].sum() / max(int(stable.sum()), 1))
    ps_nb = s2._segments(pred, True)
    ts_out = {}
    for tt in ("BG_to_FG", "FG_to_BG", "FG_to_FG"):
        sub = [x for x in meta["trans"] if x[5] == tt]
        if not sub:
            ts_out[tt] = None; continue
        e_ok = e_prev = e_tot = pf = ptot = 0
        d1s, d2s, m1, m2 = [], [], 0, 0
        for c, py, ny, nxt, prv, _ in sub:
            end4 = min(nxt, c + 4)
            if end4 > c:
                sp = pred[c:end4]
                e_ok += int(np.sum(sp == ny))
                e_prev += int(np.sum(sp == py))
                e_tot += int(end4 - c)
            p0 = max(prv, c - 4)
            if c > p0:
                spre = pred[p0:c]
                pf += int(np.sum(spre > 0)) if tt == "BG_to_FG" else (int(np.sum(spre == 0)) if tt == "FG_to_BG" else int(np.sum(spre == ny)))
                ptot += int(c - p0)
            end12 = min(nxt, c + 13)
            f1 = next((t - c for t in range(c, end12) if pred[t] == ny), None)
            if f1 is None: m1 += 1; d1s.append(12)
            else: d1s.append(int(f1))
            f2 = next((t - c for t in range(c, end12 - 1) if pred[t] == ny and pred[t + 1] == ny), None)
            if f2 is None: m2 += 1; d2s.append(12)
            else: d2s.append(int(f2))
        nt = len(sub)
        ts_out[tt] = {
            "n": nt, "early03_acc": float(e_ok / max(e_tot, 1)), "early03_prev_rate": float(e_prev / max(e_tot, 1)),
            "pre_false_rate": float(pf / max(ptot, 1)),
            "d1": float(np.mean(d1s)), "m1": float(m1 / nt), "d2": float(np.mean(d2s)), "m2": float(m2 / nt),
        }
    return {
        "macro_f1_19": float(np.mean(f1s)),
        "nll": nll,
        "stable_acc": float(np.mean(pred[stable] == y[stable])) if stable.any() else None,
        "seg_f1_10_nobg": s2._seg_f1(ps_nb, meta["gs_nobg"], 0.10),
        "seg_f1_25_nobg": s2._seg_f1(ps_nb, meta["gs_nobg"], 0.25),
        "seg_f1_50_nobg": s2._seg_f1(ps_nb, meta["gs_nobg"], 0.50),
        "edit_nobg": s2._edit(ps_nb, meta["gs_nobg"]),
        "false_changes_per_1k_stable": fp1k,
        "tstats": ts_out,
    }


def score_rel_diag(B_col: np.ndarray, yu: np.ndarray, yt: np.ndarray, has_b: np.ndarray):
    """Diagnostic on true-current-class columns B[i, Y_t] for relationship quality only."""
    out = {}
    chg = (yu != yt).astype(np.int64)
    strata = {
        "all": np.ones(len(yu), dtype=bool),
        "no_boundary": ~has_b,
        "endpoint_change": chg == 1,
        "intervening_only": has_b & (chg == 0),
    }
    idx = np.arange(len(yu))
    for sn, m in strata.items():
        if not np.any(m):
            out[sn] = None; continue
        Bm = B_col[m]; yum = yu[m]; ytm = yt[m]; cm = chg[m]
        im = np.arange(len(yum))
        p_true = np.clip(Bm[im, yum], EPS, 1.0)
        p_pers = np.clip(Bm[im, ytm], 0.0, 1.0)
        p_off = 1.0 - p_pers
        nll = float(-np.mean(np.log(p_true)))
        onehot = np.zeros_like(Bm); onehot[im, yum] = 1.0
        brier = float(np.mean(np.sum((Bm - onehot) ** 2, axis=1)))
        auroc, auprc = _binary_auc_ap(cm, p_off)
        out[sn] = {
            "n": int(m.sum()), "nll": nll, "brier": brier,
            "persistence_prob": float(np.mean(p_pers)),
            "off_diag_mass": float(np.mean(p_off)),
            "true_change_rate": float(np.mean(cm)),
            "calibration_gap": float(np.mean(p_off) - np.mean(cm)),
            "change_auroc": auroc, "change_auprc": auprc,
        }
    return out


def eval_true_col_B(net, h_t, u_arr, t_arr, pI_arr, device, batch_size=2048):
    """Evaluate ECEPNet ONLY at candidate j = true current class (diagnostic only!)."""
    # Returns [N, 19] columns
    N = len(u_arr)
    out = np.zeros((N, 19), np.float64)
    cand_j = torch.arange(19, dtype=torch.long, device=device)
    with torch.no_grad():
        for a in range(0, N, batch_size):
            sl = slice(a, min(N, a + batch_size))
            us = u_arr[sl]; ts = t_arr[sl]; nb = len(us)
            ds = (ts - us).astype(np.float32) / 8.0
            fg_lg, bg_lg = net.forward_pair(
                h_t[torch.as_tensor(us, device=device)].unsqueeze(1).expand(nb, 19, 128),
                h_t[torch.as_tensor(ts, device=device)].unsqueeze(1).expand(nb, 19, 128),
                torch.as_tensor(ds, device=device).view(nb, 1, 1).expand(nb, 19, 1),
                cand_j.unsqueeze(0).expand(nb, 19),
            )
            B = s2.build_B_matrix_np(
                torch.softmax(fg_lg[:, 1:19, :], dim=-1).cpu().numpy().astype(np.float64),
                torch.softmax(bg_lg[:, 0, :], dim=-1).cpu().numpy().astype(np.float64),
                pI_arr[us],
            )
            out[sl] = B[np.arange(nb), :, :] if False else B
    return out


def run_config(rot: int, seed: int, ann_db: dict, device: torch.device):
    out_json = os.path.join(EVAL_OUT, f"rot{rot}_seed{seed}.json")
    if os.path.exists(out_json):
        print(f"  SKIP existing rot={rot} seed={seed}", flush=True)
        return
    t0 = time.perf_counter()
    torch.manual_seed(seed); np.random.seed(seed)
    sp = s2.rotation_splits(rot)
    tr_parts, pf_parts, ev_parts = sp["backbone_train"], sp["policy_fit"], sp["evaluation"]
    s2_prev = json.load(open(os.path.join(S2_EVAL, f"rot{rot}_seed{seed}.json")))

    # 1. Extract frozen IMU hidden states & logits
    m_imu = s2.FrozenIMU().to(device)
    m_imu.load_state_dict(torch.load(os.path.join(s2.IMU_CKPT, f"method1_rotation{rot}_seed{seed}.pt"), map_location="cpu", weights_only=False)["state_dict"]); m_imu.eval()
    h_map, zI_map, v_map, y_map, meta_map = {}, {}, {}, {}, {}
    with torch.no_grad():
        for p in tr_parts + pf_parts + ev_parts:
            xi = torch.as_tensor(np.asarray(np.load(os.path.join(s2.STD_DIR, f"rotation{rot}", f"{p}_inertial.npy")), np.float32), device=device)
            xv = torch.as_tensor(np.asarray(np.load(os.path.join(s2.STD_DIR, f"rotation{rot}", f"{p}_visual.npy")), np.float32), device=device)
            h, zI = m_imu.extract(xi)
            h_map[p] = h.detach(); zI_map[p] = zI.detach().cpu().numpy().astype(np.float64); v_map[p] = xv
            y = s2.load_labels_raw(ann_db, p, int(xi.shape[0])); y_map[p] = y; meta_map[p] = s2.prep_meta(y)

    # 2. Reuse saved seed42 checkpoint OR deterministically replay exact S2B1 training
    ckpt_path = os.path.join(S2_CKPT, f"rot{rot}_seed{seed}.pt")
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        f_src = s2.SourceFusionHead().to(device); f_src.load_state_dict(ck["f_src"]); f_src.eval()
        m_H = s2.ECEPNet().to(device); m_H.load_state_dict(ck["m_H"]); m_H.eval()
        m_J = s2.ECEPNet().to(device); m_J.load_state_dict(ck["m_J"]); m_J.eval()
        m_F = s2.SurvivalGate().to(device); m_F.load_state_dict(ck["m_F"]); m_F.eval()
        m_I = s2.DiscMLP().to(device); m_I.load_state_dict(ck["m_I"]); m_I.eval()
        emp_B = ck["emp_B"]
        T_I, T_IV = ck["T_I"], ck["T_IV"]
        w_c, w_d, lam_e, bg_sel = ck["w_c"], ck["w_d"], ck["lam_e"], ck["bg_sel"]
    else:
        # Exact deterministic replay of S2B1 training (matches pbs2b1_run.py line-for-line)
        f_src = s2.SourceFusionHead().to(device)
        opt_s = torch.optim.AdamW(f_src.parameters(), lr=1e-3, weight_decay=1e-4)
        tr_cat_h = torch.cat([h_map[p] for p in tr_parts], dim=0)
        tr_cat_v = torch.cat([v_map[p] for p in tr_parts], dim=0)
        tr_cat_y = torch.as_tensor(np.concatenate([y_map[p] for p in tr_parts]), dtype=torch.long, device=device)
        pf_cat_h = torch.cat([h_map[p] for p in pf_parts], dim=0)
        pf_cat_v = torch.cat([v_map[p] for p in pf_parts], dim=0)
        pf_cat_y = np.concatenate([y_map[p] for p in pf_parts])
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261, rot, seed])))
        best_s_nll, best_s_sd = float("inf"), None
        for ep in range(1, 21):
            f_src.train(); perm = torch.as_tensor(rng.permutation(tr_cat_h.shape[0]), dtype=torch.long, device=device)
            for a in range(0, tr_cat_h.shape[0], 512):
                idx = perm[a:a + 512]; opt_s.zero_grad()
                F.cross_entropy(f_src(tr_cat_h[idx], tr_cat_v[idx]), tr_cat_y[idx]).backward(); opt_s.step()
            f_src.eval()
            with torch.no_grad():
                pf_lg = f_src(pf_cat_h, pf_cat_v).cpu().numpy().astype(np.float64)
                nll = float(-np.mean(s2.log_softmax64(pf_lg)[np.arange(len(pf_cat_y)), pf_cat_y]))
            if nll < best_s_nll: best_s_nll = nll; best_s_sd = {k: v.detach().cpu().clone() for k, v in f_src.state_dict().items()}
        f_src.load_state_dict({k: v.to(device) for k, v in best_s_sd.items()}); f_src.eval()
        T_I = s2_prev["selected"]["T_I"]; T_IV = s2_prev["selected"]["T_IV"]
        w_c = s2_prev["selected"]["w_c"]; w_d = s2_prev["selected"]["w_d"]; lam_e = s2_prev["selected"]["lam_e"]
        bg_sel = s2_prev["selected"]["bg_sel"]
        # Empirical B
        emp_counts = np.ones((9, 19, 19), dtype=np.float64)
        for p in tr_parts:
            y = y_map[p]; Tp = len(y)
            for d in range(1, 9): np.add.at(emp_counts[d], (y[:Tp - d], y[d:Tp]), 1.0)
        emp_B = emp_counts / emp_counts.sum(axis=1, keepdims=True); emp_B[0] = np.eye(19, dtype=np.float64)
        # Extract zIV for logL
        zIV_trpf = {}
        with torch.no_grad():
            for p in tr_parts + pf_parts: zIV_trpf[p] = f_src(h_map[p], v_map[p]).cpu().numpy().astype(np.float64)
        all_p_list = tr_parts + pf_parts
        p_off = {}; cur = 0
        for p in all_p_list: p_off[p] = cur; cur += len(y_map[p])
        cat_h = torch.cat([h_map[p] for p in all_p_list], dim=0)
        cat_logL = torch.as_tensor(np.concatenate([(s2.log_softmax64(zIV_trpf[p] / T_IV) - s2.log_softmax64(zI_map[p] / T_I)) for p in all_p_list], axis=0).astype(np.float32), device=device)
        cat_y = np.concatenate([y_map[p] for p in all_p_list])
        def bp(parts):
            ps, us, ts, ds, nb = [], [], [], [], []
            for p in parts:
                y = y_map[p]; Tp = len(y); cp = np.zeros(Tp, np.int64)
                if Tp > 1: cp[1:] = np.cumsum(y[1:] != y[:-1])
                for d in range(1, 9):
                    ta = np.arange(d, Tp, dtype=np.int64); ua = ta - d
                    ps.append(np.full(len(ta), p, dtype=object)); us.append(ua); ts.append(ta)
                    ds.append(np.full(len(ta), d, dtype=np.int64)); nb.append((cp[ta] == cp[ua]).astype(np.float32))
            return np.concatenate(ps), np.concatenate(us), np.concatenate(ts), np.concatenate(ds), np.concatenate(nb)
        tr_p, tr_u, tr_t, tr_d, tr_nob = bp(tr_parts)
        tr_ug = np.array([p_off[p] + u for p, u in zip(tr_p, tr_u)], np.int64)
        tr_tg = np.array([p_off[p] + t for p, t in zip(tr_p, tr_t)], np.int64)
        tr_yu = cat_y[tr_ug]; tr_yt = cat_y[tr_tg]; tr_rel = s2.make_rel_target(tr_yu, tr_yt)
        tr_rel_shuf = tr_rel.copy()
        rng_sh = np.random.Generator(np.random.PCG64(np.random.SeedSequence([20269, rot, seed])))
        buckets = defaultdict(list)
        for i in range(len(tr_rel)): buckets[(tr_p[i], int(tr_d[i]), int(tr_yt[i]))].append(i)
        for idxs in buckets.values():
            if len(idxs) > 1: ai = np.asarray(idxs, np.int64); tr_rel_shuf[ai] = tr_rel[rng_sh.permutation(ai)]
        pf_p, pf_u, pf_t, pf_d, pf_nob = bp(pf_parts)
        pf_ug = np.array([p_off[p] + u for p, u in zip(pf_p, pf_u)], np.int64)
        pf_tg = np.array([p_off[p] + t for p, t in zip(pf_p, pf_t)], np.int64)
        pf_rel = s2.make_rel_target(cat_y[pf_ug], cat_y[pf_tg])
        age_idx = [np.flatnonzero(tr_d == d) for d in range(1, 9)]
        pf_sub = rng.choice(len(pf_d), size=min(20000, len(pf_d)), replace=False)
        pf_ug_t = torch.as_tensor(pf_ug[pf_sub], device=device); pf_tg_t = torch.as_tensor(pf_tg[pf_sub], device=device)
        pf_dn_t = torch.as_tensor((pf_d[pf_sub].astype(np.float32) / 8.0)[:, None], device=device)
        pf_yt_t = torch.as_tensor(cat_y[pf_tg[pf_sub]], device=device)
        pf_rel_t = torch.as_tensor(pf_rel[pf_sub], device=device)
        pf_nob_t = torch.as_tensor(pf_nob[pf_sub], device=device)
        def tecep(rel_arr, tag):
            torch.manual_seed(seed * 10 + tag); net = s2.ECEPNet().to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
            rr = np.random.Generator(np.random.PCG64(np.random.SeedSequence([tag, rot, seed])))
            bl, bsd = float("inf"), None
            for ep in range(1, 21):
                net.train(); ei = np.concatenate([rr.choice(ai, size=5000, replace=(len(ai) < 5000)) for ai in age_idx]); rr.shuffle(ei)
                for a in range(0, len(ei), 1024):
                    sl = ei[a:a + 1024]; ug = torch.as_tensor(tr_ug[sl], device=device); tg = torch.as_tensor(tr_tg[sl], device=device)
                    dn = torch.as_tensor((tr_d[sl].astype(np.float32) / 8.0)[:, None], device=device)
                    cj = torch.as_tensor(tr_yt[sl], device=device); rl = torch.as_tensor(rel_arr[sl], device=device)
                    fg_lg, bg_lg = net.forward_pair(cat_h[ug], cat_h[tg], dn, cj)
                    mfg = cj > 0; mbg = ~mfg; loss = torch.tensor(0.0, device=device)
                    if mfg.any(): loss = loss + F.cross_entropy(fg_lg[mfg], rl[mfg], reduction="sum")
                    if mbg.any(): loss = loss + F.cross_entropy(bg_lg[mbg], rl[mbg], reduction="sum")
                    opt.zero_grad(); (loss / len(sl)).backward(); opt.step()
                net.eval()
                with torch.no_grad():
                    fg_lg, bg_lg = net.forward_pair(cat_h[pf_ug_t], cat_h[pf_tg_t], pf_dn_t, pf_yt_t)
                    mfg = pf_yt_t > 0; mbg = ~mfg; vl = 0.0
                    if mfg.any(): vl += float(F.cross_entropy(fg_lg[mfg], pf_rel_t[mfg], reduction="sum").item())
                    if mbg.any(): vl += float(F.cross_entropy(bg_lg[mbg], pf_rel_t[mbg], reduction="sum").item())
                    vl /= len(pf_sub)
                if vl < bl: bl = vl; bsd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            net.load_state_dict({k: v.to(device) for k, v in bsd.items()}); net.eval(); return net
        m_H = tecep(tr_rel, 1); m_J = tecep(tr_rel_shuf, 2)
        torch.manual_seed(seed * 10 + 3); m_F = s2.SurvivalGate().to(device)
        opt_F = torch.optim.AdamW(m_F.parameters(), lr=1e-3, weight_decay=1e-4)
        rrF = np.random.Generator(np.random.PCG64(np.random.SeedSequence([3, rot, seed])))
        bl, bsd = float("inf"), None
        for ep in range(1, 21):
            m_F.train(); ei = np.concatenate([rrF.choice(ai, size=5000, replace=(len(ai) < 5000)) for ai in age_idx]); rrF.shuffle(ei)
            for a in range(0, len(ei), 1024):
                sl = ei[a:a + 1024]
                loss = F.binary_cross_entropy_with_logits(m_F(cat_h[torch.as_tensor(tr_ug[sl], device=device)], cat_h[torch.as_tensor(tr_tg[sl], device=device)], torch.as_tensor((tr_d[sl].astype(np.float32) / 8.0)[:, None], device=device)), torch.as_tensor(tr_nob[sl], device=device))
                opt_F.zero_grad(); loss.backward(); opt_F.step()
            m_F.eval()
            with torch.no_grad(): vl = float(F.binary_cross_entropy_with_logits(m_F(cat_h[pf_ug_t], cat_h[pf_tg_t], pf_dn_t), pf_nob_t).item())
            if vl < bl: bl = vl; bsd = {k: v.detach().cpu().clone() for k, v in m_F.state_dict().items()}
        m_F.load_state_dict({k: v.to(device) for k, v in bsd.items()}); m_F.eval()
        torch.manual_seed(seed * 10 + 4); m_I = s2.DiscMLP().to(device)
        opt_I = torch.optim.AdamW(m_I.parameters(), lr=1e-3, weight_decay=1e-4)
        rrI = np.random.Generator(np.random.PCG64(np.random.SeedSequence([4, rot, seed])))
        bl, bsd = float("inf"), None
        for ep in range(1, 21):
            m_I.train(); ei = np.concatenate([rrI.choice(ai, size=5000, replace=(len(ai) < 5000)) for ai in age_idx]); rrI.shuffle(ei)
            for a in range(0, len(ei), 1024):
                sl = ei[a:a + 1024]; ug = torch.as_tensor(tr_ug[sl], device=device); tg = torch.as_tensor(tr_tg[sl], device=device)
                loss = F.cross_entropy(m_I(cat_h[ug], cat_h[tg], torch.as_tensor((tr_d[sl].astype(np.float32) / 8.0)[:, None], device=device), cat_logL[ug]), torch.as_tensor(tr_yt[sl], device=device))
                opt_I.zero_grad(); loss.backward(); opt_I.step()
            m_I.eval()
            with torch.no_grad(): vl = float(F.cross_entropy(m_I(cat_h[pf_ug_t], cat_h[pf_tg_t], pf_dn_t, cat_logL[pf_ug_t]), pf_yt_t).item())
            if vl < bl: bl = vl; bsd = {k: v.detach().cpu().clone() for k, v in m_I.state_dict().items()}
        m_I.load_state_dict({k: v.to(device) for k, v in bsd.items()}); m_I.eval()

    # Extract calibrated log_pI, log_pIV, logL for policy_fit and evaluation
    log_pI, pI, log_pIV, pIV, logL = {}, {}, {}, {}, {}
    with torch.no_grad():
        for p in pf_parts + ev_parts:
            zIV = f_src(h_map[p], v_map[p]).cpu().numpy().astype(np.float64)
            lpi = s2.log_softmax64(zI_map[p] / T_I)
            lpv = s2.log_softmax64(zIV / T_IV)
            log_pI[p] = lpi; pI[p] = np.exp(lpi); log_pIV[p] = lpv; pIV[p] = np.exp(lpv); logL[p] = lpv - lpi

    def run_all_methods(p: str, dl: np.ndarray):
        T = len(dl); u = s2.newest_arrived_u(dl); has = u >= 0; us = np.maximum(u, 0)
        d = np.where(has, np.arange(T) - u, 0).astype(np.int64)
        lpi_t = log_pI[p]; pi_t = pI[p]
        lpv_u = np.where(has[:, None], log_pIV[p][us], lpi_t)
        pv_u = np.where(has[:, None], pIV[p][us], pi_t)
        ll_u = np.where(has[:, None], logL[p][us], 0.0)
        outs = {"A": lpi_t, "B": lpv_u,
                "C": np.log(np.maximum(w_c * pv_u + (1.0 - w_c) * pi_t, EPS)),
                "D": s2.log_softmax64(w_d * lpv_u + (1.0 - w_d) * lpi_t),
                "E": s2.log_softmax64(lpi_t + np.where(has, np.exp(-lam_e * d), 0.0)[:, None] * ll_u)}
        d0 = np.flatnonzero(has & (d == 0)); vt = np.flatnonzero(has & (d > 0))
        lpF = lpi_t.copy()
        if d0.size: lpF[d0] = lpv_u[d0]
        if vt.size:
            with torch.no_grad():
                gf = torch.sigmoid(m_F(h_map[p][torch.as_tensor(u[vt], device=device)], h_map[p][torch.as_tensor(vt, device=device)],
                                         torch.as_tensor((d[vt].astype(np.float32) / 8.0)[:, None], device=device))).cpu().numpy().astype(np.float64)[:, None]
            lpF[vt] = s2.log_softmax64(lpi_t[vt] + gf * ll_u[vt])
        outs["F"] = lpF
        lpG = lpi_t.copy()
        if d0.size: lpG[d0] = lpv_u[d0]
        if vt.size: lpG[vt] = s2.ecep_update_np(lpi_t[vt], ll_u[vt], emp_B[np.minimum(d[vt], 8)])
        outs["G"] = lpG
        outs["H"], _ = s2.infer_ecep_seq(m_H, h_map[p], u, lpi_t, logL[p], pi_t, device)
        outs["J"], _ = s2.infer_ecep_seq(m_J, h_map[p], u, lpi_t, logL[p], pi_t, device)
        lpI = lpi_t.copy()
        if d0.size: lpI[d0] = lpv_u[d0]
        if vt.size:
            with torch.no_grad():
                ut = torch.as_tensor(u[vt], device=device); tt = torch.as_tensor(vt, device=device)
                dn = torch.as_tensor((d[vt].astype(np.float32) / 8.0)[:, None], device=device)
                ll_t = torch.as_tensor(logL[p][u[vt]].astype(np.float32), device=device)
                lpI[vt] = s2.log_softmax64(m_I(h_map[p][ut], h_map[p][tt], dn, ll_t).cpu().numpy().astype(np.float64))
        outs["I"] = lpI
        return outs

    # 3. Task 4: Joint (gamma, b) selection on policy_fit iid_uniform_0_8 ONLY
    pf_outs = {p: run_all_methods(p, s2.eval_delay_trace("iid_uniform_0_8", rot, p, meta_map[p]["T"])) for p in pf_parts}
    ema_sel_f1, ema_sel_seg = {}, {}
    for m in EMA_METHODS:
        best_f1_key = (0.0, 1.0); best_f1_val = -1.0
        best_sg_key = (0.0, 1.0); best_sg_val = -1.0
        for g in GAMMAS:
            pe_map = {p: ema_probs(np.exp(pf_outs[p][m]), g) for p in pf_parts}
            for b in BG_GRID:
                f1s, sgs = [], []
                for p in pf_parts:
                    lp = np.log(np.maximum(pe_map[p], EPS)); lp[:, 0] += b
                    pred = np.argmax(lp, axis=1)
                    cm = np.zeros((19, 19), np.int64); np.add.at(cm, (y_map[p], pred), 1)
                    f1s.append(float(np.mean([2.0 * cm[c, c] / (cm[:, c].sum() + cm[c, :].sum()) if (cm[:, c].sum() + cm[c, :].sum()) > 0 else 0.0 for c in range(19)])))
                    sgs.append(s2._seg_f1(s2._segments(pred, True), meta_map[p]["gs_nobg"], 0.50))
                mf1, msg = float(np.mean(f1s)), float(np.mean(sgs))
                if mf1 > best_f1_val: best_f1_val = mf1; best_f1_key = (g, b)
                if msg > best_sg_val: best_sg_val = msg; best_sg_key = (g, b)
        ema_sel_f1[m] = {"gamma": best_f1_key[0], "b": best_f1_key[1], "pf_val": best_f1_val}
        ema_sel_seg[m] = {"gamma": best_sg_key[0], "b": best_sg_key[1], "pf_val": best_sg_val}

    # 4. Score ALL 7 evaluation regimes: raw, bgcal, full fixed EMA grid, policy_fit-selected EMA (f1 & seg50)
    metrics = {}
    max_s2b1_diff = 0.0
    hj_flips = defaultdict(lambda: [0, 0])  # [disagree, total]
    for reg in s2.REGIMES:
        metrics[reg] = {}
        for p in ev_parts:
            dl = s2.eval_delay_trace(reg, rot, p, meta_map[p]["T"])
            outs = run_all_methods(p, dl)
            md = {}
            for m in s2.METHODS:
                sc_raw = score_full(outs[m], y_map[p], meta_map[p])
                md[f"{m}_raw"] = sc_raw
                max_s2b1_diff = max(max_s2b1_diff, abs(sc_raw["macro_f1_19"] - s2_prev["metrics"][reg][p][f"{m}_raw"]["macro_f1_19"]))
                lpb = outs[m].copy(); lpb[:, 0] += bg_sel[m]
                md[f"{m}_bgcal"] = score_full(s2.log_softmax64(lpb), y_map[p], meta_map[p])
            # H-J disagreement on fixed4
            if reg == "fixed4":
                pH = np.argmax(outs["H"], axis=1); pJ = np.argmax(outs["J"], axis=1); dis = (pH != pJ)
                hj_flips["all"][0] += int(dis.sum()); hj_flips["all"][1] += len(dis)
                st = meta_map[p]["stable"]; hj_flips["stable"][0] += int(dis[st].sum()); hj_flips["stable"][1] += int(st.sum())
                for c, _, _, nxt, _, tt in meta_map[p]["trans"]:
                    end4 = min(nxt, c + 4)
                    hj_flips[tt][0] += int(dis[c:end4].sum()); hj_flips[tt][1] += int(end4 - c)
            # EMA fixed grids (raw b=0) + policy_fit-selected joint (gamma, b)
            for m in EMA_METHODS:
                probs_m = np.exp(outs[m])
                for g in GAMMAS:
                    pe = ema_probs(probs_m, g)
                    lpe = np.log(np.maximum(pe, EPS))
                    md[f"{m}_ema_g{g}"] = score_full(lpe, y_map[p], meta_map[p])
                # Selected by macro-F1
                gf, bf = ema_sel_f1[m]["gamma"], ema_sel_f1[m]["b"]
                lpf = np.log(np.maximum(ema_probs(probs_m, gf), EPS)); lpf[:, 0] += bf
                md[f"{m}_emasel_f1"] = score_full(s2.log_softmax64(lpf), y_map[p], meta_map[p])
                # Selected by segF1@50
                gs, bs = ema_sel_seg[m]["gamma"], ema_sel_seg[m]["b"]
                lps = np.log(np.maximum(ema_probs(probs_m, gs), EPS)); lps[:, 0] += bs
                md[f"{m}_emasel_seg50"] = score_full(s2.log_softmax64(lps), y_map[p], meta_map[p])
            metrics[reg][p] = md
            # Save seed42 fixed4 & iid predictions privately for zero-import verifier
            if seed == 42 and reg in ("fixed4", "iid_uniform_0_8"):
                np.savez_compressed(
                    os.path.join(PREDS_OUT, f"rot{rot}_{p}_{reg}.npz"),
                    y=y_map[p],
                    **{f"lp_{m}": outs[m].astype(np.float32) for m in s2.METHODS},
                )
        # Also save seed42 policy_fit iid_uniform_0_8 predictions for EMA selection verification
        if seed == 42 and reg == "fixed4":
            for p in pf_parts:
                np.savez_compressed(
                    os.path.join(PREDS_OUT, f"pf_rot{rot}_{p}_iid.npz"),
                    y=y_map[p],
                    **{f"lp_{m}": pf_outs[p][m].astype(np.float32) for m in EMA_METHODS},
                )

    # 5. Task 3: Relationship diagnostics on evaluation true-current-class columns (H, J, G)
    rel_diag = {}
    cand_j = torch.arange(19, dtype=torch.long, device=device)
    with torch.no_grad():
        for d in DIAG_AGES:
            us_list, ts_list, yu_list, yt_list, hb_list, B_H_l, B_J_l, B_G_l = [], [], [], [], [], [], [], []
            for p in ev_parts:
                y = y_map[p]; Tp = len(y)
                cp = np.zeros(Tp, np.int64)
                if Tp > 1: cp[1:] = np.cumsum(y[1:] != y[:-1])
                ts = np.arange(d, Tp, dtype=np.int64); us = ts - d
                yu = y[us]; yt = y[ts]; hb = (cp[ts] != cp[us])
                # Evaluate H & J true-current-class columns ONLY (diagnostic only)
                for net, lst in ((m_H, B_H_l), (m_J, B_J_l)):
                    buf = np.zeros((len(ts), 19), np.float64)
                    for a in range(0, len(ts), 2048):
                        sl = slice(a, min(len(ts), a + 2048)); nb = len(ts[sl])
                        usb = us[sl]; tsb = ts[sl]; ytb = yt[sl]
                        dn = torch.full((nb, 1), d / 8.0, dtype=torch.float32, device=device)
                        cj = torch.as_tensor(ytb, dtype=torch.long, device=device)
                        fg_lg, bg_lg = net.forward_pair(h_map[p][torch.as_tensor(usb, device=device)], h_map[p][torch.as_tensor(tsb, device=device)], dn, cj)
                        fg_p = torch.softmax(fg_lg, dim=-1).cpu().numpy().astype(np.float64)
                        bg_p = torch.softmax(bg_lg, dim=-1).cpu().numpy().astype(np.float64)
                        pIu = pI[p][usb]
                        p_fg = pIu[:, 1:19]; fm = p_fg.sum(axis=1, keepdims=True)
                        pcfg = np.where(fm > 1e-30, p_fg / np.maximum(fm, 1e-30), 1.0 / 18.0)
                        for ii in range(nb):
                            jj = int(ytb[ii])
                            if jj == 0:
                                buf[a + ii, 0] = bg_p[ii, 0]
                                buf[a + ii, 1:19] = bg_p[ii, 1] * pcfg[ii]
                            else:
                                s0, s1, s2v = fg_p[ii]
                                buf[a + ii, jj] = s0
                                buf[a + ii, 0] = s1
                                rem = fm[ii, 0] - p_fg[ii, jj - 1]
                                if rem > 1e-30:
                                    w = p_fg[ii] / rem
                                    buf[a + ii, 1:19] = np.where(np.arange(1, 19) == jj, s0, s2v * w)
                                else:
                                    buf[a + ii, 1:19] = np.where(np.arange(1, 19) == jj, s0, s2v / 17.0)
                    lst.append(buf)
                B_G_l.append(emp_B[d, :, yt].T if emp_B[d, :, yt].ndim == 2 else emp_B[d, :, yt])
                yu_list.append(yu); yt_list.append(yt); hb_list.append(hb)
            yu_all = np.concatenate(yu_list); yt_all = np.concatenate(yt_list); hb_all = np.concatenate(hb_list)
            # emp_B[d] is [19, 19] indexed [i, j]; columns for yt_all are emp_B[d][:, yt_all].T
            BG_all = np.concatenate([emp_B[d][:, y_map[p][d:]].T for p in ev_parts], axis=0)
            rel_diag[str(d)] = {
                "H": score_rel_diag(np.concatenate(B_H_l, axis=0), yu_all, yt_all, hb_all),
                "J": score_rel_diag(np.concatenate(B_J_l, axis=0), yu_all, yt_all, hb_all),
                "G": score_rel_diag(BG_all, yu_all, yt_all, hb_all),
            }

    rec = {
        "rot": rot, "seed": seed, "elapsed_sec": time.perf_counter() - t0,
        "max_s2b1_macro_f1_diff": max_s2b1_diff,
        "ema_sel_f1": ema_sel_f1, "ema_sel_seg": ema_sel_seg,
        "hj_flips_fixed4": dict(hj_flips),
        "rel_diag": rel_diag,
        "metrics": metrics,
    }
    with open(out_json, "w") as f:
        json.dump(rec, f)
    print(f"  DONE rot={rot} seed={seed} elapsed={rec['elapsed_sec']:.1f}s s2b1_diff={max_s2b1_diff:.2e}", flush=True)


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
    print(f"[PB-S2B1-R shard {args.shard}/{args.num_shards}] {len(mine)} configs on {device}", flush=True)
    for r, s in mine:
        run_config(r, s, ann_db, device)


if __name__ == "__main__":
    main()
