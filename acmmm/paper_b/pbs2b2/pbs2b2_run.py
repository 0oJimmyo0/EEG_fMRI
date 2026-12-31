#!/usr/bin/env python3
"""PB-S2B2 Worker — Event-Conditioned Predictive Memory (ECEP-v2).

Reuses S2B1 F/H/J networks and calibrated IMU posterior (pI).
Deterministically reconstructs missing checkpoints (seeds 1027/3407/67/666)
using exact S2B1 training code and verifies historical parity before scoring.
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
PRIV_OUT = os.path.join(PRIV, "pbs2b2")
CKPT_OUT = os.path.join(PRIV_OUT, "checkpoints")
EVAL_OUT = os.path.join(PRIV_OUT, "eval")
REPLAY_OUT = os.path.join(PRIV_OUT, "replay")
for _d in (PRIV_OUT, CKPT_OUT, EVAL_OUT, REPLAY_OUT):
    os.makedirs(_d, exist_ok=True)

DEPLOY_METHODS = ["A", "B", "C", "D", "E", "F", "G", "H", "I"]
ALL_METHODS = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]
GAMMAS_A = [0.1, 0.25, 0.5, 0.75, 1.0]
G_SLOW = [0.1, 0.25, 0.5]
G_FAST = [0.75, 1.0]
L_GRID = [4, 8]
LAM_GRID = [0.0, 0.1, 0.3]
BETA_GRID = [1, 4, 16]
BG_GRID = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
MAX_LAG = 8
EPS = 1e-15


def build_mem_configs():
    """Return dict: method -> list of parameter tuples."""
    cfgs = {
        "A": [(g,) for g in GAMMAS_A],
        "B": [(gs, gf) for gs in G_SLOW for gf in G_FAST],
        "C": [(gs, gf) for gs in G_SLOW for gf in G_FAST],
        "D": [(gs, gf) for gs in G_SLOW for gf in G_FAST],
        "E": [(gs, gf) for gs in G_SLOW for gf in G_FAST],
        "F": [(L, lm, 1) for L in L_GRID for lm in LAM_GRID],
        "G": [(L, lm, bt) for L in L_GRID for lm in LAM_GRID for bt in BETA_GRID],
        "H": [(L, lm, bt) for L in L_GRID for lm in LAM_GRID for bt in BETA_GRID],
        "I": [(L, lm, bt) for L in L_GRID for lm in LAM_GRID for bt in BETA_GRID],
    }
    return cfgs


MEM_CFGS = build_mem_configs()


def fixed_ema(probs: np.ndarray, gamma: float) -> np.ndarray:
    if gamma == 1.0:
        return probs.copy()
    out = np.empty_like(probs, dtype=np.float64)
    out[0] = probs[0]
    g1 = 1.0 - gamma
    for t in range(1, probs.shape[0]):
        out[t] = g1 * out[t - 1] + gamma * probs[t]
    return out


def adaptive_ema(probs: np.ndarray, score: np.ndarray, g_slow: float, g_fast: float) -> np.ndarray:
    T = probs.shape[0]
    out = np.empty_like(probs, dtype=np.float64)
    out[0] = probs[0]
    span = g_fast - g_slow
    for t in range(1, T):
        g = g_slow + span * float(score[t])
        out[t] = (1.0 - g) * out[t - 1] + g * probs[t]
    return out


def bounded_memory(probs: np.ndarray, sig: np.ndarray | None, L: int, lam: float, beta: int) -> np.ndarray:
    """m_t = normalize(sum_{d=0..min(L,t)} exp(-lam*d) * s(t,d)^beta * p_{t-d}), s(t,0)=1."""
    T, C = probs.shape
    num = probs.astype(np.float64).copy()  # d=0 term: weight 1.0
    den = np.ones((T, 1), dtype=np.float64)
    for d in range(1, min(L, T - 1) + 1):
        decay = float(np.exp(-lam * d))
        if sig is None:
            w = np.full((T - d, 1), decay, dtype=np.float64)
        else:
            s_d = np.clip(sig[d:, d - 1], 0.0, 1.0)
            w = (decay * (s_d ** beta))[:, None]
        num[d:] += w * probs[:-d]
        den[d:] += w
    return num / np.maximum(den, EPS)


def apply_memory(method: str, params: tuple, p_in: np.ndarray, pI_arr: np.ndarray,
                 sF: np.ndarray, sH: np.ndarray, sJ: np.ndarray,
                 oracle_no_b: np.ndarray | None = None) -> np.ndarray:
    if method == "A":
        return fixed_ema(p_in, params[0])
    if method == "B":
        score = 1.0 - np.max(p_in, axis=1)
        return adaptive_ema(p_in, score, params[0], params[1])
    if method == "C":
        score = np.zeros(p_in.shape[0], dtype=np.float64)
        if p_in.shape[0] > 1:
            score[1:] = 0.5 * np.sum(np.abs(pI_arr[1:] - pI_arr[:-1]), axis=1)
        return adaptive_ema(p_in, score, params[0], params[1])
    if method == "D":
        score = np.zeros(p_in.shape[0], dtype=np.float64)
        if p_in.shape[0] > 1:
            score[1:] = 1.0 - sF[1:, 0]
        return adaptive_ema(p_in, score, params[0], params[1])
    if method == "E":
        score = np.zeros(p_in.shape[0], dtype=np.float64)
        if p_in.shape[0] > 1:
            score[1:] = 1.0 - sH[1:, 0]
        return adaptive_ema(p_in, score, params[0], params[1])
    if method == "F":
        return bounded_memory(p_in, None, params[0], params[1], 1)
    if method == "G":
        return bounded_memory(p_in, sF, params[0], params[1], params[2])
    if method == "H":
        return bounded_memory(p_in, sH, params[0], params[1], params[2])
    if method == "I":
        return bounded_memory(p_in, sJ, params[0], params[1], params[2])
    if method == "J":
        assert oracle_no_b is not None
        return bounded_memory(p_in, oracle_no_b, params[0], params[1], 1)
    raise ValueError(method)


def compute_deployable_signals(h_t: torch.Tensor, pI_arr: np.ndarray,
                               m_F, m_H, m_J, device: torch.device,
                               batch_size: int = 2048):
    """Compute strictly causal deployable signals sF, sH, sJ of shape [T, 8] (cols 0..7 -> lags d=1..8).

    sH(t, d) = sum_{j=0..18} pI_t(j) * B_H(t-d, t)[j, j]
    sJ(t, d) = sum_{j=0..18} pI_t(j) * B_J(t-d, t)[j, j]
    sF(t, d) = sigmoid(m_F(h_{t-d}, h_t, d/8))
    All 19 candidate classes are used; NEVER true-current-class columns.
    For t < d, entries remain 0.0 (unused since bounded memory loops d=1..min(L,t)).
    """
    T = int(pI_arr.shape[0])
    sF = np.zeros((T, MAX_LAG), dtype=np.float64)
    sH = np.zeros((T, MAX_LAG), dtype=np.float64)
    sJ = np.zeros((T, MAX_LAG), dtype=np.float64)
    cand_j = torch.arange(19, dtype=torch.long, device=device)
    with torch.no_grad():
        for d in range(1, min(MAX_LAG, T - 1) + 1):
            ts = np.arange(d, T, dtype=np.int64)
            us = ts - d
            n_all = len(ts)
            dn_val = float(d) / 8.0
            for a in range(0, n_all, batch_size):
                b = min(n_all, a + batch_size)
                nb = b - a
                ut = torch.as_tensor(us[a:b], dtype=torch.long, device=device)
                tt = torch.as_tensor(ts[a:b], dtype=torch.long, device=device)
                hu = h_t[ut]
                ht = h_t[tt]
                dn1 = torch.full((nb, 1), dn_val, dtype=torch.float32, device=device)
                # F continuity
                sf_b = torch.sigmoid(m_F(hu, ht, dn1)).cpu().numpy().astype(np.float64)
                sF[ts[a:b], d - 1] = sf_b
                # H & J continuity via full 19-class diagonal B[j, j] weighted by pI_t(j)
                hu_e = hu.unsqueeze(1).expand(nb, 19, 128)
                ht_e = ht.unsqueeze(1).expand(nb, 19, 128)
                dn_e = dn1.unsqueeze(1).expand(nb, 19, 1)
                cj_e = cand_j.unsqueeze(0).expand(nb, 19)
                pI_sub = pI_arr[ts[a:b]]  # [nb, 19]
                for net, out_arr in ((m_H, sH), (m_J, sJ)):
                    fg_lg, bg_lg = net.forward_pair(hu_e, ht_e, dn_e, cj_e)
                    bg_same = torch.softmax(bg_lg[:, 0, :], dim=-1)[:, 0].cpu().numpy().astype(np.float64)
                    fg_same = torch.softmax(fg_lg[:, 1:19, :], dim=-1)[:, :, 0].cpu().numpy().astype(np.float64)
                    diag_B = np.concatenate([bg_same[:, None], fg_same], axis=1)  # [nb, 19] = B[j, j]
                    out_arr[ts[a:b], d - 1] = np.sum(pI_sub * diag_B, axis=1)
    return sF, sH, sJ


def compute_oracle_no_boundary(y: np.ndarray) -> np.ndarray:
    """Oracle indicator [T, 8]: 1.0 if NO ground-truth boundary in (t-d, t], else 0.0."""
    T = len(y)
    cp = np.zeros(T, dtype=np.int64)
    if T > 1:
        cp[1:] = np.cumsum(y[1:] != y[:-1])
    out = np.zeros((T, MAX_LAG), dtype=np.float64)
    for d in range(1, min(MAX_LAG, T - 1) + 1):
        out[d:, d - 1] = (cp[d:] == cp[:-d]).astype(np.float64)
    return out


def _binary_auc_ap(y_bin: np.ndarray, scores: np.ndarray):
    pos = int(np.sum(y_bin == 1))
    neg = int(np.sum(y_bin == 0))
    if pos == 0 or neg == 0:
        return None, None
    order = np.argsort(-scores, kind="mergesort")
    ys = y_bin[order]
    ss = scores[order]
    n = len(ss)
    ranks = np.empty(n, np.float64)
    i = 0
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
    rec = tpe / pos
    prec = tpe / np.maximum(tpe + fpe, 1.0)
    auprc = float(np.sum(np.diff(np.r_[0.0, rec]) * prec))
    return auroc, auprc


def _ece_10bin(p_chg: np.ndarray, y_bin: np.ndarray) -> float:
    bins = np.linspace(0.0, 1.0, 11)
    n = len(y_bin)
    if n == 0:
        return 0.0
    ece = 0.0
    for b in range(10):
        if b < 9:
            m = (p_chg >= bins[b]) & (p_chg < bins[b + 1])
        else:
            m = (p_chg >= bins[b]) & (p_chg <= bins[b + 1])
        cnt = int(np.sum(m))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(p_chg[m])) - float(np.mean(y_bin[m])))
    return float(ece)


def score_event_signals(s_dict: dict[str, np.ndarray], y: np.ndarray) -> dict:
    """Deployable event signal diagnostics by lag d=1..8 against endpoint_change & intervening_boundary."""
    T = len(y)
    cp = np.zeros(T, dtype=np.int64)
    if T > 1:
        cp[1:] = np.cumsum(y[1:] != y[:-1])
    out = {}
    for d in range(1, min(MAX_LAG, T - 1) + 1):
        tgt_end = (y[d:] != y[:-d]).astype(np.int64)
        tgt_int = (cp[d:] != cp[:-d]).astype(np.int64)
        dd = {}
        for sname, sarr in s_dict.items():
            p_chg = np.clip(1.0 - sarr[d:, d - 1], 0.0, 1.0)
            sd = {}
            for tname, tgt in (("endpoint_change", tgt_end), ("any_intervening_boundary", tgt_int)):
                auroc, auprc = _binary_auc_ap(tgt, p_chg)
                prev = float(np.mean(tgt))
                mp = float(np.mean(p_chg))
                brier = float(np.mean((p_chg - tgt) ** 2))
                sd[tname] = {
                    "n": int(len(tgt)),
                    "prevalence": prev,
                    "mean_pred_change": mp,
                    "cal_gap": mp - prev,
                    "brier": brier,
                    "ece_10bin": _ece_10bin(p_chg, tgt),
                    "auroc": auroc,
                    "auprc": auprc,
                }
            dd[sname] = sd
        out[str(d)] = dd
    return out


def _macro_f1_19_fast(pred: np.ndarray, y: np.ndarray) -> float:
    cm = np.bincount(y * 19 + pred, minlength=361).reshape(19, 19)
    diag = np.diag(cm).astype(np.float64)
    denom = (cm.sum(axis=0) + cm.sum(axis=1)).astype(np.float64)
    f1s = np.where(denom > 0, 2.0 * diag / np.maximum(denom, 1.0), 0.0)
    return float(np.mean(f1s))


def score_full(m_probs: np.ndarray, b: float, y: np.ndarray, meta: dict) -> dict:
    """Apply BG logit offset b AFTER memory integration and compute all metrics."""
    lp = np.log(np.maximum(m_probs, EPS))
    if b != 0.0:
        lp = lp.copy()
        lp[:, 0] += b
    lp_norm = s2.log_softmax64(lp)
    T = len(y)
    pred = np.argmax(lp_norm, axis=1)
    nll = float(-np.mean(lp_norm[np.arange(T), y]))
    cm = np.bincount(y * 19 + pred, minlength=361).reshape(19, 19)
    diag = np.diag(cm).astype(np.float64)
    denom = (cm.sum(axis=0) + cm.sum(axis=1)).astype(np.float64)
    f1s = np.where(denom > 0, 2.0 * diag / np.maximum(denom, 1.0), 0.0)
    stable = meta["stable"]
    pred_ch = np.zeros(T, dtype=bool)
    if T > 1:
        pred_ch[1:] = pred[1:] != pred[:-1]
    fp1k = float(1000.0 * pred_ch[stable].sum() / max(int(stable.sum()), 1))
    ps_nb = s2._segments(pred, True)
    ts_out = {}
    for tt in ("BG_to_FG", "FG_to_BG", "FG_to_FG"):
        sub = [x for x in meta["trans"] if x[5] == tt]
        if not sub:
            ts_out[tt] = None
            continue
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
            if f1 is None:
                m1 += 1; d1s.append(12)
            else:
                d1s.append(int(f1))
            f2 = next((t - c for t in range(c, end12 - 1) if pred[t] == ny and pred[t + 1] == ny), None)
            if f2 is None:
                m2 += 1; d2s.append(12)
            else:
                d2s.append(int(f2))
        nt = len(sub)
        ts_out[tt] = {
            "n": nt,
            "early03_acc": float(e_ok / max(e_tot, 1)),
            "early03_prev_rate": float(e_prev / max(e_tot, 1)),
            "pre_false_rate": float(pf / max(ptot, 1)),
            "d1": float(np.mean(d1s)), "m1": float(m1 / nt),
            "d2": float(np.mean(d2s)), "m2": float(m2 / nt),
        }
    bg_e = ts_out["BG_to_FG"]["early03_acc"] if ts_out["BG_to_FG"] is not None else None
    fg_e = ts_out["FG_to_BG"]["early03_acc"] if ts_out["FG_to_BG"] is not None else None
    mean_e = 0.5 * (bg_e + fg_e) if (bg_e is not None and fg_e is not None) else None
    return {
        "macro_f1_19": float(np.mean(f1s)),
        "nll": nll,
        "stable_acc": float(np.mean(pred[stable] == y[stable])) if stable.any() else None,
        "seg_f1_10_nobg": s2._seg_f1(ps_nb, meta["gs_nobg"], 0.10),
        "seg_f1_25_nobg": s2._seg_f1(ps_nb, meta["gs_nobg"], 0.25),
        "seg_f1_50_nobg": s2._seg_f1(ps_nb, meta["gs_nobg"], 0.50),
        "edit_nobg": s2._edit(ps_nb, meta["gs_nobg"]),
        "false_changes_per_1k_stable": fp1k,
        "mean_early03_acc": mean_e,
        "tstats": ts_out,
    }


def score_pf_candidate(m_map: dict[str, np.ndarray], b: float, pf_parts: list[str],
                       y_map: dict, meta_map: dict) -> dict:
    """Compute policy_fit aggregate metrics across participants for selection."""
    f1s, s50s, fp1ks, bg_e, fg_e, bg_p, fg_p = [], [], [], [], [], [], []
    for p in pf_parts:
        m = m_map[p]
        lp = np.log(np.maximum(m, EPS))
        if b != 0.0:
            lp[:, 0] += b
        pred = np.argmax(lp, axis=1)
        y = y_map[p]
        meta = meta_map[p]
        f1s.append(_macro_f1_19_fast(pred, y))
        s50s.append(s2._seg_f1(s2._segments(pred, True), meta["gs_nobg"], 0.50))
        stable = meta["stable"]
        T = len(y)
        pred_ch = np.zeros(T, dtype=bool)
        if T > 1:
            pred_ch[1:] = pred[1:] != pred[:-1]
        fp1ks.append(float(1000.0 * pred_ch[stable].sum() / max(int(stable.sum()), 1)))
        # Transitions
        for tt, elst, plst in (("BG_to_FG", bg_e, bg_p), ("FG_to_BG", fg_e, fg_p)):
            sub = [x for x in meta["trans"] if x[5] == tt]
            if not sub:
                continue
            e_ok = e_tot = pf_cnt = p_tot = 0
            for c, py, ny, nxt, prv, _ in sub:
                end4 = min(nxt, c + 4)
                if end4 > c:
                    e_ok += int(np.sum(pred[c:end4] == ny))
                    e_tot += int(end4 - c)
                p0 = max(prv, c - 4)
                if c > p0:
                    spre = pred[p0:c]
                    pf_cnt += int(np.sum(spre > 0)) if tt == "BG_to_FG" else int(np.sum(spre == 0))
                    p_tot += int(c - p0)
            elst.append(float(e_ok / max(e_tot, 1)))
            plst.append(float(pf_cnt / max(p_tot, 1)))
    m_bg_e = float(np.mean(bg_e)) if bg_e else 0.0
    m_fg_e = float(np.mean(fg_e)) if fg_e else 0.0
    return {
        "macro_f1_19": float(np.mean(f1s)),
        "seg_f1_50_nobg": float(np.mean(s50s)),
        "false_changes_per_1k_stable": float(np.mean(fp1ks)),
        "bg2fg_early03_acc": m_bg_e,
        "fg2bg_early03_acc": m_fg_e,
        "mean_early03_acc": 0.5 * (m_bg_e + m_fg_e),
        "bg2fg_pre_false_rate": float(np.mean(bg_p)) if bg_p else 0.0,
        "fg2bg_pre_false_rate": float(np.mean(fg_p)) if fg_p else 0.0,
    }


def select_operating_points(input_key: str, pf_probs_map: dict, pf_pI: dict,
                            pf_sF: dict, pf_sH: dict, pf_sJ: dict,
                            pf_parts: list[str], y_map: dict, meta_map: dict):
    """Select sel_f1, sel_seg50, sel_early_constrained on policy_fit IID ONLY.

    Deterministic tie-breaking matches CMJ_PBS2B2_PROTOCOL_FROZEN.json.
    Reports infeasible selections explicitly without relaxing constraints.
    """
    all_grid = {}
    for m in DEPLOY_METHODS:
        rows = []
        for params in MEM_CFGS[m]:
            m_map = {p: apply_memory(m, params, pf_probs_map[p], pf_pI[p], pf_sF[p], pf_sH[p], pf_sJ[p]) for p in pf_parts}
            for b in BG_GRID:
                sc = score_pf_candidate(m_map, b, pf_parts, y_map, meta_map)
                rows.append({"params": list(params), "b": float(b), **sc})
        all_grid[m] = rows

    def key_f1(r):
        return (-r["macro_f1_19"], -r["mean_early03_acc"], r["false_changes_per_1k_stable"],
                abs(r["b"]), repr(tuple(r["params"])), r["b"])

    def key_seg50(r):
        return (-r["seg_f1_50_nobg"], -r["macro_f1_19"], r["false_changes_per_1k_stable"],
                abs(r["b"]), repr(tuple(r["params"])), r["b"])

    def key_early(r):
        return (-r["mean_early03_acc"], -r["macro_f1_19"], r["false_changes_per_1k_stable"],
                abs(r["b"]), repr(tuple(r["params"])), r["b"])

    sel_f1 = {}
    sel_seg50 = {}
    for m in DEPLOY_METHODS:
        sel_f1[m] = {"feasible": True, **min(all_grid[m], key=key_f1)}
        sel_seg50[m] = {"feasible": True, **min(all_grid[m], key=key_seg50)}

    # Reference fixed EMA A selected by sel_f1 on the same (rot, seed) policy_fit IID trace
    ref_A = sel_f1["A"]
    f1_min = ref_A["macro_f1_19"] - 0.01
    fp_max = 1.10 * ref_A["false_changes_per_1k_stable"]
    pbg_max = ref_A["bg2fg_pre_false_rate"] + 0.02
    pfg_max = ref_A["fg2bg_pre_false_rate"] + 0.02

    sel_early = {}
    for m in DEPLOY_METHODS:
        feas = []
        best_viol = None
        for r in all_grid[m]:
            v_f1 = max(0.0, f1_min - r["macro_f1_19"])
            v_fp = max(0.0, r["false_changes_per_1k_stable"] - fp_max)
            v_pbg = max(0.0, r["bg2fg_pre_false_rate"] - pbg_max)
            v_pfg = max(0.0, r["fg2bg_pre_false_rate"] - pfg_max)
            is_f = (v_f1 == 0.0 and v_fp == 0.0 and v_pbg == 0.0 and v_pfg == 0.0)
            if is_f:
                feas.append(r)
            else:
                norm_v = v_f1 * 100.0 + v_fp + v_pbg * 50.0 + v_pfg * 50.0
                if best_viol is None or norm_v < best_viol["score"]:
                    best_viol = {
                        "score": norm_v,
                        "params": r["params"], "b": r["b"],
                        "v_f1": v_f1, "v_fp1k": v_fp, "v_pre_bg2fg": v_pbg, "v_pre_fg2bg": v_pfg,
                    }
        if feas:
            sel_early[m] = {"feasible": True, "n_feasible": len(feas), "n_total": len(all_grid[m]), **min(feas, key=key_early)}
        else:
            sel_early[m] = {
                "feasible": False, "n_feasible": 0, "n_total": len(all_grid[m]),
                "params": None, "b": None, "best_violation": best_viol,
            }

    constraints = {
        "ref_A_params": ref_A["params"], "ref_A_b": ref_A["b"],
        "ref_A_macro_f1_19": ref_A["macro_f1_19"],
        "ref_A_fp1k": ref_A["false_changes_per_1k_stable"],
        "ref_A_bg2fg_pre": ref_A["bg2fg_pre_false_rate"],
        "ref_A_fg2bg_pre": ref_A["fg2bg_pre_false_rate"],
        "f1_min": f1_min, "fp_max": fp_max, "pbg_max": pbg_max, "pfg_max": pfg_max,
    }
    return {"sel_f1": sel_f1, "sel_seg50": sel_seg50, "sel_early_constrained": sel_early,
            "constraints": constraints, "grid": all_grid}


def load_or_reconstruct_s2b1(rot: int, seed: int, h_map, zI_map, v_map, y_map,
                             tr_parts, pf_parts, s2_prev, device: torch.device):
    """Load saved S2B1 checkpoint (or reconstructed cache), else deterministically replay S2B1 training."""
    for cpath in (os.path.join(S2_CKPT, f"rot{rot}_seed{seed}.pt"),
                  os.path.join(CKPT_OUT, f"rot{rot}_seed{seed}.pt")):
        if os.path.exists(cpath):
            ck = torch.load(cpath, map_location="cpu", weights_only=False)
            f_src = s2.SourceFusionHead().to(device); f_src.load_state_dict(ck["f_src"]); f_src.eval()
            m_H = s2.ECEPNet().to(device); m_H.load_state_dict(ck["m_H"]); m_H.eval()
            m_J = s2.ECEPNet().to(device); m_J.load_state_dict(ck["m_J"]); m_J.eval()
            m_F = s2.SurvivalGate().to(device); m_F.load_state_dict(ck["m_F"]); m_F.eval()
            return f_src, m_F, m_H, m_J, ck["T_I"], ck["T_IV"], os.path.basename(os.path.dirname(cpath))

    # Exact deterministic replay of S2B1 training (identical to pbs2b1r_run.py)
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
        f_src.train()
        perm = torch.as_tensor(rng.permutation(tr_cat_h.shape[0]), dtype=torch.long, device=device)
        for a in range(0, tr_cat_h.shape[0], 512):
            idx = perm[a:a + 512]; opt_s.zero_grad()
            F.cross_entropy(f_src(tr_cat_h[idx], tr_cat_v[idx]), tr_cat_y[idx]).backward(); opt_s.step()
        f_src.eval()
        with torch.no_grad():
            pf_lg = f_src(pf_cat_h, pf_cat_v).cpu().numpy().astype(np.float64)
            nll = float(-np.mean(s2.log_softmax64(pf_lg)[np.arange(len(pf_cat_y)), pf_cat_y]))
        if nll < best_s_nll:
            best_s_nll = nll; best_s_sd = {k: v.detach().cpu().clone() for k, v in f_src.state_dict().items()}
    f_src.load_state_dict({k: v.to(device) for k, v in best_s_sd.items()}); f_src.eval()
    T_I = s2_prev["selected"]["T_I"]; T_IV = s2_prev["selected"]["T_IV"]
    all_p_list = tr_parts + pf_parts
    p_off = {}; cur = 0
    for p in all_p_list:
        p_off[p] = cur; cur += len(y_map[p])
    cat_h = torch.cat([h_map[p] for p in all_p_list], dim=0)
    cat_y = np.concatenate([y_map[p] for p in all_p_list])

    def bp(parts):
        ps, us, ts, ds, nb = [], [], [], [], []
        for p in parts:
            y = y_map[p]; Tp = len(y); cp = np.zeros(Tp, np.int64)
            if Tp > 1:
                cp[1:] = np.cumsum(y[1:] != y[:-1])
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
    for i in range(len(tr_rel)):
        buckets[(tr_p[i], int(tr_d[i]), int(tr_yt[i]))].append(i)
    for idxs in buckets.values():
        if len(idxs) > 1:
            ai = np.asarray(idxs, np.int64); tr_rel_shuf[ai] = tr_rel[rng_sh.permutation(ai)]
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
            net.train()
            ei = np.concatenate([rr.choice(ai, size=5000, replace=(len(ai) < 5000)) for ai in age_idx]); rr.shuffle(ei)
            for a in range(0, len(ei), 1024):
                sl = ei[a:a + 1024]; ug = torch.as_tensor(tr_ug[sl], device=device); tg = torch.as_tensor(tr_tg[sl], device=device)
                dn = torch.as_tensor((tr_d[sl].astype(np.float32) / 8.0)[:, None], device=device)
                cj = torch.as_tensor(tr_yt[sl], device=device); rl = torch.as_tensor(rel_arr[sl], device=device)
                fg_lg, bg_lg = net.forward_pair(cat_h[ug], cat_h[tg], dn, cj)
                mfg = cj > 0; mbg = ~mfg; loss = torch.tensor(0.0, device=device)
                if mfg.any():
                    loss = loss + F.cross_entropy(fg_lg[mfg], rl[mfg], reduction="sum")
                if mbg.any():
                    loss = loss + F.cross_entropy(bg_lg[mbg], rl[mbg], reduction="sum")
                opt.zero_grad(); (loss / len(sl)).backward(); opt.step()
            net.eval()
            with torch.no_grad():
                fg_lg, bg_lg = net.forward_pair(cat_h[pf_ug_t], cat_h[pf_tg_t], pf_dn_t, pf_yt_t)
                mfg = pf_yt_t > 0; mbg = ~mfg; vl = 0.0
                if mfg.any():
                    vl += float(F.cross_entropy(fg_lg[mfg], pf_rel_t[mfg], reduction="sum").item())
                if mbg.any():
                    vl += float(F.cross_entropy(bg_lg[mbg], pf_rel_t[mbg], reduction="sum").item())
                vl /= len(pf_sub)
            if vl < bl:
                bl = vl; bsd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        net.load_state_dict({k: v.to(device) for k, v in bsd.items()}); net.eval()
        return net, bsd

    m_H, sd_H = tecep(tr_rel, 1)
    m_J, sd_J = tecep(tr_rel_shuf, 2)
    torch.manual_seed(seed * 10 + 3); m_F = s2.SurvivalGate().to(device)
    opt_F = torch.optim.AdamW(m_F.parameters(), lr=1e-3, weight_decay=1e-4)
    rrF = np.random.Generator(np.random.PCG64(np.random.SeedSequence([3, rot, seed])))
    bl, sd_F = float("inf"), None
    for ep in range(1, 21):
        m_F.train()
        ei = np.concatenate([rrF.choice(ai, size=5000, replace=(len(ai) < 5000)) for ai in age_idx]); rrF.shuffle(ei)
        for a in range(0, len(ei), 1024):
            sl = ei[a:a + 1024]
            loss = F.binary_cross_entropy_with_logits(
                m_F(cat_h[torch.as_tensor(tr_ug[sl], device=device)],
                    cat_h[torch.as_tensor(tr_tg[sl], device=device)],
                    torch.as_tensor((tr_d[sl].astype(np.float32) / 8.0)[:, None], device=device)),
                torch.as_tensor(tr_nob[sl], device=device))
            opt_F.zero_grad(); loss.backward(); opt_F.step()
        m_F.eval()
        with torch.no_grad():
            vl = float(F.binary_cross_entropy_with_logits(m_F(cat_h[pf_ug_t], cat_h[pf_tg_t], pf_dn_t), pf_nob_t).item())
        if vl < bl:
            bl = vl; sd_F = {k: v.detach().cpu().clone() for k, v in m_F.state_dict().items()}
    m_F.load_state_dict({k: v.to(device) for k, v in sd_F.items()}); m_F.eval()

    # Save reconstructed checkpoint atomically
    tmp_p = os.path.join(CKPT_OUT, f"rot{rot}_seed{seed}.pt.tmp")
    fin_p = os.path.join(CKPT_OUT, f"rot{rot}_seed{seed}.pt")
    torch.save({
        "rot": rot, "seed": seed, "T_I": T_I, "T_IV": T_IV,
        "f_src": best_s_sd, "m_F": sd_F, "m_H": sd_H, "m_J": sd_J,
    }, tmp_p)
    os.replace(tmp_p, fin_p)
    return f_src, m_F, m_H, m_J, T_I, T_IV, "reconstructed_s2b1"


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
    s2_prev = json.load(open(os.path.join(S2_EVAL, f"rot{rot}_seed{seed}.json")))

    # 1. Extract frozen IMU hidden states & logits
    m_imu = s2.FrozenIMU().to(device)
    m_imu.load_state_dict(torch.load(os.path.join(s2.IMU_CKPT, f"method1_rotation{rot}_seed{seed}.pt"), map_location="cpu", weights_only=False)["state_dict"])
    m_imu.eval()
    h_map, zI_map, v_map, y_map, meta_map = {}, {}, {}, {}, {}
    with torch.no_grad():
        for p in tr_parts + pf_parts + ev_parts:
            xi = torch.as_tensor(np.asarray(np.load(os.path.join(s2.STD_DIR, f"rotation{rot}", f"{p}_inertial.npy")), np.float32), device=device)
            xv = torch.as_tensor(np.asarray(np.load(os.path.join(s2.STD_DIR, f"rotation{rot}", f"{p}_visual.npy")), np.float32), device=device)
            h, zI = m_imu.extract(xi)
            h_map[p] = h.detach(); zI_map[p] = zI.detach().cpu().numpy().astype(np.float64); v_map[p] = xv
            y = s2.load_labels_raw(ann_db, p, int(xi.shape[0])); y_map[p] = y; meta_map[p] = s2.prep_meta(y)

    # 2. Reuse S2B1 F/H/J checkpoints or deterministically reconstruct
    f_src, m_F, m_H, m_J, T_I, T_IV, ckpt_src = load_or_reconstruct_s2b1(
        rot, seed, h_map, zI_map, v_map, y_map, tr_parts, pf_parts, s2_prev, device
    )

    # Extract calibrated posteriors for policy_fit and evaluation
    log_pI, pI, log_pIV, logL = {}, {}, {}, {}
    with torch.no_grad():
        for p in pf_parts + ev_parts:
            zIV = f_src(h_map[p], v_map[p]).cpu().numpy().astype(np.float64)
            lpi = s2.log_softmax64(zI_map[p] / T_I)
            lpv = s2.log_softmax64(zIV / T_IV)
            log_pI[p] = lpi; pI[p] = np.exp(lpi); log_pIV[p] = lpv; logL[p] = lpv - lpi

    # Helper to compute raw S2B1 F, H, J predictions for a participant and delay trace
    def compute_FHJ_raw(p: str, dl: np.ndarray):
        T = len(dl); u = s2.newest_arrived_u(dl); has = u >= 0; us = np.maximum(u, 0)
        d = np.where(has, np.arange(T) - u, 0).astype(np.int64)
        lpi_t = log_pI[p]; pi_t = pI[p]
        lpv_u = np.where(has[:, None], log_pIV[p][us], lpi_t)
        ll_u = np.where(has[:, None], logL[p][us], 0.0)
        d0 = np.flatnonzero(has & (d == 0)); vt = np.flatnonzero(has & (d > 0))
        lpF = lpi_t.copy()
        if d0.size:
            lpF[d0] = lpv_u[d0]
        if vt.size:
            with torch.no_grad():
                gf = torch.sigmoid(m_F(h_map[p][torch.as_tensor(u[vt], device=device)],
                                       h_map[p][torch.as_tensor(vt, device=device)],
                                       torch.as_tensor((d[vt].astype(np.float32) / 8.0)[:, None], device=device))).cpu().numpy().astype(np.float64)[:, None]
            lpF[vt] = s2.log_softmax64(lpi_t[vt] + gf * ll_u[vt])
        lpH, _ = s2.infer_ecep_seq(m_H, h_map[p], u, lpi_t, logL[p], pi_t, device)
        lpJ, _ = s2.infer_ecep_seq(m_J, h_map[p], u, lpi_t, logL[p], pi_t, device)
        return lpF, lpH, lpJ, u

    # 3. Compute deployable event signals sF, sH, sJ ONCE per participant (pf + ev)
    t_sig0 = time.perf_counter()
    sF_map, sH_map, sJ_map = {}, {}, {}
    for p in pf_parts + ev_parts:
        sF_map[p], sH_map[p], sJ_map[p] = compute_deployable_signals(h_map[p], pI[p], m_F, m_H, m_J, device)
    sig_elapsed_s = time.perf_counter() - t_sig0

    # Deployable event signal diagnostics on evaluation participants
    ev_sig_diag = {}
    for p in ev_parts:
        ev_sig_diag[p] = score_event_signals({"sH": sH_map[p], "sJ": sJ_map[p], "sF": sF_map[p]}, y_map[p])

    # 4. Precompute policy_fit iid_uniform_0_8 raw F & H probabilities
    pf_H_probs, pf_F_probs = {}, {}
    pf_H_lp, pf_F_lp = {}, {}
    for p in pf_parts:
        dl = s2.eval_delay_trace("iid_uniform_0_8", rot, p, meta_map[p]["T"])
        lpF, lpH, lpJ, _ = compute_FHJ_raw(p, dl)
        pf_F_lp[p] = lpF; pf_H_lp[p] = lpH
        pf_F_probs[p] = np.exp(lpF); pf_H_probs[p] = np.exp(lpH)

    # 5. Matched policy_fit selection for primary H_raw and secondary F_raw
    sel_H = select_operating_points("H_raw", pf_H_probs, pI, sF_map, sH_map, sJ_map, pf_parts, y_map, meta_map)
    sel_F = select_operating_points("F_raw", pf_F_probs, pI, sF_map, sH_map, sJ_map, pf_parts, y_map, meta_map)

    # 6. Verify historical S2B1 parity BEFORE finalizing evaluation + score all 7 regimes
    max_s2b1_diff = 0.0
    metrics_H = {}
    metrics_F = {}
    mem_latency_s = 0.0
    oracle_map = {p: compute_oracle_no_boundary(y_map[p]) for p in ev_parts}

    for reg in s2.REGIMES:
        metrics_H[reg] = {}
        metrics_F[reg] = {}
        for p in ev_parts:
            dl = s2.eval_delay_trace(reg, rot, p, meta_map[p]["T"])
            lpF, lpH, lpJ, u_idx = compute_FHJ_raw(p, dl)
            # Check exact S2B1 parity on raw F, H, J
            for tag, lp in (("F_raw", lpF), ("H_raw", lpH), ("J_raw", lpJ)):
                f1_cur = _macro_f1_19_fast(np.argmax(lp, axis=1), y_map[p])
                f1_old = s2_prev["metrics"][reg][p][tag]["macro_f1_19"]
                max_s2b1_diff = max(max_s2b1_diff, abs(f1_cur - f1_old))

            for input_tag, lp_in, sel_obj, dst in (
                ("H", lpH, sel_H, metrics_H[reg]),
                ("F", lpF, sel_F, metrics_F[reg]),
            ):
                p_in = np.exp(lp_in)
                md = {}
                # Raw input baseline (no memory, b=0)
                md["raw_in"] = score_full(p_in, 0.0, y_map[p], meta_map[p])
                # Full fixed EMA A grid (raw b=0) for descriptive reference
                for g in GAMMAS_A:
                    md[f"A_g{g}_b0"] = score_full(fixed_ema(p_in, g), 0.0, y_map[p], meta_map[p])
                # All 3 selected operating points for deployable A..I
                for op_name in ("sel_f1", "sel_seg50", "sel_early_constrained"):
                    for m in DEPLOY_METHODS:
                        entry = sel_obj[op_name][m]
                        if not entry["feasible"]:
                            md[f"{m}__{op_name}"] = None
                            continue
                        t_m0 = time.perf_counter()
                        m_pr = apply_memory(m, tuple(entry["params"]), p_in, pI[p], sF_map[p], sH_map[p], sJ_map[p])
                        if reg == "fixed4" and input_tag == "H":
                            mem_latency_s += (time.perf_counter() - t_m0)
                        md[f"{m}__{op_name}"] = score_full(m_pr, float(entry["b"]), y_map[p], meta_map[p])
                # Oracle J (diagnostic only, never used for selection or deployment)
                for L in L_GRID:
                    for lm in LAM_GRID:
                        mj = apply_memory("J", (L, lm, 1), p_in, pI[p], sF_map[p], sH_map[p], sJ_map[p], oracle_no_b=oracle_map[p])
                        md[f"J_oracle_L{L}_lam{lm}_b0"] = score_full(mj, 0.0, y_map[p], meta_map[p])
                dst[p] = md

            # Save seed 42 replay .npz for zero-import verifier (all rotations, fixed0/fixed4/iid_uniform_0_8)
            if seed == 42 and reg in ("fixed0", "fixed4", "iid_uniform_0_8"):
                np.savez_compressed(
                    os.path.join(REPLAY_OUT, f"rot{rot}_{p}_{reg}.npz"),
                    y=y_map[p], delays=dl, u_idx=u_idx,
                    pI=pI[p].astype(np.float32),
                    lp_F=lpF.astype(np.float32),
                    lp_H=lpH.astype(np.float32),
                    lp_J=lpJ.astype(np.float32),
                    sF=sF_map[p].astype(np.float32),
                    sH=sH_map[p].astype(np.float32),
                    sJ=sJ_map[p].astype(np.float32),
                )

    if seed == 42:
        for p in pf_parts:
            np.savez_compressed(
                os.path.join(REPLAY_OUT, f"pf_rot{rot}_{p}_iid.npz"),
                y=y_map[p],
                pI=pI[p].astype(np.float32),
                lp_F=pf_F_lp[p].astype(np.float32),
                lp_H=pf_H_lp[p].astype(np.float32),
                sF=sF_map[p].astype(np.float32),
                sH=sH_map[p].astype(np.float32),
                sJ=sJ_map[p].astype(np.float32),
            )

    # Assert historical parity (tolerance 1e-4 for float32/64 replay across nodes)
    if max_s2b1_diff > 1e-4:
        raise RuntimeError(f"Historical S2B1 parity FAILED on rot={rot} seed={seed}: max_diff={max_s2b1_diff:.3e}")

    def strip_grid(sel_obj):
        return {k: v for k, v in sel_obj.items() if k != "grid"}

    rec = {
        "rot": rot, "seed": seed, "ckpt_src": ckpt_src,
        "elapsed_sec": time.perf_counter() - t0,
        "sig_elapsed_sec": sig_elapsed_s,
        "mem_latency_fixed4_H_sec": mem_latency_s,
        "max_s2b1_macro_f1_diff": max_s2b1_diff,
        "sel_H": strip_grid(sel_H),
        "sel_F": strip_grid(sel_F),
        "ev_sig_diag": ev_sig_diag,
        "metrics_H": metrics_H,
        "metrics_F": metrics_F,
    }
    tmp_j = out_json + ".tmp"
    with open(tmp_j, "w") as f:
        json.dump(rec, f)
    os.replace(tmp_j, out_json)
    print(f"  DONE rot={rot} seed={seed} ckpt={ckpt_src} elapsed={rec['elapsed_sec']:.1f}s sig={sig_elapsed_s:.1f}s s2b1_diff={max_s2b1_diff:.2e}", flush=True)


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
    print(f"[PB-S2B2 shard {args.shard}/{args.num_shards}] {len(mine)} configs on {device}", flush=True)
    for r, s in mine:
        run_config(r, s, ann_db, device)


if __name__ == "__main__":
    main()
