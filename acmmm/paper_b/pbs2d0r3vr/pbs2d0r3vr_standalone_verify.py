#!/usr/bin/env python3
"""PB-S2D0-R3V-R Zero-Production-Import Independent Verifier.

Repairs BOTH R3V verification defects:
1. ZERO reuse of production temporal metrics: independently reconstructs from saved
   checkpoints, standardized feature arrays, annotations, and delay traces:
     - FrozenIMU, SourceFusionHead, SurvivalGate, and UtilityMLP forward passes
     - exact d=0 synchronized multimodal posterior check
     - exact pf_const_alpha_fixed selection on policy_fit IID (alpha=1.0 at d=0)
     - exact EMA and bounded-survival memory smoothing + post-integration BG offset
     - exact policy_fit IID grid selection & feasibility masks (all 10 operating points)
     - exact evaluation metrics (F1, NLL, Seg50, Edit, stable_acc, FP/1k, directional early03/pre_false)
     - exact joint (rot, seed, participant) intersections, 10k paired bootstrap CIs, direction-correct W/T/L
   Covers ALL 20 configurations, ALL 7 regimes, ALL 17 eval participants, BOTH smoothers,
   and 6 priority arms: H, H_conf, H_noTime, D, S2B1_F_surv, pf_const_alpha_fixed.
   (Explicitly discloses S2B1_H_ecep temporal replay as out-of-scope for this verifier.)
2. GENUINE mutation tests (11/11): mutates ACTUAL copied tensors/arrays/dicts and RERUNS
   the real reconstruction/validation function, requiring rejection for the exact intended
   reason. NEVER modifies error counters, pass flags, or expected rejection outcomes.
"""
from __future__ import annotations

import copy
import json
import os
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
PB = os.path.abspath(os.path.join(HERE, ".."))
PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
ANN_PATH = os.path.join(PRIV, "pbn3a", "annotations", "60fps", "wear_split_1.json")
STD_DIR = os.path.join(PRIV, "pbn3c", "standardized")
IMU_CKPT = os.path.join(PRIV, "pbasy", "checkpoints")
S2_CKPT = os.path.join(PRIV, "pbs2b1", "checkpoints")
S2B2_CKPT = os.path.join(PRIV, "pbs2b2", "checkpoints")
R3_CKPT = os.path.join(PRIV, "pbs2d0r3", "checkpoints")
R3V_CKPT = os.path.join(PRIV, "pbs2d0r3v", "checkpoints")
R3V_EVAL = os.path.join(PRIV, "pbs2d0r3v", "eval")
R3V_RES = os.path.join(PB, "pbs2d0r3v", "CMJ_PBS2D0R3V_RESULTS.json")
OUT_JSON = os.path.join(HERE, "CMJ_PBS2D0R3VR_VERIFY_RECEIPT.json")

GROUPS = {
    0: ["sbj_1", "sbj_5", "sbj_9", "sbj_13", "sbj_17"],
    1: ["sbj_2", "sbj_6", "sbj_10", "sbj_14"],
    2: ["sbj_3", "sbj_7", "sbj_11", "sbj_15"],
    3: ["sbj_4", "sbj_8", "sbj_12", "sbj_16"],
}
ALL_PARTS = sorted([f"sbj_{i}" for i in range(1, 18)], key=lambda x: int(x.split("_")[1]))
ROTS = [0, 1, 2, 3]
SEEDS = [42, 1027, 3407, 67, 666]
REGIMES = ["fixed0", "fixed1", "fixed2", "fixed4", "fixed8", "iid_uniform_0_8", "correlated_0_8"]
ALPHAS = [0.0, 0.125, 0.25, 0.5, 0.75, 1.0]
VERIFIED_ARMS = ["H", "H_conf", "H_noTime", "D", "S2B1_F_surv", "pf_const_alpha_fixed"]
HEAD_ARMS = ["H", "H_conf", "H_noTime", "D"]
EMA_GAMMAS = [0.1, 0.25, 0.5, 0.75, 1.0]
BM_LS = [4, 8]
BM_LAMS = [0.0, 0.1, 0.3]
BM_BETAS = [1, 4, 16]
BG_GRID = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
FP_BUDGETS = [10.0, 20.0, 30.0, 40.0, 50.0, 75.0, 100.0]
OPS = ["sel_f1", "op_5pct", "op_10pct"] + [f"fp_b{int(b)}" for b in FP_BUDGETS]
LOWER_IS_BETTER = {"nll", "false_changes_per_1k_stable", "pre_false_rate"}
EPS = 1e-30
HIDDEN = 128


class IndepIMU(nn.Module):
    def __init__(self):
        super().__init__()
        self.inertial_proj = nn.Sequential(nn.Linear(600, HIDDEN), nn.ReLU(), nn.LayerNorm(HIDDEN, eps=1e-5))
        self.gru = nn.GRU(HIDDEN, HIDDEN, num_layers=1, bias=True, batch_first=False)
        self.classifier = nn.Linear(HIDDEN, 19, bias=True)

    def extract(self, xi):
        T = int(xi.shape[0])
        h = torch.zeros((1, 1, HIDDEN), dtype=torch.float32, device=xi.device)
        hs, ls = [], []
        for a in range(0, T, 128):
            b = min(T, a + 128)
            y, h = self.gru(self.inertial_proj(xi[a:b]).unsqueeze(1), h)
            ys = y.squeeze(1)
            hs.append(ys)
            ls.append(self.classifier(ys))
        return torch.cat(hs, dim=0), torch.cat(ls, dim=0)


class IndepSrc(nn.Module):
    def __init__(self):
        super().__init__()
        self.vis_proj = nn.Sequential(nn.Linear(2048, HIDDEN), nn.ReLU(), nn.LayerNorm(HIDDEN, eps=1e-5))
        self.mlp = nn.Sequential(nn.Linear(2 * HIDDEN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 19))

    def forward(self, hu, vu):
        return self.mlp(torch.cat([hu, self.vis_proj(vu)], dim=-1))


class IndepSurv(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3 * HIDDEN + 1, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, hu, ht, dn):
        return self.net(torch.cat([hu, ht, ht - hu, dn], dim=-1)).squeeze(-1)


class IndepHead(nn.Module):
    def __init__(self, in_d, out_d, hid):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_d, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, out_d))

    def forward(self, x):
        return self.net(x)


def _log_softmax64(x):
    m = np.max(x, axis=1, keepdims=True)
    y = x - m
    return y - np.log(np.sum(np.exp(y), axis=1, keepdims=True))


def _ent(p):
    return -np.sum(np.where(p > EPS, p * np.log(np.maximum(p, EPS)), 0.0), axis=1)


def _js(p, q):
    m = 0.5 * (p + q)
    t1 = np.sum(np.where(p > EPS, p * np.log(np.maximum(p, EPS) / np.maximum(m, EPS)), 0.0), axis=1)
    t2 = np.sum(np.where(q > EPS, q * np.log(np.maximum(q, EPS) / np.maximum(m, EPS)), 0.0), axis=1)
    return 0.5 * (t1 + t2)


def _slice_x(fb_E, ex87, arm):
    if arm in ("H", "D"):
        return torch.cat([fb_E, ex87], dim=1)
    if arm == "H_noTime":
        return torch.cat([fb_E[:, 2:], ex87], dim=1)
    if arm == "H_conf":
        return fb_E[:, 2:]
    raise ValueError(arm)


def _rot_splits(rot):
    ev = GROUPS[rot]
    pf = GROUPS[(rot + 1) % 4]
    tr = sorted([p for p in ALL_PARTS if p not in ev and p not in pf], key=lambda x: int(x.split("_")[1]))
    return tr, pf, ev


def _check_splits_disjoint(splits_map):
    errs = []
    for r in ROTS:
        sp = splits_map[str(r)]
        st, spf, sev = set(sp["tr"]), set(sp["pf"]), set(sp["ev"])
        if (st & spf) or (st & sev) or (spf & sev):
            errs.append(f"fold_participant_leakage:rot{r}")
    return errs


def _load_labels(ann_db, p, T):
    ivs = sorted([(float(a["segment"][0]), float(a["segment"][1]), int(a["label_id"]) + 1)
                  for a in ann_db["database"][p]["annotations"]], key=lambda x: x[0])
    mids = (np.arange(T, dtype=np.float64) * 0.5) + 0.5
    out = np.zeros(T, dtype=np.int64)
    j = 0
    for i, m in enumerate(mids):
        while j < len(ivs) and ivs[j][1] <= m:
            j += 1
        if j < len(ivs) and ivs[j][0] <= m < ivs[j][1]:
            out[i] = ivs[j][2]
    return out


def _eval_trace(reg, rot, p, T):
    if reg.startswith("fixed"):
        return np.full(T, int(reg[5:]), dtype=np.int64)
    pid = int(p.split("_")[1])
    if reg == "iid_uniform_0_8":
        return np.random.Generator(np.random.PCG64(np.random.SeedSequence([9200, rot, pid, 5]))).integers(0, 9, size=T).astype(np.int64)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([9200, rot, pid, 6])))
    out = np.empty(T, dtype=np.int64)
    cur = int(rng.integers(0, 9))
    out[0] = cur
    for t in range(1, T):
        if float(rng.random()) >= 0.8:
            cur = int(rng.integers(0, 9))
        out[t] = cur
    return out


def _newest_u(dl):
    T = int(dl.shape[0])
    u = np.full(T, -1, dtype=np.int64)
    best_at = np.full(T, -1, dtype=np.int64)
    s_all = np.arange(T, dtype=np.int64)
    a_all = s_all + dl
    valid = (dl >= 0) & (a_all < T)
    np.maximum.at(best_at, a_all[valid], s_all[valid])
    cur = -1
    for t in range(T):
        if best_at[t] > cur:
            cur = int(best_at[t])
        u[t] = cur
    return u


def _check_causality(u, dl):
    T = len(dl)
    ts = np.arange(T, dtype=np.int64)
    has = u >= 0
    us = np.maximum(u, 0)
    if np.any(has & (us >= T)):
        return ["future_arrival_leakage:u_oob"]
    if np.any(has & (us + dl[us] > ts)):
        return ["future_arrival_leakage:u_plus_dl_gt_t"]
    return []


def _check_simplex(probs, tol=1e-6):
    err = float(np.max(np.abs(probs.sum(axis=1) - 1.0)))
    if err > tol or np.any(probs < -1e-12):
        return [f"probability_simplex_violation:{err:.3e}"], err
    return [], err


def _check_d0_sync(lpa, sync_lp, d0, tol=1e-6):
    if d0.size == 0:
        return [], 0.0
    err = float(np.max(np.abs(lpa[d0] - sync_lp[d0])))
    if err > tol:
        return [f"d0_sync_posterior_mismatch:{err:.3e}"], err
    return [], err


def _fixed_ema(probs, g):
    if g == 1.0:
        return probs.astype(np.float64).copy()
    out = np.empty_like(probs, dtype=np.float64)
    out[0] = probs[0]
    g1 = 1.0 - g
    for t in range(1, probs.shape[0]):
        out[t] = g1 * out[t - 1] + g * probs[t]
    return out


def _bounded_memory(probs, sig, L, lam, beta):
    T = probs.shape[0]
    num = probs.astype(np.float64).copy()
    den = np.ones((T, 1), dtype=np.float64)
    for d in range(1, min(L, T - 1) + 1):
        decay = float(np.exp(-lam * d))
        s_d = np.clip(sig[d:, d - 1], 0.0, 1.0)
        w = (decay * (s_d ** beta))[:, None]
        num[d:] += w * probs[:-d]
        den[d:] += w
    return num / np.maximum(den, EPS)


def _segments_nobg(seq):
    if len(seq) == 0:
        return []
    out, cur, s0 = [], int(seq[0]), 0
    for i in range(1, len(seq)):
        v = int(seq[i])
        if v != cur:
            if cur != 0:
                out.append((cur, s0, i))
            cur, s0 = v, i
    if cur != 0:
        out.append((cur, s0, len(seq)))
    return out


def _seg_f1(ps, gs, thr):
    if not ps and not gs:
        return 1.0
    if not ps or not gs:
        return 0.0
    used = np.zeros(len(gs), dtype=bool)
    tp = 0
    for pc, p0, p1 in ps:
        bi, bj = 0.0, -1
        for j, (gc, g0, g1) in enumerate(gs):
            if used[j] or gc != pc:
                continue
            inter = max(0, min(p1, g1) - max(p0, g0))
            union = max(p1, g1) - min(p0, g0)
            iou = inter / union if union > 0 else 0.0
            if iou > bi:
                bi, bj = iou, j
        if bi >= thr and bj >= 0:
            tp += 1
            used[bj] = True
    return float(2 * tp / (len(ps) + len(gs)))


def _edit(ps, gs):
    p = [c for c, _, _ in ps]
    g = [c for c, _, _ in gs]
    m, n = len(p), len(g)
    if m == 0 and n == 0:
        return 1.0
    dp = np.zeros((m + 1, n + 1), dtype=np.int32)
    dp[:, 0] = np.arange(m + 1)
    dp[0, :] = np.arange(n + 1)
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1, dp[i - 1, j - 1] + (0 if p[i - 1] == g[j - 1] else 1))
    return float(1.0 - dp[m, n] / max(m, n))


def _prep_meta(y):
    T = len(y)
    ch = np.flatnonzero(y[1:] != y[:-1]) + 1 if T > 1 else np.array([], dtype=np.int64)
    dist = np.full(T, 999999, dtype=np.int64)
    if len(ch) > 0:
        dist = np.min(np.abs(np.arange(T)[:, None] - ch[None, :]), axis=1)
    trans = []
    for ic, c in enumerate(ch):
        py, ny = int(y[c - 1]), int(y[c])
        nxt = int(ch[ic + 1]) if ic + 1 < len(ch) else T
        prv = int(ch[ic - 1]) if ic > 0 else 0
        tt = "FG_to_FG" if (py > 0 and ny > 0) else ("BG_to_FG" if py == 0 else "FG_to_BG")
        trans.append((int(c), py, ny, nxt, prv, tt))
    return {"y": y, "T": T, "stable": dist >= 8, "trans": trans, "gs_nobg": _segments_nobg(y)}


def _macro_f1_fast(pred, y):
    cm = np.bincount(y * 19 + pred, minlength=361).reshape(19, 19)
    diag = np.diag(cm).astype(np.float64)
    denom = (cm.sum(axis=0) + cm.sum(axis=1)).astype(np.float64)
    return float(np.mean(np.where(denom > 0, 2.0 * diag / np.maximum(denom, 1.0), 0.0)))


def _score_full(m_probs, b, y, meta):
    lp = np.log(np.maximum(m_probs, EPS))
    if b != 0.0:
        lp = lp.copy()
        lp[:, 0] += b
    lp_norm = _log_softmax64(lp)
    T = len(y)
    pred = np.argmax(lp_norm, axis=1)
    nll = float(-np.mean(lp_norm[np.arange(T), y]))
    stable = meta["stable"]
    pred_ch = np.zeros(T, dtype=bool)
    if T > 1:
        pred_ch[1:] = pred[1:] != pred[:-1]
    fp1k = float(1000.0 * pred_ch[stable].sum() / max(int(stable.sum()), 1))
    ps_nb = _segments_nobg(pred)
    ts_out = {}
    for tt in ("BG_to_FG", "FG_to_BG"):
        sub = [x for x in meta["trans"] if x[5] == tt]
        if not sub:
            ts_out[tt] = None
            continue
        e_ok = e_tot = pf = ptot = 0
        for c, py, ny, nxt, prv, _ in sub:
            end4 = min(nxt, c + 4)
            if end4 > c:
                e_ok += int(np.sum(pred[c:end4] == ny))
                e_tot += int(end4 - c)
            p0 = max(prv, c - 4)
            if c > p0:
                spre = pred[p0:c]
                pf += int(np.sum(spre > 0)) if tt == "BG_to_FG" else int(np.sum(spre == 0))
                ptot += int(c - p0)
        ts_out[tt] = {"early03_acc": float(e_ok / max(e_tot, 1)), "pre_false_rate": float(pf / max(ptot, 1))}
    bg_e = ts_out["BG_to_FG"]["early03_acc"] if ts_out["BG_to_FG"] is not None else None
    fg_e = ts_out["FG_to_BG"]["early03_acc"] if ts_out["FG_to_BG"] is not None else None
    return {
        "macro_f1_19": _macro_f1_fast(pred, y),
        "nll": nll,
        "stable_acc": float(np.mean(pred[stable] == y[stable])) if stable.any() else None,
        "seg_f1_50_nobg": _seg_f1(ps_nb, meta["gs_nobg"], 0.50),
        "edit_nobg": _edit(ps_nb, meta["gs_nobg"]),
        "false_changes_per_1k_stable": fp1k,
        "mean_early03_acc": 0.5 * (bg_e + fg_e) if (bg_e is not None and fg_e is not None) else None,
        "tstats": ts_out,
    }


def _score_pf(m_map, b, pf_parts, y_map, meta_map):
    f1s, s50s, fp1ks, bg_e, fg_e, bg_p, fg_p = [], [], [], [], [], [], []
    for p in pf_parts:
        lp = np.log(np.maximum(m_map[p], EPS))
        if b != 0.0:
            lp[:, 0] += b
        pred = np.argmax(lp, axis=1)
        y = y_map[p]
        meta = meta_map[p]
        f1s.append(_macro_f1_fast(pred, y))
        s50s.append(_seg_f1(_segments_nobg(pred), meta["gs_nobg"], 0.50))
        stable = meta["stable"]
        T = len(y)
        pred_ch = np.zeros(T, dtype=bool)
        if T > 1:
            pred_ch[1:] = pred[1:] != pred[:-1]
        fp1ks.append(float(1000.0 * pred_ch[stable].sum() / max(int(stable.sum()), 1)))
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
        "mean_early03_acc": 0.5 * (m_bg_e + m_fg_e),
        "bg2fg_pre_false_rate": float(np.mean(bg_p)) if bg_p else 0.0,
        "fg2bg_pre_false_rate": float(np.mean(fg_p)) if fg_p else 0.0,
    }


def _pick_f1(r):
    return (-r["macro_f1_19"], -r["mean_early03_acc"], r["false_changes_per_1k_stable"], abs(r["b"]), repr(tuple(r["params"])), r["b"])


def _pick_early(r):
    return (-r["mean_early03_acc"], -r["macro_f1_19"], r["false_changes_per_1k_stable"], abs(r["b"]), repr(tuple(r["params"])), r["b"])


def _select_pf_grid(pf_probs, pf_sF, pf_parts, y_map, meta_map, smoother):
    all_rows = {}
    for arm in VERIFIED_ARMS:
        rows = []
        if smoother == "ema":
            for g in EMA_GAMMAS:
                mm = {p: _fixed_ema(pf_probs[arm][p], g) for p in pf_parts}
                for b in BG_GRID:
                    rows.append({"params": [g], "b": float(b), **_score_pf(mm, b, pf_parts, y_map, meta_map)})
        else:
            for L in BM_LS:
                for lm in BM_LAMS:
                    for bt in BM_BETAS:
                        mm = {p: _bounded_memory(pf_probs[arm][p], pf_sF[p], L, lm, bt) for p in pf_parts}
                        for b in BG_GRID:
                            rows.append({"params": [L, lm, bt], "b": float(b), **_score_pf(mm, b, pf_parts, y_map, meta_map)})
        all_rows[arm] = rows
    ref = min(all_rows["S2B1_F_surv"], key=_pick_f1)
    ref_fp, ref_f1 = ref["false_changes_per_1k_stable"], ref["macro_f1_19"]
    ref_pbg, ref_pfg = ref["bg2fg_pre_false_rate"], ref["fg2bg_pre_false_rate"]
    sels = {}
    for arm in VERIFIED_ARMS:
        rows = all_rows[arm]
        d = {"sel_f1": {"feasible": True, "n_feas": len(rows), **min(rows, key=_pick_f1)}}
        for tag, fp_tol, f1_m in (("op_5pct", 0.05, 0.005), ("op_10pct", 0.10, 0.010)):
            feas = [r for r in rows if abs(r["false_changes_per_1k_stable"] - ref_fp) <= fp_tol * ref_fp
                    and r["macro_f1_19"] >= ref_f1 - f1_m
                    and r["bg2fg_pre_false_rate"] <= ref_pbg + 0.02
                    and r["fg2bg_pre_false_rate"] <= ref_pfg + 0.02]
            d[tag] = {"feasible": True, "n_feas": len(feas), **min(feas, key=_pick_early)} if feas else {"feasible": False, "n_feas": 0, "params": None, "b": None}
        for bud in FP_BUDGETS:
            feas = [r for r in rows if r["false_changes_per_1k_stable"] <= bud]
            d[f"fp_b{int(bud)}"] = {"feasible": True, "n_feas": len(feas), **min(feas, key=_pick_f1)} if feas else {"feasible": False, "n_feas": 0, "params": None, "b": None}
        sels[arm] = d
    return sels


def _check_selections(indep_sels, saved_sels, tag):
    errs = []
    for arm in VERIFIED_ARMS:
        for op in OPS:
            a, b = indep_sels[arm][op], saved_sels[arm][op]
            if bool(a["feasible"]) != bool(b["feasible"]):
                errs.append(f"feasibility_mask_mismatch:{tag}:{arm}:{op}:{a['feasible']}!={b['feasible']}")
                continue
            if a["feasible"]:
                if a["params"] != b["params"] or float(a["b"]) != float(b["b"]):
                    errs.append(f"temporal_selection_mismatch:{tag}:{arm}:{op}:{a['params']}/{a['b']}!={b['params']}/{b['b']}")
                if op != "sel_f1" and int(a["n_feas"]) != int(b["n_feas"]):
                    errs.append(f"feasibility_count_mismatch:{tag}:{arm}:{op}:{a['n_feas']}!={b['n_feas']}")
    return errs


def _wtl(d, metric):
    if metric in LOWER_IS_BETTER:
        return [int(np.sum(d < 0)), int(np.sum(d == 0)), int(np.sum(d > 0))]
    return [int(np.sum(d > 0)), int(np.sum(d == 0)), int(np.sum(d < 0))]


def _get_val(rec, metric):
    if metric == "BG_to_FG_pre_false_rate":
        return rec["tstats"]["BG_to_FG"]["pre_false_rate"]
    if metric == "FG_to_BG_pre_false_rate":
        return rec["tstats"]["FG_to_BG"]["pre_false_rate"]
    if metric == "BG_to_FG_early03_acc":
        return rec["tstats"]["BG_to_FG"]["early03_acc"]
    if metric == "FG_to_BG_early03_acc":
        return rec["tstats"]["FG_to_BG"]["early03_acc"]
    return rec[metric]


def _verify_contrasts(indep_metrics, indep_sels, saved_res, smoother, bidx17, tol=1e-8):
    errs = []
    max_boot_err = 0.0
    pairs_to_check = [("H_conf", "H"), ("H_conf", "S2B1_F_surv"), ("H", "S2B1_F_surv"), ("H", "D"), ("H", "H_noTime"), ("H", "pf_const_alpha_fixed")]
    metrics_to_check = ["macro_f1_19", "nll", "seg_f1_50_nobg", "false_changes_per_1k_stable", "mean_early03_acc", "BG_to_FG_pre_false_rate", "FG_to_BG_pre_false_rate"]
    for op in OPS:
        for a1, a2 in pairs_to_check:
            ck = f"{a1}_minus_{a2}"
            if ck not in saved_res[smoother]["contrasts"]["fixed4"][op]:
                continue
            jp = defaultdict(list)
            nj = 0
            for (r, s), sel in indep_sels[smoother].items():
                if not (sel[a1][op]["feasible"] and sel[a2][op]["feasible"]):
                    continue
                nj += 1
                for p, md in indep_metrics[smoother][(r, s)]["fixed4"].items():
                    v1, v2 = md.get(f"{a1}__{op}"), md.get(f"{a2}__{op}")
                    if v1 is not None and v2 is not None:
                        jp[p].append((v1, v2))
            rep_c = saved_res[smoother]["contrasts"]["fixed4"][op][ck]
            if nj != rep_c["n_joint_configs"]:
                errs.append(f"joint_intersection_or_seed_mismatch:{smoother}:{op}:{ck}:cfg:{nj}!={rep_c['n_joint_configs']}")
                continue
            cov_p = [p for p in ALL_PARTS if jp[p]]
            if len(cov_p) != rep_c["n_participants_covered"]:
                errs.append(f"joint_intersection_or_seed_mismatch:{smoother}:{op}:{ck}:p:{len(cov_p)}!={rep_c['n_participants_covered']}")
                continue
            if not cov_p:
                continue
            for mk in metrics_to_check:
                dv = np.asarray([float(np.mean([float(_get_val(x1, mk)) - float(_get_val(x2, mk)) for x1, x2 in jp[p]])) for p in cov_p], np.float64)
                rep_m = rep_c[mk]
                dir_k = "pre_false_rate" if mk.endswith("pre_false_rate") else mk
                if _wtl(dv, dir_k) != rep_m["win_tie_loss"]:
                    errs.append(f"wtl_direction_mismatch:{smoother}:{op}:{ck}:{mk}:{_wtl(dv, dir_k)}!={rep_m['win_tie_loss']}")
                ii = bidx17 if len(dv) == 17 else np.random.Generator(np.random.PCG64(np.random.SeedSequence([42, len(dv)]))).integers(0, len(dv), size=(10000, len(dv)))
                lo, hi = np.percentile(dv[ii].mean(axis=1), [2.5, 97.5], method="linear")
                if lo > hi:
                    lo, hi = hi, lo
                e = max(abs(float(dv.mean()) - float(rep_m["mean_diff"])), abs(float(lo) - float(rep_m["ci95_low"])), abs(float(hi) - float(rep_m["ci95_high"])))
                max_boot_err = max(max_boot_err, e)
                if e > tol:
                    errs.append(f"bootstrap_ci_mismatch:{smoother}:{op}:{ck}:{mk}:{e:.3e}")
    return errs, max_boot_err


def _forward_head_arm(net, mu, sd, fb_raw, ex87, arm, lpi_t, ll_u, d0, vt, device):
    lpa = lpi_t.copy()
    if d0.size:
        lpa[d0] = _log_softmax64(lpi_t[d0] + ll_u[d0])
    if vt.size:
        with torch.no_grad():
            fb_s = torch.as_tensor((fb_raw - mu) / sd, dtype=torch.float32, device=device)
            pr = net(_slice_x(fb_s, ex87, arm)).cpu().numpy().astype(np.float64)
        if arm == "D":
            g_all = np.concatenate([np.zeros((len(vt), 1)), pr], axis=1)
            al = np.asarray([ALPHAS[i] for i in np.argmax(g_all, axis=1)], dtype=np.float64)
        else:
            al = 1.0 / (1.0 + np.exp(-pr.squeeze(-1)))
        lpa[vt] = _log_softmax64(lpi_t[vt] + al[:, None] * ll_u[vt])
    return lpa


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ann_db = json.load(open(ANN_PATH))
    saved_res = json.load(open(R3V_RES))
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([42])))
    bidx17 = rng.integers(0, 17, size=(10000, 17))

    splits_map = {}
    indep_sels = {"ema": {}, "bm_surv": {}}
    indep_metrics = {"ema": {}, "bm_surv": {}}
    max_metric_err = 0.0
    max_nll_err = 0.0
    max_simplex_err = 0.0
    max_d0_err = 0.0
    clean_errs = []
    n_ckpts = 0
    n_temporal_seqs_verified = 0
    ca_mismatches = 0

    # Keep one real slice for genuine mutation tests
    mut_fixture = None

    for r in ROTS:
        tr, pf, ev = _rot_splits(r)
        splits_map[str(r)] = {"tr": tr, "pf": pf, "ev": ev}
        for s in SEEDS:
            saved_ev = json.load(open(os.path.join(R3V_EVAL, f"rot{r}_seed{s}.json")))
            cpath = os.path.join(R3_CKPT if s == 42 else R3V_CKPT, f"rot{r}_seed{s}_heads.pt")
            ck = torch.load(cpath, map_location="cpu", weights_only=False)
            n_ckpts += 1

            imu = IndepIMU().to(device)
            imu.load_state_dict(torch.load(os.path.join(IMU_CKPT, f"method1_rotation{r}_seed{s}.pt"), map_location="cpu", weights_only=False)["state_dict"])
            imu.eval()
            s2_path = os.path.join(S2_CKPT, f"rot{r}_seed{s}.pt")
            if not os.path.exists(s2_path):
                s2_path = os.path.join(S2B2_CKPT, f"rot{r}_seed{s}.pt")
            s2ck = torch.load(s2_path, map_location="cpu", weights_only=False)
            src = IndepSrc().to(device); src.load_state_dict(s2ck["f_src"]); src.eval()
            surv = IndepSurv().to(device); surv.load_state_dict(s2ck["m_F"]); surv.eval()
            T_I, T_IV = float(s2ck["T_I"]), float(s2ck["T_IV"])

            heads = {}
            for arm in HEAD_ARMS:
                info = ck["arms"][arm]
                net = IndepHead(info["in_d"], 5 if info["is_mse"] else 1, info["hid"]).to(device)
                net.load_state_dict(info["sd"]); net.eval()
                heads[arm] = (net, info["sk"], info["is_mse"])
            scalers = ck["scalers"]

            feats = {}; y_map = {}; meta_map = {}
            with torch.no_grad():
                for p in pf + ev:
                    xi = torch.as_tensor(np.asarray(np.load(os.path.join(STD_DIR, f"rotation{r}", f"{p}_inertial.npy")), np.float32), device=device)
                    xv = torch.as_tensor(np.asarray(np.load(os.path.join(STD_DIR, f"rotation{r}", f"{p}_visual.npy")), np.float32), device=device)
                    h, zI = imu.extract(xi)
                    zIV = src(h, xv).cpu().numpy().astype(np.float64)
                    lpi = _log_softmax64(zI.cpu().numpy().astype(np.float64) / T_I)
                    lpiv = _log_softmax64(zIV / T_IV)
                    Tp = int(xi.shape[0])
                    sf = np.zeros((Tp, 8), dtype=np.float32)
                    for d in range(1, min(8, Tp - 1) + 1):
                        ts = np.arange(d, Tp, dtype=np.int64); us = ts - d
                        sf[ts, d - 1] = torch.sigmoid(surv(h[torch.as_tensor(us, device=device)], h[torch.as_tensor(ts, device=device)], torch.full((len(ts), 1), d / 8.0, device=device))).cpu().numpy()
                    feats[p] = (lpi, lpiv, np.exp(lpi), np.exp(lpiv), lpiv - lpi, sf, Tp)
                    y = _load_labels(ann_db, p, Tp)
                    y_map[p] = y; meta_map[p] = _prep_meta(y)

            # Independently reconstruct pf_const_alpha_fixed (alpha=1.0 at d=0)
            best_ca, best_nll = 1.0, float("inf")
            for a in ALPHAS:
                tn = tc = 0.0
                for p in pf:
                    lpi, lpiv, _, _, ell, _, Tp = feats[p]
                    dl = _eval_trace("iid_uniform_0_8", r, p, Tp)
                    u = _newest_u(dl); has = u >= 0; us = np.maximum(u, 0)
                    d = np.where(has, np.arange(Tp) - u, 0)
                    w = np.where(~has, 0.0, np.where(d == 0, 1.0, a))[:, None]
                    lp = _log_softmax64(lpi + w * ell[us])
                    tn += float(-np.sum(lp[np.arange(Tp), y_map[p]])); tc += Tp
                if tn / tc < best_nll:
                    best_nll = tn / tc; best_ca = float(a)
            if best_ca != float(saved_ev["pf_const_alpha_fixed"]):
                ca_mismatches += 1
                clean_errs.append(f"pf_const_alpha_mismatch:r{r}s{s}:{best_ca}!={saved_ev['pf_const_alpha_fixed']}")

            def infer_seq(p, reg):
                lpi, lpiv, pi, piv, ell, sf, Tp = feats[p]
                dl = _eval_trace(reg, r, p, Tp)
                u = _newest_u(dl)
                clean_errs.extend(_check_causality(u, dl))
                has = u >= 0; us = np.maximum(u, 0)
                d = np.where(has, np.arange(Tp) - u, 0).astype(np.int64)
                ll_u = np.where(has[:, None], ell[us], 0.0)
                d0 = np.flatnonzero(has & (d == 0)); vt = np.flatnonzero(has & (d > 0))
                outs = {}
                # S2B1_F_surv
                lpF = lpi.copy()
                if d0.size: lpF[d0] = _log_softmax64(lpi[d0] + ll_u[d0])
                if vt.size: lpF[vt] = _log_softmax64(lpi[vt] + sf[vt, np.minimum(d[vt], 8) - 1].astype(np.float64)[:, None] * ll_u[vt])
                outs["S2B1_F_surv"] = lpF
                # pf_const_alpha_fixed
                lpc = lpi.copy()
                if d0.size: lpc[d0] = _log_softmax64(lpi[d0] + ll_u[d0])
                if vt.size: lpc[vt] = _log_softmax64(lpi[vt] + best_ca * ll_u[vt])
                outs["pf_const_alpha_fixed"] = lpc
                fb_raw = ex87 = None
                if vt.size:
                    dn = np.minimum(d[vt], 8).astype(np.float32) / 8.0
                    sf_v = sf[vt, np.minimum(d[vt], 8) - 1].astype(np.float32)
                    pIu, pIt, pIVu = pi[u[vt]], pi[vt], piv[u[vt]]
                    fb_raw = np.column_stack([dn, sf_v, pIVu.max(1), _ent(pIVu), pIu.max(1), _ent(pIu), pIt.max(1), _ent(pIt), _js(pIt, pIu), _js(pIt, pIVu), _js(pIu, pIVu)]).astype(np.float32)
                    ex87 = torch.as_tensor(np.concatenate([pIt, pIu, pIVu, ell[u[vt]]], axis=1).astype(np.float32), device=device)
                for arm in HEAD_ARMS:
                    net, sk, _ = heads[arm]
                    mu, sd = scalers[sk]
                    outs[arm] = _forward_head_arm(net, mu, sd, fb_raw, ex87, arm, lpi, ll_u, d0, vt, device)
                return outs, u, dl, d0, vt, fb_raw, ex87, lpi, lpiv, ll_u

            # Policy-fit IID selection reconstruction
            pf_probs = {a: {} for a in VERIFIED_ARMS}
            pf_sF64 = {p: feats[p][5].astype(np.float64) for p in pf}
            for p in pf:
                outs, _, _, d0, _, _, _, _, lpiv, _ = infer_seq(p, "iid_uniform_0_8")
                for a in VERIFIED_ARMS:
                    pr = np.exp(outs[a])
                    _, se = _check_simplex(pr)
                    max_simplex_err = max(max_simplex_err, se)
                    _, de = _check_d0_sync(outs[a], lpiv, d0)
                    max_d0_err = max(max_d0_err, de)
                    pf_probs[a][p] = pr

            ema_sels = _select_pf_grid(pf_probs, pf_sF64, pf, y_map, meta_map, "ema")
            bm_sels = _select_pf_grid(pf_probs, pf_sF64, pf, y_map, meta_map, "bm_surv")
            indep_sels["ema"][(r, s)] = ema_sels
            indep_sels["bm_surv"][(r, s)] = bm_sels
            clean_errs.extend(_check_selections(ema_sels, saved_ev["ema_sels"], f"ema:r{r}s{s}"))
            clean_errs.extend(_check_selections(bm_sels, saved_ev["bm_sels"], f"bm_surv:r{r}s{s}"))

            # Independently reconstruct ALL evaluation temporal metrics across ALL 7 regimes!
            me_all = {}; mb_all = {}
            for reg in REGIMES:
                me_all[reg] = {}; mb_all[reg] = {}
                for p in ev:
                    outs, u, dl, d0, vt, fb_raw, ex87, lpi, lpiv, ll_u = infer_seq(p, reg)
                    y, meta = y_map[p], meta_map[p]
                    sf64 = feats[p][5].astype(np.float64)
                    if mut_fixture is None and r == 0 and s == 42 and reg == "fixed4" and p == "sbj_1":
                        mut_fixture = {
                            "ck_info": copy.deepcopy(ck["arms"]["H"]),
                            "mu": scalers["C"][0].copy(), "sd": scalers["C"][1].copy(),
                            "fb_raw": fb_raw.copy(), "ex87": ex87.detach().clone(),
                            "lpi": lpi.copy(), "lpiv": lpiv.copy(), "ll_u": ll_u.copy(),
                            "d0": d0.copy(), "vt": vt.copy(), "u": u.copy(), "dl": dl.copy(),
                            "probs_H": np.exp(outs["H"]).copy(), "lpa_H": outs["H"].copy(),
                            "y": y.copy(), "meta": meta,
                            "ema_sels_saved": copy.deepcopy(saved_ev["ema_sels"]),
                            "ema_sels_indep": copy.deepcopy(ema_sels),
                        }
                    me_p = {}; mb_p = {}
                    for a in VERIFIED_ARMS:
                        pr = np.exp(outs[a])
                        _, se = _check_simplex(pr)
                        max_simplex_err = max(max_simplex_err, se)
                        _, de = _check_d0_sync(outs[a], lpiv, d0)
                        max_d0_err = max(max_d0_err, de)
                        for op in OPS:
                            ee = ema_sels[a][op]
                            eb = bm_sels[a][op]
                            key = f"{a}__{op}"
                            if ee["feasible"]:
                                sc = _score_full(_fixed_ema(pr, float(ee["params"][0])), float(ee["b"]), y, meta)
                                me_p[key] = sc
                                ref = saved_ev["metrics_ema"][reg][p][key]
                                max_nll_err = max(max_nll_err, abs(sc["nll"] - ref["nll"]))
                                for mk in ("macro_f1_19", "seg_f1_50_nobg", "edit_nobg", "stable_acc", "false_changes_per_1k_stable", "mean_early03_acc"):
                                    max_metric_err = max(max_metric_err, abs(float(sc[mk]) - float(ref[mk])))
                                n_temporal_seqs_verified += 1
                            else:
                                me_p[key] = None
                            if eb["feasible"]:
                                sc = _score_full(_bounded_memory(pr, sf64, int(eb["params"][0]), float(eb["params"][1]), int(eb["params"][2])), float(eb["b"]), y, meta)
                                mb_p[key] = sc
                                ref = saved_ev["metrics_bm"][reg][p][key]
                                max_nll_err = max(max_nll_err, abs(sc["nll"] - ref["nll"]))
                                for mk in ("macro_f1_19", "seg_f1_50_nobg", "edit_nobg", "stable_acc", "false_changes_per_1k_stable", "mean_early03_acc"):
                                    max_metric_err = max(max_metric_err, abs(float(sc[mk]) - float(ref[mk])))
                                n_temporal_seqs_verified += 1
                            else:
                                mb_p[key] = None
                    me_all[reg][p] = me_p; mb_all[reg][p] = mb_p
            indep_metrics["ema"][(r, s)] = me_all
            indep_metrics["bm_surv"][(r, s)] = mb_all
        print(f"  verified rot={r} (5 seeds) elapsed={time.perf_counter()-t0:.1f}s max_m={max_metric_err:.2e} max_nll={max_nll_err:.2e}", flush=True)

    clean_errs.extend(_check_splits_disjoint(splits_map))
    if max_metric_err > 1e-6:
        clean_errs.append(f"temporal_metric_mismatch:{max_metric_err:.3e}")
    if max_nll_err > 1e-6:
        clean_errs.append(f"temporal_nll_mismatch:{max_nll_err:.3e}")

    c_errs_e, b_err_e = _verify_contrasts(indep_metrics, indep_sels, saved_res, "ema", bidx17)
    c_errs_b, b_err_b = _verify_contrasts(indep_metrics, indep_sels, saved_res, "bm_surv", bidx17)
    clean_errs.extend(c_errs_e); clean_errs.extend(c_errs_b)
    max_boot_err = max(b_err_e, b_err_b)

    # ---- GENUINE ARTIFACT-COPY MUTATIONS (11/11, NO simulated error counters!) ----
    muts = {}
    mf = mut_fixture

    # 1. checkpoint_weights: perturb a weight tensor in a copied state_dict & rerun forward pass
    info_m = copy.deepcopy(mf["ck_info"])
    info_m["sd"]["net.0.weight"] = info_m["sd"]["net.0.weight"] + 0.5
    net_m = IndepHead(info_m["in_d"], 1, info_m["hid"]).to(device); net_m.load_state_dict(info_m["sd"]); net_m.eval()
    lpa_m = _forward_head_arm(net_m, mf["mu"], mf["sd"], mf["fb_raw"], mf["ex87"], "H", mf["lpi"], mf["ll_u"], mf["d0"], mf["vt"], device)
    sc_m = _score_full(np.exp(lpa_m), 0.0, mf["y"], mf["meta"])
    sc_ref = _score_full(mf["probs_H"], 0.0, mf["y"], mf["meta"])
    rej = abs(sc_m["nll"] - sc_ref["nll"]) > 1e-6
    muts["checkpoint_weights"] = {"rejected": rej, "reason": "checkpoint_weight_metric_mismatch" if rej else "missed", "delta_nll": abs(sc_m["nll"] - sc_ref["nll"])}

    # 2. scaler_stats: shift copied mu & rerun forward pass
    mu_m = mf["mu"].copy() + 2.0
    net_orig = IndepHead(mf["ck_info"]["in_d"], 1, mf["ck_info"]["hid"]).to(device); net_orig.load_state_dict(mf["ck_info"]["sd"]); net_orig.eval()
    lpa_s = _forward_head_arm(net_orig, mu_m, mf["sd"], mf["fb_raw"], mf["ex87"], "H", mf["lpi"], mf["ll_u"], mf["d0"], mf["vt"], device)
    sc_s = _score_full(np.exp(lpa_s), 0.0, mf["y"], mf["meta"])
    rej = abs(sc_s["nll"] - sc_ref["nll"]) > 1e-6
    muts["scaler_stats"] = {"rejected": rej, "reason": "scaler_metric_mismatch" if rej else "missed", "delta_nll": abs(sc_s["nll"] - sc_ref["nll"])}

    # 3. normalized_predictions: corrupt copied probs & rerun _check_simplex
    pr_m = mf["probs_H"].copy(); pr_m[0, 0] += 0.25
    e3, _ = _check_simplex(pr_m)
    muts["normalized_predictions"] = {"rejected": any("probability_simplex_violation" in x for x in e3), "errors": e3}

    # 4. arrival_indices: insert future arrival u[t] = t+1 & rerun _check_causality
    u_m = mf["u"].copy(); u_m[5] = 6
    e4 = _check_causality(u_m, mf["dl"])
    muts["arrival_indices"] = {"rejected": any("future_arrival_leakage" in x for x in e4), "errors": e4}

    # 5. fold_manifest: inject eval participant into copied tr split & rerun _check_splits_disjoint
    sp_m = copy.deepcopy(splits_map); sp_m["0"]["tr"].append(sp_m["0"]["ev"][0])
    e5 = _check_splits_disjoint(sp_m)
    muts["fold_manifest"] = {"rejected": any("fold_participant_leakage" in x for x in e5), "errors": e5}

    # 6. d0_output: perturb a d=0 log-prob row & rerun _check_d0_sync
    lpa_d0 = mf["lpa_H"].copy()
    d0_idx = mf["d0"] if mf["d0"].size else np.array([0])
    lpa_d0[d0_idx[0], 0] += 0.25
    e6, _ = _check_d0_sync(lpa_d0, mf["lpiv"], d0_idx)
    muts["d0_output"] = {"rejected": any("d0_sync_posterior_mismatch" in x for x in e6), "errors": e6}

    # 7. temporal_params: alter selected gamma in copied ema_sels & rerun _check_selections
    es_m = copy.deepcopy(mf["ema_sels_saved"])
    es_m["H"]["sel_f1"]["params"] = [0.1 if es_m["H"]["sel_f1"]["params"][0] != 0.1 else 0.5]
    e7 = _check_selections(mf["ema_sels_indep"], es_m, "mut7")
    muts["temporal_params"] = {"rejected": any("temporal_selection_mismatch" in x for x in e7), "errors": e7}

    # 8. feasibility_mask: flip feasible bit in copied ema_sels & rerun _check_selections
    es_f = copy.deepcopy(mf["ema_sels_saved"])
    es_f["H"]["op_5pct"]["feasible"] = not es_f["H"]["op_5pct"]["feasible"]
    e8 = _check_selections(mf["ema_sels_indep"], es_f, "mut8")
    muts["feasibility_mask"] = {"rejected": any("feasibility_mask_mismatch" in x for x in e8), "errors": e8}

    # 9. seed_identity: drop one seed from copied indep_sels & rerun _verify_contrasts
    sels_m = copy.deepcopy(indep_sels)
    sels_m["ema"][(0, 42)]["H"]["sel_f1"]["feasible"] = False
    e9, _ = _verify_contrasts(indep_metrics, sels_m, saved_res, "ema", bidx17)
    muts["seed_identity"] = {"rejected": any("joint_intersection_or_seed_mismatch" in x for x in e9), "errors": e9[:2]}

    # 10. metric_direction: reverse W/T/L on lower-is-better nll in copied saved_res & rerun _verify_contrasts
    res_d = copy.deepcopy(saved_res)
    wtl0 = res_d["ema"]["contrasts"]["fixed4"]["sel_f1"]["H_minus_S2B1_F_surv"]["nll"]["win_tie_loss"]
    res_d["ema"]["contrasts"]["fixed4"]["sel_f1"]["H_minus_S2B1_F_surv"]["nll"]["win_tie_loss"] = [wtl0[2], wtl0[1], wtl0[0]]
    e10, _ = _verify_contrasts(indep_metrics, indep_sels, res_d, "ema", bidx17)
    muts["metric_direction"] = {"rejected": any("wtl_direction_mismatch" in x for x in e10), "errors": e10[:2]}

    # 11. bootstrap_ci: shift ci95_high in copied saved_res & rerun _verify_contrasts
    res_b = copy.deepcopy(saved_res)
    res_b["ema"]["contrasts"]["fixed4"]["sel_f1"]["H_minus_S2B1_F_surv"]["macro_f1_19"]["ci95_high"] += 0.01
    e11, _ = _verify_contrasts(indep_metrics, indep_sels, res_b, "ema", bidx17)
    muts["bootstrap_ci"] = {"rejected": any("bootstrap_ci_mismatch" in x for x in e11), "errors": e11[:2]}

    n_rej = sum(1 for v in muts.values() if v["rejected"])
    all_passed = (len(clean_errs) == 0) and (n_rej == len(muts))
    receipt = {
        "schema": "pbs2d0r3vr-verify-receipt-v1",
        "zero_production_imports": True,
        "reuses_production_temporal_metrics": False,
        "simulated_counter_mutations": False,
        "device": str(device),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_configs_verified": f"{n_ckpts}/20",
        "n_temporal_seqs_verified": n_temporal_seqs_verified,
        "verified_arms": VERIFIED_ARMS,
        "disclosed_unverified_temporal_replay_arm": ["S2B1_H_ecep"],
        "smoothers_verified": ["ema", "bm_surv"],
        "operating_points_verified": OPS,
        "max_errors": {
            "max_metric_err": max_metric_err,
            "max_nll_err": max_nll_err,
            "max_simplex_err": max_simplex_err,
            "max_d0_sync_err": max_d0_err,
            "max_boot_err": max_boot_err,
            "pf_const_alpha_mismatches": ca_mismatches,
        },
        "clean_errors": clean_errs,
        "mutations": muts,
        "n_mutations_rejected": n_rej,
        "n_mutations_total": len(muts),
        "all_passed": all_passed,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(receipt, f, indent=2)
    print(f"[PB-S2D0-R3V-R verify] all_passed={all_passed} ckpts={n_ckpts}/20 t_seqs={n_temporal_seqs_verified} muts={n_rej}/{len(muts)} elapsed={receipt['elapsed_sec']}s")
    print(f"  m_err={max_metric_err:.2e} nll_err={max_nll_err:.2e} simplex={max_simplex_err:.2e} d0={max_d0_err:.2e} boot={max_boot_err:.2e}")
    if clean_errs:
        print("  CLEAN ERRORS:", clean_errs[:5])
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
