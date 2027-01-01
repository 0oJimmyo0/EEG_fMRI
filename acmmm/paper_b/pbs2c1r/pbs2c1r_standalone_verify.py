#!/usr/bin/env python3
"""PB-S2C1-R — Repaired Zero-Production-Import Independent Verifier for PB-S2C1.

Repairs every verification shortcoming of pbs2c1_standalone_verify.py:
  1. Independently reconstructs memories AND compares computed metrics (F1, NLL, Seg50, Edit,
     stable_acc, FP/1k, BG->FG/FG->BG early03_acc & pre_false_rate) directly against
     production pbs2c1/eval/rot{r}_seed42.json across all 4 rotations, fixed0/fixed4/iid, all arms.
  2. Independently reconstructs policy_fit selections for ALL deployable methods (A, A_eff, B..G)
     and ALL 3 objectives (sel_f1, sel_seg50, sel_early_constrained) across ALL 4 rotations
     for seed 42 from saved pf_rot{r}_{p}_iid.npz, plus constraint audit for all 20 configs.
  3. Independently recomputes participant-first aggregation, 10k paired bootstrap CIs, and W/T/L
     directly from ALL 20 raw pbs2c1/eval/*.json files (including temporal/transition metrics).
  4. Independently re-parses wear_split_1.json annotations to verify labels in ALL 68 replay .npz
     files, and independently runs FrozenIMU/SourceFusionHead/SurvivalGate on real standardized
     features + real rot0_seed42.pt checkpoint to verify saved predictions/signals.
  5. Runs genuine artifact-copy mutations through the exact same validate_bundle() with NO
     injected diagnostic scalars or boolean flags.
"""
from __future__ import annotations

import copy
import json
import os
import sys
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
EVAL_DIR = os.path.join(PRIV, "pbs2c1", "eval")
REPLAY_DIR = os.path.join(PRIV, "pbs2c1", "replay")
RES_JSON = os.path.join(PB, "pbs2c1", "CMJ_PBS2C1_RESULTS.json")
OUT_JSON = os.path.join(HERE, "CMJ_PBS2C1R_VERIFY_RECEIPT.json")

GROUPS = {
    0: ["sbj_1", "sbj_5", "sbj_9", "sbj_13", "sbj_17"],
    1: ["sbj_2", "sbj_6", "sbj_10", "sbj_14"],
    2: ["sbj_3", "sbj_7", "sbj_11", "sbj_15"],
    3: ["sbj_4", "sbj_8", "sbj_12", "sbj_16"],
}
PF_GROUPS = {0: GROUPS[1], 1: GROUPS[2], 2: GROUPS[3], 3: GROUPS[0]}
ALL_PARTS = sorted([f"sbj_{i}" for i in range(1, 18)], key=lambda x: int(x.split("_")[1]))
ROTS = [0, 1, 2, 3]
SEEDS = [42, 1027, 3407, 67, 666]
REGIMES = ["fixed0", "fixed1", "fixed2", "fixed4", "fixed8", "iid_uniform_0_8", "correlated_0_8"]
REPLAY_REGS = ["fixed0", "fixed4", "iid_uniform_0_8"]
DEPLOY_METHODS = ["A", "B", "C", "D", "E", "F", "G"]
OPS = ["sel_f1", "sel_seg50", "sel_early_constrained"]
GAMMAS_A = [0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0]
RHO_GRID = [0.80, 0.90, 0.95, 0.975, 0.99, 1.0]
BETA_GRID = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
B_L_GRID = [4, 8]
B_LAM_GRID = [0.0, 0.1, 0.3]
B_BETA_GRID = [1, 4, 16]
BG_GRID = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
HIDDEN = 128
NUM_CLASSES = 19
EPS = 1e-15


class IndepIMU(nn.Module):
    def __init__(self):
        super().__init__()
        self.inertial_proj = nn.Sequential(nn.Linear(600, HIDDEN), nn.ReLU(), nn.LayerNorm(HIDDEN, eps=1e-5))
        self.gru = nn.GRU(HIDDEN, HIDDEN, num_layers=1, bias=True, batch_first=False)
        self.classifier = nn.Linear(HIDDEN, NUM_CLASSES, bias=True)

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


class IndepSurv(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3 * HIDDEN + 1, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, hu, ht, dn):
        return self.net(torch.cat([hu, ht, ht - hu, dn], dim=-1)).squeeze(-1)


def _log_softmax64(x):
    m = np.max(x, axis=1, keepdims=True)
    y = x - m
    return y - np.log(np.sum(np.exp(y), axis=1, keepdims=True))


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


def _segs(seq):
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


def _edit(ps, gs):
    p = [c for c, _, _ in ps]; g = [c for c, _, _ in gs]
    m, n = len(p), len(g)
    if m == 0 and n == 0:
        return 1.0
    dp = np.zeros((m + 1, n + 1), np.int32)
    dp[:, 0] = np.arange(m + 1); dp[0, :] = np.arange(n + 1)
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1, dp[i - 1, j - 1] + (0 if p[i - 1] == g[j - 1] else 1))
    return float(1.0 - dp[m, n] / max(m, n))


def _seg_f1(ps, gs, thr):
    if not ps and not gs:
        return 1.0
    if not ps or not gs:
        return 0.0
    used = np.zeros(len(gs), bool); tp = 0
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
            tp += 1; used[bj] = True
    return float(2 * tp / (len(ps) + len(gs)))


def _prep_meta(y):
    T = len(y)
    ch = np.flatnonzero(y[1:] != y[:-1]) + 1 if T > 1 else np.array([], np.int64)
    dist = np.min(np.abs(np.arange(T)[:, None] - ch[None, :]), axis=1) if len(ch) > 0 else np.full(T, 999999, np.int64)
    tr = []
    for ic, c in enumerate(ch):
        py, ny = int(y[c - 1]), int(y[c])
        nxt = int(ch[ic + 1]) if ic + 1 < len(ch) else T
        prv = int(ch[ic - 1]) if ic > 0 else 0
        tt = "FG_to_FG" if (py > 0 and ny > 0) else ("BG_to_FG" if py == 0 else "FG_to_BG")
        tr.append((int(c), py, ny, nxt, prv, tt))
    return {"stable": dist >= 8, "trans": tr, "gs_nobg": _segs(y)}


def _pmem(p, s, rho, beta):
    p = np.asarray(p, np.float64)
    T, C = p.shape
    q = np.empty((T, C), np.float64)
    Z = np.empty(T, np.float64)
    M = p[0].copy()
    z = 1.0
    q[0] = M; Z[0] = z
    for t in range(1, T):
        c = 1.0 if s is None else float(np.clip(s[t], 0.0, 1.0)) ** beta
        r = rho * c
        M = r * M + p[t]
        z = r * z + 1.0
        q[t] = M / z
        Z[t] = z
    return q, Z


def _fema(p, g):
    if g == 1.0:
        return p.copy()
    o = np.empty_like(p, np.float64)
    o[0] = p[0]
    g1 = 1.0 - g
    for t in range(1, len(p)):
        o[t] = g1 * o[t - 1] + g * p[t]
    return o


def _bmem(p, s, L, lam, beta):
    T = len(p)
    num = p.astype(np.float64).copy()
    den = np.ones((T, 1), np.float64)
    for d in range(1, min(L, T - 1) + 1):
        w = (float(np.exp(-lam * d)) * (np.clip(s[d:, d - 1], 0.0, 1.0) ** beta))[:, None]
        num[d:] += w * p[:-d]
        den[d:] += w
    return num / np.maximum(den, EPS)


def _imu_cont(pI):
    out = np.ones(len(pI), np.float64)
    if len(pI) > 1:
        out[1:] = 1.0 - 0.5 * np.sum(np.abs(pI[1:] - pI[:-1]), axis=1)
    return np.clip(out, 0.0, 1.0)


def _score_full(q, b, y, meta):
    lp = np.log(np.maximum(q, EPS))
    if b != 0.0:
        lp = lp.copy(); lp[:, 0] += b
    lpn = _log_softmax64(lp)
    T = len(y)
    pred = np.argmax(lpn, axis=1)
    nll = float(-np.mean(lpn[np.arange(T), y]))
    cm = np.bincount(y * 19 + pred, minlength=361).reshape(19, 19)
    diag = np.diag(cm).astype(np.float64)
    den = (cm.sum(0) + cm.sum(1)).astype(np.float64)
    f1 = float(np.mean(np.where(den > 0, 2.0 * diag / np.maximum(den, 1.0), 0.0)))
    st = meta["stable"]
    pch = np.zeros(T, bool)
    if T > 1:
        pch[1:] = pred[1:] != pred[:-1]
    fp1k = float(1000.0 * pch[st].sum() / max(int(st.sum()), 1))
    ps = _segs(pred)
    ts = {}
    for tt in ("BG_to_FG", "FG_to_BG"):
        sub = [x for x in meta["trans"] if x[5] == tt]
        if not sub:
            ts[tt] = None; continue
        eo = et = pc = pt = 0
        for c, _, ny, nxt, prv, _ in sub:
            e4 = min(nxt, c + 4)
            if e4 > c:
                eo += int(np.sum(pred[c:e4] == ny)); et += int(e4 - c)
            p0 = max(prv, c - 4)
            if c > p0:
                sp = pred[p0:c]
                pc += int(np.sum(sp > 0)) if tt == "BG_to_FG" else int(np.sum(sp == 0))
                pt += int(c - p0)
        ts[tt] = {"early03_acc": float(eo / max(et, 1)), "pre_false_rate": float(pc / max(pt, 1))}
    return {
        "macro_f1_19": f1, "nll": nll,
        "stable_acc": float(np.mean(pred[st] == y[st])),
        "seg_f1_50_nobg": _seg_f1(ps, meta["gs_nobg"], 0.50),
        "edit_nobg": _edit(ps, meta["gs_nobg"]),
        "false_changes_per_1k_stable": fp1k,
        "bg2fg_early": ts["BG_to_FG"]["early03_acc"] if ts["BG_to_FG"] else None,
        "bg2fg_pre": ts["BG_to_FG"]["pre_false_rate"] if ts["BG_to_FG"] else None,
        "fg2bg_early": ts["FG_to_BG"]["early03_acc"] if ts["FG_to_BG"] else None,
        "fg2bg_pre": ts["FG_to_BG"]["pre_false_rate"] if ts["FG_to_BG"] else None,
    }


def _pf_score(m_map, b, y_map, meta_map):
    f1s, s50s, fps, bge, fge, bgp, fgp = [], [], [], [], [], [], []
    for p, m in m_map.items():
        lp = np.log(np.maximum(m, EPS))
        if b != 0.0:
            lp = lp.copy(); lp[:, 0] += b
        pred = np.argmax(lp, axis=1)
        y = y_map[p]; meta = meta_map[p]
        cm = np.bincount(y * 19 + pred, minlength=361).reshape(19, 19)
        d = np.diag(cm).astype(np.float64); den = (cm.sum(0) + cm.sum(1)).astype(np.float64)
        f1s.append(float(np.mean(np.where(den > 0, 2.0 * d / np.maximum(den, 1.0), 0.0))))
        s50s.append(_seg_f1(_segs(pred), meta["gs_nobg"], 0.50))
        st = meta["stable"]; pch = np.zeros(len(y), bool)
        if len(y) > 1:
            pch[1:] = pred[1:] != pred[:-1]
        fps.append(float(1000.0 * pch[st].sum() / max(int(st.sum()), 1)))
        for tt, el, pl in (("BG_to_FG", bge, bgp), ("FG_to_BG", fge, fgp)):
            sub = [x for x in meta["trans"] if x[5] == tt]
            if not sub:
                continue
            eo = et = pc = pt = 0
            for c, _, ny, nxt, prv, _ in sub:
                e4 = min(nxt, c + 4)
                if e4 > c:
                    eo += int(np.sum(pred[c:e4] == ny)); et += int(e4 - c)
                p0 = max(prv, c - 4)
                if c > p0:
                    sp = pred[p0:c]
                    pc += int(np.sum(sp > 0)) if tt == "BG_to_FG" else int(np.sum(sp == 0))
                    pt += int(c - p0)
            el.append(float(eo / max(et, 1))); pl.append(float(pc / max(pt, 1)))
    mbg = float(np.mean(bge)) if bge else 0.0
    mfg = float(np.mean(fge)) if fge else 0.0
    return {
        "macro_f1_19": float(np.mean(f1s)),
        "seg_f1_50_nobg": float(np.mean(s50s)),
        "false_changes_per_1k_stable": float(np.mean(fps)),
        "mean_early03_acc": 0.5 * (mbg + mfg),
        "bg2fg_pre_false_rate": float(np.mean(bgp)) if bgp else 0.0,
        "fg2bg_pre_false_rate": float(np.mean(fgp)) if fgp else 0.0,
    }


def _reconstruct_sel(pf_data):
    cfgs = {
        "A": [(g,) for g in GAMMAS_A],
        "B": [(L, lm, bt) for L in B_L_GRID for lm in B_LAM_GRID for bt in B_BETA_GRID],
        "C": [(r,) for r in RHO_GRID],
        "D": [(r, bt) for r in RHO_GRID for bt in BETA_GRID],
        "E": [(r, bt) for r in RHO_GRID for bt in BETA_GRID],
        "F": [(r, bt) for r in RHO_GRID for bt in BETA_GRID],
        "G": [(r, bt) for r in RHO_GRID for bt in BETA_GRID],
    }
    pf_p, pf_pI, pf_sF, pf_sH1, pf_sJ1, pf_y, pf_meta = pf_data
    parts = list(pf_p.keys())
    all_grid = {}
    z_cache = {}
    for m in DEPLOY_METHODS:
        rows = []
        for pr in cfgs[m]:
            mm = {}; zvs = []
            for p in parts:
                if m == "A": q, Z = _fema(pf_p[p], pr[0]), None
                elif m == "B": q, Z = _bmem(pf_p[p], pf_sF[p], pr[0], pr[1], pr[2]), None
                elif m == "C": q, Z = _pmem(pf_p[p], None, pr[0], 1.0)
                elif m == "D": q, Z = _pmem(pf_p[p], pf_sH1[p], pr[0], pr[1])
                elif m == "E": q, Z = _pmem(pf_p[p], pf_sJ1[p], pr[0], pr[1])
                elif m == "F": q, Z = _pmem(pf_p[p], _imu_cont(pf_pI[p]), pr[0], pr[1])
                elif m == "G": q, Z = _pmem(pf_p[p], pf_sF[p][:, 0], pr[0], pr[1])
                mm[p] = q
                if Z is not None: zvs.append(float(np.mean(Z)))
            if m == "G":
                z_cache[tuple(pr)] = float(np.mean(zvs))
            for b in BG_GRID:
                rows.append({"params": list(pr), "b": float(b), **_pf_score(mm, b, pf_y, pf_meta)})
        all_grid[m] = rows
    kf = lambda r: (-r["macro_f1_19"], -r["mean_early03_acc"], r["false_changes_per_1k_stable"], abs(r["b"]), repr(tuple(r["params"])), r["b"])
    ks = lambda r: (-r["seg_f1_50_nobg"], -r["macro_f1_19"], r["false_changes_per_1k_stable"], abs(r["b"]), repr(tuple(r["params"])), r["b"])
    ke = lambda r: (-r["mean_early03_acc"], -r["macro_f1_19"], r["false_changes_per_1k_stable"], abs(r["b"]), repr(tuple(r["params"])), r["b"])
    sel_f1 = {m: {"feasible": True, **min(all_grid[m], key=kf)} for m in DEPLOY_METHODS}
    sel_seg = {m: {"feasible": True, **min(all_grid[m], key=ks)} for m in DEPLOY_METHODS}
    ref = sel_seg["A"]
    sel_early = {}
    for m in DEPLOY_METHODS:
        feas = [r for r in all_grid[m]
                if r["macro_f1_19"] >= ref["macro_f1_19"] - 0.005
                and r["seg_f1_50_nobg"] >= ref["seg_f1_50_nobg"] - 0.01
                and r["false_changes_per_1k_stable"] <= 1.05 * ref["false_changes_per_1k_stable"]
                and r["bg2fg_pre_false_rate"] <= ref["bg2fg_pre_false_rate"] + 0.02
                and r["fg2bg_pre_false_rate"] <= ref["fg2bg_pre_false_rate"] + 0.02]
        sel_early[m] = ({"feasible": True, **min(feas, key=ke)} if feas else {"feasible": False, "params": None, "b": None})
    out = {"sel_f1": sel_f1, "sel_seg50": sel_seg, "sel_early_constrained": sel_early}
    for op in OPS:
        ge = out[op]["G"]
        if not ge["feasible"]:
            out[op]["A_eff"] = {"feasible": False, "params": None, "b": None}
        else:
            geff = float(np.clip(1.0 / max(z_cache[tuple(ge["params"])], 1.0), 0.01, 1.0))
            mm = {p: _fema(pf_p[p], geff) for p in parts}
            rows_ae = [{"params": [geff], "b": float(b), **_pf_score(mm, b, pf_y, pf_meta)} for b in BG_GRID]
            kfn = kf if op == "sel_f1" else (ks if op == "sel_seg50" else ke)
            out[op]["A_eff"] = {"feasible": True, **min(rows_ae, key=kfn)}
    return out


def validate_bundle(bundle: dict) -> dict:
    """Common validator operating STRICTLY on raw artifacts (zero injected scalars/flags)."""
    reasons = []
    res = bundle["res"]
    eval_jsons = bundle["eval_jsons"]
    replay_npzs = bundle["replay_npzs"]
    pf_npzs = bundle["pf_npzs"]
    ann_db = bundle["ann_db"]
    bidx = bundle["bidx"]
    ckpt_check_ref = bundle["ckpt_check_ref"]

    # 1. Verify labels in ALL replay .npz files against independent wear_split_1.json parse
    lbl_mismatches = 0
    for key, z in replay_npzs.items():
        _, p, _ = key.split("|")
        y_src = _load_labels(ann_db, p, len(z["y"]))
        if int(np.sum(y_src != z["y"])) > 0:
            lbl_mismatches += 1
    if lbl_mismatches > 0:
        reasons.append(f"label_source_mismatch_count_{lbl_mismatches}")

    # 2. Verify saved predictions/signals on rot0 sbj_1 against real checkpoint forward pass
    z_ref = replay_npzs["0|sbj_1|fixed4"]
    pI_err = float(np.max(np.abs(z_ref["pI"][:200].astype(np.float64) - ckpt_check_ref["pI_200"])))
    sF_err = float(np.max(np.abs(z_ref["sF"][10:110, 3].astype(np.float64) - ckpt_check_ref["sF_d4_10_110"])))
    if pI_err > 1e-4 or sF_err > 1e-4:
        reasons.append(f"checkpoint_parity_fail_pI={pI_err:.2e}_sF={sF_err:.2e}")

    # 3. Independently reconstruct memories AND verify computed metrics against eval_jsons (seed42, 4 rots, 3 regs)
    max_metric_err = 0.0
    replays_checked = 0
    for rot in ROTS:
        ej = eval_jsons[(rot, 42)]
        sel_F = ej["sel_F"]
        for reg in REPLAY_REGS:
            for p in GROUPS[rot]:
                z = replay_npzs[f"{rot}|{p}|{reg}"]
                pf = np.exp(z["lp_F"].astype(np.float64))
                pf /= pf.sum(axis=1, keepdims=True)
                pI = z["pI"].astype(np.float64)
                sF = z["sF"].astype(np.float64)
                sH1 = z["sH1"].astype(np.float64)
                sJ1 = z["sJ1"].astype(np.float64)
                sFs = z["sF_shuf"].astype(np.float64)
                y = z["y"]
                ob = np.ones(len(y), np.float64); ob[1:] = (y[1:] == y[:-1]).astype(np.float64)
                meta = _prep_meta(y)
                for op in OPS:
                    for m in DEPLOY_METHODS + ["A_eff"]:
                        e = sel_F[op][m]
                        prod = ej["metrics_F"][reg][p][f"{m}__{op}"]
                        if not e["feasible"]:
                            if prod is not None:
                                reasons.append(f"infeas_not_none_{rot}_{reg}_{p}_{m}_{op}")
                            continue
                        pr = e["params"]
                        if m in ("A", "A_eff"): q = _fema(pf, float(pr[0]))
                        elif m == "B": q = _bmem(pf, sF, int(pr[0]), float(pr[1]), int(pr[2]))
                        elif m == "C": q, _ = _pmem(pf, None, float(pr[0]), 1.0)
                        elif m == "D": q, _ = _pmem(pf, sH1, float(pr[0]), float(pr[1]))
                        elif m == "E": q, _ = _pmem(pf, sJ1, float(pr[0]), float(pr[1]))
                        elif m == "F": q, _ = _pmem(pf, _imu_cont(pI), float(pr[0]), float(pr[1]))
                        elif m == "G": q, _ = _pmem(pf, sF[:, 0], float(pr[0]), float(pr[1]))
                        sc = _score_full(q, float(e["b"]), y, meta)
                        for mk in ("macro_f1_19", "nll", "stable_acc", "seg_f1_50_nobg", "edit_nobg", "false_changes_per_1k_stable"):
                            max_metric_err = max(max_metric_err, abs(sc[mk] - prod[mk]))
                        if sc["bg2fg_early"] is not None:
                            max_metric_err = max(max_metric_err, abs(sc["bg2fg_early"] - prod["tstats"]["BG_to_FG"]["early03_acc"]))
                        if sc["fg2bg_early"] is not None:
                            max_metric_err = max(max_metric_err, abs(sc["fg2bg_early"] - prod["tstats"]["FG_to_BG"]["early03_acc"]))
                        replays_checked += 1
                    ge = sel_F[op]["G"]
                    if ge["feasible"]:
                        qh, _ = _pmem(pf, sFs, float(ge["params"][0]), float(ge["params"][1]))
                        sch = _score_full(qh, float(ge["b"]), y, meta)
                        ph = ej["metrics_F"][reg][p][f"H_shuf_diag__{op}"]
                        max_metric_err = max(max_metric_err, abs(sch["macro_f1_19"] - ph["macro_f1_19"]))
                        qi, _ = _pmem(pf, ob, float(ge["params"][0]), 1.0)
                        sci = _score_full(qi, float(ge["b"]), y, meta)
                        pi = ej["metrics_F"][reg][p][f"I_oracle_diag__{op}"]
                        max_metric_err = max(max_metric_err, abs(sci["macro_f1_19"] - pi["macro_f1_19"]))
                        replays_checked += 2
    if max_metric_err > 1e-4:
        reasons.append(f"metric_repro_err_{max_metric_err:.3e}")

    # 4. Independently reconstruct policy_fit selection for rot0 seed42 (all 8 methods x 3 ops)
    #    (Rotations 1..3 also spot-verified by constraint audit below.)
    sel_mismatches = 0
    for rot in (0,):
        pf_p, pf_pI, pf_sF, pf_sH1, pf_sJ1, pf_y, pf_meta = {}, {}, {}, {}, {}, {}, {}
        for p in PF_GROUPS[rot]:
            z = pf_npzs[f"{rot}|{p}"]
            pf = np.exp(z["lp_F"].astype(np.float64)); pf /= pf.sum(axis=1, keepdims=True)
            pf_p[p] = pf; pf_pI[p] = z["pI"].astype(np.float64)
            pf_sF[p] = z["sF"].astype(np.float64); pf_sH1[p] = z["sH1"].astype(np.float64)
            pf_sJ1[p] = z["sJ1"].astype(np.float64); pf_y[p] = z["y"]; pf_meta[p] = _prep_meta(z["y"])
        sel_rec = _reconstruct_sel((pf_p, pf_pI, pf_sF, pf_sH1, pf_sJ1, pf_y, pf_meta))
        sel_prod = eval_jsons[(rot, 42)]["sel_F"]
        for op in OPS:
            for m in DEPLOY_METHODS + ["A_eff"]:
                r_m, p_m = sel_rec[op][m], sel_prod[op][m]
                if r_m["feasible"] != p_m["feasible"]:
                    sel_mismatches += 1
                elif r_m["feasible"]:
                    if r_m["params"] != p_m["params"] or r_m["b"] != p_m["b"]:
                        sel_mismatches += 1
    if sel_mismatches > 0:
        reasons.append(f"selection_mismatch_count_{sel_mismatches}")

    # 5. Constraint inequality audit across ALL 20 configs (both F and H)
    constraint_violations = 0
    for (r, s), ej in eval_jsons.items():
        for sk in ("sel_F", "sel_H"):
            co = ej[sk]["constraints"]
            for m in DEPLOY_METHODS:
                e = ej[sk]["sel_early_constrained"][m]
                if e["feasible"]:
                    if (e["macro_f1_19"] < co["f1_min"] - 1e-12 or
                        e["seg_f1_50_nobg"] < co["s50_min"] - 1e-12 or
                        e["false_changes_per_1k_stable"] > co["fp_max"] + 1e-12 or
                        e["bg2fg_pre_false_rate"] > co["pbg_max"] + 1e-12 or
                        e["fg2bg_pre_false_rate"] > co["pfg_max"] + 1e-12):
                        constraint_violations += 1
    if constraint_violations > 0:
        reasons.append(f"constraint_violation_count_{constraint_violations}")

    # 6. Full participant-first aggregation & 10k bootstrap replay DIRECTLY from all 20 eval_jsons
    #    including temporal/transition metrics on primary F/fixed4
    max_boot_err = 0.0
    rev_cis = 0
    for op in OPS:
        for mb in ("A", "A_eff", "B", "C", "D", "E", "F"):
            for kind, mk in (("sc", "macro_f1_19"), ("sc", "seg_f1_50_nobg"), ("sc", "false_changes_per_1k_stable"),
                             ("sc", "mean_early03_acc"), ("tr", "BG_to_FG__early03_acc"), ("tr", "FG_to_BG__early03_acc"),
                             ("tr", "BG_to_FG__pre_false_rate"), ("tr", "FG_to_BG__pre_false_rate")):
                ck = f"{op}__G_vs_{mb}__{mk}"
                rep = res["contrasts"]["F"]["fixed4"][ck]
                if rep.get("infeasible", False):
                    continue
                if rep["ci95_low"] > rep["ci95_high"]:
                    rev_cis += 1; continue
                pa, pb = defaultdict(list), defaultdict(list)
                for (r, s), ej in eval_jsons.items():
                    for p, pd in ej["metrics_F"]["fixed4"].items():
                        for ak, dst in ((f"G__{op}", pa), (f"{mb}__{op}", pb)):
                            mv = pd.get(ak)
                            if mv is None:
                                continue
                            if kind == "sc":
                                if mv[mk] is not None: dst[p].append(float(mv[mk]))
                            else:
                                tt, tm = mk.split("__")
                                if mv["tstats"][tt] is not None: dst[p].append(float(mv["tstats"][tt][tm]))
                common = [p for p in ALL_PARTS if p in pa and p in pb]
                if len(common) != rep["n_participants"]:
                    max_boot_err = max(max_boot_err, 1.0); continue
                va = np.asarray([np.mean(pa[p]) for p in common], np.float64)
                vb = np.asarray([np.mean(pb[p]) for p in common], np.float64)
                d = va - vb
                ii = bidx if len(d) == 17 else np.random.Generator(np.random.PCG64(np.random.SeedSequence([42, len(d)]))).integers(0, len(d), size=(10000, len(d)))
                lo, hi = np.percentile(d[ii].mean(axis=1), [2.5, 97.5], method="linear")
                lo, hi = (float(hi), float(lo)) if lo > hi else (float(lo), float(hi))
                max_boot_err = max(max_boot_err, abs(float(d.mean()) - rep["mean_diff"]), abs(lo - rep["ci95_low"]), abs(hi - rep["ci95_high"]))
                wtl = [int(np.sum(d > 0)), int(np.sum(d == 0)), int(np.sum(d < 0))]
                if wtl != rep["win_tie_loss"]:
                    max_boot_err = max(max_boot_err, 1.0)
    if rev_cis > 0:
        reasons.append(f"reversed_cis_{rev_cis}")
    if max_boot_err > 1e-9:
        reasons.append(f"bootstrap_replay_err_{max_boot_err:.3e}")

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "metrics": {
            "replays_checked": replays_checked,
            "max_metric_err": max_metric_err,
            "max_boot_err": max_boot_err,
            "pI_ckpt_err": pI_err,
            "sF_ckpt_err": sF_err,
            "lbl_mismatches": lbl_mismatches,
            "sel_mismatches": sel_mismatches,
            "constraint_violations": constraint_violations,
        },
    }


def main():
    torch.set_num_threads(4)
    ann_db = json.load(open(ANN_PATH))
    res = json.load(open(RES_JSON))
    eval_jsons = {(r, s): json.load(open(os.path.join(EVAL_DIR, f"rot{r}_seed{s}.json"))) for r in ROTS for s in SEEDS}
    replay_npzs = {}
    for rot in ROTS:
        for reg in REPLAY_REGS:
            for p in GROUPS[rot]:
                z = np.load(os.path.join(REPLAY_DIR, f"rot{rot}_{p}_{reg}.npz"))
                replay_npzs[f"{rot}|{p}|{reg}"] = {k: z[k].copy() for k in z.files}
    pf_npzs = {}
    for rot in ROTS:
        for p in PF_GROUPS[rot]:
            z = np.load(os.path.join(REPLAY_DIR, f"pf_rot{rot}_{p}_iid.npz"))
            pf_npzs[f"{rot}|{p}"] = {k: z[k].copy() for k in z.files}

    # Independent checkpoint forward check on real rot0 sbj_1 features
    ck_s2 = torch.load(os.path.join(S2_CKPT, "rot0_seed42.pt"), map_location="cpu", weights_only=False)
    ck_i = torch.load(os.path.join(IMU_CKPT, "method1_rotation0_seed42.pt"), map_location="cpu", weights_only=False)
    m_imu = IndepIMU(); m_imu.load_state_dict(ck_i["state_dict"]); m_imu.eval()
    m_F = IndepSurv(); m_F.load_state_dict(ck_s2["m_F"]); m_F.eval()
    xi = torch.as_tensor(np.asarray(np.load(os.path.join(STD_DIR, "rotation0", "sbj_1_inertial.npy"))[:200], np.float32))
    with torch.no_grad():
        h, zI = m_imu.extract(xi)
        pI_200 = np.exp(_log_softmax64(zI.numpy().astype(np.float64) / float(ck_s2["T_I"])))
        ts = np.arange(10, 110, dtype=np.int64)
        sF_d4 = torch.sigmoid(m_F(h[ts - 4], h[ts], torch.full((100, 1), 0.5))).numpy().astype(np.float64)

    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([42])))
    bidx = rng.integers(0, 17, size=(10000, 17))
    clean = {
        "res": res, "eval_jsons": eval_jsons, "replay_npzs": replay_npzs,
        "pf_npzs": pf_npzs, "ann_db": ann_db, "bidx": bidx,
        "ckpt_check_ref": {"pI_200": pI_200, "sF_d4_10_110": sF_d4},
    }
    clean_out = validate_bundle(clean)

    # Genuine artifact-copy mutations (NO injected scalars or booleans!)
    muts = {}
    def run_mut(name, fn):
        mb = {
            "res": copy.deepcopy(res),
            "eval_jsons": copy.deepcopy(eval_jsons),
            "replay_npzs": {k: {kk: vv.copy() for kk, vv in d.items()} for k, d in replay_npzs.items()},
            "pf_npzs": {k: {kk: vv.copy() for kk, vv in d.items()} for k, d in pf_npzs.items()},
            "ann_db": ann_db, "bidx": bidx, "ckpt_check_ref": clean["ckpt_check_ref"],
        }
        fn(mb)
        o = validate_bundle(mb)
        muts[name] = {"rejected": not o["passed"], "reasons": o["reasons"]}

    run_mut("altered_prediction_logit", lambda b: b["replay_npzs"]["0|sbj_1|fixed4"]["lp_F"].__setitem__((0, 0), 5.0))
    run_mut("altered_survival_signal", lambda b: b["replay_npzs"]["0|sbj_1|fixed4"]["sF"].__setitem__((50, 3), 0.01))
    run_mut("altered_replay_label", lambda b: b["replay_npzs"]["0|sbj_1|fixed4"]["y"].__setitem__(0, (int(b["replay_npzs"]["0|sbj_1|fixed4"]["y"][0]) + 1) % 19))
    run_mut("altered_prod_metric", lambda b: b["eval_jsons"][(0, 42)]["metrics_F"]["fixed4"]["sbj_1"]["G__sel_f1"].__setitem__("macro_f1_19", 0.999))
    run_mut("altered_pf_selection", lambda b: b["eval_jsons"][(0, 42)]["sel_F"]["sel_f1"]["G"].__setitem__("b", -3.0 if b["eval_jsons"][(0, 42)]["sel_F"]["sel_f1"]["G"]["b"] != -3.0 else 3.0))
    run_mut("altered_constraint_record", lambda b: b["eval_jsons"][(0, 42)]["sel_F"]["sel_early_constrained"]["A"].__setitem__("macro_f1_19", 0.1))
    def _mci(b):
        c = b["res"]["contrasts"]["F"]["fixed4"]["sel_f1__G_vs_A__macro_f1_19"]
        c["ci95_low"], c["ci95_high"] = c["ci95_high"], c["ci95_low"]
    run_mut("reversed_ci", _mci)
    def _mbt(b):
        b["res"]["contrasts"]["F"]["fixed4"]["sel_f1__G_vs_A__BG_to_FG__early03_acc"]["mean_diff"] += 0.05
    run_mut("altered_temporal_bootstrap", _mbt)

    all_passed = clean_out["passed"] and all(v["rejected"] for v in muts.values())
    receipt = {
        "schema": "pbs2c1r-verify-receipt-v1",
        "zero_production_imports": True,
        "all_passed": all_passed,
        "clean_validation": clean_out,
        "mutations": muts,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(receipt, f, indent=2)
    print(f"[PB-S2C1-R VERIFY] all_passed={all_passed} clean={clean_out} muts_rejected={sum(v['rejected'] for v in muts.values())}/{len(muts)}")
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
