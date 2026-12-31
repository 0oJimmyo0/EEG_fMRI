#!/usr/bin/env python3
"""PB-S2B1 — Event-Conditioned Evidence Propagation (ECEP) Training & Evaluation Worker.

Sharded over (rotation, seed) pairs across 2x A6000 GPUs.
Strict role isolation:
  - backbone_train: fit source fusion, ECEP (H), survival gate (F), empirical B (G), disc MLP (I), shuffled ECEP (J)
  - policy_fit: epoch selection, scalar temperatures (T_I, T_IV), w (C/D), lambda (E), bg-logit offset b (all)
  - evaluation: scoring only (zero leakage)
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
sys.path.insert(0, os.path.join(PB, "pbasy"))
from pbasy_common import rotation_splits  # noqa: E402

PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
ANN_PATH = os.path.join(PRIV, "pbn3a", "annotations", "60fps", "wear_split_1.json")
STD_DIR = os.path.join(PRIV, "pbn3c", "standardized")
IMU_CKPT = os.path.join(PRIV, "pbasy", "checkpoints")
PRIV_OUT = os.path.join(PRIV, "pbs2b1")
CKPT_OUT = os.path.join(PRIV_OUT, "checkpoints")
REPLAY_OUT = os.path.join(PRIV_OUT, "replay")
EVAL_OUT = os.path.join(PRIV_OUT, "eval")
for _d in (PRIV_OUT, CKPT_OUT, REPLAY_OUT, EVAL_OUT):
    os.makedirs(_d, exist_ok=True)

HIDDEN = 128
NUM_CLASSES = 19
ROTS = [0, 1, 2, 3]
SEEDS = [42, 1027, 3407, 67, 666]
REGIMES = ["fixed0", "fixed1", "fixed2", "fixed4", "fixed8", "iid_uniform_0_8", "correlated_0_8"]
METHODS = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]
MIX_WS = [0.0, 0.25, 0.5, 0.75, 1.0]
LAMBDAS = [0.0, 0.1, 0.25, 0.5, 1.0]
BG_GRID = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
EPS = 1e-15


def pnum(p: str) -> int:
    return int(p.split("_")[1])


def load_labels_raw(ann_db: dict, p: str, T: int) -> np.ndarray:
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


def eval_delay_trace(regime: str, rot: int, p: str, T: int) -> np.ndarray:
    if regime.startswith("fixed"):
        return np.full(T, int(regime[5:]), dtype=np.int64)
    if regime == "iid_uniform_0_8":
        return np.random.Generator(np.random.PCG64(np.random.SeedSequence([9200, rot, pnum(p), 5]))).integers(0, 9, size=T).astype(np.int64)
    if regime == "correlated_0_8":
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([9200, rot, pnum(p), 6])))
        out = np.empty(T, dtype=np.int64)
        cur = int(rng.integers(0, 9)); out[0] = cur
        for t in range(1, T):
            if float(rng.random()) >= 0.8:
                cur = int(rng.integers(0, 9))
            out[t] = cur
        return out
    raise ValueError(regime)


def newest_arrived_u(delays: np.ndarray) -> np.ndarray:
    """u[t] = max{s : s + d_s <= t}; -1 if none arrived yet."""
    T = int(delays.shape[0])
    u = np.full(T, -1, dtype=np.int64)
    cur = -1
    arr_max = -1
    # Build bucket of arrivals per deadline
    best_at = np.full(T, -1, dtype=np.int64)
    s_all = np.arange(T, dtype=np.int64)
    a_all = s_all + delays
    valid = (delays >= 0) & (a_all < T)
    np.maximum.at(best_at, a_all[valid], s_all[valid])
    for t in range(T):
        if best_at[t] > cur:
            cur = int(best_at[t])
        u[t] = cur
    return u


def log_softmax64(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=1, keepdims=True)
    y = x - m
    return y - np.log(np.sum(np.exp(y), axis=1, keepdims=True))


def logsumexp64(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    m_safe = np.where(np.isfinite(m), m, 0.0)
    s = np.sum(np.exp(x - m_safe), axis=axis, keepdims=True)
    out = m_safe + np.log(np.maximum(s, 1e-300))
    return np.squeeze(out, axis=axis)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Scalar temperature T > 0 minimizing float64 NLL on policy_fit."""
    x = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    idx = np.arange(len(y))
    grid = np.geomspace(0.2, 8.0, 61)
    best_t, best_nll = 1.0, float("inf")
    for t in grid:
        lp = log_softmax64(x / t)
        nll = float(-np.mean(lp[idx, y]))
        if nll < best_nll:
            best_nll = nll; best_t = float(t)
    # Fine grid around best_t
    fine = np.linspace(max(0.1, best_t * 0.8), min(10.0, best_t * 1.2), 41)
    for t in fine:
        lp = log_softmax64(x / t)
        nll = float(-np.mean(lp[idx, y]))
        if nll < best_nll:
            best_nll = nll; best_t = float(t)
    return best_t


class FrozenIMU(nn.Module):
    def __init__(self):
        super().__init__()
        self.inertial_proj = nn.Sequential(nn.Linear(600, HIDDEN), nn.ReLU(), nn.LayerNorm(HIDDEN, eps=1e-5))
        self.gru = nn.GRU(HIDDEN, HIDDEN, num_layers=1, bias=True, batch_first=False)
        self.classifier = nn.Linear(HIDDEN, NUM_CLASSES, bias=True)

    def extract(self, xi: torch.Tensor, chunk_size: int = 128):
        T = int(xi.shape[0]); dev = xi.device
        h = torch.zeros((1, 1, HIDDEN), dtype=torch.float32, device=dev)
        hs, ls = [], []
        for a in range(0, T, chunk_size):
            b = min(T, a + chunk_size)
            y, h = self.gru(self.inertial_proj(xi[a:b]).unsqueeze(1), h)
            ys = y.squeeze(1)
            hs.append(ys)
            ls.append(self.classifier(ys))
        return torch.cat(hs, dim=0), torch.cat(ls, dim=0)


class SourceFusionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.vis_proj = nn.Sequential(nn.Linear(2048, HIDDEN), nn.ReLU(), nn.LayerNorm(HIDDEN, eps=1e-5))
        self.mlp = nn.Sequential(nn.Linear(2 * HIDDEN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, NUM_CLASSES))

    def forward(self, h_u: torch.Tensor, v_u: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([h_u, self.vis_proj(v_u)], dim=-1))


class ECEPNet(nn.Module):
    """Shared MLP(393->64->ReLU) with fg(3-way) and bg(2-way) relationship heads."""
    def __init__(self, emb_dim: int = 8, hid: int = 64):
        super().__init__()
        self.emb = nn.Embedding(NUM_CLASSES, emb_dim)
        self.trunk = nn.Sequential(nn.Linear(3 * HIDDEN + 1 + emb_dim, hid), nn.ReLU())
        self.head_fg = nn.Linear(hid, 3)  # same_fg, hist_bg, other_fg
        self.head_bg = nn.Linear(hid, 2)  # hist_bg, hist_fg

    def forward_pair(self, h_u, h_t, d_norm, cand_j):
        x = torch.cat([h_u, h_t, h_t - h_u, d_norm, self.emb(cand_j)], dim=-1)
        z = self.trunk(x)
        return self.head_fg(z), self.head_bg(z)


class SurvivalGate(nn.Module):
    def __init__(self, hid: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3 * HIDDEN + 1, hid), nn.ReLU(), nn.Linear(hid, 1))

    def forward(self, h_u, h_t, d_norm):
        return self.net(torch.cat([h_u, h_t, h_t - h_u, d_norm], dim=-1)).squeeze(-1)


class DiscMLP(nn.Module):
    """Parameter-matched discriminative MLP(h_u, h_t, h_t-h_u, d/8, logL) -> 19-class logits."""
    def __init__(self, hid: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3 * HIDDEN + 1 + NUM_CLASSES, hid),
            nn.ReLU(),
            nn.Linear(hid, NUM_CLASSES),
        )

    def forward(self, h_u, h_t, d_norm, logL):
        return self.net(torch.cat([h_u, h_t, h_t - h_u, d_norm, logL], dim=-1))


def build_B_matrix_np(fg_probs: np.ndarray, bg_probs: np.ndarray, pI_u: np.ndarray) -> np.ndarray:
    """Build exact column-stochastic B[i, j] = P(Y_u=i | Y_t=j, X_1:t) in float64.

    fg_probs: [N, 18, 3] for j=1..18 (same_fg, hist_bg, other_fg)
    bg_probs: [N, 2] for j=0 (hist_bg, hist_fg)
    pI_u:     [N, 19] calibrated IMU posterior at u
    returns:  B [N, 19, 19] with sum_i B[:, i, j] == 1.0
    """
    N = pI_u.shape[0]
    B = np.zeros((N, 19, 19), dtype=np.float64)
    p_fg = pI_u[:, 1:19]  # [N, 18]
    fg_mass = np.sum(p_fg, axis=1, keepdims=True)
    p_cond_fg = np.where(fg_mass > 1e-30, p_fg / np.maximum(fg_mass, 1e-30), 1.0 / 18.0)

    # j = 0 (candidate current BG)
    B[:, 0, 0] = bg_probs[:, 0]
    B[:, 1:19, 0] = bg_probs[:, 1:2] * p_cond_fg

    # j = 1..18 (candidate current FG)
    s_same = fg_probs[:, :, 0]   # [N, 18]
    s_hbg = fg_probs[:, :, 1]    # [N, 18]
    s_oth = fg_probs[:, :, 2]    # [N, 18]
    # Allocate other_fg using pI_u conditional FG excluding j
    # For each row n and candidate j, denom = fg_mass[n] - p_fg[n, j]
    denom = fg_mass - p_fg       # [N, 18]
    valid_d = denom > 1e-30
    inv_d = np.where(valid_d, 1.0 / np.maximum(denom, 1e-30), 0.0)
    # B[:, i, j] = s_oth[:, j] * p_fg[:, i] * inv_d[:, j] for i != j
    # Fill all FG block then overwrite diagonal and fallback
    w_oth = s_oth * inv_d
    # Fallback uniform 1/17 where denom <= 1e-30
    w_unif = np.where(valid_d, 0.0, s_oth / 17.0)
    fg_block = p_fg[:, :, None] * w_oth[:, None, :] + w_unif[:, None, :]
    # Set diagonal to s_same (zeroing out w_oth/w_unif on diagonal)
    idx18 = np.arange(18)
    fg_block[:, idx18, idx18] = s_same
    B[:, 0, 1:19] = s_hbg
    B[:, 1:19, 1:19] = fg_block
    return B


def ecep_update_np(log_pI_t: np.ndarray, logL_u: np.ndarray, B: np.ndarray) -> np.ndarray:
    """log pECEP_t(j) = log_softmax_j(log pI_t(j) + logsumexp_i(log B(i, j) + logL_u(i)))."""
    logB = np.where(B > 0.0, np.log(np.maximum(B, 1e-300)), -np.inf)
    log_m = logsumexp64(logB + logL_u[:, :, None], axis=1)  # [N, 19]
    return log_softmax64(log_pI_t + log_m)


def infer_ecep_seq(model: ECEPNet, h_all: torch.Tensor, u_idx: np.ndarray,
                   log_pI_all: np.ndarray, logL_all: np.ndarray, pI_all: np.ndarray,
                   device: torch.device, batch_size: int = 1024):
    """Evaluate ECEP over all deadlines t using ALL 19 candidate classes (zero leakage)."""
    T = int(u_idx.shape[0])
    out_lp = log_pI_all.copy()
    valid_t = np.flatnonzero((u_idx >= 0) & (u_idx < np.arange(T)))
    d0_t = np.flatnonzero(u_idx == np.arange(T))
    # Exact d=0 recovery: pIV_t
    if d0_t.size > 0:
        out_lp[d0_t] = log_softmax64(log_pI_all[d0_t] + logL_all[d0_t])
    if valid_t.size == 0:
        return out_lp, 0.0
    max_col_err = 0.0
    cand_j = torch.arange(19, dtype=torch.long, device=device)  # [19]
    with torch.no_grad():
        for a in range(0, valid_t.size, batch_size):
            ts = valid_t[a:a + batch_size]
            us = u_idx[ts]
            ds = (ts - us).astype(np.float32) / 8.0
            n = len(ts)
            hu = h_all[torch.as_tensor(us, dtype=torch.long, device=device)].unsqueeze(1).expand(n, 19, HIDDEN)
            ht = h_all[torch.as_tensor(ts, dtype=torch.long, device=device)].unsqueeze(1).expand(n, 19, HIDDEN)
            dn = torch.as_tensor(ds, dtype=torch.float32, device=device).view(n, 1, 1).expand(n, 19, 1)
            cj = cand_j.unsqueeze(0).expand(n, 19)
            fg_lg, bg_lg = model.forward_pair(hu, ht, dn, cj)
            fg_pr = torch.softmax(fg_lg[:, 1:19, :], dim=-1).cpu().numpy().astype(np.float64)
            bg_pr = torch.softmax(bg_lg[:, 0, :], dim=-1).cpu().numpy().astype(np.float64)
            B = build_B_matrix_np(fg_pr, bg_pr, pI_all[us])
            max_col_err = max(max_col_err, float(np.max(np.abs(B.sum(axis=1) - 1.0))))
            out_lp[ts] = ecep_update_np(log_pI_all[ts], logL_all[us], B)
    return out_lp, max_col_err


def _segments(seq: np.ndarray, ignore_bg: bool):
    if len(seq) == 0:
        return []
    out, cur, s0 = [], int(seq[0]), 0
    for i in range(1, len(seq)):
        v = int(seq[i])
        if v != cur:
            if not (ignore_bg and cur == 0):
                out.append((cur, s0, i))
            cur, s0 = v, i
    if not (ignore_bg and cur == 0):
        out.append((cur, s0, len(seq)))
    return out


def _edit(ps, gs) -> float:
    p = [c for c, _, _ in ps]; g = [c for c, _, _ in gs]
    m, n = len(p), len(g)
    if m == 0 and n == 0: return 1.0
    dp = np.zeros((m + 1, n + 1), np.int32)
    dp[:, 0] = np.arange(m + 1); dp[0, :] = np.arange(n + 1)
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1, dp[i - 1, j - 1] + (0 if p[i - 1] == g[j - 1] else 1))
    return float(1.0 - dp[m, n] / max(m, n))


def _seg_f1(ps, gs, thr: float) -> float:
    if not ps and not gs: return 1.0
    if not ps or not gs: return 0.0
    used = np.zeros(len(gs), bool); tp = 0
    for pc, p0, p1 in ps:
        bi, bj = 0.0, -1
        for j, (gc, g0, g1) in enumerate(gs):
            if used[j] or gc != pc: continue
            inter = max(0, min(p1, g1) - max(p0, g0))
            union = max(p1, g1) - min(p0, g0)
            iou = inter / union if union > 0 else 0.0
            if iou > bi: bi, bj = iou, j
        if bi >= thr and bj >= 0: tp += 1; used[bj] = True
    den = len(ps) + len(gs)
    return float(2 * tp / den) if den > 0 else 0.0


def score_logprobs(lp: np.ndarray, y: np.ndarray, meta: dict) -> dict:
    T = len(y)
    pred = np.argmax(lp, axis=1)
    acc = float(np.mean(pred == y))
    nll = float(-np.mean(lp[np.arange(T), y]))
    cm = np.zeros((19, 19), np.int64)
    np.add.at(cm, (y, pred), 1)
    f1s = [2.0 * cm[c, c] / (cm[:, c].sum() + cm[c, :].sum()) if (cm[:, c].sum() + cm[c, :].sum()) > 0 else 0.0 for c in range(19)]
    # Conditional foreground identity accuracy on ALL true foreground rows
    fg_m = meta["fg_all"]
    cond_fg_acc = float(np.mean((np.argmax(lp[fg_m, 1:19], axis=1) + 1) == y[fg_m])) if fg_m.any() else None
    stable = meta["stable"]
    pred_ch = np.zeros(T, dtype=bool)
    if T > 1: pred_ch[1:] = pred[1:] != pred[:-1]
    fp1k = float(1000.0 * pred_ch[stable].sum() / max(int(stable.sum()), 1))
    ps_nb = _segments(pred, True)
    # Transitions
    ts_out = {}
    for tt in ("BG_to_FG", "FG_to_BG", "FG_to_FG"):
        sub = [x for x in meta["trans"] if x[5] == tt]
        if not sub:
            ts_out[tt] = None; continue
        e_ok = e_tot = 0; d1s, d2s, m1, m2 = [], [], 0, 0
        for c, py, ny, nxt, prv, _ in sub:
            end4 = min(nxt, c + 4)
            if end4 > c:
                e_ok += int(np.sum(pred[c:end4] == ny)); e_tot += int(end4 - c)
            end12 = min(nxt, c + 13)
            f1 = next((t - c for t in range(c, end12) if pred[t] == ny), None)
            if f1 is None: m1 += 1; d1s.append(12)
            else: d1s.append(int(f1))
            f2 = next((t - c for t in range(c, end12 - 1) if pred[t] == ny and pred[t + 1] == ny), None)
            if f2 is None: m2 += 1; d2s.append(12)
            else: d2s.append(int(f2))
        nt = len(sub)
        ts_out[tt] = {"n": nt, "early03_acc": float(e_ok / max(e_tot, 1)),
                      "d1": float(np.mean(d1s)), "m1": float(m1 / nt),
                      "d2": float(np.mean(d2s)), "m2": float(m2 / nt)}
    return {
        "macro_f1_19": float(np.mean(f1s)),
        "foreground_macro_f1_18": float(np.mean(f1s[1:])),
        "accuracy": acc,
        "nll": nll,
        "stable_acc": float(np.mean(pred[stable] == y[stable])) if stable.any() else None,
        "cond_fg_acc": cond_fg_acc,
        "false_changes_per_1k_stable": fp1k,
        "seg_f1_10_nobg": _seg_f1(ps_nb, meta["gs_nobg"], 0.10),
        "seg_f1_25_nobg": _seg_f1(ps_nb, meta["gs_nobg"], 0.25),
        "seg_f1_50_nobg": _seg_f1(ps_nb, meta["gs_nobg"], 0.50),
        "edit_nobg": _edit(ps_nb, meta["gs_nobg"]),
        "tstats": ts_out,
    }


def macro_f1_fast(lp: np.ndarray, y: np.ndarray) -> float:
    pred = np.argmax(lp, axis=1)
    cm = np.zeros((19, 19), np.int64)
    np.add.at(cm, (y, pred), 1)
    return float(np.mean([2.0 * cm[c, c] / (cm[:, c].sum() + cm[c, :].sum()) if (cm[:, c].sum() + cm[c, :].sum()) > 0 else 0.0 for c in range(19)]))


def prep_meta(y: np.ndarray) -> dict:
    T = len(y)
    ch = np.flatnonzero(y[1:] != y[:-1]) + 1 if T > 1 else np.array([], np.int64)
    dist = np.full(T, 999999, np.int64)
    if len(ch) > 0:
        dist = np.min(np.abs(np.arange(T)[:, None] - ch[None, :]), axis=1)
    trans = []
    for ic, c in enumerate(ch):
        py, ny = int(y[c - 1]), int(y[c])
        nxt = int(ch[ic + 1]) if ic + 1 < len(ch) else T
        prv = int(ch[ic - 1]) if ic > 0 else 0
        tt = "FG_to_FG" if (py > 0 and ny > 0) else ("BG_to_FG" if py == 0 else "FG_to_BG")
        trans.append((int(c), py, ny, nxt, prv, tt))
    return {"y": y, "T": T, "fg_all": y > 0, "stable": dist >= 8, "trans": trans, "gs_nobg": _segments(y, True)}


def make_rel_target(yu: np.ndarray, yt: np.ndarray) -> np.ndarray:
    """For yt>0: 0=same_fg, 1=hist_bg, 2=other_fg. For yt==0: 0=hist_bg, 1=hist_fg."""
    out = np.zeros_like(yt)
    fg = yt > 0
    out[fg & (yu == yt)] = 0
    out[fg & (yu == 0)] = 1
    out[fg & (yu > 0) & (yu != yt)] = 2
    bg = ~fg
    out[bg & (yu == 0)] = 0
    out[bg & (yu > 0)] = 1
    return out


def run_config(rot: int, seed: int, ann_db: dict, device: torch.device):
    out_json = os.path.join(EVAL_OUT, f"rot{rot}_seed{seed}.json")
    if os.path.exists(out_json):
        print(f"  SKIP existing rot={rot} seed={seed}", flush=True)
        return
    t0 = time.perf_counter()
    torch.manual_seed(seed); np.random.seed(seed)
    sp = rotation_splits(rot)
    tr_parts, pf_parts, ev_parts = sp["backbone_train"], sp["policy_fit"], sp["evaluation"]
    assert not (set(tr_parts) & set(pf_parts)) and not (set(tr_parts) & set(ev_parts)) and not (set(pf_parts) & set(ev_parts))
    assert "sbj_0" not in tr_parts and "sbj_0" not in pf_parts and "sbj_0" not in ev_parts

    # 1. Load frozen IMU model & extract causal hidden states h_t and logits zI_t
    m_imu = FrozenIMU().to(device)
    ck_i = torch.load(os.path.join(IMU_CKPT, f"method1_rotation{rot}_seed{seed}.pt"), map_location="cpu", weights_only=False)
    m_imu.load_state_dict(ck_i["state_dict"]); m_imu.eval()
    h_map, zI_map, v_map, y_map, meta_map = {}, {}, {}, {}, {}
    with torch.no_grad():
        for p in tr_parts + pf_parts + ev_parts:
            xi = torch.as_tensor(np.asarray(np.load(os.path.join(STD_DIR, f"rotation{rot}", f"{p}_inertial.npy")), np.float32), device=device)
            xv = torch.as_tensor(np.asarray(np.load(os.path.join(STD_DIR, f"rotation{rot}", f"{p}_visual.npy")), np.float32), device=device)
            h, zI = m_imu.extract(xi)
            h_map[p] = h.detach()
            zI_map[p] = zI.detach().cpu().numpy().astype(np.float64)
            v_map[p] = xv
            y = load_labels_raw(ann_db, p, int(xi.shape[0]))
            y_map[p] = y
            meta_map[p] = prep_meta(y)

    # 2. Train source-time fusion head f_src(h_u, V_u) -> 19 logits (20 ep, select on policy_fit NLL)
    f_src = SourceFusionHead().to(device)
    opt_s = torch.optim.AdamW(f_src.parameters(), lr=1e-3, weight_decay=1e-4)
    tr_cat_h = torch.cat([h_map[p] for p in tr_parts], dim=0)
    tr_cat_v = torch.cat([v_map[p] for p in tr_parts], dim=0)
    tr_cat_y = torch.as_tensor(np.concatenate([y_map[p] for p in tr_parts]), dtype=torch.long, device=device)
    pf_cat_h = torch.cat([h_map[p] for p in pf_parts], dim=0)
    pf_cat_v = torch.cat([v_map[p] for p in pf_parts], dim=0)
    pf_cat_y = np.concatenate([y_map[p] for p in pf_parts])
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261, rot, seed])))
    best_s_nll, best_s_ep, best_s_sd = float("inf"), 1, None
    n_tr = tr_cat_h.shape[0]
    bs = 512
    for ep in range(1, 21):
        f_src.train()
        perm = torch.as_tensor(rng.permutation(n_tr), dtype=torch.long, device=device)
        for a in range(0, n_tr, bs):
            idx = perm[a:a + bs]
            opt_s.zero_grad()
            loss = F.cross_entropy(f_src(tr_cat_h[idx], tr_cat_v[idx]), tr_cat_y[idx])
            loss.backward(); opt_s.step()
        f_src.eval()
        with torch.no_grad():
            pf_lg = f_src(pf_cat_h, pf_cat_v).cpu().numpy().astype(np.float64)
            nll = float(-np.mean(log_softmax64(pf_lg)[np.arange(len(pf_cat_y)), pf_cat_y]))
        if nll < best_s_nll:
            best_s_nll = nll; best_s_ep = ep
            best_s_sd = {k: v.detach().cpu().clone() for k, v in f_src.state_dict().items()}
    f_src.load_state_dict({k: v.to(device) for k, v in best_s_sd.items()}); f_src.eval()

    # Extract zIV for all participants
    zIV_map = {}
    with torch.no_grad():
        for p in tr_parts + pf_parts + ev_parts:
            zIV_map[p] = f_src(h_map[p], v_map[p]).cpu().numpy().astype(np.float64)

    # 3. Independent scalar temperature calibration on policy_fit
    pf_zI = np.concatenate([zI_map[p] for p in pf_parts], axis=0)
    pf_zIV = np.concatenate([zIV_map[p] for p in pf_parts], axis=0)
    T_I = fit_temperature(pf_zI, pf_cat_y)
    T_IV = fit_temperature(pf_zIV, pf_cat_y)
    log_pI, pI, log_pIV, pIV, logL = {}, {}, {}, {}, {}
    for p in tr_parts + pf_parts + ev_parts:
        lpi = log_softmax64(zI_map[p] / T_I)
        lpv = log_softmax64(zIV_map[p] / T_IV)
        log_pI[p] = lpi; pI[p] = np.exp(lpi)
        log_pIV[p] = lpv; pIV[p] = np.exp(lpv)
        logL[p] = lpv - lpi
    # Report logL quantiles on evaluation
    ev_ll_flat = np.concatenate([logL[p].ravel() for p in ev_parts])
    ll_quantiles = {str(q): float(np.quantile(ev_ll_flat, q)) for q in (0.0, 0.01, 0.05, 0.5, 0.95, 0.99, 1.0)}
    ll_nonfinite = int(np.sum(~np.isfinite(ev_ll_flat)))

    # 4. Build empirical B(i, j | d) (Control G) on backbone_train (Laplace=1, identity at d=0)
    emp_counts = np.ones((9, 19, 19), dtype=np.float64)
    for p in tr_parts:
        y = y_map[p]; Tp = len(y)
        for d in range(1, 9):
            np.add.at(emp_counts[d], (y[:Tp - d], y[d:Tp]), 1.0)
    emp_B = emp_counts / emp_counts.sum(axis=1, keepdims=True)
    emp_B[0] = np.eye(19, dtype=np.float64)

    # 5. Prepare uniform-age training pairs (d in 1..8) for H, F, I, J
    def build_pairs(parts):
        ps_list, us_list, ts_list, ds_list, nob_list = [], [], [], [], []
        for p in parts:
            y = y_map[p]; Tp = len(y)
            ch_pref = np.zeros(Tp, dtype=np.int64)
            if Tp > 1:
                ch_pref[1:] = np.cumsum(y[1:] != y[:-1])
            for d in range(1, 9):
                t_arr = np.arange(d, Tp, dtype=np.int64)
                u_arr = t_arr - d
                ps_list.append(np.full(len(t_arr), p, dtype=object))
                us_list.append(u_arr); ts_list.append(t_arr)
                ds_list.append(np.full(len(t_arr), d, dtype=np.int64))
                nob_list.append((ch_pref[t_arr] == ch_pref[u_arr]).astype(np.float32))
        return (np.concatenate(ps_list), np.concatenate(us_list), np.concatenate(ts_list),
                np.concatenate(ds_list), np.concatenate(nob_list))

    # Map each participant to global offset in concatenated tensors for fast GPU gather
    all_p_list = tr_parts + pf_parts
    p_off = {}; cur = 0
    for p in all_p_list:
        p_off[p] = cur; cur += len(y_map[p])
    cat_h = torch.cat([h_map[p] for p in all_p_list], dim=0)
    cat_logL = torch.as_tensor(np.concatenate([logL[p] for p in all_p_list], axis=0).astype(np.float32), device=device)
    cat_y = np.concatenate([y_map[p] for p in all_p_list])

    tr_p, tr_u, tr_t, tr_d, tr_nob = build_pairs(tr_parts)
    tr_ug = np.array([p_off[p] + u for p, u in zip(tr_p, tr_u)], dtype=np.int64)
    tr_tg = np.array([p_off[p] + t for p, t in zip(tr_p, tr_t)], dtype=np.int64)
    tr_yu = cat_y[tr_ug]; tr_yt = cat_y[tr_tg]
    tr_rel = make_rel_target(tr_yu, tr_yt)

    # Shuffled relationship target for Control J (permute within training participant, age, current class)
    tr_rel_shuf = tr_rel.copy()
    rng_sh = np.random.Generator(np.random.PCG64(np.random.SeedSequence([20269, rot, seed])))
    buckets = defaultdict(list)
    for i in range(len(tr_rel)):
        buckets[(tr_p[i], int(tr_d[i]), int(tr_yt[i]))].append(i)
    for idxs in buckets.values():
        if len(idxs) > 1:
            arr_i = np.asarray(idxs, dtype=np.int64)
            tr_rel_shuf[arr_i] = tr_rel[rng_sh.permutation(arr_i)]

    pf_p, pf_u, pf_t, pf_d, pf_nob = build_pairs(pf_parts)
    pf_ug = np.array([p_off[p] + u for p, u in zip(pf_p, pf_u)], dtype=np.int64)
    pf_tg = np.array([p_off[p] + t for p, t in zip(pf_p, pf_t)], dtype=np.int64)
    pf_yu = cat_y[pf_ug]; pf_yt = cat_y[pf_tg]
    pf_rel = make_rel_target(pf_yu, pf_yt)

    # Balance sampling: cap per-epoch samples to 40,000 uniformly across d=1..8 for fast training
    age_idx = [np.flatnonzero(tr_d == d) for d in range(1, 9)]
    pf_sub = rng.choice(len(pf_d), size=min(20000, len(pf_d)), replace=False)
    pf_ug_t = torch.as_tensor(pf_ug[pf_sub], dtype=torch.long, device=device)
    pf_tg_t = torch.as_tensor(pf_tg[pf_sub], dtype=torch.long, device=device)
    pf_dn_t = torch.as_tensor((pf_d[pf_sub].astype(np.float32) / 8.0)[:, None], device=device)
    pf_yt_t = torch.as_tensor(pf_yt[pf_sub], dtype=torch.long, device=device)
    pf_rel_t = torch.as_tensor(pf_rel[pf_sub], dtype=torch.long, device=device)
    pf_nob_t = torch.as_tensor(pf_nob[pf_sub], dtype=torch.float32, device=device)

    def train_ecep(rel_arr: np.ndarray, seed_tag: int):
        torch.manual_seed(seed * 10 + seed_tag)
        net = ECEPNet().to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        rr = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed_tag, rot, seed])))
        best_l, best_ep, best_sd = float("inf"), 1, None
        for ep in range(1, 21):
            net.train()
            ep_idx = np.concatenate([rr.choice(ai, size=5000, replace=(len(ai) < 5000)) for ai in age_idx])
            rr.shuffle(ep_idx)
            for a in range(0, len(ep_idx), 1024):
                sl = ep_idx[a:a + 1024]
                ug = torch.as_tensor(tr_ug[sl], dtype=torch.long, device=device)
                tg = torch.as_tensor(tr_tg[sl], dtype=torch.long, device=device)
                dn = torch.as_tensor((tr_d[sl].astype(np.float32) / 8.0)[:, None], device=device)
                cj = torch.as_tensor(tr_yt[sl], dtype=torch.long, device=device)
                rl = torch.as_tensor(rel_arr[sl], dtype=torch.long, device=device)
                fg_lg, bg_lg = net.forward_pair(cat_h[ug], cat_h[tg], dn, cj)
                mfg = cj > 0; mbg = ~mfg
                loss = torch.tensor(0.0, device=device)
                if mfg.any():
                    loss = loss + F.cross_entropy(fg_lg[mfg], rl[mfg], reduction="sum")
                if mbg.any():
                    loss = loss + F.cross_entropy(bg_lg[mbg], rl[mbg], reduction="sum")
                loss = loss / len(sl)
                opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                fg_lg, bg_lg = net.forward_pair(cat_h[pf_ug_t], cat_h[pf_tg_t], pf_dn_t, pf_yt_t)
                mfg = pf_yt_t > 0; mbg = ~mfg
                vl = 0.0
                if mfg.any(): vl += float(F.cross_entropy(fg_lg[mfg], pf_rel_t[mfg], reduction="sum").item())
                if mbg.any(): vl += float(F.cross_entropy(bg_lg[mbg], pf_rel_t[mbg], reduction="sum").item())
                vl /= len(pf_sub)
            if vl < best_l:
                best_l = vl; best_ep = ep
                best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        net.load_state_dict({k: v.to(device) for k, v in best_sd.items()}); net.eval()
        return net, best_ep, best_l

    m_H, ep_H, loss_H = train_ecep(tr_rel, 1)
    m_J, ep_J, loss_J = train_ecep(tr_rel_shuf, 2)

    # Control F: learned survival gate
    torch.manual_seed(seed * 10 + 3)
    m_F = SurvivalGate().to(device)
    opt_F = torch.optim.AdamW(m_F.parameters(), lr=1e-3, weight_decay=1e-4)
    rrF = np.random.Generator(np.random.PCG64(np.random.SeedSequence([3, rot, seed])))
    best_F_l, ep_F, best_F_sd = float("inf"), 1, None
    for ep in range(1, 21):
        m_F.train()
        ep_idx = np.concatenate([rrF.choice(ai, size=5000, replace=(len(ai) < 5000)) for ai in age_idx])
        rrF.shuffle(ep_idx)
        for a in range(0, len(ep_idx), 1024):
            sl = ep_idx[a:a + 1024]
            ug = torch.as_tensor(tr_ug[sl], dtype=torch.long, device=device)
            tg = torch.as_tensor(tr_tg[sl], dtype=torch.long, device=device)
            dn = torch.as_tensor((tr_d[sl].astype(np.float32) / 8.0)[:, None], device=device)
            tg_y = torch.as_tensor(tr_nob[sl], dtype=torch.float32, device=device)
            loss = F.binary_cross_entropy_with_logits(m_F(cat_h[ug], cat_h[tg], dn), tg_y)
            opt_F.zero_grad(); loss.backward(); opt_F.step()
        m_F.eval()
        with torch.no_grad():
            vl = float(F.binary_cross_entropy_with_logits(m_F(cat_h[pf_ug_t], cat_h[pf_tg_t], pf_dn_t), pf_nob_t).item())
        if vl < best_F_l:
            best_F_l = vl; ep_F = ep
            best_F_sd = {k: v.detach().cpu().clone() for k, v in m_F.state_dict().items()}
    m_F.load_state_dict({k: v.to(device) for k, v in best_F_sd.items()}); m_F.eval()

    # Control I: parameter-matched discriminative MLP
    torch.manual_seed(seed * 10 + 4)
    m_I = DiscMLP().to(device)
    opt_I = torch.optim.AdamW(m_I.parameters(), lr=1e-3, weight_decay=1e-4)
    rrI = np.random.Generator(np.random.PCG64(np.random.SeedSequence([4, rot, seed])))
    best_I_l, ep_I, best_I_sd = float("inf"), 1, None
    for ep in range(1, 21):
        m_I.train()
        ep_idx = np.concatenate([rrI.choice(ai, size=5000, replace=(len(ai) < 5000)) for ai in age_idx])
        rrI.shuffle(ep_idx)
        for a in range(0, len(ep_idx), 1024):
            sl = ep_idx[a:a + 1024]
            ug = torch.as_tensor(tr_ug[sl], dtype=torch.long, device=device)
            tg = torch.as_tensor(tr_tg[sl], dtype=torch.long, device=device)
            dn = torch.as_tensor((tr_d[sl].astype(np.float32) / 8.0)[:, None], device=device)
            yt = torch.as_tensor(tr_yt[sl], dtype=torch.long, device=device)
            loss = F.cross_entropy(m_I(cat_h[ug], cat_h[tg], dn, cat_logL[ug]), yt)
            opt_I.zero_grad(); loss.backward(); opt_I.step()
        m_I.eval()
        with torch.no_grad():
            vl = float(F.cross_entropy(m_I(cat_h[pf_ug_t], cat_h[pf_tg_t], pf_dn_t, cat_logL[pf_ug_t]), pf_yt_t).item())
        if vl < best_I_l:
            best_I_l = vl; ep_I = ep
            best_I_sd = {k: v.detach().cpu().clone() for k, v in m_I.state_dict().items()}
    m_I.load_state_dict({k: v.to(device) for k, v in best_I_sd.items()}); m_I.eval()

    # Helper to compute all 10 method log_probs on a participant/delay trace
    def compute_all_methods(p: str, delays: np.ndarray, w_c: float, w_d: float, lam_e: float):
        T = len(delays)
        u = newest_arrived_u(delays)
        has = u >= 0
        u_safe = np.maximum(u, 0)
        d_arr = np.where(has, np.arange(T) - u, 0).astype(np.int64)
        lpi_t = log_pI[p]; pi_t = pI[p]
        lpv_u = np.where(has[:, None], log_pIV[p][u_safe], lpi_t)
        pv_u = np.where(has[:, None], pIV[p][u_safe], pi_t)
        ll_u = np.where(has[:, None], logL[p][u_safe], 0.0)
        out = {}
        out["A"] = lpi_t
        out["B"] = lpv_u
        out["C"] = np.log(np.maximum(w_c * pv_u + (1.0 - w_c) * pi_t, EPS))
        out["D"] = log_softmax64(w_d * lpv_u + (1.0 - w_d) * lpi_t)
        g_e = np.where(has, np.exp(-lam_e * d_arr), 0.0)[:, None]
        out["E"] = log_softmax64(lpi_t + g_e * ll_u)
        # F survival gate
        lp_F = lpi_t.copy()
        vt = np.flatnonzero(has & (d_arr > 0))
        d0 = np.flatnonzero(has & (d_arr == 0))
        if d0.size > 0: lp_F[d0] = lpv_u[d0]
        if vt.size > 0:
            with torch.no_grad():
                ut = torch.as_tensor(u[vt], dtype=torch.long, device=device)
                tt = torch.as_tensor(vt, dtype=torch.long, device=device)
                dn = torch.as_tensor((d_arr[vt].astype(np.float32) / 8.0)[:, None], device=device)
                g_f = torch.sigmoid(m_F(h_map[p][ut], h_map[p][tt], dn)).cpu().numpy().astype(np.float64)[:, None]
            lp_F[vt] = log_softmax64(lpi_t[vt] + g_f * ll_u[vt])
        out["F"] = lp_F
        # G empirical B
        lp_G = lpi_t.copy()
        if d0.size > 0: lp_G[d0] = lpv_u[d0]
        if vt.size > 0:
            dc = np.minimum(d_arr[vt], 8)
            lp_G[vt] = ecep_update_np(lpi_t[vt], ll_u[vt], emp_B[dc])
        out["G"] = lp_G
        # H & J ECEP
        t_inf0 = time.perf_counter()
        lp_H, col_err_H = infer_ecep_seq(m_H, h_map[p], u, lpi_t, logL[p], pi_t, device)
        t_inf_H = time.perf_counter() - t_inf0
        lp_J, _ = infer_ecep_seq(m_J, h_map[p], u, lpi_t, logL[p], pi_t, device)
        out["H"] = lp_H
        out["J"] = lp_J
        # I disc MLP
        lp_I = lpi_t.copy()
        if d0.size > 0: lp_I[d0] = lpv_u[d0]
        if vt.size > 0:
            with torch.no_grad():
                ut = torch.as_tensor(u[vt], dtype=torch.long, device=device)
                tt = torch.as_tensor(vt, dtype=torch.long, device=device)
                dn = torch.as_tensor((d_arr[vt].astype(np.float32) / 8.0)[:, None], device=device)
                llu_t = torch.as_tensor(logL[p][u[vt]].astype(np.float32), device=device)
                lg_I = m_I(h_map[p][ut], h_map[p][tt], dn, llu_t).cpu().numpy().astype(np.float64)
            lp_I[vt] = log_softmax64(lg_I)
        out["I"] = lp_I
        return out, u, col_err_H, t_inf_H

    # 6. Select policy_fit hyperparameters (w_c, w_d, lam_e) on policy_fit iid_uniform_0_8 NLL (no eval leakage!)
    def pf_nll(fn):
        tot_nll, tot_n = 0.0, 0
        for p in pf_parts:
            dl = eval_delay_trace("iid_uniform_0_8", rot, p, meta_map[p]["T"])
            u = newest_arrived_u(dl)
            has = u >= 0; us = np.maximum(u, 0); d = np.where(has, np.arange(len(dl)) - u, 0)
            lp = fn(p, has, us, d)
            y = y_map[p]
            tot_nll += float(-np.sum(lp[np.arange(len(y)), y])); tot_n += len(y)
        return tot_nll / tot_n

    w_c = min(MIX_WS, key=lambda w: pf_nll(lambda p, h, us, d: np.log(np.maximum(w * np.where(h[:, None], pIV[p][us], pI[p]) + (1 - w) * pI[p], EPS))))
    w_d = min(MIX_WS, key=lambda w: pf_nll(lambda p, h, us, d: log_softmax64(w * np.where(h[:, None], log_pIV[p][us], log_pI[p]) + (1 - w) * log_pI[p])))
    lam_e = min(LAMBDAS, key=lambda lm: pf_nll(lambda p, h, us, d: log_softmax64(log_pI[p] + np.where(h, np.exp(-lm * d), 0.0)[:, None] * np.where(h[:, None], logL[p][us], 0.0))))

    # Select bg-logit calibration offset b per method on policy_fit iid_uniform_0_8 macro_f1_19
    pf_outs = {p: compute_all_methods(p, eval_delay_trace("iid_uniform_0_8", rot, p, meta_map[p]["T"]), w_c, w_d, lam_e)[0] for p in pf_parts}
    bg_sel = {}
    for m in METHODS:
        best_b, best_f1 = 0.0, -1.0
        for b in BG_GRID:
            f1s = []
            for p in pf_parts:
                lp = pf_outs[p][m].copy(); lp[:, 0] += b
                f1s.append(macro_f1_fast(log_softmax64(lp), y_map[p]))
            mf1 = float(np.mean(f1s))
            if mf1 > best_f1:
                best_f1 = mf1; best_b = b
        bg_sel[m] = best_b

    # 7. Score ALL 7 evaluation delay regimes (raw & bgcal)
    metrics = {}
    max_col_err = 0.0
    ecep_inf_s = 0.0
    for reg in REGIMES:
        metrics[reg] = {}
        for p in ev_parts:
            dl = eval_delay_trace(reg, rot, p, meta_map[p]["T"])
            outs, u, cerr, tinf = compute_all_methods(p, dl, w_c, w_d, lam_e)
            max_col_err = max(max_col_err, cerr)
            ecep_inf_s += tinf
            metrics[reg][p] = {}
            for m in METHODS:
                metrics[reg][p][f"{m}_raw"] = score_logprobs(outs[m], y_map[p], meta_map[p])
                lpb = outs[m].copy(); lpb[:, 0] += bg_sel[m]
                metrics[reg][p][f"{m}_bgcal"] = score_logprobs(log_softmax64(lpb), y_map[p], meta_map[p])
            # Save actual production replay .npz for seed 42, fixed0/fixed4/iid_uniform_0_8
            if seed == 42 and reg in ("fixed0", "fixed4", "iid_uniform_0_8"):
                np.savez_compressed(
                    os.path.join(REPLAY_OUT, f"rot{rot}_{p}_{reg}.npz"),
                    delays=dl, u_idx=u,
                    **{f"lp_{m}": outs[m].astype(np.float32) for m in METHODS},
                )

    # Save checkpoints for seed 42 replay verification
    if seed == 42:
        torch.save({
            "rot": rot, "seed": seed, "splits": sp,
            "T_I": T_I, "T_IV": T_IV, "w_c": w_c, "w_d": w_d, "lam_e": lam_e, "bg_sel": bg_sel,
            "f_src": best_s_sd,
            "m_H": {k: v.detach().cpu() for k, v in m_H.state_dict().items()},
            "m_J": {k: v.detach().cpu() for k, v in m_J.state_dict().items()},
            "m_F": best_F_sd,
            "m_I": best_I_sd,
            "emp_B": emp_B,
        }, os.path.join(CKPT_OUT, f"rot{rot}_seed42.pt"))

    param_counts = {
        "f_src": sum(p.numel() for p in f_src.parameters()),
        "F_surv": sum(p.numel() for p in m_F.parameters()),
        "H_ecep": sum(p.numel() for p in m_H.parameters()),
        "I_disc": sum(p.numel() for p in m_I.parameters()),
        "J_shuf": sum(p.numel() for p in m_J.parameters()),
    }
    rec = {
        "rot": rot, "seed": seed, "elapsed_sec": time.perf_counter() - t0,
        "ecep_inf_sec_all_regimes": ecep_inf_s,
        "selected": {"ep_src": best_s_ep, "ep_H": ep_H, "ep_J": ep_J, "ep_F": ep_F, "ep_I": ep_I,
                     "T_I": T_I, "T_IV": T_IV, "w_c": w_c, "w_d": w_d, "lam_e": lam_e, "bg_sel": bg_sel},
        "param_counts": param_counts,
        "max_B_col_sum_err": max_col_err,
        "logL_ev_quantiles": ll_quantiles,
        "logL_ev_nonfinite": ll_nonfinite,
        "metrics": metrics,
    }
    with open(out_json, "w") as f:
        json.dump(rec, f)
    print(f"  DONE rot={rot} seed={seed} elapsed={rec['elapsed_sec']:.1f}s B_err={max_col_err:.2e} T_I={T_I:.2f} T_IV={T_IV:.2f} wC={w_c} wD={w_d} lam={lam_e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    ann_db = json.load(open(ANN_PATH))
    jobs = [(r, s) for r in ROTS for s in SEEDS]
    mine = [j for i, j in enumerate(jobs) if i % args.num_shards == args.shard]
    print(f"[PB-S2B1 shard {args.shard}/{args.num_shards}] {len(mine)} configs on {device}", flush=True)
    for r, s in mine:
        run_config(r, s, ann_db, device)


if __name__ == "__main__":
    main()
