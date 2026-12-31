#!/usr/bin/env python3
"""PB-S1C — Activity Status (q) vs Semantic Identity (r) under Delay.

Zero training, zero sbj_0/sealed access.
Reuses matched PB-ASY IMU-only (20 ckpts) and S1A A/C/D (60 ckpts).
Evaluates WEAR sbj_1..17, 4 rotations, 5 seeds, all 7 delay regimes.
Saves compact per-participant/regime summaries and seed-42 replay check receipt.
"""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import csv
import json
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
ANN_PATH = os.path.join(PRIV, "pbn3a", "annotations", "60fps", "wear_split_1.json")
STD_DIR = os.path.join(PRIV, "pbn3c", "standardized")
S1A_CKPT = os.path.join(PRIV, "pbs1a", "checkpoints")
IMU_CKPT = os.path.join(PRIV, "pbasy", "checkpoints")
PRIV_OUT = os.path.join(PRIV, "pbs1c")
os.makedirs(PRIV_OUT, exist_ok=True)

HIDDEN = 128
NUM_CLASSES = 19
ROTS = [0, 1, 2, 3]
SEEDS = [42, 1027, 3407, 67, 666]
ARMS = ["A", "C", "D"]
REGIMES = ["fixed0", "fixed1", "fixed2", "fixed4", "fixed8", "iid_uniform_0_8", "correlated_0_8"]
GROUPS = {
    0: ["sbj_1", "sbj_5", "sbj_9", "sbj_13", "sbj_17"],
    1: ["sbj_2", "sbj_6", "sbj_10", "sbj_14"],
    2: ["sbj_3", "sbj_7", "sbj_11", "sbj_15"],
    3: ["sbj_4", "sbj_8", "sbj_12", "sbj_16"],
}
ALL_PARTS = sorted([f"sbj_{i}" for i in range(1, 18)], key=lambda x: int(x.split("_")[1]))
MIX_WS = [0.0, 0.25, 0.5, 0.75, 1.0]
FAC_WS = [0.0, 0.5, 1.0]
BG_OFFS = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]
EMA_GS = [0.5, 0.8]
OFFSETS = list(range(-4, 13))
EPS = 1e-15


class MMModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.inertial_proj = nn.Sequential(nn.Linear(600, HIDDEN), nn.ReLU(), nn.LayerNorm(HIDDEN, eps=1e-5))
        self.visual_proj = nn.Sequential(nn.Linear(2048, HIDDEN), nn.ReLU(), nn.LayerNorm(HIDDEN, eps=1e-5))
        self.gru = nn.GRU(2 * HIDDEN + 2, HIDDEN, num_layers=1, bias=True, batch_first=False)
        self.classifier = nn.Linear(HIDDEN, NUM_CLASSES, bias=True)

    def fwd(self, xi: torch.Tensor, xv: torch.Tensor, delays: np.ndarray, chunk_size: int = 128) -> torch.Tensor:
        T = int(xi.shape[0]); dev = xi.device
        dl = np.asarray(delays, dtype=np.int64)
        s_all = np.arange(T, dtype=np.int64)
        arr_all = s_all + dl
        valid = (dl >= 0) & (arr_all < T)
        s_v, a_v = s_all[valid], arr_all[valid]
        order = np.argsort(a_v, kind="mergesort")
        a_sorted, s_sorted = a_v[order], s_v[order]
        d_sorted = (a_sorted - s_sorted).astype(np.float32)
        h = torch.zeros((1, 1, HIDDEN), dtype=torch.float32, device=dev)
        outs = []
        for a in range(0, T, chunk_size):
            b = min(T, a + chunk_size); L = b - a
            xe = self.inertial_proj(xi[a:b])
            v_agg = torch.zeros((L, HIDDEN), dtype=torch.float32, device=dev)
            v_cnt = torch.zeros((L,), dtype=torch.float32, device=dev)
            d_sum = torch.zeros((L,), dtype=torch.float32, device=dev)
            lo = int(np.searchsorted(a_sorted, a, side="left"))
            hi = int(np.searchsorted(a_sorted, b, side="left"))
            if hi > lo:
                t_idx = torch.as_tensor(a_sorted[lo:hi] - a, dtype=torch.long, device=dev)
                o_idx = torch.as_tensor(s_sorted[lo:hi], dtype=torch.long, device=dev)
                v_agg = v_agg.index_add(0, t_idx, self.visual_proj(xv.index_select(0, o_idx)))
                v_cnt = v_cnt.index_add(0, t_idx, torch.ones((hi - lo,), dtype=torch.float32, device=dev))
                d_sum = d_sum.index_add(0, t_idx, torch.as_tensor(d_sorted[lo:hi], dtype=torch.float32, device=dev))
            md = torch.where(v_cnt > 0, d_sum / torch.clamp(v_cnt, min=1.0), torch.zeros_like(v_cnt)) / 8.0
            y, h = self.gru(torch.cat([xe, v_agg, v_cnt.unsqueeze(-1), md.unsqueeze(-1)], dim=-1).unsqueeze(1), h)
            outs.append(self.classifier(y.squeeze(1)))
        return torch.cat(outs, dim=0)


class IMUModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.inertial_proj = nn.Sequential(nn.Linear(600, HIDDEN), nn.ReLU(), nn.LayerNorm(HIDDEN, eps=1e-5))
        self.gru = nn.GRU(HIDDEN, HIDDEN, num_layers=1, bias=True, batch_first=False)
        self.classifier = nn.Linear(HIDDEN, NUM_CLASSES, bias=True)

    def fwd(self, xi: torch.Tensor, chunk_size: int = 128) -> torch.Tensor:
        T = int(xi.shape[0]); dev = xi.device
        h = torch.zeros((1, 1, HIDDEN), dtype=torch.float32, device=dev)
        outs = []
        for a in range(0, T, chunk_size):
            b = min(T, a + chunk_size)
            y, h = self.gru(self.inertial_proj(xi[a:b]).unsqueeze(1), h)
            outs.append(self.classifier(y.squeeze(1)))
        return torch.cat(outs, dim=0)


def pnum(p: str) -> int:
    return int(p.split("_")[1])


def load_labels_raw(ann_db: dict, participant: str, T: int) -> np.ndarray:
    entry = ann_db["database"][participant]
    intervals = sorted(
        [(float(a["segment"][0]), float(a["segment"][1]), int(a["label_id"]) + 1) for a in entry["annotations"]],
        key=lambda x: x[0],
    )
    midpoints = (np.arange(T, dtype=np.float64) * 0.5) + 0.5
    labels = np.zeros(T, dtype=np.int64)
    j, n_iv = 0, len(intervals)
    for i, m in enumerate(midpoints):
        while j < n_iv and intervals[j][1] < m:
            j += 1
        if j < n_iv and intervals[j][0] <= m <= intervals[j][1]:
            labels[i] = intervals[j][2]
    return labels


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


def log_softmax64(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=1, keepdims=True)
    y = x - m
    return y - np.log(np.sum(np.exp(y), axis=1, keepdims=True))


def factorize_logits(logits: np.ndarray):
    lg = np.asarray(logits, dtype=np.float64)
    p = np.exp(log_softmax64(lg))
    q = np.clip(1.0 - p[:, 0], 0.0, 1.0)
    r = np.exp(log_softmax64(lg[:, 1:19]))
    p_rec = np.empty_like(p)
    p_rec[:, 0] = 1.0 - q
    p_rec[:, 1:19] = q[:, None] * r
    return p, q, r, p_rec


def reconstruct_qr(q: np.ndarray, r: np.ndarray) -> np.ndarray:
    out = np.empty((q.shape[0], 19), dtype=np.float64)
    out[:, 0] = 1.0 - q
    out[:, 1:19] = q[:, None] * r
    return out


def ema_probs(probs: np.ndarray, gamma: float) -> np.ndarray:
    out = np.empty_like(probs)
    out[0] = probs[0]
    g1 = 1.0 - gamma
    for t in range(1, probs.shape[0]):
        out[t] = gamma * probs[t] + g1 * out[t - 1]
    return out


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


def _edit(pred_segs, gt_segs) -> float:
    p = [c for c, _, _ in pred_segs]
    g = [c for c, _, _ in gt_segs]
    m, n = len(p), len(g)
    if m == 0 and n == 0:
        return 1.0
    dp = np.zeros((m + 1, n + 1), np.int32)
    dp[:, 0] = np.arange(m + 1); dp[0, :] = np.arange(n + 1)
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1, dp[i - 1, j - 1] + (0 if p[i - 1] == g[j - 1] else 1))
    return float(1.0 - dp[m, n] / max(m, n))


def _seg_f1(ps, gs, thr: float) -> float:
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
    den = len(ps) + len(gs)
    return float(2 * tp / den) if den > 0 else 0.0


def _binary_auc_ap(y_bin: np.ndarray, scores: np.ndarray):
    pos = int(np.sum(y_bin == 1))
    neg = int(np.sum(y_bin == 0))
    if pos == 0 or neg == 0:
        return None, None
    order = np.argsort(-scores, kind="mergesort")
    ys = y_bin[order]
    tp = np.cumsum(ys == 1, dtype=np.float64)
    fp = np.cumsum(ys == 0, dtype=np.float64)
    # Tie-aware AUROC via rank averaging
    s_sorted = scores[order]
    ranks = np.empty(len(s_sorted), dtype=np.float64)
    i, n = 0, len(s_sorted)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        # Rank 1 = highest score, flip for standard Mann-Whitney
        avg_r = 0.5 * ((n - i) + (n - j + 1))
        ranks[i:j] = avg_r
        i = j
    auroc = float((np.sum(ranks[ys == 1]) - pos * (pos + 1) / 2.0) / (pos * neg))
    # Exact step AUPRC (collapse ties)
    ends = np.flatnonzero(np.r_[s_sorted[:-1] != s_sorted[1:], True])
    tpe = tp[ends]; fpe = fp[ends]
    rec = tpe / pos
    prec = tpe / np.maximum(tpe + fpe, 1.0)
    auprc = float(np.sum(np.diff(np.r_[0.0, rec]) * prec))
    return auroc, auprc


def _cond18_metrics(r: np.ndarray, y: np.ndarray, mask: np.ndarray):
    if not np.any(mask):
        return None, None, None
    rm = r[mask]
    ym = y[mask] - 1  # 0..17
    pred = np.argmax(rm, axis=1)
    acc = float(np.mean(pred == ym))
    nll = float(-np.mean(np.log(np.maximum(rm[np.arange(len(ym)), ym], EPS))))
    cm = np.zeros((18, 18), dtype=np.int64)
    np.add.at(cm, (ym, pred), 1)
    f1s = []
    for c in range(18):
        tp = float(cm[c, c]); fp = float(cm[:, c].sum() - tp); fn = float(cm[c, :].sum() - tp)
        d = 2.0 * tp + fp + fn
        f1s.append(2.0 * tp / d if d > 0 else 0.0)
    return acc, float(np.mean(f1s)), nll


def _prep_part(y: np.ndarray):
    T = len(y)
    ch = np.flatnonzero(y[1:] != y[:-1]) + 1 if T > 1 else np.array([], np.int64)
    dist = np.full(T, 999999, np.int64)
    if len(ch) > 0:
        dist = np.min(np.abs(np.arange(T)[:, None] - ch[None, :]), axis=1)
    stable = dist >= 8
    fg_all = y > 0
    fg_stable = fg_all & stable
    onset = np.zeros(T, dtype=bool)
    trans_list = []
    for ic, c in enumerate(ch):
        py, ny = int(y[c - 1]), int(y[c])
        nxt = int(ch[ic + 1]) if ic + 1 < len(ch) else T
        prv = int(ch[ic - 1]) if ic > 0 else 0
        tt = "FG_to_FG" if (py > 0 and ny > 0) else ("BG_to_FG" if py == 0 else "FG_to_BG")
        trans_list.append((int(c), py, ny, nxt, prv, tt))
        if tt in ("BG_to_FG", "FG_to_FG"):
            onset[c:min(nxt, c + 4)] = True
    return {
        "y": y, "T": T, "ch": ch, "stable": stable, "y_bin": fg_all.astype(np.int64),
        "fg_all": fg_all, "fg_stable": fg_stable, "onset": onset, "trans": trans_list,
        "gs_nobg": _segments(y, True), "gs_withbg": _segments(y, False),
    }


def _score_dist(probs: np.ndarray, q_in: np.ndarray, r_in: np.ndarray, meta: dict):
    y = meta["y"]; T = meta["T"]
    p = np.asarray(probs, dtype=np.float64)
    pred = np.argmax(p, axis=1)
    acc = float(np.mean(pred == y))
    nll = float(-np.mean(np.log(np.maximum(p[np.arange(T), y], EPS))))
    cm = np.zeros((19, 19), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    f1_all = []
    for c in range(19):
        tp = float(cm[c, c]); fp = float(cm[:, c].sum() - tp); fn = float(cm[c, :].sum() - tp)
        d = 2.0 * tp + fp + fn
        f1_all.append(2.0 * tp / d if d > 0 else 0.0)
    ps_nb = _segments(pred, True)
    ps_wb = _segments(pred, False)
    stable = meta["stable"]
    pred_ch = np.zeros(T, dtype=bool)
    if T > 1:
        pred_ch[1:] = pred[1:] != pred[:-1]
    fp1k = float(1000.0 * pred_ch[stable].sum() / max(int(stable.sum()), 1))
    # Binary foreground metrics
    yb = meta["y_bin"]
    q = np.clip(q_in, 0.0, 1.0)
    p_fg = (pred > 0).astype(np.int64)
    tp_b = int(np.sum((yb == 1) & (p_fg == 1)))
    fp_b = int(np.sum((yb == 0) & (p_fg == 1)))
    fn_b = int(np.sum((yb == 1) & (p_fg == 0)))
    tn_b = int(np.sum((yb == 0) & (p_fg == 0)))
    auroc, auprc = _binary_auc_ap(yb, q)
    brier = float(np.mean((q - yb) ** 2))
    bin_nll = float(-np.mean(yb * np.log(np.maximum(q, EPS)) + (1 - yb) * np.log(np.maximum(1.0 - q, EPS))))
    # Conditional 18-class metrics
    c_all_acc, c_all_f1, c_all_nll = _cond18_metrics(r_in, y, meta["fg_all"])
    c_on_acc, c_on_f1, c_on_nll = _cond18_metrics(r_in, y, meta["onset"])
    c_st_acc, c_st_f1, c_st_nll = _cond18_metrics(r_in, y, meta["fg_stable"])
    # Transitions separately by type
    tstats = {}
    for tt in ("BG_to_FG", "FG_to_BG", "FG_to_FG"):
        sub = [x for x in meta["trans"] if x[5] == tt]
        if not sub:
            tstats[tt] = None
            continue
        early_ok = early_tot = early_prev = 0
        pre_false = pre_tot = 0
        d1s, d2s, m1, m2 = [], [], 0, 0
        for c, py, ny, nxt, prv, _ in sub:
            end4 = min(nxt, c + 4)
            if end4 > c:
                seg_p = pred[c:end4]
                early_ok += int(np.sum(seg_p == ny))
                early_prev += int(np.sum(seg_p == py))
                early_tot += int(end4 - c)
            p_start = max(prv, c - 4)
            if c > p_start:
                seg_pre = pred[p_start:c]
                if tt == "BG_to_FG":
                    pre_false += int(np.sum(seg_pre > 0))
                elif tt == "FG_to_BG":
                    pre_false += int(np.sum(seg_pre == 0))
                else:
                    pre_false += int(np.sum(seg_pre == ny))
                pre_tot += int(c - p_start)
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
        tstats[tt] = {
            "n_events": nt,
            "early03_acc": float(early_ok / max(early_tot, 1)),
            "early03_prev_rate": float(early_prev / max(early_tot, 1)),
            "pre_false_rate": float(pre_false / max(pre_tot, 1)),
            "d1_capped": float(np.mean(d1s)),
            "m1_rate": float(m1 / nt),
            "d2_capped": float(np.mean(d2s)),
            "m2_rate": float(m2 / nt),
        }
    return {
        "macro_f1_19": float(np.mean(f1_all)),
        "foreground_macro_f1_18": float(np.mean(f1_all[1:])),
        "accuracy": acc,
        "nll": nll,
        "seg_f1_10_nobg": _seg_f1(ps_nb, meta["gs_nobg"], 0.10),
        "seg_f1_25_nobg": _seg_f1(ps_nb, meta["gs_nobg"], 0.25),
        "seg_f1_50_nobg": _seg_f1(ps_nb, meta["gs_nobg"], 0.50),
        "edit_nobg": _edit(ps_nb, meta["gs_nobg"]),
        "seg_f1_10_withbg": _seg_f1(ps_wb, meta["gs_withbg"], 0.10),
        "seg_f1_25_withbg": _seg_f1(ps_wb, meta["gs_withbg"], 0.25),
        "seg_f1_50_withbg": _seg_f1(ps_wb, meta["gs_withbg"], 0.50),
        "edit_withbg": _edit(ps_wb, meta["gs_withbg"]),
        "stable_acc": float(np.mean(pred[stable] == y[stable])) if stable.any() else None,
        "false_changes_per_1k_stable": fp1k,
        "bin_auroc": auroc,
        "bin_auprc": auprc,
        "bin_brier": brier,
        "bin_nll": bin_nll,
        "bin_tp": tp_b, "bin_fp": fp_b, "bin_fn": fn_b, "bin_tn": tn_b,
        "cond18_all_acc": c_all_acc, "cond18_all_f1": c_all_f1, "cond18_all_nll": c_all_nll,
        "cond18_onset_acc": c_on_acc, "cond18_onset_f1": c_on_f1, "cond18_onset_nll": c_on_nll,
        "cond18_stable_acc": c_st_acc, "cond18_stable_f1": c_st_f1, "cond18_stable_nll": c_st_nll,
        "tstats": tstats,
    }


def _accum_offsets(acc_dict: dict, probs: np.ndarray, meta: dict):
    pred = np.argmax(probs, axis=1)
    y = meta["y"]; T = meta["T"]
    seen = defaultdict(set)
    for c, py, ny, nxt, prv, tt in meta["trans"]:
        for off in OFFSETS:
            t = c + off
            if t < 0 or t >= T:
                continue
            if off >= 0 and t >= nxt:
                continue
            if off < 0 and t < prv:
                continue
            if t in seen[(tt, off)]:
                continue
            seen[(tt, off)].add(t)
            a = acc_dict[tt][off]
            yt = int(y[t])
            a[0] += 1.0
            a[1] += float(pred[t] == yt)
            a[2] += float(pred[t] == py)
            a[3] += float(probs[t, ny])
            a[4] += float(-np.log(max(probs[t, yt], EPS)))


def _boot_ci(arr: np.ndarray, idx: np.ndarray):
    lo, hi = np.percentile(arr[idx].mean(axis=1), [2.5, 97.5], method="linear")
    lo, hi = float(lo), float(hi)
    if lo > hi:
        lo, hi = hi, lo
    return lo, hi


def _paired_boot(va, vb, idx: np.ndarray):
    d = np.asarray([float(a) - float(b) for a, b in zip(va, vb)], dtype=np.float64)
    lo, hi = _boot_ci(d, idx)
    return {
        "mean_diff": float(d.mean()),
        "ci95_low": lo,
        "ci95_high": hi,
        "win_tie_loss": [int(np.sum(d > 0)), int(np.sum(d == 0)), int(np.sum(d < 0))],
    }


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    ann_db = json.load(open(ANN_PATH))

    m_store = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    off_acc = {k: {tt: {off: np.zeros(5, np.float64) for off in OFFSETS} for tt in ("BG_to_FG", "FG_to_BG", "FG_to_FG")}
               for k in ["A_MM/MM", "A_IMU/IMU", "A_IMU/MM", "A_MM/IMU", "A_mix_w0.5",
                         "C_MM/MM", "C_IMU/MM", "D_MM/MM", "D_IMU/MM"]}
    max_rec_err = 0.0
    max_norm_err = 0.0
    trans_counts = {"BG_to_FG": 0, "FG_to_BG": 0, "FG_to_FG": 0}
    class_support = np.zeros(19, dtype=np.int64)

    with torch.no_grad():
        for rot in ROTS:
            ev_parts = GROUPS[rot]
            ev_data = {}
            ev_meta = {}
            for p in ev_parts:
                xi = torch.as_tensor(np.asarray(np.load(os.path.join(STD_DIR, f"rotation{rot}", f"{p}_inertial.npy")), np.float32), device=device)
                xv = torch.as_tensor(np.asarray(np.load(os.path.join(STD_DIR, f"rotation{rot}", f"{p}_visual.npy")), np.float32), device=device)
                y = load_labels_raw(ann_db, p, int(xi.shape[0]))
                ev_data[p] = (xi, xv)
                ev_meta[p] = _prep_part(y)
                class_support += np.bincount(y, minlength=19)[:19]
                for _, _, _, _, _, tt in ev_meta[p]["trans"]:
                    trans_counts[tt] += 1

            for seed in SEEDS:
                # Load IMU-only
                m_imu = IMUModel().to(device)
                ck_i = torch.load(os.path.join(IMU_CKPT, f"method1_rotation{rot}_seed{seed}.pt"), map_location="cpu", weights_only=False)
                m_imu.load_state_dict(ck_i["state_dict"]); m_imu.eval()
                imu_cache = {}
                for p in ev_parts:
                    lg_i = m_imu.fwd(ev_data[p][0]).cpu().numpy().astype(np.float64)
                    pI, qI, rI, pI_rec = factorize_logits(lg_i)
                    max_rec_err = max(max_rec_err, float(np.max(np.abs(pI_rec - pI))))
                    max_norm_err = max(max_norm_err, float(np.max(np.abs(pI_rec.sum(axis=1) - 1.0))))
                    imu_cache[p] = (lg_i, pI, qI, rI, _score_dist(pI_rec, qI, rI, ev_meta[p]))
                    for reg in REGIMES:
                        m_store[reg]["IMU/IMU"][p].append(imu_cache[p][4])
                        if reg == "fixed4":
                            _accum_offsets(off_acc["A_IMU/IMU"], pI_rec, ev_meta[p])

                # Load A/C/D
                for arm in ARMS:
                    mdl = MMModel().to(device)
                    ck = torch.load(os.path.join(S1A_CKPT, f"{arm}_rot{rot}_seed{seed}.pt"), map_location="cpu", weights_only=False)
                    mdl.load_state_dict(ck["state_dict"]); mdl.eval()
                    for reg in REGIMES:
                        for p in ev_parts:
                            meta = ev_meta[p]
                            dl = eval_delay_trace(reg, rot, p, meta["T"])
                            lg_m = mdl.fwd(ev_data[p][0], ev_data[p][1], dl).cpu().numpy().astype(np.float64)
                            pM, qM, rM, pM_rec = factorize_logits(lg_m)
                            max_rec_err = max(max_rec_err, float(np.max(np.abs(pM_rec - pM))))
                            max_norm_err = max(max_norm_err, float(np.max(np.abs(pM_rec.sum(axis=1) - 1.0))))
                            _, pI, qI, rI, sc_imu = imu_cache[p]

                            # Deduplicated canonical evaluations
                            sc_mm = _score_dist(pM_rec, qM, rM, meta)
                            p_im = reconstruct_qr(qI, rM)
                            sc_im = _score_dist(p_im, qI, rM, meta)
                            p_mi = reconstruct_qr(qM, rI)
                            sc_mi = _score_dist(p_mi, qM, rI, meta)
                            m_store[reg][f"{arm}_MM/MM"][p].append(sc_mm)
                            m_store[reg][f"{arm}_IMU/MM"][p].append(sc_im)
                            m_store[reg][f"{arm}_MM/IMU"][p].append(sc_mi)

                            if reg == "fixed4":
                                _accum_offsets(off_acc[f"{arm}_MM/MM"], pM_rec, meta)
                                _accum_offsets(off_acc[f"{arm}_IMU/MM"], p_im, meta)
                                if arm == "A":
                                    _accum_offsets(off_acc["A_MM/IMU"], p_mi, meta)

                            # Probability mixtures (reuse w=0 -> sc_imu, w=1 -> sc_mm)
                            for w in MIX_WS:
                                if w == 0.0:
                                    sc_mix = sc_imu
                                elif w == 1.0:
                                    sc_mix = sc_mm
                                else:
                                    pm = w * pM + (1.0 - w) * pI
                                    qm = np.clip(1.0 - pm[:, 0], 0.0, 1.0)
                                    rm = pm[:, 1:19] / np.maximum(qm[:, None], EPS)
                                    sc_mix = _score_dist(pm, qm, rm, meta)
                                    if reg == "fixed4" and arm == "A" and w == 0.5:
                                        _accum_offsets(off_acc["A_mix_w0.5"], pm, meta)
                                m_store[reg][f"{arm}_mix_w{w}"][p].append(sc_mix)

                            # Factorized mixtures (reuse 4 corners!)
                            for wq in FAC_WS:
                                for wr in FAC_WS:
                                    if (wq, wr) == (0.0, 0.0):
                                        sc_f = sc_imu
                                    elif (wq, wr) == (1.0, 1.0):
                                        sc_f = sc_mm
                                    elif (wq, wr) == (0.0, 1.0):
                                        sc_f = sc_im
                                    elif (wq, wr) == (1.0, 0.0):
                                        sc_f = sc_mi
                                    else:
                                        qf = wq * qM + (1.0 - wq) * qI
                                        rf = wr * rM + (1.0 - wr) * rI
                                        sc_f = _score_dist(reconstruct_qr(qf, rf), qf, rf, meta)
                                    m_store[reg][f"{arm}_fac_wq{wq}_wr{wr}"][p].append(sc_f)

                            # Background-logit offsets (reuse b=0 -> sc_mm)
                            for b in BG_OFFS:
                                if b == 0.0:
                                    sc_b = sc_mm
                                else:
                                    lg_b = lg_m.copy(); lg_b[:, 0] += b
                                    _, q_b, r_b, p_b = factorize_logits(lg_b)
                                    sc_b = _score_dist(p_b, q_b, r_b, meta)
                                m_store[reg][f"{arm}_bgoff_{b}"][p].append(sc_b)

                            # Causal EMA baselines
                            for g in EMA_GS:
                                pe = ema_probs(pM, g)
                                qe = np.clip(1.0 - pe[:, 0], 0.0, 1.0)
                                re = pe[:, 1:19] / np.maximum(qe[:, None], EPS)
                                m_store[reg][f"{arm}_ema_g{g}"][p].append(_score_dist(pe, qe, re, meta))
            print(f"  DONE rot={rot} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    # Aggregate participant-mean metrics (average seed metrics within participant FIRST)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([42])))
    bidx = rng.integers(0, 17, size=(10000, 17))
    SCALAR_METRICS = [
        "macro_f1_19", "foreground_macro_f1_18", "accuracy", "nll",
        "seg_f1_10_nobg", "seg_f1_25_nobg", "seg_f1_50_nobg", "edit_nobg",
        "seg_f1_10_withbg", "seg_f1_25_withbg", "seg_f1_50_withbg", "edit_withbg",
        "stable_acc", "false_changes_per_1k_stable",
        "bin_auroc", "bin_auprc", "bin_brier", "bin_nll",
        "cond18_all_acc", "cond18_all_f1", "cond18_all_nll",
        "cond18_onset_acc", "cond18_onset_f1", "cond18_onset_nll",
        "cond18_stable_acc", "cond18_stable_f1", "cond18_stable_nll",
    ]
    T_METRICS = ["early03_acc", "early03_prev_rate", "pre_false_rate", "d1_capped", "m1_rate", "d2_capped", "m2_rate"]

    summary = {}
    part_f1 = defaultdict(lambda: defaultdict(dict))
    part_nll = defaultdict(lambda: defaultdict(dict))
    csv_rows = []
    for reg in REGIMES:
        summary[reg] = {}
        for ak in sorted(m_store[reg].keys()):
            d_ak = {}
            for mk in SCALAR_METRICS:
                vals = [float(np.mean([x[mk] for x in m_store[reg][ak][p] if x[mk] is not None])) for p in ALL_PARTS]
                arr = np.asarray(vals, dtype=np.float64)
                lo, hi = _boot_ci(arr, bidx)
                d_ak[mk] = {"mean": float(arr.mean()), "ci95_low": lo, "ci95_high": hi}
                if mk == "macro_f1_19":
                    part_f1[reg][ak] = {p: vals[i] for i, p in enumerate(ALL_PARTS)}
                elif mk == "nll":
                    part_nll[reg][ak] = {p: vals[i] for i, p in enumerate(ALL_PARTS)}
                csv_rows.append({"regime": reg, "variant": ak, "metric": mk, "mean": round(float(arr.mean()), 6), "ci95_low": round(lo, 6), "ci95_high": round(hi, 6)})
            # Sum binary confusion across participants (mean over seeds per participant first)
            d_ak["bin_confusion_mean_per_seed"] = {
                k: float(np.sum([np.mean([x[k] for x in m_store[reg][ak][p]]) for p in ALL_PARTS]))
                for k in ("bin_tp", "bin_fp", "bin_fn", "bin_tn")
            }
            # Transition-type metrics
            d_ak["transitions"] = {}
            for tt in ("BG_to_FG", "FG_to_BG", "FG_to_FG"):
                td = {}
                for tm in T_METRICS:
                    pvals = []
                    for p in ALL_PARTS:
                        sv = [x["tstats"][tt][tm] for x in m_store[reg][ak][p] if x["tstats"][tt] is not None]
                        if sv:
                            pvals.append(float(np.mean(sv)))
                    if pvals:
                        td[tm] = float(np.mean(pvals))
                        td["n_participants"] = len(pvals)
                d_ak["transitions"][tt] = td
            summary[reg][ak] = d_ak

    # Contrasts (primary fixed4 A & secondary C/D + all regimes)
    contrasts = {}
    for reg in REGIMES:
        contrasts[reg] = {}
        for arm in ARMS:
            pairs = [
                (f"{arm}_IMU/MM", f"{arm}_MM/MM"),
                (f"{arm}_IMU/MM", "IMU/IMU"),
                (f"{arm}_IMU/MM", f"{arm}_MM/IMU"),
                (f"{arm}_IMU/MM", f"{arm}_mix_w0.5"),
                (f"{arm}_MM/IMU", f"{arm}_MM/MM"),
                (f"{arm}_mix_w0.5", f"{arm}_MM/MM"),
            ]
            for ca, cb in pairs:
                va = [part_f1[reg][ca][p] for p in ALL_PARTS]
                vb = [part_f1[reg][cb][p] for p in ALL_PARTS]
                contrasts[reg][f"{ca}__vs__{cb}"] = _paired_boot(va, vb, bidx)

    # Offset curves
    off_out = {}
    for k, ttdict in off_acc.items():
        off_out[k] = {}
        for tt, odict in ttdict.items():
            off_out[k][tt] = {}
            for off, v in odict.items():
                n = max(float(v[0]), 1.0)
                off_out[k][tt][str(off)] = {
                    "n": int(v[0]), "acc": float(v[1] / n), "prev_rate": float(v[2] / n),
                    "new_prob": float(v[3] / n), "nll": float(v[4] / n),
                }

    out = {
        "schema": "pbs1c-results-v1",
        "elapsed_sec": time.perf_counter() - t0,
        "max_factorization_reconstruction_err": max_rec_err,
        "max_factorization_norm_err": max_norm_err,
        "transition_counts": trans_counts,
        "class_support": class_support.tolist(),
        "summary_by_regime_variant": summary,
        "contrasts_macro_f1_19": contrasts,
        "fixed4_offset_curves": off_out,
    }
    with open(os.path.join(HERE, "CMJ_PBS1C_RESULTS.json"), "w") as f:
        json.dump(out, f, indent=2)
    with open(os.path.join(PRIV_OUT, "participant_f1.json"), "w") as f:
        json.dump({r: dict(part_f1[r]) for r in REGIMES}, f)
    with open(os.path.join(HERE, "CMJ_PBS1C_COMPARISON_TABLE.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["regime", "variant", "metric", "mean", "ci95_low", "ci95_high"])
        w.writeheader(); w.writerows(csv_rows)
    print(f"[PB-S1C DONE] elapsed={time.perf_counter()-t0:.1f}s max_rec={max_rec_err:.3e} max_norm={max_norm_err:.3e}")


if __name__ == "__main__":
    main()
