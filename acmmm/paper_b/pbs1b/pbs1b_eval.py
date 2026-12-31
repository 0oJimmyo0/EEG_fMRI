#!/usr/bin/env python3
"""PB-S1B — Real-Data Interventions (N/Z/M/S), Transition Analysis, Mixtures & EMA.

Zero retraining: reuses S1A A..E (100 ckpts) and historical PB-ASY M1 IMU-only (20 ckpts).
Evaluates full WEAR sbj_1..17 across 4 rotations, 5 seeds, 7 delay regimes.
"""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import csv
import json
import sys
import time
from collections import defaultdict

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PB = os.path.abspath(os.path.join(HERE, ".."))
for rel in ("pbasy", "pbasy1"):
    p = os.path.abspath(os.path.join(PB, rel))
    if p not in sys.path:
        sys.path.insert(0, p)

from pbasy_common import (  # noqa: E402
    HIDDEN, NUM_CLASSES, REGIME_NAMES, ROTATIONS, SEEDS,
    bootstrap_ci, bootstrap_indices, evaluate_logits_independent_style,
    evaluation_delay_trace, log_softmax_np64, pnum, rotation_splits,
)
from pbasy_models import ArrivalGRUASY1, InertialOnlyASY1, inertial_stream_forward  # noqa: E402
from pbasy1_core import load_features  # noqa: E402
from pbn3b_data import WearDevRepository  # noqa: E402

PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
S1A_CKPT = os.path.join(PRIV, "pbs1a", "checkpoints")
IMU_CKPT = os.path.join(PRIV, "pbasy", "checkpoints")
PRIV_OUT = os.path.join(PRIV, "pbs1b")
os.makedirs(PRIV_OUT, exist_ok=True)

ARMS_MM = ["A", "B", "C", "D", "E"]
INTERVENTIONS = ["N", "Z", "M", "S"]
ALL_PARTS = sorted([f"sbj_{i}" for i in range(1, 18)], key=pnum)
OFFSETS = list(range(-4, 13))
MIX_WS = [0.0, 0.25, 0.5, 0.75, 1.0]
EMA_GS = [0.5, 0.8]
IOUS = [0.10, 0.25, 0.50]


def _forward_intervention(model: ArrivalGRUASY1, xi: torch.Tensor, xv: torch.Tensor, delays: np.ndarray, mode: str, chunk_size: int = 128):
    """Exact N/Z/M/S intervention semantics; vectorized chunk index_add; zero future/pending visual access in N/Z/M."""
    T = int(xi.shape[0]); dev = xi.device
    dl = np.zeros(T, dtype=np.int64) if mode == "S" else np.asarray(delays, dtype=np.int64)
    if mode != "M":
        s_all = np.arange(T, dtype=np.int64)
        arr_all = s_all + dl
        valid = (dl >= 0) & (arr_all < T)
        s_v = s_all[valid]
        a_v = arr_all[valid]
        order = np.argsort(a_v, kind="mergesort")
        a_sorted = a_v[order]
        s_sorted = s_v[order]
        d_sorted = (a_sorted - s_sorted).astype(np.float32)
    h = torch.zeros((1, 1, HIDDEN), dtype=torch.float32, device=dev)
    outs = []
    for a in range(0, T, chunk_size):
        b = min(T, a + chunk_size); L = b - a
        xe = model.inertial_proj(xi[a:b])
        v_agg = torch.zeros((L, HIDDEN), dtype=torch.float32, device=dev)
        v_cnt = torch.zeros((L,), dtype=torch.float32, device=dev)
        d_sum = torch.zeros((L,), dtype=torch.float32, device=dev)
        if mode != "M":
            lo = int(np.searchsorted(a_sorted, a, side="left"))
            hi = int(np.searchsorted(a_sorted, b, side="left"))
            if hi > lo:
                t_idx = torch.as_tensor(a_sorted[lo:hi] - a, dtype=torch.long, device=dev)
                if mode != "Z":
                    o_idx = torch.as_tensor(s_sorted[lo:hi], dtype=torch.long, device=dev)
                    v_emb = model.visual_proj(xv.index_select(0, o_idx))
                    v_agg = v_agg.index_add(0, t_idx, v_emb)
                ones = torch.ones((hi - lo,), dtype=torch.float32, device=dev)
                v_cnt = v_cnt.index_add(0, t_idx, ones)
                d_t = torch.as_tensor(d_sorted[lo:hi], dtype=torch.float32, device=dev)
                d_sum = d_sum.index_add(0, t_idx, d_t)
        mean_delay = torch.where(v_cnt > 0, d_sum / torch.clamp(v_cnt, min=1.0), torch.zeros_like(v_cnt)) / 8.0
        y, h = model.gru(torch.cat([xe, v_agg, v_cnt.unsqueeze(-1), mean_delay.unsqueeze(-1)], dim=-1).unsqueeze(1), h)
        outs.append(model.classifier(y.squeeze(1)))
    return torch.cat(outs, dim=0)


def _segments(seq: np.ndarray, ignore_bg: bool):
    segs = []
    if len(seq) == 0:
        return segs
    cur = int(seq[0]); s0 = 0
    for i in range(1, len(seq)):
        v = int(seq[i])
        if v != cur:
            if not (ignore_bg and cur == 0):
                segs.append((cur, s0, i))
            cur = v; s0 = i
    if not (ignore_bg and cur == 0):
        segs.append((cur, s0, len(seq)))
    return segs


def _edit_score(pred: np.ndarray, gt: np.ndarray, ignore_bg: bool) -> float:
    p = [c for c, _, _ in _segments(pred, ignore_bg)]
    g = [c for c, _, _ in _segments(gt, ignore_bg)]
    m, n = len(p), len(g)
    if m == 0 and n == 0:
        return 1.0
    dp = np.zeros((m + 1, n + 1), np.int32)
    dp[:, 0] = np.arange(m + 1)
    dp[0, :] = np.arange(n + 1)
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if p[i - 1] == g[j - 1] else 1
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1, dp[i - 1, j - 1] + cost)
    return float(1.0 - dp[m, n] / max(m, n))


def _seg_f1(pred: np.ndarray, gt: np.ndarray, iou_thr: float, ignore_bg: bool) -> float:
    ps = _segments(pred, ignore_bg)
    gs = _segments(gt, ignore_bg)
    if len(ps) == 0 and len(gs) == 0:
        return 1.0
    if len(ps) == 0 or len(gs) == 0:
        return 0.0
    used = np.zeros(len(gs), dtype=bool)
    tp = 0
    for pc, p0, p1 in ps:
        best_iou, best_j = 0.0, -1
        for j, (gc, g0, g1) in enumerate(gs):
            if used[j] or gc != pc:
                continue
            inter = max(0, min(p1, g1) - max(p0, g0))
            union = max(p1, g1) - min(p0, g0)
            iou = inter / union if union > 0 else 0.0
            if iou > best_iou:
                best_iou = iou; best_j = j
        if best_iou >= iou_thr and best_j >= 0:
            tp += 1; used[best_j] = True
    fp = len(ps) - tp
    fn = len(gs) - tp
    den = 2 * tp + fp + fn
    return float(2 * tp / den) if den > 0 else 0.0


def _seq_metrics(probs: np.ndarray, y: np.ndarray):
    logits = np.log(np.maximum(probs, 1e-12))
    base = evaluate_logits_independent_style(logits, y)
    pred = base.pop("predictions")
    T = len(y)
    # Changes
    ch = np.flatnonzero(y[1:] != y[:-1]) + 1 if T > 1 else np.array([], np.int64)
    # Stable interior mask (>=8 rows from any change boundary)
    dist = np.full(T, 999999, np.int64)
    if len(ch) > 0:
        dist = np.min(np.abs(np.arange(T)[:, None] - ch[None, :]), axis=1)
    stable = dist >= 8
    pred_ch = np.zeros(T, bool)
    if T > 1:
        pred_ch[1:] = pred[1:] != pred[:-1]
    fp_per_1k = float(1000.0 * pred_ch[stable].sum() / max(int(stable.sum()), 1))
    # First 4 post-change rows accuracy
    pc_mask = np.zeros(T, bool)
    for c in ch:
        pc_mask[c:min(T, c + 4)] = True
    pc03_acc = float(np.mean(pred[pc_mask] == y[pc_mask])) if pc_mask.any() else None
    # First correct & first 2 consecutive correct delay (capped at 12 or next change)
    d1_list, d2_list = [], []
    miss1, miss2 = 0, 0
    for idx_c, c in enumerate(ch):
        nxt = int(ch[idx_c + 1]) if idx_c + 1 < len(ch) else T
        end = min(nxt, c + 13)
        yc = int(y[c])
        f1 = next((t - c for t in range(c, end) if pred[t] == yc), None)
        if f1 is None:
            miss1 += 1; d1_list.append(12)
        else:
            d1_list.append(int(f1))
        f2 = next((t - c for t in range(c, end - 1) if pred[t] == yc and pred[t + 1] == yc), None)
        if f2 is None:
            miss2 += 1; d2_list.append(12)
        else:
            d2_list.append(int(f2))
    n_ch = int(len(ch))
    # End-of-window label sensitivity (proxy: y[min(t+1, T-1)])
    y_end = np.roll(y, -1); y_end[-1] = y[-1]
    end_f1 = evaluate_logits_independent_style(logits, y_end)["macro_f1_19"]
    return {
        "macro_f1_19": base["macro_f1_19"],
        "foreground_macro_f1_18": base["foreground_macro_f1_18"],
        "accuracy": base["accuracy"],
        "ce": float(-np.mean(np.log(np.maximum(probs[np.arange(T), y], 1e-12)))),
        "pc03_acc": pc03_acc,
        "end_label_f1_proxy": end_f1,
        "n_changes": n_ch,
        "stable_n_rows": int(stable.sum()),
        "stable_acc": float(np.mean(pred[stable] == y[stable])) if stable.any() else None,
        "false_changes_per_1k_stable": fp_per_1k,
        "first_correct_delay_capped": float(np.mean(d1_list)) if n_ch > 0 else None,
        "first_correct_miss_rate": float(miss1 / n_ch) if n_ch > 0 else None,
        "first_2consec_delay_capped": float(np.mean(d2_list)) if n_ch > 0 else None,
        "first_2consec_miss_rate": float(miss2 / n_ch) if n_ch > 0 else None,
        "seg_f1_10_nobg": _seg_f1(pred, y, 0.10, True),
        "seg_f1_25_nobg": _seg_f1(pred, y, 0.25, True),
        "seg_f1_50_nobg": _seg_f1(pred, y, 0.50, True),
        "edit_nobg": _edit_score(pred, y, True),
        "seg_f1_10_withbg": _seg_f1(pred, y, 0.10, False),
        "seg_f1_25_withbg": _seg_f1(pred, y, 0.25, False),
        "seg_f1_50_withbg": _seg_f1(pred, y, 0.50, False),
        "edit_withbg": _edit_score(pred, y, False),
    }


def _accum_offsets(acc: dict, probs: np.ndarray, y: np.ndarray):
    T = len(y)
    if T < 2:
        return
    pred = np.argmax(probs, axis=1)
    ch = np.flatnonzero(y[1:] != y[:-1]) + 1
    seen = defaultdict(set)
    for ic, c in enumerate(ch):
        prev_y, new_y = int(y[c - 1]), int(y[c])
        nxt = int(ch[ic + 1]) if ic + 1 < len(ch) else T
        prv = int(ch[ic - 1]) if ic > 0 else 0
        tt = "fg_to_fg" if (prev_y > 0 and new_y > 0) else ("bg_to_fg" if prev_y == 0 else "fg_to_bg")
        for off in OFFSETS:
            t = c + off
            if t < 0 or t >= T:
                continue
            if off >= 0 and t >= nxt:
                continue
            if off < 0 and t < prv:
                continue
            for grp in ("pooled", tt):
                if t in seen[(grp, off)]:
                    continue
                seen[(grp, off)].add(t)
                a = acc[grp][off]
                yt = int(y[t])
                a[0] += 1.0  # count
                a[1] += float(pred[t] == yt)  # acc
                a[2] += float(pred[t] == prev_y)  # prev-label rate
                a[3] += float(probs[t, new_y])  # new-label prob
                a[4] += float(-np.log(max(probs[t, yt], 1e-12)))  # ce


def _ema_probs(probs: np.ndarray, gamma: float) -> np.ndarray:
    out = np.empty_like(probs)
    out[0] = probs[0]
    g1 = 1.0 - gamma
    for t in range(1, len(probs)):
        out[t] = gamma * probs[t] + g1 * out[t - 1]
    return out


def _paired_boot(va, vb, idx):
    d = np.asarray([float(a) - float(b) for a, b in zip(va, vb)], np.float64)
    lo, hi = bootstrap_ci(d, idx)
    if lo > hi:
        lo, hi = hi, lo
    assert lo <= hi
    return {"mean_diff": float(d.mean()), "ci95_low": float(lo), "ci95_high": float(hi),
            "win_tie_loss": [int(np.sum(d > 0)), int(np.sum(d == 0)), int(np.sum(d < 0))]}


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    repo = WearDevRepository()

    # Collect per-(reg, arm_key, part, seed) metrics
    m_store = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    # Offset accumulators for fixed4 A/C/D N, Z, M & IMU
    off_acc = {k: {grp: {off: np.zeros(5, np.float64) for off in OFFSETS} for grp in ("pooled", "fg_to_fg", "bg_to_fg", "fg_to_bg")}
               for k in ["A_N", "C_N", "D_N", "A_Z", "C_Z", "D_Z", "A_M", "C_M", "D_M", "IMU"]}
    mix_store = defaultdict(lambda: defaultdict(list))
    ema_store = defaultdict(lambda: defaultdict(list))
    oracle_store = defaultdict(lambda: defaultdict(list))
    trans_type_counts = defaultdict(int)

    with torch.no_grad():
        for rot in ROTATIONS:
            ev_parts = sorted(rotation_splits(rot)["evaluation"], key=pnum)
            ev_data = {p: load_features(rot, p, repo, device) for p in ev_parts}
            # Count transition types once per participant
            for p in ev_parts:
                y_np = ev_data[p]["labels"].cpu().numpy()
                for c in (np.flatnonzero(y_np[1:] != y_np[:-1]) + 1):
                    py, ny = int(y_np[c - 1]), int(y_np[c])
                    trans_type_counts["fg_to_fg" if (py > 0 and ny > 0) else ("bg_to_fg" if py == 0 else "fg_to_bg")] += 1
                    trans_type_counts["pooled"] += 1

            for seed in SEEDS:
                # Load IMU-only
                m_imu = InertialOnlyASY1().to(device)
                ck_i = torch.load(os.path.join(IMU_CKPT, f"method1_rotation{rot}_seed{seed}.pt"), map_location="cpu", weights_only=False)
                m_imu.load_state_dict(ck_i["state_dict"]); m_imu.eval()
                imu_probs = {}
                for p in ev_parts:
                    d = ev_data[p]
                    lg = inertial_stream_forward(m_imu, d["inertial"], chunk_size=128).cpu().numpy().astype(np.float64)
                    pr = np.exp(log_softmax_np64(lg))
                    imu_probs[p] = pr
                    mt = _seq_metrics(pr, d["labels"].cpu().numpy())
                    for reg in REGIME_NAMES:
                        m_store[reg]["IMU"][p].append(mt)
                    _accum_offsets(off_acc["IMU"], pr, d["labels"].cpu().numpy())

                # Load A..E
                for arm in ARMS_MM:
                    mdl = ArrivalGRUASY1(delay_conditioned=True).to(device)
                    ck = torch.load(os.path.join(S1A_CKPT, f"{arm}_rot{rot}_seed{seed}.pt"), map_location="cpu", weights_only=False)
                    mdl.load_state_dict(ck["state_dict"]); mdl.eval()
                    for reg in REGIME_NAMES:
                        for p in ev_parts:
                            d = ev_data[p]
                            y_np = d["labels"].cpu().numpy()
                            dl = evaluation_delay_trace(reg, rot, p, d["T"])
                            for mode in INTERVENTIONS:
                                if mode == "S" and reg != "fixed0" and reg != "fixed4":
                                    continue  # S is identical across all regimes; evaluate at fixed0/fixed4
                                lg = _forward_intervention(mdl, d["inertial"], d["visual"], dl, mode).cpu().numpy().astype(np.float64)
                                pr = np.exp(log_softmax_np64(lg))
                                mt = _seq_metrics(pr, y_np)
                                m_store[reg][f"{arm}_{mode}"][p].append(mt)
                                if reg == "fixed4" and arm in ("A", "C", "D") and mode in ("N", "Z", "M"):
                                    _accum_offsets(off_acc[f"{arm}_{mode}"], pr, y_np)
                                # Task 4: mixtures, EMA, and diagnostic oracle on fixed4 & fixed0 (A, C, D, N)
                                if mode == "N" and arm in ("A", "C", "D") and reg in ("fixed4", "fixed0", "fixed8", "iid_uniform_0_8", "correlated_0_8"):
                                    for w in MIX_WS:
                                        pm = (1.0 - w) * imu_probs[p] + w * pr
                                        mix_store[(reg, arm, w)][p].append(evaluate_logits_independent_style(np.log(np.maximum(pm, 1e-12)), y_np)["macro_f1_19"])
                                    for g in EMA_GS:
                                        pe = _ema_probs(pr, g)
                                        ema_store[(reg, arm, g)][p].append(evaluate_logits_independent_style(np.log(np.maximum(pe, 1e-12)), y_np)["macro_f1_19"])
                                    # Label-informed per-row selection oracle (descriptive only!)
                                    p_i = imu_probs[p]
                                    use_mm = pr[np.arange(len(y_np)), y_np] >= p_i[np.arange(len(y_np)), y_np]
                                    po = np.where(use_mm[:, None], pr, p_i)
                                    oracle_store[(reg, arm)][p].append(evaluate_logits_independent_style(np.log(np.maximum(po, 1e-12)), y_np)["macro_f1_19"])
            print(f"  DONE rot={rot} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    # Aggregate participant-mean metrics (average seed metrics within participant FIRST)
    idx = bootstrap_indices(n=17, draws=10000, seed=42)
    KEY_METRICS = [
        "macro_f1_19", "foreground_macro_f1_18", "accuracy", "ce", "pc03_acc", "end_label_f1_proxy",
        "stable_acc", "false_changes_per_1k_stable", "first_correct_delay_capped", "first_correct_miss_rate",
        "first_2consec_delay_capped", "first_2consec_miss_rate",
        "seg_f1_10_nobg", "seg_f1_25_nobg", "seg_f1_50_nobg", "edit_nobg",
        "seg_f1_10_withbg", "seg_f1_25_withbg", "seg_f1_50_withbg", "edit_withbg",
    ]
    arm_keys = ["IMU"] + [f"{a}_{m}" for a in ARMS_MM for m in INTERVENTIONS]
    summary = {}
    part_f1 = defaultdict(lambda: defaultdict(dict))
    csv_rows = []
    for reg in REGIME_NAMES:
        summary[reg] = {}
        for ak in arm_keys:
            if ak not in m_store[reg]:
                continue
            summary[reg][ak] = {}
            for mk in KEY_METRICS:
                vals = [float(np.mean([x[mk] for x in m_store[reg][ak][p] if x[mk] is not None])) for p in ALL_PARTS]
                arr = np.asarray(vals, np.float64)
                lo, hi = bootstrap_ci(arr, idx)
                if lo > hi: lo, hi = hi, lo
                summary[reg][ak][mk] = {"mean": float(arr.mean()), "ci95_low": float(lo), "ci95_high": float(hi)}
                if mk == "macro_f1_19":
                    part_f1[reg][ak] = {p: vals[i] for i, p in enumerate(ALL_PARTS)}
                csv_rows.append({"regime": reg, "arm_mode": ak, "metric": mk, "mean": round(float(arr.mean()), 6), "ci95_low": round(float(lo), 6), "ci95_high": round(float(hi), 6)})

    # Contrasts (primary fixed4 & descriptive across others)
    PAIRS = [
        ("D_N", "A_N"), ("C_N", "A_N"), ("D_N", "C_N"),
        ("A_N", "IMU"), ("C_N", "IMU"), ("D_N", "IMU"),
        ("A_N", "A_Z"), ("A_N", "A_M"),
        ("C_N", "C_Z"), ("C_N", "C_M"),
        ("D_N", "D_Z"), ("D_N", "D_M"),
        ("B_N", "B_Z"), ("B_N", "B_M"),
    ]
    contrasts = {}
    for reg in REGIME_NAMES:
        contrasts[reg] = {}
        for ca, cb in PAIRS:
            if ca not in part_f1[reg] or cb not in part_f1[reg]:
                continue
            va = [part_f1[reg][ca][p] for p in ALL_PARTS]
            vb = [part_f1[reg][cb][p] for p in ALL_PARTS]
            contrasts[reg][f"{ca}-{cb}"] = _paired_boot(va, vb, idx)

    # Offset tables
    off_out = {}
    for k, gdict in off_acc.items():
        off_out[k] = {}
        for grp, odict in gdict.items():
            off_out[k][grp] = {}
            for off, v in odict.items():
                n = max(float(v[0]), 1.0)
                off_out[k][grp][str(off)] = {"n": int(v[0]), "acc": float(v[1] / n), "prev_rate": float(v[2] / n), "new_prob": float(v[3] / n), "ce": float(v[4] / n)}

    # Mixture, EMA, Oracle summaries
    mix_out = {f"{r}_{a}_w{w}": float(np.mean([np.mean(mix_store[(r, a, w)][p]) for p in ALL_PARTS]))
               for (r, a, w) in sorted(mix_store.keys())}
    ema_out = {f"{r}_{a}_g{g}": float(np.mean([np.mean(ema_store[(r, a, g)][p]) for p in ALL_PARTS]))
               for (r, a, g) in sorted(ema_store.keys())}
    orc_out = {f"{r}_{a}": float(np.mean([np.mean(oracle_store[(r, a)][p]) for p in ALL_PARTS]))
               for (r, a) in sorted(oracle_store.keys())}

    out = {
        "schema": "pbs1b-results-v1",
        "elapsed_sec": time.perf_counter() - t0,
        "transition_type_counts": dict(trans_type_counts),
        "summary_by_regime_arm_mode": summary,
        "contrasts_macro_f1_19": contrasts,
        "fixed4_offset_curves": off_out,
        "mixtures_macro_f1_19": mix_out,
        "ema_macro_f1_19": ema_out,
        "oracle_descriptive_macro_f1_19": orc_out,
    }
    with open(os.path.join(HERE, "CMJ_PBS1B_RESULTS.json"), "w") as f:
        json.dump(out, f, indent=2)
    with open(os.path.join(PRIV_OUT, "participant_f1.json"), "w") as f:
        json.dump({r: dict(part_f1[r]) for r in REGIME_NAMES}, f)
    with open(os.path.join(HERE, "CMJ_PBS1B_COMPARISON_TABLE.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["regime", "arm_mode", "metric", "mean", "ci95_low", "ci95_high"])
        w.writeheader(); w.writerows(csv_rows)
    print(f"[PB-S1B DONE] elapsed={time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
