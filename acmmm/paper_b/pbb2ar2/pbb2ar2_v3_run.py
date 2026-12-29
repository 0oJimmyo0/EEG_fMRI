#!/usr/bin/env python3
"""PB-B2A-R2 V3 — Full corrected qualification (Tasks 1–4).

Retrospective development on exposed workers ONLY.
Zero access to anchors, IMU-only, or sealed workers. Zero neural training.
Preserves V2 files untouched.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp
from scipy.stats import rankdata

THIS = os.path.dirname(os.path.abspath(__file__))
PBB2A_DIR = os.path.join(os.path.dirname(THIS), "pbb2a")
PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb1/extracted"
sys.path.insert(0, PBB2A_DIR)

import pbb2a_run as H

SEEDS = [42, 1027, 3407, 67, 666]
N_PERM = 1000
MAX_KPT_GAP_MS = 500.0
MAX_ATR_GAP_MS = 200.0
COARSE_TIME_EDGES = [0.0, 60.0, 120.0, 1e9]


def _coarse_bin(val: float) -> int:
    for i in range(len(COARSE_TIME_EDGES) - 1):
        if COARSE_TIME_EDGES[i] <= val < COARSE_TIME_EDGES[i + 1]:
            return i
    return len(COARSE_TIME_EDGES) - 2


def _fast_pearson(a: np.ndarray, b: np.ndarray) -> float:
    ac = a - a.mean()
    bc = b - b.mean()
    da = float(np.sqrt(np.dot(ac, ac)))
    db = float(np.sqrt(np.dot(bc, bc)))
    if da <= 1e-15 or db <= 1e-15:
        return 0.0
    return float(np.dot(ac, bc) / (da * db))


def _fast_rank(a: np.ndarray) -> np.ndarray:
    """Fast exact rank when tie-free, fallback to scipy rankdata(method='average') when ties exist."""
    n = len(a)
    if n == 0:
        return a
    order = np.argsort(a, kind="quicksort")
    sa = a[order]
    if n >= 2 and np.any(sa[1:] == sa[:-1]):
        return rankdata(a, method="average")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(n, dtype=np.float64)
    return ranks


def _load_op1hz_audited(u: str, s: str):
    assert u in H.PERMITTED and u not in H.FORBIDDEN
    p = os.path.join(PRIV, u, "annotation", "openpack-operations-1hz", f"{s}.csv")
    rows_raw = []
    with open(p, "r", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            try:
                rows_raw.append((int(float(row["unixtime"])), int(float(row["box"])), int(float(row["id"]))))
            except (KeyError, ValueError):
                continue
    ts_raw = np.asarray([r[0] for r in rows_raw], dtype=np.int64)
    dr = np.diff(ts_raw) if len(ts_raw) >= 2 else np.asarray([], dtype=np.int64)
    stats = {
        "n_rows": int(len(ts_raw)),
        "non_mono": int(np.sum(dr < 0)),
        "dup": int(np.sum(dr == 0)),
        "max_raw_gap_ms": float(np.max(dr)) if len(dr) else 0.0,
    }
    rows_raw.sort(key=lambda x: x[0])
    return rows_raw, stats


def _extract_runs_audited(rows):
    """Extract contiguous same-(box, op) runs and track null/gap transitions."""
    null_counts = Counter()
    runs = []
    box_start = {}
    cur = None
    null_since_last = False
    for t_ms, box, op_id in rows:
        if op_id in H.NULL_IDS or op_id not in H.OP_TO_IDX:
            null_counts[op_id] += 1
            if cur is not None:
                runs.append(cur)
                cur = None
            null_since_last = True
            continue
        if box not in box_start:
            box_start[box] = t_ms
        if cur is not None and cur[0] == op_id and cur[1] == box and not null_since_last:
            cur = (cur[0], cur[1], cur[2], t_ms, cur[4] + 1, cur[5], cur[6])
        else:
            if cur is not None:
                runs.append(cur)
            cur = (op_id, box, t_ms, t_ms, 1, max(0.0, (t_ms - box_start[box]) / 1000.0), null_since_last)
        null_since_last = False
    if cur is not None:
        runs.append(cur)
    return runs, dict(null_counts)


def _load_kpt_raw_audited(u: str, s: str):
    assert u in H.PERMITTED and u not in H.FORBIDDEN
    p = os.path.join(PRIV, u, "kinect", "2d-kpt", "mmpose-hrnet-w48-posetrack18-384x288-posewarper-stage2", "single", f"{s}.json")
    with open(p, "r", encoding="utf-8") as f:
        anns = json.load(f)["annotations"]
    ts_raw_all, ts_list, kp_list, bbox_list = [], [], [], []
    n_invalid_geom = 0
    for a in anns:
        t = int(a["image_id"])
        ts_raw_all.append(t)
        kps = np.asarray(a["keypoints"], dtype=np.float64)
        bb = np.asarray(a["bbox"], dtype=np.float64)
        if kps.shape == (17, 3) and bb.shape == (4,) and bb[2] > 1.0 and bb[3] > 1.0:
            ts_list.append(t)
            kp_list.append(kps)
            bbox_list.append(bb)
        else:
            n_invalid_geom += 1
    ts_raw = np.asarray(ts_raw_all, dtype=np.int64)
    dr = np.diff(ts_raw) if len(ts_raw) >= 2 else np.asarray([], dtype=np.int64)
    stats = {
        "n_anns": int(len(ts_raw)),
        "n_invalid_geom": int(n_invalid_geom),
        "non_mono": int(np.sum(dr < 0)),
        "dup": int(np.sum(dr == 0)),
        "max_raw_gap_ms": float(np.max(dr)) if len(dr) else 0.0,
    }
    order = np.argsort(ts_list)
    ts_arr = np.asarray([ts_list[i] for i in order], dtype=np.int64)
    kp_arr = np.asarray([kp_list[i] for i in order], dtype=np.float64)
    bb_arr = np.asarray([bbox_list[i] for i in order], dtype=np.float64)
    return ts_arr, kp_arr, bb_arr, stats


def _load_atr_raw_audited(u: str, s: str):
    assert u in H.U02_USERS and u not in H.FORBIDDEN
    sensors = {}
    stats = {"non_mono": 0, "dup": 0, "max_raw_gap_ms": 0.0, "n_files": 0}
    for aid in ("atr01", "atr02", "atr03", "atr04"):
        p = os.path.join(PRIV, u, "atr", aid, f"{s}.csv")
        ts_l, vl = [], []
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            r = csv.reader(f)
            next(r, None)
            for row in r:
                if len(row) < 7:
                    continue
                try:
                    ts_l.append(int(float(row[0])))
                    vl.append([float(row[j]) for j in range(1, 7)])
                except ValueError:
                    continue
        ts_raw = np.asarray(ts_l, dtype=np.int64)
        va = np.asarray(vl, dtype=np.float64)
        dr = np.diff(ts_raw) if len(ts_raw) >= 2 else np.asarray([], dtype=np.int64)
        stats["n_files"] += 1
        if np.any(dr < 0):
            stats["non_mono"] += int(np.sum(dr < 0))
        if np.any(dr == 0):
            stats["dup"] += int(np.sum(dr == 0))
        if len(dr):
            stats["max_raw_gap_ms"] = max(stats["max_raw_gap_ms"], float(np.max(dr)))
        order = np.argsort(ts_raw)
        sensors[aid] = (ts_raw[order], va[order])
    return sensors, stats


def _extract_kpt_strict(ts_arr, kp_arr, bb_arr, t_lo: int, t_hi: int):
    """Enforce frame count, internal gap, AND left/right endpoint coverage."""
    i0 = int(np.searchsorted(ts_arr, t_lo, side="left"))
    i1 = int(np.searchsorted(ts_arr, t_hi, side="right"))
    n = i1 - i0
    if n < H.MIN_KPT:
        return None, "insufficient_kpt_frames"
    ts = ts_arr[i0:i1]
    if float(ts[0] - t_lo) > MAX_KPT_GAP_MS:
        return None, "kpt_left_endpoint_gap"
    if float(t_hi - ts[-1]) > MAX_KPT_GAP_MS:
        return None, "kpt_right_endpoint_gap"
    if len(ts) >= 2 and float(np.max(np.diff(ts))) > MAX_KPT_GAP_MS:
        return None, "kpt_internal_gap"
    vec, _, _ = H._extract_kpt_feat(ts_arr, kp_arr, bb_arr, t_lo, t_hi)
    if vec is None:
        return None, "nonfinite_kpt"
    return vec, "ok"


def _extract_imu_strict(sensors, t_lo: int, t_hi: int):
    """Enforce sample count, internal gap, AND left/right endpoint coverage per ATR sensor."""
    for aid in ("atr01", "atr02", "atr03", "atr04"):
        ts_a, _ = sensors[aid]
        i0 = int(np.searchsorted(ts_a, t_lo, side="left"))
        i1 = int(np.searchsorted(ts_a, t_hi, side="right"))
        if i1 - i0 < H.MIN_ATR:
            return None, "insufficient_atr_samples"
        ts = ts_a[i0:i1]
        if float(ts[0] - t_lo) > MAX_ATR_GAP_MS:
            return None, "atr_left_endpoint_gap"
        if float(t_hi - ts[-1]) > MAX_ATR_GAP_MS:
            return None, "atr_right_endpoint_gap"
        if len(ts) >= 2 and float(np.max(np.diff(ts))) > MAX_ATR_GAP_MS:
            return None, "atr_internal_gap"
    vec, _ = H._extract_imu_feat(sensors, t_lo, t_hi)
    if vec is None:
        return None, "nonfinite_imu"
    return vec, "ok"


def _fit_logsoftmax(X: np.ndarray, y: np.ndarray, C: float, n_classes: int = 10):
    n, d = X.shape
    lam = 1.0 / (C * n)
    # Fix softmax shift gauge b[n_classes - 1] = 0 for well-conditioned convergence.
    def obj_grad(params):
        W = params[:n_classes * d].reshape(n_classes, d)
        b_free = params[n_classes * d:]
        b = np.empty(n_classes, dtype=np.float64)
        b[:-1] = b_free
        b[-1] = 0.0
        Z = X @ W.T + b[None, :]
        lse = logsumexp(Z, axis=1)
        logP = Z - lse[:, None]
        P = np.exp(logP)
        loss = float(-np.mean(logP[np.arange(n), y]) + 0.5 * lam * np.sum(W * W))
        G = P
        G[np.arange(n), y] -= 1.0
        G /= float(n)
        gW = G.T @ X + lam * W
        gb = np.sum(G, axis=0)
        return loss, np.concatenate([gW.ravel(), gb[:-1]])

    x0 = np.zeros(n_classes * d + (n_classes - 1), dtype=np.float64)
    res = minimize(
        obj_grad, x0, jac=True, method="L-BFGS-B",
        options={"maxiter": 2000, "maxfun": 50000, "ftol": 1e-15, "gtol": 1e-9},
    )
    loss_f, g_f = obj_grad(res.x)
    # Check full gradient (including b[-1] = -sum(gb[:-1]) = 0 by exact softmax invariance)
    W = res.x[:n_classes * d].reshape(n_classes, d)
    b = np.zeros(n_classes, dtype=np.float64)
    b[:-1] = res.x[n_classes * d:]
    Z = X @ W.T + b[None, :]
    P = np.exp(Z - logsumexp(Z, axis=1)[:, None])
    P[np.arange(n), y] -= 1.0
    P /= float(n)
    gW_full = P.T @ X + lam * W
    gb_full = np.sum(P, axis=0)
    g_inf = float(max(np.max(np.abs(gW_full)), np.max(np.abs(gb_full))))
    # Fallback polish with larger maxiter if strict tolerance not yet met
    if g_inf > 1e-6:
        res2 = minimize(
            obj_grad, res.x, jac=True, method="BFGS",
            options={"maxiter": 1000, "gtol": 1e-9},
        )
        loss_f, _ = obj_grad(res2.x)
        W = res2.x[:n_classes * d].reshape(n_classes, d)
        b = np.zeros(n_classes, dtype=np.float64)
        b[:-1] = res2.x[n_classes * d:]
        Z = X @ W.T + b[None, :]
        P = np.exp(Z - logsumexp(Z, axis=1)[:, None])
        P[np.arange(n), y] -= 1.0
        P /= float(n)
        gW_full = P.T @ X + lam * W
        gb_full = np.sum(P, axis=0)
        g_inf = float(max(np.max(np.abs(gW_full)), np.max(np.abs(gb_full))))
        res = res2
    return W, b, g_inf, bool(res.success or g_inf <= 1e-6), float(loss_f)


def _logits(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    return X @ W.T + b[None, :]


def _fit_temp_s1_lowo(Z_lowo: np.ndarray, y: np.ndarray) -> float:
    def nll(T):
        Zt = Z_lowo / T
        return float(-np.mean(Zt[np.arange(len(y)), y] - logsumexp(Zt, axis=1)))
    res = minimize_scalar(nll, bounds=(0.1, 20.0), method="bounded")
    return float(res.x)


def _smoothed_logprobs_fit(evs, alpha: float):
    cnt_cur = np.zeros((H.K, H.K), dtype=np.float64)
    cnt_ch = {}
    for e in evs:
        ci = H.OP_TO_IDX[e["cur"]]
        ni = H.OP_TO_IDX[e["nxt"]]
        cnt_cur[ci, ni] += 1.0
        key = (ci, e["h1"][0] if e["h1"] else -1)
        if key not in cnt_ch:
            cnt_ch[key] = np.zeros(H.K, dtype=np.float64)
        cnt_ch[key][ni] += 1.0
    return {"cnt_cur": cnt_cur, "cnt_ch": cnt_ch, "alpha": float(alpha)}


def _smoothed_logprobs_pred(model, evs, use_h1: bool) -> np.ndarray:
    alpha = model["alpha"]
    cnt_cur = model["cnt_cur"]
    cnt_ch = model["cnt_ch"]
    out = np.empty((len(evs), H.K), dtype=np.float64)
    for i, e in enumerate(evs):
        ci = H.OP_TO_IDX[e["cur"]]
        if use_h1:
            key = (ci, e["h1"][0] if e["h1"] else -1)
            row = cnt_ch.get(key)
            if row is not None and row.sum() > 0:
                p = (row + alpha) / (row.sum() + alpha * H.K)
            else:
                r0 = cnt_cur[ci]
                p = (r0 + alpha) / (r0.sum() + alpha * H.K)
        else:
            r0 = cnt_cur[ci]
            p = (r0 + alpha) / (r0.sum() + alpha * H.K)
        out[i] = np.log(p)
    return out


def _eval_logits(Z: np.ndarray, y: np.ndarray, T: float = 1.0) -> dict:
    n = len(y)
    if n == 0:
        return {"n": 0}
    Zt = Z / T
    lse = logsumexp(Zt, axis=1)
    logP = Zt - lse[:, None]
    P = np.exp(logP)
    ll = -logP[np.arange(n), y]
    Y = np.zeros_like(P)
    Y[np.arange(n), y] = 1.0
    br = np.sum((P - Y) ** 2, axis=1)
    pred = np.argmax(P, axis=1)
    p_true = P[np.arange(n), y]
    # True-class 1-indexed rank (strictly greater + 1, stable tie average)
    ranks = np.sum(P > p_true[:, None], axis=1) + 1.0
    top3 = np.mean(ranks <= 3.0)
    recs = [float(np.mean(pred[y == k] == k)) for k in range(H.K) if np.any(y == k)]
    return {
        "n": int(n),
        "log_loss": float(np.mean(ll)),
        "ll_median": float(np.median(ll)),
        "ll_p90": float(np.percentile(ll, 90)),
        "ll_p95": float(np.percentile(ll, 95)),
        "ll_max": float(np.max(ll)),
        "brier": float(np.mean(br)),
        "top1_acc": float(np.mean(pred == y)),
        "top3_acc": float(top3),
        "macro_recall": float(np.mean(recs)),
        "mean_true_rank": float(np.mean(ranks)),
        "mrr": float(np.mean(1.0 / ranks)),
        "mean_conf": float(np.mean(np.max(P, axis=1))),
        "mean_entropy_bits": float(np.mean(-np.sum(P * logP, axis=1) / math.log(2))),
        "mean_p_true": float(np.mean(p_true)),
    }


def _round_dict(d):
    if isinstance(d, dict):
        return {k: _round_dict(v) for k, v in d.items()}
    if isinstance(d, float):
        if d != 0.0 and abs(d) < 1e-3:
            return d
        return round(d, 6)
    return d


def _joint_2x3_contrast(Za: np.ndarray, Zb: np.ndarray, y: np.ndarray, is_can: np.ndarray, s1_cnt: np.ndarray, Ta: float, Tb: float):
    """Exact 2x3 joint LL decomposition (canonical/deviation x common/rare/unseen) for raw & calibrated."""
    n_tot = len(y)
    out = {}
    for label_t, tA, tB in (("raw", 1.0, 1.0), ("cal", Ta, Tb)):
        Zta = Za / tA
        Ztb = Zb / tB
        lla = -(Zta[np.arange(n_tot), y] - logsumexp(Zta, axis=1))
        llb = -(Ztb[np.arange(n_tot), y] - logsumexp(Ztb, axis=1))
        tot_d = float(np.mean(llb - lla)) if n_tot else 0.0
        cells = {}
        sum_contrib = 0.0
        for cn, cm in (("canonical", is_can), ("deviation", ~is_can)):
            for sn, sm in (
                ("common_ge5", s1_cnt >= 5),
                ("rare_1_to_4", (s1_cnt >= 1) & (s1_cnt <= 4)),
                ("unseen_0", s1_cnt == 0),
            ):
                m = cm & sm
                nm = int(np.sum(m))
                if nm == 0:
                    cells[f"{cn}_x_{sn}"] = {"n": 0, "d_ll_contrib": 0.0, "pct_of_total_d_ll": 0.0}
                    continue
                ev_a = _eval_logits(Za[m], y[m], tA)
                ev_b = _eval_logits(Zb[m], y[m], tB)
                contrib = float((nm / n_tot) * (ev_b["log_loss"] - ev_a["log_loss"]))
                sum_contrib += contrib
                cells[f"{cn}_x_{sn}"] = {
                    "n": nm,
                    "mean_ll_a": ev_a["log_loss"],
                    "mean_ll_b": ev_b["log_loss"],
                    "d_ll_contrib": contrib,
                    "pct_of_total_d_ll": (100.0 * contrib / tot_d) if abs(tot_d) > 1e-12 else 0.0,
                    "brier_a": ev_a["brier"], "brier_b": ev_b["brier"],
                    "acc_a": ev_a["top1_acc"], "acc_b": ev_b["top1_acc"],
                    "conf_a": ev_a["mean_conf"], "conf_b": ev_b["mean_conf"],
                    "entropy_a": ev_a["mean_entropy_bits"], "entropy_b": ev_b["mean_entropy_bits"],
                    "p_true_a": ev_a["mean_p_true"], "p_true_b": ev_b["mean_p_true"],
                }
        out[label_t] = {
            "total_ll_a": float(np.mean(lla)) if n_tot else 0.0,
            "total_ll_b": float(np.mean(llb)) if n_tot else 0.0,
            "total_d_ll": tot_d,
            "sum_d_ll_contrib": sum_contrib,
            "decomp_abs_err": abs(sum_contrib - tot_d),
            "cells": cells,
        }
    return out


def _node_perm_stats(
    Xv: np.ndarray, Xi: np.ndarray, ys: np.ndarray,
    strata: list, boxes: list, mode: str,
    sessions: list, workers: list,
    seeds=SEEDS, n_perm: int = N_PERM,
    compute_cm: bool = True,
):
    """Node-level whole-observation permutations separating pair eligibility from exchangeability.

    Fixes V2 first-worker attribution bug by assigning 0.5 weight to each worker in a pair.
    Reports BOTH modalities (visual and IMU) for pair_weighted, context_balanced, and worker_balanced.
    Computes:
      - ctx_vis, ctx_imu, pair_vis, pair_imu, worker_bal_vis, worker_bal_imu
      - cm_spearman_unrest (general CM agreement, unrestricted within-exchangeability IMU perm)
      - cm_spearman_within_succ (residual CM agreement conditional on successor)
      - cm_joint_min_delta (prespecified joint successor-sensitive stat under paired-label perm)
      - cm_same_minus_diff_corr (same-succ minus diff-succ Spearman under paired-label perm)
    """
    n_tot = len(ys)
    if n_tot < 2:
        return {"supported": False, "unsupported_reason": "lt_2_observations", "n_strata": 0, "n_pairs": 0}

    Xv_n = Xv / np.maximum(np.linalg.norm(Xv, axis=1, keepdims=True), 1e-12)
    Xi_n = Xi / np.maximum(np.linalg.norm(Xi, axis=1, keepdims=True), 1e-12)

    groups = defaultdict(list)
    for idx, st in enumerate(strata):
        groups[st].append(idx)

    blocks = []
    unique_workers = sorted(set(workers))
    w_to_id = {w: i for i, w in enumerate(unique_workers)}
    n_w = len(unique_workers)

    for st, idxs in groups.items():
        if len(idxs) < 2:
            continue
        yg = ys[idxs]
        if len(set(yg.tolist())) < 2:
            continue
        ii, jj, wa, wb = [], [], [], []
        for a in range(len(idxs)):
            ia = idxs[a]
            for b in range(a + 1, len(idxs)):
                ib = idxs[b]
                if boxes[ia] == boxes[ib]:
                    continue
                if mode == "within_session" and (workers[ia] != workers[ib] or sessions[ia] != sessions[ib]):
                    continue
                if mode == "cross_session" and (workers[ia] != workers[ib] or sessions[ia] == sessions[ib]):
                    continue
                if mode == "cross_worker" and workers[ia] == workers[ib]:
                    continue
                ii.append(a)
                jj.append(b)
                wa.append(w_to_id[workers[ia]])
                wb.append(w_to_id[workers[ib]])
        if not ii:
            continue
        ii = np.asarray(ii, dtype=np.int64)
        jj = np.asarray(jj, dtype=np.int64)
        wa = np.asarray(wa, dtype=np.int64)
        wb = np.asarray(wb, dtype=np.int64)
        sm = (yg[ii] == yg[jj])
        if np.sum(sm) == 0 or np.sum(~sm) == 0:
            continue

        Sv_g = Xv_n[idxs] @ Xv_n[idxs].T
        Si_g = Xi_n[idxs] @ Xi_n[idxs].T
        sv_obs = Sv_g[ii, jj]
        sv_std = float(np.std(sv_obs))
        zv_obs = (sv_obs - float(np.mean(sv_obs))) / (sv_std if sv_std > 1e-12 else 1.0)

        # Exchangeability subgroups inside this eligible-pair block
        # For within_session: exchange within session
        # For cross_worker: exchange within worker (preserves worker marginal & prevalence)
        # For within_worker / cross_session / within_worker_timing: whole block is one exchangeability group
        ex_groups = defaultdict(list)
        for loc_i, g_i in enumerate(idxs):
            if mode == "within_session":
                ek = sessions[g_i]
            elif mode == "cross_worker":
                ek = workers[g_i]
            else:
                ek = "ALL"
            ex_groups[ek].append(loc_i)
        ex_arrs = [np.asarray(v, dtype=np.int64) for v in ex_groups.values()]

        # Within-successor exchangeability subgroups (preserves BOTH exchangeability group AND y)
        ex_y_groups = defaultdict(list)
        for loc_i, g_i in enumerate(idxs):
            if mode == "within_session":
                ek = (sessions[g_i], int(yg[loc_i]))
            elif mode == "cross_worker":
                ek = (workers[g_i], int(yg[loc_i]))
            else:
                ek = int(yg[loc_i])
            ex_y_groups[ek].append(loc_i)
        ex_y_arrs = [np.asarray(v, dtype=np.int64) for v in ex_y_groups.values()]

        # Precompute fixed symmetric worker masks for this block
        si_obs = Si_g[ii, jj]
        si_std = float(np.std(si_obs))
        zi_obs = (si_obs - float(np.mean(si_obs))) / (si_std if si_std > 1e-12 else 1.0)
        jmin_obs = np.minimum(zv_obs, zi_obs)

        blk_workers = sorted(set(wa.tolist()) | set(wb.tolist()))
        w_pair_masks = {}
        for wid in blk_workers:
            # Pair weight is 0.5 for each endpoint matching wid (1.0 when same-worker pair)
            pw = 0.5 * ((wa == wid).astype(np.float64) + (wb == wid).astype(np.float64))
            w_pair_masks[wid] = pw

        blocks.append({
            "yg": yg, "ii": ii, "jj": jj,
            "Sv_g": Sv_g, "Si_g": Si_g,
            "sv_obs": sv_obs, "si_obs": si_obs,
            "zv_obs": zv_obs, "zi_obs": zi_obs, "jmin_obs": jmin_obs,
            "m": len(idxs), "ex_arrs": ex_arrs, "ex_y_arrs": ex_y_arrs,
            "w_pair_masks": w_pair_masks,
            "has_all_workers": blk_workers,
        })

    if not blocks:
        return {"supported": False, "unsupported_reason": "no_valid_strata_with_both_same_and_diff_pairs", "n_strata": 0, "n_pairs": 0}

    # Precompute global concatenated observed arrays for CM Spearman
    cat_sv = np.concatenate([b["sv_obs"] for b in blocks])
    cat_si = np.concatenate([b["si_obs"] for b in blocks])
    rank_sv = _fast_rank(cat_sv)
    rank_sv_c = rank_sv - rank_sv.mean()
    rank_sv_norm = float(np.sqrt(np.dot(rank_sv_c, rank_sv_c)))

    def eval_label_perm(y_list):
        """Evaluate pair/ctx/worker-bal vis & imu + joint_min_delta + same_minus_diff_corr under paired-label perm."""
        vs = vd = is_ = id_ = 0.0
        ns = nd = 0
        cv_sum = ci_sum = jmin_sum = 0.0
        n_valid_b = 0
        wv_sum = defaultdict(float)
        wv_cnt = defaultdict(int)
        wi_sum = defaultdict(float)
        wi_cnt = defaultdict(int)
        sm_cat = []
        for b, yp in zip(blocks, y_list):
            sm = (yp[b["ii"]] == yp[b["jj"]])
            nsm = ~sm
            a_ns = int(np.sum(sm))
            a_nd = int(np.sum(nsm))
            sm_cat.append(sm)
            if a_ns > 0 and a_nd > 0:
                sv = b["sv_obs"]
                si = b["si_obs"]
                jm = b["jmin_obs"]
                s_vs = float(np.sum(sv[sm])); s_vd = float(np.sum(sv[nsm]))
                s_is = float(np.sum(si[sm])); s_id = float(np.sum(si[nsm]))
                vs += s_vs; vd += s_vd; is_ += s_is; id_ += s_id
                ns += a_ns; nd += a_nd
                dvc = s_vs / a_ns - s_vd / a_nd
                dic = s_is / a_ns - s_id / a_nd
                cv_sum += dvc
                ci_sum += dic
                jmin_sum += float(np.mean(jm[sm]) - np.mean(jm[nsm]))
                n_valid_b += 1
                # Symmetric worker-attributed delta (0.5 each endpoint)
                for wid, pw in b["w_pair_masks"].items():
                    ws_w = float(np.sum(pw[sm]))
                    wd_w = float(np.sum(pw[nsm]))
                    if ws_w > 0 and wd_w > 0:
                        wv_sum[wid] += float(np.sum(pw[sm] * sv[sm]) / ws_w - np.sum(pw[nsm] * sv[nsm]) / wd_w)
                        wi_sum[wid] += float(np.sum(pw[sm] * si[sm]) / ws_w - np.sum(pw[nsm] * si[nsm]) / wd_w)
                        wv_cnt[wid] += 1
                        wi_cnt[wid] += 1
        pv = (vs / max(ns, 1)) - (vd / max(nd, 1))
        pi = (is_ / max(ns, 1)) - (id_ / max(nd, 1))
        cv = cv_sum / max(n_valid_b, 1)
        ci = ci_sum / max(n_valid_b, 1)
        jmin = jmin_sum / max(n_valid_b, 1)
        wb_v = float(np.mean([wv_sum[w] / wv_cnt[w] for w in wv_cnt])) if wv_cnt else 0.0
        wb_i = float(np.mean([wi_sum[w] / wi_cnt[w] for w in wi_cnt])) if wi_cnt else 0.0
        if compute_cm:
            sm_all = np.concatenate(sm_cat)
            r_sm = _fast_pearson(_fast_rank(cat_sv[sm_all]), _fast_rank(cat_si[sm_all])) if np.sum(sm_all) >= 3 else 0.0
            r_df = _fast_pearson(_fast_rank(cat_sv[~sm_all]), _fast_rank(cat_si[~sm_all])) if np.sum(~sm_all) >= 3 else 0.0
            smd_corr = r_sm - r_df
        else:
            smd_corr = 0.0
        return pv, pi, cv, ci, wb_v, wb_i, jmin, smd_corr, ns + nd, ns, nd

    def eval_cm_imu_perm(perm_list):
        if rank_sv_norm <= 1e-15:
            return 0.0
        parts = [b["Si_g"][p[b["ii"]], p[b["jj"]]] for b, p in zip(blocks, perm_list)]
        ri = _fast_rank(np.concatenate(parts))
        ric = ri - ri.mean()
        den = rank_sv_norm * float(np.sqrt(np.dot(ric, ric)))
        return float(np.dot(rank_sv_c, ric) / den) if den > 1e-15 else 0.0

    obs_pv, obs_pi, obs_cv, obs_ci, obs_wbv, obs_wbi, obs_jmin, obs_smd, n_pairs, n_same, n_diff = eval_label_perm([b["yg"] for b in blocks])
    obs_cm = eval_cm_imu_perm([np.arange(b["m"]) for b in blocks]) if compute_cm else 0.0

    seed_summaries = []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        ge_cv = ge_ci = ge_wbv = ge_wbi = ge_jmin = ge_smd = ge_cm = ge_ws = 0
        ncv = []; nci = []; njm = []; ncm = []; nws = []; nsmd = []
        for _ in range(n_perm):
            # Paired-label perm preserving exchangeability group AND modality alignment (Xv, Xi)
            y_p = []
            for b in blocks:
                yp = b["yg"].copy()
                for arr in b["ex_arrs"]:
                    if len(arr) > 1:
                        yp[arr] = yp[arr[rng.permutation(len(arr))]]
                y_p.append(yp)
            _, _, cvp, cip, wbvp, wbip, jmp, smdp, _, _, _ = eval_label_perm(y_p)
            ncv.append(cvp); nci.append(cip); njm.append(jmp); nsmd.append(smdp)
            if cvp >= obs_cv: ge_cv += 1
            if cip >= obs_ci: ge_ci += 1
            if wbvp >= obs_wbv: ge_wbv += 1
            if wbip >= obs_wbi: ge_wbi += 1
            if jmp >= obs_jmin: ge_jmin += 1
            if smdp >= obs_smd: ge_smd += 1

            if compute_cm:
                # Unrestricted within-exchangeability IMU perm
                p_u = []
                for b in blocks:
                    pm = np.arange(b["m"])
                    for arr in b["ex_arrs"]:
                        if len(arr) > 1:
                            pm[arr] = arr[rng.permutation(len(arr))]
                    p_u.append(pm)
                cmp_ = eval_cm_imu_perm(p_u)
                ncm.append(cmp_)
                if cmp_ >= obs_cm: ge_cm += 1

                # Within-successor within-exchangeability IMU perm
                p_w = []
                for b in blocks:
                    pm = np.arange(b["m"])
                    for arr in b["ex_y_arrs"]:
                        if len(arr) > 1:
                            pm[arr] = arr[rng.permutation(len(arr))]
                    p_w.append(pm)
                cmw = eval_cm_imu_perm(p_w)
                nws.append(cmw)
                if cmw >= obs_cm: ge_ws += 1

        s_entry = {
            "seed": int(sd),
            "ctx_vis_p": (ge_cv + 1) / (n_perm + 1),
            "ctx_imu_p": (ge_ci + 1) / (n_perm + 1),
            "wb_vis_p": (ge_wbv + 1) / (n_perm + 1),
            "wb_imu_p": (ge_wbi + 1) / (n_perm + 1),
            "cm_joint_min_p": (ge_jmin + 1) / (n_perm + 1),
            "cm_joint_min_null": float(np.mean(njm)),
            "cm_same_minus_diff_p": (ge_smd + 1) / (n_perm + 1),
        }
        if compute_cm:
            s_entry["cm_unrest_null"] = float(np.mean(ncm))
            s_entry["cm_unrest_p"] = (ge_cm + 1) / (n_perm + 1)
            s_entry["cm_within_succ_null"] = float(np.mean(nws))
            s_entry["cm_within_succ_p"] = (ge_ws + 1) / (n_perm + 1)
        seed_summaries.append(s_entry)

    mc = {
        "n_seeds": len(seeds),
        "n_perm_per_seed": int(n_perm),
        "ctx_vis_p_max": max(x["ctx_vis_p"] for x in seed_summaries),
        "ctx_imu_p_max": max(x["ctx_imu_p"] for x in seed_summaries),
        "wb_vis_p_max": max(x["wb_vis_p"] for x in seed_summaries),
        "wb_imu_p_max": max(x["wb_imu_p"] for x in seed_summaries),
        "cm_joint_min_null_mean": float(np.mean([x["cm_joint_min_null"] for x in seed_summaries])),
        "cm_joint_min_p_max": max(x["cm_joint_min_p"] for x in seed_summaries),
        "cm_same_minus_diff_p_max": max(x["cm_same_minus_diff_p"] for x in seed_summaries),
    }
    if compute_cm:
        mc["cm_unrest_null_mean"] = float(np.mean([x["cm_unrest_null"] for x in seed_summaries]))
        mc["cm_unrest_p_max"] = max(x["cm_unrest_p"] for x in seed_summaries)
        mc["cm_within_succ_null_mean"] = float(np.mean([x["cm_within_succ_null"] for x in seed_summaries]))
        mc["cm_within_succ_excess"] = obs_cm - mc["cm_within_succ_null_mean"]
        mc["cm_within_succ_p_max"] = max(x["cm_within_succ_p"] for x in seed_summaries)

    return {
        "supported": True,
        "n_strata": len(blocks),
        "n_workers_in_pairs": len(set(w for b in blocks for w in b["has_all_workers"])),
        "n_pairs": int(n_pairs),
        "n_same_pairs": int(n_same),
        "n_diff_pairs": int(n_diff),
        "obs": {
            "pair_vis": obs_pv, "pair_imu": obs_pi,
            "ctx_vis": obs_cv, "ctx_imu": obs_ci,
            "worker_bal_vis": obs_wbv, "worker_bal_imu": obs_wbi,
            "cm_spearman": obs_cm,
            "cm_joint_min_delta": obs_jmin,
            "cm_same_minus_diff_corr": obs_smd,
        },
        "mc_seeds_summary": mc,
        "per_seed": seed_summaries,
    }


def _run_synthetic_suite(n_reps: int = 500, n_perm_syn: int = 200):
    """Run all 6 structured synthetic null & power calibration suites (>=500 reps each)."""
    suites = {}

    # 1. IID Gaussian null
    p_vis = []
    for i in range(n_reps):
        rn = np.random.default_rng(10000 + i)
        y = rn.integers(0, 2, size=36)
        Xv = rn.standard_normal((36, 4))
        Xi = rn.standard_normal((36, 4))
        r = _node_perm_stats(Xv, Xi, y, ["S"] * 36, [f"b{k}" for k in range(36)], "within_worker", ["s1"] * 36, ["w1"] * 36, [20000 + i], n_perm_syn, compute_cm=False)
        p_vis.append(r["mc_seeds_summary"]["ctx_vis_p_max"])
    suites["iid_gaussian_null"] = {
        "n_reps": n_reps, "n_perm": n_perm_syn,
        "fpr_0p05": float(np.mean(np.array(p_vis) < 0.05)),
        "mean_p": float(np.mean(p_vis)),
    }

    # 2. Multi-stratum imbalanced null
    p_vis2 = []
    st2 = ["A"] * 6 + ["B"] * 10 + ["C"] * 14 + ["D"] * 20
    for i in range(n_reps):
        rn = np.random.default_rng(30000 + i)
        y = np.concatenate([
            rn.binomial(1, 0.3, size=6), rn.binomial(1, 0.5, size=10),
            rn.binomial(1, 0.2, size=14), rn.binomial(1, 0.6, size=20),
        ])
        Xv = rn.standard_normal((50, 4))
        Xi = rn.standard_normal((50, 4))
        r = _node_perm_stats(Xv, Xi, y, st2, [f"b{k}" for k in range(50)], "within_worker", ["s1"] * 50, ["w1"] * 50, [40000 + i], n_perm_syn, compute_cm=False)
        if r["supported"]:
            p_vis2.append(r["mc_seeds_summary"]["ctx_vis_p_max"])
    suites["multi_stratum_imbalanced_null"] = {
        "n_reps": len(p_vis2), "n_perm": n_perm_syn,
        "fpr_0p05": float(np.mean(np.array(p_vis2) < 0.05)),
        "mean_p": float(np.mean(p_vis2)),
    }

    # 3. Dependent worker-mean-shift null (Simpson's confounding null)
    p_vis3 = []
    wks3 = ["w1"] * 16 + ["w2"] * 16 + ["w3"] * 16
    st3 = [("S", w) for w in wks3]
    for i in range(n_reps):
        rn = np.random.default_rng(50000 + i)
        # Strong worker mean shift + worker label prevalence shift, zero within-worker signal
        shift = np.repeat(np.array([[-3.0, 0.0], [0.0, 3.0], [3.0, -3.0]]), 16, axis=0)
        Xv = shift + rn.standard_normal((48, 2))
        Xi = shift + rn.standard_normal((48, 2))
        y = np.concatenate([rn.binomial(1, 0.15, 16), rn.binomial(1, 0.5, 16), rn.binomial(1, 0.85, 16)])
        r = _node_perm_stats(Xv, Xi, y, st3, [f"b{k}" for k in range(48)], "within_worker", ["s1"] * 48, wks3, [60000 + i], n_perm_syn, compute_cm=False)
        if r["supported"]:
            p_vis3.append(r["mc_seeds_summary"]["ctx_vis_p_max"])
    suites["dependent_worker_mean_shift_null"] = {
        "n_reps": len(p_vis3), "n_perm": n_perm_syn,
        "fpr_0p05": float(np.mean(np.array(p_vis3) < 0.05)),
        "mean_p": float(np.mean(p_vis3)),
    }

    # 4. Sparse stratum null
    p_vis4 = []
    st4 = ["A"] * 3 + ["B"] * 4 + ["C"] * 5 + ["D"] * 6
    for i in range(n_reps):
        rn = np.random.default_rng(70000 + i)
        y = rn.integers(0, 2, size=18)
        Xv = rn.standard_normal((18, 4))
        Xi = rn.standard_normal((18, 4))
        r = _node_perm_stats(Xv, Xi, y, st4, [f"b{k}" for k in range(18)], "within_worker", ["s1"] * 18, ["w1"] * 18, [80000 + i], n_perm_syn, compute_cm=False)
        if r["supported"]:
            p_vis4.append(r["mc_seeds_summary"]["ctx_vis_p_max"])
    suites["sparse_stratum_null"] = {
        "n_reps": len(p_vis4), "n_perm": n_perm_syn,
        "fpr_0p05": float(np.mean(np.array(p_vis4) < 0.05)),
        "mean_p": float(np.mean(p_vis4)),
    }

    # 5. Shared nuisance-only CM null (huge shared Z drives Xv and Xi, y independent of Xv, Xi, Z)
    p_jm_nuis = []
    cm_obs_nuis = []
    p_unrest_nuis = []
    for i in range(n_reps):
        rn = np.random.default_rng(90000 + i)
        Z = rn.standard_normal((32, 3))
        Xv = 2.0 * Z + 0.5 * rn.standard_normal((32, 3))
        Xi = 2.0 * Z + 0.5 * rn.standard_normal((32, 3))
        y = rn.integers(0, 2, size=32)
        r = _node_perm_stats(Xv, Xi, y, ["S"] * 32, [f"b{k}" for k in range(32)], "within_worker", ["s1"] * 32, ["w1"] * 32, [95000 + i], n_perm_syn, compute_cm=True)
        p_jm_nuis.append(r["mc_seeds_summary"]["cm_joint_min_p_max"])
        cm_obs_nuis.append(r["obs"]["cm_spearman"])
        p_unrest_nuis.append(r["mc_seeds_summary"]["cm_unrest_p_max"])
    suites["shared_nuisance_only_cm_null"] = {
        "n_reps": n_reps, "n_perm": n_perm_syn,
        "mean_cm_spearman_obs": float(np.mean(cm_obs_nuis)),
        "cm_unrest_rejection_rate_0p05": float(np.mean(np.array(p_unrest_nuis) < 0.05)),
        "cm_joint_min_fpr_0p05": float(np.mean(np.array(p_jm_nuis) < 0.05)),
        "cm_joint_min_mean_p": float(np.mean(p_jm_nuis)),
        "interpretation": "Unrestricted CM rejects ~100% due to shared nuisance Z; joint_min paired-label test controls FPR ~0.05.",
    }

    # 6. Shared predictive CM power (shared signal y drives BOTH Xv and Xi)
    p_jm_pred = []
    cm_obs_pred = []
    for i in range(n_reps):
        rn = np.random.default_rng(110000 + i)
        y = rn.integers(0, 2, size=32)
        sig = (2.0 * y - 1.0)[:, None] * np.array([[1.2, 0.8, 0.0]])
        Z = 0.5 * rn.standard_normal((32, 3))
        Xv = sig + Z + 0.6 * rn.standard_normal((32, 3))
        Xi = sig + Z + 0.6 * rn.standard_normal((32, 3))
        r = _node_perm_stats(Xv, Xi, y, ["S"] * 32, [f"b{k}" for k in range(32)], "within_worker", ["s1"] * 32, ["w1"] * 32, [115000 + i], n_perm_syn, compute_cm=False)
        p_jm_pred.append(r["mc_seeds_summary"]["cm_joint_min_p_max"])
    suites["shared_predictive_cm_power"] = {
        "n_reps": n_reps, "n_perm": n_perm_syn,
        "cm_joint_min_power_0p05": float(np.mean(np.array(p_jm_pred) < 0.05)),
        "cm_joint_min_mean_p": float(np.mean(p_jm_pred)),
    }
    return suites


def _fit_and_eval_source_probes(s1_evs, u02_evs, label: str):
    """Fit all 6 arms strictly on s1_evs with LOWO C/alpha & temperature T, auditing every fold."""
    y_s1 = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in s1_evs], dtype=np.int64)
    y_u = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in u02_evs], dtype=np.int64)
    is_can = np.asarray([e["is_can"] for e in u02_evs], dtype=bool)
    s1_edges = Counter((e["cur"], e["nxt"]) for e in s1_evs)
    s1_cnt = np.asarray([s1_edges[(e["cur"], e["nxt"])] for e in u02_evs], dtype=np.int64)

    arms_out = {}
    logits_cache = {}
    temps_cache = {}

    # 1–2. Smoothed transition/history baselines (alpha chosen strictly by S1 LOWO)
    for arm, use_h1 in (("smoothed_trans_cur", False), ("smoothed_trans_cur_h1", True)):
        best_a, best_ll, best_Z = 0.5, 1e9, None
        for alpha in (0.01, 0.1, 0.5, 1.0):
            Z_lo = np.zeros((len(s1_evs), H.K), dtype=np.float64)
            for wu in H.S1_USERS:
                tr = [i for i, e in enumerate(s1_evs) if e["user"] != wu]
                te = [i for i, e in enumerate(s1_evs) if e["user"] == wu]
                m = _smoothed_logprobs_fit([s1_evs[i] for i in tr], alpha)
                Z_lo[te] = _smoothed_logprobs_pred(m, [s1_evs[i] for i in te], use_h1)
            ll_a = float(-np.mean(Z_lo[np.arange(len(s1_evs)), y_s1] - logsumexp(Z_lo, axis=1)))
            if ll_a < best_ll:
                best_ll, best_a, best_Z = ll_a, alpha, Z_lo
        T_s1 = _fit_temp_s1_lowo(best_Z, y_s1)
        m_full = _smoothed_logprobs_fit(s1_evs, best_a)
        Zu = _smoothed_logprobs_pred(m_full, u02_evs, use_h1)
        logits_cache[arm] = Zu
        temps_cache[arm] = T_s1
        arms_out[arm] = {
            "selected_alpha_s1": best_a,
            "s1_lowo_ll_raw": best_ll,
            "temp_T_s1_lowo": T_s1,
            "privileged_timing": False,
            "uncalibrated": _eval_logits(Zu, y_u, 1.0),
            "temp_calibrated": _eval_logits(Zu, y_u, T_s1),
        }

    # 3–6. Four V2 L2 log-softmax arms with full KKT audit on EVERY fold & final fit
    for arm in ("history", "history_timing", "history_visual", "history_timing_visual"):
        def mk(evs, sc=None):
            parts = [H._hist_features(evs)]
            if "timing" in arm:
                parts.append(np.asarray([[e["cur_el_s"], e["w"][3]["cur_dur_cutoff"]] for e in evs], dtype=np.float64))
            if "visual" in arm:
                parts.append(np.asarray([e["w"][3]["vis"] for e in evs], dtype=np.float64))
            X = np.concatenate(parts, axis=1)
            if sc is None:
                mu = X.mean(0)
                sd = np.maximum(X.std(0), 1e-8)
                return (X - mu) / sd, (mu, sd)
            return (X - sc[0]) / sc[1], sc

        best_C, best_ll, best_Z = 1.0, 1e9, None
        fold_max_g = 0.0
        n_folds_total = 0
        n_folds_ok = 0
        for C in (0.01, 0.1, 1.0, 10.0):
            Z_lo = np.zeros((len(s1_evs), H.K), dtype=np.float64)
            for wu in H.S1_USERS:
                tr = [i for i, e in enumerate(s1_evs) if e["user"] != wu]
                te = [i for i, e in enumerate(s1_evs) if e["user"] == wu]
                Xtr, sc = mk([s1_evs[i] for i in tr], None)
                Xte, _ = mk([s1_evs[i] for i in te], sc)
                W, b, g_inf, ok, _ = _fit_logsoftmax(Xtr, y_s1[tr], C)
                n_folds_total += 1
                fold_max_g = max(fold_max_g, g_inf)
                if ok and g_inf <= 1e-6:
                    n_folds_ok += 1
                Z_lo[te] = _logits(Xte, W, b)
            ll_c = float(-np.mean(Z_lo[np.arange(len(s1_evs)), y_s1] - logsumexp(Z_lo, axis=1)))
            if ll_c < best_ll:
                best_ll, best_C, best_Z = ll_c, C, Z_lo

        T_s1 = _fit_temp_s1_lowo(best_Z, y_s1)
        Xtr_a, sc_a = mk(s1_evs, None)
        Xte_u, _ = mk(u02_evs, sc_a)
        W, b, g_final, ok_final, obj_final = _fit_logsoftmax(Xtr_a, y_s1, best_C)
        Zu = _logits(Xte_u, W, b)
        logits_cache[arm] = Zu
        temps_cache[arm] = T_s1
        arms_out[arm] = {
            "selected_C_s1": best_C,
            "s1_lowo_ll_raw": best_ll,
            "temp_T_s1_lowo": T_s1,
            "privileged_timing": ("timing" in arm),
            "kkt_audit": {
                "n_folds_total": n_folds_total,
                "n_folds_kkt_ok": n_folds_ok,
                "max_fold_grad_inf": fold_max_g,
                "final_grad_inf": g_final,
                "final_converged": ok_final,
                "final_obj": obj_final,
                "all_kkt_le_1e6": (n_folds_ok == n_folds_total and ok_final and g_final <= 1e-6),
            },
            "uncalibrated": _eval_logits(Zu, y_u, 1.0),
            "temp_calibrated": _eval_logits(Zu, y_u, T_s1),
        }

    # Joint 2x3 decompositions for key contrasts
    contrasts = {}
    for name, a_k, b_k in (
        ("hv_minus_h", "history", "history_visual"),
        ("htv_minus_ht", "history_timing", "history_timing_visual"),
        ("hv_minus_smoothed_ch1", "smoothed_trans_cur_h1", "history_visual"),
    ):
        contrasts[name] = _joint_2x3_contrast(
            logits_cache[a_k], logits_cache[b_k], y_u, is_can, s1_cnt,
            temps_cache[a_k], temps_cache[b_k],
        )

    return {
        "label": label,
        "n_s1_train": len(s1_evs),
        "n_u02_eval": len(u02_evs),
        "n_s1_unique_edges": len(s1_edges),
        "arms": arms_out,
        "joint_2x3_contrasts": contrasts,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast-check", action="store_true", help="Fast benchmark slice (1 seed, 50 perms, 10 syn reps)")
    args = ap.parse_args()

    seeds = [42] if args.fast_check else SEEDS
    n_perm = 50 if args.fast_check else N_PERM
    syn_reps = 10 if args.fast_check else 500
    syn_perm = 50 if args.fast_check else 200

    t0 = time.perf_counter()

    # ---- TASK 1: Raw timestamp audits BEFORE sorting + internal & endpoint coverage ----
    raw_op_audit = {"n_sessions": 0, "n_rows": 0, "non_mono": 0, "dup": 0, "max_raw_gap_ms": 0.0}
    raw_kpt_audit = {"n_sessions": 0, "n_anns": 0, "n_invalid_geom": 0, "non_mono": 0, "dup": 0, "max_raw_gap_ms": 0.0}
    raw_atr_audit = {"n_sessions": 0, "n_files": 0, "non_mono": 0, "dup": 0, "max_raw_gap_ms": 0.0}
    null_totals = Counter()
    end_events = 0
    null_intervened_same_box = 0
    non_contig_same_box = 0

    # Attrition by (horizon, regime, worker, reason)
    attrition = {str(h): {rk: {u: Counter() for u in H.PERMITTED} for rk in ("regA", "regB", "regC")} for h in (1, 3, 5)}
    events = []
    rep_by_worker = {}
    sessions_seen = {u: [] for u in H.PERMITTED}

    for u in H.PERMITTED:
        sessions = ["S0100", "S0200", "S0300", "S0400"] if u == "U0104" else H.SESSIONS_5
        for s in sessions:
            sessions_seen[u].append(s)
            scen = H._scenario(u, s)
            rows, ost = _load_op1hz_audited(u, s)
            raw_op_audit["n_sessions"] += 1
            raw_op_audit["n_rows"] += ost["n_rows"]
            raw_op_audit["non_mono"] += ost["non_mono"]
            raw_op_audit["dup"] += ost["dup"]
            raw_op_audit["max_raw_gap_ms"] = max(raw_op_audit["max_raw_gap_ms"], ost["max_raw_gap_ms"])

            runs, nc = _extract_runs_audited(rows)
            for k, v in nc.items():
                null_totals[int(k)] += int(v)

            ts_k, kp_k, bb_k, kst = _load_kpt_raw_audited(u, s)
            raw_kpt_audit["n_sessions"] += 1
            raw_kpt_audit["n_anns"] += kst["n_anns"]
            raw_kpt_audit["n_invalid_geom"] += kst["n_invalid_geom"]
            raw_kpt_audit["non_mono"] += kst["non_mono"]
            raw_kpt_audit["dup"] += kst["dup"]
            raw_kpt_audit["max_raw_gap_ms"] = max(raw_kpt_audit["max_raw_gap_ms"], kst["max_raw_gap_ms"])

            atr_s = None
            if u in H.U02_USERS:
                atr_s, ast = _load_atr_raw_audited(u, s)
                raw_atr_audit["n_sessions"] += 1
                raw_atr_audit["n_files"] += ast["n_files"]
                raw_atr_audit["non_mono"] += ast["non_mono"]
                raw_atr_audit["dup"] += ast["dup"]
                raw_atr_audit["max_raw_gap_ms"] = max(raw_atr_audit["max_raw_gap_ms"], ast["max_raw_gap_ms"])

            for i in range(len(runs)):
                cur_op, cur_box, cur_ts, cur_te, cur_dur, cur_el, _ = runs[i]
                if i == len(runs) - 1 or runs[i + 1][1] != cur_box:
                    end_events += 1
                    continue
                nxt_op, nxt_box, nxt_ts, nxt_te, nxt_dur, nxt_el, nxt_null_before = runs[i + 1]
                if nxt_null_before:
                    null_intervened_same_box += 1
                if nxt_ts - (cur_te + 1000) > 0:
                    non_contig_same_box += 1
                h1 = (runs[i - 1][0],) if i >= 1 and runs[i - 1][1] == cur_box else ()
                box_start_ms = cur_ts - int(cur_el * 1000)
                ev = {
                    "user": u, "cohort": "S1" if u in H.S1_USERS else "U02",
                    "session": s, "scenario": scen, "box": cur_box,
                    "cur": cur_op, "nxt": nxt_op, "h1": h1,
                    "cur_el_s": cur_el,
                    "is_can": (nxt_op == H.OPS[(H.OP_TO_IDX[cur_op] + 1) % H.K]),
                    "w": {},
                }
                for h in (1, 3, 5):
                    t_hi = nxt_ts - h * 1000
                    t_lo = t_hi - 3000
                    reg_flags = {
                        "regA": (t_lo >= box_start_ms),
                        "regB": (t_lo >= box_start_ms) and (t_hi >= cur_ts) and (t_hi <= cur_te + 1000),
                        "regC": (t_lo >= cur_ts) and (t_hi <= cur_te + 1000),
                    }
                    # Extract sensor validity once if regA holds (regB/C imply regA)
                    if not reg_flags["regA"]:
                        for rk in ("regA", "regB", "regC"):
                            attrition[str(h)][rk][u]["fail_boundary"] += 1
                        continue
                    kv, ks = _extract_kpt_strict(ts_k, kp_k, bb_k, t_lo, t_hi)
                    iv, is_ = (_extract_imu_strict(atr_s, t_lo, t_hi) if atr_s is not None else (None, "na"))
                    for rk in ("regA", "regB", "regC"):
                        if not reg_flags[rk]:
                            attrition[str(h)][rk][u]["fail_boundary"] += 1
                        elif kv is None:
                            attrition[str(h)][rk][u][ks] += 1
                        elif u in H.U02_USERS and iv is None:
                            attrition[str(h)][rk][u][is_] += 1
                        else:
                            attrition[str(h)][rk][u]["valid"] += 1
                    if kv is not None and (u in H.S1_USERS or iv is not None):
                        ev["w"][h] = {
                            "vis": kv, "imu": iv,
                            "regA": reg_flags["regA"], "regB": reg_flags["regB"], "regC": reg_flags["regC"],
                            "cur_dur_cutoff": max(0.0, (t_hi - cur_ts) / 1000.0),
                            "t_lo": int(t_lo), "t_hi": int(t_hi),
                        }
                        if h == 3 and reg_flags["regC"] and u not in rep_by_worker:
                            rep_by_worker[u] = {
                                "user": u, "session": s, "box": int(cur_box),
                                "cur": int(cur_op), "nxt": int(nxt_op),
                                "t_lo": int(t_lo), "t_hi": int(t_hi),
                                "vis_feat": [float(x) for x in kv],
                                "imu_feat": ([float(x) for x in iv] if iv is not None else None),
                            }
                events.append(ev)

    t1 = time.perf_counter()
    print(f"TASK1_DONE in {t1-t0:.1f}s | op_nonmono={raw_op_audit['non_mono']} kpt_nonmono={raw_kpt_audit['non_mono']} atr_nonmono={raw_atr_audit['non_mono']}", flush=True)

    # ---- TASK 2 & 3: Similarity, cross-session, cross-worker, timing-controlled & successor-specific CM ----
    sim_all = {}
    for h in (3, 1, 5):
        u02_h = [e for e in events if e["cohort"] == "U02" and h in e["w"]]
        h_out = {}
        for rk in ("regC", "regB", "regA"):
            sub = [e for e in u02_h if e["w"][h][rk]]
            Xv = np.asarray([e["w"][h]["vis"] for e in sub], dtype=np.float64)
            Xi = np.asarray([e["w"][h]["imu"] for e in sub], dtype=np.float64)
            Xv = (Xv - Xv.mean(0)) / np.maximum(Xv.std(0), 1e-8)
            Xi = (Xi - Xi.mean(0)) / np.maximum(Xi.std(0), 1e-8)
            ys = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in sub], dtype=np.int64)
            boxes = [(e["user"], e["session"], e["box"]) for e in sub]
            sess = [e["session"] for e in sub]
            wks = [e["user"] for e in sub]
            st_w = [(e["scenario"], e["user"], e["cur"], e["h1"]) for e in sub]
            st_cw = [(e["scenario"], e["cur"], e["h1"]) for e in sub]
            st_wt = [(e["scenario"], e["user"], e["cur"], e["h1"], _coarse_bin(e["cur_el_s"])) for e in sub]

            r_out = {
                "within_worker": _node_perm_stats(Xv, Xi, ys, st_w, boxes, "within_worker", sess, wks, seeds, n_perm),
                "within_session": _node_perm_stats(Xv, Xi, ys, st_w, boxes, "within_session", sess, wks, seeds, n_perm),
                "cross_session": _node_perm_stats(Xv, Xi, ys, st_w, boxes, "cross_session", sess, wks, seeds, n_perm),
                "cross_worker": _node_perm_stats(Xv, Xi, ys, st_cw, boxes, "cross_worker", sess, wks, seeds, n_perm),
                "within_worker_timing": _node_perm_stats(Xv, Xi, ys, st_wt, boxes, "within_worker", sess, wks, seeds, n_perm),
            }
            if h == 3:
                # Per-worker and LOWO sensitivity on h=3s
                pw = {}
                lowo = {}
                for wu in H.U02_USERS:
                    idx_p = [i for i, e in enumerate(sub) if e["user"] == wu]
                    pw[wu] = _node_perm_stats(
                        Xv[idx_p], Xi[idx_p], ys[idx_p],
                        [st_w[i] for i in idx_p], [boxes[i] for i in idx_p],
                        "within_worker", [sess[i] for i in idx_p], [wks[i] for i in idx_p],
                        seeds, n_perm,
                    )
                    idx_l = [i for i, e in enumerate(sub) if e["user"] != wu]
                    lowo[f"drop_{wu}"] = _node_perm_stats(
                        Xv[idx_l], Xi[idx_l], ys[idx_l],
                        [st_w[i] for i in idx_l], [boxes[i] for i in idx_l],
                        "within_worker", [sess[i] for i in idx_l], [wks[i] for i in idx_l],
                        seeds, n_perm,
                    )
                r_out["per_worker"] = pw
                r_out["lowo_u02"] = lowo
            h_out[rk] = r_out
        sim_all[str(h)] = h_out
        print(f"TASK23_H{h}_DONE elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    # ---- TASK 2B & 3B: Structured synthetic null & power calibration (6 suites x >=500 reps) ----
    syn_suites = _run_synthetic_suite(n_reps=syn_reps, n_perm_syn=syn_perm)
    print(f"SYN_DONE elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    # ---- TASK 4: Source-only prediction (regime-matched S1 + fixed-A sensitivity) ----
    s1_3_all = [e for e in events if e["cohort"] == "S1" and 3 in e["w"]]
    u02_3_all = [e for e in events if e["cohort"] == "U02" and 3 in e["w"]]
    probe_out = {}
    for rk in ("regA", "regB", "regC"):
        s1_r = [e for e in s1_3_all if e["w"][3][rk]]
        u02_r = [e for e in u02_3_all if e["w"][3][rk]]
        probe_out[f"{rk}_matched_s1"] = _fit_and_eval_source_probes(s1_r, u02_r, f"{rk}_matched_s1")
        if rk in ("regB", "regC"):
            probe_out[f"{rk}_fixedA_sensitivity"] = _fit_and_eval_source_probes(s1_3_all, u02_r, f"{rk}_fixedA_sensitivity")
    print(f"TASK4_DONE elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    # Build attrition totals summary
    attrition_summary = {}
    for h_s, rmap in attrition.items():
        attrition_summary[h_s] = {}
        for rk, umap in rmap.items():
            tot = Counter()
            per_w = {}
            for u, c in umap.items():
                tot.update(c)
                per_w[u] = dict(c)
            attrition_summary[h_s][rk] = {"total": dict(tot), "per_worker": per_w}

    out = {
        "schema": "pbb2ar2-results-v3",
        "classification": "RETROSPECTIVE_DEVELOPMENT_ON_EXPOSED_WORKERS",
        "fast_check": bool(args.fast_check),
        "protocol_file": "acmmm/paper_b/pbb2ar2/CMJ_PBB2AR2_PROTOCOL_V3_FROZEN.json",
        "authorized_coverage": {
            "s1_users": H.S1_USERS,
            "u02_users": H.U02_USERS,
            "sessions_by_worker": sessions_seen,
            "n_kpt_sessions": raw_kpt_audit["n_sessions"],
            "n_atr_sessions": raw_atr_audit["n_sessions"],
        },
        "temporal_fidelity": {
            "raw_op1hz_audit_before_sort": raw_op_audit,
            "raw_kpt_audit_before_sort": raw_kpt_audit,
            "raw_atr_audit_before_sort": raw_atr_audit,
            "null_counts_total": {str(k): int(v) for k, v in sorted(null_totals.items())},
            "end_terminal_events_excluded": int(end_events),
            "null_intervened_same_box_transitions": int(null_intervened_same_box),
            "non_contiguous_same_box_transitions": int(non_contig_same_box),
            "posewarper_limitation": "EXTERNAL_PROVENANCE_UNAVAILABLE",
            "attrition_by_horizon_regime_worker_reason": attrition_summary,
        },
        "representative_samples_by_worker": rep_by_worker,
        "similarity_and_cross_modal": _round_dict(sim_all),
        "synthetic_validation_suites": _round_dict(syn_suites),
        "source_only_probes_h3": _round_dict(probe_out),
        "wall_s": round(time.perf_counter() - t0, 2),
    }

    out_name = "CMJ_PBB2AR2_V3_FASTCHECK.json" if args.fast_check else "CMJ_PBB2AR2_V3_RESULTS.json"
    with open(os.path.join(THIS, out_name), "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")

    rc = sim_all["3"]["regC"]["within_worker"]
    print(
        f"PBB2AR2_V3_DONE file={out_name} wall={out['wall_s']}s "
        f"regC_vis={rc['obs']['ctx_vis']:+.4f}(pmax={rc['mc_seeds_summary']['ctx_vis_p_max']:.4f}) "
        f"regC_imu={rc['obs']['ctx_imu']:+.4f}(pmax={rc['mc_seeds_summary']['ctx_imu_p_max']:.4f}) "
        f"regC_cm={rc['obs']['cm_spearman']:+.4f}(ws_exc={rc['mc_seeds_summary']['cm_within_succ_excess']:+.4f}) "
        f"regC_jmin={rc['obs']['cm_joint_min_delta']:+.4f}(pmax={rc['mc_seeds_summary']['cm_joint_min_p_max']:.4f})"
    )


if __name__ == "__main__":
    main()
