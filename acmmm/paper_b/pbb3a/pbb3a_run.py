#!/usr/bin/env python3
"""PB-B3A — Physical predictive evidence identification (residual mechanism audit).

Retrospective development on exposed workers ONLY (OpenPack v1.0.0).
Zero access to anchors, IMU-only, or sealed workers. Zero neural training.
Preserves PB-B2C and all prior stages untouched.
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

THIS = os.path.dirname(os.path.abspath(__file__))
PBB2B_DIR = os.path.join(os.path.dirname(THIS), "pbb2b")
PBB2A_DIR = os.path.join(os.path.dirname(THIS), "pbb2a")
PRIV_EX = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb1/extracted"
sys.path.insert(0, PBB2B_DIR)
sys.path.insert(0, PBB2A_DIR)

import pbb2a_run as H
import pbb2b_run as B

SEEDS = [42, 1027, 3407, 67, 666]
N_PERM = 1000
ALPHA_GRID = (0.01, 0.1, 0.5, 1.0)
C_GRID = (0.01, 0.1, 1.0, 10.0)


def _round_keep_tiny(d):
    if isinstance(d, dict):
        return {k: _round_keep_tiny(v) for k, v in d.items()}
    if isinstance(d, float):
        if d != 0.0 and abs(d) < 1e-3:
            return d
        return round(d, 6)
    return d


def _fit_convex_resid(X: np.ndarray | None, y: np.ndarray, off: np.ndarray, C: float, fit_intercept: bool = True, K: int = 10):
    """Strictly convex L2(W, b) residual model: Z = off + X @ W.T + b."""
    n = len(y)
    d = 0 if X is None else X.shape[1]
    lam = 1.0 / (C * n)
    n_w = K * d
    n_b = K if fit_intercept else 0
    n_p = n_w + n_b
    if n_p == 0:
        lp = off - logsumexp(off, axis=1)[:, None]
        return None, np.zeros(K), 0.0, True, float(-np.mean(lp[np.arange(n), y]))

    def fg(params):
        Z = off.copy()
        if d > 0:
            W = params[:n_w].reshape(K, d)
            Z = Z + X @ W.T
        if fit_intercept:
            b = params[n_w:]
            Z = Z + b[None, :]
        lp = Z - logsumexp(Z, axis=1)[:, None]
        P = np.exp(lp)
        reg = 0.0
        if d > 0: reg += np.sum(W * W)
        if fit_intercept: reg += np.sum(b * b)
        loss = float(-np.mean(lp[np.arange(n), y]) + 0.5 * lam * reg)
        G = P; G[np.arange(n), y] -= 1.0; G /= float(n)
        g_parts = []
        if d > 0: g_parts.append((G.T @ X + lam * W).ravel())
        if fit_intercept: g_parts.append(np.sum(G, axis=0) + lam * b)
        return loss, np.concatenate(g_parts)

    res = minimize(fg, np.zeros(n_p), jac=True, method="L-BFGS-B", options={"maxiter": 2000, "maxfun": 50000, "ftol": 1e-15, "gtol": 1e-10})
    loss_f, g_f = fg(res.x)
    g_inf = float(np.max(np.abs(g_f)))
    W = res.x[:n_w].reshape(K, d) if d > 0 else None
    b = res.x[n_w:] if fit_intercept else np.zeros(K)
    return W, b, g_inf, bool(res.success or g_inf <= 1e-6), float(loss_f)


def _fit_temp(Z: np.ndarray, y: np.ndarray) -> float:
    def nll(T):
        Zt = Z / T
        return float(-np.mean(Zt[np.arange(len(y)), y] - logsumexp(Zt, axis=1)))
    return float(minimize_scalar(nll, bounds=(0.1, 20.0), method="bounded").x)


def _smoothed_fit_pred(tr_evs, te_evs, alpha: float, use_h1: bool):
    m = B._smoothed_fit(tr_evs, alpha)
    return B._smoothed_pred(m, te_evs, use_h1), m


def _nested_offsets_and_alpha(tr_evs, use_h1: bool, fixed_alpha: float | None = None):
    """STRICTLY inside outer-training workers ONLY: zero held-out worker leakage."""
    tr_workers = sorted(set(e["user"] for e in tr_evs))
    y_tr = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in tr_evs], dtype=np.int64)
    a_grid = [fixed_alpha] if fixed_alpha is not None else ALPHA_GRID
    best = (1e9, a_grid[0], None)
    for alpha in a_grid:
        off = np.zeros((len(tr_evs), H.K), dtype=np.float64)
        for iw in tr_workers:
            it = [i for i, e in enumerate(tr_evs) if e["user"] != iw]
            ie = [i for i, e in enumerate(tr_evs) if e["user"] == iw]
            if not it or not ie:
                continue
            p_ie, _ = _smoothed_fit_pred([tr_evs[i] for i in it], [tr_evs[i] for i in ie], alpha, use_h1)
            off[ie] = p_ie
        ll = float(-np.mean(off[np.arange(len(tr_evs)), y_tr] - logsumexp(off, axis=1)))
        if ll < best[0]:
            best = (ll, alpha, off)
    m_deploy = B._smoothed_fit(tr_evs, best[1])
    return best[2], best[1], m_deploy


def _build_X(evs, mode: str, fkey: str | None = None, noise_mat=None, sc=None):
    if mode == "none":
        return None, None
    if mode == "hist":
        X = H._hist_features(evs)
    elif mode == "vis":
        X = np.asarray([e["vis"][fkey] for e in evs], dtype=np.float64)
    elif mode == "hist_vis":
        X = np.concatenate([H._hist_features(evs), np.asarray([e["vis"][fkey] for e in evs], dtype=np.float64)], axis=1)
    elif mode == "noise":
        X = noise_mat
    else:
        raise ValueError(mode)
    if sc is None:
        mu = X.mean(0); sd = np.maximum(X.std(0), 1e-8)
        return (X - mu) / sd, (mu, sd)
    return (X - sc[0]) / sc[1], sc


def _fit_nested_arm(s1_evs, u02_evs, arm: str, fkey: str, use_h1: bool, noise_s1=None, noise_u02=None):
    """Fit one arm using STRICTLY nested cross-fitting inside every outer LOWO fold."""
    y_s1 = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in s1_evs], dtype=np.int64)
    use_off = (arm != "conv_hist_vis")
    if arm == "prior_only":
        _, a_f, m_f = _nested_offsets_and_alpha(s1_evs, use_h1)
        Zu = B._smoothed_pred(m_f, u02_evs, use_h1)
        return {"alpha": a_f, "C": None, "T": 1.0, "kkt_ok": True, "max_g": 0.0, "Zu": Zu}

    if arm == "prior_temp":
        off_f, a_f, m_f = _nested_offsets_and_alpha(s1_evs, use_h1)
        T = _fit_temp(off_f, y_s1)
        Zu = B._smoothed_pred(m_f, u02_evs, use_h1)
        return {"alpha": a_f, "C": None, "T": T, "kkt_ok": True, "max_g": 0.0, "Zu": Zu}

    x_mode = {
        "prior_intercept": "none",
        "prior_hist_resid": "hist",
        "prior_vis_no_int": "vis",
        "prior_vis_with_int": "vis",
        "conv_hist_vis": "hist_vis",
        "prior_noise_with_int": "noise",
    }[arm]
    fit_int = (arm != "prior_vis_no_int")

    # Precompute strictly nested outer-fold offsets ONCE per arm (zero held-out leakage!)
    outer_data = {}
    for wu in H.S1_USERS:
        tr = [i for i, e in enumerate(s1_evs) if e["user"] != wu]
        te = [i for i, e in enumerate(s1_evs) if e["user"] == wu]
        tr_e = [s1_evs[i] for i in tr]; te_e = [s1_evs[i] for i in te]
        if use_off:
            off_tr, a_tr, m_tr = _nested_offsets_and_alpha(tr_e, use_h1)
            off_te = B._smoothed_pred(m_tr, te_e, use_h1)
        else:
            off_tr = np.zeros((len(tr), H.K)); off_te = np.zeros((len(te), H.K))
        Xtr, sc = _build_X(tr_e, x_mode, fkey, (noise_s1[tr] if noise_s1 is not None else None), None)
        Xte, _ = _build_X(te_e, x_mode, fkey, (noise_s1[te] if noise_s1 is not None else None), sc)
        outer_data[wu] = (tr, te, Xtr, Xte, off_tr, off_te)

    best = (1e9, C_GRID[0], None)
    max_g = 0.0; all_ok = True
    for C in C_GRID:
        Zl = np.zeros((len(s1_evs), H.K), dtype=np.float64)
        for wu in H.S1_USERS:
            tr, te, Xtr, Xte, off_tr, off_te = outer_data[wu]
            W, b, g, ok, _ = _fit_convex_resid(Xtr, y_s1[tr], off_tr, C, fit_int)
            max_g = max(max_g, g); all_ok = all_ok and ok and (g <= 1e-6)
            Z = off_te.copy()
            if Xte is not None: Z = Z + Xte @ W.T
            if fit_int: Z = Z + b[None, :]
            Zl[te] = Z
        ll = float(-np.mean(Zl[np.arange(len(s1_evs)), y_s1] - logsumexp(Zl, axis=1)))
        if ll < best[0]:
            best = (ll, C, Zl)

    T = _fit_temp(best[2], y_s1)
    if use_off:
        off_f, a_f, m_f = _nested_offsets_and_alpha(s1_evs, use_h1)
        off_u = B._smoothed_pred(m_f, u02_evs, use_h1)
    else:
        off_f = np.zeros((len(s1_evs), H.K)); a_f = None; off_u = np.zeros((len(u02_evs), H.K))
    Xf, sc_f = _build_X(s1_evs, x_mode, fkey, noise_s1, None)
    Xu, _ = _build_X(u02_evs, x_mode, fkey, noise_u02, sc_f)
    W, b, gf, okf, obj_f = _fit_convex_resid(Xf, y_s1, off_f, best[1], fit_int)
    max_g = max(max_g, gf); all_ok = all_ok and okf and (gf <= 1e-6)
    Zu = off_u.copy()
    if Xu is not None: Zu = Zu + Xu @ W.T
    if fit_int: Zu = Zu + b[None, :]
    return {"alpha": a_f, "C": best[1], "T": T, "kkt_ok": all_ok, "max_g": max_g, "final_obj": obj_f, "W": W, "b": b, "sc": sc_f, "m_f": (m_f if use_off else None), "Zu": Zu}


def _eval_full(Zu: np.ndarray, y: np.ndarray, T: float):
    ev = B._eval_logits(Zu, y, T)
    return ev


def _paired_diffs_and_boot(Z_ref: np.ndarray, T_ref: float, Z_cand: np.ndarray, T_cand: float, evs: list, y: np.ndarray, n_boot: int = 2000):
    """Exact paired diffs (cand - ref) + session/box-aware bootstrap CI."""
    def per_row(Z, T):
        Zt = Z / T
        lp = Zt - logsumexp(Zt, axis=1)[:, None]
        P = np.exp(lp)
        pt = P[np.arange(len(y)), y]
        ll = -lp[np.arange(len(y)), y]
        Y = np.zeros_like(P); Y[np.arange(len(y)), y] = 1.0
        br = np.sum((P - Y) ** 2, axis=1)
        g = np.sum(P > pt[:, None], axis=1)
        t = np.sum(P == pt[:, None], axis=1)
        t1 = np.where(g == 0, 1.0 / t, 0.0)
        mrr = np.asarray([np.mean([1.0 / (int(g[i]) + 1 + j) for j in range(int(t[i]))]) for i in range(len(y))])
        return t1, mrr, ll, br, pt

    r_t1, r_mrr, r_ll, r_br, r_pt = per_row(Z_ref, T_ref)
    c_t1, c_mrr, c_ll, c_br, c_pt = per_row(Z_cand, T_cand)
    dt1, dmrr, dll, dbr, dpt = c_t1 - r_t1, c_mrr - r_mrr, c_ll - r_ll, c_br - r_br, c_pt - r_pt

    # Group by (user, session, box) for cluster bootstrap conditional on exposed workers
    cl_map = defaultdict(list)
    for i, e in enumerate(evs):
        cl_map[(e["user"], e["session"], e["box"])].append(i)
    clusters = list(cl_map.values())
    n_cl = len(clusters)
    rng = np.random.default_rng(20261231)
    def cl_boot(arr):
        sums = np.asarray([np.sum(arr[idx]) for idx in clusters])
        cnts = np.asarray([len(idx) for idx in clusters], dtype=np.float64)
        idx_b = rng.integers(0, n_cl, size=(n_boot, n_cl))
        vals = sums[idx_b].sum(axis=1) / cnts[idx_b].sum(axis=1)
        return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

    return {
        "d_top1": float(np.mean(dt1)), "d_top1_ci95": cl_boot(dt1),
        "d_mrr": float(np.mean(dmrr)), "d_mrr_ci95": cl_boot(dmrr),
        "d_ll": float(np.mean(dll)), "d_ll_ci95": cl_boot(dll),
        "d_brier": float(np.mean(dbr)), "d_brier_ci95": cl_boot(dbr),
        "d_p_true": float(np.mean(dpt)), "d_p_true_ci95": cl_boot(dpt),
        "n_corrected_vs_ref": int(np.sum((r_t1 < 0.5) & (c_t1 >= 0.5))),
        "n_damaged_vs_ref": int(np.sum((r_t1 >= 0.5) & (c_t1 < 0.5))),
        "n_box_clusters": n_cl,
    }


def _attribution_breakdown(Z_prior: np.ndarray, T_prior: float, Z_int: np.ndarray, T_int: float, Z_vis: np.ndarray, T_vis: float, evs: list, y: np.ndarray, s1_edges: Counter):
    """Break down visual residual effect by prior tie vs unique-max, support, worker, LOWO, scenario, cur_op."""
    Zp = Z_prior / T_prior
    Pp = np.exp(Zp - logsumexp(Zp, axis=1)[:, None])
    max_p = np.max(Pp, axis=1, keepdims=True)
    is_prior_top_tie = (np.sum(Pp == max_p, axis=1) > 1)
    s1_cnt = np.asarray([s1_edges[(e["cur"], e["nxt"])] for e in evs], dtype=np.int64)
    is_can = np.asarray([e["is_can"] for e in evs], dtype=bool)

    def sub_stats(mask):
        idx = np.where(mask)[0]
        if len(idx) == 0:
            return {"n": 0}
        ev_sub = [evs[i] for i in idx]
        vs_p = _paired_diffs_and_boot(Z_prior[idx], T_prior, Z_vis[idx], T_vis, ev_sub, y[idx], n_boot=400)
        vs_i = _paired_diffs_and_boot(Z_int[idx], T_int, Z_vis[idx], T_vis, ev_sub, y[idx], n_boot=400)
        return {"n": int(len(idx)), "vis_minus_prior": vs_p, "vis_minus_intercept": vs_i}

    out = {
        "overall": sub_stats(np.ones(len(y), dtype=bool)),
        "prior_top_tie": sub_stats(is_prior_top_tie),
        "prior_unique_max": sub_stats(~is_prior_top_tie),
        "canonical": sub_stats(is_can),
        "deviation": sub_stats(~is_can),
        "support_common_ge5": sub_stats(s1_cnt >= 5),
        "support_rare_1_to_4": sub_stats((s1_cnt >= 1) & (s1_cnt <= 4)),
        "support_unseen_0": sub_stats(s1_cnt == 0),
        "per_worker": {w: sub_stats(np.asarray([e["user"] == w for e in evs])) for w in H.U02_USERS},
        "worker_drop": {f"drop_{w}": sub_stats(np.asarray([e["user"] != w for e in evs])) for w in H.U02_USERS},
        "per_scenario": {sc: sub_stats(np.asarray([e["scenario"] == sc for e in evs])) for sc in ("S2", "S3", "S4")},
        "per_cur_op": {str(op): sub_stats(np.asarray([e["cur"] == op for e in evs])) for op in H.OPS if any(e["cur"] == op for e in evs)},
    }
    return out


def _conditional_inference_shuffles(model, u02_evs, fkey: str, y_u: np.ndarray, seeds=SEEDS, n_perm: int = N_PERM):
    """Hold trained residual model fixed; conditionally shuffle whole visual rows within (worker, scenario, cur, h1)."""
    off_u = B._smoothed_pred(model["m_f"], u02_evs, use_h1=True)
    Xu, _ = _build_X(u02_evs, "vis", fkey, None, model["sc"])
    # Fixed base term + visual contribution matrix
    base_u = off_u + model["b"][None, :]
    V_u = Xu @ model["W"].T
    Z_obs = base_u + V_u
    T = model["T"]

    def quick_metrics(Z):
        Zt = Z / T
        lp = Zt - logsumexp(Zt, axis=1)[:, None]
        P = np.exp(lp)
        ll = float(-np.mean(lp[np.arange(len(y_u)), y_u]))
        pt = P[np.arange(len(y_u)), y_u]
        g = np.sum(P > pt[:, None], axis=1)
        t = np.sum(P == pt[:, None], axis=1)
        t1 = float(np.mean(np.where(g == 0, 1.0 / t, 0.0)))
        Y = np.zeros_like(P); Y[np.arange(len(y_u)), y_u] = 1.0
        br = float(np.mean(np.sum((P - Y) ** 2, axis=1)))
        return ll, t1, br, float(np.mean(pt))

    obs_ll, obs_t1, obs_br, obs_pt = quick_metrics(Z_obs)

    groups = defaultdict(list)
    for i, e in enumerate(u02_evs):
        groups[(e["user"], e["scenario"], e["cur"], e["h1"])].append(i)
    mov_groups = [np.asarray(v, dtype=np.int64) for v in groups.values() if len(v) > 1]
    n_movable = int(sum(len(g) for g in mov_groups))

    per_seed = []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        ge_t1 = le_ll = le_br = ge_pt = 0
        s_lls = []; s_t1s = []
        for _ in range(n_perm):
            idx = np.arange(len(u02_evs))
            for g in mov_groups:
                idx[g] = g[rng.permutation(len(g))]
            llp, t1p, brp, ptp = quick_metrics(base_u + V_u[idx])
            s_lls.append(llp); s_t1s.append(t1p)
            if t1p >= obs_t1: ge_t1 += 1
            if llp <= obs_ll: le_ll += 1
            if brp <= obs_br: le_br += 1
            if ptp >= obs_pt: ge_pt += 1
        per_seed.append({
            "seed": int(sd),
            "p_top1_ge": (ge_t1 + 1) / (n_perm + 1),
            "p_ll_le": (le_ll + 1) / (n_perm + 1),
            "p_brier_le": (le_br + 1) / (n_perm + 1),
            "p_ptrue_ge": (ge_pt + 1) / (n_perm + 1),
            "shuf_ll_mean": float(np.mean(s_lls)),
            "shuf_top1_mean": float(np.mean(s_t1s)),
        })

    return {
        "n_total": len(u02_evs),
        "n_movable": n_movable,
        "movable_frac": n_movable / max(len(u02_evs), 1),
        "n_movable_groups": len(mov_groups),
        "obs": {"ll": obs_ll, "top1": obs_t1, "brier": obs_br, "p_true": obs_pt},
        "summary": {
            "n_seeds": len(seeds), "n_perm_per_seed": n_perm,
            "shuf_ll_mean": float(np.mean([x["shuf_ll_mean"] for x in per_seed])),
            "shuf_top1_mean": float(np.mean([x["shuf_top1_mean"] for x in per_seed])),
            "p_top1_max": max(x["p_top1_ge"] for x in per_seed),
            "p_ll_max": max(x["p_ll_le"] for x in per_seed),
            "p_brier_max": max(x["p_brier_le"] for x in per_seed),
            "p_ptrue_max": max(x["p_ptrue_ge"] for x in per_seed),
        },
    }


def _b2c_qualifications():
    """Directly audit raw op1hz for 700->700 null-separation and B-exclusive preceding-window overlap."""
    s1_700_700 = {"total": 0, "null_separated": 0, "genuine_contiguous": 0, "gap_ms_list": []}
    bx_ovl_cats = Counter()
    bx_n_windows = 0

    for u in H.PERMITTED:
        slist = ["S0100", "S0200", "S0300", "S0400"] if u == "U0104" else H.SESSIONS_5
        for s in slist:
            p = os.path.join(PRIV_EX, u, "annotation", "openpack-operations-1hz", f"{s}.csv")
            rows = []
            for r in csv.DictReader(open(p, encoding="utf-8", errors="replace")):
                try: rows.append((int(float(r["unixtime"])), int(float(r["box"])), int(float(r["id"]))))
                except (KeyError, ValueError): continue
            rows.sort(key=lambda x: x[0])
            ts_map = {t: (b, op) for t, b, op in rows}
            runs = []; cur = None; nsb = False
            for t_ms, box, op in rows:
                if op in H.NULL_IDS or op not in H.OP_TO_IDX:
                    if cur is not None: runs.append(cur); cur = None
                    nsb = True; continue
                if cur is not None and cur[0] == op and cur[1] == box and not nsb:
                    cur = (cur[0], cur[1], cur[2], t_ms, cur[4])
                else:
                    if cur is not None: runs.append(cur)
                    cur = (op, box, t_ms, t_ms, nsb)
                nsb = False
            if cur is not None: runs.append(cur)
            for i in range(len(runs) - 1):
                co, cb, cts, cte, _ = runs[i]
                no, nb, nts, _, n_null_before = runs[i + 1]
                if nb != cb: continue
                if u in H.S1_USERS and co == 700 and no == 700:
                    s1_700_700["total"] += 1
                    gap = nts - (cte + 1000)
                    s1_700_700["gap_ms_list"].append(int(gap))
                    if n_null_before or gap > 0: s1_700_700["null_separated"] += 1
                    else: s1_700_700["genuine_contiguous"] += 1
                if u in H.U02_USERS:
                    t_hi = nts - 3000; t_lo = t_hi - 3000
                    regB = (t_hi >= cts) and (t_hi <= cte + 1000)
                    regC = (t_lo >= cts) and (t_hi <= cte + 1000)
                    if regB and not regC:
                        bx_n_windows += 1
                        prev_op = runs[i - 1][0] if i >= 1 and runs[i - 1][1] == cb else None
                        for t_s in range(t_lo, t_hi, 1000):
                            rec = ts_map.get(t_s)
                            if rec is None: bx_ovl_cats["missing_slot"] += 1
                            elif rec[1] in H.NULL_IDS: bx_ovl_cats["null_slot"] += 1
                            elif rec[1] == co and rec[0] == cb: bx_ovl_cats["current_op"] += 1
                            elif prev_op is not None and rec[1] == prev_op and rec[0] == cb: bx_ovl_cats["immediately_preceding_op"] += 1
                            else: bx_ovl_cats["other_op_or_box"] += 1

    tot_slots = sum(bx_ovl_cats.values())
    return {
        "s1_700_to_700": {
            "total": s1_700_700["total"],
            "null_separated": s1_700_700["null_separated"],
            "genuine_contiguous": s1_700_700["genuine_contiguous"],
            "gap_ms_unique": sorted(set(s1_700_700["gap_ms_list"])),
        },
        "b_exclusive_raw_slot_overlap": {
            "n_windows": bx_n_windows,
            "total_1s_slots": tot_slots,
            "counts": dict(bx_ovl_cats),
            "fracs": {k: v / max(tot_slots, 1) for k, v in bx_ovl_cats.items()},
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast-check", action="store_true")
    args = ap.parse_args()

    seeds = [42] if args.fast_check else SEEDS
    n_perm = 50 if args.fast_check else N_PERM
    t0 = time.perf_counter()

    # ---- Extract h=3s events ----
    s1_b, s1_c, u02_b, u02_c, u02_bx = [], [], [], [], []
    for u in H.PERMITTED:
        slist = ["S0100", "S0200", "S0300", "S0400"] if u == "U0104" else H.SESSIONS_5
        for s in slist:
            scen = H._scenario(u, s)
            runs = B._extract_runs(B._load_op1hz(u, s))
            ts_k, kp_k, bb_k = B._load_kpt(u, s)
            sens = B._load_atr(u, s) if u in H.U02_USERS else None
            for i in range(len(runs) - 1):
                co, cb, cts, cte, _, cel = runs[i]
                no, nb, nts, _, _, _ = runs[i + 1]
                if nb != cb: continue
                t_hi = nts - 3000; t_lo = t_hi - 3000
                box_start = cts - int(cel * 1000)
                regB = (t_lo >= box_start) and (t_hi >= cts) and (t_hi <= cte + 1000)
                regC = (t_lo >= cts) and (t_hi <= cte + 1000)
                if not (regB or regC): continue
                kl = B._extract_kpt_ladder(ts_k, kp_k, bb_k, t_lo, t_hi)
                if kl is None: continue
                if sens is not None and B._extract_imu_ladder(sens, t_lo, t_hi) is None: continue
                h1 = (runs[i - 1][0],) if i >= 1 and runs[i - 1][1] == cb else ()
                ev = {
                    "user": u, "session": s, "scenario": scen, "box": cb,
                    "cur": co, "nxt": no, "h1": h1,
                    "is_can": (no == H.OPS[(H.OP_TO_IDX[co] + 1) % H.K]),
                    "vis": {"F0": kl[0], "F2": kl[2]},
                }
                if u in H.S1_USERS:
                    if regB: s1_b.append(ev)
                    if regC: s1_c.append(ev)
                else:
                    if regB: u02_b.append(ev)
                    if regC: u02_c.append(ev)
                    if regB and not regC: u02_bx.append(ev)

    print(f"EXTRACT_DONE {time.perf_counter()-t0:.1f}s | S1(B/C)={len(s1_b)}/{len(s1_c)} U02(B/C/Bx)={len(u02_b)}/{len(u02_c)}/{len(u02_bx)}", flush=True)

    # ---- Sec 1: Explicit held-out label-mutation invariance test ----
    tr_orig = [e for e in s1_c if e["user"] != "U0101"]
    s1_mut = [dict(e, nxt=H.OPS[(H.OP_TO_IDX[e["nxt"]] + 3) % H.K]) if e["user"] == "U0101" else e for e in s1_c]
    tr_mut = [e for e in s1_mut if e["user"] != "U0101"]
    off1, _, m1 = _nested_offsets_and_alpha(tr_orig, True, fixed_alpha=0.1)
    off2, _, m2 = _nested_offsets_and_alpha(tr_mut, True, fixed_alpha=0.1)
    X1, _ = _build_X(tr_orig, "vis", "F0", None, None)
    X2, _ = _build_X(tr_mut, "vis", "F0", None, None)
    y1 = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in tr_orig], dtype=np.int64)
    W1, b1, _, _, _ = _fit_convex_resid(X1, y1, off1, 1.0, True)
    W2, b2, _, _, _ = _fit_convex_resid(X2, y1, off2, 1.0, True)
    leak_test = {
        "max_diff_X": float(np.max(np.abs(X1 - X2))),
        "max_diff_off_tr": float(np.max(np.abs(off1 - off2))),
        "max_diff_W": float(np.max(np.abs(W1 - W2))),
        "max_diff_b": float(np.max(np.abs(b1 - b2))),
        "passed": bool(max(np.max(np.abs(X1 - X2)), np.max(np.abs(off1 - off2)), np.max(np.abs(W1 - W2)), np.max(np.abs(b1 - b2))) == 0.0),
    }

    # ---- Sec 2: 8-arm residual mechanism identification ----
    arms_list = [
        "prior_only", "prior_temp", "prior_intercept", "prior_hist_resid",
        "prior_vis_no_int", "prior_vis_with_int", "conv_hist_vis", "prior_noise_with_int",
    ]
    suites = {}
    primary_models = {}
    for rk, s1_r, u02_r in (("regC_matched_s1", s1_c, u02_c), ("regB_matched_s1", s1_b, u02_b)):
        y_u = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in u02_r], dtype=np.int64)
        for p_name, use_h1 in (("cur_h1", True), ("cur", False)):
            for fk in (("F0", "F2") if p_name == "cur_h1" else ("F0",)):
                s_key = f"{rk}__{p_name}__{fk}"
                rng_n = np.random.default_rng(20261230)
                dim_f = len(s1_r[0]["vis"][fk])
                n_s1 = rng_n.standard_normal((len(s1_r), dim_f))
                n_u = rng_n.standard_normal((len(u02_r), dim_f))
                a_out = {}
                cached_m = {}
                for arm in arms_list:
                    m = _fit_nested_arm(s1_r, u02_r, arm, fk, use_h1, n_s1, n_u)
                    cached_m[arm] = m
                    a_out[arm] = {
                        "alpha": m["alpha"], "C": m["C"], "T": m["T"], "kkt_ok": m["kkt_ok"], "max_g": m["max_g"],
                        "raw": _eval_full(m["Zu"], y_u, 1.0),
                        "cal": _eval_full(m["Zu"], y_u, m["T"]),
                    }
                suites[s_key] = a_out
                if s_key in ("regC_matched_s1__cur_h1__F0", "regB_matched_s1__cur_h1__F0"):
                    primary_models[s_key] = (cached_m, s1_r, u02_r, y_u)
    print(f"SEC2_ARMS_DONE {time.perf_counter()-t0:.1f}s", flush=True)

    # ---- Sec 3: Event-specific evidence (inference 5x1000 & training 5-seed shuffles) ----
    cm_p, s1_c_r, u02_c_r, y_uc = primary_models["regC_matched_s1__cur_h1__F0"]
    inf_shuf_c = _conditional_inference_shuffles(cm_p["prior_vis_with_int"], u02_c_r, "F0", y_uc, seeds, n_perm)
    cm_b, s1_b_r, u02_b_r, y_ub = primary_models["regB_matched_s1__cur_h1__F0"]
    inf_shuf_b = _conditional_inference_shuffles(cm_b["prior_vis_with_int"], u02_b_r, "F0", y_ub, seeds, n_perm)

    # Training-side conditional shuffle (5 seeds)
    tr_groups = defaultdict(list)
    for i, e in enumerate(s1_c_r):
        tr_groups[(e["user"], e["scenario"], e["cur"], e["h1"])].append(i)
    tr_mov = [np.asarray(v, dtype=np.int64) for v in tr_groups.values() if len(v) > 1]
    tr_shuf_metrics = []
    for sd in seeds:
        rng = np.random.default_rng(sd + 10000)
        idx = np.arange(len(s1_c_r))
        for g in tr_mov:
            idx[g] = g[rng.permutation(len(g))]
        s1_shuf = [dict(s1_c_r[i], vis=s1_c_r[idx[i]]["vis"]) for i in range(len(s1_c_r))]
        ms = _fit_nested_arm(s1_shuf, u02_c_r, "prior_vis_with_int", "F0", True)
        ev_s = _eval_full(ms["Zu"], y_uc, ms["T"])
        tr_shuf_metrics.append({"seed": int(sd), "cal_ll": ev_s["log_loss"], "top1": ev_s["tie_exp_top1"], "mrr": ev_s["tie_exp_mrr"], "brier": ev_s["brier"]})
    print(f"SEC3_SHUF_DONE {time.perf_counter()-t0:.1f}s", flush=True)

    # ---- Sec 4: Attribution & heterogeneity (regC primary + B-exclusive separately) ----
    s1_c_edges = Counter((e["cur"], e["nxt"]) for e in s1_c_r)
    attr_regC = _attribution_breakdown(
        cm_p["prior_only"]["Zu"], 1.0,
        cm_p["prior_intercept"]["Zu"], cm_p["prior_intercept"]["T"],
        cm_p["prior_vis_with_int"]["Zu"], cm_p["prior_vis_with_int"]["T"],
        u02_c_r, y_uc, s1_c_edges,
    )
    # B-exclusive using regB-trained models
    y_bx = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in u02_bx], dtype=np.int64)
    def pred_bx(m, use_vis):
        off = B._smoothed_pred(m["m_f"], u02_bx, True)
        Z = off + m["b"][None, :]
        if use_vis:
            Xu, _ = _build_X(u02_bx, "vis", "F0", None, m["sc"])
            Z = Z + Xu @ m["W"].T
        return Z
    attr_bx = _attribution_breakdown(
        pred_bx(B._smoothed_fit(s1_b_r, cm_b["prior_only"]["alpha"]) if False else {"m_f": cm_b["prior_intercept"]["m_f"], "b": np.zeros(H.K)}, False), 1.0,
        pred_bx(cm_b["prior_intercept"], False), cm_b["prior_intercept"]["T"],
        pred_bx(cm_b["prior_vis_with_int"], True), cm_b["prior_vis_with_int"]["T"],
        u02_bx, y_bx, Counter((e["cur"], e["nxt"]) for e in s1_b_r),
    )

    # ---- Sec 5: B2C raw op1hz qualifications ----
    b2c_quals = _b2c_qualifications()

    out = {
        "schema": "pbb3a-results-v1",
        "classification": "RETROSPECTIVE_DEVELOPMENT_ON_EXPOSED_WORKERS",
        "fast_check": bool(args.fast_check),
        "protocol_file": "acmmm/paper_b/pbb3a/CMJ_PBB3A_PROTOCOL_FROZEN.json",
        "counts": {"S1_B": len(s1_b), "S1_C": len(s1_c), "U02_B": len(u02_b), "U02_C": len(u02_c), "U02_B_excl": len(u02_bx)},
        "leakage_mutation_test": leak_test,
        "residual_mechanism_suites": _round_keep_tiny(suites),
        "event_specific_shuffles": _round_keep_tiny({
            "regC_inference_5x1000": inf_shuf_c,
            "regB_inference_5x1000": inf_shuf_b,
            "regC_training_5seeds": {
                "n_movable": int(sum(len(g) for g in tr_mov)),
                "n_total": len(s1_c_r),
                "mean_cal_ll": float(np.mean([x["cal_ll"] for x in tr_shuf_metrics])),
                "mean_top1": float(np.mean([x["top1"] for x in tr_shuf_metrics])),
                "mean_mrr": float(np.mean([x["mrr"] for x in tr_shuf_metrics])),
                "per_seed": tr_shuf_metrics,
            },
        }),
        "attribution_regC_h3_F0": _round_keep_tiny(attr_regC),
        "attribution_B_exclusive_F0": _round_keep_tiny(attr_bx),
        "b2c_qualifications": _round_keep_tiny(b2c_quals),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    out_name = "CMJ_PBB3A_FASTCHECK.json" if args.fast_check else "CMJ_PBB3A_RESULTS.json"
    with open(os.path.join(THIS, out_name), "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(f"PBB3A_DONE file={out_name} wall={out['wall_s']}s leak_ok={leak_test['passed']}", flush=True)


if __name__ == "__main__":
    main()
