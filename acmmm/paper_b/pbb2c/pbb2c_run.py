#!/usr/bin/env python3
"""PB-B2C — Procedural support and boundary mechanisms.

Retrospective development on exposed workers ONLY (OpenPack v1.0.0).
Zero access to anchors, IMU-only, or sealed workers. Zero neural training.
Preserves PB-B2B and all prior stages untouched.
"""
from __future__ import annotations

import argparse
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
PRIV_OUT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb2c"
os.makedirs(PRIV_OUT, exist_ok=True)
sys.path.insert(0, PBB2B_DIR)
sys.path.insert(0, PBB2A_DIR)

import pbb2a_run as H
import pbb2b_run as B

SEEDS = [42, 1027, 3407, 67, 666]
N_PERM = 1000
EXPOSURE_LEVELS = [0, 1, 2, 4, 8, "full"]


def _round_keep_tiny(d):
    if isinstance(d, dict):
        return {k: _round_keep_tiny(v) for k, v in d.items()}
    if isinstance(d, float):
        if d != 0.0 and abs(d) < 1e-3:
            return d
        return round(d, 6)
    return d


def _fit_strict_convex_offset(X: np.ndarray, y: np.ndarray, offset: np.ndarray | None, C: float, n_classes: int = 10):
    """Strictly convex L2(W, b) with optional fixed log-prior offset."""
    n, d = X.shape
    lam = 1.0 / (C * n)
    off = np.zeros((n, n_classes), dtype=np.float64) if offset is None else offset

    def fg(params):
        W = params[:n_classes * d].reshape(n_classes, d)
        b = params[n_classes * d:]
        Z = off + X @ W.T + b[None, :]
        lse = logsumexp(Z, axis=1)
        lp = Z - lse[:, None]
        P = np.exp(lp)
        loss = float(-np.mean(lp[np.arange(n), y]) + 0.5 * lam * (np.sum(W * W) + np.sum(b * b)))
        G = P
        G[np.arange(n), y] -= 1.0
        G /= float(n)
        gW = G.T @ X + lam * W
        gb = np.sum(G, axis=0) + lam * b
        return loss, np.concatenate([gW.ravel(), gb])

    x0 = np.zeros(n_classes * d + n_classes, dtype=np.float64)
    res = minimize(fg, x0, jac=True, method="L-BFGS-B", options={"maxiter": 2000, "maxfun": 50000, "ftol": 1e-15, "gtol": 1e-10})
    loss_f, g_f = fg(res.x)
    g_inf = float(np.max(np.abs(g_f)))
    W = res.x[:n_classes * d].reshape(n_classes, d)
    b = res.x[n_classes * d:]
    return W, b, g_inf, bool(res.success or g_inf <= 1e-6), float(loss_f), float(np.abs(np.sum(b)))


def _fit_temp(Z: np.ndarray, y: np.ndarray) -> float:
    def nll(T):
        Zt = Z / T
        return float(-np.mean(Zt[np.arange(len(y)), y] - logsumexp(Zt, axis=1)))
    return float(minimize_scalar(nll, bounds=(0.1, 20.0), method="bounded").x)


def _mk_X(evs, fkey: str | None = None, include_hist: bool = True, sc=None):
    parts = []
    if include_hist:
        parts.append(H._hist_features(evs))
    if fkey is not None:
        parts.append(np.asarray([e["vis"][fkey] for e in evs], dtype=np.float64))
    X = np.concatenate(parts, axis=1)
    if sc is None:
        mu = X.mean(0); sd = np.maximum(X.std(0), 1e-8)
        return (X - mu) / sd, (mu, sd)
    return (X - sc[0]) / sc[1], sc


def _fit_s1_lowo_model(s1_evs, fkey: str | None, include_hist: bool = True, use_offset: bool = False, alpha_off: float = 0.1, fixed_C: float | None = None):
    y_s1 = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in s1_evs], dtype=np.int64)
    # Optional cross-fitted log-prior offset (strictly leave-one-worker-out inside S1: zero self-counting!)
    off_s1 = None
    m_full_off = None
    if use_offset:
        off_s1 = np.zeros((len(s1_evs), H.K), dtype=np.float64)
        for wu in H.S1_USERS:
            tr = [i for i, e in enumerate(s1_evs) if e["user"] != wu]
            te = [i for i, e in enumerate(s1_evs) if e["user"] == wu]
            m_lo = B._smoothed_fit([s1_evs[i] for i in tr], alpha_off)
            off_s1[te] = B._smoothed_pred(m_lo, [s1_evs[i] for i in te], use_h1=True)
        m_full_off = B._smoothed_fit(s1_evs, alpha_off)

    c_grid = [fixed_C] if fixed_C is not None else [0.01, 0.1, 1.0, 10.0]
    best = (1e9, c_grid[0], None)
    max_g = 0.0
    for C in c_grid:
        Zl = np.zeros((len(s1_evs), H.K), dtype=np.float64)
        for wu in H.S1_USERS:
            tr = [i for i, e in enumerate(s1_evs) if e["user"] != wu]
            te = [i for i, e in enumerate(s1_evs) if e["user"] == wu]
            Xtr, sc = _mk_X([s1_evs[i] for i in tr], fkey, include_hist, None)
            Xte, _ = _mk_X([s1_evs[i] for i in te], fkey, include_hist, sc)
            otr = off_s1[tr] if use_offset else None
            ote = off_s1[te] if use_offset else None
            W, b, g, _, _, _ = _fit_strict_convex_offset(Xtr, y_s1[tr], otr, C)
            max_g = max(max_g, g)
            Zl[te] = (0.0 if ote is None else ote) + Xte @ W.T + b[None, :]
        ll = float(-np.mean(Zl[np.arange(len(s1_evs)), y_s1] - logsumexp(Zl, axis=1)))
        if ll < best[0]:
            best = (ll, C, Zl)

    T = _fit_temp(best[2], y_s1) if fixed_C is None else 1.0
    Xtr_a, sc_a = _mk_X(s1_evs, fkey, include_hist, None)
    W, b, g_f, ok_f, obj_f, b_sum = _fit_strict_convex_offset(Xtr_a, y_s1, off_s1, best[1])
    return {
        "W": W, "b": b, "sc": sc_a, "C": best[1], "T": T,
        "max_fold_g": max_g, "final_g": g_f, "final_obj": obj_f, "abs_sum_b": b_sum, "ok": ok_f,
        "m_off": m_full_off,
    }


def _pred_model(model, evs, fkey: str | None, include_hist: bool = True):
    X, _ = _mk_X(evs, fkey, include_hist, model["sc"])
    off = B._smoothed_pred(model["m_off"], evs, use_h1=True) if model["m_off"] is not None else 0.0
    return off + X @ model["W"].T + model["b"][None, :]


def _eval_cal_ll(Z: np.ndarray, y: np.ndarray, T: float = 1.0) -> float:
    Zt = Z / T
    return float(-np.mean(Zt[np.arange(len(y)), y] - logsumexp(Zt, axis=1)))


# ---------- Section 1: Paired incremental uncertainty (F_k - F_0) ----------

def _paired_incr_inference(evs, f_base: str = "F0", f_comps=("F1", "F2", "F3"), mode: str = "within_worker", n_boot: int = 2000, n_perm: int = 1000, seeds=SEEDS):
    """Exact paired permutation + paired stratum bootstrap CI for F_k - F_0."""
    ys = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in evs], dtype=np.int64)
    boxes = [(e["user"], e["session"], e["box"]) for e in evs]
    sess = [e["session"] for e in evs]
    wks = [e["user"] for e in evs]
    st_list = [(e["scenario"], e["cur"], e["h1"]) for e in evs] if mode == "cross_worker" else [(e["scenario"], e["user"], e["cur"], e["h1"]) for e in evs]

    groups = defaultdict(list)
    for idx, st in enumerate(st_list):
        groups[st].append(idx)

    # Build normalized similarity matrices once per feature key
    feat_keys = [f_base] + list(f_comps)
    Xn_v = {}; Xn_i = {}
    for fk in feat_keys:
        Xv = np.asarray([e["vis"][fk] for e in evs], dtype=np.float64)
        Xi = np.asarray([e["imu"][fk] for e in evs], dtype=np.float64)
        Xv = (Xv - Xv.mean(0)) / np.maximum(Xv.std(0), 1e-8)
        Xi = (Xi - Xi.mean(0)) / np.maximum(Xi.std(0), 1e-8)
        Xn_v[fk] = Xv / np.maximum(np.linalg.norm(Xv, axis=1, keepdims=True), 1e-12)
        Xn_i[fk] = Xi / np.maximum(np.linalg.norm(Xi, axis=1, keepdims=True), 1e-12)

    blocks = []
    for st, idxs in groups.items():
        if len(idxs) < 2: continue
        yg = ys[idxs]
        if len(set(yg.tolist())) < 2: continue
        ii, jj = [], []
        for a in range(len(idxs)):
            ia = idxs[a]
            for b in range(a + 1, len(idxs)):
                ib = idxs[b]
                if boxes[ia] == boxes[ib]: continue
                if mode == "cross_session" and (workers_match := (wks[ia] == wks[ib])) and sess[ia] == sess[ib]: continue
                if mode == "cross_session" and not workers_match: continue
                if mode == "cross_worker" and wks[ia] == wks[ib]: continue
                ii.append(a); jj.append(b)
        if not ii: continue
        ii = np.asarray(ii, dtype=np.int64); jj = np.asarray(jj, dtype=np.int64)
        sm = (yg[ii] == yg[jj])
        if np.sum(sm) == 0 or np.sum(~sm) == 0: continue
        ex_g = defaultdict(list)
        for loc_i, g_i in enumerate(idxs):
            ex_g[wks[g_i] if mode == "cross_worker" else "ALL"].append(loc_i)
        sv_d = {}; si_d = {}; jm_d = {}
        for fk in feat_keys:
            sv = (Xn_v[fk][idxs] @ Xn_v[fk][idxs].T)[ii, jj]
            si = (Xn_i[fk][idxs] @ Xn_i[fk][idxs].T)[ii, jj]
            zv = (sv - sv.mean()) / (float(np.std(sv)) if float(np.std(sv)) > 1e-12 else 1.0)
            zi = (si - si.mean()) / (float(np.std(si)) if float(np.std(si)) > 1e-12 else 1.0)
            sv_d[fk] = sv; si_d[fk] = si; jm_d[fk] = np.minimum(zv, zi)
        blocks.append((yg, ii, jj, [np.asarray(v, dtype=np.int64) for v in ex_g.values()], sv_d, si_d, jm_d))

    n_b = len(blocks)
    if n_b == 0:
        return {"supported": False}

    # Observed per-block delta arrays for paired bootstrap
    dv_b = {fk: np.empty(n_b) for fk in feat_keys}
    di_b = {fk: np.empty(n_b) for fk in feat_keys}
    dj_b = {fk: np.empty(n_b) for fk in feat_keys}
    for bi, (yg, ii, jj, _, sv_d, si_d, jm_d) in enumerate(blocks):
        sm = (yg[ii] == yg[jj]); nsm = ~sm
        for fk in feat_keys:
            dv_b[fk][bi] = float(np.mean(sv_d[fk][sm]) - np.mean(sv_d[fk][nsm]))
            di_b[fk][bi] = float(np.mean(si_d[fk][sm]) - np.mean(si_d[fk][nsm]))
            dj_b[fk][bi] = float(np.mean(jm_d[fk][sm]) - np.mean(jm_d[fk][nsm]))

    # Paired stratum bootstrap (B=2000)
    rng_b = np.random.default_rng(20261229)
    b_idx = rng_b.integers(0, n_b, size=(n_boot, n_b))
    res = {"supported": True, "n_strata": n_b, "n_boot": n_boot, "contrasts": {}}
    p_two_list = []; c_keys = []

    # Paired two-sided permutation p-values using shared permutation draws across F_k & F0
    obs_dv = {fk: float(np.mean(dv_b[fk]) - np.mean(dv_b[f_base])) for fk in f_comps}
    obs_di = {fk: float(np.mean(di_b[fk]) - np.mean(di_b[f_base])) for fk in f_comps}
    obs_dj = {fk: float(np.mean(dj_b[fk]) - np.mean(dj_b[f_base])) for fk in f_comps}

    ge_dj = {fk: [0] * len(seeds) for fk in f_comps}
    for si_, sd in enumerate(seeds):
        rng = np.random.default_rng(sd)
        for _ in range(n_perm):
            acc_j = {fk: 0.0 for fk in feat_keys}; nb_p = 0
            for yg, ii, jj, ex_arrs, _, _, jm_d in blocks:
                yp = yg.copy()
                for arr in ex_arrs:
                    if len(arr) > 1:
                        yp[arr] = yp[arr[rng.permutation(len(arr))]]
                sm = (yp[ii] == yp[jj]); nsm = ~sm
                if np.any(sm) and np.any(nsm):
                    nb_p += 1
                    for fk in feat_keys:
                        acc_j[fk] += float(np.mean(jm_d[fk][sm]) - np.mean(jm_d[fk][nsm]))
            if nb_p > 0:
                b_val = acc_j[f_base] / nb_p
                for fk in f_comps:
                    if abs(acc_j[fk] / nb_p - b_val) >= abs(obs_dj[fk]):
                        ge_dj[fk][si_] += 1

    for fk in f_comps:
        ddv = (dv_b[fk] - dv_b[f_base])[b_idx].mean(axis=1)
        ddi = (di_b[fk] - di_b[f_base])[b_idx].mean(axis=1)
        ddj = (dj_b[fk] - dj_b[f_base])[b_idx].mean(axis=1)
        p_j_max = max((ge_dj[fk][s_i] + 1) / (n_perm + 1) for s_i in range(len(seeds)))
        p_two_list.append(p_j_max); c_keys.append(fk)
        res["contrasts"][f"{fk}_minus_{f_base}"] = {
            "d_vis": obs_dv[fk], "d_vis_ci95": [float(np.percentile(ddv, 2.5)), float(np.percentile(ddv, 97.5))],
            "d_imu": obs_di[fk], "d_imu_ci95": [float(np.percentile(ddi, 2.5)), float(np.percentile(ddi, 97.5))],
            "d_jmin": obs_dj[fk], "d_jmin_ci95": [float(np.percentile(ddj, 2.5)), float(np.percentile(ddj, 97.5))],
            "paired_perm_p_jmin_2sided_max": p_j_max,
        }
    adjs = B._holm_adjust(p_two_list)
    for fk, pa in zip(c_keys, adjs):
        res["contrasts"][f"{fk}_minus_{f_base}"]["paired_perm_p_jmin_holm3"] = pa
    return res


# ---------- Window-masked visual extractor for B-exclusive ----------

def _masked_vis_f0(ts_k, kp_k, bb_k, t_lo: int, t_hi: int):
    i0 = int(np.searchsorted(ts_k, t_lo, side="left"))
    i1 = int(np.searchsorted(ts_k, t_hi, side="right"))
    if i1 - i0 < 5:
        return None
    vec, _, _ = H._extract_kpt_feat(ts_k, kp_k, bb_k, t_lo, t_hi)
    return vec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast-check", action="store_true")
    args = ap.parse_args()

    seeds = [42] if args.fast_check else SEEDS
    n_perm = 50 if args.fast_check else N_PERM
    n_exp_seeds = 4 if args.fast_check else 20
    n_boot = 200 if args.fast_check else 2000
    t0 = time.perf_counter()

    # ---- Extract h=3s events for regA/regB/regC + verify C subset B + B-exclusive ----
    s1_a, s1_b, s1_c, s1_bx = [], [], [], []
    u02_a, u02_b, u02_c, u02_bx = [], [], [], []
    c_not_in_b = 0
    rep_samples = {}
    bx_masked_u02 = []  # (ev, cur_only_f0, prev_only_f0)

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
                if nb != cb:
                    continue
                t_hi = nts - 3000; t_lo = t_hi - 3000
                box_start = cts - int(cel * 1000)
                regA = (t_lo >= box_start)
                if not regA:
                    continue
                regB = (t_hi >= cts) and (t_hi <= cte + 1000)
                regC = (t_lo >= cts) and (t_hi <= cte + 1000)
                if regC and not regB:
                    c_not_in_b += 1
                kl = B._extract_kpt_ladder(ts_k, kp_k, bb_k, t_lo, t_hi)
                if kl is None:
                    continue
                il = B._extract_imu_ladder(sens, t_lo, t_hi) if sens is not None else None
                if sens is not None and il is None:
                    continue
                f0v, f1v, f2v = kl
                vis_d = {"F0": f0v, "F1": f1v, "F2": f2v, "F3": np.concatenate([f1v, f2v])}
                imu_d = {"F0": il[0], "F1": il[1], "F2": il[2], "F3": np.concatenate([il[1], il[2]])} if il else None
                h1 = (runs[i - 1][0],) if i >= 1 and runs[i - 1][1] == cb else ()
                prev_overlap_ms = max(0, min(t_hi, cts) - t_lo)
                ev = {
                    "user": u, "cohort": "S1" if u in H.S1_USERS else "U02",
                    "session": s, "scenario": scen, "box": cb,
                    "cur": co, "nxt": no, "h1": h1, "cur_el_s": cel,
                    "cur_dur_s": (cte + 1000 - cts) / 1000.0,
                    "dur_cut_s": max(0.0, (t_hi - cts) / 1000.0),
                    "prev_overlap_frac": prev_overlap_ms / 3000.0,
                    "is_can": (no == H.OPS[(H.OP_TO_IDX[co] + 1) % H.K]),
                    "regB": regB, "regC": regC,
                    "t_lo": int(t_lo), "t_hi": int(t_hi),
                    "vis": vis_d, "imu": imu_d,
                }
                if u in H.S1_USERS:
                    s1_a.append(ev)
                    if regB: s1_b.append(ev)
                    if regC: s1_c.append(ev)
                    if regB and not regC: s1_bx.append(ev)
                else:
                    u02_a.append(ev)
                    if regB: u02_b.append(ev)
                    if regC: u02_c.append(ev)
                    if regB and not regC:
                        u02_bx.append(ev)
                        # Masked windows on B-exclusive (strictly causal)
                        co_v = _masked_vis_f0(ts_k, kp_k, bb_k, max(t_lo, cts), t_hi) if t_hi > cts else None
                        pv_v = _masked_vis_f0(ts_k, kp_k, bb_k, t_lo, min(t_hi, cts)) if cts > t_lo else None
                        if co_v is not None and pv_v is not None:
                            bx_masked_u02.append((ev, co_v, pv_v))
                if regC and u not in rep_samples:
                    rep_samples[u] = {
                        "user": u, "session": s, "t_lo": int(t_lo), "t_hi": int(t_hi),
                        "vis": {k: v.tolist() for k, v in vis_d.items()},
                        "imu": ({k: v.tolist() for k, v in imu_d.items()} if imu_d else None),
                    }

    print(f"EXTRACT_DONE {time.perf_counter()-t0:.1f}s | C_not_in_B={c_not_in_b} S1(A/B/C/Bx)={len(s1_a)}/{len(s1_b)}/{len(s1_c)}/{len(s1_bx)} U02(A/B/C/Bx)={len(u02_a)}/{len(u02_b)}/{len(u02_c)}/{len(u02_bx)} masked_bx={len(bx_masked_u02)}", flush=True)

    # ---- Section 1: Paired incremental inference (B2B correction) ----
    paired_incr = {}
    for mk in ("within_worker", "cross_session", "cross_worker"):
        paired_incr[mk] = _paired_incr_inference(u02_c, "F0", ("F1", "F2", "F3"), mk, n_boot, n_perm, seeds)
    print(f"SEC1_PAIRED_INCR_DONE {time.perf_counter()-t0:.1f}s", flush=True)

    # ---- Section 2: Boundary mechanism (3x2 cross design + fixed-A B-exclusive check + masked control) ----
    s1_sets = {"regA": s1_a, "regB": s1_b, "regC": s1_c}
    u02_sets = {"regC": u02_c, "B_exclusive": u02_bx, "regB": u02_b}
    y_u = {k: np.asarray([H.OP_TO_IDX[e["nxt"]] for e in v], dtype=np.int64) for k, v in u02_sets.items()}

    cross_3x3 = {}
    fixedA_bx_check = {}
    for tr_k, tr_e in s1_sets.items():
        mh = _fit_s1_lowo_model(tr_e, None, True)
        tr_out = {"n_s1": len(tr_e), "n_s1_edges": len(set((e["cur"], e["nxt"]) for e in tr_e)), "history_C": mh["C"], "history_T": mh["T"], "eval": {}}
        for ev_k, ev_e in u02_sets.items():
            Zh = _pred_model(mh, ev_e, None, True)
            ll_h_cal = _eval_cal_ll(Zh, y_u[ev_k], mh["T"])
            ll_h_raw = _eval_cal_ll(Zh, y_u[ev_k], 1.0)
            tr_out["eval"][ev_k] = {"n": len(ev_e), "history_raw_ll": ll_h_raw, "history_cal_ll": ll_h_cal, "visual": {}}
        for fk in ("F0", "F1", "F2", "F3"):
            mv = _fit_s1_lowo_model(tr_e, fk, True)
            for ev_k, ev_e in u02_sets.items():
                Zv = _pred_model(mv, ev_e, fk, True)
                ll_v_cal = _eval_cal_ll(Zv, y_u[ev_k], mv["T"])
                ll_v_raw = _eval_cal_ll(Zv, y_u[ev_k], 1.0)
                d_cal = ll_v_cal - tr_out["eval"][ev_k]["history_cal_ll"]
                d_raw = ll_v_raw - tr_out["eval"][ev_k]["history_raw_ll"]
                tr_out["eval"][ev_k]["visual"][fk] = {
                    "C": mv["C"], "T": mv["T"], "raw_ll": ll_v_raw, "cal_ll": ll_v_cal,
                    "d_raw_ll_vs_h": d_raw, "d_cal_ll_vs_h": d_cal,
                    "kkt_ok": bool(mv["ok"] and mv["final_g"] <= 1e-6 and mv["max_fold_g"] <= 1e-6),
                }
                if tr_k == "regA" and ev_k == "B_exclusive":
                    approx = {"F0": -0.1365, "F1": -0.1303, "F2": -0.1658, "F3": -0.1660}[fk]
                    fixedA_bx_check[fk] = {"observed_d_cal_ll": d_cal, "approx_expected": approx, "diff": d_cal - approx}
        cross_3x3[tr_k] = tr_out

    # Population characterization: regC vs B-exclusive
    s1_a_edges = Counter((e["cur"], e["nxt"]) for e in s1_a)
    pop_char = {}
    for pk, pe in (("regC", u02_c), ("B_exclusive", u02_bx)):
        durs = np.asarray([e["cur_dur_s"] for e in pe])
        ovl = np.asarray([e["prev_overlap_frac"] for e in pe])
        cnts = np.asarray([s1_a_edges[(e["cur"], e["nxt"])] for e in pe])
        pop_char[pk] = {
            "n": len(pe),
            "canonical_frac": float(np.mean([e["is_can"] for e in pe])),
            "cur_dur_median_s": float(np.median(durs)),
            "cur_dur_iqr_s": float(np.percentile(durs, 75) - np.percentile(durs, 25)),
            "cur_dur_min_s": float(np.min(durs)),
            "prev_overlap_mean_frac": float(np.mean(ovl)),
            "s1A_common_ge5_frac": float(np.mean(cnts >= 5)),
            "s1A_rare_1_to_4_frac": float(np.mean((cnts >= 1) & (cnts <= 4))),
            "s1A_unseen_0_frac": float(np.mean(cnts == 0)),
            "by_worker": dict(Counter(e["user"] for e in pe)),
            "by_scenario": dict(Counter(e["scenario"] for e in pe)),
            "top_cur_ops": {str(k): int(v) for k, v in Counter(e["cur"] for e in pe).most_common(5)},
        }

    # Masked window control on B-exclusive (full vs current-only vs preceding-only visual similarity)
    masked_ctrl = {}
    if len(bx_masked_u02) >= 20:
        evs_m = [x[0] for x in bx_masked_u02]
        ys_m = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in evs_m], dtype=np.int64)
        st_m = [(e["scenario"], e["user"], e["cur"], e["h1"]) for e in evs_m]
        bx_m = [(e["user"], e["session"], e["box"]) for e in evs_m]
        ss_m = [e["session"] for e in evs_m]; wk_m = [e["user"] for e in evs_m]
        for lbl, Xv_m in (
            ("full_3s", np.asarray([x[0]["vis"]["F0"] for x in bx_masked_u02])),
            ("current_only", np.asarray([x[1] for x in bx_masked_u02])),
            ("preceding_only", np.asarray([x[2] for x in bx_masked_u02])),
        ):
            Xv_s = (Xv_m - Xv_m.mean(0)) / np.maximum(Xv_m.std(0), 1e-8)
            Xi_s = np.asarray([e["imu"]["F0"] for e in evs_m])
            Xi_s = (Xi_s - Xi_s.mean(0)) / np.maximum(Xi_s.std(0), 1e-8)
            r = B._node_perm_stats(Xv_s, Xi_s, ys_m, st_m, bx_m, "within_worker", ss_m, wk_m, seeds, n_perm, compute_cm=False)
            masked_ctrl[lbl] = {"n": len(evs_m), "ctx_vis": r["obs"]["ctx_vis"], "vis_p_max": r["mc_seeds_summary"]["vis_p_max"]} if r["supported"] else {"n": len(evs_m), "supported": False}
    print(f"SEC2_BOUNDARY_DONE {time.perf_counter()-t0:.1f}s", flush=True)

    # ---- Section 3: Controlled source exposure (nested random thinning on feasible S1 regA edges) ----
    # Audit feasible deviation edges (non-canonical, count >= 8 in S1 regA)
    dev_edges_cnt = Counter((e["cur"], e["nxt"]) for e in s1_a if not e["is_can"])
    feasible_dev_edges = sorted([ed for ed, c in dev_edges_cnt.items() if c >= 8])
    u02_target_idx = [i for i, e in enumerate(u02_c) if (e["cur"], e["nxt"]) in set(feasible_dev_edges)]
    y_u02_c = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in u02_c], dtype=np.int64)
    exposure_audit = {
        "feasible_dev_edges_ge8": [{"edge": list(ed), "s1_count": int(dev_edges_cnt[ed])} for ed in feasible_dev_edges],
        "n_u02_regC_on_feasible_edges": len(u02_target_idx),
        "s1_regA_class_counts": {str(H.OPS[k]): int(sum(1 for e in s1_a if e["nxt"] == H.OPS[k])) for k in range(H.K)},
    }
    exposure_results = {}
    if feasible_dev_edges:
        # Target row indices per feasible edge, and non-target common indices for count-matched control
        target_by_edge = {ed: [i for i, e in enumerate(s1_a) if (e["cur"], e["nxt"]) == ed] for ed in feasible_dev_edges}
        common_idx = [i for i, e in enumerate(s1_a) if e["is_can"]]
        all_target_set = set(i for lst in target_by_edge.values() for i in lst)
        base_idx = [i for i in range(len(s1_a)) if i not in all_target_set]
        # Fixed-hyperparam sensitivity: C=1.0, T=1.0 across all 20 paired nested seeds
        for mode_e in ("target_edge_thinning", "count_matched_common_thinning"):
            lvl_res = {}
            seed_orders = []
            for sd in range(n_exp_seeds):
                rn = np.random.default_rng(70000 + sd)
                if mode_e == "target_edge_thinning":
                    seed_orders.append({ed: rn.permutation(target_by_edge[ed]).tolist() for ed in feasible_dev_edges})
                else:
                    seed_orders.append(rn.permutation(common_idx).tolist())
            for lvl in EXPOSURE_LEVELS:
                d_all_l = []; d_tgt_l = []; br_v_l = []; conf_v_l = []; p90_v_l = []
                n_cls_absent = 0; n_edge_absent = 0
                for sd in range(n_exp_seeds):
                    if lvl == "full":
                        tr_sub = s1_a
                    elif mode_e == "target_edge_thinning":
                        keep = list(base_idx)
                        for ed in feasible_dev_edges:
                            keep.extend(seed_orders[sd][ed][:lvl])
                        tr_sub = [s1_a[i] for i in keep]
                    else:
                        n_drop = sum(len(target_by_edge[ed]) - min(lvl, len(target_by_edge[ed])) for ed in feasible_dev_edges)
                        drop_set = set(seed_orders[sd][:n_drop])
                        tr_sub = [s1_a[i] for i in range(len(s1_a)) if i not in drop_set]
                    # Check edge vs class absence
                    seen_cls = set(e["nxt"] for e in tr_sub)
                    seen_edg = set((e["cur"], e["nxt"]) for e in tr_sub)
                    if any(ed not in seen_edg for ed in feasible_dev_edges): n_edge_absent += 1
                    if any(ed[1] not in seen_cls for ed in feasible_dev_edges): n_cls_absent += 1

                    # Fit fixed C=1.0, T=1.0 strictly convex L2(W,b) for fast, exact paired comparison
                    y_tr = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in tr_sub], dtype=np.int64)
                    Xh_tr, sch = _mk_X(tr_sub, None, True, None)
                    Wh, bh, _, _, _, _ = _fit_strict_convex_offset(Xh_tr, y_tr, None, 1.0)
                    Xv_tr, scv = _mk_X(tr_sub, "F0", True, None)
                    Wv, bv, _, _, _, _ = _fit_strict_convex_offset(Xv_tr, y_tr, None, 1.0)
                    Zh = _mk_X(u02_c, None, True, sch)[0] @ Wh.T + bh[None, :]
                    Zv = _mk_X(u02_c, "F0", True, scv)[0] @ Wv.T + bv[None, :]
                    eh = B._eval_logits(Zh, y_u02_c, 1.0)
                    ev_ = B._eval_logits(Zv, y_u02_c, 1.0)
                    d_all_l.append(ev_["log_loss"] - eh["log_loss"])
                    br_v_l.append(ev_["brier"] - eh["brier"])
                    conf_v_l.append(ev_["mean_conf"] - eh["mean_conf"])
                    p90_v_l.append(ev_["ll_p90"] - eh["ll_p90"])
                    if u02_target_idx:
                        d_tgt_l.append(_eval_cal_ll(Zv[u02_target_idx], y_u02_c[u02_target_idx], 1.0) - _eval_cal_ll(Zh[u02_target_idx], y_u02_c[u02_target_idx], 1.0))
                lvl_res[str(lvl)] = {
                    "n_seeds": n_exp_seeds,
                    "frac_edge_absent": n_edge_absent / n_exp_seeds,
                    "frac_class_absent": n_cls_absent / n_exp_seeds,
                    "d_ll_all_mean": float(np.mean(d_all_l)), "d_ll_all_sd": float(np.std(d_all_l)),
                    "d_ll_target_mean": float(np.mean(d_tgt_l)) if d_tgt_l else None,
                    "d_brier_all_mean": float(np.mean(br_v_l)),
                    "d_conf_all_mean": float(np.mean(conf_v_l)),
                    "d_ll_p90_all_mean": float(np.mean(p90_v_l)),
                }
            exposure_results[mode_e] = lvl_res
    print(f"SEC3_EXPOSURE_DONE {time.perf_counter()-t0:.1f}s", flush=True)

    # ---- Section 4: Strong procedural priors (cross-fitted residual probes) ----
    priors_out = {}
    for rk, s1_r, u02_r in (("regC_matched_s1", s1_c, u02_c), ("regB_matched_s1", s1_b, u02_b)):
        y_s1 = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in s1_r], dtype=np.int64)
        y_u = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in u02_r], dtype=np.int64)
        arms = {}
        # Smoothed baselines
        best_a_ch1 = 0.1
        for aname, use_h1 in (("smoothed_trans_cur", False), ("smoothed_trans_cur_h1", True)):
            best = (1e9, 0.1, None)
            for alpha in (0.01, 0.1, 0.5, 1.0):
                Zl = np.zeros((len(s1_r), H.K))
                for wu in H.S1_USERS:
                    tr = [i for i, e in enumerate(s1_r) if e["user"] != wu]
                    te = [i for i, e in enumerate(s1_r) if e["user"] == wu]
                    Zl[te] = B._smoothed_pred(B._smoothed_fit([s1_r[i] for i in tr], alpha), [s1_r[i] for i in te], use_h1)
                ll = _eval_cal_ll(Zl, y_s1, 1.0)
                if ll < best[0]: best = (ll, alpha, Zl)
            if use_h1: best_a_ch1 = best[1]
            T = _fit_temp(best[2], y_s1)
            Zu = B._smoothed_pred(B._smoothed_fit(s1_r, best[1]), u02_r, use_h1)
            arms[aname] = {"alpha": best[1], "T_s1": T, "raw": B._eval_logits(Zu, y_u, 1.0), "cal": B._eval_logits(Zu, y_u, T)}

        # Standard logistic + visual residual probes (frozen cross-fitted smoothed log-prior offsets)
        for aname, fk, inc_h, use_off in (
            ("history", None, True, False),
            ("history_visual_F0", "F0", True, False),
            ("history_visual_F2", "F2", True, False),
            ("visual_residual_F0", "F0", False, True),
            ("visual_residual_F2", "F2", False, True),
        ):
            m = _fit_s1_lowo_model(s1_r, fk, inc_h, use_off, best_a_ch1)
            Zu = _pred_model(m, u02_r, fk, inc_h)
            arms[aname] = {
                "C_s1": m["C"], "T_s1": m["T"], "use_crossfit_offset": use_off,
                "kkt_ok": bool(m["ok"] and m["final_g"] <= 1e-6 and m["max_fold_g"] <= 1e-6 and m["abs_sum_b"] <= 1e-6),
                "max_fold_g": m["max_fold_g"], "final_g": m["final_g"], "final_obj": m["final_obj"], "abs_sum_b": m["abs_sum_b"],
                "raw": B._eval_logits(Zu, y_u, 1.0), "cal": B._eval_logits(Zu, y_u, m["T"]),
            }
        priors_out[rk] = {"n_s1": len(s1_r), "n_u02": len(u02_r), "arms": arms}
    print(f"SEC4_PRIORS_DONE {time.perf_counter()-t0:.1f}s", flush=True)

    # ---- Section 5: Cross-modal diagnostics on C vs B-exclusive (5x1000 perms) ----
    cm_bx = {}
    for pk, pe in (("regC", u02_c), ("B_exclusive", u02_bx)):
        p_out = {}
        for fk in ("F0", "F2"):
            Xv = np.asarray([e["vis"][fk] for e in pe], dtype=np.float64)
            Xi = np.asarray([e["imu"][fk] for e in pe], dtype=np.float64)
            Xv = (Xv - Xv.mean(0)) / np.maximum(Xv.std(0), 1e-8)
            Xi = (Xi - Xi.mean(0)) / np.maximum(Xi.std(0), 1e-8)
            ys = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in pe], dtype=np.int64)
            bx = [(e["user"], e["session"], e["box"]) for e in pe]
            ss = [e["session"] for e in pe]; wk = [e["user"] for e in pe]
            st_w = [(e["scenario"], e["user"], e["cur"], e["h1"]) for e in pe]
            st_cw = [(e["scenario"], e["cur"], e["h1"]) for e in pe]
            st_wt = [(e["scenario"], e["user"], e["cur"], e["h1"], B._coarse_bin(e["cur_el_s"])) for e in pe]
            f_out = {
                "within_worker": B._node_perm_stats(Xv, Xi, ys, st_w, bx, "within_worker", ss, wk, seeds, n_perm),
                "cross_session": B._node_perm_stats(Xv, Xi, ys, st_w, bx, "cross_session", ss, wk, seeds, n_perm),
                "cross_worker": B._node_perm_stats(Xv, Xi, ys, st_cw, bx, "cross_worker", ss, wk, seeds, n_perm),
                "within_worker_timing": B._node_perm_stats(Xv, Xi, ys, st_wt, bx, "within_worker", ss, wk, seeds, n_perm),
                "worker_pairs": {},
            }
            for w1, w2 in B.WORKER_PAIRS:
                idx = [i for i, e in enumerate(pe) if e["user"] in (w1, w2)]
                f_out["worker_pairs"][f"{w1}_{w2}"] = B._node_perm_stats(
                    Xv[idx], Xi[idx], ys[idx], [st_cw[i] for i in idx], [bx[i] for i in idx],
                    "cross_worker", [ss[i] for i in idx], [wk[i] for i in idx], seeds, n_perm, compute_cm=False,
                )
            p_out[fk] = f_out
        cm_bx[pk] = p_out
    print(f"SEC5_CM_DONE {time.perf_counter()-t0:.1f}s", flush=True)

    out = {
        "schema": "pbb2c-results-v1",
        "classification": "RETROSPECTIVE_DEVELOPMENT_ON_EXPOSED_WORKERS",
        "fast_check": bool(args.fast_check),
        "protocol_file": "acmmm/paper_b/pbb2c/CMJ_PBB2C_PROTOCOL_FROZEN.json",
        "counts": {
            "C_not_in_B_violations": c_not_in_b,
            "S1": {"regA": len(s1_a), "regB": len(s1_b), "regC": len(s1_c), "B_exclusive": len(s1_bx)},
            "U02": {"regA": len(u02_a), "regB": len(u02_b), "regC": len(u02_c), "B_exclusive": len(u02_bx)},
        },
        "representative_samples_by_worker": rep_samples,
        "paired_incremental_regC_h3": _round_keep_tiny(paired_incr),
        "boundary_mechanism": {
            "fixedA_b_exclusive_check": _round_keep_tiny(fixedA_bx_check),
            "cross_3x3_train_x_eval": _round_keep_tiny(cross_3x3),
            "population_characterization": _round_keep_tiny(pop_char),
            "masked_window_control_b_exclusive": _round_keep_tiny(masked_ctrl),
        },
        "controlled_source_exposure": {
            "audit": exposure_audit,
            "results": _round_keep_tiny(exposure_results),
        },
        "strong_procedural_priors": _round_keep_tiny(priors_out),
        "cross_modal_C_vs_B_exclusive": _round_keep_tiny(cm_bx),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    out_name = "CMJ_PBB2C_FASTCHECK.json" if args.fast_check else "CMJ_PBB2C_RESULTS.json"
    with open(os.path.join(THIS, out_name), "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(f"PBB2C_DONE file={out_name} wall={out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
