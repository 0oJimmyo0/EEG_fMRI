#!/usr/bin/env python3
"""PB-B2A-R2 — Full corrected qualification (Tasks 1–4).

Retrospective development on exposed workers ONLY.
Zero access to anchors, IMU-only, or sealed workers. Zero neural training.
"""
from __future__ import annotations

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
from scipy.stats import spearmanr

THIS = os.path.dirname(os.path.abspath(__file__))
PBB2A_DIR = os.path.join(os.path.dirname(THIS), "pbb2a")
PBB2AR1_DIR = os.path.join(os.path.dirname(THIS), "pbb2ar1")
PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb1/extracted"
sys.path.insert(0, PBB2A_DIR)
sys.path.insert(0, PBB2AR1_DIR)

import pbb2a_run as H

SEEDS = [42, 1027, 3407, 67, 666]
N_PERM = 1000
MAX_KPT_GAP_MS = 500.0
MAX_ATR_GAP_MS = 200.0


def _load_atr_raw_audited(u: str, s: str):
    """Load ATR01-04 and audit raw timestamps BEFORE sorting."""
    sensors = {}
    stats = {"non_mono": 0, "dup": 0, "max_raw_gap_ms": 0.0}
    for aid in ("atr01", "atr02", "atr03", "atr04"):
        p = os.path.join(PRIV, u, "atr", aid, f"{s}.csv")
        ts_l, vl = [], []
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            r = csv.reader(f); next(r, None)
            for row in r:
                if len(row) < 7: continue
                try:
                    ts_l.append(int(float(row[0])))
                    vl.append([float(row[j]) for j in range(1, 7)])
                except ValueError:
                    continue
        ts_raw = np.asarray(ts_l, dtype=np.int64)
        va = np.asarray(vl, dtype=np.float64)
        dr = np.diff(ts_raw)
        if np.any(dr < 0): stats["non_mono"] += int(np.sum(dr < 0))
        if np.any(dr == 0): stats["dup"] += int(np.sum(dr == 0))
        if len(dr): stats["max_raw_gap_ms"] = max(stats["max_raw_gap_ms"], float(np.max(dr)))
        order = np.argsort(ts_raw)
        sensors[aid] = (ts_raw[order], va[order])
    return sensors, stats


def _extract_kpt_strict(ts_arr, kp_arr, bb_arr, t_lo: int, t_hi: int):
    i0 = int(np.searchsorted(ts_arr, t_lo, side="left"))
    i1 = int(np.searchsorted(ts_arr, t_hi, side="right"))
    n = i1 - i0
    if n < H.MIN_KPT:
        return None, "insufficient_frames"
    ts = ts_arr[i0:i1]
    if len(ts) >= 2 and float(np.max(np.diff(ts))) > MAX_KPT_GAP_MS:
        return None, "within_window_kpt_gap"
    vec, _, _ = H._extract_kpt_feat(ts_arr, kp_arr, bb_arr, t_lo, t_hi)
    if vec is None:
        return None, "nonfinite_kpt"
    return vec, "ok"


def _extract_imu_strict(sensors, t_lo: int, t_hi: int):
    for aid in ("atr01", "atr02", "atr03", "atr04"):
        ts_a, _ = sensors[aid]
        i0 = int(np.searchsorted(ts_a, t_lo, side="left"))
        i1 = int(np.searchsorted(ts_a, t_hi, side="right"))
        if i1 - i0 < H.MIN_ATR:
            return None, "insufficient_atr"
        ts = ts_a[i0:i1]
        if len(ts) >= 2 and float(np.max(np.diff(ts))) > MAX_ATR_GAP_MS:
            return None, "within_window_atr_gap"
    vec, _ = H._extract_imu_feat(sensors, t_lo, t_hi)
    if vec is None:
        return None, "nonfinite_imu"
    return vec, "ok"


def _fit_logsoftmax(X: np.ndarray, y: np.ndarray, C: float, n_classes: int = 10):
    n, d = X.shape
    lam = 1.0 / (C * n)

    def obj_grad(params):
        W = params[:n_classes * d].reshape(n_classes, d)
        b = params[n_classes * d:]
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
        return loss, np.concatenate([gW.ravel(), gb])

    x0 = np.zeros(n_classes * d + n_classes, dtype=np.float64)
    res = minimize(obj_grad, x0, jac=True, method="L-BFGS-B", options={"maxiter": 600, "ftol": 1e-14, "gtol": 1e-9})
    _, g = obj_grad(res.x)
    return res.x[:n_classes * d].reshape(n_classes, d), res.x[n_classes * d:], float(np.max(np.abs(g))), bool(res.success)


def _logits(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    return X @ W.T + b[None, :]


def _fit_temp_s1_lowo(Z_lowo: np.ndarray, y: np.ndarray) -> float:
    def nll(T):
        Zt = Z_lowo / T
        return float(-np.mean(Zt[np.arange(len(y)), y] - logsumexp(Zt, axis=1)))
    res = minimize_scalar(nll, bounds=(0.1, 20.0), method="bounded")
    return float(res.x)


def _eval_logits(Z: np.ndarray, y: np.ndarray, T: float = 1.0) -> dict:
    n = len(y)
    if n == 0:
        return {"n": 0}
    Zt = Z / T
    lse = logsumexp(Zt, axis=1)
    logP = Zt - lse[:, None]
    P = np.exp(logP)
    ll = -logP[np.arange(n), y]
    Y = np.zeros_like(P); Y[np.arange(n), y] = 1.0
    br = np.sum((P - Y) ** 2, axis=1)
    pred = np.argmax(P, axis=1)
    recs = [float(np.mean(pred[y == k] == k)) for k in range(H.K) if np.any(y == k)]
    return {
        "n": int(n),
        "log_loss": round(float(np.mean(ll)), 5),
        "ll_median": round(float(np.median(ll)), 5),
        "ll_p90": round(float(np.percentile(ll, 90)), 5),
        "ll_max": round(float(np.max(ll)), 5),
        "brier": round(float(np.mean(br)), 5),
        "top1_acc": round(float(np.mean(pred == y)), 5),
        "macro_recall": round(float(np.mean(recs)), 5),
        "mean_conf": round(float(np.mean(np.max(P, axis=1))), 5),
        "mean_entropy_bits": round(float(np.mean(-np.sum(P * logP, axis=1) / math.log(2))), 5),
        "mean_p_true": round(float(np.mean(P[np.arange(n), y])), 5),
    }


def _node_perm_stats(Xv: np.ndarray, Xi: np.ndarray, ys: np.ndarray, strata: list, boxes: list, mode: str, sessions: list, workers: list, seeds=SEEDS, n_perm: int = N_PERM):
    """Node-level permutations across all 5 MC seeds; modes: within_worker, within_session, cross_session, cross_worker."""
    Xv_n = Xv / np.maximum(np.linalg.norm(Xv, axis=1, keepdims=True), 1e-12)
    Xi_n = Xi / np.maximum(np.linalg.norm(Xi, axis=1, keepdims=True), 1e-12)

    groups = defaultdict(list)
    for idx, st in enumerate(strata):
        groups[st].append(idx)

    blocks = []
    for st, idxs in groups.items():
        if len(idxs) < 2:
            continue
        yg = ys[idxs]
        if len(set(yg.tolist())) < 2:
            continue
        ii, jj = [], []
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
                ii.append(a); jj.append(b)
        if not ii:
            continue
        ii = np.asarray(ii, dtype=np.int64); jj = np.asarray(jj, dtype=np.int64)
        sm = (yg[ii] == yg[jj])
        if np.sum(sm) == 0 or np.sum(~sm) == 0:
            continue
        Sv_g = Xv_n[idxs] @ Xv_n[idxs].T
        Si_g = Xi_n[idxs] @ Xi_n[idxs].T
        # Precompute indices per class for within-successor IMU perm (Task 3)
        by_cls = defaultdict(list)
        for loc_i, c in enumerate(yg.tolist()):
            by_cls[c].append(loc_i)
        by_cls_arr = [np.asarray(v, dtype=np.int64) for v in by_cls.values()]
        blocks.append((yg, ii, jj, Sv_g, Si_g, len(idxs), by_cls_arr, workers[idxs[0]]))

    if not blocks:
        return {"n_strata": 0, "n_pairs": 0}

    def eval_once(perm_y_fn=None, perm_imu_fn=None):
        vs = vd = is_ = id_ = 0.0
        ns = nd = 0
        cv_l, ci_l = [], []
        wv_d = defaultdict(list)
        all_sv, all_si = [], []
        for yg, ii, jj, Sv_g, Si_g, m, by_cls_arr, w0 in blocks:
            yp = perm_y_fn(yg) if perm_y_fn else yg
            p_idx = perm_imu_fn(m, by_cls_arr) if perm_imu_fn else np.arange(m)
            sv = Sv_g[ii, jj]
            si = Si_g[p_idx[ii], p_idx[jj]]
            sm = (yp[ii] == yp[jj]); nsm = ~sm
            if np.any(sm) and np.any(nsm):
                a_vs, a_vd = float(np.sum(sv[sm])), float(np.sum(sv[nsm]))
                a_is, a_id = float(np.sum(si[sm])), float(np.sum(si[nsm]))
                a_ns, a_nd = int(np.sum(sm)), int(np.sum(nsm))
                vs += a_vs; vd += a_vd; is_ += a_is; id_ += a_id
                ns += a_ns; nd += a_nd
                dvc = a_vs / a_ns - a_vd / a_nd
                dic = a_is / a_ns - a_id / a_nd
                cv_l.append(dvc); ci_l.append(dic)
                wv_d[w0].append(dvc)
            all_sv.append(sv); all_si.append(si)
        pv_m = (vs / max(ns, 1)) - (vd / max(nd, 1))
        pi_m = (is_ / max(ns, 1)) - (id_ / max(nd, 1))
        cv_m = float(np.mean(cv_l)) if cv_l else 0.0
        ci_m = float(np.mean(ci_l)) if ci_l else 0.0
        wb_m = float(np.mean([np.mean(v) for v in wv_d.values()])) if wv_d else 0.0
        cm_r = float(spearmanr(np.concatenate(all_sv), np.concatenate(all_si))[0])
        if not np.isfinite(cm_r): cm_r = 0.0
        return pv_m, pi_m, cv_m, ci_m, wb_m, cm_r, ns + nd, ns, nd

    obs = eval_once()
    obs_pv, obs_pi, obs_cv, obs_ci, obs_wb, obs_cm, n_pairs, n_same, n_diff = obs

    seed_summaries = []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        ge_cv = ge_ci = ge_cm = ge_ws = 0
        ncv, nci, ncm, nws = [], [], [], []
        def _perm_within_succ(m, by_cls_arr):
            p = np.arange(m)
            for ca in by_cls_arr:
                if len(ca) > 1:
                    p[ca] = rng.permutation(ca)
            return p
        for _ in range(n_perm):
            _, _, cvp, cip, _, _, _, _, _ = eval_once(perm_y_fn=lambda y: rng.permutation(y))
            _, _, _, _, _, cmp_, _, _, _ = eval_once(perm_imu_fn=lambda m, _: rng.permutation(m))
            _, _, _, _, _, cmw, _, _, _ = eval_once(perm_imu_fn=_perm_within_succ)
            ncv.append(cvp); nci.append(cip); ncm.append(cmp_); nws.append(cmw)
            if cvp >= obs_cv: ge_cv += 1
            if cip >= obs_ci: ge_ci += 1
            if cmp_ >= obs_cm: ge_cm += 1
            if cmw >= obs_cm: ge_ws += 1
        seed_summaries.append({
            "seed": sd,
            "ctx_vis_p": round((ge_cv + 1) / (n_perm + 1), 4),
            "ctx_imu_p": round((ge_ci + 1) / (n_perm + 1), 4),
            "cm_unrest_null": round(float(np.mean(ncm)), 5),
            "cm_unrest_p": round((ge_cm + 1) / (n_perm + 1), 4),
            "cm_within_succ_null": round(float(np.mean(nws)), 5),
            "cm_within_succ_p": round((ge_ws + 1) / (n_perm + 1), 4),
        })

    return {
        "n_strata": len(blocks),
        "n_pairs": int(n_pairs),
        "n_same_pairs": int(n_same),
        "n_diff_pairs": int(n_diff),
        "obs": {
            "pair_vis": round(obs_pv, 5), "pair_imu": round(obs_pi, 5),
            "ctx_vis": round(obs_cv, 5), "ctx_imu": round(obs_ci, 5),
            "worker_bal_vis": round(obs_wb, 5),
            "cm_spearman": round(obs_cm, 5),
        },
        "mc_seeds_summary": {
            "n_seeds": len(seeds), "n_perm_per_seed": n_perm,
            "ctx_vis_p_max": max(x["ctx_vis_p"] for x in seed_summaries),
            "ctx_imu_p_max": max(x["ctx_imu_p"] for x in seed_summaries),
            "cm_unrest_null_mean": round(float(np.mean([x["cm_unrest_null"] for x in seed_summaries])), 5),
            "cm_unrest_p_max": max(x["cm_unrest_p"] for x in seed_summaries),
            "cm_within_succ_null_mean": round(float(np.mean([x["cm_within_succ_null"] for x in seed_summaries])), 5),
            "cm_within_succ_excess": round(obs_cm - float(np.mean([x["cm_within_succ_null"] for x in seed_summaries])), 5),
            "cm_within_succ_p_max": max(x["cm_within_succ_p"] for x in seed_summaries),
        },
    }


def main():
    t0 = time.perf_counter()
    # ---- TASK 1: Raw timestamp audit BEFORE sorting + A/B/C eligibility ----
    raw_atr_audit = {"non_mono": 0, "dup": 0, "max_raw_gap_ms": 0.0, "n_sessions": 0}
    end_events = 0
    attrition = {str(h): Counter() for h in (1, 3, 5)}
    events = []
    rep_by_worker = {}

    for u in H.PERMITTED:
        sessions = ["S0100", "S0200", "S0300", "S0400"] if u == "U0104" else H.SESSIONS_5
        for s in sessions:
            scen = H._scenario(u, s)
            rows = H._load_op1hz(u, s)
            runs, _ = H._extract_runs(rows)
            ts_k, kp_k, bb_k = H._load_kpt_session(u, s)
            atr_s = None
            if u in H.U02_USERS:
                atr_s, ast = _load_atr_raw_audited(u, s)
                raw_atr_audit["n_sessions"] += 1
                raw_atr_audit["non_mono"] += ast["non_mono"]
                raw_atr_audit["dup"] += ast["dup"]
                raw_atr_audit["max_raw_gap_ms"] = max(raw_atr_audit["max_raw_gap_ms"], ast["max_raw_gap_ms"])
            for i in range(len(runs)):
                cur_op, cur_box, cur_ts, cur_te, cur_dur, cur_el = runs[i]
                if i == len(runs) - 1 or runs[i + 1][1] != cur_box:
                    end_events += 1
                    continue
                nxt_op, nxt_box, nxt_ts, nxt_te, nxt_dur, nxt_el = runs[i + 1]
                h1 = (runs[i - 1][0],) if i >= 1 and runs[i - 1][1] == cur_box else ()
                box_start_ms = cur_ts - int(cur_el * 1000)
                ev = {
                    "user": u, "cohort": "S1" if u in H.S1_USERS else "U02",
                    "session": s, "scenario": scen, "box": cur_box,
                    "cur": cur_op, "nxt": nxt_op, "h1": h1,
                    "cur_el_s": cur_el, "is_can": (nxt_op == H.OPS[(H.OP_TO_IDX[cur_op] + 1) % H.K]),
                    "w": {},
                }
                for h in (1, 3, 5):
                    t_hi = nxt_ts - h * 1000
                    t_lo = t_hi - 3000
                    regA = (t_lo >= box_start_ms)
                    regB = regA and (t_hi >= cur_ts) and (t_hi <= cur_te + 1000)
                    regC = (t_lo >= cur_ts) and (t_hi <= cur_te + 1000)
                    if not regA:
                        attrition[str(h)]["fail_boundary_A"] += 1
                        continue
                    kv, ks = _extract_kpt_strict(ts_k, kp_k, bb_k, t_lo, t_hi)
                    iv, is_ = (_extract_imu_strict(atr_s, t_lo, t_hi) if atr_s is not None else (None, "na"))
                    if kv is None:
                        attrition[str(h)][ks] += 1
                        continue
                    if u in H.U02_USERS and iv is None:
                        attrition[str(h)][is_] += 1
                        continue
                    attrition[str(h)]["valid_A"] += 1
                    if regB: attrition[str(h)]["valid_B"] += 1
                    if regC: attrition[str(h)]["valid_C"] += 1
                    ev["w"][h] = {"vis": kv, "imu": iv, "regA": regA, "regB": regB, "regC": regC,
                                  "cur_dur_cutoff": max(0.0, (t_hi - cur_ts) / 1000.0), "t_lo": t_lo, "t_hi": t_hi}
                    if h == 3 and u not in rep_by_worker:
                        rep_by_worker[u] = {"user": u, "session": s, "t_lo": int(t_lo), "t_hi": int(t_hi),
                                            "vis_feat": [float(x) for x in kv],
                                            "imu_feat": ([float(x) for x in iv] if iv is not None else None)}
                events.append(ev)

    # ---- TASK 2 & 3: Similarity, cross-session, cross-worker & future-specific CM (h=3s primary, 1/5s secondary) ----
    sim_all = {}
    for h in (3, 1, 5):
        u02_h = [e for e in events if e["cohort"] == "U02" and h in e["w"]]
        h_out = {}
        for reg_key in ("regC", "regB"):
            if h != 3 and reg_key == "regB":
                continue
            sub = [e for e in u02_h if e["w"][h][reg_key]]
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
            # Primary within-worker (all 5 seeds), plus within-session, cross-session, cross-worker (1 seed for secondary speed)
            h_out[f"{reg_key}_within_worker"] = _node_perm_stats(Xv, Xi, ys, st_w, boxes, "within_worker", sess, wks, SEEDS if (h == 3 and reg_key == "regC") else [42], 1000 if h == 3 else 500)
            if h == 3 and reg_key == "regC":
                h_out[f"{reg_key}_within_session"] = _node_perm_stats(Xv, Xi, ys, st_w, boxes, "within_session", sess, wks, [42], 1000)
                h_out[f"{reg_key}_cross_session"] = _node_perm_stats(Xv, Xi, ys, st_w, boxes, "cross_session", sess, wks, [42], 1000)
                h_out[f"{reg_key}_cross_worker"] = _node_perm_stats(Xv, Xi, ys, st_cw, boxes, "cross_worker", sess, wks, [42], 1000)
        sim_all[str(h)] = h_out

    # ---- TASK 2B: 500-repetition synthetic null calibration ----
    null_ps_500 = []
    for sd_i in range(500):
        rn = np.random.default_rng(5000 + sd_i)
        yn = rn.integers(0, 2, size=36)
        Xvn = rn.standard_normal((36, 4))
        Xin = rn.standard_normal((36, 4))
        sr = _node_perm_stats(Xvn, Xin, yn, ["S"] * 36, [f"b{k}" for k in range(36)], "within_worker", ["s1"] * 36, ["w1"] * 36, [7000 + sd_i], 200)
        null_ps_500.append(sr["mc_seeds_summary"]["ctx_vis_p_max"])
    null_cal_500 = {
        "n_repetitions": 500,
        "empirical_fpr_at_0p05": round(float(np.mean(np.array(null_ps_500) < 0.05)), 4),
        "mean_p": round(float(np.mean(null_ps_500)), 4),
    }

    # ---- TASK 4: Source-only probes with S1 LOWO temperature calibration across A, B, C (h=3s) ----
    probe_out = {}
    s1_3 = [e for e in events if e["cohort"] == "S1" and 3 in e["w"]]
    u02_3 = [e for e in events if e["cohort"] == "U02" and 3 in e["w"]]
    s1_edges = Counter((e["cur"], e["nxt"]) for e in s1_3)

    for reg_key in ("regA", "regB", "regC"):
        u02_r = [e for e in u02_3 if e["w"][3][reg_key]]
        y_s1 = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in s1_3], dtype=np.int64)
        y_u = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in u02_r], dtype=np.int64)
        is_can = np.asarray([e["is_can"] for e in u02_r], dtype=bool)
        s1_cnt = np.asarray([s1_edges[(e["cur"], e["nxt"])] for e in u02_r], dtype=np.int64)
        arms_r = {}
        for arm in ("history", "history_timing", "history_visual", "history_timing_visual"):
            def mk(evs, sc=None):
                parts = [H._hist_features(evs)]
                if "timing" in arm:
                    parts.append(np.asarray([[e["cur_el_s"], e["w"][3]["cur_dur_cutoff"]] for e in evs], dtype=np.float64))
                if "visual" in arm:
                    parts.append(np.asarray([e["w"][3]["vis"] for e in evs], dtype=np.float64))
                X = np.concatenate(parts, axis=1)
                if sc is None:
                    mu = X.mean(0); sd = np.maximum(X.std(0), 1e-8)
                    return (X - mu) / sd, (mu, sd)
                return (X - sc[0]) / sc[1], sc
            # Select C & temperature T strictly via S1 LOWO
            best_C, best_ll, best_Z = 1.0, 1e9, None
            for C in (0.01, 0.1, 1.0, 10.0):
                Z_lo = np.zeros((len(s1_3), H.K), dtype=np.float64)
                for wu in H.S1_USERS:
                    tr = [i for i, e in enumerate(s1_3) if e["user"] != wu]
                    te = [i for i, e in enumerate(s1_3) if e["user"] == wu]
                    Xtr, sc = mk([s1_3[i] for i in tr], None)
                    Xte, _ = mk([s1_3[i] for i in te], sc)
                    W, b, _, _ = _fit_logsoftmax(Xtr, y_s1[tr], C)
                    Z_lo[te] = _logits(Xte, W, b)
                ll_c = float(-np.mean(Z_lo[np.arange(len(s1_3)), y_s1] - logsumexp(Z_lo, axis=1)))
                if ll_c < best_ll:
                    best_ll, best_C, best_Z = ll_c, C, Z_lo
            T_s1 = _fit_temp_s1_lowo(best_Z, y_s1)
            Xtr_a, sc_a = mk(s1_3, None)
            Xte_u, _ = mk(u02_r, sc_a)
            W, b, g_inf, ok = _fit_logsoftmax(Xtr_a, y_s1, best_C)
            Zu = _logits(Xte_u, W, b)
            entry = {
                "selected_C_s1": best_C, "temp_T_s1_lowo": round(T_s1, 4),
                "grad_inf": g_inf, "converged": ok,
                "uncalibrated": _eval_logits(Zu, y_u, 1.0),
                "temp_calibrated": _eval_logits(Zu, y_u, T_s1),
            }
            if reg_key == "regC" and arm in ("history", "history_visual"):
                ct = {}
                for cn, cm in (("canonical", is_can), ("deviation", ~is_can)):
                    for sn, sm in (("common_ge5", s1_cnt >= 5), ("rare_1_to_4", (s1_cnt >= 1) & (s1_cnt <= 4)), ("unseen_0", s1_cnt == 0)):
                        m = cm & sm
                        ct[f"{cn}_x_{sn}"] = {"raw": _eval_logits(Zu[m], y_u[m], 1.0), "cal": _eval_logits(Zu[m], y_u[m], T_s1)}
                entry["joint_2x3_regC"] = ct
            arms_r[arm] = entry
        probe_out[reg_key] = arms_r

    out = {
        "schema": "pbb2ar2-results-v1",
        "classification": "RETROSPECTIVE_DEVELOPMENT_ON_EXPOSED_WORKERS",
        "raw_atr_timestamp_audit_before_sort": raw_atr_audit,
        "end_terminal_events_excluded": end_events,
        "attrition_by_horizon": {k: dict(v) for k, v in attrition.items()},
        "representative_samples_by_worker": rep_by_worker,
        "similarity_and_cross_modal": sim_all,
        "null_calibration_500_reps": null_cal_500,
        "source_only_probes_h3": probe_out,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    with open(os.path.join(THIS, "CMJ_PBB2AR2_RESULTS.json"), "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    rc = sim_all["3"]["regC_within_worker"]
    print(
        f"PBB2AR2_DONE atr_nonmono={raw_atr_audit['non_mono']} null500_fpr={null_cal_500['empirical_fpr_at_0p05']} "
        f"regC_vis={rc['obs']['ctx_vis']:+.4f}(pmax={rc['mc_seeds_summary']['ctx_vis_p_max']}) "
        f"regC_imu={rc['obs']['ctx_imu']:+.4f}(pmax={rc['mc_seeds_summary']['ctx_imu_p_max']}) "
        f"regC_cm={rc['obs']['cm_spearman']:+.4f}(ws_exc={rc['mc_seeds_summary']['cm_within_succ_excess']:+.4f},wsp={rc['mc_seeds_summary']['cm_within_succ_p_max']}) "
        f"wall={out['wall_s']}s"
    )


if __name__ == "__main__":
    main()
