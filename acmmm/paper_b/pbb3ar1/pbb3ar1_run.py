#!/usr/bin/env python3
"""PB-B3A-R1 — Corrected mechanism identification & procedural-prior suppression audit.

Retrospective development on exposed workers ONLY (OpenPack v1.0.0).
Zero access to anchors, IMU-only, or sealed workers. Zero neural training.
Preserves PB-B3A and all prior stages untouched.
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
PBB3A_DIR = os.path.join(os.path.dirname(THIS), "pbb3a")
PBB2B_DIR = os.path.join(os.path.dirname(THIS), "pbb2b")
PBB2A_DIR = os.path.join(os.path.dirname(THIS), "pbb2a")
PRIV_EX = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb1/extracted"
sys.path.insert(0, PBB3A_DIR)
sys.path.insert(0, PBB2B_DIR)
sys.path.insert(0, PBB2A_DIR)

import pbb2a_run as H
import pbb2b_run as B
import pbb3a_run as A

SEEDS = [42, 1027, 3407, 67, 666]
N_PERM = 1000
LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0]
EXT_C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)


def _round_keep_tiny(d):
    if isinstance(d, dict):
        return {k: _round_keep_tiny(v) for k, v in d.items()}
    if isinstance(d, float):
        if d != 0.0 and abs(d) < 1e-3:
            return d
        return round(d, 6)
    return d


def _build_outer_fold(full_s1_evs: list, held_out_worker: str, fkey: str, x_mode: str, use_off: bool, use_h1: bool, fixed_alpha: float | None = None, noise_full=None):
    """Actual production outer-fold builder taking COMPLETE S1 dataset."""
    tr = [i for i, e in enumerate(full_s1_evs) if e["user"] != held_out_worker]
    te = [i for i, e in enumerate(full_s1_evs) if e["user"] == held_out_worker]
    tr_e = [full_s1_evs[i] for i in tr]
    te_e = [full_s1_evs[i] for i in te]
    if use_off:
        off_tr, a_tr, m_tr = A._nested_offsets_and_alpha(tr_e, use_h1, fixed_alpha=fixed_alpha)
        off_te = B._smoothed_pred(m_tr, te_e, use_h1)
    else:
        off_tr = np.zeros((len(tr), H.K), dtype=np.float64)
        off_te = np.zeros((len(te), H.K), dtype=np.float64)
        a_tr = None
    Xtr, sc = A._build_X(tr_e, x_mode, fkey, (noise_full[tr] if noise_full is not None else None), None)
    Xte, _ = A._build_X(te_e, x_mode, fkey, (noise_full[te] if noise_full is not None else None), sc)
    y_tr = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in tr_e], dtype=np.int64)
    return tr, te, Xtr, Xte, sc, off_tr, off_te, a_tr, y_tr


def _mutation_leakage_tests(s1_c: list):
    """Test actual outer-fold builder on COMPLETE mutated datasets for EVERY worker + positive-control leaky check."""
    results = {}
    all_pass = True
    for wu in H.S1_USERS:
        s1_mut = [dict(e, nxt=H.OPS[(H.OP_TO_IDX[e["nxt"]] + 3) % H.K]) if e["user"] == wu else e for e in s1_c]
        _, _, X1, _, sc1, off1, _, _, y1 = _build_outer_fold(s1_c, wu, "F0", "vis", True, True, fixed_alpha=0.1)
        _, _, X2, _, sc2, off2, _, _, y2 = _build_outer_fold(s1_mut, wu, "F0", "vis", True, True, fixed_alpha=0.1)
        W1, b1, _, _, _ = A._fit_convex_resid(X1, y1, off1, 1.0, True)
        W2, b2, _, _, _ = A._fit_convex_resid(X2, y2, off2, 1.0, True)
        d_sc = max(float(np.max(np.abs(sc1[0] - sc2[0]))), float(np.max(np.abs(sc1[1] - sc2[1]))))
        d_off = float(np.max(np.abs(off1 - off2)))
        d_X = float(np.max(np.abs(X1 - X2)))
        d_W = float(np.max(np.abs(W1 - W2)))
        d_b = float(np.max(np.abs(b1 - b2)))
        ok = (max(d_sc, d_off, d_X, d_W, d_b) == 0.0)
        all_pass = all_pass and ok
        results[wu] = {"d_sc": d_sc, "d_off_tr": d_off, "d_Xtr": d_X, "d_W": d_W, "d_b": d_b, "passed": ok}

    # Positive control: historical leaky precomputed-offset builder MUST show >0 diff on U0101 mutation!
    s1_mut_1 = [dict(e, nxt=H.OPS[(H.OP_TO_IDX[e["nxt"]] + 3) % H.K]) if e["user"] == "U0101" else e for e in s1_c]
    def leaky_off(evs):
        off = np.zeros((len(evs), H.K))
        for iw in H.S1_USERS:
            it = [i for i, e in enumerate(evs) if e["user"] != iw]
            ie = [i for i, e in enumerate(evs) if e["user"] == iw]
            off[ie] = B._smoothed_pred(B._smoothed_fit([evs[i] for i in it], 0.1), [evs[i] for i in ie], True)
        return off[[i for i, e in enumerate(evs) if e["user"] != "U0101"]]
    lo_diff = float(np.max(np.abs(leaky_off(s1_c) - leaky_off(s1_mut_1))))
    return {"nested_by_worker": results, "all_nested_passed": all_pass, "leaky_positive_control_diff": lo_diff, "leaky_detected": bool(lo_diff > 0.0)}


def _per_row_metrics(Z: np.ndarray, T: float, y: np.ndarray):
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
    pred = np.argmax(P, axis=1)
    return t1, mrr, ll, br, pt, pred, (t == 1)


def _fractional_attribution(Z_ref: np.ndarray, T_ref: float, Z_cand: np.ndarray, T_cand: float, y: np.ndarray):
    r_t1, r_mrr, r_ll, r_br, r_pt, r_pred, r_uniq = _per_row_metrics(Z_ref, T_ref, y)
    c_t1, c_mrr, c_ll, c_br, c_pt, c_pred, c_uniq = _per_row_metrics(Z_cand, T_cand, y)
    diff = c_t1 - r_t1
    gain = float(np.sum(np.maximum(diff, 0.0)))
    loss = float(np.sum(np.maximum(-diff, 0.0)))
    n = len(y)
    d_acc = float(np.mean(diff))
    identity_err = abs((gain - loss) - n * d_acc)
    both_uniq = r_uniq & c_uniq
    return {
        "n": int(n),
        "d_top1": d_acc,
        "d_mrr": float(np.mean(c_mrr - r_mrr)),
        "d_ll": float(np.mean(c_ll - r_ll)),
        "d_brier": float(np.mean(c_br - r_br)),
        "d_p_true": float(np.mean(c_pt - r_pt)),
        "fractional_gain_sum": gain,
        "fractional_loss_sum": loss,
        "fractional_identity_err": identity_err,
        "det_uniq_gain": int(np.sum(both_uniq & (r_t1 == 0.0) & (c_t1 == 1.0))),
        "det_uniq_loss": int(np.sum(both_uniq & (r_t1 == 1.0) & (c_t1 == 0.0))),
        "n_argmax_flips": int(np.sum(r_pred != c_pred)),
    }


def _fit_nested_lambda_arm(s1_evs, u02_evs, fkey: str, x_mode: str, fit_int: bool, lam_prior: float, use_h1: bool = True, c_grid=EXT_C_GRID, noise_s1=None, noise_u02=None):
    y_s1 = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in s1_evs], dtype=np.int64)
    outer_data = {}
    for wu in H.S1_USERS:
        tr, te, Xtr, Xte, _, off_tr, off_te, _, _ = _build_outer_fold(s1_evs, wu, fkey, x_mode, True, use_h1, noise_full=noise_s1)
        outer_data[wu] = (tr, te, Xtr, Xte, lam_prior * off_tr, lam_prior * off_te)
    best = (1e9, c_grid[0], None)
    max_g = 0.0; all_ok = True
    for C in c_grid:
        Zl = np.zeros((len(s1_evs), H.K), dtype=np.float64)
        for wu in H.S1_USERS:
            tr, te, Xtr, Xte, otr, ote = outer_data[wu]
            W, b, g, ok, _ = A._fit_convex_resid(Xtr, y_s1[tr], otr, C, fit_int)
            max_g = max(max_g, g); all_ok = all_ok and ok and (g <= 1e-6)
            Z = ote.copy()
            if Xte is not None: Z = Z + Xte @ W.T
            if fit_int: Z = Z + b[None, :]
            Zl[te] = Z
        ll = float(-np.mean(Zl[np.arange(len(s1_evs)), y_s1] - logsumexp(Zl, axis=1)))
        if ll < best[0]:
            best = (ll, C, Zl)
    T = A._fit_temp(best[2], y_s1)
    off_f, a_f, m_f = A._nested_offsets_and_alpha(s1_evs, use_h1)
    off_u = B._smoothed_pred(m_f, u02_evs, use_h1)
    Xf, sc_f = A._build_X(s1_evs, x_mode, fkey, noise_s1, None)
    Xu, _ = A._build_X(u02_evs, x_mode, fkey, noise_u02, sc_f)
    W, b, gf, okf, obj_f = A._fit_convex_resid(Xf, y_s1, lam_prior * off_f, best[1], fit_int)
    max_g = max(max_g, gf); all_ok = all_ok and okf and (gf <= 1e-6)
    V_u = (Xu @ W.T if Xu is not None else 0.0) + (b[None, :] if fit_int else 0.0)
    Zu = lam_prior * off_u + V_u
    return {"alpha": a_f, "C": best[1], "T": T, "kkt_ok": all_ok, "max_g": max_g, "final_obj": obj_f, "W": W, "b": b, "sc": sc_f, "m_f": m_f, "off_u": off_u, "V_u": V_u, "Zu": Zu}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast-check", action="store_true")
    args = ap.parse_args()

    seeds = [42] if args.fast_check else SEEDS
    n_perm = 50 if args.fast_check else N_PERM
    n_tr_shuf = 10 if args.fast_check else 100
    t0 = time.perf_counter()

    # ---- Extract h=3s events + exact 591 vs 567 B-exclusive reconciliation ----
    s1_b, s1_c, u02_b, u02_c, u02_bx = [], [], [], [], []
    bx_excl_reasons = Counter()
    bx_raw_count = 0
    bx_elig_ovl = Counter()
    for u in H.PERMITTED:
        slist = ["S0100", "S0200", "S0300", "S0400"] if u == "U0104" else H.SESSIONS_5
        for s in slist:
            scen = H._scenario(u, s)
            rows_raw = B._load_op1hz(u, s)
            ts_map = {t: (b, op) for t, b, op in rows_raw}
            runs = B._extract_runs(rows_raw)
            ts_k, kp_k, bb_k = B._load_kpt(u, s)
            sens = B._load_atr(u, s) if u in H.U02_USERS else None
            for i in range(len(runs) - 1):
                co, cb, cts, cte, _, cel = runs[i]
                no, nb, nts, _, _, _ = runs[i + 1]
                if nb != cb: continue
                t_hi = nts - 3000; t_lo = t_hi - 3000
                box_start = cts - int(cel * 1000)
                regA = (t_lo >= box_start)
                regB_raw = (t_hi >= cts) and (t_hi <= cte + 1000)
                regC_raw = (t_lo >= cts) and (t_hi <= cte + 1000)
                is_bx_raw = (u in H.U02_USERS and regB_raw and not regC_raw)
                if is_bx_raw:
                    bx_raw_count += 1
                if not (regA and regB_raw):
                    if is_bx_raw: bx_excl_reasons["fail_regA_box_start"] += 1
                    continue
                kl = B._extract_kpt_ladder(ts_k, kp_k, bb_k, t_lo, t_hi)
                if kl is None:
                    if is_bx_raw: bx_excl_reasons["fail_kpt_coverage_or_gap"] += 1
                    continue
                if sens is not None and B._extract_imu_ladder(sens, t_lo, t_hi) is None:
                    if is_bx_raw: bx_excl_reasons["fail_atr_coverage_or_gap"] += 1
                    continue
                h1 = (runs[i - 1][0],) if i >= 1 and runs[i - 1][1] == cb else ()
                ev = {
                    "user": u, "session": s, "scenario": scen, "box": cb,
                    "cur": co, "nxt": no, "h1": h1,
                    "is_can": (no == H.OPS[(H.OP_TO_IDX[co] + 1) % H.K]),
                    "vis": {"F0": kl[0], "F2": kl[2]},
                    "t_lo": int(t_lo), "t_hi": int(t_hi),
                }
                if u in H.S1_USERS:
                    s1_b.append(ev)
                    if regC_raw: s1_c.append(ev)
                else:
                    u02_b.append(ev)
                    if regC_raw: u02_c.append(ev)
                    if regB_raw and not regC_raw:
                        u02_bx.append(ev)
                        prev_op = runs[i - 1][0] if i >= 1 and runs[i - 1][1] == cb else None
                        for t_s in range(t_lo, t_hi, 1000):
                            rec = ts_map.get(t_s)
                            if rec is None: bx_elig_ovl["missing_slot"] += 1
                            elif rec[1] in H.NULL_IDS: bx_elig_ovl["null_slot"] += 1
                            elif rec[1] == co and rec[0] == cb: bx_elig_ovl["current_op"] += 1
                            elif prev_op is not None and rec[1] == prev_op and rec[0] == cb: bx_elig_ovl["immediately_preceding_op"] += 1
                            else: bx_elig_ovl["other_op_or_box"] += 1

    bx_recon = {
        "raw_b_exclusive_count": bx_raw_count,
        "eligible_b_exclusive_count": len(u02_bx),
        "excluded_count": bx_raw_count - len(u02_bx),
        "excluded_by_reason": dict(bx_excl_reasons),
        "eligible_1s_slot_counts": dict(bx_elig_ovl),
        "eligible_1s_slot_fracs": {k: v / max(sum(bx_elig_ovl.values()), 1) for k, v in bx_elig_ovl.items()},
    }
    print(f"EXTRACT_DONE {time.perf_counter()-t0:.1f}s | bx_raw={bx_raw_count} bx_elig={len(u02_bx)} excl={dict(bx_excl_reasons)}", flush=True)

    # ---- Sec 1A: True outer-fold leakage mutation tests + positive control ----
    leak_tests = _mutation_leakage_tests(s1_c)

    # ---- Sec 1B: Complete 64-arm suite (2 regimes x 2 priors x 2 features x 8 arms) ----
    arms_8 = ["prior_only", "prior_temp", "prior_intercept", "prior_hist_resid", "prior_vis_no_int", "prior_vis_with_int", "conv_hist_vis", "prior_noise_with_int"]
    suites_64 = {}
    for rk, s1_r, u02_r in (("regC_matched_s1", s1_c, u02_c), ("regB_matched_s1", s1_b, u02_b)):
        y_u = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in u02_r], dtype=np.int64)
        for pn, use_h1 in (("cur_h1", True), ("cur", False)):
            for fk in ("F0", "F2"):
                sk = f"{rk}__{pn}__{fk}"
                rn = np.random.default_rng(20261230)
                df_ = len(s1_r[0]["vis"][fk])
                ns1 = rn.standard_normal((len(s1_r), df_)); nu = rn.standard_normal((len(u02_r), df_))
                so = {}
                for arm in arms_8:
                    m = A._fit_nested_arm(s1_r, u02_r, arm, fk, use_h1, ns1, nu)
                    so[arm] = {"alpha": m["alpha"], "C": m["C"], "T": m["T"], "kkt_ok": m["kkt_ok"], "max_g": m["max_g"], "cal": B._eval_logits(m["Zu"], y_u, m["T"])}
                suites_64[sk] = so
    print(f"SEC1_64ARMS_DONE {time.perf_counter()-t0:.1f}s | leak_ok={leak_tests['all_nested_passed']} leaky_det={leak_tests['leaky_detected']}", flush=True)

    # ---- Sec 2: Deep audit of operation 1000 ----
    s1_1000 = [e for e in s1_c if e["cur"] == 1000]
    u02_1000 = [e for e in u02_c if e["cur"] == 1000]
    op1000_audit = {
        "s1_regC_count": len(s1_1000),
        "s1_regC_successors": {str(k): int(v) for k, v in Counter(e["nxt"] for e in s1_1000).items()},
        "s1_regC_h1_counts": {str(k): int(v) for k, v in Counter(str(e["h1"]) for e in s1_1000).items()},
        "u02_regC_count": len(u02_1000),
        "u02_regC_by_worker": dict(Counter(e["user"] for e in u02_1000)),
        "u02_regC_by_scenario": dict(Counter(e["scenario"] for e in u02_1000)),
        "u02_regC_successors": {str(k): int(v) for k, v in Counter(e["nxt"] for e in u02_1000).items()},
    }

    # ---- Sec 3: Procedural-prior suppression (lambda={0,0.25,0.5,0.75,1}) ----
    supp = {}
    for rk, s1_r, u02_r in (("regC_h3", s1_c, u02_c), ("regB_h3", s1_b, u02_b)):
        y_u = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in u02_r], dtype=np.int64)
        is_dev = np.asarray([not e["is_can"] for e in u02_r], dtype=bool)
        for fk in (("F0", "F2") if rk == "regC_h3" else ("F0",)):
            key = f"{rk}__{fk}"
            rn = np.random.default_rng(20261230)
            df_ = len(s1_r[0]["vis"][fk])
            ns1 = rn.standard_normal((len(s1_r), df_)); nu = rn.standard_normal((len(u02_r), df_))
            # Retrained residuals at each lambda with extended C grid
            retrained = {}
            lam1_models = {}
            for lam_p in LAMBDAS:
                l_out = {}
                for aname, xm, fint in (
                    ("intercept_only", "none", True),
                    ("hist_only", "hist", True),
                    ("vis_no_int", "vis", False),
                    ("vis_with_int", "vis", True),
                    ("noise_with_int", "noise", True),
                ):
                    m = _fit_nested_lambda_arm(s1_r, u02_r, fk, xm, fint, lam_p, True, EXT_C_GRID, ns1, nu)
                    if lam_p == 1.0:
                        lam1_models[aname] = m
                    ev = B._eval_logits(m["Zu"], y_u, m["T"])
                    dev_rec = float(np.mean(np.argmax(m["Zu"][is_dev], axis=1) == y_u[is_dev])) if np.any(is_dev) else 0.0
                    # Prior margin vs visual correction magnitude
                    p_sort = np.sort(lam_p * m["off_u"], axis=1)
                    margin = p_sort[:, -1] - p_sort[:, -2]
                    vis_mag = np.max(m["V_u"], axis=1) - np.min(m["V_u"], axis=1)
                    l_out[aname] = {
                        "C": m["C"], "T": m["T"], "kkt_ok": m["kkt_ok"],
                        "cal_ll": ev["log_loss"], "brier": ev["brier"], "top1": ev["tie_exp_top1"], "mrr": ev["tie_exp_mrr"],
                        "dev_recall": dev_rec,
                        "flips_vs_prior": int(np.sum(np.argmax(m["Zu"], axis=1) != np.argmax(m["off_u"], axis=1))),
                        "prior_margin_median": float(np.median(margin)),
                        "vis_mag_median": float(np.median(vis_mag)),
                        "frac_vis_gt_margin": float(np.mean(vis_mag > margin)),
                    }
                retrained[str(lam_p)] = l_out
            # Frozen lambda=1 model scaled across lambdas
            frozen = {}
            mv1 = lam1_models["vis_with_int"]
            for lam_p in LAMBDAS:
                Zs = lam_p * mv1["off_u"] + mv1["V_u"]
                ev = B._eval_logits(Zs, y_u, mv1["T"])
                frozen[str(lam_p)] = {
                    "cal_ll": ev["log_loss"], "brier": ev["brier"], "top1": ev["tie_exp_top1"], "mrr": ev["tie_exp_mrr"],
                    "dev_recall": float(np.mean(np.argmax(Zs[is_dev], axis=1) == y_u[is_dev])) if np.any(is_dev) else 0.0,
                    "flips_vs_prior": int(np.sum(np.argmax(Zs, axis=1) != np.argmax(mv1["off_u"], axis=1))),
                }
            supp[key] = {"retrained": retrained, "frozen_lambda1_scaled": frozen}
    print(f"SEC3_SUPP_DONE {time.perf_counter()-t0:.1f}s", flush=True)

    # ---- Sec 4: Corrected event-specific diagnostics & op1000/U0209 fractional attribution ----
    def eval_group_info(evs):
        grps = defaultdict(list)
        for i, e in enumerate(evs):
            grps[(e["user"], e["scenario"], e["cur"], e["h1"])].append(i)
        n_mov = 0; n_info = 0; n_info_g = 0; n_mov_g = 0
        for idxs in grps.values():
            if len(idxs) > 1:
                n_mov += len(idxs); n_mov_g += 1
                ys_g = set(evs[i]["nxt"] for i in idxs)
                if len(ys_g) > 1:
                    n_info += len(idxs); n_info_g += 1
        return {"n_total": len(evs), "n_movable_groups": n_mov_g, "n_movable_obs": n_mov, "n_informative_multi_succ_groups": n_info_g, "n_informative_obs": n_info}

    group_info = {"S1_regC": eval_group_info(s1_c), "U02_regC": eval_group_info(u02_c), "U02_regB": eval_group_info(u02_b)}

    # Fractional attribution on regC_h3 F0 (lambda=1.0) + sensitivity slices (without op1000, U0209, ties)
    y_uc = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in u02_c], dtype=np.int64)
    m_pri = A._fit_nested_arm(s1_c, u02_c, "prior_only", "F0", True)
    m_int = A._fit_nested_arm(s1_c, u02_c, "prior_intercept", "F0", True)
    m_vis = A._fit_nested_arm(s1_c, u02_c, "prior_vis_with_int", "F0", True)
    m_ub = B._smoothed_pred(m_vis["m_f"], u02_c, True)
    is_tie = (np.sum(m_ub == np.max(m_ub, axis=1, keepdims=True), axis=1) > 1)
    is_1000 = np.asarray([e["cur"] == 1000 for e in u02_c], dtype=bool)
    is_u0209 = np.asarray([e["user"] == "U0209" for e in u02_c], dtype=bool)

    frac_attr = {
        "overall": _fractional_attribution(m_pri["Zu"], 1.0, m_vis["Zu"], m_vis["T"], y_uc),
        "vs_intercept_overall": _fractional_attribution(m_int["Zu"], m_int["T"], m_vis["Zu"], m_vis["T"], y_uc),
        "only_op1000": _fractional_attribution(m_pri["Zu"][is_1000], 1.0, m_vis["Zu"][is_1000], m_vis["T"], y_uc[is_1000]),
        "without_op1000": _fractional_attribution(m_pri["Zu"][~is_1000], 1.0, m_vis["Zu"][~is_1000], m_vis["T"], y_uc[~is_1000]),
        "without_U0209": _fractional_attribution(m_pri["Zu"][~is_u0209], 1.0, m_vis["Zu"][~is_u0209], m_vis["T"], y_uc[~is_u0209]),
        "without_ties": _fractional_attribution(m_pri["Zu"][~is_tie], 1.0, m_vis["Zu"][~is_tie], m_vis["T"], y_uc[~is_tie]),
        "only_ties": _fractional_attribution(m_pri["Zu"][is_tie], 1.0, m_vis["Zu"][is_tie], m_vis["T"], y_uc[is_tie]),
        "only_op1000_U0209_tie": _fractional_attribution(m_pri["Zu"][is_1000 & is_u0209 & is_tie], 1.0, m_vis["Zu"][is_1000 & is_u0209 & is_tie], m_vis["T"], y_uc[is_1000 & is_u0209 & is_tie]),
    }

    # 100 paired training shuffles on primary regC_h3 F0 (fixed selected C/alpha for exact paired comparison)
    tr_grps = defaultdict(list)
    for i, e in enumerate(s1_c):
        tr_grps[(e["user"], e["scenario"], e["cur"], e["h1"])].append(i)
    tr_mov = [np.asarray(v, dtype=np.int64) for v in tr_grps.values() if len(v) > 1]
    off_f, a_f, m_f = A._nested_offsets_and_alpha(s1_c, True, fixed_alpha=m_vis["alpha"])
    off_u = B._smoothed_pred(m_f, u02_c, True)
    Xv_s1 = np.asarray([e["vis"]["F0"] for e in s1_c]); mu_v = Xv_s1.mean(0); sd_v = np.maximum(Xv_s1.std(0), 1e-8)
    Xv_s1_n = (Xv_s1 - mu_v) / sd_v
    Xv_u_n = (np.asarray([e["vis"]["F0"] for e in u02_c]) - mu_v) / sd_v
    y_s1c = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in s1_c], dtype=np.int64)
    ev_obs = B._eval_logits(m_vis["Zu"], y_uc, m_vis["T"])
    sh_lls, sh_t1s = [], []
    ge_t1 = le_ll = 0
    for sd in range(n_tr_shuf):
        rn = np.random.default_rng(90000 + sd)
        idx = np.arange(len(s1_c))
        for g in tr_mov:
            idx[g] = g[rn.permutation(len(g))]
        Ws, bs, _, _, _ = A._fit_convex_resid(Xv_s1_n[idx], y_s1c, off_f, m_vis["C"], True)
        Zs = off_u + Xv_u_n @ Ws.T + bs[None, :]
        evs_ = B._eval_logits(Zs, y_uc, m_vis["T"])
        sh_lls.append(evs_["log_loss"]); sh_t1s.append(evs_["tie_exp_top1"])
        if evs_["tie_exp_top1"] >= ev_obs["tie_exp_top1"]: ge_t1 += 1
        if evs_["log_loss"] <= ev_obs["log_loss"]: le_ll += 1
    tr_shuf_100 = {
        "n_refits": n_tr_shuf,
        "obs_ll": ev_obs["log_loss"], "shuf_ll_mean": float(np.mean(sh_lls)), "shuf_ll_sd": float(np.std(sh_lls)),
        "p_ll_le": (le_ll + 1) / (n_tr_shuf + 1),
        "obs_top1": ev_obs["tie_exp_top1"], "shuf_top1_mean": float(np.mean(sh_t1s)), "shuf_top1_sd": float(np.std(sh_t1s)),
        "p_top1_ge": (ge_t1 + 1) / (n_tr_shuf + 1),
    }

    # Residual visual variation beyond (op, worker, h1) means
    ctx_map = defaultdict(list)
    for i, e in enumerate(u02_c):
        ctx_map[(e["user"], e["cur"], e["h1"])].append(i)
    Xv_uc = np.asarray([e["vis"]["F0"] for e in u02_c]); Xv_uc = (Xv_uc - Xv_uc.mean(0)) / np.maximum(Xv_uc.std(0), 1e-8)
    Xv_res = np.zeros_like(Xv_uc)
    for idxs in ctx_map.values():
        Xv_res[idxs] = Xv_uc[idxs] - Xv_uc[idxs].mean(0)
    var_frac_beyond_ctx = float(np.sum(Xv_res ** 2) / max(np.sum(Xv_uc ** 2), 1e-12))

    print(f"SEC4_DIAG_DONE {time.perf_counter()-t0:.1f}s", flush=True)

    out = {
        "schema": "pbb3ar1-results-v1",
        "classification": "RETROSPECTIVE_DEVELOPMENT_ON_EXPOSED_WORKERS",
        "fast_check": bool(args.fast_check),
        "protocol_file": "acmmm/paper_b/pbb3ar1/CMJ_PBB3AR1_PROTOCOL_FROZEN.json",
        "leakage_mutation_tests": leak_tests,
        "b_exclusive_reconciliation": _round_keep_tiny(bx_recon),
        "suites_64_arms": _round_keep_tiny(suites_64),
        "operation_1000_audit": op1000_audit,
        "procedural_prior_suppression": _round_keep_tiny(supp),
        "group_informativeness": group_info,
        "fractional_attribution_regC_h3_F0": _round_keep_tiny(frac_attr),
        "training_shuffles_regC_h3_F0": _round_keep_tiny(tr_shuf_100),
        "visual_var_frac_beyond_op_worker_h1": round(var_frac_beyond_ctx, 6),
        "primary_regC_F0_model_check": {"C": m_vis["C"], "T": m_vis["T"], "alpha": m_vis["alpha"], "final_obj": m_vis["final_obj"], "raw_ll": B._eval_logits(m_vis["Zu"], y_uc, 1.0)["log_loss"]},
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    out_name = "CMJ_PBB3AR1_FASTCHECK.json" if args.fast_check else "CMJ_PBB3AR1_RESULTS.json"
    with open(os.path.join(THIS, out_name), "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(f"PBB3AR1_DONE file={out_name} wall={out['wall_s']}s leak_ok={leak_tests['all_nested_passed']} leaky_det={leak_tests['leaky_detected']}", flush=True)


if __name__ == "__main__":
    main()
