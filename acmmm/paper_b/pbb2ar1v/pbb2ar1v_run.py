#!/usr/bin/env python3
"""PB-B2A-R1V — Complete unresolved numerical repairs & diagnostics on permitted data."""
from __future__ import annotations

import csv
import itertools
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import spearmanr

THIS = os.path.dirname(os.path.abspath(__file__))
PBB2A_DIR = os.path.join(os.path.dirname(THIS), "pbb2a")
PBB2AR1_DIR = os.path.join(os.path.dirname(THIS), "pbb2ar1")
PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb1/extracted"
sys.path.insert(0, PBB2A_DIR)
sys.path.insert(0, PBB2AR1_DIR)

import pbb2a_run as H
import pbb2ar1_repaired_lib as R


def fit_logsoftmax_stable(X: np.ndarray, y: np.ndarray, C: float, n_classes: int = 10):
    """Exact stable log-softmax L2 multinomial logistic regression (no probability clipping!)."""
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
    _, g_end = obj_grad(res.x)
    # Finite-difference check on 6 random coordinates
    rng = np.random.default_rng(42)
    coords = rng.choice(len(res.x), size=min(6, len(res.x)), replace=False)
    eps = 1e-6
    max_fd = 0.0
    for c in coords:
        xp = res.x.copy(); xp[c] += eps
        xm = res.x.copy(); xm[c] -= eps
        fd = (obj_grad(xp)[0] - obj_grad(xm)[0]) / (2 * eps)
        max_fd = max(max_fd, abs(fd - g_end[c]))
    W = res.x[:n_classes * d].reshape(n_classes, d)
    b = res.x[n_classes * d:]
    return W, b, {"success": bool(res.success), "nit": int(res.nit), "grad_inf": float(np.max(np.abs(g_end))), "max_fd_err": float(max_fd)}


def pred_logsoftmax(X: np.ndarray, W: np.ndarray, b: np.ndarray):
    Z = X @ W.T + b[None, :]
    lse = logsumexp(Z, axis=1)
    logP = Z - lse[:, None]
    return logP, np.exp(logP)


def main():
    t0 = time.perf_counter()

    # ---- TASK 1: Sensor timestamp fidelity & actual A/B/C eligibility ----
    ts_fidelity = {"atr_non_mono": 0, "atr_dup": 0, "atr_max_gap_ms": 0.0, "kpt_non_mono": 0, "kpt_dup": 0, "kpt_max_gap_ms": 0.0, "n_sessions_kpt": 0, "n_sessions_atr": 0}
    reg_counts = {str(h): Counter() for h in (1, 3, 5)}
    events = []
    for u in H.PERMITTED:
        sessions = ["S0100", "S0200", "S0300", "S0400"] if u == "U0104" else H.SESSIONS_5
        for s in sessions:
            scen = H._scenario(u, s)
            rows = H._load_op1hz(u, s)
            runs, _ = H._extract_runs(rows)
            # Raw kpt timestamp audit (before sorting)
            kp = os.path.join(PRIV, u, "kinect", "2d-kpt", "mmpose-hrnet-w48-posetrack18-384x288-posewarper-stage2", "single", f"{s}.json")
            raw_kts = [int(a["image_id"]) for a in json.load(open(kp))["annotations"]]
            dk = np.diff(raw_kts)
            ts_fidelity["n_sessions_kpt"] += 1
            if np.any(dk < 0): ts_fidelity["kpt_non_mono"] += 1
            if np.any(dk == 0): ts_fidelity["kpt_dup"] += int(np.sum(dk == 0))
            if len(dk): ts_fidelity["kpt_max_gap_ms"] = max(ts_fidelity["kpt_max_gap_ms"], float(np.max(dk)))
            ts_k, kp_k, bb_k = H._load_kpt_session(u, s)

            atr_s = None
            if u in H.U02_USERS:
                atr_s = H._load_atr_session(u, s)
                ts_fidelity["n_sessions_atr"] += 1
                for aid in ("atr01", "atr02", "atr03", "atr04"):
                    da = np.diff(atr_s[aid][0])
                    if np.any(da < 0): ts_fidelity["atr_non_mono"] += 1
                    if np.any(da == 0): ts_fidelity["atr_dup"] += int(np.sum(da == 0))
                    if len(da): ts_fidelity["atr_max_gap_ms"] = max(ts_fidelity["atr_max_gap_ms"], float(np.max(da)))

            for i in range(len(runs) - 1):
                cur_op, cur_box, cur_ts, cur_te, cur_dur, cur_el = runs[i]
                nxt_op, nxt_box, nxt_ts, nxt_te, nxt_dur, nxt_el = runs[i + 1]
                if cur_box != nxt_box:
                    continue
                h1 = (runs[i - 1][0],) if i >= 1 and runs[i - 1][1] == cur_box else ()
                box_start_ms = cur_ts - int(cur_el * 1000)
                ev = {"user": u, "cohort": "S1" if u in H.S1_USERS else "U02", "session": s, "scenario": scen, "box": cur_box, "cur": cur_op, "nxt": nxt_op, "h1": h1, "is_can": (nxt_op == H.OPS[(H.OP_TO_IDX[cur_op] + 1) % H.K]), "w3": None}
                for h in (1, 3, 5):
                    reg = R.classify_event_regime(nxt_ts, cur_ts, box_start_ms, h, 3000)
                    for rk in ("A_historical_oracle", "B_cutoff_valid", "C_full_window_cur_op"):
                        if reg[rk]:
                            reg_counts[str(h)][f"boundary_{rk}"] += 1
                    if h == 3 and reg["A_historical_oracle"]:
                        kv, _, _ = H._extract_kpt_feat(ts_k, kp_k, bb_k, reg["t_lo"], reg["t_hi"])
                        iv, _ = (H._extract_imu_feat(atr_s, reg["t_lo"], reg["t_hi"]) if atr_s is not None else (None, 0))
                        if kv is not None and (u in H.S1_USERS or iv is not None):
                            ev["w3"] = {"vis": kv, "imu": iv, "reg_B": reg["B_cutoff_valid"], "reg_C": reg["C_full_window_cur_op"], "t_lo": reg["t_lo"], "t_hi": reg["t_hi"], "t_trans": nxt_ts}
                            reg_counts["3"]["sensor_valid_A"] += 1
                            if reg["B_cutoff_valid"]: reg_counts["3"]["sensor_valid_B"] += 1
                            if reg["C_full_window_cur_op"]: reg_counts["3"]["sensor_valid_C"] += 1
                events.append(ev)

    # Save exact representative raw feature sample for zero-import verifier
    s1 = [e for e in events if e["cohort"] == "S1" and e["w3"] is not None]
    u02 = [e for e in events if e["cohort"] == "U02" and e["w3"] is not None]
    rep = u02[0]
    rep_sample = {
        "user": rep["user"], "session": rep["session"], "box": rep["box"], "cur": rep["cur"], "nxt": rep["nxt"],
        "t_lo": int(rep["w3"]["t_lo"]), "t_hi": int(rep["w3"]["t_hi"]), "t_trans": int(rep["w3"]["t_trans"]),
        "vis_feat": [float(x) for x in rep["w3"]["vis"]],
        "imu_feat": [float(x) for x in rep["w3"]["imu"]],
    }

    # ---- TASK 2: Historical solver vs strict stable log-softmax solver ----
    s1_edges = Counter((e["cur"], e["nxt"]) for e in s1)
    y_s1 = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in s1], dtype=np.int64)
    y_u02 = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in u02], dtype=np.int64)
    is_can = np.asarray([e["is_can"] for e in u02], dtype=bool)
    s1_cnt = np.asarray([s1_edges[(e["cur"], e["nxt"])] for e in u02], dtype=np.int64)

    def build_X(evs, use_vis, sc=None):
        parts = [H._hist_features(evs)]
        if use_vis:
            parts.append(np.asarray([e["w3"]["vis"] for e in evs], dtype=np.float64))
        X = np.concatenate(parts, axis=1)
        if sc is None:
            mu = X.mean(0); sd = np.maximum(X.std(0), 1e-8)
            return (X - mu) / sd, (mu, sd)
        return (X - sc[0]) / sc[1], sc

    Xh_tr, sc_h = build_X(s1, False); Xh_te, _ = build_X(u02, False, sc_h)
    Xhv_tr, sc_hv = build_X(s1, True); Xhv_te, _ = build_X(u02, True, sc_hv)

    # Historical PB-B2A clipped solver
    Wh_old, bh_old = H._fit_logreg_l2(Xh_tr, y_s1, C=1.0)
    Whv_old, bhv_old = H._fit_logreg_l2(Xhv_tr, y_s1, C=1.0)
    Ph_old = H._pred_proba(Xh_te, Wh_old, bh_old)
    Phv_old = H._pred_proba(Xhv_te, Whv_old, bhv_old)

    # Stable log-softmax solver
    Wh_new, bh_new, aud_h = fit_logsoftmax_stable(Xh_tr, y_s1, C=1.0)
    Whv_new, bhv_new, aud_hv = fit_logsoftmax_stable(Xhv_tr, y_s1, C=1.0)
    logPh_new, Ph_new = pred_logsoftmax(Xh_te, Wh_new, bh_new)
    logPhv_new, Phv_new = pred_logsoftmax(Xhv_te, Whv_new, bhv_new)

    ll_h_old = float(-np.mean(np.log(np.clip(Ph_old[np.arange(len(y_u02)), y_u02], 1e-15, 1.0))))
    ll_hv_old = float(-np.mean(np.log(np.clip(Phv_old[np.arange(len(y_u02)), y_u02], 1e-15, 1.0))))
    ll_h_new = float(-np.mean(logPh_new[np.arange(len(y_u02)), y_u02]))
    ll_hv_new = float(-np.mean(logPhv_new[np.arange(len(y_u02)), y_u02]))
    solver_cmp = {
        "hist_solver_ll_h": round(ll_h_old, 6), "hist_solver_ll_hv": round(ll_hv_old, 6), "hist_solver_delta": round(ll_hv_old - ll_h_old, 6),
        "stable_solver_ll_h": round(ll_h_new, 6), "stable_solver_ll_hv": round(ll_hv_new, 6), "stable_solver_delta": round(ll_hv_new - ll_h_new, 6),
        "max_abs_prob_diff_h": float(np.max(np.abs(Ph_new - Ph_old))),
        "max_abs_prob_diff_hv": float(np.max(np.abs(Phv_new - Phv_old))),
        "audit_h": aud_h, "audit_hv": aud_hv,
    }

    # ---- TASK 4: Joint 2x3 Canonical/Deviation x Common/Rare/Unseen decomposition + overconfidence metrics ----
    n = len(y_u02)
    ll_h_ev = -logPh_new[np.arange(n), y_u02]
    ll_hv_ev = -logPhv_new[np.arange(n), y_u02]
    d_all = float(np.mean(ll_hv_ev - ll_h_ev))
    ent_h = -np.sum(Ph_new * logPh_new, axis=1) / math.log(2)
    ent_hv = -np.sum(Phv_new * logPhv_new, axis=1) / math.log(2)
    conf_h = np.max(Ph_new, axis=1)
    conf_hv = np.max(Phv_new, axis=1)
    pt_h = Ph_new[np.arange(n), y_u02]
    pt_hv = Phv_new[np.arange(n), y_u02]
    Y_oh = np.zeros_like(Ph_new); Y_oh[np.arange(n), y_u02] = 1.0
    br_h = np.sum((Ph_new - Y_oh) ** 2, axis=1)
    br_hv = np.sum((Phv_new - Y_oh) ** 2, axis=1)
    acc_h = (np.argmax(Ph_new, axis=1) == y_u02).astype(float)
    acc_hv = (np.argmax(Phv_new, axis=1) == y_u02).astype(float)

    crosstab = {}
    for c_name, cm in (("canonical", is_can), ("deviation", ~is_can)):
        for s_name, sm in (("common_ge5", s1_cnt >= 5), ("rare_1_to_4", (s1_cnt >= 1) & (s1_cnt <= 4)), ("unseen_0", s1_cnt == 0)):
            m = cm & sm
            cnt = int(np.sum(m))
            if cnt == 0:
                crosstab[f"{c_name}_x_{s_name}"] = {"n": 0}
                continue
            contrib = float(np.sum((ll_hv_ev - ll_h_ev)[m]) / n)
            crosstab[f"{c_name}_x_{s_name}"] = {
                "n": cnt,
                "mean_ll_h": round(float(np.mean(ll_h_ev[m])), 4),
                "mean_ll_hv": round(float(np.mean(ll_hv_ev[m])), 4),
                "d_ll_contrib": round(contrib, 6),
                "pct_of_total_d_ll": round(100.0 * contrib / d_all, 2),
                "mean_conf_h": round(float(np.mean(conf_h[m])), 4),
                "mean_conf_hv": round(float(np.mean(conf_hv[m])), 4),
                "mean_entropy_bits_h": round(float(np.mean(ent_h[m])), 4),
                "mean_entropy_bits_hv": round(float(np.mean(ent_hv[m])), 4),
                "mean_p_true_h": round(float(np.mean(pt_h[m])), 4),
                "mean_p_true_hv": round(float(np.mean(pt_hv[m])), 4),
                "acc_h": round(float(np.mean(acc_h[m])), 4),
                "acc_hv": round(float(np.mean(acc_hv[m])), 4),
                "brier_h": round(float(np.mean(br_h[m])), 4),
                "brier_hv": round(float(np.mean(br_hv[m])), 4),
            }

    # ---- TASK 3: Exact enumeration check (n=6, 720 perms) + null calibration (20 trials) + LOWO U02 ----
    rng = np.random.default_rng(42)
    ye = np.array([0, 0, 0, 1, 1, 1])
    Xe = np.array([[1.0, 0.2], [0.9, -0.1], [0.8, 0.3], [-0.9, 0.1], [-1.0, -0.2], [-0.8, 0.0]])
    Xe = Xe / np.linalg.norm(Xe, axis=1, keepdims=True)
    Se = Xe @ Xe.T
    ii, jj = np.triu_indices(6, k=1)
    sm_obs = (ye[ii] == ye[jj])
    obs_e = float(np.mean(Se[ii, jj][sm_obs]) - np.mean(Se[ii, jj][~sm_obs]))
    enum_vals = []
    for perm in itertools.permutations(range(6)):
        yp = ye[list(perm)]
        sm_p = (yp[ii] == yp[jj])
        enum_vals.append(float(np.mean(Se[ii, jj][sm_p]) - np.mean(Se[ii, jj][~sm_p])))
    exact_enum_p = float(np.mean(np.array(enum_vals) >= obs_e - 1e-15))
    exact_enum_null_mean = float(np.mean(enum_vals))

    # 20 repeated synthetic nulls calibration
    null_ps = []
    for sd_i in range(20):
        rn = np.random.default_rng(1000 + sd_i)
        yn = rn.integers(0, 2, size=40)
        Xvn = rn.standard_normal((40, 4))
        Xin = rn.standard_normal((40, 4))
        sr = R.stratified_similarity_and_cross_modal(Xvn, Xin, yn, ["S"] * 40, [f"b{k}" for k in range(40)], n_perm=200, seed=2000 + sd_i)
        null_ps.append(sr["pair_weighted"]["vis_p_one_sided"])
    null_cal = {"n_trials": 20, "frac_p_lt_0p05": round(float(np.mean(np.array(null_ps) < 0.05)), 3), "mean_p": round(float(np.mean(null_ps)), 3)}

    # Per-worker & LOWO U02 sensitivity at h=3s (Regime C)
    u02_c = [e for e in u02 if e["w3"]["reg_C"]]
    def run_sim_subset(sub):
        Xv = np.asarray([e["w3"]["vis"] for e in sub], dtype=np.float64)
        Xi = np.asarray([e["w3"]["imu"] for e in sub], dtype=np.float64)
        Xv = (Xv - Xv.mean(0)) / np.maximum(Xv.std(0), 1e-8)
        Xi = (Xi - Xi.mean(0)) / np.maximum(Xi.std(0), 1e-8)
        ys = np.asarray([H.OP_TO_IDX[e["nxt"]] for e in sub], dtype=np.int64)
        strata = [(e["scenario"], e["user"], e["cur"], e["h1"]) for e in sub]
        boxes = [(e["user"], e["session"], e["box"]) for e in sub]
        return R.stratified_similarity_and_cross_modal(Xv, Xi, ys, strata, boxes, n_perm=1000, seed=42)

    per_worker_regC = {wu: run_sim_subset([e for e in u02_c if e["user"] == wu]) for wu in H.U02_USERS}
    lowo_regC = {f"drop_{wu}": run_sim_subset([e for e in u02_c if e["user"] != wu]) for wu in H.U02_USERS}

    # Properly centered synthetic Simpson's test (preserving historical uncentered failure separately!)
    n_s = 60
    w_id = np.array([0] * 30 + [1] * 30)
    y_s = np.concatenate([np.array([0] * 24 + [1] * 6), np.array([0] * 6 + [1] * 24)])
    shift_w = np.where(w_id == 0, 5.0, -5.0)[:, None] * np.array([[1, 0, 0, 0]])
    shift_y = np.where(y_s == 0, 0.8, -0.8)[:, None] * np.array([[0, 1, 0, 0]])
    Xv_s = shift_w + shift_y + 0.3 * rng.standard_normal((n_s, 4))
    Xi_s = shift_w + shift_y + 0.3 * rng.standard_normal((n_s, 4))
    # Center within each worker before cosine similarity!
    Xv_sc = Xv_s.copy(); Xi_sc = Xi_s.copy()
    for w in (0, 1):
        Xv_sc[w_id == w] -= Xv_sc[w_id == w].mean(0)
        Xi_sc[w_id == w] -= Xi_sc[w_id == w].mean(0)
    simpsons_centered = R.stratified_similarity_and_cross_modal(Xv_sc, Xi_sc, y_s, [f"W{w}" for w in w_id], [f"b{i}" for i in range(n_s)], n_perm=300, seed=42)

    out = {
        "schema": "pbb2ar1v-results-v1",
        "timestamp_fidelity": ts_fidelity,
        "regime_eligibility_counts": {k: dict(v) for k, v in reg_counts.items()},
        "representative_raw_sample": rep_sample,
        "solver_comparison_h3_C1": solver_cmp,
        "joint_2x3_loss_crosstab_h3_C1": crosstab,
        "d_all_stable_h3_C1": round(d_all, 6),
        "exact_enumeration_n6_720": {"obs": round(obs_e, 6), "null_mean": round(exact_enum_null_mean, 6), "exact_p": round(exact_enum_p, 6)},
        "null_calibration_20_trials": null_cal,
        "simpsons_worker_centered_check": simpsons_centered["pair_weighted"],
        "regC_per_worker": {k: {"n_strata": v["n_strata"], "n_pairs": v["n_pairs"], "ctx_bal": v.get("context_balanced"), "cm": v.get("cross_modal_node_perm")} for k, v in per_worker_regC.items()},
        "regC_lowo_u02": {k: {"n_strata": v["n_strata"], "n_pairs": v["n_pairs"], "ctx_bal": v.get("context_balanced"), "cm": v.get("cross_modal_node_perm")} for k, v in lowo_regC.items()},
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    with open(os.path.join(THIS, "CMJ_PBB2AR1V_RESULTS.json"), "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")

    print(
        f"PBB2AR1V_DONE d_old={solver_cmp['hist_solver_delta']:+.5f} d_new={solver_cmp['stable_solver_delta']:+.5f} "
        f"max_pdiff={solver_cmp['max_abs_prob_diff_hv']:.2e} max_fd={aud_hv['max_fd_err']:.2e} "
        f"simp_centered={simpsons_centered['pair_weighted']['vis_obs']:+.4f} "
        f"enum_p={exact_enum_p:.4f} null_cal_fpr={null_cal['frac_p_lt_0p05']} wall={out['wall_s']}s"
    )


if __name__ == "__main__":
    main()
