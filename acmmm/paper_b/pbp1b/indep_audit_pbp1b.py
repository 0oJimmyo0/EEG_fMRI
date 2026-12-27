#!/usr/bin/env python3
"""Independent PB-P1B implementation audit verifier (no production imports).

Uses only numpy/scipy and the independent core pbp1b indep_core_pbp1b.
Independently verifies counts/nested consumers, condition-10 finite-T
population derivation/erratum, SOBI nonidentity-whitening defect/correction,
DSA determinant/restart/convergence and delay-block indexing, degeneracy/NaN,
and zero-norm/retrieval-tie audit findings.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import indep_core_pbp1b as I

PRIVATE = I.PRIVATE
PUBLIC = I.PUBLIC
STAGE = I.STAGE
RECEIPT = os.path.join(STAGE, "CMJ_PBP1B_IMPLEMENTATION_AUDIT_INDEPENDENT_RECEIPT.json")


class Diary:
    def __init__(self):
        self.checks = []
    def check(self, name, ok, detail):
        self.checks.append({"name": name, "passed": bool(ok), "detail": detail})
        print(("PASS " if ok else "FAIL ") + name + " :: " + str(detail)[:400], flush=True)
    @property
    def n_fail(self):
        return sum(1 for c in self.checks if not c["passed"])


def close(a, b, atol=1e-8, rtol=1e-6):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        aa = np.asarray(a, dtype=float); bb = np.asarray(b, dtype=float)
        return aa.shape == bb.shape and bool(np.all(np.abs(aa - bb) <= atol + rtol * np.abs(bb)))
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) == bool(b)
    return abs(float(a) - float(b)) <= atol + rtol * abs(float(b))


def load_json(p):
    return json.load(open(p, encoding="utf-8"))


def independent_counts_and_public():
    conds = I.CONDITION_M
    files = sorted(f for f in os.listdir(os.path.join(PRIVATE, "systems")) if f.endswith(".json"))
    expected = set(f"{c}_seed{s}_draw{d}.json" for c in conds for s in I.SEEDS for d in range(I.DRAWS))
    bad = []; cells = 0; arms = 0; dsa = 0; rests = 0; lams = 0
    for cond, ms in conds.items():
        for s in I.SEEDS:
            for d in range(I.DRAWS):
                doc = load_json(os.path.join(PRIVATE, "systems", f"{cond}_seed{s}_draw{d}.json"))
                if set(doc["results"].keys()) != set(map(str, ms)):
                    bad.append("mkeys")
                for m in ms:
                    rm = doc["results"][str(m)]; cells += 1
                    if set(rm.keys()) != set(I.METHODS):
                        bad.append("arms")
                    arms += len(rm)
                    for arm in I.METHODS:
                        if not set(I.METRICS).issubset(set(rm[arm].keys())):
                            bad.append("metrics")
                if cond in I.DSA_CONDITIONS:
                    for m in I.DSA_M:
                        con = doc["dsa_controls"][str(m)]
                        if set(con.keys()) != {"powered", "direct", "delay_block"}:
                            bad.append("dsa_tags")
                        for tag in ("powered", "direct", "delay_block"):
                            dsa += 1; rs = con[tag]["convergence"]["restarts"]; rests += len(rs)
                            if len(rs) != 6:
                                bad.append("restarts")
                if cond in I.LAMBDA_CONDITIONS:
                    for m in I.DSA_M:
                        lg = doc["lambda_grid"][str(m)]
                        if set(lg.keys()) != {"D", "E", "G"}:
                            bad.append("lambda_arms")
                        for arm in ("D", "E", "G"):
                            if set(lg[arm].keys()) != {f"{x:g}" for x in I.LAMBDA_VALUES}:
                                bad.append("lambda_keys")
                            lams += len(lg[arm])
    counts = {"files": len(files), "missing": len(expected - set(files)), "extra": len(set(files) - expected),
              "system_m_cells": cells, "method_fits": arms, "dsa_control_fits": dsa,
              "dsa_restarts": rests, "lambda_grid_entries": lams, "bad": bad[:10]}
    pub = load_json(os.path.join(PUBLIC, "PB_P1B_RESULTS.json"))
    pub_dsa = 0; pub_lam = 0; pub_bad = []
    for cond, ms in conds.items():
        for m in ms:
            rm = pub["conditions"][cond]["results"][str(m)]
            if cond in I.DSA_CONDITIONS and m in I.DSA_M:
                d = rm.get("dsa_controls", {})
                if set(d.keys()) == {"powered", "direct", "delay_block"}:
                    pub_dsa += len(d)
                    for tag, obj in d.items():
                        if obj.get("convergence_summary", {}).get("systems") != 100 or obj.get("convergence_summary", {}).get("restart_records_total") != 600:
                            pub_bad.append(f"{cond}:{m}:{tag}:counts")
                else:
                    pub_bad.append(f"{cond}:{m}:dsa")
            if cond in I.LAMBDA_CONDITIONS and m in I.DSA_M:
                lg = rm.get("lambda_grid", {})
                if set(lg.keys()) != {"D", "E", "G"}:
                    pub_bad.append(f"{cond}:{m}:lam")
                else:
                    for arm in ("D", "E", "G"):
                        pub_lam += len(lg[arm])
    # independent nested DSA tag mean check on one condition/m/tag
    d_all = []
    for s in I.SEEDS:
        for d in range(I.DRAWS):
            doc = load_json(os.path.join(PRIVATE, "systems", f"2_ar_mixture_primary_seed{s}_draw{d}.json"))
            d_all.append(doc["dsa_controls"]["4"])
    nested_ok = True
    for tag in ("powered", "direct", "delay_block"):
        vals = [x[tag]["metrics"]["recall_at_1"] for x in d_all]
        exp = pub["conditions"]["2_ar_mixture_primary"]["results"]["4"]["dsa_controls"][tag]["metrics_summaries"]["recall_at_1"]["mean"]
        if not close(float(np.mean(vals)), exp):
            nested_ok = False
    # DSA convergence_summary nested fields check
    conv_ok = True
    for tag in ("powered", "direct", "delay_block"):
        cs = pub["conditions"]["2_ar_mixture_primary"]["results"]["4"]["dsa_controls"][tag]["convergence_summary"]
        field_map = {"selected_steps": "steps", "selected_final_loss": "final_loss",
                     "selected_final_grad_inf": "final_grad_inf",
                     "selected_orthogonality_error": "orthogonality_error"}
        for ck, sk in field_map.items():
            vals = [x[tag]["convergence"]["selected"][sk] for x in d_all]
            if cs.get(ck) is None or not close(cs[ck]["mean"], float(np.mean(vals))):
                conv_ok = False
    # lambda nested mean check
    l_all = []
    for s in I.SEEDS:
        for d in range(I.DRAWS):
            doc = load_json(os.path.join(PRIVATE, "systems", f"2_ar_mixture_primary_seed{s}_draw{d}.json"))
            l_all.append(doc["lambda_grid"]["4"])
    lam_nested_ok = True
    for arm in ("D", "E", "G"):
        for lam in I.LAMBDA_VALUES:
            lk = f"{lam:g}"
            vals = [x[arm][lk]["recall_at_1"] for x in l_all]
            exp = pub["conditions"]["2_ar_mixture_primary"]["results"]["4"]["lambda_grid"][arm][lk]["recall_at_1"]["mean"]
            if not close(float(np.mean(vals)), exp):
                lam_nested_ok = False
    counts["public"] = {"dsa_tag_m_groups": pub_dsa, "lambda_entries": pub_lam,
                        "bad": pub_bad, "nested_dsa_mean_ok": nested_ok,
                        "nested_dsa_convergence_summary_ok": conv_ok,
                        "nested_lambda_mean_ok": lam_nested_ok}
    counts["passed"] = bool(
        counts["files"] == 1000 and counts["missing"] == 0 and counts["extra"] == 0
        and cells == 2600 and arms == 31200 and dsa == 2400 and rests == 14400 and lams == 6000
        and not bad and pub_dsa == 24 and pub_lam == 60 and not pub_bad and nested_ok and conv_ok and lam_nested_ok)
    return counts, pub


def independent_condition10(audit):
    r = 0.5; T = 128; delta = np.linspace(0.02, 0.45, 16)
    # independent direct ordered-pair average over all a!=b
    direct = np.zeros_like(delta)
    formula = np.zeros_like(delta)
    for k in range(1, T):
        lam = 0.5 * ((r + delta) ** k + (r - delta) ** k)
        formula += (T - k) * (2.0 * lam)
    formula /= T * (T - 1)
    for a in range(T):
        for b in range(T):
            if a == b:
                continue
            lam = 0.5 * ((r + delta) ** abs(a - b) + (r - delta) ** abs(a - b))
            direct += lam
    direct /= T * (T - 1)
    formula_err = float(np.max(np.abs(formula - direct)))
    # independent sample corrected J on condition10 seed42 draw0 m4 using indep core
    base = I.generate_system("10_ar_temporal_permutation", 42, 0)
    S = I.preprocess(base)
    delta_x = base["dx"]; delta_y = base["dy"]; L = S["L"]
    def pop_corr(mod, h):
        O = base["Ox"] if mod == 0 else base["Oy"]
        scale = S["sx"] if mod == 0 else S["sy"]
        d = delta_x if mod == 0 else delta_y
        b = np.zeros(L)
        for k in range(1, T):
            b += (T - k) * 2.0 * (0.5 * ((r + d[:L]) ** k + (r - d[:L]) ** k))
        b /= T * (T - 1)
        D = np.diag(1.0 / scale); Di = np.diag(scale)
        return (1.0 / (1.0 + base["sigma"] ** 2)) * (D @ O @ np.diag(b) @ O.T @ Di)
    ox = {h: pop_corr(0, h) for h in I.HORIZONS}
    oy = {h: pop_corr(1, h) for h in I.HORIZONS}
    Xa, Ya = S["anchors"][4]; Xc = Xa.T; Yc = Ya.T
    Wc = I.solve_linear(Xc, Yc, ox, oy, I.HORIZONS, 1.0, I.GAMMA)
    M = S["eval_x"] @ Wc.T
    Yn = S["eval_y"]
    Mn = M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)
    Ynorm = Yn / np.maximum(np.linalg.norm(Yn, axis=1, keepdims=True), 1e-12)
    Sim = Mn @ Ynorm.T; dg = np.diag(Sim)
    r1 = float(np.mean(1 + np.count_nonzero(Sim > dg[:, None], axis=1) == 1))
    shared = float(np.linalg.norm(S["xsig"] @ Wc.T - S["ysig"]) / (np.linalg.norm(S["ysig"]) + 1e-12))
    op_arm = float(sum(np.sum((oy[h] @ Wc - Wc @ ox[h]) ** 2) for h in I.HORIZONS) / len(I.HORIZONS))
    K0c = I.K0_matrix(Xc, Yc, ox, oy, I.HORIZONS, 1.0)
    rank_c = I.diag_matrix(K0c)["identification_rank"]
    audit_sample = audit["condition10_population_audit"]["sample_corrected_comparison_seed42_draw0_m4"]
    sample_ok = (close(r1, audit_sample["corrected_J_recall_at_1"])
                 and close(shared, audit_sample["corrected_J_shared_reconstruction_error"])
                 and close(op_arm, audit_sample["corrected_J_operator_commutator_residual_arm"])
                 and rank_c == audit_sample["corrected_J_identification_rank"])
    # frozen public condition10 zero-population check
    pub = load_json(os.path.join(PUBLIC, "PB_P1B_RESULTS.json"))
    c10 = pub["conditions"]["10_ar_temporal_permutation"]
    zero_all = all(abs(sm["operator_commutator_residual_population"]["mean"]) <= 1e-15
                   for rm in c10["results"].values()
                   for sm in rm["summaries"].values()
                   if sm.get("operator_commutator_residual_population") is not None)
    exp_rel = {f"{fam}_{mod}_h{h}_rel" for fam in ("G_direct", "E_powered", "H_shuffled_direct", "I_random_conjugated")
               for mod in ("x", "y") for h in I.HORIZONS}
    rel_present = sum(1 for k in exp_rel if k in c10["operator_estimation_errors_summary"]
                      and c10["operator_estimation_errors_summary"][k] is not None)
    rel_none = len(exp_rel) - rel_present
    return {
        "formula_max_abs_vs_distinct_ordered_pair_sum": formula_err,
        "formula_values": formula.tolist(),
        "corrected_J_independent_recall_at_1": r1,
        "corrected_J_independent_shared_error": shared,
        "corrected_J_independent_operator_arm_residual": op_arm,
        "corrected_J_independent_identification_rank": int(rank_c),
        "sample_matches_audit": bool(sample_ok),
        "frozen_public_condition10_popres_all_zero": bool(zero_all),
        "frozen_public_condition10_estimation_rel_none_count": int(rel_none),
        "passed": bool(formula_err <= 1e-9 and sample_ok and zero_all and rel_none == 32),
    }


def independent_sobi(audit):
    # independent exact synthetic with strongly nonidentity whitening
    rng = np.random.default_rng(7)
    L = 6; T = 256; n = 8; rho = np.array([0.1, 0.25, 0.4, 0.55, 0.7, 0.85])
    z = np.empty((n, T, L)); z[:, 0, :] = rng.standard_normal((n, L))
    for t in range(1, T):
        z[:, t, :] = rho[None, :] * z[:, t - 1, :] + np.sqrt(1 - rho ** 2)[None, :] * rng.standard_normal((n, L))
    Ax = rng.standard_normal((L, L)) @ np.diag(np.linspace(0.5, 2.0, L)) @ rng.standard_normal((L, L)).T
    Ay = rng.standard_normal((L, L)) @ np.diag(np.linspace(0.7, 1.8, L))
    Wtrue = Ay @ np.linalg.inv(Ax)
    X = z @ Ax.T; Y = z @ Ay.T
    za = rng.standard_normal((32, L)); Xa = za @ Ax.T; Ya = za @ Ay.T
    ze = rng.standard_normal((100, L)); xe = ze @ Ax.T; ye = ze @ Ay.T
    def prep(U):
        rows = U.reshape(-1, L); rows = rows - rows.mean(0, keepdims=True); N = rows.shape[0]
        C0 = rows.T @ rows / N
        vals, vecs = np.linalg.eigh(0.5 * (C0 + C0.T))
        vals = np.maximum(vals, 1e-12)
        P = vecs @ np.diag(1 / np.sqrt(vals)) @ vecs.T
        Pinv = vecs @ np.diag(np.sqrt(vals)) @ vecs.T
        Bs = []
        for h in I.HORIZONS:
            prev = U[:, :-h, :].reshape(-1, L); nxt = U[:, h:, :].reshape(-1, L)
            prev = prev - prev.mean(0, keepdims=True); nxt = nxt - nxt.mean(0, keepdims=True)
            Rh = nxt.T @ prev / prev.shape[0]; Sh = 0.5 * (Rh + Rh.T)
            Bs.append(P @ Sh @ P)
        V, sw, rel = I.jacobi_joint(Bs)
        sig = np.stack([np.diag(V.T @ B @ V) for B in Bs], axis=0)
        return P, Pinv, V, sig
    Px, Pinvx, Vx, Sx = prep(X); Py, Pinvy, Vy, Sy = prep(Y)
    cost = np.sum((Sx[:, :, None] - Sy[:, None, :]) ** 2, axis=0)
    ri, ci = linear_sum_assignment(cost)
    assign = {int(i): int(j) for i, j in zip(ri, ci)}
    Vy_m = np.column_stack([Vy[:, assign[i]] for i in range(L)])
    signs_old = np.where(np.sum((Vx.T @ Xa.T) * (Vy_m.T @ Ya.T), axis=1) >= 0, 1.0, -1.0)
    W_old = Vy_m @ np.diag(signs_old) @ Vx.T
    signs_new = np.where(np.sum((Vx.T @ Px @ Xa.T) * (Vy_m.T @ Py @ Ya.T), axis=1) >= 0, 1.0, -1.0)
    W_new = Pinvy @ Vy_m @ np.diag(signs_new) @ Vx.T @ Px
    diag_id_err = float(np.max(np.abs(Vy_m.T @ (Py @ (W_new @ xe.T)) - signs_new[:, None] * (Vx.T @ (Px @ xe.T)))))
    syn_ok = (float(np.max(np.abs(W_old - Wtrue))) > 1e-2
              and float(np.max(np.abs(W_new - Wtrue))) <= 1e-8
              and float(np.linalg.norm(xe @ W_new.T - ye) / np.linalg.norm(ye)) <= 1e-8
              and diag_id_err <= 1e-8)
    # independent replay of one profile condition8 m4 corrected recall/shared vs audit profile impact
    cond = "8_ar_private8"; seed = 20261226
    base = I.generate_system(cond, seed, 0); Ssp = I.preprocess(base)
    Xa2, Ya2 = Ssp["anchors"][4]
    L8 = Ssp["L"]
    def prep8(U):
        rows = U.reshape(-1, L8); rows = rows - rows.mean(0, keepdims=True); N = rows.shape[0]
        C0 = rows.T @ rows / N
        vals, vecs = np.linalg.eigh(0.5 * (C0 + C0.T)); vals = np.maximum(vals, 1e-12)
        P = vecs @ np.diag(1 / np.sqrt(vals)) @ vecs.T
        Pinv = vecs @ np.diag(np.sqrt(vals)) @ vecs.T
        Bs = []
        for h in I.HORIZONS:
            prev = U[:, :-h, :].reshape(-1, L8); nxt = U[:, h:, :].reshape(-1, L8)
            prev = prev - prev.mean(0, keepdims=True); nxt = nxt - nxt.mean(0, keepdims=True)
            Rh = nxt.T @ prev / prev.shape[0]; Sh = 0.5 * (Rh + Rh.T)
            Bs.append(P @ Sh @ P)
        V, sw, rel = I.jacobi_joint(Bs)
        sig = np.stack([np.diag(V.T @ B @ V) for B in Bs], axis=0)
        return P, Pinv, V, sig
    Px8, Pinvx8, Vx8, Sx8 = prep8(Ssp["ux"]); Py8, Pinvy8, Vy8, Sy8 = prep8(Ssp["uy"])
    cost8 = np.sum((Sx8[:, :, None] - Sy8[:, None, :]) ** 2, axis=0)
    ri8, ci8 = linear_sum_assignment(cost8)
    assign8 = {int(i): int(j) for i, j in zip(ri8, ci8)}
    Vy_m8 = np.column_stack([Vy8[:, assign8[i]] for i in range(L8)])
    signs8 = np.where(np.sum((Vx8.T @ Px8 @ Xa2.T) * (Vy_m8.T @ Py8 @ Ya2.T), axis=1) >= 0, 1.0, -1.0)
    W8 = Pinvy8 @ Vy_m8 @ np.diag(signs8) @ Vx8.T @ Px8
    M8 = Ssp["eval_x"] @ W8.T
    Yn8 = Ssp["eval_y"]
    Mn8 = M8 / np.maximum(np.linalg.norm(M8, axis=1, keepdims=True), 1e-12)
    Ynorm8 = Yn8 / np.maximum(np.linalg.norm(Yn8, axis=1, keepdims=True), 1e-12)
    Sim8 = Mn8 @ Ynorm8.T; dg8 = np.diag(Sim8)
    r1_8 = float(np.mean(1 + np.count_nonzero(Sim8 > dg8[:, None], axis=1) == 1))
    sh8 = float(np.linalg.norm(Ssp["xsig"] @ W8.T - Ssp["ysig"]) / (np.linalg.norm(Ssp["ysig"]) + 1e-12))
    prof = audit["sobi_audit"]["profile_seed_impact"]["per_condition"][cond]["m"]["4"]
    prof_ok = close(r1_8, prof["corrected_recall_at_1"]) and close(sh8, prof["corrected_shared_err"])
    return {"synthetic_frozen_error": float(np.max(np.abs(W_old - Wtrue))),
            "synthetic_corrected_error": float(np.max(np.abs(W_new - Wtrue))),
            "synthetic_corrected_eval_rel": float(np.linalg.norm(xe @ W_new.T - ye) / np.linalg.norm(ye)),
            "synthetic_diagonal_identity_error": diag_id_err,
            "synthetic_passed": bool(syn_ok),
            "profile_cond8_m4_corrected_recall_at_1": r1_8,
            "profile_cond8_m4_corrected_shared_error": sh8,
            "profile_replay_matches_audit": bool(prof_ok),
            "passed": bool(syn_ok and prof_ok)}


def independent_dsa_delay(audit):
    conds = I.CONDITION_M
    bad = []; det_sel = collections.Counter(); init_sel = collections.Counter(); sel_reason = collections.Counter()
    rst_reason = collections.Counter(); steps = collections.Counter(); ties = 0; grads = []; branch_ok = True
    branch = collections.Counter()
    for cond in I.DSA_CONDITIONS:
        for s in I.SEEDS:
            for d in range(I.DRAWS):
                doc = load_json(os.path.join(PRIVATE, "systems", f"{cond}_seed{s}_draw{d}.json"))
                for m in I.DSA_M:
                    for tag in ("powered", "direct", "delay_block"):
                        con = doc["dsa_controls"][str(m)][tag]["convergence"]
                        rs = con["restarts"]; sel = con["selected"]
                        if len(rs) != 6 or con["det_plus_explored"] != 3 or con["det_minus_explored"] != 3:
                            bad.append("branches")
                        if abs(abs(sel["det"]) - 1) > 1e-8 or sel["orthogonality_error"] > 1e-10:
                            bad.append("detorth")
                        vals = [float(r["final_loss"]) for r in rs]; mn = min(vals)
                        if abs(float(sel["final_loss"]) - mn) > 1e-12:
                            bad.append("notmin")
                        first = min(i for i, v in enumerate(vals) if v == mn)
                        if abs(vals[first] - float(sel["final_loss"])) > 1e-12:
                            bad.append("tie")
                        ties += sum(1 for v in vals if abs(v - mn) <= 1e-15) - 1
                        det_sel[(tag, int(sel["det_sign"]), bool(sel["det"] > 0))] += 1
                        init_sel[(tag, int(sel["init_idx"]))] += 1
                        sel_reason[sel["stopped_reason"]] += 1
                        steps[int(sel["steps"])] += 1
                        grads.append(float(sel["final_grad_inf"]))
                        for i, r in enumerate(rs):
                            rst_reason[r["stopped_reason"]] += 1
                            br = 1 if i < 3 else -1
                            branch[(tag, br, bool(r["det"] > 0))] += 1
                            if r["det_sign"] != br or abs(abs(r["det"]) - 1) > 1e-8 or r["orthogonality_error"] > 1e-10:
                                bad.append("restart")
    for tag in ("powered", "direct", "delay_block"):
        for br in (1, -1):
            if branch[(tag, br, True)] + branch[(tag, br, False)] != 2400:
                branch_ok = False
    # independent delay matrix synthetic exact test
    rng = np.random.default_rng(0); L = 4; n = 40000
    A = np.array([[0.8, 0.1, 0, 0], [0, 0.7, 0.1, 0], [0, 0, -0.6, 0], [0, 0, 0.1, 0.5]])
    Dtrue = np.zeros((2 * L, 2 * L)); Dtrue[:L, :L] = A; Dtrue[L:, :L] = np.eye(L)
    prev = rng.standard_normal((n, 2 * L)); nxt = prev @ Dtrue.T
    Dfit = np.linalg.lstsq(prev, nxt, rcond=None)[0].T
    derr = max(float(np.max(np.abs(np.linalg.matrix_power(Dfit, h)[:L, :L] - np.linalg.matrix_power(A, h))))
               for h in I.HORIZONS)
    au = audit["dsa_and_delay_audit"]
    # independent Cayley analytic gradient vs finite diff
    rng2 = np.random.default_rng(123); Lc = 8; m = 4
    X = rng2.standard_normal((Lc, m)); Y = rng2.standard_normal((Lc, m))
    Ax = rng2.standard_normal((Lc, Lc)) * 0.08; Ay = rng2.standard_normal((Lc, Lc)) * 0.08
    ox = {h: np.linalg.matrix_power(Ax, h) for h in I.HORIZONS}
    oy = {h: np.linalg.matrix_power(Ay, h) for h in I.HORIZONS}
    P0 = rng2.standard_normal((Lc, Lc)) * 0.1
    Bb = np.eye(Lc); Bb[0, 0] = -1.0
    def forward(Pv):
        K = Pv - Pv.T; Ainv = np.eye(Lc) + K
        Cm = np.linalg.solve(Ainv, np.eye(Lc) - K)
        Q = Bb @ Cm
        la = Q @ X - Y
        loss = float(np.sum(la * la) / m)
        GQ = (2.0 / m) * (la @ X.T)
        for h in I.HORIZONS:
            Dd = oy[h] @ Q - Q @ ox[h]
            loss += float(np.sum(Dd * Dd) / len(I.HORIZONS))
            GQ += (2.0 / len(I.HORIZONS)) * (oy[h].T @ Dd - Dd @ ox[h].T)
        return loss, GQ, Ainv
    def gradP(Pv):
        loss, GQ, Ainv = forward(Pv)
        # dQ = -2 B A^{-1} dK A^{-1}; dK=dP-dP^T
        Ainv_np = np.linalg.inv(Ainv)
        R = Ainv_np @ GQ.T @ Bb @ Ainv_np
        S = -2.0 * R.T
        return loss, S - S.T
    loss0, Gp = gradP(P0); eps = 1e-6; Gfd = np.zeros_like(P0)
    for i in range(Lc):
        for j in range(Lc):
            Pp = P0.copy(); Pm = P0.copy(); Pp[i, j] += eps; Pm[i, j] -= eps
            Gfd[i, j] = (forward(Pp)[0] - forward(Pm)[0]) / (2 * eps)
    grad_rel = float(np.linalg.norm(Gp - Gfd) / max(np.linalg.norm(Gp), 1e-12))
    passed = (len(bad) == 0 and branch_ok and derr <= 1e-8 and grad_rel <= 1e-5
              and int(sum(sel_reason.values())) == 2400)
    return {"records_checked": 2400, "restart_records_checked": 14400, "bad_count": len(bad),
            "branch_coverage_exact": bool(branch_ok), "selected_reasons": dict(sel_reason),
            "restart_reasons": dict(rst_reason), "selected_steps_counts": {str(k): int(v) for k, v in sorted(steps.items())},
            "selected_det_counts": {f"{t}|{d}|{p}": int(v) for (t, d, p), v in det_sel.items()},
            "selected_init_counts": {f"{t}|{i}": int(v) for (t, i), v in init_sel.items()},
            "restart_tie_cases": int(ties),
            "selected_grad_min": float(min(grads)), "selected_grad_median": float(np.median(grads)),
            "selected_grad_max": float(max(grads)),
            "delay_matrix_exact_max_err": derr,
            "cayley_grad_relative_error": grad_rel,
            "matches_audit_grad_rel": close(grad_rel, au["analytic_grad_relative_error_vs_finite_diff"]),
            "passed": bool(passed)}


def independent_degeneracy_tiezero(audit):
    conds = I.CONDITION_M
    nan_inf = 0; rows = 0; singular = 0; rank_counter = collections.Counter()
    spectral_ties = 0; sobi_hit100 = collections.Counter(); sobi_orthmax = 0.0
    for cond, ms in conds.items():
        for s in I.SEEDS:
            for d in range(I.DRAWS):
                doc = load_json(os.path.join(PRIVATE, "systems", f"{cond}_seed{s}_draw{d}.json"))
                for m in ms:
                    rm = doc["results"][str(m)]
                    for arm in I.METHODS:
                        md = rm[arm]; rows += 1
                        for v in md.values():
                            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                                nan_inf += 1
                        if md.get("is_singular"): singular += 1
                        rank_counter[(int(md["identification_rank"]), int(md["identification_nullity"]))] += 1
                        if arm == "K" and md.get("spectral_tie"): spectral_ties += 1
                        if arm == "L":
                            sw = int(md.get("sobi_jacobi_sweeps", 0))
                            if sw >= 100: sobi_hit100[cond] += 1
                            sobi_orthmax = max(sobi_orthmax, float(md.get("sobi_orthogonality_error", 0)))
    # Independently aggregate tiezero private audit files
    tz_dir = os.path.join(PRIVATE, "audit", "tiezero")
    files = sorted(f for f in os.listdir(tz_dir) if f.endswith(".json"))
    zero = near8 = near6 = nan_pred = nan_sim = tie_rows = tie_pairs = neg_margin = zero_margin = 0
    min_norm = 1e99; min_margin = 1e99; max_rec_diff = 0.0
    for f in files:
        d = load_json(os.path.join(tz_dir, f))
        max_rec_diff = max(max_rec_diff, float(d.get("max_recall_recompute_diff", 0)))
        for m, arms in d["results"].items():
            for arm, st in arms.items():
                zero += int(st["zero_norm_rows_le_1e-12"]); near8 += int(st["near_zero_rows_le_1e-8"])
                near6 += int(st["near_zero_rows_le_1e-6"]); nan_pred += int(st["nan_or_inf_prediction_entries"])
                nan_sim += int(st["nan_or_inf_similarity_entries"]); tie_rows += int(st["exact_diag_tie_rows"])
                tie_pairs += int(st["exact_diag_tie_pairs"]); neg_margin += int(st["n_negative_margin"])
                zero_margin += int(st["n_zero_margin"]); min_norm = min(min_norm, float(st["min_prediction_norm"]))
                min_margin = min(min_margin, float(st["min_top_margin"]))
    # Independent representative method check: condition1 seed42 draw0 m4 arm G prediction norm/tie
    base = I.generate_system("1_pb_p1_primary", 42, 0); S = I.preprocess(base)
    Xa, Ya = S["anchors"][4]; Xc = Xa.T; Yc = Ya.T
    W = I.solve_linear(Xc, Yc, S["ops_G_x"], S["ops_G_y"], I.HORIZONS, 1.0, I.GAMMA)
    M = S["eval_x"] @ W.T
    norms = np.linalg.norm(M, axis=1)
    Mn = M / np.maximum(norms[:, None], 1e-12)
    Yn = S["eval_y"] / np.maximum(np.linalg.norm(S["eval_y"], axis=1, keepdims=True), 1e-12)
    Sim = Mn @ Yn.T; dg = np.diag(Sim)
    tr = int(np.count_nonzero(np.any((Sim == dg[:, None]) & ~np.eye(len(dg), dtype=bool), axis=1)))
    audit_tz_file = os.path.join(tz_dir, "1_pb_p1_primary_seed42_draw0.json")
    tz_match = False
    if os.path.isfile(audit_tz_file):
        tzd = load_json(audit_tz_file)["results"]["4"]["G"]
        tz_match = (close(float(norms.min()), tzd["min_prediction_norm"])
                    and int(tr) == int(tzd["exact_diag_tie_rows"]))
    # Compare public audit results tiezero summary
    au_tz = audit["tiezero_audit"]; au_dg = audit["degeneracy_nan_audit"]
    summary_match = (int(au_tz["zero_norm_rows_le_1e-12"]) == zero
                     and int(au_tz["nan_or_inf_prediction_entries"]) == nan_pred
                     and int(au_tz["exact_diag_tie_rows"]) == tie_rows
                     and int(au_dg["nan_inf_count"]) == nan_inf
                     and int(au_dg["singular_rows"]) == singular)
    passed = (len(files) == 1000 and zero == 0 and near8 == 0 and near6 == 0 and nan_pred == 0
              and nan_sim == 0 and tie_rows == 0 and tie_pairs == 0
              and zero_margin == 0 and max_rec_diff <= 1e-8 and tz_match and summary_match
              and nan_inf == 0 and spectral_ties == 0)
    return {"tiezero_files": len(files), "zero_norm_rows": int(zero), "near_zero_le1e8": int(near8),
            "near_zero_le1e6": int(near6), "nan_pred": int(nan_pred), "nan_sim": int(nan_sim),
            "exact_diag_tie_rows": int(tie_rows), "exact_diag_tie_pairs": int(tie_pairs),
            "negative_margins": int(neg_margin), "zero_margins": int(zero_margin),
            "min_prediction_norm": float(min_norm), "min_top_margin": float(min_margin),
            "max_recall_recompute_diff": float(max_rec_diff),
            "representative_G_norm_tie_match": bool(tz_match),
            "summary_matches_audit": bool(summary_match),
            "degeneracy_rows_checked": rows, "degeneracy_nan_inf": nan_inf,
            "degeneracy_singular_rows": singular, "spectral_ties": spectral_ties,
            "sobi_hit100_count": int(sum(sobi_hit100.values())),
            "sobi_orthogonality_error_max": float(sobi_orthmax),
            "passed": bool(passed)}


def main():
    t0 = time.time(); diary = Diary()
    protocol_sha = I.sha256_file(I.PROTOCOL_PATH)
    proto = load_json(I.PROTOCOL_PATH)
    diary.check("protocol_frozen_hash", protocol_sha == I.PROTOCOL_SHA and proto.get("status") == "FROZEN_BEFORE_SCORING",
                {"sha256": protocol_sha})
    audit = load_json(os.path.join(STAGE, "CMJ_PBP1B_IMPLEMENTATION_AUDIT_RESULTS.json"))
    counts, pub = independent_counts_and_public()
    diary.check("independent_counts_and_nested_consumers", counts["passed"], counts)
    c10 = independent_condition10(audit)
    diary.check("independent_condition10_population_erratum", c10["passed"], c10)
    sobi = independent_sobi(audit)
    diary.check("independent_sobi_whitening_defect_and_correction", sobi["passed"], sobi)
    dsa = independent_dsa_delay(audit)
    diary.check("independent_dsa_determinant_restart_delay", dsa["passed"], dsa)
    degen = independent_degeneracy_tiezero(audit)
    diary.check("independent_degeneracy_tiezero_audit", degen["passed"], degen)
    # Verify public audit results status fields and preserved frozen files note
    pub_ok = (audit.get("frozen_outputs_preserved") is True
              and audit["all_findings"].get("material_scoring_defects_confirmed") is True)
    diary.check("audit_results_findings_consistent", pub_ok,
                {"frozen_outputs_preserved": audit.get("frozen_outputs_preserved"),
                 "affected_arms": audit.get("all_findings", {}).get("affected_arms")})
    status = "VERIFIED" if diary.n_fail == 0 else "FAILED"
    receipt = {
        "schema": "cmj-pbp1b-implementation-audit-independent-receipt-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": I.PROTOCOL_SHA,
        "status": status,
        "checks_total": len(diary.checks),
        "checks_passed": sum(1 for c in diary.checks if c["passed"]),
        "checks_failed": diary.n_fail,
        "elapsed_seconds": float(time.time() - t0),
        "verifier": "acmmm/paper_b/pbp1b/indep_audit_pbp1b.py",
        "no_production_imports": True,
        "tolerances": {"default_atol": 1e-8, "default_rtol": 1e-6},
        "checks": diary.checks,
        "failure_details": [c for c in diary.checks if not c["passed"]],
        "material_scoring_defects_confirmed": True,
        "preserved_frozen_outputs": True,
    }
    for path in (RECEIPT, os.path.join(PRIVATE, "audit", "CMJ_PBP1B_IMPLEMENTATION_AUDIT_INDEPENDENT_RECEIPT.json")):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(receipt, f, indent=2); f.write("\n")
    print(json.dumps({"status": status, "checks_passed": receipt["checks_passed"],
                      "checks_failed": receipt["checks_failed"], "elapsed_seconds": receipt["elapsed_seconds"]}, indent=2))
    if diary.n_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
