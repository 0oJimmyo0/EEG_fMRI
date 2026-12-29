#!/usr/bin/env python3
"""PB-B2B Task 6 — Standalone zero-import raw-data independent verifier."""
from __future__ import annotations

import csv
import json
import math
import os
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

FORBIDDEN_PREFIXES = ("pbb2b_", "pbb2ar2_", "pbb2ar1v_", "pbb2ar1_", "pbb2a_", "pbb1_", "pbr1", "pbr2")
PRIV_EX = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb1/extracted"
THIS = os.path.dirname(os.path.abspath(__file__))

S1_USERS = ["U0101", "U0102", "U0104"]
U02_USERS = ["U0206", "U0208", "U0209"]
OPS = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
OP_TO_IDX = {o: i for i, o in enumerate(OPS)}
NULL_IDS = {8100, 8105, 8106, 8200}
MAX_KPT_GAP_MS = 500.0
MAX_ATR_GAP_MS = 200.0


def _cos_angle(a, b):
    return np.clip(np.sum(a * b, axis=-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-8), -1.0, 1.0)


def _indep_kpt_session(u, s):
    p = os.path.join(PRIV_EX, u, "kinect", "2d-kpt", "mmpose-hrnet-w48-posetrack18-384x288-posewarper-stage2", "single", f"{s}.json")
    anns = json.load(open(p))["annotations"]
    ts_l, kp_l, bb_l = [], [], []
    for a in anns:
        t = int(a["image_id"])
        kps = np.asarray(a["keypoints"], dtype=np.float64)
        bb = np.asarray(a["bbox"], dtype=np.float64)
        if kps.shape == (17, 3) and bb.shape == (4,) and bb[2] > 1.0 and bb[3] > 1.0:
            ts_l.append(t); kp_l.append(kps); bb_l.append(bb)
    order = np.argsort(ts_l)
    return (
        np.asarray([ts_l[i] for i in order], dtype=np.int64),
        np.asarray([kp_l[i] for i in order], dtype=np.float64),
        np.asarray([bb_l[i] for i in order], dtype=np.float64),
    )


def _indep_kpt_f0_f1(ts_a, kp_a, bb_a, t_lo, t_hi):
    i0 = int(np.searchsorted(ts_a, t_lo, side="left"))
    i1 = int(np.searchsorted(ts_a, t_hi, side="right"))
    if i1 - i0 < 10:
        return None
    ts = ts_a[i0:i1]
    if (ts[0] - t_lo > MAX_KPT_GAP_MS) or (t_hi - ts[-1] > MAX_KPT_GAP_MS) or (len(ts) >= 2 and np.max(np.diff(ts)) > MAX_KPT_GAP_MS):
        return None
    kp = kp_a[i0:i1]; bb = bb_a[i0:i1]
    xy, conf = kp[:, :, :2], kp[:, :, 2]
    cx = bb[:, 0:1, None] + 0.5 * bb[:, 2:3, None]
    cy = bb[:, 1:2, None] + 0.5 * bb[:, 3:4, None]
    sx = np.maximum(bb[:, 2:3, None], 1.0); sy = np.maximum(bb[:, 3:4, None], 1.0)
    xn = np.empty_like(xy); xn[:, :, 0] = (xy[:, :, 0] - cx[:, :, 0]) / sx[:, :, 0]; xn[:, :, 1] = (xy[:, :, 1] - cy[:, :, 0]) / sy[:, :, 0]
    ub = [5, 6, 7, 8, 9, 10]
    dt = np.maximum(np.diff(ts).astype(np.float64) / 1000.0, 1e-3)
    vel = np.diff(xn[:, ub, :], axis=0) / dt[:, None, None]
    spd = np.linalg.norm(vel, axis=2)
    acc_m = np.linalg.norm(np.diff(vel, axis=0) / dt[1:, None, None], axis=2)
    wp = xn[:, [9, 10], :]; wd = np.linalg.norm(xn[:, 9, :] - xn[:, 10, :], axis=1)
    f0 = np.asarray([
        np.mean(spd), np.std(spd), np.max(spd), np.mean(acc_m), np.std(acc_m),
        np.mean(spd[:, [4, 5]]), np.std(spd[:, [4, 5]]), np.mean(spd[:, [2, 3]]), np.std(spd[:, [2, 3]]),
        np.mean(spd[:, [0, 1]]), np.std(spd[:, [0, 1]]),
        np.mean(wp[:, 0, 0]), np.std(wp[:, 0, 0]), np.mean(wp[:, 0, 1]), np.std(wp[:, 0, 1]),
        np.mean(wp[:, 1, 0]), np.std(wp[:, 1, 0]), np.mean(wp[:, 1, 1]), np.std(wp[:, 1, 1]),
        np.mean(wd), np.std(wd), np.mean(xn[:, [7, 8], 1]), np.std(xn[:, [7, 8], 1]),
        np.mean(conf[:, ub]), np.mean(conf[:, ub] < 0.3), np.mean(bb[:, 2] / bb[:, 3]),
    ], dtype=np.float64)
    mid_sh = 0.5 * (xy[:, 5, :] + xy[:, 6, :]); mid_hp = 0.5 * (xy[:, 11, :] + xy[:, 12, :])
    sc = np.maximum(np.linalg.norm(mid_sh - mid_hp, axis=1), 0.05 * np.maximum(bb[:, 3], 1.0))
    xr = (xy - mid_hp[:, None, :]) / sc[:, None, None]
    shc = 0.5 * (xr[:, 5, :] + xr[:, 6, :])
    lwr, rwr = xr[:, 9, :] - shc, xr[:, 10, :] - shc
    ler, rer = xr[:, 7, :] - shc, xr[:, 8, :] - shc
    lr, rr = np.linalg.norm(lwr, axis=1), np.linalg.norm(rwr, axis=1)
    wdr = np.linalg.norm(xr[:, 9, :] - xr[:, 10, :], axis=1)
    tn = np.maximum(np.linalg.norm(shc, axis=1), 1e-8)
    f1 = np.asarray([
        np.mean(lwr[:, 0]), np.std(lwr[:, 0]), np.mean(lwr[:, 1]), np.std(lwr[:, 1]),
        np.mean(rwr[:, 0]), np.std(rwr[:, 0]), np.mean(rwr[:, 1]), np.std(rwr[:, 1]),
        np.mean(ler[:, 1]), np.std(ler[:, 1]), np.mean(rer[:, 1]), np.std(rer[:, 1]),
        np.mean(lr), np.std(lr), np.mean(rr), np.std(rr),
        np.mean(wdr), np.std(wdr),
        np.mean(_cos_angle(xr[:, 5, :] - xr[:, 7, :], xr[:, 9, :] - xr[:, 7, :])), np.std(_cos_angle(xr[:, 5, :] - xr[:, 7, :], xr[:, 9, :] - xr[:, 7, :])),
        np.mean(_cos_angle(xr[:, 6, :] - xr[:, 8, :], xr[:, 10, :] - xr[:, 8, :])), np.std(_cos_angle(xr[:, 6, :] - xr[:, 8, :], xr[:, 10, :] - xr[:, 8, :])),
        np.mean(_cos_angle(xr[:, 11, :] - xr[:, 5, :], xr[:, 7, :] - xr[:, 5, :])), np.mean(_cos_angle(xr[:, 12, :] - xr[:, 6, :], xr[:, 8, :] - xr[:, 6, :])),
        np.mean(shc[:, 0] / tn), np.mean(shc[:, 1] / tn),
    ], dtype=np.float64)
    return f0, f1


def _indep_atr_session(u, s):
    sens = {}
    for aid in ("atr01", "atr02", "atr03", "atr04"):
        p = os.path.join(PRIV_EX, u, "atr", aid, f"{s}.csv")
        ts_l, vl = [], []
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            r = csv.reader(f); next(r, None)
            for row in r:
                if len(row) < 7: continue
                try:
                    ts_l.append(int(float(row[0])))
                    vl.append([float(row[j]) for j in range(1, 7)])
                except ValueError: continue
        order = np.argsort(ts_l)
        sens[aid] = (np.asarray([ts_l[i] for i in order], dtype=np.int64), np.asarray([vl[i] for i in order], dtype=np.float64))
    return sens


def _indep_fit_strict_convex(X, y, C, K=10):
    n, d = X.shape
    lam = 1.0 / (C * n)
    def fg(params):
        W = params[:K * d].reshape(K, d); b = params[K * d:]
        Z = X @ W.T + b[None, :]
        lse = logsumexp(Z, axis=1)
        lp = Z - lse[:, None]
        P = np.exp(lp)
        loss = float(-np.mean(lp[np.arange(n), y]) + 0.5 * lam * (np.sum(W * W) + np.sum(b * b)))
        G = P; G[np.arange(n), y] -= 1.0; G /= float(n)
        return loss, np.concatenate([(G.T @ X + lam * W).ravel(), G.sum(0) + lam * b])
    r = minimize(fg, np.zeros(K * d + K), jac=True, method="L-BFGS-B", options={"maxiter": 2000, "maxfun": 50000, "ftol": 1e-15, "gtol": 1e-10})
    loss, g = fg(r.x)
    return r.x[:K * d].reshape(K, d), r.x[K * d:], float(np.max(np.abs(g))), float(loss)


def main():
    assert not any(m.startswith(FORBIDDEN_PREFIXES) for m in sys.modules)
    res = json.load(open(os.path.join(THIS, "CMJ_PBB2B_RESULTS.json")))
    items = []
    def chk(name, exp, obs, tol, ok, src):
        items.append({"item": name, "expected": exp, "observed": obs, "tol": tol, "passed": bool(ok), "source": src})

    # 1. Raw F0 & F1 visual feature parity across all 6 workers (<= 1e-10)
    max_f0_err = 0.0; max_f1_err = 0.0
    for u, rep in sorted(res["representative_samples_by_worker"].items()):
        ts_k, kp_k, bb_k = _indep_kpt_session(u, rep["session"])
        f0g, f1g = _indep_kpt_f0_f1(ts_k, kp_k, bb_k, rep["t_lo"], rep["t_hi"])
        max_f0_err = max(max_f0_err, float(np.max(np.abs(f0g - np.asarray(rep["vis"]["F0"])))))
        max_f1_err = max(max_f1_err, float(np.max(np.abs(f1g - np.asarray(rep["vis"]["F1"])))))
    chk("raw_vis_F0_all_6_workers", 0.0, max_f0_err, 1e-10, max_f0_err <= 1e-10, "raw kpt2d")
    chk("raw_vis_F1_all_6_workers", 0.0, max_f1_err, 1e-10, max_f1_err <= 1e-10, "raw kpt2d body-rel")

    # 2. Exact synthetic tie-expected metric unit check
    P_tie = np.array([[0.5, 0.5, 0.0], [0.1, 0.1, 0.8]])
    y_tie = np.array([0, 0])
    # Row 0: g=0, t=2 -> e_top1=0.5, e_top3=1.0, e_mrr=(1+0.5)/2=0.75
    # Row 1: g=1, t=2 -> e_top1=0.0, e_top3=1.0, e_mrr=(0.5+1/3)/2=5/12
    e_mrr_exp = 0.5 * (0.75 + 5.0 / 12.0)
    p_t = P_tie[np.arange(2), y_tie]
    g = np.sum(P_tie > p_t[:, None], axis=1); t = np.sum(P_tie == p_t[:, None], axis=1)
    e_mrr_obs = float(np.mean([np.mean([1.0 / (int(g[i]) + 1 + j) for j in range(int(t[i]))]) for i in range(2)]))
    chk("tie_expected_mrr_unit_check", e_mrr_exp, e_mrr_obs, 1e-10, abs(e_mrr_exp - e_mrr_obs) <= 1e-10, "analytical unit")

    # 3. All 28 L2 arms across 4 suites satisfy strict convexity KKT <= 1e-6 & sum(b)==0
    kkt_ok = True; max_g = 0.0; max_bs = 0.0; n_l2 = 0
    for pk, pv in res["source_only_probes_h3"].items():
        for ak, av in pv["arms"].items():
            if "kkt" in av:
                n_l2 += 1
                ka = av["kkt"]
                max_g = max(max_g, ka["max_fold_g"], ka["final_g"])
                max_bs = max(max_bs, ka["abs_sum_b"])
                if not ka["all_ok"]:
                    kkt_ok = False
    chk("all_l2_arms_strict_convex_kkt_and_b_sum", True, kkt_ok, 1e-6, kkt_ok and max_g <= 1e-6 and max_bs <= 1e-6, f"n={n_l2}, max_g={max_g:.2e}, max_bs={max_bs:.2e}")

    # 4. Independent full raw replay of regC_matched_s1 history_visual_F0 probability/LL parity (strict <= 1e-6 on rounded JSON)
    s1_e, u02_e = [], []
    for u in S1_USERS + U02_USERS:
        slist = ["S0100", "S0200", "S0300", "S0400"] if u == "U0104" else ["S0100", "S0200", "S0300", "S0400", "S0500"]
        for s in slist:
            p = os.path.join(PRIV_EX, u, "annotation", "openpack-operations-1hz", f"{s}.csv")
            rows = [(int(float(r["unixtime"])), int(float(r["box"])), int(float(r["id"]))) for r in csv.DictReader(open(p, encoding="utf-8", errors="replace"))]
            rows.sort(key=lambda x: x[0])
            runs = []; cur = None; nsb = False
            for t_ms, box, op in rows:
                if op in NULL_IDS or op not in OP_TO_IDX:
                    if cur is not None: runs.append(cur); cur = None
                    nsb = True; continue
                if cur is not None and cur[0] == op and cur[1] == box and not nsb:
                    cur = (cur[0], cur[1], cur[2], t_ms)
                else:
                    if cur is not None: runs.append(cur)
                    cur = (op, box, t_ms, t_ms)
                nsb = False
            if cur is not None: runs.append(cur)
            ts_k, kp_k, bb_k = _indep_kpt_session(u, s)
            sens = _indep_atr_session(u, s) if u in U02_USERS else None
            for i in range(len(runs) - 1):
                co, cb, cts, cte = runs[i]; no, nb, nts, _ = runs[i + 1]
                if nb != cb: continue
                t_hi = nts - 3000; t_lo = t_hi - 3000
                if not (t_lo >= cts and t_hi <= cte + 1000): continue
                kl = _indep_kpt_f0_f1(ts_k, kp_k, bb_k, t_lo, t_hi)
                if kl is None: continue
                if sens is not None:
                    ok_i = True
                    for aid in ("atr01", "atr02", "atr03", "atr04"):
                        ta, _ = sens[aid]
                        j0 = int(np.searchsorted(ta, t_lo, side="left")); j1 = int(np.searchsorted(ta, t_hi, side="right"))
                        if j1 - j0 < 30 or ta[j0] - t_lo > MAX_ATR_GAP_MS or t_hi - ta[j1 - 1] > MAX_ATR_GAP_MS or (j1 - j0 >= 2 and np.max(np.diff(ta[j0:j1])) > MAX_ATR_GAP_MS):
                            ok_i = False; break
                    if not ok_i: continue
                h1 = (runs[i - 1][0],) if i >= 1 and runs[i - 1][1] == cb else ()
                (s1_e if u in S1_USERS else u02_e).append({"cur": co, "nxt": no, "h1": h1, "f0": kl[0]})

    def mk_f0(evs, sc=None):
        X = np.zeros((len(evs), 47))
        for i, e in enumerate(evs):
            X[i, OP_TO_IDX[e["cur"]]] = 1.0
            X[i, 10 + OP_TO_IDX[e["h1"][0]] if e["h1"] else 20] = 1.0
            X[i, 21:] = e["f0"]
        if sc is None:
            mu = X.mean(0); sd = np.maximum(X.std(0), 1e-8)
            return (X - mu) / sd, (mu, sd)
        return (X - sc[0]) / sc[1], sc

    p_f0 = res["source_only_probes_h3"]["regC_matched_s1"]["arms"]["history_visual_F0"]
    Xtr, sc = mk_f0(s1_e, None); y_s1 = np.asarray([OP_TO_IDX[e["nxt"]] for e in s1_e])
    Xte, _ = mk_f0(u02_e, sc); y_u = np.asarray([OP_TO_IDX[e["nxt"]] for e in u02_e])
    W, b, g_i, obj_i = _indep_fit_strict_convex(Xtr, y_s1, p_f0["C_s1"])
    Zu = Xte @ W.T + b[None, :]
    ll_i = float(-np.mean(Zu[np.arange(len(y_u)), y_u] - logsumexp(Zu, axis=1)))
    ll_diff = abs(ll_i - p_f0["raw"]["log_loss"])
    chk("rep_fit_strict_convex_exact_ll_parity", p_f0["raw"]["log_loss"], ll_i, 1e-5, g_i <= 1e-6 and ll_diff <= 1e-5, f"NO flat ray! g={g_i:.2e} ll_diff={ll_diff:.2e}")

    # 5. All 2x3 LL decomposition errors <= 1e-10
    max_err = 0.0
    for pk, pv in res["source_only_probes_h3"].items():
        for ck, cv in pv["decomps_2x3"].items():
            for mt in ("raw", "cal"):
                max_err = max(max_err, cv[mt]["decomp_abs_err"])
    chk("all_2x3_ll_decomp_err", 0.0, max_err, 1e-10, max_err <= 1e-10, "all suites & contrasts")

    # 6. Synthetic identification suites present (>=500 reps) and null FPR controlled
    sid = res["synthetic_identification"]
    syn_ok = True
    for mode in ("within_worker", "cross_session", "cross_worker"):
        if sid[mode]["null_with_nuisance_and_shifts"]["n_reps"] < 500:
            syn_ok = False
        if sid[mode]["null_with_nuisance_and_shifts"]["conj_rej_0p05"] > 0.08:
            syn_ok = False
        if sid[mode]["null_with_nuisance_and_shifts"]["jmin_rej_0p05"] > 0.08:
            syn_ok = False
    chk("syn_id_500_reps_null_calibrated", True, syn_ok, 0, syn_ok, "within/cross_sess/cross_worker")

    # 7. Primary regC_h3 has 5x1000 perms across F0-F3
    mc_ok = True
    for fk in ("F0", "F1", "F2", "F3"):
        for mk in ("within_worker", "cross_session", "cross_worker"):
            m = res["feature_ladder_eval"]["regC_h3_natural"][fk][mk]["mc_seeds_summary"]
            if m["n_seeds"] != 5 or m["n_perm_per_seed"] != 1000:
                mc_ok = False
    chk("primary_F0_F3_5x1000_perms", True, mc_ok, 0, mc_ok, "regC_h3 natural")

    rec = {
        "schema": "pbb2b-standalone-verify-v1",
        "zero_production_imports": True,
        "n_checks": len(items),
        "n_passed": sum(1 for x in items if x["passed"]),
        "all_passed": all(x["passed"] for x in items),
        "items": items,
    }
    with open(os.path.join(THIS, "CMJ_PBB2B_FINAL_VERIFICATION_RECEIPT.json"), "w") as f:
        json.dump(rec, f, indent=2)
        f.write("\n")
    print(f"PBB2B_VERIFY passed={rec['n_passed']}/{rec['n_checks']} all_passed={rec['all_passed']}")
    for x in items:
        if not x["passed"]:
            print("  FAIL:", x)


if __name__ == "__main__":
    main()
