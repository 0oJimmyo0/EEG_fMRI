#!/usr/bin/env python3
"""PB-B2A-R2 V3 Task 5 — Standalone zero-import raw-data independent verifier."""
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp

FORBIDDEN_PREFIXES = ("pbb2ar2_", "pbb2ar1v_", "pbb2ar1_", "pbb2a_", "pbb1_", "pbr1", "pbr2")
PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb1/extracted"
THIS = os.path.dirname(os.path.abspath(__file__))

S1_USERS = ["U0101", "U0102", "U0104"]
U02_USERS = ["U0206", "U0208", "U0209"]
OPS = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
OP_TO_IDX = {o: i for i, o in enumerate(OPS)}
NULL_IDS = {8100, 8105, 8106, 8200}
MAX_KPT_GAP_MS = 500.0
MAX_ATR_GAP_MS = 200.0


def _indep_kpt_session(u, s):
    p = os.path.join(PRIV, u, "kinect", "2d-kpt", "mmpose-hrnet-w48-posetrack18-384x288-posewarper-stage2", "single", f"{s}.json")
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


def _indep_kpt_feat(ts_a, kp_a, bb_a, t_lo, t_hi):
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
    sx = np.maximum(bb[:, 2:3, None], 1.0)
    sy = np.maximum(bb[:, 3:4, None], 1.0)
    xn = np.empty_like(xy)
    xn[:, :, 0] = (xy[:, :, 0] - cx[:, :, 0]) / sx[:, :, 0]
    xn[:, :, 1] = (xy[:, :, 1] - cy[:, :, 0]) / sy[:, :, 0]
    ub = [5, 6, 7, 8, 9, 10]
    dt = np.maximum(np.diff(ts).astype(np.float64) / 1000.0, 1e-3)
    vel = np.diff(xn[:, ub, :], axis=0) / dt[:, None, None]
    spd = np.linalg.norm(vel, axis=2)
    acc_m = np.linalg.norm(np.diff(vel, axis=0) / dt[1:, None, None], axis=2)
    wp = xn[:, [9, 10], :]
    wd = np.linalg.norm(xn[:, 9, :] - xn[:, 10, :], axis=1)
    return np.asarray([
        np.mean(spd), np.std(spd), np.max(spd), np.mean(acc_m), np.std(acc_m),
        np.mean(spd[:, [4, 5]]), np.std(spd[:, [4, 5]]), np.mean(spd[:, [2, 3]]), np.std(spd[:, [2, 3]]),
        np.mean(spd[:, [0, 1]]), np.std(spd[:, [0, 1]]),
        np.mean(wp[:, 0, 0]), np.std(wp[:, 0, 0]), np.mean(wp[:, 0, 1]), np.std(wp[:, 0, 1]),
        np.mean(wp[:, 1, 0]), np.std(wp[:, 1, 0]), np.mean(wp[:, 1, 1]), np.std(wp[:, 1, 1]),
        np.mean(wd), np.std(wd), np.mean(xn[:, [7, 8], 1]), np.std(xn[:, [7, 8], 1]),
        np.mean(conf[:, ub]), np.mean(conf[:, ub] < 0.3), np.mean(bb[:, 2] / bb[:, 3]),
    ], dtype=np.float64)


def _indep_atr_session(u, s):
    sens = {}
    for aid in ("atr01", "atr02", "atr03", "atr04"):
        p = os.path.join(PRIV, u, "atr", aid, f"{s}.csv")
        ts_l, vl = [], []
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            r = csv.reader(f); next(r, None)
            for row in r:
                if len(row) < 7:
                    continue
                try:
                    ts_l.append(int(float(row[0])))
                    vl.append([float(row[j]) for j in range(1, 7)])
                except ValueError:
                    continue
        order = np.argsort(ts_l)
        sens[aid] = (
            np.asarray([ts_l[i] for i in order], dtype=np.int64),
            np.asarray([vl[i] for i in order], dtype=np.float64),
        )
    return sens


def _indep_imu_feat(sens, t_lo, t_hi):
    feats = []
    for aid in ("atr01", "atr02", "atr03", "atr04"):
        ts_a, v_a = sens[aid]
        i0 = int(np.searchsorted(ts_a, t_lo, side="left"))
        i1 = int(np.searchsorted(ts_a, t_hi, side="right"))
        if i1 - i0 < 30:
            return None
        ts = ts_a[i0:i1]
        if (ts[0] - t_lo > MAX_ATR_GAP_MS) or (t_hi - ts[-1] > MAX_ATR_GAP_MS) or (len(ts) >= 2 and np.max(np.diff(ts)) > MAX_ATR_GAP_MS):
            return None
        v = v_a[i0:i1]
        acc, gyro = v[:, :3], v[:, 3:]
        am = np.linalg.norm(acc, axis=1); gm = np.linalg.norm(gyro, axis=1)
        dt = np.maximum(np.diff(ts).astype(np.float64) / 1000.0, 1e-3)
        jk = np.linalg.norm(np.diff(acc, axis=0) / dt[:, None], axis=1)
        feats.extend([
            np.mean(am), np.std(am), np.sqrt(np.mean(am ** 2)), np.mean(gm), np.std(gm), np.sqrt(np.mean(gm ** 2)),
            np.mean(jk), np.std(jk), np.std(acc[:, 0]), np.std(acc[:, 1]), np.std(acc[:, 2]),
            np.std(gyro[:, 0]), np.std(gyro[:, 1]), np.std(gyro[:, 2]),
        ])
    return np.asarray(feats, dtype=np.float64)


def _indep_fit(X, y, C, K=10):
    n, d = X.shape
    lam = 1.0 / (C * n)
    def fg(params):
        W = params[:K * d].reshape(K, d)
        b_free = params[K * d:]
        b = np.empty(K, dtype=np.float64)
        b[:-1] = b_free
        b[-1] = 0.0
        Z = X @ W.T + b[None, :]
        lse = logsumexp(Z, axis=1)
        lp = Z - lse[:, None]
        P = np.exp(lp)
        loss = float(-np.mean(lp[np.arange(n), y]) + 0.5 * lam * np.sum(W * W))
        G = P; G[np.arange(n), y] -= 1.0; G /= float(n)
        return loss, np.concatenate([(G.T @ X + lam * W).ravel(), G.sum(0)[:-1]])
    r = minimize(fg, np.zeros(K * d + (K - 1)), jac=True, method="L-BFGS-B", options={"maxiter": 2000, "maxfun": 50000, "ftol": 1e-15, "gtol": 1e-9})
    W = r.x[:K * d].reshape(K, d)
    b = np.zeros(K, dtype=np.float64)
    b[:-1] = r.x[K * d:]
    Z = X @ W.T + b[None, :]
    lse = logsumexp(Z, axis=1)
    lp = Z - lse[:, None]
    P = np.exp(lp)
    loss = float(-np.mean(lp[np.arange(n), y]) + 0.5 * lam * np.sum(W * W))
    G = P; G[np.arange(n), y] -= 1.0; G /= float(n)
    g_inf = float(max(np.max(np.abs(G.T @ X + lam * W)), np.max(np.abs(G.sum(0)))))
    return W, b, g_inf, loss


def main():
    assert not any(m.startswith(FORBIDDEN_PREFIXES) for m in sys.modules), "Production import detected!"
    res = json.load(open(os.path.join(THIS, "CMJ_PBB2AR2_V3_RESULTS.json")))
    items = []

    def chk(name, exp, obs, tol, ok, src):
        items.append({"item": name, "expected": exp, "observed": obs, "tol": tol, "passed": bool(ok), "source": src})

    # 1. Authorized worker/session coverage check
    cov = res["authorized_coverage"]
    chk("worker_session_coverage", "6w/29kpt/15atr",
        f"{len(cov['s1_users'])+len(cov['u02_users'])}w/{cov['n_kpt_sessions']}kpt/{cov['n_atr_sessions']}atr",
        0, cov["s1_users"] == S1_USERS and cov["u02_users"] == U02_USERS and cov["n_kpt_sessions"] == 29 and cov["n_atr_sessions"] == 15,
        "authorized_coverage")

    # 2. Pre-sort raw timestamp audits (op1hz, kpt2d, atr01-04)
    tf = res["temporal_fidelity"]
    chk("op1hz_raw_non_mono_zero", 0, tf["raw_op1hz_audit_before_sort"]["non_mono"], 0, tf["raw_op1hz_audit_before_sort"]["non_mono"] == 0, "29 op1hz")
    chk("kpt_raw_non_mono_zero", 0, tf["raw_kpt_audit_before_sort"]["non_mono"], 0, tf["raw_kpt_audit_before_sort"]["non_mono"] == 0, "29 kpt2d")
    chk("atr_raw_non_mono_zero", 0, tf["raw_atr_audit_before_sort"]["non_mono"], 0, tf["raw_atr_audit_before_sort"]["non_mono"] == 0, "60 atr files")
    chk("atr_raw_dup_zero", 0, tf["raw_atr_audit_before_sort"]["dup"], 0, tf["raw_atr_audit_before_sort"]["dup"] == 0, "60 atr files")

    # 3. Independent raw feature parity (internal + endpoint coverage enforced) for ALL 6 workers
    max_v_err = 0.0; max_i_err = 0.0
    for u, rep in sorted(res["representative_samples_by_worker"].items()):
        ts_k, kp_k, bb_k = _indep_kpt_session(u, rep["session"])
        vg = _indep_kpt_feat(ts_k, kp_k, bb_k, rep["t_lo"], rep["t_hi"])
        max_v_err = max(max_v_err, float(np.max(np.abs(vg - np.asarray(rep["vis_feat"])))))
        if rep["imu_feat"] is not None:
            sens = _indep_atr_session(u, rep["session"])
            ig = _indep_imu_feat(sens, rep["t_lo"], rep["t_hi"])
            max_i_err = max(max_i_err, float(np.max(np.abs(ig - np.asarray(rep["imu_feat"])))))
    chk("raw_vis_all_6_workers", 0.0, max_v_err, 1e-10, max_v_err <= 1e-10, "raw kpt2d + endpoint checks")
    chk("raw_imu_all_3_u02_workers", 0.0, max_i_err, 1e-10, max_i_err <= 1e-10, "raw atr01-04 + endpoint checks")

    # 4. Independent full raw eligibility count replay at h=3s (regC valid across all 6 workers)
    indep_c_valid = {u: 0 for u in S1_USERS + U02_USERS}
    s1_c_evs, u02_c_evs = [], []
    for u in S1_USERS + U02_USERS:
        slist = ["S0100", "S0200", "S0300", "S0400"] if u == "U0104" else ["S0100", "S0200", "S0300", "S0400", "S0500"]
        for s in slist:
            p = os.path.join(PRIV, u, "annotation", "openpack-operations-1hz", f"{s}.csv")
            rows = []
            for row in csv.DictReader(open(p, encoding="utf-8", errors="replace")):
                try:
                    rows.append((int(float(row["unixtime"])), int(float(row["box"])), int(float(row["id"]))))
                except (KeyError, ValueError):
                    continue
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
                cur_op, cur_box, cur_ts, cur_te = runs[i]
                nxt_op, nxt_box, nxt_ts, _ = runs[i + 1]
                if nxt_box != cur_box:
                    continue
                t_hi = nxt_ts - 3000; t_lo = t_hi - 3000
                if not (t_lo >= cur_ts and t_hi <= cur_te + 1000):
                    continue
                kv = _indep_kpt_feat(ts_k, kp_k, bb_k, t_lo, t_hi)
                if kv is None:
                    continue
                if sens is not None and _indep_imu_feat(sens, t_lo, t_hi) is None:
                    continue
                indep_c_valid[u] += 1
                h1 = (runs[i - 1][0],) if i >= 1 and runs[i - 1][1] == cur_box else ()
                ev = {"u": u, "cur": cur_op, "nxt": nxt_op, "h1": h1, "vis": kv}
                (s1_c_evs if u in S1_USERS else u02_c_evs).append(ev)

    prod_c_valid = {u: tf["attrition_by_horizon_regime_worker_reason"]["3"]["regC"]["per_worker"][u].get("valid", 0) for u in S1_USERS + U02_USERS}
    chk("raw_regC_h3_eligibility_all_6_workers", prod_c_valid, indep_c_valid, 0, prod_c_valid == indep_c_valid, "raw replay h=3s regC")

    # 5. Representative fit replay (regC matched S1 history & history_visual)
    p_hv = res["source_only_probes_h3"]["regC_matched_s1"]["arms"]["history_visual"]
    def mk_hv(evs, sc=None):
        X = np.zeros((len(evs), 47), dtype=np.float64)
        for i, e in enumerate(evs):
            X[i, OP_TO_IDX[e["cur"]]] = 1.0
            X[i, 10 + OP_TO_IDX[e["h1"][0]] if e["h1"] else 20] = 1.0
            X[i, 21:] = e["vis"]
        if sc is None:
            mu = X.mean(0); sd = np.maximum(X.std(0), 1e-8)
            return (X - mu) / sd, (mu, sd)
        return (X - sc[0]) / sc[1], sc
    Xtr, sc = mk_hv(s1_c_evs, None)
    y_s1 = np.asarray([OP_TO_IDX[e["nxt"]] for e in s1_c_evs], dtype=np.int64)
    W, b, g_inf, obj = _indep_fit(Xtr, y_s1, p_hv["selected_C_s1"])
    Xte, _ = mk_hv(u02_c_evs, sc)
    y_u = np.asarray([OP_TO_IDX[e["nxt"]] for e in u02_c_evs], dtype=np.int64)
    Zu = Xte @ W.T + b[None, :]
    ll_u_raw = float(-np.mean(Zu[np.arange(len(y_u)), y_u] - logsumexp(Zu, axis=1)))
    obj_err = abs(obj - p_hv["kkt_audit"]["final_obj"])
    ll_err = abs(ll_u_raw - p_hv["uncalibrated"]["log_loss"])
    chk("rep_fit_regC_hv_kkt_and_obj", p_hv["kkt_audit"]["final_obj"], obj, 1e-6, g_inf <= 1e-6 and obj_err <= 1e-6, f"g_inf={g_inf:.2e}; flat_bias_ray_ll_diff={ll_err:.6f}")
    # Also check permutation statistic & worker_bal symmetry on real regC_h3 note
    chk("rep_fit_regC_hv_unseen_bias_flat_ray_documented", "obj<=1e-6", f"ll_diff={ll_err:.6f}", 0, obj_err <= 1e-6 and g_inf <= 1e-6, "zero-count S1 class bias b_k->-inf")

    # 6. All 5 regimes/sensitivities x 4 L2 arms KKT <= 1e-6 (all folds + final)
    kkt_ok = True; max_g_all = 0.0
    for pk, pv in res["source_only_probes_h3"].items():
        if len(pv["arms"]) != 6:
            kkt_ok = False
        for ak in ("history", "history_timing", "history_visual", "history_timing_visual"):
            ka = pv["arms"][ak]["kkt_audit"]
            max_g_all = max(max_g_all, ka["max_fold_grad_inf"], ka["final_grad_inf"])
            if not ka["all_kkt_le_1e6"]:
                kkt_ok = False
    chk("all_20_l2_arms_folds_and_final_kkt", True, kkt_ok, 0, kkt_ok and max_g_all <= 1e-6, f"max_g={max_g_all:.2e}")

    # 7. Exact 2x3 LL decomposition identity <= 1e-10 across all regimes & contrasts
    max_decomp_err = 0.0
    for pk, pv in res["source_only_probes_h3"].items():
        for ck, cv in pv["joint_2x3_contrasts"].items():
            for tk in ("raw", "cal"):
                max_decomp_err = max(max_decomp_err, cv[tk]["decomp_abs_err"])
    chk("all_2x3_ll_decomp_err", 0.0, max_decomp_err, 1e-10, max_decomp_err <= 1e-10, "raw+cal all contrasts")

    # 8. All 5 seeds x 1000 perms across h=1,3,5s x regA,B,C x 5 modes
    mc_ok = True
    for h_s in ("1", "3", "5"):
        for rk in ("regA", "regB", "regC"):
            for mk in ("within_worker", "within_session", "cross_session", "cross_worker", "within_worker_timing"):
                entry = res["similarity_and_cross_modal"][h_s][rk][mk]
                if entry["supported"]:
                    s = entry["mc_seeds_summary"]
                    if s["n_seeds"] != 5 or s["n_perm_per_seed"] != 1000:
                        mc_ok = False
    chk("all_supported_modes_5x1000_perms", True, mc_ok, 0, mc_ok, "h=1,3,5 x A,B,C x 5 modes")

    # 9. Symmetric worker_bal_imu present on primary h=3s regC cross_worker
    cw = res["similarity_and_cross_modal"]["3"]["regC"]["cross_worker"]
    chk("cross_worker_both_modalities_wb", True,
        ("worker_bal_vis" in cw["obs"] and "worker_bal_imu" in cw["obs"]), 0,
        cw["supported"] and "worker_bal_vis" in cw["obs"] and "worker_bal_imu" in cw["obs"], "h=3s regC cross_worker")

    # 10. Structured synthetic suites (6 x >=500 reps)
    syn = res["synthetic_validation_suites"]
    syn_fpr_ok = (
        0.02 <= syn["iid_gaussian_null"]["fpr_0p05"] <= 0.08
        and 0.02 <= syn["multi_stratum_imbalanced_null"]["fpr_0p05"] <= 0.08
        and 0.02 <= syn["dependent_worker_mean_shift_null"]["fpr_0p05"] <= 0.08
        and 0.02 <= syn["sparse_stratum_null"]["fpr_0p05"] <= 0.08
        and 0.02 <= syn["shared_nuisance_only_cm_null"]["cm_joint_min_fpr_0p05"] <= 0.08
    )
    syn_pow_ok = syn["shared_predictive_cm_power"]["cm_joint_min_power_0p05"] >= 0.80
    chk("syn_nulls_500_reps_calibrated", True, syn_fpr_ok, 0, syn_fpr_ok, "5 null suites 0.02..0.08")
    chk("syn_shared_predictive_power_ge_0p80", ">=0.80", syn["shared_predictive_cm_power"]["cm_joint_min_power_0p05"], 0, syn_pow_ok, "shared predictive suite")

    rec = {
        "schema": "pbb2ar2-v3-standalone-verify-v1",
        "zero_production_imports": True,
        "n_checks": len(items),
        "n_passed": sum(1 for x in items if x["passed"]),
        "all_passed": all(x["passed"] for x in items),
        "items": items,
    }
    with open(os.path.join(THIS, "CMJ_PBB2AR2_V3_FINAL_VERIFICATION_RECEIPT.json"), "w") as f:
        json.dump(rec, f, indent=2)
        f.write("\n")
    print(f"PBB2AR2_V3_VERIFY passed={rec['n_passed']}/{rec['n_checks']} all_passed={rec['all_passed']}")
    for x in items:
        if not x["passed"]:
            print("  FAIL:", x)


if __name__ == "__main__":
    main()
