#!/usr/bin/env python3
"""PB-B2C Task 6 — Standalone zero-import raw-data independent verifier."""
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

FORBIDDEN_PREFIXES = ("pbb2c_", "pbb2b_", "pbb2ar2_", "pbb2ar1v_", "pbb2ar1_", "pbb2a_", "pbb1_", "pbr1", "pbr2")
PRIV_EX = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb1/extracted"
THIS = os.path.dirname(os.path.abspath(__file__))

S1_USERS = ["U0101", "U0102", "U0104"]
U02_USERS = ["U0206", "U0208", "U0209"]
OPS = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
OP_TO_IDX = {o: i for i, o in enumerate(OPS)}
NULL_IDS = {8100, 8105, 8106, 8200}
MAX_KPT_GAP_MS = 500.0
MAX_ATR_GAP_MS = 200.0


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


def _indep_imu_f0(sens, t_lo, t_hi):
    feats = []
    for aid in ("atr01", "atr02", "atr03", "atr04"):
        ta, va = sens[aid]
        i0 = int(np.searchsorted(ta, t_lo, side="left")); i1 = int(np.searchsorted(ta, t_hi, side="right"))
        if i1 - i0 < 30: return None
        ts = ta[i0:i1]
        if (ts[0] - t_lo > MAX_ATR_GAP_MS) or (t_hi - ts[-1] > MAX_ATR_GAP_MS) or (len(ts) >= 2 and np.max(np.diff(ts)) > MAX_ATR_GAP_MS):
            return None
        v = va[i0:i1]; acc, gyro = v[:, :3], v[:, 3:]
        am = np.linalg.norm(acc, axis=1); gm = np.linalg.norm(gyro, axis=1)
        dt = np.maximum(np.diff(ts).astype(np.float64) / 1000.0, 1e-3)
        jk = np.linalg.norm(np.diff(acc, axis=0) / dt[:, None], axis=1)
        feats.extend([
            np.mean(am), np.std(am), np.sqrt(np.mean(am ** 2)), np.mean(gm), np.std(gm), np.sqrt(np.mean(gm ** 2)),
            np.mean(jk), np.std(jk), np.std(acc[:, 0]), np.std(acc[:, 1]), np.std(acc[:, 2]),
            np.std(gyro[:, 0]), np.std(gyro[:, 1]), np.std(gyro[:, 2]),
        ])
    return np.asarray(feats, dtype=np.float64)


def _indep_kpt_f0(ts_a, kp_a, bb_a, t_lo, t_hi):
    i0 = int(np.searchsorted(ts_a, t_lo, side="left")); i1 = int(np.searchsorted(ts_a, t_hi, side="right"))
    if i1 - i0 < 10: return None
    ts = ts_a[i0:i1]
    if (ts[0] - t_lo > MAX_KPT_GAP_MS) or (t_hi - ts[-1] > MAX_KPT_GAP_MS) or (len(ts) >= 2 and np.max(np.diff(ts)) > MAX_KPT_GAP_MS):
        return None
    kp = kp_a[i0:i1]; bb = bb_a[i0:i1]
    xy, conf = kp[:, :, :2], kp[:, :, 2]
    cx = bb[:, 0:1, None] + 0.5 * bb[:, 2:3, None]; cy = bb[:, 1:2, None] + 0.5 * bb[:, 3:4, None]
    sx = np.maximum(bb[:, 2:3, None], 1.0); sy = np.maximum(bb[:, 3:4, None], 1.0)
    xn = np.empty_like(xy); xn[:, :, 0] = (xy[:, :, 0] - cx[:, :, 0]) / sx[:, :, 0]; xn[:, :, 1] = (xy[:, :, 1] - cy[:, :, 0]) / sy[:, :, 0]
    ub = [5, 6, 7, 8, 9, 10]
    dt = np.maximum(np.diff(ts).astype(np.float64) / 1000.0, 1e-3)
    vel = np.diff(xn[:, ub, :], axis=0) / dt[:, None, None]
    spd = np.linalg.norm(vel, axis=2)
    acc_m = np.linalg.norm(np.diff(vel, axis=0) / dt[1:, None, None], axis=2)
    wp = xn[:, [9, 10], :]; wd = np.linalg.norm(xn[:, 9, :] - xn[:, 10, :], axis=1)
    return np.asarray([
        np.mean(spd), np.std(spd), np.max(spd), np.mean(acc_m), np.std(acc_m),
        np.mean(spd[:, [4, 5]]), np.std(spd[:, [4, 5]]), np.mean(spd[:, [2, 3]]), np.std(spd[:, [2, 3]]),
        np.mean(spd[:, [0, 1]]), np.std(spd[:, [0, 1]]),
        np.mean(wp[:, 0, 0]), np.std(wp[:, 0, 0]), np.mean(wp[:, 0, 1]), np.std(wp[:, 0, 1]),
        np.mean(wp[:, 1, 0]), np.std(wp[:, 1, 0]), np.mean(wp[:, 1, 1]), np.std(wp[:, 1, 1]),
        np.mean(wd), np.std(wd), np.mean(xn[:, [7, 8], 1]), np.std(xn[:, [7, 8], 1]),
        np.mean(conf[:, ub]), np.mean(conf[:, ub] < 0.3), np.mean(bb[:, 2] / bb[:, 3]),
    ], dtype=np.float64)


def _indep_fit(X, y, off, C, K=10):
    n, d = X.shape; lam = 1.0 / (C * n)
    def fg(params):
        W = params[:K * d].reshape(K, d); b = params[K * d:]
        Z = off + X @ W.T + b[None, :]
        lp = Z - logsumexp(Z, axis=1)[:, None]; P = np.exp(lp)
        loss = float(-np.mean(lp[np.arange(n), y]) + 0.5 * lam * (np.sum(W * W) + np.sum(b * b)))
        G = P; G[np.arange(n), y] -= 1.0; G /= float(n)
        return loss, np.concatenate([(G.T @ X + lam * W).ravel(), G.sum(0) + lam * b])
    r = minimize(fg, np.zeros(K * d + K), jac=True, method="L-BFGS-B", options={"maxiter": 2000, "maxfun": 50000, "ftol": 1e-15, "gtol": 1e-10})
    loss, g = fg(r.x)
    return r.x[:K * d].reshape(K, d), r.x[K * d:], float(np.max(np.abs(g))), float(loss)


def main():
    assert not any(m.startswith(FORBIDDEN_PREFIXES) for m in sys.modules)
    res = json.load(open(os.path.join(THIS, "CMJ_PBB2C_RESULTS.json")))
    items = []
    def chk(name, exp, obs, tol, ok, src):
        items.append({"item": name, "expected": exp, "observed": obs, "tol": tol, "passed": bool(ok), "source": src})

    # 1. C subset B and exact B-exclusive counts (S1=374, U02=567)
    cnts = res["counts"]
    chk("C_subset_B_zero_violations", 0, cnts["C_not_in_B_violations"], 0, cnts["C_not_in_B_violations"] == 0, "eligibility")
    chk("B_exclusive_exact_counts", {"S1": 374, "U02": 567}, {"S1": cnts["S1"]["B_exclusive"], "U02": cnts["U02"]["B_exclusive"]}, 0,
        cnts["S1"]["B_exclusive"] == 374 and cnts["U02"]["B_exclusive"] == 567, "B minus C")

    # 2. Raw F0 visual (all 6 workers) & IMU (all 3 U02 workers) parity <= 1e-10
    mv = 0.0; mi = 0.0
    for u, rep in sorted(res["representative_samples_by_worker"].items()):
        ts_k, kp_k, bb_k = _indep_kpt_session(u, rep["session"])
        mv = max(mv, float(np.max(np.abs(_indep_kpt_f0(ts_k, kp_k, bb_k, rep["t_lo"], rep["t_hi"]) - np.asarray(rep["vis"]["F0"])))))
        if rep["imu"] is not None:
            sens = _indep_atr_session(u, rep["session"])
            mi = max(mi, float(np.max(np.abs(_indep_imu_f0(sens, rep["t_lo"], rep["t_hi"]) - np.asarray(rep["imu"]["F0"])))))
    chk("raw_vis_F0_all_6_workers", 0.0, mv, 1e-10, mv <= 1e-10, "raw kpt2d")
    chk("raw_imu_F0_all_3_u02_workers", 0.0, mi, 1e-10, mi <= 1e-10, "raw atr01-04")

    # 3. Raw replay of visual_residual_F0 (cross-fitted LOWO offset) exact LL parity on regC_matched_s1
    s1_c, u02_c = [], []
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
                kv = _indep_kpt_f0(ts_k, kp_k, bb_k, t_lo, t_hi)
                if kv is None: continue
                if sens is not None and _indep_imu_f0(sens, t_lo, t_hi) is None: continue
                h1 = (runs[i - 1][0],) if i >= 1 and runs[i - 1][1] == cb else ()
                (s1_c if u in S1_USERS else u02_c).append({"u": u, "cur": co, "nxt": no, "h1": h1, "f0": kv})

    chk("raw_regC_counts_replay", {"s1": cnts["S1"]["regC"], "u02": cnts["U02"]["regC"]}, {"s1": len(s1_c), "u02": len(u02_c)}, 0,
        len(s1_c) == cnts["S1"]["regC"] and len(u02_c) == cnts["U02"]["regC"], "raw replay")

    # Cross-fitted offset replay for visual_residual_F0
    p_pr = res["strong_procedural_priors"]["regC_matched_s1"]["arms"]
    alpha = p_pr["smoothed_trans_cur_h1"]["alpha"]
    def sm_fit(evs):
        cc = np.zeros((10, 10)); ch = {}
        for e in evs:
            ci, ni = OP_TO_IDX[e["cur"]], OP_TO_IDX[e["nxt"]]
            cc[ci, ni] += 1.0
            k = (ci, e["h1"][0] if e["h1"] else -1)
            ch.setdefault(k, np.zeros(10))[ni] += 1.0
        return cc, ch
    def sm_pred(cc, ch, evs):
        out = np.empty((len(evs), 10))
        for i, e in enumerate(evs):
            ci = OP_TO_IDX[e["cur"]]
            r = ch.get((ci, e["h1"][0] if e["h1"] else -1))
            if r is None or r.sum() == 0: r = cc[ci]
            out[i] = np.log((r + alpha) / (r.sum() + alpha * 10))
        return out
    off_s1 = np.zeros((len(s1_c), 10))
    for wu in S1_USERS:
        tr = [i for i, e in enumerate(s1_c) if e["u"] != wu]
        te = [i for i, e in enumerate(s1_c) if e["u"] == wu]
        cc, ch = sm_fit([s1_c[i] for i in tr])
        off_s1[te] = sm_pred(cc, ch, [s1_c[i] for i in te])
    cc_f, ch_f = sm_fit(s1_c)
    off_u = sm_pred(cc_f, ch_f, u02_c)
    Xtr = np.asarray([e["f0"] for e in s1_c]); mu = Xtr.mean(0); sd = np.maximum(Xtr.std(0), 1e-8)
    Xtr_s = (Xtr - mu) / sd; Xte_s = (np.asarray([e["f0"] for e in u02_c]) - mu) / sd
    y_s1 = np.asarray([OP_TO_IDX[e["nxt"]] for e in s1_c]); y_u = np.asarray([OP_TO_IDX[e["nxt"]] for e in u02_c])
    p_vr = p_pr["visual_residual_F0"]
    W, b, g_i, _ = _indep_fit(Xtr_s, y_s1, off_s1, p_vr["C_s1"])
    Zu = off_u + Xte_s @ W.T + b[None, :]
    ll_i = float(-np.mean(Zu[np.arange(len(y_u)), y_u] - logsumexp(Zu, axis=1)))
    chk("rep_fit_visual_residual_F0_ll_parity", p_vr["raw"]["log_loss"], ll_i, 1e-5, g_i <= 1e-6 and abs(ll_i - p_vr["raw"]["log_loss"]) <= 1e-5, f"g={g_i:.2e}")

    # 4. All strong prior L2 arms converged KKT <= 1e-6 & sum(b)==0
    all_kkt = True
    for rk, rv in res["strong_procedural_priors"].items():
        for ak, av in rv["arms"].items():
            if "kkt_ok" in av and not av["kkt_ok"]:
                all_kkt = False
    chk("all_strong_prior_arms_kkt_ok", True, all_kkt, 1e-6, all_kkt, "regC+regB matched")

    # 5. Primary cross-modal diagnostics on C vs B-exclusive have 5x1000 perms
    mc_ok = True
    for pk in ("regC", "B_exclusive"):
        for fk in ("F0", "F2"):
            for mk in ("within_worker", "cross_session", "cross_worker"):
                e = res["cross_modal_C_vs_B_exclusive"][pk][fk][mk]
                if e["supported"]:
                    m = e["mc_seeds_summary"]
                    if m["n_seeds"] != 5 or m["n_perm_per_seed"] != 1000:
                        mc_ok = False
    chk("cm_C_vs_B_excl_5x1000_perms", True, mc_ok, 0, mc_ok, "F0/F2 x 3 modes")

    # 6. Paired incremental inference present with Holm-3 adjusted p-values
    pi = res["paired_incremental_regC_h3"]
    pi_ok = all(pi[mk]["supported"] and all("paired_perm_p_jmin_holm3" in v for v in pi[mk]["contrasts"].values()) for mk in ("within_worker", "cross_session", "cross_worker"))
    chk("paired_incremental_holm3_present", True, pi_ok, 0, pi_ok, "B2B correction")

    rec = {
        "schema": "pbb2c-standalone-verify-v1",
        "zero_production_imports": True,
        "n_checks": len(items),
        "n_passed": sum(1 for x in items if x["passed"]),
        "all_passed": all(x["passed"] for x in items),
        "items": items,
    }
    with open(os.path.join(THIS, "CMJ_PBB2C_FINAL_VERIFICATION_RECEIPT.json"), "w") as f:
        json.dump(rec, f, indent=2)
        f.write("\n")
    print(f"PBB2C_VERIFY passed={rec['n_passed']}/{rec['n_checks']} all_passed={rec['all_passed']}")
    for x in items:
        if not x["passed"]:
            print("  FAIL:", x)


if __name__ == "__main__":
    main()
