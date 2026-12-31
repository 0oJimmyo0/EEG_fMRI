#!/usr/bin/env python3
"""PB-B5A-R1 Standalone Zero-Production-Import Blind Verifier.

Accepts ONLY --artifact-dir (and optional --receipt-out). Zero corruption flags.
Zero imports from any production script in the repository.
Actually RESELECTS (tau, alpha) from inner CV data rather than trusting stored selections!
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np

PRIV_EX = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb1/extracted"
B4A_MAN = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb4a/manifests"
B5A_MAN = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb5a/manifests"
OUTER_FOLDS = [("U0109", "U0111"), ("U0111", "U0109")]
SRC_USERS = ["U0101", "U0102", "U0104"]
UB_IDX = [5, 6, 7, 8, 9, 10]
D_Y = 12
TAU_GRID = [0.0, 0.25, 0.5, 0.75, 0.9, 0.99]
ALPHA_GRID = [1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6, "inf"]
SEEDS = [42, 1027, 3407, 67, 666]


def _std_fit(X):
    mu = X.mean(0)
    sd = np.where(X.std(0) > 1e-12, X.std(0), 1.0)
    return mu, sd


def _std_apply(X, mu, sd):
    return (X - mu) / sd


def _wmse(p, y, m):
    return float(np.sum(((p - y) ** 2) * m) / max(float(np.sum(m)), 1.0))


def _make_K(S, tau):
    Ss = 0.5 * (S + S.T)
    return (1.0 - tau) * np.eye(D_Y) + tau * (Ss / (float(np.trace(Ss)) / D_Y))


def _prep_spec_x(Xs, Y, mc):
    ws = float(mc.sum())
    xb, yb = (mc[:, None] * Xs).sum(0) / ws, (mc[:, None] * Y).sum(0) / ws
    Xc, Yc = Xs - xb, Y - yb
    gam, U = np.linalg.eigh(0.5 * ((Xc * mc[:, None]).T @ Xc + ((Xc * mc[:, None]).T @ Xc).T))
    return xb, yb, np.maximum(gam, 0.0), U, U.T @ ((Xc * mc[:, None]).T @ Yc)


def _solve_spec(xb, yb, gam, U, Ut, lk, Qk, alpha):
    C = Ut @ Qk
    W = (U @ ((C * lk[None, :]) / (gam[:, None] * lk[None, :] + alpha))) @ Qk.T
    return W, yb - xb @ W


def _fit_coupled(Xs, Y, M, K, alpha):
    dx, d = Xs.shape[1], Y.shape[1]
    Ki = np.linalg.inv(0.5 * (K + K.T))
    xbs, ybs = np.zeros((d, dx)), np.zeros(d)
    A = np.zeros((d * dx, d * dx))
    rhs = np.zeros(d * dx)
    for j in range(d):
        w = M[:, j]
        ws = float(w.sum())
        if ws > 0.0:
            xb, yb = (w[:, None] * Xs).sum(0) / ws, float((w * Y[:, j]).sum() / ws)
            Xc = Xs - xb
            A[j * dx:(j + 1) * dx, j * dx:(j + 1) * dx] += (Xc * w[:, None]).T @ Xc
            rhs[j * dx:(j + 1) * dx] = (Xc * w[:, None]).T @ (Y[:, j] - yb)
            xbs[j], ybs[j] = xb, yb
        for l in range(d):
            A[j * dx:(j + 1) * dx, l * dx:(l + 1) * dx] += (alpha * Ki[j, l]) * np.eye(dx)
    W = np.linalg.solve(A, rhs).reshape(d, dx).T
    return W, ybs - np.sum(xbs * W.T, axis=1)


def _reselect_inner(Xtr, Ytr, Mtr, Xte, st, S_fixed=None, use_inner_cov=False):
    us = sorted(set(st.tolist()))
    den_in = float(Mtr.sum())
    cache = []
    inf_num = 0.0
    for sv in us:
        ti, vi = st != sv, st == sv
        mu, sd = _std_fit(Xtr[ti])
        Xsi, Xsv = _std_apply(Xtr[ti], mu, sd), _std_apply(Xtr[vi], mu, sd)
        sp = _prep_spec_x(Xsi, Ytr[ti], Mtr[ti][:, 0]) if np.all(Mtr[ti] == Mtr[ti][:, :1]) else None
        Sf = np.cov(Ytr[ti][Mtr[ti].all(1)].T, ddof=1) if use_inner_cov else S_fixed
        cache.append((Xsi, Xsv, Ytr[ti], Ytr[vi], Mtr[ti], Mtr[vi], sp, 0.5 * (Sf + Sf.T)))
        ybi = (Mtr[ti] * Ytr[ti]).sum(0) / np.maximum(Mtr[ti].sum(0), 1.0)
        inf_num += float(np.sum(((ybi[None, :] - Ytr[vi]) ** 2) * Mtr[vi]))
    best_cfg, best_l = None, inf_num / max(den_in, 1.0)
    best_cfg = (0.0, "inf")
    for tau in TAU_GRID:
        if use_inner_cov:
            Ks = [np.linalg.eigh(_make_K(c[7], tau)) for c in cache]
        else:
            lk, Qk = np.linalg.eigh(_make_K(S_fixed, tau))
            Ks = [(np.maximum(lk, 1e-15), Qk)] * len(cache)
        for a in ALPHA_GRID:
            if a == "inf":
                continue
            af = float(a)
            num = 0.0
            for ci, (Xsi, Xsv, Yti, Yvi, Mti, Mvi, sp, Sf) in enumerate(cache):
                if sp is not None:
                    W, b = _solve_spec(*sp, np.maximum(Ks[ci][0], 1e-15), Ks[ci][1], af)
                else:
                    W, b = _fit_coupled(Xsi, Yti, Mti, _make_K(Sf, tau), af)
                num += float(np.sum(((Xsv @ W + b[None, :] - Yvi) ** 2) * Mvi))
            lv = num / max(den_in, 1.0)
            if lv < best_l:
                best_l = lv
                best_cfg = (tau, str(a))
    bt, ba = best_cfg
    muf, sdf = _std_fit(Xtr)
    Xsf, Xef = _std_apply(Xtr, muf, sdf), _std_apply(Xte, muf, sdf)
    if ba == "inf":
        yb = (Mtr * Ytr).sum(0) / np.maximum(Mtr.sum(0), 1.0)
        return np.broadcast_to(yb, (len(Xte), D_Y)).copy(), bt, ba
    S_o = np.cov(Ytr[Mtr.all(1)].T, ddof=1) if use_inner_cov else S_fixed
    K_o = _make_K(0.5 * (S_o + S_o.T), bt)
    if np.all(Mtr == Mtr[:, :1]):
        sp_o = _prep_spec_x(Xsf, Ytr, Mtr[:, 0])
        lk, Qk = np.linalg.eigh(K_o)
        W, b = _solve_spec(*sp_o, np.maximum(lk, 1e-15), Qk, float(ba))
    else:
        W, b = _fit_coupled(Xsf, Ytr, Mtr, K_o, float(ba))
    return Xef @ W + b[None, :], bt, ba


def _fit_ord(Xtr, Ytr, Mtr, alpha):
    mu, sd = _std_fit(Xtr)
    Xs = _std_apply(Xtr, mu, sd)
    dx, d = Xs.shape[1], Ytr.shape[1]
    W, b = np.zeros((dx, d)), np.zeros(d)
    for j in range(d):
        w = Mtr[:, j]
        ws = float(w.sum())
        if ws <= 0.0:
            continue
        yb = float((w * Ytr[:, j]).sum() / ws)
        if alpha == "inf":
            b[j] = yb
            continue
        xb = (w[:, None] * Xs).sum(0) / ws
        Xc = Xs - xb
        wj = np.linalg.solve((Xc * w[:, None]).T @ Xc + float(alpha) * np.eye(dx), (Xc * w[:, None]).T @ (Ytr[:, j] - yb))
        W[:, j], b[j] = wj, yb - float(xb @ wj)
    return mu, sd, W, b


def _pred_ord(mdl, X):
    mu, sd, W, b = mdl
    return _std_apply(X, mu, sd) @ W + b[None, :]


def _strat_boot(num_ref, num_cnd, den, rids, n_boot=1000, seed=2026):
    pt = float(num_cnd.sum() / max(den.sum(), 1.0) - num_ref.sum() / max(den.sum(), 1.0))
    strata = defaultdict(lambda: defaultdict(list))
    for i, rid in enumerate(rids):
        u, s, t = rid.split("_")
        strata[(u, s)][int(t) // 30000].append(i)
    s_blks = [(k, [np.asarray(v, np.int64) for v in strata[k].values()]) for k in sorted(strata.keys())]
    rng = np.random.default_rng(seed)
    bs = np.empty(n_boot)
    for b in range(n_boot):
        parts = []
        for _, blks in s_blks:
            picks = rng.integers(0, len(blks), size=len(blks))
            parts.extend(blks[q] for q in picks)
        ii = np.concatenate(parts)
        ds = max(float(den[ii].sum()), 1.0)
        bs[b] = float(num_cnd[ii].sum() / ds - num_ref[ii].sum() / ds)
    return pt, [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))], {f"{k[0]}_{k[1]}": len(blks) for k, blks in s_blks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-dir", required=True)
    ap.add_argument("--receipt-out", default=None)
    args = ap.parse_args()

    adir = args.artifact_dir
    mdir = os.path.join(adir, "manifests")
    res = json.load(open(os.path.join(adir, "results_full.json")))
    pri = np.load(os.path.join(mdir, "pbb5ar1_priors.npz"), allow_pickle=False)
    oofs = np.load(os.path.join(mdir, "pbb5ar1_all_orders.npz"), allow_pickle=False)
    surfs = np.load(os.path.join(mdir, "pbb5ar1_surfaces.npz"), allow_pickle=False)
    t1m = np.load(os.path.join(B4A_MAN, "task1_frozen_maps.npz"), allow_pickle=False)
    anc = np.load(os.path.join(B4A_MAN, "anchor_representations.npz"), allow_pickle=False)
    b5p = np.load(os.path.join(B5A_MAN, "frozen_priors.npz"), allow_pickle=False)
    ords_p = os.path.join(mdir, "budget_orders_copy.npz")
    ords = np.load(ords_p if os.path.exists(ords_p) else os.path.join(B5A_MAN, "budget_orders.npz"), allow_pickle=False)

    anc_rids = [str(x) for x in anc["anchor_row_ids"]]
    u_arr = np.asarray([r.split("_")[0] for r in anc_rids])
    s_arr = np.asarray([r.split("_")[1] for r in anc_rids])
    X0, d3, m3 = anc["X0"], anc["d3"], anc["m3"]
    vsrc_u = np.asarray([str(x).split("_")[0] for x in t1m["vsrc_row_ids"]])

    checks = {}
    def _rec(name, ok, detail):
        checks[name] = {"passed": bool(ok), "detail": detail}

    # 1. Source nested OOF predictive prior rebuild
    oof_p, oof_h = np.zeros_like(t1m["vsrc_d3"]), np.zeros_like(t1m["vsrc_d3"])
    for u_ho in sorted(set(vsrc_u.tolist())):
        ti, vi = vsrc_u != u_ho, vsrc_u == u_ho
        sel_a = res["source_predictive_priors_3s"]["inner_selected_alphas"][u_ho]
        a0 = "inf" if sel_a["alpha_pose"] == "inf" else float(sel_a["alpha_pose"])
        a2 = "inf" if sel_a["alpha_hist"] == "inf" else float(sel_a["alpha_hist"])
        oof_p[vi] = _pred_ord(_fit_ord(t1m["vsrc_v0"][ti], t1m["vsrc_d3"][ti], t1m["vsrc_m3"][ti], a0), t1m["vsrc_v0"][vi])
        cm = np.where(t1m["vsrc_v1_mask"][ti].sum(0) > 0, (t1m["vsrc_v1_raw"][ti] * t1m["vsrc_v1_mask"][ti]).sum(0) / np.maximum(t1m["vsrc_v1_mask"][ti].sum(0), 1.0), 0.0)
        v1t = np.where(t1m["vsrc_v1_mask"][ti] > 0.5, t1m["vsrc_v1_raw"][ti], cm[None, :])
        v1v = np.where(t1m["vsrc_v1_mask"][vi] > 0.5, t1m["vsrc_v1_raw"][vi], cm[None, :])
        oof_h[vi] = _pred_ord(_fit_ord(v1t, t1m["vsrc_d3"][ti], t1m["vsrc_m3"][ti], a2), v1v)
    cc = t1m["vsrc_m3"].all(1)
    Sp_r = 0.5 * (np.cov(oof_h[cc].T, ddof=1) + np.cov(oof_h[cc].T, ddof=1).T)
    Sd_r = 0.5 * (np.cov((oof_h[cc] - oof_p[cc]).T, ddof=1) + np.cov((oof_h[cc] - oof_p[cc]).T, ddof=1).T)
    cov_err = max(float(np.max(np.abs(Sp_r - pri["S_pred_3"]))), float(np.max(np.abs(Sd_r - pri["S_dyn_3"]))))
    _rec("source_oof_priors", cov_err <= 1e-10, {"cov_err": cov_err})

    # 2. Inner-data RESELECTION replay: full D_total, full F_anchor_repaired, 1024 seed666 D_total
    sel_ok, max_pred_err = True, 0.0
    for bkey, sd, aname, Sm, use_ic in [
        ("full", 42, "D_total", b5p["S_src"], False),
        ("full", 42, "F_anchor_repaired", None, True),
        ("1024", 666, "D_total", b5p["S_src"], False),
        ("64", 42, "P_pred", pri["S_pred_3"], False),
    ]:
        for u_tr, u_te in OUTER_FOLDS:
            fk = f"{u_tr}->{u_te}"
            ti_all, vi = np.where(u_arr == u_tr)[0], np.where(u_arr == u_te)[0]
            sel = ti_all if bkey == "full" else ti_all[ords[f"{u_tr}_s{sd}"][:int(bkey)]]
            p_r, bt, ba = _reselect_inner(X0[sel], d3[sel], m3[sel], X0[vi], s_arr[sel], S_fixed=Sm, use_inner_cov=use_ic)
            max_pred_err = max(max_pred_err, float(np.max(np.abs(p_r - oofs[f"b{bkey}_s{sd}_{aname}"][vi]))))
            if sd == 42:
                stored = res["budgets"][bkey]["selected_seed42"][aname][fk]["selected"]
                if abs(bt - stored["tau"]) > 1e-12 or ba != stored["alpha"]:
                    sel_ok = False
    _rec("inner_reselection_and_1024_s666", sel_ok and max_pred_err <= 1e-8, {"sel_ok": sel_ok, "max_pred_err": max_pred_err})

    # 3. 1s horizon representative raw rebuild (1 row per worker)
    h1_err = 0.0
    for wu in ["U0109", "U0111"]:
        idx = int(np.where(u_arr == wu)[0][0])
        u, s, th = anc_rids[idx].split("_")
        th = int(th)
        kp_p = os.path.join(PRIV_EX, u, "kinect", "2d-kpt", "mmpose-hrnet-w48-posetrack18-384x288-posewarper-stage2", "single", f"{s}.json")
        anns = json.load(open(kp_p))["annotations"]
        ts_l, kp_l, bb_l = [], [], []
        for a in anns:
            t = int(a["image_id"])
            kps, bb = np.asarray(a["keypoints"], np.float64), np.asarray(a["bbox"], np.float64)
            if th - 3000 <= t < th + 1000 and kps.shape == (17, 3) and bb.shape == (4,) and bb[2] > 1.0 and bb[3] > 1.0:
                ts_l.append(t); kp_l.append(kps); bb_l.append(bb)
        o = np.argsort(ts_l)
        ta, ka, ba = np.asarray(ts_l, np.int64)[o], np.asarray(kp_l, np.float64)[o], np.asarray(bb_l, np.float64)[o]
        def _sq(t0, t1, nf, ao=None, asc=None):
            sl = (ta >= t0) & (ta < t1)
            ts, kp, bb = ta[sl], ka[sl], ba[sl]
            xy, cf = kp[:, :, :2], kp[:, :, 2]
            msh, mhp = 0.5 * (xy[:, 5] + xy[:, 6]), 0.5 * (xy[:, 11] + xy[:, 12])
            sc = np.maximum(np.linalg.norm(msh - mhp, axis=1), 0.05 * np.maximum(bb[:, 3], 1.0))
            ou, su = (mhp[-1] if ao is None else ao), (float(sc[-1]) if asc is None else float(asc))
            g = t0 + 100 * np.arange(nf)
            ix = np.clip(np.searchsorted(ts, g, "left"), 0, len(ts) - 1)
            ip = np.maximum(ix - 1, 0)
            ix = np.where(np.abs(ts[ip] - g) < np.abs(ts[ix] - g), ip, ix)
            v = (np.abs(ts[ix] - g) <= 250.0)
            xr = np.clip((xy[ix] - ou[None, None, :]) / max(su, 1e-4), -5.0, 5.0)
            return xr[:, UB_IDX, :], (np.clip(cf[ix], 0, 1)[:, UB_IDX] >= 0.1) & v[:, None], ou, su
        cx, cm, ou, su = _sq(th - 3000, th, 30)
        fx, fm, _, _ = _sq(th, th + 1000, 10, ou, su)
        d1_r = np.zeros((6, 2))
        for j in range(6):
            vc, vf = np.where(cm[:, j])[0], np.where(fm[:, j])[0]
            if len(vc) > 0 and len(vf) > 0:
                d1_r[j] = fx[vf, j].mean(0) - cx[vc[-1], j]
        h1_err = max(h1_err, float(np.max(np.abs(d1_r.ravel() - pri["anc_d1"][idx]))))
    _rec("horizon_1s_raw_rebuild", h1_err <= 1e-10, {"max_err": h1_err})

    # 4. Parity checks (spectral vs coupled, tau=0 Ridge)
    rng = np.random.default_rng(77)
    Xm, Ym = rng.normal(size=(60, 12)), rng.normal(size=(60, 12))
    Km = _make_K(b5p["S_src"], 0.75)
    sp_m = _prep_spec_x(Xm, Ym, np.ones(60))
    lk, Qk = np.linalg.eigh(Km)
    Ws, bs = _solve_spec(*sp_m, np.maximum(lk, 1e-15), Qk, 30.0)
    Wc, bc = _fit_coupled(Xm, Ym, np.ones((60, 12)), Km, 30.0)
    sc_err = float(max(np.max(np.abs(Ws - Wc)), np.max(np.abs(bs - bc))))
    _rec("solver_parity", sc_err <= 1e-10, {"spec_vs_coupled": sc_err})

    # 5. Stratified bootstrap & primary metric parity
    b_rep = res["stratified_bootstrap_30s"]["full"]["D_total_vs_A_direct"]
    pt, ci, sc_g = _strat_boot(surfs["bfull_numavg_A_direct"], surfs["bfull_numavg_D_total"], m3.sum(1), anc_rids)
    boot_err = max(abs(pt - b_rep["delta"]), abs(ci[0] - b_rep["ci95"][0]), abs(ci[1] - b_rep["ci95"][1]))
    m_err = max(
        abs(_wmse(oofs["bfull_s42_A_direct"], d3, m3) - res["budgets"]["full"]["loss_avg_wmse"]["A_direct"]),
        abs(_wmse(oofs["bfull_s42_D_total"], d3, m3) - res["budgets"]["full"]["loss_avg_wmse"]["D_total"]),
    )
    _rec("stratified_bootstrap_and_metrics", sc_g == b_rep["stratum_counts"] and max(boot_err, m_err) <= 1e-8, {"stratum_ok": sc_g == b_rep["stratum_counts"], "boot_err": boot_err, "metric_err": m_err})

    # 6. Check persisted orders uniqueness
    ord_ok = all(len(set(ords[k].tolist())) == len(ords[k]) for k in ords.files)
    _rec("orders_uniqueness", ord_ok, {"n_order_keys": len(ords.files)})

    n_pass = sum(1 for v in checks.values() if v["passed"])
    all_ok = n_pass == len(checks)
    rec = {"schema": "pbb5ar1-verification-receipt-v1", "zero_production_imports": True, "blind_mode": True, "n_passed": n_pass, "n_total": len(checks), "all_passed": all_ok, "checks": checks}
    if args.receipt_out:
        with open(args.receipt_out, "w") as f:
            json.dump(rec, f, indent=2)
    print(json.dumps({"all_passed": all_ok, "n_passed": n_pass, "n_total": len(checks), "failed": [k for k, v in checks.items() if not v["passed"]]}, indent=2))
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
