#!/usr/bin/env python3
"""PB-B5A Standalone Zero-Production-Import Blind Verifier.

Accepts ONLY --artifact-dir (and optional --receipt-out). Zero corruption flags.
Zero imports from any production script in the repository.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict

import numpy as np

B4A_MAN = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb4a/manifests"
EXPECTED_SHAS = {
    "anchor_representations.npz": "80a66664a2f1d2bc1abffccda5c3c7d3729eb469fe66c2edf278495010df3a9b",
    "task1_frozen_maps.npz": "c61771f366bc4602b781bda2a61a3ce7cf378a1251fb6101bf8243f66ee85cdc",
}
OUTER_FOLDS = [("U0109", "U0111"), ("U0111", "U0109")]
SRC_USERS = ["U0101", "U0102", "U0104"]
D_Y = 12
TAU_GRID = [0.0, 0.25, 0.5, 0.75, 0.9, 0.99]
ALPHA_GRID = [1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6, "inf"]
SEEDS = [42, 1027, 3407, 67, 666]


def _sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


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
    Sn = Ss / (float(np.trace(Ss)) / D_Y)
    return (1.0 - tau) * np.eye(D_Y) + tau * Sn


def _fit_coupled(Xs, Y, M, K, alpha):
    dx, d = Xs.shape[1], Y.shape[1]
    K_inv = np.linalg.inv(0.5 * (K + K.T))
    xbs, ybs = np.zeros((d, dx)), np.zeros(d)
    A = np.zeros((d * dx, d * dx))
    rhs = np.zeros(d * dx)
    for j in range(d):
        w = M[:, j]
        ws = float(w.sum())
        if ws > 0.0:
            xb = (w[:, None] * Xs).sum(0) / ws
            yb = float((w * Y[:, j]).sum() / ws)
            Xc = Xs - xb
            A[j * dx:(j + 1) * dx, j * dx:(j + 1) * dx] += (Xc * w[:, None]).T @ Xc
            rhs[j * dx:(j + 1) * dx] = (Xc * w[:, None]).T @ (Y[:, j] - yb)
            xbs[j], ybs[j] = xb, yb
        for l in range(d):
            A[j * dx:(j + 1) * dx, l * dx:(l + 1) * dx] += (alpha * K_inv[j, l]) * np.eye(dx)
    W = np.linalg.solve(A, rhs).reshape(d, dx).T
    return W, ybs - np.sum(xbs * W.T, axis=1)


def _fit_spectral(Xs, Y, m_col, K, alpha):
    ws = float(m_col.sum())
    xb = (m_col[:, None] * Xs).sum(0) / ws
    yb = (m_col[:, None] * Y).sum(0) / ws
    Xc, Yc = Xs - xb, Y - yb
    G = (Xc * m_col[:, None]).T @ Xc
    gam, U = np.linalg.eigh(0.5 * (G + G.T))
    gam = np.maximum(gam, 0.0)
    lam, Q = np.linalg.eigh(0.5 * (K + K.T))
    lam = np.maximum(lam, 1e-15)
    C = (U.T @ ((Xc * m_col[:, None]).T @ Yc)) @ Q
    Wt = (C * lam[None, :]) / (gam[:, None] * lam[None, :] + alpha)
    W = (U @ Wt) @ Q.T
    return W, yb - xb @ W


def _fit_ord_ridge(Xs, Y, M, alpha):
    dx, d = Xs.shape[1], Y.shape[1]
    W = np.zeros((dx, d))
    b = np.zeros(d)
    for j in range(d):
        w = M[:, j]
        ws = float(w.sum())
        if ws <= 0.0:
            continue
        yb = float((w * Y[:, j]).sum() / ws)
        if alpha == "inf":
            b[j] = yb
            continue
        xb = (w[:, None] * Xs).sum(0) / ws
        Xc = Xs - xb
        wj = np.linalg.solve((Xc * w[:, None]).T @ Xc + float(alpha) * np.eye(dx), (Xc * w[:, None]).T @ (Y[:, j] - yb))
        W[:, j], b[j] = wj, yb - float(xb @ wj)
    return W, b


def _strat_boot(p_ref, p_cnd, y, m, rids, n_boot=1000, seed=2026):
    nr = np.sum(((p_ref - y) ** 2) * m, axis=1)
    nc = np.sum(((p_cnd - y) ** 2) * m, axis=1)
    den = np.sum(m, axis=1)
    pt = float(nc.sum() / max(den.sum(), 1.0) - nr.sum() / max(den.sum(), 1.0))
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
        bs[b] = float(nc[ii].sum() / ds - nr[ii].sum() / ds)
    return pt, [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))], {f"{k[0]}_{k[1]}": len(blks) for k, blks in s_blks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-dir", required=True)
    ap.add_argument("--receipt-out", default=None)
    args = ap.parse_args()

    adir = args.artifact_dir
    mdir = os.path.join(adir, "manifests")
    res = json.load(open(os.path.join(adir, "results_full.json")))
    priors = np.load(os.path.join(mdir, "frozen_priors.npz"), allow_pickle=False)
    orders = np.load(os.path.join(mdir, "budget_orders.npz"), allow_pickle=False)
    oof = np.load(os.path.join(mdir, "pbb5a_oof.npz"), allow_pickle=False)
    t1m = np.load(os.path.join(B4A_MAN, "task1_frozen_maps.npz"), allow_pickle=False)
    anc = np.load(os.path.join(B4A_MAN, "anchor_representations.npz"), allow_pickle=False)

    anc_rids = [str(x) for x in anc["anchor_row_ids"]]
    u_arr = np.asarray([r.split("_")[0] for r in anc_rids])
    s_arr = np.asarray([r.split("_")[1] for r in anc_rids])
    X0, d3, m3 = anc["X0"], anc["d3"], anc["m3"]
    vsrc_rids = [str(x) for x in t1m["vsrc_row_ids"]]
    vsrc_u = np.asarray([r.split("_")[0] for r in vsrc_rids])
    cc_src = t1m["vsrc_m3"].all(axis=1)

    checks = {}
    def _rec(name, ok, detail):
        checks[name] = {"passed": bool(ok), "detail": detail}

    # 1. Hash & scope
    sha_ok = all(_sha256_file(os.path.join(B4A_MAN, fn)) == exp and res["b4a_sha256_verified"].get(fn) == exp for fn, exp in EXPECTED_SHAS.items())
    scope_ok = set(u_arr.tolist()) == {"U0109", "U0111"} and set(vsrc_u.tolist()) == set(SRC_USERS)
    _rec("hash_and_scope", sha_ok and scope_ok, {"sha_ok": sha_ok, "anchors": sorted(set(u_arr.tolist())), "src": sorted(set(vsrc_u.tolist()))})

    # 2. Rebuild source covariance, SPD check & random rotation eigenvalue preservation
    Y_cc = t1m["vsrc_d3"][cc_src]
    S_r = np.cov(Y_cc.T, ddof=1)
    S_r = 0.5 * (S_r + S_r.T)
    cov_err = float(np.max(np.abs(S_r - priors["S_src"])))
    Y_wc = Y_cc.copy()
    for wu in SRC_USERS:
        mk = vsrc_u[cc_src] == wu
        Y_wc[mk] -= Y_wc[mk].mean(0)
    Swc_r = np.cov(Y_wc.T, ddof=1)
    Swc_r = 0.5 * (Swc_r + Swc_r.T)
    wc_err = float(np.max(np.abs(Swc_r - priors["S_src_wc"])))
    min_eig_k = min(float(np.linalg.eigvalsh(_make_K(priors["S_src"], t)).min()) for t in TAU_GRID)
    ev_src = np.linalg.eigvalsh(priors["S_src"])
    rot_eig_err = max(float(np.max(np.abs(np.linalg.eigvalsh(priors[f"S_rot_s{sd}"]) - ev_src))) for sd in SEEDS)
    _rec("covariance_and_spd", max(cov_err, wc_err) <= 1e-10 and min_eig_k > 0.0 and rot_eig_err <= 1e-10, {
        "cov_err": cov_err, "wc_err": wc_err, "min_eig_k": min_eig_k, "rot_eig_err": rot_eig_err,
    })

    # 3. Solver parity: tau=0 vs ordinary Ridge, spectral vs coupled, missing-mask KKT check
    rng = np.random.default_rng(999)
    Xm, Ym = rng.normal(size=(80, 12)), rng.normal(size=(80, 12))
    Mm_full = np.ones((80, 12))
    Mm_miss = (rng.uniform(size=(80, 12)) > 0.25).astype(float)
    Km = _make_K(priors["S_src"], 0.75)
    Ws, bs = _fit_spectral(Xm, Ym, Mm_full[:, 0], Km, 50.0)
    Wc, bc = _fit_coupled(Xm, Ym, Mm_full, Km, 50.0)
    spec_err = float(max(np.max(np.abs(Ws - Wc)), np.max(np.abs(bs - bc))))
    W0, b0 = _fit_spectral(Xm, Ym, Mm_full[:, 0], _make_K(priors["S_src"], 0.0), 50.0)
    Wo, bo = _fit_ord_ridge(Xm, Ym, Mm_full, 50.0)
    t0_err = float(max(np.max(np.abs(W0 - Wo)), np.max(np.abs(b0 - bo))))
    # Missing-mask KKT gradient check for coupled solver
    Wm, bm = _fit_coupled(Xm, Ym, Mm_miss, Km, 50.0)
    R = Mm_miss * (Xm @ Wm + bm[None, :] - Ym)
    grad_W = 2.0 * (Xm.T @ R) + 2.0 * 50.0 * (Wm @ np.linalg.inv(Km))
    grad_b = 2.0 * R.sum(0)
    kkt_err = float(max(np.max(np.abs(grad_W)), np.max(np.abs(grad_b))))
    _rec("solver_parity_and_missing_masks", max(spec_err, t0_err, kkt_err) <= 1e-10, {
        "spec_vs_coupled": spec_err, "tau0_vs_ridge": t0_err, "missing_mask_kkt_err": kkt_err,
    })

    # 4. Synthetic known correlated-output case: true prior beats tau=0 Ridge
    rng_s = np.random.default_rng(2026)
    U_syn, _ = np.linalg.qr(rng_s.normal(size=(D_Y, D_Y)))
    lam_syn = np.array([10.0, 6.0, 3.0, 1.0, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05])
    S_syn = U_syn @ np.diag(lam_syn) @ U_syn.T
    W_true = rng_s.normal(size=(40, D_Y)) @ np.linalg.cholesky(S_syn).T
    Xs_syn = rng_s.normal(size=(400, 40))
    Ys_syn = Xs_syn @ W_true + 1.5 * rng_s.normal(size=(400, D_Y))
    K_syn = _make_K(S_syn, 0.99)
    Wp, bp = _fit_spectral(Xs_syn[:60], Ys_syn[:60], np.ones(60), K_syn, 100.0)
    Wi, bi = _fit_spectral(Xs_syn[:60], Ys_syn[:60], np.ones(60), np.eye(D_Y), 100.0)
    mse_prior = float(np.mean((Xs_syn[60:] @ Wp + bp - Ys_syn[60:]) ** 2))
    mse_iso = float(np.mean((Xs_syn[60:] @ Wi + bi - Ys_syn[60:]) ** 2))
    _rec("synthetic_correlated_output", mse_prior < mse_iso, {"mse_prior": mse_prior, "mse_iso": mse_iso})

    # 5. Budget membership & primary nested replay (budget 64 & full, A_direct_ridge & D_src_full)
    b64_err, bf_err, mem_ok = 0.0, 0.0, True
    for bkey in ["64", "full"]:
        for u_tr, u_te in OUTER_FOLDS:
            fk = f"{u_tr}->{u_te}"
            ti_all = np.where(u_arr == u_tr)[0]
            vi = np.where(u_arr == u_te)[0]
            oi = orders[f"{u_tr}_s42"]
            if bkey == "64":
                sel = ti_all[oi[:64]]
                if len(set(s_arr[sel].tolist())) < 5:
                    mem_ok = False
            else:
                sel = ti_all
            Xtr, Ytr, Mtr = X0[sel], d3[sel], m3[sel]
            muf, sdf = _std_fit(Xtr)
            Xsf, Xef = _std_apply(Xtr, muf, sdf), _std_apply(X0[vi], muf, sdf)
            for aname, Sm in [("A_direct_ridge", priors["S_src"]), ("D_src_full", priors["S_src"])]:
                rep = res["budgets"][bkey]["selected_seed42"][aname][fk]
                Kf = _make_K(Sm, float(rep["tau"]))
                if rep["alpha"] == "inf":
                    p_r = np.broadcast_to((Mtr * Ytr).sum(0) / np.maximum(Mtr.sum(0), 1.0), (len(vi), D_Y))
                else:
                    if np.all(Mtr == Mtr[:, :1]):
                        Wr, br = _fit_spectral(Xsf, Ytr, Mtr[:, 0], Kf, float(rep["alpha"]))
                    else:
                        Wr, br = _fit_coupled(Xsf, Ytr, Mtr, Kf, float(rep["alpha"]))
                    p_r = Xef @ Wr + br[None, :]
                e = float(np.max(np.abs(p_r - oof[f"b{bkey}_{aname}"][vi])))
                if bkey == "64":
                    b64_err = max(b64_err, e)
                else:
                    bf_err = max(bf_err, e)
    _rec("budget_membership_and_nested_replay", mem_ok and max(b64_err, bf_err) <= 1e-8, {"mem_ok": mem_ok, "b64_err": b64_err, "full_err": bf_err})

    # 6. Stratified bootstrap & primary metric parity
    m_err = max(
        abs(_wmse(oof["bfull_A_direct_ridge"], d3, m3) - res["budgets"]["full"]["loss_avg_wmse"]["A_direct_ridge"]),
        abs(_wmse(oof["bfull_D_src_full"], d3, m3) - res["budgets"]["full"]["loss_avg_wmse"]["D_src_full"]),
        abs(_wmse(oof["b64_D_src_full"], d3, m3) - res["budgets"]["64"]["loss_per_seed"]["D_src_full"][0]),
    )
    b_rep = res["stratified_bootstrap_30s"]["full"]["D_src_vs_A_direct"]
    pt, ci, sc_got = _strat_boot(oof["bfull_A_direct_ridge"], oof["bfull_D_src_full"], d3, m3, anc_rids)
    boot_err = max(abs(pt - b_rep["delta"]), abs(ci[0] - b_rep["ci95"][0]), abs(ci[1] - b_rep["ci95"][1]))
    sc_ok = sc_got == b_rep["stratum_counts"]
    _rec("stratified_bootstrap_and_metrics", sc_ok and max(m_err, boot_err) <= 1e-8, {"stratum_counts_ok": sc_ok, "metric_err": m_err, "boot_err": boot_err})

    n_pass = sum(1 for v in checks.values() if v["passed"])
    all_ok = n_pass == len(checks)
    rec = {"schema": "pbb5a-verification-receipt-v1", "zero_production_imports": True, "blind_mode": True, "n_passed": n_pass, "n_total": len(checks), "all_passed": all_ok, "checks": checks}
    if args.receipt_out:
        with open(args.receipt_out, "w") as f:
            json.dump(rec, f, indent=2)
    print(json.dumps({"all_passed": all_ok, "n_passed": n_pass, "n_total": len(checks), "failed": [k for k, v in checks.items() if not v["passed"]]}, indent=2))
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
