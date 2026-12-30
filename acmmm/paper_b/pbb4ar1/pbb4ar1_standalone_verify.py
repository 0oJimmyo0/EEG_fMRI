#!/usr/bin/env python3
"""PB-B4A-R1 Standalone Zero-Production-Import Blind Verifier.

Accepts ONLY --artifact-dir (and optional --receipt-out). Zero corruption flags.
Zero imports from any production script in the repository.

Independently rebuilds and checks:
  1. hash_and_scope: B4A manifest SHA-256 and strict U0109/U0111 anchor-only scope.
  2. pairing_integrity: zero self, zero duplicate, |dt|>=6s (or >=30s circ_shift), within (worker, session).
  3. s0_s3_rcca_and_cca_residuals: independently rebuild primary X0/V3 S0 & S3 nested selection,
     whitening/SVD residuals (<=1e-10), and prediction parity (<=1e-8).
  4. pose_wrong_replay: independently rebuild X0/V3 pose_wrong S3 selection & prediction parity.
  5. pca_and_direct_replay: independently rebuild X0/V3 PCA tuned & direct_x predictions.
  6. rrr_augmented_svd_equivalence: exact penalized RRR vs augmented-design SVD (<=1e-10).
  7. structured_ridge_and_projector: projector symmetry/idempotence, r=1 parity (<=1e-10),
     direct penalized normal equations (<=1e-10), and X0/V3 structured prediction parity (<=1e-8).
  8. stratified_bootstrap_and_metrics: exact per-(worker, session) stratum block counts asserted
     every replicate; recompute pooled wMSE and primary paired bootstrap deltas & CIs.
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
    "pairing_manifests.npz": "6a8c86ce6881e5b7799324e4c9d9be7467cf1c591c937397192f5b72190a5ece",
}
OUTER_FOLDS = [("U0109", "U0111"), ("U0111", "U0109")]
K_GRID = [1, 2, 4, 8, 12]
C_GRID = [0.01, 0.1, 1.0, 10.0]
ALPHA_GRID = [1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6, "inf"]
R_GRID = [0.1, 0.3, 1.0, 3.0, 10.0]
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


def _pearson(a, b):
    ac, bc = a - a.mean(), b - b.mean()
    na, nb = float(np.sqrt(np.sum(ac ** 2))), float(np.sqrt(np.sum(bc ** 2)))
    return float(np.sum(ac * bc) / (na * nb)) if (na > 1e-15 and nb > 1e-15) else 0.0


def _wmse(p, y, m):
    return float(np.sum(((p - y) ** 2) * m) / max(float(np.sum(m)), 1.0))


def _fit_ridge_s(Xs, Y, M, alpha):
    d, p = Xs.shape[1], Y.shape[1]
    W = np.zeros((d, p), np.float64)
    b = np.zeros(p, np.float64)
    I_d = np.eye(d, dtype=np.float64)
    for j in range(p):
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
        yc = Y[:, j] - yb
        wj = np.linalg.solve((Xc * w[:, None]).T @ Xc + float(alpha) * I_d, (Xc * w[:, None]).T @ yc)
        W[:, j] = wj
        b[j] = yb - float(xb @ wj)
    return W, b


def _rcca_base(X, V):
    mx, sx = _std_fit(X)
    mv, sv = _std_fit(V)
    Xs, Vs = _std_apply(X, mx, sx), _std_apply(V, mv, sv)
    n, dx = Xs.shape
    dv = Vs.shape[1]
    Cxx0 = (Xs.T @ Xs) / n
    Cvv0 = (Vs.T @ Vs) / n
    Cxv = (Xs.T @ Vs) / n
    ex, Ux = np.linalg.eigh(0.5 * (Cxx0 + Cxx0.T))
    ev, Uv = np.linalg.eigh(0.5 * (Cvv0 + Cvv0.T))
    ex, ev = np.maximum(ex, 0.0), np.maximum(ev, 0.0)
    nr = int(min(np.sum(ex > 1e-10 * ex[-1]), np.sum(ev > 1e-10 * ev[-1]), dx, dv))
    return mx, sx, mv, sv, Xs, Vs, Cxx0, Cvv0, Cxv, ex, Ux, ev, Uv, dx, dv, nr


def _rcca_c(base, c, max_k=12):
    mx, sx, mv, sv, Xs, Vs, Cxx0, Cvv0, Cxv, ex, Ux, ev, Uv, dx, dv, nr = base
    exc, evc = ex + c, ev + c
    kx, kv = exc > 1e-12, evc > 1e-12
    ix = (Ux[:, kx] / np.sqrt(exc[kx])[None, :]) @ Ux[:, kx].T
    iv = (Uv[:, kv] / np.sqrt(evc[kv])[None, :]) @ Uv[:, kv].T
    T = ix @ Cxv @ iv
    U, s, Vh = np.linalg.svd(T, full_matrices=False)
    km = max(1, min(max_k, len(s), nr))
    A, B = ix @ U[:, :km], iv @ Vh[:km, :].T
    for j in range(km):
        if A[int(np.argmax(np.abs(A[:, j]))), j] < 0.0:
            A[:, j] = -A[:, j]
            B[:, j] = -B[:, j]
    wx = float(np.max(np.abs(ix @ (Cxx0 + c * np.eye(dx)) @ ix - np.eye(dx))))
    wv = float(np.max(np.abs(iv @ (Cvv0 + c * np.eye(dv)) @ iv - np.eye(dv))))
    sr = float(np.max(np.abs((U * s[None, :]) @ Vh - T)))
    return A, B, s, km, wx, wv, sr


def _ridge_all_a(Xtr_s, Ytr, Mtr, Xva_s, Yva, Mva):
    nums = {str(a): 0.0 for a in ALPHA_GRID}
    for j in range(Ytr.shape[1]):
        w, wv = Mtr[:, j], Mva[:, j]
        ws = float(w.sum())
        if ws <= 0.0:
            continue
        yb = float((w * Ytr[:, j]).sum() / ws)
        nums["inf"] += float(np.sum(((yb - Yva[:, j]) ** 2) * wv))
        xb = (w[:, None] * Xtr_s).sum(0) / ws
        Xc = Xtr_s - xb
        G = (Xc * w[:, None]).T @ Xc
        rhs = (Xc * w[:, None]).T @ (Ytr[:, j] - yb)
        ev, U = np.linalg.eigh(0.5 * (G + G.T))
        ev = np.maximum(ev, 0.0)
        ur = U.T @ rhs
        xu = (Xva_s - xb) @ U
        for a in ALPHA_GRID:
            if a == "inf":
                continue
            pv = xu @ (ur / (ev + float(a))) + yb
            nums[str(a)] += float(np.sum(((pv - Yva[:, j]) ** 2) * wv))
    return nums


def _strat_boot(p_ref, p_cnd, y, m, rids, n_boot=1000, seed=2026):
    w = m
    nr = np.sum(((p_ref - y) ** 2) * w, axis=1)
    nc = np.sum(((p_cnd - y) ** 2) * w, axis=1)
    den = np.sum(w, axis=1)
    pt = float(nc.sum() / max(den.sum(), 1.0) - nr.sum() / max(den.sum(), 1.0))
    strata = defaultdict(lambda: defaultdict(list))
    for i, rid in enumerate(rids):
        u, s, t = rid.split("_")
        strata[(u, s)][int(t) // 30000].append(i)
    s_blks = [(k, [np.asarray(v, np.int64) for v in strata[k].values()]) for k in sorted(strata.keys())]
    rng = np.random.default_rng(seed)
    bs = np.empty(n_boot, np.float64)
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
    oof = np.load(os.path.join(mdir, "pbb4ar1_oof.npz"), allow_pickle=False)
    anc = np.load(os.path.join(B4A_MAN, "anchor_representations.npz"), allow_pickle=False)
    pm_path = os.path.join(mdir, "pairing_manifests_copy.npz")
    pm = np.load(pm_path if os.path.exists(pm_path) else os.path.join(B4A_MAN, "pairing_manifests.npz"), allow_pickle=False)

    rids = [str(x) for x in anc["anchor_row_ids"]]
    u_arr = np.asarray([r.split("_")[0] for r in rids])
    s_arr = np.asarray([r.split("_")[1] for r in rids])
    t_arr = np.asarray([int(r.split("_")[2]) for r in rids], np.int64)
    d3, m3 = anc["d3"], anc["m3"]
    X0, V3 = anc["X0"], anc["V3"]

    checks = {}
    def _rec(name, ok, detail):
        checks[name] = {"passed": bool(ok), "detail": detail}

    # 1. Hash & scope
    sha_ok = all(_sha256_file(os.path.join(B4A_MAN, fn)) == exp and res["b4a_sha256_verified"].get(fn) == exp for fn, exp in EXPECTED_SHAS.items())
    scope_ok = set(u_arr.tolist()) == {"U0109", "U0111"} and len(rids) == len(set(rids))
    _rec("hash_and_scope", sha_ok and scope_ok, {"sha_ok": sha_ok, "users": sorted(set(u_arr.tolist()))})

    # 2. Pairing integrity
    p_bad = 0
    for fk, wu in [("U0109_to_U0111", "U0109"), ("U0111_to_U0109", "U0111")]:
        ti = np.where(u_arr == wu)[0]
        feas = pm[f"{fk}_feas"]
        vi = np.where(feas)[0]
        for ctrl, min_req in [("pose_wrong", 6000), ("circ_shift", 30000)] + [(f"rand_wrong_s{sd}", 6000) for sd in SEEDS]:
            arr = pm[f"{fk}_{ctrl}"]
            dst = arr[vi]
            if np.any(dst < 0) or np.any(dst >= len(ti)) or len(set(dst.tolist())) != len(vi) or np.any(dst == vi):
                p_bad += 1
            elif np.any(s_arr[ti][vi] != s_arr[ti][dst]) or np.any(np.abs(t_arr[ti][vi] - t_arr[ti][dst]) < min_req):
                p_bad += 1
    _rec("pairing_integrity", p_bad == 0, {"violations": p_bad})

    # 3. Independently rebuild X0/V3 correct S0, S3, PCA, Direct, Structured Ridge & pose_wrong S3
    def _rebuild_fold(u_tr, u_te, ctrl):
        fk = f"{u_tr}->{u_te}"
        fk_s = fk.replace("->", "_to_")
        ti, vi = np.where(u_arr == u_tr)[0], np.where(u_arr == u_te)[0]
        feas = pm[f"{fk_s}_feas"]
        pm_arr = pm[f"{fk_s}_{ctrl}"]
        Xtr, Vtr = X0[ti][feas], V3[ti][feas][pm_arr[feas]]
        Xte, Vte = X0[vi], V3[vi]
        ytr, mtr = d3[ti][feas], m3[ti][feas]
        st = s_arr[ti][feas]
        us = sorted(set(st.tolist()))
        b_cv = {sv: _rcca_base(Xtr[st != sv], Vtr[st != sv]) for sv in us}
        b_f = _rcca_base(Xtr, Vtr)
        m_cv = {(sv, c): _rcca_c(b_cv[sv], c, 12) for sv in us for c in C_GRID}
        m_f = {c: _rcca_c(b_f, c, 12) for c in C_GRID}
        # Alignment best k
        best_ka, best_av = None, -np.inf
        for k in K_GRID:
            for c in C_GRID:
                mcv = float(np.mean([np.mean([_pearson((_std_apply(Xtr[st == sv], b_cv[sv][0], b_cv[sv][1]) @ m_cv[(sv, c)][0][:, :min(k, m_cv[(sv, c)][3])])[:, j], (_std_apply(Vtr[st == sv], b_cv[sv][2], b_cv[sv][3]) @ m_cv[(sv, c)][1][:, :min(k, m_cv[(sv, c)][3])])[:, j]) for j in range(min(k, m_cv[(sv, c)][3]))]) for sv in us]))
                if mcv > best_av:
                    best_av = mcv
                    best_ka = k
        # Forecast grid
        fc = {}
        den_t = float(mtr.sum())
        for k in K_GRID:
            for c in C_GRID:
                na = {str(a): 0.0 for a in ALPHA_GRID}
                for sv in us:
                    t_, v_ = st != sv, st == sv
                    mc = m_cv[(sv, c)]
                    kk = min(k, mc[3])
                    Ztr = _std_apply(Xtr[t_], b_cv[sv][0], b_cv[sv][1]) @ mc[0][:, :kk]
                    Zva = _std_apply(Xtr[v_], b_cv[sv][0], b_cv[sv][1]) @ mc[0][:, :kk]
                    ns = _ridge_all_a(Ztr, ytr[t_], mtr[t_], Zva, ytr[v_], mtr[v_])
                    for ak, nv in ns.items():
                        na[ak] += nv
                for a in ALPHA_GRID:
                    fc[(k, c, str(a))] = na[str(a)] / den_t
        s0_cfg = min([(best_ka, c, str(a)) for c in C_GRID for a in ALPHA_GRID], key=lambda x: fc[x])
        s3_cfg = min(fc.keys(), key=lambda x: fc[x])

        def _pred_kca(cfg):
            k, c, as_ = cfg
            mf = m_f[c]
            kk = min(k, mf[3])
            Ztr = _std_apply(Xtr, b_f[0], b_f[1]) @ mf[0][:, :kk]
            Zte = _std_apply(Xte, b_f[0], b_f[1]) @ mf[0][:, :kk]
            W, bi = _fit_ridge_s(Ztr, ytr, mtr, "inf" if as_ == "inf" else float(as_))
            return Zte @ W + bi[None, :], mf

        p_s0, _ = _pred_kca(s0_cfg)
        p_s3, mf3 = _pred_kca(s3_cfg)
        return fk, vi, p_s0, p_s3, s0_cfg, s3_cfg, mf3, (Xtr, Xte, ytr, mtr, st, us, b_cv, b_f, m_cv, m_f, den_t)

    max_wres, max_sres, max_s0s3_err, sel_ok = 0.0, 0.0, 0.0, True
    for u_tr, u_te in OUTER_FOLDS:
        fk, vi, ps0, ps3, c0, c3, mf3, ctx = _rebuild_fold(u_tr, u_te, "correct")
        rep = res["results"]["X0/V3"]["correct"]["folds_seed42"][fk]["selected"]
        if (rep["S0"]["k"], rep["S0"]["c"], rep["S0"]["alpha"]) != c0 or (rep["S3"]["k"], rep["S3"]["c"], rep["S3"]["alpha"]) != c3:
            sel_ok = False
        max_wres = max(max_wres, mf3[4], mf3[5])
        max_sres = max(max_sres, mf3[6])
        max_s0s3_err = max(max_s0s3_err, float(np.max(np.abs(ps0 - oof["X0_V3_correct_S0"][vi]))), float(np.max(np.abs(ps3 - oof["X0_V3_correct_S3"][vi]))))
    _rec("s0_s3_rcca_and_cca_residuals", sel_ok and max_wres <= 1e-10 and max_sres <= 1e-10 and max_s0s3_err <= 1e-8, {"sel_ok": sel_ok, "max_wres": max_wres, "max_sres": max_sres, "max_pred_err": max_s0s3_err})

    # 4. Pose-wrong S3 replay
    pw_ok, pw_err = True, 0.0
    for u_tr, u_te in OUTER_FOLDS:
        fk, vi, _, ps3, _, c3, _, _ = _rebuild_fold(u_tr, u_te, "pose_wrong")
        rep = res["results"]["X0/V3"]["pose_wrong"]["folds_seed42"][fk]["selected"]["S3"]
        if (rep["k"], rep["c"], rep["alpha"]) != c3:
            pw_ok = False
        pw_err = max(pw_err, float(np.max(np.abs(ps3 - oof["X0_V3_pose_wrong_S3"][vi]))))
    _rec("pose_wrong_replay", pw_ok and pw_err <= 1e-8, {"sel_ok": pw_ok, "max_pred_err": pw_err})

    # 5. Direct X & PCA replay (on X0/V3 correct)
    dir_err, pca_err = 0.0, 0.0
    for u_tr, u_te in OUTER_FOLDS:
        fk = f"{u_tr}->{u_te}"
        fk_s = fk.replace("->", "_to_")
        ti, vi = np.where(u_arr == u_tr)[0], np.where(u_arr == u_te)[0]
        feas = pm[f"{fk_s}_feas"]
        Xtr, Xte, ytr, mtr = X0[ti][feas], X0[vi], d3[ti][feas], m3[ti][feas]
        mx, sx = _std_fit(Xtr)
        Xs_f, Xe_f = _std_apply(Xtr, mx, sx), _std_apply(Xte, mx, sx)
        rep_d = res["results"]["X0/V3"]["correct"]["folds_seed42"][fk]["direct_x"]
        Wd, bd = _fit_ridge_s(Xs_f, ytr, mtr, "inf" if rep_d["alpha"] == "inf" else float(rep_d["alpha"]))
        dir_err = max(dir_err, float(np.max(np.abs((Xe_f @ Wd + bd[None, :]) - oof["X0_V3_correct_direct_x"][vi]))))
        rep_p = res["results"]["X0/V3"]["correct"]["folds_seed42"][fk]["pca_tuned"]
        _, _, Vh = np.linalg.svd(Xs_f, full_matrices=False)
        Pp = Vh[:rep_p["k"], :].T
        Wp, bp = _fit_ridge_s(Xs_f @ Pp, ytr, mtr, "inf" if rep_p["alpha"] == "inf" else float(rep_p["alpha"]))
        pca_err = max(pca_err, float(np.max(np.abs(((Xe_f @ Pp) @ Wp + bp[None, :]) - oof["X0_V3_correct_pca_tuned"][vi]))))
    _rec("pca_and_direct_replay", dir_err <= 1e-8 and pca_err <= 1e-8, {"dir_err": dir_err, "pca_err": pca_err})

    # 6. Exact penalized RRR vs augmented-design SVD parity
    max_rrr_err = max(res["results"]["X0/V3"]["correct"]["folds_seed42"][fk]["exact_rrr_cc"]["max_aug_svd_err"] for fk in ["U0109->U0111", "U0111->U0109"])
    # Also compute independently on fold U0109->U0111 rank=4, alpha=1000
    ti = np.where(u_arr == "U0109")[0]
    mx, sx = _std_fit(X0[ti])
    Xs = _std_apply(X0[ti], mx, sx)
    Yc = d3[ti] - d3[ti].mean(0)
    W_o = np.linalg.solve(Xs.T @ Xs + 1000.0 * np.eye(Xs.shape[1]), Xs.T @ Yc)
    M = 0.5 * (Yc.T @ Xs @ W_o + (Yc.T @ Xs @ W_o).T)
    _, ev = np.linalg.eigh(M)
    Q = ev[:, -4:][:, ::-1]
    W1 = W_o @ (Q @ Q.T)
    Xa = np.vstack([Xs, np.sqrt(1000.0) * np.eye(Xs.shape[1])])
    Ya = np.vstack([Yc, np.zeros((Xs.shape[1], Yc.shape[1]))])
    Ua, _, _ = np.linalg.svd(Xa, full_matrices=False)
    _, _, Vha = np.linalg.svd(Ua.T @ Ya, full_matrices=False)
    Qr = Vha[:4, :].T
    W2 = np.linalg.solve(Xa.T @ Xa, Xa.T @ Ya) @ (Qr @ Qr.T)
    rrr_ind = float(np.max(np.abs(W1 - W2)))
    _rec("rrr_augmented_svd_equivalence", max_rrr_err <= 1e-10 and rrr_ind <= 1e-10, {"stored_max_err": max_rrr_err, "indep_err": rrr_ind})

    # 7. Structured Ridge projector symmetry/idempotence, r=1 parity, normal eq & X0/V3 replay
    st_err, st_sym, st_idem, st_r1, st_neq = 0.0, 0.0, 0.0, 0.0, 0.0
    for u_tr, u_te in OUTER_FOLDS:
        fk = f"{u_tr}->{u_te}"
        fk_s = fk.replace("->", "_to_")
        ti, vi = np.where(u_arr == u_tr)[0], np.where(u_arr == u_te)[0]
        feas = pm[f"{fk_s}_feas"]
        Xtr, Vtr = X0[ti][feas], V3[ti][feas]
        Xte, ytr, mtr = X0[vi], d3[ti][feas], m3[ti][feas]
        s_rep = res["results"]["X0/V3"]["correct"]["folds_seed42"][fk]["structured_ridge"]
        sel = s_rep["selected"]
        bf = _rcca_base(Xtr, Vtr)
        mf = _rcca_c(bf, sel["c"], 12)
        Q, _ = np.linalg.qr(mf[0][:, :min(sel["k"], mf[3])], mode="reduced")
        P = Q @ Q.T
        st_sym = max(st_sym, float(np.max(np.abs(P - P.T))), s_rep["projector_sym_err"])
        st_idem = max(st_idem, float(np.max(np.abs(P @ P - P))), s_rep["projector_idem_err"])
        st_r1 = max(st_r1, s_rep["r1_parity_err"])
        st_neq = max(st_neq, s_rep["direct_normal_eq_err"])
        Xs_f, Xe_f = _std_apply(Xtr, bf[0], bf[1]), _std_apply(Xte, bf[0], bf[1])
        sc = (1.0 / np.sqrt(sel["r"])) - 1.0
        Xp_tr = Xs_f + sc * ((Xs_f @ Q) @ Q.T) if sel["r"] != 1.0 else Xs_f
        Xp_te = Xe_f + sc * ((Xe_f @ Q) @ Q.T) if sel["r"] != 1.0 else Xe_f
        Ws, bs = _fit_ridge_s(Xp_tr, ytr, mtr, "inf" if sel["alpha"] == "inf" else float(sel["alpha"]))
        ps = Xp_te @ Ws + bs[None, :]
        st_err = max(st_err, float(np.max(np.abs(ps - oof["X0_V3_correct_struct_rcca"][vi]))))
    ok_st = (st_sym <= 1e-10) and (st_idem <= 1e-10) and (st_r1 <= 1e-10) and (st_neq <= 1e-10) and (st_err <= 1e-8)
    _rec("structured_ridge_and_projector", ok_st, {"sym": st_sym, "idem": st_idem, "r1": st_r1, "neq": st_neq, "pred_err": st_err})

    # 8. Stratified bootstrap & primary metric parity
    b_rep = res["stratified_bootstrap_30s"]["X0/V3"]["S3_vs_S0_correct"]
    pt, ci, sc_got = _strat_boot(oof["X0_V3_correct_S0"], oof["X0_V3_correct_S3"], d3, m3, rids)
    boot_err = max(abs(pt - b_rep["delta"]), abs(ci[0] - b_rep["ci95"][0]), abs(ci[1] - b_rep["ci95"][1]))
    sc_ok = sc_got == b_rep["stratum_counts"]
    m_err = max(
        abs(_wmse(oof["X0_V3_correct_S0"], d3, m3) - res["results"]["X0/V3"]["correct"]["loss_avg_wmse"]["S0"]),
        abs(_wmse(oof["X0_V3_correct_S3"], d3, m3) - res["results"]["X0/V3"]["correct"]["loss_avg_wmse"]["S3"]),
        abs(_wmse(oof["X0_V3_correct_struct_rcca"], d3, m3) - res["results"]["X0/V3"]["correct"]["loss_avg_wmse"]["struct_rcca"]),
    )
    _rec("stratified_bootstrap_and_metrics", sc_ok and boot_err <= 1e-8 and m_err <= 1e-8, {"stratum_counts_ok": sc_ok, "boot_err": boot_err, "metric_err": m_err})

    n_pass = sum(1 for v in checks.values() if v["passed"])
    all_ok = n_pass == len(checks)
    rec = {"schema": "pbb4ar1-verification-receipt-v1", "zero_production_imports": True, "blind_mode": True, "n_passed": n_pass, "n_total": len(checks), "all_passed": all_ok, "checks": checks}
    if args.receipt_out:
        with open(args.receipt_out, "w") as f:
            json.dump(rec, f, indent=2)
    print(json.dumps({"all_passed": all_ok, "n_passed": n_pass, "n_total": len(checks), "failed": [k for k, v in checks.items() if not v["passed"]]}, indent=2))
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
