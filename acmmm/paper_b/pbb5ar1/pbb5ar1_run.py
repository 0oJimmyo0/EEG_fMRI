#!/usr/bin/env python3
"""PB-B5A-R1 — Candidate 2 Failure ID & Predictive Motion-Prior Feasibility (CPU-only, float64).

Strictly anchors U0109/U0111 and visual source U0101/U0102/U0104 only.
Zero U02, zero sealed, zero GPU. Exact cached spectral solvers throughout.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from collections import defaultdict

import numpy as np

THIS = os.path.dirname(os.path.abspath(__file__))
PRIV_EX = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb1/extracted"
B4A_MAN = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb4a/manifests"
B5A_MAN = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb5a/manifests"
PRIV_OUT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb5ar1"
MAN_DIR = os.path.join(PRIV_OUT, "manifests")
os.makedirs(MAN_DIR, exist_ok=True)

EXPECTED_SHAS = {
    os.path.join(B4A_MAN, "anchor_representations.npz"): "80a66664a2f1d2bc1abffccda5c3c7d3729eb469fe66c2edf278495010df3a9b",
    os.path.join(B4A_MAN, "task1_frozen_maps.npz"): "c61771f366bc4602b781bda2a61a3ce7cf378a1251fb6101bf8243f66ee85cdc",
}
SRC_USERS = ["U0101", "U0102", "U0104"]
ANCHOR_USERS = ["U0109", "U0111"]
OUTER_FOLDS = [("U0109", "U0111"), ("U0111", "U0109")]
UB_IDX = [5, 6, 7, 8, 9, 10]
JOINT_NAMES = ["l_sh", "r_sh", "l_el", "r_el", "l_wr", "r_wr"]
MIN_CONF = 0.1
D_Y = 12
TAU_GRID = [0.0, 0.25, 0.5, 0.75, 0.9, 0.99]
ALPHA_GRID = [1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6, "inf"]
PCA_HIST = [1, 2, 4, 8, 12]
PCA_EXP = [1, 2, 4, 8, 12, 24, 48, 80, 160]
BUDGETS = [64, 256, 1024, "full"]
SEEDS = [42, 1027, 3407, 67, 666]


def _sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _r(d):
    if isinstance(d, dict):
        return {k: _r(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [_r(x) for x in d]
    if isinstance(d, (np.floating, float)):
        v = float(d)
        if not np.isfinite(v):
            return None
        return v if (v != 0.0 and abs(v) < 1e-3) else round(v, 6)
    if isinstance(d, (np.integer,)):
        return int(d)
    if isinstance(d, (np.bool_,)):
        return bool(d)
    return d


def _std_fit(X):
    mu = X.mean(0)
    sd = np.where(X.std(0) > 1e-12, X.std(0), 1.0)
    return mu, sd


def _std_apply(X, mu, sd):
    return (np.asarray(X, np.float64) - mu) / sd


def _wmse(p, y, m):
    return float(np.sum(((p - y) ** 2) * m) / max(float(np.sum(m)), 1.0))


def _pearson(a, b):
    ac, bc = a - a.mean(), b - b.mean()
    na, nb = float(np.sqrt(np.sum(ac ** 2))), float(np.sqrt(np.sum(bc ** 2)))
    return float(np.sum(ac * bc) / (na * nb)) if (na > 1e-15 and nb > 1e-15) else 0.0


def _eff_rank(ev):
    e = np.maximum(ev, 0.0)
    s = float(e.sum())
    if s <= 1e-30:
        return 0.0
    p = e / s
    return float(np.exp(-np.sum(p * np.log(np.maximum(p, 1e-30)))))


def _cov_sym(Y):
    S = np.cov(Y.T, ddof=1)
    return 0.5 * (S + S.T)


def _cov_summary(S):
    ev, _ = np.linalg.eigh(0.5 * (S + S.T))
    ev = np.maximum(ev[::-1], 0.0)
    tot = float(ev.sum())
    cum = np.cumsum(ev) / max(tot, 1e-30)
    return {
        "trace": tot,
        "eff_rank": _eff_rank(ev),
        "eigenvalues": [float(x) for x in ev],
        "top_k": {str(k): float(cum[k - 1]) for k in [1, 2, 4, 6, 8, 12]},
        "per_dir_var": [float(x) for x in np.diag(S)],
    }


def _cov_cos(A, B):
    return float(np.sum(A * B) / max(np.linalg.norm(A, "fro") * np.linalg.norm(B, "fro"), 1e-30))


def _make_K(S, tau):
    Ss = 0.5 * (S + S.T)
    tr = float(np.trace(Ss))
    if tr <= 1e-30:
        return np.eye(D_Y, dtype=np.float64)
    return (1.0 - tau) * np.eye(D_Y, dtype=np.float64) + tau * (Ss / (tr / D_Y))


def _rand_rot_cov(S, seed):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((D_Y, D_Y)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    Sr = Q @ S @ Q.T
    return 0.5 * (Sr + Sr.T)


# ============================================================
# Exact K-prior Spectral & Coupled Solvers
# ============================================================
def _all_masks_same(M):
    return bool(np.all(M == M[:, :1]))


def _prep_spec_x(Xs, Y, m_col):
    ws = float(m_col.sum())
    xb = (m_col[:, None] * Xs).sum(0) / ws
    yb = (m_col[:, None] * Y).sum(0) / ws
    Xc, Yc = Xs - xb, Y - yb
    G = (Xc * m_col[:, None]).T @ Xc
    gam, U = np.linalg.eigh(0.5 * (G + G.T))
    return xb, yb, np.maximum(gam, 0.0), U, U.T @ ((Xc * m_col[:, None]).T @ Yc)


def _prep_spec_k(K):
    lam, Q = np.linalg.eigh(0.5 * (K + K.T))
    return np.maximum(lam, 1e-15), Q


def _solve_spec(xb, yb, gam, U, UtXtY, lam, Q, alpha):
    C = UtXtY @ Q
    Wt = (C * lam[None, :]) / (gam[:, None] * lam[None, :] + alpha)
    W = (U @ Wt) @ Q.T
    return W, yb - xb @ W


def _fit_coupled(Xs, Y, M, K, alpha):
    dx, d = Xs.shape[1], Y.shape[1]
    Ki = np.linalg.inv(0.5 * (K + K.T))
    xbs, ybs = np.zeros((d, dx)), np.zeros(d)
    A = np.zeros((d * dx, d * dx))
    rhs = np.zeros(d * dx)
    I_d = np.eye(dx, dtype=np.float64)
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
            A[j * dx:(j + 1) * dx, l * dx:(l + 1) * dx] += (alpha * Ki[j, l]) * I_d
    W = np.linalg.solve(A, rhs).reshape(d, dx).T
    return W, ybs - np.sum(xbs * W.T, axis=1)


def _fit_kprior(Xs, Y, M, K, alpha):
    if alpha == "inf":
        yb = (M * Y).sum(0) / np.maximum(M.sum(0), 1.0)
        return np.zeros((Xs.shape[1], Y.shape[1]), np.float64), yb
    if _all_masks_same(M):
        sp = _prep_spec_x(Xs, Y, M[:, 0])
        lk, Qk = _prep_spec_k(K)
        return _solve_spec(*sp, lk, Qk, float(alpha))
    return _fit_coupled(Xs, Y, M, K, float(alpha))


def _fit_ord_ridge_masked(Xtr, Ytr, Mtr, alpha):
    mu, sd = _std_fit(Xtr)
    Xs = _std_apply(Xtr, mu, sd)
    dx, d = Xs.shape[1], Ytr.shape[1]
    W = np.zeros((dx, d))
    b = np.zeros(d)
    I_d = np.eye(dx, dtype=np.float64)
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
        wj = np.linalg.solve((Xc * w[:, None]).T @ Xc + float(alpha) * I_d, (Xc * w[:, None]).T @ (Ytr[:, j] - yb))
        W[:, j], b[j] = wj, yb - float(xb @ wj)
    return mu, sd, W, b


def _pred_ord(mdl, X):
    mu, sd, W, b = mdl
    return _std_apply(X, mu, sd) @ W + b[None, :]


def _fit_prior_surface(Xtr, Ytr, Mtr, Xte, Yte, Mte, st, S_fixed=None, inner_cov_fn=None, is_tau0=False):
    """Evaluate FULL alpha x tau surface (inner CV & outer MSE) reusing cached spectral decompositions."""
    us = sorted(set(st.tolist()))
    taus = [0.0] if is_tau0 else TAU_GRID
    den_in = float(Mtr.sum())
    den_out = float(Mte.sum())

    # Outer full-train standardization & spectral
    muf, sdf = _std_fit(Xtr)
    Xsf, Xef = _std_apply(Xtr, muf, sdf), _std_apply(Xte, muf, sdf)
    sp_out = _prep_spec_x(Xsf, Ytr, Mtr[:, 0]) if _all_masks_same(Mtr) else None
    yb_inf_out = (Mtr * Ytr).sum(0) / np.maximum(Mtr.sum(0), 1.0)
    out_inf = float(np.sum(((yb_inf_out[None, :] - Yte) ** 2) * Mte)) / max(den_out, 1.0)

    # Inner fold cache
    in_cache = []
    in_inf_num = 0.0
    for sv in us:
        ti, vi = st != sv, st == sv
        mu, sd = _std_fit(Xtr[ti])
        Xsi, Xsv = _std_apply(Xtr[ti], mu, sd), _std_apply(Xtr[vi], mu, sd)
        sp_i = _prep_spec_x(Xsi, Ytr[ti], Mtr[ti][:, 0]) if _all_masks_same(Mtr[ti]) else None
        Sf_i = inner_cov_fn(Ytr[ti], Mtr[ti]) if inner_cov_fn is not None else S_fixed
        in_cache.append((Xsi, Xsv, Ytr[ti], Ytr[vi], Mtr[ti], Mtr[vi], sp_i, Sf_i))
        ybi = (Mtr[ti] * Ytr[ti]).sum(0) / np.maximum(Mtr[ti].sum(0), 1.0)
        in_inf_num += float(np.sum(((ybi[None, :] - Ytr[vi]) ** 2) * Mtr[vi]))
    in_inf = in_inf_num / max(den_in, 1.0)

    Sf_out = inner_cov_fn(Ytr, Mtr) if inner_cov_fn is not None else S_fixed

    in_surf = np.empty((len(taus), len(ALPHA_GRID)), np.float64)
    out_surf = np.empty((len(taus), len(ALPHA_GRID)), np.float64)
    best_cfg, best_in = None, np.inf
    fixed_tau_sel = {}

    for ti_idx, tau in enumerate(taus):
        # Precompute K eigendecomp per inner fold if inner_cov_fn else once
        if inner_cov_fn is not None:
            Ks_in = [_prep_spec_k(_make_K(c[7], tau)) for c in in_cache]
            K_out_raw = _make_K(Sf_out, tau)
            lk_o, Qk_o = _prep_spec_k(K_out_raw)
        else:
            K_fix = _make_K(S_fixed, tau)
            lk_f, Qk_f = _prep_spec_k(K_fix)
            Ks_in = [(lk_f, Qk_f)] * len(in_cache)
            K_out_raw = K_fix
            lk_o, Qk_o = lk_f, Qk_f

        ft_best_a, ft_best_in = None, np.inf
        for ai_idx, a in enumerate(ALPHA_GRID):
            if a == "inf":
                lv_in, lv_out = in_inf, out_inf
            else:
                af = float(a)
                num_in = 0.0
                for ci, (Xsi, Xsv, Yti, Yvi, Mti, Mvi, sp_i, Sf_i) in enumerate(in_cache):
                    if sp_i is not None:
                        Wi, bi = _solve_spec(*sp_i, *Ks_in[ci], af)
                    else:
                        Wi, bi = _fit_coupled(Xsi, Yti, Mti, _make_K(Sf_i, tau), af)
                    num_in += float(np.sum(((Xsv @ Wi + bi[None, :] - Yvi) ** 2) * Mvi))
                lv_in = num_in / max(den_in, 1.0)
                if sp_out is not None:
                    Wo, bo = _solve_spec(*sp_out, lk_o, Qk_o, af)
                else:
                    Wo, bo = _fit_coupled(Xsf, Ytr, Mtr, K_out_raw, af)
                lv_out = float(np.sum(((Xef @ Wo + bo[None, :] - Yte) ** 2) * Mte)) / max(den_out, 1.0)
            in_surf[ti_idx, ai_idx] = lv_in
            out_surf[ti_idx, ai_idx] = lv_out
            if lv_in < ft_best_in:
                ft_best_in = lv_in
                ft_best_a = (ai_idx, str(a), lv_out)
            if lv_in < best_in:
                best_in = lv_in
                best_cfg = (tau, str(a), lv_out, ti_idx, ai_idx)
        fixed_tau_sel[str(tau)] = {"alpha": ft_best_a[1], "inner_wmse": float(ft_best_in), "outer_wmse": float(ft_best_a[2])}

    bt, ba, bout, bti, bai = best_cfg
    if ba == "inf":
        pred_sel = np.broadcast_to(yb_inf_out, (len(Xte), D_Y)).copy()
    else:
        Kf = _make_K(Sf_out, bt)
        Wf, bf = _fit_kprior(Xsf, Ytr, Mtr, Kf, float(ba))
        pred_sel = Xef @ Wf + bf[None, :]

    # Outer oracle (descriptive only!)
    oi_t, oi_a = np.unravel_index(int(np.argmin(out_surf)), out_surf.shape)
    return pred_sel, {
        "selected": {"tau": float(bt), "alpha": ba, "inner_wmse": float(best_in), "outer_wmse": float(bout)},
        "fixed_tau_train_alpha": fixed_tau_sel,
        "outer_oracle_descriptive": {"tau": float(taus[oi_t]), "alpha": str(ALPHA_GRID[oi_a]), "outer_wmse": float(out_surf[oi_t, oi_a])},
        "in_surf": in_surf,
        "out_surf": out_surf,
    }


def _fit_pca_cv(Xtr, Ytr, Mtr, Xte, st, k_grid):
    us = sorted(set(st.tolist()))
    den_in = float(Mtr.sum())
    # Cache inner SVDs
    in_svds = []
    for sv in us:
        ti, vi = st != sv, st == sv
        mu, sd = _std_fit(Xtr[ti])
        Xsi, Xsv = _std_apply(Xtr[ti], mu, sd), _std_apply(Xtr[vi], mu, sd)
        _, _, Vh = np.linalg.svd(Xsi, full_matrices=False)
        in_svds.append((Xsi, Xsv, Ytr[ti], Ytr[vi], Mtr[ti], Mtr[vi], Vh.T))
    best, best_l = None, np.inf
    for k in k_grid:
        kk = min(k, Xtr.shape[1], max(len(Xtr) - 2, 1))
        if kk < 1:
            continue
        for a in ALPHA_GRID:
            num = 0.0
            for Xsi, Xsv, Yti, Yvi, Mti, Mvi, P_all in in_svds:
                P_ = P_all[:, :min(kk, P_all.shape[1])]
                Wp, bp = _fit_kprior(Xsi @ P_, Yti, Mti, np.eye(D_Y), "inf" if a == "inf" else float(a))
                num += float(np.sum((((Xsv @ P_) @ Wp + bp[None, :]) - Yvi) ** 2 * Mvi))
            lv = num / max(den_in, 1.0)
            if lv < best_l:
                best_l = lv
                best = (kk, str(a))
    bk, ba = best
    muf, sdf = _std_fit(Xtr)
    Xsf, Xef = _std_apply(Xtr, muf, sdf), _std_apply(Xte, muf, sdf)
    _, _, Vhf = np.linalg.svd(Xsf, full_matrices=False)
    Pf = Vhf[:min(bk, Vhf.shape[0]), :].T
    Wf, bf = _fit_kprior(Xsf @ Pf, Ytr, Mtr, np.eye(D_Y), "inf" if ba == "inf" else float(ba))
    return (Xef @ Pf) @ Wf + bf[None, :], {"k": int(bk), "alpha": ba, "inner_wmse": float(best_l)}


# ============================================================
# Extract 1s & 3s displacements from raw OpenPack (same anchor obs & causal 3s context)
# ============================================================
def _extract_1s_3s(rids: list[str], require_d3_match: np.ndarray | None = None):
    by_us = defaultdict(list)
    for i, rid in enumerate(rids):
        u, s, t = rid.split("_")
        by_us[(u, s)].append((i, int(t)))
    d1 = np.zeros((len(rids), D_Y), np.float64)
    m1 = np.zeros((len(rids), D_Y), np.float64)
    d3 = np.zeros((len(rids), D_Y), np.float64)
    m3 = np.zeros((len(rids), D_Y), np.float64)
    for (u, s), items in sorted(by_us.items()):
        kp_p = os.path.join(PRIV_EX, u, "kinect", "2d-kpt", "mmpose-hrnet-w48-posetrack18-384x288-posewarper-stage2", "single", f"{s}.json")
        anns = json.load(open(kp_p))["annotations"]
        ts_l, kp_l, bb_l = [], [], []
        for a in anns:
            t = int(a["image_id"])
            kps = np.asarray(a["keypoints"], np.float64)
            bb = np.asarray(a["bbox"], np.float64)
            if kps.shape == (17, 3) and bb.shape == (4,) and bb[2] > 1.0 and bb[3] > 1.0:
                ts_l.append(t)
                kp_l.append(kps)
                bb_l.append(bb)
        o = np.argsort(ts_l)
        ts_a = np.asarray(ts_l, np.int64)[o]
        kp_a = np.asarray(kp_l, np.float64)[o]
        bb_a = np.asarray(bb_l, np.float64)[o]

        def _seq(t0, t1, n_f, ao=None, asc=None):
            i0 = int(np.searchsorted(ts_a, t0, "left"))
            i1 = int(np.searchsorted(ts_a, t1, "left"))
            ts, kp, bb = ts_a[i0:i1], kp_a[i0:i1], bb_a[i0:i1]
            xy, conf = kp[:, :, :2], kp[:, :, 2]
            msh = 0.5 * (xy[:, 5, :] + xy[:, 6, :])
            mhp = 0.5 * (xy[:, 11, :] + xy[:, 12, :])
            scales = np.maximum(np.linalg.norm(msh - mhp, axis=1), 0.05 * np.maximum(bb[:, 3], 1.0))
            ou = mhp[-1] if ao is None else ao
            su = float(scales[-1]) if asc is None else float(asc)
            g = t0 + 100 * np.arange(n_f)
            idx = np.clip(np.searchsorted(ts, g, "left"), 0, len(ts) - 1)
            ip = np.maximum(idx - 1, 0)
            idx = np.where(np.abs(ts[ip] - g) < np.abs(ts[idx] - g), ip, idx)
            valid = (np.abs(ts[idx] - g) <= 250.0).astype(np.float64)
            xr = np.clip((xy[idx] - ou[None, None, :]) / max(su, 1e-4), -5.0, 5.0)
            cf = np.clip(conf[idx], 0.0, 1.0)
            return xr[:, UB_IDX, :], (cf[:, UB_IDX] >= MIN_CONF) & (valid[:, None] > 0.5), ou, su

        def _disp(cx, cm, fx, fm):
            cp = np.zeros((6, 2))
            cok = np.zeros(6, bool)
            d = np.zeros((6, 2))
            jm = np.zeros(6)
            for j in range(6):
                vc = np.where(cm[:, j])[0]
                if len(vc) > 0:
                    cp[j] = cx[vc[-1], j]
                    cok[j] = True
                else:
                    cp[j] = cx[-1, j]
                vf = np.where(fm[:, j])[0]
                if cok[j] and len(vf) > 0:
                    d[j] = fx[vf, j].mean(0) - cp[j]
                    jm[j] = 1.0
            return d.ravel(), np.repeat(jm, 2)

        for idx_i, th in items:
            cx, cm, ou, su = _seq(th - 3000, th, 30)
            fx1, fm1, _, _ = _seq(th, th + 1000, 10, ou, su)
            fx3, fm3, _, _ = _seq(th, th + 3000, 30, ou, su)
            d1[idx_i], m1[idx_i] = _disp(cx, cm, fx1, fm1)
            d3[idx_i], m3[idx_i] = _disp(cx, cm, fx3, fm3)
    if require_d3_match is not None:
        err = float(np.max(np.abs(d3 - require_d3_match)))
        assert err <= 1e-10, f"d3 mismatch vs B4A: {err}"
    return d1, m1, d3, m3


# ============================================================
# Task 3 — Nested Source-Only OOF Visual Predictions & Priors
# ============================================================
def _build_nested_source_priors(vsrc_u, v0_s, v1_raw_s, v1_msk_s, y_s, m_s):
    """For each held-out source worker, fit imputation/scaling/alpha/models ONLY on remaining 2."""
    us = sorted(set(vsrc_u.tolist()))
    oof_pose = np.zeros_like(y_s)
    oof_hist = np.zeros_like(y_s)
    sel_info = {}
    for u_ho in us:
        ti = vsrc_u != u_ho
        vi = ~ti
        inner_us = sorted(set(vsrc_u[ti].tolist()))
        # V0_pose: inner LOWO over remaining 2 workers
        best_a0, best_l0 = None, np.inf
        for a in ALPHA_GRID:
            num, den = 0.0, 0.0
            for uv in inner_us:
                it, iv = ti & (vsrc_u != uv), vsrc_u == uv
                mdl = _fit_ord_ridge_masked(v0_s[it], y_s[it], m_s[it], a)
                pv = _pred_ord(mdl, v0_s[iv])
                num += float(np.sum(((pv - y_s[iv]) ** 2) * m_s[iv]))
                den += float(m_s[iv].sum())
            if num / max(den, 1.0) < best_l0:
                best_l0 = num / max(den, 1.0)
                best_a0 = a
        m0 = _fit_ord_ridge_masked(v0_s[ti], y_s[ti], m_s[ti], best_a0)
        oof_pose[vi] = _pred_ord(m0, v0_s[vi])

        # V2_history: inner LOWO with valid-mask-aware train-fold mean imputation
        best_a2, best_l2 = None, np.inf
        for a in ALPHA_GRID:
            num, den = 0.0, 0.0
            for uv in inner_us:
                it, iv = ti & (vsrc_u != uv), vsrc_u == uv
                cm = np.where(v1_msk_s[it].sum(0) > 0.0, (v1_raw_s[it] * v1_msk_s[it]).sum(0) / np.maximum(v1_msk_s[it].sum(0), 1.0), 0.0)
                v1_it = np.where(v1_msk_s[it] > 0.5, v1_raw_s[it], cm[None, :])
                v1_iv = np.where(v1_msk_s[iv] > 0.5, v1_raw_s[iv], cm[None, :])
                mdl = _fit_ord_ridge_masked(v1_it, y_s[it], m_s[it], a)
                pv = _pred_ord(mdl, v1_iv)
                num += float(np.sum(((pv - y_s[iv]) ** 2) * m_s[iv]))
                den += float(m_s[iv].sum())
            if num / max(den, 1.0) < best_l2:
                best_l2 = num / max(den, 1.0)
                best_a2 = a
        cm_f = np.where(v1_msk_s[ti].sum(0) > 0.0, (v1_raw_s[ti] * v1_msk_s[ti]).sum(0) / np.maximum(v1_msk_s[ti].sum(0), 1.0), 0.0)
        v1_tr = np.where(v1_msk_s[ti] > 0.5, v1_raw_s[ti], cm_f[None, :])
        v1_va = np.where(v1_msk_s[vi] > 0.5, v1_raw_s[vi], cm_f[None, :])
        m2 = _fit_ord_ridge_masked(v1_tr, y_s[ti], m_s[ti], best_a2)
        oof_hist[vi] = _pred_ord(m2, v1_va)
        sel_info[u_ho] = {"alpha_pose": str(best_a0), "alpha_hist": str(best_a2)}

    cc = m_s.all(axis=1)
    y_cc, hp_cc, hh_cc = y_s[cc], oof_pose[cc], oof_hist[cc]
    S_total = _cov_sym(y_cc)
    S_pred = _cov_sym(hh_cc)
    S_pose = _cov_sym(hp_cc)
    S_dyn = _cov_sym(hh_cc - hp_cc)
    S_err = _cov_sym(y_cc - hh_cc)
    ybar = y_cc.mean(0)
    den_r2 = float(np.sum((y_cc - ybar[None, :]) ** 2))
    return {
        "oof_pose": oof_pose, "oof_hist": oof_hist, "cc_mask": cc,
        "S_total": S_total, "S_pred": S_pred, "S_pose": S_pose, "S_dynamic": S_dyn, "S_error": S_err,
        "meta": {
            "n_cc": int(cc.sum()),
            "inner_selected_alphas": sel_info,
            "oof_r2_pose": float(1.0 - np.sum((hp_cc - y_cc) ** 2) / max(den_r2, 1e-30)),
            "oof_r2_hist": float(1.0 - np.sum((hh_cc - y_cc) ** 2) / max(den_r2, 1e-30)),
            "summaries": {k: _cov_summary(v) for k, v in [("S_total", S_total), ("S_pred", S_pred), ("S_pose", S_pose), ("S_dynamic", S_dyn), ("S_error", S_err)]},
            "cos_sim_to_total": {k: _cov_cos(S_total, v) for k, v in [("S_pred", S_pred), ("S_pose", S_pose), ("S_dynamic", S_dyn), ("S_error", S_err)]},
        },
    }


def _strat_boot_seed_avg(num_ref_avg, num_cnd_avg, den, rids, n_boot=1000, seed=2026):
    pt = float(num_cnd_avg.sum() / max(den.sum(), 1.0) - num_ref_avg.sum() / max(den.sum(), 1.0))
    strata = defaultdict(lambda: defaultdict(list))
    for i, rid in enumerate(rids):
        u, s, t = rid.split("_")
        strata[(u, s)][int(t) // 30000].append(i)
    s_blks = [(k, [np.asarray(v, np.int64) for v in strata[k].values()]) for k in sorted(strata.keys())]
    sc = {f"{k[0]}_{k[1]}": len(blks) for k, blks in s_blks}
    rng = np.random.default_rng(seed)
    bs = np.empty(n_boot)
    for b in range(n_boot):
        parts = []
        for _, blks in s_blks:
            picks = rng.integers(0, len(blks), size=len(blks))
            parts.extend(blks[q] for q in picks)
        ii = np.concatenate(parts)
        ds = max(float(den[ii].sum()), 1.0)
        bs[b] = float(num_cnd_avg[ii].sum() / ds - num_ref_avg[ii].sum() / ds)
    pfl = float(min(1.0, max(2.0 * min(np.mean(bs <= 0.0), np.mean(bs >= 0.0)), 1.0 / n_boot)))
    return {"stratum_counts": sc, "delta": pt, "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))], "p_floor": pfl}


def _anchor_cov_fn(Y_in, M_in):
    cc = M_in.all(axis=1)
    assert cc.sum() >= 3, f"Need >=3 complete rows for anchor cov, got {cc.sum()}"
    return _cov_sym(Y_in[cc])


def main():
    t0 = time.perf_counter()
    print("[Hash verify] Checking B4A manifests...")
    for p, exp in EXPECTED_SHAS.items():
        got = _sha256_file(p)
        assert got == exp, f"SHA mismatch {p}"

    t1m = np.load(os.path.join(B4A_MAN, "task1_frozen_maps.npz"), allow_pickle=False)
    anc = np.load(os.path.join(B4A_MAN, "anchor_representations.npz"), allow_pickle=False)
    b5p = np.load(os.path.join(B5A_MAN, "frozen_priors.npz"), allow_pickle=False)
    orders_npz = np.load(os.path.join(B5A_MAN, "budget_orders.npz"), allow_pickle=False)
    b5a_res = json.load(open(os.path.join(os.path.dirname(THIS), "pbb5a", "CMJ_PBB5A_RESULTS.json")))

    vsrc_rids = [str(x) for x in t1m["vsrc_row_ids"]]
    vsrc_u = np.asarray([r.split("_")[0] for r in vsrc_rids])
    anc_rids = [str(x) for x in anc["anchor_row_ids"]]
    u_arr = np.asarray([r.split("_")[0] for r in anc_rids])
    s_arr = np.asarray([r.split("_")[1] for r in anc_rids])
    X0, d3, m3 = anc["X0"], anc["d3"], anc["m3"]
    persist_3s = _wmse(np.zeros_like(d3), d3, m3)

    # ---------- Task 3 (build nested source-only OOF priors for 3s first!) ----------
    print("[Task 3] Building nested source-only OOF priors (3s)...")
    src_p3 = _build_nested_source_priors(vsrc_u, t1m["vsrc_v0"], t1m["vsrc_v1_raw"], t1m["vsrc_v1_mask"], t1m["vsrc_d3"], t1m["vsrc_m3"])
    S_pred_3 = src_p3["S_pred"]
    S_dyn_3 = src_p3["S_dynamic"]
    S_pose_3 = src_p3["S_pose"]
    S_err_3 = src_p3["S_error"]
    S_tot_3 = b5p["S_src"]
    S_pred_diag = np.diag(np.diag(S_pred_3))
    S_dyn_diag = np.diag(np.diag(S_dyn_3))
    S_pred_rots = {sd: _rand_rot_cov(S_pred_3, sd) for sd in SEEDS}
    S_dyn_rots = {sd: _rand_rot_cov(S_dyn_3, sd) for sd in SEEDS}

    # ---------- Tasks 1, 2, 3: Full Surfaces, Repaired F, Both PCA, Predictive Priors ----------
    fixed_priors = {
        "A_direct": (S_tot_3, True),
        "D_total": (S_tot_3, False),
        "E_diag": (b5p["S_diag"], False),
        "H_arm": (b5p["S_arm"], False),
        "I_disrupted": (b5p["S_dis"], False),
        "P_pred": (S_pred_3, False),
        "P_pred_diag": (S_pred_diag, False),
        "P_pose": (S_pose_3, False),
        "P_dynamic": (S_dyn_3, False),
        "P_dynamic_diag": (S_dyn_diag, False),
        "P_error": (S_err_3, False),
    }
    all_arms = list(fixed_priors.keys()) + ["F_anchor_repaired", "G_rot_total", "G_rot_pred", "G_rot_dynamic", "B_pca_hist", "B_pca_exp"]
    budget_out = {}
    oof_save = {}
    surf_save = {}

    for b in BUDGETS:
        bkey = str(b)
        print(f"[Tasks 1/2/3] Budget={bkey}...")
        seeds_run = [42] if b == "full" else SEEDS
        arm_losses = defaultdict(list)
        arm_num_rows = {k: np.zeros(len(d3)) for k in all_arms}
        arm_per_w_s42 = {}
        arm_sel_s42 = {}
        common_oracle_acc = {k: np.zeros((len(TAU_GRID), len(ALPHA_GRID))) for k in list(fixed_priors.keys()) + ["F_anchor_repaired"]}

        # Track 1024 seed-666 audit
        audit_1024_s666 = {}
        for sd in seeds_run:
            preds_sd = {k: np.zeros_like(d3) for k in all_arms}
            sel_sd = defaultdict(dict)
            for u_tr, u_te in OUTER_FOLDS:
                fk = f"{u_tr}->{u_te}"
                ti_all, vi = np.where(u_arr == u_tr)[0], np.where(u_arr == u_te)[0]
                oi = orders_npz[f"{u_tr}_s{sd}"]
                sel = ti_all if b == "full" else ti_all[oi[:min(int(b), len(oi))]]
                Xtr, Ytr, Mtr, st = X0[sel], d3[sel], m3[sel], s_arr[sel]
                Xte, Yte, Mte = X0[vi], d3[vi], m3[vi]

                for aname, (Sm, t0_only) in fixed_priors.items():
                    pr, info = _fit_prior_surface(Xtr, Ytr, Mtr, Xte, Yte, Mte, st, S_fixed=Sm, is_tau0=t0_only)
                    preds_sd[aname][vi] = pr
                    sel_sd[aname][fk] = {kk: info[kk] for kk in ["selected", "fixed_tau_train_alpha", "outer_oracle_descriptive"]}
                    if sd == 42 and aname in ("A_direct", "D_total", "E_diag", "P_pred", "P_dynamic"):
                        surf_save[f"b{bkey}_{aname}_{fk.replace('->','_to_')}_in"] = info["in_surf"]
                        surf_save[f"b{bkey}_{aname}_{fk.replace('->','_to_')}_out"] = info["out_surf"]
                    if sd == 42 and not t0_only:
                        common_oracle_acc[aname] += info["out_surf"] * float(Mte.sum()) / float(m3.sum())

                # Repaired F_anchor_cov (strictly inside EACH inner training fold!)
                prf, infof = _fit_prior_surface(Xtr, Ytr, Mtr, Xte, Yte, Mte, st, inner_cov_fn=_anchor_cov_fn)
                preds_sd["F_anchor_repaired"][vi] = prf
                sel_sd["F_anchor_repaired"][fk] = {kk: infof[kk] for kk in ["selected", "fixed_tau_train_alpha", "outer_oracle_descriptive"]}
                if sd == 42:
                    common_oracle_acc["F_anchor_repaired"] += infof["out_surf"] * float(Mte.sum()) / float(m3.sum())

                # Matched random rotations (total, pred, dynamic)
                for gname, Srot in [("G_rot_total", b5p[f"S_rot_s{sd}"]), ("G_rot_pred", S_pred_rots[sd]), ("G_rot_dynamic", S_dyn_rots[sd])]:
                    prg, infog = _fit_prior_surface(Xtr, Ytr, Mtr, Xte, Yte, Mte, st, S_fixed=Srot)
                    preds_sd[gname][vi] = prg
                    sel_sd[gname][fk] = infog["selected"]

                # Both PCA grids
                for pname, kg in [("B_pca_hist", PCA_HIST), ("B_pca_exp", PCA_EXP)]:
                    prp, infop = _fit_pca_cv(Xtr, Ytr, Mtr, Xte, st, kg)
                    preds_sd[pname][vi] = prp
                    sel_sd[pname][fk] = infop

                if b == 1024 and sd == 666:
                    audit_1024_s666[fk] = {k: sel_sd[k][fk] if k not in fixed_priors and k != "F_anchor_repaired" else sel_sd[k][fk]["selected"] for k in ["A_direct", "D_total", "F_anchor_repaired", "G_rot_total", "H_arm", "I_disrupted"]}

            for aname in all_arms:
                arm_losses[aname].append(_wmse(preds_sd[aname], d3, m3))
                arm_num_rows[aname] += np.sum(((preds_sd[aname] - d3) ** 2) * m3, axis=1) / len(seeds_run)
                oof_save[f"b{bkey}_s{sd}_{aname}"] = preds_sd[aname]
            if sd == 42:
                arm_sel_s42 = dict(sel_sd)
                for aname in all_arms:
                    arm_per_w_s42[aname] = {f"{u_tr}->{u_te}": _wmse(preds_sd[aname][u_arr == u_te], d3[u_arr == u_te], m3[u_arr == u_te]) for u_tr, u_te in OUTER_FOLDS}

        # Run all 5 seeds for random rotations at full budget
        if b == "full":
            for gname, rdict in [("G_rot_total", {sd: b5p[f"S_rot_s{sd}"] for sd in SEEDS}), ("G_rot_pred", S_pred_rots), ("G_rot_dynamic", S_dyn_rots)]:
                arm_losses[gname] = []
                arm_num_rows[gname] = np.zeros(len(d3))
                for sd in SEEDS:
                    pg = np.zeros_like(d3)
                    for u_tr, u_te in OUTER_FOLDS:
                        ti, vi = np.where(u_arr == u_tr)[0], np.where(u_arr == u_te)[0]
                        prg, _ = _fit_prior_surface(X0[ti], d3[ti], m3[ti], X0[vi], d3[vi], m3[vi], s_arr[ti], S_fixed=rdict[sd])
                        pg[vi] = prg
                    arm_losses[gname].append(_wmse(pg, d3, m3))
                    arm_num_rows[gname] += np.sum(((pg - d3) ** 2) * m3, axis=1) / len(SEEDS)

        common_oracle_summary = {}
        for aname, mat in common_oracle_acc.items():
            if aname == "A_direct":
                continue
            it, ia = np.unravel_index(int(np.argmin(mat)), mat.shape)
            common_oracle_summary[aname] = {"tau": float(TAU_GRID[it]), "alpha": str(ALPHA_GRID[ia]), "pooled_outer_wmse": float(mat[it, ia])}

        budget_out[bkey] = {
            "loss_avg_wmse": {k: float(np.mean(v)) for k, v in arm_losses.items()},
            "loss_std_wmse": {k: float(np.std(v)) for k, v in arm_losses.items()},
            "loss_per_seed": {k: [float(x) for x in v] for k, v in arm_losses.items()},
            "per_worker_seed42": arm_per_w_s42,
            "selected_seed42": arm_sel_s42,
            "common_fixed_oracle_descriptive": common_oracle_summary,
            "audit_1024_seed666": audit_1024_s666 if b == 1024 else None,
        }
        # Save row-level seed-avg numerators for stratified bootstrap
        for aname in ["A_direct", "D_total", "E_diag", "F_anchor_repaired", "G_rot_total", "P_pred", "P_dynamic", "B_pca_hist", "B_pca_exp"]:
            surf_save[f"b{bkey}_numavg_{aname}"] = arm_num_rows[aname]

    # ---------- Task 4: 1s vs 3s Task Predictability Diagnostic ----------
    print("[Task 4] Extracting 1s & 3s displacements (verifying 3s == B4A exact)...")
    anc_d1, anc_m1, anc_d3, anc_m3 = _extract_1s_3s(anc_rids, require_d3_match=d3)
    src_d1, src_m1, src_d3, src_m3 = _extract_1s_3s(vsrc_rids, require_d3_match=t1m["vsrc_d3"])
    src_p1 = _build_nested_source_priors(vsrc_u, t1m["vsrc_v0"], t1m["vsrc_v1_raw"], t1m["vsrc_v1_mask"], src_d1, src_m1)

    t4_out = {}
    for h_lbl, Yh, Mh, Sp_dict in [("1s", anc_d1, anc_m1, src_p1), ("3s", anc_d3, anc_m3, src_p3)]:
        pers_h = _wmse(np.zeros_like(Yh), Yh, Mh)
        # Cross-worker full & matched training count (mean session-LOSO train size ~4/5 of one worker)
        cw_res = {}
        ww_res = {}
        for u_tr, u_te in OUTER_FOLDS:
            fk = f"{u_tr}->{u_te}"
            ti, vi = np.where(u_arr == u_tr)[0], np.where(u_arr == u_te)[0]
            pr_d, info_d = _fit_prior_surface(X0[ti], Yh[ti], Mh[ti], X0[vi], Yh[vi], Mh[vi], s_arr[ti], S_fixed=Sp_dict["S_total"], is_tau0=True)
            pr_tot, info_tot = _fit_prior_surface(X0[ti], Yh[ti], Mh[ti], X0[vi], Yh[vi], Mh[vi], s_arr[ti], S_fixed=Sp_dict["S_total"])
            pr_prd, info_prd = _fit_prior_surface(X0[ti], Yh[ti], Mh[ti], X0[vi], Yh[vi], Mh[vi], s_arr[ti], S_fixed=Sp_dict["S_pred"])
            pr_dyn, info_dyn = _fit_prior_surface(X0[ti], Yh[ti], Mh[ti], X0[vi], Yh[vi], Mh[vi], s_arr[ti], S_fixed=Sp_dict["S_dynamic"])
            pr_ph, info_ph = _fit_pca_cv(X0[ti], Yh[ti], Mh[ti], X0[vi], s_arr[ti], PCA_HIST)
            pr_pe, info_pe = _fit_pca_cv(X0[ti], Yh[ti], Mh[ti], X0[vi], s_arr[ti], PCA_EXP)
            # Per-joint MSE & correlation for direct Ridge
            pj = {jn: {"wmse": _wmse(pr_d[:, 2 * j:2 * j + 2], Yh[vi, 2 * j:2 * j + 2], Mh[vi, 2 * j:2 * j + 2]),
                       "r_x": _pearson(pr_d[Mh[vi, 2 * j] > 0.5, 2 * j], Yh[vi, 2 * j][Mh[vi, 2 * j] > 0.5]),
                       "r_y": _pearson(pr_d[Mh[vi, 2 * j + 1] > 0.5, 2 * j + 1], Yh[vi, 2 * j + 1][Mh[vi, 2 * j + 1] > 0.5])}
                  for j, jn in enumerate(JOINT_NAMES)}
            cw_res[fk] = {
                "persistence": _wmse(np.zeros_like(Yh[vi]), Yh[vi], Mh[vi]),
                "mean_only": _wmse(np.broadcast_to((Mh[ti] * Yh[ti]).sum(0) / np.maximum(Mh[ti].sum(0), 1.0), Yh[vi].shape), Yh[vi], Mh[vi]),
                "direct": info_d["selected"]["outer_wmse"],
                "pca_hist": _wmse(pr_ph, Yh[vi], Mh[vi]),
                "pca_exp": _wmse(pr_pe, Yh[vi], Mh[vi]),
                "S_total": info_tot["selected"]["outer_wmse"],
                "S_pred": info_prd["selected"]["outer_wmse"],
                "S_dynamic": info_dyn["selected"]["outer_wmse"],
                "direct_var_ratio": float(np.sum(pr_d.var(0)) / max(np.sum(Yh[vi].var(0)), 1e-30)),
                "direct_bias_norm": float(np.linalg.norm((pr_d - Yh[vi]).mean(0))),
                "per_joint_direct": pj,
            }
        # Within-worker session-LOSO (matched eval sessions!)
        for wu in ANCHOR_USERS:
            wi = np.where(u_arr == wu)[0]
            ws = sorted(set(s_arr[wi].tolist()))
            p_ww = np.zeros((len(wi), D_Y))
            p_ww_tot = np.zeros((len(wi), D_Y))
            n_tr_list = []
            for sv in ws:
                it, iv = s_arr[wi] != sv, s_arr[wi] == sv
                n_tr_list.append(int(it.sum()))
                pr_i, _ = _fit_prior_surface(X0[wi[it]], Yh[wi[it]], Mh[wi[it]], X0[wi[iv]], Yh[wi[iv]], Mh[wi[iv]], s_arr[wi[it]], S_fixed=Sp_dict["S_total"], is_tau0=True)
                p_ww[iv] = pr_i
                pr_t, _ = _fit_prior_surface(X0[wi[it]], Yh[wi[it]], Mh[wi[it]], X0[wi[iv]], Yh[wi[iv]], Mh[wi[iv]], s_arr[wi[it]], S_fixed=Sp_dict["S_total"])
                p_ww_tot[iv] = pr_t
            # Matched-training-count cross-worker check (subsample other worker to mean n_tr)
            u_other = "U0111" if wu == "U0109" else "U0109"
            oi_all = np.where(u_arr == u_other)[0]
            n_m = min(int(np.mean(n_tr_list)), len(oi_all))
            sel_m = oi_all[orders_npz[f"{u_other}_s42"][:n_m]]
            pr_cm, info_cm = _fit_prior_surface(X0[sel_m], Yh[sel_m], Mh[sel_m], X0[wi], Yh[wi], Mh[wi], s_arr[sel_m], S_fixed=Sp_dict["S_total"], is_tau0=True)
            ww_res[wu] = {
                "n_train_mean": float(np.mean(n_tr_list)),
                "persistence": _wmse(np.zeros_like(Yh[wi]), Yh[wi], Mh[wi]),
                "within_direct": _wmse(p_ww, Yh[wi], Mh[wi]),
                "within_S_total": _wmse(p_ww_tot, Yh[wi], Mh[wi]),
                "cross_matched_n_direct": info_cm["selected"]["outer_wmse"],
            }
        t4_out[h_lbl] = {"persistence_pooled": pers_h, "cross_worker": cw_res, "within_vs_cross_matched": ww_res}

    # ---------- Task 5: Stratified Paired 30s Block Bootstrap (seed-loss-averaged) ----------
    den_rows = np.sum(m3, axis=1)
    boots = {}
    for bkey in ["64", "256", "1024", "full"]:
        boots[bkey] = {}
        for ref, cnd in [
            ("A_direct", "D_total"),
            ("A_direct", "E_diag"),
            ("A_direct", "F_anchor_repaired"),
            ("A_direct", "P_pred"),
            ("A_direct", "P_dynamic"),
            ("D_total", "P_pred"),
            ("D_total", "P_dynamic"),
            ("B_pca_hist", "B_pca_exp"),
        ]:
            boots[bkey][f"{cnd}_vs_{ref}"] = _strat_boot_seed_avg(
                surf_save[f"b{bkey}_numavg_{ref}"], surf_save[f"b{bkey}_numavg_{cnd}"], den_rows, anc_rids
            )

    np.savez(os.path.join(MAN_DIR, "pbb5ar1_priors.npz"),
             S_pred_3=S_pred_3, S_pose_3=S_pose_3, S_dyn_3=S_dyn_3, S_err_3=S_err_3,
             S_pred_1=src_p1["S_pred"], S_pose_1=src_p1["S_pose"], S_dyn_1=src_p1["S_dynamic"],
             anc_d1=anc_d1, anc_m1=anc_m1, src_oof_pose_3=src_p3["oof_pose"], src_oof_hist_3=src_p3["oof_hist"],
             **{f"S_pred_rot_s{sd}": S_pred_rots[sd] for sd in SEEDS},
             **{f"S_dyn_rot_s{sd}": S_dyn_rots[sd] for sd in SEEDS})
    np.savez(os.path.join(MAN_DIR, "pbb5ar1_all_orders.npz"), **oof_save)
    np.savez(os.path.join(MAN_DIR, "pbb5ar1_surfaces.npz"), **surf_save)

    elapsed = time.perf_counter() - t0
    out = {
        "schema": "pbb5ar1-results-v1",
        "elapsed_sec": elapsed,
        "persistence_3s_wmse": persist_3s,
        "b5a_repro_diff": {
            bk: {
                "A_direct": float(budget_out[bk]["loss_avg_wmse"]["A_direct"] - b5a_res["budgets"][bk]["loss_avg_wmse"]["A_direct_ridge"]),
                "D_total": float(budget_out[bk]["loss_avg_wmse"]["D_total"] - b5a_res["budgets"][bk]["loss_avg_wmse"]["D_src_full"]),
            } for bk in ["64", "256", "1024", "full"]
        },
        "source_predictive_priors_3s": src_p3["meta"],
        "source_predictive_priors_1s": src_p1["meta"],
        "budgets": budget_out,
        "task4_horizon_1s_vs_3s": t4_out,
        "stratified_bootstrap_30s": boots,
    }
    res_p = os.path.join(THIS, "CMJ_PBB5AR1_RESULTS.json")
    with open(res_p, "w") as f:
        json.dump(_r(out), f, indent=2)
    with open(os.path.join(PRIV_OUT, "results_full.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"[PB-B5A-R1 DONE] elapsed={elapsed:.1f}s -> {res_p}")


if __name__ == "__main__":
    main()
