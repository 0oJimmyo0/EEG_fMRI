#!/usr/bin/env python3
"""PB-B5A — Candidate 2: Cross-Modal Motion-Prior Transfer Feasibility (CPU-only, float64).

Reuses hash-verified PB-B4A frozen representations (X=AA HC160, Y=masked 3s 12D disp).
Visual source: U0101, U0102, U0104 only.
Paired anchors: U0109, U0111 only.
Zero U02, zero sealed, zero GPU.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

THIS = os.path.dirname(os.path.abspath(__file__))
PRIV_EX = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb1/extracted"
B4A_MAN = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb4a/manifests"
PRIV_OUT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb5a"
MAN_DIR = os.path.join(PRIV_OUT, "manifests")
os.makedirs(MAN_DIR, exist_ok=True)

EXPECTED_SHAS = {
    "anchor_representations.npz": "80a66664a2f1d2bc1abffccda5c3c7d3729eb469fe66c2edf278495010df3a9b",
    "task1_frozen_maps.npz": "c61771f366bc4602b781bda2a61a3ce7cf378a1251fb6101bf8243f66ee85cdc",
}
SRC_USERS = ["U0101", "U0102", "U0104"]
ANCHOR_USERS = ["U0109", "U0111"]
OUTER_FOLDS = [("U0109", "U0111"), ("U0111", "U0109")]
SESSIONS_5 = ["S0100", "S0200", "S0300", "S0400", "S0500"]
UB_IDX = [5, 6, 7, 8, 9, 10]
ATR_IDS = ["atr01", "atr02", "atr03", "atr04"]
MIN_CONF = 0.1
MAX_GAP_MS = 500.0
MIN_SEP_MS = 6000
D_Y = 12
LEFT_ARM = [0, 1, 4, 5, 8, 9]
RIGHT_ARM = [2, 3, 6, 7, 10, 11]
TAU_GRID = [0.0, 0.25, 0.5, 0.75, 0.9, 0.99]
ALPHA_GRID = [1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6, "inf"]
PCA_K_GRID = [1, 2, 4, 8, 12, 24, 48, 80, 160]
RRR_K_GRID = [1, 2, 4, 8, 12]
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


def _std_fit(X: np.ndarray):
    mu = X.mean(0)
    sd = X.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return mu, sd


def _std_apply(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return (np.asarray(X, np.float64) - mu) / sd


def _wmse(p: np.ndarray, y: np.ndarray, m: np.ndarray) -> float:
    return float(np.sum(((p - y) ** 2) * m) / max(float(np.sum(m)), 1.0))


def _eff_rank(evals: np.ndarray) -> float:
    ev = np.maximum(evals, 0.0)
    s = float(ev.sum())
    if s <= 1e-30:
        return 0.0
    p = ev / s
    return float(np.exp(-np.sum(p * np.log(np.maximum(p, 1e-30)))))


def _cov_summary(S: np.ndarray):
    Ss = 0.5 * (S + S.T)
    ev, U = np.linalg.eigh(Ss)
    ev = ev[::-1]
    U = U[:, ::-1]
    ev_pos = np.maximum(ev, 0.0)
    tot = float(ev_pos.sum())
    cum = np.cumsum(ev_pos) / max(tot, 1e-30)
    return {
        "trace": tot,
        "eigenvalues": [float(x) for x in ev],
        "eff_rank": _eff_rank(ev_pos),
        "top_k_explained": {str(k): float(cum[k - 1]) for k in [1, 2, 3, 4, 6, 8, 12]},
        "condition_number": float(ev_pos[0] / max(ev_pos[-1], 1e-30)),
    }, U, ev_pos


def _cov_cos_sim(A: np.ndarray, B: np.ndarray) -> float:
    return float(np.sum(A * B) / max(np.linalg.norm(A, "fro") * np.linalg.norm(B, "fro"), 1e-30))


def _principal_angles_deg(U1: np.ndarray, U2: np.ndarray, k: int):
    s = np.linalg.svd(U1[:, :k].T @ U2[:, :k], compute_uv=False)
    s = np.clip(s, 0.0, 1.0)
    return [float(np.degrees(np.arccos(x))) for x in s]


def _make_K(S: np.ndarray, tau: float) -> np.ndarray:
    Ss = 0.5 * (S + S.T)
    tr = float(np.trace(Ss))
    if tr <= 1e-30:
        return np.eye(D_Y, dtype=np.float64)
    Sn = Ss / (tr / D_Y)
    return (1.0 - tau) * np.eye(D_Y, dtype=np.float64) + tau * Sn


def _make_block_arm(S: np.ndarray) -> np.ndarray:
    B = np.zeros_like(S)
    for idx in (LEFT_ARM, RIGHT_ARM):
        for i in idx:
            for j in idx:
                B[i, j] = S[i, j]
    return 0.5 * (B + B.T)


def _rand_rot_cov(S: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((D_Y, D_Y)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    Sr = Q @ S @ Q.T
    return 0.5 * (Sr + Sr.T)


# ============================================================
# Temporally disrupted source covariance from raw U0101/0102/0104
# ============================================================
def _build_disrupted_source_cov(vsrc_rids: list[str], vsrc_d3: np.ndarray, vsrc_m3: np.ndarray):
    """Build covariance using within-session nonoverlapping (|dt|>=6s) incorrect futures.

    d3_wrong[i] = mean_fut_pos[j] - cur_pos[i], where j is a strict one-to-one derangement
    inside the same (worker, session) with |t_j - t_i| >= 6000ms.
    """
    # Load raw cur_pos and fut_mean_pos for source rows
    by_us = defaultdict(list)
    for i, rid in enumerate(vsrc_rids):
        u, s, t = rid.split("_")
        by_us[(u, s)].append((i, int(t)))

    d3_wrong = np.zeros_like(vsrc_d3)
    m3_wrong = np.zeros_like(vsrc_m3)
    n_feas = 0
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

        def _seq(t0, t1, ao=None, asc=None):
            i0 = int(np.searchsorted(ts_a, t0, "left"))
            i1 = int(np.searchsorted(ts_a, t1, "left"))
            ts, kp, bb = ts_a[i0:i1], kp_a[i0:i1], bb_a[i0:i1]
            xy, conf = kp[:, :, :2], kp[:, :, 2]
            msh = 0.5 * (xy[:, 5, :] + xy[:, 6, :])
            mhp = 0.5 * (xy[:, 11, :] + xy[:, 12, :])
            scales = np.maximum(np.linalg.norm(msh - mhp, axis=1), 0.05 * np.maximum(bb[:, 3], 1.0))
            ou = mhp[-1] if ao is None else ao
            su = float(scales[-1]) if asc is None else float(asc)
            g = t0 + 100 * np.arange(30)
            idx = np.clip(np.searchsorted(ts, g, "left"), 0, len(ts) - 1)
            ip = np.maximum(idx - 1, 0)
            idx = np.where(np.abs(ts[ip] - g) < np.abs(ts[idx] - g), ip, idx)
            valid = (np.abs(ts[idx] - g) <= 250.0).astype(np.float64)
            xr = np.clip((xy[idx] - ou[None, None, :]) / max(su, 1e-4), -5.0, 5.0)
            cf = np.clip(conf[idx], 0.0, 1.0)
            return xr[:, UB_IDX, :], (cf[:, UB_IDX] >= MIN_CONF) & (valid[:, None] > 0.5), ou, su

        m = len(items)
        cp_list, cok_list, fm_list, fok_list = [], [], [], []
        ts_list = np.asarray([t for _, t in items], np.int64)
        for _, th in items:
            tl = th - 3000
            cx, cm, ou, su = _seq(tl, th)
            fx, fm, _, _ = _seq(th, th + 3000, ou, su)
            cp = np.zeros((6, 2), np.float64)
            cok = np.zeros(6, bool)
            fpos = np.zeros((6, 2), np.float64)
            fok = np.zeros(6, bool)
            for j in range(6):
                vc = np.where(cm[:, j])[0]
                if len(vc) > 0:
                    cp[j] = cx[vc[-1], j]
                    cok[j] = True
                else:
                    cp[j] = cx[-1, j]
                vf = np.where(fm[:, j])[0]
                if len(vf) > 0:
                    fpos[j] = fx[vf, j].mean(0)
                    fok[j] = True
            cp_list.append(cp)
            cok_list.append(cok)
            fm_list.append(fpos)
            fok_list.append(fok)

        # Strict random derangement |dt| >= 6000ms (seed 42)
        rng = np.random.default_rng(42)
        C = np.where(np.abs(ts_list[:, None] - ts_list[None, :]) < MIN_SEP_MS, np.inf, rng.uniform(0.0, 1.0, (m, m)))
        ri, ci = linear_sum_assignment(C)
        assert np.all(np.isfinite(C[ri, ci])) and len(set(ci.tolist())) == m
        for r_k, c_k in zip(ri, ci):
            idx_i = items[r_k][0]
            d = fm_list[c_k] - cp_list[r_k]
            jm = (cok_list[r_k] & fok_list[c_k]).astype(np.float64)
            d3_wrong[idx_i] = d.ravel()
            m3_wrong[idx_i] = np.repeat(jm, 2)
            n_feas += 1

    cc = m3_wrong.all(axis=1)
    assert cc.sum() >= 100
    S_dis = np.cov(d3_wrong[cc].T, ddof=1)
    return 0.5 * (S_dis + S_dis.T), int(cc.sum()), int(n_feas), d3_wrong[cc]


# ============================================================
# Exact K-prior Structured Multi-Output Ridge Solvers
# ============================================================
def _fit_kprior_coupled(Xs: np.ndarray, Y: np.ndarray, M: np.ndarray, K: np.ndarray, alpha: float):
    """Exact coupled normal equations for general incomplete masks."""
    dx, d = Xs.shape[1], Y.shape[1]
    K_inv = np.linalg.inv(0.5 * (K + K.T))
    xbs = np.zeros((d, dx), np.float64)
    ybs = np.zeros(d, np.float64)
    A = np.zeros((d * dx, d * dx), np.float64)
    rhs = np.zeros(d * dx, np.float64)
    for j in range(d):
        w = M[:, j]
        ws = float(w.sum())
        if ws > 0.0:
            xb = (w[:, None] * Xs).sum(0) / ws
            yb = float((w * Y[:, j]).sum() / ws)
            Xc = Xs - xb
            yc = Y[:, j] - yb
            G = (Xc * w[:, None]).T @ Xc
            rj = (Xc * w[:, None]).T @ yc
            xbs[j] = xb
            ybs[j] = yb
            A[j * dx:(j + 1) * dx, j * dx:(j + 1) * dx] += G
            rhs[j * dx:(j + 1) * dx] = rj
        for l in range(d):
            A[j * dx:(j + 1) * dx, l * dx:(l + 1) * dx] += (alpha * K_inv[j, l]) * np.eye(dx, dtype=np.float64)
    vec = np.linalg.solve(A, rhs)
    W = vec.reshape(d, dx).T  # (dx, d)
    b = ybs - np.sum(xbs * W.T, axis=1)
    return W, b


def _all_masks_identical(M: np.ndarray) -> bool:
    return bool(np.all(M == M[:, :1]))


def _prep_spectral_x(Xs: np.ndarray, Y: np.ndarray, m_col: np.ndarray):
    ws = float(m_col.sum())
    xb = (m_col[:, None] * Xs).sum(0) / ws
    yb = (m_col[:, None] * Y).sum(0) / ws
    Xc = Xs - xb
    Yc = Y - yb
    G = (Xc * m_col[:, None]).T @ Xc
    XtY = (Xc * m_col[:, None]).T @ Yc
    gam, U = np.linalg.eigh(0.5 * (G + G.T))
    gam = np.maximum(gam, 0.0)
    return xb, yb, gam, U, U.T @ XtY


def _prep_spectral_k(K: np.ndarray):
    lam, Q = np.linalg.eigh(0.5 * (K + K.T))
    lam = np.maximum(lam, 1e-15)
    return lam, Q


def _solve_spectral(xb, yb, gam, U, UtXtY, lam, Q, alpha: float):
    C = UtXtY @ Q
    denom = gam[:, None] * lam[None, :] + alpha
    Wt = (C * lam[None, :]) / denom
    W = (U @ Wt) @ Q.T
    b = yb - xb @ W
    return W, b


def _fit_kprior_exact(Xs: np.ndarray, Y: np.ndarray, M: np.ndarray, K: np.ndarray, alpha):
    if alpha == "inf":
        ws = np.maximum(M.sum(0), 1.0)
        yb = (M * Y).sum(0) / ws
        return np.zeros((Xs.shape[1], Y.shape[1]), np.float64), yb
    if _all_masks_identical(M):
        xb, yb, gam, U, UtXtY = _prep_spectral_x(Xs, Y, M[:, 0])
        lam, Q = _prep_spectral_k(K)
        return _solve_spectral(xb, yb, gam, U, UtXtY, lam, Q, float(alpha))
    return _fit_kprior_coupled(Xs, Y, M, K, float(alpha))


def _fit_exact_rrr_cc(Xs: np.ndarray, Y: np.ndarray, alpha: float, rank: int):
    ym = Y.mean(0)
    Yc = Y - ym
    d = Xs.shape[1]
    W = np.linalg.solve(Xs.T @ Xs + float(alpha) * np.eye(d, dtype=np.float64), Xs.T @ Yc)
    M = 0.5 * (Yc.T @ Xs @ W + (Yc.T @ Xs @ W).T)
    _, ev = np.linalg.eigh(M)
    r = min(rank, len(ev))
    Q = ev[:, -r:][:, ::-1]
    return W @ (Q @ Q.T), ym - Xs.mean(0) @ (W @ (Q @ Q.T))


# ============================================================
# Nested session-balanced randomized block orders
# ============================================================
def _rand_nested_order(rids_u: list[str], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    st = defaultdict(list)
    for i, rid in enumerate(rids_u):
        st[rid.split("_")[1]].append(i)
    bls = []
    for s in sorted(st.keys()):
        a = st[s]
        b = [a[j:j + 8] for j in range(0, len(a), 8)]
        rng.shuffle(b)
        bls.append(b)
    ord_o = []
    for bi in range(max(len(b) for b in bls)):
        for si in rng.permutation(len(bls)):
            if bi < len(bls[si]):
                ord_o.extend(bls[si][bi])
    return np.asarray(ord_o, np.int64)


# ============================================================
# Stratified paired 30s block bootstrap (exact stratum counts)
# ============================================================
def _strat_boot_mse(p_ref: np.ndarray, p_cnd: np.ndarray, y: np.ndarray, m: np.ndarray, rids: list[str], n_boot: int = 1000, seed: int = 2026):
    nr = np.sum(((p_ref - y) ** 2) * m, axis=1)
    nc = np.sum(((p_cnd - y) ** 2) * m, axis=1)
    den = np.sum(m, axis=1)
    pt = float(nc.sum() / max(den.sum(), 1.0) - nr.sum() / max(den.sum(), 1.0))
    strata = defaultdict(lambda: defaultdict(list))
    for i, rid in enumerate(rids):
        u, s, t = rid.split("_")
        strata[(u, s)][int(t) // 30000].append(i)
    s_blks = [(k, [np.asarray(v, np.int64) for v in strata[k].values()]) for k in sorted(strata.keys())]
    sc = {f"{k[0]}_{k[1]}": len(blks) for k, blks in s_blks}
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
    pfl = float(max(2.0 * min(np.mean(bs <= 0.0), np.mean(bs >= 0.0)), 1.0 / n_boot))
    return {"stratum_counts": sc, "delta": pt, "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))], "p_floor_1_over_B": pfl}


def _eval_prior_inner_cv(Xtr, Ytr, Mtr, Xte, st, S_mat, is_tau_zero_only: bool = False):
    """Select (tau, alpha) strictly via session-disjoint inner CV inside the given budget."""
    us = sorted(set(st.tolist()))
    assert len(us) >= 2, f"Need >=2 sessions in budget, got {us}"
    taus = [0.0] if is_tau_zero_only else TAU_GRID
    # Precompute inner standardized spectral decompositions
    inner_cache = []
    use_spec = True
    for sv in us:
        ti, vi = st != sv, st == sv
        assert ti.sum() >= 1 and vi.sum() >= 1
        mu, sd = _std_fit(Xtr[ti])
        Xs_ti = _std_apply(Xtr[ti], mu, sd)
        Xs_vi = _std_apply(Xtr[vi], mu, sd)
        if _all_masks_identical(Mtr[ti]):
            sp = _prep_spectral_x(Xs_ti, Ytr[ti], Mtr[ti][:, 0])
        else:
            sp = None
            use_spec = False
        inner_cache.append((sv, Xs_ti, Xs_vi, Ytr[ti], Ytr[vi], Mtr[ti], Mtr[vi], sp))

    den_tot = float(Mtr.sum())
    best_cfg, best_l = None, np.inf
    num_inf = sum(float(np.sum((((Mtr[st != sv] * Ytr[st != sv]).sum(0) / np.maximum(Mtr[st != sv].sum(0), 1.0))[None, :] - Ytr[st == sv]) ** 2 * Mtr[st == sv])) for sv in us)
    l_inf = num_inf / max(den_tot, 1.0)
    for tau in taus:
        K = _make_K(S_mat, tau)
        lam, Q = _prep_spectral_k(K)
        for a in ALPHA_GRID:
            if a == "inf":
                if l_inf < best_l:
                    best_l = l_inf
                    best_cfg = (tau, "inf")
                continue
            af = float(a)
            num = 0.0
            for sv, Xs_ti, Xs_vi, Yti, Yvi, Mti, Mvi, sp in inner_cache:
                if sp is not None:
                    W, b = _solve_spectral(*sp, lam, Q, af)
                else:
                    W, b = _fit_kprior_coupled(Xs_ti, Yti, Mti, K, af)
                num += float(np.sum(((Xs_vi @ W + b[None, :] - Yvi) ** 2) * Mvi))
            lv = num / max(den_tot, 1.0)
            if lv < best_l:
                best_l = lv
                best_cfg = (tau, str(a))

    bt, ba = best_cfg
    mu_f, sd_f = _std_fit(Xtr)
    Xs_f, Xe_f = _std_apply(Xtr, mu_f, sd_f), _std_apply(Xte, mu_f, sd_f)
    Kf = _make_K(S_mat, bt)
    Wf, bf = _fit_kprior_exact(Xs_f, Ytr, Mtr, Kf, "inf" if ba == "inf" else float(ba))
    return Xe_f @ Wf + bf[None, :], {"tau": float(bt), "alpha": ba, "inner_cv_wmse": float(best_l)}


def main():
    t0 = time.perf_counter()
    print("[Hash verify] Verifying B4A manifests...")
    sha_chk = {}
    for fn, exp in EXPECTED_SHAS.items():
        got = _sha256_file(os.path.join(B4A_MAN, fn))
        assert got == exp, f"SHA mismatch {fn}: {got}"
        sha_chk[fn] = got

    t1m = np.load(os.path.join(B4A_MAN, "task1_frozen_maps.npz"), allow_pickle=False)
    anc = np.load(os.path.join(B4A_MAN, "anchor_representations.npz"), allow_pickle=False)
    vsrc_rids = [str(x) for x in t1m["vsrc_row_ids"]]
    vsrc_u = np.asarray([r.split("_")[0] for r in vsrc_rids])
    vsrc_d3, vsrc_m3 = t1m["vsrc_d3"], t1m["vsrc_m3"]
    anc_rids = [str(x) for x in anc["anchor_row_ids"]]
    u_arr = np.asarray([r.split("_")[0] for r in anc_rids])
    s_arr = np.asarray([r.split("_")[1] for r in anc_rids])
    X0, d3, m3 = anc["X0"], anc["d3"], anc["m3"]

    # ---------- TASK 1: Motion Structure Audit ----------
    print("[Task 1] Motion structure audit & disrupted source covariance...")
    cc_src = vsrc_m3.all(axis=1)
    Y_cc = vsrc_d3[cc_src]
    u_cc = vsrc_u[cc_src]
    S_src = 0.5 * (np.cov(Y_cc.T, ddof=1) + np.cov(Y_cc.T, ddof=1).T)
    # Within-worker-centered source covariance
    Y_wc = Y_cc.copy()
    for wu in SRC_USERS:
        mk = u_cc == wu
        Y_wc[mk] -= Y_wc[mk].mean(0)
    S_src_wc = 0.5 * (np.cov(Y_wc.T, ddof=1) + np.cov(Y_wc.T, ddof=1).T)
    S_diag = np.diag(np.diag(S_src))
    S_arm = _make_block_arm(S_src)
    S_dis, n_dis_cc, n_dis_tot, _ = _build_disrupted_source_cov(vsrc_rids, vsrc_d3, vsrc_m3)
    S_rand_rots = {sd: _rand_rot_cov(S_src, sd) for sd in SEEDS}

    src_sum, U_src, _ = _cov_summary(S_src)
    wc_sum, U_wc, _ = _cov_summary(S_src_wc)
    per_w_cov = {}
    for wu in SRC_USERS:
        Sw = np.cov(Y_cc[u_cc == wu].T, ddof=1)
        per_w_cov[wu] = {"cov": 0.5 * (Sw + Sw.T), "summary": _cov_summary(Sw)[0]}
    anc_cov_desc = {}
    for wu in ANCHOR_USERS:
        mk = (u_arr == wu) & m3.all(axis=1)
        Sa = np.cov(d3[mk].T, ddof=1)
        sa_sum, Ua, _ = _cov_summary(Sa)
        anc_cov_desc[wu] = {
            "n_cc": int(mk.sum()),
            "summary": sa_sum,
            "cos_sim_with_src": _cov_cos_sim(S_src, Sa),
            "cos_sim_with_src_wc": _cov_cos_sim(S_src_wc, Sa),
            "principal_angles_k4_deg": _principal_angles_deg(U_src, Ua, 4),
            "subspace_var_captured_k4": float(np.trace(U_src[:, :4].T @ Sa @ U_src[:, :4]) / max(np.trace(Sa), 1e-30)),
        }

    # Verify spectral vs coupled parity & tau=0 Ridge parity on U0109 complete cases
    ti_chk = np.where(u_arr == "U0109")[0]
    mx_c, sx_c = _std_fit(X0[ti_chk])
    Xs_c = _std_apply(X0[ti_chk], mx_c, sx_c)
    K_chk = _make_K(S_src, 0.75)
    xb_c, yb_c, g_c, U_c, Ut_c = _prep_spectral_x(Xs_c, d3[ti_chk], m3[ti_chk][:, 0])
    l_c, Q_c = _prep_spectral_k(K_chk)
    Ws_c, bs_c = _solve_spectral(xb_c, yb_c, g_c, U_c, Ut_c, l_c, Q_c, 1000.0)
    Wc_c, bc_c = _fit_kprior_coupled(Xs_c, d3[ti_chk], m3[ti_chk], K_chk, 1000.0)
    spec_vs_coupled = float(max(np.max(np.abs(Ws_c - Wc_c)), np.max(np.abs(bs_c - bc_c))))
    W0_c, b0_c = _fit_kprior_exact(Xs_c, d3[ti_chk], m3[ti_chk], _make_K(S_src, 0.0), 1000.0)
    W_ord_c, b_ord_c = _fit_kprior_coupled(Xs_c, d3[ti_chk], m3[ti_chk], np.eye(D_Y), 1000.0)
    tau0_parity = float(max(np.max(np.abs(W0_c - W_ord_c)), np.max(np.abs(b0_c - b_ord_c))))
    print(f"  Parity checks: spec_vs_coupled={spec_vs_coupled:.3e}, tau0_vs_ridge={tau0_parity:.3e}")

    # Save frozen priors privately
    np.savez(
        os.path.join(MAN_DIR, "frozen_priors.npz"),
        S_src=S_src, S_src_wc=S_src_wc, S_diag=S_diag, S_arm=S_arm, S_dis=S_dis,
        **{f"S_rot_s{sd}": S_rand_rots[sd] for sd in SEEDS},
        spec_vs_coupled=np.array([spec_vs_coupled]), tau0_parity=np.array([tau0_parity]),
    )

    # Precompute nested session-balanced orders per anchor worker
    orders = {}
    for wu in ANCHOR_USERS:
        ti = np.where(u_arr == wu)[0]
        rids_u = [anc_rids[i] for i in ti]
        orders[wu] = {sd: _rand_nested_order(rids_u, sd) for sd in SEEDS}
    np.savez(os.path.join(MAN_DIR, "budget_orders.npz"), **{f"{wu}_s{sd}": orders[wu][sd] for wu in ANCHOR_USERS for sd in SEEDS})

    # ---------- TASKS 2 & 3: Honest Limited-Pair Evaluation ----------
    persist_wmse = _wmse(np.zeros_like(d3), d3, m3)
    arms_fixed = {
        "A_direct_ridge": (S_src, True),
        "D_src_full": (S_src, False),
        "D_wc_src_centered": (S_src_wc, False),
        "E_src_diag": (S_diag, False),
        "H_arm_block": (S_arm, False),
        "I_src_disrupted": (S_dis, False),
    }

    budget_results = {}
    oof_full = {}
    for b in BUDGETS:
        bkey = str(b)
        print(f"[Tasks 2/3] Budget={bkey}...")
        seeds_run = [42] if b == "full" else SEEDS
        arm_losses = defaultdict(list)
        arm_sel_s42 = {}
        arm_per_worker_s42 = {}
        arm_oof_s42 = {k: np.zeros_like(d3) for k in list(arms_fixed.keys()) + ["F_anchor_cov", "G_rand_rot", "B_pca_tuned", "C_rrr_cc"]}

        for sd in seeds_run:
            preds_sd = {k: np.zeros_like(d3) for k in arm_oof_s42}
            sel_sd = defaultdict(dict)
            for u_tr, u_te in OUTER_FOLDS:
                fk = f"{u_tr}->{u_te}"
                ti_all = np.where(u_arr == u_tr)[0]
                vi = np.where(u_arr == u_te)[0]
                oi = orders[u_tr][sd]
                sel_idx = ti_all if b == "full" else ti_all[oi[:min(int(b), len(oi))]]
                Xtr, Ytr, Mtr, st = X0[sel_idx], d3[sel_idx], m3[sel_idx], s_arr[sel_idx]
                Xte = X0[vi]

                # Fixed priors A, D, D_wc, E, H, I
                for aname, (Sm, t0_only) in arms_fixed.items():
                    pr, info = _eval_prior_inner_cv(Xtr, Ytr, Mtr, Xte, st, Sm, is_tau_zero_only=t0_only)
                    preds_sd[aname][vi] = pr
                    sel_sd[aname][fk] = info

                # F: Anchor-training-only covariance (strictly budget-local!)
                cc_tr = Mtr.all(axis=1)
                Sf = np.cov(Ytr[cc_tr].T, ddof=1)
                Sf = 0.5 * (Sf + Sf.T)
                pr_f, info_f = _eval_prior_inner_cv(Xtr, Ytr, Mtr, Xte, st, Sf, is_tau_zero_only=False)
                preds_sd["F_anchor_cov"][vi] = pr_f
                sel_sd["F_anchor_cov"][fk] = info_f

                # G: Random orthogonal rotation (seed-matched!)
                pr_g, info_g = _eval_prior_inner_cv(Xtr, Ytr, Mtr, Xte, st, S_rand_rots[sd], is_tau_zero_only=False)
                preds_sd["G_rand_rot"][vi] = pr_g
                sel_sd["G_rand_rot"][fk] = info_g

                # B: Independently tuned PCA Ridge
                us = sorted(set(st.tolist()))
                den_t = float(Mtr.sum())
                best_p, best_pl = None, np.inf
                for k in PCA_K_GRID:
                    kk = min(k, Xtr.shape[1], max(len(Xtr) - 2, 1))
                    if kk < 1:
                        continue
                    for a in ALPHA_GRID:
                        num = 0.0
                        for sv in us:
                            it, iv = st != sv, st == sv
                            mu_, sd_ = _std_fit(Xtr[it])
                            Xsi, Xsv = _std_apply(Xtr[it], mu_, sd_), _std_apply(Xtr[vi], mu_, sd_) if False else _std_apply(Xtr[iv], mu_, sd_)
                            _, _, Vh = np.linalg.svd(Xsi, full_matrices=False)
                            P_ = Vh[:min(kk, Vh.shape[0]), :].T
                            W_, b_ = _fit_kprior_exact(Xsi @ P_, Ytr[it], Mtr[it], np.eye(D_Y), "inf" if a == "inf" else float(a))
                            num += float(np.sum((((Xsv @ P_) @ W_ + b_[None, :]) - Ytr[iv]) ** 2 * Mtr[iv]))
                        lv = num / max(den_t, 1.0)
                        if lv < best_pl:
                            best_pl = lv
                            best_p = (kk, str(a))
                bk, ba = best_p
                muf, sdf = _std_fit(Xtr)
                Xsf, Xef = _std_apply(Xtr, muf, sdf), _std_apply(Xte, muf, sdf)
                _, _, Vhf = np.linalg.svd(Xsf, full_matrices=False)
                Pf = Vhf[:min(bk, Vhf.shape[0]), :].T
                Wp, bp = _fit_kprior_exact(Xsf @ Pf, Ytr, Mtr, np.eye(D_Y), "inf" if ba == "inf" else float(ba))
                preds_sd["B_pca_tuned"][vi] = (Xef @ Pf) @ Wp + bp[None, :]
                sel_sd["B_pca_tuned"][fk] = {"k": int(bk), "alpha": ba, "inner_cv_wmse": float(best_pl)}

                # C: Exact reduced-rank Ridge (complete-case sensitivity)
                num_alphas = [float(a) for a in ALPHA_GRID if a != "inf"]
                best_r, best_rl = None, np.inf
                for k in RRR_K_GRID:
                    for a in num_alphas:
                        num, den = 0.0, 0.0
                        for sv in us:
                            it = (st != sv) & cc_tr
                            iv = (st == sv) & cc_tr
                            if it.sum() < 5 or iv.sum() == 0:
                                continue
                            mu_, sd_ = _std_fit(Xtr[it])
                            Wr, br = _fit_exact_rrr_cc(_std_apply(Xtr[it], mu_, sd_), Ytr[it], a, k)
                            pr_ = _std_apply(Xtr[iv], mu_, sd_) @ Wr + br[None, :]
                            num += float(np.sum((pr_ - Ytr[iv]) ** 2))
                            den += float(Ytr[iv].size)
                        lv = num / max(den, 1.0)
                        if lv < best_rl:
                            best_rl = lv
                            best_r = (k, a)
                rk, ra = best_r
                muf, sdf = _std_fit(Xtr[cc_tr])
                Wr, br = _fit_exact_rrr_cc(_std_apply(Xtr[cc_tr], muf, sdf), Ytr[cc_tr], ra, rk)
                preds_sd["C_rrr_cc"][vi] = _std_apply(Xte, muf, sdf) @ Wr + br[None, :]
                sel_sd["C_rrr_cc"][fk] = {"k": int(rk), "alpha": float(ra), "inner_cv_mse": float(best_rl)}

            # Average seed losses (never ensemble predictions!)
            for aname, arr in preds_sd.items():
                arm_losses[aname].append(_wmse(arr, d3, m3))
            if sd == 42:
                arm_sel_s42 = dict(sel_sd)
                arm_oof_s42 = {k: v.copy() for k, v in preds_sd.items()}
                for aname, arr in preds_sd.items():
                    arm_per_worker_s42[aname] = {
                        f"{u_tr}->{u_te}": _wmse(arr[u_arr == u_te], d3[u_arr == u_te], m3[u_arr == u_te])
                        for u_tr, u_te in OUTER_FOLDS
                    }

        # Special handling for G_rand_rot at full budget: run all 5 seeds!
        if b == "full":
            g_losses = []
            for sd in SEEDS:
                pg = np.zeros_like(d3)
                for u_tr, u_te in OUTER_FOLDS:
                    ti, vi = np.where(u_arr == u_tr)[0], np.where(u_arr == u_te)[0]
                    pr_g, _ = _eval_prior_inner_cv(X0[ti], d3[ti], m3[ti], X0[vi], s_arr[ti], S_rand_rots[sd], False)
                    pg[vi] = pr_g
                g_losses.append(_wmse(pg, d3, m3))
            arm_losses["G_rand_rot"] = g_losses

        budget_results[bkey] = {
            "loss_avg_wmse": {k: float(np.mean(v)) for k, v in arm_losses.items()},
            "loss_std_wmse": {k: float(np.std(v)) for k, v in arm_losses.items()},
            "loss_per_seed": {k: [float(x) for x in v] for k, v in arm_losses.items()},
            "selected_seed42": arm_sel_s42,
            "per_worker_seed42": arm_per_worker_s42,
        }
        for k, v in arm_oof_s42.items():
            oof_full[f"b{bkey}_{k}"] = v

    # Task 4: Stratified paired 30s block bootstrap (full & 64 budgets, seed 42 OOF)
    boots = {}
    for bkey in ["64", "256", "1024", "full"]:
        boots[bkey] = {
            "D_src_vs_A_direct": _strat_boot_mse(oof_full[f"b{bkey}_A_direct_ridge"], oof_full[f"b{bkey}_D_src_full"], d3, m3, anc_rids),
            "D_src_vs_E_diag": _strat_boot_mse(oof_full[f"b{bkey}_E_src_diag"], oof_full[f"b{bkey}_D_src_full"], d3, m3, anc_rids),
            "D_src_vs_F_anchor": _strat_boot_mse(oof_full[f"b{bkey}_F_anchor_cov"], oof_full[f"b{bkey}_D_src_full"], d3, m3, anc_rids),
            "D_src_vs_G_rand_rot": _strat_boot_mse(oof_full[f"b{bkey}_G_rand_rot"], oof_full[f"b{bkey}_D_src_full"], d3, m3, anc_rids),
            "D_src_vs_H_arm_block": _strat_boot_mse(oof_full[f"b{bkey}_H_arm_block"], oof_full[f"b{bkey}_D_src_full"], d3, m3, anc_rids),
            "D_src_vs_I_disrupted": _strat_boot_mse(oof_full[f"b{bkey}_I_src_disrupted"], oof_full[f"b{bkey}_D_src_full"], d3, m3, anc_rids),
            "D_src_vs_B_pca_tuned": _strat_boot_mse(oof_full[f"b{bkey}_B_pca_tuned"], oof_full[f"b{bkey}_D_src_full"], d3, m3, anc_rids),
        }

    np.savez(os.path.join(MAN_DIR, "pbb5a_oof.npz"), **oof_full)
    elapsed = time.perf_counter() - t0
    out = {
        "schema": "pbb5a-results-v1",
        "elapsed_sec": elapsed,
        "b4a_sha256_verified": sha_chk,
        "persistence_zero_wmse": persist_wmse,
        "parity_checks": {"spec_vs_coupled": spec_vs_coupled, "tau0_vs_ridge": tau0_parity},
        "task1_motion_audit": {
            "source_n_total": int(len(vsrc_d3)),
            "source_n_cc": int(cc_src.sum()),
            "source_missing_frac": float(1.0 - vsrc_m3.mean()),
            "disrupted_n_cc": n_dis_cc,
            "disrupted_n_total": n_dis_tot,
            "S_src": src_sum,
            "S_src_wc": wc_sum,
            "cos_sim_src_vs_wc": _cov_cos_sim(S_src, S_src_wc),
            "cos_sim_src_vs_diag": _cov_cos_sim(S_src, S_diag),
            "cos_sim_src_vs_arm_block": _cov_cos_sim(S_src, S_arm),
            "cos_sim_src_vs_disrupted": _cov_cos_sim(S_src, S_dis),
            "per_source_worker": {u: per_w_cov[u]["summary"] for u in SRC_USERS},
            "per_source_worker_cos_sim": {
                f"{SRC_USERS[i]}_{SRC_USERS[j]}": _cov_cos_sim(per_w_cov[SRC_USERS[i]]["cov"], per_w_cov[SRC_USERS[j]]["cov"])
                for i in range(3) for j in range(i + 1, 3)
            },
            "anchor_descriptive_only": anc_cov_desc,
        },
        "budgets": budget_results,
        "stratified_bootstrap_30s": boots,
    }
    res_p = os.path.join(THIS, "CMJ_PBB5A_RESULTS.json")
    with open(res_p, "w") as f:
        json.dump(_r(out), f, indent=2)
    with open(os.path.join(PRIV_OUT, "results_full.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"[PB-B5A DONE] elapsed={elapsed:.1f}s -> {res_p}")


if __name__ == "__main__":
    main()
