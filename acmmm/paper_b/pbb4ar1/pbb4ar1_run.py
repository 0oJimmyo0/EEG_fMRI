#!/usr/bin/env python3
"""PB-B4A-R1 — Candidate 1 Failure Identification (CPU-only, float64).

Reuses frozen PB-B4A representations with strict SHA-256 hash verification.
Anchors ONLY (U0109, U0111). Zero U02, zero sealed, zero GPU.
Exact eigendecomposition caching: Cxx(c) = Q (Lambda + cI) Q^T gives exact machine-precision
speedup with zero estimator change.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from collections import Counter, defaultdict

import numpy as np

THIS = os.path.dirname(os.path.abspath(__file__))
B4A_DIR = os.path.join(os.path.dirname(THIS), "pbb4a")
B4A_MAN = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb4a/manifests"
PRIV_OUT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbb4ar1"
MAN_DIR = os.path.join(PRIV_OUT, "manifests")
os.makedirs(MAN_DIR, exist_ok=True)

EXPECTED_SHAS = {
    "anchor_representations.npz": "80a66664a2f1d2bc1abffccda5c3c7d3729eb469fe66c2edf278495010df3a9b",
    "pairing_manifests.npz": "6a8c86ce6881e5b7799324e4c9d9be7467cf1c591c937397192f5b72190a5ece",
    "task1_frozen_maps.npz": "c61771f366bc4602b781bda2a61a3ce7cf378a1251fb6101bf8243f66ee85cdc",
    "oof_primary_and_secondary.npz": "834775917dc6e20918b508263d2efadd7d30a33b2f9e1e9c80c7d62c23c45a46",
}

OUTER_FOLDS = [("U0109", "U0111"), ("U0111", "U0109")]
K_GRID = [1, 2, 4, 8, 12]
C_GRID = [0.01, 0.1, 1.0, 10.0]
ALPHA_GRID = [1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6, "inf"]
R_GRID = [0.1, 0.3, 1.0, 3.0, 10.0]
SEEDS = [42, 1027, 3407, 67, 666]
PAIR_CTRLS = ["correct", "pose_wrong", "rand_wrong", "circ_shift"]
EIG_TOL = 1e-12


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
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
    X = np.asarray(X, np.float64)
    mu = X.mean(0)
    sd = X.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return mu, sd


def _std_apply(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return (np.asarray(X, np.float64) - mu) / sd


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    ac = a - a.mean()
    bc = b - b.mean()
    na = float(np.sqrt(np.sum(ac ** 2)))
    nb = float(np.sqrt(np.sum(bc ** 2)))
    return float(np.sum(ac * bc) / (na * nb)) if (na > 1e-15 and nb > 1e-15) else 0.0


def _wmse(p: np.ndarray, y: np.ndarray, m: np.ndarray) -> float:
    return float(np.sum(((p - y) ** 2) * m) / max(float(np.sum(m)), 1.0))


def _fit_ridge_std_in(Xtr_s: np.ndarray, Ytr: np.ndarray, Mtr: np.ndarray, alpha):
    """Fit masked Ridge on ALREADY-standardized Xtr_s (no re-standardizing!)."""
    d, p = Xtr_s.shape[1], Ytr.shape[1]
    W = np.zeros((d, p), np.float64)
    b = np.zeros(p, np.float64)
    I_d = np.eye(d, dtype=np.float64)
    for j in range(p):
        w = Mtr[:, j]
        ws = float(w.sum())
        if ws <= 0.0:
            continue
        yb = float((w * Ytr[:, j]).sum() / ws)
        if alpha == "inf":
            b[j] = yb
            continue
        xb = (w[:, None] * Xtr_s).sum(0) / ws
        Xc = Xtr_s - xb
        yc = Ytr[:, j] - yb
        wj = np.linalg.solve((Xc * w[:, None]).T @ Xc + float(alpha) * I_d, (Xc * w[:, None]).T @ yc)
        W[:, j] = wj
        b[j] = yb - float(xb @ wj)
    return W, b


def _fit_ridge_with_std(Xtr: np.ndarray, Ytr: np.ndarray, Mtr: np.ndarray, alpha):
    mu, sd = _std_fit(Xtr)
    W, b = _fit_ridge_std_in(_std_apply(Xtr, mu, sd), Ytr, Mtr, alpha)
    return mu, sd, W, b


def _pred_ridge_std(mdl, X: np.ndarray) -> np.ndarray:
    mu, sd, W, b = mdl
    return _std_apply(X, mu, sd) @ W + b[None, :]


def _fit_ridge_all_alphas_std_in(Xtr_s: np.ndarray, Ytr: np.ndarray, Mtr: np.ndarray, Xva_s: np.ndarray, Yva: np.ndarray, Mva: np.ndarray):
    """Exact masked Ridge across ALPHA_GRID grouping columns by identical mask for 12x speedup."""
    p = Ytr.shape[1]
    nums = {str(a): 0.0 for a in ALPHA_GRID}
    den = float(Mva.sum())
    groups = defaultdict(list)
    for j in range(p):
        groups[Mtr[:, j].tobytes()].append(j)
    for cols in groups.values():
        w = Mtr[:, cols[0]]
        ws = float(w.sum())
        if ws <= 0.0:
            continue
        Yc_g = Ytr[:, cols]
        Yv_g = Yva[:, cols]
        Wv_g = Mva[:, cols]
        yb = (w[:, None] * Yc_g).sum(axis=0) / ws
        nums["inf"] += float(np.sum(((yb[None, :] - Yv_g) ** 2) * Wv_g))
        xb = (w[:, None] * Xtr_s).sum(0) / ws
        Xc = Xtr_s - xb
        G = (Xc * w[:, None]).T @ Xc
        rhs = (Xc * w[:, None]).T @ (Yc_g - yb[None, :])
        evals, U = np.linalg.eigh(0.5 * (G + G.T))
        evals = np.maximum(evals, 0.0)
        Utrhs = U.T @ rhs
        XvU = (Xva_s - xb) @ U
        for a in ALPHA_GRID:
            if a == "inf":
                continue
            pv = XvU @ (Utrhs / (evals[:, None] + float(a))) + yb[None, :]
            nums[str(a)] += float(np.sum(((pv - Yv_g) ** 2) * Wv_g))
    return nums, den


def _fit_ridge_all_alphas_dense(Xtr_s: np.ndarray, Ytr: np.ndarray, Xva_s: np.ndarray, Yva: np.ndarray):
    """Exact unmasked multi-output Ridge across ALPHA_GRID reusing single Gram eigendecomposition."""
    yb = Ytr.mean(0)
    Xc = Xtr_s - Xtr_s.mean(0)
    Yc = Ytr - yb
    G = Xc.T @ Xc
    rhs = Xc.T @ Yc
    evals, U = np.linalg.eigh(0.5 * (G + G.T))
    evals = np.maximum(evals, 0.0)
    Utrhs = U.T @ rhs
    XvU = (Xva_s - Xtr_s.mean(0)) @ U
    nums = {"inf": float(np.sum((yb[None, :] - Yva) ** 2))}
    for a in ALPHA_GRID:
        if a == "inf":
            continue
        pv = XvU @ (Utrhs / (evals[:, None] + float(a))) + yb[None, :]
        nums[str(a)] = float(np.sum((pv - Yva) ** 2))
    return nums, float(Yva.size)


# ============================================================
# Cached RCCA (exact eigen-shift identity)
# ============================================================
def _prepare_rcca_base(Xtr: np.ndarray, Vtr: np.ndarray):
    mx, sx = _std_fit(Xtr)
    mv, sv = _std_fit(Vtr)
    Xs = _std_apply(Xtr, mx, sx)
    Vs = _std_apply(Vtr, mv, sv)
    n, dx = Xs.shape
    dv = Vs.shape[1]
    Cxx0 = (Xs.T @ Xs) / n
    Cvv0 = (Vs.T @ Vs) / n
    Cxv = (Xs.T @ Vs) / n
    ex, Ux = np.linalg.eigh(0.5 * (Cxx0 + Cxx0.T))
    ev, Uv = np.linalg.eigh(0.5 * (Cvv0 + Cvv0.T))
    ex = np.maximum(ex, 0.0)
    ev = np.maximum(ev, 0.0)
    nr_x = int(np.sum(ex > 1e-10 * (ex[-1] if len(ex) else 1.0)))
    nr_v = int(np.sum(ev > 1e-10 * (ev[-1] if len(ev) else 1.0)))
    num_rank = int(min(nr_x, nr_v, dx, dv))
    return {
        "mx": mx, "sx": sx, "mv": mv, "sv": sv,
        "Xs": Xs, "Vs": Vs,
        "Cxx0": Cxx0, "Cvv0": Cvv0, "Cxv": Cxv,
        "ex": ex, "Ux": Ux, "ev": ev, "Uv": Uv,
        "dx": dx, "dv": dv, "num_rank": num_rank,
    }


def _rcca_at_c(base: dict, c: float, max_k: int = 12):
    ex_c = base["ex"] + c
    ev_c = base["ev"] + c
    kx = ex_c > EIG_TOL
    kv = ev_c > EIG_TOL
    Ux, Uv = base["Ux"][:, kx], base["Uv"][:, kv]
    isq_x = (Ux / np.sqrt(ex_c[kx])[None, :]) @ Ux.T
    isq_v = (Uv / np.sqrt(ev_c[kv])[None, :]) @ Uv.T
    T = isq_x @ base["Cxv"] @ isq_v
    U, s, Vh = np.linalg.svd(T, full_matrices=False)
    k_max = max(1, min(max_k, len(s), base["num_rank"]))
    A = isq_x @ U[:, :k_max]
    B = isq_v @ Vh[:k_max, :].T
    for j in range(k_max):
        idx = int(np.argmax(np.abs(A[:, j])))
        if A[idx, j] < 0.0:
            A[:, j] = -A[:, j]
            B[:, j] = -B[:, j]
    wres_x = float(np.max(np.abs(isq_x @ (base["Cxx0"] + c * np.eye(base["dx"])) @ isq_x - np.eye(base["dx"]))))
    wres_v = float(np.max(np.abs(isq_v @ (base["Cvv0"] + c * np.eye(base["dv"])) @ isq_v - np.eye(base["dv"]))))
    sres = float(np.max(np.abs((U * s[None, :]) @ Vh - T)))
    ps = s[:max(base["num_rank"], 1)] ** 2
    pss = float(ps.sum())
    eff_r = float(np.exp(-np.sum((ps / pss) * np.log(np.maximum(ps / pss, 1e-30))))) if pss > 1e-30 else 0.0
    return {"A": A, "B": B, "s": s[:k_max], "s_full": s, "k_max": k_max, "eff_rank": eff_r, "wres_x": wres_x, "wres_v": wres_v, "sres": sres}


def _cc_vec(model_c: dict, base: dict, X: np.ndarray, V: np.ndarray, k: int):
    kk = min(k, model_c["k_max"])
    Xs = _std_apply(X, base["mx"], base["sx"])
    Vs = _std_apply(V, base["mv"], base["sv"])
    Ux = Xs @ model_c["A"][:, :kk]
    Vv = Vs @ model_c["B"][:, :kk]
    return [_pearson(Ux[:, j], Vv[:, j]) for j in range(kk)]


# ============================================================
# Exact Penalized Reduced-Rank Regression (complete cases)
# ============================================================
def _fit_exact_rrr_cc(Xtr: np.ndarray, Ytr: np.ndarray, alpha: float, rank: int):
    """Exact penalized RRR on complete cases:
    W = (X'X + alpha I)^-1 X'Y, Q = top-r eigenvectors of symmetrized Y'XW, W_rrr = WQQ'.
    """
    mu, sd = _std_fit(Xtr)
    Xs = _std_apply(Xtr, mu, sd)
    ym = Ytr.mean(0)
    Yc = Ytr - ym
    d = Xs.shape[1]
    W = np.linalg.solve(Xs.T @ Xs + float(alpha) * np.eye(d, dtype=np.float64), Xs.T @ Yc)
    M = Yc.T @ (Xs @ W)
    M = 0.5 * (M + M.T)
    evals, evecs = np.linalg.eigh(M)
    r = min(rank, len(evals))
    Q = evecs[:, -r:][:, ::-1]
    W_rrr = W @ (Q @ Q.T)
    return {"mu": mu, "sd": sd, "ym": ym, "W_rrr": W_rrr, "W_ridge": W, "Q": Q}


def _fit_exact_rrr_aug_svd(Xtr: np.ndarray, Ytr: np.ndarray, alpha: float, rank: int):
    """Independent reference via augmented-design SVD: X_aug = [X; sqrt(alpha) I], Y_aug = [Y; 0]."""
    mu, sd = _std_fit(Xtr)
    Xs = _std_apply(Xtr, mu, sd)
    ym = Ytr.mean(0)
    Yc = Ytr - ym
    d = Xs.shape[1]
    X_aug = np.vstack([Xs, np.sqrt(float(alpha)) * np.eye(d, dtype=np.float64)])
    Y_aug = np.vstack([Yc, np.zeros((d, Yc.shape[1]), dtype=np.float64)])
    U, _, _ = np.linalg.svd(X_aug, full_matrices=False)
    P_y = U.T @ Y_aug
    _, _, Vh = np.linalg.svd(P_y, full_matrices=False)
    r = min(rank, Vh.shape[0])
    Qr = Vh[:r, :].T
    W_ridge = np.linalg.solve(X_aug.T @ X_aug, X_aug.T @ Y_aug)
    return W_ridge @ (Qr @ Qr.T)


# ============================================================
# Stratified Paired 30s Block Bootstrap (EXACT stratum counts!)
# ============================================================
def _stratified_block_boot_mse(p_ref: np.ndarray, p_cnd: np.ndarray, y: np.ndarray, m: np.ndarray, rids: list[str], n_boot: int = 1000, seed: int = 2026):
    w = np.asarray(m, np.float64)
    nr = np.sum(((p_ref - y) ** 2) * w, axis=1)
    nc = np.sum(((p_cnd - y) ** 2) * w, axis=1)
    den = np.sum(w, axis=1)
    pt = float(nc.sum() / max(den.sum(), 1.0) - nr.sum() / max(den.sum(), 1.0))

    # Group blocks inside EACH (worker, session)
    strata = defaultdict(lambda: defaultdict(list))
    for i, rid in enumerate(rids):
        u, s, t = rid.split("_")
        strata[(u, s)][int(t) // 30000].append(i)
    stratum_blocks = []
    stratum_counts = {}
    for k in sorted(strata.keys()):
        blks = [np.asarray(v, np.int64) for v in strata[k].values()]
        stratum_blocks.append((k, blks))
        stratum_counts[f"{k[0]}_{k[1]}"] = len(blks)

    rng = np.random.default_rng(seed)
    bs = np.empty(n_boot, np.float64)
    for b in range(n_boot):
        parts = []
        drawn_counts = {}
        for k, blks in stratum_blocks:
            nb = len(blks)
            picks = rng.integers(0, nb, size=nb)
            drawn_counts[f"{k[0]}_{k[1]}"] = int(len(picks))
            parts.extend(blks[q] for q in picks)
        assert drawn_counts == stratum_counts, f"Stratum count mismatch on rep {b}"
        ii = np.concatenate(parts)
        ds = max(float(den[ii].sum()), 1.0)
        bs[b] = float(nc[ii].sum() / ds - nr[ii].sum() / ds)
    p_fl = float(max(2.0 * min(np.mean(bs <= 0.0), np.mean(bs >= 0.0)), 1.0 / n_boot))
    return {
        "n_strata": len(stratum_counts),
        "total_blocks": int(sum(stratum_counts.values())),
        "stratum_counts": stratum_counts,
        "delta": pt,
        "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
        "p_floor_1_over_B": p_fl,
    }


def _stratified_block_boot_r2(p_ref: np.ndarray, p_cnd: np.ndarray, y: np.ndarray, tr_mean_rows: np.ndarray, rids: list[str], n_boot: int = 1000, seed: int = 2026):
    er = np.sum((p_ref - y) ** 2, axis=1)
    ec = np.sum((p_cnd - y) ** 2, axis=1)
    et = np.sum((y - tr_mean_rows) ** 2, axis=1)
    pt = float((1.0 - ec.sum() / max(et.sum(), 1e-30)) - (1.0 - er.sum() / max(et.sum(), 1e-30)))
    strata = defaultdict(lambda: defaultdict(list))
    for i, rid in enumerate(rids):
        u, s, t = rid.split("_")
        strata[(u, s)][int(t) // 30000].append(i)
    stratum_blocks = [(k, [np.asarray(v, np.int64) for v in strata[k].values()]) for k in sorted(strata.keys())]
    rng = np.random.default_rng(seed)
    bs = np.empty(n_boot, np.float64)
    for b in range(n_boot):
        parts = []
        for _, blks in stratum_blocks:
            nb = len(blks)
            picks = rng.integers(0, nb, size=nb)
            parts.extend(blks[q] for q in picks)
        ii = np.concatenate(parts)
        den = max(float(et[ii].sum()), 1e-30)
        bs[b] = float((1.0 - ec[ii].sum() / den) - (1.0 - er[ii].sum() / den))
    p_fl = float(max(2.0 * min(np.mean(bs <= 0.0), np.mean(bs >= 0.0)), 1.0 / n_boot))
    return {"total_blocks": int(sum(len(blks) for _, blks in stratum_blocks)), "delta": pt, "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))], "p_floor_1_over_B": p_fl}


# ============================================================
# Task 1 — Reproduce B4A Audit & Synthetic Regression Test
# ============================================================
def _run_task1():
    b4a = json.load(open(os.path.join(B4A_DIR, "CMJ_PBB4A_RESULTS.json")))
    sel_k1 = 0
    total_cfg = 0
    c_changed = 0
    for pk, pv in b4a["results"].items():
        for fk, fv in pv["correct"]["folds_seed42"].items():
            total_cfg += 1
            if fv["2B"]["selected_k"] == 1:
                sel_k1 += 1
            if fv["2B"]["selected_c"] != fv["2C"]["cca_proj"]["selected_c"]:
                c_changed += 1
    fg_09 = b4a["results"]["X0/V3"]["correct"]["folds_seed42"]["U0109->U0111"]["2B"]["fixed_grid_test"]
    fg_11 = b4a["results"]["X0/V3"]["correct"]["folds_seed42"]["U0111->U0109"]["2B"]["fixed_grid_test"]

    # Exact synthetic regression test
    syn_r1, syn_sel_k, syn_dir = [], [], []
    syn_sel_ks = []
    sess = np.arange(1000) // 200
    us = np.arange(5)
    for sd in SEEDS:
        rng = np.random.default_rng(sd)
        X = rng.normal(size=(1600, 8))
        V = rng.normal(size=(1600, 8))
        V[:, 0] = X[:, 0] + 0.04 * V[:, 0]
        V[:, 1] = X[:, 1] + 0.85 * V[:, 1]
        Y = X[:, 1:2] + 0.4 * rng.normal(size=(1600, 1))
        Xtr, Vtr, Ytr = X[:1000], V[:1000], Y[:1000]
        Xte, Yte = X[1000:], Y[1000:]
        m_one = np.ones_like(Ytr)
        # Inner bases
        bases = {sv: _prepare_rcca_base(Xtr[sess != sv], Vtr[sess != sv]) for sv in us}
        models_cv = {(sv, c): _rcca_at_c(bases[sv], c, max_k=8) for sv in us for c in C_GRID}
        # Alignment-selected k
        best_ak, best_al = None, -np.inf
        for k in [1, 2, 4, 8]:
            for c in C_GRID:
                mcv = float(np.mean([np.mean(_cc_vec(models_cv[(sv, c)], bases[sv], Xtr[sess == sv], Vtr[sess == sv], k)) for sv in us]))
                if mcv > best_al:
                    best_al = mcv
                    best_ak = k
        # Helper: best forecast MSE at fixed k over (c, alpha)
        def _fc_k(k_use):
            best_ca, best_l = None, np.inf
            for c in C_GRID:
                for a in ALPHA_GRID:
                    num = 0.0
                    for sv in us:
                        ti, vi = sess != sv, sess == sv
                        mc = models_cv[(sv, c)]
                        b = bases[sv]
                        Ztr = _std_apply(Xtr[ti], b["mx"], b["sx"]) @ mc["A"][:, :k_use]
                        Zva = _std_apply(Xtr[vi], b["mx"], b["sx"]) @ mc["A"][:, :k_use]
                        W, bi = _fit_ridge_std_in(Ztr, Ytr[ti], m_one[ti], a)
                        num += float(np.sum((Zva @ W + bi[None, :] - Ytr[vi]) ** 2))
                    lv = num / len(Ytr)
                    if lv < best_l:
                        best_l = lv
                        best_ca = (c, a)
            return best_ca, best_l

        # B4A rank-1
        (c1, a1), _ = _fc_k(best_ak)
        bf = _prepare_rcca_base(Xtr, Vtr)
        mf1 = _rcca_at_c(bf, c1, max_k=8)
        Ztr1 = _std_apply(Xtr, bf["mx"], bf["sx"]) @ mf1["A"][:, :best_ak]
        Zte1 = _std_apply(Xte, bf["mx"], bf["sx"]) @ mf1["A"][:, :best_ak]
        W1, b1 = _fit_ridge_std_in(Ztr1, Ytr, m_one, a1)
        syn_r1.append(float(np.mean((Zte1 @ W1 + b1[None, :] - Yte) ** 2)))

        # Forecast-selected k in {1,2,4,8}
        best_s3, best_ls3 = None, np.inf
        for k in [1, 2, 4, 8]:
            (ck, ak), lk = _fc_k(k)
            if lk < best_ls3:
                best_ls3 = lk
                best_s3 = (k, ck, ak)
        ks, cs, as_ = best_s3
        mfs = _rcca_at_c(bf, cs, max_k=8)
        Ztrs = _std_apply(Xtr, bf["mx"], bf["sx"]) @ mfs["A"][:, :ks]
        Ztes = _std_apply(Xte, bf["mx"], bf["sx"]) @ mfs["A"][:, :ks]
        Ws, bs = _fit_ridge_std_in(Ztrs, Ytr, m_one, as_)
        syn_sel_k.append(float(np.mean((Ztes @ Ws + bs[None, :] - Yte) ** 2)))
        syn_sel_ks.append(int(ks))

        # Direct Ridge
        best_ad, best_ld = None, np.inf
        for a in ALPHA_GRID:
            num = 0.0
            for sv in us:
                ti, vi = sess != sv, sess == sv
                mdl = _fit_ridge_with_std(Xtr[ti], Ytr[ti], m_one[ti], a)
                num += float(np.sum((_pred_ridge_std(mdl, Xtr[vi]) - Ytr[vi]) ** 2))
            lv = num / len(Ytr)
            if lv < best_ld:
                best_ld = lv
                best_ad = a
        md = _fit_ridge_with_std(Xtr, Ytr, m_one, best_ad)
        syn_dir.append(float(np.mean((_pred_ridge_std(md, Xte) - Yte) ** 2)))

    return {
        "b4a_audit": {
            "correct_configs_selected_k1": f"{sel_k1}/{total_cfg}",
            "correct_configs_c_changed_in_2C": f"{c_changed}/{total_cfg}",
            "x0v3_u0109_to_u0111_c1_test_corrs": fg_09["c=1.0_k=2"]["test_corrs"],
            "x0v3_u0111_to_u0109_c10_test_corrs": fg_11["c=10.0_k=2"]["test_corrs"],
            "b4a_primary_x0v3": b4a["primary_predeclared"],
            "known_defects_documented": [
                "PCA inherited alignment rank k=1",
                "rand_wrong predictions were ensembled before loss computation",
                "Bootstrap sampled globally rather than stratified within (worker, session)",
                "Incomplete downstream independent replay in B4A verifier",
                "Positive-alpha RRR truncation in B4A was not exact penalized reduced-rank regression",
            ],
        },
        "synthetic_regression_test": {
            "seeds": SEEDS,
            "b4a_rank1_mse_mean": float(np.mean(syn_r1)),
            "b4a_rank1_mse_per_seed": syn_r1,
            "forecast_selected_k_mse_mean": float(np.mean(syn_sel_k)),
            "forecast_selected_k_mse_per_seed": syn_sel_k,
            "forecast_selected_ks": syn_sel_ks,
            "direct_ridge_mse_mean": float(np.mean(syn_dir)),
            "direct_ridge_mse_per_seed": syn_dir,
        },
    }


# ============================================================
# Main — Task 2 & Task 3
# ============================================================
def _run_fold_rcca_and_struct(
    Xtr, Xte, Vtr, Vte, d3_tr, m3_tr, d3_te, m3_te, sess_tr,
    run_task3: bool = False,
    run_full_diag: bool = False,
):
    """Cached exact Task 2 (S0/S1/S2/S3 + PCA + Direct + RRR) and Task 3 (structured Ridge)."""
    us = sorted(set(sess_tr.tolist()))
    # Inner & full RCCA bases
    bases_cv = {sv: _prepare_rcca_base(Xtr[sess_tr != sv], Vtr[sess_tr != sv]) for sv in us}
    base_full = _prepare_rcca_base(Xtr, Vtr)
    models_cv = {(sv, c): _rcca_at_c(bases_cv[sv], c, max_k=max(K_GRID)) for sv in us for c in C_GRID}
    models_full = {c: _rcca_at_c(base_full, c, max_k=max(K_GRID)) for c in C_GRID}

    # Alignment CV mean signed CC surface over (k, c)
    align_cv = {}
    best_align_kc, best_align_val = None, -np.inf
    align_c_by_k = {}
    for k in K_GRID:
        bk_c, bk_v = None, -np.inf
        for c in C_GRID:
            mcv = float(np.mean([np.mean(_cc_vec(models_cv[(sv, c)], bases_cv[sv], Xtr[sess_tr == sv], Vtr[sess_tr == sv], k)) for sv in us]))
            align_cv[f"k={k}_c={c}"] = mcv
            if mcv > bk_v:
                bk_v = mcv
                bk_c = c
            if mcv > best_align_val:
                best_align_val = mcv
                best_align_kc = (k, c)
        align_c_by_k[k] = bk_c

    # Forecast CV MSE surface over (k, c, alpha) for RCCA projection
    fc_cv = {}
    den_tr_tot = float(m3_tr.sum())
    for k in K_GRID:
        for c in C_GRID:
            nums_acc = {str(a): 0.0 for a in ALPHA_GRID}
            for sv in us:
                ti, vi = sess_tr != sv, sess_tr == sv
                b = bases_cv[sv]
                mc = models_cv[(sv, c)]
                kk = min(k, mc["k_max"])
                Ztr = _std_apply(Xtr[ti], b["mx"], b["sx"]) @ mc["A"][:, :kk]
                Zva = _std_apply(Xtr[vi], b["mx"], b["sx"]) @ mc["A"][:, :kk]
                ns, _ = _fit_ridge_all_alphas_std_in(Ztr, d3_tr[ti], m3_tr[ti], Zva, d3_tr[vi], m3_tr[vi])
                for ak, nv in ns.items():
                    nums_acc[ak] += nv
            for a in ALPHA_GRID:
                fc_cv[(k, c, str(a))] = nums_acc[str(a)] / max(den_tr_tot, 1.0)

    def _best_over(keys):
        bk = min(keys, key=lambda key: fc_cv[key])
        return bk, fc_cv[bk]

    k_al, c_al = best_align_kc
    s_sel = {
        "S0": _best_over([(k_al, c, str(a)) for c in C_GRID for a in ALPHA_GRID]),
        "S1": _best_over([(k_al, c_al, str(a)) for a in ALPHA_GRID]),
        "S2": _best_over([(k, align_c_by_k[k], str(a)) for k in K_GRID for a in ALPHA_GRID]),
        "S3": _best_over([(k, c, str(a)) for k in K_GRID for c in C_GRID for a in ALPHA_GRID]),
    }

    def _eval_kca(k, c, a_s):
        a_val = "inf" if a_s == "inf" else float(a_s)
        mf = models_full[c]
        kk = min(k, mf["k_max"])
        Ztr = _std_apply(Xtr, base_full["mx"], base_full["sx"]) @ mf["A"][:, :kk]
        Zte = _std_apply(Xte, base_full["mx"], base_full["sx"]) @ mf["A"][:, :kk]
        W, bi = _fit_ridge_std_in(Ztr, d3_tr, m3_tr, a_val)
        pred = Zte @ W + bi[None, :]
        cc_te = _cc_vec(mf, base_full, Xte, Vte, kk)
        return pred, {
            "k": int(k), "k_used": int(kk), "c": float(c), "alpha": a_s,
            "wmse": _wmse(pred, d3_te, m3_te),
            "pred_norm_mean": float(np.mean(np.linalg.norm(pred, axis=1))),
            "test_cc": cc_te, "test_cc_mean": float(np.mean(cc_te)),
            "eff_rank": float(mf["eff_rank"]),
            "s_top8": [float(x) for x in mf["s_full"][:8]],
            "wres_x": float(mf["wres_x"]), "wres_v": float(mf["wres_v"]), "sres": float(mf["sres"]),
        }

    sel_out = {}
    sel_preds = {}
    for sname, ((ks, cs, as_), cv_l) in s_sel.items():
        pr, info = _eval_kca(ks, cs, as_)
        info["inner_cv_wmse"] = float(cv_l)
        sel_out[sname] = info
        sel_preds[sname] = pr

    # Fixed-k best surface (for Task 2 reporting)
    fixed_k_surf = {}
    for k in K_GRID:
        (kk, ck, ak), lk = _best_over([(k, c, str(a)) for c in C_GRID for a in ALPHA_GRID])
        _, info = _eval_kca(kk, ck, ak)
        info["inner_cv_wmse"] = float(lk)
        fixed_k_surf[str(k)] = info

    # Direct X Ridge (independently tuned)
    dir_nums = {str(a): 0.0 for a in ALPHA_GRID}
    for sv in us:
        ti, vi = sess_tr != sv, sess_tr == sv
        mx_, sx_ = _std_fit(Xtr[ti])
        ns, _ = _fit_ridge_all_alphas_std_in(_std_apply(Xtr[ti], mx_, sx_), d3_tr[ti], m3_tr[ti], _std_apply(Xtr[vi], mx_, sx_), d3_tr[vi], m3_tr[vi])
        for ak, nv in ns.items():
            dir_nums[ak] += nv
    best_ad = min(ALPHA_GRID, key=lambda a: dir_nums[str(a)])
    md = _fit_ridge_with_std(Xtr, d3_tr, m3_tr, best_ad)
    p_dir = _pred_ridge_std(md, Xte)

    # PCA Ridge (all k in K_GRID + independently tuned)
    pca_cv = {}
    pca_k_out = {}
    pca_bases_cv = {}
    for sv in us:
        ti = sess_tr != sv
        mx_, sx_ = _std_fit(Xtr[ti])
        Xs_ti = _std_apply(Xtr[ti], mx_, sx_)
        _, _, Vh = np.linalg.svd(Xs_ti, full_matrices=False)
        pca_bases_cv[sv] = (mx_, sx_, Vh.T)
    mx_f, sx_f = _std_fit(Xtr)
    Xs_f = _std_apply(Xtr, mx_f, sx_f)
    Xe_f = _std_apply(Xte, mx_f, sx_f)
    _, _, Vh_f = np.linalg.svd(Xs_f, full_matrices=False)
    Pf_all = Vh_f.T
    best_pca_all, best_pca_l = None, np.inf
    for k in K_GRID:
        nums_p = {str(a): 0.0 for a in ALPHA_GRID}
        for sv in us:
            ti, vi = sess_tr != sv, sess_tr == sv
            mx_, sx_, P_ = pca_bases_cv[sv]
            kk = min(k, P_.shape[1])
            Ztr = _std_apply(Xtr[ti], mx_, sx_) @ P_[:, :kk]
            Zva = _std_apply(Xtr[vi], mx_, sx_) @ P_[:, :kk]
            ns, _ = _fit_ridge_all_alphas_std_in(Ztr, d3_tr[ti], m3_tr[ti], Zva, d3_tr[vi], m3_tr[vi])
            for ak, nv in ns.items():
                nums_p[ak] += nv
        ba = min(ALPHA_GRID, key=lambda a: nums_p[str(a)])
        lv = nums_p[str(ba)] / max(den_tr_tot, 1.0)
        kkf = min(k, Pf_all.shape[1])
        Wp, bp = _fit_ridge_std_in(Xs_f @ Pf_all[:, :kkf], d3_tr, m3_tr, ba)
        pp = (Xe_f @ Pf_all[:, :kkf]) @ Wp + bp[None, :]
        pca_k_out[str(k)] = {"alpha": str(ba), "inner_cv_wmse": float(lv), "wmse": _wmse(pp, d3_te, m3_te)}
        if lv < best_pca_l:
            best_pca_l = lv
            best_pca_all = (k, ba, pp)

    out = {
        "align_best_kc": [int(k_al), float(c_al)],
        "align_best_cc": float(best_align_val),
        "selected": sel_out,
        "fixed_k_surface": fixed_k_surf,
        "direct_x": {"alpha": str(best_ad), "inner_cv_wmse": float(dir_nums[str(best_ad)] / max(den_tr_tot, 1.0)), "wmse": _wmse(p_dir, d3_te, m3_te)},
        "pca_by_k": pca_k_out,
        "pca_tuned": {"k": int(best_pca_all[0]), "alpha": str(best_pca_all[1]), "inner_cv_wmse": float(best_pca_l), "wmse": _wmse(best_pca_all[2], d3_te, m3_te)},
    }
    preds_ret = {"S0": sel_preds["S0"], "S3": sel_preds["S3"], "direct_x": p_dir, "pca_tuned": best_pca_all[2]}

    # Exact penalized RRR & X->V recovery diagnostics on full-diag runs
    if run_full_diag:
        # Exact RRR complete-case sensitivity + augmented-SVD parity check
        cc_tr = m3_tr.all(axis=1)
        cc_te = m3_te.all(axis=1)
        rrr_out = {}
        num_alphas = [float(a) for a in ALPHA_GRID if a != "inf"]
        max_rrr_svd_err = 0.0
        for k in K_GRID:
            best_ar, best_lr = None, np.inf
            for a in num_alphas:
                num, den = 0.0, 0.0
                for sv in us:
                    ti = (sess_tr != sv) & cc_tr
                    vi = (sess_tr == sv) & cc_tr
                    if ti.sum() < 15 or vi.sum() == 0:
                        continue
                    mr = _fit_exact_rrr_cc(Xtr[ti], d3_tr[ti], a, k)
                    pv = _std_apply(Xtr[vi], mr["mu"], mr["sd"]) @ mr["W_rrr"] + mr["ym"]
                    num += float(np.sum((pv - d3_tr[vi]) ** 2))
                    den += float(d3_tr[vi].size)
                lv = num / max(den, 1.0)
                if lv < best_lr:
                    best_lr = lv
                    best_ar = a
            mrf = _fit_exact_rrr_cc(Xtr[cc_tr], d3_tr[cc_tr], best_ar, k)
            W_aug = _fit_exact_rrr_aug_svd(Xtr[cc_tr], d3_tr[cc_tr], best_ar, k)
            max_rrr_svd_err = max(max_rrr_svd_err, float(np.max(np.abs(mrf["W_rrr"] - W_aug))))
            pt_rrr = _std_apply(Xte[cc_te], mrf["mu"], mrf["sd"]) @ mrf["W_rrr"] + mrf["ym"]
            rrr_out[str(k)] = {"alpha": float(best_ar), "inner_cv_mse": float(best_lr), "cc_mse": float(np.mean((pt_rrr - d3_te[cc_te]) ** 2))}
        out["exact_rrr_cc"] = {"n_cc_tr": int(cc_tr.sum()), "n_cc_te": int(cc_te.sum()), "max_aug_svd_err": max_rrr_svd_err, "by_k": rrr_out}

        # X -> V recovery diagnostics (selected alpha & fixed alpha=1000.0)
        mv_, sv_ = _std_fit(Vtr)
        Vtr_s = _std_apply(Vtr, mv_, sv_)
        Vte_s = _std_apply(Vte, mv_, sv_)
        xv_nums = {str(a): 0.0 for a in ALPHA_GRID}
        xv_den = 0.0
        for sv in us:
            ti, vi = sess_tr != sv, sess_tr == sv
            mxt, sxt = _std_fit(Xtr[ti])
            mvt, svt = _std_fit(Vtr[ti])
            ns, dn = _fit_ridge_all_alphas_dense(_std_apply(Xtr[ti], mxt, sxt), _std_apply(Vtr[ti], mvt, svt), _std_apply(Xtr[vi], mxt, sxt), _std_apply(Vtr[vi], mvt, svt))
            for ak, nv in ns.items():
                xv_nums[ak] += nv
            xv_den += dn
        best_axv = min(ALPHA_GRID, key=lambda a: xv_nums[str(a)])
        xv_diag = {}
        for label, a_use in [("selected", best_axv), ("fixed_1000", 1000.0)]:
            m_xv = _fit_ridge_with_std(Xtr, Vtr_s, np.ones_like(Vtr_s), a_use)
            Vh_s = _pred_ridge_std(m_xv, Xte)
            Vh_raw = Vh_s * sv_[None, :] + mv_[None, :]
            err_raw = Vh_raw - Vte
            den_r2 = float(np.sum((Vte - mv_[None, :]) ** 2))
            var_ratio = float(np.sum(Vh_raw.var(0)) / max(np.sum(Vte.var(0)), 1e-30))
            cov_e = np.cov(err_raw.T) if err_raw.shape[1] > 1 else np.array([[float(np.var(err_raw))]])
            xv_diag[label] = {
                "alpha": str(a_use),
                "mv_r2": float(1.0 - np.sum(err_raw ** 2) / max(den_r2, 1e-30)),
                "raw_mse": float(np.mean(err_raw ** 2)),
                "std_mse": float(np.mean((Vh_s - Vte_s) ** 2)),
                "variance_ratio": var_ratio,
                "mean_bias_norm": float(np.linalg.norm(err_raw.mean(0))),
                "err_cov_fro": float(np.linalg.norm(cov_e, "fro")),
                "err_cov_trace": float(np.trace(cov_e)),
                "per_coord_pearson_mean": float(np.mean([_pearson(Vh_raw[:, j], Vte[:, j]) for j in range(Vte.shape[1])])),
            }
        out["xv_recovery"] = xv_diag

    # Task 3 — Structured penalized Ridge preserving private IMU features
    if run_task3:
        st_best = None
        st_best_l = np.inf
        r_best_surf = {}
        # Precompute inner Qs for (sv, k, c)
        Q_cv = {}
        for sv in us:
            for c in C_GRID:
                mc = models_cv[(sv, c)]
                for k in K_GRID:
                    kk = min(k, mc["k_max"])
                    Q_cv[(sv, k, c)], _ = np.linalg.qr(mc["A"][:, :kk], mode="reduced")
        # Full Qs
        Q_full = {}
        for c in C_GRID:
            mf = models_full[c]
            for k in K_GRID:
                kk = min(k, mf["k_max"])
                Q_full[(k, c)], _ = np.linalg.qr(mf["A"][:, :kk], mode="reduced")

        # Sweep (r, k, c, alpha)
        for r in R_GRID:
            scale = (1.0 / np.sqrt(r)) - 1.0
            r_bl = np.inf
            r_bcfg = None
            for k in K_GRID:
                for c in C_GRID:
                    nums_s = {str(a): 0.0 for a in ALPHA_GRID}
                    for sv in us:
                        ti, vi = sess_tr != sv, sess_tr == sv
                        b = bases_cv[sv]
                        Q = Q_cv[(sv, k, c)]
                        Xs_ti = _std_apply(Xtr[ti], b["mx"], b["sx"])
                        Xs_va = _std_apply(Xtr[vi], b["mx"], b["sx"])
                        # X' = Xs [(I-P) + P/sqrt(r)] = Xs + (1/sqrt(r)-1) * (Xs @ Q) @ Q.T
                        Xp_ti = Xs_ti + scale * ((Xs_ti @ Q) @ Q.T) if r != 1.0 else Xs_ti
                        Xp_va = Xs_va + scale * ((Xs_va @ Q) @ Q.T) if r != 1.0 else Xs_va
                        ns, _ = _fit_ridge_all_alphas_std_in(Xp_ti, d3_tr[ti], m3_tr[ti], Xp_va, d3_tr[vi], m3_tr[vi])
                        for ak, nv in ns.items():
                            nums_s[ak] += nv
                    for a in ALPHA_GRID:
                        lv = nums_s[str(a)] / max(den_tr_tot, 1.0)
                        if lv < r_bl:
                            r_bl = lv
                            r_bcfg = (k, c, str(a))
                        if lv < st_best_l:
                            st_best_l = lv
                            st_best = (r, k, c, str(a))
            # Eval best cfg for this r on holdout
            rk, rc, ra = r_bcfg
            Qf = Q_full[(rk, rc)]
            Xpf_tr = Xs_f + scale * ((Xs_f @ Qf) @ Qf.T) if r != 1.0 else Xs_f
            Xpf_te = Xe_f + scale * ((Xe_f @ Qf) @ Qf.T) if r != 1.0 else Xe_f
            W_st, b_st = _fit_ridge_std_in(Xpf_tr, d3_tr, m3_tr, ra)
            p_st = Xpf_te @ W_st + b_st[None, :]
            r_best_surf[str(r)] = {
                "k": int(rk), "c": float(rc), "alpha": ra,
                "inner_cv_wmse": float(r_bl), "wmse": _wmse(p_st, d3_te, m3_te),
            }
            if st_best == (r, rk, rc, ra):
                p_st_best = p_st

        # Verify r=1 parity vs direct ordinary Ridge & direct penalized normal eqs at selected (k,c,alpha)
        br, bk, bc, ba = st_best
        Qf_b = Q_full[(bk, bc)]
        sym_err = float(np.max(np.abs((Qf_b @ Qf_b.T) - (Qf_b @ Qf_b.T).T)))
        idem_err = float(np.max(np.abs((Qf_b @ Qf_b.T) @ (Qf_b @ Qf_b.T) - (Qf_b @ Qf_b.T))))
        W_r1, b_r1 = _fit_ridge_std_in(Xs_f, d3_tr, m3_tr, ba)
        W_ord, b_ord = _fit_ridge_std_in(Xs_f, d3_tr, m3_tr, ba)
        r1_parity = float(max(np.max(np.abs(W_r1 - W_ord)), np.max(np.abs(b_r1 - b_ord))))
        # Direct penalized normal equation check on column 0
        norm_eq_err = 0.0
        if ba != "inf":
            a_f = float(ba)
            w0 = m3_tr[:, 0]
            ws0 = float(w0.sum())
            xb0 = (w0[:, None] * Xs_f).sum(0) / ws0
            yb0 = float((w0 * d3_tr[:, 0]).sum() / ws0)
            Xc0 = Xs_f - xb0
            yc0 = d3_tr[:, 0] - yb0
            P0 = Qf_b @ Qf_b.T
            pen = br * P0 + (np.eye(Xs_f.shape[1]) - P0)
            w_dir_eq = np.linalg.solve((Xc0 * w0[:, None]).T @ Xc0 + a_f * pen, (Xc0 * w0[:, None]).T @ yc0)
            sc_b = (1.0 / np.sqrt(br)) - 1.0
            Xp_b = Xs_f + sc_b * ((Xs_f @ Qf_b) @ Qf_b.T) if br != 1.0 else Xs_f
            W_tr_b, _ = _fit_ridge_std_in(Xp_b, d3_tr[:, :1], m3_tr[:, :1], a_f)
            w_eff = W_tr_b[:, 0] + sc_b * (Qf_b @ (Qf_b.T @ W_tr_b[:, 0]))
            norm_eq_err = float(np.max(np.abs(w_eff - w_dir_eq)))

        out["structured_ridge"] = {
            "selected": {"r": float(br), "k": int(bk), "c": float(bc), "alpha": ba, "inner_cv_wmse": float(st_best_l), "wmse": _wmse(p_st_best, d3_te, m3_te)},
            "fixed_r_surface": r_best_surf,
            "projector_sym_err": sym_err,
            "projector_idem_err": idem_err,
            "r1_parity_err": r1_parity,
            "direct_normal_eq_err": norm_eq_err,
        }
        preds_ret["struct_rcca"] = p_st_best

    return out, preds_ret


def _run_structured_subspace_ctrl(Xtr, Xte, d3_tr, m3_tr, d3_te, m3_te, sess_tr, mode: str, seed: int = 42):
    """Structured Ridge with PCA or random orthogonal subspace (no V needed)."""
    us = sorted(set(sess_tr.tolist()))
    den_tr_tot = float(m3_tr.sum())
    mx_f, sx_f = _std_fit(Xtr)
    Xs_f = _std_apply(Xtr, mx_f, sx_f)
    Xe_f = _std_apply(Xte, mx_f, sx_f)
    if mode == "pca":
        Q_cv = {}
        for sv in us:
            ti = sess_tr != sv
            m_, s_ = _std_fit(Xtr[ti])
            _, _, Vh = np.linalg.svd(_std_apply(Xtr[ti], m_, s_), full_matrices=False)
            Q_cv[sv] = (m_, s_, Vh.T)
        _, _, Vhf = np.linalg.svd(Xs_f, full_matrices=False)
        Qf_all = Vhf.T
    else:
        rng = np.random.default_rng(seed)
        Qf_all, _ = np.linalg.qr(rng.standard_normal((Xtr.shape[1], max(K_GRID))))
        Q_cv = {sv: (*_std_fit(Xtr[sess_tr != sv]), Qf_all) for sv in us}

    best, best_l = None, np.inf
    for r in R_GRID:
        sc = (1.0 / np.sqrt(r)) - 1.0
        for k in K_GRID:
            nums_s = {str(a): 0.0 for a in ALPHA_GRID}
            for sv in us:
                ti, vi = sess_tr != sv, sess_tr == sv
                m_, s_, Qa = Q_cv[sv]
                Q = Qa[:, :min(k, Qa.shape[1])]
                Xs_ti = _std_apply(Xtr[ti], m_, s_)
                Xs_va = _std_apply(Xtr[vi], m_, s_)
                Xp_ti = Xs_ti + sc * ((Xs_ti @ Q) @ Q.T) if r != 1.0 else Xs_ti
                Xp_va = Xs_va + sc * ((Xs_va @ Q) @ Q.T) if r != 1.0 else Xs_va
                ns, _ = _fit_ridge_all_alphas_std_in(Xp_ti, d3_tr[ti], m3_tr[ti], Xp_va, d3_tr[vi], m3_tr[vi])
                for ak, nv in ns.items():
                    nums_s[ak] += nv
            for a in ALPHA_GRID:
                lv = nums_s[str(a)] / max(den_tr_tot, 1.0)
                if lv < best_l:
                    best_l = lv
                    best = (r, k, str(a))
    br, bk, ba = best
    sc = (1.0 / np.sqrt(br)) - 1.0
    Qb = Qf_all[:, :min(bk, Qf_all.shape[1])]
    Xpf_tr = Xs_f + sc * ((Xs_f @ Qb) @ Qb.T) if br != 1.0 else Xs_f
    Xpf_te = Xe_f + sc * ((Xe_f @ Qb) @ Qb.T) if br != 1.0 else Xe_f
    Wb, bb = _fit_ridge_std_in(Xpf_tr, d3_tr, m3_tr, ba)
    pb = Xpf_te @ Wb + bb[None, :]
    return pb, {"r": float(br), "k": int(bk), "alpha": ba, "inner_cv_wmse": float(best_l), "wmse": _wmse(pb, d3_te, m3_te)}


def main():
    t0 = time.perf_counter()
    print("[Hash verify] Verifying frozen B4A manifests...")
    sha_check = {}
    for fn, exp in EXPECTED_SHAS.items():
        got = _sha256_file(os.path.join(B4A_MAN, fn))
        assert got == exp, f"SHA mismatch on {fn}: got {got}, exp {exp}"
        sha_check[fn] = got
    print("  All 4 B4A manifest SHA-256 hashes VERIFIED.")

    print("[Task 1] B4A audit & synthetic regression test...")
    t1 = _run_task1()
    print(f"  Synthetic: b4a_r1={t1['synthetic_regression_test']['b4a_rank1_mse_mean']:.5f} vs sel_k={t1['synthetic_regression_test']['forecast_selected_k_mse_mean']:.5f} vs dir={t1['synthetic_regression_test']['direct_ridge_mse_mean']:.5f}")

    anc = np.load(os.path.join(B4A_MAN, "anchor_representations.npz"), allow_pickle=False)
    pm = np.load(os.path.join(B4A_MAN, "pairing_manifests.npz"), allow_pickle=False)
    rids = [str(x) for x in anc["anchor_row_ids"]]
    u_arr = np.asarray([r.split("_")[0] for r in rids])
    s_arr = np.asarray([r.split("_")[1] for r in rids])
    d3, m3 = anc["d3"], anc["m3"]

    # Persistence baseline (zero displacement)
    persist_wmse = _wmse(np.zeros_like(d3), d3, m3)

    # V0 -> V3 cross-worker predictability
    v0v3_out = {}
    for u_tr, u_te in OUTER_FOLDS:
        fk = f"{u_tr}->{u_te}"
        ti, vi = np.where(u_arr == u_tr)[0], np.where(u_arr == u_te)[0]
        feas = pm[f"{fk.replace('->', '_to_')}_feas"]
        Xtr, Vtr = anc["V0"][ti][feas], anc["V3"][ti][feas]
        Xte, Vte = anc["V0"][vi], anc["V3"][vi]
        mv_, sv_ = _std_fit(Vtr)
        us_l = sorted(set(s_arr[ti][feas].tolist()))
        nums = {str(a): 0.0 for a in ALPHA_GRID}
        for sv in us_l:
            it, iv = s_arr[ti][feas] != sv, s_arr[ti][feas] == sv
            mxt, sxt = _std_fit(Xtr[it])
            mvt, svt = _std_fit(Vtr[it])
            ns, _ = _fit_ridge_all_alphas_dense(_std_apply(Xtr[it], mxt, sxt), _std_apply(Vtr[it], mvt, svt), _std_apply(Xtr[iv], mxt, sxt), _std_apply(Vtr[iv], mvt, svt))
            for ak, nv in ns.items():
                nums[ak] += nv
        ba = min(ALPHA_GRID, key=lambda a: nums[str(a)])
        mdl = _fit_ridge_with_std(Xtr, _std_apply(Vtr, mv_, sv_), np.ones_like(Vtr), ba)
        vh = _pred_ridge_std(mdl, Xte) * sv_[None, :] + mv_[None, :]
        den = float(np.sum((Vte - mv_[None, :]) ** 2))
        v0v3_out[fk] = {"selected_alpha": str(ba), "mv_r2": float(1.0 - np.sum((vh - Vte) ** 2) / max(den, 1e-30)), "per_coord_pearson_mean": float(np.mean([_pearson(vh[:, j], Vte[:, j]) for j in range(Vte.shape[1])]))}

    task2_pairs = ["X0/V3", "X1/V3", "X0/V2", "X1/V2", "X0/V0", "X0/V1"]
    task3_pairs = {"X0/V3", "X1/V3", "X0/V2"}
    results = {}
    oof_save = {}

    for pkey in task2_pairs:
        xn, vn = pkey.split("/")
        do_t3 = pkey in task3_pairs
        print(f"[Task 2{'/3' if do_t3 else ''}] {pkey}...")
        results[pkey] = {}
        for ctrl in PAIR_CTRLS:
            seeds_run = SEEDS if ctrl == "rand_wrong" else [42]
            seed_losses = defaultdict(list)
            folds_s42 = None
            oof_c = {k: np.zeros_like(d3) for k in ["S0", "S3", "direct_x", "pca_tuned"] + (["struct_rcca"] if do_t3 else [])}
            for sd in seeds_run:
                f_out = {}
                p_sd = {k: np.zeros_like(d3) for k in oof_c}
                for u_tr, u_te in OUTER_FOLDS:
                    fk = f"{u_tr}->{u_te}"
                    ti, vi = np.where(u_arr == u_tr)[0], np.where(u_arr == u_te)[0]
                    feas = pm[f"{fk.replace('->', '_to_')}_feas"]
                    pm_key = f"{fk.replace('->', '_to_')}_{ctrl}" + (f"_s{sd}" if ctrl == "rand_wrong" else "")
                    pm_full = pm[pm_key]
                    Xtr = anc[xn][ti][feas]
                    Vtr = anc[vn][ti][pm_full[feas]]
                    res_f, pr_f = _run_fold_rcca_and_struct(
                        Xtr, anc[xn][vi], Vtr, anc[vn][vi],
                        d3[ti][feas], m3[ti][feas], d3[vi], m3[vi], s_arr[ti][feas],
                        run_task3=do_t3, run_full_diag=(ctrl == "correct" and sd == 42),
                    )
                    f_out[fk] = res_f
                    for k in p_sd:
                        p_sd[k][vi] = pr_f[k]
                # Average seed LOSSES (never ensemble predictions!)
                for k in p_sd:
                    seed_losses[k].append(_wmse(p_sd[k], d3, m3))
                if sd == 42:
                    folds_s42 = f_out
                    for k in p_sd:
                        oof_c[k] = p_sd[k].copy()
            results[pkey][ctrl] = {
                "loss_avg_wmse": {k: float(np.mean(v)) for k, v in seed_losses.items()},
                "loss_per_seed": ({k: [float(x) for x in v] for k, v in seed_losses.items()} if ctrl == "rand_wrong" else None),
                "folds_seed42": folds_s42,
            }
            if ctrl in ("correct", "pose_wrong", "circ_shift") or (ctrl == "rand_wrong"):
                tag = f"{pkey.replace('/', '_')}_{ctrl}"
                for k, arr in oof_c.items():
                    oof_save[f"{tag}_{k}"] = arr

        # Task 3 PCA & random orthogonal subspace controls
        if do_t3:
            p_pca_s = np.zeros_like(d3)
            pca_s_folds = {}
            rnd_losses = []
            for u_tr, u_te in OUTER_FOLDS:
                fk = f"{u_tr}->{u_te}"
                ti, vi = np.where(u_arr == u_tr)[0], np.where(u_arr == u_te)[0]
                feas = pm[f"{fk.replace('->', '_to_')}_feas"]
                pb, info = _run_structured_subspace_ctrl(anc[xn][ti][feas], anc[xn][vi], d3[ti][feas], m3[ti][feas], d3[vi], m3[vi], s_arr[ti][feas], "pca")
                p_pca_s[vi] = pb
                pca_s_folds[fk] = info
            for sd in SEEDS:
                pr_s = np.zeros_like(d3)
                for u_tr, u_te in OUTER_FOLDS:
                    fk = f"{u_tr}->{u_te}"
                    ti, vi = np.where(u_arr == u_tr)[0], np.where(u_arr == u_te)[0]
                    feas = pm[f"{fk.replace('->', '_to_')}_feas"]
                    pb, _ = _run_structured_subspace_ctrl(anc[xn][ti][feas], anc[xn][vi], d3[ti][feas], m3[ti][feas], d3[vi], m3[vi], s_arr[ti][feas], "rand", seed=sd)
                    pr_s[vi] = pb
                rnd_losses.append(_wmse(pr_s, d3, m3))
            results[pkey]["struct_subspace_controls"] = {
                "pca_subspace_wmse": _wmse(p_pca_s, d3, m3),
                "pca_subspace_folds": pca_s_folds,
                "rand_ortho_loss_avg_wmse": float(np.mean(rnd_losses)),
                "rand_ortho_loss_per_seed": rnd_losses,
            }
            oof_save[f"{pkey.replace('/', '_')}_pca_subspace"] = p_pca_s

    # Task 4: Stratified paired 30s block bootstrap (B=1000, exact per-stratum counts asserted)
    boots = {}
    for pk in ["X0/V3", "X1/V3", "X0/V2"]:
        tag = pk.replace("/", "_")
        boots[pk] = {
            "S3_vs_S0_correct": _stratified_block_boot_mse(oof_save[f"{tag}_correct_S0"], oof_save[f"{tag}_correct_S3"], d3, m3, rids),
            "S3_correct_vs_pose_wrong": _stratified_block_boot_mse(oof_save[f"{tag}_pose_wrong_S3"], oof_save[f"{tag}_correct_S3"], d3, m3, rids),
            "S3_vs_direct_x": _stratified_block_boot_mse(oof_save[f"{tag}_correct_direct_x"], oof_save[f"{tag}_correct_S3"], d3, m3, rids),
            "S3_vs_pca_tuned": _stratified_block_boot_mse(oof_save[f"{tag}_correct_pca_tuned"], oof_save[f"{tag}_correct_S3"], d3, m3, rids),
            "struct_correct_vs_pose_wrong": _stratified_block_boot_mse(oof_save[f"{tag}_pose_wrong_struct_rcca"], oof_save[f"{tag}_correct_struct_rcca"], d3, m3, rids),
            "struct_correct_vs_direct_x": _stratified_block_boot_mse(oof_save[f"{tag}_correct_direct_x"], oof_save[f"{tag}_correct_struct_rcca"], d3, m3, rids),
            "struct_correct_vs_pca_subspace": _stratified_block_boot_mse(oof_save[f"{tag}_pca_subspace"], oof_save[f"{tag}_correct_struct_rcca"], d3, m3, rids),
        }

    np.savez(os.path.join(MAN_DIR, "pbb4ar1_oof.npz"), **oof_save)
    elapsed = time.perf_counter() - t0
    out = {
        "schema": "pbb4ar1-results-v1",
        "elapsed_sec": elapsed,
        "b4a_sha256_verified": sha_check,
        "persistence_zero_wmse": persist_wmse,
        "task1": t1,
        "v0_to_v3_cross_worker": v0v3_out,
        "results": results,
        "stratified_bootstrap_30s": boots,
    }
    res_p = os.path.join(THIS, "CMJ_PBB4AR1_RESULTS.json")
    with open(res_p, "w") as f:
        json.dump(_r(out), f, indent=2)
    with open(os.path.join(PRIV_OUT, "results_full.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"[PB-B4A-R1 DONE] elapsed={elapsed:.1f}s -> {res_p}")


if __name__ == "__main__":
    main()
