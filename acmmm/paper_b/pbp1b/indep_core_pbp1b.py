#!/usr/bin/env python3
"""Independent PB-P1B verifier core. No production imports.

Implements protocol-defined generation, per-feature standardization, direct
operators, methods A-L, DSA-style controls, lambda grid and metrics directly
from CMJ_PBP1B_PROTOCOL_FROZEN.json using numpy/scipy/torch only.
"""
from __future__ import annotations

import hashlib
import json
import math
import os

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

REPO_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion"
PUBLIC = os.path.join(REPO_ROOT, "acmmm", "paper_b")
STAGE = os.path.join(PUBLIC, "pbp1b")
PRIVATE = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbp1b"
PROTOCOL_PATH = os.path.join(STAGE, "CMJ_PBP1B_PROTOCOL_FROZEN.json")
PROTOCOL_SHA = "dc8dd664bb9066242fb10dcdbe235fb88f5858a2540894214297bfc615f47bdf"
SEEDS = [42, 1027, 3407, 67, 666]
DRAWS = 20
HORIZONS = [1, 2, 4, 8]
RHO = 1e-3
GAMMA = 1e-3
EVAL_N = 2048
STEPS = 128
R = 0.5
SHARED_DIM = 16
SHARED_DELTA = np.linspace(0.02, 0.45, SHARED_DIM)
PRIVATE_DELTA8 = np.linspace(0.02, 0.45, 8)
NESTED_MAX_M = 32
ATOL = 1e-8
RTOL = 1e-6
METHODS = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L"]
METRICS = ["recall_at_1", "recall_at_5", "mrr", "shared_reconstruction_error",
           "anchor_residual_mse", "operator_commutator_residual_arm",
           "operator_commutator_residual_population", "identification_rank",
           "identification_nullity", "smallest_singular_value", "condition_number",
           "is_singular", "metrics_time_seconds", "wall_time_seconds",
           "method_peak_working_bytes", "spectral_min_gap", "spectral_tie",
           "sobi_assignment_cost", "sobi_jacobi_sweeps", "sobi_orthogonality_error"]
DETERMINISTIC_SKIP = {"metrics_time_seconds", "wall_time_seconds"}
DSA_CONDITIONS = ["1_pb_p1_primary", "2_ar_mixture_primary", "8_ar_private8", "9_ar_y_delta_permuted"]
DSA_M = [4, 16]
LAMBDA_CONDITIONS = ["2_ar_mixture_primary", "8_ar_private8"]
LAMBDA_VALUES = [0.01, 0.1, 1.0, 10.0, 100.0]
CONDITION_M = {
    "1_pb_p1_primary": [2, 4, 8, 16, 32],
    "2_ar_mixture_primary": [2, 4, 8, 16, 32],
    "3_ar_noiseless": [4, 16], "4_ar_noise03": [4, 16],
    "5_ar_unpaired16": [4, 16], "6_ar_unpaired512": [4, 16],
    "7_ar_repeated_delta025": [4, 16], "8_ar_private8": [4, 16],
    "9_ar_y_delta_permuted": [4, 16], "10_ar_temporal_permutation": [4, 16],
}
CONDITION_CID = {k: i + 1 for i, k in enumerate(CONDITION_M)}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def proto():
    return json.load(open(PROTOCOL_PATH, encoding="utf-8"))


def _rng(key):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(x) for x in key])))


def ind_block(dim, key):
    B = dim // 2
    angles = np.linspace(0.15, 1.35, B)
    radii = np.linspace(0.80, 0.95, B)
    perm = _rng(key).permutation(B)
    A = np.zeros((dim, dim), dtype=np.float64)
    for j in range(B):
        r = radii[int(perm[j])]; th = angles[j]
        C, S = math.cos(th), math.sin(th)
        A[2 * j:2 * j + 2, 2 * j:2 * j + 2] = r * np.array([[C, -S], [S, C]])
    return A


def ind_orth(L, key):
    G = _rng(key).standard_normal((L, L))
    Q, R = np.linalg.qr(G)
    sg = np.where(np.diag(R) < 0, -1.0, 1.0)
    return Q * sg[None, :]


def ind_chol(A):
    Q = np.eye(A.shape[0]) - A @ A.T
    return np.linalg.cholesky(0.5 * (Q + Q.T))


def shuffle(raw, key):
    rng = _rng(key)
    out = np.empty_like(raw)
    for tr in range(raw.shape[0]):
        out[tr] = raw[tr, rng.permutation(raw.shape[1])]
    return out


def lambda_h(deltas, h):
    d = np.asarray(deltas, dtype=np.float64)
    return 0.5 * ((R + d) ** int(h) + (R - d) ** int(h))


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------
def generate_system(cond, seed, draw):
    cid = CONDITION_CID[cond]
    if cond == "1_pb_p1_primary":
        sigma = 0.1; n = 128
        A = ind_block(SHARED_DIM, [7101, seed, draw])
        Ox = ind_orth(SHARED_DIM, [7104, seed, draw])
        Oy = ind_orth(SHARED_DIM, [7105, seed, draw])
        def unp(mod, O):
            rng = _rng([7106 + mod, seed, draw])
            z = np.empty((n, STEPS, SHARED_DIM))
            z[:, 0, :] = rng.standard_normal((n, SHARED_DIM))
            Lq = ind_chol(A)
            for t in range(1, STEPS):
                eps = rng.standard_normal((n, SHARED_DIM)) @ Lq.T
                z[:, t, :] = z[:, t - 1, :] @ A.T + eps
            eta = rng.standard_normal((n, STEPS, SHARED_DIM)) * sigma
            return z @ O.T + eta
        rx = unp(0, Ox); ry = unp(1, Oy)
        def paired(nn, key):
            rng = _rng([key, seed, draw])
            z = rng.standard_normal((nn, SHARED_DIM))
            ex = rng.standard_normal((nn, SHARED_DIM)) * sigma
            ey = rng.standard_normal((nn, SHARED_DIM)) * sigma
            return z @ Ox.T + ex, z @ Oy.T + ey, z
        xa32, ya32, _ = paired(32, 7108)
        xe, ye, ze = paired(EVAL_N, 7109)
        return {"cond": cond, "cid": cid, "seed": seed, "draw": draw, "L": SHARED_DIM,
                "ds": SHARED_DIM, "p": 0, "sigma": sigma, "Ox": Ox, "Oy": Oy,
                "rx": rx, "ry": ry, "xa32": xa32, "ya32": ya32,
                "xe": xe, "ye": ye, "ze": ze, "A_shared": A,
                "dx": None, "dy": None, "config": {"kind": "block"}}
    # AR mixture conditions
    params = {
        "2_ar_mixture_primary": dict(sigma=0.1, n=128, mode="shared", p=0, tf="none", yperm=False),
        "3_ar_noiseless": dict(sigma=0.0, n=128, mode="shared", p=0, tf="none", yperm=False),
        "4_ar_noise03": dict(sigma=0.3, n=128, mode="shared", p=0, tf="none", yperm=False),
        "5_ar_unpaired16": dict(sigma=0.1, n=16, mode="shared", p=0, tf="none", yperm=False),
        "6_ar_unpaired512": dict(sigma=0.1, n=512, mode="shared", p=0, tf="none", yperm=False),
        "7_ar_repeated_delta025": dict(sigma=0.1, n=128, mode="repeated", p=0, tf="none", yperm=False),
        "8_ar_private8": dict(sigma=0.1, n=128, mode="private", p=8, tf="none", yperm=False),
        "9_ar_y_delta_permuted": dict(sigma=0.1, n=128, mode="shared", p=0, tf="none", yperm=True),
        "10_ar_temporal_permutation": dict(sigma=0.1, n=128, mode="shared", p=0, tf="perm", yperm=False),
    }[cond]
    sigma = params["sigma"]; n = params["n"]; p = params["p"]; L = SHARED_DIM + p
    if params["mode"] == "repeated":
        dx = np.full(SHARED_DIM, 0.25); dy = dx.copy(); dpriv = None
    else:
        dx = SHARED_DELTA.copy(); dy = SHARED_DELTA.copy(); dpriv = None
        if p > 0:
            dpriv = PRIVATE_DELTA8.copy()
            dx = np.concatenate([SHARED_DELTA, PRIVATE_DELTA8])
            dy = np.concatenate([SHARED_DELTA, PRIVATE_DELTA8])
    if params["yperm"]:
        perm = _rng([8111, seed, draw]).permutation(SHARED_DIM)
        dy = dx[perm].copy()
    Ox = ind_orth(L, [8104, seed, draw])
    Oy = ind_orth(L, [8105, seed, draw])
    def unp_ar(mod, O, delta):
        rng = _rng([8106 + mod, seed, draw])
        a = R + delta; b = R - delta
        u = np.empty((n, STEPS, L)); v = np.empty((n, STEPS, L))
        u[:, 0, :] = rng.standard_normal((n, L))
        v[:, 0, :] = rng.standard_normal((n, L))
        sa = np.sqrt(1.0 - a * a); sb = np.sqrt(1.0 - b * b)
        for t in range(1, STEPS):
            eu = rng.standard_normal((n, L)) * sa[None, :]
            ev = rng.standard_normal((n, L)) * sb[None, :]
            u[:, t, :] = u[:, t - 1, :] * a[None, :] + eu
            v[:, t, :] = v[:, t - 1, :] * b[None, :] + ev
        s = (u + v) / math.sqrt(2.0)
        eta = rng.standard_normal((n, STEPS, L)) * sigma
        return s @ O.T + eta
    rx = unp_ar(0, Ox, dx); ry = unp_ar(1, Oy, dy)
    if params["tf"] == "perm":
        rx = shuffle(rx, [8110, seed, draw, 0])
        ry = shuffle(ry, [8110, seed, draw, 1])
    def paired_ar(nn, key):
        rng = _rng([key, seed, draw])
        z = rng.standard_normal((nn, SHARED_DIM))
        if p > 0:
            ux = rng.standard_normal((nn, p)); uy = rng.standard_normal((nn, p))
            vx = np.concatenate([z, ux], 1); vy = np.concatenate([z, uy], 1)
        else:
            vx = z; vy = z
        ex = rng.standard_normal((nn, L)) * sigma
        ey = rng.standard_normal((nn, L)) * sigma
        return vx @ Ox.T + ex, vy @ Oy.T + ey, z
    xa32, ya32, _ = paired_ar(32, 8108)
    xe, ye, ze = paired_ar(EVAL_N, 8109)
    return {"cond": cond, "cid": cid, "seed": seed, "draw": draw, "L": L,
            "ds": SHARED_DIM, "p": p, "sigma": sigma, "Ox": Ox, "Oy": Oy,
            "rx": rx, "ry": ry, "xa32": xa32, "ya32": ya32,
            "xe": xe, "ye": ye, "ze": ze, "A_shared": None,
            "dx": dx, "dy": dy, "config": {"kind": "ar", "tf": params["tf"], "private": p > 0}}


# ---------------------------------------------------------------------------
# Preprocessing / operators / population
# ---------------------------------------------------------------------------
def fit_direct(U, h):
    h = int(h); L = U.shape[2]
    prev = U[:, :-h, :].reshape(-1, L)
    nxt = U[:, h:, :].reshape(-1, L)
    N = prev.shape[0]
    B = np.linalg.solve(prev.T @ prev + (N * RHO) * np.eye(L), prev.T @ nxt)
    return B.T


def population_op(base, modality, h):
    L = base["L"]; Ox = base["Ox"] if modality == 0 else base["Oy"]
    sigma = base["sigma"]
    scale = base["sx"] if modality == 0 else base["sy"]
    if base["config"]["kind"] == "block":
        B = np.linalg.matrix_power(base["A_shared"], int(h))
    else:
        if base["config"]["tf"] == "perm":
            B = np.zeros((L, L))
        else:
            d = base["dx"] if modality == 0 else base["dy"]
            B = np.diag(lambda_h(d, int(h)))
    D = np.diag(1.0 / scale); Dinv = np.diag(scale)
    return (1.0 / (1.0 + sigma ** 2)) * (D @ Ox @ B @ Ox.T @ Dinv)


def preprocess(base):
    L = base["L"]; ds = base["ds"]; rx = base["rx"]; ry = base["ry"]
    mu_x = rx.reshape(-1, L).mean(axis=0); sx = rx.reshape(-1, L).std(axis=0, ddof=0)
    mu_y = ry.reshape(-1, L).mean(axis=0); sy = ry.reshape(-1, L).std(axis=0, ddof=0)
    sx = np.maximum(sx, 1e-12); sy = np.maximum(sy, 1e-12)
    ux = (rx - mu_x[None, None, :]) / sx[None, None, :]
    uy = (ry - mu_y[None, None, :]) / sy[None, None, :]
    base = dict(base)
    base.update({"mx": mu_x, "sx": sx, "my": mu_y, "sy": sy})
    S = dict(base)
    S["feat_mx"] = ux.reshape(-1, L).mean(axis=0)
    S["feat_my"] = uy.reshape(-1, L).mean(axis=0)
    anchors = {}
    for m in CONDITION_M[base["cond"]]:
        xm = (base["xa32"][:m] - mu_x[None, :]) / sx[None, :]
        ym = (base["ya32"][:m] - mu_y[None, :]) / sy[None, :]
        anchors[int(m)] = (xm, ym)
    S["anchors"] = anchors
    S["ux"] = ux; S["uy"] = uy
    S["eval_x"] = (base["xe"] - mu_x[None, :]) / sx[None, :]
    S["eval_y"] = (base["ye"] - mu_y[None, :]) / sy[None, :]
    Z = base["ze"]
    S["xsig"] = (Z @ base["Ox"][:, :ds].T - mu_x[None, :]) / sx[None, :]
    S["ysig"] = (Z @ base["Oy"][:, :ds].T - mu_y[None, :]) / sy[None, :]
    # direct M operators
    gx = {h: fit_direct(ux, h) for h in HORIZONS}
    gy = {h: fit_direct(uy, h) for h in HORIZONS}
    S["ops_G_x"] = gx; S["ops_G_y"] = gy
    S["ops_D_x"] = {1: gx[1]}; S["ops_D_y"] = {1: gy[1]}
    S["ops_F_x"] = {2: gx[2]}; S["ops_F_y"] = {2: gy[2]}
    S["ops_E_x"] = {h: np.linalg.matrix_power(gx[1], h) for h in HORIZONS}
    S["ops_E_y"] = {h: np.linalg.matrix_power(gy[1], h) for h in HORIZONS}
    hx = shuffle(rx, [8120, base["seed"], base["draw"], 0])
    hy = shuffle(ry, [8120, base["seed"], base["draw"], 1])
    hx = (hx - mu_x[None, None, :]) / sx[None, None, :]
    hy = (hy - mu_y[None, None, :]) / sy[None, None, :]
    S["ops_H_x"] = {h: fit_direct(hx, h) for h in HORIZONS}
    S["ops_H_y"] = {h: fit_direct(hy, h) for h in HORIZONS}
    ix = {}; iy = {}
    for hi, h in enumerate(HORIZONS):
        Qx = ind_orth(L, [8130, base["seed"], base["draw"], 0, hi])
        Qy = ind_orth(L, [8130, base["seed"], base["draw"], 1, hi])
        ix[h] = Qx @ gx[h] @ Qx.T; iy[h] = Qy @ gy[h] @ Qy.T
    S["ops_I_x"] = ix; S["ops_I_y"] = iy
    S["ops_J_x"] = {h: population_op(S, 0, h) for h in HORIZONS}
    S["ops_J_y"] = {h: population_op(S, 1, h) for h in HORIZONS}
    est = {}
    for name, ox, oy in (("G_direct", gx, gy), ("E_powered", S["ops_E_x"], S["ops_E_y"]),
                         ("H_shuffled_direct", S["ops_H_x"], S["ops_H_y"]),
                         ("I_random_conjugated", ix, iy)):
        for h in HORIZONS:
            for mod, ops, pops in (("x", ox, S["ops_J_x"]), ("y", oy, S["ops_J_y"])):
                D = ops[h] - pops[h]
                ab = float(np.linalg.norm(D, "fro")); rf = float(np.linalg.norm(pops[h], "fro"))
                est[f"{name}_{mod}_h{h}_abs"] = ab
                est[f"{name}_{mod}_h{h}_rel"] = float(ab / rf) if rf > 1e-12 else None
    S["est_errors"] = est
    return S


# ---------------------------------------------------------------------------
# Independent linear solve & diagnostics
# ---------------------------------------------------------------------------
def stacked(X, Y, ox=None, oy=None, hs=None):
    X = np.asarray(X); Y = np.asarray(Y)
    dx, m = X.shape; dy = Y.shape[0]
    rows = [np.kron(X.T, np.eye(dy)) / math.sqrt(m)]
    targets = [Y.reshape(-1, order="F") / math.sqrt(m)]
    if ox is not None and oy is not None and hs:
        op_rows = []
        for h in hs:
            Ax = ox[h]; Ay = oy[h]
            op_rows.append((np.kron(np.eye(dx), Ay) - np.kron(Ax.T, np.eye(dy))) / math.sqrt(len(hs)))
        rows.append(np.vstack(op_rows)); targets.append(np.zeros(len(hs) * dx * dy))
    return rows, targets


def solve_linear(X, Y, ox=None, oy=None, hs=None, lam=0.0, gamma=0.0):
    rows, targets = stacked(X, Y, ox, oy, hs)
    A_list = [rows[0]]; b_list = [targets[0]]
    if len(rows) > 1:
        A_list.append(math.sqrt(lam) * rows[1]); b_list.append(math.sqrt(lam) * targets[1])
    if gamma > 0:
        A_list.append(math.sqrt(gamma) * np.eye(X.shape[0] * Y.shape[0]))
        b_list.append(np.zeros(X.shape[0] * Y.shape[0]))
    A = np.vstack(A_list); b = np.concatenate(b_list)
    v = np.linalg.lstsq(A, b, rcond=None)[0]
    return v.reshape((Y.shape[0], X.shape[0]), order="F")


def K0_matrix(X, Y, ox=None, oy=None, hs=None, lam=0.0):
    rows, _ = stacked(X, Y, ox, oy, hs)
    K0 = rows[0].T @ rows[0]
    if len(rows) > 1:
        K0 = K0 + lam * (rows[1].T @ rows[1])
    return K0


def diag_matrix(K0):
    s = np.linalg.svd(K0, compute_uv=False)
    smax = float(s[0]) if s.size else 0.0; smin = float(s[-1]) if s.size else 0.0
    tol = max(K0.shape) * np.finfo(np.float64).eps * smax
    rank = int(np.count_nonzero(s > tol)) if smax > 0 else 0
    n = K0.shape[0]
    return {"identification_rank": rank, "identification_nullity": n - rank,
            "smallest_singular_value": smin,
            "condition_number": (float(smax / smin) if rank == n and smin > 0 else None),
            "is_singular": bool(rank < n)}


# ---------------------------------------------------------------------------
# Methods A-L
# ---------------------------------------------------------------------------
def ridge_platonic(Xr, Yr, mx, my, g):
    L = Xr.shape[1]
    Xc = Xr - mx[None, :]; Yc = Yr - my[None, :]
    G = Xc.T @ Xc
    pen = g * float(np.trace(G)) / L
    Wcol = np.linalg.solve(G + pen * np.eye(L), Xc.T @ Yc)
    W = Wcol.T
    return W, my - W @ mx, Xc


def canon_complement(B):
    L, r = B.shape
    out = []
    for j in range(L):
        v = np.zeros(L); v[j] = 1.0
        for _ in range(2):
            for k in range(r):
                v = v - B[:, k] * float(B[:, k] @ v)
            for q in out:
                v = v - q * float(q @ v)
        nv = float(np.linalg.norm(v))
        if nv > 1e-8:
            q = v / nv
            nz = np.flatnonzero(np.abs(q) > 1e-8)
            if nz.size and q[nz[0]] < 0:
                q = -q
            out.append(q)
            if len(out) == L - r:
                break
    return np.stack(out, axis=1) if out else np.zeros((L, 0))


def procrustes(Xr, Yr):
    L = Xr.shape[1]
    S = Yr.T @ Xr
    U, s, Vt = np.linalg.svd(S, full_matrices=False)
    smax = float(s[0]) if s.size else 0.0
    tol = max(S.shape) * np.finfo(np.float64).eps * smax
    r = int(np.count_nonzero(s > tol)) if smax > 0 else 0
    Ur = U[:, :r]; Vr = Vt[:r, :].T
    W = Ur @ Vr.T if r > 0 else np.zeros((L, L))
    if r < L:
        W = W + canon_complement(Ur) @ canon_complement(Vr).T
    return W


def spectral_align(sysp, Xa, Ya):
    def one(A):
        vals, vecs = np.linalg.eigh(0.5 * (A + A.T))
        order = np.argsort(vals, kind="stable")
        vals = vals[order]; vecs = vecs[:, order]
        mx = float(np.max(np.abs(vals))) if vals.size else 0.0
        tol = 1e-10 * max(1.0, mx)
        gaps = np.diff(vals)
        gap = float(np.min(gaps)) if gaps.size else 0.0
        return vals, vecs, gap, bool(gap <= tol)
    vx, Ux, gx, tx = one(sysp["ops_G_x"][2])
    vy, Uy, gy, ty = one(sysp["ops_G_y"][2])
    px = Ux.T @ Xa.T; py = Uy.T @ Ya.T
    signs = np.where(np.sum(px * py, axis=1) >= 0, 1.0, -1.0)
    W = Uy @ np.diag(signs) @ Ux.T
    return W, {"spectral_min_gap": float(min(gx, gy)), "spectral_tie": bool(tx or ty)}


def jacobi_joint(mats, max_sweeps=100, tol=1e-12):
    n = mats[0].shape[0]
    V = np.eye(n)
    Bs = [np.array(M, dtype=np.float64, copy=True) for M in mats]
    def offn():
        s = 0.0
        for M in Bs:
            s += float(np.sum((M - np.diag(np.diag(M))) ** 2))
        return math.sqrt(s)
    prev = offn(); sweeps = 0; rel_change = 0.0; max_sin4 = 0.0
    for sw in range(int(max_sweeps)):
        sweeps = sw + 1
        max_sin4 = 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                uvec = np.array([Bs[k][p, q] for k in range(len(Bs))])
                wvec = np.array([0.5 * (Bs[k][q, q] - Bs[k][p, p]) for k in range(len(Bs))])
                A = float(np.sum(uvec * uvec - wvec * wvec))
                Bc = float(2.0 * np.sum(uvec * wvec))
                theta = 0.25 * (math.atan2(Bc, A) + math.pi)
                theta = min([theta + k * math.pi / 2 for k in range(-2, 3)], key=abs)
                max_sin4 = max(max_sin4, abs(math.sin(4.0 * theta)))
                c = math.cos(theta); s = math.sin(theta)
                if abs(s) < 1e-15 and abs(c - 1.0) < 1e-15:
                    continue
                for M in Bs:
                    M[:, p], M[:, q] = c * M[:, p] + s * M[:, q], -s * M[:, p] + c * M[:, q]
                    M[p, :], M[q, :] = c * M[p, :] + s * M[q, :], -s * M[p, :] + c * M[q, :]
                V[:, p], V[:, q] = c * V[:, p] + s * V[:, q], -s * V[:, p] + c * V[:, q]
        cur = offn()
        rel_change = abs(cur - prev) / max(prev, 1e-30)
        prev = cur
        if rel_change < tol or max_sin4 < tol:
            break
    return V, sweeps, rel_change


def sobi_align(sysp, Xa, Ya):
    L = sysp["L"]
    def side(U, Xa_side, Ya_side):
        rows = U.reshape(-1, L)
        rows = rows - rows.mean(axis=0, keepdims=True)
        N = rows.shape[0]
        C0 = rows.T @ rows / float(N)
        vals, vecs = np.linalg.eigh(0.5 * (C0 + C0.T))
        vals = np.maximum(vals, 1e-12)
        P = vecs @ np.diag(1.0 / np.sqrt(vals)) @ vecs.T
        Bs = []
        for h in HORIZONS:
            prev = U[:, :-h, :].reshape(-1, L)
            nxt = U[:, h:, :].reshape(-1, L)
            prev = prev - prev.mean(axis=0, keepdims=True)
            nxt = nxt - nxt.mean(axis=0, keepdims=True)
            Rh = nxt.T @ prev / float(prev.shape[0])
            Sh = 0.5 * (Rh + Rh.T)
            Bs.append(P @ Sh @ P)
        V, sweeps, rel = jacobi_joint(Bs)
        sig = np.stack([np.diag(V.T @ B @ V) for B in Bs], axis=0)
        return V, sig, sweeps, rel
    Vx, Sx, swx, relx = side(sysp["ux"], Xa, Ya)
    Vy, Sy, swy, rely = side(sysp["uy"], Xa, Ya)
    cost = np.sum((Sx[:, :, None] - Sy[:, None, :]) ** 2, axis=0)
    ri, ci = linear_sum_assignment(cost)
    assign = {int(i): int(j) for i, j in zip(ri, ci)}
    Vy_m = np.column_stack([Vy[:, assign[i]] for i in range(L)])
    px = Vx.T @ Xa.T; py = Vy_m.T @ Ya.T
    signs = np.where(np.sum(px * py, axis=1) >= 0, 1.0, -1.0)
    W = Vy_m @ np.diag(signs) @ Vx.T
    total_cost = float(sum(cost[i, assign[i]] for i in range(L)))
    orth = float(max(np.max(np.abs(Vx.T @ Vx - np.eye(L))),
                     np.max(np.abs(Vy.T @ Vy - np.eye(L)))))
    return W, {"sobi_assignment_cost": total_cost, "sobi_jacobi_sweeps": int(max(swx, swy)),
               "sobi_orthogonality_error": orth, "sobi_matched_assignment": [assign[i] for i in range(L)]}


# ---------------------------------------------------------------------------
# DSA-style controls (independent torch autograd implementation)
# ---------------------------------------------------------------------------
def dsa_one(X, Y, ox, oy, hs, lam, det_sign, init_idx, init_key,
            max_iters=1000, lr=0.01):
    """Independent numpy analytic-gradient Adam DSA-style restart."""
    L = X.shape[0]; m = X.shape[1]; nh = len(hs)
    B = np.eye(L, dtype=np.float64)
    if det_sign < 0:
        B[0, 0] = -1.0
    if init_idx == 0:
        P = np.zeros((L, L), dtype=np.float64)
    else:
        P = _rng(init_key).standard_normal((L, L)) * 0.1
    m_adam = np.zeros_like(P); v_adam = np.zeros_like(P)
    beta1 = 0.9; beta2 = 0.999; eps = 1e-8
    I = np.eye(L, dtype=np.float64)
    def loss_and_gradQ(Pm):
        K = Pm - Pm.T
        A = I + K
        C = np.linalg.solve(A, I - K)
        Q = B @ C
        la = Q @ X - Y
        loss = float(np.sum(la * la) / m)
        GQ = (2.0 / m) * (la @ X.T)
        for h in hs:
            Ax = ox[h]; Ay = oy[h]
            D = Ay @ Q - Q @ Ax
            loss += float(lam * np.sum(D * D) / nh)
            GQ += (2.0 * lam / nh) * (Ay.T @ D - D @ Ax.T)
        Ainv = np.linalg.inv(A)
        R = Ainv @ GQ.T @ B @ Ainv
        S = -2.0 * R.T
        Gp = S - S.T
        return Q, loss, GQ, Gp
    losses = []; steps = 0; stopped = "max_iters"
    for k in range(int(max_iters)):
        Q, loss, GQ, Gp = loss_and_gradQ(P)
        losses.append(loss)
        gnorm = float(np.max(np.abs(Gp)))
        if gnorm <= 1e-8:
            steps = k; stopped = "grad_le_1e-8"; break
        if len(losses) > 10:
            prev = losses[-11]
            if (prev - losses[-1]) / max(abs(prev), 1e-12) <= 1e-10:
                steps = k; stopped = "rel_loss_window10"; break
        m_adam = beta1 * m_adam + (1.0 - beta1) * Gp
        v_adam = beta2 * v_adam + (1.0 - beta2) * (Gp * Gp)
        t = k + 1
        mhat = m_adam / (1.0 - beta1 ** t)
        vhat = v_adam / (1.0 - beta2 ** t)
        P = P - lr * mhat / (np.sqrt(vhat) + eps)
        steps = k + 1
    Q, loss, GQ, Gp = loss_and_gradQ(P)
    return Q, {"det": float(np.linalg.det(Q)), "det_sign": int(det_sign),
               "init_idx": int(init_idx), "steps": int(steps),
               "initial_loss": float(losses[0]), "final_loss": float(loss),
               "min_loss": float(min(losses + [loss])),
               "final_grad_inf": float(np.max(np.abs(Gp))),
               "orthogonality_error": float(np.max(np.abs(Q.T @ Q - np.eye(L)))),
               "stopped_reason": stopped}

def dsa_multistart(X, Y, ox, oy, hs, lam, seed, draw, cid, m, tag_id):
    rs = []
    for det_sign in (1, -1):
        branch = 0 if det_sign > 0 else 1
        for init_idx in (0, 1, 2):
            key = [8310, seed, draw, cid, int(m), int(tag_id), branch, init_idx]
            q, rec = dsa_one(X, Y, ox, oy, hs, lam, det_sign, init_idx, key)
            rs.append((q, rec, det_sign))
    best_i = 0
    for i in range(1, len(rs)):
        if rs[i][1]["final_loss"] < rs[best_i][1]["final_loss"]:
            best_i = i
    Q = rs[best_i][0]; rec = rs[best_i][1]
    return Q, {"selected": rec, "restarts": [r[1] for r in rs],
               "det_plus_explored": 3, "det_minus_explored": 3,
               "selected_det_positive": bool(rec["det"] > 0),
               "selected_init_idx": int(rec["init_idx"]),
               "selected_steps": int(rec["steps"]),
               "selected_final_loss": float(rec["final_loss"]),
               "selected_final_grad_inf": float(rec["final_grad_inf"]),
               "selected_orthogonality_error": float(rec["orthogonality_error"])}


def delay_block_ops(sysp):
    L = sysp["L"]
    def side(U):
        prev = np.concatenate([U[:, 1:-1, :], U[:, :-2, :]], axis=2).reshape(-1, 2 * L)
        nxt = np.concatenate([U[:, 2:, :], U[:, 1:-1, :]], axis=2).reshape(-1, 2 * L)
        N = prev.shape[0]
        B = np.linalg.solve(prev.T @ prev + (N * RHO) * np.eye(2 * L), prev.T @ nxt)
        D = B.T
        return {h: np.linalg.matrix_power(D, h)[:L, :L] for h in HORIZONS}
    return side(sysp["ux"]), side(sysp["uy"])


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def peak_bytes(arm, L, m, n_ops):
    L2 = L * L; L4 = L2 * L2
    base = 2 * L * m * 8
    if arm in ("A", "B"):
        return int(base + 4 * L2 * 8)
    if arm == "C":
        return int(base + 5 * L2 * 8)
    if arm in ("D", "E", "F", "G", "H", "I", "J") or arm.startswith("DSA_") or arm == "delay_block":
        extra = 4 * L2 * 8 if (arm.startswith("DSA_") or arm == "delay_block") else 0
        return int(base + (2 * n_ops + 1) * L2 * 8 + 2 * L4 * 8 + 3 * L2 * 8 + extra)
    if arm == "K":
        return int(base + 5 * L2 * 8)
    if arm == "L":
        return int(base + (4 * len(HORIZONS) + 10) * L2 * 8)
    raise ValueError(arm)


def metrics(sysp, W, b, m, opx, opy, hs, K0, arm, n_ops, extras=None):
    L = sysp["L"]; Xa, Ya = sysp["anchors"][m]
    bb = np.zeros(L) if b is None else b
    M = sysp["eval_x"] @ W.T + bb[None, :]
    Yn = sysp["eval_y"]
    Mn = M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)
    Yn2 = Yn / np.maximum(np.linalg.norm(Yn, axis=1, keepdims=True), 1e-12)
    S = Mn @ Yn2.T
    dg = np.diag(S)
    ranks = 1 + np.count_nonzero(S > dg[:, None], axis=1)
    shared_err = float(np.linalg.norm(sysp["xsig"] @ W.T + bb[None, :] - sysp["ysig"])
                       / (np.linalg.norm(sysp["ysig"]) + 1e-12))
    anchor = float(np.sum((Xa @ W.T + bb[None, :] - Ya) ** 2) / m)
    op_arm = None
    if opx is not None and opy is not None and hs:
        op_arm = float(sum(np.sum((opy[h] @ W - W @ opx[h]) ** 2) for h in hs) / len(hs))
    op_pop = float(sum(np.sum((sysp["ops_J_y"][h] @ W - W @ sysp["ops_J_x"][h]) ** 2)
                       for h in HORIZONS) / len(HORIZONS))
    dgK = diag_matrix(K0)
    out = {
        "recall_at_1": float(np.mean(ranks == 1)),
        "recall_at_5": float(np.mean(ranks <= 5)),
        "mrr": float(np.mean(1.0 / ranks)),
        "shared_reconstruction_error": shared_err,
        "anchor_residual_mse": anchor,
        "operator_commutator_residual_arm": op_arm,
        "operator_commutator_residual_population": op_pop,
        **dgK,
        "method_peak_working_bytes": int(peak_bytes(arm, L, m, n_ops)),
        "spectral_min_gap": None, "spectral_tie": None,
        "sobi_assignment_cost": None, "sobi_jacobi_sweeps": None,
        "sobi_orthogonality_error": None,
    }
    if extras:
        for k in ("spectral_min_gap", "spectral_tie", "sobi_assignment_cost",
                  "sobi_jacobi_sweeps", "sobi_orthogonality_error"):
            if k in extras:
                out[k] = extras[k]
    return out


def evaluate_methods(sysp, m):
    Xa, Ya = sysp["anchors"][m]
    Xc = Xa.T; Yc = Ya.T
    res = {}
    # A
    W, b, Xcc = ridge_platonic(Xa, Ya, sysp["feat_mx"], sysp["feat_my"], 1e-3)
    K0 = K0_matrix(Xcc.T, Yc, None, None, None, 0.0)
    res["A"] = metrics(sysp, W, b, m, None, None, None, K0, "A", 0)
    # B
    W = solve_linear(Xc, Yc, None, None, None, 0.0, GAMMA)
    K0 = K0_matrix(Xc, Yc, None, None, None, 0.0)
    res["B"] = metrics(sysp, W, None, m, None, None, None, K0, "B", 0)
    # C
    W = procrustes(Xa, Ya)
    K0 = K0_matrix(Xc, Yc, None, None, None, 0.0)
    res["C"] = metrics(sysp, W, None, m, None, None, None, K0, "C", 0)
    # D-J
    specs = {
        "D": (sysp["ops_D_x"], sysp["ops_D_y"], [1]),
        "E": (sysp["ops_E_x"], sysp["ops_E_y"], HORIZONS),
        "F": (sysp["ops_F_x"], sysp["ops_F_y"], [2]),
        "G": (sysp["ops_G_x"], sysp["ops_G_y"], HORIZONS),
        "H": (sysp["ops_H_x"], sysp["ops_H_y"], HORIZONS),
        "I": (sysp["ops_I_x"], sysp["ops_I_y"], HORIZONS),
        "J": (sysp["ops_J_x"], sysp["ops_J_y"], HORIZONS),
    }
    for arm, (ox, oy, hs) in specs.items():
        W = solve_linear(Xc, Yc, ox, oy, hs, 1.0, GAMMA)
        K0 = K0_matrix(Xc, Yc, ox, oy, hs, 1.0)
        res[arm] = metrics(sysp, W, None, m, ox, oy, hs, K0, arm, len(hs))
    # K
    W, ext = spectral_align(sysp, Xa, Ya)
    K0 = K0_matrix(Xc, Yc, sysp["ops_G_x"], sysp["ops_G_y"], [2], 1.0)
    res["K"] = metrics(sysp, W, None, m, sysp["ops_G_x"], sysp["ops_G_y"], [2], K0, "K", 1, ext)
    # L
    W, ext = sobi_align(sysp, Xa, Ya)
    K0 = K0_matrix(Xc, Yc, sysp["ops_G_x"], sysp["ops_G_y"], HORIZONS, 1.0)
    res["L"] = metrics(sysp, W, None, m, sysp["ops_G_x"], sysp["ops_G_y"], HORIZONS, K0, "L", len(HORIZONS), ext)
    return res


def evaluate_dsa(sysp, m):
    Xa, Ya = sysp["anchors"][m]
    Xc = Xa.T; Yc = Ya.T
    out = {}
    for tag, tag_id, ox, oy in (
        ("powered", 1, sysp["ops_E_x"], sysp["ops_E_y"]),
        ("direct", 2, sysp["ops_G_x"], sysp["ops_G_y"]),
    ):
        Q, conv = dsa_multistart(Xc, Yc, ox, oy, HORIZONS, 1.0,
                                 sysp["seed"], sysp["draw"], sysp["cid"], m, tag_id)
        K0 = K0_matrix(Xc, Yc, ox, oy, HORIZONS, 1.0)
        md = metrics(sysp, Q, None, m, ox, oy, HORIZONS, K0, "DSA_" + tag, len(HORIZONS))
        out[tag] = {"metrics": md, "convergence": conv}
    odx, ody = delay_block_ops(sysp)
    Q, conv = dsa_multistart(Xc, Yc, odx, ody, HORIZONS, 1.0,
                             sysp["seed"], sysp["draw"], sysp["cid"], m, 3)
    K0 = K0_matrix(Xc, Yc, odx, ody, HORIZONS, 1.0)
    md = metrics(sysp, Q, None, m, odx, ody, HORIZONS, K0, "delay_block", len(HORIZONS))
    out["delay_block"] = {"metrics": md, "convergence": conv}
    return out


def evaluate_lambda_grid(sysp, m):
    Xa, Ya = sysp["anchors"][m]
    Xc = Xa.T; Yc = Ya.T
    specs = {
        "D": (sysp["ops_D_x"], sysp["ops_D_y"], [1]),
        "E": (sysp["ops_E_x"], sysp["ops_E_y"], HORIZONS),
        "G": (sysp["ops_G_x"], sysp["ops_G_y"], HORIZONS),
    }
    out = {}
    for arm, (ox, oy, hs) in specs.items():
        out[arm] = {}
        for lam in LAMBDA_VALUES:
            W = solve_linear(Xc, Yc, ox, oy, hs, lam, GAMMA)
            K0 = K0_matrix(Xc, Yc, ox, oy, hs, lam)
            out[arm][f"{lam:g}"] = metrics(sysp, W, None, m, ox, oy, hs, K0, arm, len(hs))
    return out


# ---------------------------------------------------------------------------
# Comparison helpers
# ---------------------------------------------------------------------------
def close(got, exp, atol=ATOL, rtol=RTOL):
    if exp is None or got is None:
        return got is None and exp is None
    if isinstance(exp, bool) or isinstance(got, bool):
        return bool(got) == bool(exp)
    if isinstance(exp, (int, float)) and isinstance(got, (int, float)):
        return abs(float(got) - float(exp)) <= atol + rtol * abs(float(exp))
    return got == exp
