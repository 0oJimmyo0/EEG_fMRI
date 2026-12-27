#!/usr/bin/env python3
"""Independent PB-P0/PB-P1 verification core (no production imports).

Implements independent least-squares formulation, generator, methods/metrics,
and aggregation helpers directly from the frozen protocol.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

REPO_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion"
PUBLIC = os.path.join(REPO_ROOT, "acmmm", "paper_b")
STAGE = os.path.join(PUBLIC, "pbp0p1")
PRIVATE = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbp0p1"
PROTOCOL_PATH = os.path.join(STAGE, "CMJ_PBP0P1_PROTOCOL_FROZEN.json")
PROTOCOL_SHA = "2659684b5d568ce8502bcb1e3a974bdc1e3eb499f20a73406c96fcaa4ce069d3"
SEEDS = [42, 1027, 3407, 67, 666]
DRAWS = 20
HORIZONS = [1, 2, 4, 8]
RHO = 1e-3
EVAL_N = 2048
STEPS = 128
ATOL = 1e-8; RTOL = 1e-6


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def proto():
    d = json.load(open(PROTOCOL_PATH, encoding="utf-8"))
    conditions = d["PB_P1_controlled_synthetic_feasibility"]["conditions"]
    return d, conditions


# ---- independent least-squares formulation of P0 ----
def stacked_constraints(X_cols, Y_cols, ops_x=None, ops_y=None, horizons=None):
    X = np.asarray(X_cols, dtype=np.float64); Y = np.asarray(Y_cols, dtype=np.float64)
    dx, m = X.shape; dy = Y.shape[0]
    blocks = []
    # anchor residual vec(W X - Y) = (X^T kron I_dy) vec(W) - vec(Y)
    anchor_A = np.kron(X.T, np.eye(dy)) / math.sqrt(m)
    anchor_b = Y.reshape(-1, order="F") / math.sqrt(m)
    blocks.append((anchor_A, anchor_b))
    op_pa = None; op_pb = None
    if ops_x is not None and ops_y is not None and horizons:
        rows = []
        for h in horizons:
            Ax = np.asarray(ops_x[h], dtype=np.float64); Ay = np.asarray(ops_y[h], dtype=np.float64)
            rows.append(np.kron(np.eye(dx), Ay) - np.kron(Ax.T, np.eye(dy)))
        op_A = np.vstack(rows) / math.sqrt(len(horizons))
        op_b = np.zeros(op_A.shape[0], dtype=np.float64)
        blocks.append((op_A, op_b))
    return blocks, (dy, dx)


def independent_solve(X_cols, Y_cols, ops_x=None, ops_y=None, horizons=None, lam=0.0, gamma=0.0):
    blocks, shape = stacked_constraints(X_cols, Y_cols, ops_x, ops_y, horizons)
    dy, dx = shape
    As = []; bs = []
    for i, (A, b) in enumerate(blocks):
        scale = 1.0 if i == 0 else math.sqrt(lam)
        As.append(scale * A); bs.append(scale * b)
    if gamma > 0:
        As.append(math.sqrt(gamma) * np.eye(dx * dy))
        bs.append(np.zeros(dx * dy))
    A_all = np.vstack(As); b_all = np.concatenate(bs)
    v, *_ = np.linalg.lstsq(A_all, b_all, rcond=None)
    return v.reshape(shape, order="F"), A_all, shape


def independent_K0(X_cols, Y_cols, ops_x=None, ops_y=None, horizons=None, lam=0.0):
    blocks, shape = stacked_constraints(X_cols, Y_cols, ops_x, ops_y, horizons)
    dy, dx = shape
    K0 = np.zeros((dx * dy, dx * dy), dtype=np.float64)
    for i, (A, _) in enumerate(blocks):
        scale = 1.0 if i == 0 else lam
        K0 += scale * (A.T @ A)
    return K0


def independent_diag(K0):
    s = np.linalg.svd(K0, compute_uv=False)
    smax = float(s[0]); smin = float(s[-1]); n = K0.shape[0]
    tol = max(K0.shape) * np.finfo(np.float64).eps * smax
    rank = int(np.count_nonzero(s > tol))
    return {"identification_rank": rank, "identification_nullity": n - rank,
            "smallest_singular_value": smin,
            "condition_number": (float(smax / smin) if rank == n and smin > 0 else None),
            "is_singular": bool(rank < n)}


def independent_gradient(W, X_cols, Y_cols, ops_x, ops_y, horizons, lam, gamma):
    X = np.asarray(X_cols); Y = np.asarray(Y_cols); m = X.shape[1]
    G = (2.0 / m) * (W @ X - Y) @ X.T
    if ops_x is not None and horizons:
        acc = np.zeros_like(W)
        for h in horizons:
            Ax = ops_x[h]; Ay = ops_y[h]; D = Ay @ W - W @ Ax
            acc += Ay.T @ D - D @ Ax.T
        G += (2.0 * lam / len(horizons)) * acc
    return G + 2.0 * gamma * W


# ---- independent generator (same frozen RNG keys/order) ----
def _rng(key):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(x) for x in key])))


def ind_block(dim, key):
    B = dim // 2
    angles = np.linspace(0.15, 1.35, B)
    radii = np.linspace(0.80, 0.95, B)
    perm = _rng(key).permutation(B)
    A = np.zeros((dim, dim))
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


def ind_unpaired(cfg, modality, seed, draw, Ash, Apriv, O):
    ds = cfg["shared_dim"]; p = cfg["private_dim"]; L = ds + p
    n = cfg["unpaired_trajectories"]; sigma = cfg["noise_sd"]
    rng = _rng([7106 + modality, seed, draw])
    z = np.empty((n, STEPS, ds))
    z[:, 0] = rng.standard_normal((n, ds))
    Lq = ind_chol(Ash)
    for t in range(1, STEPS):
        z[:, t] = z[:, t - 1] @ Ash.T + rng.standard_normal((n, ds)) @ Lq.T
    if p > 0:
        u = np.empty((n, STEPS, p))
        u[:, 0] = rng.standard_normal((n, p))
        Lp = ind_chol(Apriv)
        for t in range(1, STEPS):
            u[:, t] = u[:, t - 1] @ Apriv.T + rng.standard_normal((n, p)) @ Lp.T
        v = np.concatenate([z, u], axis=2)
    else:
        v = z
    eta = rng.standard_normal((n, STEPS, L)) * sigma
    return v @ O.T + eta


def ind_paired(cfg, seed, draw, n, prefix, Ox, Oy):
    ds = cfg["shared_dim"]; p = cfg["private_dim"]; L = ds + p; sigma = cfg["noise_sd"]
    rng = _rng([prefix, seed, draw])
    z = rng.standard_normal((n, ds))
    if p > 0:
        ux = rng.standard_normal((n, p)); uy = rng.standard_normal((n, p))
        vx = np.concatenate([z, ux], 1); vy = np.concatenate([z, uy], 1)
    else:
        vx = z; vy = z
    ex = rng.standard_normal((n, L)) * sigma
    ey = rng.standard_normal((n, L)) * sigma
    return vx @ Ox.T + ex, vy @ Oy.T + ey, z


def ind_shuffle(raw, key):
    rng = _rng(key); out = np.empty_like(raw)
    for tr in range(raw.shape[0]):
        out[tr] = raw[tr, rng.permutation(STEPS)]
    return out


def ind_operator(data):
    L = data.shape[2]
    U = data[:, :-1, :].reshape(-1, L); V = data[:, 1:, :].reshape(-1, L)
    N = U.shape[0]
    B = np.linalg.solve(U.T @ U + (N * RHO) * np.eye(L), U.T @ V)
    return B.T


def ind_powers(A):
    return {h: np.linalg.matrix_power(A, h) for h in HORIZONS}


def ind_generate_preprocess(cond_name, cfg, seed, draw):
    ds = cfg["shared_dim"]; p = cfg["private_dim"]; L = ds + p; sigma = cfg["noise_sd"]
    dyn = cfg["dynamics"]; tf = cfg["temporal_transform"]
    if dyn == "isotropic_0.9I":
        As = 0.9 * np.eye(ds); Asx = Asy = As; Apx = Apy = None
    elif dyn == "mismatched_independent_block":
        Asx = ind_block(ds, [7121, seed, draw]); Asy = ind_block(ds, [7122, seed, draw])
        As = None; Apx = Apy = None
    else:
        As = ind_block(ds, [7101, seed, draw]); Asx = Asy = As
        if p > 0:
            Apx = ind_block(p, [7102, seed, draw]); Apy = ind_block(p, [7103, seed, draw])
        else:
            Apx = Apy = None
    Ox = ind_orth(L, [7104, seed, draw]); Oy = ind_orth(L, [7105, seed, draw])
    rx = ind_unpaired(cfg, 0, seed, draw, Asx, Apx, Ox)
    ry = ind_unpaired(cfg, 1, seed, draw, Asy, Apy, Oy)
    if tf == "within_trajectory_permutation_both_modalities":
        rx = ind_shuffle(rx, [7110, seed, draw, 0]); ry = ind_shuffle(ry, [7110, seed, draw, 1])
    elif tf == "reverse_time_modality_x_only":
        rx = rx[:, ::-1, :].copy()
    # true observed population operator
    if p > 0:
        Bx = np.zeros((L, L)); By = np.zeros((L, L))
        Bx[:ds, :ds] = As; Bx[ds:, ds:] = Apx
        By[:ds, :ds] = As; By[ds:, ds:] = Apy
    else:
        Bx = Asx; By = Asy
    if tf == "reverse_time_modality_x_only":
        Bx = Bx.T
    tx = (Ox @ Bx @ Ox.T) / (1.0 + sigma ** 2)
    ty = (Oy @ By @ Oy.T) / (1.0 + sigma ** 2)
    mx = float(np.mean(rx)); sx = max(float(np.std(rx, ddof=0)), 1e-12)
    my = float(np.mean(ry)); sy = max(float(np.std(ry, ddof=0)), 1e-12)
    ux = (rx - mx) / sx; uy = (ry - my) / sy
    # standard est ops
    Aex = ind_operator(ux); Aey = ind_operator(uy)
    ex = ind_shuffle(rx, [7120, seed, draw, 0]); ey = ind_shuffle(ry, [7120, seed, draw, 1])
    AexE = ind_operator((ex - mx) / sx); AeyE = ind_operator((ey - my) / sy)
    Qfx = ind_orth(L, [7111, seed, draw, 0]); Qfy = ind_orth(L, [7111, seed, draw, 1])
    AexF = Qfx @ Aex @ Qfx.T; AeyF = Qfy @ Aey @ Qfy.T
    anchors = {}
    for m in cfg["m_values"]:
        xa, ya, _ = ind_paired(cfg, seed, draw, int(m), 7108, Ox, Oy)
        anchors[int(m)] = ((xa - mx) / sx, (ya - my) / sy)
    xe, ye, Z = ind_paired(cfg, seed, draw, EVAL_N, 7109, Ox, Oy)
    return {
        "cond": cond_name, "cfg": cfg, "seed": seed, "draw": draw, "L": L, "ds": ds, "p": p,
        "Ox": Ox, "Oy": Oy, "mx": mx, "sx": sx, "my": my, "sy": sy,
        "rx": rx, "ry": ry, "ux": ux, "uy": uy,
        "feat_mx": ux.reshape(-1, L).mean(axis=0), "feat_my": uy.reshape(-1, L).mean(axis=0),
        "eval_x": (xe - mx) / sx, "eval_y": (ye - my) / sy,
        "xsig": (Z @ Ox[:, :ds].T - mx) / sx, "ysig": (Z @ Oy[:, :ds].T - my) / sy,
        "anchors": anchors,
        "ops_std_x": ind_powers(Aex), "ops_std_y": ind_powers(Aey),
        "ops_E_x": ind_powers(AexE), "ops_E_y": ind_powers(AeyE),
        "ops_F_x": ind_powers(AexF), "ops_F_y": ind_powers(AeyF),
        "ops_G_x": ind_powers(tx), "ops_G_y": ind_powers(ty),
        "true_op_x": tx, "true_op_y": ty,
    }


# ---- independent methods/metrics ----
def ind_ridge_platonic(Xr, Yr, mx, my, g):
    L = Xr.shape[1]
    Xc = Xr - mx; Yc = Yr - my
    G = Xc.T @ Xc
    Wc = np.linalg.solve(G + (g * np.trace(G) / L) * np.eye(L), Xc.T @ Yc)
    W = Wc.T
    return W, my - W @ mx, Xc


def _canon_complement(B):
    L, r = B.shape
    basis = []
    for j in range(L):
        v = np.zeros(L); v[j] = 1.0
        for _ in range(2):
            for k in range(r):
                v = v - B[:, k] * (B[:, k] @ v)
            for q in basis:
                v = v - q * (q @ v)
        nv = np.linalg.norm(v)
        if nv > 1e-8:
            q = v / nv
            for idx in range(L):
                if abs(q[idx]) > 1e-8:
                    if q[idx] < 0:
                        q = -q
                    break
            basis.append(q)
            if len(basis) == L - r:
                break
    return np.column_stack(basis) if basis else np.zeros((L, 0))


def ind_procrustes(Xr, Yr):
    L = Xr.shape[1]
    S = Yr.T @ Xr
    U, s, Vt = np.linalg.svd(S, full_matrices=False)
    smax = float(s[0]) if s.size else 0.0
    tol = max(S.shape) * np.finfo(np.float64).eps * smax
    r = int(np.count_nonzero(s > tol)) if smax > 0 else 0
    Ur = U[:, :r]; Vr = Vt[:r, :].T
    W = Ur @ Vr.T if r > 0 else np.zeros((L, L))
    if r < L:
        W = W + _canon_complement(Ur) @ _canon_complement(Vr).T
    return W


def ind_dsa(Xc, Yc, ox, oy, hs, lam):
    L = Xc.shape[0]; m = Xc.shape[1]; nh = len(hs)
    Xt = torch.tensor(Xc, dtype=torch.float64); Yt = torch.tensor(Yc, dtype=torch.float64)
    I = torch.eye(L, dtype=torch.float64)
    Axs = [torch.tensor(ox[h], dtype=torch.float64) for h in hs]
    Ays = [torch.tensor(oy[h], dtype=torch.float64) for h in hs]
    P = torch.zeros((L, L), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([P], lr=0.01)
    def cay(Pv):
        K = Pv - Pv.T
        return torch.linalg.solve(I + K, I - K)
    def loss(Q):
        v = torch.sum((Q @ Xt - Yt) ** 2) / m
        s = torch.zeros((), dtype=torch.float64)
        for Ax, Ay in zip(Axs, Ays):
            s = s + torch.sum((Ay @ Q - Q @ Ax) ** 2)
        return v + lam * s / nh
    ls = []
    for _ in range(200):
        opt.zero_grad(set_to_none=True)
        Q = cay(P); l = loss(Q); ls.append(float(l.detach())); l.backward(); opt.step()
    Q = cay(P); lf = loss(Q); opt.zero_grad(set_to_none=True); lf.backward()
    return Q.detach().numpy().copy(), {
        "h_initial_loss": float(ls[0]), "h_final_loss": float(lf.detach()),
        "h_min_loss": float(min(ls + [float(lf.detach())])),
        "h_relative_decrease": float((ls[0] - float(lf.detach())) / max(abs(ls[0]), 1e-12)),
        "h_final_grad_inf_norm": float(P.grad.detach().abs().max()),
        "h_orthogonality_error": float(np.max(np.abs(Q.detach().numpy().T @ Q.detach().numpy() - np.eye(L))))}


def ind_metrics(W, b, sysp, Xa, Ya, ops_common_x, ops_common_y, ops_ax, ops_ay, hs, K0):
    L = sysp["L"]; m = Xa.shape[0]
    if b is None:
        b = np.zeros(L)
    M = sysp["eval_x"] @ W.T + b[None, :]
    Yn = sysp["eval_y"]
    Mn = M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)
    Ynorm = Yn / np.maximum(np.linalg.norm(Yn, axis=1, keepdims=True), 1e-12)
    S = Mn @ Ynorm.T
    dg = np.diag(S)
    ranks = 1 + np.count_nonzero(S > dg[:, None], axis=1)
    r1 = float(np.mean(ranks == 1)); r5 = float(np.mean(ranks <= 5)); mrr = float(np.mean(1.0 / ranks))
    pred_mse = float(np.mean((M - Yn) ** 2))
    xmap = sysp["xsig"] @ W.T + b[None, :]
    norm_err = float(np.linalg.norm(xmap - sysp["ysig"]) / (np.linalg.norm(sysp["ysig"]) + 1e-12))
    anc = float(np.sum((Xa @ W.T + b[None, :] - Ya) ** 2) / m)
    opc = sum(float(np.sum((ops_common_y[h] @ W - W @ ops_common_x[h]) ** 2)) for h in HORIZONS) / len(HORIZONS)
    if ops_ax is not None and ops_ay is not None and hs:
        opa = sum(float(np.sum((ops_ay[h] @ W - W @ ops_ax[h]) ** 2)) for h in hs) / len(hs)
    else:
        opa = None
    dia = independent_diag(K0)
    return {
        "recall_at_1": r1, "recall_at_5": r5, "mrr": mrr,
        "normalized_mapping_error_shared": norm_err,
        "test_prediction_mse": pred_mse, "anchor_residual_mse": anc,
        "operator_residual_mse_common_est": float(opc),
        "operator_residual_mse_arm": (float(opa) if opa is not None else None),
        "ridge_norm_sq": float(np.sum(W ** 2)),
        **dia,
    }


def method_labels(cond_name, m):
    labels = ["A", "B", "C", "D", "E", "F", "G", "H"]
    if cond_name == "primary" and int(m) in (4, 16):
        labels += ["A_gamma_1e-05", "A_gamma_0.1", "A_gamma_1", "A_gamma_10",
                   "D_lambda_0.01", "D_lambda_0.1", "D_lambda_10", "D_lambda_100",
                   "D_gamma_1e-05", "D_gamma_0.1", "D_gamma_1", "D_gamma_10"]
    return labels


def independent_evaluate(sysp):
    L = sysp["L"]; res = {}; conv = {}
    for m in [int(x) for x in sysp["cfg"]["m_values"]]:
        Xr, Yr = sysp["anchors"][m]
        Xc = Xr.T; Yc = Yr.T
        rm = {}; cm = {}
        for label in method_labels(sysp["cond"], m):
            b = None; opx = opy = None; hs = None
            if label == "A" or label.startswith("A_gamma_"):
                g = 1e-3 if label == "A" else float(label[len("A_gamma_"):])
                W, b, Xcc = ind_ridge_platonic(Xr, Yr, sysp["feat_mx"], sysp["feat_my"], g)
                K0 = independent_K0(Xcc.T, (Yr - sysp["feat_my"]).T, None, None, None, 0.0)
            elif label == "B":
                W = ind_procrustes(Xr, Yr)
                K0 = independent_K0(Xc, Yc, None, None, None, 0.0)
            elif label == "C":
                opx, opy, hs, lam, gam = sysp["ops_std_x"], sysp["ops_std_y"], [1], 1.0, 1e-3
                W, _, _ = independent_solve(Xc, Yc, opx, opy, hs, lam, gam)
                K0 = independent_K0(Xc, Yc, opx, opy, hs, lam)
            elif label == "D":
                opx, opy, hs, lam, gam = sysp["ops_std_x"], sysp["ops_std_y"], HORIZONS, 1.0, 1e-3
                W, _, _ = independent_solve(Xc, Yc, opx, opy, hs, lam, gam)
                K0 = independent_K0(Xc, Yc, opx, opy, hs, lam)
            elif label.startswith("D_lambda_"):
                lam = float(label[len("D_lambda_"):])
                opx, opy, hs, gam = sysp["ops_std_x"], sysp["ops_std_y"], HORIZONS, 1e-3
                W, _, _ = independent_solve(Xc, Yc, opx, opy, hs, lam, gam)
                K0 = independent_K0(Xc, Yc, opx, opy, hs, lam)
            elif label.startswith("D_gamma_"):
                gam = float(label[len("D_gamma_"):])
                opx, opy, hs, lam = sysp["ops_std_x"], sysp["ops_std_y"], HORIZONS, 1.0
                W, _, _ = independent_solve(Xc, Yc, opx, opy, hs, lam, gam)
                K0 = independent_K0(Xc, Yc, opx, opy, hs, lam)
            elif label == "E":
                opx, opy, hs, lam, gam = sysp["ops_E_x"], sysp["ops_E_y"], HORIZONS, 1.0, 1e-3
                W, _, _ = independent_solve(Xc, Yc, opx, opy, hs, lam, gam)
                K0 = independent_K0(Xc, Yc, opx, opy, hs, lam)
            elif label == "F":
                opx, opy, hs, lam, gam = sysp["ops_F_x"], sysp["ops_F_y"], HORIZONS, 1.0, 1e-3
                W, _, _ = independent_solve(Xc, Yc, opx, opy, hs, lam, gam)
                K0 = independent_K0(Xc, Yc, opx, opy, hs, lam)
            elif label == "G":
                opx, opy, hs, lam, gam = sysp["ops_G_x"], sysp["ops_G_y"], HORIZONS, 1.0, 1e-3
                W, _, _ = independent_solve(Xc, Yc, opx, opy, hs, lam, gam)
                K0 = independent_K0(Xc, Yc, opx, opy, hs, lam)
            elif label == "H":
                opx, opy, hs = sysp["ops_std_x"], sysp["ops_std_y"], HORIZONS
                W, hc = ind_dsa(Xc, Yc, opx, opy, hs, 1.0)
                cm.update(hc)
                K0 = independent_K0(Xc, Yc, opx, opy, hs, 1.0)
            else:
                raise ValueError(label)
            rm[label] = ind_metrics(W, b, sysp, Xr, Yr,
                                    sysp["ops_std_x"], sysp["ops_std_y"], opx, opy, hs, K0)
        res[m] = rm; conv[m] = cm
    return res, conv


# ---- aggregation ----
def agg_summary(values):
    v = np.asarray([x for x in values if x is not None], dtype=np.float64)
    if v.size == 0:
        return None
    return {"n_systems": int(v.size), "mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if v.size > 1 else 0.0,
            "median": float(np.median(v)), "min": float(np.min(v)), "max": float(np.max(v)),
            "sem": float(np.std(v, ddof=1) / math.sqrt(v.size)) if v.size > 1 else 0.0}


def agg_paired(a, b, idx, seeds_vals=None):
    diffs = [(float(x) - float(y), i) for i, (x, y) in enumerate(zip(a, b)) if x is not None and y is not None]
    if not diffs:
        return None
    d = np.asarray([x[0] for x in diffs])
    out = {"n_pairs": int(d.size), "mean_diff": float(np.mean(d)),
           "std_diff": float(np.std(d, ddof=1)) if d.size > 1 else 0.0,
           "sem_diff": float(np.std(d, ddof=1) / math.sqrt(d.size)) if d.size > 1 else 0.0,
           "median_diff": float(np.median(d)),
           "positive_count": int(np.count_nonzero(d > 0)),
           "negative_count": int(np.count_nonzero(d < 0)),
           "zero_count": int(np.count_nonzero(d == 0))}
    if d.size == len(a) == len(idx[0]):
        means = d[idx].mean(axis=1)
        lo, hi = np.percentile(means, [2.5, 97.5], method="linear")
        out["ci95_low"] = float(lo); out["ci95_high"] = float(hi)
    else:
        out["ci95_low"] = None; out["ci95_high"] = None
    return out
