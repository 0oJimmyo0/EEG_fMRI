#!/usr/bin/env python3
"""PB-P2A production core: operators, P1B-R methods, corrected SOBI, retrieval metrics."""
from __future__ import annotations

import math
import os
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
PBP1B = os.path.abspath(os.path.join(HERE, "..", "pbp1b"))
PBPP01 = os.path.abspath(os.path.join(HERE, "..", "pbp0p1"))
for _p in (PBP1B, PBPP01):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import pbp1b_core as C
import pbp1b_erratum_v1 as E

P1 = C.P1
HORIZONS = [1, 2, 4, 8]
OPERATOR_RHO = 1e-3
SOLVER_LAMBDA = 1.0
SOLVER_GAMMA = 1e-3
PCA_DIM = 16
MAIN_METHODS = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "L", "GS", "SC"]
G_LAMBDAS = [0.01, 0.1, 1.0, 10.0, 100.0]
B_GAMMAS = [1e-5, 1e-3, 0.1, 1.0, 10.0]


def fit_direct_operator_list(trajs, h, rho=OPERATOR_RHO):
    L = trajs[0].shape[1]
    prev_list = []; nxt_list = []
    for x in trajs:
        if x.shape[0] > h:
            prev_list.append(x[:-h]); nxt_list.append(x[h:])
    prev = np.concatenate(prev_list, axis=0); nxt = np.concatenate(nxt_list, axis=0)
    N = prev.shape[0]
    B = np.linalg.solve(prev.T @ prev + (N * rho) * np.eye(L), prev.T @ nxt)
    return B.T


def fit_ops_direct_list(trajs, horizons=HORIZONS):
    return {int(h): fit_direct_operator_list(trajs, int(h)) for h in horizons}


def powers_of(A1, horizons=HORIZONS):
    return {int(h): np.linalg.matrix_power(A1, int(h)) for h in horizons}


def shuffle_within_trajs(trajs, key_base):
    out = []
    for i, x in enumerate(trajs):
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(v) for v in list(key_base) + [i]])))
        perm = rng.permutation(x.shape[0])
        out.append(x[perm].copy())
    return out


def shuffle_global_trajs(trajs, key):
    lengths = [x.shape[0] for x in trajs]
    pooled = np.concatenate(trajs, axis=0)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(v) for v in key])))
    perm = rng.permutation(pooled.shape[0])
    sh = pooled[perm]
    out = []; p = 0
    for n in lengths:
        out.append(sh[p:p + n].copy()); p += n
    return out


def random_orthogonal(L, key):
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(v) for v in key])))
    G = rng.standard_normal((L, L))
    Q, R = np.linalg.qr(G)
    signs = np.where(np.diag(R) < 0, -1.0, 1.0)
    return Q * signs[None, :]


def random_basis_ops(ops_G, seed, rotation, modality_id, horizons=HORIZONS):
    out = {}
    for hi, h in enumerate(horizons):
        Q = random_orthogonal(ops_G[h].shape[0], [8304, int(seed), int(rotation), int(modality_id), int(hi)])
        out[int(h)] = Q @ ops_G[int(h)] @ Q.T
    return out


def sobi_fit_trajs(trajs, horizons=HORIZONS):
    L = trajs[0].shape[1]
    rows = np.concatenate(trajs, axis=0)
    rows = rows - rows.mean(axis=0, keepdims=True)
    N = rows.shape[0]
    C0 = (rows.T @ rows) / float(N)
    vals, vecs = np.linalg.eigh(0.5 * (C0 + C0.T))
    vals_c = np.maximum(vals, 1e-12)
    P = vecs @ np.diag(1.0 / np.sqrt(vals_c)) @ vecs.T
    Pinv = vecs @ np.diag(np.sqrt(vals_c)) @ vecs.T
    Bs = []
    for h in horizons:
        prevs = [x[:-h] for x in trajs if x.shape[0] > h]
        nxts = [x[h:] for x in trajs if x.shape[0] > h]
        prev = np.concatenate(prevs, axis=0); nxt = np.concatenate(nxts, axis=0)
        prev = prev - prev.mean(axis=0, keepdims=True)
        nxt = nxt - nxt.mean(axis=0, keepdims=True)
        Rh = (nxt.T @ prev) / float(prev.shape[0])
        Sh = 0.5 * (Rh + Rh.T)
        Bs.append(P @ Sh @ P)
    V, sweeps, rel = C.joint_diagonalize_jacobi(Bs)
    sig = np.stack([np.diag(V.T @ B @ V) for B in Bs], axis=0)
    orth = float(np.max(np.abs(V.T @ V - np.eye(L))))
    return {"P": P, "Pinv": Pinv, "V": V, "sig": sig, "sweeps": int(sweeps),
            "rel_change": float(rel), "orth": orth, "horizons": list(horizons),
            "C0_cond": float(np.max(vals_c) / np.min(vals_c))}


def sobi_align_anchor(sobi_src, sobi_tgt, X_src, Y_tgt):
    Vx, Vy = sobi_src["V"], sobi_tgt["V"]
    Px, Pinvy = sobi_src["P"], sobi_tgt["Pinv"]
    Sx, Sy = sobi_src["sig"], sobi_tgt["sig"]
    L = Vx.shape[0]
    cost = np.sum((Sx[:, :, None] - Sy[:, None, :]) ** 2, axis=0)
    ri, ci = linear_sum_assignment(cost)
    assign = {int(i): int(j) for i, j in zip(ri, ci)}
    Vy_m = np.column_stack([Vy[:, assign[i]] for i in range(L)])
    pxw = Vx.T @ (Px @ X_src.T)
    pyw = Vy_m.T @ (sobi_tgt["P"] @ Y_tgt.T)
    signs = np.where(np.sum(pxw * pyw, axis=1) >= 0.0, 1.0, -1.0)
    W = Pinvy @ (Vy_m @ (signs[:, None] * (Vx.T @ Px)))
    total_cost = float(np.sum([cost[i, assign[i]] for i in range(L)]))
    return W, {"sobi_assignment_cost": total_cost,
               "sobi_matched_assignment": [assign[i] for i in range(L)],
               "sobi_signs": signs.tolist()}


def fit_mapping(method, X_rows, Y_rows, ops_src=None, ops_tgt=None,
                mean_x=None, mean_y=None, sobi_src=None, sobi_tgt=None,
                lam=SOLVER_LAMBDA, gamma=SOLVER_GAMMA, horizons=HORIZONS):
    X = np.asarray(X_rows, dtype=np.float64); Y = np.asarray(Y_rows, dtype=np.float64)
    Xc = X.T; Yc = Y.T
    if method == "A":
        W, b, _ = P1.fit_platonic_ridge(X, Y, mean_x, mean_y, 1e-3)
        return W, b, None
    if method == "B":
        W, _, _, _ = P1.solve_alignment(Xc, Yc, None, None, None, 0.0, gamma)
        return W, None, None
    if method == "C":
        return P1.fit_procrustes(X, Y), None, None
    if method in ("D", "E", "F", "G", "H", "I", "GS", "SC"):
        if method == "D":
            hs = [1]; ox = {1: ops_src["ops_G"][1]}; oy = {1: ops_tgt["ops_G"][1]}
        elif method == "E":
            hs = list(HORIZONS); ox = ops_src["ops_E"]; oy = ops_tgt["ops_E"]
        elif method == "F":
            hs = [2]; ox = {2: ops_src["ops_G"][2]}; oy = {2: ops_tgt["ops_G"][2]}
        elif method == "G":
            hs = list(HORIZONS); ox = ops_src["ops_G"]; oy = ops_tgt["ops_G"]
        elif method == "H":
            hs = list(HORIZONS); ox = ops_src["ops_H"]; oy = ops_tgt["ops_H"]
        elif method == "I":
            hs = list(HORIZONS); ox = ops_src["ops_I"]; oy = ops_tgt["ops_I"]
        elif method == "GS":
            hs = list(HORIZONS); ox = ops_src["ops_GS"]; oy = ops_tgt["ops_GS"]
        elif method == "SC":
            hs = list(HORIZONS); ox = ops_src["ops_SC"]; oy = ops_tgt["ops_SC"]
        W, _, _, _ = P1.solve_alignment(Xc, Yc, ox, oy, hs, lam, gamma)
        return W, None, None
    if method == "L":
        W, aux = sobi_align_anchor(sobi_src, sobi_tgt, X, Y)
        return W, None, aux
    raise ValueError(method)


def alignment_k0_diag(method, X_rows, Y_rows, ops_src=None, ops_tgt=None,
                      mean_x=None, mean_y=None, horizons=HORIZONS):
    X = np.asarray(X_rows, dtype=np.float64); Y = np.asarray(Y_rows, dtype=np.float64)
    Xc = X.T; Yc = Y.T
    if method == "A":
        Xc_centered = (X - mean_x[None, :]).T
        K0 = P1.build_anchor_normal_matrix(Xc_centered, Y.shape[1])
    elif method in ("B", "C"):
        K0 = P1.build_anchor_normal_matrix(Xc, Y.shape[1])
    elif method == "D":
        K0 = C.K0_linear(Xc, {1: ops_src["ops_G"][1]}, {1: ops_tgt["ops_G"][1]}, [1], 1.0)
    elif method == "E":
        K0 = C.K0_linear(Xc, ops_src["ops_E"], ops_tgt["ops_E"], HORIZONS, 1.0)
    elif method == "F":
        K0 = C.K0_linear(Xc, {2: ops_src["ops_G"][2]}, {2: ops_tgt["ops_G"][2]}, [2], 1.0)
    elif method in ("G", "L"):
        K0 = C.K0_linear(Xc, ops_src["ops_G"], ops_tgt["ops_G"], HORIZONS, 1.0)
    elif method == "H":
        K0 = C.K0_linear(Xc, ops_src["ops_H"], ops_tgt["ops_H"], HORIZONS, 1.0)
    elif method == "I":
        K0 = C.K0_linear(Xc, ops_src["ops_I"], ops_tgt["ops_I"], HORIZONS, 1.0)
    elif method == "GS":
        K0 = C.K0_linear(Xc, ops_src["ops_GS"], ops_tgt["ops_GS"], HORIZONS, 1.0)
    elif method == "SC":
        K0 = C.K0_linear(Xc, ops_src["ops_SC"], ops_tgt["ops_SC"], HORIZONS, 1.0)
    else:
        raise ValueError(method)
    return P1.identification_diagnostics(K0)


def eval_retrieval(W, b, Z_source, Z_target, manifest):
    queries = manifest["queries"]
    nq = len(queries)
    if nq == 0:
        return {"n_queries": 0}
    q_rows = np.asarray([q["query_row"] for q in queries], dtype=np.int64)
    c_rows = np.asarray([q["candidate_rows"] for q in queries], dtype=np.int64)
    t_pos = np.asarray([q["target_pos"] for q in queries], dtype=np.int64)
    Qf = Z_source[q_rows]  # nq x 16
    Cf = Z_target[c_rows]  # nq x 16 x 16
    pred = Qf @ W.T
    if b is not None:
        pred = pred + np.asarray(b)[None, :]
    pnorm = np.linalg.norm(pred, axis=1)
    cnorm = np.linalg.norm(Cf, axis=2)
    punit = pred / np.maximum(pnorm[:, None], 1e-12)
    cunit = Cf / np.maximum(cnorm[:, :, None], 1e-12)
    sim = np.einsum("qd,qcd->qc", punit, cunit)
    rows = np.arange(nq)
    tsim = sim[rows, t_pos]
    higher = np.sum(sim > tsim[:, None], axis=1)
    eq = np.sum(sim == tsim[:, None], axis=1) - 1
    # exact tie-adjusted expectation under uniformly random ordering of exact ties
    H = np.concatenate([[0.0], np.cumsum(1.0 / np.arange(1, 17, dtype=np.float64))])
    r1 = np.where(higher == 0, 1.0 / (eq + 1), 0.0)
    r5 = np.clip(5 - higher, 0, eq + 1) / (eq + 1)
    mrr = (H[higher + eq + 1] - H[higher]) / (eq + 1)
    return {
        "n_queries": int(nq),
        "recall_at_1": float(np.mean(r1)),
        "recall_at_5": float(np.mean(r5)),
        "mrr": float(np.mean(mrr)),
        "zero_norm_query_rate": float(np.mean(pnorm <= 1e-12)),
        "zero_norm_candidate_rate": float(np.mean(cnorm <= 1e-12)),
        "exact_tie_query_rate": float(np.mean(eq > 0)),
        "mean_tied_competitors": float(np.mean(eq)),
        "max_tied_competitors": int(np.max(eq)),
        "target_zero_norm_rate": float(np.mean(cnorm[rows, t_pos] <= 1e-12)),
    }


def reconstruction_diagnostic(W, b, Z_source, Z_target):
    pred = Z_source @ W.T
    if b is not None:
        pred = pred + np.asarray(b)[None, :]
    den = float(np.sum(Z_target * Z_target))
    mse = float(np.sum((pred - Z_target) ** 2) / den) if den > 0 else None
    persist = float(np.sum((Z_target[1:] - Z_target[:-1]) ** 2) / den) if den > 0 else None
    return {"normalized_mse_mapping": mse, "normalized_mse_persistence_1s": persist,
            "normalized_mse_mean_zero": 1.0 if den > 0 else None}


def operator_spectral_stats(ops):
    out = {}
    for h, A in sorted(ops.items()):
        A = np.asarray(A, dtype=np.float64)
        ev = np.linalg.eigvals(A)
        sv = np.linalg.svd(A, compute_uv=False)
        smax = float(sv[0]) if sv.size else 0.0
        smin = float(sv[-1]) if sv.size else 0.0
        out[str(int(h))] = {
            "spectral_radius": float(np.max(np.abs(ev))) if ev.size else 0.0,
            "eigen_real": [float(x) for x in np.real(ev)],
            "eigen_imag": [float(x) for x in np.imag(ev)],
            "singular_max": smax, "singular_min": smin,
            "condition_number": float(smax / smin) if smin > 1e-12 else None,
            "frobenius_norm": float(np.linalg.norm(A, "fro")),
            "determinant": float(np.linalg.det(A)),
        }
    return out
