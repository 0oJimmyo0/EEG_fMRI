#!/usr/bin/env python3
"""PB-P1B production core: direct-horizon partial-observation identification.

Reuses frozen PB-P1 infrastructure read-only (block dynamics, orthogonal maps,
linear alignment solver/canonical Procrustes) plus new AR-mixture generator,
per-feature unpaired-only preprocessing, direct horizon operators, methods A-L,
anchor-constrained orthogonal DSA controls and SOBI-style joint diagonalization.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import hashlib
import json
import math
import resource
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

import sys
HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.abspath(os.path.join(HERE, "..", "pbp0p1"))
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)
import pbp_core as P1  # frozen PB-P0/P1 production core read-only

PROTOCOL_PATH = os.path.join(HERE, "CMJ_PBP1B_PROTOCOL_FROZEN.json")
PROTOCOL_SHA256 = "dc8dd664bb9066242fb10dcdbe235fb88f5858a2540894214297bfc615f47bdf"
PRIVATE_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbp1b"
SEEDS = [42, 1027, 3407, 67, 666]
DRAWS_PER_SEED = 20
HORIZONS = [1, 2, 4, 8]
RHO = 1e-3
GAMMA = 1e-3
LAMBDA = 1.0
EVAL_N = 2048
STEPS = 128
R = 0.5
SHARED_DIM = 16
SHARED_DELTA = np.linspace(0.02, 0.45, SHARED_DIM)
PRIVATE_DELTA8 = np.linspace(0.02, 0.45, 8)
NESTED_MAX_M = 32
TOL_ATOL = 1e-8
TOL_RTOL = 1e-6

CONDITIONS = {
    "1_pb_p1_primary": {"cid": 1, "kind": "block", "m_values": [2, 4, 8, 16, 32],
                        "noise_sd": 0.1, "unpaired_trajectories": 128},
    "2_ar_mixture_primary": {"cid": 2, "kind": "ar", "m_values": [2, 4, 8, 16, 32],
                             "noise_sd": 0.1, "unpaired_trajectories": 128,
                             "delta_mode": "shared", "private_dim": 0, "temporal_transform": "none",
                             "y_permute_delta": False},
    "3_ar_noiseless": {"cid": 3, "kind": "ar", "m_values": [4, 16], "noise_sd": 0.0,
                       "unpaired_trajectories": 128, "delta_mode": "shared", "private_dim": 0,
                       "temporal_transform": "none", "y_permute_delta": False},
    "4_ar_noise03": {"cid": 4, "kind": "ar", "m_values": [4, 16], "noise_sd": 0.3,
                     "unpaired_trajectories": 128, "delta_mode": "shared", "private_dim": 0,
                     "temporal_transform": "none", "y_permute_delta": False},
    "5_ar_unpaired16": {"cid": 5, "kind": "ar", "m_values": [4, 16], "noise_sd": 0.1,
                        "unpaired_trajectories": 16, "delta_mode": "shared", "private_dim": 0,
                        "temporal_transform": "none", "y_permute_delta": False},
    "6_ar_unpaired512": {"cid": 6, "kind": "ar", "m_values": [4, 16], "noise_sd": 0.1,
                         "unpaired_trajectories": 512, "delta_mode": "shared", "private_dim": 0,
                         "temporal_transform": "none", "y_permute_delta": False},
    "7_ar_repeated_delta025": {"cid": 7, "kind": "ar", "m_values": [4, 16], "noise_sd": 0.1,
                               "unpaired_trajectories": 128, "delta_mode": "repeated025",
                               "private_dim": 0, "temporal_transform": "none", "y_permute_delta": False},
    "8_ar_private8": {"cid": 8, "kind": "ar", "m_values": [4, 16], "noise_sd": 0.1,
                      "unpaired_trajectories": 128, "delta_mode": "shared_private",
                      "private_dim": 8, "temporal_transform": "none", "y_permute_delta": False},
    "9_ar_y_delta_permuted": {"cid": 9, "kind": "ar", "m_values": [4, 16], "noise_sd": 0.1,
                              "unpaired_trajectories": 128, "delta_mode": "shared", "private_dim": 0,
                              "temporal_transform": "none", "y_permute_delta": True},
    "10_ar_temporal_permutation": {"cid": 10, "kind": "ar", "m_values": [4, 16], "noise_sd": 0.1,
                                   "unpaired_trajectories": 128, "delta_mode": "shared",
                                   "private_dim": 0, "temporal_transform": "within_trajectory",
                                   "y_permute_delta": False},
}
METHODS = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L"]
METRIC_NAMES = [
    "recall_at_1", "recall_at_5", "mrr", "shared_reconstruction_error",
    "anchor_residual_mse", "operator_commutator_residual_arm",
    "operator_commutator_residual_population",
    "identification_rank", "identification_nullity", "smallest_singular_value",
    "condition_number", "is_singular", "metrics_time_seconds", "wall_time_seconds", "method_peak_working_bytes",
    "spectral_min_gap", "spectral_tie", "sobi_assignment_cost", "sobi_jacobi_sweeps",
    "sobi_orthogonality_error",
]
DSA_CONDITIONS = ["1_pb_p1_primary", "2_ar_mixture_primary", "8_ar_private8", "9_ar_y_delta_permuted"]
DSA_M = [4, 16]
LAMBDA_GRID_CONDITIONS = ["2_ar_mixture_primary", "8_ar_private8"]
LAMBDA_VALUES = [0.01, 0.1, 1.0, 10.0, 100.0]


def verify_protocol() -> str:
    if not os.path.isfile(PROTOCOL_PATH):
        raise FileNotFoundError("PB-P1B frozen protocol missing")
    h = hashlib.sha256(open(PROTOCOL_PATH, "rb").read()).hexdigest()
    if h != PROTOCOL_SHA256:
        raise RuntimeError(f"PB-P1B protocol hash mismatch {h}")
    d = json.load(open(PROTOCOL_PATH, encoding="utf-8"))
    if d.get("status") != "FROZEN_BEFORE_SCORING":
        raise RuntimeError("PB-P1B protocol not frozen")
    return h


def clean_json_obj(x):
    if isinstance(x, dict):
        return {str(k): clean_json_obj(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean_json_obj(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if math.isfinite(v) else None
    if isinstance(x, (np.integer, int)):
        return int(x)
    return x


def save_json_atomic(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(clean_json_obj(obj), f)
    os.replace(tmp, path)


def rng_for(key):
    return P1.rng_for(key)


def make_orthogonal(L: int, key) -> np.ndarray:
    return P1.make_orthogonal(L, key)


def lambda_h(deltas: np.ndarray, h: int, r: float = R) -> np.ndarray:
    d = np.asarray(deltas, dtype=np.float64)
    return 0.5 * ((r + d) ** int(h) + (r - d) ** int(h))


def shuffle_trajectories(raw: np.ndarray, key) -> np.ndarray:
    rng = rng_for(key)
    out = np.empty_like(raw)
    for tr in range(raw.shape[0]):
        perm = rng.permutation(raw.shape[1])
        out[tr] = raw[tr, perm]
    return out


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------
def generate_ar_unpaired(deltas: np.ndarray, O: np.ndarray, seed: int, draw: int,
                         modality: int, n_traj: int, sigma: float) -> np.ndarray:
    rng = rng_for([8106 if modality == 0 else 8107, seed, draw])
    T = STEPS; L = len(deltas)
    a = R + deltas; b = R - deltas
    u = np.empty((n_traj, T, L), dtype=np.float64)
    v = np.empty((n_traj, T, L), dtype=np.float64)
    u[:, 0, :] = rng.standard_normal((n_traj, L))
    v[:, 0, :] = rng.standard_normal((n_traj, L))
    sa = np.sqrt(1.0 - a * a); sb = np.sqrt(1.0 - b * b)
    for t in range(1, T):
        eu = rng.standard_normal((n_traj, L)) * sa[None, :]
        ev = rng.standard_normal((n_traj, L)) * sb[None, :]
        u[:, t, :] = u[:, t - 1, :] * a[None, :] + eu
        v[:, t, :] = v[:, t - 1, :] * b[None, :] + ev
    s = (u + v) / math.sqrt(2.0)
    eta = rng.standard_normal((n_traj, T, L)) * sigma
    return s @ O.T + eta


def generate_block_unpaired(A_shared: np.ndarray, O: np.ndarray, seed: int, draw: int,
                            modality: int, n_traj: int, sigma: float) -> np.ndarray:
    rng = rng_for([7106 if modality == 0 else 7107, seed, draw])
    T = STEPS; ds = A_shared.shape[0]
    z = np.empty((n_traj, T, ds), dtype=np.float64)
    z[:, 0, :] = rng.standard_normal((n_traj, ds))
    Lq = P1.innovation_chol(A_shared)
    for t in range(1, T):
        eps = rng.standard_normal((n_traj, ds)) @ Lq.T
        z[:, t, :] = z[:, t - 1, :] @ A_shared.T + eps
    eta = rng.standard_normal((n_traj, T, ds)) * sigma
    return z @ O.T + eta


def generate_paired_ar(seed: int, draw: int, Ox: np.ndarray, Oy: np.ndarray,
                       private_dim: int, sigma: float, which_key: int, n: int):
    rng = rng_for([which_key, seed, draw])
    ds = SHARED_DIM; L = ds + private_dim
    z = rng.standard_normal((n, ds))
    if private_dim > 0:
        ux = rng.standard_normal((n, private_dim))
        uy = rng.standard_normal((n, private_dim))
        vx = np.concatenate([z, ux], axis=1)
        vy = np.concatenate([z, uy], axis=1)
    else:
        vx = z; vy = z
    ex = rng.standard_normal((n, L)) * sigma
    ey = rng.standard_normal((n, L)) * sigma
    return vx @ Ox.T + ex, vy @ Oy.T + ey, z


def generate_paired_block(seed: int, draw: int, Ox: np.ndarray, Oy: np.ndarray,
                          sigma: float, which_key: int, n: int):
    rng = rng_for([which_key, seed, draw])
    L = Ox.shape[0]
    z = rng.standard_normal((n, L))
    ex = rng.standard_normal((n, L)) * sigma
    ey = rng.standard_normal((n, L)) * sigma
    return z @ Ox.T + ex, z @ Oy.T + ey, z


def make_base_system(cond_name: str, seed: int, draw: int) -> dict:
    cs = CONDITIONS[cond_name]; cid = int(cs["cid"]); L = SHARED_DIM + int(cs.get("private_dim", 0))
    sigma = float(cs["noise_sd"]); n_traj = int(cs["unpaired_trajectories"])
    if cs["kind"] == "block":
        A_shared = P1.block_dynamics(SHARED_DIM, [7101, seed, draw])
        Ox = make_orthogonal(SHARED_DIM, [7104, seed, draw])
        Oy = make_orthogonal(SHARED_DIM, [7105, seed, draw])
        raw_x = generate_block_unpaired(A_shared, Ox, seed, draw, 0, n_traj, sigma)
        raw_y = generate_block_unpaired(A_shared, Oy, seed, draw, 1, n_traj, sigma)
        xa, ya, _ = generate_paired_block(seed, draw, Ox, Oy, sigma, 7108, NESTED_MAX_M)
        xe, ye, ze = generate_paired_block(seed, draw, Ox, Oy, sigma, 7109, EVAL_N)
        return {"condition": cond_name, "cid": cid, "cfg": cs, "seed": int(seed), "draw": int(draw),
                "L": L, "shared_dim": SHARED_DIM, "private_dim": 0, "noise_sd": sigma,
                "O_x": Ox, "O_y": Oy, "raw_x": raw_x, "raw_y": raw_y,
                "anchors_raw32": (xa, ya), "x_eval_raw": xe, "y_eval_raw": ye, "z_eval": ze,
                "A_shared": A_shared, "delta_x": None, "delta_y": None,
                "delta_private": None, "A_priv_x": None, "A_priv_y": None}
    # AR mixture conditions
    p = int(cs["private_dim"])
    if cs["delta_mode"] == "repeated025":
        delta_x = np.full(SHARED_DIM, 0.25); delta_y = delta_x.copy(); delta_priv = None
    else:
        delta_x = SHARED_DELTA.copy(); delta_y = SHARED_DELTA.copy()
        delta_priv = PRIVATE_DELTA8.copy() if p > 0 else None
        if p > 0:
            delta_x = np.concatenate([SHARED_DELTA, PRIVATE_DELTA8])
            delta_y = np.concatenate([SHARED_DELTA, PRIVATE_DELTA8])
    if cs["y_permute_delta"]:
        perm = rng_for([8111, seed, draw]).permutation(SHARED_DIM)
        delta_y = delta_x[perm].copy()
    Ox = make_orthogonal(L, [8104, seed, draw])
    Oy = make_orthogonal(L, [8105, seed, draw])
    raw_x = generate_ar_unpaired(delta_x, Ox, seed, draw, 0, n_traj, sigma)
    raw_y = generate_ar_unpaired(delta_y, Oy, seed, draw, 1, n_traj, sigma)
    if cs["temporal_transform"] == "within_trajectory":
        raw_x = shuffle_trajectories(raw_x, [8110, seed, draw, 0])
        raw_y = shuffle_trajectories(raw_y, [8110, seed, draw, 1])
    xa, ya, _ = generate_paired_ar(seed, draw, Ox, Oy, p, sigma, 8108, NESTED_MAX_M)
    xe, ye, ze = generate_paired_ar(seed, draw, Ox, Oy, p, sigma, 8109, EVAL_N)
    return {"condition": cond_name, "cid": cid, "cfg": cs, "seed": int(seed), "draw": int(draw),
            "L": L, "shared_dim": SHARED_DIM, "private_dim": p, "noise_sd": sigma,
            "O_x": Ox, "O_y": Oy, "raw_x": raw_x, "raw_y": raw_y,
            "anchors_raw32": (xa, ya), "x_eval_raw": xe, "y_eval_raw": ye, "z_eval": ze,
            "A_shared": None, "delta_x": delta_x, "delta_y": delta_y,
            "delta_private": delta_priv, "A_priv_x": None, "A_priv_y": None}


# ---------------------------------------------------------------------------
# Preprocessing and operator estimation
# ---------------------------------------------------------------------------
def fit_direct_operator(U_std: np.ndarray, h: int, rho: float = RHO) -> np.ndarray:
    """Fit A: x_{t+h} ~ A x_t on standardized unpaired trajectories."""
    h = int(h); L = U_std.shape[2]
    prev = U_std[:, :-h, :].reshape(-1, L)
    nxt = U_std[:, h:, :].reshape(-1, L)
    N = prev.shape[0]
    B = np.linalg.solve(prev.T @ prev + (N * rho) * np.eye(L), prev.T @ nxt)
    return B.T


def population_operator_STD(base: dict, modality: int, h: int,
                            mu: np.ndarray, scale: np.ndarray) -> np.ndarray:
    L = base["L"]; ds = base["shared_dim"]; sigma = base["noise_sd"]
    Ox = base["O_x"] if modality == 0 else base["O_y"]
    if base["cfg"]["kind"] == "block":
        B = np.linalg.matrix_power(base["A_shared"], int(h))
    else:
        cs = base["cfg"]
        if cs.get("temporal_transform") == "within_trajectory":
            B = np.zeros((L, L), dtype=np.float64)
        else:
            if modality == 0:
                d = base["delta_x"]
            else:
                d = base["delta_y"]
            if len(d) == L:
                B = np.diag(lambda_h(d, int(h)))
            else:
                # private block not expected with this branch; rebuild block diag
                B = np.diag(lambda_h(d, int(h)))
    D = np.diag(1.0 / scale)
    Dinv = np.diag(scale)
    return (1.0 / (1.0 + sigma ** 2)) * (D @ Ox @ B @ Ox.T @ Dinv)


def lag_covariance(U_std: np.ndarray, h: int) -> np.ndarray:
    L = U_std.shape[2]
    prev = U_std[:, :-h, :].reshape(-1, L)
    nxt = U_std[:, h:, :].reshape(-1, L)
    return (nxt.T @ prev) / float(prev.shape[0])


def joint_diagonalize_jacobi(mats: List[np.ndarray], max_sweeps: int = 100,
                             tol: float = 1e-12) -> Tuple[np.ndarray, int, float]:
    """Deterministic Jacobi joint diagonalization of symmetric matrices.

    Stop after a full sweep when relative off-diagonal change < tol or
    max |sin(4*theta_applied)| < tol (protocol-literal criterion).
    """
    n = mats[0].shape[0]
    V = np.eye(n, dtype=np.float64)
    Bs = [np.array(M, dtype=np.float64, copy=True) for M in mats]

    def off_norm(Blist):
        off = 0.0
        for M in Blist:
            off += float(np.sum((M - np.diag(np.diag(M))) ** 2))
        return math.sqrt(off)

    prev_off = off_norm(Bs)
    sweeps = 0
    rel_change = 0.0
    max_sin4 = 0.0
    for sw in range(int(max_sweeps)):
        sweeps = sw + 1
        max_sin4 = 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                us = []; ws = []
                for M in Bs:
                    b = M[p, q]; w = 0.5 * (M[q, q] - M[p, p])
                    us.append(b); ws.append(w)
                u = np.asarray(us); w = np.asarray(ws)
                A = float(np.sum(u * u - w * w))
                Bc = float(2.0 * np.sum(u * w))
                # minimize sum_h (u_h cos(2theta)+w_h sin(2theta))^2
                phi = 0.5 * (math.atan2(Bc, A) + math.pi)  # phi=2theta
                theta = 0.5 * phi
                cand = [theta + k * math.pi / 2 for k in range(-2, 3)]
                theta = min(cand, key=lambda t: abs(t))
                max_sin4 = max(max_sin4, abs(math.sin(4.0 * theta)))
                c = math.cos(theta); s = math.sin(theta)
                if abs(s) < 1e-15 and abs(c - 1.0) < 1e-15:
                    continue
                for M in Bs:
                    # B <- R^T B R with R = [[c,-s],[s,c]]
                    cp = M[:, p].copy(); cq = M[:, q].copy()
                    M[:, p] = c * cp + s * cq
                    M[:, q] = -s * cp + c * cq
                    rp = M[p, :].copy(); rq = M[q, :].copy()
                    M[p, :] = c * rp + s * rq
                    M[q, :] = -s * rp + c * rq
                Vp = V[:, p].copy(); Vq = V[:, q].copy()
                V[:, p] = c * Vp + s * Vq
                V[:, q] = -s * Vp + c * Vq
        new_off = off_norm(Bs)
        rel_change = abs(new_off - prev_off) / max(prev_off, 1e-30)
        prev_off = new_off
        if rel_change < tol or max_sin4 < tol:
            break
    return V, sweeps, float(rel_change)

def preprocess_system(base: dict) -> dict:
    L = base["L"]; ds = base["shared_dim"]; sigma = base["noise_sd"]
    rx = base["raw_x"]; ry = base["raw_y"]
    Fx = rx.reshape(-1, L); Fy = ry.reshape(-1, L)
    mu_x = Fx.mean(axis=0); sx = Fx.std(axis=0, ddof=0)
    mu_y = Fy.mean(axis=0); sy = Fy.std(axis=0, ddof=0)
    sx = np.maximum(sx, 1e-12); sy = np.maximum(sy, 1e-12)
    ux_std = (rx - mu_x[None, None, :]) / sx[None, None, :]
    uy_std = (ry - mu_y[None, None, :]) / sy[None, None, :]
    # feature means on standardized unpaired rows (for official Platonic centering)
    mx_feat = ux_std.reshape(-1, L).mean(axis=0)
    my_feat = uy_std.reshape(-1, L).mean(axis=0)
    # nested anchors first m rows of max32
    xa32, ya32 = base["anchors_raw32"]
    anchors_std = {}
    for m in [int(x) for x in base["cfg"]["m_values"]]:
        xm = (xa32[:m] - mu_x[None, :]) / sx[None, :]
        ym = (ya32[:m] - mu_y[None, :]) / sy[None, :]
        anchors_std[m] = (xm, ym)
    eval_x_std = (base["x_eval_raw"] - mu_x[None, :]) / sx[None, :]
    eval_y_std = (base["y_eval_raw"] - mu_y[None, :]) / sy[None, :]
    Z = base["z_eval"]
    Ox_s = base["O_x"][:, :ds]; Oy_s = base["O_y"][:, :ds]
    x_sig_std = (Z @ Ox_s.T - mu_x[None, :]) / sx[None, :]
    y_sig_std = (Z @ Oy_s.T - mu_y[None, :]) / sy[None, :]
    # direct standard operators for all horizons and powered one-step
    ops_G_x = {h: fit_direct_operator(ux_std, h) for h in HORIZONS}
    ops_G_y = {h: fit_direct_operator(uy_std, h) for h in HORIZONS}
    A1x = ops_G_x[1]; A1y = ops_G_y[1]
    ops_E_x = {h: np.linalg.matrix_power(A1x, h) for h in HORIZONS}
    ops_E_y = {h: np.linalg.matrix_power(A1y, h) for h in HORIZONS}
    # H temporally shuffled direct operators (own stream 8120)
    hx = shuffle_trajectories(rx, [8120, base["seed"], base["draw"], 0])
    hy = shuffle_trajectories(ry, [8120, base["seed"], base["draw"], 1])
    hx_std = (hx - mu_x[None, None, :]) / sx[None, None, :]
    hy_std = (hy - mu_y[None, None, :]) / sy[None, None, :]
    ops_H_x = {h: fit_direct_operator(hx_std, h) for h in HORIZONS}
    ops_H_y = {h: fit_direct_operator(hy_std, h) for h in HORIZONS}
    # I random orthogonal conjugations per modality/horizon
    ops_I_x = {}; ops_I_y = {}
    for hi, h in enumerate(HORIZONS):
        Qx = make_orthogonal(L, [8130, base["seed"], base["draw"], 0, hi])
        Qy = make_orthogonal(L, [8130, base["seed"], base["draw"], 1, hi])
        ops_I_x[h] = Qx @ ops_G_x[h] @ Qx.T
        ops_I_y[h] = Qy @ ops_G_y[h] @ Qy.T
    # J population direct operators
    ops_J_x = {h: population_operator_STD(base, 0, h, mu_x, sx) for h in HORIZONS}
    ops_J_y = {h: population_operator_STD(base, 1, h, mu_y, sy) for h in HORIZONS}
    # operator estimation errors vs population for E powered, G direct, H shuffled, I random
    est_err = {}
    for family, ox, oy in (("G_direct", ops_G_x, ops_G_y), ("E_powered", ops_E_x, ops_E_y),
                           ("H_shuffled_direct", ops_H_x, ops_H_y), ("I_random_conjugated", ops_I_x, ops_I_y)):
        for h in HORIZONS:
            for mod, ops, pops in (("x", ox, ops_J_x), ("y", oy, ops_J_y)):
                D = ops[h] - pops[h]
                ab = float(np.linalg.norm(D, "fro"))
                rf = float(np.linalg.norm(pops[h], "fro"))
                est_err[f"{family}_{mod}_h{h}_abs"] = ab
                est_err[f"{family}_{mod}_h{h}_rel"] = float(ab / rf) if rf > 1e-12 else None
    return {
        **base,
        "mu_x": mu_x, "sx": sx, "mu_y": mu_y, "sy": sy,
        "feature_mean_x_std": mx_feat, "feature_mean_y_std": my_feat,
        "unpaired_std_x": ux_std, "unpaired_std_y": uy_std,
        "anchors_std": anchors_std,
        "eval_x_std": eval_x_std, "eval_y_std": eval_y_std,
        "x_sig_std": x_sig_std, "y_sig_std": y_sig_std,
        "ops_G_x": ops_G_x, "ops_G_y": ops_G_y,
        "ops_E_x": ops_E_x, "ops_E_y": ops_E_y,
        "ops_D_x": {1: ops_G_x[1]}, "ops_D_y": {1: ops_G_y[1]},
        "ops_F_x": {2: ops_G_x[2]}, "ops_F_y": {2: ops_G_y[2]},
        "ops_H_x": ops_H_x, "ops_H_y": ops_H_y,
        "ops_I_x": ops_I_x, "ops_I_y": ops_I_y,
        "ops_J_x": ops_J_x, "ops_J_y": ops_J_y,
        "ops_pop_x": ops_J_x, "ops_pop_y": ops_J_y,
        "operator_estimation_errors": est_err,
    }


# ---------------------------------------------------------------------------
# Metrics / memory accounting
# ---------------------------------------------------------------------------
def method_peak_working_bytes(arm: str, L: int, m: int, n_ops: int) -> int:
    L2 = L * L; L4 = L2 * L2
    base_anchor = 2 * L * m * 8
    if arm in ("A", "B"):
        return int(base_anchor + 4 * L2 * 8)
    if arm == "C":
        return int(base_anchor + 5 * L2 * 8)
    if arm in ("D", "E", "F", "G", "H", "I", "J") or arm.startswith("DSA_") or arm == "delay_block":
        extra = 4 * L2 * 8 if (arm.startswith("DSA_") or arm == "delay_block") else 0
        return int(base_anchor + (2 * n_ops + 1) * L2 * 8 + 2 * L4 * 8 + 3 * L2 * 8 + extra)
    if arm == "K":
        return int(base_anchor + 5 * L2 * 8)
    if arm == "L":
        return int(base_anchor + (4 * len(HORIZONS) + 10) * L2 * 8)
    raise ValueError(arm)


def compute_metrics(W: np.ndarray, b: Optional[np.ndarray], sys: dict,
                    Xa: np.ndarray, Ya: np.ndarray,
                    ops_arm_x: Optional[Dict[int, np.ndarray]],
                    ops_arm_y: Optional[Dict[int, np.ndarray]],
                    arm_horizons: Optional[List[int]],
                    K0: Optional[np.ndarray],
                    arm: str, n_ops: int = 0) -> dict:
    L = sys["L"]; m = Xa.shape[0]
    if b is None:
        b = np.zeros(L, dtype=np.float64)
    t0 = time.perf_counter()
    M = sys["eval_x_std"] @ W.T + b[None, :]
    Yn = sys["eval_y_std"]
    Mn = M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)
    Ynorm = Yn / np.maximum(np.linalg.norm(Yn, axis=1, keepdims=True), 1e-12)
    S = Mn @ Ynorm.T
    dg = np.diag(S)
    ranks = 1 + np.count_nonzero(S > dg[:, None], axis=1)
    recall1 = float(np.mean(ranks == 1)); recall5 = float(np.mean(ranks <= 5)); mrr = float(np.mean(1.0 / ranks))
    shared_err = float(np.linalg.norm(sys["x_sig_std"] @ W.T + b[None, :] - sys["y_sig_std"])
                       / (np.linalg.norm(sys["y_sig_std"]) + 1e-12))
    anchor_mse = float(np.sum((Xa @ W.T + b[None, :] - Ya) ** 2) / m)
    op_arm = None
    if ops_arm_x is not None and ops_arm_y is not None and arm_horizons:
        op_arm = sum(float(np.sum((ops_arm_y[h] @ W - W @ ops_arm_x[h]) ** 2))
                     for h in arm_horizons) / len(arm_horizons)
    op_pop = sum(float(np.sum((sys["ops_pop_y"][h] @ W - W @ sys["ops_pop_x"][h]) ** 2))
                 for h in HORIZONS) / len(HORIZONS)
    if K0 is not None:
        diag = P1.identification_diagnostics(K0)
    else:
        diag = {"identification_rank": None, "identification_nullity": None,
                "smallest_singular_value": None, "condition_number": None, "is_singular": None}
    wall = time.perf_counter() - t0
    return {
        "recall_at_1": recall1, "recall_at_5": recall5, "mrr": mrr,
        "shared_reconstruction_error": shared_err,
        "anchor_residual_mse": anchor_mse,
        "operator_commutator_residual_arm": op_arm,
        "operator_commutator_residual_population": float(op_pop),
        "identification_rank": diag["identification_rank"],
        "identification_nullity": diag["identification_nullity"],
        "smallest_singular_value": diag["smallest_singular_value"],
        "condition_number": diag["condition_number"],
        "is_singular": diag["is_singular"],
        "metrics_time_seconds": float(wall),
        "wall_time_seconds": float(wall),
        "method_peak_working_bytes": int(method_peak_working_bytes(arm, L, m, n_ops)),
        "spectral_min_gap": None, "spectral_tie": None,
        "sobi_assignment_cost": None, "sobi_jacobi_sweeps": None, "sobi_orthogonality_error": None,
    }


def K0_linear(X_cols, ops_x, ops_y, horizons, lam=1.0):
    L = X_cols.shape[0]
    K = P1.build_anchor_normal_matrix(X_cols, L)
    if ops_x is not None and ops_y is not None and horizons:
        K = K + P1.build_operator_normal_matrix(X_cols, L, ops_x, ops_y, horizons, lam)
    return K


def fit_spectral_alignment(sys: dict, Xa: np.ndarray, Ya: np.ndarray):
    L = sys["L"]
    def spec(A, X, Y):
        S = 0.5 * (A + A.T)
        vals, vecs = np.linalg.eigh(S)
        order = np.argsort(vals, kind="stable")
        vals = vals[order]; vecs = vecs[:, order]
        maxv = float(np.max(np.abs(vals))) if vals.size else 0.0
        tol = 1e-10 * max(1.0, maxv)
        gaps = np.diff(vals)
        min_gap = float(np.min(gaps)) if gaps.size else 0.0
        tie = bool(min_gap <= tol)
        return vals, vecs, min_gap, tie
    vx, Ux, gap_x, tie_x = spec(sys["ops_G_x"][2], Xa, Ya)
    vy, Uy, gap_y, tie_y = spec(sys["ops_G_y"][2], Xa, Ya)
    px = Ux.T @ Xa.T
    py = Uy.T @ Ya.T
    signs = np.where(np.sum(px * py, axis=1) >= 0.0, 1.0, -1.0)
    W = Uy @ np.diag(signs) @ Ux.T
    return W, None, {"spectral_min_gap": float(min(gap_x, gap_y)),
                     "spectral_tie": bool(tie_x or tie_y)}


def fit_sobi_alignment(sys: dict, Xa: np.ndarray, Ya: np.ndarray):
    L = sys["L"]
    def preprocessing(ux_std):
        rows = ux_std.reshape(-1, L)
        rows = rows - rows.mean(axis=0, keepdims=True)
        N = rows.shape[0]
        C0 = (rows.T @ rows) / float(N)
        vals, vecs = np.linalg.eigh(0.5 * (C0 + C0.T))
        vals = np.maximum(vals, 1e-12)
        Pwh = vecs @ np.diag(1.0 / np.sqrt(vals)) @ vecs.T
        Bs = []
        for h in HORIZONS:
            prev = ux_std[:, :-h, :].reshape(-1, L)
            nxt = ux_std[:, h:, :].reshape(-1, L)
            prev = prev - prev.mean(axis=0, keepdims=True)
            nxt = nxt - nxt.mean(axis=0, keepdims=True)
            Rh = (nxt.T @ prev) / float(prev.shape[0])
            Sh = 0.5 * (Rh + Rh.T)
            Bs.append(Pwh @ Sh @ Pwh)
        V, sweeps, rel = joint_diagonalize_jacobi(Bs)
        diag_sigs = np.stack([np.diag(V.T @ Bh @ V) for Bh in Bs], axis=0)  # |H| x L
        return V, diag_sigs, sweeps, rel
    Vx, Sx, swx, relx = preprocessing(sys["unpaired_std_x"])
    Vy, Sy, swy, rely = preprocessing(sys["unpaired_std_y"])
    # cost[i,j] = sum_h (Sx[h,i]-Sy[h,j])^2
    cost = np.sum((Sx[:, :, None] - Sy[:, None, :]) ** 2, axis=0)
    ri, ci = linear_sum_assignment(cost)
    assign = {int(i): int(j) for i, j in zip(ri, ci)}
    Vy_m = np.column_stack([Vy[:, assign[i]] for i in range(L)])
    px = Vx.T @ Xa.T
    py = Vy_m.T @ Ya.T
    signs = np.where(np.sum(px * py, axis=1) >= 0.0, 1.0, -1.0)
    W = Vy_m @ np.diag(signs) @ Vx.T
    total_cost = float(np.sum([cost[i, assign[i]] for i in range(L)]))
    orth_err = float(max(np.max(np.abs(Vx.T @ Vx - np.eye(L))),
                         np.max(np.abs(Vy.T @ Vy - np.eye(L)))))
    return W, None, {"sobi_assignment_cost": total_cost,
                     "sobi_jacobi_sweeps": int(max(swx, swy)),
                     "sobi_orthogonality_error": orth_err,
                     "sobi_matched_assignment": [assign[i] for i in range(L)]}


# ---------------------------------------------------------------------------
# Methods A-L
# ---------------------------------------------------------------------------
def _finalize_arm_timing(md: dict, t_start: float) -> dict:
    total = time.perf_counter() - t_start
    md["wall_time_seconds"] = float(total)
    return md


def fit_all_methods_for_m(sys: dict, m: int) -> Dict[str, dict]:
    L = sys["L"]; Xa, Ya = sys["anchors_std"][int(m)]
    Xc = Xa.T; Yc = Ya.T
    out = {}
    # A official Platonic ridge g=.001
    ta = time.perf_counter()
    W, b, Xcc = P1.fit_platonic_ridge(Xa, Ya, sys["feature_mean_x_std"], sys["feature_mean_y_std"], 1e-3)
    K0 = P1.build_anchor_normal_matrix(Xcc.T, L)
    md = _finalize_arm_timing(compute_metrics(W, b, sys, Xa, Ya, None, None, None, K0, "A", 0), ta)
    out["A"] = {"W": W, "b": b, "metrics": md}
    # B matched-preprocessing ridge gamma=.001
    ta = time.perf_counter()
    W, _, _, _ = P1.solve_alignment(Xc, Yc, None, None, None, 0.0, GAMMA)
    K0 = K0_linear(Xc, None, None, None, 0.0)
    md = _finalize_arm_timing(compute_metrics(W, None, sys, Xa, Ya, None, None, None, K0, "B", 0), ta)
    out["B"] = {"W": W, "b": None, "metrics": md}
    # C deterministic Procrustes
    ta = time.perf_counter()
    W = P1.fit_procrustes(Xa, Ya)
    K0 = K0_linear(Xc, None, None, None, 0.0)
    md = _finalize_arm_timing(compute_metrics(W, None, sys, Xa, Ya, None, None, None, K0, "C", 0), ta)
    out["C"] = {"W": W, "b": None, "metrics": md}
    # Linear commutator methods D-J
    specs = {
        "D": (sys["ops_D_x"], sys["ops_D_y"], [1], 1.0, GAMMA),
        "E": (sys["ops_E_x"], sys["ops_E_y"], HORIZONS, 1.0, GAMMA),
        "F": (sys["ops_F_x"], sys["ops_F_y"], [2], 1.0, GAMMA),
        "G": (sys["ops_G_x"], sys["ops_G_y"], HORIZONS, 1.0, GAMMA),
        "H": (sys["ops_H_x"], sys["ops_H_y"], HORIZONS, 1.0, GAMMA),
        "I": (sys["ops_I_x"], sys["ops_I_y"], HORIZONS, 1.0, GAMMA),
        "J": (sys["ops_J_x"], sys["ops_J_y"], HORIZONS, 1.0, GAMMA),
    }
    for arm, (ox, oy, hs, lam, gam) in specs.items():
        ta = time.perf_counter()
        W, _, _, _ = P1.solve_alignment(Xc, Yc, ox, oy, hs, lam, gam)
        K0 = K0_linear(Xc, ox, oy, hs, lam)
        md = _finalize_arm_timing(compute_metrics(W, None, sys, Xa, Ya, ox, oy, hs, K0, arm, len(hs)), ta)
        out[arm] = {"W": W, "b": None, "metrics": md}
    # K spectral alignment
    ta = time.perf_counter()
    W, b, aux = fit_spectral_alignment(sys, Xa, Ya)
    K0 = K0_linear(Xc, sys["ops_G_x"], sys["ops_G_y"], [2], 1.0)
    md = _finalize_arm_timing(compute_metrics(W, b, sys, Xa, Ya, sys["ops_G_x"], sys["ops_G_y"], [2], K0, "K", 1), ta)
    md.update({k: aux[k] for k in ("spectral_min_gap", "spectral_tie")})
    out["K"] = {"W": W, "b": None, "metrics": md}
    # L SOBI-style
    ta = time.perf_counter()
    W, b, aux = fit_sobi_alignment(sys, Xa, Ya)
    K0 = K0_linear(Xc, sys["ops_G_x"], sys["ops_G_y"], HORIZONS, 1.0)
    md = _finalize_arm_timing(compute_metrics(W, b, sys, Xa, Ya, sys["ops_G_x"], sys["ops_G_y"], HORIZONS, K0, "L", len(HORIZONS)), ta)
    md.update({"sobi_assignment_cost": aux["sobi_assignment_cost"],
               "sobi_jacobi_sweeps": aux["sobi_jacobi_sweeps"],
               "sobi_orthogonality_error": aux["sobi_orthogonality_error"],
               "sobi_matched_assignment": aux["sobi_matched_assignment"]})
    out["L"] = {"W": W, "b": None, "metrics": md}
    return out


# ---------------------------------------------------------------------------
# Anchor-constrained orthogonal DSA-style optimization (analytic gradient)
# ---------------------------------------------------------------------------
def _cayley_forward(Pmat: np.ndarray):
    L = Pmat.shape[0]
    K = Pmat - Pmat.T
    A = np.eye(L) + K
    C = np.linalg.solve(A, np.eye(L) - K)
    return C, A, K


def _orth_loss_and_grad_Q(Q, X, Y, ops_x, ops_y, hs, lam):
    m = X.shape[1]
    la = Q @ X - Y
    loss = float(np.sum(la * la) / m)
    GQ = (2.0 / m) * (la @ X.T)
    if ops_x is not None and ops_y is not None and hs:
        for h in hs:
            Ax = ops_x[h]; Ay = ops_y[h]
            D = Ay @ Q - Q @ Ax
            loss += float(lam * np.sum(D * D) / len(hs))
            GQ += (2.0 * lam / len(hs)) * (Ay.T @ D - D @ Ax.T)
    return loss, GQ


def _grad_Pmat(Pmat, Q, A, Bbase, GQ):
    # dQ = -2 Bbase A^{-1} dK A^{-1}; dK=dP-dP^T
    L = Pmat.shape[0]
    Ainv = np.linalg.inv(A)
    R = Ainv @ GQ.T @ Bbase @ Ainv
    S = -2.0 * R.T
    Gp = S - S.T
    return Gp


def fit_dsa_orthogonal(X_cols: np.ndarray, Y_cols: np.ndarray,
                       ops_x: Dict[int, np.ndarray], ops_y: Dict[int, np.ndarray],
                       horizons: List[int], lam: float, det_sign: int,
                       init_idx: int, init_key: List[int],
                       max_iters: int = 1000, lr: float = 0.01) -> dict:
    """Adam lr .01 up to max_iters with analytic gradient, det +/-1 base."""
    L = X_cols.shape[0]
    Bbase = np.eye(L, dtype=np.float64)
    if int(det_sign) < 0:
        Bbase[0, 0] = -1.0
    if int(init_idx) == 0:
        Pmat = np.zeros((L, L), dtype=np.float64)
    else:
        rng = rng_for(init_key)
        Pmat = rng.standard_normal((L, L)) * 0.1
    m_adam = np.zeros_like(Pmat); v_adam = np.zeros_like(Pmat)
    beta1 = 0.9; beta2 = 0.999; eps_adam = 1e-8
    losses = []; gradnorms = []
    steps = 0; stopped_reason = "max_iters"
    t0 = time.perf_counter()
    for k in range(int(max_iters)):
        C, A, K = _cayley_forward(Pmat)
        Q = Bbase @ C
        loss, GQ = _orth_loss_and_grad_Q(Q, X_cols, Y_cols, ops_x, ops_y, horizons, lam)
        Gp = _grad_Pmat(Pmat, Q, A, Bbase, GQ)
        gnorm = float(np.max(np.abs(Gp)))
        losses.append(loss); gradnorms.append(gnorm)
        stop = False
        if gnorm <= 1e-8:
            stop = True; stopped_reason = "grad_le_1e-8"
        elif len(losses) > 10:
            prev = losses[-11]; curr = losses[-1]
            if (prev - curr) / max(abs(prev), 1e-12) <= 1e-10:
                stop = True; stopped_reason = "rel_loss_window10"
        if stop:
            steps = k; break
        # Adam update
        m_adam = beta1 * m_adam + (1.0 - beta1) * Gp
        v_adam = beta2 * v_adam + (1.0 - beta2) * (Gp * Gp)
        t = k + 1
        mhat = m_adam / (1.0 - beta1 ** t)
        vhat = v_adam / (1.0 - beta2 ** t)
        Pmat = Pmat - lr * mhat / (np.sqrt(vhat) + eps_adam)
        steps = k + 1
    # final state
    C, A, K = _cayley_forward(Pmat)
    Q = Bbase @ C
    final_loss, GQ = _orth_loss_and_grad_Q(Q, X_cols, Y_cols, ops_x, ops_y, horizons, lam)
    Gp = _grad_Pmat(Pmat, Q, A, Bbase, GQ)
    final_grad = float(np.max(np.abs(Gp)))
    orth_err = float(np.max(np.abs(Q.T @ Q - np.eye(L))))
    det = float(np.linalg.det(Q))
    wall = time.perf_counter() - t0
    return {
        "Q": Q, "det": det, "init_det": float(np.linalg.det(Bbase)),
        "det_sign": int(det_sign), "init_idx": int(init_idx), "steps": int(steps),
        "initial_loss": float(losses[0]), "final_loss": float(final_loss),
        "min_loss": float(min(losses + [final_loss])), "final_grad_inf": float(final_grad),
        "orthogonality_error": float(orth_err), "stopped_reason": stopped_reason,
        "wall_time_seconds": float(wall),
    }


def fit_dsa_multistart(X_cols, Y_cols, ops_x, ops_y, horizons, lam,
                       seed: int, draw: int, condition_id: int, m: int,
                       objective_tag: int) -> dict:
    restarts = []
    for det_sign in (1, -1):
        det_branch = 0 if det_sign > 0 else 1
        for init_idx in (0, 1, 2):
            init_key = [8310, seed, draw, condition_id, int(m), int(objective_tag), det_branch, init_idx]
            r = fit_dsa_orthogonal(X_cols, Y_cols, ops_x, ops_y, horizons, lam,
                                   det_sign, init_idx, init_key)
            restarts.append(r)
    # lowest training objective only; stable tie order +1 then init order
    best = restarts[0]
    for r in restarts[1:]:
        if r["final_loss"] < best["final_loss"]:
            best = r
    summary = {
        "selected": best,
        "restarts": [{k: v for k, v in r.items() if k != "Q"} for r in restarts],
        "det_plus_explored": sum(1 for r in restarts if r["det_sign"] > 0),
        "det_minus_explored": sum(1 for r in restarts if r["det_sign"] < 0),
        "selected_det_positive": bool(best["det"] > 0),
        "selected_det_value": float(best["det"]),
        "selected_steps": int(best["steps"]),
        "selected_final_grad_inf": float(best["final_grad_inf"]),
        "selected_final_loss": float(best["final_loss"]),
        "selected_orthogonality_error": float(best["orthogonality_error"]),
        "selected_init_idx": int(best["init_idx"]),
        "total_wall_time_seconds": float(sum(r["wall_time_seconds"] for r in restarts)),
    }
    return summary


def fit_delay_block_operators(sys: dict) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    L = sys["L"]
    def fit_one(ux_std):
        prev = np.concatenate([ux_std[:, 1:-1, :], ux_std[:, :-2, :]], axis=2).reshape(-1, 2 * L)
        nxt = np.concatenate([ux_std[:, 2:, :], ux_std[:, 1:-1, :]], axis=2).reshape(-1, 2 * L)
        N = prev.shape[0]
        B = np.linalg.solve(prev.T @ prev + (N * RHO) * np.eye(2 * L), prev.T @ nxt)
        D = B.T
        dx = {}; dy = {}
        for h in HORIZONS:
            Mh = np.linalg.matrix_power(D, h)
            dx[h] = Mh[:L, :L]
        return dx
    ox = fit_one(sys["unpaired_std_x"])
    oy = fit_one(sys["unpaired_std_y"])
    return ox, oy


def run_dsa_controls(sys: dict, m: int) -> Dict[str, dict]:
    L = sys["L"]; Xa, Ya = sys["anchors_std"][int(m)]
    Xc = Xa.T; Yc = Ya.T
    out = {}
    specs = [
        ("powered", 1, sys["ops_E_x"], sys["ops_E_y"]),
        ("direct", 2, sys["ops_G_x"], sys["ops_G_y"]),
    ]
    for tag, tag_id, ox, oy in specs:
        res = fit_dsa_multistart(Xc, Yc, ox, oy, HORIZONS, 1.0,
                                 sys["seed"], sys["draw"], sys["cid"], int(m), tag_id)
        W = res["selected"]["Q"]
        K0 = K0_linear(Xc, ox, oy, HORIZONS, 1.0)
        md = compute_metrics(W, None, sys, Xa, Ya, ox, oy, HORIZONS, K0,
                             "DSA_" + tag, len(HORIZONS))
        res_out = {k: v for k, v in res.items() if k != "selected"}
        sel = {k: v for k, v in res["selected"].items() if k != "Q"}
        res_out["selected"] = sel
        out[tag] = {"metrics": md, "convergence": res_out}
    # lag-2 delay-block adaptation uses same orthogonal anchor-constrained control
    odx, ody = fit_delay_block_operators(sys)
    resd = fit_dsa_multistart(Xc, Yc, odx, ody, HORIZONS, 1.0,
                              sys["seed"], sys["draw"], sys["cid"], int(m), 3)
    Wd = resd["selected"]["Q"]
    K0d = K0_linear(Xc, odx, ody, HORIZONS, 1.0)
    mdd = compute_metrics(Wd, None, sys, Xa, Ya, odx, ody, HORIZONS, K0d,
                          "delay_block", len(HORIZONS))
    resd_out = {k: v for k, v in resd.items() if k != "selected"}
    seld = {k: v for k, v in resd["selected"].items() if k != "Q"}
    resd_out["selected"] = seld
    out["delay_block"] = {"metrics": mdd, "convergence": resd_out}
    return out


def run_lambda_grid(sys: dict, m: int) -> Dict[str, Dict[str, dict]]:
    Xc = sys["anchors_std"][int(m)][0].T
    Yc = sys["anchors_std"][int(m)][1].T
    Xa, Ya = sys["anchors_std"][int(m)]
    ops = {
        "D": (sys["ops_D_x"], sys["ops_D_y"], [1]),
        "E": (sys["ops_E_x"], sys["ops_E_y"], HORIZONS),
        "G": (sys["ops_G_x"], sys["ops_G_y"], HORIZONS),
    }
    out = {}
    for arm, (ox, oy, hs) in ops.items():
        out[arm] = {}
        for lam in LAMBDA_VALUES:
            W, _, _, _ = P1.solve_alignment(Xc, Yc, ox, oy, hs, lam, GAMMA)
            K0 = K0_linear(Xc, ox, oy, hs, lam)
            md = compute_metrics(W, None, sys, Xa, Ya, ox, oy, hs, K0, arm, len(hs))
            out[arm][f"{lam:g}"] = md
    return out
