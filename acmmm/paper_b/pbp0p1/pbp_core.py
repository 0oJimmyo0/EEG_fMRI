#!/usr/bin/env python3
"""PB-P0/PB-P1 production core: math solver, synthetic generator, methods, metrics.

Source-driven notes:
- NumPy linear algebra / SVD / Cholesky / QR docs: https://numpy.org/doc/stable/reference/routines.linalg.html
- NumPy random PCG64/SeedSequence/Generator: https://numpy.org/doc/stable/reference/random/generator.html
- PyTorch autograd / Adam / linalg.solve: https://pytorch.org/docs/stable/autograd.html ,
  https://pytorch.org/docs/stable/generated/torch.optim.Adam.html ,
  https://pytorch.org/docs/stable/generated/torch.linalg.solve.html
- Official reference pins and adaptations are documented in
  acmmm/paper_b/pbp0p1/CMJ_PBP0P1_SOURCE_CORRESPONDENCE_MATRIX.md and the frozen protocol.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import hashlib
import json
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROTOCOL_PATH = os.path.join(HERE, "CMJ_PBP0P1_PROTOCOL_FROZEN.json")
PROTOCOL_SHA256 = "2659684b5d568ce8502bcb1e3a974bdc1e3eb499f20a73406c96fcaa4ce069d3"
PRIVATE_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbp0p1"
SEEDS = [42, 1027, 3407, 67, 666]
DRAWS_PER_SEED = 20
HORIZONS = [1, 2, 4, 8]
OPERATOR_RHO = 1e-3
NOISE_SD = 0.1
EVAL_N = 2048
TRAJ_STEPS = 128
PRIMARY_DIM = 16
PRIMARY_TRAJ = 128
TOL_ATOL = 1e-8
TOL_RTOL = 1e-6
GRAD_REL_MAX = 1e-5


def verify_protocol() -> str:
    if not os.path.isfile(PROTOCOL_PATH):
        raise FileNotFoundError("PB-P0/P1 frozen protocol missing")
    h = hashlib.sha256(open(PROTOCOL_PATH, "rb").read()).hexdigest()
    if h != PROTOCOL_SHA256:
        raise RuntimeError(f"PB-P0/P1 protocol hash mismatch {h}")
    d = json.load(open(PROTOCOL_PATH, encoding="utf-8"))
    if d.get("status") != "FROZEN_BEFORE_SCORING":
        raise RuntimeError("PB-P0/P1 protocol not frozen")
    return h


def save_json_atomic(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# PB-P0 mathematical core
# ---------------------------------------------------------------------------
def alignment_terms(W: np.ndarray, X_cols: np.ndarray, Y_cols: np.ndarray,
                     ops_x: Optional[Dict[int, np.ndarray]],
                     ops_y: Optional[Dict[int, np.ndarray]],
                     horizons: Optional[List[int]],
                     lam: float, gamma: float) -> dict:
    """Compute objective terms for W in R^{dy x dx}, X dx x m, Y dy x m."""
    W = np.asarray(W, dtype=np.float64)
    X = np.asarray(X_cols, dtype=np.float64)
    Y = np.asarray(Y_cols, dtype=np.float64)
    m = X.shape[1]
    anchor = float(np.sum((W @ X - Y) ** 2) / m)
    if ops_x is not None and ops_y is not None and horizons:
        op_sum = 0.0
        for h in horizons:
            Ax = np.asarray(ops_x[h], dtype=np.float64)
            Ay = np.asarray(ops_y[h], dtype=np.float64)
            op_sum += float(np.sum((Ay @ W - W @ Ax) ** 2))
        operator = op_sum / len(horizons)
    else:
        operator = 0.0
    ridge = float(np.sum(W ** 2))
    total = anchor + lam * operator + gamma * ridge
    return {"anchor": anchor, "operator": operator, "ridge": ridge, "total": float(total)}


def build_operator_normal_matrix(X_cols: np.ndarray, dy: int,
                                 ops_x: Optional[Dict[int, np.ndarray]],
                                 ops_y: Optional[Dict[int, np.ndarray]],
                                 horizons: Optional[List[int]], lam: float) -> np.ndarray:
    """Return K_op sum contribution (without anchor/gamma) in vec_F convention."""
    X = np.asarray(X_cols, dtype=np.float64)
    dx = X.shape[0]
    K = np.zeros((dx * dy, dx * dy), dtype=np.float64)
    if ops_x is not None and ops_y is not None and horizons:
        I_dx = np.eye(dx); I_dy = np.eye(dy)
        for h in horizons:
            Ax = np.asarray(ops_x[h], dtype=np.float64)
            Ay = np.asarray(ops_y[h], dtype=np.float64)
            K += np.kron(I_dx, Ay.T @ Ay)
            K += np.kron(Ax @ Ax.T, I_dy)
            K -= np.kron(Ax.T, Ay.T)
            K -= np.kron(Ax, Ay)
        K *= (lam / len(horizons))
    return K


def build_anchor_normal_matrix(X_cols: np.ndarray, dy: int) -> np.ndarray:
    X = np.asarray(X_cols, dtype=np.float64)
    m = X.shape[1]
    return np.kron((X @ X.T) / m, np.eye(dy))


def build_normal_system(X_cols: np.ndarray, Y_cols: np.ndarray,
                        ops_x: Optional[Dict[int, np.ndarray]] = None,
                        ops_y: Optional[Dict[int, np.ndarray]] = None,
                        horizons: Optional[List[int]] = None,
                        lam: float = 0.0, gamma: float = 0.0):
    X = np.asarray(X_cols, dtype=np.float64); Y = np.asarray(Y_cols, dtype=np.float64)
    dx, m = X.shape; dy = Y.shape[0]
    Ka = build_anchor_normal_matrix(X, dy)
    Ko = build_operator_normal_matrix(X, dy, ops_x, ops_y, horizons, lam)
    K0 = Ka + Ko
    K = K0 + gamma * np.eye(dx * dy)
    b = (1.0 / m) * (Y @ X.T).reshape(-1, order="F")
    return K, b, K0


def solve_alignment(X_cols: np.ndarray, Y_cols: np.ndarray,
                    ops_x: Optional[Dict[int, np.ndarray]] = None,
                    ops_y: Optional[Dict[int, np.ndarray]] = None,
                    horizons: Optional[List[int]] = None,
                    lam: float = 0.0, gamma: float = 0.0):
    K, b, K0 = build_normal_system(X_cols, Y_cols, ops_x, ops_y, horizons, lam, gamma)
    dx = X_cols.shape[0]; dy = Y_cols.shape[0]
    w_vec = np.linalg.solve(K, b)
    W = w_vec.reshape((dy, dx), order="F")
    return W, K, K0, b


def objective_gradient(W: np.ndarray, X_cols: np.ndarray, Y_cols: np.ndarray,
                       ops_x: Optional[Dict[int, np.ndarray]],
                       ops_y: Optional[Dict[int, np.ndarray]],
                       horizons: Optional[List[int]], lam: float, gamma: float) -> np.ndarray:
    W = np.asarray(W, dtype=np.float64); X = np.asarray(X_cols, dtype=np.float64)
    Y = np.asarray(Y_cols, dtype=np.float64); m = X.shape[1]
    g = (2.0 / m) * (W @ X - Y) @ X.T
    if ops_x is not None and ops_y is not None and horizons:
        acc = np.zeros_like(W)
        for h in horizons:
            Ax = np.asarray(ops_x[h], dtype=np.float64); Ay = np.asarray(ops_y[h], dtype=np.float64)
            diff = Ay @ W - W @ Ax
            acc += Ay.T @ diff - diff @ Ax.T
        g += (2.0 * lam / len(horizons)) * acc
    g += 2.0 * gamma * W
    return g


def identification_diagnostics(K0: np.ndarray) -> dict:
    K0 = np.asarray(K0, dtype=np.float64)
    n = K0.shape[0]
    s = np.linalg.svd(K0, compute_uv=False)
    smax = float(s[0]) if s.size else 0.0
    smin = float(s[-1]) if s.size else 0.0
    tol = float(max(K0.shape) * np.finfo(np.float64).eps * smax)
    rank = int(np.count_nonzero(s > tol)) if smax > 0 else 0
    nullity = int(n - rank)
    cond = float(smax / smin) if (nullity == 0 and smin > 0.0) else None
    return {"identification_rank": rank, "identification_nullity": nullity,
            "smallest_singular_value": smin, "condition_number": cond,
            "is_singular": bool(rank < n), "svd_tolerance": tol}


def vec_f(M: np.ndarray) -> np.ndarray:
    return np.asarray(M, dtype=np.float64).reshape(-1, order="F")


def vec_unf(v: np.ndarray, shape) -> np.ndarray:
    return np.asarray(v, dtype=np.float64).reshape(shape, order="F")


# ---------------------------------------------------------------------------
# PB-P1 deterministic synthetic generator
# ---------------------------------------------------------------------------
def rng_for(key: List[int]):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(x) for x in key])))


def block_dynamics(dim: int, key: List[int]) -> np.ndarray:
    if dim % 2 != 0:
        raise ValueError("dimension must be even")
    B = dim // 2
    angles = np.linspace(0.15, 1.35, B)
    radii = np.linspace(0.80, 0.95, B)
    perm = rng_for(key).permutation(B)
    A = np.zeros((dim, dim), dtype=np.float64)
    for j in range(B):
        th = float(angles[j]); r = float(radii[int(perm[j])])
        c, s = math.cos(th), math.sin(th)
        A[2 * j:2 * j + 2, 2 * j:2 * j + 2] = r * np.array([[c, -s], [s, c]])
    return A


def make_orthogonal(L: int, key: List[int]) -> np.ndarray:
    G = rng_for(key).standard_normal((L, L))
    Q, R = np.linalg.qr(G)
    signs = np.where(np.diag(R) < 0, -1.0, 1.0)
    return Q * signs[None, :]


def innovation_chol(A: np.ndarray) -> np.ndarray:
    Q = np.eye(A.shape[0]) - A @ A.T
    Q = 0.5 * (Q + Q.T)
    return np.linalg.cholesky(Q)


def generate_unpaired(condition: dict, modality: int, seed: int, draw: int,
                      A_shared: np.ndarray, A_priv: Optional[np.ndarray],
                      O: np.ndarray) -> np.ndarray:
    ds = int(condition["shared_dim"]); p = int(condition["private_dim"])
    L = ds + p; n_traj = int(condition["unpaired_trajectories"])
    T = TRAJ_STEPS; sigma = float(condition["noise_sd"])
    key = [7106 if modality == 0 else 7107, seed, draw]
    rng = rng_for(key)
    z = np.empty((n_traj, T, ds), dtype=np.float64)
    z[:, 0, :] = rng.standard_normal((n_traj, ds))
    Lq = innovation_chol(A_shared)
    for t in range(1, T):
        eps = rng.standard_normal((n_traj, ds)) @ Lq.T
        z[:, t, :] = z[:, t - 1, :] @ A_shared.T + eps
    if p > 0:
        u = np.empty((n_traj, T, p), dtype=np.float64)
        u[:, 0, :] = rng.standard_normal((n_traj, p))
        Lp = innovation_chol(A_priv)
        for t in range(1, T):
            eps = rng.standard_normal((n_traj, p)) @ Lp.T
            u[:, t, :] = u[:, t - 1, :] @ A_priv.T + eps
        v = np.concatenate([z, u], axis=2)
    else:
        v = z
    eta = rng.standard_normal((n_traj, T, L)) * sigma
    return v @ O.T + eta


def generate_paired(condition: dict, seed: int, draw: int, n: int, key_prefix: int,
                    O_x: np.ndarray, O_y: np.ndarray):
    ds = int(condition["shared_dim"]); p = int(condition["private_dim"])
    L = ds + p; sigma = float(condition["noise_sd"])
    rng = rng_for([key_prefix, seed, draw])
    z = rng.standard_normal((n, ds))
    if p > 0:
        ux = rng.standard_normal((n, p)); uy = rng.standard_normal((n, p))
        vx = np.concatenate([z, ux], axis=1); vy = np.concatenate([z, uy], axis=1)
    else:
        vx = z; vy = z
    eta_x = rng.standard_normal((n, L)) * sigma
    eta_y = rng.standard_normal((n, L)) * sigma
    x = vx @ O_x.T + eta_x
    y = vy @ O_y.T + eta_y
    return x, y, z


def make_base_system(condition_name: str, condition: dict, seed: int, draw: int) -> dict:
    ds = int(condition["shared_dim"]); p = int(condition["private_dim"])
    L = ds + p; sigma = float(condition["noise_sd"])
    dyn = condition["dynamics"]; tf = condition["temporal_transform"]
    if dyn == "isotropic_0.9I":
        A_shared = 0.9 * np.eye(ds)
        A_shared_x = A_shared_y = A_shared
        A_priv_x = A_priv_y = None
    elif dyn == "mismatched_independent_block":
        A_shared_x = block_dynamics(ds, [7121, seed, draw])
        A_shared_y = block_dynamics(ds, [7122, seed, draw])
        A_shared = None; A_priv_x = A_priv_y = None
    elif dyn == "block":
        A_shared = block_dynamics(ds, [7101, seed, draw])
        A_shared_x = A_shared_y = A_shared
        if p > 0:
            A_priv_x = block_dynamics(p, [7102, seed, draw])
            A_priv_y = block_dynamics(p, [7103, seed, draw])
        else:
            A_priv_x = A_priv_y = None
    else:
        raise ValueError(dyn)
    O_x = make_orthogonal(L, [7104, seed, draw])
    O_y = make_orthogonal(L, [7105, seed, draw])
    raw_x = generate_unpaired(condition, 0, seed, draw, A_shared_x, A_priv_x, O_x)
    raw_y = generate_unpaired(condition, 1, seed, draw, A_shared_y, A_priv_y, O_y)
    # sensitivity temporal permutation applied to unpaired training data
    if tf == "within_trajectory_permutation_both_modalities":
        raw_x = shuffle_trajectories(raw_x, [7110, seed, draw, 0])
        raw_y = shuffle_trajectories(raw_y, [7110, seed, draw, 1])
    elif tf == "reverse_time_modality_x_only":
        raw_x = raw_x[:, ::-1, :].copy()
        raw_y = raw_y.copy()
    elif tf == "none":
        pass
    else:
        raise ValueError(tf)
    # true population operators (of generative dynamics under condition)
    if p > 0:
        Bx = np.zeros((L, L)); By = np.zeros((L, L))
        Bx[:ds, :ds] = A_shared; Bx[ds:, ds:] = A_priv_x
        By[:ds, :ds] = A_shared; By[ds:, ds:] = A_priv_y
    else:
        Bx = A_shared_x; By = A_shared_y
    if tf == "reverse_time_modality_x_only":
        Bx = Bx.T
    true_op_x = (O_x @ Bx @ O_x.T) / (1.0 + sigma ** 2)
    true_op_y = (O_y @ By @ O_y.T) / (1.0 + sigma ** 2)
    # paired anchor data per m (independent draws using [7108,seed,draw])
    anchors_raw = {}
    for m in condition["m_values"]:
        anchors_raw[int(m)] = generate_paired(condition, seed, draw, int(m), 7108, O_x, O_y)
    x_eval_raw, y_eval_raw, z_eval = generate_paired(condition, seed, draw, EVAL_N, 7109, O_x, O_y)
    return {
        "condition": condition_name, "condition_cfg": condition, "seed": int(seed), "draw": int(draw),
        "shared_dim": ds, "private_dim": p, "L": L, "noise_sd": sigma,
        "A_shared_x": A_shared_x, "A_shared_y": A_shared_y,
        "A_priv_x": A_priv_x, "A_priv_y": A_priv_y,
        "O_x": O_x, "O_y": O_y,
        "raw_x": raw_x, "raw_y": raw_y,
        "anchors_raw": anchors_raw,
        "x_eval_raw": x_eval_raw, "y_eval_raw": y_eval_raw, "z_eval": z_eval,
        "true_op_x": true_op_x, "true_op_y": true_op_y,
    }


def shuffle_trajectories(raw: np.ndarray, key: List[int]) -> np.ndarray:
    rng = rng_for(key)
    out = np.empty_like(raw)
    for tr in range(raw.shape[0]):
        perm = rng.permutation(raw.shape[1])
        out[tr] = raw[tr, perm]
    return out


def operator_powers(A: np.ndarray) -> Dict[int, np.ndarray]:
    return {int(h): np.linalg.matrix_power(A, int(h)) for h in HORIZONS}


def fit_one_step_operator(unpaired_std: np.ndarray, rho: float = OPERATOR_RHO) -> np.ndarray:
    """Fit next-step operator A_hat: minimize ||A U^T-V||_F^2/N + rho||A||_F^2."""
    U = unpaired_std[:, :-1, :].reshape(-1, unpaired_std.shape[2])
    V = unpaired_std[:, 1:, :].reshape(-1, unpaired_std.shape[2])
    L = U.shape[1]; N = U.shape[0]
    B = np.linalg.solve(U.T @ U + (N * rho) * np.eye(L), U.T @ V)
    return B.T


def preprocess_system(base: dict) -> dict:
    """Standardize with unpaired rows only and estimate standard operators."""
    cond = base["condition_cfg"]; ds = base["shared_dim"]; L = base["L"]
    rx = base["raw_x"]; ry = base["raw_y"]
    mx = float(np.mean(rx)); sx = max(float(np.std(rx, ddof=0)), 1e-12)
    my = float(np.mean(ry)); sy = max(float(np.std(ry, ddof=0)), 1e-12)
    ux_std = (rx - mx) / sx; uy_std = (ry - my) / sy
    eval_x_std = (base["x_eval_raw"] - mx) / sx
    eval_y_std = (base["y_eval_raw"] - my) / sy
    anchors_std = {}
    for m, (xa, ya, _z) in base["anchors_raw"].items():
        anchors_std[int(m)] = ((xa - mx) / sx, (ya - my) / sy)
    # shared latent signal in standardized observed coordinates
    O_xs = base["O_x"][:, :ds]; O_ys = base["O_y"][:, :ds]
    Z = base["z_eval"]
    x_sig = (Z @ O_xs.T - mx) / sx
    y_sig = (Z @ O_ys.T - my) / sy
    # standard estimated one-step operators (no E shuffle / no F conjugation)
    A_hat_x = fit_one_step_operator(ux_std)
    A_hat_y = fit_one_step_operator(uy_std)
    # E temporally shuffled operators (after sensitivity transform; entries same stats)
    ex = shuffle_trajectories(rx, [7120, base["seed"], base["draw"], 0])
    ey = shuffle_trajectories(ry, [7120, base["seed"], base["draw"], 1])
    A_hat_ex = fit_one_step_operator((ex - mx) / sx)
    A_hat_ey = fit_one_step_operator((ey - my) / sy)
    # F spectrum-matched random-basis operators
    Qfx = make_orthogonal(L, [7111, base["seed"], base["draw"], 0])
    Qfy = make_orthogonal(L, [7111, base["seed"], base["draw"], 1])
    A_hat_fx = Qfx @ A_hat_x @ Qfx.T
    A_hat_fy = Qfy @ A_hat_y @ Qfy.T
    return {
        **base,
        "mu_x": mx, "std_x": sx, "mu_y": my, "std_y": sy,
        "unpaired_std_x": ux_std, "unpaired_std_y": uy_std,
        "eval_x_std": eval_x_std, "eval_y_std": eval_y_std,
        "x_sig_std": x_sig, "y_sig_std": y_sig,
        "anchors_std": anchors_std,
        "train_feature_mean_x": ux_std.reshape(-1, L).mean(axis=0),
        "train_feature_mean_y": uy_std.reshape(-1, L).mean(axis=0),
        "A_hat_x": A_hat_x, "A_hat_y": A_hat_y,
        "ops_std_x": operator_powers(A_hat_x), "ops_std_y": operator_powers(A_hat_y),
        "ops_E_x": operator_powers(A_hat_ex), "ops_E_y": operator_powers(A_hat_ey),
        "ops_F_x": operator_powers(A_hat_fx), "ops_F_y": operator_powers(A_hat_fy),
        "ops_G_x": operator_powers(base["true_op_x"]), "ops_G_y": operator_powers(base["true_op_y"]),
    }


# ---------------------------------------------------------------------------
# Methods A-H and metrics
# ---------------------------------------------------------------------------
def canonical_orth_complement(B: np.ndarray) -> np.ndarray:
    """Deterministic orthonormal basis of orthogonal complement of span(B).

    Uses fixed standard-basis order with two-pass projection; sign canonicalized.
    Avoids LAPACK-dependent arbitrary nullspace completion for rank-deficient SVD.
    """
    B = np.asarray(B, dtype=np.float64)
    L = B.shape[0]; r = B.shape[1]
    out = []
    def project(v):
        w = v.copy()
        for _ in range(2):
            for k in range(r):
                w -= B[:, k] * float(B[:, k] @ w)
            for q in out:
                w -= q * float(q @ w)
        return w
    for j in range(L):
        e = np.zeros(L, dtype=np.float64); e[j] = 1.0
        w = project(e)
        n = float(np.linalg.norm(w))
        if n > 1e-8:
            q = w / n
            nz = np.flatnonzero(np.abs(q) > 1e-8)
            if nz.size and q[nz[0]] < 0:
                q = -q
            out.append(q)
            if len(out) == L - r:
                break
    if not out:
        return np.zeros((L, 0), dtype=np.float64)
    return np.stack(out, axis=1)


def fit_procrustes(X_rows: np.ndarray, Y_rows: np.ndarray) -> np.ndarray:
    """Orthogonal Procrustes solution with canonical completion when rank-deficient."""
    L = X_rows.shape[1]
    S = Y_rows.T @ X_rows  # LxL, maximize tr(W^T S)
    U, s, Vt = np.linalg.svd(S, full_matrices=False)
    smax = float(s[0]) if s.size else 0.0
    tol = max(S.shape) * np.finfo(np.float64).eps * smax
    r = int(np.count_nonzero(s > tol)) if smax > 0 else 0
    U_r = U[:, :r]; V_r = Vt[:r, :].T
    W = U_r @ V_r.T if r > 0 else np.zeros((L, L), dtype=np.float64)
    if r < L:
        U_n = canonical_orth_complement(U_r)
        V_n = canonical_orth_complement(V_r)
        if U_n.shape[1] != V_n.shape[1]:
            raise RuntimeError("complement rank mismatch")
        W = W + U_n @ V_n.T
    return W


def fit_platonic_ridge(X_rows: np.ndarray, Y_rows: np.ndarray,
                       mean_x_feat: np.ndarray, mean_y_feat: np.ndarray,
                       gamma_platonic: float):
    L = X_rows.shape[1]
    Xc = X_rows - mean_x_feat[None, :]
    Yc = Y_rows - mean_y_feat[None, :]
    G = Xc.T @ Xc
    pen = gamma_platonic * float(np.trace(G)) / float(L)
    W_col = np.linalg.solve(G + pen * np.eye(L), Xc.T @ Yc)
    W = W_col.T
    b = mean_y_feat - W @ mean_x_feat
    return W, b, Xc


def fit_dsa_orthogonal(X_cols: np.ndarray, Y_cols: np.ndarray,
                       ops_x: Dict[int, np.ndarray], ops_y: Dict[int, np.ndarray],
                       horizons: List[int], lam: float,
                       iters: int = 200, lr: float = 0.01) -> Tuple[np.ndarray, dict]:
    """Cayley/Adam orthogonal optimization (DSA-style), float64 torch CPU."""
    L = X_cols.shape[0]; m = X_cols.shape[1]; nh = len(horizons)
    Xt = torch.tensor(X_cols, dtype=torch.float64)
    Yt = torch.tensor(Y_cols, dtype=torch.float64)
    I = torch.eye(L, dtype=torch.float64)
    Axs = [torch.tensor(ops_x[h], dtype=torch.float64) for h in horizons]
    Ays = [torch.tensor(ops_y[h], dtype=torch.float64) for h in horizons]
    P = torch.zeros((L, L), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([P], lr=lr)
    def cayley(Pp):
        K = Pp - Pp.T
        return torch.linalg.solve(I + K, I - K)
    def loss_fn(Qp):
        la = torch.sum((Qp @ Xt - Yt) ** 2) / m
        lo = torch.zeros((), dtype=torch.float64)
        for Ax, Ay in zip(Axs, Ays):
            lo = lo + torch.sum((Ay @ Qp - Qp @ Ax) ** 2)
        return la + lam * lo / nh
    losses = []
    for _ in range(int(iters)):
        opt.zero_grad(set_to_none=True)
        Q = cayley(P)
        loss = loss_fn(Q)
        losses.append(float(loss.detach().item()))
        loss.backward()
        opt.step()
    Q = cayley(P)
    final_loss_t = loss_fn(Q)
    opt.zero_grad(set_to_none=True)
    final_loss_t.backward()
    grad_inf = float(P.grad.detach().abs().max().item())
    final_loss = float(final_loss_t.detach().item())
    Q_np = Q.detach().numpy().copy()
    orth_err = float(np.max(np.abs(Q_np.T @ Q_np - np.eye(L))))
    rel_dec = float((losses[0] - final_loss) / max(abs(losses[0]), 1e-12))
    return Q_np, {"h_initial_loss": float(losses[0]), "h_final_loss": float(final_loss),
                  "h_min_loss": float(min(losses + [final_loss])), "h_relative_decrease": rel_dec,
                  "h_final_grad_inf_norm": grad_inf, "h_orthogonality_error": orth_err,
                  "h_iters": int(iters), "h_lr": float(lr)}


def compute_metrics(W: np.ndarray, b: Optional[np.ndarray], sys: dict,
                    X_anchor_rows: np.ndarray, Y_anchor_rows: np.ndarray,
                    ops_common_x: Dict[int, np.ndarray], ops_common_y: Dict[int, np.ndarray],
                    ops_arm_x: Optional[Dict[int, np.ndarray]] = None,
                    ops_arm_y: Optional[Dict[int, np.ndarray]] = None,
                    arm_horizons: Optional[List[int]] = None,
                    K0: Optional[np.ndarray] = None) -> dict:
    L = sys["L"]; m_anchor = X_anchor_rows.shape[0]
    if b is None:
        b = np.zeros((L,), dtype=np.float64)
    # retrieval on held-out evaluation
    M = sys["eval_x_std"] @ W.T + b[None, :]
    Yn = sys["eval_y_std"]
    Mn = M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)
    Ynorm = Yn / np.maximum(np.linalg.norm(Yn, axis=1, keepdims=True), 1e-12)
    S = Mn @ Ynorm.T
    diag = np.diag(S)
    ranks = 1 + np.count_nonzero(S > diag[:, None], axis=1)
    recall1 = float(np.mean(ranks == 1))
    recall5 = float(np.mean(ranks <= 5))
    mrr = float(np.mean(1.0 / ranks))
    pred_mse = float(np.mean((M - Yn) ** 2))
    # normalized mapping error on shared coordinates
    num = np.linalg.norm(sys["x_sig_std"] @ W.T + b[None, :] - sys["y_sig_std"])
    den = np.linalg.norm(sys["y_sig_std"]) + 1e-12
    norm_shared = float(num / den)
    # anchor residual
    M_anchor = X_anchor_rows @ W.T + b[None, :]
    anchor_mse = float(np.sum((M_anchor - Y_anchor_rows) ** 2) / m_anchor)
    # operator residuals
    op_common = 0.0
    for h in HORIZONS:
        Ax = ops_common_x[h]; Ay = ops_common_y[h]
        op_common += float(np.sum((Ay @ W - W @ Ax) ** 2))
    op_common /= len(HORIZONS)
    if ops_arm_x is not None and ops_arm_y is not None and arm_horizons:
        op_arm = 0.0
        for h in arm_horizons:
            Ax = ops_arm_x[h]; Ay = ops_arm_y[h]
            op_arm += float(np.sum((Ay @ W - W @ Ax) ** 2))
        op_arm /= len(arm_horizons)
    else:
        op_arm = None
    diag_out = identification_diagnostics(K0) if K0 is not None else {
        "identification_rank": None, "identification_nullity": None,
        "smallest_singular_value": None, "condition_number": None, "is_singular": None}
    out = {
        "recall_at_1": recall1, "recall_at_5": recall5, "mrr": mrr,
        "normalized_mapping_error_shared": norm_shared,
        "test_prediction_mse": pred_mse,
        "anchor_residual_mse": anchor_mse,
        "operator_residual_mse_common_est": float(op_common),
        "operator_residual_mse_arm": (float(op_arm) if op_arm is not None else None),
        "ridge_norm_sq": float(np.sum(W ** 2)),
        "identification_rank": diag_out["identification_rank"],
        "identification_nullity": diag_out["identification_nullity"],
        "smallest_singular_value": diag_out["smallest_singular_value"],
        "condition_number": diag_out["condition_number"],
        "is_singular": diag_out["is_singular"],
    }
    return out


def method_labels_for(condition_name: str, m: int) -> List[str]:
    labels = ["A", "B", "C", "D", "E", "F", "G", "H"]
    if condition_name == "primary" and int(m) in (4, 16):
        labels += ["A_gamma_1e-05", "A_gamma_0.1", "A_gamma_1", "A_gamma_10",
                   "D_lambda_0.01", "D_lambda_0.1", "D_lambda_10", "D_lambda_100",
                   "D_gamma_1e-05", "D_gamma_0.1", "D_gamma_1", "D_gamma_10"]
    return labels


def evaluate_system_condition(sys: dict) -> Tuple[Dict[int, Dict[str, dict]], Dict[int, dict]]:
    """Fit all arms/variants for one preprocessed system and all m_values.

    Returns results[m][arm_label] = metrics dict and conv[m] = H convergence dict.
    """
    cond_name = sys["condition"]; cond = sys["condition_cfg"]
    L = sys["L"]
    results = {}; conv = {}
    ops_std_x = sys["ops_std_x"]; ops_std_y = sys["ops_std_y"]
    ops_E_x = sys["ops_E_x"]; ops_E_y = sys["ops_E_y"]
    ops_F_x = sys["ops_F_x"]; ops_F_y = sys["ops_F_y"]
    ops_G_x = sys["ops_G_x"]; ops_G_y = sys["ops_G_y"]
    mx_feat = sys["train_feature_mean_x"]; my_feat = sys["train_feature_mean_y"]
    for m in [int(x) for x in cond["m_values"]]:
        Xr, Yr = sys["anchors_std"][m]
        Xc = Xr.T; Yc = Yr.T
        res_m = {}; conv_m = {}
        for label in method_labels_for(cond_name, m):
            bvec = None
            if label == "A":
                W, bvec, Xcc = fit_platonic_ridge(Xr, Yr, mx_feat, my_feat, 1e-3)
                K0 = build_anchor_normal_matrix(Xcc.T, Yr.shape[1])
                ops_arm_x = ops_arm_y = None; arml_h = None
            elif label.startswith("A_gamma_"):
                gam = float(label[len("A_gamma_"):])
                W, bvec, Xcc = fit_platonic_ridge(Xr, Yr, mx_feat, my_feat, gam)
                K0 = build_anchor_normal_matrix(Xcc.T, Yr.shape[1])
                ops_arm_x = ops_arm_y = None; arml_h = None
            elif label == "B":
                W = fit_procrustes(Xr, Yr); bvec = None
                K0 = build_anchor_normal_matrix(Xc, L)
                ops_arm_x = ops_arm_y = None; arml_h = None
            elif label == "C":
                ops_arm_x = ops_std_x; ops_arm_y = ops_std_y; arml_h = [1]
                W, _, K0, _ = solve_alignment(Xc, Yc, ops_arm_x, ops_arm_y, arml_h, 1.0, 1e-3)
            elif label == "D":
                ops_arm_x = ops_std_x; ops_arm_y = ops_std_y; arml_h = HORIZONS
                W, _, K0, _ = solve_alignment(Xc, Yc, ops_arm_x, ops_arm_y, arml_h, 1.0, 1e-3)
            elif label.startswith("D_lambda_"):
                lam = float(label[len("D_lambda_"):])
                ops_arm_x = ops_std_x; ops_arm_y = ops_std_y; arml_h = HORIZONS
                W, _, K0, _ = solve_alignment(Xc, Yc, ops_arm_x, ops_arm_y, arml_h, lam, 1e-3)
            elif label.startswith("D_gamma_"):
                gam = float(label[len("D_gamma_"):])
                ops_arm_x = ops_std_x; ops_arm_y = ops_std_y; arml_h = HORIZONS
                W, _, K0, _ = solve_alignment(Xc, Yc, ops_arm_x, ops_arm_y, arml_h, 1.0, gam)
            elif label == "E":
                ops_arm_x = ops_E_x; ops_arm_y = ops_E_y; arml_h = HORIZONS
                W, _, K0, _ = solve_alignment(Xc, Yc, ops_arm_x, ops_arm_y, arml_h, 1.0, 1e-3)
            elif label == "F":
                ops_arm_x = ops_F_x; ops_arm_y = ops_F_y; arml_h = HORIZONS
                W, _, K0, _ = solve_alignment(Xc, Yc, ops_arm_x, ops_arm_y, arml_h, 1.0, 1e-3)
            elif label == "G":
                ops_arm_x = ops_G_x; ops_arm_y = ops_G_y; arml_h = HORIZONS
                W, _, K0, _ = solve_alignment(Xc, Yc, ops_arm_x, ops_arm_y, arml_h, 1.0, 1e-3)
            elif label == "H":
                ops_arm_x = ops_std_x; ops_arm_y = ops_std_y; arml_h = HORIZONS
                W, hconv = fit_dsa_orthogonal(Xc, Yc, ops_arm_x, ops_arm_y, arml_h, 1.0)
                conv_m.update(hconv)
                K0 = build_anchor_normal_matrix(Xc, L) + 1.0 * build_operator_normal_matrix(
                    Xc, L, ops_arm_x, ops_arm_y, arml_h, 1.0)
                bvec = None
            else:
                raise ValueError(label)
            metrics = compute_metrics(
                W, bvec, sys, Xr, Yr,
                ops_common_x=ops_std_x, ops_common_y=ops_std_y,
                ops_arm_x=ops_arm_x, ops_arm_y=ops_arm_y,
                arm_horizons=arml_h, K0=K0)
            res_m[label] = metrics
        results[m] = res_m; conv[m] = conv_m
    return results, conv
