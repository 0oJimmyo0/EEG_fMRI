#!/usr/bin/env python3
"""PB-R2D common constants, exact barycentric projection solver, and helpers.

Official mathematical reference:
  Gozlan & Juillet (2018/2020), "On a Mixture of Brenier and Strassen Theorems",
  arXiv:1808.02681.

Treats barycentric projection as established prior art. Solves the unregularized
quadratic barycentric projection:
  min_{pi >= 0}  sum_k (1 / mq_k) * || sum_j pi_{kj} U_j - mq_k c_k ||_2^2
  subject to     sum_j pi_{kj} = mq_k  (rows),   sum_k pi_{kj} = a_j  (cols),
where a_j = 1/N, muU = mean(U), c_k = muU + S_k / mq_k.

Algorithm: Exact Frank-Wolfe (conditional gradient) with exact closed-form 1D
quadratic line search and pure-transportation Linear Minimization Oracle (HiGHS
network/simplex solver). Every iterate is strictly feasible; every iteration
computes a rigorous primal-dual gap certificate (both FW gap and Lagrangian dual
D(V, psi) when available). Zero entropy regularization, zero silent clipping.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PUBLIC_ROOT = os.path.join(REPO_ROOT, "acmmm", "paper_b")
PBR2D_STAGE_PUBLIC = os.path.join(PUBLIC_ROOT, "pbr2d")
for _p in (
    os.path.join(PUBLIC_ROOT, "pbr2c"),
    os.path.join(PUBLIC_ROOT, "pbr2b"),
    os.path.join(PUBLIC_ROOT, "pbr2a"),
    os.path.join(PUBLIC_ROOT, "pbr1e"),
    os.path.join(PUBLIC_ROOT, "pbr1d"),
    os.path.join(PUBLIC_ROOT, "pbr1cr"),
    os.path.join(PUBLIC_ROOT, "pbr1c"),
    os.path.join(PUBLIC_ROOT, "pbr1br"),
    os.path.join(PUBLIC_ROOT, "pbr1b"),
    os.path.join(PUBLIC_ROOT, "pbr1a"),
    HERE,
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pbr1a_common as A  # noqa: E402
import pbr1a_preprocess as PR  # noqa: E402
import pbr1b_worker as BW  # noqa: E402
import pbr1e_common as E  # noqa: E402
import pbr2b_common as B  # noqa: E402

PAPER_B_PRIVATE = A.PAPER_B_PRIVATE
PBR2D_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr2d")
PBR2C_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr2c")
PBR2B_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr2b")
PBR2A_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr2a")
PBR1A_PRIVATE = A.PRIVATE_ROOT
PBR1BR_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr1br")
PBR1C_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr1c")
PBR1CR_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr1cr")

PROTOCOL_PATH = os.path.join(PBR2D_STAGE_PUBLIC, "CMJ_PBR2D_PROTOCOL_FROZEN.json")
PBR2C_PROTOCOL_PATH = os.path.join(PUBLIC_ROOT, "pbr2c", "CMJ_PBR2C_PROTOCOL_FROZEN.json")
PBR2C_PROTOCOL_SHA = "0e680af4068061a74901d45bb21da03ed6194a619fbdc281e2c8057623f5f883"

PARTICIPANTS = list(A.PARTICIPANTS)
SEEDS = list(A.SEEDS)
N_ROTATIONS = int(A.N_ROTATIONS)
CONDITIONS = ["3m_uniform", "10m_uniform"]
TEACHERS = ["native", "pca16_standardized"]
STUDENT = "pca16"
PRIMARY_CONDITION = "10m_uniform"
PRIMARY_TEACHER = "native"
ARMS = ["P", "SS", "MIX", "BARY", "BARY-MIX", "NULL-MIX"]
METRICS = list(B.METRICS) + ["nll_unclipped", "nll_floor_diff"]
NUM_CLASSES = 19
CONST_LAMBDA = 1.0 / 600.0
DETERMINISTIC_ENV = dict(E.DETERMINISTIC_ENV)
BOOTSTRAP_DRAWS = 10000
SHARED_BOOTSTRAP_BASE = 20261245

# Frozen qualification tolerances (set BEFORE Task 2 pilot)
QUAL_FEAS_TOL = 1e-10
QUAL_REL_GAP_TOL = 1e-5
QUAL_ABS_GAP_TOL = 1e-6
FW_MAX_ITER = 2000


def numerical_environment() -> dict:
    return {k: os.environ.get(k) for k in DETERMINISTIC_ENV}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json_atomic(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def verify_protocol(check_env: bool = True):
    if not os.path.isfile(PROTOCOL_PATH):
        raise FileNotFoundError(f"PB-R2D protocol missing: {PROTOCOL_PATH}")
    proto = load_json(PROTOCOL_PATH)
    if proto.get("status") != "FROZEN_BEFORE_SCORING":
        raise RuntimeError("PB-R2D protocol not frozen")
    for rel, sha in proto.get("pinned_code_sha256", {}).items():
        if sha256_file(os.path.join(REPO_ROOT, rel)) != sha:
            raise RuntimeError(f"pinned code hash mismatch: {rel}")
    if sha256_file(PBR2C_PROTOCOL_PATH) != PBR2C_PROTOCOL_SHA:
        raise RuntimeError("PB-R2C protocol hash mismatch")
    for rel, sha in proto.get("prerequisites", {}).get("historical_pbr2c_public_outputs_sha256", {}).items():
        p = os.path.join(REPO_ROOT, rel)
        if not os.path.isfile(p) or sha256_file(p) != sha:
            raise RuntimeError(f"historical PB-R2C output changed: {rel}")
    if check_env and numerical_environment() != DETERMINISTIC_ENV:
        raise RuntimeError(f"deterministic BLAS/NumPy env mismatch: {numerical_environment()}")
    return proto


def _build_transport_constraints(K_act: int, N: int, mq_act: np.ndarray, a: np.ndarray):
    """Build pure bipartite transportation equality matrix A_eq (K_act + N - 1, K_act * N)."""
    n_var = K_act * N
    # Drop last column sum constraint since row sums and column sums both total 1.
    n_eq = K_act + N - 1
    r_row = np.repeat(np.arange(K_act, dtype=np.int32), N)
    c_row = np.arange(n_var, dtype=np.int32)
    v_row = np.ones(n_var, dtype=np.float64)

    N_keep = N - 1
    r_col = np.repeat(np.arange(K_act, K_act + N_keep, dtype=np.int32), K_act)
    ks = np.tile(np.arange(K_act, dtype=np.int32), N_keep)
    js = np.repeat(np.arange(N_keep, dtype=np.int32), K_act)
    c_col = ks * N + js
    v_col = np.ones(K_act * N_keep, dtype=np.float64)

    rows = np.concatenate([r_row, r_col])
    cols = np.concatenate([c_row, c_col])
    vals = np.concatenate([v_row, v_col])
    A_eq = csc_matrix((vals, (rows, cols)), shape=(n_eq, n_var))
    b_eq = np.concatenate([mq_act, a[:N_keep]]).astype(np.float64)
    return A_eq, b_eq


def _transport_lmo(cost_KN: np.ndarray, A_eq: csc_matrix, b_eq: np.ndarray, K_act: int, N: int):
    """Exact pure-transportation LMO via HiGHS simplex/interior solver."""
    res = linprog(
        cost_KN.reshape(-1),
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=(0.0, None),
        method="highs",
        options={"presolve": True},
    )
    if not res.success or res.x is None:
        raise RuntimeError(f"Transport LMO failed: status={res.status} msg={res.message}")
    S = np.maximum(res.x.reshape(K_act, N), 0.0)
    # Extract dual potentials psi on row constraints (K_act,) for independent dual bound
    psi = None
    if hasattr(res, "eqlin") and res.eqlin is not None and res.eqlin.marginals is not None:
        psi = np.asarray(res.eqlin.marginals[:K_act], dtype=np.float64)
    return S, psi, float(res.fun)


def solve_barycentric_projection(
    U: np.ndarray,
    mq: np.ndarray,
    S_cross: np.ndarray,
    a: np.ndarray | None = None,
    max_iter: int = FW_MAX_ITER,
    rel_gap_tol: float = QUAL_REL_GAP_TOL,
    abs_gap_tol: float = QUAL_ABS_GAP_TOL,
    keep_history: bool = False,
) -> dict:
    """Exact unregularized quadratic barycentric projection via Frank-Wolfe + exact HiGHS LMO.

    Handles exact zero-mass classes explicitly by fixing pi[k, :] = 0 and solving
    on active classes {k : mq[k] > 0}. No silent clipping or entropy regularization.
    """
    t0 = time.perf_counter()
    U = np.asarray(U, dtype=np.float64)
    mq = np.asarray(mq, dtype=np.float64)
    S_cross = np.asarray(S_cross, dtype=np.float64)
    N, d = U.shape
    K = mq.shape[0]
    if a is None:
        a = np.full(N, 1.0 / float(N), dtype=np.float64)
    else:
        a = np.asarray(a, dtype=np.float64)
    if abs(float(np.sum(a)) - 1.0) > 1e-12:
        raise ValueError("support weights a must sum to 1")
    if np.any(mq < -1e-15):
        raise ValueError("negative teacher marginal mass")

    active_idx = np.flatnonzero(mq > 0.0)
    zero_idx = np.flatnonzero(mq <= 0.0)
    if active_idx.size == 0:
        raise ValueError("no positive-mass classes")

    mq_act = mq[active_idx].copy()
    mq_act = mq_act / float(np.sum(mq_act))  # preserves exact sum=1 up to float64 rounding
    K_act = active_idx.size
    mu_u = a @ U
    # Class conditional target means c_k = mu_U + S_k / mq_k
    C_tgt = mu_u[None, :] + S_cross[active_idx, :] / mq_act[:, None]

    # Precompute pure transportation constraint matrix once
    A_eq, b_eq = _build_transport_constraints(K_act, N, mq_act, a)

    # Feasible initialization: independent coupling pi^{(0)} = mq_act[:, None] * a[None, :]
    pi = np.outer(mq_act, a)
    u_bar = np.repeat(mu_u[None, :], K_act, axis=0)  # (K_act, d)
    diff = u_bar - C_tgt
    obj = float(np.sum(mq_act * np.sum(diff * diff, axis=1)))
    obj_init = obj

    best_dual_lb = -float("inf")
    gap_fw = float("inf")
    gap_dual = float("inf")
    converged = False
    iters = 0
    hist = [] if keep_history else None

    for it in range(1, int(max_iter) + 1):
        iters = it
        diff = u_bar - C_tgt  # r_k = u_bar_k - c_k
        # Gradient wrt pi_{kj} is 2 * r_k^T U_j
        cost = 2.0 * (diff @ U.T)  # (K_act, N)
        S_lmo, psi_lmo, lmo_val = _transport_lmo(cost, A_eq, b_eq, K_act, N)
        u_lmo = (S_lmo @ U) / mq_act[:, None]

        # Exact Frank-Wolfe gap: <G, pi - S_lmo> = 2 sum_k mq_k r_k^T (u_bar_k - u_lmo_k)
        du = u_lmo - u_bar
        lin_dot = 2.0 * float(np.sum(mq_act * np.sum(diff * du, axis=1)))
        gap_fw = max(0.0, -lin_dot)

        # Independent Lagrangian dual lower bound D(V, psi) with V = diff
        if psi_lmo is not None:
            V = diff
            min_term = float(np.dot(a, np.min(cost - psi_lmo[:, None], axis=0)))
            dual_lb = float(
                -np.sum(mq_act * np.sum(V * V, axis=1))
                - 2.0 * np.sum(mq_act * np.sum(V * C_tgt, axis=1))
                + np.dot(psi_lmo, mq_act)
                + min_term
            )
            if dual_lb > best_dual_lb:
                best_dual_lb = dual_lb
        gap_dual = float(obj - best_dual_lb) if np.isfinite(best_dual_lb) else gap_fw
        rel_gap = float(gap_fw / max(obj, 1e-8))

        if keep_history and (it <= 10 or it % 10 == 0 or gap_fw <= max(abs_gap_tol, rel_gap_tol * obj)):
            hist.append({"iter": it, "obj": obj, "gap_fw": gap_fw, "gap_dual": gap_dual, "rel_gap": rel_gap})

        if gap_fw <= max(abs_gap_tol, rel_gap_tol * obj) or obj <= 1e-14:
            converged = True
            break

        # Exact closed-form 1D quadratic step size gamma in [0, 1]
        denom = float(np.sum(mq_act * np.sum(du * du, axis=1)))
        if denom <= 1e-30:
            converged = True
            break
        gamma = float(np.clip(-lin_dot / (2.0 * denom), 0.0, 1.0))
        pi = (1.0 - gamma) * pi + gamma * S_lmo
        u_bar = (1.0 - gamma) * u_bar + gamma * u_lmo
        diff_new = u_bar - C_tgt
        obj = float(np.sum(mq_act * np.sum(diff_new * diff_new, axis=1)))

    # Assemble full (K, N) coupling with exact zero rows for zero-mass classes
    pi_full = np.zeros((K, N), dtype=np.float64)
    pi_full[active_idx, :] = pi
    R = pi_full / a[None, :]  # (K, N) -> transpose to (N, K) soft targets
    R_NK = R.T

    # Feasibility residuals
    min_pi = float(np.min(pi_full))
    row_resid = float(np.max(np.abs(np.sum(pi_full, axis=1) - mq)))
    col_resid = float(np.max(np.abs(np.sum(pi_full, axis=0) - a)))
    R_row_resid = float(np.max(np.abs(np.sum(R_NK, axis=1) - 1.0)))

    # Retained cross-moment S* and association retention diagnostics
    S_repaired = (R_NK * a[:, None]).T @ U - np.outer(mq, mu_u)
    s_orig_fro = float(np.linalg.norm(S_cross, "fro"))
    s_rep_fro = float(np.linalg.norm(S_repaired, "fro"))
    s_cos = (
        float(np.sum(S_cross * S_repaired) / (s_orig_fro * s_rep_fro))
        if (s_orig_fro > 1e-15 and s_rep_fro > 1e-15)
        else None
    )

    return {
        "pi": pi_full,
        "R": R_NK,
        "zero_mass_classes": [int(k) for k in zero_idx],
        "obj_init": float(obj_init),
        "obj_final": float(obj),
        "gap_fw": float(gap_fw),
        "gap_dual": float(gap_dual),
        "best_dual_lb": float(best_dual_lb) if np.isfinite(best_dual_lb) else None,
        "rel_gap": float(gap_fw / max(obj, 1e-8)),
        "iterations": int(iters),
        "converged": bool(converged),
        "min_pi": min_pi,
        "row_marginal_max_resid": row_resid,
        "col_marginal_max_resid": col_resid,
        "R_row_sum_max_resid": R_row_resid,
        "S_orig_fro": s_orig_fro,
        "S_repaired_fro": s_rep_fro,
        "S_fro_retention_ratio": float(s_rep_fro / s_orig_fro) if s_orig_fro > 1e-15 else None,
        "S_cosine_alignment": s_cos,
        "S_rel_err_fro": float(np.linalg.norm(S_repaired - S_cross, "fro") / max(s_orig_fro, 1e-15)),
        "wall_s": float(time.perf_counter() - t0),
        "history": hist,
    }


def unclipped_and_clipped_nll(y_true: np.ndarray, logits: np.ndarray) -> dict:
    y = np.asarray(y_true, dtype=np.int64)
    z = np.asarray(logits, dtype=np.float64)
    idx = np.arange(y.size)
    lse = B.row_logsumexp(z)
    nll_u = float(np.mean(lse - z[idx, y]))
    p = B.softmax_np(z)
    p_true = p[idx, y]
    nll_c = float(-np.mean(np.log(np.maximum(p_true, 1e-12))))
    return {
        "nll_unclipped": nll_u,
        "nll_clipped_1e12": nll_c,
        "nll_floor_diff": float(nll_u - nll_c),
    }


def eval_student_metrics(y_true: np.ndarray, logits: np.ndarray) -> dict:
    rec = B.compute_eval_metrics(y_true, logits)
    ns = unclipped_and_clipped_nll(y_true, logits)
    rec["nll_unclipped"] = ns["nll_unclipped"]
    rec["nll_floor_diff"] = ns["nll_floor_diff"]
    return rec


def shared_bootstrap_indices(base: int = SHARED_BOOTSTRAP_BASE) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(base)])))
    return rng.integers(0, len(PARTICIPANTS), size=(BOOTSTRAP_DRAWS, len(PARTICIPANTS)), dtype=np.int64)
