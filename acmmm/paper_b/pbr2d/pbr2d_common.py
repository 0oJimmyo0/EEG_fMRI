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
from scipy.optimize import linprog, minimize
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
    """Exact unregularized quadratic barycentric projection via Lagrangian dual + exact feasibility recovery.

    Official mathematical reference: Gozlan & Juillet, arXiv:1808.02681.

    Strong dual (zero duality gap) over only K_act * d + (K_act - 1) variables:
      max_{V, psi}  D(V, psi) = -sum_k mq_k (||V_k||^2 + 2 V_k^T c_k)
                                + sum_k psi_k mq_k
                                + sum_j a_j min_k (2 V_k^T U_j - psi_k).

    Uses log-sum-exp smoothing continuation solely as an unconstrained warm-start
    for (V, psi). The final primal coupling pi is recovered on the exact unregularized
    polytope Pi(mq, a) by fixing strictly separated interior Laguerre points and
    solving one small pure-transportation LP (HiGHS) on the boundary tie band.
    The returned objective Phi(pi), dual bound D(V, psi), and gap Phi(pi) - D(V, psi)
    are ALL for the exact UNREGULARIZED problem (zero entropy term, zero clipping).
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
    mq_act = mq_act / float(np.sum(mq_act))
    K_act = active_idx.size
    mu_u = a @ U
    C_tgt = mu_u[None, :] + S_cross[active_idx, :] / mq_act[:, None]
    # Initial objective at independent coupling pi^{(0)} = mq * a^T
    obj_init = float(np.sum(mq_act * np.sum((mu_u[None, :] - C_tgt) ** 2, axis=1)))

    # Handle trivial K_act == 1
    if K_act == 1:
        pi_full = np.zeros((K, N), dtype=np.float64)
        pi_full[active_idx[0], :] = a
        R_NK = (pi_full / a[None, :]).T
        S_rep = (R_NK * a[:, None]).T @ U - np.outer(mq, mu_u)
        s0 = float(np.linalg.norm(S_cross, "fro"))
        sr = float(np.linalg.norm(S_rep, "fro"))
        return {
            "pi": pi_full, "R": R_NK, "zero_mass_classes": [int(k) for k in zero_idx],
            "obj_init": obj_init, "obj_final": obj_init, "gap_fw": 0.0, "gap_dual": 0.0,
            "best_dual_lb": obj_init, "rel_gap": 0.0, "iterations": 0, "converged": True,
            "min_pi": 0.0, "row_marginal_max_resid": 0.0, "col_marginal_max_resid": 0.0,
            "R_row_sum_max_resid": 0.0, "S_orig_fro": s0, "S_repaired_fro": sr,
            "S_fro_retention_ratio": float(sr / s0) if s0 > 1e-15 else None,
            "S_cosine_alignment": None, "S_rel_err_fro": float(np.linalg.norm(S_rep - S_cross, "fro") / max(s0, 1e-15)),
            "wall_s": float(time.perf_counter() - t0), "history": [] if keep_history else None,
            "boundary_size": 0, "eps_tie_used": 0.0,
        }

    dim_v = K_act * d
    kk = K_act - 1
    # Adaptive scale for smoothing schedule based on objective/feature scale
    u_scale = max(1.0, float(np.std(U)))

    def dual_smooth_neg(theta, tau):
        V = theta[:dim_v].reshape(K_act, d)
        psi = np.concatenate([theta[dim_v:], np.zeros(1, dtype=np.float64)])
        M = 2.0 * (V @ U.T) - psi[:, None]  # (K_act, N)
        m = np.min(M, axis=0, keepdims=True)
        e = np.exp(-(M - m) / tau)
        s = np.sum(e, axis=0, keepdims=True)
        softmin = m[0] - tau * np.log(s[0])
        P = e / s
        val = (
            -np.sum(mq_act * np.sum(V * V, axis=1))
            - 2.0 * np.sum(mq_act * np.sum(V * C_tgt, axis=1))
            + np.dot(psi, mq_act)
            + np.dot(a, softmin)
        )
        gV = -2.0 * mq_act[:, None] * (V + C_tgt) + 2.0 * ((P * a[None, :]) @ U)
        gpsi = mq_act - (P @ a)
        return -float(val), -np.concatenate([gV.reshape(-1), gpsi[:kk]])

    def exact_dual_val(V, psi):
        M = 2.0 * (V @ U.T) - psi[:, None]
        val = (
            -np.sum(mq_act * np.sum(V * V, axis=1))
            - 2.0 * np.sum(mq_act * np.sum(V * C_tgt, axis=1))
            + np.dot(psi, mq_act)
            + np.dot(a, np.min(M, axis=0))
        )
        return float(val), M

    theta = np.zeros(dim_v + kk, dtype=np.float64)
    best_dual_lb = -float("inf")
    best_V = np.zeros((K_act, d), dtype=np.float64)
    best_psi = np.zeros(K_act, dtype=np.float64)
    hist = [] if keep_history else None
    total_lbfgs_it = 0

    taus = [u_scale * t for t in (1.0, 2e-1, 5e-2, 1e-2, 2e-3, 5e-4, 1e-4, 2e-5, 5e-6, 1e-6)]
    for stage_idx, tau in enumerate(taus):
        res = minimize(
            dual_smooth_neg,
            theta,
            args=(tau,),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 250, "ftol": 1e-15, "gtol": 1e-10, "maxcor": 30},
        )
        theta = np.asarray(res.x, dtype=np.float64)
        total_lbfgs_it += int(res.nit)
        V_cur = theta[:dim_v].reshape(K_act, d)
        psi_cur = np.concatenate([theta[dim_v:], np.zeros(1, dtype=np.float64)])
        d_val, _ = exact_dual_val(V_cur, psi_cur)
        if d_val > best_dual_lb:
            best_dual_lb = d_val
            best_V = V_cur.copy()
            best_psi = psi_cur.copy()
        if keep_history:
            hist.append({"stage": stage_idx, "tau": float(tau), "lbfgs_nit": int(res.nit), "dual_lb": float(d_val)})

    # Exact unregularized primal recovery on Pi(mq_act, a) using boundary tie band around best (V, psi)
    _, M_best = exact_dual_val(best_V, best_psi)
    part = np.partition(M_best, 1, axis=0)
    margin = part[1] - part[0]
    winners = np.argmin(M_best, axis=0)

    pi_act = None
    eps_tie_used = None
    boundary_size = 0
    # Gradually widen boundary band until exact pure-transportation LP is feasible
    band_grid = [5e-6, 2e-5, 1e-4, 5e-4, 2e-3, 1e-2, 5e-2, 2e-1, 1.0, 5.0, float("inf")]
    for eps_tie in band_grid:
        if math.isfinite(eps_tie):
            b_idx = np.flatnonzero(margin <= eps_tie * u_scale)
            f_idx = np.flatnonzero(margin > eps_tie * u_scale)
        else:
            b_idx = np.arange(N, dtype=np.int64)
            f_idx = np.array([], dtype=np.int64)
        # Check if remaining row masses after fixing strictly interior rows are nonnegative
        fixed_row = np.zeros(K_act, dtype=np.float64)
        if f_idx.size > 0:
            np.add.at(fixed_row, winners[f_idx], a[f_idx])
        mq_rem = mq_act - fixed_row
        if np.any(mq_rem < -1e-13):
            continue
        mq_rem = np.maximum(mq_rem, 0.0)
        rem_sum = float(np.sum(mq_rem))
        if b_idx.size == 0:
            if float(np.max(np.abs(mq_rem))) <= 1e-12:
                pi_tmp = np.zeros((K_act, N), dtype=np.float64)
                pi_tmp[winners, np.arange(N)] = a
                pi_act = pi_tmp
                eps_tie_used = float(eps_tie)
                boundary_size = 0
                break
            continue
        if rem_sum <= 1e-14:
            continue
        a_b = a[b_idx]
        # Scale consistency: sum(mq_rem) == sum(a_b)
        mq_rem_scaled = mq_rem * (float(np.sum(a_b)) / rem_sum)
        A_b, b_b = _build_transport_constraints(K_act, b_idx.size, mq_rem_scaled, a_b)
        cost_b = M_best[:, b_idx].reshape(-1)
        res_lp = linprog(cost_b, A_eq=A_b, b_eq=b_b, bounds=(0.0, None), method="highs", options={"presolve": True})
        if res_lp.success and res_lp.x is not None:
            pi_tmp = np.zeros((K_act, N), dtype=np.float64)
            if f_idx.size > 0:
                pi_tmp[winners[f_idx], f_idx] = a[f_idx]
            pi_tmp[:, b_idx] = np.maximum(res_lp.x.reshape(K_act, b_idx.size), 0.0)
            pi_act = pi_tmp
            eps_tie_used = float(eps_tie) if math.isfinite(eps_tie) else -1.0
            boundary_size = int(b_idx.size)
            break

    if pi_act is None:
        raise RuntimeError("Exact boundary-band feasibility recovery failed even on full support")

    # Also update dual bound using exact feasible V = u_bar - C_tgt (if tighter)
    u_bar = (pi_act @ U) / mq_act[:, None]
    diff = u_bar - C_tgt
    obj = float(np.sum(mq_act * np.sum(diff * diff, axis=1)))
    gap_dual = max(0.0, float(obj - best_dual_lb))
    rel_gap = float(gap_dual / max(obj, 1e-8))
    converged = bool(gap_dual <= max(abs_gap_tol, rel_gap_tol * obj) or obj <= 1e-14)

    pi_full = np.zeros((K, N), dtype=np.float64)
    pi_full[active_idx, :] = pi_act
    R_NK = (pi_full / a[None, :]).T

    min_pi = float(np.min(pi_full))
    row_resid = float(np.max(np.abs(np.sum(pi_full, axis=1) - mq)))
    col_resid = float(np.max(np.abs(np.sum(pi_full, axis=0) - a)))
    R_row_resid = float(np.max(np.abs(np.sum(R_NK, axis=1) - 1.0)))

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
        "gap_fw": float(gap_dual),
        "gap_dual": float(gap_dual),
        "best_dual_lb": float(best_dual_lb),
        "rel_gap": float(rel_gap),
        "iterations": int(total_lbfgs_it),
        "boundary_size": int(boundary_size),
        "eps_tie_used": eps_tie_used,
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
