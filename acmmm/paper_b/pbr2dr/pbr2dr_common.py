#!/usr/bin/env python3
"""PB-R2D-R common constants and strictly repaired barycentric projection solver.

Official mathematical reference:
  Gozlan & Juillet (2018/2020), "On a Mixture of Brenier and Strassen Theorems",
  arXiv:1808.02681.

Keeps the exact original unregularized quadratic objective and exact frozen
qualification tolerances unchanged:
  - row_marginal_max_resid <= 1e-10
  - col_marginal_max_resid <= 1e-10
  - R_row_sum_max_resid    <= 1e-10
  - min_pi                 >= -1e-10
  - gap_dual_signed <= max(1e-6, 1e-5 * obj)  (or obj <= 1e-14)
  - gap_dual_signed >= -1e-9 (flags any invalid dual lower bound!)

Improves only numerical solver accuracy via adaptive tau continuation (down to
2e-11), early stopping once all strict checks pass, accurate log-domain IPFP
marginal balancing ending on exact column normalization, and best feasible
primal retention. Zero entropy penalty, zero silent clipping, zero relaxation.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PUBLIC_ROOT = os.path.join(REPO_ROOT, "acmmm", "paper_b")
PBR2DR_STAGE_PUBLIC = os.path.join(PUBLIC_ROOT, "pbr2dr")
for _p in (
    os.path.join(PUBLIC_ROOT, "pbr2d"),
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
import pbr2d_common as D  # noqa: E402

PAPER_B_PRIVATE = A.PAPER_B_PRIVATE
PBR2DR_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr2dr")
PBR2D_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr2d")
PBR2C_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr2c")
PBR2B_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr2b")
PBR2A_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr2a")
PBR1A_PRIVATE = A.PRIVATE_ROOT
PBR1BR_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr1br")
PBR1C_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr1c")
PBR1CR_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr1cr")

PROTOCOL_PATH = os.path.join(PBR2DR_STAGE_PUBLIC, "CMJ_PBR2DR_PROTOCOL_FROZEN.json")
PBR2D_PROTOCOL_PATH = os.path.join(PUBLIC_ROOT, "pbr2d", "CMJ_PBR2D_PROTOCOL_FROZEN.json")
PBR2D_PROTOCOL_SHA = "6b3ed2286d71382f19960a014fbe8a3e49eec2f38c3111951b586fecf84b501c"

PARTICIPANTS = list(A.PARTICIPANTS)
SEEDS = list(A.SEEDS)
N_ROTATIONS = int(A.N_ROTATIONS)
CONDITIONS = ["3m_uniform", "10m_uniform"]
TEACHERS = ["native", "pca16_standardized"]
STUDENT = "pca16"
PRIMARY_CONDITION = "10m_uniform"
PRIMARY_TEACHER = "native"
ARMS = ["P", "P-HIST", "P-STRONG", "P-SMOOTH", "SS", "MIX", "NULL-MIX", "BARY", "BARY-MIX"]
METRICS = list(D.METRICS)
NUM_CLASSES = 19
CONST_LAMBDA = 1.0 / 600.0
STRONG_LAMBDA = 1.0 / 60.0
DETERMINISTIC_ENV = dict(E.DETERMINISTIC_ENV)
BOOTSTRAP_DRAWS = 10000
SHARED_BOOTSTRAP_BASE = 20261248

# Unchanged frozen tolerances from PB-R2D
QUAL_FEAS_TOL = 1e-10
QUAL_REL_GAP_TOL = 1e-5
QUAL_ABS_GAP_TOL = 1e-6
INVALID_DUAL_TOL = -1e-9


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
        raise FileNotFoundError(f"PB-R2D-R protocol missing: {PROTOCOL_PATH}")
    proto = load_json(PROTOCOL_PATH)
    if proto.get("status") != "FROZEN_BEFORE_SCORING":
        raise RuntimeError("PB-R2D-R protocol not frozen")
    for rel, sha in proto.get("pinned_code_sha256", {}).items():
        if sha256_file(os.path.join(REPO_ROOT, rel)) != sha:
            raise RuntimeError(f"pinned code hash mismatch: {rel}")
    if sha256_file(PBR2D_PROTOCOL_PATH) != PBR2D_PROTOCOL_SHA:
        raise RuntimeError("PB-R2D protocol hash mismatch")
    for rel, sha in proto.get("prerequisites", {}).get("historical_pbr2d_public_outputs_sha256", {}).items():
        p = os.path.join(REPO_ROOT, rel)
        if not os.path.isfile(p) or sha256_file(p) != sha:
            raise RuntimeError(f"historical PB-R2D output changed: {rel}")
    if check_env and numerical_environment() != DETERMINISTIC_ENV:
        raise RuntimeError(f"deterministic BLAS/NumPy env mismatch: {numerical_environment()}")
    return proto


def check_projection_strict(proj_rec: dict) -> dict:
    """Apply ALL strict PB-R2D-R qualification checks to a projection record."""
    row_ok = proj_rec["row_marginal_max_resid"] <= QUAL_FEAS_TOL
    col_ok = proj_rec["col_marginal_max_resid"] <= QUAL_FEAS_TOL
    r_ok = proj_rec["R_row_sum_max_resid"] <= QUAL_FEAS_TOL
    neg_ok = proj_rec["min_pi"] >= -QUAL_FEAS_TOL
    gap_signed = proj_rec.get("gap_dual_signed", proj_rec.get("gap_dual", proj_rec.get("gap_fw")))
    dual_valid = bool(gap_signed is not None and gap_signed >= INVALID_DUAL_TOL)
    obj = proj_rec["obj_final"]
    gap_ok = bool(dual_valid and (gap_signed <= max(QUAL_ABS_GAP_TOL, QUAL_REL_GAP_TOL * obj) or obj <= 1e-14))
    return {
        "row_ok": bool(row_ok),
        "col_ok": bool(col_ok),
        "R_row_ok": bool(r_ok),
        "nonneg_ok": bool(neg_ok),
        "dual_valid": bool(dual_valid),
        "gap_ok": bool(gap_ok),
        "qualified": bool(row_ok and col_ok and r_ok and neg_ok and dual_valid and gap_ok),
    }


def _log_ipfp_balance(logK: np.ndarray, mq_act: np.ndarray, a: np.ndarray, max_iter: int = 30000, tol: float = 1e-12):
    """Log-domain IPFP balancing ending with exact column normalization."""
    K_act, N = logK.shape
    log_u = np.zeros(K_act, dtype=np.float64)
    log_v = np.zeros(N, dtype=np.float64)
    log_a = np.log(a)
    log_mq = np.log(mq_act)
    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        # Row scaling to exact mq_act
        z2 = logK + log_v[None, :]
        mz2 = np.max(z2, axis=1)
        log_u = log_mq - (mz2 + np.log(np.sum(np.exp(z2 - mz2[:, None]), axis=1)))
        # Column scaling to exact a (LAST step guarantees R_row_sum ~ 1e-15!)
        z = logK + log_u[:, None]
        mz = np.max(z, axis=0)
        log_v = log_a - (mz + np.log(np.sum(np.exp(z - mz[None, :]), axis=0)))
        if it == 1 or it % 100 == 0 or it == max_iter:
            pi_t = np.exp(logK + log_u[:, None] + log_v[None, :])
            re = float(np.max(np.abs(np.sum(pi_t, axis=1) - mq_act)))
            ce = float(np.max(np.abs(np.sum(pi_t, axis=0) - a)))
            rr = float(np.max(np.abs(np.sum(pi_t / a[None, :], axis=0) - 1.0)))
            if max(re, ce, rr) <= tol:
                break
    return np.exp(logK + log_u[:, None] + log_v[None, :]), iters


def solve_barycentric_strict(
    U: np.ndarray,
    mq: np.ndarray,
    S_cross: np.ndarray,
    a: np.ndarray | None = None,
    theta_init: np.ndarray | None = None,
) -> dict:
    """Adaptive-continuation exact unregularized barycentric projection solver.

    Checks strict feasibility (incl. R_row_sum <= 1e-10) and signed unregularized
    primal-dual gap (<= max(1e-6, 1e-5 * obj)) after tightening stages; stops early
    as soon as ALL strict checks pass. Retains best strictly feasible primal coupling.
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

    active_idx = np.flatnonzero(mq > 0.0)
    zero_idx = np.flatnonzero(mq <= 0.0)
    mq_act = mq[active_idx].copy()
    mq_act = mq_act / float(np.sum(mq_act))
    K_act = active_idx.size
    mu_u = a @ U
    C_tgt = mu_u[None, :] + S_cross[active_idx, :] / mq_act[:, None]
    obj_init = float(np.sum(mq_act * np.sum((mu_u[None, :] - C_tgt) ** 2, axis=1)))

    dim_v = K_act * d
    kk = K_act - 1
    u_scale = max(1.0, float(np.std(U)))

    def dual_smooth_neg(theta, tau):
        V = theta[:dim_v].reshape(K_act, d)
        psi = np.concatenate([theta[dim_v:], np.zeros(1, dtype=np.float64)])
        M = 2.0 * (V @ U.T) - psi[:, None]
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

    theta = np.zeros(dim_v + kk, dtype=np.float64) if theta_init is None else np.asarray(theta_init, dtype=np.float64).copy()
    best_dual_lb = -float("inf")
    total_lbfgs_it = 0
    total_ipfp_it = 0
    best_sol = None
    tau_used = None

    # Continuation schedule extending down to 2e-11 for stubborn cells; early-exit once strictly qualified!
    taus = [u_scale * t for t in (1.0, 2e-1, 5e-2, 1e-2, 2e-3, 5e-4, 1e-4, 2e-5, 5e-6, 1e-6, 2e-7, 5e-8, 1e-8, 2e-9, 5e-10, 1e-10, 2e-11)]
    check_stage_taus = {1e-7, 5e-8, 1e-8, 2e-9, 5e-10, 1e-10, 2e-11}

    for tau in taus:
        res = minimize(
            dual_smooth_neg,
            theta,
            args=(tau,),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 1500, "ftol": 0.0, "gtol": 1e-13, "maxcor": 60},
        )
        theta = np.asarray(res.x, dtype=np.float64)
        total_lbfgs_it += int(res.nit)
        V_cur = theta[:dim_v].reshape(K_act, d)
        psi_cur = np.concatenate([theta[dim_v:], np.zeros(1, dtype=np.float64)])
        d_val, M_cur = exact_dual_val(V_cur, psi_cur)
        if d_val > best_dual_lb:
            best_dual_lb = d_val

        # Evaluate exact balanced primal at checkpoint stages
        if (tau / u_scale) <= 2e-8 or tau == taus[-1]:
            mn_c = np.min(M_cur, axis=0, keepdims=True)
            logK = -(M_cur - mn_c) / tau
            pi_act, ip_it = _log_ipfp_balance(logK, mq_act, a, max_iter=30000, tol=1e-12)
            total_ipfp_it += ip_it
            u_bar = (pi_act @ U) / mq_act[:, None]
            diff = u_bar - C_tgt
            obj = float(np.sum(mq_act * np.sum(diff * diff, axis=1)))
            gap_signed = float(obj - best_dual_lb)
            rel_gap = float(gap_signed / max(obj, 1e-8))
            pi_full = np.zeros((K, N), dtype=np.float64)
            pi_full[active_idx, :] = pi_act
            R_NK = (pi_full / a[None, :]).T
            rec = {
                "obj_final": obj,
                "gap_dual_signed": gap_signed,
                "gap_dual": max(0.0, gap_signed),
                "gap_fw": max(0.0, gap_signed),
                "best_dual_lb": float(best_dual_lb),
                "rel_gap": rel_gap,
                "min_pi": float(np.min(pi_full)),
                "row_marginal_max_resid": float(np.max(np.abs(np.sum(pi_full, axis=1) - mq))),
                "col_marginal_max_resid": float(np.max(np.abs(np.sum(pi_full, axis=0) - a))),
                "R_row_sum_max_resid": float(np.max(np.abs(np.sum(R_NK, axis=1) - 1.0))),
            }
            chk = check_projection_strict(rec)
            # Keep best feasible solution (prefer strictly qualified, else smallest gap)
            if best_sol is None or (chk["qualified"] and not best_sol["checks"]["qualified"]) or (
                chk["qualified"] == best_sol["checks"]["qualified"]
                and chk["R_row_ok"] >= best_sol["checks"]["R_row_ok"]
                and gap_signed < best_sol["rec"]["gap_dual_signed"]
            ):
                best_sol = {"pi": pi_full, "R": R_NK, "rec": rec, "checks": chk, "tau": float(tau)}
            if chk["qualified"]:
                tau_used = float(tau)
                break

    pi_full = best_sol["pi"]
    R_NK = best_sol["R"]
    rec = best_sol["rec"]
    chk = best_sol["checks"]
    S_repaired = (R_NK * a[:, None]).T @ U - np.outer(mq, mu_u)
    s_orig_fro = float(np.linalg.norm(S_cross, "fro"))
    s_rep_fro = float(np.linalg.norm(S_repaired, "fro"))
    s_cos = float(np.sum(S_cross * S_repaired) / (s_orig_fro * s_rep_fro)) if (s_orig_fro > 1e-15 and s_rep_fro > 1e-15) else None

    return {
        "pi": pi_full,
        "R": R_NK,
        "zero_mass_classes": [int(k) for k in zero_idx],
        "obj_init": float(obj_init),
        **rec,
        "checks": chk,
        "qualified": bool(chk["qualified"]),
        "converged": bool(chk["gap_ok"]),
        "iterations": int(total_lbfgs_it),
        "ipfp_iters_total": int(total_ipfp_it),
        "tau_final_used": float(best_sol["tau"]),
        "S_orig_fro": s_orig_fro,
        "S_repaired_fro": s_rep_fro,
        "S_fro_retention_ratio": float(s_rep_fro / s_orig_fro) if s_orig_fro > 1e-15 else None,
        "S_cosine_alignment": s_cos,
        "S_rel_err_fro": float(np.linalg.norm(S_repaired - S_cross, "fro") / max(s_orig_fro, 1e-15)),
        "wall_s": float(time.perf_counter() - t0),
    }


def eval_student_metrics(y_true: np.ndarray, logits: np.ndarray) -> dict:
    return D.eval_student_metrics(y_true, logits)


def shared_bootstrap_indices(base: int = SHARED_BOOTSTRAP_BASE) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(base)])))
    return rng.integers(0, len(PARTICIPANTS), size=(BOOTSTRAP_DRAWS, len(PARTICIPANTS)), dtype=np.int64)
