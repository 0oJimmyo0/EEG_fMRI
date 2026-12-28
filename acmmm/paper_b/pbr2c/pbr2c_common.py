#!/usr/bin/env python3
"""PB-R2C common constants, moment incompatibility certificates, and helpers.

Scope: WEAR development only (sbj_1..sbj_17), PB-R2B existing fits (original
uncorrected native and pca16_standardized teachers, pca16 IMU student, 17
rotations, uniform 3m/10m/30m/all budgets, fixed lambda = 1/600, inherited
seeds [42, 1027, 3407, 67, 666]). Exploratory diagnostic stage (R2B outcomes
already exposed). No new model training, no target-label optimization, no
sealed data or sbj_0.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys

import numpy as np
from scipy.special import lambertw

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PUBLIC_ROOT = os.path.join(REPO_ROOT, "acmmm", "paper_b")
PBR2C_STAGE_PUBLIC = os.path.join(PUBLIC_ROOT, "pbr2c")
for _p in (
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

PAPER_B_PRIVATE = A.PAPER_B_PRIVATE
PBR2C_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr2c")
PBR2B_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr2b")
PBR2A_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr2a")
PBR1A_PRIVATE = A.PRIVATE_ROOT
PBR1BR_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr1br")
PBR1C_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr1c")
PBR1CR_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr1cr")

PROTOCOL_PATH = os.path.join(PBR2C_STAGE_PUBLIC, "CMJ_PBR2C_PROTOCOL_FROZEN.json")
PBR2B_PROTOCOL_PATH = os.path.join(PUBLIC_ROOT, "pbr2b", "CMJ_PBR2B_PROTOCOL_FROZEN.json")
PBR2B_PROTOCOL_SHA = "555bb22fe1121da725d96657f51bef3f5949b8216cb02b3e0198784cfbb19732"

PARTICIPANTS = list(A.PARTICIPANTS)
SEEDS = list(A.SEEDS)
N_ROTATIONS = int(A.N_ROTATIONS)
SHUFFLE_RNG_BASE = int(A.SHUFFLE_RNG_BASE)
CONDITIONS = ["3m_uniform", "10m_uniform", "30m_uniform", "all_pair"]
TEACHERS = ["native", "pca16_standardized"]
STUDENT = "pca16"
ARMS = ["P", "SS", "MIX", "SHRINK", "RANK", "SHUFFLE"]
NUM_CLASSES = 19
CONST_LAMBDA = 1.0 / 600.0
RANK_TRUNC = 3
DETERMINISTIC_ENV = dict(E.DETERMINISTIC_ENV)

GAP_BOUND_LOGK = float(math.log(NUM_CLASSES))
GAP_BOUND_LAMBERTW = float(np.real(lambertw((NUM_CLASSES - 1.0) / math.e)))
NORM_THRESH_LOGK = float(math.sqrt(GAP_BOUND_LOGK / CONST_LAMBDA))
NORM_THRESH_LAMBERTW = float(math.sqrt(GAP_BOUND_LAMBERTW / CONST_LAMBDA))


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
        raise FileNotFoundError(f"PB-R2C protocol missing: {PROTOCOL_PATH}")
    proto = load_json(PROTOCOL_PATH)
    if proto.get("status") != "FROZEN_BEFORE_SCORING":
        raise RuntimeError("PB-R2C protocol not frozen")
    for rel, sha in proto.get("pinned_code_sha256", {}).items():
        if sha256_file(os.path.join(REPO_ROOT, rel)) != sha:
            raise RuntimeError(f"pinned code hash mismatch: {rel}")
    if sha256_file(PBR2B_PROTOCOL_PATH) != PBR2B_PROTOCOL_SHA:
        raise RuntimeError("PB-R2B protocol hash mismatch")
    for rel, sha in proto.get("prerequisites", {}).get("historical_pbr2b_public_outputs_sha256", {}).items():
        p = os.path.join(REPO_ROOT, rel)
        if not os.path.isfile(p) or sha256_file(p) != sha:
            raise RuntimeError(f"historical PB-R2B output changed: {rel}")
    if check_env and numerical_environment() != DETERMINISTIC_ENV:
        raise RuntimeError(f"deterministic BLAS/NumPy env mismatch: {numerical_environment()}")
    return proto


def softmax_np(Z: np.ndarray) -> np.ndarray:
    z = np.asarray(Z, dtype=np.float64)
    m = np.max(z, axis=1, keepdims=True)
    e = np.exp(z - m)
    return e / np.sum(e, axis=1, keepdims=True)


def row_logsumexp(Z: np.ndarray) -> np.ndarray:
    z = np.asarray(Z, dtype=np.float64)
    m = np.max(z, axis=1, keepdims=True)
    return m[:, 0] + np.log(np.sum(np.exp(z - m), axis=1))


def gap_bound_logk(K: int) -> float:
    return float(math.log(K))


def gap_bound_lambertw(K: int) -> float:
    if K <= 1:
        return 0.0
    return float(np.real(lambertw((K - 1.0) / math.e)))


def compute_certificate(
    W: np.ndarray,
    b: np.ndarray,
    U_supp: np.ndarray,
    a_weights: np.ndarray,
    M: np.ndarray,
    mq: np.ndarray,
    lam: float = CONST_LAMBDA,
) -> dict:
    """Compute direct dual certificate D, exact gradient identity, and norm bounds.

    D(W, b) = <W, M> + b . mq - sum_j a_j max_k (W u_j + b)_k.
    D(W, b) > 0 proves incompatibility of (M, mq) with weighted support (U_supp, a_weights).
    """
    W = np.asarray(W, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    U_supp = np.asarray(U_supp, dtype=np.float64)
    a = np.asarray(a_weights, dtype=np.float64)
    M = np.asarray(M, dtype=np.float64)
    mq = np.asarray(mq, dtype=np.float64)
    K = W.shape[0]

    logits = U_supp @ W.T + b[None, :]
    z_max = np.max(logits, axis=1)
    p = softmax_np(logits)
    p_dot_z = np.sum(p * logits, axis=1)
    gap_rows = z_max - p_dot_z
    mean_gap = float(np.dot(a, gap_rows))
    max_row_gap = float(np.max(gap_rows))
    mean_zmax = float(np.dot(a, z_max))

    w_dot_m = float(np.sum(W * M))
    b_dot_mq = float(np.dot(b, mq))
    D = w_dot_m + b_dot_mq - mean_zmax

    # Gradients of 0.5*lam*||W||_F^2 + sum a_j LSE(z_j) - <W,M> - b.mq
    gW = float(lam) * W + (p * a[:, None]).T @ U_supp - M
    gb = (a @ p) - mq
    w_dot_gw = float(np.sum(W * gW))
    b_dot_gb = float(np.dot(b, gb))
    w_fro2 = float(np.sum(W * W))
    w_fro = math.sqrt(w_fro2)
    b_l2 = float(np.linalg.norm(b))
    gW_fro = float(np.linalg.norm(gW, "fro"))
    gb_l2 = float(np.linalg.norm(gb))
    gW_inf = float(np.max(np.abs(gW)))
    gb_inf = float(np.max(np.abs(gb)))
    grad_inf = max(gW_inf, gb_inf)

    D_from_identity = float(lam) * w_fro2 - mean_gap - w_dot_gw - b_dot_gb
    identity_err = abs(D - D_from_identity)

    # Conservative residual upper bound on |<W,gW> + b.gb|
    res_cs = w_fro * gW_fro + b_l2 * gb_l2
    res_signed = w_dot_gw + b_dot_gb

    # Floating-point rounding margin for direct D
    scale_D = abs(w_dot_m) + abs(b_dot_mq) + float(np.dot(a, np.abs(z_max)))
    round_tol = 1e-12 * max(1.0, scale_D)

    g_logk = gap_bound_logk(K)
    g_lw = gap_bound_lambertw(K)

    cert_logk_exact = float(lam) * w_fro2 - g_logk - res_signed
    cert_lw_exact = float(lam) * w_fro2 - g_lw - res_signed
    cert_logk_adj = float(lam) * w_fro2 - g_logk - res_cs
    cert_lw_adj = float(lam) * w_fro2 - g_lw - res_cs

    return {
        "D_direct": float(D),
        "D_identity": float(D_from_identity),
        "identity_abs_err": float(identity_err),
        "round_tol": float(round_tol),
        "D_margin_adj": float(D - round_tol),
        "certified_incompatible_direct": bool(D > round_tol),
        "certified_incompatible_logk_adj": bool(cert_logk_adj > round_tol),
        "certified_incompatible_lambertw_adj": bool(cert_lw_adj > round_tol),
        "cert_logk_exact_resid": float(cert_logk_exact),
        "cert_lw_exact_resid": float(cert_lw_exact),
        "cert_logk_adj_cs": float(cert_logk_adj),
        "cert_lw_adj_cs": float(cert_lw_adj),
        "mean_softmax_gap": float(mean_gap),
        "max_row_softmax_gap": float(max_row_gap),
        "W_fro": float(w_fro),
        "W_fro2": float(w_fro2),
        "b_inf": float(np.max(np.abs(b))),
        "b_l2": float(b_l2),
        "grad_inf": float(grad_inf),
        "gradW_fro": float(gW_fro),
        "gradb_l2": float(gb_l2),
        "residual_signed": float(res_signed),
        "residual_cauchy_schwarz": float(res_cs),
        "weight_sum_err": float(abs(np.sum(a) - 1.0)),
        "mq_sum_err": float(abs(np.sum(mq) - 1.0)),
    }


def unclipped_and_clipped_nll(y_true: np.ndarray, logits: np.ndarray) -> dict:
    """Compute stable unclipped NLL = mean(logsumexp(z) - z_y) and historical 1e-12 floor NLL."""
    y = np.asarray(y_true, dtype=np.int64)
    z = np.asarray(logits, dtype=np.float64)
    idx = np.arange(y.size)
    lse = row_logsumexp(z)
    nll_unclipped = float(np.mean(lse - z[idx, y]))
    p = softmax_np(z)
    p_true = p[idx, y]
    nll_clipped = float(-np.mean(np.log(np.maximum(p_true, 1e-12))))
    frac_floored = float(np.mean(p_true < 1e-12))
    return {
        "nll_unclipped": nll_unclipped,
        "nll_clipped_1e12": nll_clipped,
        "nll_floor_diff": float(nll_unclipped - nll_clipped),
        "fraction_floored_1e12": frac_floored,
        "min_true_prob": float(np.min(p_true)),
    }
