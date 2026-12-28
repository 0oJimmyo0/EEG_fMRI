#!/usr/bin/env python3
"""PB-R2B common constants, moment objectives, gauge-fixed solver, and protocol checks.

Scope: WEAR development only (sbj_1..sbj_17), original uncorrected native and
PCA16 standardized teachers, PCA16 IMU student, 17 rotations, uniform
3m/10m/30m/all budgets, fixed lambda = 1/600.

Prior art:
  - Yuval & Rosset (2020), arXiv:2009.00606, Eq. 2 (semi-supervised ERM).
  - Yuval & Rosset (2023), arXiv:2302.09526 (mixed semi-supervised GLMs).
This implementation is a soft-target multiclass adaptation of prior work.
No silent clipping, projection, or estimator changes are performed.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PUBLIC_ROOT = os.path.join(REPO_ROOT, "acmmm", "paper_b")
PBR2B_STAGE_PUBLIC = os.path.join(PUBLIC_ROOT, "pbr2b")
for _p in (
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
import pbr1d_worker as DW  # noqa: E402
import pbr1e_common as E  # noqa: E402

PAPER_B_PRIVATE = A.PAPER_B_PRIVATE
PBR2B_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr2b")
PBR2A_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr2a")
PBR1A_PRIVATE = A.PRIVATE_ROOT
PBR1BR_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr1br")
PBR1C_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr1c")
PBR1CR_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr1cr")
PBR1E_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr1e")

PROTOCOL_PATH = os.path.join(PBR2B_STAGE_PUBLIC, "CMJ_PBR2B_PROTOCOL_FROZEN.json")
PBR2A_PROTOCOL_PATH = os.path.join(PUBLIC_ROOT, "pbr2a", "CMJ_PBR2A_PROTOCOL_FROZEN.json")
PBR2A_PROTOCOL_SHA = "3b6677bab798d0196b1aa644abece13f6653f738995695cf77ce3c35e0f7129e"

PARTICIPANTS = list(A.PARTICIPANTS)
SEEDS = list(A.SEEDS)  # [42, 1027, 3407, 67, 666]
N_ROTATIONS = int(A.N_ROTATIONS)  # 17
SHUFFLE_RNG_BASE = int(A.SHUFFLE_RNG_BASE)  # 2028
CONDITIONS = ["3m_uniform", "10m_uniform", "30m_uniform", "all_pair"]
TEACHERS = ["native", "pca16_standardized"]
STUDENT = "pca16"
PRIMARY_CONDITION = "10m_uniform"
PRIMARY_TEACHER = "native"
PRIMARY_STUDENT = "pca16"

NUM_CLASSES = 19
BACKGROUND_CLASS = 0
CONST_LAMBDA = 1.0 / 600.0
RANK_TRUNC = 3
ASSOC_RANKS = [1, 3, 8, 16]
ARMS = ["P", "SS", "MIX", "SHRINK", "RANK", "SHUFFLE"]
METRICS = [
    "macro_f1",
    "restricted_macro_f1",
    "pairwise_auroc",
    "balanced_accuracy",
    "restricted_balanced_accuracy",
    "accuracy",
    "background_recall",
    "nll",
    "restricted_nll",
    "brier",
    "foreground_vs_background_auroc",
    "foreground_vs_background_auprc",
]
DETERMINISTIC_ENV = dict(E.DETERMINISTIC_ENV)
BOOTSTRAP_DRAWS = 10000
SHARED_BOOTSTRAP_BASE = 20261234
SOLVER_GTOL = 1e-8
TOL_ATOL = 1e-8
TOL_RTOL = 1e-6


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
        raise FileNotFoundError(f"PB-R2B protocol missing: {PROTOCOL_PATH}")
    proto = load_json(PROTOCOL_PATH)
    if proto.get("status") != "FROZEN_BEFORE_SCORING":
        raise RuntimeError("PB-R2B protocol not frozen")
    for rel, sha in proto.get("pinned_code_sha256", {}).items():
        if sha256_file(os.path.join(REPO_ROOT, rel)) != sha:
            raise RuntimeError(f"pinned code hash mismatch: {rel}")
    if sha256_file(PBR2A_PROTOCOL_PATH) != PBR2A_PROTOCOL_SHA:
        raise RuntimeError("PB-R2A protocol hash mismatch")
    for rel, sha in proto.get("prerequisites", {}).get("historical_pbr2a_public_outputs_sha256", {}).items():
        p = os.path.join(REPO_ROOT, rel)
        if not os.path.isfile(p) or sha256_file(p) != sha:
            raise RuntimeError(f"historical PB-R2A public output changed: {rel}")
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


def compute_moments(X: np.ndarray, Q: np.ndarray):
    X = np.asarray(X, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    n = float(X.shape[0])
    mx = np.mean(X, axis=0)
    mq = np.mean(Q, axis=0)
    S = (Q - mq[None, :]).T @ (X - mx[None, :]) / n
    return mx, mq, S


def truncated_svd_rank(S: np.ndarray, rank: int) -> np.ndarray:
    S = np.asarray(S, dtype=np.float64)
    r = min(int(rank), min(S.shape))
    U, sv, Vt = np.linalg.svd(S, full_matrices=False)
    return (U[:, :r] * sv[:r][None, :]) @ Vt[:r, :]


def spectrum_stats(S: np.ndarray) -> dict:
    sv = np.linalg.svd(np.asarray(S, dtype=np.float64), compute_uv=False)
    sv2 = sv * sv
    denom = float(np.sum(sv2 * sv2))
    energy_er = float((np.sum(sv2) ** 2) / denom) if denom > 0.0 else 0.0
    ssum = float(np.sum(sv))
    if ssum > 0.0:
        p = sv[sv > 0.0] / ssum
        entropy_er = float(np.exp(-np.sum(p * np.log(p))))
    else:
        entropy_er = 0.0
    return {
        "singular_values": [float(x) for x in sv],
        "fro_norm": float(np.sqrt(np.sum(sv2))),
        "energy_effective_rank": energy_er,
        "entropy_effective_rank": entropy_er,
        "rank_positive_1e14": int(np.sum(sv > 1e-14)),
    }


def moment_obj_grad(
    W: np.ndarray,
    b: np.ndarray,
    Z_norm: np.ndarray,
    M: np.ndarray,
    mq: np.ndarray,
    lam: float,
    Z_norm2: np.ndarray | None = None,
    w_mix: float = 1.0,
):
    """Unified moment objective and exact gradient.

    When Z_norm2 is None:
      data = mean LSE(Z_norm W^T + b) - <W, M> - b^T mq
    When Z_norm2 is provided (MIX with weight w_mix on Z_norm and 1-w_mix on Z_norm2):
      data = w_mix * mean LSE(Z_norm W^T + b) + (1-w_mix) * mean LSE(Z_norm2 W^T + b) - <W, M> - b^T mq
    Total objective adds 0.5 * lam * ||W||_F^2 exactly once.
    """
    logits1 = Z_norm @ W.T + b[None, :]
    lse1 = row_logsumexp(logits1)
    P1 = softmax_np(logits1)
    n1 = float(Z_norm.shape[0])
    if Z_norm2 is None:
        data_lse = float(np.mean(lse1))
        EX = (P1.T @ Z_norm) / n1
        Ep = np.mean(P1, axis=0)
    else:
        logits2 = Z_norm2 @ W.T + b[None, :]
        lse2 = row_logsumexp(logits2)
        P2 = softmax_np(logits2)
        n2 = float(Z_norm2.shape[0])
        w1 = float(w_mix)
        w2 = 1.0 - w1
        data_lse = w1 * float(np.mean(lse1)) + w2 * float(np.mean(lse2))
        EX = w1 * (P1.T @ Z_norm) / n1 + w2 * (P2.T @ Z_norm2) / n2
        Ep = w1 * np.mean(P1, axis=0) + w2 * np.mean(P2, axis=0)
    obj = 0.5 * float(lam) * float(np.sum(W * W)) + data_lse - float(np.sum(W * M)) - float(np.dot(b, mq))
    gW = float(lam) * W + EX - M
    gb = Ep - mq
    return float(obj), gW, gb, Ep


def moment_hessian_gauge(
    W: np.ndarray,
    b: np.ndarray,
    Z_norm: np.ndarray,
    lam: float,
    Z_norm2: np.ndarray | None = None,
    w_mix: float = 1.0,
) -> np.ndarray:
    """Exact Hessian of moment_obj_grad wrt gauge-free (vec(W), b[:K-1])."""
    K, d = W.shape
    kk = K - 1
    dim_w = K * d

    def _part(Z):
        n = float(Z.shape[0])
        P = softmax_np(Z @ W.T + b[None, :])
        # H_WW[k,a,l,b] = (1/n) sum_n (delta_{kl} P_nk - P_nk P_nl) Z_na Z_nb
        # Efficient block assembly using einsum/matmul without O(n K^2 d^2) tensor
        # Diagonal blocks (k==l): Z^T diag(P[:,k]) Z / n
        # Off-diagonal (k,l): - (Z * sqrt... ) wait: (P[:,k] Z)^T (P[:,l] Z) / n
        H_WW = np.zeros((K, d, K, d), dtype=np.float64)
        for k in range(K):
            Zk = Z * P[:, k:k + 1]
            H_WW[k, :, k, :] = (Z.T @ Zk) / n
        # Subtract sum_n P_nk P_nl Z_na Z_nb / n via factorized matrix
        # Shape (n, K*d): wait for K=19,d=16, K*d=304 is small!
        PZ = (P[:, :, None] * Z[:, None, :]).reshape(Z.shape[0], dim_w)
        H_off = (PZ.T @ PZ) / n
        H_WW = H_WW.transpose(0, 1, 2, 3).reshape(dim_w, dim_w) - H_off
        # H_Wb[k,a,l] = (1/n) sum_n (delta_{kl} P_nk - P_nk P_nl) Z_na
        # = delta_{kl} (Z^T P[:,k])/n - (P[:,k]*Z)^T P[:,l]/n
        H_Wb = -((PZ.T @ P[:, :kk]) / n)
        for l in range(kk):
            H_Wb[l * d:(l + 1) * d, l] += (Z.T @ P[:, l]) / n
        # H_bb = mean(diag(P) - P P^T)[:kk,:kk]
        H_bb = (np.diag(np.mean(P, axis=0)) - (P.T @ P) / n)[:kk, :kk]
        return H_WW, H_Wb, H_bb

    if Z_norm2 is None:
        H_WW, H_Wb, H_bb = _part(Z_norm)
    else:
        w1 = float(w_mix)
        w2 = 1.0 - w1
        H1 = _part(Z_norm)
        H2 = _part(Z_norm2)
        H_WW = w1 * H1[0] + w2 * H2[0]
        H_Wb = w1 * H1[1] + w2 * H2[1]
        H_bb = w1 * H1[2] + w2 * H2[2]

    H_WW = H_WW + float(lam) * np.eye(dim_w, dtype=np.float64)
    H = np.block([[H_WW, H_Wb], [H_Wb.T, H_bb]])
    return 0.5 * (H + H.T)


def fit_moment_gauge(
    Z_norm: np.ndarray,
    M: np.ndarray,
    mq: np.ndarray,
    lam: float = CONST_LAMBDA,
    Z_norm2: np.ndarray | None = None,
    w_mix: float = 1.0,
    gtol: float = SOLVER_GTOL,
    lbfgs_maxiter: int = 500,
    newton_maxiter: int = 30,
) -> dict:
    """Minimize moment objective with inherited softmax-invariant gauge b[K-1] = 0.

    Uses L-BFGS-B followed by exact dense Hessian Newton polish with Armijo
    backtracking. Strict acceptance requires full gradient infinity norm <= gtol
    (including reconstructed last bias gradient). No silent clipping or projection.
    """
    Z_norm = np.asarray(Z_norm, dtype=np.float64)
    M = np.asarray(M, dtype=np.float64)
    mq = np.asarray(mq, dtype=np.float64)
    if Z_norm2 is not None:
        Z_norm2 = np.asarray(Z_norm2, dtype=np.float64)
    K, d = M.shape
    kk = K - 1
    dim_w = K * d

    prior = np.maximum(mq, 1e-12)
    b0 = np.concatenate([np.log(prior[:kk]) - math.log(float(prior[kk])), np.zeros(1, dtype=np.float64)])
    theta0 = np.concatenate([np.zeros(dim_w, dtype=np.float64), b0[:kk]])

    def unpack(theta):
        W = theta[:dim_w].reshape(K, d)
        b = np.concatenate([theta[dim_w:], np.zeros(1, dtype=np.float64)])
        return W, b

    def fg(theta):
        W, b = unpack(theta)
        obj, gW, gb, _ = moment_obj_grad(W, b, Z_norm, M, mq, lam, Z_norm2, w_mix)
        return obj, np.concatenate([gW.reshape(-1), gb[:kk]])

    res = minimize(
        fg,
        theta0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": int(lbfgs_maxiter), "maxfun": 50000, "ftol": 0.0, "gtol": 1e-10, "maxls": 50, "maxcor": 30},
    )
    theta = np.asarray(res.x, dtype=np.float64)
    W, b = unpack(theta)
    obj, gW, gb, Ep = moment_obj_grad(W, b, Z_norm, M, mq, lam, Z_norm2, w_mix)
    grad_full = np.concatenate([gW.reshape(-1), gb])
    gnorm_full = float(np.max(np.abs(grad_full)))
    newton_iters = 0
    ls_total = 0
    newton_status = "skipped_lbfgs_converged" if gnorm_full <= gtol else "running"

    if gnorm_full > gtol and np.all(np.isfinite(theta)):
        for it in range(int(newton_maxiter)):
            if gnorm_full <= gtol:
                newton_status = "converged"
                break
            newton_iters += 1
            grad_free = np.concatenate([gW.reshape(-1), gb[:kk]])
            H = moment_hessian_gauge(W, b, Z_norm, lam, Z_norm2, w_mix)
            try:
                step = np.linalg.solve(H, -grad_free)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(H, -grad_free, rcond=None)[0]
            slope = float(np.dot(grad_free, step))
            if (not math.isfinite(slope)) or slope >= 0.0 or (not np.all(np.isfinite(step))):
                # Tiny ridge fallback on singular bias block only if needed for descent
                H_reg = H + 1e-12 * np.eye(H.shape[0])
                try:
                    step = np.linalg.solve(H_reg, -grad_free)
                except np.linalg.LinAlgError:
                    step = -grad_free
                slope = float(np.dot(grad_free, step))
                if (not math.isfinite(slope)) or slope >= 0.0 or (not np.all(np.isfinite(step))):
                    step = -grad_free
                    slope = -float(np.dot(grad_free, grad_free))
            alpha = 1.0
            accepted = False
            for _ in range(55):
                ls_total += 1
                theta_try = theta + alpha * step
                if not np.all(np.isfinite(theta_try)):
                    alpha *= 0.5
                    continue
                W_try, b_try = unpack(theta_try)
                obj_try, gW_try, gb_try, Ep_try = moment_obj_grad(
                    W_try, b_try, Z_norm, M, mq, lam, Z_norm2, w_mix
                )
                if math.isfinite(obj_try) and obj_try <= obj + 1e-4 * alpha * slope + 1e-13 * max(1.0, abs(obj)):
                    theta, W, b, obj, gW, gb, Ep = theta_try, W_try, b_try, obj_try, gW_try, gb_try, Ep_try
                    grad_full = np.concatenate([gW.reshape(-1), gb])
                    gnorm_full = float(np.max(np.abs(grad_full)))
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                newton_status = "line_search_failed"
                break
        if gnorm_full <= gtol:
            newton_status = "converged"
        elif newton_status == "running":
            newton_status = "maxiter_reached"

    converged = bool(math.isfinite(obj) and math.isfinite(gnorm_full) and gnorm_full <= gtol)
    return {
        "W": W,
        "b": b,
        "objective": float(obj),
        "grad_inf_norm": float(gnorm_full),
        "gradW_inf_norm": float(np.max(np.abs(gW))),
        "gradb_inf_norm": float(np.max(np.abs(gb))),
        "marginal_residual_inf": float(np.max(np.abs(Ep - mq))),
        "W_fro_norm": float(np.linalg.norm(W, "fro")),
        "W_spectral_norm": float(np.linalg.norm(W, 2)),
        "b_inf_norm": float(np.max(np.abs(b))),
        "converged": converged,
        "lbfgs_nit": int(res.nit),
        "lbfgs_nfev": int(res.nfev),
        "lbfgs_status": int(res.status),
        "lbfgs_message": str(res.message),
        "newton_iterations": int(newton_iters),
        "newton_ls_total": int(ls_total),
        "newton_status": newton_status,
    }


def tie_aware_auc(scores: np.ndarray, positive_mask: np.ndarray):
    scores = np.asarray(scores, dtype=np.float64)
    pos = np.asarray(positive_mask, dtype=bool)
    n_pos = int(np.sum(pos))
    n_neg = int(scores.shape[0] - n_pos)
    if n_pos <= 0 or n_neg <= 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(scores.shape[0], dtype=np.float64)
    i = 0
    while i < scores.shape[0]:
        j = i + 1
        while j < scores.shape[0] and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        i = j
    pos_rank_sum = float(np.sum(ranks[pos]))
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg))


def compute_pairwise_auroc(y_true: np.ndarray, logits: np.ndarray):
    y = np.asarray(y_true, dtype=np.int64)
    z = np.asarray(logits, dtype=np.float64)
    aucs = []
    for a in range(1, NUM_CLASSES):
        for b in range(a + 1, NUM_CLASSES):
            mask = (y == a) | (y == b)
            pos = y[mask] == a
            n_pos = int(np.sum(pos))
            n_neg = int(pos.size - n_pos)
            if n_pos <= 0 or n_neg <= 0:
                continue
            auc = tie_aware_auc(z[mask, a] - z[mask, b], pos)
            if auc is not None:
                aucs.append(auc)
    return float(np.mean(aucs)) if aucs else None, len(aucs)


def compute_eval_metrics(y_true: np.ndarray, logits: np.ndarray) -> dict:
    rec = DW.compute_arm_metrics(y_true, logits)
    pw_auc, n_pairs = compute_pairwise_auroc(y_true, logits)
    rec["pairwise_auroc"] = pw_auc
    rec["pairwise_valid_pairs"] = int(n_pairs)
    return rec


def shared_bootstrap_indices(base: int = SHARED_BOOTSTRAP_BASE) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(base)])))
    return rng.integers(0, len(PARTICIPANTS), size=(BOOTSTRAP_DRAWS, len(PARTICIPANTS)), dtype=np.int64)
