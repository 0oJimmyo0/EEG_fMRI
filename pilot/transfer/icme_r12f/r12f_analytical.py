#!/usr/bin/env python3
"""ICME-R12F analytical operators and Gaussian quadratic/bilinear moments.

Fixed-denominator, zero-mean Gaussian results are exact conditional on the
design/operator. Nonzero-mean formulas are provided for known-signal
discrimination; estimated/random normalization denominators are not asserted
to obey fixed-denominator identities (see B derivations).
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np


# ---------------- general Gaussian quadratic/linear moments ----------------

def quad_form_moments(C: np.ndarray, Sigma: np.ndarray, mu: np.ndarray | None = None) -> tuple[float, float]:
    """Mean and variance of y^T C y for y~N(mu, Sigma); C symmetric."""
    C = np.asarray(C, dtype=np.float64)
    Sigma = np.asarray(Sigma, dtype=np.float64)
    if mu is None:
        M = C @ Sigma
        mean = float(np.trace(M))
        var = float(2.0 * np.trace(M @ M))  # 2 tr(C Sigma C Sigma)
        return mean, var
    mu = np.asarray(mu, dtype=np.float64)
    M = C @ Sigma
    mean = float(mu @ C @ mu + np.trace(M))
    # Var = 4 mu^T C Sigma C mu + 2 tr(C Sigma C Sigma)
    var = float(4.0 * (mu @ (C @ Sigma @ (C @ mu))) + 2.0 * np.trace(M @ M))
    return mean, var


def cross_quad_moments(C1: np.ndarray, C2: np.ndarray, Sigma: np.ndarray,
                       mu: np.ndarray | None = None) -> float:
    """Cov(y^T C1 y, y^T C2 y) for Gaussian y~N(mu, Sigma)."""
    C1 = np.asarray(C1, dtype=np.float64); C2 = np.asarray(C2, dtype=np.float64)
    Sigma = np.asarray(Sigma, dtype=np.float64)
    M = C1 @ Sigma @ C2 @ Sigma
    cov = float(2.0 * np.trace(M))
    if mu is not None:
        mu = np.asarray(mu, dtype=np.float64)
        cov += float(4.0 * (mu @ (C1 @ Sigma @ (C2 @ mu))))
    return cov


def linear_quad_cov(v: np.ndarray, C: np.ndarray, Sigma: np.ndarray,
                    mu: np.ndarray | None = None) -> float:
    """Cov(v^T y, y^T C y) for Gaussian y~N(mu,Sigma) (C symmetric)."""
    if mu is None:
        return 0.0
    v = np.asarray(v, dtype=np.float64); mu = np.asarray(mu, dtype=np.float64)
    return float(2.0 * (v @ (Sigma @ (C @ mu))))


def energy_moments_rois(C: np.ndarray, covs_y: Sequence[np.ndarray],
                        weights: Sequence[float], means_y: Sequence[np.ndarray] | None = None
                        ) -> tuple[float, float]:
    """Moments of sum_r weights[r] * y_r^T C y_r with independent ROI y_r.

    weights should already include 1/(q V_r). For q independent identically
    distributed ROIs and V=1, weights = 1/q each.
    """
    C = np.asarray(C, dtype=np.float64)
    q = len(covs_y)
    if len(weights) != q:
        raise ValueError("weights/covs length mismatch")
    mean = 0.0
    var = 0.0
    for r in range(q):
        w = float(weights[r])
        Sy = np.asarray(covs_y[r], dtype=np.float64)
        mu = None if means_y is None else np.asarray(means_y[r], dtype=np.float64)
        m, v = quad_form_moments(C, Sy, mu)
        mean += w * m
        var += (w * w) * v
    return float(mean), float(var)


def cross_energy_rois(C1: np.ndarray, C2: np.ndarray, covs_y: Sequence[np.ndarray],
                      weights1: Sequence[float], weights2: Sequence[float],
                      means_y: Sequence[np.ndarray] | None = None) -> float:
    q = len(covs_y)
    cov = 0.0
    for r in range(q):
        mu = None if means_y is None else np.asarray(means_y[r], dtype=np.float64)
        cov += float(weights1[r]) * float(weights2[r]) * cross_quad_moments(
            C1, C2, np.asarray(covs_y[r], dtype=np.float64), mu)
    return float(cov)


def alignment_moments_rois(L: np.ndarray, covs_y: Sequence[np.ndarray],
                           covs_e: Sequence[np.ndarray], alphas: Sequence[float],
                           means_y: Sequence[np.ndarray] | None = None,
                           means_e: Sequence[np.ndarray] | None = None
                           ) -> tuple[float, float]:
    """Moments of sum_r alpha_r * e_r^T L y_r for independent train/eval ROIs.

    e_r independent of y_r, zero-mean Gaussian unless means supplied. L maps
    training-target coordinates to evaluation predictions.
    """
    L = np.asarray(L, dtype=np.float64)
    q = len(covs_y)
    mean = 0.0
    var = 0.0
    for r in range(q):
        a = float(alphas[r])
        Sy = np.asarray(covs_y[r], dtype=np.float64)
        Se = np.asarray(covs_e[r], dtype=np.float64)
        mu_y = None if means_y is None else np.asarray(means_y[r], dtype=np.float64)
        mu_e = None if means_e is None else np.asarray(means_e[r], dtype=np.float64)
        # x = L y; mean_x, cov_x
        if mu_y is None:
            mux = np.zeros(L.shape[0], dtype=np.float64)
        else:
            mux = L @ mu_y
        Lx = L @ Sy
        cov_x = Lx @ L.T
        if mu_e is None:
            mue = np.zeros(L.shape[0], dtype=np.float64)
        else:
            mue = mu_e
        mean += a * float(mue @ mux)
        # Var(e^T x) = mu_e^T Σ_x mu_e + mu_x^T Σ_e mu_x + tr(Σ_e Σ_x)
        v = float(mue @ (cov_x @ mue) + mux @ (Se @ mux) + np.sum(Se * cov_x.T))
        var += (a * a) * v
    return float(mean), float(var)


def cross_alignment_rois(L1: np.ndarray, L2: np.ndarray,
                         covs_y: Sequence[np.ndarray], covs_e: Sequence[np.ndarray],
                         alphas1: Sequence[float], alphas2: Sequence[float]) -> float:
    """Zero-mean independent train/eval covariance of two alignment contrasts."""
    L1 = np.asarray(L1, dtype=np.float64); L2 = np.asarray(L2, dtype=np.float64)
    cov = 0.0
    for r in range(len(covs_y)):
        Sy = np.asarray(covs_y[r], dtype=np.float64)
        Se = np.asarray(covs_e[r], dtype=np.float64)
        # tr(L1^T Se L2 Sy)
        t = np.trace(L1.T @ Se @ (L2 @ Sy))
        cov += float(alphas1[r]) * float(alphas2[r]) * float(t)
    return float(cov)


def energy_alignment_cov_rois(C: np.ndarray, L: np.ndarray,
                              covs_y: Sequence[np.ndarray], weights_energy: Sequence[float],
                              alphas_align: Sequence[float],
                              means_y: Sequence[np.ndarray] | None = None,
                              means_e: Sequence[np.ndarray] | None = None) -> float:
    """Covariance of energy contrast and alignment contrast for independent eval noise.

    For zero-mean eval targets or zero-mean train targets this is zero; with
    nonzero means formula is sum_r w_r alpha_r * 2 (L^T mu_e,r)^T Sigma_y C mu_y,r.
    """
    if means_y is None or means_e is None:
        return 0.0
    cov = 0.0
    for r in range(len(covs_y)):
        Sy = np.asarray(covs_y[r], dtype=np.float64)
        mu_y = np.asarray(means_y[r], dtype=np.float64)
        mu_e = np.asarray(means_e[r], dtype=np.float64)
        v = L.T @ mu_e
        inner = float(v @ (Sy @ (C @ mu_y)))
        cov += float(weights_energy[r]) * float(alphas_align[r]) * 2.0 * inner
    return float(cov)


def full_nmse_moments_rois(C_energy: np.ndarray, L_alignment: np.ndarray,
                           covs_y: Sequence[np.ndarray], covs_e: Sequence[np.ndarray],
                           weights_energy: Sequence[float], alphas_align: Sequence[float],
                           means_y: Sequence[np.ndarray] | None = None,
                           means_e: Sequence[np.ndarray] | None = None
                           ) -> dict[str, float]:
    """Full NMSE interaction moments (ZeroNMSE cancels in interactions)."""
    em, ev = energy_moments_rois(C_energy, covs_y, weights_energy, means_y)
    am, av = alignment_moments_rois(L_alignment, covs_y, covs_e, alphas_align,
                                    means_y, means_e)
    cea = energy_alignment_cov_rois(C_energy, L_alignment, covs_y, weights_energy,
                                    alphas_align, means_y, means_e)
    return {
        "energy_mean": em, "energy_var": ev,
        "alignment_mean": am, "alignment_var": av,
        "energy_alignment_cov": cea,
        "total_mean": em + am,
        "total_var": ev + av + 2.0 * cea,
    }


# ---------------- union coordinate / manifest helpers ----------------

def build_union_layout(n3_pids: Sequence[int], n9_offsets: Sequence[int]) -> dict[str, Any]:
    """Union coordinate basis for shared N3/N9 manifest.

    Union ordering: participant pid=0..8 sorted. If pid is in N3, its block is
    the full 120-frame support; otherwise its block is the 40-frame N9 segment.
    Total union rows = 3*120 + 6*40 = 600.
    """
    n3 = sorted(int(p) for p in n3_pids)
    if len(n3) != 3 or len(set(n3)) != 3:
        raise ValueError("n3_pids must be 3 distinct participants")
    offs = [int(x) for x in n9_offsets]
    if len(offs) != 9 or any((o < 0 or o > 80) for o in offs):
        raise ValueError("invalid n9_offsets")
    start = 0
    blocks: dict[int, dict[str, Any]] = {}
    for pid in range(9):
        if pid in n3:
            times = np.arange(0, 120, dtype=np.int64)
            length = 120
        else:
            o = offs[pid]
            times = np.arange(o, o + 40, dtype=np.int64)
            length = 40
        blocks[pid] = {"start": int(start), "end": int(start + length),
                       "length": int(length), "times": times}
        start += length
    if start != 600:
        raise RuntimeError("union layout size != 600")
    idx_n3 = []
    for pid in n3:
        st = blocks[pid]["start"]
        idx_n3.extend(range(st, st + 120))
    idx_n3 = np.asarray(idx_n3, dtype=np.int64)
    idx_n9 = []
    for pid in range(9):
        if pid in n3:
            st = blocks[pid]["start"] + offs[pid]
        else:
            st = blocks[pid]["start"]
        idx_n9.extend(range(st, st + 40))
    idx_n9 = np.asarray(idx_n9, dtype=np.int64)
    if idx_n3.shape != (360,) or idx_n9.shape != (360,):
        raise RuntimeError("union local row mappings invalid")
    if len(set(idx_n3.tolist())) != 360 or len(set(idx_n9.tolist())) != 360:
        raise RuntimeError("union local mappings not unique")
    return {
        "n3_pids": n3, "n9_offsets": offs, "blocks": blocks,
        "N": int(start), "idx_N3": idx_n3, "idx_N9": idx_n9,
        "times_N3": np.concatenate([np.arange(120) for _ in (0, 1, 2)]),
    }


def embed_square(Q_local: np.ndarray, idx: np.ndarray, N_union: int = 600) -> np.ndarray:
    Q = np.asarray(Q_local, dtype=np.float64)
    idx = np.asarray(idx, dtype=np.int64)
    if Q.shape != (idx.size, idx.size) or len(set(idx.tolist())) != idx.size:
        raise ValueError("embed_square shape/index invalid")
    out = np.zeros((N_union, N_union), dtype=np.float64)
    out[np.ix_(idx, idx)] = Q
    return out


def embed_rect(L_local: np.ndarray, idx: np.ndarray, N_union: int = 600) -> np.ndarray:
    L = np.asarray(L_local, dtype=np.float64)
    idx = np.asarray(idx, dtype=np.int64)
    if L.shape[1] != idx.size or len(set(idx.tolist())) != idx.size:
        raise ValueError("embed_rect shape/index invalid")
    out = np.zeros((L.shape[0], N_union), dtype=np.float64)
    out[:, idx] = L
    return out


def union_covariance_from_time(layout: Mapping[str, Any], R_time: np.ndarray) -> np.ndarray:
    """Block-diagonal participant covariance on union coordinates from 120x120 R."""
    R_time = np.asarray(R_time, dtype=np.float64)
    if R_time.shape != (120, 120):
        raise ValueError("R_time must be 120x120")
    N = int(layout["N"])
    Sig = np.zeros((N, N), dtype=np.float64)
    for pid, b in layout["blocks"].items():
        st, en, times = int(b["start"]), int(b["end"]), np.asarray(b["times"])
        Sig[st:en, st:en] = R_time[np.ix_(times, times)]
    return Sig


def ar1_cov_time(phi: float, T: int = 120) -> np.ndarray:
    idx = np.arange(T)
    return float(phi) ** np.abs(idx[:, None] - idx[None, :])


def eval_target_cov_stack(phi_y: float, n_eval: int = 13, T: int = 120) -> np.ndarray:
    """Covariance across stacked evaluation participant rows (n_eval*T)."""
    if phi_y <= 0.0:
        return np.eye(n_eval * T, dtype=np.float64)
    R = ar1_cov_time(phi_y, T)
    out = np.zeros((n_eval * T, n_eval * T), dtype=np.float64)
    for i in range(n_eval):
        out[i * T:(i + 1) * T, i * T:(i + 1) * T] = R
    return out


def estimate_ar1_pooled(Y: np.ndarray) -> dict[str, float]:
    """Train-only pooled lag-1 AR(1) estimate from Y (P,T,q) or (P,T) array.

    Centers each participant-ROI series by its own temporal mean, pools lag-1
    autocov over all participant/ROI/time pairs, clips |rho|<=AR_CLIP.
    Returns pooled rho and per-ROI variances.
    """
    A = np.asarray(Y, dtype=np.float64)
    if A.ndim == 2:
        A = A[:, :, None]
    if A.ndim != 3:
        raise ValueError("Y must be (P,T,q)")
    Ac = A - A.mean(axis=1, keepdims=True)
    num = float(np.sum(Ac[:, 1:, :] * Ac[:, :-1, :]))
    den = float(np.sum(Ac[:, :-1, :] * Ac[:, :-1, :]))
    rho = num / den if den > 0 else 0.0
    rho = float(np.clip(rho, -0.98, 0.98))
    var = np.mean(A * A, axis=(0, 1))  # moments around zero (targets zero-mean)
    return {"rho": rho, "roi_variances": var}


def estimate_tapered_empirical(Y: np.ndarray, K: int = 20) -> dict[str, Any]:
    """Train-only pooled regularized empirical autocorrelation (Bartlett taper).

    Centers each participant-ROI series, pools normalized autocovariance over
    participants/ROIs/time for lags 0..K, applies Bartlett taper w_k=1-k/(K+1),
    returns Toeplitz correlation shape (diag normalized 1) and ROI variances.
    """
    A = np.asarray(Y, dtype=np.float64)
    if A.ndim == 2:
        A = A[:, :, None]
    if A.ndim != 3:
        raise ValueError("Y must be (P,T,q)")
    P, T, q = A.shape
    Ac = A - A.mean(axis=1, keepdims=True)
    acf = np.zeros(K + 1, dtype=np.float64)
    den = float(np.sum(Ac * Ac))
    if den <= 0:
        raise ValueError("zero variance target series")
    for k in range(K + 1):
        if k == 0:
            acf[k] = 1.0
        else:
            num = float(np.sum(Ac[:, k:, :] * Ac[:, :-k, :]))
            acf[k] = num / den
    # Bartlett taper (nonnegative lag weighting)
    w = np.array([1.0 - k / float(K + 1) for k in range(K + 1)], dtype=np.float64)
    acf_t = acf * w
    acf_t[0] = 1.0
    R = np.zeros((T, T), dtype=np.float64)
    for i in range(T):
        for j in range(T):
            lag = abs(i - j)
            R[i, j] = acf_t[lag] if lag <= K else 0.0
    # ensure PSD/trace normalization (tapered sample acf is PSD; clip tiny neg eigs)
    ev = np.linalg.eigvalsh(R)
    if ev.min() < -1e-10:
        ev = np.maximum(ev, 0.0)
        # reconstruct from eigvecs to guarantee PSD
        e, Q = np.linalg.eigh(R)
        e = np.maximum(e, 0.0)
        R = Q @ np.diag(e) @ Q.T
        d = np.sqrt(np.diag(R))
        R = R / np.outer(d, d)
    var = np.mean(A * A, axis=(0, 1))
    return {"R": R, "acf_raw": acf, "acf_tapered": acf_t,
            "roi_variances": var, "K": int(K)}


def make_manifest_from_seed(seed_u64: int, *, n3_choice_seed: int | None = None,
                            n9_offset_seed: int | None = None,
                            fold_seed_base: int | None = None) -> dict[str, Any]:
    """Create a shared allocation manifest (N3 subset, N9 offsets, folds).

    If n3_choice_seed/n9_offset_seed are None, both derive from seed_u64 in
    separate RNG streams. Fold seeds derive from seed_u64 or fold_seed_base.
    """
    s3 = int(seed_u64 if n3_choice_seed is None else n3_choice_seed) & ((1 << 63) - 1)
    s9 = int(seed_u64 if n9_offset_seed is None else n9_offset_seed) & ((1 << 63) - 1)
    r3 = np.random.default_rng(s3)
    r9 = np.random.default_rng(s9)
    n3_pids = sorted(int(x) for x in r3.choice(9, 3, replace=False))
    offsets = [int(x) for x in r9.integers(0, 81, size=9)]

    def _folds(n, seed):
        rr = np.random.default_rng(int(seed) & ((1 << 63) - 1))
        perm = [int(x) for x in rr.permutation(np.arange(n))]
        chunk = n // 3
        out = []
        for k in range(3):
            val = sorted(perm[k * chunk:(k + 1) * chunk])
            fit = sorted(set(range(n)) - set(val))
            out.append({"inner_fold": k, "fit_slots": fit, "validation_slots": val})
        return out

    fb = int(seed_u64 if fold_seed_base is None else fold_seed_base)
    folds_n3 = _folds(3, fb ^ 0x9E3779B97F4A7C15)
    folds_n9 = _folds(9, fb ^ 0x9E3779B97F4A7C15)
    return {"seed": int(seed_u64), "n3_pids": n3_pids, "n9_offsets": offsets,
            "folds_n3": folds_n3, "folds_n9": folds_n9}


def segments_from_manifest(X_pool: np.ndarray, Y_pool: np.ndarray,
                           manifest: Mapping[str, Any], alloc: str):
    """Build local segments/folds from a shared manifest (N3 or N9)."""
    Xseg: dict[int, np.ndarray] = {}; Yseg: dict[int, np.ndarray] = {}
    n3 = sorted(int(p) for p in manifest["n3_pids"])
    if alloc == "N3":
        for slot, pid in enumerate(n3):
            Xseg[slot] = X_pool[pid, 0:120, :]
            Yseg[slot] = Y_pool[pid, 0:120, :]
        folds = manifest["folds_n3"]
    elif alloc == "N9":
        offs = manifest["n9_offsets"]
        for slot, pid in enumerate(range(9)):
            o = int(offs[pid])
            Xseg[slot] = X_pool[pid, o:o + 40, :]
            Yseg[slot] = Y_pool[pid, o:o + 40, :]
        folds = manifest["folds_n9"]
    else:
        raise ValueError("alloc must be N3 or N9")
    return Xseg, Yseg, folds
