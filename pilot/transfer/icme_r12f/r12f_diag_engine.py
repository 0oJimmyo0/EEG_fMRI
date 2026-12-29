#!/usr/bin/env python3
"""ICME-R12F diagnostic engine: fast readout evaluation and covariance-aware moments."""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

import r12f_common as rc
import r12f_analytical as an
import r12_engine as eng
import r12_synthetic as syn

ALPHA_GRID = eng.ALPHA_GRID_EXTENDED
DIAG_ARMS = tuple(rc.DIAG_ARMS)
FIXED_ARMS = tuple(rc.FIXED_ARMS)


def fast_eval_target(cache: Mapping[str, Any], Yseg: Mapping[int, np.ndarray],
                     Y_eval_flat: np.ndarray, V: np.ndarray,
                     arms: Sequence[str] = DIAG_ARMS,
                     V_alt: np.ndarray | None = None):
    """Evaluate specified arms on cached feature states.

    Returns (metrics, metrics_alt_or_None, closure, alphas). Both V and V_alt
    are applied to the same predictions; V_alt supports estimated-V sensitivity.
    """
    arms = tuple(arms)
    grid = ALPHA_GRID
    na = len(grid)
    fold_infos = []
    for fs in cache["fold_states"]:
        st = fs["state"]
        Yfit = np.concatenate([np.asarray(Yseg[s], dtype=np.float64) for s in sorted(fs["fit_slots"])], axis=0)
        ym = Yfit.mean(axis=0)
        proj = st["U"].T @ (Yfit - ym[None, :])
        var_in = Yfit.var(axis=0, ddof=0)
        if np.any(var_in <= 1e-12):
            raise RuntimeError("invalid inner target variance")
        s = st["singular_values"]; s2 = s * s; pos = s > 0.0
        n_f = int(st["n_train"])
        fac = np.zeros((na, len(s)), dtype=np.float64)
        fac[:, pos] = s[None, pos] / (s2[pos] + np.asarray(grid)[:, None] * n_f)
        coeff = np.einsum("ar,rq->arq", fac, proj, optimize=True)
        Qcat = np.concatenate([np.asarray(vd["Q"], dtype=np.float64) for vd in fs["val_list"]], axis=0)
        pred = np.tensordot(Qcat, coeff, axes=([1], [1])) + ym[None, None, :]  # nval, na, q
        slots = [int(vd["slot"]) for vd in fs["val_list"]]
        lens = [Yseg[s].shape[0] for s in slots]
        if len(set(lens)) != 1:
            raise RuntimeError("unequal validation segment lengths")
        L = int(lens[0]); nslot = len(slots)
        yv = np.stack([np.asarray(Yseg[s], dtype=np.float64) for s in slots], axis=0)  # nslot,L,q
        pred = pred.reshape(nslot, L, na, -1)
        mse = ((pred - yv[:, :, None, :]) ** 2).mean(axis=1)  # nslot,na,q
        score = (mse / var_in[None, None, :]).mean(axis=2).mean(axis=0)
        fold_infos.append(score)
    curve = np.mean(np.stack(fold_infos, axis=0), axis=0)
    sel = float(grid[int(np.argmin(curve))])
    arm_alphas = {"A_tuned_ridge": sel}
    for arm in arms:
        if arm == "A_tuned_ridge":
            continue
        arm_alphas[arm] = float(cache["arm_alpha"][arm])
    # outer predictions
    state = cache["outer_state"]
    Yall = np.concatenate([np.asarray(Yseg[s], dtype=np.float64) for s in sorted(Yseg)], axis=0)
    ym = Yall.mean(axis=0)
    proj = state["U"].T @ (Yall - ym[None, :])
    s = state["singular_values"]; s2 = s * s; pos = s > 0.0
    n_o = int(state["n_train"])
    Q_eval = np.asarray(cache["Q_eval"], dtype=np.float64)
    m = int(Q_eval.shape[0])
    alphas = np.asarray([arm_alphas[a] for a in arms], dtype=np.float64)
    fac = np.zeros((len(arms), len(s)), dtype=np.float64)
    fac[:, pos] = s[None, pos] / (s2[pos] + alphas[:, None] * n_o)
    coeff = np.einsum("ar,rq->arq", fac, proj, optimize=True)
    P = np.tensordot(Q_eval, coeff, axes=([1], [1])) + ym[None, None, :]  # m,A,q
    P = P.reshape(rc.EVAL_PARTICIPANTS, rc.FRAMES, len(arms), rc.Q_ROIS)
    Y_eval = np.asarray(Y_eval_flat, dtype=np.float64).reshape(rc.EVAL_PARTICIPANTS, rc.FRAMES, rc.Q_ROIS)
    metrics = np.zeros((len(arms), rc.EVAL_PARTICIPANTS, 6), dtype=np.float64)
    metrics_alt = np.zeros_like(metrics) if V_alt is not None else None
    max_closure = 0.0
    for ai in range(len(arms)):
        md = eng.metrics_per_participant(P[:, :, ai, :], Y_eval, V)
        metrics[ai] = np.stack([md[k] for k in syn.METRIC_KEYS], axis=-1)
        max_closure = max(max_closure, float(md["closure_max_abs"]))
        if V_alt is not None:
            md2 = eng.metrics_per_participant(P[:, :, ai, :], Y_eval, V_alt)
            metrics_alt[ai] = np.stack([md2[k] for k in syn.METRIC_KEYS], axis=-1)
            max_closure = max(max_closure, float(md2["closure_max_abs"]))
    if max_closure > 1e-8:
        raise RuntimeError(f"metric closure failure {max_closure}")
    return metrics, metrics_alt, max_closure, arm_alphas


def operator_L_local(cache: Mapping[str, Any], alpha_norm: float) -> np.ndarray:
    """Local linear map L (m x n) from selected training targets to eval predictions."""
    state = cache["outer_state"]
    Q = np.asarray(cache["Q_eval"], dtype=np.float64)
    s = state["singular_values"]; U = state["U"]
    n = int(state["n_train"])
    fac = np.zeros_like(s)
    pos = s > 0.0
    fac[pos] = s[pos] / (s[pos] ** 2 + float(alpha_norm) * n)
    M = (Q * fac[None, :]) @ U.T
    return np.full((Q.shape[0], n), 1.0 / n, dtype=np.float64) + M


def operator_L_local_with_fac(cache: Mapping[str, Any], alpha_norm: float) -> tuple[np.ndarray, np.ndarray]:
    state = cache["outer_state"]
    Q = np.asarray(cache["Q_eval"], dtype=np.float64)
    s = state["singular_values"]; U = state["U"]
    n = int(state["n_train"])
    fac = np.zeros_like(s); pos = s > 0.0
    fac[pos] = s[pos] / (s[pos] ** 2 + float(alpha_norm) * n)
    M = (Q * fac[None, :]) @ U.T
    L = np.full((Q.shape[0], n), 1.0 / n, dtype=np.float64) + M
    return L, fac


def cv_operator_local(cache: Mapping[str, Any], alpha_norm: float, slot_length: int) -> np.ndarray:
    """Strict train-only inner-CV prediction operator Qcv on local n rows."""
    n = int(cache["outer_state"]["n_train"])
    accum = np.zeros((n, n), dtype=np.float64)
    nfolds = len(cache["fold_states"])
    for fs in cache["fold_states"]:
        st = fs["state"]; s = st["singular_values"]; U = st["U"]
        n_f = int(st["n_train"])
        fac = np.zeros_like(s); pos = s > 0.0
        fac[pos] = s[pos] / (s[pos] ** 2 + float(alpha_norm) * n_f)
        Qcat = np.concatenate([np.asarray(vd["Q"], dtype=np.float64) for vd in fs["val_list"]], axis=0)
        n_val = Qcat.shape[0]
        Lvf = np.full((n_val, n_f), 1.0 / n_f, dtype=np.float64) + (Qcat * fac[None, :]) @ U.T
        Qfold = Lvf.T @ Lvf / float(n_val)
        fit_slots = sorted(int(x) for x in fs["fit_slots"])
        fit_idx = np.concatenate([np.arange(sl * slot_length, (sl + 1) * slot_length) for sl in fit_slots])
        if fit_idx.size != n_f:
            raise RuntimeError("CV fit index mismatch")
        accum[np.ix_(fit_idx, fit_idx)] += Qfold
    accum /= float(nfolds)
    return accum


# ---------------- common-shape covariance moments ----------------

def sigma_weights(sigma2: np.ndarray, V: np.ndarray) -> tuple[float, float]:
    s2 = np.asarray(sigma2, dtype=np.float64)
    Vv = np.asarray(V, dtype=np.float64)
    if s2.shape != Vv.shape:
        raise ValueError("sigma2/V mismatch")
    factor_mean = float(np.mean(s2 / Vv))
    factor_sq = float(np.mean((s2 * s2) / (Vv * Vv)))
    return factor_mean, factor_sq


def energy_traces_common(C: np.ndarray, layout: Mapping[str, Any], R_time: np.ndarray
                         ) -> tuple[float, float]:
    """Return tr(C Sigma_unit) and tr(C Sigma_unit C Sigma_unit) blockwise."""
    C = np.asarray(C, dtype=np.float64)
    R_time = np.asarray(R_time, dtype=np.float64)
    N = int(layout["N"])
    if C.shape != (N, N):
        raise ValueError("C shape mismatch")
    # trace(C Sigma) = sum blocks trace(C[block,block] @ R_b)
    tr1 = 0.0
    M = np.empty_like(C)
    blocks = []
    for pid, b in layout["blocks"].items():
        st, en, times = int(b["start"]), int(b["end"]), np.asarray(b["times"])
        Rb = R_time[np.ix_(times, times)]
        sl = slice(st, en)
        tr1 += float(np.sum(C[sl, sl] * Rb))
        M[:, sl] = C[:, sl] @ Rb
        blocks.append(sl)
    # tr((C Sigma)^2) = sum(M * M.T)
    tr2 = float(np.sum(M * M.T))
    return tr1, tr2


def alignment_trace_common(L: np.ndarray, layout: Mapping[str, Any],
                           R_y_time: np.ndarray, R_e_time: np.ndarray) -> float:
    """tr(L^T Sigma_e L Sigma_y) for stacked eval participants and union train blocks."""
    L = np.asarray(L, dtype=np.float64)
    R_y_time = np.asarray(R_y_time, dtype=np.float64)
    R_e_time = np.asarray(R_e_time, dtype=np.float64)
    m = L.shape[0]
    n_eval = m // rc.FRAMES
    if n_eval * rc.FRAMES != m:
        raise ValueError("L eval rows mismatch")
    # block list for training union
    blocks = []
    for pid, b in layout["blocks"].items():
        st, en, times = int(b["start"]), int(b["end"]), np.asarray(b["times"])
        blocks.append((st, en, R_y_time[np.ix_(times, times)]))
    total = 0.0
    for i in range(n_eval):
        Li = L[i * rc.FRAMES:(i + 1) * rc.FRAMES, :]  # 120 x N
        M = R_e_time @ Li  # 120 x N
        for st, en, Rb in blocks:
            sm = M[:, st:en] @ Rb
            total += float(np.sum(Li[:, st:en] * sm))
    return total


def null_moments_common(C: np.ndarray, L_I: np.ndarray | None, layout: Mapping[str, Any],
                        R_y_time: np.ndarray, R_e_time: np.ndarray | None,
                        factor_mean: float, factor_sq: float,
                        include_alignment: bool = True) -> dict[str, float]:
    """Fixed-V zero-mean moments with common spatial shapes per ROI scaled by sigma²."""
    q = rc.Q_ROIS
    m = rc.FRAMES * rc.EVAL_PARTICIPANTS
    tr1, tr2 = energy_traces_common(C, layout, R_y_time)
    e_mean = factor_mean * tr1
    e_var = (2.0 / q) * factor_sq * tr2
    out = {"energy_mean": float(e_mean), "energy_var": float(e_var)}
    if include_alignment:
        if L_I is None or R_e_time is None:
            raise ValueError("alignment requires L_I and R_e_time")
        ta = alignment_trace_common(L_I, layout, R_y_time, R_e_time)
        a_var = (4.0 / (float(m) ** 2 * q)) * factor_sq * ta
        out["alignment_mean"] = 0.0
        out["alignment_var"] = float(a_var)
        out["energy_alignment_cov"] = 0.0
        out["total_mean"] = float(e_mean)
        out["total_var"] = float(e_var + a_var)
    return out


def known_signal_moments_common(C: np.ndarray, L_I: np.ndarray, layout: Mapping[str, Any],
                                R_y_time: np.ndarray, R_e_time: np.ndarray,
                                mu_y: np.ndarray, mu_e: np.ndarray,
                                sigma2: np.ndarray, V: np.ndarray) -> dict[str, float]:
    """Nonzero-mean known-signal full NMSE moments for common shape/covariance per ROI.

    mu_y: (N, q) union training-target means per ROI.
    mu_e: (m, q) stacked eval-target means per ROI.
    sigma2: (q,) per-ROI covariance scale; V: (q,).
    """
    q = rc.Q_ROIS
    m = rc.FRAMES * rc.EVAL_PARTICIPANTS
    N = int(layout["N"])
    C = np.asarray(C, dtype=np.float64)
    L = np.asarray(L_I, dtype=np.float64)
    mu_y = np.asarray(mu_y, dtype=np.float64)
    mu_e = np.asarray(mu_e, dtype=np.float64)
    sigma2 = np.asarray(sigma2, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    # energy
    # block-diagonal apply for speed
    def apply_union(mat):
        out = np.empty_like(mat)
        for pid, b in layout["blocks"].items():
            st, en, times = int(b["start"]), int(b["end"]), np.asarray(b["times"])
            Rb = R_y_time[np.ix_(times, times)]
            out[st:en] = Rb @ mat[st:en]
        return out
    CY = C @ mu_y  # N,q
    muCmu = np.einsum("nr,nr->r", mu_y, CY)
    CMU = apply_union(CY)  # Sigma C mu
    # tr(C Sigma) per ROI scaled sigma2
    tr1, tr2 = energy_traces_common(C, layout, R_y_time)
    w = 1.0 / (q * V)
    e_mean = float(np.sum(w * (sigma2 * tr1 + muCmu)))
    # 4 mu^T C Sigma C mu term
    muCSCmu = np.einsum("nr,nr->r", CY, CMU)  # = mu^T C Sigma C mu
    e_var = float(np.sum((w * w) * (2.0 * sigma2 * sigma2 * tr2 + 4.0 * sigma2 * muCSCmu)))
    # alignment
    MUY = mu_y
    MUE = mu_e
    alpha = -2.0 / (m * q * V)  # per ROI
    LmuY = L @ MUY  # m,q
    a_mean = float(np.sum(alpha * np.einsum("mr,mr->r", MUE, LmuY)))
    # projections for mean terms
    LtMUe = L.T @ MUE  # N,q
    LtMUe_S = apply_union(LtMUe)  # Sigma_y L^T mu_e
    term1 = np.einsum("nr,nr->r", LtMUe, LtMUe_S)  # mu_e^T L Sigma L^T mu_e
    # L Sigma_y L^T applied via w = L mu_y; term mu_y^T L^T Sigma_e L mu_y
    LmuY = L @ MUY  # m,q
    # apply Sigma_e blockwise (13 evaluation blocks)
    SeW = np.empty_like(LmuY)
    for i in range(rc.EVAL_PARTICIPANTS):
        sl = slice(i * rc.FRAMES, (i + 1) * rc.FRAMES)
        SeW[sl] = R_e_time @ LmuY[sl]
    term2 = np.einsum("mr,mr->r", LmuY, SeW)
    ta = alignment_trace_common(L, layout, R_y_time, R_e_time)
    tr_term = sigma2 * sigma2 * ta
    a_var = float(np.sum((alpha * alpha) * (sigma2 * term1 + sigma2 * term2 + tr_term)))
    # energy-alignment covariance nonzero mean
    Vproj = LtMUe  # N,q
    W = apply_union(CY)  # Sigma C mu_y
    inner_r = np.einsum("nr,nr->r", Vproj, W)
    ea_cov = float(2.0 * np.sum(w * alpha * sigma2 * inner_r))
    return {
        "energy_mean": e_mean, "energy_var": e_var,
        "alignment_mean": a_mean, "alignment_var": a_var,
        "energy_alignment_cov": ea_cov,
        "total_mean": float(e_mean + a_mean),
        "total_var": float(e_var + a_var + 2.0 * ea_cov),
    }


def phase_surrogate_multivariate(Y: np.ndarray, rng: np.random.Generator,
                                 center: bool = False) -> np.ndarray:
    """Multivariate Fourier phase randomization of Y (P,T,q), shared phases across q.

    center=False preserves participant-ROI time mean (DC) and randomizes
    positive frequencies 1..nf-2 (Nyquist fixed real). center=True removes
    participant-ROI time mean (DC=0).
    """
    Y = np.asarray(Y, dtype=np.float64)
    P, T, q = Y.shape
    if center:
        Z = Y - Y.mean(axis=1, keepdims=True)
    else:
        Z = Y
    F = np.fft.rfft(Z, axis=1)  # P,nf,q
    nf = F.shape[1]
    out = np.empty_like(Y)
    for p in range(P):
        theta = np.zeros(nf, dtype=np.float64)
        if nf > 2:
            theta[1:nf - 1] = rng.uniform(0.0, 2.0 * np.pi, size=nf - 2)
        # Nyquist bin (index nf-1) left unrotated (real)
        mult = np.exp(1j * theta)
        Fp = F[p] * mult[:, None]
        out[p] = np.fft.irfft(Fp, n=T, axis=0)
    return out
