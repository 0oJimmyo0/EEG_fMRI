#!/usr/bin/env python3
"""ICME-R12G generalized readout engine, union/full-grid operations, covariance estimators,
general Gaussian quadratic/bilinear moments and multivariate phase surrogates.

All readout semantics follow the frozen R12/R12F public contracts (training-only
StandardScaler ddof=0, centered-design SVD, unpenalized intercept, Ridge
alpha_actual=alpha_normalized*n_fit, participant-average metrics).
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

ALPHA_GRID_EXTENDED = (
    1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0,
    100.0, 1000.0, 10000.0, 100000.0,
)
METRIC_KEYS = ("nmse", "energy_nmse", "alignment_nmse", "zero_nmse", "pearson_r", "r2_eval")
FIXED_NORM_ALPHA = 100.0
TAPER_K = 20
AR_CLIP = 0.98
EVAL_PARTICIPANTS_R12 = 13
FRAMES_DEFAULT = 120
Q_ROIS_DEFAULT = 64


def _as2d(X, name="X"):
    A = np.asarray(X, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] < 2 or A.shape[1] < 1:
        raise ValueError(f"{name} must be 2D with >=2 rows")
    if not np.isfinite(A).all():
        raise ValueError(f"{name} non-finite")
    return A


def standardize_fit(X: np.ndarray):
    X = _as2d(X, "X")
    mean = X.mean(axis=0)
    scale = X.std(axis=0, ddof=0)
    zero_var = scale <= 0.0
    scale = np.where(zero_var, 1.0, scale)
    return mean, scale, zero_var


def standardize_transform(X: np.ndarray, mean: np.ndarray, scale: np.ndarray):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != len(mean) or X.shape[1] != len(scale):
        raise ValueError("standardize transform dimension mismatch")
    return (X - mean[None, :]) / scale[None, :]


def prepare_state(X: np.ndarray):
    X = _as2d(X, "X")
    mean, scale, zero_var = standardize_fit(X)
    Z = standardize_transform(X, mean, scale)
    design_mean = Z.mean(axis=0)
    design_c = Z - design_mean[None, :]
    U, s, vt = np.linalg.svd(design_c, full_matrices=False)
    n, d = X.shape
    return {
        "feature_mean": mean, "feature_scale": scale, "zero_variance_columns": zero_var,
        "design_mean": design_mean, "singular_values": s, "U": U, "vt": vt,
        "n_train": int(n), "n_features": int(d),
        "design_dimension": int(design_c.shape[1]), "rank": int(np.sum(s > 0.0)),
    }


def eval_operator(state: Mapping[str, Any], X_eval: np.ndarray) -> np.ndarray:
    Z = standardize_transform(X_eval, state["feature_mean"], state["feature_scale"])
    Zc = Z - np.asarray(state["design_mean"], dtype=np.float64)[None, :]
    return Zc @ np.asarray(state["vt"], dtype=np.float64).T


def effective_df_from_singular(s: np.ndarray, alpha_actual: float) -> float:
    s = np.asarray(s, dtype=np.float64)
    s2 = s * s
    return float(np.sum(s2 / (s2 + alpha_actual)))


def fixed_df_alpha_from_singular(s: np.ndarray, target_df: float, iterations: int = 200) -> dict[str, float]:
    s = np.asarray(s, dtype=np.float64)
    if not (np.isfinite(target_df) and target_df > 0.0):
        raise ValueError("target_df must be positive")
    rank = int(np.sum(s > 0.0))
    if target_df >= rank:
        raise ValueError(f"target_df {target_df} >= rank {rank}")
    s2 = s * s

    def df_at(t: float) -> float:
        return float(np.sum(s2 / (s2 + t))) if t > 0 else float(rank)

    lo, hi = 0.0, 1.0
    while df_at(hi) > target_df:
        hi *= 4.0
        if hi > 1e300:
            raise ValueError("failed to bracket target df")
    for _ in range(int(iterations)):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi:
            break
        if df_at(mid) > target_df:
            lo = mid
        else:
            hi = mid
    alpha = 0.5 * (lo + hi)
    achieved = df_at(alpha)
    rel_err = abs(achieved - target_df) / target_df
    if not (np.isfinite(alpha) and alpha > 0 and rel_err <= 1e-6):
        raise ValueError(f"fixed-df bisection failed (rel={rel_err})")
    return {"alpha_actual": float(alpha), "target_df": float(target_df),
            "achieved_df": float(achieved), "target_rel_error": float(rel_err)}


def fixed_df_mapping(state: Mapping[str, Any], rho: float, iterations: int = 200) -> dict[str, float]:
    n = int(state["n_train"])
    target = float(rho) * n
    sol = fixed_df_alpha_from_singular(state["singular_values"], target, iterations=iterations)
    out = dict(sol)
    out.update({"rho": float(rho), "n_fit_rows": n,
                "alpha_normalized": float(out["alpha_actual"] / n),
                "achieved_df_fraction": float(out["achieved_df"] / n)})
    return out


def metrics_per_participant(P: np.ndarray, Y: np.ndarray, V: np.ndarray) -> dict[str, Any]:
    P = np.asarray(P, dtype=np.float64); Y = np.asarray(Y, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    if P.shape != Y.shape or P.ndim != 3 or P.shape[2] != len(V):
        raise ValueError("metric shape mismatch")
    Yc = Y - Y.mean(axis=1, keepdims=True)
    Pc = P - P.mean(axis=1, keepdims=True)
    my = Y.mean(axis=1); mp = P.mean(axis=1)
    vy = Y.var(axis=1); vp = P.var(axis=1)
    cov = (Yc * Pc).mean(axis=1)
    mse = ((Y - P) ** 2).mean(axis=1)
    bias = (my - mp) ** 2
    sy = np.sqrt(vy); sp = np.sqrt(vp)
    r = np.where(vp <= 1e-24, 0.0, cov / np.where(vp <= 1e-24, 1.0, sy * sp))
    sst = ((Y - my[:, None, :]) ** 2).sum(axis=1)
    r2 = 1.0 - ((Y - P) ** 2).sum(axis=1) / sst
    energy = (P * P).mean(axis=1)
    align = (-2.0 * Y * P).mean(axis=1)
    zero = (Y * Y).mean(axis=1)
    nmse = (mse / V[None, :]).mean(axis=1)
    energy_nmse = (energy / V[None, :]).mean(axis=1)
    align_nmse = (align / V[None, :]).mean(axis=1)
    zero_nmse = (zero / V[None, :]).mean(axis=1)
    delta = energy_nmse + align_nmse
    closure = np.max(np.abs(nmse - (zero_nmse + delta)))
    return {"nmse": nmse, "energy_nmse": energy_nmse, "alignment_nmse": align_nmse,
            "zero_nmse": zero_nmse, "delta_nmse": delta, "pearson_r": r.mean(axis=1),
            "r2_eval": r2.mean(axis=1), "closure_max_abs": float(closure)}


def _concat_X(Xseg: dict[int, np.ndarray], slots: Sequence[int]) -> np.ndarray:
    return np.concatenate([Xseg[s] for s in sorted(slots)], axis=0)


def build_feature_cache(Xseg: dict[int, np.ndarray], folds: Sequence[Mapping[str, Any]],
                        X_eval_flat: np.ndarray, fixed_arms: Sequence[str] = ("fixed_df_0.01", "fixed_norm_100")):
    """Build fold/outer feature states and target-independent fixed-arm penalties."""
    fold_states = []
    fold_cache = []
    for f in folds:
        fit_slots = sorted(int(s) for s in f["fit_slots"])
        val_slots = sorted(int(s) for s in f["validation_slots"])
        if set(fit_slots) & set(val_slots):
            raise ValueError("inner fold overlap")
        X_fit = _concat_X(Xseg, fit_slots)
        state = prepare_state(X_fit)
        val_list = []
        Qs = []
        n_val = 0
        for slot in val_slots:
            xv = Xseg[slot]
            Q = eval_operator(state, xv)
            val_list.append({"slot": int(slot), "Q": Q, "n": int(xv.shape[0])})
            Qs.append(Q); n_val += xv.shape[0]
        Q_all = np.concatenate(Qs, axis=0)
        q2_cols = np.sum(Q_all * Q_all, axis=0) / float(n_val)
        s = state["singular_values"]
        fold_states.append({"fit_slots": fit_slots, "validation_slots": val_slots,
                            "state": state, "n_train": int(state["n_train"]),
                            "val_list": val_list, "n_val": int(n_val)})
        fold_cache.append({"n_train": int(state["n_train"]), "n_val": int(n_val),
                           "s2": s * s, "q2_cols": q2_cols, "positive": s > 0.0})
    X_all = _concat_X(Xseg, sorted(Xseg))
    outer_state = prepare_state(X_all)
    Q_eval = eval_operator(outer_state, X_eval_flat)
    q2_eval = np.sum(Q_eval * Q_eval, axis=0)
    arm_alpha = {}
    for arm in fixed_arms:
        if arm == "fixed_df_0.01":
            arm_alpha[arm] = float(fixed_df_mapping(outer_state, 0.01)["alpha_normalized"])
        elif arm == "fixed_df_0.05":
            arm_alpha[arm] = float(fixed_df_mapping(outer_state, 0.05)["alpha_normalized"])
        elif arm == "fixed_norm_100":
            arm_alpha[arm] = float(FIXED_NORM_ALPHA)
        else:
            raise ValueError(f"unsupported fixed arm {arm}")
    return {"fold_states": fold_states, "fold_cache": fold_cache, "outer_state": outer_state,
            "Q_eval": Q_eval, "q2_eval": q2_eval, "arm_alpha": arm_alpha,
            "n_outer": int(X_all.shape[0]), "n_eval_rows": int(Q_eval.shape[0])}


def fast_eval_target(cache: Mapping[str, Any], Yseg: Mapping[int, np.ndarray],
                     Y_eval_flat: np.ndarray, V: np.ndarray,
                     arms: Sequence[str], n_eval: int, T: int, q: int,
                     V_alt: np.ndarray | None = None):
    """Evaluate selected arms on cached feature states with optional second V."""
    arms = tuple(arms)
    arm_alphas = {}
    if "A_tuned_ridge" in arms:
        grid = ALPHA_GRID_EXTENDED
        na = len(grid)
        fold_scores = []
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
            pred = np.tensordot(Qcat, coeff, axes=([1], [1])) + ym[None, None, :]
            slots = [int(vd["slot"]) for vd in fs["val_list"]]
            lens = [Yseg[s].shape[0] for s in slots]
            if len(set(lens)) != 1:
                raise RuntimeError("unequal validation segment lengths")
            L = int(lens[0]); nslot = len(slots)
            yv = np.stack([np.asarray(Yseg[s], dtype=np.float64) for s in slots], axis=0)
            pred = pred.reshape(nslot, L, na, -1)
            mse = ((pred - yv[:, :, None, :]) ** 2).mean(axis=1)
            score = (mse / var_in[None, None, :]).mean(axis=2).mean(axis=0)
            fold_scores.append(score)
        curve = np.mean(np.stack(fold_scores, axis=0), axis=0)
        arm_alphas["A_tuned_ridge"] = float(grid[int(np.argmin(curve))])
    for arm in arms:
        if arm == "A_tuned_ridge":
            continue
        if arm not in cache["arm_alpha"]:
            raise ValueError(f"arm {arm} not cached")
        arm_alphas[arm] = float(cache["arm_alpha"][arm])
    state = cache["outer_state"]
    Yall = np.concatenate([np.asarray(Yseg[s], dtype=np.float64) for s in sorted(Yseg)], axis=0)
    ym = Yall.mean(axis=0)
    proj = state["U"].T @ (Yall - ym[None, :])
    s = state["singular_values"]; s2 = s * s; pos = s > 0.0
    n_o = int(state["n_train"])
    Q_eval = np.asarray(cache["Q_eval"], dtype=np.float64)
    alphas = np.asarray([arm_alphas[a] for a in arms], dtype=np.float64)
    fac = np.zeros((len(arms), len(s)), dtype=np.float64)
    fac[:, pos] = s[None, pos] / (s2[pos] + alphas[:, None] * n_o)
    coeff = np.einsum("ar,rq->arq", fac, proj, optimize=True)
    P = np.tensordot(Q_eval, coeff, axes=([1], [1])) + ym[None, None, :]  # m,A,q
    P = P.reshape(n_eval, T, len(arms), q)
    Y_eval = np.asarray(Y_eval_flat, dtype=np.float64).reshape(n_eval, T, q)
    metrics = np.zeros((len(arms), n_eval, 6), dtype=np.float64)
    metrics_alt = np.zeros_like(metrics) if V_alt is not None else None
    max_closure = 0.0
    for ai in range(len(arms)):
        md = metrics_per_participant(P[:, :, ai, :], Y_eval, V)
        metrics[ai] = np.stack([md[k] for k in METRIC_KEYS], axis=-1)
        max_closure = max(max_closure, float(md["closure_max_abs"]))
        if V_alt is not None:
            md2 = metrics_per_participant(P[:, :, ai, :], Y_eval, V_alt)
            metrics_alt[ai] = np.stack([md2[k] for k in METRIC_KEYS], axis=-1)
            max_closure = max(max_closure, float(md2["closure_max_abs"]))
    if max_closure > 1e-8:
        raise RuntimeError(f"metric closure failure {max_closure}")
    return metrics, metrics_alt, max_closure, arm_alphas


def operator_L_local(cache: Mapping[str, Any], alpha_norm: float) -> np.ndarray:
    state = cache["outer_state"]
    Q = np.asarray(cache["Q_eval"], dtype=np.float64)
    s = state["singular_values"]; U = state["U"]
    n = int(state["n_train"])
    fac = np.zeros_like(s); pos = s > 0.0
    fac[pos] = s[pos] / (s[pos] ** 2 + float(alpha_norm) * n)
    M = (Q * fac[None, :]) @ U.T
    return np.full((Q.shape[0], n), 1.0 / n, dtype=np.float64) + M


def cv_operator_local(cache: Mapping[str, Any], alpha_norm: float, slot_length: int) -> np.ndarray:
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


# ---------------- allocation manifests and coordinate embeddings ----------------

def make_manifest_r12f(seed_u64: int) -> dict[str, Any]:
    """Shared N3/N9 9-participant manifest on 120-frame support (600-row union layout)."""
    seed = int(seed_u64) & ((1 << 63) - 1)
    r3 = np.random.default_rng(seed)
    r9 = np.random.default_rng(seed)
    n3_pids = sorted(int(x) for x in r3.choice(9, 3, replace=False))
    offsets = [int(x) for x in r9.integers(0, 81, size=9)]

    def folds(n, sd):
        rr = np.random.default_rng(int(sd) & ((1 << 63) - 1))
        perm = [int(x) for x in rr.permutation(np.arange(n))]
        ch = n // 3; out = []
        for k in range(3):
            val = sorted(perm[k * ch:(k + 1) * ch])
            fit = sorted(set(range(n)) - set(val))
            out.append({"inner_fold": k, "fit_slots": fit, "validation_slots": val})
        return out
    fb = seed ^ 0x9E3779B97F4A7C15
    return {"seed": int(seed_u64), "n3_pids": n3_pids, "n9_offsets": offsets,
            "folds_n3": folds(3, fb), "folds_n9": folds(9, fb)}


def build_union_layout_r12f(n3_pids: Sequence[int], n9_offsets: Sequence[int]) -> dict[str, Any]:
    n3 = sorted(int(p) for p in n3_pids)
    if len(n3) != 3 or len(set(n3)) != 3:
        raise ValueError("n3_pids must be 3 distinct participants")
    offs = [int(x) for x in n9_offsets]
    if len(offs) != 9 or any(o < 0 or o > 80 for o in offs):
        raise ValueError("invalid n9_offsets")
    start = 0; blocks = {}
    for pid in range(9):
        if pid in n3:
            times = np.arange(120, dtype=np.int64); length = 120
        else:
            o = offs[pid]; times = np.arange(o, o + 40, dtype=np.int64); length = 40
        blocks[pid] = {"start": start, "end": start + length, "length": length, "times": times}
        start += length
    if start != 600:
        raise RuntimeError("union layout size != 600")
    idx_n3 = np.concatenate([np.arange(blocks[p]["start"], blocks[p]["start"] + 120) for p in n3])
    idx_n9 = []
    for pid in range(9):
        if pid in n3:
            st = blocks[pid]["start"] + offs[pid]
        else:
            st = blocks[pid]["start"]
        idx_n9.extend(range(st, st + 40))
    idx_n9 = np.asarray(idx_n9, dtype=np.int64)
    return {"n3_pids": n3, "n9_offsets": offs, "blocks": blocks, "N": 600,
            "idx_N3": idx_n3, "idx_N9": idx_n9}


def segments_from_manifest_r12f(X_pool, Y_pool, manifest, alloc):
    Xseg = {}; Yseg = {}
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
        raise ValueError(alloc)
    return Xseg, Yseg, folds


def build_union_target_r12f(Y_pool, layout):
    out = np.zeros((int(layout["N"]), Y_pool.shape[2]), dtype=np.float64)
    for pid, b in layout["blocks"].items():
        st, en, times = int(b["start"]), int(b["end"]), np.asarray(b["times"])
        out[st:en] = Y_pool[pid, times, :]
    return out


def embed_square(Q_local: np.ndarray, idx: np.ndarray, N: int) -> np.ndarray:
    Q = np.asarray(Q_local, dtype=np.float64); idx = np.asarray(idx, dtype=np.int64)
    if Q.shape != (idx.size, idx.size):
        raise ValueError("embed_square shape mismatch")
    out = np.zeros((N, N), dtype=np.float64)
    out[np.ix_(idx, idx)] = Q
    return out


def embed_rect(L_local: np.ndarray, idx: np.ndarray, N: int) -> np.ndarray:
    L = np.asarray(L_local, dtype=np.float64); idx = np.asarray(idx, dtype=np.int64)
    if L.shape[1] != idx.size:
        raise ValueError("embed_rect shape mismatch")
    out = np.zeros((L.shape[0], N), dtype=np.float64)
    out[:, idx] = L
    return out


# ---------------- target covariance estimators / surrogates ----------------

def ar1_cov_time(phi: float, T: int = 120) -> np.ndarray:
    idx = np.arange(T)
    return float(phi) ** np.abs(idx[:, None] - idx[None, :])


def ma2_cov_time(theta1: float = 0.9, theta2: float = -0.8, T: int = 120) -> np.ndarray:
    g0 = 1.0 + theta1 * theta1 + theta2 * theta2
    g1 = theta1 + theta1 * theta2
    g2 = theta2
    acf = np.zeros(T)
    acf[0] = 1.0
    if T > 1:
        acf[1] = g1 / g0
    if T > 2:
        acf[2] = g2 / g0
    idx = np.arange(T)
    return acf[np.abs(idx[:, None] - idx[None, :])]


def estimate_ar1_pooled(Y: np.ndarray, ar_clip: float = AR_CLIP):
    A = np.asarray(Y, dtype=np.float64)
    if A.ndim == 2:
        A = A[:, :, None]
    if A.ndim != 3:
        raise ValueError("Y must be (P,T,q)")
    Ac = A - A.mean(axis=1, keepdims=True)
    num = float(np.sum(Ac[:, 1:, :] * Ac[:, :-1, :]))
    den = float(np.sum(Ac[:, :-1, :] * Ac[:, :-1, :]))
    rho = num / den if den > 0 else 0.0
    rho = float(np.clip(rho, -ar_clip, ar_clip))
    var = np.mean(A * A, axis=(0, 1))
    return {"rho": rho, "roi_variances": var}


def estimate_tapered_empirical(Y: np.ndarray, K: int = TAPER_K):
    A = np.asarray(Y, dtype=np.float64)
    if A.ndim == 2:
        A = A[:, :, None]
    if A.ndim != 3:
        raise ValueError("Y must be (P,T,q)")
    P, T, q = A.shape
    Ac = A - A.mean(axis=1, keepdims=True)
    acf = np.zeros(K + 1)
    den = float(np.sum(Ac * Ac))
    if den <= 0:
        raise ValueError("zero variance target series")
    for k in range(K + 1):
        if k == 0:
            acf[k] = 1.0
        else:
            num = float(np.sum(Ac[:, k:, :] * Ac[:, :-k, :]))
            acf[k] = num / den
    w = np.array([1.0 - k / float(K + 1) for k in range(K + 1)])
    acf_t = acf * w; acf_t[0] = 1.0
    idx = np.arange(T)
    lag = np.abs(idx[:, None] - idx[None, :])
    R = np.where(lag <= K, acf_t[np.minimum(lag, K)], 0.0)
    ev = np.linalg.eigvalsh(R)
    if ev.min() < -1e-10:
        e, Q = np.linalg.eigh(R)
        e = np.maximum(e, 0.0)
        R = Q @ np.diag(e) @ Q.T
        d = np.sqrt(np.maximum(np.diag(R), 1e-12))
        R = R / np.outer(d, d)
    var = np.mean(A * A, axis=(0, 1))
    return {"R": R, "acf_raw": acf, "acf_tapered": acf_t, "roi_variances": var, "K": int(K)}


def phase_surrogate_multivariate(Y: np.ndarray, rng: np.random.Generator, center: bool = False) -> np.ndarray:
    Y = np.asarray(Y, dtype=np.float64)
    P, T, q = Y.shape
    Z = Y - Y.mean(axis=1, keepdims=True) if center else Y
    F = np.fft.rfft(Z, axis=1)
    nf = F.shape[1]
    out = np.empty_like(Y)
    for p in range(P):
        theta = np.zeros(nf, dtype=np.float64)
        if nf > 2:
            theta[1:nf - 1] = rng.uniform(0.0, 2.0 * np.pi, size=nf - 2)
        Fp = F[p] * np.exp(1j * theta)[:, None]
        out[p] = np.fft.irfft(Fp, n=T, axis=0)
    return out


# ---------------- general block-covariance Gaussian moments ----------------

def _trace_C_Sigma(C, blocks):
    total = 0.0
    for st, en, R in blocks:
        total += float(np.sum(C[st:en, st:en] * R))
    return total


def _trace_C_Sigma_sq(C, blocks):
    N = C.shape[0]
    M = np.empty_like(C)
    for st, en, R in blocks:
        M[:, st:en] = C[:, st:en] @ R
    return float(np.sum(M * M.T))


def _apply_Sigma(mat, blocks):
    out = np.empty_like(mat)
    for st, en, R in blocks:
        out[st:en] = R @ mat[st:en]
    return out


def _alignment_trace(L, train_blocks, eval_blocks):
    m = L.shape[0]
    total = 0.0
    for est, een, Re in eval_blocks:
        Lb = L[est:een, :]
        for bst, ben, Rb in train_blocks:
            X = Lb[:, bst:ben]
            total += float(np.sum((Re @ X) * (X @ Rb)))
    return total


def energy_moments_blocks(C: np.ndarray, train_blocks, q: int = Q_ROIS_DEFAULT,
                          factor_mean: float = 1.0, factor_sq: float = 1.0) -> dict[str, float]:
    """Zero-mean energy-contrast moments repeated identically across q independent ROIs."""
    C = np.asarray(C, dtype=np.float64)
    tr1 = _trace_C_Sigma(C, train_blocks)
    tr2 = _trace_C_Sigma_sq(C, train_blocks)
    return {"mean": float(factor_mean) * tr1,
            "var": (2.0 / float(q)) * float(factor_sq) * tr2}


def general_moments(C: np.ndarray, L: np.ndarray, train_blocks, eval_blocks,
                    m: int, q: int = Q_ROIS_DEFAULT, factor_mean: float = 1.0,
                    factor_sq: float = 1.0, mu_y: np.ndarray | None = None,
                    mu_e: np.ndarray | None = None) -> dict[str, float]:
    """Exact Gaussian quadratic/bilinear interaction moments for common ROI covariance shape.

    train_blocks/eval_blocks: list of (start_row, end_row, covariance_block) partitioning
    union training coordinates and stacked evaluation rows. ROBUST TO OVERLAP: callers
    construct blocks on union rows and covariance blocks pulled back to the union times.
    If mu_y (N,q_roi) and mu_e (m,q_roi) are provided, nonzero-mean formulas are used with
    factor_mean=factor_sq=1 (covariance blocks include true scales).
    """
    C = np.asarray(C, dtype=np.float64); L = np.asarray(L, dtype=np.float64)
    tr1 = _trace_C_Sigma(C, train_blocks)
    tr2 = _trace_C_Sigma_sq(C, train_blocks)
    e_mean = float(factor_mean) * tr1
    e_var = (2.0 / float(q)) * float(factor_sq) * tr2
    ta = _alignment_trace(L, train_blocks, eval_blocks)
    a_mean = 0.0
    a_var = (4.0 / (float(m) * float(m) * float(q))) * float(factor_sq) * ta
    ea_cov = 0.0
    if mu_y is not None or mu_e is not None:
        qq = int(q)
        if mu_y is None:
            mu_y_ = np.zeros((C.shape[0], qq))
        else:
            mu_y_ = np.asarray(mu_y, dtype=np.float64)
            if mu_y_.ndim == 1:
                mu_y_ = np.repeat(mu_y_[:, None], qq, axis=1)
        if mu_e is None:
            mu_e_ = np.zeros((m, qq))
        else:
            mu_e_ = np.asarray(mu_e, dtype=np.float64)
            if mu_e_.ndim == 1:
                mu_e_ = np.repeat(mu_e_[:, None], qq, axis=1)
        CY = C @ mu_y_
        muCmu = np.einsum("nr,nr->r", mu_y_, CY)
        e_mean = float(factor_mean) * tr1 + float(np.mean(muCmu))
        SCY = _apply_Sigma(CY, train_blocks)
        muCSCmu = np.einsum("nr,nr->r", CY, SCY)
        e_var = (2.0 / float(q)) * float(factor_sq) * tr2 + (4.0 / (float(q) ** 2)) * float(np.sum(muCSCmu))
        LmuY = L @ mu_y_
        a_mean = float(np.sum((-2.0 / (float(m) * float(q))) * np.einsum("mr,mr->r", mu_e_, LmuY)))
        U = L.T @ mu_e_
        SigU = _apply_Sigma(U, train_blocks)
        term1 = np.einsum("mr,mr->r", mu_e_, L @ SigU)
        V = L @ mu_y_
        SeV = _apply_Sigma(V, eval_blocks)
        LtSeV = L.T @ SeV
        term2 = np.einsum("nr,nr->r", mu_y_, LtSeV)
        a_var = (4.0 / (float(m) ** 2 * float(q))) * float(factor_sq) * ta + \
                (4.0 / (float(m) ** 2 * float(q) ** 2)) * float(np.sum(term1 + term2))
        inner = np.einsum("nr,nr->r", U, SCY)
        ea_cov = -4.0 / (float(m) * float(q) ** 2) * float(np.sum(inner))
    total_mean = e_mean + a_mean
    total_var = e_var + a_var + 2.0 * ea_cov
    return {"energy_mean": float(e_mean), "energy_var": float(e_var),
            "alignment_mean": float(a_mean), "alignment_var": float(a_var),
            "energy_alignment_cov": float(ea_cov),
            "total_mean": float(total_mean), "total_var": float(total_var)}


def build_union_blocks_r12f(layout, R_by_pid: Mapping[int, np.ndarray]):
    """Blocks on the 600-row union layout with covariance block pulled back to block times."""
    blocks = []
    for pid, b in layout["blocks"].items():
        st, en = int(b["start"]), int(b["end"])
        times = np.asarray(b["times"], dtype=np.int64)
        R = np.asarray(R_by_pid[pid], dtype=np.float64)
        blocks.append((st, en, R[np.ix_(times, times)]))
    return blocks


def build_eval_blocks_r12f(R_eval_by_idx: Sequence[np.ndarray], T: int = 120):
    blocks = []
    for i, R in enumerate(R_eval_by_idx):
        blocks.append((i * T, (i + 1) * T, np.asarray(R, dtype=np.float64)))
    return blocks
