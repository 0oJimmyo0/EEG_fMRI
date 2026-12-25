#!/usr/bin/env python3
"""ICME-R16C-AUDIT additive hardened validation, RNG, and numerical library.

Does NOT modify any historical R9B/R10/R12H/R15B/R16A/R16B files.
Provides fail-closed validation, deterministic SHA-256 RNG derivation (never
Python hash()), exact float64 SVD Ridge with guarded denominators, and
explicit master-seed propagation for participant-grouped inner CV folds.

Official reference versions targeted:
  - Python 3.11.5, NumPy 2.4.2, SciPy 1.17.0, scikit-learn 1.8.0
  - sklearn.linear_model.Ridge(solver='svd', fit_intercept=True)
  - sklearn.preprocessing.StandardScaler(with_mean=True, with_std=True)
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats

MASTER_SEEDS = (42, 1024, 3407)
ALPHA_GRID_EXTENDED = (
    1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0
)
ALPHA_GRID_HISTORICAL = ALPHA_GRID_EXTENDED[:11]
FIXED_DF_RHO = 0.01
VAR_FLOOR = 1e-12
SCALE_FLOOR = 0.0


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: pathlib.Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_seed_u64(*parts: Any) -> int:
    """Deterministic cross-process 64-bit seed from semantic identifiers (no hash())."""
    payload = "|".join(str(p) for p in parts)
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big")


def derive_rng(master_seed: int, *task_parts: Any) -> np.random.Generator:
    """Derive an independent NumPy Generator from a master seed and task identifier."""
    if int(master_seed) not in MASTER_SEEDS and int(master_seed) < 0:
        raise ValueError(f"invalid master seed: {master_seed}")
    s = stable_seed_u64("icme-r16c-v1", int(master_seed), *task_parts)
    return np.random.default_rng(np.random.SeedSequence(s))


def check_positive_finite_variance(var: np.ndarray, *, floor: float = VAR_FLOOR, label: str = "var") -> np.ndarray:
    """Fail-closed check for target variance denominators (fixes r15b_engine.py:173 gap)."""
    v = np.asarray(var, dtype=np.float64)
    if v.ndim < 1 or v.size == 0:
        raise ValueError(f"{label}: empty variance array")
    if not np.isfinite(v).all():
        raise ValueError(f"{label}: non-finite variance detected")
    if np.any(v <= floor):
        bad = int(np.sum(v <= floor))
        mn = float(np.min(v))
        raise ValueError(f"{label}: {bad} ROI(s) have variance <= {floor} (min={mn:.3e})")
    return v


def validate_allocation_membership(
    alloc_pids: Sequence[str],
    universe_pids: Sequence[str],
    expected_n: int,
    *,
    eval_pids: Sequence[str] | None = None,
    n3_pids: Sequence[str] | None = None,
    arm_label: str | None = None,
) -> None:
    """Fail-closed subset & disjointness check (fixes r10_readout_lib.py:113 `>` bug)."""
    pids = [str(p) for p in alloc_pids]
    univ = [str(p) for p in universe_pids]
    p_set = set(pids)
    u_set = set(univ)
    if len(pids) != len(p_set):
        raise ValueError("duplicate participant in allocation")
    if len(univ) != len(u_set):
        raise ValueError("duplicate participant in universe")
    if len(pids) != int(expected_n):
        raise ValueError(f"expected {expected_n} participants, got {len(pids)}")
    if not p_set.issubset(u_set):
        extra = len(p_set - u_set)
        raise ValueError(f"allocation contains {extra} out-of-universe participant(s)")
    if eval_pids is not None:
        e_set = set(str(p) for p in eval_pids)
        overlap = p_set & e_set
        if overlap:
            raise ValueError(f"train/eval participant overlap detected (count={len(overlap)})")
    if arm_label == "N9" and p_set != u_set:
        raise ValueError("N9 must cover the entire universe")
    if arm_label == "N6" and n3_pids is not None:
        expected_n6 = u_set - set(str(p) for p in n3_pids)
        if p_set != expected_n6:
            raise ValueError("N6 must be the exact universe complement of N3")


def validate_support_frames(
    global_frames: Sequence[int],
    support_frames: Sequence[int],
    offset: int,
    length: int,
    *,
    require_contiguous: bool = False,
) -> dict[str, Any]:
    """Validate frame indexing against support slice and report continuity."""
    gf = [int(x) for x in global_frames]
    sf = [int(x) for x in support_frames]
    off, ln = int(offset), int(length)
    if off < 0 or ln <= 0 or off + ln > len(sf):
        raise ValueError("segment offset/length out of support bounds")
    expected = sf[off:off + ln]
    if gf != expected:
        raise ValueError("allocation global frame indices do not match support slice")
    if len(gf) != len(set(gf)):
        raise ValueError("duplicate frame index inside segment")
    if any(gf[i + 1] <= gf[i] for i in range(len(gf) - 1)):
        raise ValueError("non-increasing frame indices inside segment")
    gaps = [gf[i + 1] - gf[i] - 1 for i in range(len(gf) - 1) if gf[i + 1] - gf[i] > 1]
    is_contig = len(gaps) == 0
    if require_contiguous and not is_contig:
        raise ValueError(f"temporal discontinuity detected ({len(gaps)} gap(s))")
    # Run lengths of contiguous blocks
    runs = []
    cur = 1
    for i in range(len(gf) - 1):
        if gf[i + 1] == gf[i] + 1:
            cur += 1
        else:
            runs.append(cur)
            cur = 1
    if gf:
        runs.append(cur)
    return {
        "is_contiguous": is_contig,
        "n_gaps": len(gaps),
        "total_gap_frames": int(sum(gaps)),
        "n_contiguous_runs": len(runs),
        "contiguous_run_lengths": runs,
    }


def contiguous_runs_from_global_frames(global_frames: Sequence[int]) -> list[tuple[int, int]]:
    """Return list of (start_idx_in_support, length) for maximal contiguous runs."""
    gf = [int(x) for x in global_frames]
    if not gf:
        return []
    runs: list[tuple[int, int]] = []
    start = 0
    for i in range(1, len(gf)):
        if gf[i] != gf[i - 1] + 1:
            runs.append((start, i - start))
            start = i
    runs.append((start, len(gf) - start))
    return runs


def inner_folds_seeded(
    allocated_pids: Sequence[str],
    *,
    universe: int,
    seed_tag: str = "r10-inner3|20261222",
    master_seed: int | None = None,
) -> list[dict[str, Any]]:
    """Participant-grouped 3-fold inner CV with explicit seed propagation.

    When master_seed is None, reproduces historical R10 generator exactly.
    When master_seed is provided, derives an independent deterministic RNG.
    """
    pids = sorted(str(p) for p in allocated_pids)
    n = len(pids)
    if n not in (3, 6, 9):
        raise ValueError("inner fold participant count must be 3, 6, or 9")
    if len(pids) != len(set(pids)):
        raise ValueError("duplicate participant in inner fold input")
    if master_seed is None:
        payload = f"{seed_tag}|{int(universe)}|" + "|".join(pids)
        rng = np.random.default_rng(stable_seed_u64(payload))
    else:
        rng = derive_rng(int(master_seed), "inner3", int(universe), "|".join(pids))
    perm = [int(x) for x in rng.permutation(np.arange(n, dtype=np.int64))]
    chunk = n // 3
    folds = []
    for k in range(3):
        val = sorted(perm[k * chunk:(k + 1) * chunk])
        fit_slots = sorted(set(range(n)) - set(val))
        folds.append({"inner_fold": k, "fit_slots": fit_slots, "validation_slots": val})
    return folds


def canonical_partition_key(folds: Sequence[Mapping[str, Any]]) -> tuple[tuple[int, ...], ...]:
    """Order-invariant canonical key for a 3-fold partition of participant slots."""
    return tuple(sorted(tuple(sorted(int(x) for x in f["validation_slots"])) for f in folds))


def standardize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Training-only StandardScaler equivalent (ddof=0, constant cols -> scale=1)."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 1 or not np.isfinite(X).all():
        raise ValueError("invalid training feature matrix")
    mean = X.mean(axis=0)
    scale = X.std(axis=0, ddof=0)
    zero = scale <= SCALE_FLOOR
    scale_safe = np.where(zero, 1.0, scale)
    return mean, scale_safe, zero


def design_svd(X: np.ndarray) -> dict[str, Any]:
    mean, scale, zero = standardize_fit(X)
    Z = (np.asarray(X, dtype=np.float64) - mean[None, :]) / scale[None, :]
    dmean = Z.mean(axis=0)
    Zc = Z - dmean[None, :]
    U, s, vt = np.linalg.svd(Zc, full_matrices=False)
    return {
        "feature_mean": mean,
        "feature_scale": scale,
        "zero_variance_columns": zero,
        "design_mean": dmean,
        "U": U,
        "singular_values": s,
        "vt": vt,
        "n_train": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "rank": int(np.sum(s > 0.0)),
    }


def eval_Q(state: Mapping[str, Any], X_eval: np.ndarray) -> np.ndarray:
    Xe = np.asarray(X_eval, dtype=np.float64)
    if Xe.ndim != 2 or Xe.shape[1] != int(state["n_features"]) or not np.isfinite(Xe).all():
        raise ValueError("invalid evaluation feature matrix")
    Z = (Xe - state["feature_mean"][None, :]) / state["feature_scale"][None, :]
    Zc = Z - state["design_mean"][None, :]
    return Zc @ state["vt"].T


def effective_df(s: np.ndarray, alpha_actual: float) -> float:
    t = float(alpha_actual)
    if not (np.isfinite(t) and t > 0.0):
        raise ValueError("alpha_actual must be finite and > 0")
    s2 = np.asarray(s, dtype=np.float64) ** 2
    return float(np.sum(s2 / (s2 + t)))


def fixed_df_alpha_norm(s: np.ndarray, n_train: int, rho: float = FIXED_DF_RHO) -> dict[str, float]:
    s_arr = np.asarray(s, dtype=np.float64)
    rank = int(np.sum(s_arr > 0.0))
    target_df = float(rho) * float(n_train)
    if not (np.isfinite(target_df) and 0.0 < target_df < rank):
        raise ValueError(f"target_df={target_df} invalid for rank={rank}")
    s2 = s_arr * s_arr
    lo, hi = 0.0, 1.0
    while float(np.sum(s2 / (s2 + hi))) > target_df:
        hi *= 4.0
        if hi > 1e300:
            raise RuntimeError("fixed-df bracketing failed")
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi:
            break
        if float(np.sum(s2 / (s2 + mid))) > target_df:
            lo = mid
        else:
            hi = mid
    alpha_act = 0.5 * (lo + hi)
    achieved = float(np.sum(s2 / (s2 + alpha_act)))
    rel = abs(achieved - target_df) / target_df
    if not (np.isfinite(alpha_act) and alpha_act > 0.0 and rel <= 1e-6):
        raise RuntimeError("fixed-df bisection failed")
    return {
        "alpha_normalized": float(alpha_act / float(n_train)),
        "alpha_actual": float(alpha_act),
        "target_df": float(target_df),
        "achieved_df": float(achieved),
        "target_rel_error": float(rel),
    }


def ridge_cv_select(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    alpha_grid: Sequence[float] = ALPHA_GRID_EXTENDED,
    alpha_grid_hist: Sequence[float] = ALPHA_GRID_HISTORICAL,
    var_floor: float = VAR_FLOOR,
) -> dict[str, Any]:
    """Compute 3-fold participant-grouped CV loss curve and A/H/CV_1SE selections."""
    if len(folds) == 0:
        raise ValueError("empty CV folds")
    scores = np.zeros((len(folds), len(alpha_grid)), dtype=np.float64)
    min_var_in = float("inf")
    for fi, (fr, vr) in enumerate(folds):
        if len(fr) == 0 or len(vr) == 0:
            raise ValueError(f"empty fold slice at fold {fi}")
        if np.intersect1d(fr, vr).size > 0:
            raise ValueError(f"inner fold train/val row overlap at fold {fi}")
        Xf, Yf = X_tr[fr], Y_tr[fr]
        Xv, Yv = X_tr[vr], Y_tr[vr]
        var_in = check_positive_finite_variance(
            Yf.var(axis=0, ddof=0), floor=var_floor, label=f"inner_fold_{fi}_var_in"
        )
        min_var_in = min(min_var_in, float(np.min(var_in)))
        st = design_svd(Xf)
        Qv = eval_Q(st, Xv)
        s = st["singular_values"]
        U = st["U"]
        n_fit = float(st["n_train"])
        yf_mean = Yf.mean(axis=0, keepdims=True)
        Uy = U.T @ (Yf - yf_mean)
        pos = s > 0.0
        for gi, anorm in enumerate(alpha_grid):
            alpha_act = float(anorm) * n_fit
            fac = np.zeros_like(s)
            fac[pos] = s[pos] / (s[pos] ** 2 + alpha_act)
            pv = (Qv * fac[None, :]) @ Uy + yf_mean
            scores[fi, gi] = float(np.mean(np.mean((Yv - pv) ** 2, axis=0) / var_in))
    if not np.isfinite(scores).all():
        raise ValueError("non-finite inner CV scores")
    curve = scores.mean(axis=0)
    idx_A = int(np.argmin(curve))
    idx_H = int(np.argmin(curve[:len(alpha_grid_hist)]))
    se_best = float(np.std(scores[:, idx_A], ddof=1) / math.sqrt(float(len(folds)))) if len(folds) > 1 else 0.0
    idx_1se = int(np.where(curve <= curve[idx_A] + se_best)[0].max())
    return {
        "scores": scores,
        "curve": curve,
        "idx_A": idx_A,
        "idx_H": idx_H,
        "idx_1se": idx_1se,
        "se_best": se_best,
        "alpha_A": float(alpha_grid[idx_A]),
        "alpha_H": float(alpha_grid[idx_H]),
        "alpha_1se": float(alpha_grid[idx_1se]),
        "min_var_in": min_var_in,
    }


def holm_bonferroni(pvals: Sequence[float]) -> list[float]:
    """Holm step-down FWER adjustment (matches statsmodels multipletests method='holm')."""
    if len(pvals) == 0:
        raise ValueError("empty p-value sequence")
    pv = [float(p) for p in pvals]
    if any((not math.isfinite(p)) or p < 0.0 or p > 1.0 for p in pv):
        raise ValueError("invalid p-value in Holm adjustment")
    m = len(pv)
    order = sorted(range(m), key=lambda i: pv[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pv[idx])
        running = max(running, val)
        adj[idx] = running
    return adj


def paired_t_summary(x: np.ndarray) -> dict[str, float]:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2 or not np.isfinite(arr).all():
        raise ValueError("paired_t_summary requires finite 1D array with n>=2")
    n = arr.shape[0]
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1))
    se = sd / math.sqrt(float(n))
    if se <= 0.0:
        return {"mean": mu, "sd": sd, "se": 0.0, "ci_low": mu, "ci_high": mu, "t": 0.0, "p_t": 1.0 if mu == 0.0 else 0.0}
    tc = float(stats.t.ppf(0.975, df=n - 1))
    tt = stats.ttest_rel(arr, np.zeros_like(arr))
    return {
        "mean": mu, "sd": sd, "se": se,
        "ci_low": mu - tc * se, "ci_high": mu + tc * se,
        "t": float(tt.statistic), "p_t": float(tt.pvalue),
    }


def four_term_decomposition(P: np.ndarray, Y: np.ndarray, V: np.ndarray) -> dict[str, np.ndarray]:
    """Exact 4-term normalized MSE decomposition with closure check.

    NMSE = (mean_energy + temp_energy + mean_align + temp_align)
         = E[(P-Y)^2]/V
    """
    P64 = np.asarray(P, dtype=np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)
    V64 = check_positive_finite_variance(V, label="ref_var")
    if P64.shape != Y64.shape or P64.ndim != 3:
        raise ValueError("expected (n_eval, T, n_roi) arrays")
    P1 = P64.mean(axis=1)
    Y1 = Y64.mean(axis=1)
    Pt = P64 - P1[:, None, :]
    Yt = Y64 - Y1[:, None, :]
    V2 = V64[None, :]
    nmse = np.mean(np.mean((Y64 - P64) ** 2, axis=1) / V2, axis=1)
    mean_energy = np.mean((P1 * P1) / V2, axis=1)
    temp_energy = np.mean(np.mean(Pt * Pt, axis=1) / V2, axis=1)
    mean_align = np.mean((-2.0 * P1 * Y1) / V2, axis=1)
    temp_align = np.mean((-2.0 * np.mean(Pt * Yt, axis=1)) / V2, axis=1)
    zero_nmse = np.mean(np.mean(Y64 * Y64, axis=1) / V2, axis=1)
    closure = np.abs(nmse - (zero_nmse + mean_energy + temp_energy + mean_align + temp_align))
    return {
        "nmse": nmse,
        "zero_nmse": zero_nmse,
        "mean_energy": mean_energy,
        "temp_energy": temp_energy,
        "mean_align": mean_align,
        "temp_align": temp_align,
        "energy_nmse": mean_energy + temp_energy,
        "alignment_nmse": mean_align + temp_align,
        "closure_abs": closure,
    }


def check_resume_parity(a: Mapping[str, Any], b: Mapping[str, Any], *, tol: float = 1e-12) -> None:
    """Verify interrupted/resumed computation matches uninterrupted run."""
    if set(a.keys()) != set(b.keys()):
        raise ValueError("checkpoint/resume key mismatch")
    for k in a:
        va, vb = np.asarray(a[k], dtype=np.float64), np.asarray(b[k], dtype=np.float64)
        if va.shape != vb.shape:
            raise ValueError(f"checkpoint shape mismatch for {k}")
        if not np.allclose(va, vb, atol=tol, rtol=tol):
            raise ValueError(f"checkpoint value mismatch for {k}: max={float(np.max(np.abs(va-vb))):.3e}")


def validate_verification_coverage(expected_ids: Sequence[str], completed_ids: Sequence[str]) -> None:
    """Fail-closed check against missing verification cases or empty groups."""
    exp = set(expected_ids)
    comp = set(completed_ids)
    if not exp:
        raise ValueError("empty expected verification set")
    missing = exp - comp
    if missing:
        raise ValueError(f"missing {len(missing)} verification case(s)")


def check_unique_seeds(seeds: Sequence[int]) -> None:
    s = [int(x) for x in seeds]
    if not s:
        raise ValueError("empty seed list")
    if len(s) != len(set(s)):
        raise ValueError("duplicate seed detected")


def check_unique_partitions(keys: Sequence[tuple[tuple[int, ...], ...]]) -> None:
    if not keys:
        raise ValueError("empty partition list")
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate CV partition detected")
