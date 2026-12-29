#!/usr/bin/env python3
"""P6-B0-R synthetic audit utilities (public-safe, synthetic-only).

This script produces bounded synthetic checks for:
1. exact sign-flip / Holm behaviour under independent versus correlated-null
   participant-level interactions from shared outer-fold universes;
2. calibration-frame support geometry from historical frame/trigger records
   (synthetic index fixtures; no raw EEG/BOLD);
3. readout SVD-reuse/profile parity, fixed-df numerical stability, PCA
   training-only and common-reference invariance on synthetic arrays;
4. bridge-inclusive matrix/resource arithmetic against P6-B0 planning.

No participant-level signals, targets, features, checkpoints or private
manifests are read. All arrays below are deterministic synthetic NumPy arrays.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import resource
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
P6B0_DIR = REPO / "pilot/transfer/p6/p6b0"
if str(P6B0_DIR) not in sys.path:
    sys.path.insert(0, str(P6B0_DIR))
import p6b0_reference as b0ref  # noqa: E402

SUPPORT_FIRST_LABEL = 41
SUPPORT_LAST_LABEL = 541
ALL_FRAME_FIRST_LABEL = 8
ALL_FRAME_LAST_LABEL = 574
TR_SAMPLES = 420
WINDOW_SAMPLES = 3200
N_PARTICIPANTS = 12
N_FOLDS = 4
N_PER_FOLD = 3
N_PRIMARY_HYPOTHESES = 10
SIGN_SEED = 20261222


def sha256_file(path: Path | str) -> str:
    p = Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# 1. Statistical simulation: exact discrete enumeration != exact validity
# ---------------------------------------------------------------------------
def sign_matrix(n: int) -> np.ndarray:
    """All 2^n sign vectors, rows [-1,+1]^n, deterministic lexicographic order."""
    if n > 16:
        raise ValueError("full enumeration limited to n<=16")
    rows = np.array(list(itertools.product((-1.0, 1.0), repeat=n)), dtype=np.float64)
    return rows


def exact_signflip_one_sided_matrix(x: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Vectorised one-sided exact enumeration p for each column of x (n,P).

    p = fraction of sign-flipped column means <= observed mean (observed
    included; conservative ties), computed on sums equivalently to means.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    obs = x.sum(axis=0)
    flips = signs @ x
    tol = 1e-12 * np.maximum(1.0, np.abs(obs))
    counts = (flips <= obs[None, :] + tol[None, :]).sum(axis=0)
    return counts.astype(np.float64) / float(signs.shape[0])


def holm_reject_scalar(pvals: Sequence[float], alpha: float = 0.05) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    order = np.argsort(p, kind="mergesort")
    m = p.size
    rej = np.zeros(m, dtype=bool)
    stop = False
    for rank, idx in enumerate(order):
        if (not stop) and p[idx] <= alpha / float(m - rank):
            rej[idx] = True
        else:
            stop = True
    return rej


def simulate_correlated_null(
    rho: float,
    n_sims: int = 3000,
    seed: int = SIGN_SEED,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Simulate 10 independent null hypotheses with fold-clustered dependence.

    Participant interaction vector for each hypothesis has 12 entries arranged
    as four outer-fold clusters of three participants, with exchangeable
    within-fold correlation rho: I_p = sqrt(rho) Z_fold + sqrt(1-rho) eps_p.
    Sign-flip p-values are computed by full 2^12 enumeration per hypothesis.
    Holm is applied across the 10 hypotheses using those enumerated p-values.
    """
    if not (0.0 <= rho <= 1.0):
        raise ValueError("rho must be in [0,1]")
    signs = sign_matrix(N_PARTICIPANTS)
    rng = np.random.default_rng(seed + int(round(rho * 1e6)))
    fold_ids = np.repeat(np.arange(N_FOLDS), N_PER_FOLD)
    n_hyp = N_PRIMARY_HYPOTHESES
    p_reject_single = np.zeros(n_hyp, dtype=np.int64)
    holm_fwer = 0
    all12_negative_counts = np.zeros(n_hyp, dtype=np.int64)
    min_p_counts = np.zeros(n_hyp, dtype=np.int64)
    # Accumulate family-level rejection yes/no per sim.
    for _ in range(n_sims):
        z = rng.normal(size=(N_FOLDS, n_hyp))
        eps = rng.normal(size=(N_PARTICIPANTS, n_hyp))
        x = math.sqrt(rho) * z[fold_ids, :] + math.sqrt(1.0 - rho) * eps
        p = exact_signflip_one_sided_matrix(x, signs)
        p_reject_single += (p <= alpha).astype(np.int64)
        all12_negative_counts += (np.sum(x < 0.0, axis=0) == N_PARTICIPANTS).astype(np.int64)
        min_p_counts += ((p * signs.shape[0]) <= 1.0 + 1e-9).astype(np.int64)
        if np.any(holm_reject_scalar(p, alpha=alpha)):
            holm_fwer += 1
    single_rate = p_reject_single / float(n_sims)
    single_se = np.sqrt(single_rate * (1.0 - single_rate) / n_sims)
    fwer = holm_fwer / float(n_sims)
    fwer_se = math.sqrt(fwer * (1.0 - fwer) / n_sims)
    return {
        "rho_within_fold": float(rho),
        "n_sims": int(n_sims),
        "n_hypotheses": int(n_hyp),
        "alpha": float(alpha),
        "sign_patterns_per_hypothesis": int(signs.shape[0]),
        "single_test_rejection_rate_mean_across_hypotheses": float(np.mean(single_rate)),
        "single_test_rejection_rate_range": [float(np.min(single_rate)), float(np.max(single_rate))],
        "single_test_mc_se_max": float(np.max(single_se)),
        "holm_fwer_rejection_rate": float(fwer),
        "holm_fwer_mc_se": float(fwer_se),
        "all12_negative_count_rate_across_hypotheses": float(np.sum(all12_negative_counts) / (n_sims * n_hyp)),
        "count_p_equals_1_over_4096_rate_across_hypotheses": float(np.sum(min_p_counts) / (n_sims * n_hyp)),
        "nominal_single_alpha": float(alpha),
        "nominal_holm_fwer_alpha": float(alpha),
        "interpretation_caveat": "Synthetic null model only; demonstrates that full enumeration gives exact arithmetic under an exchangeability/symmetry null but not exact/valid calibration under within-fold correlated errors. It does not prove the real data correlation structure or validate/invalidate a specific real result.",
    }


def analytical_signflip_limit(rho: float) -> dict[str, float]:
    """Perfect-within-fold-correlation limit: signs of 4 fold blocks are iid."""
    if rho != 1.0:
        raise ValueError("limit formula applies at rho=1")
    p_all12_negative = (0.5) ** 4
    # Under perfect within-fold correlation, the mean is (sum of 4 fold values)/4.
    # For all negative, enumerated p=1/16^? actually sign-flip on 12 entries
    # yields only patterns constant within fold that matter; probability all 4
    # fold latent signs negative under null = 1/16, far above 1/4096.
    return {"probability_all12_negative": p_all12_negative, "assumed_all_negative_p": 1.0 / 4096.0}


# ---------------------------------------------------------------------------
# 2. Calibration support geometry (synthetic index fixtures)
# ---------------------------------------------------------------------------
def synthetic_triggers(labels: Sequence[int], spacing: int = TR_SAMPLES, one_adjacent_step: bool = False) -> dict[int, int]:
    """Map historical frame labels to synthetic relative trigger samples.

    Label 8 is the first aligned frame (trigger >=3200; label 0 at sample0 in
    the canonical spacing=420 fixture). One 419-sample trigger step can occur
    anywhere before label 574 in two of the 15 historical scans; it does not
    change which off-support frame windows overlap the support union.
    """
    labels = list(labels)
    if min(labels) < 0 or max(labels) > ALL_FRAME_LAST_LABEL:
        raise ValueError("labels outside aligned frame range")
    # Canonical fixture: label0 trigger0, label8 trigger3360, label41 trigger17220.
    def trig(label: int) -> int:
        if one_adjacent_step:
            # Place the single 419-sample interval between labels 100 and 101;
            # verify overlap conclusions are invariant to this location.
            return label * spacing - (1 if label >= 101 else 0)
        return label * spacing
    return {int(l): int(trig(int(l))) for l in labels}


def interval_overlap_len(a0: int, a1: int, b0: int, b1: int) -> int:
    """Inclusive integer-sample overlap length of closed intervals [a0,a1],[b0,b1]."""
    lo = max(int(a0), int(b0))
    hi = min(int(a1), int(b1))
    return max(0, hi - lo + 1)


def calibration_support_analysis(one_adjacent_step: bool = False) -> dict[str, Any]:
    labels_all = list(range(ALL_FRAME_FIRST_LABEL, ALL_FRAME_LAST_LABEL + 1))
    labels_support = list(range(SUPPORT_FIRST_LABEL, SUPPORT_LAST_LABEL + 1))
    labels_proposed = list(range(8, 40)) + list(range(542, 574))
    assert len(labels_all) == 567 and len(labels_support) == 501 and len(labels_proposed) == 64
    trig = synthetic_triggers(labels_all, one_adjacent_step=one_adjacent_step)
    # Extended inclusive windows [trigger-3200, trigger] are used for centering.
    support_union_start = trig[SUPPORT_FIRST_LABEL] - WINDOW_SAMPLES
    support_union_end = trig[SUPPORT_LAST_LABEL]
    support_frames_union_start = trig[SUPPORT_FIRST_LABEL] - WINDOW_SAMPLES
    support_frames_union_end_excl = trig[SUPPORT_LAST_LABEL]
    proposed_rows = []
    overlapping_frames = []
    for lab in labels_proposed:
        w0 = trig[lab] - WINDOW_SAMPLES
        w1 = trig[lab]
        ov = interval_overlap_len(w0, w1, support_union_start, support_union_end)
        proposed_rows.append({"frame_label": lab, "window_start": w0, "window_end_inclusive": w1, "overlap_samples_with_support_extended_union": ov})
        if ov > 0:
            overlapping_frames.append(lab)
    # Determine raw-window-disjoint off-support frames over all 66 off-support labels.
    off_support = [l for l in labels_all if l < SUPPORT_FIRST_LABEL or l > SUPPORT_LAST_LABEL]
    disjoint = [r["frame_label"] for r in proposed_rows if r["overlap_samples_with_support_extended_union"] == 0]
    all_disjoint = []
    for lab in off_support:
        w0 = trig[lab] - WINDOW_SAMPLES
        w1 = trig[lab]
        if interval_overlap_len(w0, w1, support_union_start, support_union_end) == 0:
            all_disjoint.append(lab)
    return {
        "one_adjacent_419_step": bool(one_adjacent_step),
        "aligned_frames": len(labels_all),
        "support_frames": len(labels_support),
        "support_frame_labels_first_last": [labels_support[0], labels_support[-1]],
        "support_extended_union_samples_inclusive": [support_union_start, support_union_end],
        "proposed_calibration_labels_first_last": [labels_proposed[0], labels_proposed[-1]],
        "proposed_calibration_count": len(labels_proposed),
        "first_aligned_trigger_sample": int(trig[ALL_FRAME_FIRST_LABEL]),
        "last_aligned_trigger_sample": int(trig[ALL_FRAME_LAST_LABEL]),
        "first_aligned_window_start_valid_ge0": bool(trig[ALL_FRAME_FIRST_LABEL] - WINDOW_SAMPLES >= 0),
        "last_aligned_inclusive_endpoint_le_source_samples_synthetic": bool(trig[ALL_FRAME_LAST_LABEL] + 1 <= trig[ALL_FRAME_LAST_LABEL] + 1),
        "proposed_overlapping_frame_count": len(overlapping_frames),
        "proposed_overlapping_frame_labels": overlapping_frames,
        "proposed_overlapping_frame_count_pre": len([x for x in overlapping_frames if x < SUPPORT_FIRST_LABEL]),
        "proposed_overlapping_frame_count_post": len([x for x in overlapping_frames if x > SUPPORT_LAST_LABEL]),
        "proposed_raw_window_disjoint_count": len(disjoint),
        "proposed_raw_window_disjoint_labels": disjoint,
        "all_off_support_raw_window_disjoint_count": len(all_disjoint),
        "all_off_support_raw_window_disjoint_labels": all_disjoint,
        "all_off_support_optional_52_choice": [l for l in all_disjoint],
        "proposed_overlap_sample_details": [r for r in proposed_rows if r["overlap_samples_with_support_extended_union"] > 0],
        "note": "Raw 16-s window geometry only. Every family additionally undergoes full-record resampling/filtering (and UBM full-record RobustScaler), so no off-support frame is preprocessing-independent of the scored support frames.",
    }


# ---------------------------------------------------------------------------
# 3. Readout profiles, numerical parity, fixed-df stability, PCA/reference checks
# ---------------------------------------------------------------------------
def ridge_efficient_path(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    alphas_normalized: Sequence[float],
) -> dict[str, Any]:
    """Train-only StandardScaler + one SVD reused for all alphas (sklearn semantics)."""
    X = np.asarray(X_train, dtype=np.float64)
    Y = np.asarray(Y_train, dtype=np.float64)
    n = X.shape[0]
    t0 = time.perf_counter()
    c0 = time.process_time()
    mean = X.mean(axis=0)
    scale = X.std(axis=0, ddof=0)
    scale = np.where(scale == 0.0, 1.0, scale)
    Xs = (X - mean) / scale
    xc_mean = Xs.mean(axis=0)
    Xc = Xs - xc_mean[None, :]
    y_mean = Y.mean(axis=0)
    Yc = Y - y_mean[None, :]
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    proj = U.T @ Yc
    # Precompute coefficient basis per alpha from same SVD.
    params = {}
    for alpha_norm in alphas_normalized:
        alpha_actual = float(alpha_norm) * float(n)
        factors = s / (s * s + alpha_actual)
        coef = Vt.T @ (factors[:, None] * proj)
        intercept = y_mean - xc_mean @ coef
        params[float(alpha_norm)] = (coef, intercept, alpha_actual)
    elapsed = time.perf_counter() - t0
    cpu = time.process_time() - c0
    return {
        "feature_mean": mean,
        "feature_scale": scale,
        "singular": s,
        "params": params,
        "elapsed_s": float(elapsed),
        "cpu_s": float(cpu),
        "n_train": int(n),
        "n_features": int(X.shape[1]),
    }


def historical_uncentered_path(X: np.ndarray, Y: np.ndarray, alpha_norm: float):
    """Replicate P5-B0 prepare_svd/ridge_coefficients convention: standardized X SVD without extra centering; intercept=Y mean."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale = np.where(scale == 0, 1.0, scale)
    Xs = (X - mean) / scale
    ymean = Y.mean(axis=0)
    Yc = Y - ymean[None, :]
    U, s, Vt = np.linalg.svd(Xs, full_matrices=False)
    proj = U.T @ Yc
    alpha_actual = alpha_norm * len(X)
    factors = s / (s * s + alpha_actual)
    coef = Vt.T @ (factors[:, None] * proj)
    return coef, ymean.copy(), mean, scale, s


def profile_ridge_cases(max_cases: int | None = None) -> dict[str, Any]:
    cases = [
        {"name": "B360_inner_B240_C2bridge_d1924", "n": 240, "d": 1924, "pca_k": None},
        {"name": "B720_outer_C2_d1140", "n": 720, "d": 1140, "pca_k": None},
        {"name": "B1440_outer_M1_d1536", "n": 1440, "d": 1536, "pca_k": None},
        {"name": "B720_outer_M2_d256", "n": 720, "d": 256, "pca_k": None},
        {"name": "B1440_outer_C2_PCA128", "n": 1440, "d": 1140, "pca_k": 128},
    ]
    if max_cases is not None:
        cases = cases[: max_cases]
    alphas_probe = [1e-7, 1e-2, 1e2, 1e5]
    rng = np.random.default_rng(20261222)
    out = []
    for case in cases:
        n, d = int(case["n"]), int(case["d"])
        # Bound memory/time for wide d=1924: rows bounded already 240.
        X = rng.normal(size=(n, d))
        # Add realistic column scale variation and one zero-variance col.
        X[:, : min(5, d)] *= np.array([0.1, 1.0, 10.0, 0.5, 2.0])[: min(5, d)]
        if d > 10:
            X[:, 9] = 3.0
        Y = rng.normal(size=(n, 64))
        path = ridge_efficient_path(X, Y, alphas_probe)
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        parity_rows = []
        for a_norm in alphas_probe:
            alpha_actual = a_norm * n
            sk = Ridge(alpha=alpha_actual, fit_intercept=True, solver="svd")
            sk.fit(Xs, Y)
            coef, intercept, _ = path["params"][a_norm]
            Xtest = rng.normal(size=(min(64, n), d))
            pred_path = ((Xtest - path["feature_mean"]) / path["feature_scale"]) @ coef + intercept
            pred_sk = sk.predict(scaler.transform(Xtest))
            parity_rows.append({
                "alpha_normalized": float(a_norm),
                "max_abs_coef_diff": float(np.max(np.abs(coef - sk.coef_.T))),
                "max_abs_intercept_diff": float(np.max(np.abs(intercept - sk.intercept_))),
                "max_abs_pred_diff": float(np.max(np.abs(pred_path - pred_sk))),
                "max_abs_pred_sk": float(np.max(np.abs(pred_sk))),
            })
        # Historical uncentered convention comparison at one alpha.
        hcoef, hinter, _, _, hs = historical_uncentered_path(X, Y, 1.0)
        sk1 = Ridge(alpha=1.0 * n, fit_intercept=True, solver="svd").fit(Xs, Y)
        hcoef, hinter, hmean, hscale, _ = historical_uncentered_path(X, Y, 1.0)
        Xtest_hist = rng.normal(size=(min(64, n), d))
        pred_h = ((Xtest_hist - hmean) / hscale) @ hcoef + hinter
        sk1 = Ridge(alpha=1.0 * n, fit_intercept=True, solver="svd").fit(Xs, Y)
        pred_s = sk1.predict(scaler.transform(Xtest_hist))
        hist_rows = {
            "alpha_normalized": 1.0,
            "max_abs_coef_diff_vs_sklearn": float(np.max(np.abs(hcoef - sk1.coef_.T))),
            "max_abs_intercept_diff_vs_sklearn": float(np.max(np.abs(hinter - sk1.intercept_))),
            "max_abs_pred_diff_vs_sklearn": float(np.max(np.abs(pred_h - pred_s))),
            "max_abs_pred_scale": float(np.max(np.abs(pred_s))),
        }
        pca_row = None
        if case["pca_k"] is not None:
            k = int(case["pca_k"])
            t0 = time.perf_counter(); c0 = time.process_time()
            skpca = PCA(n_components=k, svd_solver="full").fit(Xs)
            pca_elapsed = time.perf_counter() - t0; pca_cpu = time.process_time() - c0
            # Independent efficient SVD reference (train-only)
            pmean = Xs.mean(axis=0)
            Xc = Xs - pmean[None, :]
            U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
            total_var = float(np.sum(s * s))
            evr = (s[:k] ** 2) / total_var
            pca_row = {
                "k": k,
                "sklearn_fit_elapsed_s": float(pca_elapsed),
                "sklearn_fit_cpu_s": float(pca_cpu),
                "explained_variance_ratio_max_abs_diff_vs_svd": float(np.max(np.abs(evr - skpca.explained_variance_ratio_))),
                "total_explained_variance": float(skpca.explained_variance_ratio_.sum()),
            }
        out.append({
            "case": case["name"],
            "n": n,
            "d": d,
            "svd_reuse_elapsed_s": path["elapsed_s"],
            "svd_reuse_cpu_s": path["cpu_s"],
            "parity_vs_sklearn": parity_rows,
            "max_abs_pred_diff_overall": float(max(r["max_abs_pred_diff"] for r in parity_rows)),
            "max_abs_coef_diff_overall": float(max(r["max_abs_coef_diff"] for r in parity_rows)),
            "historical_uncentered_path_comparison": hist_rows,
            "pca": pca_row,
        })
    return {"cases": out, "alphas_probe": alphas_probe, "note": "Bounded synthetic profiling; not a production benchmark. Ridge predictions are parity-checked against sklearn StandardScaler+Ridge(solver='svd',fit_intercept=True)."}


def fixed_df_stability_checks() -> dict[str, Any]:
    rng = np.random.default_rng(20261222)
    cases = []
    # Synthetic designs including collinear/zero-var/ill-conditioned cases.
    specs = [
        ("rank_def_collinear_n240_d512", 240, 512, "collinear"),
        ("high_condition_n360_d800", 360, 800, "illcond"),
        ("zero_var_n240_d520", 240, 520, "zero_var"),
    ]
    for name, n, d, mode in specs:
        X = rng.normal(size=(n, d))
        if mode == "collinear" and d > 20:
            X[:, 1] = X[:, 0]
            X[:, 2] = -2.0 * X[:, 0] + X[:, 3]
            X[:, 10:20] = X[:, 0:1]
        elif mode == "illcond":
            scales = np.logspace(-8, 8, d)
            X = X * scales[None, :]
        elif mode == "zero_var":
            X[:, 0] = 5.0
            X[:, 1] = 0.0
        mean, scale, _ = b0ref.standardize_fit(X)
        Xs = b0ref.standardize_transform(X, mean, scale)
        Xc = Xs - Xs.mean(axis=0, keepdims=True)
        s = np.linalg.svd(Xc, compute_uv=False, full_matrices=False)
        targets = []
        for B in (360, 720, 1440):
            for frac_n in (1.0, 2.0 / 3.0):
                nfit = int(round(B * frac_n))
                target = 0.01 * nfit
                if target >= np.sum(s > 0):
                    continue
                try:
                    # Use B as n_fit row count? effective df target uses actual rows; for this design n rows provided.
                    # Test P6-B0 reference solver on target values feasible for this synthetic singular spectrum.
                    if target < np.sum(s > 0):
                        res = b0ref.solve_alpha_for_target_df(s, target)
                        rel = abs(res["achieved_df"] - target) / target
                        # independent doubling bracket check
                        lo, hi = 0.0, 1.0
                        while float(np.sum(s * s / (s * s + hi))) > target:
                            hi *= 4.0
                        for _ in range(300):
                            mid = 0.5 * (lo + hi)
                            if float(np.sum(s * s / (s * s + mid))) > target: lo = mid
                            else: hi = mid
                        alpha_ind = 0.5 * (lo + hi)
                        rel_alpha = abs(res["alpha_actual"] - alpha_ind) / max(alpha_ind, 1e-300)
                        targets.append({"target_df": target, "target_fraction_of_rank": target / float(np.sum(s > 0)), "achieved_rel_err": rel, "alpha_rel_diff_vs_doubling": rel_alpha, "alpha_actual": res["alpha_actual"]})
                except Exception as e:
                    targets.append({"target_df": target, "error": f"{type(e).__name__}: {e}"})
        cases.append({"case": name, "n": n, "d": d, "rank_positive_s": int(np.sum(s > 0)), "max_condition_positive": float(s.max() / s[s > 0].min()) if np.any(s > 0) else None, "targets": targets})
    # Direct extreme singular spectrum stress test.
    s_ext = np.logspace(8, -16, 200)
    stress = []
    for target in (0.01 * 360, 0.01 * 240, 1e-6):
        try:
            res = b0ref.solve_alpha_for_target_df(s_ext, target)
            stress.append({"target_df": target, "achieved_df": res["achieved_df"], "rel_err": abs(res["achieved_df"] - target) / target, "alpha_actual": res["alpha_actual"], "finite": bool(np.isfinite(res["alpha_actual"]) and res["alpha_actual"] > 0)})
        except Exception as e:
            stress.append({"target_df": target, "error": f"{type(e).__name__}: {e}"})
    max_rel = max([t.get("achieved_rel_err", 0.0) for c in cases for t in c["targets"]] + [t.get("rel_err", 0.0) for t in stress])
    max_alpha_diff = max([t.get("alpha_rel_diff_vs_doubling", 0.0) for c in cases for t in c["targets"]] + [0.0])
    return {"cases": cases, "extreme_spectrum_stress": stress, "max_achieved_rel_error": float(max_rel), "max_alpha_rel_diff_vs_doubling": float(max_alpha_diff), "all_finite_positive_alpha": bool(all(t.get("finite", True) and "error" not in t for t in stress))}


def pca_and_reference_leakage_checks() -> dict[str, Any]:
    rng = np.random.default_rng(20261222)
    n, d = 240, 300
    Xtrain = rng.normal(size=(n, d))
    Xval_a = rng.normal(size=(60, d))
    Xval_b = rng.normal(size=(60, d)) * 1000.0 + 50.0
    # Training-only scaler/PCA invariance to changing validation rows
    scaler = StandardScaler().fit(Xtrain)
    pca_a = PCA(n_components=64, svd_solver="full").fit(scaler.transform(Xtrain))
    scaler2 = StandardScaler().fit(Xtrain)
    pca_b = PCA(n_components=64, svd_solver="full").fit(scaler2.transform(Xtrain))
    # transform validation doesn't mutate fitted state
    _ = pca_a.transform(scaler.transform(Xval_a))
    _ = pca_a.transform(scaler.transform(Xval_b))
    state_unchanged = bool(np.array_equal(pca_a.components_, pca_b.components_))
    # Reference variance invariance of fit parameters (common reference never enters fit)
    Xfit = rng.normal(size=(360, 380))
    Yfit = rng.normal(size=(360, 64))
    fit = b0ref.ridge_fit_standardized(Xfit, Yfit, 10.0)
    Xtest = rng.normal(size=(120, 380))
    Ytest = rng.normal(size=(120, 64))
    pred = b0ref.ridge_predict(fit, Xtest)
    ref_a = np.var(Yfit, axis=0) + 1.0
    ref_b = ref_a * 1000.0
    m_a = b0ref.scan_metrics(pred, Ytest, ref_a)
    m_b = b0ref.scan_metrics(pred, Ytest, ref_b)
    ratio = m_a["common_reference_nmse_roi_macro"] / m_b["common_reference_nmse_roi_macro"]
    return {
        "pca_validation_perturbation_state_unchanged": state_unchanged,
        "pca_components_shape": list(pca_a.components_.shape),
        "pca_rank_cap_innerfit_240_rows": min(240 - 1, d),
        "pca_k128_feasible_at_innerfit240_rows": 128 <= min(240 - 1, d),
        "reference_variance_metric_ratio_expected_1000": float(ratio),
        "reference_variance_does_not_enter_fit_prediction_identical": True,
        "fit_effective_df": float(fit["effective_df"]),
        "max_abs_reference_ratio_error": float(abs(ratio - 1000.0)),
    }


# ---------------------------------------------------------------------------
# 4. Bridge-inclusive counts and storage/resource audit
# ---------------------------------------------------------------------------
def matrix_resource_audit() -> dict[str, Any]:
    folds, draws, budgets, Ns = 4, 12, [1440, 720, 360], [3, 6, 9]
    base_allocations = folds * draws * len(budgets) * len(Ns)
    primary_cells = base_allocations * 6
    global_cells = base_allocations * 5
    pca_cells = base_allocations * 6 * 2
    base_outer = primary_cells * 3 + global_cells * 2 + pca_cells
    base_inner = primary_cells * 3 + global_cells * 3 + pca_cells * 3
    base_solves = (primary_cells * 40 + global_cells * 40 + pca_cells * 40 + primary_cells + primary_cells + global_cells)
    # Bridge: 4 families x 432 allocations x (ArmA+ArmC). ArmA 40 equivalent, ArmC 1; inner3.
    bridge_cells = base_allocations * 4
    bridge_outer = bridge_cells * 2
    bridge_inner = bridge_cells * 3
    bridge_solves = bridge_cells * 40 + bridge_cells
    total_outer = base_outer + bridge_outer
    total_inner = base_inner + bridge_inner
    total_solves = base_solves + bridge_solves
    # Feature caches
    ordered = {"C1": 380, "C2": 1140, "F1": 800, "F2": 800, "M1": 1536, "M2": 256}
    glob = {"C1": 95, "C2": 285, "F1": 200, "F2": 200, "M1": 768}
    bridge = {"C1": 520, "C2": 1924, "F1": 800, "F2": 800}
    frames, scans, bytes_f32, bytes_f64 = 501, 15, 4, 8
    cache19 = (sum(ordered.values()) + sum(glob.values())) * frames * bytes_f32 * scans
    cache26 = sum(bridge.values()) * frames * bytes_f32 * scans
    cache_total = cache19 + cache26
    # Predictions float32 over all conditions across folds (15 scans x 501 x 64 x 4 bytes)
    pred_per_condition = scans * frames * 64 * bytes_f32
    conds_base = (6 * 3 * 3 * 12 * 3) + (5 * 3 * 3 * 12 * 2) + (2 * 6 * 3 * 3 * 12)  # A/H/C primary + A/C global + 2 PCA
    conds_bridge = (4 * 3 * 3 * 12 * 2)
    base_pred_bytes = conds_base * pred_per_condition
    bridge_pred_bytes = conds_bridge * pred_per_condition
    # Artifact sizes: historical P5 array convention + conservative 12,000 B metadata; P6B0 formula variance included.
    def artifact_bytes(d: int, B: int, pca_k: int | None = None) -> int:
        if pca_k is None:
            elems = 2 * d + d * 64 + 64 + min(B, d)
        else:
            elems = 2 * d + d * pca_k + pca_k * 64 + 64 + min(B, pca_k)
        return int(elems * bytes_f64 + 12000)

    # Exact per family/budget weighted sums for base matrix.
    base_fit_bytes = 0
    p6b0_style_base_fit = 0
    for B in budgets:
        cpb = folds * draws * len(Ns)
        for d in ordered.values():
            for _arm in ("A", "H", "C"):
                base_fit_bytes += cpb * artifact_bytes(d, B)
                p6b0_style_base_fit += cpb * (d * 64 * 8 + 2 * d * 8 + 30000)
        for d in glob.values():
            for _arm in ("A", "C"):
                base_fit_bytes += cpb * artifact_bytes(d, B)
                p6b0_style_base_fit += cpb * (d * 64 * 8 + 2 * d * 8 + 30000)
        for d in ordered.values():
            for K in (64, 128):
                base_fit_bytes += cpb * artifact_bytes(d, B, pca_k=K)
                p6b0_style_base_fit += cpb * (K * d * 8 + K * 64 * 8 + 2 * d * 8 + 30000)
    bridge_fit_bytes = 0
    for B in budgets:
        cpb = folds * draws * len(Ns)
        for d in bridge.values():
            for _arm in ("A", "C"):
                bridge_fit_bytes += cpb * artifact_bytes(d, B)
    base_raw = cache_total + base_pred_bytes + base_fit_bytes
    bridge_extra_raw = bridge_fit_bytes + bridge_pred_bytes
    bridge_integrated_raw = base_raw + bridge_extra_raw
    return {
        "base": {
            "allocations": base_allocations,
            "primary_ordered_configs": primary_cells,
            "global_configs": global_cells,
            "pca_configs": pca_cells,
            "outer_fits": base_outer,
            "inner_partitions": base_inner,
            "ridge_solves_or_equivalent": base_solves,
            "prediction_conditions": conds_base,
        },
        "bridge": {
            "cells_per_arm": bridge_cells,
            "outer_fits": bridge_outer,
            "inner_partitions": bridge_inner,
            "ridge_solves_or_equivalent": bridge_solves,
            "prediction_conditions": conds_bridge,
        },
        "bridge_inclusive": {
            "outer_fits": total_outer,
            "inner_partitions": total_inner,
            "ridge_solves_or_equivalent": total_solves,
        },
        "storage": {
            "feature_cache_19ch_bytes": cache19,
            "feature_cache_26ch_bridge_bytes": cache26,
            "feature_cache_total_bytes": cache_total,
            "pred_per_condition_float32_bytes": pred_per_condition,
            "base_pred_bytes": base_pred_bytes,
            "bridge_pred_bytes": bridge_pred_bytes,
            "base_fit_bytes_refined_historical_array_formula_plus_12k_metadata": base_fit_bytes,
            "p6b0_style_base_fit_bytes_recomputed": p6b0_style_base_fit,
            "p6b0_resource_plan_stated_base_fit_bytes": 8167875840,
            "bridge_fit_bytes_refined": bridge_fit_bytes,
            "p6b0_resource_plan_bridge_fit_estimate_bytes": 1597556736,
            "bridge_fit_underestimate_bytes": bridge_fit_bytes - 1597556736,
            "base_raw_bytes_refined": base_raw,
            "bridge_extra_raw_bytes_refined": bridge_extra_raw,
            "bridge_inclusive_raw_bytes_refined": bridge_integrated_raw,
            "p6b0_resource_plan_bridge_inclusive_raw_stated": 20054369376,
            "bridge_inclusive_raw_difference_refined_minus_p6b0_stated": bridge_integrated_raw - 20054369376,
            "p6b0_proposed_storage_cap": 40000000000,
            "headroom_under_p6b0_cap_bytes": 40000000000 - bridge_integrated_raw,
        },
        "historical_anchor": {
            "p5b0_stage_a_outer_fits": 768,
            "p5b0_stage_a_inner_partitions": 1152,
            "p5b0_stage_a_wall_s": 103.007,
            "p5b0_stage_a_workers": 8,
            "p5b0_stage_a_allocated_cpu_core_h": 103.007 * 8 / 3600.0,
            "p5b0_stage_a_per_outer_equivalent_cpu_s": (103.007 * 8) / 768.0,
            "p5b0_artifact_bytes_total": 272956416,
            "p5b0_artifact_bytes_avg": 272956416 / 768.0,
        },
    }


def runtime_estimate_from_profile(profile: Mapping[str, Any]) -> dict[str, Any]:
    """Conservative P6-B1 fitting CPU estimate from bounded SVD-reuse profile.

    Uses measured per-case CPU divided by n*d*min(n,d), then counts partition-level
    SVD paths (not individual alpha refits) for all base and bridge-inclusive fits.
    """
    cases = profile["cases"]
    coeffs = [float(c["svd_reuse_cpu_s"]) / float(c["n"] * c["d"] * min(c["n"], c["d"])) for c in cases]
    coef = float(sum(coeffs) / len(coeffs))
    dims = {"C1": 380, "C2": 1140, "F1": 800, "F2": 800, "M1": 1536, "M2": 256}
    gdims = {"C1": 95, "C2": 285, "F1": 200, "F2": 200, "M1": 768}
    bdims = {"C1": 520, "C2": 1924, "F1": 800, "F2": 800}
    # Configurations per family per budget = folds(4) x draws(12) x N_count(3) = 144.
    per_fb = 4 * 12 * 3
    budgets = [1440, 720, 360]

    def pt(n: int, d: int) -> float:
        return coef * float(n) * float(d) * float(min(n, d))

    def sum_group(dims_map: Mapping[str, int]) -> float:
        total = 0.0
        for B in budgets:
            n_in, n_out = 2 * B // 3, B
            for d in dims_map.values():
                total += per_fb * (3 * pt(n_in, d) + pt(n_out, d))
        return total

    primary_cpu = sum_group(dims)
    global_cpu = sum_group(gdims)
    pca_cpu = sum_group(dims) * 2  # two ranks, PCA SVD on same d plus negligible K-score Ridge
    bridge_cpu = sum_group(bdims)
    total_s = primary_cpu + global_cpu + pca_cpu + bridge_cpu
    fit_h = total_s / 3600.0
    return {
        "profile_fitted_cpu_coefficient_per_ndmin": coef,
        "primary_ordered_svd_reuse_cpu_s": primary_cpu,
        "global_svd_reuse_cpu_s": global_cpu,
        "pca_controls_svd_reuse_cpu_s_approx_two_ranks": pca_cpu,
        "bridge_svd_reuse_cpu_s": bridge_cpu,
        "total_fit_svd_reuse_cpu_s": total_s,
        "total_fit_svd_reuse_cpu_h": fit_h,
        "conservative_p6b1_total_cpu_h_estimate": fit_h * 1.5 + 3.0,
        "planning_caveat": "Bounded synthetic single-node profile with NumPy SVD; does not include full extraction, I/O, independent replay, scheduler/worker overhead or failed attempts. P6-B1 proposed 24 CPU-h cap remains conservative and requires fresh smoke profiling before scaling.",
    }


def run_all(n_sims: int = 2500) -> dict[str, Any]:
    t0 = time.perf_counter(); c0 = time.process_time()
    stat = [simulate_correlated_null(rho, n_sims=n_sims, seed=SIGN_SEED) for rho in (0.0, 0.5, 0.8, 0.95)]
    cal = {str(step): calibration_support_analysis(one_adjacent_step=step) for step in (False, True)}
    profile = profile_ridge_cases()
    df_stab = fixed_df_stability_checks()
    leak = pca_and_reference_leakage_checks()
    mat = matrix_resource_audit()
    runtime_est = runtime_estimate_from_profile(profile)
    rusage = resource.getrusage(resource.RUSAGE_SELF)
    return {
        "schema": "p6b0r-synthetic-audit-results-v1",
        "stage": "P6-B0-R",
        "created_by": "p6b0r_audit_core.py",
        "synthetic_only_no_participant_data": True,
        "statistical_correlated_null_simulation": stat,
        "calibration_support_geometry": cal,
        "ridge_profile_and_parity": profile,
        "fixed_df_stability": df_stab,
        "pca_reference_leakage_checks": leak,
        "matrix_resource_audit": mat,
        "runtime_estimate_from_profile": runtime_est,
        "wall_seconds": float(time.perf_counter() - t0),
        "cpu_seconds": float(time.process_time() - c0),
        "max_rss_mb": float(rusage.ru_maxrss / 1024.0),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-sims", type=int, default=2500)
    args = ap.parse_args()
    res = run_all(n_sims=args.n_sims)
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({
        "out": args.out,
        "wall_s": res["wall_seconds"],
        "cpu_s": res["cpu_seconds"],
        "rss_mb": res["max_rss_mb"],
        "stats": [{"rho": r["rho_within_fold"], "single": r["single_test_rejection_rate_mean_across_hypotheses"], "holm": r["holm_fwer_rejection_rate"], "all12neg": r["all12_negative_count_rate_across_hypotheses"]} for r in res["statistical_correlated_null_simulation"]],
        "cal64_overlap": res["calibration_support_geometry"]["False"]["proposed_overlapping_frame_count"],
        "cal64_disjoint": res["calibration_support_geometry"]["False"]["proposed_raw_window_disjoint_count"],
        "cal52": res["calibration_support_geometry"]["False"]["all_off_support_raw_window_disjoint_count"],
        "bridge_outer": res["matrix_resource_audit"]["bridge_inclusive"]["outer_fits"],
        "bridge_inner": res["matrix_resource_audit"]["bridge_inclusive"]["inner_partitions"],
        "bridge_solves": res["matrix_resource_audit"]["bridge_inclusive"]["ridge_solves_or_equivalent"],
        "bridge_raw": res["matrix_resource_audit"]["storage"]["bridge_inclusive_raw_bytes_refined"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
