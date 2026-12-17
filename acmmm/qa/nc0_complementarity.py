"""NC-0 / NC-0R functional complementarity utilities on ds006040 GRADON runs."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

import numpy as np


LAMBDA_GRID: tuple[float, ...] = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
PRIMARY_SUBS: tuple[str, ...] = ("sub-001", "sub-002", "sub-004", "sub-005", "sub-007", "sub-008", "sub-009")
ALL_SUBS: tuple[str, ...] = ("sub-001", "sub-002", "sub-004", "sub-005", "sub-006", "sub-007", "sub-008", "sub-009")


def parse_gradcpt_beh_tsv(
    tsv_path: Path,
    cutoff_mode: str = "comment_320",
) -> tuple[np.ndarray, np.ndarray]:
    """Parse a GRADON _beh.tsv using MoonBrainLab CPT_withinSubject1_v2.m RT assignment.

    cutoff_mode:
      - 'comment_320': RTCutOff = [560.0, 320.0] (70% / 40% of 800 ms per MATLAB comments).
      - 'literal_1120': RTCutOff = [560.0, 1120.0] (literal line 643 expression).
    """
    if cutoff_mode == "comment_320":
        c_high, c_low = 560.0, 320.0
    elif cutoff_mode == "literal_1120":
        c_high, c_low = 560.0, 1120.0
    else:
        raise ValueError(f"Unknown cutoff_mode: {cutoff_mode}")

    with tsv_path.open() as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))

    cur_rt = np.array([float(r["RT"]) for r in rows], dtype=np.float64)
    trials = np.array([int(r["Trial"]) for r in rows], dtype=np.int64)
    imgs = np.array([int(r["ImgType"]) for r in rows], dtype=np.int64)
    press_cond = int(rows[0]["PressedTask"])
    last_trial = int(trials[-1])

    fri = np.concatenate([[0], np.where(np.diff(trials) == 1)[0] + 1])
    rri = np.where(np.diff(trials) == 0)[0] + 1
    image_cat = imgs[fri]
    new_rt = np.zeros(last_trial, dtype=np.float64)

    if cur_rt[0] > 0.0:
        new_rt[0] = cur_rt[0]
    elif last_trial > 1 and 0.0 < cur_rt[fri[1]] < c_low:
        new_rt[0] = 800.0 + cur_rt[fri[1]]
    else:
        new_rt[0] = 0.0

    for i in range(1, last_trial):
        ti = fri[i]
        rt_val = cur_rt[ti]
        if rt_val > c_high or (0.0 < rt_val < c_low):
            if rt_val > c_high:
                new_rt[i] = rt_val
            elif new_rt[i - 1] <= 0.0:
                new_rt[i - 1] = rt_val + 800.0

    for i in range(1, last_trial):
        ti = fri[i]
        rt_val = cur_rt[ti]
        if c_low <= rt_val <= c_high:
            if new_rt[i] == 0.0 and new_rt[i - 1] != 0.0:
                new_rt[i] = rt_val
            if new_rt[i] != 0.0 and new_rt[i - 1] == 0.0:
                new_rt[i - 1] = rt_val + 800.0
            if new_rt[i] == 0.0 and new_rt[i - 1] == 0.0:
                mid = 0.5 * (c_high + c_low)
                if rt_val <= mid and image_cat[i - 1] == press_cond:
                    new_rt[i - 1] = rt_val + 800.0
                elif rt_val > mid and image_cat[i - 1] == press_cond:
                    new_rt[i] = rt_val

    for ti in rri:
        t_idx = int(trials[ti]) - 1
        if new_rt[t_idx] == 0.0 and cur_rt[ti] > 0.0:
            new_rt[t_idx] = cur_rt[ti]

    assigned_rt = np.where(new_rt > 0.0, new_rt, np.nan)
    return image_cat, assigned_rt


def compute_run_trial_vtc(
    trial_img: np.ndarray,
    assigned_rt: np.ndarray,
    press_cond: int = 6,
    smooth_fwhm_trials: float | None = None,
) -> np.ndarray:
    """Compute Esterman et al. (2013) Variance Time Course (VTC) across 450 trials."""
    go_valid = (trial_img == press_cond) & np.isfinite(assigned_rt)
    if int(np.sum(go_valid)) < 2:
        raise ValueError("Insufficient valid Go responses to compute VTC")
    mu_rt = float(np.mean(assigned_rt[go_valid]))
    sd_rt = float(np.std(assigned_rt[go_valid]))
    if sd_rt <= 0.0:
        raise ValueError("Zero Go RT standard deviation")
    idx_all = np.arange(len(trial_img), dtype=np.float64)
    rt_interp = np.interp(idx_all, idx_all[go_valid], assigned_rt[go_valid])
    vtc = np.abs(rt_interp - mu_rt) / sd_rt
    if smooth_fwhm_trials is not None and smooth_fwhm_trials > 0.0:
        sigma = float(smooth_fwhm_trials) / (2.0 * np.sqrt(2.0 * np.log(2.0)))
        half = int(np.ceil(3.0 * sigma))
        kx = np.arange(-half, half + 1, dtype=np.float64)
        ker = np.exp(-0.5 * (kx / sigma) ** 2)
        ker /= np.sum(ker)
        # Normalized edge-renormalized convolution (no zero-padding bias)
        num = np.convolve(vtc, ker, mode="same")
        den = np.convolve(np.ones_like(vtc), ker, mode="same")
        vtc = num / den
    return vtc


def summarize_window_behavior(
    s245_onsets: np.ndarray,
    t0: float,
    t1: float,
    trial_img: np.ndarray,
    assigned_rt: np.ndarray,
    vtc_trials: np.ndarray,
    press_cond: int = 6,
) -> dict[str, float]:
    """Compute window-level behavioral endpoints for trials in [t0, t1)."""
    in_win = (s245_onsets >= t0) & (s245_onsets < t1)
    n_trials = int(np.sum(in_win))
    if n_trials < 1:
        raise ValueError(f"Empty behavioral window [{t0}, {t1})")
    go_mask = in_win & (trial_img == press_cond)
    n_go = int(np.sum(go_mask))
    go_valid = go_mask & np.isfinite(assigned_rt)
    n_go_valid = int(np.sum(go_valid))
    vtc_mean = float(np.mean(vtc_trials[in_win]))
    go_hit_rate = float(n_go_valid) / float(max(1, n_go))
    if n_go_valid >= 2:
        sd_rt = float(np.std(assigned_rt[go_valid]))
        log_sd_rt = float(np.log(max(sd_rt, 1e-3)))
    else:
        log_sd_rt = float("nan")
    return {
        "n_trials": float(n_trials),
        "n_go": float(n_go),
        "n_go_valid": float(n_go_valid),
        "vtc_mean": vtc_mean,
        "go_hit_rate": go_hit_rate,
        "log_sd_rt": log_sd_rt,
    }


def standardize_train_test(
    x_train: np.ndarray,
    x_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Train-only column standardization; zero out near-zero-variance columns."""
    mu = np.mean(x_train, axis=0, keepdims=True)
    sd = np.std(x_train, axis=0, keepdims=True)
    valid = sd > 1e-12
    sd_safe = np.where(valid, sd, 1.0)
    z_tr = np.where(valid, (x_train - mu) / sd_safe, 0.0)
    z_te = np.where(valid, (x_test - mu) / sd_safe, 0.0)
    return z_tr.astype(np.float64, copy=False), z_te.astype(np.float64, copy=False)


def block_ridge_predict(
    blocks_train: list[np.ndarray],
    y_train: np.ndarray,
    blocks_test: list[np.ndarray],
    lambdas: Iterable[float],
) -> np.ndarray:
    """Fit block-regularized ridge via exact dual Woodbury identity and predict on test."""
    lam_list = [float(lam) for lam in lambdas]
    if len(blocks_train) != len(blocks_test) or len(blocks_train) != len(lam_list):
        raise ValueError("Mismatched block/lambda counts")
    n_tr = y_train.shape[0]
    n_te = blocks_test[0].shape[0]
    y_mu = float(np.mean(y_train))
    y_c = y_train.astype(np.float64) - y_mu

    k_tr = np.zeros((n_tr, n_tr), dtype=np.float64)
    k_te = np.zeros((n_te, n_tr), dtype=np.float64)
    for x_tr, x_te, lam in zip(blocks_train, blocks_test, lam_list):
        z_tr, z_te = standardize_train_test(x_tr, x_te)
        inv_lam = 1.0 / lam
        k_tr += inv_lam * (z_tr @ z_tr.T)
        k_te += inv_lam * (z_te @ z_tr.T)

    k_tr[np.diag_indices(n_tr)] += 1.0
    alpha = np.linalg.solve(k_tr, y_c)
    return y_mu + k_te @ alpha


def _contiguous_blocked_splits(
    n_obs: int,
    n_folds: int = 3,
    min_train_obs: int = 4,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build contiguous blocked inner CV splits; refuse degenerate tiny-sample fits."""
    if n_obs < min_train_obs + 1:
        raise ValueError(
            f"Insufficient observations ({n_obs}) for non-degenerate inner CV "
            f"(requires >= {min_train_obs + 1} so every inner train fold has >= {min_train_obs} rows)"
        )
    eff_folds = min(n_folds, n_obs)
    idx = np.arange(n_obs)
    folds = np.array_split(idx, eff_folds)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for f in folds:
        mask = np.ones(n_obs, dtype=bool)
        mask[f] = False
        tr_idx = idx[mask]
        if len(tr_idx) < min_train_obs:
            raise ValueError(f"Inner train fold has {len(tr_idx)} < {min_train_obs} observations")
        splits.append((tr_idx, f))
    return splits


def select_lambdas_inner_cv(
    blocks_train: list[np.ndarray],
    y_train: np.ndarray,
    group_train: np.ndarray,
    inner_mode: str,
    candidate_tuples: list[tuple[float, ...]],
    min_train_obs: int = 4,
) -> tuple[float, ...]:
    """Select block penalties strictly within the training fold; break ties conservatively (max penalty)."""
    if inner_mode == "loso":
        uniq = sorted(set(group_train.tolist()))
        if len(uniq) < 2:
            raise ValueError("Inner LOSO requires >= 2 groups")
        splits = [
            (np.where(group_train != g)[0], np.where(group_train == g)[0])
            for g in uniq
        ]
        for tr_idx, _ in splits:
            if len(tr_idx) < min_train_obs:
                raise ValueError(f"Inner LOSO train fold has {len(tr_idx)} < {min_train_obs} observations")
    elif inner_mode == "contiguous":
        splits = _contiguous_blocked_splits(len(y_train), n_folds=3, min_train_obs=min_train_obs)
    else:
        raise ValueError(f"Unknown inner_mode: {inner_mode}")

    split_grams: list[tuple[list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray]] = []
    for tr_idx, va_idx in splits:
        g_tr_list: list[np.ndarray] = []
        g_va_list: list[np.ndarray] = []
        for blk in blocks_train:
            z_tr, z_va = standardize_train_test(blk[tr_idx], blk[va_idx])
            g_tr_list.append(z_tr @ z_tr.T)
            g_va_list.append(z_va @ z_tr.T)
        y_tr_f = y_train[tr_idx].astype(np.float64)
        y_mu = float(np.mean(y_tr_f))
        split_grams.append((g_tr_list, g_va_list, y_tr_f - y_mu, y_train[va_idx].astype(np.float64) - y_mu))

    best_tuple = candidate_tuples[0]
    best_mse = float("inf")
    for lam_tuple in candidate_tuples:
        fold_mses: list[float] = []
        for g_tr_list, g_va_list, y_tr_c, y_va_c in split_grams:
            n_tr_f = len(y_tr_c)
            k_tr = np.zeros((n_tr_f, n_tr_f), dtype=np.float64)
            k_va = np.zeros((len(y_va_c), n_tr_f), dtype=np.float64)
            for g_tr, g_va, lam in zip(g_tr_list, g_va_list, lam_tuple):
                inv_lam = 1.0 / lam
                k_tr += inv_lam * g_tr
                k_va += inv_lam * g_va
            k_tr[np.diag_indices(n_tr_f)] += 1.0
            alpha = np.linalg.solve(k_tr, y_tr_c)
            pred_c = k_va @ alpha
            fold_mses.append(float(np.mean((y_va_c - pred_c) ** 2)))
        macro_mse = float(np.mean(fold_mses))
        # Break ties conservatively toward larger regularization penalty sum
        if macro_mse < best_mse - 1e-12:
            best_mse = macro_mse
            best_tuple = lam_tuple
        elif abs(macro_mse - best_mse) <= 1e-12 and sum(lam_tuple) > sum(best_tuple):
            best_tuple = lam_tuple
    return best_tuple


def safe_pearson_r(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Pearson correlation returning NaN if either vector has zero variance."""
    if len(y_true) < 2:
        return float("nan")
    yt = y_true - np.mean(y_true)
    yp = y_pred - np.mean(y_pred)
    denom = float(np.sqrt(np.sum(yt * yt) * np.sum(yp * yp)))
    if denom <= 1e-12:
        return float("nan")
    return float(np.sum(yt * yp) / denom)


def _joint_candidate_tuples(n_blocks: int, lambda_grid: tuple[float, ...]) -> list[tuple[float, ...]]:
    """Bounded train-only joint regularization grid by semantic block (independent penalty per block)."""
    import itertools

    return list(itertools.product(lambda_grid, repeat=n_blocks))


def evaluate_loso_models(
    data_by_sub: dict[str, dict[str, np.ndarray]],
    subs: tuple[str, ...],
    target_key: str,
    model_blocks: dict[str, list[str]],
    lambda_grid: tuple[float, ...] = LAMBDA_GRID,
) -> dict[str, dict]:
    """Run participant-held-out LOSO evaluation with train-only joint block regularization."""
    results: dict[str, dict] = {}

    for model_name, block_names in model_blocks.items():
        per_sub: dict[str, dict[str, float]] = {}
        preds_by_sub: dict[str, np.ndarray] = {}
        for te_sub in subs:
            tr_subs = [s for s in subs if s != te_sub]
            y_tr = np.concatenate([data_by_sub[s][target_key] for s in tr_subs], axis=0)
            y_te = data_by_sub[te_sub][target_key]
            g_tr = np.concatenate(
                [np.full(len(data_by_sub[s][target_key]), i, dtype=np.int64) for i, s in enumerate(tr_subs)],
                axis=0,
            )

            if not block_names:
                y_pred = np.full(len(y_te), float(np.mean(y_tr)), dtype=np.float64)
                chosen: tuple[float, ...] = ()
            else:
                b_tr = [np.concatenate([data_by_sub[s][b] for s in tr_subs], axis=0) for b in block_names]
                b_te = [data_by_sub[te_sub][b] for b in block_names]
                cands = _joint_candidate_tuples(len(block_names), lambda_grid)
                chosen = select_lambdas_inner_cv(b_tr, y_tr, g_tr, inner_mode="loso", candidate_tuples=cands)
                y_pred = block_ridge_predict(b_tr, y_tr, b_te, chosen)

            mse = float(np.mean((y_te - y_pred) ** 2))
            r_val = safe_pearson_r(y_te, y_pred)
            per_sub[te_sub] = {"mse": mse, "r": r_val, "n": int(len(y_te)), "lambdas": list(chosen)}
            preds_by_sub[te_sub] = y_pred

        macro_mse = float(np.mean([per_sub[s]["mse"] for s in subs]))
        r_vals = [per_sub[s]["r"] for s in subs if np.isfinite(per_sub[s]["r"])]
        macro_r = float(np.mean(r_vals)) if r_vals else float("nan")
        results[model_name] = {
            "macro_mse": macro_mse,
            "macro_r": macro_r,
            "per_sub": per_sub,
            "preds_by_sub": preds_by_sub,
        }

    m0_key = "B0" if "B0" in results else ("M0" if "M0" in results else next(iter(model_blocks)))
    m0_mse = results[m0_key]["macro_mse"]
    for model_name in model_blocks:
        results[model_name]["macro_r2"] = 1.0 - (results[model_name]["macro_mse"] / m0_mse)
    return results


def evaluate_within_subject_run_disjoint(
    data_by_sub: dict[str, dict[str, np.ndarray]],
    subs: tuple[str, ...],
    target_key: str,
    model_blocks: dict[str, list[str]],
    lambda_grid: tuple[float, ...] = LAMBDA_GRID,
    min_train_obs: int = 4,
    n_inner_folds: int = 3,
) -> dict[str, dict]:
    """Secondary complete-run-disjoint (run-1 <-> run-2) within-participant evaluation.

    Run eligibility is derived directly from actual valid inner folds: both run-1 and run-2
    must produce valid contiguous blocked splits where every inner train fold has >= min_train_obs.
    """
    eligible_subs: list[str] = []
    excluded_subs: dict[str, str] = {}
    for s in subs:
        rid = data_by_sub[s]["run_id"]
        n0 = int(np.sum(rid == 0))
        n1 = int(np.sum(rid == 1))
        try:
            _contiguous_blocked_splits(n0, n_folds=n_inner_folds, min_train_obs=min_train_obs)
            _contiguous_blocked_splits(n1, n_folds=n_inner_folds, min_train_obs=min_train_obs)
            eligible_subs.append(s)
        except ValueError as exc:
            excluded_subs[s] = f"run0={n0}, run1={n1}: {exc}"

    if not eligible_subs:
        raise ValueError(f"No subjects pass inner-CV feasibility (min_train_obs={min_train_obs})")

    results: dict[str, dict] = {}
    for model_name, block_names in model_blocks.items():
        per_sub: dict[str, dict[str, float]] = {}
        for sub in eligible_subs:
            rid = data_by_sub[sub]["run_id"]
            y_all = data_by_sub[sub][target_key]
            fold_mses: list[float] = []
            fold_rs: list[float] = []
            for te_run in (0, 1):
                tr_mask = rid != te_run
                te_mask = rid == te_run
                y_tr = y_all[tr_mask]
                y_te = y_all[te_mask]
                if not block_names:
                    y_pred = np.full(len(y_te), float(np.mean(y_tr)), dtype=np.float64)
                else:
                    b_tr = [data_by_sub[sub][b][tr_mask] for b in block_names]
                    b_te = [data_by_sub[sub][b][te_mask] for b in block_names]
                    cands = _joint_candidate_tuples(len(block_names), lambda_grid)
                    chosen = select_lambdas_inner_cv(
                        b_tr,
                        y_tr,
                        np.zeros(len(y_tr), dtype=np.int64),
                        inner_mode="contiguous",
                        candidate_tuples=cands,
                        min_train_obs=min_train_obs,
                    )
                    y_pred = block_ridge_predict(b_tr, y_tr, b_te, chosen)
                fold_mses.append(float(np.mean((y_te - y_pred) ** 2)))
                fold_rs.append(safe_pearson_r(y_te, y_pred))
            sub_r_vals = [rv for rv in fold_rs if np.isfinite(rv)]
            per_sub[sub] = {
                "mse": float(np.mean(fold_mses)),
                "r": float(np.mean(sub_r_vals)) if sub_r_vals else float("nan"),
            }
        macro_mse = float(np.mean([per_sub[s]["mse"] for s in eligible_subs]))
        r_vals = [per_sub[s]["r"] for s in eligible_subs if np.isfinite(per_sub[s]["r"])]
        macro_r = float(np.mean(r_vals)) if r_vals else float("nan")
        results[model_name] = {
            "macro_mse": macro_mse,
            "macro_r": macro_r,
            "per_sub": per_sub,
            "eligible_subs": eligible_subs,
            "excluded_subs": excluded_subs,
        }

    m0_key = "B0" if "B0" in results else ("M0" if "M0" in results else next(iter(model_blocks)))
    m0_mse = results[m0_key]["macro_mse"]
    for model_name in model_blocks:
        results[model_name]["macro_r2"] = 1.0 - (results[model_name]["macro_mse"] / m0_mse)
    return results
