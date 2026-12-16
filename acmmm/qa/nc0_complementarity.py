"""NC-0 functional complementarity evaluation on ds006040 GRADON runs."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

import numpy as np


LAMBDA_GRID: tuple[float, ...] = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
PRIMARY_SUBS: tuple[str, ...] = ("sub-001", "sub-002", "sub-004", "sub-005", "sub-007", "sub-008", "sub-009")
ALL_SUBS: tuple[str, ...] = ("sub-001", "sub-002", "sub-004", "sub-005", "sub-006", "sub-007", "sub-008", "sub-009")


def parse_gradcpt_beh_tsv(tsv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Parse a GRADON _beh.tsv into trial ImgType (450,) and assigned RT in ms (450,)."""
    with tsv_path.open() as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    by_t: dict[int, list[dict[str, str]]] = {}
    for row in rows:
        by_t.setdefault(int(row["Trial"]), []).append(row)

    presses: list[float] = []
    for t in range(1, 451):
        for row in by_t.get(t, []):
            rt = float(row["RT"])
            if rt > 0.0:
                abs_ms = (t - 1) * 800.0 + rt
                if not presses or (abs_ms - presses[-1]) >= 150.0:
                    presses.append(abs_ms)

    trial_img = np.array([int(by_t[t][0]["ImgType"]) for t in range(1, 451)], dtype=np.int64)
    assigned_rt = np.full(450, np.nan, dtype=np.float64)
    for p_ms in presses:
        t = int(p_ms // 800.0) + 1
        rt = p_ms - (t - 1) * 800.0
        if t > 450:
            continue
        if rt < 150.0 and t > 1 and np.isnan(assigned_rt[t - 2]):
            assigned_rt[t - 2] = 800.0 + rt
        elif np.isnan(assigned_rt[t - 1]):
            assigned_rt[t - 1] = rt
    return trial_img, assigned_rt


def compute_run_trial_vtc(trial_img: np.ndarray, assigned_rt: np.ndarray) -> np.ndarray:
    """Compute Esterman et al. (2013) Variance Time Course (VTC) across 450 trials."""
    go_valid = (trial_img == 6) & np.isfinite(assigned_rt)
    if int(np.sum(go_valid)) < 2:
        raise ValueError("Insufficient valid Go responses to compute VTC")
    mu_rt = float(np.mean(assigned_rt[go_valid]))
    sd_rt = float(np.std(assigned_rt[go_valid]))
    if sd_rt <= 0.0:
        raise ValueError("Zero Go RT standard deviation")
    idx_all = np.arange(450, dtype=np.float64)
    rt_interp = np.interp(idx_all, idx_all[go_valid], assigned_rt[go_valid])
    return np.abs(rt_interp - mu_rt) / sd_rt


def summarize_window_behavior(
    s245_onsets: np.ndarray,
    t0: float,
    t1: float,
    trial_img: np.ndarray,
    assigned_rt: np.ndarray,
    vtc_trials: np.ndarray,
) -> dict[str, float]:
    """Compute window-level behavioral endpoints for trials in [t0, t1)."""
    in_win = (s245_onsets >= t0) & (s245_onsets < t1)
    n_trials = int(np.sum(in_win))
    if n_trials < 1:
        raise ValueError(f"Empty behavioral window [{t0}, {t1})")
    go_mask = in_win & (trial_img == 6)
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
    """Train-only column standardization; zero out zero-variance columns."""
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


def _contiguous_blocked_splits(n_obs: int, n_folds: int = 3) -> list[tuple[np.ndarray, np.ndarray]]:
    idx = np.arange(n_obs)
    if n_obs < n_folds:
        # Leave-one-out fallback when a single run has < 3 windows (e.g. sub-007 run-1)
        return [(np.delete(idx, i), np.array([i])) for i in range(n_obs)]
    folds = np.array_split(idx, n_folds)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for f in folds:
        mask = np.ones(n_obs, dtype=bool)
        mask[f] = False
        splits.append((idx[mask], f))
    return splits


def select_lambdas_inner_cv(
    blocks_train: list[np.ndarray],
    y_train: np.ndarray,
    group_train: np.ndarray,
    inner_mode: str,
    candidate_tuples: list[tuple[float, ...]],
) -> tuple[float, ...]:
    """Select block penalties strictly within the training fold."""
    if inner_mode == "loso":
        uniq = sorted(set(group_train.tolist()))
        splits = [
            (np.where(group_train != g)[0], np.where(group_train == g)[0])
            for g in uniq
        ]
    elif inner_mode == "contiguous":
        splits = _contiguous_blocked_splits(len(y_train), n_folds=3)
    else:
        raise ValueError(f"Unknown inner_mode: {inner_mode}")

    # Pre-standardize and precompute per-block Gram matrices per inner split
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
        if macro_mse < best_mse - 1e-12:
            best_mse = macro_mse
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


def evaluate_loso_models(
    data_by_sub: dict[str, dict[str, np.ndarray]],
    subs: tuple[str, ...],
    target_key: str,
    model_blocks: dict[str, list[str]],
    lambda_grid: tuple[float, ...] = LAMBDA_GRID,
) -> dict[str, dict]:
    """Run participant-held-out LOSO evaluation for nested models M0..Mk."""
    results: dict[str, dict] = {}
    base_lam_by_fold: dict[str, float] = {}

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
                chosen = ()
            else:
                b_tr = [np.concatenate([data_by_sub[s][b] for s in tr_subs], axis=0) for b in block_names]
                b_te = [data_by_sub[te_sub][b] for b in block_names]
                if len(block_names) == 1:
                    cands = [(lam,) for lam in lambda_grid]
                elif model_name == "M2":
                    cands = [(lam, lam) for lam in lambda_grid]
                elif len(block_names) == 3 and block_names[:2] == ["M1_hist", "M2_nuis"]:
                    base_lam = base_lam_by_fold[te_sub]
                    cands = [(base_lam, base_lam, lam) for lam in lambda_grid]
                elif len(block_names) == 4 and block_names[:2] == ["M1_hist", "M2_nuis"]:
                    base_lam = base_lam_by_fold[te_sub]
                    cands = [(base_lam, base_lam, l1, l2) for l1 in lambda_grid for l2 in lambda_grid]
                else:
                    cands = [tuple([lam] * len(block_names)) for lam in lambda_grid]

                chosen = select_lambdas_inner_cv(b_tr, y_tr, g_tr, inner_mode="loso", candidate_tuples=cands)
                if model_name == "M2":
                    base_lam_by_fold[te_sub] = chosen[0]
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

    m0_mse = results["M0"]["macro_mse"]
    for model_name in model_blocks:
        results[model_name]["macro_r2"] = 1.0 - (results[model_name]["macro_mse"] / m0_mse)
    return results


def evaluate_within_subject_run_disjoint(
    data_by_sub: dict[str, dict[str, np.ndarray]],
    subs: tuple[str, ...],
    target_key: str,
    model_blocks: dict[str, list[str]],
    lambda_grid: tuple[float, ...] = LAMBDA_GRID,
) -> dict[str, dict]:
    """Secondary complete-run-disjoint (run-1 <-> run-2) within-participant evaluation."""
    results: dict[str, dict] = {}
    base_lam_by_sub_run: dict[tuple[str, int], float] = {}

    for model_name, block_names in model_blocks.items():
        per_sub: dict[str, dict[str, float]] = {}
        for sub in subs:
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
                    if len(block_names) == 1:
                        cands = [(lam,) for lam in lambda_grid]
                    elif model_name == "M2":
                        cands = [(lam, lam) for lam in lambda_grid]
                    elif len(block_names) == 3 and block_names[:2] == ["M1_hist", "M2_nuis"]:
                        base_lam = base_lam_by_sub_run[(sub, te_run)]
                        cands = [(base_lam, base_lam, lam) for lam in lambda_grid]
                    elif len(block_names) == 4 and block_names[:2] == ["M1_hist", "M2_nuis"]:
                        base_lam = base_lam_by_sub_run[(sub, te_run)]
                        cands = [(base_lam, base_lam, l1, l2) for l1 in lambda_grid for l2 in lambda_grid]
                    else:
                        cands = [tuple([lam] * len(block_names)) for lam in lambda_grid]
                    chosen = select_lambdas_inner_cv(
                        b_tr, y_tr, np.zeros(len(y_tr), dtype=np.int64), inner_mode="contiguous", candidate_tuples=cands
                    )
                    if model_name == "M2":
                        base_lam_by_sub_run[(sub, te_run)] = chosen[0]
                    y_pred = block_ridge_predict(b_tr, y_tr, b_te, chosen)
                fold_mses.append(float(np.mean((y_te - y_pred) ** 2)))
                fold_rs.append(safe_pearson_r(y_te, y_pred))
            sub_r_vals = [rv for rv in fold_rs if np.isfinite(rv)]
            per_sub[sub] = {
                "mse": float(np.mean(fold_mses)),
                "r": float(np.mean(sub_r_vals)) if sub_r_vals else float("nan"),
            }
        macro_mse = float(np.mean([per_sub[s]["mse"] for s in subs]))
        r_vals = [per_sub[s]["r"] for s in subs if np.isfinite(per_sub[s]["r"])]
        macro_r = float(np.mean(r_vals)) if r_vals else float("nan")
        results[model_name] = {"macro_mse": macro_mse, "macro_r": macro_r, "per_sub": per_sub}

    m0_mse = results["M0"]["macro_mse"]
    for model_name in model_blocks:
        results[model_name]["macro_r2"] = 1.0 - (results[model_name]["macro_mse"] / m0_mse)
    return results
