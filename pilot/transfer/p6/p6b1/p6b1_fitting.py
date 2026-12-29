"""Production nested-CV Ridge/PCA fitting, scoring and amended statistical rules for P6-B1.

Numpy-only readout implementation with exact scikit-learn semantics:
- StandardScaler mean/ddof=0 scale with zero-variance columns centered zero/scale 1;
- Ridge(solver="svd", fit_intercept=True) objective alpha_actual=alpha_normalized*n_fit;
- fold-local inner/outer scaling and PCA (train-only, fail-closed rank cap);
- SVD reuse across all alpha candidates via precomputed U/V/projection;
- fixed effective-df inversion by 300-step bisection on fitting-partition singular values only;
- evaluator-only common-reference variance never passed to fitting/selection;
- amended A1 exploratory decision rule (no formal significance/FWER gate).
"""
from __future__ import annotations

import itertools
import math
from typing import Any, Mapping, Sequence

import numpy as np

from p6b1_common import (
    ALPHA_GRID_EXTENDED,
    ALPHA_GRID_HISTORICAL,
    FIXED_DF_RHO,
    P6B1Error,
    PCA_RANKS,
    PRIMARY_19CH_VARIANTS,
    GLOBAL_19CH_VARIANTS,
    BRIDGE_26CH_VARIANTS,
    REPRESENTATION_SPECS,
    SUPPORT,
    SUPPORT_COUNT,
    SUPPORT_START,
    SUPPORT_STOP,
)

SUPPORTED_LABEL = "DISCOVERY_COHORT_SUPPORTED_EXPLORATORY"
NOT_SUPPORTED_LABEL = "NOT_DISCOVERY_COHORT_SUPPORTED_EXPLORATORY"
TECHNICAL_INVALID_LABEL = "TECHNICAL_INVALID_OR_BLOCKED"


def _as_2d_float(X: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise P6B1Error(f"{name} must be non-empty 2D")
    if not np.isfinite(arr).all():
        raise P6B1Error(f"{name} contains non-finite values")
    return arr


def standardize_fit(X_train: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = _as_2d_float(X_train, "X_train")
    mean = X.mean(axis=0)
    scale = X.std(axis=0, ddof=0)
    zero_var = scale <= 0.0
    scale = np.where(zero_var, 1.0, scale)
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise P6B1Error("invalid standard-deviation scale")
    return mean, scale, zero_var


def standardize_transform(X: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    arr = _as_2d_float(X, "X")
    if arr.shape[1] != len(mean) or arr.shape[1] != len(scale):
        raise P6B1Error("standardize transform dimension mismatch")
    return (arr - np.asarray(mean, dtype=np.float64)[None, :]) / np.asarray(scale, dtype=np.float64)[None, :]


def prepare_design_state(
    X_train: np.ndarray, Y_train: np.ndarray, *, pca_rank: int | None = None
) -> dict[str, Any]:
    """Train-only StandardScaler + optional PCA + centered-design SVD state.

    The explicit centering of the standardized/PCA design matches
    sklearn.linear_model.Ridge(solver="svd", fit_intercept=True).
    """
    X = _as_2d_float(X_train, "X_train")
    Y = _as_2d_float(Y_train, "Y_train")
    if X.shape[0] != Y.shape[0]:
        raise P6B1Error("X/Y row count mismatch")
    n, d = X.shape
    feature_mean, feature_scale, zero_var = standardize_fit(X)
    Z = standardize_transform(X, feature_mean, feature_scale)
    pca_state: dict[str, Any] | None = None
    if pca_rank is not None:
        K = int(pca_rank)
        cap = min(max(n - 1, 0), d)
        if K < 1 or K > cap:
            raise P6B1Error(f"PCA rank {K} exceeds centered training rank cap {cap}")
        pca_mean = Z.mean(axis=0)
        Zc = Z - pca_mean[None, :]
        _, s_pca, vt_pca = np.linalg.svd(Zc, full_matrices=False)
        components = vt_pca[:K].copy()
        # Deterministic svd_flip convention: largest-|loading| entry positive.
        for row in range(components.shape[0]):
            idx = int(np.argmax(np.abs(components[row])))
            if components[row, idx] < 0:
                components[row] *= -1.0
        total_var = float(np.sum(s_pca * s_pca))
        explained = (s_pca[:K] ** 2) / total_var if total_var > 0 else np.zeros(K, dtype=np.float64)
        scores = Zc @ components.T
        pca_state = {
            "pca_mean": pca_mean,
            "components": components,
            "explained_variance_ratio": explained,
            "total_explained_variance_ratio": float(np.sum(explained)),
            "rank_cap": int(cap),
            "n_components": K,
        }
        design = scores
    else:
        design = Z
    design_mean = design.mean(axis=0)
    target_mean = Y.mean(axis=0)
    design_c = design - design_mean[None, :]
    target_c = Y - target_mean[None, :]
    U, singular, vt = np.linalg.svd(design_c, full_matrices=False)
    projection = U.T @ target_c
    if not (np.isfinite(singular).all() and np.isfinite(projection).all()):
        raise P6B1Error("non-finite SVD state")
    rank = int(np.sum(singular > 0.0))
    return {
        "feature_mean": feature_mean,
        "feature_scale": feature_scale,
        "zero_variance_columns": zero_var,
        "pca": pca_state,
        "design_mean": design_mean,
        "target_mean": target_mean,
        "singular_values": singular,
        "vt": vt,
        "projection": projection,
        "n_train": int(n),
        "n_features": int(d),
        "design_dimension": int(design.shape[1]),
        "rank": rank,
    }


def transform_design(state: Mapping[str, Any], X: np.ndarray) -> np.ndarray:
    Z = standardize_transform(X, state["feature_mean"], state["feature_scale"])
    pca = state.get("pca")
    if pca is not None:
        return (Z - pca["pca_mean"][None, :]) @ pca["components"].T
    return Z


def effective_df_from_singular(singular_values: np.ndarray, alpha_actual: float) -> float:
    s = np.asarray(singular_values, dtype=np.float64)
    if s.ndim != 1 or not np.isfinite(s).all() or np.any(s < 0):
        raise P6B1Error("invalid singular values for effective df")
    t = float(alpha_actual)
    if not np.isfinite(t) or t <= 0:
        raise P6B1Error("alpha_actual must be positive finite")
    s2 = s * s
    return float(np.sum(s2 / (s2 + t)))


def effective_df(state: Mapping[str, Any], alpha_actual: float) -> float:
    return effective_df_from_singular(state["singular_values"], alpha_actual)


def ridge_params(state: Mapping[str, Any], alpha_actual: float) -> dict[str, np.ndarray]:
    t = float(alpha_actual)
    if not np.isfinite(t) or t <= 0:
        raise P6B1Error("alpha_actual must be positive finite")
    s = np.asarray(state["singular_values"], dtype=np.float64)
    factors = s / (s * s + t)
    beta = np.asarray(state["vt"], dtype=np.float64).T @ (
        factors[:, None] * np.asarray(state["projection"], dtype=np.float64)
    )
    intercept = np.asarray(state["target_mean"], dtype=np.float64) - np.asarray(state["design_mean"], dtype=np.float64) @ beta
    if beta.shape != (int(state["design_dimension"]), len(state["target_mean"])):
        raise P6B1Error("Ridge coefficient shape mismatch")
    if intercept.shape != (len(state["target_mean"]),):
        raise P6B1Error("Ridge intercept shape mismatch")
    if not (np.isfinite(beta).all() and np.isfinite(intercept).all()):
        raise P6B1Error("non-finite Ridge parameters")
    return {"coef": beta, "intercept": intercept, "alpha_actual": t}


def predict_params(state: Mapping[str, Any], params: Mapping[str, np.ndarray], X_eval: np.ndarray) -> np.ndarray:
    design = transform_design(state, X_eval)
    coef = np.asarray(params["coef"], dtype=np.float64)
    intercept = np.asarray(params["intercept"], dtype=np.float64)
    if design.shape[1] != coef.shape[0] or coef.shape[1] != len(intercept):
        raise P6B1Error("prediction shape mismatch")
    out = design @ coef + intercept[None, :]
    if not np.isfinite(out).all():
        raise P6B1Error("non-finite prediction")
    return out


def solve_alpha_actual_for_df(singular_values: np.ndarray, target_df: float, iterations: int = 300) -> dict[str, Any]:
    s = np.asarray(singular_values, dtype=np.float64)
    if s.ndim != 1 or not np.isfinite(s).all() or np.any(s < 0):
        raise P6B1Error("invalid singular values")
    rank = int(np.sum(s > 0.0))
    target = float(target_df)
    if not np.isfinite(target) or target <= 0.0 or target >= rank * (1.0 - 1e-9) or target >= rank:
        raise P6B1Error(f"fixed-df target {target_df} must lie strictly in (0, positive rank={rank})")
    s2 = s * s

    def df_at(t: float) -> float:
        return float(np.sum(s2 / (s2 + t))) if t > 0 else float(rank)

    lo, hi = 0.0, 1.0
    while df_at(hi) > target:
        hi *= 4.0
        if hi > 1e300:
            raise P6B1Error("failed to bracket fixed-df target")
    for _ in range(int(iterations)):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi:
            break
        if df_at(mid) > target:
            lo = mid
        else:
            hi = mid
    alpha = 0.5 * (lo + hi)
    achieved = df_at(alpha)
    target_rel_error = abs(achieved - target) / target
    if not np.isfinite(alpha) or alpha <= 0 or target_rel_error > 1e-6:
        raise P6B1Error("fixed-df bisection failed convergence tolerance")
    return {
        "alpha_actual": float(alpha),
        "achieved_df": float(achieved),
        "target_df": target,
        "target_abs_error": float(abs(achieved - target)),
        "target_rel_error": float(target_rel_error),
        "iterations": int(iterations),
        "positive_rank": rank,
    }


def fixed_df_mapping(state: Mapping[str, Any], fraction: float = FIXED_DF_RHO, iterations: int = 300) -> dict[str, float]:
    rho = float(fraction)
    target_df = rho * float(state["n_train"])
    sol = solve_alpha_actual_for_df(state["singular_values"], target_df, iterations=iterations)
    alpha_actual = sol["alpha_actual"]
    alpha_norm = alpha_actual / float(state["n_train"])
    achieved = effective_df(state, alpha_actual)
    return {
        "rho": rho,
        "n_fit_rows": int(state["n_train"]),
        "target_df": float(target_df),
        "alpha_actual": float(alpha_actual),
        "alpha_normalized": float(alpha_norm),
        "achieved_df": float(achieved),
        "achieved_df_fraction": float(achieved / float(state["n_train"])),
        "target_rel_error": float(abs(achieved - target_df) / target_df),
    }


def scaled_nmse_roi_macro(pred: np.ndarray, target: np.ndarray, variance: np.ndarray) -> float:
    P = np.asarray(pred, dtype=np.float64)
    Y = np.asarray(target, dtype=np.float64)
    V = np.asarray(variance, dtype=np.float64)
    if P.shape != Y.shape or P.ndim != 2 or P.shape[1] != len(V):
        raise P6B1Error("scaled NMSE shape mismatch")
    if not (np.isfinite(P).all() and np.isfinite(Y).all() and np.isfinite(V).all()) or np.any(V <= 1e-12):
        raise P6B1Error("invalid scaled NMSE values")
    mse_roi = np.mean((Y - P) ** 2, axis=0)
    return float(np.mean(mse_roi / V))


def _concat_slots(segments: Mapping[int, Mapping[str, Any]], slots: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for slot in sorted(int(s) for s in slots):
        if slot not in segments:
            raise P6B1Error(f"missing allocated segment for slot {slot}")
        rec = segments[slot]
        xs.append(rec["x"]); ys.append(rec["y"])
    X = np.concatenate(xs, axis=0)
    Y = np.concatenate(ys, axis=0)
    if X.shape[0] != Y.shape[0] or not (np.isfinite(X).all() and np.isfinite(Y).all()):
        raise P6B1Error("invalid concatenated training rows")
    return X, Y


def inner_selection(
    segments: Mapping[int, Mapping[str, Any]],
    inner_folds: Sequence[Mapping[str, Any]],
    *,
    alpha_grid: Sequence[float] = ALPHA_GRID_EXTENDED,
    pca_rank: int | None = None,
    budget: int | None = None,
    return_states: bool = False,
) -> dict[str, Any]:
    """Run matched 3-fold participant-grouped Arm A inner selection curves."""
    if len(inner_folds) != 3:
        raise P6B1Error("inner selection requires exactly 3 participant-disjoint folds")
    grid = [float(a) for a in alpha_grid]
    if len(grid) == 0 or any((not np.isfinite(a)) or a <= 0 for a in grid):
        raise P6B1Error("invalid alpha grid")
    alloc_slots = set(int(k) for k in segments)
    seen_val: set[int] = set()
    per_alpha: dict[float, list[float]] = {a: [] for a in grid}
    fold_records = []
    for f in inner_folds:
        fit_slots = [int(s) for s in f["fit_slots"]]
        val_slots = [int(s) for s in f["validation_slots"]]
        if not fit_slots or not val_slots or set(fit_slots) & set(val_slots):
            raise P6B1Error("inner fit/validation slots overlap or empty")
        if not (set(fit_slots) | set(val_slots) <= alloc_slots) or (set(fit_slots) | set(val_slots)) != alloc_slots:
            raise P6B1Error("inner partition does not cover allocated participants")
        seen_val.update(val_slots)
        X_fit, Y_fit = _concat_slots(segments, fit_slots)
        if budget is not None:
            if len(X_fit) != (2 * int(budget)) // 3:
                raise P6B1Error("inner fit frame count differs from 2B/3")
            val_frame_count = sum(int(segments[s]["length"]) for s in val_slots)
            if val_frame_count != int(budget) // 3:
                raise P6B1Error("inner validation frame count differs from B/3")
        state = prepare_design_state(X_fit, Y_fit, pca_rank=pca_rank)
        var_in = Y_fit.var(axis=0, ddof=0)
        if not np.isfinite(var_in).all() or np.any(var_in <= 1e-12):
            raise P6B1Error("invalid inner-fit target variance")
        fold_scores: dict[float, float] = {}
        for alpha in grid:
            params = ridge_params(state, alpha * state["n_train"])
            vals = []
            for slot in val_slots:
                pred = predict_params(state, params, segments[slot]["x"])
                vals.append(scaled_nmse_roi_macro(pred, segments[slot]["y"], var_in))
            score = float(np.mean(vals))
            if not np.isfinite(score):
                raise P6B1Error("non-finite inner validation score")
            fold_scores[alpha] = score
            per_alpha[alpha].append(score)
        rec = {
            "inner_fold": int(f.get("inner_fold", len(fold_records))),
            "fit_slots": fit_slots,
            "validation_slots": val_slots,
            "fit_frames": int(len(X_fit)),
            "validation_frames": int(sum(int(segments[s]["length"]) for s in val_slots)),
            "fold_scores_by_alpha": fold_scores,
        }
        if return_states:
            rec["state"] = state
        fold_records.append(rec)
    if seen_val != alloc_slots:
        raise P6B1Error("inner validation folds do not cover allocated participants")
    curve = {a: float(np.mean(per_alpha[a])) for a in grid}
    selected = min(grid, key=lambda a: (curve[a], a))
    fold_best = [min(grid, key=lambda a: (rec["fold_scores_by_alpha"][a], a)) for rec in fold_records]
    agreement = float(sum(1 for a in fold_best if a == selected) / len(fold_best))
    return {
        "selected_alpha_normalized": float(selected),
        "alpha_curve_by_string": {str(a): curve[a] for a in grid},
        "alpha_grid": grid,
        "inner_folds": fold_records,
        "inner_fold_best_agrees_fraction": agreement,
        "tie_rule": "exact floating-point equality selects lowest numeric normalized alpha",
    }


def arm_h_selection_from_arm_a(arm_a: Mapping[str, Any]) -> dict[str, Any]:
    curve_a = {float(k): float(v) for k, v in arm_a["alpha_curve_by_string"].items()}
    hist = [float(a) for a in ALPHA_GRID_HISTORICAL]
    missing = [a for a in hist if a not in curve_a]
    if missing:
        raise P6B1Error("Arm A curves do not cover historical 11-point grid")
    curve_h = {a: curve_a[a] for a in hist}
    selected = min(hist, key=lambda a: (curve_h[a], a))
    return {
        "selected_alpha_normalized": float(selected),
        "alpha_curve_by_string": {str(a): curve_h[a] for a in hist},
        "alpha_grid": hist,
        "reuses_arm_a_inner_curves": True,
        "no_new_inner_fits": True,
    }


def fit_outer(
    segments: Mapping[int, Mapping[str, Any]],
    *,
    alpha_normalized: float,
    pca_rank: int | None = None,
) -> dict[str, Any]:
    X, Y = _concat_slots(segments, sorted(segments))
    state = prepare_design_state(X, Y, pca_rank=pca_rank)
    alpha = float(alpha_normalized)
    if not np.isfinite(alpha) or alpha <= 0:
        raise P6B1Error("outer alpha_normalized invalid")
    params = ridge_params(state, alpha * state["n_train"])
    return {
        "state": state,
        "params": params,
        "alpha_normalized": alpha,
        "alpha_actual": float(alpha * state["n_train"]),
        "achieved_df": effective_df(state, alpha * state["n_train"]),
        "n_fit_rows": int(state["n_train"]),
        "pca_rank": pca_rank,
    }


def fit_outer_fixed_df(
    segments: Mapping[int, Mapping[str, Any]],
    *,
    rho: float = FIXED_DF_RHO,
    pca_rank: int | None = None,
) -> dict[str, Any]:
    X, Y = _concat_slots(segments, sorted(segments))
    state = prepare_design_state(X, Y, pca_rank=pca_rank)
    mapping = fixed_df_mapping(state, fraction=rho)
    params = ridge_params(state, mapping["alpha_actual"])
    return {
        "state": state,
        "params": params,
        "mapping": mapping,
        "alpha_normalized": mapping["alpha_normalized"],
        "alpha_actual": mapping["alpha_actual"],
        "achieved_df": mapping["achieved_df"],
        "n_fit_rows": int(state["n_train"]),
        "pca_rank": pca_rank,
    }


def validate_allocation_and_build_segments(
    allocation: Mapping[str, Any],
    inner_def: Mapping[str, Any],
    slot_to_alias: Mapping[int, str],
    features_by_alias: Mapping[str, np.ndarray],
    targets_by_alias: Mapping[str, np.ndarray],
) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]]]:
    """Validate allocation/inner identity and slice allocated support-local segments."""
    alloc_slots = [int(s) for s in allocation["sorted_slots"]]
    if sorted(alloc_slots) != alloc_slots or len(set(alloc_slots)) != len(alloc_slots):
        raise P6B1Error("allocation slots invalid")
    if sorted(int(s) for s in slot_to_alias) != alloc_slots:
        raise P6B1Error("slot_to_alias does not cover exact allocated slots")
    if [int(s) for s in inner_def["sorted_slots"]] != alloc_slots:
        raise P6B1Error("inner partition slots differ from allocation slots")
    folds = list(inner_def["folds"])
    if len(folds) != 3:
        raise P6B1Error("inner partition must have 3 folds")
    segments: dict[int, dict[str, Any]] = {}
    total = 0
    slot_segments = {int(s["slot"]): s for s in allocation["slot_segments"]}
    if sorted(slot_segments) != alloc_slots:
        raise P6B1Error("allocation segments slots mismatch")
    seen_aliases: set[str] = set()
    for slot in alloc_slots:
        alias = str(slot_to_alias[slot])
        if alias in seen_aliases:
            raise P6B1Error("duplicate scan alias in allocation")
        seen_aliases.add(alias)
        if alias not in features_by_alias or alias not in targets_by_alias:
            raise P6B1Error("missing features or targets for allocated alias")
        x_full = np.asarray(features_by_alias[alias])
        y_full = np.asarray(targets_by_alias[alias])
        if x_full.ndim != 2 or x_full.shape[0] != SUPPORT_COUNT or y_full.shape != (SUPPORT_COUNT, 64):
            raise P6B1Error("feature/target support shape mismatch")
        if not (np.isfinite(x_full).all() and np.isfinite(y_full).all()):
            raise P6B1Error("feature/target non-finite in allocated support")
        seg = slot_segments[slot]
        start, end, length = int(seg["start"]), int(seg["end_exclusive"]), int(seg["length"])
        if not (0 <= start < end <= SUPPORT_COUNT) or end - start != length:
            raise P6B1Error("allocation segment out of support bounds")
        if int(allocation["frames_per_participant"]) != length:
            raise P6B1Error("allocation frames_per_participant mismatch")
        x = x_full[start:end].astype(np.float64, copy=False)
        y = y_full[start:end].astype(np.float64, copy=False)
        if x.shape[0] != length or y.shape[0] != length or not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise P6B1Error("allocated segment invalid")
        segments[slot] = {
            "alias": alias,
            "x": x,
            "y": y,
            "length": length,
            "segment_start": start,
            "segment_end": end,
            "support_row_start": SUPPORT_START + start,
            "support_row_end_inclusive": SUPPORT_START + end - 1,
        }
        total += length
    if total != int(allocation["budget"]) or total != int(allocation["total_frames"]):
        raise P6B1Error("allocated frame total differs from budget")
    # Validate inner partition exact slot coverage/sizes.
    n = int(allocation["n_participants"])
    for f in folds:
        fit_slots = [int(s) for s in f["fit_slots"]]
        val_slots = [int(s) for s in f["validation_slots"]]
        if sorted(fit_slots + val_slots) != alloc_slots or len(set(fit_slots + val_slots)) != n:
            raise P6B1Error("inner fold does not partition allocated slots")
        if len(val_slots) != n // 3 or len(fit_slots) != 2 * (n // 3) or set(fit_slots) & set(val_slots):
            raise P6B1Error("inner fold sizes/participant disjointness invalid")
    return segments, folds


def common_reference_variance_from_targets(targets_by_scan: Mapping[str, np.ndarray]) -> dict[str, Any]:
    keys = sorted(targets_by_scan)
    if not keys:
        raise P6B1Error("empty common-reference target scan set")
    blocks = []
    for k in keys:
        arr = np.asarray(targets_by_scan[k], dtype=np.float64)
        if arr.shape != (SUPPORT_COUNT, 64) or not np.isfinite(arr).all():
            raise P6B1Error("invalid support target array for common reference")
        blocks.append(arr)
    joined = np.concatenate(blocks, axis=0)
    mean = joined.mean(axis=0)
    variance = joined.var(axis=0, ddof=0)
    if not (np.isfinite(mean).all() and np.isfinite(variance).all()) or np.any(variance <= 1e-12):
        raise P6B1Error("invalid/near-zero common-reference variance")
    return {
        "mean": mean,
        "variance": variance,
        "summary": {
            "scan_count": len(keys),
            "fit_participant_count": 9,
            "support_frame_count": SUPPORT_COUNT,
            "joined_target_frame_count": int(len(joined)),
            "evaluator_only": True,
            "used_for_fitting_or_selection": False,
        },
    }


def scan_metrics(pred: np.ndarray, target: np.ndarray, reference_variance: np.ndarray) -> dict[str, Any]:
    P = np.asarray(pred, dtype=np.float64)
    Y = np.asarray(target, dtype=np.float64)
    V = np.asarray(reference_variance, dtype=np.float64)
    if P.shape != Y.shape or P.shape != (SUPPORT_COUNT, 64) or V.shape != (64,):
        raise P6B1Error("scan metric shape mismatch")
    if not (np.isfinite(P).all() and np.isfinite(Y).all() and np.isfinite(V).all()) or np.any(V <= 1e-12):
        raise P6B1Error("invalid scan metric inputs")
    err = Y - P
    mse_roi = np.mean(err * err, axis=0)
    yvar_roi = np.var(Y, axis=0, ddof=0)
    if np.any(yvar_roi <= 1e-12):
        raise P6B1Error("near-constant target ROI fails closed")
    pvar_roi = np.var(P, axis=0, ddof=0)
    r_list, r2_list = [], []
    for k in range(64):
        if pvar_roi[k] <= 1e-24:
            r = 0.0
        else:
            pc = P[:, k] - P[:, k].mean()
            yc = Y[:, k] - Y[:, k].mean()
            r = float(np.sum(pc * yc) / math.sqrt(float(np.sum(pc * pc) * np.sum(yc * yc))))
        r2 = float(1.0 - np.sum(err[:, k] ** 2) / np.sum((Y[:, k] - Y[:, k].mean()) ** 2))
        r_list.append(r); r2_list.append(r2)
    return {
        "raw_mse": float(np.mean(mse_roi)),
        "common_reference_nmse_roi_macro": float(np.mean(mse_roi / V)),
        "pearson_r_roi_macro": float(np.mean(r_list)),
        "r2_eval_roi_macro": float(np.mean(r2_list)),
        "bias": float(np.mean(np.mean(P - Y, axis=0))),
        "prediction_variance": float(np.mean(pvar_roi)),
        "target_variance": float(np.mean(yvar_roi)),
        "n_frames": SUPPORT_COUNT,
        "n_rois": 64,
    }


def enumerate_full_matrix() -> dict[str, Any]:
    """Explicitly enumerate complete matrix accounting from unchanged allocation design."""
    allocations = [
        (u, d, b, n)
        for u in range(4)
        for d in range(12)
        for b in (1440, 720, 360)
        for n in (3, 6, 9)
    ]
    if len(allocations) != 432:
        raise P6B1Error("matrix enumeration allocation count differs from 432")
    counts = {
        "allocations": 0,
        "base_outer_fits": 0,
        "base_inner_partitions": 0,
        "base_ridge_solves_or_equivalent": 0,
        "bridge_outer_fits": 0,
        "bridge_inner_partitions": 0,
        "bridge_ridge_solves_or_equivalent": 0,
    }
    for u, d, b, n in allocations:
        counts["allocations"] += 1
        # Primary ordered 19ch: arms A/H/C per family
        for _fam in PRIMARY_19CH_VARIANTS:
            counts["base_outer_fits"] += 3
            counts["base_inner_partitions"] += 3  # Arm A inner only
            counts["base_ridge_solves_or_equivalent"] += 40 + 1 + 1
        # Supporting global/native 19ch: Arm A/C (M2 native has no separate global)
        for _fam in GLOBAL_19CH_VARIANTS:
            counts["base_outer_fits"] += 2
            counts["base_inner_partitions"] += 3
            counts["base_ridge_solves_or_equivalent"] += 40 + 1
        # PCA controls ranks 64/128 on six ordered families, Arm A extended
        for _fam in PRIMARY_19CH_VARIANTS:
            for _rank in PCA_RANKS:
                counts["base_outer_fits"] += 1
                counts["base_inner_partitions"] += 3
                counts["base_ridge_solves_or_equivalent"] += 40
        # Historical 26ch bridge families Arm A/C
        for _fam in BRIDGE_26CH_VARIANTS:
            counts["bridge_outer_fits"] += 2
            counts["bridge_inner_partitions"] += 3
            counts["bridge_ridge_solves_or_equivalent"] += 40 + 1
    counts["bridge_inclusive_outer_fits"] = counts["base_outer_fits"] + counts["bridge_outer_fits"]
    counts["bridge_inclusive_inner_partitions"] = counts["base_inner_partitions"] + counts["bridge_inner_partitions"]
    counts["bridge_inclusive_ridge_solves_or_equivalent"] = (
        counts["base_ridge_solves_or_equivalent"] + counts["bridge_ridge_solves_or_equivalent"]
    )
    expected = {
        "base_outer_fits": 17280,
        "base_inner_partitions": 29808,
        "base_ridge_solves_or_equivalent": 404784,
        "bridge_outer_fits": 3456,
        "bridge_inner_partitions": 5184,
        "bridge_ridge_solves_or_equivalent": 70848,
        "bridge_inclusive_outer_fits": 20736,
        "bridge_inclusive_inner_partitions": 34992,
        "bridge_inclusive_ridge_solves_or_equivalent": 475632,
    }
    for k, v in expected.items():
        if counts[k] != v:
            raise P6B1Error(f"matrix accounting mismatch {k}: {counts[k]} != {v}")
    return counts


def _finite_scalar(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise P6B1Error(f"{name} must be numeric scalar")
    out = float(value)
    if not np.isfinite(out):
        raise P6B1Error(f"{name} must be finite")
    return out


def classify_representation(
    I_1440: float,
    I_720: float,
    participant_interactions_B1440: Sequence[float],
    outer_fold_means_B1440: Sequence[float],
    technical_invalidation: bool = False,
) -> dict[str, Any]:
    """Binding A1 exploratory classification (exact boundaries, no p/FWER gate)."""
    if technical_invalidation:
        return {
            "label": TECHNICAL_INVALID_LABEL,
            "supported": False,
            "criteria": {
                "c1_I_B1440_le_minus_0.01": False,
                "c2_I_B720_lt_0": False,
                "c3_negative_participants_B1440_ge_9_of_12": False,
                "c4_all_four_outer_fold_mean_B1440_negative": False,
                "c5_no_technical_invalidation": False,
            },
            "negative_participant_count_B1440": None,
            "technical_invalidation": True,
        }
    i1440 = _finite_scalar(I_1440, "I_1440")
    i720 = _finite_scalar(I_720, "I_720")
    parts = [_finite_scalar(x, f"participant[{i}]") for i, x in enumerate(participant_interactions_B1440)]
    folds = [_finite_scalar(x, f"fold[{i}]") for i, x in enumerate(outer_fold_means_B1440)]
    if len(parts) != 12:
        raise P6B1Error("participant interactions must have length 12")
    if len(folds) != 4:
        raise P6B1Error("outer fold means must have length 4")
    neg = int(sum(x < 0.0 for x in parts))
    criteria = {
        "c1_I_B1440_le_minus_0.01": bool(i1440 <= -0.01),
        "c2_I_B720_lt_0": bool(i720 < 0.0),
        "c3_negative_participants_B1440_ge_9_of_12": bool(neg >= 9),
        "c4_all_four_outer_fold_mean_B1440_negative": bool(all(x < 0.0 for x in folds)),
        "c5_no_technical_invalidation": True,
    }
    supported = all(criteria.values())
    return {
        "label": SUPPORTED_LABEL if supported else NOT_SUPPORTED_LABEL,
        "supported": bool(supported),
        "criteria": criteria,
        "negative_participant_count_B1440": neg,
        "I_1440": i1440,
        "I_720": i720,
        "technical_invalidation": False,
    }


def fold_means_from_participant_matrix(values: Sequence[float], fold_assignment: Sequence[int]) -> list[float]:
    if len(values) != 12 or len(fold_assignment) != 12:
        raise P6B1Error("expected 12 participant values and fold assignments")
    groups = {0: [], 1: [], 2: [], 3: []}
    for v, f in zip(values, fold_assignment):
        if int(f) not in groups:
            raise P6B1Error("fold assignment must be 0..3")
        groups[int(f)].append(_finite_scalar(v, "participant interaction"))
    if any(len(groups[u]) != 3 for u in range(4)):
        raise P6B1Error("each outer fold must hold exactly 3 participants")
    return [float(sum(groups[u]) / 3.0) for u in range(4)]


def exact_signflip_holm_diagnostics(interactions_by_contrast: Mapping[str, Sequence[float]], alpha: float = 0.05) -> dict[str, Any]:
    """Assumption-conditional exploratory sign-flip/Holm diagnostics; never a gate."""
    names = sorted(interactions_by_contrast)
    if len(names) != 10:
        raise P6B1Error("diagnostics require all 10 primary contrasts")
    signs = np.array([[1.0 if (mask >> j) & 1 else -1.0 for j in range(12)] for mask in range(4096)], dtype=float)
    raw = []
    for name in names:
        vals = np.asarray(interactions_by_contrast[name], dtype=float)
        if vals.shape != (12,) or not np.isfinite(vals).all():
            raise P6B1Error(f"invalid contrast values: {name}")
        obs = float(vals.mean())
        flipped = signs @ vals / 12.0
        tol = 1e-12 * max(1.0, abs(obs))
        cle = int(np.sum(flipped <= obs + tol))
        cge = int(np.sum(np.abs(flipped) >= abs(obs) - tol))
        raw.append((name, obs, cle / 4096.0, cge / 4096.0, cle, cge))
    m = len(raw)
    order = sorted(range(m), key=lambda i: (raw[i][2], raw[i][0]))
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * raw[idx][2]))
        adj[idx] = running
    rows = []
    for i, (name, obs, p1, p2, cle, cge) in enumerate(raw):
        rows.append({
            "contrast_id": name,
            "observed_mean": obs,
            "one_sided_signflip_p_arithmetic": p1,
            "two_sided_signflip_p_arithmetic": p2,
            "one_sided_extreme_count_of_4096": cle,
            "two_sided_extreme_count_of_4096": cge,
            "holm_stepdown_value_arithmetic": adj[i],
        })
    return {
        "role": "assumption-conditional exploratory diagnostics only",
        "not_a_significance_or_fwer_gate": True,
        "used_for_supported_classification": False,
        "used_for_progression": False,
        "confirmatory_or_fwer_claim_permitted": False,
        "n_sign_assignments": 4096,
        "alpha_reported_only_for_diagnostic_ordering": float(alpha),
        "rows": rows,
    }
