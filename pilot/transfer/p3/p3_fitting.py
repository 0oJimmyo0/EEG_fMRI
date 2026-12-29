"""P3 matched inner selection, readout-complexity arms and outer Ridge fits.

Effective degrees of freedom follow the exact existing normalized-alpha
convention: for standardized training features X (n x d) with singular values
s_i, a Ridge penalty equal to ``alpha_normalized * n`` yields
``df = sum_i s_i^2 / (s_i^2 + alpha_normalized * n)`` on the penalized feature
subspace (unpenalized intercept excluded).  Complexity targets are
``kappa = rho * n_fit`` and the alpha-to-complexity mapping is solved only from
the fitting partition's singular values.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from p3_config import (
    ALPHAS_NORMALIZED,
    ARM_A,
    ARM_B,
    ARM_C,
    ARM_CF,
    ARMS,
    COMPLEXITY_FRACTIONS,
    FAMILY_DIMS,
    FIXED_ALPHA_NORMALIZED,
    FIXED_COMPLEXITY_FRACTION,
    SEED,
    SUPPORT,
)
from p3_sampling import allocation_frame_indices, deterministic_seed


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def prepare_segments(scans_by_id: Mapping[str, Any], allocation: Mapping[str, Any],
                     family: str) -> dict[str, dict[str, Any]]:
    entries = allocation["entries"]
    if len({e["participant"] for e in entries}) != len(entries):
        raise ValueError("allocation contains duplicate participants")
    if len({e["scan_id"] for e in entries}) != len(entries):
        raise ValueError("allocation contains duplicate scans")
    segments: dict[str, dict[str, Any]] = {}
    total = 0
    for entry in entries:
        person = entry["participant"]
        scan_id = entry["scan_id"]
        if scan_id not in scans_by_id:
            raise ValueError(f"allocated scan {scan_id!r} not loaded")
        scan = scans_by_id[scan_id]
        if scan.participant != person:
            raise ValueError("allocation participant/scan mismatch")
        if scan.role != "train":
            raise PermissionError("P3 fitting accepts training-role scans only")
        indices = allocation_frame_indices(entry)
        x = np.asarray(scan.features[family][indices], dtype=np.float64)
        y = np.asarray(scan.target[indices], dtype=np.float64)
        if x.shape != (int(entry["length"]), FAMILY_DIMS[family]):
            raise ValueError(f"unexpected feature segment shape {x.shape} for {family}")
        if y.shape != (int(entry["length"]), 64):
            raise ValueError("unexpected target segment shape")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("non-finite allocated segment")
        segments[person] = {
            "scan_id": scan_id,
            "x": x,
            "y": y,
            "length": int(entry["length"]),
            "indices": indices,
        }
        total += len(indices)
    if total != int(allocation["budget"]) or total != int(allocation["total_fitted_frames"]):
        raise ValueError("allocated segments do not match frozen total frames")
    return segments


def inner_fold_partitions(people: Sequence[str]) -> list[tuple[tuple[str, ...], tuple[str, ...]]]:
    """Matched three-fold participant partitions from the sorted participant set.

    The partition depends only on the allocated participant set (not on fold,
    draw, budget, placement, allocation policy or family), so every identical
    allocated participant set across experiments reuses the same inner splits.
    """
    ordered = sorted(str(p) for p in people)
    n = len(ordered)
    if len(set(ordered)) != n or n not in (3, 9):
        raise ValueError("P3 inner partitions require 3 or 9 distinct participants")
    seed = deterministic_seed("p3-inner3", SEED, *ordered)
    order = [str(x) for x in np.random.default_rng(seed).permutation(ordered).tolist()]
    size = n // 3
    folds = []
    for k in range(3):
        val = tuple(order[k * size:(k + 1) * size])
        fit = tuple(p for p in order if p not in set(val))
        if len(val) != size or len(fit) != n - size:
            raise ValueError("inner fold size mismatch")
        if set(fit) & set(val) or set(fit) | set(val) != set(ordered):
            raise ValueError("inner participant partition invalid")
        folds.append((tuple(sorted(fit)), tuple(sorted(val))))
    return folds


def prepare_svd(x_train: np.ndarray, y_train: np.ndarray) -> dict[str, Any]:
    """Train-only standardization and SVD state used by all P3 arms."""
    x = np.asarray(x_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y):
        raise ValueError("invalid SVD training dimensions")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("non-finite training data in SVD")
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale = np.where(scale == 0, 1.0, scale)
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("invalid feature scale")
    xs = (x - mean) / scale
    y_mean = y.mean(axis=0)
    yc = y - y_mean
    u, singular, vt = np.linalg.svd(xs, full_matrices=False)
    projection = u.T @ yc
    s_max = float(singular[0]) if len(singular) else 0.0
    rank = int(np.sum(singular > max(1e-12, 1e-12 * s_max)))
    return {
        "mean": mean,
        "scale": scale,
        "singular": singular,
        "vt": vt,
        "projection": projection,
        "y_mean": y_mean,
        "n_train": int(len(x)),
        "n_features": int(x.shape[1]),
        "rank": rank,
    }


def svd_predict(state: Mapping[str, Any], x_eval: np.ndarray,
                alpha_actual: float) -> np.ndarray:
    t = float(alpha_actual)
    if not np.isfinite(t) or t <= 0:
        raise ValueError("actual Ridge penalty must be finite and positive")
    xv = (np.asarray(x_eval, dtype=np.float64) - state["mean"]) / state["scale"]
    if xv.shape[1] != state["n_features"]:
        raise ValueError("evaluation feature dimension mismatch")
    s = state["singular"]
    factors = s / (s * s + t)
    coef = state["vt"].T @ (factors[:, None] * state["projection"])
    return xv @ coef + state["y_mean"]


def effective_df(state: Mapping[str, Any], alpha_actual: float) -> float:
    t = float(alpha_actual)
    if not np.isfinite(t) or t <= 0:
        raise ValueError("actual Ridge penalty must be finite and positive")
    s = state["singular"]
    s2 = s * s
    return float(np.sum(s2 / (s2 + t)))


def solve_alpha_actual_for_df(state: Mapping[str, Any], target_df: float) -> float:
    """Invert the monotone effective-DF curve using training SVD only."""
    target = float(target_df)
    rank = int(state["rank"])
    if not np.isfinite(target) or target <= 0:
        raise ValueError("complexity target must be finite and positive")
    if target >= rank * (1.0 - 1e-9):
        raise ValueError("complexity target is not strictly feasible below rank")
    s = state["singular"]
    s2 = s * s

    def df_at(t: float) -> float:
        return float(np.sum(s2 / (s2 + t)))

    lo = 0.0
    hi = 1.0
    while df_at(hi) > target:
        hi *= 4.0
        if hi > 1e300:
            raise ValueError("failed to bracket complexity target")
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if df_at(mid) > target:
            lo = mid
        else:
            hi = mid
    t = 0.5 * (lo + hi)
    achieved = df_at(t)
    if abs(achieved - target) > max(1e-9, 1e-8 * target):
        raise ValueError("complexity inversion did not converge")
    return float(t)


def complexity_mapping(state: Mapping[str, Any], fraction: float) -> dict[str, float]:
    rho = float(fraction)
    target_df = rho * float(state["n_train"])
    t = solve_alpha_actual_for_df(state, target_df)
    achieved = effective_df(state, t)
    return {
        "fraction": rho,
        "target_df": float(target_df),
        "alpha_actual": float(t),
        "alpha_normalized": float(t / state["n_train"]),
        "achieved_df": float(achieved),
        "achieved_fraction": float(achieved / state["n_train"]),
        "target_rel_error": float(abs(achieved - target_df) / target_df),
    }


def _inner_curves(scans_by_id: Mapping[str, Any], allocation: Mapping[str, Any],
                  family: str, t1_core) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    segments = prepare_segments(scans_by_id, allocation, family)
    budget = int(allocation["budget"])
    if budget % 3 != 0:
        raise ValueError("P3 selection requires a budget divisible by three")
    people = sorted(e["participant"] for e in allocation["entries"])
    partitions = inner_fold_partitions(people)
    fit_frames_expected = 2 * budget // 3
    val_frames_expected = budget // 3
    alpha_grid = [float(a) for a in ALPHAS_NORMALIZED]
    rho_grid = [float(r) for r in COMPLEXITY_FRACTIONS]
    per_alpha: dict[float, list[float]] = {a: [] for a in alpha_grid}
    per_rho: dict[float, list[float]] = {r: [] for r in rho_grid}
    inner_record = []
    for fit_people, val_people in partitions:
        x_fit = np.concatenate([segments[p]["x"] for p in fit_people], axis=0)
        y_fit = np.concatenate([segments[p]["y"] for p in fit_people], axis=0)
        if len(x_fit) != fit_frames_expected or len(y_fit) != fit_frames_expected:
            raise ValueError("inner training frame count is not exactly 2B/3")
        val_frames = sum(len(segments[p]["x"]) for p in val_people)
        if val_frames != val_frames_expected:
            raise ValueError("inner validation frame count is not exactly B/3")
        state = prepare_svd(x_fit, y_fit)
        if state["n_train"] != fit_frames_expected:
            raise ValueError("inner SVD training frame count mismatch")
        mean_in = y_fit.mean(axis=0)
        var_in = y_fit.var(axis=0)
        if np.any(var_in <= 1e-12) or not np.isfinite(var_in).all():
            raise ValueError("invalid inner training variance")
        alpha_scores: dict[str, float] = {}
        for alpha_norm in alpha_grid:
            t = alpha_norm * state["n_train"]
            rows = []
            for p in val_people:
                rec = segments[p]
                pred = svd_predict(state, rec["x"], t)
                metric = t1_core.scan_metrics(pred, rec["y"], mean_in, var_in)
                rows.append((rec["scan_id"], p, metric))
            value = float(t1_core.participant_macro(rows)["normalized_mse"])
            if not np.isfinite(value):
                raise ValueError("non-finite inner alpha score")
            per_alpha[alpha_norm].append(value)
            alpha_scores[str(alpha_norm)] = value
        rho_scores: dict[str, float] = {}
        rho_maps: dict[str, dict[str, float]] = {}
        for rho in rho_grid:
            mapping = complexity_mapping(state, rho)
            t = mapping["alpha_actual"]
            rows = []
            for p in val_people:
                rec = segments[p]
                pred = svd_predict(state, rec["x"], t)
                metric = t1_core.scan_metrics(pred, rec["y"], mean_in, var_in)
                rows.append((rec["scan_id"], p, metric))
            value = float(t1_core.participant_macro(rows)["normalized_mse"])
            if not np.isfinite(value):
                raise ValueError("non-finite inner complexity score")
            per_rho[rho].append(value)
            rho_scores[str(rho)] = value
            rho_maps[str(rho)] = mapping
        inner_record.append({
            "fit_participants": list(fit_people),
            "val_participants": list(val_people),
            "fit_frames": int(len(x_fit)),
            "val_frames": int(val_frames),
            "alpha_curve_by_string": alpha_scores,
            "complexity_curve_by_string": rho_scores,
            "complexity_map_by_string": rho_maps,
        })
    alpha_curve = {a: float(np.mean(per_alpha[a])) for a in alpha_grid}
    rho_curve = {r: float(np.mean(per_rho[r])) for r in rho_grid}
    selected_alpha = min(alpha_grid, key=lambda a: (alpha_curve[a], a))
    selected_rho = min(rho_grid, key=lambda r: (rho_curve[r], r))
    alpha_fold_best = [
        min(alpha_grid, key=lambda a: (float(f["alpha_curve_by_string"][str(a)]), a))
        for f in inner_record
    ]
    rho_fold_best = [
        min(rho_grid, key=lambda r: (float(f["complexity_curve_by_string"][str(r)]), r))
        for f in inner_record
    ]
    alpha_agreement = float(
        sum(1 for a in alpha_fold_best if a == selected_alpha) / len(alpha_fold_best)
    )
    rho_agreement = float(
        sum(1 for r in rho_fold_best if r == selected_rho) / len(rho_fold_best)
    )
    selection_a = {
        "selection_mode": "p3-threefold-participant-grouped",
        "selected_alpha_normalized": float(selected_alpha),
        "alpha_curve": alpha_curve,
        "alpha_curve_by_string": {str(a): alpha_curve[a] for a in alpha_grid},
        "inner_fold_count": len(inner_record),
        "inner_fit_frames_per_fold": int(fit_frames_expected),
        "inner_val_frames_per_fold": int(val_frames_expected),
        "inner_fold_best_agrees_with_selected_fraction": alpha_agreement,
        "tie_break": "lowest normalized alpha (stronger regularization)",
    }
    selection_c = {
        "selection_mode": "p3-threefold-complexity-matched",
        "selected_complexity_fraction": float(selected_rho),
        "complexity_curve": rho_curve,
        "complexity_curve_by_string": {str(r): rho_curve[r] for r in rho_grid},
        "complexity_fractions": rho_grid,
        "inner_fold_count": len(inner_record),
        "inner_fit_frames_per_fold": int(fit_frames_expected),
        "inner_val_frames_per_fold": int(val_frames_expected),
        "inner_fold_best_agrees_with_selected_fraction": rho_agreement,
        "tie_break": "lowest complexity fraction (stronger regularization)",
    }
    return inner_record, selection_a, selection_c


def fit_unit(scans_by_id: Mapping[str, Any], allocation: Mapping[str, Any],
             family: str, held_ids: Sequence[str],
             common_mean: np.ndarray, common_var: np.ndarray,
             t1_core) -> dict[str, Any]:
    """Fit all four prespecified P3 readout arms from shared partitions/SVDs."""
    segments = prepare_segments(scans_by_id, allocation, family)
    inner_record, selection_a, selection_c = _inner_curves(
        scans_by_id, allocation, family, t1_core
    )
    entries = allocation["entries"]
    x_fit = np.concatenate([segments[e["participant"]]["x"] for e in entries], axis=0)
    y_fit = np.concatenate([segments[e["participant"]]["y"] for e in entries], axis=0)
    if len(x_fit) != int(allocation["budget"]) or len(x_fit) != len(y_fit):
        raise ValueError("outer fit frame count differs from budget")
    if not np.isfinite(x_fit).all() or not np.isfinite(y_fit).all():
        raise ValueError("non-finite outer fit data")
    state = prepare_svd(x_fit, y_fit)
    n_fit = state["n_train"]
    if n_fit != int(allocation["budget"]):
        raise ValueError("outer SVD frame count mismatch")
    local_mean = y_fit.mean(axis=0)
    local_variance = y_fit.var(axis=0)
    if np.any(local_variance <= 1e-12) or not np.isfinite(local_variance).all():
        raise ValueError("invalid budget-local normalization variance")

    # Arm parameters from the fitted (inner-selected or prespecified) settings.
    selected_alpha = float(selection_a["selected_alpha_normalized"])
    selected_rho = float(selection_c["selected_complexity_fraction"])
    fixed_alpha = float(FIXED_ALPHA_NORMALIZED)
    fixed_rho = float(FIXED_COMPLEXITY_FRACTION)
    arm_specs = {
        ARM_A: {
            "alpha_normalized": selected_alpha,
            "alpha_actual": selected_alpha * n_fit,
            "selection": selection_a,
        },
        ARM_B: {
            "alpha_normalized": fixed_alpha,
            "alpha_actual": fixed_alpha * n_fit,
            "selection": {
                "selection_mode": "fixed-normalized-alpha",
                "fixed_alpha_normalized": fixed_alpha,
            },
        },
        ARM_C: {
            "mapping": complexity_mapping(state, selected_rho),
            "selection": selection_c,
        },
        ARM_CF: {
            "mapping": complexity_mapping(state, fixed_rho),
            "selection": {
                "selection_mode": "fixed-complexity-fraction",
                "fixed_complexity_fraction": fixed_rho,
            },
        },
    }

    for scan_id in held_ids:
        if scan_id not in scans_by_id:
            raise ValueError("outer-held-out scan absent from loaded training role")
        scan = scans_by_id[scan_id]
        if scan.role != "train":
            raise PermissionError("P3 evaluation accepts training-role scans only")
        if scan.participant in {e["participant"] for e in entries}:
            raise ValueError("outer-held-out participant present in fit allocation")

    arms_out: dict[str, Any] = {}
    for arm in ARMS:
        spec = arm_specs[arm]
        if arm in (ARM_A, ARM_B):
            alpha_norm = float(spec["alpha_normalized"])
            t = float(spec["alpha_actual"])
            target_df = None
        else:
            mapping = spec["mapping"]
            alpha_norm = float(mapping["alpha_normalized"])
            t = float(mapping["alpha_actual"])
            target_df = float(mapping["target_df"])
        achieved_df = effective_df(state, t)
        if arm in (ARM_C, ARM_CF):
            if abs(achieved_df - target_df) > max(1e-9, 1e-7 * target_df):
                raise ValueError("outer complexity target not achieved")
        per_scan: dict[str, Any] = {}
        common_rows = []
        local_rows = []
        predictions = {}
        for scan_id in held_ids:
            scan = scans_by_id[scan_id]
            x_full = np.asarray(scan.features[family], dtype=np.float64)
            pred_full = svd_predict(state, x_full, t)
            pred_support = np.asarray(pred_full[SUPPORT], dtype=np.float64)
            if pred_support.shape != (len(SUPPORT), 64) or not np.isfinite(pred_support).all():
                raise ValueError("invalid outer prediction")
            predictions[scan_id] = pred_support
            target = np.asarray(scan.target[SUPPORT], dtype=np.float64)
            metric_common = t1_core.scan_metrics(
                pred_support, target, common_mean, common_var
            )
            metric_local = t1_core.scan_metrics(
                pred_support, target, local_mean, local_variance
            )
            common_rows.append((scan_id, scan.participant, metric_common))
            local_rows.append((scan_id, scan.participant, metric_local))
            per_scan[scan_id] = {
                "participant": scan.participant,
                "common": _jsonable(metric_common),
                "budget_local": _jsonable(metric_local),
            }
        macro_common = t1_core.participant_macro(common_rows)
        macro_local = t1_core.participant_macro(local_rows)
        for key, value in macro_common.items():
            if not np.isfinite(value):
                raise ValueError(f"non-finite primary endpoint metric {key}")
        arms_out[arm] = {
            "alpha_normalized": float(alpha_norm),
            "alpha_actual": float(t),
            "effective_df": float(achieved_df),
            "effective_df_fraction": float(achieved_df / n_fit),
            "target_df": target_df,
            "selection": spec["selection"],
            "per_scan": per_scan,
            "participant_macro": _jsonable(macro_common),
            "participant_macro_budget_local": _jsonable(macro_local),
            "predictions": predictions,
        }
    return {
        "inner_folds": inner_record,
        "arms": arms_out,
        "fit_frames": int(n_fit),
        "local_mean": local_mean,
        "local_variance": local_variance,
        "outer_singular_values": state["singular"],
        "outer_rank": int(state["rank"]),
    }
