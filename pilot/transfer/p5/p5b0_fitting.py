"""P5-B0 training-only fitting primitives (primary implementation).

Implements the approved P5-A internal protocol exactly: matched three-fold
participant-grouped alpha selection for Arm A and fixed effective-df
complexity rho=0.01 for Arm C-fixed, B=1440/B=720, N=3/N=9, band_power and
frozen pretrained CBraMod, four discovery universes, twelve BIBD draws,
full-support placement and training-only common-reference variances.

No locked-test/development access and no discovery held-out outcome scoring
occurs here.  All arrays are private training-role caches validated upstream by
the verified loader and P5-B0 stage guard.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from p5b0_config import (
    ALPHAS_NORMALIZED,
    ARM_A,
    ARM_CF,
    ARMS,
    BUDGETS,
    DRAWS,
    EXPECTED_ARM_A_CONFIGS,
    EXPECTED_CANONICAL_ALLOCATIONS,
    EXPECTED_OUTER_FITS,
    FAMILIES,
    FAMILY_DIMS,
    FIXED_COMPLEXITY_FRACTION,
    FRAMES_BY_BUDGET_N,
    N_PARTICIPANTS,
    SUPPORT,
    TOLERANCES,
    UNIVERSES,
)
from p5b0_sampling import allocation_id, canonical_allocation_key, inner_fold_partitions


def feature_segments(
    scans_by_id: Mapping[str, Any],
    allocation: Mapping[str, Any],
    family: str,
) -> dict[str, dict[str, Any]]:
    if family not in FAMILIES:
        raise ValueError(f"unsupported family {family!r}")
    entries = allocation["entries"]
    if len({e["participant"] for e in entries}) != len(entries):
        raise ValueError("duplicate participant in allocation")
    if len({e["scan_id"] for e in entries}) != len(entries):
        raise ValueError("duplicate scan in allocation")
    segments: dict[str, dict[str, Any]] = {}
    total = 0
    for entry in entries:
        person = str(entry["participant"])
        scan_id = str(entry["scan_id"])
        if scan_id not in scans_by_id:
            raise ValueError("allocated scan absent from loaded training role")
        scan = scans_by_id[scan_id]
        if str(scan.participant) != person:
            raise ValueError("allocation participant/scan mismatch")
        if getattr(scan, "role", None) != "train":
            raise PermissionError("P5-B0 fitting accepts training-role scans only")
        start, end = int(entry["segment_start"]), int(entry["segment_end"])
        length = int(entry["length"])
        if not (0 <= start < end <= len(SUPPORT) and end - start == length):
            raise ValueError("allocation segment bounds invalid")
        indices = SUPPORT[start:end]
        x = np.asarray(scan.features[family][indices], dtype=np.float64)
        y = np.asarray(scan.target[indices], dtype=np.float64)
        expected_shape = (length, FAMILY_DIMS[family])
        if x.shape != expected_shape or y.shape != (length, 64):
            raise ValueError(f"unexpected allocated segment shape {x.shape}/{y.shape}")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("non-finite allocated segment")
        segments[person] = {
            "scan_id": scan_id,
            "x": x,
            "y": y,
            "length": length,
            "indices": indices,
            "segment_start": start,
            "segment_end": end,
        }
        total += length
    if total != int(allocation["budget"]) or total != int(allocation["total_fitted_frames"]):
        raise ValueError("allocated segment total differs from budget")
    return segments


def prepare_svd(x_train: np.ndarray, y_train: np.ndarray) -> dict[str, Any]:
    """Train-only standardization and SVD state (exact P0/P3 convention)."""
    x = np.asarray(x_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y):
        raise ValueError("invalid SVD training dimensions")
    if y.shape[1] != 64:
        raise ValueError("P5-B0 target must have 64 ordered ROIs")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("non-finite training data in SVD")
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale = np.where(scale == 0, 1.0, scale)
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("invalid feature scale")
    xs = (x - mean) / scale
    target_mean = y.mean(axis=0)
    yc = y - target_mean
    u, singular, vt = np.linalg.svd(xs, full_matrices=False)
    projection = u.T @ yc
    s_max = float(singular[0]) if len(singular) else 0.0
    rank = int(np.sum(singular > max(1e-12, 1e-12 * s_max)))
    return {
        "feature_mean": mean,
        "feature_scale": scale,
        "singular": singular,
        "vt": vt,
        "projection": projection,
        "target_mean": target_mean,
        "n_train": int(len(x)),
        "n_features": int(x.shape[1]),
        "rank": rank,
    }


def ridge_coefficients(state: Mapping[str, Any], alpha_actual: float) -> tuple[np.ndarray, np.ndarray]:
    t = float(alpha_actual)
    if not np.isfinite(t) or t <= 0:
        raise ValueError("actual Ridge penalty must be finite and positive")
    s = np.asarray(state["singular"], dtype=np.float64)
    factors = s / (s * s + t)
    coef = np.asarray(state["vt"], dtype=np.float64).T @ (
        factors[:, None] * np.asarray(state["projection"], dtype=np.float64)
    )
    intercept = np.asarray(state["target_mean"], dtype=np.float64).copy()
    if coef.shape != (int(state["n_features"]), 64) or intercept.shape != (64,):
        raise ValueError("Ridge parameter shape mismatch")
    if not np.isfinite(coef).all() or not np.isfinite(intercept).all():
        raise ValueError("non-finite Ridge parameters")
    return coef, intercept


def predict_from_state(state: Mapping[str, Any], x_eval: np.ndarray, alpha_actual: float) -> np.ndarray:
    t = float(alpha_actual)
    xv = (np.asarray(x_eval, dtype=np.float64) - state["feature_mean"]) / state["feature_scale"]
    if xv.ndim != 2 or xv.shape[1] != int(state["n_features"]):
        raise ValueError("evaluation feature dimension mismatch")
    coef, intercept = ridge_coefficients(state, t)
    return xv @ coef + intercept


def predict_with_params(
    x_eval: np.ndarray,
    feature_mean: np.ndarray,
    feature_scale: np.ndarray,
    coef: np.ndarray,
    intercept: np.ndarray,
) -> np.ndarray:
    xv = (np.asarray(x_eval, dtype=np.float64) - np.asarray(feature_mean, dtype=np.float64)) / np.asarray(feature_scale, dtype=np.float64)
    if xv.ndim != 2 or xv.shape[1] != coef.shape[0] or coef.shape[1] != 64 or intercept.shape != (64,):
        raise ValueError("frozen artifact prediction dimension mismatch")
    out = xv @ np.asarray(coef, dtype=np.float64) + np.asarray(intercept, dtype=np.float64)
    if not np.isfinite(out).all():
        raise ValueError("non-finite prediction")
    return out


def effective_df(state: Mapping[str, Any], alpha_actual: float) -> float:
    t = float(alpha_actual)
    if not np.isfinite(t) or t <= 0:
        raise ValueError("actual Ridge penalty must be finite and positive")
    s = np.asarray(state["singular"], dtype=np.float64)
    s2 = s * s
    return float(np.sum(s2 / (s2 + t)))


def solve_alpha_actual_for_df(state: Mapping[str, Any], target_df: float) -> float:
    """Invert monotone effective-df curve on the fitting partition only."""
    target = float(target_df)
    rank = int(state["rank"])
    if not np.isfinite(target) or target <= 0:
        raise ValueError("complexity target must be finite and positive")
    if target >= rank * (1.0 - 1e-9):
        raise ValueError("complexity target is not strictly feasible below rank")
    s = np.asarray(state["singular"], dtype=np.float64)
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


def _scaled_nmse(pred: np.ndarray, target: np.ndarray, variance: np.ndarray) -> float:
    residual = target - pred
    mse_roi = np.mean(residual * residual, axis=0)
    return float(np.mean(mse_roi / variance))


def arm_a_inner_selection(
    scans_by_id: Mapping[str, Any],
    allocation: Mapping[str, Any],
    family: str,
) -> dict[str, Any]:
    """Reconstruct matched three-fold participant-grouped alpha selection curves."""
    segments = feature_segments(scans_by_id, allocation, family)
    budget = int(allocation["budget"])
    if budget % 3 != 0:
        raise ValueError("budget must be divisible by three")
    people = sorted(e["participant"] for e in allocation["entries"])
    partitions = inner_fold_partitions(people)
    alpha_grid = [float(a) for a in ALPHAS_NORMALIZED]
    fit_frames_expected = 2 * budget // 3
    val_frames_expected = budget // 3
    per_alpha: dict[float, list[float]] = {a: [] for a in alpha_grid}
    inner_folds: list[dict[str, Any]] = []
    for fold_index, (fit_people, val_people) in enumerate(partitions):
        x_fit = np.concatenate([segments[p]["x"] for p in fit_people], axis=0)
        y_fit = np.concatenate([segments[p]["y"] for p in fit_people], axis=0)
        if len(x_fit) != fit_frames_expected or len(y_fit) != fit_frames_expected:
            raise ValueError("inner fit frame count differs from 2B/3")
        val_frames = sum(len(segments[p]["x"]) for p in val_people)
        if val_frames != val_frames_expected:
            raise ValueError("inner validation frame count differs from B/3")
        state = prepare_svd(x_fit, y_fit)
        if state["n_train"] != fit_frames_expected:
            raise ValueError("inner SVD frame count mismatch")
        var_in = y_fit.var(axis=0)
        if np.any(var_in <= 1e-12) or not np.isfinite(var_in).all():
            raise ValueError("invalid inner training variance")
        alpha_scores: dict[str, float] = {}
        for alpha_norm in alpha_grid:
            t = alpha_norm * state["n_train"]
            coef_in, intercept_in = ridge_coefficients(state, t)
            rows = []
            for person in val_people:
                rec = segments[person]
                pred = predict_with_params(
                    rec["x"], state["feature_mean"], state["feature_scale"],
                    coef_in, intercept_in,
                )
                rows.append(_scaled_nmse(pred, rec["y"], var_in))
            value = float(np.mean(rows))
            if not np.isfinite(value):
                raise ValueError("non-finite inner alpha score")
            per_alpha[alpha_norm].append(value)
            alpha_scores[str(alpha_norm)] = value
        inner_folds.append({
            "fold_index": int(fold_index),
            "fit_participants": list(fit_people),
            "val_participants": list(val_people),
            "fit_frames": int(len(x_fit)),
            "val_frames": int(val_frames),
            "alpha_scores_by_string": alpha_scores,
        })
    alpha_curve = {float(a): float(np.mean(per_alpha[a])) for a in alpha_grid}
    selected_alpha = min(alpha_grid, key=lambda a: (alpha_curve[a], a))
    fold_best = [
        min(alpha_grid, key=lambda a: (float(row["alpha_scores_by_string"][str(a)]), a))
        for row in inner_folds
    ]
    agreement = float(sum(1 for a in fold_best if a == selected_alpha) / len(fold_best))
    return {
        "selection_mode": "p5b0-threefold-participant-grouped",
        "selected_alpha_normalized": float(selected_alpha),
        "alpha_grid_normalized": alpha_grid,
        "alpha_curve_by_string": {str(a): alpha_curve[a] for a in alpha_grid},
        "inner_folds": inner_folds,
        "inner_fold_count": len(inner_folds),
        "inner_fit_frames_per_fold": int(fit_frames_expected),
        "inner_val_frames_per_fold": int(val_frames_expected),
        "inner_fold_best_agrees_with_selected_fraction": agreement,
        "tie_break": "lowest normalized alpha (stronger regularization)",
    }


def fit_dataset_family(
    scans_by_id: Mapping[str, Any],
    allocation: Mapping[str, Any],
    family: str,
) -> dict[str, Any]:
    """Fit both prespecified arms for one dataset-family combination.

    Returns arrays and metadata for Arm A and Arm C-fixed evaluated on the
    outer allocated training frames only.  No discovery held-out target is
    read or scored.
    """
    segments = feature_segments(scans_by_id, allocation, family)
    entries = allocation["entries"]
    x_fit = np.concatenate([segments[e["participant"]]["x"] for e in entries], axis=0)
    y_fit = np.concatenate([segments[e["participant"]]["y"] for e in entries], axis=0)
    budget = int(allocation["budget"])
    if len(x_fit) != budget or len(y_fit) != budget:
        raise ValueError("outer fit frame count differs from budget")
    if not np.isfinite(x_fit).all() or not np.isfinite(y_fit).all():
        raise ValueError("non-finite outer training data")
    outer_state = prepare_svd(x_fit, y_fit)
    if outer_state["n_train"] != budget:
        raise ValueError("outer SVD frame count mismatch")
    selection_a = arm_a_inner_selection(scans_by_id, allocation, family)
    selected_alpha = float(selection_a["selected_alpha_normalized"])
    alpha_actual_a = selected_alpha * float(outer_state["n_train"])
    achieved_df_a = effective_df(outer_state, alpha_actual_a)
    coef_a, intercept_a = ridge_coefficients(outer_state, alpha_actual_a)

    mapping_cf = complexity_mapping(outer_state, FIXED_COMPLEXITY_FRACTION)
    q = mapping_cf["alpha_actual"]
    achieved_df_cf = float(mapping_cf["achieved_df"])
    target_df_cf = float(mapping_cf["target_df"])
    if abs(achieved_df_cf - target_df_cf) > max(1e-9, float(TOLERANCES["complexity_target_max_rel"]) * target_df_cf):
        raise ValueError("outer fixed-complexity target not achieved")
    coef_cf, intercept_cf = ridge_coefficients(outer_state, q)

    common_arrays = {
        "feature_mean": np.asarray(outer_state["feature_mean"], dtype=np.float64),
        "feature_scale": np.asarray(outer_state["feature_scale"], dtype=np.float64),
        "outer_singular_values": np.asarray(outer_state["singular"], dtype=np.float64),
    }
    out: dict[str, Any] = {
        "universe": int(allocation["universe"]),
        "draw": int(allocation["draw"]),
        "budget": budget,
        "n_participants": int(allocation["n_participants"]),
        "family": str(family),
        "dataset_id": str(allocation.get("allocation_id") or allocation_id(
            allocation["universe"], allocation["draw"], allocation["budget"], allocation["n_participants"]
        )),
        "allocation_key": str(allocation.get("allocation_key") or canonical_allocation_key(allocation)),
        "fit_frames": int(budget),
        "n_features": int(outer_state["n_features"]),
        "outer_rank": int(outer_state["rank"]),
        "arms": {},
    }
    out["arms"][ARM_A] = {
        "arrays": {
            **{k: v.copy() for k, v in common_arrays.items()},
            "coef": np.asarray(coef_a, dtype=np.float64),
            "intercept": np.asarray(intercept_a, dtype=np.float64),
        },
        "meta": {
            "alpha_normalized": float(selected_alpha),
            "alpha_actual": float(alpha_actual_a),
            "achieved_df": float(achieved_df_a),
            "effective_df_fraction": float(achieved_df_a / float(outer_state["n_train"])),
            "target_df": None,
            "selection": selection_a,
        },
    }
    out["arms"][ARM_CF] = {
        "arrays": {
            **{k: v.copy() for k, v in common_arrays.items()},
            "coef": np.asarray(coef_cf, dtype=np.float64),
            "intercept": np.asarray(intercept_cf, dtype=np.float64),
        },
        "meta": {
            "alpha_normalized": float(mapping_cf["alpha_normalized"]),
            "alpha_actual": float(mapping_cf["alpha_actual"]),
            "achieved_df": float(achieved_df_cf),
            "effective_df_fraction": float(mapping_cf["achieved_fraction"]),
            "target_df": float(target_df_cf),
            "selection": {
                "selection_mode": "fixed-complexity-fraction",
                "fixed_complexity_fraction": float(FIXED_COMPLEXITY_FRACTION),
                "mapping": mapping_cf,
            },
        },
    }
    return out


def training_reference_variances(scans_by_id: Mapping[str, Any], folds: Sequence[Any]) -> dict[str, Any]:
    """Training-only per-universe ROI mean/variance over all 9 fit participants' scans."""
    arrays: dict[str, np.ndarray] = {}
    summary: dict[str, dict[str, Any]] = {}
    for universe, (fit_ids, _) in enumerate(folds):
        targets = [np.asarray(scans_by_id[str(sid)].target, dtype=np.float64)[SUPPORT] for sid in fit_ids]
        if not targets:
            raise ValueError("empty universe training scans")
        joined = np.concatenate(targets, axis=0)
        mean = joined.mean(axis=0)
        var = joined.var(axis=0)
        if mean.shape != (64,) or var.shape != (64,) or not np.isfinite(mean).all() or not np.isfinite(var).all():
            raise ValueError("invalid training reference variance")
        if np.any(var <= 1e-12):
            raise ValueError("near-zero training reference ROI variance")
        arrays[f"universe_{universe}_mean"] = mean
        arrays[f"universe_{universe}_variance"] = var
        summary[str(universe)] = {
            "universe": int(universe),
            "fit_scan_count": int(len(fit_ids)),
            "fit_participant_count": 9,
            "support_frame_count": int(len(SUPPORT)),
            "target_frame_count": int(len(joined)),
        }
    return {"arrays": arrays, "summary": summary}


def expected_storage_estimate() -> dict[str, Any]:
    """Exact numerical-array bytes plus conservative planned metadata/temp accounting."""
    fp = np.dtype(np.float64).itemsize
    per_config_detail: dict[str, dict[str, int]] = {}
    total_array_bytes = 0
    total_configs = 0
    for budget in BUDGETS:
        for family in FAMILIES:
            d = int(FAMILY_DIMS[family])
            singular_count = min(int(budget), d)
            array_elements = 2 * d + d * 64 + 64 + singular_count
            array_bytes = int(array_elements * fp)
            # 4 universes x 12 draws x 2 N x 2 arms per budget/family
            configs = UNIVERSES * DRAWS * len(N_PARTICIPANTS) * len(ARMS)
            key = f"B{budget}_{family}"
            per_config_detail[key] = {
                "configs": int(configs),
                "feature_dim": d,
                "singular_count": int(singular_count),
                "float64_elements_per_artifact": int(array_elements),
                "array_bytes_per_artifact": array_bytes,
                "array_bytes_total": int(array_bytes * configs),
            }
            total_array_bytes += array_bytes * configs
            total_configs += configs
    if total_configs != EXPECTED_OUTER_FITS:
        raise AssertionError("storage estimate config count mismatch")
    # Conservative planned non-array upper bounds; actual measured sizes are recorded later.
    reference_npz_bytes_est = 8192
    allocations_json_upper = EXPECTED_CANONICAL_ALLOCATIONS * 1200 + 4096
    fit_metadata_upper = EXPECTED_OUTER_FITS * 12000 + 16384
    validation_curves_upper = EXPECTED_ARM_A_CONFIGS * 5000
    temp_upper = 8 * (max(v["array_bytes_per_artifact"] for v in per_config_detail.values()) + 2_000_000)
    training_manifests_upper = 2 * 65536
    independent_report_upper = EXPECTED_OUTER_FITS * 2048 + 65536
    logs_receipts_upper = 4 * 1024 * 1024
    total_expected_upper = (
        total_array_bytes + reference_npz_bytes_est + allocations_json_upper
        + fit_metadata_upper + validation_curves_upper + temp_upper
        + training_manifests_upper + independent_report_upper + logs_receipts_upper
    )
    return {
        "schema": "p5b0-storage-estimate-v1",
        "array_dtype": "float64",
        "float64_bytes": int(fp),
        "configs": int(total_configs),
        "artifact_array_bytes_exact": int(total_array_bytes),
        "per_config_detail": per_config_detail,
        "planned_nonarray_upper_bound_bytes": int(total_expected_upper - total_array_bytes),
        "planned_total_upper_bound_bytes": int(total_expected_upper),
        "components_upper_bound": {
            "reference_variances_npz": reference_npz_bytes_est,
            "allocations_json": allocations_json_upper,
            "fit_metadata_json": fit_metadata_upper,
            "validation_curves_columns": validation_curves_upper,
            "temporary_atomic_files": temp_upper,
            "training_manifests": training_manifests_upper,
            "independent_refit_private_report": independent_report_upper,
            "logs_and_receipts": logs_receipts_upper,
        },
        "notes": "Core model arrays (mean, scale, coef, intercept, outer singular values) are exact shape/dtype calculations; metadata/temporary/report entries are conservative upper bounds. Actual measured private storage is recorded in P5B0_RESOURCE_LEDGER.md and public receipt.",
    }
