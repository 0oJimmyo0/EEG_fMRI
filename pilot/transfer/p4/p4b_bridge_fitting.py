"""Frozen B360 discovery-cohort bridge fitting (two arms, shared outer SVD)."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from p4b_common import (
    ALPHAS_NORMALIZED,
    BRIDGE_ARMS,
    BRIDGE_FIXED_RHO,
    BRIDGE_FRAMES_BY_N,
    BRIDGE_SUPPORT,
    FAMILY_DIMS,
)
from p3_fitting import (
    complexity_mapping,
    effective_df,
    inner_fold_partitions,
    prepare_svd,
    svd_predict,
)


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
            raise PermissionError("bridge accepts training-role scans only")
        start = int(entry["absolute_start_index"])
        end = int(entry["absolute_end_index_exclusive"])
        if end - start != int(entry["length"]):
            raise ValueError("absolute segment length mismatch")
        indices = np.arange(start, end, dtype=np.int64)
        if not np.array_equal(indices, BRIDGE_SUPPORT[int(entry["segment_start"]):int(entry["segment_end"])]):
            raise ValueError("bridge entry is not aligned to centered 120-frame support")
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
    if total != int(allocation["total_fitted_frames"]):
        raise ValueError("allocated segments do not match frozen total frames")
    return segments


def _inner_alpha_selection(segments: Mapping[str, Mapping[str, Any]],
                           people: Sequence[str], t1_core,
                           budget: int = 360) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    partitions = inner_fold_partitions(sorted(people))
    alpha_grid = [float(a) for a in ALPHAS_NORMALIZED]
    per_alpha: dict[float, list[float]] = {a: [] for a in alpha_grid}
    inner_record: list[dict[str, Any]] = []
    for fit_people, val_people in partitions:
        x_fit = np.concatenate([segments[p]["x"] for p in fit_people], axis=0)
        y_fit = np.concatenate([segments[p]["y"] for p in fit_people], axis=0)
        val_frames = sum(len(segments[p]["x"]) for p in val_people)
        if len(x_fit) != 240 or val_frames != 120:
            raise ValueError("matched bridge inner frame budgets violated")
        state = prepare_svd(x_fit, y_fit)
        if state["n_train"] != 240:
            raise ValueError("inner SVD frame count mismatch")
        mean_in = y_fit.mean(axis=0)
        var_in = y_fit.var(axis=0)
        if np.any(var_in <= 1e-12) or not np.isfinite(var_in).all():
            raise ValueError("invalid inner training variance")
        scores: dict[str, float] = {}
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
            scores[str(alpha_norm)] = value
        inner_record.append({
            "fit_participants": list(fit_people),
            "val_participants": list(val_people),
            "fit_frames": int(len(x_fit)),
            "val_frames": int(val_frames),
            "alpha_curve_by_string": scores,
        })
    curve = {a: float(np.mean(per_alpha[a])) for a in alpha_grid}
    selected = min(alpha_grid, key=lambda a: (curve[a], a))
    fold_best = [
        min(alpha_grid, key=lambda a: (float(f["alpha_curve_by_string"][str(a)]), a))
        for f in inner_record
    ]
    agreement = float(sum(1 for a in fold_best if a == selected) / len(fold_best))
    selection = {
        "selection_mode": "p4b-bridge-threefold-participant-grouped",
        "selected_alpha_normalized": float(selected),
        "alpha_curve": curve,
        "alpha_curve_by_string": {str(a): curve[a] for a in alpha_grid},
        "inner_fold_count": len(inner_record),
        "inner_fit_frames_per_fold": 240,
        "inner_val_frames_per_fold": 120,
        "inner_fold_best_agrees_with_selected_fraction": agreement,
        "tie_break": "lowest normalized alpha (stronger regularization)",
    }
    return inner_record, selection


def fit_unit(scans_by_id: Mapping[str, Any], allocation: Mapping[str, Any],
             family: str, held_ids: Sequence[str],
             common_mean: np.ndarray, common_var: np.ndarray,
             t1_core) -> dict[str, Any]:
    segments = prepare_segments(scans_by_id, allocation, family)
    entries = allocation["entries"]
    people = sorted(e["participant"] for e in entries)
    if len(people) not in (3, 9):
        raise ValueError("bridge requires N=3 or N=9")
    inner_record, selection_a = _inner_alpha_selection(
        segments, people, t1_core, budget=int(allocation["budget"])
    )
    # Outer fit uses only allocated training frames; common reference is
    # accepted for evaluation metrics only and is not passed to SVD fitting.
    x_fit = np.concatenate([segments[e["participant"]]["x"] for e in entries], axis=0)
    y_fit = np.concatenate([segments[e["participant"]]["y"] for e in entries], axis=0)
    if len(x_fit) != 360 or len(x_fit) != len(y_fit):
        raise ValueError("outer fit frame count differs from frozen B=360")
    state = prepare_svd(x_fit, y_fit)
    n_fit = int(state["n_train"])
    if n_fit != 360:
        raise ValueError("outer SVD frame count mismatch")
    local_mean = y_fit.mean(axis=0)
    local_variance = y_fit.var(axis=0)
    if np.any(local_variance <= 1e-12) or not np.isfinite(local_variance).all():
        raise ValueError("invalid local normalization variance")
    selected_alpha = float(selection_a["selected_alpha_normalized"])
    mapping = complexity_mapping(state, BRIDGE_FIXED_RHO)
    arm_specs = {
        "A_selected_alpha": {
            "alpha_normalized": selected_alpha,
            "alpha_actual": selected_alpha * n_fit,
            "selection": selection_a,
        },
        "C_fixed_complexity": {
            "mapping": mapping,
            "selection": {
                "selection_mode": "fixed-complexity-fraction",
                "fixed_complexity_fraction": float(BRIDGE_FIXED_RHO),
            },
        },
    }
    for scan_id in held_ids:
        if scan_id not in scans_by_id:
            raise ValueError("outer-held-out scan absent from loaded training role")
        scan = scans_by_id[scan_id]
        if scan.role != "train":
            raise PermissionError("bridge evaluation accepts training-role scans only")
        if scan.participant in set(people):
            raise ValueError("outer-held participant present in fit allocation")
    arms_out: dict[str, Any] = {}
    for arm in BRIDGE_ARMS:
        spec = arm_specs[arm]
        if arm == "A_selected_alpha":
            alpha_norm = float(spec["alpha_normalized"])
            t = float(spec["alpha_actual"])
            target_df = None
        else:
            mp = spec["mapping"]
            alpha_norm = float(mp["alpha_normalized"])
            t = float(mp["alpha_actual"])
            target_df = float(mp["target_df"])
        achieved_df = effective_df(state, t)
        if arm == "C_fixed_complexity":
            if abs(achieved_df - target_df) > max(1e-9, 1e-7 * target_df):
                raise ValueError("bridge complexity target not achieved")
        per_scan: dict[str, Any] = {}
        common_rows = []
        predictions: dict[str, np.ndarray] = {}
        for scan_id in held_ids:
            scan = scans_by_id[scan_id]
            x_eval = np.asarray(scan.features[family][BRIDGE_SUPPORT], dtype=np.float64)
            pred = svd_predict(state, x_eval, t)
            if pred.shape != (120, 64) or not np.isfinite(pred).all():
                raise ValueError("invalid bridge outer prediction")
            predictions[scan_id] = pred
            target = np.asarray(scan.target[BRIDGE_SUPPORT], dtype=np.float64)
            metric = t1_core.scan_metrics(pred, target, common_mean, common_var)
            common_rows.append((scan_id, scan.participant, metric))
            per_scan[scan_id] = {
                "participant": scan.participant,
                "common": _jsonable(metric),
            }
        macro = t1_core.participant_macro(common_rows)
        for key, value in macro.items():
            if not np.isfinite(value):
                raise ValueError(f"non-finite bridge primary metric {key}")
        arms_out[arm] = {
            "alpha_normalized": float(alpha_norm),
            "alpha_actual": float(t),
            "effective_df": float(achieved_df),
            "effective_df_fraction": float(achieved_df / n_fit),
            "target_df": target_df,
            "selection": spec["selection"],
            "per_scan": per_scan,
            "participant_macro": _jsonable(macro),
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
