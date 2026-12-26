"""Ridge fitting, participant-grouped inner selection and outer evaluation."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from p1_config import ALPHAS_NORMALIZED, FAMILIES, FAMILY_DIMS, SUPPORT
from sampling import allocation_frame_indices


def prepare_segments(scans_by_id: Mapping[str, Any], allocation: Mapping[str, Any],
                     family: str) -> dict[str, dict[str, Any]]:
    if family not in FAMILIES:
        raise ValueError(f"unsupported P1 family {family}")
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
            raise PermissionError("P1 fitting accepts training-role scans only")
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


def select_alpha(scans_by_id: Mapping[str, Any], allocation: Mapping[str, Any],
                 family: str, t1_core,
                 alphas: Sequence[float] = ALPHAS_NORMALIZED) -> dict[str, Any]:
    """Leave-one-participant-out inner selection using allocated segments only."""
    segments = prepare_segments(scans_by_id, allocation, family)
    entries = allocation["entries"]
    allocated_scan_ids = [e["scan_id"] for e in entries]
    inner_folds = t1_core.inner_leave_one_participant_out(allocated_scan_ids)
    if len(inner_folds) != len(entries):
        raise ValueError("inner LOO fold count differs from allocated participants")
    names = [float(a) for a in alphas]
    per_alpha_folds: dict[float, list[float]] = {a: [] for a in names}
    inner_record = []
    for fit_ids, val_ids in inner_folds:
        if len(val_ids) != 1:
            raise ValueError("inner LOO validation must have one allocated scan")
        fit_people = []
        for sid in fit_ids:
            match = [p for p, rec in segments.items() if rec["scan_id"] == sid]
            if len(match) != 1:
                raise ValueError("inner fit scan is outside allocated segments")
            fit_people.append(match[0])
        val_scan = val_ids[0]
        val_match = [p for p, rec in segments.items() if rec["scan_id"] == val_scan]
        if len(val_match) != 1:
            raise ValueError("inner validation scan is outside allocated segments")
        val_person = val_match[0]
        if val_person in fit_people:
            raise ValueError("inner participant leakage")
        x_fit = np.concatenate([segments[p]["x"] for p in fit_people], axis=0)
        y_fit = np.concatenate([segments[p]["y"] for p in fit_people], axis=0)
        x_val = segments[val_person]["x"]
        y_val = segments[val_person]["y"]
        if len(x_fit) != sum(segments[p]["length"] for p in fit_people):
            raise ValueError("inner fit row count mismatch")
        # Inner selection variance is fitted only on the inner-fitting allocated
        # segments; the outer common reference variance is never used here.
        inner_len = int(segments[val_person]["length"])
        if any(segments[p]["length"] != inner_len for p in fit_people):
            raise ValueError("inner folds require matched allocated segment lengths")
        mean_in, var_in = t1_core.training_scale(
            [segments[p]["y"] for p in fit_people], np.arange(inner_len, dtype=np.int64)
        )
        grid = t1_core.ridge_grid_predictions_reused_svd(
            x_fit, y_fit, {val_scan: x_val}, names
        )
        fold_scores = {}
        for alpha in names:
            metric = t1_core.scan_metrics(
                grid[alpha][val_scan], y_val, mean_in, var_in
            )
            macro = t1_core.participant_macro([(val_scan, val_person, metric)])
            value = float(macro["normalized_mse"])
            if not np.isfinite(value):
                raise ValueError("non-finite inner selection score")
            per_alpha_folds[alpha].append(value)
            fold_scores[str(alpha)] = value
        inner_record.append({
            "val_participant": val_person,
            "val_scan_id": val_scan,
            "fit_participants": sorted(fit_people),
            "inner_val_normalized_mse": fold_scores,
        })
    curve = {a: float(np.mean(per_alpha_folds[a])) for a in names}
    selected = min(names, key=lambda a: (curve[a], a))
    return {
        "selected_alpha_normalized": float(selected),
        "alpha_curve": curve,
        "alpha_curve_by_string": {str(a): curve[a] for a in names},
        "inner_fold_count": len(inner_folds),
        "inner_folds": inner_record,
    }


def fit_predict_outer(scans_by_id: Mapping[str, Any], allocation: Mapping[str, Any],
                      family: str, outer_held_ids: Sequence[str], alpha: float,
                      t1_core) -> dict[str, Any]:
    segments = prepare_segments(scans_by_id, allocation, family)
    x_fit = np.concatenate([segments[e["participant"]]["x"] for e in allocation["entries"]], axis=0)
    y_fit = np.concatenate([segments[e["participant"]]["y"] for e in allocation["entries"]], axis=0)
    if len(x_fit) != int(allocation["budget"]) or len(x_fit) != len(y_fit):
        raise ValueError("outer fit frame count differs from budget")
    if not np.isfinite(x_fit).all() or not np.isfinite(y_fit).all():
        raise ValueError("non-finite outer fit data")
    predictions: dict[str, np.ndarray] = {}
    for scan_id in outer_held_ids:
        if scan_id not in scans_by_id:
            raise ValueError("outer-held-out scan absent from loaded training role")
        scan = scans_by_id[scan_id]
        if scan.role != "train":
            raise PermissionError("P1 evaluation accepts training-role scans only")
        x_eval = np.asarray(scan.features[family][SUPPORT], dtype=np.float64)
        if x_eval.shape != (len(SUPPORT), FAMILY_DIMS[family]):
            raise ValueError("outer evaluation feature shape mismatch")
        pred = t1_core.fit_single_ridge(x_fit, y_fit, x_eval, float(alpha))
        pred = np.asarray(pred, dtype=np.float64)
        if pred.shape != (len(SUPPORT), 64) or not np.isfinite(pred).all():
            raise ValueError("invalid outer prediction")
        predictions[scan_id] = pred
    local_mean = y_fit.mean(axis=0)
    local_variance = y_fit.var(axis=0)
    if np.any(~np.isfinite(local_variance)) or np.any(local_variance <= 1e-12):
        raise ValueError("invalid budget-local normalization variance")
    return {
        "predictions": predictions,
        "fit_frames": int(len(x_fit)),
        "local_mean": local_mean,
        "local_variance": local_variance,
    }


def evaluate_predictions(scans_by_id: Mapping[str, Any],
                         predictions: Mapping[str, np.ndarray],
                         held_ids: Sequence[str],
                         common_mean: np.ndarray, common_variance: np.ndarray,
                         local_mean: np.ndarray, local_variance: np.ndarray,
                         t1_core) -> dict[str, Any]:
    if any(sid not in predictions for sid in held_ids):
        raise ValueError("missing outer-held-out prediction")
    common_rows = []
    local_rows = []
    per_scan = {}
    for scan_id in held_ids:
        scan = scans_by_id[scan_id]
        if scan.role != "train":
            raise PermissionError("P1 metrics accept training-role scans only")
        target = np.asarray(scan.target[SUPPORT], dtype=np.float64)
        pred = np.asarray(predictions[scan_id], dtype=np.float64)
        if pred.shape != target.shape or pred.shape != (len(SUPPORT), 64):
            raise ValueError("prediction/target shape mismatch")
        metric_common = t1_core.scan_metrics(pred, target, common_mean, common_variance)
        metric_local = t1_core.scan_metrics(pred, target, local_mean, local_variance)
        common_rows.append((scan_id, scan.participant, metric_common))
        local_rows.append((scan_id, scan.participant, metric_local))
        per_scan[scan_id] = {
            "participant": scan.participant,
            "common": {k: (v.tolist() if hasattr(v, "tolist") else float(v))
                       for k, v in metric_common.items()},
            "budget_local": {k: (v.tolist() if hasattr(v, "tolist") else float(v))
                             for k, v in metric_local.items()},
        }
    macro_common = t1_core.participant_macro(common_rows)
    macro_local = t1_core.participant_macro(local_rows)
    for key in macro_common:
        if not np.isfinite(macro_common[key]):
            raise ValueError(f"non-finite primary endpoint metric {key}")
        if not np.isfinite(macro_local[key]):
            raise ValueError(f"non-finite budget-local endpoint metric {key}")
    return {
        "predictions": predictions,
        "per_scan": per_scan,
        "participant_macro": macro_common,
        "participant_macro_budget_local": macro_local,
        "scan_count": len(held_ids),
        "participant_count": len({scans_by_id[sid].participant for sid in held_ids}),
    }
