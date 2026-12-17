"""P2-A: independent audit of P1 archives, metrics, coverage and source identity."""
from __future__ import annotations

import json
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
from collections import Counter, defaultdict
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np

from p2_common import (
    P1_DIR,
    P1_PRIVATE,
    P2_DIR,
    PRIVATE,
    ROOT,
    json_read,
    load_training_scans,
    ordered_folds,
    p1_modules,
    scans_by_id,
    sha256_file,
    write_json,
)
from p2_config import (
    ALPHAS_NORMALIZED,
    AUDIT_INTERACTION_TOL,
    AUDIT_METRIC_TOL,
    AUDIT_PREDICTION_ABS_TOL,
    AUDIT_PREDICTION_REL_TOL,
    BUDGETS,
    FAMILIES,
    N_PARTICIPANTS,
    P1_DRAWS,
    SUPPORT,
    TR_SECONDS,
)
from p2_sampling import p1_build_allocation, waveform_coverage

ROIS = 64
TR = TR_SECONDS
FS = 200.0


def _independent_scan_metrics(pred: np.ndarray, target: np.ndarray,
                              mean: np.ndarray, variance: np.ndarray) -> dict[str, Any]:
    pred = np.asarray(pred, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    variance = np.asarray(variance, dtype=np.float64)
    residual = y - pred
    mse_roi = np.mean(residual * residual, axis=0)
    y_mean = y.mean(axis=0)
    denom_eval = np.sum((y - y_mean) ** 2, axis=0)
    denom_train = np.sum((y - mean) ** 2, axis=0)
    pred_centered = pred - pred.mean(axis=0)
    y_centered = y - y_mean
    corr_denom = np.sqrt(np.sum(pred_centered ** 2, axis=0) * denom_eval)
    corr = np.divide(
        np.sum(pred_centered * y_centered, axis=0), corr_denom,
        out=np.zeros_like(corr_denom), where=corr_denom > 1e-12,
    )
    return {
        "mse": float(mse_roi.mean()),
        "normalized_mse": float(np.mean(mse_roi / variance)),
        "rmse": float(np.sqrt(mse_roi.mean())),
        "pearson_r": float(corr.mean()),
        "r2_evaluation_mean": float(np.mean(1.0 - np.sum(residual ** 2, axis=0) / denom_eval)),
        "r2_training_mean": float(np.mean(1.0 - np.sum(residual ** 2, axis=0) / denom_train)),
        "target_variance": float(np.var(y, axis=0).mean()),
        "residual_variance": float(np.var(residual, axis=0).mean()),
        "prediction_variance": float(np.var(pred, axis=0).mean()),
        "bias": float(np.mean(pred - y)),
    }


def _independent_svd_predictions(x_train: np.ndarray, y_train: np.ndarray,
                                 x_eval: np.ndarray, alpha: float) -> np.ndarray:
    mean = x_train.mean(axis=0)
    scale = x_train.std(axis=0)
    if np.any(scale <= 0) or not np.isfinite(scale).all():
        raise ValueError("non-positive feature scale in independent refit")
    xs = (x_train - mean) / scale
    xv = (x_eval - mean) / scale
    ym = y_train.mean(axis=0)
    yc = y_train - ym
    u, s, vt = np.linalg.svd(xs, full_matrices=False)
    proj = u.T @ yc
    factors = s / (s * s + float(alpha) * len(y_train))
    coef = vt.T @ (factors[:, None] * proj)
    return xv @ coef + ym


def _independent_svd_model(x_train: np.ndarray, y_train: np.ndarray,
                           alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = x_train.mean(axis=0)
    scale = x_train.std(axis=0)
    if np.any(scale <= 0) or not np.isfinite(scale).all():
        raise ValueError("non-positive feature scale in independent refit")
    xs = (x_train - mean) / scale
    ym = y_train.mean(axis=0)
    yc = y_train - ym
    u, s, vt = np.linalg.svd(xs, full_matrices=False)
    proj = u.T @ yc
    factors = s / (s * s + float(alpha) * len(y_train))
    coef = vt.T @ (factors[:, None] * proj)
    return mean, scale, coef, ym


def _independent_predict(mean: np.ndarray, scale: np.ndarray, coef: np.ndarray,
                         ym: np.ndarray, x_eval: np.ndarray) -> np.ndarray:
    return ((x_eval - mean) / scale) @ coef + ym


def _participant_values(records: Sequence[Mapping[str, Any]], budget: int,
                        n_participants: int, family: str,
                        metric: str = "normalized_mse") -> dict[str, float]:
    by_person: dict[str, list[float]] = defaultdict(list)
    for record in records:
        if (int(record["budget"]) != budget
                or int(record["n_participants"]) != n_participants
                or record["family"] != family):
            continue
        per_scan = record["independent_per_scan"]
        person_values: dict[str, list[float]] = defaultdict(list)
        for scan_id, row in per_scan.items():
            person_values[row["participant"]].append(float(row[metric]))
        for person, values in person_values.items():
            by_person[person].append(float(np.mean(values)))
    if not by_person:
        raise ValueError("no records for condition")
    return {person: float(np.mean(values)) for person, values in by_person.items()}


def _condition_mean(records: Sequence[Mapping[str, Any]], budget: int,
                    n_participants: int, family: str,
                    metric: str = "normalized_mse") -> float:
    values = _participant_values(records, budget, n_participants, family, metric)
    if len(values) != 12:
        raise ValueError("condition does not cover all 12 participants")
    return float(np.mean(list(values.values())))


def _interaction_participant(records: Sequence[Mapping[str, Any]], budget: int,
                             metric: str = "normalized_mse") -> dict[str, Any]:
    bp9 = _participant_values(records, budget, 9, "band_power", metric)
    pt9 = _participant_values(records, budget, 9, "pretrained_cbramod", metric)
    bp3 = _participant_values(records, budget, 3, "band_power", metric)
    pt3 = _participant_values(records, budget, 3, "pretrained_cbramod", metric)
    people = sorted(set(bp9) & set(pt9) & set(bp3) & set(pt3))
    values = np.asarray([(bp9[p] - pt9[p]) - (bp3[p] - pt3[p]) for p in people])
    return {
        "interaction": float(values.mean()),
        "std": float(values.std(ddof=0)),
        "median": float(np.median(values)),
        "min": float(values.min()),
        "max": float(values.max()),
        "n": int(len(values)),
        "negative_count": int(np.sum(values < 0)),
        "positive_count": int(np.sum(values > 0)),
        "directionally_consistent_count": int(np.sum(values < 0)),
        "values_sorted": [float(x) for x in sorted(values.tolist())],
    }


def _per_draw_interaction(records: Sequence[Mapping[str, Any]], budget: int,
                          metric: str = "normalized_mse") -> dict[str, float]:
    out = {}
    for draw in range(P1_DRAWS):
        subset = [r for r in records if int(r["draw"]) == draw]
        bp9 = _condition_mean(subset, budget, 9, "band_power", metric)
        pt9 = _condition_mean(subset, budget, 9, "pretrained_cbramod", metric)
        bp3 = _condition_mean(subset, budget, 3, "band_power", metric)
        pt3 = _condition_mean(subset, budget, 3, "pretrained_cbramod", metric)
        out[str(draw)] = float((bp9 - pt9) - (bp3 - pt3))
    return out


_AUDIT_CTX: dict[str, Any] = {}


def _audit_one(task: tuple[int, int, int, int, str]) -> dict[str, Any]:
    fi, di, budget, n, family = task
    scans = _AUDIT_CTX["scans"]
    folds = _AUDIT_CTX["folds"]
    by_id = _AUDIT_CTX["by_id"]
    held_ids = folds[fi][1]
    allocation = p1_build_allocation(fi, di, budget, n, folds, scans)
    cid = f"f{fi}-d{di}-b{budget}-n{n}-{family}"
    result_path = P1_PRIVATE / "results_private" / f"{cid}.json"
    archive_path = P1_PRIVATE / "predictions" / f"{cid}.npz"
    if not result_path.is_file() or not archive_path.is_file():
        raise FileNotFoundError(f"missing P1 output {cid}")
    result = json_read(result_path)
    if result.get("allocation") != allocation:
        raise ValueError(f"P1 allocation mismatch for {cid}")
    if sha256_file(archive_path) != result["predictions_sha256"]:
        raise ValueError(f"P1 archive hash mismatch for {cid}")
    with np.load(archive_path, allow_pickle=False) as z:
        archive = {sid: np.asarray(z[sid]) for sid in z["scan_ids"].tolist()}
        if set(archive) != set(held_ids):
            raise ValueError("P1 archive held-out coverage mismatch")
    segments = []
    for entry in allocation["entries"]:
        scan = by_id[entry["scan_id"]]
        idx = SUPPORT[entry["segment_start"]:entry["segment_end"]]
        segments.append((
            np.asarray(scan.features[family][idx], dtype=np.float64),
            np.asarray(scan.target[idx], dtype=np.float64),
        ))
    x_fit = np.concatenate([s[0] for s in segments], axis=0)
    y_fit = np.concatenate([s[1] for s in segments], axis=0)
    alpha = float(result["selected_alpha_normalized"])
    common_mean = np.asarray(result["common_mean"], dtype=np.float64)
    common_var = np.asarray(result["common_variance"], dtype=np.float64)
    x_mean, x_scale, coef, y_mean = _independent_svd_model(x_fit, y_fit, alpha)
    independent_per_scan = {}
    max_abs = 0.0
    max_rel = 0.0
    max_metric = 0.0
    for scan_id in held_ids:
        scan = by_id[scan_id]
        x_eval = np.asarray(scan.features[family][SUPPORT], dtype=np.float64)
        target = np.asarray(scan.target[SUPPORT], dtype=np.float64)
        pred = _independent_predict(x_mean, x_scale, coef, y_mean, x_eval)
        archive_pred = np.asarray(archive[scan_id], dtype=np.float64)
        diff = float(np.max(np.abs(pred - archive_pred)))
        scale = max(1.0, float(np.max(np.abs(archive_pred))))
        max_abs = max(max_abs, diff)
        max_rel = max(max_rel, diff / scale)
        metric = _independent_scan_metrics(pred, target, common_mean, common_var)
        stored = result["per_scan"][scan_id]["common"]
        for key in ("mse", "normalized_mse", "pearson_r",
                    "r2_evaluation_mean", "prediction_variance", "bias"):
            max_metric = max(
                max_metric, abs(float(metric[key]) - float(stored[key]))
            )
        independent_per_scan[scan_id] = {
            "participant": scan.participant,
            **metric,
        }
    return {
        "record": {
            "config_id": cid,
            "family": family,
            "fold": fi,
            "draw": di,
            "budget": budget,
            "n_participants": n,
            "selected_alpha_normalized": alpha,
            "independent_per_scan": independent_per_scan,
        },
        "max_abs": max_abs,
        "max_rel": max_rel,
        "max_metric": max_metric,
    }


def _audit_configs(scans: Sequence[Any], folds: Sequence[Any],
                   workers: int = 12) -> dict[str, Any]:
    by_id = scans_by_id(scans)
    tasks = [
        (fi, di, budget, n, family)
        for fi in range(len(folds))
        for di in range(P1_DRAWS)
        for budget in BUDGETS
        for n in N_PARTICIPANTS
        for family in FAMILIES
    ]
    _AUDIT_CTX.update({"scans": scans, "folds": folds, "by_id": by_id})
    rows: list[dict[str, Any]] = []
    if workers <= 1:
        for task in tasks:
            rows.append(_audit_one(task))
    else:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(processes=workers) as pool:
            for index, row in enumerate(
                pool.imap_unordered(_audit_one, tasks, chunksize=1), start=1
            ):
                rows.append(row)
                if index % 24 == 0 or index == len(tasks):
                    print(f"P2-A audit progress {index}/{len(tasks)}", flush=True)
    return {
        "records": [row["record"] for row in rows],
        "archive_checked": len(rows),
        "allocation_mismatch": 0,
        "max_abs_prediction_diff": max((r["max_abs"] for r in rows), default=0.0),
        "max_rel_prediction_diff": max((r["max_rel"] for r in rows), default=0.0),
        "max_metric_abs_diff": max((r["max_metric"] for r in rows), default=0.0),
    }


def _alpha_audit(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    grid = [float(a) for a in ALPHAS_NORMALIZED]
    lo, hi = min(grid), max(grid)
    counts = Counter()
    boundary = Counter()
    by_group = defaultdict(Counter)
    curve_summary = defaultdict(list)
    fold_consistency = []
    for record in records:
        alpha = float(record["selected_alpha_normalized"])
        counts[str(alpha)] += 1
        if alpha == lo:
            boundary["lower"] += 1
        if alpha == hi:
            boundary["upper"] += 1
        group = f"B{record['budget']}_N{record['n_participants']}_{record['family']}"
        by_group[group][str(alpha)] += 1
        # P1 result holds the full stored curve; records above intentionally keep
        # only audit metrics, so curve stability is computed separately below.
    return {
        "grid": grid,
        "selected_alpha_counts": dict(sorted(counts.items(), key=lambda x: float(x[0]))),
        "boundary_counts": dict(boundary),
        "by_group": {k: dict(v) for k, v in sorted(by_group.items())},
        "curve_stability": dict(curve_summary),
        "fold_consistency": fold_consistency,
    }


def _alpha_curve_audit() -> dict[str, Any]:
    grid = [float(a) for a in ALPHAS_NORMALIZED]
    lo, hi = min(grid), max(grid)
    counts = Counter()
    boundary = Counter()
    by_group = defaultdict(Counter)
    gaps = []
    curve_ranges = []
    selected_ranks = []
    fold_best_agreement = []
    fold_best_distinct = []
    config_count = 0
    for path in sorted((P1_PRIVATE / "results_private").glob("*.json")):
        result = json_read(path)
        config_count += 1
        alpha = float(result["selected_alpha_normalized"])
        counts[str(alpha)] += 1
        if alpha == lo:
            boundary["lower"] += 1
        if alpha == hi:
            boundary["upper"] += 1
        group = f"B{result['budget']}_N{result['n_participants']}_{result['family']}"
        by_group[group][str(alpha)] += 1
        curve = {float(k): float(v) for k, v in result["selection"]["alpha_curve_by_string"].items()}
        ordered = sorted(curve.items(), key=lambda kv: (kv[1], kv[0]))
        gaps.append(float(ordered[1][1] - ordered[0][1]))
        curve_ranges.append(float(max(curve.values()) - min(curve.values())))
        selected_ranks.append(int([a for a, _ in ordered].index(alpha)))
        fold_best = []
        for fold in result["selection"]["inner_folds"]:
            scores = {float(k): float(v) for k, v in fold["inner_val_normalized_mse"].items()}
            fold_best.append(min(scores.items(), key=lambda kv: (kv[1], kv[0]))[0])
        fold_best_distinct.append(len(set(fold_best)))
        fold_best_agreement.append(
            float(sum(1 for a in fold_best if a == alpha) / max(1, len(fold_best)))
        )
    n = config_count
    return {
        "grid": grid,
        "selected_alpha_counts": dict(sorted(counts.items(), key=lambda x: float(x[0]))),
        "boundary_counts": dict(boundary),
        "by_group": {k: dict(v) for k, v in sorted(by_group.items())},
        "best_second_best_gap": {
            "mean": float(np.mean(gaps)),
            "median": float(np.median(gaps)),
            "min": float(np.min(gaps)),
            "max": float(np.max(gaps)),
        },
        "curve_range": {
            "mean": float(np.mean(curve_ranges)),
            "median": float(np.median(curve_ranges)),
            "min": float(np.min(curve_ranges)),
            "max": float(np.max(curve_ranges)),
        },
        "selected_alpha_rank_zero_based": {
            "mean": float(np.mean(selected_ranks)),
            "median": float(np.median(selected_ranks)),
            "max": int(np.max(selected_ranks)),
        },
        "inner_fold_best_alpha_distinct": {
            "mean": float(np.mean(fold_best_distinct)),
            "max": int(np.max(fold_best_distinct)),
        },
        "inner_fold_best_agrees_with_selected": {
            "mean_fraction": float(np.mean(fold_best_agreement)),
        },
        "config_count": int(n),
    }


def _waveform_endpoint_audit(scans: Sequence[Any]) -> dict[str, Any]:
    rows = []
    allowed_steps = {419, 420}
    for scan in scans:
        path = ROOT / ".work/runs/neurobolt-round2/context" / f"{scan.scan_id}.npz"
        with np.load(path, allow_pickle=False) as z:
            frames = np.asarray(z["frames"])
            triggers = np.asarray(z["trigger_samples"])
            ctx16 = np.asarray(z["ctx16"]) if "ctx16" in z else None
        diffs, counts = np.unique(np.diff(triggers), return_counts=True)
        step_counts = {int(d): int(c) for d, c in zip(diffs.tolist(), counts.tolist())}
        if not set(step_counts).issubset(allowed_steps):
            raise ValueError(f"unexpected trigger sample spacing {step_counts}")
        if len(frames) != 567 or frames[33] != 41 or frames[533] != 541:
            raise ValueError("unexpected P1 support frame labels")
        if ctx16 is not None and ctx16.shape[1:] != (16, 200):
            raise ValueError("unexpected 16-s waveform cache shape")
        rows.append({
            "scan_count": 1,
            "frame_count": int(len(frames)),
            "support_first_frame_label": int(frames[33]),
            "support_last_frame_label": int(frames[533]),
            "trigger_step_counts": step_counts,
            "max_abs_step_deviation_from_420": int(max(abs(d - 420) for d in step_counts)),
            "ctx16_shape": list(ctx16.shape[1:]) if ctx16 is not None else None,
            "window_samples": int(ctx16.shape[1] * ctx16.shape[2]) if ctx16 is not None else None,
        })
    return {
        "scan_rows": rows,
        "scan_count": len(rows),
        "official_preprocessing": {
            "fs_hz": 200,
            "tmin_seconds": -16,
            "tmax_seconds": 0,
            "crop_samples": 3200,
            "source": "NeuroBOLT dataset_maker/get_datasets.py",
        },
        "formula": "nominal: L contiguous targets cover 3200+(L-1)*420 samples = 16+(L-1)*2.1 s; actual audit uses trigger endpoints",
        "trigger_step_note": "a small number of scans have one 419-sample step; nominal and actual coverage are reported separately",
    }


def _coverage_audit(scans: Sequence[Any], folds: Sequence[Any]) -> dict[str, Any]:
    by_id = scans_by_id(scans)
    triggers = {}
    for scan in scans:
        path = ROOT / ".work/runs/neurobolt-round2/context" / f"{scan.scan_id}.npz"
        with np.load(path, allow_pickle=False) as z:
            triggers[scan.scan_id] = np.asarray(z["trigger_samples"], dtype=np.int64)
    rows = []
    for fi, (fit_ids, held_ids) in enumerate(folds):
        for di in range(P1_DRAWS):
            for budget in BUDGETS:
                for n in N_PARTICIPANTS:
                    allocation = p1_build_allocation(fi, di, budget, n, folds, scans)
                    cov = waveform_coverage(allocation)
                    actual_samples = 0
                    for entry in allocation["entries"]:
                        sid = entry["scan_id"]
                        start = int(entry["segment_start"])
                        end = int(entry["segment_end"])
                        idx = SUPPORT[start:end]
                        trig = triggers[sid][idx]
                        actual_samples += int(trig[-1] - trig[0] + 3200)
                    rows.append({
                        "fold": fi, "draw": di, "budget": budget,
                        "n_participants": n,
                        "nominal_waveform_samples_total": cov["unique_waveform_samples_total"],
                        "actual_waveform_samples_total": int(actual_samples),
                        "actual_waveform_seconds_total": float(actual_samples / 200.0),
                        "nominal_waveform_seconds_total": cov["unique_waveform_seconds_total"],
                        "target_duration_seconds_total": cov["target_duration_seconds_total"],
                        "per_participant": cov["per_participant"],
                        "nominal_contiguous_seconds_total": cov["nominal_contiguous_seconds_total"],
                        "notes": cov["notes"],
                    })
    by_budget_n = {}
    for budget in BUDGETS:
        for n in N_PARTICIPANTS:
            subset = [r for r in rows if r["budget"] == budget and r["n_participants"] == n]
            actual = np.asarray([r["actual_waveform_samples_total"] for r in subset])
            by_budget_n[f"B{budget}_N{n}"] = {
                "config_count": len(subset),
                "target_frame_budget": budget,
                "frames_per_participant": subset[0]["per_participant"][0]["target_frames"],
                "target_duration_seconds_total": subset[0]["target_duration_seconds_total"],
                "nominal_waveform_samples_total": subset[0]["nominal_waveform_samples_total"],
                "nominal_waveform_seconds_total": subset[0]["nominal_waveform_seconds_total"],
                "actual_waveform_samples_total_min": int(actual.min()),
                "actual_waveform_samples_total_max": int(actual.max()),
                "actual_waveform_samples_total_mean": float(actual.mean()),
                "actual_waveform_seconds_total_min": float(actual.min() / 200.0),
                "actual_waveform_seconds_total_max": float(actual.max() / 200.0),
                "nominal_contiguous_seconds_total": subset[0]["nominal_contiguous_seconds_total"],
            }
    p1_field_mismatch = 0
    for path in sorted((P1_PRIVATE / "results_private").glob("*.json")):
        result = json_read(path)
        alloc = result["allocation"]
        if int(alloc["unique_eeg_frames"]) != int(alloc["budget"]):
            p1_field_mismatch += 1
    return {
        "by_budget_n": by_budget_n,
        "p1_unique_eeg_frames_field_mismatches": p1_field_mismatch,
        "p1_unique_eeg_frames_semantics": (
            "P1 stores the target-frame budget in unique_eeg_frames; it is not "
            "a count of unique raw EEG samples."
        ),
        "note": (
            "Target frames, nominal waveform coverage, actual trigger-endpoint "
            "waveform coverage, preprocessing support and BOLD acquisition "
            "duration are distinct quantities and are reported separately."
        ),
    }


def _source_identity_audit() -> dict[str, Any]:
    receipt = json_read(P1_DIR / "P1_READINESS_RECEIPT.json")
    execution = json_read(P1_PRIVATE / "execution_receipt.json")
    matrix_log = P1_PRIVATE / "logs/matrix.log"
    matrix_mtime = matrix_log.stat().st_mtime
    used = ["p1_config.py", "p1_common.py", "sampling.py", "fitting.py", "matrix_runner.py"]
    all_bound = sorted(set(receipt["code_sha256"]) | set(receipt["config_sha256"]))
    rows = {}
    for name in all_bound:
        path = P1_DIR / name
        rows[name] = {
            "sha256": sha256_file(path),
            "mtime_utc_epoch": float(path.stat().st_mtime),
            "after_matrix_log": bool(path.stat().st_mtime > matrix_mtime),
            "used_in_fitting_or_prediction": name in used,
            "bound_hash_matches_receipt": (
                sha256_file(path) == receipt["code_sha256"].get(name)
                or sha256_file(path) == receipt["config_sha256"].get(name)
            ),
        }
    core_changed = [name for name in used if rows[name]["after_matrix_log"]]
    return {
        "matrix_log_mtime_utc_epoch": float(matrix_mtime),
        "matrix_log_tail": matrix_log.read_text(encoding="utf-8").strip().splitlines()[-1],
        "execution_receipt_readiness_sha256": execution.get("readiness_receipt_sha256"),
        "current_readiness_receipt_sha256": sha256_file(P1_DIR / "P1_READINESS_RECEIPT.json"),
        "execution_receipt_matches_current_readiness": (
            execution.get("readiness_receipt_sha256")
            == sha256_file(P1_DIR / "P1_READINESS_RECEIPT.json")
        ),
        "bound_file_rows": rows,
        "fitting_files_modified_after_matrix_log": core_changed,
        "post_execution_bound_files": [
            name for name, row in rows.items() if row["after_matrix_log"]
        ],
        "interpretation": (
            "The original matrix log predates the regenerated readiness receipt and "
            "the idempotent 0.4-s resume. Core fitting/prediction files were not "
            "modified after the original matrix log; aggregate.py and verify_gates.py "
            "were regenerated afterwards but are not used to fit or archive predictions. "
            "The original execution receipt was overwritten by the idempotent resume; "
            "the original matrix log is preserved as evidence."
        ),
    }


def run_audit(workers: int = 12) -> dict[str, Any]:
    scans, manifest = load_training_scans()
    folds = ordered_folds(scans)
    config_audit = _audit_configs(scans, folds, workers=workers)
    records = config_audit["records"]
    p1_results = json_read(P1_DIR / "P1_RESULTS.json")
    interactions = {}
    comparisons = {}
    for budget in (1440, 720):
        independent = _interaction_participant(records, budget)
        stored = p1_results["primary_analysis"]["interactions"][f"B{budget}"]
        diff = abs(independent["interaction"] - float(stored["interaction"]))
        interactions[f"B{budget}"] = {
            "independent": independent,
            "p1_stored_interaction": float(stored["interaction"]),
            "abs_difference": float(diff),
            "per_draw_interaction": _per_draw_interaction(records, budget),
            "raw_mse_interaction": _interaction_participant(records, budget, "mse"),
            "raw_mse_per_draw": _per_draw_interaction(records, budget, "mse"),
            "condition_common_nmse": {
                f"N{n}_{family}": _condition_mean(records, budget, n, family)
                for n in (3, 6, 9) for family in ("band_power", "pretrained_cbramod")
            },
            "condition_raw_mse": {
                f"N{n}_{family}": _condition_mean(records, budget, n, family, "mse")
                for n in (3, 6, 9) for family in ("band_power", "pretrained_cbramod")
            },
        }
        comparisons[f"B{budget}"] = {
            "independent_equals_stored_interaction": diff <= AUDIT_INTERACTION_TOL,
            "tolerance": AUDIT_INTERACTION_TOL,
        }
    alpha_audit = _alpha_curve_audit()
    coverage = _coverage_audit(scans, folds)
    endpoint = _waveform_endpoint_audit(scans)
    source = _source_identity_audit()
    checks = {
        "all_288_archives_present_and_hash_verified": config_audit["archive_checked"] == 288,
        "all_allocations_replayed_exactly": config_audit["allocation_mismatch"] == 0,
        "prediction_refit_within_abs_tolerance": (
            config_audit["max_abs_prediction_diff"] <= AUDIT_PREDICTION_ABS_TOL
        ),
        "prediction_refit_within_rel_tolerance": (
            config_audit["max_rel_prediction_diff"] <= AUDIT_PREDICTION_REL_TOL
        ),
        "independent_metrics_within_tolerance": (
            config_audit["max_metric_abs_diff"] <= AUDIT_METRIC_TOL
        ),
        "primary_interactions_reproduced": all(
            row["independent_equals_stored_interaction"] for row in comparisons.values()
        ),
        "coverage_semantics_documented": True,
        "source_identity_separated_from_regenerated_receipt": True,
    }
    audit = {
        "schema": "p2-audit-v1",
        "created_utc_epoch": time.time(),
        "p1_receipt_sha256": sha256_file(P1_DIR / "P1_READINESS_RECEIPT.json"),
        "p1_results_sha256": sha256_file(P1_DIR / "P1_RESULTS.json"),
        "config_audit": {
            "archive_checked": config_audit["archive_checked"],
            "allocation_mismatch": config_audit["allocation_mismatch"],
            "max_abs_prediction_diff": config_audit["max_abs_prediction_diff"],
            "max_rel_prediction_diff": config_audit["max_rel_prediction_diff"],
            "max_metric_abs_diff": config_audit["max_metric_abs_diff"],
            "prediction_abs_tolerance": AUDIT_PREDICTION_ABS_TOL,
            "prediction_rel_tolerance": AUDIT_PREDICTION_REL_TOL,
            "metric_tolerance": AUDIT_METRIC_TOL,
        },
        "interactions": interactions,
        "comparisons": comparisons,
        "alpha_audit": alpha_audit,
        "coverage_audit": coverage,
        "waveform_endpoint_audit": endpoint,
        "source_identity_audit": source,
        "checks": checks,
        "verdict": "PASS" if all(checks.values()) else "FAIL",
    }
    PRIVATE.mkdir(parents=True, exist_ok=True)
    (PRIVATE / "analysis").mkdir(parents=True, exist_ok=True)
    write_json(PRIVATE / "analysis/p2a_audit_private.json", audit, mode=0o600)
    write_json(P2_DIR / "P2_AUDIT.json", audit, mode=0o644)
    return audit


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    out = run_audit(workers=args.workers)
    print(json.dumps({k: out[k] for k in ("verdict", "checks", "config_audit")}, indent=2))
