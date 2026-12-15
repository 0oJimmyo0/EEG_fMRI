"""Independently verify S1 OOF predictions, metrics, and primary ridge fits."""

import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from run_s1 import METHODS, _feature_maps
from s1_data import (
    find_project_root,
    load_and_verify_preflight,
    require_s1_receipt,
    sha256_file,
    s1_code_hashes,
    covariance_namespace,
    evaluation_namespace,
    verify_runtime,
)


def independent_scan_metrics(pred, target, train_mean):
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    train_mean = np.asarray(train_mean, dtype=np.float64)
    if pred.shape != target.shape or pred.ndim != 2 or pred.shape[1] != 64:
        raise ValueError("Independent metric inputs must be aligned full-ROI matrices")
    error = pred - target
    train_centered = target - train_mean[None, :]
    target_centered = target - target.mean(axis=0, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        correlation_matrix = np.corrcoef(np.concatenate([pred, target], axis=1), rowvar=False)
    roi_corr = np.nan_to_num(np.diag(correlation_matrix[:64, 64:]), nan=0.0,
                             posinf=0.0, neginf=0.0)
    sse = np.sum(error**2, axis=0)
    eval_ss = np.sum(target_centered**2, axis=0)
    train_ss = np.sum(train_centered**2, axis=0)
    pred_fc = np.nan_to_num(np.corrcoef(pred, rowvar=False), nan=0.0,
                            posinf=0.0, neginf=0.0)
    target_fc = np.nan_to_num(np.corrcoef(target, rowvar=False), nan=0.0,
                              posinf=0.0, neginf=0.0)
    pred_fc = np.clip(pred_fc, -1.0, 1.0)
    target_fc = np.clip(target_fc, -1.0, 1.0)
    edge = np.triu_indices(64, 1)
    pred_edges, target_edges = pred_fc[edge], target_fc[edge]
    pred_edges_centered = pred_edges - pred_edges.mean()
    target_edges_centered = target_edges - target_edges.mean()
    edge_denominator = np.linalg.norm(pred_edges_centered) * np.linalg.norm(target_edges_centered)
    r2_eval = np.divide(sse, eval_ss, out=np.ones(64), where=eval_ss > 1e-12)
    r2_train = np.divide(sse, train_ss, out=np.ones(64), where=train_ss > 1e-12)
    return {
        "roi_r": float(roi_corr.mean()),
        "r2_eval": float(np.mean(1.0 - r2_eval)),
        "r2_train": float(np.mean(1.0 - r2_train)),
        "mse": float(np.mean(error**2)),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "prediction_variance": float(np.var(pred)),
        "target_variance": float(np.var(target)),
        "bias": float(np.mean(error)),
        "edge_r": float(np.dot(pred_edges_centered, target_edges_centered) / edge_denominator)
        if edge_denominator > 1e-12 else 0.0,
        "edge_mse": float(np.mean((pred_edges - target_edges) ** 2)),
        "constant_target_rois": int(np.sum(target_centered.var(axis=0) <= 1e-12)),
        "constant_prediction_rois": int(np.sum(pred.var(axis=0) <= 1e-12)),
    }


def independent_aggregate(scans, per_scan):
    scan_average = {
        key: float(np.mean([per_scan[scan][key] for scan in scans]))
        for key in next(iter(per_scan.values()))
    }
    participants = {}
    for scan in scans:
        participants.setdefault(scan.split("-", 1)[0], []).append(scan)
    per_participant = {
        person: {
            key: float(np.mean([per_scan[scan][key] for scan in person_scans]))
            for key in scan_average
        }
        for person, person_scans in participants.items()
    }
    participant_average = {
        key: float(np.mean([rows[key] for rows in per_participant.values()]))
        for key in scan_average
    }
    return {"scan_average": scan_average, "participant_average": participant_average,
            "per_participant": per_participant}


def _assert_metric_maps(actual, expected, atol):
    for aggregation in ("scan_average", "participant_average", "per_participant"):
        if set(actual[aggregation]) != set(expected[aggregation]):
            raise AssertionError(f"Metric aggregation membership differs: {aggregation}")
        if aggregation == "per_participant":
            for person in actual[aggregation]:
                for key, value in actual[aggregation][person].items():
                    if key in expected[aggregation][person] and not np.isclose(
                            value, expected[aggregation][person][key], rtol=0, atol=atol):
                        raise AssertionError(f"Independent metric mismatch: {aggregation}/{key}")
        else:
            for key, value in actual[aggregation].items():
                if key in expected[aggregation] and not np.isclose(
                        value, expected[aggregation][key], rtol=0, atol=atol):
                    raise AssertionError(f"Independent metric mismatch: {aggregation}/{key}")


def verify():
    worktree = Path(__file__).resolve().parents[2]
    root = find_project_root()
    receipt = require_s1_receipt(worktree, root)
    state = load_and_verify_preflight(worktree, root, verify_source_hashes=True)
    runtime = verify_runtime(root)
    sys.path[:0] = [str(root / "pilot/p0"), str(root / "pilot")]

    output = evaluation_namespace(root, state["config"])
    result_path = output / "results-private.json"
    prediction_path = output / "oof-predictions-private.npz"
    if not result_path.is_file() or not prediction_path.is_file():
        raise FileNotFoundError("S1 evaluation artifacts are incomplete")
    results = json.loads(result_path.read_text())
    if (results["locked_test_access"] or results["development_data_access"]
            or results["checkpoint_loaded"] or results["audit_receipt_sha256"] !=
            sha256_file(root / ".work/audit/s1-rq1-v1-audit-receipt.json")):
        raise ValueError("S1 result provenance or access flags are invalid")
    if receipt["configuration_sha256"] != results["configuration_sha256"]:
        raise ValueError("S1 run configuration differs from its audit receipt")
    if results["covariance_manifest_sha256"] != sha256_file(
            covariance_namespace(root, state["config"]) / "features/manifest.json"):
        raise ValueError("Covariance feature manifest changed after evaluation")

    features, targets, scans, _, cov_manifest = _feature_maps(root, worktree, state)
    train_set, dev_set, test_set = set(state["train"]), set(state["dev"]), set(state["test"])
    with np.load(prediction_path, allow_pickle=False) as saved:
        target_scans = {key.split("::", 1)[1] for key in saved.files if key.startswith("target::")}
        pred_scans = {key.split("::", 2)[2] for key in saved.files if key.startswith("prediction::")}
        if target_scans != train_set or pred_scans != train_set:
            raise ValueError("OOF prediction artifact contains missing or unauthorized scan rows")
        if target_scans & (dev_set | test_set):
            raise ValueError("Development or locked-test prediction rows are present")
        for scan in scans:
            target = saved[f"target::{scan}"]
            if not np.allclose(target, targets[scan], rtol=0, atol=2e-6):
                raise AssertionError("Saved target differs from verified release-direct training target")

        train_means = {}
        model_by_scan = {}
        for fold_index, (fit_scans, held_scans) in enumerate(state["folds"], start=1):
            fit_targets = np.concatenate([targets[s] for s in fit_scans], axis=0)
            train_mean = fit_targets.mean(axis=0)
            for scan in held_scans:
                train_means[scan] = train_mean
                model_by_scan[scan] = (fold_index, fit_scans)
        if set(train_means) != train_set:
            raise ValueError("Outer-fold train-mean references do not cover training scans")

        # Recompute every saved metric from independent NumPy calculations.
        metric_check_count = 0
        for method in METHODS:
            full_rows, common_rows = {}, {}
            shift_rows = {"minus30": {}, "plus30": {}}
            for scan in scans:
                full = saved[f"prediction::{method}::{scan}"].astype(np.float64)
                target = targets[scan]
                common_target = target[30:-30]
                full_rows[scan] = independent_scan_metrics(full, target, train_means[scan])
                common_rows[scan] = independent_scan_metrics(full[30:-30], common_target,
                                                              train_means[scan])
                shift_rows["minus30"][scan] = independent_scan_metrics(
                    saved[f"shift_minus30::{method}::{scan}"], common_target, train_means[scan])
                shift_rows["plus30"][scan] = independent_scan_metrics(
                    saved[f"shift_plus30::{method}::{scan}"], common_target, train_means[scan])
            _assert_metric_maps(results["metrics_full_scan"][method],
                                independent_aggregate(scans, full_rows), atol=1e-5)
            _assert_metric_maps(results["metrics_common_support"][method],
                                independent_aggregate(scans, common_rows), atol=1e-5)
            for offset in ("minus30", "plus30"):
                _assert_metric_maps(results["metrics_temporal_shifts"][offset][method],
                                    independent_aggregate(scans, shift_rows[offset]), atol=1e-5)
            metric_check_count += 4

        # Independent sklearn solver check for both prespecified primary arms.
        selected = results["outer_folds"]
        primary_methods = (
            "band_power_plus_covariance_ridge",
            "band_power_plus_covariance_plus_pretrained_CBraMod_ridge",
        )
        ridge_checks = 0
        config = state["config"]["independent_verification"]
        for fold_index, (fit_scans, held_scans) in enumerate(state["folds"], start=1):
            for method in primary_methods:
                selection = selected[fold_index - 1]["models"][method]
                alpha = selection["selected_alpha"]
                curve = selection["inner_validation_curve"]
                curve_best = min(curve, key=lambda row: (row["participant_macro_mse"], row["normalized_alpha"]))
                if curve_best["normalized_alpha"] != alpha:
                    raise AssertionError("Selected alpha does not minimize the saved inner calibration curve")
                fit_x = np.concatenate([features[method][s] for s in fit_scans], axis=0)
                fit_y = np.concatenate([targets[s] for s in fit_scans], axis=0)
                scaler = StandardScaler().fit(fit_x)
                estimator = Ridge(alpha=alpha * len(fit_y), solver="cholesky", fit_intercept=True)
                estimator.fit(scaler.transform(fit_x).astype(np.float64), fit_y)
                for scan in held_scans:
                    x = features[method][scan]
                    aligned = estimator.predict(scaler.transform(x).astype(np.float64))
                    observed = saved[f"prediction::{method}::{scan}"].astype(np.float64)
                    np.testing.assert_allclose(aligned, observed,
                                               rtol=config["prediction_rtol"],
                                               atol=config["prediction_atol"])
                    common = np.arange(30, len(x) - 30)
                    for shift, key in ((-30, "shift_minus30"), (30, "shift_plus30")):
                        shifted = estimator.predict(
                            scaler.transform(x[common + shift]).astype(np.float64))
                        observed_shift = saved[f"{key}::{method}::{scan}"].astype(np.float64)
                        np.testing.assert_allclose(shifted, observed_shift,
                                                   rtol=config["prediction_rtol"],
                                                   atol=config["prediction_atol"])
                    ridge_checks += 3

    if len(cov_manifest["records"]) != 15 or runtime["gpu_visible"]:
        raise ValueError("Covariance coverage or CPU-only runtime verification failed")
    result = {
        "status": "passed",
        "configuration_sha256": results["configuration_sha256"],
        "audit_receipt_sha256": sha256_file(root / ".work/audit/s1-rq1-v1-audit-receipt.json"),
        "oof_scan_count": len(scans),
        "model_count": len(METHODS),
        "independent_metric_aggregations_checked": metric_check_count,
        "sklearn_primary_ridge_prediction_checks": ridge_checks,
        "metric_method": "independent NumPy calculations over saved complete-scan predictions",
        "locked_test_access": False,
        "development_data_access": False,
        "checkpoint_loaded": False,
        "verified_utc_epoch": time.time(),
        "runtime": runtime,
        "s1_code_sha256": s1_code_hashes(worktree),
    }
    path = output / "independent-verification-private.json"
    path.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    os.chmod(path, 0o600)
    return result


def main():
    result = verify()
    print("Independent S1 verification passed: "
          f"{result['independent_metric_aggregations_checked']} aggregate metric checks, "
          f"{result['sklearn_primary_ridge_prediction_checks']} sklearn prediction checks.", flush=True)


if __name__ == "__main__":
    main()
