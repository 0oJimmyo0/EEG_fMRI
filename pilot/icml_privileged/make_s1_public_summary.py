"""Export sanitized S1 aggregates without participant or scan identifiers."""

import hashlib
import json
from pathlib import Path
import re

import numpy as np


METHODS = (
    "training_mean",
    "band_power_ridge",
    "covariance_ridge",
    "band_power_plus_covariance_ridge",
    "frozen_pretrained_CBraMod_ridge",
    "frozen_random_CBraMod_ridge",
    "frozen_pretrained_LaBraM_ridge",
    "band_power_plus_covariance_plus_pretrained_CBraMod_ridge",
    "band_power_plus_covariance_plus_random_CBraMod_ridge",
    "band_power_plus_covariance_plus_pretrained_LaBraM_ridge",
)
METRIC_KEYS = (
    "mse", "rmse", "roi_r", "r2_eval", "r2_train", "prediction_variance",
    "target_variance", "bias", "edge_r", "edge_mse",
    "constant_target_rois", "constant_prediction_rois",
)
PRIMARY = "band_power_plus_covariance_ridge"
AUGMENTED = "band_power_plus_covariance_plus_pretrained_CBraMod_ridge"


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _metric_views(results, key):
    return {
        method: {
            aggregation: {metric: float(value) for metric, value in
                          results[key][method][aggregation].items()}
            for aggregation in ("scan_average", "participant_average")
        }
        for method in METHODS
    }


def _paired_delta(left, right, seed=20261214, replicates=10_000):
    people = sorted(set(left) & set(right))
    if len(people) != 12:
        raise ValueError("Public S1 paired summaries require all 12 held-out training participants")
    delta = np.asarray([left[p] - right[p] for p in people], dtype=np.float64)
    rng = np.random.default_rng(seed)
    indexes = rng.integers(0, len(delta), size=(replicates, len(delta)))
    bootstrap = delta[indexes].mean(axis=1)
    return {
        "participant_count": len(people),
        "difference_definition": "left participant MSE minus right participant MSE; negative favors left",
        "mean_difference": float(delta.mean()),
        "median_difference": float(np.median(delta)),
        "standard_deviation": float(delta.std(ddof=1)),
        "quartiles": [float(x) for x in np.quantile(delta, [0.25, 0.75])],
        "range": [float(delta.min()), float(delta.max())],
        "participants_favoring_left": int(np.sum(delta < 0)),
        "bootstrap_95_percentile_interval": [
            float(x) for x in np.quantile(bootstrap, [0.025, 0.975])
        ],
        "bootstrap_replicates": replicates,
        "bootstrap_seed": seed,
    }


def _execution_is_zero_gpu(execution):
    return execution.get("resources", {}).get("gpu_hours") == 0


def build_summary(results, verification, execution):
    if (verification.get("status") != "passed"
            or results.get("locked_test_access")
            or results.get("development_data_access")
            or results.get("checkpoint_loaded")
            or not _execution_is_zero_gpu(execution)):
        raise ValueError("S1 public result is not fully verified or exceeds authorized scope")
    if set(results["metrics_full_scan"]) != set(METHODS):
        raise ValueError("S1 public result has incomplete model coverage")
    if (results["configuration_sha256"] != verification["configuration_sha256"]
            or results["covariance_manifest_sha256"] != execution["covariance_manifest_sha256"]
            or results["audit_receipt_sha256"] != execution["audit_receipt_sha256"]
            or verification["audit_receipt_sha256"] != execution["audit_receipt_sha256"]):
        raise ValueError("S1 configuration or covariance provenance hashes differ")

    full = _metric_views(results, "metrics_full_scan")
    common = _metric_views(results, "metrics_common_support")
    shifts = {
        offset: _metric_views({"metrics_full_scan": values}, "metrics_full_scan")
        for offset, values in results["metrics_temporal_shifts"].items()
    }

    participant_mse = {
        method: results["metrics_full_scan"][method]["per_participant"]
        for method in METHODS
    }
    paired = {
        "primary_augmented_minus_band_covariance": _paired_delta(
            {p: participant_mse[AUGMENTED][p]["mse"] for p in participant_mse[AUGMENTED]},
            {p: participant_mse[PRIMARY][p]["mse"] for p in participant_mse[PRIMARY]}),
        "pretrained_cbramod_fusion_minus_band_power": _paired_delta(
            {p: participant_mse[AUGMENTED][p]["mse"] for p in participant_mse[AUGMENTED]},
            {p: participant_mse["band_power_ridge"][p]["mse"]
             for p in participant_mse["band_power_ridge"]}),
        "band_covariance_minus_band_power": _paired_delta(
            {p: participant_mse[PRIMARY][p]["mse"] for p in participant_mse[PRIMARY]},
            {p: participant_mse["band_power_ridge"][p]["mse"]
             for p in participant_mse["band_power_ridge"]}),
    }
    for offset in ("minus30", "plus30"):
        shifted = results["metrics_temporal_shifts"][offset][AUGMENTED]["per_participant"]
        paired[f"aligned_augmented_minus_{offset}"] = _paired_delta(
            {p: results["metrics_common_support"][AUGMENTED]["per_participant"][p]["mse"]
             for p in shifted},
            {p: shifted[p]["mse"] for p in shifted})

    fold_rows = []
    for fold in results["outer_folds"]:
        model_rows = {}
        for method in METHODS:
            model = fold["models"][method]
            model_rows[method] = {
                "selected_normalized_alpha": model["selected_alpha"],
                "inner_validation_curve": model["inner_validation_curve"],
                "outer_held_participant_macro_mse": model["participant_macro_held_out_mse"],
            }
        fold_rows.append({
            "fold": fold["fold"],
            "fit_participants": fold["fit_participants"],
            "held_out_participants": fold["held_participants"],
            "fit_scans": fold["fit_scans"],
            "held_out_scans": fold["held_scans"],
            "models": model_rows,
        })

    primary_difference = paired["primary_augmented_minus_band_covariance"]
    saved = results["paired_participant_comparisons"][AUGMENTED]
    saved_bootstrap = saved["participant_macro_mse_difference_bootstrap"]
    if (not np.isclose(primary_difference["mean_difference"],
                       saved_bootstrap["mean_paired_difference"], rtol=0, atol=1e-12)
            or primary_difference["participants_favoring_left"]
            != saved["participant_wins_vs_band_power_plus_covariance"]
            or not np.allclose(primary_difference["bootstrap_95_percentile_interval"],
                               saved_bootstrap["percentile_95_ci"], rtol=0, atol=1e-12)):
        raise ValueError("Sanitized primary paired summary differs from the sealed run result")

    output = {
        "schema_version": "1.0.0",
        "stage": "S1_RQ1",
        "technical_status": "verified",
        "scientific_status": "partial_temporal_signal_no_practical_increment_over_prespecified_feature_fusion",
        "interpretation_boundary": results.get("interpretation_boundary",
            "Predictability diagnostic only; not EEG-only downstream transfer or neural specificity."),
        "provenance": {
            "configuration_sha256": results["configuration_sha256"],
            "audit_receipt_sha256": execution["audit_receipt_sha256"],
            "covariance_manifest_sha256": results["covariance_manifest_sha256"],
            "private_results_sha256": execution["private_results_sha256"],
            "independent_verification_sha256": execution["independent_verification_sha256"],
            "code_sha256": verification["s1_code_sha256"],
        },
        "cohort": {
            "dataset_revision": "dcec0d2c7fb2e8902b54f5b0245e847667937ea4",
            "authorized_role": "training_only",
            "participants": 12,
            "scans": 15,
            "aligned_windows": 8505,
            "target": "release_direct_DiFuMo64",
            "development_or_locked_test_arrays_accessed": False,
        },
        "verification": {
            "synthetic_tests_passed": execution["synthetic_tests_passed"],
            "independent_aggregate_metric_checks": verification["independent_metric_aggregations_checked"],
            "independent_sklearn_prediction_checks": verification["sklearn_primary_ridge_prediction_checks"],
            "all_outer_oof_scans": verification["oof_scan_count"],
            "model_count": verification["model_count"],
            "zero_gpu_hours": True,
        },
        "execution": execution["resources"],
        "feature_dimensions": results["feature_dimensions"],
        "metrics_full_scan": full,
        "metrics_common_support_t30_to_T_minus_31": common,
        "metrics_temporal_shifts": shifts,
        "participant_paired_differences_without_identifiers": paired,
        "outer_fold_selection": fold_rows,
        "screening": results["screening"],
    }
    _reject_identifiers(output)
    return output


def _reject_identifiers(value):
    if isinstance(value, dict):
        for key, item in value.items():
            _reject_identifiers(key)
            _reject_identifiers(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _reject_identifiers(item)
    elif isinstance(value, str) and re.search(r"\bsub\d{2}-scan\d{2}\b", value):
        raise ValueError("Public S1 summary must not include scan identifiers")


def main():
    project = Path(__file__).resolve().parents[2]
    root = project.parent.parent
    run = root / ".work/runs/s1-rq1-v1/evaluation-v2"
    cov = root / ".work/runs/s1-rq1-v1/covariance-v1-repair5"
    private = json.loads((run / "results-private.json").read_text())
    verified = json.loads((run / "independent-verification-private.json").read_text())
    receipt_path = root / ".work/audit/s1-rq1-v1-audit-receipt.json"
    cov_manifest = cov / "features/manifest.json"
    execution = {
        "audit_receipt_sha256": sha256_file(receipt_path),
        "covariance_manifest_sha256": sha256_file(cov_manifest),
        "private_results_sha256": sha256_file(run / "results-private.json"),
        "independent_verification_sha256": sha256_file(
            run / "independent-verification-private.json"),
        "synthetic_tests_passed": 28,
        "resources": {
            "slurm_cpus_per_task": 8,
            "final_job_elapsed_seconds": 514,
            "aggregate_slurm_allocated_seconds_including_repairs": 1579,
            "aggregate_slurm_allocated_wall_time": "00:26:19",
            "peak_rss_bytes": 2926820 * 1024,
            "private_s1_output_bytes_including_preserved_attempts": 254763851,
            "approved_output_limit_bytes": 2 * 1024**3,
            "gpu_hours": 0,
        },
    }
    result = build_summary(private, verified, execution)
    out = project / "pilot/icml_privileged/S1_RESULTS_SUMMARY.json"
    out.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(f"Wrote sanitized S1 aggregate summary: {out}")


if __name__ == "__main__":
    main()
