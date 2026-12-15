"""Run the preregistered nested participant-grouped S1 readout diagnostic."""

import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from s1_data import (
    find_project_root,
    load_and_verify_preflight,
    require_s1_receipt,
    require_train_scans,
    sha256_file,
    s1_code_hashes,
    covariance_namespace,
    evaluation_namespace,
    verify_runtime,
)


GRID = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0, 1000.0)
COMMON_START = 30
COMMON_STOP = -30
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20261214
TIME_BUDGET_SECONDS = 4 * 60 * 60
OUTPUT_BUDGET_BYTES = 2 * 1024**3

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


def _array_map(source, names):
    return {name: {scan: source[name][scan] for scan in source[name]} for name in names}


def _macro_mse(scans, per_scan):
    people = {}
    for scan in scans:
        person = scan.split("-", 1)[0]
        people.setdefault(person, []).append(per_scan[scan]["mse"])
    return float(np.mean([np.mean(values) for values in people.values()]))


def _participant_scores(scans, predictions, targets, train_mean):
    full, common = {}, {}
    for scan in scans:
        pred, target = predictions[scan], targets[scan]
        if pred.shape != target.shape:
            raise ValueError("Full-scan predictions do not align with targets")
        full[scan] = complete_scan(pred, target, train_mean)
        common[scan] = complete_scan(pred[30:-30], target[30:-30], train_mean)
    return aggregate(scans, full), aggregate(scans, common)


def _select_alpha(feature_map, targets, fit_scans, groups_by_scan, RidgePath, complete_scan, aggregate):
    from sklearn.model_selection import GroupKFold

    scans = tuple(fit_scans)
    groups = np.asarray([groups_by_scan[scan] for scan in scans])
    if len(set(groups)) != 9:
        raise ValueError("Each outer fit partition must contain nine participants")
    candidate_predictions = {alpha: {} for alpha in GRID}
    candidate_train_means = {alpha: {} for alpha in GRID}
    splitter = GroupKFold(n_splits=3, shuffle=False)
    split_count = 0
    inner_held_people = []
    for inner_fit_idx, inner_val_idx in splitter.split(np.arange(len(scans)), groups=groups):
        inner_fit = tuple(scans[i] for i in inner_fit_idx)
        inner_val = tuple(scans[i] for i in inner_val_idx)
        fit_people = {groups_by_scan[s] for s in inner_fit}
        val_people = {groups_by_scan[s] for s in inner_val}
        if len(val_people) != 3 or fit_people & val_people:
            raise ValueError("Invalid participant grouping in inner selection")
        inner_held_people.extend(val_people)
        x = np.concatenate([feature_map[s] for s in inner_fit], axis=0)
        y = np.concatenate([targets[s] for s in inner_fit], axis=0)
        inner_train_mean = y.mean(axis=0)
        readout = RidgePath(x, y)
        for alpha in GRID:
            for scan in inner_val:
                candidate_predictions[alpha][scan] = readout.predict(feature_map[scan], alpha)
                candidate_train_means[alpha][scan] = inner_train_mean
        split_count += 1
    if split_count != 3 or len(inner_held_people) != 9 or len(set(inner_held_people)) != 9:
        raise ValueError("Inner grouped validation must hold each outer-fit participant once")

    curve = []
    means = {}
    for alpha in GRID:
        rows = {
            scan: complete_scan(candidate_predictions[alpha][scan], targets[scan],
                                candidate_train_means[alpha][scan])
            for scan in scans
        }
        means[alpha] = _macro_mse(scans, rows)
        curve.append({"normalized_alpha": alpha, "participant_macro_mse": means[alpha]})
    selected = min(GRID, key=lambda alpha: (means[alpha], alpha))
    if set(candidate_predictions[selected]) != set(scans):
        raise ValueError("Inner OOF predictions do not cover all outer-fit scans")
    return selected, curve


def _feature_maps(root, worktree, state):
    sys.path[:0] = [str(root / "pilot/p0"), str(root / "pilot"),
                    str(root / "pilot/stage_c"), str(root / "pilot/stage_d"),
                    str(root / "pilot/icme")]
    from run_baselines import load_feature, load_target
    from guard import roles, require_scans

    allowed = roles(state["split"])
    scans = require_train_scans(state["train"], state["train"], state["dev"], state["test"])
    require_scans(scans, "train", allowed)
    base_names = (
        "band_power_ridge", "frozen_labram_ridge", "frozen_cbramod_ridge",
        "random_cbramod_ridge",
    )
    features = {name: {} for name in base_names}
    for scan in scans:
        require_train_scans((scan,), state["train"], state["dev"], state["test"])
        for name in base_names:
            value = load_feature(scan, name, state["verification"]).astype(np.float32, copy=False)
            if value.shape[0] != 567 or not np.isfinite(value).all():
                raise ValueError("P0 training feature shape or finiteness check failed")
            features[name][scan] = value
    target_manifest = state["manifest"]
    targets = {}
    for scan in scans:
        require_train_scans((scan,), state["train"], state["dev"], state["test"])
        targets[scan] = load_target(scan, target_manifest, "train", allowed).astype(np.float64)

    cov_dir = covariance_namespace(root, state["config"]) / "features"
    cov_manifest_path = cov_dir / "manifest.json"
    cov_manifest = json.loads(cov_manifest_path.read_text())
    expected_config_hash = sha256_file(worktree / "pilot/icml_privileged/S1_CONFIG_V1.json")
    if (cov_manifest["status"] != "passed" or cov_manifest["mode"] != "full"
            or cov_manifest["configuration_sha256"] != expected_config_hash
            or cov_manifest["locked_test_access"] or cov_manifest["development_data_access"]
            or set(cov_manifest["records"]) != set(scans)
            or cov_manifest["window_count"] != 8505
            or cov_manifest["code_sha256"] != s1_code_hashes(worktree)):
        raise ValueError("Covariance cache manifest is not a complete authorized S1 run")
    covariance = {}
    for scan in scans:
        require_train_scans((scan,), state["train"], state["dev"], state["test"])
        entry = cov_manifest["records"][scan]
        path = cov_dir / f"{scan}.npz"
        if (sha256_file(path) != entry["feature_sha256"]
                or entry["context_sha256"] != target_manifest["caches"][scan]["context_sha256"]):
            raise ValueError("Covariance feature provenance mismatch")
        with np.load(path, allow_pickle=False) as z:
            context_path = root / ".work/runs/neurobolt-round2/context" / f"{scan}.npz"
            if sha256_file(context_path) != entry["context_sha256"]:
                raise ValueError("Covariance source context changed")
            with np.load(context_path, allow_pickle=False) as context:
                if (not np.array_equal(z["frames"], context["frames"])
                        or not np.array_equal(z["triggers"], context["trigger_samples"])):
                    raise ValueError("Covariance frame/trigger ordering mismatch")
            value = z["features"].astype(np.float32, copy=False)
            if value.shape != (567, 1404) or not np.isfinite(value).all():
                raise ValueError("Covariance feature array has invalid shape or values")
            covariance[scan] = value.copy()
    features["covariance_ridge"] = covariance

    feature_map = {
        "band_power_ridge": features["band_power_ridge"],
        "covariance_ridge": features["covariance_ridge"],
        "band_power_plus_covariance_ridge": {},
        "frozen_pretrained_CBraMod_ridge": features["frozen_cbramod_ridge"],
        "frozen_random_CBraMod_ridge": features["random_cbramod_ridge"],
        "frozen_pretrained_LaBraM_ridge": features["frozen_labram_ridge"],
        "band_power_plus_covariance_plus_pretrained_CBraMod_ridge": {},
        "band_power_plus_covariance_plus_random_CBraMod_ridge": {},
        "band_power_plus_covariance_plus_pretrained_LaBraM_ridge": {},
    }
    for scan in scans:
        conventional = np.concatenate([
            features["band_power_ridge"][scan], features["covariance_ridge"][scan]
        ], axis=1)
        feature_map["band_power_plus_covariance_ridge"][scan] = conventional
        feature_map["band_power_plus_covariance_plus_pretrained_CBraMod_ridge"][scan] = np.concatenate(
            [conventional, features["frozen_cbramod_ridge"][scan]], axis=1)
        feature_map["band_power_plus_covariance_plus_random_CBraMod_ridge"][scan] = np.concatenate(
            [conventional, features["random_cbramod_ridge"][scan]], axis=1)
        feature_map["band_power_plus_covariance_plus_pretrained_LaBraM_ridge"][scan] = np.concatenate(
            [conventional, features["frozen_labram_ridge"][scan]], axis=1)
    dims = {name: next(iter(rows.values())).shape[1] for name, rows in feature_map.items()}
    expected_dims = {
        "band_power_ridge": 520,
        "covariance_ridge": 1404,
        "band_power_plus_covariance_ridge": 1924,
        "frozen_pretrained_CBraMod_ridge": 800,
        "frozen_random_CBraMod_ridge": 800,
        "frozen_pretrained_LaBraM_ridge": 800,
        "band_power_plus_covariance_plus_pretrained_CBraMod_ridge": 2724,
        "band_power_plus_covariance_plus_random_CBraMod_ridge": 2724,
        "band_power_plus_covariance_plus_pretrained_LaBraM_ridge": 2724,
    }
    if dims != expected_dims:
        raise ValueError("Unexpected S1 feature dimensions")
    return feature_map, targets, scans, dims, cov_manifest


def _prediction_shift(features, readout, alpha, shift):
    length = len(features)
    common = np.arange(COMMON_START, length - COMMON_START)
    indices = common + shift
    if np.min(indices) < 0 or np.max(indices) >= length:
        raise ValueError("Shifted evaluation crossed scan boundaries")
    return readout.predict(features[indices], alpha)


def _bootstrap_difference(left, right, participants, seed=BOOTSTRAP_SEED):
    difference = np.asarray([left[p] - right[p] for p in participants], dtype=np.float64)
    rng = np.random.default_rng(seed)
    indexes = rng.integers(0, len(difference), size=(BOOTSTRAP_REPLICATES, len(difference)))
    draws = difference[indexes].mean(axis=1)
    return {
        "mean_paired_difference": float(difference.mean()),
        "percentile_95_ci": [float(x) for x in np.quantile(draws, [0.025, 0.975])],
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "seed": seed,
    }


def run():
    worktree = Path(__file__).resolve().parents[2]
    root = find_project_root()
    require_s1_receipt(worktree, root)
    state = load_and_verify_preflight(worktree, root, verify_source_hashes=True)
    runtime = verify_runtime(root)
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=runtime["slurm_cpus_per_task"])

    sys.path[:0] = [str(root / "pilot/p0"), str(root / "pilot")]
    from run_baselines import RidgePath
    from metrics import complete_scan, aggregate

    features, targets, scans, dims, cov_manifest = _feature_maps(root, worktree, state)
    output = evaluation_namespace(root, state["config"])
    if output.exists():
        raise FileExistsError("Refusing to overwrite prior S1 evaluation artifacts")
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    run_started = time.monotonic()
    # The covariance smoke manifest records the same job-wide monotonic start.
    smoke = json.loads((covariance_namespace(root, state["config"]) / "smoke/manifest.json").read_text())
    job_started = smoke["started_monotonic"]
    groups = {scan: scan.split("-", 1)[0] for scan in scans}
    outer_rows = {method: [] for method in METHODS}
    full_oof = {method: {} for method in METHODS}
    shift_oof = {"minus30": {method: {} for method in METHODS},
                 "plus30": {method: {} for method in METHODS}}
    fold_summary = []
    train_mean_by_scan = {}

    for fold_index, (outer_fit, outer_held) in enumerate(state["folds"], start=1):
        require_train_scans(outer_fit, state["train"], state["dev"], state["test"])
        require_train_scans(outer_held, state["train"], state["dev"], state["test"])
        train_y = np.concatenate([targets[scan] for scan in outer_fit], axis=0)
        train_mean = train_y.mean(axis=0)
        for scan in outer_held:
            if scan in train_mean_by_scan:
                raise ValueError("A scan appears in more than one outer held-out fold")
            train_mean_by_scan[scan] = train_mean.copy()
        fold_row = {"fold": fold_index, "fit_scans": len(outer_fit),
                    "fit_participants": len({groups[s] for s in outer_fit}),
                    "held_scans": len(outer_held),
                    "held_participants": len({groups[s] for s in outer_held}),
                    "models": {}}
        for method in METHODS:
            if method == "training_mean":
                predictions = {scan: np.broadcast_to(train_mean, targets[scan].shape).copy()
                               for scan in outer_held}
                selected_alpha = None
                curve = []
                readout = None
            else:
                feature_map = features[method]
                selected_alpha, curve = _select_alpha(
                    feature_map, targets, outer_fit, groups, RidgePath,
                    complete_scan, aggregate)
                fit_x = np.concatenate([feature_map[scan] for scan in outer_fit], axis=0)
                readout = RidgePath(fit_x, train_y)
                predictions = {scan: readout.predict(feature_map[scan], selected_alpha)
                               for scan in outer_held}
            per_scan = {scan: complete_scan(predictions[scan], targets[scan], train_mean)
                        for scan in outer_held}
            summary = aggregate(outer_held, per_scan)
            outer_rows[method].append({"fold": fold_index, "selected_alpha": selected_alpha,
                                       "inner_curve": curve, "held_out": summary})
            full_oof[method].update(predictions)
            for scan in outer_held:
                if method == "training_mean":
                    shift_oof["minus30"][method][scan] = predictions[scan][30:-30].copy()
                    shift_oof["plus30"][method][scan] = predictions[scan][30:-30].copy()
                else:
                    shift_oof["minus30"][method][scan] = _prediction_shift(
                        features[method][scan], readout, selected_alpha, -30)
                    shift_oof["plus30"][method][scan] = _prediction_shift(
                        features[method][scan], readout, selected_alpha, 30)
            fold_row["models"][method] = {
                "selected_alpha": selected_alpha,
                "inner_validation_curve": curve,
                "participant_macro_held_out_mse": summary["participant_average"]["mse"],
            }
            if time.monotonic() - job_started > TIME_BUDGET_SECONDS:
                raise TimeoutError("S1 exceeded the four-hour wall-clock budget")
        fold_summary.append(fold_row)
        print(f"S1 nested CV: completed outer participant fold {fold_index}/4", flush=True)

    if any(set(full_oof[name]) != set(scans) for name in METHODS):
        raise ValueError("Outer OOF predictions do not cover exactly the training scans")
    full_metrics, common_metrics, shift_metrics = {}, {}, {"minus30": {}, "plus30": {}}
    for method in METHODS:
        full_rows = {scan: complete_scan(full_oof[method][scan], targets[scan], train_mean_by_scan[scan])
                     for scan in scans}
        common_rows = {scan: complete_scan(full_oof[method][scan][30:-30], targets[scan][30:-30],
                                           train_mean_by_scan[scan]) for scan in scans}
        full_metrics[method] = aggregate(scans, full_rows)
        common_metrics[method] = aggregate(scans, common_rows)
        for offset in ("minus30", "plus30"):
            rows = {scan: complete_scan(shift_oof[offset][method][scan], targets[scan][30:-30],
                                        train_mean_by_scan[scan]) for scan in scans}
            shift_metrics[offset][method] = aggregate(scans, rows)

    primary = "band_power_plus_covariance_ridge"
    augmented = "band_power_plus_covariance_plus_pretrained_CBraMod_ridge"
    participant_mse = {
        method: {person: row["mse"] for person, row in full_metrics[method]["per_participant"].items()}
        for method in METHODS
    }
    common_participant_mse = {
        method: {person: row["mse"] for person, row in common_metrics[method]["per_participant"].items()}
        for method in METHODS
    }
    shift_participant_mse = {
        offset: {method: {person: row["mse"] for person, row in
                          shift_metrics[offset][method]["per_participant"].items()}
                 for method in METHODS}
        for offset in ("minus30", "plus30")
    }
    participants = sorted(participant_mse[primary])
    paired = {}
    for method in METHODS:
        if method == primary:
            continue
        wins = sum(participant_mse[method][p] < participant_mse[primary][p] for p in participants)
        paired[method] = {
            "participant_wins_vs_band_power_plus_covariance": int(wins),
            "participant_macro_mse_difference_bootstrap": _bootstrap_difference(
                participant_mse[method], participant_mse[primary], participants),
        }
    for offset in ("minus30", "plus30"):
        paired[f"{augmented}_aligned_vs_{offset}"] = {
            "participant_wins_aligned_vs_shift": int(sum(
                common_participant_mse[augmented][p] < shift_participant_mse[offset][augmented][p]
                for p in participants)),
            "participant_macro_mse_difference_bootstrap": _bootstrap_difference(
                common_participant_mse[augmented], shift_participant_mse[offset][augmented], participants),
        }
    relative_reduction = (
        full_metrics[primary]["participant_average"]["mse"]
        - full_metrics[augmented]["participant_average"]["mse"]
    ) / full_metrics[primary]["participant_average"]["mse"]
    screening = {
        "primary_relative_mse_reduction": float(relative_reduction),
        "primary_participant_wins": paired[augmented]["participant_wins_vs_band_power_plus_covariance"],
        "primary_practical_screen_pass": bool(
            relative_reduction >= 0.02
            and paired[augmented]["participant_wins_vs_band_power_plus_covariance"] >= 9
            and all(common_metrics[augmented]["participant_average"]["mse"]
                    < shift_metrics[offset][augmented]["participant_average"]["mse"]
                    for offset in ("minus30", "plus30"))
        ),
        "variance_collapse": "Reported descriptively from prediction and target temporal variance; no post-hoc threshold applied.",
        "criteria_are_significance_tests": False,
    }

    private = {
        "configuration_sha256": sha256_file(worktree / "pilot/icml_privileged/S1_CONFIG_V1.json"),
        "audit_receipt_sha256": sha256_file(root / ".work/audit/s1-rq1-v1-audit-receipt.json"),
        "covariance_manifest_sha256": sha256_file(
            covariance_namespace(root, state["config"]) / "features/manifest.json"),
        "feature_dimensions": dims,
        "outer_folds": fold_summary,
        "metrics_full_scan": full_metrics,
        "metrics_common_support": common_metrics,
        "metrics_temporal_shifts": shift_metrics,
        "paired_participant_comparisons": paired,
        "screening": screening,
        "training_participant_labels": participants,
        "training_scans": list(scans),
        "runtime_seconds": time.monotonic() - run_started,
        "aggregate_job_elapsed_seconds": time.monotonic() - job_started,
        "cpu_cores": runtime["slurm_cpus_per_task"],
        "gpu_hours": 0,
        "locked_test_access": False,
        "development_data_access": False,
        "checkpoint_loaded": False,
    }
    private_path = output / "results-private.json"
    private_path.write_text(json.dumps(private, sort_keys=True, indent=2) + "\n")
    os.chmod(private_path, 0o600)
    predictions = {}
    for method in METHODS:
        for scan in scans:
            predictions[f"prediction::{method}::{scan}"] = full_oof[method][scan].astype(np.float32)
            predictions[f"target::{scan}"] = targets[scan].astype(np.float32)
            predictions[f"shift_minus30::{method}::{scan}"] = shift_oof["minus30"][method][scan].astype(np.float32)
            predictions[f"shift_plus30::{method}::{scan}"] = shift_oof["plus30"][method][scan].astype(np.float32)
    prediction_path = output / "oof-predictions-private.npz"
    np.savez_compressed(prediction_path, **predictions)
    os.chmod(prediction_path, 0o600)
    output_bytes = sum(p.stat().st_size for p in output.parent.rglob("*") if p.is_file())
    if output_bytes > OUTPUT_BUDGET_BYTES:
        raise RuntimeError("S1 output and covariance cache exceed the approved 2-GiB budget")
    return private


def main():
    result = run()
    print("S1 nested grouped evaluation completed; primary relative MSE reduction="
          f"{result['screening']['primary_relative_mse_reduction']:.4f}; "
          f"participant wins={result['screening']['primary_participant_wins']}/12", flush=True)


if __name__ == "__main__":
    main()
