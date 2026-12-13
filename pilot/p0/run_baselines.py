"""Fit P0 feature-space controls with participant-grouped CV, then score dev."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from scipy.linalg import eigh
from sklearn.preprocessing import StandardScaler

from guard import folds, participant, require_scans, roles
from metrics import aggregate, complete_scan
from feature_registry import resolve_cbramod_feature
from pilot.audit.p0_contract import require_f0_receipt


ROOT = Path(".work/runs/primary-cohort-p0")
# Preserve the original P0 inputs, seals and results; repaired runs use a new namespace.
OUTPUT = ROOT / "correction-v2"
PUBLIC_RESULTS = Path("pilot/p0/results/primary-cohort-corrected-v2.json")
SPLIT_PATH = Path(".work/runs/neurobolt-round2/split.json")
CONTEXT = Path(".work/runs/neurobolt-round2/context")
STAGE_D = Path(".work/runs/stage-d-v1/upstream")
CB_PREV = Path(".work/runs/unebolt-pilot/cbramod-upstream")
CB_RANDOM = Path(".work/runs/cbramod-pilot")
GRID = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, .1, 1., 10., 100., 1000.)
FEATURES = ("band_power_ridge", "frozen_labram_ridge", "frozen_cbramod_ridge", "random_cbramod_ridge")


def verify_seal():
    seal = json.loads((OUTPUT / "baseline-code-seal-v7.json").read_text())
    for filename, expected in seal["files_sha256"].items():
        if sha(filename) != expected:
            raise ValueError("Baseline code/configuration changed after verification")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_feature(scan, name, feature_verification):
    # Only read explicitly authorized source rows. Do not infer model identity from scan membership.
    manifest = json.loads((ROOT / "manifest.json").read_text())
    if scan not in manifest["caches"]:
        raise ValueError("Feature scan not in sealed manifest")
    source_sha = manifest["caches"][scan]["context_sha256"]
    context_path = CONTEXT / f"{scan}.npz"
    if sha(context_path) != source_sha:
        raise ValueError("Feature context checksum mismatch")
    if name in ("band_power_ridge", "frozen_labram_ridge"):
        path = STAGE_D / f"{scan}-pooled.npz"
        entry = json.loads((STAGE_D.parent / "upstream-extraction.json").read_text())["runs"][scan]
        if entry["source"] != source_sha or sha(path) != entry["pooled"]:
            raise ValueError("Spectral/LaBraM cache provenance mismatch")
        with np.load(path, allow_pickle=False) as z:
            raw = z["spectral"] if name == "band_power_ridge" else z["temporal"]
            feature = raw.transpose(0, 2, 1, 3).reshape(len(raw), -1) if name == "band_power_ridge" else raw
            frames, triggers = z["frames"], z["trigger_samples"]
        expected_shape = (567, 520) if name == "band_power_ridge" else (567, 800)
    elif name in ("frozen_cbramod_ridge", "random_cbramod_ridge"):
        pre = json.loads((CB_PREV.parent / "cbramod-upstream.json").read_text())["runs"]
        random_fit = json.loads((CB_RANDOM / "random-calibration.json").read_text())["runs"]
        random_dev = json.loads((CB_RANDOM / "random-development.json").read_text())["runs"]
        path, entry = resolve_cbramod_feature(
            scan, name, pre, random_fit, random_dev, feature_verification["new_records"],
            CB_PREV, CB_RANDOM, ROOT / "cbramod-missing-retry1",
        )
        if entry["source_context_sha256"] != source_sha or sha(path) != entry["sha256"]:
            raise ValueError("CBraMod cache provenance mismatch")
        with np.load(path, allow_pickle=False) as z:
            feature = z["features"]
            frames, triggers = z["frames"], z["triggers"]
        expected_shape = (567, 800)
    else:
        raise ValueError("Unknown feature model")
    with np.load(context_path, allow_pickle=False) as ctx:
        if not (np.array_equal(frames, ctx["frames"]) and np.array_equal(triggers, ctx["trigger_samples"])):
            raise ValueError("Feature rows do not align with authorized source context")
    if feature.shape != expected_shape or not np.isfinite(feature).all():
        raise ValueError(f"Invalid {name} feature shape or values")
    return feature.astype(np.float64, copy=False)

def load_target(scan, manifest, role, allowed):
    require_scans([scan], role, allowed)
    path = CONTEXT / f"{scan}.npz"
    if sha(path) != manifest["caches"][scan]["context_sha256"]:
        raise ValueError("Target source cache checksum mismatch")
    with np.load(path, allow_pickle=False) as z:
        y = z["bold"].astype(np.float64)
    if y.shape != (567, 64) or not np.isfinite(y).all():
        raise ValueError("Invalid release-direct target tensor")
    return y


def macro_mse(scans, scan_metrics):
    return aggregate(scans, scan_metrics)["participant_average"]["mse"]


def prediction_registry(model_names):
    return {name: {} for name in model_names}


class RidgePath:
    """Ridge paths with per-fold standardized EEG features and unscaled targets."""
    def __init__(self, x, y):
        self.scaler = StandardScaler().fit(x)
        self.x = self.scaler.transform(x).astype(np.float64, copy=False)
        self.ymean = y.mean(0)
        self.yc = y - self.ymean
        n = len(self.x)
        covariance = self.x.T @ self.x / n
        self.values, self.vectors = eigh(covariance, check_finite=False, driver="evd")
        self.values = np.maximum(self.values, 0.)
        self.response = self.vectors.T @ (self.x.T @ self.yc / n)

    def predict(self, x, alpha):
        standardized = self.scaler.transform(x).astype(np.float64, copy=False)
        coef = self.vectors @ (self.response / (self.values[:, None] + alpha))
        return standardized @ coef + self.ymean


def fold_scores(name, features, targets, train_scans, val_scans, fold_i):
    y = np.concatenate([targets[s] for s in train_scans])
    train_mean = y.mean(0)
    predictions = {}
    if name == "training_mean":
        for scan in val_scans:
            predictions[scan] = np.broadcast_to(train_mean, targets[scan].shape).copy()
        return {"fold": fold_i, "selected_alpha": None,
                "validation": aggregate(val_scans, {s: complete_scan(predictions[s], targets[s], train_mean) for s in val_scans}),
                "curve": []}, predictions

    x = np.concatenate([features[s] for s in train_scans])
    path = RidgePath(x, y)
    curve = []
    candidates = {}
    projected = {scan: features[scan] for scan in val_scans}
    for alpha in GRID:
        pred = {scan: path.predict(projected[scan], alpha) for scan in val_scans}
        scores = {scan: complete_scan(pred[scan], targets[scan], train_mean) for scan in val_scans}
        aggregate_scores = aggregate(val_scans, scores)
        candidates[alpha] = (aggregate_scores["participant_average"]["mse"], pred, scores, aggregate_scores)
        curve.append({"alpha": alpha,
                      "participant_macro_mse": aggregate_scores["participant_average"]["mse"],
                      "scan_macro_mse": aggregate_scores["scan_average"]["mse"]})
    selected = min(GRID, key=lambda alpha: (candidates[alpha][0], alpha))
    _, predictions, scores, aggregate_scores = candidates[selected]
    return {"fold": fold_i, "selected_alpha": selected, "validation": aggregate_scores,
            "curve": curve}, predictions


def main():
    start = time.monotonic()
    # Fail before opening manifests, signal caches, targets or predictions.
    require_f0_receipt()
    verify_seal()
    for path in (OUTPUT / "baseline-results-private.json", OUTPUT / "development-predictions-private.npz", PUBLIC_RESULTS):
        if path.exists():
            raise FileExistsError("Refusing to overwrite corrected P0 results")
    manifest = json.loads((ROOT / "manifest.json").read_text())
    feature_verification = json.loads((ROOT / "feature-verification.json").read_text())
    split = json.loads(SPLIT_PATH.read_text())
    allowed = roles(split)
    train_scans = require_scans(split["train"], "train", allowed)
    dev_scans = require_scans(split["dev"], "dev", allowed)
    folds_ = folds(split)
    targets = {scan: load_target(scan, manifest, "train", allowed) for scan in train_scans}
    feat_maps = {name: {scan: load_feature(scan, name, feature_verification)
                        for scan in train_scans} for name in FEATURES}
    fold_rows = {name: [] for name in ("training_mean", *FEATURES)}
    all_val_predictions = {name: {} for name in ("training_mean", *FEATURES)}
    for fold_i, (fit, val) in enumerate(folds_, 1):
        for name in ("training_mean", *FEATURES):
            feature_map = feat_maps.get(name, {})
            row, predictions = fold_scores(name, feature_map, targets, fit, val, fold_i)
            fold_rows[name].append(row)
            all_val_predictions[name].update(predictions)
            print(f"CV {name} fold={fold_i} alpha={row['selected_alpha']} val_mse={row['validation']['participant_average']['mse']:.6f}", flush=True)

    selected = {}
    for name, rows in fold_rows.items():
        if name == "training_mean":
            continue
        means = {alpha: float(np.mean([next(point["participant_macro_mse"] for point in row["curve"]
                                                if point["alpha"] == alpha) for row in rows]))
                 for alpha in GRID}
        selected[name] = min(GRID, key=lambda alpha: (means[alpha], alpha))
    # Mean calibration-fold MSE minimizer is frozen before any development target is loaded.
    full_y = np.concatenate([targets[s] for s in train_scans])
    full_mean = full_y.mean(0)
    final_predictions = prediction_registry(("training_mean", *FEATURES))
    final_predictions["training_mean"] = {s: np.broadcast_to(full_mean, (567, 64)).copy() for s in dev_scans}
    for name in FEATURES:
        x = np.concatenate([feat_maps[name][s] for s in train_scans])
        model = RidgePath(x, full_y)
        alpha = selected[name]
        # Delay this load until training and alpha selection are complete.
        for scan in dev_scans:
            final_predictions[name][scan] = model.predict(load_feature(scan, name, feature_verification), alpha)
    dev_targets = {scan: load_target(scan, manifest, "dev", allowed) for scan in dev_scans}
    # Record a calibration-only training mean validation baseline as well.
    final_scores, fold_output = {}, {}
    for name, predictions in final_predictions.items():
        scans = {scan: complete_scan(predictions[scan], dev_targets[scan], full_mean) for scan in dev_scans}
        final_scores[name] = aggregate(dev_scans, scans)
        fold_output[name] = fold_rows[name]

    private = {"config": json.loads(Path("pilot/p0/config.json").read_text()),
               "source_manifest_sha256": sha(ROOT / "manifest.json"),
               "feature_verification_sha256": sha(ROOT / "feature-verification.json"),
               "folds": fold_output, "selected_alpha_grouped_cv": selected,
               "development": final_scores,
               "participant_labels": {f"participant_{i+1:02d}": p for i, p in enumerate(sorted({participant(s) for s in dev_scans}))},
               "runtime_seconds_cpu_including_dev_evaluation": time.monotonic() - start,
               "training_windows": len(train_scans) * 567,
               "training_recording_minutes": len(train_scans) * 567 * 2.1 / 60,
               "training_participants": 12, "training_scans": 15, "development_scans": 6,
               "locked_test_read": False}
    private_path = OUTPUT / "baseline-results-private.json"
    private_path.write_text(json.dumps(private, sort_keys=True, indent=2) + "\n")
    os.chmod(private_path, 0o600)
    pred_path = OUTPUT / "development-predictions-private.npz"
    np.savez_compressed(pred_path, **{f"{name}::{scan}": pred for name, rows in final_predictions.items() for scan, pred in rows.items()})
    os.chmod(pred_path, 0o600)

    public_models = {}
    for name, result in final_scores.items():
        public_models[name] = {"development": {key: result[key] for key in ("scan_average", "participant_average")},
                               "folds": [{"selected_alpha": row["selected_alpha"],
                                          "validation_participant_mse": row["validation"]["participant_average"]["mse"],
                                          "validation_scan_mse": row["validation"]["scan_average"]["mse"]}
                                         for row in fold_rows[name]]}
    public = {"experiment": "ICME-P0-primary-cohort-baselines", "version": 2,
              "models": public_models,
              "validation": {"selection": "participant-macro complete-scan MSE; calibration only",
                             "ridge_alpha_rule": "alpha minimizing the mean participant-macro validation MSE across four grouped folds",
                             "selected_alpha": selected,
                             "fold_curves": {name: [{"fold": row["fold"], "selected_alpha": row["selected_alpha"],
                                                     "curve": row["curve"]} for row in rows]
                                             for name, rows in fold_rows.items()}},
              "resource": {"cpu_runtime_seconds": private["runtime_seconds_cpu_including_dev_evaluation"],
                           "a6000_gpu_hours": 0.0122, "test_access": False}}
    out = PUBLIC_RESULTS
    tmp = out.with_suffix(".partial")
    tmp.write_text(json.dumps(public, sort_keys=True, indent=2) + "\n")
    tmp.replace(out)
    print("Completed P0 full-cohort baseline evaluation.", flush=True)


if __name__ == "__main__":
    main()
