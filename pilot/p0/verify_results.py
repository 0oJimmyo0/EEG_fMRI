"""Independently recompute P0 metrics from saved full-scan predictions."""

import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error, r2_score

from guard import require_scans, roles
from pilot.audit.p0_contract import require_f0_receipt
from run_baselines import FEATURES, GRID, load_feature
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


ROOT = Path(".work/runs/primary-cohort-p0")
OUTPUT = ROOT / "correction-v2"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fc_matrix(value):
    x = np.asarray(value, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    norm = np.sqrt(np.sum(x * x, axis=0))
    den = np.outer(norm, norm)
    return np.divide(x.T @ x, den, out=np.zeros((x.shape[1], x.shape[1])), where=den > 1e-12)


def independent_scan(pred, target, train_mean):
    pred, target, train_mean = map(lambda x: np.asarray(x, dtype=np.float64), (pred, target, train_mean))
    corr = []
    for roi in range(64):
        if np.std(pred[:, roi]) <= 1e-12 or np.std(target[:, roi]) <= 1e-12:
            corr.append(0.)
        else:
            corr.append(float(pearsonr(pred[:, roi], target[:, roi]).statistic))
    evaluation_r2 = r2_score(target, pred, multioutput="raw_values", force_finite=True)
    train_sse = np.square(target - train_mean).sum(axis=0)
    model_sse = np.square(target - pred).sum(axis=0)
    train_r2 = 1. - np.divide(model_sse, train_sse, out=np.ones(64), where=train_sse > 1e-12)
    edge = np.triu_indices(64, 1)
    true_fc, pred_fc = fc_matrix(target), fc_matrix(pred)
    true_edges, pred_edges = true_fc[edge], pred_fc[edge]
    if np.std(true_edges) <= 1e-12 or np.std(pred_edges) <= 1e-12:
        edge_r = 0.
    else:
        edge_r = float(pearsonr(true_edges, pred_edges).statistic)
    return {
        "roi_r": float(np.mean(corr)),
        "r2_eval": float(np.mean(evaluation_r2)),
        "r2_train": float(np.mean(train_r2)),
        "mse": float(mean_squared_error(target.reshape(-1), pred.reshape(-1))),
        "rmse": float(np.sqrt(mean_squared_error(target.reshape(-1), pred.reshape(-1)))),
        "prediction_variance": float(np.var(pred)),
        "prediction_roi_temporal_variance": np.var(pred, axis=0).tolist(),
        "target_variance": float(np.var(target)),
        "bias": float(np.mean(pred - target)),
        "edge_r": edge_r,
        "edge_mse": float(mean_squared_error(true_edges, pred_edges)),
        "constant_target_rois": int(np.sum(np.var(target, axis=0) <= 1e-12)),
        "constant_prediction_rois": int(np.sum(np.var(pred, axis=0) <= 1e-12)),
    }


def matched_shift_scores(pred, target, offset):
    """Compare equal-length, non-wrapping windows at a fixed nonzero lag."""
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if offset == 0 or abs(offset) >= len(pred):
        raise ValueError("Timing control requires a nonzero within-scan offset")
    if offset > 0:
        x, y = pred[:-offset], target[offset:]
    else:
        x, y = pred[-offset:], target[:offset]
    if len(x) != len(y) or len(x) == 0:
        raise ValueError("Timing-control windows are not matched")
    per_roi = []
    for roi in range(64):
        if np.std(x[:, roi]) <= 1e-12 or np.std(y[:, roi]) <= 1e-12:
            per_roi.append(0.)
        else:
            per_roi.append(float(pearsonr(x[:, roi], y[:, roi]).statistic))
    return {"offset_frames": int(offset), "matched_frames": int(len(x)),
            "roi_r": float(np.mean(per_roi)), "mse": float(mean_squared_error(y.reshape(-1), x.reshape(-1)))}


def static_fc_reference(train_targets):
    matrices = [fc_matrix(value) for value in train_targets]
    if not matrices:
        raise ValueError("Static FC reference requires calibration scans")
    return np.mean(matrices, axis=0)


def static_fc_scores(pred, target, reference):
    edge = np.triu_indices(64, 1)
    ref_edges, pred_edges, target_edges = reference[edge], fc_matrix(pred)[edge], fc_matrix(target)[edge]
    return {"static_train_edge_mse": float(mean_squared_error(target_edges, ref_edges)),
            "static_train_edge_r": float(pearsonr(target_edges, ref_edges).statistic)
            if np.std(target_edges) > 1e-12 and np.std(ref_edges) > 1e-12 else 0.,
            "model_edge_mse": float(mean_squared_error(target_edges, pred_edges)),
            "model_edge_r": float(pearsonr(target_edges, pred_edges).statistic)
            if np.std(target_edges) > 1e-12 and np.std(pred_edges) > 1e-12 else 0.}


def sklearn_random_reference(split, targets, feature_verification, selected_alpha, dev):
    """Independent StandardScaler + sklearn Ridge replay for corrected random features."""
    train_scans = require_scans(split["train"], "train", roles(split))
    groups = sorted({scan.split("-", 1)[0] for scan in train_scans})
    folds = [(tuple(s for s in train_scans if s.split("-", 1)[0] != person),
              tuple(s for s in train_scans if s.split("-", 1)[0] == person)) for person in groups]
    features = {s: load_feature(s, "random_cbramod_ridge", feature_verification) for s in (*train_scans, *dev)}
    curve = {alpha: [] for alpha in GRID}
    for fit, val in folds:
        x = np.concatenate([features[s] for s in fit])
        y = np.concatenate([targets[s] for s in fit])
        scaler = StandardScaler().fit(x)
        xz = scaler.transform(x)
        for alpha in GRID:
            model = Ridge(alpha=alpha * len(x), solver="svd").fit(xz, y)
            scan_mse = {}
            for scan in val:
                pred = model.predict(scaler.transform(features[scan]))
                scan_mse[scan] = {"mse": float(np.mean((pred - targets[scan]) ** 2))}
            curve[alpha].append(participant_macro_mse(scan_mse, val))
    mean_curve = {alpha: float(np.mean(values)) for alpha, values in curve.items()}
    selected = min(GRID, key=lambda alpha: (mean_curve[alpha], alpha))
    if selected != selected_alpha:
        raise ValueError(f"Independent sklearn random ridge selected alpha {selected}, expected {selected_alpha}")
    x = np.concatenate([features[s] for s in train_scans])
    y = np.concatenate([targets[s] for s in train_scans])
    scaler = StandardScaler().fit(x)
    model = Ridge(alpha=selected * len(x), solver="svd").fit(scaler.transform(x), y)
    predictions = {s: model.predict(scaler.transform(features[s])) for s in dev}
    return {"selected_alpha": selected, "fold_alpha_mse": mean_curve, "predictions": predictions}


def macro(rows, scans):
    keys = tuple(key for key, value in next(iter(rows.values())).items()
                 if np.asarray(value).ndim == 0)
    per_scan = {key: float(np.mean([rows[s][key] for s in scans])) for key in keys}
    people = {}
    for scan in scans:
        person = scan.split("-", 1)[0]
        people.setdefault(person, []).append(rows[scan])
    per_person = {person: {key: float(np.mean([row[key] for row in values])) for key in keys}
                  for person, values in people.items()}
    per_participant = {key: float(np.mean([row[key] for row in per_person.values()])) for key in keys}
    return {"scan_average": per_scan, "participant_average": per_participant}, per_person


def participant_macro_mse(rows, scans):
    aggregate, _ = macro(rows, scans)
    return aggregate["participant_average"]["mse"]


def aggregate_control_rows(rows, scans, fields):
    """Aggregate complete-scan control metrics without exposing scan identifiers."""
    people = {}
    for scan in scans:
        people.setdefault(scan.split("-", 1)[0], []).append(rows[scan])
    scan_average = {field: float(np.mean([rows[s][field] for s in scans])) for field in fields}
    by_person = {person: {field: float(np.mean([row[field] for row in values])) for field in fields}
                 for person, values in people.items()}
    participant_average = {field: float(np.mean([row[field] for row in by_person.values()]))
                           for field in fields}
    return {"scan_average": scan_average, "participant_average": participant_average,
            "scan_count": len(scans), "participant_count": len(people)}


def main():
    require_f0_receipt()
    private = json.loads((OUTPUT / "baseline-results-private.json").read_text())
    result_path = Path("pilot/p0/results/primary-cohort-corrected-v2.json")
    public = json.loads(result_path.read_text())
    manifest = json.loads((ROOT / "manifest.json").read_text())
    split = json.loads(Path(".work/runs/neurobolt-round2/split.json").read_text())
    allowed = roles(split)
    dev = require_scans(split["dev"], "dev", allowed)
    train = require_scans(split["train"], "train", allowed)
    target_data = {}
    for scan in (*train, *dev):
        path = Path(".work/runs/neurobolt-round2/context") / f"{scan}.npz"
        if sha(path) != manifest["caches"][scan]["context_sha256"]:
            raise ValueError("Source target cache checksum mismatch")
        with np.load(path, allow_pickle=False) as archive:
            target_data[scan] = archive["bold"].astype(np.float64)
    train_mean = np.concatenate([target_data[s] for s in train]).mean(0)
    with np.load(OUTPUT / "development-predictions-private.npz", allow_pickle=False) as archive:
        expected_keys = {f"{model}::{scan}" for model in public["models"] for scan in dev}
        if set(archive.files) != expected_keys:
            raise ValueError("Saved prediction coverage mismatch")
        predictions = {model: {scan: archive[f"{model}::{scan}"].astype(np.float64) for scan in dev}
                       for model in public["models"]}
    feature_verification = json.loads((ROOT / "feature-verification.json").read_text())
    random_reference = sklearn_random_reference(split, target_data, feature_verification,
                                                private["selected_alpha_grouped_cv"]["random_cbramod_ridge"], dev)
    random_diff = max(float(np.max(np.abs(random_reference["predictions"][s]
                                         - predictions["random_cbramod_ridge"][s]))) for s in dev)
    if random_diff > 2e-7:
        raise ValueError(f"Independent scikit-learn random-ridge prediction mismatch: {random_diff}")
    labels = {person: f"participant_{i+1:02d}"
              for i, person in enumerate(sorted({s.split("-", 1)[0] for s in dev}))}
    checked, participant_rows = {}, {}
    roi_variances, timing, static_connectivity = {}, {}, {}
    train_fc = static_fc_reference([target_data[s] for s in train])
    max_diff = 0.
    for model, pred_by_scan in predictions.items():
        scans = {scan: independent_scan(pred_by_scan[scan], target_data[scan], train_mean) for scan in dev}
        aggregated, by_person = macro(scans, dev)
        checked[model] = aggregated
        participant_rows[model] = {labels[person]: values for person, values in by_person.items()}
        roi_variances[model] = {
            "scan_average": np.mean([scans[s]["prediction_roi_temporal_variance"] for s in dev], axis=0).tolist(),
            "participant_average": np.mean([
                np.mean([scans[s]["prediction_roi_temporal_variance"] for s in dev
                         if s.split("-", 1)[0] == person], axis=0)
                for person in sorted({s.split("-", 1)[0] for s in dev})], axis=0).tolist(),
        }
        timing[model] = {}
        for offset in (-120, 120):
            shift_rows = {scan: matched_shift_scores(pred_by_scan[scan], target_data[scan], offset)
                          for scan in dev}
            timing[model][str(offset)] = aggregate_control_rows(
                shift_rows, dev, ("roi_r", "mse", "matched_frames"))
        static_rows = {scan: static_fc_scores(pred_by_scan[scan], target_data[scan], train_fc)
                       for scan in dev}
        static_connectivity[model] = aggregate_control_rows(
            static_rows, dev, ("static_train_edge_mse", "static_train_edge_r", "model_edge_mse", "model_edge_r"))
        for level in ("scan_average", "participant_average"):
            for metric, value in aggregated[level].items():
                original = private["development"][model][level][metric]
                difference = abs(value - original)
                max_diff = max(max_diff, difference)
                if difference > 2e-9:
                    raise ValueError(f"Independent metric mismatch: {model}/{level}/{metric}: {difference}")
    # Add an anonymized participant-level table to the public aggregate results.
    public["participant_level"] = participant_rows
    public["per_roi_temporal_prediction_variance"] = roi_variances
    public["temporal_alignment_controls"] = {
        "design": "same predictions and samples; non-wrapping fixed +/-120-frame target offsets; equal windows per comparison",
        "offsets_frames": [-120, 120], "scan_results": timing, "locked_test_access": False,
    }
    public["static_training_connectivity_reference"] = {
        "design": "mean of scan-wise Pearson FC matrices from 15 calibration scans; compared on complete development scans",
        "scan_results": static_connectivity, "locked_test_access": False,
    }
    public["random_ridge_independent_reference"] = {
        "implementation": "scikit-learn StandardScaler + Ridge(solver=svd); alpha scaled by training sample count",
        "selected_alpha": random_reference["selected_alpha"],
        "max_abs_prediction_difference": random_diff, "locked_test_access": False,
    }
    public["independent_verification"] = {
        "implementation": "SciPy Pearson, sklearn R2/MSE, independent covariance FC calculation",
        "maximum_absolute_metric_difference": max_diff,
        "prediction_sha256": sha(OUTPUT / "development-predictions-private.npz"),
        "source_manifest_sha256": sha(ROOT / "manifest.json"),
        "locked_test_access": False,
    }
    temp = result_path.with_suffix(".partial")
    temp.write_text(json.dumps(public, sort_keys=True, indent=2) + "\n")
    temp.replace(result_path)
    private_path = OUTPUT / "independent-verification-private.json"
    private_path.write_text(json.dumps(checked, sort_keys=True, indent=2) + "\n")
    os.chmod(private_path, 0o600)
    print(f"Independent full-scan verification passed; maximum metric difference {max_diff:.3g}.")


if __name__ == "__main__":
    main()
