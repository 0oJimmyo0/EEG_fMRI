"""Independently recompute P0 metrics from saved full-scan predictions."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error, r2_score

from guard import require_scans, roles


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
        "target_variance": float(np.var(target)),
        "bias": float(np.mean(pred - target)),
        "edge_r": edge_r,
        "edge_mse": float(mean_squared_error(true_edges, pred_edges)),
        "constant_target_rois": int(np.sum(np.var(target, axis=0) <= 1e-12)),
        "constant_prediction_rois": int(np.sum(np.var(pred, axis=0) <= 1e-12)),
    }


def macro(rows, scans):
    keys = tuple(next(iter(rows.values())))
    per_scan = {key: float(np.mean([rows[s][key] for s in scans])) for key in keys}
    people = {}
    for scan in scans:
        person = scan.split("-", 1)[0]
        people.setdefault(person, []).append(rows[scan])
    per_person = {person: {key: float(np.mean([row[key] for row in values])) for key in keys}
                  for person, values in people.items()}
    per_participant = {key: float(np.mean([row[key] for row in per_person.values()])) for key in keys}
    return {"scan_average": per_scan, "participant_average": per_participant}, per_person


def main():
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
    labels = {person: f"participant_{i+1:02d}"
              for i, person in enumerate(sorted({s.split("-", 1)[0] for s in dev}))}
    checked, participant_rows = {}, {}
    max_diff = 0.
    for model, pred_by_scan in predictions.items():
        scans = {scan: independent_scan(pred_by_scan[scan], target_data[scan], train_mean) for scan in dev}
        aggregated, by_person = macro(scans, dev)
        checked[model] = aggregated
        participant_rows[model] = {labels[person]: values for person, values in by_person.items()}
        for level in ("scan_average", "participant_average"):
            for metric, value in aggregated[level].items():
                original = private["development"][model][level][metric]
                difference = abs(value - original)
                max_diff = max(max_diff, difference)
                if difference > 2e-9:
                    raise ValueError(f"Independent metric mismatch: {model}/{level}/{metric}: {difference}")
    # Add an anonymized participant-level table to the public aggregate results.
    public["participant_level"] = participant_rows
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
