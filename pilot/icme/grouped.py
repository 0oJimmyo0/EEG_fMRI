"""Fit ridge with hyperparameters selected by calibration participants alone."""
import argparse
import json

import numpy as np

from c0 import GRID, draws, save
from config import LAGS, MODES, OBJECTIVES, RUN, SHIFTS
from evaluate import group
from extract import TR, digest
from readouts import Session, fit_path, metrics, reduce_features


def inner_folds(fit):
    participants = sorted(set(map(group, fit)))
    if len(participants) != 4 or len(set(fit)) != len(fit):
        raise ValueError("Expected four distinct calibration participants")
    for participant in participants:
        yield ([s for s in fit if group(s) != participant],
               [s for s in fit if group(s) == participant])


def masks(lag):
    if not lag:
        raise ValueError("Control lag must be nonzero")
    return ((slice(None, lag), slice(-lag, None)) if lag < 0 else
            (slice(lag, None), slice(None, -lag)))


def fold_features(features, train, evaluate, pca):
    used = {scan: features[scan] for scan in (*train, *evaluate)}
    return reduce_features(used, train, "pca", pca) if pca else used


def select(features, targets, fit, weights=(1.,), pca=None):
    scores = np.zeros((len(weights), len(GRID), len(OBJECTIVES)))
    for train, validate in inner_folds(fit):
        transformed = fold_features(features, train, validate, pca)
        for w, weight in enumerate(weights):
            path, projected, response = fit_path(transformed, targets, train, validate, weight)
            for a, alpha in enumerate(GRID):
                pred = {s: path.prediction(z, response, alpha) for s, z in projected.items()}
                values = metrics(pred, targets, response[1])["average"]
                scores[w, a] += [values[key] for key in OBJECTIVES]
    return {key: tuple(map(int, np.unravel_index(np.argmax(scores[..., k]), scores.shape[:2])))
            for k, key in enumerate(OBJECTIVES)}


def evaluate(features, targets, fit, development, weights=(1.,), pca=None):
    if set(map(group, fit)).intersection(map(group, development)):
        raise ValueError("Calibration and development participants overlap")
    selection = select({s: features[s] for s in fit}, {s: targets[s] for s in fit}, fit, weights, pca)
    transformed = fold_features(features, fit, development, pca)
    result, predictions = {"dimension": transformed[fit[0]].shape[1]}, {}
    for key, (weight_idx, alpha_idx) in selection.items():
        alpha = GRID[alpha_idx]
        path, projected, response = fit_path(transformed, targets, fit, development, weights[weight_idx])
        pred = {s: path.prediction(z, response, alpha) for s, z in projected.items()}
        predictions[key] = pred
        detail = metrics(pred, targets, response[1], True)
        detail.update(alpha=alpha, weight_index=weight_idx, effective_rank=path.rank())
        controls = {}
        if key == "roi_r":
            for shift in SHIFTS:
                shifted = path.response(np.concatenate([np.roll(targets[s], shift, axis=0) for s in fit]))
                control = {s: path.prediction(z, shifted, alpha) for s, z in projected.items()}
                controls[f"shift_{shift}"] = metrics(control, targets, response[1])
            for lag in LAGS:
                first, second = masks(lag)
                controls[f"lag_{lag}"] = metrics({s: p[first] for s, p in pred.items()},
                                                 {s: targets[s][second] for s in pred}, response[1])
        detail["controls"] = controls
        result[key] = detail
    return result, predictions


def frozen(session, backbone):
    manifest = json.loads((RUN / f"{backbone}.json").read_text())
    if manifest["backbone"] != backbone or set(manifest["runs"]) != set(session.scans):
        raise ValueError("Frozen encoder manifest does not match the authorized scans")
    methods = {}
    for scan in session.scans:
        entry = manifest["runs"][scan]
        path = RUN / backbone / f"{scan}.npz"
        context_sha, frames, triggers = session.sources[scan]
        if entry["source"] != context_sha or digest(path) != entry["sha256"]:
            raise ValueError("New cache provenance mismatch")
        with np.load(path, allow_pickle=False) as cache:
            if not (np.array_equal(cache["frames"], frames) and np.array_equal(cache["triggers"], triggers)):
                raise ValueError("New cache sample indices differ from existing arrays")
            for name in sorted(set(cache.files) - {"frames", "triggers"}):
                values = cache[name]
                dim = 520 if name.startswith("spectral.") else 800
                if values.shape != (len(frames), dim) or not np.isfinite(values).all():
                    raise ValueError("Unexpected or nonfinite frozen features")
                methods.setdefault(name, {})[scan] = values
    return methods


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=("fixed", "labram", "cbramod", "labram-factorial"))
    args = parser.parse_args()
    if not (RUN / "replay.json").is_file():
        raise ValueError("Verified historical replay is required")
    session = Session()
    if args.family == "fixed":
        methods = {}
        for mode in (*MODES, "upstream"):
            rows = {s: session.pool(s, mode) for s in session.scans}
            for name, field in (("spectral", "band"), ("pretrained", "temporal")):
                tag = "band" if name == "spectral" else "labram"
                methods[f"{tag}.{name}.{mode}"] = {s: row[field] for s, row in rows.items()}
    else:
        methods = frozen(session, args.family)
    private = RUN / "predictions" / args.family
    private.mkdir(parents=True, exist_ok=True)
    for draw, fit in draws(session.split):
        rows = {}
        for method, features in sorted(methods.items()):
            row, predictions = evaluate(features, session.targets, fit, session.dev)
            row["fit_minutes"] = len(fit) * len(session.targets[fit[0]]) * TR / 60
            row["evaluation_minutes"] = len(session.dev) * len(session.targets[session.dev[0]]) * TR / 60
            rows[method] = row
            np.savez_compressed(private / f"{method}-{draw}.npz",
                                **{f"{key}.{s}": p for key, scans in predictions.items() for s, p in scans.items()})
            print(draw, method, row["roi_r"]["average"]["roi_r"], flush=True)
        save(RUN / f"grouped-{args.family}-{draw}.json", rows)


if __name__ == "__main__":
    main()
