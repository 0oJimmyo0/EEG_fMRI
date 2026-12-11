"""Score grouped NeuroBOLT baselines on development participants only."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


ALPHAS = (0.1, 1.0, 10.0)
CONTROL_SHIFT = 60  # 126 s, leaving circular distance well beyond EEG support
FAR_LAG = 30         # 63 s
CANDIDATE_GAP = 30
NEGATIVES = 19


def group(scan):
    return scan.split("-", 1)[0]


def load_runs(root, groups=("train", "dev")):
    split = json.loads((root / "split.json").read_text())
    subjects = [{group(scan) for scan in split[part]} for part in ("train", "dev", "test")]
    if sum(map(len, subjects)) != len(set.union(*subjects)):
        raise ValueError("Participant crosses a split boundary")
    runs = {}
    reference = None
    for part in groups:
        for scan in split[part]:
            with np.load(root / "cache" / f"{scan}.npz", allow_pickle=False) as archive:
                qc = json.loads(archive["qc"].item())
                schema = (qc["channels"], qc["roi_columns"])
                if reference is not None and schema != reference:
                    raise ValueError("EEG channel or BOLD ROI order changed across runs")
                reference = schema
                runs[scan] = {key: archive[key].astype(np.float32) for key in ("tokens", "band", "bold")}
    return split, runs


def features(run):
    tokens = run["tokens"]
    return {
        "B0_band": run["band"],
        "B1_LaBraM": tokens.mean(axis=1),
        "B2_four_bins": tokens.reshape(len(tokens), 4, 4, -1).mean(axis=2).reshape(len(tokens), -1),
    }


def participant_means(scores):
    by_subject = defaultdict(list)
    for scan, metrics in scores.items():
        by_subject[group(scan)].append(list(metrics.values()))
    return {subject: dict(zip(next(iter(scores.values())), np.mean(values, axis=0).tolist()))
            for subject, values in by_subject.items()}


def row_normalize(a):
    a = a - a.mean(axis=1, keepdims=True)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def score(pred, bold, train_mean, retrieval=True):
    observed = bold - bold.mean(axis=0)
    fitted = pred - pred.mean(axis=0)
    denom = np.linalg.norm(observed, axis=0) * np.linalg.norm(fitted, axis=0)
    r = np.divide((observed * fitted).sum(axis=0), denom, out=np.zeros_like(denom),
                  where=denom > 1e-12)
    errors = ((bold - pred) ** 2).sum(axis=0)
    null_errors = ((bold - train_mean) ** 2).sum(axis=0)
    result = {"roi_r": float(r.mean()), "r2": float((1 - errors / np.maximum(null_errors, 1e-12)).mean())}
    if retrieval:
        rng = np.random.default_rng(2026)
        cross = row_normalize(pred) @ row_normalize(bold).T
        comparisons = []
        for i, row in enumerate(cross):
            eligible = np.flatnonzero(np.abs(np.arange(len(row)) - i) >= CANDIDATE_GAP)
            negatives = row[rng.choice(eligible, NEGATIVES, replace=False)]
            wins = np.mean(row[i] > negatives) + 0.5 * np.mean(row[i] == negatives)
            recall = 1 / (1 + np.count_nonzero(negatives == row[i])) if row[i] >= negatives.max() else 0.0
            comparisons.append((wins, recall))
        result.update(zip(("retrieval_auc", "recall_at_1"), np.mean(comparisons, axis=0).tolist()))
    return result


def summarize(scores):
    people = participant_means(scores)
    average = {key: float(np.mean([metric[key] for metric in people.values()]))
               for key in next(iter(people.values()))}
    return {"average": average, "per_participant": people}


def fit_ridge(train_x, train_y, regularization):
    scaler = StandardScaler().fit(train_x)
    ridge = Ridge(alpha=regularization * len(train_y)).fit(scaler.transform(train_x), train_y)
    return lambda x: ridge.predict(scaler.transform(x))


def ridge_benchmark(train, dev, runs, feat, alphas=ALPHAS):
    y = np.concatenate([runs[s]["bold"] for s in train])
    x = np.concatenate([feat[s] for s in train])
    mean = y.mean(axis=0)
    candidates = {}
    for alpha in alphas:
        predict = fit_ridge(x, y, alpha)
        pred = {s: predict(feat[s]) for s in dev}
        candidates[alpha] = summarize({s: score(pred[s], runs[s]["bold"], mean, False) for s in dev})
    alpha = max(candidates, key=lambda a: candidates[a]["average"]["roi_r"])
    predict = fit_ridge(x, y, alpha)
    pred = {s: predict(feat[s]) for s in dev}
    aligned = summarize({s: score(pred[s], runs[s]["bold"], mean) for s in dev})
    shifted_y = np.concatenate([
        np.roll(runs[s]["bold"], (-1 if i % 2 else 1) * CONTROL_SHIFT, axis=0)
        for i, s in enumerate(train)
    ])
    control = fit_ridge(x, shifted_y, alpha)
    shifted = summarize({s: score(control(feat[s]), runs[s]["bold"], mean) for s in dev})
    far = summarize({s: score(pred[s][:-FAR_LAG], runs[s]["bold"][FAR_LAG:], mean, False)
                     for s in dev})
    return {"alpha": alpha, "aligned": aligned, "shifted_train": shifted, "far_lag": far}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    start = time.monotonic()
    split, runs = load_runs(args.run)
    by_scan = {scan: features(run) for scan, run in runs.items()}
    results = {}
    for method in next(iter(by_scan.values())):
        entry = ridge_benchmark(split["train"], split["dev"], runs,
                                {scan: fs[method] for scan, fs in by_scan.items()})
        print(method, {k: v["average"] for k, v in entry.items() if k != "alpha"}, flush=True)
        results[method] = entry
    screening = {}
    for method, entry in results.items():
        aligned = entry["aligned"]["per_participant"]
        deltas = {
            subject: result["roi_r"] - max(
                entry["shifted_train"]["per_participant"][subject]["roi_r"],
                entry["far_lag"]["per_participant"][subject]["roi_r"],
            ) for subject, result in aligned.items()
        }
        screening[method] = {
            "mean_delta_over_stronger_time_control": float(np.mean(list(deltas.values()))),
            "participants_above_both_controls": sum(delta > 0 for delta in deltas.values()),
        }
    (args.run / "gate1.json").write_text(json.dumps({
        "fit_participants": len({group(s) for s in split["train"]}),
        "selection_participants": len({group(s) for s in split["dev"]}),
        "locked_participants": len({group(s) for s in split["test"]}),
        "fit_minutes": sum(len(runs[s]["bold"]) for s in split["train"]) * 2.1 / 60,
        "selection_minutes": sum(len(runs[s]["bold"]) for s in split["dev"]) * 2.1 / 60,
        "elapsed_seconds": time.monotonic() - start,
        "screening": screening,
        "methods": results,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
