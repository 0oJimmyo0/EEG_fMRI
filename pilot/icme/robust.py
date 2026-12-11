"""Calibration-only tuning of conventional and explicit two-view ridge."""
import json

import numpy as np
from scipy.linalg import eigh
from sklearn.preprocessing import StandardScaler

from c0 import GRID, draws, save
from config import OBJECTIVES, RUN
from grouped import inner_folds
from readouts import Session, metrics

SETTINGS = {"ordinary": (0.,), "averaged": (0.,), "stacked": (0.,),
            "consistency": (.01, .1, 1., 10.)}


class TwoViewRidge:
    def __init__(self, reference, alternate, y, method, gamma):
        self.scaler = StandardScaler().fit(reference)
        first, second = self.scaler.transform(reference), self.scaler.transform(alternate)
        design = first
        if method == "averaged":
            design = (first + second) / 2
        elif method == "stacked":
            design = np.concatenate((first, second))
            y = np.concatenate((y, y))
        self.x_mean, self.y_mean = design.mean(0), y.mean(0)
        design -= self.x_mean
        gram = design.T @ design / len(y)
        if gamma:
            # Prediction differences do not contain the intercept. Preserve each
            # view's offset when forming D'D or the penalty changes.
            delta = self.scaler.transform(reference) - second
            gram += gamma * delta.T @ delta / len(delta)
        spectrum, self.vectors = eigh(gram, overwrite_a=True)
        self.values = spectrum.clip(min=0)
        self.rhs = self.vectors.T @ (design.T @ (y - self.y_mean)) / len(y)

    def predict(self, x, alpha):
        z = (self.scaler.transform(x) - self.x_mean) @ self.vectors
        return z @ (self.rhs / (self.values[:, None] + alpha)) + self.y_mean


def stack(table, scans):
    return np.concatenate([table[s] for s in scans]).astype(np.float64)


def predict_pair(model, first, second, scans, alpha):
    return [{s: model.predict(view[s], alpha) for s in scans} for view in (first, second)]


def score_pair(pred, y, mean, objective):
    views = [metrics(p, y, mean) for p in pred]
    worst = np.mean([min(view["per_participant"][s][objective] for view in views)
                     for s in views[0]["per_participant"]])
    return views, float(worst)


def evaluate(first, second, targets, fit, dev):
    rows = {}
    for method, gammas in SETTINGS.items():
        scores = np.zeros((len(gammas), len(GRID), len(OBJECTIVES)))
        for train, held in inner_folds(fit):
            a, b, y = (stack(values, train) for values in (first, second, targets))
            for g, gamma in enumerate(gammas):
                path = TwoViewRidge(a, b, y, method, gamma)
                for i, alpha in enumerate(GRID):
                    pair = predict_pair(path, first, second, held, alpha)
                    for j, key in enumerate(OBJECTIVES):
                        scores[g, i, j] += score_pair(pair, targets, y.mean(0), key)[1]
        a, b, y = (stack(values, fit) for values in (first, second, targets))
        results = {}
        for j, objective in enumerate(OBJECTIVES):
            g, i = np.unravel_index(scores[..., j].argmax(), scores.shape[:2])
            gamma, alpha = gammas[g], GRID[i]
            path = TwoViewRidge(a, b, y, method, gamma)
            pair = predict_pair(path, first, second, dev, alpha)
            views, worst = score_pair(pair, targets, y.mean(0), objective)
            worst_by_participant = {
                p: {key: min(view["per_participant"][p][key] for view in views) if key != "rmse"
                    else max(view["per_participant"][p][key] for view in views)
                    for key in ("roi_r", "r2_eval", "r2_train", "rmse")}
                for p in views[0]["per_participant"]}
            avg_predictions = {s: (pair[0][s] + pair[1][s]) / 2 for s in dev}
            results[objective] = {"alpha": alpha, "gamma": gamma, "release": views[0], "common": views[1],
                                  "worst_selection_metric": worst,
                                  "worst_per_participant": worst_by_participant,
                                  "view_average": metrics(avg_predictions, targets, y.mean(0))}
        rows[method] = results
    return rows


def main():
    evidence = json.loads((RUN / "aggregate.json").read_text())
    gain = evidence["contrasts"]["labram"]["pretrained_preprocessing_gain"]["mean"]
    if abs(gain) < .02:
        raise ValueError("LaBraM preprocessing sensitivity did not pass the prespecified practical threshold")
    session = Session()
    first = {s: session.pool(s, "release")["temporal"] for s in session.scans}
    second = {s: session.pool(s, "common")["temporal"] for s in session.scans}
    for draw, fit in draws(session.split):
        rows = evaluate(first, second, session.targets, fit, session.dev)
        save(RUN / f"robust-{draw}.json", rows)


if __name__ == "__main__":
    main()
