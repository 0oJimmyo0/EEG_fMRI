"""Calibration-only grouped ridge selection for the scaling diagnostic."""
import numpy as np
from c0 import GRID, score
from evaluate import summarize
from readouts import fit_path


def evaluate(features, targets, fit, dev, folds):
    all_people = lambda scans: {s.split('-', 1)[0] for s in scans}
    if all_people(fit) & all_people(dev) or len(folds) != 4:
        raise ValueError('Unexpected participant grouping')
    sums = {'roi_r': np.zeros(len(GRID)), 'mse': np.zeros(len(GRID))}
    for train, val in folds:
        if set(train) | set(val) != set(fit) or set(train) & set(val) or all_people(train) & all_people(val):
            raise ValueError('Calibration fold leakage or incomplete coverage')
        path, projected, response = fit_path(features, targets, train, val, 1.)
        for index, alpha in enumerate(GRID):
            pred = {s: path.prediction(z, response, alpha) for s, z in projected.items()}
            scored = {s: score(pred[s], targets[s], response[1]) for s in val}
            sums['roi_r'][index] += summarize(scored)['average']['roi_r']
            mse = {s: {'mse': float(np.mean((pred[s] - targets[s]) ** 2))} for s in val}
            sums['mse'][index] += summarize(mse)['average']['mse']
    chosen = {'roi_r': int(np.argmax(sums['roi_r'])), 'mse': int(np.argmin(sums['mse']))}
    path, projected, response = fit_path(features, targets, fit, dev, 1.)
    output, predictions = {}, {}
    for objective, index in chosen.items():
        pred = {s: path.prediction(z, response, GRID[index]) for s, z in projected.items()}
        detail = {}
        for s in dev:
            detail[s] = score(pred[s], targets[s], response[1])
            detail[s].update(mse=float(np.mean((pred[s]-targets[s])**2)),
                             prediction_variance=float(np.var(pred[s])), target_variance=float(np.var(targets[s])))
        output[objective] = {'alpha': GRID[index], **summarize(detail)}
        predictions[objective] = pred
    return output, predictions
