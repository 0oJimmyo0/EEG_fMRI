"""Accumulate complete scans before calling the author's metric function."""
from collections import defaultdict
import numpy as np


class ScanAccumulator:
    def __init__(self):
        self.batches = defaultdict(list)

    def add(self, scan, prediction, target):
        prediction, target = np.asarray(prediction), np.asarray(target)
        if prediction.shape != target.shape or prediction.size == 0:
            raise ValueError('Invalid prediction/target shape')
        if not np.isfinite(prediction).all() or not np.isfinite(target).all():
            raise ValueError('Non-finite values')
        self.batches[scan].append((prediction, target))

    def summarize(self, author_metrics):
        if not self.batches:
            raise ValueError('No predictions')
        per_scan = {}
        for scan, chunks in self.batches.items():
            pred = np.concatenate([c[0] for c in chunks], axis=0)
            truth = np.concatenate([c[1] for c in chunks], axis=0)
            row = author_metrics(pred, truth, ['mse', 'corr'], True)
            if not all(np.isfinite(row[k]) for k in ('mse', 'corr')):
                raise ValueError('Non-finite scan metric')
            per_scan[scan] = {k: float(row[k]) for k in ('mse', 'corr')}
        people = defaultdict(list)
        for scan, row in per_scan.items():
            people[scan.split('-', 1)[0]].append(row)
        participant = {p: {k: float(np.mean([r[k] for r in rows])) for k in ('mse', 'corr')}
                       for p, rows in people.items()}
        scan_macro = {k: float(np.mean([r[k] for r in per_scan.values()])) for k in ('mse', 'corr')}
        participant_macro = {k: float(np.mean([r[k] for r in participant.values()])) for k in ('mse', 'corr')}
        return {'per_scan': per_scan, 'scan_macro': scan_macro, 'participant_macro': participant_macro}
