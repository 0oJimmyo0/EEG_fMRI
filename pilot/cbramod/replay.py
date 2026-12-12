"""Independently replay saved matched predictions; no training or model selection."""
import hashlib
import json
from pathlib import Path
import re

import numpy as np


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def scores(pred, target, train_mean):
    pred, target = np.asarray(pred, dtype=np.float64), np.asarray(target, dtype=np.float64)
    if pred.shape != target.shape or pred.ndim != 2 or pred.shape[1] != 64 or not np.isfinite(pred).all() or not np.isfinite(target).all():
        raise ValueError('Invalid prediction or target shape')
    centered_y, centered_p = target - target.mean(0), pred - pred.mean(0)
    sy, sp = (centered_y ** 2).sum(0), (centered_p ** 2).sum(0)
    den = np.sqrt(sy * sp)
    cor = np.divide((centered_y * centered_p).sum(0), den, out=np.zeros_like(den), where=den > 1e-12)
    err = ((pred-target)**2).sum(0)
    return {'roi_r': float(cor.mean()), 'mse': float(err.sum()/target.size),
            'rmse': float(np.sqrt(err.sum()/target.size)),
            'r2_eval': float((1-err/np.maximum(sy, 1e-12)).mean()),
            'r2_train': float((1-err/np.maximum(((target-train_mean)**2).sum(0), 1e-12)).mean()),
            'bias': float((pred-target).mean()), 'constant_roi_count': int((den <= 1e-12).sum())}


def participant_average(rows):
    groups = {}
    for scan, metrics in rows.items():
        person = re.fullmatch(r'(sub\d+)-scan\d+', scan).group(1)
        groups.setdefault(person, []).append(metrics)
    keys = next(iter(rows.values())).keys()
    return {k: float(np.mean([np.mean([row[k] for row in group]) for group in groups.values()])) for k in keys}


def connectivity(pred, target):
    if pred.shape != target.shape or pred.ndim != 2 or pred.shape[1] < 3:
        raise ValueError('Expected complete scan matrices')
    a, b = np.corrcoef(pred, rowvar=False), np.corrcoef(target, rowvar=False)
    edge = np.triu_indices(pred.shape[1], 1)
    x, y = a[edge], b[edge]
    if not np.isfinite(x).all() or not np.isfinite(y).all() or np.std(x) == 0 or np.std(y) == 0:
        raise ValueError('Constant or nonfinite connectivity; report as undefined')
    return {'edge_r': float(np.corrcoef(x, y)[0, 1]), 'edge_mse': float(np.mean((x-y)**2))}


def main():
    root = Path('.work/runs/cbramod-pilot')
    manifest = json.loads((root/'manifest.json').read_text())
    fit, dev = manifest['roles']['calibration'], manifest['roles']['development']
    if len(set(fit + dev)) != 10:
        raise ValueError('Invalid sealed allowlist')
    targets = {}
    for scan in fit + dev:
        path = Path('.work/runs/neurobolt-round2/context') / f'{scan}.npz'
        if digest(path) != manifest['context_hashes'][scan]:
            raise ValueError('Context checksum mismatch')
        with np.load(path, allow_pickle=False) as z:
            frames, triggers, y = z['frames'], z['trigger_samples'], z['bold']
            if y.shape != (567, 64) or frames.shape != (567,) or triggers.shape != (567,) or len(np.unique(frames)) != 567 or np.any(np.diff(frames) <= 0) or np.any(np.diff(triggers) <= 0):
                raise ValueError('Frame, trigger or ROI shape mismatch')
            targets[scan] = y.astype(np.float64)
    mean = np.concatenate([targets[s] for s in fit]).mean(0)
    prior = Path('.work/runs/unebolt-pilot')
    expected = json.loads((prior/'release-complete.json').read_text())
    results = {}
    for model in ('band_power', 'frozen_labram', 'frozen_cbramod', 'unebolt'):
        suffix = '' if model == 'unebolt' else '-mse'
        with np.load(prior/f'release-{model}{suffix}-predictions.npz', allow_pickle=False) as z:
            if set(z.files) != set(dev):
                raise ValueError('Prediction scan membership mismatch')
            aggregate = participant_average({s: scores(z[s], targets[s], mean) for s in dev})
        reference = expected[model]['common']['average'] if model == 'unebolt' else expected[model]['mse']['common']['average']
        for k in ('roi_r', 'mse', 'rmse', 'r2_eval', 'r2_train', 'bias'):
            if not np.isclose(aggregate[k], reference[k], atol=1e-7, rtol=1e-7):
                raise ValueError(f'{model} replay discrepancy: {k}')
        results[model] = aggregate
    (root/'replay.json').write_text(json.dumps(results, indent=2)+'\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
