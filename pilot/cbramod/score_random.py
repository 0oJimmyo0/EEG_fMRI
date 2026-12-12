"""Score saved predictions independently, after training and prediction finish."""
import json
from pathlib import Path
import numpy as np
from cbramod_guard import checked_cache
from replay import connectivity, participant_average, scores
from stage_guard import verify


def main():
    verify()
    root = Path('.work/runs/cbramod-pilot')
    manifest = json.loads((root/'manifest.json').read_text())
    fit, dev = manifest['roles']['calibration'], manifest['roles']['development']
    y = {}
    for scan in fit + dev:
        with checked_cache(Path('.work/runs/neurobolt-round2/context')/f'{scan}.npz', manifest['context_hashes'][scan]) as z:
            y[scan] = z['bold'].astype(np.float64)
    mean = np.concatenate([y[s] for s in fit]).mean(0)
    with np.load(root/'random-predictions.npz', allow_pickle=False) as z:
        if set(z.files) != set(dev):
            raise ValueError('Invalid prediction membership')
        rows = {}
        for scan in dev:
            pred = z[scan]
            rows[scan] = {**scores(pred, y[scan], mean), **connectivity(pred, y[scan]),
                          'prediction_variance': float(np.var(pred)), 'target_variance': float(np.var(y[scan]))}
    result = {'participant_average': participant_average(rows),
              'scan_average': {k: float(np.mean([r[k] for r in rows.values()])) for k in next(iter(rows.values()))},
              'by_scan': rows, 'alpha': json.loads((root/'random-selected.json').read_text())['alpha']}
    (root/'random-score.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'by_scan'}, indent=2))


if __name__ == '__main__':
    main()
