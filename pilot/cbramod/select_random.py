"""Choose the random-ridge penalty using only four calibration participants."""
import json
from pathlib import Path
import numpy as np
from c0 import GRID
from cbramod_guard import check_fold, checked_cache, check_samples
from readouts import fit_path
from stage_guard import verify


def main():
    verify()
    root = Path('.work/runs/cbramod-pilot')
    manifest = json.loads((root/'manifest.json').read_text())
    records = json.loads((root/'random-calibration.json').read_text())['runs']
    fit = manifest['roles']['calibration']
    if set(records) != set(fit):
        raise ValueError('Feature membership mismatch')
    features, targets = {}, {}
    for scan in fit:
        info = records[scan]
        if info['source'] != manifest['context_hashes'][scan]:
            raise ValueError('Feature source mismatch')
        with checked_cache(root/'random-calibration'/f'{scan}.npz', info['sha256']) as f:
            with checked_cache(Path('.work/runs/neurobolt-round2/context')/f'{scan}.npz', info['source']) as z:
                check_samples(f['frames'], f['triggers'], z['frames'], z['trigger_samples'], manifest['roi_order'], manifest['roi_order'])
                features[scan], targets[scan] = f['features'].astype(np.float64), z['bold'].astype(np.float64)
    costs = np.zeros(len(GRID))
    for i, scan in enumerate(fit):
        train, val = fit[:i]+fit[i+1:], [scan]
        check_fold(manifest, train, val)
        path, projected, response = fit_path(features, targets, train, val)
        for k, alpha in enumerate(GRID):
            pred = path.prediction(projected[scan], response, alpha)
            costs[k] += np.mean((pred-targets[scan])**2)/len(fit)
    result = {'alpha': GRID[int(np.argmin(costs))], 'grid': list(GRID), 'participant_macro_mse': costs.tolist()}
    out = root/'random-selected.json'
    if out.exists():
        raise ValueError('Selection already frozen')
    out.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
