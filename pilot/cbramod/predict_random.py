"""Refit the selected random ridge and predict without development targets."""
import json
from pathlib import Path
import numpy as np
from cbramod_guard import checked_cache, check_samples
from readouts import fit_path
from stage_guard import verify


def main():
    verify()
    root = Path('.work/runs/cbramod-pilot')
    manifest = json.loads((root/'manifest.json').read_text())
    selected = json.loads((root/'random-selected.json').read_text())
    fit, dev = manifest['roles']['calibration'], manifest['roles']['development']
    x, y = {}, {}
    for role, scans in (('calibration', fit), ('development', dev)):
        runs = json.loads((root/f'random-{role}.json').read_text())['runs']
        if set(runs) != set(scans):
            raise ValueError('Feature membership mismatch')
        for scan in scans:
            info = runs[scan]
            if info['source'] != manifest['context_hashes'][scan]:
                raise ValueError('Feature source mismatch')
            with checked_cache(root/f'random-{role}'/f'{scan}.npz', info['sha256']) as f:
                with checked_cache(Path('.work/runs/neurobolt-round2/context')/f'{scan}.npz', info['source']) as z:
                    check_samples(f['frames'], f['triggers'], z['frames'], z['trigger_samples'], manifest['roi_order'], manifest['roi_order'])
                    x[scan] = f['features'].astype(np.float64)
                    if role == 'calibration':
                        y[scan] = z['bold'].astype(np.float64)
    path, projected, response = fit_path(x, y, fit, dev)
    pred = {s: path.prediction(projected[s], response, selected['alpha']) for s in dev}
    output = root/'random-predictions.npz'
    if output.exists():
        raise ValueError('Predictions already exist')
    np.savez_compressed(output, **pred)
    print(f'Saved {len(pred)} target-independent development predictions')


if __name__ == '__main__':
    main()
