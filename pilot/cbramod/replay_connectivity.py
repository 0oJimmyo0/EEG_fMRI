"""Independent complete-scan connectivity replay for all matched predictions."""
import json
from pathlib import Path
import re

import numpy as np

from cbramod_guard import checked_cache
from replay import connectivity


def average(rows):
    by_person = {}
    for scan, values in rows.items():
        person = re.fullmatch(r'(sub\d+)-scan\d+', scan).group(1)
        by_person.setdefault(person, []).append(values)
    keys = next(iter(rows.values()))
    return {k: float(np.mean([np.mean([row[k] for row in scans]) for scans in by_person.values()])) for k in keys}


def main():
    root = Path('.work/runs/cbramod-pilot')
    manifest = json.loads((root/'manifest.json').read_text())
    dev = manifest['roles']['development']
    targets = {}
    for scan in dev:
        with checked_cache(Path('.work/runs/neurobolt-round2/context')/f'{scan}.npz', manifest['context_hashes'][scan]) as z:
            if z['bold'].shape != (567, 64):
                raise ValueError('Target mismatch')
            targets[scan] = z['bold'].astype(np.float64)
    sources = {
        'band_power_ridge': (Path('.work/runs/unebolt-pilot/release-band_power-mse-predictions.npz'), set(dev)),
        'frozen_labram_ridge': (Path('.work/runs/unebolt-pilot/release-frozen_labram-mse-predictions.npz'), set(dev)),
        'C0_frozen_cbramod_ridge': (Path('.work/runs/unebolt-pilot/release-frozen_cbramod-mse-predictions.npz'), set(dev)),
        'UnEBOLT': (Path('.work/runs/unebolt-pilot/release-unebolt-predictions.npz'), set(dev)),
        'C1_random_ridge': (root/'random-predictions.npz', set(dev)),
        'C2_frozen_encoder_head': (root/'frozen-supervised-predictions.npz', set(dev)),
        'C3_pretrained_full_finetune': (root/'pretrained-supervised-predictions.npz', set(dev)),
        'C4_random_full_training': (root/'random-supervised-predictions.npz', set(dev)),
    }
    result = {}
    for name, (path, expected) in sources.items():
        with np.load(path, allow_pickle=False) as z:
            if set(z.files) != expected:
                raise ValueError(f'Prediction membership mismatch for {name}')
            rows = {s: connectivity(z[s].astype(np.float64), targets[s]) for s in dev}
        result[name] = {'participant_average': average(rows),
                        'scan_average': {k: float(np.mean([v[k] for v in rows.values()])) for k in next(iter(rows.values()))}}
    out = root/'connectivity-replay.json'
    out.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
