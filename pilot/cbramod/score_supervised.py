"""Independently score saved complete-scan supervised predictions."""
import argparse
import json
from pathlib import Path
import numpy as np
from cbramod_guard import checked_cache
from replay import connectivity, participant_average, scores
from supervised_guard import verify


def main():
    verify()
    p = argparse.ArgumentParser()
    p.add_argument('arm', choices=('frozen', 'pretrained', 'random'))
    args = p.parse_args()
    root = Path('.work/runs/cbramod-pilot')
    manifest = json.loads((root/'manifest.json').read_text())
    fit, dev = manifest['roles']['calibration'], manifest['roles']['development']
    targets = {}
    for scan in fit + dev:
        with checked_cache(Path('.work/runs/neurobolt-round2/context')/f'{scan}.npz', manifest['context_hashes'][scan]) as z:
            targets[scan] = z['bold'].astype(np.float64)
    mean = np.concatenate([targets[s] for s in fit]).mean(0)
    with np.load(root/f'{args.arm}-supervised-predictions.npz', allow_pickle=False) as z:
        if set(z.files) != set(dev):
            raise ValueError('Invalid prediction membership')
        rows = {s: {**scores(z[s], targets[s], mean), **connectivity(z[s], targets[s]),
                    'prediction_variance': float(np.var(z[s])), 'target_variance': float(np.var(targets[s]))} for s in dev}
    result = {'participant_average': participant_average(rows),
              'scan_average': {k: float(np.mean([r[k] for r in rows.values()])) for k in next(iter(rows.values()))},
              'by_scan': rows, 'epoch': json.loads((root/f'{args.arm}-supervised-selected.json').read_text())['epoch']}
    (root/f'{args.arm}-supervised-score.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'by_scan'}, indent=2))


if __name__ == '__main__':
    main()
