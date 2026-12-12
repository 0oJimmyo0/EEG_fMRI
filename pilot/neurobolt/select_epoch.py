"""Select a refit epoch using calibration-only participant-macro validation MSE."""
import argparse
import json
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('mode', choices=['native', 'release'])
args = p.parse_args()
root = Path('.work/runs/neurobolt-replication')
curves = []
for fold in range(4):
    rows = [json.loads(x) for x in (root / f'{args.mode}-{fold}' / 'log.txt').read_text().splitlines()]
    if [row['epoch'] for row in rows] != list(range(30)):
        raise ValueError('Incomplete or duplicate calibration curve')
    curve = np.asarray([row['val_mse'] for row in rows])
    if not np.isfinite(curve).all():
        raise ValueError('Non-finite validation MSE')
    curves.append(curve)
mean = np.stack(curves).mean(0)
epoch = int(np.argmin(mean))  # lowest epoch breaks a tie
(root / f'{args.mode}-selected-epoch.txt').write_text(str(epoch) + '\n')
print(f'Calibration-only selected epoch {epoch + 1}/30')
