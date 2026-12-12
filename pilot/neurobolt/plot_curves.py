"""Plot only four-fold aggregate calibration curves; no scan identifiers."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument('mode', choices=('native', 'release'))
args = p.parse_args()
root = Path('.work/runs/neurobolt-replication')
folds = []
for i in range(4):
    rows = [json.loads(s) for s in (root / f'{args.mode}-{i}' / 'log.txt').read_text().splitlines()]
    if [x['epoch'] for x in rows] != list(range(30)):
        raise ValueError('Expected four complete 30-epoch curves')
    folds.append(rows)
fig, ax = plt.subplots(figsize=(7, 4))
for key, label in [('train_loss', 'training MSE'), ('val_mse', 'held-out participant MSE')]:
    data = np.array([[r[key] for r in rows] for rows in folds])
    if not np.isfinite(data).all():
        raise ValueError('Non-finite curve')
    ax.plot(np.arange(1, 31), data.mean(0), label=label)
ax.set(xlabel='Epoch', ylabel='Mean MSE across calibration folds', title=f'NeuroBOLT: {args.mode} targets')
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(f'pilot/neurobolt/{args.mode}-curves.png', dpi=150)
