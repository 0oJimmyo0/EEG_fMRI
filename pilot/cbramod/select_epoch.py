"""Freeze earliest minimum participant-averaged calibration MSE epoch."""
import argparse
import json
from pathlib import Path
import numpy as np
from supervised_guard import verify


def main():
    verify()
    p = argparse.ArgumentParser()
    p.add_argument('arm', choices=('frozen', 'pretrained', 'random'))
    args = p.parse_args()
    root = Path('.work/runs/cbramod-pilot')
    data = [json.loads((root/f'{args.arm}-fold{i}'/'curve.json').read_text()) for i in range(4)]
    if any(len(fold) != 50 or [row['epoch'] for row in fold] != list(range(1, 51)) for fold in data):
        raise ValueError('Incomplete calibration folds')
    curves = np.array([[r['validation_mse'] for r in fold] for fold in data], dtype=float)
    if curves.shape != (4, 50) or not np.isfinite(curves).all():
        raise ValueError('Invalid calibration curves')
    mean = curves.mean(0)
    output = root/f'{args.arm}-supervised-selected.json'
    if output.exists():
        raise ValueError('Selection already frozen')
    output.write_text(json.dumps({'epoch': int(np.argmin(mean))+1, 'criterion': 'calibration participant-macro MSE',
                                  'validation_curve': mean.tolist()}, indent=2)+'\n')
    print(f'{args.arm} selected epoch {int(np.argmin(mean))+1}')


if __name__ == '__main__':
    main()
