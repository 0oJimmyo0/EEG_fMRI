"""Freeze the refit epoch using only four completed participant-held-out curves."""
import json
import sys
from pathlib import Path
import numpy as np
root=Path('.work/runs/unebolt-pilot')
mode=sys.argv[1] if len(sys.argv)>1 else 'native'
if mode not in ('native','release') or (mode=='release' and not (root/'native-complete.json').is_file()): raise ValueError('Invalid experiment sequence')
curves=[]
for fold in range(4):
    rows=[json.loads(line) for line in (root/f'{mode}-fold-{fold}'/'log.txt').read_text().splitlines()]
    if len(rows)!=20 or [row['epoch'] for row in rows]!=list(range(20)):
        raise ValueError('Four complete 20-epoch folds are required')
    curve=np.array([row['val_loss'] for row in rows])
    if not np.isfinite(curve).all(): raise ValueError('Nonfinite validation loss')
    curves.append(curve)
selected=int(np.argmin(np.mean(curves,axis=0)))
path=root/f'{mode}-selected-epoch.txt'
if path.exists():
    if int(path.read_text()) != selected: raise ValueError('Frozen selection differs')
else:
    path.write_text(str(selected)+'\n'); path.chmod(0o600)
print('Selected zero-based refit epoch:',selected)
