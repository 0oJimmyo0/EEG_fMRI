#!/usr/bin/env python3
"""ICME-R11F shared constants/helpers (public-safe; no participant IDs/paths)."""
from __future__ import annotations
import hashlib, json, os, pathlib, time

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = pathlib.Path(os.environ.get('ICME_R11F_PRIVATE_ROOT', WT.parent / 'runs' / 'icme-r11f-internal'))
CFG = HERE / 'R11F_FROZEN_CONFIG.json'
MAN = HERE / 'R11F_FREEZE_MANIFEST.json'

STD19 = ['Fp1','Fp2','F7','F3','Fz','F4','F8','T7','C3','Cz','C4','T8','P7','P3','Pz','P4','P8','O1','O2']
STD_IDX = [0,1,10,2,16,3,11,12,4,17,5,13,14,6,18,7,15,8,9]
COMMON = STD19 + ['Oz']
COMMON_IDX = STD_IDX + [19]
RAW_LABELS = ['Fp1','Fp2','F3','F4','C3','C4','P3','P4','O1','O2','F7','F8','T7','T8','P7','P8','Fz','Cz','Pz','Oz',
              'FC1','FC2','CP1','CP2','FC5','FC6','CP5','CP6','TP9','TP10','EOG','ECG']

def utc():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()

def load_cfg():
    return json.loads(CFG.read_text())

def check_freeze():
    cfg = load_cfg()
    man = json.loads(MAN.read_text())
    if not str(man.get('status', '')).startswith('FROZEN_BEFORE_NEW_SIGNAL'):
        raise RuntimeError('R11F protocol not frozen before new signal access')
    for rel, expected in man.get('frozen_files', {}).items():
        if sha(WT / rel) != expected:
            raise RuntimeError(f'R11F frozen file hash mismatch: {rel}')
    return cfg, man
