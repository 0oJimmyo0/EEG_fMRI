"""Create an approved, immutable private manifest and calibration-only views."""
import json
import os
from pathlib import Path
import numpy as np
from openpyxl import Workbook
from protocol import allowed_scans
from scaling_guard import validate_folds
from guard import validate_manifest_rows, require_calibration_view

ROOT = Path('.work/runs/neurobolt-scaling-12')

def main():
    split = json.loads(Path('.work/runs/neurobolt-round2/split.json').read_text())
    draw = list(allowed_scans(split, ('train',)))
    people = sorted({s.split('-', 1)[0] for s in draw})
    if len(people) != 12 or len(draw) != 15:
        raise ValueError('Unexpected split')
    shuffled = np.random.default_rng(42).permutation(people).tolist()
    folds = []
    for i in range(4):
        held = set(shuffled[3*i:3*i+3])
        folds.append(([s for s in draw if s.split('-', 1)[0] not in held],
                      [s for s in draw if s.split('-', 1)[0] in held]))
    validate_folds(split, draw, folds, budget=12)
    ROOT.mkdir(parents=True, exist_ok=True, mode=0o700)
    manifest = {'split': split, 'draw': draw, 'authorization': {
        'participant_budget': 12, 'scan_budget': 15, 'gpu_hours': 3,
        'scope': 'neurobolt-native-scaling', 'approved': True}}
    path = ROOT / 'calibration-manifest.json'
    data = json.dumps(manifest, sort_keys=True, indent=2) + '\n'
    if path.exists():
        if path.read_text() != data:
            raise ValueError('Existing manifest differs; preserve prior run')
    else:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o400)
        with os.fdopen(fd, 'w') as f: f.write(data)
    source = Path(os.environ['NEUROBOLT_DATA']).resolve()
    view = ROOT / 'calibration-view'
    for folder, suffixes in [('EEG', ('_eeg.set', '_eeg.fdt')), ('fMRI_difumo', ('_difumo64_roi.pkl',))]:
        (view / folder).mkdir(parents=True, exist_ok=True, mode=0o700)
        for scan in draw:
            for suffix in suffixes:
                src = source / folder / (scan + suffix)
                dest = view / folder / (scan + suffix)
                if not src.is_file(): raise FileNotFoundError('Authorized scan component missing')
                if dest.is_symlink():
                    if dest.resolve() != src.resolve(): raise ValueError('Unexpected view target')
                elif dest.exists(): raise ValueError('Unexpected view file')
                else: dest.symlink_to(src)
    require_calibration_view(view, set(draw))
    for i, (train, val) in enumerate(folds + [(draw, [])]):
        rows = [{'scan': s, 'role': 'train' if s in train else 'val'} for s in draw]
        validate_manifest_rows(manifest, rows, refit=i == 4)
        wb = Workbook(); sheet = wb.active; sheet.title = 'fold1'
        sheet.append(['scan_name', 'train', 'val', 'test'])
        for row in rows: sheet.append([row['scan'], int(row['role'] == 'train'), int(row['role'] == 'val'), 0])
        target = ROOT / ('refit.xlsx' if i == 4 else f'fold-{i}.xlsx')
        if target.exists(): raise FileExistsError('Refusing to overwrite run artifacts')
        wb.save(target); target.chmod(0o600)
    print('Approved manifest and four participant-grouped folds prepared.')

if __name__ == '__main__': main()
