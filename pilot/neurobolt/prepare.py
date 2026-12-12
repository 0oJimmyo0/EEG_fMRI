"""Prepare private, allowlisted calibration-only views and fold spreadsheets."""
import json
import os
from pathlib import Path
import numpy as np
from openpyxl import Workbook
from protocol import allowed_scans
from guard import validate_rows

ROOT = Path('.work/runs/neurobolt-replication')
DATA = Path(os.environ['NEUROBOLT_DATA']).resolve()


def main():
    split = json.loads(Path('.work/runs/neurobolt-round2/split.json').read_text())
    train = allowed_scans(split, ('train',))
    people = sorted({s.split('-', 1)[0] for s in train})
    chosen = set(np.random.default_rng(42).choice(people, 4, replace=False))
    draw = [s for s in split['train'] if s.split('-', 1)[0] in chosen]
    view = ROOT / 'calibration-view'
    for folder in ('EEG', 'fMRI_difumo'):
        (view / folder).mkdir(parents=True, exist_ok=True, mode=0o700)
    for scan in draw:
        for folder, suffix in [('EEG', '_eeg.set'), ('EEG', '_eeg.fdt'),
                               ('fMRI_difumo', '_difumo64_roi.pkl')]:
            source = DATA / folder / (scan + suffix)
            destination = view / folder / (scan + suffix)
            if not source.is_file():
                raise FileNotFoundError('An allowed dataset component is missing')
            if destination.is_symlink():
                if destination.resolve() != source.resolve():
                    raise ValueError('Existing link has an unexpected target')
            elif destination.exists():
                raise ValueError('Unexpected existing file in data view')
            else:
                destination.symlink_to(source)
    expected = {
        'EEG': {s + suffix for s in draw for suffix in ('_eeg.set', '_eeg.fdt')},
        'fMRI_difumo': {s + '_difumo64_roi.pkl' for s in draw},
    }
    for folder, names in expected.items():
        if {p.name for p in (view / folder).iterdir()} != names:
            raise ValueError('Unexpected file in calibration view')
    manifest = ROOT / 'calibration-manifest.json'
    manifest.write_text(json.dumps({'split': split, 'draw': draw}) + '\n')
    manifest.chmod(0o600)
    for index, heldout in enumerate([*sorted(chosen), None]):
        rows = [{'scan': s, 'role': 'val' if heldout and s.split('-', 1)[0] == heldout else 'train'}
                for s in draw]
        validate_rows(split, draw, rows, refit=heldout is None)
        book = Workbook()
        sheet = book.active
        sheet.title = 'fold1'
        sheet.append(['scan_name', 'train', 'val', 'test'])
        for row in rows:
            sheet.append([row['scan'], int(row['role'] == 'train'), int(row['role'] == 'val'), 0])
        path = ROOT / ('refit.xlsx' if heldout is None else f'fold-{index}.xlsx')
        book.save(path)
        path.chmod(0o600)
    print(f'Prepared {len(draw)} calibration scans across four participants, four folds and refit.')


if __name__ == '__main__':
    main()
