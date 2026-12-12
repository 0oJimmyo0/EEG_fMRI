"""Fail closed before UnEBOLT opens any scan or cached window."""
from pathlib import Path
from guard import validate_rows, verify_scan_hashes


def validate_split(manifest, split, *, refit=False):
    if set(manifest) != {'split', 'draw'} or set(split) != {'train', 'val', 'test'} or split['test']:
        raise ValueError('Unexpected or test-containing split')
    if not isinstance(split['train'], list) or not isinstance(split['val'], list):
        raise ValueError('Scan lists required')
    rows = ([{'scan': x, 'role': 'train'} for x in split['train']] +
            [{'scan': x, 'role': 'val'} for x in split['val']])
    return validate_rows(manifest['split'], manifest['draw'], rows, refit=refit)


def validate_view(root, permitted):
    root = Path(root)
    if not root.is_dir() or {p.name for p in root.iterdir()} != {'EEG_set', 'fMRI_difumo64'}:
        raise ValueError('Expected dedicated calibration-only view')
    for folder, suffixes in [('EEG_set', ('_eeg.set', '_eeg.fdt')),
                              ('fMRI_difumo64', ('_difumo64_roi.pkl',))]:
        items = list((root / folder).iterdir())
        expected = {s + suffix for s in permitted for suffix in suffixes}
        if {p.name for p in items} != expected or any(not p.is_symlink() or not p.is_file() or p.resolve().name != p.name for p in items):
            raise ValueError('Unexpected view content')


def verify_scan(scan, root, permitted):
    if scan not in permitted:
        raise ValueError('Scan not in allowlist')
    # Verify exactly the same files through the previously audited four-person view.
    root = Path(root)
    run = Path('.work/runs/unebolt-pilot')
    if root.resolve() == (run / 'calibration-view').resolve():
        prior = Path('.work/runs/neurobolt-replication/calibration-view')
    elif root.resolve() == (run / 'development-view').resolve():
        import json
        from protocol import allowed_scans
        split = json.loads((run / 'manifest.json').read_text())['split']
        if scan not in allowed_scans(split, ('dev',)):
            raise ValueError('Not an approved development scan')
        prior = Path('.work/runs/neurobolt-replication/development-view')
    else:
        raise ValueError('Unknown data view')
    for src, folder, suffixes in [('EEG', 'EEG_set', ('_eeg.set', '_eeg.fdt')),
                                  ('fMRI_difumo', 'fMRI_difumo64', ('_difumo64_roi.pkl',))]:
        for suffix in suffixes:
            if (Path(root) / folder / (scan + suffix)).resolve() != (prior / src / (scan + suffix)).resolve():
                raise ValueError('Source differs from verified view')
    verify_scan_hashes(scan, prior)
