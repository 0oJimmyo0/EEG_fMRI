"""Fail-closed scan membership checks for the NeuroBOLT bridge.

This module validates metadata only. Call it before opening any scan file.
"""
import numpy as np
from protocol import allowed_scans


def validate_calibration(split, draw_scans, train_scans, validation_scans, *, refit=False):
    authorized = set(allowed_scans(split, ("train",)))
    draw = tuple(draw_scans)
    train = tuple(train_scans)
    val = tuple(validation_scans)
    for group in (draw, train) + (() if refit else (val,)):
        if not group or len(set(group)) != len(group):
            raise ValueError("Empty or duplicate scan list")
        if not set(group) <= authorized:
            raise ValueError("Scan outside authorized calibration partition")
    if len({s.split('-', 1)[0] for s in draw}) != 4:
        raise ValueError("Expected exactly four calibration participants")
    people = {s.split('-', 1)[0] for s in draw}
    all_people = sorted({s.split('-', 1)[0] for s in authorized})
    expected_people = set(np.random.default_rng(42).choice(all_people, 4, replace=False))
    if people != expected_people:
        raise ValueError("Only the first historical calibration draw is permitted")
    if refit and val:
        raise ValueError("Refit must not use validation scans")
    if not refit and len({s.split('-', 1)[0] for s in val}) != 1:
        raise ValueError("Validation must contain exactly one calibration participant")
    if set(draw) != {s for s in authorized if s.split('-', 1)[0] in people}:
        raise ValueError("Calibration draw must contain every scan of selected participants")
    if set(train) | set(val) != set(draw) or set(train) & set(val):
        raise ValueError("Training and validation must partition the calibration draw")
    if {s.split('-', 1)[0] for s in train} & {s.split('-', 1)[0] for s in val}:
        raise ValueError("Participant leakage between training and validation")
    return frozenset(draw)


def require_scan(scan, permitted):
    if scan not in permitted:
        raise ValueError("Scan outside explicit allowlist")


def validate_rows(split, draw, rows, *, refit=False):
    """Validate spreadsheet rows before any scan loader is called."""
    if any(set(row) != {'scan', 'role'} or row['role'] not in ('train', 'val') for row in rows):
        raise ValueError('Only explicitly labelled train and validation rows are permitted')
    scans = [row['scan'] for row in rows]
    if len(scans) != len(set(scans)):
        raise ValueError('Duplicate scan row')
    train = [r['scan'] for r in rows if r['role'] == 'train']
    val = [r['scan'] for r in rows if r['role'] == 'val']
    return validate_calibration(split, draw, train, val, refit=refit)


def require_calibration_view(root, permitted):
    """Reject data roots containing anything beyond the authorized view."""
    from pathlib import Path
    root = Path(root)
    if not root.is_dir() or {p.name for p in root.iterdir()} != {'EEG', 'fMRI_difumo'}:
        raise ValueError('Expected a dedicated calibration-only data view')
    expected = {
        'EEG': {s + suffix for s in permitted for suffix in ('_eeg.set', '_eeg.fdt')},
        'fMRI_difumo': {s + '_difumo64_roi.pkl' for s in permitted},
    }
    for folder, names in expected.items():
        paths = list((root / folder).iterdir())
        if {p.name for p in paths} != names or any(not p.is_symlink() or not p.is_file() or p.resolve().name != p.name for p in paths):
            raise ValueError('Unexpected or missing entries in calibration-only view')


def verify_scan_hashes(scan, root):
    """Recheck publisher hashes after allowlist approval and before signal loading."""
    import hashlib
    import json
    from pathlib import Path
    metadata = json.loads(Path('.work/data/neurobolt-release.json').read_text())
    if metadata.get('sha') != 'dcec0d2c7fb2e8902b54f5b0245e847667937ea4':
        raise ValueError('Unexpected data release revision')
    files = {x['rfilename']: x for x in metadata['siblings']}
    for release_folder, local_folder, suffix in (
        ('EEG_set', 'EEG', '_eeg.set'), ('EEG_set', 'EEG', '_eeg.fdt'),
        ('fMRI_difumo64', 'fMRI_difumo', '_difumo64_roi.pkl'),
    ):
        path = Path(root) / local_folder / (scan + suffix)
        key = f'{release_folder}/{scan}{suffix}'
        with path.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual != files[key]['lfs']['sha256']:
            raise ValueError('Authorized scan failed release checksum')


def validate_manifest_rows(manifest, rows, *, refit=False):
    """Dispatch only explicitly scoped manifests; the four-person path stays unchanged."""
    if set(manifest) == {'split', 'draw'}:
        return validate_rows(manifest['split'], manifest['draw'], rows, refit=refit)
    if set(manifest) != {'split', 'draw', 'authorization'} or manifest['authorization'] != {
        'participant_budget': 12, 'scan_budget': 15, 'gpu_hours': 3,
        'scope': 'neurobolt-native-scaling', 'approved': True,
    }:
        raise ValueError('Missing or unexpected scaling authorization')
    if any(set(row) != {'scan', 'role'} or row['role'] not in ('train', 'val') for row in rows):
        raise ValueError('Invalid scan role')
    from scaling_guard import validate_scaling, expected_validation_groups
    if not refit:
        held = frozenset(r['scan'].split('-', 1)[0] for r in rows if r['role'] == 'val')
        if held not in expected_validation_groups(manifest['split']):
            raise ValueError('Validation group differs from prespecified folds')
    return validate_scaling(manifest['split'], manifest['draw'],
                            [r['scan'] for r in rows if r['role'] == 'train'],
                            [r['scan'] for r in rows if r['role'] == 'val'],
                            budget=12, refit=refit)
