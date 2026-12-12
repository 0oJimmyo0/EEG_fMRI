"""Fail-closed checks, performed before a training or evaluation cache is opened."""
import hashlib
import re
from pathlib import Path

import numpy as np


def participant(scan):
    match = re.fullmatch(r'(sub\d+)-scan\d+', scan)
    if match is None:
        raise ValueError('Invalid scan identifier')
    return match.group(1)


def check_rows(manifest, rows, stage):
    if stage not in ('train', 'validation', 'development'):
        raise ValueError('Unknown access stage')
    permitted = manifest['roles']['development' if stage == 'development' else 'calibration']
    if len(set(permitted)) != len(permitted) or len(set(rows)) != len(rows) or not set(rows) <= set(permitted):
        raise ValueError('Duplicate or unauthorized scan')
    if set(manifest['roles']['calibration']) & set(manifest['roles']['development']):
        raise ValueError('Role overlap')
    if {participant(s) for s in manifest['roles']['calibration']} & {participant(s) for s in manifest['roles']['development']}:
        raise ValueError('Participant overlap')


def check_fold(manifest, train, val):
    check_rows(manifest, train, 'train')
    check_rows(manifest, val, 'validation')
    if set(train) | set(val) != set(manifest['roles']['calibration']) or set(train) & set(val):
        raise ValueError('Incomplete or overlapping fold')
    if {participant(s) for s in train} & {participant(s) for s in val}:
        raise ValueError('Participant overlap in fold')


def checked_cache(path, expected_hash):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    if h.hexdigest() != expected_hash:
        raise ValueError('Cache checksum mismatch')
    return np.load(path, allow_pickle=False)


def check_samples(frames, triggers, expected_frames, expected_triggers, labels, expected_labels):
    if list(labels) != list(expected_labels) or len(set(labels)) != 64:
        raise ValueError('ROI ordering mismatch')
    if (len(np.unique(frames)) != len(frames) or not np.array_equal(frames, expected_frames)
            or not np.array_equal(triggers, expected_triggers) or np.any(np.diff(frames) <= 0)
            or np.any(np.diff(triggers) <= 0)):
        raise ValueError('Duplicate or misaligned sample')
