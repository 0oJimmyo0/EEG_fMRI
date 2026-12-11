"""Fail-closed participant boundaries and shared window indexing."""

import hashlib
import json

import numpy as np


RELEASE_SPLIT = "606675d33a92936de7dad8a3d37747253e075b1b434314e66be706337ae1e33d"


def allowed_scans(split, groups=("train", "dev"), *, release=True):
    groups = tuple(groups)
    if not groups or set(groups) - {"train", "dev"} or len(set(groups)) != len(groups):
        raise ValueError("Only unique train and development groups are authorized")
    if set(split) != {"train", "dev", "test"}:
        raise ValueError("Unexpected split groups")
    people = set()
    for scans in split.values():
        current = {s.split("-", 1)[0] for s in scans}
        if not scans or len(scans) != len(set(scans)) or people & current:
            raise ValueError("Invalid or overlapping participant split")
        people |= current
    if release and fingerprint(split) != RELEASE_SPLIT:
        raise ValueError("Split does not match the locked NeuroBOLT release split")
    return tuple(s for group in groups for s in split[group])


def frame_indices(triggers, samples, history=3200, interval=420):
    if triggers.ndim != 1 or len(triggers) < 2 or not np.allclose(
        np.diff(triggers), interval, atol=2, rtol=0
    ):
        raise ValueError("Irregular scanner triggers")
    return np.flatnonzero((triggers >= history) & (triggers <= samples))


def windows(eeg, ends, length=3200):
    if len(ends) == 0 or np.min(ends) < length or np.max(ends) > eeg.shape[-1]:
        raise ValueError("Window crosses recording bounds")
    return np.stack([eeg[:, end - length:end] for end in ends])


def fingerprint(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def require_config(recorded, expected):
    if fingerprint(recorded) != fingerprint(expected):
        raise ValueError("Cache configuration mismatch")
