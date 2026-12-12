"""Metadata-only scaling membership checks; no data loading or authorization grant."""
import numpy as np
from protocol import allowed_scans


def nested_people(split):
    scans = allowed_scans(split, ('train',))
    people = sorted({s.split('-', 1)[0] for s in scans})
    if len(people) != 12 or len(scans) != 15:
        raise ValueError('Unexpected original training partition')
    rng = np.random.default_rng(42)
    first = list(rng.choice(people, 4, replace=False))
    remaining = [p for p in people if p not in first]
    next_four = list(rng.choice(remaining, 4, replace=False))
    return {4: frozenset(first), 8: frozenset(first + next_four), 12: frozenset(people)}


def validate_scaling(split, draw, train, validation, *, budget, refit=False):
    """Check participant coverage and separation; caller must separately enforce approval."""
    if budget not in (4, 8, 12):
        raise ValueError('Unsupported participant budget')
    authorized = set(allowed_scans(split, ('train',)))
    people = nested_people(split)[budget]
    expected = {s for s in authorized if s.split('-', 1)[0] in people}
    groups = [tuple(draw), tuple(train), tuple(validation)]
    if any(len(group) != len(set(group)) for group in groups):
        raise ValueError('Duplicate scan')
    draw, train, validation = map(set, groups)
    if not train or draw != expected or train | validation != draw or train & validation:
        raise ValueError('Wrong participants, incomplete coverage, or unauthorized scans')
    train_people = {s.split('-', 1)[0] for s in train}
    val_people = {s.split('-', 1)[0] for s in validation}
    if train_people & val_people:
        raise ValueError('Participant leakage')
    if (refit and validation) or (not refit and len(val_people) != budget // 4):
        raise ValueError('Incorrect validation size or refit partition')
    return frozenset(draw)


def validate_folds(split, draw, folds, *, budget):
    if len(folds) != 4:
        raise ValueError('Exactly four folds required')
    all_validation = []
    for train, validation in folds:
        validate_scaling(split, draw, train, validation, budget=budget)
        all_validation.extend({s.split('-', 1)[0] for s in validation})
    if len(all_validation) != budget or len(set(all_validation)) != budget:
        raise ValueError('Each participant must be held out once')


def expected_validation_groups(split):
    people = sorted(nested_people(split)[12])
    shuffled = np.random.default_rng(42).permutation(people).tolist()
    return tuple(frozenset(shuffled[3*i:3*i+3]) for i in range(4))
