"""Fail-closed P0 role and grouped-fold checks, before any scan read."""

import numpy as np


def participant(scan):
    if not isinstance(scan, str) or not scan.startswith("sub") or "-scan" not in scan:
        raise ValueError("Malformed scan key")
    return scan.split("-", 1)[0]


def roles(split):
    if set(split) != {"train", "dev", "test"}:
        raise ValueError("Unexpected split keys")
    result = {}
    seen = set()
    for role in ("train", "dev", "test"):
        scans = split[role]
        if not isinstance(scans, list) or not scans or len(scans) != len(set(scans)):
            raise ValueError("Empty or duplicate role scans")
        people = {participant(scan) for scan in scans}
        if seen & people:
            raise ValueError("Participants overlap roles")
        seen |= people
        result[role] = frozenset(scans)
    if len(result["train"]) != 15 or len({participant(s) for s in result["train"]}) != 12:
        raise ValueError("Unexpected original training partition")
    if len(result["dev"]) != 6 or len({participant(s) for s in result["dev"]}) != 5:
        raise ValueError("Unexpected development partition")
    if len(result["test"]) != 8 or len({participant(s) for s in result["test"]}) != 5:
        raise ValueError("Unexpected locked test partition")
    return result


def require_scans(requested, role, allowed):
    if role not in ("train", "dev"):
        raise ValueError("P0 cannot read locked test scans")
    rows = tuple(requested)
    if len(rows) != len(set(rows)) or not rows or not set(rows) <= allowed[role]:
        raise ValueError("Scan is duplicate, unauthorized, or in the wrong role")
    return rows


def folds(split):
    allowed = roles(split)
    train_scans = tuple(split["train"])
    people = sorted({participant(scan) for scan in train_scans})
    order = np.random.default_rng(42).permutation(people).tolist()
    result = []
    validation_people = []
    for i in range(4):
        held = frozenset(order[i * 3:(i + 1) * 3])
        val = tuple(s for s in train_scans if participant(s) in held)
        fit = tuple(s for s in train_scans if participant(s) not in held)
        require_scans(fit, "train", allowed)
        require_scans(val, "train", allowed)
        if {participant(s) for s in fit} & {participant(s) for s in val}:
            raise ValueError("Participant leakage")
        result.append((fit, val))
        validation_people.extend(held)
    if len(validation_people) != 12 or len(set(validation_people)) != 12:
        raise ValueError("Each calibration participant must validate exactly once")
    return tuple(result)
