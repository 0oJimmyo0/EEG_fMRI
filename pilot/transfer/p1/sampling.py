"""Deterministic paired-supervision allocation sampler for P1.

All allocation decisions use only scan/participant metadata and frozen seeds.
No EEG/BOLD values enter participant, scan, draw or anchor selection.
"""
from __future__ import annotations

import hashlib
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from p1_common import PRIVATE, ROOT, WORKTREE, json_read, t1_modules
from p1_config import (
    ANCHOR_MAX_START,
    BUDGETS,
    DRAWS,
    FOLD_SEED,
    FRAMES_BY_BUDGET_N,
    MAX_WINDOW_FRAMES,
    N_PARTICIPANTS,
    SCAN_COUNT,
    SEED,
    SUPPORT,
    SUPPORT_FRAMES,
)


def load_training_scans():
    """Load only the authorized training role via the verified T1 loader.

    The loader performs its own role/provenance/path/hash preflight before
    decoding arrays.  A temporary manifest is used so no verified manifest is
    overwritten; it is deleted immediately after validation.
    """
    t1_core, t1_data = t1_modules()
    PRIVATE.mkdir(parents=True, exist_ok=True)
    temporary = PRIVATE / f".p1-recheck-{uuid.uuid4().hex}.json"
    try:
        scans, manifest = t1_data.load_training_scans(ROOT, WORKTREE, temporary)
    finally:
        temporary.unlink(missing_ok=True)
    if t1_data.P0_ROLE_MANIFEST_SHA256 != (
        "dc542c4fd490ddb9304e3060a8611cabe709d2770369dbe9fcfdd4e1dc9bc120"
    ):
        raise ValueError("unexpected P0 role manifest revision")
    if len(scans) != SCAN_COUNT or len({s.scan_id for s in scans}) != SCAN_COUNT:
        raise ValueError("unexpected training scan count")
    if len({s.participant for s in scans}) != 12:
        raise ValueError("unexpected training participant count")
    t1_core.validate_scan_contract(scans)
    for scan in scans:
        if scan.role != "train":
            raise PermissionError("P1 accepts only training-role scans")
    return scans, manifest


def scans_by_id(scans: Sequence[Any]) -> dict[str, Any]:
    return {scan.scan_id: scan for scan in scans}


def ordered_folds(scans: Sequence[Any]) -> tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]:
    t1_core, _ = t1_modules()
    ids = tuple(scan.scan_id for scan in sorted(scans, key=lambda s: s.scan_id))
    folds = t1_core.outer_folds(ids, seed=FOLD_SEED)
    if len(folds) != 4:
        raise ValueError("P1 requires four outer folds")
    all_people = {s.participant for s in scans}
    seen_held: set[str] = set()
    by_id = scans_by_id(scans)
    for fit_ids, held_ids in folds:
        fit_people = {by_id[sid].participant for sid in fit_ids}
        held_people = {by_id[sid].participant for sid in held_ids}
        if len(fit_people) != 9 or len(held_people) != 3:
            raise ValueError("unexpected outer fold participant counts")
        if fit_people & held_people:
            raise ValueError("outer fold participant leakage")
        if fit_people | held_people != all_people:
            raise ValueError("outer fold participant partition incomplete")
        if seen_held & held_people:
            raise ValueError("held-out participants repeat across folds")
        seen_held |= held_people
        if len(fit_ids) != len(set(fit_ids)) or len(held_ids) != len(set(held_ids)):
            raise ValueError("duplicate scan in outer fold")
    if seen_held != all_people:
        raise ValueError("outer folds do not cover all participants")
    return folds


def draw_permutation(fold_index: int, draw_index: int,
                     fit_participants: Sequence[str]) -> list[str]:
    if fold_index not in range(4) or draw_index not in range(DRAWS):
        raise ValueError("fold or draw index out of range")
    people = sorted(fit_participants)
    if len(people) != 9 or len(set(people)) != 9:
        raise ValueError("draw permutation requires nine distinct outer-fit participants")
    order = np.random.default_rng([SEED, int(fold_index), int(draw_index)]).permutation(people)
    return [str(x) for x in order.tolist()]


def metadata_scan_choice(outer_fit_scans: Sequence[Any], participant: str) -> str:
    choices = sorted(
        scan.scan_id for scan in outer_fit_scans if scan.participant == participant
    )
    if not choices:
        raise ValueError(f"participant {participant!r} absent from outer-fit scans")
    return choices[0]


def anchor_start(fold_index: int, draw_index: int, participant: str) -> int:
    if not participant:
        raise ValueError("participant must be non-empty")
    digest = hashlib.sha256(
        f"p1-anchor|{SEED}|{fold_index}|{draw_index}|{participant}".encode("utf-8")
    ).digest()
    anchor = int.from_bytes(digest[:8], "big") % (ANCHOR_MAX_START + 1)
    return anchor


def segment_local_bounds(anchor: int, length: int) -> tuple[int, int]:
    if not isinstance(anchor, (int, np.integer)) or not (0 <= int(anchor) <= ANCHOR_MAX_START):
        raise ValueError("anchor frame start outside frozen [0, 21] range")
    if length not in (80, 120, 160, 240, 480):
        raise ValueError(f"unsupported segment length {length}")
    if length > MAX_WINDOW_FRAMES:
        raise ValueError("segment exceeds maximal 480-frame window")
    start = int(anchor) + (MAX_WINDOW_FRAMES - int(length)) // 2
    end = start + int(length)
    if start < 0 or end > SUPPORT_FRAMES:
        raise ValueError("segment leaves the 501-frame common support")
    return start, end


def build_allocation(fold_index: int, draw_index: int, budget: int,
                     n_participants: int, folds: Sequence[Any],
                     scans: Sequence[Any]) -> dict[str, Any]:
    if budget not in BUDGETS:
        raise ValueError(f"unsupported budget {budget}")
    if n_participants not in N_PARTICIPANTS:
        raise ValueError(f"unsupported participant count {n_participants}")
    if fold_index not in range(len(folds)):
        raise ValueError("fold index out of range")
    if draw_index not in range(DRAWS):
        raise ValueError("draw index out of range")
    length = FRAMES_BY_BUDGET_N[budget][n_participants]
    fit_ids, held_ids = folds[fold_index]
    by_id = scans_by_id(scans)
    if any(sid not in by_id for sid in tuple(fit_ids) + tuple(held_ids)):
        raise ValueError("fold references unknown scan")
    fit_scans = [by_id[sid] for sid in fit_ids]
    fit_participants = sorted({scan.participant for scan in fit_scans})
    held_people = {by_id[sid].participant for sid in held_ids}
    if set(fit_participants) & held_people:
        raise ValueError("outer fold fit and held-out participants overlap")
    perm = draw_permutation(fold_index, draw_index, fit_participants)
    selected_people = perm[:n_participants]
    if len(set(selected_people)) != n_participants:
        raise ValueError("selected participants not distinct")
    if set(selected_people) & held_people:
        raise ValueError("selected participant overlaps outer-held-out participant")
    entries = []
    for person in selected_people:
        scan_id = metadata_scan_choice(fit_scans, person)
        scan = by_id[scan_id]
        if scan.participant != person or scan.role != "train":
            raise ValueError("metadata scan choice violates participant/role contract")
        if any(e["scan_id"] == scan_id for e in entries):
            raise ValueError("duplicate scan selected")
        anchor = anchor_start(fold_index, draw_index, person)
        start, end = segment_local_bounds(anchor, length)
        entries.append({
            "participant": person,
            "scan_id": scan_id,
            "anchor_start": anchor,
            "segment_start": start,
            "segment_end": end,
            "length": length,
        })
    total_frames = sum(e["length"] for e in entries)
    if total_frames != budget:
        raise ValueError("allocated fitted target-frame total does not equal budget")
    if len(entries) != n_participants:
        raise ValueError("allocated participant count mismatch")
    if len({e["scan_id"] for e in entries}) != n_participants:
        raise ValueError("allocated scan count mismatch")
    if min(e["segment_start"] for e in entries) < 0:
        raise ValueError("negative segment start")
    if max(e["segment_end"] for e in entries) > SUPPORT_FRAMES:
        raise ValueError("segment end exceeds common support")
    return {
        "fold": int(fold_index),
        "draw": int(draw_index),
        "budget": int(budget),
        "n_participants": int(n_participants),
        "frames_per_participant": int(length),
        "total_fitted_frames": int(total_frames),
        "unique_participants": len({e["participant"] for e in entries}),
        "unique_scans": len({e["scan_id"] for e in entries}),
        "unique_eeg_frames": int(sum(e["length"] for e in entries)),
        "target_duration_seconds": float(total_frames * 2.1),
        "entries": entries,
    }


def allocation_frame_indices(entry: Mapping[str, Any]) -> np.ndarray:
    start = int(entry["segment_start"])
    end = int(entry["segment_end"])
    if not (0 <= start < end <= SUPPORT_FRAMES):
        raise ValueError("invalid allocation segment bounds")
    if end - start != int(entry["length"]):
        raise ValueError("segment length mismatch")
    return SUPPORT[start:end]


def config_id(fold: int, draw: int, budget: int, n: int, family: str) -> str:
    return f"f{fold}-d{draw}-b{budget}-n{n}-{family}"
