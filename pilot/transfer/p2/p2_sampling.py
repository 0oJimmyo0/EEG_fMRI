"""Frozen P2-B/P2-C allocation samplers and allocation audits.

P2-B reuses the exact P1 allocations.  P2-C adds nine balanced, nested draws
per outer fold with metadata-only scan choice and a common deterministic start
quantile across segment lengths.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any, Mapping, Sequence

import numpy as np

from p2_common import p1_modules
from p2_config import (
    BUDGETS,
    FRAMES_BY_BUDGET_N,
    MAX_WINDOW_FRAMES,
    N_PARTICIPANTS,
    P2C_DRAWS,
    P2C_N3_APPEARANCES,
    P2C_N6_APPEARANCES,
    P2B_INNER_FOLDS,
    SEED,
    SUPPORT,
    SUPPORT_FRAMES,
    TR_SECONDS,
)


def p1_build_allocation(fold_index: int, draw_index: int, budget: int,
                        n_participants: int, folds: Sequence[Any],
                        scans: Sequence[Any]) -> dict[str, Any]:
    _, p1_sampling = p1_modules()
    return p1_sampling.build_allocation(
        fold_index, draw_index, budget, n_participants, folds, scans
    )


def allocation_frame_indices(entry: Mapping[str, Any]) -> np.ndarray:
    start = int(entry["segment_start"])
    end = int(entry["segment_end"])
    if not (0 <= start < end <= SUPPORT_FRAMES):
        raise ValueError("invalid allocation segment bounds")
    if end - start != int(entry["length"]):
        raise ValueError("segment length mismatch")
    return SUPPORT[start:end]


def p2b_config_id(fold: int, draw: int, budget: int, n: int, family: str) -> str:
    return f"p2b-f{fold}-d{draw}-b{budget}-n{n}-{family}"


def p2b_fixed_config_id(fold: int, draw: int, budget: int, n: int,
                        family: str, alpha: float) -> str:
    return f"p2b-fa-f{fold}-d{draw}-b{budget}-n{n}-{family}-a{alpha:g}"


def p2c_config_id(fold: int, draw: int, budget: int, n: int, family: str) -> str:
    return f"p2c-f{fold}-d{draw}-b{budget}-n{n}-{family}"


def deterministic_seed(*parts: Any) -> int:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _participant_order(fold_index: int, people: Sequence[str]) -> list[str]:
    ordered = sorted(people)
    if len(ordered) != 9 or len(set(ordered)) != 9:
        raise ValueError("P2-C requires nine distinct outer-fit participants")
    seed = deterministic_seed("p2c-order", SEED, int(fold_index))
    perm = np.random.default_rng(seed).permutation(ordered)
    return [str(x) for x in perm.tolist()]


def p2c_participants(fold_index: int, draw_index: int, n_participants: int,
                     fit_participants: Sequence[str]) -> list[str]:
    """Balanced nested participant subsets for one P2-C draw.

    For positions 0..8 in a fold-specific permutation, draw d uses the N=3
    positions d, d+3, d+6 and the N=6 superset additionally d+1, d+4, d+7
    (modulo 9).  Thus every participant appears in exactly 3 N=3 draws and 6
    N=6 draws, and the subsets are nested N=3 < N=6 < N=9.
    """
    if fold_index not in range(4):
        raise ValueError("fold index out of range")
    if draw_index not in range(P2C_DRAWS):
        raise ValueError("P2-C draw index out of range")
    if n_participants not in N_PARTICIPANTS:
        raise ValueError(f"unsupported participant count {n_participants}")
    order = _participant_order(fold_index, fit_participants)
    d = int(draw_index)
    positions3 = [d % 9, (d + 3) % 9, (d + 6) % 9]
    positions6 = positions3 + [(d + 1) % 9, (d + 4) % 9, (d + 7) % 9]
    if n_participants == 3:
        positions = positions3
    elif n_participants == 6:
        positions = positions6
    else:
        positions = list(range(9))
    selected = [order[p] for p in positions]
    if len(set(selected)) != n_participants:
        raise ValueError("P2-C participant subset is not distinct")
    return sorted(selected)


def p2c_start_quantile(fold_index: int, draw_index: int, participant: str) -> float:
    if not participant:
        raise ValueError("participant must be non-empty")
    digest = hashlib.sha256(
        f"p2c-start|{SEED}|{fold_index}|{draw_index}|{participant}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def p2c_segment_bounds(fold_index: int, draw_index: int, participant: str,
                       length: int) -> tuple[int, int]:
    if length not in (80, 120, 160, 240, 480):
        raise ValueError(f"unsupported segment length {length}")
    q = p2c_start_quantile(fold_index, draw_index, participant)
    start = int(math.floor(q * (SUPPORT_FRAMES - int(length))))
    end = start + int(length)
    if start < 0 or end > SUPPORT_FRAMES:
        raise ValueError("P2-C segment leaves the 501-frame common support")
    return start, end


def metadata_scan_choice(outer_fit_scans: Sequence[Any], participant: str) -> str:
    choices = sorted(
        scan.scan_id for scan in outer_fit_scans if scan.participant == participant
    )
    if not choices:
        raise ValueError(f"participant {participant!r} absent from outer-fit scans")
    return choices[0]


def build_p2c_allocation(fold_index: int, draw_index: int, budget: int,
                         n_participants: int, folds: Sequence[Any],
                         scans: Sequence[Any]) -> dict[str, Any]:
    if budget not in BUDGETS:
        raise ValueError(f"unsupported budget {budget}")
    if n_participants not in N_PARTICIPANTS:
        raise ValueError(f"unsupported participant count {n_participants}")
    if fold_index not in range(len(folds)):
        raise ValueError("fold index out of range")
    if draw_index not in range(P2C_DRAWS):
        raise ValueError("P2-C draw index out of range")
    length = FRAMES_BY_BUDGET_N[budget][n_participants]
    fit_ids, held_ids = folds[fold_index]
    by_id = {scan.scan_id: scan for scan in scans}
    if any(sid not in by_id for sid in tuple(fit_ids) + tuple(held_ids)):
        raise ValueError("fold references unknown scan")
    fit_scans = [by_id[sid] for sid in fit_ids]
    fit_participants = sorted({scan.participant for scan in fit_scans})
    held_people = {by_id[sid].participant for sid in held_ids}
    if set(fit_participants) & held_people:
        raise ValueError("outer fold fit and held-out participants overlap")
    selected_people = p2c_participants(
        fold_index, draw_index, n_participants, fit_participants
    )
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
        start, end = p2c_segment_bounds(fold_index, draw_index, person, length)
        entries.append({
            "participant": person,
            "scan_id": scan_id,
            "start_quantile": p2c_start_quantile(fold_index, draw_index, person),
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
        "suite": "p2c",
        "fold": int(fold_index),
        "draw": int(draw_index),
        "budget": int(budget),
        "n_participants": int(n_participants),
        "frames_per_participant": int(length),
        "total_fitted_frames": int(total_frames),
        "unique_participants": len({e["participant"] for e in entries}),
        "unique_scans": len({e["scan_id"] for e in entries}),
        "unique_target_frames": int(total_frames),
        "unique_eeg_frames": int(total_frames),
        "target_duration_seconds": float(total_frames * TR_SECONDS),
        "entries": entries,
    }


def p2b_inner_folds(allocation: Mapping[str, Any], fold_index: int,
                    draw_index: int) -> list[tuple[tuple[str, ...], tuple[str, ...]]]:
    """Deterministic three participant-grouped inner folds with exact sizes."""
    people = sorted(e["participant"] for e in allocation["entries"])
    n = len(people)
    if n not in N_PARTICIPANTS or len(set(people)) != n:
        raise ValueError("unexpected allocated participant set for inner selection")
    if n % P2B_INNER_FOLDS != 0:
        raise ValueError("inner three-fold split requires N divisible by three")
    order = np.random.default_rng(
        deterministic_seed("p2b-inner3", SEED, int(fold_index), int(draw_index),
                           int(allocation["budget"]), int(n))
    ).permutation(people)
    order = [str(x) for x in order.tolist()]
    size = n // P2B_INNER_FOLDS
    folds = []
    for k in range(P2B_INNER_FOLDS):
        val = tuple(order[k * size:(k + 1) * size])
        fit = tuple(p for p in people if p not in set(val))
        if len(val) != size or len(fit) != n - size:
            raise ValueError("inner fold size mismatch")
        if set(fit) & set(val):
            raise ValueError("inner participant leakage")
        if set(fit) | set(val) != set(people):
            raise ValueError("inner participant partition incomplete")
        folds.append((fit, val))
    return folds


def waveform_coverage(allocation: Mapping[str, Any]) -> dict[str, Any]:
    """Audit actual EEG waveform support implied by the frozen endpoints.

    Each target frame uses the official 16-s, 200-Hz EEG window ending at its
    trigger (3200 samples).  Consecutive TR frames advance by 420 samples, so L
    contiguous target frames cover 3200+(L-1)*420 samples = 16+(L-1)*2.1 s.
    """
    per_entry = []
    total_samples = 0
    total_seconds = 0.0
    total_target_seconds = 0.0
    for entry in allocation["entries"]:
        length = int(entry["length"])
        samples = 3200 + (length - 1) * 420
        seconds = samples / 200.0
        target_seconds = length * TR_SECONDS
        per_entry.append({
            "participant": entry["participant"],
            "target_frames": length,
            "target_duration_seconds": float(target_seconds),
            "waveform_samples": int(samples),
            "waveform_seconds": float(seconds),
            "window_samples": 3200,
            "trigger_step_samples": 420,
        })
        total_samples += samples
        total_seconds += seconds
        total_target_seconds += target_seconds
    budget = int(allocation["budget"])
    unique_target_frames = int(sum(int(e["length"]) for e in allocation["entries"]))
    if unique_target_frames != budget:
        raise ValueError("target-frame budget mismatch in waveform audit")
    return {
        "target_frame_budget": budget,
        "unique_target_frames": unique_target_frames,
        "target_duration_seconds_total": float(total_target_seconds),
        "unique_waveform_samples_total": int(total_samples),
        "unique_waveform_seconds_total": float(total_seconds),
        "nominal_contiguous_seconds_formula": "N*16 + (B-N)*2.1",
        "nominal_contiguous_seconds_total": float(
            len(per_entry) * 16.0 + (budget - len(per_entry)) * TR_SECONDS
        ),
        "per_participant": per_entry,
        "notes": {
            "unique_eeg_frames_p1_field": "P1 stores the target-frame budget here, not raw EEG samples",
            "preprocessing_support": "3200-sample (16 s) EEG window ending at each BOLD trigger",
            "acquisition_target_duration": "L*2.1 s of BOLD targets; EEG history adds 16 s per participant",
        },
    }


def verify_p2c_balance(folds: Sequence[Any], scans: Sequence[Any]) -> dict[str, Any]:
    by_id = {scan.scan_id: scan for scan in scans}
    global3: dict[str, int] = {}
    global6: dict[str, int] = {}
    per_fold: dict[str, dict[str, Any]] = {}
    nested_checks = 0
    segment_checks = 0
    for fi in range(len(folds)):
        fit_ids, _ = folds[fi]
        fit_people = sorted({by_id[sid].participant for sid in fit_ids})
        counts3: dict[str, int] = {p: 0 for p in fit_people}
        counts6: dict[str, int] = {p: 0 for p in fit_people}
        for di in range(P2C_DRAWS):
            subsets = {
                n: p2c_participants(fi, di, n, fit_people) for n in N_PARTICIPANTS
            }
            if not set(subsets[3]).issubset(subsets[6]):
                raise ValueError("P2-C N=3 subset is not nested in N=6")
            if not set(subsets[6]).issubset(subsets[9]):
                raise ValueError("P2-C N=6 subset is not nested in N=9")
            nested_checks += 1
            for person in subsets[3]:
                counts3[person] += 1
                global3[person] = global3.get(person, 0) + 1
            for person in subsets[6]:
                counts6[person] += 1
                global6[person] = global6.get(person, 0) + 1
            for budget in BUDGETS:
                for n in N_PARTICIPANTS:
                    alloc = build_p2c_allocation(fi, di, budget, n, folds, scans)
                    for entry in alloc["entries"]:
                        person = entry["participant"]
                        length = entry["length"]
                        start, end = entry["segment_start"], entry["segment_end"]
                        if not (0 <= start < end <= SUPPORT_FRAMES):
                            raise ValueError("P2-C segment bounds invalid")
                        if end - start != length:
                            raise ValueError("P2-C segment length mismatch")
                        for other_len in (80, 120, 160, 240, 480):
                            if other_len <= length:
                                continue
                            os_, oe_ = p2c_segment_bounds(fi, di, person, other_len)
                            if not (os_ <= start and end <= oe_):
                                raise ValueError("P2-C segments are not temporally nested")
                            segment_checks += 1
        if any(v != P2C_N3_APPEARANCES for v in counts3.values()):
            raise ValueError("P2-C N=3 per-fold participant balance failed")
        if any(v != P2C_N6_APPEARANCES for v in counts6.values()):
            raise ValueError("P2-C N=6 per-fold participant balance failed")
        per_fold[str(fi)] = {
            "outer_fit_participants": len(fit_people),
            "n3_counts": counts3,
            "n6_counts": counts6,
        }
    return {
        "per_fold": per_fold,
        "global_n3_counts": global3,
        "global_n6_counts": global6,
        "n3_expected_per_fold": P2C_N3_APPEARANCES,
        "n6_expected_per_fold": P2C_N6_APPEARANCES,
        "nested_draw_checks": nested_checks,
        "temporal_nesting_checks": segment_checks,
    }
