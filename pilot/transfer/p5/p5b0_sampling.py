"""Frozen P5-B0 sampling design: four discovery universes, full-support
placement, affine-plane BIBD N=3/N=9 allocations and matched inner partitions.

Exact seed serialization follows the approved P5-A protocol: UTF-8
pipe-joined payloads, SHA-256 first 8 bytes big-endian uint64, then
np.random.default_rng(seed).permutation.  No target/outcome values are used.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
from typing import Any, Mapping, Sequence

import numpy as np

from p5b0_config import (
    ALLOCATION_POLICY,
    ALPHAS_NORMALIZED,
    ARM_A,
    ARM_CF,
    ARMS,
    BIBD,
    BUDGETS,
    DISCOVERY_PARTICIPANTS,
    DISCOVERY_SCANS,
    DRAWS,
    EXPECTED_ARM_A_CONFIGS,
    EXPECTED_ARM_CF_CONFIGS,
    EXPECTED_CANONICAL_ALLOCATIONS,
    EXPECTED_DATASET_FAMILY,
    EXPECTED_INNER_PARTITIONS,
    EXPECTED_OUTER_FITS,
    FAMILIES,
    FOLD_SEED,
    FRAMES_BY_BUDGET_N,
    N_PARTICIPANTS,
    PLACEMENT,
    SEED,
    SUPPORT_FRAMES,
    TOLERANCES,
    UNIVERSES,
)

SCAN_RE = re.compile(r"^(sub[^-]+)-scan")


def participant(scan_id: str) -> str:
    match = SCAN_RE.match(str(scan_id))
    if match is None:
        raise ValueError(f"malformed scan identity: {scan_id!r}")
    return match.group(1)


def deterministic_seed(*parts: Any) -> int:
    """SHA-256 first 8 bytes big-endian integer for pipe-joined UTF-8 parts."""
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def ordered_folds(scans: Sequence[Any]) -> list[tuple[tuple[str, ...], tuple[str, ...]]]:
    """Reproduce P3 ordered_folds: sorted scan IDs + RNG(42) participant order."""
    scan_ids = tuple(sorted(str(s.scan_id) for s in scans))
    if len(scan_ids) != DISCOVERY_SCANS or len(set(scan_ids)) != DISCOVERY_SCANS:
        raise ValueError("P5-B0 requires 15 distinct training scans")
    by_id = {str(s.scan_id): s for s in scans}
    people = sorted({participant(sid) for sid in scan_ids})
    if len(people) != DISCOVERY_PARTICIPANTS or len({str(s.participant) for s in scans}) != DISCOVERY_PARTICIPANTS:
        raise ValueError("P5-B0 requires 12 distinct discovery participants")
    if any(by_id[sid].role != "train" for sid in scan_ids):
        raise PermissionError("P5-B0 sampling accepts training-role scans only")
    order = np.random.default_rng(FOLD_SEED).permutation(people).tolist()
    folds: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
    seen_held: set[str] = set()
    for i in range(UNIVERSES):
        held_people = set(order[i * 3:(i + 1) * 3])
        if len(held_people) != 3 or seen_held & held_people:
            raise ValueError("invalid outer fold participant partition")
        seen_held |= held_people
        fit_ids = tuple(sid for sid in scan_ids if participant(sid) not in held_people)
        held_ids = tuple(sid for sid in scan_ids if participant(sid) in held_people)
        fit_people = {participant(sid) for sid in fit_ids}
        if len(fit_people) != 9 or fit_people & held_people:
            raise ValueError("outer fold fit/held participant mismatch")
        if len(fit_ids) != len(set(fit_ids)) or len(held_ids) != len(set(held_ids)):
            raise ValueError("duplicate scan in outer fold")
        folds.append((fit_ids, held_ids))
    if seen_held != set(people):
        raise ValueError("outer folds do not cover all discovery participants")
    return folds


def fold_order(universe: int, universe_people: Sequence[str]) -> list[str]:
    people = sorted(str(p) for p in universe_people)
    if int(universe) not in range(UNIVERSES):
        raise ValueError("universe index out of range")
    if len(people) != 9 or len(set(people)) != 9:
        raise ValueError("BIBD requires nine distinct universe participants")
    seed = deterministic_seed("p5-fold-order", SEED, int(universe))
    return [str(x) for x in np.random.default_rng(seed).permutation(people).tolist()]


def bibd_blocks(universe: int, universe_people: Sequence[str]) -> list[list[str]]:
    """AG(2,3) affine-plane 2-(9,3,1) blocks mapped by seeded participant order."""
    order = fold_order(universe, universe_people)
    blocks: list[list[str]] = []
    for m in range(3):
        for b in range(3):
            points = [3 * x + ((m * x + b) % 3) for x in range(3)]
            blocks.append(sorted(order[i] for i in points))
    for c in range(3):
        points = [3 * c + y for y in range(3)]
        blocks.append(sorted(order[i] for i in points))
    if len(blocks) != int(BIBD["block_count"]):
        raise ValueError("BIBD block count mismatch")
    return blocks


def verify_bibd(blocks: Sequence[Sequence[str]], universe_people: Sequence[str]) -> dict[str, int]:
    people = set(str(p) for p in universe_people)
    if len(people) != 9:
        raise ValueError("BIBD requires nine participants")
    if len(blocks) != int(BIBD["block_count"]):
        raise ValueError("unexpected BIBD block count")
    seen: set[tuple[str, ...]] = set()
    appearances = {p: 0 for p in people}
    pairs: dict[tuple[str, str], int] = {}
    for block in blocks:
        if len(block) != int(BIBD["block_size"]) or len(set(block)) != int(BIBD["block_size"]) or not set(block) <= people:
            raise ValueError("invalid BIBD block")
        key = tuple(sorted(block))
        if key in seen:
            raise ValueError("duplicate BIBD block")
        seen.add(key)
        for p in key:
            appearances[p] += 1
        for pair in itertools.combinations(key, 2):
            pairs[pair] = pairs.get(pair, 0) + 1
    if any(v != int(BIBD["appearances"]) for v in appearances.values()):
        raise ValueError("BIBD appearance balance failed")
    expected_pairs = set(itertools.combinations(sorted(people), 2))
    if set(pairs) != expected_pairs or any(pairs[p] != int(BIBD["pair_cooccurrences"]) for p in expected_pairs):
        raise ValueError("BIBD pair coverage balance failed")
    return {
        "block_count": len(seen),
        "block_size": int(BIBD["block_size"]),
        "appearance_min": min(appearances.values()),
        "appearance_max": max(appearances.values()),
        "pair_count": len(expected_pairs),
        "pair_cooccurrence_min": min(pairs.values()),
        "pair_cooccurrence_max": max(pairs.values()),
    }


def start_quantile(universe: int, draw: int, person: str) -> float:
    if not str(person):
        raise ValueError("participant must be non-empty")
    payload = f"p5-start|{SEED}|{int(universe)}|{int(draw)}|{person}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def segment_bounds(universe: int, draw: int, person: str, length: int) -> tuple[int, int]:
    length = int(length)
    if length not in (80, 160, 240, 480):
        raise ValueError("unsupported segment length")
    q = start_quantile(universe, draw, person)
    start = int(math.floor(q * (SUPPORT_FRAMES - length + 1)))
    end = start + length
    if start < 0 or end > SUPPORT_FRAMES:
        raise ValueError("segment leaves 501-frame common support")
    return start, end


def inner_fold_partitions(participants: Sequence[str]) -> list[tuple[tuple[str, ...], tuple[str, ...]]]:
    ordered = sorted(str(p) for p in participants)
    n = len(ordered)
    if len(set(ordered)) != n or n not in (3, 9):
        raise ValueError("inner partitions require 3 or 9 distinct participants")
    seed = deterministic_seed("p5-inner3", SEED, *ordered)
    order = [str(x) for x in np.random.default_rng(seed).permutation(ordered).tolist()]
    size = n // 3
    folds: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
    for k in range(3):
        val = tuple(order[k * size:(k + 1) * size])
        fit = tuple(p for p in order if p not in set(val))
        if len(val) != size or len(fit) != n - size or set(fit) & set(val) or set(fit) | set(val) != set(ordered):
            raise ValueError("invalid inner participant partition")
        folds.append((tuple(sorted(fit)), tuple(sorted(val))))
    return folds


def metadata_scan_choice(universe_scans: Sequence[Any], person: str) -> str:
    choices = sorted(str(s.scan_id) for s in universe_scans if str(s.participant) == str(person))
    if len(choices) < 1:
        raise ValueError("participant absent from universe scans")
    return choices[0]


def allocation_id(universe: int, draw: int, budget: int, n: int) -> str:
    return f"p5b0-u{int(universe)}-d{int(draw):02d}-b{int(budget)}-n{int(n)}"


def build_allocation(
    universe: int,
    draw: int,
    budget: int,
    n_participants: int,
    folds: Sequence[Any],
    scans: Sequence[Any],
) -> dict[str, Any]:
    if int(universe) not in range(UNIVERSES) or len(folds) != UNIVERSES:
        raise ValueError("universe index/range mismatch")
    if int(draw) not in range(DRAWS):
        raise ValueError("draw index out of range")
    if int(budget) not in BUDGETS:
        raise ValueError("unsupported budget")
    if int(n_participants) not in N_PARTICIPANTS:
        raise ValueError("unsupported participant count")
    by_id = {str(s.scan_id): s for s in scans}
    fit_ids, held_ids = folds[int(universe)]
    if any(sid not in by_id for sid in tuple(fit_ids) + tuple(held_ids)):
        raise ValueError("fold references unknown scan")
    fit_scans = [by_id[sid] for sid in fit_ids]
    held_people = {participant(sid) for sid in held_ids}
    universe_people = sorted({str(s.participant) for s in fit_scans})
    if len(universe_people) != 9 or set(universe_people) & held_people:
        raise ValueError("invalid universe participant composition")
    if int(n_participants) == 9:
        selected = universe_people
    else:
        selected = sorted(bibd_blocks(int(universe), universe_people)[int(draw)])
    if len(selected) != int(n_participants) or len(set(selected)) != int(n_participants):
        raise ValueError("selected participant count mismatch")
    if set(selected) & held_people:
        raise ValueError("selected participant overlaps held-out discovery participant")
    length = int(FRAMES_BY_BUDGET_N[int(budget)][int(n_participants)])
    entries = []
    for person in sorted(selected):
        scan_id = metadata_scan_choice(fit_scans, person)
        scan = by_id[scan_id]
        if str(scan.participant) != person or getattr(scan, "role", None) != "train":
            raise PermissionError("allocation scan violates training-role contract")
        if any(e["scan_id"] == scan_id for e in entries):
            raise ValueError("duplicate scan selected in allocation")
        start, end = segment_bounds(int(universe), int(draw), person, length)
        entries.append({
            "participant": person,
            "scan_id": scan_id,
            "start_quantile": float(start_quantile(int(universe), int(draw), person)),
            "segment_start": int(start),
            "segment_end": int(end),
            "length": int(length),
        })
    total = sum(int(e["length"]) for e in entries)
    if total != int(budget):
        raise ValueError("allocation token total does not equal budget")
    if len({e["scan_id"] for e in entries}) != int(n_participants):
        raise ValueError("allocation scan count mismatch")
    if min(int(e["segment_start"]) for e in entries) < 0 or max(int(e["segment_end"]) for e in entries) > SUPPORT_FRAMES:
        raise ValueError("allocation segment bounds invalid")
    return {
        "schema": "p5b0-allocation-v1",
        "allocation_id": allocation_id(int(universe), int(draw), int(budget), int(n_participants)),
        "universe": int(universe),
        "draw": int(draw),
        "budget": int(budget),
        "n_participants": int(n_participants),
        "placement": PLACEMENT,
        "allocation_policy": ALLOCATION_POLICY,
        "frames_per_participant": int(length),
        "total_fitted_frames": int(total),
        "unique_target_frames": int(total),
        "entries": entries,
    }


def canonical_allocation_key(allocation: Mapping[str, Any]) -> str:
    payload = {
        "universe": int(allocation["universe"]),
        "budget": int(allocation["budget"]),
        "n_participants": int(allocation["n_participants"]),
        "frames_per_participant": int(allocation["frames_per_participant"]),
        "entries": [
            [
                str(e["participant"]),
                str(e["scan_id"]),
                int(e["length"]),
                int(e["segment_start"]),
                int(e["segment_end"]),
            ]
            for e in sorted(allocation["entries"], key=lambda x: (str(x["participant"]), str(x["scan_id"])))
        ],
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_allocations(folds: Sequence[Any], scans: Sequence[Any]) -> dict[str, dict[str, Any]]:
    allocations: dict[str, dict[str, Any]] = {}
    keys: set[str] = set()
    for universe in range(UNIVERSES):
        for draw in range(DRAWS):
            for budget in BUDGETS:
                for n in N_PARTICIPANTS:
                    alloc = build_allocation(universe, draw, budget, n, folds, scans)
                    key = canonical_allocation_key(alloc)
                    if key in keys:
                        raise ValueError("duplicate canonical allocation key in frozen design")
                    keys.add(key)
                    alloc = dict(alloc)
                    alloc["allocation_key"] = key
                    alloc["dataset_id"] = alloc["allocation_id"]
                    allocations[alloc["dataset_id"]] = alloc
    if len(allocations) != EXPECTED_CANONICAL_ALLOCATIONS or len(keys) != EXPECTED_CANONICAL_ALLOCATIONS:
        raise ValueError("canonical allocation count mismatch")
    return dict(sorted(allocations.items()))


def arm_config_ids(allocations: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = []
    for dataset_id, alloc in sorted(allocations.items()):
        for family in FAMILIES:
            for arm in ARMS:
                config_id = f"{dataset_id}|{family}|{arm}"
                configs.append({
                    "config_id": config_id,
                    "artifact_id": f"{dataset_id}-{family}-{arm}",
                    "dataset_id": dataset_id,
                    "universe": int(alloc["universe"]),
                    "draw": int(alloc["draw"]),
                    "budget": int(alloc["budget"]),
                    "n_participants": int(alloc["n_participants"]),
                    "family": str(family),
                    "arm": str(arm),
                    "allocation_key": str(alloc["allocation_key"]),
                })
    if len(configs) != EXPECTED_OUTER_FITS:
        raise ValueError("outer fit configuration count mismatch")
    if sum(1 for c in configs if c["arm"] == ARM_A) != EXPECTED_ARM_A_CONFIGS:
        raise ValueError("Arm A config count mismatch")
    if sum(1 for c in configs if c["arm"] == ARM_CF) != EXPECTED_ARM_CF_CONFIGS:
        raise ValueError("Arm C-fixed config count mismatch")
    if len({c["config_id"] for c in configs}) != len(configs):
        raise ValueError("duplicate config id")
    return configs


def verify_design(folds: Sequence[Any], scans: Sequence[Any]) -> dict[str, Any]:
    """Exhaustive metadata-only verification of the frozen P5-B0 design."""
    if len(folds) != UNIVERSES:
        raise ValueError("unexpected fold count")
    by_id = {str(s.scan_id): s for s in scans}
    all_people = sorted({str(s.participant) for s in scans})
    if len(all_people) != 12 or len(by_id) != 15:
        raise ValueError("unexpected discovery role counts")
    seen_held: list[set[str]] = []
    for universe, (fit_ids, held_ids) in enumerate(folds):
        fit_people = {str(by_id[sid].participant) for sid in fit_ids}
        held_people = {str(by_id[sid].participant) for sid in held_ids}
        if len(fit_people) != 9 or len(held_people) != 3 or fit_people & held_people:
            raise ValueError("invalid universe participant partition")
        if fit_people | held_people != set(all_people) or any(h & held_people for h in seen_held):
            raise ValueError("universes do not form a disjoint participant partition")
        seen_held.append(held_people)
        if any(getattr(by_id[sid], "role", None) != "train" for sid in tuple(fit_ids) + tuple(held_ids)):
            raise PermissionError("non-training role in outer folds")
        blocks = bibd_blocks(universe, sorted(fit_people))
        verify_bibd(blocks, sorted(fit_people))
    if set().union(*seen_held) != set(all_people):
        raise ValueError("held-out participant coverage incomplete")

    quantile_checks = 0
    nesting_checks = 0
    bounds_checks = 0
    lengths = (80, 160, 240, 480)
    for universe, (fit_ids, _) in enumerate(folds):
        universe_people = sorted({str(by_id[sid].participant) for sid in fit_ids})
        for draw in range(DRAWS):
            for person in universe_people:
                q = start_quantile(universe, draw, person)
                if not (0.0 <= q < 1.0):
                    raise ValueError("quantile outside [0,1)")
                quantile_checks += 1
                segs = [segment_bounds(universe, draw, person, length) for length in lengths]
                for length, (start, end) in zip(lengths, segs):
                    if end - start != length or not (0 <= start < end <= SUPPORT_FRAMES):
                        raise ValueError("segment bound violation")
                    bounds_checks += 1
                for i in range(len(segs)):
                    for j in range(i + 1, len(segs)):
                        s1, e1 = segs[i]
                        s2, e2 = segs[j]
                        if not (s2 <= s1 and e1 <= e2):
                            raise ValueError("full-support segments are not nested")
                        nesting_checks += 1

    allocations = build_allocations(folds, scans)
    for alloc in allocations.values():
        if alloc["placement"] != PLACEMENT or alloc["allocation_policy"] != ALLOCATION_POLICY:
            raise ValueError("unexpected placement/policy")
        if alloc["total_fitted_frames"] != int(alloc["budget"]) or len(alloc["entries"]) != int(alloc["n_participants"]):
            raise ValueError("allocation budget/count mismatch")
        universe_held = {str(by_id[sid].participant) for sid in folds[alloc["universe"]][1]}
        for entry in alloc["entries"]:
            scan = by_id[entry["scan_id"]]
            if str(scan.participant) != entry["participant"] or getattr(scan, "role", None) != "train":
                raise PermissionError("allocation role/identity mismatch")
            if entry["participant"] in universe_held:
                raise ValueError("held-out participant inside allocation")
            if not (0 <= int(entry["segment_start"]) < int(entry["segment_end"]) <= SUPPORT_FRAMES):
                raise ValueError("allocation segment out of support")
        if sum(int(e["length"]) for e in alloc["entries"]) != int(alloc["budget"]):
            raise ValueError("allocation frame sum mismatch")

    configs = arm_config_ids(allocations)
    counts = {
        "outer_fit_configurations": len(configs),
        "arm_a_configurations": sum(1 for c in configs if c["arm"] == ARM_A),
        "arm_c_fixed_configurations": sum(1 for c in configs if c["arm"] == ARM_CF),
        "dataset_family_combinations": len(allocations) * len(FAMILIES),
        "canonical_allocations": len(allocations),
    }
    if counts["outer_fit_configurations"] != EXPECTED_OUTER_FITS or counts["canonical_allocations"] != EXPECTED_CANONICAL_ALLOCATIONS:
        raise ValueError("config count invariants failed")
    if counts["dataset_family_combinations"] != EXPECTED_DATASET_FAMILY:
        raise ValueError("dataset-family count mismatch")

    matched_inner_checks = 0
    for alloc in allocations.values():
        people = sorted(e["participant"] for e in alloc["entries"])
        parts = inner_fold_partitions(people)
        if len(parts) != 3:
            raise ValueError("expected three inner folds")
        budget = int(alloc["budget"])
        length = int(alloc["frames_per_participant"])
        for fit_people, val_people in parts:
            fit_n = len(fit_people)
            val_n = len(val_people)
            if fit_n * length * 3 != 2 * budget or val_n * length * 3 != budget:
                raise ValueError("inner fold frame budget mismatch")
            if set(fit_people) & set(val_people) or set(fit_people) | set(val_people) != set(people):
                raise ValueError("inner partition invalid")
            matched_inner_checks += 1
    if matched_inner_checks * len(FAMILIES) != EXPECTED_INNER_PARTITIONS:
        raise ValueError("Arm A inner partition count mismatch")
    return {
        "passed": True,
        "canonical_allocations": len(allocations),
        "dataset_family_combinations": counts["dataset_family_combinations"],
        "outer_fit_configurations": counts["outer_fit_configurations"],
        "arm_a_configurations": counts["arm_a_configurations"],
        "arm_c_fixed_configurations": counts["arm_c_fixed_configurations"],
        "arm_a_inner_fold_partitions_per_family": matched_inner_checks,
        "arm_a_inner_fold_partitions_total": matched_inner_checks * len(FAMILIES),
        "bibd_universes_verified": UNIVERSES,
        "temporal_nesting_checks": nesting_checks,
        "common_quantile_checks": quantile_checks,
        "segment_bounds_checks": bounds_checks,
        "role_violations": 0,
        "held_overlap": 0,
        "budget_mismatches": 0,
    }
