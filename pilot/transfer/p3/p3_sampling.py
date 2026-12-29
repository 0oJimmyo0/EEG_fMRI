"""Frozen P3 sampling designs, deduplication and design audits.

The 2x2 sampling decomposition crosses temporal placement
(``anchor`` centered-anchor vs ``fullsup`` full-support quantile) with
participant allocation (12 seeded random distinct triples vs the 12
pair-balanced affine-plane BIBD triples on nine outer-fit participants).
All decisions use only frozen seeds and scan/participant metadata.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from typing import Any, Mapping, Sequence

import numpy as np

from p3_config import (
    ANCHOR_WINDOW_POSITIONS,
    ALLOCATIONS,
    BIBD_APPEARANCES,
    BIBD_BLOCKS,
    BIBD_PAIR_COOCCURRENCES,
    BUDGETS,
    FAMILIES,
    FRAMES_BY_BUDGET_N,
    MAX_WINDOW_FRAMES,
    N_PARTICIPANTS,
    OUTER_FOLD_COUNT,
    P3_DRAWS,
    PLACEMENTS,
    SEED,
    SUPPORT,
    SUPPORT_FRAMES,
    TR_SECONDS,
)


def deterministic_seed(*parts: Any) -> int:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def allocation_frame_indices(entry: Mapping[str, Any]) -> np.ndarray:
    start = int(entry["segment_start"])
    end = int(entry["segment_end"])
    if not (0 <= start < end <= SUPPORT_FRAMES):
        raise ValueError("invalid allocation segment bounds")
    if end - start != int(entry["length"]):
        raise ValueError("segment length mismatch")
    return SUPPORT[start:end]


def _fold_order(fold_index: int, fit_participants: Sequence[str]) -> list[str]:
    people = sorted(str(p) for p in fit_participants)
    if fold_index not in range(OUTER_FOLD_COUNT):
        raise ValueError("fold index out of range")
    if len(people) != 9 or len(set(people)) != 9:
        raise ValueError("P3 requires nine distinct outer-fit participants")
    seed = deterministic_seed("p3-fold-order", SEED, int(fold_index))
    perm = np.random.default_rng(seed).permutation(people)
    return [str(x) for x in perm.tolist()]


def bibd_blocks(fold_index: int, fit_participants: Sequence[str]) -> list[list[str]]:
    """Affine-plane 2-(9,3,1) BIBD mapped to anonymized participant order.

    Points are F3 x F3 indexed 3*x + y.  Blocks are the nine affine lines
    y = m*x + b (m,b in F3) plus the three vertical lines x = c.  Each of the
    twelve blocks has three participants; every participant is in four blocks
    and every unordered pair appears together in exactly one block.
    """
    order = _fold_order(fold_index, fit_participants)
    blocks: list[list[str]] = []
    for m in range(3):
        for b in range(3):
            points = [3 * x + ((m * x + b) % 3) for x in range(3)]
            blocks.append(sorted(order[i] for i in points))
    for c in range(3):
        points = [3 * c + y for y in range(3)]
        blocks.append(sorted(order[i] for i in points))
    if len(blocks) != BIBD_BLOCKS:
        raise ValueError("BIBD block count mismatch")
    return blocks


def random_triples(fold_index: int, fit_participants: Sequence[str]) -> list[list[str]]:
    """12 seeded distinct unordered triples (sampled without replacement)."""
    people = sorted(str(p) for p in fit_participants)
    if fold_index not in range(OUTER_FOLD_COUNT):
        raise ValueError("fold index out of range")
    if len(people) != 9 or len(set(people)) != 9:
        raise ValueError("random triples require nine distinct outer-fit participants")
    combinations = list(itertools.combinations(people, 3))
    if len(combinations) != 84:
        raise ValueError("unexpected 9-choose-3 combination count")
    seed = deterministic_seed("p3-random-triples", SEED, int(fold_index))
    indices = np.random.default_rng(seed).choice(
        len(combinations), size=P3_DRAWS, replace=False
    )
    triples = [list(combinations[int(i)]) for i in indices.tolist()]
    if len({tuple(t) for t in triples}) != P3_DRAWS:
        raise ValueError("random triples are not distinct")
    return triples


def policy_participants(fold_index: int, fit_participants: Sequence[str],
                        allocation_policy: str, draw_index: int,
                        n_participants: int) -> list[str]:
    if allocation_policy not in ALLOCATIONS:
        raise ValueError(f"unsupported allocation policy {allocation_policy!r}")
    if draw_index not in range(P3_DRAWS):
        raise ValueError("draw index out of range")
    if n_participants not in N_PARTICIPANTS:
        raise ValueError(f"unsupported participant count {n_participants}")
    people = sorted(str(p) for p in fit_participants)
    if n_participants == 9:
        # N=9 includes all outer-fit participants under every policy/draw.
        return people
    if allocation_policy == "random":
        return list(random_triples(fold_index, people)[int(draw_index)])
    return list(bibd_blocks(fold_index, people)[int(draw_index)])


def start_quantile(fold_index: int, draw_index: int, participant: str) -> float:
    if not participant:
        raise ValueError("participant must be non-empty")
    digest = hashlib.sha256(
        f"p3-start|{SEED}|{fold_index}|{draw_index}|{participant}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def segment_bounds(placement: str, fold_index: int, draw_index: int,
                   participant: str, length: int) -> tuple[int, int]:
    """Map the common (fold, draw, participant) quantile to segment bounds."""
    if placement not in PLACEMENTS:
        raise ValueError(f"unsupported placement {placement!r}")
    if length not in (80, 160, 240, 480):
        raise ValueError(f"unsupported segment length {length}")
    q = start_quantile(fold_index, draw_index, participant)
    if placement == "anchor":
        anchor = int(math.floor(q * ANCHOR_WINDOW_POSITIONS))
        start = anchor + (MAX_WINDOW_FRAMES - int(length)) // 2
    else:
        start = int(math.floor(q * (SUPPORT_FRAMES - int(length) + 1)))
    end = start + int(length)
    if start < 0 or end > SUPPORT_FRAMES:
        raise ValueError("P3 segment leaves the 501-frame common support")
    return int(start), int(end)


def metadata_scan_choice(outer_fit_scans: Sequence[Any], participant: str) -> str:
    choices = sorted(
        scan.scan_id for scan in outer_fit_scans if scan.participant == participant
    )
    if not choices:
        raise ValueError(f"participant {participant!r} absent from outer-fit scans")
    return choices[0]


def build_allocation(fold_index: int, draw_index: int, budget: int,
                     n_participants: int, placement: str, allocation_policy: str,
                     folds: Sequence[Any], scans: Sequence[Any]) -> dict[str, Any]:
    if budget not in BUDGETS:
        raise ValueError(f"unsupported budget {budget}")
    if n_participants not in N_PARTICIPANTS:
        raise ValueError(f"unsupported participant count {n_participants}")
    if placement not in PLACEMENTS:
        raise ValueError(f"unsupported placement {placement!r}")
    if allocation_policy not in ALLOCATIONS:
        raise ValueError(f"unsupported allocation policy {allocation_policy!r}")
    if fold_index not in range(len(folds)):
        raise ValueError("fold index out of range")
    if draw_index not in range(P3_DRAWS):
        raise ValueError("draw index out of range")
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
    selected_people = policy_participants(
        fold_index, fit_participants, allocation_policy, draw_index, n_participants
    )
    if len(set(selected_people)) != n_participants:
        raise ValueError("selected participant subset is not distinct")
    if set(selected_people) & held_people:
        raise ValueError("selected participant overlaps outer-held-out participant")
    entries = []
    for person in sorted(selected_people):
        scan_id = metadata_scan_choice(fit_scans, person)
        scan = by_id[scan_id]
        if scan.participant != person or scan.role != "train":
            raise ValueError("metadata scan choice violates participant/role contract")
        if any(e["scan_id"] == scan_id for e in entries):
            raise ValueError("duplicate scan selected")
        start, end = segment_bounds(
            placement, fold_index, draw_index, person, length
        )
        entries.append({
            "participant": person,
            "scan_id": scan_id,
            "start_quantile": start_quantile(fold_index, draw_index, person),
            "segment_start": int(start),
            "segment_end": int(end),
            "length": int(length),
        })
    total_frames = sum(int(e["length"]) for e in entries)
    if total_frames != int(budget):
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
        "suite": "p3",
        "fold": int(fold_index),
        "draw": int(draw_index),
        "budget": int(budget),
        "n_participants": int(n_participants),
        "placement": placement,
        "allocation_policy": allocation_policy,
        "frames_per_participant": int(length),
        "total_fitted_frames": int(total_frames),
        "unique_participants": len({e["participant"] for e in entries}),
        "unique_scans": len({e["scan_id"] for e in entries}),
        "unique_target_frames": int(total_frames),
        "unique_eeg_frames": int(total_frames),
        "target_duration_seconds": float(total_frames * TR_SECONDS),
        "entries": entries,
    }


def canonical_allocation_key(allocation: Mapping[str, Any]) -> str:
    """Hash of the canonical allocated data configuration (policy-free)."""
    payload = {
        "fold": int(allocation["fold"]),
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
            for e in sorted(
                allocation["entries"],
                key=lambda x: (str(x["participant"]), str(x["scan_id"])),
            )
        ],
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def config_label(fold: int, draw: int, budget: int, n: int, placement: str,
                 allocation_policy: str, family: str) -> str:
    return (
        f"p3-f{fold}-d{draw}-b{budget}-n{n}-{placement}-"
        f"{allocation_policy}-{family}"
    )


def build_unit_table(folds: Sequence[Any], scans: Sequence[Any]) -> dict[str, Any]:
    """Enumerate the 1536 labels and deduplicate identical data configurations.

    Two labels are the same fit unit when fold, budget, N, family and the
    canonical allocated segments coincide.  Labels differing only in sampling
    provenance (for example allocation policy at N=9, or placement at L=480
    where the anchor and full-support rules both reduce to the common quantile
    over 22 starts) therefore share one fitted model, inner partition and
    prediction archive.
    """
    labels: list[dict[str, Any]] = []
    units: dict[str, dict[str, Any]] = {}
    for fi in range(len(folds)):
        for draw in range(P3_DRAWS):
            for budget in BUDGETS:
                for n in N_PARTICIPANTS:
                    for placement in PLACEMENTS:
                        for policy in ALLOCATIONS:
                            allocation = build_allocation(
                                fi, draw, budget, n, placement, policy,
                                folds, scans,
                            )
                            key = canonical_allocation_key(allocation)
                            for family in FAMILIES:
                                unit_id = f"p3u-{key[:16]}-{family}"
                                label_id = config_label(
                                    fi, draw, budget, n, placement, policy, family
                                )
                                if unit_id in units:
                                    existing = units[unit_id]
                                    if existing["allocation_key"] != key:
                                        raise ValueError("unit id hash collision")
                                    if existing["family"] != family:
                                        raise ValueError("unit family collision")
                                    existing["labels"].append(label_id)
                                    existing["label_specs"].append({
                                        "label_id": label_id,
                                        "draw": draw,
                                        "placement": placement,
                                        "allocation_policy": policy,
                                    })
                                else:
                                    units[unit_id] = {
                                        "unit_id": unit_id,
                                        "allocation_key": key,
                                        "family": family,
                                        "fold": fi,
                                        "budget": budget,
                                        "n_participants": n,
                                        "draw": draw,
                                        "placement": placement,
                                        "allocation_policy": policy,
                                        "allocation": allocation,
                                        "labels": [label_id],
                                        "label_specs": [{
                                            "label_id": label_id,
                                            "draw": draw,
                                            "placement": placement,
                                            "allocation_policy": policy,
                                        }],
                                    }
                                labels.append({
                                    "label_id": label_id,
                                    "unit_id": unit_id,
                                    "fold": fi,
                                    "draw": draw,
                                    "budget": budget,
                                    "n_participants": n,
                                    "placement": placement,
                                    "allocation_policy": policy,
                                    "family": family,
                                })
    if len(labels) != len({row["label_id"] for row in labels}):
        raise ValueError("duplicate label id")
    return {
        "labels": labels,
        "units": {k: units[k] for k in sorted(units)},
        "label_count": len(labels),
        "unique_unit_count": len(units),
    }


def waveform_coverage(allocation: Mapping[str, Any]) -> dict[str, Any]:
    """Audit actual EEG waveform support implied by the frozen endpoints."""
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
            "unique_eeg_frames_field": "target-frame budget, not raw EEG samples",
            "preprocessing_support": "3200-sample (16 s) EEG window ending at each BOLD trigger",
            "acquisition_target_duration": "L*2.1 s of BOLD targets; EEG history adds 16 s per participant",
        },
    }


def verify_bibd(blocks: Sequence[Sequence[str]],
                people: Sequence[str]) -> dict[str, Any]:
    person_set = set(people)
    if len(person_set) != 9:
        raise ValueError("BIBD requires nine participants")
    if len(blocks) != BIBD_BLOCKS:
        raise ValueError("unexpected BIBD block count")
    seen_blocks = set()
    appearances = {p: 0 for p in person_set}
    pairs: dict[tuple[str, str], int] = {}
    for block in blocks:
        if len(block) != 3 or len(set(block)) != 3 or not set(block) <= person_set:
            raise ValueError("invalid BIBD block")
        key = tuple(sorted(block))
        if key in seen_blocks:
            raise ValueError("duplicate BIBD block")
        seen_blocks.add(key)
        for p in key:
            appearances[p] += 1
        for pair in itertools.combinations(key, 2):
            pairs[pair] = pairs.get(pair, 0) + 1
    if any(v != BIBD_APPEARANCES for v in appearances.values()):
        raise ValueError("BIBD marginal appearance balance failed")
    expected_pairs = set(itertools.combinations(sorted(person_set), 2))
    if set(pairs) != expected_pairs:
        raise ValueError("BIBD pair coverage incomplete")
    if any(pairs[pair] != BIBD_PAIR_COOCCURRENCES for pair in expected_pairs):
        raise ValueError("BIBD pair co-occurrence balance failed")
    return {
        "block_count": len(seen_blocks),
        "block_size": 3,
        "appearance_min": min(appearances.values()),
        "appearance_max": max(appearances.values()),
        "pair_count": len(expected_pairs),
        "pair_cooccurrence_min": min(pairs.values()),
        "pair_cooccurrence_max": max(pairs.values()),
    }


def verify_p3_design(folds: Sequence[Any], scans: Sequence[Any]) -> dict[str, Any]:
    """Exhaustive prespecified design verification (no data values needed)."""
    by_id = {scan.scan_id: scan for scan in scans}
    bibd_rows = {}
    random_rows = {}
    for fi in range(len(folds)):
        fit_ids, _ = folds[fi]
        fit_people = sorted({by_id[sid].participant for sid in fit_ids})
        blocks = bibd_blocks(fi, fit_people)
        bibd_rows[str(fi)] = verify_bibd(blocks, fit_people)
        triples = random_triples(fi, fit_people)
        appearances = {p: 0 for p in fit_people}
        pair_counter: dict[tuple[str, str], int] = {}
        for triple in triples:
            for p in triple:
                appearances[p] += 1
            for pair in itertools.combinations(sorted(triple), 2):
                pair_counter[pair] = pair_counter.get(pair, 0) + 1
        if len({tuple(t) for t in triples}) != P3_DRAWS:
            raise ValueError("random triples are not distinct")
        random_rows[str(fi)] = {
            "distinct_triples": P3_DRAWS,
            "appearance_min": min(appearances.values()),
            "appearance_max": max(appearances.values()),
            "observed_pairs": len(pair_counter),
            "total_unordered_pairs": 36,
            "pair_cooccurrence_max": max(pair_counter.values()),
        }

    table = build_unit_table(folds, scans)
    labels = table["labels"]
    units = table["units"]
    checked = 0
    n9_policy_shared = 0
    anchor_fullsup_identical = 0
    held_overlap = 0
    role_violations = 0
    budget_mismatch = 0
    inner_frame_checks = 0
    for row in labels:
        fi = int(row["fold"])
        fit_ids, held_ids = folds[fi]
        held_people = {by_id[sid].participant for sid in held_ids}
        allocation = build_allocation(
            fi, int(row["draw"]), int(row["budget"]), int(row["n_participants"]),
            row["placement"], row["allocation_policy"], folds, scans,
        )
        if allocation["total_fitted_frames"] != int(row["budget"]):
            budget_mismatch += 1
        if len(allocation["entries"]) != int(row["n_participants"]):
            raise ValueError("allocation participant count mismatch")
        for entry in allocation["entries"]:
            person = entry["participant"]
            scan = by_id[entry["scan_id"]]
            if person in held_people:
                held_overlap += 1
            if scan.participant != person or scan.role != "train":
                role_violations += 1
        if row["n_participants"] == 9:
            if row["allocation_policy"] == "bibd":
                # Same data configuration as the matching random-policy label.
                other_unit = None
                for other in labels:
                    if (other["fold"] == row["fold"] and other["draw"] == row["draw"]
                            and other["budget"] == row["budget"]
                            and other["n_participants"] == 9
                            and other["placement"] == row["placement"]
                            and other["allocation_policy"] == "random"
                            and other["family"] == row["family"]):
                        other_unit = other["unit_id"]
                        break
                if other_unit != row["unit_id"]:
                    raise ValueError("N=9 allocation policy data configurations differ")
                n9_policy_shared += 1
        if int(allocation["frames_per_participant"]) in (80, 160, 240, 480):
            inner_frame_checks += 1
        checked += 1
    # Placement identity at the maximal 480-frame window (same common quantile).
    for fi in range(len(folds)):
        fit_ids, _ = folds[fi]
        fit_people = sorted({by_id[sid].participant for sid in fit_ids})
        for draw in range(P3_DRAWS):
            for person in fit_people:
                a = segment_bounds("anchor", fi, draw, person, 480)
                f = segment_bounds("fullsup", fi, draw, person, 480)
                if a != f:
                    raise ValueError("anchor/full-support differ at L=480")
                anchor_fullsup_identical += 1

    # Temporal nesting for the common quantile across lengths in each policy.
    nesting_checks = 0
    lengths = (80, 160, 240, 480)
    for fi in range(len(folds)):
        fit_ids, _ = folds[fi]
        fit_people = sorted({by_id[sid].participant for sid in fit_ids})
        for draw in range(P3_DRAWS):
            for placement in PLACEMENTS:
                for person in fit_people:
                    for li, l1 in enumerate(lengths):
                        s1, e1 = segment_bounds(placement, fi, draw, person, l1)
                        for l2 in lengths[li + 1:]:
                            s2, e2 = segment_bounds(placement, fi, draw, person, l2)
                            if not (s2 <= s1 and e1 <= e2):
                                raise ValueError("P3 segments are not temporally nested")
                            nesting_checks += 1

    # Common temporal quantile across placement and allocation policies.
    quantile_checks = 0
    for fi in range(len(folds)):
        fit_ids, _ = folds[fi]
        fit_people = sorted({by_id[sid].participant for sid in fit_ids})
        for draw in range(P3_DRAWS):
            for person in fit_people:
                q = start_quantile(fi, draw, person)
                if not (0.0 <= q < 1.0):
                    raise ValueError("start quantile outside [0,1)")
                quantile_checks += 1

    # Matched inner-fold budget: every 3-fold inner split has 2B/3 / B/3 frames.
    inner_budget_checks = 0
    for unit in units.values():
        allocation = unit["allocation"]
        people = sorted(e["participant"] for e in allocation["entries"])
        length = int(allocation["frames_per_participant"])
        n = len(people)
        for part in range(3):
            val_n = n // 3
            fit_n = n - val_n
            if fit_n * length * 3 != 2 * int(allocation["budget"]) or val_n * length * 3 != int(allocation["budget"]):
                raise ValueError("inner fold frame budget is not matched")
            inner_budget_checks += 1

    return {
        "passed": True,
        "labeled_config_count": table["label_count"],
        "unique_unit_count": table["unique_unit_count"],
        "labels_checked": checked,
        "budget_mismatch": budget_mismatch,
        "held_participant_overlap": held_overlap,
        "role_violations": role_violations,
        "n9_allocation_policy_shared_labels": n9_policy_shared,
        "anchor_fullsup_identical_at_L480": anchor_fullsup_identical,
        "temporal_nesting_checks": nesting_checks,
        "common_quantile_participant_draw_checks": quantile_checks,
        "matched_inner_budget_checks": inner_budget_checks,
        "bibd": bibd_rows,
        "random_triples": random_rows,
        "units_by_budget_n": {
            f"B{budget}_N{n}": sum(
                1 for u in units.values()
                if int(u["budget"]) == budget and int(u["n_participants"]) == n
            )
            for budget in BUDGETS
            for n in N_PARTICIPANTS
        },
    }
