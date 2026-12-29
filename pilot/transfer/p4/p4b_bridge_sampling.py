"""Frozen B360 discovery-cohort bridge sampling and design verification."""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from typing import Any, Mapping, Sequence

import numpy as np

from p4b_common import (
    BRIDGE_BUDGET,
    BRIDGE_DRAWS,
    BRIDGE_EXPECTED_LABELS,
    BRIDGE_FAMILIES,
    BRIDGE_FRAMES_BY_N,
    BRIDGE_N_PARTICIPANTS,
    BRIDGE_SEED,
    BRIDGE_SUPPORT,
    BRIDGE_SUPPORT_FRAMES,
    SUPPORT,
    SUPPORT_FRAMES,
)
from p3_config import FOLD_SEED


def deterministic_seed(*parts: Any) -> int:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def fold_order(fold_index: int, fit_participants: Sequence[str]) -> list[str]:
    people = sorted(str(p) for p in fit_participants)
    if fold_index not in range(4) or len(people) != 9 or len(set(people)) != 9:
        raise ValueError("bridge requires 4 folds and 9 distinct fit participants")
    seed = deterministic_seed("p3-fold-order", BRIDGE_SEED, int(fold_index))
    return [str(x) for x in np.random.default_rng(seed).permutation(people).tolist()]


def bibd_blocks(fold_index: int, fit_participants: Sequence[str]) -> list[list[str]]:
    order = fold_order(fold_index, fit_participants)
    blocks: list[list[str]] = []
    for m in range(3):
        for b in range(3):
            points = [3 * x + ((m * x + b) % 3) for x in range(3)]
            blocks.append(sorted(order[i] for i in points))
    for c in range(3):
        points = [3 * c + y for y in range(3)]
        blocks.append(sorted(order[i] for i in points))
    if len(blocks) != 12:
        raise ValueError("BIBD block count mismatch")
    return blocks


def start_quantile(fold_index: int, draw_index: int, participant: str) -> float:
    if not participant:
        raise ValueError("participant must be non-empty")
    digest = hashlib.sha256(
        f"p3-start|{BRIDGE_SEED}|{fold_index}|{draw_index}|{participant}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def policy_participants(fold_index: int, fit_participants: Sequence[str],
                        n_participants: int, draw_index: int) -> list[str]:
    if n_participants not in BRIDGE_N_PARTICIPANTS:
        raise ValueError("unsupported bridge n_participants")
    if draw_index not in range(BRIDGE_DRAWS):
        raise ValueError("draw index out of range")
    people = sorted(str(p) for p in fit_participants)
    if n_participants == 9:
        return people
    return list(bibd_blocks(fold_index, people)[draw_index])


def metadata_scan_choice(outer_fit_scans: Sequence[Any], participant: str) -> str:
    choices = sorted(
        scan.scan_id for scan in outer_fit_scans if scan.participant == participant
    )
    if not choices:
        raise ValueError(f"participant {participant!r} absent from outer-fit scans")
    return choices[0]


def segment_bounds(fold_index: int, draw_index: int, participant: str,
                   length: int) -> tuple[int, int]:
    if length not in (40, 120):
        raise ValueError("unsupported bridge segment length")
    q = start_quantile(fold_index, draw_index, participant)
    start = int(math.floor(q * (BRIDGE_SUPPORT_FRAMES - length + 1)))
    end = start + length
    if start < 0 or end > BRIDGE_SUPPORT_FRAMES:
        raise ValueError("bridge segment leaves the 120-frame support")
    return start, end


def build_allocation(fold_index: int, draw_index: int, n_participants: int,
                     folds: Sequence[Any], scans: Sequence[Any]) -> dict[str, Any]:
    if n_participants not in BRIDGE_N_PARTICIPANTS:
        raise ValueError("unsupported bridge n_participants")
    if fold_index not in range(len(folds)):
        raise ValueError("fold index out of range")
    if draw_index not in range(BRIDGE_DRAWS):
        raise ValueError("draw index out of range")
    length = BRIDGE_FRAMES_BY_N[n_participants]
    fit_ids, held_ids = folds[fold_index]
    by_id = {scan.scan_id: scan for scan in scans}
    fit_scans = [by_id[sid] for sid in fit_ids]
    fit_people = sorted({scan.participant for scan in fit_scans})
    held_people = {by_id[sid].participant for sid in held_ids}
    if set(fit_people) & held_people:
        raise ValueError("outer fit and held participants overlap")
    selected = policy_participants(fold_index, fit_people, n_participants, draw_index)
    entries = []
    for person in sorted(selected):
        scan_id = metadata_scan_choice(fit_scans, person)
        scan = by_id[scan_id]
        if scan.participant != person or scan.role != "train":
            raise ValueError("bridge scan role/participant agreement failed")
        start, end = segment_bounds(fold_index, draw_index, person, length)
        absolute_start = int(BRIDGE_SUPPORT[start])
        absolute_end_exclusive = int(BRIDGE_SUPPORT[end - 1]) + 1
        if absolute_end_exclusive - absolute_start != length:
            raise ValueError("bridge support is not contiguous")
        entries.append({
            "participant": person,
            "scan_id": scan_id,
            "start_quantile": float(start_quantile(fold_index, draw_index, person)),
            "segment_start": int(start),
            "segment_end": int(end),
            "absolute_start_index": absolute_start,
            "absolute_end_index_exclusive": absolute_end_exclusive,
            "length": int(length),
        })
    total = sum(e["length"] for e in entries)
    if total != BRIDGE_BUDGET or len(entries) != n_participants:
        raise ValueError("bridge budget/participant count mismatch")
    if len({e["scan_id"] for e in entries}) != n_participants:
        raise ValueError("bridge participant scan count mismatch")
    return {
        "suite": "p4b-bridge",
        "fold": int(fold_index),
        "draw": int(draw_index),
        "budget": int(BRIDGE_BUDGET),
        "n_participants": int(n_participants),
        "placement": "fullsup",
        "allocation_policy": "bibd",
        "frames_per_participant": int(length),
        "total_fitted_frames": int(total),
        "unique_participants": len({e["participant"] for e in entries}),
        "unique_scans": len({e["scan_id"] for e in entries}),
        "support_frames_inclusive": [int(BRIDGE_SUPPORT[0]), int(BRIDGE_SUPPORT[-1])],
        "support_frame_count": int(BRIDGE_SUPPORT_FRAMES),
        "entries": entries,
    }


def canonical_allocation_key(allocation: Mapping[str, Any], family: str) -> str:
    payload = {
        "suite": "p4b-bridge",
        "family": str(family),
        "fold": int(allocation["fold"]),
        "budget": int(allocation["budget"]),
        "n_participants": int(allocation["n_participants"]),
        "frames_per_participant": int(allocation["frames_per_participant"]),
        "entries": [
            [
                str(e["participant"]),
                str(e["scan_id"]),
                int(e["length"]),
                int(e["absolute_start_index"]),
                int(e["absolute_end_index_exclusive"]),
            ]
            for e in sorted(
                allocation["entries"],
                key=lambda x: (str(x["participant"]), str(x["scan_id"])),
            )
        ],
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def config_label(fold: int, draw: int, n: int, family: str) -> str:
    return f"p4b-bridge-f{fold}-d{draw}-b{BRIDGE_BUDGET}-n{n}-bibd-fullsup-{family}"


def build_unit_table(folds: Sequence[Any], scans: Sequence[Any]) -> dict[str, Any]:
    labels: list[dict[str, Any]] = []
    units: dict[str, dict[str, Any]] = {}
    for fi in range(len(folds)):
        for draw in range(BRIDGE_DRAWS):
            for n in BRIDGE_N_PARTICIPANTS:
                allocation = build_allocation(fi, draw, n, folds, scans)
                for family in BRIDGE_FAMILIES:
                    key = canonical_allocation_key(allocation, family)
                    unit_id = f"p4b-bridge-{key[:16]}-{family}"
                    label_id = config_label(fi, draw, n, family)
                    spec = {
                        "label_id": label_id,
                        "fold": int(fi),
                        "draw": int(draw),
                        "budget": int(BRIDGE_BUDGET),
                        "n_participants": int(n),
                        "placement": "fullsup",
                        "allocation_policy": "bibd",
                        "family": family,
                    }
                    labels.append({**spec, "unit_id": unit_id, "allocation_key": key})
                    if unit_id not in units:
                        units[unit_id] = {
                            "unit_id": unit_id,
                            "allocation_key": key,
                            "family": family,
                            "fold": int(fi),
                            "budget": int(BRIDGE_BUDGET),
                            "n_participants": int(n),
                            "allocation": allocation,
                            "label_specs": [],
                        }
                    units[unit_id]["label_specs"].append({
                        "label_id": label_id,
                        "draw": int(draw),
                        "fold": int(fi),
                        "budget": int(BRIDGE_BUDGET),
                        "n_participants": int(n),
                        "placement": "fullsup",
                        "allocation_policy": "bibd",
                    })
    if len(labels) != BRIDGE_EXPECTED_LABELS:
        raise ValueError(f"bridge label count {len(labels)} != {BRIDGE_EXPECTED_LABELS}")
    for unit in units.values():
        if len(unit["label_specs"]) != 1:
            raise ValueError("unexpected bridge dedup multiplicity")
    return {
        "labeled_config_count": len(labels),
        "unique_unit_count": len(units),
        "labels": labels,
        "units": units,
    }


def verify_design(folds: Sequence[Any], scans: Sequence[Any]) -> dict[str, Any]:
    table = build_unit_table(folds, scans)
    if len(table["labels"]) != BRIDGE_EXPECTED_LABELS:
        raise ValueError("bridge label count mismatch")
    units = table["units"]
    by_id = {scan.scan_id: scan for scan in scans}
    checked = 0
    held_overlap = 0
    role_violations = 0
    budget_mismatch = 0
    support_violations = 0
    nested_checks = 0
    for fi in range(len(folds)):
        fit_ids, held_ids = folds[fi]
        fit_people = sorted({by_id[sid].participant for sid in fit_ids})
        held_people = {by_id[sid].participant for sid in held_ids}
        blocks = bibd_blocks(fi, fit_people)
        appearances = {p: 0 for p in fit_people}
        pairs = {pair: 0 for pair in itertools.combinations(fit_people, 2)}
        for block in blocks:
            if len(block) != 3 or len(set(block)) != 3:
                raise ValueError("BIBD block size invalid")
            for p in block:
                appearances[p] += 1
            for pair in itertools.combinations(sorted(block), 2):
                pairs[pair] += 1
        if any(v != 4 for v in appearances.values()) or any(v != 1 for v in pairs.values()):
            raise ValueError("BIBD balance/pair coverage failed")
        # Exact P3 block equality for cross-audit.
        import p3_sampling

        if blocks != p3_sampling.bibd_blocks(fi, fit_people):
            raise ValueError("bridge BIBD differs from exact P3 BIBD")
        for draw in range(BRIDGE_DRAWS):
            for n in BRIDGE_N_PARTICIPANTS:
                allocation = build_allocation(fi, draw, n, folds, scans)
                checked += 1
                if allocation["total_fitted_frames"] != BRIDGE_BUDGET:
                    budget_mismatch += 1
                n3_entries = build_allocation(fi, draw, 3, folds, scans)["entries"]
                for e in allocation["entries"]:
                    scan = by_id[e["scan_id"]]
                    if scan.participant != e["participant"] or scan.role != "train":
                        role_violations += 1
                    if e["participant"] in held_people:
                        held_overlap += 1
                    if not (e["absolute_start_index"] >= BRIDGE_SUPPORT[0]
                            and e["absolute_end_index_exclusive"] - 1 <= BRIDGE_SUPPORT[-1]
                            and e["length"] in (40, 120)):
                        support_violations += 1
                    if n == 9:
                        # N9 40-frame segment must nest in the participant's
                        # fixed 120-frame support [223..343 exclusive).
                        if not (e["absolute_start_index"] >= int(BRIDGE_SUPPORT[0])
                                and e["absolute_end_index_exclusive"] <= int(BRIDGE_SUPPORT[-1]) + 1
                                and e["length"] == 40):
                            raise ValueError("bridge N9 temporal window not nested in support")
                        nested_checks += 1
                if n == 3:
                    for e in allocation["entries"]:
                        if e["absolute_start_index"] != int(BRIDGE_SUPPORT[0]) or e["length"] != 120:
                            raise ValueError("bridge N3 does not use full centered support")
    # Inner budget arithmetic using exact P3 partition sizes.
    inner_checks = 0
    for unit in units.values():
        n = int(unit["n_participants"])
        length = int(unit["allocation"]["frames_per_participant"])
        val_people = n // 3
        fit_people = n - val_people
        if fit_people * length != 240 or val_people * length != 120:
            raise ValueError("matched inner budget arithmetic failed")
        inner_checks += 1
    if any([held_overlap, role_violations, budget_mismatch, support_violations]):
        raise ValueError(
            f"bridge design violations held={held_overlap} role={role_violations} "
            f"budget={budget_mismatch} support={support_violations}"
        )
    return {
        "passed": True,
        "labeled_config_count": table["labeled_config_count"],
        "unique_unit_count": table["unique_unit_count"],
        "allocations_checked": checked,
        "held_overlap": held_overlap,
        "role_violations": role_violations,
        "budget_mismatches": budget_mismatch,
        "support_violations": support_violations,
        "temporal_nesting_checks": nested_checks,
        "inner_budget_checks": inner_checks,
        "support_frames_inclusive": [int(BRIDGE_SUPPORT[0]), int(BRIDGE_SUPPORT[-1])],
        "support_frame_count": int(BRIDGE_SUPPORT_FRAMES),
        "expected_labels_before_dedup": BRIDGE_EXPECTED_LABELS,
        "dedup_identity": "all 192 labels unique for B360 bridge (no duplicate configurations)",
    }
