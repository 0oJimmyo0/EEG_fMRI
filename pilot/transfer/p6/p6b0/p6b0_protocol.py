#!/usr/bin/env python3
"""P6-B0 protocol, allocation and configuration utilities (public-safe).

Metadata-only protocol utilities for the frozen P6-B0 scientific design. No
participant identifiers, raw signals, BOLD targets, feature extraction, model
execution, fitting or scoring are performed here. Randomness uses the official
NumPy PCG64 ``default_rng`` contract (https://numpy.org/doc/stable/reference/random/generator.html)
seeded only from SHA-256 digests of frozen ASCII payloads. Allocation follows
the historical AG(2,3) 2-(9,3,1) balanced incomplete block design and
participant-disjoint nested validation.

Source contracts:
- historical support/channel/BIBD contracts: pilot/transfer/p6/p6a1/P6A1_* and
  pilot/transfer/p5/P5B0_CONFIG.json (preserved, not modified);
- NumPy default_rng/PCG64: https://numpy.org/doc/stable/reference/random/generator.html
- scikit-learn Ridge/StandardScaler/PCA API semantics are cited in the
  config/SAP; this module uses only stdlib + NumPy for deterministic protocol
  generation and independent arithmetic.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE / "P6B0_FROZEN_CONFIG.json"
MANIFEST_PATH = HERE / "P6B0_ALLOCATION_MANIFEST.json"

SEED = 20261222
FOLD_SEED = 42
SUPPORT_START = 33
SUPPORT_STOP = 533
SUPPORT_COUNT = 501
TR_SECONDS = 2.1
BUDGETS = (1440, 720, 360)
N_ALLOC = (3, 6, 9)
PRIMARY_BUDGETS = (1440, 720)
SUPPORTING_BUDGET = 360
UNIVERSES = 4
DRAWS = 12
FRAMES_PER_PARTICIPANT = {
    1440: {3: 480, 6: 240, 9: 160},
    720: {3: 240, 6: 120, 9: 80},
    360: {3: 120, 6: 60, 9: 40},
}
INNER_FOLDS = 3
PCA_RANKS = (64, 128)
PRIMARY_FAMILIES = ("C1", "C2", "F1", "F2", "M1", "M2")
REPRESENTATION_LABELS = {
    "C1": "Band power",
    "C2": "Band power + log-Euclidean covariance",
    "F1": "Pretrained CBraMod",
    "F2": "Pretrained LaBraM",
    "M1": "Universal Brain Model",
    "M2": "Brain-OF",
}


def sha256_file(path: Path | str) -> str:
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def payload_uint64(payload: str) -> int:
    """First 8 bytes big-endian uint64 of SHA-256 UTF-8 payload."""
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def default_rng_from_payload(payload: str) -> np.random.Generator:
    """NumPy Generator with default PCG64 bit generator from frozen digest."""
    return np.random.default_rng(payload_uint64(payload))


def ag23_blocks() -> list[tuple[int, int, int]]:
    """AG(2,3) affine-plane 2-(9,3,1) design blocks over points x*3+y.

    Nine lines y = m*x + b (m,b in Z3) plus three vertical lines x = c.
    Each point occurs in 4 blocks; each unordered pair in exactly 1 block.
    """
    points = [(x, y) for x in range(3) for y in range(3)]
    idx = {p: i for i, p in enumerate(points)}
    blocks: list[tuple[int, int, int]] = []
    for m in range(3):
        for b in range(3):
            pts = sorted(idx[(x, (m * x + b) % 3)] for x in range(3))
            blocks.append(tuple(pts))
    for c in range(3):
        pts = sorted(idx[(c, y)] for y in range(3))
        blocks.append(tuple(pts))
    assert len(blocks) == 12 and len(set(blocks)) == 12
    return blocks


def mapped_n3_blocks(universe: int, seed: int = SEED) -> list[list[int]]:
    """Map design points to sorted outer-fit slot ranks within one universe."""
    order = default_rng_from_payload(f"p6b0-fold-order|{seed}|{universe}").permutation(np.arange(9))
    blocks = []
    for block in ag23_blocks():
        blocks.append(sorted(int(order[p]) for p in block))
    assert len(blocks) == 12 and len({tuple(b) for b in blocks}) == 12
    return blocks


def n6_blocks_from_n3(n3_blocks: Sequence[Sequence[int]]) -> list[list[int]]:
    """Complements of the 12 N3 blocks: balanced 2-(9,6,5) design."""
    all_slots = set(range(9))
    blocks = [sorted(all_slots - set(b)) for b in n3_blocks]
    assert len(blocks) == 12 and all(len(b) == 6 for b in blocks)
    return blocks


def allocated_slots(universe: int, draw: int, n_participants: int) -> list[int]:
    if n_participants not in N_ALLOC:
        raise ValueError(f"unsupported N={n_participants}")
    n3 = mapped_n3_blocks(universe)
    if n_participants == 3:
        return list(n3[draw])
    if n_participants == 6:
        return list(n6_blocks_from_n3(n3)[draw])
    return list(range(9))


def allocation_start(universe: int, draw: int, slot: int, length: int, seed: int = SEED) -> int:
    """Full-support common-quantile start in 0..501-length inclusive.

    Uses shared quantile per (universe, draw, slot) so segments for the same
    slot are temporally nested across lengths L in {40,60,80,120,160,240,480}.
    """
    n_starts = SUPPORT_COUNT - length + 1
    if n_starts <= 0:
        raise ValueError(f"length {length} exceeds support")
    q_int = payload_uint64(f"p6b0-start|{seed}|{universe}|{draw}|{slot}")
    # floor((q_int / 2^64) * n_starts); q_int < 2^64 so exact integer floor.
    start = (q_int * n_starts) // (1 << 64)
    assert 0 <= start < n_starts
    return int(start)


def inner_partition(universe: int, sorted_slots: Sequence[int], seed: int = SEED) -> list[dict[str, Any]]:
    """Participant-disjoint 3-fold nested partition of allocated slots.

    The partition depends only on (universe, sorted allocated slot set) so it
    is identical across budgets, representation families and arms.
    """
    slots = sorted(int(s) for s in sorted_slots)
    n = len(slots)
    if n % INNER_FOLDS != 0:
        raise ValueError("allocated participant count must be divisible by 3")
    payload = f"p6b0-inner3|{seed}|{universe}|" + "|".join(str(s) for s in slots)
    rng = default_rng_from_payload(payload)
    perm = [int(x) for x in rng.permutation(np.asarray(slots, dtype=int))]
    chunk = n // INNER_FOLDS
    folds = []
    for k in range(INNER_FOLDS):
        val = sorted(perm[k * chunk : (k + 1) * chunk])
        fit = sorted(set(slots) - set(val))
        folds.append({"inner_fold": k, "validation_slots": val, "fit_slots": fit})
    # Validate exact partition and participant disjointness.
    assert all(len(f["validation_slots"]) == chunk and len(f["fit_slots"]) == n - chunk for f in folds)
    assert all(set(f["validation_slots"]).isdisjoint(f["fit_slots"]) for f in folds)
    return folds


def frames_for(budget: int, n: int) -> int:
    try:
        return int(FRAMES_PER_PARTICIPANT[int(budget)][int(n)])
    except KeyError as exc:
        raise ValueError(f"unsupported budget/N: {budget}/{n}") from exc


def build_manifest(config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Build the deterministic public-safe allocation manifest."""
    if config is None:
        config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    config_hash = sha256_file(CONFIG_PATH) if CONFIG_PATH.is_file() else None
    allocations = []
    inner_defs: dict[str, Any] = {}
    for u in range(UNIVERSES):
        for d in range(DRAWS):
            for budget in BUDGETS:
                for n in N_ALLOC:
                    L = frames_for(budget, n)
                    assert n * L == budget
                    slots = allocated_slots(u, d, n)
                    assert len(slots) == n and len(set(slots)) == n and all(0 <= s < 9 for s in slots)
                    segments = []
                    for slot in slots:
                        start = allocation_start(u, d, slot, L)
                        segments.append({
                            "slot": slot,
                            "length": L,
                            "start": start,
                            "end_exclusive": start + L,
                            "absolute_start_frame": SUPPORT_START + start,
                            "absolute_end_frame_inclusive": SUPPORT_START + start + L - 1,
                        })
                    assert sum(s["length"] for s in segments) == budget
                    assert all(0 <= s["start"] and s["end_exclusive"] <= SUPPORT_COUNT for s in segments)
                    ikey = f"u{u}:{'-'.join(map(str, sorted(slots)))}"
                    if ikey not in inner_defs:
                        folds = inner_partition(u, sorted(slots))
                        inner_defs[ikey] = {
                            "universe": u,
                            "sorted_slots": sorted(slots),
                            "n_participants": n,
                            "folds": folds,
                            "participant_disjoint": True,
                            "validation_slots_per_fold": n // INNER_FOLDS,
                            "fit_slots_per_fold": n - n // INNER_FOLDS,
                        }
                    allocations.append({
                        "allocation_id": f"u{u}-d{d:02d}-B{budget}-N{n}",
                        "universe": u,
                        "draw": d,
                        "budget": budget,
                        "n_participants": n,
                        "frames_per_participant": L,
                        "duration_seconds_per_participant": round(L * TR_SECONDS, 6),
                        "sorted_slots": sorted(slots),
                        "slot_segments": segments,
                        "total_frames": budget,
                        "inner_partition_key": ikey,
                        "inner_fit_frames": (2 * budget) // 3,
                        "inner_validation_frames": budget // 3,
                    })
    assert len(allocations) == UNIVERSES * DRAWS * len(BUDGETS) * len(N_ALLOC) == 432
    # Design and temporal-nesting checks.
    design = {}
    nesting_violations = 0
    for u in range(UNIVERSES):
        n3 = mapped_n3_blocks(u)
        n6 = n6_blocks_from_n3(n3)
        counts = {f"N{n}": {str(s): 0 for s in range(9)} for n in N_ALLOC}
        pairs = {f"N{n}": {} for n in N_ALLOC}
        for d in range(DRAWS):
            for n, blocks in ((3, n3), (6, n6), (9, [list(range(9))] * DRAWS)):
                blk = sorted(blocks[d])
                for s in blk:
                    counts[f"N{n}"][str(s)] += 1
                for i in range(len(blk)):
                    for j in range(i + 1, len(blk)):
                        k = f"{blk[i]}-{blk[j]}"
                        pairs[f"N{n}"][k] = pairs[f"N{n}"].get(k, 0) + 1
            assert sorted(list(n3[d]) + list(n6[d])) == list(range(9))
            assert set(n3[d]).isdisjoint(n6[d])
        design[f"universe_{u}"] = {
            "n3_blocks": n3,
            "n6_complement_blocks": n6,
            "n9_block": list(range(9)),
            "slot_appearance_counts": counts,
            "pair_cooccurrence_counts": pairs,
            "n3_pair_cooccurrence_all_1": bool(all(v == 1 for v in pairs["N3"].values()) and len(pairs["N3"]) == 36),
            "n6_pair_cooccurrence_all_5": bool(all(v == 5 for v in pairs["N6"].values()) and len(pairs["N6"]) == 36),
            "n9_pair_cooccurrence_all_12": bool(all(v == 12 for v in pairs["N9"].values()) and len(pairs["N9"]) == 36),
        }
    lengths_sorted = sorted({L for b in BUDGETS for L in FRAMES_PER_PARTICIPANT[b].values()})
    for u in range(UNIVERSES):
        for d in range(DRAWS):
            for slot in range(9):
                segs = []
                for L in lengths_sorted:
                    st = allocation_start(u, d, slot, L)
                    segs.append((st, st + L))
                # Longer segments must contain every shorter segment.
                for i, (s_short, e_short) in enumerate(segs):
                    for j in range(i + 1, len(segs)):
                        s_long, e_long = segs[j]
                        if not (s_long <= s_short and e_short <= e_long):
                            nesting_violations += 1
    assert nesting_violations == 0
    manifest = {
        "schema": "p6b0-allocation-manifest-v1",
        "stage": "P6-B0",
        "title": "Frozen public-safe anonymized allocation manifest for P6-B1/C/D planning",
        "status": "PLANNING_ONLY_NOT_AUTHORIZED_FOR_EXECUTION",
        "starting_commit": "61340753c36547be3aedf0f7ce13016765b9663b",
        "config_sha256": config_hash,
        "seed": SEED,
        "fold_seed": FOLD_SEED,
        "design": {
            "outer_folds": UNIVERSES,
            "outer_fit_participants": 9,
            "outer_held_participants": 3,
            "draws_per_fold": DRAWS,
            "budgets": list(BUDGETS),
            "primary_budgets": list(PRIMARY_BUDGETS),
            "supporting_budget": SUPPORTING_BUDGET,
            "n_participants": list(N_ALLOC),
            "primary_n_participants": [3, 9],
            "supporting_n_participant": 6,
            "frames_per_participant": {str(b): {str(n): L for n, L in d.items()} for b, d in FRAMES_PER_PARTICIPANT.items()},
            "support_frames_inclusive": [SUPPORT_START, SUPPORT_STOP],
            "support_frame_count": SUPPORT_COUNT,
            "allocation_policy": "AG(2,3) BIBD for N3; exact complements for N6; all nine for N9; full-support common-quantile contiguous segments; no placement/policy sweep",
            "inner_validation": {
                "folds": INNER_FOLDS,
                "validation_slots_per_fold": "N/3",
                "fit_slots_per_fold": "2N/3",
                "inner_fit_frames": "2B/3",
                "inner_validation_frames": "B/3",
                "partition_depends_only_on": "(universe, sorted allocated slot set)",
                "seed_payload": f"p6b0-inner3|{SEED}|<universe>|<pipe-joined-sorted-slots>",
                "participant_disjoint": True,
            },
            "allocations_expected": 432,
            "inner_unique_partition_sets_expected": 100,
            "temporal_nesting_violations": nesting_violations,
        },
        "representation_scope": {
            "primary_19ch_ordered_families": list(PRIMARY_FAMILIES),
            "primary_19ch_ordered_variants": {
                "C1": "C1_ORDERED4_19CH",
                "C2": "C2_ORDERED4_19CH",
                "F1": "CBRA_MOD_ORDERED4_800",
                "F2": "LABRAM_ORDERED4_800",
                "M1": "UBM_ORDERED2_1536",
                "M2": "BRAINOF_NATIVE_256",
            },
            "supporting_19ch_global_native_families": ["C1", "C2", "F1", "F2", "M1"],
            "supporting_19ch_global_native_variants": {
                "C1": "C1_GLOBAL_MEAN_19CH",
                "C2": "C2_GLOBAL_MEAN_19CH",
                "F1": "CBRA_MOD_GLOBAL_200",
                "F2": "LABRAM_GLOBAL_200",
                "M1": "UBM_GLOBAL_768",
            },
            "historical_26ch_bridge_families": ["C1", "C2", "F1", "F2"],
            "historical_26ch_bridge_variants": {
                "C1": "C1_HISTORICAL26_520",
                "C2": "C2_HISTORICAL26_1924",
                "F1": "CBRA_MOD_HISTORICAL26_800",
                "F2": "LABRAM_HISTORICAL26_800",
            },
            "identical_allocation_ids_across_representations": True,
            "identical_inner_partitions_across_representations": True,
            "note": "M1 UBM and M2 Brain-OF are excluded from the historical 26-channel bridge because P6-A1 qualified no 26-channel contract for them; upper-case historical 26-channel contract is separate and never pooled with 19-channel primary results.",
        },
        "universe_design": design,
        "inner_partitions": inner_defs,
        "allocations": allocations,
        "preserved_historical_contracts": {
            "p5_estimand_sign_convention": "G_r = NMSE_r(N3) - NMSE_r(N9); I_r = G_r - G_C1; negative I_r means smaller diversity benefit relative to band power, not necessarily better absolute prediction",
            "historical_support_frames_used": True,
            "no_concatenation_across_segments_or_scans": True,
            "no_outcome_dependent_allocation": True,
            "no_participant_identifiers_or_scan_ids_in_public_manifest": True,
        },
    }
    assert len(inner_defs) == 100
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(MANIFEST_PATH))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    manifest = build_manifest()
    text = json.dumps(manifest, indent=2)
    if args.check:
        current = Path(args.out).read_text(encoding="utf-8")
        if current != text:
            raise SystemExit("P6B0_ALLOCATION_MANIFEST.json does not match deterministic generation")
        print("manifest deterministic check PASS")
        return 0
    Path(args.out).write_text(text, encoding="utf-8")
    print(f"wrote {args.out}: allocations={len(manifest['allocations'])} inner_sets={len(manifest['inner_partitions'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
