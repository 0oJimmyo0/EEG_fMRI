#!/usr/bin/env python3
"""ICME-R13A Task 2: Deterministic outcome-independent allocation manifests.

- ds003768 (B270 primary S=90, B180 sensitivity S=60 nested):
    Reproduces exact R9B/R10 AG(2,3) 12-block pair-balanced BIBD across 10 LOO
    9-participant universes (360 allocations/budget; N6 = U \\ N3; N9 = U).
- ds002725 (B360 primary S=120, B180 sensitivity S=60 nested):
    All C(6,3) = 20 three-participant N3 subsets of the 6 training participants,
    paired with N6 over all 6 training participants across two prospectively frozen
    disjoint temporal blocks (early/late halves). Explicit canonical N6
    deduplication ID prevents repeated identical N6 fits from inflating n_eff!
Zero fMRI target access.
"""
from __future__ import annotations

import itertools
import json
import pathlib
import sys
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from r13a_common import (  # noqa: E402
    PRIV, hash_u64, load_cfg, load_eeg_only_ds002725, load_eeg_only_ds003768,
    sha256_text, utc, write_json,
)


def ag23_bibd_blocks() -> list[list[int]]:
    """Exact R9B/R10 AG(2,3) affine plane: 12 blocks of size 3 on 9 points."""
    blocks = []
    for m in range(3):
        for b in range(3):
            blocks.append(sorted((3 * x + ((m * x + b) % 3)) for x in range(3)))
    for c in range(3):
        blocks.append(sorted((3 * c + y) for y in range(3)))
    # Verify exact pair balance: every unordered pair occurs in EXACTLY 1 block
    counts: dict[tuple[int, int], int] = {}
    for blk in blocks:
        for i, j in itertools.combinations(blk, 2):
            counts[(i, j)] = counts.get((i, j), 0) + 1
    assert len(blocks) == 12 and len(counts) == 36 and all(v == 1 for v in counts.values())
    return blocks


def inner_3fold_slots(seed_payload: str, n_participants: int) -> list[dict]:
    assert n_participants in (3, 6, 9)
    rng = np.random.default_rng(hash_u64(seed_payload))
    perm = [int(x) for x in rng.permutation(np.arange(n_participants, dtype=np.int64))]
    chunk = n_participants // 3
    folds = []
    for k in range(3):
        val = sorted(perm[k * chunk: (k + 1) * chunk])
        fit_s = sorted(set(range(n_participants)) - set(val))
        folds.append({"inner_fold": k, "fit_slots": fit_s, "validation_slots": val})
    return folds


def build_ds003768(roles: dict, budget: str, S: int, L_map: dict[str, int]) -> tuple[dict, dict]:
    train = sorted(roles["train_core_ids"])
    supports = roles["support_indices_" + budget]
    tc_order = sorted(train, key=lambda p: sha256_text(f"r13a-uorder|20261223|ds003768|{p}"))
    blocks = ag23_bibd_blocks()
    universes = []
    total_alloc = 0
    for u in range(10):
        omitted = tc_order[u]
        universe = [p for p in tc_order if p != omitted]
        assert len(universe) == 9
        porder = sorted(universe, key=lambda p: sha256_text(f"r13a-point|20261223|ds003768|{u}|{p}"))
        pt_map = {i: porder[i] for i in range(9)}
        draws = []
        for d, blk in enumerate(blocks):
            bset = {pt_map[i] for i in blk}
            arms = {}
            for arm, N, role_set in [
                ("N3", 3, bset),
                ("N6", 6, set(universe) - bset),
                ("N9", 9, set(universe)),
            ]:
                L = L_map[arm]
                assert N * L == S * 3
                segs = {}
                for pid in sorted(role_set):
                    q = hash_u64(f"r13a-start|20261223|ds003768|{budget}|{u}|{d}|{pid}") / float(2 ** 64)
                    off = 0 if arm == "N3" else int(np.floor(q * (S - L + 1)))
                    assert 0 <= off and off + L <= S
                    segs[pid] = {
                        "offset_in_support": off, "length": L,
                        "global_frame_indices": supports[pid][off: off + L],
                    }
                sp = f"r13a-inner3|20261223|ds003768|{budget}|{u}|" + "|".join(sorted(role_set))
                arms[arm] = {
                    "n_participants": N, "frames_per_participant": L, "total_frames": N * L,
                    "segments": segs, "inner_folds": inner_3fold_slots(sp, N),
                }
                total_alloc += 1
            assert set(arms["N6"]["segments"]) == set(universe) - set(arms["N3"]["segments"])
            draws.append({"draw": d, "bibd_block_points": blk, "arms": arms})
        universes.append({"universe": u, "omitted_training_core": omitted, "point_to_participant": pt_map, "draws": draws})
    priv = {
        "budget": budget, "support_frames": S, "total_budget_frames": S * 3,
        "L_by_arm": L_map, "n_universes": 10, "n_draws_per_universe": 12,
        "total_allocations": total_alloc, "pair_balance_verified": True,
        "universes": universes,
    }
    pub = {
        "budget": budget, "support_frames": S, "total_budget_frames": S * 3,
        "L_by_arm": L_map, "n_universes": 10, "n_draws_per_universe": 12,
        "total_allocations": total_alloc, "pair_balance_exact_1": True,
        "n6_disjoint_complement_of_n3": True,
        "evaluation_participant_n": len(roles["untouched_eval_ids"]),
        "min_two_sided_signflip_p": 2.0 / (2 ** len(roles["untouched_eval_ids"])),
    }
    return priv, pub


def build_ds002725(roles: dict, budget: str, S: int) -> tuple[dict, dict]:
    train = sorted(roles["train_core_ids"])
    assert len(train) == 6
    supports = roles["support_indices_" + budget]
    L3, L6 = S, S // 2
    assert 3 * L3 == 6 * L6 == S * 3 and S % 2 == 0

    # Two prospectively frozen disjoint temporal blocks for N6 (early / late halves)
    canonical_n6 = {}
    for b_idx, off in ((0, 0), (1, L6)):
        cid = f"ds002725-{budget}-N6-canon-block{b_idx}"
        segs = {
            pid: {"offset_in_support": off, "length": L6, "global_frame_indices": supports[pid][off: off + L6]}
            for pid in train
        }
        sp = f"r13a-inner3|20261223|ds002725|{budget}|canon-block{b_idx}|" + "|".join(train)
        canonical_n6[cid] = {
            "canonical_id": cid, "temporal_block": b_idx, "offset_in_support": off,
            "length": L6, "n_participants": 6, "total_frames": 6 * L6,
            "segments": segs, "inner_folds": inner_3fold_slots(sp, 6),
        }
    # Verify disjointness of the two N6 temporal blocks within every participant
    for pid in train:
        g0 = set(canonical_n6[f"ds002725-{budget}-N6-canon-block0"]["segments"][pid]["global_frame_indices"])
        g1 = set(canonical_n6[f"ds002725-{budget}-N6-canon-block1"]["segments"][pid]["global_frame_indices"])
        assert not (g0 & g1) and len(g0) == L6 and len(g1) == L6

    # ALL C(6,3) = 20 three-participant subsets for N3
    subsets = [list(c) for c in itertools.combinations(train, 3)]
    assert len(subsets) == 20
    draws = []
    for d, pids in enumerate(subsets):
        segs3 = {
            pid: {"offset_in_support": 0, "length": L3, "global_frame_indices": supports[pid][:L3]}
            for pid in pids
        }
        sp3 = f"r13a-inner3|20261223|ds002725|{budget}|sub{d:02d}|" + "|".join(pids)
        draws.append({
            "draw": d,
            "n3": {
                "allocation_id": f"ds002725-{budget}-N3-sub{d:02d}",
                "n_participants": 3, "frames_per_participant": L3, "total_frames": 3 * L3,
                "pids": pids, "segments": segs3, "inner_folds": inner_3fold_slots(sp3, 3),
            },
            "paired_n6_canonical_ids": [
                f"ds002725-{budget}-N6-canon-block0",
                f"ds002725-{budget}-N6-canon-block1",
            ],
            "note_n6_dedup": "Reference canonical N6 fits ONLY; do NOT replicate N6 20x as independent evidence.",
        })
    priv = {
        "budget": budget, "support_frames": S, "total_budget_frames": S * 3,
        "L_by_arm": {"N3": L3, "N6": L6}, "n_n3_subsets": 20, "n_unique_n6_fits": 2,
        "n9_feasible": False, "canonical_n6_fits": canonical_n6, "draws": draws,
        "temporal_weighting_rule": "Equal weight 0.5 each over disjoint N6 blocks 0 and 1; equal weight 1/20 over all C(6,3)=20 N3 subsets; aggregated within evaluation participant first.",
        "deduplication_rule": "Unique N6 predictions computed ONCE per temporal block (2 fits total) before subtracting from participant-averaged N3; repeated references never inflate n_eff.",
    }
    pub = {
        "budget": budget, "support_frames": S, "total_budget_frames": S * 3,
        "L_by_arm": {"N3": L3, "N6": L6}, "n_n3_subsets": 20, "n_unique_n6_fits": 2,
        "n6_temporal_blocks_disjoint": True, "n9_feasible": False,
        "evaluation_participant_n": len(roles["untouched_eval_ids"]),
        "min_two_sided_signflip_p": 0.0625,
        "scientific_role": "exploratory_shared_stimulus_cannot_reach_alpha_005_exact_signflip",
    }
    return priv, pub


def verify_zero_contamination_and_nesting(ds_roles: dict, loader, dev_set: set, prim_b: str, sens_b: str, tr_samples: int):
    for pid in sorted(ds_roles["train_core_ids"] + ds_roles["untouched_eval_ids"]):
        alias = ds_roles["alias_by_pid"][pid]
        d = loader(alias, pid in dev_set)
        sp_p = ds_roles[f"support_indices_{prim_b}"][pid]
        sp_s = ds_roles[f"support_indices_{sens_b}"][pid]
        assert np.all(np.diff(d["triggers200"][sp_p]) == tr_samples)
        assert np.all(np.diff(d["triggers200"][sp_s]) == tr_samples)
        assert all(d["valid_mask"][i] for i in sp_p)
        assert set(sp_s) <= set(sp_p)


def main():
    roles = json.loads((PRIV / "manifests/r13a_roles_private.json").read_text())
    p68_270, u68_270 = build_ds003768(roles["ds003768"], "B270", 90, {"N3": 90, "N6": 45, "N9": 30})
    p68_180, u68_180 = build_ds003768(roles["ds003768"], "B180", 60, {"N3": 60, "N6": 30, "N9": 20})
    p25_360, u25_360 = build_ds002725(roles["ds002725"], "B360", 120)
    p25_180, u25_180 = build_ds002725(roles["ds002725"], "B180", 60)

    # Verify zero contamination, exact TR spacing, and strict B180 nestedness without reading targets!
    verify_zero_contamination_and_nesting(
        roles["ds003768"], load_eeg_only_ds003768, set(roles["ds003768"]["dev_only_ids"]), "B270", "B180", 420
    )
    verify_zero_contamination_and_nesting(
        roles["ds002725"], load_eeg_only_ds002725, set(roles["ds002725"]["dev_only_ids"]), "B360", "B180", 400
    )

    priv_out = {
        "schema": "icme-r13a-allocations-private-v1", "created_utc": utc(),
        "ds003768": {"B270": p68_270, "B180": p68_180},
        "ds002725": {"B360": p25_360, "B180": p25_180},
    }
    write_json(PRIV / "manifests/r13a_allocations_private.json", priv_out, private=True)

    pub_out = {
        "schema": "icme-r13a-task2-allocation-summary-v1", "created_utc": utc(),
        "ds003768": {"B270": u68_270, "B180": u68_180},
        "ds002725": {"B360": u25_360, "B180": u25_180},
        "nested_support_verified": True, "zero_contamination_verified": True, "zero_target_access": True,
    }
    write_json(HERE / "R13A_TASK2_ALLOCATION_SUMMARY.json", pub_out)
    print(json.dumps(pub_out, indent=2))


if __name__ == "__main__":
    main()
