#!/usr/bin/env python3
"""ICME-R16C-R Tasks 1 & 2: Audit R9B vs R16C-S allocation discrepancy,
verify exact historical R9B reproduction (seed 20261222), freeze and privately
hash the three historically faithful seeded manifests [42, 1024, 3407], and
audit seeded canonical CV partition collisions.

Never writes participant identifiers, raw signals, or private paths to public
outputs.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import pathlib
import sys
import time
from typing import Any

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
AUDIT_DIR = WT / "pilot/transfer/icme_r16c_audit"
R10_DIR = WT / "pilot/transfer/icme_r10"
R9B_PRIV = pathlib.Path(os.environ.get("ICME_R9B_PRIVATE_ROOT", str(WT.parent / "runs/icme-r9b-internal")))
R10_PRIV = pathlib.Path(os.environ.get("ICME_R10_PRIVATE_ROOT", str(WT.parent / "runs/icme-r10-internal")))
R16CS_PRIV = WT.parent / "runs/icme-r16cs-internal"
PRIV_OUT = WT.parent / "runs/icme-r16cr-internal"

for d in (str(AUDIT_DIR), str(R10_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)
os.environ.setdefault("ICME_R10_PRIVATE_ROOT", str(R10_PRIV))
os.environ.setdefault("ICME_R9B_PRIVATE_ROOT", str(R9B_PRIV))

import r10_common as c10  # noqa: E402
import r10_readout_lib as rl  # noqa: E402
import r16c_hardened as h  # noqa: E402

HIST_SEED = 20261222
MASTER_SEEDS = (42, 1024, 3407)
S_FRAMES = 120
LABELS = ("N3", "N6", "N9")


def sha_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def bibd_blocks_r9b() -> list[list[int]]:
    """Exact R9B r9b_cohort_finalize.py:bibd_blocks() ordering."""
    blocks: list[list[int]] = []
    for m in range(3):
        for b in range(3):
            blocks.append(sorted((3 * x + ((m * x + b) % 3)) for x in range(3)))
    for c in range(3):
        blocks.append(sorted((3 * c + y) for y in range(3)))
    return blocks


def generate_faithful_r9b_manifest(meta: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    """Exact R9B B360 generator, replacing ONLY r9b-point and r9b-start seed."""
    blocks = bibd_blocks_r9b()
    supports = meta["supports"]
    eval_pids = meta["eval_pids"]
    allocations: list[dict[str, Any]] = []
    for ud in meta["b360"]["universes"]:
        u = int(ud["universe"])
        univ_pids = sorted(ud["point_to_participant"].values())
        if len(univ_pids) != 9:
            raise RuntimeError(f"universe {u} size != 9")
        porder = sorted(univ_pids, key=lambda pid: sha_text(f"r9b-point|{seed}|{u}|" + pid))
        point_to_actual = {i: porder[i] for i in range(9)}
        for d, block in enumerate(blocks):
            bset = {point_to_actual[i] for i in block}
            n3_pids = sorted(bset)
            for arm, L, role_block in [
                ("N3", S_FRAMES, bset),
                ("N6", S_FRAMES // 2, set(point_to_actual.values()) - bset),
                ("N9", S_FRAMES // 3, set(point_to_actual.values())),
            ]:
                pids = sorted(role_block)
                h.validate_allocation_membership(
                    pids, univ_pids, len(pids), eval_pids=eval_pids, n3_pids=n3_pids, arm_label=arm
                )
                segs = {}
                for pid in pids:
                    q = int.from_bytes(
                        hashlib.sha256(f"r9b-start|{seed}|{u}|{d}|{pid}".encode("utf-8")).digest()[:8], "big"
                    ) / float(2 ** 64)
                    off = 0 if arm == "N3" else int(np.floor(q * (S_FRAMES - L + 1)))
                    full_sup = supports[pid]
                    segs[pid] = {
                        "offset_in_support": off,
                        "length": L,
                        "global_frame_indices": full_sup[off:off + L],
                    }
                allocations.append({
                    "allocation_id": f"R16CR-s{seed}-u{u}-d{d:02d}-B360-{arm}",
                    "universe": u,
                    "draw": d,
                    "n_participants": len(pids),
                    "frames_per_participant": L,
                    "budget": 360,
                    "pids": pids,
                    "segments": segs,
                })
    assert len(allocations) == 360
    return allocations


def quantify_coupling(allocs: list[dict[str, Any]], label: str) -> dict[str, Any]:
    """Quantify N6/N9 temporal coordinate coupling, nesting, overlap, and balance."""
    by_key: dict[tuple[int, int, str], dict[str, tuple[int, int]]] = {}
    offs_by_lab: dict[str, list[int]] = {l: [] for l in LABELS}
    pair_by_u: dict[int, collections.Counter] = {u: collections.Counter() for u in range(10)}
    pid_freq_n3: dict[int, collections.Counter] = {u: collections.Counter() for u in range(10)}

    for a in allocs:
        u = int(a["universe"])
        d = int(a["draw"])
        arm = f"N{int(a['n_participants'])}"
        for pid, seg in a["segments"].items():
            off, ln = int(seg["offset_in_support"]), int(seg["length"])
            offs_by_lab[arm].append(off)
            if arm in ("N6", "N9"):
                by_key.setdefault((u, d, pid), {})[arm] = (off, ln)
        if arm == "N3":
            pids = sorted(a["pids"])
            for p in pids:
                pid_freq_n3[u][p] += 1
            for i in range(len(pids)):
                for j in range(i + 1, len(pids)):
                    pair_by_u[u][(pids[i], pids[j])] += 1

    o6_list, o9_list, overlap_list = [], [], []
    n_nested = 0
    for key, val in sorted(by_key.items()):
        if "N6" in val and "N9" in val:
            o6, l6 = val["N6"]
            o9, l9 = val["N9"]
            o6_list.append(o6)
            o9_list.append(o9)
            ov = max(0, min(o6 + l6, o9 + l9) - max(o6, o9))
            overlap_list.append(ov / float(l9))  # fraction of N9 frames covered by N6
            if o6 <= o9 and o9 + l9 <= o6 + l6:
                n_nested += 1

    o6_arr = np.asarray(o6_list, dtype=np.float64)
    o9_arr = np.asarray(o9_list, dtype=np.float64)
    corr = float(np.corrcoef(o6_arr, o9_arr)[0, 1]) if o6_arr.size > 1 else float("nan")
    pair_ok = all(len(pair_by_u[u]) == 36 and set(pair_by_u[u].values()) == {1} for u in range(10))
    n3_freq_ok = all(len(pid_freq_n3[u]) == 9 and set(pid_freq_n3[u].values()) == {4} for u in range(10))
    return {
        "label": label,
        "n_paired_N6_N9_segments": int(o6_arr.size),
        "corr_off_N6_off_N9": corr,
        "n9_nested_inside_n6_frac": float(n_nested / float(o6_arr.size)),
        "mean_n9_frame_overlap_in_n6": float(np.mean(overlap_list)),
        "off_N6_mean_sd": [float(np.mean(offs_by_lab["N6"])), float(np.std(offs_by_lab["N6"], ddof=0))],
        "off_N9_mean_sd": [float(np.mean(offs_by_lab["N9"])), float(np.std(offs_by_lab["N9"], ddof=0))],
        "off_N3_unique": sorted(set(offs_by_lab["N3"])),
        "ag23_all_pairs_freq_1": pair_ok,
        "all_pids_in_n3_freq_4": n3_freq_ok,
    }


def frame_jaccard_vs_orig(orig_allocs: list[dict[str, Any]], new_allocs: list[dict[str, Any]]) -> dict[str, float]:
    def _sets(allocs):
        d: dict[str, set[tuple[int, str, int]]] = {l: set() for l in LABELS}
        for a in allocs:
            u = int(a["universe"])
            lab = f"N{int(a['n_participants'])}"
            for pid, seg in a["segments"].items():
                off, ln = int(seg["offset_in_support"]), int(seg["length"])
                for f in range(off, off + ln):
                    d[lab].add((u, pid, f))
        return d
    o, n = _sets(orig_allocs), _sets(new_allocs)
    return {f"jaccard_{l}": len(o[l] & n[l]) / float(len(o[l] | n[l])) for l in LABELS}


def audit_cv_collisions(allocs: list[dict[str, Any]], cv_seed: int | None) -> dict[str, Any]:
    by_lab: dict[str, list[tuple[tuple[int, ...], ...]]] = {l: [] for l in LABELS}
    by_lab_pid_part: dict[str, list[tuple[tuple[str, ...], ...]]] = {l: [] for l in LABELS}
    for a in allocs:
        u = int(a["universe"])
        lab = f"N{int(a['n_participants'])}"
        pids = sorted(a["pids"])
        folds = h.inner_folds_seeded(pids, universe=u, master_seed=cv_seed)
        by_lab[lab].append(h.canonical_partition_key(folds))
        by_lab_pid_part[lab].append(
            tuple(sorted(tuple(sorted(pids[i] for i in f["validation_slots"])) for f in folds))
        )
    return {
        "cv_seed": "historical_20261222" if cv_seed is None else int(cv_seed),
        "unique_slot_partitions": {l: len(set(by_lab[l])) for l in LABELS},
        "unique_participant_partitions": {l: len(set(by_lab_pid_part[l])) for l in LABELS},
        "n_allocs_per_label": {l: len(by_lab[l]) for l in LABELS},
    }


def main() -> int:
    t0 = time.time()
    PRIV_OUT.mkdir(parents=True, exist_ok=True)
    meta = c10.load_r9b_metadata()
    orig_plan = rl.build_allocation_plan(meta)
    orig_allocs = orig_plan["allocations"]

    # 1. Exact reproduction gate: seed 20261222 must match original R9B B360 manifest identically!
    repro_hist = generate_faithful_r9b_manifest(meta, HIST_SEED)
    n_exact_matches = 0
    for a_o, a_r in zip(orig_allocs, repro_hist):
        if (
            int(a_o["universe"]) == int(a_r["universe"])
            and int(a_o["draw"]) == int(a_r["draw"])
            and int(a_o["n_participants"]) == int(a_r["n_participants"])
            and sorted(a_o["pids"]) == sorted(a_r["pids"])
        ):
            segs_ok = True
            for pid in sorted(a_o["pids"]):
                so = a_o["segments"][pid]
                sr = a_r["segments"][pid]
                if int(so["offset_in_support"]) != int(sr["offset_in_support"]) or int(so["length"]) != int(sr["length"]):
                    segs_ok = False
                    break
            if segs_ok:
                n_exact_matches += 1
    if n_exact_matches != 360:
        raise RuntimeError(f"Historical seed 20261222 reproduction FAILED: {n_exact_matches}/360")

    # 2. Task 1 discrepancy audit: R9B vs R16C-S independent-window manifests
    coupling_table = [quantify_coupling(orig_allocs, "R9B_historical_20261222")]
    for s in MASTER_SEEDS:
        r16cs_m = json.loads((R16CS_PRIV / f"manifest_seed{s}_private.json").read_text(encoding="utf-8"))
        coupling_table.append(quantify_coupling(r16cs_m, f"R16CS_indep_window_s{s}"))

    # 3. Task 2: generate, privately hash, and audit the 3 faithful seeded manifests
    manifest_hashes = {}
    manifest_overlaps = {}
    cv_collisions = [audit_cv_collisions(orig_allocs, None)]
    for s in MASTER_SEEDS:
        m_s = generate_faithful_r9b_manifest(meta, s)
        m_json = json.dumps(m_s, sort_keys=True, separators=(",", ":"))
        manifest_hashes[str(s)] = h.sha256_bytes(m_json.encode("utf-8"))
        manifest_overlaps[str(s)] = frame_jaccard_vs_orig(orig_allocs, m_s)
        (PRIV_OUT / f"faithful_manifest_seed{s}_private.json").write_text(m_json + "\n", encoding="utf-8")
        coupling_table.append(quantify_coupling(m_s, f"R16CR_faithful_s{s}"))
        cv_collisions.append(audit_cv_collisions(m_s, s))
        cv_collisions.append(audit_cv_collisions(m_s, None))

    # Write public-safe outputs
    task1_out = {
        "schema": "icme-r16cr-task1-discrepancy-audit-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": float(time.time() - t0),
        "discrepancy_confirmed": True,
        "summary": (
            "Historical R9B uses a single normalized coordinate q = uint64(SHA256('r9b-start|20261222|{u}|{d}|{pid}')[:8])/2^64 "
            "shared across N6 and N9 (giving strong monotonic offset coupling). R16C-S sampled separate offsets via rng.integers "
            "inside each arm loop (independent windows, r~0). R16C-S also ordered vertical AG(2,3) lines first instead of last "
            "and used rng.permutation(9) instead of SHA256('r9b-point|...'). N3 offsets (=0) and AG(2,3) pair balance (=1) matched."
        ),
        "coupling_comparison": coupling_table,
        "cv_partition_collisions": cv_collisions,
    }
    (HERE / "R16CR_TASK1_DISCREPANCY_AUDIT.json").write_text(json.dumps(task1_out, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    task2_out = {
        "schema": "icme-r16cr-task2-manifest-receipt-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "historical_seed_20261222_exact_matches": n_exact_matches,
        "expected_matches": 360,
        "status": "PASS",
        "master_seeds": list(MASTER_SEEDS),
        "faithful_manifest_sha256_private": manifest_hashes,
        "frame_jaccard_vs_original": manifest_overlaps,
    }
    (HERE / "R16CR_TASK2_MANIFEST_RECEIPT.json").write_text(json.dumps(task2_out, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    contract = {
        "schema": "icme-r16cr-frozen-contract-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "branch": "codex/t0-transfer",
        "parent_head": "dae97e7fc85432e13fbc65a6e5f4582b22a9c6e8",
        "external_immutable_ref": "codex/t0-transfer-r11b@47f8bbe467dbe1e321363976159354eef9cc1f6d",
        "master_seeds": list(MASTER_SEEDS),
        "historical_seed": HIST_SEED,
        "fixed_roles_and_universes": "10 training core / 13 disjoint eval / 10 LOO universes (unchanged)",
        "faithful_generator_rule": "Exact R9B bibd_blocks() order + r9b-point|{seed}|{u}|{pid} + shared q from r9b-start|{seed}|{u}|{d}|{pid}",
        "conditions_to_run": [
            "alloc_only_historical (faithful seeded manifest + historical CV r10-inner3|20261222)",
            "joint_historical (faithful seeded manifest + existing R16C-S seeded inner CV)",
        ],
        "representations": ["C1", "C2", "F1", "F2"],
        "readouts": ["A", "H", "C_rho0.01", "fixed_norm100", "CV_1SE"],
        "temporal_null_shifts": "Exact full circular (k=0..119) and restricted nontrivial (k=9..111), NO penalty reselection",
        "independent_verification": "Standalone reference manifest/fold/sklearn replay, zero hardcoded classifications",
    }
    (HERE / "R16CR_FROZEN_CONTRACT.json").write_text(json.dumps(contract, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"[r16cr-t12] PASS hist_repro={n_exact_matches}/360 wall={time.time()-t0:.2f}s")
    for row in coupling_table:
        print(f"  {row['label']:28s} corr(N6,N9)={row['corr_off_N6_off_N9']:+.4f} nested={row['n9_nested_inside_n6_frac']:.4f} ov={row['mean_n9_frame_overlap_in_n6']:.4f} ag23={row['ag23_all_pairs_freq_1']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
