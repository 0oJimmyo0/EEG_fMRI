#!/usr/bin/env python3
"""ICME-R10 Task 1: audit frozen R9B contracts and manifests before any sealed access.

Reads only public R9B freeze/amendment files and private R9B metadata/manifests.
Training-core cache arrays may be inspected for technical contract verification;
sealed evaluation signal/target/feature arrays are NOT opened here.
Writes a public-safe audit report and a private detailed audit receipt.
"""
from __future__ import annotations

import hashlib
import pathlib
import json
from typing import Any

import numpy as np

import r10_common as c

HERE = c.HERE
R9B_PUBLIC = HERE.parent / "icme_r9b"
R9B_PRIV = c.R9B_PRIV


def sha_file(p: pathlib.Path) -> str:
    return c.sha256_file(p)


def hash_json_roundtrip(obj: Any) -> str:
    return c.sha256_bytes(c.canonical_json(obj).encode())


def audit_public_hashes() -> dict[str, Any]:
    checks = {}
    freeze = c.load_json(R9B_PUBLIC / "R9B_PROTOCOL_FREEZE_MANIFEST.json")
    for name, expected in freeze["frozen_files_sha256"].items():
        p = R9B_PUBLIC / name
        checks[f"original_freeze_file:{name}"] = bool(p.is_file() and sha_file(p) == expected)
    orig_sha = sha_file(R9B_PUBLIC / "R9B_PROTOCOL_FREEZE_MANIFEST.json")
    v1 = c.load_json(R9B_PUBLIC / "R9B_PROTOCOL_AMENDMENT_MANIFEST.json")
    v2 = c.load_json(R9B_PUBLIC / "R9B_PROTOCOL_AMENDMENT_V2_MANIFEST.json")
    v3 = c.load_json(R9B_PUBLIC / "R9B_PROTOCOL_AMENDMENT_V3_MANIFEST.json")
    checks["v1_preserves_original_manifest"] = v1["preserves_original_freeze_manifest_sha256"] == orig_sha
    checks["v2_preserves_original_manifest"] = v2["preserves_original_freeze_manifest_sha256"] == orig_sha
    checks["v3_preserves_original_manifest"] = v3["preserves_original_freeze_manifest_sha256"] == orig_sha
    checks["v2_preserves_v1_manifest"] = v2["preserves_v1_manifest_sha256"] == sha_file(
        R9B_PUBLIC / "R9B_PROTOCOL_AMENDMENT_MANIFEST.json"
    )
    checks["v3_preserves_v2_manifest"] = v3["preserves_v2_manifest_sha256"] == sha_file(
        R9B_PUBLIC / "R9B_PROTOCOL_AMENDMENT_V2_MANIFEST.json"
    )
    for label, doc in [("v1", v1), ("v2", v2), ("v3", v3)]:
        for name, expected in doc["amended_files_sha256"].items():
            p = R9B_PUBLIC / name
            checks[f"{label}_file:{name}"] = bool(p.is_file() and sha_file(p) == expected)
    proto = c.load_json(R9B_PUBLIC / "R9B_EXTERNAL_PROTOCOL_FROZEN.json")
    checks["dataset_pin_matches"] = (
        proto["dataset_pin"]["openneuro_id"] == c.DATASET_PIN["dataset"]
        and proto["dataset_pin"]["tag"] == c.DATASET_PIN["version"]
        and proto["dataset_pin"]["commit"] == c.DATASET_PIN["commit"]
        and proto["dataset_pin"]["doi"] == c.DATASET_PIN["doi"]
        and proto["dataset_pin"]["license"] == c.DATASET_PIN["license"]
    )
    return {"checks": checks, "all_pass": all(checks.values())}


def bibd_blocks() -> list[list[int]]:
    blocks = []
    for m in range(3):
        for b in range(3):
            blocks.append(sorted(3 * x + ((m * x + b) % 3) for x in range(3)))
    for cc in range(3):
        blocks.append(sorted(3 * cc + y for y in range(3)))
    return blocks


def hash_u64(payload: str) -> int:
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "big")


def audit_manifests(meta: dict[str, Any]) -> dict[str, Any]:
    elig = meta["eligibility"]
    sealed = meta["sealed"]
    alloc = meta["allocation"]
    b360 = meta["b360"]
    train = meta["train_pids"]
    ev = meta["eval_pids"]
    rows = meta["rows"]
    supports = meta["supports"]
    out: dict[str, Any] = {}
    out["counts"] = {
        "eligible_B360": len(rows),
        "training_core": len(train),
        "untouched_evaluation": len(ev),
        "pilot_aliases_in_training_core": sum(1 for r in rows if r.get("public") and r["actual_private"] in train),
        "pilot_aliases_in_untouched_eval": sum(1 for r in rows if r.get("public") and r["actual_private"] in ev),
        "B720_eligible_not_used": elig.get("n_B720_eligible"),
    }
    out["role_partition_disjoint"] = bool(len(set(train)) == 10 and len(set(ev)) == 13 and not (set(train) & set(ev)))
    out["eligible_set_matches_rows"] = set(meta["alias_by_pid"]) == set(train) | set(ev)
    out["duplicate_processed_signal_hashes"] = elig.get("duplicate_count")
    out["role_rule_verified"] = False
    expected_train = sorted(
        [r["actual_private"] for r in rows],
        key=lambda pid: hashlib.sha256(("r9b-role|20261222|" + pid).encode()).hexdigest(),
    )[:10]
    out["role_rule_verified"] = sorted(expected_train) == train
    # Center support rule and metadata-only length checks.
    support_checks = []
    for r in rows:
        pid = r["actual_private"]
        span = r["longest_span_inclusive"]
        a, b = int(span[0]), int(span[1])
        length = b - a + 1
        start = a + (length - 120) // 2
        expected_sup = list(range(start, start + 120))
        support_checks.append(supports[pid] == expected_sup)
    out["B360_support_centered_rule_all_23"] = all(support_checks)
    # Allocation formula reconstruction.
    blocks = bibd_blocks()
    univ_ok = True
    block_ok = True
    segment_ok = True
    nested_ok = True
    omitted = []
    for u, ud in enumerate(meta["universes"]):
        uidx = int(ud["universe"])
        omitted.append(ud["omitted_training_core"])
        universe = sorted(set(train) - {ud["omitted_training_core"]})
        porder = sorted(
            universe, key=lambda pid: hashlib.sha256(f"r9b-point|20261222|{u}|{pid}".encode()).hexdigest()
        )
        p2p = {str(i): porder[i] for i in range(9)}
        univ_ok &= (uidx == u and sorted(p2p.values()) == universe and p2p == ud["point_to_participant"])
        univ_ok &= len(ud["draws"]) == 12
        for d, draw in enumerate(ud["draws"]):
            block = blocks[d]
            block_ok &= draw["bibd_block_points"] == block
            pids_for_block = {p2p[str(i)] for i in block}
            n3 = set(draw["arms"]["N3"]["segments"])
            n6 = set(draw["arms"]["N6"]["segments"])
            n9 = set(draw["arms"]["N9"]["segments"])
            nested_ok &= (
                draw["draw"] == d
                and len(n3) == 3
                and len(n6) == 6
                and len(n9) == 9
                and n3 == pids_for_block
                and n6 == set(universe) - n3
                and n9 == set(universe)
                and not (n3 & n6)
                and (n3 | n6) == n9
            )
            for arm, L in [("N3", 120), ("N6", 60), ("N9", 40)]:
                ainfo = draw["arms"][arm]
                segment_ok &= (
                    int(ainfo["frames_per_participant"]) == L
                    and int(ainfo["n_participants"]) == {120: 3, 60: 6, 40: 9}[L]
                    and int(ainfo["total_frames"]) == 360
                )
                for pid, seg in ainfo["segments"].items():
                    q = hash_u64(f"r9b-start|20261222|{u}|{d}|{pid}") / float(2**64)
                    off = 0 if arm == "N3" else int(np.floor(q * (120 - L + 1)))
                    expected = supports[pid][off : off + L]
                    segment_ok &= (
                        int(seg["length"]) == L
                        and int(seg["offset_in_support"]) == off
                        and seg["global_frame_indices"] == expected
                    )
    out["universes_10_unique_core_omissions"] = bool(len(omitted) == 10 and sorted(omitted) == sorted(train))
    out["universe_point_mapping_verified"] = bool(univ_ok)
    out["BIBD_12_blocks_and_complements_verified"] = bool(block_ok and nested_ok)
    out["segment_offsets_lengths_nesting_verified"] = bool(segment_ok)
    # Pair balance counts across 12 draws per universe.
    bibd_pair_ok = True
    for ud in meta["universes"]:
        counts = {}
        for draw in ud["draws"]:
            n3 = sorted(draw["arms"]["N3"]["segments"])
            for i in range(len(n3)):
                for j in range(i + 1, len(n3)):
                    counts[(n3[i], n3[j])] = counts.get((n3[i], n3[j]), 0) + 1
        bibd_pair_ok &= len(counts) == 36 and all(v == 1 for v in counts.values())
        appear = {pid: 0 for pid in ud["point_to_participant"].values()}
        for draw in ud["draws"]:
            for pid in draw["arms"]["N3"]["segments"]:
                appear[pid] += 1
        bibd_pair_ok &= all(v == 4 for v in appear.values())
    out["BIBD_pair_balance_each_pair_once_each_pid_4of12"] = bool(bibd_pair_ok)
    out["single_universal_allocation_manifest_for_all_representations"] = (
        c.load_json(c.R9B_PRIV / "R9B_ALLOCATION_MANIFEST_PRIVATE.json").get("schema")
        == "r9b-allocation-manifest-private-v1"
    )
    out["B360_qualified"] = bool(b360["qualified"])
    out["B360_n_eligible_train_eval"] = [b360["n_eligible"], b360["n_training_core"], b360["n_untouched_evaluation"]]
    return out


def audit_cache_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    """Check file presence/headers for all 23; inspect values for training core only."""
    rows = {r["actual_private"]: r for r in meta["rows"]}
    required = [
        "eeg200_19ch_uv_private.npy",
        "eeg15_19ch_filtered_private.npy",
        "difumo64_targets_raw_private.npy",
        "difumo64_targets_resid_private.npy",
        "nuisance_matrix_private.npy",
        "support_masks_private.npz",
    ]
    all_present = True
    shapes_ok = True
    details = []
    for pid in sorted(meta["alias_by_pid"]):
        d = c.participant_alias_dir(meta, pid)
        present = all((d / n).is_file() and (d / n).stat().st_size > 0 for n in required)
        all_present &= present
        eeg = np.load(d / "eeg200_19ch_uv_private.npy", mmap_mode="r")
        tr = np.load(d / "difumo64_targets_resid_private.npy", mmap_mode="r")
        nui = np.load(d / "nuisance_matrix_private.npy", mmap_mode="r")
        alias = meta["alias_by_pid"][pid]
        # Expected nvol from target cache header; no values read for any participant.
        nvol = int(tr.shape[0])
        local_ok = (
            eeg.ndim == 2
            and eeg.shape[0] == 19
            and tr.ndim == 2
            and tr.shape[1] == 64
            and nui.ndim == 2
            and nui.shape == (nvol, 33)
            and all(len(meta["supports"][pid]) == 120 for _ in [0])
            and max(meta["supports"][pid]) < nvol
        )
        shapes_ok &= local_ok
        details.append({"pid": pid, "alias": alias, "present": present, "header_shapes_ok": bool(local_ok), "nvol": nvol})
    train_checks = []
    for pid in meta["train_pids"]:
        d = c.participant_alias_dir(meta, pid)
        raw = np.load(d / "difumo64_targets_raw_private.npy").astype(np.float64)
        resid = np.load(d / "difumo64_targets_resid_private.npy").astype(np.float64)
        nui = np.load(d / "nuisance_matrix_private.npy").astype(np.float64)
        eeg = np.load(d / "eeg200_19ch_uv_private.npy", mmap_mode="r")
        masks = np.load(d / "support_masks_private.npz")
        sup = meta["supports"][pid]
        beta, *_ = np.linalg.lstsq(nui, raw, rcond=None)
        reconstructed = raw - nui @ beta
        max_abs = float(np.max(np.abs(resid - reconstructed)))
        raw_scale = max(1.0, float(np.max(np.abs(raw))))
        rel_frob = float(np.linalg.norm(resid - reconstructed) / max(np.linalg.norm(resid), 1e-12))
        rank = int(np.linalg.matrix_rank(nui))
        valid = masks["valid"]
        sup_valid = bool(np.all(valid[np.asarray(sup, dtype=int)]))
        train_checks.append({
            "pid": pid,
            "nvol": int(raw.shape[0]),
            "nuisance_rank": rank,
            "nuisance_full_rank": bool(rank == 33),
            "residual_reconstruction_max_abs": max_abs,
            "residual_reconstruction_rel_frob": rel_frob,
            "residual_reconstruction_pass": bool(max_abs <= 1e-6 * raw_scale and rel_frob <= 1e-6),
            "raw_scale_max_abs": raw_scale,
            "eeg_shape": list(eeg.shape),
            "support_frames_120_valid": sup_valid,
            "raw_finite": bool(np.isfinite(raw).all()),
            "resid_finite": bool(np.isfinite(resid).all()),
            "nuisance_finite": bool(np.isfinite(nui).all()),
        })
    return {
        "required_files_present_all_23": bool(all_present),
        "cache_header_shapes_ok_all_23": bool(shapes_ok),
        "training_core_value_checks": train_checks,
        "training_core_all_pass": all(
            x["nuisance_full_rank"] and x["residual_reconstruction_pass"] and x["support_frames_120_valid"]
            and x["raw_finite"] and x["resid_finite"] and x["nuisance_finite"] for x in train_checks
        ),
        "sealed_eval_signal_values_read": False,
        "private_headers": details,
    }


def main() -> int:
    meta = c.load_r9b_metadata()
    pub_hashes = audit_public_hashes()
    manifests = audit_manifests(meta)
    cache = audit_cache_metadata(meta)
    # Documentation discrepancy inspection on already-committed R9B final report.
    report_txt = (R9B_PUBLIC / "FINAL_R9B_REPORT.md").read_text(encoding="utf-8")
    overstatement = "permanently excluded from evaluation and all roles" in report_txt
    pilots_in_train = manifests["counts"]["pilot_aliases_in_training_core"]
    pilots_in_eval = manifests["counts"]["pilot_aliases_in_untouched_eval"]
    discrepancies = []
    if overstatement and pilots_in_train == 2 and pilots_in_eval == 0:
        discrepancies.append({
            "id": "R9B_FINAL_REPORT_PILOT_ALL_ROLES_OVERSTATEMENT",
            "written_contract": "FINAL_R9B_REPORT.md says pilots are excluded from evaluation and all roles.",
            "actual_frozen_manifest": "Both public technical-pilot aliases are assigned to training_core (10-member pool), neither to untouched_evaluation (13-member sealed set); protocol sections 2/5 and R9B eligibility/sealed/allocation manifests assign roles deterministically over all 23 eligible participants.",
            "authoritative_for_R10": "actual frozen R9B protocol sections 2/5 plus private eligibility/sealed/allocation manifests; R10 prompt also expects 23 eligible, 10 training-core, 13 untouched eval with pilots outside evaluation.",
            "action": "No silent repair or rewriting of R9B artifacts; documented discrepancy; R10 uses actual frozen manifests unchanged.",
            "severity": "documentation_overstatement_no_manifest_change",
        })
    base_ok = bool(
        pub_hashes["all_pass"]
        and manifests["role_partition_disjoint"]
        and manifests["eligible_set_matches_rows"]
        and manifests["role_rule_verified"]
        and manifests["B360_support_centered_rule_all_23"]
        and manifests["universes_10_unique_core_omissions"]
        and manifests["universe_point_mapping_verified"]
        and manifests["BIBD_12_blocks_and_complements_verified"]
        and manifests["segment_offsets_lengths_nesting_verified"]
        and manifests["BIBD_pair_balance_each_pair_once_each_pid_4of12"]
        and manifests["B360_qualified"]
        and cache["required_files_present_all_23"]
        and cache["cache_header_shapes_ok_all_23"]
        and cache["training_core_all_pass"]
    )
    public = {
        "schema": "r10-r9b-manifest-audit-v1",
        "stage": "ICME-R10",
        "created_utc": c.now_utc(),
        "dataset_pin": c.DATASET_PIN,
        "R9B_public_freeze_and_amendment_hash_checks": pub_hashes,
        "manifest_checks": manifests,
        "cache_checks_public_summary": {
            "required_files_present_all_23": cache["required_files_present_all_23"],
            "cache_header_shapes_ok_all_23": cache["cache_header_shapes_ok_all_23"],
            "training_core_all_pass": cache["training_core_all_pass"],
            "sealed_eval_signal_values_read": False,
            "training_core_checks_aggregate": {
                "n": len(cache["training_core_value_checks"]),
                "all_nuisance_rank_33": all(x["nuisance_full_rank"] for x in cache["training_core_value_checks"]),
                "all_support_frames_120_valid": all(x["support_frames_120_valid"] for x in cache["training_core_value_checks"]),
                "max_residual_reconstruction_abs": max(x["residual_reconstruction_max_abs"] for x in cache["training_core_value_checks"]),
                "max_residual_reconstruction_rel_frob": max(x["residual_reconstruction_rel_frob"] for x in cache["training_core_value_checks"]),
                "residual_reconstruction_rule": "abs<=1e-6*max(1,max|raw|) and relative Frobenius<=1e-6 (float32 storage tolerance)",
            },
        },
        "documentation_discrepancies": discrepancies,
        "manifest_and_protocol_audit_pass": base_ok,
        "sealed_eval_accessed": False,
        "scope_note": "B360 only; B720 not used; no S1 experiment; no additional dataset; no R9B artifact modified.",
    }
    c.write_json(HERE / "R9B_MANIFEST_AUDIT.json", public)
    md = [
        "# ICME-R10 Task 1 — R9B Manifest and Contract Audit\n\n",
        f"**Created UTC:** {public['created_utc']}. **Manifest/protocol audit pass:** `{base_ok}`.\n",
        "**Dataset pin:** ds007216 v1.2.0, commit `b39a218f49dc980913abcb28a841987014b07832`, CC0.\n\n",
        "## Verified frozen inputs\n",
        f"- R9B public freeze/amendment hash checks: `{pub_hashes['all_pass']}` (original freeze, Amendments V1–V3 and their manifest chains).\n",
        f"- Eligible B360 participants: **{manifests['counts']['eligible_B360']}** = **{manifests['counts']['training_core']} training-core** + **{manifests['counts']['untouched_evaluation']} untouched evaluation**; duplicate processed-signal hashes: {manifests['duplicate_processed_signal_hashes']}.\n",
        f"- Both public technical-pilot aliases are in the training-core pool: {manifests['counts']['pilot_aliases_in_training_core']}/2; in untouched evaluation: {manifests['counts']['pilot_aliases_in_untouched_eval']}/2.\n",
        "- 10 overlapping leave-one-core-out universes, each with 9 training-core participants and 12 AG(2,3) BIBD draws; N3/N6/N9 = 3/6/9 participants × 120/60/40 frames = 360 frames each; complements/nesting and pair balance verified.\n",
        "- One universal B360 allocation manifest is referenced for every representation; support intervals are 120-frame centered sub-blocks from each participant's longest valid contiguous span.\n",
        "- All 23 analysis-ready R9B cache directories contain required files with expected headers. Training-core residualized targets reconstruct raw targets minus nuisance OLS residuals within tolerance; all 10 training-core nuisance matrices have rank 33 and valid 120-frame supports. Sealed evaluation signal values were not opened.\n\n",
        "## Documentation discrepancy (preserved, not repaired)\n",
    ]
    if discrepancies:
        d = discrepancies[0]
        md += [
            f"- **{d['id']}:** {d['written_contract']} {d['actual_frozen_manifest']} "
            f"**Resolution:** {d['authoritative_for_R10']} {d['action']}\n"
        ]
    else:
        md.append("- None.\n")
    md += [
        "\n## Scope\n",
        "- B360 primary only; B720, S1-only experiment and additional datasets are excluded. No R9B frozen artifact was modified.\n",
    ]
    (HERE / "R9B_MANIFEST_AUDIT.md").write_text("".join(md), encoding="utf-8")
    # Private detailed receipt: hashes of private manifests and PID-level technical audit.
    private = {
        "schema": "r10-r9b-manifest-audit-private-v1",
        "created_utc": public["created_utc"],
        "private_manifest_sha256": {
            n: sha_file(R9B_PRIV / n)
            for n in [
                "R9B_COHORT_ELIGIBILITY_MANIFEST_PRIVATE.json",
                "R9B_SEALED_EVALUATION_PARTITION_PRIVATE.json",
                "R9B_ALLOCATION_MANIFEST_PRIVATE.json",
            ]
        },
        "manifest_checks": manifests,
        "public_hashes": pub_hashes,
        "training_core_value_checks": cache["training_core_value_checks"],
        "private_headers": cache["private_headers"],
        "documentation_discrepancies": discrepancies,
        "pass": base_ok,
    }
    c.write_json(c.PRIV / "audit/r9b_manifest_audit_private.json", private, private=True)
    c.append_resource_event({
        "stage": "R10-Task1-audit", "status": "PASS" if base_ok else "FAIL",
        "sealed_eval_accessed": False, "n_training_core": 10, "n_eval": 13,
    })
    print(json.dumps({
        "manifest_and_protocol_audit_pass": base_ok,
        "public_hashes_pass": pub_hashes["all_pass"],
        "counts": manifests["counts"],
        "docs_discrepancies": len(discrepancies),
        "training_core_cache_pass": cache["training_core_all_pass"],
        "sealed_eval_accessed": False,
    }, indent=2))
    return 0 if base_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
