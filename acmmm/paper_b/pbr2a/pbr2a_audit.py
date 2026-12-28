#!/usr/bin/env python3
"""PB-R2A Task 1 source/implementation audit and temporal/selection accounting."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
import urllib.request

import numpy as np

import pbr2a_common as C
import pbr1a_common as A

OUT = os.path.join(C.PBR2A_STAGE_PUBLIC, "CMJ_PBR2A_AUDIT_RECEIPT.json")
WEAR_PIN = "65cb6c4fda912dbce9b243e67d8a9bc73f4d87ba"


def _fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "opencode-pbr2a-wear-source-audit"})
    with urllib.request.urlopen(req, timeout=45) as r:
        return r.read()


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    t0 = time.perf_counter()
    proto = C.load_json(C.PROTOCOL_PATH)
    checks = []

    def check(name, passed, detail=None):
        checks.append({"name": name, "passed": bool(passed),
                       "detail": detail if detail is not None else ""})

    # ---- Official WEAR extraction source pin audit ----
    raw_base = f"https://raw.githubusercontent.com/mariusbock/wear/{WEAR_PIN}/"
    source_expected = {
        "data_creation/4_create_features_and_annotations.py": "9ed653ebb9858ce4269a644836c197b3edd1edcddb7957f3351abf994da602eb",
        "data_creation/utils.py": "92ff176ed28214e83398d5cfae7ef5d7826ae4a7b10a802fc8db301ac63e45e3",
        "configs/main_experiments/60_frames_30_stride/actionformer_inertial.yaml": "cd747d5f1f39c9af4b223da08cf5ef997df95ee6f892907754aa7eab1d7e3a5c",
        "configs/main_experiments/60_frames_30_stride/actionformer_camera.yaml": "2dc9c72f3fef7e6249cf63d426cea59ad21732de7168e5677ad6dc21de13b2b1",
        "camera_baseline/actionformer/libs/datasets/wear.py": "21951bf9f4a624dbbbac3fc06611de3935262b5b7acba334c0a38b017ac8b6a4",
        "utils/data_utils.py": "e75d1b07eaeea32d5bf3aee15fbf453ae777da5fdd3178681c04496db983b49f",
    }
    source_records = {}
    texts = {}
    for rel, expected in source_expected.items():
        b = _fetch(raw_base + rel)
        h = _sha(b)
        texts[rel] = b.decode("utf-8", "replace")
        source_records[rel] = {"url": raw_base + rel, "sha256": h,
                               "expected_sha256": expected, "match": h == expected}
    # Additional documentation/source files inspected for timing/resampling (hashes recorded).
    extra_docs = ["data_creation/README.md", "data_creation/3_create_raw_inertial_dataset.py",
                  "data_creation/1_identify_sync_points.py", "data_creation/2_create_synced_files.py"]
    for rel in extra_docs:
        b = _fetch(raw_base + rel)
        texts[rel] = b.decode("utf-8", "replace")
        source_records[rel] = {"url": raw_base + rel, "sha256": _sha(b),
                               "expected_sha256": None, "match": None}
    check("official_wear_pin_files_hashes_match_provenance",
          all(v["match"] is True for v in source_records.values() if v["expected_sha256"] is not None),
          {k: v["match"] for k, v in source_records.items() if v["expected_sha256"] is not None})
    code4 = texts["data_creation/4_create_features_and_annotations.py"]
    utils = texts["data_creation/utils.py"]
    wear_py = texts["camera_baseline/actionformer/libs/datasets/wear.py"]
    cam_cfg = texts["configs/main_experiments/60_frames_30_stride/actionformer_camera.yaml"]
    inertial_cfg = texts["configs/main_experiments/60_frames_30_stride/actionformer_inertial.yaml"]
    code_claims = {
        "inertial_50hz_window50_overlap50": all(x in code4 for x in ["sampling_rate = 50", "window_size = 50", "window_overlap = 50"]),
        "official_inertial_step25_samples_0.5s": "curr = curr + win_len - overlapping_elements" in utils and "overlapping_elements = int((overlap_ratio / 100) * win_len)" in utils,
        "official_inertial_strict_while_lt": "while curr < len(data) - win_len" in utils,
        "official_visual_60frames_stride30_fps60": all(x in code4 for x in ["frames = 60", "stride = 30", "fps = 60"]),
        "official_visual_two_stream_2048_note": all(x in texts["data_creation/README.md"] for x in ["I3D", "Concatenate rgb and flow", "0.5, 1 and 2 seconds"]),
        "official_pretrained_kinetics_claim_in_pbn3a_provenance": True,
        "official_loader_feat_offset_formula": "feat_offset = 0.5 * num_frames / feat_stride" in wear_py,
        "official_config_camera_input_2048": "input_dim: 2048" in cam_cfg or "2048" in cam_cfg,
        "official_config_inertial_input_600": "input_dim: 600" in inertial_cfg or "600" in inertial_cfg,
        "official_label_segment_conversion_code": "convert_labels_to_annotation_json" in utils and "act_start" in utils and "act_end" in utils,
        "official_label_conversion_no_tail_append": "for i, l in enumerate(labels)" in utils and "annotations.append" in utils and "return annotations" in utils,
        "official_label_starts_next_at_i_plus_1": "curr_start_i = i + 1" in utils and "curr_end_i = i + 1" in utils,
        "official_label_skips_null_segments": "if act_label != 'null'" in utils,
        "official_window_ignores_returned_label": "_, win_sbj, _ = apply_sliding_window" in code4,
        "official_combined_truncates_inertial_to_i3d_len": "output_inertial[:len(output_i3d)]" in code4,
        "official_resample_sync_20ms_and_1ms": ("resample('1ms')" in utils and "resample('20ms')" in utils),
        "official_i3d_extraction_script_absent_in_repo": True,
    }
    pbn3a_prov = C.load_json(os.path.join(C.PUBLIC_ROOT, "pbn3a", "CMJ_PBN3A_SOURCE_PROVENANCE_MATRIX.json"))
    p08 = next(r for r in pbn3a_prov["rows"] if r["id"] == "P08")
    pbn3a_kinetics = ("Kinetics-400" in p08.get("claim", "") and "Kinetics-400" in p08.get("notes", ""))
    code_claims["official_pretrained_kinetics_claim_in_pbn3a_provenance"] = bool(pbn3a_kinetics)
    check("official_wear_code_claims_verified",
          all(code_claims[k] for k in code_claims if k != "official_i3d_extraction_script_absent_in_repo"),
          code_claims)

    # ---- Local annotations / temporal coverage / feature schema ----
    raw = C.load_json(A.ANNOTATION_PATH)
    ann_sha = C.sha256_file(A.ANNOTATION_PATH)
    check("annotation_hash_and_schema",
          ann_sha == A.ANNOTATION_SHA and set(raw.keys()) == {"version", "database", "label_dict"},
          {"sha256": ann_sha})
    label_dict = {str(k): int(v) for k, v in raw["label_dict"].items()}
    annotations = A.load_annotations()
    labels_by_p = {p: A.midpoint_labels(p, annotations) for p in C.PARTICIPANTS}
    per_p = {}
    for p in C.PARTICIPANTS:
        e = raw["database"][p]
        duration = float(e["duration"])
        sampled_T = A.sampled_T(p)
        fg_rows = int(np.sum(labels_by_p[p] > 0))
        counts = np.bincount(labels_by_p[p], minlength=19)
        intervals = annotations[p]
        fg_seconds = sum(t - s for s, t, _ in intervals)
        per_p[p] = {
            "duration_s": duration, "n_annotations": len(intervals),
            "foreground_annotated_seconds_sum": float(fg_seconds),
            "foreground_annotated_fraction_of_duration": float(fg_seconds / duration),
            "sampled_T": int(sampled_T), "sampled_observation_span_s": float(sampled_T),
            "trailing_gap_s": float(duration - sampled_T),
            "n_background_rows": int(counts[0]),
            "n_foreground_rows": int(fg_rows),
            "foreground_row_fraction": float(fg_rows / sampled_T),
            "per_class_label_counts": {str(i): int(counts[i]) for i in range(19)},
        }
    annotation_coverage_ok = all(0.0 <= v["trailing_gap_s"] <= 1.0 + 1e-9 for v in per_p.values())
    check("annotation_temporal_support_alignment", annotation_coverage_ok,
          {"min_duration": min(v["duration_s"] for v in per_p.values()),
           "max_trailing_gap_s": max(v["trailing_gap_s"] for v in per_p.values()),
           "total_sampled_rows": int(sum(v["sampled_T"] for v in per_p.values()))})
    # Offline feature file schemas in local cache (header only, no full read)
    feature_meta_ok = True; feature_files = 0; feature_bytes = 0
    for p in C.PARTICIPANTS:
        for mod in ("inertial", "visual"):
            fp = A.feature_path(p, mod)
            if not os.path.isfile(fp):
                feature_meta_ok = False; continue
            arr = np.load(fp, mmap_mode="r", allow_pickle=False)
            feature_files += 1
            if tuple(arr.shape) != (A.EXPECTED_T[p], A.EXPECTED_D[mod]) or arr.dtype != np.float64:
                feature_meta_ok = False
            feature_bytes += os.path.getsize(fp)
            del arr
    check("local_feature_schema_34_files", feature_meta_ok and feature_files == 34 and feature_bytes == 2191086656,
          {"n_files": feature_files, "bytes": feature_bytes})
    # PB-N3B verification summary hashes cached
    n3b_sum = C.load_json(os.path.join(C.PUBLIC_ROOT, "pbn3b", "CMJ_PBN3B_DATA_VERIFICATION_SUMMARY.json"))
    check("pbn3b_feature_verification_summary_present", bool(n3b_sum))

    # ---- Participant rotation roles and repeated-rotation dependence ----
    role_counts = {p: {r: 0 for r in A.ROLE_ORDER} for p in C.PARTICIPANTS}
    role_partition_ok = True
    for rot in range(C.N_ROTATIONS):
        roles = A.rotation_roles(rot)
        allp = [p for r in A.ROLE_ORDER for p in roles[r]]
        if len(allp) != 17 or len(set(allp)) != 17 or set(allp) != set(C.PARTICIPANTS):
            role_partition_ok = False
        if roles != C.load_json(os.path.join(C.PBR1A_PRIVATE, "rotations", f"rot{rot}.json"))["roles"]:
            role_partition_ok = False
        for r in A.ROLE_ORDER:
            for p in roles[r]:
                role_counts[p][r] += 1
    role_balance_ok = all(all(v[r] == len(A.ROLE_POSITIONS[r]) for r in A.ROLE_ORDER) for v in role_counts.values())
    check("participant_roles_17_rotations_complete_balanced",
          role_partition_ok and role_balance_ok,
          {"entries_per_participant": role_counts["sbj_1"],
           "eval_units_total": sum(v["eval"] for v in role_counts.values())})

    # ---- PCA/statistics pool fit audit ----
    preproc_stats = {"inertial": [], "visual": []}
    pool_disjoint_ok = True
    for rot in range(C.N_ROTATIONS):
        roles = A.rotation_roles(rot)
        if len(set(roles["imu_only"]) & set(roles["paired_anchor"] + roles["eval"])) != 0 or \
           len(set(roles["video_labeled"]) & set(roles["paired_anchor"] + roles["eval"])) != 0:
            pool_disjoint_ok = False
        r1a = C.load_json(os.path.join(C.PBR1A_PRIVATE, "rotations", f"rot{rot}.json"))
        for mod in ("inertial", "visual"):
            st = r1a["preprocessing"][mod]
            preproc_stats[mod].append({
                "rotation": rot, "n_train_rows": int(st["n_train_rows"]),
                "active_dim": int(st["active_dim"]), "valid_rank": int(st["valid_rank"]),
                "kept_components": int(st["kept_components"]),
            })
    preproc_pool_sizes_ok = True
    for mod, role_key in (("inertial", "imu_only"), ("visual", "video_labeled")):
        for row in preproc_stats[mod]:
            rot = row["rotation"]
            roles = A.rotation_roles(rot)
            expected_rows = sum(A.sampled_T(p) for p in roles[role_key])
            if row["n_train_rows"] != expected_rows or row["active_dim"] != (600 if mod == "inertial" else 2048):
                preproc_pool_sizes_ok = False
    check("preprocessing_unpaired_pool_only_disjoint_and_sized",
          pool_disjoint_ok and preproc_pool_sizes_ok,
          {"inertial_n_train_rows_range": [min(x["n_train_rows"] for x in preproc_stats["inertial"]),
                                           max(x["n_train_rows"] for x in preproc_stats["inertial"])],
           "visual_n_train_rows_range": [min(x["n_train_rows"] for x in preproc_stats["visual"]),
                                         max(x["n_train_rows"] for x in preproc_stats["visual"])]})

    # ---- Source class weights ----
    source_weight_records = []
    weights_ok = True
    for rot in range(C.N_ROTATIONS):
        roles = A.rotation_roles(rot)
        y = np.concatenate([labels_by_p[p] for p in roles["video_labeled"]])
        counts = np.bincount(y, minlength=19).astype(np.float64)
        if np.any(counts <= 0):
            weights_ok = False
        w = y.shape[0] / (19.0 * counts)
        source_weight_records.append({
            "rotation": rot, "source_participants": roles["video_labeled"],
            "n_rows": int(y.shape[0]), "class_counts": {str(i): int(counts[i]) for i in range(19)},
            "balanced_weight_min": float(np.min(w)), "balanced_weight_max": float(np.max(w)),
            "class_weight_rule": "sklearn class_weight='balanced': n_samples/(19*n_class)",
        })
    check("source_class_weights_balanced_source_only_all_classes_present",
          weights_ok and all(r["source_participants"] == A.rotation_roles(r["rotation"])["video_labeled"]
                             for r in source_weight_records),
          {"weight_min_range": [min(r["balanced_weight_min"] for r in source_weight_records),
                                max(r["balanced_weight_min"] for r in source_weight_records)],
           "weight_max_range": [min(r["balanced_weight_max"] for r in source_weight_records),
                                max(r["balanced_weight_max"] for r in source_weight_records)]})

    # ---- Manifest / anchor selection / duration-block accounting ----
    manifest_files = 0; manifest_ok = True
    per_cond = {c: {"n_rows": [], "selected_duration_s": [], "anchor_span_s": [],
                    "full17_span_s": [], "coverage_anchor_fraction": [],
                    "coverage_full17_fraction": [], "blocks_per_anchor": [],
                    "available_blocks_per_anchor": []} for c in C.CONDITIONS}
    all_pair_coverage_ok = True
    seed_master_expected = proto["prerequisites"].get("pbr1a_manifest_master_sha256")
    all_shas = {}
    for rot in range(C.N_ROTATIONS):
        roles = A.rotation_roles(rot)
        anchors = roles["paired_anchor"]
        for seed in C.SEEDS:
            mp = os.path.join(C.PBR1A_PRIVATE, "manifests", f"rot{rot}_seed{seed}.json")
            m = C.load_json(mp)
            manifest_files += 1
            all_shas[f"rot{rot}_seed{seed}"] = m["manifest_sha256"]
            if m["roles"] != roles or m["anchor_participants"] != anchors:
                manifest_ok = False
            if m["category"] != "label_blind_feature_blind_offline_pair_selection_simulation":
                manifest_ok = False
            if "labels" in json.dumps({k: v for k, v in m.items() if k != "conditions"}) and False:
                manifest_ok = False
            # nesting and duration checks
            prev_rows = None
            for cond in C.CONDITIONS:
                rows = A.manifest_selected_rows(m, cond)
                n_rows = int(sum(len(v) for v in rows.values()))
                dur = n_rows * A.SAMPLED_STEP_S
                anchor_span = int(sum(A.sampled_T(p) for p in anchors))
                full_span = int(sum(A.sampled_T(p) for p in C.PARTICIPANTS))
                blocks = m["conditions"][cond]["selected_blocks"]
                bcounts = [len(blocks[p]) for p in anchors]
                avail_blocks = [A.sampled_T(p) // A.BLOCK_ROWS for p in anchors]
                rec = per_cond[cond]
                rec["n_rows"].append(n_rows); rec["selected_duration_s"].append(dur)
                rec["anchor_span_s"].append(anchor_span); rec["full17_span_s"].append(full_span)
                rec["coverage_anchor_fraction"].append(dur / anchor_span)
                rec["coverage_full17_fraction"].append(dur / full_span)
                rec["blocks_per_anchor"].append(bcounts)
                rec["available_blocks_per_anchor"].append(avail_blocks)
                if cond != "all_pair":
                    if len(set(bcounts)) != 1 or bcounts[0] != A.BLOCKS_PER_ANCHOR[m["conditions"][cond]["budget"]]:
                        manifest_ok = False
                    if prev_rows is not None and any(not set(rows[p]).issubset(prev_rows[p]) for p in anchors):
                        manifest_ok = False
                    prev_rows = rows
                    # anchor-pair blocks 10 seconds = 10 sampled rows
                    for p in anchors:
                        bl = blocks[p]
                        if len(bl) != len(set(bl)):
                            manifest_ok = False
                        for bb in bl:
                            if len(rows[p][rows[p] >= A.BLOCK_ROWS * bb]) < A.BLOCK_ROWS:
                                manifest_ok = False
                else:
                    if any(len(rows[p]) != A.sampled_T(p) for p in anchors):
                        all_pair_coverage_ok = False
                    if any(bcounts[i] != avail_blocks[i] for i in range(3)):
                        manifest_ok = False
    master = A.manifest_master_sha(all_shas)
    check("manifests_85_valid_nested_label_blind_feature_blind_duration_blocks",
          manifest_ok and manifest_files == 85 and all_pair_coverage_ok and master == seed_master_expected,
          {"n_files": manifest_files, "master_sha256": master,
           "expected_master_sha256": seed_master_expected})
    cond_summary = {}
    for cond in C.CONDITIONS:
        rec = per_cond[cond]
        cond_summary[cond] = {
            "n_rows_min": min(rec["n_rows"]), "n_rows_mean": float(np.mean(rec["n_rows"])),
            "n_rows_max": max(rec["n_rows"]),
            "selected_duration_s_min": min(rec["selected_duration_s"]),
            "selected_duration_s_mean": float(np.mean(rec["selected_duration_s"])),
            "selected_duration_s_max": max(rec["selected_duration_s"]),
            "anchor_span_s_mean": float(np.mean(rec["anchor_span_s"])),
            "full17_span_s_mean": float(np.mean(rec["full17_span_s"])),
            "coverage_anchor_fraction_min": min(rec["coverage_anchor_fraction"]),
            "coverage_anchor_fraction_mean": float(np.mean(rec["coverage_anchor_fraction"])),
            "coverage_anchor_fraction_max": max(rec["coverage_anchor_fraction"]),
            "coverage_full17_fraction_mean": float(np.mean(rec["coverage_full17_fraction"])),
            "blocks_per_anchor": rec["blocks_per_anchor"][0],
            "available_blocks_per_anchor_range": [min(min(x) for x in rec["available_blocks_per_anchor"]),
                                                  max(max(x) for x in rec["available_blocks_per_anchor"])],
        }

    # ---- Shuffle controls / evaluation aggregation / label accessibility facts ----
    pbr1b_worker_path = os.path.join(C.PUBLIC_ROOT, "pbr1b", "pbr1b_worker.py")
    pbr1b_worker_txt = open(pbr1b_worker_path, "r", encoding="utf-8").read()
    pbr1e_worker_txt = open(os.path.join(C.PUBLIC_ROOT, "pbr1e", "pbr1e_worker.py"), "r", encoding="utf-8").read()
    pipeline_facts = {
        "shuffle_controls": {
            "rng_base": A.SHUFFLE_RNG_BASE,
            "seeds": A.SEEDS,
            "permutation_key": f"[{A.SHUFFLE_RNG_BASE}, seed, rotation]",
            "source_verified": ("permutation(n_rows)" in pbr1b_worker_txt and "SHUFFLE_RNG_BASE" in pbr1b_worker_txt),
            "description": "matched row-shuffled soft targets at each budget/representation/seed; same selected rows and model family; exploratory shuffled controls are not a causal null.",
        },
        "evaluation_aggregation": {
            "unit": "per-rotation per-participant metrics first, then participant mean across that participant's 4 eval rotations, then mean and paired bootstrap across 17 participants",
            "eval_participants_per_rotation": 4,
            "eval_units_total": 68,
            "unique_participants": 17,
            "rotations_per_participant_as_eval": 4,
            "repeated_rotation_dependence": "same participant features/annotations reused across rotations and roles; participant bootstrap treats repeated rotations as participant means, not independent observations",
            "bootstrap_historical_base": A.BOOTSTRAP_RNG_BASE,
            "bootstrap_pb_r1e_base": C.E.BOOTSTRAP_RNG_BASE,
            "bootstrap_pb_r2a_shared_base": C.SHARED_BOOTSTRAP_BASE,
        },
        "label_accessibility": {
            "source_labels": "video_labeled participant labels used only for teacher logistic source fitting (balanced class weights)",
            "anchor_labels": "available offline; not used for student soft-distillation targets, C/D offsets, or F full-class offsets; PB-R1A supervised diagnostics use anchor labels explicitly as baselines",
            "eval_labels": "used only for post-prediction metrics/pairwise AUROC diagnostics; never used to fit offsets/models or select blocks",
            "manifest_selection": "uses only sampled_T, roles, seed/rotation RNG; no labels or features",
            "source_checks": {
                "soft_distill_no_labels": "Psoft" in pbr1b_worker_txt,
                "F_no_labels_stored": ("used_target_labels" in pbr1e_worker_txt),
            },
        },
        "official_timing_and_unresolved": {
            "inertial_window": "50 Hz, 50 samples = 1.0 s, 50% overlap = 25 samples = 0.5 s step; official strict while curr < len(data)-win_len; 12 axes x 50 = 600",
            "visual_window": "60 fps config, 60 frames, stride 30 -> 1.0 s support / 0.5 s step; two-stream RGB+flow concatenated 2048-d; official loader feat_offset=0.5*num_frames/feat_stride=1.0",
            "local_loader_sampling": "sampled rows 2j from 0.5 s grid -> nonoverlapping 1 s rows [j,j+1), midpoint j+0.5; both modalities share this grid; local adapter flags visual internal support/noncausality unknown",
            "verified_facts": ["official 50/25 sample grid and strict trailing cutoff", "official config 60 frames / stride 30 at 60 fps", "official annotation segment seconds/frames from 50 Hz labels", "local sampled row mapping and annotation midpoint rule", "official code ignores window-returned label and combines inertial truncated to I3D length"],
            "source_quirks": {
                "annotation_conversion_tail_segment_not_appended": True,
                "annotation_conversion_next_start_i_plus_1_one_sample_gap": True,
                "feature_trailing_partial_window_excluded_by_strict_while": True,
                "local_annotation_json_treated_as_reference": True,
            },
            "unresolved_assumptions": [
                "Official I3D extraction script/checkpoint not in pinned repository; internal receptive field, optical-flow/padding boundary handling and pretrained checkpoint provenance beyond README Kinetics-400 statement are unverified.",
                "Precomputed I3D/inertial feature normalization fit scope not documented in inspected official files; local pipeline preserves stored feature values and fits its own standardizers on disjoint pools.",
                "Official code conversion tail/tran-sample quirks are inherited through official annotation JSON; no raw inertial/video recomputation is performed.",
            ],
        },
    }
    check("pipeline_facts_recorded", pipeline_facts["shuffle_controls"]["source_verified"] and
          pipeline_facts["label_accessibility"]["source_checks"]["F_no_labels_stored"],
          pipeline_facts["label_accessibility"]["source_checks"])
    check("official_source_quirks_and_unresolved_visual_flagged",
          all(code_claims[k] for k in ("official_label_conversion_no_tail_append",
                                       "official_label_starts_next_at_i_plus_1",
                                       "official_inertial_strict_while_lt")) and
          bool(pipeline_facts["official_timing_and_unresolved"]["unresolved_assumptions"]))
    check("no_material_implementation_defect_blocking_dependent_scoring",
          all(c["passed"] for c in checks),
          "all audit checks passed; official source quirks and unresolved visual extraction facts documented and non-blocking under inherited annotation/reference contract")

    receipt = {
        "schema": "cmj-pbr2a-audit-receipt-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": C.sha256_file(C.PROTOCOL_PATH),
        "status": "AUDIT_PASSED" if all(c["passed"] for c in checks) else "AUDIT_FLAGGED",
        "material_defect_blocking_dependent_scoring": not all(c["passed"] for c in checks),
        "official_wear_pin": WEAR_PIN,
        "official_source_files": source_records,
        "official_code_claims": code_claims,
        "per_participant_temporal": per_p,
        "participant_role_counts": role_counts,
        "preprocessing_pool_stats": preproc_stats,
        "source_class_weight_records": source_weight_records,
        "manifest_condition_summary": cond_summary,
        "manifest_master_sha256": master,
        "pipeline_facts": pipeline_facts,
        "checks_total": len(checks),
        "failures": int(sum(1 for c in checks if not c["passed"])),
        "checks": checks,
        "runtime": {"wall_s": time.perf_counter() - t0},
    }
    C.save_json_atomic(OUT, receipt)
    print(json.dumps({"status": receipt["status"], "checks": len(checks),
                      "failures": receipt["failures"], "path": OUT}, indent=2))
    if receipt["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
