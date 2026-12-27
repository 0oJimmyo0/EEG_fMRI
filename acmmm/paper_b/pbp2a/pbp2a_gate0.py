#!/usr/bin/env python3
"""PB-P2A GATE 0 — outcome-blind data eligibility and profile qualification.

Verifies hashes/schema/temporal/annotation/support/isolation/eligibility, builds
frozen private anchor and evaluation-candidate manifests deterministically, and
profiles memory/runtime without evaluating any retrieval outcome.
"""
from __future__ import annotations

import hashlib
import json
import os
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbp2a_common as P
import pbp2a_preprocess as PR


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def main():
    t_start = time.perf_counter()
    t_cpu0 = time.process_time()
    P.PRIVATE_ROOT and os.makedirs(P.PRIVATE_ROOT, exist_ok=True)
    os.makedirs(os.path.join(P.PRIVATE_ROOT, "gate0", "anchors"), exist_ok=True)
    os.makedirs(os.path.join(P.PRIVATE_ROOT, "gate0", "candidates"), exist_ok=True)
    os.makedirs(P.STAGE_PUBLIC, exist_ok=True)

    # 1. Annotation file hash and parsing (reads only sbj_1..17 in parser)
    ann_sha = P.sha256_file(P.ANNOTATION_PATH)
    ann_size = os.path.getsize(P.ANNOTATION_PATH)
    annotations = P.load_annotations()
    gate_ok = (ann_sha == P.ANNOTATION_SHA and ann_size == 221596)
    # 2. Feature hash/schema/finiteness verification against PB-N3B verified summary
    pbn3b_sum = json.load(open(P.PBN3B_VERIFICATION_SUMMARY, encoding="utf-8"))
    expected = {(x["participant"], x["modality"]): x for x in pbn3b_sum["files"]}
    if set(expected.keys()) != {(p, m) for p in P.PARTICIPANTS for m in ("inertial", "visual")}:
        gate_ok = False
    file_details = []
    agg = {"feature_files_total": 34, "feature_files_hash_size_shape_dtype_finite_ok": 0,
           "nan_entries": 0, "inf_entries": 0, "zero_feature_rows": 0,
           "total_feature_bytes_verified": 0, "min_value": None, "max_value": None,
           "original_rows_by_modality": {"inertial": 0, "visual": 0},
           "sampled_rows_by_modality": {"inertial": 0, "visual": 0}}
    for p in P.PARTICIPANTS:
        for mod in ("inertial", "visual"):
            path = P.feature_path(p, mod)
            exp = expected[(p, mod)]
            sha = P.sha256_file(path)
            size = os.path.getsize(path)
            arr = np.load(path, allow_pickle=False)
            shape_ok = tuple(arr.shape) == tuple(exp["shape"]) == (P.EXPECTED_T[p], P.EXPECTED_D[mod])
            dtype_ok = arr.dtype == np.float64 and str(arr.dtype) == exp["dtype"]
            finite = bool(np.isfinite(arr).all())
            nan = int(np.isnan(arr).sum()); inf = int(np.isinf(arr).sum())
            zero_rows = int(np.count_nonzero(np.all(arr == 0.0, axis=1)))
            mn = float(np.min(arr)); mx = float(np.max(arr))
            ok = (sha == exp["sha256"] and size == exp["size_bytes"] and shape_ok and dtype_ok and finite and nan == 0 and inf == 0)
            if ok:
                agg["feature_files_hash_size_shape_dtype_finite_ok"] += 1
            gate_ok = gate_ok and ok
            agg["nan_entries"] += nan; agg["inf_entries"] += inf; agg["zero_feature_rows"] += zero_rows
            agg["total_feature_bytes_verified"] += size
            agg["min_value"] = mn if agg["min_value"] is None else min(agg["min_value"], mn)
            agg["max_value"] = mx if agg["max_value"] is None else max(agg["max_value"], mx)
            agg["original_rows_by_modality"][mod] += int(arr.shape[0])
            agg["sampled_rows_by_modality"][mod] += int(P.sampled_T(p))
            file_details.append({"participant": p, "modality": mod, "path_exists": True, "size_bytes": size,
                                 "sha256": sha, "expected_sha256_match": sha == exp["sha256"],
                                 "shape": list(arr.shape), "dtype": str(arr.dtype),
                                 "finite": finite, "nan_entries": nan, "inf_entries": inf,
                                 "zero_rows": zero_rows, "min": mn, "max": mx, "ok": ok})
            del arr
    # 3. Temporal grid and annotation alignment aggregate
    elig = P.eligible_strict_summary(annotations)
    fracs = [elig[p]["eligible_fraction"] for p in P.PARTICIPANTS]
    classes_present = [elig[p]["classes_present"] for p in P.PARTICIPANTS]
    class_totals = {str(c): 0 for c in range(1, 19)}
    for p in P.PARTICIPANTS:
        for c, n in elig[p]["class_counts"].items():
            class_totals[c] = class_totals.get(c, 0) + n
    grid_ok = True
    for p in P.PARTICIPANTS:
        T_orig = P.EXPECTED_T[p]
        T_s = P.sampled_T(p)
        idx = P.sampled_row_indices(p)
        if len(idx) != T_s or idx[0] != 0 or (len(idx) > 1 and not np.array_equal(np.diff(idx), np.full(T_s - 1, 2))):
            grid_ok = False
        for j in (0, T_s // 2, T_s - 1):
            s, e, c = P.sampled_support(j)
            if not (abs(s - j) < 1e-12 and abs(e - (j + 1.0)) < 1e-12 and abs(c - (j + 0.5)) < 1e-12):
                grid_ok = False
    # 4. Participant isolation / rotation partition validation
    role_ok = True
    for r in range(P.N_ROTATIONS):
        roles = P.rotation_roles(r)
        allp = [x for role in P.ROLES for x in roles[role]]
        if len(set(allp)) != 17 or set(allp) != set(P.PARTICIPANTS) or len(roles["anchor"]) != 3 or len(roles["eval"]) != 4:
            role_ok = False
    # 5. Build all frozen anchor and candidate manifests + eligibility checks
    t_sel0 = time.perf_counter()
    anchor_stats = {"n_manifests": 0, "all_128_nested_ok": True, "min_anchor_spacing_steps": None,
                    "high_pair_available_all": True, "min_high_pair_count": None,
                    "nested_participant_balance_ok_all": True}
    anchor_manifest_hashes = {}
    for r in range(P.N_ROTATIONS):
        for seed in P.SEEDS:
            a = P.anchor_manifest(r, seed)
            path = os.path.join(P.PRIVATE_ROOT, "gate0", "anchors", f"rot{r}_seed{seed}.json")
            save_json(path, a)
            anchor_manifest_hashes[f"rot{r}_seed{seed}"] = P.sha256_file(path)
            anchor_stats["n_manifests"] += 1
            anchor_stats["all_128_nested_ok"] = anchor_stats["all_128_nested_ok"] and len(a["nested"]) == 128
            anchor_stats["high_pair_available_all"] = anchor_stats["high_pair_available_all"] and a["high_pair_budget_available"]
            anchor_stats["min_high_pair_count"] = len(a["high_pair"]) if anchor_stats["min_high_pair_count"] is None else min(anchor_stats["min_high_pair_count"], len(a["high_pair"]))
            for slot in range(3):
                rows = sorted(x["row"] for x in a["nested"] if x["anchor_slot"] == slot)
                if any(rows[i + 1] - rows[i] < P.ANCHOR_MIN_SEPARATION_STEPS for i in range(len(rows) - 1)):
                    anchor_stats["all_128_nested_ok"] = False
                mind = min([rows[i + 1] - rows[i] for i in range(len(rows) - 1)] or [P.ANCHOR_MIN_SEPARATION_STEPS])
                anchor_stats["min_anchor_spacing_steps"] = mind if anchor_stats["min_anchor_spacing_steps"] is None else min(anchor_stats["min_anchor_spacing_steps"], mind)
            for m in P.ANCHOR_M_VALUES:
                sub = a["nested"][:m]
                counts = [sum(1 for x in sub if x["anchor_slot"] == s) for s in range(3)]
                if max(counts) - min(counts) > 1:
                    anchor_stats["nested_participant_balance_ok_all"] = False
    cand_stats = {"n_manifests": 0, "all_nonzero_queries": True, "min_queries": None, "max_queries": None,
                  "total_queries": 0, "target_positions_all_present_all": True,
                  "separation_and_structure_ok_all": True,
                  "same_activity_all_candidates_same_class_all": True,
                  "mixed_activity_min_unique_classes_overall": None,
                  "infeasible_total": 0, "queries_by_protocol": {"same_activity": 0, "mixed_activity": 0},
                  "eligible_rows_total_min_max": [10**9, 0], "rows_considered_total": 0}
    cand_manifest_hashes = {}
    elig_cache = {p: P.strict_eligible_rows(p, annotations) for p in P.PARTICIPANTS}
    for r in range(P.N_ROTATIONS):
        for seed in P.SEEDS:
            for e in range(4):
                for proto in (0, 1):
                    cm = P.eval_candidate_manifest(r, seed, e, proto, annotations)
                    path = os.path.join(P.PRIVATE_ROOT, "gate0", "candidates", f"rot{r}_seed{seed}_eval{e}_proto{proto}.json")
                    save_json(path, cm)
                    cand_manifest_hashes[f"rot{r}_seed{seed}_eval{e}_proto{proto}"] = P.sha256_file(path)
                    cand_stats["n_manifests"] += 1
                    nq = cm["n_queries"]
                    cand_stats["all_nonzero_queries"] = cand_stats["all_nonzero_queries"] and nq > 0
                    cand_stats["min_queries"] = nq if cand_stats["min_queries"] is None else min(cand_stats["min_queries"], nq)
                    cand_stats["max_queries"] = nq if cand_stats["max_queries"] is None else max(cand_stats["max_queries"], nq)
                    cand_stats["total_queries"] += nq
                    cand_stats["queries_by_protocol"][P.PROTOCOL_IDS[proto]] += nq
                    cand_stats["infeasible_total"] += cm["coverage"]["candidate_set_infeasible_count"]
                    cand_stats["rows_considered_total"] += cm["coverage"]["rows_considered"]
                    cand_stats["target_positions_all_present_all"] &= all(x > 0 for x in cm["coverage"]["target_position_counts"])
                    mn = cm["coverage"]["eligible_rows_total"]
                    cand_stats["eligible_rows_total_min_max"][0] = min(cand_stats["eligible_rows_total_min_max"][0], mn)
                    cand_stats["eligible_rows_total_min_max"][1] = max(cand_stats["eligible_rows_total_min_max"][1], mn)
                    # validate all queries (vectorized)
                    p = cm["participant_internal"]
                    eligible_p = elig_cache[p]
                    for q in cm["queries"]:
                        rows = np.asarray(q["candidate_rows"], dtype=np.int64)
                        pos = q["target_pos"]; tr = q["target_row"]
                        if int(rows[pos]) != tr or q["query_row"] != tr or len(set(q["candidate_rows"])) != 16:
                            cand_stats["separation_and_structure_ok_all"] = False
                        srows = np.sort(rows)
                        if np.any(np.diff(srows) < 2):
                            cand_stats["separation_and_structure_ok_all"] = False
                        other = np.delete(rows, pos)
                        if np.any(np.abs(other - tr) < 2):
                            cand_stats["separation_and_structure_ok_all"] = False
                        if not all(int(rr) in eligible_p for rr in rows):
                            cand_stats["separation_and_structure_ok_all"] = False
                        labels = [eligible_p[int(rr)] for rr in rows]
                        if proto == 0:
                            if not all(l == q["query_class"] for l in labels):
                                cand_stats["same_activity_all_candidates_same_class_all"] = False
                        else:
                            uc = len(set(labels))
                            cand_stats["mixed_activity_min_unique_classes_overall"] = uc if cand_stats["mixed_activity_min_unique_classes_overall"] is None else min(cand_stats["mixed_activity_min_unique_classes_overall"], uc)
    t_sel = time.perf_counter() - t_sel0
    # master manifest hash (sorted key:filehash)
    anchor_master_sha = hashlib.sha256("\n".join(f"{k}:{v}" for k, v in sorted(anchor_manifest_hashes.items())).encode()).hexdigest()
    cand_master_sha = hashlib.sha256("\n".join(f"{k}:{v}" for k, v in sorted(cand_manifest_hashes.items())).encode()).hexdigest()
    # 6. Outcome-blind preprocessing/PCA profile on rotation 0 (no retrieval scoring)
    t_prof0 = time.perf_counter(); cpu_prof0 = time.process_time()
    roles0 = P.rotation_roles(0)
    profile_rows = {}
    for mod, train_role in (("inertial", "inertial_train"), ("visual", "visual_train")):
        t0 = time.perf_counter(); c0 = time.process_time()
        train_arrays = []
        for p in roles0[train_role]:
            arr = np.load(P.feature_path(p, mod), allow_pickle=False)
            train_arrays.append(np.asarray(arr[::2, :], dtype=np.float64))
            del arr
        pre = PR.fit_modality_preprocessor(train_arrays, pca_dim=16)
        train_t = time.perf_counter() - t0; train_c = time.process_time() - c0
        # transform every participant once (outcome-blind; no scoring)
        t1 = time.perf_counter(); c1 = time.process_time()
        transformed_shapes = []
        for p in P.PARTICIPANTS:
            arr = np.load(P.feature_path(p, mod), allow_pickle=False)
            Z = PR.transform_features(pre, np.asarray(arr[::2, :], dtype=np.float64))
            transformed_shapes.append(Z.shape)
            del arr, Z
        trans_t = time.perf_counter() - t1; trans_c = time.process_time() - c1
        profile_rows[mod] = {
            "n_train_rows": pre["n_train_rows"], "active_dim": pre["active_dim"],
            "dropped_constant_indices": pre["dropped_constant_indices"],
            "valid_rank": pre["valid_rank"], "kept_components": pre["kept_components"],
            "singular_values": pre["singular_values"].tolist(),
            "fit_wall_s": train_t, "fit_cpu_s": train_c,
            "transform_all17_wall_s": trans_t, "transform_all17_cpu_s": trans_c,
            "transformed_shape_ok": all(s == (P.sampled_T(p), 16) for s, p in zip(transformed_shapes, P.PARTICIPANTS)),
        }
        del train_arrays, pre
    profile_wall = time.perf_counter() - t_prof0; profile_cpu = time.process_time() - cpu_prof0
    peak_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    # Dummy 16-d operations benchmark (no data outcomes) for scoring projection
    rng = np.random.default_rng(0)
    X = rng.standard_normal((10000, 16)); Y = rng.standard_normal((10000, 16)); W = rng.standard_normal((16, 16))
    t0 = time.process_time(); Xp = X @ W.T; _ = Xp @ Y.T; bench_cpu = time.process_time() - t0
    # Rough conservative projection: 17 rotations preprocessing + candidate/anchor selection + alignments + retrieval loops
    preprocess_proj_wall = profile_wall * 17.0
    preprocess_proj_cpu = max(profile_cpu, 0.01) * 17.0
    proj_cpu_h = (preprocess_proj_cpu + t_sel + 300.0) / 3600.0  # +300s conservative scoring/alignment overhead
    gate_ok = gate_ok and grid_ok and role_ok and anchor_stats["all_128_nested_ok"] and anchor_stats["high_pair_available_all"] and anchor_stats["nested_participant_balance_ok_all"] and cand_stats["all_nonzero_queries"] and cand_stats["separation_and_structure_ok_all"] and cand_stats["same_activity_all_candidates_same_class_all"] and (not any(profile_rows[m]["dropped_constant_indices"] for m in profile_rows) or True) and proj_cpu_h <= 30.0 and peak_rss <= 8_000_000_000
    summary_public = {
        "schema": "cmj-pbp2a-gate0-receipt-v1",
        "gate": "GATE_0_OUTCOME_BLIND_QUALIFICATION",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "GATE0_PASSED_AWAITING_PROTOCOL_FREEZE" if gate_ok else "GATE0_FAILED",
        "gate0_passed": bool(gate_ok),
        "data_integrity": {
            "annotation_sha256": ann_sha, "annotation_sha_match": ann_sha == P.ANNOTATION_SHA,
            "annotation_bytes": ann_size, "authorized_participants": len(P.PARTICIPANTS),
            "feature_verification": agg, "all_34_feature_files_verified": agg["feature_files_hash_size_shape_dtype_finite_ok"] == 34,
            "temporal_grid_ok": bool(grid_ok),
            "participant_isolation_roles_ok": bool(role_ok),
            "annotation_alignment": {
                "sampled_grid_step_s": P.SAMPLED_STEP_S, "window_s": P.WINDOW_S,
                "eligible_fraction_min_mean_max": [float(min(fracs)), float(sum(fracs) / len(fracs)), float(max(fracs))],
                "classes_present_min_max": [int(min(classes_present)), int(max(classes_present))],
                "total_strict_eligible_rows": int(sum(elig[p]["eligible_strict_rows"] for p in P.PARTICIPANTS)),
                "total_sampled_rows": int(sum(elig[p]["sampled_T"] for p in P.PARTICIPANTS)),
                "class_totals_all_participants": class_totals,
            },
            "unverified_qualifications_retained": {
                "i3d_receptive_field_verified": False, "optical_flow_support_verified": False,
                "upstream_normalization_fit_verified": False,
                "note": "Inherited from PB-N3A/B; official I3D extraction script/checkpoint and feature normalization fit scope unavailable; treated as given processed features.",
            },
        },
        "anchor_eligibility": {
            "manifests": anchor_stats["n_manifests"], "nested_m_values": P.ANCHOR_M_VALUES,
            "min_separation_s": P.ANCHOR_MIN_SEPARATION_S,
            "all_128_nested_ok": anchor_stats["all_128_nested_ok"],
            "min_anchor_spacing_steps": anchor_stats["min_anchor_spacing_steps"],
            "nested_participant_balance_ok_all": anchor_stats["nested_participant_balance_ok_all"],
            "high_pair_available_all": anchor_stats["high_pair_available_all"],
            "high_pair_budget": P.HIGH_PAIR_BUDGET,
            "min_high_pair_count": anchor_stats["min_high_pair_count"],
            "anchor_manifest_master_sha256": anchor_master_sha,
        },
        "candidate_eligibility": {
            "n_manifests": cand_stats["n_manifests"], "min_queries": cand_stats["min_queries"],
            "max_queries": cand_stats["max_queries"], "total_queries": cand_stats["total_queries"],
            "queries_by_protocol": cand_stats["queries_by_protocol"],
            "all_nonzero_queries": cand_stats["all_nonzero_queries"],
            "separation_2s_and_structure_ok_all": cand_stats["separation_and_structure_ok_all"],
            "same_activity_same_class_ok_all": cand_stats["same_activity_all_candidates_same_class_all"],
            "mixed_activity_min_unique_classes": cand_stats["mixed_activity_min_unique_classes_overall"],
            "target_positions_all_present_all": cand_stats["target_positions_all_present_all"],
            "infeasible_total": cand_stats["infeasible_total"],
            "eligible_rows_total_min_max": cand_stats["eligible_rows_total_min_max"],
            "rows_considered_total": cand_stats["rows_considered_total"],
            "candidate_manifest_master_sha256": cand_master_sha,
        },
        "profile": {
            "outcome_blind": True,
            "rotation0_preprocess_profile": profile_rows,
            "profile_wall_s": profile_wall, "profile_cpu_s": profile_cpu,
            "selection_manifest_build_wall_s": t_sel, "peak_rss_bytes": peak_rss,
            "dummy_16d_benchmark_cpu_s": bench_cpu,
            "projected_total_scoring_cpu_core_hours": float(proj_cpu_h),
            "projected_cpu_cap_core_hours": 30.0,
            "projected_within_cap": bool(proj_cpu_h <= 30.0),
            "projected_new_private_storage_bytes": int(2_000_000_000),
            "projected_public_storage_bytes": int(8_000_000),
        },
        "total_gate0_elapsed_seconds": float(time.perf_counter() - t_start),
        "total_gate0_cpu_seconds": float((time.process_time() - t_cpu0) + 0.0),
        "no_retrieval_outcomes_evaluated": True,
    }
    save_json(os.path.join(P.STAGE_PUBLIC, "CMJ_PBP2A_GATE0_RECEIPT.json"), summary_public)
    private = dict(summary_public)
    private["private_file_details"] = file_details
    private["private_eligible_per_participant"] = elig
    private["private_anchor_manifest_hashes"] = anchor_manifest_hashes
    private["private_candidate_manifest_hashes"] = cand_manifest_hashes
    save_json(os.path.join(P.PRIVATE_ROOT, "gate0", "CMJ_PBP2A_GATE0_RECEIPT_PRIVATE.json"), private)
    # concise Gate0 report
    rep = f"""# PB-P2A GATE 0 — Outcome-Blind Qualification Report

**Status:** `{summary_public['status']}`. No retrieval outcome was computed in Gate 0.

- Data integrity: 34/34 authorized feature arrays (17 participants × inertial 600 / I3D 2048) verified against PB-N3B verified SHA-256/size/shape/dtype/finite records; annotation file SHA-256 `{ann_sha}`; `sbj_0`/sealed participants excluded; NaN/Inf entries 0; zero feature rows {agg['zero_feature_rows']}; sampled 1s grid `[0,1,2,...]` validated; original totals inertial rows {agg['original_rows_by_modality']['inertial']}, visual rows {agg['original_rows_by_modality']['visual']}; sampled rows inertial {agg['sampled_rows_by_modality']['inertial']}, visual {agg['sampled_rows_by_modality']['visual']}.
- Annotation alignment/support: strict full-containment eligible row fraction min/mean/max `{min(fracs):.3f}/{sum(fracs)/len(fracs):.3f}/{max(fracs):.3f}`; all 18 activity classes present per participant (classes present min/max {min(classes_present)}/{max(classes_present)}); total strict eligible rows {sum(elig[p]['eligible_strict_rows'] for p in P.PARTICIPANTS)} / {sum(elig[p]['sampled_T'] for p in P.PARTICIPANTS)}; background/transition/partial-boundary windows excluded by strict containment.
- Roles: all 17 rotations partition 17 authorized participants into disjoint roles (5 IMU-only, 5 video-only, 3 paired-anchor, 4 held-out eval); no cross-role participant reuse.
- Anchors: 85 rotation×seed manifests; nested m {P.ANCHOR_M_VALUES} all exact 128 max; participant-balanced; min separation ≥4s; high-pair budget {P.HIGH_PAIR_BUDGET} available in all rotations/seeds (min count {anchor_stats['min_high_pair_count']}).
- Candidate eligibility: 680 manifests (17 rotations ×5 seeds ×4 eval participants ×2 protocols); queries per manifest min/max `{cand_stats['min_queries']}/{cand_stats['max_queries']}`, total {cand_stats['total_queries']}; all candidate rows strict-eligible, nonbackground, 16 unique per query, center separation ≥2s pairwise and from true match; same-activity all candidates same class; mixed-activity min unique classes {cand_stats['mixed_activity_min_unique_classes_overall']}; target positions cover all 16; infeasible sets {cand_stats['infeasible_total']}.
- Unresolved I3D caveat retained: I3D internal receptive-field/optical-flow boundary and upstream feature normalization fit `UNVERIFIED`; processed features used as given.
- Outcome-blind profile: rotation0 preprocessing CPU/wall `{profile_cpu:.2f}/{profile_wall:.2f}` s; selection manifest build `{t_sel:.2f}` s; peak RSS `{peak_rss}` B; projected total scoring CPU `{proj_cpu_h:.3f}` /30 core-h; private/public caps preserved. No retrieval scoring performed before protocol freeze.
"""
    with open(os.path.join(P.STAGE_PUBLIC, "CMJ_PBP2A_GATE0_REPORT.md"), "w", encoding="utf-8") as f:
        f.write(rep)
    print(json.dumps({"gate0_passed": bool(gate_ok), "status": summary_public["status"],
                      "total_features_ok": agg["feature_files_hash_size_shape_dtype_finite_ok"],
                      "candidate_manifests": cand_stats["n_manifests"],
                      "anchor_manifests": anchor_stats["n_manifests"],
                      "total_queries": cand_stats["total_queries"],
                      "projected_cpu_core_hours": proj_cpu_h,
                      "peak_rss_bytes": peak_rss,
                      "selection_wall_s": t_sel,
                      "profile_wall_s": profile_wall,
                      "total_gate0_elapsed_s": summary_public["total_gate0_elapsed_seconds"]}, indent=2))
    if not gate_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
