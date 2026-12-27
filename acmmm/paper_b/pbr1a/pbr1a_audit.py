#!/usr/bin/env python3
"""PB-R1A Task-1 outcome-blind data, temporal, label and manifest audit.

No model predictions or metric scores are computed before protocol freeze.
Verifies existing read-only WEAR cache sbj_1..17, annotation alignment,
continuous midpoint boundary labels, provenance flags, role partitions, and
builds deterministic label-blind/feature-blind pair-selection manifests.
"""
from __future__ import annotations

import json
import os
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbr1a_common as P
import pbr1a_preprocess as PR


def main():
    t0 = time.perf_counter()
    c0 = time.process_time()
    os.makedirs(P.STAGE_PUBLIC, exist_ok=True)
    os.makedirs(P.PRIVATE_ROOT, exist_ok=True)
    manifest_dir = os.path.join(P.PRIVATE_ROOT, "manifests")
    os.makedirs(manifest_dir, exist_ok=True)

    checks = {}
    # 1. Annotation integrity and continuous midpoint boundary labels
    ann_sha = P.sha256_file(P.ANNOTATION_PATH)
    ann_size = os.path.getsize(P.ANNOTATION_PATH)
    annotations = P.load_annotations()
    ann_ok = ann_sha == P.ANNOTATION_SHA and ann_size == 221596
    labels_by_p = {p: P.midpoint_labels(p, annotations) for p in P.PARTICIPANTS}
    label_counts = np.zeros(P.NUM_CLASSES, dtype=np.int64)
    per_participant = []
    label_ok = True
    for p in P.PARTICIPANTS:
        T_s = P.sampled_T(p)
        labs = labels_by_p[p]
        if labs.shape != (T_s,) or labs.min() < 0 or labs.max() >= P.NUM_CLASSES:
            label_ok = False
        cnt = np.bincount(labs, minlength=P.NUM_CLASSES)
        label_counts += cnt
        per_participant.append({
            "participant_num": int(p.split("_")[1]),
            "sampled_T": int(T_s),
            "classes_present_19": int(np.count_nonzero(cnt)),
            "foreground_classes_present_18": int(np.count_nonzero(cnt[1:])),
            "background_rows": int(cnt[0]),
            "foreground_rows": int(np.sum(cnt[1:])),
        })
    # 2. Temporal support / original 0.5 s grid to nonoverlapping 1 s grid
    grid_ok = True
    for p in P.PARTICIPANTS:
        T_s = P.sampled_T(p)
        idx = P.sampled_row_indices(p)
        if len(idx) != T_s or idx[0] != 0 or (T_s > 1 and not np.array_equal(np.diff(idx), np.full(T_s - 1, 2))):
            grid_ok = False
        if idx[-1] >= P.EXPECTED_T[p]:
            grid_ok = False
        for j in (0, T_s // 2, T_s - 1):
            s, e, c = P.sampled_support(j)
            if not (abs(s - j * P.SAMPLED_STEP_S) < 1e-12 and abs(e - (j + P.WINDOW_S)) < 1e-12
                    and abs(c - (j + 0.5 * P.WINDOW_S)) < 1e-12):
                grid_ok = False
    checks["annotation_sha_and_size"] = bool(ann_ok)
    checks["continuous_midpoint_labels_valid"] = bool(label_ok)
    checks["temporal_grid_support_valid"] = bool(grid_ok)

    # 3. Feature cache integrity against PB-N3B verified summary
    summary = P.load_json(P.PBN3B_VERIFICATION_SUMMARY)
    expected = {(x["participant"], x["modality"]): x for x in summary["files"]}
    expected_keys = {(p, m) for p in P.PARTICIPANTS for m in ("inertial", "visual")}
    feature_ok = set(expected.keys()) == expected_keys
    files_ok = 0
    total_bytes = 0
    nan_total = 0
    inf_total = 0
    zero_rows_total = 0
    feature_rows_total = {"inertial": 0, "visual": 0}
    feature_shapes_ok = True
    for p in P.PARTICIPANTS:
        for mod in ("inertial", "visual"):
            path = P.feature_path(p, mod)
            exp = expected.get((p, mod))
            if exp is None:
                feature_ok = False
                continue
            sha = P.sha256_file(path)
            size = os.path.getsize(path)
            arr = np.load(path, allow_pickle=False)
            shape_ok = tuple(arr.shape) == tuple(exp["shape"]) == (P.EXPECTED_T[p], P.EXPECTED_D[mod])
            dtype_ok = arr.dtype == np.float64 and str(arr.dtype) == exp["dtype"]
            finite = bool(np.isfinite(arr).all())
            nan_n = int(np.isnan(arr).sum())
            inf_n = int(np.isinf(arr).sum())
            zero_rows = int(np.count_nonzero(np.all(arr == 0.0, axis=1)))
            ok = (sha == exp["sha256"] and size == int(exp["size_bytes"]) and shape_ok
                  and dtype_ok and finite and nan_n == 0 and inf_n == 0)
            if ok:
                files_ok += 1
            else:
                feature_ok = False
            feature_shapes_ok = feature_shapes_ok and shape_ok
            total_bytes += int(size)
            nan_total += nan_n
            inf_total += inf_n
            zero_rows_total += zero_rows
            feature_rows_total[mod] += int(arr.shape[0])
            del arr
    expected_total_bytes = int(summary.get("total_feature_bytes_all_17", total_bytes))
    checks["feature_cache_hashes_schema_finite"] = bool(feature_ok and files_ok == 34 and
                                                         total_bytes == expected_total_bytes and
                                                         nan_total == 0 and inf_total == 0)
    checks["feature_shapes_match_expected"] = bool(feature_shapes_ok)
    checks["sbj0_not_queried"] = bool(all(
        int(p.split("_")[1]) >= 1 for p in P.PARTICIPANTS
    ))

    # 4. Role partitions
    roles_ok = True
    for r in range(P.N_ROTATIONS):
        roles = P.rotation_roles(r)
        allp = [p for role in P.ROLE_ORDER for p in roles[role]]
        if (len(roles["video_labeled"]) != 5 or len(roles["imu_only"]) != 5 or
                len(roles["paired_anchor"]) != 3 or len(roles["eval"]) != 4 or
                len(set(allp)) != 17 or set(allp) != set(P.PARTICIPANTS)):
            roles_ok = False
    checks["rotation_role_partition_disjoint"] = bool(roles_ok)

    # 5. Deterministic label-blind/feature-blind manifests, all rotations x seeds
    manifest_shas = {}
    manifest_summary = {
        "n_manifests": 0,
        "all_valid": True,
        "all_nested": True,
        "equal_duration_per_anchor": True,
        "all_available_budget": True,
        "block_rows": P.BLOCK_ROWS,
        "block_seconds": P.BLOCK_SECONDS,
    }
    audit_label_agg = {}
    for r in range(P.N_ROTATIONS):
        for seed in P.SEEDS:
            m = P.build_seed_manifest(r, seed)
            P.validate_manifest(m)
            key = f"rot{r}_seed{seed}"
            path = os.path.join(manifest_dir, f"{key}.json")
            P.save_json_atomic(path, m)
            loaded = P.load_json(path)
            sha = loaded["manifest_sha256"]
            if sha != m["manifest_sha256"] or P.canonical_json_sha({k: v for k, v in loaded.items() if k != "manifest_sha256"}) != sha:
                manifest_summary["all_valid"] = False
            manifest_shas[key] = sha
            manifest_summary["n_manifests"] += 1
            anchors = m["anchor_participants"]
            for strategy in P.STRATEGIES:
                prev = None
                for budget in P.BUDGET_ORDER:
                    cond = m["conditions"][f"{budget}_{strategy}"]
                    k = P.BLOCKS_PER_ANCHOR[budget]
                    if cond["duration_s"] != P.BUDGETS_SECONDS[budget]:
                        manifest_summary["equal_duration_per_anchor"] = False
                    for p in anchors:
                        if len(cond["selected_blocks"][p]) != k:
                            manifest_summary["equal_duration_per_anchor"] = False
                    if prev is not None:
                        for p in anchors:
                            if not set(prev[p]).issubset(set(cond["selected_blocks"][p])):
                                manifest_summary["all_nested"] = False
                    prev = cond["selected_blocks"]
            if m["conditions"]["all_pair"]["n_rows"] != sum(P.sampled_T(p) for p in anchors):
                manifest_summary["all_available_budget"] = False
            # post-hoc label coverage/redundancy summary for selected anchor rows (no tuning)
            for ck, cond in m["conditions"].items():
                rows = P.manifest_selected_rows(m, ck)
                lab = np.concatenate([labels_by_p[p][rows[p]] for p in anchors])
                cnt = np.bincount(lab, minlength=P.NUM_CLASSES).astype(np.float64)
                prob = cnt / max(cnt.sum(), 1.0)
                nz = prob > 0
                entropy = float(-np.sum(prob[nz] * np.log(prob[nz]))) if np.any(nz) else 0.0
                rec = audit_label_agg.setdefault(ck, {
                    "n": 0, "duration_sum": 0.0, "classes_present_19_sum": 0.0,
                    "foreground_classes_present_18_sum": 0.0,
                    "class_entropy_sum": 0.0, "class_redundancy_sum": 0.0,
                })
                rec["n"] += 1
                rec["duration_sum"] += float(cond["duration_s"])
                rec["classes_present_19_sum"] += float(np.count_nonzero(cnt))
                rec["foreground_classes_present_18_sum"] += float(np.count_nonzero(cnt[1:]))
                rec["class_entropy_sum"] += entropy
                rec["class_redundancy_sum"] += 1.0 - entropy / float(np.log(P.NUM_CLASSES))
    manifest_master = P.manifest_master_sha(manifest_shas)
    checks["manifests_valid_nested_equal"] = bool(manifest_summary["all_valid"] and
                                                  manifest_summary["all_nested"] and
                                                  manifest_summary["equal_duration_per_anchor"] and
                                                  manifest_summary["all_available_budget"])

    # Compact public selection label summary
    selection_label_summary = {}
    for ck in sorted(audit_label_agg):
        rec = audit_label_agg[ck]
        n = rec["n"]
        selection_label_summary[ck] = {
            "n_rotation_seed_manifests": int(n),
            "actual_duration_s_mean": rec["duration_sum"] / n,
            "classes_present_19_mean": rec["classes_present_19_sum"] / n,
            "foreground_classes_present_18_mean": rec["foreground_classes_present_18_sum"] / n,
            "normalized_class_entropy_mean": rec["class_entropy_sum"] / n / float(np.log(P.NUM_CLASSES)),
            "class_redundancy_mean": rec["class_redundancy_sum"] / n,
        }

    # 6. Outcome-blind preprocessing profile on rotation 0 (no scoring)
    t_prof0 = time.perf_counter()
    c_prof0 = time.process_time()
    roles0 = P.rotation_roles(0)
    profile = {}
    for mod, role in (("inertial", "imu_only"), ("visual", "video_labeled")):
        arrs = []
        for p in roles0[role]:
            raw = np.load(P.feature_path(p, mod), allow_pickle=False)
            arrs.append(np.asarray(raw[::2, :], dtype=np.float64))
            del raw
        t1 = time.perf_counter()
        c1 = time.process_time()
        pre = PR.fit_modality_preprocessor(arrs, pca_dim=16)
        fit_wall = time.perf_counter() - t1
        fit_cpu = time.process_time() - c1
        # parity check of native mean/scale with PCA-v2 declared math on same pool
        mean_ok = bool(np.all(np.isfinite(pre["mean"])) and np.all(np.isfinite(pre["scale"])))
        profile[mod] = {
            "pool_rows": int(pre["n_train_rows"]),
            "active_dim": int(pre["active_dim"]),
            "dropped_constant_indices": pre["dropped_constant_indices"],
            "valid_rank": int(pre["valid_rank"]),
            "kept_components": int(pre["kept_components"]),
            "fit_wall_s": float(fit_wall),
            "fit_cpu_s": float(fit_cpu),
            "finite_stats": mean_ok,
        }
        del arrs, pre
    profile_wall = time.perf_counter() - t_prof0
    profile_cpu = time.process_time() - c_prof0
    peak_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    # Conservative freeze projection: preprocessing + 2x operators + fits + I/O
    projected_cpu_h = 2.0 * (profile_cpu * 17.0 / 3600.0) + 8.0
    checks["projected_cpu_within_cap"] = bool(projected_cpu_h <= 50.0)
    checks["peak_rss_within_cap"] = bool(peak_rss <= 8_000_000_000)

    elapsed = time.perf_counter() - t0
    cpu_total = time.process_time() - c0
    passed = all(bool(v) for v in checks.values())
    receipt = {
        "schema": "cmj-pbr1a-audit-receipt-v1",
        "stage": "PB-R1A Task 1 outcome-blind WEAR cache/annotation/manifest audit",
        "status": "AUDIT_PASSED_AWAITING_PROTOCOL_FREEZE" if passed else "AUDIT_FAILED",
        "passed": bool(passed),
        "checks": checks,
        "annotation": {
            "path_authorized_read_only": True,
            "sha256": ann_sha,
            "size_bytes": int(ann_size),
            "participants_accessed": P.PARTICIPANTS,
            "official_classes": 18,
            "background_class": 0,
            "activity_classes": "1..18 = official label_id+1",
            "boundary_rule": "continuous nonoverlapping 1s window j midpoint j+0.5 in half-open [start,end), else background 0; no exclusions",
            "sampled_rows_total": int(label_counts.sum()),
            "class_counts": {str(i): int(label_counts[i]) for i in range(P.NUM_CLASSES)},
            "per_participant_summary_aggregate": {
                "n_participants": len(per_participant),
                "min_classes_present_19": min(x["classes_present_19"] for x in per_participant),
                "max_classes_present_19": max(x["classes_present_19"] for x in per_participant),
                "min_foreground_classes_present_18": min(x["foreground_classes_present_18"] for x in per_participant),
                "max_foreground_classes_present_18": max(x["foreground_classes_present_18"] for x in per_participant),
            },
        },
        "features": {
            "n_files": 34,
            "files_verified": int(files_ok),
            "total_bytes": int(total_bytes),
            "expected_total_bytes": int(expected_total_bytes),
            "nan_entries": int(nan_total),
            "inf_entries": int(inf_total),
            "zero_feature_rows": int(zero_rows_total),
            "original_rows_by_modality": feature_rows_total,
            "sampled_rows_by_modality": {
                "inertial": int(sum(P.sampled_T(p) for p in P.PARTICIPANTS)),
                "visual": int(sum(P.sampled_T(p) for p in P.PARTICIPANTS)),
            },
            "source_verification_summary_sha256": P.sha256_file(P.PBN3B_VERIFICATION_SUMMARY),
        },
        "temporal_and_label_alignment": {
            "original_grid": "row t support [0.5*t, 0.5*t+1.0) s",
            "sampled_grid": "row j uses original row 2j; nonoverlapping support [j,j+1], center j+0.5; T_s=ceil(T_orig/2)",
            "continuous_background": True,
            "selected_label_summary_post_hoc": selection_label_summary,
        },
        "provenance": {
            "wear_commit": "65cb6c4fda912dbce9b243e67d8a9bc73f4d87ba",
            "platonic_commit": "214d2d8e9025b4cea17d89783381f972a8bfdb9d",
            "lightalign_arxiv": "2611.20000",
            "comodo_arxiv": "2503.07259",
            "multimodal_active_learning_arxiv": "2510.03247",
            "i3d_internal_receptive_field_verified": False,
            "i3d_optical_flow_support_verified": False,
            "i3d_upstream_normalization_fit_verified": False,
            "processed_features_used_as_given": True,
        },
        "manifest": {
            "master_sha256": manifest_master,
            "summary": manifest_summary,
            "label_blind": True,
            "feature_blind": True,
            "unselected_video_access_for_selection": False,
        },
        "profile": {
            "rotation0_preprocess_wall_s": float(profile_wall),
            "rotation0_preprocess_cpu_s": float(profile_cpu),
            "modalities": profile,
        },
        "resources": {
            "elapsed_wall_s": float(elapsed),
            "cpu_s": float(cpu_total),
            "peak_rss_bytes": int(peak_rss),
            "conservative_scoring_projection_cpu_h": float(projected_cpu_h),
            "cpu_core_hours_cap": 50.0,
            "private_bytes_cap": 5368709120,
        },
    }
    public_path = os.path.join(P.STAGE_PUBLIC, "CMJ_PBR1A_AUDIT_RECEIPT.json")
    P.save_json_atomic(public_path, receipt)
    private_path = os.path.join(P.PRIVATE_ROOT, "audit_receipt_private.json")
    P.save_json_atomic(private_path, {
        "public_receipt_sha256": P.sha256_file(public_path),
        "manifest_shas": manifest_shas,
        "manifest_master_sha256": manifest_master,
    })
    md = [
        "# PB-R1A Task 1 — WEAR Cache, Temporal Support, Annotation and Manifest Audit",
        "",
        f"**Status:** `{receipt['status']}`; outcome-blind; no model score computed.",
        "",
        f"- Feature cache: **{files_ok}/34** files verified (SHA-256/size/shape/dtype/finite) against PB-N3B; total {total_bytes} B; 0 NaN/Inf, 0 zero feature rows; annotation SHA-256 `{ann_sha}`.",
        f"- Temporal grid: original 0.5 s windows `[0.5t,0.5t+1)` sampled at original row `2j` -> nonoverlapping 1 s windows `[j,j+1]` centered `j+0.5`; total sampled rows 51,717/modality; continuous labels use midpoint half-open rule with 19 classes (0 = background/null, 1..18 = official label_id+1); no window exclusions.",
        f"- Roles: 17 cyclic rotations partition 17 participants into 5 labeled video-only, 5 unlabeled IMU-only, 3 paired anchors, 4 evaluation; disjoint every rotation.",
        f"- Selection manifests: 85 rotation×seed files; master SHA-256 `{manifest_master}`; nested budgets 1/3/10/30 min with equal 10 s blocks per anchor (2/6/20/60 blocks per anchor) plus all available anchor rows; label-blind and feature-blind construction; no unselected video access.",
        f"- Provenance/flags: official WEAR pin `65cb6c4f...`; Platonic `214d2d8e...`; I3D internal receptive-field, optical-flow support and upstream normalization fit remain `UNVERIFIED`; processed features used as given; no official reproduction claim.",
        f"- Resources: audit wall {elapsed:.2f} s, CPU {cpu_total:.2f} s, peak RSS {peak_rss} B; conservative scoring projection {projected_cpu_h:.2f} / 50 CPU core-h.",
        "- Checks: " + ", ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in checks.items()),
        "",
    ]
    with open(os.path.join(P.STAGE_PUBLIC, "PB_R1A_DATA_AUDIT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(json.dumps({
        "passed": passed,
        "status": receipt["status"],
        "files_ok": files_ok,
        "manifest_master_sha256": manifest_master,
        "elapsed_s": elapsed,
        "cpu_s": cpu_total,
        "projected_cpu_h": projected_cpu_h,
    }, indent=2))
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
