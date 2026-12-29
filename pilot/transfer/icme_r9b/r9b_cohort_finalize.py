#!/usr/bin/env python3
"""ICME-R9B Task4/5: aggregate cohort QC, deterministic roles, sealed evaluation
partition, nested allocation manifest and public-safe cohort summary.

All per-participant identities/hashes/manifests remain in the private root.
"""
from __future__ import annotations
import collections, csv, hashlib, json, os, pathlib, random, time
import numpy as np
from scipy import stats

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = pathlib.Path(os.environ.get("ICME_R9B_PRIVATE_ROOT", WT.parent / "runs/icme-r9b-internal"))
R5 = WT / "pilot/transfer/icme_r5/FINAL_VERIFIED_RESULTS.csv"


def sha_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


def bibd_blocks():
    blocks = []
    # AG(2,3): points (x,y) -> index 3*x+y
    for m in range(3):
        for b in range(3):
            blocks.append(sorted((3 * x + ((m * x + b) % 3)) for x in range(3)))
    for c in range(3):
        blocks.append(sorted((3 * c + y) for y in range(3)))
    return blocks


def parse_participants():
    amap_p = PRIV / "cohort_alias_map_private.json"
    sel = json.loads((PRIV / "selected_manifest_private.json").read_text())
    amap = json.loads(amap_p.read_text()) if amap_p.exists() else None
    parts = []
    if amap is not None:
        for pub, info in amap.get("public_aliases", {}).items():
            parts.append({"alias": pub, "actual": info["actual_private"], "base": info["base"], "payload_dir": pathlib.Path(info["payload_dir"]),
                          "public": True})
        for code, actual in amap.get("remaining_private", {}).items():
            parts.append({"alias": code, "actual": actual, "base": sel["participants_private"][actual]["base"],
                          "payload_dir": PRIV / "payload/cohort" / code, "public": False})
    else:
        # pilots only fallback
        for pub, actual in sel["pilot_public_to_actual_private"].items():
            parts.append({"alias": pub, "actual": actual, "base": sel["participants_private"][actual]["base"],
                          "payload_dir": PRIV / "payload/pilot" / pub, "public": True})
    return parts


def load_alias_metrics(alias):
    ep = PRIV / "outputs/eeg" / alias / "eeg_stage_metrics_private.json"
    sp = PRIV / "outputs/spatial" / alias / "spatial_metrics_private.json"
    cache = PRIV / "analysis_ready" / alias
    if not ep.exists() or not sp.exists():
        return None, None, cache
    return json.loads(ep.read_text()), json.loads(sp.read_text()), cache


def evaluate_alias(alias, actual, base, public):
    eeg, sp, cache = load_alias_metrics(alias)
    row = {"alias": alias, "actual_private": actual, "base_private": base, "public": public,
           "eeg200_sha256_private": None}
    if eeg is None or sp is None:
        row.update({"processed": False, "run_all_qc_pass": False, "eligible": False,
                    "attrition_reasons": ["stage_outputs_missing"]})
        return row
    reasons = []
    if not eeg["sync"]["sync_gate_pass"]: reasons.append("sync_gate_fail")
    if not eeg["marker_all_ok"]: reasons.append("raw_derivative_marker_mismatch")
    if not eeg["channel_qc"]["required19_good"]: reasons.append("required19_channel_qc_fail")
    if not eeg["task_timing"]["pass"]: reasons.append("task_marker_timing_mismatch")
    neurl = eeg["neural_integrity"]
    if not (1.0 <= neurl["derivative_unfiltered_std_uv_median"] <= 500.0 and neurl["all_bands_positive_finite"]
            and 0.0 < neurl["alpha_fraction_unfiltered"] < 1.0):
        reasons.append("neural_integrity_gate_fail")
    gr = eeg["raw_vs_derivative_descriptive"]["gradient_template_ratio_derivative_1_15"]["ratio"]
    if gr > 0.10: reasons.append("gradient_residual_fail")
    qr = eeg["cardiac_residual"]["derivative_over_raw_template_ratio"]
    if qr is None or qr > 0.30: reasons.append("cardiac_residual_fail")
    if not sp["motion_qc"]["all_pass"]: reasons.append("motion_qc_fail")
    if not sp["registration_qc"]["all_pass"]: reasons.append("registration_qc_fail")
    if not (sp["roi_metrics"] is not None and sp["independent_ls_recompute"]["status"] == "verified"): reasons.append("roi_or_ls_fail")
    if not (sp["nuisance_info"] is not None and sp["nuisance_info"]["residual_finite"]): reasons.append("nuisance_fail")
    sup = sp["support_qc"]["primary"]; sup_s1 = sp["support_qc"]["s1_fixation_only"]
    longest = int(sup["longest_contiguous_valid_frames"]); span = sup["longest_contiguous_valid_span_inclusive"]
    run_all_qc_pass = len(reasons) == 0
    if run_all_qc_pass and longest < 120:
        reasons.append("support_below_B360_120")
    eligible = len(reasons) == 0
    b720_elig = bool(eligible and longest >= 240)
    fp = cache / "eeg200_19ch_uv_private.npy"
    row.update({"processed": True, "run_all_qc_pass": run_all_qc_pass, "eligible": eligible,
                "attrition_reasons": reasons, "longest_contiguous_valid_frames": longest,
                "longest_span_inclusive": span, "valid_frames_total": int(sup["valid_frames_total"]),
                "s1_longest_contiguous_valid_frames": int(sup_s1["longest_contiguous_valid_frames"]),
                "s1_valid_frames_total": int(sup_s1["valid_frames_total"]),
                "B360_eligible": eligible, "B720_eligible": b720_elig,
                "gradient_ratio": gr, "cardiac_ratio": qr,
                "roi_ls_rel_frob": sp["independent_ls_recompute"]["relative_frobenius_diff"],
                "motion_max_rot_deg": sp["motion_qc"]["max_rotation_deg"],
                "motion_max_trans_mm": sp["motion_qc"]["max_translation_mm"],
                "eeg_std_median": neurl["derivative_unfiltered_std_uv_median"],
                "eeg200_sha256_private": hashlib.sha256(fp.read_bytes()).hexdigest() if fp.exists() else None})
    return row


def main():
    t0 = time.time()
    parts = parse_participants()
    fb_p = PRIV / "fallback_manifest_private.json"
    fb_map = {}
    if fb_p.exists():
        fbm = json.loads(fb_p.read_text()).get("fallback_runs", {})
        for fb_alias, info in sorted(fbm.items(), key=lambda kv: kv[1].get("fallback_index", 99)):
            fb_map.setdefault(info["actual_private"], []).append((fb_alias, info["fallback_base"]))
    out_rows = []
    for p in parts:
        sel_row = evaluate_alias(p["alias"], p["actual"], p["base"], p["public"])
        chosen = sel_row; fallback_used = False; fallback_failures = []
        if not (sel_row.get("processed") and sel_row.get("eligible")):
            for fb_alias, fb_base in fb_map.get(p["actual"], []):
                fb_row = evaluate_alias(fb_alias, p["actual"], fb_base, False)
                if fb_row.get("processed") and fb_row.get("eligible"):
                    chosen = fb_row; fallback_used = True
                    break
                fallback_failures.append({"fallback_alias": fb_alias, "reasons": fb_row.get("attrition_reasons", [])})
        chosen["selected_alias"] = p["alias"]
        chosen["selected_base_private"] = p["base"]
        chosen["fallback_used"] = fallback_used
        chosen["selected_failure_reasons"] = sel_row.get("attrition_reasons", [])
        chosen["fallback_failures"] = fallback_failures
        out_rows.append(chosen)
    processed = [r for r in out_rows if r.get("processed")]
    b360 = [r for r in processed if r.get("B360_eligible")]
    b720 = [r for r in processed if r.get("B720_eligible")]
    hashes = [r["eeg200_sha256_private"] for r in processed if r.get("eeg200_sha256_private")]
    duplicates = len(hashes) - len(set(hashes))
    role_rule = "sort eligible participants by sha256('r9b-role|20261222|'+private_participant_id); first 10 = training_core; remaining = untouched_evaluation"
    roles = {}
    if len(b360) >= 20:
        ordered = sorted(b360, key=lambda r: sha_text("r9b-role|20261222|" + r["actual_private"]))
        for i, r in enumerate(ordered):
            roles[r["actual_private"]] = "training_core" if i < 10 else "untouched_evaluation"
    eval_rows = [r for r in b360 if roles.get(r["actual_private"]) == "untouched_evaluation"]
    train_rows = [r for r in b360 if roles.get(r["actual_private"]) == "training_core"]
    b720_train = [r for r in b720 if roles.get(r["actual_private"]) == "training_core"]
    b720_eval = [r for r in b720 if roles.get(r["actual_private"]) == "untouched_evaluation"]
    def support_interval(r, S):
        span = r["longest_span_inclusive"]; a, b = int(span[0]), int(span[1]); length = b - a + 1
        start = a + (length - S) // 2
        return list(range(start, start + S))
    alloc_manifest = {"schema": "r9b-allocation-manifest-private-v1", "role_rule": role_rule, "seeds": {
        "role": "r9b-role|20261222", "point": "r9b-point|20261222", "start": "r9b-start|20261222", "budgets": ["B360", "B720"],
        "bibd": "AG(2,3) 12 blocks: y=mx+b m=0..2 b=0..2 and x=c c=0..2"}, "budgets": {}}
    for bname, S, pool in [("B360", 120, b360), ("B720", 240, b720)]:
        pool_train = [r for r in pool if roles.get(r["actual_private"]) == "training_core"]
        pool_eval = [r for r in pool if roles.get(r["actual_private"]) == "untouched_evaluation"]
        binfo = {"support_frames": S, "n_eligible": len(pool), "n_training_core": len(pool_train),
                 "n_untouched_evaluation": len(pool_eval), "qualified": bool(len(pool) >= 20 and len(pool_eval) >= 10 and len(pool_train) >= 10),
                 "support_intervals_private": {}, "universes": []}
        for r in pool:
            binfo["support_intervals_private"][r["actual_private"]] = support_interval(r, S)
        if len(pool_train) >= 10:
            tc_order = sorted(pool_train, key=lambda r: sha_text("r9b-role|20261222|" + r["actual_private"]))
            supports = {r["actual_private"]: support_interval(r, S) for r in tc_order}
            blocks = bibd_blocks()
            for u in range(10):
                omitted = tc_order[u]["actual_private"] if u < len(tc_order) else None
                universe = [r for r in tc_order if r["actual_private"] != omitted]
                if len(universe) != 9: continue
                porder = sorted(universe, key=lambda r: sha_text(f"r9b-point|20261222|{u}|" + r["actual_private"]))
                point_to_actual = {i: porder[i]["actual_private"] for i in range(9)}
                draws = []
                for d, block in enumerate(blocks):
                    bset = {point_to_actual[i] for i in block}
                    arms = {}
                    for arm, L, role_block in [("N3", S, bset), ("N6", S // 2, set(point_to_actual.values()) - bset), ("N9", S // 3, set(point_to_actual.values()))]:
                        segs = {}
                        for pid in sorted(role_block):
                            q = int.from_bytes(hashlib.sha256(f"r9b-start|20261222|{u}|{d}|{pid}".encode()).digest()[:8], "big") / float(2 ** 64)
                            off = 0 if arm == "N3" else int(np.floor(q * (S - L + 1)))
                            full_support = supports[pid]
                            segs[pid] = {"offset_in_support": off, "length": L, "global_frame_indices": full_support[off:off + L]}
                        arms[arm] = {"n_participants": len(segs), "frames_per_participant": L, "total_frames": len(segs) * L, "segments": segs}
                    draws.append({"draw": d, "bibd_block_points": block, "arms": arms})
                binfo["universes"].append({"universe": u, "omitted_training_core": omitted, "point_to_participant": point_to_actual, "draws": draws})
        alloc_manifest["budgets"][bname] = binfo
    elig_manifest = {"schema": "r9b-cohort-eligibility-manifest-private-v1", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                     "participants": out_rows, "n_processed": len(processed), "n_B360_eligible": len(b360), "n_B720_eligible": len(b720),
                     "roles_private": roles, "role_rule": role_rule, "duplicate_count": duplicates,
                     "fallback_used_count": sum(1 for r in out_rows if r.get("fallback_used"))}
    (PRIV / "R9B_COHORT_ELIGIBILITY_MANIFEST_PRIVATE.json").write_text(json.dumps(elig_manifest, indent=1, sort_keys=True) + "\n")
    sealed = {"schema": "r9b-sealed-evaluation-partition-private-v1", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "role_rule": role_rule, "B360_untouched_evaluation_participants_private": [r["actual_private"] for r in eval_rows],
              "B720_untouched_evaluation_participants_private": [r["actual_private"] for r in b720_eval],
              "B360_training_core_participants_private": [r["actual_private"] for r in train_rows], "sealed": True,
              "note": "evaluation targets never used for normalization/alpha selection/mapping/fitting; public reports aggregate only"}
    (PRIV / "R9B_SEALED_EVALUATION_PARTITION_PRIVATE.json").write_text(json.dumps(sealed, indent=1, sort_keys=True) + "\n")
    (PRIV / "R9B_ALLOCATION_MANIFEST_PRIVATE.json").write_text(json.dumps(alloc_manifest, indent=1, sort_keys=True) + "\n")
    attrition = collections.Counter()
    for r in out_rows:
        for x in r.get("attrition_reasons", []): attrition[x] += 1
        if r.get("selected_failure_reasons") and r.get("fallback_used"):
            pass
    longest_vals = [r["longest_contiguous_valid_frames"] for r in processed]
    valid_vals = [r["valid_frames_total"] for r in processed]
    s1_longest_vals = [r["s1_longest_contiguous_valid_frames"] for r in processed]
    hist_precision = {}
    if R5.exists():
        with R5.open() as f:
            for row in csv.DictReader(f):
                key = row.get("result_id", "")
                if key in ("P6B1_primary_C2_A_B360", "P6B1_primary_C2_A_B720"):
                    sd = float(row["sd_sample"]) if row.get("sd_sample") else None
                    n_hist = float(row["n_participants"]) if row.get("n_participants") else None
                    if sd is not None:
                        n_eval = max(1, len(b720_eval) if key.endswith("B720") else len(eval_rows)); se = sd / np.sqrt(n_eval)
                        tcrit = float(stats.t.ppf(0.975, n_eval - 1)); t80 = float(stats.t.ppf(0.80, n_eval - 1))
                        hist_precision[key] = {"historical_aggregate_sd_sample": sd, "historical_n_participants": n_hist,
                                               "projected_n_eval": n_eval, "projected_se_of_paired_contrast": se,
                                               "projected_95ci_half_width_normal_t": tcrit * se,
                                               "projected_mde_80pct_power_approx": (tcrit + t80) * se,
                                               "note": "historical aggregate statistics only; no R9B outcomes used; projection is planning precision not a new effect claim"}
    out_elig = {
        "schema": "r9b-cohort-preparation-summary-v1", "stage": "ICME-R9B",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": "ds007216 v1.2.0 CC0",
        "scope": "Existing selected cohort; ExperienceSampling fragmented/quasi-rest cross-condition extension; GradCPT excluded; no prediction outcomes used",
        "participants": {"nominal": 24, "selected_one_run_each": len(parts), "processed": len(processed),
                         "pilot_aliases": [p["alias"] for p in parts if p["public"]],
                         "duplicate_processed_signal_hashes": duplicates,
                         "fallback_used_count": sum(1 for r in out_rows if r.get("fallback_used")),
                         "role_split_rule": role_rule,
                         "roles": {"training_core": len(train_rows), "untouched_evaluation": len(eval_rows)}},
        "eligibility": {
            "B360_primary": {"eligible_participants": len(b360), "training_core": len(train_rows), "untouched_evaluation": len(eval_rows),
                             "qualified": bool(len(b360) >= 20 and len(eval_rows) >= 10),
                             "support_frames_required": 120, "N3_N6_N9_frames_per_participant": [120, 60, 40]},
            "B720_secondary": {"eligible_participants": len(b720), "training_core": len(b720_train), "untouched_evaluation": len(b720_eval),
                               "qualified": bool(len(b720) >= 20 and len(b720_eval) >= 10),
                               "support_frames_required": 240, "N3_N6_N9_frames_per_participant": [240, 120, 80]},
            "S1_fixation_only_sensitivity": {"B360_eligible_count_arith": sum(1 for x in s1_longest_vals if x >= 120),
                                             "B720_eligible_count_arith": sum(1 for x in s1_longest_vals if x >= 240),
                                             "longest_contiguous_range": [min(s1_longest_vals), max(s1_longest_vals)] if s1_longest_vals else None},
        },
        "support": {"longest_contiguous_valid_frames_min_median_max": [min(longest_vals), float(np.median(longest_vals)), max(longest_vals)] if longest_vals else None,
                    "valid_frames_total_min_median_max": [min(valid_vals), float(np.median(valid_vals)), max(valid_vals)] if valid_vals else None,
                    "S1_fixation_only_longest_min_median_max": [min(s1_longest_vals), float(np.median(s1_longest_vals)), max(s1_longest_vals)] if s1_longest_vals else None},
        "attrition_reason_counts": dict(attrition),
        "predicted_statistical_precision_historical_only": hist_precision,
        "limitations": [
            "ExperienceSampling recordings are fragmented/quasi-rest with intermittent probes; not uninterrupted resting-state replication.",
            "Bergen/CWreg derivative preprocessing algorithm/units/reference undocumented in release; empirically verified only by frozen checks with disclosed limitations.",
            "No susceptibility distortion correction or slice-timing interpolation in R9B pipeline; raw BOLD only, no fMRI derivatives.",
            "24 nominal participants leaves limited attrition margin; T1w only session-001; one selected run with missing preproc report (independently verified).",
            "Public reports contain aggregate/pilot-alias metrics only; per-participant manifests/sealed evaluation partition remain private.",
        ],
        "runtime_wall_seconds": time.time() - t0,
    }
    (HERE / "R9B_COHORT_PREPARATION_SUMMARY.json").write_text(json.dumps(out_elig, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"processed": len(processed), "B360": len(b360), "B720": len(b720),
                      "roles_train": len(train_rows), "roles_eval": len(eval_rows),
                      "B720_roles": [len(b720_train), len(b720_eval)], "duplicates": duplicates,
                      "fallback_used": out_elig["participants"]["fallback_used_count"],
                      "attrition": dict(attrition), "support": out_elig["support"], "wall_seconds": time.time() - t0}, indent=1, default=str))


if __name__ == "__main__":
    main()
