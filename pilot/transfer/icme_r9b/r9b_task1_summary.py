#!/usr/bin/env python3
"""ICME-R9B Task 1 public-safe summary + private deterministic selection manifest.

Sources: cached ds007216 v1.2.0 metadata/header summary in the private task root.
No raw/derivative signal or BOLD/T1w/fmap image payload is read.
"""
from __future__ import annotations
import collections, csv, hashlib, json, os, pathlib, re, time

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = pathlib.Path(os.environ.get("ICME_R9B_PRIVATE_ROOT", WT.parent / "runs/icme-r9b-internal"))
META = PRIV / "metadata"
M = META / "ds007216_release_metadata"
INV = META / "ds007216_s3_inventory_private.json"
HDRS = META / "ds007216_nifti_headers_private.json"
STD19 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8",
         "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]


def main():
    t0 = time.time()
    inv = json.loads(INV.read_text())
    hdrs = json.loads(HDRS.read_text())["headers"]
    objs = [o for o in inv["objects"] if not os.path.basename(o["key"]).startswith("._")]
    aud = json.loads((PRIV / "outputs/R9B_DS007216_RUN_AUDIT_PRIVATE.json").read_text())["run_records_public"]
    # timing agreement flag
    timing = {}
    for base, r in aud.items():
        if r["task"] != "ExperienceSampling" or not r.get("raw_eeg_present"):
            continue
        sub, ses = base.split("_")[:2]
        rows = list(csv.DictReader((M / sub / ses / "eeg" / f"{base}_events.tsv").open(encoding="utf-8-sig"), delimiter="\t"))
        tr = [float(x["onset"]) for x in rows if x["trial_type"].startswith("Tr/")]
        fp = M / sub / ses / "func" / f"{base}_events.tsv"
        if not fp.exists():
            fp = M / sub / ses / "func" / f"{base}_events_corrected.tsv"
        if not fp.exists() or not tr:
            timing[base] = {"pass": False, "reason": "missing_events_or_triggers"}
            continue
        fr = list(csv.DictReader(fp.open(encoding="utf-8-sig"), delimiter="\t"))
        on = [float(x["onset"]) for x in fr]
        import numpy as np
        on_arr = np.array(on)
        byt = collections.defaultdict(list)
        for x in rows:
            if x["trial_type"].startswith("Stimulus") and not x["trial_type"].endswith("S255"):
                byt[x["trial_type"]].append(float(x["onset"]) - tr[0])
        best = None
        for typ, ts in byt.items():
            ts_arr = np.array(ts); used = set(); matched = []
            for j, x in enumerate(on_arr):
                cand = [(abs(ts_arr[k] - x), k) for k in range(len(ts_arr)) if k not in used and abs(ts_arr[k] - x) < 0.8]
                if cand:
                    d, k = min(cand); matched.append((j, float(ts_arr[k] - x))); used.add(k)
            if best is None or len(matched) > best[0]:
                best = (len(matched), typ, len(ts_arr), matched)
        if best is None:
            timing[base] = {"pass": False, "reason": "no_item_markers"}
            continue
        nmatched, typ, ntype, matched = best
        arr = np.array([d for _, d in matched])
        med = float(np.median(arr)); maxdev = float(np.max(np.abs(arr - med)))
        unmatched = ntype - nmatched
        ok = bool(nmatched == 78 and unmatched in (0, 6) and maxdev <= 0.15 and abs(med) <= 0.15)
        timing[base] = {"pass": ok, "n_matched": int(nmatched), "n_unmatched_extras": int(unmatched),
                        "median_residual_s": med, "max_abs_dev_from_median_s": maxdev,
                        "marker_type": typ}

    # deterministic run selection per participant
    runs_by_sub = collections.defaultdict(list); rejected = collections.Counter()
    for base, r in aud.items():
        if r["task"] != "ExperienceSampling":
            continue
        sub = base.split("_")[0]; ses = base.split("_")[1]; run_no = int(r["run"])
        reasons = []
        if not r.get("raw_eeg_present") or not r.get("bold_present"):
            reasons.append("missing_raw_or_bold")
        vdiff = None
        if r.get("vmrk_tr_count") is not None and r.get("bold_n_volumes") is not None:
            vdiff = int(r["vmrk_tr_count"]) - int(r["bold_n_volumes"])
            if vdiff < 0:
                reasons.append("fewer_triggers_than_volumes")
            elif vdiff > 2:
                reasons.append("unexpected_extra_triggers")
        else:
            reasons.append("missing_trigger_or_volume_count")
        tf = timing.get(base, {"pass": False, "reason": "no_timing"})
        if not tf["pass"]:
            reasons.append("task_marker_timing_mismatch")
        if any("events" in k for k in r.get("derivative_files", {})):
            reasons.append("special_derivative_event_files")
        if "eeg_Bergen_CWreg.set" not in r.get("derivative_files", {}) or "eeg_Bergen_CWreg.fdt" not in r.get("derivative_files", {}):
            reasons.append("missing_cwreg_derivative")
        if not r.get("t1w_session_available") or not r.get("fmap_phasediff_available"):
            reasons.append("missing_same_session_t1w_or_fmap")
        item = {"base": base, "public_run_code": r["public_run_code"], "ses": ses, "run": run_no,
                "n_volumes": r.get("bold_n_volumes"), "vmrk_tr_count": r.get("vmrk_tr_count"),
                "vmrk_minus_volumes": vdiff, "report_missing": bool(r.get("report_missing")),
                "t1w_session": bool(r.get("t1w_session_available")), "fmap": bool(r.get("fmap_phasediff_available")),
                "derivative_files": r.get("derivative_files", {}), "timing": tf, "hard_invalid_reasons": reasons}
        runs_by_sub[sub].append(item)
        for x in reasons:
            rejected[x] += 1

    selected = {}
    for sub in sorted(runs_by_sub):
        cands = []
        for x in runs_by_sub[sub]:
            if x["hard_invalid_reasons"]:
                continue
            # prefer report present, then session-001 (same-session T1w), then lowest ES run number
            score = (0 if not x["report_missing"] else 1, 0 if x["ses"] == "ses-001" else 1, x["run"])
            cands.append((score, x))
        if not cands:
            continue
        cands.sort(key=lambda z: z[0])
        selected[sub] = dict(cands[0][1], fallback_order=[x["base"] for _, x in cands[1:]])
    # fallback ranking order should prefer ses-001/report present/run no; already score order; keep all valid candidates
    # participant alias map for pilots: deterministic first two complete-session report-present candidates
    all_sub_sorted = sorted(runs_by_sub)
    def complete_session_report_present(sub, x):
        sess_runs = aud.get(x["base"], {})
        same_ses = [r for b, r in aud.items() if b.startswith(sub + "_" + x["ses"] + "_")]
        es_runs = [r for r in same_ses if r["task"] == "ExperienceSampling" and r.get("raw_eeg_present") and r.get("bold_present")]
        return (not x["report_missing"]) and len(es_runs) >= 3
    pilot_order = [s for s in all_sub_sorted if s in selected and complete_session_report_present(s, selected[s])]
    pilot_map = {f"ds007216_pilot_{'AB'[i]}": pilot_order[i] for i in range(min(2, len(pilot_order)))}
    # exact selected file set and payload estimates (all required categories)
    def files_for(base):
        sub, ses = base.split("_")[:2]
        cats = {"raw_eeg": [], "derivative_cwreg": [], "bold": [], "structural_t1w": [], "fieldmap": []}
        for o in objs:
            k = o["key"]; b = os.path.basename(k)
            if f"/sub-{sub.split('-')[1]}/" not in k and not k.startswith(f"ds007216/derivatives/{sub}/{ses}/") and not k.startswith(f"ds007216/{sub}/{ses}/"):
                continue
            if "/eeg/" in k and "/derivatives/" not in k and b.startswith(base) and (
                    b.endswith("_eeg.eeg") or b.endswith("_eeg.vhdr") or b.endswith("_eeg.vmrk") or
                    b.endswith("_eeg.json") or b.endswith("_channels.tsv") or b.endswith("_events.tsv") or
                    b.endswith("_events.json")):
                cats["raw_eeg"].append({"key": k, "size": o["size"], "etag": o["etag"]})
            elif k.startswith(f"ds007216/derivatives/{sub}/{ses}/eeg/") and b.startswith(base) and (
                    b.endswith("_eeg_Bergen_CWreg.set") or b.endswith("_eeg_Bergen_CWreg.fdt")):
                cats["derivative_cwreg"].append({"key": k, "size": o["size"], "etag": o["etag"]})
            elif f"/func/" in k and b.startswith(base) and (
                    b.endswith("_bold.nii.gz") or b.endswith("_bold.json") or b.endswith("_events.tsv") or
                    b.endswith("_events_corrected.tsv") or b.endswith("_events.json")):
                cats["bold"].append({"key": k, "size": o["size"], "etag": o["etag"]})
            elif f"/anat/" in k and b.startswith(f"{sub}_{ses}") and (b.endswith("_T1w.nii.gz") or b.endswith("_T1w.json")):
                cats["structural_t1w"].append({"key": k, "size": o["size"], "etag": o["etag"]})
            elif f"/fmap/" in k and b.startswith(f"{sub}_{ses}") and (
                    b.endswith("_phasediff.nii.gz") or b.endswith("_phasediff.json") or
                    b.endswith("_magnitude1.nii.gz") or b.endswith("_magnitude1.json") or
                    b.endswith("_magnitude2.nii.gz") or b.endswith("_magnitude2.json")):
                cats["fieldmap"].append({"key": k, "size": o["size"], "etag": o["etag"]})
        return cats
    sel_private = {"schema": "r9b-ds007216-selection-private-v1", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "selection_rule": "ES only; raw+BOLD+CWreg+T1w+fmap present; markers>=volumes; markers-volumes in {0,1,2}; 78/78 task marker-func timing agreement with spread<=0.15s; exclude special derivative-event sessions; prefer report-present, ses-001 (same-session T1w), lowest run number",
                   "pilot_public_to_actual_private": pilot_map, "participants_private": {}, "public_run_code_to_actual_private": {}}
    cat_totals = collections.defaultdict(lambda: [0, 0])
    for sub, x in sorted(selected.items()):
        cats = files_for(x["base"])
        for c, lst in cats.items():
            cat_totals[c][0] += len(lst); cat_totals[c][1] += sum(z["size"] for z in lst)
        total = sum(z["size"] for lst in cats.values() for z in lst)
        x["required_files"] = cats; x["required_bytes"] = total
        sel_private["participants_private"][sub] = x
        for z in cats["raw_eeg"]:
            pass
    # public run-code map (only alias map actually private)
    mp = json.loads((PRIV / "outputs/R9B_DS007216_PUBLIC_RUN_CODE_MAP_PRIVATE.json").read_text())
    for code, base in mp.items():
        sel_private["public_run_code_to_actual_private"][code] = base
    (PRIV / "selected_manifest_private.json").write_text(json.dumps(sel_private, indent=1, sort_keys=True) + "\n")
    # aggregate summaries
    all_cats_bytes = sum(v[1] for v in cat_totals.values())
    without_raw = all_cats_bytes - cat_totals["raw_eeg"][1]
    selected_nvol = [x["n_volumes"] for x in selected.values()]
    support_max = [n - 8 for n in selected_nvol]
    pub = {
        "schema": "r9b-ds007216-source-audit-public-v1",
        "stage": "ICME-R9B", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": {"name": "A multi-session simultaneous EEG-fMRI dataset with online experience sampling",
                    "openneuro_id": "ds007216", "pinned_tag": "1.2.0", "pinned_commit": "b39a218f49dc980913abcb28a841987014b07832",
                    "doi": "10.18112/openneuro.ds007216.v1.2.0", "license": "CC0", "public_access": True,
                    "github_tags_observed": {"1.0.0": "1b67e2510ff49884d7bfdca907337b637ad2c8e8",
                                            "1.1.0": "92f810cd1cadbb6f3fad0585cd98885c3fc5be93",
                                            "1.2.0": "b39a218f49dc980913abcb28a841987014b07832"},
                    "newer_release_observed": False,
                    "version_changes": {"1.1.0": "mind-blank episode corrected/original event TSVs added", "1.2.0": "rating value 10 rewritten to 9 in corrected events TSVs; original in events_og"}},
        "participant_identity_exposure_overlap": {
            "nominal_participants": 24, "sessions": 47, "all_right_handed_healthy_adults_18_35": True,
            "acm_mm_exposure": "NO_DOCUMENTED_ACM_MM_EXPOSURE (absence not proof; external eligibility unverified)",
            "foundation_model_overlap": {"F1_CBraMod": "NO_DOCUMENTED_OVERLAP", "F2_LaBraM": "NO_DOCUMENTED_OVERLAP",
                                         "M1_UBM": "UNKNOWN_INSUFFICIENT_DISCLOSURE", "M2_BrainOF": "NO_DOCUMENTED_OVERLAP"},
            "cross_project_exposure_note": "PT7-A0 metadata-only screening updated to current release; no project payload exposure; no participant-identifying information in public artifacts"},
        "inventory": {"clean_objects_excluding_appledouble": len(objs), "appledouble_objects": len(inv["objects"]) - len(objs),
                      "full_release_bytes": sum(o["size"] for o in objs), "raw_eeg_runs": 186, "bold_runs": 187,
                      "es_raw_runs": 140, "es_bold_runs": 140, "gradcpt_raw_runs": 46, "gradcpt_bold_runs": 47,
                      "apple_double_note": "199 AppleDouble metadata/resource-fork files excluded"},
        "channels_and_acquisition": {
            "raw_eeg_sampling_hz": 5000, "derivative_sampling_hz_sampled_sets": 250, "raw_channels": 36,
            "raw_layout_identical_all_files": True, "types": ["EEG (31)", "ECG (1)", "CWL (4)"], "units": "µV in channels.tsv",
            "standard19_exact_present": True, "standard19_order": STD19, "standard19_raw_indices": [0, 1, 10, 2, 16, 3, 11, 12, 4, 17, 5, 13, 14, 6, 18, 7, 15, 8, 9],
            "raw_reference_sidecar": "n/a (not specified)", "derivative_header_ref_sampled": "common",
            "derivative_header_note": "Sampled Bergen_CWreg `.set` headers: EEGLAB 2024.2.1, srate 250 Hz, 36 channels in raw order, ref='common', .fdt float32 backing, CW regression config struct; full provenance/units/reference verification delegated to frozen pilot checks",
        },
        "experience_sampling_event_semantics": {
            "func_events_files": {"main": 111, "corrected_replacement": 29, "original_og_available": 29},
            "rows_per_run": 78, "trials_per_run": 6, "items_per_trial": 13,
            "columns": ["onset", "duration", "offset", "trial", "item", "RT", "response"],
            "stimulus_marker_types_observed": ["Stimulus/S  1", "Stimulus/S167", "Stimulus/S 39"],
            "marker_pair": "item/fixation event code paired with S255 ~20-22 ms later; 78 item markers per run plus 6 fixation/start extra markers in 126 runs; 9 runs lack fixation-extra markers (all in one participant's two sessions; still defined from func events)",
            "timing_agreement_runs_pass": sum(1 for v in timing.values() if v["pass"]), "timing_agreement_runs_total": len(timing),
            "timing_anomaly_runs_excluded": 3,
            "prospective_period_definitions": {
                "probe": "union of item display intervals [onset_i, offset_i] from authoritative func/*_events.tsv (events_corrected.tsv where present)",
                "response": "for valid numeric response and 0<=RT<=duration: [onset_i+RT_i, offset_i] (post-keypress remaining item interval); response timestamp onset+RT",
                "transition": "1.5 s after each probe block end [block_end, min(block_end+1.5s, next probe start/run end)]; dataset median fixation-return marker offset from probe block end 1.5026 s across 630 metadata intervals",
                "fixation": "valid run interval outside probe, response and transition periods",
            },
        },
        "synchronization_and_terminal_markers": {
            "raw_trigger_count_relationship_ES": {"+1 extra trailing marker (use first n_vol triggers)": 125,
                                                  "aligned (markers==volumes)": 8, "two extra trailing markers (documented)": 2,
                                                  "one fewer marker (documented)": 1, "two fewer markers (undocumented, excluded)": 1,
                                                  "zero raw Tr markers special session (excluded)": 3},
            "trigger_spacing_samples_at_5000hz": 10000, "spacing_note": "137/140 ES runs uniform 2.0 s; two runs 1-sample jitter (0.2 ms); two documented +2-marker runs have all extra markers trailing after first n_vol regular triggers",
            "first_volume_alignment_evidence": "For all normal ES runs, raw item/fixation markers minus first Tr marker match func event onsets (median residual range ~-0.04..0.00 s; max dev <=0.15 s) after excluding 3 timing-mismatch runs; README explicitly states markers present are aligned with first fMRI volume",
            "terminal_marker_resolution": "Use first n_vol trigger samples for analysis (discard trailing extra markers); runs with fewer triggers than volumes excluded prospectively; no offset optimized using prediction outcomes",
            "documented_readme_exceptions_verified": True,
        },
        "anomalies_resolved_at_run_level": {
            "minus2_marker_ES_run": {"count": 1, "status": "EXCLUDED_UNRESOLVED_UNDOCUMENTED_TERMINAL_DISCREPANCY"},
            "minus32_gradcpt_run_without_raw_eeg": {"count": 1, "status": "EXCLUDED_GRADCPT_TASK_AND_NO_RAW_EEG"},
            "special_zero_raw_tr_session": {"count": 4, "status": "EXCLUDED_SESSION_SPECIAL_DERIVATIVE_EVENTS; raw trigger missing; participant retains normal other session"},
            "missing_preproc_report_sessions": {"count": 2, "affected_runs": 8, "status": "report omission; raw vmrk/events and BOLD header independently verify counts; selected ES run allowed only with independent raw+derivative verification; disclosed"},
            "task_marker_func_timing_mismatch": {"count": 3, "status": "EXCLUDED_AMBIGUOUS_EVENT_TIMING"},
            "zero_fixation_extra_markers": {"count": 9, "status": "NOT_AMBIGUOUS; period definitions use authoritative func events; disclosed"},
        },
        "structural_mri_compatibility": {
            "bold": {"shape_xyz_typical": [96, 96, 81], "voxel_mm": 2.0, "tr_s": 2.0, "volume_range": [239, 406],
                     "slice_timing_entries_81": True, "phase_encoding": "j-", "multiband": 3, "qform_sform_codes": [1, 1]},
            "t1w_available_sessions": {"ses-001": 24, "ses-002": 0, "note": "one 0.8 mm MPRAGE per participant at ses-001; selected runs are ses-001"},
            "fieldmap_available_sessions": {"phasediff": 47, "magnitude1": 47, "magnitude2": 47, "all_sessions": True},
            "fmap_bold_geometry_match": {"same_shape_96x96x81_2mm": True, "affine_max_abs_diff_max": 4.58e-5},
            "registration_compatibility": "R8/R9 direct EPI->MNI (SimpleITK), motion correction and DiFuMo-64 extraction applicable; pilots verify actual R8-style pipeline",
        },
        "selection_and_cost_estimate": {
            "selected_participants": len(selected), "selected_one_es_run_per_participant": True,
            "all_selected_ses_001": True, "selected_report_missing": sum(1 for x in selected.values() if x["report_missing"]),
            "selected_nvolumes_min_median_max": [min(selected_nvol), sorted(selected_nvol)[len(selected_nvol)//2], max(selected_nvol)],
            "metadata_support_frames_nvol_minus_8_min_median_max": [min(support_max), sorted(support_max)[len(support_max)//2], max(support_max)],
            "metadata_arithmetic_B360_N3_ge120": sum(1 for s in support_max if s >= 120),
            "metadata_arithmetic_B720_N3_ge240": sum(1 for s in support_max if s >= 240),
            "selected_file_categories": {k: {"objects": v[0], "bytes": v[1]} for k, v in cat_totals.items()},
            "selected_total_required_bytes": all_cats_bytes,
            "selected_total_without_raw_eeg_bytes": without_raw,
            "additional_payload_cap_bytes": 20_000_000_000,
            "headroom_after_full_selected_bytes": 20_000_000_000 - all_cats_bytes,
            "full_release_bytes": sum(o["size"] for o in objs),
            "private_storage_plan_note": "selected payload <20 GB cap; aligned/ROI/EEG caches kept private within 60 GB cap; no duplicate raw/BOLD download",
        },
        "provenance_and_sources": {
            "official_release": "https://openneuro.org/datasets/ds007216 (GitHub OpenNeuroDatasets/ds007216 tag 1.2.0 commit b39a218f...); S3 object inventory 3499 raw / 3300 clean objects; ETag/size verified for metadata",
            "acquisition_source": "README: Siemens Prisma 3T, 64-ch head coil, 3D MPRAGE 0.8mm, multiband EPI TR 2.0s 81 slices 2mm, B0 fieldmap dual-echo; BrainProducts BrainAmp MRPlus/ExG, BrainCap MR with 4 CWLs, Triggerbox/SyncBox, BrainVision Recorder 1.25 at 5000 Hz",
            "synchronization_source": "README: MR TR markers recorded in EEG; forced stop may append extra trailing markers; exceptions documented; all present markers aligned to first fMRI volume; raw vmrk/events and BOLD headers independently audited",
            "preprocessing_source": "Release provides derivatives/eeg_preproc_report.csv (45/47 sessions) and Bergen / Bergen_CWreg EEGLAB derivatives; no code/version/filter/units sidecar is published in release; exact Bergen/CWreg algorithm and units/reference require empirical pilot verification (header ref='common', srate 250, 36ch, float32 .fdt)",
        },
        "runtime_wall_seconds": time.time() - t0,
    }
    (HERE / "DS007216_SOURCE_AUDIT.json").write_text(json.dumps(pub, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"selected": len(selected), "selected_bytes": all_cats_bytes,
                      "selected_without_raw": without_raw, "pilot_map_private": list(pilot_map),
                      "support_range": [min(support_max), max(support_max)],
                      "rejected_categories": dict(rejected)}, indent=1, default=str))


if __name__ == "__main__":
    main()
