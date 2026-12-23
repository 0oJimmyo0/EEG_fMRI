#!/usr/bin/env python3
"""ICME-R11D Task 4 fallback: metadata-only reassessment of ds002158 main-task runs.
No signal payload is acquired; uses only public inventory metadata and small
text/JSON/TSV/header sidecars already fetched privately under metadata/ds002158.
Writes public-safe aggregate report + private detailed mirror."""
from __future__ import annotations
import collections, json, os, pathlib, re, statistics, time
HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = pathlib.Path(os.environ.get("ICME_R11D_PRIVATE_ROOT", WT.parent / "runs/icme-r11d-internal"))
META = PRIV / "metadata/ds002158"
REL = META / "release_metadata"

def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

def main():
    inv = json.loads((META / "ds002158_inventory.json").read_text())
    tags = json.loads((META / "openneuro_tags.json").read_text())
    commit_info = json.loads((META / "openneuro_commit.json").read_text())
    desc = json.loads((REL / "dataset_description.json").read_text())
    tags_sorted = sorted(((t["name"], t["commit"]["sha"]) for t in tags),
                         key=lambda x: tuple(int(y) for y in x[0].split(".")))
    latest_tag, latest_sha = tags_sorted[-1]
    in_release = list(REL.rglob("*"))
    signal_ext = {".eeg", ".nii", ".gz", ".fdt", ".set", ".dat", ".mat", ".fif", ".edf"}
    signal_files_private = [str(p.relative_to(REL)) for p in in_release if p.is_file() and p.suffix.lower() in signal_ext]
    metadata_files = [p for p in in_release if p.is_file()]
    # participants
    parts_rows = [l for l in (REL / "participants.tsv").read_text().splitlines()[1:] if l.strip()]
    subs = sorted({x["key"].split("/")[1] for x in inv if x["key"].startswith("ds002158/sub-")})
    # raw VHDR parse for labels/format
    def parse_vhdr(p):
        t = p.read_text(errors="ignore")
        def g(k):
            m = re.search(k + r"=([^\r\n]+)", t)
            return m.group(1).strip() if m else None
        labels = []; refs = []; sec = None
        for l in t.splitlines():
            st = l.strip()
            if st.startswith("[") and st.endswith("]"):
                sec = st; continue
            if sec == "[Channel Infos]" and l.startswith("Ch") and "=" in l:
                q = l.split("=", 1)[1].split(",")
                labels.append(q[0].strip()); refs.append(q[1].strip() if len(q) > 1 else "")
        return {"nch": g("NumberOfChannels"), "samp": g("SamplingInterval"), "binary": g("BinaryFormat"),
                "dataformat": g("DataFormat"), "labels": labels, "refs": refs}
    vhs = sorted(REL.rglob("*_task-main_*_eeg.vhdr"))
    vh_rec = [parse_vhdr(p) for p in vhs]
    std19 = ["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
    stdidx = [0,1,10,2,16,3,11,12,4,17,5,13,14,6,18,7,15,8,9]
    labels0 = vh_rec[0]["labels"]
    raw_checks = {
        "vhdr_count": len(vhs),
        "all_64ch": bool(all(r["nch"] == "64" for r in vh_rec)),
        "all_5000hz_sampling_interval_200us": bool(all(r["samp"] == "200" for r in vh_rec)),
        "all_INT16_BINARY": bool(all(r["binary"] == "INT_16" and r["dataformat"] == "BINARY" for r in vh_rec)),
        "all_same_64_labels": bool(all(r["labels"] == labels0 for r in vh_rec)),
        "standard19_exact_indices": bool([labels0.index(x) for x in std19] == stdidx),
        "ecg_index_31": bool(labels0.index("ECG") == 31),
        "all_channel_reference_fields_blank": bool(all(all(x == "" for x in r["refs"]) for r in vh_rec)),
    }
    # per-subject run pairing from inventory (raw only)
    per = []
    for sub in subs:
        ks = [x["key"] for x in inv if x["key"].startswith(f"ds002158/{sub}/") and "/derivatives/" not in x["key"]]
        def runs(suffix_regex):
            out = set()
            for k in ks:
                m = re.search(suffix_regex, k)
                if m:
                    out.add(m.group(1))
            return sorted(out)
        er = runs(r"_task-main_run-([0-9]+)_eeg\.eeg$")
        br = runs(r"_task-main_run-([0-9]+)_bold\.nii\.gz$")
        ev = runs(r"_task-main_run-([0-9]+)_events\.tsv$")
        per.append({"participant_id": sub, "eeg_runs": len(er), "bold_runs": len(br), "raw_events_runs": len(ev),
                    "eeg_only_run_labels": sorted(set(er) - set(br)), "bold_only_run_labels": sorted(set(br) - set(er)),
                    "paired_run_labels_n": len(set(er) & set(br))})
    # raw BOLD JSON metadata
    bjs = sorted(REL.rglob("*_task-main_run-*_bold.json"))
    def uses_inventory(pattern):
        return [x for x in inv if pattern(x["key"])]
    trs = collections.Counter(); stlens = collections.Counter(); mbs = collections.Counter(); thicks = collections.Counter()
    for p in bjs:
        d = json.loads(p.read_text())
        trs[d.get("RepetitionTime")] += 1
        st = d.get("SliceTiming", [])
        stlens[len(st)] += 1
        mbs[d.get("MultibandAccelerationFactor")] += 1
        thicks[d.get("SliceThickness")] += 1
    # event TSV statistics (raw task events only; avoid fmriprep duplicates)
    raw_event_files = sorted(REL.rglob("*_task-main_run-*_events.tsv"))
    raw_event_files = [p for p in raw_event_files if "/derivatives/" not in str(p)]
    event_cols = collections.Counter(); event_types = collections.Counter(); nrows = []
    for p in raw_event_files:
        lines = p.read_text().splitlines()
        if not lines: continue
        event_cols[tuple(lines[0].split("\t"))] += 1
        n = 0
        for l in lines[1:]:
            if not l.strip(): continue
            n += 1; parts = l.split("\t")
            if len(parts) > 2: event_types[parts[2]] += 1
        nrows.append(n)
    raw_eeg_bytes = sum(x["size"] for x in inv if "/eeg/" in x["key"] and "/derivatives/" not in x["key"] and x["key"].endswith("_eeg.eeg"))
    raw_bold_bytes = sum(x["size"] for x in inv if "/func/" in x["key"] and "/derivatives/" not in x["key"] and x["key"].endswith("_bold.nii.gz"))
    t1w_keys = [x["key"] for x in inv if "T1w" in x["key"]]
    t1w_nifti = [k for k in t1w_keys if k.endswith((".nii", ".nii.gz"))]
    t1w_json = [k for k in t1w_keys if k.endswith(".json")]
    eegprep = [x for x in inv if "/derivatives/eegprep/" in x["key"]]
    fmriprep = [x for x in inv if "/derivatives/fmriprep/" in x["key"]]
    top_task_eeg_sidecars = [x["key"] for x in inv if x["key"].endswith(("task-main_eeg.json", "task-main_channels.tsv"))]
    fmap = [x for x in inv if "/fmap/" in x["key"] and "/derivatives/" not in x["key"]]
    public = {
        "schema": "icme-r11d-task4-fallback-ds002158-metadata-reassessment-v1",
        "stage": "ICME-R11D Task 4 fallback (after XP2 pilot/stop)",
        "created_utc": utc(),
        "scope_guards": {
            "metadata_only": True, "no_signal_payload_acquired": True,
            "no_author_contact_or_restricted_access": True,
            "no_fitting_prediction_outcome_or_feature_extraction": True,
            "public_safe_aggregate_only": True,
        },
        "source_revision": {
            "openneuro_id": "ds002158",
            "latest_tag": latest_tag, "snapshot_commit": latest_sha,
            "commit_matches_latest_tag": bool(commit_info.get("sha") == latest_sha),
            "embedded_dataset_doi": desc.get("DatasetDOI"),
            "license": desc.get("License"), "bids_version": desc.get("BIDSVersion"),
            "dataset_name": desc.get("Name"),
            "tags_observed": [t[0] for t in tags_sorted],
        },
        "private_metadata_download_audit": {
            "inventory_files": len(inv), "inventory_bytes": sum(int(x["size"]) for x in inv),
            "metadata_files_fetched": len(metadata_files),
            "metadata_bytes_fetched": sum(p.stat().st_size for p in metadata_files),
            "signal_extension_files_present_in_private_metadata": len(signal_files_private),
            "allowed_metadata_suffixes": [".vhdr", ".vmrk", ".json", ".tsv", ".md/txt/README-like"],
        },
        "participants_and_runs": {
            "nominal_participants_participants_tsv": len(parts_rows),
            "subject_directories": len(subs),
            "subjects_with_raw_main_eeg": sum(1 for r in per if r["eeg_runs"] > 0),
            "subjects_with_raw_main_bold": sum(1 for r in per if r["bold_runs"] > 0),
            "raw_main_eeg_runs": sum(r["eeg_runs"] for r in per),
            "raw_main_bold_runs": sum(r["bold_runs"] for r in per),
            "raw_main_events_runs": sum(r["raw_events_runs"] for r in per),
            "paired_run_labels_exact_sum": sum(r["paired_run_labels_n"] for r in per),
            "subjects_with_run_count_or_label_mismatch": sum(1 for r in per if r["eeg_only_run_labels"] or r["bold_only_run_labels"]),
            "mismatch_summary": [
                {"eeg_only_run_labels": r["eeg_only_run_labels"], "bold_only_run_labels": r["bold_only_run_labels"]}
                for r in per if r["eeg_only_run_labels"] or r["bold_only_run_labels"]],
            "runs_per_subject_eeg_min_median_max": [min(r["eeg_runs"] for r in per), statistics.median([r["eeg_runs"] for r in per]), max(r["eeg_runs"] for r in per)],
            "runs_per_subject_bold_min_median_max": [min(r["bold_runs"] for r in per), statistics.median([r["bold_runs"] for r in per]), max(r["bold_runs"] for r in per)],
            "rest_bold_runs": sum(1 for x in inv if "_task-rest_" in x["key"] and x["key"].endswith("_bold.nii.gz")),
            "rest_raw_eeg_runs": sum(1 for x in inv if "_task-rest_" in x["key"] and x["key"].endswith(("_eeg.eeg", "_eeg.vhdr"))),
        },
        "raw_eeg_metadata": {
            **raw_checks,
            "raw_eeg_total_bytes": raw_eeg_bytes,
            "ecg_channel_index": 31,
            "reference_resolution": "all raw VHDR channel reference fields are blank; no task-main_eeg.json or channels.tsv BIDS sidecar in release; reference electrode not documented in README/header metadata",
            "task_structure": "main task is event-related speeded perceptual-discrimination/confidence task (active/observed decisions, variable response-locked confidence probes), not a block design; rest has BOLD only with zero rest EEG",
        },
        "raw_bold_metadata": {
            "raw_main_bold_nii_gz_runs": len(uses_inventory(lambda k: "/func/" in k and "/derivatives/" not in k and "_task-main_" in k and k.endswith("_bold.nii.gz"))),
            "raw_main_bold_total_bytes": raw_bold_bytes,
            "TR_values": sorted(trs.keys()),
            "TR_counts": {str(k): v for k, v in trs.items()},
            "SliceTiming_entries_counts": {str(k): v for k, v in stlens.items()},
            "multiband_factor_counts": {str(k): v for k, v in mbs.items()},
            "slice_thickness_counts": {str(k): v for k, v in thicks.items()},
            "fieldmap_files_raw": len(fmap),
            "fieldmap_note": "fieldmaps present; raw main BOLD and fieldmaps are signal payload not acquired in this metadata-only fallback",
        },
        "anatomical_and_derivative_metadata": {
            "T1w_json_sidecars": len(t1w_json),
            "T1w_nifti_images": len(t1w_nifti),
            "T1w_conflict": "README says anatomical scans are included, but inventory contains 19 T1w JSON sidecars and 0 T1w NIfTI images",
            "top_level_task_main_eeg_json_or_channels_tsv": len(top_task_eeg_sidecars),
            "eegprep_files": len(eegprep),
            "eegprep_file_types": {"fdt": sum(1 for x in eegprep if x["key"].endswith(".fdt")), "set": sum(1 for x in eegprep if x["key"].endswith(".set"))},
            "eegprep_subjects": len({x["key"].split("/")[3] for x in eegprep}),
            "eegprep_official_preprocessing": "README: sliding-window MR-gradient template subtraction, TP10 BCG correction, Butterworth 4th-order zero-phase 1-10 Hz bandpass, response-locked epoching [-0.2,0.6] s, common-average reference, ICA cleaning; not continuous 200-Hz corrected EEG and not suitable for 16-s source histories or trigger-anchored trial/history reconstruction",
            "fmriprep_files": len(fmriprep),
            "fmriprep_file_types": dict(collections.Counter(pathlib.Path(x["key"]).suffix for x in fmriprep)),
        },
        "main_task_event_metadata": {
            "raw_event_tsv_files": len(raw_event_files),
            "event_header_variants": len(event_cols),
            "event_columns": list(list(event_cols.keys())[0]) if event_cols else [],
            "rows_per_run_min_median_max": [min(nrows), statistics.median(nrows), max(nrows)] if nrows else None,
            "trial_type_counts": dict(event_types.most_common()),
            "interpretation": "event-related active/observed decisions with response time, dots difference, stim side, choice accuracy, confidence and confidence-rating time; no MIpre-like fixed 20-s rest/task block structure; variable event timing.",
        },
        "fallback_assessment": {
            "nominal_count": 20,
            "metadata_only_status": "NOT_QUALIFIED_FOR_R11D_EXTENSION_METADATA_ONLY_BLOCKERS",
            "blockers": [
                "no simultaneous rest EEG (rest has BOLD only, zero rest EEG)",
                "official eegprep derivatives are 1-10 Hz filtered, response-locked epoched, common-average/ICA processed; no official continuous trigger-resolved corrected EEG suitable for 16-s histories/standard artifact gates",
                "raw main EEG exists (119 runs, 64 ch, 5000 Hz, standard-19 indices exact, ECG index 31) but requires new raw preprocessing/artifact/BCG/trigger QC and signal payload; fallback prohibits signal acquisition without separate authorization",
                "raw EEG/BOLD run pairing has 2 mismatches (one extra/mislabeled raw EEG run-00, one missing main BOLD run-006): 117 exact run labels paired; cannot silently normalize participant-level pairing",
                "T1w NIfTI images absent (only 19 T1w JSON sidecars; README-inventory conflict) -> spatial anatomical registration pipeline unavailable as released",
                "no task-main_eeg.json or channels.tsv BIDS sidecars; raw VHDR reference fields blank; reference electrode undocumented",
                "main task is event-related speeded discrimination/confidence with ~48 variable-trial events/run and no fixed block design; not MIpre block task",
                f"total release {sum(int(x['size']) for x in inv):,} B; raw main BOLD alone {raw_bold_bytes:,} B; raw main EEG {raw_eeg_bytes:,} B; selective fallback signal acquisition not authorized",
            ],
            "decision": "DS002158_METADATA_ONLY_REASSESSMENT_NOT_QUALIFIED_NO_SIGNAL_PAYLOAD_AUTHORIZED",
            "required_for_future": "separate explicit authorization and protocol freeze; resolve T1w absence, reference/montage metadata, eegprep continuous derivative gap, raw EEG-BOLD pairing, and artifact/BCG preprocessing before any payload gate",
            "fallback_signal_acquisition": False,
        },
        "stop": "Explicit STOP after ICME-R11D; no R12 experiments or further dataset searches; no ds002158 signal payload acquisition without separate explicit authorization.",
    }
    pub_path = HERE / "R11D_TASK4_FALLBACK_DS002158_METADATA_REASSESSMENT.json"
    pub_path.write_text(json.dumps(public, indent=2, sort_keys=True, default=str) + "\n")
    priv = dict(public); priv["participants_detail"] = per; priv["private_metadata_root_name"] = "private R11D metadata/ds002158 (not committed)"
    (META / "R11D_TASK4_FALLBACK_DS002158_METADATA_REASSESSMENT_PRIVATE.json").write_text(json.dumps(priv, indent=2, sort_keys=True, default=str) + "\n")
    md = f"""# ICME-R11D Task 4 Fallback — ds002158 Main-Task Metadata-Only Reassessment

**Status:** `{public['fallback_assessment']['decision']}`  
**Scope:** metadata-only reassessment requested after XP2 failed pilots; **no signal payload acquired**, no author contact/restricted access, no fitting/outcome inspection. Explicit STOP after R11D; no ds002158 signal payload without separate explicit authorization.

## Source pin
- OpenNeuro `ds002158`, latest tag **{latest_tag}**, snapshot commit `{latest_sha}`, embedded DOI `{desc.get('DatasetDOI')}`, **{desc.get('License')}**, BIDS `{desc.get('BIDSVersion')}`.
- Release inventory: **{len(inv)} files**, **{sum(int(x['size']) for x in inv):,} B** total (not acquired; metadata only).
- Private metadata audit fetched only {len(metadata_files)} small metadata/header/sidecar files ({sum(p.stat().st_size for p in metadata_files):,} B); signal-extension files present in private metadata: **{len(signal_files_private)}**.

## Participants and main-task runs
- **{len(parts_rows)} nominal participants**; **{len(subs)} subject directories**.
- Raw main EEG runs: **{public['participants_and_runs']['raw_main_eeg_runs']}** across {public['participants_and_runs']['subjects_with_raw_main_eeg']} subjects; raw main BOLD runs: **{public['participants_and_runs']['raw_main_bold_runs']}** across {public['participants_and_runs']['subjects_with_raw_main_bold']} subjects; raw main events runs: **{public['participants_and_runs']['raw_main_events_runs']}**.
- Exact run-label pairing: **{public['participants_and_runs']['paired_run_labels_exact_sum']}** paired; **{public['participants_and_runs']['subjects_with_run_count_or_label_mismatch']} subjects** have mismatches (one extra/mislabeled raw EEG `run-00` with no matching BOLD `run-00`; one missing main BOLD `run-006` for an existing raw EEG `run-006`). No silent normalization.
- Rest: {public['participants_and_runs']['rest_bold_runs']} rest BOLD runs; **{public['participants_and_runs']['rest_raw_eeg_runs']} rest raw EEG files** (no simultaneous rest EEG).

## Modality metadata
- Raw main EEG headers: 119 × 64 channels, 5000 Hz (`SamplingInterval=200 µs`), `INT_16` binary, same 64 labels, exact standard-19 indices `[0,1,10,2,16,3,11,12,4,17,5,13,14,6,18,7,15,8,9]`, ECG index 31, **all reference fields blank**; no `task-main_eeg.json` or `channels.tsv` BIDS sidecars; reference electrode undocumented. Raw main EEG total ~{raw_eeg_bytes:,} B (not acquired).
- Raw main BOLD: 118 `.nii.gz` runs; subject JSON all TR **1.28 s**, SliceTiming entries **64** (16 unique phases with multiband factor 4), slice thickness 2 mm; raw main BOLD total ~{raw_bold_bytes:,} B (not acquired). Fieldmap files: {len(fmap)} (not acquired).
- **T1w images absent:** {len(t1w_json)} T1w JSON sidecars but **{len(t1w_nifti)} T1w NIfTI images**; README claims anatomical scans included — metadata/inventory conflict.
- Official `eegprep` derivatives: 20 subjects × (`.fdt` + `.set`) only; README preprocessing is 1–10 Hz zero-phase bandpass, response-locked `[-0.2,0.6] s` epoching, common-average, ICA cleaning — **not continuous trigger-resolved corrected EEG** and unsuitable for 16-s histories/standard artifact gates. `fmriprep` derivatives present ({len(fmriprep)} files) but do not solve EEG/continuous-history/T1w/reference blockers.

## Main task events
- {len(raw_event_files)} raw event TSVs; event columns: `{', '.join(public['main_task_event_metadata']['event_columns'])}`.
- Rows per run min/median/max: **{public['main_task_event_metadata']['rows_per_run_min_median_max']}**; trial types: `act`, `obs`, `act-bad`, `obs-bad` with confidence/response variables — event-related speeded discrimination/confidence task, not a fixed 20-s rest/task block design.

## Fallback conclusion and blockers
`{public['fallback_assessment']['decision']}`. Blockers: no simultaneous rest EEG; incompatible epoched/filtered/ICA eegprep derivatives; raw main EEG needs new preprocessing/artifact/BCG/trigger QC and signal payload; 2 raw EEG–BOLD run pairing conflicts (117 exact paired labels); T1w NIfTI absent; reference/montage sidecars missing; event-related variable task not block MIpre; release ~460 GB. No fallback signal payload acquired; any future ds002158 payload gate requires separate explicit authorization and protocol resolution of these blockers.
"""
    (HERE / "R11D_TASK4_FALLBACK_DS002158_METADATA_REASSESSMENT.md").write_text(md)
    print(json.dumps({"status": public["fallback_assessment"]["decision"],
                      "inventory_files": len(inv), "inventory_bytes": sum(int(x["size"]) for x in inv),
                      "raw_eeg_runs": public["participants_and_runs"]["raw_main_eeg_runs"],
                      "raw_bold_runs": public["participants_and_runs"]["raw_main_bold_runs"],
                      "paired_exact": public["participants_and_runs"]["paired_run_labels_exact_sum"],
                      "T1w_nifti": len(t1w_nifti), "metadata_bytes": public["private_metadata_download_audit"]["metadata_bytes_fetched"],
                      "private_signal_files": len(signal_files_private)}, indent=2))

if __name__ == "__main__":
    main()
