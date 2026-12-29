"""ICME-R7 Task 1: freeze source manifest, acquisition allowlist and technical spec before payload access."""
from __future__ import annotations
import hashlib, json, os, pathlib, time

HERE = pathlib.Path(__file__).resolve().parent
PRIV = pathlib.Path(os.environ["ICME_R7_PRIVATE_ROOT"])
META = PRIV / "metadata"

def sha(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()

def load(p):
    return json.loads(pathlib.Path(p).read_text(encoding="utf-8"))

def main():
    tree = load(META / "github_tree_master.json")
    annex = load(META / "annex_pointers.json")
    assert annex["source_commit"] == "f71dbc400bbbfb803e5330ec8673ef77e5909fb7"
    blobs = {x["path"]: x for x in tree["tree"] if x["type"] == "blob"}
    subs = sorted({p.split("/")[0] for p in blobs if p.startswith("sub-")})
    assert subs == [f"sub-{i:02d}" for i in range(1, 25)], subs
    # Every subject must have both sessions and all 9 expected files.
    per_sub = {}
    for s in subs:
        paths = sorted(p for p in blobs if p.startswith(s + "/"))
        expected = [
            f"{s}/EEG/EEG_data_{s}_run-01.mat", f"{s}/EEG/EEG_data_{s}_run-02.mat",
            f"{s}/EEG/EEG_events_{s}_run-01.mat", f"{s}/EEG/EEG_events_{s}_run-02.mat",
            f"{s}/anat/{s}_T1map.nii.gz",
            f"{s}/func/{s}_task-main_run-01_bold.nii.gz", f"{s}/func/{s}_task-main_run-01_events.tsv",
            f"{s}/func/{s}_task-main_run-02_bold.nii.gz", f"{s}/func/{s}_task-main_run-02_events.tsv",
        ]
        if len(paths) == 9:
            assert paths == expected, (s, paths)
        per_sub[s] = len(paths)
    # Document any release naming irregularity generically (no subject identifiers in public output).
    irregular = {}
    for s in subs:
        paths_s = sorted(p for p in blobs if p.startswith(s + "/"))
        if len(paths_s) != 9:
            irregular[s] = len(paths_s)
    assert list(irregular.values()) == [10], irregular
    # Deterministic metadata-only selection: lexicographically first 3 complete subjects.
    selected_actual = subs[:3]
    alias_map = {s: f"pilot_{chr(65 + i)}" for i, s in enumerate(selected_actual)}
    (PRIV / "pilot_map_private.json").write_text(json.dumps({v: k for k, v in alias_map.items()}, indent=2) + "\n")
    selected = [alias_map[s] for s in selected_actual]
    allow = []
    for s in selected_actual:
        a = alias_map[s]
        for p in sorted(x for x in blobs if x.startswith(s + "/")):
            pr = p.replace(s, a)
            e = {"dataset": "ds002739", "path": pr,
                 "s3_url_pattern": "https://s3.amazonaws.com/openneuro.org/ds002739/{private_subject_label}/<relative path with same run/suffix>",
                 "private_alias_resolution_required": True}
            if p in annex["annex_pointers"]:
                a = annex["annex_pointers"][p]
                e.update(size_bytes=a["size"], md5=a["md5"], checksum_kind="annex_md5")
            else:
                e.update(size_bytes=blobs[p]["size"], git_blob_sha1=blobs[p]["sha"], checksum_kind="git_blob_sha1")
            if "/EEG/EEG_data_" in p:
                e.update(acquisition_mode="bounded_http_ranges_only_not_full_file",
                         rationale="Full six-file EEG payload ~4.74 GB exceeds 2 GB pilot cap; bounded ranges support header/structure/QC only.")
            elif p.endswith("_events.tsv") or p.endswith("_events.mat"):
                e.update(acquisition_mode="full")
            elif "_bold.nii.gz" in p:
                e.update(acquisition_mode="full")
            else:
                e.update(acquisition_mode="metadata_only_no_payload")
            allow.append(e)
    # electrode metadata requested for acquisition (allowlisted)
    elp = annex["annex_pointers"]["additional_files/electrode_info.elp"]
    allow.append({"dataset": "ds002739", "path": "additional_files/electrode_info.elp",
                  "s3_url_pattern": "https://s3.amazonaws.com/openneuro.org/ds002739/additional_files/electrode_info.elp",
                  "size_bytes": elp["size"], "md5": elp["md5"], "checksum_kind": "annex_md5",
                  "acquisition_mode": "full"})
    metadata_files = {}
    for name in ["README", "CHANGES", "dataset_description.json", "task-main_bold.json", ".bidsignore", "github_tree_master.json", "annex_pointers.json"]:
        metadata_files[name] = {"sha256": sha(META / name), "size_bytes": (META / name).stat().st_size, "public_source": name not in ("github_tree_master.json", "annex_pointers.json")}
    source_manifest = {
        "schema": "icme-r7-source-manifest-v1",
        "dataset_id": "ds002739",
        "name": "Simultaneous EEG-fMRI - Confidence in perceptual decisions",
        "providers": {
            "openneuro_dataset": "https://openneuro.org/datasets/ds002739/versions/1.0.0",
            "openneuro_snapshot_tag": "1.0.0",
            "openneuro_snapshot_created_utc": "2020-05-05T21:47:33.000Z",
            "github_release_snapshot": "https://github.com/OpenNeuroDatasets/ds002739",
            "github_master_commit": "f71dbc400bbbfb803e5330ec8673ef77e5909fb7",
            "github_tag_1_0_0_commit": "f71dbc400bbbfb803e5330ec8673ef77e5909fb7",
            "doi": "10.18112/openneuro.ds002739.v1.0.0",
            "arxiv_record": "https://arxiv.org/abs/2612.10634",
            "s3_bucket_root": "https://s3.amazonaws.com/openneuro.org/ds002739/",
        },
        "license": "CC0",
        "authors": ["Sabina Gherman", "Marios G. Philiastides"],
        "source_hashes": metadata_files,
        "release_inventory": {
            "n_subjects": 24, "participants_nominal": 24, "runs_per_subject": 2,
            "n_bold_runs": 48, "n_eeg_data_files": 48, "n_eeg_event_files": 48,
            "n_anat_t1map_files": 24, "n_bold_event_tsv_files": 48,
            "files_per_subject": 9,
            "naming_irregularity": "One released subject has two run-specific T1map files instead of one T1map; other 23 subjects have 9 files, irregular subject has 10. Public artifacts do not include subject identifiers.",
            "all_subjects_expected_9_files": False,
            "root_files": sorted(p for p in blobs if "/" not in p),
            "additional_files": ["additional_files/electrode_info.elp"],
            "n_tree_blobs": len(blobs),
            "n_annex_pointer_records": len(annex["annex_pointers"]),
            "note": "OpenNeuro release tree/annex pointers define 24 subjects x 2 sessions; events TSV files are git blobs while large .mat/.nii.gz files are annex pointers.",
        },
        "documented_protocol_facts": {
            "eeg": "Preprocessed MATLAB .mat: EEGdata [valid_electrodes x samples], fs=1000 Hz after preprocessing, excludedchannels indices; gradient template subtraction over 80-volume windows, 12 ms median filter, 0.5-40 Hz bandpass, 1000 Hz downsample, eye-movement PCA and conservative BCG PCA (~1.8 components average), prestimulus 100 ms baseline correction. No raw EEG.",
            "eeg_events": "dotdirection, choice, accuracy, RT (ms), confidence, tstim, tresp, tconf, totaltrials=160, excludedtrials.",
            "fmri": "Preprocessed BOLD NIfTI and events TSV. README: first 10 pre-task and 13 post-task-block volumes discarded, remaining 771 volumes used per run. task-main_bold.json TR=2 s, EchoTime=0.03, FlipAngle=80. FSL FEAT: slice-timing correction, >100 s high-pass, 8 mm FWHM smoothing, MCFLIRT motion correction; BET; EPI->high-res linear boundary-based registration then nonlinear MNI registration at 10 mm warp resolution; registration visually checked per subject. Motion parameters in events TSV.",
            "changes_timing": "CHANGES 2.0.0 (2019-01-08): major correction replaced BOLD files with preprocessed versions; earlier versions were temporally misaligned with fMRI events due to extra initial volumes otherwise discarded; resolved in current 1.0.0 snapshot (2020-05-05). CHANGES 1.0.1: fMRI event files fixed missing first row and add estimated head motion parameters.",
            "release_identity": "OpenNeuro ds002739 version 1.0.0 (2020-05-05), re-upload of prior ds001512 for privacy; GitHub release tree commit f71dbc400bbbfb803e5330ec8673ef77e5909fb7 == tag 1.0.0 == master.",
            "bidsignore": ["/sub-*/EEG/**", "/additional_files/**"],
        },
        "selected_technical_pilots": selected,
        "selection_rule": "Sort the 24 metadata-complete subjects lexicographically; select the first three, represented publicly as pilot_A/B/C. Actual labels are retained only in the private alias map outside Git. Metadata inventory only; no payload inspected before freeze.",
        "public_private_alias_policy": "Public artifacts use pilot_A/B/C aliases; private alias map and raw payload remain outside Git.",
        "technical_pilot_status": "PERMANENTLY_EXCLUDED_FROM_UNTOUCHED_EVALUATION",
        "acquisition_allowlist": allow,
        "payload_and_resource_plan": {
            "ds002739_pilot_payload_cap_bytes": 2000000000,
            "protocol_payload_budget_bytes": 1900000000,
            "full_files_planned_bytes": sum(e["size_bytes"] for e in allow if e["acquisition_mode"] == "full"),
            "bounded_eeg_range_budget_bytes": 850000000,
            "max_stageB_total_bytes": 1900000000,
            "note": "Full selected 3-subject payload (~5.75 GB) exceeds the 2 GB cap. Full BOLD/events/electrode files are acquired; EEG_data files are acquired only as bounded HTTP ranges with recorded offsets/hashes, and never as full copies. Cap is enforced before each request.",
        },
    }
    (HERE / "SOURCE_MANIFEST.json").write_text(json.dumps(source_manifest, indent=2, sort_keys=True) + "\n")
    spec = {
        "schema": "icme-r7-frozen-technical-spec-v1",
        "stage": "ICME-R7",
        "target": "IEEE ICME 2027 three-dataset technical expansion; STOP after R7 technical qualification/recovery assessment",
        "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "starting_head": "544d0742aa86a2171c9ce3636b3491ae1b8b6845",
        "source_manifest_sha256": sha(HERE / "SOURCE_MANIFEST.json"),
        "datasets": {
            "ds002739": {
                "role": "task-based transportability candidate; technical pilots permanently excluded from untouched evaluation",
                "version": "1.0.0", "commit": "f71dbc400bbbfb803e5330ec8673ef77e5909fb7", "license": "CC0",
                "selected_subjects": selected,
                "selection_rule": "lexicographically first three metadata-complete subjects",
                "exposure": "NO_DOCUMENTED_ACM_MM_EXPOSURE at metadata stage; eligibility unverified; absence is not guarantee",
                "acquisition": {"mode": "full BOLD/events/electrode; bounded ranges only for EEG_data", "payload_cap_bytes": 2000000000, "protocol_payload_budget_bytes": 1900000000},
                "alignment_protocol": {
                    "eeg_native_fs_hz": 1000, "eeg_resample_target_hz": 200,
                    "resample_antialias": "deterministic anti-aliased polyphase/FIR decimation (5:1), preserve event timestamps in seconds",
                    "clock_mapping_estimation": "Fit clock offset/slope using EEG event timestamps vs BOLD event onsets for declared event correspondences (stimulus onsets as primary); no EEG-BOLD prediction performance used.",
                    "clock_validation": "Held-out event types or held-out contiguous subsets; report offset, drift/slope, residual distribution, unmatched/missing events, volume-index convention.",
                    "matlab_indexing": "MATLAB 1-based event/sample columns converted explicitly by subtracting 1 only when converting to 0-based samples; preserve original values in audit.",
                    "window_rule": "Historical 16-s EEG windows (3200 samples at 200 Hz; inclusive 3201 centering rule documented), four ordered bins; windows valid only when fully supported by contiguous acquisition/events.",
                    "support_rule": "Support counts are contiguous covered frames from trigger/event-aligned segment(s) only; disconnected segments are never concatenated silently. Report B360/B720/B1440 x N3/N6/N9 per session for both readout arithmetic and contiguous availability.",
                },
                "qc_criteria": {
                    "eeg_hard_gates": ["native fs parsed == 1000 Hz or documented otherwise", "finite sample inspection chunks", "excludedchannels semantics parsed", "exact 19-channel availability after per-subject excluded-channel handling with physically justified mapping; no silent aliasing", "continuous support computed without silent concatenation", "event clock mapping estimated from events only and validated held-out"],
                    "bold_hard_gates": ["header loads", "volume count finite and documented vs 771 retained", "TR == 2.0 s or documented", "affine/orientation parseable", "MNI/atlas-space status evidenced rather than assumed from text; registration outcome checked only if supported", "DiFuMo-64 extraction finite and geometry verified if timing/spatial gates pass"],
                    "classification_vocabulary": ["TECHNICALLY_QUALIFIED", "PARTIALLY_QUALIFIED", "BLOCKED"],
                },
                "stop_rules": ["Do not infer temporal alignment from predictive performance.", "Preserve unresolved ambiguity as blocked.", "No association/model fitting/scoring on ds002739 in R7.", "No raw re-preprocessing of already processed BOLD without source justification."],
            },
            "ds005795": {
                "role": "MULTI-CLARID resting-state reduced-budget replication candidate; reuse existing R2A three technical pilots only",
                "r2a_status_preserved": True,
                "recovery_questions": ["dummy-volume timing", "prospective common-average reference defensibility given distributed reference/channel info", "author-preprocessed EEG documented independent processing track with residual QC", "public preprocessed BOLD derivatives", "lightweight established fMRI pipeline using existing local tools/assets"],
                "constraints": ["No new participants", "No new fMRI container installs or shared environment changes", "No MULTI-CLARID BOLD processing in R7", "No FreeSurfer requirement unless scientifically necessary"],
            },
            "NeuroBOLT": {"role": "existing verified primary cohort; preserved", "new_experiments_authorized": False},
        },
        "common_readiness_targets": {"min_eligible_participants_target": 20, "min_untouched_eval_participants_target": 10,
            "budgets_frames": {"B360": 120, "B720": 240, "B1440": 480}, "allocations": {"N3": 3, "N6": 6, "N9": 9},
            "representations": ["C1_bandpower", "C2_bandpower_covariance", "covariance_only", "CBraMod_frozen", "LaBraM_frozen"],
            "targets": "DiFuMo-64", "participant_disjoint": True,
            "attrition_note": "Exposed technical pilots remain excluded permanently from untouched evaluation; passing pilots do not establish cohort eligibility."},
        "resource_caps": {"cpu_cores": 12, "ram_gb": 32, "cpu_hours_cumulative": 24, "gpu": 0, "ds002739_payload_bytes": 2000000000, "public_metadata_bytes": 500000000, "incremental_private_storage_bytes": 8000000000},
        "verification_and_governance": {"synthetic_tests_before_payload": True, "independent_recompute_required": True, "commit_public_safe_only": True,
            "required_deliverables": ["FROZEN_TECHNICAL_SPEC.json", "SOURCE_MANIFEST.json", "DS002739_ACQUISITION_RECEIPT.json", "DS002739_TECHNICAL_QC.csv", "EVENT_ALIGNMENT_AUDIT.md", "ROI_EXTRACTION_AUDIT.md", "MULTICLARID_RECOVERY.md", "THREE_DATASET_COMPATIBILITY.csv", "RESOURCE_ESTIMATES.md", "TASK_PROGRESS.json"]},
    }
    (HERE / "FROZEN_TECHNICAL_SPEC.json").write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")
    prog = {"schema": "icme-r7-task-progress-v1", "stage": "ICME-R7", "status": "FROZEN_PENDING_PAYLOAD",
            "starting_head": "544d0742aa86a2171c9ce3636b3491ae1b8b6845", "tasks": {
                "Task0_freeze": {"status": "complete_pending_payload_tests", "artifacts": ["SOURCE_MANIFEST.json", "FROZEN_TECHNICAL_SPEC.json"]},
                "Task1_synthetic_tests": {"status": "pending"},
                "Task2_ds002739_acquisition_qualification": {"status": "pending"},
                "Task3_ds002739_roi_extraction": {"status": "pending"},
                "Task4_multiclarid_recovery": {"status": "pending"},
                "Task5_compatibility": {"status": "pending"},
                "Task6_verify_deliverables": {"status": "pending"}},
            "failed_attempts": 0}
    (HERE / "TASK_PROGRESS.json").write_text(json.dumps(prog, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"freeze": "R7_TASK0_FREEZE_COMPLETE", "selected": selected, "allowlist_files": len(allow),
        "source_manifest_sha256": spec["source_manifest_sha256"], "spec_sha256": sha(HERE / "FROZEN_TECHNICAL_SPEC.json"),
        "full_files_planned_bytes": source_manifest["payload_and_resource_plan"]["full_files_planned_bytes"]}))

if __name__ == "__main__":
    main()
