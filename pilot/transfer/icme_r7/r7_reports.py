"""ICME-R7 Task 4-6 reporting: event audit, ROI audit, MULTI-CLARID recovery, compatibility matrix, resources, progress."""
from __future__ import annotations
import csv, json, os, pathlib, subprocess, time

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV = pathlib.Path(os.environ["ICME_R7_PRIVATE_ROOT"])

def load_p(p):
    return json.loads(pathlib.Path(p).read_text(encoding="utf-8"))

def main():
    a = load_p(HERE / "R7_DS002739_ANALYSIS.json")
    receipt = load_p(HERE / "DS002739_ACQUISITION_RECEIPT.json")
    r2a = load_p(WT / "pilot/transfer/icme_r2a/ICME_R2A_QUALIFICATION_RESULTS.json")
    spec = load_p(HERE / "FROZEN_TECHNICAL_SPEC.json")
    syn = load_p(HERE / "R7_SYNTHETIC_TEST_REPORT.json")
    # ---------------- Event alignment audit ----------------
    lines = []
    lines.append("# ICME-R7 Event Alignment Audit — ds002739 Technical Pilots\n")
    lines.append("**Scope:** Three deterministic metadata-selected technical pilots (`pilot_A`, `pilot_B`, `pilot_C`), both sessions (`run-01`, `run-02`), OpenNeuro ds002739 v1.0.0 (GitHub snapshot commit `f71dbc400bbbfb803e5330ec8673ef77e5909fb7`, CC0). Technical pilots are permanently excluded from untouched evaluation. This audit uses event timestamps only; no EEG–BOLD association, prediction model, or predictive-performance-based timing inference was performed.\n")
    lines.append("## Release timing facts and release history\n")
    lines.append("- README: two experimental sessions per participant; EEG preprocessed at 1000 Hz in MATLAB; BOLD preprocessed with FSL FEAT (slice-timing correction, >100 s high-pass, 8 mm FWHM smoothing, MCFLIRT motion correction), first 10 pre-task and 13 post-task-block volumes discarded, **771 retained volumes** per run; `task-main_bold.json` TR=2 s, EchoTime=0.03 s, FlipAngle=80.\n- CHANGES: version 2.0.0 (2019-01-08) recorded a major correction replacing BOLD files with preprocessed versions because earlier BOLD files were temporally misaligned with fMRI events due to extra initial volumes otherwise discarded; version 1.0.1 fixed a missing first event row and added motion parameters. The pinned snapshot is OpenNeuro tag/version 1.0.0 (2020-05-05), DOI `10.18112/openneuro.ds002739.v1.0.0`, GitHub commit == tag 1.0.0 == master. Historical naming (CHANGES includes a later 2.0.0 entry under snapshot version 1.0.0) is preserved as a release-history ambiguity, not reinterpreted.\n- All six acquired BOLD NIfTI headers have shape **70×70×32×771**, TR **2.0 s**, motion-parameter events rows **771** per parameter (6 parameters = 4626 rows per run) with finite numeric values, matching the documented retained-volume count.\n")
    lines.append("## Event schemas and observed counts\n")
    lines.append("EEG `.mat` events contain `dotdirection`, `choice`, `accuracy`, `RT` (ms), `confidence`, `tstim`, `tresp`, `tconf`, `totaltrials=160`, `excludedtrials`. Stimulus/response sample indices are at 1000 Hz (samples / 1000 = seconds); `RT` equals `(tresp - tstim)` in ms to <1e-9 ms. Valid trials + excluded trials equal 160 in every session. BOLD TSV events contain valid-trial stimulus, response, rating stimulus, rating responses, rest breaks, all-trial stimulus/rating events, and six motion-parameter series. BOLD event onsets are reported in seconds and are rounded to 0.1 s; this quantization bounds timestamp residuals to about ±50 ms.\n")
    lines.append("| Pilot | Run | EEG valid trials | BOLD dot_stim_valid | BOLD dot_resp_valid | BOLD rating_stim_valid | Motion rows | EEG tconf dtype | BOLD stim duration vs EEG RT max diff (ms) |\n|---|---|---|---|---|---|---|---|---|")
    for p in ("pilot_A", "pilot_B", "pilot_C"):
        for r in ("01", "02"):
            ev = a["events"][p][r]; c = ev["counts"]; sc = ev["eeg_event_schema"]
            lines.append(f"| {p} | {r} | {c['eeg_valid_trials']} | {c['bold_stim_valid']} | {c['bold_resp_valid']} | {c['bold_rating_stim_valid']} | {c['bold_motion_rows']} | {sc['tconf_dtype']} ({sc['tconf_min']}–{sc['tconf_max']}) | {sc['bold_stim_duration_vs_rt_ms_maxdiff']:.3g} |")
    lines.append("\nAll valid-trial counts match across EEG and BOLD events in all six sessions; excluded-trial counts sum with valid trials to 160.\n")
    lines.append("## Clock mapping estimated from stimulus events and held-out validation\n")
    lines.append("For each session separately, the linear clock map `BOLD_onset_s = offset + slope × (EEG_sample/1000)` was estimated by ordinary least squares using **only** EEG `tstim` and BOLD `dot_stim_validtrials` onsets. Validation used (i) 4-fold held-out trial subsets, (ii) independent BOLD `dot_resp_validtrials` mapped from EEG `tresp`, and (iii) BOLD `rating_stim_validtrials` mapped from EEG `tconf` where `tconf` is usable. BOLD `dot_stim_validtrials` duration equals EEG RT (max difference <1e-12 ms), so it is interpreted as response-time duration rather than stimulus duration; the BOLD event naming is preserved.\n")
    lines.append("| Pilot | Run | Offset (s, BOLD − EEG) | Slope | Apparent drift (ppm) | Stim max residual (ms) | 4-fold held-out max (ms) | Response max (ms) | Confidence max (ms) |\n|---|---|---|---|---|---|---|---|---|")
    for p in ("pilot_A", "pilot_B", "pilot_C"):
        for r in ("01", "02"):
            cm = a["events"][p][r]["clock_mapping"]
            conf = f"{cm['confidence_resid_max_ms']:.2f}" if cm["confidence_resid_max_ms"] is not None else "unusable (tconf constant uint8=10)"
            lines.append(f"| {p} | {r} | {cm['offset_s_bold_minus_eeg']:.6f} | {cm['slope_bold_per_eeg']:.9f} | {cm['drift_ppm']:.3f} | {cm['stim_resid_max_ms']:.2f} | {cm['heldout_stim_resid_max_ms']:.2f} | {cm['resp_resid_max_ms']:.2f} | {conf} |")
    lines.append("\n- **Offsets vary per session** from −50.503 s to −30.078 s. A single global EEG-to-BOLD offset is invalid; each run requires its own mapping.\n- **Drift/offset apparent values:** fitted slopes are within about ±5.2 ppm of unity, but because BOLD event times are rounded to 0.1 s, these slopes cannot resolve ppm-level drift. Residual maxima (≤55.4 ms) and held-out residuals (≤53.9 ms) are consistent with half of the 0.1 s BOLD rounding interval; no residual exceeds that scale.\n- **Independent event-type validation:** response events validate the clock map for all six sessions (max residual 55.4 ms); confidence-prompt events validate for `pilot_C` only (max 54.4 ms). In `pilot_A` and `pilot_B` all runs, EEG `tconf` is stored as uint8 with constant value 10, so confidence timing is unusable there; this is a payload/data-type anomaly, not an alignment failure inferred from signal.\n- **Volume-index convention:** motion-parameter onsets span exactly 0, 2, …, 1540 s in steps of 2.0 s (771 volumes), consistent with event time 0 at the first retained BOLD volume and 2 s per TR. EEG recording sample counts (from the MAT `Y` header) exceed the last events; e.g. pilot A run-01 1,601,780 samples = 1601.78 s and pilot B/C run-01 1,600,000 samples = 1600.0 s. Per-session offsets absorb differences in pre-recording/retained-volume origin; without scanner trigger events in the release, offsets cannot be uniquely decomposed into dummy-volume duration versus pre-scan start.\n")
    lines.append("## Gate decision\n")
    lines.append(f"`eeg_clock_event_alignment = {a['gates']['eeg_clock_event_alignment']}` for stimulus and response counts/residuals, with the confidence-timing anomaly restricted to `pilot_C` validation and recorded as `confidence_event_timing_all_runs = {a['gates']['confidence_event_timing_all_runs']}`. No unresolved timing ambiguity is hidden; no timing conclusion uses EEG–BOLD prediction performance. Methodological support remains limited by bounded full-record EEG acquisition (see `ROI_EXTRACTION_AUDIT.md` and `RESOURCE_ESTIMATES.md`).\n")
    (HERE / "EVENT_ALIGNMENT_AUDIT.md").write_text("\n".join(lines) + "\n")

    # ---------------- ROI extraction audit ----------------
    atl = a["difumo64_atlas_existing_asset"]
    rl = []
    rl.append("# ICME-R7 ROI Extraction Audit — ds002739 Technical Pilots\n")
    rl.append("**Decision:** **DiFuMo-64 ROI target extraction was NOT executed.** The Task 3 spatial gate fails on the released BOLD spatial frame. No EEG–BOLD association, target extraction, model fitting, or predictive scoring was performed on ds002739.\n")
    rl.append("## Existing pinned atlas asset\n")
    rl.append(f"- Reused existing local nilearn-compatible DiFuMo-64 2 mm atlas maps: shape `{tuple(atl['shape'])}`, zooms `{tuple(atl['zooms'])}`, axis codes `{''.join(atl['axcodes'])}`, qform_code={atl['qform_code']}, sform_code={atl['sform_code']}, SHA-256 `{atl['sha256']}`. No atlas download occurred in R7.\n")
    rl.append("- Atlas affine (world mm): `[[2,0,0,-96],[0,2,0,-132],[0,0,2,-78],[0,0,0,1]]`, RAS orientation, 2 mm isotropic, MNI/template-aligned grid (sform_code=2), 64 volumes/labels.\n")
    rl.append("## Released BOLD header inspection\n")
    rl.append("| Pilot | Run | Shape | Voxel zooms / TR | Axis codes | qform / sform | Affine center world (mm) | Axis obliquity from nearest cardinal (deg) | DiFuMo direct grid compatible |\n|---|---|---|---|---|---|---|---|---|")
    for p in ("pilot_A", "pilot_B", "pilot_C"):
        for r in ("01", "02"):
            b = a["bold"][f"{p}_run-{r}"]
            rl.append(f"| {p} | {r} | {'×'.join(map(str,b['shape']))} | {'×'.join(f'{x:.4g}' for x in b['zooms'])} | {''.join(b['axcodes'])} | {b['qform_code']} / {b['sform_code']} | {', '.join(f'{x:.2f}' for x in b['affine_center_world'])} | {', '.join(f'{x:.2f}' for x in b['axis_obliquity_deg_from_nearest_cardinal'])} | {b['direct_difumo_grid_compatible']} |")
    rl.append("\n- Every released BOLD header has **771 volumes**, TR **2.0 s**, 32 slices, and anisotropic voxel sizes ~**3.0×3.0×3.3 mm** (slice spacing 3.3 mm).\n- Every released BOLD has **qform_code=1 and sform_code=1** (scanner/anatomical coordinate codes), **LAS** axis codes, and a subject-specific oblique affine (axes tilted by ~1.9–9.2° from cardinal axes; centers differ across participants). This is not an MNI template grid (MNI/DiFuMo grid here is 104×123×104, 2 mm isotropic, RAS, sform_code=2).\n- README states that EPI images were registered to MNI using FSL tools for analysis and registration visually checked. **Documented analysis registration does not establish that the released NIfTI files are in MNI space.** Header evidence directly contradicts direct MNI-atlas resampling of these files.\n- No MNI-warped functional derivative or transform/registration matrix was present in the pinned release tree (no `derivatives/`, `fmap/`, or transform objects). The released files have native oblique geometry and cannot be masked/resampled directly with DiFuMo-64 without a verified MNI transform.\n")
    rl.append("## Gate and required resolution\n")
    rl.append(f"- `bold_771_volumes_tr2_headers = {a['gates']['bold_771_volumes_tr2_headers']}`\n- `bold_mni_registration_verified = {a['gates']['bold_mni_registration_verified']}`\n- `difumo64_direct_grid_compatibility = {a['gates']['difumo64_direct_grid_compatibility']}`\n- `roi_target_extraction = {a['gates']['roi_target_extraction']}` (not executed)\n")
    rl.append("**Exact unresolved requirement:** provide/authorize an official MNI-warped BOLD derivative or a verified subject/session EPI-to-MNI transform with registration QC (or explicitly authorize a separately frozen registration workflow using suitable tools/anatomy). Blindly resampling the released oblique native-space BOLD to DiFuMo-64 would fabricate spatial correspondence. No BOLD preprocessing was re-applied; no FreeSurfer/container/software installation occurred.\n")
    (HERE / "ROI_EXTRACTION_AUDIT.md").write_text("\n".join(rl) + "\n")

    # ---------------- MULTI-CLARID recovery ----------------
    ml = []
    ml.append("# ICME-R7 MULTI-CLARID Recovery Assessment (ds005795, existing R2A pilots only)\n")
    ml.append("**Scope:** Reused only the three existing ICME-R2A technical pilots and existing local metadata/scripts. No new MULTI-CLARID participants, no new payload acquisition, no new BOLD processing, no container/software installation, no shared-environment change. Original R2A verdicts are preserved.\n")
    ml.append("## Preserved R2A pilot verdicts\n")
    ml.append("| Pilot | R2A technical status | Key gates |\n|---|---|---|\n| pilot_A | `TECHNICAL_NO_GO` | support_B720 FAIL (264 total valid frames, longest contiguous 159 < 240); support_B360 PASS (159≥120); reference/dummy/preprocessing provenance BLOCKED; fMRI preprocessing prerequisites BLOCKED |\n| pilot_B | `TECHNICAL_BLOCKED` | support_B720 PASS (292/292) and B360 PASS; reference/dummy/preprocessing provenance BLOCKED; fMRI preprocessing prerequisites BLOCKED |\n| pilot_C | `TECHNICAL_BLOCKED` | support_B720 PASS (292/292) and B360 PASS; reference/dummy/preprocessing provenance BLOCKED; fMRI preprocessing prerequisites BLOCKED |\n\nAll three pilots passed acquisition integrity, exact standard-19 channel/units identity (500 Hz native, 72 channels), channel QC, 300 scanner triggers with zero jitter/drift, H0 count-consistent 1:1 trigger-to-BOLD mapping (300 triggers, 300 volumes, TR 2 s), 500→200 Hz resampling, and 16-s/4-bin window construction. Technical pilots remain permanently excluded from untouched evaluation; three pilots do not qualify the cohort.\n")
    ml.append("## Five recovery questions\n")
    ml.append("### 1. Dummy-volume timing\nOfficial pinned release README, CHANGES, dataset_description, task JSON, scans/physio metadata, and existing BrainVision headers/markers/events contain no explicit dummy-volume discard count, steady-state convention, or retained-volume offset. The local R2A qualification (300 scanner triggers vs 300 BOLD volumes, H0 count-consistent mapping) proves count consistency only, not physical dummy-volume provenance. Targeted public checking did not locate an authoritative ds005795-specific dummy-volume statement; unrelated dataset search snippets were excluded and not used. **Status: unresolved; must remain BLOCKED until an authoritative acquisition protocol/sidecar states dummy volumes and offset.** No timing was inferred from EEG–BOLD prediction.\n")
    ml.append("### 2. Prospective common-average re-reference\nExisting BrainVision metadata have empty reference fields and `task-rest_eeg.json` reports `EEGReference='Unknown'` (R2A). Mathematically, a prospective common-average reference applies `Y_car = (I − 11ᵀ/C)Y` (rank C−1 projection), removing the instantaneous common mode across included channels. It cannot recover the physical original reference, and the result depends on which scalp channels are included/excluded and on any residual distributed reference. Applying it to author-preprocessed data with unknown reference cannot resolve provenance; channels include non-scalp ECG/EOG/EMG/CWL/GSR groups requiring explicit exclusion decisions. It could only exist as a **separate documented prospective processing track** with explicit channel set, bad-channel exclusion, rereference equation, and residual QC—not as recovery of the original reference and not as a basis for automatic PASS. **Status: not adopted in R7; reference ambiguity remains BLOCKED.**\n")
    ml.append("### 3. Author-preprocessed EEG as an independent documented processing track\nREADME documents the author preprocessing track: BrainVision Analyzer 2.3, MR-artifact correction, 0.3–125 Hz bandpass, downsampling to 500 Hz with subsequent CWL correction, export of preprocessed EEG; raw data are request-only. Exact artifact-correction algorithm/rank/order and filter order are undocumented. This supports treating the distributed EEG as a **declared author-preprocessed track** with explicit residual/artifact QC and channel/trigger/resampling checks (already passed in R2A), but not as a reproducible raw-signal pipeline and not as resolving reference or dummy-volume provenance. **Status: partial standalone metadata/QC track only; provenance blockers remain.**\n")
    ml.append("### 4. Public preprocessed BOLD derivatives\nPinned ds005795 v1.0.0 release tree contains 0 `derivatives/`, 0 files with `preprocessed` in the path, and 0 fieldmap/fmap objects; 34 resting-state and 5 task-learning raw BOLD NIfTI/JSON pairs are present. No public preprocessed/motion-corrected/MNI-normalized BOLD derivatives for ds005795 were found in the pinned release metadata. **Status: none available in release; no BOLD targets recoverable without new preprocessing.**\n")
    ml.append("### 5. Lightweight established fMRI pipeline with available infrastructure\nExisting local environment inspection found no fMRIPrep, FSL, FEAT/FLIRT/MCFLIRT/BET, ANTs, SPM, AFNI, dcm2niix, or HeuDiConv executables; existing Python environment has nibabel 5.3.2 and nilearn 0.12.0 (useful for masking/ROI extraction but not a complete motion-correction, spatial-normalization, nuisance-regression, and QC pipeline). No fieldmaps are present in the release. R7 prohibits new container/software installation, shared-environment changes, and MULTI-CLARID BOLD processing. FreeSurfer is not required merely because historical planning listed it; surface reconstruction is not the minimum missing piece—motion correction, MNI normalization, nuisance handling, and validated QC are. **Status: BLOCKED; requires authorization for a specific established pipeline/toolchain (or official preprocessed derivatives) plus fieldmap/nuisance decisions before any BOLD processing.**\n")
    ml.append("## Recovery decision\n**MULTI-CLARID / ds005795 remains technically BLOCKED for three-dataset expansion.** No new participants or BOLD processing were executed. Useful recoverable assets are limited to the existing R2A author-preprocessed EEG technical track (pilot A NO_GO due B720 support; pilots B/C support B360/B720 but provenance blocked) and frozen metadata/scripts. The unused nominal participant pool remains 31 after excluding 3 permanently exposed technical pilots, but no cohort eligibility follows from technical pilots.\n")
    (HERE / "MULTICLARID_RECOVERY.md").write_text("\n".join(ml) + "\n")

    # ---------------- Compatibility matrix ----------------
    fields = ["dataset","rest_or_task","released_participants_nominal","technical_pilots_permanently_excluded","remaining_untouched_nominal","planning_target_20_and_10_effect","budget_support_B360","budget_support_B720","budget_support_B1440","allocation_support_N3_N6_N9","standard19_montage","C1_bandpower","C2_bandpower_plus_covariance","covariance_only","CBraMod_frozen","LaBraM_frozen","DiFuMo64_targets","participant_disjoint_design","observation_count_vs_duration","rest_vs_task_state","task_event_nuisance_and_temporal_shift_controls","exposure_and_pretraining","technical_classification","exact_unresolved_requirements_or_notes"]
    rows = [
      {
       "dataset":"NeuroBOLT","rest_or_task":"existing verified primary resting cohort; development CLOSED; locked test EXPOSED/unavailable",
       "released_participants_nominal":"12 verified discovery participants / 15 scans (existing authorized roles only)",
       "technical_pilots_permanently_excluded":"0 new in R7; existing roles/exposures preserved",
       "remaining_untouched_nominal":"0 accessible untouched evaluation participants (development closed; locked test exposed/unavailable)",
       "planning_target_20_and_10_effect":"Preserved primary evidence does not supply new untouched external slots; cannot reach >=20 untouched by reusing exposed/closed roles.",
       "budget_support_B360":"PASS in existing frozen P6/NeuroBOLT artifacts; not re-executed R7",
       "budget_support_B720":"PASS in existing verified primary contract; not re-executed R7",
       "budget_support_B1440":"PASS in existing verified primary contract; not re-executed R7",
       "allocation_support_N3_N6_N9":"existing N3/N9 contract verified; N6 sensitivity documented as applicable; no new fits",
       "standard19_montage":"PASS in P6 19-channel contract; historical 26-channel P5 pipeline kept separate",
       "C1_bandpower":"existing verified representation contract",
       "C2_bandpower_plus_covariance":"existing verified representation contract",
       "covariance_only":"existing covariance/readout diagnostics contract",
       "CBraMod_frozen":"existing verified frozen features/caches","LaBraM_frozen":"existing verified frozen features/caches",
       "DiFuMo64_targets":"existing verified DiFuMo-64 target caches/outputs (frozen; no new extraction)",
       "participant_disjoint_design":"existing participant-grouped/disjoint validation contract preserved",
       "observation_count_vs_duration":"frozen P6/P5 observation budgets and durations kept separate; no conversion of $N_3$/$N_6$/$N_9$ counts into duration without contract check",
       "rest_vs_task_state":"resting-state primary; task/naturalistic extensions require separate protocol",
       "task_event_nuisance_and_temporal_shift_controls":"existing frozen nuisance/robustness evidence preserved; no new analysis",
       "exposure_and_pretraining":"prior frozen exposure/overlap records preserved; ACM MM isolation preserved",
       "technical_classification":"TECHNICALLY_QUALIFIED (existing verified primary cohort; not expandable under R7)",
       "exact_unresolved_requirements_or_notes":"No new NeuroBOLT experiments authorized; no untouched evaluation pool remains accessible; preserve as primary reference cohort, not a new external dataset."
      },
      {
       "dataset":"ds002739","rest_or_task":"task-based perceptual decision/confidence; two sessions per participant; no resting-state",
       "released_participants_nominal":"24","technical_pilots_permanently_excluded":"3 (pilot_A, pilot_B, pilot_C; both sessions acquired in bounded fashion)",
       "remaining_untouched_nominal":"21 nominal (24 − 3 permanent pilots); technical pilots never count toward cohort eligibility",
       "planning_target_20_and_10_effect":"Nominal untouched 21 ≥20 and ≥10 after pilot exclusion, but 0 are currently technically qualified because spatial/channel/full-EEG gates are unresolved; pilots reduce pool 24→21 (−3).",
       "budget_support_B360":"geometry PASS: 771 contiguous BOLD frames ≥ all N3/N6/N9 requirements (120/60/40); full EEG artifact mask not verified",
       "budget_support_B720":"geometry PASS: 771 frames ≥240/120/80; full EEG artifact mask not verified",
       "budget_support_B1440":"geometry PASS: 771 frames ≥480/240/160; full EEG artifact mask not verified; independent source events span >1540 s and EEG headers 1600–1619.7 s",
       "allocation_support_N3_N6_N9":"per-session geometry PASS for all 3×3 combinations from 771 BOLD frames / EEG duration; full-record signal QC support BLOCKED by bounded payload",
       "standard19_montage":"BLOCKED: ELP lists 64 labels including standard 19, but actual Y row labels/excluded-index values are behind the compressed Y payload and not verified; 63 or 64 rows observed across pilots; no silent alias",
       "C1_bandpower":"not extracted/tested in R7; 19-channel mapping and preprocessing contract unresolved",
       "C2_bandpower_plus_covariance":"not extracted/tested in R7",
       "covariance_only":"not extracted/tested in R7",
       "CBraMod_frozen":"not extracted; 19-channel/unit/preprocessing contract unresolved (release EEG pre-filtered 0.5–40 Hz)",
       "LaBraM_frozen":"not extracted; same unresolved input contract",
       "DiFuMo64_targets":"BLOCKED_NOT_EXTRACTED: released BOLD is xform_code 1 native oblique 70×70×32×771, 3×3×3.3 mm; incompatible with DiFuMo-64 104×123×104 RAS 2 mm template without verified MNI transform",
       "participant_disjoint_design":"design requirement only; no cohorts/runs authorized for fitting in R7; workload 21 nominal could support participant-disjoint split if qualified",
       "observation_count_vs_duration":"771 retained volumes × TR 2 s = 1542 s; README states 10 pre-task + 13 post-task volumes discarded (implies 794 nominal); BOLD motion grid 0..1540 s; EEG headers 1600.0–1619.74 s; event timeline differs from duration and requires per-run clock offset",
       "rest_vs_task_state":"task-only confidence experiment; cannot replace resting-state replication; must be analyzed as task-conditioned extension only",
       "task_event_nuisance_and_temporal_shift_controls":"BOLD events include 6 motion regressors×771 finite rows, stimulus/response/rating events; per-run clock offsets −50.5 to −30.1 s and BOLD 0.1 s event rounding must be modeled; confidence tconf corrupted pilots A/B; task timing confounds require explicit controls, not silent pooling",
       "exposure_and_pretraining":"NO_DOCUMENTED_ACM_MM_EXPOSURE; external eligibility unverified; absence is not proof of absence; distinct task-only release (reupload of prior accession for privacy)",
       "technical_classification":"PARTIALLY_QUALIFIED",
       "exact_unresolved_requirements_or_notes":"Resolve MNI transform/official MNI BOLD derivative; obtain channel labels/excluded indices and exact 19-row mapping; verify full-record EEG artifact QC (bounded payload only sampled first ~68 s); resolve identical decompressed EEG prefixes between pilots B and C; confirm units/reference/preprocessing contract for author-preprocessed EEG; confidence tconf anomaly pilots A/B. Until then ROI extraction and transportability claims are blocked."
      },
      {
       "dataset":"MULTI-CLARID (ds005795)","rest_or_task":"resting-state with eyes closed (plus separate learning task available in 5 subjects); R2A acquisition restricted to rest pilots",
       "released_participants_nominal":"34 in participants.tsv/release tree (34 rest datasets; 5 also learning)",
       "technical_pilots_permanently_excluded":"3 (pilot_A, pilot_B, pilot_C from R2A; preserved)",
       "remaining_untouched_nominal":"31 nominal (34 − 3 permanent pilots); pilot_A already hard-fails B720 support",
       "planning_target_20_and_10_effect":"Nominal untouched 31 ≥20 and ≥10, but 0 cohort-qualified because unresolved provenance/pipeline gates block all; pilots reduce pool 34→31 (−3).",
       "budget_support_B360":"R2A: pilot_A PASS (264 total/159 longest ≥120); pilot_B PASS (292/292); pilot_C PASS (292/292); cohort not qualified",
       "budget_support_B720":"R2A: pilot_A FAIL (159<240 longest); pilot_B PASS (292/292); pilot_C PASS (292/292)",
       "budget_support_B1440":"N3 requires 480 frames: FAIL all pilots (max 292); N6 requires 240: pass B/C, fail A; N9 requires 160: B/C pass, A longest 159<160",
       "allocation_support_N3_N6_N9":"B360: all N; B720: pilot_A N3 fails, others pass; B1440: N3 impossible for B/C pilots' 600 s duration, N6/N9 only partially; cohort support unresolved",
       "standard19_montage":"PASS for all 3 R2A pilots: exact standard-19 names/order present among 63 scalp channels, units µV, no substitution",
       "C1_bandpower":"not extracted; author-preprocessed track only and provenance blocked",
       "C2_bandpower_plus_covariance":"not extracted; reference/provenance blocked",
       "covariance_only":"not extracted; reference/provenance blocked",
       "CBraMod_frozen":"not extracted; reference/dummy/preprocessing and 200-Hz input contract unresolved",
       "LaBraM_frozen":"not extracted; same unresolved contract",
       "DiFuMo64_targets":"BLOCKED_NOT_EXTRACTED: no preprocessed BOLD derivatives in release; only raw EPI 80×80×37×300 (R2A headers); no fieldmaps; no fMRI pipeline executed",
       "participant_disjoint_design":"design requirement only; 31 nominal untouched could support split if qualified, but 0 verified now",
       "observation_count_vs_duration":"300 BOLD volumes × TR 2 s = 600 s; 300 scanner triggers match 300 volumes; 500→200 Hz EEG 600 s; dummy-volume convention unresolved, so retained-volume count vs acquisition duration cannot be certified",
       "rest_vs_task_state":"resting-state candidate (task data present for 5 subjects but not requested/authorized)",
       "task_event_nuisance_and_temporal_shift_controls":"300 scanner triggers with zero jitter/drift and H0 1:1 mapping passed; dummy provenance silent; no task events expected in rest except triggers; task-learning not acquired",
       "exposure_and_pretraining":"No documented ACM MM exposure at metadata screening; eligibility unverified; not an absence guarantee",
       "technical_classification":"BLOCKED",
       "exact_unresolved_requirements_or_notes":"Dummy-volume provenance documentation silent; reference Unknown (no CAR rescue as original-reference recovery); author-preprocessed EEG exact correction parameters undocumented; no public preprocessed BOLD derivatives; no local validated fMRI preprocessing pipeline/fieldmaps and R7 forbids installs/BOLD processing. Preserve R2A pilot_A TECHNICAL_NO_GO, pilot_B/C TECHNICAL_BLOCKED."
      },
    ]
    with open(HERE / "THREE_DATASET_COMPATIBILITY.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

    # ---------------- Resource estimates / ledger ----------------
    du_bytes = int(subprocess.run(["du", "-sb", str(PRIV)], capture_output=True, text=True).stdout.split()[0])
    public_files = sum(1 for p in HERE.rglob("*") if p.is_file())
    public_bytes = sum(p.stat().st_size for p in HERE.rglob("*") if p.is_file())
    res = []
    res.append("# ICME-R7 Resource Estimates and Ledger\n")
    res.append(f"**Updated UTC:** {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}. R7 only; prior stages preserved.\n")
    res.append("## Caps and measured usage\n")
    res.append("| Resource | Cap | R7 measured/estimated usage | Status |\n|---|---|---|---|\n")
    res.append(f"| CPU cores | ≤12 concurrent | max 4 acquisition threads; analysis and verification 1 process/1 BLAS thread | PASS |\n")
    res.append(f"| CPU-hours cumulative | ≤24 CPU-hours | small: acquisition wall {receipt.get('wall_seconds',0):.1f} s (~≤4 cores), analysis 2.2 s, synthetic/report/verifier <10 s; conservative <0.05 CPU-hours | PASS |\n")
    res.append(f"| RAM | ≤32 GB | <1 GB peak (streamed MAT prefixes and header loads); published limit 32 GB | PASS |\n")
    res.append(f"| GPU | 0 | 0 GPU use; CPU-only | PASS |\n")
    res.append(f"| ds002739 pilot payload | ≤2 GB (2,000,000,000 B) | {receipt['payload_bytes_this_run']:,} B = {receipt['payload_bytes_this_run']/1e9:.4f} GB decimal (includes full 13+6 files and 12 bounded EEG range chunks); within cap | PASS |\n")
    res.append(f"| Public metadata/source downloads | ≤500 MB | ~0.15 MB local official README/CHANGES/tree/pointers metadata; no atlas/source bundle download | PASS |\n")
    res.append(f"| Incremental private storage | ≤8 GB | {du_bytes:,} B ({du_bytes/1e9:.4f} GB apparent; `du -sh` ~1.5 GiB block usage) private payload + receipts | PASS |\n")
    res.append(f"| Public R7 artifacts | no cap stated | ~{public_bytes/1e3:.1f} KB across {public_files} files at report generation (before final files) | PASS |\n")
    res.append("\n## Acquisition composition\n")
    res.append(f"- Full files: {receipt['full_file_count']} (6 BOLD NIfTI, 6 BOLD events TSV, 6 EEG event MAT, 1 electrode ELP). Bounded EEG_data range chunks: {receipt['bounded_range_chunk_count']} (prefix 32 MiB + suffix 4 MiB per each of 6 EEG_data MAT files). No full EEG_data file was downloaded; full selected payload would have been ~5.75 GB, exceeding cap.\n- Private root path is not committed; raw payload and alias map remain outside Git. Acquisition run wall time {receipt.get('wall_seconds',0):.2f} s.\n")
    res.append("## Failed attempts and repairs (preserved privately, counted)\n")
    res.append("| # | Stage | Failure | Repair | Methodology change |\n|---|---|---|---|---|\n| 1 | Acquisition launch | shell redirect log directory absent; script did not run; 0 payload bytes | create private logs dir and relaunch | none |\n| 2 | Acquisition verification | 6 EEG_events MAT files misclassified metadata-only (suffix match); 13 full files valid | reclassified frozen paths as full, reacquired tiny events files after re-hash, updated receipt | none |\n| 3 | ds002739 analysis first run | obliquity computation vector-to-scalar TypeError before outputs | compute max axis component before arccos; rerun | none |\n| 4 | Synthetic tests first run | 4 test expectations/method bugs (resample filter test, slot key type, inclusive window arithmetic) | corrected synthetic test implementation; implementation resampler uses long FIR anti-alias decimation; rerun 43/0 | none on data/protocol |\n| 5 | Pre-commit public-safety audit | selected accession subject labels present in public manifest/spec/receipt and repair-history paths | replaced with pilot_A/B/C aliases; preserved pre-redaction copies privately; updated manifest/spec hashes; no payload/method/QC change | none on data/protocol |\n| 6 | Report script rerun | unescaped newline syntax error after ledger edit | escaped newline and reran; no output changed | none |\n| 7 | Independent verifier first run | expected top-level doi key but manifest nests doi under providers | read providers.doi; reran verifier | none |\n| 8 | Independent verifier second run | 3 verifier string-expectation checks mismatched Unicode minus/capitalization in reports; all numeric/hash/event/BOLD recomputations passed | normalized case/Unicode in verifier expectations; reran 66/0 PASS | none |\n")
    res.append("\n## Planning arithmetic / attrition\n")
    res.append("- External nominal participants: ds002739 24 and MULTI-CLARID 34 = 58 nominal. Six permanently exposed technical pilots (3+3) reduce the nominal untouched pool to **52** (ds002739 21 + MULTI-CLARID 31; NeuroBOLT adds 0 accessible untouched evaluation because development closed and locked test exposed/unavailable). The >=20 eligible / >=10 untouched planning target would remain arithmetically reachable from 52 nominal external participants, **but 0 external participants are currently technically qualified** due to unresolved gates; nominal attrition does not equal eligibility. Future stage must re-verify qualification before counting any cohort.\n- Payload needed for full ds002739 three-subject acquisition would be ~5.75 GB; R7 intentionally bounded EEG ranges to stay under 2 GB, which leaves full-record EEG QC unresolved. Future full-EEG acquisition would require explicit budget increase or a smaller subset.\n")
    (HERE / "RESOURCE_ESTIMATES.md").write_text("\n".join(res) + "\n")

    # ---------------- Task progress ----------------
    prog = load_p(HERE / "TASK_PROGRESS.json")
    prog["status"] = "TECHNICAL_QUALIFICATION_REPORTED_PENDING_FINAL_VERIFICATION"
    prog["tasks"].update({
        "Task0_freeze": {"status": "complete", "artifacts": ["SOURCE_MANIFEST.json", "FROZEN_TECHNICAL_SPEC.json"], "source_manifest_sha256": spec["source_manifest_sha256"], "spec_sha256": __import__("hashlib").sha256((HERE / "FROZEN_TECHNICAL_SPEC.json").read_bytes()).hexdigest()},
        "Task1_synthetic_tests": {"status": "complete", "checks_total": syn["checks_total"], "failures_total": syn["failures_total"], "verification_passed": syn["verification_passed"]},
        "Task2_ds002739_acquisition_qualification": {"status": "complete", "classification": a["classification"], "acquisition_receipt": "DS002739_ACQUISITION_RECEIPT.json", "technical_qc_csv": "DS002739_TECHNICAL_QC.csv", "event_audit": "EVENT_ALIGNMENT_AUDIT.md", "payload_bytes": receipt["payload_bytes_this_run"]},
        "Task3_ds002739_roi_extraction": {"status": "blocked_not_executed", "reason": "spatial MNI/direct DiFuMo grid gate failed; no ROI extraction/association/modeling", "audit": "ROI_EXTRACTION_AUDIT.md"},
        "Task4_multiclarid_recovery": {"status": "complete_blocked", "classification": "BLOCKED", "report": "MULTICLARID_RECOVERY.md"},
        "Task5_compatibility": {"status": "complete", "artifact": "THREE_DATASET_COMPATIBILITY.csv", "resource_estimates": "RESOURCE_ESTIMATES.md"},
        "Task6_verify_deliverables": {"status": "pending_independent_verification", "deliverables": ["FROZEN_TECHNICAL_SPEC.json","SOURCE_MANIFEST.json","DS002739_ACQUISITION_RECEIPT.json","DS002739_TECHNICAL_QC.csv","EVENT_ALIGNMENT_AUDIT.md","ROI_EXTRACTION_AUDIT.md","MULTICLARID_RECOVERY.md","THREE_DATASET_COMPATIBILITY.csv","RESOURCE_ESTIMATES.md","TASK_PROGRESS.json"]},
    })
    prog["classifications"] = {"NeuroBOLT": "TECHNICALLY_QUALIFIED_existing_primary_only", "ds002739": a["classification"], "MULTI-CLARID_ds005795": "BLOCKED"}
    prog["failed_attempts_recorded"] = 8
    prog["counts"] = {"task1_synthetic_checks": syn["checks_total"], "ds002739_technical_qc_rows": sum(1 for _ in open(HERE / "DS002739_TECHNICAL_QC.csv")) - 1, "compatibility_rows": len(rows)}
    (HERE / "TASK_PROGRESS.json").write_text(json.dumps(prog, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"reports_written": True, "technical_qc_rows": prog["counts"]["ds002739_technical_qc_rows"], "compatibility_rows": len(rows), "public_bytes": public_bytes}))

if __name__ == "__main__":
    main()
