# ICME-R2A — fMRI Preprocessing Prerequisite Report (MULTI-CLARID Pilots)

Status: **header/acquisition-metadata inspection only; no BOLD signal analysis, no ROI extraction, no EEG–BOLD association, no fMRIPrep execution, no container download, no model fitting/scoring.** Three anonymized technical pilots (`pilot_A`, `pilot_B`, `pilot_C`) from OpenNeuro `ds005795` version `1.0.0` (snapshot `a225eb46…`), all technical-pilot exposed and permanently ineligible for untouched evaluation. Three pilots cannot establish cohort-wide eligibility. No thresholds were relaxed; no participant replacement occurred.

## 1. Per-pilot BOLD/anatomical header facts (header-only via nibabel; no data array loaded)

| Field | pilot_A | pilot_B | pilot_C |
|---|---|---|---|
| BOLD shape | `80 × 80 × 37 × 300` | `80 × 80 × 37 × 300` | `80 × 80 × 37 × 300` |
| BOLD zooms (mm, s) | `3.0, 3.0, 3.3, 2.0` | `3.0, 3.0, 3.3, 2.0` | `3.0, 3.0, 3.3, 2.0` |
| Orientation axcodes | `LAS` (det `-29.7000`) | `LAS` (det `-29.7000`) | `LAS` (det `-29.7000`) |
| qform/sform code | `1 / 1` | `1 / 1` | `1 / 1` |
| TR (sidecar) | `2.0 s` | `2.0 s` | `2.0 s` |
| Volume count vs aligned saved volumes | `300 / 300` | `300 / 300` | `300 / 300` |
| Slice count / SliceTiming entries | `37 / 37` | `37 / 37` | `37 / 37` |
| SliceTiming valid (sorted, in `[0,TR)`) | `True` (0.0…1.945946 s) | `True` | `True` |
| PhaseEncodingDirection | `j-` | `j-` | `j-` |
| EffectiveEchoSpacing (s) | `0.000301238` | `0.000301237` | `0.000301238` |
| EstimatedAcquisitionDuration (sidecar, s) | `613.893` | `613.893` | `613.893` |
| Manufacturer/Model | Philips Achieva dStream 3T | Philips Achieva dStream 3T | Philips Achieva dStream 3T |
| T1w shape / zooms | `192 × 256 × 256` / `1 mm iso` | same | same |
| PDw (UTE) shape / zooms | `243 × 352 × 352` / `0.7, 0.682, 0.682 mm` | same | same |
| Fieldmap available | **False** | **False** | **False** |
| Fieldmap entries in pinned snapshot | `0 / 670 objects` | `0 / 670` | `0 / 670` |
| fMRIPrep/DiMo-64 derivatives in snapshot | **None** | **None** | **None** |
| Header-only/no signal analysis | `True` | `True` | `True` |

**Interpretation limits:** these are NIfTI header and JSON sidecar facts only. No BOLD time-series values, intensities, motion, functional connectivity, ROIs, or EEG–BOLD relationships were inspected or analyzed. `SliceTiming` presence is metadata only; no slice-timing correction was executed.

## 2. Observed preprocessing prerequisites and unresolved inputs

1. **No fieldmaps/distortion-correction data in snapshot:** 0/670 release objects are `fmap`/fieldmap entries; selected allowlist contains only T1w/PDw anatomical, rest EEG, rest BOLD, physio, sidecars/events. BIDS fieldmap-based susceptibility distortion correction (SDC) is unavailable. Any future protocol must predeclare either no SDC (`--ignore fieldmaps`, documented limitation) or a separately approved fieldmap-less method; SDC cannot be invented or silently assumed.
2. **Slice timing present:** all three rest BOLD sidecars contain 37 SliceTiming values sorted within TR=2.0 s; no STC executed in ICME-R2A. Future protocol must decide STC use/ignore explicitly against the official preprocessing tool/recipe.
3. **Dummy-volume provenance unresolved:** events.tsv has 300 `Scanner`/`Scan Start` events (samples 1..299001) and BOLD has 300 volumes with 1:1 count consistency; dataset README/CHANGES/subject sidecars do not explicitly document dummy-volume handling. Count-consistent H0 mapping is used for diagnostics only; dummy provenance gate is **BLOCKED_UNRESOLVED_DOCUMENTATION_SILENT** (never automatic PASS).
4. **EEG reference unresolved:** eeg.json `EEGReference = "Unknown"`; BrainVision channel reference fields are empty for all 72 channels; no authoritative payload reference resolution found. Reference gate **BLOCKED_UNRESOLVED_REFERENCE**.
5. **Distributed author-preprocessed EEG provenance partial:** README documents BrainVision Analyzer 2.3 MR-artifact correction, 0.3–125 Hz bandpass, downsampling to 500 Hz, subsequent CWL correction. Exact artifact-correction algorithm parameters/rank/order are undocumented; raw data available only on request (not acquired). Declared distributed-preprocessed track accepted with explicit limitation; exact raw reproduction/neural-preservation provenance remains **BLOCKED**.
6. **Physiological TSV structural inconsistency (all three pilots):** `task-rest_physio.tsv.gz` is not a single uniform BIDS physio TSV: it contains two embedded `time/time` header rows separating three numeric segments, a duplicated numeric segment, and median time step `0.0100806 s` (~99.2 Hz) versus sidecar `SamplingFrequency=496.0` (~5× mismatch). It is reported fail-closed (`parse_ok=false`) and was not silently repaired or used for timing offset selection. ECG and CWL channels remain available on the EEG file for descriptive cardiac/gradient diagnostics only.
7. **No fMRIPrep/FSL/ANTs/FreeSurfer tooling or container:** fMRIPrep container/SIF not downloaded; FSL/ANTs/FreeSurfer binaries absent; FreeSurfer license absent/unreadable (contents not printed). No fMRIPrep execution is authorized in ICME-R2A.
8. **Motion/confound extraction and registration not performed:** no motion correction, T1w→BOLD registration, brain extraction, confound extraction, SDC, STC, DiFuMo-64 atlas extraction, or BOLD ROI target generation was executed. BOLD signal/ROI work requires a separately authorized stage with pinned source-driven preprocessing recipe, container/environment/license, resource caps and STOP conditions.
9. **Anatomical completeness:** T1w and PDw (UTE, defaced per README) NIfTI/JSON are present for all three pilots; header geometry is complete. No defacing/quality/registration checks were executed beyond header presence/geometry.
10. **BIDS sidecar/metadata consistency:** TR, slice count/timing, phase encoding, effective echo spacing and acquisition duration are present; README vs repository notes that only 5 datasets include learning-task data (all 34 have rest); rest BOLD sidecar acquisition duration 613.893 s vs 300 volumes ×2 s=600 s difference recorded as metadata note, not used to invent dummy discards.

## 3. Preprocessing prerequisite verdict

**`BLOCKED_NOT_EXECUTED_NO_FMRIPREP_CONTAINER_LICENSE_OR_FIELDMAP`** for all three pilots. Header geometry/anatomical headers pass metadata checks, but full real fMRI preprocessing (motion correction, registration, SDC/slice-timing/dummy decisions, confound extraction, DiMo-64 target extraction) is **not qualified/executed** and cannot be claimed. No BOLD signal analysis, ROI extraction, EEG–BOLD association or model scoring occurred. Any future fMRI preprocessing stage requires separate explicit researcher authorization, new resource/tooling/license approval, fieldmap/SDC decision, dummy/STC decisions and independent verification; STOP after ICME-R2A.
