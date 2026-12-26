# ICME-R7 MULTI-CLARID Recovery Assessment (ds005795, existing R2A pilots only)

**Scope:** Reused only the three existing ICME-R2A technical pilots and existing local metadata/scripts. No new MULTI-CLARID participants, no new payload acquisition, no new BOLD processing, no container/software installation, no shared-environment change. Original R2A verdicts are preserved.

## Preserved R2A pilot verdicts

| Pilot | R2A technical status | Key gates |
|---|---|---|
| pilot_A | `TECHNICAL_NO_GO` | support_B720 FAIL (264 total valid frames, longest contiguous 159 < 240); support_B360 PASS (159≥120); reference/dummy/preprocessing provenance BLOCKED; fMRI preprocessing prerequisites BLOCKED |
| pilot_B | `TECHNICAL_BLOCKED` | support_B720 PASS (292/292) and B360 PASS; reference/dummy/preprocessing provenance BLOCKED; fMRI preprocessing prerequisites BLOCKED |
| pilot_C | `TECHNICAL_BLOCKED` | support_B720 PASS (292/292) and B360 PASS; reference/dummy/preprocessing provenance BLOCKED; fMRI preprocessing prerequisites BLOCKED |

All three pilots passed acquisition integrity, exact standard-19 channel/units identity (500 Hz native, 72 channels), channel QC, 300 scanner triggers with zero jitter/drift, H0 count-consistent 1:1 trigger-to-BOLD mapping (300 triggers, 300 volumes, TR 2 s), 500→200 Hz resampling, and 16-s/4-bin window construction. Technical pilots remain permanently excluded from untouched evaluation; three pilots do not qualify the cohort.

## Five recovery questions

### 1. Dummy-volume timing
Official pinned release README, CHANGES, dataset_description, task JSON, scans/physio metadata, and existing BrainVision headers/markers/events contain no explicit dummy-volume discard count, steady-state convention, or retained-volume offset. The local R2A qualification (300 scanner triggers vs 300 BOLD volumes, H0 count-consistent mapping) proves count consistency only, not physical dummy-volume provenance. Targeted public checking did not locate an authoritative ds005795-specific dummy-volume statement; unrelated dataset search snippets were excluded and not used. **Status: unresolved; must remain BLOCKED until an authoritative acquisition protocol/sidecar states dummy volumes and offset.** No timing was inferred from EEG–BOLD prediction.

### 2. Prospective common-average re-reference
Existing BrainVision metadata have empty reference fields and `task-rest_eeg.json` reports `EEGReference='Unknown'` (R2A). Mathematically, a prospective common-average reference applies `Y_car = (I − 11ᵀ/C)Y` (rank C−1 projection), removing the instantaneous common mode across included channels. It cannot recover the physical original reference, and the result depends on which scalp channels are included/excluded and on any residual distributed reference. Applying it to author-preprocessed data with unknown reference cannot resolve provenance; channels include non-scalp ECG/EOG/EMG/CWL/GSR groups requiring explicit exclusion decisions. It could only exist as a **separate documented prospective processing track** with explicit channel set, bad-channel exclusion, rereference equation, and residual QC—not as recovery of the original reference and not as a basis for automatic PASS. **Status: not adopted in R7; reference ambiguity remains BLOCKED.**

### 3. Author-preprocessed EEG as an independent documented processing track
README documents the author preprocessing track: BrainVision Analyzer 2.3, MR-artifact correction, 0.3–125 Hz bandpass, downsampling to 500 Hz with subsequent CWL correction, export of preprocessed EEG; raw data are request-only. Exact artifact-correction algorithm/rank/order and filter order are undocumented. This supports treating the distributed EEG as a **declared author-preprocessed track** with explicit residual/artifact QC and channel/trigger/resampling checks (already passed in R2A), but not as a reproducible raw-signal pipeline and not as resolving reference or dummy-volume provenance. **Status: partial standalone metadata/QC track only; provenance blockers remain.**

### 4. Public preprocessed BOLD derivatives
Pinned ds005795 v1.0.0 release tree contains 0 `derivatives/`, 0 files with `preprocessed` in the path, and 0 fieldmap/fmap objects; 34 resting-state and 5 task-learning raw BOLD NIfTI/JSON pairs are present. No public preprocessed/motion-corrected/MNI-normalized BOLD derivatives for ds005795 were found in the pinned release metadata. **Status: none available in release; no BOLD targets recoverable without new preprocessing.**

### 5. Lightweight established fMRI pipeline with available infrastructure
Existing local environment inspection found no fMRIPrep, FSL, FEAT/FLIRT/MCFLIRT/BET, ANTs, SPM, AFNI, dcm2niix, or HeuDiConv executables; existing Python environment has nibabel 5.3.2 and nilearn 0.12.0 (useful for masking/ROI extraction but not a complete motion-correction, spatial-normalization, nuisance-regression, and QC pipeline). No fieldmaps are present in the release. R7 prohibits new container/software installation, shared-environment changes, and MULTI-CLARID BOLD processing. FreeSurfer is not required merely because historical planning listed it; surface reconstruction is not the minimum missing piece—motion correction, MNI normalization, nuisance handling, and validated QC are. **Status: BLOCKED; requires authorization for a specific established pipeline/toolchain (or official preprocessed derivatives) plus fieldmap/nuisance decisions before any BOLD processing.**

## Recovery decision
**MULTI-CLARID / ds005795 remains technically BLOCKED for three-dataset expansion.** No new participants or BOLD processing were executed. Useful recoverable assets are limited to the existing R2A author-preprocessed EEG technical track (pilot A NO_GO due B720 support; pilots B/C support B360/B720 but provenance blocked) and frozen metadata/scripts. The unused nominal participant pool remains 31 after excluding 3 permanently exposed technical pilots, but no cohort eligibility follows from technical pilots.

