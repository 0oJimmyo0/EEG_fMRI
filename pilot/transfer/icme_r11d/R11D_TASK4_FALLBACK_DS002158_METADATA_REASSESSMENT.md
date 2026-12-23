# ICME-R11D Task 4 Fallback — ds002158 Main-Task Metadata-Only Reassessment

**Status:** `DS002158_METADATA_ONLY_REASSESSMENT_NOT_QUALIFIED_NO_SIGNAL_PAYLOAD_AUTHORIZED`  
**Scope:** metadata-only reassessment requested after XP2 failed pilots; **no signal payload acquired**, no author contact/restricted access, no fitting/outcome inspection. Explicit STOP after R11D; no ds002158 signal payload without separate explicit authorization.

## Source pin
- OpenNeuro `ds002158`, latest tag **1.0.2**, snapshot commit `56cd59a3022ed6a402e851867d9150da26e8c028`, embedded DOI `10.18112/openneuro.ds002158.v1.0.2`, **CC0**, BIDS `1.1.1`.
- Release inventory: **1340 files**, **459,937,925,722 B** total (not acquired; metadata only).
- Private metadata audit fetched only 741 small metadata/header/sidecar files (28,147,796 B); signal-extension files present in private metadata: **0**.

## Participants and main-task runs
- **20 nominal participants**; **20 subject directories**.
- Raw main EEG runs: **119** across 20 subjects; raw main BOLD runs: **118** across 20 subjects; raw main events runs: **119**.
- Exact run-label pairing: **117** paired; **2 subjects** have mismatches (one extra/mislabeled raw EEG `run-00` with no matching BOLD `run-00`; one missing main BOLD `run-006` for an existing raw EEG `run-006`). No silent normalization.
- Rest: 20 rest BOLD runs; **0 rest raw EEG files** (no simultaneous rest EEG).

## Modality metadata
- Raw main EEG headers: 119 × 64 channels, 5000 Hz (`SamplingInterval=200 µs`), `INT_16` binary, same 64 labels, exact standard-19 indices `[0,1,10,2,16,3,11,12,4,17,5,13,14,6,18,7,15,8,9]`, ECG index 31, **all reference fields blank**; no `task-main_eeg.json` or `channels.tsv` BIDS sidecars; reference electrode undocumented. Raw main EEG total ~39,354,201,600 B (not acquired).
- Raw main BOLD: 118 `.nii.gz` runs; subject JSON all TR **1.28 s**, SliceTiming entries **64** (16 unique phases with multiband factor 4), slice thickness 2 mm; raw main BOLD total ~43,463,682,190 B (not acquired). Fieldmap files: 122 (not acquired).
- **T1w images absent:** 19 T1w JSON sidecars but **0 T1w NIfTI images**; README claims anatomical scans included — metadata/inventory conflict.
- Official `eegprep` derivatives: 20 subjects × (`.fdt` + `.set`) only; README preprocessing is 1–10 Hz zero-phase bandpass, response-locked `[-0.2,0.6] s` epoching, common-average, ICA cleaning — **not continuous trigger-resolved corrected EEG** and unsuitable for 16-s histories/standard artifact gates. `fmriprep` derivatives present (353 files) but do not solve EEG/continuous-history/T1w/reference blockers.

## Main task events
- 119 raw event TSVs; event columns: `onset, duration, trial_type, response_time, dots_difference, stim_side, choice_accuracy, confidence, response_time2`.
- Rows per run min/median/max: **[38, 48, 48]**; trial types: `act`, `obs`, `act-bad`, `obs-bad` with confidence/response variables — event-related speeded discrimination/confidence task, not a fixed 20-s rest/task block design.

## Fallback conclusion and blockers
`DS002158_METADATA_ONLY_REASSESSMENT_NOT_QUALIFIED_NO_SIGNAL_PAYLOAD_AUTHORIZED`. Blockers: no simultaneous rest EEG; incompatible epoched/filtered/ICA eegprep derivatives; raw main EEG needs new preprocessing/artifact/BCG/trigger QC and signal payload; 2 raw EEG–BOLD run pairing conflicts (117 exact paired labels); T1w NIfTI absent; reference/montage sidecars missing; event-related variable task not block MIpre; release ~460 GB. No fallback signal payload acquired; any future ds002158 payload gate requires separate explicit authorization and protocol resolution of these blockers.
