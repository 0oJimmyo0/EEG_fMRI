# ICME-R11E Task 2 — ds002158 Metadata Audit (No Signal Payload)

**Source pin:** OpenNeuro ds002158 v1.0.2, DOI `10.18112/openneuro.ds002158.v1.0.2`, CC0; provider tags verified.

## TR reconciliation
- Actual raw main BOLD headers and sidecars: **TR = 1.28 s** (118 runs; shape classes `{(108, 108, 64, 375): 6, (108, 108, 64, 373): 108, (108, 108, 64, 371): 4}`; pixdim TR `{1.28: 118}`).
- NeuroSync-Bench reports 1.28 s; historical P7A0 matrix entry 2.0 s was erroneous. **Resolved to 1.28 s.**

## Provider inventory / metadata audit
- Inventory: 1,340 files, 459,937,925,722 B (not acquired).
- Raw main: **117 non-rejected EEG runs**, **118 BOLD runs**, 118 raw event files; two rejected EEG runs and one rejected BOLD run are under `rejected/` subdirs.
- Raw EEG VHDR across non-rejected runs: 64 channels, 5000 Hz (`SamplingInterval=200 µs`), INT16 binary, identical 64 labels, exact standard-19 indices `[0,1,10,2,16,3,11,12,4,17,5,13,14,6,18,7,15,8,9]`, ECG index 31; **all channel reference fields blank**; no `task-main_eeg.json`/`channels.tsv`; reference electrode unresolved (explicit average-reference harmonization for R11E; limitation disclosed).
- R128 markers: 119 raw VMRK files; median spacing 6400 samples =1.28 s; counts 373 (108), 375 (6), 371 (4), 285 (1); five runs have jitter ±1–7 samples around 6400; one run has severe marker loss (285 vs373). Event onsets align to first R128 marker (S12 stimulus cross-check).
- Raw main BOLD: 108×108×64 volumes, 1.9907×1.9907×2 mm, nvol 373/375/371; matching fMRIPrep preproc nvol.
- fMRIPrep derivatives: **118 normalized preproc.nii** files, shape **121×145×121×nvol**, **1.5 mm** voxels (float32, sform/qform 4; single affine grid), events.tsv118 and headmove.txt117; **0 transform files and 0 confound TSV/WM/CSF/cosine files** in provider inventory; headmove.txt is 6-column motion proxy (rows=nvol), no documented column units/source. fMRIPrep normalized derivatives are usable as preprocessed BOLD with reduced nuisance controls, not full paper fMRIPrep confound regression.
- T1w NIfTI files: **0** (19 JSON sidecars only); no task-main_eeg.json/channels.tsv; README/preprocessing official eegprep is 1–10 Hz epoched response-locked, not used for 16-s histories.
- Event metadata: act/obs/act-bad/obs-bad, ~48 trials/run; event-related speeded discrimination/confidence task.

## Strict metadata pairing
- **111 strict metadata-eligible main runs across 20 participants** (require nonrejected raw EEG+BOLD, matching fMRIPrep preproc/events/headmove, R128 count==BOLD nvol==fp nvol, headmove rows==nvol, complete final trigger epoch).
- Exclusions relative to 118 BOLD: one missing/mislabeled raw EEG run label, two rejected raw EEG runs, one marker-loss/missing-preproc run, and three runs with incomplete final R128 trigger epoch (plus unmatched/rejected BOLD runs); public JSON lists aggregate records only and private metadata retains identifiers.
- No response-epoched EEG will be used; pilots require continuous raw EEG preprocessing.
