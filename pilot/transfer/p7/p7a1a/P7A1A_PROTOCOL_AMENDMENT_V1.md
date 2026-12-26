# P7-A1a — Implementation Repair Ledger and Protocol Amendment V1 (No Threshold/Budget Change)

Status: **post-payload-access implementation bug repair record for P7-A1a, 2026-12-20 UTC.** The frozen pre-payload protocol/config remain preserved byte-identically (`P7A1A_FROZEN_PROTOCOL.md` SHA-256 `120ea5a8f375e0234d8539bbfad59af3ee3ac58b89f5fcf8fd3cf52551ef529a`; `P7A1A_CONFIG.json` SHA-256 `4ce5e61a35714914c4a2013469979501e9ac4d5a9e9be44f05a87ab60479c3a7`, recorded in private freeze receipt before payload transfer). This amendment records four implementation defects found on first processing attempts, their root causes, and minimal fixes. **No acceptance threshold, algorithm choice, budget, participant selection, resource cap, role boundary or scientific contract was changed.** Failed attempts/logs and private results are preserved.

## 1. Defects observed on first attempts

1. **MNE `compute_proj_eog` return type:** in MNE-Python 1.13.2 the function returns a tuple `(list_of_Projection, eog_events)` rather than a bare list; the initial wrapper passed the tuple to `raw.add_proj(...)` and failed (`ValueError: Only projs can be added`). No signal data were written for this failed attempt. **Fix:** unpack the official tuple as `projs, eog_events` (while handling either form defensively) and record EOG event count. No parameter changed.
2. **Variable-name bug:** support-loop referenced `qc["channels"]` instead of `ch_qc`. **Fix:** use the existing `ch_qc` dictionary. Failed attempt log preserved; no behavioral change.
3. **MNE gradient channel selection unexpectedly excluded EOG/ECG:** `remove_fmri_gradient_artifact(..., picks=None)` internally calls `_picks_to_idx(info, None, none="data", exclude="bads")`, which in MNE 1.13.2 returns only the 30 EEG channels for a mixed 30-EEG+EOG+ECG Raw object. Thus EOG and ECG were **not** gradient-corrected in the first partial processing attempt, causing residual gradient artifacts in ECG, false high-rate QRS detections (~122–123 detected events/min), degraded/wrong BCG PCA-OBS behavior (evoked cardiac template ratio >1.3), and unacceptable edge/QC behavior. **Fix:** pass the explicit frozen 32-channel list (`picks=EXPECTED32`, i.e., 30 EEG + EOG + ECG) so all channels receive the frozen MNE AAS correction. This matches the v1 protocol intent “all data channels / all 32 channels”; no AAS window/tolerance/method changed.
4. **MNE gradient edge epochs are uncorrected:** MNE `GradientRemover.get_tr_template` returns a zero template for TR index `n < 4` and `n >= n_tr - 4` (source lines 146–147), so the first/last 4 TR epochs remain detrended raw data containing uncorrected gradient artifact. In the initial partial run, feeding that uncorrected-edge record into full-record bad-interval/EOG/BCG operations caused edge samples to trigger the robust amplitude outlier rule and HRF convolution spreading (artificial exclusions at run edges) and could distort full-record bases. **Fix:** immediately after official AAS, crop to the contiguous corrected interior segment from TR index 4 start to the end of TR index `n_tr-5` (conservative end `min(event[n_tr-5] + median_spacing, event[n_tr-4])`), reset crop time origin to 0 for downstream resampling/QRS/OBS/EOG/QC, and map original R128 trigger times relative to crop start. Target-frame validity requires the entire 16-s pre-trigger window and target frame interval to lie inside the cropped corrected segment; original trigger/frame indices remain preserved for synchronization/support reporting. No threshold or exclusion definition changed.
5. **MNE `apply_pca_obs` boundary bug:** for one run, `_pca_obs` called `_fit_ecg_template` with a first QRS peak exactly half a median RR interval from the start of data (`a_peak_idx - pre_range - 1 == -1`), creating an empty slice (`ValueError: could not broadcast input array from shape (109,) into shape (0,)`). **Fix:** before calling official `apply_pca_obs`, deterministically drop boundary QRS events that cannot be fully enclosed by half the median RR window: leading events with sample index ≤ `round(median(RR)/2)` and trailing events with sample index + `round(median(RR)/2)` ≥ `n_samples`. Record detected vs retained QRS counts and dropped boundary count. The official function, `n_components=4`, and all parameters remain unchanged.

## 2. What did NOT change

- Dataset pin/selection rule/three participants/one rest run per participant/technical-pilot exposed role and permanent ineligibility for untouched evaluation.
- Payload allowlist (31 objects / 836,738,141 bytes) and checksums; all payload checksum/size pre/post checks passed independently before these repairs.
- Frozen preprocessing algorithm choices: MNE 1.13.2 AAS gradient correction, MNE anti-aliased 5000→200 Hz resampling, MNE EC G/QRS detection, MNE PCA-OBS BCG correction, MNE EOG SSP, MNE/nilearn bad-interval rule, units/no-reference-change/no-interpolation rules.
- All quantitative acceptance thresholds and decision rule:
  - gradient template RMS ratio ≤0.10;
  - cardiac evoked-template RMS ratio ≤0.30;
  - QRS average pulse 40–160 BPM;
  - channel bad rule median+6×IQR / flatline / nonfinite;
  - bad-interval rule 1–15 Hz RMS + median+6×IQR + SPM HRF convolution;
  - B720 support ≥240 contiguous/total frames per pilot run;
  - synthetic fixture thresholds;
  - resource caps (24 CPU-hours including failures, 0 GPU, ≤2 GB payload/source, ≤20 GB storage).
- No scientific fitting/scoring, model extraction, real DiMo target time series, EEG–BOLD association or cohort-wide acquisition.

## 3. Repaired implementation status

The repaired implementation is `pilot/transfer/p7/p7a1a/p7a1a_process_pilot.py` (v1.1 logic, cited in public verification report). Failed processing attempts and their logs remain private and are counted in `P7A1A_RESOURCE_LEDGER.md`. Fresh independent verification must validate the repaired implementation against synthetic fixtures and the final pilot summaries before closeout.

## 4. Post-verification unit-storage repair (no scientific/metric change)

Independent verification recomputed channel QC from the private cleaned 200-Hz staging arrays and detected that the saved `.npz` arrays (`eeg_uv`, `eog_uv`, `ecg_uv`) had been stored as raw MNE SI **volts** rather than the protocol-required microvolts (`V × 10^6`). All in-memory diagnostics, JSON metrics and reports had correctly converted once to microvolts; only the private staging archive units were wrong. The save statement was fixed to multiply by `1e6` and record `array_units="microvolts"`, and the full three-run processing was rerun fresh (`processing_v13`); the v12 run/logs/private arrays were preserved as a failed verification attempt and counted in the resource ledger. No algorithm, parameter, threshold, scientific metric or decision rule changed. Independent verification then recomputed cleaned-array channel QC in microvolts and matched the JSON metrics exactly.
