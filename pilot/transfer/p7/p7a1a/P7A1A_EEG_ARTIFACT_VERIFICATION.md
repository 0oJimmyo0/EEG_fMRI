# P7-A1a — EEG Artifact Correction, Units and Resampling Verification

Status: **completed technical verification; hard EEG failures present → final decision `TECHNICAL_NO_GO`.** Frozen pre-payload protocol/config/source-audit hashes are preserved in `P7A1A_SOURCE_MANIFEST.json`. Official MNE-Python 1.13.2 implementations in a task-local isolated environment were used; AMRI/Liu-2012 was source-audited but not runnable because MATLAB/EEGLAB/runica/MEX were unavailable (documented in `P7A1A_PREPROCESSING_SOURCE_AUDIT.md`). No ordinary-filter substitute was used for gradient/BCG correction.

## 1. Implementation amendments and governance caveat

- **Amendment V1 (implementation repairs, no threshold/budget change):** recorded `compute_proj_eog` tuple return; fixed variable-name defect; explicitly passed all 32 channels to official AAS so EOG/ECG were gradient-corrected (MNE `picks=None` selected only EEG channels); cropped uncorrected first/last-4-TR edge epochs before downstream operations; trimmed boundary QRS events that could not be enclosed by the official PCA-OBS window. Failed attempt logs preserved privately and counted in resources.
- **Amendment V2 (post-payload diagnostic BCG implementation replacement, no threshold change):** frozen v1 used `apply_pca_obs(n_components=4)`, whose predeclared synthetic fixture failed neural-tone retention (~0.345 < 0.95; retained signal loss) while reducing cardiac template ratio (~0.144). V2 used official `compute_proj_ecg` ECG-guided rank-1 SSP (`n_eeg=1`) because it passed all seven synthetic fixtures (cardiac ratio 0.023, neural retention 0.998). **V2 had no separate fresh researcher authorization after payload access**; the pre-payload v1 protocol remains authoritative, and V1/V2 are recorded deviations, not authorized method approvals. No post-outcome V3 tuning was applied.

## 2. Raw channel/unit/sampling audit and resampling

- All three runs: MNE BrainVision read at **5000 Hz**, exactly 32 channels in frozen order (30 EEG + EOG + ECG), all raw values finite, INT_16, 0.5 µV/LSB resolution, file-size-derived sample count equals MNE count; required 19 exact standard channel names present. No re-reference or missing-channel interpolation was performed.
- R128 markers: 286/286/286 in all runs; direct `.vmrk` parse and MNE annotations match with maximum sample difference 0. Trigger/mapping details are in `P7A1A_SYNCHRONIZATION_VERIFICATION.md`.
- **Anti-aliased 5000→200 Hz conversion:** synthetic 10 Hz passband amplitude error `1.265e-5` (≤0.01), aliased 150 Hz→50 Hz stopband ratio `1.006e-5` (<0.001), repeated conversion bitwise identical (`True`), unit V→µV relative error `0.0` (<1e-9). Real resampled cropped records: 116760/116760/116759 samples; all finite; trigger-time mapping residual max 0/0/2.4 ms (≤2.5 ms); no silent interpolation; trigger spacing at 200 Hz 420 samples (one 419-sample interval in pilot_C reflecting 10499-sample jitter).
- **Private cleaned-output unit contract:** after independent verification detected that the v12 private staging `.npz` arrays had been stored in SI volts rather than microvolts, the save statement was fixed to `V × 10^6` µV (Amendment V1 §4), the full three-run processing was rerun fresh as v13, and the v12 attempt/logs were preserved/counted as a failed verification attempt. Independent verification recomputed channel QC from the final private cleaned arrays in microvolts and matched the JSON metrics exactly. All in-memory/JSON/report diagnostics were already converted once to µV; no algorithm/metric changed.
- All seven predeclared synthetic fixtures pass under the V2 code path (`P7A1A_SYNTHETIC_SUMMARY.json`): gradient residual ratio `7.12e-17` with neural slope `1.0`; BCG residual ratio `0.02297` with retention `0.99760`; QRS count/pulse error 0/1.67%; EOG blink reduction `0.99902` with neural retention `0.99977`; resampling/unit checks; spatial centroid error `0.000575` voxel; DiFuMo-64 synthetic ordered recovery relative error `9.04e-7`. Under frozen v1, the BCG fixture failed neural retention as recorded in V1/V2 amendments.

## 3. Real-data artifact results (per public pilot run)

### 3.1 Gradient AAS (immutable criterion: template RMS ratio post/pre ≤0.10)

| Run | Pre template RMS (µV, 30 EEG) | Post template RMS (µV) | Ratio | Criterion |
|---|---:|---:|---:|---|
| pilot_A | 1243.078 | 0.1596 | 0.000128 | PASS (≤0.10) |
| pilot_B | 1095.894 | 0.1547 | 0.000141 | PASS (≤0.10) |
| pilot_C | 1321.489 | 0.8880 | 0.000672 | PASS (≤0.10) |

All three pass with >3 orders of magnitude reduction (ratio 1.28e-4, 1.41e-4, 6.72e-4); interior corrected TRs checked = 278 each.

### 3.2 ECG/QRS detection (immutable range 40–160 BPM, ≥2 beats)

| Run | Detected events | Avg pulse (BPM) | RR min/median/max (s) | Retained for OBS | Criterion |
|---|---:|---:|---|---:|---|
| pilot_A | 539 | 55.4 | 0.005/1.145/2.345 | 539 | PASS (40–160) |
| pilot_B | 685 | 70.4 | 0.005/0.915/2.400 | 684 | PASS (40–160) |
| pilot_C | 857 | 88.1 | 0.005/0.665/2.225 | 857 | PASS (40–160) |

Average pulse is within 40–160 BPM in all runs. Exploratory diagnostic: minimum RR `0.005 s` in all runs indicates occasional duplicate/very-short QRS detections (with long RR max 2.2–2.4 s); this was not a predeclared gate beyond average pulse and is reported transparently.

### 3.3 Cardiac/BCG correction (immutable criterion: cardiac-locked evoked-template RMS ratio ≤0.30)

Method: V2 `mne.preprocessing.compute_proj_ecg` rank-1 ECG-guided SSP; evoked MNE epochs `[-0.4, 0.6] s`, baseline `[-0.4, -0.3] s`, 30 EEG channels. INPS is exploratory heart-rate harmonic power ratio (harmonics 1–5).

| Run | Pre RMS (µV) | Post RMS (µV) | Ratio post/pre | Projector explained var | Exploratory INPS | Criterion |
|---|---:|---:|---:|---:|---:|---|
| pilot_A | 16.845 | 8.568 | 0.5086 | 0.862 | 2.71 | **FAIL (>0.30)** |
| pilot_B | 10.001 | 5.801 | 0.5801 | 0.683 | 2.45 | **FAIL (>0.30)** |
| pilot_C | 12.102 | 7.840 | 0.6478 | 0.668 | 2.14 | **FAIL (>0.30)** |

**All three runs fail the immutable ≤0.30 cardiac criterion** (ratios 0.5086, 0.5801, 0.6478). This is a hard failure. Projector count is 1 per run; no average-reference projector was added. Under frozen v1, `apply_pca_obs(n_components=4)` reduced real cardiac template ratio ~0.209 on the first partial run but failed the predeclared synthetic neural-retention criterion (~0.345 < 0.95); thus neither frozen v1 nor documented V2 passes all required evidence.

### 3.4 Ocular SSP (synthetic gate only; real diagnostics exploratory)

| Run | Projectors | EOG events | EEG RMS ratio post/pre | Median |r(EOG,EEG)| before | Median after | Max after |
|---|---:|---:|---:|---:|---:|---:|
| pilot_A | 1 | 74 | 0.723 | 0.198 | 0.111 | 0.416 |
| pilot_B | 1 | 4 | 0.824 | 0.204 | 0.093 | 0.260 |
| pilot_C | 1 | 17 | 0.635 | 0.161 | 0.147 | 0.267 |

One EOG SSP projector was estimated and applied per run with `avg_ref=False`, no average-reference projector; synthetic blink reduction/retention pass. Real EOG–EEG median absolute correlation decreased in all runs; pilot_A retained max absolute correlation 0.416 on some channel, reported as a diagnostic (no real EOG threshold in frozen criteria). Real broadband RMS reductions (0.723/0.824/0.635) reflect blink/ocular removal; synthetic orthogonal-tone retention confirms the operator does not indiscriminately remove a non-ocular pattern in the controlled fixture.

### 3.5 Channel QC (immutable: all required 19 present and non-bad; no interpolation)

| Run | Channel RMS median (µV) | IQR (µV) | Threshold median+6×IQR (µV) | Bad channels | Flatline channels | Required-19 all good |
|---|---:|---:|---:|---:|---:|---|
| pilot_A | 8.14 | 6.32 | 46.03 | 0 | 0 | True |
| pilot_B | 13.18 | 17.54 | 118.44 | 1 | 1 | False |
| pilot_C | 13.83 | 8.56 | 65.20 | 0 | 0 | True |

**Pilot_B has 1 bad required-19 channel that is constant/flatline (`std=0`, RMS=0 µV) and fails required-19 channel QC. No interpolation/substitution was performed.** Pilot_A and pilot_C have all required-19 good, finite, non-flatline channels. All corrected arrays are finite.

### 3.6 Bad-interval / contamination QC (immutable rule; real summary)

Threshold from 1–15 Hz FIR sample RMS across 30 EEG channels averaged per TR frame, median+6×IQR; direct outlier binary convolved with official SPM HRF (`t_r=2.1`, oversampling 50, length 32 s, onset 0; positive bins 15 TR) and binarized; contaminated = direct OR HRF-convolved >0. QC was evaluated on gradient-corrected cropped interior frames (278 defined frames) to avoid uncorrected edge gradient poisoning; thresholds/frames/margins are summarized publicly without participant IDs.

| Run | Frame RMS threshold (µV) | Direct outlier frames | Contaminated frames | Frames invalid due 16-s window overlap |
|---|---:|---:|---:|---:|
| pilot_A | 16.51 | 5 | 23 | 43 |
| pilot_B | 26.71 | 4 | 23 | 43 |
| pilot_C | 17.02 | 1 | 6 | 13 |

Exact frame indices/intervals remain private; no threshold was changed. Contaminated frames and their 16-s-window overlap drive the support loss reported in `P7A1A_CONTIGUOUS_SUPPORT_REPORT.md`.

## 4. EEG acceptance summary

- Unit/sampling/channel/raw audit: **PASS** for channel layout/units/finite/sampling; **FAIL** required-19 non-bad channel QC because pilot_B has one flatline required-19 channel.
- Synthetic references: **PASS 7/7 under documented V2**, but frozen v1 synthetic BCG failed (recorded deviation).
- Gradient criterion: **PASS all three**.
- QRS average-pulse criterion: **PASS all three** (exploratory short-RR anomaly reported).
- Cardiac/BCG criterion: **FAIL all three** (>0.30).
- Support/other hard failures also present; final decision **`TECHNICAL_NO_GO`**. No attenuation/variance result is presented as scientific utility, and no model/target extraction occurred.
