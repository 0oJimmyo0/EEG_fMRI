# ICME-R11B External Technical Protocol — Version 1.0 (FROZEN)

**Status:** `FROZEN_BEFORE_PILOT_SIGNAL_PAYLOAD_ACCESS` (2026-12-23).
**Dataset:** OpenNeuro `ds002725` v1.0.0, snapshot commit `ee0e53a63685c3f9c55aedfee1a89456f64412cc`, DOI `10.18112/openneuro.ds002725.v1.0.0`, CC0. **Task:** `classicalMusic` only. **Framing:** task-conditioned music-listening simultaneous EEG-fMRI external extension, **not** resting-state; shared music stimuli disclosed.
**Machine-readable freeze:** `R11B_FROZEN_CONFIG.json`; hashes in `R11B_FREEZE_MANIFEST.json`. This freezes all thresholds, alignment/dummy handling, eligibility, exclusion, roles, fallback and resources **before any EDF/BOLD/T1w signal payload is acquired**.

## 1. Scope and source-driven references
- Selective acquisition only for `classicalMusic`: EDF + BOLD + T1w + BIDS sidecars/events per selected participant; no stimuli WAV acquisition; no author contact or restricted access.
- Official implementations pinned: MNE-Python **1.13.2** task-local install (`remove_fmri_gradient_artifact` / `GradientRemover` AAS, Allen et al. 2000; `find_ecg_events`; `compute_proj_ecg`; `Raw.resample`; `read_raw_edf`; `mne.filter.filter_data`), source hash `mne/preprocessing/_fmri_gradient.py = 0103f5ee...` matching prior P7A2 manifest; SimpleITK **2.5.7** (R8 registration/motion); nilearn **0.12.1** (`NiftiMapsMasker`, `spm_hrf`); MNE/scipy/nibabel versions recorded at runtime. Reuse verified R8/R9B registration, motion, DiFuMo-64 and support logic read-only where compatible.
- No scientific prediction, representation extraction, model fitting, outcome inspection or R12 execution.

## 2. Participants, pilots, roles and fallback
- **Pilots (2):** deterministic sort by `SHA256("icme-r11b-pilot|20261223|" + participant_id)`; first two → private participant map with public aliases `ds002725_pilot_A/B`. Pilots are **permanently excluded from evaluation**; they may enter **training-core only** if eligible and prospectively declared here. **Both pilots must pass every mandatory gate** for automatic Task 4 cohort preparation. No replacement pilots and no post-outcome selection.
- **Role freeze after eligibility:** sort eligible participants by `SHA256("icme-r11b-role|20261223|" + participant_id)`; first 10 = training-core (including eligible pilots); remaining = untouched evaluation; participant-disjoint. Require **≥20 eligible**, **10 training-core**, **≥10 untouched evaluation**; if not met, report smaller-cohort feasibility separately and do not relax gates.
- **Pilot failure:** preserve evidence, stop ds002725 qualification, and assess ds002338/other immediately accessible alternatives separately without relaxed gates.
- **Priority:** `classicalMusic` predeclared; other tasks/washout are not fallbacks for pilots.

## 3. Alignment, dummy volumes and synchronization
- Validate EDF + events for each pilot run: scanner TTL code **10** only; strictly increasing unique triggers; spacing **2000 ± 1 sample at 1000 Hz**; nTTL ≥ 900; all within EDF duration. Code 47 relay is forbidden for volume indexing.
- `d = BOLD_nvol − nTTL`, require `0 ≤ d ≤ 5`. Extra BOLD volumes without TTL are excluded from analysis. Determine leading `m` and trailing `d−m` split by a frozen raw gradient-envelope rule:
  - raw standard19 first-difference RMS in 0.1-s blocks, median across 19 channels;
  - baseline = median of first 0.5 s and last 0.5 s blocks; central = median of central 50% blocks; threshold = `sqrt(baseline × central)`; merge active gaps ≤0.5 s; longest active segment = scan artifact span;
  - test hypotheses `m ∈ 0..d`: scan onset = `first_ttl − m×TR`, scan end = `last_ttl + TR + (d−m)×TR`; require scan duration = `BOLD_nvol×TR` within ±0.5 s and both edge residuals ≤0.5 s; **require unique m**.
  - If ambiguous/inconsistent → **FAIL** alignment (no mapping). Effective analyzed BOLD volumes = `m .. m+nTTL−1` (nTTL volumes); trim BOLD before motion correction. Extra leading/trailing volumes are never used as targets.
- Resample trigger mapping: 1000→200 Hz triggers at `round(sample/5)` within **≤2.5 ms**; TR spacing 400±1 samples.

## 4. EEG cleaning, artifact QC and neural preservation
1. **Load/units:** EDF via MNE 1.13.2; verify 47 signals, 1000 Hz, physical dimension `uV`, 31 EEG + ECG + 14 behavior + `Status`. Standard-19 EDF zero-based indices `[0,1,10,2,16,3,11,12,4,17,5,13,14,6,18,7,15,8,9]`; hardware reference FCz preserved (no re-reference/average reference/interpolation). ECG index 31.
2. **Gradient AAS:** MNE 1.13.2 `GradientRemover` AAS, **window=(32,32)**, `tr_tol=1` sample, at native 1000 Hz on all **46 non-Status channels**. Crop to corrected interior `[trigger[32], trigger[nTTL−32])`; edges uncorrected and excluded.
3. **Resampling:** official `Raw.resample(200.0, method='fft', npad='auto', window='auto', pad='auto', n_jobs=1)` on the 46 cropped channels; verify trigger map residual ≤2.5 ms and deterministic repeat.
4. **ECG/QRS:** winsorize gradient-corrected ECG at median ±8×1.4826×MAD for detection; official `find_ecg_events(..., ch_name='ECG', tstart=0, l_freq=5, h_freq=35, qrs_threshold='auto', filter_length='10s', reject_by_annotation=False)`; refractory dedup `<0.25 s` keeping largest \|5–35 Hz ECG\|; gates: ≥2 retained beats, average pulse 40–160 bpm, no RR<0.25 s; record detected/retained/dropped.
5. **BCG:** official `compute_proj_ecg` SSP rank-2 with frozen P7A2R parameters (`n_eeg=2, tmin=-0.2, tmax=0.4, l_freq=1, h_freq=35, ecg_l_freq=5, ecg_h_freq=35, average=True, avg_ref=False, no_proj=True, reject=None, filter_length='10s', n_jobs=1`) on the 31-EEG+ECG cleaned crop; apply projectors to 31 EEG; retain standard19. Behavior channels are not BCG-projected.
6. **Mandatory artifact gates:** gradient template residual ratio on cleaned standard19 1–15 Hz **≤0.10**; BCG matched-domain QRS-template residual ratio (1–35 Hz, epochs −0.2..0.4 s) **≤0.30**; INPS harmonic power ratio **≥4.0**; alpha overlap ratio report-only (<0.75 flagged).
7. **Channel/neural QC:** cleaned standard19 1–15 Hz finite; channel std >1e-9 uV; RMS ≤ median+6×IQR; any bad required-19 channel fails; median unfiltered cleaned std in 1–500 uV; all 5 neural band powers finite >0. No interpolation.
8. **Pre-pilot synthetic qualification:** before signal payload access, deterministic synthetic fixtures (seeds 3101–3102) test AAS+BCG pipeline; gates: gradient template residual ≤0.10, BCG residual ≤0.30, INPS ≥4.0, narrowband neural retention 0.95–1.05, broadband 0.90–1.05. Failure blocks payload acquisition.

## 5. Contamination, support and budgets
- Frame k target `[t_k, t_k+400)` at 200 Hz; 16-s history `[t_k−3200, t_k)`. Frame RMS = mean across standard19 of 1–15 Hz cleaned sample RMS over target frame; outlier threshold median+6×IQR; direct outlier frames; SPM double-gamma HRF (`nilearn 0.12.1 spm_hrf(t_r=2.0, oversampling=50, time_length=32.0, onset=0.0)`) causal convolution of direct outliers; `contaminated = direct | conv>0`.
- Valid frame requires sync pass, channel QC pass, entire target frame + history inside corrected cropped run, target frame not contaminated, and neither target nor history overlaps contaminated frames. Contiguous support = longest consecutive valid frames; no concatenation.
- **Mandatory pilot gate:** B360 N3 support **≥120 valid contiguous frames**. B720 (240) and B1440 (480) are reported optional budgets (requested if feasible; no silent requirement relaxation).

## 6. Spatial registration and DiFuMo-64 targets
- Trim BOLD to trigger-mapped analyzed volumes before motion correction. SimpleITK 2.5.7 rigid motion correction to first analyzed volume with frozen R8/R9B parameters; QC max rotation <10°, max translation <10 mm, ≥95% volumes correlation degradation ≤0.02.
- Direct mean motion-corrected EPI → frozen R8 MNI152 2 mm template via R8/R9B rigid+affine+B-spline; QC thresholds as frozen in config; **no SDC** (no fieldmaps released) and **no slice-timing interpolation** (no SliceTiming); disclose limitations.
- DiFuMo-64 extraction with nilearn 0.12.1 `NiftiMapsMasker` frozen settings; targets finite, 0 zero-variance ROIs; independent direct `pinv(Mmask) @ Y_mask` LS recompute relative Frobenius ≤1e-4 and max abs ≤1e-3 max\|saved\|; coordinate equivalence <1e-3.

## 7. Task-conditioned nuisance and shared-stimulus controls (frozen for future analysis)
- Nuisance matrix per run (target-side OLS, no EEG features/outcomes): 12 trial-start boxcars from code 768 (partition to next trial start/run end) convolved with SPM HRF + temporal derivative (24 cols); 4 behavioral channels `ft_valance, ft_arousal, ft_x, ft_y` (standardized/centered; nonfinite fails validation); motion 6 params + derivatives + squares + squared derivatives (24 cols); intercept + linear + quadratic (3 cols). Residualize all 64 DiFuMo targets; store raw/residualized targets and nuisance matrix privately; record rank, in-sample R² and residual closure.
- Frozen temporal-specificity controls for future scientific stage: within-run cyclic shifts at 30 and 60 frames preserving trial nuisance timing/autocorrelation; cross-participant stimulus-matched null preserving shared trial/music timing while breaking individual coupling; stimulus/trial-only baseline; no outcome-based lag selection.

## 8. Resources, privacy and STOP
- Caps: payload ≤25 GB; private storage ≤60 GB; CPU ≤100 core-hours; ≤8 workers (≤4 while concurrent R11 runs); RAM ≤48 GB; GPU 0. All attempts/failures preserved privately.
- Public artifacts only aggregate/alias-level; no participant IDs, private paths/hashes/caches, raw signals/credentials. Commit/push verified public-safe milestones; never merge branches. **STOP after ICME-R11B; no R12.**
