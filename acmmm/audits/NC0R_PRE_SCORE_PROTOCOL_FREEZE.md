# NC-0R Pre-Score Protocol Freeze

- **Date:** 2026-12-16
- **Branch:** `codex/acmmm-mm11`
- **Status:** FROZEN BEFORE NC-0R REAL-DATA SCORING
- **Implementation:** `acmmm/qa/nc0_complementarity.py`, `acmmm/qa/nc0r_preprocessing.py`, `acmmm/qa/nc0r_runner.py`
- **Tests:** `acmmm/tests/test_nc0_complementarity.py`

## 1. Frozen Endpoints & Behavioral History

- **Primary Target:** `vtc_c320` — unsmoothed trial-level Esterman et al. (2013) VTC computed with `CPT_withinSubject1_v2.m` comment-intended `RTCutOff = [560.0, 320.0]` ms, averaged over `[tr_times[k], tr_times[k+20])` (`STARTS = (5, 25, 45, 65, 85, 105, 125, 145, 165)`).
- **Mandatory Sensitivities:**
  1. `vtc_c1120` (`RTCutOff = [560.0, 1120.0]` ms, literal MATLAB line 643 expression).
  2. `vtc_c320_fwhm9` (`FWHM = 9` trials Gaussian-smoothed VTC, `sigma = 9 / (2 * sqrt(2 * ln(2)))`, edge-renormalized).
- **Strictly Causal Behavioral History (`beh`, 8-D):** Uses ONLY trials with `S245 < tr_times[k]` (`has_prev_win`, `prev_go_hit_rate`, `prev_mean_rt_s`, `prev_sd_rt_s`, `prev_causal_vtc`, `within_run_pos/8`, `is_run2`, `n_trials/50`). Zero future RTs, zero future run-level normalization, zero future interpolation.

## 2. Frozen Offline fMRI ROI Preprocessing & Caches

- **ROI Contract (`fmri`, 445-D):** Extract `445`-ROI timeseries (`common_roi_mask`) from `desc-preproc_bold.nii.gz` in `MNI152NLin2009cAsym_res-02`, verify raw `[k, k+20)` parity against `mm5c_cpu_features_private.npz` (`< 1e-3`), apply per-run `% signal change` across `190` TRs, regress `[intercept, 6 DCT cosines (0.008 Hz), 6-DOF motion]` via OLS, and average over `[k, k+20)`.
- **Explicit Scope:** Offline contemporaneous behavioral estimation (not prospective within-run prediction).
- **Versioned Caches:** `nc0r_beh_targets_v2_private.npz` (`nc0r_beh_v2`) and `nc0r_roi_psc_detrended_v1_private.npz` (`nc0r_roi_psc_cos_mot_v1`), SHA-256 bound to `mm5c_cpu_features_private.npz`.

## 3. Frozen 12-Model Hierarchy, Inner CV & Progression Gate

- **Models:** `B0`, `B1_beh`, `B2_nuis`, `N1_eeg` (`285`-D), `N2_fmri` (`445`-D), `N3_fusion` (`285+445`), `C1_beh_eeg`, `C2_beh_fmri`, `C3_beh_fusion`, `F1_nuis_eeg`, `F2_nuis_fmri`, `F3_nuis_fusion`.
- **Regularization & Inner CV:** Independent `LAMBDA_GRID` `(1e-2..1e4)` per semantic block (`7^1..7^4`), train-only `StandardScaler`, conservative max-penalty tie-breaking. Within-subject run-disjoint requires valid 3-fold contiguous inner splits with `>= 4` training observations in every inner fold (`n_obs >= 6` in both runs, excluding `sub-007` [`2`/`4`]).
- **Cohorts:** `primary_7` (`111` windows, excludes `sub-006`) and `sensitivity_8` (`127` windows).
- **Scientific Decision Gate (`vtc_c320`, `primary_7`, LOSO macro MSE):**
  - **PASS** iff BOTH:
    1. `N3_fusion < min(B0, N1_eeg, N2_fmri)` with `R²_macro` gain `>= 0.01` OR wins `>= 5/7` vs best unimodal (`N1_eeg`/`N2_fmri`), AND
    2. `F3_nuis_fusion < min(B2_nuis, F1_nuis_eeg, F2_nuis_fmri)` with `R²_macro` gain `>= 0.01` OR wins `>= 5/7` vs best unimodal (`F1_nuis_eeg`/`F2_nuis_fmri`).
  - Otherwise **NEGATIVE**. Do NOT run Task D regardless of outcome.
