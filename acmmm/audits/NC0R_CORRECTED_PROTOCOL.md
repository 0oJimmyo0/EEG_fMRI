# NC-0R Corrected Protocol (Pending Researcher Review)

- **Date:** 2026-12-16
- **Status:** PROPOSED PROTOCOL FOR RESEARCHER APPROVAL (NO REAL-DATA SCORING RUN)
- **Audit Basis:** [NC_0_IMPLEMENTATION_FIDELITY_AUDIT.md](NC_0_IMPLEMENTATION_FIDELITY_AUDIT.md)

## 1. Unresolved Scientific Choices Requiring Researcher Approval

1. **MATLAB RT Assignment Cutoff (`cutoff_mode`):**
   - Option A (Recommended): `"comment_320"` (`RTCutOff = [560, 320]` ms, matching `70%`/`40%` coherence comments in `CPT_withinSubject1_v2.m` and Esterman et al., 2013).
   - Option B: `"literal_1120"` (`RTCutOff = [560, 1120]` ms, literal line 643 code).
2. **VTC Temporal Smoothing (`smooth_fwhm_trials`):**
   - Option A: Unsmoothed trial VTC averaged over 40-s (`~50`-trial) windows.
   - Option B: `FWHM = 9` trials (`sigma ≈ 3.822` trials) Gaussian-smoothed VTC per Esterman et al. (2013).
3. **fMRI ROI Preprocessing Contract (`445`-ROI common support):**
   - Option A (Offline / LOSO & Run-Disjoint): Per-run `% signal change` (`100 * (x - mu_run) / mu_run`) + within-run nuisance/drift regression (`cosine_*` + 6-DOF motion from `desc-confounds_timeseries.tsv`) before `[k, k+20)` windowing.
   - Option B (Causal / Prospective): Per-run `% signal change` relative to pre-task baseline `TR[0:5]` (`0–10 s`) only.
4. **Within-Subject Run-Disjoint Calibration Support:**
   - Enforce `min_run_windows >= 5` in both `run-1` and `run-2` (excludes `sub-007` [`2`/`4` windows] from within-subject run-disjoint while retaining `sub-007` in LOSO).

## 2. Corrected Baseline & Model Specification (`12` Matched Models)

All models evaluate on the exact same matched eligible samples (`primary_7`: `111` windows; `sensitivity_8`: `127` windows), with train-only `StandardScaler`, train-only bounded joint block-ridge regularization (`LAMBDA_GRID`), and conservative max-penalty tie-breaking:

- **Non-Neural References:**
  - `B0`: Constant (train-fold mean)
  - `B1_beh`: Behavioral history + timing (`has_prev_win`, `prev_win_y`, `within_run_pos/8`, `is_run2`, `n_trials/50`)
  - `B2_nuis`: `B1_beh` + physiological/motion nuisances (`motion` `18`-D + `ecg` `7`-D = `25`-D)
- **Neural-Only References:**
  - `N1_eeg`: Conventional EEG (`285`-D)
  - `N2_fmri`: Corrected ROI (`445`-D)
  - `N3_fusion`: Neural fusion (`285`-D EEG + `445`-D ROI)
- **Behavior-Conditioned Neural Prediction:**
  - `C1_beh_eeg`: `B1_beh` + EEG (`285`-D)
  - `C2_beh_fmri`: `B1_beh` + ROI (`445`-D)
  - `C3_beh_fusion`: `B1_beh` + EEG (`285`-D) + ROI (`445`-D)
- **Nuisance-Conditioned Neural Prediction:**
  - `F1_nuis_eeg`: `B2_nuis` + EEG (`285`-D)
  - `F2_nuis_fmri`: `B2_nuis` + ROI (`445`-D)
  - `F3_nuis_fusion`: `B2_nuis` + EEG (`285`-D) + ROI (`445`-D)

## 3. Corrected Progression Gate (`NC-0R -> Task D`)

Gate strictly on the primary endpoint (`vtc_mean`, `primary_7`, LOSO participant-macro MSE):
- **Neural Complementarity:** `N3_fusion < min(N1_eeg, N2_fmri, B0)` AND **Conditioned Complementarity:** `F3_nuis_fusion < min(B2_nuis, F1_nuis_eeg, F2_nuis_fmri)` (or `C3_beh_fusion < min(B1_beh, C1_beh_eeg, C2_beh_fmri)`), with `R²_macro` gain `>= 0.01` or per-subject wins in `>= 5/7` subjects.
- Versioned behavioral cache identity: `nc0r_beh_targets_v2_private.npz` (never overwriting historical `nc0_beh_targets_private.npz`).
