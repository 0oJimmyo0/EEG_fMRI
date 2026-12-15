# MM-4C Pre-Score Protocol Freeze

**Date:** 2026-12-15  
**Status:** FROZEN BEFORE DIAGNOSTIC EXECUTION (EXPLORATORY STAGE)  
**Scope:** Zero-download, CPU-only functional-observability and `N1` verification diagnostics on already cached `ds002725` v1.0.0 development features (`sub-01`, `sub-02`, `sub-04`, `K = 44` windows/subject).

---

## 1. Functional Endpoints & Label Semantics (Task B)
- Inspection of `ds002725` `events.tsv` and `events.json` confirms no musical stimulus IDs, condition labels, or audio waveforms are present (`trial_type == 768` marks generic trial starts).
- Independently defined, continuous behavioral functional targets available in `feeltrace_nuisance`:
  1. `valence`: 40-s window mean of `ft_valance` (`col 0`).
  2. `arousal`: 40-s window mean of `ft_arousal` (`col 1`).
- No discretization of continuous affect ratings.
- Prespecified nuisance/shortcut controls for functional endpoints:
  - `N1_tech`: `Motion` (`18-D`) + `ECG` (`7-D`) = `25-D`.
  - `Motor_cursor`: `ft_x` + `ft_y` (`cols 2, 3, 6, 7, 10, 11` of `feeltrace_nuisance`) = `6-D` joystick motor trajectory.
  - `TrialTiming`: `3-D`.

## 2. Task C — Functional Observability Protocol
- **Evaluated representations:**
  - EEG: `log_band_power` (`95-D`), `log_band_power_plus_covariance` (`285-D`), `CB_pretrained_enc_centered` (`200-D`), `CB_pretrained_proj_centered` (`200-D`), `CB_random_enc_centered` (`200-D`).
  - fMRI (`lag0` & `lag4s`): `ROI-450` (`450-D`), `SwiFT_pretrained` (`288-D`), `SwiFT_random` (`288-D`).
  - Shortcut references: `N1_tech`, `Motor_cursor`, `TrialTiming`, `N1_tech + Motor_cursor`.
- **Splits:** `loso_44` (`88 -> 44`) and `within_22` (`20 -> 22`, 2-window `80-s` purge).
- **Model & metrics:** Train-only standardizer, fixed `Ridge (alpha = 100.0)`; held-out Pearson `r` and standardized-target `MSE` (`1.0` = train-mean predictor baseline), plus cyclic-shift null (`43` / `21` shifts).

## 3. Task D — Functionally Grounded Correspondence Protocol
- **Alignment:** Unsupervised wrt labels — frozen `Ridge (alpha = 1.0)` trained on `(X, Y)` only (`N0`, `N1_tech y_only`, and `N1_tech + Motor_cursor y_only`).
- **Multi-positive relevance definition:** For each evaluation query `i`, gallery items `j` in the closest `25%` (`top 11/44` in `loso_44`, `top 5/22` in `within_22`) of standardized 2-D `(valence, arousal)` Euclidean distance are relevant.
- **Metrics:** Bidirectional **Mean Average Precision (`mAP`)** and **`Precision@5` (`P@5`)**, alongside exact `43`/`21` cyclic-shift nulls and shortcut-predictor baselines (`Motor_cursor`, `TrialTiming`).

## 4. Task E — `N1` Incremental EEG Verification Protocol
- Verify exact MM-4B `N1` LOSO `alpha = 100.0` (`nuis_only = 0.0823`, `nuis+eeg = 0.1133`, `delta_r = +0.0310`) per subject (`sub-01`, `sub-02`, `sub-04`) using `mean_roi_r`, `median_roi_r`, `MSE` (on train-standardized `ROI-450`), and `mean_roi_r2`.
- Compare against prespecified **block-aware ridge** (`alpha_nuis = 10.0` for `25-D` `N1`, `alpha_eeg = 300.0` for `285-D` `EEG`) in both `loso_44` and `within_blocked`.
