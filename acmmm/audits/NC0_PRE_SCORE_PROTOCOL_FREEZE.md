# NC-0 Pre-Score Protocol Freeze: Functional Complementarity Feasibility

- **Date:** 2026-12-16
- **Branch:** `codex/acmmm-mm11`
- **Status:** FROZEN BEFORE TASK C / TASK D SCORING
- **Policy:** Reuse only the existing 8 `ds006040` v1.0.2 development participants (`sub-001`, `sub-002`, `sub-004`–`sub-009`) and existing cached features (`mm5c_cpu_features_private.npz`, `mm5c_gpu_native_tokens_private.npz`). Zero new downloads, zero GPU allocation, zero new checkpoints.

## 1. Task B Behavioral Endpoint Qualification Summary

1. **Available Behavioral Logs:**
   - `raw/derivatives/sub-{001,002,004..009}/beh/` contains `sub-XXX_task-GRADON_run-1_beh.tsv` and `sub-XXX_task-GRADON_run-2_beh.tsv` (`16` runs total, `450` trials per run; `ImgType=6` Go = `336/450` [74.7%], `ImgType=16` No-Go = `114/450` [25.3%]; `RT` in ms, `FrameC` in `1..16` at 50 ms/frame).
   - `IMGRADON` runs have no `_beh.tsv` files in `derivatives/beh/` and are therefore **ineligible** for NC-0 behavioral prediction.
2. **Exact Hardware Synchronization:**
   - Each `GRADON` EEG `.set` file contains `190` `TR` markers (`2.0 s` TR) and `450` `S245` trial-onset markers (`0.801 s` per trial; `sub-008 run-2` has `449` `S245` markers with 1 missed trigger at index `200`, gap `1.6016 s`, cleanly interpolated by median trial step).
   - `S245[0] - TR[0]` varies across runs from `-1.314 s` (`sub-005 run-1`) to `+4.931 s` (`sub-006 run-1`). Behavioral trials are aligned to each 40-s window `[tr_times[k], tr_times[k+20])` (`STARTS = (5, 25, 45, 65, 85, 105, 125, 145, 165)`) using exact `S245` onset times.
   - All `127` zero-NaN `GRADON` windows in `mm5c_cpu_features_private.npz` contain `36–50` trials (`min_trials >= 36`).

## 2. Frozen Endpoints & Cohort Eligibility

1. **RT Cleaning & Assignment:**
   - Collect button presses (`RT > 0`) in run-relative ms: `(Trial - 1) * 800.0 + RT`.
   - Deduplicate key-hold/bounce repeats `< 150 ms` after the preceding press.
   - Assign presses in `[0, 150) ms` of trial `t` to trial `t - 1` (`RT = 800 + rt`) if `t > 1` and trial `t - 1` has no assigned press; otherwise assign to trial `t`.
2. **Primary Endpoint (`VTC_mean`):**
   - On responded Go (`ImgType == 6`) trials within each run, compute run `mu_rt` and `sd_rt`, linearly interpolate missing trials across `0..449`, and compute `VTC(t) = |RT_interp(t) - mu_rt| / sd_rt` (Esterman et al., 2013).
   - Window target `y_vtc[w]` = mean `VTC(t)` over trials whose `S245` onset falls in `[tr_times[k], tr_times[k+20])`.
3. **Secondary Sensitivity Endpoints:**
   - `go_hit_rate`: fraction of Go (`ImgType == 6`) trials in `[tr_times[k], tr_times[k+20])` with an assigned response.
   - `log_sd_rt`: `log(SD(RT_go_valid))` within `[tr_times[k], tr_times[k+20])` (no run-level z-scoring).
4. **Cohort Policy:**
   - **Primary Cohort (`7` subjects, `111` windows):** `sub-001, sub-002, sub-004, sub-005, sub-007, sub-008, sub-009`. Excludes `sub-006` (`16` windows) due to severe behavioral non-compliance (`35.1%`/`36.6%` Go response rate vs `68.5%–98.2%` for the other 7 subjects; `min_go_resp = 10` per window).
   - **Sensitivity Cohort (`8` subjects, `127` windows):** Includes `sub-006` as a prespecified robustness check.

## 3. Nested Models, Evaluation Protocol & Progression Gate

1. **Nested Model Hierarchy (`M0`–`M5`):**
   - `M0`: Constant (training-fold mean of `y`).
   - `M1`: Behavioral history + run/timing (`has_prev_win`, `prev_win_y` [`0` when absent], `within_run_pos / 8.0`, `is_run2`, `n_trials_in_win / 50.0`).
   - `M2`: `M1` + physiological/head-motion nuisances (`motion_nuisance` [24-D] + `ecg_nuisance` [6-D]).
   - `M3`: `M2` + conventional EEG (`log_band_power_plus_covariance` [247-D]).
   - `M4`: `M2` + conventional fMRI (`roi_common_lag0` [445-D]).
   - `M5`: `M2` + conventional EEG + conventional fMRI (`247 + 445 = 692-D`).
2. **Cross-Validation & Regularization:**
   - **Primary CV:** Participant-held-out LOSO (`7` folds primary; `8` folds sensitivity).
   - **Secondary CV:** Complete-run-disjoint within-participant (`run-1` <-> `run-2`, `2` folds per subject, averaged within subject then macro-averaged across subjects).
   - **Preprocessing & Fitting:** Train-only `StandardScaler` per fold. Ridge / block-regularized ridge with penalty grid `{1e-2, 1e-1, 1, 10, 100, 1000, 10000}` selected strictly inside the training fold (inner LOSO for primary; inner 3-fold contiguous blocked CV on the training run for within-participant). For `M5`, allow separate block penalties `(lambda_eeg, lambda_fmri)` over the same grid while sharing the nuisance/history penalty `lambda_base` selected in `M2` (or jointly over a compact grid) strictly within the training fold.
   - **Primary Metric:** Participant-macro MSE (lower is better). Secondary descriptive metrics: participant-macro Pearson `r` and `R^2_macro = 1 - MSE_macro / MSE_M0_macro`.
3. **Progression Gate (Task C -> Task D):**
   - Proceed to Task D (globally pooled `CBraMod` `enc`/`proj`/`rand` and `SwiFT` `pre`/`rand` comparison on the exact same eligible samples and protocol) **only if** `M5` improves participant-macro LOSO MSE over **all** of `M2`, `M3`, and `M4` (`MSE(M5) < min(MSE(M2), MSE(M3), MSE(M4))`) with `R^2` gain `>= 0.01` over `min(MSE(M2), MSE(M3), MSE(M4))` (or per-subject MSE improvement over `min(M3, M4)` in at least `5/7` subjects).
   - Otherwise, record `TASK C NEGATIVE / NO COMPLEMENTARITY GAIN` and skip Task D unless a prespecified secondary endpoint passes the same gate.
