# NC-0 Implementation Fidelity Audit (`NC-0A`)

- **Date:** 2026-12-16
- **Branch / Reference HEAD:** `codex/acmmm-mm11` (`7133ec1cd98d3576eac2bd57dbf15bb0072970cd`)
- **Official Source Audited:**
  - `MoonBrainLab/GradCPT-Simultaneous-EEG-fMRI-DTI-Data` (`1f751e0d1a0154bf64a5951156a49a78453028d6`), specifically `experiement_code folder/ CPT_withinSubject1_v2.m`, `scripts/fmri/run_fmriprep.sh`
  - Dataset publication: *Scientific Data* (2026), DOI `10.1038/s41597-026-06616-6` (`ds006040` v1.0.2)
  - Upstream NC-0 / MM-5B-O / MM-5C scripts: `acmmm/qa/prepare_mm5bo_cpu.py`, `acmmm/qa/prepare_mm5c_cpu.py`, `acmmm/qa/nc0_complementarity.py`, `acmmm/qa/run_nc0_complementarity.py`
- **Historical Preservation:** `D-074` and historical `NC-0` artifacts (`nc0_beh_targets_private.npz`, `nc0_results_private.json`, `mm5c_cpu_features_private.npz`) are preserved untouched. Final NeuroComplement investment decision remains **HOLD** pending `NC-0R` approval.

---

## 1. Defect Ledger (Tasks 1–4)

### Defect 1 — Behavioral RT Assignment & Key-Bounce Heuristic (`Task 1`, **CRITICAL**)
- **Source Evidence:** `CPT_withinSubject1_v2.m` lines 431, 461–466, 661–780 logs raw trial-by-frame keypresses (`PressedC=49`, `PressedTask=6` [city=Go, `ImgType=6`], `16`=mountain=No-Go). Because `previousRT` resets to `0` at each trial (line 431), a held key across a trial boundary logs a `FrameC=1` bounce (`~7–22 ms`) on trial `t`. Official post-hoc assignment (`lines 707–780`) uses `firstResponseIndex` (`fri`), `repeatResponseIndex` (`rri`), and coherence cutoffs (`c_high = 560 ms`, `c_low = 320 ms` in comments vs `1120 ms` in code).
- **Historical NC-0 Defect:** `parse_gradcpt_beh_tsv` used an ad-hoc `<150 ms` deduplication and carryover rule that (a) assigned `150–320 ms` late responses from trial `t-1` to trial `t`, and (b) when `rt < 150 ms` was not deduplicated (e.g. `193 ms` after a `615 ms` press on `t-1`), fell through to `assigned_rt[t-1] = rt`, assigning bogus `<25 ms` RTs to trial `t`.
- **Reproduction:** Comparing historical `VTC_hist` against comment-intended `[560, 320]` MATLAB `VTC_320` across all `16` `GRADON` runs yielded **negative or near-zero trial-level correlations** on compliant subjects (`r = -0.333` on `sub-004 run-1`, `-0.280` on `sub-008 run-1`, `-0.138` on `sub-001 run-1`).
- **Official MATLAB Cutoff Discrepancy:** `CPT_withinSubject1_v2.m` line 643 writes `RTCutOff = [trialDur.*coherenceCutOff(1), trialDur.*coherenceCutOff(2)+trialDur]` (`[560, 1120]`), contradicting comments on lines 29–30, 642, 713, 720, and 722 (`560 ms` / `320 ms`). With `1120`, every `RT in (0, 560]` satisfies `RT < 1120`, bypassing the ambiguous-zone logic (`lines 731–748`). Across the 16 runs, `r(VTC_320, VTC_1120)` ranges from `0.728` to `1.000`.
- **Practice-Run & `sub-006` Reassessment:** All 16 `beh.tsv` files have `Block Repeat Num = 1`, `Response Rate = 75`, `PressedTask = 6`, and `450` trials (`6` min) — neither `run-1` nor `run-2` is a practice run. Under source-qualified labels (`c320`/`c1120`), `sub-006` still has `34.8%/33.6%` (`34.2%/33.3%`) Go hit rate vs `76.2%–99.1%` for the other 7 subjects, confirming non-compliance.
- **Repair & Verification:** Replaced `parse_gradcpt_beh_tsv` with source-faithful MATLAB assignment supporting explicit `cutoff_mode` (`"comment_320"` | `"literal_1120"`) and added optional `smooth_fwhm_trials` (Esterman et al., 2013) to `compute_run_trial_vtc`. Verified against independent fixture in `test_nc0_complementarity.py`.

### Defect 2 — Feature Dimension Documentation & Cache Versioning (`Task 2`, **MODERATE**)
- **Source Evidence:** `mm5c_cpu_features_private.npz` actual shapes are: `log_band_power_plus_covariance` = **`285`** (`95` + `190`), `motion_nuisance` = **`18`** (`6` mean-abs + `6` SD + `6` mean-abs-diff), `ecg_nuisance` = **`7`** (`5` log-BP + `log RMS` + `log p99`), total nuisance = **`25`**, `roi_common_lag0` = **`445`** (`max_roi_diff = 0.000e+00` vs `roi450_lag0[:, common_roi_mask]`).
- **Historical NC-0 Defect:** `NC0_PRE_SCORE_PROTOCOL_FREEZE.md` and `NC_0_EXECUTION_REPORT.md` misstated dimensions as `247`, `24`, `6` (`30` nuisance). Also `run_nc0_complementarity.py` silently reused `nc0_beh_targets_private.npz` without checking code/parameter provenance.
- **Lineage Verification:** Re-verified all 16 `GRADON` runs' `motion_nuisance` matches against `confounds_timeseries.tsv`: `max_match_dist = 0.000e+00`, `min_2nd_best_margin = 4.123e-03`, unique and strictly ordered in every run.
- **Repair:** Documented exact dimensions (`285 / 18 / 7 / 25 / 445`) and specified versioned provenance-bound cache naming (`nc0r_beh_targets_v2_private.npz`) with explicit `S245` original-vs-interpolated flags (`sub-008 run-2` index `200` interpolated) and `[t0_tr, t1_tr)` physical-time metadata.

### Defect 3 — Unnormalized Raw BOLD Intensity in `roi_common_lag0` (`Task 3`, **CRITICAL**)
- **Source Evidence:** `run_fmriprep.sh` runs `fMRIPrep 23.0.1` (`desc-preproc_bold.nii.gz` is STC-corrected, motion-realigned, MNI-registered, NOT intensity-normalized, detrended, or nuisance-regressed). `prepare_mm5bo_cpu.py` (`lines 79–88`) and `prepare_mm5c_cpu.py` (`lines 111–120`) averaged raw unnormalized intensities over `[k, k+20)`.
- **Quantitative Finding:** Across the `8` subjects (`GRADON` runs), between-subject ROI mean SD is **`31.77`** (`284.7` to `366.8`) and within-subject between-run mean shift is **`2.34–9.78`**, whereas within-run temporal SD across 40-s windows is only **`0.63–1.34`**. Thus, `roi_common_lag0` is >95% static subject/run baseline offset rather than functional BOLD fluctuation.
- **Repair Contract:** Specified a source-justified corrected ROI contract (avoiding duplicate MNI/HMC preprocessing) distinguishing **offline/run-level** (`% signal change` + `cosine_*`/motion detrending per run) from **causal/prospective** (`TR[0:5]` pre-task baseline) without selecting by model score.

### Defect 4 — Evaluation Degeneracy, Tie-Breaking, Inherited Penalty, Missing Neural Baselines & Gate Deviation (`Task 4`, **CRITICAL**)
- **Single-Observation Inner-CV Degeneracy (`M2 MSE = 62.02074`):** Traced `nc0_results_private.json`: `sub-007` within-subject `M2` MSE was **`434.0634`** (`434.0634 / 7 ≈ 62.01`, macro `62.02074`), while all other 6 subjects were `0.00828–0.01665`. Cause: `sub-007 run-1` has `n=2` windows, so `_contiguous_blocked_splits(2)` fell back to LOO (`n_train = 1`), producing `z_tr = 0`, `y_tr_c = 0`, identical inner-CV MSE for all lambdas, and selecting `LAMBDA_GRID[0] = 0.01` on `25+5=30`-D features!
- **Inherited `M2` Penalty & Missing Neural-Only Baselines:** `M3`–`M5` locked `base_lam` to `M2`'s selected penalty, and no `EEG-only`, `fMRI-only`, or `EEG+fMRI` (unconditioned) baselines were included.
- **Progression-Gate Deviation:** `run_nc0_complementarity.py` set `any_gate_passed` across all 6 `(target, cohort)` cells instead of gating on `vtc_mean__primary_7` alone.
- **Repairs & Verification:**
  - `_contiguous_blocked_splits` now enforces `min_train_obs >= 4` (raises `ValueError` on `n_obs < 5`).
  - `select_lambdas_inner_cv` breaks ties conservatively toward the **largest** penalty sum.
  - `evaluate_within_subject_run_disjoint` enforces `min_run_windows >= 5` (excludes `sub-007` from within-subject run-disjoint while keeping it in LOSO).
  - Removed fixed inherited `M2` penalty via bounded train-only joint block regularization (`_joint_candidate_tuples`).
  - Verified all repairs with 6 regression tests in `acmmm/tests/test_nc0_complementarity.py` (`OK`).
