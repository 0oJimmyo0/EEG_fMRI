# MM-5C-Q Pre-Score Protocol Freeze: Task-Conditioned Correspondence Qualification

- **Date:** 2026-12-16
- **Branch:** `codex/acmmm-mm11`
- **Status:** **FROZEN BEFORE REAL-DATA SCORING**
- **Implementation:** `acmmm/qa/mm5cq_eval.py`, `acmmm/qa/mm5cq_independent_replay.py`
- **Tests:** `acmmm/tests/test_mm5cq.py`

## 1. Scope & Cached Lineage
- **Target:** Investigate exploratory `GRAD`-only `CB_pre_enc_global -> ROI_clean` MRR (`0.2986` vs conventional EEG `0.2471`, chance `0.2265`).
- **Conditions:** `GRAD`-only (`127` windows: `18, 18, 18, 18, 16, 6, 15, 18`) as exploratory target and `IMGRAD`-only (`142` windows: `18, 18, 18, 18, 18, 16, 18, 18`) as prespecified comparison.
- **Target Feature:** `mm5cr_roi_psc_detrended_v1_private.npz` (`445`-ROI `%SC` + 6 DCT cosines + 6-DOF motion). *Note:* Removing run-level mean/DCT/motion removes run-level differences, which does not prove the removed signal was exclusively artifact.
- **Predictors (`6`):** `EEG_bp_cov` (`285`-D), `CB_pre_enc` (`200`-D `global_avg`), `CB_pre_proj` (`200`-D `global_avg`), `CB_rand_enc` (`200`-D `global_avg`), `N1_tech_25D` (`25`-D motion+ECG), `Timing_2D` (`[run_id, within_run_pos]`).

## 2. Evaluation, Inner-CV Nuisance Residualization & Null Qualification
- **LOSO & Inner CV:** 8-fold LOSO with `ALPHA_GRID = (1, 10, 100, 1000, 10000)` selected via inner LOSO. Under `N1_y_only`, nuisance regression (`residualize_train_fit`) is fitted strictly inside **each inner CV split** (zero inner-validation leakage) as well as on the outer training fold.
- **Temporally Appropriate Null:** Within-run circular-shift null (`99` shifts per cell) qualified first on synthetic `AR(1)` (`rho=0.7`) data (`40` replicates × `39` shifts). If calibration fails, report descriptive null references only.
- **Independent Replay:** `mm5cq_independent_replay.py` (zero imports from `mm5cq_eval`/`mm3a_*`/`mm4a_*`/`mm5cr_*`) replays all `24` `(condition, nuisance, predictor)` rows, selected alphas, directional scores, and aggregate MRRs.
- **Decision Criteria:** Report `SUPPORTED FOR FURTHER QUALIFICATION`, `NEGATIVE`, or `INCONCLUSIVE` based on whether `GRAD`-only `CB_pre_enc` survives corrected nested evaluation, exceeds matched random/conventional/nuisance/timing references, and is consistent across participants.
