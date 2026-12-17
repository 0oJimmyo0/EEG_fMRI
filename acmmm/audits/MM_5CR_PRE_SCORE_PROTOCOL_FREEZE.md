# MM-5C-R Pre-Score Protocol Freeze: Controlled NeuroPlatonic Re-evaluation

- **Date:** 2026-12-16
- **Branch:** `codex/acmmm-mm11`
- **Status:** **FROZEN BEFORE REAL-DATA SCORING**
- **Implementation:** `acmmm/qa/ra0_synthetic_checks.py`, `acmmm/qa/mm5cr_roi_prep.py`, `acmmm/qa/mm5cr_eval.py`
- **Tests:** `acmmm/tests/test_mm5cr.py`

## 1. Cohort, Observation Set & Provenance
- **Cohort:** Existing `8` `ds006040` v1.0.2 development participants (`sub-001`, `sub-002`, `sub-004`–`sub-009`), `32` runs (`GRAD_run-1/2`, `IMGRAD_run-1/2`), `269` zero-NaN paired windows (`K_eval` per subject: `36, 36, 36, 36, 34, 22, 33, 36`).
- **Existing Caches (Read-Only):** `mm5c_cpu_features_private.npz` (EEG `285`-D, motion `18`-D, ECG `7`-D, raw ROI `445`-D) and `mm5c_gpu_native_tokens_private.npz` (CBraMod `[N, 19, 30, 200]`, SwiFT `[N, 288, 2, 2, 2, 20]`).
- **New Versioned ROI Cache:** `mm5cr_roi_psc_detrended_v1_private.npz` (`445`-ROI per-run `%SC` + OLS regression of `[intercept, 6 DCT cosines (0.008 Hz), 6-DOF motion]` across all `32` runs, verified raw parity `< 1e-3`).

## 2. Controlled Ablations (`R0`–`R6`)
- **`R0`:** Historical MM-5C (`ROI_raw`, `_safe_rrr4_scores`, `alpha=1.0`, `PCA-16` on `bins16` only).
- **`R1`:** Corrected ROI preprocessing (`ROI_clean`) only.
- **`R2`:** Mathematically exact rank-constrained ridge (`exact_rrr_ridge_scores`: $B_r = B_\lambda V_r V_r^T$, $V_r$ = top-4 eigenvectors of $Y^T X A^{-1} X^T Y$) only.
- **`R3`:** Qualified nested regularization (`ALPHA_GRID = (1, 10, 100, 1000, 10000)`, inner LOSO for `B >= 2`, inner run-disjoint for `B = 1`) only.
- **`R4`:** Capacity-matched temporal readouts (`pca_dim = 32` applied equally to `global_avg` and `ordered_bins`).
- **`R5`:** Valid observed-support EEG-side HRF weighting (`cbramod_eeg_hrf_readout` on `[6.5..35.5]` s inside `[0, 40]` s BOLD window; explicitly noting `[-25, +6)` s and `[36, 40)` s are unobserved in `seg30`) paired with `SwiFT_pre_global` and `ROI_clean`.
- **`R6`:** Combined qualified corrections (`ROI_clean` + `exact_rrr` + `nested alpha` + `capacity-matched`).

## 3. Endpoints, Null Controls & Scientific Decision Criteria
- **Evaluations:** `C1` (task observability `bAcc`), `C2` (continuous ROI prediction `r`, `MSE`, `delta_r`), `C2/C3` (bidirectional LOSO retrieval `MRR` at `pooled_36` and `GRAD_only_18`, `Task mAP/P@5`), `C4` (calibration budgets `B in {1, 2, 4, 7}`).
- **Valid Null Control:** `200` within-subject, within-task permutations of `Y` and `N1` (`perm_null_200`).
- **Decision Criteria (`REOPEN NEUROPLATONIC` / `KEEP NO-GO` / `INCONCLUSIVE`):**
  1. Conventional cross-modal observability (`R6` `EEG_bp_cov -> ROI_clean` exceeds `perm_null_200` 95th percentile and `N1` baseline in `C2` ROI prediction).
  2. Pretrained representations (`CB_pre_enc`, `SwiFT_pre`) outperform matched random and conventional references.
  3. Reproducible native temporal-readout benefit (`R4` capacity-matched `bins` or `R5` EEG-HRF > `global`).
  4. Meaningful paired-calibration scaling across `B = 1..7`.
