# MM-5D Prospective Protocol Freeze (`ds006040` v1.0.2, `N=8` Dev -> `N=8` Qual)

- **Date:** 2026-12-16
- **Status:** **FROZEN BEFORE ACQUISITION (Task A Amended)**
- **Implementation:** `acmmm/qa/mm5d_manifest.py`, `acmmm/qa/mm5d_cpu_prep.py`, `acmmm/qa/mm5d_gpu_extract.py`, `acmmm/qa/mm5d_prospective.py`, `acmmm/qa/mm5d_runner.py`, `acmmm/qa/mm5d_independent_replay.py`
- **Tests:** `acmmm/tests/test_mm5dp.py`

## Task A Amendments (Frozen Before Opening `sub-010..sub-017`)
1. **Matched-Gallery `GRAD–IMGRAD` Rule:** Match `GRAD` and `IMGRAD` windows by corresponding `(run_id % 2, kept_start_idx)` (`STARTS = (5, 25, 45, 65, 85, 105, 125, 145, 165)`), never equal-length prefixes.
2. **3-Seed Random CBraMod Consistency:** Extract `CB_rand_enc` for seeds `20261215, 20261216, 20261217` with identical `state_digest` across dev and qual; verify `20261215` parity (`< 1e-4`) against `mm5c_gpu_native_tokens_private.npz`.
3. **Frozen `445`-ROI Dev Support:** Apply `common_roi_mask` from `mm5c_cpu_features_private.npz` unchanged; fail closed (`BLOCKED/INCONCLUSIVE`) if any qualification run lacks parcel coverage or if fewer than `8` eligible qualification participants or `3` distinct random seeds are present.

## 1. Cohort Partition & Sealing
- **Development (`8` participants, exclusively for fitting & hyperparameter selection):** `sub-001, sub-002, sub-004, sub-005, sub-006, sub-007, sub-008, sub-009`.
- **Prospective Qualification (`8` previously untouched participants, deterministic ascending IDs):** `sub-010, sub-011, sub-012, sub-013, sub-014, sub-015, sub-016, sub-017`. Zero qualification data may influence hyperparameters, preprocessing, or model selection.
- **Sealed (`12` remaining participants):** `sub-018..sub-029` remain untouched and unacquired.

## 2. Prespecified Comparisons, Controls & 3-Seed Random Backbone
- **Target:** `445`-ROI `%SC` + 6 DCT cosines (`0.008 Hz`) + 6-DOF motion (`ROI_clean`, common parcel support verified on dev).
- **Primary Comparison:** Pretrained `CBraMod` encoder (`CB_pre_enc`, `global_avg`, `200`-D) vs 3-seed architecture-matched random `CBraMod` (`CB_rand_enc`, seeds `20261215, 20261216, 20261217`) for `GRAD`-only `ROI_clean` retrieval (`N1_y_only` residualization fitted strictly on `dev`).
- **Secondary Comparisons:** `EEG_bp_cov` (`285`-D), `CB_pre_proj` (`200`-D), physical `Timing_2D` (`[run_id, STARTS * 2.0]`), `N1_tech_25D` (`25`-D), and matched-gallery `GRAD–IMGRAD` interaction:
  $$\Delta_{\text{int}}(s) = (\text{MRR}_{\text{pre}} - \text{MRR}_{\text{rand}})_{\text{GRAD}}(s) - (\text{MRR}_{\text{pre}} - \text{MRR}_{\text{rand}})_{\text{IMGRAD}}(s).$$
- **Null Reference:** Joint `(Y, N1)` circular-shift null (`mm5dp_dev_eval.py`) showed `FPR = 9/40 = 22.5%` under synthetic `AR(1)` shared nuisance (`rho = 0.7`) and unequal run lengths; therefore it is retained strictly as a **descriptive null reference**, not a calibrated significance test.

## 3. Quantitative Progression Gates & Replay
- **Gate (`PROSPECTIVE_QUALIFIED`):** On the `8` prospective `GRAD` qualification subjects (`N1_y_only`), require ALL of:
  1. `mean(CB_pre_enc - 3seed_CB_rand_enc) >= +0.03` with `>= 6/8` participant wins.
  2. `MRR(CB_pre_enc) > chance_mrr + 0.03`.
  3. `mean(CB_pre_enc - Timing_2D) > 0`, `mean(CB_pre_enc - N1_tech_25D) > 0`, and `mean(CB_pre_enc - EEG_bp_cov) >= 0`.
  4. Matched-gallery interaction `mean(Delta_int) >= +0.02`.
- **Independent Replay:** Zero-shared-import replay (`mm5cq_independent_replay.py` pattern) required on all score matrices and aggregate metrics (`max_abs_diff < 1e-11`).
