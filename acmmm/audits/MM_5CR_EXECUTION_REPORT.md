# MM-5C-R Execution Report: Controlled NeuroPlatonic Re-evaluation

- **Date:** 2026-12-16
- **Branch:** `codex/acmmm-mm11`
- **Protocol Freeze:** [MM_5CR_PRE_SCORE_PROTOCOL_FREEZE.md](MM_5CR_PRE_SCORE_PROTOCOL_FREEZE.md)
- **Implementation:** `acmmm/qa/ra0_synthetic_checks.py`, `acmmm/qa/mm5cr_roi_prep.py`, `acmmm/qa/mm5cr_eval.py`
- **Tests:** `acmmm/tests/test_mm5cr.py` (`140` total tests in `acmmm/tests` passing before scoring)
- **Decision:** **`KEEP NO-GO`** (preserves `D-071`; all 4 reopening criteria fail after correcting RA-0 defects).

## 1. Pre-Score Verification & Cache Provenance

- **Existing Cache Identity Audit:** Verified `mm5c_cpu_features_private.npz` and `mm5c_gpu_native_tokens_private.npz` across all `8` subjects (`269` windows), finite tokens, pretrained != random, and `0.000e+00` `MM-5B-O` `sub-001`/`sub-002` `cb_pretrained_enc_tokens` parity.
- **Corrected 32-Run ROI Cache (`mm5cr_roi_psc_detrended_v1_private.npz`, `943 KB`):** Per-run `%SC` + OLS regression of `[intercept, 6 DCT cosines (0.008 Hz), 6-DOF motion]` across all `32` runs (`269` windows); raw `[k, k+20)` window means matched `mm5c_cpu_features_private.npz` with `raw_parity_max_diff = 1.160e-04`.
- **Pre-Score Test Gate:** `140` tests in `acmmm/tests` passed (`50.074s`), including `7` new tests in `test_mm5cr.py` (RA-0 D1/D2 synthetic suite, exact RRR vs augmented SVD equivalence `atol=1e-10`, EEG-HRF physical weights, `B=1` / `B>=2` train-only alpha selection, average-rank tie handling, permutation null).

## 2. Historical vs Corrected Ablation Matrix (`R0`–`R6`, LOSO)

| Ablation | Description | `pooled_36` MRR (`ch=0.1241`) | `grad_18` MRR (`ch=0.2265`) |
|---|---|---:|---:|
| `R0_hist` | Historical `EEG_bp_cov -> ROI_raw`, `alpha=1.0`, `N0` | `0.1351` | `0.2449` |
| `R0_hist_rrr4` | Historical `_safe_rrr4_scores` on `ROI_raw` | `0.1329` | `0.2390` |
| `R1_clean_roi` | Corrected `ROI_clean` only (`N0`) | `0.1194` | `0.2209` |
| `R1_clean_roi_n1` | Corrected `ROI_clean` + `N1_y_only` | `0.1150` | `0.2413` |
| `R2_exact_rrr4` | Exact `B_lambda V_4 V_4^T` on `ROI_raw` | `0.1299` | `0.2354` |
| `R3_tuned_ridge` | Nested `alpha` tuning on `ROI_raw` (`N0`) | `0.1433` | `0.2446` |
| `R4_cap32_global_cb_sw` | `CB_pre_enc_global` vs `SwiFT_pre_global` (`PCA-32`, tuned) | `0.1374` | `0.2323` |
| `R4_cap32_bins_cb_sw` | `CB_pre_enc_bins16` vs `SwiFT_pre_bins16` (`PCA-32`, tuned) | `0.1280` | `0.2309` |
| `R5_eeg_hrf_vs_swift` | Observed-support EEG-HRF `CB` vs `SwiFT_pre_global` | `0.1273` | `0.2024` |
| `R5_eeg_hrf_vs_roi_clean` | Observed-support EEG-HRF `CB` vs `ROI_clean` | `0.1289` | `0.2842` |
| `R6_comb_eeg_roi_ridge` | Combined `EEG_bp_cov -> ROI_clean` (`N1_y_only`, tuned) | `0.1236` | `0.2471` |
| `R6_comb_eeg_roi_rrr4` | Combined `EEG_bp_cov -> ROI_clean` (`exact RRR-4`, `N1`, tuned) | `0.1146` | `0.2419` |
| `R6_comb_cb_roi_ridge` | Combined `CB_pre_enc_global -> ROI_clean` (`N1`, tuned) | `0.1211` | `0.2986` |
| `R6_comb_cb_sw_ridge` | Combined `CB_pre_enc_global -> SwiFT_pre_global` (`N1`, tuned) | `0.1164` | `0.2136` |
| `R6_comb_rand_sw_ridge` | Combined `CB_rand_enc_global -> SwiFT_rand_global` (`N1`, tuned) | `0.1210` | `0.2382` |

- **Valid Permutation Null (`perm_null_200`, `EEG_bp_cov -> ROI_clean`, `N1_y_only`):** mean `0.1265`, SD `0.0079`, `p95 = 0.1397`. All `R6` `pooled_36` MRRs (`0.1146–0.1236`) fall below the permutation null mean!
- **Independent Replay:** Replayed `R0_hist` and `R6_comb_eeg_roi_ridge` across all 8 LOSO folds with `replay_max_diff = 0.000e+00`.

## 3. `C1` Task Observability, `C2` Continuous ROI Prediction, & `C4` Calibration

- **`C1` Task Observability (`bAcc`):** Correcting `ROI_raw` (`P1=0.7743`, `P2=0.5208`) to `ROI_clean` (`P1=0.5065`, `P2=0.5029`) eliminated the run-level intensity/drift artifact, leaving `ROI_clean` at chance. Capacity-matched `PCA-32` (`CB_pre_enc` `P1=0.6940`/`0.6688`, `P2=0.5727`/`0.5919`; `SwiFT_pre` `P1=0.6875`/`0.7257`, `P2=0.5139`/`0.5378`) showed no `ordered_bins` advantage over `global_avg`.
- **`C2` Continuous ROI Prediction (LOSO):**
  - `R0_raw_alpha100`: `n1_r=+0.1222`, `eeg_r=+0.0510`, `both_r=+0.0710`, `delta_r=-0.0512`, `n1_mse=2.8210`, `both_mse=2.6844`.
  - `R1_clean_alpha100`: `n1_r=+0.0646`, `eeg_r=+0.0544`, `both_r=+0.0450`, `delta_r=-0.0195`, `n1_mse=1.1361`, `both_mse=1.3977`.
  - `R6_clean_nested_alpha` (`EEG_bp_cov`): `n1_r=+0.0670`, `eeg_r=+0.0537`, `both_r=+0.0644`, `delta_r=-0.0026`, `n1_mse=1.1153`, `both_mse=1.1158` (`delta_mse=+0.0005`).
  - `R6_cb_enc_clean_nested`: `eeg_r=+0.0278`, `both_r=+0.0467`, `delta_r=-0.0203`.
- **`C4` Calibration Curves (`R6`, `B = 1, 2, 4, 7`):**
  - `EEG_bp_cov__ROI_clean`: `0.1270 -> 0.1214 -> 0.1322 -> 0.1236` (flat at chance).
  - `CB_pre_enc_global__ROI_clean`: `0.1232 -> 0.1377 -> 0.1242 -> 0.1211` (flat at chance).
  - `CB_pre_enc_global__SwiFT_pre_global`: `0.1210 -> 0.1266 -> 0.1218 -> 0.1164` (flat at chance).

## 4. Scientific Decision (`Task D`) & Limitations

1. **Conventional cross-modal observability:** **NOT ESTABLISHED** (`R6_comb_eeg_roi_ridge = 0.1236 < perm_null p95 0.1397`; `C2 delta_r = -0.0026`).
2. **Pretrained > matched random & conventional:** **NOT ESTABLISHED** (`CB+SwiFT = 0.1164 <= Rand = 0.1210`; `CB+ROI = 0.1211 <= EEG+ROI = 0.1236`).
3. **Native temporal-readout benefit:** **NOT ESTABLISHED** (`R4 bins_pca32 = 0.1280 < global_pca32 = 0.1374`; `R5 EEG-HRF = 0.1273 / 0.1289` near chance).
4. **Paired-calibration scaling:** **NOT ESTABLISHED** (`B = 1..7` flat at `~0.12`).

- **Decision:** **`KEEP NO-GO`** (confirms `D-071`).
- **Remaining Limitations:** `seg30` (`[+5.965, +35.965]` s) lacks `[-25, +6)` s pre-window EEG history for full causal HRF convolution; `N=8` (`269` windows) remains a bounded development cohort.
- **Resources:** `0` B new transfer, `0` GPUh, `1.03 MB` new storage (`mm5cr_roi_psc_detrended_v1_private.npz` `943 KB`, `mm5cr_results_private.json` `85 KB`), `~21` min single-core CPU (`17m58s` ROI prep + `3m12s` eval).
