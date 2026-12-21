# CMJ-0C2 Final Report — Cross-Modal Prediction, Corruption Detection and Recovery Feasibility

**CMJ-0C2 closeout classification:** **`CMJ-0C2 COMPLETE — FEASIBILITY DIAGNOSTICS VERIFIED`**

**Scope:** validation-only execution of the frozen CMJ-0C2 protocol using the three existing CMJ-0B source checkpoints, 20 validation participants (18,242 epochs) and source-role participants only. No backbone retraining, dev_test/sealed access, online adaptation, SIGReg, CMJ-0M/CMJ-1 or CM-JEPA-TTA implementation. Validation labels were not loaded during extraction, fitting, calibration or scoring; they were read only by the post-score analyzer.

## 1. Frozen protocol and provenance

- **Frozen protocol:** `CMJ_0C2_PROTOCOL_FROZEN.json`, SHA-256 `221dcadf609d029ada1347330f22ff2a832e694ed7d76b5111340886f1d4a8c8`, status `FROZEN_BEFORE_SOURCE_FEATURE_EXTRACTION_AND_PREDICTOR_FITTING`; freeze verification 15/15 VERIFIED, failure_count 0. 17/17 decisions resolved with 11 explicit researcher amendments; role manifest fit 54 / select 18 / calibrate 18 / validation 20 (PCG64(2041)); 21 frozen code hashes.
- **Profile before execution:** job `15460574` projected GPU `0.2673 h`, CPU `1.50 core-h`, storage `1,580,727,782 B`, all within the 80% rule; failed profile job `15460566` key-error log preserved privately and fixed before execution.
- **Task 1 extraction/quality:** extraction receipt status `VERIFIED`, 90 source-train/20 validation participants, epochs 80698/18242, max abs logit parity `0.000e+00`, max gate-weight parity `0.000e+00`, argmax mismatch `0`, state immutable all seeds `True`, corrupted-target branch parity max `0.000e+00`, labels loaded `False`, dev/sealed accessed `False`. Quality extraction `VERIFIED`: 9 indicators finite, constant-signal kurtosis zero `True`, zero-signal fixture `True`.
- **Task 2 model freezing before validation scoring:** model freeze receipt status `FROZEN_BEFORE_VALIDATION_SCORING`, `16` fitted model/calibration files hashed, `12` private feature files hashed, validation scored at freeze `False`, validation features/labels loaded during fit `False`. Supervised source compact residual features receipt `VERIFIED` (streaming corrupted-target features, no dense source corrupted embeddings persisted).
- **Task 3 score freeze before labels:** score receipt status `SCORES_FROZEN_BEFORE_LABELS`, labels loaded during scoring `False`, validation labels file opened during scoring `False`, clean-latent oracle parity max `0.000e+00`; analyzer read validation labels only after score freeze.

## 2. Frozen exploratory gate outcomes P/R/D/L/E/S

| Gate | Primary requirement (primary family ridge globally; no per-condition family selection) | Outcome |
|---|---|---|
| **P** | Synchronized EEG prediction beats source-mean and both ±64 mismatch controls with paired 95% CI supporting improvement (control−sync MSE lower bound >0 for all three) | **PASS** |
| **R** | Oracle-guided predicted-latent ridge reconstruction gains ≥0.03 F1 over strongest matched oracle simple control in both EEG_dropout and EEG_noise | **PASS** |
| **D** | Primary residual_ridge detection participant-level AUROC ≥0.80 on EEG_dropout, EEG_noise and mean across eight conditions | **PASS** |
| **L** | Primary residual_ridge correct modality localization ≥0.80 on both EEG conditions, including missed detections in denominator | **FAIL** |
| **E** | Primary detection-guided recovery gains ≥0.03 F1 over strongest matched simple/quality-guided control on both EEG conditions AND clean deficit ≤0.01 | **FAIL** |
| **S** | Mean recovery gain ≥0.03 across EEG/EOG dropout/noise and no condition across eight loses >0.02 vs strongest matched control | **FAIL** |

**MLP candidate mirrors (reported separately, not primary gate family):** P `PASS`, R `PASS`.

## 3. Numerical evidence by gate and candidate

### 3.1 Gate P — synchronized EEG latent prediction vs controls (clean validation, target EEG)

| Family | Control contrast (control MSE − sync MSE; positive = sync better) | Point [95% CI] |
|---|---|---|
| ridge | source_mean_control | 0.440302 [0.357616, 0.521719] |
| ridge | temporal_mismatch_plus64_ridge | 0.836058 [0.717981, 0.954616] |
| ridge | temporal_mismatch_minus64_ridge | 0.857858 [0.733392, 0.986155] |
| mlp | source_mean_control | 0.441380 [0.349541, 0.531817] |
| mlp | temporal_mismatch_plus64_mlp | 0.879819 [0.759403, 0.999465] |
| mlp | temporal_mismatch_minus64_mlp | 0.903361 [0.777280, 1.031213] |

Synchronized mean MSE EEG clean: ridge `0.287966`, MLP `0.286888`.

**Latent metrics with R² baselines reported separately (clean validation, EEG target):**

| Predictor | MSE | RMSE | MAE | Cosine | R² (fit-source-mean) | R² (held-out-clean-mean) | normalized MSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| ridge | 0.287966 | 0.531768 | 0.396414 | 0.905048 | 0.579674 | 0.574890 | 0.371756 |
| mlp | 0.286888 | 0.530498 | 0.388124 | 0.904457 | 0.573957 | 0.568873 | 0.370894 |
| source_mean_control | 0.728268 | 0.844551 | 0.683514 | 0.753341 | 0.000000 | -0.009942 | 0.941050 |

Full latent metrics for all targets/conditions/predictors/controls including both R² definitions are in `CMJ_0C2_VALIDATION_RESULTS.json` (`latent_metrics_summary`).

### 3.2 Gate R — oracle-guided reconstruction vs oracle simple controls (EEG conditions)

| Family | Condition | Arm F1 | Strongest control | Strongest control F1 | Gain [95% CI] |
|---|---|---:|---|---:|---|
| ridge | EEG_dropout | 0.654712 | masked_fusion_oracle | 0.556936 | 0.097775 [0.069625, 0.128128] |
| ridge | EEG_noise | 0.654712 | masked_fusion_oracle | 0.556936 | 0.097775 [0.069625, 0.128128] |
| mlp | EEG_dropout | 0.652060 | masked_fusion_oracle | 0.556936 | 0.095124 [0.063083, 0.130487] |
| mlp | EEG_noise | 0.652060 | masked_fusion_oracle | 0.556936 | 0.095124 [0.063083, 0.130487] |

Oracle simple controls are Source-Only, masked fusion and source-mean imputation under true-modality oracle guidance. Oracle clean-latent replacement is a diagnostic contrast only and is not treated as a theoretical upper bound.

### 3.3 Gate D — primary detection AUROC/AUPRC (participant-level seed-averaged equal participant weighting)

| Policy | Condition | AUROC [95% CI] | AUPRC [95% CI] |
|---|---|---|---|
| residual_ridge | EEG_dropout | 0.997968 [0.994911, 0.999719] | 0.996566 [0.991040, 0.999634] |
| residual_ridge | EOG_dropout | 0.988165 [0.977285, 0.995439] | 0.979834 [0.961872, 0.992410] |
| residual_ridge | EMG_dropout | 0.707446 [0.646730, 0.767017] | 0.685568 [0.630466, 0.742710] |
| residual_ridge | ECG_dropout | 0.685581 [0.627318, 0.741195] | 0.650466 [0.603881, 0.697325] |
| residual_ridge | EEG_noise | 0.914580 [0.879367, 0.944286] | 0.900767 [0.861105, 0.935460] |
| residual_ridge | EOG_noise | 0.977591 [0.965762, 0.987433] | 0.967191 [0.948650, 0.982032] |
| residual_ridge | EMG_noise | 0.567158 [0.516437, 0.616360] | 0.554381 [0.517617, 0.591120] |
| residual_ridge | ECG_noise | 0.760490 [0.674099, 0.839915] | 0.728006 [0.659909, 0.795199] |
| residual_mlp | EEG_dropout | 0.998370 [0.996136, 0.999742] | 0.997268 [0.993182, 0.999683] |
| residual_mlp | EOG_dropout | 0.988521 [0.980617, 0.994554] | 0.980996 [0.968332, 0.991068] |
| residual_mlp | EMG_dropout | 0.679544 [0.615756, 0.742837] | 0.657930 [0.601215, 0.716331] |
| residual_mlp | ECG_dropout | 0.682637 [0.622046, 0.742191] | 0.650595 [0.600854, 0.701363] |
| residual_mlp | EEG_noise | 0.922051 [0.890847, 0.948641] | 0.909712 [0.874238, 0.941082] |
| residual_mlp | EOG_noise | 0.984672 [0.977965, 0.990475] | 0.976353 [0.965229, 0.986120] |
| residual_mlp | EMG_noise | 0.565959 [0.504491, 0.623555] | 0.556305 [0.512672, 0.599784] |
| residual_mlp | ECG_noise | 0.747917 [0.667120, 0.824076] | 0.711806 [0.647957, 0.777593] |
| quality | EEG_dropout | 1.000000 [1.000000, 1.000000] | 1.000000 [1.000000, 1.000000] |
| quality | EOG_dropout | 1.000000 [1.000000, 1.000000] | 1.000000 [1.000000, 1.000000] |
| quality | EMG_dropout | 0.999713 [0.999140, 1.000000] | 0.999572 [0.998717, 1.000000] |
| quality | ECG_dropout | 1.000000 [1.000000, 1.000000] | 1.000000 [1.000000, 1.000000] |
| quality | EEG_noise | 0.992578 [0.981277, 0.998908] | 0.979759 [0.953417, 0.995864] |
| quality | EOG_noise | 0.989345 [0.973336, 0.998221] | 0.973071 [0.940185, 0.992678] |
| quality | EMG_noise | 0.669168 [0.635420, 0.702934] | 0.643345 [0.611515, 0.675954] |
| quality | ECG_noise | 0.967030 [0.932190, 0.988757] | 0.924224 [0.875780, 0.960280] |
| residual_ridge | **Mean across eight** | 0.824872 [0.798839, 0.850326] | — |

Pooled (non-primary) detection AUROC/AUPRC means are in `CMJ_0C2_VALIDATION_RESULTS.json` (`detection_primary[*].conditions[*].auroc_pooled_secondary_mean_across_seeds` / `auprc_pooled_secondary_mean_across_seeds`).

### 3.4 Gate L — localization under strict max ratio >1 policy (canonical first-occurrence tie)

| Policy | Condition | Correct localization [95% CI] | Missed detection | Wrong-modality intervention |
|---|---|---|---|---|
| residual_ridge | EEG_dropout | 0.976303 [0.962237, 0.987903] | 0.000000 | 0.023697 |
| residual_ridge | EOG_dropout | 0.769142 [0.729561, 0.806878] | 0.011635 | 0.219223 |
| residual_ridge | EMG_dropout | 0.169245 [0.111603, 0.236813] | 0.762753 | 0.068003 |
| residual_ridge | ECG_dropout | 0.005802 [0.001928, 0.011472] | 0.885436 | 0.108762 |
| residual_ridge | EEG_noise | 0.638021 [0.557359, 0.713103] | 0.263906 | 0.098073 |
| residual_ridge | EOG_noise | 0.603017 [0.560322, 0.648257] | 0.072451 | 0.324532 |
| residual_ridge | EMG_noise | 0.025861 [0.014094, 0.039899] | 0.901815 | 0.072323 |
| residual_ridge | ECG_noise | 0.254104 [0.151119, 0.365621] | 0.669971 | 0.075925 |
| residual_mlp | EEG_dropout | 0.942170 [0.917216, 0.963834] | 0.000000 | 0.057830 |
| residual_mlp | EOG_dropout | 0.924930 [0.898408, 0.951728] | 0.021364 | 0.053706 |
| residual_mlp | EMG_dropout | 0.123208 [0.081411, 0.176563] | 0.805399 | 0.071393 |
| residual_mlp | ECG_dropout | 0.006771 [0.002692, 0.011872] | 0.884469 | 0.108760 |
| residual_mlp | EEG_noise | 0.656498 [0.579105, 0.728940] | 0.252461 | 0.091041 |
| residual_mlp | EOG_noise | 0.790089 [0.743458, 0.835918] | 0.062172 | 0.147740 |
| residual_mlp | EMG_noise | 0.020101 [0.010733, 0.031029] | 0.902663 | 0.077236 |
| residual_mlp | ECG_noise | 0.218457 [0.128712, 0.316298] | 0.723831 | 0.057712 |
| quality | EEG_dropout | 1.000000 [1.000000, 1.000000] | 0.000000 | 0.000000 |
| quality | EOG_dropout | 1.000000 [1.000000, 1.000000] | 0.000000 | 0.000000 |
| quality | EMG_dropout | 0.999713 [0.999138, 1.000000] | 0.000000 | 0.000287 |
| quality | ECG_dropout | 1.000000 [1.000000, 1.000000] | 0.000000 | 0.000000 |
| quality | EEG_noise | 0.996661 [0.992851, 0.999359] | 0.000000 | 0.003339 |
| quality | EOG_noise | 0.994361 [0.983963, 0.999711] | 0.000000 | 0.005639 |
| quality | EMG_noise | 0.019663 [0.017296, 0.022178] | 0.907275 | 0.073062 |
| quality | ECG_noise | 0.966069 [0.923619, 0.991319] | 0.000000 | 0.033931 |

**Clean false positives (max ratio >1 on clean validation epochs):**
| Policy | Clean FP [95% CI] |
|---|---|
| residual_ridge | 0.094432 [0.051585, 0.145621] |
| residual_mlp | 0.088561 [0.053212, 0.129478] |
| quality | 0.075743 [0.031502, 0.141529] |

Gate L primary residual_ridge correct localization: EEG_dropout `0.976303 [0.962237, 0.987903]`, EEG_noise `0.638021 [0.557359, 0.713103]`; missed detections counted as incorrect localization.

### 3.5 Gate E/S — detection-guided recovery vs strongest matched simple/quality-guided controls

Primary arm: `predicted_latent_ridge_residual_ridge_guided`. Control arm set: source_only, masked_fusion_residual_ridge_guided, mean_imputation_residual_ridge_guided, masked_fusion_quality_guided, mean_imputation_quality_guided, predicted_latent_ridge_quality_guided.

| Condition | Proposed arm F1 | Strongest control | Strongest control F1 | Gain [95% CI] |
|---|---:|---|---:|---|
| EEG_dropout | 0.656252 | predicted_latent_ridge_quality_guided | 0.654712 | 0.001540 [-0.001541, 0.004746] |
| EOG_dropout | 0.603587 | predicted_latent_ridge_quality_guided | 0.692033 | -0.088446 [-0.106303, -0.070376] |
| EMG_dropout | 0.678914 | predicted_latent_ridge_quality_guided | 0.726121 | -0.047208 [-0.071400, -0.023170] |
| ECG_dropout | 0.714616 | mean_imputation_quality_guided | 0.744282 | -0.029666 [-0.044211, -0.014590] |
| EEG_noise | 0.572880 | predicted_latent_ridge_quality_guided | 0.654718 | -0.081838 [-0.102694, -0.061294] |
| EOG_noise | 0.493908 | predicted_latent_ridge_quality_guided | 0.689804 | -0.195897 [-0.229959, -0.162167] |
| EMG_noise | 0.716678 | source_only | 0.721529 | -0.004851 [-0.012057, 0.004918] |
| ECG_noise | 0.682030 | predicted_latent_ridge_quality_guided | 0.740967 | -0.058937 [-0.079919, -0.038412] |

Mean gain across EEG/EOG dropout/noise: `-0.091160 [-0.104950, -0.076940]`; no condition loses >0.02: `False`.
Clean deficit (Source-Only minus detection-guided arm): `0.004110 [-0.005858, 0.011474]` (threshold <=0.01).

### 3.6 Primary classification results across all recovery candidates (mean 3 seeds, equal participant weighting)

| Arm | Clean | EEG_dropout | EEG_noise | EOG_dropout | EOG_noise |
|---|---:|---:|---:|---:|---:|
| source_only | 0.732631 | 0.065998 | 0.372640 | 0.364872 | 0.529161 |
| masked_fusion_oracle | 0.732631 | 0.556936 | 0.556936 | 0.664543 | 0.664543 |
| mean_imputation_oracle | 0.732631 | 0.367201 | 0.367201 | 0.649668 | 0.649668 |
| predicted_latent_ridge_oracle | 0.732631 | 0.654712 | 0.654712 | 0.692033 | 0.692033 |
| predicted_latent_mlp_oracle | 0.732631 | 0.652060 | 0.652060 | 0.690138 | 0.690138 |
| remaining_modality_linear_oracle | 0.732631 | 0.634179 | 0.634179 | 0.685501 | 0.685501 |
| remaining_modality_mlp_oracle | 0.732631 | 0.637050 | 0.637050 | 0.685836 | 0.685836 |
| clean_latent_replacement_oracle | 0.732631 | 0.732631 | 0.732631 | 0.732631 | 0.732631 |
| masked_fusion_residual_ridge_guided | 0.728061 | 0.563630 | 0.519736 | 0.582400 | 0.506507 |
| mean_imputation_residual_ridge_guided | 0.726485 | 0.387255 | 0.406570 | 0.567334 | 0.510317 |
| predicted_latent_ridge_residual_ridge_guided | 0.728521 | 0.656252 | 0.572880 | 0.603587 | 0.493908 |
| predicted_latent_mlp_residual_ridge_guided | 0.728530 | 0.653076 | 0.576313 | 0.602820 | 0.492458 |
| remaining_modality_linear_residual_ridge_guided | 0.726434 | 0.633983 | 0.562488 | 0.594636 | 0.486351 |
| remaining_modality_mlp_residual_ridge_guided | 0.726812 | 0.636443 | 0.568242 | 0.597853 | 0.489752 |
| masked_fusion_residual_mlp_guided | 0.725937 | 0.560528 | 0.527325 | 0.641280 | 0.591897 |
| mean_imputation_residual_mlp_guided | 0.725050 | 0.396754 | 0.413611 | 0.628716 | 0.591997 |
| predicted_latent_ridge_residual_mlp_guided | 0.727311 | 0.647306 | 0.582341 | 0.665670 | 0.601256 |
| predicted_latent_mlp_residual_mlp_guided | 0.725908 | 0.644437 | 0.580101 | 0.662554 | 0.597812 |
| remaining_modality_linear_residual_mlp_guided | 0.725223 | 0.626183 | 0.572057 | 0.657415 | 0.592782 |
| remaining_modality_mlp_residual_mlp_guided | 0.724825 | 0.628994 | 0.577907 | 0.658087 | 0.593792 |
| masked_fusion_quality_guided | 0.724264 | 0.556936 | 0.555520 | 0.664543 | 0.664238 |
| mean_imputation_quality_guided | 0.718451 | 0.367201 | 0.366464 | 0.649668 | 0.648335 |
| predicted_latent_ridge_quality_guided | 0.732816 | 0.654712 | 0.654718 | 0.692033 | 0.689804 |
| predicted_latent_mlp_quality_guided | 0.733031 | 0.652060 | 0.652444 | 0.690138 | 0.688266 |
| remaining_modality_linear_quality_guided | 0.731593 | 0.634179 | 0.634159 | 0.685501 | 0.683591 |
| remaining_modality_mlp_quality_guided | 0.731888 | 0.637050 | 0.637187 | 0.685836 | 0.683905 |

All eight corruption conditions, per-class F1, prediction distributions, JS divergence, prediction entropy, flip rates, N2 bias, majority-collapse warnings and paired bootstrap contrasts vs Source-Only are in `CMJ_0C2_VALIDATION_RESULTS_TABLE.csv` and `CMJ_0C2_VALIDATION_RESULTS.json`.

### 3.7 Secondary source-synthetic-supervised logistic detector (known-corruption classification only)

Explicitly distinguished from primary deployable unsupervised anomaly detection; not used for D/L/E/S gates.

| Feature set | 9-class accuracy | 9-class macro-F1 | Binary posterior EEG_dropout AUROC | Binary posterior EEG_noise AUROC |
|---|---:|---:|---:|---:|
| residual | 0.588514 | 0.581973 | 0.999237 | 0.954769 |
| quality | 0.988831 | 0.988797 | 1.000000 | 1.000000 |

### 3.8 Task-relevant probe diagnostics and remaining-modality classifier contrasts

Task probe (source-fit linear 128→5 per target/seed; primary macro-F1 mean):
- EEG target, `observed`: clean=0.688770, EEG_dropout=0.090397, EEG_noise=0.060006
- EEG target, `predicted_ridge`: clean=0.594822, EEG_dropout=0.594822, EEG_noise=0.594822
- EEG target, `predicted_mlp`: clean=0.622276, EEG_dropout=0.622276, EEG_noise=0.622276

Remaining-modality supervised classifiers reported separately (not included in E/S simple-control max):
- `remaining_modality_linear_oracle`: clean=0.732631, EEG_dropout=0.634179 (gain vs Source-Only 0.568181 [0.532363, 0.602705]), EEG_noise=0.634179
- `remaining_modality_mlp_oracle`: clean=0.732631, EEG_dropout=0.637050 (gain vs Source-Only 0.571051 [0.534301, 0.606073]), EEG_noise=0.637050

### 3.9 Collapse diagnostics

- `source_only`: clean max predicted class proportion 0.354384 collapse=False; EEG_noise max prop 0.571721 collapse=True.
- `predicted_latent_ridge_oracle`: clean max predicted class proportion 0.354384 collapse=False; EEG_noise max prop 0.405968 collapse=False.
- `predicted_latent_ridge_residual_ridge_guided`: clean max predicted class proportion 0.358221 collapse=False; EEG_noise max prop 0.425100 collapse=False.
- `predicted_latent_ridge_quality_guided`: clean max predicted class proportion 0.355443 collapse=False; EEG_noise max prop 0.405858 collapse=False.

## 4. Verification evidence

- Core unit tests `test_cmj0c2_core.py` **7/7 OK**; fixture generation extraction parity logit/gate diff `0.0`, argmax mismatch `0`; frozen protocol/freeze verification 15/15 VERIFIED.
- Model/score freeze receipts hashes and feature hashes verified; score outputs frozen before label analyzer; clean-latent oracle parity `0.000e+00`.
- Independent replay: **VERIFIED 26/26 checks**, failure_count 0; imports no production extraction/predictor/normalization/detector/metric/access modules; independently replays provenance/fixtures/extraction parity/calibration isolation/recovery semantics/metrics/gate decisions/resource accounting. Public receipt `CMJ_0C2_INDEPENDENT_REPLAY_RECEIPT.json`.
- Preserved failed checks: failed profile job `15460566` key-error log, failed preparation verifier v2 attempts, historical preparation v1 receipt and failed verifier-v1 log preserved privately; no failed scientific result receipts were erased.

## 5. Resources

- **Caps:** max concurrent A6000 `2`, aggregate GPU `2.0 h`, CPU `8.0 core-h`, storage `2,000,000,000 B`, new dataset acquisition `0 B`.
- **Actuals:** 11 Slurm jobs; GPU `0.4594 h` (1654 s), CPU `0.5742 core-h` including conservative local CPU accounting (`240.0` s local), storage `1,297,924,046 B` total private+public, new dataset acquisition `0 B`, network downloads `0 B`, max concurrent GPUs observed `1`. Full job list/receipt `CMJ_0C2_RESOURCE_CONSUMPTION_RECEIPT.json`.

## 6. Limitations and stop

- Validation-only 20 participants/18,242 epochs; no dev_test or sealed access; no validation tuning.
- Participant bootstrap 10,000 replicates PCG64(2030) shared index matrix; exploratory unadjusted 95% percentile intervals.
- Oracle clean-latent replacement is diagnostic only, not a theoretical upper bound.
- Secondary supervised logistic detector is known-corruption classification using source synthetic corruption labels, not deployable unsupervised anomaly detection; gates use primary clean-calibrated residual/quality anomaly detectors and specified guidance policy.
- Majority-class collapse is reported as a warning and never treated as successful recovery.
- Frozen primary predictor family ridge used globally across primary gates; MLP mirrors and all other candidates are reported without per-condition family selection.
- Source encoders were trained on all 90 source_train participants (in-sample for encoder features); predictor/selection/calibration roles are participant-disjoint and validation 20 is the held-out evaluation partition. No encoder retraining was allowed.
- Oracle clean-latent replacement is a diagnostic contrast only, not a theoretical upper bound; sample-size 20 validation participants means gates are exploratory feasibility screens, not confirmatory claims.
- **Stop for researcher review.** Do not initiate CMJ-0M, CMJ-1 or implement CM-JEPA-TTA/SIGReg/online adaptation without explicit authorization; never commit private features/labels/predictions/checkpoints/caches/credentials.
