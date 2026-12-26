# P6-D-A — Task-2 Normalization Intervention Report

Created `2026-12-21T06:27:24Z`. Config SHA-256 `ffae21913da637da48822d0f45faf3dc9c1819b22f17b94f7e6f492c9247706b`; freeze SHA-256 `c6773f6c89345dce568c6c4963aa4e7023e28ff31ec45abf06c7260a4d482a63`. All 4,320 scan-specific transductive models + 192 UBM alternative-scaler outer models were independently re-fit and re-scored (replay PASS); descriptive only; no confirmatory/causal/external claim. **STOP after P6-D; P7 NOT AUTHORIZED.**

## 1. Scope and access labels

- **A1 transductive_full501:** 4320 scan-specific outer models; 24 condition groups; explicitly non-deployable retrospective transductive access diagnostic. Each held scan's 501 EEG feature frames fit only that scan's feature mean/scale; same scaler transforms allocated training features; Ridge refit at frozen P6-B1 Arm A α; held targets never accessed during scaling/fitting/prediction.

- **A2 UBM_fullrecord_vs_training_scaler_allocation_specific:** 192 outer models; 4 groups; non-primary/non-deployable training-only allocation-scaler sensitivity using official per-channel RobustScaler fit on exact deduplicated physical sample unions of allocated outer-training windows separately per source scan; official preprocessing/clip/two-halves/checkpoint/bf16 path preserved; distinguished from official full-record preprocessing.

- Common-reference denominators matched verified P6-B1 for all four universes: `{'0': True, '1': True, '2': True, '3': True}`; decomposition closure max abs `1.3323e-15`; frozen-alpha reuse audit: `{'all_exact_match_frozen_p6b1_ArmA_selected_alpha': True, 'no_alpha_reselection': True, 'transductive_records_checked': 4320, 'ubm_alternative_records_checked': 192}`.

## 2. Condition summaries (all 28 groups; participant/draw macro means)

| Group | Variant | Budget | N | NMSE mean | Pearson r mean | R² mean | B² | A² | U | S² | R | prediction var | target var | constant ROI count mean | weak-Pearson ROI count mean |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| transductive | C1_ordered | 1440 | 3 | 1.001 | 0.2872 | -0.0016623 | 0.053386 | 0.066147 | 0.88146 | 0.78962 | 0.15798 | 0.026983 | 1.0215 | 0 | 5.0903 |
| transductive | C1_ordered | 1440 | 9 | 0.93065 | 0.30962 | 0.068309 | 0.030242 | 0.035404 | 0.86501 | 0.60109 | 0.29932 | 0.060404 | 1.0215 | 0 | 5.2569 |
| transductive | C1_ordered | 720 | 3 | 0.99563 | 0.27448 | 0.0040569 | 0.038304 | 0.068962 | 0.88837 | 0.82368 | 0.13365 | 0.017217 | 1.0215 | 0 | 5.6562 |
| transductive | C1_ordered | 720 | 9 | 0.96168 | 0.29024 | 0.037532 | 0.033949 | 0.050131 | 0.8776 | 0.68468 | 0.24305 | 0.045454 | 1.0215 | 0 | 5.9583 |
| transductive | C2_ordered | 1440 | 3 | 0.9954 | 0.28596 | 0.0041278 | 0.045476 | 0.066845 | 0.88308 | 0.79786 | 0.15207 | 0.022143 | 1.0215 | 0 | 4.9792 |
| transductive | C2_ordered | 1440 | 9 | 0.96885 | 0.30578 | 0.030657 | 0.031903 | 0.064942 | 0.872 | 0.76 | 0.17694 | 0.023313 | 1.0215 | 0 | 4.0347 |
| transductive | C2_ordered | 720 | 3 | 0.99991 | 0.27068 | -0.00021418 | 0.042424 | 0.066679 | 0.89081 | 0.82121 | 0.13627 | 0.01689 | 1.0215 | 0 | 5.8715 |
| transductive | C2_ordered | 720 | 9 | 0.98257 | 0.28531 | 0.017142 | 0.031333 | 0.067609 | 0.88363 | 0.81132 | 0.13992 | 0.014502 | 1.0215 | 0 | 4.8507 |
| transductive | F1_ordered | 1440 | 3 | 0.97541 | 0.2544 | 0.024641 | 0.01725 | 0.051627 | 0.90653 | 0.79389 | 0.16426 | 0.021768 | 1.0215 | 0 | 5.6944 |
| transductive | F1_ordered | 1440 | 9 | 0.96598 | 0.26517 | 0.033499 | 0.025158 | 0.04004 | 0.90078 | 0.68151 | 0.25931 | 0.043515 | 1.0215 | 0 | 5.6076 |
| transductive | F1_ordered | 720 | 3 | 0.98356 | 0.23684 | 0.016505 | 0.018532 | 0.049307 | 0.91572 | 0.8027 | 0.16233 | 0.019686 | 1.0215 | 0 | 7.2257 |
| transductive | F1_ordered | 720 | 9 | 0.98831 | 0.2392 | 0.011435 | 0.025651 | 0.047546 | 0.91511 | 0.78183 | 0.18083 | 0.023652 | 1.0215 | 0 | 6.8924 |
| transductive | F2_ordered | 1440 | 3 | 0.98036 | 0.21707 | 0.019888 | 0.013011 | 0.042628 | 0.92472 | 0.78736 | 0.17999 | 0.025504 | 1.0215 | 0 | 8.059 |
| transductive | F2_ordered | 1440 | 9 | 0.96149 | 0.23327 | 0.038544 | 0.012034 | 0.031207 | 0.91824 | 0.69301 | 0.25644 | 0.037501 | 1.0215 | 0 | 7.0972 |
| transductive | F2_ordered | 720 | 3 | 0.98939 | 0.19193 | 0.010989 | 0.010993 | 0.041248 | 0.93715 | 0.82705 | 0.15134 | 0.020859 | 1.0215 | 0 | 9.9688 |
| transductive | F2_ordered | 720 | 9 | 0.98803 | 0.19637 | 0.012358 | 0.012916 | 0.038658 | 0.93646 | 0.81099 | 0.16412 | 0.020816 | 1.0215 | 0 | 8.9167 |
| transductive | M1_ordered | 1440 | 3 | 1.0119 | 0.25439 | -0.01205 | 0.040742 | 0.074257 | 0.89692 | 0.87765 | 0.093524 | 0.010018 | 1.0215 | 0 | 6.7118 |
| transductive | M1_ordered | 1440 | 9 | 0.99526 | 0.27813 | 0.004148 | 0.044627 | 0.066006 | 0.88463 | 0.80767 | 0.14297 | 0.014202 | 1.0215 | 0 | 6.0521 |
| transductive | M1_ordered | 720 | 3 | 1.0227 | 0.23546 | -0.022823 | 0.040833 | 0.075972 | 0.90585 | 0.91584 | 0.065985 | 0.0068308 | 1.0215 | 0 | 7.8125 |
| transductive | M1_ordered | 720 | 9 | 1.0077 | 0.24612 | -0.007928 | 0.042423 | 0.06349 | 0.90182 | 0.84934 | 0.11597 | 0.011374 | 1.0215 | 0 | 7.6181 |
| transductive | M2_native | 1440 | 3 | 1.0025 | 0.017343 | -0.0017226 | 0.0014369 | 0.013077 | 0.98795 | 0.97109 | 0.029936 | 0.0011237 | 1.0215 | 0 | 25.135 |
| transductive | M2_native | 1440 | 9 | 1.0035 | 0.018226 | -0.0027571 | 0.002665 | 0.012799 | 0.98807 | 0.96258 | 0.038287 | 0.0012938 | 1.0215 | 0 | 24.642 |
| transductive | M2_native | 720 | 3 | 1.0048 | 0.012065 | -0.0041038 | 0.0030328 | 0.013763 | 0.98805 | 0.96591 | 0.035907 | 0.0017966 | 1.0215 | 0 | 24.938 |
| transductive | M2_native | 720 | 9 | 1.0064 | 0.011977 | -0.0056553 | 0.0050717 | 0.013566 | 0.98777 | 0.97127 | 0.03007 | 0.00090529 | 1.0215 | 0 | 24.312 |
| ubm_alternative | M1_ordered | 1440 | 3 | 0.99324 | 0.25216 | 0.0070782 | 0.016785 | 0.079188 | 0.89726 | 0.90983 | 0.06662 | 0.0063905 | 1.0215 | 0 | 6.6944 |
| ubm_alternative | M1_ordered | 1440 | 9 | 0.97458 | 0.27725 | 0.025599 | 0.010762 | 0.080035 | 0.88379 | 0.87904 | 0.084778 | 0.0063348 | 1.0215 | 0 | 6.1944 |
| ubm_alternative | M1_ordered | 720 | 3 | 1.0019 | 0.23404 | -0.0015838 | 0.016927 | 0.079201 | 0.90581 | 0.93817 | 0.046837 | 0.0048434 | 1.0215 | 0 | 7.8646 |
| ubm_alternative | M1_ordered | 720 | 9 | 0.98921 | 0.24563 | 0.011159 | 0.014865 | 0.073554 | 0.90079 | 0.90487 | 0.069477 | 0.005132 | 1.0215 | 0 | 7.8403 |

## 3. Transductive condition change vs P6-B1 Arm A baseline

| Representation | Budget | N | baseline NMSE | transductive NMSE | delta NMSE | delta B² | delta A² | delta U | delta Pearson r | delta R² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C1_ordered | 1440 | 3 | 0.9845 | 1.001 | 0.016499 | 0.022123 | -0.0031955 | -0.0024294 | 0.0044859 | -0.016846 |
| C1_ordered | 1440 | 9 | 0.92451 | 0.93065 | 0.0061387 | 0.015179 | -0.0062616 | -0.002779 | 0.0039775 | -0.0064352 |
| C1_ordered | 720 | 3 | 0.98381 | 0.99563 | 0.011818 | 0.017165 | -0.0030303 | -0.0023164 | 0.0041278 | -0.012176 |
| C1_ordered | 720 | 9 | 0.95396 | 0.96168 | 0.0077149 | 0.015346 | -0.0051272 | -0.0025037 | 0.0045529 | -0.0081326 |
| C2_ordered | 1440 | 3 | 0.98584 | 0.9954 | 0.0095604 | 0.016594 | -0.0044468 | -0.0025866 | 0.004899 | -0.010017 |
| C2_ordered | 1440 | 9 | 0.96496 | 0.96885 | 0.0038815 | 0.018507 | -0.0118 | -0.0028254 | 0.005481 | -0.0043589 |
| C2_ordered | 720 | 3 | 0.98525 | 0.99991 | 0.014658 | 0.020232 | -0.0035022 | -0.0020714 | 0.0033973 | -0.015115 |
| C2_ordered | 720 | 9 | 0.97994 | 0.98257 | 0.0026385 | 0.01596 | -0.0089968 | -0.0043246 | 0.0081026 | -0.0030976 |
| F1_ordered | 1440 | 3 | 0.97014 | 0.97541 | 0.0052671 | 0.0053297 | 0.00028879 | -0.00035146 | -3.8674e-08 | -0.0053464 |
| F1_ordered | 1440 | 9 | 0.95766 | 0.96598 | 0.0083181 | 0.0077841 | 0.00033603 | 0.00019795 | -0.0013113 | -0.0085129 |
| F1_ordered | 720 | 3 | 0.97755 | 0.98356 | 0.0060066 | 0.0057996 | -0.00031368 | 0.00052062 | -0.0012871 | -0.0061143 |
| F1_ordered | 720 | 9 | 0.97981 | 0.98831 | 0.0085036 | 0.0084615 | -0.00095312 | 0.00099523 | -0.0023993 | -0.0087438 |
| F2_ordered | 1440 | 3 | 0.97816 | 0.98036 | 0.0022033 | 0.0020315 | -8.9485e-05 | 0.0002613 | 0.00015614 | -0.0022226 |
| F2_ordered | 1440 | 9 | 0.96004 | 0.96149 | 0.0014454 | 0.0012471 | -6.6888e-05 | 0.00026518 | -8.9744e-05 | -0.0014971 |
| F2_ordered | 720 | 3 | 0.98775 | 0.98939 | 0.0016343 | 0.0014121 | -0.00011581 | 0.00033801 | -0.00015862 | -0.0016605 |
| F2_ordered | 720 | 9 | 0.98704 | 0.98803 | 0.00098424 | 0.00098123 | -0.00039508 | 0.00039809 | -0.00041543 | -0.0010169 |
| M1_ordered | 1440 | 3 | 0.9921 | 1.0119 | 0.019822 | 0.024522 | -0.005824 | 0.0011238 | -0.001098 | -0.020248 |
| M1_ordered | 1440 | 9 | 0.97401 | 0.99526 | 0.021248 | 0.032901 | -0.013213 | 0.0015602 | -0.00021907 | -0.021956 |
| M1_ordered | 720 | 3 | 1.0016 | 1.0227 | 0.021047 | 0.023844 | -0.0046606 | 0.0018636 | -0.0025118 | -0.021529 |
| M1_ordered | 720 | 9 | 0.98832 | 1.0077 | 0.019413 | 0.027539 | -0.011133 | 0.0030066 | -0.0032653 | -0.019923 |
| M2_native | 1440 | 3 | 1.0025 | 1.0025 | -6.3989e-05 | 0.00037577 | -0.00039245 | -4.7301e-05 | 0.0041969 | 6.0246e-05 |
| M2_native | 1440 | 9 | 1.0031 | 1.0035 | 0.00045779 | 0.0010506 | 0.00025187 | -0.00084465 | 0.0075326 | -0.00044079 |
| M2_native | 720 | 3 | 1.0047 | 1.0048 | 0.00018396 | 0.0005525 | -0.00035344 | -1.51e-05 | 0.0041283 | -0.00018232 |
| M2_native | 720 | 9 | 1.0057 | 1.0064 | 0.0007318 | 0.00072834 | 0.00020564 | -0.00020219 | 0.003687 | -0.00071712 |

## 4. Transductive interaction contrasts vs C1 reference (within-regime and cross-reference sensitivity)

| Family | Budget | baseline I_NMSE | transductive I_NMSE | delta I_NMSE | trans G_NMSE (target) | trans G_NMSE (C1) | base G_NMSE (C1) | cross-ref trans target vs base C1 | sign-flip participants |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C2 | 1440 | -0.039104 | -0.043785 | -0.0046809 | 0.026558 | 0.070343 | 0.059983 | -0.033425 | 1 |
| C2 | 720 | -0.024534 | -0.016618 | 0.0079164 | 0.017336 | 0.033953 | 0.02985 | -0.012514 | 0 |
| F1 | 1440 | -0.047502 | -0.060913 | -0.013411 | 0.0094294 | 0.070343 | 0.059983 | -0.050553 | 0 |
| F1 | 720 | -0.032104 | -0.038705 | -0.0066003 | -0.0047514 | 0.033953 | 0.02985 | -0.034601 | 1 |
| F2 | 1440 | -0.041866 | -0.051468 | -0.009602 | 0.018875 | 0.070343 | 0.059983 | -0.041108 | 1 |
| F2 | 720 | -0.029142 | -0.032595 | -0.0034532 | 0.0013585 | 0.033953 | 0.02985 | -0.028492 | 1 |
| M1 | 1440 | -0.041894 | -0.05368 | -0.011787 | 0.016662 | 0.070343 | 0.059983 | -0.04332 | 1 |
| M1 | 720 | -0.016561 | -0.01903 | -0.0024695 | 0.014923 | 0.033953 | 0.02985 | -0.014927 | 0 |
| M2 | 1440 | -0.060526 | -0.071407 | -0.010882 | -0.0010647 | 0.070343 | 0.059983 | -0.061047 | 0 |
| M2 | 720 | -0.030864 | -0.035516 | -0.0046511 | -0.0015623 | 0.033953 | 0.02985 | -0.031412 | 2 |

## 5. UBM alternative-scaler condition change and interaction (non-primary; vs P6-B1 Arm A)

| Budget | N | baseline M1 NMSE | alt M1 NMSE | delta vs M1 | delta B² | delta A² | delta U | delta Pearson r | delta R² | C1 baseline NMSE | delta vs C1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1440 | 3 | 0.9921 | 0.99324 | 0.0011379 | 0.00056416 | -0.00089309 | 0.0014668 | -0.0033335 | -0.0011198 | 0.9845 | 0.99324 |
| 1440 | 9 | 0.97401 | 0.97458 | 0.0005741 | -0.00096403 | 0.00081675 | 0.00072138 | -0.0010996 | -0.00050533 | 0.92451 | 0.97458 |
| 720 | 3 | 1.0016 | 1.0019 | 0.00032647 | -6.1406e-05 | -0.0014317 | 0.0018196 | -0.0039354 | -0.00029018 | 0.98381 | 1.0019 |
| 720 | 9 | 0.98832 | 0.98921 | 0.00088967 | -1.9457e-05 | -0.001069 | 0.0019781 | -0.0037583 | -0.00083628 | 0.95396 | 0.98921 |

### UBM alternative interaction vs C1 reference

| Budget | baseline M1 I_NMSE | UBM alternative M1 I_NMSE | delta I_NMSE | baseline G_NMSE (M1) | alt G_NMSE (M1) | base G_NMSE (C1) | sign-flip participants |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1440 | -0.041894 | -0.04133 | 0.00056377 | 0.018089 | 0.018653 | 0.059983 | 2 |
| 720 | -0.016561 | -0.017124 | -0.0005632 | 0.013289 | 0.012726 | 0.02985 | 1 |

- All 28 groups, all 13 metrics, all decomposition terms, calibration/constant/weak diagnostics and all participant-level sorted summaries are in `P6DA_INTERVENTION_RESULTS.json`. Transductive and UBM-alternative regimes are non-deployable sensitivities; no outcome tuning, exclusions, α reselection or target access in fitting/extraction occurred.
