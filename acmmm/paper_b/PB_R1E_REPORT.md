# PB-R1E — Full-Class Intercept Control and External Benchmark Qualification

**Status:** `PB_R1E_COMPLETE_VERIFIED` — Task 1 intercept-moment identity audit and R1D C/D reconciliation; Task 2 frozen-weight full-class offset control F; Task 3 participant-paired E−F, F−C, F−A and direct original-PCA16-teacher contrasts; Task 4 public-source technical qualification of OpenPack (priority) and MM-Fit. No new model training, no architecture changes, no target-label tuning, no outcome selection, no dataset acquisition/execution, and historical PB-R1D/PB-R1C-R/PB-R1C/PB-R1B-R/PB-R1A outputs preserved.

- **Protocol:** `acmmm/paper_b/pbr1e/CMJ_PBR1E_PROTOCOL_FROZEN.json` (v4) SHA-256 `f767f6a6d6e947b6a7c54d6c6725afc2c6a33f095c79dd72c3655624a8ebce71`; worker scoring protocol SHA-256 `90f2213fd4fd4399109f3f28914c2a434d4b622aadaaa18a2663f4b35d97fa63` (v3 preserved); freeze commit `c14a217`; authorized base HEAD `8a3d3606abe6479a9616746542971964d48b51be`; preserved protocol chain v1/v2/v3 in `acmmm/paper_b/pbr1e/CMJ_PBR1E_PROTOCOL_V(1, 2, 3)_PRESERVED.json`.
- **Inherited provenance:** PB-R1A `97adb0d547cc42cdc06979514bb841ca5f5f11445155e3e4ea0c6f4124b91dbb`; PB-R1B `c414fe5ba0ae66f6ec92592e0d8f34e210cc114748b480f9c62a0ba973c71a13`; PB-R1B-R `35beab7f83f005fbd42b8a2d3ddff141c9e3f23bb1e82283983e85ce694efc2e`; PB-R1C v6 `193ba56cbab6746f82d71910979162f85881decb8a6aabe86e401cebbfcad577`; PB-R1C-R `efd038b65ae93ee0f899233880f0c94798f68e7cffb055e1c9da08a1918be41d`; PB-R1D `e8902adda11b1888457d0ffad4e1d3990427a4fc768f3b3e9d98fb29436079b3`; deterministic Haswell OpenBLAS + NumPy X86_V3/AVX2 single-thread environment; tolerances `atol=1e-8`, `rtol=1e-6`, discrete exact, offset residual `<=1e-10`.

## 1. Task 1 — Unregularized student intercept moment identity

**Analytic result.** The inherited PB-R1A/PB-R1B-R soft-distillation objective is `L(W,b) = 0.5||W||_F^2 + C ∑_i CE(q_i, softmax(X_i W + b))` with `C=1`; the intercept/bias `b` is unregularized and the exact softmax shift gauge fixes `b[18]=0` while the solver reconstructs all 19 full-gradient components. At a stationary point, `∂L/∂b_k = C ∑_i (p_ik − q_ik) = 0` for every class `k`; with rows of `p` and `q` summing to 1, this gives `mean_i p_ik = mean_i q_ik` for all 19 classes. The intercept is therefore an exact class-wise moment matching parameter.

**Empirical audit.** All 544 fit instances (`17 rotations × 4 conditions × 2 teacher directions × 2 student representations × 2 variants`, original PB-R1B-R and corrected PB-R1C-R) were reconstructed on selected-anchor rows. Global maximum absolute class-mean probability residual across all 19 classes and all fits: `1.185e-11` (class 0: `7.957e-12`; class 18: `7.377e-12`; maximum class 6: `1.185e-11`). All residuals are finite and below `1e-10`.
Maximum residual original fits `1.185e-11`, corrected fits `7.377e-12`.

**R1D C/D reconciliation.** C targets the corrected teacher selected-anchor mean background probability; D targets the corrected student E selected-anchor IMU mean background probability. Because E satisfies the corrected-fit class-0 moment identity, these targets coincide to numerical precision: max `|target_C − target_D| = 4.348e-12` across 272 cell instances; max `|delta_C − delta_D| = 7.082e-11`; max inconsistency between `|target_C − target_D|` and the absolute corrected class-0 moment residual `4.663e-15`; recomputed versus stored C/D offset differences `0.000e+00`. C and D are therefore class-0 moment-matching special cases, whereas F in Task 2 matches all 19 class moments.

## 2. Task 2 — Full-class post-hoc control F

F freezes original student weights and original intercepts and solves only 18 free additive class offsets `d` with gauge `d[18]=0` on selected-anchor logits `z_original_anchor`, minimizing `mean_i CE(q_corrected_i, softmax(z_original_i + d))` over all 19 classes. Fitting uses selected-anchor IMU rows and corrected teacher targets only; no evaluation observations and no target labels enter fitting. Damped Newton on the convex objective with deterministic initialization and no objective regularization achieved 272/272 accepted cells (failures `0`), maximum all-19 residual `9.818e-13` (acceptance `<=1e-10`), all original feature weights unchanged `True`, and exact `F_logits = A_logits + broadcast(d)` `True`. Foreground ordering was not assumed preserved; F does alter foreground logits/rankings.

| Condition | Teacher | Student | Anchor rows mean | F residual max | F class-0 offset mean | F class-18 offset | W unchanged |
|---|---|---|---:|---:|---:|---:|---|
| 3m_uniform | native | native | 180 | 5.992e-14 | -3.9248 | +0.0000 | True |
| 3m_uniform | native | pca16 | 180 | 6.763e-13 | -2.5816 | +0.0000 | True |
| 3m_uniform | pca16_standardized | native | 180 | 6.926e-13 | +2.7400 | +0.0000 | True |
| 3m_uniform | pca16_standardized | pca16 | 180 | 3.216e-13 | +2.4409 | +0.0000 | True |
| 10m_uniform | native | native | 600 | 1.325e-13 | -3.0282 | +0.0000 | True |
| 10m_uniform | native | pca16 | 600 | 2.741e-13 | -2.2845 | +0.0000 | True |
| 10m_uniform | pca16_standardized | native | 600 | 7.689e-13 | +2.5204 | +0.0000 | True |
| 10m_uniform | pca16_standardized | pca16 | 600 | 3.619e-13 | +2.2672 | +0.0000 | True |
| 30m_uniform | native | native | 1800 | 1.887e-13 | -2.6770 | +0.0000 | True |
| 30m_uniform | native | pca16 | 1800 | 9.818e-13 | -2.2730 | +0.0000 | True |
| 30m_uniform | pca16_standardized | native | 1800 | 1.359e-13 | +2.3799 | +0.0000 | True |
| 30m_uniform | pca16_standardized | pca16 | 1800 | 5.970e-13 | +2.2263 | +0.0000 | True |
| all_pair | native | native | 9127 | 9.240e-13 | -2.3314 | +0.0000 | True |
| all_pair | native | pca16 | 9127 | 1.027e-14 | -2.2081 | +0.0000 | True |
| all_pair | pca16_standardized | native | 9127 | 3.140e-13 | +2.2595 | +0.0000 | True |
| all_pair | pca16_standardized | pca16 | 9127 | 9.186e-13 | +2.2163 | +0.0000 | True |

## 3. Task 3 — Feature-dependent transfer, paired contrasts and direct original-PCA16 comparison

**Primary diagnostic: native teacher, PCA16 student, 10m uniform.** Values are participant-paired mean differences with inherited 10,000-draw 95% bootstrap CIs (17 participants). `E−F` isolates feature-weight/retraining effects; `F−A` and `F−C` are intercept-only effects because original feature weights are frozen; `E−F` cannot be reduced to an intercept-only effect.

| Metric | E−F | F−C | F−A | E_native − A_pca16_original | F_native − A_pca16_original |
|---|---:|---:|---:|---:|---:|
| restricted_macro_f1 | -0.0010 [-0.0071, +0.0050] (+8/-9/0:0) | +0.0118 [+0.0070, +0.0169] (+15/-2/0:0) | +0.0118 [+0.0071, +0.0167] (+15/-2/0:0) | -0.0033 [-0.0165, +0.0090] (+7/-10/0:0) | -0.0023 [-0.0163, +0.0124] (+7/-10/0:0) |
| restricted_balanced_accuracy | +0.0017 [-0.0048, +0.0080] (+10/-7/0:0) | +0.0069 [+0.0022, +0.0120] (+12/-5/0:0) | +0.0069 [+0.0021, +0.0120] (+12/-5/0:0) | -0.0128 [-0.0267, -0.0007] (+9/-8/0:0) | -0.0145 [-0.0284, -0.0023] (+5/-12/0:0) |
| restricted_top1_accuracy | +0.0029 [-0.0035, +0.0092] (+10/-7/0:0) | +0.0063 [+0.0013, +0.0113] (+11/-6/0:0) | +0.0063 [+0.0013, +0.0113] (+11/-6/0:0) | -0.0119 [-0.0269, +0.0002] (+6/-10/0:1) | -0.0148 [-0.0304, -0.0019] (+4/-13/0:0) |
| restricted_nll | -0.1100 [-0.1414, -0.0831] (+0/-17/0:0) | -0.0630 [-0.0775, -0.0494] (+0/-17/0:0) | -0.0630 [-0.0773, -0.0496] (+0/-17/0:0) | +0.1344 [+0.0797, +0.1916] (+13/-4/0:0) | +0.2443 [+0.1863, +0.3076] (+17/-0/0:0) |
| macro_f1 | -0.0013 [-0.0067, +0.0040] (+8/-9/0:0) | +0.0097 [+0.0055, +0.0142] (+14/-3/0:0) | +0.0441 [+0.0324, +0.0563] (+17/-0/0:0) | +0.0026 [-0.0075, +0.0118] (+12/-5/0:0) | +0.0039 [-0.0071, +0.0137] (+10/-7/0:0) |
| foreground_macro_f1 | -0.0021 [-0.0073, +0.0029] (+9/-8/0:0) | +0.0090 [+0.0050, +0.0129] (+14/-3/0:0) | +0.0568 [+0.0459, +0.0677] (+17/-0/0:0) | +0.0022 [-0.0087, +0.0117] (+12/-5/0:0) | +0.0043 [-0.0071, +0.0147] (+10/-7/0:0) |
| nll | -0.0637 [-0.0901, -0.0375] (+2/-15/0:0) | -0.0407 [-0.0508, -0.0304] (+0/-17/0:0) | +0.1462 [+0.0351, +0.2670] (+10/-7/0:0) | +0.1006 [+0.0622, +0.1408] (+14/-3/0:0) | +0.1642 [+0.1287, +0.2073] (+17/-0/0:0) |
| foreground_vs_background_auroc | -0.0118 [-0.0300, +0.0065] (+7/-10/0:0) | +0.0037 [+0.0002, +0.0073] (+10/-7/0:0) | +0.0037 [+0.0002, +0.0071] (+10/-7/0:0) | +0.0023 [-0.0187, +0.0229] (+11/-6/0:0) | +0.0140 [-0.0060, +0.0325] (+12/-5/0:0) |
| foreground_vs_background_auprc | -0.0141 [-0.0295, +0.0003] (+6/-11/0:0) | -0.0023 [-0.0046, -0.0001] (+6/-11/0:0) | -0.0023 [-0.0046, -0.0001] (+6/-11/0:0) | +0.0085 [-0.0048, +0.0199] (+12/-5/0:0) | +0.0226 [+0.0076, +0.0400] (+14/-3/0:0) |

**Primary ranking transitions (10m uniform, native teacher, PCA16 student).** Baseline/target semantics follow the contrast direction; `E−F` compares target E against baseline F, `F−C` target F against baseline C, `F−A` target F against baseline A. Positive rank-diff means worsening rank; negative favors target. Correct→incorrect is baseline correct and target incorrect.

| Contrast | Restricted top-1 baseline/target | Mean rank diff target−baseline | Rank improved | Rank worsened | Correct→incorrect | Incorrect→correct |
|---|---:|---:|---:|---:|---:|---:|
| E−F | 0.2370/0.2399 | -0.0637 | 0.2874 | 0.2690 | 0.0426 | 0.0455 |
| F−C | 0.2307/0.2370 | -0.1232 | 0.2293 | 0.1957 | 0.0201 | 0.0264 |
| F−A | 0.2307/0.2370 | -0.1232 | 0.2293 | 0.1957 | 0.0201 | 0.0264 |

**All budgets and representations (paired differences; restricted foreground macro-F1 and 19-class macro-F1).**

| Condition | Teacher | Student | E−F rMF1 | E−F 19MF1 | F−C rMF1 | F−C 19MF1 | F−A rMF1 | F−A 19MF1 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 3m_uniform | native | native | -0.0094 [-0.0140, -0.0047] | -0.0068 [-0.0102, -0.0032] | +0.0021 [-0.0000, +0.0045] | +0.0016 [-0.0001, +0.0033] | +0.0021 [-0.0000, +0.0045] | +0.0074 [+0.0014, +0.0131] |
| 3m_uniform | native | pca16 | +0.0045 [+0.0012, +0.0081] | +0.0065 [+0.0025, +0.0114] | +0.0049 [+0.0003, +0.0095] | +0.0051 [+0.0021, +0.0081] | +0.0049 [+0.0004, +0.0094] | +0.0139 [+0.0078, +0.0203] |
| 3m_uniform | pca16_standardized | native | +0.0065 [+0.0027, +0.0107] | +0.0033 [+0.0001, +0.0067] | +0.0011 [-0.0005, +0.0026] | +0.0011 [+0.0004, +0.0021] | +0.0011 [-0.0005, +0.0026] | -0.0111 [-0.0191, -0.0052] |
| 3m_uniform | pca16_standardized | pca16 | -0.0001 [-0.0031, +0.0029] | -0.0028 [-0.0053, -0.0003] | -0.0007 [-0.0054, +0.0038] | +0.0025 [+0.0001, +0.0049] | -0.0007 [-0.0054, +0.0037] | -0.0262 [-0.0363, -0.0172] |
| 10m_uniform | native | native | -0.0017 [-0.0062, +0.0030] | -0.0015 [-0.0057, +0.0029] | +0.0041 [+0.0016, +0.0069] | +0.0036 [+0.0018, +0.0055] | +0.0041 [+0.0016, +0.0068] | +0.0105 [+0.0049, +0.0164] |
| 10m_uniform | native | pca16 | -0.0010 [-0.0071, +0.0050] | -0.0013 [-0.0067, +0.0040] | +0.0118 [+0.0070, +0.0169] | +0.0097 [+0.0055, +0.0142] | +0.0118 [+0.0071, +0.0167] | +0.0441 [+0.0324, +0.0563] |
| 10m_uniform | pca16_standardized | native | +0.0056 [+0.0020, +0.0087] | +0.0054 [+0.0032, +0.0078] | -0.0014 [-0.0032, +0.0005] | -0.0002 [-0.0009, +0.0006] | -0.0014 [-0.0031, +0.0005] | -0.0230 [-0.0298, -0.0156] |
| 10m_uniform | pca16_standardized | pca16 | -0.0024 [-0.0080, +0.0028] | +0.0010 [-0.0026, +0.0043] | -0.0025 [-0.0076, +0.0026] | +0.0025 [-0.0008, +0.0055] | -0.0025 [-0.0076, +0.0025] | -0.0552 [-0.0686, -0.0409] |
| 30m_uniform | native | native | -0.0140 [-0.0200, -0.0082] | -0.0111 [-0.0157, -0.0067] | +0.0046 [+0.0021, +0.0069] | +0.0033 [+0.0015, +0.0050] | +0.0046 [+0.0022, +0.0069] | +0.0313 [+0.0225, +0.0404] |
| 30m_uniform | native | pca16 | -0.0054 [-0.0135, +0.0027] | -0.0090 [-0.0155, -0.0030] | +0.0161 [+0.0091, +0.0250] | +0.0101 [+0.0059, +0.0150] | +0.0161 [+0.0093, +0.0253] | +0.0753 [+0.0605, +0.0897] |
| 30m_uniform | pca16_standardized | native | +0.0109 [+0.0060, +0.0162] | +0.0101 [+0.0067, +0.0137] | -0.0019 [-0.0057, +0.0015] | +0.0018 [-0.0002, +0.0039] | -0.0019 [-0.0058, +0.0015] | -0.0399 [-0.0512, -0.0279] |
| 30m_uniform | pca16_standardized | pca16 | +0.0059 [+0.0018, +0.0098] | +0.0128 [+0.0093, +0.0164] | -0.0077 [-0.0124, -0.0024] | +0.0044 [+0.0014, +0.0075] | -0.0077 [-0.0125, -0.0025] | -0.0819 [-0.0998, -0.0627] |
| all_pair | native | native | -0.0166 [-0.0221, -0.0109] | -0.0143 [-0.0200, -0.0086] | +0.0065 [+0.0032, +0.0098] | +0.0044 [+0.0016, +0.0070] | +0.0065 [+0.0032, +0.0098] | +0.0512 [+0.0399, +0.0630] |
| all_pair | native | pca16 | -0.0153 [-0.0212, -0.0093] | -0.0144 [-0.0219, -0.0069] | +0.0143 [+0.0082, +0.0210] | +0.0103 [+0.0050, +0.0161] | +0.0143 [+0.0082, +0.0213] | +0.0935 [+0.0763, +0.1091] |
| all_pair | pca16_standardized | native | +0.0090 [+0.0045, +0.0136] | +0.0114 [+0.0080, +0.0151] | -0.0016 [-0.0064, +0.0037] | +0.0042 [+0.0024, +0.0063] | -0.0016 [-0.0065, +0.0036] | -0.0614 [-0.0753, -0.0466] |
| all_pair | pca16_standardized | pca16 | +0.0091 [+0.0033, +0.0148] | +0.0158 [+0.0120, +0.0200] | -0.0021 [-0.0091, +0.0053] | +0.0034 [-0.0011, +0.0073] | -0.0021 [-0.0092, +0.0052] | -0.0935 [-0.1123, -0.0730] |

**Direct comparison against original PCA16 teacher (all-pair and primary; native teacher arm minus original PCA16 teacher A, same student/budget).**

| Condition | Student | Contrast | Restricted macro-F1 | Restricted balanced acc | Restricted top-1 | Restricted NLL | 19-class macro-F1 | FG macro-F1 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 3m_uniform | native | E_native − A_pca16_original | -0.0030 [-0.0184, +0.0133] | -0.0092 [-0.0268, +0.0106] | -0.0087 [-0.0268, +0.0110] | +1.1503 [+0.9205, +1.3557] | -0.0049 [-0.0165, +0.0080] | -0.0048 [-0.0165, +0.0080] |
| 3m_uniform | native | F_native − A_pca16_original | +0.0064 [-0.0073, +0.0210] | +0.0049 [-0.0107, +0.0219] | +0.0053 [-0.0105, +0.0226] | +0.5085 [+0.1917, +0.7595] | +0.0020 [-0.0091, +0.0140] | +0.0049 [-0.0061, +0.0173] |
| 3m_uniform | pca16 | E_native − A_pca16_original | +0.0029 [-0.0080, +0.0156] | +0.0021 [-0.0127, +0.0175] | +0.0009 [-0.0137, +0.0167] | +0.4318 [+0.3437, +0.5230] | -0.0002 [-0.0098, +0.0096] | +0.0015 [-0.0084, +0.0117] |
| 3m_uniform | pca16 | F_native − A_pca16_original | -0.0015 [-0.0119, +0.0095] | -0.0017 [-0.0148, +0.0123] | -0.0038 [-0.0167, +0.0098] | +0.3821 [+0.2745, +0.4845] | -0.0067 [-0.0152, +0.0017] | -0.0055 [-0.0142, +0.0036] |
| 10m_uniform | native | E_native − A_pca16_original | -0.0141 [-0.0234, -0.0060] | -0.0282 [-0.0413, -0.0162] | -0.0278 [-0.0413, -0.0156] | +1.6950 [+1.5386, +1.8866] | -0.0103 [-0.0170, -0.0041] | -0.0104 [-0.0175, -0.0037] |
| 10m_uniform | native | F_native − A_pca16_original | -0.0124 [-0.0199, -0.0048] | -0.0282 [-0.0379, -0.0188] | -0.0278 [-0.0386, -0.0174] | +1.2184 [+1.0025, +1.4718] | -0.0088 [-0.0147, -0.0029] | -0.0063 [-0.0125, -0.0003] |
| 10m_uniform | pca16 | E_native − A_pca16_original | -0.0033 [-0.0165, +0.0090] | -0.0128 [-0.0267, -0.0007] | -0.0119 [-0.0269, +0.0002] | +0.1344 [+0.0797, +0.1916] | +0.0026 [-0.0075, +0.0118] | +0.0022 [-0.0087, +0.0117] |
| 10m_uniform | pca16 | F_native − A_pca16_original | -0.0023 [-0.0163, +0.0124] | -0.0145 [-0.0284, -0.0023] | -0.0148 [-0.0304, -0.0019] | +0.2443 [+0.1863, +0.3076] | +0.0039 [-0.0071, +0.0137] | +0.0043 [-0.0071, +0.0147] |
| 30m_uniform | native | E_native − A_pca16_original | -0.0109 [-0.0223, -0.0003] | -0.0264 [-0.0392, -0.0143] | -0.0258 [-0.0389, -0.0133] | +1.4297 [+1.2912, +1.5615] | -0.0085 [-0.0165, -0.0007] | -0.0087 [-0.0178, -0.0001] |
| 30m_uniform | native | F_native − A_pca16_original | +0.0030 [-0.0068, +0.0129] | -0.0110 [-0.0222, +0.0006] | -0.0107 [-0.0224, +0.0014] | +1.1694 [+1.0366, +1.3372] | +0.0026 [-0.0048, +0.0103] | +0.0039 [-0.0044, +0.0124] |
| 30m_uniform | pca16 | E_native − A_pca16_original | +0.0202 [+0.0044, +0.0351] | +0.0114 [-0.0030, +0.0253] | +0.0124 [-0.0026, +0.0274] | -0.0402 [-0.1167, +0.0241] | +0.0178 [+0.0049, +0.0300] | +0.0163 [+0.0025, +0.0295] |
| 30m_uniform | pca16 | F_native − A_pca16_original | +0.0256 [+0.0114, +0.0402] | +0.0177 [+0.0048, +0.0310] | +0.0177 [+0.0042, +0.0315] | -0.0224 [-0.0679, +0.0212] | +0.0268 [+0.0144, +0.0383] | +0.0277 [+0.0147, +0.0401] |
| all_pair | native | E_native − A_pca16_original | -0.0007 [-0.0092, +0.0075] | -0.0140 [-0.0228, -0.0055] | -0.0140 [-0.0234, -0.0049] | +0.3839 [+0.3086, +0.4511] | +0.0027 [-0.0034, +0.0089] | +0.0016 [-0.0052, +0.0084] |
| all_pair | native | F_native − A_pca16_original | +0.0159 [+0.0074, +0.0247] | +0.0021 [-0.0071, +0.0115] | +0.0018 [-0.0074, +0.0115] | +0.5492 [+0.4967, +0.6012] | +0.0170 [+0.0082, +0.0257] | +0.0180 [+0.0084, +0.0274] |
| all_pair | pca16 | E_native − A_pca16_original | +0.0310 [+0.0195, +0.0425] | +0.0253 [+0.0149, +0.0361] | +0.0253 [+0.0138, +0.0372] | -0.0702 [-0.1586, -0.0058] | +0.0286 [+0.0219, +0.0351] | +0.0280 [+0.0208, +0.0350] |
| all_pair | pca16 | F_native − A_pca16_original | +0.0463 [+0.0354, +0.0567] | +0.0390 [+0.0280, +0.0503] | +0.0381 [+0.0266, +0.0492] | -0.0714 [-0.1245, -0.0215] | +0.0431 [+0.0316, +0.0544] | +0.0453 [+0.0334, +0.0568] |

**Per-class restricted recall changes (primary 10m uniform, native/PCA16; positive favors target arm).**

| Class | E−F | F−C | F−A | E_native−A_pca16_orig | F_native−A_pca16_orig |
|---:|---:|---:|---:|---:|---:|
| 1 | -0.0116 | -0.0077 | -0.0077 | +0.0780 | +0.0896 |
| 2 | -0.0047 | -0.0186 | -0.0186 | +0.0215 | +0.0262 |
| 3 | -0.0095 | -0.0179 | -0.0179 | +0.0728 | +0.0823 |
| 4 | +0.0044 | -0.0306 | -0.0306 | +0.1023 | +0.0979 |
| 5 | +0.0002 | -0.0024 | -0.0024 | +0.0623 | +0.0621 |
| 6 | +0.0158 | +0.0287 | +0.0287 | -0.0168 | -0.0326 |
| 7 | -0.0006 | +0.0358 | +0.0358 | -0.0810 | -0.0803 |
| 8 | -0.0058 | +0.0308 | +0.0308 | -0.0122 | -0.0064 |
| 9 | +0.0273 | +0.0173 | +0.0173 | +0.0186 | -0.0087 |
| 10 | +0.0056 | +0.0483 | +0.0483 | -0.2054 | -0.2109 |
| 11 | -0.0074 | +0.0199 | +0.0199 | -0.1183 | -0.1109 |
| 12 | +0.0169 | +0.0296 | +0.0296 | -0.0307 | -0.0476 |
| 13 | +0.0581 | +0.0097 | +0.0097 | +0.0834 | +0.0253 |
| 14 | +0.0248 | -0.0424 | -0.0424 | +0.0102 | -0.0146 |
| 15 | +0.0239 | -0.0409 | -0.0409 | +0.0028 | -0.0211 |
| 16 | -0.0202 | +0.0150 | +0.0150 | +0.0045 | +0.0246 |
| 17 | -0.0088 | -0.0299 | -0.0299 | +0.0089 | +0.0177 |
| 18 | -0.0774 | +0.0797 | +0.0797 | -0.2292 | -0.1518 |

Full per-class recall changes for all 64 contrasts and all conditions are in `PB_R1E_RESULTS.json` and `CMJ_PBR1E_COMPARISON_TABLE.csv`; all 16-condition/teacher/student grids and all-pair ranking transitions are reported separately there. Machine-readable contrast keys are `E_minus_F`, `F_minus_C`, `F_minus_A`, and direct comparator keys `E_native_minus_A_pca16_original` / `F_native_minus_A_pca16_original`.

**Mechanism interpretation.** At the primary 10m uniform native/PCA16 cell, F−A restricted macro-F1 is `+0.0118 [+0.0071,+0.0167]`, F−C is identical on restricted metrics because C shifts only class 0 and therefore leaves restricted foreground probabilities/rankings unchanged, while F−C improves 19-class macro-F1 `+0.0097 [+0.0055,+0.0142]` and NLL `-0.0407`. E−F on restricted macro-F1 is `-0.0010 [-0.0071,+0.0050]` (not a feature-weight advantage), while E−F restricted NLL is `-0.1100 [-0.1414,-0.0831]` and 19-class NLL `-0.0637 [-0.0901,-0.0375]`; at all-pair, E−F is negative for native teacher (`-0.0166` restricted macro-F1 native/native; `-0.0153` native/PCA16) and positive for PCA16 teacher (`+0.0090`/`+0.0091`). Thus full-class intercept-only F absorbs much or all of the corrected-teacher macro-F1 benefit at 10m primary; feature-weight retraining (E) changes probability calibration and can help or hurt foreground ranking depending on teacher direction/budget, rather than uniformly adding foreground discrimination beyond F. This is an intercept-only versus feature-weight distinction, not a claim of a universal teacher-side gain.

## 4. Task 4 — External benchmark technical qualification (no acquisition/execution)

Public official documentation, repository metadata, API metadata and HTTP HEAD only were inspected; no dataset, checkpoint or package was downloaded, installed or executed. Local cache scan over the searched roots found 0 OpenPack/MM-Fit paths and no importable OpenPack/OpenPack-Torch/MM-Fit modules. Full machine-readable matrix: `CMJ_PBR1E_BENCHMARK_QUALIFICATION.json` and `CMJ_PBR1E_BENCHMARK_QUALIFICATION_MATRIX.csv`; independent source verification: `acmmm/paper_b/pbr1e/CMJ_PBR1E_SOURCE_VERIFICATION.json` (status `VERIFIED`, 83/83 checks, failures 0).

**Pinned sources:** OpenPack dataset `0485a97c508c74018320dfc3eb90a1b6bc2d7d54`; OpenPack-torch `1be49f8180c1606d82f05687d1740a6a4ad41506`; OpenPack-toolkit `8e3f0ac2b763ed661f8848ffb753148dc7bab510`; OpenPack website `65484de9636294e06fc36bf0d0e394be739503a1`; MM-Fit starter repo `e4b6b7e1fff68e3d93130ed087d23593c9016c94`; MM-Fit Zenodo record `7672767` (DOI `10.5281/zenodo.7672767`, CC-BY-4.0); MM-Fit archive HEAD Content-Length `1742309258` bytes.

### OpenPack (priority 1)

- **Modalities/rates:** 4 ATR TSND151 IMUs at 30 Hz (acc+gyro+quaternion, wrists/upper arms); 2 Empatica E4 (acc 32 Hz, BVP 64 Hz, EDA 4 Hz, temperature 4 Hz); Azure Kinect DK 15 Hz 2D/3D keypoints and 16-bit depth; RealSense 15 Hz depth; Velodyne LiDAR point cloud; IoT/meta/annotations; RGB images are separate Google-Drive-only data under the academic-only OpenPack (+RGB) license.
- **Synchronization/annotation/background:** separate timestamped sensor files; 1-second timeslots by discarding sub-second unix time; preprocessed 4-ATR+operation-label CSV at 30 Hz. Expert operations have start/end segment annotations; benchmark `openpack-operations-1hz` supplies 1-second labels; 10 operation classes + Null classes (8105 Null / 8106 Exclude), with Null ignored in official evaluation. Dataset stats: 53 h, 20,129 operation and 52,529 action instances.
- **Participant-disjoint feasibility:** 21 subject IDs map to 16 distinct people with five alias pairs (`U0103/U0210`, `U0105/U0202`, `U0107/U0205`, `U0108/U0203`, `U0110/U0204`). Official Challenge 2022 split (train 44 sessions/11 users, val 7 sessions, test 4 sessions, submission 22 sessions) is session-disjoint but not participant-disjoint; strict subject-disjoint evaluation requires grouping aliases and a custom split.
- **Official metric/splits/visual features:** macro-average F1 over 10 classes on 1-second timeslots ignoring Null; baseline U-Net/DeepConvLSTM (IMU) and ST-GCN (2D keypoints); keypoints available in Zenodo/Google Drive, depth/LiDAR Google Drive only, RGB separate academic license; no provided semantic segmentation features.
- **Storage/preprocessing/compute:** official file index lists 22 Zenodo zip archives `5,512,846,377` B (~5.13 GiB), extracted tree `14,523,605,094` B (~13.53 GiB), combined `20,036,451,471` B (~18.66 GiB); Google-Drive RGB/depth/LiDAR size not published in file index (UNVERIFIED). Separate timestamped streams; preprocessed IMU CSV; openpack-torch baseline window 1800 (60 s at 30 Hz), batch 32, 300–1000 epochs (debug 5–10 epochs); Python ^3.8, torch ^2.1, Lightning ^2.1, openpack-toolkit 1.0.1. Official hardware minimum not stated; GPU-scale for full training, CPU-only realistic only for debug/small IMU runs.
- **License/access:** data CC BY-NC-SA 4.0 (non-commercial); code MIT; RGB variant academic-only, no redistribution/commercial use; no local cache/dataset acquired.

### MM-Fit (priority 2)

- **Modalities/rates/sync:** Orbbec Astra Pro RGB 30 Hz/depth 30 Hz; eSense earbud acc/gyro 90 Hz; 2× TicWatch Pro acc/gyro 100 Hz + HR 1 Hz; Samsung S7 acc/gyro 210 Hz + magnetometer 100 Hz; Huawei P20 acc/gyro 500 Hz + magnetometer 65 Hz; 2D COCO 18-joint and 3D Human3.6M 17-joint pose estimates; data points carry timestamps referenced to left RGB-D camera frame.
- **Annotation/background:** labels are per-workout `(Start Frame, End Frame, Repetition Count, Activity)` set intervals, not dense per-repetition boundaries; 10 exercise classes plus `non_activity` class 10 assigned outside intervals and retained as an 11th baseline class (unlike OpenPack's ignored Null). Mapping lists 21 workout IDs `w00`–`w20` across 10 participants.
- **Participant-disjoint feasibility/splits/metrics:** recommended train/val/test/unseen_test workout splits; mapping shows standard train/val/test share participants 0,1 (not participant-disjoint), while official unseen_test participants {2,3,4,9} are disjoint from train+val {0,1,5,6,7,8}. Starter code reports window accuracy; no broader official leaderboard metric found in inspected official materials (UNVERIFIED). Small 10-participant pool with single-workout participants limits strict 3-way subject-disjoint splits.
- **Visual features/storage/license/access:** 2D/3D pose arrays included; Zenodo record 7672767 has 21 `*_rgb.mp4` files totaling `39,109,960,473` B (~39.11 GB / 36.42 GiB, CC-BY-4.0); sensor/pose archive `mm-fit.zip` HEAD is `1,742,309,258` B (~1.74 GB / 1.62 GiB); combined public archives `40,852,269,731` B (~40.85 GB); extracted/additional depth/RGB-D storage unquantified (UNVERIFIED). Starter repo MIT; main archive license not explicit in inspected pages (UNVERIFIED; contact authors).
- **Preprocessing/compute:** per-workout `.npy` arrays + label CSV; demo window 5 s/stride 0.2 s, batch 128, 25 epochs, 11 classes, lr 0.001; legacy env Python 3.6.12/PyTorch 1.6.0(CUDA 10.1)/torchvision 0.7.0/numpy 1.19.1/pandas 1.1.3/scipy 1.5.2; device auto-selects CUDA else CPU; GPU recommended for multimodal training, CPU-only smoke possible only for small sensor subsets; no official hardware minimum stated.

## 5. Independent verification, preserved failures and resources

- **Receipts:** task1 `29/29`, task2 `22/22`, task3 `34/34`, task4 `33/33`; all `VERIFIED` with failures 0. Tolerances `atol=1e-8`, `rtol=1e-6`, discrete exact, offset acceptance `<=1e-10`; independent verifier contains no production PB-R1E/PB-R1D/PB-R1C-R/PB-R1C/PB-R1A imports.
- **Historical preservation:** PB-R1D public/private outputs (`23` public, `18` private), PB-R1C-R public/private, PB-R1C private, PB-R1B-R public/private files byte-preserved; R1D A/C/E metric checks `3264` all close with max diff `0.0`; R1D C/D offset/target checks `1088` all close.
- **Preserved failures/attempts:** worker attempt1 job `15561797` failed before any rotation output (`AttributeError` missing common-module alias; protocol v1 preserved); worker attempt2 job `15561804` failed before any rotation output (inherited recursive metrics comparator did not handle restricted per-class recall list; protocol v2 preserved); aggregate attempt1 job `15561844` failed before any public aggregate output (transition-key tuple sorting `None`/str; protocol v3 preserved). Source-verification local attempt1 failed 3/83 before script parsing/whitespace normalization; verifier stage3 attempt1 (`15561969`) failed due a verifier local-variable scoping bug and local debug attempt2 preserved, then rerun `15561986` VERIFIED 34/34. All fixes were verifier/alias/reporting/script only with no scoring/tolerance change; scoring workers ran under v3 protocol; aggregate under v4 (`worker_protocol_sha256` recorded).
- **Resources:** CPU `0.8136` core-hours / 10 cap (Slurm `0.4136` + local conservative `0.40`); GPU `0`; private `20,717,095` B / 2 GiB cap; public additions `5,714,625` B / 12 MB cap; downloads `0`; installations `0`; failed Slurm attempts preserved `7` plus local source-verify failure preserved.
- **Limitations:** development cohort WEAR `sbj_1..17` only; no sealed/`sbj_0` data; no PB-R1E model training; participant bootstrap over rotation means is descriptive; F has a convex moment-matching objective but finite-solution feasibility is only verified empirically for these targets; external qualification is documentation/repository metadata only, with RGB/depth storage and some license/hardware details explicitly UNVERIFIED; no PB-R2/new data/redesign/gate changes authorized.

**STOP after PB-R1E** — no PB-R2/follow-on/new data/redesign/gate changes without explicit new authorization.
