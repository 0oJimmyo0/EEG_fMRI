# PB-R1C-R — Background Probability Matching Correction

**Status:** `PB_R1C_R_COMPLETE_VERIFIED` — specification-discrepancy erratum and corrected bidirectional mean background-probability matching diagnostics with participant-paired 95% CIs. Historical PB-R1C raw-logit intervention results are preserved unchanged as historical evidence; no new methods beyond the requested correction, no target-label tuning, no retrospective gates.

- **Protocol:** `acmmm/paper_b/pbr1cr/CMJ_PBR1CR_PROTOCOL_FROZEN.json` SHA-256 `efd038b65ae93ee0f899233880f0c94798f68e7cffb055e1c9da08a1918be41d`; freeze commit `3131ce106d09c7e87ce69250d07748b462cf7b40`; base HEAD `33386c59a648975fadf88818b30e4cdf2001b1c7`.
- **Inherited provenance:** PB-R1A protocol `97adb0d547cc42cdc06979514bb841ca5f5f11445155e3e4ea0c6f4124b91dbb`; PB-R1B `c414fe5ba0ae66f6ec92592e0d8f34e210cc114748b480f9c62a0ba973c71a13`; PB-R1B-R `35beab7f83f005fbd42b8a2d3ddff141c9e3f23bb1e82283983e85ce694efc2e`; PB-R1C v6 `193ba56cbab6746f82d71910979162f85881decb8a6aabe86e401cebbfcad577`; historical PB-R1C public/private dependencies byte-preserved.
- **Erratum:** `acmmm/paper_b/pbr1cr/CMJ_PBR1CR_BACKGROUND_MATCH_ERRATUM.json` SHA-256 `f47b28250c0b69f2049d7ebbdeca35b55f56be62c18d6f4fd2ca82272f4dcdeb`; discrepancy confirmed; corrected new variant `bidirectional_bg_prob_match`; historical variant `bidirectional_bg_logit_match` preserved unchanged.
- **Scope:** development cohort `sbj_1..17`, CPU-only Slurm; no sealed/`sbj_0`/downloads/installations/GPU/new datasets/redesign; inherited deterministic Haswell OpenBLAS + NumPy X86_V3/AVX2 environment, splits, manifests, solver, metrics and bootstrap. Tolerances `atol=1e-8`, `rtol=1e-6`, discrete exact; matching residual `<=1e-10`; student solver `grad_inf<=1e-8`.

## 1. Specification audit and correction

- **Discrepancy confirmed:** Logit-mean matching does not equalize mean softmax background probabilities because softmax is nonlinear; raw-logit shifts produce large mean-probability discrepancies and opposite-direction overshoots.
- **Historical raw-logit behavior (all 17 rotations ×4 conditions):** max absolute mean-BG-probability error vs intended reference was `0.2677`, mean `0.1349`; PB-R1C outputs remain byte-identical.
- **Correction:** z_adj = z + delta * e0; solve mean(softmax(z_adj)[:,0]) = q by stable bracketed scalar root finding on sigmoid(delta + z_i0 - logsumexp(z_i1:)); require |residual|<=1e-10; residual `<=1e-10`; foreground logits/pairwise differences preserved exactly; no labels used; both directions independently matched to the other original teacher's mean BG probability.

### Probability-matching provenance by condition/direction (mean over 17 rotations)

| Condition | Source teacher → reference teacher | Target reference mean BG prob | Source original mean BG prob | Historical raw-logit matched mean BG prob | Corrected adjusted mean BG prob | Delta mean (min–max) | Max residual |
|---|---|---:|---:|---:|---:|---:|---:|
| 3m_uniform | native → pca16_standardized | 0.1405 | 0.4880 | 0.2597 | 0.1405 | -7.0521 (-9.7879–-2.1323) | 9.71e-17 |
| 3m_uniform | pca16_standardized → native | 0.4880 | 0.1405 | 0.6166 | 0.4880 | +3.0325 (+1.1255–+4.5103) | 2.22e-16 |
| 10m_uniform | native → pca16_standardized | 0.1592 | 0.5078 | 0.2643 | 0.1592 | -7.0078 (-9.9247–-3.9366) | 8.05e-16 |
| 10m_uniform | pca16_standardized → native | 0.5078 | 0.1592 | 0.6684 | 0.5078 | +3.0097 (+1.5613–+4.1336) | 2.78e-16 |
| 30m_uniform | native → pca16_standardized | 0.1589 | 0.5108 | 0.2600 | 0.1589 | -7.1231 (-9.1719–-4.1273) | 2.78e-16 |
| 30m_uniform | pca16_standardized → native | 0.5108 | 0.1589 | 0.6866 | 0.5108 | +2.9984 (+1.7898–+4.0191) | 6.66e-16 |
| all_pair | native → pca16_standardized | 0.1633 | 0.5216 | 0.2604 | 0.1633 | -6.9622 (-9.1613–-4.2143) | 3.89e-16 |
| all_pair | pca16_standardized → native | 0.5216 | 0.1633 | 0.7030 | 0.5216 | +2.9794 (+1.7642–+3.9631) | 7.77e-16 |

- **Required matching property checks:** all 17 rotations ×4 conditions ×2 directions passed residual `<=1e-10`, common per-example logit offset invariance (`delta` diff max `1.78e-15`, prob diff max `1.78e-15`), identity self-match (`|delta|` max `0.00e+00`), monotonicity (minimum local step `1.705e-02`, derivative min `2.453e-02`), and exact foreground logit/pairwise-difference preservation (`max diff 0.00e+00`).

## 2. Direct scientific contrasts (participant-paired difference, 95% CI, positive/negative/0)

All values are paired 10,000-draw participant bootstrap differences. Full metrics for all 112 contrasts (7 metrics each), per-class precision/recall/F1 changes and all conditions are in JSON/CSV.

### 3m_uniform

| Student | Contrast | macro-F1 diff [95% CI] (+/-/0) | FG-F1 diff [95% CI] (+/-/0) | NLL diff [95% CI] | Brier diff [95% CI] | Entropy diff [95% CI] | BG-mass diff [95% CI] |
|---|---|---|---:|---:|---:|---:|---:|
| native | native_corrected_minus_native_original_3m_uniform_Snative | +0.0006 [-0.0052, +0.0064] (+11/-6/0:0) | +0.0127 [+0.0059, +0.0193] (+13/-4/0:0) | +0.5480 [+0.3682, +0.7403] | +0.1356 [+0.0969, +0.1748] | +0.1292 [+0.1044, +0.1544] | -0.3570 [-0.3970, -0.3158] |
| native | pca16_corrected_minus_pca16_original_3m_uniform_Snative | -0.0078 [-0.0169, -0.0013] (+5/-12/0:0) | -0.0212 [-0.0317, -0.0128] (+1/-16/0:0) | -0.4799 [-0.6374, -0.3341] | -0.1243 [-0.1652, -0.0841] | -0.1301 [-0.1511, -0.1078] | +0.3582 [+0.3199, +0.3974] |
| native | native_corrected_minus_pca16_original_3m_uniform_Snative | -0.0049 [-0.0162, +0.0077] (+5/-12/0:0) | -0.0048 [-0.0164, +0.0081] (+5/-12/0:0) | +1.1357 [+0.9876, +1.2997] | +0.1115 [+0.0893, +0.1336] | -0.0994 [-0.1095, -0.0878] | +0.0187 [+0.0046, +0.0339] |
| native | native_original_minus_pca16_corrected_3m_uniform_Snative | +0.0024 [-0.0055, +0.0101] (+8/-9/0:0) | +0.0037 [-0.0046, +0.0119] (+9/-8/0:0) | +1.0677 [+0.9379, +1.1958] | +0.1002 [+0.0767, +0.1271] | -0.0985 [-0.1099, -0.0859] | +0.0175 [-0.0136, +0.0441] |
| native | native_corrected_minus_historical_rawlogit_3m_uniform_Snative | -0.0034 [-0.0059, -0.0008] (+4/-13/0:0) | +0.0029 [+0.0002, +0.0056] (+10/-7/0:0) | +0.2493 [+0.1543, +0.3495] | +0.0538 [+0.0387, +0.0693] | +0.0433 [+0.0331, +0.0538] | -0.1232 [-0.1408, -0.1060] |
| native | pca16_corrected_minus_historical_rawlogit_3m_uniform_Snative | +0.0130 [+0.0097, +0.0161] (+16/-1/0:0) | +0.0145 [+0.0110, +0.0178] (+16/-1/0:0) | -0.1242 [-0.2031, -0.0522] | -0.0234 [-0.0428, -0.0039] | +0.0902 [+0.0730, +0.1092] | -0.1448 [-0.1650, -0.1264] |
| pca16 | native_corrected_minus_native_original_3m_uniform_Spca16 | +0.0204 [+0.0139, +0.0267] (+15/-2/0:0) | +0.0333 [+0.0267, +0.0395] (+17/-0/0:0) | +0.1120 [-0.0065, +0.2347] | +0.0911 [+0.0519, +0.1315] | +0.1746 [+0.1483, +0.2021] | -0.3471 [-0.3823, -0.3118] |
| pca16 | pca16_corrected_minus_pca16_original_3m_uniform_Spca16 | -0.0290 [-0.0393, -0.0200] (+0/-17/0:0) | -0.0402 [-0.0511, -0.0308] (+0/-17/0:0) | -0.1755 [-0.2841, -0.0753] | -0.0691 [-0.1094, -0.0308] | -0.1780 [-0.2025, -0.1526] | +0.3473 [+0.3104, +0.3841] |
| pca16 | native_corrected_minus_pca16_original_3m_uniform_Spca16 | -0.0002 [-0.0099, +0.0097] (+8/-9/0:0) | +0.0015 [-0.0079, +0.0121] (+7/-10/0:0) | +0.3065 [+0.2270, +0.3894] | +0.0532 [+0.0327, +0.0757] | -0.0682 [-0.0807, -0.0568] | +0.0063 [-0.0057, +0.0175] |
| pca16 | native_original_minus_pca16_corrected_3m_uniform_Spca16 | +0.0084 [+0.0022, +0.0146] (+13/-4/0:0) | +0.0084 [+0.0018, +0.0149] (+13/-4/0:0) | +0.3700 [+0.2821, +0.4489] | +0.0311 [+0.0161, +0.0455] | -0.0648 [-0.0734, -0.0565] | +0.0060 [-0.0160, +0.0292] |
| pca16 | native_corrected_minus_historical_rawlogit_3m_uniform_Spca16 | +0.0049 [+0.0005, +0.0092] (+12/-5/0:0) | +0.0130 [+0.0090, +0.0171] (+17/-0/0:0) | +0.1464 [+0.0893, +0.2075] | +0.0588 [+0.0409, +0.0775] | +0.0488 [+0.0383, +0.0611] | -0.1241 [-0.1474, -0.1029] |
| pca16 | pca16_corrected_minus_historical_rawlogit_3m_uniform_Spca16 | +0.0159 [+0.0117, +0.0205] (+17/-0/0:0) | +0.0171 [+0.0129, +0.0216] (+17/-0/0:0) | -0.2281 [-0.3059, -0.1594] | -0.0459 [-0.0642, -0.0277] | +0.1081 [+0.0923, +0.1254] | -0.1281 [-0.1422, -0.1142] |

### 10m_uniform

| Student | Contrast | macro-F1 diff [95% CI] (+/-/0) | FG-F1 diff [95% CI] (+/-/0) | NLL diff [95% CI] | Brier diff [95% CI] | Entropy diff [95% CI] | BG-mass diff [95% CI] |
|---|---|---|---:|---:|---:|---:|---:|
| native | native_corrected_minus_native_original_10m_uniform_Snative | +0.0090 [+0.0036, +0.0142] (+13/-4/0:0) | +0.0215 [+0.0169, +0.0264] (+17/-0/0:0) | +0.5784 [+0.4446, +0.7188] | +0.1094 [+0.0717, +0.1484] | +0.1394 [+0.1137, +0.1642] | -0.3093 [-0.3470, -0.2699] |
| native | pca16_corrected_minus_pca16_original_10m_uniform_Snative | -0.0176 [-0.0232, -0.0110] (+2/-15/0:0) | -0.0314 [-0.0381, -0.0241] (+1/-16/0:0) | -0.4101 [-0.5352, -0.2896] | -0.1060 [-0.1489, -0.0640] | -0.1426 [-0.1625, -0.1173] | +0.3383 [+0.2997, +0.3743] |
| native | native_corrected_minus_pca16_original_10m_uniform_Snative | -0.0103 [-0.0171, -0.0043] (+3/-14/0:0) | -0.0104 [-0.0176, -0.0038] (+4/-13/0:0) | +1.3902 [+1.2070, +1.6175] | +0.1014 [+0.0827, +0.1198] | -0.0821 [-0.0971, -0.0668] | +0.0108 [+0.0031, +0.0193] |
| native | native_original_minus_pca16_corrected_10m_uniform_Snative | -0.0017 [-0.0075, +0.0041] (+7/-10/0:0) | -0.0005 [-0.0064, +0.0055] (+8/-9/0:0) | +1.2219 [+1.0237, +1.4797] | +0.0979 [+0.0832, +0.1121] | -0.0788 [-0.0869, -0.0704] | -0.0182 [-0.0354, -0.0006] |
| native | native_corrected_minus_historical_rawlogit_10m_uniform_Snative | +0.0006 [-0.0012, +0.0030] (+6/-11/0:0) | +0.0065 [+0.0039, +0.0097] (+16/-1/0:0) | +0.2574 [+0.1971, +0.3157] | +0.0479 [+0.0352, +0.0614] | +0.0335 [+0.0241, +0.0432] | -0.0927 [-0.1108, -0.0756] |
| native | pca16_corrected_minus_historical_rawlogit_10m_uniform_Snative | +0.0194 [+0.0140, +0.0252] (+16/-1/0:0) | +0.0214 [+0.0163, +0.0266] (+17/-0/0:0) | -0.1373 [-0.2051, -0.0662] | -0.0349 [-0.0601, -0.0095] | +0.1140 [+0.0996, +0.1267] | -0.1740 [-0.1878, -0.1607] |
| pca16 | native_corrected_minus_native_original_10m_uniform_Spca16 | +0.0428 [+0.0306, +0.0556] (+17/-0/0:0) | +0.0547 [+0.0440, +0.0661] (+17/-0/0:0) | +0.0825 [-0.0366, +0.2099] | +0.0639 [+0.0250, +0.1045] | +0.2097 [+0.1791, +0.2415] | -0.3443 [-0.3786, -0.3129] |
| pca16 | pca16_corrected_minus_pca16_original_10m_uniform_Spca16 | -0.0542 [-0.0674, -0.0399] (+2/-15/0:0) | -0.0668 [-0.0810, -0.0519] (+0/-17/0:0) | -0.1487 [-0.2582, -0.0437] | -0.0579 [-0.0995, -0.0182] | -0.1953 [-0.2204, -0.1691] | +0.3471 [+0.3159, +0.3795] |
| pca16 | native_corrected_minus_pca16_original_10m_uniform_Spca16 | +0.0026 [-0.0074, +0.0119] (+12/-5/0:0) | +0.0022 [-0.0082, +0.0117] (+12/-5/0:0) | +0.1006 [+0.0612, +0.1428] | +0.0204 [+0.0084, +0.0330] | -0.0240 [-0.0356, -0.0119] | +0.0026 [-0.0054, +0.0116] |
| pca16 | native_original_minus_pca16_corrected_10m_uniform_Spca16 | +0.0140 [+0.0051, +0.0230] (+13/-4/0:0) | +0.0143 [+0.0050, +0.0233] (+13/-4/0:0) | +0.1667 [+0.1110, +0.2230] | +0.0144 [+0.0031, +0.0259] | -0.0384 [-0.0481, -0.0307] | -0.0003 [-0.0103, +0.0123] |
| pca16 | native_corrected_minus_historical_rawlogit_10m_uniform_Spca16 | +0.0068 [-0.0003, +0.0145] (+11/-6/0:0) | +0.0137 [+0.0079, +0.0204] (+17/-0/0:0) | +0.1315 [+0.0820, +0.1851] | +0.0489 [+0.0355, +0.0622] | +0.0477 [+0.0353, +0.0612] | -0.1038 [-0.1232, -0.0856] |
| pca16 | pca16_corrected_minus_historical_rawlogit_10m_uniform_Spca16 | +0.0301 [+0.0235, +0.0379] (+17/-0/0:0) | +0.0317 [+0.0248, +0.0394] (+17/-0/0:0) | -0.2580 [-0.3174, -0.1974] | -0.0732 [-0.0966, -0.0484] | +0.1448 [+0.1360, +0.1537] | -0.1666 [-0.1772, -0.1556] |

### 30m_uniform

| Student | Contrast | macro-F1 diff [95% CI] (+/-/0) | FG-F1 diff [95% CI] (+/-/0) | NLL diff [95% CI] | Brier diff [95% CI] | Entropy diff [95% CI] | BG-mass diff [95% CI] |
|---|---|---|---:|---:|---:|---:|---:|
| native | native_corrected_minus_native_original_30m_uniform_Snative | +0.0202 [+0.0116, +0.0291] (+15/-2/0:0) | +0.0326 [+0.0250, +0.0407] (+17/-0/0:0) | +0.4286 [+0.2649, +0.5969] | +0.0921 [+0.0512, +0.1354] | +0.1823 [+0.1581, +0.2045] | -0.3171 [-0.3470, -0.2839] |
| native | pca16_corrected_minus_pca16_original_30m_uniform_Snative | -0.0298 [-0.0401, -0.0189] (+1/-16/0:0) | -0.0437 [-0.0547, -0.0325] (+1/-16/0:0) | -0.2699 [-0.4093, -0.1336] | -0.0893 [-0.1356, -0.0443] | -0.1752 [-0.1901, -0.1562] | +0.3354 [+0.3057, +0.3620] |
| native | native_corrected_minus_pca16_original_30m_uniform_Snative | -0.0085 [-0.0167, -0.0006] (+6/-11/0:0) | -0.0087 [-0.0179, -0.0002] (+7/-10/0:0) | +1.0863 [+0.9439, +1.2276] | +0.0844 [+0.0686, +0.0987] | -0.0643 [-0.0751, -0.0533] | +0.0070 [-0.0003, +0.0171] |
| native | native_original_minus_pca16_corrected_30m_uniform_Snative | +0.0010 [-0.0044, +0.0062] (+10/-7/0:0) | +0.0024 [-0.0026, +0.0075] (+10/-7/0:0) | +0.9277 [+0.8271, +1.0501] | +0.0816 [+0.0669, +0.0993] | -0.0714 [-0.0811, -0.0629] | -0.0113 [-0.0239, +0.0032] |
| native | native_corrected_minus_historical_rawlogit_30m_uniform_Snative | +0.0034 [-0.0009, +0.0078] (+11/-6/0:0) | +0.0098 [+0.0064, +0.0133] (+16/-1/0:0) | +0.2294 [+0.1558, +0.3043] | +0.0510 [+0.0357, +0.0663] | +0.0404 [+0.0298, +0.0522] | -0.0891 [-0.1060, -0.0722] |
| native | pca16_corrected_minus_historical_rawlogit_30m_uniform_Snative | +0.0237 [+0.0171, +0.0318] (+17/-0/0:0) | +0.0253 [+0.0186, +0.0334] (+17/-0/0:0) | -0.2521 [-0.3225, -0.1797] | -0.0606 [-0.0831, -0.0382] | +0.1390 [+0.1242, +0.1540] | -0.1734 [-0.1905, -0.1563] |
| pca16 | native_corrected_minus_native_original_30m_uniform_Spca16 | +0.0663 [+0.0500, +0.0819] (+16/-1/0:0) | +0.0775 [+0.0620, +0.0927] (+17/-0/0:0) | +0.1349 [+0.0068, +0.2676] | +0.0589 [+0.0179, +0.1017] | +0.2361 [+0.2149, +0.2574] | -0.3448 [-0.3657, -0.3248] |
| pca16 | pca16_corrected_minus_pca16_original_30m_uniform_Spca16 | -0.0691 [-0.0871, -0.0499] (+1/-16/0:0) | -0.0828 [-0.1040, -0.0620] (+1/-16/0:0) | -0.1533 [-0.2746, -0.0414] | -0.0603 [-0.1054, -0.0183] | -0.2106 [-0.2253, -0.1945] | +0.3469 [+0.3287, +0.3660] |
| pca16 | native_corrected_minus_pca16_original_30m_uniform_Spca16 | +0.0178 [+0.0051, +0.0301] (+14/-3/0:0) | +0.0163 [+0.0022, +0.0296] (+13/-4/0:0) | -0.0198 [-0.0831, +0.0312] | -0.0027 [-0.0116, +0.0052] | -0.0032 [-0.0107, +0.0051] | +0.0037 [-0.0028, +0.0116] |
| pca16 | native_original_minus_pca16_corrected_30m_uniform_Spca16 | +0.0205 [+0.0110, +0.0303] (+14/-3/0:0) | +0.0216 [+0.0116, +0.0317] (+14/-3/0:0) | -0.0014 [-0.0494, +0.0389] | -0.0013 [-0.0084, +0.0061] | -0.0286 [-0.0377, -0.0206] | +0.0016 [-0.0071, +0.0108] |
| pca16 | native_corrected_minus_historical_rawlogit_30m_uniform_Spca16 | +0.0107 [+0.0029, +0.0183] (+12/-5/0:0) | +0.0175 [+0.0116, +0.0235] (+15/-2/0:0) | +0.1414 [+0.0878, +0.1973] | +0.0477 [+0.0344, +0.0611] | +0.0527 [+0.0395, +0.0680] | -0.0989 [-0.1162, -0.0826] |
| pca16 | pca16_corrected_minus_historical_rawlogit_30m_uniform_Spca16 | +0.0380 [+0.0295, +0.0479] (+17/-0/0:0) | +0.0397 [+0.0308, +0.0499] (+17/-0/0:0) | -0.2876 [-0.3548, -0.2183] | -0.0851 [-0.1105, -0.0601] | +0.1659 [+0.1512, +0.1805] | -0.1778 [-0.1955, -0.1597] |

### all_pair

| Student | Contrast | macro-F1 diff [95% CI] (+/-/0) | FG-F1 diff [95% CI] (+/-/0) | NLL diff [95% CI] | Brier diff [95% CI] | Entropy diff [95% CI] | BG-mass diff [95% CI] |
|---|---|---|---:|---:|---:|---:|---:|
| native | native_corrected_minus_native_original_all_pair_Snative | +0.0369 [+0.0266, +0.0472] (+16/-1/0:0) | +0.0465 [+0.0366, +0.0568] (+17/-0/0:0) | +0.0758 [-0.0666, +0.2141] | +0.0696 [+0.0289, +0.1128] | +0.2327 [+0.2076, +0.2550] | -0.3351 [-0.3595, -0.3103] |
| native | pca16_corrected_minus_pca16_original_all_pair_Snative | -0.0500 [-0.0614, -0.0373] (+1/-16/0:0) | -0.0613 [-0.0736, -0.0484] (+0/-17/0:0) | -0.1417 [-0.2704, -0.0186] | -0.0677 [-0.1131, -0.0249] | -0.2124 [-0.2282, -0.1926] | +0.3474 [+0.3227, +0.3706] |
| native | native_corrected_minus_pca16_original_all_pair_Snative | +0.0027 [-0.0034, +0.0089] (+9/-8/0:0) | +0.0016 [-0.0054, +0.0085] (+8/-9/0:0) | +0.2565 [+0.2038, +0.3036] | +0.0362 [+0.0277, +0.0444] | -0.0279 [-0.0364, -0.0192] | +0.0013 [-0.0036, +0.0077] |
| native | native_original_minus_pca16_corrected_all_pair_Snative | +0.0158 [+0.0075, +0.0241] (+13/-4/0:0) | +0.0164 [+0.0079, +0.0249] (+13/-4/0:0) | +0.3224 [+0.2778, +0.3696] | +0.0343 [+0.0262, +0.0428] | -0.0483 [-0.0542, -0.0420] | -0.0109 [-0.0182, -0.0037] |
| native | native_corrected_minus_historical_rawlogit_all_pair_Snative | +0.0041 [-0.0010, +0.0088] (+12/-5/0:0) | +0.0092 [+0.0048, +0.0134] (+14/-3/0:0) | +0.1299 [+0.0782, +0.1839] | +0.0492 [+0.0354, +0.0633] | +0.0491 [+0.0369, +0.0621] | -0.0910 [-0.1058, -0.0761] |
| native | pca16_corrected_minus_historical_rawlogit_all_pair_Snative | +0.0307 [+0.0237, +0.0394] (+17/-0/0:0) | +0.0320 [+0.0247, +0.0412] (+17/-0/0:0) | -0.3492 [-0.4372, -0.2643] | -0.0887 [-0.1138, -0.0643] | +0.1665 [+0.1488, +0.1849] | -0.1785 [-0.1974, -0.1589] |
| pca16 | native_corrected_minus_native_original_all_pair_Spca16 | +0.0791 [+0.0642, +0.0924] (+16/-1/0:0) | +0.0891 [+0.0735, +0.1027] (+17/-0/0:0) | +0.1380 [+0.0141, +0.2626] | +0.0591 [+0.0182, +0.1027] | +0.2442 [+0.2255, +0.2632] | -0.3485 [-0.3664, -0.3312] |
| pca16 | pca16_corrected_minus_pca16_original_all_pair_Spca16 | -0.0776 [-0.0946, -0.0596] (+0/-17/0:0) | -0.0894 [-0.1073, -0.0702] (+0/-17/0:0) | -0.1573 [-0.2754, -0.0436] | -0.0577 [-0.1026, -0.0151] | -0.2214 [-0.2355, -0.2060] | +0.3521 [+0.3358, +0.3693] |
| pca16 | native_corrected_minus_pca16_original_all_pair_Spca16 | +0.0286 [+0.0217, +0.0351] (+17/-0/0:0) | +0.0280 [+0.0208, +0.0351] (+17/-0/0:0) | -0.0488 [-0.1195, -0.0014] | -0.0066 [-0.0134, -0.0003] | +0.0075 [+0.0013, +0.0145] | +0.0037 [-0.0020, +0.0106] |
| pca16 | native_original_minus_pca16_corrected_all_pair_Spca16 | +0.0272 [+0.0165, +0.0374] (+14/-3/0:0) | +0.0283 [+0.0178, +0.0391] (+14/-3/0:0) | -0.0296 [-0.0827, +0.0152] | -0.0079 [-0.0158, +0.0011] | -0.0153 [-0.0228, -0.0083] | +0.0001 [-0.0081, +0.0094] |
| pca16 | native_corrected_minus_historical_rawlogit_all_pair_Spca16 | +0.0158 [+0.0095, +0.0217] (+15/-2/0:0) | +0.0215 [+0.0157, +0.0273] (+17/-0/0:0) | +0.1335 [+0.0866, +0.1819] | +0.0462 [+0.0334, +0.0593] | +0.0514 [+0.0393, +0.0654] | -0.0948 [-0.1106, -0.0808] |
| pca16 | pca16_corrected_minus_historical_rawlogit_all_pair_Spca16 | +0.0344 [+0.0277, +0.0425] (+17/-0/0:0) | +0.0358 [+0.0289, +0.0441] (+17/-0/0:0) | -0.2984 [-0.3712, -0.2278] | -0.0952 [-0.1232, -0.0683] | +0.1777 [+0.1596, +0.1963] | -0.1838 [-0.2042, -0.1627] |

### Predicted background mass / foreground coverage diagnostics (means)

| Condition | Teacher | Student | Variant | Pred BG frac | BG mass | entropy | FG classes present |
|---|---|---|---|---:|---:|---:|---:|
| 3m_uniform | native | native | original | 0.5926 | 0.5290 | 0.2389 | 13.82 |
| 3m_uniform | native | native | bidirectional_bg_logit_match | 0.3564 | 0.2951 | 0.3249 | 15.34 |
| 3m_uniform | native | native | bidirectional_bg_prob_match | 0.2109 | 0.1720 | 0.3681 | 16.10 |
| 3m_uniform | native | pca16 | original | 0.6837 | 0.4976 | 0.4247 | 10.99 |
| 3m_uniform | native | pca16 | bidirectional_bg_logit_match | 0.4335 | 0.2746 | 0.5505 | 13.60 |
| 3m_uniform | native | pca16 | bidirectional_bg_prob_match | 0.2243 | 0.1505 | 0.5993 | 14.31 |
| 3m_uniform | pca16_standardized | native | original | 0.1995 | 0.1533 | 0.4675 | 15.62 |
| 3m_uniform | pca16_standardized | native | bidirectional_bg_logit_match | 0.7590 | 0.6562 | 0.2473 | 11.56 |
| 3m_uniform | pca16_standardized | native | bidirectional_bg_prob_match | 0.6469 | 0.5114 | 0.3375 | 13.66 |
| 3m_uniform | pca16_standardized | pca16 | original | 0.2578 | 0.1442 | 0.6675 | 13.56 |
| 3m_uniform | pca16_standardized | pca16 | bidirectional_bg_logit_match | 0.8158 | 0.6196 | 0.3814 | 7.04 |
| 3m_uniform | pca16_standardized | pca16 | bidirectional_bg_prob_match | 0.7374 | 0.4915 | 0.4895 | 9.06 |
| 10m_uniform | native | native | original | 0.5714 | 0.4736 | 0.2877 | 17.06 |
| 10m_uniform | native | native | bidirectional_bg_logit_match | 0.3389 | 0.2569 | 0.3936 | 17.57 |
| 10m_uniform | native | native | bidirectional_bg_prob_match | 0.2069 | 0.1643 | 0.4271 | 17.63 |
| 10m_uniform | native | pca16 | original | 0.7661 | 0.5023 | 0.4766 | 11.94 |
| 10m_uniform | native | pca16 | bidirectional_bg_logit_match | 0.5064 | 0.2618 | 0.6385 | 15.21 |
| 10m_uniform | native | pca16 | bidirectional_bg_prob_match | 0.2871 | 0.1580 | 0.6863 | 16.01 |
| 10m_uniform | pca16_standardized | native | original | 0.2162 | 0.1535 | 0.5092 | 17.26 |
| 10m_uniform | pca16_standardized | native | bidirectional_bg_logit_match | 0.7813 | 0.6658 | 0.2525 | 14.82 |
| 10m_uniform | pca16_standardized | native | bidirectional_bg_prob_match | 0.6509 | 0.4917 | 0.3665 | 16.50 |
| 10m_uniform | pca16_standardized | pca16 | original | 0.3111 | 0.1554 | 0.7103 | 14.69 |
| 10m_uniform | pca16_standardized | pca16 | bidirectional_bg_logit_match | 0.8961 | 0.6691 | 0.3702 | 6.72 |
| 10m_uniform | pca16_standardized | pca16 | bidirectional_bg_prob_match | 0.8050 | 0.5026 | 0.5150 | 9.68 |
| 30m_uniform | native | native | original | 0.6181 | 0.4781 | 0.3310 | 17.75 |
| 30m_uniform | native | native | bidirectional_bg_logit_match | 0.3849 | 0.2500 | 0.4729 | 18.00 |
| 30m_uniform | native | native | bidirectional_bg_prob_match | 0.2385 | 0.1610 | 0.5133 | 17.99 |
| 30m_uniform | native | pca16 | original | 0.8072 | 0.5065 | 0.4999 | 10.47 |
| 30m_uniform | native | pca16 | bidirectional_bg_logit_match | 0.5481 | 0.2606 | 0.6833 | 13.85 |
| 30m_uniform | native | pca16 | bidirectional_bg_prob_match | 0.3341 | 0.1617 | 0.7360 | 15.18 |
| 30m_uniform | pca16_standardized | native | original | 0.2430 | 0.1539 | 0.5776 | 17.63 |
| 30m_uniform | pca16_standardized | native | bidirectional_bg_logit_match | 0.7902 | 0.6628 | 0.2634 | 15.31 |
| 30m_uniform | pca16_standardized | native | bidirectional_bg_prob_match | 0.6813 | 0.4894 | 0.4024 | 17.01 |
| 30m_uniform | pca16_standardized | pca16 | original | 0.3248 | 0.1581 | 0.7392 | 13.62 |
| 30m_uniform | pca16_standardized | pca16 | bidirectional_bg_logit_match | 0.9203 | 0.6828 | 0.3627 | 6.41 |
| 30m_uniform | pca16_standardized | pca16 | bidirectional_bg_prob_match | 0.8339 | 0.5049 | 0.5286 | 8.82 |
| all_pair | native | native | original | 0.7102 | 0.4960 | 0.4196 | 17.60 |
| all_pair | native | native | bidirectional_bg_logit_match | 0.4802 | 0.2518 | 0.6033 | 17.96 |
| all_pair | native | native | bidirectional_bg_prob_match | 0.3166 | 0.1608 | 0.6523 | 17.99 |
| all_pair | native | pca16 | original | 0.8330 | 0.5136 | 0.5120 | 8.75 |
| all_pair | native | pca16 | bidirectional_bg_logit_match | 0.5815 | 0.2599 | 0.7048 | 12.25 |
| all_pair | native | pca16 | bidirectional_bg_prob_match | 0.3771 | 0.1651 | 0.7563 | 13.88 |
| all_pair | pca16_standardized | native | original | 0.3139 | 0.1595 | 0.6802 | 17.47 |
| all_pair | pca16_standardized | native | bidirectional_bg_logit_match | 0.8519 | 0.6854 | 0.3014 | 13.37 |
| all_pair | pca16_standardized | native | bidirectional_bg_prob_match | 0.7616 | 0.5069 | 0.4679 | 15.24 |
| all_pair | pca16_standardized | pca16 | original | 0.3535 | 0.1614 | 0.7488 | 12.69 |
| all_pair | pca16_standardized | pca16 | bidirectional_bg_logit_match | 0.9245 | 0.6973 | 0.3497 | 5.71 |
| all_pair | pca16_standardized | pca16 | bidirectional_bg_prob_match | 0.8505 | 0.5135 | 0.5273 | 8.04 |

## 3. Teacher × student interactions under equal BG means and secondary correction interactions

| Condition | Interaction | macro-F1 diff [95% CI] (+/-/0) | FG-F1 diff [95% CI] |
|---|---|---|---:|
| 3m_uniform | interaction_equal_pca16_bg_mean_teacher_x_student_3m_uniform | +0.0046 [-0.0034, +0.0119] (+11/-6/0:0) | +0.0063 [-0.0008, +0.0127] |
| 3m_uniform | interaction_equal_native_bg_mean_teacher_x_student_3m_uniform | +0.0061 [+0.0006, +0.0112] (+12/-5/0:0) | +0.0047 [-0.0006, +0.0099] |
| 3m_uniform | interaction_native_correction_x_student_3m_uniform | +0.0198 [+0.0144, +0.0251] (+16/-1/0:0) | +0.0205 [+0.0153, +0.0257] |
| 3m_uniform | interaction_pca16_correction_x_student_3m_uniform | -0.0212 [-0.0277, -0.0149] (+1/-16/0:0) | -0.0190 [-0.0250, -0.0132] |
| 10m_uniform | interaction_equal_pca16_bg_mean_teacher_x_student_10m_uniform | +0.0129 [+0.0063, +0.0193] (+15/-2/0:0) | +0.0126 [+0.0055, +0.0197] |
| 10m_uniform | interaction_equal_native_bg_mean_teacher_x_student_10m_uniform | +0.0157 [+0.0085, +0.0229] (+14/-3/0:0) | +0.0148 [+0.0074, +0.0223] |
| 10m_uniform | interaction_native_correction_x_student_10m_uniform | +0.0338 [+0.0242, +0.0442] (+17/-0/0:0) | +0.0332 [+0.0247, +0.0422] |
| 10m_uniform | interaction_pca16_correction_x_student_10m_uniform | -0.0366 [-0.0465, -0.0264] (+1/-16/0:0) | -0.0354 [-0.0453, -0.0253] |
| 30m_uniform | interaction_equal_pca16_bg_mean_teacher_x_student_30m_uniform | +0.0263 [+0.0171, +0.0364] (+15/-2/0:0) | +0.0250 [+0.0151, +0.0356] |
| 30m_uniform | interaction_equal_native_bg_mean_teacher_x_student_30m_uniform | +0.0195 [+0.0113, +0.0276] (+15/-2/0:0) | +0.0192 [+0.0108, +0.0276] |
| 30m_uniform | interaction_native_correction_x_student_30m_uniform | +0.0461 [+0.0325, +0.0601] (+16/-1/0:0) | +0.0449 [+0.0318, +0.0582] |
| 30m_uniform | interaction_pca16_correction_x_student_30m_uniform | -0.0393 [-0.0539, -0.0253] (+1/-16/0:0) | -0.0391 [-0.0541, -0.0244] |
| all_pair | interaction_equal_pca16_bg_mean_teacher_x_student_all_pair | +0.0260 [+0.0190, +0.0328] (+16/-1/0:0) | +0.0263 [+0.0189, +0.0335] |
| all_pair | interaction_equal_native_bg_mean_teacher_x_student_all_pair | +0.0114 [+0.0031, +0.0197] (+13/-4/0:0) | +0.0119 [+0.0031, +0.0205] |
| all_pair | interaction_native_correction_x_student_all_pair | +0.0422 [+0.0308, +0.0538] (+17/-0/0:0) | +0.0426 [+0.0308, +0.0545] |
| all_pair | interaction_pca16_correction_x_student_all_pair | -0.0276 [-0.0374, -0.0180] (+1/-16/0:0) | -0.0282 [-0.0383, -0.0182] |

## 4. Per-class F1 changes (all_pair direct contrasts; participant-paired mean differences)

| Class | native_corrected_minus_native_original Snative | pca16_corrected_minus_pca16_original Snative | native_corrected_minus_pca16_original Snative | native_original_minus_pca16_corrected Snative | native_corrected_minus_historical_rawlogit Snative | pca16_corrected_minus_historical_rawlogit Snative | native_corrected_minus_native_original Spca16 | pca16_corrected_minus_pca16_original Spca16 | native_corrected_minus_pca16_original Spca16 | native_original_minus_pca16_corrected Spca16 | native_corrected_minus_historical_rawlogit Spca16 | pca16_corrected_minus_historical_rawlogit Spca16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | -0.1354 | +0.1528 | +0.0208 | +0.0034 | -0.0888 | +0.0068 | -0.1009 | +0.1346 | +0.0407 | +0.0070 | -0.0876 | +0.0081 |
| 1 | -0.0247 | -0.0100 | +0.0104 | +0.0452 | -0.0116 | +0.0168 | -0.0104 | -0.0153 | +0.0913 | +0.1170 | -0.0121 | +0.0256 |
| 2 | -0.0185 | -0.0027 | +0.0152 | +0.0364 | -0.0094 | +0.0245 | -0.0159 | +0.0156 | +0.0677 | +0.0680 | -0.0127 | +0.0497 |
| 3 | -0.0079 | -0.0126 | +0.0229 | +0.0434 | -0.0019 | +0.0122 | +0.0539 | -0.0518 | +0.0164 | +0.0143 | +0.0075 | +0.0171 |
| 4 | -0.0463 | -0.0452 | +0.0748 | +0.1664 | -0.0250 | +0.0320 | +0.1133 | -0.1941 | +0.2227 | +0.3035 | +0.0120 | +0.0102 |
| 5 | -0.0190 | +0.0050 | +0.0231 | +0.0371 | -0.0086 | +0.0061 | +0.0105 | -0.0319 | +0.1255 | +0.1469 | -0.0046 | +0.0185 |
| 6 | +0.1550 | -0.1002 | +0.0576 | +0.0027 | +0.0679 | +0.0000 | +0.1343 | -0.0888 | +0.0456 | +0.0000 | +0.0653 | +0.0000 |
| 7 | +0.0089 | -0.0099 | -0.0011 | +0.0000 | +0.0075 | +0.0000 | +0.0008 | -0.0044 | -0.0036 | +0.0000 | +0.0008 | +0.0000 |
| 8 | +0.1184 | -0.1099 | +0.0144 | +0.0058 | +0.0336 | +0.0000 | +0.1391 | -0.1234 | +0.0157 | +0.0000 | +0.0718 | +0.0000 |
| 9 | +0.1290 | -0.2815 | +0.0475 | +0.1999 | +0.0090 | +0.0466 | +0.2554 | -0.3553 | +0.0755 | +0.1754 | +0.0294 | +0.0200 |
| 10 | +0.0897 | -0.1070 | -0.0636 | -0.0463 | -0.0124 | +0.0743 | +0.1203 | -0.1236 | -0.0500 | -0.0467 | -0.0009 | +0.0833 |
| 11 | +0.0666 | -0.0533 | -0.0659 | -0.0792 | +0.0185 | +0.0803 | +0.0912 | -0.0371 | -0.0327 | -0.0868 | +0.0238 | +0.0804 |
| 12 | +0.0593 | -0.0582 | +0.0060 | +0.0049 | +0.0083 | +0.0534 | +0.0752 | -0.0785 | -0.0216 | -0.0183 | +0.0133 | +0.0561 |
| 13 | +0.0952 | -0.0577 | -0.0222 | -0.0597 | +0.0224 | +0.0461 | +0.1254 | -0.0647 | +0.0151 | -0.0456 | +0.0214 | +0.0574 |
| 14 | +0.0740 | -0.0363 | -0.0012 | -0.0389 | +0.0158 | +0.0774 | +0.1587 | -0.0715 | +0.0085 | -0.0788 | +0.0337 | +0.1064 |
| 15 | -0.0067 | -0.0157 | -0.0095 | +0.0128 | -0.0022 | +0.0266 | +0.0807 | -0.1142 | -0.0264 | +0.0071 | +0.0208 | +0.0210 |
| 16 | +0.0355 | -0.0220 | +0.0187 | +0.0051 | +0.0147 | +0.0006 | +0.0180 | +0.0000 | +0.0180 | +0.0000 | +0.0170 | +0.0000 |
| 17 | +0.0597 | -0.0769 | -0.0479 | -0.0307 | +0.0023 | +0.0458 | +0.1666 | -0.1552 | -0.0275 | -0.0389 | +0.0428 | +0.0777 |
| 18 | +0.0684 | -0.1089 | -0.0496 | -0.0090 | +0.0377 | +0.0331 | +0.0861 | -0.1153 | -0.0366 | -0.0074 | +0.0584 | +0.0215 |

Full per-class precision/recall/F1 point differences for all direct contrasts, teacher-video-minus-student-IMU gaps and all four conditions are in JSON/CSV.

## 5. Separately named teacher-video minus student-IMU gaps (all_pair macro-F1)

| Teacher | Variant | Student | Gap diff [95% CI] (+/-/0) |
|---|---|---|---:|
| native | original | native | +0.1714 [+0.1322, +0.2104] (+17/-0/0:0) |
| native | original | pca16 | +0.1795 [+0.1377, +0.2206] (+17/-0/0:0) |
| native | bidirectional_bg_logit_match | native | +0.1563 [+0.1201, +0.1922] (+17/-0/0:0) |
| native | bidirectional_bg_logit_match | pca16 | +0.1340 [+0.0931, +0.1770] (+17/-0/0:0) |
| native | bidirectional_bg_prob_match | native | +0.1473 [+0.1108, +0.1841] (+17/-0/0:0) |
| native | bidirectional_bg_prob_match | pca16 | +0.1133 [+0.0718, +0.1565] (+15/-2/0:0) |
| pca16_standardized | original | native | +0.1273 [+0.0812, +0.1739] (+16/-1/0:0) |
| pca16_standardized | original | pca16 | +0.1193 [+0.0735, +0.1649] (+16/-1/0:0) |
| pca16_standardized | bidirectional_bg_logit_match | native | +0.0887 [+0.0601, +0.1183] (+16/-1/0:0) |
| pca16_standardized | bidirectional_bg_logit_match | pca16 | +0.1120 [+0.0836, +0.1413] (+17/-0/0:0) |
| pca16_standardized | bidirectional_bg_prob_match | native | +0.1291 [+0.0898, +0.1669] (+15/-2/0:0) |
| pca16_standardized | bidirectional_bg_prob_match | pca16 | +0.1487 [+0.1113, +0.1858] (+17/-0/0:0) |

All 48 gap contrasts (4 conditions ×2 teachers ×3 variants ×2 students) are separately named under category `teacher_video_minus_student_imu_gap` in JSON/CSV; they are privileged teacher-video minus student-IMU references, not label-free transfer.

## 6. Solver convergence, reuse parity, computation and verification

- **Solver:** unchanged converged solver v2; 272/272 new corrected fits converged with max `grad_inf=6.194e-09`, silent acceptance `False`, self-checks all passed `True` (max central-FD `1.703e-08`).
- **Reuse parity:** original cells `272` checked (predictions exact `True`, metrics close `True`, max diff `0.000e+00`); historical raw-logit cells `272` checked (predictions exact `True`, metrics close `True`, max diff `0.000e+00`); matching self-tests all rotations `True`, actual checks `True`.
- **Compute artifacts:** new corrected fits `272`, new corrected cells `272`, reused original cells `272`, reused historical raw-logit cells `272`; rotation worker CPU sum `1870.8` s.
- **Independent verification:** standalone no-production-import `acmmm/paper_b/pbr1cr/pbr1cr_verify.py` receipts task1 `24/24`, task2 `24/24`, task3 `25/25`, task4 `21/21` all VERIFIED failures 0; tolerances `atol=1e-8`, `rtol=1e-6`, discrete exact; matching residual `<=1e-10`, solver `grad<=1e-8`; all 272 new fits KKT-checked and representative independent reference replays passed; historical PB-R1C public/private dependencies byte-preserved.
- **Limitations/failure patterns:** development cohort processed WEAR `sbj_1..17` only; processed I3D upstream receptive-field/flow/normalization UNVERIFIED; exploratory correction diagnostics without confirmatory gates; low absolute scores and background/foreground tradeoffs remain explicit. Soft-target zero/near-zero probabilities and fixed 10,000-draw participant bootstrap with repeated rotations/seeds/overlapping pools remain descriptive; privileged teacher-video gaps are separately named and not label-free transfer. No target/anchor labels used for probability adjustment or student fitting.

**STOP after PB-R1C-R** — no PB-R2/follow-on/new data/redesign/gate changes without explicit new authorization.
