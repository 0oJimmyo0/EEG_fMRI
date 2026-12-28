# PB-R1D — Teacher-Side Versus Post-Hoc Adjustment Mechanism Identification

**Status:** `PB_R1D_COMPLETE_VERIFIED` — mechanism-identification diagnostics distinguishing teacher-side probability-matching retraining from matched post-hoc student background-logit controls, with restricted foreground classification, continuous 19-class metrics, ranking transitions and participant-paired 95% CIs. No retraining, no architecture changes, no target-label tuning, no outcome selection, and historical PB-R1C-R/PB-R1C/PB-R1B-R/PB-R1A outputs preserved.

- **Protocol:** `acmmm/paper_b/pbr1d/CMJ_PBR1D_PROTOCOL_FROZEN.json` SHA-256 `e8902adda11b1888457d0ffad4e1d3990427a4fc768f3b3e9d98fb29436079b3`; freeze commit `b7bacec3937618a1d6084c591caf1594221cb9bd`; base HEAD `9ae02cdeec475f4e2f53670c2bf352e749ddafce`; explicit instruction-to-protocol mathematical mapping frozen before scoring.
- **Inherited provenance:** PB-R1A `97adb0d547cc42cdc06979514bb841ca5f5f11445155e3e4ea0c6f4124b91dbb`; PB-R1B `c414fe5ba0ae66f6ec92592e0d8f34e210cc114748b480f9c62a0ba973c71a13`; PB-R1B-R `35beab7f83f005fbd42b8a2d3ddff141c9e3f23bb1e82283983e85ce694efc2e`; PB-R1C v6 `193ba56cbab6746f82d71910979162f85881decb8a6aabe86e401cebbfcad577`; PB-R1C-R `efd038b65ae93ee0f899233880f0c94798f68e7cffb055e1c9da08a1918be41d`; historical public/private dependencies verified byte-preserved.
- **Environment:** inherited deterministic Haswell OpenBLAS + NumPy X86_V3/AVX2 single-thread environment; no new model fits in PB-R1D. Tolerances `atol=1e-8`, `rtol=1e-6`, discrete exact, offset residual `<=1e-10`.

## 1. Instruction-to-protocol mapping and controls

- **Step 1 reconstruction:** Original student logits reconstructed from PB-R1B-R maps and corrected student logits from PB-R1C-R `bidirectional_bg_prob_match` maps for both teacher directions, native/PCA16 students, 3/10/30m uniform and all pairs. Historical prediction/metric parity checked; teacher deltas independently reconstructed from PB-R1C teacher maps and selected-anchor video logits against PB-R1C-R metadata.
- **Arms (evaluated separately):**
  - **A:** unmodified original student.
  - **B:** original student with corresponding PB-R1C-R teacher-side scalar delta added directly to student class-0 logits.
  - **C:** original student offset solved on selected-anchor IMU so its mean background probability equals the corrected teacher's selected-anchor mean background probability.
  - **D:** original student offset solved on selected-anchor IMU so its mean background probability equals the corrected student E's selected-anchor IMU mean background probability.
  - **E:** teacher-corrected retrained student from PB-R1C-R.
- **Fit discipline:** no evaluation observations used to fit B/C/D offsets; no target labels used in any offset adjustment; stable bracketed root finding for C/D and teacher delta verification.
- **Control checks:** all passed `True`; max C/D offset residual `1.499e-15`; max B–D foreground logit difference `0.000e+00`; max foreground pairwise-difference error `0.000e+00`; foreground-only argmax disagreements `0`; max teacher-delta reconstruction diff `1.110e-16` and residual `8.604e-16`.
- **Historical parity:** original predictions `1088` exact `True`, corrected predictions `1088` exact `True`; metric max diffs original `0.000e+00`, corrected `0.000e+00`.

### Offset metadata: matched post-hoc controls (all_pair representative; full all conditions in JSON/CSV)

| Teacher direction | Student | Control | Offset delta mean (min–max) | Residual max | Foreground invariance all passed |
|---|---|---|---:|---:|---|
| native | native | B | -6.9622 (-9.1613–-4.2143) | 3.886e-16 | True |
| native | native | C | -2.1923 (-2.8410–-1.2661) | 1.027e-15 | True |
| native | native | D | -2.1923 (-2.8410–-1.2661) | 1.082e-15 | True |
| native | pca16 | B | -6.9622 (-9.1613–-4.2143) | 3.886e-16 | True |
| native | pca16 | C | -1.9865 (-2.5391–-1.1798) | 6.661e-16 | True |
| native | pca16 | D | -1.9865 (-2.5391–-1.1798) | 6.800e-16 | True |
| pca16_standardized | native | B | +2.9794 (+1.7642–+3.9631) | 7.772e-16 | True |
| pca16_standardized | native | C | +2.0199 (+1.2360–+2.6321) | 5.551e-16 | True |
| pca16_standardized | native | D | +2.0199 (+1.2360–+2.6321) | 4.996e-16 | True |
| pca16_standardized | pca16 | B | +2.9794 (+1.7642–+3.9631) | 7.772e-16 | True |
| pca16_standardized | pca16 | C | +1.9133 (+1.1951–+2.4407) | 3.331e-16 | True |
| pca16_standardized | pca16 | D | +1.9133 (+1.1951–+2.4407) | 3.331e-16 | True |

### Offset metadata by condition and direction (C/D target matching means)

| Condition | Teacher → reference | C target corrected-teacher anchor BG prob | D target corrected-student anchor BG prob | C residual max | D residual max |
|---|---|---:|---:|---:|---:|
| 3m_uniform | native → pca16_standardized | 0.1405 | 0.1405 / 0.1405 (native/pca16 student) | 9.437e-16 | 8.882e-16 |
| 3m_uniform | pca16_standardized → native | 0.4880 | 0.4880 / 0.4880 (native/pca16 student) | 6.106e-16 | 6.661e-16 |
| 10m_uniform | native → pca16_standardized | 0.1592 | 0.1592 / 0.1592 (native/pca16 student) | 9.437e-16 | 9.437e-16 |
| 10m_uniform | pca16_standardized → native | 0.5078 | 0.5078 / 0.5078 (native/pca16 student) | 1.110e-15 | 1.499e-15 |
| 30m_uniform | native → pca16_standardized | 0.1589 | 0.1589 / 0.1589 (native/pca16 student) | 6.939e-16 | 6.661e-16 |
| 30m_uniform | pca16_standardized → native | 0.5108 | 0.5108 / 0.5108 (native/pca16 student) | 2.776e-16 | 5.551e-16 |
| all_pair | native → pca16_standardized | 0.1633 | 0.1633 / 0.1633 (native/pca16 student) | 1.027e-15 | 1.082e-15 |
| all_pair | pca16_standardized → native | 0.5216 | 0.5216 / 0.5216 (native/pca16 student) | 5.551e-16 | 4.996e-16 |

## 2. Primary diagnostic — native teacher, PCA16 student, 10m uniform (E minus A/B/C/D)

| Metric | E−A | E−B | E−C | E−D |
|---|---:|---:|---:|---:|
| restricted_macro_f1 | +0.0108 [+0.0029, +0.0178] (+14/-3/0:0) | +0.0108 [+0.0026, +0.0179] (+14/-3/0:0) | +0.0108 [+0.0030, +0.0180] (+14/-3/0:0) | +0.0108 [+0.0027, +0.0181] (+14/-3/0:0) |
| restricted_balanced_accuracy | +0.0087 [+0.0008, +0.0161] (+12/-5/0:0) | +0.0087 [+0.0010, +0.0160] (+12/-5/0:0) | +0.0087 [+0.0010, +0.0162] (+12/-5/0:0) | +0.0087 [+0.0008, +0.0163] (+12/-5/0:0) |
| restricted_top1_accuracy | +0.0091 [+0.0015, +0.0164] (+13/-4/0:0) | +0.0091 [+0.0015, +0.0163] (+13/-4/0:0) | +0.0091 [+0.0014, +0.0164] (+13/-4/0:0) | +0.0091 [+0.0014, +0.0163] (+13/-4/0:0) |
| restricted_nll | -0.1730 [-0.1975, -0.1507] (+0/-17/0:0) | -0.1730 [-0.1966, -0.1502] (+0/-17/0:0) | -0.1730 [-0.1974, -0.1508] (+0/-17/0:0) | -0.1730 [-0.1973, -0.1504] (+0/-17/0:0) |
| macro_f1 | +0.0428 [+0.0308, +0.0560] (+17/-0/0:0) | +0.0297 [+0.0214, +0.0375] (+16/-1/0:0) | +0.0084 [+0.0011, +0.0158] (+11/-6/0:0) | +0.0084 [+0.0008, +0.0159] (+11/-6/0:0) |
| foreground_macro_f1 | +0.0547 [+0.0440, +0.0660] (+17/-0/0:0) | +0.0082 [+0.0012, +0.0151] (+13/-4/0:0) | +0.0069 [+0.0003, +0.0136] (+11/-6/0:0) | +0.0069 [+0.0002, +0.0135] (+11/-6/0:0) |
| nll | +0.0825 [-0.0380, +0.2131] (+8/-9/0:0) | -1.9235 [-2.2707, -1.5815] (+0/-17/0:0) | -0.1043 [-0.1282, -0.0790] (+1/-16/0:0) | -0.1043 [-0.1286, -0.0789] (+1/-16/0:0) |
| brier | +0.0639 [+0.0249, +0.1043] (+10/-7/0:0) | -0.1655 [-0.1927, -0.1401] (+0/-17/0:0) | -0.0245 [-0.0340, -0.0142] (+3/-14/0:0) | -0.0245 [-0.0339, -0.0145] (+3/-14/0:0) |
| entropy | +0.2097 [+0.1790, +0.2415] (+17/-0/0:0) | +0.0681 [+0.0557, +0.0809] (+17/-0/0:0) | +0.0506 [+0.0428, +0.0586] (+17/-0/0:0) | +0.0506 [+0.0428, +0.0590] (+17/-0/0:0) |
| background_mass | -0.3443 [-0.3783, -0.3125] (+0/-17/0:0) | +0.1541 [+0.1289, +0.1817] (+17/-0/0:0) | +0.0019 [-0.0043, +0.0087] (+10/-7/0:0) | +0.0019 [-0.0043, +0.0084] (+10/-7/0:0) |
| background_precision | +0.0802 [+0.0381, +0.1185] (+13/-4/0:0) | +0.5127 [+0.4411, +0.5739] (+17/-0/0:0) | +0.0142 [-0.0188, +0.0480] (+7/-10/0:0) | +0.0142 [-0.0191, +0.0489] (+7/-10/0:0) |
| background_recall | -0.4768 [-0.5557, -0.3956] (+0/-17/0:0) | +0.3994 [+0.3047, +0.4940] (+17/-0/0:0) | +0.0378 [-0.0012, +0.0721] (+14/-3/0:0) | +0.0378 [-0.0015, +0.0721] (+14/-3/0:0) |
| foreground_vs_background_auroc | -0.0081 [-0.0277, +0.0111] (+7/-10/0:0) | -0.0081 [-0.0274, +0.0106] (+7/-10/0:0) | -0.0081 [-0.0275, +0.0107] (+7/-10/0:0) | -0.0081 [-0.0274, +0.0108] (+7/-10/0:0) |
| foreground_vs_background_auprc | -0.0164 [-0.0317, -0.0020] (+4/-13/0:0) | -0.0164 [-0.0319, -0.0022] (+4/-13/0:0) | -0.0164 [-0.0318, -0.0023] (+4/-13/0:0) | -0.0164 [-0.0323, -0.0023] (+4/-13/0:0) |
| foreground_coverage_fraction | +0.2263 [+0.1944, +0.2598] (+17/-0/0:0) | +0.0131 [-0.0057, +0.0310] (+10/-5/0:2) | +0.0335 [+0.0188, +0.0482] (+13/-1/0:3) | +0.0335 [+0.0188, +0.0482] (+13/-1/0:3) |
| predicted_background_fraction | -0.4789 [-0.5313, -0.4276] (+0/-17/0:0) | +0.2871 [+0.2204, +0.3584] (+17/-0/0:0) | +0.0295 [+0.0094, +0.0458] (+15/-2/0:0) | +0.0295 [+0.0096, +0.0455] (+15/-2/0:0) |

## 3. All budgets and representations (restricted macro-F1 and ordinary 19-class macro-F1)

| Condition | Teacher | Student | Restr-MF1 E−A | Restr-MF1 E−B | Restr-MF1 E−C | Restr-MF1 E−D | 19c-MF1 E−A | 19c-MF1 E−B | 19c-MF1 E−C | 19c-MF1 E−D |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3m_uniform | native | native | -0.0073 [-0.0116, -0.0026] | -0.0073 [-0.0116, -0.0026] | -0.0073 [-0.0116, -0.0026] | -0.0073 [-0.0116, -0.0027] | +0.0006 [-0.0052, +0.0064] | +0.0040 [-0.0000, +0.0086] | -0.0053 [-0.0082, -0.0023] | -0.0053 [-0.0081, -0.0023] |
| 3m_uniform | native | pca16 | +0.0094 [+0.0030, +0.0166] | +0.0094 [+0.0029, +0.0164] | +0.0094 [+0.0029, +0.0166] | +0.0094 [+0.0031, +0.0165] | +0.0204 [+0.0139, +0.0268] | +0.0267 [+0.0194, +0.0341] | +0.0116 [+0.0059, +0.0177] | +0.0116 [+0.0060, +0.0178] |
| 3m_uniform | pca16_standardized | native | +0.0076 [+0.0043, +0.0110] | +0.0076 [+0.0044, +0.0110] | +0.0076 [+0.0044, +0.0110] | +0.0076 [+0.0043, +0.0110] | -0.0078 [-0.0169, -0.0013] | +0.0082 [+0.0043, +0.0125] | +0.0044 [+0.0009, +0.0082] | +0.0044 [+0.0008, +0.0082] |
| 3m_uniform | pca16_standardized | pca16 | -0.0008 [-0.0057, +0.0038] | -0.0008 [-0.0057, +0.0038] | -0.0008 [-0.0056, +0.0039] | -0.0008 [-0.0056, +0.0039] | -0.0290 [-0.0393, -0.0201] | +0.0203 [+0.0153, +0.0255] | -0.0003 [-0.0041, +0.0035] | -0.0003 [-0.0040, +0.0034] |
| 10m_uniform | native | native | +0.0024 [-0.0010, +0.0061] | +0.0024 [-0.0010, +0.0060] | +0.0024 [-0.0010, +0.0060] | +0.0024 [-0.0009, +0.0061] | +0.0090 [+0.0037, +0.0141] | +0.0148 [+0.0112, +0.0185] | +0.0021 [-0.0013, +0.0058] | +0.0021 [-0.0012, +0.0060] |
| 10m_uniform | native | pca16 | +0.0108 [+0.0029, +0.0178] | +0.0108 [+0.0026, +0.0179] | +0.0108 [+0.0030, +0.0180] | +0.0108 [+0.0027, +0.0181] | +0.0428 [+0.0308, +0.0560] | +0.0297 [+0.0214, +0.0375] | +0.0084 [+0.0011, +0.0158] | +0.0084 [+0.0008, +0.0159] |
| 10m_uniform | pca16_standardized | native | +0.0042 [-0.0003, +0.0086] | +0.0042 [-0.0004, +0.0086] | +0.0042 [-0.0004, +0.0086] | +0.0042 [-0.0004, +0.0086] | -0.0176 [-0.0233, -0.0108] | +0.0145 [+0.0099, +0.0192] | +0.0053 [+0.0028, +0.0079] | +0.0053 [+0.0028, +0.0078] |
| 10m_uniform | pca16_standardized | pca16 | -0.0049 [-0.0120, +0.0030] | -0.0049 [-0.0118, +0.0028] | -0.0049 [-0.0119, +0.0029] | -0.0049 [-0.0120, +0.0026] | -0.0542 [-0.0675, -0.0400] | +0.0423 [+0.0331, +0.0518] | +0.0035 [-0.0008, +0.0080] | +0.0035 [-0.0007, +0.0080] |
| 30m_uniform | native | native | -0.0094 [-0.0152, -0.0037] | -0.0094 [-0.0150, -0.0037] | -0.0094 [-0.0152, -0.0037] | -0.0094 [-0.0151, -0.0037] | +0.0202 [+0.0115, +0.0289] | +0.0084 [+0.0032, +0.0145] | -0.0078 [-0.0117, -0.0039] | -0.0078 [-0.0117, -0.0038] |
| 30m_uniform | native | pca16 | +0.0107 [+0.0024, +0.0189] | +0.0107 [+0.0024, +0.0189] | +0.0107 [+0.0023, +0.0189] | +0.0107 [+0.0023, +0.0188] | +0.0663 [+0.0502, +0.0820] | +0.0266 [+0.0170, +0.0363] | +0.0011 [-0.0069, +0.0084] | +0.0011 [-0.0065, +0.0083] |
| 30m_uniform | pca16_standardized | native | +0.0090 [+0.0036, +0.0150] | +0.0090 [+0.0035, +0.0149] | +0.0090 [+0.0035, +0.0148] | +0.0090 [+0.0036, +0.0149] | -0.0298 [-0.0399, -0.0190] | +0.0305 [+0.0249, +0.0363] | +0.0119 [+0.0075, +0.0169] | +0.0119 [+0.0075, +0.0169] |
| 30m_uniform | pca16_standardized | pca16 | -0.0018 [-0.0061, +0.0025] | -0.0018 [-0.0061, +0.0026] | -0.0018 [-0.0062, +0.0024] | -0.0018 [-0.0061, +0.0024] | -0.0691 [-0.0871, -0.0500] | +0.0622 [+0.0535, +0.0720] | +0.0172 [+0.0135, +0.0210] | +0.0172 [+0.0134, +0.0212] |
| all_pair | native | native | -0.0102 [-0.0165, -0.0036] | -0.0102 [-0.0166, -0.0036] | -0.0102 [-0.0165, -0.0034] | -0.0102 [-0.0165, -0.0036] | +0.0369 [+0.0267, +0.0474] | +0.0143 [+0.0078, +0.0208] | -0.0099 [-0.0164, -0.0036] | -0.0099 [-0.0164, -0.0037] |
| all_pair | native | pca16 | -0.0010 [-0.0102, +0.0089] | -0.0010 [-0.0101, +0.0088] | -0.0010 [-0.0101, +0.0088] | -0.0010 [-0.0101, +0.0087] | +0.0791 [+0.0638, +0.0924] | +0.0202 [+0.0122, +0.0286] | -0.0041 [-0.0141, +0.0063] | -0.0041 [-0.0141, +0.0060] |
| all_pair | pca16_standardized | native | +0.0074 [+0.0033, +0.0117] | +0.0074 [+0.0032, +0.0117] | +0.0074 [+0.0032, +0.0118] | +0.0074 [+0.0032, +0.0117] | -0.0500 [-0.0617, -0.0376] | +0.0490 [+0.0416, +0.0584] | +0.0157 [+0.0122, +0.0192] | +0.0157 [+0.0121, +0.0191] |
| all_pair | pca16_standardized | pca16 | +0.0070 [+0.0004, +0.0133] | +0.0070 [+0.0003, +0.0134] | +0.0070 [+0.0005, +0.0135] | +0.0070 [+0.0005, +0.0134] | -0.0776 [-0.0945, -0.0595] | +0.0578 [+0.0494, +0.0669] | +0.0192 [+0.0145, +0.0241] | +0.0192 [+0.0145, +0.0240] |

### All-pair separately — key mechanism metrics

| Teacher | Student | Contrast | Restricted macro-F1 | Restr balanced acc | Restr top-1 | Restr NLL | 19-class macro-F1 | FG-vs-BG AUROC | FG-vs-BG AUPRC |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| native | native | E−A | -0.0102 [-0.0165, -0.0036] | -0.0119 [-0.0192, -0.0042] | -0.0119 [-0.0192, -0.0046] | -0.1973 [-0.2726, -0.1371] | +0.0369 [+0.0267, +0.0474] | -0.0156 [-0.0220, -0.0087] | -0.0128 [-0.0192, -0.0065] |
| native | native | E−B | -0.0102 [-0.0166, -0.0036] | -0.0119 [-0.0194, -0.0041] | -0.0119 [-0.0191, -0.0045] | -0.1973 [-0.2745, -0.1370] | +0.0143 [+0.0078, +0.0208] | -0.0156 [-0.0220, -0.0087] | -0.0128 [-0.0192, -0.0064] |
| native | native | E−C | -0.0102 [-0.0165, -0.0034] | -0.0119 [-0.0193, -0.0042] | -0.0119 [-0.0192, -0.0046] | -0.1973 [-0.2739, -0.1373] | -0.0099 [-0.0164, -0.0036] | -0.0156 [-0.0220, -0.0086] | -0.0128 [-0.0193, -0.0064] |
| native | native | E−D | -0.0102 [-0.0165, -0.0036] | -0.0119 [-0.0193, -0.0043] | -0.0119 [-0.0191, -0.0044] | -0.1973 [-0.2733, -0.1375] | -0.0099 [-0.0164, -0.0037] | -0.0156 [-0.0220, -0.0087] | -0.0128 [-0.0192, -0.0064] |
| native | pca16 | E−A | -0.0010 [-0.0102, +0.0089] | -0.0050 [-0.0139, +0.0045] | -0.0045 [-0.0133, +0.0047] | -0.0397 [-0.0792, -0.0067] | +0.0791 [+0.0638, +0.0924] | -0.0023 [-0.0109, +0.0068] | -0.0166 [-0.0277, -0.0064] |
| native | pca16 | E−B | -0.0010 [-0.0101, +0.0088] | -0.0050 [-0.0142, +0.0048] | -0.0045 [-0.0133, +0.0050] | -0.0397 [-0.0807, -0.0060] | +0.0202 [+0.0122, +0.0286] | -0.0023 [-0.0111, +0.0069] | -0.0166 [-0.0278, -0.0065] |
| native | pca16 | E−C | -0.0010 [-0.0101, +0.0088] | -0.0050 [-0.0140, +0.0046] | -0.0045 [-0.0133, +0.0048] | -0.0397 [-0.0805, -0.0067] | -0.0041 [-0.0141, +0.0063] | -0.0023 [-0.0111, +0.0069] | -0.0166 [-0.0279, -0.0066] |
| native | pca16 | E−D | -0.0010 [-0.0101, +0.0087] | -0.0050 [-0.0140, +0.0044] | -0.0045 [-0.0132, +0.0048] | -0.0397 [-0.0796, -0.0061] | -0.0041 [-0.0141, +0.0060] | -0.0023 [-0.0111, +0.0069] | -0.0166 [-0.0278, -0.0066] |
| pca16_standardized | native | E−A | +0.0074 [+0.0033, +0.0117] | +0.0048 [+0.0007, +0.0088] | +0.0057 [+0.0016, +0.0096] | +0.0496 [-0.0031, +0.1204] | -0.0500 [-0.0617, -0.0376] | +0.0021 [-0.0036, +0.0068] | +0.0042 [-0.0008, +0.0096] |
| pca16_standardized | native | E−B | +0.0074 [+0.0032, +0.0117] | +0.0048 [+0.0006, +0.0088] | +0.0057 [+0.0014, +0.0097] | +0.0496 [-0.0038, +0.1190] | +0.0490 [+0.0416, +0.0584] | +0.0021 [-0.0035, +0.0069] | +0.0042 [-0.0007, +0.0098] |
| pca16_standardized | native | E−C | +0.0074 [+0.0032, +0.0118] | +0.0048 [+0.0006, +0.0087] | +0.0057 [+0.0017, +0.0097] | +0.0496 [-0.0036, +0.1197] | +0.0157 [+0.0122, +0.0192] | +0.0021 [-0.0034, +0.0068] | +0.0042 [-0.0008, +0.0096] |
| pca16_standardized | native | E−D | +0.0074 [+0.0032, +0.0117] | +0.0048 [+0.0006, +0.0088] | +0.0057 [+0.0016, +0.0096] | +0.0496 [-0.0039, +0.1192] | +0.0157 [+0.0121, +0.0191] | +0.0021 [-0.0034, +0.0067] | +0.0042 [-0.0007, +0.0096] |
| pca16_standardized | pca16 | E−A | +0.0070 [+0.0004, +0.0133] | +0.0036 [-0.0037, +0.0105] | +0.0049 [-0.0023, +0.0118] | +0.0110 [-0.0242, +0.0470] | -0.0776 [-0.0945, -0.0595] | -0.0059 [-0.0155, +0.0024] | +0.0080 [+0.0001, +0.0178] |
| pca16_standardized | pca16 | E−B | +0.0070 [+0.0003, +0.0134] | +0.0036 [-0.0034, +0.0102] | +0.0049 [-0.0026, +0.0117] | +0.0110 [-0.0235, +0.0479] | +0.0578 [+0.0494, +0.0669] | -0.0059 [-0.0153, +0.0025] | +0.0080 [+0.0002, +0.0173] |
| pca16_standardized | pca16 | E−C | +0.0070 [+0.0005, +0.0135] | +0.0036 [-0.0034, +0.0104] | +0.0049 [-0.0025, +0.0117] | +0.0110 [-0.0241, +0.0468] | +0.0192 [+0.0145, +0.0241] | -0.0059 [-0.0155, +0.0026] | +0.0080 [+0.0002, +0.0171] |
| pca16_standardized | pca16 | E−D | +0.0070 [+0.0005, +0.0134] | +0.0036 [-0.0035, +0.0102] | +0.0049 [-0.0023, +0.0117] | +0.0110 [-0.0239, +0.0479] | +0.0192 [+0.0145, +0.0240] | -0.0059 [-0.0157, +0.0025] | +0.0080 [+0.0001, +0.0173] |

## 4. Restricted foreground discrimination, controls and ranking transitions

Restricted metrics use only true foreground evaluation observations with classes 1-18 excluded of background and renormalized; ordinary `foreground_macro_f1` remains the 19-class model metric over foreground classes and is not conflated with restricted classification.

### Primary diagnostic (10m uniform, native teacher, PCA16 student): restricted metrics by arm

| Arm | Restricted macro-F1 | Restr balanced acc | Restr top-1 | Restr NLL | Mean true-class rank | Top-3 rate | Top-5 rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 0.1781 | 0.2297 | 0.2307 | 2.8469 | 5.3384 | 0.4906 | 0.6282 |
| B | 0.1781 | 0.2297 | 0.2307 | 2.8469 | 5.3384 | 0.4906 | 0.6282 |
| C | 0.1781 | 0.2297 | 0.2307 | 2.8469 | 5.3384 | 0.4906 | 0.6282 |
| D | 0.1781 | 0.2297 | 0.2307 | 2.8469 | 5.3384 | 0.4906 | 0.6282 |
| E | 0.1889 | 0.2384 | 0.2399 | 2.6740 | 5.1514 | 0.5018 | 0.6400 |

### All-pair restricted metrics by arm (native/PCA16 teacher × native/PCA16 student)

| Teacher | Student | A restr-MF1/top1 | B | C | D | E |
|---|---|---:|---:|---:|---:|---:|
| native | native | 0.2234/0.2578 | 0.2234/0.2578 | 0.2234/0.2578 | 0.2234/0.2578 | 0.2133/0.2459 |
| native | pca16 | 0.2565/0.3210 | 0.2565/0.3210 | 0.2565/0.3210 | 0.2565/0.3210 | 0.2555/0.3164 |
| pca16_standardized | native | 0.2140/0.2599 | 0.2140/0.2599 | 0.2140/0.2599 | 0.2140/0.2599 | 0.2214/0.2656 |
| pca16_standardized | pca16 | 0.2245/0.2911 | 0.2245/0.2911 | 0.2245/0.2911 | 0.2245/0.2911 | 0.2315/0.2961 |

### Foreground ranking changes and correctness transitions (E vs controls)

Transition metrics compare E to each control on true foreground rows: correct-to-incorrect = control correct and E incorrect; incorrect-to-correct = control incorrect and E correct; rank diff = mean rank(E) − mean rank(control) (negative favors E).

| Condition | Teacher | Student | E vs | Restr top1 control/E | Mean rank diff E−control | Rank improved | Rank worsened | Correct→incorrect rate | Incorrect→correct rate |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 10m_uniform | native | native | A | 0.1624/0.1644 | +0.3034 | 0.3227 | 0.4048 | 0.0514 | 0.0533 |
| 10m_uniform | native | native | B | 0.1624/0.1644 | +0.3034 | 0.3227 | 0.4048 | 0.0514 | 0.0533 |
| 10m_uniform | native | native | C | 0.1624/0.1644 | +0.3034 | 0.3227 | 0.4048 | 0.0514 | 0.0533 |
| 10m_uniform | native | native | D | 0.1624/0.1644 | +0.3034 | 0.3227 | 0.4048 | 0.0514 | 0.0533 |
| 10m_uniform | native | pca16 | A | 0.2307/0.2399 | -0.1870 | 0.3057 | 0.2731 | 0.0392 | 0.0483 |
| 10m_uniform | native | pca16 | B | 0.2307/0.2399 | -0.1870 | 0.3057 | 0.2731 | 0.0392 | 0.0483 |
| 10m_uniform | native | pca16 | C | 0.2307/0.2399 | -0.1870 | 0.3057 | 0.2731 | 0.0392 | 0.0483 |
| 10m_uniform | native | pca16 | D | 0.2307/0.2399 | -0.1870 | 0.3057 | 0.2731 | 0.0392 | 0.0483 |
| 10m_uniform | pca16_standardized | native | A | 0.1922/0.1931 | -0.1449 | 0.3163 | 0.2583 | 0.0364 | 0.0373 |
| 10m_uniform | pca16_standardized | native | B | 0.1922/0.1931 | -0.1449 | 0.3163 | 0.2583 | 0.0364 | 0.0373 |
| 10m_uniform | pca16_standardized | native | C | 0.1922/0.1931 | -0.1449 | 0.3163 | 0.2583 | 0.0364 | 0.0373 |
| 10m_uniform | pca16_standardized | native | D | 0.1922/0.1931 | -0.1449 | 0.3163 | 0.2583 | 0.0364 | 0.0373 |
| 10m_uniform | pca16_standardized | pca16 | A | 0.2518/0.2445 | +0.0983 | 0.2534 | 0.2626 | 0.0424 | 0.0352 |
| 10m_uniform | pca16_standardized | pca16 | B | 0.2518/0.2445 | +0.0983 | 0.2534 | 0.2626 | 0.0424 | 0.0352 |
| 10m_uniform | pca16_standardized | pca16 | C | 0.2518/0.2445 | +0.0983 | 0.2534 | 0.2626 | 0.0424 | 0.0352 |
| 10m_uniform | pca16_standardized | pca16 | D | 0.2518/0.2445 | +0.0983 | 0.2534 | 0.2626 | 0.0424 | 0.0352 |
| all_pair | native | native | A | 0.2578/0.2459 | +0.0625 | 0.2859 | 0.3056 | 0.0573 | 0.0454 |
| all_pair | native | native | B | 0.2578/0.2459 | +0.0625 | 0.2859 | 0.3056 | 0.0573 | 0.0454 |
| all_pair | native | native | C | 0.2578/0.2459 | +0.0625 | 0.2859 | 0.3056 | 0.0573 | 0.0454 |
| all_pair | native | native | D | 0.2578/0.2459 | +0.0625 | 0.2859 | 0.3056 | 0.0573 | 0.0454 |
| all_pair | native | pca16 | A | 0.3210/0.3164 | -0.0185 | 0.2256 | 0.2332 | 0.0424 | 0.0378 |
| all_pair | native | pca16 | B | 0.3210/0.3164 | -0.0185 | 0.2256 | 0.2332 | 0.0424 | 0.0378 |
| all_pair | native | pca16 | C | 0.3210/0.3164 | -0.0185 | 0.2256 | 0.2332 | 0.0424 | 0.0378 |
| all_pair | native | pca16 | D | 0.3210/0.3164 | -0.0185 | 0.2256 | 0.2332 | 0.0424 | 0.0378 |
| all_pair | pca16_standardized | native | A | 0.2599/0.2656 | -0.0521 | 0.2684 | 0.2312 | 0.0391 | 0.0448 |
| all_pair | pca16_standardized | native | B | 0.2599/0.2656 | -0.0521 | 0.2684 | 0.2312 | 0.0391 | 0.0448 |
| all_pair | pca16_standardized | native | C | 0.2599/0.2656 | -0.0521 | 0.2684 | 0.2312 | 0.0391 | 0.0448 |
| all_pair | pca16_standardized | native | D | 0.2599/0.2656 | -0.0521 | 0.2684 | 0.2312 | 0.0391 | 0.0448 |
| all_pair | pca16_standardized | pca16 | A | 0.2911/0.2961 | -0.0279 | 0.2426 | 0.2098 | 0.0363 | 0.0412 |
| all_pair | pca16_standardized | pca16 | B | 0.2911/0.2961 | -0.0279 | 0.2426 | 0.2098 | 0.0363 | 0.0412 |
| all_pair | pca16_standardized | pca16 | C | 0.2911/0.2961 | -0.0279 | 0.2426 | 0.2098 | 0.0363 | 0.0412 |
| all_pair | pca16_standardized | pca16 | D | 0.2911/0.2961 | -0.0279 | 0.2426 | 0.2098 | 0.0363 | 0.0412 |

## 5. Per-class restricted recall changes (all_pair, E minus controls)

| Class | native teacher native student E−A | E−B | E−C | E−D | pca16 teacher pca16 student E−A | E−B | E−C | E−D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -0.0163 | -0.0163 | -0.0163 | -0.0163 | +0.0147 | +0.0147 | +0.0147 | +0.0147 |
| 2 | -0.0137 | -0.0137 | -0.0137 | -0.0137 | +0.0154 | +0.0154 | +0.0154 | +0.0154 |
| 3 | -0.0080 | -0.0080 | -0.0080 | -0.0080 | +0.0235 | +0.0235 | +0.0235 | +0.0235 |
| 4 | -0.0352 | -0.0352 | -0.0352 | -0.0352 | -0.0421 | -0.0421 | -0.0421 | -0.0421 |
| 5 | -0.0111 | -0.0111 | -0.0111 | -0.0111 | +0.0166 | +0.0166 | +0.0166 | +0.0166 |
| 6 | +0.0068 | +0.0068 | +0.0068 | +0.0068 | -0.0019 | -0.0019 | -0.0019 | -0.0019 |
| 7 | +0.0234 | +0.0234 | +0.0234 | +0.0234 | +0.0075 | +0.0075 | +0.0075 | +0.0075 |
| 8 | +0.0111 | +0.0111 | +0.0111 | +0.0111 | -0.1667 | -0.1667 | -0.1667 | -0.1667 |
| 9 | -0.0106 | -0.0106 | -0.0106 | -0.0106 | -0.0423 | -0.0423 | -0.0423 | -0.0423 |
| 10 | -0.0189 | -0.0189 | -0.0189 | -0.0189 | +0.0570 | +0.0570 | +0.0570 | +0.0570 |
| 11 | -0.0227 | -0.0227 | -0.0227 | -0.0227 | -0.0168 | -0.0168 | -0.0168 | -0.0168 |
| 12 | +0.0237 | +0.0237 | +0.0237 | +0.0237 | -0.0249 | -0.0249 | -0.0249 | -0.0249 |
| 13 | +0.0260 | +0.0260 | +0.0260 | +0.0260 | +0.0832 | +0.0832 | +0.0832 | +0.0832 |
| 14 | -0.0147 | -0.0147 | -0.0147 | -0.0147 | +0.0642 | +0.0642 | +0.0642 | +0.0642 |
| 15 | -0.0123 | -0.0123 | -0.0123 | -0.0123 | +0.0696 | +0.0696 | +0.0696 | +0.0696 |
| 16 | -0.0108 | -0.0108 | -0.0108 | -0.0108 | +0.0165 | +0.0165 | +0.0165 | +0.0165 |
| 17 | -0.0947 | -0.0947 | -0.0947 | -0.0947 | +0.0811 | +0.0811 | +0.0811 | +0.0811 |
| 18 | -0.0357 | -0.0357 | -0.0357 | -0.0357 | -0.0895 | -0.0895 | -0.0895 | -0.0895 |

Full per-class restricted recall summaries for all arms and full per-class changes for all 64 contrasts × all conditions are in JSON/CSV.

## 6. Continuous 19-class metrics, background, AUROC/AUPRC and coverage (all_pair arms)

| Teacher | Student | Arm | 19c macro-F1 | 19c FG macro-F1 | NLL | Brier | Entropy | BG mass | Pred BG frac | BG precision | BG recall | FG-vs-BG AUROC | FG-vs-BG AUPRC | Coverage frac |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native | native | A | 0.1426 | 0.1169 | 2.6090 | 0.8335 | 0.4196 | 0.4960 | 0.7102 | 0.4785 | 0.8568 | 0.7038 | 0.7831 | 0.9779 |
| native | native | B | 0.1653 | 0.1744 | 4.5588 | 1.0806 | 0.5662 | 0.0044 | 0.0002 | 0.0566 | 0.0001 | 0.7038 | 0.7831 | 0.9935 |
| native | native | C | 0.1895 | 0.1757 | 2.8177 | 0.9284 | 0.5790 | 0.1540 | 0.2587 | 0.5929 | 0.3859 | 0.7038 | 0.7831 | 0.9918 |
| native | native | D | 0.1895 | 0.1757 | 2.8177 | 0.9284 | 0.5790 | 0.1540 | 0.2587 | 0.5929 | 0.3859 | 0.7038 | 0.7831 | 0.9918 |
| native | native | E | 0.1795 | 0.1634 | 2.6847 | 0.9031 | 0.6523 | 0.1608 | 0.3166 | 0.5707 | 0.4483 | 0.6883 | 0.7703 | 0.9992 |
| native | pca16 | A | 0.1345 | 0.1089 | 2.0381 | 0.7605 | 0.5120 | 0.5136 | 0.8330 | 0.4488 | 0.9351 | 0.6881 | 0.7679 | 0.4861 |
| native | pca16 | B | 0.1933 | 0.2041 | 4.0335 | 0.9638 | 0.6745 | 0.0038 | 0.0000 | 0.0000 | 0.0000 | 0.6881 | 0.7679 | 0.8644 |
| native | pca16 | C | 0.2177 | 0.2051 | 2.2115 | 0.8269 | 0.6871 | 0.1608 | 0.3043 | 0.5568 | 0.4395 | 0.6881 | 0.7679 | 0.7974 |
| native | pca16 | D | 0.2177 | 0.2051 | 2.2115 | 0.8269 | 0.6871 | 0.1608 | 0.3043 | 0.5568 | 0.4395 | 0.6881 | 0.7679 | 0.7974 |
| native | pca16 | E | 0.2135 | 0.1980 | 2.1761 | 0.8195 | 0.7563 | 0.1651 | 0.3771 | 0.5585 | 0.5221 | 0.6858 | 0.7513 | 0.7712 |
| pca16_standardized | native | A | 0.1769 | 0.1618 | 2.4282 | 0.8669 | 0.6802 | 0.1595 | 0.3139 | 0.5696 | 0.4432 | 0.7036 | 0.7790 | 0.9706 |
| pca16_standardized | native | B | 0.0778 | 0.0495 | 2.4452 | 0.8717 | 0.3552 | 0.6834 | 0.8979 | 0.4320 | 0.9724 | 0.7036 | 0.7790 | 0.7884 |
| pca16_standardized | native | C | 0.1112 | 0.0841 | 2.2488 | 0.7935 | 0.5008 | 0.5078 | 0.8032 | 0.4550 | 0.9177 | 0.7036 | 0.7790 | 0.8881 |
| pca16_standardized | native | D | 0.1112 | 0.0841 | 2.2488 | 0.7935 | 0.5008 | 0.5078 | 0.8032 | 0.4550 | 0.9177 | 0.7036 | 0.7790 | 0.8881 |
| pca16_standardized | native | E | 0.1268 | 0.1005 | 2.2865 | 0.7992 | 0.4679 | 0.5069 | 0.7616 | 0.4652 | 0.8902 | 0.7057 | 0.7832 | 0.8464 |
| pca16_standardized | pca16 | A | 0.1849 | 0.1700 | 2.2249 | 0.8261 | 0.7488 | 0.1614 | 0.3535 | 0.5416 | 0.4816 | 0.6949 | 0.7583 | 0.7051 |
| pca16_standardized | pca16 | B | 0.0495 | 0.0206 | 2.3065 | 0.8839 | 0.3643 | 0.7285 | 0.9726 | 0.4089 | 0.9936 | 0.6949 | 0.7583 | 0.1993 |
| pca16_standardized | pca16 | C | 0.0880 | 0.0607 | 2.0590 | 0.7694 | 0.5579 | 0.5148 | 0.8960 | 0.4271 | 0.9583 | 0.6949 | 0.7583 | 0.3815 |
| pca16_standardized | pca16 | D | 0.0880 | 0.0607 | 2.0590 | 0.7694 | 0.5579 | 0.5148 | 0.8960 | 0.4271 | 0.9583 | 0.6949 | 0.7583 | 0.3815 |
| pca16_standardized | pca16 | E | 0.1073 | 0.0806 | 2.0676 | 0.7684 | 0.5273 | 0.5135 | 0.8505 | 0.4403 | 0.9380 | 0.6890 | 0.7663 | 0.4469 |

## 7. How much observed gain remains under matched post-hoc controls

- **3m_uniform, native, native (restricted macro-F1):** E−A -0.0073 [-0.0116, -0.0026]; E−B -0.0073 [-0.0116, -0.0026]; E−C -0.0073 [-0.0116, -0.0026]; E−D -0.0073 [-0.0116, -0.0027].
- **3m_uniform, native, pca16 (restricted macro-F1):** E−A +0.0094 [+0.0030, +0.0166]; E−B +0.0094 [+0.0029, +0.0164]; E−C +0.0094 [+0.0029, +0.0166]; E−D +0.0094 [+0.0031, +0.0165].
- **3m_uniform, pca16_standardized, native (restricted macro-F1):** E−A +0.0076 [+0.0043, +0.0110]; E−B +0.0076 [+0.0044, +0.0110]; E−C +0.0076 [+0.0044, +0.0110]; E−D +0.0076 [+0.0043, +0.0110].
- **3m_uniform, pca16_standardized, pca16 (restricted macro-F1):** E−A -0.0008 [-0.0057, +0.0038]; E−B -0.0008 [-0.0057, +0.0038]; E−C -0.0008 [-0.0056, +0.0039]; E−D -0.0008 [-0.0056, +0.0039].
- **10m_uniform, native, native (restricted macro-F1):** E−A +0.0024 [-0.0010, +0.0061]; E−B +0.0024 [-0.0010, +0.0060]; E−C +0.0024 [-0.0010, +0.0060]; E−D +0.0024 [-0.0009, +0.0061].
- **10m_uniform, native, pca16 (restricted macro-F1):** E−A +0.0108 [+0.0029, +0.0178]; E−B +0.0108 [+0.0026, +0.0179]; E−C +0.0108 [+0.0030, +0.0180]; E−D +0.0108 [+0.0027, +0.0181].
- **10m_uniform, pca16_standardized, native (restricted macro-F1):** E−A +0.0042 [-0.0003, +0.0086]; E−B +0.0042 [-0.0004, +0.0086]; E−C +0.0042 [-0.0004, +0.0086]; E−D +0.0042 [-0.0004, +0.0086].
- **10m_uniform, pca16_standardized, pca16 (restricted macro-F1):** E−A -0.0049 [-0.0120, +0.0030]; E−B -0.0049 [-0.0118, +0.0028]; E−C -0.0049 [-0.0119, +0.0029]; E−D -0.0049 [-0.0120, +0.0026].
- **30m_uniform, native, native (restricted macro-F1):** E−A -0.0094 [-0.0152, -0.0037]; E−B -0.0094 [-0.0150, -0.0037]; E−C -0.0094 [-0.0152, -0.0037]; E−D -0.0094 [-0.0151, -0.0037].
- **30m_uniform, native, pca16 (restricted macro-F1):** E−A +0.0107 [+0.0024, +0.0189]; E−B +0.0107 [+0.0024, +0.0189]; E−C +0.0107 [+0.0023, +0.0189]; E−D +0.0107 [+0.0023, +0.0188].
- **30m_uniform, pca16_standardized, native (restricted macro-F1):** E−A +0.0090 [+0.0036, +0.0150]; E−B +0.0090 [+0.0035, +0.0149]; E−C +0.0090 [+0.0035, +0.0148]; E−D +0.0090 [+0.0036, +0.0149].
- **30m_uniform, pca16_standardized, pca16 (restricted macro-F1):** E−A -0.0018 [-0.0061, +0.0025]; E−B -0.0018 [-0.0061, +0.0026]; E−C -0.0018 [-0.0062, +0.0024]; E−D -0.0018 [-0.0061, +0.0024].
- **all_pair, native, native (restricted macro-F1):** E−A -0.0102 [-0.0165, -0.0036]; E−B -0.0102 [-0.0166, -0.0036]; E−C -0.0102 [-0.0165, -0.0034]; E−D -0.0102 [-0.0165, -0.0036].
- **all_pair, native, pca16 (restricted macro-F1):** E−A -0.0010 [-0.0102, +0.0089]; E−B -0.0010 [-0.0101, +0.0088]; E−C -0.0010 [-0.0101, +0.0088]; E−D -0.0010 [-0.0101, +0.0087].
- **all_pair, pca16_standardized, native (restricted macro-F1):** E−A +0.0074 [+0.0033, +0.0117]; E−B +0.0074 [+0.0032, +0.0117]; E−C +0.0074 [+0.0032, +0.0118]; E−D +0.0074 [+0.0032, +0.0117].
- **all_pair, pca16_standardized, pca16 (restricted macro-F1):** E−A +0.0070 [+0.0004, +0.0133]; E−B +0.0070 [+0.0003, +0.0134]; E−C +0.0070 [+0.0005, +0.0135]; E−D +0.0070 [+0.0005, +0.0134].

All effects are paired participant-decile contrasts with 10,000-draw bootstrap 95% CIs; full 29 metrics per 64 contrasts, 16 transition metrics per 64 groups and per-class recall CIs are in `PB_R1D_RESULTS.json` and CSV. No outcome selection or gate changes were performed.

## 8. Computation, verification and closeout

- **Scoring artifacts:** 1360 arm records, 5440 arm metric records, 816 offset metadata records, 4352 transition participant records; rotation worker CPU sum `333.3` s; no new model fits.
- **Independent verification:** standalone no-production-import `acmmm/paper_b/pbr1d/pbr1d_verify.py` receipts task1 `22/22`, task2 `23/23`, task3 `29/29`, task4 `23/23` all VERIFIED failures 0; tolerances `atol=1e-8`, `rtol=1e-6`, discrete exact, offset residual `<=1e-10`.
- **Historical preservation:** PB-R1C-R public outputs and private maps/metadata, PB-R1C teacher maps, and PB-R1B-R private maps/predictions hashed and verified unchanged; no historical file modified.
- **Failure/attempt preservation:** aggregate attempt1 job `15561462` failed in CSV-only iteration after writing the complete results JSON and private participant means; failure log preserved in private `attempts/aggregate_attempt1_failed/`, reporting-only CSV writer produced CSV from frozen results JSON without changing estimates; all submitted verification stages passed on first attempt with no PB-R1D scoring/tolerance changes after the preserved aggregate failure.
- **Limitations:** development cohort processed WEAR `sbj_1..17` only; no sealed/sbj_0/test data; I3D feature upstream receptive-field/flow/normalization UNVERIFIED; exploratory diagnostics only, no gates/target-label tuning/architecture changes; participant bootstrap treats repeated rotations as participant means and is descriptive; B–D preserve foreground-only ordering by construction, so restricted differences primarily reflect background decision adjustment vs teacher-side retraining; continuous 19-class and restricted metrics are reported separately.

**STOP after PB-R1D** — no PB-R2/follow-on/new data/redesign/gate changes without explicit new authorization.
