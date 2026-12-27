# PB-R1B — Soft-Distillation Opportunity Diagnostics Report

**Status:** `PB_R1B_COMPLETE_VERIFIED` — CPU-only exploratory diagnostics on the development-cohort WEAR cache; no new algorithm, no retrospective gate modification, no evaluation-label selection.

- **Protocol:** `acmmm/paper_b/pbr1b/CMJ_PBR1B_PROTOCOL_FROZEN.json` SHA-256 `c414fe5ba0ae66f6ec92592e0d8f34e210cc114748b480f9c62a0ba973c71a13`; freeze commit `de2157e2c319c47372800fd3308d0d914334cf6c`; base HEAD `9468fd6407bc7b00e19fd177c5b5a11ac0d6bf7e`.
- **PB-R1A provenance:** frozen protocol SHA-256 `97adb0d547cc42cdc06979514bb841ca5f5f11445155e3e4ea0c6f4124b91dbb`; historical PB-R1A public/failed-gate evidence preserved read-only.
- **Scope/limits:** read-only development cohort `sbj_1..17`; CPU-only Slurm; no `sbj_0`/sealed data, downloads, installations, GPU, new datasets or new methodology. Repeated rotations/seeds reuse participants; participant bootstrap treats 17 participant means as units. Processed I3D features used as given; upstream I3D scope remains UNVERIFIED.

## 1. Independent reconstruction of existing soft-distillation contrasts and audit

- **Reconstruction parity:** 10 existing soft-distillation cell/representation/method aggregates reconstructed from stored predictions and independently rebuilt labels/metrics; published aggregate all-close = `True` (max abs diff `0.000e+00`); private participant mean comparison all-close = `True` (max abs diff `0.000e+00`).
- **Existing paired/shuffled and allocation contrasts (macro-F1; 10,000-draw paired participant 95% CI):**

| Contrast | Diff [95% CI] |
|---|---:|
| all_pair_native_soft_minus_shuffled | +0.0924 [+0.0749, +0.1090] |
| 3m_native_uniform_minus_contiguous | +0.0315 [+0.0231, +0.0412] |
| 3m_native_random_minus_contiguous | +0.0226 [+0.0182, +0.0271] |
| 3m_native_random_minus_uniform | -0.0089 [-0.0176, -0.0006] |
| all_pair_minus_3m_uniform_native | +0.0539 [+0.0381, +0.0707] |
| all_pair_minus_3m_contiguous_native | +0.0855 [+0.0696, +0.1017] |
| all_pair_minus_3m_random_native | +0.0628 [+0.0496, +0.0760] |
| all_pair_pca16_soft_minus_shuffled | +0.1571 [+0.1293, +0.1849] |
| 3m_pca16_uniform_minus_contiguous | +0.0686 [+0.0560, +0.0826] |
| 3m_pca16_random_minus_contiguous | +0.0588 [+0.0502, +0.0673] |
| 3m_pca16_random_minus_uniform | -0.0098 [-0.0191, -0.0006] |
| all_pair_minus_3m_uniform_pca16 | +0.0745 [+0.0539, +0.0954] |
| all_pair_minus_3m_contiguous_pca16 | +0.1431 [+0.1158, +0.1704] |
| all_pair_minus_3m_random_pca16 | +0.0843 [+0.0642, +0.1044] |

- **Teacher quality:** native teacher converged all rotations = `True` (n_iter range `70–105`), PCA16 teacher converged all rotations = `True`. Privileged evaluation-video teacher macro-F1: native `0.3140`, PCA16 `0.3042`.
- **Teacher soft targets on selected anchor video (descriptive):** native all-pair mean background soft probability `0.5216`; fraction of rows with soft background mass >0.9 `0.4002`; PCA16 all-pair mean background soft probability `0.1633`.
- **Background collapse / class coverage (student, existing all-pair native soft distillation):** predicted background fraction `0.7099` (true `0.4002`; overprediction ratio `1.774`), predicted foreground classes present `17.57`/18, foreground zero-F1 classes `7.01`, background recall `0.8569`; macro-F1 `0.1430`, foreground macro-F1 `0.1173`.
- **Optimization convergence (unchanged PB-R1A L-BFGS-B maxiter=400):** native existing soft fits hitting maxiter `13/13` (success true `0/13`, grad_inf max `1.619e+01`); PCA16 hitting maxiter `1/13` (success true `12/13`). This is a preserved convergence qualification, not tuned away.
- **Representation conditioning (design Gram condition number across 17 rotations):** IMU anchor native median `7.19e+05` vs PCA16 median `4.89e+00`; video pool native median `2.16e+05` vs PCA16 median `1.00e+00`.

## 2. Soft-distillation learning curves and matched shuffled controls

Participant-averaged macro-F1 (paired soft distillation / matched shuffled). Existing verified PB-R1A cells reused after exact prediction/metric parity checks.

| Budget | Strategy | Native paired | Native shuffled | PCA16 paired | PCA16 shuffled |
|---|---|---:|---:|---:|---:|
| all | all | 0.1430 | 0.0506 | 0.1849 | 0.0278 |
| 1m | contiguous | 0.0515 | 0.0266 | 0.0404 | 0.0201 |
| 1m | uniform | 0.0664 | 0.0365 | 0.0777 | 0.0273 |
| 1m | random | 0.0579 | 0.0383 | 0.0571 | 0.0284 |
| 3m | contiguous | 0.0575 | 0.0255 | 0.0418 | 0.0162 |
| 3m | uniform | 0.0891 | 0.0477 | 0.1104 | 0.0387 |
| 3m | random | 0.0802 | 0.0461 | 0.1006 | 0.0380 |
| 10m | contiguous | 0.0695 | 0.0343 | 0.0631 | 0.0182 |
| 10m | uniform | 0.1061 | 0.0533 | 0.1582 | 0.0365 |
| 10m | random | 0.1048 | 0.0529 | 0.1482 | 0.0371 |
| 30m | contiguous | 0.1020 | 0.0525 | 0.1081 | 0.0213 |
| 30m | uniform | 0.1243 | 0.0542 | 0.1839 | 0.0304 |
| 30m | random | 0.1223 | 0.0549 | 0.1752 | 0.0311 |

- **Paired vs shuffled (macro-F1 diff [95% CI]) and matched supervised IMU gap:**

| Contrast | Diff [95% CI] |
|---|---:|
| 10m_contiguous_native_soft_vs_matched_imu | -0.0126 [-0.0213, -0.0049] |
| 10m_contiguous_native_soft_vs_shuffled | +0.0352 [+0.0289, +0.0413] |
| 10m_contiguous_pca16_soft_vs_matched_imu | -0.0252 [-0.0368, -0.0145] |
| 10m_contiguous_pca16_soft_vs_shuffled | +0.0449 [+0.0379, +0.0522] |
| 10m_random_native_soft_vs_matched_imu | -0.1321 [-0.1506, -0.1113] |
| 10m_random_native_soft_vs_shuffled | +0.0518 [+0.0438, +0.0605] |
| 10m_random_pca16_soft_vs_matched_imu | -0.1084 [-0.1224, -0.0942] |
| 10m_random_pca16_soft_vs_shuffled | +0.1112 [+0.0923, +0.1282] |
| 10m_uniform_native_soft_vs_matched_imu | -0.1472 [-0.1719, -0.1219] |
| 10m_uniform_native_soft_vs_shuffled | +0.0528 [+0.0422, +0.0636] |
| 10m_uniform_pca16_soft_vs_matched_imu | -0.1110 [-0.1310, -0.0914] |
| 10m_uniform_pca16_soft_vs_shuffled | +0.1217 [+0.1004, +0.1418] |
| 1m_contiguous_native_soft_vs_matched_imu | +0.0039 [-0.0011, +0.0087] |
| 1m_contiguous_native_soft_vs_shuffled | +0.0249 [+0.0204, +0.0294] |
| 1m_contiguous_pca16_soft_vs_matched_imu | -0.0044 [-0.0109, +0.0016] |
| 1m_contiguous_pca16_soft_vs_shuffled | +0.0203 [+0.0161, +0.0256] |
| 1m_random_native_soft_vs_matched_imu | -0.0070 [-0.0094, -0.0040] |
| 1m_random_native_soft_vs_shuffled | +0.0196 [+0.0168, +0.0224] |
| 1m_random_pca16_soft_vs_matched_imu | -0.0056 [-0.0077, -0.0035] |
| 1m_random_pca16_soft_vs_shuffled | +0.0287 [+0.0255, +0.0320] |
| 1m_uniform_native_soft_vs_matched_imu | -0.0056 [-0.0117, +0.0005] |
| 1m_uniform_native_soft_vs_shuffled | +0.0299 [+0.0239, +0.0366] |
| 1m_uniform_pca16_soft_vs_matched_imu | +0.0081 [+0.0027, +0.0135] |
| 1m_uniform_pca16_soft_vs_shuffled | +0.0504 [+0.0443, +0.0563] |
| 30m_contiguous_native_soft_vs_matched_imu | -0.0447 [-0.0595, -0.0288] |
| 30m_contiguous_native_soft_vs_shuffled | +0.0495 [+0.0412, +0.0577] |
| 30m_contiguous_pca16_soft_vs_matched_imu | -0.0493 [-0.0659, -0.0318] |
| 30m_contiguous_pca16_soft_vs_shuffled | +0.0868 [+0.0720, +0.1012] |
| 30m_random_native_soft_vs_matched_imu | -0.1872 [-0.2155, -0.1559] |
| 30m_random_native_soft_vs_shuffled | +0.0674 [+0.0550, +0.0802] |
| 30m_random_pca16_soft_vs_matched_imu | -0.1732 [-0.2007, -0.1448] |
| 30m_random_pca16_soft_vs_shuffled | +0.1441 [+0.1183, +0.1687] |
| 30m_uniform_native_soft_vs_matched_imu | -0.1992 [-0.2285, -0.1674] |
| 30m_uniform_native_soft_vs_shuffled | +0.0700 [+0.0575, +0.0829] |
| 30m_uniform_pca16_soft_vs_matched_imu | -0.1827 [-0.2112, -0.1525] |
| 30m_uniform_pca16_soft_vs_shuffled | +0.1535 [+0.1262, +0.1810] |
| 3m_contiguous_native_soft_vs_matched_imu | +0.0103 [+0.0065, +0.0142] |
| 3m_contiguous_native_soft_vs_shuffled | +0.0320 [+0.0273, +0.0361] |
| 3m_contiguous_pca16_soft_vs_matched_imu | -0.0053 [-0.0102, -0.0009] |
| 3m_contiguous_pca16_soft_vs_shuffled | +0.0257 [+0.0212, +0.0305] |
| 3m_random_native_soft_vs_matched_imu | -0.0515 [-0.0590, -0.0434] |
| 3m_random_native_soft_vs_shuffled | +0.0340 [+0.0289, +0.0394] |
| 3m_random_pca16_soft_vs_matched_imu | -0.0320 [-0.0377, -0.0266] |
| 3m_random_pca16_soft_vs_shuffled | +0.0626 [+0.0528, +0.0718] |
| 3m_uniform_native_soft_vs_matched_imu | -0.0420 [-0.0531, -0.0306] |
| 3m_uniform_native_soft_vs_shuffled | +0.0414 [+0.0311, +0.0528] |
| 3m_uniform_pca16_soft_vs_matched_imu | -0.0260 [-0.0382, -0.0156] |
| 3m_uniform_pca16_soft_vs_shuffled | +0.0717 [+0.0594, +0.0849] |
| all_pair_native_soft_vs_matched_imu | -0.2137 [-0.2426, -0.1810] |
| all_pair_native_soft_vs_shuffled | +0.0924 [+0.0749, +0.1090] |
| all_pair_pca16_soft_vs_matched_imu | -0.2086 [-0.2434, -0.1721] |
| all_pair_pca16_soft_vs_shuffled | +0.1571 [+0.1291, +0.1853] |

- **Allocation contrasts (macro-F1 diff [95% CI]):**

| Contrast | Diff [95% CI] |
|---|---:|
| 10m_native_random_minus_contiguous | +0.0353 [+0.0292, +0.0423] |
| 10m_native_random_minus_uniform | -0.0013 [-0.0082, +0.0059] |
| 10m_native_uniform_minus_contiguous | +0.0366 [+0.0263, +0.0470] |
| 10m_pca16_random_minus_contiguous | +0.0851 [+0.0682, +0.1021] |
| 10m_pca16_random_minus_uniform | -0.0100 [-0.0185, -0.0018] |
| 10m_pca16_uniform_minus_contiguous | +0.0951 [+0.0763, +0.1128] |
| 1m_native_random_minus_contiguous | +0.0064 [+0.0033, +0.0095] |
| 1m_native_random_minus_uniform | -0.0085 [-0.0144, -0.0033] |
| 1m_native_uniform_minus_contiguous | +0.0149 [+0.0098, +0.0206] |
| 1m_pca16_random_minus_contiguous | +0.0167 [+0.0123, +0.0205] |
| 1m_pca16_random_minus_uniform | -0.0206 [-0.0255, -0.0152] |
| 1m_pca16_uniform_minus_contiguous | +0.0372 [+0.0303, +0.0444] |
| 30m_native_random_minus_contiguous | +0.0203 [+0.0083, +0.0333] |
| 30m_native_random_minus_uniform | -0.0019 [-0.0055, +0.0017] |
| 30m_native_uniform_minus_contiguous | +0.0223 [+0.0100, +0.0356] |
| 30m_pca16_random_minus_contiguous | +0.0671 [+0.0428, +0.0929] |
| 30m_pca16_random_minus_uniform | -0.0087 [-0.0160, -0.0014] |
| 30m_pca16_uniform_minus_contiguous | +0.0758 [+0.0504, +0.1039] |
| 3m_native_random_minus_contiguous | +0.0226 [+0.0183, +0.0270] |
| 3m_native_random_minus_uniform | -0.0089 [-0.0175, -0.0006] |
| 3m_native_uniform_minus_contiguous | +0.0315 [+0.0230, +0.0415] |
| 3m_pca16_random_minus_contiguous | +0.0588 [+0.0503, +0.0674] |
| 3m_pca16_random_minus_uniform | -0.0098 [-0.0190, -0.0009] |
| 3m_pca16_uniform_minus_contiguous | +0.0686 [+0.0560, +0.0826] |

Foreground macro-F1 at 3m/10m uniform (native / PCA16 paired): `0.0647` / `0.1445` (3m PCA16 uniform `0.0955`).

## 3. PCA-dimension and softmax-temperature sensitivity (3/10 min uniform; descriptive only)

| Budget | Dim | T=1 macro-F1 | T=2 macro-F1 | T=4 macro-F1 |
|---|---|---:|---:|---:|
| 3m | pca8 | 0.1001 | 0.1006 | 0.0957 |
| 3m | pca16 | 0.1104 | 0.1099 | 0.1056 |
| 3m | pca32 | 0.1066 | 0.1066 | 0.1004 |
| 3m | pca64 | 0.0930 | 0.0919 | 0.0899 |
| 3m | pca128 | 0.0741 | 0.0755 | 0.0725 |
| 3m | native | 0.0891 | 0.0819 | 0.0763 |
| 10m | pca8 | 0.1447 | 0.1374 | 0.1205 |
| 10m | pca16 | 0.1582 | 0.1533 | 0.1423 |
| 10m | pca32 | 0.1599 | 0.1553 | 0.1414 |
| 10m | pca64 | 0.1437 | 0.1421 | 0.1310 |
| 10m | pca128 | 0.1082 | 0.1095 | 0.1064 |
| 10m | native | 0.1061 | 0.0958 | 0.0888 |

These 36 cells per rotation are sensitivity reporting only; no dimension/temperature was chosen using evaluation labels and no gate is defined.

## 4. Uniform vs IMU-only k-center / regularized D-optimal block selection (3/10 min, PCA16 T=1)

Equal k=6/20 10 s blocks per anchor, identical full-block candidate pools, selection receives IMU block-mean features only (no unselected video or annotations). Post-hoc coverage shown separately.

| Budget | Method | Soft macro-F1 | Matched supervised IMU macro-F1 | Gap soft-matched | Foreground macro-F1 | FG classes present (mean) | Class entropy |
|---|---|---:|---:|---:|---:|---:|---:|
| 3m | uniform | 0.1104 | 0.1364 | -0.0260 | 0.0955 | 9.53 | 0.6710 |
| 3m | kcenter_imu | 0.0785 | 0.1090 | -0.0305 | 0.0630 | 6.06 | 0.5475 |
| 3m | doptimal_imu | 0.0940 | 0.1089 | -0.0149 | 0.0849 | 7.06 | 0.6274 |
| 10m | uniform | 0.1582 | 0.2692 | -0.1110 | 0.1445 | 17.47 | 0.8061 |
| 10m | kcenter_imu | 0.1398 | 0.2465 | -0.1067 | 0.1266 | 14.12 | 0.7309 |
| 10m | doptimal_imu | 0.1383 | 0.2319 | -0.0936 | 0.1314 | 14.06 | 0.8275 |

| Selection contrast | Diff [95% CI] |
|---|---:|
| selection_10m_doptimal_imu_minus_uniform_matched | -0.0373 [-0.0506, -0.0235] |
| selection_10m_doptimal_imu_minus_uniform_soft | -0.0200 [-0.0301, -0.0093] |
| selection_10m_doptimal_imu_soft_vs_matched_imu | -0.0936 [-0.1084, -0.0793] |
| selection_10m_kcenter_imu_minus_uniform_matched | -0.0227 [-0.0408, -0.0052] |
| selection_10m_kcenter_imu_minus_uniform_soft | -0.0184 [-0.0305, -0.0062] |
| selection_10m_kcenter_imu_soft_vs_matched_imu | -0.1067 [-0.1257, -0.0857] |
| selection_10m_kcenter_minus_doptimal_soft | +0.0015 [-0.0076, +0.0109] |
| selection_10m_uniform_soft_vs_matched_imu | -0.1110 [-0.1304, -0.0913] |
| selection_3m_doptimal_imu_minus_uniform_matched | -0.0276 [-0.0412, -0.0134] |
| selection_3m_doptimal_imu_minus_uniform_soft | -0.0164 [-0.0275, -0.0054] |
| selection_3m_doptimal_imu_soft_vs_matched_imu | -0.0149 [-0.0227, -0.0063] |
| selection_3m_kcenter_imu_minus_uniform_matched | -0.0275 [-0.0390, -0.0148] |
| selection_3m_kcenter_imu_minus_uniform_soft | -0.0319 [-0.0383, -0.0253] |
| selection_3m_kcenter_imu_soft_vs_matched_imu | -0.0305 [-0.0389, -0.0231] |
| selection_3m_kcenter_minus_doptimal_soft | -0.0155 [-0.0242, -0.0069] |
| selection_3m_uniform_soft_vs_matched_imu | -0.0260 [-0.0378, -0.0158] |

## 5. Matched supervised gaps, failure patterns, coverage vs transfer efficiency, compute

- **Matched supervised IMU gaps:** all learning-curve and selection cells report privileged matched-duration labeled IMU references fit on the exact same selected rows. The gap table above and `PB_R1B_RESULTS.json`/CSV quantify the shortfall; no transfer claim is made relative to matched supervised IMU.
- **Failure patterns:** see per-class precision/recall/F1 rows in `CMJ_PBR1B_COMPARISON_TABLE.csv` and JSON per-class aggregates; low absolute macro-F1, zero-F1 foreground classes, background-overprediction and native maxiter convergence qualifications are preserved as negative/limiting findings. No gate thresholds were changed.
- **Coverage vs transfer efficiency (native learning curves):** descriptive Pearson correlation across 13 cells between foreground-class coverage and soft macro-F1 `0.9367787030071288`; coverage vs matched-supervised macro-F1 `0.9697844689250908`; coverage vs soft-minus-shuffled transfer signal `0.8629688597379482`. Soft-minus-shuffled uses identical selected rows (same coverage); soft-minus-matched isolates the supervised-reference gap. These are descriptive associations, not causal or confirmatory claims.
- **Coverage vs transfer efficiency (pca16 learning curves):** descriptive Pearson correlation across 13 cells between foreground-class coverage and soft macro-F1 `0.9879240957503523`; coverage vs matched-supervised macro-F1 `0.9632288168612195`; coverage vs soft-minus-shuffled transfer signal `0.9697682581719572`. Soft-minus-shuffled uses identical selected rows (same coverage); soft-minus-matched isolates the supervised-reference gap. These are descriptive associations, not causal or confirmatory claims.
- **Selection coverage vs efficiency (3m):** uniform soft `0.1104`, matched `0.1364`, gap `-0.0260`, FG coverage `9.53`; kcenter_imu soft `0.0785`, matched `0.1090`, gap `-0.0305`, FG coverage `6.06`; doptimal_imu soft `0.0940`, matched `0.1089`, gap `-0.0149`, FG coverage `7.06`.
- **Selection coverage vs efficiency (10m):** uniform soft `0.1582`, matched `0.2692`, gap `-0.1110`, FG coverage `17.47`; kcenter_imu soft `0.1398`, matched `0.2465`, gap `-0.1067`, FG coverage `14.12`; doptimal_imu soft `0.1383`, matched `0.2319`, gap `-0.0936`, FG coverage `14.06`.
- **New-fit optimization convergence (unchanged PB-R1A maxiter=400; descriptive, no tuning):** native new soft-hit-maxiter fits `422/425`; PCA16 new soft-hit-maxiter fits `28/425`. Full per-cell/temperature/dimension breakdown in `acmmm/paper_b/pbr1b/CMJ_PBR1B_NEW_FIT_CONVERGENCE.json`.
- **Compute:** new scoring worker CPU `3600.1` s across 17 rotations; total new fits `3434`, new cells `2890`, sensitivity cells `612`; full Slurm/local accounting in `CMJ_PBR1B_RESOURCE_ACCOUNTING.json`.
- **Verification and preserved failures:** independent no-production-import receipts for tasks 1–5 are under `acmmm/paper_b/pbr1b/` (all atol=1e-8/rtol=1e-6, discrete exact). Task-1 v1/v2 failed scripts/logs are preserved with an erratum; corrected v3 produced the task-1 audit. Aggregation attempts 1–2 failed before writing results (nested-dict initialization; missing new 10m uniform soft cell in selection aggregate); corrected versioned aggregator v3 produced identical-math JSON/CSV. Scoring did not start before the protocol freeze commit and no scoring code, thresholds or tolerances were altered after failure. All PB-R1B findings are exploratory development-cohort diagnostics.

**STOP after PB-R1B** — no PB-R2, follow-on experiments, dataset acquisition, new methodology, or historical gate changes without explicit new authorization.
