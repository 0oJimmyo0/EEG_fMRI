# PB-R1C — Teacher Transferability Diagnostics

**Status:** `PB_R1C_COMPLETE_VERIFIED` — exploratory teacher representation, teacher probability-variant, scaling, and residual teacher-advantage diagnostics with participant-paired 95% CIs. No new methods, no target-label tuning, no retrospective gates; historical PB-R1A/PB-R1B/PB-R1B-R outputs preserved.

- **Protocol:** `acmmm/paper_b/pbr1c/CMJ_PBR1C_PROTOCOL_FROZEN.json` SHA-256 `193ba56cbab6746f82d71910979162f85881decb8a6aabe86e401cebbfcad577`; freeze commit `f48b3be0002d685769788afb999f371f0b78c03f`; base HEAD `e54318b9a1c112296bb10099de0c646f262c3401`.
- **Inherited provenance:** PB-R1A protocol `97adb0d547cc42cdc06979514bb841ca5f5f11445155e3e4ea0c6f4124b91dbb`; PB-R1B protocol `c414fe5ba0ae66f6ec92592e0d8f34e210cc114748b480f9c62a0ba973c71a13`; PB-R1B-R protocol `35beab7f83f005fbd42b8a2d3ddff141c9e3f23bb1e82283983e85ce694efc2e`; historical PB-R1B-R public outputs byte-preserved.
- **Protocol history / preserved failures:** v1 SHA `6a9c62b0...`, v2 SHA `2a769b14...`, v3 SHA `87b3758e...`, v4 SHA `9b67d118...`, v5 SHA `4ad25f11...` preserved under `acmmm/paper_b/pbr1c/`; v6 current frozen protocol completes the numerical CPU-dispatch correction. Preserved failures: teacher attempt1 job `15550865` (strict inherited-map refit parity); teacher attempt2 job `15550931` (`pca16_unscaled` rotations 4/5 hit `max_iter=1000`, diagnostic converged at 1126/1231 with max_iter=3000); worker attempt1 job `15551142` (85-manifest master precheck bug, no outputs); stage1 verification attempt1 job `15551190` (new-teacher refit parity failure, 1/22 checks, max W diff `0.01498` / b diff `0.1740`) caused by cross-node OpenBLAS kernel dispatch; worker v5 attempt1 job `15552301` rotation16 failed strict Newton polish on Skylake AVX512/NumPy dispatch; v5 forced Haswell OpenBLAS kernels, and v6 additionally forced `NPY_DISABLE_CPU_FEATURES=X86_V4,AVX512_ICL,AVX512_SPR` (X86_V3/AVX2 NumPy features) before NumPy import in all teacher/worker/aggregate/verifier entry points; all teacher rotations rerun under v6, and rotation0 144 converged fits reused only after exact teacher-map/dependency and KKT parity. All attempts counted; no tolerance relaxation or solver-limit change.
- **Scope:** development cohort `sbj_1..17`; CPU-only Slurm; no `sbj_0`/sealed/downloads/installations/GPU/new datasets/methods. Tolerances `atol=1e-8`, `rtol=1e-6`, discrete exact; strict student solver acceptance `grad_inf<=1e-8`.

## 0. Stage1 refit erratum and deterministic numerical correction (v5/v6)

- **Erratum artifact:** `acmmm/paper_b/pbr1c/CMJ_PBR1C_STAGE1_REFIT_ERRATUM.json` (SHA-256 `d00a0e17b8f763c140c3fe9b33de09fb26f9b3f110b756294fd4a5a4426a35e8`).
- **Root cause:** Incomplete numerical environment pinning exposed cross-node CPU runtime dispatch in two layers: (1) OpenBLAS 0.3.24 via FlexiBLAS 3.3.1 selected Haswell kernels on older nodes vs SkylakeX kernels on newer nodes, causing last-bit PCA/LBFGS differences that inherited teacher tol=1e-4 amplified into non-reproducible pca16_unscaled parameters; v5 forced OPENBLAS_CORETYPE=Haswell but (2) NumPy runtime CPU feature dispatch still used X86_V4/AVX512 on Skylake/Cascade Lake vs X86_V3/AVX2 on Haswell, changing strict Newton-CG polish arithmetic on a rotation16 fit and causing grad_inf=2.467e-08 >1e-8 at newton_maxiter=20. v6 additionally disables NumPy X86_V4/AVX512_ICL/AVX512_SPR before NumPy import, making Haswell, Skylake and Cascade Lake bit-identical; no solver limit/tolerance/objective changed.
- **Not implementation/statistical defects:** inputs/X, labels, row ordering, class weights, PCA centering/scaling/sign convention, intercept handling, C=1 regularization and sklearn solver config matched exactly; same-node repeated refits were bit-identical. The failure was cross-node runtime CPU dispatch: OpenBLAS Haswell vs SkylakeX kernels, plus residual NumPy X86_V3/AVX2 vs X86_V4/AVX512 ufunc arithmetic; inherited teacher `tol=1e-4` and strict student Newton-CG polish exposed the last-bit differences.
- **Correction:** forced `OPENBLAS_CORETYPE=Haswell`, `FLEXIBLAS=openblas`, single-thread BLAS and `NPY_DISABLE_CPU_FEATURES=X86_V4,AVX512_ICL,AVX512_SPR` before NumPy import in teacher/worker/aggregate/verifier entry points (protocol v6); objective/C/tol/config and solver iteration limits unchanged; all teacher rotations rerun and rotation0 reuse re-audited under v6. Forced Haswell+numpy-X86_V3 mode was verified bit-identical across Haswell, Skylake and Cascade Lake nodes; the rotation16 failing fit converges in 9 Newton iterations (same as Haswell) once NumPy AVX512 features are disabled.
- **Affected v4 teacher outputs:** rotations `[8, 9, 10, 11, 12, 13, 14, 15, 16]`, variants `['pca16_unscaled', 'pca32_standardized']` (changed max W `1.498e-02`, max b `1.740e-01`); rotations 0–7 maps identical; all v4 outputs preserved privately.
- **Rotation0 reuse audit:** `REUSED_VERIFIED_UNAFFECTED_UNDER_V6`; all checks `True`; max independent KKT gradient `2.634e-09`, max objective diff `9.095e-13`, teacher eval/target/background metric diffs all `0.0`; 144 models/predictions byte-identical and hash-preserved.

## 1. Task 1 — Teacher training, weighting, scaling, probabilities, calibration

| Teacher representation | n_iter mean (min–max) | raw grad max | sklearn-scaled grad max | source macro-F1 | eval-video macro-F1 | eval-video FG-F1 | eval-video NLL | eval-video BG mass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| native | 91.5 (70–105) | 1.668e+00 | 9.940e-05 | 0.9998 | 0.3140 | 0.2947 | 3.7685 | 0.5399 |
| pca16_unscaled | 652.1 (430–1197) | 1.680e+00 | 9.952e-05 | 0.5828 | 0.3011 | 0.2942 | 2.3090 | 0.2115 |
| pca16_standardized | 76.1 (60–92) | 1.593e+00 | 9.725e-05 | 0.5820 | 0.3042 | 0.2976 | 2.2389 | 0.2070 |
| pca32_standardized | 85.2 (69–122) | 1.644e+00 | 9.845e-05 | 0.6957 | 0.3158 | 0.3057 | 2.4395 | 0.2565 |

- **Training:** inherited sklearn multinomial logistic config `C=1.0`, `lbfgs`, `tol=1e-4`, `class_weight='balanced'`, `fit_intercept=True`, convergence budget `max_iter=3000`; all 4 representations ×17 rotations converged with all 19 classes. Inherited native/PCA16-standardized official maps are PB-R1A maps with exact PB-R1A map/prediction parity; their loose-tolerance refit difference is recorded as diagnostic. Raw teacher gradients are large because sklearn optimizes normalized objective with `tol=1e-4`; strict `grad_inf<=1e-8` is enforced only for soft-distillation student fits, as pre-specified.
- **Weighting:** every rotation has all 19 classes; source rows summary mean `15211`; class-weight min/max means `0.1278` / `1.9409`; background weight mean `0.1278`, foreground weight mean `1.6524`.
- **Scaling/PCA diagnostic:** visual active dims `[2048]`, valid rank `[2048]`, kept top32 `[32]`; PCA16 explained variance ratio mean `0.4048`, PCA32 `0.5053`; PCA16-unscaled covariance condition median `1.20e+01`; PCA16 prefix parity vs PB-R1A all ok `True`.

### Source-only cross-fitted temperature calibration (native / PCA16-standardized)

| Teacher | target T mean (min–max) | OOF NLL calibrated | OOF NLL uncalibrated | OOF Brier calibrated | OOF Brier uncalibrated |
|---|---:|---:|---:|---:|---:|
| native | 0.2245 (0.0500–0.3955) | 0.0013 | 0.0097 | 0.0004 | 0.0017 |
| pca16_standardized | 1.4358 (1.2842–1.5539) | 1.3852 | 1.4545 | 0.6193 | 0.6305 |

### Teacher selected-anchor target diagnostics (all_pair)

| Teacher representation / variant | mean soft BG prob | mean normalized entropy | hard argmax BG frac | hard argmax FG classes present |
|---|---:|---:|---:|---:|
| native / original | 0.5216 | 0.1163 | 0.5405 | 18.00 |
| pca16_unscaled / original | 0.1666 | 0.3745 | 0.1829 | 17.94 |
| pca16_standardized / original | 0.1633 | 0.3892 | 0.1806 | 17.94 |
| pca32_standardized / original | 0.2192 | 0.3051 | 0.2433 | 17.94 |
| native / hard_pseudo_labels | 0.5405 | 0.0000 | 0.5405 | 18.00 |
| native / source_crossfit_temperature | 0.5395 | 0.0224 | 0.5405 | 18.00 |
| native / bidirectional_bg_logit_match | 0.2604 | 0.1725 | 0.2734 | 18.00 |
| pca16_standardized / hard_pseudo_labels | 0.1806 | 0.0000 | 0.1806 | 17.94 |
| pca16_standardized / source_crossfit_temperature | 0.1499 | 0.5103 | 0.1806 | 17.94 |
| pca16_standardized / bidirectional_bg_logit_match | 0.7030 | 0.1745 | 0.7685 | 16.24 |

## 2. Tasks 2–3 — Grid: paired vs shuffled, teacher variants, probability behavior

All values below are participant-averaged means over 17 participants (student: 4 eval rotations ×5 seeds =20 units; teacher eval-video: 4 units). Full per-class metrics, diagnostics and all-condition contrasts are in JSON/CSV.

### Task 2 teacher-representation grid (paired and matched shuffled)

| Condition | Teacher | Student | Paired macro-F1 | Shuffled macro-F1 | Paired−shuffled [95% CI] | Paired FG-F1 | Paired NLL | Paired BG mass |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 3m_uniform | native | native | 0.0891 | 0.0477 | +0.0415 [+0.0312, +0.0528] | 0.0647 | 4.5626 | 0.5290 |
| 3m_uniform | native | pca16 | 0.0898 | 0.0428 | +0.0470 [+0.0374, +0.0593] | 0.0638 | 3.0340 | 0.4976 |
| 3m_uniform | pca16_unscaled | native | 0.0939 | 0.0401 | +0.0538 [+0.0449, +0.0629] | 0.0815 | 4.0311 | 0.1560 |
| 3m_uniform | pca16_unscaled | pca16 | 0.1092 | 0.0390 | +0.0702 [+0.0579, +0.0832] | 0.0941 | 2.8665 | 0.1468 |
| 3m_uniform | pca16_standardized | native | 0.0946 | 0.0401 | +0.0544 [+0.0456, +0.0635] | 0.0822 | 3.9748 | 0.1533 |
| 3m_uniform | pca16_standardized | pca16 | 0.1104 | 0.0387 | +0.0717 [+0.0596, +0.0848] | 0.0955 | 2.8395 | 0.1442 |
| 3m_uniform | pca32_standardized | native | 0.0960 | 0.0418 | +0.0543 [+0.0439, +0.0652] | 0.0805 | 4.2263 | 0.2061 |
| 3m_uniform | pca32_standardized | pca16 | 0.1122 | 0.0409 | +0.0713 [+0.0564, +0.0866] | 0.0942 | 2.9742 | 0.1945 |
| 10m_uniform | native | native | 0.1065 | 0.0533 | +0.0531 [+0.0428, +0.0640] | 0.0823 | 4.4018 | 0.4736 |
| 10m_uniform | native | pca16 | 0.1180 | 0.0358 | +0.0823 [+0.0691, +0.0972] | 0.0920 | 2.4246 | 0.5023 |
| 10m_uniform | pca16_unscaled | native | 0.1263 | 0.0478 | +0.0785 [+0.0658, +0.0927] | 0.1147 | 3.6459 | 0.1555 |
| 10m_uniform | pca16_unscaled | pca16 | 0.1584 | 0.0366 | +0.1218 [+0.1006, +0.1423] | 0.1446 | 2.4238 | 0.1577 |
| 10m_uniform | pca16_standardized | native | 0.1258 | 0.0478 | +0.0780 [+0.0645, +0.0918] | 0.1142 | 3.5901 | 0.1535 |
| 10m_uniform | pca16_standardized | pca16 | 0.1582 | 0.0365 | +0.1217 [+0.1005, +0.1420] | 0.1445 | 2.4065 | 0.1554 |
| 10m_uniform | pca32_standardized | native | 0.1238 | 0.0505 | +0.0733 [+0.0597, +0.0880] | 0.1084 | 3.8862 | 0.2034 |
| 10m_uniform | pca32_standardized | pca16 | 0.1628 | 0.0435 | +0.1194 [+0.0995, +0.1391] | 0.1456 | 2.4148 | 0.2099 |
| 30m_uniform | native | native | 0.1244 | 0.0543 | +0.0701 [+0.0579, +0.0828] | 0.0998 | 3.7873 | 0.4781 |
| 30m_uniform | native | pca16 | 0.1354 | 0.0300 | +0.1054 [+0.0867, +0.1248] | 0.1101 | 2.1095 | 0.5065 |
| 30m_uniform | pca16_unscaled | native | 0.1532 | 0.0495 | +0.1037 [+0.0858, +0.1228] | 0.1413 | 3.1853 | 0.1565 |
| 30m_uniform | pca16_unscaled | pca16 | 0.1846 | 0.0310 | +0.1536 [+0.1260, +0.1810] | 0.1718 | 2.2721 | 0.1609 |
| 30m_uniform | pca16_standardized | native | 0.1531 | 0.0493 | +0.1038 [+0.0859, +0.1239] | 0.1411 | 3.1296 | 0.1539 |
| 30m_uniform | pca16_standardized | pca16 | 0.1839 | 0.0304 | +0.1535 [+0.1252, +0.1806] | 0.1713 | 2.2643 | 0.1581 |
| 30m_uniform | pca32_standardized | native | 0.1509 | 0.0520 | +0.0988 [+0.0815, +0.1173] | 0.1347 | 3.3263 | 0.2048 |
| 30m_uniform | pca32_standardized | pca16 | 0.1897 | 0.0349 | +0.1548 [+0.1292, +0.1804] | 0.1715 | 2.1969 | 0.2138 |
| all_pair | native | native | 0.1426 | 0.0505 | +0.0921 [+0.0748, +0.1090] | 0.1169 | 2.6090 | 0.4960 |
| all_pair | native | pca16 | 0.1345 | 0.0295 | +0.1049 [+0.0841, +0.1259] | 0.1089 | 2.0381 | 0.5136 |
| all_pair | pca16_unscaled | native | 0.1763 | 0.0477 | +0.1286 [+0.1044, +0.1540] | 0.1612 | 2.4527 | 0.1624 |
| all_pair | pca16_unscaled | pca16 | 0.1849 | 0.0280 | +0.1569 [+0.1285, +0.1852] | 0.1697 | 2.2318 | 0.1644 |
| all_pair | pca16_standardized | native | 0.1769 | 0.0475 | +0.1294 [+0.1054, +0.1546] | 0.1618 | 2.4282 | 0.1595 |
| all_pair | pca16_standardized | pca16 | 0.1849 | 0.0278 | +0.1571 [+0.1292, +0.1849] | 0.1700 | 2.2249 | 0.1614 |
| all_pair | pca32_standardized | native | 0.1843 | 0.0509 | +0.1334 [+0.1114, +0.1559] | 0.1651 | 2.4236 | 0.2152 |
| all_pair | pca32_standardized | pca16 | 0.1961 | 0.0300 | +0.1661 [+0.1391, +0.1927] | 0.1767 | 2.1230 | 0.2200 |

### Task 3 teacher probability variants (native / PCA16-standardized teachers)

| Condition | Teacher | Student | Variant | macro-F1 | FG-F1 | NLL | Brier | normalized entropy | BG mass |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 3m_uniform | native | native | original | 0.0891 | 0.0647 | 4.5626 | 1.0983 | 0.2389 | 0.5290 |
| 3m_uniform | native | native | hard_pseudo_labels | 0.0881 | 0.0632 | 7.4042 | 1.1457 | 0.1526 | 0.5844 |
| 3m_uniform | native | native | source_crossfit_temperature | 0.0875 | 0.0628 | 6.1204 | 1.1417 | 0.1647 | 0.5780 |
| 3m_uniform | native | native | bidirectional_bg_logit_match | 0.0931 | 0.0746 | 4.8612 | 1.1802 | 0.3249 | 0.2951 |
| 3m_uniform | native | pca16 | original | 0.0898 | 0.0638 | 3.0340 | 0.9161 | 0.4247 | 0.4976 |
| 3m_uniform | native | pca16 | hard_pseudo_labels | 0.0951 | 0.0692 | 5.2927 | 0.9485 | 0.3589 | 0.5160 |
| 3m_uniform | native | pca16 | source_crossfit_temperature | 0.0938 | 0.0678 | 4.0466 | 0.9418 | 0.3700 | 0.5151 |
| 3m_uniform | native | pca16 | bidirectional_bg_logit_match | 0.1053 | 0.0841 | 2.9996 | 0.9484 | 0.5505 | 0.2746 |
| 3m_uniform | pca16_standardized | native | original | 0.0946 | 0.0822 | 3.9748 | 1.1224 | 0.4675 | 0.1533 |
| 3m_uniform | pca16_standardized | native | hard_pseudo_labels | 0.0910 | 0.0810 | 8.0285 | 1.3352 | 0.2423 | 0.1849 |
| 3m_uniform | pca16_standardized | native | source_crossfit_temperature | 0.0931 | 0.0799 | 3.5739 | 1.0743 | 0.5496 | 0.1362 |
| 3m_uniform | pca16_standardized | native | bidirectional_bg_logit_match | 0.0738 | 0.0465 | 3.6191 | 1.0215 | 0.2473 | 0.6562 |
| 3m_uniform | pca16_standardized | pca16 | original | 0.1104 | 0.0955 | 2.8395 | 0.9541 | 0.6675 | 0.1442 |
| 3m_uniform | pca16_standardized | pca16 | hard_pseudo_labels | 0.1106 | 0.0984 | 5.1840 | 1.0544 | 0.5011 | 0.1668 |
| 3m_uniform | pca16_standardized | pca16 | source_crossfit_temperature | 0.1106 | 0.0949 | 2.7030 | 0.9333 | 0.7251 | 0.1331 |
| 3m_uniform | pca16_standardized | pca16 | bidirectional_bg_logit_match | 0.0655 | 0.0382 | 2.8921 | 0.9309 | 0.3814 | 0.6196 |
| 10m_uniform | native | native | original | 0.1065 | 0.0823 | 4.4018 | 1.0415 | 0.2877 | 0.4736 |
| 10m_uniform | native | native | hard_pseudo_labels | 0.1107 | 0.0873 | 6.1303 | 1.1232 | 0.1909 | 0.4852 |
| 10m_uniform | native | native | source_crossfit_temperature | 0.1085 | 0.0848 | 5.5946 | 1.1070 | 0.2073 | 0.4859 |
| 10m_uniform | native | native | bidirectional_bg_logit_match | 0.1148 | 0.0973 | 4.7228 | 1.1030 | 0.3936 | 0.2569 |
| 10m_uniform | native | pca16 | original | 0.1180 | 0.0920 | 2.4246 | 0.8215 | 0.4766 | 0.5023 |
| 10m_uniform | native | pca16 | hard_pseudo_labels | 0.1238 | 0.0980 | 2.8362 | 0.8426 | 0.4255 | 0.5187 |
| 10m_uniform | native | pca16 | source_crossfit_temperature | 0.1223 | 0.0964 | 2.6540 | 0.8394 | 0.4317 | 0.5191 |
| 10m_uniform | native | pca16 | bidirectional_bg_logit_match | 0.1540 | 0.1329 | 2.3756 | 0.8366 | 0.6385 | 0.2618 |
| 10m_uniform | pca16_standardized | native | original | 0.1258 | 0.1142 | 3.5901 | 1.0495 | 0.5092 | 0.1535 |
| 10m_uniform | pca16_standardized | native | hard_pseudo_labels | 0.1215 | 0.1113 | 6.8791 | 1.2626 | 0.2627 | 0.1773 |
| 10m_uniform | pca16_standardized | native | source_crossfit_temperature | 0.1254 | 0.1130 | 3.2041 | 1.0032 | 0.5953 | 0.1411 |
| 10m_uniform | pca16_standardized | native | bidirectional_bg_logit_match | 0.0889 | 0.0614 | 3.3172 | 0.9785 | 0.2525 | 0.6658 |
| 10m_uniform | pca16_standardized | pca16 | original | 0.1582 | 0.1445 | 2.4065 | 0.8651 | 0.7103 | 0.1554 |
| 10m_uniform | pca16_standardized | pca16 | hard_pseudo_labels | 0.1593 | 0.1471 | 3.1710 | 0.9176 | 0.5832 | 0.1722 |
| 10m_uniform | pca16_standardized | pca16 | source_crossfit_temperature | 0.1567 | 0.1424 | 2.3436 | 0.8588 | 0.7637 | 0.1436 |
| 10m_uniform | pca16_standardized | pca16 | bidirectional_bg_logit_match | 0.0739 | 0.0459 | 2.5159 | 0.8804 | 0.3702 | 0.6691 |
| 30m_uniform | native | native | original | 0.1244 | 0.0998 | 3.7873 | 0.9622 | 0.3310 | 0.4781 |
| 30m_uniform | native | native | hard_pseudo_labels | 0.1333 | 0.1099 | 5.0497 | 1.0357 | 0.2417 | 0.4787 |
| 30m_uniform | native | native | source_crossfit_temperature | 0.1321 | 0.1085 | 4.6749 | 1.0184 | 0.2582 | 0.4813 |
| 30m_uniform | native | native | bidirectional_bg_logit_match | 0.1412 | 0.1226 | 3.9866 | 1.0033 | 0.4729 | 0.2500 |
| 30m_uniform | native | pca16 | original | 0.1354 | 0.1101 | 2.1095 | 0.7739 | 0.4999 | 0.5065 |
| 30m_uniform | native | pca16 | hard_pseudo_labels | 0.1410 | 0.1160 | 2.2569 | 0.7869 | 0.4572 | 0.5231 |
| 30m_uniform | native | pca16 | source_crossfit_temperature | 0.1402 | 0.1152 | 2.2063 | 0.7847 | 0.4621 | 0.5221 |
| 30m_uniform | native | pca16 | bidirectional_bg_logit_match | 0.1910 | 0.1702 | 2.1031 | 0.7851 | 0.6833 | 0.2606 |
| 30m_uniform | pca16_standardized | native | original | 0.1531 | 0.1411 | 3.1296 | 0.9699 | 0.5776 | 0.1539 |
| 30m_uniform | pca16_standardized | native | hard_pseudo_labels | 0.1509 | 0.1425 | 5.7719 | 1.1532 | 0.3448 | 0.1678 |
| 30m_uniform | pca16_standardized | native | source_crossfit_temperature | 0.1521 | 0.1386 | 2.8020 | 0.9334 | 0.6609 | 0.1428 |
| 30m_uniform | pca16_standardized | native | bidirectional_bg_logit_match | 0.0997 | 0.0721 | 3.1118 | 0.9412 | 0.2634 | 0.6628 |
| 30m_uniform | pca16_standardized | pca16 | original | 0.1839 | 0.1713 | 2.2643 | 0.8355 | 0.7392 | 0.1581 |
| 30m_uniform | pca16_standardized | pca16 | hard_pseudo_labels | 0.1837 | 0.1734 | 2.5462 | 0.8577 | 0.6417 | 0.1747 |
| 30m_uniform | pca16_standardized | pca16 | source_crossfit_temperature | 0.1794 | 0.1655 | 2.2478 | 0.8386 | 0.7860 | 0.1453 |
| 30m_uniform | pca16_standardized | pca16 | bidirectional_bg_logit_match | 0.0768 | 0.0489 | 2.3985 | 0.8603 | 0.3627 | 0.6828 |
| all_pair | native | native | original | 0.1426 | 0.1169 | 2.6090 | 0.8335 | 0.4196 | 0.4960 |
| all_pair | native | native | hard_pseudo_labels | 0.1457 | 0.1204 | 3.2145 | 0.8836 | 0.3458 | 0.5035 |
| all_pair | native | native | source_crossfit_temperature | 0.1458 | 0.1204 | 3.0621 | 0.8724 | 0.3572 | 0.5047 |
| all_pair | native | native | bidirectional_bg_logit_match | 0.1754 | 0.1542 | 2.5548 | 0.8539 | 0.6033 | 0.2518 |
| all_pair | native | pca16 | original | 0.1345 | 0.1089 | 2.0381 | 0.7605 | 0.5120 | 0.5136 |
| all_pair | native | pca16 | hard_pseudo_labels | 0.1405 | 0.1152 | 2.0953 | 0.7666 | 0.4760 | 0.5316 |
| all_pair | native | pca16 | source_crossfit_temperature | 0.1401 | 0.1148 | 2.0877 | 0.7660 | 0.4785 | 0.5307 |
| all_pair | native | pca16 | bidirectional_bg_logit_match | 0.1977 | 0.1764 | 2.0426 | 0.7733 | 0.7048 | 0.2599 |
| all_pair | pca16_standardized | native | original | 0.1769 | 0.1618 | 2.4282 | 0.8669 | 0.6802 | 0.1595 |
| all_pair | pca16_standardized | native | hard_pseudo_labels | 0.1743 | 0.1635 | 3.6462 | 0.9732 | 0.5000 | 0.1722 |
| all_pair | pca16_standardized | native | source_crossfit_temperature | 0.1742 | 0.1578 | 2.3293 | 0.8552 | 0.7450 | 0.1478 |
| all_pair | pca16_standardized | native | bidirectional_bg_logit_match | 0.0962 | 0.0685 | 2.6357 | 0.8879 | 0.3014 | 0.6854 |
| all_pair | pca16_standardized | pca16 | original | 0.1849 | 0.1700 | 2.2249 | 0.8261 | 0.7488 | 0.1614 |
| all_pair | pca16_standardized | pca16 | hard_pseudo_labels | 0.1918 | 0.1802 | 2.3951 | 0.8375 | 0.6636 | 0.1787 |
| all_pair | pca16_standardized | pca16 | source_crossfit_temperature | 0.1782 | 0.1622 | 2.2197 | 0.8319 | 0.7934 | 0.1484 |
| all_pair | pca16_standardized | pca16 | bidirectional_bg_logit_match | 0.0729 | 0.0447 | 2.3661 | 0.8636 | 0.3497 | 0.6973 |

## 3. Participant-paired contrasts, residual teacher advantages and interactions (all_pair primary view)

All values are participant-paired macro-F1 differences with 10,000-draw PCG64 bootstrap 95% CIs; all 4 conditions and all 7 bootstrap metrics are in JSON/CSV.

### Teacher representation contrasts (all_pair)

| Contrast | Diff [95% CI] |
|---|---:|
| teacher_native_minus_pca16_unscaled_all_pair_Snative | -0.0337 [-0.0464, -0.0212] |
| teacher_native_minus_pca16_standardized_all_pair_Snative | -0.0343 [-0.0468, -0.0220] |
| teacher_native_minus_pca32_standardized_all_pair_Snative | -0.0417 [-0.0512, -0.0314] |
| teacher_pca16_unscaled_minus_pca16_standardized_all_pair_Snative | -0.0006 [-0.0014, +0.0003] |
| teacher_pca16_unscaled_minus_pca32_standardized_all_pair_Snative | -0.0080 [-0.0129, -0.0033] |
| teacher_pca16_standardized_minus_pca32_standardized_all_pair_Snative | -0.0075 [-0.0121, -0.0029] |
| teacher_native_minus_pca16_unscaled_all_pair_Spca16 | -0.0504 [-0.0620, -0.0381] |
| teacher_native_minus_pca16_standardized_all_pair_Spca16 | -0.0504 [-0.0621, -0.0378] |
| teacher_native_minus_pca32_standardized_all_pair_Spca16 | -0.0616 [-0.0730, -0.0503] |
| teacher_pca16_unscaled_minus_pca16_standardized_all_pair_Spca16 | -0.0000 [-0.0007, +0.0006] |
| teacher_pca16_unscaled_minus_pca32_standardized_all_pair_Spca16 | -0.0112 [-0.0179, -0.0048] |
| teacher_pca16_standardized_minus_pca32_standardized_all_pair_Spca16 | -0.0112 [-0.0179, -0.0050] |

### Teacher variant effects, variant interactions and teacher×student interactions (all_pair)

| Category | Contrast | Diff [95% CI] |
|---|---|---:|
| teacher_variant | teacher_variant_hard_pseudo_labels_minus_original_all_pair_Tnative_Snative | +0.0031 [+0.0001, +0.0058] |
| teacher_variant | teacher_variant_hard_pseudo_labels_minus_original_all_pair_Tnative_Spca16 | +0.0060 [+0.0041, +0.0082] |
| teacher_variant | teacher_variant_source_crossfit_temperature_minus_original_all_pair_Tnative_Snative | +0.0032 [+0.0004, +0.0055] |
| teacher_variant | teacher_variant_source_crossfit_temperature_minus_original_all_pair_Tnative_Spca16 | +0.0057 [+0.0038, +0.0077] |
| teacher_variant | teacher_variant_bidirectional_bg_logit_match_minus_original_all_pair_Tnative_Snative | +0.0328 [+0.0255, +0.0404] |
| teacher_variant | teacher_variant_bidirectional_bg_logit_match_minus_original_all_pair_Tnative_Spca16 | +0.0633 [+0.0518, +0.0745] |
| teacher_variant | teacher_variant_hard_pseudo_labels_minus_original_all_pair_Tpca16_standardized_Snative | -0.0026 [-0.0064, +0.0014] |
| teacher_variant | teacher_variant_hard_pseudo_labels_minus_original_all_pair_Tpca16_standardized_Spca16 | +0.0069 [+0.0010, +0.0127] |
| teacher_variant | teacher_variant_source_crossfit_temperature_minus_original_all_pair_Tpca16_standardized_Snative | -0.0027 [-0.0057, +0.0004] |
| teacher_variant | teacher_variant_source_crossfit_temperature_minus_original_all_pair_Tpca16_standardized_Spca16 | -0.0067 [-0.0094, -0.0040] |
| teacher_variant | teacher_variant_bidirectional_bg_logit_match_minus_original_all_pair_Tpca16_standardized_Snative | -0.0807 [-0.0988, -0.0637] |
| teacher_variant | teacher_variant_bidirectional_bg_logit_match_minus_original_all_pair_Tpca16_standardized_Spca16 | -0.1120 [-0.1334, -0.0904] |
| variant_teacher_interaction | interaction_variant_hard_pseudo_labels_x_teacher_all_pair_Snative | -0.0057 [-0.0087, -0.0026] |
| variant_teacher_interaction | interaction_variant_hard_pseudo_labels_x_teacher_all_pair_Spca16 | +0.0008 [-0.0043, +0.0060] |
| variant_teacher_interaction | interaction_variant_source_crossfit_temperature_x_teacher_all_pair_Snative | -0.0058 [-0.0105, -0.0006] |
| variant_teacher_interaction | interaction_variant_source_crossfit_temperature_x_teacher_all_pair_Spca16 | -0.0124 [-0.0159, -0.0089] |
| variant_teacher_interaction | interaction_variant_bidirectional_bg_logit_match_x_teacher_all_pair_Snative | -0.1135 [-0.1379, -0.0903] |
| variant_teacher_interaction | interaction_variant_bidirectional_bg_logit_match_x_teacher_all_pair_Spca16 | -0.1753 [-0.2059, -0.1446] |
| variant_student_interaction | interaction_variant_hard_pseudo_labels_x_student_all_pair_Tnative | -0.0030 [-0.0065, +0.0003] |
| variant_student_interaction | interaction_variant_source_crossfit_temperature_x_student_all_pair_Tnative | -0.0025 [-0.0056, +0.0001] |
| variant_student_interaction | interaction_variant_bidirectional_bg_logit_match_x_student_all_pair_Tnative | -0.0305 [-0.0391, -0.0225] |
| variant_student_interaction | interaction_variant_hard_pseudo_labels_x_student_all_pair_Tpca16_standardized | -0.0095 [-0.0159, -0.0031] |
| variant_student_interaction | interaction_variant_source_crossfit_temperature_x_student_all_pair_Tpca16_standardized | +0.0041 [+0.0015, +0.0065] |
| variant_student_interaction | interaction_variant_bidirectional_bg_logit_match_x_student_all_pair_Tpca16_standardized | +0.0313 [+0.0222, +0.0413] |
| teacher_student_interaction | interaction_teacher_native_vs_pca16_standardized_x_student_all_pair | +0.0162 [+0.0060, +0.0257] |
| teacher_student_interaction | interaction_teacher_pca16_unscaled_vs_pca16_standardized_x_student_all_pair | -0.0005 [-0.0014, +0.0002] |
| teacher_student_interaction | interaction_teacher_pca32_standardized_vs_pca16_standardized_x_student_all_pair | -0.0037 [-0.0085, +0.0013] |
| student_representation | student_native_minus_pca16_all_pair_Tnative | +0.0081 [-0.0002, +0.0165] |
| student_representation | student_native_minus_pca16_all_pair_Tpca16_unscaled | -0.0086 [-0.0168, -0.0010] |
| student_representation | student_native_minus_pca16_all_pair_Tpca16_standardized | -0.0080 [-0.0161, -0.0005] |
| student_representation | student_native_minus_pca16_all_pair_Tpca32_standardized | -0.0117 [-0.0199, -0.0043] |
| paired_shuffled | paired_minus_shuffled_all_pair_Tnative_Snative | +0.0921 [+0.0748, +0.1090] |
| paired_shuffled | paired_minus_shuffled_all_pair_Tnative_Spca16 | +0.1049 [+0.0841, +0.1259] |
| paired_shuffled | paired_minus_shuffled_all_pair_Tpca16_unscaled_Snative | +0.1286 [+0.1044, +0.1540] |
| paired_shuffled | paired_minus_shuffled_all_pair_Tpca16_unscaled_Spca16 | +0.1569 [+0.1285, +0.1852] |
| paired_shuffled | paired_minus_shuffled_all_pair_Tpca16_standardized_Snative | +0.1294 [+0.1054, +0.1546] |
| paired_shuffled | paired_minus_shuffled_all_pair_Tpca16_standardized_Spca16 | +0.1571 [+0.1292, +0.1849] |
| paired_shuffled | paired_minus_shuffled_all_pair_Tpca32_standardized_Snative | +0.1334 [+0.1114, +0.1559] |
| paired_shuffled | paired_minus_shuffled_all_pair_Tpca32_standardized_Spca16 | +0.1661 [+0.1391, +0.1927] |

### Residual teacher advantage: privileged teacher eval-video minus paired student eval-IMU (all_pair)

| Contrast | Diff [95% CI] |
|---|---:|
| residual_teacher_advantage_all_pair_Tnative_original_Snative | +0.1714 [+0.1319, +0.2093] |
| residual_teacher_advantage_all_pair_Tnative_original_Spca16 | +0.1795 [+0.1368, +0.2205] |
| residual_teacher_advantage_all_pair_Tpca16_unscaled_original_Snative | +0.1248 [+0.0798, +0.1730] |
| residual_teacher_advantage_all_pair_Tpca16_unscaled_original_Spca16 | +0.1162 [+0.0703, +0.1619] |
| residual_teacher_advantage_all_pair_Tpca16_standardized_original_Snative | +0.1273 [+0.0819, +0.1738] |
| residual_teacher_advantage_all_pair_Tpca16_standardized_original_Spca16 | +0.1193 [+0.0732, +0.1667] |
| residual_teacher_advantage_all_pair_Tpca32_standardized_original_Snative | +0.1315 [+0.0863, +0.1768] |
| residual_teacher_advantage_all_pair_Tpca32_standardized_original_Spca16 | +0.1198 [+0.0696, +0.1699] |
| residual_teacher_advantage_all_pair_Tnative_hard_pseudo_labels_Snative | +0.1683 [+0.1286, +0.2060] |
| residual_teacher_advantage_all_pair_Tnative_hard_pseudo_labels_Spca16 | +0.1735 [+0.1309, +0.2152] |
| residual_teacher_advantage_all_pair_Tnative_source_crossfit_temperature_Snative | +0.1682 [+0.1272, +0.2076] |
| residual_teacher_advantage_all_pair_Tnative_source_crossfit_temperature_Spca16 | +0.1739 [+0.1326, +0.2152] |
| residual_teacher_advantage_all_pair_Tnative_bidirectional_bg_logit_match_Snative | +0.1563 [+0.1201, +0.1932] |
| residual_teacher_advantage_all_pair_Tnative_bidirectional_bg_logit_match_Spca16 | +0.1340 [+0.0928, +0.1772] |
| residual_teacher_advantage_all_pair_Tpca16_standardized_hard_pseudo_labels_Snative | +0.1299 [+0.0840, +0.1749] |
| residual_teacher_advantage_all_pair_Tpca16_standardized_hard_pseudo_labels_Spca16 | +0.1124 [+0.0655, +0.1602] |
| residual_teacher_advantage_all_pair_Tpca16_standardized_source_crossfit_temperature_Snative | +0.1300 [+0.0854, +0.1757] |
| residual_teacher_advantage_all_pair_Tpca16_standardized_source_crossfit_temperature_Spca16 | +0.1260 [+0.0816, +0.1717] |
| residual_teacher_advantage_all_pair_Tpca16_standardized_bidirectional_bg_logit_match_Snative | +0.0887 [+0.0592, +0.1181] |
| residual_teacher_advantage_all_pair_Tpca16_standardized_bidirectional_bg_logit_match_Spca16 | +0.1120 [+0.0839, +0.1406] |

## 4. Conditioning, parity, computation, limitations and verification

- **Solver / strict convergence:** 2448/2448 new soft-distillation fits converged with `grad_inf<=1e-8`; max final grad-inf `9.844e-09`; silent iteration-limit acceptance `False`; objective/gradient self-checks all passed `True` (max central-FD diff `1.703e-08`).
- **Reuse parity:** 1632 reused PB-R1B-R cells checked; predictions exact `True`, metrics close `True`, max metric difference `0.000e+00`. Total new fits `2448`, new cells `2448`, reused cells `1632`; rotation worker CPU sum `14343.0` s.
- **Failure patterns / limitations:** development-cohort processed WEAR features `sbj_1..17` only; processed I3D upstream receptive-field/flow/normalization remains UNVERIFIED; exploratory diagnostics without confirmatory gates; low absolute macro-F1 and background/foreground tradeoffs remain explicit. Teacher logistic training inherits loose sklearn `tol=1e-4` (raw equilibrium gradient not 1e-8), whereas every new soft-distillation student fit meets strict `grad_inf<=1e-8`. Student bootstrap treats 17 participant means as paired units despite repeated rotations/seeds and overlapping modality pools; CIs are descriptive. Teacher eval-video metrics are privileged references, not label-free transfer; anchor/eval target labels were never used for teacher fitting, scaling, calibration or variant construction.
- **Independent verification:** standalone no-production-import `acmmm/paper_b/pbr1c/pbr1c_verify.py` stage receipts are hash-linked in the final receipt; discrete checks exact, float64 `atol=1e-8`, `rtol=1e-6`, all 2,448 new fits independently KKT-checked, representative independent reference solver replay, aggregate/CSV/bootstrap consistency, privacy and resource caps. Historical PB-R1B-R outputs verified byte-identical; no target-label tuning or retrospective gates.
- **Preserved attempts counted in accounting:** teacher attempt1 job `15550865` (17 tasks, 7 failures, partial outputs discarded) and teacher attempt2 job `15550931` (17 tasks, 2 failures, partial outputs discarded); logs/attempt dirs preserved under private PB-R1C root and public protocol history.

**STOP after PB-R1C** — no PB-R2/follow-on/new data/redesign/gate changes without explicit new authorization.
