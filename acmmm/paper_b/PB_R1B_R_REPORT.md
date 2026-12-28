# PB-R1B-R — Convergence Correction and 2×2 Teacher × Student Transfer Saturation Diagnostics

**Status:** `PB_R1B_R_COMPLETE_VERIFIED` — convergence-denominator erratum, unchanged-objective strictly converged solver, and exploratory 2×2 video-teacher × IMU-student diagnostics. No new methods, no target-label tuning, no retrospective gate changes; historical PB-R1A/PB-R1B outputs preserved unchanged.

- **Protocol:** `acmmm/paper_b/pbr1br/CMJ_PBR1BR_PROTOCOL_FROZEN.json` SHA-256 `35beab7f83f005fbd42b8a2d3ddff141c9e3f23bb1e82283983e85ce694efc2e`; freeze commit `fe9002757144824d98b988c11149f360d7eab828`; base HEAD `756beee13f1e090d32aaeec395263ee61e5cb789`.
- **Inherited provenance:** PB-R1A protocol `97adb0d547cc42cdc06979514bb841ca5f5f11445155e3e4ea0c6f4124b91dbb`; PB-R1B protocol `c414fe5ba0ae66f6ec92592e0d8f34e210cc114748b480f9c62a0ba973c71a13`; historical PB-R1B outputs byte-preserved.
- **Protocol history/failure preservation:** protocol v1 SHA `30e2c4cf...` preserved at `CMJ_PBR1BR_PROTOCOL_V1_PRESERVED.json`; scoring attempt1 job `15549433`/array `15549513` failed before writing any rotation output (v1 Newton-CG without bias-gauge/block preconditioner stalled at grad_inf `2.16e-8`; no tolerance relaxation, 0 scoring outputs preserved); protocol v2 frozen at commit `fe90027` with the same objective/regularization/grid/tolerances and gauge-fixed block-preconditioned Newton solver; task1 corrected audit/erratum were produced under v1 and are preserved/hash-linked.
- **Scope:** development cohort `sbj_1..17`, CPU-only Slurm; no `sbj_0`/sealed/downloads/installations/GPU/new datasets/methods. Tolerances `atol=1e-8`, `rtol=1e-6`, discrete exact.

## 1. Task 1 erratum: corrected (rotation, fit_id) convergence reconstruction

- **Root cause:** soft_meta[rep]['_seen'] deduplicated fit_id across all rotations within a representation; PB-R1A/PB-R1B reuse identical fit_ids across rotations, so only rotation0's 13 fits/rep were counted and all convergence summaries were rotation0-only.
- **Corrected existing PB-R1A soft fits per representation:** 221 (17 rotations × 13 fits) not 13; corrected native hit-maxiter `221/221`, success `0/221`, grad-inf max `2.520e+01`; PCA16 hit-maxiter `14/221`, success `207/221`, nit range `23–400`, grad-inf max `1.505e-02`.
- **New-fit denominator reconciliation (all (rotation, fit_id), total 3,434):** category totals are listed in the table below; all reconcile to the 3,434 new PB-R1B fits.

| New-fit category | n fits | n soft-solver fits | n success true | n hit maxiter400 | max grad |
|---|---:|---:|---:|---:|---:|
| learning_paired_new | 714 | 714 | 329 | 385 | 2.519e+00 |
| learning_shuffled_new | 2040 | 2040 | 865 | 1175 | 3.473e+00 |
| selection_matched_new | 68 | 68 | 0 | 0 | None |
| selection_soft_new | 68 | 68 | 64 | 4 | 8.939e-03 |
| sensitivity_new | 544 | 544 | 468 | 76 | 5.465e-02 |

- **Report new-fit denominator scope (native):** reported `422/425` verified as `422/425` for paired learning soft_distill + sensitivity new fits only; learning paired soft_distill (T=1) + sensitivity new fits for this representation; excludes new shuffled controls, selection soft/matched references, other PCA dimensions.
- **Report new-fit denominator scope (pca16):** reported `28/425` verified as `28/425` for paired learning soft_distill + sensitivity new fits only; learning paired soft_distill (T=1) + sensitivity new fits for this representation; excludes new shuffled controls, selection soft/matched references, other PCA dimensions.
- **Builder new-fit groups:** 82 groups sum to 3434 fits and all match `CMJ_PBR1B_NEW_FIT_CONVERGENCE.json` = `True`. Downstream scored metrics/contrasts unchanged; historical PB-R1B report/audit preserved with erratum pointer.

## 2. Unchanged-objective converged solver and optimization-effect isolation

- **Objective unchanged:** `0.5*||W||_F^2 + C*sum_rows CE(P, softmax(XW+b))`, C=1.0, deterministic init W=0, b=log prior. Solver: L-BFGS-B stage (maxiter 800, ftol 0) + preconditioned Newton-CG polish; strict acceptance `grad_inf_norm <= 1e-8`; no silent iteration-limit acceptance.
- **Convergence:** 1632/1632 new fits converged; max final grad-inf `9.778e-09`; objective-gap/finite-difference self-checks passed on all 17 rotations (max FD grad diff `1.703e-08`, max directional diff `2.912e-09`). L-BFGS nit mean `218.68`, max `300`; Newton-CG polish iterations mean `2.74`, max `10`; solver CPU total `6182.8` s.
- **Optimization effects (converged minus old iteration-limited diagonal, macro-F1 diff [95% CI]):**

| Contrast | Diff [95% CI] |
|---|---:|
| optimization_converged_minus_old_3m_uniform_repnative | +0.0001 [-0.0003, +0.0004] |
| optimization_converged_minus_old_shuffled_3m_uniform_repnative | +0.0000 [-0.0000, +0.0001] |
| optimization_converged_minus_old_3m_uniform_reppca16 | +0.0000 [+0.0000, +0.0000] |
| optimization_converged_minus_old_shuffled_3m_uniform_reppca16 | +0.0000 [+0.0000, +0.0000] |
| optimization_converged_minus_old_10m_uniform_repnative | +0.0004 [+0.0001, +0.0006] |
| optimization_converged_minus_old_shuffled_10m_uniform_repnative | +0.0000 [-0.0000, +0.0000] |
| optimization_converged_minus_old_10m_uniform_reppca16 | +0.0000 [+0.0000, +0.0000] |
| optimization_converged_minus_old_shuffled_10m_uniform_reppca16 | -0.0000 [-0.0000, +0.0000] |
| optimization_converged_minus_old_30m_uniform_repnative | +0.0001 [-0.0002, +0.0005] |
| optimization_converged_minus_old_shuffled_30m_uniform_repnative | +0.0001 [-0.0000, +0.0001] |
| optimization_converged_minus_old_30m_uniform_reppca16 | +0.0000 [+0.0000, +0.0000] |
| optimization_converged_minus_old_shuffled_30m_uniform_reppca16 | +0.0000 [+0.0000, +0.0000] |
| optimization_converged_minus_old_all_pair_repnative | -0.0004 [-0.0008, +0.0000] |
| optimization_converged_minus_old_shuffled_all_pair_repnative | -0.0001 [-0.0003, +0.0000] |
| optimization_converged_minus_old_all_pair_reppca16 | -0.0000 [-0.0000, +0.0000] |
| optimization_converged_minus_old_shuffled_all_pair_reppca16 | -0.0000 [-0.0000, +0.0000] |

## 3. 2×2 video teacher × IMU student matrix (T=1, paired macro-F1; matched shuffled / matched supervised IMU)

| Condition | Teacher | Student | Paired macro-F1 | Paired FG-F1 | Shuffled macro-F1 | Matched sup IMU macro-F1 | Soft−matched gap |
|---|---|---|---:|---:|---:|---:|---:|
| 3m_uniform | native | native | 0.0891 | 0.0647 | 0.0477 | 0.1311 | -0.0419 |
| 3m_uniform | native | pca16 | 0.0898 | 0.0638 | 0.0428 | 0.1364 | -0.0466 |
| 3m_uniform | pca16 | native | 0.0946 | 0.0822 | 0.0401 | 0.1311 | -0.0365 |
| 3m_uniform | pca16 | pca16 | 0.1104 | 0.0955 | 0.0387 | 0.1364 | -0.0260 |
| 10m_uniform | native | native | 0.1065 | 0.0823 | 0.0533 | 0.2533 | -0.1468 |
| 10m_uniform | native | pca16 | 0.1180 | 0.0920 | 0.0358 | 0.2692 | -0.1511 |
| 10m_uniform | pca16 | native | 0.1258 | 0.1142 | 0.0478 | 0.2533 | -0.1275 |
| 10m_uniform | pca16 | pca16 | 0.1582 | 0.1445 | 0.0365 | 0.2692 | -0.1110 |
| 30m_uniform | native | native | 0.1244 | 0.0998 | 0.0543 | 0.3235 | -0.1991 |
| 30m_uniform | native | pca16 | 0.1354 | 0.1101 | 0.0300 | 0.3666 | -0.2312 |
| 30m_uniform | pca16 | native | 0.1531 | 0.1411 | 0.0493 | 0.3235 | -0.1703 |
| 30m_uniform | pca16 | pca16 | 0.1839 | 0.1713 | 0.0304 | 0.3666 | -0.1827 |
| all_pair | native | native | 0.1426 | 0.1169 | 0.0505 | 0.3567 | -0.2141 |
| all_pair | native | pca16 | 0.1345 | 0.1089 | 0.0295 | 0.3935 | -0.2590 |
| all_pair | pca16 | native | 0.1769 | 0.1618 | 0.0475 | 0.3567 | -0.1798 |
| all_pair | pca16 | pca16 | 0.1849 | 0.1700 | 0.0278 | 0.3935 | -0.2086 |

### Teacher quality / background / student prediction diagnostics

| Teacher repr | Eval-video macro-F1 | Eval-video FG-F1 | Teacher target mean soft bg (all_pair) | Teacher target bg>0.9 fraction |
|---|---:|---:|---:|---:|
| native | 0.3140 | 0.2947 | 0.5216 | 0.4002 |
| pca16 | 0.3042 | 0.2976 | 0.1633 | 0.0064 |

| Condition | Teacher | Student | Pred background frac (mean) | True background frac | Pred FG classes present | Soft student bg prob |
|---|---|---|---:|---:|---:|---:|
| 3m_uniform | native | native | 0.5926 | 0.4002 | 13.82 | 0.5290 |
| 3m_uniform | native | pca16 | 0.6837 | 0.4002 | 10.99 | 0.4976 |
| 3m_uniform | pca16 | native | 0.1995 | 0.4002 | 15.62 | 0.1533 |
| 3m_uniform | pca16 | pca16 | 0.2578 | 0.4002 | 13.56 | 0.1442 |
| 10m_uniform | native | native | 0.5714 | 0.4002 | 17.06 | 0.4736 |
| 10m_uniform | native | pca16 | 0.7661 | 0.4002 | 11.94 | 0.5023 |
| 10m_uniform | pca16 | native | 0.2162 | 0.4002 | 17.26 | 0.1535 |
| 10m_uniform | pca16 | pca16 | 0.3111 | 0.4002 | 14.69 | 0.1554 |
| 30m_uniform | native | native | 0.6181 | 0.4002 | 17.75 | 0.4781 |
| 30m_uniform | native | pca16 | 0.8072 | 0.4002 | 10.47 | 0.5065 |
| 30m_uniform | pca16 | native | 0.2430 | 0.4002 | 17.63 | 0.1539 |
| 30m_uniform | pca16 | pca16 | 0.3248 | 0.4002 | 13.62 | 0.1581 |
| all_pair | native | native | 0.7102 | 0.4002 | 17.60 | 0.4960 |
| all_pair | native | pca16 | 0.8330 | 0.4002 | 8.75 | 0.5136 |
| all_pair | pca16 | native | 0.3139 | 0.4002 | 17.47 | 0.1595 |
| all_pair | pca16 | pca16 | 0.3535 | 0.4002 | 12.69 | 0.1614 |

## 4. Participant-paired effects, interaction, budget gains and supervised gaps

All values are participant-paired macro-F1 differences with 10,000-draw 95% CIs; full foreground/balanced metrics and all 85 contrasts are in JSON/CSV.

| Category | Contrast | Diff [95% CI] |
|---|---|---:|
| teacher_effect | teacher_native_minus_pca16_3m_uniform_Snative | -0.0054 [-0.0149, +0.0045] |
| teacher_effect | teacher_native_minus_pca16_3m_uniform_Spca16 | -0.0206 [-0.0309, -0.0105] |
| teacher_effect | teacher_native_minus_pca16_10m_uniform_Snative | -0.0193 [-0.0260, -0.0126] |
| teacher_effect | teacher_native_minus_pca16_10m_uniform_Spca16 | -0.0402 [-0.0551, -0.0258] |
| teacher_effect | teacher_native_minus_pca16_30m_uniform_Snative | -0.0287 [-0.0381, -0.0200] |
| teacher_effect | teacher_native_minus_pca16_30m_uniform_Spca16 | -0.0486 [-0.0638, -0.0325] |
| teacher_effect | teacher_native_minus_pca16_all_pair_Snative | -0.0343 [-0.0465, -0.0223] |
| teacher_effect | teacher_native_minus_pca16_all_pair_Spca16 | -0.0504 [-0.0620, -0.0382] |
| student_effect | student_native_minus_pca16_3m_uniform_Tnative | -0.0007 [-0.0065, +0.0047] |
| student_effect | student_native_minus_pca16_3m_uniform_Tpca16 | -0.0158 [-0.0233, -0.0083] |
| student_effect | student_native_minus_pca16_10m_uniform_Tnative | -0.0115 [-0.0207, -0.0031] |
| student_effect | student_native_minus_pca16_10m_uniform_Tpca16 | -0.0324 [-0.0436, -0.0206] |
| student_effect | student_native_minus_pca16_30m_uniform_Tnative | -0.0110 [-0.0212, -0.0011] |
| student_effect | student_native_minus_pca16_30m_uniform_Tpca16 | -0.0308 [-0.0443, -0.0173] |
| student_effect | student_native_minus_pca16_all_pair_Tnative | +0.0081 [-0.0001, +0.0166] |
| student_effect | student_native_minus_pca16_all_pair_Tpca16 | -0.0080 [-0.0161, -0.0008] |
| interaction | interaction_teacher_x_student_3m_uniform | +0.0152 [+0.0085, +0.0218] |
| interaction | interaction_teacher_x_student_10m_uniform | +0.0209 [+0.0101, +0.0316] |
| interaction | interaction_teacher_x_student_30m_uniform | +0.0198 [+0.0061, +0.0335] |
| interaction | interaction_teacher_x_student_all_pair | +0.0162 [+0.0058, +0.0259] |
| budget_gain | budget_gain_10m_uniform_minus_3m_uniform_Tnative_Snative | +0.0173 [+0.0120, +0.0229] |
| budget_gain | budget_gain_30m_uniform_minus_10m_uniform_Tnative_Snative | +0.0179 [+0.0087, +0.0268] |
| budget_gain | budget_gain_all_pair_minus_30m_uniform_Tnative_Snative | +0.0182 [+0.0104, +0.0264] |
| budget_gain | budget_gain_all_pair_minus_3m_uniform_Tnative_Snative | +0.0535 [+0.0375, +0.0698] |
| budget_gain | budget_gain_10m_uniform_minus_3m_uniform_Tnative_Spca16 | +0.0282 [+0.0202, +0.0366] |
| budget_gain | budget_gain_30m_uniform_minus_10m_uniform_Tnative_Spca16 | +0.0174 [+0.0064, +0.0288] |
| budget_gain | budget_gain_all_pair_minus_30m_uniform_Tnative_Spca16 | -0.0009 [-0.0095, +0.0080] |
| budget_gain | budget_gain_all_pair_minus_3m_uniform_Tnative_Spca16 | +0.0446 [+0.0263, +0.0613] |
| budget_gain | budget_gain_10m_uniform_minus_3m_uniform_Tpca16_Snative | +0.0312 [+0.0232, +0.0403] |
| budget_gain | budget_gain_30m_uniform_minus_10m_uniform_Tpca16_Snative | +0.0273 [+0.0191, +0.0357] |
| budget_gain | budget_gain_all_pair_minus_30m_uniform_Tpca16_Snative | +0.0237 [+0.0149, +0.0322] |
| budget_gain | budget_gain_all_pair_minus_3m_uniform_Tpca16_Snative | +0.0823 [+0.0631, +0.1021] |
| budget_gain | budget_gain_10m_uniform_minus_3m_uniform_Tpca16_Spca16 | +0.0478 [+0.0353, +0.0591] |
| budget_gain | budget_gain_30m_uniform_minus_10m_uniform_Tpca16_Spca16 | +0.0257 [+0.0121, +0.0392] |
| budget_gain | budget_gain_all_pair_minus_30m_uniform_Tpca16_Spca16 | +0.0010 [-0.0059, +0.0076] |
| budget_gain | budget_gain_all_pair_minus_3m_uniform_Tpca16_Spca16 | +0.0745 [+0.0536, +0.0952] |
| supervised_gap | soft_minus_matched_supervised_imu_3m_uniform_Tnative_Snative | -0.0419 [-0.0532, -0.0308] |
| supervised_gap | soft_minus_matched_supervised_imu_3m_uniform_Tpca16_Snative | -0.0365 [-0.0468, -0.0265] |
| supervised_gap | soft_minus_matched_supervised_imu_3m_uniform_Tnative_Spca16 | -0.0466 [-0.0590, -0.0346] |
| supervised_gap | soft_minus_matched_supervised_imu_3m_uniform_Tpca16_Spca16 | -0.0260 [-0.0378, -0.0157] |
| supervised_gap | soft_minus_matched_supervised_imu_10m_uniform_Tnative_Snative | -0.1468 [-0.1725, -0.1212] |
| supervised_gap | soft_minus_matched_supervised_imu_10m_uniform_Tpca16_Snative | -0.1275 [-0.1489, -0.1051] |
| supervised_gap | soft_minus_matched_supervised_imu_10m_uniform_Tnative_Spca16 | -0.1511 [-0.1806, -0.1207] |
| supervised_gap | soft_minus_matched_supervised_imu_10m_uniform_Tpca16_Spca16 | -0.1110 [-0.1305, -0.0915] |
| supervised_gap | soft_minus_matched_supervised_imu_30m_uniform_Tnative_Snative | -0.1991 [-0.2294, -0.1673] |
| supervised_gap | soft_minus_matched_supervised_imu_30m_uniform_Tpca16_Snative | -0.1703 [-0.1965, -0.1416] |
| supervised_gap | soft_minus_matched_supervised_imu_30m_uniform_Tnative_Spca16 | -0.2312 [-0.2680, -0.1923] |
| supervised_gap | soft_minus_matched_supervised_imu_30m_uniform_Tpca16_Spca16 | -0.1827 [-0.2111, -0.1522] |
| supervised_gap | soft_minus_matched_supervised_imu_all_pair_Tnative_Snative | -0.2141 [-0.2441, -0.1808] |
| supervised_gap | soft_minus_matched_supervised_imu_all_pair_Tpca16_Snative | -0.1798 [-0.2084, -0.1496] |
| supervised_gap | soft_minus_matched_supervised_imu_all_pair_Tnative_Spca16 | -0.2590 [-0.2974, -0.2166] |
| supervised_gap | soft_minus_matched_supervised_imu_all_pair_Tpca16_Spca16 | -0.2086 [-0.2431, -0.1725] |

- **Paired vs shuffled (all 16 cells):** paired_minus_shuffled_3m_uniform_Tnative_Snative=+0.0415 [+0.0312, +0.0528]; paired_minus_shuffled_3m_uniform_Tnative_Spca16=+0.0470 [+0.0374, +0.0593]; paired_minus_shuffled_3m_uniform_Tpca16_Snative=+0.0544 [+0.0458, +0.0633]; paired_minus_shuffled_3m_uniform_Tpca16_Spca16=+0.0717 [+0.0595, +0.0845]; paired_minus_shuffled_10m_uniform_Tnative_Snative=+0.0531 [+0.0427, +0.0644]; paired_minus_shuffled_10m_uniform_Tnative_Spca16=+0.0823 [+0.0693, +0.0974]; paired_minus_shuffled_10m_uniform_Tpca16_Snative=+0.0780 [+0.0650, +0.0918]; paired_minus_shuffled_10m_uniform_Tpca16_Spca16=+0.1217 [+0.1009, +0.1416]; paired_minus_shuffled_30m_uniform_Tnative_Snative=+0.0701 [+0.0574, +0.0829]; paired_minus_shuffled_30m_uniform_Tnative_Spca16=+0.1054 [+0.0862, +0.1244]; paired_minus_shuffled_30m_uniform_Tpca16_Snative=+0.1038 [+0.0861, +0.1237]; paired_minus_shuffled_30m_uniform_Tpca16_Spca16=+0.1535 [+0.1262, +0.1805]; paired_minus_shuffled_all_pair_Tnative_Snative=+0.0921 [+0.0749, +0.1088]; paired_minus_shuffled_all_pair_Tnative_Spca16=+0.1049 [+0.0836, +0.1260]; paired_minus_shuffled_all_pair_Tpca16_Snative=+0.1294 [+0.1049, +0.1540]; paired_minus_shuffled_all_pair_Tpca16_Spca16=+0.1571 [+0.1289, +0.1850]

## 5. Failure patterns, conditioning, compute and verification

- **Per-class errors:** full per-class precision/recall/F1/support for every primary cell is in `CMJ_PBR1BR_COMPARISON_TABLE.csv` / JSON; diagnostic background fractions and foreground-class coverage are above. No gate changed; low absolute scores and background/foreground tradeoffs remain explicit failure patterns.
- **Representation conditioning (inherited PB-R1B audit, unaffected by dedup bug):** IMU anchor all-pair Gram condition median native `7.19e+05` vs PCA16 `4.89e+00`; video pool native median `2.16e+05` vs PCA16 `1.00e+00`.
- **Reuse parity evidence:** old diagonal cells `816` and supervised cells `238` checked across rotations; all predictions exact=`True`, metrics close=`True`, max metric diff `0.000e+00`.
- **Compute:** new scoring worker CPU `6443.8` s; new fits `1632`, new cells `1632`; full Slurm/local accounting and job manifest under `acmmm/paper_b/pbr1br/`.
- **Independent verification:** standalone no-production-import receipts task1–4 are under `acmmm/paper_b/pbr1br/` (all `atol=1e-8`, `rtol=1e-6`, discrete exact, solver acceptance `grad_inf<=1e-8`). Historical PB-R1B outputs verified byte-identical against frozen protocol hashes. No target labels used for selection/tuning; no retrospective gates. Preserved failures/attempts are listed in job ledger/accounting.

**STOP after PB-R1B-R** — no PB-R2/follow-on/new data/redesign/gate changes without explicit new authorization.
