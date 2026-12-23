# ACM MM 2027 Paper A — A2-S5 Formal Multi-Dataset Real-World Validation: Scientific Report

**Starting HEAD:** `cb7bf98c01a6d8a2b02c934d11893f6f90b7a122` (branch `codex/acmmm-audit`). **Frozen config paper_a_a2s5_frozen_experiment_config_v7 SHA-256:** `ffaccd57571fcbf1419626ffb23b5d685ba96da9c12d9d6f9c6177beba654100`; **freeze receipt SHA-256:** `bf73c29bb10d1356911d6a25771710ee704b0217b3d4d65f1f6c39a5ae15cc35`. **Scope:** three independent public real datasets and four dataset-modality tasks; development-only nested grouped evaluation; official test/new reserve roles left sealed and unscored. No external data beyond authorized CMU-MOSI, Enrico and UCI HAR; no package installs, sealed test scoring, backbone retraining, CoMM pretraining, LSMI, A2-S2 selector revival, historical protocol modification, or A2-S6.

## 1. Executive summary

- **Primary directional disagreement (L_B > 0 and U_B < 0 simultaneously, Bonferroni family M=32):** SUPPORTED_IN_MULTIPLE_DATASET_TASKS (2/4 dataset-tasks had at least one supported primary cell). Per-task supported-cell counts: mosi_lv=0/4, mosi_la=0/4, enrico_sw=3/4, har_ag=2/4.

- **Core estimands:** `L_B = NLL(interaction-removed B) - NLL(B)` (positive = fitted reliance); `U_B = NLL(retrained A) - NLL(B)` (negative = B improves over retrained additive A). Inference uses paired independent development groups (source videos for MOSI, app/visual components for Enrico, participants for HAR), never treating folds/seeds or overlapping windows as independent.

- **Separate shrinkage:** C is compared with A, B, D and CV-selected F on identical held-out observations with failed positive/negative results retained. C model NLL contrasts: A: C adv 1/16, disadv 0/16, B: C adv 9/16, disadv 0/16, D: C adv 0/16, disadv 0/16, F: C adv 1/16, disadv 0/16.

- **Readiness:** retrospective/exploratory real-data development evidence, not sealed-test confirmation; see Section 8 for explicit classifications, negative results and threats to validity.

## 2. Task 1 — Acquisition, provenance, dataset qualification and protected roles

| Dataset / task | Modalities (feature dims) | Development rows | Independent groups | Classes | Sealed test/reserve | Qualification notes |
|---|---|---|---|---|---|---|
| CMU-MOSI L+V | GloVe-300 language + FACET 4.2-35 vision | 1497 segments | 61 source videos | 2 (sentiment >0 vs ≤0) | Official test 686 segments / 31 videos — unscored | Official MultiBench/CMU-SDK data; hdf5 segment mapping suffix−1 verified labels; dropped 1 train+15 valid missing raw hdf5 segments; no source-video overlap across train/valid/test; speaker IDs unavailable in processed data |
| CMU-MOSI L+A | GloVe-300 language + COVAREP-74 audio | 1497 segments | 61 source videos | 2 (sentiment >0 vs ≤0) | Same official test — unscored | Same source/feature/ID audit; nonfinite raw entries retained as missing for fold-training-only median imputation |
| Enrico screenshot+wireframe | ResNet-18 ImageNet1K_V1 pooled 512 + 512 | 1174 screens | 950 app/visual components | 20 topics | New app/visual-disjoint reserve 237 screens / 191 groups — features not extracted, unscored | 49 official screenshot/wireframe issue screens excluded (16 high severity, including 2 corrupt empty wireframes); exact/near-duplicate audit (0 screenshot exact dups, 1 wireframe exact duplicate, 79 dHash≤6 pairs / 10 dHash≤2 pairs) used to merge groups; MIT repo license; pilot archive unavailable → exposure uncertainty documented |
| UCI HAR accelerometer+gyroscope | Raw-signal block features 144 + 72 | 7352 windows | 21 participants | 6 activities | Official test 2947 windows / 9 participants — unscored | Did not use 561 mixed descriptors; separate accelerometer/gyroscope features from 128-sample raw inertial windows; participant-disjoint official train/test; overlapping windows kept within participant |

- **Source integrity:** all six downloaded artifacts matched recorded SHA-256/size; official repo commits pinned (Enrico `2292f72e...`, MultiBench `49f9be22...`, CMU-MultimodalSDK `4f2eadcd...`); conservative transfer accounting `556,622,458` bytes (<2 GB cap).

- **PNG/ResNet feature provenance:** existing verified official torchvision ResNet-18 ImageNet1K_V1 checkpoint (SHA `f37072fd...`, 46,830,571 bytes) reused read-only; official torchvision transforms and pre-classifier 512-d pooled features; 1174 development screens ×2 views; reserve screens excluded.

- **Task 1 independently checked:** public qualification receipt lists 14/14 checks; raw source hashes, feature-array hashes, reserve isolation and dimensional support are rechecked by the independent verifier.

## 3. Task 2 — Frozen full design, amendments, split integrity and runtime projection

- **Pre-score amendments (all before outcome analysis, superseded receipts preserved externally):** v2 fixed a missing 25% split manifest detected by dry-run before real fits; v3 added deterministic numerical fallbacks for real-data convergence failures on the identical objective; v4 corrected UCI HAR autocorrelation instability (bounded normalized correlation) and selected the prioritized REDUCED design `{8,32}` × `{50,100}%` after actual runtime profiling showed FULL would not fit with verification reserve; v5 standardized each training-fit PCA score to unit training variance before interaction construction to remove multiclass numerical ill-conditioning; v6 mapped the identical per-feature L2 multiclass objective to deterministic sklearn L-BFGS with exact penalty rescaling plus bounded Newton-CG residual polish (and retained scaled fallback); v7 added an exact row-space SVD reduction for p>n multiclass fits on the identical objective. No objective/model/grid/estimand/threshold/cap changes were made; failed logs and superseded partial outputs were never used in final inference.

- **Frozen design (v7 pre-analysis solver/preprocessing amendment):** `REDUCED` — tasks `mosi_lv, mosi_la, enrico_sw, har_ag`; dimensions `d={8, 32}`; nested training budgets `{50, 100}%` of eligible outer-training groups; five prespecified fold seeds `[42, 1042, 2042, 3042, 4042]`; 5 outer group-disjoint folds evaluated exactly once per development group; 3 inner group-disjoint folds for training-only selection; all seven primary models `{'U2', 'U1', 'A', 'D', 'C', 'F', 'B'}`; matched-search-budget sensitivity at budget 100% (36-grid A_matched/B_matched/F_matched); feature-block normalization sensitivity at budget 100% (training-only block z-score before PCA). The original FULL v2/v3 configs, superseded partial outputs and failed solver logs are preserved externally; no scientific outcome was analyzed before the documented pre-analysis amendments (budget-split fix, numerical solver robustness, shared-feature autocorrelation correction, runtime/resource-driven reduction to the prioritized design, and PCA-score standardization plus exact-objective multiclass solver reparameterization). Completed v5 jobs were preserved because preprocessing, objective, estimands and grids were unchanged.

- **Runtime projection/reassessment:** synthetic smoke projected FULL `7.214` CPU-hours vs REDUCED `4.538` hours; real-data multiclass fit timings were much larger (preserved partial jobs ~4.69 CPU-hours and solver-conditioning slowdowns), so the prioritized REDUCED design was frozen before outcome analysis. Actual usage is in Section 7.

- **Method fidelity to A2-S4:** same summed-NLL plus 0.5·λ||coef||² objectives, unpenalized intercepts, expanded 8-point λ grid, C 72-candidate grid (56 off-diagonal separate fits + 8 equal-penalty shared-B diagonal + 8 infinite-additive fallback), D 64 finite candidates, F reuses selected A/B, group-balanced validation NLL, cold deterministic fits. Preprocessing (median imputation, optional z-score, modality-wise full-SVD PCA) is fit only inside each training role; outer evaluation rows never enter preprocessing, PCA, imputation or selection.

- **No sealed leakage:** Enrico reserve absent from feature cache; MOSI/HAR official test rows/features never enter development arrays or splits; split manifest and all feature pins match the frozen config.

## 4. Task 3 — Primary reliance–utility results (B) and mechanism analog for C/D

### Table 4.1 Primary B reliance and retrained utility per dataset × dimension × budget (raw-centered PCA; group-level means, adjusted 95% CIs M=32)

| Dataset-task | d | Budget % | G | L_B | L_B adj 95% CI | U_B | U_B adj 95% CI | Simultaneous L>0 & U<0 | Practical L≥.005 & U≤−.005 | Decision |
|---|---|---|---|---|---|---|---|---|---|---|
| CMU-MOSI Language + Vision | 8 | 50 | 61 | -0.0244 | [-0.0496, +0.0007] | -0.0240 | [-0.0514, +0.0034] | no | no | NOT_SUPPORTED_SIMULTANEOUS |
| CMU-MOSI Language + Vision | 8 | 100 | 61 | -0.0103 | [-0.0295, +0.0089] | -0.0186 | [-0.0435, +0.0063] | no | no | NOT_SUPPORTED_SIMULTANEOUS |
| CMU-MOSI Language + Vision | 32 | 50 | 61 | -0.0018 | [-0.0052, +0.0017] | -0.0422 | [-0.0951, +0.0106] | no | no | NOT_SUPPORTED_SIMULTANEOUS |
| CMU-MOSI Language + Vision | 32 | 100 | 61 | -0.0184 | [-0.0366, -0.0002] | -0.0656 | [-0.1124, -0.0188] | no | no | NOT_SUPPORTED_SIMULTANEOUS |
| CMU-MOSI Language + Audio | 8 | 50 | 61 | -0.0138 | [-0.0352, +0.0077] | -0.0219 | [-0.0476, +0.0037] | no | no | NOT_SUPPORTED_SIMULTANEOUS |
| CMU-MOSI Language + Audio | 8 | 100 | 61 | -0.0062 | [-0.0215, +0.0092] | -0.0134 | [-0.0367, +0.0099] | no | no | NOT_SUPPORTED_SIMULTANEOUS |
| CMU-MOSI Language + Audio | 32 | 50 | 61 | -0.0105 | [-0.0279, +0.0068] | -0.0635 | [-0.0951, -0.0319] | no | no | NOT_SUPPORTED_SIMULTANEOUS |
| CMU-MOSI Language + Audio | 32 | 100 | 61 | -0.0235 | [-0.0438, -0.0033] | -0.0805 | [-0.1166, -0.0444] | no | no | NOT_SUPPORTED_SIMULTANEOUS |
| Enrico Screenshot + Wireframe | 8 | 50 | 950 | +0.0391 | [-0.0667, +0.1449] | -0.1362 | [-0.2252, -0.0472] | no | yes | NOT_SUPPORTED_SIMULTANEOUS |
| Enrico Screenshot + Wireframe | 8 | 100 | 950 | +0.1461 | [+0.0804, +0.2118] | -0.1290 | [-0.1860, -0.0721] | yes | yes | SIMULTANEOUS_STATISTICAL_AND_PRACTICAL_SUPPORT |
| Enrico Screenshot + Wireframe | 32 | 50 | 950 | +0.2617 | [+0.1825, +0.3409] | -0.1955 | [-0.2856, -0.1053] | yes | yes | SIMULTANEOUS_STATISTICAL_AND_PRACTICAL_SUPPORT |
| Enrico Screenshot + Wireframe | 32 | 100 | 950 | +0.2722 | [+0.1777, +0.3668] | -0.1722 | [-0.2678, -0.0767] | yes | yes | SIMULTANEOUS_STATISTICAL_AND_PRACTICAL_SUPPORT |
| UCI HAR Accelerometer + Gyroscope | 8 | 50 | 21 | +0.2013 | [+0.0839, +0.3188] | -0.0917 | [-0.2095, +0.0262] | no | yes | NOT_SUPPORTED_SIMULTANEOUS |
| UCI HAR Accelerometer + Gyroscope | 8 | 100 | 21 | +0.2268 | [+0.0992, +0.3544] | -0.0500 | [-0.1244, +0.0243] | no | yes | NOT_SUPPORTED_SIMULTANEOUS |
| UCI HAR Accelerometer + Gyroscope | 32 | 50 | 21 | +0.2654 | [+0.1076, +0.4233] | -0.2456 | [-0.3477, -0.1435] | yes | yes | SIMULTANEOUS_STATISTICAL_AND_PRACTICAL_SUPPORT |
| UCI HAR Accelerometer + Gyroscope | 32 | 100 | 21 | +0.3195 | [+0.2234, +0.4157] | -0.1177 | [-0.2157, -0.0197] | yes | yes | SIMULTANEOUS_STATISTICAL_AND_PRACTICAL_SUPPORT |

Positive L_B means removing fitted B interaction worsens NLL (reliance); negative U_B means B outperforms retrained additive A (positive retrained utility). Simultaneous statistical evidence requires the multiplicity-adjusted 95% CI for L_B entirely above 0 and for U_B entirely below 0; practical magnitude is reported separately using ±0.005 nats.

### Table 4.2 Analogous reliance/utility for C and D (raw-centered PCA; primary cells)

| Dataset-task | d | Budget % | Model | L_model | Adj 95% CI | U_model (vs A) | Adj 95% CI | Simultaneous L>0 & U<0 | Practical both |
|---|---|---|---|---|---|---|---|---|---|
| CMU-MOSI Language + Vision | 8 | 50 | C | -0.0014 | [-0.0063, +0.0034] | -0.0015 | [-0.0064, +0.0033] | no | no |
| CMU-MOSI Language + Vision | 8 | 50 | D | -0.0014 | [-0.0063, +0.0034] | -0.0015 | [-0.0064, +0.0033] | no | no |
| CMU-MOSI Language + Vision | 8 | 100 | C | -0.0004 | [-0.0032, +0.0025] | -0.0005 | [-0.0037, +0.0028] | no | no |
| CMU-MOSI Language + Vision | 8 | 100 | D | -0.0003 | [-0.0032, +0.0025] | -0.0004 | [-0.0037, +0.0029] | no | no |
| CMU-MOSI Language + Vision | 32 | 50 | C | -0.0000 | [-0.0001, +0.0001] | -0.0000 | [-0.0001, +0.0001] | no | no |
| CMU-MOSI Language + Vision | 32 | 50 | D | -0.0001 | [-0.0004, +0.0002] | -0.0001 | [-0.0004, +0.0002] | no | no |
| CMU-MOSI Language + Vision | 32 | 100 | C | -0.0003 | [-0.0019, +0.0013] | -0.0002 | [-0.0020, +0.0017] | no | no |
| CMU-MOSI Language + Vision | 32 | 100 | D | -0.0004 | [-0.0020, +0.0012] | -0.0003 | [-0.0021, +0.0016] | no | no |
| CMU-MOSI Language + Audio | 8 | 50 | C | -0.0009 | [-0.0056, +0.0037] | -0.0012 | [-0.0063, +0.0039] | no | no |
| CMU-MOSI Language + Audio | 8 | 50 | D | -0.0009 | [-0.0056, +0.0037] | -0.0012 | [-0.0063, +0.0039] | no | no |
| CMU-MOSI Language + Audio | 8 | 100 | C | -0.0007 | [-0.0023, +0.0010] | -0.0009 | [-0.0029, +0.0012] | no | no |
| CMU-MOSI Language + Audio | 8 | 100 | D | -0.0007 | [-0.0023, +0.0010] | -0.0008 | [-0.0029, +0.0012] | no | no |
| CMU-MOSI Language + Audio | 32 | 50 | C | -0.0004 | [-0.0017, +0.0010] | +0.0076 | [-0.0046, +0.0198] | no | no |
| CMU-MOSI Language + Audio | 32 | 50 | D | -0.0004 | [-0.0018, +0.0009] | +0.0075 | [-0.0047, +0.0197] | no | no |
| CMU-MOSI Language + Audio | 32 | 100 | C | -0.0006 | [-0.0022, +0.0010] | -0.0011 | [-0.0031, +0.0008] | no | no |
| CMU-MOSI Language + Audio | 32 | 100 | D | -0.0006 | [-0.0022, +0.0009] | -0.0012 | [-0.0031, +0.0008] | no | no |
| Enrico Screenshot + Wireframe | 8 | 50 | C | +0.0307 | [+0.0061, +0.0552] | +0.0147 | [-0.0062, +0.0357] | no | no |
| Enrico Screenshot + Wireframe | 8 | 50 | D | +0.0307 | [+0.0061, +0.0552] | +0.0147 | [-0.0062, +0.0357] | no | no |
| Enrico Screenshot + Wireframe | 8 | 100 | C | +0.0262 | [-0.0030, +0.0554] | +0.0156 | [-0.0101, +0.0414] | no | no |
| Enrico Screenshot + Wireframe | 8 | 100 | D | +0.0262 | [-0.0030, +0.0554] | +0.0156 | [-0.0101, +0.0414] | no | no |
| Enrico Screenshot + Wireframe | 32 | 50 | C | +0.0103 | [-0.0014, +0.0219] | +0.0212 | [+0.0063, +0.0361] | no | no |
| Enrico Screenshot + Wireframe | 32 | 50 | D | +0.0103 | [-0.0014, +0.0219] | +0.0212 | [+0.0063, +0.0361] | no | no |
| Enrico Screenshot + Wireframe | 32 | 100 | C | +0.0154 | [-0.0169, +0.0477] | -0.0032 | [-0.0393, +0.0330] | no | no |
| Enrico Screenshot + Wireframe | 32 | 100 | D | +0.0154 | [-0.0169, +0.0477] | -0.0032 | [-0.0393, +0.0330] | no | no |
| UCI HAR Accelerometer + Gyroscope | 8 | 50 | C | +0.0060 | [-0.0087, +0.0207] | -0.0032 | [-0.0237, +0.0173] | no | no |
| UCI HAR Accelerometer + Gyroscope | 8 | 50 | D | +0.0060 | [-0.0087, +0.0207] | -0.0032 | [-0.0237, +0.0173] | no | no |
| UCI HAR Accelerometer + Gyroscope | 8 | 100 | C | +0.0101 | [-0.0021, +0.0223] | +0.0040 | [-0.0044, +0.0124] | no | no |
| UCI HAR Accelerometer + Gyroscope | 8 | 100 | D | +0.0101 | [-0.0021, +0.0223] | +0.0040 | [-0.0044, +0.0124] | no | no |
| UCI HAR Accelerometer + Gyroscope | 32 | 50 | C | +0.0012 | [-0.0003, +0.0026] | +0.0015 | [-0.0019, +0.0049] | no | no |
| UCI HAR Accelerometer + Gyroscope | 32 | 50 | D | +0.0012 | [-0.0002, +0.0027] | +0.0015 | [-0.0019, +0.0049] | no | no |
| UCI HAR Accelerometer + Gyroscope | 32 | 100 | C | +0.0143 | [-0.0057, +0.0343] | +0.0120 | [-0.0162, +0.0402] | no | no |
| UCI HAR Accelerometer + Gyroscope | 32 | 100 | D | +0.0143 | [-0.0057, +0.0343] | +0.0120 | [-0.0162, +0.0402] | no | no |
### Table 4.3 Model NLL matrix by dataset × dimension × budget (group-balanced mean NLL; lower better; raw-centered PCA)

| Dataset-task | d | Budget % | U1 | U2 | A | B | C | D | F |
|---|---|---|---|---|---|---|---|---|---|
| CMU-MOSI Language + Vision | 8 | 50 | +0.6239 | +0.6909 | +0.6337 | +0.6577 | +0.6352 | +0.6352 | +0.6337 |
| CMU-MOSI Language + Vision | 8 | 100 | +0.6493 | +0.6899 | +0.6478 | +0.6664 | +0.6482 | +0.6482 | +0.6478 |
| CMU-MOSI Language + Vision | 32 | 50 | +0.5627 | +0.6905 | +0.6475 | +0.6898 | +0.6476 | +0.6476 | +0.6475 |
| CMU-MOSI Language + Vision | 32 | 100 | +0.5583 | +0.6919 | +0.6244 | +0.6900 | +0.6246 | +0.6247 | +0.6244 |
| CMU-MOSI Language + Audio | 8 | 50 | +0.6261 | +0.6912 | +0.6501 | +0.6721 | +0.6514 | +0.6513 | +0.6500 |
| CMU-MOSI Language + Audio | 8 | 100 | +0.6499 | +0.6914 | +0.6648 | +0.6782 | +0.6657 | +0.6656 | +0.6648 |
| CMU-MOSI Language + Audio | 32 | 50 | +0.5674 | +0.6923 | +0.6191 | +0.6826 | +0.6115 | +0.6116 | +0.6191 |
| CMU-MOSI Language + Audio | 32 | 100 | +0.5539 | +0.6957 | +0.5998 | +0.6803 | +0.6010 | +0.6010 | +0.5998 |
| Enrico Screenshot + Wireframe | 8 | 50 | +2.1352 | +2.2212 | +1.9951 | +2.1313 | +1.9804 | +1.9804 | +1.9951 |
| Enrico Screenshot + Wireframe | 8 | 100 | +2.0713 | +2.1564 | +1.9382 | +2.0672 | +1.9225 | +1.9225 | +1.9382 |
| Enrico Screenshot + Wireframe | 32 | 50 | +2.0755 | +2.0502 | +1.9384 | +2.1338 | +1.9172 | +1.9172 | +1.9384 |
| Enrico Screenshot + Wireframe | 32 | 100 | +1.9612 | +1.9738 | +1.8267 | +1.9990 | +1.8299 | +1.8299 | +1.8267 |
| UCI HAR Accelerometer + Gyroscope | 8 | 50 | +0.6298 | +0.9406 | +0.5491 | +0.6408 | +0.5523 | +0.5523 | +0.5491 |
| UCI HAR Accelerometer + Gyroscope | 8 | 100 | +0.5524 | +0.8718 | +0.4582 | +0.5082 | +0.4542 | +0.4542 | +0.4582 |
| UCI HAR Accelerometer + Gyroscope | 32 | 50 | +0.4035 | +0.8012 | +0.3014 | +0.5470 | +0.2999 | +0.2998 | +0.3014 |
| UCI HAR Accelerometer + Gyroscope | 32 | 100 | +0.3561 | +0.6952 | +0.2284 | +0.3461 | +0.2164 | +0.2164 | +0.2284 |
### Table 4.4 C paired model contrasts (delta = NLL(comparator) − NLL(C); positive favors C; Bonferroni M=64)

| Dataset-task | Comparator | Cells | C practical advantage | C practical disadvantage | Inconclusive | Min mean Δ | Max mean Δ | Mean Δ |
|---|---|---|---|---|---|---|---|---|
| CMU-MOSI Language + Vision | A | 4 | 0 | 0 | 4 | -0.0015 | -0.0000 | -0.0005 |
| CMU-MOSI Language + Vision | B | 4 | 1 | 0 | 3 | +0.0181 | +0.0655 | +0.0371 |
| CMU-MOSI Language + Vision | D | 4 | 0 | 0 | 4 | -0.0000 | +0.0001 | +0.0000 |
| CMU-MOSI Language + Vision | F | 4 | 0 | 0 | 4 | -0.0015 | -0.0000 | -0.0005 |
| CMU-MOSI Language + Audio | A | 4 | 0 | 0 | 4 | -0.0012 | +0.0076 | +0.0011 |
| CMU-MOSI Language + Audio | B | 4 | 2 | 0 | 2 | +0.0125 | +0.0794 | +0.0459 |
| CMU-MOSI Language + Audio | D | 4 | 0 | 0 | 4 | -0.0000 | +0.0001 | +0.0000 |
| CMU-MOSI Language + Audio | F | 4 | 0 | 0 | 4 | -0.0014 | +0.0076 | +0.0011 |
| Enrico Screenshot + Wireframe | A | 4 | 1 | 0 | 3 | -0.0032 | +0.0212 | +0.0121 |
| Enrico Screenshot + Wireframe | B | 4 | 4 | 0 | 0 | +0.1447 | +0.2167 | +0.1703 |
| Enrico Screenshot + Wireframe | D | 4 | 0 | 0 | 4 | +0.0000 | +0.0000 | +0.0000 |
| Enrico Screenshot + Wireframe | F | 4 | 1 | 0 | 3 | -0.0032 | +0.0212 | +0.0121 |
| UCI HAR Accelerometer + Gyroscope | A | 4 | 0 | 0 | 4 | -0.0032 | +0.0120 | +0.0036 |
| UCI HAR Accelerometer + Gyroscope | B | 4 | 2 | 0 | 2 | +0.0540 | +0.2471 | +0.1298 |
| UCI HAR Accelerometer + Gyroscope | D | 4 | 0 | 0 | 4 | -0.0000 | +0.0000 | -0.0000 |
| UCI HAR Accelerometer + Gyroscope | F | 4 | 0 | 0 | 4 | -0.0032 | +0.0120 | +0.0036 |

Pairwise C–comparator cells with M=64 adjusted intervals are stored in the machine-readable results receipt; the heatmap figure shows every cell.

### Table 4.5 Sensitivity analyses at budget 100% (raw vs feature-block z-score vs matched-search grid)

| Dataset-task | d | Raw L_B | Raw U_B | Zscore L_B | Zscore U_B | Matched L_Bm | Matched U_Bm | Raw simultaneous | Zscore simultaneous | Matched simultaneous |
|---|---|---|---|---|---|---|---|---|---|---|
| CMU-MOSI Language + Vision | 8 | -0.0103 | -0.0186 | -0.0082 | -0.0222 | -0.0057 | -0.0107 | no | no | no |
| CMU-MOSI Language + Vision | 32 | -0.0184 | -0.0656 | -0.0183 | -0.0755 | -0.0134 | -0.0686 | no | no | no |
| CMU-MOSI Language + Audio | 8 | -0.0062 | -0.0134 | -0.0063 | -0.0090 | -0.0046 | -0.0061 | no | no | no |
| CMU-MOSI Language + Audio | 32 | -0.0235 | -0.0805 | -0.0235 | -0.0869 | -0.0222 | -0.0798 | no | no | no |
| Enrico Screenshot + Wireframe | 8 | +0.1461 | -0.1290 | +0.0892 | -0.1135 | +0.1322 | -0.0578 | yes | yes | no |
| Enrico Screenshot + Wireframe | 32 | +0.2722 | -0.1722 | +0.2628 | -0.1690 | +0.2425 | -0.2089 | yes | yes | yes |
| UCI HAR Accelerometer + Gyroscope | 8 | +0.2268 | -0.0500 | +0.1439 | -0.0450 | +0.2082 | -0.0556 | no | no | yes |
| UCI HAR Accelerometer + Gyroscope | 32 | +0.3195 | -0.1177 | +0.3264 | -0.1117 | +0.2779 | -0.1193 | yes | yes | yes |

Matched sensitivity also compares C against A_matched, B_matched and F_matched (family M=40) in the results receipt; full adjusted intervals accompany each row.

### Table 4.6 Calibration and performance summary by dataset and model (mean over 4 raw cells ± SD across cells)

| Dataset-task | Model | NLL | Balanced acc. | Accuracy | Brier | ECE | AUROC | AP | Cal. slope | Cal. intercept |
|---|---|---|---|---|---|---|---|---|---|---|
| CMU-MOSI Language + Vision | U1 | 0.6009 ± 0.0412 | 0.6686 ± 0.0514 | 0.6713 ± 0.0505 | 0.2066 ± 0.0191 | 0.0328 ± 0.0027 | 0.7338 ± 0.0576 | 0.7639 ± 0.0471 | 0.9510 ± 0.0241 | 0.0156 ± 0.0072 |
| CMU-MOSI Language + Vision | U2 | 0.6914 ± 0.0021 | 0.5030 ± 0.0052 | 0.5312 ± 0.0017 | 0.2490 ± 0.0009 | 0.0158 ± 0.0110 | 0.5088 ± 0.0276 | 0.5526 ± 0.0288 | 0.5374 ± 0.6489 | 0.0664 ± 0.0886 |
| CMU-MOSI Language + Vision | A | 0.6398 ± 0.0084 | 0.6258 ± 0.0273 | 0.6319 ± 0.0243 | 0.2244 ± 0.0043 | 0.0295 ± 0.0097 | 0.6798 ± 0.0191 | 0.7099 ± 0.0111 | 0.9395 ± 0.0620 | 0.0181 ± 0.0371 |
| CMU-MOSI Language + Vision | B | 0.6745 ± 0.0174 | 0.5552 ± 0.0560 | 0.5723 ± 0.0427 | 0.2404 ± 0.0088 | 0.0208 ± 0.0126 | 0.6009 ± 0.0606 | 0.6301 ± 0.0484 | 0.9852 ± 0.5966 | 0.0073 ± 0.0904 |
| CMU-MOSI Language + Vision | C | 0.6402 ± 0.0083 | 0.6244 ± 0.0244 | 0.6304 ± 0.0215 | 0.2246 ± 0.0043 | 0.0290 ± 0.0090 | 0.6792 ± 0.0191 | 0.7088 ± 0.0113 | 0.9322 ± 0.0557 | 0.0166 ± 0.0361 |
| CMU-MOSI Language + Vision | D | 0.6402 ± 0.0083 | 0.6230 ± 0.0254 | 0.6291 ± 0.0224 | 0.2246 ± 0.0043 | 0.0291 ± 0.0087 | 0.6792 ± 0.0191 | 0.7089 ± 0.0113 | 0.9325 ± 0.0559 | 0.0167 ± 0.0359 |
| CMU-MOSI Language + Vision | F | 0.6398 ± 0.0084 | 0.6258 ± 0.0273 | 0.6319 ± 0.0243 | 0.2244 ± 0.0043 | 0.0295 ± 0.0097 | 0.6798 ± 0.0191 | 0.7099 ± 0.0111 | 0.9395 ± 0.0620 | 0.0181 ± 0.0371 |
| CMU-MOSI Language + Audio | U1 | 0.6010 ± 0.0424 | 0.6673 ± 0.0516 | 0.6703 ± 0.0508 | 0.2064 ± 0.0193 | 0.0292 ± 0.0070 | 0.7358 ± 0.0570 | 0.7644 ± 0.0527 | 0.9170 ± 0.0406 | 0.0065 ± 0.0082 |
| CMU-MOSI Language + Audio | U2 | 0.6919 ± 0.0013 | 0.4978 ± 0.0028 | 0.5312 ± 0.0044 | 0.2494 ± 0.0006 | 0.0059 ± 0.0054 | 0.4910 ± 0.0114 | 0.5283 ± 0.0105 | -1.9036 ± 1.2874 | 0.4118 ± 0.1863 |
| CMU-MOSI Language + Audio | A | 0.6307 ± 0.0306 | 0.6270 ± 0.0475 | 0.6328 ± 0.0461 | 0.2207 ± 0.0140 | 0.0349 ± 0.0156 | 0.6918 ± 0.0536 | 0.7265 ± 0.0439 | 1.0728 ± 0.2318 | 0.0175 ± 0.0208 |
| CMU-MOSI Language + Audio | B | 0.6767 ± 0.0051 | 0.5524 ± 0.0143 | 0.5643 ± 0.0132 | 0.2419 ± 0.0027 | 0.0275 ± 0.0117 | 0.5987 ± 0.0225 | 0.6419 ± 0.0216 | 0.7957 ± 0.0490 | 0.0431 ± 0.0124 |
| CMU-MOSI Language + Audio | C | 0.6290 ± 0.0324 | 0.6320 ± 0.0499 | 0.6363 ± 0.0478 | 0.2200 ± 0.0148 | 0.0364 ± 0.0126 | 0.6921 ± 0.0552 | 0.7286 ± 0.0447 | 1.0417 ± 0.2032 | 0.0276 ± 0.0088 |
| CMU-MOSI Language + Audio | D | 0.6290 ± 0.0323 | 0.6320 ± 0.0499 | 0.6363 ± 0.0478 | 0.2200 ± 0.0148 | 0.0362 ± 0.0126 | 0.6920 ± 0.0552 | 0.7286 ± 0.0447 | 1.0419 ± 0.2033 | 0.0276 ± 0.0088 |
| CMU-MOSI Language + Audio | F | 0.6306 ± 0.0306 | 0.6279 ± 0.0468 | 0.6334 ± 0.0457 | 0.2207 ± 0.0140 | 0.0360 ± 0.0141 | 0.6914 ± 0.0539 | 0.7264 ± 0.0439 | 1.0726 ± 0.2320 | 0.0175 ± 0.0208 |
| Enrico Screenshot + Wireframe | U1 | 2.0449 ± 0.0729 | 0.2129 ± 0.0247 | 0.3778 ± 0.0245 | 0.7710 ± 0.0204 | 0.0310 ± 0.0078 | — | — | — | — |
| Enrico Screenshot + Wireframe | U2 | 2.0565 ± 0.1128 | 0.2187 ± 0.0446 | 0.3827 ± 0.0415 | 0.7650 ± 0.0291 | 0.0388 ± 0.0172 | — | — | — | — |
| Enrico Screenshot + Wireframe | A | 1.8897 ± 0.0750 | 0.2684 ± 0.0607 | 0.4346 ± 0.0416 | 0.7211 ± 0.0281 | 0.0353 ± 0.0117 | — | — | — | — |
| Enrico Screenshot + Wireframe | B | 2.0500 ± 0.0668 | 0.2546 ± 0.0428 | 0.4129 ± 0.0293 | 0.7527 ± 0.0225 | 0.0637 ± 0.0161 | — | — | — | — |
| Enrico Screenshot + Wireframe | C | 1.8783 ± 0.0659 | 0.2765 ± 0.0518 | 0.4397 ± 0.0343 | 0.7181 ± 0.0248 | 0.0418 ± 0.0080 | — | — | — | — |
| Enrico Screenshot + Wireframe | D | 1.8783 ± 0.0659 | 0.2765 ± 0.0518 | 0.4397 ± 0.0343 | 0.7181 ± 0.0248 | 0.0418 ± 0.0080 | — | — | — | — |
| Enrico Screenshot + Wireframe | F | 1.8897 ± 0.0750 | 0.2684 ± 0.0607 | 0.4346 ± 0.0416 | 0.7211 ± 0.0281 | 0.0353 ± 0.0117 | — | — | — | — |
| UCI HAR Accelerometer + Gyroscope | U1 | 0.4831 ± 0.1273 | 0.8221 ± 0.0714 | 0.8229 ± 0.0722 | 0.2606 ± 0.0930 | 0.0291 ± 0.0103 | — | — | — | — |
| UCI HAR Accelerometer + Gyroscope | U2 | 0.8269 ± 0.1038 | 0.6590 ± 0.0699 | 0.6471 ± 0.0753 | 0.4609 ± 0.0672 | 0.0279 ± 0.0126 | — | — | — | — |
| UCI HAR Accelerometer + Gyroscope | A | 0.3820 ± 0.1481 | 0.8510 ± 0.0674 | 0.8517 ± 0.0694 | 0.2121 ± 0.0920 | 0.0086 ± 0.0035 | — | — | — | — |
| UCI HAR Accelerometer + Gyroscope | B | 0.5077 ± 0.1229 | 0.8312 ± 0.0617 | 0.8312 ± 0.0622 | 0.2514 ± 0.0780 | 0.0480 ± 0.0164 | — | — | — | — |
| UCI HAR Accelerometer + Gyroscope | C | 0.3788 ± 0.1534 | 0.8539 ± 0.0668 | 0.8546 ± 0.0686 | 0.2097 ± 0.0936 | 0.0120 ± 0.0039 | — | — | — | — |
| UCI HAR Accelerometer + Gyroscope | D | 0.3788 ± 0.1534 | 0.8539 ± 0.0669 | 0.8545 ± 0.0687 | 0.2097 ± 0.0936 | 0.0120 ± 0.0038 | — | — | — | — |
| UCI HAR Accelerometer + Gyroscope | F | 0.3820 ± 0.1481 | 0.8510 ± 0.0674 | 0.8517 ± 0.0694 | 0.2121 ± 0.0920 | 0.0086 ± 0.0035 | — | — | — | — |
## 5. Selected penalties, complexity, fallback, and costs

| Dataset-task | Model | Mean effective df | Mean additive norm | Mean interaction norm | Mean params | Single-class fallbacks | Most frequent selected configs |
|---|---|---|---|---|---|---|---|
| CMU-MOSI Language + Vision | U1 | 19.52 | 1.169 | 0.000 | 21.0 | 0 | 10:18; 0.01:1; 100:1 |
| CMU-MOSI Language + Vision | U2 | 3.02 | 0.096 | 0.000 | 21.0 | 0 | 1000:9; 100000:5; 10000:4 |
| CMU-MOSI Language + Vision | A | 22.73 | 0.741 | 0.000 | 41.0 | 0 | 100:14; 10:3; 1000:3 |
| CMU-MOSI Language + Vision | B | 49.85 | 0.324 | 0.264 | 585.0 | 0 | 100:9; 10000:7; 1000:3 |
| CMU-MOSI Language + Vision | C | 25.95 | 0.740 | 0.029 | 162.6 | 0 | add=100,int=inf:8; add=100,int=1000.0:3; add=1000,int=inf:3 |
| CMU-MOSI Language + Vision | D | 26.74 | 0.740 | 0.031 | 585.0 | 0 | add=100,int=100000.0:9; add=100,int=1000.0:3; add=1000,int=100000.0:3 |
| CMU-MOSI Language + Vision | F | 22.73 | 0.741 | 0.000 | 41.0 | 0 | family=A,lambda=100:14; family=A,lambda=10:3; family=A,lambda=1000:3 |
| CMU-MOSI Language + Audio | U1 | 19.70 | 1.207 | 0.000 | 21.0 | 0 | 10:16; 1:3; 0.01:1 |
| CMU-MOSI Language + Audio | U2 | 2.33 | 0.030 | 0.000 | 21.0 | 0 | 100000:14; 1000:5; 10000:1 |
| CMU-MOSI Language + Audio | A | 25.31 | 0.757 | 0.000 | 41.0 | 0 | 100:15; 10:3; 1000:2 |
| CMU-MOSI Language + Audio | B | 84.01 | 0.271 | 0.271 | 585.0 | 0 | 1000:14; 100:5; 100000:1 |
| CMU-MOSI Language + Audio | C | 32.90 | 0.787 | 0.031 | 316.2 | 0 | add=100,int=inf:9; add=100,int=10000.0:7; add=10,int=1000.0:3 |
| CMU-MOSI Language + Audio | D | 33.34 | 0.786 | 0.032 | 585.0 | 0 | add=100,int=100000.0:9; add=100,int=10000.0:7; add=10,int=1000.0:3 |
| CMU-MOSI Language + Audio | F | 25.76 | 0.757 | 0.005 | 44.2 | 0 | family=A,lambda=100:15; family=A,lambda=10:3; family=B,lambda=1000:1 |
| Enrico Screenshot + Wireframe | U1 | 16.01 | 6.247 | 0.000 | 420.0 | 0 | 10:11; 1:9 |
| Enrico Screenshot + Wireframe | U2 | 15.54 | 5.886 | 0.000 | 420.0 | 0 | 10:13; 1:7 |
| Enrico Screenshot + Wireframe | A | 26.60 | 5.391 | 0.000 | 820.0 | 0 | 10:20 |
| Enrico Screenshot + Wireframe | B | 66.79 | 1.807 | 2.835 | 11700.0 | 0 | 100:14; 10:6 |
| Enrico Screenshot + Wireframe | C | 39.57 | 4.966 | 0.655 | 11700.0 | 0 | add=10,int=1000.0:13; add=10,int=100.0:7 |
| Enrico Screenshot + Wireframe | D | 39.57 | 4.966 | 0.655 | 11700.0 | 0 | add=10,int=1000.0:13; add=10,int=100.0:7 |
| Enrico Screenshot + Wireframe | F | 26.60 | 5.391 | 0.000 | 820.0 | 0 | family=A,lambda=10:20 |
| UCI HAR Accelerometer + Gyroscope | U1 | 18.72 | 11.309 | 0.000 | 126.0 | 0 | 10:10; 1:9; 100:1 |
| UCI HAR Accelerometer + Gyroscope | U2 | 20.13 | 12.738 | 0.000 | 126.0 | 0 | 10:14; 0.01:3; 1:2 |
| UCI HAR Accelerometer + Gyroscope | A | 34.00 | 8.264 | 0.000 | 246.0 | 0 | 10:17; 1:3 |
| UCI HAR Accelerometer + Gyroscope | B | 173.82 | 3.356 | 3.085 | 3510.0 | 0 | 100:12; 10:8 |
| UCI HAR Accelerometer + Gyroscope | C | 50.96 | 8.035 | 0.217 | 3183.6 | 0 | add=10,int=1000.0:8; add=10,int=10000.0:6; add=10,int=inf:2 |
| UCI HAR Accelerometer + Gyroscope | D | 50.98 | 8.035 | 0.217 | 3510.0 | 0 | add=10,int=1000.0:8; add=10,int=10000.0:6; add=10,int=100000.0:3 |
| UCI HAR Accelerometer + Gyroscope | F | 34.00 | 8.264 | 0.000 | 246.0 | 0 | family=A,lambda=10:17; family=A,lambda=1:3 |

- **Training/inference costs:** total inner-selection fits `38,400` and outer fitted models `960`; summed job CPU `80421.74`s across `0.61`s prediction CPU (0.0088`s per 1000 evaluation rows). Solver counts: `{'sklearn_lbfgs_binary': 397, 'scipy_lbfgsb_c': 83, 'a2s5_acceptance_aware_scipy_lbfgsb_multiclass_preconditioned_plus_newton_cg_polish': 183, 'a2s5_acceptance_aware_scipy_lbfgsb_multiclass_preconditioned': 7, 'a2s5_sklearn_lbfgs_multiclass_penalty_mapped': 17, 'a2s5_sklearn_lbfgs_multiclass_penalty_mapped_plus_newton_cg_polish': 238, 'a2s5_svd_reduced_preconditioned_lbfgs_multiclass': 26, 'a2s5_svd_reduced_preconditioned_lbfgs_multiclass_plus_newton_cg_polish': 9}`; fallback record type counts: `{'solver_fallback_c_to_sklearn_transformed_newton-cholesky': 554, 'solver_fallback_sklearn_to_scipy': 34, 'solver_fallback_a2s5_scaled_lbfgs_multiclass': 757}`. Dataset-task timing details are in the public receipt.

- **Timing note:** this campaign used CPU-only execution (zero GPU-hours); frozen solver code is shared with A2-S4 and was run cold-start with OMP/BLAS single-threaded per worker. No wall-clock superiority is claimed from these different development regimes.

## 6. Task 4 — Independent verification evidence

- **Receipt:** `A2S5_INDEPENDENT_VERIFICATION_RECEIPT.json` status `A2S5_INDEPENDENT_VERIFICATION_VERIFIED`, 38/38 checks passed, zero production imports. Independently verifies source hashes, prepared feature hashes, MOSI/HAR/Enrico feature extraction spot checks, split/group isolation, all 120 job outputs and 24 outer cells, 272 condition-model metric rows, 24 primary B L rows, 32 analogous C/D L rows, 64 C contrast rows, 16 normalization rows, 40 matched sensitivity rows, and representative refits.

- **Representative selected-penalty and outer-fit parity:** independent SciPy objective fits reproduced selected penalties and stored predictions/interaction-removed logits; results: `[{"job_key": "mosi_lv__fold0__d8__n50__raw", "expected": {"A": 100.0, "B": 100.0, "U1": 10.0, "U2": 10000.0, "C_add": 100.0, "C_int": 1000.0, "D_add": 100.0, "D_int": 1000.0}, "observed": {"A": 100.0, "B": 100.0, "U1": 10.0, "U2": 10000.0, "C_add": 100.0, "C_int": 1000.0, "D_add": 100.0, "D_int": 1000.0}, "match": true, "max_validation_loss_diff": 1.0358701241219848e-07}, {"job_key": "enrico_sw__fold0__d8__n50__raw", "expected": {"A": 10.0, "B": 10.0, "U1": 1.0, "U2": 1.0, "C_add": 10.0, "C_int": 1000.0, "D_add": 10.0, "D_int": 1000.0}, "observed": {"A": 10.0, "B": 10.0, "U1": 1.0, "U2": 1.0, "C_add": 10.0, "C_int": 1000.0, "D_add": 10.0, "D_int": 1000.0}, "match": true, "max_validation_loss_diff": 0.034360197741131415}]` and `[{"job_key": "mosi_lv__fold0__d8__n50__raw", "max_abs_prob_diff": 1.1804379895785644e-07, "max_abs_metric_diff": 2.2945605415714e-09, "max_abs_eta_diff": 4.923935554845826e-07, "max_abs_noint_eta_diff": 1.2505794289019434e-07, "all_success": true}, {"job_key": "mosi_la__fold1__d8__n50__raw", "max_abs_prob_diff": 2.809568022676956e-09, "max_abs_metric_diff": 1.7410639596704414e-10, "max_abs_eta_diff": 1.7060604484697706e-08, "max_abs_noint_eta_diff": 1.1102230246251565e-15, "all_success": true}, {"job_key": "enrico_sw__fold2__d8__n100__raw", "max_abs_prob_diff": 2.2165576535337905e-07, "max_abs_metric_diff": 7.2473180789955904e-09, "max_abs_eta_diff": 6.302633550170356e-06, "max_abs_noint_eta_diff": 3.5728112024457914e-06, "all_success": true}, {"job_key": "har_ag__fold3__d8__n100__zscore", "max_abs_prob_diff": 1.0273684011297135e-06, "max_abs_metric_diff": 6.331039525964144e-08, "max_abs_eta_diff": 2.9425535146287984e-05, "max_abs_noint_eta_diff": 3.0375854755959608e-05, "all_success": true}]`.

- **Controls:** independent verifier includes known metric/AUROC/AP controls, synthetic positive and negative directional-disagreement controls, leakage-detection control, normalization-sensitivity difference control, and fail-closed tamper-detection controls. Fail-closed results: `[{"control": "negative_control_leaky_split_detected", "detected": true, "detail": null}, {"control": "negative_control_tampered_metric_detected", "detected": true, "detail": ["tampered_metric.nll_mean_obs: 2.118798846837125 != 2.1197988468371247 (diff 0.001)"]}, {"control": "negative_control_tampered_decision_detected", "detected": true, "detail": ["tampered_decision.decision: 'NOT_SUPPORTED_SIMULTANEOUS' != 'WRONG'"]}]`.

## 7. Resources, provenance, and reproducibility

- **Resource receipt status:** `A2S5_ALL_AUTHORIZED_CAPS_WITHIN`. CPU `36.0129` core-hours / 48.0h cap (ledger `29150.71`s + experiment worker jobs `100195.45`s + conservative pre-attempt overhead `300.0`s + accounting self `0.097`s); GPU `0.000`h / 4h cap (zero GPUs used); transfer `556,622,458` B / 2GB cap; new storage `1.0781` GiB / 8GiB cap; attempts counted `45` (failed `23` with logs preserved).

- **Public receipts:** preflight, Task 1 data audit/qualification, split manifest, runtime smoke, protocol freeze paper_a_a2s5_frozen_experiment_config_v7, experiment results, independent verification, resource accounting, final verification; config at `acmmm/paper_a/A2S5_FROZEN_EXPERIMENT_CONFIG.json`.

- **Private external assets (never committed):** raw downloads/extracted datasets, private feature arrays, job-level predictions and diagnostics, attempts manifest, failure logs, and superseded v1-v6 receipts under the authorized `paper_a-a2s5` external stage.

- **Public-safe transformations:** no raw images, audio/video files, features, checkpoints, credentials, or private manifests are in the repository; report figures are vector PDFs generated from aggregate receipts.

## 8. Explicit classifications, limitations, and publication readiness

1. **Reliance–utility disagreement across datasets:** `SUPPORTED_IN_MULTIPLE_DATASET_TASKS`. mosi_lv: 0/4 primary cells with simultaneous adjusted statistical support (practical-both in 0 cells). mosi_la: 0/4 primary cells with simultaneous adjusted statistical support (practical-both in 0 cells). enrico_sw: 3/4 primary cells with simultaneous adjusted statistical support (practical-both in 4 cells). har_ag: 2/4 primary cells with simultaneous adjusted statistical support (practical-both in 4 cells).

2. **Transfer of separate shrinkage benefits:** C vs A/B/D/F practical advantage counts are reported in Table 4.4. Benefits are claimed only where the multiplicity-adjusted contrast and practical margin agree; synthetic-A2-S4-style broad protective benefits do not transfer automatically across domains, and negative/inconclusive cells are retained.

3. **Incremental utility over additive and conventional CV:** U_B = NLL(A) − NLL(B) directly quantifies B's incremental value over retrained additive A; C-vs-A and C-vs-F rows in the public receipt quantify separate-shrinkage and CV-competitive comparisons with adjusted intervals. Statistical evidence requires multiplicity-adjusted intervals; failure to reject is never reported as equivalence.

4. **Threats to validity and publication readiness:** (i) all experiments are development-only nested grouped evaluation with retrospective/exploratory interpretation; official MOSI/HAR test and Enrico reserve remain unscored and cannot support confirmatory claims; (ii) MOSI source video is the identifiable independent unit, speaker overlap is not identifiable; (iii) Enrico reserve is newly constructed after pilot archive unavailability, with exposure uncertainty; (iv) features are classical official low-dimensional embeddings/ResNet-18 pooled features and handcrafted HAR signal summaries, not end-to-end backbone training; (v) low-support Enrico classes and binary MOSI class balance affect uncertainty and threshold metrics; (vi) multiple seeds/folds are repeated development partitions, not independent replicates; (vii) CPU-only finite-sample rates and group-level t intervals depend on modest group counts (notably 21 HAR participants and 61 MOSI videos), limiting power and generalizability; (viii) no calibration/threshold tuning was performed on evaluation labels and no real-data external test was scored. The campaign is methodologically auditable and suitable for a bounded multi-domain diagnostic manuscript; publication readiness is conditional on transparent reporting of these limits and on separate prospective confirmation before any confirmatory claim.

## 9. Figures and artifact pointers

- Figures: `acmmm/paper_a/figures/A2S5_fig1_reliance_utility_scatter.pdf`, `A2S5_fig2_model_contrast_matrices.pdf`, `A2S5_fig3_sensitivity_comparison.pdf`, `A2S5_fig4_model_performance.pdf`.

- Code: `a2s5_{common,data,splits,run_logged,preflight,task1_qualify,extract_enrico_features,task1_finalize,runtime_smoke,prepare_splits,protocol_freeze,experiment,analyze,independent_verification,visualize,write_report,resource_accounting,final_verification}.py`; tests `acmmm/paper_a/tests/test_a2s5_qualification.py`.

- **STOP after A2-S5.** No A2-S6, extra datasets, sealed test/reserve scoring, backbone training, LSMI, selector revival, historical protocol modification, or unrelated branches without separate explicit approval.
