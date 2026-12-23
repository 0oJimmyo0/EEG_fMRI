# ACM MM 2027 Paper A — A2-S6B Neural Architecture and Projection Generalization: Scientific Report

**Starting HEAD:** `92c76d52518dffee9996c3ab4593c1cae3a484af` (`codex/acmmm-audit`). **Frozen experiment config SHA-256:** `697b5e2711a6f78ae6d88c4e4e330bc7e11174ab3d9e78fed2381130b84eb9cb`. **Protocol freeze receipt SHA-256:** `6f7919f90a23584305c0852903a5edafdf76b07e5aed33bfeac36918598cee52`. **Scope:** four frozen A2-S5 real development dataset-tasks (CMU-MOSI L+V and L+A, Enrico screenshot+wireframe, UCI HAR accelerometer+gyroscope; 5 grouped outer folds, budget 100%, d=32 primary and d=8 sensitivity, three independent initialization seeds per outer fold), development-only exploratory evaluation. No sealed test/reserve scoring, no new datasets, no backbone pretraining/retraining, no LSMI, no selector revival, no historical A2-S5/A2-S6A numerical changes, and no A2-S7.

## 1. Executive summary

- **Primary question 1 — simultaneous reliance–utility disagreement (L>0 and U<0):** d=32 classification: **SURVIVES_IN_ONE_NEURAL_ARCHITECTURE**; **SUPPORTED_IN_ONE_DATASET_TASK**; **MULTIPLE_PROJECTIONS**. Supported primary cells: 2/48 (architecture×projection×task); practical-both cells: 9/48. L = NLL(projection P of frozen predictor f) − NLL(f); U = NLL(retrained additive MLP ADD) − NLL(f). With `U < 0` meaning retrained additive ADD has lower NLL than frozen neural predictor f, simultaneous L>0 and `U < 0` is positive fitted reliance plus negative incremental utility of f relative to additive retraining.

- **Primary question 2 — positive projection-retraining gap G = L − U = NLL(P f) − NLL(ADD):** direct paired group inference (M=48): practical positive G in 26/48 cells; practical negative G in 0/48 cells; remaining inconclusive. G identity max absolute numerical error across all group vectors is `8.882e-16`.

- **Primary question 3 — does D4 nonlinear additive projection reduce the gap relative to D1/D3?** M=24 contrasts (per arch×task): versus D1: {'cells': 12, 'practical_gap_reduction': 7, 'practical_gap_increase': 0, 'inconclusive': 5}; versus D3: {'cells': 12, 'practical_gap_reduction': 1, 'practical_gap_increase': 1, 'inconclusive': 10}. Negative contrast means D4 has lower NLL than the comparator projection and reduces the projection gap.

- **Primary question 4 — architecture/dataset/projection dependence:** full per-cell matrices below expose dependence across CONCAT, LRTF, MIF; across four dataset-tasks; and across D1 official evaluation-reference EMAP, D2 training-reference EMAP, D3 linear additive LS, and D4 nonlinear additive distillation. Negative/inconclusive cells are retained; failure to reject is not equivalence. All diagnostics are exploratory development-only extensions.

## 2. Task 1 — Data, frozen representations, architectures, and capacity matching

| Dataset-task | Modalities | Development rows | Independent groups | K | Sealed role (unscored) |
|---|---|---|---|---|---|
| CMU-MOSI L+V | language_text_GloVe300, vision_FACET4.2_35 | 1497 | 61 | 2 | 686 rows/31 videos unscored |
| CMU-MOSI L+A | language_text_GloVe300, audio_COVAREP74 | 1497 | 61 | 2 | same official test unscored |
| Enrico | screenshot_ResNet18_512, wireframe_ResNet18_512 | 1174 | 950 | 20 | 237 screens/191 groups constructed features not extracted unscored |
| UCI HAR | accelerometer_raw_features144, gyroscope_raw_features72 | 7352 | 21 | 6 | 2947 rows/9 participants unscored |

- **Frozen representations and splits:** identical to A2-S5 raw-centered PCA representations, training-only median imputation/full-SVD PCA/(unique score standardization to unit training variance), five group-disjoint outer folds and three group-disjoint inner folds at budget 100%; outer evaluation rows never enter imputation, PCA, standardization, hyperparameter/early-stopping selection, D3 fitting, or D4 fitting.

| Cell | ADD target params | U1 | U2 | ADD | CONCAT | LRTF | MIF |
|---|---|---|---|---|---|---|---|
| d32_K2 | 2104 | 2102 (-0.10%) | 2102 (-0.10%) | 2104 (+0.00%) | 2079 (-1.19%) | 2073 (-1.47%) | 2184 (+3.80%) |
| d32_K20 | 3220 | 3200 (-0.62%) | 3200 (-0.62%) | 3220 (+0.00%) | 3250 (+0.93%) | 3235 (+0.47%) | 3347 (+3.94%) |
| d32_K6 | 2352 | 2346 (-0.26%) | 2346 (-0.26%) | 2352 (+0.00%) | 2349 (-0.13%) | 2343 (-0.38%) | 2196 (-6.63%) |
| d8_K2 | 664 | 662 (-0.30%) | 662 (-0.30%) | 664 (+0.00%) | 667 (+0.45%) | 667 (+0.45%) | 666 (+0.30%) |
| d8_K20 | 1780 | 1789 (+0.51%) | 1789 (+0.51%) | 1780 (+0.00%) | 1796 (+0.90%) | 1776 (-0.22%) | 1737 (-2.42%) |
| d8_K6 | 912 | 906 (-0.66%) | 906 (-0.66%) | 912 (+0.00%) | 903 (-0.99%) | 911 (-0.11%) | 876 (-3.95%) |

- **Capacity match:** all architectures are within 10% of the frozen ADD target budget; maximum absolute deviation is 6.63% (MIF d=32/K=6 discrete output-dimension limitation, reported). ADD uses two modality MLPs of hidden width 30; U1/U2 are capacity-matched unimodal MLPs; CONCAT is capacity-matched; LRTF/MIF wrap official MultiBench fusion classes plus linear K-logit heads.

- **Official low-rank tensor fusion (LRTF):** official `LowRankTensorFusion` from MultiBench commit `49f9be224f342de005b7f001281f33df4301eb22` (`fusions/common_fusions.py` SHA `f2ac6316...`) computes low-rank fused features; adaptation wraps value-identical official tensor attributes (`fusion_weights`, `fusion_bias`, and factor list) as registered nn.Parameters on the same official module (PyTorch 2.x otherwise leaves them unregistered, and on CUDA converts Parameters to plain Tensors via `.to(cuda:0)`), then appends a linear head. Forward math is unchanged; parity with unmodified official class with identical parameters is exact (`max_abs_diff=0.0`).

- **Official multiplicative-interaction fusion (MIF):** official `MultiplicativeInteractions2Modal(output='matrix')` from the same pinned MultiBench file, wrapped with a linear K-logit head; parity with unmodified official module is exact (`max_abs_diff=0.0`).

- **Synthetic controls (no real outcomes):** status `A2S6B_SYNTHETIC_CONTROLS_PASSED` (9/9 checks). Additive synthetic labels learned by ADD/CONCAT; XOR learned by interaction architectures while ADD remains at chance; convergence finite/decreasing; initialization-seed variation reported; preprocessing training features invariant to evaluation outliers; frozen splits group-isolated. XOR accuracy means: ADD=0.496; CONCAT=0.952; LRTF=0.968; MIF=0.945.

## 3. Task 2 — Frozen neural projections and logit gauge

All models output K logits centered to zero class mean per sample (consistent gauge; for binary K=2 centered two-logit vectors are softmax-equivalent to scalar logistic logits).

- **D1 official evaluation-reference product-marginal EMAP:** `P_D1 f(z1_i,z2_i) = mean_j f(z1_i,Z2_eval_j) + mean_k f(Z1_eval_k,z2_i) − double_mean f(Z1_eval,Z2_eval)`. Computed by exact exhaustive chunked pair averaging over all evaluation marginals (max 131072 pair rows per forward chunk); no sampling or approximation. Official Hessel–Lee `emap.py` (commit `b14bed3d...`, SHA `7596430f...`) parity on arbitrary logits and exhaustive bilinear/algebra identities verified in prior/independent controls.

- **D2 training-reference product-marginal EMAP:** identical product-marginal formula using all outer-training observations as reference marginals, evaluated on outer-evaluation inputs; exact chunked exhaustive pair averaging (no sampling/approximation). This is distinct from D1 because training and evaluation feature marginals differ; for general nonlinear neural functions it is not algebraically identical to coefficient deletion.

- **D3 joint-distribution linear additive logit projection:** ordinary least squares on `[1,Z1,Z2]` to frozen centered teacher logits using all outer-training observations only; exact linear algebra; no evaluation labels/rows.

- **D4 joint-distribution nonlinear additive logit projection:** additive architecture class identical to retrained ADD (two modality MLPs width 30, ReLU, summed logits), fit by MSE to frozen centered teacher logits on outer-training observations only using the same 4-configuration × 3-inner-fold grid and early stopping on group-balanced validation MSE to teacher logits. No labels used in D4 fitting/selection; D4 is logit distillation, distinct from supervised additive retraining (ADD).

- **Exactness and scope:** projections are restricted additive/product-marginal projections of frozen neural functions, not unrestricted functional ANOVA decompositions (Lengerich et al., AISTATS 2020). D4 gap reduction asks whether a nonlinear additive distillation approaches supervised additive retraining, not whether it recovers unrestricted main effects.

## 4. Training, optimization, initialization, and validation access

- Frozen optimizer/search: full-batch AdamW; shared grid of 4 `(learning_rate, weight_decay)` configurations `[[0.01, 0.0], [0.01, 0.0001], [0.001, 0.0], [0.001, 0.0001]]`; max 240 epochs; early-stop patience 30 on group-balanced inner-validation NLL; inner selection seed 20261223; selected configuration minimizes mean inner-fold best validation NLL; selected outer epochs = rounded mean inner-fold best epoch (>=1); outer refits from scratch at three independent initialization seeds [42, 1042, 2042] with the same preprocessing/search budget for every architecture and fold.

- Inner selection fits preprocessing on inner-training groups only and validates on held-out inner-validation groups; outer refit fits preprocessing on all budget100 outer-training groups; outer evaluation labels are never used for early stopping/selection; no evaluation rows enter training. Seeds are initialization indices, not independent replicates; group-level losses average the three initialization seeds within each independent development group before paired inference.

- Training receipt: `A2S6B_ARCHITECTURES_TRAINED` (240 selection cases, 720 outer model cases; private model count 720; all finite training losses). Projection computation receipt: `A2S6B_PROJECTIONS_COMPUTED` (480 / 480 teacher-projection cases; 480 D4 models; exact EMAP pair forwards total 7,766,486,160; max abs teacher logit parity 0.000e+00).

## 5. Task 3 — Architecture performance, reliance, utility, projection gaps, and classification

### Table 5.1 Full predictor performance at d=32, budget 100% (group-balanced NLL mean and seed SD; pooled OOF metrics averaged over 3 seeds)

| Task | Arch | Params | Group NLL | Seed SD | Obs NLL | Acc | Bal acc | Brier | ECE10 | AUROC/OVR | AP/OVR |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CMU-MOSI L+V | U1 | 2102 | +0.5619 | 0.0040 | +0.5656 | +0.7101 | +0.7081 | +0.3785 | +0.0204 | +0.7845 | +0.8031 |
| CMU-MOSI L+V | U2 | 2102 | +0.7057 | 0.0074 | +0.7057 | +0.5048 | +0.4899 | +0.5118 | +0.0663 | +0.4970 | +0.5386 |
| CMU-MOSI L+V | ADD | 2104 | +0.6402 | 0.0081 | +0.6483 | +0.6161 | +0.6105 | +0.4565 | +0.0266 | +0.6663 | +0.6980 |
| CMU-MOSI L+V | CONCAT | 2079 | +0.6598 | 0.0013 | +0.6709 | +0.5983 | +0.5903 | +0.4752 | +0.0630 | +0.6416 | +0.6748 |
| CMU-MOSI L+V | LRTF | 2073 | +0.7028 | 0.0113 | +0.7024 | +0.5284 | +0.5122 | +0.5060 | +0.0386 | +0.5358 | +0.5785 |
| CMU-MOSI L+V | MIF | 2184 | +1.5457 | 0.7731 | +1.5583 | +0.4928 | +0.4924 | +0.7547 | +0.3179 | +0.4896 | +0.5385 |
| CMU-MOSI L+A | U1 | 2102 | +0.5553 | 0.0033 | +0.5594 | +0.7174 | +0.7150 | +0.3741 | +0.0216 | +0.7897 | +0.8117 |
| CMU-MOSI L+A | U2 | 2102 | +0.7078 | 0.0043 | +0.7061 | +0.5106 | +0.4978 | +0.5124 | +0.0530 | +0.4835 | +0.5248 |
| CMU-MOSI L+A | ADD | 2104 | +0.6274 | 0.0121 | +0.6178 | +0.6524 | +0.6495 | +0.4287 | +0.0213 | +0.7155 | +0.7457 |
| CMU-MOSI L+A | CONCAT | 2079 | +0.6365 | 0.0049 | +0.6249 | +0.6538 | +0.6506 | +0.4345 | +0.0261 | +0.7073 | +0.7371 |
| CMU-MOSI L+A | LRTF | 2073 | +0.6965 | 0.0090 | +0.6955 | +0.5411 | +0.5258 | +0.5001 | +0.0323 | +0.5537 | +0.5998 |
| CMU-MOSI L+A | MIF | 2184 | +1.3955 | 0.7161 | +1.3911 | +0.5150 | +0.5147 | +0.6987 | +0.2723 | +0.5138 | +0.5501 |
| Enrico | U1 | 3200 | +2.0188 | 0.0134 | +2.0022 | +0.3998 | +0.2296 | +0.7511 | +0.0274 | +0.7738 | +0.2601 |
| Enrico | U2 | 3200 | +1.9954 | 0.0124 | +1.9581 | +0.4336 | +0.2500 | +0.7296 | +0.0366 | +0.8050 | +0.2699 |
| Enrico | ADD | 3220 | +1.8484 | 0.0100 | +1.8137 | +0.4648 | +0.2889 | +0.6872 | +0.0303 | +0.8241 | +0.3297 |
| Enrico | CONCAT | 3250 | +1.8609 | 0.0212 | +1.8270 | +0.4688 | +0.2862 | +0.6898 | +0.0309 | +0.8156 | +0.3215 |
| Enrico | LRTF | 3235 | +2.3368 | 0.0069 | +2.3221 | +0.3444 | +0.2022 | +0.8019 | +0.0546 | +0.7253 | +0.2152 |
| Enrico | MIF | 3347 | +3.2067 | 0.1488 | +3.2128 | +0.1965 | +0.1128 | +0.9385 | +0.1398 | +0.6214 | +0.1153 |
| UCI HAR | U1 | 2346 | +0.3791 | 0.0063 | +0.3753 | +0.8861 | +0.8847 | +0.1758 | +0.0225 | +0.9789 | +0.9123 |
| UCI HAR | U2 | 2346 | +0.6818 | 0.0039 | +0.6825 | +0.7298 | +0.7365 | +0.3780 | +0.0255 | +0.9474 | +0.7898 |
| UCI HAR | ADD | 2352 | +0.2393 | 0.0064 | +0.2346 | +0.9205 | +0.9189 | +0.1222 | +0.0127 | +0.9921 | +0.9644 |
| UCI HAR | CONCAT | 2349 | +0.2904 | 0.0137 | +0.2848 | +0.9109 | +0.9088 | +0.1397 | +0.0174 | +0.9878 | +0.9487 |
| UCI HAR | LRTF | 2343 | +0.4031 | 0.0225 | +0.3968 | +0.8882 | +0.8857 | +0.1721 | +0.0190 | +0.9813 | +0.9363 |
| UCI HAR | MIF | 2196 | +1.1874 | 0.1880 | +1.1746 | +0.6684 | +0.6677 | +0.4724 | +0.0380 | +0.9041 | +0.6949 |

### Table 5.2 Primary simultaneous directional-disagreement matrix (d=32, M=96 Bonferroni adjusted 95% CIs)

| Task | Arch f | P | L | L adj 95% CI | U | U adj 95% CI | Simultaneous L>0 & U<0 | Practical both L≥.005 & U≤−.005 | Directional decision | G | G adj 95% CI (M=48) | G decision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CMU-MOSI L+V | CONCAT | D1 | -0.0067 | [-0.0136, +0.0002] | -0.0196 | [-0.0557, +0.0166] | no | no | NOT_SUPPORTED_SIMULTANEOUS | +0.0129 | [-0.0187, +0.0445] | INCONCLUSIVE |
| CMU-MOSI L+V | CONCAT | D2 | -0.0060 | [-0.0129, +0.0009] | -0.0196 | [-0.0557, +0.0166] | no | no | NOT_SUPPORTED_SIMULTANEOUS | +0.0135 | [-0.0174, +0.0445] | INCONCLUSIVE |
| CMU-MOSI L+V | CONCAT | D3 | -0.0106 | [-0.0268, +0.0056] | -0.0196 | [-0.0557, +0.0166] | no | no | NOT_SUPPORTED_SIMULTANEOUS | +0.0090 | [-0.0260, +0.0439] | INCONCLUSIVE |
| CMU-MOSI L+V | CONCAT | D4 | -0.0137 | [-0.0306, +0.0032] | -0.0196 | [-0.0557, +0.0166] | no | no | NOT_SUPPORTED_SIMULTANEOUS | +0.0059 | [-0.0211, +0.0328] | INCONCLUSIVE |
| CMU-MOSI L+V | LRTF | D1 | -0.0218 | [-0.0396, -0.0041] | -0.0625 | [-0.1097, -0.0153] | no | no | NOT_SUPPORTED_SIMULTANEOUS | +0.0407 | [-0.0004, +0.0818] | INCONCLUSIVE |
| CMU-MOSI L+V | LRTF | D2 | -0.0213 | [-0.0396, -0.0030] | -0.0625 | [-0.1097, -0.0153] | no | no | NOT_SUPPORTED_SIMULTANEOUS | +0.0412 | [+0.0021, +0.0803] | PRACTICAL_PROJECTION_GAP_POSITIVE |
| CMU-MOSI L+V | LRTF | D3 | -0.0366 | [-0.0603, -0.0130] | -0.0625 | [-0.1097, -0.0153] | no | no | NOT_SUPPORTED_SIMULTANEOUS | +0.0259 | [-0.0113, +0.0631] | INCONCLUSIVE |
| CMU-MOSI L+V | LRTF | D4 | -0.0340 | [-0.0581, -0.0099] | -0.0625 | [-0.1097, -0.0153] | no | no | NOT_SUPPORTED_SIMULTANEOUS | +0.0286 | [-0.0077, +0.0648] | INCONCLUSIVE |
| CMU-MOSI L+V | MIF | D1 | -0.6000 | [-0.7660, -0.4341] | -0.9054 | [-1.1098, -0.7010] | no | no | NOT_SUPPORTED_SIMULTANEOUS | +0.3054 | [+0.1972, +0.4135] | PRACTICAL_PROJECTION_GAP_POSITIVE |
| CMU-MOSI L+V | MIF | D2 | -0.6510 | [-0.8219, -0.4802] | -0.9054 | [-1.1098, -0.7010] | no | no | NOT_SUPPORTED_SIMULTANEOUS | +0.2544 | [+0.1511, +0.3576] | PRACTICAL_PROJECTION_GAP_POSITIVE |
| CMU-MOSI L+V | MIF | D3 | -0.7539 | [-0.9448, -0.5630] | -0.9054 | [-1.1098, -0.7010] | no | no | NOT_SUPPORTED_SIMULTANEOUS | +0.1515 | [+0.0455, +0.2575] | PRACTICAL_PROJECTION_GAP_POSITIVE |
| CMU-MOSI L+V | MIF | D4 | -0.7788 | [-0.9610, -0.5967] | -0.9054 | [-1.1098, -0.7010] | no | no | NOT_SUPPORTED_SIMULTANEOUS | +0.1266 | [+0.0452, +0.2079] | PRACTICAL_PROJECTION_GAP_POSITIVE |
| CMU-MOSI L+A | CONCAT | D1 | -0.0037 | [-0.0097, +0.0022] | -0.0091 | [-0.0306, +0.0124] | no | no | NOT_SUPPORTED_SIMULTANEOUS | +0.0054 | [-0.0139, +0.0247] | INCONCLUSIVE |
| CMU-MOSI L+A | CONCAT | D2 | -0.0054 | [-0.0121, +0.0013] | -0.0091 | [-0.0306, +0.0124] | no | no | NOT_SUPPORTED_SIMULTANEOUS | +0.0037 | [-0.0152, +0.0226] | INCONCLUSIVE |
| CMU-MOSI L+A | CONCAT | D3 | -0.0102 | [-0.0253, +0.0048] | -0.0091 | [-0.0306, +0.0124] | no | no | NOT_SUPPORTED_SIMULTANEOUS | -0.0011 | [-0.0201, +0.0178] | INCONCLUSIVE |
| CMU-MOSI L+A | CONCAT | D4 | -0.0108 | [-0.0260, +0.0044] | -0.0091 | [-0.0306, +0.0124] | no | no | NOT_SUPPORTED_SIMULTANEOUS | -0.0017 | [-0.0188, +0.0154] | INCONCLUSIVE |
| CMU-MOSI L+A | LRTF | D1 | -0.0200 | [-0.0402, +0.0001] | -0.0692 | [-0.1209, -0.0175] | no | no | NOT_SUPPORTED_SIMULTANEOUS | +0.0491 | [+0.0032, +0.0950] | PRACTICAL_PROJECTION_GAP_POSITIVE |
| CMU-MOSI L+A | LRTF | D2 | -0.0179 | [-0.0398, +0.0041] | -0.0692 | [-0.1209, -0.0175] | no | no | NOT_SUPPORTED_SIMULTANEOUS | +0.0513 | [+0.0055, +0.0971] | PRACTICAL_PROJECTION_GAP_POSITIVE |
| CMU-MOSI L+A | LRTF | D3 | -0.0449 | [-0.0730, -0.0168] | -0.0692 | [-0.1209, -0.0175] | no | no | NOT_SUPPORTED_SIMULTANEOUS | +0.0243 | [-0.0171, +0.0656] | INCONCLUSIVE |
| CMU-MOSI L+A | LRTF | D4 | -0.0369 | [-0.0653, -0.0085] | -0.0692 | [-0.1209, -0.0175] | no | no | NOT_SUPPORTED_SIMULTANEOUS | +0.0323 | [-0.0103, +0.0748] | INCONCLUSIVE |
| CMU-MOSI L+A | MIF | D1 | -0.4652 | [-0.5987, -0.3317] | -0.7681 | [-0.9468, -0.5894] | no | no | NOT_SUPPORTED_SIMULTANEOUS | +0.3029 | [+0.2000, +0.4059] | PRACTICAL_PROJECTION_GAP_POSITIVE |
| CMU-MOSI L+A | MIF | D2 | -0.5322 | [-0.6713, -0.3931] | -0.7681 | [-0.9468, -0.5894] | no | no | NOT_SUPPORTED_SIMULTANEOUS | +0.2359 | [+0.1427, +0.3291] | PRACTICAL_PROJECTION_GAP_POSITIVE |
| CMU-MOSI L+A | MIF | D3 | -0.6674 | [-0.8264, -0.5084] | -0.7681 | [-0.9468, -0.5894] | no | no | NOT_SUPPORTED_SIMULTANEOUS | +0.1007 | [+0.0330, +0.1685] | PRACTICAL_PROJECTION_GAP_POSITIVE |
| CMU-MOSI L+A | MIF | D4 | -0.6826 | [-0.8512, -0.5140] | -0.7681 | [-0.9468, -0.5894] | no | no | NOT_SUPPORTED_SIMULTANEOUS | +0.0855 | [+0.0369, +0.1342] | PRACTICAL_PROJECTION_GAP_POSITIVE |
| Enrico | CONCAT | D1 | -0.0011 | [-0.0183, +0.0160] | -0.0125 | [-0.0538, +0.0288] | no | no | NOT_SUPPORTED_SIMULTANEOUS | +0.0114 | [-0.0258, +0.0485] | INCONCLUSIVE |
| Enrico | CONCAT | D2 | -0.0015 | [-0.0189, +0.0158] | -0.0125 | [-0.0538, +0.0288] | no | no | NOT_SUPPORTED_SIMULTANEOUS | +0.0110 | [-0.0260, +0.0479] | INCONCLUSIVE |
| Enrico | CONCAT | D3 | +0.0069 | [-0.0198, +0.0337] | -0.0125 | [-0.0538, +0.0288] | no | yes | NOT_SUPPORTED_SIMULTANEOUS | +0.0194 | [-0.0197, +0.0585] | INCONCLUSIVE |
| Enrico | CONCAT | D4 | -0.0086 | [-0.0311, +0.0140] | -0.0125 | [-0.0538, +0.0288] | no | no | NOT_SUPPORTED_SIMULTANEOUS | +0.0039 | [-0.0332, +0.0411] | INCONCLUSIVE |
| Enrico | LRTF | D1 | +0.2129 | [+0.1280, +0.2979] | -0.4884 | [-0.5807, -0.3961] | yes | yes | SIMULTANEOUS_STATISTICAL_AND_PRACTICAL_SUPPORT | +0.7014 | [+0.5994, +0.8033] | PRACTICAL_PROJECTION_GAP_POSITIVE |
| Enrico | LRTF | D2 | +0.2079 | [+0.1230, +0.2928] | -0.4884 | [-0.5807, -0.3961] | yes | yes | SIMULTANEOUS_STATISTICAL_AND_PRACTICAL_SUPPORT | +0.6964 | [+0.5952, +0.7975] | PRACTICAL_PROJECTION_GAP_POSITIVE |
| Enrico | LRTF | D3 | -0.1569 | [-0.2314, -0.0824] | -0.4884 | [-0.5807, -0.3961] | no | no | NOT_SUPPORTED_SIMULTANEOUS | +0.3315 | [+0.2543, +0.4088] | PRACTICAL_PROJECTION_GAP_POSITIVE |
| Enrico | LRTF | D4 | -0.0473 | [-0.1232, +0.0286] | -0.4884 | [-0.5807, -0.3961] | no | no | NOT_SUPPORTED_SIMULTANEOUS | +0.4411 | [+0.3561, +0.5261] | PRACTICAL_PROJECTION_GAP_POSITIVE |
| Enrico | MIF | D1 | -0.2201 | [-0.3698, -0.0705] | -1.3583 | [-1.5106, -1.2060] | no | no | NOT_SUPPORTED_SIMULTANEOUS | +1.1382 | [+1.0205, +1.2558] | PRACTICAL_PROJECTION_GAP_POSITIVE |
| Enrico | MIF | D2 | -0.2319 | [-0.3817, -0.0821] | -1.3583 | [-1.5106, -1.2060] | no | no | NOT_SUPPORTED_SIMULTANEOUS | +1.1264 | [+1.0090, +1.2438] | PRACTICAL_PROJECTION_GAP_POSITIVE |
| Enrico | MIF | D3 | -0.5358 | [-0.6796, -0.3919] | -1.3583 | [-1.5106, -1.2060] | no | no | NOT_SUPPORTED_SIMULTANEOUS | +0.8226 | [+0.7238, +0.9213] | PRACTICAL_PROJECTION_GAP_POSITIVE |
| Enrico | MIF | D4 | -0.5437 | [-0.6863, -0.4011] | -1.3583 | [-1.5106, -1.2060] | no | no | NOT_SUPPORTED_SIMULTANEOUS | +0.8146 | [+0.7169, +0.9123] | PRACTICAL_PROJECTION_GAP_POSITIVE |
| UCI HAR | CONCAT | D1 | +0.0082 | [-0.0201, +0.0365] | -0.0511 | [-0.1251, +0.0229] | no | yes | NOT_SUPPORTED_SIMULTANEOUS | +0.0593 | [+0.0003, +0.1183] | PRACTICAL_PROJECTION_GAP_POSITIVE |
| UCI HAR | CONCAT | D2 | +0.0060 | [-0.0205, +0.0325] | -0.0511 | [-0.1251, +0.0229] | no | yes | NOT_SUPPORTED_SIMULTANEOUS | +0.0571 | [-0.0016, +0.1158] | INCONCLUSIVE |
| UCI HAR | CONCAT | D3 | +0.0030 | [-0.0198, +0.0258] | -0.0511 | [-0.1251, +0.0229] | no | no | NOT_SUPPORTED_SIMULTANEOUS | +0.0541 | [-0.0071, +0.1153] | INCONCLUSIVE |
| UCI HAR | CONCAT | D4 | -0.0094 | [-0.0247, +0.0059] | -0.0511 | [-0.1251, +0.0229] | no | no | NOT_SUPPORTED_SIMULTANEOUS | +0.0417 | [-0.0370, +0.1204] | INCONCLUSIVE |
| UCI HAR | LRTF | D1 | +0.4156 | [+0.1649, +0.6663] | -0.1638 | [-0.3295, +0.0020] | no | yes | NOT_SUPPORTED_SIMULTANEOUS | +0.5793 | [+0.4254, +0.7332] | PRACTICAL_PROJECTION_GAP_POSITIVE |
| UCI HAR | LRTF | D2 | +0.3905 | [+0.1789, +0.6020] | -0.1638 | [-0.3295, +0.0020] | no | yes | NOT_SUPPORTED_SIMULTANEOUS | +0.5542 | [+0.4359, +0.6725] | PRACTICAL_PROJECTION_GAP_POSITIVE |
| UCI HAR | LRTF | D3 | -0.0619 | [-0.2325, +0.1087] | -0.1638 | [-0.3295, +0.0020] | no | no | NOT_SUPPORTED_SIMULTANEOUS | +0.1018 | [-0.0119, +0.2156] | INCONCLUSIVE |
| UCI HAR | LRTF | D4 | -0.1085 | [-0.2777, +0.0607] | -0.1638 | [-0.3295, +0.0020] | no | no | NOT_SUPPORTED_SIMULTANEOUS | +0.0552 | [-0.0135, +0.1240] | INCONCLUSIVE |
| UCI HAR | MIF | D1 | +0.2425 | [-0.1525, +0.6376] | -0.9481 | [-1.2867, -0.6096] | no | yes | NOT_SUPPORTED_SIMULTANEOUS | +1.1906 | [+0.9996, +1.3817] | PRACTICAL_PROJECTION_GAP_POSITIVE |
| UCI HAR | MIF | D2 | +0.2014 | [-0.1858, +0.5886] | -0.9481 | [-1.2867, -0.6096] | no | yes | NOT_SUPPORTED_SIMULTANEOUS | +1.1495 | [+0.9934, +1.3056] | PRACTICAL_PROJECTION_GAP_POSITIVE |
| UCI HAR | MIF | D3 | -0.3038 | [-0.5593, -0.0484] | -0.9481 | [-1.2867, -0.6096] | no | no | NOT_SUPPORTED_SIMULTANEOUS | +0.6443 | [+0.4776, +0.8109] | PRACTICAL_PROJECTION_GAP_POSITIVE |
| UCI HAR | MIF | D4 | -0.4559 | [-0.7040, -0.2078] | -0.9481 | [-1.2867, -0.6096] | no | no | NOT_SUPPORTED_SIMULTANEOUS | +0.4922 | [+0.3624, +0.6221] | PRACTICAL_PROJECTION_GAP_POSITIVE |

L = NLL(P f) − NLL(f); U = NLL(ADD_retrained) − NLL(f); G = NLL(P f) − NLL(ADD_retrained) = L − U. Negative U means retrained additive ADD performs better than f. Positive L means the projection worsens NLL relative to f. Positive G is a positive projection–retraining gap (retrained additive better than projection); negative G means the projection is better than retrained additive.

### Table 5.3 G projection-gap summary counts

| Arch | Projection | Practically positive G (of 4 tasks) | Practically negative G | Inconclusive |
|---|---|---|---|---|
| CONCAT | D1 | 1 | 0 | 3 |
| CONCAT | D2 | 0 | 0 | 4 |
| CONCAT | D3 | 0 | 0 | 4 |
| CONCAT | D4 | 0 | 0 | 4 |
| LRTF | D1 | 3 | 0 | 1 |
| LRTF | D2 | 4 | 0 | 0 |
| LRTF | D3 | 1 | 0 | 3 |
| LRTF | D4 | 1 | 0 | 3 |
| MIF | D1 | 4 | 0 | 0 |
| MIF | D2 | 4 | 0 | 0 |
| MIF | D3 | 4 | 0 | 0 |
| MIF | D4 | 4 | 0 | 0 |

### Table 5.4 D4 nonlinear additive projection gap contrasts (d=32, M=24 adjusted 95% CIs)

| Task | Arch | Contrast | Mean ΔG | Adj 95% CI | Decision |
|---|---|---|---|---|---|
| CMU-MOSI L+V | CONCAT | D4−D1 | -0.0070 | [-0.0190, +0.0050] | INCONCLUSIVE |
| CMU-MOSI L+V | CONCAT | D4−D3 | -0.0031 | [-0.0224, +0.0162] | INCONCLUSIVE |
| CMU-MOSI L+V | LRTF | D4−D1 | -0.0121 | [-0.0262, +0.0019] | INCONCLUSIVE |
| CMU-MOSI L+V | LRTF | D4−D3 | +0.0027 | [-0.0077, +0.0130] | INCONCLUSIVE |
| CMU-MOSI L+V | MIF | D4−D1 | -0.1788 | [-0.2545, -0.1031] | D4_PRACTICAL_GAP_REDUCTION |
| CMU-MOSI L+V | MIF | D4−D3 | -0.0249 | [-0.0795, +0.0296] | INCONCLUSIVE |
| CMU-MOSI L+A | CONCAT | D4−D1 | -0.0070 | [-0.0188, +0.0047] | INCONCLUSIVE |
| CMU-MOSI L+A | CONCAT | D4−D3 | -0.0005 | [-0.0157, +0.0147] | INCONCLUSIVE |
| CMU-MOSI L+A | LRTF | D4−D1 | -0.0169 | [-0.0300, -0.0037] | D4_PRACTICAL_GAP_REDUCTION |
| CMU-MOSI L+A | LRTF | D4−D3 | +0.0080 | [-0.0007, +0.0167] | INCONCLUSIVE |
| CMU-MOSI L+A | MIF | D4−D1 | -0.2174 | [-0.3040, -0.1308] | D4_PRACTICAL_GAP_REDUCTION |
| CMU-MOSI L+A | MIF | D4−D3 | -0.0152 | [-0.0596, +0.0292] | INCONCLUSIVE |
| Enrico | CONCAT | D4−D1 | -0.0074 | [-0.0242, +0.0093] | INCONCLUSIVE |
| Enrico | CONCAT | D4−D3 | -0.0155 | [-0.0370, +0.0060] | INCONCLUSIVE |
| Enrico | LRTF | D4−D1 | -0.2603 | [-0.3169, -0.2037] | D4_PRACTICAL_GAP_REDUCTION |
| Enrico | LRTF | D4−D3 | +0.1096 | [+0.0772, +0.1420] | D4_PRACTICAL_GAP_INCREASE |
| Enrico | MIF | D4−D1 | -0.3236 | [-0.3939, -0.2532] | D4_PRACTICAL_GAP_REDUCTION |
| Enrico | MIF | D4−D3 | -0.0080 | [-0.0434, +0.0274] | INCONCLUSIVE |
| UCI HAR | CONCAT | D4−D1 | -0.0176 | [-0.0454, +0.0103] | INCONCLUSIVE |
| UCI HAR | CONCAT | D4−D3 | -0.0124 | [-0.0359, +0.0111] | INCONCLUSIVE |
| UCI HAR | LRTF | D4−D1 | -0.5241 | [-0.6977, -0.3505] | D4_PRACTICAL_GAP_REDUCTION |
| UCI HAR | LRTF | D4−D3 | -0.0466 | [-0.1107, +0.0175] | INCONCLUSIVE |
| UCI HAR | MIF | D4−D1 | -0.6984 | [-0.9379, -0.4590] | D4_PRACTICAL_GAP_REDUCTION |
| UCI HAR | MIF | D4−D3 | -0.1520 | [-0.2248, -0.0793] | D4_PRACTICAL_GAP_REDUCTION |

Negative contrast means D4 has lower NLL than the comparator projection (reduces projection–retraining gap); positive means D4 is worse; 0/inconclusive retained.

### Table 5.5 Primary classification by architecture, task, and projection (d=32)

| Grouping | Name | Supported cells | Tasks supported | Architectures/projections supported |
|---|---|---|---|---|
| Architecture | CONCAT | 0/16 | none | none |
| Architecture | LRTF | 2/16 | enrico_sw | D1,D2 |
| Architecture | MIF | 0/16 | none | none |
| Task | CMU-MOSI L+V | 0/12 (practical 0) | none | none |
| Task | CMU-MOSI L+A | 0/12 (practical 0) | none | none |
| Task | Enrico | 2/12 (practical 3) | LRTF | D1,D2 |
| Task | UCI HAR | 0/12 (practical 6) | none | none |
| Projection | D1 | 1/12 | enrico_sw | LRTF |
| Projection | D2 | 1/12 | enrico_sw | LRTF |
| Projection | D3 | 0/12 | none | none |
| Projection | D4 | 0/12 | none | none |

**Architecture-survival label:** `SURVIVES_IN_ONE_NEURAL_ARCHITECTURE`; **dataset-transfer label:** `SUPPORTED_IN_ONE_DATASET_TASK`; **projection-survival label:** `MULTIPLE_PROJECTIONS`.

## 6. Sensitivity analysis d=8 (exploratory, not primary)

- d=8 classifications: architecture **SURVIVES_IN_TWO_OF_THREE_NEURAL_ARCHITECTURES**, dataset **SUPPORTED_IN_MULTIPLE_DATASET_TASKS**, projection **MULTIPLE_PROJECTIONS**; supported cells 8/48; G practical-positive cells 21/48; D4 contrast counts vs D1: {'cells': 12, 'practical_gap_reduction': 5, 'practical_gap_increase': 0, 'inconclusive': 7}; vs D3: {'cells': 12, 'practical_gap_reduction': 3, 'practical_gap_increase': 0, 'inconclusive': 9}.

| Task | Arch | P | L | L adj 95% CI | U | U adj 95% CI | Simultaneous | Practical both |
|---|---|---|---|---|---|---|---|---|
| CMU-MOSI L+V | CONCAT | D1 | -0.0007 | [-0.0094, +0.0081] | -0.0077 | [-0.0412, +0.0257] | no | no |
| CMU-MOSI L+V | CONCAT | D2 | -0.0017 | [-0.0102, +0.0068] | -0.0077 | [-0.0412, +0.0257] | no | no |
| CMU-MOSI L+V | CONCAT | D3 | +0.0071 | [-0.0077, +0.0219] | -0.0077 | [-0.0412, +0.0257] | no | yes |
| CMU-MOSI L+V | CONCAT | D4 | -0.0020 | [-0.0115, +0.0076] | -0.0077 | [-0.0412, +0.0257] | no | no |
| CMU-MOSI L+V | LRTF | D1 | -0.0096 | [-0.0263, +0.0070] | -0.0266 | [-0.0792, +0.0259] | no | no |
| CMU-MOSI L+V | LRTF | D2 | -0.0118 | [-0.0298, +0.0062] | -0.0266 | [-0.0792, +0.0259] | no | no |
| CMU-MOSI L+V | LRTF | D3 | -0.0139 | [-0.0325, +0.0046] | -0.0266 | [-0.0792, +0.0259] | no | no |
| CMU-MOSI L+V | LRTF | D4 | -0.0150 | [-0.0342, +0.0042] | -0.0266 | [-0.0792, +0.0259] | no | no |
| CMU-MOSI L+V | MIF | D1 | -0.0332 | [-0.0651, -0.0013] | -0.1230 | [-0.1851, -0.0610] | no | no |
| CMU-MOSI L+V | MIF | D2 | -0.0407 | [-0.0733, -0.0080] | -0.1230 | [-0.1851, -0.0610] | no | no |
| CMU-MOSI L+V | MIF | D3 | -0.0558 | [-0.0920, -0.0196] | -0.1230 | [-0.1851, -0.0610] | no | no |
| CMU-MOSI L+V | MIF | D4 | -0.0589 | [-0.0947, -0.0231] | -0.1230 | [-0.1851, -0.0610] | no | no |
| CMU-MOSI L+A | CONCAT | D1 | -0.0014 | [-0.0064, +0.0036] | +0.0066 | [-0.0161, +0.0294] | no | no |
| CMU-MOSI L+A | CONCAT | D2 | -0.0016 | [-0.0076, +0.0043] | +0.0066 | [-0.0161, +0.0294] | no | no |
| CMU-MOSI L+A | CONCAT | D3 | +0.0009 | [-0.0094, +0.0112] | +0.0066 | [-0.0161, +0.0294] | no | no |
| CMU-MOSI L+A | CONCAT | D4 | -0.0006 | [-0.0070, +0.0057] | +0.0066 | [-0.0161, +0.0294] | no | no |
| CMU-MOSI L+A | LRTF | D1 | -0.0105 | [-0.0278, +0.0068] | -0.0064 | [-0.0474, +0.0345] | no | no |
| CMU-MOSI L+A | LRTF | D2 | -0.0095 | [-0.0291, +0.0101] | -0.0064 | [-0.0474, +0.0345] | no | no |
| CMU-MOSI L+A | LRTF | D3 | -0.0116 | [-0.0302, +0.0071] | -0.0064 | [-0.0474, +0.0345] | no | no |
| CMU-MOSI L+A | LRTF | D4 | -0.0095 | [-0.0296, +0.0107] | -0.0064 | [-0.0474, +0.0345] | no | no |
| CMU-MOSI L+A | MIF | D1 | -0.0378 | [-0.0740, -0.0015] | -0.1079 | [-0.1851, -0.0307] | no | no |
| CMU-MOSI L+A | MIF | D2 | -0.0385 | [-0.0792, +0.0023] | -0.1079 | [-0.1851, -0.0307] | no | no |
| CMU-MOSI L+A | MIF | D3 | -0.0512 | [-0.0891, -0.0133] | -0.1079 | [-0.1851, -0.0307] | no | no |
| CMU-MOSI L+A | MIF | D4 | -0.0507 | [-0.0917, -0.0097] | -0.1079 | [-0.1851, -0.0307] | no | no |
| Enrico | CONCAT | D1 | +0.0062 | [-0.0118, +0.0242] | +0.0010 | [-0.0279, +0.0299] | no | no |
| Enrico | CONCAT | D2 | +0.0061 | [-0.0120, +0.0242] | +0.0010 | [-0.0279, +0.0299] | no | no |
| Enrico | CONCAT | D3 | +0.0315 | [-0.0002, +0.0632] | +0.0010 | [-0.0279, +0.0299] | no | no |
| Enrico | CONCAT | D4 | +0.0034 | [-0.0126, +0.0193] | +0.0010 | [-0.0279, +0.0299] | no | no |
| Enrico | LRTF | D1 | +0.0434 | [-0.0449, +0.1316] | -0.1108 | [-0.1803, -0.0413] | no | yes |
| Enrico | LRTF | D2 | +0.0398 | [-0.0485, +0.1281] | -0.1108 | [-0.1803, -0.0413] | no | yes |
| Enrico | LRTF | D3 | -0.0036 | [-0.0863, +0.0790] | -0.1108 | [-0.1803, -0.0413] | no | no |
| Enrico | LRTF | D4 | -0.0215 | [-0.0872, +0.0442] | -0.1108 | [-0.1803, -0.0413] | no | no |
| Enrico | MIF | D1 | +0.1035 | [+0.0238, +0.1832] | -0.1772 | [-0.2460, -0.1084] | yes | yes |
| Enrico | MIF | D2 | +0.1015 | [+0.0219, +0.1810] | -0.1772 | [-0.2460, -0.1084] | yes | yes |
| Enrico | MIF | D3 | -0.0025 | [-0.0745, +0.0695] | -0.1772 | [-0.2460, -0.1084] | no | no |
| Enrico | MIF | D4 | -0.0380 | [-0.0973, +0.0213] | -0.1772 | [-0.2460, -0.1084] | no | no |
| UCI HAR | CONCAT | D1 | +0.0089 | [-0.0244, +0.0422] | -0.0075 | [-0.0413, +0.0262] | no | yes |
| UCI HAR | CONCAT | D2 | +0.0058 | [-0.0275, +0.0391] | -0.0075 | [-0.0413, +0.0262] | no | yes |
| UCI HAR | CONCAT | D3 | +0.0359 | [-0.0122, +0.0840] | -0.0075 | [-0.0413, +0.0262] | no | yes |
| UCI HAR | CONCAT | D4 | +0.0043 | [-0.0146, +0.0232] | -0.0075 | [-0.0413, +0.0262] | no | no |
| UCI HAR | LRTF | D1 | +0.2590 | [+0.1689, +0.3491] | -0.1013 | [-0.1754, -0.0271] | yes | yes |
| UCI HAR | LRTF | D2 | +0.2161 | [+0.1198, +0.3124] | -0.1013 | [-0.1754, -0.0271] | yes | yes |
| UCI HAR | LRTF | D3 | +0.1422 | [+0.0425, +0.2420] | -0.1013 | [-0.1754, -0.0271] | yes | yes |
| UCI HAR | LRTF | D4 | -0.0177 | [-0.0688, +0.0335] | -0.1013 | [-0.1754, -0.0271] | no | no |
| UCI HAR | MIF | D1 | +0.1800 | [+0.0548, +0.3052] | -0.1235 | [-0.2103, -0.0366] | yes | yes |
| UCI HAR | MIF | D2 | +0.1613 | [+0.0301, +0.2924] | -0.1235 | [-0.2103, -0.0366] | yes | yes |
| UCI HAR | MIF | D3 | +0.0905 | [+0.0027, +0.1782] | -0.1235 | [-0.2103, -0.0366] | yes | yes |
| UCI HAR | MIF | D4 | -0.0444 | [-0.0998, +0.0110] | -0.1235 | [-0.2103, -0.0366] | no | no |

## 7. Projection reconstruction error, cross-pair support, and training-only modality dependence

### Table 7.1 Evaluation-set projection reconstruction error at d=32 (RMS and max-abs logit error vs frozen teacher)

| Task | Arch | Projection | RMS logit error | Mean max-abs logit error | Relative RMS |
|---|---|---|---|---|---|
| CMU-MOSI L+V | ADD | D1 | +0.00000 | +0.00000 | +0.0000 |
| CMU-MOSI L+V | ADD | D2 | +0.00000 | +0.00000 | +0.0000 |
| CMU-MOSI L+V | ADD | D3 | +0.18820 | +0.64774 | +0.4640 |
| CMU-MOSI L+V | ADD | D4 | +0.05233 | +0.18046 | +0.1258 |
| CMU-MOSI L+V | CONCAT | D1 | +0.09451 | +0.41139 | +0.1926 |
| CMU-MOSI L+V | CONCAT | D2 | +0.09786 | +0.41293 | +0.1998 |
| CMU-MOSI L+V | CONCAT | D3 | +0.16116 | +0.56172 | +0.3325 |
| CMU-MOSI L+V | CONCAT | D4 | +0.16019 | +0.59668 | +0.3303 |
| CMU-MOSI L+V | LRTF | D1 | +0.15204 | +0.72110 | +0.7798 |
| CMU-MOSI L+V | LRTF | D2 | +0.15834 | +0.77918 | +0.8167 |
| CMU-MOSI L+V | LRTF | D3 | +0.18581 | +0.96466 | +0.9603 |
| CMU-MOSI L+V | LRTF | D4 | +0.20597 | +0.94429 | +1.1133 |
| CMU-MOSI L+V | MIF | D1 | +1.51627 | +7.22601 | +0.8613 |
| CMU-MOSI L+V | MIF | D2 | +1.59564 | +7.91365 | +0.9088 |
| CMU-MOSI L+V | MIF | D3 | +1.69106 | +8.10193 | +0.9679 |
| CMU-MOSI L+V | MIF | D4 | +1.67902 | +8.02810 | +0.9636 |
| CMU-MOSI L+A | ADD | D1 | +0.00000 | +0.00000 | +0.0000 |
| CMU-MOSI L+A | ADD | D2 | +0.00000 | +0.00000 | +0.0000 |
| CMU-MOSI L+A | ADD | D3 | +0.16520 | +0.63846 | +0.3466 |
| CMU-MOSI L+A | ADD | D4 | +0.05131 | +0.18721 | +0.1066 |
| CMU-MOSI L+A | CONCAT | D1 | +0.10551 | +0.40773 | +0.1996 |
| CMU-MOSI L+A | CONCAT | D2 | +0.10937 | +0.40336 | +0.2074 |
| CMU-MOSI L+A | CONCAT | D3 | +0.17202 | +0.63225 | +0.3245 |
| CMU-MOSI L+A | CONCAT | D4 | +0.17159 | +0.61965 | +0.3225 |
| CMU-MOSI L+A | LRTF | D1 | +0.17583 | +0.95751 | +0.7864 |
| CMU-MOSI L+A | LRTF | D2 | +0.18290 | +0.98594 | +0.8154 |
| CMU-MOSI L+A | LRTF | D3 | +0.21435 | +1.04266 | +0.9628 |
| CMU-MOSI L+A | LRTF | D4 | +0.22958 | +1.06185 | +1.0717 |
| CMU-MOSI L+A | MIF | D1 | +1.36521 | +6.49588 | +0.8738 |
| CMU-MOSI L+A | MIF | D2 | +1.41329 | +6.93198 | +0.9066 |
| CMU-MOSI L+A | MIF | D3 | +1.53530 | +7.45098 | +0.9895 |
| CMU-MOSI L+A | MIF | D4 | +1.53037 | +7.59191 | +0.9913 |
| Enrico | ADD | D1 | +0.00000 | +0.00000 | +0.0000 |
| Enrico | ADD | D2 | +0.00000 | +0.00000 | +0.0000 |
| Enrico | ADD | D3 | +0.39246 | +2.05640 | +0.2537 |
| Enrico | ADD | D4 | +0.01853 | +0.09914 | +0.0120 |
| Enrico | CONCAT | D1 | +0.26065 | +1.47018 | +0.1707 |
| Enrico | CONCAT | D2 | +0.26293 | +1.47025 | +0.1722 |
| Enrico | CONCAT | D3 | +0.39974 | +2.12885 | +0.2618 |
| Enrico | CONCAT | D4 | +0.37601 | +2.10009 | +0.2462 |
| Enrico | LRTF | D1 | +0.93342 | +9.06224 | +0.8032 |
| Enrico | LRTF | D2 | +0.93965 | +9.07534 | +0.8085 |
| Enrico | LRTF | D3 | +0.88099 | +5.87779 | +0.7581 |
| Enrico | LRTF | D4 | +0.88597 | +6.41445 | +0.7623 |
| Enrico | MIF | D1 | +1.78230 | +14.59256 | +0.8846 |
| Enrico | MIF | D2 | +1.79191 | +14.81061 | +0.8892 |
| Enrico | MIF | D3 | +1.76780 | +12.70431 | +0.8774 |
| Enrico | MIF | D4 | +1.74935 | +12.99384 | +0.8683 |
| UCI HAR | ADD | D1 | +0.00000 | +0.00000 | +0.0000 |
| UCI HAR | ADD | D2 | +0.00000 | +0.00000 | +0.0000 |
| UCI HAR | ADD | D3 | +0.80793 | +6.25162 | +0.2072 |
| UCI HAR | ADD | D4 | +0.12984 | +0.97191 | +0.0327 |
| UCI HAR | CONCAT | D1 | +0.43082 | +2.54993 | +0.1415 |
| UCI HAR | CONCAT | D2 | +0.43650 | +2.59953 | +0.1431 |
| UCI HAR | CONCAT | D3 | +0.67769 | +4.84430 | +0.2198 |
| UCI HAR | CONCAT | D4 | +0.44305 | +3.45371 | +0.1444 |
| UCI HAR | LRTF | D1 | +2.41799 | +24.65385 | +0.7812 |
| UCI HAR | LRTF | D2 | +2.48530 | +25.68858 | +0.8028 |
| UCI HAR | LRTF | D3 | +1.99777 | +23.99125 | +0.6437 |
| UCI HAR | LRTF | D4 | +1.79645 | +21.98511 | +0.5802 |
| UCI HAR | MIF | D1 | +4.14726 | +50.53039 | +0.8484 |
| UCI HAR | MIF | D2 | +4.27515 | +51.57170 | +0.8721 |
| UCI HAR | MIF | D3 | +3.71873 | +41.07848 | +0.7600 |
| UCI HAR | MIF | D4 | +3.43672 | +40.51120 | +0.7053 |

### Table 7.2 Descriptive observed versus crossed evaluation-pair support at d=32 (cyclic half-roll permutation within evaluation fold; crossed minus observed NLL)

| Task | Arch | Condition | Observed group NLL | Crossed group NLL | Crossed−Observed NLL | Observed bal acc | Crossed bal acc |
|---|---|---|---|---|---|---|---|
| CMU-MOSI L+V | ADD | FULL | +0.6396 | +0.6421 | +0.0026 | +0.6105 | +0.6214 |
| CMU-MOSI L+V | ADD | D1 | +0.6396 | +0.6421 | +0.0026 | +0.6105 | +0.6214 |
| CMU-MOSI L+V | ADD | D2 | +0.6396 | +0.6421 | +0.0026 | +0.6105 | +0.6214 |
| CMU-MOSI L+V | ADD | D3 | +0.6449 | +0.6354 | -0.0095 | +0.6071 | +0.6178 |
| CMU-MOSI L+V | ADD | D4 | +0.6393 | +0.6413 | +0.0020 | +0.6082 | +0.6182 |
| CMU-MOSI L+V | CONCAT | FULL | +0.6593 | +0.6543 | -0.0051 | +0.5902 | +0.6010 |
| CMU-MOSI L+V | CONCAT | D1 | +0.6526 | +0.6502 | -0.0024 | +0.6024 | +0.6052 |
| CMU-MOSI L+V | CONCAT | D2 | +0.6533 | +0.6508 | -0.0025 | +0.6019 | +0.6049 |
| CMU-MOSI L+V | CONCAT | D3 | +0.6489 | +0.6403 | -0.0087 | +0.6093 | +0.6160 |
| CMU-MOSI L+V | CONCAT | D4 | +0.6455 | +0.6388 | -0.0067 | +0.6194 | +0.6207 |
| CMU-MOSI L+V | LRTF | FULL | +0.7028 | +0.6951 | -0.0077 | +0.5128 | +0.5248 |
| CMU-MOSI L+V | LRTF | D1 | +0.6809 | +0.6820 | +0.0012 | +0.5342 | +0.5311 |
| CMU-MOSI L+V | LRTF | D2 | +0.6814 | +0.6803 | -0.0011 | +0.5408 | +0.5389 |
| CMU-MOSI L+V | LRTF | D3 | +0.6660 | +0.6569 | -0.0092 | +0.5708 | +0.5954 |
| CMU-MOSI L+V | LRTF | D4 | +0.6687 | +0.6668 | -0.0019 | +0.5774 | +0.5758 |
| CMU-MOSI L+V | MIF | FULL | +1.5447 | +1.3836 | -0.1612 | +0.4921 | +0.5253 |
| CMU-MOSI L+V | MIF | D1 | +0.9441 | +0.8768 | -0.0673 | +0.5113 | +0.5383 |
| CMU-MOSI L+V | MIF | D2 | +0.8934 | +0.8310 | -0.0624 | +0.5107 | +0.5528 |
| CMU-MOSI L+V | MIF | D3 | +0.7911 | +0.7185 | -0.0726 | +0.5744 | +0.6155 |
| CMU-MOSI L+V | MIF | D4 | +0.7652 | +0.7252 | -0.0401 | +0.5599 | +0.5811 |
| CMU-MOSI L+A | ADD | FULL | +0.6270 | +0.6136 | -0.0134 | +0.6492 | +0.6607 |
| CMU-MOSI L+A | ADD | D1 | +0.6270 | +0.6136 | -0.0134 | +0.6492 | +0.6607 |
| CMU-MOSI L+A | ADD | D2 | +0.6270 | +0.6136 | -0.0134 | +0.6492 | +0.6607 |
| CMU-MOSI L+A | ADD | D3 | +0.6196 | +0.6022 | -0.0174 | +0.6631 | +0.6817 |
| CMU-MOSI L+A | ADD | D4 | +0.6243 | +0.6116 | -0.0128 | +0.6545 | +0.6668 |
| CMU-MOSI L+A | CONCAT | FULL | +0.6360 | +0.6149 | -0.0211 | +0.6503 | +0.6631 |
| CMU-MOSI L+A | CONCAT | D1 | +0.6323 | +0.6110 | -0.0213 | +0.6561 | +0.6733 |
| CMU-MOSI L+A | CONCAT | D2 | +0.6307 | +0.6101 | -0.0206 | +0.6557 | +0.6722 |
| CMU-MOSI L+A | CONCAT | D3 | +0.6259 | +0.6023 | -0.0236 | +0.6587 | +0.6822 |
| CMU-MOSI L+A | CONCAT | D4 | +0.6253 | +0.6075 | -0.0178 | +0.6557 | +0.6800 |
| CMU-MOSI L+A | LRTF | FULL | +0.6966 | +0.6817 | -0.0149 | +0.5260 | +0.5493 |
| CMU-MOSI L+A | LRTF | D1 | +0.6763 | +0.6729 | -0.0034 | +0.5451 | +0.5519 |
| CMU-MOSI L+A | LRTF | D2 | +0.6785 | +0.6753 | -0.0032 | +0.5479 | +0.5535 |
| CMU-MOSI L+A | LRTF | D3 | +0.6511 | +0.6478 | -0.0033 | +0.5992 | +0.6066 |
| CMU-MOSI L+A | LRTF | D4 | +0.6592 | +0.6609 | +0.0017 | +0.5791 | +0.5763 |
| CMU-MOSI L+A | MIF | FULL | +1.3929 | +1.3239 | -0.0691 | +0.5144 | +0.5245 |
| CMU-MOSI L+A | MIF | D1 | +0.9283 | +0.8876 | -0.0407 | +0.5228 | +0.5443 |
| CMU-MOSI L+A | MIF | D2 | +0.8621 | +0.8257 | -0.0365 | +0.5382 | +0.5560 |
| CMU-MOSI L+A | MIF | D3 | +0.7272 | +0.6925 | -0.0346 | +0.6232 | +0.6330 |
| CMU-MOSI L+A | MIF | D4 | +0.7125 | +0.6866 | -0.0259 | +0.5918 | +0.6053 |
| Enrico | ADD | FULL | +1.8480 | +2.5782 | +0.7302 | +0.2882 | +0.1311 |
| Enrico | ADD | D1 | +1.8480 | +2.5782 | +0.7302 | +0.2882 | +0.1311 |
| Enrico | ADD | D2 | +1.8480 | +2.5782 | +0.7302 | +0.2882 | +0.1311 |
| Enrico | ADD | D3 | +1.8574 | +2.5763 | +0.7189 | +0.2695 | +0.1193 |
| Enrico | ADD | D4 | +1.8486 | +2.5783 | +0.7297 | +0.2870 | +0.1305 |
| Enrico | CONCAT | FULL | +1.8605 | +2.6055 | +0.7450 | +0.2857 | +0.1275 |
| Enrico | CONCAT | D1 | +1.8594 | +2.5576 | +0.6982 | +0.2760 | +0.1306 |
| Enrico | CONCAT | D2 | +1.8589 | +2.5559 | +0.6970 | +0.2760 | +0.1297 |
| Enrico | CONCAT | D3 | +1.8674 | +2.5747 | +0.7073 | +0.2649 | +0.1205 |
| Enrico | CONCAT | D4 | +1.8519 | +2.5628 | +0.7109 | +0.2791 | +0.1303 |
| Enrico | LRTF | FULL | +2.3365 | +3.0649 | +0.7283 | +0.2017 | +0.0703 |
| Enrico | LRTF | D1 | +2.5498 | +2.7082 | +0.1584 | +0.1270 | +0.0761 |
| Enrico | LRTF | D2 | +2.5447 | +2.7030 | +0.1583 | +0.1302 | +0.0806 |
| Enrico | LRTF | D3 | +2.1796 | +2.6878 | +0.5082 | +0.1824 | +0.0963 |
| Enrico | LRTF | D4 | +2.2892 | +2.6252 | +0.3360 | +0.1411 | +0.0899 |
| Enrico | MIF | FULL | +3.2063 | +3.9811 | +0.7748 | +0.1123 | +0.0595 |
| Enrico | MIF | D1 | +2.9865 | +3.1322 | +0.1457 | +0.0770 | +0.0629 |
| Enrico | MIF | D2 | +2.9748 | +3.1219 | +0.1471 | +0.0736 | +0.0621 |
| Enrico | MIF | D3 | +2.6707 | +3.1561 | +0.4854 | +0.1214 | +0.0847 |
| Enrico | MIF | D4 | +2.6628 | +2.9883 | +0.3255 | +0.1200 | +0.0787 |
| UCI HAR | ADD | FULL | +0.2406 | +1.0985 | +0.8579 | +0.9185 | +0.6275 |
| UCI HAR | ADD | D1 | +0.2406 | +1.0985 | +0.8579 | +0.9185 | +0.6275 |
| UCI HAR | ADD | D2 | +0.2406 | +1.0985 | +0.8579 | +0.9185 | +0.6275 |
| UCI HAR | ADD | D3 | +0.2512 | +1.3265 | +1.0753 | +0.9150 | +0.5823 |
| UCI HAR | ADD | D4 | +0.2409 | +1.0614 | +0.8205 | +0.9172 | +0.6375 |
| UCI HAR | CONCAT | FULL | +0.2933 | +0.9700 | +0.6767 | +0.9082 | +0.6667 |
| UCI HAR | CONCAT | D1 | +0.3008 | +0.8716 | +0.5708 | +0.9066 | +0.6881 |
| UCI HAR | CONCAT | D2 | +0.2985 | +0.8742 | +0.5756 | +0.9076 | +0.6887 |
| UCI HAR | CONCAT | D3 | +0.2955 | +0.9574 | +0.6619 | +0.9086 | +0.6626 |
| UCI HAR | CONCAT | D4 | +0.2840 | +0.8274 | +0.5434 | +0.9110 | +0.7035 |
| UCI HAR | LRTF | FULL | +0.3980 | +2.2283 | +1.8303 | +0.8864 | +0.4654 |
| UCI HAR | LRTF | D1 | +0.8185 | +1.2297 | +0.4112 | +0.7531 | +0.5228 |
| UCI HAR | LRTF | D2 | +0.7921 | +1.2048 | +0.4127 | +0.8048 | +0.5549 |
| UCI HAR | LRTF | D3 | +0.3432 | +1.2775 | +0.9343 | +0.8880 | +0.5999 |
| UCI HAR | LRTF | D4 | +0.2984 | +0.9664 | +0.6680 | +0.9016 | +0.6691 |
| UCI HAR | MIF | FULL | +1.1854 | +3.2728 | +2.0874 | +0.6691 | +0.3003 |
| UCI HAR | MIF | D1 | +1.4281 | +1.8213 | +0.3932 | +0.4153 | +0.3029 |
| UCI HAR | MIF | D2 | +1.3868 | +1.7242 | +0.3374 | +0.4198 | +0.3152 |
| UCI HAR | MIF | D3 | +0.8849 | +2.1655 | +1.2806 | +0.6862 | +0.4663 |
| UCI HAR | MIF | D4 | +0.7306 | +1.7534 | +1.0229 | +0.7487 | +0.4723 |

These are descriptive pairing diagnostics, not causal claims; positive crossed-minus-observed NLL indicates predictions degrade under mismatched modality pairing, but does not establish a mechanism.

### Table 7.3 Training-only modality dependence (canonical correlations on outer-training standardized PCA scores, no evaluation data)

| Task | d | Top canonical corr mean | SD | Mean squared canonical corr | SD |
|---|---|---|---|---|---|
| CMU-MOSI L+V | 32 | +0.4583 | +0.0067 | +0.0551 | +0.0016 |
| CMU-MOSI L+V | 8 | +0.2166 | +0.0243 | +0.0177 | +0.0027 |
| CMU-MOSI L+A | 32 | +0.4780 | +0.0200 | +0.0514 | +0.0009 |
| CMU-MOSI L+A | 8 | +0.2396 | +0.0315 | +0.0184 | +0.0014 |
| Enrico | 32 | +0.8553 | +0.0043 | +0.1357 | +0.0029 |
| Enrico | 8 | +0.7902 | +0.0046 | +0.2036 | +0.0067 |
| UCI HAR | 32 | +0.9876 | +0.0008 | +0.1515 | +0.0034 |
| UCI HAR | 8 | +0.9167 | +0.0063 | +0.2300 | +0.0016 |

### Table 7.4 Initialization-seed variation (mean seed SD of group-balanced NLL across cells, descriptive)

| Arch | Condition | Cells | Mean seed NLL SD | Max seed NLL SD |
|---|---|---|---|---|
| ADD | D1 | 8 | +0.00854 | +0.01214 |
| ADD | D2 | 8 | +0.00854 | +0.01214 |
| ADD | D3 | 8 | +0.00783 | +0.01492 |
| ADD | D4 | 8 | +0.00831 | +0.01127 |
| ADD | FULL | 8 | +0.00854 | +0.01214 |
| CONCAT | D1 | 8 | +0.00683 | +0.01828 |
| CONCAT | D2 | 8 | +0.00684 | +0.01781 |
| CONCAT | D3 | 8 | +0.00841 | +0.01630 |
| CONCAT | D4 | 8 | +0.00922 | +0.02571 |
| CONCAT | FULL | 8 | +0.00900 | +0.02341 |
| LRTF | D1 | 8 | +0.02357 | +0.05908 |
| LRTF | D2 | 8 | +0.02356 | +0.07361 |
| LRTF | D3 | 8 | +0.01333 | +0.02880 |
| LRTF | D4 | 8 | +0.01228 | +0.02433 |
| LRTF | FULL | 8 | +0.01069 | +0.02254 |
| MIF | D1 | 8 | +0.12488 | +0.28985 |
| MIF | D2 | 8 | +0.10757 | +0.25518 |
| MIF | D3 | 8 | +0.09209 | +0.17525 |
| MIF | D4 | 8 | +0.07560 | +0.15039 |
| MIF | FULL | 8 | +0.24800 | +0.77308 |
| U1 | FULL | 8 | +0.00520 | +0.01340 |
| U2 | FULL | 8 | +0.00665 | +0.01240 |

## 8. Historical A2-S5 A/B/C references

These are frozen A2-S5 linear-logistic references at budget100 raw-centered PCA (deterministic per-fold selected models; no neural initialization seeds). Historical A2-S5 numerical files and A2-S6A sign erratum remain unchanged; no A2-S5 numbers were re-run or altered.

| Task | d | A2-S5 model | Group NLL | Obs NLL | Acc | Bal acc | Brier | ECE10 |
|---|---|---|---|---|---|---|---|---|
| Enrico | 8 | A | +1.9382 | +1.9079 | +0.4148 | +0.2376 | +0.7334 | +0.0368 |
| Enrico | 8 | B | +2.0672 | +2.0292 | +0.4080 | +0.2257 | +0.7524 | +0.0584 |
| Enrico | 8 | C | +1.9225 | +1.8899 | +0.4293 | +0.2661 | +0.7280 | +0.0354 |
| Enrico | 32 | A | +1.8267 | +1.7884 | +0.4872 | +0.3500 | +0.6819 | +0.0284 |
| Enrico | 32 | B | +1.9990 | +1.9649 | +0.4557 | +0.3182 | +0.7210 | +0.0636 |
| Enrico | 32 | C | +1.8299 | +1.7932 | +0.4864 | +0.3470 | +0.6845 | +0.0427 |
| UCI HAR | 8 | A | +0.4582 | +0.4601 | +0.8094 | +0.8108 | +0.2675 | +0.0072 |
| UCI HAR | 8 | B | +0.5082 | +0.5106 | +0.7971 | +0.7981 | +0.2839 | +0.0252 |
| UCI HAR | 8 | C | +0.4542 | +0.4562 | +0.8147 | +0.8159 | +0.2637 | +0.0131 |
| UCI HAR | 32 | A | +0.2284 | +0.2249 | +0.9189 | +0.9167 | +0.1195 | +0.0042 |
| UCI HAR | 32 | B | +0.3461 | +0.3426 | +0.9078 | +0.9081 | +0.1522 | +0.0525 |
| UCI HAR | 32 | C | +0.2164 | +0.2132 | +0.9229 | +0.9209 | +0.1136 | +0.0064 |
| CMU-MOSI L+A | 8 | A | +0.6648 | +0.6627 | +0.5792 | +0.5743 | +0.2356 | +0.0490 |
| CMU-MOSI L+A | 8 | B | +0.6782 | +0.6776 | +0.5585 | +0.5457 | +0.2425 | +0.0423 |
| CMU-MOSI L+A | 8 | C | +0.6657 | +0.6634 | +0.5805 | +0.5756 | +0.2359 | +0.0503 |
| CMU-MOSI L+A | 32 | A | +0.5998 | +0.5941 | +0.6787 | +0.6765 | +0.2041 | +0.0251 |
| CMU-MOSI L+A | 32 | B | +0.6803 | +0.6759 | +0.5645 | +0.5566 | +0.2418 | +0.0296 |
| CMU-MOSI L+A | 32 | C | +0.6010 | +0.5951 | +0.6780 | +0.6760 | +0.2046 | +0.0265 |
| CMU-MOSI L+V | 8 | A | +0.6478 | +0.6490 | +0.6119 | +0.6066 | +0.2290 | +0.0215 |
| CMU-MOSI L+V | 8 | B | +0.6664 | +0.6647 | +0.5979 | +0.5914 | +0.2355 | +0.0264 |
| CMU-MOSI L+V | 8 | C | +0.6482 | +0.6496 | +0.6139 | +0.6087 | +0.2293 | +0.0232 |
| CMU-MOSI L+V | 32 | A | +0.6244 | +0.6360 | +0.6520 | +0.6464 | +0.2221 | +0.0402 |
| CMU-MOSI L+V | 32 | B | +0.6900 | +0.6891 | +0.5364 | +0.5128 | +0.2477 | +0.0244 |
| CMU-MOSI L+V | 32 | C | +0.6246 | +0.6358 | +0.6506 | +0.6452 | +0.2220 | +0.0411 |

## 9. Verification, controls, and resources

- **Independent verifier:** `A2S6B_INDEPENDENT_VERIFICATION_RECEIPT.json` status `A2S6B_INDEPENDENT_VERIFICATION_VERIFIED`, 20/20 checks, zero production imports, exact replay of all 720 supervised model files, 480 projection cases, 480 D4 models, 8 task×dim cells, 22 conditions, splits/group isolation, all primary/G/D4 inference rows, G identity, representative projection parity, representative supervised and D4 independent CPU refits, positive/negative directional controls, official EMAP logits parity, and fail-closed tamper/leakage controls.

- **Synthetic controls receipt:** `A2S6B_SYNTHETIC_CONTROLS_PASSED` (9/9 checks), including official MultiBench LRTF/MIF forward parity (exact 0.0 with value-identical parameters), official EMAP arbitrary-logit parity, exact chunked EMAP parity against brute product, additive/XOR learning, convergence, initialization variation, evaluation-outlier invariance, and split isolation.

- **Resource accounting:** `A2S6B_ALL_AUTHORIZED_CAPS_WITHIN`. CPU core-hours `2.9831` / 24.0 (conservative allocated cores × wall + accounting self), GPU-hours `0.7390` / 12.0 (conservative wall × allocated GPUs, including queue/launch wait), max GPUs per attempt 1 / 2, official-source transfer bytes `109,664` / 200,000,000, new storage `0.0693` GiB / 4 GiB, attempts 31 (failed 13, logs preserved). Private failed/partial attempts, superseded freeze receipts, and failed GPU/smoke attempts are preserved externally.

- **Public-safe files:** frozen config, scripts `a2s6b_*.py`, vendored exact official MultiBench fusion file with pin hash, tests `test_a2s6b_qualification.py`, public receipts `A2S6B_*.json`, report, and vector PDF figures. External stage `acmmm-data/paper_a-a2s6b/` contains frozen prepared features/splits from prior stages, private model weights, private projection cases, private logs, failed logs, superseded freeze receipts and attempts ledger; never committed.

## 10. Limitations and interpretation

- **Development-only exploratory scope:** all four dataset-tasks are real development splits; official MOSI/HAR test sets and Enrico reserve remain sealed and unscored. No confirmatory/held-out test claim is made. Neural architectures use frozen classical PCA representations (MOSI embeddings, Enrico ResNet-18 pooled features, HAR raw-signal summaries) and are not end-to-end pretrained backbones; no backbone retraining/pretraining occurred.

- **Modest independent units:** MOSI 61 source videos, Enrico 950 app/visual components, HAR 21 participants. HAR has only 21 independent groups and wide adjusted intervals; MOSI binary class balance and Enrico multiclass low-support variability limit precision. Repeated initialization seeds and folds are not independent replicates; analyses average seeds within groups before paired inference.

- **Projection definitions are restricted:** D1/D2 are product-marginal EMAP projections under evaluation/training-reference marginals; D3 is linear additive LS; D4 is nonlinear additive distillation in the ADD architecture class. None is unrestricted functional ANOVA; D4 is not supervised retraining and uses no labels. D1/D2 exact chunked computations are exhaustive (no sampling approximation).

- **Gap identity and inference:** G is directly tested with paired group-level intervals rather than subtracting separate CIs; G=L−U is verified numerically. Failure to reject is not equivalence; negative and inconclusive cells are reported. D4 gap contrasts are specific to the prespecified D1/D3 comparators; D2 D4 contrasts are not part of the multiplicity-controlled primary family.

- **Descriptive diagnostics:** training-only canonical correlations summarize linear modality dependence; crossed-pair support uses deterministic cyclic mismatching and is descriptive, not causal. Initialization seed SD describes optimization variability, not independent evidence.

- **STOP boundary:** **STOP after A2-S6B.** No A2-S7, sealed evaluation, new datasets, backbone pretraining/retraining, LSMI, selector revival, or historical modification without separate explicit approval.
