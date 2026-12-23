# ACM MM 2027 Paper A — A2-S7B Aggregate Tables

**Starting commit:** `fef4a64c1cf198f3e583415f1ddefa0ada0eb904`. **Frozen config SHA-256:** `d21ae303c263ad0f0201fb42bdee157c01cb82df8135efe04f5486b99b8ce447`. All entries are synthetic exact-enumeration or Monte Carlo aggregates; development real data were not accessed.

## Table A1. Frozen experiment design

| component | size / values |
|---|---|
| distribution grid | 16 |
| ground-truth logits | 6 |
| fixed teachers | 15 |
| population fixed rows | 1440 |
| population-optimal rows | 96 |
| finite-sample conditions | 12 |
| finite-sample n grid | [32, 128, 512, 2048] |
| frozen repetitions per condition x n | 500 |
| blind pilot projected CPU hours (500 reps) | 0.6737536374065611 |

## Table A2. Task 1 exact proposed point (beta=1, theta=1.35, gamma=1.5)

| quantity | value |
|---|---|
| E_XZ | 0.0 |
| E_X2Z | 0.30000000000000004 |
| D3_intercept | 0.0 |
| D3_slope_X | 0.45 |
| D3_slope_Z | 0.0 |
| NLL_f | 0.6779511756740373 |
| NLL_D2 | 0.6931471805599453 |
| NLL_D3 | 0.6146093479935253 |
| NLL_A_oracle_additive | 0.547750102648173 |
| L_D2 | 0.015196004885907999 |
| L_D3 | -0.063341827680512 |
| U | -0.13020107302586426 |
| G_D2 | 0.14539707791177225 |
| G_D3 | 0.06685924534535226 |
| D3_minus_D2_risk | -0.07853783256642 |

## Table A3. Task 1 boundary cases

| case | NLL_f | L_D2 | L_D3 | strict reversal |
|---|---|---|---|---|
| theta0_beta1_gamma1.5 | +0.7732 | -0.0801 | -0.0801 | False |
| beta0_gamma1.5 | +0.6931 | +0.0000 | +0.0000 | False |
| gamma0_beta1_theta1.35 | +0.7732 | -0.0801 | -0.0633 | False |
| theta_neg1.35_beta1_gamma1.5 | +0.8685 | -0.1753 | -0.0633 | False |
| theta1.4_beta1_gamma1.5 | +0.6744 | +0.0187 | -0.0621 | True |

### Parameter scan counts

| quantity | value |
|---|---|
| strict_D2_pos_D3_neg | 15552 |
| practical_D2_pos_D3_neg | 9332 |
| strict_D2_neg_D3_pos | 0 |
| total | 169275 |

## Table A4. Population fixed-teacher summary by mechanism, truth, utility, correctness

| stratifier | value | rows | strict rev | practical rev | mean L_D2 | mean L_D3 | mean U | mean teacher excess risk |
|---|---|---|---|---|---|---|---|---|
| category | combined | 720 | 40 | 24 | -0.0336 | -0.0232 | -0.0936 | +0.1102 |
| category | independent | 90 | 0 | 0 | -0.0336 | -0.0336 | -0.0877 | +0.1102 |
| category | intercept_only_covariance | 180 | 0 | 0 | -0.0336 | -0.0275 | -0.0911 | +0.1102 |
| category | slope_only_mixed_third_moment | 450 | 28 | 19 | -0.0336 | -0.0295 | -0.0886 | +0.1084 |
| ground_truth_type | additive | 720 | 68 | 43 | -0.0336 | -0.0263 | -0.0865 | +0.0865 |
| ground_truth_type | interaction | 240 | 0 | 0 | -0.0336 | -0.0263 | -0.1175 | +0.1770 |
| ground_truth_type | mixed | 480 | 0 | 0 | -0.0336 | -0.0263 | -0.0855 | +0.1106 |
| utility_sign | negative | 1262 | 68 | 43 | -0.0429 | -0.0340 | -0.1070 | +0.1237 |
| utility_sign | neutral | 49 | 0 | 0 | +0.0000 | +0.0000 | -0.0000 | +0.0015 |
| utility_sign | positive | 129 | 0 | 0 | +0.0447 | +0.0381 | +0.0273 | +0.0134 |
| teacher_correctness | True | 64 | 0 | 0 | +0.0185 | +0.0149 | +0.0149 | +0.0000 |
| teacher_correctness | False | 1376 | 68 | 43 | -0.0360 | -0.0283 | -0.0963 | +0.1147 |

## Table A5. Population-optimal B* summary by ground-truth logit (96 distribution-truth pairs)

| ground truth | rows | strict rev | practical rev | mean L_D2 | mean L_D3 | mean U | mean D3-D2 risk |
|---|---|---|---|---|---|---|---|
| additive_gamma0.75 | 16 | 0 | 0 | +0.0000 | +0.0000 | +0.0000 | +0.0000 |
| additive_gamma1.5 | 16 | 0 | 0 | +0.0000 | +0.0000 | +0.0000 | +0.0000 |
| interaction_pure_gamma1.0 | 16 | 0 | 0 | +0.0740 | +0.0595 | +0.0595 | -0.0145 |
| mixed_neg_gamma1.5_delta-0.8 | 16 | 0 | 0 | +0.0325 | +0.0267 | +0.0250 | -0.0058 |
| mixed_pos_gamma1.5_delta0.8 | 16 | 0 | 0 | +0.0319 | +0.0269 | +0.0252 | -0.0050 |
| neutral_gamma0 | 16 | 0 | 0 | +0.0000 | +0.0000 | +0.0000 | +0.0000 |

## Table A6. Targeted distribution grid: fixed teacher alpha=0, beta=1, additive truth gamma=1.5

| distribution | category | E[XZ] | E[X2Z] | L_D2 | L_D3 | U | G_D2 | G_D3 | strict rev | practical rev |
|---|---|---|---|---|---|---|---|---|---|---|
| a-0.5_b-1.2 | combined | -0.3333 | -0.2667 | -0.1648 | -0.0507 | -0.3102 | +0.1454 | +0.2595 | False | False |
| a-0.5_b-0.6 | combined | -0.3333 | -0.1333 | -0.1224 | -0.0624 | -0.2678 | +0.1454 | +0.2055 | False | False |
| a-0.5_b0 | intercept_only_covariance | -0.3333 | +0.0000 | -0.0801 | -0.0663 | -0.2255 | +0.1454 | +0.1592 | False | False |
| a-0.5_b0.6 | combined | -0.3333 | +0.1333 | -0.0377 | -0.0624 | -0.1831 | +0.1454 | +0.1208 | False | False |
| a-0.5_b1.2 | combined | -0.3333 | +0.2667 | +0.0046 | -0.0507 | -0.1408 | +0.1454 | +0.0901 | True | False |
| a0_b-1.2 | slope_only_mixed_third_moment | +0.0000 | -0.2667 | -0.1648 | -0.0668 | -0.3102 | +0.1454 | +0.2433 | False | False |
| a0_b-0.6 | slope_only_mixed_third_moment | +0.0000 | -0.1333 | -0.1224 | -0.0767 | -0.2678 | +0.1454 | +0.1911 | False | False |
| a0_b0 | independent | +0.0000 | +0.0000 | -0.0801 | -0.0801 | -0.2255 | +0.1454 | +0.1454 | False | False |
| a0_b0.6 | slope_only_mixed_third_moment | +0.0000 | +0.1333 | -0.0377 | -0.0767 | -0.1831 | +0.1454 | +0.1064 | False | False |
| a0_b1.2 | slope_only_mixed_third_moment | +0.0000 | +0.2667 | +0.0046 | -0.0668 | -0.1408 | +0.1454 | +0.0740 | True | False |
| a0.5_b-1.2 | combined | +0.3333 | -0.2667 | -0.1648 | -0.0507 | -0.3102 | +0.1454 | +0.2595 | False | False |
| a0.5_b-0.6 | combined | +0.3333 | -0.1333 | -0.1224 | -0.0624 | -0.2678 | +0.1454 | +0.2055 | False | False |
| a0.5_b0 | intercept_only_covariance | +0.3333 | +0.0000 | -0.0801 | -0.0663 | -0.2255 | +0.1454 | +0.1592 | False | False |
| a0.5_b0.6 | combined | +0.3333 | +0.1333 | -0.0377 | -0.0624 | -0.1831 | +0.1454 | +0.1208 | False | False |
| a0.5_b1.2 | combined | +0.3333 | +0.2667 | +0.0046 | -0.0507 | -0.1408 | +0.1454 | +0.0901 | True | False |
| a0_b1.35_proposed | slope_only_mixed_third_moment | +0.0000 | +0.3000 | +0.0152 | -0.0633 | -0.1302 | +0.1454 | +0.0669 | True | True |

## Table A7. Finite-sample primary mean family (M=288 across all rows), condition x n x endpoint

| condition | n | estimand | mean | unadj CI | adj CI | decision | practical + | practical - |
|---|---|---|---|---|---|---|---|---|
| indep_a0_b0__add_g1.5 | 32 | L_D2 | -0.0124 | [-0.0153, -0.0096] | [-0.0179, -0.0069] | SIGN_SUPPORTED_NEGATIVE | False | True |
| indep_a0_b0__add_g1.5 | 32 | L_D3 | -0.0144 | [-0.0180, -0.0108] | [-0.0213, -0.0075] | SIGN_SUPPORTED_NEGATIVE | False | True |
| indep_a0_b0__add_g1.5 | 32 | U | -0.0304 | [-0.0389, -0.0219] | [-0.0468, -0.0141] | SIGN_SUPPORTED_NEGATIVE | False | True |
| indep_a0_b0__add_g1.5 | 32 | G_D2 | +0.0180 | [+0.0105, +0.0255] | [+0.0036, +0.0324] | SIGN_SUPPORTED_POSITIVE | True | False |
| indep_a0_b0__add_g1.5 | 32 | G_D3 | +0.0160 | [+0.0087, +0.0233] | [+0.0020, +0.0301] | SIGN_SUPPORTED_POSITIVE | True | False |
| indep_a0_b0__add_g1.5 | 32 | D3_minus_D2_risk | -0.0020 | [-0.0039, -0.0001] | [-0.0056, +0.0017] | INCONCLUSIVE | False | False |
| indep_a0_b0__add_g1.5 | 128 | L_D2 | -0.0035 | [-0.0039, -0.0030] | [-0.0044, -0.0026] | SIGN_SUPPORTED_NEGATIVE | False | False |
| indep_a0_b0__add_g1.5 | 128 | L_D3 | -0.0035 | [-0.0040, -0.0030] | [-0.0045, -0.0026] | SIGN_SUPPORTED_NEGATIVE | False | False |
| indep_a0_b0__add_g1.5 | 128 | U | -0.0044 | [-0.0051, -0.0037] | [-0.0057, -0.0031] | SIGN_SUPPORTED_NEGATIVE | False | False |
| indep_a0_b0__add_g1.5 | 128 | G_D2 | +0.0010 | [+0.0005, +0.0014] | [+0.0000, +0.0019] | SIGN_SUPPORTED_POSITIVE | False | False |
| indep_a0_b0__add_g1.5 | 128 | G_D3 | +0.0009 | [+0.0004, +0.0014] | [-0.0000, +0.0018] | INCONCLUSIVE | False | False |
| indep_a0_b0__add_g1.5 | 128 | D3_minus_D2_risk | -0.0001 | [-0.0001, +0.0000] | [-0.0002, +0.0001] | INCONCLUSIVE | False | False |
| indep_a0_b0__add_g1.5 | 512 | L_D2 | -0.0010 | [-0.0011, -0.0008] | [-0.0012, -0.0007] | SIGN_SUPPORTED_NEGATIVE | False | False |
| indep_a0_b0__add_g1.5 | 512 | L_D3 | -0.0010 | [-0.0011, -0.0009] | [-0.0012, -0.0007] | SIGN_SUPPORTED_NEGATIVE | False | False |
| indep_a0_b0__add_g1.5 | 512 | U | -0.0011 | [-0.0012, -0.0009] | [-0.0013, -0.0008] | SIGN_SUPPORTED_NEGATIVE | False | False |
| indep_a0_b0__add_g1.5 | 512 | G_D2 | +0.0001 | [+0.0000, +0.0001] | [-0.0000, +0.0002] | INCONCLUSIVE | False | False |
| indep_a0_b0__add_g1.5 | 512 | G_D3 | +0.0001 | [+0.0000, +0.0001] | [-0.0000, +0.0002] | INCONCLUSIVE | False | False |
| indep_a0_b0__add_g1.5 | 512 | D3_minus_D2_risk | -0.0000 | [-0.0000, -0.0000] | [-0.0000, +0.0000] | INCONCLUSIVE | False | False |
| indep_a0_b0__add_g1.5 | 2048 | L_D2 | -0.0002 | [-0.0003, -0.0002] | [-0.0003, -0.0002] | SIGN_SUPPORTED_NEGATIVE | False | False |
| indep_a0_b0__add_g1.5 | 2048 | L_D3 | -0.0002 | [-0.0003, -0.0002] | [-0.0003, -0.0002] | SIGN_SUPPORTED_NEGATIVE | False | False |
| indep_a0_b0__add_g1.5 | 2048 | U | -0.0002 | [-0.0003, -0.0002] | [-0.0003, -0.0002] | SIGN_SUPPORTED_NEGATIVE | False | False |
| indep_a0_b0__add_g1.5 | 2048 | G_D2 | +0.0000 | [+0.0000, +0.0000] | [-0.0000, +0.0000] | INCONCLUSIVE | False | False |
| indep_a0_b0__add_g1.5 | 2048 | G_D3 | +0.0000 | [+0.0000, +0.0000] | [-0.0000, +0.0000] | INCONCLUSIVE | False | False |
| indep_a0_b0__add_g1.5 | 2048 | D3_minus_D2_risk | -0.0000 | [-0.0000, +0.0000] | [-0.0000, +0.0000] | INCONCLUSIVE | False | False |
| indep_a0_b0__int_pure_g1.0 | 32 | L_D2 | +0.0549 | [+0.0506, +0.0592] | [+0.0466, +0.0632] | SIGN_SUPPORTED_POSITIVE | True | False |
| indep_a0_b0__int_pure_g1.0 | 32 | L_D3 | +0.0591 | [+0.0534, +0.0649] | [+0.0481, +0.0702] | SIGN_SUPPORTED_POSITIVE | True | False |
| indep_a0_b0__int_pure_g1.0 | 32 | U | +0.0292 | [+0.0206, +0.0378] | [+0.0127, +0.0458] | SIGN_SUPPORTED_POSITIVE | True | False |
| indep_a0_b0__int_pure_g1.0 | 32 | G_D2 | +0.0257 | [+0.0159, +0.0355] | [+0.0068, +0.0446] | SIGN_SUPPORTED_POSITIVE | True | False |
| indep_a0_b0__int_pure_g1.0 | 32 | G_D3 | +0.0299 | [+0.0197, +0.0402] | [+0.0102, +0.0496] | SIGN_SUPPORTED_POSITIVE | True | False |
| indep_a0_b0__int_pure_g1.0 | 32 | D3_minus_D2_risk | +0.0042 | [+0.0009, +0.0075] | [-0.0022, +0.0106] | INCONCLUSIVE | False | False |
| indep_a0_b0__int_pure_g1.0 | 128 | L_D2 | +0.0695 | [+0.0685, +0.0705] | [+0.0676, +0.0714] | SIGN_SUPPORTED_POSITIVE | True | False |
| indep_a0_b0__int_pure_g1.0 | 128 | L_D3 | +0.0703 | [+0.0693, +0.0713] | [+0.0683, +0.0723] | SIGN_SUPPORTED_POSITIVE | True | False |
| indep_a0_b0__int_pure_g1.0 | 128 | U | +0.0647 | [+0.0638, +0.0655] | [+0.0630, +0.0663] | SIGN_SUPPORTED_POSITIVE | True | False |
| indep_a0_b0__int_pure_g1.0 | 128 | G_D2 | +0.0048 | [+0.0041, +0.0056] | [+0.0034, +0.0063] | SIGN_SUPPORTED_POSITIVE | False | False |
| indep_a0_b0__int_pure_g1.0 | 128 | G_D3 | +0.0056 | [+0.0050, +0.0063] | [+0.0044, +0.0069] | SIGN_SUPPORTED_POSITIVE | True | False |
| indep_a0_b0__int_pure_g1.0 | 128 | D3_minus_D2_risk | +0.0008 | [+0.0003, +0.0012] | [-0.0000, +0.0016] | INCONCLUSIVE | False | False |
| indep_a0_b0__int_pure_g1.0 | 512 | L_D2 | +0.0734 | [+0.0732, +0.0736] | [+0.0731, +0.0738] | SIGN_SUPPORTED_POSITIVE | True | False |
| indep_a0_b0__int_pure_g1.0 | 512 | L_D3 | +0.0737 | [+0.0734, +0.0739] | [+0.0732, +0.0741] | SIGN_SUPPORTED_POSITIVE | True | False |
| indep_a0_b0__int_pure_g1.0 | 512 | U | +0.0724 | [+0.0722, +0.0726] | [+0.0721, +0.0727] | SIGN_SUPPORTED_POSITIVE | True | False |
| indep_a0_b0__int_pure_g1.0 | 512 | G_D2 | +0.0010 | [+0.0009, +0.0012] | [+0.0008, +0.0013] | SIGN_SUPPORTED_POSITIVE | False | False |
| indep_a0_b0__int_pure_g1.0 | 512 | G_D3 | +0.0013 | [+0.0011, +0.0014] | [+0.0010, +0.0015] | SIGN_SUPPORTED_POSITIVE | False | False |
| indep_a0_b0__int_pure_g1.0 | 512 | D3_minus_D2_risk | +0.0002 | [+0.0001, +0.0003] | [+0.0000, +0.0004] | SIGN_SUPPORTED_POSITIVE | False | False |
| indep_a0_b0__int_pure_g1.0 | 2048 | L_D2 | +0.0739 | [+0.0739, +0.0740] | [+0.0739, +0.0740] | SIGN_SUPPORTED_POSITIVE | True | False |
| indep_a0_b0__int_pure_g1.0 | 2048 | L_D3 | +0.0740 | [+0.0739, +0.0740] | [+0.0739, +0.0741] | SIGN_SUPPORTED_POSITIVE | True | False |
| indep_a0_b0__int_pure_g1.0 | 2048 | U | +0.0737 | [+0.0736, +0.0737] | [+0.0736, +0.0738] | SIGN_SUPPORTED_POSITIVE | True | False |
| indep_a0_b0__int_pure_g1.0 | 2048 | G_D2 | +0.0002 | [+0.0002, +0.0003] | [+0.0002, +0.0003] | SIGN_SUPPORTED_POSITIVE | False | False |
| indep_a0_b0__int_pure_g1.0 | 2048 | G_D3 | +0.0003 | [+0.0003, +0.0003] | [+0.0002, +0.0003] | SIGN_SUPPORTED_POSITIVE | False | False |
| indep_a0_b0__int_pure_g1.0 | 2048 | D3_minus_D2_risk | +0.0000 | [+0.0000, +0.0001] | [-0.0000, +0.0001] | INCONCLUSIVE | False | False |
| indep_a0_b0__mixed_g1.5_d0.8 | 32 | L_D2 | +0.0300 | [+0.0249, +0.0352] | [+0.0201, +0.0400] | SIGN_SUPPORTED_POSITIVE | True | False |
| indep_a0_b0__mixed_g1.5_d0.8 | 32 | L_D3 | +0.0297 | [+0.0240, +0.0353] | [+0.0187, +0.0406] | SIGN_SUPPORTED_POSITIVE | True | False |
| indep_a0_b0__mixed_g1.5_d0.8 | 32 | U | -0.0015 | [-0.0081, +0.0051] | [-0.0142, +0.0112] | INCONCLUSIVE | False | False |
| indep_a0_b0__mixed_g1.5_d0.8 | 32 | G_D2 | +0.0316 | [+0.0214, +0.0417] | [+0.0120, +0.0511] | SIGN_SUPPORTED_POSITIVE | True | False |
| indep_a0_b0__mixed_g1.5_d0.8 | 32 | G_D3 | +0.0312 | [+0.0213, +0.0411] | [+0.0121, +0.0503] | SIGN_SUPPORTED_POSITIVE | True | False |
| indep_a0_b0__mixed_g1.5_d0.8 | 32 | D3_minus_D2_risk | -0.0004 | [-0.0033, +0.0025] | [-0.0059, +0.0052] | INCONCLUSIVE | False | False |
| indep_a0_b0__mixed_g1.5_d0.8 | 128 | L_D2 | +0.0303 | [+0.0287, +0.0319] | [+0.0273, +0.0333] | SIGN_SUPPORTED_POSITIVE | True | False |
| indep_a0_b0__mixed_g1.5_d0.8 | 128 | L_D3 | +0.0310 | [+0.0294, +0.0325] | [+0.0280, +0.0339] | SIGN_SUPPORTED_POSITIVE | True | False |
| indep_a0_b0__mixed_g1.5_d0.8 | 128 | U | +0.0252 | [+0.0237, +0.0267] | [+0.0223, +0.0281] | SIGN_SUPPORTED_POSITIVE | True | False |
| indep_a0_b0__mixed_g1.5_d0.8 | 128 | G_D2 | +0.0051 | [+0.0024, +0.0078] | [-0.0001, +0.0102] | INCONCLUSIVE | False | False |
| indep_a0_b0__mixed_g1.5_d0.8 | 128 | G_D3 | +0.0057 | [+0.0031, +0.0084] | [+0.0006, +0.0108] | SIGN_SUPPORTED_POSITIVE | True | False |
| indep_a0_b0__mixed_g1.5_d0.8 | 128 | D3_minus_D2_risk | +0.0006 | [+0.0002, +0.0011] | [-0.0001, +0.0014] | INCONCLUSIVE | False | False |
| indep_a0_b0__mixed_g1.5_d0.8 | 512 | L_D2 | +0.0314 | [+0.0310, +0.0317] | [+0.0308, +0.0320] | SIGN_SUPPORTED_POSITIVE | True | False |
| indep_a0_b0__mixed_g1.5_d0.8 | 512 | L_D3 | +0.0315 | [+0.0312, +0.0318] | [+0.0309, +0.0321] | SIGN_SUPPORTED_POSITIVE | True | False |
| indep_a0_b0__mixed_g1.5_d0.8 | 512 | U | +0.0294 | [+0.0292, +0.0296] | [+0.0291, +0.0297] | SIGN_SUPPORTED_POSITIVE | True | False |
| indep_a0_b0__mixed_g1.5_d0.8 | 512 | G_D2 | +0.0019 | [+0.0016, +0.0023] | [+0.0013, +0.0026] | SIGN_SUPPORTED_POSITIVE | False | False |
| indep_a0_b0__mixed_g1.5_d0.8 | 512 | G_D3 | +0.0021 | [+0.0018, +0.0024] | [+0.0015, +0.0027] | SIGN_SUPPORTED_POSITIVE | False | False |
| indep_a0_b0__mixed_g1.5_d0.8 | 512 | D3_minus_D2_risk | +0.0002 | [+0.0001, +0.0002] | [+0.0000, +0.0003] | SIGN_SUPPORTED_POSITIVE | False | False |
| indep_a0_b0__mixed_g1.5_d0.8 | 2048 | L_D2 | +0.0320 | [+0.0318, +0.0321] | [+0.0317, +0.0322] | SIGN_SUPPORTED_POSITIVE | True | False |
| indep_a0_b0__mixed_g1.5_d0.8 | 2048 | L_D3 | +0.0320 | [+0.0318, +0.0321] | [+0.0317, +0.0322] | SIGN_SUPPORTED_POSITIVE | True | False |
| indep_a0_b0__mixed_g1.5_d0.8 | 2048 | U | +0.0302 | [+0.0302, +0.0302] | [+0.0301, +0.0303] | SIGN_SUPPORTED_POSITIVE | True | False |
| indep_a0_b0__mixed_g1.5_d0.8 | 2048 | G_D2 | +0.0018 | [+0.0016, +0.0019] | [+0.0015, +0.0020] | SIGN_SUPPORTED_POSITIVE | False | False |
| indep_a0_b0__mixed_g1.5_d0.8 | 2048 | G_D3 | +0.0018 | [+0.0016, +0.0019] | [+0.0015, +0.0020] | SIGN_SUPPORTED_POSITIVE | False | False |
| indep_a0_b0__mixed_g1.5_d0.8 | 2048 | D3_minus_D2_risk | +0.0000 | [-0.0000, +0.0000] | [-0.0000, +0.0001] | INCONCLUSIVE | False | False |
| cov_a0.5_b0__add_g1.5 | 32 | L_D2 | -0.0082 | [-0.0110, -0.0055] | [-0.0135, -0.0030] | SIGN_SUPPORTED_NEGATIVE | False | True |
| cov_a0.5_b0__add_g1.5 | 32 | L_D3 | -0.0135 | [-0.0167, -0.0103] | [-0.0196, -0.0074] | SIGN_SUPPORTED_NEGATIVE | False | True |
| cov_a0.5_b0__add_g1.5 | 32 | U | -0.0267 | [-0.0345, -0.0189] | [-0.0417, -0.0117] | SIGN_SUPPORTED_NEGATIVE | False | True |
| cov_a0.5_b0__add_g1.5 | 32 | G_D2 | +0.0184 | [+0.0104, +0.0264] | [+0.0030, +0.0338] | SIGN_SUPPORTED_POSITIVE | True | False |
| cov_a0.5_b0__add_g1.5 | 32 | G_D3 | +0.0132 | [+0.0059, +0.0205] | [-0.0009, +0.0272] | INCONCLUSIVE | False | False |
| cov_a0.5_b0__add_g1.5 | 32 | D3_minus_D2_risk | -0.0053 | [-0.0088, -0.0017] | [-0.0120, +0.0015] | INCONCLUSIVE | False | False |
| cov_a0.5_b0__add_g1.5 | 128 | L_D2 | -0.0025 | [-0.0029, -0.0021] | [-0.0033, -0.0017] | SIGN_SUPPORTED_NEGATIVE | False | False |
| cov_a0.5_b0__add_g1.5 | 128 | L_D3 | -0.0029 | [-0.0033, -0.0025] | [-0.0037, -0.0021] | SIGN_SUPPORTED_NEGATIVE | False | False |
| cov_a0.5_b0__add_g1.5 | 128 | U | -0.0040 | [-0.0046, -0.0033] | [-0.0052, -0.0027] | SIGN_SUPPORTED_NEGATIVE | False | False |
| cov_a0.5_b0__add_g1.5 | 128 | G_D2 | +0.0014 | [+0.0009, +0.0020] | [+0.0004, +0.0025] | SIGN_SUPPORTED_POSITIVE | False | False |
| cov_a0.5_b0__add_g1.5 | 128 | G_D3 | +0.0010 | [+0.0005, +0.0016] | [+0.0000, +0.0021] | SIGN_SUPPORTED_POSITIVE | False | False |
| cov_a0.5_b0__add_g1.5 | 128 | D3_minus_D2_risk | -0.0004 | [-0.0008, -0.0000] | [-0.0011, +0.0003] | INCONCLUSIVE | False | False |
| cov_a0.5_b0__add_g1.5 | 512 | L_D2 | -0.0008 | [-0.0010, -0.0007] | [-0.0011, -0.0006] | SIGN_SUPPORTED_NEGATIVE | False | False |
| cov_a0.5_b0__add_g1.5 | 512 | L_D3 | -0.0010 | [-0.0011, -0.0009] | [-0.0012, -0.0007] | SIGN_SUPPORTED_NEGATIVE | False | False |
| cov_a0.5_b0__add_g1.5 | 512 | U | -0.0012 | [-0.0013, -0.0010] | [-0.0015, -0.0009] | SIGN_SUPPORTED_NEGATIVE | False | False |
| cov_a0.5_b0__add_g1.5 | 512 | G_D2 | +0.0003 | [+0.0002, +0.0004] | [+0.0001, +0.0005] | SIGN_SUPPORTED_POSITIVE | False | False |
| cov_a0.5_b0__add_g1.5 | 512 | G_D3 | +0.0002 | [+0.0001, +0.0003] | [+0.0000, +0.0003] | SIGN_SUPPORTED_POSITIVE | False | False |
| cov_a0.5_b0__add_g1.5 | 512 | D3_minus_D2_risk | -0.0002 | [-0.0002, -0.0001] | [-0.0003, +0.0000] | INCONCLUSIVE | False | False |
| cov_a0.5_b0__add_g1.5 | 2048 | L_D2 | -0.0002 | [-0.0002, -0.0002] | [-0.0002, -0.0001] | SIGN_SUPPORTED_NEGATIVE | False | False |
| cov_a0.5_b0__add_g1.5 | 2048 | L_D3 | -0.0002 | [-0.0002, -0.0002] | [-0.0003, -0.0002] | SIGN_SUPPORTED_NEGATIVE | False | False |
| cov_a0.5_b0__add_g1.5 | 2048 | U | -0.0002 | [-0.0003, -0.0002] | [-0.0003, -0.0002] | SIGN_SUPPORTED_NEGATIVE | False | False |
| cov_a0.5_b0__add_g1.5 | 2048 | G_D2 | +0.0000 | [+0.0000, +0.0001] | [+0.0000, +0.0001] | SIGN_SUPPORTED_POSITIVE | False | False |
| cov_a0.5_b0__add_g1.5 | 2048 | G_D3 | +0.0000 | [+0.0000, +0.0000] | [-0.0000, +0.0000] | INCONCLUSIVE | False | False |
| cov_a0.5_b0__add_g1.5 | 2048 | D3_minus_D2_risk | -0.0000 | [-0.0001, -0.0000] | [-0.0001, +0.0000] | INCONCLUSIVE | False | False |
| cov_a0.5_b0__int_pure_g1.0 | 32 | L_D2 | +0.0559 | [+0.0476, +0.0642] | [+0.0399, +0.0719] | SIGN_SUPPORTED_POSITIVE | True | False |
| cov_a0.5_b0__int_pure_g1.0 | 32 | L_D3 | +0.0462 | [+0.0395, +0.0528] | [+0.0334, +0.0590] | SIGN_SUPPORTED_POSITIVE | True | False |
| cov_a0.5_b0__int_pure_g1.0 | 32 | U | +0.0136 | [+0.0048, +0.0223] | [-0.0033, +0.0305] | INCONCLUSIVE | False | False |
| cov_a0.5_b0__int_pure_g1.0 | 32 | G_D2 | +0.0423 | [+0.0282, +0.0565] | [+0.0151, +0.0695] | SIGN_SUPPORTED_POSITIVE | True | False |
| cov_a0.5_b0__int_pure_g1.0 | 32 | G_D3 | +0.0326 | [+0.0210, +0.0442] | [+0.0103, +0.0549] | SIGN_SUPPORTED_POSITIVE | True | False |
| cov_a0.5_b0__int_pure_g1.0 | 32 | D3_minus_D2_risk | -0.0097 | [-0.0165, -0.0029] | [-0.0228, +0.0034] | INCONCLUSIVE | False | False |
| cov_a0.5_b0__int_pure_g1.0 | 128 | L_D2 | +0.0682 | [+0.0663, +0.0702] | [+0.0645, +0.0720] | SIGN_SUPPORTED_POSITIVE | True | False |
| cov_a0.5_b0__int_pure_g1.0 | 128 | L_D3 | +0.0585 | [+0.0576, +0.0595] | [+0.0567, +0.0604] | SIGN_SUPPORTED_POSITIVE | True | False |
| cov_a0.5_b0__int_pure_g1.0 | 128 | U | +0.0534 | [+0.0525, +0.0544] | [+0.0516, +0.0553] | SIGN_SUPPORTED_POSITIVE | True | False |
| cov_a0.5_b0__int_pure_g1.0 | 128 | G_D2 | +0.0148 | [+0.0128, +0.0167] | [+0.0110, +0.0185] | SIGN_SUPPORTED_POSITIVE | True | False |
| cov_a0.5_b0__int_pure_g1.0 | 128 | G_D3 | +0.0051 | [+0.0044, +0.0058] | [+0.0037, +0.0065] | SIGN_SUPPORTED_POSITIVE | True | False |
| cov_a0.5_b0__int_pure_g1.0 | 128 | D3_minus_D2_risk | -0.0097 | [-0.0113, -0.0081] | [-0.0128, -0.0066] | SIGN_SUPPORTED_NEGATIVE | False | True |
| cov_a0.5_b0__int_pure_g1.0 | 512 | L_D2 | +0.0728 | [+0.0720, +0.0736] | [+0.0712, +0.0743] | SIGN_SUPPORTED_POSITIVE | True | False |
| cov_a0.5_b0__int_pure_g1.0 | 512 | L_D3 | +0.0616 | [+0.0613, +0.0618] | [+0.0611, +0.0620] | SIGN_SUPPORTED_POSITIVE | True | False |
| cov_a0.5_b0__int_pure_g1.0 | 512 | U | +0.0604 | [+0.0602, +0.0606] | [+0.0601, +0.0608] | SIGN_SUPPORTED_POSITIVE | True | False |
| cov_a0.5_b0__int_pure_g1.0 | 512 | G_D2 | +0.0123 | [+0.0116, +0.0131] | [+0.0108, +0.0138] | SIGN_SUPPORTED_POSITIVE | True | False |
| cov_a0.5_b0__int_pure_g1.0 | 512 | G_D3 | +0.0011 | [+0.0010, +0.0012] | [+0.0009, +0.0013] | SIGN_SUPPORTED_POSITIVE | False | False |
| cov_a0.5_b0__int_pure_g1.0 | 512 | D3_minus_D2_risk | -0.0112 | [-0.0120, -0.0104] | [-0.0127, -0.0097] | SIGN_SUPPORTED_NEGATIVE | False | True |
| cov_a0.5_b0__int_pure_g1.0 | 2048 | L_D2 | +0.0738 | [+0.0734, +0.0741] | [+0.0731, +0.0745] | SIGN_SUPPORTED_POSITIVE | True | False |
| cov_a0.5_b0__int_pure_g1.0 | 2048 | L_D3 | +0.0621 | [+0.0620, +0.0621] | [+0.0620, +0.0622] | SIGN_SUPPORTED_POSITIVE | True | False |
| cov_a0.5_b0__int_pure_g1.0 | 2048 | U | +0.0618 | [+0.0617, +0.0618] | [+0.0617, +0.0619] | SIGN_SUPPORTED_POSITIVE | True | False |
| cov_a0.5_b0__int_pure_g1.0 | 2048 | G_D2 | +0.0120 | [+0.0117, +0.0124] | [+0.0114, +0.0127] | SIGN_SUPPORTED_POSITIVE | True | False |
| cov_a0.5_b0__int_pure_g1.0 | 2048 | G_D3 | +0.0003 | [+0.0003, +0.0003] | [+0.0003, +0.0004] | SIGN_SUPPORTED_POSITIVE | False | False |
| cov_a0.5_b0__int_pure_g1.0 | 2048 | D3_minus_D2_risk | -0.0117 | [-0.0121, -0.0113] | [-0.0124, -0.0110] | SIGN_SUPPORTED_NEGATIVE | False | True |
| cov_a0.5_b0__mixed_g1.5_d0.8 | 32 | L_D2 | +0.0225 | [+0.0185, +0.0265] | [+0.0148, +0.0302] | SIGN_SUPPORTED_POSITIVE | True | False |
| cov_a0.5_b0__mixed_g1.5_d0.8 | 32 | L_D3 | +0.0165 | [+0.0127, +0.0203] | [+0.0092, +0.0237] | SIGN_SUPPORTED_POSITIVE | True | False |
| cov_a0.5_b0__mixed_g1.5_d0.8 | 32 | U | -0.0000 | [-0.0047, +0.0047] | [-0.0091, +0.0090] | INCONCLUSIVE | False | False |
| cov_a0.5_b0__mixed_g1.5_d0.8 | 32 | G_D2 | +0.0225 | [+0.0159, +0.0291] | [+0.0098, +0.0353] | SIGN_SUPPORTED_POSITIVE | True | False |
| cov_a0.5_b0__mixed_g1.5_d0.8 | 32 | G_D3 | +0.0165 | [+0.0103, +0.0228] | [+0.0045, +0.0286] | SIGN_SUPPORTED_POSITIVE | True | False |
| cov_a0.5_b0__mixed_g1.5_d0.8 | 32 | D3_minus_D2_risk | -0.0060 | [-0.0098, -0.0022] | [-0.0134, +0.0014] | INCONCLUSIVE | False | False |
| cov_a0.5_b0__mixed_g1.5_d0.8 | 128 | L_D2 | +0.0295 | [+0.0276, +0.0313] | [+0.0259, +0.0330] | SIGN_SUPPORTED_POSITIVE | True | False |
| cov_a0.5_b0__mixed_g1.5_d0.8 | 128 | L_D3 | +0.0266 | [+0.0249, +0.0282] | [+0.0233, +0.0298] | SIGN_SUPPORTED_POSITIVE | True | False |
| cov_a0.5_b0__mixed_g1.5_d0.8 | 128 | U | +0.0205 | [+0.0189, +0.0220] | [+0.0175, +0.0235] | SIGN_SUPPORTED_POSITIVE | True | False |
| cov_a0.5_b0__mixed_g1.5_d0.8 | 128 | G_D2 | +0.0090 | [+0.0060, +0.0119] | [+0.0033, +0.0147] | SIGN_SUPPORTED_POSITIVE | True | False |
| cov_a0.5_b0__mixed_g1.5_d0.8 | 128 | G_D3 | +0.0061 | [+0.0032, +0.0090] | [+0.0005, +0.0117] | SIGN_SUPPORTED_POSITIVE | True | False |
| cov_a0.5_b0__mixed_g1.5_d0.8 | 128 | D3_minus_D2_risk | -0.0029 | [-0.0040, -0.0018] | [-0.0049, -0.0008] | SIGN_SUPPORTED_NEGATIVE | False | False |
| cov_a0.5_b0__mixed_g1.5_d0.8 | 512 | L_D2 | +0.0312 | [+0.0307, +0.0317] | [+0.0302, +0.0322] | SIGN_SUPPORTED_POSITIVE | True | False |
| cov_a0.5_b0__mixed_g1.5_d0.8 | 512 | L_D3 | +0.0273 | [+0.0270, +0.0276] | [+0.0267, +0.0279] | SIGN_SUPPORTED_POSITIVE | True | False |
| cov_a0.5_b0__mixed_g1.5_d0.8 | 512 | U | +0.0253 | [+0.0251, +0.0255] | [+0.0250, +0.0257] | SIGN_SUPPORTED_POSITIVE | True | False |
| cov_a0.5_b0__mixed_g1.5_d0.8 | 512 | G_D2 | +0.0059 | [+0.0053, +0.0064] | [+0.0048, +0.0069] | SIGN_SUPPORTED_POSITIVE | True | False |
| cov_a0.5_b0__mixed_g1.5_d0.8 | 512 | G_D3 | +0.0020 | [+0.0016, +0.0023] | [+0.0013, +0.0027] | SIGN_SUPPORTED_POSITIVE | False | False |
| cov_a0.5_b0__mixed_g1.5_d0.8 | 512 | D3_minus_D2_risk | -0.0039 | [-0.0044, -0.0034] | [-0.0048, -0.0029] | SIGN_SUPPORTED_NEGATIVE | False | False |
| cov_a0.5_b0__mixed_g1.5_d0.8 | 2048 | L_D2 | +0.0320 | [+0.0317, +0.0322] | [+0.0315, +0.0325] | SIGN_SUPPORTED_POSITIVE | True | False |
| cov_a0.5_b0__mixed_g1.5_d0.8 | 2048 | L_D3 | +0.0277 | [+0.0276, +0.0279] | [+0.0275, +0.0280] | SIGN_SUPPORTED_POSITIVE | True | False |
| cov_a0.5_b0__mixed_g1.5_d0.8 | 2048 | U | +0.0260 | [+0.0260, +0.0260] | [+0.0259, +0.0261] | SIGN_SUPPORTED_POSITIVE | True | False |
| cov_a0.5_b0__mixed_g1.5_d0.8 | 2048 | G_D2 | +0.0060 | [+0.0057, +0.0062] | [+0.0055, +0.0064] | SIGN_SUPPORTED_POSITIVE | True | False |
| cov_a0.5_b0__mixed_g1.5_d0.8 | 2048 | G_D3 | +0.0017 | [+0.0016, +0.0019] | [+0.0015, +0.0020] | SIGN_SUPPORTED_POSITIVE | False | False |
| cov_a0.5_b0__mixed_g1.5_d0.8 | 2048 | D3_minus_D2_risk | -0.0042 | [-0.0045, -0.0040] | [-0.0047, -0.0038] | SIGN_SUPPORTED_NEGATIVE | False | False |
| mixed_a0_b1.35__add_g1.5 | 32 | L_D2 | -0.0073 | [-0.0106, -0.0039] | [-0.0137, -0.0008] | SIGN_SUPPORTED_NEGATIVE | False | True |
| mixed_a0_b1.35__add_g1.5 | 32 | L_D3 | -0.0145 | [-0.0183, -0.0106] | [-0.0219, -0.0071] | SIGN_SUPPORTED_NEGATIVE | False | True |
| mixed_a0_b1.35__add_g1.5 | 32 | U | -0.0215 | [-0.0278, -0.0151] | [-0.0337, -0.0092] | SIGN_SUPPORTED_NEGATIVE | False | True |
| mixed_a0_b1.35__add_g1.5 | 32 | G_D2 | +0.0142 | [+0.0095, +0.0189] | [+0.0051, +0.0233] | SIGN_SUPPORTED_POSITIVE | True | False |
| mixed_a0_b1.35__add_g1.5 | 32 | G_D3 | +0.0070 | [+0.0026, +0.0114] | [-0.0015, +0.0155] | INCONCLUSIVE | False | False |
| mixed_a0_b1.35__add_g1.5 | 32 | D3_minus_D2_risk | -0.0072 | [-0.0094, -0.0050] | [-0.0115, -0.0029] | SIGN_SUPPORTED_NEGATIVE | False | True |
| mixed_a0_b1.35__add_g1.5 | 128 | L_D2 | -0.0010 | [-0.0018, -0.0002] | [-0.0026, +0.0006] | INCONCLUSIVE | False | False |
| mixed_a0_b1.35__add_g1.5 | 128 | L_D3 | -0.0041 | [-0.0050, -0.0032] | [-0.0059, -0.0024] | SIGN_SUPPORTED_NEGATIVE | False | False |
| mixed_a0_b1.35__add_g1.5 | 128 | U | -0.0065 | [-0.0080, -0.0049] | [-0.0094, -0.0035] | SIGN_SUPPORTED_NEGATIVE | False | True |
| mixed_a0_b1.35__add_g1.5 | 128 | G_D2 | +0.0055 | [+0.0034, +0.0076] | [+0.0014, +0.0095] | SIGN_SUPPORTED_POSITIVE | True | False |
| mixed_a0_b1.35__add_g1.5 | 128 | G_D3 | +0.0023 | [+0.0014, +0.0032] | [+0.0006, +0.0040] | SIGN_SUPPORTED_POSITIVE | False | False |
| mixed_a0_b1.35__add_g1.5 | 128 | D3_minus_D2_risk | -0.0031 | [-0.0045, -0.0018] | [-0.0058, -0.0005] | SIGN_SUPPORTED_NEGATIVE | False | False |
| mixed_a0_b1.35__add_g1.5 | 512 | L_D2 | -0.0007 | [-0.0008, -0.0005] | [-0.0009, -0.0004] | SIGN_SUPPORTED_NEGATIVE | False | False |
| mixed_a0_b1.35__add_g1.5 | 512 | L_D3 | -0.0010 | [-0.0011, -0.0009] | [-0.0012, -0.0008] | SIGN_SUPPORTED_NEGATIVE | False | False |
| mixed_a0_b1.35__add_g1.5 | 512 | U | -0.0012 | [-0.0013, -0.0010] | [-0.0014, -0.0009] | SIGN_SUPPORTED_NEGATIVE | False | False |
| mixed_a0_b1.35__add_g1.5 | 512 | G_D2 | +0.0005 | [+0.0004, +0.0006] | [+0.0002, +0.0007] | SIGN_SUPPORTED_POSITIVE | False | False |
| mixed_a0_b1.35__add_g1.5 | 512 | G_D3 | +0.0002 | [+0.0001, +0.0002] | [+0.0000, +0.0003] | SIGN_SUPPORTED_POSITIVE | False | False |
| mixed_a0_b1.35__add_g1.5 | 512 | D3_minus_D2_risk | -0.0003 | [-0.0004, -0.0002] | [-0.0005, -0.0001] | SIGN_SUPPORTED_NEGATIVE | False | False |
| mixed_a0_b1.35__add_g1.5 | 2048 | L_D2 | -0.0002 | [-0.0002, -0.0001] | [-0.0002, -0.0001] | SIGN_SUPPORTED_NEGATIVE | False | False |
| mixed_a0_b1.35__add_g1.5 | 2048 | L_D3 | -0.0002 | [-0.0002, -0.0002] | [-0.0003, -0.0002] | SIGN_SUPPORTED_NEGATIVE | False | False |
| mixed_a0_b1.35__add_g1.5 | 2048 | U | -0.0002 | [-0.0003, -0.0002] | [-0.0003, -0.0002] | SIGN_SUPPORTED_NEGATIVE | False | False |
| mixed_a0_b1.35__add_g1.5 | 2048 | G_D2 | +0.0001 | [+0.0000, +0.0001] | [+0.0000, +0.0001] | SIGN_SUPPORTED_POSITIVE | False | False |
| mixed_a0_b1.35__add_g1.5 | 2048 | G_D3 | +0.0000 | [-0.0000, +0.0000] | [-0.0000, +0.0000] | INCONCLUSIVE | False | False |
| mixed_a0_b1.35__add_g1.5 | 2048 | D3_minus_D2_risk | -0.0001 | [-0.0001, -0.0000] | [-0.0001, -0.0000] | SIGN_SUPPORTED_NEGATIVE | False | False |
| mixed_a0_b1.35__int_pure_g1.0 | 32 | L_D2 | +0.0629 | [+0.0549, +0.0710] | [+0.0475, +0.0784] | SIGN_SUPPORTED_POSITIVE | True | False |
| mixed_a0_b1.35__int_pure_g1.0 | 32 | L_D3 | +0.0432 | [+0.0383, +0.0481] | [+0.0338, +0.0527] | SIGN_SUPPORTED_POSITIVE | True | False |
| mixed_a0_b1.35__int_pure_g1.0 | 32 | U | +0.0136 | [+0.0041, +0.0231] | [-0.0047, +0.0318] | INCONCLUSIVE | False | False |
| mixed_a0_b1.35__int_pure_g1.0 | 32 | G_D2 | +0.0494 | [+0.0364, +0.0623] | [+0.0244, +0.0743] | SIGN_SUPPORTED_POSITIVE | True | False |
| mixed_a0_b1.35__int_pure_g1.0 | 32 | G_D3 | +0.0297 | [+0.0201, +0.0392] | [+0.0113, +0.0481] | SIGN_SUPPORTED_POSITIVE | True | False |
| mixed_a0_b1.35__int_pure_g1.0 | 32 | D3_minus_D2_risk | -0.0197 | [-0.0279, -0.0115] | [-0.0354, -0.0040] | SIGN_SUPPORTED_NEGATIVE | False | True |
| mixed_a0_b1.35__int_pure_g1.0 | 128 | L_D2 | +0.0668 | [+0.0648, +0.0688] | [+0.0630, +0.0706] | SIGN_SUPPORTED_POSITIVE | True | False |
| mixed_a0_b1.35__int_pure_g1.0 | 128 | L_D3 | +0.0548 | [+0.0539, +0.0558] | [+0.0530, +0.0566] | SIGN_SUPPORTED_POSITIVE | True | False |
| mixed_a0_b1.35__int_pure_g1.0 | 128 | U | +0.0525 | [+0.0518, +0.0533] | [+0.0511, +0.0540] | SIGN_SUPPORTED_POSITIVE | True | False |
| mixed_a0_b1.35__int_pure_g1.0 | 128 | G_D2 | +0.0142 | [+0.0125, +0.0160] | [+0.0109, +0.0176] | SIGN_SUPPORTED_POSITIVE | True | False |
| mixed_a0_b1.35__int_pure_g1.0 | 128 | G_D3 | +0.0023 | [+0.0017, +0.0028] | [+0.0012, +0.0033] | SIGN_SUPPORTED_POSITIVE | False | False |
| mixed_a0_b1.35__int_pure_g1.0 | 128 | D3_minus_D2_risk | -0.0120 | [-0.0137, -0.0102] | [-0.0153, -0.0086] | SIGN_SUPPORTED_NEGATIVE | False | True |
| mixed_a0_b1.35__int_pure_g1.0 | 512 | L_D2 | +0.0728 | [+0.0718, +0.0737] | [+0.0710, +0.0745] | SIGN_SUPPORTED_POSITIVE | True | False |
| mixed_a0_b1.35__int_pure_g1.0 | 512 | L_D3 | +0.0589 | [+0.0587, +0.0591] | [+0.0585, +0.0593] | SIGN_SUPPORTED_POSITIVE | True | False |
| mixed_a0_b1.35__int_pure_g1.0 | 512 | U | +0.0581 | [+0.0579, +0.0583] | [+0.0577, +0.0585] | SIGN_SUPPORTED_POSITIVE | True | False |
| mixed_a0_b1.35__int_pure_g1.0 | 512 | G_D2 | +0.0147 | [+0.0138, +0.0155] | [+0.0130, +0.0163] | SIGN_SUPPORTED_POSITIVE | True | False |
| mixed_a0_b1.35__int_pure_g1.0 | 512 | G_D3 | +0.0008 | [+0.0007, +0.0009] | [+0.0006, +0.0010] | SIGN_SUPPORTED_POSITIVE | False | False |
| mixed_a0_b1.35__int_pure_g1.0 | 512 | D3_minus_D2_risk | -0.0139 | [-0.0148, -0.0130] | [-0.0156, -0.0121] | SIGN_SUPPORTED_NEGATIVE | False | True |
| mixed_a0_b1.35__int_pure_g1.0 | 2048 | L_D2 | +0.0732 | [+0.0727, +0.0736] | [+0.0723, +0.0740] | SIGN_SUPPORTED_POSITIVE | True | False |
| mixed_a0_b1.35__int_pure_g1.0 | 2048 | L_D3 | +0.0595 | [+0.0594, +0.0595] | [+0.0594, +0.0596] | SIGN_SUPPORTED_POSITIVE | True | False |
| mixed_a0_b1.35__int_pure_g1.0 | 2048 | U | +0.0592 | [+0.0591, +0.0592] | [+0.0591, +0.0593] | SIGN_SUPPORTED_POSITIVE | True | False |
| mixed_a0_b1.35__int_pure_g1.0 | 2048 | G_D2 | +0.0140 | [+0.0136, +0.0144] | [+0.0132, +0.0148] | SIGN_SUPPORTED_POSITIVE | True | False |
| mixed_a0_b1.35__int_pure_g1.0 | 2048 | G_D3 | +0.0003 | [+0.0003, +0.0004] | [+0.0002, +0.0004] | SIGN_SUPPORTED_POSITIVE | False | False |
| mixed_a0_b1.35__int_pure_g1.0 | 2048 | D3_minus_D2_risk | -0.0137 | [-0.0141, -0.0132] | [-0.0145, -0.0128] | SIGN_SUPPORTED_NEGATIVE | False | True |
| mixed_a0_b1.35__mixed_g1.5_d0.8 | 32 | L_D2 | +0.0238 | [+0.0192, +0.0284] | [+0.0150, +0.0326] | SIGN_SUPPORTED_POSITIVE | True | False |
| mixed_a0_b1.35__mixed_g1.5_d0.8 | 32 | L_D3 | +0.0249 | [+0.0203, +0.0296] | [+0.0160, +0.0339] | SIGN_SUPPORTED_POSITIVE | True | False |
| mixed_a0_b1.35__mixed_g1.5_d0.8 | 32 | U | -0.0023 | [-0.0083, +0.0037] | [-0.0139, +0.0093] | INCONCLUSIVE | False | False |
| mixed_a0_b1.35__mixed_g1.5_d0.8 | 32 | G_D2 | +0.0261 | [+0.0208, +0.0313] | [+0.0160, +0.0362] | SIGN_SUPPORTED_POSITIVE | True | False |
| mixed_a0_b1.35__mixed_g1.5_d0.8 | 32 | G_D3 | +0.0272 | [+0.0200, +0.0345] | [+0.0133, +0.0412] | SIGN_SUPPORTED_POSITIVE | True | False |
| mixed_a0_b1.35__mixed_g1.5_d0.8 | 32 | D3_minus_D2_risk | +0.0012 | [-0.0034, +0.0057] | [-0.0076, +0.0099] | INCONCLUSIVE | False | False |
| mixed_a0_b1.35__mixed_g1.5_d0.8 | 128 | L_D2 | +0.0321 | [+0.0300, +0.0343] | [+0.0280, +0.0363] | SIGN_SUPPORTED_POSITIVE | True | False |
| mixed_a0_b1.35__mixed_g1.5_d0.8 | 128 | L_D3 | +0.0287 | [+0.0265, +0.0309] | [+0.0245, +0.0330] | SIGN_SUPPORTED_POSITIVE | True | False |
| mixed_a0_b1.35__mixed_g1.5_d0.8 | 128 | U | +0.0175 | [+0.0151, +0.0199] | [+0.0129, +0.0221] | SIGN_SUPPORTED_POSITIVE | True | False |
| mixed_a0_b1.35__mixed_g1.5_d0.8 | 128 | G_D2 | +0.0147 | [+0.0105, +0.0188] | [+0.0066, +0.0227] | SIGN_SUPPORTED_POSITIVE | True | False |
| mixed_a0_b1.35__mixed_g1.5_d0.8 | 128 | G_D3 | +0.0113 | [+0.0068, +0.0157] | [+0.0028, +0.0198] | SIGN_SUPPORTED_POSITIVE | True | False |
| mixed_a0_b1.35__mixed_g1.5_d0.8 | 128 | D3_minus_D2_risk | -0.0034 | [-0.0050, -0.0017] | [-0.0066, -0.0002] | SIGN_SUPPORTED_NEGATIVE | False | False |
| mixed_a0_b1.35__mixed_g1.5_d0.8 | 512 | L_D2 | +0.0282 | [+0.0279, +0.0285] | [+0.0276, +0.0288] | SIGN_SUPPORTED_POSITIVE | True | False |
| mixed_a0_b1.35__mixed_g1.5_d0.8 | 512 | L_D3 | +0.0267 | [+0.0264, +0.0271] | [+0.0262, +0.0273] | SIGN_SUPPORTED_POSITIVE | True | False |
| mixed_a0_b1.35__mixed_g1.5_d0.8 | 512 | U | +0.0248 | [+0.0246, +0.0250] | [+0.0245, +0.0252] | SIGN_SUPPORTED_POSITIVE | True | False |
| mixed_a0_b1.35__mixed_g1.5_d0.8 | 512 | G_D2 | +0.0034 | [+0.0030, +0.0037] | [+0.0027, +0.0040] | SIGN_SUPPORTED_POSITIVE | False | False |
| mixed_a0_b1.35__mixed_g1.5_d0.8 | 512 | G_D3 | +0.0019 | [+0.0016, +0.0023] | [+0.0012, +0.0026] | SIGN_SUPPORTED_POSITIVE | False | False |
| mixed_a0_b1.35__mixed_g1.5_d0.8 | 512 | D3_minus_D2_risk | -0.0015 | [-0.0020, -0.0010] | [-0.0025, -0.0005] | SIGN_SUPPORTED_NEGATIVE | False | False |
| mixed_a0_b1.35__mixed_g1.5_d0.8 | 2048 | L_D2 | +0.0276 | [+0.0275, +0.0278] | [+0.0274, +0.0279] | SIGN_SUPPORTED_POSITIVE | True | False |
| mixed_a0_b1.35__mixed_g1.5_d0.8 | 2048 | L_D3 | +0.0274 | [+0.0272, +0.0275] | [+0.0271, +0.0276] | SIGN_SUPPORTED_POSITIVE | True | False |
| mixed_a0_b1.35__mixed_g1.5_d0.8 | 2048 | U | +0.0259 | [+0.0258, +0.0259] | [+0.0258, +0.0259] | SIGN_SUPPORTED_POSITIVE | True | False |
| mixed_a0_b1.35__mixed_g1.5_d0.8 | 2048 | G_D2 | +0.0018 | [+0.0017, +0.0019] | [+0.0015, +0.0020] | SIGN_SUPPORTED_POSITIVE | False | False |
| mixed_a0_b1.35__mixed_g1.5_d0.8 | 2048 | G_D3 | +0.0015 | [+0.0014, +0.0016] | [+0.0013, +0.0018] | SIGN_SUPPORTED_POSITIVE | False | False |
| mixed_a0_b1.35__mixed_g1.5_d0.8 | 2048 | D3_minus_D2_risk | -0.0003 | [-0.0005, -0.0000] | [-0.0007, +0.0002] | INCONCLUSIVE | False | False |
| combined_a0.5_b1.2__add_g1.5 | 32 | L_D2 | -0.0040 | [-0.0070, -0.0010] | [-0.0097, +0.0018] | INCONCLUSIVE | False | False |
| combined_a0.5_b1.2__add_g1.5 | 32 | L_D3 | -0.0092 | [-0.0115, -0.0069] | [-0.0136, -0.0048] | SIGN_SUPPORTED_NEGATIVE | False | True |
| combined_a0.5_b1.2__add_g1.5 | 32 | U | -0.0176 | [-0.0232, -0.0119] | [-0.0285, -0.0067] | SIGN_SUPPORTED_NEGATIVE | False | True |
| combined_a0.5_b1.2__add_g1.5 | 32 | G_D2 | +0.0136 | [+0.0085, +0.0188] | [+0.0037, +0.0236] | SIGN_SUPPORTED_POSITIVE | True | False |
| combined_a0.5_b1.2__add_g1.5 | 32 | G_D3 | +0.0084 | [+0.0027, +0.0141] | [-0.0025, +0.0193] | INCONCLUSIVE | False | False |
| combined_a0.5_b1.2__add_g1.5 | 32 | D3_minus_D2_risk | -0.0052 | [-0.0089, -0.0016] | [-0.0122, +0.0018] | INCONCLUSIVE | False | False |
| combined_a0.5_b1.2__add_g1.5 | 128 | L_D2 | -0.0004 | [-0.0017, +0.0010] | [-0.0029, +0.0022] | INCONCLUSIVE | False | False |
| combined_a0.5_b1.2__add_g1.5 | 128 | L_D3 | -0.0033 | [-0.0040, -0.0026] | [-0.0046, -0.0020] | SIGN_SUPPORTED_NEGATIVE | False | False |
| combined_a0.5_b1.2__add_g1.5 | 128 | U | -0.0072 | [-0.0093, -0.0052] | [-0.0111, -0.0034] | SIGN_SUPPORTED_NEGATIVE | False | True |
| combined_a0.5_b1.2__add_g1.5 | 128 | G_D2 | +0.0069 | [+0.0040, +0.0098] | [+0.0013, +0.0125] | SIGN_SUPPORTED_POSITIVE | True | False |
| combined_a0.5_b1.2__add_g1.5 | 128 | G_D3 | +0.0039 | [+0.0018, +0.0061] | [-0.0001, +0.0080] | INCONCLUSIVE | False | False |
| combined_a0.5_b1.2__add_g1.5 | 128 | D3_minus_D2_risk | -0.0029 | [-0.0041, -0.0018] | [-0.0052, -0.0007] | SIGN_SUPPORTED_NEGATIVE | False | False |
| combined_a0.5_b1.2__add_g1.5 | 512 | L_D2 | -0.0003 | [-0.0005, -0.0002] | [-0.0006, -0.0001] | SIGN_SUPPORTED_NEGATIVE | False | False |
| combined_a0.5_b1.2__add_g1.5 | 512 | L_D3 | -0.0009 | [-0.0010, -0.0008] | [-0.0011, -0.0007] | SIGN_SUPPORTED_NEGATIVE | False | False |
| combined_a0.5_b1.2__add_g1.5 | 512 | U | -0.0010 | [-0.0012, -0.0009] | [-0.0013, -0.0008] | SIGN_SUPPORTED_NEGATIVE | False | False |
| combined_a0.5_b1.2__add_g1.5 | 512 | G_D2 | +0.0007 | [+0.0005, +0.0009] | [+0.0004, +0.0010] | SIGN_SUPPORTED_POSITIVE | False | False |
| combined_a0.5_b1.2__add_g1.5 | 512 | G_D3 | +0.0002 | [+0.0001, +0.0002] | [+0.0000, +0.0003] | SIGN_SUPPORTED_POSITIVE | False | False |
| combined_a0.5_b1.2__add_g1.5 | 512 | D3_minus_D2_risk | -0.0005 | [-0.0007, -0.0004] | [-0.0008, -0.0002] | SIGN_SUPPORTED_NEGATIVE | False | False |
| combined_a0.5_b1.2__add_g1.5 | 2048 | L_D2 | -0.0001 | [-0.0002, -0.0001] | [-0.0002, -0.0001] | SIGN_SUPPORTED_NEGATIVE | False | False |
| combined_a0.5_b1.2__add_g1.5 | 2048 | L_D3 | -0.0002 | [-0.0003, -0.0002] | [-0.0003, -0.0002] | SIGN_SUPPORTED_NEGATIVE | False | False |
| combined_a0.5_b1.2__add_g1.5 | 2048 | U | -0.0002 | [-0.0003, -0.0002] | [-0.0003, -0.0002] | SIGN_SUPPORTED_NEGATIVE | False | False |
| combined_a0.5_b1.2__add_g1.5 | 2048 | G_D2 | +0.0001 | [+0.0001, +0.0002] | [+0.0000, +0.0002] | SIGN_SUPPORTED_POSITIVE | False | False |
| combined_a0.5_b1.2__add_g1.5 | 2048 | G_D3 | +0.0000 | [-0.0000, +0.0000] | [-0.0000, +0.0000] | INCONCLUSIVE | False | False |
| combined_a0.5_b1.2__add_g1.5 | 2048 | D3_minus_D2_risk | -0.0001 | [-0.0001, -0.0001] | [-0.0002, -0.0000] | SIGN_SUPPORTED_NEGATIVE | False | False |
| combined_a0.5_b1.2__int_pure_g1.0 | 32 | L_D2 | +0.0566 | [+0.0477, +0.0656] | [+0.0394, +0.0738] | SIGN_SUPPORTED_POSITIVE | True | False |
| combined_a0.5_b1.2__int_pure_g1.0 | 32 | L_D3 | +0.0357 | [+0.0302, +0.0412] | [+0.0251, +0.0463] | SIGN_SUPPORTED_POSITIVE | True | False |
| combined_a0.5_b1.2__int_pure_g1.0 | 32 | U | +0.0036 | [-0.0070, +0.0142] | [-0.0168, +0.0239] | INCONCLUSIVE | False | False |
| combined_a0.5_b1.2__int_pure_g1.0 | 32 | G_D2 | +0.0530 | [+0.0394, +0.0666] | [+0.0269, +0.0792] | SIGN_SUPPORTED_POSITIVE | True | False |
| combined_a0.5_b1.2__int_pure_g1.0 | 32 | G_D3 | +0.0321 | [+0.0215, +0.0427] | [+0.0117, +0.0525] | SIGN_SUPPORTED_POSITIVE | True | False |
| combined_a0.5_b1.2__int_pure_g1.0 | 32 | D3_minus_D2_risk | -0.0209 | [-0.0299, -0.0119] | [-0.0382, -0.0036] | SIGN_SUPPORTED_NEGATIVE | False | True |
| combined_a0.5_b1.2__int_pure_g1.0 | 128 | L_D2 | +0.0667 | [+0.0640, +0.0694] | [+0.0615, +0.0719] | SIGN_SUPPORTED_POSITIVE | True | False |
| combined_a0.5_b1.2__int_pure_g1.0 | 128 | L_D3 | +0.0439 | [+0.0430, +0.0447] | [+0.0423, +0.0454] | SIGN_SUPPORTED_POSITIVE | True | False |
| combined_a0.5_b1.2__int_pure_g1.0 | 128 | U | +0.0423 | [+0.0415, +0.0430] | [+0.0408, +0.0437] | SIGN_SUPPORTED_POSITIVE | True | False |
| combined_a0.5_b1.2__int_pure_g1.0 | 128 | G_D2 | +0.0245 | [+0.0218, +0.0271] | [+0.0193, +0.0296] | SIGN_SUPPORTED_POSITIVE | True | False |
| combined_a0.5_b1.2__int_pure_g1.0 | 128 | G_D3 | +0.0016 | [+0.0010, +0.0021] | [+0.0005, +0.0026] | SIGN_SUPPORTED_POSITIVE | False | False |
| combined_a0.5_b1.2__int_pure_g1.0 | 128 | D3_minus_D2_risk | -0.0229 | [-0.0254, -0.0203] | [-0.0278, -0.0180] | SIGN_SUPPORTED_NEGATIVE | False | True |
| combined_a0.5_b1.2__int_pure_g1.0 | 512 | L_D2 | +0.0726 | [+0.0713, +0.0738] | [+0.0702, +0.0749] | SIGN_SUPPORTED_POSITIVE | True | False |
| combined_a0.5_b1.2__int_pure_g1.0 | 512 | L_D3 | +0.0475 | [+0.0473, +0.0477] | [+0.0471, +0.0479] | SIGN_SUPPORTED_POSITIVE | True | False |
| combined_a0.5_b1.2__int_pure_g1.0 | 512 | U | +0.0470 | [+0.0468, +0.0472] | [+0.0466, +0.0474] | SIGN_SUPPORTED_POSITIVE | True | False |
| combined_a0.5_b1.2__int_pure_g1.0 | 512 | G_D2 | +0.0256 | [+0.0244, +0.0267] | [+0.0234, +0.0278] | SIGN_SUPPORTED_POSITIVE | True | False |
| combined_a0.5_b1.2__int_pure_g1.0 | 512 | G_D3 | +0.0005 | [+0.0004, +0.0006] | [+0.0003, +0.0008] | SIGN_SUPPORTED_POSITIVE | False | False |
| combined_a0.5_b1.2__int_pure_g1.0 | 512 | D3_minus_D2_risk | -0.0251 | [-0.0262, -0.0239] | [-0.0273, -0.0228] | SIGN_SUPPORTED_NEGATIVE | False | True |
| combined_a0.5_b1.2__int_pure_g1.0 | 2048 | L_D2 | +0.0732 | [+0.0726, +0.0738] | [+0.0720, +0.0744] | SIGN_SUPPORTED_POSITIVE | True | False |
| combined_a0.5_b1.2__int_pure_g1.0 | 2048 | L_D3 | +0.0480 | [+0.0480, +0.0481] | [+0.0479, +0.0481] | SIGN_SUPPORTED_POSITIVE | True | False |
| combined_a0.5_b1.2__int_pure_g1.0 | 2048 | U | +0.0478 | [+0.0477, +0.0478] | [+0.0477, +0.0479] | SIGN_SUPPORTED_POSITIVE | True | False |
| combined_a0.5_b1.2__int_pure_g1.0 | 2048 | G_D2 | +0.0254 | [+0.0248, +0.0260] | [+0.0242, +0.0266] | SIGN_SUPPORTED_POSITIVE | True | False |
| combined_a0.5_b1.2__int_pure_g1.0 | 2048 | G_D3 | +0.0003 | [+0.0002, +0.0003] | [+0.0002, +0.0003] | SIGN_SUPPORTED_POSITIVE | False | False |
| combined_a0.5_b1.2__int_pure_g1.0 | 2048 | D3_minus_D2_risk | -0.0252 | [-0.0258, -0.0245] | [-0.0264, -0.0239] | SIGN_SUPPORTED_NEGATIVE | False | True |
| combined_a0.5_b1.2__mixed_g1.5_d0.8 | 32 | L_D2 | +0.0338 | [+0.0284, +0.0393] | [+0.0233, +0.0444] | SIGN_SUPPORTED_POSITIVE | True | False |
| combined_a0.5_b1.2__mixed_g1.5_d0.8 | 32 | L_D3 | +0.0258 | [+0.0204, +0.0313] | [+0.0154, +0.0363] | SIGN_SUPPORTED_POSITIVE | True | False |
| combined_a0.5_b1.2__mixed_g1.5_d0.8 | 32 | U | +0.0015 | [-0.0044, +0.0075] | [-0.0100, +0.0130] | INCONCLUSIVE | False | False |
| combined_a0.5_b1.2__mixed_g1.5_d0.8 | 32 | G_D2 | +0.0323 | [+0.0243, +0.0403] | [+0.0169, +0.0477] | SIGN_SUPPORTED_POSITIVE | True | False |
| combined_a0.5_b1.2__mixed_g1.5_d0.8 | 32 | G_D3 | +0.0243 | [+0.0157, +0.0329] | [+0.0078, +0.0408] | SIGN_SUPPORTED_POSITIVE | True | False |
| combined_a0.5_b1.2__mixed_g1.5_d0.8 | 32 | D3_minus_D2_risk | -0.0080 | [-0.0141, -0.0018] | [-0.0198, +0.0039] | INCONCLUSIVE | False | False |
| combined_a0.5_b1.2__mixed_g1.5_d0.8 | 128 | L_D2 | +0.0329 | [+0.0297, +0.0361] | [+0.0267, +0.0391] | SIGN_SUPPORTED_POSITIVE | True | False |
| combined_a0.5_b1.2__mixed_g1.5_d0.8 | 128 | L_D3 | +0.0236 | [+0.0215, +0.0256] | [+0.0196, +0.0275] | SIGN_SUPPORTED_POSITIVE | True | False |
| combined_a0.5_b1.2__mixed_g1.5_d0.8 | 128 | U | +0.0153 | [+0.0135, +0.0171] | [+0.0118, +0.0188] | SIGN_SUPPORTED_POSITIVE | True | False |
| combined_a0.5_b1.2__mixed_g1.5_d0.8 | 128 | G_D2 | +0.0176 | [+0.0131, +0.0222] | [+0.0089, +0.0264] | SIGN_SUPPORTED_POSITIVE | True | False |
| combined_a0.5_b1.2__mixed_g1.5_d0.8 | 128 | G_D3 | +0.0083 | [+0.0047, +0.0119] | [+0.0013, +0.0153] | SIGN_SUPPORTED_POSITIVE | True | False |
| combined_a0.5_b1.2__mixed_g1.5_d0.8 | 128 | D3_minus_D2_risk | -0.0094 | [-0.0119, -0.0068] | [-0.0142, -0.0045] | SIGN_SUPPORTED_NEGATIVE | False | True |
| combined_a0.5_b1.2__mixed_g1.5_d0.8 | 512 | L_D2 | +0.0285 | [+0.0280, +0.0291] | [+0.0275, +0.0295] | SIGN_SUPPORTED_POSITIVE | True | False |
| combined_a0.5_b1.2__mixed_g1.5_d0.8 | 512 | L_D3 | +0.0230 | [+0.0226, +0.0233] | [+0.0224, +0.0236] | SIGN_SUPPORTED_POSITIVE | True | False |
| combined_a0.5_b1.2__mixed_g1.5_d0.8 | 512 | U | +0.0211 | [+0.0209, +0.0213] | [+0.0208, +0.0215] | SIGN_SUPPORTED_POSITIVE | True | False |
| combined_a0.5_b1.2__mixed_g1.5_d0.8 | 512 | G_D2 | +0.0074 | [+0.0069, +0.0080] | [+0.0064, +0.0085] | SIGN_SUPPORTED_POSITIVE | True | False |
| combined_a0.5_b1.2__mixed_g1.5_d0.8 | 512 | G_D3 | +0.0018 | [+0.0015, +0.0021] | [+0.0013, +0.0024] | SIGN_SUPPORTED_POSITIVE | False | False |
| combined_a0.5_b1.2__mixed_g1.5_d0.8 | 512 | D3_minus_D2_risk | -0.0056 | [-0.0063, -0.0049] | [-0.0069, -0.0043] | SIGN_SUPPORTED_NEGATIVE | False | True |
| combined_a0.5_b1.2__mixed_g1.5_d0.8 | 2048 | L_D2 | +0.0284 | [+0.0281, +0.0286] | [+0.0279, +0.0288] | SIGN_SUPPORTED_POSITIVE | True | False |
| combined_a0.5_b1.2__mixed_g1.5_d0.8 | 2048 | L_D3 | +0.0240 | [+0.0238, +0.0241] | [+0.0237, +0.0243] | SIGN_SUPPORTED_POSITIVE | True | False |
| combined_a0.5_b1.2__mixed_g1.5_d0.8 | 2048 | U | +0.0221 | [+0.0221, +0.0221] | [+0.0220, +0.0222] | SIGN_SUPPORTED_POSITIVE | True | False |
| combined_a0.5_b1.2__mixed_g1.5_d0.8 | 2048 | G_D2 | +0.0063 | [+0.0060, +0.0065] | [+0.0058, +0.0067] | SIGN_SUPPORTED_POSITIVE | True | False |
| combined_a0.5_b1.2__mixed_g1.5_d0.8 | 2048 | G_D3 | +0.0019 | [+0.0017, +0.0020] | [+0.0016, +0.0022] | SIGN_SUPPORTED_POSITIVE | False | False |
| combined_a0.5_b1.2__mixed_g1.5_d0.8 | 2048 | D3_minus_D2_risk | -0.0044 | [-0.0047, -0.0041] | [-0.0050, -0.0037] | SIGN_SUPPORTED_NEGATIVE | False | False |

## Table A8. Finite-sample reversal frequencies (M=48 each, exact Clopper-Pearson)

| condition | n | strict freq | strict CP unadj | strict CP adj | practical freq | practical CP unadj | practical CP adj |
|---|---|---|---|---|---|---|---|
| indep_a0_b0__add_g1.5 | 32 | +0.052 | [+0.034, +0.075] | [+0.025, +0.093] | +0.002 | [+0.000, +0.011] | [+0.000, +0.020] |
| indep_a0_b0__add_g1.5 | 128 | +0.016 | [+0.007, +0.031] | [+0.004, +0.044] | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] |
| indep_a0_b0__add_g1.5 | 512 | +0.016 | [+0.007, +0.031] | [+0.004, +0.044] | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] |
| indep_a0_b0__add_g1.5 | 2048 | +0.012 | [+0.004, +0.026] | [+0.002, +0.038] | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] |
| indep_a0_b0__int_pure_g1.0 | 32 | +0.006 | [+0.001, +0.017] | [+0.000, +0.027] | +0.006 | [+0.001, +0.017] | [+0.000, +0.027] |
| indep_a0_b0__int_pure_g1.0 | 128 | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] |
| indep_a0_b0__int_pure_g1.0 | 512 | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] |
| indep_a0_b0__int_pure_g1.0 | 2048 | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] |
| indep_a0_b0__mixed_g1.5_d0.8 | 32 | +0.028 | [+0.015, +0.047] | [+0.010, +0.061] | +0.014 | [+0.006, +0.029] | [+0.003, +0.041] |
| indep_a0_b0__mixed_g1.5_d0.8 | 128 | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] |
| indep_a0_b0__mixed_g1.5_d0.8 | 512 | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] |
| indep_a0_b0__mixed_g1.5_d0.8 | 2048 | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] |
| cov_a0.5_b0__add_g1.5 | 32 | +0.212 | [+0.177, +0.250] | [+0.156, +0.277] | +0.048 | [+0.031, +0.071] | [+0.022, +0.088] |
| cov_a0.5_b0__add_g1.5 | 128 | +0.214 | [+0.179, +0.253] | [+0.157, +0.279] | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] |
| cov_a0.5_b0__add_g1.5 | 512 | +0.230 | [+0.194, +0.269] | [+0.172, +0.297] | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] |
| cov_a0.5_b0__add_g1.5 | 2048 | +0.268 | [+0.230, +0.309] | [+0.206, +0.337] | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] |
| cov_a0.5_b0__int_pure_g1.0 | 32 | +0.018 | [+0.008, +0.034] | [+0.004, +0.047] | +0.014 | [+0.006, +0.029] | [+0.003, +0.041] |
| cov_a0.5_b0__int_pure_g1.0 | 128 | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] |
| cov_a0.5_b0__int_pure_g1.0 | 512 | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] |
| cov_a0.5_b0__int_pure_g1.0 | 2048 | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] |
| cov_a0.5_b0__mixed_g1.5_d0.8 | 32 | +0.064 | [+0.044, +0.089] | [+0.034, +0.108] | +0.048 | [+0.031, +0.071] | [+0.022, +0.088] |
| cov_a0.5_b0__mixed_g1.5_d0.8 | 128 | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] |
| cov_a0.5_b0__mixed_g1.5_d0.8 | 512 | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] |
| cov_a0.5_b0__mixed_g1.5_d0.8 | 2048 | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] |
| mixed_a0_b1.35__add_g1.5 | 32 | +0.326 | [+0.285, +0.369] | [+0.259, +0.398] | +0.112 | [+0.086, +0.143] | [+0.071, +0.165] |
| mixed_a0_b1.35__add_g1.5 | 128 | +0.306 | [+0.266, +0.348] | [+0.241, +0.377] | +0.038 | [+0.023, +0.059] | [+0.016, +0.075] |
| mixed_a0_b1.35__add_g1.5 | 512 | +0.300 | [+0.260, +0.342] | [+0.235, +0.371] | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] |
| mixed_a0_b1.35__add_g1.5 | 2048 | +0.302 | [+0.262, +0.344] | [+0.237, +0.373] | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] |
| mixed_a0_b1.35__int_pure_g1.0 | 32 | +0.030 | [+0.017, +0.049] | [+0.011, +0.064] | +0.030 | [+0.017, +0.049] | [+0.011, +0.064] |
| mixed_a0_b1.35__int_pure_g1.0 | 128 | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] |
| mixed_a0_b1.35__int_pure_g1.0 | 512 | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] |
| mixed_a0_b1.35__int_pure_g1.0 | 2048 | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] |
| mixed_a0_b1.35__mixed_g1.5_d0.8 | 32 | +0.066 | [+0.046, +0.091] | [+0.035, +0.110] | +0.046 | [+0.029, +0.068] | [+0.021, +0.085] |
| mixed_a0_b1.35__mixed_g1.5_d0.8 | 128 | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] |
| mixed_a0_b1.35__mixed_g1.5_d0.8 | 512 | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] |
| mixed_a0_b1.35__mixed_g1.5_d0.8 | 2048 | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] |
| combined_a0.5_b1.2__add_g1.5 | 32 | +0.362 | [+0.320, +0.406] | [+0.293, +0.435] | +0.136 | [+0.107, +0.169] | [+0.090, +0.193] |
| combined_a0.5_b1.2__add_g1.5 | 128 | +0.378 | [+0.335, +0.422] | [+0.308, +0.452] | +0.052 | [+0.034, +0.075] | [+0.025, +0.093] |
| combined_a0.5_b1.2__add_g1.5 | 512 | +0.402 | [+0.359, +0.446] | [+0.331, +0.476] | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] |
| combined_a0.5_b1.2__add_g1.5 | 2048 | +0.344 | [+0.302, +0.387] | [+0.276, +0.417] | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] |
| combined_a0.5_b1.2__int_pure_g1.0 | 32 | +0.022 | [+0.011, +0.039] | [+0.006, +0.053] | +0.022 | [+0.011, +0.039] | [+0.006, +0.053] |
| combined_a0.5_b1.2__int_pure_g1.0 | 128 | +0.002 | [+0.000, +0.011] | [+0.000, +0.020] | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] |
| combined_a0.5_b1.2__int_pure_g1.0 | 512 | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] |
| combined_a0.5_b1.2__int_pure_g1.0 | 2048 | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] |
| combined_a0.5_b1.2__mixed_g1.5_d0.8 | 32 | +0.070 | [+0.049, +0.096] | [+0.038, +0.115] | +0.036 | [+0.021, +0.056] | [+0.015, +0.072] |
| combined_a0.5_b1.2__mixed_g1.5_d0.8 | 128 | +0.006 | [+0.001, +0.017] | [+0.000, +0.027] | +0.006 | [+0.001, +0.017] | [+0.000, +0.027] |
| combined_a0.5_b1.2__mixed_g1.5_d0.8 | 512 | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] |
| combined_a0.5_b1.2__mixed_g1.5_d0.8 | 2048 | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] | +0.000 | [+0.000, +0.007] | [+0.000, +0.015] |

## Table A9. Fixed-teacher auxiliary track summary and family

| fixed condition | n | strict freq | practical freq | L_D2 | L_D3 | D3-D2 risk | logit err D3 | logit err D2 | risk D3-D2 est error |
|---|---|---|---|---|---|---|---|---|---|
| proposed_mixed_additive | 32 | +0.680 | +0.556 | +0.01924 | -0.05553 | -0.07477 | +0.24136 | +0.18087 | +0.00377 |
| proposed_mixed_additive | 128 | +0.820 | +0.762 | +0.01780 | -0.06091 | -0.07871 | +0.11446 | +0.09158 | -0.00017 |
| proposed_mixed_additive | 512 | +0.940 | +0.864 | +0.01524 | -0.06292 | -0.07816 | +0.05579 | +0.04527 | +0.00038 |
| proposed_mixed_additive | 2048 | +1.000 | +0.988 | +0.01518 | -0.06348 | -0.07866 | +0.02729 | +0.02150 | -0.00012 |
| independent_additive_control | 32 | +0.004 | +0.004 | -0.07465 | -0.06921 | +0.00544 | +0.26674 | +0.17493 | +0.00544 |
| independent_additive_control | 128 | +0.000 | +0.000 | -0.07798 | -0.07765 | +0.00033 | +0.12600 | +0.09181 | +0.00033 |
| independent_additive_control | 512 | +0.000 | +0.000 | -0.07978 | -0.07971 | +0.00007 | +0.06133 | +0.04461 | +0.00007 |
| independent_additive_control | 2048 | +0.000 | +0.000 | -0.07994 | -0.07987 | +0.00007 | +0.03181 | +0.02266 | +0.00007 |

### Fixed-teacher primary rows (M=40)

| fixed condition | n | estimand | mean | unadj CI | adj CI | decision |
|---|---|---|---|---|---|---|
| proposed_mixed_additive | 32 | L_D2 | +0.0192 | [+0.0161, +0.0224] | [+0.0140, +0.0245] | SIGN_SUPPORTED_POSITIVE |
| proposed_mixed_additive | 32 | L_D3 | -0.0555 | [-0.0585, -0.0525] | [-0.0605, -0.0506] | SIGN_SUPPORTED_NEGATIVE |
| proposed_mixed_additive | 32 | D3_minus_D2_risk | -0.0748 | [-0.0774, -0.0721] | [-0.0791, -0.0704] | SIGN_SUPPORTED_NEGATIVE |
| proposed_mixed_additive | 32 | logit_error_D3_D2 | +0.4077 | [+0.3969, +0.4185] | [+0.3898, +0.4256] | SIGN_SUPPORTED_POSITIVE |
| proposed_mixed_additive | 32 | risk_error_D3_D2 | +0.0038 | [+0.0011, +0.0064] | [-0.0006, +0.0081] | INCONCLUSIVE |
| proposed_mixed_additive | 128 | L_D2 | +0.0178 | [+0.0161, +0.0195] | [+0.0150, +0.0206] | SIGN_SUPPORTED_POSITIVE |
| proposed_mixed_additive | 128 | L_D3 | -0.0609 | [-0.0622, -0.0596] | [-0.0630, -0.0588] | SIGN_SUPPORTED_NEGATIVE |
| proposed_mixed_additive | 128 | D3_minus_D2_risk | -0.0787 | [-0.0799, -0.0775] | [-0.0806, -0.0768] | SIGN_SUPPORTED_NEGATIVE |
| proposed_mixed_additive | 128 | logit_error_D3_D2 | +0.3770 | [+0.3718, +0.3822] | [+0.3684, +0.3855] | SIGN_SUPPORTED_POSITIVE |
| proposed_mixed_additive | 128 | risk_error_D3_D2 | -0.0002 | [-0.0013, +0.0010] | [-0.0021, +0.0018] | INCONCLUSIVE |
| proposed_mixed_additive | 512 | L_D2 | +0.0152 | [+0.0144, +0.0161] | [+0.0139, +0.0166] | SIGN_SUPPORTED_POSITIVE |
| proposed_mixed_additive | 512 | L_D3 | -0.0629 | [-0.0635, -0.0623] | [-0.0639, -0.0619] | SIGN_SUPPORTED_NEGATIVE |
| proposed_mixed_additive | 512 | D3_minus_D2_risk | -0.0782 | [-0.0787, -0.0776] | [-0.0791, -0.0772] | SIGN_SUPPORTED_NEGATIVE |
| proposed_mixed_additive | 512 | logit_error_D3_D2 | +0.3682 | [+0.3657, +0.3707] | [+0.3640, +0.3724] | SIGN_SUPPORTED_POSITIVE |
| proposed_mixed_additive | 512 | risk_error_D3_D2 | +0.0004 | [-0.0002, +0.0009] | [-0.0005, +0.0013] | INCONCLUSIVE |
| proposed_mixed_additive | 2048 | L_D2 | +0.0152 | [+0.0148, +0.0156] | [+0.0145, +0.0158] | SIGN_SUPPORTED_POSITIVE |
| proposed_mixed_additive | 2048 | L_D3 | -0.0635 | [-0.0638, -0.0632] | [-0.0640, -0.0630] | SIGN_SUPPORTED_NEGATIVE |
| proposed_mixed_additive | 2048 | D3_minus_D2_risk | -0.0787 | [-0.0789, -0.0784] | [-0.0791, -0.0782] | SIGN_SUPPORTED_NEGATIVE |
| proposed_mixed_additive | 2048 | logit_error_D3_D2 | +0.3690 | [+0.3678, +0.3702] | [+0.3670, +0.3709] | SIGN_SUPPORTED_POSITIVE |
| proposed_mixed_additive | 2048 | risk_error_D3_D2 | -0.0001 | [-0.0004, +0.0001] | [-0.0006, +0.0003] | INCONCLUSIVE |
| independent_additive_control | 32 | L_D2 | -0.0746 | [-0.0780, -0.0713] | [-0.0801, -0.0692] | SIGN_SUPPORTED_NEGATIVE |
| independent_additive_control | 32 | L_D3 | -0.0692 | [-0.0738, -0.0646] | [-0.0769, -0.0616] | SIGN_SUPPORTED_NEGATIVE |
| independent_additive_control | 32 | D3_minus_D2_risk | +0.0054 | [+0.0025, +0.0084] | [+0.0006, +0.0103] | SIGN_SUPPORTED_POSITIVE |
| independent_additive_control | 32 | logit_error_D3_D2 | +0.1806 | [+0.1708, +0.1905] | [+0.1643, +0.1970] | SIGN_SUPPORTED_POSITIVE |
| independent_additive_control | 32 | risk_error_D3_D2 | +0.0054 | [+0.0025, +0.0084] | [+0.0006, +0.0103] | SIGN_SUPPORTED_POSITIVE |
| independent_additive_control | 128 | L_D2 | -0.0780 | [-0.0797, -0.0763] | [-0.0808, -0.0751] | SIGN_SUPPORTED_NEGATIVE |
| independent_additive_control | 128 | L_D3 | -0.0776 | [-0.0797, -0.0756] | [-0.0811, -0.0742] | SIGN_SUPPORTED_NEGATIVE |
| independent_additive_control | 128 | D3_minus_D2_risk | +0.0003 | [-0.0009, +0.0016] | [-0.0017, +0.0024] | INCONCLUSIVE |
| independent_additive_control | 128 | logit_error_D3_D2 | +0.0799 | [+0.0761, +0.0838] | [+0.0736, +0.0862] | SIGN_SUPPORTED_POSITIVE |
| independent_additive_control | 128 | risk_error_D3_D2 | +0.0003 | [-0.0009, +0.0016] | [-0.0017, +0.0024] | INCONCLUSIVE |
| independent_additive_control | 512 | L_D2 | -0.0798 | [-0.0805, -0.0790] | [-0.0810, -0.0785] | SIGN_SUPPORTED_NEGATIVE |
| independent_additive_control | 512 | L_D3 | -0.0797 | [-0.0806, -0.0788] | [-0.0812, -0.0782] | SIGN_SUPPORTED_NEGATIVE |
| independent_additive_control | 512 | D3_minus_D2_risk | +0.0001 | [-0.0005, +0.0006] | [-0.0009, +0.0010] | INCONCLUSIVE |
| independent_additive_control | 512 | logit_error_D3_D2 | +0.0393 | [+0.0374, +0.0412] | [+0.0362, +0.0425] | SIGN_SUPPORTED_POSITIVE |
| independent_additive_control | 512 | risk_error_D3_D2 | +0.0001 | [-0.0005, +0.0006] | [-0.0009, +0.0010] | INCONCLUSIVE |
| independent_additive_control | 2048 | L_D2 | -0.0799 | [-0.0804, -0.0795] | [-0.0806, -0.0792] | SIGN_SUPPORTED_NEGATIVE |
| independent_additive_control | 2048 | L_D3 | -0.0799 | [-0.0804, -0.0793] | [-0.0807, -0.0790] | SIGN_SUPPORTED_NEGATIVE |
| independent_additive_control | 2048 | D3_minus_D2_risk | +0.0001 | [-0.0002, +0.0004] | [-0.0004, +0.0005] | INCONCLUSIVE |
| independent_additive_control | 2048 | logit_error_D3_D2 | +0.0196 | [+0.0187, +0.0205] | [+0.0180, +0.0211] | SIGN_SUPPORTED_POSITIVE |
| independent_additive_control | 2048 | risk_error_D3_D2 | +0.0001 | [-0.0002, +0.0004] | [-0.0004, +0.0005] | INCONCLUSIVE |

## Table A10. Out-of-sample moment-predictor held-out performance

| condition | n | risk R² | risk MAE | risk Pear | risk Spear | logit R² | logit MAE | logit Pear | logit Spear |
|---|---|---|---|---|---|---|---|---|---|
| indep_a0_b0__add_g1.5 | 32 | +0.394 | +0.0072 | +0.662 | -0.155 | +0.9916 | +0.0075 | +0.996 | +0.985 |
| indep_a0_b0__add_g1.5 | 128 | -0.293 | +0.0006 | -0.203 | -0.106 | +0.9972 | +0.0006 | +0.999 | +0.999 |
| indep_a0_b0__add_g1.5 | 512 | +0.090 | +0.0001 | +0.321 | +0.050 | +0.9995 | +0.0001 | +1.000 | +1.000 |
| indep_a0_b0__add_g1.5 | 2048 | -0.035 | +0.0000 | +0.017 | -0.004 | +0.9998 | +0.0000 | +1.000 | +1.000 |
| indep_a0_b0__int_pure_g1.0 | 32 | -0.155 | +0.0145 | +0.060 | +0.008 | +0.9826 | +0.0115 | +0.991 | +0.993 |
| indep_a0_b0__int_pure_g1.0 | 128 | +0.019 | +0.0030 | +0.221 | +0.139 | +0.9958 | +0.0022 | +0.998 | +0.998 |
| indep_a0_b0__int_pure_g1.0 | 512 | -0.018 | +0.0007 | +0.133 | +0.173 | +0.9987 | +0.0006 | +0.999 | +0.999 |
| indep_a0_b0__int_pure_g1.0 | 2048 | -0.024 | +0.0002 | +0.065 | +0.076 | +0.9997 | +0.0001 | +1.000 | +1.000 |
| indep_a0_b0__mixed_g1.5_d0.8 | 32 | +0.002 | +0.0148 | +0.405 | +0.179 | +0.9854 | +0.0120 | +0.993 | +0.998 |
| indep_a0_b0__mixed_g1.5_d0.8 | 128 | -0.259 | +0.0023 | -0.162 | +0.068 | +0.9955 | +0.0022 | +0.998 | +0.998 |
| indep_a0_b0__mixed_g1.5_d0.8 | 512 | +0.209 | +0.0005 | +0.463 | +0.372 | +0.9989 | +0.0004 | +0.999 | +0.999 |
| indep_a0_b0__mixed_g1.5_d0.8 | 2048 | +0.240 | +0.0002 | +0.521 | +0.505 | +0.9997 | +0.0001 | +1.000 | +1.000 |
| cov_a0.5_b0__add_g1.5 | 32 | +0.274 | +0.0131 | +0.576 | +0.141 | +0.9803 | +0.0142 | +0.990 | +0.997 |
| cov_a0.5_b0__add_g1.5 | 128 | +0.041 | +0.0022 | +0.219 | +0.119 | +0.9975 | +0.0016 | +0.999 | +0.999 |
| cov_a0.5_b0__add_g1.5 | 512 | -0.043 | +0.0006 | -0.037 | +0.014 | +0.9999 | +0.0002 | +1.000 | +1.000 |
| cov_a0.5_b0__add_g1.5 | 2048 | -0.070 | +0.0002 | -0.013 | +0.006 | +1.0000 | +0.0000 | +1.000 | +1.000 |
| cov_a0.5_b0__int_pure_g1.0 | 32 | +0.046 | +0.0290 | +0.308 | +0.009 | +0.9829 | +0.0197 | +0.992 | +0.996 |
| cov_a0.5_b0__int_pure_g1.0 | 128 | +0.141 | +0.0129 | +0.377 | +0.308 | +0.9967 | +0.0049 | +0.998 | +0.999 |
| cov_a0.5_b0__int_pure_g1.0 | 512 | +0.210 | +0.0065 | +0.460 | +0.391 | +0.9987 | +0.0014 | +0.999 | +0.999 |
| cov_a0.5_b0__int_pure_g1.0 | 2048 | +0.132 | +0.0029 | +0.371 | +0.328 | +0.9996 | +0.0004 | +1.000 | +1.000 |
| cov_a0.5_b0__mixed_g1.5_d0.8 | 32 | -0.238 | +0.0230 | -0.255 | -0.168 | +0.9834 | +0.0210 | +0.992 | +0.996 |
| cov_a0.5_b0__mixed_g1.5_d0.8 | 128 | -0.221 | +0.0087 | -0.159 | +0.143 | +0.9987 | +0.0040 | +0.999 | +0.999 |
| cov_a0.5_b0__mixed_g1.5_d0.8 | 512 | +0.041 | +0.0042 | +0.208 | +0.150 | +0.9991 | +0.0012 | +1.000 | +0.999 |
| cov_a0.5_b0__mixed_g1.5_d0.8 | 2048 | +0.027 | +0.0022 | +0.239 | +0.235 | +0.9998 | +0.0003 | +1.000 | +1.000 |
| mixed_a0_b1.35__add_g1.5 | 32 | -0.067 | +0.0146 | +0.134 | +0.087 | +0.9892 | +0.0124 | +0.996 | +0.996 |
| mixed_a0_b1.35__add_g1.5 | 128 | +0.782 | +0.0054 | +0.900 | +0.046 | +0.9991 | +0.0025 | +1.000 | +0.999 |
| mixed_a0_b1.35__add_g1.5 | 512 | +0.015 | +0.0007 | +0.227 | +0.238 | +0.9995 | +0.0005 | +1.000 | +1.000 |
| mixed_a0_b1.35__add_g1.5 | 2048 | -0.084 | +0.0002 | +0.161 | +0.172 | +0.9998 | +0.0001 | +1.000 | +1.000 |
| mixed_a0_b1.35__int_pure_g1.0 | 32 | +0.212 | +0.0325 | +0.463 | +0.244 | +0.9931 | +0.0183 | +0.997 | +0.997 |
| mixed_a0_b1.35__int_pure_g1.0 | 128 | +0.247 | +0.0119 | +0.504 | +0.329 | +0.9942 | +0.0076 | +0.997 | +0.998 |
| mixed_a0_b1.35__int_pure_g1.0 | 512 | +0.207 | +0.0072 | +0.460 | +0.447 | +0.9950 | +0.0033 | +0.997 | +0.997 |
| mixed_a0_b1.35__int_pure_g1.0 | 2048 | +0.127 | +0.0039 | +0.414 | +0.388 | +0.9950 | +0.0016 | +0.998 | +0.997 |
| mixed_a0_b1.35__mixed_g1.5_d0.8 | 32 | +0.308 | +0.0281 | +0.578 | +0.088 | +0.9914 | +0.0209 | +0.996 | +0.995 |
| mixed_a0_b1.35__mixed_g1.5_d0.8 | 128 | -0.726 | +0.0115 | -0.166 | +0.094 | +0.9973 | +0.0065 | +0.999 | +0.998 |
| mixed_a0_b1.35__mixed_g1.5_d0.8 | 512 | -0.005 | +0.0043 | +0.213 | +0.259 | +0.9959 | +0.0030 | +0.998 | +0.997 |
| mixed_a0_b1.35__mixed_g1.5_d0.8 | 2048 | +0.104 | +0.0019 | +0.324 | +0.299 | +0.9970 | +0.0013 | +0.999 | +0.999 |
| combined_a0.5_b1.2__add_g1.5 | 32 | -0.126 | +0.0189 | +0.064 | +0.042 | +0.9907 | +0.0156 | +0.995 | +0.995 |
| combined_a0.5_b1.2__add_g1.5 | 128 | +0.270 | +0.0057 | +0.637 | +0.167 | +0.9977 | +0.0047 | +0.999 | +0.998 |
| combined_a0.5_b1.2__add_g1.5 | 512 | -0.207 | +0.0012 | +0.196 | +0.136 | +0.9990 | +0.0009 | +1.000 | +1.000 |
| combined_a0.5_b1.2__add_g1.5 | 2048 | +0.079 | +0.0003 | +0.317 | +0.197 | +0.9999 | +0.0002 | +1.000 | +1.000 |
| combined_a0.5_b1.2__int_pure_g1.0 | 32 | -0.460 | +0.0542 | -0.026 | +0.151 | +0.9929 | +0.0209 | +0.997 | +0.995 |
| combined_a0.5_b1.2__int_pure_g1.0 | 128 | +0.283 | +0.0154 | +0.578 | +0.512 | +0.9976 | +0.0063 | +0.999 | +0.999 |
| combined_a0.5_b1.2__int_pure_g1.0 | 512 | +0.420 | +0.0081 | +0.648 | +0.630 | +0.9988 | +0.0024 | +0.999 | +0.999 |
| combined_a0.5_b1.2__int_pure_g1.0 | 2048 | +0.357 | +0.0047 | +0.600 | +0.593 | +0.9996 | +0.0006 | +1.000 | +1.000 |
| combined_a0.5_b1.2__mixed_g1.5_d0.8 | 32 | -0.233 | +0.0364 | +0.041 | -0.031 | +0.9903 | +0.0255 | +0.995 | +0.994 |
| combined_a0.5_b1.2__mixed_g1.5_d0.8 | 128 | -0.270 | +0.0179 | +0.036 | +0.062 | +0.9989 | +0.0054 | +0.999 | +0.999 |
| combined_a0.5_b1.2__mixed_g1.5_d0.8 | 512 | +0.010 | +0.0063 | +0.104 | +0.072 | +0.9989 | +0.0019 | +0.999 | +0.999 |
| combined_a0.5_b1.2__mixed_g1.5_d0.8 | 2048 | -0.007 | +0.0029 | +0.143 | +0.181 | +0.9997 | +0.0006 | +1.000 | +1.000 |

## Table A11. Finite-sample condition teacher-quality and estimation-error means

| condition | n | mean R_B | mean R_A | teacher excess risk | additive excess risk | teacher logit RMSE | logit RMS D3-D2 | logit est err D2 | logit est err D3 |
|---|---|---|---|---|---|---|---|---|---|
| indep_a0_b0__add_g1.5 | 32 | +0.6411 | +0.6107 | +0.0933 | +0.0629 | +1.0392 | +0.0817 | +0.0834 | +0.1206 |
| indep_a0_b0__add_g1.5 | 128 | +0.5641 | +0.5597 | +0.0163 | +0.0119 | +0.4132 | +0.0165 | +0.0194 | +0.0268 |
| indep_a0_b0__add_g1.5 | 512 | +0.5517 | +0.5507 | +0.0040 | +0.0029 | +0.2057 | +0.0042 | +0.0049 | +0.0067 |
| indep_a0_b0__add_g1.5 | 2048 | +0.5487 | +0.5485 | +0.0010 | +0.0007 | +0.1028 | +0.0010 | +0.0013 | +0.0017 |
| indep_a0_b0__int_pure_g1.0 | 32 | +0.7050 | +0.7342 | +0.0858 | +0.0411 | +0.8610 | +0.1325 | +0.1401 | +0.2037 |
| indep_a0_b0__int_pure_g1.0 | 128 | +0.6370 | +0.7017 | +0.0178 | +0.0085 | +0.3935 | +0.0730 | +0.0792 | +0.1120 |
| indep_a0_b0__int_pure_g1.0 | 512 | +0.6234 | +0.6958 | +0.0042 | +0.0026 | +0.1902 | +0.0380 | +0.0439 | +0.0601 |
| indep_a0_b0__int_pure_g1.0 | 2048 | +0.6202 | +0.6938 | +0.0010 | +0.0007 | +0.0911 | +0.0185 | +0.0226 | +0.0300 |
| indep_a0_b0__mixed_g1.5_d0.8 | 32 | +0.6402 | +0.6387 | +0.0956 | +0.0637 | +1.2030 | +0.1569 | +0.1496 | +0.2181 |
| indep_a0_b0__mixed_g1.5_d0.8 | 128 | +0.5630 | +0.5882 | +0.0185 | +0.0133 | +0.4775 | +0.0608 | +0.0671 | +0.0946 |
| indep_a0_b0__mixed_g1.5_d0.8 | 512 | +0.5486 | +0.5780 | +0.0040 | +0.0030 | +0.2199 | +0.0317 | +0.0360 | +0.0496 |
| indep_a0_b0__mixed_g1.5_d0.8 | 2048 | +0.5455 | +0.5757 | +0.0009 | +0.0007 | +0.1053 | +0.0152 | +0.0177 | +0.0242 |
| cov_a0.5_b0__add_g1.5 | 32 | +0.6413 | +0.6146 | +0.0936 | +0.0669 | +1.0285 | +0.1873 | +0.0906 | +0.1227 |
| cov_a0.5_b0__add_g1.5 | 128 | +0.5640 | +0.5600 | +0.0162 | +0.0123 | +0.4063 | +0.0738 | +0.0196 | +0.0260 |
| cov_a0.5_b0__add_g1.5 | 512 | +0.5518 | +0.5506 | +0.0040 | +0.0029 | +0.2066 | +0.0410 | +0.0058 | +0.0072 |
| cov_a0.5_b0__add_g1.5 | 2048 | +0.5487 | +0.5485 | +0.0010 | +0.0007 | +0.1003 | +0.0189 | +0.0013 | +0.0017 |
| cov_a0.5_b0__int_pure_g1.0 | 32 | +0.7011 | +0.7146 | +0.0819 | +0.0334 | +0.8470 | +0.2757 | +0.1361 | +0.1841 |
| cov_a0.5_b0__int_pure_g1.0 | 128 | +0.6368 | +0.6903 | +0.0177 | +0.0091 | +0.3884 | +0.3022 | +0.0783 | +0.1086 |
| cov_a0.5_b0__int_pure_g1.0 | 512 | +0.6234 | +0.6838 | +0.0042 | +0.0026 | +0.1897 | +0.3236 | +0.0466 | +0.0575 |
| cov_a0.5_b0__int_pure_g1.0 | 2048 | +0.6202 | +0.6819 | +0.0010 | +0.0007 | +0.0915 | +0.3322 | +0.0224 | +0.0291 |
| cov_a0.5_b0__mixed_g1.5_d0.8 | 32 | +0.6254 | +0.6254 | +0.0808 | +0.0545 | +1.0400 | +0.2730 | +0.1246 | +0.1755 |
| cov_a0.5_b0__mixed_g1.5_d0.8 | 128 | +0.5640 | +0.5845 | +0.0194 | +0.0136 | +0.4878 | +0.2496 | +0.0636 | +0.0861 |
| cov_a0.5_b0__mixed_g1.5_d0.8 | 512 | +0.5487 | +0.5740 | +0.0041 | +0.0032 | +0.2202 | +0.2660 | +0.0375 | +0.0482 |
| cov_a0.5_b0__mixed_g1.5_d0.8 | 2048 | +0.5456 | +0.5716 | +0.0010 | +0.0008 | +0.1093 | +0.2646 | +0.0184 | +0.0236 |
| mixed_a0_b1.35__add_g1.5 | 32 | +0.6466 | +0.6251 | +0.0988 | +0.0773 | +1.0826 | +0.1750 | +0.0737 | +0.1059 |
| mixed_a0_b1.35__add_g1.5 | 128 | +0.5666 | +0.5601 | +0.0188 | +0.0124 | +0.4523 | +0.0989 | +0.0232 | +0.0298 |
| mixed_a0_b1.35__add_g1.5 | 512 | +0.5518 | +0.5506 | +0.0041 | +0.0029 | +0.2091 | +0.0476 | +0.0058 | +0.0072 |
| mixed_a0_b1.35__add_g1.5 | 2048 | +0.5487 | +0.5485 | +0.0010 | +0.0007 | +0.1015 | +0.0216 | +0.0013 | +0.0016 |
| mixed_a0_b1.35__int_pure_g1.0 | 32 | +0.7091 | +0.7227 | +0.0899 | +0.0441 | +0.9085 | +0.3231 | +0.1449 | +0.1836 |
| mixed_a0_b1.35__int_pure_g1.0 | 128 | +0.6374 | +0.6900 | +0.0182 | +0.0113 | +0.3997 | +0.3133 | +0.0820 | +0.0966 |
| mixed_a0_b1.35__int_pure_g1.0 | 512 | +0.6233 | +0.6814 | +0.0041 | +0.0028 | +0.1883 | +0.3549 | +0.0453 | +0.0558 |
| mixed_a0_b1.35__int_pure_g1.0 | 2048 | +0.6202 | +0.6794 | +0.0010 | +0.0007 | +0.0937 | +0.3632 | +0.0228 | +0.0279 |
| mixed_a0_b1.35__mixed_g1.5_d0.8 | 32 | +0.5948 | +0.5924 | +0.0997 | +0.0713 | +1.3203 | +0.3746 | +0.1640 | +0.2173 |
| mixed_a0_b1.35__mixed_g1.5_d0.8 | 128 | +0.5154 | +0.5329 | +0.0204 | +0.0117 | +0.5520 | +0.3041 | +0.0769 | +0.0917 |
| mixed_a0_b1.35__mixed_g1.5_d0.8 | 512 | +0.4992 | +0.5241 | +0.0042 | +0.0029 | +0.2442 | +0.2951 | +0.0373 | +0.0455 |
| mixed_a0_b1.35__mixed_g1.5_d0.8 | 2048 | +0.4960 | +0.5218 | +0.0010 | +0.0007 | +0.1153 | +0.2943 | +0.0180 | +0.0221 |
| combined_a0.5_b1.2__add_g1.5 | 32 | +0.6356 | +0.6180 | +0.0879 | +0.0703 | +1.0263 | +0.2450 | +0.0872 | +0.0922 |
| combined_a0.5_b1.2__add_g1.5 | 128 | +0.5680 | +0.5608 | +0.0203 | +0.0131 | +0.4625 | +0.1435 | +0.0271 | +0.0293 |
| combined_a0.5_b1.2__add_g1.5 | 512 | +0.5520 | +0.5509 | +0.0042 | +0.0032 | +0.2118 | +0.0663 | +0.0064 | +0.0069 |
| combined_a0.5_b1.2__add_g1.5 | 2048 | +0.5487 | +0.5485 | +0.0010 | +0.0007 | +0.1017 | +0.0323 | +0.0016 | +0.0017 |
| combined_a0.5_b1.2__int_pure_g1.0 | 32 | +0.7106 | +0.7142 | +0.0914 | +0.0469 | +0.9066 | +0.4148 | +0.1485 | +0.1695 |
| combined_a0.5_b1.2__int_pure_g1.0 | 128 | +0.6369 | +0.6791 | +0.0177 | +0.0119 | +0.3900 | +0.4197 | +0.0839 | +0.0852 |
| combined_a0.5_b1.2__int_pure_g1.0 | 512 | +0.6231 | +0.6701 | +0.0039 | +0.0028 | +0.1832 | +0.4736 | +0.0456 | +0.0471 |
| combined_a0.5_b1.2__int_pure_g1.0 | 2048 | +0.6202 | +0.6680 | +0.0010 | +0.0008 | +0.0937 | +0.4842 | +0.0234 | +0.0245 |
| combined_a0.5_b1.2__mixed_g1.5_d0.8 | 32 | +0.5950 | +0.5965 | +0.0945 | +0.0736 | +1.2464 | +0.4829 | +0.1822 | +0.1946 |
| combined_a0.5_b1.2__mixed_g1.5_d0.8 | 128 | +0.5192 | +0.5344 | +0.0186 | +0.0115 | +0.5043 | +0.3934 | +0.0785 | +0.0775 |
| combined_a0.5_b1.2__mixed_g1.5_d0.8 | 512 | +0.5046 | +0.5257 | +0.0040 | +0.0028 | +0.2337 | +0.3791 | +0.0353 | +0.0376 |
| combined_a0.5_b1.2__mixed_g1.5_d0.8 | 2048 | +0.5015 | +0.5236 | +0.0010 | +0.0007 | +0.1146 | +0.3902 | +0.0186 | +0.0194 |