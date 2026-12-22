# A2-S3R — Stronger Regularization and Interaction-Capacity Robustness

**Date:** 2026-12-21  
**Branch / Worktree / Starting HEAD:** `codex/acmmm-audit` / `.work/acmmm-audit` / `8b1946d20ba150c1dd066b6f615ceda9ba13e728`  
**Overall frozen-rule classification:** **`REGULARIZATION_DEPENDENT`**  
**Independent comparison labels:** primary `ROBUST_TO_EXPANDED_SHARED_REGULARIZATION`; secondary `NOT_ROBUST_TO_SEPARATE_REGULARIZATION`; reference `REFERENCE_REVERSAL_REPLICATED`  
**Scope:** synthetic only; zero real datasets, checkpoints, packages, training, GPU work, LSMI, confirmation access, selector revival, historical-protocol modification or A2-S4. Historical A2-S3 result preserved.

## 1. Official references, environment and preserved context

- Pinned official references: SciPy `https://github.com/scipy/scipy` (installed version 1.17.0; official `minimize(method='L-BFGS-B', jac=True)` API and L-BFGS-B options verified at https://docs.scipy.org/doc/scipy-1.17.0/reference/optimize.minimize-lbfgsb.html); scikit-learn `https://github.com/scikit-learn/scikit-learn` (installed version 1.8.0; `LogisticRegression` API verified at https://scikit-learn.org/1.8/modules/generated/sklearn.linear_model.LogisticRegression.html). Python 3.11.4, NumPy 2.4.2, scikit-learn 1.8.0, SciPy 1.17.0; single-thread BLAS/OpenMP/MKL/NumExpr execution.
- Reused verified A2-S3 base distributions (A2-S1 primary P/Q and independent generator rho=0,beta=1,gamma in {0,0.5,1}), nested Gaussian nuisance construction `Z_i=(X_i,epsilon_i)` with 31 nuisance coordinates/modality and prefix nesting across d, exact feature coding, summed NLL and 8192-observation common evaluation conventions.
- Preserved unchanged: Gate I `GATE_I_DESCRIPTIVE_SCREENING_NOT_MET`; Gate D `gate_d_scientifically_established=false`; A2-L `NOT_QUALIFIED`; A2-M/A2-H `PARTIALLY_READY`; A2-S1/A2-S2/A2-S3 statuses; A2-S2 decision `SCREENING_DOES_NOT_PROGRESS`; A2-S3 recommendation `INFORMATION_PRESERVING_REPRESENTATION_REVERSAL_ESTABLISHED`; A2-S3 frozen config SHA `8a6ebccf57ba865ea5a2f96074d900ccd07867fc363ffe68e44f1e21e3353248`; TIL-2 blocked.

## 2. Task 1 — Stronger regularization controls (A, B, C learners)

- **A additive:** unpenalized intercept + slopes [Z1,Z2]; objective `sum NLL + (lambda/2)||w_add||^2`.
- **B full bilinear (shared L2):** unpenalized intercept + slopes [Z1,Z2,vec(Z1 outer Z2)] row-major; objective `sum NLL + (lambda/2)(||w_add||^2 + ||W_int||_F^2)`.
- **C full bilinear (separate penalties):** same features; objective `sum NLL + (lambda_add/2)||w_add||^2 + (lambda_int/2)||W_int||_F^2`; `lambda_int=infinity` is an exact additive fallback with interaction coefficients identically zero. Feature coding and no coordinate-wise normalization preserved.
- **Solvers:** A/B primary scikit-learn L-BFGS on the equivalent mean objective; SciPy L-BFGS-B fallback with `gtol=1e-11`, `ftol=0.0`, `maxiter=5000`, `maxls=100`, plus deterministic Newton/IRLS polish on the same objective if a fallback plateaus above gradient validity. C primary SciPy L-BFGS-B on an exact penalty-equivalent scalar reparameterization `u_add=w_add, w_int=scale*u_int, scale=sqrt(lambda_add/lambda_int)` (scalar solver preconditioner only; input features never copied/normalized), with original-coordinate objective/gradient validation and transformed-design Newton-Cholesky/L-BFGS fallback. All solution gradients validated `<=1e-4`.
- **Task 1 verification receipt:** `A2S3R_TASK1_VERIFICATION_RECEIPT.json` SHA-256 `e0c1a7342c743f4bf56ce00124d104dcc376cb24ee29d062808a713ec9894593`, status `A2S3R_TASK1_LEARNERS_VERIFIED_BEFORE_FREEZE`, **9/9 checks passed**.
  - Finite-difference gradient max error `9.421e-09`; 456 representative/stress fits max grad `5.656e-05`; max objective recompute diff `0.0e+00`.
  - C(lambda,lambda)=B equal-penalty reduction: max objective diff `1.291e-11`, param diff `1.098e-05`, eta diff `1.460e-04`, risk diff `2.840e-06`.
  - C(lambda,infinity)=A exact additive fallback: objective/param/risk diffs all `0.0e+00`; interaction norm zero.
  - Representative independent direct-original-coordinate SciPy parity: max objective diff `8.422e-12`, param diff `5.148e-06`.
  - Rotation invariance (A/B/C, fixed and tuned, separate additive/interaction norms): max eta diff `5.729e-08`, additive norm diff `3.045e-09`, interaction norm diff `5.289e-09`, risk diff `1.032e-09`, selected-penalty/pair mismatches `0`.
  - Warm-start vs cold-start equivalence: max objective diff `9.024e-13`, param diff `6.833e-07`; exact CV caching identities (C diagonal=B CV NLL, C infinity=A CV NLL) verified.

## 3. Task 2 — Frozen design, amendment provenance, uncertainty and runtime pilot

- **Frozen config v3:** `A2S3R_FROZEN_EXPERIMENT_CONFIG.json` SHA-256 `9b8905755d6bd4d95ab3f0d0b38008cf6d5e493f58239f9e7c211e9a5d670e41`, canonical `adad3fa064f736fc03cc49545953a43196b88055a449f95cdbdf4fc64ec03f51`; freeze receipt `957dacd8e4e1fd9c28993e981d5bc65397287ddc219f50c955ef59ae9b94cf7c`, **35/35 validation checks passed**.
- **Pre-score amendments (no scoring outputs existed):** v1→v2 changed SciPy L-BFGS-B `ftol` from `1e-15` to `0.0` after experiment v1 failed at an extreme-lambda high-n fold due premature relative-objective stopping; v2→v3 added deterministic Newton/IRLS polish on the same exact A/B objective after experiment v2 failed at another objective-resolution plateau with gradient `1.1775e-4`. Objectives, models, seeds, grids, tuning, thresholds, multiplicity, classification rules and caps unchanged. v1/v2 configs, freeze receipts, Task 1 receipts, pilot receipts and failed logs preserved externally; Task 1 verification and pilot rerun for v3.
- **Design:** 5 distributions × n ∈ {64,256,1024} × d ∈ {1,4,8,16,32} × 50 paired fresh draws = **3,750 draws**; common independent 8192-observation evaluation set per draw; nested nuisance prefixes; training-only 3-fold stratified CV with identical folds across all candidates; fresh seeds disjoint from A2-S1/S2/S3.
- **Penalty grids:** expanded A/B grid `{0.01,0.1,1,10,100,1000,10000,100000}`; original A2-S3 paired reference grid `{0.1,1,10,100}` on the same fresh draws; C independently searches all 72 pairs (`lambda_add` × `{8 finite lambda_int} ∪ {infinity}`), candidate order additive ascending then interaction ascending with infinity last; exact ties select first candidate in frozen order.
- **Comparisons:** primary expanded A vs expanded B (`D=R_A-R_B`, positive favors bilinear); secondary expanded A vs separately regularized C (`D=R_A-R_C`, positive favors C); reference original-grid A vs B on same fresh draws.
- **Uncertainty and multiplicity:** paired within-draw evaluation variance decomposed from across-draw variance into training-draw and evaluation-MC components; SE_total, SE_eval, SE_train reported separately. Each comparison family has M=111 two-sided Bonferroni comparisons (75 level + 36 reversal contrasts), `z=3.508612635987`; practical threshold both |advantages| ≥0.005 nats. No evaluation-informed tuning or condition selection.
- **Runtime pilot:** `A2S3R_RUNTIME_PILOT_RECEIPT.json` SHA-256 `c7f052860aa0ea9ca9364699bf9bf2330db4d26e0107e84d6e262f0056050a5c`, status `A2S3R_TASK2_RUNTIME_PILOT_FEASIBLE`; smoke max cell CPU `6.5237s`, mean `2.6779s`; projected full grid `5.579` core-hours; conservative with replay/tests/closeout `11.658 < 16.0` core-hours.
- **Caching/warm starts:** A/B expanded CV fold fits computed once and reused exactly for original-grid reference selection and for C diagonal (equals B) / infinity (equals A) candidates; C off-diagonal finite pairs use snake warm-start traversal per fold, with cold retry/newton fallback recorded. Task 1 verified warm/cold equivalence and exact caching identities.

## 4. Task 3 — Prospective results

**Experiment receipt:** `A2S3R_EXPERIMENT_RESULTS_RECEIPT.json` SHA-256 `bb145f15881d8e9412547b4507b8f2a8429e3439e9df05d6ad1024d524c6584e`, status `A2S3R_TASK2_EXPERIMENT_COMPLETED_PENDING_INDEPENDENT_REPLAY`. Main grid **828,750** fits (221 per draw) plus **55,250** rotation-subset fits; zero single-class fallbacks; max gradient all conditions `9.998e-05`; rotation max gradient `9.999e-05`.

### 4.1 Primary comparison: expanded-grid A vs expanded-grid B


**A2S1_P_primary**

| n | d=1 | d=4 | d=8 | d=16 | d=32 |
|---:|---:|---:|---:|---:|---:|
| 64 | -0.01270 [-0.02135, -0.00405] | -0.06407 [-0.10148, -0.02665] | -0.10077 [-0.12927, -0.07227] | -0.10490 [-0.14198, -0.06783] | -0.05978 [-0.08888, -0.03067] |
| 256 | -0.00298 [-0.00754, +0.00158] | -0.02679 [-0.03206, -0.02152] | -0.08746 [-0.09812, -0.07681] | -0.14341 [-0.15249, -0.13433] | -0.16270 [-0.17385, -0.15156] |
| 1024 | -0.00041 [-0.00088, +0.00006] | -0.00835 [-0.01006, -0.00665] | -0.03230 [-0.03622, -0.02839] | -0.07977 [-0.08347, -0.07607] | -0.18012 [-0.18484, -0.17540] |

**A2S1_Q_primary**

| n | d=1 | d=4 | d=8 | d=16 | d=32 |
|---:|---:|---:|---:|---:|---:|
| 64 | +0.07974 [+0.06322, +0.09627] | +0.00668 [-0.02636, +0.03972] | -0.04450 [-0.06985, -0.01916] | -0.06506 [-0.10593, -0.02419] | -0.05292 [-0.09093, -0.01491] |
| 256 | +0.08462 [+0.08143, +0.08782] | +0.06030 [+0.05417, +0.06643] | -0.01273 [-0.02183, -0.00362] | -0.05116 [-0.06742, -0.03489] | -0.07707 [-0.08562, -0.06851] |
| 1024 | +0.08680 [+0.08470, +0.08889] | +0.07978 [+0.07740, +0.08217] | +0.05576 [+0.05174, +0.05979] | +0.01821 [+0.01467, +0.02175] | -0.07763 [-0.08326, -0.07200] |

**IND_rho0_beta1_gamma0**

| n | d=1 | d=4 | d=8 | d=16 | d=32 |
|---:|---:|---:|---:|---:|---:|
| 64 | -0.02423 [-0.04355, -0.00490] | -0.05663 [-0.08855, -0.02470] | -0.07018 [-0.10989, -0.03047] | -0.03696 [-0.06807, -0.00585] | -0.01947 [-0.03478, -0.00416] |
| 256 | -0.00153 [-0.00277, -0.00028] | -0.02255 [-0.02950, -0.01559] | -0.07794 [-0.09050, -0.06539] | -0.08321 [-0.09142, -0.07500] | -0.06211 [-0.07118, -0.05304] |
| 1024 | -0.00052 [-0.00091, -0.00013] | -0.00690 [-0.00822, -0.00558] | -0.03074 [-0.03343, -0.02804] | -0.07114 [-0.07663, -0.06566] | -0.09864 [-0.10168, -0.09560] |

**IND_rho0_beta1_gamma0.5**

| n | d=1 | d=4 | d=8 | d=16 | d=32 |
|---:|---:|---:|---:|---:|---:|
| 64 | +0.00274 [-0.01189, +0.01736] | -0.03190 [-0.06586, +0.00206] | -0.04921 [-0.07212, -0.02629] | -0.02741 [-0.06092, +0.00610] | -0.01435 [-0.02354, -0.00515] |
| 256 | +0.01451 [+0.00870, +0.02033] | -0.00351 [-0.00845, +0.00143] | -0.05313 [-0.06270, -0.04357] | -0.07085 [-0.07930, -0.06241] | -0.05863 [-0.06777, -0.04950] |
| 1024 | +0.01804 [+0.01677, +0.01931] | +0.01090 [+0.00918, +0.01261] | -0.01321 [-0.01586, -0.01055] | -0.04936 [-0.05340, -0.04531] | -0.08885 [-0.09394, -0.08376] |

**IND_rho0_beta1_gamma1**

| n | d=1 | d=4 | d=8 | d=16 | d=32 |
|---:|---:|---:|---:|---:|---:|
| 64 | +0.05112 [+0.02942, +0.07282] | +0.00786 [-0.02635, +0.04208] | -0.02508 [-0.06406, +0.01390] | -0.02071 [-0.04222, +0.00080] | -0.01116 [-0.04336, +0.02105] |
| 256 | +0.06879 [+0.06395, +0.07362] | +0.04565 [+0.03796, +0.05333] | -0.01805 [-0.02767, -0.00843] | -0.02336 [-0.03093, -0.01580] | -0.04902 [-0.05781, -0.04022] |
| 1024 | +0.07066 [+0.06874, +0.07259] | +0.06307 [+0.06115, +0.06499] | +0.03413 [+0.03095, +0.03731] | -0.00138 [-0.00597, +0.00322] | -0.06204 [-0.06840, -0.05567] |

**Primary qualifying opposite-sign reversal pairs (magnitude ≥0.005 nats, adjusted 95% CIs exclude zero): 17 pairs across ['A2S1_Q_primary', 'IND_rho0_beta1_gamma0.5', 'IND_rho0_beta1_gamma1'].**

| Distribution | n | pair | Adv d=1 [adj 95% CI] | Adv high [adj 95% CI] | Reversal contrast [adj 95% CI] |
|---|---:|---|---:|---:|---:|
| A2S1_Q_primary | 64 | d=1 -> d=8 | +0.07974 [+0.06322, +0.09627] | -0.04450 [-0.06985, -0.01916] | -0.12425 [-0.15429, -0.09420] |
| A2S1_Q_primary | 64 | d=1 -> d=16 | +0.07974 [+0.06322, +0.09627] | -0.06506 [-0.10593, -0.02419] | -0.14480 [-0.18557, -0.10403] |
| A2S1_Q_primary | 64 | d=1 -> d=32 | +0.07974 [+0.06322, +0.09627] | -0.05292 [-0.09093, -0.01491] | -0.13267 [-0.17128, -0.09405] |
| A2S1_Q_primary | 256 | d=1 -> d=8 | +0.08462 [+0.08143, +0.08782] | -0.01273 [-0.02183, -0.00362] | -0.09735 [-0.10607, -0.08863] |
| A2S1_Q_primary | 256 | d=1 -> d=16 | +0.08462 [+0.08143, +0.08782] | -0.05116 [-0.06742, -0.03489] | -0.13578 [-0.15196, -0.11960] |
| A2S1_Q_primary | 256 | d=1 -> d=32 | +0.08462 [+0.08143, +0.08782] | -0.07707 [-0.08562, -0.06851] | -0.16169 [-0.17123, -0.15215] |
| A2S1_Q_primary | 1024 | d=1 -> d=32 | +0.08680 [+0.08470, +0.08889] | -0.07763 [-0.08326, -0.07200] | -0.16443 [-0.16991, -0.15894] |
| IND_rho0_beta1_gamma0.5 | 256 | d=1 -> d=8 | +0.01451 [+0.00870, +0.02033] | -0.05313 [-0.06270, -0.04357] | -0.06765 [-0.07875, -0.05654] |
| IND_rho0_beta1_gamma0.5 | 256 | d=1 -> d=16 | +0.01451 [+0.00870, +0.02033] | -0.07085 [-0.07930, -0.06241] | -0.08537 [-0.09540, -0.07534] |
| IND_rho0_beta1_gamma0.5 | 256 | d=1 -> d=32 | +0.01451 [+0.00870, +0.02033] | -0.05863 [-0.06777, -0.04950] | -0.07315 [-0.08301, -0.06328] |
| IND_rho0_beta1_gamma0.5 | 1024 | d=1 -> d=8 | +0.01804 [+0.01677, +0.01931] | -0.01321 [-0.01586, -0.01055] | -0.03124 [-0.03362, -0.02887] |
| IND_rho0_beta1_gamma0.5 | 1024 | d=1 -> d=16 | +0.01804 [+0.01677, +0.01931] | -0.04936 [-0.05340, -0.04531] | -0.06739 [-0.07132, -0.06347] |
| IND_rho0_beta1_gamma0.5 | 1024 | d=1 -> d=32 | +0.01804 [+0.01677, +0.01931] | -0.08885 [-0.09394, -0.08376] | -0.10689 [-0.11183, -0.10194] |
| IND_rho0_beta1_gamma1 | 256 | d=1 -> d=8 | +0.06879 [+0.06395, +0.07362] | -0.01805 [-0.02767, -0.00843] | -0.08684 [-0.09665, -0.07703] |
| IND_rho0_beta1_gamma1 | 256 | d=1 -> d=16 | +0.06879 [+0.06395, +0.07362] | -0.02336 [-0.03093, -0.01580] | -0.09215 [-0.10123, -0.08306] |
| IND_rho0_beta1_gamma1 | 256 | d=1 -> d=32 | +0.06879 [+0.06395, +0.07362] | -0.04902 [-0.05781, -0.04022] | -0.11780 [-0.12809, -0.10752] |
| IND_rho0_beta1_gamma1 | 1024 | d=1 -> d=32 | +0.07066 [+0.06874, +0.07259] | -0.06204 [-0.06840, -0.05567] | -0.13270 [-0.13863, -0.12678] |

Additive-control distributions (A2S1_P_primary, IND_rho0_beta1_gamma0) show no positive fusion advantage at any condition; all primary D values are negative or ≤0 for those controls, as expected for an additive population optimum.

### 4.2 Secondary comparison: expanded-grid A vs separately regularized C


**A2S1_P_primary**

| n | d=1 | d=4 | d=8 | d=16 | d=32 |
|---:|---:|---:|---:|---:|---:|
| 64 | -0.00943 [-0.01777, -0.00109] | -0.01158 [-0.03305, +0.00989] | -0.01060 [-0.02521, +0.00401] | -0.01558 [-0.03626, +0.00509] | -0.00737 [-0.02956, +0.01482] |
| 256 | -0.00257 [-0.00710, +0.00196] | -0.00288 [-0.00753, +0.00176] | -0.00313 [-0.00582, -0.00044] | -0.00329 [-0.00735, +0.00077] | +0.00245 [-0.00358, +0.00848] |
| 1024 | -0.00022 [-0.00049, +0.00006] | -0.00068 [-0.00148, +0.00011] | -0.00113 [-0.00299, +0.00073] | -0.00054 [-0.00102, -0.00005] | -0.00068 [-0.00163, +0.00027] |

**A2S1_Q_primary**

| n | d=1 | d=4 | d=8 | d=16 | d=32 |
|---:|---:|---:|---:|---:|---:|
| 64 | +0.07369 [+0.05596, +0.09142] | -0.00508 [-0.03200, +0.02185] | -0.01215 [-0.03042, +0.00612] | -0.00720 [-0.04057, +0.02618] | -0.00815 [-0.02866, +0.01237] |
| 256 | +0.08382 [+0.08040, +0.08724] | +0.05674 [+0.04925, +0.06424] | +0.02308 [+0.01586, +0.03029] | +0.01014 [+0.00446, +0.01581] | +0.00324 [-0.00277, +0.00925] |
| 1024 | +0.08676 [+0.08467, +0.08886] | +0.07946 [+0.07704, +0.08188] | +0.05892 [+0.05585, +0.06200] | +0.02519 [+0.02125, +0.02913] | +0.00651 [+0.00443, +0.00859] |

**IND_rho0_beta1_gamma0**

| n | d=1 | d=4 | d=8 | d=16 | d=32 |
|---:|---:|---:|---:|---:|---:|
| 64 | -0.01626 [-0.03382, +0.00131] | -0.01243 [-0.02582, +0.00095] | -0.01983 [-0.05178, +0.01212] | -0.01537 [-0.03683, +0.00608] | -0.00696 [-0.02052, +0.00661] |
| 256 | -0.00089 [-0.00177, -0.00001] | -0.00283 [-0.00660, +0.00094] | -0.00429 [-0.00858, +0.00001] | -0.00278 [-0.00736, +0.00180] | -0.00390 [-0.01001, +0.00222] |
| 1024 | -0.00023 [-0.00051, +0.00006] | -0.00037 [-0.00098, +0.00024] | -0.00018 [-0.00036, +0.00001] | -0.00087 [-0.00166, -0.00008] | -0.00094 [-0.00230, +0.00041] |

**IND_rho0_beta1_gamma0.5**

| n | d=1 | d=4 | d=8 | d=16 | d=32 |
|---:|---:|---:|---:|---:|---:|
| 64 | +0.00222 [-0.00789, +0.01233] | -0.01959 [-0.04289, +0.00372] | -0.01444 [-0.03481, +0.00592] | -0.00615 [-0.01976, +0.00747] | -0.00215 [-0.00965, +0.00535] |
| 256 | +0.01446 [+0.00854, +0.02039] | +0.00431 [+0.00144, +0.00718] | -0.00031 [-0.00172, +0.00110] | -0.00169 [-0.00481, +0.00143] | -0.00650 [-0.01375, +0.00075] |
| 1024 | +0.01803 [+0.01678, +0.01929] | +0.01112 [+0.00942, +0.01281] | +0.00383 [+0.00262, +0.00504] | +0.00138 [+0.00073, +0.00204] | -0.00090 [-0.00236, +0.00056] |

**IND_rho0_beta1_gamma1**

| n | d=1 | d=4 | d=8 | d=16 | d=32 |
|---:|---:|---:|---:|---:|---:|
| 64 | +0.05187 [+0.03788, +0.06585] | -0.01117 [-0.07090, +0.04855] | -0.01236 [-0.04957, +0.02485] | -0.00440 [-0.01655, +0.00775] | -0.00764 [-0.02445, +0.00918] |
| 256 | +0.06856 [+0.06388, +0.07323] | +0.04374 [+0.03735, +0.05013] | +0.02201 [+0.01689, +0.02714] | +0.00470 [+0.00047, +0.00893] | -0.00424 [-0.01230, +0.00382] |
| 1024 | +0.07064 [+0.06873, +0.07255] | +0.06293 [+0.06101, +0.06484] | +0.04664 [+0.04452, +0.04877] | +0.01287 [+0.00956, +0.01619] | +0.00410 [+0.00266, +0.00554] |

**Secondary qualifying opposite-sign reversal pairs: 0 (none in any interaction-generating distribution; with-magnitude and no-magnitude qualification counts are all 0).**

Interpretation: C contains A as its exact `lambda_int=infinity` fallback and contains B at equal penalties. At d=1, C retains clear positive interaction advantages over A in interaction-generating distributions (e.g., Q primary n=256 d=1 `+0.0838`, gamma1 n=256 d=1 `+0.0686` nats); as dimension grows, separate interaction shrinkage and frequent additive-fallback selection pull `R_C` close to `R_A`, shrinking `D_A_minus_C` toward zero without producing a significantly negative high-dimensional advantage. Negative finite-sample `D_A_minus_C` values (C worse than A) occur in 46/75 condition means / 23.3% of draws and are selection-induced excess risk from finite-sample CV selection, not an implementation failure of C; positive values mean C improves on A.

### 4.3 Original A2-S3 paired reference on fresh draws

Reference selection uses the original grid `{0.1,1,10,100}` with identical folds and criterion: **19 qualifying reversal pairs**, reproducing all three interaction-generating distributions `['A2S1_Q_primary', 'IND_rho0_beta1_gamma0.5', 'IND_rho0_beta1_gamma1']`; additive controls show no positive reversal.

| Distribution | n | pair | Adv d=1 [adj 95% CI] | Adv high [adj 95% CI] | Reversal contrast [adj 95% CI] |
|---|---:|---|---:|---:|---:|
| A2S1_Q_primary | 64 | d=1 -> d=8 | +0.08276 [+0.06983, +0.09569] | -0.04264 [-0.06769, -0.01758] | -0.12540 [-0.15376, -0.09704] |
| A2S1_Q_primary | 64 | d=1 -> d=16 | +0.08276 [+0.06983, +0.09569] | -0.06284 [-0.10378, -0.02191] | -0.14560 [-0.18561, -0.10559] |
| A2S1_Q_primary | 64 | d=1 -> d=32 | +0.08276 [+0.06983, +0.09569] | -0.05478 [-0.08818, -0.02138] | -0.13754 [-0.17186, -0.10322] |
| A2S1_Q_primary | 256 | d=1 -> d=8 | +0.08462 [+0.08143, +0.08782] | -0.01273 [-0.02183, -0.00362] | -0.09735 [-0.10607, -0.08863] |
| A2S1_Q_primary | 256 | d=1 -> d=16 | +0.08462 [+0.08143, +0.08782] | -0.05116 [-0.06742, -0.03489] | -0.13578 [-0.15196, -0.11960] |
| A2S1_Q_primary | 256 | d=1 -> d=32 | +0.08462 [+0.08143, +0.08782] | -0.07429 [-0.08242, -0.06617] | -0.15892 [-0.16811, -0.14972] |
| A2S1_Q_primary | 1024 | d=1 -> d=32 | +0.08680 [+0.08470, +0.08889] | -0.07573 [-0.08068, -0.07079] | -0.16253 [-0.16744, -0.15762] |
| IND_rho0_beta1_gamma0.5 | 64 | d=1 -> d=8 | +0.01028 [+0.00153, +0.01904] | -0.04646 [-0.06976, -0.02315] | -0.05674 [-0.08124, -0.03224] |
| IND_rho0_beta1_gamma0.5 | 64 | d=1 -> d=32 | +0.01028 [+0.00153, +0.01904] | -0.02671 [-0.03493, -0.01848] | -0.03699 [-0.05034, -0.02364] |
| IND_rho0_beta1_gamma0.5 | 256 | d=1 -> d=8 | +0.01524 [+0.01173, +0.01874] | -0.05313 [-0.06270, -0.04357] | -0.06837 [-0.07850, -0.05824] |
| IND_rho0_beta1_gamma0.5 | 256 | d=1 -> d=16 | +0.01524 [+0.01173, +0.01874] | -0.06389 [-0.07026, -0.05752] | -0.07913 [-0.08588, -0.07238] |
| IND_rho0_beta1_gamma0.5 | 256 | d=1 -> d=32 | +0.01524 [+0.01173, +0.01874] | -0.08012 [-0.08873, -0.07150] | -0.09535 [-0.10385, -0.08685] |
| IND_rho0_beta1_gamma0.5 | 1024 | d=1 -> d=8 | +0.01804 [+0.01677, +0.01931] | -0.01321 [-0.01586, -0.01055] | -0.03124 [-0.03362, -0.02887] |
| IND_rho0_beta1_gamma0.5 | 1024 | d=1 -> d=16 | +0.01804 [+0.01677, +0.01931] | -0.04936 [-0.05340, -0.04531] | -0.06739 [-0.07132, -0.06347] |
| IND_rho0_beta1_gamma0.5 | 1024 | d=1 -> d=32 | +0.01804 [+0.01677, +0.01931] | -0.15929 [-0.16489, -0.15368] | -0.17732 [-0.18278, -0.17187] |
| IND_rho0_beta1_gamma1 | 256 | d=1 -> d=8 | +0.06928 [+0.06542, +0.07313] | -0.01805 [-0.02767, -0.00843] | -0.08733 [-0.09664, -0.07802] |
| IND_rho0_beta1_gamma1 | 256 | d=1 -> d=16 | +0.06928 [+0.06542, +0.07313] | -0.01992 [-0.02557, -0.01428] | -0.08920 [-0.09579, -0.08261] |
| IND_rho0_beta1_gamma1 | 256 | d=1 -> d=32 | +0.06928 [+0.06542, +0.07313] | -0.06225 [-0.06983, -0.05467] | -0.13153 [-0.14017, -0.12288] |
| IND_rho0_beta1_gamma1 | 1024 | d=1 -> d=32 | +0.07066 [+0.06874, +0.07259] | -0.11056 [-0.11671, -0.10441] | -0.18123 [-0.18735, -0.17511] |

### 4.4 Penalty selection, boundary frequencies and residual truncation

| Model/grid | Selected-penalty counts | Lower boundary | Upper boundary | Infinity |
|---|---|---:|---:|---:|
| A expanded | 0.01:13, 0.1:108, 1.0:1021, 10.0:2003, 100.0:541, 1000.0:23, 10000.0:2, 100000.0:39 | 0.0035 | 0.0104 | — |
| B expanded | 0.01:65, 0.1:48, 1.0:649, 10.0:1170, 100.0:1164, 1000.0:459, 10000.0:27, 100000.0:168 | 0.0173 | 0.0448 | — |
| C lambda_add | 0.01:75, 0.1:121, 1.0:1077, 10.0:1985, 100.0:430, 1000.0:22, 10000.0:0, 100000.0:40 | 0.0200 | 0.0107 | — |
| C lambda_int (finite+inf) | 0.01:108, 0.1:40, 1.0:261, 10.0:538, 100.0:823, 1000.0:637, 10000.0:202, 100000.0:24, inf:1117 | 0.0288 | 0.0064 | 0.2979 |
| A reference | 0.1:121, 1.0:1021, 10.0:2003, 100.0:605 | 0.0323 | 0.1613 | — |
| B reference | 0.1:113, 1.0:649, 10.0:1170, 100.0:1818 | 0.0301 | 0.4848 | — |

- C diagonal equal-penalty selections: `0.1376`; C infinity fallback selections: `0.2979` overall (`d=1 0.264`, `d=32 0.348`).
- **Residual boundary truncation assessment:** expanded-grid lower/upper boundary fractions: A `0.0035/0.0104`, B `0.0173/0.0448`, C lambda_add `0.0200/0.0107`, C lambda_int finite `0.0288/0.0064` plus infinity `0.2979`. Reference grid had much heavier boundary concentration (A `0.1613`, B `0.4848` upper), so expanded regularization materially reduced truncation; modest residual boundary selections remain at `0.01`/`100000` and are reported without post-hoc grid extension or threshold changes.

### 4.5 Coefficient norms, effective degrees of freedom and model complexity

| Model | Mean additive norm | Mean interaction norm | Mean eff df | Median eff df | Mean eff df by d (1/4/8/16/32) |
|---|---:|---:|---:|---:|---:|
| A expanded | 1.2458 | 0.0000 | 15.82 | 9.38 | 2.88/7.71/13.09/22.62/32.82 |
| B expanded | 0.8787 | 0.5943 | 52.68 | 23.49 | 3.82/18.32/40.99/84.79/115.50 |
| C separate | 1.3162 | 0.3391 | 30.16 | 18.32 | 3.53/13.86/25.16/44.29/63.94 |

Effective df is `trace(G (G+Lambda)^-1)` with unpenalized intercept on selected full-training models. C achieves lower mean effective df (`30.16`) and lower mean interaction norm (`0.339`) than shared-penalty B (`52.68`, `0.594`), while A has no interaction capacity (`15.82` mean df). At d=32, mean effective df is A `32.82`, B `115.50`, C `63.94`; mean interaction norms are B `0.403`, C `0.157`.

### 4.6 Solver diagnostics, evaluation precision and computational costs

- **Solver records (all attempted stages incl. rotation):** 23,462 records; types `{'solver_fallback_sklearn_to_scipy': 722, 'warm_start_retry_cold': 14530, 'solver_fallback_c_to_sklearn_transformed_newton-cholesky': 8209, 'solver_fallback_sklearn_to_scipy_plus_newton_polish': 1}`; stage counts `{'cv_fold': 723, 'c_cv_fold': 22739}`; rotation subset records `1,771`. All accepted fits validated finite with grad_inf ≤1e-4; zero single-class fallbacks.
- **Evaluation precision (MC component of SE, separate from training-draw component):** primary D mean/max `0.00060/0.00092`; secondary D `0.00031/0.00083`; reference D `0.00061/0.00104` nats.
- **Formal computational cost:** main-grid phases CPU `6749.0s` (C CV `5936.5s`, A/B CV `452.7s`, aux norms/eff-df `261.9s`, refits `40.1s`, evaluation `11.8s`, build `46.0s`), shared data generation `4.3s`, rotation subset `668.8s`; process CPU `7423.6s` (`2.062` core-hours), wall `7473.5s`; GPU `0.0`.
- **Rotation invariance:** all five frozen subset cells ×50 draws passed for A/B/C tuned and reference selections; max eta diff `6.162e-07`, max risk diff `1.298e-08`, max additive/int norm diffs `4.420e-08`/`8.487e-09`, selected-penalty mismatches `0`.

## 5. Task 4 — Scientific decision

- **Primary expanded shared regularization (P):** `True` — label **`ROBUST_TO_EXPANDED_SHARED_REGULARIZATION`**. All three interaction-generating distributions retain qualifying reversals (7/6/4 pairs) with both directional advantages ≥0.005 nats and multiplicity-adjusted intervals excluding zero; additive controls do not.
- **Secondary separate regularization (S):** `False` — label **`NOT_ROBUST_TO_SEPARATE_REGULARIZATION`**. No interaction distribution has a qualifying opposite-sign significant reversal under A vs C; separate interaction shrinkage/additive fallback removes the finite-sample reversal contrast rather than causing an implementation failure.
- **Reference original-grid replication (R):** `True` — **`REFERENCE_REVERSAL_REPLICATED`** (7/8/4 qualifying pairs).
- **Frozen-rule overall classification:** **`REGULARIZATION_DEPENDENT`** (P true, S false → regularization-dependent robustness). The reversal is robust to stronger *shared* L2 regularization on the expanded grid, but does not survive as an opposite-sign significant reversal under separate additive/interaction-penalty control C; residual boundary truncation and selection-induced excess risk are reported explicitly. No thresholds were changed after scoring.

## 6. Verification, resources and limitations

- **Independent zero-production-import replay:** `A2S3R_INDEPENDENT_REPLAY_RECEIPT.json` SHA-256 `58b0335a06839a3a2a0ee0c4b401a108802101a288ce1e635f0776ac7aae77f1`, status **`VERIFIED`**, all checks passed. Total checks **135,443** = 8,390 provenance + 126,997 numeric + 56 fail-closed tamper rejections. The replay independently reconstructed distributions, fresh draws, hashes, folds and designs; performed **828,750** pipeline fits + **20** extra stored-selected-penalty refits + **55,250** rotation-subset fits (**884,020** total independent fits). Hash mismatches draw/eval `[0, 0]`; zero single-class fallbacks; maximum independent gradient `1.000e-04`; dense Newton fallback count `18,328`.
- **Replay numerical parity and near-tie handling:** stored selected penalties are exact argmins of stored CV NLL matrices (`stored_argmin_consistency_mismatches=0`); replay selected-penalty mismatch count `4` (all C-separate), all **4** accepted as numerical CV near-ties with maximum replay CV-NLL gap `9.038e-08` nats (tolerance `1e-5` nats), unresolved mismatches `0`. Stored-selected independent refits matched stored outputs with max mean diff `3.341e-07`, variance diff `3.964e-06`, coefficient-norm diff `3.601e-06`, effective-df diff `1.709e-05`. Full CV matrices differed most on extreme ill-conditioned unselected candidates (descriptive max C `0.0364` nats; selected-candidate max `1.653e-05` nats); selection verification therefore uses exact stored argmin consistency, near-tie tolerance for solver flips, and stored-selected refit parity.
- **Replay classification and independent reductions:** replay recomputation reproduced **`REGULARIZATION_DEPENDENT`** (`P=True`, `S=False`, `R=True`) and matching qualifying distributions. Independent reduction checks: C(λ,λ)=B max objective diff `4.974e-14` / param diff `2.844e-07`; C(λ,∞)=A max abs diff `0.0e+00`. Independent rotation subset passed all cells; selected-penalty mismatches `0`, max eta diff `3.618e-06`, max risk diff `3.044e-08`. Leakage seed-disjointness checks passed.
- **Resource accounting:** `A2S3R_RESOURCE_ACCOUNTING_RECEIPT.json` SHA-256 `a6233f21ff74c735e64ce0657db98ca5777c1bcc633354da59b088b5b4f1fe84`, status **`WITHIN_A2S3R_CEILINGS`**, all checks passed. Totals: **9.514553/16.0 core-hours** (includes all failed attempts/logs and conservative test/closeout allocations), GPU `0.0` hours, reference-source transfer `0/50,000,000` bytes, stage private storage `19,958,789` bytes (<3 GiB), **27** attempts including **9** failed/noncompleted and **9** preserved failed logs. Zero real datasets, checkpoints, packages, training, LSMI refits, confirmation access, selector revival, historical-protocol modification or A2-S4.
- **Tests:** Paper A complete suite **121/121 passed** (unittest, 18.277 s); legacy `acmmm/tests` **164/164 passed** (19.158 s); legacy `acmmm/til/tests` **99/99 passed** (250.413 s) using existing `venv-nifti` environment; public-safe scrub and all regression/qualification tests passed.
- **Pre-score amendments / failures disclosed:** v1→v2 SciPy `ftol` change and v2→v3 deterministic Newton/IRLS polish on the same exact A/B objective were triggered by two extreme-λ, high-n floating-point convergence plateaus before any scoring outputs existed; model, seeds, grids, objective, gradient threshold, tuning, multiplicity, classification rules and caps were unchanged; v1/v2 artifacts and all failed logs preserved/counted. Replay failures (debug validator schema, near-tie verification policy, replay A/B fitter lacking frozen polish, post-processing aggregate tolerance) were verifier/implementation bugs fixed without changing experiment outputs or scientific thresholds; all preserved.
- **Limitations:** synthetic fixed-distribution finite-sample study (no real-data generalization claim); population gaps are preserved by construction but finite-sample selection changes risk; CV folds fixed and reused identically across candidates as frozen; effective df computed at selected full-training fits; residual selected-penalty boundary truncation remains non-zero at extreme grid limits (`0.01`/`100000`; reference had much heavier upper-boundary concentration) and C infinity fallback is frequent (`29.8%` overall, `34.8%` at d=32); effective degrees of freedom and coefficient norms describe fitted selected models, not population parameters; solver fallbacks/retries are numerous (mostly warm-start retries and exact Newton-Cholesky fallbacks) and recorded/counted; all thresholds/multiplicity frozen before scoring; A2-S3 historical result preserved unchanged.

**Deliverables:** frozen config `A2S3R_FROZEN_EXPERIMENT_CONFIG.json`; scripts `a2s3r_{common,task1_verification,protocol_freeze,pipeline,runtime_pilot,experiment,independent_replay,resource_accounting}.py`; tests `tests/test_a2s3r_qualification.py`; public-safe receipts `A2S3R_{TASK1_VERIFICATION,PROTOCOL_FREEZE,RUNTIME_PILOT,EXPERIMENT_RESULTS,INDEPENDENT_REPLAY,RESOURCE_ACCOUNTING,FINAL_VERIFICATION}_RECEIPT.json`; external private artifacts `acmmm-data/paper_a-a2s3r/`. **STOP after A2-S3R.**
