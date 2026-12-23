# ACM MM 2027 Paper A — A2-S6A Reporting Correction and Interaction-Diagnostic Generalization: Scientific Report

**Starting HEAD:** `1a3a87bdd94a89f04502c5c1fff504246f47ba00` (`codex/acmmm-audit`). **Frozen analysis config SHA-256:** `131bd2ef306e484f78f1577b8317d76ca931d1d63459d465ae65ba18c1c1a42e`. **Protocol freeze receipt SHA-256:** `11581dd9db75b994144a8cfb63c8e71412cee10e4ba5e66b61ad40461fd90922`. **Scope:** four frozen A2-S5 real development dataset-tasks (`mosi_lv`, `mosi_la`, `enrico_sw`, `har_ag`) at d={8,32}, budget 100%, raw-centered PCA. No sealed test/reserve scoring, no new datasets, no backbone training, no A2-S6B, no historical result mutation, and no package installation.

## 1. Executive summary

- **A2-S5 reporting correction:** A versioned erratum corrects the sign interpretation of `U = NLL(A) - NLL(B)`. `U > 0` means frozen `B` has lower NLL than retrained additive `A` (B improves over A); **`U < 0` means A has lower NLL than B (A performs better than B)**. All historical A2-S5 numerical results, intervals, decision flags and classification counts are byte-for-byte unchanged; only the sign prose/interpretation is corrected.

- **Primary A2-S6A diagnostic (official product-marginal EMAP, evaluation-reference):** classification `SUPPORTED_IN_MULTIPLE_DATASET_TASKS`. Simultaneous support occurred in enrico_sw d8 and d32 and har_ag d32 (3/8 cells), replicating the A2-S5 supported-cell set under this alternative definition.

- **Algebraic equivalence warning:** the training-reference product-marginal diagnostic (`D2`) is **identically equal** to historical coefficient deletion (`D0`) because outer-training PCA-score standardization gives zero training means; maximum absolute logit difference across all folds/cells is `1.171e-14`. D2 is not counted as independent evidence.

- **Joint-distribution least-squares additive projection (`D3`):** alters the reliance picture: classification `SUPPORTED_IN_ONE_DATASET_TASK`; only enrico_sw d8 retains simultaneous support. In enrico_sw d32 and har_ag d32, `D3` reliance is no longer positive (it projects closer to the frozen B logits than coefficient deletion).

- **Interpretation:** directional disagreement survives alternative *product-marginal/coefficient-deletion* diagnostics but is sensitive to the restricted additive projection fitted under the joint outer-training distribution. All analyses are exploratory development-only diagnostics; inconclusive cells are not equivalence claims.

## 2. Task 1 — Versioned A2-S5 erratum and audit

**Erratum:** `acmmm/paper_a/A2S6A_A2S5_REPORTING_ERRATUM.md` SHA `b48474362eb812ad68333fc0acd254175b354c6d4befb6f82a32192ad14e05e6`; audit status `A2S6A_ERRATUM_AUDITED` (5/5 checks).

Correct definition and sign: `U_B = NLL(B_retrained_A) - NLL(B_full)`. Lower NLL is better, so `U_B > 0` means `B` improves over retrained additive `A`, while `U_B < 0` means retrained additive `A` outperforms `B` (negative incremental utility of the interaction model `B`). The frozen simultaneous rule `L_B > 0 and U_B < 0` is numerically unchanged and therefore means fitted reliance on interaction together with retrained additive `A` achieving lower NLL than `B`.

Audited incorrect prose occurrences corrected only through the erratum (historical files untouched): `5` unique lines across A2-S5 report/config/report generator. Numerical code checks: analyze, independent replay and visualization code use the correct sign rule (`practical_negative` = mean <= -0.005; simultaneous support requires adjusted L lower bound > 0 and adjusted U upper bound < 0); figure axis `-U_B = NLL(B) - NLL(A)` is mathematically consistent. Historical A2-S5 hashes remain unchanged: config `ffaccd57571fcbf1419626ffb23b5d685ba96da9c12d9d6f9c6177beba654100`, results `0ff4cd267931e1b585bea47c4130f674d89c3b8893e8965ea32bed31bd7d383c`, report `f95fbcb9f52b164876b03c100f6c990495aa2ce92c037b9f7522ad3d760f60d5`.

## 3. Task 2 — Exact bilinear coefficient-deletion / product-marginal EMAP relationship

For frozen bilinear logits `eta(z1,z2) = b + a1^T z1 + a2^T z2 + z1^T W z2` (per class for multiclass), product-marginal EMAP with reference marginal means `(m1, m2)` is:

`eta_EMAP(z1,z2) = b + a1^T z1 + a2^T z2 + (W m2)^T z1 + (W^T m1)^T z2 - m1^T W m2`.

In coordinates recentered at arbitrary `(c1,c2)`, transform `b_c = b + a1^T c1 + a2^T c2 + c1^T W c2`, `a1_c = a1 + W c2`, `a2_c = a2 + W^T c1`; deleting the interaction coefficient `W` while retaining the centered additive coefficients/intercept yields exactly the product-marginal projection with reference means `(c1,c2)`. For c=(0,0) this is uncentered coefficient deletion; the exact difference is `(W m2)^T z1 + (W^T m1)^T z2 - m1^T W m2`. When reference/training marginal means are zero, coefficient deletion and training-reference product-marginal EMAP are algebraically identical (curse of not independent evidence).

Official Hessel–Lee `emap.py` at commit `b14bed3dbb4b2bba417fa4974f113506e596483c` (SHA `7596430f0e66883bde53310c8c85ca15809abfdaa5e2f99db638248ebc82014e`) verified on exhaustive small synthetic examples: math receipt `A2S6A_MATH_VERIFIED` (9/9 checks), max official-vs-bilinear formula error `3.553e-15`, max centered-deletion identity error `3.553e-15`, max arbitrary-centering identity error `3.553e-14`.

**Scope distinction:** all four diagnostics are coefficient deletion or *restricted additive projections* onto the linear additive feature span `[1,Z1,Z2]` of the frozen bilinear family. They are not unrestricted functional ANOVA decompositions over arbitrary main-effect functions; the latter (Lengerich et al., AISTATS 2020, PMLR 108:2402–2412) solve a different identifiability problem.

## 4. Task 3 — Frozen A2-S5 recovery and historical parity

**Recovery receipt:** `A2S6A_FROZEN_RECOVERY_VERIFIED` (4/4 checks); 40 outer fold-cells across 8 cells, frozen selected A/B penalties, no reselection. 
All-fold maximum absolute differences vs historical frozen outputs: `eta_A=1.961e-06`, `eta_B=1.024e-05`, `noint_B=9.300e-06`, group-loss max `8.370e-06` nats, observation metric max `2.821e-08`. Max absolute training-feature mean across all folds was `1.122e-14`, establishing the D2=D0 identity.

Recovery parity tolerances (pre-outcome numerical convergence amendment, with all superseded freeze receipts and failed attempt logs preserved externally): max eta diff <= 5.0e-05, group loss <= 2.0e-05, metric <= 1.0e-07. This reflects A2-S5's mixed cached v5/v7 solver convergence tolerance (stored gradient norm <= 2e-4); no objective or selected penalty changed.

## 5. Tasks 4–5 — Diagnostic comparison matrix and group-level inference

All diagnostics are evaluated on pooled out-of-fold development predictions; paired inference uses independent development groups (61 MOSI videos, 950 Enrico components, 21 HAR participants), two-sided paired t intervals with Bonferroni adjustment. `L_diag = NLL(eta_Ddiag) - NLL(eta_B)` (positive = projection/removal worsens NLL, i.e. reliance under the diagnostic); `U = NLL(eta_A) - NLL(eta_B)` (negative = additive A has lower NLL than B, i.e. A performs better). Practical magnitude threshold is ±0.005 nats. Families: D0/D1/D3 each M=16 (8 cells × L/U); pairwise projection differences M=24 (3 pairs × 8 cells). D2 is an alias of D0 and not an independent test.

### Table 5.1 Diagnostic reliance and utility matrix

| Task | d | Diag | L mean | L adj 95% CI | Simultaneous L>0 & U<0 | Practical both ±.005 | Decision |
|---|---|---|---|---|---|---|---|
| CMU-MOSI L+V | 8 | D0 | -0.0103 | [-0.0282, +0.0075] | no | no | NOT_SUPPORTED_SIMULTANEOUS |
| CMU-MOSI L+V | 8 | D1 | -0.0098 | [-0.0268, +0.0072] | no | no | NOT_SUPPORTED_SIMULTANEOUS |
| CMU-MOSI L+V | 8 | D2 | -0.0103 | [-0.0282, +0.0075] | no | no | NOT_SUPPORTED_SIMULTANEOUS |
| CMU-MOSI L+V | 8 | D3 | -0.0117 | [-0.0300, +0.0066] | no | no | NOT_SUPPORTED_SIMULTANEOUS |
| CMU-MOSI L+V | 32 | D0 | -0.0184 | [-0.0353, -0.0015] | no | no | NOT_SUPPORTED_SIMULTANEOUS |
| CMU-MOSI L+V | 32 | D1 | -0.0196 | [-0.0361, -0.0030] | no | no | NOT_SUPPORTED_SIMULTANEOUS |
| CMU-MOSI L+V | 32 | D2 | -0.0184 | [-0.0353, -0.0015] | no | no | NOT_SUPPORTED_SIMULTANEOUS |
| CMU-MOSI L+V | 32 | D3 | -0.0283 | [-0.0479, -0.0086] | no | no | NOT_SUPPORTED_SIMULTANEOUS |
| CMU-MOSI L+A | 8 | D0 | -0.0062 | [-0.0205, +0.0081] | no | no | NOT_SUPPORTED_SIMULTANEOUS |
| CMU-MOSI L+A | 8 | D1 | -0.0066 | [-0.0199, +0.0067] | no | no | NOT_SUPPORTED_SIMULTANEOUS |
| CMU-MOSI L+A | 8 | D2 | -0.0062 | [-0.0205, +0.0081] | no | no | NOT_SUPPORTED_SIMULTANEOUS |
| CMU-MOSI L+A | 8 | D3 | -0.0078 | [-0.0216, +0.0061] | no | no | NOT_SUPPORTED_SIMULTANEOUS |
| CMU-MOSI L+A | 32 | D0 | -0.0235 | [-0.0424, -0.0047] | no | no | NOT_SUPPORTED_SIMULTANEOUS |
| CMU-MOSI L+A | 32 | D1 | -0.0199 | [-0.0365, -0.0033] | no | no | NOT_SUPPORTED_SIMULTANEOUS |
| CMU-MOSI L+A | 32 | D2 | -0.0235 | [-0.0424, -0.0047] | no | no | NOT_SUPPORTED_SIMULTANEOUS |
| CMU-MOSI L+A | 32 | D3 | -0.0512 | [-0.0737, -0.0287] | no | no | NOT_SUPPORTED_SIMULTANEOUS |
| Enrico | 8 | D0 | +0.1461 | [+0.0847, +0.2074] | yes | yes | SIMULTANEOUS_STATISTICAL_AND_PRACTICAL_SUPPORT |
| Enrico | 8 | D1 | +0.1495 | [+0.0882, +0.2107] | yes | yes | SIMULTANEOUS_STATISTICAL_AND_PRACTICAL_SUPPORT |
| Enrico | 8 | D2 | +0.1461 | [+0.0847, +0.2074] | yes | yes | SIMULTANEOUS_STATISTICAL_AND_PRACTICAL_SUPPORT |
| Enrico | 8 | D3 | +0.0598 | [+0.0048, +0.1149] | yes | yes | SIMULTANEOUS_STATISTICAL_AND_PRACTICAL_SUPPORT |
| Enrico | 32 | D0 | +0.2722 | [+0.1839, +0.3605] | yes | yes | SIMULTANEOUS_STATISTICAL_AND_PRACTICAL_SUPPORT |
| Enrico | 32 | D1 | +0.2756 | [+0.1875, +0.3637] | yes | yes | SIMULTANEOUS_STATISTICAL_AND_PRACTICAL_SUPPORT |
| Enrico | 32 | D2 | +0.2722 | [+0.1839, +0.3605] | yes | yes | SIMULTANEOUS_STATISTICAL_AND_PRACTICAL_SUPPORT |
| Enrico | 32 | D3 | -0.0670 | [-0.1432, +0.0092] | no | no | NOT_SUPPORTED_SIMULTANEOUS |
| UCI HAR | 8 | D0 | +0.2268 | [+0.1097, +0.3440] | no | yes | NOT_SUPPORTED_SIMULTANEOUS |
| UCI HAR | 8 | D1 | +0.2643 | [+0.1417, +0.3869] | no | yes | NOT_SUPPORTED_SIMULTANEOUS |
| UCI HAR | 8 | D2 | +0.2268 | [+0.1097, +0.3440] | no | yes | NOT_SUPPORTED_SIMULTANEOUS |
| UCI HAR | 8 | D3 | +0.0695 | [-0.0080, +0.1471] | no | yes | NOT_SUPPORTED_SIMULTANEOUS |
| UCI HAR | 32 | D0 | +0.3195 | [+0.2312, +0.4079] | yes | yes | SIMULTANEOUS_STATISTICAL_AND_PRACTICAL_SUPPORT |
| UCI HAR | 32 | D1 | +0.3110 | [+0.2154, +0.4066] | yes | yes | SIMULTANEOUS_STATISTICAL_AND_PRACTICAL_SUPPORT |
| UCI HAR | 32 | D2 | +0.3195 | [+0.2312, +0.4079] | yes | yes | SIMULTANEOUS_STATISTICAL_AND_PRACTICAL_SUPPORT |
| UCI HAR | 32 | D3 | -0.0332 | [-0.1127, +0.0464] | no | no | NOT_SUPPORTED_SIMULTANEOUS |

U values are identical across diagnostics per cell and are shown in Table 5.2 for compactness; `U > 0` favors B, `U < 0` favors A.

### Table 5.2 Shared retrained-additive utility and diagnostic summary

| Task | d | U mean | U adj 95% CI | Practical negative U<=-0.005 (A better than B) |
|---|---|---|---|---|
| CMU-MOSI L+V | 8 | -0.0186 | [-0.0418, +0.0046] | yes |
| CMU-MOSI L+V | 32 | -0.0656 | [-0.1091, -0.0221] | yes |
| CMU-MOSI L+A | 8 | -0.0134 | [-0.0350, +0.0083] | yes |
| CMU-MOSI L+A | 32 | -0.0805 | [-0.1141, -0.0470] | yes |
| Enrico | 8 | -0.1290 | [-0.1823, -0.0758] | yes |
| Enrico | 32 | -0.1722 | [-0.2615, -0.0830] | yes |
| UCI HAR | 8 | -0.0500 | [-0.1183, +0.0182] | yes |
| UCI HAR | 32 | -0.1177 | [-0.2077, -0.0277] | yes |

### Table 5.3 Per-diagnostic classification

| Diag | Task | Simultaneous support cells | Practical-both cells | Classification |
|---|---|---|---|---|
| D0 | CMU-MOSI L+V | 0/2 | 0 | NOT_SUPPORTED |
| D0 | CMU-MOSI L+A | 0/2 | 0 | NOT_SUPPORTED |
| D0 | Enrico | 2/2 | 2 | DIRECTIONAL_DISAGREEMENT_SUPPORTED_AT_LEAST_ONE_CELL |
| D0 | UCI HAR | 1/2 | 2 | DIRECTIONAL_DISAGREEMENT_SUPPORTED_AT_LEAST_ONE_CELL |
| D0 | ACROSS DATASETS | — | — | SUPPORTED_IN_MULTIPLE_DATASET_TASKS |
| D1 | CMU-MOSI L+V | 0/2 | 0 | NOT_SUPPORTED |
| D1 | CMU-MOSI L+A | 0/2 | 0 | NOT_SUPPORTED |
| D1 | Enrico | 2/2 | 2 | DIRECTIONAL_DISAGREEMENT_SUPPORTED_AT_LEAST_ONE_CELL |
| D1 | UCI HAR | 1/2 | 2 | DIRECTIONAL_DISAGREEMENT_SUPPORTED_AT_LEAST_ONE_CELL |
| D1 | ACROSS DATASETS | — | — | SUPPORTED_IN_MULTIPLE_DATASET_TASKS |
| D2 | CMU-MOSI L+V | 0/2 | 0 | NOT_SUPPORTED |
| D2 | CMU-MOSI L+A | 0/2 | 0 | NOT_SUPPORTED |
| D2 | Enrico | 2/2 | 2 | DIRECTIONAL_DISAGREEMENT_SUPPORTED_AT_LEAST_ONE_CELL |
| D2 | UCI HAR | 1/2 | 2 | DIRECTIONAL_DISAGREEMENT_SUPPORTED_AT_LEAST_ONE_CELL |
| D2 | ACROSS DATASETS | — | — | SUPPORTED_IN_MULTIPLE_DATASET_TASKS |
| D3 | CMU-MOSI L+V | 0/2 | 0 | NOT_SUPPORTED |
| D3 | CMU-MOSI L+A | 0/2 | 0 | NOT_SUPPORTED |
| D3 | Enrico | 1/2 | 1 | DIRECTIONAL_DISAGREEMENT_SUPPORTED_AT_LEAST_ONE_CELL |
| D3 | UCI HAR | 0/2 | 1 | NOT_SUPPORTED |
| D3 | ACROSS DATASETS | — | — | SUPPORTED_IN_ONE_DATASET_TASK |

### Table 5.4 Cell-level cross-diagnostic survival

| Task | d | D0 | D1 | D2 alias | D3 | Distinct supports | Survival classification |
|---|---|---|---|---|---|---|---|
| Enrico | 8 | True | True | True | True | 3 | SURVIVES_ALL_THREE_DISTINCT_DIAGNOSTICS |
| Enrico | 32 | True | True | True | False | 2 | SURVIVES_COEFFICIENT_DELETION_AND_OFFICIAL_EMAP_ONLY |
| UCI HAR | 8 | False | False | False | False | 0 | NOT_SUPPORTED_BY_ANY_DISTINCT_DIAGNOSTIC |
| UCI HAR | 32 | True | True | True | False | 2 | SURVIVES_COEFFICIENT_DELETION_AND_OFFICIAL_EMAP_ONLY |
| CMU-MOSI L+A | 8 | False | False | False | False | 0 | NOT_SUPPORTED_BY_ANY_DISTINCT_DIAGNOSTIC |
| CMU-MOSI L+A | 32 | False | False | False | False | 0 | NOT_SUPPORTED_BY_ANY_DISTINCT_DIAGNOSTIC |
| CMU-MOSI L+V | 8 | False | False | False | False | 0 | NOT_SUPPORTED_BY_ANY_DISTINCT_DIAGNOSTIC |
| CMU-MOSI L+V | 32 | False | False | False | False | 0 | NOT_SUPPORTED_BY_ANY_DISTINCT_DIAGNOSTIC |

### Table 5.5 Pairwise projection disagreement (ΔL = NLL(diag_a) − NLL(diag_b))

| Task | d | Pair | ΔL mean | Adj 95% CI (M=24) | Practical disagreement | Decision |
|---|---|---|---|---|---|---|
| Enrico | 8 | D1−D0 | +0.0034 | [-0.0026, +0.0094] | no | INCONCLUSIVE |
| Enrico | 8 | D3−D0 | -0.0862 | [-0.1204, -0.0520] | yes | PRACTICAL_DISAGREEMENT_SECOND_WORSE_HIGHER_NLL |
| Enrico | 8 | D3−D1 | -0.0896 | [-0.1242, -0.0551] | yes | PRACTICAL_DISAGREEMENT_SECOND_WORSE_HIGHER_NLL |
| Enrico | 32 | D1−D0 | +0.0034 | [-0.0044, +0.0111] | no | INCONCLUSIVE |
| Enrico | 32 | D3−D0 | -0.3392 | [-0.3948, -0.2837] | yes | PRACTICAL_DISAGREEMENT_SECOND_WORSE_HIGHER_NLL |
| Enrico | 32 | D3−D1 | -0.3426 | [-0.3987, -0.2864] | yes | PRACTICAL_DISAGREEMENT_SECOND_WORSE_HIGHER_NLL |
| UCI HAR | 8 | D1−D0 | +0.0374 | [-0.0140, +0.0889] | no | INCONCLUSIVE |
| UCI HAR | 8 | D3−D0 | -0.1573 | [-0.2973, -0.0173] | yes | PRACTICAL_DISAGREEMENT_SECOND_WORSE_HIGHER_NLL |
| UCI HAR | 8 | D3−D1 | -0.1947 | [-0.3518, -0.0377] | yes | PRACTICAL_DISAGREEMENT_SECOND_WORSE_HIGHER_NLL |
| UCI HAR | 32 | D1−D0 | -0.0086 | [-0.0555, +0.0383] | no | INCONCLUSIVE |
| UCI HAR | 32 | D3−D0 | -0.3527 | [-0.4633, -0.2421] | yes | PRACTICAL_DISAGREEMENT_SECOND_WORSE_HIGHER_NLL |
| UCI HAR | 32 | D3−D1 | -0.3441 | [-0.4660, -0.2223] | yes | PRACTICAL_DISAGREEMENT_SECOND_WORSE_HIGHER_NLL |
| CMU-MOSI L+A | 8 | D1−D0 | -0.0004 | [-0.0048, +0.0040] | no | INCONCLUSIVE |
| CMU-MOSI L+A | 8 | D3−D0 | -0.0016 | [-0.0055, +0.0022] | no | INCONCLUSIVE |
| CMU-MOSI L+A | 8 | D3−D1 | -0.0012 | [-0.0055, +0.0031] | no | INCONCLUSIVE |
| CMU-MOSI L+A | 32 | D1−D0 | +0.0036 | [-0.0026, +0.0099] | no | INCONCLUSIVE |
| CMU-MOSI L+A | 32 | D3−D0 | -0.0277 | [-0.0399, -0.0154] | yes | PRACTICAL_DISAGREEMENT_SECOND_WORSE_HIGHER_NLL |
| CMU-MOSI L+A | 32 | D3−D1 | -0.0313 | [-0.0451, -0.0175] | yes | PRACTICAL_DISAGREEMENT_SECOND_WORSE_HIGHER_NLL |
| CMU-MOSI L+V | 8 | D1−D0 | +0.0005 | [-0.0082, +0.0093] | no | INCONCLUSIVE |
| CMU-MOSI L+V | 8 | D3−D0 | -0.0014 | [-0.0058, +0.0030] | no | INCONCLUSIVE |
| CMU-MOSI L+V | 8 | D3−D1 | -0.0019 | [-0.0113, +0.0075] | no | INCONCLUSIVE |
| CMU-MOSI L+V | 32 | D1−D0 | -0.0012 | [-0.0057, +0.0033] | no | INCONCLUSIVE |
| CMU-MOSI L+V | 32 | D3−D0 | -0.0099 | [-0.0191, -0.0007] | yes | PRACTICAL_DISAGREEMENT_SECOND_WORSE_HIGHER_NLL |
| CMU-MOSI L+V | 32 | D3−D1 | -0.0087 | [-0.0192, +0.0019] | no | INCONCLUSIVE |

### Table 5.6 Centering sensitivity and projection logit disagreement

| Task | d | max |D2−D0| (alias) | max |D1−D0| (rms) | max |D3−D0| (rms) |
|---|---|---|---|---|
| Enrico | 32 | 4.88e-15 | 0.449 (0.061) | 6.128 (0.455) |
| Enrico | 8 | 5.02e-15 | 0.634 (0.060) | 3.437 (0.287) |
| UCI HAR | 32 | 1.17e-14 | 1.738 (0.239) | 12.808 (1.277) |
| UCI HAR | 8 | 1.15e-14 | 3.851 (0.338) | 34.105 (1.671) |
| CMU-MOSI L+A | 32 | 3.55e-15 | 0.844 (0.107) | 1.468 (0.247) |
| CMU-MOSI L+A | 8 | 2.66e-15 | 0.479 (0.096) | 0.272 (0.051) |
| CMU-MOSI L+V | 32 | 1.55e-15 | 0.593 (0.091) | 1.444 (0.185) |
| CMU-MOSI L+V | 8 | 3.77e-15 | 0.607 (0.126) | 0.284 (0.069) |

D1 (official EMAP with evaluation marginals) differs from uncentered coefficient deletion only through the exact centering correction terms; D1−D0 loss differences are small and adjusted CIs include 0 in all cells (Table 5.5). D2 equals D0 to numerical precision. D3 differs much more because the joint-distribution OLS projection uses the empirical cross-modal joint distribution on outer-training observations rather than product marginals. Exact own-vs-other model comparisons and all projection disagreements are reported, including negative/inconclusive cells.

## 6. Task 6 — Independent replay, controls, and leakage verification

**Independent verifier receipt:** `A2S6A_INDEPENDENT_VERIFICATION_RECEIPT.json` SHA `b4678e51867c12d4c89d9d63cbae5994e2d972933ee754cf14af458db8d2b050`; status `A2S6A_INDEPENDENT_VERIFICATION_VERIFIED` (27/27 checks passed), zero production imports at entry/exit (`0`), 8 cells × 5 folds, 48 condition metric rows, 64 diagnostic inference rows, 24 pairwise projection rows, and 4 representative independent refits.

Independent recovery parity: max eta_B diff `1.024e-05`, max noint B diff `9.300e-06`, max D2−D0 alias diff `1.171e-14`, max A2-S5 public metric diff `0.000e+00`.

Representative independent refits (SciPy L-BFGS-B on frozen selected penalties; d=8 covering all four tasks, binary + multiclass):

| Fold job | Selected λ_B | Max |Δprob| | Max |Δeta| | Δ mean NLL | Success |
|---|---|---|---|---|---|
| mosi_lv__fold0__d8__n100__raw | 100 | 6.632e-08 | 4.767e-07 | -0.000000 | True |
| mosi_la__fold1__d8__n100__raw | 100 | 5.001e-08 | 2.723e-07 | -0.000000 | True |
| enrico_sw__fold2__d8__n100__raw | 100 | 9.778e-08 | 3.513e-06 | -0.000000 | True |
| har_ag__fold3__d8__n100__raw | 10 | 1.358e-06 | 1.951e-05 | +0.000000 | True |

Controls passed: known metric control, positive directional-disagreement synthetic control, negative reversed-sign control, nonzero-centering projection control, official EMAP small-exhaustive algebra, split-isolation checks, fail-closed tamper detection for metric/decision/classification and leaky split/eval-fit controls. No evaluation labels were used in any diagnostic projection; joint-LS fitting used outer-training observations only and recovery/preprocessing fit only outer-training inputs.

## 7. Resources, provenance, and reproducibility

- **Resource accounting receipt:** `A2S6A_ALL_AUTHORIZED_CAPS_WITHIN`; total CPU `0.1101` / 12.0 core-hours (ledger `276.20` s + conservative pre-attempt overhead `120.0` s + accounting self `0.0249` s), GPU `0.000` / 0.0 h, reference transfer `41,234` / 100,000,000 B, new storage `0.0100` / 2.0 GiB, attempts `20` (failed `5` with logs preserved).

- **Frozen inputs/reference:** A2-S5 config/freeze/results/report hashes unchanged; official EMAP repository cloned at commit `b14bed3dbb4b2bba417fa4974f113506e596483c` (emap.py SHA `7596430f0e66883bde53310c8c85ca15809abfdaa5e2f99db638248ebc82014e`); Lengerich et al. functional ANOVA reference URL recorded in config.

- **Public-safe artifacts:** config `acmmm/paper_a/A2S6A_FROZEN_ANALYSIS_CONFIG.json`; scripts `a2s6a_*.py`; erratum markdown; report; vector PDF figures; public receipts `A2S5`-compatible naming `A2S6A_*`; tests `acmmm/paper_a/tests/test_a2s6a_qualification.py`. External private stage `acmmm-data/paper_a-a2s6a/` holds raw frozen A2S5 inputs/features, recovered private parameter archive, private diagnostic logits, failed logs, superseded freeze receipts and attempts ledger; never committed.

- **No prohibited operations:** zero GPU, no package installs, no new datasets, no sealed evaluation, no backbone training, no A2-S6B, no historical A2-S5 artifact modification.

## 8. Limitations, classifications, and interpretation

1. **Survival classification:** primary official product-marginal EMAP `D1`: SUPPORTED_IN_MULTIPLE_DATASET_TASKS; historical coefficient deletion `D0` and alias `D2`: SUPPORTED_IN_MULTIPLE_DATASET_TASKS/SUPPORTED_IN_MULTIPLE_DATASET_TASKS; joint-distribution least-squares `D3`: SUPPORTED_IN_ONE_DATASET_TASK. The disagreement claim survives product-marginal/coefficient-deletion definitions in Enrico (both dims) and HAR d32, but does not uniformly survive the joint-distribution least-squares additive projection.

2. **Diagnostic dependence/centering:** `D2` is an algebraic alias of `D0` (zero-mean training standardization) and is not independent evidence. Product-marginal EMAP with evaluation marginals (`D1`) is equivalent to coefficient deletion re-centered at evaluation marginal means; its empirical difference from uncentered `D0` is directionally small and CIs include zero. Coefficient deletion is centering-dependent; arbitrary centering sensitivity is quantified by the exact linear correction formula and by the D1−D0/D3−D0 comparisons.

3. **Restricted additive projections:** all diagnostics project/delete within the frozen bilinear linear-additive family over PCA-score coordinates. They do not estimate an unrestricted functional ANOVA decomposition; pure interaction definitions that allow arbitrary main-effect functions are a different estimand (Lengerich et al. 2020).

4. **Development-only scope:** all four dataset-tasks are real development splits; official MOSI/HAR test and Enrico reserve remain sealed and unscored. Modest independent units (MOSI 61 videos, HAR 21 participants) limit power and external validity; multiple groups/folds are not independent replicate draws. Group counts and class imbalance limit threshold/calibration claims.

5. **Practical margin:** 0.005 nats was prespecified; no claim is made for inconclusive cells, and failure to reject is not equivalence. Negative findings (MOSI nulls; D3 loss of simultaneous support in Enrico d32 and HAR d32; no positive D3 reliance there) are preserved and reported.

6. **Reporting correction:** A2-S5 numerical classifications are retained unchanged; only the sign interpretation of U is corrected. Under the corrected sign, A2-S5 supported cells have negative incremental utility of B relative to retrained additive A, not positive utility of B. This erratum is required reading alongside the historical A2-S5 report.

7. **Exploration label:** A2-S6A diagnoses are exploratory/mechanistic extensions of already observed A2-S5 development outcomes, not confirmatory sealed-test evidence.

## 9. Figures and pointers

- Figures: `acmmm/paper_a/figures/A2S6A_fig1_diagnostic_reliance_comparison.pdf`, `A2S6A_fig2_projection_disagreement.pdf`, `A2S6A_fig3_support_and_centering.pdf`.

- Erratum: `acmmm/paper_a/A2S6A_A2S5_REPORTING_ERRATUM.md`. Machine-readable receipts: `A2S6A_{PREFLIGHT,PROTOCOL_FREEZE,ERRATUM_AUDIT,MATH_VERIFICATION,RECOVERY,DIAGNOSTICS_RESULTS,INDEPENDENT_VERIFICATION,RESOURCE_ACCOUNTING,FINAL_VERIFICATION}_RECEIPT.json` under `acmmm/paper_a/receipts/`.

- **STOP after A2-S6A.** No A2-S6B, sealed scoring, new data, training, LSMI, selector revival, historical modification, or unrelated branch without separate explicit approval.
