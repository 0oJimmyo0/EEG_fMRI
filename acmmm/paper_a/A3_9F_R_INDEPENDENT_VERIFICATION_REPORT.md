# A3-9F-R Independent Verification Report

**Status:** `A3_9F_R_VERIFY_VERIFIED` (all checks true; 872 independent comparisons, 0 errors)  
**Starting HEAD:** `a70029c34c7dbba22a647151c02e7af015d4ec4a`  
**Corrected analysis receipt:** `receipts/A3_9F_R_CORRECTED_ANALYSIS_RECEIPT.json`  
**Verification receipt:** `receipts/A3_9F_R_VERIFY_RECEIPT.json`  
**Method:** independent pandas grouped aggregation from existing observation CSVs (`A3_9F_ACCURACY_BY_SHAPE.csv`, `A3_9F_Q_RESPONSE_CURVES.csv`); no production aggregation imports or duplicated production helper code.

## Independent checks
- **Historical preservation:** all historical A3-9F public files, scripts, receipts, frozen protocol and `private:paper_a-a3_9f/*` tree hashes match the baseline recorded before correction (`historical_A3_9F_artifacts_preserved=true`, `historical_protocol_unchanged=true`).
- **Defect scope:** historical per-seed and per-assignment contrasts equal exactly `0.5 ×` corrected values (`max |old − 0.5×corrected| = 0.0` for H1/H2/H3); historical mean per-seed/per-assignment contrasts therefore equal `0.5 ×` primary, while corrected means equal primary within `≤5.6e-17`.
- **Grouped CSV aggregation:** independent pandas grouping reproduces primary H1/H2/H3 effects, 95% CIs, t(9), raw p, Holm-3, exact sign-flip p, shape vectors, M(k), direction-pooled target curves, trapezoidal AUCs and LOSO summaries to `≤1e-10` (observed max differences ~`1e-12` or less vs receipts).
- **Expected reference ranges:** H1 seed `[0.393080, 0.445476]`, assignment `[0.422578, 0.424052]`; H2 seed `[0.154431, 0.183868]`, assignment `[0.166455, 0.175562]`; H3 seed `[−0.136680, 0.014830]`, assignment `[−0.089750, −0.080514]` — all matched to 6 decimals.
- **Mean identities:** mean corrected per-seed contrast = mean corrected per-assignment contrast = corresponding primary estimate within `1e-10` for H1/H2/H3 (max absolute difference `5.6e-17`).
- **Threshold crossings / coverage:** all 180 threshold-crossing CSV rows recomputed from grouped curves match; 72 coverage rows (represented/unrepresented shapes with evaluation block/row denominators) independently reconstructed from observation CSV + support manifest match.
- **Endpoints:** ordinary reverse q=1 endpoint metrics recomputed from epoch-20 curve rows and existing swapped-head q=1 baseline recomputed from saved logits match corrected/historical receipts within `1e-10`.
- **Curves/crossover:** descriptive direction-pooled target curves confirm color_diff below texture_diff at sampled k=0,1,2,5,10,20 and above at k=50,100,170; sampled-grid crossover bracket `[20,50]` (no interpolation/new inferential claim).
- **Code audit:** historical defect pattern appears exactly twice in `a3_9f_analyze.py` and twice in `a3_9f_verify.py`, nowhere else among A3-9F scripts; corrected script uses `stack.mean(axis=0)` without the extra `0.5`; all remaining `0.5` factors were audited as legitimate DC/DT definitions, half-credit ties, logcosh(s/2), direction/target pooling or trapezoid integration.
- **Sanitization:** all new A3-9F-R public docs/receipts/CSVs are free of private absolute paths.

## Corrected contrast values
| Contrast | Seed per-seed values (42,1027,3407,67,666) | Seed range | Assignment per-assignment (0,1,2) | Assignment range |
|---|---|---|---|---|
| H1 | .419326, .393080, .419426, .439431, .445476 | [.393080, .445476] | .423414, .422578, .424052 | [.422578, .424052] |
| H2 | .165637, .154431, .181054, .175118, .183868 | [.154431, .183868] | .175562, .166455, .174048 | [.166455, .175562] |
| H3 | −.126696, −.093096, −.086718, +.014830, −.136680 | [−.136680, .014830] | −.089750, −.086751, −.080514 | [−.089750, −.080514] |

Elapsed/CPU for independent verifier: `2.72 s` / `2.87 CPU-s` (CPU-only). No training, new outcomes, downloads, tuning, redesign or sealed access.
