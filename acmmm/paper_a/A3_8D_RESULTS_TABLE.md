# A3-8D Results Tables — Matched Quartet Training

**Evaluation:** `development_assess` primary quartets (79 quartets / 316 rows / 14 speakers), speaker-equal manifest weights, seed-averaged over 5 seeds, speaker t CI/tests df=13. Primary interaction-capable family: `ADD7`, `ADD7_BIN`, `FUSE2`, `FUSE7`, one-sided Bonferroni `m=4`, meaningful margin `U>=0.01` nats. Receipt: `receipts/A3_8D_ANALYSIS_RECEIPT.json`.

## 1. Primary raw U, NLL, predictive metrics and decomposition

| Arm | Raw U (95% CI) | one-sided p_bonf / decision | Raw NLL (95% CI) | AUROC (95% CI) | Balanced acc | Exact4 | Strict ranking | C_bin (95% CI); p_bonf | B; M | Cal. U (95% CI) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ADD2 | −0.0002 [−0.0003,−0.0002] | n/a; additive baseline | 0.6934 [0.6933,0.6935] | 0.5019 [0.4925,0.5113] | 0.5050 | 0.0000 | 0.0000 | 0.0000 [0.0000,0.0000]; 1.0 | 0.0000; 0.0002 | −0.0000 [−0.0000,−0.0000] |
| ADD7 | 0.0490 [−0.0089,0.1069] | 0.1816; **NOT_SUPPORTED** | 0.6442 [0.5862,0.7021] | 0.7092 [0.6402,0.7781] | 0.6531 | 0.2245 | 0.3299 | 1.4609 [1.0107,1.9111]; 4.60e-5 | 0.1826; 0.1336 | 0.0572 [0.0266,0.0878] |
| ADD7_BIN | 0.0535 [0.0070,0.1000] | 0.0545; **NOT_SUPPORTED** | 0.6396 [0.5931,0.6861] | 0.6966 [0.6337,0.7595] | 0.6511 | 0.1968 | 0.3272 | 1.1242 [0.7754,1.4730]; 4.94e-5 | 0.1405; 0.0870 | 0.0511 [0.0251,0.0772] |
| FUSE2 | 0.0735 [0.0380,0.1089] | 0.00125; **SUPPORTED_MEANINGFUL_U** | 0.6197 [0.5842,0.6551] | 0.7338 [0.6655,0.8020] | 0.6688 | 0.2695 | 0.3567 | 0.9868 [0.6939,1.2797]; 3.10e-5 | 0.1233; 0.0499 | 0.0670 [0.0387,0.0953] |
| FUSE7 | 0.0649 [0.0058,0.1240] | 0.0678; **NOT_SUPPORTED** | 0.6283 [0.5691,0.6874] | 0.7203 [0.6497,0.7909] | 0.6465 | 0.2284 | 0.3404 | 1.3412 [0.8949,1.7876]; 1.02e-4 | 0.1677; 0.1028 | 0.0618 [0.0271,0.0966] |

ADD2 U was ≤0 for every speaker/role/seed (`max U = −1.94e-5`, 0 violations across 385 speaker-role-seed combinations). Class-wise mixed-logit contrast max abs: ADD2 `2.38e-7`, ADD7/ADD7_BIN `4.77e-7` (zero as required); FUSE2 `2.60`, FUSE7 `2.42` (non-zero nonlinear class interaction). Hard-collapse and linear-collapse secondaries are in §4.

## 2. Arm contrasts on primary U (all 10 pairs; two-sided paired speaker t, exploratory Bonferroni m=10)

| Contrast (A − B) | Raw U diff (95% CI) | Raw p_bonf; decision | Calibrated U diff (95% CI) | Cal p_bonf; decision |
|---|---:|---|---:|---|
| ADD2 − ADD7 | −0.0492 [−0.1072,0.0087] | .892; NOT_DETECTED | −0.0572 [−0.0878,−0.0266] | .0140; DIFFERS_BONF |
| ADD2 − ADD7_BIN | −0.0538 [−0.1003,−0.0073] | .266; NOT_DETECTED | −0.0511 [−0.0772,−0.0251] | .00954; DIFFERS_BONF |
| ADD2 − FUSE2 | −0.0737 [−0.1092,−0.0383] | .00605; DIFFERS_BONF | −0.0670 [−0.0953,−0.0387] | .00200; DIFFERS_BONF |
| ADD2 − FUSE7 | −0.0651 [−0.1243,−0.0060] | .333; NOT_DETECTED | −0.0618 [−0.0966,−0.0271] | .0204; DIFFERS_BONF |
| ADD7_BIN − FUSE2 | −0.0199 [−0.0426,0.0027] | .791; NOT_DETECTED | −0.0159 [−0.0275,−0.0042] | .112; NOT_DETECTED |
| ADD7_BIN − FUSE7 | −0.0114 [−0.0296,0.0068] | 1.0; NOT_DETECTED | −0.0107 [−0.0216,0.0002] | .533; NOT_DETECTED |
| ADD7 − ADD7_BIN | −0.0045 [−0.0239,0.0149] | 1.0; NOT_DETECTED | 0.0061 [−0.0032,0.0153] | 1.0; NOT_DETECTED |
| ADD7 − FUSE2 | −0.0245 [−0.0586,0.0096] | 1.0; NOT_DETECTED | −0.0098 [−0.0261,0.0065] | 1.0; NOT_DETECTED |
| ADD7 − FUSE7 | −0.0159 [−0.0402,0.0084] | 1.0; NOT_DETECTED | −0.0046 [−0.0173,0.0080] | 1.0; NOT_DETECTED |
| FUSE2 − FUSE7 | 0.0086 [−0.0216,0.0387] | 1.0; NOT_DETECTED | 0.0052 [−0.0084,0.0187] | 1.0; NOT_DETECTED |

## 3. Optimization diagnostics and sensitivity evaluations

| Arm | Selected epochs | Selected lr counts | Selected val NLL | U train / select / assess / dev |
|---|---|---|---:|---|
| ADD2 | [90,90,59,82,96] (mean 83.4) | 0.003 ×5 | 0.6934 | −0.0001 / −0.0002 / −0.0002 / −0.0002 |
| ADD7 | [3,2,3,4,3] (mean 3.0) | 0.001 ×4, 0.003 ×1 | 0.6265 | 0.4077 / 0.0666 / 0.0156 / 0.0490 |
| ADD7_BIN | [3,2,4,3,4] (mean 3.2) | 0.001 ×4, 0.003 ×1 | 0.6625 | 0.3084 / 0.0307 / 0.0164 / 0.0535 |
| FUSE2 | [1,1,2,1,1] (mean 1.2) | 0.001 ×3, 0.003 ×2 | 0.6449 | 0.2751 / 0.0482 / 0.0307 / 0.0735 |
| FUSE7 | [4,4,5,4,4] (mean 4.2) | 0.001 ×5 | 0.6393 | 0.3749 / 0.0538 / 0.0216 / 0.0649 |

- **Sentence variant (13 quartets/13 speakers, all `IEO`) raw U:** ADD2 −0.0002, ADD7 .0645, ADD7_BIN .0634, FUSE2 .0820, FUSE7 .0455; AUROC .500/.746/.704/.750/.712; exact4 0/.200/.262/.323/.231; strict .000/.385/.400/.400/.277.
- **Intensity-token variant (62 quartets/14 speakers, all `XX`) raw U:** ADD2 −0.0003, ADD7 .0386, ADD7_BIN .0320, FUSE2 .0530, FUSE7 .0424; AUROC .491/.683/.669/.705/.683; exact4 0/.191/.183/.244/.201; strict .000/.321/.284/.315/.299.
- **Negative-emotion-equal weight sensitivity:** U/NLL/AUROC essentially unchanged (max |ΔU| <3e-4; e.g. FUSE2 U .0737 vs .0735, ADD7 .0489 vs .0490).
- **Calibrated U:** all four interaction-capable arms have positive calibrated U with 95% speaker CI excluding 0 (.0511–.0670); ADD2 ≈0.

### Collapse operators (seven-logit arms, primary)

| Arm | Hard acc / balanced / Exact4 | Linear raw NLL / U / AUROC / exact4 | Linear calibrated U |
|---|---:|---:|---:|
| ADD7 | .6445 / .6445 / .1848 | 1.745 / −1.051 / .496 / .000 | −0.004 |
| ADD7_BIN | .6361 / .6361 / .1392 | 1.440 / −0.747 / .495 / .000 | n/a |
| FUSE7 | .6460 / .6460 / .1838 | 1.224 / −0.531 / .582 / .000 | +0.002 |

Hard argmax is decision-only (no hard NLL/AUROC). Linear collapse is near chance and negative U, consistent with certificate.

## 4. Controls on matched primary quartets

| Control | Raw U | NLL | AUROC | Balanced acc | Exact4 | Strict ranking |
|---|---:|---:|---:|---:|---:|---:|
| Constant/chance p=.5 | 0.0000 | 0.6931 | 0.500 | 0.500 | 0.0000 (random ref .0625) | 0.000 (iid continuous ref .1667) |
| Orientation-null ADD2 | −0.0002 | 0.6934 | .502 | .501 | .000 | .000 |
| Orientation-null ADD7 | −0.1180 | 0.8111 | .521 | .515 | .128 | .191 |
| Orientation-null ADD7_BIN | −0.0774 | 0.7705 | .519 | .514 | .108 | .185 |
| Orientation-null FUSE2 | −0.0425 | 0.7356 | .514 | .508 | .140 | .188 |
| Orientation-null FUSE7 | −0.0896 | 0.7828 | .519 | .514 | .129 | .193 |
| Metadata combined | −0.0511 | 0.7443 | .500 | .500 | .000 | — |
| Metadata same-recording/speaker/sentence/intensity/donor | all ≤−0.008 | .701–3.068 | .500 | .500 | .000 | — |
| Target-leakage emotion-token (excluded) | +0.6931 | 0.000 | 1.000 | 1.000 | 1.000 | — |

- **Unimodal ablations:** every arm × {video-only, audio-only} has AUROC = balanced = .500, Exact4 = 0, strict ranking = 0, and U range `−0.116..−0.007` (negative; e.g. FUSE2 video-only −0.0113, audio-only −0.0070).
- **Orientation null** (5 deterministic within-quartet label-orientation masks × 5 model seeds =25 combinations per arm) has negative U for all interaction arms and AUROC ~.51–.52; it destroys the true orientation-aligned interaction benefit.

## 5. Frozen A3-8B checkpoint recalibration controls (fit only on matched source_assess; development evaluation)

Source_assess prevalence target `0.5`; original A3-8B source_assess prevalence `0.1664`; prior log-odds shift `+1.6113`. All calibration fits succeeded.

| Arm | Method | NLL | U | AUROC | Balanced acc | Exact4 | Strict ranking |
|---|---|---:|---:|---:|---:|---:|---:|
| ADD2 | raw uncalibrated | 1.5409 | −0.8477 | .488 | .565 | .000 | .000 |
| | original calibration | 0.9945 | −0.3013 | .488 | .565 | .000 | .000 |
| | prior-odds correction | 0.8225 | −0.1293 | .488 | .433 | .000 | .000 |
| | intercept-only | 0.8238 | −0.1307 | .488 | .440 | .000 | .000 |
| | temp+intercept | 0.6944 | −0.0013 | .488 | .443 | .000 | .000 |
| ADD7 | raw | 0.9522 | −0.2591 | .618 | .582 | .000 | .115 |
| | original | 0.8700 | −0.1768 | .618 | .582 | .000 | .115 |
| | prior-odds | 0.7432 | −0.0500 | .618 | .569 | .033 | .115 |
| | intercept-only | 0.7291 | −0.0359 | .618 | .572 | .046 | .115 |
| | temp+intercept | 0.6706 | +0.0226 | .618 | .570 | .044 | .115 |
| ADD7_BIN | raw | 1.1908 | −0.4977 | .587 | .572 | .000 | .063 |
| | original | 0.9134 | −0.2202 | .587 | .572 | .000 | .063 |
| | prior-odds | 0.7572 | −0.0640 | .587 | .540 | .015 | .063 |
| | intercept-only | 0.7470 | −0.0539 | .587 | .544 | .012 | .063 |
| | temp+intercept | 0.6806 | +0.0125 | .587 | .541 | .010 | .063 |
| FUSE2 | raw | 1.0665 | −0.3733 | .583 | .568 | .000 | .029 |
| | original | 0.9194 | −0.2263 | .583 | .568 | .000 | .029 |
| | prior-odds | 0.7360 | −0.0429 | .583 | .497 | .000 | .029 |
| | intercept-only | 0.7309 | −0.0377 | .583 | .493 | .002 | .029 |
| | temp+intercept | 0.6834 | +0.0097 | .583 | .494 | .000 | .029 |
| FUSE7 | raw | 0.9879 | −0.2948 | .626 | .501 | .000 | .115 |
| | original | 0.9155 | −0.2224 | .626 | .501 | .000 | .115 |
| | prior-odds | 0.6732 | +0.0199 | .626 | .553 | .041 | .115 |
| | intercept-only | 0.6723 | +0.0208 | .626 | .553 | .044 | .115 |
| | temp+intercept | 0.6694 | +0.0237 | .626 | .550 | .044 | .115 |

**Prevalence shift effect (prior-odds − original), paired speaker ΔNLL:** ADD2 −0.1720 [−0.2744,−0.0696], ADD7 −0.1268 [−0.2274,−0.0263], ADD7_BIN −0.1562 [−0.2521,−0.0603], FUSE2 −0.1834 [−0.2692,−0.0977], FUSE7 −0.2423 [−0.2872,−0.1974]. Full temperature+intercept − original ΔNLL: −0.3000, −0.1994, −0.2328, −0.2360, −0.2461 respectively. **Ranking invariance:** AUROC and strict-ranking rate are unchanged across all positive-slope calibration methods (max abs delta `0.0`); prevalence/intercept recalibration improves NLL/U but cannot change ranking or quartet-structure performance. Retraining (A3-8D) improves U to .049–.074, AUROC to .697–.734, strict ranking to .327–.357, Exact4 to .197–.270, far beyond recalibration alone.
