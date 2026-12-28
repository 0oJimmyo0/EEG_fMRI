# A3-9F-R Corrected Tables (Versioned Correction)
**Status:** `A3_9F_R_CORRECTED_ANALYSIS_VERIFIED`  
**Historical A3-9F artifacts:** preserved unchanged; see `A3_9F_R_ERRATUM.md` and `A3_9F_R_AFFECTED_CLAIMS.md`.

## Corrected per-seed and per-assignment contrasts

| Contrast | Unit type | Unit | Corrected value | Historical value (halved in error) |
|---|---|---|---:|---:|
| H1 | seed | 42 | +0.41932555 | +0.20966277 |
| H1 | seed | 1027 | +0.39308044 | +0.19654022 |
| H1 | seed | 3407 | +0.41942583 | +0.20971291 |
| H1 | seed | 67 | +0.43943122 | +0.21971561 |
| H1 | seed | 666 | +0.44547555 | +0.22273778 |
| H1 | assignment | 0 | +0.42341369 | +0.21170685 |
| H1 | assignment | 1 | +0.42257783 | +0.21128891 |
| H1 | assignment | 2 | +0.42405163 | +0.21202582 |
| H2 | seed | 42 | +0.16563687 | +0.08281843 |
| H2 | seed | 1027 | +0.15443138 | +0.07721569 |
| H2 | seed | 3407 | +0.18105373 | +0.09052687 |
| H2 | seed | 67 | +0.17511766 | +0.08755883 |
| H2 | seed | 666 | +0.18386762 | +0.09193381 |
| H2 | assignment | 0 | +0.17556168 | +0.08778084 |
| H2 | assignment | 1 | +0.16645512 | +0.08322756 |
| H2 | assignment | 2 | +0.17404755 | +0.08702378 |
| H3 | seed | 42 | -0.12669555 | -0.06334777 |
| H3 | seed | 1027 | -0.09309584 | -0.04654792 |
| H3 | seed | 3407 | -0.08671798 | -0.04335899 |
| H3 | seed | 67 | +0.01482980 | +0.00741490 |
| H3 | seed | 666 | -0.13667966 | -0.06833983 |
| H3 | assignment | 0 | -0.08975020 | -0.04487510 |
| H3 | assignment | 1 | -0.08675125 | -0.04337562 |
| H3 | assignment | 2 | -0.08051409 | -0.04025705 |

| Contrast | Corrected seed range | Corrected assignment range | Historical seed range | Historical assignment range | Mean corrected seed − primary | Mean corrected assignment − primary |
|---|---|---|---|---|---:|---:|
| H1 | [+0.393080, +0.445476] | [+0.422578, +0.424052] | [+0.196540, +0.222738] | [+0.211289, +0.212026] | +5.55e-17 | +5.55e-17 |
| H2 | [+0.154431, +0.183868] | [+0.166455, +0.175562] | [+0.077216, +0.091934] | [+0.083228, +0.087781] | +2.78e-17 | +2.78e-17 |
| H3 | [-0.136680, +0.014830] | [-0.089750, -0.080514] | [-0.068340, +0.007415] | [-0.044875, -0.040257] | -5.55e-17 | -2.78e-17 |

## Primary contrasts rechecked unchanged

| H | Estimate | 95% CI | t(9) | raw p | Holm p | exact sign-flip p | Reject Holm .05 | LOSO mean range |
|---|---:|---|---:|---:|---:|---:|---|---|
| H1 | +0.42335 | [+0.40954, +0.43715] | +69.382 | 6.7808e-14 | 2.0342e-13 | 0.00097656 | True | [+0.4211, +0.4281] |
| H2 | +0.17202 | [+0.16141, +0.18263] | +36.679 | 2.0619e-11 | 4.1237e-11 | 0.00097656 | True | [+0.1697, +0.1751] |
| H3 | -0.08567 | [-0.14959, -0.02175] | -3.032 | 0.014202 | 0.014202 | 0.019531 | True | [-0.1083, -0.0721] |

- Recheck maximum differences vs historical receipt: primary `2.70e-13`, M `3.33e-16`, target curve `5.55e-16`, AUC `2.22e-16`, swapped endpoint `0.00e+00`.
- AUC means: color `0.66061`, texture `0.74629`; H3 unchanged negative `-0.08567` (Holm p `0.014202`).

## Descriptive direction-pooled target curves and observed crossover (no new inference)

| k | Color_diff accuracy | Texture_diff accuracy | Color − texture | Higher target |
|---:|---:|---:|---:|---|
| 0 | 0.4189 | 0.6440 | -0.2252 | texture_diff |
| 1 | 0.4334 | 0.6489 | -0.2156 | texture_diff |
| 2 | 0.4519 | 0.6543 | -0.2024 | texture_diff |
| 5 | 0.5016 | 0.6705 | -0.1690 | texture_diff |
| 10 | 0.5795 | 0.7020 | -0.1225 | texture_diff |
| 20 | 0.6857 | 0.7406 | -0.0549 | texture_diff |
| 50 | 0.8445 | 0.8211 | +0.0234 | color_diff |
| 100 | 0.9481 | 0.8968 | +0.0513 | color_diff |
| 170 | 0.9879 | 0.9411 | +0.0468 | color_diff |

Color_diff is below texture_diff at sampled k=0,1,2,5,10,20 and above at sampled k=50,100,170; the observed sampled-grid crossover is bracketed between k=20 and k=50 without interpolation. This crossover is descriptive and adds no inferential claim; the frozen H3 AUC contrast remains negative overall.
