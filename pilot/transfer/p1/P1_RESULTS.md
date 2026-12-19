# P1 Results — Publication-Oriented Paired-Supervision Allocation Pilot

Status: **frozen pilot results (2026-12-17)**. Machine-readable public results:
`P1_RESULTS.json` (`schema=p1-results-v1`). Private per-participant detail and
prediction archives remain under `.work/runs/p1-paired-allocation/` and are
not public.

## 1. Design summary

- 4 participant-grouped outer folds (9 outer-fit / 3 outer-held-out
  participants), 3 prespecified draws, budgets B=720 and B=1440, N=3/6/9
  participants with prespecified frame allocations (720: 240/120/80; 1440:
  480/240/160), four model families: `band_power` + Ridge (520-d),
  `pretrained_cbramod` fused-pooled + Ridge (800-d), `random_cbramod`
  pooled + Ridge (800-d), `pretrained_labram` pooled + Ridge (800-d).
- 288 total configurations executed on CPU; independent full replay passed.
- Primary metric: participant-macro ROI-macro NMSE using **common
  outer-training reference variance** (evaluator-only, never fitting or
  selection). Budget-local NMSE (allocated-fit-segment variance) and raw MSE
  are reported separately below. All evaluated held-out participants are
  normalized by the common outer-training reference, never their own BOLD.
- Primary interaction: `I = [NMSE_BP(9) − NMSE_PT(9)] − [NMSE_BP(3) −
  NMSE_PT(3)]` where BP = band power Ridge, PT = frozen pooled pretrained
  CBraMod Ridge. Prespecified practical pilot screen: `|I| >= 0.01` and
  directionally consistent participant-level interaction in >= 9/12
  participants after draw averaging (not a significance threshold).

## 2. All condition results (draw-averaged across 3 draws)

| Budget | N | Frames/person | Family | Primary common NMSE (draw SD) | Budget-local NMSE | Raw MSE | Pearson r | R² eval | Bias | Pred var |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1440 | 3 | 480 | band_power | 0.971927 (0.015975) | 0.977347 | 0.991982 | 0.2877 | 0.0282 | -0.01748 | 0.01419 |
| 1440 | 3 | 480 | pretrained_cbramod | 0.972269 (0.008552) | 0.977568 | 0.992265 | 0.2452 | 0.0280 | -0.01206 | 0.03375 |
| 1440 | 3 | 480 | pretrained_labram | 0.981947 (0.002000) | 0.987307 | 1.002192 | 0.2162 | 0.0184 | -0.02721 | 0.02474 |
| 1440 | 3 | 480 | random_cbramod | 0.988782 (0.002898) | 0.994204 | 1.009204 | 0.1639 | 0.0117 | -0.00869 | 0.02533 |
| 1440 | 6 | 240 | band_power | 0.932711 (0.011097) | 0.905329 | 0.951804 | 0.2908 | 0.0665 | -0.01875 | 0.05024 |
| 1440 | 6 | 240 | pretrained_cbramod | 0.968962 (0.008460) | 0.940088 | 0.988917 | 0.2559 | 0.0305 | -0.05429 | 0.04041 |
| 1440 | 6 | 240 | pretrained_labram | 0.961969 (0.004822) | 0.933522 | 0.981720 | 0.2268 | 0.0378 | -0.04017 | 0.04709 |
| 1440 | 6 | 240 | random_cbramod | 0.977773 (0.005752) | 0.948769 | 0.997916 | 0.1745 | 0.0221 | -0.03208 | 0.04432 |
| 1440 | 9 | 160 | band_power | 0.916671 (0.000921) | 0.893076 | 0.935442 | 0.3003 | 0.0823 | -0.02368 | 0.06323 |
| 1440 | 9 | 160 | pretrained_cbramod | 0.941401 (0.001055) | 0.917017 | 0.960719 | 0.2682 | 0.0579 | -0.04967 | 0.05999 |
| 1440 | 9 | 160 | pretrained_labram | 0.948318 (0.000382) | 0.923789 | 0.967764 | 0.2410 | 0.0515 | -0.03309 | 0.05143 |
| 1440 | 9 | 160 | random_cbramod | 0.964811 (0.001006) | 0.939533 | 0.984712 | 0.1938 | 0.0349 | -0.04191 | 0.04975 |
| 720 | 3 | 240 | band_power | 0.987120 (0.021294) | 0.972270 | 1.007475 | 0.2738 | 0.0130 | -0.05123 | 0.02778 |
| 720 | 3 | 240 | pretrained_cbramod | 0.988388 (0.013443) | 0.974221 | 1.008713 | 0.2273 | 0.0119 | -0.05110 | 0.03939 |
| 720 | 3 | 240 | pretrained_labram | 0.990651 (0.004335) | 0.976408 | 1.011078 | 0.1950 | 0.0098 | -0.05686 | 0.02722 |
| 720 | 3 | 240 | random_cbramod | 0.990888 (0.002404) | 0.976682 | 1.011364 | 0.1474 | 0.0096 | -0.02550 | 0.01957 |
| 720 | 6 | 120 | band_power | 0.945596 (0.012517) | 0.921292 | 0.964966 | 0.2773 | 0.0536 | -0.01706 | 0.05967 |
| 720 | 6 | 120 | pretrained_cbramod | 0.987647 (0.014211) | 0.960950 | 1.007997 | 0.2356 | 0.0115 | -0.06977 | 0.06039 |
| 720 | 6 | 120 | pretrained_labram | 0.975154 (0.008086) | 0.949462 | 0.995201 | 0.2027 | 0.0248 | -0.02758 | 0.04041 |
| 720 | 6 | 120 | random_cbramod | 0.990221 (0.003279) | 0.963919 | 1.010671 | 0.1616 | 0.0099 | -0.03206 | 0.02272 |
| 720 | 9 | 80 | band_power | 0.926817 (0.000389) | 0.929151 | 0.945780 | 0.2878 | 0.0721 | -0.00423 | 0.06473 |
| 720 | 9 | 80 | pretrained_cbramod | 0.963121 (0.001238) | 0.965289 | 0.982894 | 0.2363 | 0.0364 | -0.01093 | 0.06540 |
| 720 | 9 | 80 | pretrained_labram | 0.972515 (0.002114) | 0.974361 | 0.992545 | 0.2071 | 0.0274 | -0.00026 | 0.04560 |
| 720 | 9 | 80 | random_cbramod | 0.988348 (0.000959) | 0.989884 | 1.008770 | 0.1633 | 0.0116 | -0.00265 | 0.02201 |

Every condition fits exactly its total frame budget (`N × frames/person =
budget`; unique scans = unique participants = N; total target duration =
B × 2.1 s; unique EEG coverage = B frames). Additional stored fields include
RMSE, R² training-mean denominator, target variance, residual variance,
residual spectral bands (0–0.05/0.05–0.10/0.10–0.15/0.15–Nyquist Hz),
per-draw outcomes, and participant-level summary mean/std/min/median/max.

## 3. Primary endpoints

| Budget | I (interaction) | Direction | Consistency | Participant interaction mean ± SD [min, max] | Per-draw interactions | Screen |
|---:|---:|---|---:|---|---|---|
| **1440 (primary)** | **-0.024388** | BP gains more NMSE reduction from N=3→9 than PT CBraMod | 10/12 negative (2 positive) | -0.024388 ± 0.018247 [-0.054634, +0.006440] | -0.014328, -0.025951, -0.032885 | **PASS** (`|I|≥0.01`, 10≥9 consistent) |
| 720 (supporting) | -0.035036 | same negative direction | 10/12 negative (2 positive) | -0.035036 ± 0.042568 [-0.133520, +0.043422] | +0.010998, -0.075676, -0.040431 | **PASS** (`|I|≥0.01`, 10≥9 consistent) |

Interpretation note: at B=1440, BP−PT difference shifts from −0.000342 at
N=3 to −0.024730 at N=9; at B=720 from −0.001268 at N=3 to −0.036304 at N=9.
The supporting-budget draw 1 is positive, so the interaction is not uniform
across draws. The screen is a pilot practical criterion only, not a
significance test or publication threshold.

## 4. Secondary endpoints

### 4.1 Absolute allocation effect (N=9 minus N=3, same budget)

Negative delta means N=9 has lower NMSE than N=3.

| Budget | Family | Δ NMSE (N9−N3) | Relative to N3 | Participants N9 lower / higher |
|---:|---|---:|---:|---:|
| 1440 | band_power | -0.055257 | -5.69% | 8 / 4 |
| 1440 | pretrained_cbramod | -0.030869 | -3.17% | 7 / 5 |
| 1440 | random_cbramod | -0.023971 | -2.42% | 8 / 4 |
| 1440 | pretrained_labram | -0.033628 | -3.42% | 9 / 3 |
| 720 | band_power | -0.060303 | -6.11% | 9 / 3 |
| 720 | pretrained_cbramod | -0.025267 | -2.56% | 7 / 5 |
| 720 | random_cbramod | -0.002540 | -0.26% | 9 / 3 |
| 720 | pretrained_labram | -0.018136 | -1.83% | 8 / 4 |

### 4.2 Pretrained-vs-random CBraMod interaction

`[NMSE_random(9) − NMSE_PT(9)] − [NMSE_random(3) − NMSE_PT(3)]`

| Budget | Interaction | Participant consistency | Per-draw interactions | Practical screen |
|---:|---:|---|---|---|
| 1440 | +0.006897 | 6/12 positive | +0.000297, +0.004015, +0.016380 | not met (`|I|<0.01`) |
| 720 | +0.022727 | 7/12 positive | +0.038368, +0.006921, +0.022893 | not met (7<9 consistent) |

Direction: the pretrained CBraMod advantage over random CBraMod is larger at
N=9 than at N=3, but consistency is below the prespecified 9/12 screen.
Only one verified pooled random-CBraMod seed (`random12345`) was available;
no second random seed control was run.

### 4.3 Recording-budget effect at fixed N (B=1440 minus B=720)

All 12 family/N combinations show negative delta (more total frames lowers
NMSE): range **-0.008704 to -0.024196** (-0.88% to -2.49% relative to B=720),
with 7–10 of 12 participants lower at B=1440 across combinations. Full
per-combination values and participant summaries are in `P1_RESULTS.json`.

### 4.4 LaBraM sensitivity

Absolute N=9 vs N=3 effect: -0.033628 at B=1440 (9/12 lower), -0.018136 at
B=720 (8/12 lower). Interaction vs band_power: -0.021628 at B=1440 (8/12
directional consistency) and -0.042167 at B=720 (8/12); neither meets the
9/12 consistency criterion of the pilot screen (stored
`practical_screen_pass=false`).

### 4.5 Error/calibration summaries

Across conditions, primary common NMSE ranges 0.9167–0.9909, raw MSE
0.9354–1.0114, Pearson r 0.1474–0.3003, evaluation-mean R² 0.0096–0.0823,
and prediction variance 0.0142–0.0654 versus target variance ≈1.0
(predictions are heavily shrunk; biases are negative, generally small).
Budget-local NMSE is reported separately in the table and is sometimes lower
than common-variance NMSE because it uses allocated-segment variance.

## 5. Completeness and provenance

- 288/288 configs complete, 288 immutable prediction archives, independent
  replay pass on all 288 (`P1_REPLAY_REPORT.json`).
- No participant/scan identifiers, raw predictions, raw EEG/BOLD arrays,
  private manifests, checkpoints, or credentials are included in this file or
  the public JSON. Participant-level interaction values are included only as
  anonymized sorted summaries/distributions.
