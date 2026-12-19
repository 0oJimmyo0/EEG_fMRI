# P4-B0 — B360 Discovery-Cohort Budget-Transport Bridge Results

Status: **complete and independently verified**; same-cohort discovery control
using only existing verified NeuroBOLT training-role caches. It is **not** an
external result, not a new exploratory sweep and not a replacement for P3.
Frozen external NATVIEW protocol/endpoint/criterion were not changed after
seeing this result.

## 1. Frozen design and verification

- Budget `B=360`; N=3 120 frames (252 s), N=9 40 frames (84 s); centered
  120-frame support frames 223–342 inclusive inside the historical 501-frame
  support (33–533); existing four outer folds (seed 42), P3 BIBD mapping and
  common quantiles, full-support placement within the 120-frame support;
  band power and pretrained pooled CBraMod only; arms A selected alpha and
  C-fixed `rho=0.01`; common reference from all scans of the nine outer-fit
  participants on the 120-frame support (evaluation metric only).
- **192/192 expected fit units**, all unique (no exact duplicate configs);
  192 private prediction archives (41.1 MB), 192 private result JSONs.
- Readiness PASS: 8/8 synthetic tests (including common-reference variance
  invariance of predictions/selected alpha), 7 compiled modules, 96 allocation
  configurations/192 labels, 0 budget/role/held-overlap/support violations,
  432 temporal-nesting checks, 192 inner-budget checks, independent
  Ridge/effective-DF parity (DF diff 0, Ridge diff 1.73e-16, target rel err
  2.96e-16), synthetic profile 0.256 s / 499 MB.
- Execution: 192 units run (0 resumed), 13.6 s wall, measured unit CPU
  52.7 core-seconds (0.0146 CPU core-hours); parent+worker estimate well
  within 24 core-hour cap.
- Independent post-verification: **PASS 192/192**; 192/192 alpha matches;
  max abs prediction diff `2.10e-7`, rel `5.80e-8`, metric diff `0.0`, curve
  diff `0.0`, DF diff `0.0`, target rel err `3.70e-16`, alpha-map diff `0.0`;
  execution receipt matches current readiness receipt.

## 2. Primary and robustness interactions

`I_bridge = [NMSE_BP(9)-NMSE_PT(9)] - [NMSE_BP(3)-NMSE_PT(3)]`, averaged over
12 held participants (scans within participant averaged, then participants
equally; per participant averaged over 12 draws).

| Arm | I_bridge | Negative participants | LOO mean range | Per-fold range | Per-draw range | Descriptive screen |
|---|---:|---:|---|---|---|---|
| A_selected_alpha | **−0.03875** | **10/12** | [−0.0441, −0.0290] | −0.0434 to −0.0298 (all negative) | −0.0810 to −0.0006 | pass (descriptive only) |
| C_fixed_complexity | **−0.00516** | 8/12 | [−0.0077, −0.0035] | +0.0033 to −0.0186 (3/4 negative) | −0.0234 to +0.0102 | fail magnitude/consistency |

Arm A participant-level sorted interaction values:
`[-0.1461, -0.1194, -0.0848, -0.0734, -0.0394, -0.0144, -0.0130, -0.0060,
-0.0030, -0.0011, +0.0158, +0.0200]`. Exact per-participant values and
intervals are in `P4B_BRIDGE_RESULTS.json` (anonymized) and private aggregate.

## 3. Condition metrics (participant-macro means)

| Arm | Condition | NMSE | Raw MSE | Pearson r | Pred. var. | Bias |
|---|---|---|---:|---:|---:|---:|
| A | N3 BP | 1.00660 | 1.0942 | 0.2697 | 0.0220 | −0.0040 |
| A | N3 PT | 0.99835 | 1.0852 | 0.2361 | 0.0215 | −0.0113 |
| A | N9 BP | 0.95490 | 1.0373 | 0.2934 | 0.0581 | +0.0123 |
| A | N9 PT | 0.98540 | 1.0709 | 0.2558 | 0.0206 | +0.0011 |
| C-fixed | N3 BP | 0.98401 | 1.0694 | 0.2744 | 0.0162 | +0.0143 |
| C-fixed | N3 PT | 1.00042 | 1.0876 | 0.2372 | 0.0040 | −0.0014 |
| C-fixed | N9 BP | 0.97822 | 1.0632 | 0.2925 | 0.0084 | +0.0090 |
| C-fixed | N9 PT | 0.99979 | 1.0869 | 0.2544 | 0.0031 | +0.0072 |

Absolute N=9 benefit (`NMSE(N3)-NMSE(N9)`, positive means N9 better):
- Arm A BP mean **+0.05170** (10 positive/2 negative; range −0.0246 to
  +0.1581); PT mean **+0.01295** (9/3; range −0.0171 to +0.0407).
- Arm C-fixed BP mean +0.00579 (8/4; range −0.0206 to +0.0239); PT mean
  +0.00063 (7/5; range −0.0176 to +0.0158).

Representation ranking (mean condition NMSE): arm A BP is worse than PT at
N3 (1.00660 vs 0.99835) but better at N9 (0.95490 vs 0.98540) — **mean
ranking reversal**; individual-participant reversal count 3/12. Arm C-fixed
BP is better at both N3 and N9 (no mean reversal; participant reversal 1/12).

## 4. Diagnostics and interpretation

- Arm A selected normalized alpha counts over 192 units: **10: 49, 100: 107,
  1000: 36**; 36 upper-boundary selections; no lower-boundary; inner-fold
  best agreement 67.5%; best-second gap mean 0.0223 (median 0.0181).
- Achieved effective df: arm A mean 8.54 (median 6.47, range 0.45–38.45);
  C-fixed exactly 3.60 (target rel error 3.70e-16).
- Historical P3 anchors are same cohort and not independent: P3 B1440
  selected-alpha cells ranged −0.0266 to −0.0728; C-fixed B1440 −0.0618 to
  −0.0675. Bridge B360 arm A remains strongly negative (−0.03875), while
  C-fixed at B360 is near zero magnitude (−0.00516, screen fail). This shows
  the discovery-cohort effect is sensitive to budget/readout complexity at the
  shorter 120-frame support (effective df for C-fixed is 3.6 vs 14.4 at
  B1440), and does not prove absence of a C-fixed external effect.
- **No protocol change:** the NATVIEW external primary remains arm A (selected
  alpha) with C-fixed as prespecified robustness control, `B_ext=360`,
  `|I_ext|≥0.01` + 75% + conditional bootstrap CI criterion. No same-cohort
  follow-up sweep was added. Bridge interpretation is descriptive
  budget-transport only; folds/draws/participants are reused, not independent.
