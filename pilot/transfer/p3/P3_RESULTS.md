# P3 Results — Allocation, Sampling and Readout-Complexity Decomposition

Evidence: public-safe `P3_RESULTS.json` (anonymized; complete per-cell,
per-participant sorted, per-fold, per-draw, condition and diagnostic output),
`P3_AUDIT.json`, `P3_READINESS_RECEIPT.json`, `P3_POSTVERIFY.json`, and private
predictions/results under `.work/runs/p3-allocation-mechanism/`. All numbers
below are participant-macro ROI-macro common-reference normalized MSE unless
noted; primary budget **B=1440**, supporting budget **B=720**. P3 executed the
frozen 1,536 labeled configs as **960 unique fit units** (240 per outer fold)
with immutable private archives (1,703.61 MB) in 332.4 s wall on 12 workers;
independent post-verification PASSed all **960/960** units.

## 1. Frozen matrix and primary interaction

`I = [NMSE_BP(9) − NMSE_PT(9)] − [NMSE_BP(3) − NMSE_PT(3)]`.

Historical practical screen (negative `I`, `|I| ≥ 0.01`, ≥9/12 participants
negative) is reported **descriptively only**; no P3 arm replaces the primary
P1/P2 result. All 32 prespecified cells (2 budgets × 2 placements × 2
allocation policies × 4 readout arms) show negative `I` and pass the
descriptive screen:

| Budget | Placement | Allocation | Arm | I | Negative participants (/12) | LOO mean range | Screen (descriptive) |
|---:|---|---|---|---:|---:|---|---|
| 1440 | anchor | random | A_selected_alpha | −0.04431 | 12 | [−0.04778, −0.03863] | pass |
| 1440 | anchor | random | B_fixed_alpha_10 | −0.05730 | 10 | [−0.06453, −0.04858] | pass |
| 1440 | anchor | random | C_selected_complexity | −0.04388 | 10 | [−0.05108, −0.03939] | pass |
| 1440 | anchor | random | C_fixed_complexity | −0.06751 | 11 | [−0.07423, −0.06055] | pass |
| 1440 | anchor | bibd | A_selected_alpha | −0.04386 | 12 | [−0.04710, −0.03912] | pass |
| 1440 | anchor | bibd | B_fixed_alpha_10 | −0.05460 | 10 | [−0.06024, −0.04546] | pass |
| 1440 | anchor | bibd | C_selected_complexity | −0.04398 | 12 | [−0.04734, −0.03748] | pass |
| 1440 | anchor | bibd | C_fixed_complexity | −0.06375 | 12 | [−0.06865, −0.05561] | pass |
| 1440 | fullsup | random | A_selected_alpha | −0.05581 | 11 | [−0.06214, −0.05043] | pass |
| 1440 | fullsup | random | B_fixed_alpha_10 | −0.05406 | 10 | [−0.06045, −0.04757] | pass |
| 1440 | fullsup | random | C_selected_complexity | −0.05134 | 11 | [−0.05604, −0.04637] | pass |
| 1440 | fullsup | random | C_fixed_complexity | −0.06556 | 11 | [−0.07168, −0.05861] | pass |
| 1440 | fullsup | bibd | A_selected_alpha | −0.05535 | 12 | [−0.06021, −0.04885] | pass |
| 1440 | fullsup | bibd | B_fixed_alpha_10 | −0.05136 | 10 | [−0.05660, −0.04420] | pass |
| 1440 | fullsup | bibd | C_selected_complexity | −0.05144 | 12 | [−0.05461, −0.04323] | pass |
| 1440 | fullsup | bibd | C_fixed_complexity | −0.06180 | 12 | [−0.06610, −0.05397] | pass |
| 720 | anchor | random | A_selected_alpha | −0.05411 | 11 | [−0.06000, −0.04926] | pass |
| 720 | anchor | random | B_fixed_alpha_10 | −0.06861 | 11 | [−0.07613, −0.05928] | pass |
| 720 | anchor | random | C_selected_complexity | −0.04389 | 11 | [−0.04803, −0.03819] | pass |
| 720 | anchor | random | C_fixed_complexity | −0.03346 | 9 | [−0.03765, −0.02679] | pass |
| 720 | anchor | bibd | A_selected_alpha | −0.05506 | 11 | [−0.06037, −0.04914] | pass |
| 720 | anchor | bibd | B_fixed_alpha_10 | −0.06454 | 11 | [−0.07106, −0.05556] | pass |
| 720 | anchor | bibd | C_selected_complexity | −0.03921 | 11 | [−0.04399, −0.03447] | pass |
| 720 | anchor | bibd | C_fixed_complexity | −0.03115 | 10 | [−0.03509, −0.02614] | pass |
| 720 | fullsup | random | A_selected_alpha | −0.04722 | 12 | [−0.05032, −0.04244] | pass |
| 720 | fullsup | random | B_fixed_alpha_10 | −0.07283 | 12 | [−0.07872, −0.06356] | pass |
| 720 | fullsup | random | C_selected_complexity | −0.05155 | 12 | [−0.05488, −0.04263] | pass |
| 720 | fullsup | random | C_fixed_complexity | −0.03191 | 9 | [−0.03557, −0.02519] | pass |
| 720 | fullsup | bibd | A_selected_alpha | −0.03816 | 10 | [−0.04405, −0.03209] | pass |
| 720 | fullsup | bibd | B_fixed_alpha_10 | −0.05938 | 12 | [−0.06423, −0.04914] | pass |
| 720 | fullsup | bibd | C_selected_complexity | −0.03805 | 10 | [−0.04264, −0.03367] | pass |
| 720 | fullsup | bibd | C_fixed_complexity | −0.02664 | 10 | [−0.02952, −0.02162] | pass |

All-cell `I` range: **−0.07283 to −0.02664**; negative-participant count range
9–12/12; leave-one-participant-out mean range never changes sign (maximum LOO
mean range across cells 0.01685). Per-fold interactions (128 cell-folds) are
all negative (range −0.10997 to −0.00983); per-draw interactions (384
cell-draws) are negative in 98.96% of cases (range −0.17641 to +0.01623).
Draws and folds reuse overlapping subjects and are not independent replicates.

## 2. Decomposition effects

Per-participant differences of interactions were averaged over the 12 outer-held
participants (anonymized sorted values in JSON).

| Effect | B1440 range across the four arms | B720 range across the four arms |
|---|---|---|
| Temporal placement `I_fullsup − I_anchor` | −0.01150 (A, C-selected) to +0.00324 (B, C-fixed) | −0.00766 to +0.01691 |
| Allocation policy `I_bibd − I_random` | −0.00010 to +0.00376 (magnitude ≤0.0038) | −0.00095 to +0.01350 |
| Placement × allocation on `I` | **0 by structure** at B1440 | +0.00296 to +0.01001 |
| Selected vs fixed alpha `I_A − I_B` | −0.00400 to +0.01299 | +0.00947 to +0.02562 |

Key readings:

- **Allocation policy does not explain the interaction.** Replacing P2-C's 3
  repeated triples with 12 distinct random triples or the pair-balanced BIBD
  changes `I` at B1440 by at most 0.0038 (and only ≤0.0001 for selected-alpha
  and selected-complexity arms) while every cell remains strongly negative.
  At B720 the effect is still modest (≤0.0135) and never reverses sign.
- **Temporal placement modulates magnitude, not direction.** At B1440 the
  placement effect is nonzero only through N=9 (L=160), because at N=3 (L=480)
  anchor and full-support boundaries coincide by construction; at B1440 the
  allocation-policy effect acts only through N=3 and placement only through
  N=9, which is why their interaction is exactly zero at the primary budget.
  Full-support placement makes selected-alpha/selected-complexity `I` more
  negative at B1440 (−0.0115 / −0.0075) but fixed-arm `I` slightly less
  negative (+0.002–0.003). All remain negative.
- **Readout regularization changes magnitude, not sign.** Effective-DF-matched
  selected complexity (arm C) still yields negative interactions in every cell
  (−0.0381 to −0.0516 at B1440; −0.0294 to −0.0429 at B720). Fixed complexity
  `rho=0.01` (arm C-fixed) is often more negative (−0.0618 to −0.0675 at B1440)
  while fixed alpha=10 (arm B) is also more negative than selected alpha at
  B1440. Thus alpha/complexity selection has a real sensitivity (selected-vs-
  fixed-alpha difference up to ~0.021 at B720) but does not account for the
  representation-dependent allocation effect.

## 3. Per-condition NMSE (common reference)

Columns: `N3 BP`, `N3 PT`, `N9 BP`, `N9 PT` (BP = band power, PT = pretrained
pooled CBraMod).

### B=1440 (primary)

| Placement | Policy | Arm | N3 BP | N3 PT | N9 BP | N9 PT |
|---|---|---|---:|---:|---:|---:|
| anchor | random | A | 0.9905 | 0.9731 | 0.9182 | 0.9452 |
| anchor | random | B | 1.0054 | 0.9743 | 0.9182 | 0.9444 |
| anchor | random | C | 0.9927 | 0.9654 | 0.9271 | 0.9437 |
| anchor | random | Cf | 0.9924 | 0.9540 | 0.9195 | 0.9486 |
| anchor | bibd | A | 0.9897 | 0.9728 | 0.9182 | 0.9452 |
| anchor | bibd | B | 0.9998 | 0.9713 | 0.9182 | 0.9444 |
| anchor | bibd | C | 0.9936 | 0.9663 | 0.9271 | 0.9437 |
| anchor | bibd | Cf | 0.9886 | 0.9540 | 0.9195 | 0.9486 |
| fullsup | random | A | 0.9905 | 0.9731 | 0.9223 | 0.9608 |
| fullsup | random | B | 1.0054 | 0.9743 | 0.9209 | 0.9438 |
| fullsup | random | C | 0.9927 | 0.9654 | 0.9232 | 0.9473 |
| fullsup | random | Cf | 0.9924 | 0.9540 | 0.9219 | 0.9491 |
| fullsup | bibd | A | 0.9897 | 0.9728 | 0.9223 | 0.9608 |
| fullsup | bibd | B | 0.9998 | 0.9713 | 0.9209 | 0.9438 |
| fullsup | bibd | C | 0.9936 | 0.9663 | 0.9232 | 0.9473 |
| fullsup | bibd | Cf | 0.9886 | 0.9540 | 0.9219 | 0.9491 |

### B=720 (supporting)

| Placement | Policy | Arm | N3 BP | N3 PT | N9 BP | N9 PT |
|---|---|---|---:|---:|---:|---:|
| anchor | random | A | 0.9964 | 0.9777 | 0.9337 | 0.9692 |
| anchor | random | B | 1.0257 | 0.9953 | 0.9264 | 0.9645 |
| anchor | random | C | 0.9954 | 0.9737 | 0.9361 | 0.9582 |
| anchor | random | Cf | 0.9713 | 0.9667 | 0.9408 | 0.9697 |
| anchor | bibd | A | 0.9955 | 0.9759 | 0.9337 | 0.9692 |
| anchor | bibd | B | 1.0170 | 0.9906 | 0.9264 | 0.9645 |
| anchor | bibd | C | 0.9911 | 0.9741 | 0.9361 | 0.9582 |
| anchor | bibd | Cf | 0.9695 | 0.9673 | 0.9408 | 0.9697 |
| fullsup | random | A | 1.0072 | 0.9809 | 0.9548 | 0.9756 |
| fullsup | random | B | 1.0392 | 0.9937 | 0.9400 | 0.9673 |
| fullsup | random | C | 1.0081 | 0.9736 | 0.9449 | 0.9619 |
| fullsup | random | Cf | 0.9787 | 0.9684 | 0.9488 | 0.9704 |
| fullsup | bibd | A | 1.0034 | 0.9861 | 0.9548 | 0.9756 |
| fullsup | bibd | B | 1.0303 | 0.9982 | 0.9400 | 0.9673 |
| fullsup | bibd | C | 0.9991 | 0.9781 | 0.9449 | 0.9619 |
| fullsup | bibd | Cf | 0.9751 | 0.9700 | 0.9488 | 0.9704 |

## 4. Secondary metrics

Across all 32 cells × 4 conditions (values are participant-macro means):
raw MSE 0.9371–1.0608 (mean 0.9845), Pearson r 0.2218–0.3064 (mean 0.2673),
prediction variance 0.0072–0.0969 (mean 0.0466), bias −0.0736 to −0.0004 (mean
−0.0265), evaluation-mean R² −0.0410 to +0.0806, training-mean R² −0.0404 to
+0.0812, residual variance 0.9174–0.9866, budget-local NMSE 0.8858–1.0314.
Example primary cell B1440/fullsup/bibd/A: N3 BP NMSE 0.9897, raw MSE 1.0102,
r 0.2865, prediction variance 0.0219, bias −0.0157; N3 PT NMSE 0.9728, MSE
0.9929, r 0.2521, variance 0.0201, bias −0.0133; N9 BP NMSE 0.9223, MSE
0.9412, r 0.3059, variance 0.0589, bias −0.0185; N9 PT NMSE 0.9608, MSE
0.9806, r 0.2638, variance 0.0366, bias −0.0252. Full per-cell values are in
`P3_RESULTS.json` under `cells.<cell>.conditions.<N_family>.*` and
`per_draw_primary_common_nmse`.

## 5. Selected alpha, complexity and effective df (960 unique units)

- Arm A selected normalized alpha counts over 960 units: **10: 365, 100: 470,
  1000: 125**; **125 upper-boundary alpha=1000 selections**, no lower-boundary
  selections; inner-fold best agreed with selected alpha on 65.0% of folds.
  Upper-boundary selections are retained as specified, not interpreted as an
  interior optimum.
- Arm C selected complexity fraction counts: **0.001: 54, 0.0025: 80,
  0.005: 96, 0.01: 264, 0.025: 380, 0.05: 86**; lower-boundary 54, upper-
  boundary 86; inner-fold agreement 47.0%.
- Achieved effective df (mean [min,max]): arm A 12.52 [0.45, 42.49] (median
  6.59); arm B fixed alpha=10 27.44 [12.82, 42.49] (median 27.16); arm C-selected
  17.00 [0.72, 72.00] (median 14.40); arm C-fixed rho=0.01 10.08 [7.20, 14.40]
  (median 7.20). Maximum relative error to complexity target: **4.93e-16**.
- Example primary cell B1440/fullsup/bibd/A: selected alpha 10/100/1000 =
  89/84/19; effective df mean 14.33 (median 6.71), fraction mean 0.995%.
  Arm C-fixed target df exactly 14.40 (rho=0.01) for every B1440 unit, mapped
  to alpha normalized 8.99–42.18 across fitting partitions and families.

## 6. Absolute N=9 versus N=3 improvement

`NMSE(N=3) − NMSE(N=9)` per participant and representation (positive means
N=9 improves NMSE):

| Budget | Representation | Across all 16 cell-arm-policy-placement combos |
|---|---|---|
| 1440 | band power | mean +0.07266, range +0.06565 to +0.08718 (all cells positive) |
| 1440 | pretrained CBraMod | mean +0.01854, range +0.00487 to +0.03048 (all cells positive) |
| 720 | band power | mean +0.05951, range +0.02625 to +0.09931 (all cells positive) |
| 720 | pretrained CBraMod | mean +0.01227, range −0.00295 to +0.03085 (four C-fixed cells slightly negative) |

The absolute benefit of allocating to N=9 is positive for both
representations at B1440 and larger for band power in every cell, i.e. the
negative interaction reflects a **relative** difference in how much each
representation gains from participant coverage, not absence of absolute
allocation benefit for pretrained CBraMod.

## 7. Historical anchors (descriptive, not independent replication)

Verified P1/P2 values are preserved in `historical_anchors` of the JSON:
P1 LOPO selected-alpha `I` B1440 −0.02439 / B720 −0.03504; P2-B matched
three-fold selected alpha B1440 −0.03449 (10/12 negative) / B720 −0.03192
(10/12); P2-C full-support sampling B1440 −0.01749 (8/12) / B720 −0.02320
(11/12); P2-B fixed alpha=10 B1440 −0.00767 (6/12) / B720 −0.02104 (9/12).
All P3 cells sit in the same negative range and are compatible with P1/P2,
with P3's distinct-triple/BIBD design and effective-DF arms showing that the
P2-C magnitude/screen failure was tied to its repeated-triple sampling design
rather than disappearance of the effect. P2-C is preserved as a design
limitation (see `P3_P2_SAMPLING_AUDIT.md`), not rescored.
