# ICME-R10 Final Report — Prospective External Scientific Replication on ds007216

**Stage:** ICME-R10. **Stage starting HEAD:** `12559abefedff85a364c05bf10e3a18ac554478b`; **resume post-freeze checkpoint HEAD:** `168fb8edad33afd6e9383396147d912bba546a4d`; **pre-outcome freeze commit:** `168fb8edad33afd6e9383396147d912bba546a4d`.
**Dataset:** ds007216 v1.2.0 CC0. **Independent verification:** `PASS` (100/100 checks, 0 failures).
**Framing:** prospective cross-condition external extension using fragmented/quasi-rest ExperienceSampling recordings, not uninterrupted resting-state replication. B360 primary only; N3/N6/N9=120/60/40 frames; 10 leave-one-core-out training universes; 12 AG(2,3) draws; 13 untouched evaluation participants; evaluation participant is independent unit n=13.

## 1. Absolute performance (Arm A B360; participant mean, 95% t CI)

| Representation | N3 NMSE [CI] | N6 NMSE [CI] | N9 NMSE [CI] | N3 r | N6 r | N9 r | N3 R² | N6 R² | N9 R² |
|---|---|---|---|---|---|---|---|---|---|---|
| C1 | 0.9751 [0.5301, 1.4201] | 0.9751 [0.5288, 1.4214] | 0.9774 [0.5313, 1.4234] | 0.0639 | 0.0586 | 0.0539 | -0.0114 | -0.0093 | -0.0145 |
| C2 | 0.9751 [0.5299, 1.4204] | 0.9764 [0.5302, 1.4226] | 0.9782 [0.5323, 1.4242] | 0.0580 | 0.0488 | 0.0436 | -0.0112 | -0.0117 | -0.0162 |
| F1 | 0.9805 [0.5352, 1.4258] | 0.9792 [0.5329, 1.4254] | 0.9783 [0.5325, 1.4241] | 0.0188 | 0.0129 | 0.0111 | -0.0228 | -0.0176 | -0.0165 |
| F2 | 0.9762 [0.5310, 1.4213] | 0.9782 [0.5320, 1.4243] | 0.9810 [0.5356, 1.4264] | 0.0259 | 0.0103 | 0.0158 | -0.0131 | -0.0150 | -0.0218 |
| R1 | 0.9762 [0.5305, 1.4219] | 0.9762 [0.5298, 1.4225] | 0.9780 [0.5320, 1.4240] | 0.0199 | 0.0214 | 0.0219 | -0.0120 | -0.0108 | -0.0153 |
| R2 | 0.9752 [0.5301, 1.4203] | 0.9749 [0.5286, 1.4211] | 0.9766 [0.5309, 1.4223] | 0.0481 | 0.0474 | 0.0490 | -0.0116 | -0.0085 | -0.0131 |

Null predictors (common-reference NMSE): zero mean `0.9734` (mean r `0.0000`, R² `-0.0037`); training-mean predictor NMSE `0.9734` (mean R² `-0.0051`).
Absolute predictive validity classification: **INCONCLUSIVE** (mean NMSE below 1 for C1/F1 N3/N9, but 95% CIs include >1 and models do not beat null predictors with CI exclusion).

## 2. Allocation gains G and interactions I with participant-level uncertainty

For NMSE (lower is better), `G_r = NMSE(N3)-NMSE(N9)` and `I_r = G_r - G_C1` (Arm A, B360). Negative G means N9 better than N3; negative I means a larger N9/participant-diversity gain than C1.

| Representation | G mean [95% CI] | I vs C1 mean [95% CI] | p (t) | I vs C2 mean [95% CI] |
|---|---|---|---|---|
| C1 | -0.00230 [-0.00418, -0.00042] | 0.00000 [0.00000, 0.00000] | 1.00000 | 0.00080 [0.00000, 0.00159] |
| C2 | -0.00310 [-0.00489, -0.00131] | -0.00080 [-0.00159, -0.00000] | 0.04972 | 0.00000 [0.00000, 0.00000] |
| F1 | 0.00219 [0.00073, 0.00364] | 0.00449 [0.00282, 0.00616] | 0.00008 | 0.00528 [0.00331, 0.00726] |
| F2 | -0.00485 [-0.00702, -0.00267] | -0.00254 [-0.00470, -0.00039] | 0.02426 | -0.00175 [-0.00382, 0.00032] |
| R1 | -0.00180 [-0.00272, -0.00089] | 0.00050 [-0.00124, 0.00223] | 0.54547 | 0.00129 [-0.00056, 0.00315] |
| R2 | -0.00144 [-0.00258, -0.00029] | 0.00087 [-0.00039, 0.00212] | 0.15806 | 0.00166 [0.00009, 0.00323] |

Primary prespecified interaction F1 vs C1: mean **0.004487**, 95% t CI **[0.002819, 0.006155]**, two-sided paired-t p=0.000077, exact sign-flip p=0.000244, positive participants **13/13**, LOO sign reversals 0.
**Representation-dependent allocation replication classification: `CONTRADICTORY_OPPOSITE_DIRECTION`** (opposite direction to historical negative; all 13 participants positive).

### Key secondary contrasts (Arm A, B360, N3−N9, common-reference NMSE)

| Contrast | Mean [95% CI] | p (t) | Sign-flip p | Neg/Pos | Holm p (6) |
|---|---|---|---|---|---|
| C2_vs_C1 | -0.000797 [-0.001592, -0.000001] | 0.049719 | 0.051270 | 10/3 | 0.099438 |
| F2_vs_C1 | -0.002545 [-0.004697, -0.000393] | 0.024256 | 0.012695 | 10/3 | 0.072767 |
| F1_vs_C2 | 0.005284 [0.003310, 0.007257] | 0.000080 | 0.000244 | 0/13 | 0.000402 |
| F2_vs_C2 | -0.001748 [-0.003821, 0.000324] | 0.090952 | 0.079590 | 9/4 | 0.099438 |
| J_F1_G_pretrained_minus_random | 0.003990 [0.002692, 0.005289] | 0.000022 | 0.000244 | 0/13 | 0.000132 |
| J_F2_G_pretrained_minus_random | -0.003411 [-0.005367, -0.001454] | 0.002541 | 0.000488 | 12/1 | 0.010165 |

### N6 sensitivity (Arm A, means)

| Contrast | C1 G/I vs C1 | C2 G/I | F1 G/I | F2 G/I | R1 G/I | R2 G/I |
|---|---|---|---|---|---|---|
| N3-N6 | G -0.00001 | G -0.00126 / I -0.00125 | G 0.00129 / I 0.00130 | G -0.00199 / I -0.00198 | G 0.00005 / I 0.00006 | G 0.00032 / I 0.00033 |
| N6-N9 | G -0.00229 | G -0.00184 / I 0.00045 | G 0.00090 / I 0.00319 | G -0.00286 / I -0.00057 | G -0.00186 / I 0.00043 | G -0.00175 / I 0.00054 |

## 3. Reference sensitivity and matched-random attribution

**C1/C2 reference sensitivity:** F1 interaction is positive with both references (`I_C1=0.00449`, CI [0.00282, 0.00616]; `I_C2=0.00528`, CI [0.00331, 0.00726]). C2-vs-C1 is negative small (`-0.000797`) and F2-vs-C1 negative (`-0.002545`), both weakened under Holm. Frozen C1-baseline classification label: **REFERENCE_INCONCLUSIVE** (both comparisons positive significant; rule only defines REFERENCE_ROBUST_NEGATIVE, so reference-independent opposite direction is reported explicitly).

| Matched contrast | J_G mean [95% CI] | p/Holm | Seed-LOO sign stable | J_I vs C1 mean [95% CI] | Per-seed J means |
|---|---|---|---|---|---|
| F1 vs R1 | 0.003990 [0.002692, 0.005289] | 0.000022 / 0.000132 | True | 0.003990 [0.002692, 0.005289] | 0.00467, 0.00350, 0.00372, 0.00360, 0.00445 |
| F2 vs R2 | -0.003411 [-0.005367, -0.001454] | 0.002541 / 0.010165 | True | -0.003411 [-0.005367, -0.001454] | -0.00273, -0.00457, -0.00299, -0.00417, -0.00259 |

Pretraining attribution classifications: F1 primary **CONTRADICTORY_OPPOSITE_DIRECTION**; F2 secondary **SUPPORTED_PRETRAINING_SPECIFIC_ALLOCATION_GAIN**; overall follows F1 **CONTRADICTORY_OPPOSITE_DIRECTION**. No overall pretraining-specific benefit is claimed from F2 alone.

## 4. Temporal-shift and nuisance/task controls

Cyclic within-support shifts preserve 120-frame support/counts/allocations and participant isolation; all 14 reps × 23 participants changed. Empirical null results (Arm A, common-reference NMSE):

| Shift | Primary I(F1 vs C1) mean [95% CI] | p (t) | J_F1 G mean | J_F2 G mean |
|---|---|---|---|---|
| 30 frames | -0.002095 [-0.004218, 0.000028] | 0.052630 | -0.000188 | 0.001172 |
| 60 frames | -0.003856 [-0.005755, -0.001958] | 0.000827 | 0.000727 | -0.000139 |

Shift30 CI includes zero; shift60 remains negative significant, so the temporal-shift null did not produce a clean zero interaction. This is disclosed as a specificity limitation; no timing/hyperparameter/representation was selected or altered post-outcome.

Nuisance-only OLS using frozen 33-column run design: cross-universe residualized-target NMSE **1.3744** (R² -0.6176); raw-target NMSE 4.8348; in-sample raw nuisance R² 0.5681 and residual-target nuisance R² 0.00 (orthogonality check confirms residualization). ES period composition (mean fractions): evaluation probe 0.530, response 0.479, transition 0.033, fixation-only 0.455; training-core support similar (0.527 probe, 0.458 fixation-only).

## 5. Cross-dataset B360 comparison (matched contracts, kept separate)

| Contrast | Historical NeuroBOLT B360 Arm A (n=12) | R10 ds007216 B360 Arm A (n=13) |
|---|---|---|
| I_C2 vs C1 | -0.009816 [-0.019168, -0.001406] | -0.000797 [-0.001592, -0.000001] |
| I_F1 vs C1 | -0.011639 [-0.018703, -0.004903] | 0.004487 [0.002819, 0.006155] |
| I_F2 vs C1 | -0.014162 [-0.022466, -0.007196] | -0.002545 [-0.004697, -0.000393] |

Absolute NMSE (historical vs R10): C1 N3 1.0004 vs 0.9751; C1 N9 0.9866 vs 0.9774; F1 N3 0.9934 vs 0.9805. Descriptive only; no between-dataset significance test; no new NeuroBOLT access.

## 6. Participant heterogeneity, calibration and stability

Primary F1-vs-C1 participant values: median 0.004925, range [0.000067, 0.008220], negative/positive 0/13; bootstrap 95% CI [0.003020, 0.005890]; evaluation leave-one-participant-out mean range [0.004176, 0.004855], reversals 0.

| Contrast | Training-universe mean range | Leave-one-universe-out range | Max LOO change |
|---|---|---|---|
| C2_vs_C1 | [-0.004623, 0.002253] | [-0.001136, -0.000372] | 0.000425 |
| F1_vs_C1 | [-0.004014, 0.020852] | [0.002668, 0.005431] | 0.001818 |
| F1_vs_C2 | [-0.003163, 0.025067] | [0.003085, 0.006222] | 0.002198 |
| F2_vs_C1 | [-0.016297, 0.005626] | [-0.003453, -0.001017] | 0.001528 |
| F2_vs_C2 | [-0.017518, 0.009841] | [-0.003036, 0.000004] | 0.001752 |
| J_F1 | [-0.002898, 0.018588] | [0.002368, 0.004756] | 0.001622 |
| J_F2 | [-0.018364, 0.001570] | [-0.003964, -0.001749] | 0.001662 |

Inference is conditional on the frozen 10-participant training core and 10 overlapping universes/12 draws; it does not quantify uncertainty across alternative training populations. Calibration/decomposition: primary F1-vs-C1 NMSE interaction components bias² `0.00109`, scale `0.00068`, correlation/scale-covariance term `0.00272`; condition-level prediction variance/target variance and shrinkage slope are in `R10_DECOMPOSITION_CALIBRATION.csv`.

## 7. Independent verification receipt, numerical addendum and resources

- `ICME_R10_INDEPENDENT_VERIFICATION_RECEIPT.json`: **PASS** — **100/100 checks, 0 failures**. Independent feature reconstruction max diff: conventional C1/C2 exact 0.0 (training-core and evaluation representatives); neural F1/F2/all 10 random seeds exact 0.0 on sealed evaluation representative. Readout/prediction replay: 42 cases (14 reps × N3/N6/N9 × Arms A/H/C), max prediction diff `2.980e-08`; max selected-alpha diff `0.000e+00`.
- Numerical closure addendum `R10_NUMERICAL_CLOSURE_ADDENDUM_V1.md`: max absolute closure `0.000137329` and max relative closure `2.502e-15`; original 1e-8 absolute check not applicable at raw-BOLD target variance ~8e9; scale-aware rule PASS; no metric/estimate change.
- Resources (verifier receipt): additional payload **0 B** (R9B caches reused read-only); incremental R10 private storage **10,365,665,229 B** (10.366 GB <30 GB); logged resource-event GPU **0.0513 GPU-h**, plus all smoke/debug/verification GPU jobs conservative total <0.30 GPU-h (<12); CPU conservative **2.720 CPU-h** (<150); max recorded RSS **2.18 GB** (<64); max workers **8** (≤8); failed/debug attempts preserved **5** (private `attempts/`, no methodology change); 0 new installs/downloads/checkpoints.

## 8. Scientific classifications and remaining reviewer risks

1. **Implementation correctness:** `PASS_INDEPENDENTLY_VERIFIED`.
2. **Absolute predictive validity:** `INCONCLUSIVE`.
3. **Representation-dependent allocation replication:** `CONTRADICTORY_OPPOSITE_DIRECTION` (primary F1 vs C1 positive significant, opposite historical negative; 0/13 negative).
4. **C1 baseline dependence:** `REFERENCE_INCONCLUSIVE` under the frozen rule; both C1 and C2 references give positive significant F1 interactions (explicit opposite-direction robustness).
5. **Pretraining-specific attribution:** F1 primary `CONTRADICTORY_OPPOSITE_DIRECTION`; F2 secondary `SUPPORTED_PRETRAINING_SPECIFIC_ALLOCATION_GAIN`; overall follows primary F1 `CONTRADICTORY_OPPOSITE_DIRECTION`. No F1 pretraining-specific benefit; F2 secondary signal does not override primary.
6. **Cross-condition generalization:** limited to fragmented/quasi-rest ExperienceSampling external extension; not uninterrupted resting-state replication; no SDC/slice-timing; conditional on frozen training core/draws; n=13.

**Key reviewer risks:** (i) shift60 temporal-shift null is negative significant, weakening clean-null specificity; (ii) absolute performance is INCONCLUSIVE and does not beat null predictors; (iii) F1 primary interaction is contradictory to the historical direction; (iv) frozen C1-baseline label `REFERENCE_INCONCLUSIVE` reflects a predeclared negative-only reference-robust label, not C1 dependence; (v) F2 secondary matched-random gain is supported only as secondary; (vi) closure tolerance scale clarification retained openly.

- **Versioned repair 005 (bootstrap indexing):** A post-observation audit found the percentile bootstrap used integer-index dot values instead of participant resampling (`x[boot_idx].mean`); point estimates, paired-t CIs/p, exact sign-flip, Holm and all classifications were unaffected. Original frozen `r10_stats.py`/`r10_analyze.py` remain byte-identical; corrected `r10_stats_v2.py`/`r10_analyze_v2.py` reran the affected bootstrap intervals; old outputs and public commit `556e0c9…` preserved. See `R10_REPAIR_RECORD.md`.

**STOP after ICME-R10.** No R11, exploratory analyses, additional datasets, manuscripts or post-outcome methodology changes.
