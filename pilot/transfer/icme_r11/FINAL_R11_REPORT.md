# ICME-R11 Final Report — Allocation Validity and Readout Mechanism Audit

**Stage:** ICME-R11 (retrospective exploratory audit). **Starting HEAD:** `2dc07b088c270f14a543bfa918c0cc53ed22fe08`. **Pre-diagnostic freeze commit:** `42ea1460a30ffb351b6bb4f637d91935c0e8a56f`.
**Dataset/scope:** frozen ds007216 v1.2.0 B360 caches/allocations and frozen R10 predictions (read-only); public NeuroBOLT B360 aggregates only; no new data/downloads/architectures/checkpoints/GPU/fMRI access; no ACM MM access.
**Independent verification:** `PASS` (746/746 checks, 0 failures).

## 1. Frozen scientific classifications

| Criterion | R11 classification |
|---|---|
| ICME_viability | **`VIABLE_METHODOLOGICAL_WARNING_PAPER`** |
| absolute_predictive_validity | **`INCONCLUSIVE`** |
| estimation_variance_vs_prediction | **`ESTIMATION_VARIANCE_DOMINATED_OR_INCONCLUSIVE`** |
| numerical_semantic_correctness | **`PASS`** |
| pretraining_attribution_corrected | **`CONTRADICTORY`** |
| readout_dependent_reversal | **`READOUT_DEPENDENCE_SUPPORTED`** |
| temporal_specificity | **`ESTIMATION_VARIANCE_OR_NONSPECIFIC`** |

## 2. Task 1 — semantic correction and cross-dataset reversal audit

Corrected NMSE gain semantics (`NMSE` lower is better): `G_r = NMSE_r(N3) − NMSE_r(N9)`, so **G > 0 means N9 improves**; `I_r(ref) = G_r − G_ref`, so **I > 0 means representation r has greater N9/diversity gain than ref**; `J_G = G_pretrained − mean_seed G_random`, so **J_G > 0 means pretrained has greater N9/diversity gain than matched random**. R10 frozen artifacts remain byte-unchanged; the additive interpretation correction is in `R11_R10_INTERPRETATION_CORRECTION.md`.

| Dataset/readout | Arm A F1−C1 | Arm H F1−C1 | Arm C F1−C1 |
|---|---|---|---|
| Historical NeuroBOLT (public aggregate) | -0.011639 | -0.011423 | -0.003929 |
| R10 ds007216 | 0.004487 | 0.004284 | -0.003916 |

Paired participant-level Arm A minus C F1-vs-C1 interaction difference (n=13): mean **0.008403**, 95% t CI **[0.005530, 0.011275]**, p=`3.54196e-05`, exact sign-flip p=`0.000244141`, positive **13/13**.
Cross-dataset comparison is descriptive only: B360/N3–N9/common-reference/readout/draw contracts match, but cohorts, training design, ES residualization and target scale differ; no formal between-dataset test and no new NeuroBOLT access.

## 3. Task 2 — fixed effective-df readout sweep

All 5 rho values × 14 representations × 360 B360 allocations were run. Reported contrasts below are participant-level means (n=13); negative I_F1vsC1 means F1 has smaller N9/diversity gain than C1 under that readout.

| rho | C1 G | F1 G | F1−C1 I (common-ref) [95% CI] | p (t) | F1−C1 I energy | F1−C1 I alignment | J F1 vs R1 | J F2 vs R2 |
|---|---|---|---|---|---|---|---|---|
| 0.005 | -0.00031 | -0.00176 | -0.00145 [-0.00287, -0.00003] | 0.0459 | -0.00237 | 0.00092 | -0.00027 | -0.00019 |
| 0.01 | 0.00177 | -0.00215 | -0.00392 [-0.00667, -0.00116] | 0.00917 | -0.00570 | 0.00179 | -0.00076 | -0.00045 |
| 0.02 | 0.00837 | -0.00328 | -0.01165 [-0.01746, -0.00583] | 0.000921 | -0.01427 | 0.00262 | -0.00213 | -0.00115 |
| 0.05 | 0.03406 | -0.00667 | -0.04072 [-0.05969, -0.02176] | 0.000534 | -0.04239 | 0.00166 | -0.00676 | -0.00369 |
| 0.1 | 0.08331 | -0.00983 | -0.09314 [-0.15358, -0.03270] | 0.0057 | -0.09442 | 0.00129 | -0.01193 | -0.00654 |

Absolute NMSE (common reference), Arm A adaptive vs fixed rho=.01 (95% t CI):

| Readout | C1 N3 | C1 N9 | F1 N3 | F1 N9 |
|---|---|---|---|---|
| ArmA_R10 | 0.97507 [0.53005, 1.42008] | 0.97737 [0.53134, 1.42339] | 0.98047 [0.53519, 1.42576] | 0.97829 [0.53246, 1.42412] |
| fixed_rho0.01 | 0.97673 [0.53406, 1.41939] | 0.97496 [0.53065, 1.41926] | 0.97515 [0.53005, 1.42024] | 0.97730 [0.53201, 1.42258] |

Null predictors (participant mean common-reference NMSE): zero `0.97336`, training-mean `0.97340`.
Fixed-df diagnostics at rho=.01: achieved df fraction ~0.01000 (C1), target df fraction 0.01000; all target-df bisections converged; exact G/I decomposition closure max residual `8.4e-16`.

![Readout sweep](R11_FIG_readout_sweep.png)

![Absolute NMSE](R11_FIG_absolute_nmse.png)

## 4. Task 3 — decomposition and temporal/synthetic controls

Exact error decomposition `MSE(y,p) − MSE(y,0) = E[p²] − 2E[yp]` gives `delta_NMSE = energy_NMSE + alignment_NMSE`; closure maxima: scan `6.22e-15`, controls `1.18e-15`, sweep `1e-15`.

Observed primary Arm A F1−C1 interaction: **0.004487**. Synthetic-null 10-draw means: mean -0.000380, SD 0.001098, 2.5–97.5 percentile [-0.002070, 0.001326]; outside 95% interval = `True`; add-one empirical p=`0.0909` (resolution floor 0.0909); raw tail frequency p=`0.0000`.

| Control | Condition/statistic | Primary F1−C1 mean [95% CI] |
|---|---|---|
| Eval-only shift Arm A | K=0 | 0.00449 [0.00282, 0.00616] |
| Eval-only shift Arm A | K=10 | 0.00419 [0.00258, 0.00579] |
| Eval-only shift Arm A | K=20 | 0.00473 [0.00325, 0.00620] |
| Eval-only shift Arm A | K=30 | 0.00528 [0.00332, 0.00723] |
| Eval-only shift Arm A | K=40 | 0.00524 [0.00332, 0.00715] |
| Eval-only shift Arm A | K=50 | 0.00434 [0.00271, 0.00598] |
| Eval-only shift Arm A | K=60 | 0.00545 [0.00325, 0.00765] |
| Train+eval refit Arm A | K=0 | 0.00449 [0.00282, 0.00616] |
| Train+eval refit Arm A | K=15 | -0.00210 [-0.00348, -0.00071] |
| Train+eval refit Arm A | K=30 | -0.00209 [-0.00422, 0.00003] |
| Train+eval refit Arm A | K=45 | 0.00222 [0.00138, 0.00307] |
| Train+eval refit Arm A | K=60 | -0.00386 [-0.00575, -0.00196] |
| Participant-specific offsets | 5 draw means | -0.00070, -0.00158, 0.00050, -0.00014, 0.00004 |

Control attenuation/no-reproduction: `A control family is counted as not reproducing the aligned association when no shifted condition (excluding anchor K=0) has the observed sign with a 95% t CI excluding zero AND mean |shifted mean|/|observed mean| < 1.0. Protocol-literal add-one p<=0.05 is reported separately; with 10 null draws its floor is 1/11.`

Synthetic-null surrogate preservation (10 draws × 23 participants): max mean abs change `1.46e-11`, max covariance relative Frobenius `5.82e-16`, max circular autocorr abs change `4.44e-16`, disclosed max linear-edge autocorr change `0.16`.

Known-signal positive controls (frozen engine uses signal RMS = 2× noise RMS; see `R11_TECHNICAL_NOTES.md`):

- C1_planted: target readout `C1`; mean NMSE<1 in 14/18 target cells; mean r>0 in 18/18 target cells; all reporting cells: NMSE<1 47/108, r>0 108/108.
- F1_planted: target readout `F1`; mean NMSE<1 in 18/18 target cells; mean r>0 in 18/18 target cells; all reporting cells: NMSE<1 68/108, r>0 108/108.

Readout-difference decomposition (F1 vs C1, Arm A and fixed rho=.01):

| Definition | common-ref mean [CI] | energy mean [CI] | alignment mean [CI] |
|---|---|---|---|
| Arm A I | 0.00449 [0.00282, 0.00616] | 0.00463 [0.00276, 0.00651] | -0.00015 [-0.00116, 0.00087] |
| fixed rho=.01 I | -0.00392 [-0.00667, -0.00116] | -0.00570 [-0.00798, -0.00342] | 0.00179 [0.00004, 0.00353] |
| Arm A minus C | 0.00840 [0.00553, 0.01128] | 0.01034 [0.00733, 0.01335] | -0.00193 [-0.00425, 0.00039] |

![Temporal controls](R11_FIG_temporal_controls.png)

![Decomposition](R11_FIG_decomposition.png)

## 5. Task 4 — independent verification and resources

Independent verifier status **PASS** (746/746 checks); readout replay 90 cases max metric diff `0`, max prediction diff `0`; control replay 23 cases max metric diff `0`. Frozen R11 hashes and R10 frozen files unchanged; public-safety/path/ID scan passed.

Resources: private R11 storage `8.449 GB` (<15 GB); conservative CPU core-hours `22.782` (<100); max recorded single-process RSS `0.18 GB` (<48); max workers `8` (≤8); GPU hours `0.0`; new payload 0 B; no downloads.

## 6. Scientific decision, caveats and stop

- Readout dependence: paired A−C = 0.008403 (95% CI [0.005530, 0.011275]); rho sweep preserves the negative fixed-df Arm C contrast (all rho means negative; rho=.01 matches R10 Arm C max abs `8.88e-16`).
- Absolute predictive validity: all eight Arm A/fixed-rho=.01 × C1/F1 × N3/N9 cells have point NMSE<1 (~0.975–0.980), but every 95% CI upper bound exceeds 1 and paired differences versus both zero and training-mean null predictors are positive (models worse than null; several CIs exclude zero in the unfavorable direction). Full cells are in `R11_SCIENTIFIC_DECISION.json`.
- Temporal specificity: synthetic-null outside-95=True, literal add-one p=0.0909 (10-draw floor 0.0909), raw tail p=0.0000; however eval-only cyclic shifts preserve/strengthen the same positive significant Arm A F1−C1 association at every offset K=10..60 (means 0.00419–0.00545; all CIs exclude 0), train+eval refit shifts are mixed, and participant-specific offset draws are near zero. The predeclared temporal-specificity criterion is therefore `ESTIMATION_VARIANCE_OR_NONSPECIFIC`; the observed association is not cleanly temporal-input specific.
- Readout-difference decomposition: Arm A interaction is energy-dominated (+0.00463, CI excludes 0) with near-zero alignment (−0.00015, CI includes 0); Arm A−C difference energy component is +0.01034 (CI [0.00733,0.01335]) and alignment component is −0.00193 (CI includes 0). Literal alignment/estimation classification is `ESTIMATION_VARIANCE_DOMINATED_OR_INCONCLUSIVE`.
- Pretraining attribution (corrected J_G semantics, primary Arm A): F1 vs R1 J_G = 0.003990 (95% CI [0.002692, 0.005289], Holm p=4.408e-05, label `SUPPORTED_POSITIVE`); F2 vs R2 J_G = -0.003411 (95% CI [-0.005367, -0.001454], Holm p=0.002541, label `CONTRADICTORY_OPPOSITE_DIRECTION`); overall `CONTRADICTORY`.
- Protocol/config caveats: known-signal control executed frozen engine/config 2× signal RMS scaling (protocol prose said equal RMS); Task 1 used standalone default-dtype bootstrap (main analyses int16); both are disclosed in `R11_TECHNICAL_NOTES.md` and do not change labels.
- Disclosed limitations: retrospective/exploratory conditional on frozen R10 caches/allocations; 10-draw synthetic-null add-one resolution floor; protocol-config known-signal scaling wording discrepancy (2× executed); no new data/participant access; no R12/manuscript drafting.

**Final ICME-R11 viability label:** `VIABLE_METHODOLOGICAL_WARNING_PAPER`.

**STOP after ICME-R11.** No R12, manuscript drafting or outcome-driven optimization is authorized by this stage.
