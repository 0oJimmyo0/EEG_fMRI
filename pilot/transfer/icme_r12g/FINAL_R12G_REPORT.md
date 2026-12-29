# ICME-R12G Final Report — Final Statistical Calibration and Covariance-Aware Diagnostic Qualification

**Stage:** ICME-R12G. **Starting verified HEAD:** `9f5045be1da3481dc4f3bee420976c4720f21239` on `codex/t0-transfer` (PR #3). 
**Execution status:** complete; **STOP after ICME-R12G**. No R13 execution, manuscript, new mitigation search, participant data, R11G access/worktree, new checkpoints or dataset-branch modification.

**Preservation:** all prior R12/R12F classifications and frozen artifacts are preserved: failed NEC control (`NOT_SUPPORTED`), failed i.i.d. retrospective proxy (`RETRO_DIAGNOSTIC_NOT_SUPPORTED`), `SURROGATE_NULL_MISCALIBRATED`, `SHARED_MANIFEST_SENSITIVE`, and exploratory retrospective Arm A-only exceedance. The original R12F surrogate decision is preserved and clarified, not rewritten.

## 1. Task 1 — Independent statistical audit

`R12G_TASK1_STATISTICAL_AUDIT.md` and `R12G_TASK1_AUDIT.json` audit R12F surrogates against 19 primary literature sources (conditional inference, parametric bootstrap, surrogate time series, quadratic forms, clustered observations) and reconstruct the variance-ratio criterion from the public R12F calibration CSV/JSON alone.

| Component | E_X[Var(I|X)] | Var_X[E(I|X)] | Var(I_test) | between share | frozen ratio | pooled-mixture ratio | conditional/residual ratio | coverage / rejection |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| energy | 1.893e-07 | 1.927e-06 | 2.644e-06 | 0.911 | 0.0716 | 0.7993 | 0.6696 | 0.908 / 0.080 |
| alignment | 4.393e-07 | 2.272e-09 | 4.890e-07 | 0.005 | 0.8983 | 0.8984 | 0.8960 | 0.934 / 0.056 |
| total NMSE | 6.259e-07 | 1.921e-06 | 3.086e-06 | 0.755 | 0.2028 | 0.8238 | 0.8299 | 0.936 / 0.055 |

**Audit finding:** the frozen variance ratio compared `E_X[Var(I|X)]` (mean conditional surrogate variance) with pooled `Var(I_test)`, which includes large `Var_X[E(I|X)]` (91.1% of surrogate-mixture variance for energy, 75.5% for total, 0.5% for alignment). This is an estimand mismatch. However, residual test variance around design-specific surrogate means also exceeds mean conditional variance (conditional/residual ratio 0.670 energy, 0.830 total, 0.896 alignment), showing genuine residual surrogate variance under-dispersion as well. The R12F failure therefore reflects **both** criterion mismatch and residual under-dispersion; `SURROGATE_NULL_MISCALIBRATED` is preserved.

The audit also documents exact distinction of fixed-V versus estimated/random common-reference denominators (ratio of quadratic forms; fixed-V formulas not exact under random V), train-only covariance terminology (primary AR1/tapered variants still use unlabeled evaluation feature geometry; strict CV variants target inner-CV energy and use no evaluation features/targets, but are not target-free), adaptive CV selection dependence, paired-manifest sharing, and behavioral limits of common-shape covariance estimators under non-AR dependence, participant heterogeneity, nonzero participant means and distribution shift.

## 2. Task 2 — Fresh matched-estimand validation

Pre-freeze protocol/config: `R12G_PROTOCOL.md`, `R12G_FROZEN_CONFIG.json`, `R12G_PROTOCOL_FREEZE_MANIFEST.json` (freeze commit `e8d3629`); deterministic derivation checks PASS 39/39 and Task 3 structural checks PASS 48/48. Prospective precision/runtime projection (`R12G_PRECISION_RUNTIME_PROJECTION.json`) selected D=150 nested designs ×H=4 =600 primary test draws with S=99 surrogate draws and projected ~10.2 core-hours total, within the 120 core-h cap.

### 2.1 Task 2-A — fixed-arm analytical/trained-covariance calibration (600 design draws/DGP)

- Oracle fixed-arm fixed-V Gaussian moments: **True** (`ORACLE_FIXED_ARM_VALID`), closure `1.78e-15` across all 5 target DGPs and both fixed arms.
- Training covariance estimation labels: `ar1_cov_train` = `TRAIN_COV_NOT_VALID_IN_DOMAIN`; `emp_taper_cov_train` = `TRAIN_COV_NOT_VALID_IN_DOMAIN`
- Strict train-only CV labels: `ar1_cv` = `STRICT_TRAINONLY_CV_NOT_VALID_IN_DOMAIN`; `emp_cv` = `STRICT_TRAINONLY_CV_NOT_VALID_IN_DOMAIN`
- Unlabeled-evaluation-geometry conditional validity: `False`; fixed-V analytical intervals are not claimed valid for random training-derived denominators.

Representative fixed-arm calibration (energy interaction, `fixed_df_0.01`, 600 reps):

| DGP | oracle coverage / var ratio | AR1-train coverage / var ratio / bias | taper-train coverage / var ratio / bias | iid coverage / var ratio / bias |
|---|---:|---:|---:|---:|
| iid | 0.952 / 1.000 | 0.952 / 0.991 / 0.002 | 0.945 / 0.914 / 0.001 | 0.952 / 1.000 / 0.000 |
| ar1 | 0.945 / 1.000 | 0.937 / 0.960 / 0.002 | 0.898 / 0.774 / 0.010 | 0.662 / 0.263 / 0.037 |
| ma2 | 0.960 / 1.000 | 0.990 / 1.582 / 0.011 | 0.960 / 0.993 / 0.001 | 0.987 / 1.441 / 0.013 |
| participant_hetero | 0.947 / 1.000 | 0.417 / 0.319 / 0.063 | 0.430 / 0.338 / 0.063 | 0.252 / 0.116 / 0.062 |
| distribution_shift | 0.947 / 1.000 | 0.943 / 0.982 / 0.000 | 0.927 / 0.864 / 0.006 | 0.870 / 0.599 / 0.002 |

### 2.2 Task 2-B — nested full-pipeline surrogate validation (150 designs × H=4 × S=99)

| Method | Label | Adaptive Arm A valid | Random V valid | Fixed V all pass | Failed cells (count) |
|---|---|---|---|---|---|
| parametric | `SURROGATE_NOT_QUALIFIED` | False | False | False | 41 |
| phase | `SURROGATE_NOT_QUALIFIED` | False | False | False | 14 |

Component/arm/DGP-level metrics and design-cluster bootstrap CIs are in `R12G_T2B_SURROGATE_METRICS.csv`; criteria require coverage [0.90,0.985], rejection@.05 [0.015,0.085], rejection@.10 [0.05,0.16], scaled mean bias ≤0.10, matched variance ratio [0.80,1.25] across all arms/components/DGPs and both V modes.

Fixed arms only (`fixed_df_0.01`/`fixed_norm_100`) pass every frozen criterion across all DGPs and both V modes for phase surrogate: **True**; for parametric surrogate: **False**. Adaptive Arm A passes all frozen criteria: phase **False**, parametric **False**. Failure-cell counts: phase 14 (all adaptive Arm A variance-ratio cells: slight under/over-dispersion depending DGP), parametric 41 (including fixed-arm failures under participant heterogeneity/distribution shift). Under the frozen full-qualification rule requiring all arms, all components, all DGPs and both fixed/random V modes, neither full-pipeline surrogate qualifies.

### 2.3 Task 2-C — known-signal controls (60 designs × H=3 × S=79; SNR 0.25/1.0)

- **parametric:** `KNOWN_SIGNAL_DISCRIMINATION_NOT_VALID`; no-benefit control pass=True, moderate-SNR power pass=False, direction accuracy pass=True; moderate direction accuracies 0.911, 0.872, 0.900, 0.878; low-SNR descriptive power benefit_neg_snr0p25|A_tuned_ridge=0.961, benefit_neg_snr0p25|fixed_df_0.01=0.578, benefit_pos_snr0p25|A_tuned_ridge=0.928, benefit_pos_snr0p25|fixed_df_0.01=0.528.
- **phase:** `KNOWN_SIGNAL_DISCRIMINATION_NOT_VALID`; no-benefit control pass=True, moderate-SNR power pass=False, direction accuracy pass=True; moderate direction accuracies 0.911, 0.872, 0.900, 0.878; low-SNR descriptive power benefit_neg_snr0p25|A_tuned_ridge=0.928, benefit_neg_snr0p25|fixed_df_0.01=0.494, benefit_pos_snr0p25|A_tuned_ridge=0.833, benefit_pos_snr0p25|fixed_df_0.01=0.400.

Both signal directions are genuine feature-aligned signals with opposite true conditional oracle shifts per design; the no-benefit control is zero signal. Moderate SNR=1.0 power fell short of the frozen ≥0.80 gate for at least one required arm/direction (parametric fixed_df0.01 positive-direction power ~0.72; phase lower), despite high direction accuracy, low no-benefit false positives and high adaptive-A low-SNR descriptive power; no post-outcome threshold adjustment was applied. Per-condition power/direction metrics are in `R12G_T2C_KNOWN_METRICS.csv`.

## 3. Task 3 — Synthetic transferability to prospective designs

Structural deterministic checks: **PASS** (48 checks, 0 failures) verifying exact allocation sharing, 10 LOO nine-participant universes, offsets/folds, full-grid overlap embedding, block covariance construction/traces, participant-average weighting, inner-CV feasibility (3/6/9 participants), common-reference V, and direct dense readout parity across all four configs. Simulation D=80×H=2×S=49 for B270/B360-small/B180; metrics in `R12G_T3_METRICS.csv`.

| Method | Config | Primary label | Name |
|---|---|---|---|
| parametric | B270 | `SMALL_COHORT_NOT_RELIABLE` | B270 |
| parametric | B360_small | `SMALL_COHORT_NOT_RELIABLE` | B360_small |
| parametric | B270_B180 | `SMALL_COHORT_RELIABLE` | B270_B180 |
| parametric | B360_B180 | `SMALL_COHORT_NOT_RELIABLE` | B360_B180 |
| parametric | aggregate | `SMALL_COHORT_LIMITED` | B180 sensitivity reliable = False |
| phase | B270 | `SMALL_COHORT_NOT_RELIABLE` | B270 |
| phase | B360_small | `SMALL_COHORT_NOT_RELIABLE` | B360_small |
| phase | B270_B180 | `SMALL_COHORT_RELIABLE` | B270_B180 |
| phase | B360_B180 | `SMALL_COHORT_NOT_RELIABLE` | B360_B180 |
| phase | aggregate | `SMALL_COHORT_LIMITED` | B180 sensitivity reliable = False |

Small-cohort detail: B270 adaptive Arm A fails matched variance-ratio (0.48–0.64, under-dispersed) for both methods while fixed arms pass; B360-small fails energy coverage/variance for fixed arms and Arm A alignment/bias; B270-B180 primary passes but its cross contrast fails fixed-arm energy; B360-B180 adaptive Arm A over-disperses (variance ratio ~1.87–1.92). Thus neither surrogate is small-cohort reliable for B270/B360 primary under the frozen criteria; B180 sensitivity is not uniformly reliable.

## 4. Task 4 — Final recommendation, contract and reference implementation

**Final decision:** `R12G_NO_QUALIFIED_PRIMARY_PROSPECTIVE_DIAGNOSTIC`

| Required classification | Result |
|---|---|
| adaptive_surrogate_validity | `ADAPTIVE_SURROGATE_NOT_VALID` |
| fixed_arm_analytical_validity | `FIXED_ARM_ANALYTICAL_VALID_WITH_ORACLE_TRUE_COVARIANCE_FIXED_V_DENOMINATOR` |
| known_signal_discrimination | `KNOWN_SIGNAL_DISCRIMINATION_NOT_VALID` |
| primary_prospective_diagnostic | `NO_QUALIFIED_PRIMARY_PROSPECTIVE_DIAGNOSTIC` |
| random_denominator_validity | `RANDOM_DENOMINATOR_VALID_FIXED_ARMS_ONLY_PHASE;ADAPTIVE_ARM_NOT_VALID` |
| small_cohort_applicability | `SMALL_COHORT_B270_B360_NOT_RELIABLE` |
| strict_train_only_cv_validity | `STRICT_TRAINONLY_CV_NOT_VALID_IN_DOMAIN` |
| training_covariance_estimation_validity | `TRAIN_COV_NOT_VALID_IN_DOMAIN` |
| unlabeled_evaluation_geometry_conditional_validity | `UNLABELED_EVAL_GEOMETRY_CONDITIONAL_VALID_ONLY_FOR_ORACLE_FIXED_ARMS_FIXED_V_TRAIN_COVARIANCE_ESTIMATORS_FAILED_IN_DOMAIN` |
| unsupported_methods_and_prohibited_claims | methods not qualified: iid_proxy (fixed-arm baseline not valid in-domain/correlated targets); ar1_cov_train (failed DGP(s): distribution_shift,ma2,participant_hetero; distribution_shift_valid=False); emp_taper_cov_train (failed DGP(s): distribution_shift,participant_hetero; distribution_shift_valid=False); strict train-only CV (in-domain criterion not met; iid zero-error baseline degenerate and participant heterogeneity fails); parametric surrogate full fixed+random-V null qualification; parametric known-signal qualification; parametric B270/B360 small-cohort reliability; phase surrogate full fixed+random-V null qualification; phase known-signal qualification; phase B270/B360 small-cohort reliability |

Versioned contract: `R12G_DIAGNOSTIC_CONTRACT_V1.md/.json` (`R12G-DIAGNOSTIC-CONTRACT-V1`). Reference implementation: `r12g_reference_diagnostic.py`; deterministic synthetic fixtures `R12G_DETERMINISTIC_FIXTURES.json` and parity tests `R12G_REFERENCE_TESTS.json` (PASS). No dataset/R11G worktree was accessed or modified.

### Unsupported methods and prohibited claims
- No claim that fixed-denominator analytical formulas are exact under estimated/random training-derived common-reference V.
- No claim that i.i.d. proxy is valid under correlated/heterogeneous/shifted targets.
- No claim that adaptive Ridge plug-in fixed-operator moments are exact; Arm A inference requires full inner-CV surrogate refitting.
- No claim that strict train-only CV intervals target outer evaluation-participant NMSE; their estimand is inner-CV energy interaction.
- No claim that unlabeled-evaluation-geometry diagnostics are target-free or use evaluation outcomes.
- No claim that phase surrogates preserve exact linear-edge/autocovariance or nonlinear structure beyond shared-phase spectra/circular ROI covariance.
- No claim of causal mediation or neural alignment from any synthetic/ds007216 null rejection.
- No use of ds007216 outcomes to tune R12G diagnostic parameters; no new mitigation search.
- No R13 execution, no manuscript, no R11G/dataset access, no participant data acquisition.

## 5. Verification, resources and STOP

- Conservative CPU: **17.502 core-hours** (cap ≤120); max workers 8; GPU 0; incremental private storage **0.063 GB** (cap ≤12 GB); new participant data/checkpoints/R11G access/dataset-branch access 0.
- Resource caps pass: **True**.
- Independent verification: **PASS** (57 checks, 0 failures); receipt `R12G_INDEPENDENT_VERIFICATION_RECEIPT.json`.
- **STOP after ICME-R12G.** No R13 execution, manuscript drafting, new mitigation search, further data access or methodological search.
