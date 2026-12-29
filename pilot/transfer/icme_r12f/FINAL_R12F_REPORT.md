# ICME-R12F Final Report — Paired Allocation-Interaction Uncertainty and Covariance-Aware Null Diagnostics

**Stage:** ICME-R12F-A through R12F-D. **Starting verified HEAD:** `7d09139a4ccd0ca93ece903775523ddc0bb82e23` on `codex/t0-transfer` (PR #3).
**Execution status:** complete; **STOP after ICME-R12F**. No manuscript drafting, no new mitigation search, no R13, no new participant data/checkpoints/downloads, no new NeuroBOLT access, no third-dataset, no R11G/ACM MM access.
**Preservation:** all R12 and earlier frozen artifacts, findings, negative decisions and exposure restrictions are preserved unchanged. All R12F numerical code/aggregates are public-safe; private arrays/receipts remain outside Git.

## 1. R12F-A — Statistical review, coverage estimand and shared-manifest sensitivity

Primary literature matrix (`R12F_A_LITERATURE_MATRIX.csv/.json`, 14 rows) covers Bates et al. (JASA 2024), Nadeau & Bengio (2003), Atanasov et al. (ICML 2025), Efron (1983), hierarchical/cluster bootstrap sources, Imhof (1961), and surrogate-data primary sources (Theiler et al. 1992; Prichard & Theiler 1994; Ebisuzaki 1997; Lancaster et al. 2018). The R12 12.3% coverage fixture was audited as a fixed-design training-target energy estimand (estimand 2) whose participant-t interval is invalid; it was not a test of fixed-model evaluation-participant, training-cohort-resampling, or joint-population estimands.

**Allocation seed audit.** R12's original synthetic script used scenario-specific allocation seeds `r12-synth-alloc|<scenario>|<rep>|<alloc>`, giving different N3 subsets, N9 offsets and inner folds to each scenario, whereas the R10/R11 real-data contract uses one shared manifest across representations/arms. R12F-A reran the eight R12 null scenarios ×600 repetitions ×eight arms with identical feature/target seeds but one shared manifest per repetition (`max_closure = 0.000000`).

**Frozen shared-manifest label:** `SHARED_MANIFEST_SENSITIVE` (all paired differences within 3 SE = True; all mean signs agree = False; mean per-repetition sign agreement = 0.536).

| Arm | H_null original | H_null shared |
|---|---:|---:|
| A_tuned_ridge | 0.000045 | 0.000009 |
| fixed_df_0.01 | 0.000091 | 0.000060 |
| fixed_df_0.05 | 0.001503 | 0.001483 |
| fixed_norm_100 | 0.000184 | 0.000156 |
| NEC_0.01 | 0.000044 | 0.000006 |
| NEC_0.05 | 0.000114 | 0.000095 |
| NEC_0.10 | 0.000218 | 0.000185 |
| NEC_0.25 | 0.001225 | 0.001270 |

High rejection of `I=0` under a correctly specified nonzero null is not a false positive. For `fixed_df_0.05` on the AR shift pair under shared manifest, zero-rejection is 0.622 while centered/correct-null rejection is 0.090 (mean interaction +5.41e-3); see `R12F_A_SHARED_INTERACTIONS.csv` and `R12F_A_SHARED_MANIFEST_RESULTS.md`. Fixed-arm correct-null rejection generally clustered near nominal under the shared manifest, whereas tuned Arm A remained over-rejecting (centered rejection up to 0.327) due to outcome-dependent CV selection and training-target uncertainty.

## 2. R12F-B — Paired analytical characterization

Paired analytical derivations and independent verification: **PASS** (30 checks, 0 failures). Finite-sample mean/variance/cross-covariance formulas for fixed-arm paired energy, alignment and total NMSE interactions were derived from the R12B quadratic/bilinear operators in shared union target coordinates, covering intercept/centering, shared training rows, overlapping temporal/participant blocks, multi-ROI weighting, common-reference normalization, and energy-alignment covariance. Fixed-V exactness does not transfer to estimated/random-denominator normalization; adaptive-CV selection has no fixed-operator closed form and requires full-pipeline surrogate refits.

Pre-execution deterministic tests: **PASS** (11 checks, 0 failures).

## 3. R12F-C — Covariance-aware null diagnostic validation

Primary null grid: 5 scenarios ×600 shared-manifest repetitions ×4 readouts, fixed V_r=1, primary pairs pl_p800_iid−iso_p800_iid, shift_p800_iid−pl_p800_iid and ar_shift_pl_p800−ar_iso_p800. Fixed-arm oracle covariance is the known-Gaussian-covariance benchmark; AR(1) and tapered empirical covariance are estimated train-only; i.i.d. proxy is the existing R12 proxy.

| Method | Component | Mean abs norm. bias | MAE(mean) | Spearman | Median var ratio | 95% coverage |
|---|---|---:|---:|---:|---:|---:|
| oracle | energy | 0.0000 | 0.00000000 | 1.0000 | 1.0000 | 0.9531 |
| oracle | total | 0.0000 | 0.00000000 | 1.0000 | 1.0000 | 0.9600 |
| iid | energy | 0.2115 | 0.00043694 | 0.8223 | 1.0000 | 0.7219 |
| iid | total | 0.2115 | 0.00043694 | 0.8223 | 1.0000 | 0.7691 |
| ar1 | energy | 0.0085 | 0.00001867 | 0.9941 | 0.9897 | 0.9504 |
| ar1 | total | 0.0085 | 0.00001867 | 0.9941 | 0.9997 | 0.9572 |
| emp | energy | 0.0347 | 0.00007328 | 0.9770 | 0.9073 | 0.9294 |
| emp | total | 0.0347 | 0.00007328 | 0.9770 | 0.9876 | 0.9489 |

**Frozen classifications:** `ORACLE_COV_VALID`; `TRAIN_ONLY_COV_VALID;STRICT_TRAINONLY_CV_VALID;iid_proxy_MISCALIBRATED;PARTICIPANT_T_MISCALIBRATED`.

Strict train-only CV variant (no evaluation features/targets; observed inner-CV energy interaction):

| Variant | MAE vs oracle CV mean | Spearman | 95% CV coverage |
|---|---:|---:|---:|
| iid_cv | 0.00073058 | 0.9516 | 0.6907 |
| ar1_cv | 0.00002984 | 0.9976 | 0.9504 |
| emp_cv | 0.00011502 | 0.9917 | 0.9293 |

Participant-only t intervals for matched fixed-arm conditional mean `tau_cond`: energy coverage 0.5557, total coverage 0.9422, energy centered rejection 0.4443, total centered rejection 0.0578. Participant-t classification: `PARTICIPANT_T_MISCALIBRATED`.

Sign prediction on nontrivial cells: ar1_cov_train mean=1.0000, all-rep=0.9974; emp_taper_cov_train mean=1.0000, all-rep=0.9913; iid_proxy mean=1.0000, all-rep=1.0000; oracle_cov mean=1.0000, all-rep=1.0000. Reversal pattern match: ar1_cov_train=1.000 (true reversals 0); emp_taper_cov_train=1.000 (true reversals 0); iid_proxy=1.000 (true reversals 0); oracle_cov=1.000 (true reversals 0). No fixed-arm mean sign reversals occurred under the primary null, so the reversal criterion is trivially matched and is reported with that limitation. Reversal classification: `REVERSAL_PREDICTION_SUPPORTED;nontrivial_sign_accuracies=ar1_cov_train:1.0, emp_taper_cov_train:1.0, iid_proxy:1.0, oracle_cov:1.0;n_true_fixed_arm_reversals=ar1_cov_train:0, emp_taper_cov_train:0, iid_proxy:0, oracle_cov:0`.

### Full-pipeline surrogate null calibration (method 5)

Nested design: 100 designs × S=199 train-only tapered-covariance surrogate draws × H=6 independent true-DGP test draws (600 total test draws/arm/component). All readouts, including Arm A inner-CV penalty selection, were refit inside each surrogate null draw.

| Component | Rejection at 0.05 | 95% coverage | Surrogate-mean bias / sd(obs) | Var ratio (surr/obs) | Pass |
|---|---:|---:|---:|---:|---|
| alignment | 0.0563 | 0.9339 | 0.0188 | 0.8983 | True |
| energy | 0.0799 | 0.9085 | 0.0376 | 0.0716 | False |
| total | 0.0554 | 0.9358 | 0.0273 | 0.2028 | False |

Variance-ratio sensitivity (the frozen verdict uses the pre-outcome ratio mean conditional surrogate variance / unconditional observed test variance): alignment: conditional/unconditional=0.8983, pooled-mixture=0.8984, conditional/residual=0.8960; energy: conditional/unconditional=0.0716, pooled-mixture=0.7993, conditional/residual=0.6696; total: conditional/unconditional=0.2028, pooled-mixture=0.8238, conditional/residual=0.8299. The low energy/total conditional-variance ratios reflect strong between-design heterogeneity in conditional interactions; pooled-mixture ratios are closer to unity, while the energy pooled ratio remains marginally below 0.80 and the conditional/residual energy ratio indicates residual under-dispersion. Rejection, coverage and surrogate-mean bias pass for all three components.

**Surrogate null classification:** `SURROGATE_NULL_MISCALIBRATED`.

### Known-signal controls

SNR=8.0 conditional signal-induced total-interaction shifts (fixed arms; analytical alternative minus null conditional mean):

| Group | Arm | True signal shift | Shift / null predictive SD | Oracle null-interval rejection (observed) |
|---|---|---:|---:|---:|
| known_iid | fixed_df_0.01 | -0.000484 | -3.04 | 0.965 |
| known_iid | fixed_df_0.05 | 0.000321 | 0.40 | 0.980 |
| known_iid | fixed_norm_100 | -0.000564 | -1.76 | 0.975 |
| known_ar | fixed_df_0.01 | -0.065507 | -139.88 | 1.000 |
| known_ar | fixed_df_0.05 | -0.214724 | -90.02 | 0.985 |
| known_ar | fixed_norm_100 | -0.087647 | -100.99 | 1.000 |

Known-signal surrogate null (method 5) total-interaction power/rejection rates by SNR (max across arms):

| Group | SNR | Max total rejection | Max energy rejection |
|---|---:|---:|---:|
| known_ar | 0.5 | 0.9250 | 1.0000 |
| known_ar | 2.0 | 0.9833 | 1.0000 |
| known_ar | 8.0 | 0.9917 | 1.0000 |
| known_iid | 0.5 | 0.9500 | 0.9417 |
| known_iid | 2.0 | 0.9583 | 0.9917 |
| known_iid | 8.0 | 1.0000 | 1.0000 |

**Known-signal classification:** `KNOWN_SIGNAL_DISCRIMINATION_SUPPORTED`.

## 4. R12F-D — Retrospective ds007216 phase-randomized surrogate null (exploratory)

Frozen ds007216 B360 caches only; no new data/download/access. Full-pipeline phase-randomized surrogate targets were refit for Arm A (including inner-CV penalty selection), fixed_df_0.01 and fixed_norm_100, with observed common-reference V_r frozen across surrogate refits; S=199 draws; reps F1/C1 primary and C2/F2 sensitivity; phase variants `mean_preserved` primary and `centered` sensitivity.

Observed primary interaction replay parity vs frozen R12 private arrays: max abs diff = 0.000 (n=13 participants).

Primary observed F1−C1 interaction (total NMSE):

| Arm | Observed mean | 95% t CI low | 95% t CI high |
|---|---:|---:|---:|
| A_tuned_ridge | 0.004487 | 0.002819 | 0.006155 |
| fixed_df_0.01 | -0.003916 | -0.006667 | -0.001165 |
| fixed_norm_100 | -0.004014 | -0.006616 | -0.001412 |

Observed vs phase-surrogate null for primary F1−C1 (observed mean, surrogate mean, 95% surrogate interval, two-sided add-one p):

| Variant | Component | Arm | Observed | Surr mean | q025 | q975 | p | Exceeds |
|---|---|---|---:|---:|---:|---:|---:|---|
| mean_preserved | total | A_tuned_ridge | 0.004487 | -0.001557 | -0.012294 | 0.002656 | 0.0300 | True |
| mean_preserved | energy | A_tuned_ridge | 0.004634 | -0.001710 | -0.013195 | 0.002290 | 0.0200 | True |
| mean_preserved | alignment | A_tuned_ridge | -0.000147 | 0.000153 | -0.000983 | 0.001213 | 0.4200 | False |
| mean_preserved | total | fixed_df_0.01 | -0.003916 | -0.004789 | -0.013274 | -0.000600 | 0.9300 | False |
| mean_preserved | energy | fixed_df_0.01 | -0.005701 | -0.004994 | -0.014823 | -0.000775 | 0.6900 | False |
| mean_preserved | alignment | fixed_df_0.01 | 0.001785 | 0.000205 | -0.001242 | 0.001784 | 0.0600 | False |
| mean_preserved | total | fixed_norm_100 | -0.004014 | -0.002912 | -0.008000 | -0.000117 | 0.5100 | False |
| mean_preserved | energy | fixed_norm_100 | -0.005040 | -0.003065 | -0.008121 | -0.000584 | 0.2800 | False |
| mean_preserved | alignment | fixed_norm_100 | 0.001026 | 0.000153 | -0.001420 | 0.002054 | 0.2300 | False |

| Variant | Component | Arm | Observed | Surr mean | q025 | q975 | p | Exceeds |
|---|---|---|---:|---:|---:|---:|---:|---|
| centered | total | A_tuned_ridge | 0.004487 | -0.000842 | -0.006242 | 0.002275 | 0.0200 | True |
| centered | energy | A_tuned_ridge | 0.004634 | -0.000857 | -0.006890 | 0.002260 | 0.0200 | True |
| centered | alignment | A_tuned_ridge | -0.000147 | 0.000015 | -0.000848 | 0.000967 | 0.6300 | False |
| centered | total | fixed_df_0.01 | -0.003916 | -0.003466 | -0.010751 | -0.000111 | 0.6200 | False |
| centered | energy | fixed_df_0.01 | -0.005701 | -0.003519 | -0.010848 | -0.000634 | 0.2700 | False |
| centered | alignment | fixed_df_0.01 | 0.001785 | 0.000053 | -0.001285 | 0.001218 | 0.0300 | True |
| centered | total | fixed_norm_100 | -0.004014 | -0.002079 | -0.006377 | 0.000080 | 0.2400 | False |
| centered | energy | fixed_norm_100 | -0.005040 | -0.002092 | -0.006617 | -0.000244 | 0.1200 | False |
| centered | alignment | fixed_norm_100 | 0.001026 | 0.000013 | -0.001261 | 0.001366 | 0.1700 | False |

Classification counts for primary F1−C1:
`RETRO_OBSERVED_EXCEEDS_SURROGATE_NULL`=2, `RETRO_NO_EXCEEDANCE`=6, `RETRO_INCONCLUSIVE`=1

**Retrospective classification:** `RETRO_OBSERVED_EXCEEDS_SURROGATE_NULL_ARM_A_TOTAL_ENERGY_ONLY_FIXED_ARMS_NO_EXCEEDANCE`. Phase randomization preserves per-participant temporal spectra and circular cross-ROI covariance (with participant means kept or removed by variant), not exact linear-edge autocovariance; ds007216 is fragmented/quasi-rest, n=13, and these analyses are exploratory. Exceedance or non-exceedance does not establish causal mediation or neural alignment.

## 5. Final scientific decision

**Final decision:** `COVARIANCE_AWARE_NULL_DIAGNOSTICS_SUPPORTED_IN_NULL_VALIDATION_SURROGATE_MISCALIBRATED`

| Domain | Classification |
|---|---|
| historical_estimand_interpretation | `R12_COVERAGE_AUDIT_CLARIFIED_ESTIMAND_2_FIXED_DESIGN_TRAINING_TARGET_ENERGY_ONLY` |
| known_signal_discrimination | `KNOWN_SIGNAL_DISCRIMINATION_SUPPORTED` |
| oracle_covariance_validity | `ORACLE_COV_VALID` |
| paired_analytical_characterization | `R12F_B_INDEPENDENTLY_VERIFIED_PASS_30_OF_30` |
| remaining_methodological_limitations | `Exact fixed-denominator Gaussian quadratic-form moments do not transfer to estimated/random normalization denominators; adaptive Arm A selection has no closed-form fixed-operator null distribution and requires full-pipeline surrogate refits; synthetic feature/target/shift spectra are controlled idealizations; phase-randomized surrogates preserve circular spectra/ROI covariance but not exact linear-edge autocovariance; ds007216 is fragmented/quasi-rest, n=13, retrospective/exploratory, and cannot establish causal mediation or genuine neural alignment from null rejection; no new mitigation method was searched.` |
| retrospective_diagnostic_evidence | `RETRO_OBSERVED_EXCEEDS_SURROGATE_NULL_ARM_A_TOTAL_ENERGY_ONLY_FIXED_ARMS_NO_EXCEEDANCE` |
| reversal_sign_accuracy | `REVERSAL_PREDICTION_SUPPORTED;nontrivial_sign_accuracies=ar1_cov_train:1.0, emp_taper_cov_train:1.0, iid_proxy:1.0, oracle_cov:1.0;n_true_fixed_arm_reversals=ar1_cov_train:0, emp_taper_cov_train:0, iid_proxy:0, oracle_cov:0` |
| shared_manifest_sensitivity | `SHARED_MANIFEST_SENSITIVE` |
| surrogate_null_calibration | `SURROGATE_NULL_MISCALIBRATED` |
| train_only_diagnostic_validity | `TRAIN_ONLY_COV_VALID;STRICT_TRAINONLY_CV_VALID;iid_proxy_MISCALIBRATED;PARTICIPANT_T_MISCALIBRATED` |

### Strongest defensible claims
- Finite-sample paired Gaussian quadratic/bilinear interaction moment formulas (including intercept/centering, shared training rows/overlap, participant blocks, multi-ROI weighting and alignment/covariance with energy) are derived and independently verified 30/30; estimated denominators do not inherit fixed-V exactness.
- Covariance-aware AR(1) and tapered-empirical train-only diagnostics achieve calibrated conditional null energy/total interactions (coverage ~0.93-0.96, MAE reduction vs iid proxy ~23x/6x, Spearman ~0.99/0.98), and oracle covariance benchmark is valid; the iid proxy is miscalibrated (coverage ~0.72-0.77, normalized bias ~0.21).
- Shared-manifest auditing shows allocation-manifest sharing materially affects synthetic paired interaction rejection/coverage (fixed-arm centered correct-null rejection mostly ~4-9% under shared manifest vs ~12-27% originally) and yields SHARED_MANIFEST_SENSITIVE; R12 original conclusions are preserved but their synthetic scope is clarified.
- SURROGATE_NULL_MISCALIBRATED on nested full-pipeline surrogate null calibration; KNOWN_SIGNAL_DISCRIMINATION_SUPPORTED for known-signal discrimination.
- RETRO_OBSERVED_EXCEEDS_SURROGATE_NULL_ARM_A_TOTAL_ENERGY_ONLY_FIXED_ARMS_NO_EXCEEDANCE on frozen ds007216 retrospective phase-surrogate nulls; exploratory only, no causal/neural-alignment claim.

### Remaining reviewer risks and limitations
- Train-only covariance estimators use actual evaluation features for operator geometry in primary variants (unlabeled-feature-dependent); strict train-only CV variants use different CV estimand and do not condition on actual evaluation features.
- Synthetic null/known-signal DGP is stationary Gaussian with controlled spectra/shifts; real target covariance may be heavy-tailed/nonstationary and cross-ROI dependence stronger.
- Participant-level t intervals target fixed-fit/eval-participant constructs, not fixed-design training-target expectation; energy and total NMSE behave differently because alignment noise masks energy undercoverage.
- Surrogate parametric bootstrap in C assumes the tapered empirical covariance model captures relevant structure; phase-randomized retrospective surrogates have edge assumptions and preserve circular not exact linear covariance.
- Known-signal discrimination is based on planted rank-4 temporal signals and one pair per target geometry; does not establish general neural signal recovery or clinical validity.
- ds007216 retrospective sample n=13 fragmented/quasi-rest, no external validation, no new participant data; all retrospective results exploratory; no manuscript drafting.

### Required next steps if further work is authorized
- Prospective pre-registered covariance-aware diagnostic validation on independent cohorts/representations with target covariance estimation uncertainty quantified and no retrospective tuning.
- Covariance-aware uncertainty intervals for participant-level inference that respect hierarchical training/evaluation sampling (fixed-design target, training-participant, evaluation-participant, joint population).
- Evaluate phase/surrogate calibration and edge corrections for slow BOLD autocorrelation and confirm null exceedance patterns on held-out prospective data before any methodological recommendation.

## 6. Resources, independent verification and STOP

- Conservative CPU: **18.059 core-hours** (cap ≤120.0); workers max **8**; GPU **0.0 h** (cap 0).
- Incremental private storage: **0.184 GB** (cap ≤15 GB); new participant payload/downloads/checkpoints/NeuroBOLT/third-dataset/R11G/ACM MM access: 0.
- Resource caps pass: **True**.
- Independent verification: **PASS** (62 checks, 0 failures); receipt `R12F_INDEPENDENT_VERIFICATION_RECEIPT.json` verifies frozen hashes, derivation fixtures, regeneration/replay, summary/p-value/classification recomputation, closure, privacy/public safety and resource caps without importing production summaries for core checks.
- **STOP after ICME-R12F.** No manuscript drafting, no new mitigation search, no R13, no further experiments or data access.
