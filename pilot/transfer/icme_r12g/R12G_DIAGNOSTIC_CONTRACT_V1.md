# ICME-R12G Versioned Diagnostic Contract — `R12G-DIAGNOSTIC-CONTRACT-V1`

**Status:** final R12G contract derived from predeclared synthetic criteria only. **Primary prospective diagnostic:** `NO_QUALIFIED_PRIMARY_PROSPECTIVE_DIAGNOSTIC`. **Final decision:** `R12G_NO_QUALIFIED_PRIMARY_PROSPECTIVE_DIAGNOSTIC`.

## 1. Scope and validity boundaries

This contract qualifies covariance-aware null diagnostics for future prospective use (e.g. R13 only if separately authorized). It does **not** authorize R13 execution, manuscript drafting, mitigation search, participant data acquisition, R11G/dataset access, or any causal/neural-alignment claim. All qualification decisions use synthetic simulations and existing public R12/R12F receipts only; no ds007216 outcome was used to tune parameters or thresholds.

## 2. Readout semantics

- Training-only StandardScaler (ddof=0; zero-variance scale=1), centered-design SVD, unpenalized intercept, Ridge with `alpha_actual = alpha_normalized * n_fit`.
- Arms: `A_tuned_ridge` (13-point extended grid, 3-fold participant-grouped inner CV on fit-fold target variance `var_in`, full refit inside each surrogate draw), `fixed_df_0.01` (feature-only bisection to effective df `0.01*n`), `fixed_norm_100` (fixed normalized penalty 100).
- Metrics: participant-macro common-reference NMSE and exact decomposition `NMSE = ZeroNMSE + energy_nmse + alignment_nmse`; contrasts cancel ZeroNMSE.
- Allocation manifests share participant subsets, temporal offsets and inner folds across representations/arms within a design; overlaps are embedded in a common full target/union coordinate basis.

## 3. Estimand separation

| Estimand | Definition | Diagnostic use |
|---|---|---|
| Fixed-design training-target uncertainty | Var over target draws conditional on feature design X and fixed/feature-only operator | Fixed-arm Gaussian quadratic/bilinear moments under fixed denominator |
| Between-design conditional-mean variance | Var_X(E[I|X]) | Must not be omitted from pooled variance comparisons; reported separately |
| Training-derived random-denominator estimand | Ratio of quadratic forms with V recomputed from each target draw's training pool | Requires full-pipeline surrogate refits; fixed-V formulas are not exact |
| Strict train-only inner-CV energy | Inner participant-held-out prediction-energy interaction using training features/targets only | Targets inner-CV energy, not outer evaluation-participant NMSE |
| Unlabeled-evaluation-geometry conditional interval | Fixed-arm conditional interval using observed evaluation features without evaluation outcomes | Conditional tool, not target-free deployment diagnostic |
| Adaptive Ridge selection-aware null | Distribution of interactions with inner-CV penalty reselected on every surrogate draw | Required for Arm A; plug-in selected-penalty fixed-operator moments are unqualified |

## 4. Qualified classifications

- **adaptive_surrogate_validity:** `ADAPTIVE_SURROGATE_NOT_VALID`
- **fixed_arm_analytical_validity:** `FIXED_ARM_ANALYTICAL_VALID_WITH_ORACLE_TRUE_COVARIANCE_FIXED_V_DENOMINATOR`
- **known_signal_discrimination:** `KNOWN_SIGNAL_DISCRIMINATION_NOT_VALID`
- **primary_prospective_diagnostic:** `NO_QUALIFIED_PRIMARY_PROSPECTIVE_DIAGNOSTIC`
- **random_denominator_validity:** `RANDOM_DENOMINATOR_VALID_FIXED_ARMS_ONLY_PHASE;ADAPTIVE_ARM_NOT_VALID`
- **small_cohort_applicability:** `SMALL_COHORT_B270_B360_NOT_RELIABLE`
- **strict_train_only_cv_validity:** `STRICT_TRAINONLY_CV_NOT_VALID_IN_DOMAIN`
- **training_covariance_estimation_validity:** `TRAIN_COV_NOT_VALID_IN_DOMAIN`
- **unlabeled_evaluation_geometry_conditional_validity:** `UNLABELED_EVAL_GEOMETRY_CONDITIONAL_VALID_ONLY_FOR_ORACLE_FIXED_ARMS_FIXED_V_TRAIN_COVARIANCE_ESTIMATORS_FAILED_IN_DOMAIN`
- **unsupported_methods_and_prohibited_claims:** methods not qualified = iid_proxy (fixed-arm baseline not valid in-domain/correlated targets); ar1_cov_train (failed DGP(s): distribution_shift,ma2,participant_hetero; distribution_shift_valid=False); emp_taper_cov_train (failed DGP(s): distribution_shift,participant_hetero; distribution_shift_valid=False); strict train-only CV (in-domain criterion not met; iid zero-error baseline degenerate and participant heterogeneity fails); parametric surrogate full fixed+random-V null qualification; parametric known-signal qualification; parametric B270/B360 small-cohort reliability; phase surrogate full fixed+random-V null qualification; phase known-signal qualification; phase B270/B360 small-cohort reliability

## 5. Reference implementation and deterministic fixtures

- Reference implementation: `r12g_reference_diagnostic.py` (version `R12G-DIAGNOSTIC-CONTRACT-V1`); deterministic reference tests status: `PASS` (6 checks, 0 failures).
- Deterministic synthetic fixtures for the dataset branch without modifying any dataset/R11G worktree: `R12G_DETERMINISTIC_FIXTURES.json` (R12F-compatible 9-train/13-eval geometry and B360-small 6-train/5-eval geometry; seeds + expected scalar values only, no raw arrays).
- Interface summary in `R12G_DIAGNOSTIC_CONTRACT_V1.json`. Fixed-V analytical diagnostics support fixed-denominator conditional analysis; full-pipeline parametric/phase surrogates support adaptive Ridge and random-denominator refits. Every surrogate draw recomputes V per the selected denominator rule and refits all readouts including inner CV.

## 6. Prohibited claims and unsupported methods

- No claim that fixed-denominator analytical formulas are exact under estimated/random training-derived common-reference V.
- No claim that i.i.d. proxy is valid under correlated/heterogeneous/shifted targets.
- No claim that adaptive Ridge plug-in fixed-operator moments are exact; Arm A inference requires full inner-CV surrogate refitting.
- No claim that strict train-only CV intervals target outer evaluation-participant NMSE; their estimand is inner-CV energy interaction.
- No claim that unlabeled-evaluation-geometry diagnostics are target-free or use evaluation outcomes.
- No claim that phase surrogates preserve exact linear-edge/autocovariance or nonlinear structure beyond shared-phase spectra/circular ROI covariance.
- No claim of causal mediation or neural alignment from any synthetic/ds007216 null rejection.
- No use of ds007216 outcomes to tune R12G diagnostic parameters; no new mitigation search.
- No R13 execution, no manuscript, no R11G/dataset access, no participant data acquisition.
- Methods not qualified in R12G: iid_proxy (fixed-arm baseline not valid in-domain/correlated targets); ar1_cov_train (failed DGP(s): distribution_shift,ma2,participant_hetero; distribution_shift_valid=False); emp_taper_cov_train (failed DGP(s): distribution_shift,participant_hetero; distribution_shift_valid=False); strict train-only CV (in-domain criterion not met; iid zero-error baseline degenerate and participant heterogeneity fails); parametric surrogate full fixed+random-V null qualification; parametric known-signal qualification; parametric B270/B360 small-cohort reliability; phase surrogate full fixed+random-V null qualification; phase known-signal qualification; phase B270/B360 small-cohort reliability

## 7. Change control

Any change to readouts, arm definitions, denominator rules, surrogate algorithms, thresholds or criteria requires a new contract version and independent re-verification. Predeclared R12G thresholds govern qualification; post-outcome retuning is prohibited. **STOP after ICME-R12G.**
