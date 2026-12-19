# P6-A0 — Prospective Mechanistic Analysis Plan (P6-D)

Status: **prospective P6-D plan only; no diagnostic/intervention was executed, no target access occurred, and no new fits or scoring were performed in P6-A0.** All analyses below require separate P6-D authorization, frozen code/config/receipts, and compliance with the evaluation-isolation boundary (exposed locked-test NeuroBOLT partition unavailable for new model selection/feature extraction/evaluation; development partition closed). Descriptive diagnostics do not establish causal mechanisms.

## 1. Estimands and common-reference normalization

For an authorized evaluation unit with scan `s`, ROI `r`, support frames `t=1...T_s`, prediction `p_{srt}`, target `y_{srt}`, and the frozen outer-training common-reference variance `v_ref,r` (for the relevant universe/fold; evaluator-only and never used for fitting, selection or feature normalization), define population moments over support frames for each `(s,r)`:

```
μ_p = mean_t(p_{srt}), μ_y = mean_t(y_{srt})
σ_p² = mean_t((p_{srt}-μ_p)²), σ_y² = mean_t((y_{srt}-μ_y)²)
bias b = μ_p - μ_y
Cov = mean_t((p_{srt}-μ_p)(y_{srt}-μ_y))
ρ = Cov/(σ_p σ_y)  if σ_p>0 and σ_y>0; otherwise define ρ=0
```

The scan-ROI MSE is `MSE_{sr} = mean_t((y_{srt}-p_{srt})²)`. Two exact algebraic decompositions are useful and will be reported with explicit labels:

**Primary (orthogonal calibration / unexplained correlation):**

```
MSE_{sr} = B_{sr}² + A_{sr}² + U_{sr}
B_{sr}² = b²                       (squared mean error)
A_{sr}² = (σ_p - ρ σ_y)²           (amplitude/calibration error relative to optimal linear rescaling)
U_{sr} = σ_y² (1 - ρ²)             (unexplained correlation error; ≥0 for |ρ|≤1)
```

**Diagnostic alternative (scale mismatch / correlation-shortfall):**

```
MSE_{sr} = B_{sr}² + S_{sr}² + R_{sr}
S_{sr}² = (σ_p - σ_y)²             (amplitude/scale mismatch)
R_{sr} = 2 σ_p σ_y (1 - ρ)         (correlation-shortfall term; ≥0 for ρ≤1)
```

Both identities are exact because `σ_p² + σ_y² - 2 Cov = σ_p² + σ_y² - 2ρσ_pσ_y`; no residual beyond floating rounding should remain. The primary decomposition provides three nonnegative terms under valid moments; the alternative separates scale mismatch from `1−ρ` shortfall. Report both, clearly labeled, not as competing endpoints. Predeclare before P6-D which decomposition is primary for inference and which is diagnostic.

**Common-reference normalization:** apply the **same** `v_ref,r` denominator to every term:

```
NMSE_{sr} = MSE_{sr}/v_ref,r = (B² + A² + U or B² + S² + R)/v_ref,r
```

Never use held-out target variance, participant self-variance, or different reference denominators for individual terms. Verify exact closure `B²/v_ref + A²/v_ref + U/v_ref = MSE/v_ref` and closure against raw `scan_metrics`/secondary metrics before any interpretation. For per-universe diagnostics use that universe's frozen training-only reference variance consistently across predictions and decomposition terms; do not mix reference archives across universes.

### 1.1 Aggregation matching the primary estimand

- Within a scan/ROI, moments/MSE are time averages over the complete common support (501 frames); no frame is selected using target values.
- **ROI macro:** average scan-ROI quantities equally across the 64 ordered DiFuMo ROIs (including normalized decomposition terms). Report per-ROI distributions and not only ROI means.
- **Participant macro:** average scans within participant first (equal scan weight within participant), then average participants equally; participants with multiple scans are not weighted by scan count.
- **Universe/draw:** compute predictions and normalized decomposition per universe/draw from frozen fits; average over the prespecified universe/draw grid according to the P6-B0/P5-A SAP structure. Report per-universe and per-draw values and do not treat universes/draws/frames as independent participants. Universe/prediction/reference pairing must be preserved (reference variance for universe `u` paired with predictions from universe `u`).
- For any condition/model/seed/arm, use the same support/frames/ROIs/aggregation; report exact coverage counts and missingness checks. Decomposition terms inherit the exact primary interaction structure; condition differences and interactions can be decomposed linearly (e.g., condition/cell interaction contributions) only as descriptive additive decompositions with explicit formulas and uncertainty, not as causal mediation.

## 2. Singular-value spectra, participation ratio, effective rank, condition number

For each authorized fitting-observation feature matrix `X_fit` (allocated training observations for the relevant fold/budget/model/seed; standardized or raw clearly labeled; never evaluation target/outcome-dependent):

- Compute singular values `s_i` (e.g., `numpy.linalg.svd(X_std - mean, full_matrices=False)`) and eigenvalues `λ_i = s_i² / (n_fit-1)` or `s_i²/n_fit` with convention explicitly stated; use consistent convention across all models. Report rank/effective quantities.
- **Participation ratio (PR):** `PR = (Σ_i λ_i)² / (Σ_i λ_i²)` (for nonzero `λ_i`; if all zero, report 0/undefined with reason).
- **Entropy effective rank:** `erank = exp(-Σ_i q_i log q_i)` where `q_i = λ_i / Σ_j λ_j` for `λ_i>0`, `0 log 0 = 0`; report `erank`, `exp(H)`, and optionally `rank95`/number of components for 90/95/99% variance.
- **Condition number:** `κ = s_max / s_min_pos` over positive singular values (or `λ_max/λ_min_pos` labeled explicitly). Report zero/near-zero count, smallest positive singular value, and sensitivity to feature standardization; do not report `∞` silently—state rank deficiency/zero columns. If matrix is rank-deficient, report rank and nullity separately.
- Compute for each model/family, budget/N/allocation/universe/draw/seed and before/after any PCA/calibration intervention; report representative per-fold values and dispersion. Relate to achieved effective df at selected alpha: `df = Σ_i s_i²/(s_i²+alpha_actual)` and effective-df fraction `df/n_fit`.
- High nominal dimension (e.g., 2048-d at B=720) cannot have rank > number of allocated rows; report `min(d, n_fit)` bound and sample-size/rank confounding. Do not describe nominal dimensions as effective capacity.
- Use fitting-only matrices for feature-spectrum diagnostics to avoid evaluation leakage; if diagnostics on evaluation held-out features are run, label them descriptive and do not use them for selection.

## 3. Achieved effective degrees of freedom and alpha boundary-hit diagnostics

- For every fit/arm/model/budget/N/universe/draw/fold/seed, report selected normalized alpha, actual penalty `alpha_normalized × n_fit`, `df(alpha)`, `df/n_fit`, target df for fixed-complexity arms, and relative target error; verify formula against independent SVD/trace computation.
- Report boundary hits using the readout protocol schema: lower `1e-7`, historical upper `1e3`, new intermediate `1e4`, extended upper `1e5`, interior; counts/rates by condition and overall with denominators. Report number of alphas within a predeclared descriptive relative gap of best (near-tie/flatness), best-to-second gap and inner-fold agreement as descriptive selection-stability measures; no outcome-driven retuning.
- Examine whether boundary saturation/effective-df differences co-vary with MSE decomposition terms, participant effects, or interactions; label as descriptive associations, not causal explanation. Include P5-B1 historical boundary summary as context only; P5-B1 frozen artifact is not reprocessed under the extended grid.

## 4. Cross-participant covariance and subspace similarity

Define separately (never conflate):

1. **Feature covariance similarity:** on each participant/scan's available authorized feature frames, compute covariance after a declared centering/scaling convention (e.g., standardized features across fitting rows; record trace); compare participant covariance matrices or correlation matrices via normalized Frobenius/cosine similarity (e.g., `||Σ_a/tr(Σ_a) - Σ_b/tr(Σ_b)||_F` or off-diagonal correlation similarity) and compare eigenvalue spectra. Report within-participant across-scan vs between-participant similarities, scan counts, pairings, and uncertainty across participants; do not depend on frame order.
2. **Subspace similarity:** compute leading covariance/canonical subspaces (fixed dimensions chosen before analysis, e.g., k matched to effective rank/rank95 or prespecified k; report k sensitivity) and principal angles/canonical correlations between participant subspaces, and/or target/prediction subspaces in the fixed 64-ROI coordinate system. Report mean/median angle/correlation and between-participant dispersion; define basis ambiguity for degenerate eigenvalues (subspace angles are invariant to orthogonal rotations within eigenspaces, unlike eigenvector-wise cosine).
3. **Prediction/target covariance similarity:** compare participant-level predicted and target covariance/subspaces in the common ROI coordinate frame; distinguish temporal-prediction metrics from covariance/FC similarity; do not claim neural specificity from FC similarity alone (prior project warns covariance resemblance can reflect smoothing/low-rank prediction).
4. **CKA/RSA restriction:** do not use ordinary sample-wise CKA/kernel alignment between unmatched participant time series or different temporal grids without justified observation correspondence. If a CKA/RSA diagnostic is ever required, it must be confined to aligned/common time indices with matched probes and labeled as similarity, not causal/mechanistic proof. Covariance/subspace metrics above are invariant to time order and are preferred for cross-participant geometry.
5. Report missing/degenerate subspace cases (zero variance/rank deficient) explicitly; do not impute arbitrary random orientations.

## 5. Temporal autocorrelation and effective sample size (explicit assumptions)

- For each scan/ROI time series (target, prediction, residual) and optionally feature components, center the series and compute sample autocorrelation `ρ̂(k)` for lags `k=1...K` under a predeclared estimator (e.g., biased/standard division by `T`; state detrending only if predeclared; no per-series tuning).
- Choose and freeze one primary ESS estimator plus sensitivity: e.g., Bartlett/Newey–West truncated-lag `τ_int = 1 + 2 Σ_{k=1}^{K} w_k ρ̂(k)` with `w_k = 1 - k/(K+1)` and `K` predeclared from TR/hemodynamic horizon or data length; truncated raw sum with initial-positive-sequence truncation as secondary. Define `ESS = T / max(1, τ_int)` and report `τ_int`, ESS, and `ESS/T`. Bound/clamp negative/instability cases with a stated rule before outcomes; report both raw and clamped values.
- Assumptions to state explicitly: (i) approximate wide-sense stationarity within scan/ROI over support; (ii) mean/trend removal convention; (iii) finite maximum lag/taper kernel and boundary/sample-size bias; (iv) single-series autocorrelation does not capture cross-ROI/cross-participant dependence; (v) overlapping EEG windows and smoothed BOLD create dependence beyond lag estimates; (vi) ESS is a diagnostic approximation, not a validated count of independent observations or a replacement for participant-level inference; (vii) nonstationarity/hemodynamic delay may bias autocorrelation.
- Use autocorrelation/ESS to contextualize nominal 720/1440 budgets and frame counts, not to rescale p-values or to claim independent biological n; report sensitivity to lags/kernels and ROI/participant heterogeneity. Also report unique waveform coverage/duration vs nominal target frames from allocation design.

## 6. Training-universe variability and composition sensitivity

- Report every primary/secondary/decomposition/ranking/boundary metric per training universe (all four) and per draw, with ranges/dispersion; the four universes overlap discovery participants and are conditional fixed-fit summaries, not independent population replicates.
- Quantify how interaction/decomposition varies across universes/draws; report whether direction is consistent across universes and participant-level patterns; report leave-one-universe-out descriptive ranges where meaningful. Do not select a favorable universe/draw for inference.
- If additional composition sensitivity (e.g., leave-one-training-participant-out refits, alternate universes) is desired, it is a new prespecified P6-D/P6-B1 analysis requiring separate authorization and resource caps; do not silently generate new fits from the existing model-selection budget or treat training participants as independent evaluation replicates.
- Tie training-universe variability back to feature spectra/effective df/preprocessing, labeling associations as descriptive hypotheses for controlled interventions.

## 7. Controlled feature-normalization intervention

This intervention separates training-only standardization, evaluation-participant EEG-only calibration and full-record transductive normalization. It must never silently grant additional evaluation-participant EEG or any evaluation BOLD information.

1. **Training-only global standardization (baseline):** fit per-feature mean and scale (and any PCA/whitening if part of that readout) using only the allocated training observations of the corresponding inner/outer fold; apply to validation/evaluation features. No evaluation-participant EEG, no evaluation labels/BOLD. This is the primary deployable convention.
2. **Evaluation-participant EEG-only calibration (prespecified amount):** use a prespecified **unlabeled EEG-only calibration subset** of each evaluation participant that is disjoint from evaluated outcome frames, or a separately prescribed calibration protocol; fit only feature mean/scale (or an explicitly predeclared affine/channel calibration; no BOLD/labels/outcomes) on those calibration EEG observations; apply fixed calibration when predicting held-out evaluation frames. Prespecify amount (e.g., number of calibration frames/seconds), which frames/scan segments, how missing/unequal recording lengths are handled, and whether calibration frames are excluded from outcome scoring to avoid reuse; do not silently use scored frames or full-record data. Report calibration data access explicitly and quantify effect as a function of amount if multiple prespecified amounts are authorized. If no disjoint calibration EEG is available, this arm is not run and the limitation is recorded rather than silently repurposed.
3. **Full-record evaluation-participant normalization (explicitly transductive retrospective diagnostic):** use all authorized evaluation-participant EEG frames in the record (including scored windows) to estimate per-feature mean/scale; never use evaluation BOLD/labels; label `transductive_full_record_evaluation_EEG_normalization`, non-deployable/retrospective. This is a diagnostic upper-bound-like comparison of normalization access, not a valid deployable method and never a primary endpoint or model-selection input. Report exact information-access difference: training-only uses 0 evaluation EEG; calibration uses specified calibration EEG only; transductive uses full evaluation EEG.
4. **Target/BOLD isolation:** no normalization arm may use evaluation targets/BOLD values, target variance, target PCA, or prediction residuals against targets to estimate scale/calibration. Common-reference NMSE normalization remains evaluator-only and unchanged across arms.
5. **Controlled interpretation:** compare normalized MSE and B/A/U (and B1/S/R) decomposition terms, correlation/bias/prediction variance, calibration slopes and participant consistency across normalization arms; report continuous effects and uncertainty rather than a single arbitrary threshold. Do **not** adopt an arbitrary 70% calibration-explanation threshold; any future binary decision criterion would need explicit scientific justification and pre-outcome freeze. Normalization interventions cannot by themselves prove causality of preprocessing/pretraining; they are controlled manipulations with explicit access differences and confounds (e.g., transductive normalization may use test-frame identity; calibration amount changes data access).
6. Do not make calibration arm selection on held-out outcomes; all arms/normalization amounts prespecified and reported regardless of result. For pretrained vs random controls, apply identical normalization intervention rules per arm.

## 8. Mathematical treatment of zero-variance / degenerate features and predictions

- **Features:** drop exact zero-variance columns or set scale=1 before standardization with a predeclared deterministic rule (prefer explicit zero-variance mask reported, not silent `1/0`), record counts per block/fold; constant block covariance handled by λmax floor/default rule; PCA rank drops zero eigenvalues, report realized rank; never impute target-derived values.
- **Predictions with zero variance (σ_p=0):** correlation `ρ` undefined; set `ρ=0` by convention; then `A²=0`, `U=σ_y²`, `B²=b²` and the identities remain exact; report prediction-constant flag and calibration slope undefined. If all predictions constant at training mean, report as such, not as a finite correlation.
- **Targets with zero/near-zero variance (σ_y=0 or reference variance ≤1e-12):** primary evaluation must fail closed as historical (`training_scale`/metric variance floors); do not divide by zero or invent arbitrary epsilon in scoring. For diagnostic decomposition only, if a target ROI is exactly constant, set `ρ=0` under the same limiting convention and report `A²=σ_p²`, `U=0` separately; such frames/ROIs cannot contribute meaningful NMSE and should be flagged rather than normalized.
- **Covariance/subspace:** zero eigenvalues/rank deficiency reported; no arbitrary regularization for subspace angles except explicit rank truncation to positive eigenvalues with reported k; canonical correlations undefined for zero subspaces reported as null/undefined.
- **Autocorrelation:** constant series `ρ̂(k)` set to 0 only with explicit flag; ESS=∞/undefined case reported as constant/degenerate, not converted silently to N.

## 9. Prohibited interpretations and P6-D pre-execution checklist

- **No causal claims from descriptive correlations:** associations among boundary hits, effective rank, autocorrelation, calibration effects and interaction are hypotheses; only controlled interventions under frozen protocol with explicit assumptions can support mechanistic claims, and even then scope is bounded to the authorized data/protocol.
- **No unmatched CKA/RSA:** never report ordinary sample-wise CKA between participants/scans without verified one-to-one temporal correspondence and matched preprocessing; covariance/subspace metrics are invariant to ordering.
- **No arbitrary 70% threshold:** do not declare calibration “explains 70%” or adopt 70% as a cutoff without justification; report continuous curves/uncertainty and predeclared justified criteria only.
- **No retroactive P5-B1 modification:** all mechanistic diagnostics are prospective on separately authorized data/protocol; P5-B1 frozen results/config/predictions/one-shot state are untouched; exposed locked-test partition remains unavailable for new feature extraction/model selection/evaluation.
- **P6-D readiness checklist:** source/config/feature/prediction/target receipts fresh; decomposition identity verified to floating tolerance on synthetic and real arrays; aggregation closure against primary metrics exact; reference variance audit; autocorrelation estimator synthetic tests (AR(1)/white noise) and sensitivity; zero-variance fixtures; normalization-access audit proving no evaluation BOLD/unapproved EEG used; role guards fail closed on development/exposed-test; resource caps recorded; all prespecified diagnostics reported regardless of outcome.
