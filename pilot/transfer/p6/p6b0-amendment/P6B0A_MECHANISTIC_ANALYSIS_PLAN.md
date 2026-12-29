# P6-B0-A — Amended Prospective Mechanistic and Sensitivity Analysis Plan (P6-D)

Status: **versioned amendment A2 to the prospective P6-D plan; P6-D is NOT AUTHORIZED and no diagnostic/intervention was executed, no real feature/target access occurred.** Companion to `P6B0A_STATISTICAL_ANALYSIS_PLAN.md`, `P6B0A_FROZEN_CONFIG.json`, `P6B0A_RESOURCE_LEDGER.json`/`.md`, `P6B0A_RESEARCH_PLAN.md` and the unchanged allocation manifest `pilot/transfer/p6/p6b0/P6B0_ALLOCATION_MANIFEST.json` (SHA-256 `692ff8d12b58274d1e4c2ac905ab1c0bd8f951e79edae36676e0f6f7ae44215b`). All diagnostics are prespecified in advance and run only on the 12-participant/15-training-scan NeuroBOLT discovery cohort under separate P6-D authorization/readiness receipts; development data remain CLOSED, former locked-test participants/scans remain EXPOSED and unavailable, and discovery-cohort diagnostics are not independent confirmation or causal proof. Amendment A2 removes the infeasible 64-frame off-support calibration intervention entirely with no 52-frame substitute; primary P6-B1 501-frame methodology is unchanged.

## 1. Analysis units, common reference and exact MSE decompositions

For an authorized outer-held participant/fold/representation/condition/draw/arm, scan `s`, ROI `k`, support frames `t=1..501`, prediction `p_{s,k,t}` and target `y_{s,k,t}`, define population moments over support frames (ddof=0):

```
μ_p = mean_t(p), μ_y = mean_t(y)
σ_p² = mean_t((p−μ_p)²), σ_y² = mean_t((y−μ_y)²)
b = μ_p − μ_y
Cov = mean_t((p−μ_p)(y−μ_y))
ρ = Cov/(σ_p σ_y) if σ_p>0 and σ_y>0; else 0 with constant_prediction flag
MSE_{s,k} = mean_t((y−p)²)
```

**Primary decomposition (orthogonal calibration / unexplained correlation):**

```
MSE = B² + A² + U
B² = b²
A² = (σ_p − ρ σ_y)²
U  = σ_y² (1 − ρ²)  (≥0 for |ρ|≤1)
```

**Diagnostic alternative (scale mismatch / correlation shortfall):**

```
MSE = B² + S² + R
B² = b²
S² = (σ_p − σ_y)²
R  = 2 σ_p σ_y (1 − ρ)  (≥0 for ρ≤1)
```

Both identities are exact algebraically; residual beyond floating roundoff must be reported as a verification failure. Apply the same evaluator-only training-only common-reference ROI variance `Var_{u,k}` denominator to every term (`B²/Var + A²/Var + U/Var = MSE/Var`, and similarly for `B/S/R`), never participant self-variance/evaluation target variance or different denominators for terms. Report both decompositions clearly labeled (primary `B/A/U` for inference; `B/S/R` diagnostic), not as competing endpoints or causal mediation. Aggregate with the frozen order: ROI macro within scan → scans macro within participant → draw macro → participant macro (equal 12 participants); also report per-ROI distributions, per-fold/universe and per-draw variation. Do not treat ROIs/frames/draws as independent participants.

## 2. Effective rank, spectra, condition and geometry

On each authorized fitting-partition feature matrix `X_fit` (allocated training observations for the fold/budget/N/draw/arm/representation, standardized or raw explicitly labeled; never evaluation-target-derived):

- Compute singular values `s_i` (e.g. `numpy.linalg.svd(X_std − mean, full_matrices=False)`), eigenvalues `λ_i=s_i²/(n_fit−1)` or `s_i²/n_fit` with one stated convention across all representations; report `rank=#s_i>0`, nullity, smallest/largest positive singular values, condition number `κ=s_max/s_min_pos` (report infinite/rank-deficient explicitly rather than silently), and standardization sensitivity.
- **Participation ratio:** `PR=(Σλ_i)²/(Σλ_i²)` for nonzero λ (all-zero => 0/undefined with reason).
- **Entropy effective rank:** `erank=exp(−Σ q_i log q_i)` with `q_i=λ_i/Σλ_j`, `0 log 0=0`; report `erank`, rank90/95/99 variance counts and fractions.
- Report nominal dimension `d`, realized rank cap `≤min(d,n_fit−1)`, variance explained by leading directions, and fitting-row dependence; do not describe nominal dimension as effective capacity.
- **Cross-participant feature covariance similarity:** on each authorized participant/scan's available feature frames use a declared centering/scaling convention and covariance/correlation estimate; compare trace-normalized covariance Frobenius/cosine similarity and eigenvalue/spectral summaries. Report within-participant across-scan vs between-participant similarities, scan counts/pairings and uncertainty across participants; invariant to temporal frame order.
- **Subspace similarity:** leading covariance/canonical subspaces with fixed prespecified dimensions `k` (e.g. matched to effective rank/rank95 or a prespecified small grid; report `k` sensitivity); principal angles/canonical correlations; handle degenerate eigenspaces via subspace angles (not eigenvector-wise cosine); report undefined/rank-deficient cases explicitly.
- **Prediction/target covariance similarity:** compare participant-level predicted/target covariance/subspace structure in the common 64-ROI coordinate system as a descriptive diagnostic; do not claim neural specificity/mechanism from covariance or functional-connectivity resemblance alone.
- **CKA/RSA restriction:** do not use ordinary sample-wise CKA/RSA between unmatched participants/scans/time grids without verified one-to-one temporal correspondence and matched probes; covariance/subspace similarity invariant to time order is preferred. Any future CKA must be explicitly aligned/matched and labeled similarity, never causal proof.

## 3. Achieved effective degrees of freedom and alpha-boundary diagnostics

For every fit/arm/representation/budget/N/universe/draw/fold/seed:

- Report selected normalized `α` (exact grid value and distribution), actual penalty `α_actual=α_normalized×n_fit`, achieved effective df `df(α_actual)=Σ_i s_i²/(s_i²+α_actual)`, `df/n_fit`, target df for Arm C (`rho=0.01×n_fit`) and relative target error (Arm C 300-step bisection on fitting-partition singular values only; intercept excluded from reported feature df under project convention).
- **Boundary-hit table:** lower `1e-7`; historical upper `1e3`; new intermediate `1e4`; extended upper `1e5`; interior; by representation/family, budget, N, arm, universe/draw and random seed; report counts/rates with explicit denominators, min/median/mean/max α and df. No automatic “boundary=invalid” rule; report saturation transparently and treat extended-boundary saturation as a limitation/possible need for separately authorized grid review, never silent expansion.
- Report near-tie diagnostics descriptively: best-to-second inner objective gap, number of grid points within a predeclared relative gap, inner-fold best agreement, exact tie counts; exact tie rule remains lowest numeric normalized α (weaker L2/less shrinkage); do not resolve ties by outcome-chosen tolerance or recompute historical P5-B1 under extended grid.
- Relate α/df/boundaries to MSE decomposition and interactions descriptively; no causal claim and no post-outcome retuning. Historical P5 boundary observations are context only and P5-B1 artifacts are untouched.

## 4. Calibration, MSE decomposition and temporal/pooling summaries

- Report calibration slope/intercept of prediction on target (or regression of target on prediction with explicit convention), variance ratios `σ_p²/σ_y²`, bias, prediction/target/residual variance, Pearson r, R², raw MSE, common-reference NMSE and decomposition terms across conditions, families, budgets/N, universes/draws and random seeds.
- No arbitrary 70% calibration-explanation threshold; report continuous effects/distributions/uncertainty. Decomposition terms inherit exact primary interaction linear contrasts only as descriptive additive decompositions with explicit formulas, not causal mediation.
- Report pooled temporal resolution/pooling sensitivity (ordered/native primary vs supporting global/native variants; M2 native-only caveat; UBM two 8-s halves; Brain-OF latent pooling) and contextual/full-record dependence. Do not claim equal information content across pooling variants or that ordered bins isolate localized temporal mechanism.

## 5. Temporal autocorrelation and effective sample size (explicit assumptions)

- For each authorized scan/ROI target, prediction and residual time series (and optionally feature components), center the series and report sample autocorrelation `ρ̂(k)` for prespecified lags `k=1..K` (choose primary `K` from predeclared TR/hemodynamic horizon before P6-D outcomes; e.g. up to 10 TR =21 s or 20 TR; state exact `K` and sensitivity `K` values in P6-D freeze); no per-series tuning.
- **Primary ESS estimator (predeclared formula):** Bartlett/Newey-West tapered truncated-lag `τ_int = 1 + 2 Σ_{k=1..K} (1 − k/(K+1)) ρ̂(k)`; `ESS = T / max(1, clamp τ_int)` (state clamp only for unstable/negative cases and report both raw and clamped values). Secondary sensitivity: initial-positive-sequence truncated raw sum and alternate `K`; report `τ_int`, ESS, ESS/T by condition/ROI/participant and heterogeneity.
- **Assumptions/caveats:** approximate wide-sense stationarity within scan/support; predeclared centering/trend convention; finite max lag/taper kernel and sample-size bias; single-series autocorrelation ignores cross-ROI/cross-participant/cross-fold dependence; overlapping EEG windows and smoothed BOLD create dependence beyond estimated lags; ESS is a diagnostic approximation, not a validated count of independent observations and never rescales decisions/sample size or replaces participant-level reporting; nonstationarity/hemodynamic delay may bias estimates.

## 6. Training-universe, draw and composition sensitivity

- Report every primary/secondary/decomposition/diagnostic metric per training universe/fold (all four) and per allocation draw (12) with ranges/dispersion; four universes overlap discovery participants and are conditional fixed-fit summaries, not independent population replicates. Quantify whether interaction/decomposition direction is consistent across universes/draws and participant-level patterns; report leave-one-universe-out descriptive ranges where meaningful. Never select a favorable universe/draw for reporting.
- Leave-one-participant-out influence grids (recompute aggregate means without refitting models) are descriptive; any additional leave-one-training-participant-out refits or alternate universe compositions are new P6-D/P6-B1 prespecified analyses requiring separate resource authorization, not silent reuse of P6-B1 fitting budget.
- Tie universe/draw/ESS/geometry variability back to representation/preprocessing/regularization as descriptive hypotheses for controlled interventions.

## 7. Controlled feature-normalization and full-record preprocessing dependence (including UBM RobustScaler)

### 7.1 Normalization-access regimes after amendment A2

**Amendment A2 removes the frozen 64-frame off-support calibration intervention entirely and does not substitute the 52-frame alternative.** The proposal was infeasible/non-disjoint: 13/64 proposed 16-s raw windows overlapped the evaluated 501-frame support-window union; only 51/64 proposed frames were raw-window-disjoint; maximum raw-window-disjoint off-support count was 52; and every off-support frame sits within full-record 250→200 Hz resampling, full-record 0.5-Hz FIR context and (for UBM) full-record RobustScaler context. Therefore no strictly disjoint evaluation-EEG calibration subset exists within these 501-support scans. A genuine EEG-only calibration intervention requires separately authorized disjoint recording time/scan(s) outside scored outcomes and a fresh preprocessing-dependence audit.

Two regimes remain frozen for P6-D diagnostics; neither uses evaluation BOLD/targets, target variance/PCA or residuals against targets to fit feature scaling, and neither replaces the primary P6-B1 training-only baseline:

1. **Training-only baseline (primary, already P6-B1 Arm A):** per-feature mean/scale (and any PCA) fit only on allocated training observations of corresponding inner/outer fold; applied fixed to validation/evaluation. Evaluation-participant EEG =0 at scaling fit; evaluation BOLD=0.
2. **Full-record transductive evaluation-participant normalization (`transductive_full501`, explicitly non-deployable retrospective diagnostic):** fit per-feature mean/scale using all 501 support frames of the evaluation scan (EEG features only; includes scored frames; never evaluation BOLD/targets); apply to training/evaluation features and refit outer Ridge at the same frozen P6-B1 Arm A selected normalized α for that allocation (inner selection/α not redone in P6-D; explicitly labeled fixed-α sensitivity). Label as transductive non-deployable upper-bound-like access diagnostic; report exact information-access difference vs training-only baseline. Never adopt a 70% rule or treat normalization adjustments as causal proof; transductive normalization may exploit test-frame identity and has confounds.

For P6-D reporting, compare changes in common-reference NMSE, raw MSE, Pearson r, calibration/decomposition terms, interaction contrasts relative to C1, participant-level consistency, continuous effects/uncertainty. P6-D primary intervention scope (planning): six primary ordered 19-ch representations × B1440/B720 × N3/N9 × 4 folds × 12 draws = **1,152 transductive fixed-α outer fits** at frozen P6-B1 Arm A selected α. No calibration-frame feature extraction or calibration-arm refits are performed. Resource arithmetic is in `P6B0A_RESOURCE_LEDGER.json`/`.md`.

### 7.2 Full-record preprocessing and UBM RobustScaler dependence

- **General full-record dependence:** document/quantify that release 250→200 Hz resampling, 0.5-Hz zero-phase FIR high-pass (length 1321 samples≈6.605 s), native model filters, contextual attention and UBM full-record RobustScaler create receptive-field/information dependence beyond nominal 16-s input; synthetic impulse/truncation fixtures and descriptive feature/context sensitivity are reported (building on P6-A1 fixtures, no new primary preprocessing contract). No strict causal/isolated-window claim.
- **UBM RobustScaler sensitivity (predeclared non-primary diagnostic):** P6-B1 primary M1 uses official Processor full-record per-scan per-channel RobustScaler (median/IQR fit over full recording, clip ±20, float16 store) exactly as qualified. P6-D prespecifies one controlled diagnostic comparison, `UBM_fullrecord_vs_training_scaler`: on the same 15 authorized training scans/frames/support, reapply the official UBM encoder using an alternative **outer-training allocation-only scaler**—for each fold/allocation, per-channel median/IQR computed only from the exact allocated outer-training EEG segments after official filtering/scaling base, then applied to training and outer-held scans before official encoder with identical other preprocessing/clipping/precision—versus the official full-record scaler. Refit outer Ridge at frozen P6-B1 Arm A selected α for primary ordered UBM representation on B1440/B720, N3/N9, 4 folds/12 draws (**192 UBM-only configs**; reuse C1 reference predictions; evaluate UBM-vs-C1 interaction under both scaler regimes descriptively). This alternative scaler is **not** a replacement for qualified official Track A contract, is not used for P6-B1 primary claims, and does not claim deployability; it bounds sensitivity of conclusions to scan-level full-record normalization. UBM alternative feature extraction is bounded in the resource ledger (≤1 A6000 GPU-hour; no new checkpoint/payload) and requires separate P6-D authorization and fresh technical verification.
- **Preprocessing-matched Track B:** full Track B common-release preprocessing is not qualified for UBM (smoke only) and is not run as a P6-B1/P6-D primary replacement; any future Track B qualification is a separate stage with fresh protocol/resources.

## 8. Zero-variance/degenerate cases, prohibited interpretations and P6-D pre-execution checklist

- **Features:** deterministic zero-variance rule (center zero/scale1) and counts; drop/report zero-variance PCA directions; no silent imputation or target-derived values. **Predictions/targets:** constant prediction `σ_p=0` sets ρ=0 and `A²=0, U=σ_y², B²=b²` with identity closure/flag; target ROI variance `≤1e-12` fails closed in primary scoring; diagnostic decomposition of constant target only if explicitly flagged, not normalized as meaningful NMSE. **Covariance/subspace:** zero eigenvalues/rank deficiency reported; canonical correlations undefined for zero subspaces marked null; no arbitrary regularization beyond stated floor.
- **Autocorrelation:** constant series ρ̂=0 flagged; ESS undefined/infinite reported as constant/degenerate, never converted silently to N.
- **Prohibited:** no causal claims from descriptive correlations/associations; only predeclared controlled interventions with explicit access assumptions support bounded statements. No unmatched CKA/RSA; no arbitrary 70% threshold; no retroactive modification/rescoring of P5-B1 or historical configs/results/predictions; no development/exposed-test access; no selection of favorable universes/draws/ROIs/α/PCA/pooling/normalization regimes; no silent preprocessing change.
- **P6-D readiness checklist:** fresh config/protocol/feature/prediction/target/source/model/precision receipts; exact decomposition identities/aggregation closure; reference-variance invariance; synthetic autocorrelation/ESS fixtures; zero-variance/degenerate fixtures; transductive information-access labeling with no target use; UBM alternative-scaler implementation/technical verification and role guards; resource caps/ledger; all prespecified diagnostics reported regardless of outcome; independent verification and public-safe closeout. **P6-D is NOT AUTHORIZED; stop after P6-B0-A.**
