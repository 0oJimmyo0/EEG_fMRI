# P6-B0 — Prospective Statistical Analysis Plan

Status: **frozen before P6-B1/C/D execution; P6-B1/C/D NOT AUTHORIZED.** Companion to `P6B0_FROZEN_CONFIG.json` (SHA-256 recorded in the verification receipt/manifest), `P6B0_RESEARCH_PLAN.md`, `P6B0_MECHANISTIC_ANALYSIS_PLAN.md` and `P6B0_ALLOCATION_MANIFEST.json`. No real participant-level feature extraction, target decoding, fitting or scoring is authorized or performed in P6-B0. This plan supersedes prior proposal-only readout notes for the new P6-B1/C/D protocol only; historical P5-B1/P5-B0/P4-B3 configs, results and one-shot state remain untouched.

## 1. Analysis units and dependence hierarchy

- **Biological/inferential unit:** the **12 discovery participants** (training-role NeuroBOLT cohort). Each participant is outer-held in exactly one of four participant-disjoint folds (`fold_seed=42`); each participant contributes one participant-level interaction value per contrast after averaging their evaluation scan(s) and 12 allocation draws.
- **Repeated/nested measurements — never independent participants:** the four outer folds/training universes (overlapping 9-participant fit sets), 12 allocation draws per fold, scans within participant, 64 DiFuMo ROIs, 501 temporal frames, overlapping EEG windows, `N=3/6/9` allocations, three random seeds? (five random seeds `[11,23,47,89,137]` in P6-C are repeated initialization controls, not participants), representation families/controls. Folds, draws, ROIs, frames, random seeds and overlapping windows are not treated as independent sample-size units and are never used to inflate `n`.
- **Uncertainty caveat:** outer folds share participants/training scans across training universes; participant-level paired interactions are the primary uncertainty units with an explicit symmetry/exchangeability assumption for exact sign-flip tests. We report training-universe/fold variability and draw/ROI variability descriptively; we do not claim folds/draws are independent replicates.
- **Temporal dependence:** overlapping 16-s windows (2.1-s TR step), full-record filters/resampling and smoothed BOLD create temporal autocorrelation; ESS diagnostics contextualize nominal budgets only, never rescale p-values or count effective participants (see mechanistic plan §5).

## 2. Primary versus secondary hypotheses and multiplicity control

### 2.1 Primary hypotheses (fixed family of 10)

For representation families `r ∈ {C2,F1,F2,M1,M2}` (reference `C1` band power) and primary budgets `b ∈ {1440,720}`:

`H_{r,b}: I_r(b) < 0`, where `G_r(b)=NMSE_r(b,N3)−NMSE_r(b,N9)` and `I_r(b)=G_r(b)−G_C1(b)`.

- Negative `I_r(b)` means a **smaller diversity benefit for representation `r` relative to band power C1**; it is not by itself evidence of better absolute prediction, and G/I are not causal effects.
- **Primary test statistic:** participant-level paired interaction mean across the 12 participants (`I_{p,r}(b)`), with exact one-sided sign-flip test enumerating all `2^12=4096` sign assignments. Under the null symmetry/exchangeability assumption, `p = (# sign-flipped participant-mean interactions ≤ observed mean)/4096` (observed included; ties conservative; minimum attainable `p=1/4096`). Two-sided exact sign-flip `p = (# |sign-flipped mean| ≥ |observed|)/4096` (minimum `2/4096`) is also reported as a sensitivity; the primary test uses the prespecified negative direction.
- **Multiplicity control:** Holm-Bonferroni step-down FWER `α=0.05` over the **10 primary hypotheses** (`5 non-reference representations × 2 primary budgets`). Report raw and adjusted p-values, ordered rejection sequence and complete 10-cell family regardless of outcome. Exact rational counts (not Monte Carlo) are used.
- **Practical magnitude:** `|I_r(b)| ≥ 0.01` (same historical practical threshold; not lowered).
- **Participant consistency:** at least `9/12` participant-level `I_{p,r}(b)` values negative for a supported claim. Also always report sorted anonymized 12 values, mean/median/SD/range and leave-one-participant-out mean range.
- **Supported primary contrast:** all of: `I_r(b)<0`, `|I_r(b)|≥0.01`, `≥9/12` participants negative, Holm-adjusted one-sided exact sign-flip `p≤0.05`. Any other result is labeled explicitly as directional/underpowered/mixed/opposite/not supported with estimates and intervals; no positive spin or rescue.

### 2.2 Secondary, supporting and control analyses (not confirmatory)

- **Supporting N=6 allocation sensitivity:** pairwise contrasts `G_r^{3−6}(b)=NMSE_r(b,N3)−NMSE_r(b,N6)`, `G_r^{6−9}(b)=NMSE_r(b,N6)−NMSE_r(b,N9)`, `I_r^{pair}=G_r^{pair}−G_C1^{pair}` at B1440/B720/B360; unadjusted exact p and intervals descriptive/supporting only.
- **Supporting budget B=360:** same primary G/I formulas for N3 vs N9 at B360; supporting sensitivity only, cannot rescue B1440/B720.
- **Readout/control arms:** Arm H historical-grid sensitivity, Arm C fixed effective df `rho=0.01`, training-only PCA controls ranks 64/128, supporting global/native pooling variants, historical 26-channel bridge C1/C2/F1/F2; all prespecified separate/secondary, unadjusted descriptive p-values and intervals; no promotion to confirmatory claims or selective multiplicity claims.
- **Random controls (P6-C):** F1/F2 five seeds `[11,23,47,89,137]` compare pretrained vs fully random architecture-matched arms with participant-level aggregation (participant seed mean first; per-seed ranges/SD/leave-one-seed-out descriptive). Seeds are not biological replicates and never yield `n=60` p-values; no seed selection; report all seeds/negative results.
- **Failure/technical branch:** missing/unplanned conditions, role leakage, stale receipt, invalid cache/feature identity, nonfinite output or unresolvable allocation/readout ambiguity triggers `TECHNICAL_INVALID_OR_BLOCKED`, preserved and reported; no outcome-based exclusion/replacement/retuning.

## 3. Primary endpoint, secondary metrics and aggregation rules

### 3.1 Primary metric

For fold `u`, outer-held participant `p`, their held training-role scans `S_p`, representation `r_fam`, budget `b`, participant count `N∈{3,6,9}`, draw `d`, arm/control `a`, ROI `k=1..64`, and support frames `t=1..501`:

```
MSE_{p,s,r_fam,b,N,d,a,k} = (1/501) Σ_{t=1..501} (y_{s,k,t} − ŷ_{p,s,r_fam,b,N,d,a,k,t})²
NMSE_{p,s,r_fam,b,N,d,a} = (1/64) Σ_{k=1..64} MSE_{p,s,r_fam,b,N,d,a,k} / Var_{u(p),k}
NMSE_{p,r_fam,b,N,a} = (1/|S_p|) Σ_{s∈S_p} [ (1/12) Σ_{d=1..12} NMSE_{p,s,r_fam,b,N,d,a} ]
NMSE_{r_fam,b,N,a} = (1/12) Σ_{p=1..12} NMSE_{p,r_fam,b,N,a}
G_r(b) = NMSE_{r,b,N3} − NMSE_{r,b,N9}
I_r(b) = G_r(b) − G_C1(b)
```

- `Var_{u,k}` is the **training-only common reference ROI variance** computed once per fold from full 501-frame support targets of all scans of the 9 outer-fit participants of universe `u`. The same denominator is used for every representation, budget, N, allocation draw, arm/control, seed and evaluation scan within fold `u`; it never uses evaluation target variance, participant self-variance, or any fitting/scaling/selection input. Perturbing it must not change fits/selected alpha/df/PCA or predictions.
- Averaging order is fixed: ROI macro within scan → scans macro within participant (equal scan weight regardless of one/two scans) → draws macro (equal 12 draws) → participant macro (equal 12 outer-held participants, each held once). Do not average scans/frames/ROIs equally across participants in a way that weights participants by scan count.
- Per-participant interactions `I_{p,r}(b)` use the participant condition NMSEs (already scan/draw averaged); mean over 12 participants equals `I_r(b)` up to floating roundoff.
- `G` sign: positive means N9 has lower NMSE than N3; negative means N3 lower NMSE. `I` sign: preserved historical P5 convention `I_r=G_r−G_C1`.

### 3.2 Secondary metrics definitions (all reported separately)

- **Raw MSE:** `mean_roi(mean_t((y−ŷ)²))` per scan, averaged scans/participants identically; no common-reference normalization.
- **Budget-local NMSE:** secondary diagnostic using per-fold ROI variance of the exact allocated outer-within-fold fit frames for that `(budget,N,draw)` (condition-specific; not primary); computed with the same formula but fit-segment target variance; never used for primary claims.
- **Pearson r:** per scan/ROI temporal Pearson correlation over 501 support frames; if prediction variance is exactly/near zero (`≤1e-24`) set `r=0` with `constant_prediction=True`; average equally over scans within participant, then ROIs, then participants. Target variance ≤`1e-12` fails closed/flagged.
- **Evaluation-mean R²:** per scan/ROI `1 − SSE / Σ_t(y_t−mean_t(y))²`; near-constant target variance (`≤1e-12`) fails closed/flagged; average participant/ROI macro. Training-mean R² may be reported only with explicit label separately.
- **Bias and prediction variance:** participant/ROI macro mean bias (`mean(ŷ−y)`) and prediction variance (`var(ŷ, ddof=0)`), plus target variance/residual var and per-participant/condition summaries.
- **Absolute allocation benefit:** `NMSE_r(b,N3)−NMSE_r(b,N9)` per representation (positive means N9 better); report separately, never conflated with interaction I.
- **Alpha/df/boundary/ranking:** selected normalized α exact distribution, median/mean/min/max/quantiles; boundary-hit counts/rates at lower `1e-7`, historical upper `1e3`, new `1e4`, extended upper `1e5`, interior, by representation/budget/N/arm/seed; achieved `α_actual`, effective df and `df/n_fit`; representation rankings at N3 and N9, mean-ranking reversal and per-participant reversal counts (descriptive, not causal).

## 4. Participant-level uncertainty, training-universe variability and intervals

- **Primary inference:** 12 participant-level interactions `I_{p,r}(b)`; report exact one-sided sign-flip p (primary family input), two-sided p, mean/median/SD/range, negative count, sorted anonymized vector in public report (no participant identifiers), leave-one-participant-out mean range.
- **Descriptive intervals:** paired-t 95% CI on participant-level values (`df=11`, normal/iid participant assumption caveat; not distribution-free proof) and participant bootstrap percentile interval (10,000 resamples, seed `20261222`, descriptive only; with `n=12` discrete bootstrap distribution; never used as a confirmatory criterion).
- **Training-universe variability:** report all four fold-specific interaction estimates (each based on its 9-participant training universe and three outer-held participants) and range/dispersion; universes overlap across training participants and are not independent training replicates. Do not compute population CIs from fold/draw/ROI pseudoreplication.
- **Draw/fold/ROI distributions:** report per-draw interaction range/median, per-fold interaction range, per-ROI distributions and participant-level variability. Draws and ROIs are repeated measures, not independent subjects.
- **No adequate-power or equivalence claim:** 12 participants and nested design may be underpowered for small interactions; non-significance does not prove absence/equivalence. Report effect sizes, exact p-values and intervals regardless of significance.
- **Exact sign-flip validity caveat:** exchangeability/symmetry of participant-level paired interactions is an assumption; overlapping training universes and same-cohort data may induce dependence/carryover. Exactness is conditional and not a causal or population-generalization claim.

## 5. Sensitivity, matched complexity and PCA controls

- **Alpha-grid sensitivity:** primary Arm A extended 13-point grid; Arm H historical 11-point grid sensitivity using same inner curves restricted to first11 alphas; report selected alpha and I under both; boundary saturation does not automatically invalidate but is reported and may limit claims (no interactive grid expansion after outcomes).
- **Matched effective df:** Arm C fixed `rho=0.01` target outer df `14.4` (B1440), `7.2` (B720), `3.6` (B360) and inner targets `9.6/4.8/2.4`; solve on fitting-partition standardized feature singular values only via 300-step monotone bisection; report achieved vs target df error and normalized alpha. Compare I across Arm A/Arm C; if Arm C differs substantially, describe readout-complexity dependence rather than claiming a representation-only effect.
- **Temporal pooling sensitivity:** ordered/native primary variants vs supporting global/native variants (C1/C2/F1/F2/M1; M2 native-only) on identical allocations and readout; report whether interaction depends on pooling/temporal resolution; no claim equal capacity or that pooled bins isolate temporal mechanisms; contextual attention/preprocessing span full window/full record.
- **Training-only PCA controls:** ranks 64 and128, fit per inner fold on allocated inner-fit rows only and refit outer on allocated outer-training rows only; apply identically to all six primary ordered feature families; report realized explained variance/rank cap and I under Arm A extended grid. PCA changes dimensions/rotation via unsupervised data-dependent transform; not a pure architecture control and not proof of geometry mechanism.
- **Historical 26-channel bridge:** separate C1/C2/F1/F2 analysis under historical 26ch qualified contracts; never mixed with 19ch results; report if montage/feature dimension changes conclusions descriptively.
- **Random controls (P6-C):** F1/F2 seeds `[11,23,47,89,137]` architecture-matched fully random downstream encoders; pretrained-vs-random interaction contrast at participant level, seeds averaged within participant first; report all per-seed values/range and whether pretrained lies within random variation; no pretraining advantage assumed.

## 6. Calibration, decomposition, geometry, preprocessing and interpretation limits

The prospective mechanistic analyses are frozen in `P6B0_MECHANISTIC_ANALYSIS_PLAN.md` and summarized here for reporting requirements:

- **MSE decomposition:** exact common-reference-normalized MSE decomposition primary `MSE=B²+A²+U` with `B=bias`, `A=(σ_p−ρσ_y)`, `U=σ_y²(1−ρ²)`; diagnostic alternative `B²+S²+R` with `S=σ_p−σ_y`, `R=2σ_pσ_y(1−ρ)`; normalized by same `Var_{u,k}`; verify exact closure; report both labeled, not competing endpoints; no causal mediation claims.
- **Calibration/MSE:** report calibration slope/intercept/variance ratios, bias, prediction variance, residual variance and relationship to decomposition terms; no arbitrary 70% calibration threshold.
- **Effective rank/geometry:** on fitting-partition standardized matrices compute singular values, participation ratio `PR=(Σλ)²/(Σλ²)`, entropy effective rank `exp(−Σq log q)`, rank saturation/variance thresholds, condition number/rank deficiency; report nominal dimension vs realized rank cap `min(d,n_fit)`; cross-participant covariance/subspace similarity with matched geometry/centering/scaling and stated subspace dimension `k`; **no unmatched CKA/RSA**; covariance/subspace similarity not causal proof or biological specificity.
- **Alpha boundary/df:** report boundary rates, near-tie gaps, achieved df, effective-df fraction, and association with interaction/decomposition descriptively; no outcome-driven retuning.
- **Autocorrelation/ESS:** report sample autocorrelation, truncated-lag ESS estimator and sensitivity with stated assumptions; contextualizes temporal dependence, does not rescale p-values or claim independent observations.
- **Training-universe/draw variability:** report all four universe/fold and 12 draw summaries; conditional fixed-fit variation, not population training uncertainty.
- **Full-record preprocessing/normalization dependence:** document full-record resampling (250→200 Hz), 0.5-Hz FIR high-pass, model-native filters and UBM full-record RobustScaler; no strict causal/isolated-window claim; UBM RobustScaler is explicit model-native property in primary Track A. P6-D prespecifies controlled normalization-access intervention regressions (training-only baseline, disjoint EEG-only calibration, full-record transductive diagnostic) and UBM RobustScaler sensitivity diagnostic; none is used to replace primary Track A results silently.
- **Distinguishing architecture, pretraining, dimensionality, regularization and context:** report these as separate factors/contrasts (C1/C2 conventional vs F1/F2 pretrained vs M1 multimodal vs M2; random F1/F2 seeds; Arm C df; PCA dimensions; ordered vs global pooling; preprocessing Track A contracts) with explicit confounding/limitations. Do not claim that one factor is isolated unless a controlled intervention/architecture-matched comparison supports that bounded statement.

## 7. Missing data, zero variance, technical failure and reporting rules

- **Completeness:** every prespecified allocation/representation/arm cell must be present; missing cells/truncated support/nonfinite arrays fail closed. No post-outcome exclusion/replacement of participants/scans/frames/draws/ROIs. Technical invalid/blocked results are reported separately and are not scientific negative findings.
- **Zero-variance/degenerate features:** training-only zero-variance columns remain centered zero with unit scale and counts reported; rank-deficient/collinear designs handled by SVD Ridge with effective df/rank diagnostics; no arbitrary epsilon beyond standardized feature scale rule. Near-constant target ROI variance `≤1e-12` fails closed in primary scoring; constant predictions use `r=0` convention and decomposition identity handling as stated; all flags reported.
- **Reference invariance:** counterfactual perturbation of evaluator-only `Var_{u,k}` must leave fits/predictions/selected alpha/complexity/PCA unchanged to exact/tolerance; violation is technical failure.
- **Reporting:** all prespecified primary, secondary, supporting, sensitivity, control and random analyses reported regardless of outcome; all conditions/tables full denominators; public artifacts contain only aggregate/anonymized values, no participant/scan IDs, raw arrays, predictions, private manifests/hashes or credentials; all failures/failed attempts preserved privately.
- **Stop/progression:** P6-B1 must stop and report exact defect on technical invalidation; otherwise after independent verification apply §2.1 supported rule and progression criteria in research plan §7. No automatic P6-C/P6-D/P7 execution; external-cohort claims require separate authorization and untouched independent data.
