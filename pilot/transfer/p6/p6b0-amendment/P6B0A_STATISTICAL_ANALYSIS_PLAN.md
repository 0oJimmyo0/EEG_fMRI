# P6-B0-A — Amended Prospective Statistical Analysis Plan (Versioned Amendment A1)

Status: **approved versioned amendment to the frozen P6-B0 statistical analysis plan; planning/readiness only; P6-B1/C/D/P7 NOT AUTHORIZED.** Companion to `P6B0A_FROZEN_CONFIG.json` (schema `p6b0a-frozen-config-v1`), `P6B0A_RESEARCH_PLAN.md`, `P6B0A_MECHANISTIC_ANALYSIS_PLAN.md`, `P6B0A_RESOURCE_LEDGER.json`/`.md` and the unchanged P6-B0 allocation manifest `pilot/transfer/p6/p6b0/P6B0_ALLOCATION_MANIFEST.json` (SHA-256 `692ff8d12b58274d1e4c2ac905ab1c0bd8f951e79edae36676e0f6f7ae44215b`). P6-B0 and P6-B0-R artifacts remain byte-identical. No real feature extraction, target decoding, scientific fitting/scoring, GPU job, payload or checkpoint operation was performed in P6-B0-A. This plan supersedes the P6-B0 SAP primary-inference/progression language only as specified by researcher-approved amendment A1; all primary design/endpoint/readout/missing-data rules remain unchanged.

## 1. Analysis units and dependence hierarchy

- **Biological/inferential unit:** the **12 discovery participants** (training-role NeuroBOLT cohort). Each participant is outer-held in exactly one of four participant-disjoint folds (`fold_seed=42`); each participant contributes one participant-level interaction value per contrast after averaging evaluation scan(s) and 12 allocation draws.
- **Repeated/nested measurements — never independent participants:** the four outer folds/training universes (overlapping 9-participant fit sets; each pair shares six participants and each participant trains in three folds), 12 allocation draws per fold, scans within participant, 64 DiFuMo ROIs, 501 temporal frames, overlapping EEG windows, `N=3/6/9` allocations, **five prespecified random-control seeds `[11,23,47,89,137]` in P6-C** (repeated initialization controls, not participants), representation families/controls. Folds, draws, ROIs, frames, random seeds and overlapping windows are not treated as independent sample-size units and are never used to inflate `n`.
- **Dependence caveat (amended A1):** the 12 participant-level interactions share four outer models/folds and overlapping 9-participant training universes; they are not independent per-participant replicates. Exact `2^12` sign-flip enumeration is arithmetically exact conditional on an assumed joint sign-invariant null but is not statistically justified under shared-fold/overlapping-universe dependence. Correlated-null simulations reported in `pilot/transfer/p6/p6b0-review/P6B0R_STATISTICAL_VALIDITY_AUDIT.md` show severe potential nominal-0.05 inflation under positive within-fold correlation (`ρ=0.5`: single `0.131`/Holm `0.279`; `ρ=0.8`: `0.173`/`0.482`; `ρ=0.95`: `0.199`/`0.601`; `ρ=0`: `0.0494`/`0.0412`). Formal significance/FWER gates are therefore removed from the primary decision rule; no confirmatory, guaranteed-FWER-control or causal inference is claimed.
- **Temporal dependence:** overlapping 16-s windows (2.1-s TR step), full-record filters/resampling and smoothed BOLD create temporal autocorrelation; ESS diagnostics contextualize nominal budgets only and never rescale decisions or count effective participants (mechanistic plan §5).

## 2. Primary contrasts, amended decision rule and multiplicity diagnostics

### 2.1 Primary contrast family (all 10 retained)

For non-reference representation families `r ∈ {C2,F1,F2,M1,M2}` (reference `C1` band power) and primary budgets `b ∈ {1440,720}`:

`I_r(b) = G_r(b) − G_C1(b)`, where `G_r(b) = NMSE_r(b,N3) − NMSE_r(b,N9)`.

All **10 primary contrast cells** `I_{r,b}` are prespecified, reported and interpreted regardless of outcome. Negative `I_r(b)` means a smaller diversity benefit for representation family `r` relative to C1 band power under bundled frozen pipelines; it is not by itself evidence of better absolute prediction and is not a causal effect.

### 2.2 Revised primary classification rule (`DISCOVERY_COHORT_SUPPORTED_EXPLORATORY` per representation)

Formal significance tests and multiplicity/FWER gates are **removed** from the supported-claim and progression rules. A non-reference representation `r ∈ {C2,F1,F2,M1,M2}` receives the label **`DISCOVERY_COHORT_SUPPORTED_EXPLORATORY`** under assumption-conditional exploratory discovery-cohort analysis if and only if **all five** binding criteria hold simultaneously:

| Criterion | Exact rule | Boundary behavior |
|---|---|---|
| C1. B1440 magnitude | `I_r(1440) ≤ −0.01` | Exactly `−0.01` passes; `−0.009999` fails; use full-precision float64 stored values with no rounding tolerance |
| C2. B720 direction | `I_r(720) < 0` | Strictly negative passes; exactly `0.0` fails; report magnitude and uncertainty |
| C3. Participant consistency at B1440 | At least **9/12** participant-level `I_{p,r}(1440)` values are **strictly negative** | `9/12` passes; `8/12` fails; exactly zero is not negative |
| C4. Outer-fold consistency at B1440 | All **four** outer-fold mean interactions at B1440 are **strictly negative** | Each outer fold averages scans and 12 draws per held participant first, then averages its three held participants equally; any fold mean `≥0` fails |
| C5. Technical integrity | No technical invalidation affecting integrity of the discovery-cohort primary evaluation for representation `r` | Any technical invalidation reports `TECHNICAL_INVALID_OR_BLOCKED` and withholds the supported label |

- **Classification scope:** the supported label is assigned **per representation `r`** (jointly requiring the B1440 and B720 criteria above). All 10 contrast cells `(r,b)` remain reported with effect sizes, participant vectors, fold means and diagnostics.
- **Exhaustive labels:** `DISCOVERY_COHORT_SUPPORTED_EXPLORATORY`; `NOT_DISCOVERY_COHORT_SUPPORTED_EXPLORATORY` (otherwise, with optional descriptive subdescriptors such as directional-but-inconsistent, mixed/weak or opposite/zero, which never alter the label); `TECHNICAL_INVALID_OR_BLOCKED` for technical invalidation. Classification evaluation order is technical invalidation first, then all four quantitative criteria jointly.
- **Technical invalidation triggers (fail closed):** missing/unplanned prespecified cell; role/partition/allowlist violation or development/exposed-test access; stale/missing/invalid config/code/source/checkpoint/environment/feature/target/allocation/receipt hash or role receipt; cache/feature identity/shape/dtype/dimension/channel/support/nonfinite failure; reference-variance leakage or counterfactual fit/selection/PCA/prediction change; unresolved allocation/readout ambiguity, nonfinite prediction/metric/df/alpha failure or independent verification failure.
- **No post-hoc rescue:** all prespecified sensitivity/control analyses (Arm H historical grid, Arm C fixed effective-df, PCA64/128, global/native pooling, 26ch bridge, alpha-boundary/df diagnostics, normalization diagnostics) are reported separately and can never rescue, alter or upgrade classification. If evidence is present only at an extreme alpha boundary without interior/sensitivity support, report that limitation explicitly. No outcome-based retuning, no manual override, no undisclosed sweep.

### 2.3 Retained assumption-conditional sign-flip/Holm diagnostics (not gates)

Exact one-sided and two-sided sign-flip diagnostics enumerating all `2^12=4096` sign assignments on the 12 participant interactions and Holm-Bonferroni step-down values across the 10 primary contrasts are **retained only as explicitly labeled assumption-conditional exploratory diagnostics**, not as significance tests, confirmatory p-values, FWER-controlled results, classification gates or progression gates.

- Diagnostics report all 10 unadjusted and Holm-adjusted values together (never selective claims) with the exact dependence caveat and correlated-null miscalibration warning above. They may be archived/exploratory; omitting them from decision rules is mandatory, reporting is permitted for transparency.
- **Do not describe Holm values as FWER-controlled/confirmatory or use any `p≤0.05` threshold in the supported label or progression decision.**
- Two-sided sign-flip, paired-t 95% CI (`df=11`) and participant bootstrap percentile intervals (10,000 resamples, seed `20261222`) remain descriptive only with explicit assumptions; they are not confirmatory criteria.

### 2.4 Secondary, supporting and control analyses

- **Supporting N=6 allocation sensitivity:** pairwise contrasts `G_r^{3−6}(b)=NMSE_r(b,N3)−NMSE_r(b,N6)`, `G_r^{6−9}(b)=NMSE_r(b,N6)−NMSE_r(b,N9)`, `I_r^{pair}=G_r^{pair}−G_C1^{pair}` at B1440/B720/B360; descriptive/supporting only, no rescue.
- **Supporting budget B=360:** same G/I formulas for N3 vs N9 at B360; supporting sensitivity only; cannot rescue/replace B1440/B720 classification.
- **Readout/control arms:** Arm H historical-grid sensitivity, Arm C fixed effective df `rho=0.01`, training-only PCA controls ranks 64/128, supporting global/native pooling variants, separate historical 26-channel bridge C1/C2/F1/F2; all prespecified separate/secondary descriptive analyses, no confirmatory claims and no promotion/rescue.
- **P6-C random controls (separate, NOT AUTHORIZED):** F1/F2 five seeds `[11,23,47,89,137]` architecture-matched arms; participant-level aggregation first; seeds are not biological replicates and never yield `n=60` p-values; report all seeds/negative results. No pretraining-specific claim for M1/M2; no four-architecture random-control claim while F3/F4 blocked.
- **Failure/technical branch:** any technical invalidation triggers `TECHNICAL_INVALID_OR_BLOCKED`, preserved/reported; no outcome-based exclusion/replacement/retuning.

## 3. Primary endpoint, secondary metrics and aggregation rules (unchanged from P6-B0)

### 3.1 Primary metric

For fold `u`, outer-held participant `p`, held training-role scans `S_p`, representation family `r_fam`, budget `b`, participant count `N∈{3,6,9}`, draw `d`, arm/control `a`, ROI `k=1..64`, and support frames `t=1..501`:

```
MSE_{p,s,r_fam,b,N,d,a,k} = (1/501) Σ_{t=1..501} (y_{s,k,t} − ŷ_{p,s,r_fam,b,N,d,a,k,t})²
NMSE_{p,s,r_fam,b,N,d,a} = (1/64) Σ_{k=1..64} MSE_{p,s,r_fam,b,N,d,a,k} / Var_{u(p),k}
NMSE_{p,r_fam,b,N,a} = (1/|S_p|) Σ_{s∈S_p} [ (1/12) Σ_{d=1..12} NMSE_{p,s,r_fam,b,N,d,a} ]
NMSE_{r_fam,b,N,a} = (1/12) Σ_{p=1..12} NMSE_{p,r_fam,b,N,a}
G_r(b) = NMSE_{r,b,N3} − NMSE_{r,b,N9}
I_r(b) = G_r(b) − G_C1(b)
```

- `Var_{u,k}` is the **training-only common reference ROI variance** computed once per fold from full 501-frame support targets of all scans of the nine outer-fit participants of universe `u` (aligned 567-frame sequence support row indices `33..533` inclusive = underlying frame labels `41..541`, 501 frames). The same denominator is used for every representation/budget/N/draw/arm/seed/control/evaluation scan within fold `u`; it never uses evaluation target variance, participant self-variance, or any fitting/scaling/selection input. Perturbing it must not change fits/selected alpha/df/PCA or predictions.
- Averaging order is fixed: ROI macro within scan → scans macro within participant (equal scan weight regardless of one/two scans) → draws macro (equal 12 draws) → participant macro (equal 12 outer-held participants, each held once). Do not weight participants by scan count.
- Per-participant interactions `I_{p,r}(b)` use participant condition NMSEs (already scan/draw averaged); mean over 12 participants equals `I_r(b)` up to floating roundoff.
- `G` sign: positive means N9 lower NMSE than N3; negative means N3 lower. `I` sign: preserved historical P5 convention `I_r=G_r−G_C1`.

### 3.2 Secondary metrics (all reported separately)

- **Raw MSE:** `mean_roi(mean_t((y−ŷ)²))` per scan, averaged scans/participants identically; no common-reference normalization.
- **Budget-local NMSE:** secondary diagnostic using per-fold ROI variance of exact allocated outer-within-fold fit frames for that `(budget,N,draw)` (condition-specific; not primary); never used for classification.
- **Pearson r:** per scan/ROI temporal Pearson correlation over 501 support frames; near-zero prediction variance `≤1e-24` sets `r=0` with `constant_prediction=True`; average scans within participant, then ROIs, then participants; target variance `≤1e-12` fails closed/flagged.
- **Evaluation-mean R²:** per scan/ROI `1−SSE/Σ_t(y_t−mean_t(y))²`; near-constant target variance `≤1e-12` fails closed/flagged; training-mean R² only with explicit label separately.
- **Bias and prediction variance:** participant/ROI macro mean bias `mean(ŷ−y)` and `var(ŷ,ddof=0)`, plus target variance/residual variance summaries.
- **Absolute allocation benefit:** `NMSE_r(b,N3)−NMSE_r(b,N9)` by representation; report separately, never conflated with interaction I.
- **Alpha/df/boundary/ranking:** selected normalized alpha exact distribution, quantiles; boundary-hit counts/rates at lower `1e-7`, historical upper `1e3`, intermediate `1e4`, extended upper `1e5`, interior, by representation/budget/N/arm; achieved `α_actual`, effective df, `df/n_fit`; descriptive rankings/reversal counts (not causal).

## 4. Participant-level uncertainty, training-universe variability and diagnostics

- **Primary reporting:** all 10 contrasts with 12 participant-level interactions `I_{p,r}(b)`, sorted anonymized 12 values (no participant identifiers), mean/median/SD/range, negative count, leave-one-participant-out mean range, four outer-fold means and range, per-draw and per-ROI summaries. No participant/scan identifiers in public reports.
- **Sign-flip/Holm diagnostics:** exact one-sided/two-sided sign-flip and Holm step-down values reported for all 10 together only as assumption-conditional exploratory diagnostics; explicit caveat that the 12 interactions share four outer models/folds and overlapping training universes; never described as FWER-controlled/confirmatory and never used as classification/progression gates.
- **Descriptive intervals:** paired-t 95% CI (`df=11`, normal/iid participant caveat) and participant bootstrap percentile interval (10,000 resamples, seed `20261222`, descriptive only); never used as confirmatory criteria.
- **Training-universe variability:** report all four fold-specific interaction estimates and dispersion; overlapping universes are conditional fixed-fit summaries, not independent training replicates; do not compute population CIs from fold/draw/ROI pseudoreplication.
- **Draw/fold/ROI distributions:** report per-draw and per-fold ranges, per-ROI distributions and participant-level variability; repeated measures are never independent subjects.
- **No adequate-power or equivalence claim:** 12 participants and nested design may be underpowered; non-meeting of criteria does not prove absence/equivalence. Report effect sizes, participant/fold summaries and descriptive intervals regardless of outcome.

## 5. Sensitivity, matched complexity and PCA controls

- **Alpha-grid sensitivity:** primary Arm A extended 13-point grid; Arm H historical 11-point grid sensitivity reuses first 11 Arm A inner-curve points; report selected alpha and I under both; boundary saturation is reported and limits claims; no interactive grid expansion after outcomes.
- **Matched effective df:** Arm C fixed `rho=0.01` target outer df `14.4` (B1440), `7.2` (B720), `3.6` (B360) and inner targets `9.6/4.8/2.4`; 300-step monotone bisection on fitting-partition standardized feature singular values only; intercept excluded from df; report achieved vs target df error and normalized alpha; compare I across Arm A/Arm C and describe readout-complexity dependence without claiming a pure representation effect.
- **Temporal pooling sensitivity:** ordered/native primary vs supporting global/native variants (C1/C2/F1/F2/M1; M2 native-only); identical allocations/readout; report dependence on pooling/temporal resolution; no equal-capacity or isolated-mechanism claim; contextual attention/preprocessing span full window/full record.
- **Training-only PCA controls:** ranks 64/128 fit per inner fold on allocated inner-fit rows only and refit outer on allocated outer-training rows only; apply identically to six primary ordered families; report realized explained variance/rank cap and I under Arm A extended grid. PCA is an unsupervised data-dependent transform, not pure architecture control, not capacity-matched geometry proof, and not a mechanism isolation.
- **Historical 26-channel bridge:** separate C1/C2/F1/F2 analysis under historical 26ch qualified contracts; never mixed with 19ch results; descriptive montage/feature-dimension sensitivity only.
- **Random controls (P6-C, NOT AUTHORIZED):** F1/F2 seeds `[11,23,47,89,137]` architecture-matched fully random downstream encoders; pretrained-vs-random contrast at participant level after participant seed-mean aggregation; report all per-seed values/range/leave-one-seed-out and whether pretrained lies within random variation; no pretraining-specific claim for M1/M2; no assumption of pretraining advantage.

## 6. Calibration, decomposition, geometry, preprocessing and interpretation limits

- **MSE decomposition:** exact common-reference-normalized primary `MSE=B²+A²+U` (`B=bias`, `A=(σ_p−ρσ_y)`, `U=σ_y²(1−ρ²)`); diagnostic alternative `B²+S²+R` (`S=σ_p−σ_y`, `R=2σ_pσ_y(1−ρ)`); normalized by same `Var_{u,k}`; verify exact closure; both clearly labeled, not competing endpoints or causal mediation.
- **Calibration/MSE:** report calibration slope/intercept, variance ratios, bias, prediction/residual variance and relationship to decomposition terms; no arbitrary 70% calibration threshold.
- **Effective rank/geometry:** on fitting-partition standardized matrices compute singular values, participation ratio `PR=(Σλ)²/(Σλ²)`, entropy effective rank `exp(−Σq log q)`, rank saturation/variance thresholds, condition number/rank deficiency; report nominal dimension vs realized rank cap `min(d,n_fit)`; cross-participant covariance/subspace similarity with matched geometry/centering/scaling and stated subspace dimension `k`; **no unmatched CKA/RSA**; covariance/subspace similarity not causal proof or biological specificity.
- **Alpha boundary/df:** report boundary rates, near-tie gaps, achieved df, effective-df fraction and descriptive association with interaction/decomposition; no outcome-driven retuning.
- **Autocorrelation/ESS:** report sample autocorrelation, truncated-lag ESS estimator and sensitivity with stated assumptions; contextualizes temporal dependence, never rescales decisions or claims independent observations.
- **Training-universe/draw variability:** report all four universe/fold and 12 draw summaries; conditional fixed-fit variation, not population training uncertainty.
- **Full-record preprocessing/normalization dependence (amended A2):** document full-record 250→200 Hz resampling, 0.5-Hz FIR high-pass, model-native filters and UBM full-record RobustScaler; no strict causal/isolated-window claim. The infeasible 64-frame off-support calibration intervention is **removed entirely with no 52-frame substitute**; no strictly disjoint evaluation-EEG calibration subset exists within these 501-support scans (raw-window overlap and full-record/UBM dependence). P6-D retains only training-only baseline, explicitly labeled non-deployable `transductive_full501` retrospective diagnostic, and qualified non-primary `UBM_fullrecord_vs_training_scaler` sensitivity. None replaces primary Track A silently; Track B not qualified/not run.
- **Claim boundaries (amended A4):** primary contrasts compare bundled representation-family pipelines under frozen preprocessing/architecture/pooling/precision/readout contracts, not isolated causal architecture/pretraining/dimensionality/regularization/preprocessing effects. Preferred wording: “representation-family-dependent allocation interaction under bundled frozen pipelines”. Architecture-matched pretraining-specific claims are restricted to F1/F2 in separately authorized P6-C subject to technical qualification; no pretraining-specific claim for M1/M2, no four-architecture random-control claim while F3/F4 blocked. Preserve UBM overlap `UNKNOWN_INSUFFICIENT_DISCLOSURE`, Track B limitation, CC BY-NC weight terms, Brain-OF dataset-count discrepancy/deterministic fp32 deviation, F3/F4 blockers, P7-A1a `TECHNICAL_NO_GO` and all role/exposure boundaries. Results are same-cohort 12-participant discovery evidence only—no confirmation, replication, external validation, population generalization, causal or guaranteed-FWER claim. Mechanisms/associations are descriptive; report all negative/contradictory/technical-failure results.

## 7. Missing data, zero variance, technical failure, reporting and progression

- **Completeness:** every prespecified allocation/representation/arm/control cell must be present; missing cells/truncated support/nonfinite arrays fail closed. No post-outcome exclusion/replacement of participants/scans/frames/draws/ROIs. Technical invalid/blocked results are reported separately and are not scientific negative findings.
- **Zero-variance/degenerate features:** training-only zero-variance columns remain centered zero with unit scale and counts reported; rank-deficient/collinear designs handled by SVD Ridge with effective df/rank diagnostics; no arbitrary epsilon beyond standardized feature scale rule. Near-constant target ROI variance `≤1e-12` fails closed in primary scoring; constant prediction uses `r=0` with flag; all flags reported.
- **Reference invariance:** counterfactual perturbation of evaluator-only `Var_{u,k}` must leave fits/predictions/selected alpha/complexity/PCA unchanged (≤`1e-12` serialization tolerance) while scaling NMSE inversely; violation is technical failure.
- **Reporting:** all prespecified primary, secondary, supporting, sensitivity, control and random analyses reported regardless of outcome; full denominators; apply classification criteria transparently; public artifacts only aggregate/anonymized values with no participant/scan identifiers, raw arrays, individual predictions, private manifests/paths/hashes or credentials; all failures preserved privately.
- **Progression (amended A1):** after independent verification, if at least one representation meets `DISCOVERY_COHORT_SUPPORTED_EXPLORATORY` and is not solely attributable to an extreme alpha-boundary artifact after Arm H/Arm C/PCA/controls reporting, the discovery cohort may be described only as representation-family-dependent allocation interaction under bundled frozen pipelines within the 12-participant NeuroBOLT discovery cohort. A separate external-cohort protocol proposal may be prepared only after researcher review and explicit confirmation; never automatic; requires untouched independent data and new authorization; discovery results are never independent confirmation, replication or causal evidence. If no representation meets criteria or results are mixed/opposite/invalid, stop and report uncertainty/limitations; no undisclosed rescue sweep. **P6-B1/P6-C/P6-D/P7 are NOT AUTHORIZED; STOP after P6-B0-A.**
