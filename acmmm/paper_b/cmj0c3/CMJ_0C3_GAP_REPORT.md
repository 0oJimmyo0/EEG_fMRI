# CMJ-0C3-P Gap Report — Unresolved Scientific Decisions Requiring Researcher Approval

**Stage:** CMJ-0C3-P — Structured Cross-Modal Reliability Qualification (preparation only)
**Status:** `DRAFT_PROPOSAL_NOT_FROZEN_AWAITING_RESEARCHER_APPROVAL`
**Companion:** `CMJ_0C3_PROTOCOL_PROPOSAL.json` / `.md`
**Execution gate:** No CMJ-0C3-E execution, real-data feature extraction, predictor refitting, validation scoring, dev_test/sealed access, backbone retraining, online adaptation, SIGReg, CMJ-JEPA-TTA or CMJ-0M/CMJ-1 work is authorized until the researcher resolves the decisions below and approves a separately frozen protocol.

## 1. Summary

- **12 unresolved decisions**, all marked `UNRESOLVED_PENDING_RESEARCHER_APPROVAL` in `CMJ_0C3_PROTOCOL_PROPOSAL.json`.
- Proposed defaults exist for execution planning only; **none is silently adopted**.
- Proposed execution total condition count: **59** (8 existing CMJ-0B + 51 proposed new conditions: 3 channel-permutation, 16 temporal-desynchronization, 8 same-subject epoch-substitution, 12 gradual gain-drift, 12 band-limited interference).
- Preparation remains documentation/public-artifact inspection/verification only: GPU **0**, dataset acquisition **0**, CPU ≤ **0.5 core-h**, no real-data extraction/refit/scoring.

## 2. Unresolved decisions

### CORR-PERM-01 — Channel permutation operator, applicability and severities
- **Status:** `UNRESOLVED_PENDING_RESEARCHER_APPROVAL`
- **Proposed default:** EEG and EOG only (EMG/ECG have 1 channel; not fabricated). Three conditions: EEG `single_swap`, EEG `full_derangement`, EOG `single_swap` (EOG `full_derangement` equals swap and is not duplicated). Recording-persistent deterministic non-identity channel index permutation from `sha_seed("cmj0c3_channel_perm_v1|{subject_id}|{modality}|{severity}")` PCG64; pooled quality indicators invariant by construction.
- **Alternatives:** single swap only; cyclic shift/random per-epoch rewire; different severity grid; explicitly state EMG/ECG channel permutation as inapplicable rather than identity.
- **Why unresolved:** determines condition count, whether quality baseline has any signal and whether the test isolates channel-identity loss from other changes.

### CORR-DESYNC-01 — Temporal desynchronization operator, sign and lag grid
- **Status:** `UNRESOLVED_PENDING_RESEARCHER_APPROVAL`
- **Proposed default:** All four modalities × signed lags `τ ∈ {-300, -100, +100, +300}` samples at 100 Hz (±1 s, ±3 s; 16 conditions), implemented as circular roll along each 3000-sample epoch: `x'[n,c,t]=x[n,c,(t-τ) mod 3000]`, persisted for selected modality. Exact per-epoch sample-multiset/PSD-magnitude preservation; wrap-boundary `line_length` change accounted for.
- **Alternatives:** whole-recording shift with zero padding/edge replication; fractional-sample interpolation or clock-drift ramp; positive lags only; fewer severity levels; lag at embedding rather than raw signal.
- **Why unresolved:** circular roll vs padding controls boundary artifacts and marginal invariance; sign/severity grid controls compute and whether encoder translation invariance masks small lags.

### CORR-EPOCH-01 — Same-subject epoch substitution severity and masked-epoch semantics
- **Status:** `UNRESOLVED_PENDING_RESEARCHER_APPROVAL`
- **Proposed default:** All four modalities × `p ∈ {0.5, 1.0}` (8 conditions). Deterministic same-subject, same-modality epoch derangement from `sha_seed("cmj0c3_epoch_sub_v1|{subject_id}|{modality}")` PCG64 with no fixed points. `p=1.0`: all epochs substituted; exact epoch-pool/quality-multiset permutation. `p=0.5`: exact subset `ceil(0.5n)` substituted; corrupted-epoch mask marks only substituted epochs; unsubstituted epochs bitwise clean and treated as clean negatives/diagnostics.
- **Alternatives:** cyclic epoch offset `k=64` instead of random derangement; only full derangement; partial severity different fraction; restricted within-stage substitution; drop partial severity to avoid mixed clean/corrupted stream.
- **Why unresolved:** partial conditions introduce mixed clean/corrupted epochs requiring mask semantics; offset vs random permutation changes temporal structure and expected detectability.

### CORR-GAIN-01 — Gradual gain drift parameterization, sign and clipping
- **Status:** `UNRESOLVED_PENDING_RESEARCHER_APPROVAL`
- **Proposed default:** All four modalities × `δ ∈ {0.10, 0.25, 0.50}` (12 conditions); recording-level linear ramp `g_e=1+δ(e+0.5)/N` for `e=0..N-1`, so every epoch has strictly nonzero drift; pure multiplicative scaling, no clipping.
- **Alternatives:** within-epoch ramp; centered bidirectional drift; negative-drift direction; add clipping to `[-20,20]`; lower/more severities.
- **Why unresolved:** drift slope/parameterization/sign and clipping change quality indicators and detectability; positive-only drift limits generalization claims.

### CORR-BAND-01 — Band-limited interference synthesis, band and amplitude normalization
- **Status:** `UNRESOLVED_PENDING_RESEARCHER_APPROVAL`
- **Proposed default:** All four modalities × `α ∈ {0.5, 1.0, 2.0}` (12 conditions). Per subject/modality PCG64 noise shape `(n_epochs,C_mod,3000)`, seed `sha_seed("cmj0c3_band_interference_v1|{subject_id}|{modality}")`; per epoch/channel ideal FFT mask `[20,30]` Hz (zero DC/Nyquist), inverse real, subtract mean, rescale each epoch/channel to RMS `α·σ_fit[modality,channel]` where `σ_fit` is fit-role source clean channel population std (source-only); add no clipping.
- **Alternatives:** per-modality physiological bands or line-noise-like band; narrowband sinusoid vs band-limited Gaussian; global vs per-epoch amplitude normalization; clipping.
- **Why unresolved:** band/amplitude choices affect both quality and encoder detectability and realism; single default band cannot be assumed universally appropriate.

### MATCH-FPR-01 — Matched false-positive calibration scheme and target α
- **Status:** `UNRESOLVED_PENDING_RESEARCHER_APPROVAL`
- **Proposed default:** For each seed/arm `p`, per-modality calibration clean weighted 0.95 quantile `q_{p,m}` (participant-equal epoch weights) normalizes `R_{p,m}=E_{p,m}/q_{p,m}`. Policy threshold `c_p` is source-calibrate clean weighted quantile of `D_p=max_m R_{p,m}` chosen so participant-equal-weighted clean rejection equals `α=0.05` primary (`α=0.01` sensitivity); strict `>` trigger; canonical argmax tie; realized validation clean FPR reported.
- **Alternatives:** pooled-epoch quantile (CMJ-0C2 historical style); per-participant conformal thresholds; direct calibration on a separate source split; different α values; threshold on each modality independently and union bound.
- **Why unresolved:** weighting/quantile baseline/target α materially affect matched comparisons; CMJ-0C2 observed clean FP 9.44% for residual_ridge at nominal per-modality p99 shows pooled thresholds can miscalibrate under participant heterogeneity.

### PAIR-GRAPH-01 — Pairwise predictor directionality and node aggregation
- **Status:** `UNRESOLVED_PENDING_RESEARCHER_APPROVAL`
- **Proposed default:** 12 directed pairwise ridge predictors (`i←j` for all `i≠j`), fit-only standardization, shared existing λ grid and select rule; diagonal calibrate residual standardization; edge statistic `e_{i←j}=RMS` standardized residual; node evidence `E_2,m=max` over 6 incident directed edges; shared normalization/threshold via `MATCH-FPR-01`.
- **Alternatives:** 6 undirected symmetric pairwise models; mean/sum/log-sum/cycle-consistency node aggregation; per-edge tail probability/Mahalanobis edge score; only strongly coupled pairs.
- **Why unresolved:** directionality and aggregation change contamination patterns, tail dependence and compute; max is transparent but may overweight noisy tails.

### ATTR-DICT-01 — Joint attribution dictionary construction
- **Status:** `UNRESOLVED_PENDING_RESEARCHER_APPROVAL`
- **Proposed default:** Analytic affine dictionary `D=[D_1,D_2,D_3,D_4]` from frozen pairwise ridge weights: `+δ_k` on target-`k` blocks and `-A_{i←k}δ_k` on donor-`k` blocks, zero elsewhere; primary uses **no synthetic corruption supervision**; mandatory rank/singular-value/conditioning and common-mode null-space diagnostics.
- **Alternatives:** empirical/calibration covariance templates; source-synthetic-supervised dictionary estimation (explicitly supervised, alters scope); nonlinear Jacobian dictionaries at operating points; regularized low-rank dictionary.
- **Why unresolved:** dictionary determines identifiability and compute; analytic default can be rank-deficient/ill-conditioned or miss nonlinear encoder responses; supervised alternatives change scientific claims.

### ATTR-SOLVE-01 — Block-sparse solver, λ/support rule, covariance whitening and attribution evidence
- **Status:** `UNRESOLVED_PENDING_RESEARCHER_APPROVAL`
- **Proposed default:** Block group lasso over four modality blocks on calibrate-role diagonally standardized residuals; predeclared λ chosen from source-calibrate clean block-gradient max clean quantile (no validation/synthetic supervision); `E_3,m` = fitted block norm/contribution; single-fault primary with multi-block active-rate diagnostics; mandatory covariance/shrinkage sensitivities.
- **Alternatives:** exhaustive block support over 15 nonempty subsets with BIC/GLRT; block-sparse Bayesian learning with intra-block correlation; shrinkage/full covariance whitening or robust loss; square-root group lasso; nonnegative attribution; constraints to handle common-mode null space.
- **Why unresolved:** estimator, λ/support rule, whitening and high-dimensional identifiability choices can change localization and false positives; they must be frozen before execution and never tuned on validation.

### FUSE-01 — Quality + consistency/joint fusion rule
- **Status:** `UNRESOLVED_PENDING_RESEARCHER_APPROVAL`
- **Proposed default:** Per-modality max of normalized evidence ratios for C4/C5: `R_m=max(R_0,m,R_2,m)` or `max(R_0,m,R_3,m)`; identical fusion rule for C4 and C5; shared source-only threshold calibration.
- **Alternatives:** calibrated weighted sum/product/log-likelihood; decision-level quality-first consistency fallback; feature concatenation into a supervised meta-detector (adds supervision); Bayesian model averaging.
- **Why unresolved:** fusion rule affects dependence of clean tails and apparent incremental value of consistency over quality; max is simple/transparent but not necessarily optimal.

### GATE-01 — Scientific gate thresholds, suite definitions and primary policy
- **Status:** `UNRESOLVED_PENDING_RESEARCHER_APPROVAL`
- **Proposed default:** Proposed exploratory gates D3/L3/I3/E3/S3 in proposal §5 with Q = 27 quality-insensitive conditions (channel permutation + desync + epoch substitution); thresholds AUROC 0.80, matched-FPR TPR gain 0.10 with CI lower >0, localization mean 0.80 and modality-family mean 0.70, I3 incremental gains 0.10 and C3-over-C2 0.05 diagnostic, recovery gain 0.03, clean deficit 0.01, loss 0.02; primary C5; all conditions/arms reported; no confirmatory multiplicity claims.
- **Alternatives:** different thresholds; per-condition instead of family-mean localization; require C3 over C2 explicitly; different α or CI method; different primary structured policy.
- **Why unresolved:** gates encode utility thresholds/trade-offs and must be approved before validation and not changed post hoc.

### RIDGEGRID-01 — Source-only ridge-grid expansion scope and timing
- **Status:** `UNRESOLVED_PENDING_RESEARCHER_APPROVAL`
- **Proposed default:** Separate source-only ridge-grid expansion substudy beyond `λ=1000` (e.g., `{3000,10000,30000,100000,1000000}`) using fit/select/calibrate roles only; not used in main C0–C5 reliability comparisons; separately frozen before any validation evaluation.
- **Alternatives:** no expansion (retain audit only); expand after main reliability closeout; expand for C1/C2 only with explicit confounding report.
- **Why unresolved:** historical boundary selection (`12/12 λ=1000`) is scientifically unresolved, but integrating expansion into reliability comparisons would confound predictor regularization with reliability mechanism; scope/timing need approval.

## 3. Researcher approval checklist

- [ ] Approve or amend **all 12** decisions above (no decision is implicitly approved by this report).
- [ ] Confirm primary structured policy **C5** and comparator/ablation roles C0–C4 (quality-guided ridge as strongest internal baseline; independent 3-to-1 residual ranking retired as primary mechanism).
- [ ] Confirm condition count **59** and severity grids, or approve reductions; confirm p=0.5 substitution mask semantics and signed desync lags.
- [ ] Confirm source-only matched-FPR calibration rule (`MATCH-FPR-01`) and target α values; confirm no validation tuning.
- [ ] Confirm dictionary/solver defaults vs alternatives, and mandatory identifiability/conditioning diagnostics.
- [ ] Approve proposed exploratory gates D3/L3/I3/E3/S3 or supply revised thresholds.
- [ ] Confirm ridge-grid expansion is separate (`RIDGEGRID-01`) and does not enter C0–C5 reliability comparisons.
- [ ] Authorize a separately frozen CMJ-0C3-E protocol/code/fixture freeze and preparation of execution scripts; then profile-first with explicit progression gates within proposed caps (2 concurrent A6000 GPUs, ≤2 h GPU, ≤8 core-h CPU, ≤2 GB storage, zero acquisition).
- [ ] Confirm stop state: no execution, external data access, dev_test/sealed access, retraining, online adaptation, SIGReg, CM-JEPA-TTA, CMJ-0M or CMJ-1 until approval.

## 4. Preparation resource accounting and proposed execution budget

- **Preparation (CMJ-0C3-P):** documentation/public-file inspection, literature verification and verification script only; **GPU 0 h**, **dataset acquisition 0 B**, CPU conservative accounting **0.10 core-h** (≤0.5 cap), public artifacts under `acmmm/paper_b/cmj0c3/` < 1 MB; no real-data extraction/refit/scoring. Exact accounting/hashes in `CMJ_0C3_PREPARATION_VERIFICATION.json`.
- **Proposed CMJ-0C3-E caps:** 2 concurrent RTX A6000 GPUs max; aggregate GPU ≤2.0 h; CPU ≤8.0 core-h; storage ≤2.0 GB; acquisition 0.
- **Pre-profile projection:** GPU 0.20 h (10% cap), CPU 3.0 core-h (37.5%), storage 800,000,000 B (40%), planned max concurrent GPUs 1. This is a planning estimate based on CMJ-0C2 profiling/closeout excluding expensive training; synthetic profiling on target hardware is mandatory before real-data extraction and execution must stop if projection exceeds 80% of any cap (GPU >1.60 h, CPU >6.40 core-h, storage >1.60 GB, concurrency >2). Dense corrupted embeddings are streamed rather than persisted; existing frozen checkpoints/read-only source embeddings reused only after hash verification; no acquisition.

## 5. Open scientific and methodological risk notes

1. **Identifiability is not guaranteed by pairwise consistency.** Ideal difference predictors have common-mode null space (`rank ≤ 3d` for four modalities); asymmetric learned predictors may remove exact nullity but can remain ill-conditioned. Multi-fault attribution can be non-unique even when single-fault signatures are distinguishable.
2. **Physiological disagreement and calibration shift.** Clean residuals may be heavy-tailed, autocorrelated and participant-dependent; CMJ-0C2 clean FP reached 9.44% for residual_ridge. New matched-FPR calibration and clean-preservation gates must be judged using realized validation clean FPR, not nominal thresholds.
3. **Quality shortcuts.** Quality C0 detects dropout and most noise near-perfectly and likely detects gain drift/band interference; channel permutation/desync/epoch substitution are designed to be near-invariant for pooled quality so incremental consistency value can be tested. Negligible quality signal is a feature of the design, not proof of reliability.
4. **Predictor boundary/conditioning.** All 12 CMJ-0C2 ridge predictors selected λ=1000 at grid boundary, and raw standardized weight condition numbers range up to ~25,739. Separate ridge-grid expansion is required to avoid confounding; C2/C3 must report dictionary/residual covariance conditioning/support stability.
5. **Partial-substitution and drift-position heterogeneity.** p=0.5 substitution creates mixed clean/corrupted epochs; gain drift severity varies by epoch position. Clear per-epoch masks/labels and reporting by condition/position are required; no post hoc pooling that hides heterogeneity.
6. **Novelty/preemption risk.** Structured residual design, pairwise consistency, block-sparse inversion/MultiTaskLasso-style group sparsity, sensor desync studies, missing-modality robust fusion and cross-modal reconstruction fault detection are established; no algorithm-level novelty is claimed. A publishable contribution would require rigorous domain evidence (or informative negative/identifiability results) under matched-FPR controls and physiological-like corruptions.
7. **Execution transparency.** Any failed verification/invariance checkpoint must stop execution, preserve logs privately, be root-caused and re-frozen/replayed; public artifacts must never contain private features/predictions/labels/checkpoints/credentials.
8. **Stop state.** CMJ-0C3-E, CMJ-0M and CMJ-1 remain uninitiated pending researcher approval.
