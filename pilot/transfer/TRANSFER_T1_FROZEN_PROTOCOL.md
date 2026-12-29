# T1-P — Frozen target-processing protocol (preparation only)

## Status and scope

This document freezes a candidate empirical analysis of **post-acquisition processing sensitivity** for stored release-direct NeuroBOLT BOLD targets. It does not describe scanner interventions, HRF manipulation, independent acquisition systems, or a new method. T0's scientific decision is accepted for protocol preparation; ICML positioning remains paused. Real-data execution still requires separate authorization.

T1 asks whether the participant-held-out ranking and incremental value of fixed EEG representations change when the same stored target trajectories receive prespecified zero-phase low-pass operators. It does not establish that any observed effect is neural-specific.

## Cohort and access contract

Use the versioned NeuroBOLT release `dcec0d2c7fb2e8902b54f5b0245e847667937ea4`, training role only: 12 participants, 15 scans, 8,505 initially aligned positions, 567 frames/scan, TR 2.1 s, and ordered release-direct DiFuMo-64 target arrays. The five previously exposed development participants cannot guide model or operator choices. The five locked participants remain inaccessible. The dataset-role manifest SHA-256 carried from P0 is `dc542c4fd490ddb9304e3060a8611cabe709d2770369dbe9fcfdd4e1dc9bc120`.

Before any future array read, a separately reviewed loader must enforce the training scan allowlist and validate each cache's source, feature-family identity, participant/scan association, frame order, ROI ordering, shape and checksums. The current implementation accepts already-loaded synthetic `Scan` records only. It has no cache loader and its CLI rejects a real-data mode.

## Operators and common support

The four conditions are identity, 0.15 Hz, 0.10 Hz and 0.05 Hz. At TR 2.1 s, `fs=1/2.1` Hz and `Nyquist=fs/2`. Each nonidentity operator uses the exact NeuroBOLT released-code convention: fifth-order low-pass Butterworth transfer-function coefficients (`output='ba'` default) and SciPy forward-backward `filtfilt`, independently over each complete scan along time. The released source is `dataset_maker/get_datasets.py` at official NeuroBOLT commit `b51b966516a9b0c0a87e6ee6a7b997101a443394` (the same call appears in two dataset paths). The T1 implementation retains BA coefficients; it does not replace them with SOS. The SciPy call uses `axis=0`, with `padtype='odd'`, default `padlen=None`, and `method='pad'`.

The 0.15-Hz setting is code-grounded. The 0.10- and 0.05-Hz settings are processing stress tests and are not asserted to represent canonical HRFs, physiological filters, a scanner, or a physical measurement change. No paper-native runwise normalization is applied. All target scaling is training-fold only.

The edge guard is outcome-blind: a synthetic 12,001-sample centered impulse is filtered at each cutoff; radius is the greatest distance with response magnitude above `1e-3` of the peak, plus one sample. The measured radii were 0, 18, 18 and 32 frames for identity, 0.15, 0.10 and 0.05 Hz; the common guard is 33. Intersecting this with nonwrapping ±30-TR support gives zero-based frame indices **33 through 533 inclusive**, 501 frames/scan, or 7,515 total supported scan positions. Filtering is completed per scan before selecting support; there is no concatenation across scans or participants.

## Folds and features

Carry forward the exact P0 participant grouping rule: sort the 12 training participant keys, then `numpy.random.default_rng(42).permutation`, split the permutation into four consecutive groups of three, and use each group once as outer held-out participants. This provenance is `pilot/p0/guard.py::folds`; the same code is mirrored in the T1 preparation implementation. The existing P0 role-manifest digest is above. Seal and verify the exact private scan-to-fold manifest before real execution; do not commit participant identifiers.

Each outer fold has nine fitting participants and three held-out participants. Hyperparameter selection uses nine inner leave-one-participant-out splits over those nine outer-training participants. All feature scaling, target means/variances, candidate selection and final fit are learned without the outer held-out participants. Participant scores average multiple scans within participant first and then weight participants equally.

The frozen matrix is F1 band power; F2 covariance; F3 band power + covariance; F4 one random CBraMod initialization; F5 pretrained CBraMod; F6 pretrained LaBraM; F7 band power + covariance + pretrained CBraMod; and F8 band power + covariance + random CBraMod. F8 is included because the existing verified cache registry supports all training scans for this family. Its one random initialization is a limited control, not a seed distribution. There is no random LaBraM family. Use only the verified historical feature families; do not regenerate features.

Single blocks use ordinary multi-output Ridge. Multi-block arms use official Himalaya banded Ridge. Every block receives an independent `StandardScaler` fit on the current training fold. The normalized alpha grid is `logspace(-7, 3, 11)` with `alpha = normalized_alpha × number_of_training_frames`. Banded ridge uses 64 deterministic simplex candidates from Himalaya's `generate_dirichlet_samples`, concentration cycle `[0.1, 1.0]`, seed `20261214`; each candidate weights standardized block `j` by `sqrt(gamma_j)`. Select one global gamma vector and one alpha by mean participant, then ROI, inner normalized MSE. This scalar global selection is an explicit project protocol using the official Himalaya low-level random-search solver and Ridge refit; it is not a claim to reproduce the target-specific default of every Himalaya estimator. Ties follow the implementation's deterministic first gamma-major/alpha-minor candidate ordering. The banded models have a larger candidate space than ordinary Ridge, which is reported as a search-budget difference.

## Prediction pathways and controls

For each representation and each nonidentity `Q`:

1. **Direct:** tune and fit on `QY`, predict the held-out complete scan, and score against `QY`.
2. **Native-fit then filter:** select and fit once on native `Y`; predict each complete held-out scan; apply `Q` to the full predicted trajectory; score `Q(prediction)` against `QY`.
3. **Fixed-native-hyperparameter sensitivity:** fit `QY` using alpha/gamma selected against native `Y` without retuning; score against `QY`.

The direct and postprediction pathways use identical evaluation frames and the same Q-specific training-fold ROI mean and variance. The synthetic regression suite verifies Q-specific normalization and exact identity-helper parity. These pathways are ordinary controls, not novel methods.

The temporal control is aligned training followed by evaluation with EEG features read at `t-30` or `t+30` TR (±63 s), with no circular wrap and identical common target frames. This is evaluation-time shifting only; shifted-training/shifted-evaluation is not part of this protocol. It is not equivalent to condition-matched but separately acquired EEG-fMRI. The baseline predictor is the outer-training target ROI mean under the relevant Q. A held-out scan mean is omitted; if a later reviewed design adds it, it must be called a retrospective oracle and never used for selection.

## Endpoints and frozen contrasts

For each held-out scan and ROI, compute ordinary MSE on the 501-frame common support. Divide by that ROI's variance estimated from the corresponding outer-training targets under the same Q. Average ROIs, average scans within each participant, and then average participants. No held-out target mean/variance enters this denominator. Near-zero or invalid training-variance ROI is a hard error; do not silently drop it.

Primary interaction: compare F1 band power and F5 pretrained CBraMod at identity and 0.05 Hz. Define

`DID = (NMSE_band,0.05 − NMSE_CBraMod,0.05) − (NMSE_band,0 − NMSE_CBraMod,0)`.

The practical screen is `abs(DID) >= 0.02`; it is not a significance threshold. One prespecified primary contrast is reported without a multiple-testing adjustment because no hypothesis-test family is defined. All remaining comparisons are descriptive secondary analyses; no unadjusted secondary p-values or significance claims will be produced. Report participant-level paired effects and a 10,000-draw descriptive participant bootstrap (seed `20261214`), explicitly noting the 12-cluster sample and dependence among cross-validation fits.

Secondary screens are: F7 versus the inner-selected best of F1/F2/F3 (at least 2% relative normalized-MSE reduction and improvement for at least 9/12 participants); direct Q fitting versus native-fit-then-filter (at least 2% relative reduction); F5 versus F4; F6 versus the inner-selected conventional reference; and alignment versus both shifts. The full F1-F8 by four-operator profile is reported regardless of screen outcome. No outer-held-out result selects a feature family, operator or hyperparameter.

Report raw and normalized MSE, RMSE, ROI-mean Pearson correlation, R² against held-out scan ROI means and separately against outer-training ROI means, target/residual/prediction variance, bias, residual spectral energy in fixed frequency bins, selected hyperparameters, and participant-level effects. ROIs and overlapping windows are not independent inferential samples. Effect magnitudes are separate from uncertainty.

## Decisions and limits

T1 can support only a cohort- and stored-target-processing-specific empirical statement. A change in representation ranking after smoothing may follow from target variance or residual-spectrum changes; it does not identify a biological mechanism, show that simultaneous recording is necessary, or imply physical measurement-operator adaptation. One cohort, 12 participant clusters, one random encoder seed, and fixed historical caches limit generalization.

Exact machine-readable values and implementation pins are in `TRANSFER_T1_CONFIG.json`. The preparation runner is intentionally synthetic-only. No signal/cache arrays, checkpoints, development targets, locked data, or real-data jobs were used in T1-P.

## T1-R protocol clarifications (frozen before scientific fitting)

1. **Native timing controls:** add the same nonwrapping ±30-TR evaluation shifts for Q0 as for filtered targets. They reuse the already selected/refit native model and Q0 outer-training normalization. For Q≠0, shifts reuse the direct Q-target model. These remain evaluation-time controls, not shifted-training arms.
2. **Fusion/direct-fit screening:** screening uses the ratio of participant-macro normalized MSEs, `G=(macro_reference_NMSE−macro_candidate_NMSE)/macro_reference_NMSE`. The mean of participant-specific relative changes is reported separately as descriptive. A nonfinite or nonpositive reference is a hard error. F7 is screened only at Q0 and Q0.05; direct target fitting is screened only at Q0.05. Other cutoff/family contrasts are descriptive. The primary native-versus-Q0.05 F1/F5 difference-in-differences remains unchanged.
3. **Endpoint completeness:** every real endpoint must contain exactly the 12 authorized participants and 15 scans, with one prediction per scan, from the four frozen participant-held-out folds; predictions must represent 501 common-support frames × 64 ordered ROIs. Missing, duplicate, unexpected or mismatched records invalidate that endpoint. Scan metrics are averaged within participant before equal participant weighting.
4. **Multi-scan integration:** synthetic integration uses 12 anonymous participant groups and 15 scans, including three participants with two scans. All scans from a participant stay in one outer/inner fold. The tests verify scan-macro within participant and participant-macro across participants.
5. **Secondary hierarchy:** the only positive secondary screens are F7 versus the foldwise inner-selected conventional reference at Q0/Q0.05 and direct-Q0.05 versus native-fit-then-filter. F5/F4, F6/conventional, other cutoffs and timing profiles are descriptive. No outer held-out outcomes select a family or cutoff.

6. **Private archive and replay:** fold predictions are stored as compressed numeric NPZ plus JSON metadata (no pickle/executable objects), written atomically and immutably. Complete-scan predictions retain all 567 rows, while the scoring verifier enforces the 501-row common support (zero-based 33–533). Shifted controls store their 501 evaluated rows and exact frame indices. Fold state becomes complete only after independent transformation, train-only normalization, metric, candidate-selection and endpoint replay passes. Resume requires an exact code/config/cache/fold identity and rejects temporary, partial, stale or mismatched archives.
7. **Execution remains separately authorized:** the production launcher requires a fresh readiness receipt saying GO and a private T1-E authorization bound to current config and source digests; it also enforces the CPU-only Slurm envelope and cumulative eight-CPU-hour reservation ledger. T1-R does not create that authorization or open a scientific fit.
6. **Himalaya score semantics:** the pinned implementation adds `log(alpha) × 1e-10` during its own alpha-selection helper. Since T1 needs a complete gamma × alpha × ROI raw-MSE score tensor and globally selects one alpha/gamma, the reference path calls the official solver at each scalar alpha and removes this internal tie slope before candidate comparison. The protocol's gamma-major/alpha-minor first-minimum tie rule then applies. A source-equivalent SVD reuse path is allowed only with candidate-score, selected-hyperparameter and prediction parity against the official reference.

The private loader validates the sealed P0 role-manifest digest, split roles, P0 feature-identity receipts, cache hashes, authorized roots, scan/family identities, frame/trigger alignment, ROI order and source-context binding before opening authorized training arrays. It writes only private run manifests beneath `.work`. No development or locked-test arrays are part of this contract.
