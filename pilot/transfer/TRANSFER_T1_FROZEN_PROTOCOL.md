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
