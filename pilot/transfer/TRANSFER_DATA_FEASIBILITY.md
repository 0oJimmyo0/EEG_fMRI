# T0 — Data, cache, and compute feasibility

**Scope:** metadata and already-published artifact registries only. No raw signal array, model checkpoint, development target, or locked-test artifact was opened for this review. No new data, features, or jobs were created.

## Current cohort and target

The versioned NeuroBOLT release is `dcec0d2c7fb2e8902b54f5b0245e847667937ea4` and its official code is pinned locally at `b51b966516a9b0c0a87e6ee6a7b997101a443394`. The P0 dataset-QA report records 12 training participants / 15 scans / 8,505 aligned windows; five development participants / six scans / 3,402 windows; and five locked test participants / eight scans. T0/T1 must use training roles only. The locked test remains unavailable; development participants are already exposed and must not guide iterative T1 selection.

The release protocol uses 26 EEG channels, 200 Hz, 16-second windows, one aligned target every 2.1 seconds (TR), 567 retained frame/window positions per scan, and 64 ordered DiFuMo targets. Thus a scan contributes about 19.85 minutes of aligned target time. The release-direct target is the stored 64-ROI array; it is not raw scanner BOLD and P0 applied no additional target filter or normalization. The separate author/paper-native path applies a fifth-order zero-phase low-pass at 0.15 Hz and per-run/ROI mean subtraction plus 95th-percentile absolute-amplitude scaling. That per-run scaling uses each evaluated run’s target statistics and is retrospective. Do not conflate those targets or call them online prediction.

At TR 2.1 s the sampling frequency is approximately 0.476 Hz and Nyquist is approximately 0.238 Hz. A 0.15 Hz low-pass is therefore numerically representable and is grounded in NeuroBOLT’s released paper-native pipeline. The proposed 0.10 and 0.05 Hz cutoffs are stricter synthetic processing perturbations; no source found establishes them as separate physical scanner processes or canonical HRFs. Zero-phase offline filtering is noncausal, and edge transients must be excluded. These operators model **post-acquisition target-processing sensitivity**, not scanner physics, vascular coupling, or independent measurement systems.

## Verified artifact availability

The public [verified P0 registry](../p0/results/verified-baseline-registry.json) and [P0 report](../PRIMARY_COHORT_BASELINE_REPORT.md) identify model/source/cache checks. The [S1 report on the unmerged S0R/PR #2 branch](https://github.com/0oJimmyo0/EEG_fMRI/blob/codex/icml-s0r/pilot/icml_privileged/S1_RQ1_REPORT.md) documents the actual training-only families used in S1. Local metadata-only directory checks found the P0 output namespace at 75 MiB and S1 namespace at 309 MiB; these are measured directory sizes, not additional future storage requirements.

| Family | Training-cohort availability | Provenance / limitation |
|---|---|---|
| Pretrained CBraMod | Yes; 800 pooled dimensions per 567 windows for each of 15 training scans. | Official source revision `b9e961003214326972c567eff390e75b0287e32a`; P0 reports verified official checkpoint feature identity. Historical/corrected outputs are versioned; use only corrected P0 registry family. |
| Random CBraMod | Yes; matching 800-dimensional feature family on all training scans. | Corrected P0 replay uses one independently initialized official encoder consistently. This is one random initialization, not a random-seed distribution and not a random LaBraM control. |
| Pretrained LaBraM | Yes; 800 pooled dimensions per window. | Official revision `c431221e6cfd23dbfa9950e0180682fb322b0548`; F0.2 replay reports exact parity on 21 permitted training/development scans. Use only P0 Stage D feature family. |
| Band power | Yes, four-bin training features; used in P0 and S1. | P0/S1 extraction and alignment verified. S1 found band power alone better than band-plus-covariance in that nested training-only evaluation. |
| Covariance | Yes; S1 extracted for all 15 training scans, 1,404 features/window. | Four ordered temporal bins; Ledoit–Wolf covariance, regularized matrix logarithm and symmetric vectorization. Verified only within the declared S1 preprocessing/feature protocol. |
| Band power + covariance | Yes; S1 feature family, same samples. | S1 used common-alpha Ridge, not the planned block-specific/banded-ridge fusion. T1 must add banded ridge as a prespecified mandatory fusion control, not relabel S1. |
| Aligned target metadata | Yes; 15 training scans × 567 rows × 64 ordered ROIs, checksums and frame/trigger metadata are covered by the P0 source manifest. | No new signal loading is necessary to plan T1. Actual target transformations are not cached; they can be streamed from authorized training target arrays once separately approved. |

**Availability boundary:** This establishes availability from committed registries/reports plus metadata-only checks of the corresponding local run directories. It does not mean that this review opened/cache-verified each private tensor anew. S1’s prior independent audit is the current evidence. Do not regenerate these feature families merely to repeat T0.

## Does the current cache support T1?

**Mostly, as a one-dataset exploratory target-processing study.** All necessary representation families, conventional features, aligned target metadata, fixed participant groups, and a verified cohort target are represented in existing artifacts. The four-fold outer participant split can be carried forward. The pre-existing five development participants are not needed. The five locked test participants remain completely out of scope.

Limitations requiring an explicit decision before T1:

1. Only one random CBraMod initialization is present; there is no verified random LaBraM cache and no random-seed ensemble. The initial study can report a single matched random CBraMod reference only. Extending that control needs new authorized feature extraction.
2. The stored release-direct series is already normalized at release level; it is not an independent raw-BOLD pipeline. The known 0.15 Hz author target processing combines filtering with a run-specific normalization. If T1 is intended to isolate only a **linear temporal operator**, implement filtering separately from the non-linear per-run scale transform and hold target scaling to a training-only rule. A full paper-native result should be a distinct sensitivity arm.
3. The filters change residual spectrum and variance by design. Raw MSE across operator arms is not comparable. Use training-fit per-ROI scales or training-only normalized MSE inside each outer fold; do not standardize with held-out target statistics.
4. A transformed prediction (Q\hat{Y}) and a readout fit directly to (QY) are different controls. Both are needed to distinguish a representation-specific fitting effect from ordinary post-prediction composition.
5. Filtering is scanwise and offline; scan boundaries cannot be concatenated. Define an impulse-response/edge-settling guard before opening outcomes. For shift controls use nonwrapping within-scan offsets and the intersection of valid samples. The existing S1 ±30-TR support is 507 frames/scan before any additional low-pass edge trimming; exact T1 common support cannot be fixed without a synthetic filter specification and then verified on arrays.
6. Existing S1 controls show aligned predictions beat shifted controls, but not a pretrained-specific alignment advantage. T1 must not treat that earlier result as proof of neural specificity.

## Candidate intervention matrix (design proposal only)

| Operator | Interpretation | Status / caveat |
|---|---|---|
| (Q_0=I) | Release-direct stored target | Native reference condition. |
| (Q_{0.15}) | Offline zero-phase low-pass, 0.15 Hz | Grounded as a released-code/paper-native cutoff; a sensitivity transform when applied alone to release-direct targets. Not an acquisition change. |
| (Q_{0.10}) | Offline zero-phase low-pass, 0.10 Hz | Proposed stricter smoothing perturbation; not independently justified as a scanner or physiological process. |
| (Q_{0.05}) | Offline zero-phase low-pass, 0.05 Hz | Proposed aggressive smoothing perturbation; risks reducing effective temporal degrees of freedom. Use only if predeclared as a stress test. |
| Optional (Q_{2\times}) | Antialiased temporal integration/downsampling to 4.2 s target grid | More directly simulates lower sampling rate, but changes output sample count and paired support. Keep separate from the primary same-grid filter comparison; do not call it a true altered acquisition. Requires a distinct aggregation/alignment contract. |

The first four operators are nested and not independent interventions. Report their cutoffs as fixed sensitivity settings, not as evidence that the “measurement process” in general has been identified. Do not label any operator an HRF. rsHRF estimates/deconvolves HRFs; an arbitrary low-pass is not a substitute.

## T1 compute/storage estimate (not measured)

| Resource | Estimate | Basis and uncertainty |
|---|---:|---|
| GPU | 0 hours | Existing caches are intended; no encoder extraction or training. If missing/corrupt required features are found, stop and request a new scope rather than silently using GPU. |
| CPU | 2–8 allocated CPU-hours, 1–4 cores | Estimate for four outer folds, nested participant-grouped selection, multi-output linear readouts across the operator/model matrix, independent Ridge replay and verification. Himalaya/banded-ridge hyperparameter fitting may dominate; only a pilot timing would establish actual runtime. |
| Wall time | 1–4 hours at 2–4 cores | Estimate; depends on linear solver, candidate grid and caching of fold Gram/SVD terms. |
| Additional storage | 0.1–0.6 GiB | Estimate if transformed targets are streamed or kept as float32 and only fold-level predictions/aggregate results are written; private per-window predictions increase this. Hard cap should be set before a future run. |
| Existing relevant run directories | P0 75 MiB; S1 309 MiB | Measured with directory metadata in the root project `.work/runs`; no tensors were opened for this sizing check. |

The 2–8 CPU-hour and 0.1–0.6 GiB ranges are planning estimates, not a request or authorization. No T1 resource allocation is approved by T0.

## Feasibility decision

- **Technical:** sufficient verified training-only caches exist for a restricted readout sensitivity study; no new dataset or encoder feature generation is required for the available families.
- **Scientific:** target-operator changes can be tested computationally, but this cohort cannot establish physical acquisition-process effects or broad transferability.
- **Main blocker:** the current data support one cohort, one atlas, one random CBraMod seed, and post-hoc operator transformations. Independent confirmation across a true alternative acquisition process is not available from these artifacts.
- **Recommendation:** proceed only to a human-reviewed **T1 design freeze**, not execution. If reviewers require random LaBraM/multi-seed controls or multiple acquisition settings in T1, the current “reuse existing verified artifacts only” constraint is insufficient and should trigger a separate explicit data/feature-extraction authorization.
