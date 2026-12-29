# T0 — Proposed research plan and decision gate

## Research question

**Primary candidate:** In participant-held-out continuous EEG-to-fMRI prediction, does the relative predictive utility of fixed pretrained EEG representations versus matched conventional EEG feature families change under prespecified transformations of the BOLD target?

This is deliberately narrower than “measurement-process-conditioned transferability.” The available experiment applies transformations to already processed BOLD time series. It does not intervene on scanner acquisition, HRF, vascular physiology, target modality, or true observation physics. The old privileged-fMRI downstream-supervision direction remains **paused**, and GCPRA remains **retired**; neither is revived by this plan.

## T0 audit record

| Item | Result |
|---|---|
| Latest fetched `origin/main` | `85cec5b2b77a33c682c8f6bb3d4de833e271431b` |
| Latest draft PR #2 head observed | `a6db786bd81c854b03a350ee5a65cdf8f5ed8800`, open/draft and unmerged; S1 and S2D-FIT details were reviewed from its local S0R branch. |
| ACM MM worktree | `codex/acmmm-mm11` at `487581777609fbbf5e5c6dc2b96a9e64df45ecc0`; README/positioning describes latent geometry, view selection, alignment and retrieval. |
| Official model clones found locally | NeuroBOLT `b51b966516a9b0c0a87e6ee6a7b997101a443394`; UnEBOLT `09a382897b85820854ddd4e47a1f851fa43d32d9`; LaBraM `c431221e6cfd23dbfa9950e0180682fb322b0548`; CBraMod `b9e961003214326972c567eff390e75b0287e32a` (local clone has uncommitted modifications); MARBLE `28ae2ab16585f7a0cd57fcc961952661cce3e1d6`. |
| Access | No locked-test arrays opened; no development targets used for this review; no signal arrays, checkpoints, or dataset files loaded. |
| Jobs / installation / download | None. |

`origin/main` contains the final S2D research PAUSE. The unmerged PR #2 branch contains S1 report/config/results and the S2D-FIT candidate matrix. Those results were preserved and are summarized in [the evidence table](TRANSFER_RESEARCH_PLAN.md#historical-evidence). No branch was merged. The original main worktree was dirty before this review; documents were prepared in the isolated `codex/t0-transfer` worktree, not over existing work.

## Historical evidence (non-comparable outcomes stay separate)

| Experiment stratum | Data/target/model status | Result that can be cited internally | Interpretation boundary |
|---|---|---|---|
| Four-participant calibration bridges | One authorized four-person draw; mix of paper-native scalar Thalamus and release-direct/joint-ROI comparisons in different arms. | Prior reports document exploratory fitting/smokes and target-specific outcomes. | Different target dimensionality and normalization, exposure and model recipe prevent ranking these correlations against P0 or publication numbers. Some runs were smoke/partial training, not complete faithful replication. |
| Full 12-participant training partition, cross-validated frozen-feature readouts (S1) | 12 participants/15 scans/8,505 windows; release-direct DiFuMo64; OOF participant-grouped folds; pretrained CBraMod, pretrained LaBraM, one random CBraMod, band power, covariance, fusion. | Primary band+cov vs +pretrained CBraMod participant-macro MSE 0.963183 → 0.955942 (0.75% gain), only 7/12 participants improved; threshold 2% and ≥9/12 failed. Band power alone MSE 0.936312; pretrained CBraMod alone 0.933241. Aligned outputs beat ±30-TR shifts, but pretrained fusion was worse than band+cov under both shift controls. | Training-only held-out participants from one cohort, not independent test or downstream EEG utility. Existing S1 used a common-alpha concatenated Ridge; future fusion needs banded ridge. Preserve S1 unchanged. |
| Full 12-participant fit and five-participant development cohort (P0) | One final refit of release-direct 64-ROI; complete-scan development scoring after grouped train calibration; 12 train/15 scans, five dev/six scans, five test/eight scans locked. | Verified registry: development participant-macro MSE/r — band power .9264/.2816, LaBraM .9241/.2763, pretrained CBraMod .9063/.2991, corrected random CBraMod .9272/.2599. | Development cohort previously exposed; model selection/claim use restricted. These do not estimate training-cohort generalization and cannot be iterated on in T1. |
| GCPRA synthetic feasibility (M0) | CPU synthetic study of group-cross-fitted predictive reliability alignment; no EEG/fMRI data. | Small gains over pooled shrinkage, not consistent across group-rotation/nuisance settings; the tested mechanism changed coordinatewise gating and group-risk simultaneously, lacked a matched pooled diagonal control, and risk-scaling/parity evidence was incomplete. | Retired because no defensible advantage over simpler controls or rigorous method-level novelty was established. Preserve negative results; do not rerun or revive. |
| Paper-native NeuroBOLT bridge / scaling diagnostic | Original official NeuroBOLT architecture/training engine; Thalamus target with paper-native run preprocessing; four-person bridge and a 12-person authorized training-partition diagnostic; dev cohort reused; no locked split. | Reports contain separate aggregate results and recipe/training records; scaling diagnostic completed under prior explicit approval. | Scalar Thalamus and joint 64-ROI release-direct tasks are not comparable. Original paper test split is blocked by participant lock. Not evidence for measurement-operator interaction or downstream fMRI supervision. |
| Supervised CBraMod / UnEBOLT | Official or minimal patched model training on project-matched split; protocols and targets differ by report. | Preserve in baseline reports; P0 registry reports remain reference for frozen-feature matched task. | Training/fine-tuning and frozen ridge are different model strata. No pooled cross-model “winner” should combine them. |
| ISRUC frozen classifier diagnostic | 70 train/15 historical validation participants; cached features; 15 historical test participants inaccessible. | S2D-FIT found selected participant-macro BA: pretrained CBraMod .6505, random .5808, band power .6381, covariance .4080, band+cov .6666. | All pretrained candidates and 3/4 random-CBraMod candidates did not converge at fixed SAGA 250 iterations. Cache source/units/channel/raw-label alignment remain unresolved. Exploratory validation only; no ranking or inference. |
| Privileged fMRI → EEG downstream adaptation (old ICML S3) | Planned but not executed. | **No direct result.** S1 only predicted BOLD from EEG; ISRUC did not use paired fMRI supervision. | Do not claim this hypothesis failed or succeeded. It remains paused and outside this redirection. |

For full detail, refer to the [P0 registry](../p0/results/verified-baseline-registry.json), [S1 report on PR #2](https://github.com/0oJimmyo0/EEG_fMRI/blob/codex/icml-s0r/pilot/icml_privileged/S1_RQ1_REPORT.md), [S2D-FIT report on PR #2](https://github.com/0oJimmyo0/EEG_fMRI/blob/codex/icml-s0r/pilot/S2D_FIT_COMPLETION_REPORT.md), and existing baseline reports. P0’s development scores and S1’s training-heldout scores are not directly comparable. Historical invalid P0 random v1 output remains superseded by corrected v2; it is not re-used here.

The privileged-fMRI direction was paused after S1 missed its prespecified incremental BOLD-predictability screen (0.75% vs 2%, 7/12 vs 9/12) and downstream feasibility remained weak: ISRUC cache lineage was unresolved and the frozen FM candidate fits did not converge; ERP CORE had failed its predeclared retention gate. S3 was never run. These facts motivate the pause but do **not** establish that training-time fMRI supervision has no downstream value. The GCPRA synthetic direction was retired for the distinct reasons summarized above; neither prior direction is part of T1.

## Proposed minimal T1 matrix (design only)

### Cohort, features and folds

- NeuroBOLT training role only: 12 participants, 15 scans, 8,505 originally aligned windows; 64 release-direct DiFuMo targets. No development/test participants.
- Reuse verified pretrained CBraMod, one random CBraMod initialization, pretrained LaBraM, band power, and covariance. No extraction or checkpoint load is in this T0 authorization. A random LaBraM cache and random-seed ensemble are missing; do not imply those controls exist.
- Four fixed participant-grouped outer folds, each with three held-out participants, yield one out-of-fold prediction per training participant. Hyperparameter tuning, feature scaling, target scaling, band aggregation/fusion weighting, and readout fit occur only inside the outer-training participants using inner participant-grouped folds.
- Every operator and model uses identical scan/frame support. Filter each scan independently. No filtering across participant or scan boundaries. The support is the intersection of the preregistered filter edge guard and nonwrapping temporal-shift support. Determine and seal exact frame indices before looking at T1 outcomes.

### Operator and predictor arms

| Component | Frozen proposal |
|---|---|
| Target operators | (I), 0.15-Hz low-pass, 0.10-Hz low-pass, 0.05-Hz low-pass on stored release-direct BOLD. The 0.15 setting is grounded in NeuroBOLT released code. The 0.10/0.05 settings are sensitivity stress tests, not physiological HRFs or alternative scanners. Apply a fixed, documented zero-phase filter independently within each scan and trim common edge support. |
| Representation arms | Band power; covariance; band+cov with Himalaya banded ridge; pretrained CBraMod; random CBraMod; pretrained LaBraM. Pretrained/random comparison is single-random-seed CBraMod only. Also consider a banded-ridge combination of conventional features plus pretrained encoder as a secondary question, but do not make this the primary interaction. |
| Postprediction controls | Fit on identity targets, then apply the same (Q) to each complete-scan predicted trajectory. Compare this composition (Q\hat Y_I) against direct fitting to (QY). Also include training mean and static/run-mean reference. |
| Timing/spectral controls | Nonwrapping ±30-TR (±63 s) EEG/BOLD correspondence control on the same common support; report a target-spectrum-only/static predictor. Do not use circular roll or scan-boundary wrap. Controls test timing sensitivity and shared slow state, not neural specificity or nonsimultaneous-acquisition equivalence. |
| Fusion control | Banded ridge, with each block separately scaled within training folds and a predeclared simplex/grid or Himalaya solver budget. Same search budget and fold structure for all feature families. Common-alpha concatenation may be retained only as an explicitly weaker historical baseline. |

### Primary test and reporting

- **Primary outcome:** participant-macro training-normalized MSE, computed on complete held-out scans, per operator. For each ROI/operator, normalization scale is estimated using only outer-training participants (e.g., training variance or a fixed robust scale); no held-out target mean, variance, or per-run normalization enters fitting or score normalization.
- **Primary interaction:** paired difference-in-differences in normalized MSE between pretrained CBraMod and band-power reference across the predeclared operator conditions. Use the operator×representation interaction in a repeated-measures model or equivalent participant-cluster permutation/bootstrap; do not treat frames, ROIs, or windows as independent replicates.
- **Secondary:** LaBraM vs band power; random CBraMod vs pretrained CBraMod; covariance and banded-ridge conventional controls; Pearson correlation, RMSE, both train-reference and held-out-scan-reference R² with definitions stated, per-participant effects, prediction/target variance, bias, spectral residual plots and edge sensitivity.
- **Uncertainty:** participant-level paired bootstrap/permutation over 12 outer-held-out participants; display all participant points and interval width. With 12 clusters, intervals may be too wide to support a stable interaction; do not compensate by window-level pseudo-replication.
- **Multiple comparisons:** one primary contrast and one prespecified interaction test; remaining operator/model comparisons are secondary and multiplicity-aware. Do not select the “best” cutoff after seeing these outcomes.

### Interpretation controls

Four low-pass cutoffs are nested, and changing (Q) changes target variance and the optimization objective. Improvement after smoothing can arise because high-frequency target variance/noise is removed. It does not imply a different neural representation or measurement mechanism. The key comparison is the matched paired *representation×operator* interaction under target-normalized risk, alongside (Q\hat Y_I) and conventional controls. A positive interaction without independent acquisition replication supports only this dataset/processing-specific statement.

## Go/no-go criteria for T1 review

**GO to an approved T1 execution request only if all are frozen before results:**

1. Exact target operator implementations, filter order/cutoff/phase, per-scan boundary guard, common frame list, and train-only target scaling are written and synthetic-filter-verified.
2. Four outer folds and inner selection rules are sealed; P0 development results do not influence operator/model choice.
3. Banded ridge and postprediction (Q\hat{Y}) baselines are implemented with equal search budget and independently checked.
4. The primary representation×operator interaction is explicit, along with multiplicity handling and participant-level uncertainty.
5. One available random CBraMod initialization is accepted as a limited reference, or a separate extraction authorization for further random controls is requested before T1.
6. Resource caps and output namespace are approved in a separate execution review.

**NO-GO / PAUSE** if the result is framed as physical measurement-process adaptation, if per-run held-out target normalization is required, if filtering edge support cannot be held equal, or if generalization is claimed from one dataset and 12 participant clusters.

## ICME vs ICML feasibility

- **ICME 2027:** The forward EEG→BOLD application, faithful baseline registry, controlled target-processing sensitivity and rigorous conventional/fusion controls could support a practical empirical paper if T1 finds a stable, interpretable interaction and results survive independent validation. The baseline and target processing must be described precisely; no claim of new physiological mechanism. Current evidence is insufficient for submission readiness.
- **ICML 2027:** Not justified now. A single-dataset post-processing sensitivity analysis, even with a clear rank interaction, is likely too narrow for a general learning contribution. Stronger evidence would require a nontrivial predictive principle and validation across independent cohorts and meaningfully distinct acquisition/processing systems. The proposed operator-conditioned readout has standard ridge/postprocessing equivalents and should not be proposed as innovation.

## T0 recommendation and human decision

**Recommendation: GO to protocol design review for one bounded ICME-oriented T1 diagnostic; PAUSE ICML positioning.** This is not authorization to run T1. T0 supports feasibility at the level of existing training caches and an empirical testable question, but novelty is provisional and narrower than the initial working hypothesis.

Human approval is needed before T1 to decide whether (a) the allowed claim is specifically *post-acquisition target-processing sensitivity*, (b) the 0.10/0.05 Hz stress tests are retained alongside 0.15 Hz, (c) the single random-CBraMod seed is adequate or new random feature extraction is authorized, and (d) one cohort is sufficient for an ICME pilot. No experiment, model, or dataset operation should begin before that review.
