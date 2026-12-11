# Stage E — preprocessing-controlled data sensitivity (proposed, not executed)

**Starting point:** Stage D, commit `e4986db140e44016560814a6110618af7bee6320`. Read [ROUND4.md](ROUND4.md) and [ROUND3.md](ROUND3.md). Stage D is complete at four paired calibration participants. This document proposes the next decision experiment; do not interpret it as results or authorization to unlock test participants.

## Motivation and constraints

Stage D shows that centered 1–45 Hz input raises four-bin contextual LaBraM correlation from 0.190 to 0.267, while band power remains around 0.258. Region-by-time pooling adds only 0.001. The best fusion (0.276) used 4,520 dimensions, including region-by-time features, rather than the simple 800-dimensional temporal pool. Its gain over band power is 0.018; no robust learned-method advantage is established. Stage C's external EEG training used LEMON's released 1–45 Hz EEG and a common 20-channel montage, but its NeuroBOLT evaluation used release-direct EEG. Consequently, preprocessing mismatch is a plausible contributor to the negative Stage C result, not a demonstrated explanation.

All findings so far are exploratory on five repeatedly consulted development participants. The five test participants and eight associated runs remain locked. No new cohort, backbone or architecture yet. Keep the historical split, existing data read-only, pinned upstreams and project-local environment. Preserve original artifacts and use a separate versioned run directory. Keep identifiers, paths, caches, logs, checkpoints, predictions and participant-level outputs private under ignored local directories. Sync public-safe code and aggregate reports to GitHub after each completed milestone.

## E−1 — baseline fidelity gate

Follow [BASELINE_FIDELITY.md](BASELINE_FIDELITY.md) before new methodology or publication-level comparison. Verify original source/protocols, then smoke-test the official supervised NeuroBOLT and task-fine-tuned LaBraM comparators on authorized four-participant subsets. Distinguish original paper-native results from matched-budget reimplementations and internal fixed-feature ablations. Existing Stage D results remain exploratory. No test access or larger calibration budget is authorized.

## E0 — cheap fixed-reference verification

- [ ] Use Stage D audited caches; reproduce published four-participant results for common-passband band power, simple 800-d temporal LaBraM, and 4,520-d fusion.
- [ ] Add the simpler 1,320-d fusion (520-d spectral + 800-d temporal) with the same standardization and block-weight grid. Keep the original 4,520-d fusion as a separate reference.
- [ ] Document exact filter design, order relative to resampling, and centering. The common arm uses continuous default MNE FIR (normally zero phase) and inclusive trigger-sample centering; it is an offline association protocol, not causal forecasting. For a future causal claim, use a separately validated past-only filter and centering. If inexpensive, add centering-only and 1–45 Hz without epoch centering to isolate the two changes; do not tune arbitrary passbands.
- [ ] Use participant-grouped inner calibration validation for ridge and fusion weight selection, with correlation primary and R² separately. Report historical development-selected results for comparability, but distinguish them from the new calibration-selected protocol.
- [ ] Retain both R² references, RMSE, prediction variance and bias, retrieval and timing controls. Motion and cardiorespiratory controls remain unavailable; do not claim neural specificity.

## E1 — paired-data sensitivity (conditional on approval to extend the four-person budget)

CPU-only for fixed Stage D features. Use the original 12 training participants; never incorporate the five locked test participants. Keep the five development participants as an exploratory evaluation cohort, not a new independent test.

- [ ] Predeclare nested 2/4/8/12 training-participant subsets. Reuse the three historical four-person draws, add deterministic matched nested draws if desired (e.g. 10 unique subsets per non-full budget where feasible), and use the full cohort once. If a calibration subset is too small for meaningful grouped tuning, predeclare a fixed regularization or an explicitly labeled tuning fallback; do not tune on held-out development outcomes.
- [ ] Compare the fixed spectral, simple temporal, simple fusion and historical large fusion references. Fit scaling, block weighting and ridge within each calibration subset; all methods use the same subsets and targets. Report participants, recording minutes, number of draws and historical paired access.
- [ ] Report within-participant differences and variation over calibration subsets separately; repeated draws on five people are not additional independent observations. Plot development learning curves with uncertainty clearly labeled exploratory.
- [ ] If no additional budget is authorized, perform E0 only and report the remaining scaling question.

## E2 — one preprocessing-matched check of the Platonic hypothesis

Keep the four-participant budget for the initial check, regardless of E1. Do not assume preprocessing will rescue LeJEPA.

- [ ] Verify the Stage C common 20-channel montage, LEMON source filters/reference and cached features. Use the same explicit 16-s centering convention on external and paired EEG (past-window-only centering is acceptable if used identically); do not blindly reapply filters to already-filtered LEMON derivatives. Record residual acquisition/reference differences.
- [ ] Extract harmonized NeuroBOLT features for the exact historical calibration/development scans: common passband, same ordered 20 electrodes, same frozen native 16-s LaBraM and temporal pooling. Reuse Stage C augmentation code, seeds and QC. Apply transforms before contextual encoding.
- [ ] First compare matched clean contextual features, common-montage band power, external PCA128 and phase/generic augmentation averaging. Test the existing Stage C saved projectors with their original saved normalization as a clearly labeled inference-only diagnostic, not as a matched-preprocessing training result.
- [ ] Only if this diagnostic warrants it, re-extract the existing LEMON training/validation features with matched centering and rerun the original pinned LeJEPA objective, unchanged architecture and equal training settings for both views. Refit PCA and augmentation controls from the identical external training data. Select checkpoints exclusively on independent EEG validation; enforce the rank gate and distinguish projector/adapter results. Log representation rank, spectrum, augmentation difficulty, and validation loss. No new SIGReg sweep.
- [ ] Compare against all matched controls plus unrestricted fixed references. Use the same calibration subsets, selection rules and targets. Report both directions of alignment with fixed retrieval candidates; do not use development targets to rescale predictions.
- [ ] If phase LeJEPA still trails PCA or augmentation averaging, stop this architecture rather than adding modules. A larger unpaired cohort is a separate conditional experiment, not an automatic next step.

## Decision

- If fixed methods improve similarly with paired data, prioritize robust preprocessing/temporal representations and external replication rather than architecture.
- If preprocessing-matched LeJEPA closes the gap and exceeds matched generic and nonlearned controls, consider a separately approved unpaired-data learning curve with actual participant counts/hours and fixed validation.
- If results remain weak or uncertain, pivot to preprocessing-sensitive cross-modal transfer analysis, with an independent paired dataset and another backbone only after protocol freeze. Preprocessing and fusion are not standalone novelty claims.
- Do not unlock test participants, initiate new large-scale experiments or make publication-level claims based on the reused development group.

**Deliverables:** reproducible scripts/tests, public-safe aggregate report and updated FAST_TRACK, with all sensitive outputs local. Initial computation: CPU for E0/E1 and a proposed cap of 1 aggregate A6000 GPU-hour for E2 if approved, subject to measured throughput. No experiments in this plan are marked complete.
