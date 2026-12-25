# Reviewer 3 — EEG–fMRI Domain Reviewer

**Role:** Independent adversarial reviewer (Simultaneous EEG–fMRI / Neuroimaging).

## Concise Summary
Audits breadth-versus-depth supervision allocation across four simultaneous EEG–fMRI cohorts (resting, quasi-resting, resting run-2, and music listening) using frozen EEG foundation models and conventional band-power features mapped to DiFuMo-64 BOLD targets.

## Strengths
1. **Strict non-pooling discipline:** Appropriately refuses to pool heterogeneous tasks, TRs, preprocessing pipelines, and sample sizes across the four cohorts.
2. **Domain-aware temporal shift exclusion:** Excluding `±16 s` (`k=9..111` at `TR=2.0 s`) respects the 16-second EEG history window and hemodynamic lag when constructing restricted circular shifts.
3. **Candid framing of real-data signal:** Explicitly reports low temporal Pearson correlations (`r ≈ 0.011–0.019`) and weak absolute prediction relative to zero.

## Major Weaknesses
1. **Missing preprocessing & nuisance summary in main text:** A domain reviewer needs a concise sentence per cohort describing EEG artifact removal (AAS/BCG/SSP), fMRI motion/nuisance regression, and whether `ds007216` targets are quasi-rest with intermittent task probes.
2. **Residual slow-drift & non-neural confounds under circular shifts:** Evaluation-only circular shifts preserve prediction energy, intercept, and autocorrelation spectrum by construction. While the paper rightly notes this does not prove causal neurological alignment, it should state explicitly what circular shifts *cannot* rule out (e.g., slow physiological drift, scanner drift, subject-mean offsets, residual BCG artifacts).
3. **Interpretation of `ds003768 B270` vs `B180`:** `B270` yielded `D=+0.00171` (`p_sf=0.015`), whereas overlapping `B180` yielded `D=-0.00061` (`p_sf=0.608`). The paper should discuss briefly why budget reduction reverses the point estimate (shorter recording windows, fewer observations per participant, higher variance).

## Minor Weaknesses
1. Define `TR` and `DiFuMo-64` explicitly on first mention in the main text.
2. Note explicitly that `ds002725` (music listening) is a shared-stimulus task, so cross-participant alignment cannot be treated as stimulus-independent resting correspondence.

## Questions for Authors
1. How much of the residual correlation (`r ≈ 0.019`) on `ds007216` could arise from residual BCG/motion artifacts or shared arousal fluctuations?
2. Given `0/90` complete usefulness on `ds007216`, what preprocessing or task design would make real EEG-to-fMRI data sufficiently high-SNR to observe practically meaningful allocation trade-offs?

## Recommendation & Confidence
- **Recommendation:** **Weak Accept** (methodologically careful and domain-honest, needs tighter preprocessing/confound caveats).
- **Confidence:** 4/5.
- **What would raise my score:** Brief cohort preprocessing table/footnotes, explicit circular-shift limitation statement, and clearer `B270` vs `B180` discussion.
