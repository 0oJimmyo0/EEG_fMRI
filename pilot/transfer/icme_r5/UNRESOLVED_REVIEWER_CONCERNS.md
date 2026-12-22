# ICME-R5 — Unresolved Reviewer Concerns and Limitations

Status: corrected internal discovery-cohort evidence package only; no external validation, no manuscript/literature work, no new fitting. Resolved reporting issues are distinguished from unresolved scientific/design/external blockers.

## Resolved in ICME-R5

- E6 metric-agreement counts corrected from simultaneous repeated flags to pairwise unique-context counts; pairwise/three-way/ties/magnitudes/disagreements reported (`METRIC_AGREEMENT_CORRECTED.csv`, `REPORTING_CORRECTIONS.md`).
- E2 closure claim corrected from 0.0 to true scan/ROI max abs 5.329070518200751e-15 (aggregated CSV ≤1.11e-15; tolerance 1e-8) and independently verified over all 9024 records (`ERROR_DECOMPOSITION_AUDIT.md`).
- Correlation-term scale dependence and non-causal interpretation explicitly corrected (`ERROR_DECOMPOSITION_AUDIT.md`, `FINAL_CLAIM_EVIDENCE_MATRIX.md`).
- All 15 primary Arm A interactions verified zero LOO reversals separately from broader 79/480 sensitive effects (`PRIMARY_INTERACTION_ROBUSTNESS.csv`).
- E4 adversarial audit verified manifest/scan/block/validation/fitting-isolation/denominator contracts and reproduced all six B−C interactions; no scientific implementation defect found; design limitations documented.

## Unresolved scientific/statistical concerns

1. **No independent/external validation result.** All evidence is same-cohort 12-participant NeuroBOLT training-role discovery data; cannot support population generalization or independent confirmation.
2. **Small participant effective sample size and shared training cores.** n=12 participants; 4 overlapping 9-participant outer-fit universes; draws/folds/seeds are not independent participants; participant-cluster CIs are conditional descriptive intervals; P5 locked-test public aggregate has n=5 and is EXPOSED/unavailable.
3. **E4 design confounding / remaining dependence.** E4 isolates nominal temporal block structure and matched-block participant diversity at B720 only, but B participants are a subset of the C nine-participant universe; B uses 3 blocks from the same scan/participant while C uses one block from each of 9 participants; shared full-record EEG preprocessing (filter/resampling/extraction dependence) persists; scan choice is fixed lexicographic first training scan per participant; positions are balanced across draws in C, not paired within draw; inner-fold composition differs between A/B (1 val participant ×240 frames) and C (3 val participants ×80 frames) despite equal frame counts. No causal/completion-isolation claim.
4. **Readout sensitivity.** E4 Arm A vs Arm C direction disagreements remain (6/21 comparisons; 5 negative/1 inconclusive for B−C representation interactions; F1 Arm A CI includes zero). Arm A nested-alpha selection sees different participant fold composition across conditions; Arm C fixed df controls absolute df but not all structural differences.
5. **Metric disagreement.** NMSE vs Pearson r direction disagrees in 17/54 (N3→N6) and 24/54 (N6→N9) unique contexts; NMSE vs R² only 1 disagreement; metric choice materially affects marginal conclusions. Do not substitute r/R² for NMSE.
6. **Error-decomposition interpretation.** Algebraic components are not causal mechanisms; correlation term depends on prediction scale and partially cancels scale mismatch in signed G/I effects.
7. **Random/pretrained controls limited:** P6-C random encoders only F1/F2 five seeds; J small/variable; seeds are not participants; no M1/M2 random controls; F3 EEGPT and F4 REVE blocked; no pretraining-specific causal claim.
8. **Missing/incompatible historical cells:** C2/M1/M2 absent from P2/P3/P4-B0/P5; B360/N6 gaps; P4-B0 uses 120-frame support; P5 private predictions unavailable; P6-C/P6-D paired participant-level uncertainty not persisted; E4 B720 only; no pooling across contracts.

## Unresolved external/technical blockers (preserved)

- MULTI-CLARID ds005795 three technical pilots remain technical-only exposed/permanently ineligible: `pilot_A` B720 support NO_GO; `pilot_B/C` TECHNICAL_BLOCKED on EEGReference Unknown/empty refs, documentation-silent dummy-volume provenance and undocumented author preprocessing artifact-correction parameters; no fieldmaps (0/670); no fMRIPrep/FSL/ANTs/FreeSurfer license/container; physio TSV structural inconsistency fail-closed; no BOLD/ROI/EEG–BOLD work.
- Development CLOSED; former locked test EXPOSED/unavailable; P5 public-safe aggregates only; P4-B NATVIEW excluded (0/22 eligible; P4-R infeasible; P4-S0 ds006040 NO-GO); P7-A1a ds003768 TECHNICAL_NO_GO; P7-A2-R combined AAS+ssp_rank2 BCG defect unresolved; P7-A2-E NOT READY/NOT AUTHORIZED; F3/F4 blocked; ACM MM isolated.

## Residual reporting/verification risks

- ICME-R2B–R4 original receipts/artifacts contain the superseded E6 agreement counts and closure-zero prose; they are preserved frozen for audit but must not be cited for those two reporting points. Submission-facing values should use `pilot/transfer/icme_r5/` corrected artifacts.
- E4 independent replay does not test bootstrap CIs, ESS diagnostics, or readout diagnostics; R5 audit independently verified 24 condition CIs and six B−C interaction CIs, but general E4 CI/ESS coverage remains a verification-scope limitation.
- No independent execution from raw EEG/target extraction was performed (out of authorized scope; existing caches only).

