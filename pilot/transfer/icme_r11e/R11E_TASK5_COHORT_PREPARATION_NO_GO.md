# ICME-R11E Task 5 — Cohort Tier Freeze and Conditional Outcome

**Outcome:** `NO_ADDITIONAL_DATASET_QUALIFIED; NO_TIER_TRIGGERED; ZERO_COHORT_CACHES; EXPLICIT STOP AFTER ICME-R11E`.

## Tiers frozen before cohort acquisition
- **Tier A (original):** ≥20 eligible independent participants, 10 training-core + ≥10 untouched evaluation, participant-disjoint, full common B360 N3/N6/N9 contract and all timing/artifact/neural/synchronization/leakage gates unchanged.
- **Tier B (smaller independent cohort):** participant-disjoint justified evaluation; common B360 N3/N6/N9 contract; C1/C2/F1 and readout comparisons predeclared; no threshold relaxation.
- **Tier C (exploratory restricted):** explicitly exploratory restricted-mechanism evidence with justified scope/uncertainty and no untouched-evaluation/confirmatory claim.

## Automatic gate outcome (no cohort payload acquired)
- **ds002158:** 0/2 mandatory pilots passed frozen EEG gates (A channel/neural, B BCG ratio 0.33888>0.30); BOLD diagnostic also failed full DiFuMo coverage. Not qualified.
- **ds003768:** exposed-pilot evaluation only: OBS3 passed pilot_A (1/3), SSP2 passed pilot_C (1/3); pilot_B raw flat T8 diagnostic defect plus failures; neither arm cleared all three exposed pilots; no new payload. Not qualified; exposed status preserved.
- **ds002725:** Task4 raw-EDF diagnostics show retained gradient/BCG artifacts (double-correction hypothesis unsupported) and exact replay confirms R11B/C failures; R11C confirmed first participant-level failure capping eligible <20. No further acquisition authorized. Not qualified.

## Private caches/manifests
No analysis-ready cohort cache or cohort manifest was prepared (0 cohort caches; 0 frozen cohort manifests). Existing exposed-pilot private caches remain isolated under their original private roots and are not committed. Tier A/B/C authorization all `NOT_TRIGGERED_UNQUALIFIED`. No threshold, exposure, role separation or leakage control was relaxed.
