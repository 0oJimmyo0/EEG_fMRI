# T1-E Scientific Decision

## Summary of Prespecified Screening Outcomes

1. **Primary Screen (RQ1 — F1 vs. F5, Q0 vs. Q3 0.05 Hz):** **FAIL** (`DID = +0.012329`, below the prespecified `abs(DID) >= 0.02` practical threshold).
2. **Incremental Pretrained Fusion Screen (RQ2 — F7 vs. Inner-Selected Strongest Conventional):** **FAIL** at both Q0 (`G = -0.94%`, `5/12` improved) and Q3 (`G = -1.94%`, `3/12` improved); F7 also trailed F8 (random-CBraMod fusion) at both cutoffs.
3. **Target-Specific Fitting Screen (RQ3 — Direct Q0.05 Fit vs. Native-Fit-then-Filter):** **FAIL** across all 8 families (`G = -1.87%` to `-3.97%`, `0/12` or `1/12` improved). Filtering native predictions outperformed refitting directly on 0.05 Hz low-pass targets in every representation family.

## Recommendation

**Retire this frozen-representation target-processing sensitivity / banded-ridge fusion direction.**

- All three prespecified practical screening gates failed cleanly on the complete 12-participant / 15-scan training cohort with verified independent replay.
- Pretrained frozen EEG foundation models (CBraMod, LaBraM) do not provide >=2% incremental NMSE improvement over conventional band-power features under ordinary or banded Ridge across any tested target low-pass cutoff (Q0–Q3), and inner-CV banded-ridge weight selection (64 Dirichlet gammas) slightly overfits compared to F1 band power alone.
- Refitting linear readouts directly to heavily low-pass-filtered BOLD targets (0.05 Hz) degrades out-of-fold generalization relative to fitting on native targets and applying the same filter post-hoc.
- Do not proceed to T2, development/locked-test evaluation, or ICML repositioning on this direction.
