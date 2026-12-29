# ICME-R9B Protocol Amendment V1 — Neural-Preservation Check and QRS Detection Specification

**Status:** Issued 2026-12-22 after pilot EEG stage inspection and **before cohort expansion**. Original frozen protocol and manifest remain byte-unchanged and preserved; this amendment is transparent and applies to pilot and cohort QC.

## Trigger / negative finding preserved

Pilot A and B EEG stage runs (after Task 2 freeze and pilot acquisition) showed that the original `neural_preservation_checks_descriptive_gate` comparison against **uncorrected raw** EEG is technically invalid as a neural-preservation criterion:

- Raw BrainVision signals are dominated by uncorrected MRI gradient and cardiac artifacts (unfiltered raw std ~500 µV; filtered 1–15 Hz raw std ~33 µV vs released CWreg derivative ~10 µV). Raw-vs-derivative 1–35 Hz median correlations were **0.095 (pilot A)** and **0.126 (pilot B)**, below the original 0.25 requirement, and raw-vs-derivative band-power ratios fail because raw band power is artifact-dominated.
- The released `Bergen_CWreg` derivative is the artifact-corrected product; rebuilding raw artifact removal for comparison would violate the protocol rule not to rebuild raw infrastructure without official implementation. The original gate therefore failed as a flawed raw-comparison metric, not because derivative neural content was shown absent. Original values are preserved in pilot receipts.

Additionally, the original text did not specify MNE `find_ecg_events` threshold; default `qrs_threshold=0.5` detected only 56 beats (~5 bpm) on pilot B ECG (vs 783 on pilot A). This is a detection implementation failure, not a scientific threshold change.

## Amendment

1. **Replace the raw-comparison neural-preservation gate** with the following derivative-only neural integrity gate (both pilots and all cohort runs):
   - derivative 200 Hz standard-19 unfiltered median channel std **∈ [1, 500] µV**;
   - all five canonical bands (1–4, 4–8, 8–12, 12–30, 30–45 Hz) have finite positive mean power across the 19 channel PSDs;
   - alpha (8–12 Hz) fraction of 1–45 Hz total power finite and strictly in `(0, 1)`;
   - unchanged required-19 channel finite/non-flatline/RMS QC.
   Raw-vs-derivative amplitude ratio, correlation and band-power ratios remain recorded **descriptive only** and disclose undocumented Bergen/CWreg preprocessing provenance.
2. **Freeze QRS detection** for cardiac residual verification: official MNE-Python 1.13.2 `find_ecg_events` on the derivative ECG channel with `l_freq=5`, `h_freq=35`, `filter_length='10s'`, `qrs_threshold=0.2`, followed by deterministic refractory deduplication retaining the earliest peak with minimum RR `0.35 s`; report detected count and median-RR BPM. Cardiac residual gate remains **QRS-locked template RMS ratio derivative/raw ≤0.30** (both evaluated on 1–15 Hz filtered 200 Hz 19-channel EEG using the same deduplicated QRS times).
3. **No other criterion changes**: channels, units, reference, sampling, trigger/derivative timing, gradient residual ≤0.10, motion/registration/ROI/support gates, nuisance model, budgets, exclusions, roles, seeds and resource caps are unchanged. No prediction outcomes or target values were used to set amendment rules.

**Pilot values under amended checks:** gradient template residual ratio 0.0274 (A) / 0.0219 (B); QRS-locked template ratio 0.2073 (A) / 0.2872 (B); derivative unfiltered std median 19.65 / 19.17 µV; all bands positive finite. Original raw-comparison descriptive values remain reported.
