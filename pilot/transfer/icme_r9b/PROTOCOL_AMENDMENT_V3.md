# ICME-R9B Protocol Amendment V3 — Robust ECG Winsorization for QRS Detection

**Status:** Issued 2026-12-22 during cohort cardiac residual QC; original frozen protocol/Amendments V1-V2 remain byte-unchanged.

## Finding (preserved)

Fixed MNE `find_ecg_events(qrs_threshold=0.2, l_freq=5, h_freq=35)` (Amendment V1) missed most beats on three cohort ECG channels (25-32 detections per ~600-760 s run, implausible ~2-3 bpm) because large non-cardiac ECG spikes/transients distorted detection; resulting cardiac template ratios were inflated (0.34-0.60). Other runs showed occasional spurious detections. Raw trigger timing, EEG derivative pairing and all other QC were unaffected.

## Amendment

- Trim/winsorize the derived ECG channel to `median ± 8 × 1.4826 × MAD` before official MNE-Python 1.13.2 `find_ecg_events`, then run with `l_freq=1`, `h_freq=35`, `filter_length='10s'`, `qrs_threshold=0.3`, followed by the same deterministic 0.35 s refractory deduplication (retain earliest).
- Apply uniformly to all 24 participants; report detected beat count, median-RR BPM and QRS-locked template ratio; **cardiac residual gate remains template RMS ratio derivative/raw ≤0.30 unchanged**.
- Rerun Stage A uniformly (concurrency 2) and recompute support/eligibility from unchanged motion/registration/ROI/nuisance caches. No prediction outcomes accessed; thresholds unchanged.
