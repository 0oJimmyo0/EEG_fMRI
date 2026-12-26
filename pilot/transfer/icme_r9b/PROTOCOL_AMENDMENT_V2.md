# ICME-R9B Protocol Amendment V2 — Direct Trigger Grid Mapping Repair

**Status:** Issued 2026-12-22 during Task 4 cohort QC after an implementation artifact was identified; **before final eligibility freeze**. Original frozen protocol, Amendment V1 and their manifests remain byte-unchanged.

## Finding (preserved)

During cohort spatial support QC, two selected participants initially showed `sync_gate_pass=false` solely because the Stage A pipeline constructed MNE resample event indices rounded to 250 Hz and MNE then rounded again to the 200 Hz output grid (observed trigger mapping residuals 3.4 ms and 4.0 ms vs frozen ≤2.5 ms). Raw vmrk trigger spacing was exact 2.000 s (10000 samples at 5000 Hz) and direct raw-zero-sample→200 Hz nearest-grid mapping is ≤2.4 ms in every selected run. The preliminary sync failures and spatial outputs are preserved in private receipts/logs and counted as a recorded implementation repair.

## Amendment

- Compute analysis trigger sample indices directly from raw `.vmrk` zero-based sample positions as `round(raw_zero_based_sample / 25.0)` at 200 Hz, avoiding double rounding through 250 Hz. MNE FFT resampling still generates the 200 Hz data grid from the raw/derivative 250 Hz signal; the MNE internal resampled-event map is recorded descriptively and compared to direct indices (must agree within ≤1 sample at 200 Hz).
- Frozen trigger/timing thresholds unchanged: exact first-`n_vol` raw markers, spacing 10000±1 samples at 5000 Hz / 400±1 at 200 Hz, mapping residual ≤2.5 ms, raw-to-derivative marker mapping ≤0.5 sample at 250 Hz, no outcome-based offsets.
- Rerun Stage A EEG verification uniformly for all 24 participants with direct trigger mapping; recompute support QC/masks and `all_pass` consistently from corrected triggers/cached EEG without changing motion correction, registration, ROI targets, nuisance residualization or frozen thresholds. No prediction outcomes accessed.
