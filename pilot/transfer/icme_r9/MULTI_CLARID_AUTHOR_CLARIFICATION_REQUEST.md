# MULTI-CLARID Author Clarification Request (UNSENT)

**Status:** `PREPARED_NOT_SENT` — no message has been sent; no contact was made.
**Dataset:** MULTI-CLARID, OpenNeuro `ds005795`, release v1.0.0 (CC0).
**To:** Dataset corresponding authors / data provider (contact as listed in the release README).
**Subject:** Request for authoritative EEG–BOLD timing, discarded-volume, and event-export documentation for ds005795 resting-state runs.

In our technical audit of the released resting-state EEG-fMRI data, we found that, for each available resting run:

1. `func/*_task-rest_events.tsv` and `eeg/*_task-rest_events.tsv` are byte-identical within each participant and also across participants (300 `Scanner` events at identical sample indices `1, 1001, …, 299001`, onset `0–598 s` step `2 s`), and the BrainVision `.vmrk` `Scanner` marker positions are identical across participants.
2. Each BOLD sidecar reports `EstimatedAcquisitionDuration = 613.893 s` although the NIfTI has 300 volumes at `RepetitionTime = 2.0 s` (nominal 600 s; 299 TRs + last slice timing ≈ 599.946 s).
3. `scans.tsv` `acq_time` values are all `1970-01-01T00:00:00.000000`, and the release README/CHANGES/sidecars do not state whether dummy/equilibrium volumes were acquired or discarded. The README states that an MR-scanner trigger was used to synchronize EEG and fMRI.
4. `*_physio.tsv.gz` files contain repeated `time\tcardiac\trespiratory` header lines and three concatenated blocks, while the root `physio.json` lists `SamplingFrequency: 496 Hz`; the observed time-step pattern does not match a simple uniform 496 Hz series.

To allow a scientifically defensible synchronization contract, could you please provide or confirm:

1. For each resting-state run, how many dummy/pre-roll/equilibrium volumes (if any) were acquired before the first retained BOLD volume, and how many volumes/triggers were discarded at the start or end before export?
2. Do the 300 `Scanner` markers and 300 BOLD volumes map one-to-one in acquisition order after discarding, or were leading/trailing triggers or volumes removed at a different stage? What is the exact EEG sample or trigger time corresponding to BOLD volume index 0?
3. What is the provenance of `func/*_events.tsv`, `eeg/*_events.tsv`, and the `.vmrk` `Scanner` markers (e.g., copied template, conversion script, scanner log)? Can you provide the original per-run scanner trigger log or any independent timing record?
4. Why does `task-rest_bold.json` report `EstimatedAcquisitionDuration = 613.893 s` for 300 volumes at TR 2.0 s, and what exactly does that duration include?
5. Can you provide original per-run acquisition start/stop timestamps with sub-second precision (and date) or other cross-modal clock evidence? Were the `scans.tsv` `acq_time` values intentionally zeroed during de-identification?
6. What is the intended structure/sampling rate of `*_physio.tsv.gz` (three concatenated blocks with repeated headers) and is there a clean physio export or README correction?
7. If a prospective analysis uses 63-scalp-CAR EEG resampled from 500 to 200 Hz on a BOLD frame grid, what documented rule maps BOLD frames to EEG time (including any dummy/discard volumes)?

Authoritative documentation, trigger logs, or a corrected release would allow a new prospectively frozen synchronization protocol to be evaluated. Until then, our current stage does not expand this dataset and does not select offsets by prediction outcomes.

**Prepared by:** ICME-R9 technical audit workflow
**Prepared UTC:** 2026-12-22
**Delivery status:** NOT SENT
