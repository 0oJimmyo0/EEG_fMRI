# P7-A1a — EEG–fMRI Synchronization Verification

Status: **synchronization gate PASS for all three pilot runs**; overall stage decision remains **`TECHNICAL_NO_GO`** because independent hard EEG/support failures remain. No index-to-volume assumption was made without count/TR/spacing/metadata checks; no outcome-based offset selection or dummy-volume invention occurred.

## 1. Volume/trigger correspondence

| Run | R128 markers | BOLD volumes (NIfTI shape) | Median spacing (s) | Max spacing jitter (5000-Hz samples) | Max mapping residual (ms) | First trigger (s) | Last trigger (s) | Recording end (s) | Sync gate |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| pilot_A | 286 | 286 ([80, 80, 35, 286]) | 2.1 | 0 | 0.0 | 19.9052 | 618.4052 | 632.90 | True |
| pilot_B | 286 | 286 ([80, 80, 35, 286]) | 2.1 | 0 | 0.0 | 13.2262 | 611.7262 | 616.66 | True |
| pilot_C | 286 | 286 ([80, 80, 35, 286]) | 2.1 | 1 | 2.4 | 50.1468 | 648.6424 | 654.40 | True |

- **Counts and TR:** For every run, R128 count = **286** = actual BOLD NIfTI fourth dimension **286** (shape `[80, 80, 35, 286]`), BOLD JSON `RepetitionTime = 2.1 s`, median R128 spacing = `10500 / 5000 = 2.1 s`.
- **Unique strictly increasing markers:** all 286 markers are unique, strictly increasing, within the recording duration; direct `.vmrk` zero-based positions `(Position − 1)` match MNE annotations with max sample difference 0.
- **Spacing/jitter/clock drift:** pilot_A and pilot_B have 285/285 intervals of exactly 10500 samples (max jitter 0, cumulative drift 0). Pilot_C has 263 intervals at 10500 and 22 intervals at 10499 samples (deviation ≤1 sample at 5000 Hz; cumulative 22 samples ≈ 4.4 ms) with max individual mapping residual **2.4 ms ≤ 2.5 ms**. All spacing deviations are bounded by the frozen 1-sample jitter tolerance; no discontinuity exceeds 1 sample.
- **Mapping:** 286 triggers ↔ 286 volumes with matching TR, spacing, acquisition-order semantics and unique marker count supports a unique one-to-one acquisition-order mapping (trigger k ↔ volume k). Slice timing has 35 entries; phase encoding `j-`; `TotalReadoutTime` 0.0387103 s; `SeriesDescription`/`ProtocolName` `resting-pre-motor`. No alternative plausible offset/mapping remained.
- **Acquisition offsets:** first-trigger offsets after recording start are 19.9052, 13.2262 and 50.1468 s; last triggers at 618.4052, 611.7262 and 648.6424 s; recording ends 632.90, 616.66 and 654.40 s. These offsets are reported, never used to choose outcomes.

## 2. Dummy-volume provenance

Release metadata/BIDS JSON contain **no explicit dummy-volume discard statement**. Counts match one-to-one (286 R128 = 286 BOLD volumes), so no release-level dummy discard was assumed or invented; this undocumented dummy provenance remains a documented limitation. If counts had differed, the synchronization gate would have failed; no offset was inferred to rescue it.

## 3. Synchronization gate verdict

All immutable synchronization checks pass for all three pilot runs: counts match, TR matches, markers unique/increasing/within recording, spacing deviation ≤1 sample, mapping residual ≤2.5 ms, unique one-to-one mapping, no unresolved dummy/offset ambiguity. **Synchronization is qualified**, but the final P7-A1a decision is `TECHNICAL_NO_GO` due hard failures in BCG correction, required-19 channel QC and contiguous support.
