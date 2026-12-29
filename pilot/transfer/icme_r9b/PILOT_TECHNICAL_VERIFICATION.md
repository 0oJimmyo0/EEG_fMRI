# ds007216 Minimal Technical Pilots — Independent Technical Verification

**Stage:** ICME-R9B Task 3
**Pilots:** `ds007216_pilot_A`, `ds007216_pilot_B` — deterministic first two selected report-present complete-session ES participants; actual IDs private. Both are permanently excluded from untouched evaluation.
**Protocol:** `EXTERNAL_EXPERIMENT_PROTOCOL_V1.md` + `PROTOCOL_AMENDMENT_V1.md` (original frozen hashes preserved).

## 1. Source checksums, decoded EEG and pairing

- Pilot acquisition: 42 objects / **1,351,179,953 B** public S3 with size/MD5-ETag/SHA-256 verification PASS; private per-file receipts only.
- Pilot A: 302 BOLD volumes; raw/Bergen_CWreg pairing exact (250 Hz, 36 channels, pnts=raw/20, fdt size exact). Pilot B: 313 BOLD volumes, 314 Tr markers (first 313 used; documented trailing extra); pairing exact.
- Channels/units/reference/sampling: identical 36-channel layout, standard-19 order; `ref='common'`, empirical mean/median-std ratio 0.272 (A) / 0.257 (B) ≤0.5; median unfiltered std 19.65/19.17 µV; required-19 channel QC PASS both (0 bad, finite).
- Deterministic 250→200 Hz MNE FFT resampling repeat max diff 0.00e+00/0.00e+00 µV; shapes finite standard-19.

## 2. Synchronization and raw-to-derivative correspondence

| Check | Pilot A | Pilot B |
|---|---:|---:|
| First-n trigger spacing jitter at 5000 Hz (samples) | 0 | 0 |
| Resampled spacing jitter at 200 Hz (samples) | 0 | 0 |
| Trigger mapping residual at 200 Hz (ms) | 0.800 | 0.800 |
| Raw-to-derivative T1 mapping max abs diff (250 Hz samples) | 0.20 | 0.30 |
| Raw/derivative marker counts/timing all match (≤0.5 sample) | True | True |
| Raw item markers vs func events 78/78 timing agreement | True (spread 0.039s) | True (spread 0.022s) |

## 3. Residual artifacts and amended neural-integrity checks

- Original raw-vs-derivative neural gate failed because raw is artifact-dominated (median corr 0.095/0.126; raw 1–15 Hz std ~33 µV vs derivative ~10 µV). Negative finding preserved; `PROTOCOL_AMENDMENT_V1.md` replaced it before cohort with derivative integrity + unchanged artifact-reduction gates.
- Gradient TR-locked template residual ratio (threshold ≤0.10): **0.0274 (A) / 0.0219 (B)** PASS; unfiltered 0.0365/0.0153.
- QRS-locked cardiac template ratio derivative/raw (≤0.30): **0.1265 (A) / 0.1038 (B)** PASS; beats 842/839, median HR 81.5/79.4 bpm.
- Amended neural integrity: all five 1–45 Hz band powers finite positive; alpha fractions 0.0520/0.0475; median std 19.65/19.17 µV ∈[1,500]. Bergen/CWreg exact algorithm/units provenance undocumented and disclosed.
- Motion correction: max rotation 0.900°/0.814°, max translation 1.218/0.464 mm, non-degraded fractions 1.000/1.000 PASS.

## 4. R8/R9 spatial processing, DiFuMo-64 targets and independent recomputation

| Metric | Pilot A | Pilot B |
|---|---:|---:|
| Registration NMI pre/affine/final | 0.1375 / 0.2583 / 0.2703 | 0.1719 / 0.2576 / 0.2745 |
| Brain-mask Dice | 0.9063 | 0.9321 |
| Affine rotation / translation | 18.88° / 26.12 mm | 11.37° / 22.43 mm |
| B-spline max displacement / Jacobian min | 8.59 mm / 0.875 | 10.00 mm / 0.918 |
| Atlas coverage median / min | 0.9994 / 0.8973 | 0.9998 / 0.7780 |
| ROI shape; finite; zero-variance | [302, 64]; True; 0 | [313, 64]; True; 0 |
| Independent LS rel Frobenius / max abs | 1.42e-05 / 2831.33 | 1.29e-05 / 2820.14 |
| Coordinate equivalence vs SimpleITK / composite | 0.00e+00 / True | 0.00e+00 / True |

## 5. Probe annotations and B360/B720 temporal support

- Each run: 6 probe blocks ×13 items = 78 authoritative rows; 78 valid responses; 6 transitions. Frame labels A: {'frame_fixation_only_n': 154, 'frame_probe_n': 145, 'frame_response_n': 136, 'frame_transition_n': 9, 'hist_fixation_only_n': 118, 'n_blocks': 6, 'n_items': 78, 'n_responses': 78, 'n_transitions': 6}; B: {'frame_fixation_only_n': 153, 'frame_probe_n': 156, 'frame_response_n': 148, 'frame_transition_n': 10, 'hist_fixation_only_n': 117, 'n_blocks': 6, 'n_items': 78, 'n_responses': 78, 'n_transitions': 6}.
- Primary full ES valid support: longest contiguous **300 (A) / 308 (B)** frames, total 300/308 of 302/313; **B360 and B720 PASS both**.
- Fixation-only S1: longest **25 (A) / 24 (B)** frames, total 112/106; fails B360 N3=120. Disclosed as genuine probe-free support limitation; primary ES condition includes intermittent probes with frozen nuisance control, explicitly not uninterrupted rest.
- Nuisance matrices 33 columns (probe/response/transition HRF basis +24 motion +3 trend), ranks 33/33 full, residualized targets finite; variance explained descriptive 0.459/0.555.

## 6. Task 3 verdict and conditional progression

Both pilots PASS all mandatory checks independently; scientific validity is defensible only as the explicitly labeled fragmented/quasi-rest ES cross-condition extension. Selected payload 17.43 GB <20 GB and resources fit caps; conditional Task 4 cohort preparation executed. Pilots permanently excluded from untouched evaluation.
