# ICME-R11E Task 4 — ds002725 Distributed-EDF Provenance and Double-Correction Audit Protocol

**Status:** `FROZEN_BEFORE_INDEPENDENT_RAW_SIGNAL_DIAGNOSTIC`  
**Dataset pin:** OpenNeuro `ds002725` v1.0.0, commit `ee0e53a63685c3f9c55aedfee1a89456f64412cc`, DOI `10.18112/openneuro.ds002725.v1.0.0`, CC0; primary paper Daly et al., *Scientific Reports* 9, 9415 (2019), DOI `10.1038/s41598-019-45105-2`.

## 1. Question
Did the authors/OpenNeuro release distribute raw EEG or already artifact-cleaned EEG, and is applying the historical R11B/C MNE gradient-AAS + BCG-SSP pipeline a single correction or a potential double correction? Reuse only existing exposed R11B/C payloads (`pilot_A`, `pilot_B`, `screen_01`); no new participant signal acquisition.

## 2. Official source audit (before signal diagnostics)
- Paper reports 5000 Hz recording, no filtering, 0.5 µV amplitude resolution, FCz reference. Paper preprocessing describes Vision Analyzer AAS for gradient artifact, AAS for BCG, CAR, SOBI with visual inspection, then 1-45 Hz third-order Butterworth for feature extraction. Paper Data Availability states data are available from the corresponding author on reasonable request (not an OpenNeuro preprocessing provenance statement).
- OpenNeuro `README`/`CHANGES`/`dataset_description.json` contain no EEG preprocessing recipe; `CHANGES` is the initial snapshot only. BIDS `_eeg.json` reports `SamplingFrequency=1000`, `EEGReference="placed on FCz"`, `SoftwareFilters="n/a"`. Released EDF prefilter fields are `LP: NaN Hz; HP: NaN Hz; Notch: NaN` and physical dimension `uV`.
- Released `code/load_EEG-fMRI.m` loads local author files described as cleaned `.gdf` EEG and does not contain AAS/BCG/SOBI implementation; no cleaned EEG derivatives are in the release. Therefore paper/provider/software documentation alone cannot establish the released EDF artifact state: raw-signal diagnostics are required. No author contact or new payload is used.

## 3. Frozen processing arms
1. **`raw_native_1000hz`**: raw released EDF standard19+ECG, hardware FCz, native 1000 Hz; no AAS/SSP/ICA/average reference; metric-specific 1-15 Hz and 1-35 Hz filters only.
2. **`aas_only_200hz`**: exact R11B/C MNE 1.13.2 `GradientRemover` window `(32,32)`, `tr_tol=1`, all 46 non-Status channels, crop `[trigger[32], trigger[nTTL-32])`, MNE FFT resample to 200 Hz; no SSP.
3. **`aas_plus_ssp2_200hz_replay`**: exact R11B/C pipeline replay (AAS then MNE `find_ecg_events` and `compute_proj_ecg` rank-2 SSP with `reject=None`); compare numerical replay against stored R11B/R11C private metrics.
4. **`harmonize_only_200hz`**: source-derived NeuroSync-style harmonize-only approximation on raw release: 1000→200 Hz MNE FFT resample, average reference over standard19, 0.5-45 Hz 4th-order zero-phase Butterworth; no gradient/BCG/ICA correction.

## 4. Frozen diagnostic criteria
- Gradient template ratio: `frac_template_ratio` on standard19 1-15 Hz, center at code-10 scanner TTL times, epoch 0 to TR=2.0 s, template RMS / signal RMS. Raw gradient artifact present iff raw-native ratio **> 0.10** (same acceptance threshold as historical artifact gate).
- Raw BCG template: standard19 1-35 Hz, QRS times from raw ECG using MNE `find_ecg_events` with R11B/C parameters; epoch −0.2..+0.4 s; `raw_bcg_template_fraction = template RMS / signal RMS`. Raw BCG artifact present iff fraction **> 0.05** (predeclared diagnostic threshold; continuous values reported).
- `double_correction_supported_per_run` iff raw gradient artifact absent AND raw BCG artifact absent. `double_correction_not_supported` iff raw gradient artifact present and/or raw BCG artifact present. Otherwise `mixed_or_ambiguous`.
- Dataset-level source-supported recovery requires concordant `double_correction_not_supported` across all three reused runs and replay validation; otherwise no further participant acquisition is authorized. No historical threshold, preprocessing gate, or exposure status is changed.

## 5. Outputs and boundaries
Public aggregate/alias-level only; private raw paths/hashes/results remain outside Git. Record source evidence, raw/aas-only/harmonized/replay metrics, replay differences, classification and explicit Task5 implication. No scientific outcome inspection, feature extraction for prediction, model fitting, or new participant payload.
