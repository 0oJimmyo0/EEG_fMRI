# ICME-R11E Task 4 — ds002725 Distributed-EDF Provenance and Double-Correction Audit

**Decision:** `RAW_RELEASED_EDF_RETAINS_GRADIENT_AND_BCG_ARTIFACTS; DOUBLE_CORRECTION_HYPOTHESIS_NOT_SUPPORTED; NO_SOURCE_SUPPORTED_PROVENANCE_RECOVERY; NO_FURTHER_PARTICIPANT_ACQUISITION_AUTHORIZED`.

## 1. Sources and provider evidence
- **Primary paper:** Daly et al., *Scientific Reports* 9, 9415 (2019), DOI `10.1038/s41598-019-45105-2`. Paper reports raw acquisition at **5000 Hz without filtering**, 0.5 µV amplitude resolution, **FCz** reference, then Vision Analyzer **AAS** for imaging gradient artifact, **AAS** for BCG, common average reference, **SOBI** with visual component removal, and 1–45 Hz third-order Butterworth for asymmetry features. Paper Data Availability states data are available from the corresponding author on reasonable request; it does not document the OpenNeuro EDF release as already cleaned.
- **OpenNeuro provider:** `ds002725` **v1.0.0**, commit `ee0e53a63685c3f9c55aedfee1a89456f64412cc`, DOI `10.18112/openneuro.ds002725.v1.0.0`, CC0; README/CHANGES/dataset_description do not state an EEG preprocessing recipe (`CHANGES` is initial snapshot only). BIDS `_eeg.json` reports 1000 Hz, FCz, **`SoftwareFilters="n/a"`**; EDF prefilter fields are `LP: NaN Hz; HP: NaN Hz; Notch: NaN`. Released `code/load_EEG-fMRI.m` loads author-local files described as cleaned `.gdf` EEG but contains no AAS/BCG/SOBI implementation; **no cleaned EEG derivatives are released**.
- **Software availability:** BrainVision Vision Analyzer/SOBI is not task-local. Frozen protocol (`R11E_DS002725_PROVENANCE_CONFIG.json`, `R11E_DS002725_PROVENANCE_PROTOCOL_V1.md`, `R11E_DS002725_PROVENANCE_FREEZE_MANIFEST.json`) reused MNE 1.13.2 official `GradientRemover`, `find_ecg_events`, `compute_proj_ecg` implementations; audit reused only existing exposed R11B/C payloads (`pilot_A`, `pilot_B`, `screen_01`), no new participant signal.

## 2. Signal diagnostics and replay
Exact R11B/C private replay matched stored metrics for all three runs (`replay_all_ok=true`; maximum relative difference `0.0` for gradient ratio, BCG ratio, INPS, pre/post template RMS; QRS and channel QC identical). Frozen per-run results (`R11E_DS002725_PROVENANCE_AUDIT.json`):

| Run (exposed alias) | Raw native 1000 Hz gradient template ratio, unfiltered | Raw native 1000 Hz gradient 1–15 Hz ratio | Raw native BCG QRS-template RMS / signal RMS | AAS-only 200 Hz gradient ratio | AAS+SSP2 replay gradient ratio | AAS+SSP2 replay BCG ratio / INPS | Harmonize-only gradient ratio / BCG fraction |
|---|---:|---:|---:|---:|---:|---:|---:|
| ds002725_pilot_A | 0.56893 | 0.12134 | 0.88743 | 0.00319 | 0.00281 | 0.25897 / 7.14982 | 0.12611 / 0.92572 |
| ds002725_pilot_B | 0.20322 | 0.03305 | 0.16002 | 0.00337 | 0.00359 | 0.26709 / 2.01238 | 0.03591 / 0.17622 |
| ds002725_screen_01 | 0.36419 | 0.03558 | 0.40867 | 0.00727 | 0.00805 | 0.53240 / 2.01164 | 0.03799 / 0.38766 |

- Raw unfiltered gradient-locked template amplitude is large in every run (template RMS 29.70, 63.41, 81.47 µV versus raw signal RMS 52.20, 312.04, 223.71 µV; ratios 0.569, 0.203, 0.364). Applying AAS reduces the 1–15 Hz gradient template RMS by roughly 96–98% (A), 94–95% (B), 80–84% (screen), and the replayed cleaned gradient ratio passes the frozen ≤0.10 gate only after correction.
- Raw QRS-locked BCG template fractions are 0.887, 0.160 and 0.409 — strong BCG artifact in every run. SSP rank-2 removes substantial BCG amplitude in A/B (`post/pre` 0.259/0.267) and partially in screen (`0.532`); the historical INPS gate fails in B/screen, which is a participant/processing limitation rather than proof of prior cleaning.
- Under the frozen primary threshold (`raw 1–15 Hz gradient >0.10`), only pilot A was labeled both gradient and BCG artifact present; B and screen were labeled conservatively `mixed_or_ambiguous` because their filtered raw 1–15 Hz ratios were just below 0.10 even though raw unfiltered gradient ratios were 0.203/0.364, AAS attenuated their 1–15 Hz gradient templates strongly, and raw BCG was present. Harmonize-only failed both raw artifact proxies in all three runs. The **raw released EDF is therefore artifact-laden**, not author-cleaned: the double-correction hypothesis is unsupported and the historical AAS+SSP pipeline is a single correction of artifacts still present in the release. This also explains why the NeuroSync paper's “artifact-corrected / harmonize only” label is not source-supported for this OpenNeuro EDF release.

## 3. Consequence
- No source-supported provenance recovery is established; `further_participant_acquisition_authorized=false`.
- R11B/C results stand: Pilot A passed EEG gates, Pilot B failed BCG/channel gates, screen_01 failed BCG gates with independent reproduction. No threshold was relaxed; exposed pilots/screen remain ineligible for untouched evaluation; Task 5 cohort preparation is not triggered.
