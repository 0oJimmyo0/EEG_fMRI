# ICME-R2A — Technical Status (MULTI-CLARID Three-Participant Qualification)

Status: **ICME-R2A COMPLETE — decision `ICME_R2A_TECHNICAL_QUALIFICATION_COMPLETE_PILOTS_NOT_COHORT_QUALIFIED`; STOP after ICME-R2A.** Three deterministic metadata-selected participants (`pilot_A`, `pilot_B`, `pilot_C`) from OpenNeuro `ds005795` `1.0.0` were acquired (60 objects / 387,783,761 B) from official OpenNeuro S3 paths after frozen pre-access receipt and passing synthetic tests; acquisition integrity PASS 60/60. All three pilots are **technical-pilot exposed and permanently ineligible for untouched evaluation**. Three pilots do not establish cohort-wide eligibility. No thresholds were relaxed, no participant replaced, no repeated parameter tuning, no signal-based timing offset optimization, no raw AAS/BCG reprocessing, no BOLD signal analysis/ROI extraction, no model fitting/scoring/outcome access, no container/GPU/checkpoint work. Preserve all historical decisions/frozen artifacts.

## 1. Per-pilot technical status and gates

| Gate | pilot_A | pilot_B | pilot_C |
|---|---|---|---|
| acquisition_integrity (local SHA-256/size + receipt) | PASS | PASS | PASS |
| channels_units_identity (72 ch exact, 19 required, units, header=tsv=MNE) | PASS | PASS | PASS |
| channel_qc (nonfinite/flatline/clipping/RMS outlier required-19) | PASS | PASS | PASS |
| trigger_series (300 Scanner events, onset/sample, jitter, drift) | PASS | PASS | PASS |
| trigger_vmrk_consistency (events=vmrk=MNE annotations positions) | PASS | PASS | PASS |
| alignment_mapping (H0 count-consistent 1:1, TR2.0) | PASS | PASS | PASS |
| **dummy_volume_provenance** | **BLOCKED_UNRESOLVED_DOCUMENTATION_SILENT** | **BLOCKED_UNRESOLVED_DOCUMENTATION_SILENT** | **BLOCKED_UNRESOLVED_DOCUMENTATION_SILENT** |
| **eeg_reference_provenance** | **BLOCKED_UNRESOLVED_REFERENCE** | **BLOCKED_UNRESOLVED_REFERENCE** | **BLOCKED_UNRESOLVED_REFERENCE** |
| **preprocessing_parameters_provenance** | **BLOCKED_PARTIAL_DOCUMENTED_AUTHOR_PREPROCESSED_TRACK_EXACT_PARAMETERS_UNDOCUMENTED** | same | same |
| resampling_event_mapping (500→200 Hz official MNE; event-preserving) | PASS | PASS | PASS |
| window_construction (16-s, 3200 samples, inclusive 3201 centering, 4 bins) | PASS (292 frames) | PASS (292) | PASS (292) |
| **support_B720 (≥240 contiguous & total)** | **FAIL** (total 264; longest 159; span [8,166]) | PASS (292/292; span [8,299]) | PASS (292/292; span [8,299]) |
| support_B360 (≥120 contiguous & total) | PASS (264/159) | PASS (292/292) | PASS (292/292) |
| artifact_diagnostics | DESCRIPTIVE_ONLY | DESCRIPTIVE_ONLY | DESCRIPTIVE_ONLY |
| fmri_header_geometry (header only) | PASS | PASS | PASS |
| anatomical_headers (T1w+PDw headers only) | PASS | PASS | PASS |
| **fmri_preprocessing_prerequisites** | **BLOCKED_NOT_EXECUTED_NO_FMRIPREP_CONTAINER_LICENSE_OR_FIELDMAP** | same | same |
| **Final per-pilot technical status** | **`TECHNICAL_NO_GO`** (hard fail: support_B720) | **`TECHNICAL_BLOCKED`** (no hard fail; provenance blocked) | **`TECHNICAL_BLOCKED`** (no hard fail; provenance blocked) |

**Decision-rule application:** any hard gate FAIL → `TECHNICAL_NO_GO` (pilot_A); no hard FAIL but required provenance gate BLOCKED → `TECHNICAL_BLOCKED` (pilot_B, pilot_C). Full `PILOT_TECHNICALLY_QUALIFIED_FOR_COHORT_GATE` is not reached for any pilot because unresolved reference/dummy/preprocessing provenance blocks automatic PASS and full fMRI preprocessing prerequisites are not executed; a `PARTIAL_TECHNICAL_QUALIFICATION` label would still not be full qualification. No claim of cohort-wide eligibility or external validation is made.

## 2. Key measured facts (public-safe aggregates)

- **Acquisition/integrity:** 60/60 objects, 387,783,761 B; all sizes/SHA-256/MD5/ETag match frozen official snapshot expectations; no extra/missing files; no learning-task data, no other participants, no raw EEG request.
- **EEG:** all pilots 500 Hz native, 600.0 s, 72 channels, 72 channels.tsv rows, 63 scalp channels (non-scalp ECG/EOG/EMG1/EMG2/CWL1–4/GSR_MR_100); exact standard-19 names/order mapped to P6 19-ch contract with no substitution; channels.tsv units `μV` (Greek mu) for EEG and `μS` for GSR; BrainVision header units/resolutions valid; raw .eeg size consistent with 72×300000×2 bytes; no nonfinite/flatline/clipped required-19; required-19 RMS ranges 2.59–14.79 µV (A), 3.33–14.08 (B), 3.90–23.55 (C); scalp RMS median 8.84/9.77/11.24 µV.
- **Synchronization/alignment:** 300 `Scanner`/`Scan Start` events (plus New Segment; events.tsv 301 rows), samples 1..299001 at 500 Hz, step 1000 samples (2.0 s), jitter 0, clock drift 0.0 ppm, cumulative drift 0.0 ms, nonlinear residual ~5.7e-11 ms; vmrk non-New-Segment markers 300 exact positions match events.tsv and MNE annotations; BOLD headers 80×80×37×300, TR 2.0 s, 300 volumes match 300 triggers; count-consistent H0 1:1 mapping residual 0.0 ms. **Dummy-volume provenance is documentation-silent** (README/CHANGES/sidecars do not explicitly document dummy handling) → BLOCKED.
- **Resampling/windows:** official MNE 1.13.2 `Raw.resample` 500→200 Hz; 300000→120000 samples; 300 target samples 0..119600 step 400 samples; mapping residual 0.0 ms; spacing jitter 0; 292 target windows with 16-s history; all windows/bins shape `(19,3200)`/4×(19,800) finite, inclusive 3201-sample epoch centering verified.
- **Support/contamination:** `pilot_A` has 2 direct frame-RMS outliers (>median+6IQR) propagating to 12 HRF-contaminated frames; total valid 264, longest contiguous 159 frames spanning [8,166] → **B720 FAIL, B360 PASS**. `pilot_B` and `pilot_C` have 0 direct outliers/0 contaminated frames; total valid 292, longest 292 spanning [8,299] → **B720 PASS and B360 PASS**. Max possible support under distributed-preprocessed edge=0 is 292 (V300 − 8 history; no AAS edge), matching arithmetic.
- **Artifact diagnostics (descriptive only; explicit limits):** ECG QRS usable all pilots (retained beats 639/703/613; retained pulse 63.9/70.3/61.3 bpm; refractory-dropped 19/3/6); cardiac-locked EEG19 template RMS 2.09/2.72/4.28 µV, ratio to record RMS 0.211/0.269/0.316 (no pre-BCG reference, cannot isolate BCG/neural); CWL-to-ECG median |r| 0.082/0.134/0.113; TR-harmonic Welch ratio median EEG19 11.99/19.88/17.00, CWL 8.24/9.23/6.60 (author preprocessed; no unprocessed reference or neural truth; cannot verify neural preservation; not used for pass/fail or offset choice). Physio TSV structurally inconsistent in all pilots (embedded header rows, multiple segments, duplicate segment, ~99.2 Hz temporal step vs 496 Hz sidecar) → reported fail-closed, not repaired/used.
- **BOLD/anatomical headers:** all pilots BOLD `80×80×37×300`, zooms `(3,3,3.3,2.0)`, orientation LAS, det ~-29.70, qform/sform 1/1, TR 2.0 s, 37 SliceTiming sorted/valid, PhaseEncodingDirection j-, EffectiveEchoSpacing ~0.0003012 s; T1w `192×256×256` 1 mm; PDw `243×352×352` 0.7/0.682/0.682 mm; **no fieldmaps in snapshot (0/670)**; no fMRIPrep/DiMo-64 derivatives. fMRI preprocessing prerequisites report: `ICME_R2A_FMRI_PREREQUISITES.md`.
- **Provenance blockers preserved:** `EEGReference="Unknown"` and empty BrainVision channel reference fields; documentation-silent dummy-volume provenance (count-consistent H0 mapping used only for diagnostics); distributed author BrainVision Analyzer 2.3 steps documented but exact artifact-correction parameters/rank/order undocumented; raw request-only not acquired. All are BLOCKED/limitations, never automatic PASS.

## 3. Independent verification and governance

- `icme_r2a_independent_verify.py` / `ICME_R2A_INDEPENDENT_VERIFICATION_RECEIPT.json`: **106 checks, 0 failures** (`verification_passed=true`); fresh independent recomputation of acquisition integrity, event/vmrk/alignment mapping, resampling, channel eligibility/QC, window construction, contamination/support arithmetic, B360/B720 eligibility, header checks, artifact diagnostics and gate decisions, plus frozen/pre-access hash integrity, allowed-git-change/public-safety/caps checks.
- Frozen pre-access artifacts (`ICME_R2A_FROZEN_CONFIG.json`, original `icme_r2a_lib.py`, `icme_r2a_synthetic_tests.py`, `ICME_R2A_SYNTHETIC_TEST_REPORT.json`, `ICME_R2A_PREACCESS_RECEIPT.json`) preserved byte-identical; implementation repairs recorded in `ICME_R2A_REPAIR_RECORD.md`; failed attempts preserved privately and counted in `ICME_R2A_RESOURCE_LEDGER.md`. No historical decisions/results/frozen artifacts modified.
- **STOP after ICME-R2A.** No cohort expansion, fMRI preprocessing execution, replication, other datasets, model extraction/fitting/scoring, GPU/container/checkpoint work or new NeuroBOLT experiments are authorized. Any future stage requires separate explicit researcher authorization, fresh pre-access freeze, access/license/resource/provenance resolution and independent verification.
