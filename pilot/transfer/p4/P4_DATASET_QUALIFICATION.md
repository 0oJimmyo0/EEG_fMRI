# P4 — Independent Dataset Qualification

Status: **metadata/source qualification only, 2026-12-17**. No dataset download,
signal access, feature extraction, preprocessing execution or model inference
was performed. Official papers, provider metadata, public source repositories
and read-only ACM MM planning/audit documentation were inspected; no ACM MM
artifact or reserved evaluation data was modified or accessed.

Priorities: (1) NATVIEW resting-state EEG–fMRI; (2) at most two alternative
independent public resting-state EEG–fMRI cohorts, screened only because exact
B1440/N3 replication is infeasible in NATVIEW. NATVIEW remains the
recommended cohort with a pre-registered duration-scaled external protocol.

## 1. Candidate summary

| Candidate | Source / version inspected | Participants / scans | TR / run duration / max frames | EEG & preprocessing | fMRI / ROI feasibility | Access / license | Estimated volume | B1440/N3 (480 contiguous target frames) |
|---|---|---|---|---|---|---|---|---|
| **NATVIEW** (primary) | [Sci Data 2023, 10:554](https://doi.org/10.1038/s41597-023-02458-8); [NITRC portal](https://fcon_1000.projects.nitrc.org/indi/retro/nat_view.html); [preprocessing repo `a7ac63d`](https://github.com/NathanKlineInstitute/NATVIEW_EEGFMRI/tree/a7ac63d526e13817e1031e8a910cc58b46a18ae7); NEMAR mirror nm000254 v1.0.0 DOI `10.82901/nemar.nm000254.v1.0.0` (separate product) | 22 adults (23–51 y, mean 36.8, 50% male); two scan sessions 2–354 days apart; one eyes-open rest scan per session, paper duration **10 min**; several naturalistic/movie tasks. Exact rest-run count after provider manifest pinning is a P4-B prerequisite. | **TR 2.1 s**, TE 24.6 ms, 38 slices, 3T Siemens Trio. Rest duration 10 min → ~286 TR periods (~286 frames) before any discard; even full 600 s window cannot contain 480 frames. Inspected provider `task-inscapes` derivative (ACM MM read-only docs): 288 volumes, processed EEG 639.468 s, 10 boundary gaps (18.12 s removed), longest continuous EEG **358.168 s** (~170 TR frames). | Raw BrainProducts BrainCap MR 64 ch (61 EEG +2 EOG +1 ECG), 5 kHz, 10–20, FCz reference; paper bandpass 0.5–70 Hz, FMRIB FASTR gradient + QRS/median pulse removal, average reference excluding ECG/EOG; official repo pipeline downsamples to 250 Hz, removes non-EEG channels, 0.3–50 Hz bandpass, bad-channel/ASR cleanup, average ref, ICA/ICLabel (paper vs repo filter description differs; document both). Diagnostics in read-only ACM MM audit: 60 ch post-cleanup, 18.12 s removed in inspected run, 288 R128 markers (286 retained-linked; 2 in removed intervals), boundary-restored timing residual <1e-9 s. | Preprocessed MNI152 3-mm BOLD NIfTI (61×73×61×288 float32 in inspected run), TR 2.1 s, CCS pipeline (first 5 volumes discarded per paper; run-specific dummy/`ndvols` provenance unresolved). No DiFuMo-64 target product in provider; extract ordered DiFuMo-64 with pinned official NeuroBOLT/nilearn procedure if atlas/motion-confounds qualified. Schaefer-400 summary TSV is not the 64-ROI target. qform/sform codes inconsistent (ACM MM MM-2D); verify affine/resampling before extraction. | Data/code CC BY 4.0 per data paper; FCP/INDI requires NITRC registration and states noncommercial research use; repo code CC BY-SA 4.0; NEMAR mirror `license: null` not used to override original. No dataset-specific signed DUA found; confirm institutional use and current provider terms. | Provider individual-object files; core 10 objects/run ≈128.15 MB (EEG set 41.48 MB + BOLD 86.59 MB + sidecars) in a 600 s example; full 17-object allowlist ≈129.12 MB/run. Up to ~22–44 rest runs → ~2.8–5.7 GB; proposed cap ≤6.5 GB plus small atlas/metadata reserve. | **NO** — total rest run ~286 frames <480; continuous boundaries further reduce usable span (longest inspected 358.17 s < required 1008 s for 480 frames). Concatenating runs is disallowed. |
| **Alternative 1: OpenNeuro ds003768** | OpenNeuro `ds003768`, commit `665a8082e79926822e2fc81622ed35ccb902b388`; DOI `10.18112/openneuro.ds003768.v1.0.0`; [README](https://github.com/OpenNeuroDatasets/ds003768) | 33 healthy participants; anatomical + **two 10-min resting-state sessions** (pre/post visual-motor adaptation) + several **15-min sleep** sessions; 255 EEG recordings in repository tree. | BOLD TR **2.1 s** (official `bold.json`); 10-min rest → at most ~286 frames; 15-min sleep → at most ~429 frames at TR 2.1 s even if completely continuous. | Raw BIDS BrainVision only (no processed derivatives, no `_eeg.json` sidecar in tree): 32-channel MR-compatible Brain Products, R128 = BOLD trigger per README; raw sampling/reference/artifact preprocessing not documented in sidecars and would require full own gradient/pulse/bad-channel pipeline. | Raw `bold.nii.gz` only; no preprocessed fMRI, motion confounds or ROI time series; require own fMRI preprocessing and DiFuMo-64 extraction; sleep sessions are not resting-state. | CC0; public OpenNeuro. | Raw EEG+fMRI+BIDS files; no lightweight processed pair; substantially larger staging/preprocessing burden. | **NO** — maximum run duration <480 frames even for 15-min sleep (and rest is 10 min); no concatenation of two rest runs. |
| **Alternative 2: OpenNeuro ds006040** | OpenNeuro `ds006040`, snapshot commit `fcba697fd4225ffbd735d593d1b7946663e178b4` (local ACM MM registry cites v1.0.2/commit `70db5b1…`; `dataset_description.json` reports v1.0.1 DOI while the current repo snapshot is newer — pin exact version if ever used); [README](https://github.com/OpenNeuroDatasets/ds006040) | 28 healthy adults (18–42 y; mean 27.34±6.58, 16 female per description); tasks include resting eyes-open and eyes-closed (`EO`, `EC`), checkerboard, gradCPT, imagery; raw + large derivatives tree (25,738 entries). | BOLD TR **2.0 s** (`bold.json`); local ACM MM qualification/registry reports **190 volumes** per run in the processed branch (fMRIPrep BOLD, 3.5 mm). 190 frames ≈380 s <480. | Official `eeg.json`: 64 ch system (63 EEG + ECG; `EEGChannelCount=63`), **FCz** reference, raw sampling **5000 Hz**, power-line 60 Hz, `SoftwareFilters: n/a`; preprocessed EEG derivatives exist in tree but raw/online/preprocessing details must be qualified; `_eeg.json` only documents raw. | fMRIPrep-23.0.1 MNI152NLin2009cAsym BOLD (local registry: 190 vols, TR 2.0 s, 3.5 mm); DiFuMo-64 extraction feasible in principle after geometry/atlas verification; derivatives huge. | CC0. | Large full dataset/derivatives (tens of GB); not selected; only tiny metadata accessed. | **NO** — 190 volumes ≈380 s < 480 frames; no concatenation; rest task blocks are short. |

Sources for the two alternatives: official OpenNeuro repository trees and
`README`/`dataset_description.json`/sample `*_bold.json`/`*_eeg.json` fetched
read-only from `raw.githubusercontent.com/OpenNeuroDatasets/...` on
2026-12-17, plus local read-only ACM MM
`acmmm/planning/DATASET_REGISTRY.md` and `MM_1_1_DATASET_QUALIFICATION.md`.
No raw signals or NIfTI payloads were downloaded.

## 2. NATVIEW detailed qualification findings

### 2.1 Independent-cohort and pretraining overlap

- NATVIEW is an independent NKI/Rockland County naturalistic/rest cohort of
  22 adults; the discovery cohort is the NeuroBOLT/VU 22-participant,
  29-scan resting dataset (12 training participants/15 training scans used in
  P1–P3); no shared participants or scan identifiers are documented and the
  acquisition sites/tasks differ. Exact subject-level overlap with pretraining
  corpora is not publicly provable from model cards: CBraMod official
  repository pins pretraining code/data lineage (`preprocessing_tueg_for_pretraining.py`,
  `tueg`/`tuev` dataset code; revision `b9e9610…`) and LaBraM official
  README documents TUEG/TUAB/TUEV preprocessing lineage (`c431221…`). NATVIEW
  is a 2023 NKI research release, not a TUEG/TUAB/TUEV clinical accession;
  **no documented overlap** exists, but exact pretraining sample manifests
  and author confirmation should be recorded as a P4-B qualification item
  before making a pretraining-specific claim. P4 primary is BP vs pretrained
  CBraMod; P3 did not establish pretraining causality.
- NATVIEW participant/session counts in the official provider page are 22
  participants; paper reports two scan sessions per participant (the NEMAR
  mirror reports `sessions_count=3` and `total_files=8,696`,
  `file_size=274,868,366,536` bytes, `subject_count=22`, `tasks` including
  `rest`; that mirror is a separate product and is not silently equated with
  the 2023 NITRC release). Exact eligible rest-run manifest must be frozen
  from the chosen provider release in P4-B.

### 2.2 TR, duration and 480-frame feasibility

- Paper: TR=2.1 s; rest scan = 10 min = 600 s → **≈286 TR slots**, which is
  strictly below **480** contiguous frames required by B1440/N3
  (`480 × 2.1 s = 1008 s = 16.8 min`). This is a hard arithmetic
  impossibility independent of artifacts.
- In the only inspected NATVIEW recording in read-only ACM MM docs
  (`task-inscapes`, not rest), the preprocessed EEG has 10 boundary events
  removing 18.12 s and the **longest continuous segment is 358.168 s**
  (≈170 TR intervals). B720/N3 (240 frames = 504 s) therefore also cannot
  be assumed feasible and is not proposed. Rest runs must be individually
  audited for boundary gaps and retained-volume trigger alignment in P4-B.
- No concatenation across boundaries, runs or sessions is permitted. No
  silent change of the primary budget is permitted; exact B1440/N3
  replication is **INFEASIBLE** in NATVIEW (and in both screened
  alternatives). P4 therefore proposes a transparent duration-scaled
  external protocol (`B_ext = 360` target frames, see protocol/decision).

### 2.3 EEG timing, units, channels and preprocessing

- Raw EEG 64 channels (61 EEG + 2 EOG + 1 ECG), 5 kHz, BrainCap MR,
  international 10–20, FCz reference; data paper describes a 0.5–70 Hz
  bandpass and average reference excluding ECG/EOG; official preprocessing
  pipeline at `a7ac63d` uses FMRIB FASTR (`R128`) gradient removal,
  QRS detection, median pulse template subtraction, 250 Hz downsample,
  non-EEG channel removal, 0.3–50 Hz bandpass, bad-channel and ASR cleanup,
  average reference, ICA/ICLabel. These paper/code filter differences must be
  preserved as documented preprocessing variants; use the provider's
  author-preprocessed derivative as the frozen offline input and do not
  re-run MATLAB preprocessing or invent extra data-dependent filters.
- MNE/EEGLAB unit nuance: BIDS channel table says `uV`, but MNE exposes `.set`
  values in SI volts; convert V→µV **once** when the verified feature
  pipeline expects µV (then `/100` for CBraMod/LaBraM input as in the existing
  verified extractors). Verify against the BIDS sidecar/channel table.
- In the inspected run: 60 post-cleanup channels, 250 Hz, 159,867 samples
  (639.468 s), all finite; average reference per metadata; two EOG and ECG
  removed. Channel mapping to the frozen 26-channel sequence used by P3
  (`CHANNELS` in `pilot/transfer/d1/common.py`) must be verified per scan;
  any participant missing a required channel is ineligible (no imputation).
- Boundary and trigger provenance: original EEGLAB `urevent` has 288 `R128`
  scanner triggers at 2.1 s; 286 link to retained samples (2 lie in removed
  intervals), and offset/boundary restoration reproduces original times to
  <1e-9 s. Use boundary-restored original-time mapping to pair BOLD volumes
  to EEG windows; never treat compacted `.set` as continuous. Run-specific
  dummy-volume/`ndvols` provenance (paper says first five volumes discarded)
  remains unresolved from the inspected files: **P4-B must verify per-run
  retained-volume trigger count and dummy policy before fitting**.

### 2.4 fMRI target / ROI atlas

- NATVIEW processed BOLD is volumetric MNI152 3-mm (inspected: 61×73×61×288
  float32, TR 2.1 s, finite values; CCS pipeline). qform/sform codes both
  scanner-anatomical despite MNI filename; do not rewrite headers as a
  substitute for verification; verify affine/mask/voxel space in P4-B.
- Official NATVIEW optional Schaefer-400 TSV is a network summary, not the
  ordered DiFuMo-64 target array. NeuroBOLT's official target extraction
  (`making_difumo.py`, commit `b51b966…`) uses nilearn
  `fetch_difumo(dimension=64, resolution_mm=2)`, `NiftiMapsMasker`
  (`detrend=True`, `standardize=True`, `standardize_confounds=True`,
  `high_variance_confounds=False`) with motion confounds from
  `func_mcdt.1D`/motion files, then drops global-signal columns to keep the
  64 ordered ROI columns. P4-B must pin nilearn/resampling behaviour, verify
  label order digest, and compare target extraction to verified NeuroBOLT
  conventions; current verified `.work/env/neurobolt-replication` lacks
  `nilearn` (needs isolated pinned addition/approval). No atlas payload was
  acquired in P4-A.
- Target normalization: keep release-direct target values produced by the
  official extractor (no extra filter/normalization/outcome scaling); for
  each training universe compute common training-mean/variance reference
  only from training-role participant targets, never evaluation participants.

### 2.5 Access, license and resource envelope

- Official data portal: NITRC/FCP-INDI; provider files are individual S3
  objects and the provider CSV can be row-filtered. Data/code CC BY 4.0 per
  data paper; FCP/INDI requires NITRC registration and states unrestricted
  noncommercial use; code repository has CC BY-SA 4.0; no dataset-specific
  signed DUA located. Archive/version pinning, institutional research-use
  basis, exact allowlist bytes and fresh receipts are required before P4-B
  transfer.
- Per-run core allowlist observed in ACM MM read-only docs: processed EEG
  `.set` (≈41.5 MB), matching EEG/JSON/channel/event metadata (≈70 KB),
  preprocessed MNI152 3-mm BOLD (≈86.6 MB), BOLD JSON, trigger/physio
  sidecars; optional motion `.1D`, Schaefer/variant files. Expect ≈128 MB
  core per run; for up to 22–44 rest runs ~2.8–5.7 GB; bounded plan cap
  ≤6.5 GB transfer, ≤25 GB peak storage, ≤24 CPU-core-hours, ≤0.5 A6000
  GPU-hour, zero new checkpoints. Details in
  `P4_RESOURCE_AND_ACQUISITION_PLAN.md`.

## 3. Qualification decision

- **NATVIEW: QUALIFIED FOR DURATION-SCALED EXTERNAL VALIDATION, NOT FOR
  EXACT B1440/N3 REPLICATION.** Primary blocker to exact replication is
  arithmetic (10-min TR 2.1 s runs cannot supply 480 contiguous frames).
  Open P4-B blockers: exact rest-run manifest/version, NITRC/institutional
  gate, per-run boundary/trigger/dummy-volume qualification, 26-channel
  mapping/unit parity, DiFuMo-64 extraction/atlas/motion confound
  qualification, nilearn environment, and pretraining-overlap provenance.
- **ds003768: NOT SELECTED.** CC0 and 33 participants, but raw-only 32-ch
  data, no processed fMRI/ROI derivatives, 10-min rest/15-min sleep all
  <480 frames at TR 2.1 s. Higher preprocessing burden and no exact B1440/N3.
- **ds006040: FALLBACK ONLY.** CC0, 28 participants, processed fMRIPrep BOLD
  and 5000 Hz 63-ch/FCz raw EEG with rest EO/EC, but 190 volumes at TR 2.0 s
  is also <480 frames; would require re-pinning version, raw EEG/fMRI
  preprocessing/timing qualification and is large. Use only if NATVIEW fails
  pre-outcome qualification; do not substitute silently.
