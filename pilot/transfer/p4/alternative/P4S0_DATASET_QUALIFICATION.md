# P4-S0 — Alternative-Cohort Metadata and Source Qualification

Status: **P4-S0 metadata/source qualification only (2026-12-18). COMPLETE.**
No dataset payload, raw signal, BOLD volume, derivative TSV or private cache was
acquired or opened. All claims below come from official publication/source
documentation, pinned BIDS JSON metadata, provider file-manifest records and
read-only committed ACM MM documentation. The companion decision is **NO-GO for
acquisition or external validation under current authorization**; see
[P4S0_SCIENTIFIC_DECISION.md](P4S0_SCIENTIFIC_DECISION.md).

Classification vocabulary: **VERIFIED** = directly established from an
inspected pinned source/metadata record; **FAILED** = a stated eligibility or
source requirement is contradicted or arithmetically impossible; **UNKNOWN** =
not established from metadata/source inspection and must not be inferred from
nominal counts. No `UNKNOWN` item is treated as PASS, and technical
incompatibility is not scientific falsification.

## 1. Candidate and pinned identity

- **Primary candidate:** OpenNeuro **ds006040**, *Sustained Attention Task
  (gradCPT) Dataset using simultaneous EEG-fMRI and DTI*.
- **Pinned release:** snapshot tag **1.0.2**, snapshot Git commit
  `70db5b19189043462a46772e814d70d252e8844d`, DOI
  `10.18112/openneuro.ds006040.v1.0.2`, license **CC0** in
  `dataset_description.json`. The data paper is *Scientific Data* 13, 573
  (2026), DOI `10.1038/s41597-026-06616-6` (PMC13066628), and cites v1.0.1 in
  its Data Availability statement; v1.0.2 is the newer release inspected here
  and must remain the exact pinned version if ever authorized.
- **Provider manifest inspected:** OpenNeuro GraphQL snapshot file list
  (`files(recursive: true)`) comprising **24,942 records / 24,929 unique
  filenames** (13 duplicate records, all in non-rest derivative DWI outputs).
  Sum of per-record object sizes = **729,766,797,903 bytes**; the snapshot-level
  `size` field reports **185,217,929,633 bytes**, which does **not** reconcile
  with the manifest sum and is treated as unreliable. Per-object sizes are used
  for the allowlist proposal; a fresh manifest and SHA-256 receipt are required
  before any future transfer. Representative provider objects returned HTTP 200
  to HEAD-style requests with `Content-Length` equal to manifest size; no object
  body was requested.
- **Bounded comparison only:** OpenNeuro **ds003768** v1.0.13, snapshot commit
  `a3b1ccbc491ab764618bda8611311eb710ebbe38`, DOI
  `10.18112/openneuro.ds003768.v1.0.13`, CC0. It is not a drop-in substitute
  and no acquisition/qualification of it is authorized.

## 2. Source-documented structure and nominal metadata

| Item | Source finding | Status |
|---|---|---|
| Released participants | 28 healthy adults (16 female; mean age 27.34±6.58 y; 23 right-handed). README describes 29 participants recruited with one discontinuation absent from release; the data paper reports 28 participants. Dataset-level count is verified; **participant technical eligibility is not**. | **VERIFIED** (count) / **UNKNOWN** (eligibility) |
| Rest conditions and pairing | Both eyes-open (`EO`) and eyes-closed (`EC`) resting states exist for Scan ON (simultaneous EEG-fMRI) and Scan OFF (EEG-only). Released manifest has 28 raw ON pairs for eyes-open (`EOON` EEG + `EO` BOLD) and 28 for eyes-closed (`ECON` + `EC`), plus 28 OFF EEG runs per condition. Sidecar `TaskName`, `RepetitionTime=2.0 s`, and derivative filenames are consistent across all 56 ON runs. | **VERIFIED** (nominal files/pairing) / **UNKNOWN** (actual per-run synchronization) |
| EEG metadata | All 112 raw rest `_eeg.json` files and all 168 derivative rest `_eeg.json` files report `SamplingFrequency=5000`, `EEGChannelCount=63`, `ECGChannelCount=1`, `EEGReference=FCz`, `PowerLineFrequency=60`, `SoftwareFilters=n/a`. No `channels.tsv` or `events.tsv` exists for rest in the release. | **VERIFIED** (sidecar declarations) / **UNKNOWN** (actual channel labels/order and event tables) |
| EEG derivatives | `derivatives/.../eeg` provides `desc-anc0qrsrm` `.set`+`.fdt`+`.json` for all four rest conditions (168 sets) and `desc-anc0gradrm` for ON conditions only (112 sets). Pinned preprocessing repository commit `1f751e0d1a0154bf64a5951156a49a78453028d6` implements FASTR gradient removal (`R128` scanner event renamed `TR` in the script), ECG-channel exclusion (channel 32), FMRIB QRS detection and median pulse-template subtraction (`ANC=0`); it does not itself show the bandpass described in the paper. | **VERIFIED** (files/source lineage) / **UNKNOWN** (actual filter/unit/finite state) |
| BOLD / fMRIPrep derivatives | Released raw rest BOLD exists for all 28×2 ON conditions, and fMRIPrep-23.0.1 derivatives exist for all 56; derivative `space-MNI152NLin2009cAsym_desc-preproc_bold.json` reports `TR=2.0`, `SliceTimingCorrected=True`, `StartTime=0.965` (106 files) or `0.966` (6 files), `DelayTime` 0.0175–0.0225 s. Motion/confounds TSV+JSON exist for all 56. Actual volume counts, geometry/affine, finite values and ROI coverage were not inspected. | **VERIFIED** (nominal files/sidecars) / **UNKNOWN** (actual volumes/geometry/targets) |
| Publication preprocessing | Paper reports Scan ON FASTR gradient removal, QRS/median pulse removal, no adaptive noise cancellation, and EEGLAB bandpass 0.5–100 Hz; paper reports fMRIPrep v23.0.1 MNI152NLin2009cAsym. Source paper does not document a rest dummy-volume policy. | **VERIFIED** (reported) / **UNKNOWN** (released-file exact filter/dummy state) |

## 3. Requirement-by-requirement qualification

| Requirement / gate | Evidence inspected | Status | Consequence |
|---|---|---|---|
| Exact **B=1440 / N=3** (480 contiguous target frames per run) | TR = 2.0 s, so 480 contiguous frames require 960 s. Nominal rest task length is 360 s in the paper/README (and README quotes 190 TR = 380 s, itself inconsistent). Even the larger nominal reading is <960 s. | **FAILED** | Exact B1440/N3 replication is impossible per run; only the previously declared duration-scaled `B_ext=360` design could be considered. No concatenation is allowed. |
| **B_ext=360 / N=3 (120 contiguous frames)** nominal support | 120 frames at TR 2.0 s = 240 s. If nominal volumes are 180–190 and the run is continuous, 120 frames is arithmetically plausible, but the release itself does not state rest-specific analyzed-volume range, and no rest trigger/event table or actual volume count was inspected. | **UNKNOWN** | Must not infer that 20 participants have 120 contiguous valid frames from nominal duration. |
| Rest-specific **trigger ↔ volume synchronization** | README trigger table documents triggers only for checkerboard and gradCPT; it does not document rest triggers. Paper text says volume triggers were recorded "every 4 seconds", which conflicts with TR=2.0 s and the README/sidecar TR. No rest `events.tsv` or trigger sidecar exists in the manifest. Committed ACM MM documentation reports 190 TR = 190 volumes only for GRAD/IMGRAD runs acquired there, not rest. | **UNKNOWN** | Strict rest trigger detection, spacing, event mapping, dummy-volume provenance and bound/edge validity are unestablished. Count consistency would not be sufficient. |
| **Dummy-volume / starting-volume policy** | No rest-specific dummy-volume statement in official README, data paper, preprocessing repository or provider metadata. | **UNKNOWN** | Must be resolved from provider/author evidence or a predeclared sensitivity gate before any fitting; cannot assume first-five or zero discard. |
| Fixed **standard 10–20 19-channel** common montage in every included rest run | Sidecars declare 63 EEG + 1 ECG and FCz reference. Paper text conflicts on cap count (table says 61 cortical electrodes; methods/README say 63 cortical channels). Actual rest `.set` chanlocs were not opened. Committed ACM MM documentation reports all 19 canonical electrodes present in its acquired GRAD/IMGRAD runs, but those are different task runs and not the rest release; no rest run was inspected there. | **UNKNOWN** | Channel completeness/order per rest run cannot be claimed; no fabrication/interpolation/renaming is permitted. |
| EEG **units, finite values, resampling, 16-s window, preprocessing edges** | Sidecar has no unit field. Derivative `.set`/`.fdt` payloads not inspected. Frozen contract requires explicit unit check, validated resampling and inclusive 16-s window boundary audit plus preprocessing-edge margin (3.358 s is a conservative NATVIEW-derived figure, not independently validated for ds006040's 5000-Hz lineage). | **UNKNOWN** | Requires actual per-run signal/header audit; a conservative margin must be re-derived before qualification. |
| **DiFuMo-64 target** extraction / finite ROI coverage | Official NeuroBOLT extraction code is pinned in P4-A, but no ds006040 target array was inspected. fMRIPrep output affine/qform/sform, mask/atlas coverage and motion-confound handling for these 56 runs are unverified. | **UNKNOWN** | Target extraction must be pinned and tested in a later stage; no target/feature extraction occurred here. |
| **≥20 eligible participants** and **≥10 untouched evaluation participants** | 28 released participants nominal; documented quality attrition exists (README excludes 7 present subjects from paper gradCPT validation; paper reports analysis subsets of 26/21/19 for different checks). No per-run eligibility exists yet. Cross-project audit establishes 16/28 participants already exposed on ACM MM and 12 nominal participants sealed/unavailable there (see [P4S0_INDEPENDENCE_AUDIT.md](P4S0_INDEPENDENCE_AUDIT.md)). | **FAILED** (current cross-project untouched/authorized pool) / **UNKNOWN** (technical eligibility) | Minimum gate is not met and cannot be claimed; 16 exposed participants cannot be called untouched; 12 sealed participants require separate authorization and cannot be opened here. |
| Full-release size/allowlist reconciliation | Provider manifest sum 729,766,797,903 B conflicts with snapshot-level 185,217,929,633 B; 13 duplicate filename records exist. Rest subset alone is 2,072 files / 125,345,344,631 B. | **VERIFIED** (discrepancy) | Use exact per-object allowlist accounting in the minimal-acquisition proposal; never acquire the full snapshot. |

## 4. Documented source inconsistencies (must remain explicit)

1. **Channel count:** paper equipment table says 61 cortical electrodes; paper
   methods/README/sidecars say 63 cortical EEG channels (plus 1 ECG). Actual
   `.set` channel lists are required for resolution.
2. **Trigger spacing:** paper text states volume triggers every 4 seconds; TR is
   2.0 s in the paper table, README, raw/derivative BOLD JSON and committed
   ACM MM QA of GRAD runs. This is an unresolved textual conflict for rest and
   must not be normalized silently.
3. **Rest duration/volumes:** paper Table 1 and README state 360 s rest Scan ON;
   README also states 190 TR at 2 s = 380 s. Actual rest volumes are unverified.
4. **Quality attrition:** README lists 7 present subjects excluded from a paper
   validation; the paper reports different analysis subsets (26 fMRI QC, 21
   gradCPT, 19 checkerboard) and describes bad-channel/trimOutlier exclusion.
   Applicability to rest EEG-fMRI is **UNKNOWN**.
5. **Derivative processing description:** paper describes notch and 0.5–100 Hz
   bandpass plus the released repo script implements FASTR/PAS/ECG exclusion;
   the exact released `.set` state (filter stage, units, any NaN/gap handling)
   was not inspected and must be qualified from the derivative itself.
6. **Provider manifest accounting:** snapshot-level declared size does not match
   the sum of listed object sizes; duplicate filename records are present.

## 5. Bounded metadata comparison with ds003768 (no acquisition)

| Dimension | ds006040 v1.0.2 | ds003768 v1.0.13 (bounded only) |
|---|---|---|
| Pinned snapshot commit / DOI / license | `70db5b1…` / `10.18112/openneuro.ds006040.v1.0.2` / CC0 | `a3b1ccb…` / `10.18112/openneuro.ds003768.v1.0.13` / CC0 |
| Nominal participants | 28 released; rest EO/EC both scan ON and EEG-only OFF | 33; 2 rest runs per participant + sleep runs (189 sleep BOLD; 255 EEG recordings total) |
| Nominal rest duration / TR | 360 s stated (190 TR stated = 380 s inconsistency), TR 2.0 s | 600 s sidecar `RecordingDuration`; TR 2.1 s |
| EEG documentation | 5000 Hz sidecar, 63 EEG+1 ECG+FCz (paper table conflicts 61 vs 63) | Sidecar `task-rest_eeg.json` says **250 Hz**, 30 EEG + 1 EOG + 1 ECG, FCz; README says **5000 Hz** / 32-channel — unresolved source conflict |
| Derivatives | fMRIPrep BOLD, confounds, author EEG `anc0qrsrm`/`anc0gradrm` | **No derivatives directory** (raw BrainVision/NIfTI + sourcedata sleep staging only); no processed fMRI or ROI targets |
| Rest-specific trigger/timing | Documented triggers omit rest; unknown | README states R128 = BOLD trigger; raw-only, no processed volume/event tables; unverified |
| Substitutability | Candidate for qualification only; currently NO-GO (see decision) | Not selected; requires full own EEG/fMRI preprocessing, separate protocol, new resource/authorization; not a drop-in alternative |

## 6. Qualification verdict

- **ds006040 v1.0.2 is metadata-identifiable and nominally relevant** (CC0, 28
  participants, paired EO/EC rest with fMRIPrep BOLD and 5000-Hz derivative EEG),
  and exact B1440/N3 is **FAILED** arithmetically while a duration-scaled B360
  design is only nominally plausible.
- **Actual eligibility is not established:** common montage, rest trigger/volume
  parity, dummy-volume provenance, strict timing, finite signals/units,
  preprocessing edges, contiguous ≥120-frame support and DiFuMo-64 target quality
  are all **UNKNOWN** pending a separately authorized acquisition/qualification.
- **Current eligibility gate fails on cross-project independence:** committed
  ACM MM documentation establishes prior exposure of 16/28 participants and
  leaves 12 nominal participants sealed; the untouched/authorized pool needed for
  ≥20 eligible / ≥10 untouched evaluation participants is not available under
  current authorization.
- No dataset files were acquired during P4-S0. The next decision is in
  [P4S0_SCIENTIFIC_DECISION.md](P4S0_SCIENTIFIC_DECISION.md); the conditional
  object allowlist is in [P4S0_MINIMAL_ACQUISITION_PLAN.md](P4S0_MINIMAL_ACQUISITION_PLAN.md).
