# P4-S0 — Minimal Acquisition Proposal (Proposal Only)

Status: **PROPOSAL ONLY — NOT AUTHORIZED, NOT EXECUTED.** Zero ds006040 or
ds003768 objects/payloads were acquired in P4-S0. This plan identifies the
smallest version-bound provider object set that could test actual technical
eligibility if a future reviewer separately resolves the independence/access
and resource gates. Its existence does **not** override the **NO-GO** decision in
[P4S0_SCIENTIFIC_DECISION.md](P4S0_SCIENTIFIC_DECISION.md).

## 1. Version-bound provider baseline

- **Dataset/release:** OpenNeuro ds006040 snapshot **1.0.2**, Git commit
  `70db5b19189043462a46772e814d70d252e8844d`, DOI
  `10.18112/openneuro.ds006040.v1.0.2`, CC0. Any other tag/commit is out of
  scope and aborts the proposal.
- **Manifest basis:** OpenNeuro GraphQL snapshot file list (24,942 records /
  24,929 unique filenames; per-record size sum 729,766,797,903 B). Per-object
  sizes, not the unreconciled snapshot-level 185,217,929,633 B field, are used.
  A fresh private manifest must be generated from the exact pinned snapshot
  before any future transfer; every object requires exact path, declared size
  and local SHA-256 verification. Provider ETags are not cryptographic
  checksums.
- **Condition policy:** the primary allowlist targets the **eyes-open rest Scan
  ON** condition (`EOON` EEG paired with `EO` BOLD), matching the eyes-open rest
  primary orientation of P4. Eyes-closed (`ECON`/`EC`) is **not** auto-substituted;
  it is a separate optional expansion requiring a new reviewer decision because
  changing rest condition would be a protocol amendment. No other task
  (checkerboard, gradCPT, imagery, gradCPT+imagery) is in scope.

## 2. Full-release vs rest subset vs minimal qualification

| Scope | Provider objects | Exact/declared bytes | Relationship to proposal |
|---|---:|---:|---|
| Full ds006040 v1.0.2 snapshot (all tasks, raw+derivatives, DWI, T1w) | 24,942 records (24,929 unique) | Manifest sum **729,766,797,903 B**; snapshot-level declaration 185,217,929,633 B (unreconciled) | **Never acquire / out of scope.** Includes 172+ GB DWI, large raw/derivative EEG, other tasks. |
| All rest-task files (raw+derivative, all four EEG conditions, all derivative variants) | 2,072 files | **125,345,344,631 B** | **Out of scope.** Includes raw EEG, `gradrm` intermediate, T1w-space BOLD, boldrefs, segmentation/other derivatives, OFF runs not needed. |
| **Tier Q0 — metadata/header/event screen (no signal payloads)** | 616 rest JSON sidecars + 28 derivative `desc-anc0qrsrm` rest `EOON` `.set` containers (= **644 objects**) | **466,843,377 B** (~0.467 GB decimal) | Smallest first screen: BIDS metadata plus EEGLAB `.set` header/event contents for the 28 EOON runs. Does **not** establish actual signal/finite/target eligibility; cannot by itself satisfy the gate. |
| **Tier Q1 — minimal technical qualification payload (primary EOON)** | **224 derivative provider objects** (28 runs × 8 objects/run) | **16,190,249,905 B** (~16.190 GB decimal) | Smallest object set proposed to establish actual technical eligibility for the 28 nominal participants' primary eyes-open paired rest runs: montage/events/finite EEG/window support + actual BOLD volume/geometry/mask/confounds/target coverage. Still does not authorize fitting/outcomes. |
| Optional ECON expansion (only if separately approved protocol amendment) | Another 224 derivative objects | **+16,201,233,574 B**; combined 448 objects = **32,391,483,479 B** | Not part of primary request; no condition cherry-picking based on outcomes. |
| Optional raw BOLD JSON metadata for EO | 28 small JSON files | 80,704 B | Useful cross-check of original TR/geometry vs fMRIPrep sidecars; tiny optional add-on. |

## 3. Exact Tier Q1 allowlist (version-bound)

All paths are under the pinned OpenNeuro ds006040 v1.0.2 snapshot commit; `sub-*`
denotes the **28 released participant directories** (one recruited ID is
absent; no per-ID list is committed). No raw EEG `.set`/`.fdt`, no `gradrm`
intermediate, no T1w/MNI `space-T1w` BOLD, no boldref, no aparcaseg/aseg, no
anatomical T1w, no DWI, no behavioral/demographic/BFI tables, no other tasks
and no derivatives outside the patterns below are included.

| # | Exact provider path pattern | Objects | Bytes | Why required |
|---:|---|---:|---:|---|
| 1 | `derivatives/sub-*/eeg/sub-*_task-EOON_run-1_desc-anc0qrsrm_eeg.set` | 28 | 462,657,640 | EEGLAB header/events/chanlocs container (channel labels/order, trigger/boundary events, units metadata if present; =0.46 GB vs 14 GB signal). |
| 2 | `derivatives/sub-*/eeg/sub-*_task-EOON_run-1_desc-anc0qrsrm_eeg.fdt` | 28 | 14,097,536,000 | **Unavoidable signal payload:** actual EEG sample values needed to verify finite values, duration/boundaries, resampling/windowing, strict timing and later extract frozen 19-channel features. No separate event/TSV sidecar exists for rest. |
| 3 | `derivatives/sub-*/eeg/sub-*_task-EOON_run-1_desc-anc0qrsrm_eeg.json` | 28 | 11,620 | Sidecar declarations (5000 Hz, 63 EEG+1 ECG, FCz, 60 Hz). |
| 4 | `derivatives/sub-*/func/sub-*_task-EO_run-1_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz` | 28 | 1,612,866,489 | **Unavoidable target payload:** actual volume count/dimensions, finite ROI values, geometry/mask coverage and DiFuMo-64 target extraction; no rest volume table or `scans.tsv` exists in release. |
| 5 | `derivatives/sub-*/func/sub-*_task-EO_run-1_space-MNI152NLin2009cAsym_desc-preproc_bold.json` | 28 | 4,964 | Derivative TR=2.0, slice-timing correction/start/delay fields. |
| 6 | `derivatives/sub-*/func/sub-*_task-EO_run-1_space-MNI152NLin2009cAsym_desc-brain_mask.nii.gz` | 28 | 80,060 | Target mask/atlas coverage sanity check (small). |
| 7 | `derivatives/sub-*/func/sub-*_task-EO_run-1_desc-confounds_timeseries.tsv` | 28 | 15,140,077 | fMRIPrep motion confounds required by the official DiFuMo extractor contract and row-count/NaN sanity; tiny relative to payload. |
| 8 | `derivatives/sub-*/func/sub-*_task-EO_run-1_desc-confounds_timeseries.json` | 28 | 1,953,055 | Sidecar for the confounds columns (metadata only). |
| | **Total Tier Q1** | **224** | **16,190,249,905** | |

**Unavoidable signal-bearing rationale:** per-run technical eligibility cannot
be inferred from nominal duration/channel counts or BIDS JSON alone. The 5000-Hz
`.fdt` EEG payload is required to test finite samples, boundary/trigger timing,
strict resampling-edge support and ≥120 contiguous valid frames; the fMRIPrep
MNI BOLD payload is required to test actual volumes/geometry/mask/ROI coverage
and finite targets because no rest event/volume table exists. These two classes
account for 15,710,402,489 B (~97.0%) of Q1. If a future reviewer wants a
smaller first gate, Tier Q0 (0.467 GB) can reject obvious metadata/channel/event
failures before Q1, but Q0 **cannot** establish eligibility or replace Q1.

**Tier Q0 exact contents:** all 616 rest JSON metadata sidecars (4,185,737 B:
raw/derivative EEG/BOLD/brain-mask/confounds JSON, no data TSV) plus the 28
derivative `desc-anc0qrsrm` `EOON` `.set` containers (462,657,640 B) =
644 objects, 466,843,377 B. If `.set` cannot be parsed for chanlocs/events
without `.fdt` (not tested here), stop and report rather than silently acquiring
payloads. Root public docs are already inspected and are <20 KB each.

**Separate non-dataset asset:** DiFuMo-64 official nilearn atlas maps and the
pinned NeuroBOLT extractor assets/model checkpoints (existing verified
CBraMod/LaBraM checkpoints only; zero new checkpoints) are not provider
ds006040 objects. They must be pinned by a fresh environment/atlas receipt
before any future target/feature step; no new model training or checkpoint is
proposed.

## 4. Storage, transfer, compute and environment envelope

| Resource | Tier Q0 (screen only) | Tier Q1 (minimal qualification) | Conditional future external test after separate authorization | Optional ECON expansion |
|---|---:|---:|---:|---:|
| Provider transfer (decimal bytes) | ~0.467 GB | **16.190 GB** (224 objects) | 0 new transfer if reuse Q1; else same 16.190 GB | +16.201 GB |
| Peak private storage | ≤2 GB | ≤**40,000,000,000 B** (40 GB) proposed cap (raw 16.2 GB + working/staged caches + logs) | ≤40 GB within same cap; no extra raw duplicate | ≤75 GB combined cap if authorized |
| CPU | ≤1 CPU-core-hour | ≤**4 CPU-core-hours** (metadata/event/channel/signal checks, target verification, no fitting/outcomes) | ≤**24 CPU-core-hours** (fresh 19-ch target/feature extraction, matched discovery bridge CPU portions, single frozen external evaluation/replay) | add ≤4 CPU-core-hours |
| GPU | 0 | **0** | ≤**0.5 A6000 GPU-hour** including fresh frozen 19-ch feature extraction on discovery bridge + external runs; no training, no new checkpoints | 0 extra training |
| Checkpoints | 0 | 0 | 0 new; reuse verified CBraMod/LaBraM only; random-CBraMod seed state hash recorded | 0 |
| Slurm/active jobs | none | none in P4-S0; future bounded CPU job only after receipt | future bounded job only after separate receipt | none in P4-S0 |

- **Private root (outside Git):** proposed isolated owner-only tree under the
  authorized private work area (e.g. a new subdir under
  `.work/runs/p4-external-validation/` only after separate authorization; no
  existing P4-B1/NATVIEW files or ACM MM directories may be overwritten or
  reused). Raw provider objects, per-run diagnostics, participant-level exposure
  ledger, roles, caches, predictions and logs remain outside Git.
- **Environment:** the verified P4 external environment historically lacked
  `nilearn`; any future target extraction requires a fresh pinned nilearn/
  Apptainer environment and atlas digest receipt. No shared-environment change or
  package installation occurred in P4-S0.
- **Verification before any future body transfer:** fresh scoped readiness
  receipt binding exact provider manifest, 224-object allowlist/count/bytes,
  access/license confirmation (CC0 public release), isolation/independence
  authorization, storage cap, SHA-256 manifest plan and stop conditions. Every
  object must pass size + SHA-256 verification; missing/extra/changed objects
  abort. No acquisition or fitting may start in P4-S0.

## 5. What this proposal does and does not authorize

- **Does:** define the smallest exact version-bound object set for a future
  technical qualification of 28 nominal primary EOON runs, with transparent
  byte accounting, signal-payload rationale and resource caps.
- **Does not:** authorize any transfer, opening of dataset files, role
  assignment, feature/target extraction, fitting, outcome scoring, use of the
  12 sealed ACM MM participants, use of 16 previously exposed participants as
  untouched confirmation, modification of ACM MM/NATVIEW artifacts or automatic
  progression. Under current authorization and exposure evidence the scientific
  recommendation is **NO-GO**; see
  [P4S0_SCIENTIFIC_DECISION.md](P4S0_SCIENTIFIC_DECISION.md).
