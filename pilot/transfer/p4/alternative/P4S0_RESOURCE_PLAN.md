# P4-S0 — Resource, Transfer and Compute Plan (Proposal Only)

Status: **PROPOSAL ONLY — NOT AUTHORIZED, NOT SPENT.** P4-S0 consumed only
lightweight local CPU metadata/source inspection (no Slurm job, no GPU job, no
dataset payload transfer, no feature/target extraction, no model load/training,
no new checkpoints). All caps below are requests for possible future separately
authorized stages; they do not reuse or expand NATVIEW P4-B1 caps automatically.

## 1. Manifest accounting used for planning

| Item | Provider records | Bytes | Notes |
|---|---:|---:|---|
| Full ds006040 v1.0.2 snapshot | 24,942 (24,929 unique) | **729,766,797,903** manifest sum; declared snapshot `size` **185,217,929,633** | **Not reconciled:** snapshot-level field differs from manifest sum; 13 duplicate filename records (DWI non-rest). Not authorized; never acquire. |
| All rest-task files (raw+deriv, all conditions/variants) | 2,072 | **125,345,344,631** | Not authorized; includes raw EEG, graded intermediates, T1w-space BOLD, OFF runs, other derivatives. |
| Tier Q0 metadata/header/event screen | 644 | **466,843,377** | 616 rest JSON metadata sidecars (4,185,737 B) + 28 EOON derivative `anc0qrsrm` `.set` (462,657,640 B); no signal payload by `.fdt`/BOLD. |
| Tier Q1 minimal qualification payload (primary EOON) | **224** | **16,190,249,905** | Exact subclass table below; includes unavoidable `.fdt` (14,097,536,000 B) + fMRIPrep MNI preproc BOLD (1,612,866,489 B). |
| Optional ECON expansion | +224 | **+16,201,233,574** | Only under separately approved protocol amendment; combined 448 objects = **32,391,483,479** B. |
| Optional raw EO BOLD JSON cross-check | +28 | **+80,704** | Tiny metadata add-on if desired. |

Tier Q1 exact subclass bytes (28 runs × 8 objects): EEG `.set` 462,657,640;
EEG `.fdt` 14,097,536,000; EEG `.json` 11,620; MNI preproc BOLD `.nii.gz`
1,612,866,489; preproc BOLD `.json` 4,964; MNI brain mask `.nii.gz` 80,060;
confounds `.tsv` 15,140,077; confounds `.json` 1,953,055. Sum =
**16,190,249,905 B**. These numbers are from the pinned provider manifest and
are provisional until a fresh per-object manifest/SHA-256 receipt is regenerated
before any transfer.

## 2. Proposed resource envelope by stage

| Stage (status) | Transfer cap | Peak private storage cap | CPU cap | GPU cap | New checkpoints |
|---|---:|---:|---:|---:|---:|
| **P4-S0 (this stage; complete)** | 0 dataset bytes (metadata/source HTTP/HEAD only) | N/A (no payload stored; public metadata caches ignored) | lightweight local metadata inspection only; no Slurm allocation | 0 | 0 |
| **Future Q0 metadata/header screen (proposal only)** | ~0.467 GB (644 objects) | ≤2 GB | ≤1 CPU-core-hour | 0 | 0 |
| **Future Q1 minimal technical qualification (proposal only)** | **16.190 GB** (224 objects; ≤20,000,000,000 B decimal cap) | ≤**40,000,000,000 B** (40 GB decimal) | ≤**4 CPU-core-hours** | 0 | 0 |
| **Optional ECON expansion (only if separately approved)** | +16.201 GB (cap ≤20 GB additional) | ≤75,000,000,000 B combined | +≤4 CPU-core-hours | 0 | 0 |
| **Future matched 19-ch discovery bridge + external test (requires separate authorization after all gates)** | 0 new transfer if Q1 already acquired; otherwise same 16.190 GB | ≤40,000,000,000 B (same cap; no duplicate raw copy) | ≤**24 CPU-core-hours** total (target/feature prep, bridge CPU, frozen external evaluation, replay/postverify) | ≤**0.5 A6000 GPU-hour** total (fresh 19-ch frozen CBraMod/LaBraM/random-CBraMod extraction for bridge on existing 12 training participants/15 scans + external runs; expected well below cap; no training) | **0** (reuse verified checkpoints only) |
| Full snapshot or full rest tree | **Not authorized / not proposed** (729.77 GB manifest sum; 125.35 GB rest) | — | — | — | — |

- **Q1 peak-storage rationale:** 16.19 GB raw allowlist + ≤16 GB optional staging
  copy if needed + extracted window/target/array caches/logs (<5 GB expected) +
  safety headroom ⇒ 40 GB decimal cap. Use checksum-verified copies and remove
  redundant staging only within the future isolated run tree; never touch
  existing P4-B1/NATVIEW or ACM MM stores.
- **External compute rationale:** frozen features only, using at most the
  prespecified support/draw frames per run (no extra frame sweep); historical
  verified D1 processed 3 CBraMod models × 15 scans × 501 frames (22,545 rows)
  in 197 s on one A6000 (~0.055 GPU-hour including model load). The 19-channel
  bridge + external runs are smaller in frame rows/model breadth; ≤0.5 A6000
  GPU-hour is a bounded cap, not an expected expenditure.
  CPU cap covers frozen target extraction/parity checks, 960 small B360 Ridge
  units and independent replay; no long GPU queue allocation beyond bounded jobs.
- **No new checkpoints:** reuse existing verified CBraMod checkpoint
  `0792cb80…e517178` and LaBraM checkpoint `7c505838…bc57c37c`; random CBraMod
  seed 12345 state hash recorded before extraction. Zero training/fine-tuning.

## 3. Environment, storage isolation and access conditions

- **Isolated private root (outside Git):** future stage may use a fresh
  owner-only subdirectory under the authorized private work area (not an
  existing P4-B1/NATVIEW/ACM MM directory) with explicit subdirs for raw
  provider allowlist objects, staging, cache, private diagnostics, analysis,
  logs and receipts. Raw objects, per-run diagnostics, participant exposure
  ledger, role assignments, private predictions, caches and logs stay out of
  Git; public commits contain aggregate/public-safe documentation only.
- **Dependency/atlas:** target extraction requires a fresh pinned nilearn/
  Apptainer environment or separately approved isolated environment containing
  nilearn and the official DiFuMo-64 atlas assets; record atlas label digest and
  package hashes in the future readiness receipt. Do not mutate shared
  environments or existing verified P4/P3 environments during P4-S0.
- **Provider/access gates:** OpenNeuro ds006040 v1.0.2 is public CC0; still
  require a fresh provider manifest snapshot, version-bound allowlist, exact
  size/SHA-256 verification, storage/quota confirmation and institutional
  research-use confirmation before any body transfer. The unbounded full dataset
  is excluded; do not use alternative mirrors to override pinned version.
- **Cross-project independence precondition:** before any future Q0/Q1 transfer,
  reviewer must resolve the 16/28 established ACM MM exposure and 12 sealed
  participants or designate a different independently sourced cohort, and grant
  explicit authorization. Q0/Q1 technical qualification cannot fix a failed
  independence gate; failure of this precondition is the current **NO-GO**.

## 4. Verification and stopping controls

1. Fresh readiness receipt must bind exact code/config, pinned snapshot commit,
   224-object allowlist/count/bytes, cap, hash plan, access/independence
   authorization, environment/atlas hashes and stop criteria before any future
   transfer or fitting.
2. No body request without receipt; verify every object size + SHA-256; abort on
   missing/extra/changed object or cap breach. ETags are not cryptographic
   checksums.
3. No feasibility extraction/role assignment/outcome scoring in the technical
   qualification stage unless a separate execution authorization says otherwise;
   at minimum, qualification records per-run eligibility reasons and stops/review
   if <20 eligible or <10 untouched evaluation participants.
4. If a future external test is authorized, it must first complete the matched
   NeuroBOLT 19-channel discovery bridge before external outcome scoring, freeze
   roles and evaluation isolation, run the single prespecified B360 test with
   unchanged thresholds, independently replay/postverify, and stop.
5. P4-S0 spent zero transfer bytes, zero GPU-hours, zero Slurm jobs, zero
   checkpoints and did not modify NATVIEW, P4-B1/P4-R, ACM MM or other branches.
