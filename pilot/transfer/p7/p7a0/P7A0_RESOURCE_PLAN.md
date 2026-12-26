# P7-A0 — Resource, Storage and Environment Plan

Status: **read-only resource/quota audit and planning only, 2026-12-19. No shared environment was modified, no checkpoint or payload was downloaded, no GPU or Slurm job was launched, no scientific fitting/scoring/extraction ran, and no stage beyond P7-A0 is authorized.** All future-stage numbers are planning estimates only.

## 1. Fresh read-only ACCRE quota and storage snapshot (2026-12-19/20 UTC)

`accre_storage` (read-only) reported:

| Scope | Observed usage | Soft quota / limit | Notes |
|---|---|---|---|
| Home (user) | **52.7 GiB** used; **298,589 files** | Soft **186.3 GiB** / 3,000,000 files; hard **232.8 GiB** / 3,500,000 files | ~133.6 GiB headroom to soft quota at audit time (`pan_quota` showed 52.70/186.26/232.83 GiB and 298,550 files shortly before) |
| Nobackup (user) | 32.0 KiB; 1 file | 186.3 GiB / 3,000,000 files | Negligible |
| Group storage `/data/neurogroup` | **24.2 TiB** used (last reported **2026-12-19 19:43:06**) | Quota **25.5 TiB**; limit **25.9 TiB** | ~1.3 TiB headroom under quota (~1.7 TiB to limit); ~94.9% of quota at report time; shared resource, not reserved for this project |
| Global PanFS `df` | 4.0 PiB used (69%) | 5.8 PiB total | ~1.9 PiB available; **not** the project quota and not used to justify growth |

Additional read-only filesystem/workspace observations:

- `.work/t0-transfer` worktree `du -sh`: **65M** at P7-A0 closeout.
- `.work/env` owner/shared project environments: `du -sh` **21G** allocated (includes existing verified P6-A1 environments; do not modify).
- `.work/runs` historical private artifacts: `du -sh` **54G** allocated (not modified).
- P7-A0 private metadata scratch: `du -sh` **218M** allocated, well below the P7-A0 ≤500 MB new metadata/source cap; committed P7-A0 public artifacts add only small text/JSON/Markdown/script bytes. No payload or checkpoint bytes were written.
- `squeue -u "$USER"`: no active jobs at snapshot; login node has no GPU use; `sinfo` showed `batch_gpu` A6000 GRES present (`gpu:nvidia_rtx_a6000` in available/mixed partitions). A6000 capacity is shared/dynamic and must be rechecked before any future job; no lock or allocation is held.
- `pan_quota` path-scoped group queries on the group directory returned no group quota result; **`accre_storage` is the authoritative read-only quota command** and its group storage value is recorded above. `quota -s` returned no usable quota output on this filesystem (consistent with prior ledger entries).

**Storage conclusion:** group storage is ~94.9% utilized with ~1.3 TiB headroom at report time. The proposed ds003768 minimal rest allowlist is only **18,292,039,434 B** (~17.04 GiB), so it fits within headroom in principle, but the shared group limit is tight enough that any future payload gate must declare explicit transfer/peak-storage caps and account incrementally. P7-A0 did not rely on global `df` as quota.

## 2. P7-A0 resource accounting (actual)

| Resource | P7-A0 actual / conservative accounting | P7-A0 cap | Status |
|---|---:|---:|---|
| Participant-level neural/imaging/event payload | 0 B | 0 B | PASS: none downloaded/opened |
| Checkpoint downloads | 0 B | 0 B | PASS: none |
| New metadata/source storage | ~218 MiB du block (private scratch outside Git) + small public artifacts | ≤500 MB | PASS |
| GPU-hours | 0 | 0 | PASS: no GPU job, no login GPU |
| Slurm jobs | 0 | none authorized | PASS |
| CPU core-hours | 0 measured SLURM; conservative interactive accounting **1.0 core-h** | ≤4.0 core-h | PASS under conservative accounting |
| Shared-environment changes | 0 | none | PASS: existing environments untouched |
| Scientific fitting/scoring/extraction/BOLD target decode | 0 | 0 | PASS: none |
| ACM MM modifications | 0 | 0 | PASS |

All metadata work used small public HTTP GET/GraphQL queries and local Python parsing of public text/JSON/TSV/header metadata. No payload was stored in Git or in private payload directories.

## 3. Existing environments and future-stage compatibility (read-only)

- Verified historical environments remain unchanged: `.work/env/neurobolt-replication` (Python 3.11.5, torch 2.12.1/CUDA 13.2, MNE 1.12.1 etc.), `.work/env/p4-external`, `.work/env/labram-pilot`, and P6-A1 isolated qualification environments for M1/M2 (not modified). No new environment was built or needed in P7-A0.
- A future authorized P7-A1 payload gate can reuse existing verified Python/MNE/NIfTI libraries only after fresh scoped version/parity receipts; no shared-environment edits are permitted.
- F3 EEGPT checkpoint remains unresolved/unqualified; F4 REVE requires explicit license acceptance before any checkpoint/environment work; neither was touched.
- Qualified model checkpoints already exist from prior stages; no new checkpoints are planned in P7-A0 or P7-A1 payload gate.

## 4. Planning envelope for a future separately authorized P7-A1 payload/timing gate (estimates only, NOT AUTHORIZED)

If the researcher approves the proposed **ds003768 reduced-budget payload gate** (not exact B1440/N3 replication), a conservative planning envelope is:

- **Transfer:** exact minimal rest allowlist **18,292,039,434 B** (~17.04 GiB); propose cap **≤20,000,000,000 B decimal** for that stage including small atlas/metadata reserve; zero sleep/sourcedata/eye-tracker/derivative payloads; no checkpoints.
- **Peak private storage:** propose **≤30,000,000,000 B decimal** including staging/extracted intermediates/logs, outside Git and cleanable only under future protocol (no deletion of historical artifacts).
- **CPU:** propose **≤24 CPU-core-hours** for acquisition checksum verification, gradient/BCG artifact preprocessing/QC dry qualification, trigger-volume/channel/unit audits, and fMRI/target extraction checks; planning estimate only, refresh with a bounded timing dry-run before committing. No GPU required for payload gate if no neural feature extraction/model inference is included.
- **GPU:** propose **0 GPU-hours** for P7-A1 payload gate unless the researcher separately authorizes a distinct numerical validation; do not execute P6/P7 feature extraction or scientific fitting.
- **Scientific fitting/scoring/BOLD target decode:** **0** in P7-A1; any later scientific replication stage requires a separate protocol freeze and authorization (P7-B/P6-B etc remain not authorized).
- **Environment:** reuse existing verified envs after fresh parity receipts; no shared env edits; no new checkpoints; F3/F4 remains blocked.
- **Group quota check:** re-run `accre_storage` and `df` before any future transfer/execution; group storage headroom (~1.3 TiB) is shared and dynamic. Proposed ≤0.03 TB incremental storage is small relative to headroom but must still be explicitly accounted.

## 5. Risk/resource flags

1. Raw ds003768 EEG at 5000 Hz and raw BOLD require substantial preprocessing; CPU cost is dominated by gradient/BCG artifact correction and QC, not model inference. If a later stage adds neural feature extraction, GPU estimates must be refreshed separately; no GPU work is authorized here.
2. Historical private storage already consumes ~54 GiB du block in `.work/runs`; do not delete historical artifacts. New payloads must live in a fresh isolated private path with explicit caps.
3. Existing P6-A1 private environments/checkpoints remain preserved; no cleanup or modification is authorized.
4. Any conflict between proposed resource caps and actual runtime must trigger a stop/review, not silent cap expansion.
