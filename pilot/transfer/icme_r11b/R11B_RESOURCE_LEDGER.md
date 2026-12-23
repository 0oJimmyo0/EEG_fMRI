# ICME-R11B Resource Ledger (private/public-safe aggregate)

**Limits:** additional payload ≤25 GB; incremental private storage ≤60 GB; CPU ≤100 core-hours; ≤8 workers; RAM ≤48 GB; GPU 0.

## Current status (Task 2 feasibility complete)
- **Additional payload:** metadata/header-only inspection ~0.085 GB (Gallego `.set` headers/metadata ~0.081 GB; ds002725 public sidecars/EDF headers/NIfTI headers ~0.004 GB) plus task-local official MNE 1.13.2 wheel/install ~0.082 GB; no EDF samples or NIfTI voxels acquired.
- **Incremental private storage:** ~0.44 GB under private R11B run root (metadata/headers + task-local MNE 1.13.2).
- **CPU:** <0.5 core-hours conservative (metadata parsing, verification, task-local MNE install only; R11 concurrent jobs not touched).
- **Workers:** ≤2 for metadata/header fetch/verification (R11 concurrently uses independent workers; no R11 resources modified).
- **GPU:** 0.
- **Failed attempts:** 1 Task 1 verifier substring mismatch (corrected and re-verified; no methodology change). No signal attempts.
- **Public artifacts:** aggregate/source identifiers only; no raw signals, participant identifiers, private paths, hashes, credentials or caches committed.
