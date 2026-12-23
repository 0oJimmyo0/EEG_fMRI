# ICME-R11B Resource Ledger (private/public-safe aggregate)

**Limits:** additional payload ≤25 GB; incremental private storage ≤60 GB; CPU ≤100 core-hours; ≤8 workers; RAM ≤48 GB; GPU 0.

## Current status (Task 1 closeout)
- **Additional payload:** metadata/header-only inspection ~0.081 GB (Mendeley listing/pages plus extracted public `.set` metadata/headers and 352-byte NIfTI headers); no signal/voxel payload acquired.
- **Incremental private storage:** ~0.35 GB under private R11B run root (metadata/header extraction only).
- **CPU:** <0.2 core-hours conservative (metadata parsing and verification only; R11 concurrent jobs not touched).
- **Workers:** ≤2 for Task 1 metadata extraction/verification (R11 concurrently uses independent workers; no R11 resources modified).
- **GPU:** 0.
- **Failed attempts:** 1 Task 1 verifier substring mismatch (PDDL text check corrected and re-verified; private metadata extraction retries not signal attempts). No methodology change.
- **Public artifacts:** aggregate/source identifiers only; no raw signals, participant identifiers, private paths, hashes, credentials or caches committed.
