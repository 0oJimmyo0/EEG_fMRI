# ICME-R11D Resource Ledger

**R11D caps:** payload ≤20 GB; incremental private storage ≤45 GB; CPU ≤100 core-hours; ≤8 workers; RAM ≤48 GB; GPU 0.
Preserve all R11B/R11C artifacts; no author contact, restricted access, scientific feature extraction, prediction, model fitting, outcome inspection, or R12 experiments.

## Task 1 (metadata audit)
- **Signal payload acquired:** `0 B` (metadata/header cache only; no XP2 signal payload).
- **Official-source metadata downloads (private):** OpenNeuro tag/commit JSON and Europe PMC full-text XML (~0.15 MB total).
- **Incremental R11D private storage:** ~`0.25 MB` (private audit + downloaded metadata); prior R11B private root remains ~2.4 GB read-only, total well below 45 GB.
- **CPU:** <0.01 core-hours (metadata parsing + independent verifier); 1 worker; RAM <1 GB; GPU 0.
- **Verification:** Task 1 independent receipt PASS 35/35.
- **Failed attempts:** none.
