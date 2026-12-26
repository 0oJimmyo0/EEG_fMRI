# ICME-R9 Resource Ledger

**Updated UTC:** 2026-12-22T15:12:21Z. Caps are R9; prior stage roots preserved read-only.

| Resource | Cap | Measured usage | Status |
|---|---|---|---|
| Additional payload | ≤10 GB | **0 B** (no new downloads/acquisition; existing R2A/R7/R8/P7 private inputs reused read-only) | PASS |
| Incremental private storage | ≤60 GB | **2,117,159,144 B** (2.117 GB decimal) R9 private root; R8 14.62 GB root not modified/counted as incremental | PASS |
| CPU core-hours | ≤150 | conservative vector-scaled estimate **1.318 CPU-h** (`total_wall_s≈1185.8` ×4 safety; actual spatial threads=1/3 processes; fixed synthetic ~93.6 s; audits ~few s) | PASS |
| RAM | ≤48 GB | observed 3 concurrent spatial processes ~1.5–1.6 GB RSS each (~4.8 GB total) during motion; registration/ROI single-process <~3 GB; under cap | PASS |
| Concurrent CPU workers | ≤8 | max **3** concurrent alias processes (each SimpleITK threads=1) | PASS |
| GPU | 0 | **0 GPU** used | PASS |
| Task-local dependencies | task-local only | **0 new installs/downloads**; reused existing task-local R8 SimpleITK 2.5.7 via read-only PYTHONPATH and existing private P7 mne113 env; shared env unchanged | PASS |
| Failed attempts | counted/preserved | **3** preserved under private `attempts/` (failed_freeze_relative_path, failed_identity_map_inversion, failed_spatial_mean_local_scope) | PASS |

- Fixed-projector fresh synthetic verification: 8 fixture×window checks PASS (seeds 9101–9104; max equivalence residual 3.11e-14 µV).
- ds003768 spatial recovery: 3/3 motion/registration/ROI+independent LS PASS; aligned crop/targets private only; public-safe reports/hashes only.
- MULTI-CLARID Task 2/3 skipped; no cohort acquisition/preparation performed. Author clarification unsent.
- Prior R8 root / R2A / P7 roots read-only; no shared environment or frozen artifact modified; no checkpoints/model fitting/outcome access.
