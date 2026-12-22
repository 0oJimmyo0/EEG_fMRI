# PB-N3B — WEAR Development Cohort

**Status:** `VERIFIED`  
**Base HEAD:** `a4641ae6c207c00cbb38471c0d7b5d621d03bc16`  
**Scope:** Development-only participants `sbj_1..sbj_17`. Reused PB-N3A `sbj_1`/`sbj_2` features and annotations read-only; acquired only `sbj_3..sbj_17` individual inertial and I3D files from the verified official endpoint. No `sbj_0` feature access, test partitions, raw video, combined features, full archive or checkpoints.

## Completed PB-N3B work

- Froze complete campaign specification `CMJ_PBN3B_CAMPAIGN_SPEC_FROZEN.json` (SHA `b93368a0...`) and bounded acquisition manifest `CMJ_PBN3B_ACQUISITION_MANIFEST.json` (SHA `458a9e76...`) before feature payload download.
- Acquired 30 new files for `sbj_3..sbj_17` (`1,922,473,024 B`); verified HTTP lengths, byte sizes, SHA-256, `allow_pickle=False`, shapes `(T,600)` inertial / `(T,2048)` visual, float64, finite values, participant identity, official window counts and nominal temporal support. All 34 development feature files (`2,191,086,656 B` on disk) verified; PB-N3A files hash-verified unchanged.
- Frozen dev groups: G0 `{1,5,9,13,17}`, G1 `{2,6,10,14}`, G2 `{3,7,11,15}`, G3 `{4,8,12,16}`. For rotation `k=0..3`: evaluation `Gk`, policy fitting `G(k+1 mod 4)`, backbone training remaining two groups; exact disjoint partition verified.
- New wrappers without changing PB-N3A: `pbn3b_wrappers.CurrentRowAcquisitionWrapper` requires visual authorization `feature_row == event_tick`, rejects retrospective and future-row authorization, enforces chronological event ticks, delegates strict views to unchanged PB-N3A, and validates current-row schedules. `DevAnnotationStore` enforces half-open annotation intervals, midpoint `0.5*t+0.5` activity assignment, implicit null class 0, 19-class mapping, chronological sorted intervals and rejects conflicting overlapping annotations. Labels remain separate from policy/model inputs.
- Preserved provenance flags: I3D internal receptive field, optical-flow support and upstream normalization fit remain unverified; nominal window-end availability and separate PB-N5 delayed availability are frozen.

## Verification

- Unit tests **7/7 PASSED** (`CMJ_PBN3B_UNIT_TESTS_RECEIPT.json`).
- Independent replay without production imports **7/7 checks, `VERIFIED`**, failure_count 0 (`CMJ_PBN3B_INDEPENDENT_REPLAY_RECEIPT.json`).
- Data verification summary `VERIFIED`; test/verification receipts and report hashes bound in `CMJ_PBN3B_VERIFICATION_RECEIPT.json`.
- Transfer accounting for PB-N3B: **1,922,473,024 B** new transfer (cumulative PB-N3A+PB-N3B = 2,191,308,252 B < 8 GB); private storage includes all development features/checkpoints under authorized roots (<30 GB). No Slurm GPU use in PB-N3B.

## Artifacts under `acmmm/paper_b/pbn3b/`

`CMJ_PBN3B_CAMPAIGN_SPEC_FROZEN.json`, `CMJ_PBN3B_ACQUISITION_MANIFEST.json`, `CMJ_PBN3B_CHECKLIST.json`, `acquire_pbn3b_features.py`, `verify_pbn3b_data.py`, `pbn3b_data.py`, `pbn3b_wrappers.py`, `test_pbn3b.py`, `independent_replay_pbn3b.py`, `CMJ_PBN3B_DATA_VERIFICATION_SUMMARY.json`, `CMJ_PBN3B_UNIT_TESTS_RECEIPT.json`, `CMJ_PBN3B_INDEPENDENT_REPLAY_RECEIPT.json`, `CMJ_PBN3B_VERIFICATION_RECEIPT.json`, this report. Private receipt: authorized private `pbn3b/receipts/data_verification_receipt.json`.
