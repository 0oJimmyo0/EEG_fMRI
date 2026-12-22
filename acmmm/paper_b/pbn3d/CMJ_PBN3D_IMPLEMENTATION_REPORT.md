# PB-N3D — Matched-Budget Baselines

**Status:** `VERIFIED`  
**Scope:** Frozen PB-N3C checkpoints evaluated on evaluation groups Gk for K={2,3,5,10}; one visual acquisition per complete K-row block; incomplete final blocks dropped from all arms per budget; thresholds/reference offsets/uniform offsets fitted or selected on policy-fit groups only; no evaluation-group fitting.

## Implemented arms

- Every fixed periodic offset `0..K-1` (current-row acquisition at block start + offset).
- Optimized periodic offset selected by minimum participant-mean CE on policy-fit group only, tie lowest offset; frozen in `CMJ_PBN3D_REFERENCE_POLICY_PARAMS.json` (SHA-bound before PB-N4).
- Uniform random offset: 10 deterministic replicates per rotation/seed/K drawn with PCG64 `SeedSequence([2042,rotation,seed,K])`.
- Signal-change heuristic: sequential current-row controller using policy-fit pooled 75th percentile of row-to-row standardized inertial Euclidean difference norm; fallback final row of complete block.
- Entropy heuristic: sequential current-row controller using policy-fit pooled 75th percentile of natural-log 19-class entropy from separate inertial-only rollout; fallback final row.
- Metrics recorded: visual counts, reads per 1000 rows, acquisition rate, CE, participant-level 19-class Macro-F1, foreground Macro-F1, accuracy, per-class recall, 19×19 confusion matrices (private per-participant), controller overhead (steps, probes/evals, rows scanned, wall time). Public results contain aggregate/seed-level values only.

## Verification

- Unit tests **5/5 PASSED**: fixed periodic counts/offsets, signal/entropy extreme-threshold equivalence to periodic schedules, sequential heuristics/counts/determinism, policy-fit selection contract.
- Independent replay without production imports **7/7 checks `VERIFIED`**, failure_count 0: recomputed reference offsets argmin, random offsets PCG64, policy-fit signal thresholds from standardized cache, per-participant accuracy/Macro-F1/foreground/recall from private confusion matrices, visual counts/overhead sanity, public aggregate matches, privacy and unit receipt checks.
- Slurm PB-N3D array completed 12/12 tasks (2 concurrent A6000 max); resource accounting recorded in `CMJ_PBN3D_RESOURCE_ACCOUNTING.json`.
- PB-N4 frozen reference policy params: private `pbn3d/reference_policy_params.json` SHA recorded in public `CMJ_PBN3D_REFERENCE_POLICY_PARAMS.json`.

## Artifacts under `acmmm/paper_b/pbn3d/`

`pbn3d_baselines.py`, `run_pbn3d.py`, `aggregate_pbn3d.py`, `test_pbn3d.py`, `independent_replay_pbn3d.py`, `CMJ_PBN3D_REFERENCE_POLICY_PARAMS.json`, `CMJ_PBN3D_RESULTS.json`, `CMJ_PBN3D_RESULTS_TABLE.csv`, `CMJ_PBN3D_UNIT_TESTS_RECEIPT.json`, `CMJ_PBN3D_INDEPENDENT_REPLAY_RECEIPT.json`, `CMJ_PBN3D_RESOURCE_ACCOUNTING.json`, `CMJ_PBN3D_VERIFICATION_RECEIPT.json`, this report.
