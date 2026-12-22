# PB-N5 — Ablations and Verification

**Status:** `VERIFIED`  
**Scope:** Final frozen campaign ablations on development-only WEAR participants; no new datasets, no hyperparameter search, no methodology changes, no science recommendations.

## Implemented ablations

- **A1 Ridge without current inertial features/change norm:** 130 continuous features (GRU state, age, normalized offset) + one-hot + feature-by-offset interactions; policy-fit standardization; Ridge alpha=1, fit_intercept=True.
- **A2 Ridge without GRU history:** 603 continuous features (current inertial 600, diff norm, age, normalized offset) + one-hot + interactions; same Ridge fit.
- **A3 Permuted target Ridge:** same features/estimator as B Ridge; within each policy-fit participant independently permuted complete-block utility vectors preserving K-vector structure via PCG64 `SeedSequence([2043,rotation,seed,K,participant])`.
- **A4 MLP utility vs imitation:** reused PB-N4 C utility MLP vs D oracle-action imitation; 32 paired comparisons (4 rotations × 4 budgets × closed-loop/optimistic).
- **A5 Delayed visual availability:** delays 1 and 2 rows for optimized periodic reference and Ridge B; acquisitions at current rows (never retrospective); charge/count at acquisition; delivery at acquisition row + delay carrying acquired row payload; delivery at/after retained end-of-stream discarded but charged (explicitly counted); deliveries update visual mask/embedding/age. 64 delayed-vs-no-delay paired comparisons.
- **A6 History sensitivity Ridge:** fitted first-pass B Ridge from reference-history examples; collected first-pass deployed-policy closed-loop history examples + offline targets on policy-fit participants only; pooled reference and deployed-history examples and refit Ridge once on policy-fit participants only; evaluated closed-loop on evaluation group without evaluation fitting.

## Verification

- Unit tests **3/3 PASSED** (`CMJ_PBN5_UNIT_TESTS_RECEIPT.json`): delayed periodic schedule timing/counts/end-of-stream, candidate-loss single-block direct-rollout parity, frozen PB-N5 contract.
- Independent replay without production imports **6/6 checks `VERIFIED`**, failure_count 0 (`CMJ_PBN5_INDEPENDENT_REPLAY_RECEIPT.json`): all 496 arm summary rows independently recomputed from private PB-N3D/N4/N5 files; delays counts/discard semantics; all 864 paired comparisons recomputed including frozen PCG64 seed-2041 bootstrap indices/CI/counts/Cohen dz/anonymous sorted deltas; post-hoc baseline selection; privacy scan; unit/A4 checks.
- Aggregation failures (CSV field union, duplicate arm metadata, bootstrap RNG initialization per rotation instead of per rotation/K) were diagnosed, fixed without changing frozen methodology/tolerances, and preserved in `CMJ_PBN5_AGGREGATE_FAILURE_RECORD.json`; task outputs were not rerun or retrained. Independent replay matches the frozen per-(rotation,K) bootstrap contract.
- Aggregate results: 496 arm summary rows and 864 paired comparisons; public results aggregate-only; participant IDs/weights/logits/private data remain private. Full tables: `CMJ_PBN5_RESULTS.json`, `CMJ_PBN5_RESULTS_TABLE.csv`, `CMJ_PBN5_PAIRED_COMPARISONS.csv`; consolidated campaign report at `acmmm/paper_b/PB_N3B_PB_N5_CONSOLIDATED_FINAL_REPORT.md`.
- Resource accounting from Slurm job `15475228` and cumulative campaign receipt: `CMJ_PBN5_RESOURCE_ACCOUNTING.json`, `CMJ_CAMPAIGN_RESOURCE_ACCOUNTING.json`.

## Artifacts under `acmmm/paper_b/pbn5/`

`pbn5_ablations.py`, `run_pbn5.py`, `aggregate_pbn5.py`, `build_final_report.py`, `test_pbn5.py`, `independent_replay_pbn5.py`, `CMJ_PBN5_RESULTS.json`, `CMJ_PBN5_RESULTS_TABLE.csv`, `CMJ_PBN5_PAIRED_COMPARISONS.csv`, `CMJ_PBN5_AGGREGATE_FAILURE_RECORD.json`, `CMJ_PBN5_UNIT_TESTS_RECEIPT.json`, `CMJ_PBN5_INDEPENDENT_REPLAY_RECEIPT.json`, `CMJ_PBN5_RESOURCE_ACCOUNTING.json`, `CMJ_CAMPAIGN_RESOURCE_ACCOUNTING.json`, `CMJ_PBN5_VERIFICATION_RECEIPT.json`, `CMJ_CAMPAIGN_FINAL_VERIFICATION_RECEIPT.json`, this report.
