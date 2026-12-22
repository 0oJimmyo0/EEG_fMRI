# PB-N5F — Deployable Variable-Density Policies

**Status:** `VERIFIED`

**Scope:** K={5,10}; restricted (4-pair) and flexible (6-pair) families; policies A timing/age ridge, B full ridge, C MLP utility, D MLP imitation, E permuted-target ridge, F uniform-random candidate (10 replicates); all 4 rotations × 17 development participants × seeds 2027–2029. Frozen features/labels/checkpoints/reference offsets only; no backbone retraining or empirical gate.

## Completion and verification

- 12/12 rotation/seed jobs completed; all saved policy files match recorded SHA-256 hashes. Public aggregation produced 320 arm-summary rows and 1,468 paired comparisons with shared PCG64(2041) 10,000-draw participant bootstraps and anonymous sorted deltas only.
- Independent no-production-import replay (`verify_pbn5f.py`) passes **5/5 checks VERIFIED**; inherited PB-N5D unit tests `3/3 PASSED`.
- Aggregation initially duplicated overall flexible-minus-restricted comparison rows because that comparison was emitted inside the family loop; corrected indentation removed the 12 duplicates (1,480 → 1,468) before final verification. `visual_count` for N5E oracle comparators, absent from raw comparator metric dictionaries, is reported as the identical-support observation count `n_rows/K` from the logged `n_rows`; all other metrics come directly from receipts.

## Key descriptive results (no confirmatory significance claim)

- Overall-17 K=10 flexible-family Macro-F1: A `0.6393`, B `0.6397`, C `0.6405`, D `0.6391`, E `0.6398`, F `0.6408`; comparators optimized periodic `0.6386`, PB-N4 B ridge `0.6426`, PB-N4 C MLP `0.6426`, PB-N3D entropy heuristic `0.6428`.
- Overall-17 K=10 feature-conditional contrasts for flexible B/C/D vs timing/age or permuted-target ridge are near zero with CIs spanning negative and positive values (e.g. C vs A `+0.0012` `[-0.0033, 0.0057]`; C vs E `+0.0008` `[-0.0024, 0.0042]`). Flexible-minus-restricted contrasts are likewise small and directionally mixed across arms and K.
- All arm summaries and paired comparisons, including all comparators (optimized periodic, PB-N3D random/signal/entropy, PB-N4 B/C, PB-N5E reference-history and closed-loop diagnostic oracles), are reported in `CMJ_PBN5F_RESULTS.json` and `CMJ_PBN5F_RESULTS_TABLE.csv`.

## Artifacts

`run_pbn5f.py`, `aggregate_pbn5f.py`, `verify_pbn5f.py`, `CMJ_PBN5F_RESULTS.json`, `CMJ_PBN5F_RESULTS_TABLE.csv`, `CMJ_PBN5F_INDEPENDENT_REPLAY_RECEIPT.json`, `CMJ_PBN5F_VERIFICATION_RECEIPT.json`, this report. Private receipts, logs and policy weights under authorized `paper-b/pbn5f/`.
