# PB-N5D — Extended-Horizon Target Superposition Diagnostics

**Status:** `VERIFIED`

**Scope:** Frozen PB-N5A–F campaign; K={5,10}, H={1,2,4}; 4 rotations, 17 development participants, seeds 2027–2029. Training-only fits and common-support matched evaluation used frozen standardized features/labels, frozen backbone checkpoints and frozen reference offsets. No confirmatory significance or empirical gate is claimed.

## Implementation and verification

- All 12 rotation/seed jobs completed, producing 12 private receipts (`pbn5d_rotation{k}_seed{s}.json`); public aggregates contain 180 arm-summary rows and 440 paired comparisons with anonymous sorted deltas only.
- `H=1` target compatibility was verified against unchanged PB-N4 candidate targets on every rotation/seed and both budgets: 24/24 checks passed with **max absolute error `0.0`**. An initial run using a generic target replay showed up to `1.38e-3` float difference and failed the pre-declared `1e-5` tolerance; the target path was corrected to use the direct PB-N4 block-target formulation and rerun. Intermediate logs are preserved privately; no frozen data, thresholds or reported outcome metrics were altered.
- Independent no-production-import replay (`verify_pbn5d.py`) recomputed all arm summaries and paired participant bootstrap statistics (PCG64 seed 2041, 10,000 draws, shared indices) with **5/5 checks VERIFIED**. Unit tests `test_pbn5df.py` passed **3/3**.

## Key factual results

- `H=1` matches PB-N4 targets exactly as above; horizon-ranking diagnostics are reported separately for H2-vs-H1 and H4-vs-H1 across rotations and K (e.g. candidate Spearman correlations `0.61–0.82`, top-action agreement `0.50–0.77`, sign-reversal fractions `0.085–0.224`; all values are descriptive).
- Public `all_retained` and `common_support` arm summaries and paired comparisons (H1/H2/H4 ridge and MLP vs optimized periodic and PB-N4 B/C controls) are in `CMJ_PBN5D_RESULTS.json` and `CMJ_PBN5D_RESULTS_TABLE.csv`.
- For example, overall-17 K=10 `all_retained` Macro-F1 deltas versus optimized periodic were small with CIs spanning both directions (H2 ridge `+0.0022` `[-0.0033, 0.0082]`, H4 ridge `+0.0032` `[-0.0029, 0.0101]`, H2 MLP `+0.0015`, H4 MLP `+0.0005`). All arms and comparisons are reported without selective gating.

## Artifacts

`pbn5df_core.py`, `run_pbn5d.py`, `test_pbn5df.py`, `aggregate_pbn5d.py`, `verify_pbn5d.py`, `pbn5_stats.py`, `CMJ_PBN5DF_UNIT_TESTS_RECEIPT.json`, `CMJ_PBN5D_RESULTS.json`, `CMJ_PBN5D_RESULTS_TABLE.csv`, `CMJ_PBN5D_INDEPENDENT_REPLAY_RECEIPT.json`, `CMJ_PBN5D_VERIFICATION_RECEIPT.json`, this report. Private receipts/logs/policy weights under authorized `paper-b/pbn5d/`.
