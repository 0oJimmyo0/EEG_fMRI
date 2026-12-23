# ICME-R10 Versioned Correctness Repair Record

## Repair 005 — bootstrap percentile indexing bug (post-observation, no methodology change)

- **Finding:** During independent-verification audit of the percentile bootstrap, the helper computed `boot_idx @ x / n` (integer index vector dot values) instead of resampling participant values with `x[boot_idx].mean(axis=1)`. As a result, pre-repair bootstrap percentile intervals were misplaced; point estimates, paired t tests/CIs, exact sign-flip p-values, Holm adjustments, controls and all classifications were unaffected because they do not use this helper.
- **Preserved evidence:** Original frozen `r10_stats.py` and `r10_analyze.py` remain byte-identical to the pre-outcome freeze manifest. Old outputs are preserved privately under `attempts/005_r10_bootstrap_indexing/` (`R10_ANALYSIS_PRIVATE_old.json`, `R10_ANALYSIS_SUMMARY_old.json`), and the prior public commit `556e0c9d0d5a3f4bf3590d9456167257d63ef47c` remains in history (no force-push/history rewrite).
- **Repair:** Added `r10_stats_v2.py` (bootstrap changed to `x[boot_idx].mean(axis=1)`) and `r10_analyze_v2.py` wrapper that reruns the frozen analysis functions with the corrected bootstrap helper; `r10_independent_verify.py` independently corrected its own bootstrap implementation. Protocol, config, thresholds, metrics, estimand, allocations, tests and classifications were not changed.
- **Corrected primary bootstrap 95% CI:** `[0.00302038, 0.00588966]` (paired-t 95% CI `[0.00281859, 0.00615502]`, mean `0.00448681`).
- **Scope:** Only bootstrap percentile interval fields in public/private aggregate summaries were updated; all main/point/statistical/classification conclusions unchanged.

## Earlier preserved verifier/debug attempts

Private `attempts/001–004` record verifier loading-order, float32 centering precision, missing LaBraM autocast and a debug pooling helper error; each was corrected without weakening production tolerances or changing methodology.
