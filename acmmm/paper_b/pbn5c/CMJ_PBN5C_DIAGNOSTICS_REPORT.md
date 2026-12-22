# PB-N5C — Temporal Redundancy Diagnostics

**Status:** `VERIFIED`  
**Scope:** Frozen-model/development-data diagnostics for K={2,3,5,10}; no new models or methodology changes.

## Outputs and checks

- CPU diagnostics (`CMJ_PBN5C_CPU_RESULTS.json`): feature cosine similarity lags 1/2/5/10/20/40 rows; within-activity stable vs transition-region feature-change distributions (transition = midpoint within 2.0 s of annotation-state change); activity duration/transition frequency/background fractions; every periodic offset performance from frozen PB-N3D private metrics; matched-retained-row comparisons (inertial-only, full-visual, optimized periodic, uniform random) on identical `T_keep` rows; prediction persistence/accuracy by age since visual observation (optimized periodic and Ridge B K=10); stable-inside-activity vs transition-region performance for frozen arms.
- GPU candidate/rollout diagnostics (`CMJ_PBN5C_RESULTS.json`, private raw arrays under authorized `pbn5c/`): candidate utility variance, positive-action frequency, block-oracle CE gain, Ridge/MLP MSE, per-block Spearman, pairwise ranking accuracy, top-action agreement, realized CE regret vs PB-N4 diagnostic oracle, and candidate CE-improvement/classification-correctness association; all 4 rotations × 3 seeds × K={2,3,5,10}.
- Independent replay `verify_pbn5c.py` (no production imports) recomputed all metrics/associations/aggregates from frozen private logits, annotations, standardized features, and saved raw candidate arrays (`8/8` checks `VERIFIED`, zero discrepancy beyond 1e-8 tolerance).
- Unit tests `3/3 PASSED`. Earlier diagnostic script offset-selection bug and raw float32 prediction storage precision issue were corrected before final verification; no frozen outputs/methodology changed.

## Artifacts

`pbn5c_common.py`, `run_pbn5c_cpu.py`, `run_pbn5c_gpu.py`, `aggregate_pbn5c.py`, `verify_pbn5c.py`, `test_pbn5c.py`, `CMJ_PBN5C_CPU_RESULTS.json`, `CMJ_PBN5C_RESULTS.json`, `CMJ_PBN5C_UNIT_TESTS_RECEIPT.json`, `CMJ_PBN5C_INDEPENDENT_REPLAY_RECEIPT.json`, `CMJ_PBN5C_VERIFICATION_RECEIPT.json`, this report.
