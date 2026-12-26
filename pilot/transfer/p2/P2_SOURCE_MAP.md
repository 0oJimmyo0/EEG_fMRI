# P2 Source Map

P2 is a new, isolated analysis under `pilot/transfer/p2/`. It imports verified
T1 metric/fitting primitives and frozen P1 allocation metadata without editing
P1 or T1. Public-safe code uses synthetic placeholder IDs in tests.

| P2 file | Role |
|---|---|
| `p2_config.py` | Frozen P2 seeds, budgets, families, alpha grids, allocation/inner-selection constants, coverage contract, audit tolerances |
| `p2_common.py` | P2 private paths, verified T1/P1 imports, read-only training-role loader with P2-private temporary manifest, hashing/receipt helpers |
| `p2_sampling.py` | Exact P1 allocation reuse, deterministic three-fold inner split, 9-draw balanced/nested P2-C sampler, start-quantile temporal nesting, waveform-coverage audit, allocation validation |
| `p2_fitting.py` | Allocated-segment preparation, matched three-fold inner alpha selection with exact `2B/3`/`B/3` frames, outer Ridge refit/prediction, metrics |
| `p2_runner.py` | Readiness receipt enforcement, P2-B/P2-B fixed-alpha/P2-C matrix execution, immutable float32 prediction archives, private results, execution receipt |
| `p2_audit.py` | P2-A independent SVD Ridge refit, archive/allocation/metric/interaction audit, alpha diagnostics, waveform-endpoint and coverage audit, execution-vs-regenerated receipt source audit |
| `p2_aggregate.py` | Public-safe (anonymized/sorted participant values) and private aggregation of conditions, interactions, screens, fixed-alpha sensitivity, secondary controls, P2-B vs P1 comparison |
| `p2_verify.py` | Pre-execution unit/compile/allocation/replay/profile gates and `P2_READINESS_RECEIPT.json` |
| `test_p2.py` | Synthetic-only regression tests for balance, nesting, exact budgets, inner sizes, coverage, ridge parity, role enforcement and allocation validation |
| `P2_CONFIG.json`, `P2_FROZEN_PROTOCOL.md`, `P2_SOURCE_MAP.md` | Frozen machine-readable configuration, protocol and source map bound by the readiness receipt |

Reused verified sources (unchanged, hashes bound in the P2 readiness receipt):
`pilot/transfer/t1/core.py` and `pilot/transfer/t1/data.py` provide target
metrics, training-only scaling, participant macro aggregation, Ridge fitting,
deterministic outer folds and the read-only training-role cache loader.
`pilot/transfer/p1/p1_config.py`, `p1_common.py`, `sampling.py` and `fitting.py`
provide frozen P1 constants and exact allocation replay; P1 private outputs are
read only by P2-A and the P2-B comparison.

Prespecified P2 deviations from P1 (not changes to P1 methodology):
1. Inner selection changes from leave-one-participant-out to matched three-fold
   participant-grouped selection in P2-B/P2-C, with fixed `2B/3 : B/3` frames.
2. P2-C uses 9 balanced draws and full-support start-quantile segments instead
   of 3 draws centered in a 480-frame anchor.
3. Fixed-alpha sensitivity at 1/10/100 is reported as a separate prespecified
   arm; it does not replace selected-alpha results.
4. P2-A independently refits final outer models and audits waveform coverage;
   it does not overwrite P1 artifacts.
