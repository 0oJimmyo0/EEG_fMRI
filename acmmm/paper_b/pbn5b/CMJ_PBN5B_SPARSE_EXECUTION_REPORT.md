# PB-N5B — Genuine Sparse Visual Execution Audit and Benchmark

**Status:** `VERIFIED`

**Scope:** Cached-feature execution only; no camera/video-encoder physical energy-saving claim. Frozen backbone/policies, rotation 0, participant sbj_1 for parity (K={2,3,5,10}) and participants sbj_1/sbj_5 for K=5 matched dense-vs-sparse benchmark.

## Parity, invariance and isolation

- `CMJ_PBN5B_PARITY_RESULTS.json`: all **24 cases VERIFIED** (4 fixed schedules + 3 learned policies × 4 budgets). Maximum logit absolute difference `0.0`, action mismatches `0`, authorized-index failures `0`, hidden max difference `0.0`.
- Sparse path fetches and projects only authorized visual rows; masked visual payloads replaced by NaN leave sparse logits/actions unchanged (max corruption difference `0.0`). Learned-policy decision isolation confirmed: no store fetch occurs during action selection before the block decision.
- Fixed-schedule checks include inertial-only (0 visual rows), full-visual dense reference, and optimized periodic offset; learned-policy checks compare dense and sparse closed-loop trajectories on identical support.

## Matched benchmark

- `CMJ_PBN5B_BENCHMARK_RESULTS.json`: 16 records (2 participants × 4 policies × dense/sparse), 5 warmup + 20 timed trials each on an NVIDIA RTX A6000. For sbj_1 K=5, dense transferred 58,785,600 feature bytes (45,465,600 visual + 13,320,000 inertial) versus sparse 22,413,120 bytes (9,093,120 visual + 13,320,000 inertial), with both paths projecting 1,110 authorized visual rows and making 1,110 controller decisions. Measured mean latencies (dense → sparse, sbj_1 K=5): optimized periodic 60.8 → 43.8 ms, B ridge 1,565 → 1,188 ms, C MLP 1,654 → 1,264 ms, D imitation 1,473 → 1,090 ms. Descriptive only; no physical energy claim.
- Independent no-production-import replay `verify_pbn5b.py` passed **7/7 checks VERIFIED**; unit tests `test_pbn5b.py` `1/1 PASSED`.

## Corrections and preserved evidence

- Initial benchmark instrumentation failed verification because dense closed-loop records did not increment projected-row/projection-call counters (reported as 0 instead of the authorized count); an earlier parity call also exposed a nested-array scalar conversion bug. Both instrumentation/runtime bugs were corrected without changing the frozen schedule/policy definitions. The benchmark was rerun on matching GPU hardware; old private logs remain preserved, and final parity/benchmark artifacts are verified.

## Artifacts

`run_pbn5b.py`, `test_pbn5b.py`, `verify_pbn5b.py`, `CMJ_PBN5B_UNIT_TESTS_RECEIPT.json`, `CMJ_PBN5B_PARITY_RESULTS.json`, `CMJ_PBN5B_BENCHMARK_RESULTS.json`, `CMJ_PBN5B_INDEPENDENT_REPLAY_RECEIPT.json`, `CMJ_PBN5B_VERIFICATION_RECEIPT.json`, this report. Private logs under authorized `paper-b/pbn5b/`.
