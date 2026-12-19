# P3 Verification Report

Date: 2026-12-17 (branch `codex/t0-transfer`, base commit
`5448f1ddfd9434987756be91cd20bb63a0e40d08`). All P3 scientific fitting used
existing verified NeuroBOLT training-role caches only; P1/P2 artifacts and
active D1 jobs were untouched. Public artifacts contain no participant/scan
identifiers, raw arrays, predictions, checkpoints or credentials; private
results stay under `.work/runs/p3-allocation-mechanism/`.

## 1. Pre-fit audit gate

- `P3_AUDIT.json` produced before any P3 fitting from P2-C private artifacts:
  - 864/864 P2-C configs found and replayed; **0 allocation mismatches**;
    864/864 prediction archive SHA-256 hashes verified.
  - Verified P2-C N=3 only 3 unique triples repeated 3× per fold, each
    participant 3×, 9/36 pairs co-occurring (27 pairs never), N=6 3 unique
    subsets repeated 3×, N=9 all participants every draw.
  - Temporal starts never reached final valid slot; year/rule and coverage
    quantified in `P3_P2_SAMPLING_AUDIT.md`.
  - Alpha distribution 10:249, 100:562, 1000:53 (53 upper-boundary); effective
    df mean 14.15, median 6.73; 53 boundary selections effective df mean 0.650
    (near-mean readout), clarifying normalized vs actual penalty.
  - P1/P2 findings preserved; limitation not automatic invalidation.

## 2. Readiness gates (`P3_READINESS_RECEIPT.json`, verdict PASS)

Receipt binds SHA-256 of 9 P3 code files, 3 config/protocol/source files,
`P3_AUDIT.json`, and reused T1/P1/P2 sources, dataset revision, P0 role
manifest, dependency versions, and data-manifest record hash. It records
`scientific_outcomes_examined_for_gate=false`; the runner refuses to fit
without a matching PASS receipt (`--verify-receipt-only` verified PASS).

| Gate | Result |
|---|---|
| Synthetic unit/regression tests (`test_p3.py`) | **12/12 PASS** (includes explicit regression test for pipe-joined inner partition seed payload) |
| Compile all P3 modules | **9/9 compiled** |
| `P3_CONFIG.json` consistency | 18/18 fields match Python constants |
| Allocation/design/dedup verification | 1,536/1,536 labeled configs checked; **960 unique units**; 0 budget mismatches; 0 held-participant overlaps; 0 role violations |
| BIBD balance (all 4 folds) | 12 blocks, block size 3, each participant 4×, 36 pairs each exactly 1× |
| Random triples (all 4 folds) | 12 distinct triples/fold, metadata seeds reproducible |
| Temporal nesting | 5,184 checks PASS (common quantile, lengths 80/160/240/480, both placements) |
| Common quantile participant/draw | 432 participant-draw checks, q ∈ [0,1) |
| Anchor/fullsup identity at L=480 | 432 participant-draw checks identical |
| N=9 allocation-policy shared labels | 384 labels (768 labels share 384 N=9 units); label multiplicity {1:384, 2:576} matches frozen config |
| Matched inner budgets | 2,880 checks PASS (every inner split 2B/3 fit, B/3 validation frames) |
| Independent effective-DF/Ridge parity | DF formula max abs diff 0.0; 12 identical-target checks; independent mapping alpha max rel diff 0.0; Ridge max abs diff 1.95e-14; target rel error 2.96e-16 |
| Real-partition complexity feasibility | All 8 representative B×N×family outer fit partitions have max target df < rank |
| Representative synthetic profile (B1440 N9 anchor random BP) | 1.246 s wall / 1.239 s CPU, 545,300 KB max RSS; all four arms finite and complexity targets achieved |

## 3. Execution receipt (`execution_receipt.json`)

- After the repair ledger item R5 invalidated the first readiness receipt and
  superseded initial P3 private fits, a fresh PASS receipt was generated and
  the full matrix was refitted from scratch under it.
- 960 unique units run (0 resumed) with 12 fork workers; 960 private result
  JSONs and 960 immutable float32 archives (**1,703,605,782 bytes**); full
  matrix 332.4 s wall, sum unit wall 3,910.6 s; parent max RSS 446,636 KB.
- Execution receipt `readiness_receipt_sha256` equals current
  `P3_READINESS_RECEIPT.json` SHA-256
  `3067be418e64e2813cece473d4f4361f78167b0ce7277a29a84a025569037960`.

## 4. Independent post-verification (`P3_POSTVERIFY.json`, verdict PASS)

Independent verifier reimplemented standardization/SVD Ridge prediction,
effective-DF formula and bisection (no shared fitting functions), rebuilt each
unit's allocated segments from metadata and scans, checked archive hashes and
label reuse sets, replayed all inner selection curves, and recomputed outer
metrics. Results for **960/960 unique units**:

| Check | Result |
|---|---|
| Units passed | **960/960** (1,536 labeled configs covered) |
| Archive hash + label/allocation/config metadata | all match |
| Selection replay units | 960; selected alpha/rho match **960/960** |
| Max abs prediction difference | **2.38e-07** (tolerance 1e-5) |
| Max rel prediction difference | **5.90e-08** (tolerance 1e-5) |
| Max metric abs difference (mse, normalized_mse, pearson_r, prediction_variance, bias, r2_evaluation_mean) | **0.0** (tolerance 1e-6) |
| Max selection curve abs difference (alpha and complexity) | **0.0** (tolerance 1e-6) |
| Max effective-DF abs difference | **0.0** |
| Max complexity target rel error | **4.93e-16** (tolerance 1e-6) |
| Max mapped alpha-normalized rel difference | **0.0** (tolerance 1e-8) |
| Postverify wall time / max RSS | 282.0 s / 447,200 KB |

**Stale-receipt failure preserved:** First postverify run (after the initial
execution) failed 384/960 N=9 units with max selection-curve diff 28.92 and 151
alpha mismatches, while prediction/metric/DF/alpha-mapping parity already
passed. Root cause was the inner-partition seed payload using a stringified
Python tuple in `p3_fitting.py` instead of the frozen pipe-joined participant
payload used by the independent verifier. Fixed in R5 below, regression-tested,
fresh readiness receipt generated, all 960 units refit, and postverify rerun
to the PASS above. Prior artifacts are retained privately under
`.work/runs/p3-allocation-mechanism/analysis/` and
`archive_superseded_v1_small/`.

## 5. Scope/privacy audit

- Only training-role scans loaded (`role != "train"` raises PermissionError);
  no development/locked-test access, downloads, neural training, encoder
  extraction or ACM MM changes.
- Public JSON/Markdown checked for participant/scan identifiers, private paths'
  content, predictions and raw arrays: none included. `P3_RESULTS.json` uses
  sorted anonymized participant values; private participant mappings and raw
  predictions remain under `.work/runs/p3-allocation-mechanism/`.
- P1/P2 directories, configs, receipts and private archives were not modified.
- Verification is methodological/numerical, not proof that the scientific
  interpretation is causal; see `P3_SCIENTIFIC_DECISION.md`.
