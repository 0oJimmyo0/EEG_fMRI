# P1 Verification Report

Status: **PASS for bounded P1 execution (2026-12-17)**. This report records
verification evidence for the frozen P1 protocol; it does not equate
successful execution with methodological correctness or authorize D2–D4,
development/locked-test access, or publication claims.

## 1. Frozen inputs and freshness bindings

- Protocol/config: `pilot/transfer/p1/P1_FROZEN_PROTOCOL.md`,
  `P1_CONFIG.json`, `P1_SOURCE_MAP.md`,
  `P1_NOVELTY_AND_HISTORICAL_AUDIT.md`.
- Readiness receipt: `pilot/transfer/p1/P1_READINESS_RECEIPT.json`
  (`schema=p1-readiness-receipt-v1`, `readiness_verdict=PASS`) binds all P1
  Python files, the four frozen config/protocol/source/audit files, dataset
  revision, P0 role manifest hash, training-role feature-record hash,
  dependency versions, and all pre-execution checks. Any bound code/config
  edit invalidates it.
- Re-verified after receipt regeneration:
  `PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 ../env/neurobolt-replication/bin/python pilot/transfer/p1/matrix_runner.py --verify-receipt-only`
  -> `P1 readiness receipt verified`.
- Verified interpreter (lexical path, not realpath):
  `../env/neurobolt-replication/bin/python` (Python 3.11.5, numpy 2.4.2,
  scipy 1.17.0, scikit-learn 1.8.0). CPU-only; no GPU or Slurm jobs used.

## 2. Pre-execution gates (all PASS)

Recorded in `P1_READINESS_RECEIPT.json`:

| Gate | Evidence | Result |
|---|---|---|
| Config/code consistency | `verify_gates.py` checks frozen seed/tables/families/dims/alpha grid against `P1_CONFIG.json` | PASS |
| Compile all P1 modules | 9 Python files compiled with `py_compile` | PASS |
| Unit/synthetic regression tests | `test_p1.py`: 9 tests, returncode 0 | PASS (9/9) |
| Allocation/role/data contract | 72 allocation configurations (4 folds × 3 draws × 2 budgets × 3 N): exact budget error 0, 12 participants/15 scans training-only, 4 outer folds, held-out participants/scans cover all 12/15, 288 nested segment checks, metadata-only determinism | PASS |
| Independent replay self-test | Synthetic known linear mapping recovered (`normalized_mse=1.3574e-7`); independent alpha grid/selection deterministic | PASS |
| Representative synthetic profile | B=1440, N=9, 160 frames/person, 800-d pooled family, 9 inner LOO folds: 3.50 s wall, 13.18 s CPU, max RSS 442,324 KB, finite output | PASS |
| Training-role enforcement | Verified T1 loader rejects non-training roles; all loaded scans `role=train`; no development/locked-test access | PASS |
| Invalid sampler/contract tests | Tests reject malformed participants/scans/frames, overlap folds, non-nested/over-budget allocations, and non-train roles | PASS |
| Common evaluation normalization | Tests verify common outer-training reference variance is evaluator-only, never participant-self variance; budget-local metric tested separately | PASS |
| Ridge/alpha parity | Feature scaling, normalized-alpha grid, solver convention and predictions match verified T1 code; known-mapping recovery passes through actual P1 path | PASS |
| Endpoint completeness/finiteness | Evaluation rejects non-finite/missing metrics and verifies exact scan coverage/finite values in synthetic profile | PASS |

## 3. Full bounded matrix execution

Command (private outputs under `.work/runs/p1-paired-allocation/`):

```bash
PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 \
OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 nice -n 10 \
../env/neurobolt-replication/bin/python -u pilot/transfer/p1/matrix_runner.py
```

- Matrix: 4 outer folds × 3 draws × 2 budgets × 3 N × 4 families =
  **288/288 configurations**, 288 immutable private prediction archives
  (mode `0400`, SHA-256 bound in each private result), exact fitted-frame
  budgets 720/1440, 4 outer-held-out scans per fold except fold 3 has 3
  outer-held-out scans (total 15 unique held-out scans across 12 participants).
- Original full-matrix completion log line:
  `P1 matrix complete: 288 configs, 288 archives, 127.89 MB in 557.3s wall / 2051.9s CPU`.
- Peak RSS during execution: **442,276 KB**; archive bytes **127,894,524**.
- After the final readiness-receipt regeneration (see `P1_REPAIR_LEDGER.md`),
  `matrix_runner.py` was resumed once; it found all 288 configs complete and
  refitted nothing (`0.4 s` wall/CPU). The private execution receipt records
  that final idempotent verification invocation, while `matrix.log` preserves
  the original full-run timing.
- No real data outside the training role was accessed; no feature
  regeneration, new target filtering, neural training, GPU work, or new
  Slurm job was performed.

## 4. Independent full-matrix replay

Command:

```bash
PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 \
OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 nice -n 10 \
../env/neurobolt-replication/bin/python -u pilot/transfer/p1/replay.py \
  --out-private ../runs/p1-paired-allocation/analysis/replay.json \
  --out-public pilot/transfer/p1/P1_REPLAY_REPORT.json
```

`replay.py` independently reimplements allocation reconstruction, scaling,
SVD Ridge, inner participant-LOO alpha selection, common/budget-local
normalization variance, scan metrics, and participant-macro aggregation from
numpy primitives without importing P1 fitting/T1 Ridge/metric code.

Result (`P1_REPLAY_REPORT.json`): **288/288** configs passed in 314.36 s:

- allocations reconstructed identically to frozen sampler: PASS;
- archive SHA-256 and held-out scan coverage: PASS;
- independent selected-alpha replay: PASS, max alpha-curve absolute diff
  `1.04e-12`;
- independent metric replay on float32 archives and participant-macro
  metrics: PASS, max absolute metric diff `1.57e-7`;
- all 288 configs complete and finite: PASS.

## 5. Aggregation and privacy checks

- `aggregate.py` produced public-safe `P1_RESULTS.json` (schema
  `p1-results-v1`) and private participant-level detail under
  `.work/runs/p1-paired-allocation/analysis/aggregate_private.json`.
- Public JSON contains aggregate condition/draw/secondary results and
  anonymized sorted interaction values; it contains **no participant IDs,
  scan IDs, private manifest contents/paths, raw EEG/BOLD arrays, raw
  predictions, checkpoints, or credentials**.
- Public safety scan over `pilot/transfer/p1/` found only generic field names,
  synthetic test identifiers (`subXX`/`syn...` in tests), local environment
  path in the readiness receipt, and relative private output directory
  references; no real identifiers or private data values were present.
- All private outputs remain under `.work/runs/p1-paired-allocation/`
  (ignored by git, permissions restricted) and are not committed.

## 6. Limitations

- Bounded pilot: 12 training participants, 15 scans, 4 participant-grouped
  folds, 3 prespecified draws; participant-macro estimates are descriptive
  and do not support significance or universal scaling claims.
- Only one pooled random-CBraMod seed is verified/available; no second pooled
  `random23456` control was run or regenerated.
- Inner LOO selection at N=3 has only 2 inner-training participants;
  instability is reported and selected alphas are stored in private results.
- D1 historical artifacts remain exploratory with the audit caveats in
  `P1_NOVELTY_AND_HISTORICAL_AUDIT.md`; P1 does not use D1 results as a
  baseline.
