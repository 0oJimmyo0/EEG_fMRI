# P2 Verification Report

Fresh verification gates were executed before and after the P2 matrix; all
evidence is in the private run directory `.work/runs/p2-allocation-robustness/`
and the committed public-safe reports `P2_AUDIT.json`, `P2_POSTVERIFY.json`,
`P2_READINESS_RECEIPT.json`.

## Pre-execution gates (`P2_READINESS_RECEIPT.json`, verdict PASS)

- Unit/regression tests: **10/10 PASS** (`test_p2.py`: balance, temporal
  nesting, exact budgets, metadata scan choice, inner sizes, coverage, ridge
  parity, three-fold exact frame counts, outer fit, invalid-allocation
  rejection, role enforcement).
- `py_compile`-all: **9/9** P2 Python files PASS.
- Allocation checks: **72/72** P2-B replayed P1 allocations exact budget and
  participant count; **216/216** P2-C allocations exact budget, N distinct
  participants/scans, no outer-held overlap; P2-C balance per fold N=3 every
  outer-fit participant appears 3× and N=6 6×; 36 nested-draw checks; 2916
  temporal-nesting checks PASS.
- Replay self-test: independent SVD vs verified T1 Ridge parity max abs
  `4.88e-15`; known linear mapping normalized MSE `1.30e-14`.
- Representative synthetic profile (P2-C B=1440, N=9, band power; single
  thread BLAS): wall `1.62 s`, CPU `1.61 s`, peak RSS `598,404 KB`;
  inner fit/val frames `960/480` and outer `1440` confirmed.
- Receipt binds every P2 code/config file hash, all reused P1 bound-file
  hashes, T1 dependency versions, dataset revision and P0 role manifest. The
  runner refuses to fit without a matching PASS receipt
  (`--verify-receipt-only` verified PASS).

## Execution resources (`execution_receipt.json`)

- Configs: P2-B 288, P2-B fixed-alpha 288, P2-C 864 = **1,440**; archives
  1,440 immutable float32 `.npz`, **639,498,038 bytes** (~639.5 MB) stored
  mode `0400` in the private run directory.
- Summed per-config wall `7,990.3 s`, summed per-config CPU `2,668.3 s`
  (12 fork workers, single-thread BLAS each); max single-config wall `12.45 s`
  / CPU `4.06 s`; max config RSS `510,788 KB`.
- The first matrix invocation was interrupted at the harness 600-s command
  timeout after 1,264 completed configs; resume was idempotent (176 remaining
  configs in 85.8 s wall), no partial archives, no refits of completed
  configs.
- Postverification ran 1,440 independent replays in `639.5 s` wall with 12
  workers, max RSS `442,492 KB`.

## P2-A independent audit (`P2_AUDIT.json`, verdict PASS)

- 288/288 P1 archives present and SHA-256 verified; allocations replayed
  exactly (0 mismatch).
- Independent numpy SVD final refits vs archived float32 predictions: max abs
  `2.37e-7`, max rel `5.92e-8` (frozen tolerances `1e-5`).
- Independently recomputed metrics vs stored: max abs `8.88e-16` (tolerance
  `1e-6`).
- Primary interactions reconstructed from raw MSE/common NMSE: B=1440
  `-0.024388` (stored match diff `2.8e-16`), B=720 `-0.035036` (diff
  `9.0e-17`), both `<= 1e-6`.
- Coverage/endpoint audit: all 15 training scans have 567 frames with support
  labels 41..541; 13/15 scans have uniform 420-sample trigger spacing, 2/15
  contain one 419-sample step (max deviation 1 sample = 5 ms). Actual
  trigger-endpoint waveform coverage is reported alongside nominal
  `3200+(L-1)*420` samples; B=1440 N=3 nominal 3065.7 s vs actual
  3065.695–3065.7 s. P1 `unique_eeg_frames == budget` for all 288 configs
  (0 mismatches), confirming it is a target-frame count.
- Source identity: P1 matrix log time `1797491300.2` UTC epoch (2026-12-17
  01:08:20 UTC); all fitting/prediction sources (`p1_config.py`,
  `p1_common.py`, `sampling.py`, `fitting.py`, `matrix_runner.py`) last
  modified before the matrix log; only `aggregate.py` and `verify_gates.py`
  changed afterwards; current execution-receipt readiness hash equals the
  current P1 readiness receipt SHA-256.

## Post-execution independent replay (`P2_POSTVERIFY.json`, verdict PASS)

- **1,440/1,440 PASS**, 0 failures: independent reconstruction of P2
  allocations, archive SHA-256 verification, independent SVD outer refit at
  the stored alpha, and independent metric recomputation.
- Max abs prediction difference `5.44e-7`, max rel `5.92e-8`; max metric abs
  difference `4.00e-15`.
- Selection replay: all **1,152** selected-alpha configurations replayed
  independently (uniform independent RNG seeding, three-fold participant
  groups, exact `2B/3`/`B/3` frames, scale from inner-training targets only,
  participant-macro common NMSE); selected alpha matched **1,152/1,152**, max
  alpha-curve abs difference `0.0` (within `1e-6` tolerance).
- Postverify initial run reported 1,152 "missing result or archive" because
  expected config IDs in the verification script omitted the frozen
  `p2b-`/`p2c-` prefixes; repaired in `p2_verify.py` expected-ID enumeration,
  reran replay, PASS. Fit/metric/data code was unchanged.

## Role, privacy and guard checks

- Role enforcement tested: fitting/loading rejects non-`train` role and
  outer-held participant overlap; only the verified 12-participant / 15-scan
  training role is loaded through the verified T1 loader (temporary manifest
  deleted immediately).
- Public artifacts contain no participant/scan identifiers, raw arrays,
  predictions or checkpoints; P2_RESULTS.json participant summaries are
  anonymized/sorted values only; private archives/results stay under
  `.work/runs/p2-allocation-robustness/` with private permissions.
- P1 code, configs, receipts, archives and results were not modified (P1
  bound hashes unchanged and equal to the P2 receipt's `p1_bound_sha256`).
