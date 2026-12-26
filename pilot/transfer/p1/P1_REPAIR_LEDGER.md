# P1 Repair Ledger

This ledger preserves implementation/test failures and repairs made during P1.
It is not a substitute for the frozen protocol; no methodological parameters
were changed after readiness receipt `P1_READINESS_RECEIPT.json` was written.

## Pre-execution implementation repairs (before readiness receipt PASS)

1. **Temporary manifest loader path arguments.** The first draft of
   `sampling.load_training_scans` referenced `ROOT`/worktree paths without
   importing the shared constants. Repaired to import `ROOT` and `WORKTREE`
   from `p1_common` and pass them to verified `t1_data.load_training_scans`.
   Temporary manifest is always deleted in `finally` and never overwrites the
   verified D1/private manifest.

2. **Local module name collision with verified T1.** `from runner import ...`
   resolved to `pilot/transfer/t1/runner.py` after the T1 directory was inserted
   into `sys.path` by the shared import wrapper. Repaired by renaming the P1
   driver to `matrix_runner.py` and updating `verify_gates.py`,
   `REQUIRED_BOUND`, `P1_SOURCE_MAP.md` and `P1_FROZEN_PROTOCOL.md`. The T1
   runner file was not touched.

3. **Frozen-dataclass role test.** `test_p1.py` attempted to assign `role` on a
   frozen `t1_core.Scan` instance. Repaired test to construct a new training-role
   `Scan` instead of mutating a frozen instance.

4. **Ridge parity test broadcast shape.** The eval-perturbation parity check
   compared a `(n_eval, n_targets)` difference against a `(n_targets,)` vector.
   Repaired test expectation to broadcast the per-target coefficient difference
   across rows; the implementation itself already matched the verified T1 Ridge
   convention.

5. **Fold-overlap sampler validation.** Initial invalid-fold test appended a
   held scan whose participant was not always inside the first N draw
   participants, so the overlap test did not trigger. This exposed a validation
   gap: `build_allocation` checked only selected-vs-held overlap. Repaired to
   reject any outer-fold fit/held participant overlap before selection, making
   metadata validation fail closed for malformed folds; reran tests.

6. **Synthetic profile scan IDs.** The synthetic representative profile
   initially used placeholder participant/scan identifiers that the verified
   participant parser rejected as malformed neuroimaging keys. Repaired only
   synthetic profile identifiers to parser-valid placeholders; no real data
   or protocol parameter changed.

7. **Dead verification line.** Removed an unreachable `common_hashes` assignment
   in `verify_gates.py` that was never used; common-variance validation remained
   active and passed.

8. **Readiness receipt regeneration.** After the module rename and doc path
   updates above, all frozen bound-file hashes changed, so the readiness receipt
   was regenerated only after rerunning all gates and confirming 9/9 unit tests,
   72 allocation checks, replay self-test, and representative synthetic profile
   passed. `matrix_runner.py --verify-receipt-only` then verified fresh hashes.

## Post-readiness execution

9. **Aggregation syntax error and compile gate.** The first `aggregate.py`
   draft failed `py_compile`/import on a missing tuple parenthesis in
   `for budget in (PRIMARY_BUDGET, SUPPORTING_BUDGET)`. Repaired the syntax
   only; no aggregation formulas or endpoints changed. Added a
   `py_compile`-all gate to `verify_gates.py` so syntax failures are caught
   before real execution. Because bound P1 files changed, reran
   `verify_gates.py` (9/9 tests, 72 allocation checks, profile, replay
   self-test all PASS), regenerated `P1_READINESS_RECEIPT.json`, re-verified
   `matrix_runner.py --verify-receipt-only`, and re-ran `matrix_runner.py`
   idempotently (all 288 configs already complete; 0.4 s, no refits). Then
   `aggregate.py` completed successfully and wrote `P1_RESULTS.json` plus the
   private aggregate. No sampling/fitting/metric code changed after replay;
   replay validated all 288 archives and metrics with PASS.

(Entries are appended only when execution, replay, or aggregation fails or
requires a documented repair. Successful normal execution is not recorded as
a repair.)
