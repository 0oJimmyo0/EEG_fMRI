# P2 Repair Ledger

This ledger preserves implementation/test failures and repairs made during P2.
It is not a substitute for the frozen protocol (`P2_FROZEN_PROTOCOL.md`); no
methodological parameter, endpoint or threshold was changed after readiness
receipt PASS. P1 artifacts were never modified.

## Pre-execution implementation repairs

1. **Missing `FOLD_SEED` import in `p2_common.py`.** First P2 unit-test run
   failed with `NameError: name 'FOLD_SEED' is not defined` in `ordered_folds`.
   Repaired by importing `FOLD_SEED` from frozen `p2_config`; reran tests.

2. **NumPy SeedSequence rejects string seed components.** `p2_sampling`
   initially passed lists containing string tags (e.g. `"p2c-order"`) to
   `numpy.random.default_rng`, which raises `ValueError: unrecognized seed
   string`. Replaced with a frozen deterministic helper
   `uint64(first 8 bytes of sha256("tag|SEED|parts"))`; updated
   `P2_CONFIG.json` and `P2_FROZEN_PROTOCOL.md` seed descriptions before any
   real fitting. Both P2-B inner folds and P2-C participant order/nested draws
   are fully deterministic and were tested.

3. **Trigger-spacing audit over-assumption.** `_waveform_endpoint_audit`
   initially required every scan's trigger diff to equal exactly 420 samples.
   Two of 15 training scans contain one 419-sample step; audit raised
   `ValueError: unexpected trigger sample spacing`. Repaired the audit to
   record actual trigger-step counts, max deviation from nominal 420, and to
   report nominal vs actual trigger-endpoint waveform coverage separately.
   No target, feature or scan data was changed; `p2_audit.py` was recomputed
   and the readiness receipt regenerated before fitting.

4. **Performance repair — audit recomputation and BLAS threading.** The first
   P2-A audit draft recomputed a full SVD inside the per-held-scan loop (3
   SVDs per config instead of 1) and inherited flexiblas default 16-thread
   behavior, which was pathologically slow (>40 min without completing; the
   first background attempt was terminated). Repaired to compute one
   independent SVD model per config and reuse it across held scans, force
   single-thread BLAS in the audit process, and run 12 fork workers. Audit
   then completed 288/288 in about 1 min with PASS.

5. **Performance/robustness repair — runner serial loop and harness timeout.**
   `p2_runner.py` ran configs serially with default multi-thread BLAS. Added
   single-thread BLAS environment defaults, a deterministic job list, and a
   12-worker fork pool (`--workers`), writing each config's archive/result
   independently. No fitting/metric/sampling code changed. Readiness receipt
   regenerated after these bound-file edits and `--verify-receipt-only`
   verified PASS before the real matrix. The first real matrix invocation was
   interrupted by the 600-s command timeout at 1,264/1,440 configs with no
   partial archives; resume was idempotent (176 remaining configs, 85.8 s,
   no refits of completed configs).

## Post-execution verification repair

6. **Postverify expected-ID prefix bug.** The first `p2_verify.py --postverify`
   run reported 1,152/1,440 "missing result or archive" because the
   verification-only expected-config enumeration omitted the frozen
   `p2b-`/`p2c-` prefixes (while `p2b-fa-` fixed-alpha IDs were built through
   the frozen ID function and passed). Repaired only `p2_verify.py` expected-ID
   enumeration to call the frozen `p2b_config_id`/`p2c_config_id`/
   `p2b_fixed_config_id` functions. No fitting, sampling, metrics, endpoint or
   archive code changed. Because `p2_verify.py` is bound in the readiness
   receipt: reran `p2_verify.py` (gates PASS), regenerated
   `P2_READINESS_RECEIPT.json`, verified `--verify-receipt-only`, and reran
   the matrix idempotently (0.6 s, 0 refits, 1,440 existing archives hash
   verified) to refresh `execution_receipt.json` readiness hash. Postverify
   rerun then passed 1,440/1,440 with selection replay 1,152/1,152 alpha match
   and max curve diff 0.0.

(Entries are appended only when execution, replay, or aggregation fails or
requires a documented repair. Successful normal execution is not recorded as
a repair.)
