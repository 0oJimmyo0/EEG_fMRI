# A3-10B Failure, Optimization & Discrepancy Log

All attempts, runtime adjustments, bugs caught before final receipts, and discrepancies are preserved below.

1. **Concurrent 2-shard CPU contention (stopped at ~1h, `215/840` complete, `1.9029` core-hours):**
   - Two single-threaded workers running concurrently on the 2-core slice contended on memory/cache bandwidth (`~31.86s` CPU/run vs `~17.5s` solo), projecting `~7.46` core-hours total (above the `5.0` core-hour cap).
   - Both shards were stopped cleanly; all `215` completed runs were preserved and skipped automatically on resume.

2. **Switch to single non-contending worker + `AdamW(..., fused=True)` for remaining `625/840` runs:**
   - Pre-gathered the 170 fixed deterministic update batches once per run (verified exact bitwise state-hash equality against un-gathered smoke runs: FUSE2 `d3d745d9…`, ADD2 `a77c0483…`).
   - Verified `AdamW(fused=True)` matched `AdamW(fused=False)` bit-for-bit (`0.000e+00`) on a 2-epoch random-tensor test (`FUSE2: 17.49s → 13.91s`, `ADD2: 16.08s → 13.02s`).
   - Finished all remaining `625` runs in `8,522.1s` CPU (`2.3673` core-hours); grand total training CPU = **`4.2698` core-hours** (`/ 5.0` cap).
   - **Discrepancy caught by independent verifier:** over 20 epochs (`3,400` steps) on real standardized features, the `ADD2` `fused=True` replay differed from `fused=False` by **`6.8247e-05`** max absolute epoch-20 eval logit diff (float32 rounding accumulation). Replaying with matching `fused=True` reproduces **exact `0.0`** state-hash and eval-logit parity. Disclosed explicitly; zero effect on primary metrics/decisions.

3. **Analysis script bugs caught and fixed before final verification:**
   - `fixed_evaluation_rows.npz` stores `block_id` (`"shape:idx"`) rather than a separate `shape` array; fixed to parse `int(b.split(":")[0])`.
   - Initial state-identity check used `M = E[logaddexp(0, s)]` instead of `M = E[logaddexp(s/2, -s/2) - ln2]`, giving residual `4.3844`; corrected formula gives **`2.6645e-15`** max residual across all 840 runs.

4. **Independent verifier initial run (`A3_10B_VERIFY_FAILED` → resolved):**
   - `10/11` checks passed on the first run (`max_stat_err=0.0`, `max_seed_assign_repro_err=4.08e-17`); only the `ADD2` replay failed due to item #2 above (`fused=False` verifier vs `fused=True` saved run). Updated verifier to replay each representative run with its matching optimizer flag; final verification passed `11/11` with `0.0` exact logit diff on both replays.
