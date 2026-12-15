# T1 Transfer Sensitivity — Progress & Recovery Log

## Current Research Objective
Complete the frozen T1-E scientific experiment testing post-acquisition BOLD target low-pass sensitivity (Q0–Q3) across fixed EEG representations (F1–F8), incremental pretrained utility, and target-specific vs. native-fit-then-filter readouts.

## Current Stage & Status
- **Stage:** T1-E Scientific Execution **COMPLETE & VERIFIED**
- **Active Branch:** `codex/t0-transfer` (draft PR #3)
- **Active Worktree:** `.work/t0-transfer/`
- **Scientific Decision:** **RETIRE DIRECTION** (all three prespecified screening gates failed; see `TRANSFER_T1_SCIENTIFIC_DECISION.md`)

## Completed Tasks
1. **Optimization & Full-Grid Profiling (`15375703`):** Cross-operator QR+SVD reuse with 16-worker gamma parallelism completed 64×11×4 profiling (`F3` 63.5s, `F7` 153.3s, `F8` 153.8s), matching official Himalaya within `5.76e-13`.
2. **Verification (`15375704`, `test_t1r`, `--dry-run`):** 41/41 tests passed in `301.113s`; post-fix `test_t1r` passed 16/16 in `1.272s`; `execute_real.py --dry-run` passed.
3. **T1-E Scientific Execution (`15375739_[1-4]` + `15375740`):** All 4 outer folds completed (`01:05:55` to `01:20:17`, exit `0:0`), and finalization + `replay_all` completed in `00:02:16` (exit `0:0`), producing verified private archives and `summary.json` / `execution-complete.json` in `.work/runs/t1-transfer/t1e-output/`.
4. **Scientific Reporting:** Generated `TRANSFER_T1_EXECUTION_REPORT.md`, `TRANSFER_T1_RESULTS.md`, `TRANSFER_T1_FINAL_VERIFICATION_REPORT.md`, `TRANSFER_T1_SCIENTIFIC_DECISION.md`, and `TRANSFER_T1_EXECUTION_RECEIPT.json`.

## Summary of Key Findings
- **Primary (RQ1, F1 vs. F5, Q0 vs. Q3 0.05 Hz):** `DID = +0.012329` (95% descriptive fixed-OOF bootstrap `[+0.000659, +0.026101]`), failing the prespecified `abs(DID) >= 0.02` screen.
- **Incremental Fusion (RQ2, F7 vs. Strongest Conventional F1):** `G = -0.94%` (`5/12` improved) at Q0 and `G = -1.94%` (`3/12` improved) at Q3, failing the `>=2%` and `>=9/12` screen.
- **Direct Fit vs. Native-then-Filter (RQ3, Q3 0.05 Hz):** `native_then_filter` outperformed `direct` across all 8 families (`G = -1.87%` to `-3.97%`), failing the `>=2%` screen.
- **Timing Controls:** ±30-TR shifts collapsed predictions to NMSE `1.03–1.14` (`r = -0.015` to `+0.040`).

## Remaining Actions
- Push local commits on `codex/t0-transfer` to `origin/codex/t0-transfer` with authenticated Git credentials (terminal session lacked non-interactive HTTPS credentials).
