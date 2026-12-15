# T1 Transfer Sensitivity — Progress & Recovery Log

## Current Research Objective
Complete the frozen T1-E scientific experiment testing whether the relative participant-held-out predictive utility of fixed EEG representations (F1–F8) changes across prespecified post-acquisition BOLD target low-pass filters (Q0 identity, Q1 0.15 Hz, Q2 0.10 Hz, Q3 0.05 Hz), whether pretrained EEG representations add incremental value beyond conventional band-power and covariance features, and whether direct target-specific fitting outperforms native-fit-then-filter.

## Current Stage & Status
- **Stage:** T1-E Scientific Execution (IN PROGRESS)
- **Active Branch:** `codex/t0-transfer` (draft PR #3)
- **Active Worktree:** `.work/t0-transfer/`
- **Readiness Decision:** `GO` (updated `pilot/transfer/TRANSFER_T1_READINESS_RECEIPT.json`; historical T1-R `NO-GO` preserved at `pilot/transfer/TRANSFER_T1_READINESS_RECEIPT_NOGO_T1R.json`)

## Completed Tasks
1. **Repository & Environment Recovery:** Verified clean `codex/t0-transfer` at `afd7f44f6213c943e150f408f61b54a3bec7a429`, isolated `.work/env/neurobolt-replication` (Python 3.11.5, NumPy 2.4.2+computecanada, SciPy 1.17.0+computecanada, scikit-learn 1.8.0+computecanada, threadpoolctl 3.6.0+computecanada), and pinned Himalaya `8d7a5218081c611ca56687f5d9e466845005744e`.
2. **Computational Optimization (Priorities A, B, C):**
   - Implemented cross-operator SVD reuse (`ridge_grid_predictions_cross_operator`, `banded_candidate_scores_cross_operator`, `_select_hyperparameters_all_operators`) so each inner split and gamma decomposes `X` once across all four target operators while keeping target centering, normalization, scoring, and selection completely independent per operator.
   - Added reduced `QR + SVD(R)` for tall matrices (`n_train > 1.2 * p`) and `ProcessPoolExecutor` (`fork` context, 1 BLAS thread per worker) across the 64 gamma candidates.
   - Added `fold_indices` support for parallel outer-fold execution and resume-safe finalization.
3. **Execution-Gate Repair:**
   - Fixed `execute_real.py` to read `implementation_identity` from `TRANSFER_T1_READINESS_RECEIPT.json`, parse Slurm wall time from `SLURM_JOB_START_TIME`/`SLURM_JOB_END_TIME` (since ACCRE does not export `SLURM_TIMELIMIT`), enforce private authorization schema bounds, and support `--dry-run`, `--folds`, and `--max-workers`.
   - Updated `t1_execute.sbatch` for 16 CPUs / 32 GiB / 2h per outer fold (`--array=1-4`).
4. **Verification & Full-Grid Profiling:**
   - Unit/integration/parity suite: **41/41 tests passed** in `301.113s` (Slurm job `15375704`).
   - Full-grid real-feature-dimension synthetic-target profile (`15375703`, 16 workers):
     - `F3` (64×11×4): `63.451s`
     - `F7` (64×11×4): `153.335s`
     - `F8` (64×11×4): `153.770s`
     - Reference parity vs. official Himalaya (4×2×4): max abs diff `5.755e-13`, identical selected candidates across all 4 operators.
   - Execution gate `--dry-run` passed against the published GO receipt and private `.work/authorizations/t1-e.json`.

## Active Scheduler Jobs
- `15375739_[1-4]` (`batch`, `neurogroup`, 16 CPUs, 32 GiB, 1.5h each): Running outer folds 1–4 in parallel (`--folds $SLURM_ARRAY_TASK_ID --max-workers 16`, Slurm job IDs `15375739`, `15375741`, `15375742`, `15375743`).
- `15375740` (`batch`, `neurogroup`, 2 CPUs, 32 GiB, 20m, `afterok:15375739`): Dependent finalization job (`T1_RESUME=1`) to replay all 4 verified fold archives and write `summary.json` and `execution-complete.json`.

## Remaining Actions
1. Wait for `15375739_[1-4]` and `15375740` to complete.
2. Verify `execution-complete.json`, `summary.json`, independent replay, and `t1e-allocation-ledger.json`.
3. Generate final T1-E deliverables (`TRANSFER_T1_EXECUTION_REPORT.md`, `TRANSFER_T1_RESULTS.md`, `TRANSFER_T1_FINAL_VERIFICATION_REPORT.md`, `TRANSFER_T1_SCIENTIFIC_DECISION.md`, `TRANSFER_T1_EXECUTION_RECEIPT.json`).
4. Synchronize final public-safe reports to `origin/codex/t0-transfer` (draft PR #3).

## Recovery & Resume Instructions
If interrupted before `15375740` completes:
- Check `squeue -u $USER` and `sacct -j 15375739,15375740`.
- Any completed fold has `fold-0{i}.npz` and `fold-0{i}.json` (`status: verified_complete`) in `.work/runs/t1-transfer/t1e-output/`.
- Re-submit any incomplete fold with `sbatch --array=<missing_folds> pilot/transfer/t1/t1_execute.sbatch` and then `T1_RESUME=1 sbatch --cpus-per-task=2 --time=00:20:00 pilot/transfer/t1/t1_execute.sbatch`.
