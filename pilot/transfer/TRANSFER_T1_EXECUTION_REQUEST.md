# T1-E execution request — authorized and submitted

## Current decision

**GO for T1-E under the expanded resource authorization.** The frozen scientific matrix is unchanged. Cross-operator QR+SVD decomposition reuse with 16-worker gamma parallelism completed full 64×11×4 real-feature-dimension profiling (`resource-profile-v3.json`, Slurm job `15375703`), matching the official Himalaya 4×2×4 reference within `5.76e-13` with identical selected candidates across all four operators. The execution gate (`execute_real.py`) was updated to bind `implementation_identity` from `TRANSFER_T1_READINESS_RECEIPT.json`, parse ACCRE Slurm `SLURM_JOB_START_TIME`/`SLURM_JOB_END_TIME`, and enforce the private authorization (`.work/authorizations/t1-e.json`, `max_cpu_hours: 140.0`).

## Submitted commands

From the isolated `.work/t0-transfer` worktree:

```bash
sbatch --array=1-4 pilot/transfer/t1/t1_execute.sbatch
T1_RESUME=1 sbatch --cpus-per-task=2 --time=00:20:00 --dependency=afterok:15375734 pilot/transfer/t1/t1_execute.sbatch
```

Each outer fold runs on 16 CPUs / 32 GiB / 2h (`15375734_[1-4]`), writing its immutable, independently replayed fold archive (`fold-01`..`fold-04`), followed by the dependent finalization job (`15375738`) to produce `summary.json` and `execution-complete.json`.

## Frozen scientific matrix

Use the existing 12 training participants, 15 scans, 567 rows per scan, release-direct ordered DiFuMo-64 targets, four participant-grouped outer folds and nine participant-grouped inner folds. Score frames 33–533 (501 frames) only. Retain F1–F8, the four fixed target operators, the 11 normalized alpha candidates, the 64 deterministic gamma candidates, direct and native-fit-then-filter paths, fixed-native-parameter controls, and nonwrapping ±30-TR evaluation shifts. Use exact official NeuroBOLT fifth-order BA Butterworth/filtfilt behavior. No development or locked-test data are permitted.

The protocol clarifications in the frozen protocol are controlling: Q0 timing controls are included; screening `G` uses the ratio of participant-macro NMSE values; expected cohort/pathway coverage is exact; F7 and target-specific fitting screens are fixed before outcomes; all fold archives require independent replay before completion.

## Runnable command, gated

From the isolated `.work/t0-transfer` worktree, the prepared command is:

```bash
sbatch pilot/transfer/t1/t1_execute.sbatch
```

The batch script requests at most four CPU cores, 32 GiB RAM and two hours, sets CUDA visibility empty and BLAS/OpenMP threads to one, resolves the project-local environment and pinned clean Himalaya checkout, and invokes `execute_real.py`. The launcher checks the current readiness receipt, private authorization, config/source/dependency hashes, Slurm resource envelope, reserved output directory and cumulative eight-CPU-hour allocation ledger. With the current NO-GO receipt or absent authorization, it exits before loading arrays. This is a prepared command, not a submission or authorization.

To resume after a separately authorized interrupted run, submit `T1_RESUME=1 sbatch pilot/transfer/t1/t1_execute.sbatch`; the script then passes `--resume`. The default command does not resume and refuses an existing output namespace. Do not edit a completed output or reuse a stale readiness receipt.

## Requested decision

Review the T1-R report and decide whether to (a) increase the CPU allocation based on the measured profile while preserving the complete frozen matrix, (b) approve the run only if a defensible equivalent implementation is proven to fit the existing cap, or (c) stop T1. Do not choose among those options from predictive outcomes; none have been computed.
