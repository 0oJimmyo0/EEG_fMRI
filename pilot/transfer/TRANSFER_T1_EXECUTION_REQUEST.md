# T1-E execution request — decision pending

## Current decision

**NO-GO for T1-E under the proposed eight allocated CPU-hour cap.** The frozen scientific matrix is unchanged. A real-dimension synthetic-target parity profile completed, while an earlier full-grid profile exceeded the 30-minute T1-R bound without producing a complete profile record. The completed measurements and uncertainty are documented in `TRANSFER_T1_RESOURCE_PROFILE.md`. T1-R does not authorize scientific fitting; no actual EEG–BOLD correspondence has been submitted to a readout, selection routine or performance metric.

The implementation is prepared behind a fail-closed gate. A future run requires a reviewed readiness receipt with `t1e_decision: GO` and a separate private authorization bound to the final configuration, source and dependency fingerprint hashes. The runtime rechecks Python/package versions and module origins, clean pinned Himalaya revision, one-thread BLAS/OpenMP configuration and CPU-only Slurm envelope before reading training arrays. The current receipt says `NO-GO`, so the launcher rejects the command before reading training arrays.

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
