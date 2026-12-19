# T1-R resource and computational profile

## Scope and measurements

The profile used the registered training feature matrices only to construct predictors. All regression targets were generated independently as seeded Gaussian noise; observed BOLD values entered the loader only for integrity, source binding and frame-alignment checks. There was no prediction metric against real BOLD and no real-target model fit. The successful private profile is `resource-profile-parity-v2.json`; private participant/cache identities and hashes remain under `.work`.

The measured inner split had 5,010 fitting rows (ten scans from nine participants), 501 validation rows, 64 output dimensions and these feature dimensions: F1 520; F2 1,404; F3 520+1,404; F4/F5/F6 each 800; F7/F8 each 520+1,404+800. Matrix-construction time ranged 0.016–0.404 seconds per family.

| Operation (one CPU thread) | Wall / CPU time | Numerical comparison |
|---|---:|---:|
| Reused-SVD Ridge, 11 alphas, F1 | 0.81 s | — |
| Reused-SVD Ridge, 11 alphas, F2 | 5.17 s | vs. scikit-learn 11 separate SVD fits: maximum prediction difference `5.29e-14` |
| scikit-learn reference, F2, 11 fits | 52.01 s | exact same synthetic target/features |
| Reused-SVD Ridge, 11 alphas, F4/F5/F6 | 1.38–1.57 s each | — |
| Pinned Himalaya F7 subset: 4 gamma × 2 alpha | 223.46 s | official solver reference |
| Reused-SVD F7 same subset | 89.76 s | maximum normalized candidate-score difference `5.83e-13`; selected gamma/alpha indices both `(0, 1)` |

Profile total: 381.21 s wall / 382.27 s process CPU, peak RSS 2,127.8 MiB, one BLAS/OpenMP thread, zero GPU hours. Output JSON and private manifest together remain far below the 0.5-GiB T1-R temporary-output cap. A separate Slurm environment probe used one CPU for 10 seconds and 2 GiB requested memory. The four environment-probe allocations consumed 37 CPU-seconds total; one probe failed during shell startup and is retained in the private logs.

## Full-grid feasibility

The accepted subset profile command, run from the isolated T1 worktree with CUDA disabled and numerical thread counts set to one, was:

```bash
cd pilot/transfer/t1
timeout --signal=TERM 1800s ../../../../env/neurobolt-replication/bin/python profile_resources.py --subset-only
```

The earlier full-grid profiling command omitted `--subset-only`; it was stopped at the same 1,800-second bound. Its incomplete output is excluded from the quantitative profile artifact and retained only as timeout evidence.

The frozen matrix entails 7,920 single-family candidate scores, 4,752 Himalaya family/operator/inner-fold solver calls and 304,128 gamma-alpha candidate combinations (before final refits, direct/native pathways and timing predictions). These are workload counts, not runtime measurements.

An earlier optimized real-dimension F7 profile attempted the complete 64-gamma × 11-alpha candidate tensor for one inner split and reached the 30-minute profiling timeout without a complete serialized result. That failed attempt is not treated as a completed benchmark. The successful subset profile confirms the optimized solver is about 2.5× faster than the official source reference for the tested 4×2 subset while matching its score tensor and selection. The official reference subset alone took 223 seconds.

For a conservative workload projection, the complete candidate grid must be evaluated for three banded families across four operators, nine inner splits and four outer folds. Even if the selected fitted design decomposition were reused across all four operators, the timed subset and full-grid timeout imply that F7 alone is unlikely to fit in eight allocated CPU-hours; F3 and F8, all five single-family grids, four final outer fits, archive replay and timing paths add cost. The profile does not establish a precise total-hour estimate because the complete grid did not finish and no cross-operator decomposition cache has been verified. Do not state a point runtime estimate from this evidence.

**Resource decision:** the eight allocated CPU-hour limit is not demonstrated feasible and the available evidence indicates it is insufficient. Keep the frozen matrix intact and set T1-E to **NO-GO** pending a separately reviewed, larger CPU allocation or a fully parity-verified optimization with an acceptable full-grid profile. Do not reduce gamma/alpha candidates or skip pathways to fit the cap.

## ACCRE environment disposition

The actual batch shell emitted the Lmod `StdEnvACCRE/2023.lua: check_vm undefined` warning before the probe. The job nevertheless completed with exit code 0. Python 3.11.5, NumPy 2.4.2, SciPy 1.17.0, scikit-learn 1.8.0 and threadpoolctl 3.6.0 all imported from the isolated project environment with user site disabled. ACCRE distribution metadata records local build suffix `+computecanada` for those binary packages; the runtime gate binds the full metadata versions, not only the module API versions. Clean Himalaya 0.4.11 at pinned commit `8d7a5218081c611ca56687f5d9e466845005744e` imported from its source checkout (it has no installed wheel metadata). CUDA visibility was empty. `threadpoolctl` reported one OpenBLAS/OpenMP thread (FlexiBLAS/OpenBLAS 0.3.24 backend); no scheduler or Python package-path effect was observed. No global module configuration was changed.

The startup warning is formally dispositioned as nonfatal for this tested project batch environment. It remains an ACCRE modulefile warning and has not been “fixed” locally. The probe does not establish behavior for every cluster partition or future module revision.

## Budget accounting

The three principal profiling attempts used about 2,564 one-thread CPU-seconds: the serialization-failed run (382 s), corrected subset run (382 s), and full-grid profile stopped at its 1,800-second timeout. The final 38-test suite completed in 117.623 seconds; focused failed/repair test runs and an earlier 31-test suite are retained in the ledger. Including these recorded test runs, profiling and small focused checks, T1-R used approximately **0.9 CPU-hours** of CPU-equivalent work; the timed-out 30-minute process is conservatively counted as 1,800 CPU-seconds. Four one-core Slurm probes consumed 37 allocated CPU-seconds (0.010 CPU-hours). This remains below the two-CPU-hour T1-R cap. No GPU allocation or GPU time was used. The private run directory contains about 1.3 MiB after profiling; no output exceeded the 0.5-GiB T1-R temporary-storage cap. No new data or checkpoint was acquired.

## T1-E full-grid optimization and profiling (Slurm job 15375703)

After implementing cross-operator SVD reuse (`ridge_grid_predictions_cross_operator`, `banded_candidate_scores_cross_operator`), reduced `QR + SVD(R)` for tall matrices (`n_train > 1.2 * p`), and 16-worker gamma parallelism (each worker locked to 1 BLAS/OpenMP thread), a complete full-grid real-feature-dimension synthetic-target profile (`resource-profile-v3.json`) completed in **1,299.54 s wall time** (`21m 50s` Slurm elapsed, `1h 51m 44s` total CPU, peak Slurm RSS `14,130,152 KiB` / `13.5 GiB`):

- **Inner-split representativeness (all 36 inner splits):** `train_rows` min `4,509`, mean `5,010.0`, max `5,511`; `val_rows` min `501`, mean `626.25`, max `1,002`. The profiled split (`5,010` train / `501` val) matches the exact cohort mean.
- **Single-family 11-alpha × 4-operator wall times:** F1 `0.788 s`, F2 `4.947 s` (vs. 1-operator sklearn `46.078 s`, max abs diff `3.02e-14`), F4 `1.643 s`, F5 `1.639 s`, F6 `1.638 s`.
- **Full 64-gamma × 11-alpha × 4-operator banded wall times (16 workers):**
  - F3 (520 + 1,404 = 1,924 dims): `63.451 s`
  - F7 (520 + 1,404 + 800 = 2,724 dims): `153.335 s`
  - F8 (520 + 1,404 + 800 = 2,724 dims): `153.770 s`
- **Official Himalaya 4-gamma × 2-alpha × 4-operator reference parity:** official `770.993 s` vs. cross-operator (1 worker) `82.797 s`, max abs score difference `5.755e-13`, identical selected `(gamma, alpha)` across all four operators.
- **Projected T1-E cost:** ~65 minutes per outer fold on 16 CPUs / 32 GiB; 4 parallel outer-fold array tasks (`15375734_[1-4]`, 2h limit = 128 CPU-h max reservation) plus finalization (`15375738`, 2 CPUs × 20m = 0.67 CPU-h).
