# T1-E Scientific Execution Report

**Status:** COMPLETE (verified by independent archive replay; all 4 outer folds, 12 participants, 15 scans, 8 feature families, 4 target operators).

## 1. Execution Summary

- **Branch / Worktree:** `codex/t0-transfer` inside `.work/t0-transfer/`
- **Configuration:** `pilot/transfer/TRANSFER_T1_CONFIG.json` (`sha256: 3ab01950044268c0966d788c511bd6df06ef80bd22303a788ced8bce513d7126`)
- **Source Digest:** `22b2fc04275d1cbab0dddecbff6006a38cc10c38142b5bb77af1871c449a8220`
- **Dependency Digest:** `ebe7323a8264e8bebfc42df06601b2faa1a60f688b19527a29f915d4be02b3ed` (Python 3.11.5, NumPy 2.4.2+computecanada, SciPy 1.17.0+computecanada, scikit-learn 1.8.0+computecanada, threadpoolctl 3.6.0+computecanada, pinned Himalaya 0.4.11 at `8d7a5218081c611ca56687f5d9e466845005744e`, 1 BLAS/OpenMP thread per worker, CPU-only)
- **Dataset Scope:** NeuroBOLT (`dcec0d2c7fb2e8902b54f5b0245e847667937ea4`), training partition only (12 participants, 15 scans, 567 frames/scan, 501 common evaluated frames 33–533 inclusive, 64 ordered DiFuMo-64 ROIs). Development and locked-test signals were never accessed (`development_access: false`, `locked_test_access: false`).

## 2. Slurm Jobs & Resource Accounting

| Job ID | Role | Partition | CPUs | Wall Elapsed | Total CPU | Max RSS | State / Exit |
|---|---|---|---:|---:|---:|---:|---|
| `15375703` | Full-grid real-dimension profile | `batch` | 16 | `00:21:50` | `01:51:44` | `13.48 GiB` | `COMPLETED` (0:0) |
| `15375704` | 41-test verification suite | `batch` | 2 | `00:05:15` | `04:50` | `1.03 GiB` | `COMPLETED` (0:0) |
| `15375734_[1-4]` | Initial array (gate bug on tasks 2–4; task 1 canceled) | `batch` | 16 | `~00:01:05` | — | — | `FAILED`/`CANCELLED` |
| `15375739_1` | T1-E Outer Fold 1 | `batch` | 16 | `01:05:55` | `14:36:27` | `13.25 GiB` | `COMPLETED` (0:0) |
| `15375739_2` (`15375741`) | T1-E Outer Fold 2 | `batch` | 16 | `01:12:00` | `14:31:50` | `13.38 GiB` | `COMPLETED` (0:0) |
| `15375739_3` (`15375742`) | T1-E Outer Fold 3 | `batch` | 16 | `01:13:39` | `14:51:32` | `13.08 GiB` | `COMPLETED` (0:0) |
| `15375739_4` (`15375743`) | T1-E Outer Fold 4 | `batch` | 16 | `01:20:17` | `16:07:51` | `12.69 GiB` | `COMPLETED` (0:0) |
| `15375740` | T1-E Finalization & Full Replay | `batch` | 2 | `00:02:16` | `01:28.86` | `0.65 GiB` | `COMPLETED` (0:0) |

- **Reserved CPU-hours in `t1e-allocation-ledger.json`:** `128.67` / `140.0` authorized CPU-hours (including `32.0` CPU-h from canceled `15375735`, `96.0` CPU-h from `15375739_[1-4]`, and `0.67` CPU-h from `15375740`).
- **Actual consumed CPU time (T1-E folds + finalization):** `60h 08m 49s` (`~60.15` CPU-hours), `0` GPU-hours.
- **Private output storage:** `612,384,783` bytes (`~584 MiB`, well within the 2 GiB cap).
