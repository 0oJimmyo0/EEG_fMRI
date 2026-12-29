# T1-E Final Verification Report

**Verdict:** PASS — all unit, parity, execution-gate, and independent archive-replay checks passed.

## 1. Pre-Execution Verification

- **Static checks:** `py_compile` passed on all modules in `pilot/transfer/t1/`; `bash -n` passed on `pilot/transfer/t1/t1_execute.sbatch`.
- **Unit, parity, and integration suite (`15375704`):** `python -m unittest test_core test_t1r -v` ran **41 tests in 301.113s — OK**.
- **Post-fix `test_t1r` + `--dry-run`:** After removing host CPU ISA `"architecture"` from `dependency_identity()` in `execute_real.py`, `test_t1r` passed **16/16 tests in 1.272s**, and `execute_real.py --dry-run` exited `0` (`status: dry_run_passed`) against the published `TRANSFER_T1_READINESS_RECEIPT.json` (`GO`) and private `.work/authorizations/t1-e.json`.

## 2. Numerical Parity Verification

- **Single-family cross-operator Ridge (`F2_covariance`, 5010×1404):** Maximum absolute prediction difference vs. `sklearn.linear_model.Ridge(solver="svd")` across 11 alphas: `3.02e-14`.
- **Banded Ridge cross-operator QR+SVD (`F7`, 5010×2724, 4 gamma × 2 alpha × 4 operators):** Maximum absolute candidate score difference vs. official pinned Himalaya (`solve_banded_ridge_random_search`): `5.76e-13`; identical selected `(gamma, alpha)` across all 4 operators.
- **Multi-worker determinism (`test_cross_operator_solvers_match_reference_and_parallel_workers`):** `max_workers=2` matched `max_workers=1` within `1e-14`.

## 3. Independent Archive Replay (`verify_archive.py`)

Each outer fold (`fold-01`..`fold-04`) was written atomically to `.work/runs/t1-transfer/t1e-output/`, independently replayed via `replay_fold`, and marked `verified_complete`. Finalization job `15375740` executed `replay_all` across all 4 folds:
- **Exact endpoint coverage:** 15 scans, 12 participants, 4 outer folds, 501 evaluated frames × 64 ROIs.
- **Runner vs. independent replay parity:** All aggregate metrics, primary DID (`0.012328501196543246`), participant counts, and secondary screening ratios `G` matched `replay_all` within `2e-10`.
- **Completion marker:** `execution-complete.json` written with `status: "complete"`, `development_access: false`, `locked_test_access: false`, `gpu_hours: 0`.
