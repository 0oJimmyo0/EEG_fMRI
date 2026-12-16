# NC-0 Execution Report: Functional Complementarity Feasibility (`NeuroComplement`)

- **Date:** 2026-12-16
- **Branch:** `codex/acmmm-mm11`
- **Protocol Freeze:** [NC0_PRE_SCORE_PROTOCOL_FREEZE.md](NC0_PRE_SCORE_PROTOCOL_FREEZE.md)
- **Implementation:** `acmmm/qa/nc0_complementarity.py`, `acmmm/qa/run_nc0_complementarity.py`
- **Unit Tests:** `acmmm/tests/test_nc0_complementarity.py`
- **Status:** **EXECUTED & VERIFIED — NEGATIVE / NO COMPLEMENTARITY GAIN (`Task D SKIPPED` by frozen progression gate)**

## 1. Resource & Scope Compliance

- **Cohort & Data:** Reused only existing `8` `ds006040` v1.0.2 development participants (`sub-001`, `sub-002`, `sub-004`–`sub-009`), existing `mm5c_cpu_features_private.npz`, and existing `GRADON` behavioral/EEG derivatives. Zero untouched `ds006040` (`sub-010..sub-029`), reserved NATVIEW, `ds002725`, or NeuroBOLT participants accessed.
- **Resource Usage:**
  - New dataset transfer: `0` B (`<= 0` B)
  - New checkpoints / GPU allocation: `0` (`<= 0`)
  - Additional storage: `133 KB` (`nc0_beh_targets_private.npz` = `24 KB`, `nc0_results_private.json` = `109 KB`, well within `<= 1 GB`)
  - CPU execution: `< 2` minutes single-core (`<= 4` CPU-core-hours)

## 2. Task B — Behavioral Endpoint Qualification

1. **Behavioral Availability:** `derivatives/sub-{001,002,004..009}/beh/` contains `sub-XXX_task-GRADON_run-1_beh.tsv` and `run-2_beh.tsv` (`16` runs, `450` trials/run: `336` Go `ImgType=6`, `114` No-Go `ImgType=16`). `IMGRADON` runs have no `_beh.tsv` files and were excluded.
2. **Hardware Sync:** Exact `TR` (`190`) and `S245` (`450`; `449` in `sub-008 run-2` with 1 missed trigger at index `200` interpolated by median step) timestamps in EEG `.set` files revealed `S245[0] - TR[0]` varies from `-1.314 s` (`sub-005 run-1`) to `+4.931 s` (`sub-006 run-1`). Using exact `S245` timestamps, all `127` zero-NaN `GRADON` windows contain `36–50` trials.
3. **Cohort Eligibility:** `sub-006` (`16` windows) had `35.1%`/`36.6%` Go response rate (`min_go_resp = 10` per window) vs `68.5%–98.2%` (`min_go_resp >= 20`) in the other `7` subjects. Primary cohort: `7` subjects (`111` windows); Sensitivity cohort: all `8` subjects (`127` windows).

## 3. Task C — Conventional Multimodal Complementarity Results

### Primary Endpoint (`vtc_mean`, Participant-Held-Out LOSO, Macro MSE)

| Cohort | `M0` (Const) | `M1` (Hist+Time) | `M2` (`M1`+Nuis) | `M3` (`M2`+EEG) | `M4` (`M2`+fMRI) | `M5` (`M2`+EEG+fMRI) | Gate (`M5 < min(M2,M3,M4)`) |
|---|---|---|---|---|---|---|---|
| `primary_7` (`N=7`, `111` win) | `0.01578` (`R²=0.000`) | `0.01634` (`R²=-0.036`, `r=+0.024`) | `0.01727` (`R²=-0.094`, `r=-0.060`) | `0.01578` (`R²=+0.000`, `r=+0.084`) | `0.01797` (`R²=-0.139`, `r=-0.020`) | `0.01611` (`R²=-0.021`, `r=+0.070`) | **FAIL** (`1/7` wins vs `M3`) |
| `sensitivity_8` (`N=8`, `127` win) | `0.02108` (`R²=0.000`) | `0.02050` (`R²=+0.027`, `r=-0.035`) | `0.02156` (`R²=-0.023`, `r=-0.196`) | `0.02053` (`R²=+0.026`, `r=+0.065`) | `0.02619` (`R²=-0.242`, `r=-0.233`) | `0.02083` (`R²=+0.012`, `r=+0.145`) | **FAIL** (`3/8` wins vs `M3`) |

### Secondary Endpoints (`go_hit_rate`, `log_sd_rt`, LOSO Macro MSE)

- **`go_hit_rate` (`primary_7`):** `M0=0.01368`, `M1=0.00608` (`R²=+0.556`), `M2=0.01552` (`R²=-0.135`), `M3=0.01551` (`R²=-0.134`), `M4=0.02627` (`R²=-0.921`), `M5=0.02759` (`R²=-1.017`). Gate: **FAIL**.
- **`log_sd_rt` (`primary_7`):** `M0=0.06345`, `M1=0.04975` (`R²=+0.216`), `M2=0.05368` (`R²=+0.154`), `M3=0.08176` (`R²=-0.289`), `M4=0.06517` (`R²=-0.027`), `M5=0.08428` (`R²=-0.328`). Gate: **FAIL**.
- **`sensitivity_8` (`go_hit_rate`, `log_sd_rt`):** Both **FAIL** (`M5` worse than `M1`/`M2`).

### Secondary Evaluation (Within-Subject Complete-Run-Disjoint `run-1` <-> `run-2`)

- On `vtc_mean__primary_7`, `M0` achieves `0.01455`, `M1` `0.01706`, while `M2` explodes to `62.02074` (`R²=-4260.3`) and `M3`/`M4`/`M5` yield `0.36715`/`0.21807`/`0.09105` — reflecting severe variance instability when fitting `30`-D motion+ECG nuisances on single-run sample sizes (`n <= 9`, `sub-007 run-1` has `n=2`).

## 4. Task D & Verification

- **Task D (`Foundation Representations`):** **SKIPPED** per the frozen progression gate because none of the `6` `(endpoint, cohort)` cells passed.
- **Independent Replay & Tests:**
  - Independent primal `(X^T X + diag(lam))^{-1} X^T y` replay of `vtc_mean__primary_7` LOSO (`M0`–`M5`) matched dual Woodbury predictions to `max_abs_diff = 1.735e-17` (`< 1e-10`).
  - Full `acmmm/tests` unit test suite verified (`126` tests passing, including `3` new NC-0 tests in `test_nc0_complementarity.py`).

## 5. Scientific Conclusion

Across all `3` gradCPT behavioral endpoints (`vtc_mean`, `go_hit_rate`, `log_sd_rt`), both cohorts (`primary_7`, `sensitivity_8`), and both evaluation regimes (LOSO and within-subject run-disjoint), conventional EEG (`247`-D) and fMRI (`445`-D) features failed to demonstrate complementary behavioral prediction beyond behavioral history, timing, and physiological nuisances. Behavioral history/timing alone (`M1`) carried strong signal for `go_hit_rate` (`R²=+0.556`) and `log_sd_rt` (`R²=+0.216`), which high-dimensional neural/nuisance blocks degraded. **NC-0 is NEGATIVE.**
