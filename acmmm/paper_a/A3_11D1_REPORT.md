# A3-11D1 — Exploratory Preference-Dependent Coverage Intervention

- **Status:** `A3_11D1_ENERGY_CONTROLS_VERIFIED` / `A3_11D1_RUN_COMPLETE` / `A3_11D1_VERIFY_PASS`
- **Classification:** **EXPLORATORY privileged mechanism intervention** (`C0` confirmatory protocol and sealed evaluation speakers preserved untouched)
- **Date:** 2026-12-30
- **Branch / Pre-outcomes freeze:** `codex/acmmm-audit` / `2fd4bb7775bd4135ab01efc7beeb5cc27010278a` (starting HEAD `bc3832ec790574811202deb5b79034f8cf6e3934`)
- **Scope:** `480` new runs (`3,840` new checkpoints) + hash-verified reused `C2C BASE` and `D0` controls (`BASE`, `CMD4`, `CMD8` `alpha0`/`k600 α=0.50`). Existing `B600` fit (`20` spks, `4,800` unique recs) + unchanged `3` dev speakers (`s13, s18, s28`). Seeds `[42,1027,3407,67,666]`. ZERO sealed access, downloads, or feature extraction.

## 1. Energy-Matched Geometry Controls (`A3_11D1_GEOMETRY_TABLE.csv`)

Fit-only scalars (`4,800` unique `B600` recordings, zero dev data):
- **Audio (`d=128`):** `c_a = 2.498929` (`||BASE_fit||_F = 3158.38 == ||CMD8_NORM_fit||_F`; `||CMD8_fit||_F = 7892.57 == ||GLOBAL8_fit||_F`). `cmd` energy fraction: `0.0832` (`BASE`/`GLOBAL8`) vs `0.8532` (`CMD8`/`CMD8_NORM`).
- **Video (`d=768`):** `c_v = 3.023709` (`||BASE_fit||_F = 1919.99 == ||CMD8_NORM_fit||_F`; `||CMD8_fit||_F = 5805.49 == ||GLOBAL8_fit||_F`). `cmd` energy fraction: `0.1293` (`BASE`/`GLOBAL8`) vs `0.9048` (`CMD8`/`CMD8_NORM`).
- **Invertibility (`float64`):** `inv_err_fit ≤ 2.20e-13` (`CMD8_NORM`), `≤ 3.55e-15` (`GLOBAL8`).

## 2. Primary `u480` Coverage-Intervention Results (`A3_11D1_SUMMARY_U480.csv`)

| Arm | `P_u480` | `G_cmd` | `G_col` | **`D = G_cmd − G_col`** | **`ΔD = D − D_BASE`** | `D_q0 / D_q1` | `E: k200−k20` (`cmd / col`) | `bal u80 AUC` (`cmd / col`) | Acc OK? | **Reversal?** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| **`BASE`** | `-0.7635` | `+0.6041` | `+0.0003` | **`+0.6037`** | `0.0000` | `+0.6049 / +0.6025` | `+0.5631 / +0.0003` | `0.9016 / 0.9402` | `True` | `False` |
| **`GLOBAL8`** | `-0.7601` | `+0.6012` | `-0.0010` | **`+0.6022`** | **`-0.0015`** | `+0.5995 / +0.6049` | `+0.5163 / +0.0002` | `0.9046 / 0.9396` | `True` | `False` |
| **`CMD4`** | `+0.0236` | `+0.0741` | `+0.0177` | **`+0.0564`** | `-0.5473` | `+0.0810 / +0.0317` | `+0.0938 / +0.0104` | `0.9201 / 0.9427` | `True` | `False` |
| **`CMD8_NORM`** | **`+0.2434`** | `+0.0541` | **`+0.0858`** | **`-0.0317`** | **`-0.6354`** | **`-0.0229 / -0.0405`** | `+0.0594 / +0.0984` | `0.9216 / 0.9437` | `True` | `False` |
| **`CMD8`** | **`+0.3875`** | `+0.0178` | **`+0.1359`** | **`-0.1181`** | **`-0.7218`** | **`-0.0977 / -0.1384`** | **`+0.0200 / +0.1763`** | **`0.9230 / 0.9425`** | **`True`** | **`TRUE`** |

**Key findings:**
1. **`CMD8` passes the frozen meaningful reversal criterion (`MEANINGFUL_REVERSAL = True`):**
   - `D = -0.1181 ≤ -0.10` (**`ΔD = -0.7218`** — a **72.2 pp reversal** of the coverage interaction relative to `BASE`!).
   - `G_col = +0.1359 > 0`, `G_cmd = +0.0178`.
   - `D < 0` in **both** directions (`q0: -0.0977`, `q1: -0.1384`).
   - Historical `D0` accessibility preservation holds (`bal u80 AUC`: `cmd = 0.9230`, `col = 0.9425`).
   - Common `E = B600 \ B200`: `k200 − k20` reverses completely from `+0.5631 / +0.0003` (`BASE`) to **`+0.0200 / +0.1763` (`CMD8`)**.
2. **Energy controls establish subspace specificity (double dissociation):**
   - **`GLOBAL8`** (`c · X`, matched to `CMD8`'s total Frobenius norm) is indistinguishable from `BASE` (`P = -0.7601 vs -0.7635`, `D = +0.6022 vs +0.6037`, **`ΔD = -0.0015`**). Total feature energy does **not** cause the reversal.
   - **`CMD8_NORM`** (`Z / c`, matched to `BASE`'s total Frobenius norm) still reverses both preference and coverage interaction in **both** directions (`P = +0.2434`, `D = -0.0317`, `ΔD = -0.6354`, `q0: -0.0229`, `q1: -0.0405`, `E`: `+0.0594 / +0.0984`), though smaller in magnitude than unnormalized `CMD8` (`-0.1181` vs `-0.0317`), missing the `-0.10` threshold.
3. **Headroom-adjusted secondary (`G_t / (1 − A20_t)` at `u480`, all denominators `≥ 0.05`):**
   - `BASE`: `cmd 0.7190 / col 0.0030`
   - `GLOBAL8`: `cmd 0.7103 / col -0.0088`
   - `CMD4`: `cmd 0.2809 / col 0.1281`
   - `CMD8_NORM`: `cmd 0.2238 / col 0.4186`
   - `CMD8`: **`cmd 0.0886 / col 0.5272`**

## 3. Discrepancies & Complete Independent Verification

- **Job `15592229` (first attempt, `0:03`):** failed on an overly tight absolute `1e-10` Frobenius-norm assertion (`~2e-14` relative error on norm `~5,805`). Fixed to relative `1e-12 * norm` and rerun cleanly as SLURM job `15592260`.
- **Independent zero-production-import verifier (`a3_11d1_verify.py`):**
  - Energy scalars: `c_a_err = 8.88e-16`, `c_v_err = 4.71e-14`.
  - Pure-NumPy `FUSE2` forward across **ALL `3,840 / 3,840` new checkpoints** (`510.5s` CPU): `0` nonfinite params, `max_raw_dev_logit_err = 3.53e-5`, **`max_saved_logit_metric_err = 0.0`**, **`max_summary_40_rows_err = 0.0`**.
  - Single-entrypoint `validate_bundle`: clean pass + **`8 / 8` exact intended corruption rejections** (`DEV_LEAKAGE_IN_SCALAR`, `ENERGY_SCALAR_CORRUPTION`, `WRONG_BASIS_OR_GAIN`, `HIDDEN_NORMALIZATION`, `WRONG_DIRECTION`, `ASSIGNMENT_REUSE_ERROR`, `FINITE_LOGIT_CORRUPTION`, `ALTERED_CONTRAST_METRIC`).
  - Minor float64-vs-float32 note: `max_numpy_dev_metric_err = 1.4468e-4 = 1 / 6,912` (single AUROC rank tie-swap between NumPy `float64 erf` and PyTorch `float32 F.gelu` within `max_logit_err = 3.53e-5`; all `3,840` saved-logit metrics match to `0.0`).

## 4. Resources & Artifacts

- **GPU:** SLURM `15592260` (`1× RTX A6000`, `gpu0301`, `00:14:43`, `~0.245 / 5.0` GPU-h; `846.4s` train, `30.84s` score).
- **CPU:** `510.5s` full `3,840`-ckpt NumPy verify + `15s` saved-logit/summary/mutation check (`<0.3 / 40.0` core-h).
- **Private storage:** `1.7 GiB / 10.0 GiB` (`$ACMMM_DATA/paper_a-a3_11d1`).
- **Downloads / extraction / sealed access:** `0`.
- **Public artifacts:** `A3_11D1_{FROZEN_PROTOCOL.json,REPORT.md,GEOMETRY_TABLE.csv,SUMMARY_U480.csv,SUMMARY_ALL_STEPS.csv,TRAJ_NEW_480.csv}`, `a3_11d1_{build_controls,run,verify}.py`, `a3_11d1_run.sbatch`, `receipts/A3_11D1_{GEOMETRY,RUN,VERIFY}_RECEIPT.json`.

**STOP after A3-11D1.**
