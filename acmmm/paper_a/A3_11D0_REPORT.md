# A3-11D0 — Exploratory Invertible Interaction-Preference Intervention Feasibility

- **Status:** `A3_11D0_SUBSPACES_VERIFIED` / `A3_11D0_RUN_COMPLETE` / `A3_11D0_VERIFY_PASS`
- **Classification:** **EXPLORATORY privileged mechanism intervention** (`C0` confirmatory protocol and sealed evaluation speakers preserved untouched)
- **Date:** 2026-12-30
- **Branch / Pre-outcomes freeze:** `codex/acmmm-audit` / `e64771cb3023dd9b40a2bba5fb926a56331fdea8` (starting HEAD `bd720182a382fa0120e1c9ca25ac4cce25021277`)
- **Scope:** Existing `B600` fit (`20` speakers, `4,800` unique recordings) + unchanged `3` dev speakers (`s13, s18, s28`). Seeds `[42,1027,3407,67,666]`. ZERO sealed access, downloads, or feature extraction.
- **Privileged annotation use:** Fit-only command/color word labels were used strictly to estimate speaker-centered 3D attribute subspaces `U` on the `4,800` `B600` fitting recordings (zero dev data in basis estimation). Applied identically as an invertible linear gain `X' = X + (γ − 1)(XU)Uᵀ` with **no** further standardization, whitening, or normalization.

## 1. Subspace Geometry (`A3_11D0_GEOMETRY_TABLE.csv`)

- **Ranks:** all `cmd`, `col`, `rand` bases are **rank `3`** in both audio (`d=128`) and video (`d=768`).
- **Orthonormality / symmetry / idempotence / inverse recovery (`float64`):** `orth_err ≤ 1.55e-15`, `sym_err = 0.0`, `idem_err ≤ 4.44e-16`, `inv_recovery_err ≤ 2.34e-13`.
- **Principal angles (`cmd` vs `col`):** audio **`[75.83°, 83.03°, 89.30°]`**, video **`[72.36°, 82.65°, 87.17°]`** (nearly orthogonal).
- **Subspace energy fractions (`fit` / `dev`):** audio `cmd 0.0832 / 0.0660`, `col 0.1289 / 0.1292`, `rand 0.0258 / 0.0286`; video `cmd 0.1293 / 0.1162`, `col 0.2173 / 0.1953`, `rand 0.0043 / 0.0037`.
- **Singular values:** audio `cmd [8.57, 8.13, 5.69]`, `col [16.87, 16.21, 14.79]`; video `cmd [11.76, 8.82, 8.38]`, `col [15.62, 14.00, 9.06]`.

## 2. Feasibility Table (`A3_11D0_FEASIBILITY_TABLE.csv`)

| Arm | `γ` | `P_u480` | `P_q0_u480` | `P_q1_u480` | `α=0 bg cmd` | `α=0 bg col` | `bal AUC cmd u80` | `bal AUC col u80` | `ΔAUC cmd` | `ΔAUC col` | **Feasible?** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **`BASE`** | `1` | `-0.7635` | `-0.7625` | `-0.7646` | `0.8785` | `0.8806` | `0.9016` | `0.9402` | `0.0000` | `0.0000` | `False` |
| **`CMD2`** | `2` | `-0.7573` | `-0.7556` | `-0.7590` | `0.8868` | `0.8788` | `0.9146` | `0.9402` | `+0.0130` | `+0.0001` | `False` |
| **`CMD4`** | `4` | `+0.0236` | `-0.0639` | `+0.1111` | `0.9024` | `0.8969` | `0.9201` | `0.9427` | `+0.0185` | `+0.0025` | `False` |
| **`CMD8`** | **`8`** | **`+0.3875`** | **`+0.4056`** | **`+0.3694`** | **`0.8705`** | **`0.8722`** | **`0.9230`** | **`0.9425`** | **`+0.0214`** | **`+0.0023`** | **`TRUE (5/5)`** |
| **`COL4`** | `4` | `-0.7694` | `-0.7639` | `-0.7750` | `0.8747` | `0.8788` | `0.8478` | `0.9448` | **`-0.0538`** | `+0.0047` | `False` |
| **`RAND4`** | `4` | `-0.7677` | `-0.7583` | `-0.7771` | `0.8816` | `0.8844` | `0.9021` | `0.9402` | `+0.0005` | `+0.0001` | `False` |

**Key findings:**
1. **`CMD8` passes ALL 5/5 frozen feasibility criteria**, cleanly reversing the background-only inductive preference from `col_mismatch` (`P = -0.7635`) to `cmd_mismatch` (`P = +0.3875`; `q0: +0.4056`, `q1: +0.3694`), while preserving `α=0` background accuracy (`0.8705/0.8722`) and improving balanced `u80` distinguishing AUROC on both targets (`cmd +0.0214`, `col +0.0023`).
2. **`CMD4`** sits at the transition boundary (`u40: +0.5149 → u480: +0.0236`, opposite signs across directions). **`CMD2`** reverts to `col_mismatch` (`u20: -0.1646 → u480: -0.7573`).
3. **Controls confirm specificity:** **`RAND4`** is indistinguishable from `BASE` (`P_u480 = -0.7677`, `ΔAUC = +0.0005/+0.0001`); **`COL4`** deepens `col` preference (`-0.7694`) and drops balanced `cmd` AUROC by `-0.0538` (failing `crit_drop_le_05`).

## 3. Preference Trajectories (`P = cmd_dist_acc − col_dist_acc`, `α=0`)

| Arm | `u20` | `u40` | `u80` | `u120` | `u160` | `u240` | `u320` | `u480` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `BASE` | `-0.5962` | `-0.7337` | `-0.7542` | `-0.7517` | `-0.7556` | `-0.7611` | `-0.7635` | `-0.7635` |
| `CMD2` | `-0.1646` | `-0.5188` | `-0.7115` | `-0.7372` | `-0.7455` | `-0.7476` | `-0.7514` | `-0.7573` |
| `CMD4` | `+0.4917` | `+0.5149` | `+0.2826` | `+0.1538` | `+0.0972` | `+0.0604` | `+0.0399` | `+0.0236` |
| **`CMD8`** | **`+0.5448`** | **`+0.6038`** | **`+0.6431`** | **`+0.5639`** | **`+0.4715`** | **`+0.4132`** | **`+0.3976`** | **`+0.3875`** |
| `COL4` | `-0.7417` | `-0.7747` | `-0.7712` | `-0.7747` | `-0.7743` | `-0.7705` | `-0.7681` | `-0.7694` |
| `RAND4` | `-0.5611` | `-0.7434` | `-0.7594` | `-0.7625` | `-0.7604` | `-0.7705` | `-0.7681` | `-0.7677` |

## 4. Parity & Complete Independent Verification

- **`BASE` vs `C2C` parity (Phase 1, before any intervention dev scoring):** `max_base_c2c_param_diff = 0.00e+00`, `max_base_c2c_fit_acc_diff = 0.00e+00`.
- **Independent zero-production-import verifier (`a3_11d0_verify.py`, `302.75s` CPU):**
  - Independent `float64` subspace projector errors: **`0.0`** (`a_cmd, a_col, v_cmd, v_col`).
  - Full pure-NumPy `FUSE2` forward on **ALL `1,920 / 1,920` checkpoints**: `0` nonfinite params, `max_raw_dev_logit_err = 4.10e-5`, **`max_dev_acc_err = 0.0`**, **`max_pref_err = 0.0`**, `max_fit_acc_err = 1.04e-4` (`1/9,600` single near-zero fit tie flip).
  - Single-entrypoint `validate_bundle`: clean pass + **`9 / 9` exact intended corruption rejections** (`DEV_LEAKAGE_IN_BASIS`, `WRONG_BASIS_OR_GAIN`, `HIDDEN_NORMALIZATION`, `SCHEDULE_SUBSTITUTION`, `VALID_BINARY_LABEL_FLIP`, `CONDITION_SWAP`, `FINITE_PARAM_CHANGE`, `NON_SIGN_CHANGING_LOGIT_CORRUPTION`, `ALTERED_PREFERENCE_METRIC`).

## 5. Resources & Artifacts

- **GPU:** SLURM `15591894` (`1× RTX A6000`, `gpu0301`, `00:07:05`, `~0.118 / 5.0` GPU-h; `385.6s` train, `12.53s` score).
- **CPU:** `302.75s` full `1,920`-ckpt verifier (`<0.2 / 40.0` CPU core-h).
- **Private storage:** `857 MiB / 8.0 GiB` (`$ACMMM_DATA/paper_a-a3_11d0`).
- **Downloads / extraction / sealed access:** `0`.
- **Public artifacts:** `A3_11D0_{FROZEN_PROTOCOL.json,REPORT.md,GEOMETRY_TABLE.csv,FEASIBILITY_TABLE.csv,PREF_TRAJ.csv,TRAJ_ALL_240.csv}`, `a3_11d0_{build_subspace,run,verify}.py`, `a3_11d0_run.sbatch`, `receipts/A3_11D0_{GEOMETRY,RUN,VERIFY}_RECEIPT.json`.

**STOP after A3-11D0.**
