# PB-S2D0-R Report — Source Training Consistency Repair & Failure Diagnosis

- **Classification:** Controlled repair & failure diagnosis (`WEAR sbj_1..17`, `4` rotations × `5` seeds = `20` configs, all `7` regimes; zero `sbj_0`/sealed access, zero IMU retraining, zero downloads/installs). Historical `pbs2c1/`, `pbs2c1r/`, `pbs2d0/` preserved byte-for-byte unchanged.
- **Freeze commit:** `0110910989385d4cc952c01a837eadc1fa3737a2` (verifier typo fix `5f6363f`; failed `15602904` & cancelled `15602905` preserved in accounting).

## 1. Task 1 — S2C1-R Matched-Device (CUDA) Verification Repair

- **Receipt:** [CMJ_S2C1R_CUDA_PARITY_RECEIPT.json](CMJ_S2C1R_CUDA_PARITY_RECEIPT.json) (`15602913`, `00:01:57`, `0:0`, **original `1e-4` tolerance preserved**):
  - `device = cuda`, **`all_passed = true`**
  - **`pI_err = 6.99e-06`** (`<< 1e-4`), **`sF_err = 1.19e-07`** (`<< 1e-4`)
  - **`sel_mismatches = 0`** across all `20/20` configs (`A` and `C` reconstructed directly from checkpoints on GPU)
  - **`constraint_violations = 0`** across all `20/20` configs × both `F` and `H`
  - **`4/4` genuine mutations rejected** after clean pass.
- Confirms the previous `pbs2c1r` `1.90e-4 / 2.29e-4` flag was pure cross-device CPU-vs-CUDA `float32` GRU rounding.

## 2. Task 2 — Root-Cause Diagnosis: Massive In-Sample IMU Asymmetry

| Split / Source Regime | `IMU F1` | `IMU NLL` | `SRC F1` | `SRC NLL` | `SRC conf` | `SRC ent` | `SRC logit std` | `SRC ECE` | `mean |ell|` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `backbone_train` (in-sample IMU + full `f_src`) | **0.963** | **0.250** | 0.988 | 0.114 | 0.910 | 0.400 | 2.88 | 0.077 | 1.41 |
| `backbone_train` `R0` (ep 12 OOF, full `T_IV`) | **0.963** | **0.250** | 0.873 | 0.386 | 0.884 | 0.399 | 3.67 | 0.035 | 3.20 |
| `backbone_train` `R1` (ep 1 OOF, full `T_IV`) | **0.963** | **0.250** | 0.866 | 0.519 | 0.716 | 1.046 | 2.29 | 0.165 | 1.28 |
| `backbone_train` `R1m` (ep 1 inner_fit, full `T_IV`) | **0.963** | **0.250** | 0.834 | 0.623 | 0.668 | 1.214 | 2.12 | 0.189 | 1.37 |
| `backbone_train` `R2` (best inner_val ep, full `T_IV`) | **0.963** | **0.250** | 0.847 | 0.481 | 0.796 | 0.736 | 2.76 | 0.074 | 1.78 |
| `backbone_train` `R3` (`R2` + inner `T_IV=0.901`) | **0.963** | **0.250** | 0.847 | 0.463 | 0.887 | 0.367 | 4.40 | 0.041 | 4.51 |
| **`policy_fit` (out-of-sample IMU + full `f_src`)** | **0.596** | **1.146** | 0.686 | 0.830 | 0.759 | 0.830 | 2.69 | 0.050 | 1.28 |
| **`evaluation` (out-of-sample IMU + full `f_src`)** | **0.621** | **1.130** | 0.708 | 0.802 | 0.761 | 0.823 | 2.70 | 0.048 | 1.32 |

- **Confirmed primary defect:** **`backbone_train` in-sample IMU (`0.963 F1 / 0.250 NLL`) vs `policy_fit`/`evaluation` (`0.596–0.621 F1 / 1.130–1.146 NLL`) — a `+0.88 nat` NLL shift!** Every OOF source regime looks worse than the in-sample IMU baseline during utility training, explaining the persistent `-0.37` to `-0.46` underestimation bias.
- **Confirmed secondary defect:** S2B1 selected `ep_src = 1` (`19/20`) / `2` (`1/20`), whereas S2D0 trained OOF sources to epoch `12` (`inner_val` trajectory min at epoch `2–3`: `[0.6189, 0.5305, 0.5295, 0.5379, ..., 0.5944]`; `R2` picks `ep=2` `16×`, `ep=3` `11×`, mean `eff_sizes`: `outer_fit=5.67, inner_fit=4.67, inner_val=1.0`).
- **Feasibility of fully participant-cross-fitted IMU:** Existing `FrozenIMU` trains in `<30s`/fold on 1× A6000; 3-fold OOF IMU on `backbone_train` across 20 configs requires ~`0.5 GPU-h` total — fully feasible within budget if authorized in a future stage.

## 3. Task 3–5 — Controlled Source Repairs & Primary `fixed4` Raw Results (`n=17`)

| Variant | F1(19) | NLL | Seg50 | FP/1k | MeanE | `bias(Δ1)` | `RMSE` | `mean α` / `gate` | `frac(α=0)` | Util AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `R0_unif_F` (repro) | 0.6170 | 1.0343 | 0.0841 | 67.2 | 0.400 | -0.410 | 1.125 | 0.49 | 0.10 | 0.634 |
| `R0_iid_F` | 0.6166 | 1.0350 | 0.0845 | 67.4 | 0.400 | -0.415 | 1.127 | 0.48 | 0.10 | 0.630 |
| `R1_iid_F` | 0.6194 | 1.0472 | 0.0853 | 68.1 | 0.392 | -0.365 | 1.058 | 0.50 | 0.10 | 0.649 |
| `R1m_iid_F` | 0.6168 | 1.0467 | 0.0842 | 68.0 | 0.391 | -0.366 | 1.057 | 0.50 | 0.09 | 0.644 |
| `R2_iid_F` | 0.6194 | 1.0459 | 0.0830 | 68.3 | 0.399 | -0.405 | 1.133 | 0.50 | 0.13 | 0.646 |
| `R3_iid_F` | 0.6160 | 1.0428 | 0.0828 | 68.0 | 0.403 | -0.457 | 1.163 | 0.46 | 0.11 | 0.619 |
| `R0_iid_F_biascal` | 0.6346 | 0.9642 | 0.0608 | 81.7 | 0.388 | -0.043 | 1.072 | 0.79 | 0.01 | 0.630 |
| **`R1_iid_F_biascal`** | **0.6412** | **0.9555** | 0.0625 | 80.6 | 0.373 | **-0.031** | **1.018** | 0.80 | 0.01 | **0.649** |
| `R3_iid_F_biascal` | 0.6351 | 0.9710 | 0.0619 | 83.0 | 0.390 | -0.047 | 1.095 | 0.79 | 0.02 | 0.619 |
| `R3_iid_G` (shuffled) | 0.6065 | 1.0622 | 0.0931 | 61.2 | 0.409 | -0.561 | 1.088 | 0.23 | 0.01 | 0.527 |
| `R3_iid_H` (NLL gate) | 0.6157 | 1.0698 | 0.0918 | 64.6 | 0.401 | — | — | `gate=0.44` | — | **0.701** |
| `pf_const_alpha` (`mean=0.912`) | 0.6602 | **0.8872** | 0.0474 | 93.4 | 0.358 | — | — | 0.91 | — | — |
| `S2B1_F_surv` | **0.6609** | 0.8874 | 0.0451 | 96.0 | 0.366 | — | — | — | — | — |
| `S2B1_H_ecep` | **0.6622** | **0.8807** | 0.0484 | 95.1 | 0.382 | — | — | — | — | — |
| `oracle_I` | 0.7291 | 0.7180 | 0.1058 | 69.2 | 0.492 | — | — | — | — | — |

**Key paired contrasts (`fixed4` raw, `10,000` draws, `W/T/L`):**
- `R1 − R0` (`F`): `F1 = +0.0028 [-0.0006, +0.0064]` (`8/0/9`), `NLL = +0.0121 [+0.0007, +0.0276]` (`12/0/5`)
- `R0_iid − R0_unif` (`F`): `F1 = -0.0004 [-0.0012, +0.0001]` (`2/13/2`), `NLL = +0.0007` (selection distribution negligible)
- `R2 − R1m` (`F`): `F1 = +0.0026 [-0.0021, +0.0068]` (`12/0/5`), `NLL = -0.0008`
- `R3 − R2` (`F`): `F1 = -0.0034 [-0.0067, -0.0003]` (`5/0/12`), `NLL = -0.0031`
- **`R3_F_biascal − R3_F`**: **`F1 = +0.0191 [+0.0142, +0.0239]` (`16/0/1`), `NLL = -0.0719 [-0.1130, -0.0398]` (`1/0/16`)**
- `R3_F − R3_G`: `F1 = +0.0095 [+0.0069, +0.0123]` (`17/0/0`), `NLL = -0.0194 [-0.0340, -0.0042]` (`5/0/12`)
- `R3_F_biascal − S2B1_F_surv`: **`F1 = -0.0258 [-0.0467, -0.0067]` (`5/0/12`), `NLL = +0.0835 [+0.0309, +0.1534]` (`14/0/3`)**

**`R3_iid_H` continuous gate histogram (`10` bins `[0..1]`):** `[0.290, 0.097, 0.063, 0.048, 0.047, 0.052, 0.064, 0.076, 0.104, 0.159]` (strongly bimodal; `29.0%` pushed to `[0, 0.1)` by in-sample IMU dominance). Note: `H` gate values are mixing weights, NOT predicted log-score gains.

## 4. Verification, Resources & Summary

- **PB-S2D0-R zero-import verifier (`CMJ_PBS2D0R_VERIFY_RECEIPT.json`):** **`all_passed = true`**, `max_f1_err = 0.0`, `max_nll_err = 1.761e-09`, `max_boot_err = 0.0`, **`6/6` genuine artifact-copy mutations rejected**.
- **Resources (`CMJ_PBS2D0R_RESOURCE_ACCOUNTING.json`, incl. failed/cancelled):** GPU **`0.3750 / 15.0 GPU-h`**, CPU **`0.3710 / 60.0 core-h`**, peak RSS **`2.020 / 32.0 GiB`**, private **`68 MiB / 8.0 GiB`**, public **`1.2 MiB / 10.0 MB`**.
- **Confirmed defects vs measured effects vs hypotheses:**
  - *Confirmed defects:* (1) `S2D0` used epoch-12 OOF sources instead of epoch 1–2; (2) `S2D0` used uniform-lag `policy_fit` selection; (3) `S2C1-R` CPU-vs-CUDA mismatch (now resolved on CUDA: `6.99e-6 / 1.19e-7`, `all_passed=true`); (4) **`backbone_train` in-sample IMU (`0.963 F1 / 0.250 NLL`) vs OOF/eval (`0.596–0.621 F1 / 1.130–1.146 NLL`)**.
  - *Measured effects:* Source epoch/temperature/selection repairs alone change `F1` by only `±0.003`; `policy_fit` mean bias correction recovers **`+0.019` to `+0.022 F1`**, closing ~half the gap to `S2B1_F_surv` (`0.6412` vs `0.6609`).
  - *Hypothesis (untested here):* Fully participant-cross-fitted IMU on `backbone_train` is required to remove the remaining `-0.020 to -0.026 F1` gap caused by poisoned in-sample IMU features and targets. **STOP after PB-S2D0-R.**
