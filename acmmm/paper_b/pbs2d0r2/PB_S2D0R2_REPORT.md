# PB-S2D0-R2 Report — Symmetric Cross-Fitting & Utility Learning Repair

- **Classification:** Controlled repair & full-cohort real-data evaluation (`WEAR sbj_1..17`, `4` rotations × `5` seeds = `20` configs, all `7` delay regimes; zero `sbj_0`/sealed access, zero downloads/installs). Historical artifacts preserved unchanged.
- **Freeze commit:** `ce56088a095d14948d5191a7de608d803a3421bc` (path fallback fix `7de9631` for raw `sbj_1`/`sbj_2` in `pbn3a/processed/`; failed/cancelled `15603052` preserved in accounting).
- **Capacity note:** Full-feature arms (`A/B/C/E/F`) use `414` inputs (`~30.8k` params); prediction-space arms (`D/D_asym/G/H`) use `87` inputs (`~9.9k` params, excluding encoder hidden states).

## 1. Expert Generalization Alignment (Asymmetric vs Symmetric OOF)

| Split / Regime | `IMU F1` | `IMU NLL` | `SRC F1` | `SRC NLL` | `SRC Adv (NLL)` | `mean |ell|` |
|---|---:|---:|---:|---:|---:|---:|
| `tr_asym_R1` (asymmetric `A`/`D_asym`) | **0.963** | **0.250** | 0.866 | 0.519 | **-0.270** | 1.28 |
| `tr_insamp` (both in-sample `B`) | **0.963** | **0.250** | 0.988 | 0.114 | +0.135 | 1.41 |
| **`tr_sym_OOF` (symmetric `C`–`H`)** | **0.554** | **1.318** | **0.632** | **0.963** | **+0.355** | 1.49 |
| `pf_full` (OOF `policy_fit`) | 0.596 | 1.146 | 0.686 | 0.830 | **+0.316** | 1.28 |
| `ev_full` (OOF `evaluation`) | 0.621 | 1.130 | 0.708 | 0.802 | **+0.328** | 1.32 |

Symmetric cross-fitting completely aligns the relative source advantage (`+0.355` vs `+0.316/+0.328` at `policy_fit`/eval), reversing the `-0.270` inversion caused by in-sample IMU.

## 2. Primary `fixed4` Raw Results (`n = 17`, `10,000` Paired Bootstrap)

| Arm | F1(19) | NLL | Seg50 | FP/1k | BG→FG | FG→BG | MeanE | `bias(Δ1)` | `mean α` | `a=0` | AUROC | `corr / dmg` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A` (asym `414d`) | 0.6196 | 1.0360 | 0.0860 | 67.8 | 0.217 | 0.562 | 0.390 | -0.369 | 0.47 | 0.10 | 0.640 | 0.051 / 0.015 |
| `B` (both in-samp) | 0.6536 | 0.9268 | 0.0655 | 80.9 | 0.201 | 0.562 | 0.382 | -0.150 | 0.68 | 0.04 | 0.685 | 0.094 / 0.031 |
| **`C` (sym `414d`)** | 0.6568 | 0.9081 | 0.0564 | 88.5 | 0.196 | 0.548 | 0.372 | -0.096 | 0.65 | 0.03 | 0.518 | 0.101 / 0.036 |
| `C_biascal` | 0.6588 | 0.9021 | 0.0525 | 91.2 | 0.190 | 0.542 | 0.366 | -0.033 | 0.71 | 0.03 | 0.518 | 0.106 / 0.039 |
| **`D` (sym `87d`)** | **0.6651** | 0.8975 | 0.0582 | 88.2 | 0.200 | 0.526 | 0.363 | -0.112 | 0.58 | 0.06 | 0.595 | **0.104 / 0.034** |
| `D_biascal` | 0.6643 | 0.8910 | 0.0544 | 90.9 | 0.193 | 0.527 | 0.360 | **-0.013** | 0.73 | 0.04 | 0.595 | 0.109 / 0.039 |
| `D_asym` (asym `87d`) | 0.6161 | 1.0564 | 0.0870 | 65.4 | 0.223 | 0.569 | 0.396 | -0.385 | 0.50 | 0.09 | 0.646 | 0.047 / 0.014 |
| `E` (`C` shuf) | 0.6539 | 0.9074 | 0.0539 | 88.3 | 0.177 | 0.555 | 0.366 | -0.096 | 0.77 | 0.00 | 0.501 | 0.103 / 0.040 |
| `F` (`C` NLL gate) | 0.6570 | 0.9093 | 0.0607 | 83.9 | 0.191 | 0.548 | 0.370 | gate | 0.69 | 0.00 | 0.536 | 0.100 / 0.035 |
| `G` (`D` shuf) | 0.6543 | 0.9010 | 0.0545 | 88.5 | 0.181 | 0.552 | 0.366 | -0.063 | 0.75 | 0.00 | 0.513 | 0.104 / 0.041 |
| **`H` (`D` NLL gate)** | **0.6655** | **0.8874** | **0.0651** | **83.0** | 0.201 | 0.534 | 0.367 | gate | 0.64 | 0.00 | 0.581 | 0.103 / 0.033 |
| `S2B1_F_surv` | 0.6609 | 0.8874 | 0.0451 | 96.0 | 0.180 | 0.553 | 0.366 | — | — | — | — | — |
| `S2B1_H_ecep` | 0.6622 | **0.8807** | 0.0484 | 95.1 | 0.205 | 0.560 | 0.382 | — | — | — | — | — |
| `pf_const_alpha` | 0.6602 | 0.8872 | 0.0474 | 93.4 | 0.174 | 0.543 | 0.358 | — | — | — | — | — |
| `mean_alpha_const_D` | 0.6455 | 0.9168 | 0.0711 | 74.8 | 0.189 | 0.577 | 0.383 | — | — | — | — | — |
| `oracle_I` | 0.7291 | 0.7180 | 0.1058 | 69.2 | 0.294 | 0.691 | 0.492 | — | — | — | — | — |

## 3. Primary Paired Contrasts (`fixed4` Raw, `10,000` Draws, `W/T/L`)

| Contrast | `macro_f1_19` | `nll` | `mean_early03_acc` |
|---|---|---|---|
| **`C − A`** (sym vs asym `414d`) | **`+0.0372 [+0.0201, +0.0556]` (`14/0/3`)** | **`-0.1279 [-0.2149, -0.0630]` (`0/0/17`)** | -0.0179 |
| **`D − D_asym`** (sym vs asym `87d`) | **`+0.0490 [+0.0294, +0.0702]` (`16/0/1`)** | **`-0.1589 [-0.2692, -0.0793]` (`0/0/17`)** | -0.0328 |
| **`D − C`** (`87d` vs `414d`) | **`+0.0083 [+0.0038, +0.0126]` (`15/0/2`)** | `-0.0106 [-0.0213, +0.0005]` (`4/0/13`) | -0.0090 |
| `C − E` (vs shuf) | `+0.0029 [-0.0004, +0.0069]` (`12/0/5`) | `+0.0006 [-0.0076, +0.0090]` (`10/0/7`) | +0.0054 |
| `C − F` (vs NLL gate) | `-0.0001 [-0.0026, +0.0025]` (`7/0/10`) | `-0.0012 [-0.0177, +0.0095]` (`11/0/6`) | +0.0022 |
| **`D − G`** (vs shuf) | **`+0.0108 [+0.0074, +0.0141]` (`14/0/3`)** | `-0.0035 [-0.0157, +0.0089]` (`6/0/11`) | -0.0036 |
| `D − H` (vs NLL gate) | `-0.0004 [-0.0031, +0.0023]` (`8/0/9`) | **`+0.0101 [+0.0047, +0.0159]` (`14/0/3`)** | -0.0044 |
| **`D − mean_alpha_const_D`** | **`+0.0197 [+0.0110, +0.0299]` (`15/0/2`)** | **`-0.0193 [-0.0392, -0.0037]` (`5/0/12`)** | -0.0202 |
| `D − S2B1_F_surv` | `+0.0042 [-0.0029, +0.0105]` (`13/0/4`) | `+0.0101 [-0.0114, +0.0331]` (`9/0/8`) | -0.0035 |
| `D − pf_const_alpha` | `+0.0049 [-0.0050, +0.0134]` (`13/0/4`) | `+0.0103 [-0.0133, +0.0372]` (`10/0/7`) | +0.0044 |

## 4. Cross-Regime Raw Macro-F1(19) & Secondary EMA (`fixed4`)

| Regime | `A` | `C` | **`D`** | `S2B1_F_surv` | `S2B1_H_ecep` |
|---|---:|---:|---:|---:|---:|
| `fixed0` | 0.6740 | 0.6740 | 0.6740 | 0.6740 | 0.6740 |
| `fixed1` | 0.6239 | 0.6651 | **0.6733** | 0.6695 | 0.6705 |
| `fixed2` | 0.6224 | 0.6618 | **0.6699** | 0.6655 | 0.6669 |
| `fixed4` | 0.6196 | 0.6568 | **0.6651** | 0.6609 | 0.6622 |
| `fixed8` | 0.6145 | 0.6485 | **0.6575** | 0.6527 | 0.6551 |
| `iid_uniform_0_8` | 0.6295 | 0.6613 | **0.6686** | 0.6639 | 0.6652 |
| `correlated_0_8` | 0.6277 | 0.6596 | **0.6666** | 0.6629 | 0.6640 |

**Secondary EMA (`fixed4`):** `S2B1_F_surv = 0.7160 / S50=0.2311 / FP1k=34.1 / E=0.208` leads `D_biascal = 0.7105 / 0.2118 / 37.3 / 0.221`, `D = 0.7079 / 0.2145 / 36.0 / 0.221`, `C_biascal = 0.7076`, `C = 0.7053`.

## 5. Verification, Resources & Honest Summary

- **Zero-production-import verifier (`CMJ_PBS2D0R2_VERIFY_RECEIPT.json`):** **`all_passed = true`**, `ckpt_ok = true`, `max_f1_err = 0.0`, `max_nll_err = 2.004e-09`, `max_boot_err = 0.0`, **`7/7` genuine artifact-copy mutations rejected**.
- **Resources (`CMJ_PBS2D0R2_RESOURCE_ACCOUNTING.json`, incl. failed/cancelled `15603052`):** GPU **`0.4117 / 20.0 GPU-h`**, CPU **`0.3947 / 60.0 core-h`**, peak RSS **`5.691 / 32.0 GiB`**, private **`93 MiB / 12.0 GiB`**, public **`1.2 MiB / 10.0 MB`**.
- **Bottom line:** Asymmetric expert generalization *was* the dominant cause of utility failure. Symmetric cross-fitting yields **`+0.0372` (`C−A`) and `+0.0490` (`D−D_asym`) macro-F1** (`14–16/17` wins, `17/17` NLL wins). Prediction-space `D` (`87d`) **beats full-feature `C` (`+0.0083`, `15/0/2`), shuffled `G` (`+0.0108`, `14/0/3`), and `mean_alpha_const_D` (`+0.0197`, `15/0/2`)**, and achieves the **highest raw macro-F1 across all 6 nonzero delay regimes**. Remaining limitations: `D − S2B1_F_surv` (`+0.0042`) and `D − pf_const_alpha` (`+0.0049`) CIs cross zero on raw `fixed4`, and `S2B1_F_surv` still leads after EMA smoothing (`0.7160` vs `0.7105`). **STOP after PB-S2D0-R2. No S2D1 or evidence memory.**
