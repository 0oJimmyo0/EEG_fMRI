# PB-S2B1 Report — Event-Conditioned Evidence Propagation (ECEP)

- **Classification:** Retrospective full-cohort real-data evaluation (`WEAR sbj_1..17`, `4` rotations × `5` seeds = `20` configs, zero `sbj_0`/sealed access, zero IMU backbone retraining).
- **Freeze commit:** `8bd62b6219f606d3f6de08dbc56e59f6a27c07fe` (verifier update: `a04a35f`).
- **Parameter counts:** `f_src = 297,875`, `F_surv = 24,769`, `H_ecep = 25,693`, `I_disc = 27,155`, `J_shuf = 25,693`.
- **Numerical health:** `total_logL_nonfinite = 0` (no silent clipping), `max_B_col_sum_err = 1.48e-7` (`float32` softmax), `total_ecep_inf_sec_all_regimes = 24.21s`.

## 1. Primary `fixed4` Results (2s visual delay; `10,000` paired participant bootstrap, `n=17`)

| Method | Raw F1(19) | Raw FG(18) | Raw Acc | Raw NLL | Stable Acc | Cond FG Acc | Seg F1@50 | Edit | FP/1k | BG→FG `0–3` | FG→BG `0–3` | `bgcal` F1(19) | `bgcal` NLL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A` (IMU-only) | 0.5765 | 0.5692 | 0.6666 | 1.1956 | 0.6814 | 0.7268 | 0.0973 | 0.1266 | 58.5 | 0.246 | 0.593 | 0.6068 | 1.3104 |
| `B` (stale `pIV_u`) | 0.6549 | 0.6496 | 0.7282 | 0.9261 | 0.7591 | 0.8046 | 0.0508 | 0.0894 | 89.9 | 0.084 | 0.324 | 0.6976 | 0.9827 |
| `C` (prob mix) | 0.6561 | 0.6509 | 0.7308 | 0.8981 | **0.7607** | **0.8123** | 0.0627 | 0.0990 | 81.8 | 0.090 | 0.350 | **0.7043** | 0.9666 |
| `D` (logit mix) | 0.6521 | 0.6467 | 0.7290 | 0.9132 | 0.7581 | 0.8085 | 0.0665 | 0.1029 | 78.9 | 0.094 | 0.366 | 0.7007 | 0.9831 |
| `E` (age-only gate) | 0.6579 | 0.6523 | 0.7341 | 0.8900 | 0.7543 | 0.8072 | 0.0498 | 0.0883 | 91.0 | 0.176 | 0.547 | 0.7005 | 0.9553 |
| `F` (survival gate) | 0.6609 | 0.6554 | **0.7353** | 0.8874 | 0.7551 | 0.8076 | 0.0451 | 0.0836 | 96.0 | 0.180 | 0.553 | 0.7015 | **0.9491** |
| `G` (empirical `B`) | 0.6618 | 0.6564 | 0.7349 | 0.8811 | 0.7551 | 0.8088 | 0.0491 | 0.0860 | 92.1 | 0.179 | 0.544 | 0.7015 | 0.9617 |
| **`H` (ECEP)** | **0.6622** | **0.6569** | 0.7337 | 0.8807 | 0.7531 | 0.8084 | 0.0484 | 0.0837 | 95.1 | **0.205** | **0.560** | 0.6998 | 0.9542 |
| `I` (disc MLP) | 0.6042 | 0.5970 | 0.6866 | 1.1490 | 0.7063 | 0.7372 | **0.1021** | **0.1250** | **57.2** | 0.214 | 0.507 | 0.6256 | 1.2311 |
| `J` (shuffled ECEP) | 0.6620 | 0.6566 | 0.7345 | **0.8793** | 0.7546 | 0.8083 | 0.0486 | 0.0850 | 93.1 | 0.183 | 0.543 | 0.7008 | 0.9536 |

**Historical S1C reference baselines (`fixed4`, separate architecture):** `A_MM/MM = 0.6679` (`NLL = 1.3427`, `FP/1k = 62.2`), `C_MM/MM = 0.6596`, `D_MM/MM = 0.6389`, `A_mix_w0.5 = 0.6818` (`NLL = 0.9669`, `FP/1k = 52.3`), `A_ema_g0.5 = 0.6686` (`FP/1k = 39.8`).

### Primary `fixed4` Paired Contrasts (`H_raw` vs controls, `10,000` draws, `W/T/L`)
- `H_raw - C_raw = +0.006098` (`[+0.0014, +0.0110]`, `10/0/7`)
- `H_raw - D_raw = +0.010092` (`[+0.0036, +0.0164]`, `12/0/5`)
- `H_raw - E_raw = +0.004324` (`[-0.0010, +0.0098]`, `12/0/5`)
- `H_raw - F_raw = +0.001291` (`[-0.0023, +0.0048]`, `11/0/6`)
- **`H_raw - G_raw = +0.000418` (`[-0.0021, +0.0030]`, `9/0/8`)** — indistinguishable from unconditional empirical `B(i,j|d)`.
- `H_raw - I_raw = +0.058021` (`[+0.0342, +0.0846]`, `15/0/2`)
- **`H_raw - J_raw = +0.000214` (`[-0.0018, +0.0022]`, `9/0/8`)** — indistinguishable from shuffled relationship supervision.
- `H_raw - A_raw = +0.085693` (`[+0.0589, +0.1134]`, `16/0/1`)

### Cross-Regime Raw Macro-F1(19)
| Regime | `A` | `B` | `C` | `D` | `E` | `F` | `G` | `H` | `I` | `J` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fixed0` | 0.5765 | 0.6740 | 0.6727 | 0.6678 | 0.6740 | 0.6740 | 0.6740 | 0.6740 | 0.6740 | 0.6740 |
| `fixed1` | 0.5765 | 0.6706 | 0.6699 | 0.6653 | 0.6700 | 0.6695 | 0.6708 | 0.6705 | 0.6057 | 0.6707 |
| `fixed2` | 0.5765 | 0.6657 | 0.6659 | 0.6614 | 0.6655 | 0.6655 | 0.6671 | 0.6669 | 0.6047 | 0.6671 |
| `fixed4` | 0.5765 | 0.6549 | 0.6561 | 0.6521 | 0.6579 | 0.6609 | 0.6618 | 0.6622 | 0.6042 | 0.6620 |
| `fixed8` | 0.5765 | 0.6332 | 0.6361 | 0.6334 | 0.6394 | 0.6527 | 0.6531 | **0.6551** | 0.6001 | 0.6537 |
| `iid_uniform_0_8` | 0.5765 | 0.6608 | 0.6614 | 0.6571 | 0.6631 | 0.6639 | 0.6650 | **0.6652** | 0.6146 | 0.6651 |
| `correlated_0_8` | 0.5765 | 0.6564 | 0.6575 | 0.6530 | 0.6601 | 0.6629 | **0.6644** | 0.6640 | 0.6147 | 0.6642 |

## 2. Independent Verification (`CMJ_PBS2B1_VERIFY_RECEIPT.json`)

- **Zero production imports (`true`)**, **`all_passed: true`** (Job `15597095`, `0:0`, `00:00:11`, `735 MiB` RSS).
- **51/51** real WEAR bundles × **10/10** methods (`A..J`) = **510** replays directly against saved production `.npz` artifacts: `max_diff = 4.77e-7` (`I = 9.53e-7`).
- Identities: `d0_recovery_err = 8.88e-16`, `neutral_evidence_err = 1.78e-15`, `pending_visual_leak = 0.0`, `max_B_col_sum_err = 1.48e-7`.
- **Common validator `validate_bundle()`:** passed clean; **rejected `7/7` real mutated copies** (`altered_logits`, `altered_timestamps`, `altered_pending_features`, `altered_relationship_matrix`, `altered_calibration_weights`, `altered_split_membership`, `reversed_cis`).

## 3. Resources & Limitations

- Total GPU-h: **`0.180 / 20.0 GPU-h`** (`15596993_0`: `00:05:15`, `15596993_1`: `00:05:23`, `15597095`: `00:00:11`).
- Peak RSS: **`4.19 / 32.0 GiB`**. Private: **`266 MiB / 8.0 GiB`**. Public: **`1.6 MiB / 10.0 MB`**. Zero downloads/installs.
- Complete tables: `CMJ_PBS2B1_RESULTS.json` and `CMJ_PBS2B1_COMPARISON_TABLE.csv`.
- Note on negative findings: at `fixed4`, ECEP (`H`) shows no reliable macro-F1 or NLL advantage over matched unconditional empirical transition matrix `G` (`+0.00042`) or shuffled-supervision `J` (`+0.00021`), and independent framewise updates increase flicker (`FP/1k = 95.1` vs S1C `mix_w0.5 = 52.3`). With `policy_fit` `bgcal`, `C_bgcal = 0.7043` leads (`H_bgcal = 0.6998`).
