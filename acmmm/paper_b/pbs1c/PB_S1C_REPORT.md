# PB-S1C Report — Activity Status vs Semantic Identity under Delay

- **Classification:** Retrospective development audit, descriptive only (`WEAR sbj_1..17`, zero `sbj_0`/sealed access, zero training).
- **Freeze commit:** `55027a5fe5cbef967248dc2a43aa1b008c2bbb4a` (fix commit: `58a6543`).
- **Reused checkpoints:** `60` S1A `A/C/D` + `20` historical `pbasy/checkpoints/method1_*.pt` (`IMU-only`).
- **Transition counts:** `BG_to_FG = 544`, `FG_to_BG = 546`, `FG_to_FG = 3` (descriptive only).

## 1. Factorization Parity & S1B Reproduction

- `max_factorization_reconstruction_err = 7.772e-16` (`float64`), `max_factorization_norm_err = 8.882e-16`.
- Exact bit-for-bit `fixed4` reproduction vs PB-S1B (`CMJ_PBS1C_VERIFY_RECEIPT.json`):
  - `IMU = 0.0`, `A_MM = 0.0`, `C_MM = 0.0`, `D_MM = 0.0`, `A_mix05 = 0.0`.

## 2. Primary `fixed4` Results (2s delay; `10,000` paired participant bootstrap, `n=17`)

| Variant | Macro-F1 (19) | NLL | Bin AUROC | Cond18 All Acc | Cond18 Onset Acc | Cond18 Stable Acc | Seg F1@50 (no-bg) | Edit (no-bg) | FP / 1k stable | BG→FG `early03` | FG→BG `early03` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `IMU/IMU` | 0.5765 | 1.7419 | 0.8353 | 0.7268 | 0.4871 | 0.7414 | 0.0973 | 0.1266 | 58.5 | 0.246 | 0.593 |
| `A_MM/MM` | 0.6679 | 1.3427 | 0.8930 | 0.8092 | 0.3756 | 0.8364 | 0.1036 | 0.1314 | 62.2 | 0.083 | 0.339 |
| `A_IMU/MM` | 0.6128 | 1.2864 | 0.8353 | 0.8092 | 0.3756 | 0.8364 | 0.0733 | 0.1058 | 67.4 | 0.182 | 0.590 |
| `A_MM/IMU` | 0.5869 | 1.7982 | 0.8930 | 0.7268 | 0.4871 | 0.7414 | 0.0788 | 0.1070 | 67.4 | 0.082 | 0.345 |
| `A_mix_w0.5` | **0.6818** | 0.9669 | 0.9003 | 0.8200 | **0.4907** | 0.8404 | 0.1377 | 0.1655 | 52.3 | 0.110 | 0.463 |
| `A_fac_wq0.5_wr0.5` | 0.6548 | **0.9357** | 0.9003 | **0.8307** | 0.4857 | **0.8519** | 0.1284 | 0.1675 | 52.6 | 0.096 | 0.527 |
| `A_fac_wq0.5_wr1.0` | 0.6720 | 0.9721 | 0.9003 | 0.8092 | 0.3756 | 0.8364 | 0.1115 | 0.1461 | 56.3 | 0.096 | 0.455 |
| `A_fac_wq1.0_wr0.5` | 0.6754 | 1.3063 | 0.8930 | 0.8307 | 0.4857 | 0.8519 | 0.1181 | 0.1445 | 59.6 | 0.085 | 0.349 |
| `A_bgoff_-2.0` | **0.6963** | 1.2214 | 0.8930 | 0.8092 | 0.3756 | 0.8364 | 0.1107 | 0.1212 | 63.8 | 0.134 | 0.244 |
| `A_bgoff_-1.0` | 0.6843 | 1.2648 | 0.8930 | 0.8092 | 0.3756 | 0.8364 | 0.1074 | 0.1271 | 62.7 | 0.105 | 0.288 |
| `A_bgoff_+2.0` | 0.6205 | 1.6019 | 0.8930 | 0.8092 | 0.3756 | 0.8364 | 0.0859 | 0.1340 | 62.6 | 0.048 | 0.452 |
| `A_ema_g0.5` | 0.6686 | 1.2015 | 0.8893 | 0.8155 | 0.3698 | 0.8434 | **0.1676** | **0.2006** | **39.8** | 0.069 | 0.302 |
| `C_MM/MM` | 0.6596 | 1.2165 | 0.8919 | 0.8117 | 0.4529 | 0.8337 | 0.1110 | 0.1444 | 56.4 | 0.121 | 0.480 |
| `C_IMU/MM` | 0.6185 | 1.2929 | 0.8353 | 0.8117 | 0.4529 | 0.8337 | 0.0892 | 0.1188 | 62.9 | 0.212 | 0.591 |
| `C_mix_w0.5` | 0.6611 | 1.0340 | 0.8901 | 0.8113 | 0.5040 | 0.8302 | 0.1413 | 0.1706 | 48.1 | 0.158 | 0.554 |
| `D_MM/MM` | 0.6389 | 1.2630 | 0.8780 | 0.7987 | 0.4651 | 0.8193 | 0.0927 | 0.1244 | 64.8 | 0.184 | 0.558 |
| `D_IMU/MM` | 0.6125 | 1.3349 | 0.8353 | 0.7987 | 0.4651 | 0.8193 | 0.0809 | 0.1108 | 65.7 | 0.224 | 0.593 |
| `D_mix_w0.5` | 0.6443 | 1.0956 | 0.8815 | 0.7988 | 0.5026 | 0.8172 | 0.1204 | 0.1517 | 53.1 | 0.200 | 0.599 |

### Primary `fixed4` `A` Contrasts (`macro_f1_19`, `10,000` paired bootstrap draws, `W/T/L`)
- `A_IMU/MM - A_MM/MM = -0.055084` (`[-0.0910, -0.0242]`, `5/0/12`)
- `A_IMU/MM - IMU/IMU = +0.036256` (`[+0.0108, +0.0638]`, `13/0/4`)
- `A_IMU/MM - A_MM/IMU = +0.025858` (`[-0.0075, +0.0577]`, `11/0/6`)
- `A_IMU/MM - A_mix_w0.5 = -0.069038` (`[-0.0952, -0.0460]`, `1/0/16`)

### Cross-Regime Summary (`A` arm, `macro_f1_19`)
| Regime | `MM/MM` | `IMU/MM` | `MM/IMU` | `mix_w0.5` | `Δ(IMU/MM − MM/MM)` [95% CI] |
|---|---:|---:|---:|---:|---|
| `fixed0` | 0.6994 | 0.6243 | 0.6083 | **0.7039** | `-0.07508` `[-0.1099, -0.0462]` |
| `fixed1` | 0.6967 | 0.6241 | 0.6058 | **0.7008** | `-0.07260` `[-0.1073, -0.0435]` |
| `fixed2` | 0.6881 | 0.6212 | 0.6000 | **0.6945** | `-0.06686` `[-0.1025, -0.0368]` |
| `fixed4` | 0.6679 | 0.6128 | 0.5869 | **0.6818** | `-0.05508` `[-0.0910, -0.0242]` |
| `fixed8` | 0.6532 | 0.6070 | 0.5746 | **0.6725** | `-0.04614` `[-0.0799, -0.0169]` |
| `iid_uniform_0_8` | 0.6419 | 0.6042 | 0.5756 | **0.6599** | `-0.03767` `[-0.0668, -0.0133]` |
| `correlated_0_8` | 0.6548 | 0.6074 | 0.5831 | **0.6720** | `-0.04744` `[-0.0778, -0.0214]` |

## 3. Independent Verification (`CMJ_PBS1C_VERIFY_RECEIPT.json`)

- **Zero production imports (`true`)**, **`all_passed: true`**.
- **204/204** real WEAR sequences replayed (`seed 42`, `4` rotations, `fixed0/fixed4/iid_uniform_0_8`, `A/C/D/IMU`).
- **Common validator `validate_bundle()`:** passed on clean bundle; **rejected `7/7` real mutated copies** (`altered_logits`, `altered_timestamps`, `altered_foreground_labels`, `altered_mixture_weights`, `altered_checkpoint_params`, `altered_split_membership`, `reversed_cis`).

## 4. Resources & Limitations

- Total GPU-h (incl. failed `15596120`): **`0.860 / 5.0 GPU-h`** (`completed only 15596311`: `0.434 GPU-h`, `00:26:04`).
- Peak RSS: **`4.00 / 32.0 GiB`**. Private: **`576 KiB / 3.0 GiB`**. Public: **`5.9 MiB / 10.0 MB`**. Zero downloads/installs.
- Complete tables: `CMJ_PBS1C_RESULTS.json` and `CMJ_PBS1C_COMPARISON_TABLE.csv`.
- Limitations: retrospective development cohort (`n=17`); `FG→FG` has only `3` transitions; no tuning/selection claims from background-logit offset or mixture sweeps. Failed job `15596120` preserved in accounting.
