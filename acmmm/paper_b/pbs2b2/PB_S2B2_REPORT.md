# PB-S2B2 Report — Event-Conditioned Predictive Memory (ECEP-v2)

- **Classification:** Retrospective full-cohort real-data evaluation (`WEAR sbj_1..17`, `4` rotations × `5` original seeds = `20` configs, all `7` delay regimes; zero `sbj_0`/sealed access, zero IMU backbone retraining, zero downloads/installs).
- **Freeze commit:** `4e8edd82225aeee7479523dd82a5de1a26a897e8` (protocol, worker, aggregator, zero-import verifier, and sbatch pushed before scoring).
- **Historical parity:** **`max_s2b1_macro_f1_diff = 0.00e+00`** across all `20/20` configs (`4` reused S2B1 `seed 42` checkpoints + `16` deterministically reconstructed S2B1 checkpoints for seeds `1027/3407/67/666`).
- **Parameter counts:** `f_src = 297,875`, `F_surv = 24,769`, `H_ecep = 25,693`, `J_shuf = 25,693` (all reused); **trainable memory parameters = `0`**.
- **Latency:** event signals (`sH`, `sJ`, `sF`, all `20` configs `pf+ev`) = **`10.93s` total** (~`0.55s`/config); `fixed4` `H`-input memory latency = **`0.0083s`/participant-sequence**.

## 1. Deployable Event Signals (All 19 Candidate Classes, Strictly Causal)

Predicted change probability `1 - s(t, d)` evaluated against `endpoint_change` (`y[t-d] != y[t]`) and `any_intervening_boundary`, participant-first averaged (`n=17`). Never uses true-current-class columns or future observations.

| Lag `d` | Signal | Prev (`end`/`int`) | `end` AUROC | `end` AUPRC | `end` Brier | `end` Cal Gap | `end` ECE | `int` AUROC | `int` AUPRC |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `sH` | 0.0107 / 0.0107 | 0.6126 | 0.0266 | 0.0146 | +0.0456 | 0.0457 | 0.6126 | 0.0266 |
| 1 | `sJ` | 0.0107 / 0.0107 | 0.5588 | 0.0160 | 0.0120 | +0.0344 | 0.0344 | 0.5588 | 0.0160 |
| 1 | **`sF`** | 0.0107 / 0.0107 | **0.6479** | **0.0298** | **0.0116** | **+0.0185** | **0.0186** | **0.6479** | **0.0298** |
| 2 | `sH` | 0.0213 / 0.0213 | 0.6459 | 0.0619 | 0.0247 | +0.0410 | 0.0410 | 0.6459 | 0.0619 |
| 2 | `sJ` | 0.0213 / 0.0213 | 0.5676 | 0.0313 | 0.0217 | +0.0255 | 0.0255 | 0.5676 | 0.0313 |
| 2 | **`sF`** | 0.0213 / 0.0213 | **0.6878** | **0.0720** | 0.0221 | **+0.0151** | **0.0157** | **0.6878** | **0.0720** |
| 4 | `sH` | 0.0423 / 0.0424 | 0.6915 | 0.1457 | 0.0419 | +0.0289 | 0.0311 | 0.6913 | 0.1456 |
| 4 | `sJ` | 0.0423 / 0.0424 | 0.5842 | 0.0626 | 0.0405 | +0.0080 | **0.0123** | 0.5839 | 0.0626 |
| 4 | **`sF`** | 0.0423 / 0.0424 | **0.7339** | **0.1707** | **0.0399** | **+0.0054** | 0.0156 | **0.7337** | **0.1707** |
| 8 | `sH` | 0.0828 / 0.0835 | 0.7268 | 0.2834 | 0.0699 | **+0.0017** | **0.0273** | 0.7256 | 0.2835 |
| 8 | `sJ` | 0.0828 / 0.0835 | 0.6048 | 0.1263 | 0.0758 | -0.0248 | 0.0272 | 0.6034 | 0.1269 |
| 8 | **`sF`** | 0.0828 / 0.0835 | **0.7675** | **0.3170** | **0.0686** | -0.0176 | 0.0335 | **0.7669** | **0.3174** |

## 2. Primary `fixed4` Results — `H`-Input (`policy_fit` IID Selection, `10,000` Paired Bootstrap)

### Feasibility for `sel_early_constrained` (out of 20 `(rot, seed)` configs, no relaxation)
- `H`-input: `A=20/20`, **`B=3/20`**, `C=19/20`, `D=20/20`, `E=20/20`, `F=20/20`, `G=20/20`, `H=20/20`, `I=20/20`.
- `F`-input: `A=20/20`, **`B=3/20`**, `C=20/20`, `D=20/20`, `E=19/20`, `F=20/20`, `G=20/20`, `H=20/20`, `I=20/20`.

### `sel_f1` Operating Point (`n=17`)
| Method | F1(19) | NLL | Seg50 | Edit | Stable Acc | FP/1k | BG→FG `0–3` (`pre`) | FG→BG `0–3` (`pre`) | Mean Early |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A` (fixed EMA) | 0.7155 | 0.9358 | **0.2241** | **0.1980** | 0.7811 | 35.18 | 0.303 (0.373) | 0.128 (0.110) | 0.216 |
| `B` (conf EMA) | 0.7121 | **0.9284** | 0.1294 | 0.1202 | 0.7763 | 56.22 | **0.331** (0.370) | 0.159 (0.111) | 0.245 |
| `C` (IMU EMA) | 0.7153 | 0.9354 | 0.2063 | 0.1840 | 0.7799 | 36.38 | 0.317 (0.371) | 0.139 (0.109) | 0.228 |
| `D` (`sF` EMA) | 0.7158 | 0.9346 | 0.2136 | 0.1867 | 0.7809 | 36.60 | 0.313 (0.375) | 0.134 (0.110) | 0.224 |
| `E` (`sH` EMA) | 0.7153 | 0.9349 | 0.2034 | 0.1790 | 0.7800 | 38.34 | 0.314 (0.374) | 0.136 (0.110) | 0.225 |
| `F` (bounded `1`) | 0.7160 | 0.9351 | 0.2163 | 0.1909 | 0.7811 | 34.89 | 0.303 (0.372) | 0.129 (0.109) | 0.216 |
| **`G` (bounded `sF`)** | **0.7181** | 0.9309 | 0.2188 | 0.1919 | **0.7811** | **34.51** | 0.321 (0.370) | 0.189 (0.112) | 0.255 |
| `H` (bounded `sH`) | 0.7175 | 0.9335 | 0.2063 | 0.1810 | 0.7799 | 37.42 | 0.317 (0.370) | **0.195** (0.114) | **0.256** |
| `I` (bounded `sJ`) | 0.7163 | 0.9335 | 0.2038 | 0.1776 | 0.7811 | 39.27 | 0.312 (0.374) | 0.132 (0.109) | 0.222 |

### `sel_seg50` Operating Point (`n=17`)
| Method | F1(19) | NLL | Seg50 | Edit | Stable Acc | FP/1k | BG→FG `0–3` (`pre`) | FG→BG `0–3` (`pre`) | Mean Early |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A` (fixed EMA)** | 0.6945 | 0.8951 | **0.4362** | **0.4305** | 0.7854 | **15.92** | 0.129 (0.200) | 0.184 (0.173) | 0.157 |
| `D` (`sF` EMA) | 0.6992 | 0.8805 | 0.3912 | 0.3842 | 0.7904 | 17.90 | 0.161 (0.203) | 0.196 (0.176) | 0.178 |
| `E` (`sH` EMA) | 0.7037 | 0.8768 | 0.3612 | 0.3490 | 0.7922 | 19.90 | 0.187 (0.221) | 0.187 (0.163) | 0.187 |
| `F` (bounded `1`) | 0.7060 | 0.8718 | 0.3331 | 0.3257 | 0.7953 | 21.13 | 0.169 (0.226) | 0.176 (0.163) | 0.172 |
| `G` (bounded `sF`) | **0.7105** | 0.8640 | 0.3310 | 0.3199 | **0.7971** | 20.82 | **0.190** (0.227) | 0.192 (0.158) | 0.191 |
| `H` (bounded `sH`) | 0.7068 | **0.8638** | 0.3258 | 0.3181 | 0.7957 | 21.03 | 0.180 (0.216) | **0.207** (0.171) | **0.193** |
| `I` (bounded `sJ`) | 0.7061 | 0.8710 | 0.3342 | 0.3257 | 0.7954 | 21.11 | 0.170 (0.225) | 0.177 (0.163) | 0.174 |

### `sel_early_constrained` Operating Point (No Constraint Relaxation)
| Method | `n_p` | F1(19) | NLL | Seg50 | FP/1k | BG→FG `0–3` (`pre`) | FG→BG `0–3` (`pre`) | Mean Early |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A` | 17 | 0.7155 | 0.9358 | 0.2241 | 35.18 | 0.303 (0.373) | 0.128 (0.110) | 0.216 |
| `B` (`3/20` feas) | 8 | 0.7586 | 0.8507 | 0.1235 | 56.59 | 0.400 (0.439) | 0.149 (0.121) | 0.275 |
| `C` (`19/20` feas) | 17 | 0.7127 | 0.9461 | **0.2338** | **34.30** | 0.314 (0.383) | 0.133 (0.106) | 0.224 |
| `D` | 17 | 0.7157 | 0.9338 | 0.2073 | 37.87 | 0.315 (0.375) | 0.137 (0.110) | 0.226 |
| `E` | 17 | 0.7140 | 0.9407 | 0.2210 | 37.07 | 0.311 (0.374) | 0.133 (0.108) | 0.222 |
| `F` | 17 | 0.7160 | 0.9355 | 0.2209 | 34.53 | 0.303 (0.371) | 0.128 (0.109) | 0.215 |
| **`G`** | 17 | **0.7175** | **0.9312** | 0.2064 | 37.28 | **0.330** (0.372) | **0.203** (0.113) | **0.266** |
| `H` | 17 | 0.7167 | 0.9345 | 0.2181 | 37.01 | 0.315 (0.369) | 0.185 (0.114) | 0.250 |
| `I` | 17 | 0.7162 | 0.9338 | 0.2076 | 38.21 | 0.309 (0.375) | 0.130 (0.110) | 0.220 |

### Diagnostic Oracle `J` & Fixed `A` Grid (`H`-input `fixed4`, `b=0`, **diagnostic only**)
- `raw_in` / `A_g1.0_b0`: `F1=0.6622`, `Seg50=0.0484`, `FP1k=95.05`, `MeanE=0.382`
- `A_g0.1_b0`: `F1=0.6491`, `Seg50=0.3828`, `FP1k=16.19`, `MeanE=0.191`
- `A_g0.25_b0`: `F1=0.6706`, `Seg50=0.2154`, `FP1k=29.36`, `MeanE=0.255`
- `J_oracle_L8_lam0.0_b0`: `F1=0.6716`, `Seg50=0.2833`, `FP1k=20.40`, `MeanE=0.324`
- `J_oracle_L8_lam0.3_b0`: `F1=0.6750`, `Seg50=0.1888`, `FP1k=32.09`, `MeanE=0.339`

## 3. Primary Paired Contrasts (`H`-Input, `fixed4`, `10,000` Draws, `W/T/L`)

| Contrast (`sel_f1`) | `macro_f1_19` | `seg_f1_50_nobg` | `false_changes_per_1k_stable` | `mean_early03_acc` |
|---|---|---|---|---|
| `H - F` | `+0.0015 [+0.0000, +0.0030]` (`11/0/6`) | `-0.0100 [-0.0211, +0.0003]` (`7/0/10`) | `+2.53 [-1.01, +7.53]` (`10/0/7`) | **`+0.0402 [+0.0266, +0.0539]`** (`16/0/1`) |
| `H - G` | `-0.0006 [-0.0015, +0.0007]` (`3/0/14`) | `-0.0125 [-0.0210, -0.0037]` (`4/0/13`) | `+2.92 [+0.54, +5.89]` (`14/0/3`) | `+0.0009 [-0.0050, +0.0066]` (`10/0/7`) |
| `H - I` | `+0.0012 [-0.0002, +0.0026]` (`12/0/5`) | `+0.0025 [-0.0112, +0.0154]` (`9/0/8`) | `-1.85 [-5.27, +1.87]` (`5/0/12`) | **`+0.0341 [+0.0219, +0.0468]`** (`16/1/0`) |
| `H - A` | `+0.0021 [+0.0003, +0.0037]` (`12/0/5`) | `-0.0178 [-0.0337, -0.0032]` (`6/0/11`) | `+2.24 [-2.03, +8.40]` (`6/0/11`) | **`+0.0405 [+0.0258, +0.0552]`** (`15/1/1`) |
| `E - A` | `-0.0002 [-0.0011, +0.0008]` (`8/0/9`) | `-0.0207 [-0.0262, -0.0149]` (`1/0/16`) | `+3.15 [+1.93, +4.66]` (`16/0/1`) | `+0.0093 [+0.0062, +0.0122]` (`15/0/2`) |
| `E - B` | `+0.0031 [+0.0004, +0.0055]` (`15/0/2`) | `+0.0740 [+0.0612, +0.0863]` (`17/0/0`) | `-17.88 [-22.90, -14.28]` (`0/0/17`) | `-0.0204 [-0.0273, -0.0135]` (`2/0/15`) |
| `E - C` | `-0.0000 [-0.0009, +0.0010]` (`10/0/7`) | `-0.0029 [-0.0093, +0.0037]` (`8/0/9`) | `+1.96 [+0.93, +2.99]` (`15/0/2`) | `-0.0034 [-0.0061, -0.0003]` (`3/0/14`) |
| `E - D` | `-0.0006 [-0.0011, +0.0000]` (`5/0/12`) | `-0.0102 [-0.0128, -0.0075]` (`1/0/16`) | `+1.74 [+1.27, +2.19]` (`16/0/1`) | `+0.0011 [-0.0003, +0.0025]` (`11/0/6`) |
| `H - E` | `+0.0023 [+0.0006, +0.0040]` (`11/0/6`) | `+0.0029 [-0.0099, +0.0147]` (`10/0/7`) | `-0.91 [-4.64, +3.95]` (`5/0/12`) | **`+0.0312 [+0.0188, +0.0441]`** (`16/0/1`) |

Under **`sel_early_constrained`**: `H - F` `mean_early03_acc = +0.0347 [+0.0245, +0.0451]` (`17/0/0`), `H - I = +0.0303 [+0.0209, +0.0399]` (`16/0/1`), `H - A = +0.0346 [+0.0237, +0.0455]` (`15/0/2`), `H - E = +0.0282 [+0.0184, +0.0382]` (`15/0/2`), **`H - G = -0.0161 [-0.0204, -0.0122]` (`0/0/17`)**.

**Secondary `F`-input `fixed4` (`sel_f1`):** mirrors the same ordering (`G=0.7195 / Early=0.255`, `H=0.7190 / Early=0.250`, `I=0.7170 / Early=0.218`, `F=0.7167 / Early=0.207`, `E=0.7165 / Early=0.214`, `A=0.7160 / Early=0.208`).

**Historical S2B1-R references (`fixed4`):** `F_emasel_f1 = 0.7160 / Seg50=0.2311 / FP1k=34.12`, `F_emasel_seg50 = 0.6966 / Seg50=0.4454 / FP1k=15.86`, `H_emasel_f1 = 0.7155 / Seg50=0.2241 / FP1k=35.18`, `H_emasel_seg50 = 0.6945 / Seg50=0.4362 / FP1k=15.92`.

**Responsiveness-inclusive Pareto frontier (`fixed4`, `H`-input, 21 points):** led by `G__sel_f1` (`0.7181 / 0.2188 / 34.51 / 0.255`), `H__sel_f1` (`0.7175 / 0.2063 / 37.42 / 0.256`), `G__sel_early_constrained` (`0.7175 / 0.2064 / 37.28 / 0.266`), and `A__sel_seg50` (`0.6945 / 0.4362 / 15.92 / 0.157`). Full tables and all 7 regimes: `CMJ_PBS2B2_RESULTS.json` and `CMJ_PBS2B2_COMPARISON_TABLE.csv`.

## 4. Verification & Resources

- **Zero-production-import verifier (`CMJ_PBS2B2_VERIFY_RECEIPT.json`, `all_passed: true`):** `510` replay bundles verified (`seed 42`, all `4` rotations, `fixed0`/`fixed4`/`iid_uniform_0_8`, all arms `A..J`); `max_s2b1_macro_f1_diff = 0.0`, `future_leak_diff = 0.0`, `rel_matrix_diff = 0.0` (CPU-vs-CUDA `3.982e-5 <= 1e-4`), `max_mem_weight_err = 8.882e-16`, `max_mem_replay_err = 0.0`, `policy_fit_sel_verified = true`. Clean bundle passed; **`7/7` real artifact-copy mutations rejected** (`future_leakage`, `altered_relationship_matrix`, `altered_memory_weights`, `altered_predictions`, `altered_labels`, `altered_selection`, `altered_or_reversed_cis`).
- **Resources (`CMJ_PBS2B2_RESOURCE_ACCOUNTING.json`, all within caps):** GPU **`0.3744 / 8.0 GPU-h`** (`15599092_0`: `00:11:36`, `15599092_1`: `00:10:52`), CPU **`0.3639 / 40.0 core-h`**, peak RSS **`5.723 / 32.0 GiB`**, private **`253 MiB / 5.0 GiB`**, public **`5.7 MiB / 10.0 MB`**, zero downloads/installs/backbone retraining.

## 5. Limitations & Bottom Line

- Deployable ECEP-weighted bounded memory (`H`) **substantially improves transition responsiveness** (`mean_early03_acc +0.031 to +0.041`) over fixed EMA (`A`), fixed bounded memory (`F`), shuffled ECEP (`I`), and ECEP-adaptive EMA (`E`) while preserving macro-F1 (`0.7175` vs `0.7155–0.7163`).
- However, the simpler **survival-weighted bounded memory `G` (`sF`)** matches or outperforms `H` across deployable AUROC/AUPRC (`0.7339` vs `0.6915` at lag 4), `sel_f1` macro-F1 (`0.7181` vs `0.7175`), `sel_early_constrained` responsiveness (`H−G = -0.0161 [-0.0204, -0.0122]`, `0/0/17`), and `F`-input results.
- Bounded memory (`L <= 8`) cannot match long-horizon fixed EMA (`A`, `gamma=0.1`) on `Seg50` (`0.33–0.34` vs `0.4362`), which the oracle `J` diagnostic (`Seg50=0.2833` at `L=8`) confirms is a horizon effect rather than a signal defect.
