# PB-S2D0 Report — Temporal Evidence Valuation Feasibility

- **Classification:** Retrospective full-cohort feasibility audit (`WEAR sbj_1..17`, `4` rotations × `5` seeds = `20` configs, all `7` delay regimes; zero `sbj_0`/sealed access, zero IMU backbone retraining, zero downloads/installs).
- **Freeze commit:** `e5bc279cbacdf91bd7b34d8076ea8dc521c43c7b` (typo fix `69f718a`: `out_alpha -> out_al`; failed run `15602756` preserved in accounting).
- **Cross-fitting note:** `backbone_train` utility targets used 3-fold participant cross-fitted source fusion logits (`~2/3` of `backbone_train` per fold vs full `f_src` at `policy_fit`/eval) to avoid in-sample utility bias. This distributional gap likely contributes to the conservative `alpha` choices of `A..H` relative to full-train `S2B1_F_surv`.

## 1. Utility Decomposition (Evaluation Participants, `d = 1, 2, 4, 8`)

`R²(sF, Delta(1))`: lag 1 = **`0.0085`**, lag 2 = **`0.0025`**, lag 4 = **`0.0023`**, lag 8 = **`0.0068`** — survival alone explains `<1%` of pointwise evidence utility variance!

| Lag `d` | Stratum | `mean Delta(1)` | `std` | `IQR` | `mean opt gain` | `n+ / n−` |
|---:|---|---:|---:|---:|---:|---:|
| 4 | `all` | +0.2739 | 0.936 | 0.578 | +0.4482 | 18,510 / 7,331 |
| 4 | `true_same` | +0.3057 | 0.908 | 0.572 | +0.4571 | 18,075 / 6,681 |
| 4 | `true_diff` | **-0.4407** | 1.211 | 1.401 | +0.2539 | 435 / 650 |
| 4 | `sF < 0.5` | -0.1076 | 0.965 | 0.732 | +0.2713 | 129 / 106 |
| 4 | `sF in [0.5, 0.8)` | +0.1202 | 1.043 | 0.807 | +0.4258 | 444 / 246 |
| 4 | `sF in [0.8, 0.95)` | +0.3555 | 1.061 | 0.817 | +0.5686 | 3,732 / 1,472 |
| 4 | **`sF >= 0.95`** | **+0.2580** | **0.882** | **0.510** | **+0.4151** | **14,205 / 5,506** |
| 4 | `stable` | +0.3115 | 0.903 | 0.567 | +0.4580 | 16,029 / 5,868 |
| 4 | `BG_to_FG (0–3)` | **-0.7167** | 1.406 | 1.863 | +0.2611 | 175 / 365 |
| 4 | `FG_to_BG (0–3)` | -0.1652 | 0.856 | 0.909 | +0.2470 | 260 / 283 |

## 2. Arrival Audit (Per-Participant Mean Across Regimes)

| Regime | Unique Arr. | Discarded (`%`) | Out-of-Order | Mean Reuse (max) | Bnd. Cross | Disc. Alone Gain | Disc. Cond. `0.5` / `1.0` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fixed0` | 6,084 | 0 (`0.0%`) | 0 | 1.00 (1) | 0.000 | — | — |
| `fixed4` | 6,080 | 0 (`0.0%`) | 0 | 1.00 (1) | 0.042 | — | — |
| `fixed8` | 6,076 | 0 (`0.0%`) | 0 | 1.00 (1) | 0.084 | — | — |
| `iid_uniform_0_8` | 6,080 | **3,746 (`61.6%`)** | 3,067 | 2.61 (9) | 0.027 | **+0.2949** | **-0.0245 / -0.1679** |
| `correlated_0_8` | 6,080 | **1,449 (`23.9%`)** | 1,062 | 1.31 (9) | 0.038 | **+0.2804** | **-0.0231 / -0.1650** |

Discarded arrivals are valuable *alone* (`+0.28` to `+0.29` NLL gain), but slightly **harmful** when added naively on top of the newest arrival (`-0.023` to `-0.168`).

## 3. Learnability & Primary `fixed4` Results (Unsmoothed Raw, `n=17`)

| Arm | F1(19) | NLL | `ΔNLL` vs IMU | Seg50 | FP/1k | BG→FG | FG→BG | MeanE | Util AUROC / AUPRC | `mean α` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A` (age) | 0.6134 | 1.0296 | +0.1660 | 0.0956 | 59.7 | 0.222 | 0.590 | 0.406 | 0.500 / 0.717 | 0.27 |
| `B` (age + `sF`) | 0.6129 | 1.0319 | +0.1637 | 0.0913 | 62.0 | 0.230 | 0.593 | 0.412 | 0.503 / 0.713 | 0.29 |
| `C` (conf/ent) | 0.6155 | 1.0602 | +0.1354 | 0.0928 | 62.6 | 0.217 | 0.584 | 0.400 | 0.663 / 0.823 | 0.29 |
| `D` (JS div) | 0.6076 | 1.0408 | +0.1548 | 0.0761 | 69.6 | 0.232 | 0.600 | 0.416 | 0.490 / 0.722 | 0.52 |
| `E` (union B/C/D) | 0.6129 | 1.0552 | +0.1404 | 0.0833 | 66.1 | 0.224 | 0.588 | 0.406 | 0.663 / 0.822 | 0.55 |
| **`F` (full util)** | 0.6170 | **1.0343** | +0.1613 | 0.0841 | 67.2 | 0.228 | 0.571 | 0.400 | 0.634 / 0.807 | 0.49 |
| `G` (shuffled `F`) | 0.6075 | 1.0531 | +0.1425 | 0.0896 | 63.2 | 0.222 | 0.592 | 0.407 | 0.529 / 0.732 | 0.25 |
| `H` (NLL gate) | **0.6192** | 1.0536 | +0.1420 | 0.0903 | 65.2 | 0.228 | 0.570 | 0.399 | **0.715 / 0.850** | 0.49 |
| `I` (oracle diag) | 0.7291 | 0.7180 | +0.4776 | 0.1058 | 69.2 | 0.294 | 0.691 | 0.492 | 1.000 / 1.000 | 0.71 |
| `S2B1_A_imu` | 0.5765 | 1.1956 | +0.0000 | 0.0973 | 58.5 | 0.246 | 0.593 | 0.420 | — | — |
| `S2B1_C_mix` | 0.6561 | 0.8981 | +0.2975 | 0.0627 | 81.8 | 0.090 | 0.350 | 0.220 | — | — |
| `S2B1_E_age` | 0.6579 | 0.8900 | +0.3056 | 0.0498 | 91.0 | 0.176 | 0.547 | 0.362 | — | — |
| **`S2B1_F_surv`** | **0.6609** | **0.8874** | **+0.3082** | 0.0451 | 96.0 | 0.180 | 0.553 | 0.366 | — | — |
| **`S2B1_H_ecep`** | **0.6622** | **0.8807** | **+0.3149** | 0.0484 | 95.1 | 0.205 | 0.560 | 0.382 | — | — |

**Primary paired contrasts (`fixed4` raw, `10,000` draws, `W/T/L`):**
- `F - B`: `F1 = +0.0041 [-0.0009, +0.0079]` (`14/0/3`), `NLL = +0.0025 [-0.0146, +0.0208]` (`7/0/10`)
- `F - E`: `F1 = +0.0041 [+0.0013, +0.0067]` (`14/0/3`), `NLL = -0.0208 [-0.0379, -0.0071]` (`6/0/11`)
- `F - G`: `F1 = +0.0095 [+0.0068, +0.0122]` (`16/0/1`), `NLL = -0.0188 [-0.0330, -0.0040]` (`3/0/14`)
- `F - H`: `F1 = -0.0022 [-0.0064, +0.0011]` (`9/0/8`), `NLL = -0.0192 [-0.0351, -0.0061]` (`4/0/13`)
- **`F - S2B1_F_surv`**: **`F1 = -0.0439 [-0.0679, -0.0209]` (`3/0/14`), `NLL = +0.1469 [+0.0673, +0.2507]` (`15/0/2`)**.

**Secondary EMA (`fixed4`, matched `policy_fit` IID budget):** `S2B1_F_surv = 0.7160 / S50=0.2311 / FP1k=34.1 / E=0.208` leads, well above `E = 0.6601`, `C = 0.6591`, `F = 0.6585`, `H = 0.6578`, `A/B = 0.6559`, `G = 0.6521`.

## 4. Verification, Resources & Scientific Bottom Line

- **Zero-production-import verifier (`CMJ_PBS2D0_VERIFY_RECEIPT.json`):** `all_passed: true`, `syn_ok: true` (`deriv_fd_err = 5.77e-09`, `tie_break_idx = 0`), `max_f1_err = 0.0`, `max_nll_err = 2.82e-09`, `max_boot_err = 0.0`, **`7/7` genuine artifact-copy mutations rejected**.
- **Resources (`CMJ_PBS2D0_RESOURCE_ACCOUNTING.json`, incl. failed `15602756`):** GPU **`0.2869 / 12.0 GPU-h`**, CPU **`0.2299 / 60.0 core-h`**, peak RSS **`4.843 / 32.0 GiB`**, private **`184 MiB / 8.0 GiB`**, public **`1.1 MiB / 10.0 MB`**.
- **Bottom line:** (1) Pointwise delayed visual evidence utility has **huge residual variation beyond survival** (`R²(sF, Δ(1)) < 0.01`, oracle `dNLL = +0.4776`, `F1 = 0.7291`). (2) **Learnability is genuine** (`F` beats shuffled `G` by `+0.0095`, `16/0/1`, and recognition-NLL gate `H` achieves utility `AUROC = 0.715 / AUPRC = 0.850`). (3) **However, discrete argmax MSE utility regression with 3-fold OOF cross-fitting performs much worse than the original full-train `S2B1_F_surv` (`-0.0439 F1`, `+0.1469 NLL`)**, because hard/conservative `α = 0` choices drop useful visual evidence. (4) Out-of-order discarded arrivals are informative alone (`+0.28–0.29`) but slightly negative conditionally on the newest arrival (`-0.023` to `-0.168`). **STOP after PB-S2D0. Do not implement S2D1 or evidence memory.**
