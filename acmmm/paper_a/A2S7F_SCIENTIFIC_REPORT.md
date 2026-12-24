# A2-S7F Scientific Report — Calibration, Regularization, and Supervision Mechanisms

**Status:** `A2_S7F_COMPLETE_VERIFIED_STOP_AFTER_A2S7F`  
**Branch / Starting HEAD:** `codex/acmmm-audit` / `95af95b78e91dd192bc555bb3868bfe63f63d2ed`  
**Scope:** Existing qualified CoMM/Trifeatures cached ResNet-18 pooled features only (`10` generation seeds `42..9042`, `d32`, exact S7E strict-budget pools `B ∈ {256, 512, 1024, 2048, 4096, 8192}`). No new datasets, backbone extraction, sealed/reserve access, package installs, ICME execution, historical modification, or manuscript preparation.

## 1. Gate 0 — Corrective Fidelity Audit (`A2S7F_GATE0_AUDIT_RECEIPT.json`)

1. **Calibration correction:** Confirmed **`37 / 105`** historical S7E summary rows had `|mean calibration_slope| > 1e6` due to unrestricted Newton steps on clipped probabilities. Recomputed **360 / 360 saved `.npz` checkpoints** using standardized raw-logit float64 SciPy L-BFGS-B + Newton step check (all **`360/360 CONVERGED`**) and **24 `.pt` checkpoints**; primary metrics are **unchanged** (`max_npz_nll_diff = 1.11e-16`, `max_pt_nll_diff = 5.21e-9`).
2. **Real-data optimization finding:** Unlike the synthetic `120×6` control (`λ = 10`, `obj_gap = 4.48e-12`), at real-data boundary `λ = 1000` constant-LR `Adam(lr=5e-2)` did **not** converge even after 2,500 steps (`obj_gap = 49.8–181.6`, `W_frob_diff = 0.14–0.21`), because `lr` exceeded the Lipschitz stability region of the steep quadratic penalty.
3. **Strict prefix-only label isolation:** Injecting poisoned out-of-budget labels `pool_y[B:] = 1 - pool_y[B:]` produced bitwise-identical `prepare_strict_budget(B)` outputs across `B ∈ {256, 1024, 4096}` (`all_passed = True`).
4. **Exact crossover reconstruction:** `Δ(4096 → 8192) = delta(8192) - delta(4096)` where `delta(B) = NLL(BILIN_FULL_CVX) - NLL(MIF)` equals **`+0.05171725`** (matches reference `+0.051717`), `M=5` adjusted CI **`[+0.035945, +0.067490]`** (`stat_pos = True`).

## 2. Gate 1 — Regularization-Controlled CVX Experiment (`A2S7F_GATE1_REG_RECEIPT.json`)

Exact sum/mean objective equivalence (`λ_sum = n * λ_mean`) verified: `max_W_diff = 1.70e-10`, `max_b_diff = 9.41e-11`.

**Key discovery:** Historical `HIST_SUM_CVX` hit the upper boundary `λ = 1000` on **`60 / 60` (100%)** of seeds × budgets. Removing that grid truncation shifts the first observed supported budget (joint `U_lo, V_lo > 0.005`) for convex bilinear from **`B = 2,048` down to `B = 1,024`** (`EXT_SUM_CVX`, `MEAN_FULL_CVX`, and `MEAN_SEP_CVX_30` all reach **`B = 1,024`**!).

| Budget `B` | `PREV` | `HIST_SUM_CVX` (bnd) | `EXT_SUM_CVX` (bnd) | `MEAN_FULL_CVX` (bnd) | `MEAN_SEP_CVX_30` | `SUM_LIN_ADD` | `MEAN_LIN_ADD` |
|---:|---:|---|---|---|---|---:|---:|
| 256 | 0.3253 / 0.500 | 0.3586 / 0.605 (10/10) | 0.3270 / 0.584 (3/10) | **0.3232 / 0.582** (3/10) | 0.3233 / 0.578 | 0.3278 | 0.3260 |
| 512 | 0.3229 / 0.500 | 0.3475 / 0.663 (10/10) | 0.3193 / 0.621 (6/10) | 0.3192 / 0.620 (6/10) | **0.3175 / 0.609** | 0.3248 | 0.3241 |
| 1024 | 0.3218 / 0.500 | 0.3237 / 0.719 (10/10) | **0.3009 / 0.694** (0/10) | 0.3048 / 0.681 (0/10) | 0.3068 / 0.666 | 0.3233 | 0.3226 |
| 2048 | 0.3214 / 0.500 | 0.2856 / 0.786 (10/10) | **0.2763 / 0.766** (1/10) | 0.2842 / 0.751 (1/10) | 0.2880 / 0.748 | 0.3220 | 0.3217 |
| 4096 | 0.3214 / 0.500 | 0.2512 / 0.842 (10/10) | **0.2431 / 0.837** (0/10) | 0.2561 / 0.820 (0/10) | 0.2546 / 0.823 | 0.3221 | 0.3218 |
| 8192 | 0.3214 / 0.500 | 0.2282 / 0.872 (10/10) | **0.2223 / 0.870** (0/10) | 0.2307 / 0.863 (0/10) | 0.2307 / 0.863 | 0.3217 | 0.3215 |

**H4 confirmed:** On the expanded mean-loss grid, `MEAN_SEP_CVX_30` (`0.2307 / 0.863`) matches `MEAN_FULL_CVX` (`0.2307 / 0.863`) at `B=8192`, confirming that historical S7E's `SEP` vs `FULL` gap (`0.10–0.15` nats) was driven by grid truncation (`lam_int ≤ 100`).

## 3. Gate 2 — Strict-Budget Predictive Calibration (`A2S7F_GATE2_CALIB_RECEIPT.json`)

Calibrators fit strictly on source-disjoint inner-fold OOF logits inside the exact `B` labeled pairs (zero eval labels used). Positive controls passed: `T_hat = 3.06` (`T_true=3.0`), `T_hat = 1.02` (`T_true=1.0`), `α = 5.8e-10` (independent labels), `CONSTANT_PREDICTOR` caught, ranking invariance **`0.0`**.

| Budget `B` | Model | `T` | `α` | `ORIG` NLL | `TEMP` NLL | `SHRINK` NLL | `LOGISTIC` NLL | AUROC |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 512 | `HIST_SUM_CVX` | 1.67 | 0.13 | 0.3475 | 0.3310 | **0.3169** | 0.3248 | 0.663 |
| 1024 | `HIST_SUM_CVX` | 1.50 | 0.30 | 0.3237 | 0.3057 | 0.2987 | **0.2956** | 0.719 |
| 2048 | `HIST_SUM_CVX` | 1.43 | 0.42 | 0.2856 | 0.2756 | 0.2735 | **0.2702** | 0.786 |
| 4096 | `HIST_SUM_CVX` | 1.38 | 0.53 | 0.2512 | 0.2467 | 0.2446 | **0.2428** | 0.842 |
| 8192 | `HIST_SUM_CVX` | 1.28 | 0.65 | 0.2282 | 0.2252 | 0.2244 | **0.2231** | 0.872 |
| 1024 | `MEAN_FULL_CVX` | 1.06 | 0.72 | **0.3048** | 0.3059 | 0.3070 | 0.3077 | 0.681 |
| 8192 | `MEAN_FULL_CVX` | 1.06 | 0.93 | **0.2307** | 0.2321 | 0.2323 | 0.2328 | 0.863 |
| 4096 | `MIF`* | 1.14 | 0.47 | 0.2563 | **0.2517** | 0.2673 | 0.2632 | 0.816 |
| 8192 | `MIF`* | 1.28 | 0.59 | 0.1714 | **0.1648** | 0.1846 | 0.1775 | **0.939** |

*\*Note: Gate 2 averages the 3 init-seed raw logits for `MIF` (3-init logit ensemble), which is strictly stronger than S7E's mean single-init NLL (`0.2081 / 0.909` at `B=8192`).*

## 4. Gate 3 — Scientific Mechanism Evaluation (`A2S7F_SCIENTIFIC_RESULTS_RECEIPT.json`, `M_total = 64`)

- **H3 (`MEAN_FULL_CVX` vs `MIF` 3-init ensemble) survives strongly under BOTH `ORIG` and `SHRINK`:**
  - `δ(8192) ORIG`: **`+0.0593 [+0.0384, +0.0802]`** (`stat_pos = True`)
  - `δ(8192) SHRINK`: **`+0.0477 [+0.0208, +0.0746]`** (`stat_pos = True`)
  - `Δ(4096 → 8192) ORIG`: **`+0.0595 [+0.0248, +0.0942]`** (`stat_pos = True`)
  - `Δ(4096 → 8192) SHRINK`: **`+0.0575 [+0.0188, +0.0961]`** (`stat_pos = True`)
- **First observed supported budget (descriptive, joint `U_lo, V_lo > 0.005`):**
  - `EXT_SUM_CVX`, `MEAN_FULL_CVX`, `MEAN_FULL_CVX_SHRINK`, `MEAN_SEP_CVX_30`: **`B = 1,024`**
  - `HIST_SUM_CVX`: **`B = 2,048`**
  - `MIF`, `MIF_SHRINK`: **`B = 4,096`**

## 5. Verification, Resources, and Stop Boundary

- **Independent zero-production-import verification (`A2S7F_INDEPENDENT_VERIFICATION_RECEIPT.json`):** `A2S7F_INDEPENDENT_VERIFICATION_VERIFIED` — **6 / 6 checks passed** (`official_refs_pinned`, `historical_s7e_preserved`, `math_fd_grad_and_sum_mean_equiv`, `complete_metric_reconstruction`, `tamper_and_poison_rejections`, `resources_within_caps`).
- **Resources:** GPU **`0.146` / `8.0`** A6000 GPU-h (job `15509256`, `526.7s`); CPU **`~1.4` / `40.0`** core-h; storage **`<0.2 / 6.0`** GiB; transfer **`0` / `100`** MB; `0` installs.
- **Stop boundary:** **STOP after A2-S7F.** No new datasets, backbone extraction, sealed/reserve access, new algorithm development, ICME work, manuscript preparation, or A2-S8.
