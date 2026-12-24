# A2-S7E Scientific Report — Strict-Budget Interaction Learning and Mechanism Study

**Status:** `A2_S7E_COMPLETE_VERIFIED_STOP_AFTER_A2S7E`  
**Branch / Starting HEAD:** `codex/acmmm-audit` / `31eeb46267506e8f5fc0a1f09d59c467816b6fd2`  
**Frozen Config:** `A2S7E_FROZEN_EXPERIMENT_CONFIG.json` SHA-256 `544bcccb06d7b8c4a3b6fda706c78907cf5d93d32b386fbe01a33cd941ecd4e6`  
**Scope:** Existing qualified CoMM/Trifeatures cached ResNet-18 pooled features only (`10` generation seeds `42..9042`, `d32` primary, strict total-label budgets `B ∈ {256, 512, 1024, 2048, 4096, 8192}`). Zero supplementary validation labels (`unique_pairs_union == B` on all 60/60 pools). No new datasets, backbone extraction, sealed/reserve access, package installs, ICME execution, historical modification, or manuscript preparation.

## 1. Gate 0 Corrective Fidelity Audit

Receipt: `A2S7E_GATE0_AUDIT_RECEIPT.json`.
1. **Corrected S7D-R `RES` diagnostic:** Confirmed `739` (`seed 42`) and `731` (`seed 1042`) overlapping images between outer train and inner fold-0 val in S7D-R. Under strictly source-disjoint, coordinate-consistent fold-0 PCA (`zero`, `rand_1e-2`, `rand_5e-2`), all three initializations stop at epoch `3–4` with substantial residual movement (`L2 = 1.56–2.10`) and **near-equal (not exact)** metrics (`seed 42` NLL `0.3277/0.3284/0.3290`, AUROC `0.5131/0.5134/0.5157`; `seed 1042` NLL `0.3303/0.3304/0.3311`, AUROC `0.4962/0.4965/0.4965`).
2. **Nested PCA attribute-probe CV audit:** Fitting PCA strictly inside each source-combo-disjoint fold yields `probe_max_tex_diff = 0.0` and `probe_max_col_diff = 0.0`.
3. **Independent PyTorch HP selection & training replay** (zero `a2s7d_*` imports): `hp_match = True`, `epoch_match = True`, `val_nll_abs_diff = 0.0`.
4. **Explicit 3-way historical classification (`U_lo, V_lo, L_D1_lo > 0.005`):** **`3 / 48`** (`d32 4096 nat MIF`, `d32 4096 bal MIF`, `raw 4096 bal LRTF`).

## 2. Strict-Budget Learning Curves (`d32`, 10 Seeds, Exact `B` Total Labels)

Receipt: `A2S7E_SCIENTIFIC_RESULTS_RECEIPT.json` (`M_uv=75`, `M_vs_cvx=69`, `M_emap=54`, `M_mech=45`).

| Model | `B=256` (NLL/AUC) | `B=512` (NLL/AUC) | `B=1024` (NLL/AUC) | `B=2048` (NLL/AUC) | `B=4096` (NLL/AUC) | `B=8192` (NLL/AUC) | First Supported `B`* |
|---|---|---|---|---|---|---|---|
| `PREV` | 0.3253 / 0.500 | 0.3229 / 0.500 | 0.3218 / 0.500 | 0.3214 / 0.500 | 0.3214 / 0.500 | 0.3214 / 0.500 | — |
| `LIN_ADD` | 0.3347 / 0.494 | 0.3279 / 0.492 | 0.3253 / 0.490 | 0.3246 / 0.485 | 0.3248 / 0.487 | 0.3243 / 0.483 | — |
| `NL_ADD` | 0.3483 / 0.501 | 0.3517 / 0.499 | 0.3433 / 0.495 | 0.3313 / 0.494 | 0.3315 / 0.486 | 0.3288 / 0.475 | — |
| `BILIN_FULL_CVX` | 0.3586 / 0.605 | 0.3475 / 0.663 | 0.3237 / 0.719 | **0.2856 / 0.786** | **0.2512 / 0.842** | 0.2282 / 0.872 | **`2,048`** |
| `BILIN_SEP_CVX` | 0.4683 / 0.607 | 0.4710 / 0.662 | 0.4627 / 0.716 | 0.4250 / 0.777 | 0.3990 / 0.831 | 0.3264 / 0.861 | — |
| `BILIN_GRAD` | 0.4333 / 0.594 | 0.3611 / 0.649 | 0.3351 / 0.708 | 0.2880 / 0.779 | 0.2565 / 0.832 | 0.2332 / 0.864 | **`4,096`** |
| `BILIN_RANK_2` | 0.6137 / 0.523 | 0.5185 / 0.526 | 0.4441 / 0.527 | 0.4013 / 0.542 | 0.3185 / 0.683 | 0.2659 / 0.799 | **`8,192`** |
| `BILIN_RANK_4` | 0.6522 / 0.533 | 0.5373 / 0.533 | 0.4040 / 0.552 | 0.3835 / 0.568 | 0.3353 / 0.669 | 0.2557 / 0.829 | **`8,192`** |
| `BILIN_RANK_8` | 0.7104 / 0.557 | 0.6455 / 0.572 | 0.4938 / 0.601 | 0.3743 / 0.603 | 0.3507 / 0.637 | 0.2962 / 0.766 | — |
| `BILIN_FULL_FAC` | 0.9156 / 0.571 | 1.2087 / 0.619 | 0.7712 / 0.646 | 0.4866 / 0.665 | 0.4300 / 0.700 | 0.4085 / 0.724 | — |
| `CONCAT` | 0.3328 / 0.498 | 0.3610 / 0.497 | 0.3343 / 0.494 | 0.3275 / 0.493 | 0.3277 / 0.493 | 0.2817 / 0.678 | — |
| `RES` | 0.3466 / 0.501 | 0.3496 / 0.500 | 0.3441 / 0.496 | 0.3324 / 0.493 | 0.3311 / 0.488 | 0.3150 / 0.561 | — |
| `LRTF` | 0.3413 / 0.500 | 0.3435 / 0.500 | 0.3325 / 0.503 | 0.3291 / 0.508 | 0.3229 / 0.542 | 0.2316 / 0.853 | **`8,192`** |
| `MIF` | 0.3908 / 0.509 | 0.3943 / 0.528 | 0.3487 / 0.575 | 0.3206 / 0.634 | 0.2828 / 0.770 | **0.2081 / 0.909** | **`4,096`** |
| `MIF_FIXED_ENC` | — | — | 0.3458 / 0.551 | — | 0.3123 / 0.647 | 0.3026 / 0.701 | **`8,192`** |

*\*First observed budget where BOTH `U_lo > 0.005` AND `V_lo > 0.005` under `M=75` Bonferroni.*

**Headline crossover:** `BILIN_FULL_CVX` dominates every neural model from `B=256` to `B=4,096` (first supported at **`B=2,048`**), while **at `B=8,192` learned-encoder `MIF` overtakes `BILIN_FULL_CVX`** (`0.2081 / 0.909`, `L_D1=+0.3194 [+0.1885, +0.4502]` vs `0.2282 / 0.872`, `L_D1=+0.1917 [+0.1642, +0.2191]`).

## 3. Isolated Mechanisms (`M = 45` Bonferroni)

1. **Optimization (`BILIN_FULL_CVX - BILIN_GRAD`, identical objective & Frobenius penalty; verified `obj_gap = 4.48e-12`):** Exact convex L-BFGS-B holds a modest advantage of **`+0.0054 [+0.0013, +0.0094]`** at `B=4096` (`+0.0050` at `B=8192`, `+0.0114` at `B=1024`). Optimization is a **small** contributor, not the dominant gap.
2. **Factorization / Nuclear vs Frobenius Regularization (`BILIN_FULL_FAC - BILIN_FULL_CVX`):** Factor-norm factorization (`λ ||W||_*` equivalent) degrades NLL heavily relative to Frobenius convex bilinear (**`-0.1788` to `-0.2010` nats** across `B=2048..8192`).
3. **Rank Constraint (`BILIN_RANK_r - BILIN_FULL_FAC`):** Constraining rank substantially improves factorized bilinear models at `B=8192` (`R2 +0.1426 [+0.0650, +0.2202]`, `R4 +0.1529 [+0.0705, +0.2353]`, `R8 +0.1124 [+0.0390, +0.1857]`).
4. **Regularization Penalty Calibration (`BILIN_SEP_CVX - BILIN_FULL_CVX`):** The separate grid's lower `lam_int` ceiling (`100` vs `1000`) under-regularized `W`, hurting NLL by **`-0.0982` to `-0.1478` nats** despite nearly identical AUROC (`0.861` vs `0.872` at `B=8192`).
5. **Representation Learning (`MIF - MIF_FIXED_ENC`):** Neutral at low budget (`B=1024: -0.0029 [-0.0315, +0.0257]`), strongly beneficial at high budgets: **`B=4096: +0.0295 [+0.0168, +0.0423]`**, **`B=8192: +0.0945 [+0.0777, +0.1112]`** (**`AUROC 0.909 vs 0.701`!**).

## 4. Exact EMAP Reliance (`M=54` Bonferroni)

- **`B=512`:** No model has positive `L_D1` excluding zero.
- **`B=2,048`:** `BILIN_FULL_CVX` **`+0.0959 [+0.0653, +0.1266]`** (`L_D2=+0.0963`), `BILIN_SEP_CVX +0.1794`, `BILIN_GRAD +0.0442`.
- **`B=8,192`:** `MIF` **`+0.3194 [+0.1885, +0.4502]`** (`L_D2=+0.3240`), `LRTF` **`+0.2832 [+0.0418, +0.5246]`**, `BILIN_FULL_CVX` **`+0.1917 [+0.1642, +0.2191]`**, `BILIN_GRAD +0.1149`, `BILIN_RANK_8 +0.0680`.

## 5. Verification, Resources, and Stop Boundary

- **Independent zero-production-import verification (`A2S7E_INDEPENDENT_VERIFICATION_RECEIPT.json`):** `A2S7E_INDEPENDENT_VERIFICATION_VERIFIED` — **6/6 checks passed** (`official_refs_pinned`, `strict_supervision_le_B_all_60`, `independent_cvx_refits_low_high_B` max err **`1.77e-7`**, `complete_metric_reconstruction` max err **`0.0`** across 105 rows, `tamper_sentinels_detected`, `resources_within_caps`).
- **Resources:** GPU **`1.30` / `12.0`** A6000 GPU-h (2 concurrent shards, 60/60 cases, 0 errors); storage **`0.240` / `6.0`** GiB; transfer **`0` / `100`** MB; `0` installs.
- **Stop boundary:** **STOP after A2-S7E.** No new algorithm, A2-S8, additional datasets, sealed evaluation, or manuscript preparation.
