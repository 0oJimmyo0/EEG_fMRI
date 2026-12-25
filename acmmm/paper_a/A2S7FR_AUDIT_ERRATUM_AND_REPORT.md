# A2-S7F-R Audit Erratum and Final Scientific Report

**Status:** `A2_S7F_R_COMPLETE_VERIFIED_STOP_AFTER_A2S7FR`  
**Branch / Starting HEAD:** `codex/acmmm-audit` / `1fa83f480ea3209b84a86c645ed144c8bb669799` (parent `95af95b78e91dd192bc555bb3868bfe63f63d2ed`)  
**Frozen Retrospective Protocol:** [A2S7FR_FROZEN_AUDIT_CONFIG.json](A2S7FR_FROZEN_AUDIT_CONFIG.json) (committed at `6157b37` before outcome analysis; explicitly **retrospective**, NOT prospectively registered)  
**Scope:** Existing qualified CoMM/Trifeatures cached ResNet-18 pooled features only (`10` generation seeds `42..9042`, `d32`, exact S7E strict-budget pools `B ∈ {256, 512, 1024, 2048, 4096, 8192}`). Historical A2-S7E and A2-S7F files preserved **byte-identically** (`21/21` SHA-256 verified).

---

## 1. Gate 0 — Requirement and Provenance Audit (`A2S7FR_GATE0_REQUIREMENT_MATRIX_RECEIPT.json`)

Comparing actual A2-S7F (`1fa83f4`) execution against the original approved S7F prompt produced **12 requirement entries**: **`6 NOT_MET`, `3 PARTIAL`, `2 MET`, `1 RESOLVED_IN_S7FR`**. Key gaps corrected in A2-S7F-R:

1. **Missing pre-outcome freeze (`NOT_MET`):** No `A2S7F_FROZEN_EXPERIMENT_CONFIG.json` existed in `1fa83f4`. A2-S7F-R froze and committed `A2S7FR_FROZEN_AUDIT_CONFIG.json` prior to any A2-S7F-R outcome analysis.
2. **Unconverged Gate 1 candidates (`NOT_MET`):** Confirmed exactly **`3,362`** unconverged candidate-fold fits in `A2S7F_GATE1_REG_RECEIPT.json` (`SUM_LIN_ADD`: 13, `MEAN_LIN_ADD`: 3, `HIST_SUM_CVX`: 233, `EXT_SUM_CVX`: 594, `MEAN_FULL_CVX`: 305, `MEAN_SEP_CVX_15`: 515, `MEAN_SEP_CVX_30`: 1,699; `0/420` outer refits failed).
3. **Incomplete separate grid (`NOT_MET`):** S7F's `MEAN_SEP_CVX_30` omitted `1e-4`, `1e3`, and half-decade points from `MEAN_FULL_LAM_GRID`.
4. **Non-nested Gate 2 calibration (`NOT_MET`):** S7F reused winning-candidate inner OOF logits for CVX and S7E's selected `(lr, wd, epochs)` for MIF.
5. **MIF estimand mismatch (`NOT_MET`):** S7F calibrated a **3-init logit ensemble** using **single-init (`seed=42`)** OOF logits.
6. **Gate 4 verification coverage (`NOT_MET`):** S7F's verifier read cached receipt JSONs instead of reconstructing pools/PCA/refits/metrics or injecting actual corruptions.
7. **Planning ledgers (`PARTIAL`):** S7F did not update `PROGRESS_TRACKER.md` or `DATA_STORAGE_LEDGER.md`.
8. **Previous hanging `torch` import (`RESOLVED_IN_S7FR`):** Diagnosed as a transient login-node CVMFS I/O error (`/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/bin/ls: Input/output error`). All heavy computation executed cleanly on Slurm compute nodes.

---

## 2. Gate 1 — Convex Convergence Correction (`A2S7FR_GATE1_REG_RECEIPT.json`)

Implemented exact mathematically equivalent `mean`-scale optimization (`lam_eff = lam / n` for `sum` mode) with a 4-stage recovery cascade (`L-BFGS-B` → warm `L-BFGS-B` → exact-HVP `trust-ncg` → exact float64 damped Newton-Armijo), scale-aware tolerance `max_grad_norm <= 1e-7`, and `allow_unconverged_selection = False`.

- **Unconverged candidate-fold fits reduced by `99.58%`:** **`3,362` (S7F) → `14` (S7F-R, all excluded from selection)** (`HIST_SUM_CVX: 233→0`, `MEAN_SEP_CVX_15: 515→0`, `MEAN_SEP_CVX_30: 1,699→0`, `MEAN_FULL_CVX: 305→2`, `EXT_SUM_CVX: 594→4`, `SUM_LIN_ADD: 13→1`, `MEAN_LIN_ADD: 3→1`, `MEAN_SEP_TIED_SUPERSET: 6`).
- **Impact on S7F model selection:** **`0 / 300`** bilinear selections changed. Only **`2`** `LIN_ADD` boundary cases at `B=256` changed (`mean_nll` unchanged to 4 decimals). All `60/60` outer refits converged cleanly.
- **Tied-superset separate grid (`MEAN_SEP_TIED_SUPERSET`, 71 unique candidates strictly containing all 15 tied `MEAN_FULL_LAM_GRID` pairs):**
  - `B=1024`: `0.3065 / 0.670` vs `MEAN_FULL_CVX` `0.3048 / 0.681`
  - `B=2048`: `0.2841 / 0.752` vs `MEAN_FULL_CVX` `0.2842 / 0.751`
  - `B=4096`: `0.2561 / 0.820` vs `MEAN_FULL_CVX` `0.2561 / 0.820`
  - `B=8192`: `0.2304 / 0.863` vs `MEAN_FULL_CVX` `0.2307 / 0.863`
  - Zero interaction-boundary hits at `B=1024, 4096, 8192`.

---

## 3. Gate 2 — Genuinely Nested Calibration Correction (`A2S7FR_GATE2_CALIB_RECEIPT.json`)

For each held-out calibration fold `f ∈ {0, 1, 2}` inside exact S7E pool `P_B`, fold `f` was excluded from PCA fitting, hyperparameter selection, early stopping, and fitting. A nested 2-fold source-combo-disjoint split strictly inside `D_{-f}` selected HPs (`FALLBACK_NESTED_INFEASIBLE` when 0 nested folds eligible).

**Coverage:** `B=256`: `25/30` eligible cal folds (`24` nested-infeasible fallbacks). `B=512..8192`: **`30/30` eligible, `0` fallbacks**.

| Budget `B` | Model | `T` | `α` | `ORIG` NLL | `TEMP` NLL | `SHRINK` NLL | `LOGISTIC` NLL | AUROC |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 512 | `HIST_SUM_CVX` | 1.67 | 0.13 | 0.3475 | 0.3310 | **0.3169** | 0.3248 | 0.663 |
| 512 | `EXT_SUM_CVX` | 1.10 | 0.20 | **0.3193** | 0.3245 | 0.3207 | 0.3244 | 0.621 |
| 512 | `MEAN_FULL_CVX` | 1.05 | 0.17 | **0.3192** | 0.3224 | 0.3216 | 0.3400 | 0.620 |
| 512 | `MIF_SINGLE` | 1.58 | 0.07 | 0.3943 | 0.3535 | **0.3240** | 0.3327 | 0.528 |
| 512 | `MIF_ENS3` | 1.56 | 0.07 | 0.3839 | 0.3445 | **0.3230** | 0.3288 | 0.537 |
| 1024 | `HIST_SUM_CVX` | 1.50 | 0.30 | 0.3237 | 0.3057 | 0.2987 | **0.2956** | 0.719 |
| 1024 | `EXT_SUM_CVX` | 1.01 | 0.73 | **0.3009** | 0.3010 | 0.3053 | 0.3101 | 0.694 |
| 1024 | `MEAN_FULL_CVX` | 1.00 | 0.67 | **0.3048** | 0.3048 | 0.3107 | 0.3214 | 0.681 |
| 1024 | `MIF_SINGLE` | 2.02 | 0.02 | 0.3487 | 0.3712 | **0.3212** | 0.3304 | 0.575 |
| 1024 | `MIF_ENS3` | 2.01 | 0.02 | 0.3339 | 0.3632 | **0.3211** | 0.3390 | 0.594 |
| 4096 | `EXT_SUM_CVX` | 1.01 | 0.99 | 0.2431 | **0.2430** | **0.2430** | 0.2459 | 0.837 |
| 4096 | `MEAN_FULL_CVX` | 0.98 | 1.00 | 0.2561 | **0.2558** | 0.2561 | 0.2658 | 0.820 |
| 4096 | `MIF_SINGLE` | 1.27 | 0.29 | 0.2828 | **0.2754** | 0.2858 | 0.2819 | 0.770 |
| 4096 | `MIF_ENS3` | 1.24 | 0.41 | 0.2563 | **0.2513** | 0.2725 | 0.2627 | 0.816 |
| 8192 | `HIST_SUM_CVX` | 1.28 | 0.65 | 0.2282 | 0.2252 | 0.2244 | **0.2231** | 0.872 |
| 8192 | `EXT_SUM_CVX` | 0.97 | 1.00 | **0.2223** | 0.2227 | **0.2223** | 0.2266 | 0.870 |
| 8192 | `MEAN_FULL_CVX` | 0.94 | 1.00 | 0.2307 | **0.2303** | 0.2307 | 0.2524 | 0.863 |
| 8192 | `MIF_SINGLE` | 1.23 | 0.55 | 0.2081 | **0.1987** | 0.2041 | 0.1996 | 0.909 |
| 8192 | `MIF_ENS3` | 1.19 | 0.81 | 0.1714 | **0.1665** | 0.1766 | 0.1690 | **0.939** |

**Key correction vs S7F:** Matching the 3-init nested OOF estimand corrects S7F's over-shrinkage of `MIF_ENS3` at `B=8192` (`α: 0.59 → 0.81`, `SHRINK: 0.1846 → 0.1766`, `TEMP: 0.1665`). `MIF_SINGLE` cleanly reproduces S7E's expected single-init performance (`0.2081 / 0.909` `ORIG`, `0.1987` `TEMP`).

---

## 4. Gate 3 — Corrected Scientific Inference (`A2S7FR_SCIENTIFIC_RESULTS_RECEIPT.json`)

Family sizes (`M_global = 138`): `H1=12`, `H2=60`, `ENS=18`, `H3=24`, `H4=24`.

1. **Ensemble gain (`MIF_SINGLE - MIF_ENS3`, `M=18`):**
   - `B=4096`: `ORIG +0.0265 [+0.0169, +0.0361]`, `TEMP +0.0241 [+0.0166, +0.0316]`, `SHRINK +0.0133 [+0.0073, +0.0193]` (all `stat_pos=True`).
   - `B=8192`: `ORIG +0.0367 [+0.0302, +0.0432]`, `TEMP +0.0322 [+0.0267, +0.0377]`, `SHRINK +0.0275 [+0.0218, +0.0332]` (all `stat_pos=True`).
2. **H3 — Relative improvement (`Δ(4096 → 8192)`) vs Endpoint superiority (`δ(8192)`, `M=24`):**
   - **ALL 12/12 `Δ(4096 → 8192)` contrasts survive strongly** (`+0.0493` to `+0.0751` nats, all `stat_pos=True`, all LOGO intervals strictly positive).
   - **`MIF_ENS3` beats both `EXT_SUM_CVX` and `MEAN_FULL_CVX` at `B=8192` under all 3 calibrators** (`+0.0457` to `+0.0638` nats, all `stat_pos=True`).
   - **CRITICAL QUALIFICATION (`MIF_SINGLE` vs `EXT_SUM_CVX` at `B=8192`):**
     - `TEMP`: **`+0.0240 [+0.0084, +0.0396]`** (`stat_pos=True`)
     - `ORIG`: **`+0.0142 [-0.0036, +0.0320]`** (**inconclusive!**)
     - `SHRINK`: **`+0.0182 [-0.0086, +0.0450]`** (**inconclusive!**)
   - `MIF_SINGLE` beats `MEAN_FULL_CVX` under all 3 calibrators (`ORIG +0.0226 [+0.0064,+0.0388]`, `TEMP +0.0316 [+0.0178,+0.0454]`, `SHRINK +0.0266 [+0.0016,+0.0515]`).
3. **First observed supported budget (descriptive, joint `U_lo, V_lo > 0.005`, matched `MEAN_LIN_ADD` / `NL_ADD`):**
   - `EXT_SUM_CVX_ORIG`: **`1024`** (`M=6` and `M=72`)
   - `MEAN_FULL_CVX_ORIG`: `1024` (`M=6`), **`2048`** (`M=72`)
   - `MEAN_SEP_TIED_SUPERSET_ORIG`: `1024` (`M=6`), **`2048`** (`M=72`)
   - `EXT_SUM_CVX_SHRINK`: `1024` (`M=6`), `4096` (`M=72`)
   - `MEAN_FULL_CVX_SHRINK`: `2048` (`M=6`), `4096` (`M=72`)
   - `HIST_SUM_CVX_ORIG`: **`2048`** (`M=6` and `M=72`)
   - `MIF_SINGLE` and `MIF_ENS3` (`ORIG`/`TEMP`/`SHRINK` vs `NL_ADD`): **`4096`** (`M=6` and `M=72`)
4. **H4 interpretation (non-causal):** On the expanded grid, `MEAN_SEP_TIED_SUPERSET` and `MEAN_SEP_CVX_30` match `MEAN_FULL_CVX` at `B=8192` (`+0.0003 [-0.0011,+0.0018]` and `+0.0000 [-0.0020,+0.0021]`). Numerical similarity is *consistent with* grid truncation explaining S7E's `SEP` vs `FULL` gap, but does not causally isolate grid truncation from parameterization/solver factors.

---

## 5. Gate 4 — Independent Verification & Resources

- **Standalone zero-production-import verifier (`A2S7FR_INDEPENDENT_VERIFICATION_RECEIPT.json`):** **`A2S7FR_INDEPENDENT_VERIFICATION_VERIFIED` — `7 / 7` checks passed** (`official_refs_and_historical_hashes`, `math_fd_gradient` `4.19e-8`, `independent_cvx_refits` `4.48e-10` NLL / `1.26e-8` grad, `prediction_level_metric_reconstruction` **`0.0`**, `h3_contrast_and_ci_reconstruction` **`0.0`**, `tamper_injections_rejected` **6/6**, `resources_within_caps`).
- **Cumulative resources (27 Slurm attempts, incl. 9 failed/cancelled preserved):**
  - CPU: **`7.8944 / 40.0000` core-hours**
  - GPU (A6000): **`0.3869 / 6.0000` GPU-hours** (max 2 concurrent)
  - New storage: **`0.0401 / 4.0000` GiB** (`43,087,349` B)
  - Reference transfer: **`0 / 100` MB**; `0` installs.
- **Stop boundary:** **STOP after A2-S7F-R.** No broad historical rerun, new algorithm, new dataset, sealed/reserve evaluation, manuscript, ICME work, or A2-S8.
