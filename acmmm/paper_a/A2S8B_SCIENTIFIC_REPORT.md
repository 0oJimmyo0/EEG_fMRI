# A2-S8B Scientific Report — Real-World Supervision-Dependent Interaction Learning

**Status:** `A2_S8B_COMPLETE_VERIFIED_STOP_AFTER_A2S8B`  
**Branch / Starting HEAD:** `codex/acmmm-audit` / `8b29443c90c8354129b66d07db217283c2513769`  
**Frozen Pre-Outcome Protocol:** [A2S8B_FROZEN_PROTOCOL.json](A2S8B_FROZEN_PROTOCOL.json) (committed and pushed at `146e13f` **before** any real-data outcomes)  
**Scope:** Authorized development-only assets for `Enrico` (`screenshot+wireframe`, `K=20`, `G=950`), `UCI HAR` (`accelerometer+gyroscope`, `K=6`, `G=21`), `CMU-MOSI L+V` (`K=2`, `G=61`), and `CMU-MOSI L+A` (`K=2`, `G=61`). Official test sets and reserves completely untouched.

---

## 1. Executive Summary

Unlike the synthetic CoMM synergy benchmark (where explicit multiplicative interaction is baked into the label rule and `MIF` overtakes `CVX` at `B=8,192`), **real-world multimedia tasks reveal three sharply different empirical findings**:

1. **No universal crossover in `Delta(25% → 100%) = delta(100%) - delta(25%)` (`delta = R(EXT_SUM_CVX) - R(MIF_SINGLE)`):**
   - `mosi_lv` (`G=61`): **`+0.0969 [+0.0463, +0.1475]`** (`stat_pos=True`)
   - `mosi_la` (`G=61`): **`+0.1420 [+0.0836, +0.2003]`** (`stat_pos=True`)
   - `har_ag` (`G=21`): `+0.0672 [-0.1126, +0.2470]` (inconclusive; wide CI)
   - `enrico_sw` (`G=950`): **`-0.0855 [-0.1759, +0.0048]`** (opposite-direction point estimate; `EXT_SUM_CVX` pulls further ahead of `MIF_SINGLE` as budget grows: `delta_25=-0.0383 → delta_50=-0.1054 → delta_100=-0.1238 [-0.1973, -0.0504]`)
2. **Matched additive baselines dominate explicit interaction models on ALL 4/4 real-world tasks:**
   - `U_CVX_100 = R(LIN_ADD) - R(EXT_SUM_CVX)` is significantly negative on **4/4** tasks (`enrico -0.1987`, `har -0.1149`, `mosi_lv -0.0568`, `mosi_la -0.0717`).
   - `U_MIF_100 = R(NL_ADD_SINGLE) - R(MIF_SINGLE)` is significantly negative on **4/4** tasks (`enrico -0.2803`, `har -0.0971`, `mosi_lv -0.0514`, `mosi_la -0.0482`).
   - After strict nested calibration, **`NL_ADD_ENS3`** achieves the **lowest NLL on ALL 4/4 tasks** at `b=100%` (`Enrico 1.7436`, `HAR 0.1919 ORIG`, `MOSI L+V 0.6039`, `MOSI L+A 0.5968`).
3. **Strong, universal ensemble-specific advantage for multiplicative fusion (`[R(MIF_SINGLE)-R(MIF_ENS3)] - [R(NL_ADD_SINGLE)-R(NL_ADD_ENS3)]`):**
   - `enrico_sw`: **`+0.1677 [+0.1560, +0.1795]`**
   - `har_ag`: **`+0.0417 [+0.0262, +0.0571]`**
   - `mosi_lv`: **`+0.0338 [+0.0225, +0.0451]`**
   - `mosi_la`: **`+0.0242 [+0.0180, +0.0305]`**
   - Consequently, `MIF_ENS3` beats `EXT_SUM_CVX` on `Enrico (+0.1412)`, `HAR (+0.1020)`, and `MOSI L+V (+0.0618)` — **driven by representation + ensembling variance reduction, NOT by interaction advantage over `NL_ADD`.**

---

## 2. Gate 0 & Gate 1 — Nested Manifests, Historical Defects Caught, and Math Verification

- **Historical S5 audit (`A2S8B_GATE0_MANIFEST_RECEIPT.json`):** Caught non-nested `25% ⊄ 50%` budgets in `har_ag` (`4/5`), `mosi_lv` (`3/5`), and `mosi_la` (`3/5`), plus differing `mosi_lv`/`mosi_la` outer folds. All corrected in `nested_splits_private_v1.json` (SHA `bcbc63ef...`, 3 label-blind orderings sharing `100%`, strict `25% ⊆ 50% ⊆ 100%`, identical MOSI L+V/L+A partitions, `pca_d32_ok=135/135` on all 4 tasks).
- **Rare-class & duplicate audit:** `enrico_sw` had `52/135` inner folds with an absent rare class (handled by full `K=20` softmax + Laplace-smoothed `PREV`), `6` cross-group screenshot dup vectors, and `15` wireframe dup vectors. `har_ag`, `mosi_lv`, `mosi_la` had `0/135` absent inner classes and `0` cross-group duplicates.
- **Gate 1 math verification (`A2S8B_GATE1_MATH_VERIFICATION_RECEIPT.json`):** `7/7` checks passed (`fd_gradient`, `sum_mean_equiv`, `svd_reduction_full_grad`, `class_permutation_invariance`, `strong_reg_prevalence_collapse`, `synthetic_add_vs_int_control`, `neural_param_registration_and_grad`).

---

## 3. Gate 2 & Gate 4 — Primary and Secondary Group-Level Inference (`M=4` / `M=12`)

Receipt: [A2S8B_SCIENTIFIC_RESULTS_RECEIPT.json](receipts/A2S8B_SCIENTIFIC_RESULTS_RECEIPT.json); aggregate curves: [A2S8B_LEARNING_CURVES.csv](A2S8B_LEARNING_CURVES.csv).

| Task (`G`, margin) | `delta_25` (`M=4`) | `delta_50` (`M=4`) | `delta_100` (`M=4`) | `Delta(25→100)` (`M=4`) | `U_CVX_100` (`M=12`) | `U_MIF_100` (`M=12`) | `ens_spec_adv_100` (`M=12`) |
|---|---|---|---|---|---|---|---|
| `enrico_sw` (`950`, `0.015`) | `-0.0383 [-0.1165, +0.0399]` | **`-0.1054 [-0.1637, -0.0472]`** | **`-0.1238 [-0.1973, -0.0504]`** | `-0.0855 [-0.1759, +0.0048]` | **`-0.1987`** | **`-0.2803`** | **`+0.1677`** |
| `har_ag` (`21`, `0.010`) | `-0.0232 [-0.2553, +0.2090]` | `+0.0383 [-0.1468, +0.2235]` | `+0.0440 [-0.0354, +0.1234]` | `+0.0672 [-0.1126, +0.2470]` | **`-0.1149`** | **`-0.0971`** | **`+0.0417`** |
| `mosi_lv` (`61`, `0.005`) | **`-0.0987 [-0.1409, -0.0565]`** | `-0.0369 [-0.0755, +0.0017]` | `-0.0018 [-0.0482, +0.0446]` | **`+0.0969 [+0.0463, +0.1475]`** | **`-0.0568`** | **`-0.0514`** | **`+0.0338`** |
| `mosi_la` (`61`, `0.005`) | **`-0.1422 [-0.1971, -0.0873]`** | `-0.0250 [-0.0560, +0.0061]` | `-0.0002 [-0.0477, +0.0472]` | **`+0.1420 [+0.0836, +0.2003]`** | **`-0.0717`** | **`-0.0482`** | **`+0.0242`** |

---

## 4. Gate 3 — Genuinely Nested Calibration Sensitivity (`A2S8B_GATE3_CALIBRATION_RECEIPT.json`)

Positive controls passed (`T_hat = 2.438` vs `2.5`, `T_hat = 0.975` vs `1.0`, `const_temp = 1.0`, binary ranking invariance `0.0`). At `b=100%` (`o=0`), `NL_ADD_ENS3` remains the lowest-NLL model on all 4 tasks after nested scalar temperature & prevalence-shrinkage calibration:
- `enrico_sw`: `EXT_SUM_CVX` `1.9986` (`TEMP 2.0208`) vs `MIF_SINGLE` `2.1225` (`TEMP 2.0706`) vs `MIF_ENS3` `1.8575` (`TEMP 1.8546`) vs **`NL_ADD_ENS3` `1.7448` (`TEMP 1.7436`)**.
- `har_ag`: `EXT_SUM_CVX` `0.3460` (`TEMP 0.3398`) vs `MIF_SINGLE` `0.3067` (`TEMP 0.2893`) vs `MIF_ENS3` `0.2488` (`TEMP 0.2371`) vs **`NL_ADD_ENS3` `0.1919` (`TEMP 0.2017`)**.
- `mosi_lv`: `EXT_SUM_CVX` `0.6860` (`TEMP 0.6867`) vs `MIF_SINGLE` `0.6881` (`TEMP 0.6512`) vs `MIF_ENS3` `0.6241` (`TEMP 0.6269`) vs **`NL_ADD_ENS3` `0.6072` (`TEMP 0.6039`)**.
- `mosi_la`: `EXT_SUM_CVX` `0.6773` (`TEMP 0.6800`) vs `MIF_SINGLE` `0.6780` (`TEMP 0.6347`) vs `MIF_ENS3` `0.6253` (`TEMP 0.6151`) vs **`NL_ADD_ENS3` `0.6015` (`TEMP 0.5974`)**.

At `b=25%` on `MOSI`, extreme scalar temperature estimates (`T ≈ 54–90`) appropriately shrink noisy low-budget logits back to prevalence (`~0.67–0.69` nats).

---

## 5. Gate 5 — Independent Verification & Resources

- **Standalone zero-production-import verifier (`A2S8B_INDEPENDENT_VERIFICATION_RECEIPT.json`):** **`A2S8B_INDEPENDENT_VERIFICATION_VERIFIED` — `7 / 7` checks passed** (`official_refs_pinned`, `nested_manifest_and_isolation`, `prediction_level_reconstruction` across **140 CVX + 140 Neural `.npz` files**, `independent_cvx_refits` on `mosi_lv` & `har_ag`, `primary_ci_reconstruction`, `tamper_injections_rejected` **6/6**, `resources_within_caps`).
- **Exact resource totals (`28` Slurm attempts, incl. `4` failed/cancelled preserved):**
  - CPU: **`11.0858 / 60.0000` core-hours**
  - GPU (A6000): **`0.9278 / 12.0000` GPU-hours** (max 2 concurrent)
  - New private storage: **`77,947,930` B (`0.0726 / 6.0000` GiB)**
  - Transfer / installs: **`0 / 0` MB; `0` installs**
- **Stop boundary:** **STOP after A2-S8B.** No additional datasets, payload downloads, sealed scoring, backbone training, new algorithm, ICME work, manuscript preparation, or A2-S8C.
