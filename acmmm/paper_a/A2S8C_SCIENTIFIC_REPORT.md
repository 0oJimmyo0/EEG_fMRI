# A2-S8C Scientific Report — Real-Data Interaction Utility, Regularization, and Ensemble Mechanisms

**Status:** `A2_S8C_COMPLETE_VERIFIED_STOP_AFTER_A2S8C`  
**Branch / Starting HEAD:** `codex/acmmm-audit` / `a06869d91f0436fd47bd4ace5387f02cd44fc0b1`  
**Frozen Retrospective Protocol:** [A2S8C_FROZEN_PROTOCOL.json](A2S8C_FROZEN_PROTOCOL.json) (committed and pushed at `1499d2d` **before** any Gate 1–4 outcomes)  
**Scope:** Four authorized development modality tasks across **three distinct datasets** (`Enrico` `screenshot+wireframe`, `K=20`, `G=950`; `UCI HAR` `accelerometer+gyroscope`, `K=6`, `G=21`; shared-cohort `CMU-MOSI L+V` & `L+A`, `K=2`, `G=61`). Official test sets and reserves remain completely untouched.

---

## 1. Executive Summary

A2-S8C tested whether the negative interaction utility observed on real-world multimedia benchmarks in A2-S8B survives mathematically well-posed intercepts, interaction-specific regularization with an exact additive boundary, strict nested calibration across all 3 orderings, ensemble-dispersion accounting, and reliance-versus-utility auditing:

1. **Interaction-specific regularization collapses negative convex interaction utility (`M=36`):**
   - Tied penalty (`MEAN_FULL_CVX_REG`): **`10 / 12`** task-budget cells statistically negative (`U = R(LIN_ADD_REG) - R(model) < 0`).
   - Separate finite penalty (`MEAN_SEP_FINITE`, `lam_int <= 1e5`): **`1 / 12`** statistically negative.
   - Separate penalty + exact additive boundary (`MEAN_SEP_WITH_INF`, `lam_int = +inf` allowed): **`0 / 12`** statistically negative!
   - At `b=100%`, `MEAN_SEP_WITH_INF` selects the **exact additive boundary `lam_int = +inf`** on **`100%` of `enrico_sw`**, **`60%` of `har_ag`**, **`80%` of `mosi_lv`**, and **`80%` of `mosi_la`** folds.
   - Crucially, this removes the *penalty-coupling harm* of forcing `lam_int = lam_add` — it does **NOT** yield positive interaction utility (`0/12` positive cells).
2. **S8B reporting erratum & code audit (Gate 0):**
   - **`U1_LIN` (unimodal text-only)** achieves the lowest original mean NLL on **both MOSI tasks at all 3 budgets (`6/6` cells)**, qualifying S8B's statement that `NL_ADD_ENS3` was the best model on 4/4 tasks (among *fusion/multimodal* models it is best; overall on MOSI, text-only `U1_LIN` wins at `0.5584` vs `0.6011–0.6066` at `b=100%`).
   - Across all `36` descriptive matched `U` comparisons (`4` tasks × `3` budgets × `{EXT_SUM_CVX, MIF_SINGLE, MIF_ENS3}`), **`36/36` are point-negative**, **`28/36` are Bonferroni-significant (`M=36`)**, and **`0/36` are positive**.
   - Confirmed two S8B code defects: (a) `corrupted_hp_rejected` in `a2s8b_independent_verification.py` was tautological (`True if max_refit_err <= 1e-5 else False`), and (b) `_select_cvx_inner` contained a silent middle-grid fallback (not triggered here; `7` unconverged inner fits total, `0` cases with all 15 failing).
   - Bit-exact neural replay confirmed S8B's saved recipe (`mosi_lv` & `har_ag`: `hp_match=True`, `inner_diff=0.000e+00`, `logit_diff=0.000e+00`).
3. **Ensemble dispersion `J` exactly explains `MIF`'s ensemble advantage (Gate 3, JMLR 2023):**
   - Across all `140/140` saved S8B neural cases, `J = mean_s CE(z_s, y) - CE(mean_s z_s, y) = mean_s KL(softmax(mean_s z_s) || softmax(z_s))` holds to **`5.92e-15`** (`min_J_per_obs = +1.58e-10`, label cancellation error `8.19e-16`), and `U_ENS = U_SINGLE + J_MIF - J_ADD` holds to **`9.85e-16`**.
   - Because `MIF` exhibits far higher initialization logit dispersion than `NL_ADD`, `J_MIF - J_ADD` is positive everywhere (`b=100%`: `enrico_sw +0.1677`, `har_ag +0.0415`, `mosi_lv +0.0341`, `mosi_la +0.0243`), shrinking the negative utility gap for `MIF_ENS3` without reversing it.
   - Across **all 3 orderings** (`100%` calibration coverage: `15/15` at `b={25,50}%`, `5/5` at `b=100%`), nested scalar `TEMP` and `SHRINK` calibration leave `U_SINGLE` and `U_ENS` negative on all 4 tasks.
4. **Reliance (`L`) does NOT imply utility (`U`) on real-world data (Gate 4, EMAP at `b=100%`):**
   - On `enrico_sw` (`MIF_ENS3`), **`L_D1 = +0.0129 > 0`** and **`L_D2 = +0.0128 > 0`**, **yet `U_ENS = -0.1127 < 0`** (`J_MIF = +0.2650`).
   - On `har_ag` (`MIF_ENS3`), **`L_D1 = +0.0012`** and **`L_D2 = +0.0039 > 0`**, **yet `U_ENS = -0.0569 < 0`**.
   - On both MOSI tasks, `L_D1` and `L_D2` are **negative** for both `MIF_SINGLE` (`-0.0148`, `-0.0233`) and `MIF_ENS3` (`-0.0067`, `-0.0133`).
   - Product-marginal EMAP evaluates unsupported cross-modal combinations; these figures demonstrate that positive reliance can coexist with harmful predictive utility.

---

## 2. Gate 1 & Gate 2 — Well-Posed Intercepts and Regularization Results

Adding `0.5 * lam_b * ||b||_2^2` (`lam_b = 1e-4`, mean-loss scale) guarantees strict convexity and a unique finite optimum even when training classes are absent (`enrico_sw`: `7` outer-train and `52` inner-train fits). All `7/7` Gate 1 math checks passed ([A2S8C_GATE1_MATH_VERIFICATION_RECEIPT.json](receipts/A2S8C_GATE1_MATH_VERIFICATION_RECEIPT.json)). All `140/140` Gate 2 outer refits converged (`max_outer_grad_norm = 9.91e-7 <= 1e-6`, `max_abs_b_sum = 8.22e-11`).

Pooled group-balanced NLL at **`b=100%`** (full table: [A2S8C_COMPARISON_TABLE.csv](A2S8C_COMPARISON_TABLE.csv)):

| Task (`G`) | `U1_LIN_REG` | `LIN_ADD_REG` | `MEAN_FULL_CVX_REG` | `MEAN_SEP_FINITE` | `MEAN_SEP_WITH_INF` (`inf%`) | `NL_ADD_ENS3` | `MIF_ENS3` |
|---|---|---|---|---|---|---|---|
| `enrico_sw` (`950`) | `1.9674` | `1.8003` | `1.9992` | `1.8404` | `1.8003` (`100%`) | **`1.7452`** | `1.8578` |
| `har_ag` (`21`) | `0.3381` | `0.2311` | `0.3564` | `0.2531` | `0.2419` (`60%`) | **`0.1887`** | `0.2442` |
| `mosi_lv` (`61`) | **`0.5584`** | `0.6292` | `0.6859` | `0.6325` | `0.6292` (`80%`) | `0.6066` | `0.6242` |
| `mosi_la` (`61`) | **`0.5584`** | `0.6059` | `0.6809` | `0.5989` | `0.6059` (`80%`) | `0.6011` | `0.6251` |

---

## 3. Gate 4 — EMAP Reliance vs Utility Joint Table (`b=100%`, `o=0`)

Receipt: [A2S8C_GATE4_EMAP_RECEIPT.json](receipts/A2S8C_GATE4_EMAP_RECEIPT.json). Refit fidelity: `0.00e+00` (`enrico_sw`, `har_ag`), `3.50e-7` (`mosi_lv`), `4.47e-7` (`mosi_la`). Additive identity control (`NL_ADD` `|L_D1|`): `3.5e-9` to `2.2e-8`.

| Task | `L_D1` (`SINGLE`) | `L_D2` (`SINGLE`) | `U_SINGLE` | `L_D1` (`ENS3`) | `L_D2` (`ENS3`) | `U_ENS` | `J_MIF` | `V_MIF_ENS3` |
|---|---|---|---|---|---|---|---|---|
| `enrico_sw` | `-0.0358` | `-0.0354` | `-0.2804` | **`+0.0129`** | **`+0.0128`** | **`-0.1127`** | `+0.2650` | `+0.7886` |
| `har_ag` | `-0.0002` | `+0.0019` | `-0.0984` | **`+0.0012`** | **`+0.0039`** | **`-0.0569`** | `+0.0579` | `+1.5360` |
| `mosi_lv` | `-0.0148` | `-0.0152` | `-0.0510` | `-0.0067` | `-0.0063` | `-0.0168` | `+0.0640` | `+0.0671` |
| `mosi_la` | `-0.0233` | `-0.0217` | `-0.0481` | `-0.0133` | `-0.0119` | `-0.0238` | `+0.0527` | `+0.0659` |

---

## 4. Gate 5 — Independent Verification, Limitations & Resources

- **Standalone zero-production-import verifier ([A2S8C_INDEPENDENT_VERIFICATION_RECEIPT.json](receipts/A2S8C_INDEPENDENT_VERIFICATION_RECEIPT.json)):** **`A2S8C_INDEPENDENT_VERIFICATION_VERIFIED` — `7 / 7` checks passed** (`refs_and_historical_hashes`, `prediction_level_reconstruction` across `140` S8C CVX + `140` S8B NN cases to `4.44e-16`, `ensemble_kl_identity` to `5.92e-15`, `independent_reg_cvx_refits` to `3.16e-8`, `ci_reconstruction_M36` `0.0`, **`actual_tamper_injections_rejected` `6/6`**, `all_gates_and_storage`).
- **Caveat on first tamper run:** `W_bad = W + 0.1` shifted all class logits identically (`0.0` softmax change); fixed to non-constant class perturbation (`W_bad[0] -= 0.1; W_bad[1] += 0.1`) and re-verified `6/6` actual rejections.
- **Exact resource totals (`21` Slurm attempts, incl. `2` failed preserved):**
  - CPU: **`39.6689 / 80.0000` core-hours**
  - GPU (A6000): **`0.4592 / 8.0000` GPU-hours** (max 2 concurrent)
  - New private storage: **`38,607,616` B (`0.0360 / 5.0000` GiB)**
  - Transfer / installs: **`0 / 20` MB; `0` installs**
- **Key limitations:** Retrospective relative to S8B; 4 modality tasks share 3 distinct cohorts (`mosi_lv` and `mosi_la` share identical partitions); product-marginal EMAP evaluates unsupported feature combinations; conditional-on-fitted-model group inference; neural ensembles use 3 init seeds.
- **Stop boundary:** **STOP after A2-S8C.** No new datasets, sealed/reserve scoring, backbone training, new algorithm, manuscript preparation, ICME work, or S8D.
