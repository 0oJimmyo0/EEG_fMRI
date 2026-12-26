# A2-S9B Scientific Report — Shift-Invariant Regularized Interaction Auditing

**Status:** `A2_S9B_COMPLETE_VERIFIED_STOP_AFTER_A2S9B`  
**Classification:** **`USEFUL_DIAGNOSTIC_WITH_LIMITED_NOVELTY`**  
**Branch / Starting HEAD:** `codex/acmmm-audit` / `65869bbf7e961ba2e8d8ccb67c5c499082b73787`  
**Frozen Protocol:** [A2S9B_FROZEN_PROTOCOL.json](A2S9B_FROZEN_PROTOCOL.json)  
**Verifier & Results Receipt:** [a2s9b_experiment.py](a2s9b_experiment.py) / [A2S9B_SYNTHETIC_RESULTS_RECEIPT.json](receipts/A2S9B_SYNTHETIC_RESULTS_RECEIPT.json) (`7/7` mathematical identity checks passed; `9` scenarios × `50` paired reps; zero private data access, `0` GPU-hours).

---

## 1. Gate 0 — S9A Clarification (Independently Verified)

Both representations differ by $0.6X \in \mathrm{span}\{1, X, Z\}$ and therefore yield **identical** population $T$:

| Predictor | $L$ | $U$ | $V$ | $T(a=0)$ | $T(a=0.23)$ |
|---|---:|---:|---:|---:|---:|
| $f = 1.4X + XZ$ (prior prompt) | **`+0.015492`** | **`-0.032747`** | **`+0.026221`** | **`-0.009696`** | **`+0.040238`** |
| $f = 2.0X + XZ$ (S9A evaluated) | **`+0.041003`** | **`-0.111746`** | **`-0.052777`** | **`-0.009696`** | **`+0.040238`** |

Original A2-S9A records are preserved unchanged.

---

## 2. Gate 1 & Gate 2 — Candidate Method, Novelty, and Theory

Given fixed logits $f$, additive linear space $\mathcal{A}$, and linear idempotent projection $P : \mathcal{F} \to \mathcal{A}$:
$$h_f = f - Pf, \quad \hat a_0 = \arg\min_{a\in\mathcal{A}} [R_{\text{train}}(a) + \lambda\Omega(a)], \quad \hat a_h = \arg\min_{a\in\mathcal{A}} [R_{\text{train}}(h_f + a) + \lambda\Omega(a)],$$
$$\hat T_{\text{RES}} = R_{\text{eval}}(\hat a_0) - R_{\text{eval}}(h_f + \hat a_h).$$

**Exact overlaps with prior work (do NOT claim as novel):**
- **Residualization / partialling-out** (Robinson 1988; partially linear / DML logistic models): projecting out $Pf$ before refitting $\mathcal{A}$.
- **Functional ANOVA purification** (Hooker 2007; Lengerich et al. AISTATS 2020): defining pure interaction residuals $h_f = f - Pf$.
- **Hierarchical GAMs (`mgcv`, `select=TRUE`) & offset GLMs** (McCullagh & Nelder 1989): penalized additive refitting with fixed offset $h_f$.
- **Non-nested model comparison** (Vuong 1989): comparing $a_0$ versus $h_f + a_h$ is **generally non-nested**; standard $\chi^2$ LRT p-values do **not** apply!

**Proven theoretical properties (verified in [A2S9B_SYNTHETIC_RESULTS_RECEIPT.json](receipts/A2S9B_SYNTHETIC_RESULTS_RECEIPT.json)):**
1. **Exact shift invariance under regularization ($\lambda > 0$):** Because $P$ is linear & idempotent ($P(a_0) = a_0$), $h_{f+a_0} = h_f$ identically! Verified: **`t_res_shift_err = 1.11e-16`**, whereas ordinary regularized offset **`t_ord_shift_err = 0.0466`**!
2. **Exact zero on additive predictors ($f \in \mathcal{A}$):** $h_f = 0 \implies \hat a_h = \hat a_0 \implies \hat T_{\text{RES}} \equiv 0.0$ even with $\lambda > 0$. Verified: **`t_res = 0.0`**, whereas **`t_ord = -0.1447`**!
3. **Unregularized equivalence ($\lambda = 0$):** $\hat T_{\text{RES}} = \hat T_{\text{ORD}} = T_{\text{S9A}}$ (`diff = 5.55e-17`).
4. **Projection dependence under regularization ($\lambda > 0$):** Under correlated modalities ($\rho=0.8$), product-marginal vs joint-$L_2$ projection shift regularized $T$ by **`0.00191`**.
5. **Misspecification failure mode (proved empirically in `S2`):** If $\mathcal{A}$ cannot represent nonlinear *additive* effects in $f$ (e.g., $X^2 - 1$), **both** $\hat T_{\text{ORD}}$ and $\hat T_{\text{RES}}$ falsely report `+0.06` "interaction utility" while `L_EMAP = 0.0000`!

---

## 3. Gate 3 — Controlled Synthetic Benchmark (`9` Scenarios × `50` Paired Reps)

Independent train (`250`), val (`250`), eval (`1000`); matched tuning budget over $\lambda \in \{0, 10^{-4}, \dots, 10\}$; train-only linear $L_2$ projection $P$:

| Scenario | `ORACLE` | `L_EMAP` | `U_ADD` | `T_ORD_REG` | `T_RES_REG` | `T_RES` RMSE |
|---|---:|---:|---:|---:|---:|---:|
| `S1_linear_additive_truth_and_pred` | `0.0000` | `0.0000` | `+0.0030` (`74%`+) | `+0.0018` (`68%`+) | **`-0.0000`** | **`3.8e-11`** |
| `S2_nonlinear_additive_misspec_space` | `+0.0624` | `0.0000` | `+0.0644` | `+0.0623` | `+0.0595` | `0.0106` |
| `S3_useful_int_obscured_by_add_error` | `+0.0357` | `+0.0613` | `-0.1738` | `+0.0338` | **`+0.0353`** | **`0.0092`** |
| `S4_spurious_interaction` | `-0.0495` | `-0.0506` | `-0.0444` | `-0.0468` | **`-0.0496`** | `0.0128` |
| `S5_reversed_interaction` | `-0.1303` | `-0.1316` | `-0.1270` | `-0.1301` | `-0.1366` | `0.0100` |
| `S6_overscaled_interaction` | `-0.1567` | `-0.1727` | `-0.1676` | `-0.1609` | `-0.1639` | `0.0343` |
| `S7_additive_perturbation_invariance` | `+0.0299` | `+0.0522` | `-1.0635` | `+0.0280` | **`+0.0286`** | **`0.0077`** |
| `S8_correlated_modalities_rho0p8` | `+0.0349` | `+0.0655` | `-0.0017` | `+0.0338` | **`+0.0358`** | **`0.0094`** |
| `S9_limited_support_missing_corner` | `0.0000` | `+0.0597` (`100%`+) | `-0.1132` | `-0.0007` (`48%`+) | **`-0.0000`** | **`1.4e-10`** |

**Core takeaways:**
- **`T_RES_REG` decisively fixes finite-sample regularization leakage & support artifacts:** exact zero in `S1` (`rmse 3.8e-11` vs `T_ORD 0.0037`) and `S9` (`rmse 1.4e-10` vs **`L_EMAP` false positive `+0.0597`, `100%` positive rate**!).
- **Highest accuracy on obscured/perturbed/correlated useful interactions (`S3, S7, S8`):** beats `T_ORD_REG` on RMSE in all three and avoids `U_ADD`'s sign reversals (`-0.1738`, `-1.0635`, `-0.0017`).
- **Critical negative result (`S2`):** When $\mathcal{A}$ is misspecified relative to nonlinear main effects, `T_RES_REG` **cannot** distinguish nonlinear additive effects from true cross-modal interactions.

---

## 4. Gate 4 — Real-Data Feasibility Audit (Public Schema Inspection Only)

- **Saved S8B `.npz` logits (`y_eval, g_eval, {NL_ADD,MIF}_{init*,ENS3}`) suffice for:** `U_ADD`, `J/KL`, and calibration — **NOT** for `T_ORD_REG`, `T_RES_REG`, or `L_EMAP`.
- **`T_ORD_REG` / `T_RES_REG` require:** reconstructing train-only PCA coordinates `(Z1, Z2)` from the frozen manifest (no neural retraining needed).
- **`L_EMAP` requires:** deterministic neural refits (as in A2-S8C Gate 4) to evaluate cross-modal pairs `(z1_i, z2_j)`.
- **Future protocol guardrails (NOT executed here):**
  1. **Nonlinear additive control (`NL_ADD`):** Always audit `NL_ADD` alongside `MIF` — if `T_RES_REG(NL_ADD)` is nonzero in linear $\mathcal{A}$, that directly flags `S2` misspecification!
  2. **Small outer-fold group count (`HAR G=21`):** Use pooled group-level paired CIs across outer folds with explicit overlap caveats (never $\chi^2$ LRT p-values!).
  3. **Strict separation:** Fit projection $P$ and nuisance models $\hat a_0, \hat a_h$ via group-disjoint cross-fitting strictly inside held-out data.

---

## 5. Verdict & Reviewer Risk Assessment

- **Classification:** **`USEFUL_DIAGNOSTIC_WITH_LIMITED_NOVELTY`**
- **ACM MM competitiveness:** Strong as a **practical, rigorously verified auditing toolkit & empirical discovery paper** (combining S7F-R synthetic crossover, S8B/C real-data null/regularization/ensemble findings, `L` vs `U` vs `T_RES` separation, and exact `J/KL` ensemble decomposition). Weak if over-sold as a novel mathematical theorem.
- **Strongest reviewer objections:** (1) Residualizing $h_f = f - Pf$ before offset GLM fitting combines well-known tools (Robinson/functional ANOVA/offset GLM); (2) In `S2`, misspecified $\mathcal{A}$ turns nonlinear main effects into fake interaction utility — real-world neural models (`MIF`, `NL_ADD`) must be audited with matched-capacity additive baselines or explicit `NL_ADD` negative controls.

**Explicit STOP after A2-S9B.** No real-data access, sealed scoring, new neural training, manuscript preparation, ICME, or Paper B work executed.
