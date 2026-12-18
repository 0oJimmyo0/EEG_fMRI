# TIL-1R Task C: Synthetic Observability Pre-Score Freeze

**Date:** 2026-12-18  
**Status:** Frozen prior to executing `til1r_synthetic_qual.py`.

---

## 1. Frozen Simulation Design
- **Sample Sizes & 4-Way Group Disjointness (`TILDatasetBundleV2`):**
  - `source_train`: `600` obs (`30` groups × `20` obs); `source_select`: `300` obs (`15` groups × `20` obs); `source_assess`: `300` obs (`15` groups × `20` obs); `target_assess`: `300` obs (`15` groups × `20` obs).
  - Features: `d_a = 4`, `d_b = 4`, `A[:, 0], B[:, 0] ~ N(0, 1)` (signal coordinates), remaining 3 coordinates i.i.d. `N(0, 0.5^2)` nuisance.
  - Seeds: `0..4` (`5` seeds per regime).
- **Model Settings (`models_v2.py`):** `hidden_dim=64`, `epochs=80`, `lr=1e-3`, `weight_decay=1e-3`, `capacity_tol=0.05`, `run_emap=True` (`<= 300` obs).
- **Analytic Oracle Predictors (for Regimes 1–6) & Fixed Logit Fixture (Regime 7):**
  - `uni_oracle`: Bayes-optimal log-odds using `A` alone (or `B` alone).
  - `add_oracle`: Bayes-optimal additive log-odds `logit_A(a) + logit_B(b)` (best additive rule).
  - `int_oracle`: Exact conditional log-odds `log P(Y=1|a,b)/P(Y=0|a,b)` from the true DGP.

---

## 2. Seven Required Regimes & Expected Outcomes

| # | Regime | Conditional Label Mechanism `logit P(Y=1 | A, B, env)` | Expected Oracle Signature | Expected Learned `models_v2` Behavior |
|---|---|---|---|---|---|
| **1** | **Unimodal-only** | `2.5 * a0` (both `src` & `tgt`; `B` pure noise) | `U_e ≈ 0`, `I_e ≈ 0`, `M_e ≈ 0` (`tol <= 0.02`) | `U_e <= 0.02`, `I_e <= 0.02`, `L_I ≈ 0` |
| **2** | **Additive multimodal** | `2.0 * a0 + 2.0 * b0` (both `src` & `tgt`) | `U_e >= 0.15`, `I_e ≈ 0`, `M_e = U_e` | `U_e >= 0.10`, `I_e <= 0.02` |
| **3** | **Stable XOR interaction** | `3.5 * tanh(2.5 * a0 * b0)` (both `src` & `tgt`) | `U_e ≈ 0`, `I_src >= 0.25`, `I_tgt >= 0.25`, `L_I ≈ 0` | `I_src >= 0.20`, `I_tgt >= 0.20`, `EMAP_src >= 0.15` |
| **4** | **Interaction reversal** | `src`: `+3.5 * tanh(2.5 * a0 * b0)`; `tgt`: `-3.5 * tanh(2.5 * a0 * b0)` | `I_src >= 0.25`, `I_tgt < 0`, `L_I >= 0.50` | `I_src >= 0.20`, `I_tgt < 0`, `L_I >= 0.40` |
| **5** | **Marginal modality degradation** | Same `3.5 * tanh(2.5 * a0 * b0)` on `src` & `tgt`, but `tgt` adds `N(0, 1.5^2)` noise to `B` | `I_src >= 0.25`, `I_tgt < I_src` (`L_I > 0`) due to marginal `B` noise | `I_src >= 0.20`, `I_tgt < I_src` |
| **6** | **Class-prior shift** | `2.0 * a0 + 2.0 * b0 + offset_e` (`offset_src = 0.0`, `offset_tgt = +1.8`) | `I_e ≈ 0`, `U_e > 0`, class-balanced NLL stable | `I_e <= 0.02`, `M_e = U_e + I_e` exact |
| **7** | **Logit miscalibration (fixed rankings)** | Base `add` & `int` logits on `tgt` scaled by `alpha = 5.0` (preserving `argmax` & rankings) | `bAcc` unchanged (`diff = 0.0`), unclipped NLL increases, `T_sel` vs `alpha` | Identical `bAcc` / `macro_f1`, shifted unclipped NLL & Brier |
