# TIL-1R Task C: Synthetic Observability Qualification Report

**Date:** 2026-12-18  
**Pre-Score Freeze:** [TIL_1R_SYNTHETIC_PRE_SCORE_FREEZE.md](TIL_1R_SYNTHETIC_PRE_SCORE_FREEZE.md)  
**Script & Output:** `acmmm/til/diagnostics/til1r_synthetic_qual.py` (`276.4s`, `seeds 0..4`) -> `acmmm-data/til1v-results/til1r_synthetic_qual.json`  
**Status:** **ALL 7 SYNTHETIC REGIMES QUALIFIED** (`M_e = U_e + I_e` exact to `1e-12`).

---

## 1. Oracle & Learned `models_v2` Summary (5-Seed Mean, Unclipped Group-Macro NLL)

| Regime | Oracle ($U_{\text{src}}$ / $I_{\text{src}}$ / $L_I$) | Learned ($U_{\text{src}}$ / $I_{\text{src}}$ / $I_{\text{tgt}}$ / $L_I$) | EMAP $\Delta_{\text{src}}$ | CC Re-Pairing $\Delta_{\text{int}}$ (`unimodal_a` shift) | Outcome |
|---|---|---|---|---|---|
| **1. Unimodal-only** | `0.000` / `0.000` / `0.000` | `-0.006` / `-0.004` / `-0.008` / `+0.004` | `-0.009` | `-0.003` (`0.0`) | **PASS** (zero spurious fusion/interaction) |
| **2. Additive multimodal** | `+0.214` / `0.000` / `0.000` | `+0.147` / `-0.001` / `+0.003` / `-0.003` | `-0.006` | `+0.106` (`0.0`) | **PASS** ($U>0, I\approx 0$, off-support CC shift explained below) |
| **3. Stable XOR** | `0.000` / `+0.351` / `+0.021` | `0.000` / `+0.262` / `+0.267` / `-0.005` | `+0.289` | `+0.638` (`0.0`) | **PASS** (positive control recovered) |
| **4. Interaction reversal** | `0.000` / `+0.351` / `-0.009` | `0.000` / `+0.262` / `-0.982` / **`+1.243`** | `+0.289` | `+0.638` (`0.0`) | **PASS** ($L_I = +1.243$ detected) |
| **5. Marginal degradation** | `0.000` / `+0.373` / `+0.065` | `0.000` / `+0.266` / `-0.151` / **`+0.417`** | `+0.289` | `+0.629` (`0.0`) | **PASS** (marginal `B` noise induces $L_I > 0$) |
| **6. Class-prior shift** | `+0.214` / `0.000` / `0.000` | `+0.147` / `-0.001` / `-0.007` / `+0.006` | `-0.006` | `+0.106` (`0.0`) | **PASS** ($I \approx 0$ invariant to prior shift) |
| **7. Logit miscalibration (`5x`)** | — | `bAcc` diff `0.0`, `macro_f1` diff `0.0` | — | — | **PASS** (Additive NLL `0.327 -> 0.759`, Brier `0.212 -> 0.270`; XOR NLL `0.375 -> 0.610`, Brier `0.234 -> 0.276`) |

---

## 2. Diagnostic Insights
1. **EMAP vs Class-Conditional Re-Pairing:** In Regime 2 (additive), EMAP correctly reports near-zero functional non-additivity (`-0.006`), whereas class-conditional re-pairing increases `int_erm` NLL by `+0.106` because permuting `B` within `(env, Y)` breaks the linear correlation between `A` and `B` given `Y` and creates off-support `(A_i, B_j)` pairs. Thus EMAP is the cleaner test of functional non-additivity, while re-pairing tests joint-support dependence.
2. **Oracle vs Learned Separation:** In Regime 4 (reversal), the oracle knows the target sign flip (`L_I ≈ 0`), whereas the frozen source-trained `int_erm` suffers `I_tgt = -0.982` (`L_I = +1.243`), cleanly isolating environment-induced interaction reversal.
