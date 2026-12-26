# A2-S9C Versioned Erratum — Corrections to A2-S9B (`S9` EMAP, RMSE Uncertainty, and `pos_rate`)

**Status:** `A2S9C_ERRATUM_VERIFIED`  
**Date:** 2026-12-25  
**Preserved Historical Artifacts (Unmodified):**
- [A2S9B_FROZEN_PROTOCOL.json](A2S9B_FROZEN_PROTOCOL.json)
- [A2S9B_SCIENTIFIC_REPORT.md](A2S9B_SCIENTIFIC_REPORT.md)
- [a2s9b_experiment.py](a2s9b_experiment.py)
- [A2S9B_SYNTHETIC_RESULTS_RECEIPT.json](receipts/A2S9B_SYNTHETIC_RESULTS_RECEIPT.json)

**Independent Zero-Import Verifier:** [a2s9c_verify.py](a2s9c_verify.py)  
**Gate 1 Receipt:** [A2S9C_GATE1_S9B_CORRECTION_RECEIPT.json](receipts/A2S9C_GATE1_S9B_CORRECTION_RECEIPT.json) (`9/9` checks passed; `9,450` optimizer fits, `0` non-converged, `0` non-finite, max `|grad|_inf = 3.56e-8`).

---

## Erratum 1 — `S9_limited_support_missing_corner` Used Coefficient Deletion Instead of Product-Marginal EMAP

In [a2s9b_experiment.py](a2s9b_experiment.py) (line 138), `S9` is uniformly supported on $\{(-1,1), (1,-1), (1,1)\}$, where $\mathbb{E}[X] = \mathbb{E}[Z] = 1/3 \ne 0$. S9B set `Pf = 1.5*X + 0.2*Z` (coefficient deletion), which equals product-marginal EMAP **only** when $\mathbb{E}[X] = \mathbb{E}[Z] = 0$.

The exact population product-marginal EMAP (verified against Hessel & Lee EMNLP 2020 matrix formula, commit `b14bed3d...`) is:
$$P f(X, Z) = 1.5X + 0.2Z + 0.8\left(\frac{X + Z}{3} - \frac{1}{9}\right).$$

| Estimator | Exact Population $L$ | 50-Rep Mean $L$ (S9B Seed) | Note |
|---|---:|---:|---|
| Coefficient deletion (what S9B reported) | **`+0.057265`** | **`+0.059690`** | Exact match to S9B receipt (`0.059689911...`) |
| **Population product-marginal EMAP (corrected)** | **`+0.048459`** | **`+0.050453`** | Closed-form & official EMAP agree to `<=1e-14` |
| Empirical-reference EMAP (train-split marginals) | — | **`+0.051162`** | Finite-sample marginal estimate |

**Impact:** `S9` still yields a `100%` false-positive `L_EMAP > 0` rate while `T_lin = T_add = 0.0` (exact), so the qualitative conclusion survives, but the exact reported `S9` `L_EMAP` magnitude was overstated by `+0.008806` (population) / `+0.009237` (50-rep mean). Scenarios `S1–S8` all reproduce S9B `L_EMAP` exactly (`max_s1_s8_L_diff = 0.0`) and all `S1–S9` reproduce `T_RES_REG` (`max_s1_s9_T_res_diff = 4.75e-11`).

---

## Erratum 2 — Overstated `T_RES_REG` vs `T_ORD_REG` RMSE Claims Without Paired Uncertainty

S9B claimed `T_RES_REG` "beats `T_ORD_REG` on RMSE in `S3, S7, S8`" based on point estimates alone. Paired bootstrap 95% CIs (`2,000` resamples across the `50` paired reps) show:

| Scenario | `RMSE(T_RES)` | `RMSE(T_ORD)` | `Δ = RES − ORD` | Paired 95% Boot CI | CI Excludes 0? |
|---|---:|---:|---:|---:|:---:|
| `S1_linear_additive` | `8.39e-11` | `0.003674` | `-0.003674` | `[-0.004773, -0.002579]` | **YES (`T_RES` wins)** |
| `S2_nonlinear_additive` | `0.010637` | `0.010545` | `+0.000091` | `[-0.001182, +0.001723]` | NO |
| `S3_useful_int_obscured` | `0.009160` | `0.010850` | `-0.001689` | `[-0.003394, +0.000016]` | NO |
| `S4_spurious_int` | `0.012769` | `0.013331` | `-0.000562` | `[-0.002031, +0.001059]` | NO |
| `S5_reversed_int` | `0.010025` | `0.012930` | `-0.002905` | `[-0.006224, +0.000097]` | NO |
| `S6_overscaled_int` | `0.034271` | `0.032662` | `+0.001608` | `[+0.000106, +0.003541]` | **`T_ORD` wins** |
| `S7_additive_perturb` | `0.007668` | `0.008145` | `-0.000477` | `[-0.001982, +0.000802]` | NO |
| `S8_correlated_rho0p8` | `0.009389` | `0.011200` | `-0.001811` | `[-0.004275, +0.000320]` | NO |
| `S9_missing_corner` | `1.07e-10` | `0.006152` | `-0.006152` | `[-0.008810, -0.003728]` | **YES (`T_RES` wins)** |

---

## Erratum 3 — Positive Point-Estimate Rate (`> 0`) vs Statistical False-Positive Rate (`> 1e-6`)

Under null scenarios (`S1`, `S9`), floating-point solver noise around `0` (`±1e-11`) produced nonzero strict `pos_rate_gt_0` in `T_RES_REG` (`0.18` in `S1`, `0.28` in `S9`), which must **not** be read as false positives:

| Scenario | Method | `P(est > 0)` (raw point sign) | `P(est > 1e-6)` (frozen `alpha_sign_tol`) |
|---|---|---:|---:|
| `S1_linear_additive` | `T_RES_REG` | `0.18` | **`0.00`** |
| `S1_linear_additive` | `T_ORD_REG` | `0.68` | **`0.66`** |
| `S1_linear_additive` | `U_ADD` | `0.74` | **`0.74`** |
| `S9_missing_corner` | `T_RES_REG` | `0.28` | **`0.00`** |
| `S9_missing_corner` | `T_ORD_REG` | `0.50` | **`0.46`** |
| `S9_missing_corner` | `L_EMAP_POP` | `1.00` | **`1.00`** |

---

## Erratum 4 — Restricted-Linear Oracle $T_{\text{lin}}$ vs Unrestricted Additive Population $T_{\text{add}}$

In S9B, `T_ORACLE` fitted linear $\mathcal{A}_{\text{lin}} = \mathrm{span}\{1, X, Z\}$ rather than unrestricted additive $\mathcal{A}_{\text{add}} = \{a(X) + b(Z)\}$:
- **`S2_nonlinear_additive_misspec_space`:** `T_lin_oracle = +0.062610` (200k MC) while **`T_add_unrestricted = 0.0` (exact)** and `L_EMAP_pop = 0.0`.
- **`S9_limited_support_missing_corner`:** Both **`T_lin_oracle = 0.0`** and **`T_add_unrestricted = 0.0`** (exact), because a missing-corner $2\times 2$ support is a 3-edge tree where every observed function is additive.
