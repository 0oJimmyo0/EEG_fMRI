# ICME-R14B3 Final Report — Curvature Source, Representation Specificity & Full-Refit Attribution

**Stage:** ICME-R14B3 (`codex/t0-transfer-r11b`). **Starting HEAD:** `21fc8a327235eb3e7716f996a543deec524b834b`.  
**Verification:** **`6/6 PASS`** (`r14b3_curvature_specificity_and_attribution.json`, `wall_s = 918.9`, zero stderr).  
**Status:** Complete; **explicit STOP after R14B3**. No R14C, new datasets, architectures, mitigation search, or manuscript drafting.

---

## 1. Task 1 — Curvature Source Decomposition (`c_D = I_c_A − I_c_C`)

Exact reconstruction matches R14B2 addendum `quad_c` (`<= 1e-13` across all 4 designs). Holm-adjusted `p` across the 4 original curvature tests: `ds003768 B270 = 1.19e-5`, `ds003768 B180 = 0.00823`, `ds002725 B360 = 0.0913`, `ds002725 B180 = 0.152`.

| Design | `c_D` (`F1-C1`) | `I_c_A` (`t_p`) | `I_c_C` (`t_p`) | Key driver |
|---|---:|---:|---:|---|
| **`ds003768 B270`** | **`+0.002322`** (`12/12` pos) | `+0.000722` (`0.066`) | **`-0.001601`** (`0.00013`) | **69% from negative `I_c_C`** (`C1 N3 C = 0.00371` vs `Nhi = 0.00169`) |
| `ds003768 B180` | `+0.001736` (`12/12` pos) | `+0.000825` (`0.138`) | **`-0.000910`** (`0.00012`) | Driven mainly by negative `I_c_C` |
| `ds002725 B360` | `+0.002112` (`5/5` pos) | `+0.001360` (`0.058`) | `-0.000752` (`0.424`) | Mixed (`I_c_A` 64%, `I_c_C` 36%) |
| `ds002725 B180` | `+0.000624` (`4/5` pos) | `+0.000460` (`0.144`) | `-0.000164` (`0.677`) | Small, non-significant |

---

## 2. Task 2 — Representation Specificity (`C2` & `R1 × 5` Seeds)

| Design | `F1 − C1` | `R1_mean − C1` | `C2 − C1` | `F1 − C2` (`h2`) | `F1 − R1_mean` (`h2`) |
|---|---:|---:|---:|---:|---:|
| **`ds003768 B270`** | `+0.002322` (`12/12`) | **`+0.001831`** (`79%`!) | `+0.001188` (`51%`) | `+0.001134` (`0.0017`) | `+0.000491` (`0.0215`) |
| `ds003768 B180` | `+0.001736` (`12/12`) | **`+0.001419`** (`82%`!) | `+0.000536` (`31%`) | `+0.001200` (`0.0562`) | `+0.000316` (`0.312`) |
| `ds002725 B360` | `+0.002112` (`5/5`) | `+0.000890` (`42%`) | `+0.000705` (`33%`) | `+0.001407` (`0.0893`) | `+0.001222` (`0.120`) |
| `ds002725 B180` | `+0.000624` (`4/5`) | `+0.000098` (`16%`) | `-0.001523` (`0/5`) | `+0.002148` (`0.102`) | `+0.000526` (`0.196`) |

*Random CBraMod (`R1_mean`) captures **79–82%** of the `F1 − C1` curvature on `ds003768`. Residual pretraining specificity (`F1 − R1_mean`) is small on `ds003768 B270` (`+0.000491`, `h2 = 0.0215`) and non-significant on the other 3 designs.*

---

## 3. Task 3 — 3-Way Full-Refit Attribution & Erratum to R14B2

Comparing **A (`fixed_eval_only`)**, **B (`fixed_penalty_refit` at original `γ=1` `alpha_actual`)**, and **C (`full_refit_reselect`)**:

| Design | Contrast | `A − B` (refit at *fixed* penalty) | `B − C` (*penalty reselection* only) | `A − C` (total) |
|---|---|---:|---:|---:|
| **`ds003768 B270`** | `D(1)−D(0)` | **`+0.001421`** (`p=0.0067`) | `-0.000830` (`p=0.426`) | `+0.000591` (`p=0.637`) |
| **`ds003768 B270`** | `D(2)−D(1)` | **`+0.005385`** (`p=1.27e-5`) | `+0.000346` (`p=0.716`) | `+0.005730` (`p=3.44e-5`) |
| **`ds003768 B180`** | `D(1)−D(0)` | `-0.000588` (`p=0.260`) | **`+0.005856`** (`p=0.0021`) | `+0.005268` (`p=0.0094`) |
| **`ds003768 B180`** | `D(2)−D(1)` | `+0.002492` (`p=0.068`) | `-0.001284` (`p=0.378`) | `+0.001209` (`p=0.350`) |
| `ds002725 B360` | `D(1)−D(0)` | `+0.001521` (`p=0.490`) | `-0.001852` (`p=0.311`) | `-0.000331` (`p=0.877`) |
| `ds002725 B360` | `D(2)−D(1)` | `+0.002239` (`p=0.308`) | `-0.001881` (`p=0.390`) | `+0.000358` (`p=0.821`) |
| `ds002725 B180` | `D(1)−D(0)` | `+0.002484` (`p=0.557`) | `-0.002006` (`p=0.759`) | `+0.000478` (`p=0.882`) |
| `ds002725 B180` | `D(2)−D(1)` | `+0.004938` (`p=0.082`) | `-0.004273` (`p=0.127`) | `+0.000665` (`p=0.849`) |

### Reporting Erratum to R14B2 (Additive — R14B2 Files Preserved Unchanged)
R14B2 attributed the `ds003768 B270` `full_refit` divergence from `fixed_eval_only` to penalty reselection (`alpha/df` collapse). **R14B3 corrects this claim:** on `ds003768 B270`, **94% of the `D(2)−D(1)` divergence (`+0.005385` of `+0.005730`) arises from refitting `β` on shifted training data even at a *fixed* `γ=1` penalty (`A−B`)**, while penalty reselection (`B−C`) is near zero and non-significant (`+0.000346, p = 0.716`). Conversely, on `ds003768 B180`, penalty reselection (`B−C`) dominates `D(1)−D(0)` (`+0.005856, p = 0.0021`).

---

## 4. Explicit Classifications

1. **Curvature source & participant consistency:** **100% consistent in direction on `ds003768`** (`12/12` positive in both `B270` and `B180`; Holm-4 `1.19e-5` and `0.00823`), driven primarily by **negative `I_c_C`** (`C1 N3 C` > `C1 Nhi C`), not solely by `F1` Arm A.
2. **C1 specificity:** **Not specific to `F1`.** Stronger conventional `C2` (`+0.001188` vs `C1`) and random `R1_mean` (`+0.001831` vs `C1`) both show large positive curvature on `ds003768 B270`.
3. **Pretraining specificity:** **Weak / inconsistent.** `R1_mean` captures `79–82%` of `F1−C1` on `ds003768`; residual `F1−R1_mean` is modest on `B270` (`h2 = 0.0215`) and non-significant on all other 3 designs (`h2 = 0.120–0.312`).
4. **Regularization reselection contribution:** **Budget-dependent.** Negligible on `ds003768 B270` (`A−B` dominates `D(2)−D(1)`), dominant on `ds003768 B180` (`B−C` dominates `D(1)−D(0)`).
5. **Cross-design limitations:** Conditional on fixed training cohorts; within-cohort budgets share participants and are not independent replications; `ds002725` exploratory (`n = 5`, `p_min = 0.0625`).
