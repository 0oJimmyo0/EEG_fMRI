# ICME-R13B Final Report — Prospective External Scientific Validation of Readout-Dependent Supervision Allocation

**Stage:** ICME-R13B (`codex/t0-transfer-r11b`). **Starting HEAD:** `6f0f5b3c2291122a66e8a4b69a81c62f3fb22ba2`.  
**Pre-outcome freeze commit (pushed BEFORE any real target access):** `3bf8b2347f6fe49b82335025016abe02d307c1ad`.  
**Read-only R12G reference:** `f2b946698dbbae72943090e103f6dae51f090f07` (`NO_QUALIFIED_PRIMARY_PROSPECTIVE_DIAGNOSTIC`). `R12GDiagnosticInterface` remains deliberately **unbound**.  
**Independent verification:** Original v1 verifier `r13b_verify_final.py` **6/10 PASS** (preserved unchanged; failed only the absolute `1e-10` closure check because raw DiFuMo-64 residualized BOLD MSE is `~3.8e7–1.4e8`, where IEEE-754 float64 rounding floor is `~3e-8`). Additive v2 verifier `r13b_verify_final_v2.py` **10/10 PASS** (`max_rel_closure = 2.95e-15`, `sklearn` Ridge replay `max_nmse_diff <= 1e-10`).  
**Status:** Complete; **explicit STOP after ICME-R13B**. No R14, manuscript drafting, additional datasets, or new methodological searches.

---

## 1. Executive Summary Across All Designs

| Dataset | Budget | Role | `n_train / n_eval` | Primary Contrast `D = I_A(F1-C1) - I_C(F1-C1)` | 95% *t*-CI | *t* (*df*) | Two-sided *p* | Exact sign-flip *p* | Direction |
|---|---|---|---:|---:|---|---:|---:|---:|---|
| `ds003768` | `B270` | **Prospective primary** | `10 / 12` | **`+0.001711`** | `[+0.000298, +0.003124]` | `+2.666` (`11`) | **`0.02196`** | **`0.01465`** | `9/12` positive, LOO `12/12` |
| `ds003768` | `B180` | Sensitivity (partial overlap) | `10 / 12` | **`-0.000607`** | `[-0.002606, +0.001392]` | `-0.668` (`11`) | `0.5178` | `0.6084` | `6/12` negative |
| `ds002725` | `B360` | Exploratory (`p_min=0.0625`) | `6 / 5` | **`-0.005871`** | — | — | `0.1542` | `0.0625` | `5/5` negative |
| `ds002725` | `B180` | Exploratory (`p_min=0.0625`) | `6 / 5` | **`+0.005404`** | — | — | `0.3314` | `0.3125` | `4/5` positive |

*Both datasets are kept strictly separate and never pooled. Participant-level inference is conditional on the observed training cohort and frozen allocation design.*

---

## 2. `ds003768` Prospective Primary (`B270`, `n_eval = 12`)

### 2.1 Primary Contrast & Holm-Adjusted Secondary Family (6 contrasts)

| Contrast | Mean | 95% *t*-CI | *t* (`11`) | Two-sided *p* | Holm *p* | Sign-flip *p* | Neg / 12 | LOO same-sign |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **`D = I_A(F1-C1) - I_C(F1-C1)`** (primary) | **`+0.001711`** | `[+0.000298, +0.003124]` | `+2.666` | **`0.02196`** | — | **`0.01465`** | `3/12` | `12/12` |
| `I_A(F1 vs C1)` | `+0.001946` | `[+0.000726, +0.003166]` | `+3.510` | `0.00488` | **`0.02928`** | `0.001465` | `1/12` | `12/12` |
| `I_C(F1 vs C1)` | `+0.000235` | `[-0.001223, +0.001693]` | `+0.355` | `0.7294` | `1.0000` | `0.7271` | `5/12` | `10/12` |
| `I_A(F2 vs C1)` | `+0.000704` | `[-0.000109, +0.001516]` | `+1.907` | `0.08302` | `0.2491` | `0.0791` | `5/12` | `12/12` |
| `I_A(F1 vs C2)` | `+0.001263` | `[-0.000068, +0.002594]` | `+2.088` | `0.06081` | `0.2432` | `0.05518` | `3/12` | `12/12` |
| `J_A(F1 vs R1 mean)` | `+0.001143` | `[+0.000088, +0.002198]` | `+2.384` | `0.03627` | `0.1813` | `0.03418` | `3/12` | `12/12` |
| `J_A(F2 vs R2 mean)` | `-0.000721` | `[-0.003425, +0.001984]` | `-0.586` | `0.5695` | `1.0000` | `0.6777` | `11/12` | `12/12` |

Bootstrap 95% CI (`10,000` replicates, seed `20261223`) for primary `D`: **`[+0.000536, +0.002982]`** (`median = +0.001033`, `SD = 0.002223`, `min = -0.001349`, `max = +0.005565`).

**Seed-specific `J` values (`ds003768 B270`):**
- `F1 vs R1` (Arm A): seed `11`: `+0.001184`, `23`: `+0.001107`, `47`: `+0.000998`, `89`: `+0.000720`, `137`: `+0.001704` (all 5 positive).
- `F1 vs R1` (Arm C): seed `11`: `-0.000176`, `23`: `+0.000156`, `47`: `+0.000091`, `89`: `+0.000160`, `137`: `+0.000135` (near zero).
- `F2 vs R2` (Arm A): seed `11`: `+0.000089`, `23`: `-0.002633`, `47`: `-0.000167`, `89`: `-0.000559`, `137`: `-0.000332`.
- `F2 vs R2` (Arm C): seed `11`: `-0.000194`, `23`: `+0.000033`, `47`: `+0.000558`, `89`: `-0.000047`, `137`: `+0.000142`.

### 2.2 Exact Interaction Decomposition (`F1 vs C1`, `N3 - N9`)

| Readout | `I_nmse` | `bias²` | `scale` | `corr` | `pred_var / ref` | `Pearson r` |
|---|---:|---:|---:|---:|---:|---:|
| `A` | `+0.001946` | `+0.001168` | `+0.001643` | `-0.000865` | `+0.000387` | `-0.008069` |
| `C` (`rho=0.01`) | `+0.000235` | `-0.001200` | `+0.012794` | `-0.011359` | `-0.000443` | `-0.004788` |
| `H` (11-pt) | `+0.002168` | `+0.001360` | `+0.001094` | `-0.000286` | `+0.000435` | `-0.007084` |
| `R100` | `+0.001740` | `+0.000538` | `+0.002538` | `-0.001335` | `+0.000394` | `-0.005573` |

In Arm C, huge `scale` (`+0.012794`) and `corr` (`-0.011359`) contributions nearly cancel, yielding `I_C = +0.000235`. In Arm A, `bias²` (`+0.001168`) and `scale` (`+0.001643`) dominate over `corr` (`-0.000865`).

### 2.3 Controls (`ds003768 B270`, Core Representations)

| Condition | `D` mean | *t*-test *p* | `I_A` | `I_C` | `pv(F1,A,N3)` | `pv(F1,C,N3)` | `r(F1,A,N3)` | `r(F1,C,N3)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`orig`** | **`+0.001711`** | `0.02196` | `+0.001946` | `+0.000235` | `1.806e-03` | `9.222e-04` | `+0.0907` | `+0.0913` |
| `eval_shift_k30` (`63.0 s`) | **`+0.002704`** | `0.00040` | `+0.001525` | `-0.001179` | `1.806e-03` | `9.222e-04` | `-0.0098` | `-0.0102` |
| `eval_shift_k45` (`94.5 s`) | **`+0.003381`** | `5.25e-05` | `+0.001408` | `-0.001973` | `1.806e-03` | `9.222e-04` | `-0.0079` | `-0.0080` |
| `full_shift_k30` (`63.0 s`) | **`+0.002181`** | `0.00012` | `+0.000028` | `-0.002152` | `9.603e-05` | `3.947e-04` | `-0.0002` | `-0.0001` |
| `full_shift_k45` (`94.5 s`) | **`+0.001039`** | `0.01993` | `-0.000438` | `-0.001478` | `1.831e-04` | `4.020e-04` | `+0.0069` | `+0.0047` |
| `mismatch_derange` | **`+0.003170`** | `0.00070` | `+0.001590` | `-0.001580` | `1.806e-03` | `9.222e-04` | `+0.0004` | `+0.0002` |

**Critical negative finding:** Every single time-shifted and participant-mismatched control reproduces a **statistically significant positive `D`** (`+0.00104` to `+0.00338`, `p = 5.25e-5` to `0.0199`) — *larger* than unshifted `orig` on 4 of 5 controls — even though Pearson *r* collapses to `~0` (`-0.010` to `+0.007`). Evaluation-only shifts preserve prediction energy identically (`1.806e-3` in Arm A, `9.222e-4` in Arm C), whereas full train+eval refits shrink prediction energy by `~10×` in Arm A (`~1e-4`) and `~2.3×` in Arm C (`~4e-4`) yet still yield significant positive `D`.

### 2.4 Absolute Predictive Usefulness (`ds003768 B270`, `orig`)

- All representations exhibit positive Pearson *r* (`C1`: `+0.087` to `+0.096`; `C2`: `+0.091` to `+0.096`; `F1`: `+0.091` to `+0.101`; `F2`: `+0.062` to `+0.067`) and consistently outperform `train_mean` (`nmse_minus_train_mean = -0.0015` to `-0.0061`).
- **However**, evaluation *R*² is **negative across every single representation, arm, and readout** (`-0.0119` to `-0.0273`), and relative to the `zero` predictor only `N3` Arm C/R100 fits modestly improve (`F1 N3 C`: `dZ = -0.0026`; `C1 N3 C`: `dZ = -0.0015`; `F2 N3 C`: `dZ = -0.0010`). Every `N9` fit is strictly worse than `zero` (`dZ = +0.0029` to `+0.0065`).

---

## 3. `ds003768 B180` Sensitivity (`n_eval = 12`, Partial Allocation Overlap)

- **Primary `D = -0.000607`** (`95% t-CI [-0.002606, +0.001392]`, `t = -0.668`, `p = 0.5178`, exact sign-flip `p = 0.6084`, `6/12` negative).
- All 6 Holm-adjusted secondary contrasts are non-significant (`Holm p = 1.000` for every contrast: `I_A(F1-C1) = -0.001291`, `I_C(F1-C1) = -0.000684`, `I_A(F2-C1) = -0.000472`, `I_A(F1-C2) = -0.000246`, `J_A(F1-R1) = +0.000125`, `J_A(F2-R2) = -0.000711`).
- The significant positive `D` observed at `B270` **does not persist** at `B180`.

---

## 4. `ds002725` Exploratory Extension (`n_eval = 5`, `p_min = 0.0625`)

*Strictly exploratory; `N9` infeasible; `2` deduplicated canonical `N6` blocks vs `20` `N3` subsets (`N3 - N6` gain definitions); 55-column / rank-53 task nuisance preserved. Cross-participant stimulus-aligned and leave-one-complete-trial controls are infeasible (pseudo-randomized trial order, `code 768` max diff `67.573 s`, `0`-frame common support).*

| Contrast | `B360` mean | `B360` `sf_p` | `B360` neg/5 | `B180` mean | `B180` `sf_p` | `B180` neg/5 |
|---|---:|---:|---:|---:|---:|---:|
| `D_A_minus_C_F1_vs_C1` | `-0.005871` | `0.0625` | `5/5` | `+0.005404` | `0.3125` | `1/5` |
| `I_A_F1_vs_C1` | `-0.004060` | `0.1250` | `4/5` | `+0.008212` | `0.3750` | `2/5` |
| `I_C_F1_vs_C1` | `+0.001812` | `0.3750` | `2/5` | `+0.002808` | `0.3750` | `2/5` |
| `I_H_F1_vs_C1` | `-0.003499` | `0.1250` | `4/5` | `+0.007623` | `0.3750` | `2/5` |
| `I_R100_F1_vs_C1` | `+0.002227` | `0.1875` | `1/5` | `+0.004934` | `0.4375` | `2/5` |
| `J_A_F1_vs_R1_mean` | `-0.005887` | `0.0625` | `5/5` | `+0.012627` | `0.0625` | `0/5` |
| `J_A_F2_vs_R2_mean` | `-0.003333` | `0.2500` | `3/5` | `+0.002338` | `0.6875` | `2/5` |

- **`ds002725 B360` controls:** All 4 leave-one-segment-out folds (`4×30` frames) preserve negative `D` (`-0.00357` to `-0.00861`), whereas `eval_shift_k30` (`+0.00484`), `eval_shift_k60` (`+0.00312`), `full_shift_k30` (`+0.00035`), `full_shift_k60` (`+0.00167`), and `mismatch_derange` (`+0.00713`) all flip positive.
- **`ds002725 B180` flips sign completely** (`D = +0.005404`, `I_A = +0.008212`, `J_A(F1 vs R1) = +0.012627` with `0/5` negative).
- Absolute predictive metrics: `NMSE ~ 2.00` (`B360`) to `2.07–2.09` (`B180`), positive Pearson *r* (`+0.035` to `+0.079`), negative *R*² (`-0.0016` to `-0.0373`).

---

## 5. Separated Conclusions Across the 8 Required Dimensions

1. **Prospective primary readout dependence:** **Supported statistically on `ds003768 B270`**, where `D = +0.001711` (`t = 2.666`, `p = 0.02196`, exact sign-flip `p = 0.01465`, `12/12` LOO same-sign). However, `D` measures readout-protocol dependence and cannot separate adaptive penalty selection from achieved regularization complexity.
2. **Interaction sign reversal:** **Not observed on `ds003768 B270`** (`I_A = +0.001946` vs `I_C = +0.000235`, both positive). An exploratory sign reversal appears on `ds002725 B360` (`I_A = -0.004060` vs `I_C = +0.001812`, `n = 5`, `p_min = 0.0625`), but disappears at `B180` (`I_A = +0.008212` vs `I_C = +0.002808`).
3. **Absolute predictive usefulness:** **Very weak / negative *R*².** All models show small positive Pearson *r* (`~0.04–0.10`) and beat `train_mean` on `ds003768`, yet evaluation *R*² is negative everywhere and every `N9` fit is worse than predicting `zero`.
4. **Prediction-energy versus alignment contributions:** **Dominated by prediction-energy/variance and regularization-scale mechanics.** Exact closure holds to `<= 2.95e-15` relative error. In Arm C on `ds003768 B270`, large `scale` (`+0.0128`) and `corr` (`-0.0114`) terms nearly cancel; in Arm A, `bias² + scale` dominate.
5. **Temporal specificity:** **NOT established (directly contradicted on `ds003768 B270`).** Every shifted (`eval_shift_k30/k45`, `full_shift_k30/k45`) and participant-mismatched control reproduces significant positive `D` (`+0.00104` to `+0.00338`, `p <= 0.0199`) despite near-zero correlation (`r ~ 0`).
6. **Pretraining attribution:** **No Holm-supported or universal pretraining advantage.** On `ds003768 B270`, `J_A(F1 vs R1 mean) = +0.001143` (unadjusted `p = 0.0363`, Holm `p = 0.1813`) and `J_A(F2 vs R2 mean) = -0.000721` (Holm `p = 1.000`). On `ds002725`, `J_A(F1 vs R1 mean)` flips from `-0.005887` (`B360`) to `+0.012627` (`B180`).
7. **Budget sensitivity:** **Strongly budget-sensitive.** Both cohorts lose or invert their primary `D` sign when reduced to `B180` (`ds003768`: `+0.001711 -> -0.000607`; `ds002725`: `-0.005871 -> +0.005404`).
8. **Exploratory music-cohort evidence:** **Exploratory only, inconclusive, and non-stimulus-matched.** `ds002725` (`n = 5`, `p_min = 0.0625`) cannot support confirmatory claims or cross-participant stimulus-specific alignment.

## 6. Prohibited Claims

- No causal mediation claims.
- No universal pretraining superiority claims.
- No validated R12G diagnostic claims (`R12GDiagnosticInterface` remains unbound).
- No claims of temporal specificity for `D` on `ds003768 B270`.
- No pooling of `ds003768` and `ds002725`.
