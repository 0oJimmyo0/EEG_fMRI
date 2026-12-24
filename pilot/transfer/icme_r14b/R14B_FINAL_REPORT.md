# ICME-R14B Final Report — Controlled Participant Feature-Shift Intervention

**Stage:** ICME-R14B (`codex/t0-transfer-r11b`). **Starting HEAD (verified R14A):** `b0cbf146ff447d73b996825a308b6ebe416e10ea`.  
**Verification:** **`13/13 PASS`** (`r14b_feature_shift_summary.json`, `wall_s = 265.29`, zero stderr).  
**Status:** Complete; **explicit STOP after R14B**. No R14C, manuscript drafting, new architecture, or dataset search.

---

## 1. Intervention & Exact Analytical Verification

$$X_p(\gamma) = X_p - \mu_p + \gamma(\mu_p - \mu_{\text{train}}) + \mu_{\text{train}}, \qquad \gamma \in \{0.0, 0.25, 0.5, 1.0, 1.5, 2.0\}$$

| Dataset / Budget | `gamma=1` parity (`fx` / `fl`) | Max analytical diff (`fixed_eval_only`) | Max deviation diff | Max centered var diff | Max Pearson *r* diff | `full_refit` `gesvd_fb` |
|---|---:|---:|---:|---:|---:|---:|
| `ds003768 B270` | `3.70e-16` / `3.93e-16` | `3.74e-16` | `2.40e-14` | `6.94e-18` | `2.14e-14` | `4` (at `γ=0`) |
| `ds003768 B180` | `3.42e-16` / `3.65e-16` | `3.40e-16` | `1.69e-14` | `6.94e-18` | `3.83e-14` | `0` |
| `ds002725 B360` | `5.77e-16` / `4.44e-16` | `1.11e-15` | `3.02e-14` | `3.47e-18` | `5.04e-15` | `1` (at `γ=0`) |
| `ds002725 B180` | `4.44e-16` / `4.44e-16` | `6.66e-16` | `1.42e-14` | `3.47e-18` | `4.55e-15` | `0` |

*Zero evaluation targets were used for fitting, intervention construction, or selection. Evaluation-participant feature centering is strictly an unlabeled transductive diagnostic.*

---

## 2. Direct Paired `D(γ=1) − D(γ=0)` & Reassigned-Offset Negative Control

| Dataset / Budget | Mode | `D(γ=0)` (`t_p`) | `D(γ=1)` (`t_p`) | `D(γ=2)` (`t_p`) | Paired `D(1) − D(0)` | 95% *t*-CI | `t_p` / `sf_p` | Reassigned-offset `D` (`t_p`) |
|---|---|---:|---:|---:|---:|---|---:|---:|
| **`ds003768 B270`** | `fixed_eval_only` | `-0.000657` (`0.125`) | **`+0.001711`** (`0.022`) | **`+0.008724`** (`5.1e-5`) | **`+0.002368`** | `[+0.001347, +0.003389]` | **`0.00034` / `0.00098`** | **`+0.001623`** (`0.018`) |
| **`ds003768 B270`** | `full_refit` | `-0.000066` (`0.947`) | `+0.001711` (`0.022`) | `+0.002993` (`0.012`) | `+0.001777` | `[-0.001181, +0.004736]` | `0.213` / `0.213` | — |
| `ds003768 B180` | `fixed_eval_only` | `-0.001463` (`0.035`) | `-0.000607` (`0.518`) | `+0.003721` (`0.116`) | `+0.000856` | `[-0.000670, +0.002382]` | `0.243` / `0.249` | `-0.001838` (`0.264`) |
| `ds003768 B180` | `full_refit` | `+0.003805` (`0.073`) | `-0.000607` (`0.518`) | `+0.002513` (`0.199`) | `-0.004412` | `[-0.008965, +0.000142]` | `0.056` / `0.059` | — |
| `ds002725 B360` | `fixed_eval_only` | `-0.006034` (`0.033`) | `-0.005871` (`0.154`) | `-0.001484` (`0.803`) | `+0.000163` | `[-0.004104, +0.004429]` | `0.921` / `1.000` | `-0.004854` (`0.208`) |
| `ds002725 B360` | `full_refit` | `-0.006365` (`0.064`) | `-0.005871` (`0.154`) | `-0.001842` (`0.742`) | `+0.000494` | `[-0.007238, +0.008225]` | `0.868` / `0.938` | — |
| `ds002725 B180` | `fixed_eval_only` | `+0.004080` (`0.508`) | `+0.005404` (`0.331`) | `+0.007976` (`0.175`) | `+0.001324` | `[-0.004591, +0.007238]` | `0.568` / `0.625` | `+0.003565` (`0.565`) |
| `ds002725 B180` | `full_refit` | `+0.004558` (`0.397`) | `+0.005404` (`0.331`) | `+0.007311` (`0.117`) | `+0.000846` | `[-0.004431, +0.006123]` | `0.679` / `0.688` | — |

---

## 3. Separated Task B3 Classifications

1. **Ranking and reporting corrections (R14A):** Completed & verified (`15/15 PASS`). Corrected `desc G` (`argmax`) vs `asc G` (`argmin`) orientations and strict both-readout magnitude threshold (`0.002`: `0, 0, 0, 1`).
2. **Secondary verification completeness (R14A):** All 6 R13B primary-family secondaries + Holm (`max_diff = 0.0`), all 5 `ds003768 B270` controls (`max_diff <= 1.02e-16`), and full leave-one-seed-out `J` verified.
3. **Fixed-model analytical mechanism:** **EXACTLY CONFIRMED (`max_anal_diff <= 1.11e-15`).** On `ds003768 B270`, scaling evaluation participant-mean feature offsets produces a clean, highly significant quadratic shift in `D`: `D(1) - D(0) = +0.002368` (`t_p = 0.00034`, `sf_p = 0.00098`).
4. **Full-refit mechanism sensitivity:** **Confirmed distinct from fixed-model theory.** When training data are also shifted and models refit, `ds003768 B270` grows much more slowly (`D(2) = +0.002993` vs `+0.008724`; `D(1)-D(0) = +0.001777`, `p = 0.213`), and `ds003768 B180` flips sign (`D(1)-D(0) = -0.004412`, `p = 0.056`).
5. **Participant-offset contribution:** **Non-specific energy effect.** Reassigning each evaluation participant's mean offset vector to a derangement partner (`reassigned_offset_eval_only`) on `ds003768 B270` reproduces virtually the same positive `D` (`+0.001623`, `p = 0.018` vs `+0.001711`, `p = 0.022`).
6. **Temporal alignment preservation:** Exact within-participant temporal deviations (`max_dev <= 3.02e-14`), centered prediction variance (`max_var <= 6.94e-18`), and Pearson *r* (`max_r <= 3.83e-14`) remain invariant across all $\gamma$ in `fixed_eval_only`.
7. **Practical predictive implications:** No improvement in deployable prediction is claimed from transductive participant centering or evaluation target centering; deployable *R*² remains negative everywhere.
8. **Cross-dataset consistency & limitations:** `ds003768 B270` shows the strongest fixed-model offset sensitivity (`+0.002368`, `p = 0.00034`), whereas `ds003768 B180` and `ds002725` (`B360/B180`, exploratory `n = 5`, `p_min = 0.0625`) show non-significant paired `D(1) - D(0)`. No causal neurological claims.
