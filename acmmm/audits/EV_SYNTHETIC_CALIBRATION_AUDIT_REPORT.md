# Evaluation-Validity Synthetic Investigation Report (EV-0 through Step 4B)

**Date:** 2026-12-16 (America/Chicago)  
**Branch / Worktree:** `codex/acmmm-mm11`  
**Status:** **EXECUTED & INDEPENDENTLY REPLAYED** (`NO-GO` on practical calibrated correction; Step 5 `RAVDESS` `NOT RUN`)

---

## 1. Scope & Motivation
- **EV-0 Audit (`8d388cb`):** Traced the MM-4B `xy_both` residualization failure (`mm4b_diagnostics.py`, `mm4a_diagnostics.py`, `mm3a_alignment.py`, `mm3a_evaluation.py`). The ad-hoc MM-4B pure-noise script (`.6558 / .9558`) was not committed, so all EV-1S through Step 4B experiments are purely synthetic mechanism and calibration studies (`0` participant files, `0` private caches, `0` GPUh).
- **Public-code & prior-art check:** No verified public multimedia retrieval pipeline was found using train-only bilateral nuisance residualization (`xy_both`) before held-out pair ranking. Closest work: Winkler/PermCCA (in-sample CCA), Hamdan/Confound-leakage (single-target ML), Gröger/Aristotelian View (CKA scale calibration), Berrett/CPT (conditional independence testing), and NeuroSync-Bench (nuisance-only baselines).

---

## 2. Mechanism & Boundary Conditions (EV-1S, EV-2, Tranche 1)
All synthetic experiments use `3` groups × `44` rows, `p_x = p_y = 40`, nuisance ridge $\lambda = 1.0$, alignment ridge $\alpha = 1.0$, and `20` replicates per condition:

1. **EV-1S (`20` seeds, `d in {40, 8}`, `LOSO 88/44` & `within_20_22`):**
   - Primary `d=40, null, loso_88_44, ridge`: `shared = 0.1052`, `indep = 0.1013`, $\Delta\text{MRR} = +0.0039 \pm 0.0025$ (`13/20` positive, `NOT SUPPORTED IN THIS REGIME`).
   - `d=40, null, within_20_22, ridge`: `shared = 0.7698`, `indep = 0.1696`, $\Delta\text{MRR} = +0.6003 \pm 0.0043$ (`20/20` positive); `svd_ols` is `DEGENERATE` (`rank = 19.0`, `df = 0.0`).
   - `d=8, null, within_20_22`: `ridge` gives `shared = 0.3900`, `indep = 0.1681` ($\Delta\text{MRR} = +0.2220 \pm 0.0059$, `||HM^T|| = 0.8496`), whereas unsaturated `svd_ols` (`df = 11`) gives `shared = 0.1662`, `indep = 0.1619` ($\Delta\text{MRR} = +0.0043 \pm 0.0034$, `||HM^T|| = 1.314e-14`).
   - *(Note: EV-1S's `X`-only `dGeom` cancels by construction; replaced in EV-2/Tranche 1 with strict-upper-triangle correlation of centered `X` and `Y` held-out row Gram matrices.)*
2. **EV-2 Fixed-Gallery Fitting-Size Test (`K = 44` held-out gallery fixed, `d = 40`, `n_fit = 88 vs 20`):**
   - `88`-row parity with EV-1S: `0.000e+00`.
   - `null`: $\Delta\text{MRR}(88) = +0.00393 \pm 0.00247$ vs $\Delta\text{MRR}(20) = +0.37490 \pm 0.00581$ -> **`DeltaMRR(20) - DeltaMRR(88) = +0.37097 ± 0.00617`** (`20/20` positive), accompanied by `lev_mean/max` rising from `2.28 / 4.07` to `34.28 / 58.85` and `tr_res_norm` dropping from `43.29` to `1.73`, while descriptive `DeltaGram` decreased (`+0.28384` -> `+0.23040`).
   - Independent replay: `161` checks, `960` matrices, `max_abs_error = 1.665e-16`.
3. **Tranche 1 Decoupled-Fit Intervention (`q = 8`, `within_20_22`, `null`):**
   - Decoupling only the evaluation-side nuisance coefficient (`B_dec` fit on an independent matched training draw, holding `Z`, eval signals, train residuals, scalers, alignment, and gallery fixed):
     - `ridge`: `orig_excess = +0.22199 ± 0.00588` drops to **`decoupled_excess = -0.00084 ± 0.00235`** (`dec - orig = -0.22283 ± 0.00626`, `20/20` negative), while paired row-Gram geometry remains invariant (`dGram_pre = +0.49492 -> +0.49997`, `dGram_post = +0.46536 -> +0.46443`, `||HM^T|| = 1.039`).
   - Independent replay: `320` checks, `3,840` matrices, `max_abs_error = 1.665e-16`.

---

## 3. Calibration & True-Pair Recovery (Step 4 & Step 4B, `200` Datasets × `199` Resamples, $\alpha = 0.05$)

### 3.1 Step 4 (`exchangeable_iid` vs `grouped_ar1_cond`, `q = 8`, `within_20_22`)
| Regime | Hypothesis | Procedure | Rejections | Rate (`95%` Wilson CI) | Obs MRR | Ref MRR |
|---|---|---|---|---|---|---|
| `exchangeable_iid` | `null` | `naive_post_fit_shuffle` | `200 / 200` | `100.0%` `[98.1, 100.0]%` | `0.3529` | `0.1677` |
| `exchangeable_iid` | `null` | `pre_transform_perm` | `12 / 200` | `6.0%` `[3.5, 10.2]%` | `0.3529` | `0.3534` |
| `exchangeable_iid` | `null` | `cond_oracle` | `10 / 200` | `5.0%` `[2.7, 9.0]%` | `0.3529` | `0.3533` |
| `exchangeable_iid` | `planted` (`pw=0.5`) | `pre_transform_perm` / `cond_oracle` | `200 / 200` | `100.0%` `[98.1, 100.0]%` | `0.5093` | `0.3536 / 0.3535` |
| `grouped_ar1_cond` | `null` | `naive_post_fit_shuffle` | `200 / 200` | `100.0%` `[98.1, 100.0]%` | `0.3731` | `0.1676` |
| `grouped_ar1_cond` | `null` | `pre_transform_perm` | **`157 / 200`** | **`78.5%`** `[72.3, 83.6]%` | `0.3731` | `0.3203` |
| `grouped_ar1_cond` | `null` | `cond_oracle` | `9 / 200` | `4.5%` `[2.4, 8.3]%` | `0.3731` | `0.3717` |
| `grouped_ar1_cond` | `planted` (`pw=0.35`) | `cond_oracle` | `200 / 200` | `100.0%` `[98.1, 100.0]%` | `0.4869` | `0.3739` |

### 3.2 Step 4B Practical Calibration Resampler (`cal_gauss_ar1` on `6` Independent Calibration Groups, Gates `<= 15/200` Null / `>= 160/200` Weak Planted)
| Scenario | Procedure | Rejections | Rate (`95%` Wilson CI) | Obs MRR | Ref MRR | Gate Result |
|---|---|---|---|---|---|---|
| `matched_null` | `cond_oracle` | `12 / 200` | `6.0%` `[3.5, 10.2]%` | `0.3725` | `0.3730` | Pass |
| `matched_null` | `cal_gauss_ar1` | **`18 / 200`** | **`9.0%`** `[5.8, 13.8]%` | `0.3725` | `0.3679` ($\hat{\rho}=0.452$) | **FAIL** ($> 15$) |
| `stress_null` | `cond_oracle` | `8 / 200` | `4.0%` `[2.0, 7.7]%` | `0.3757` | `0.3761` | Pass |
| `stress_null` | `cal_gauss_ar1` | `14 / 200` | `7.0%` `[4.2, 11.4]%` | `0.3757` | `0.3697` ($\hat{\rho}=0.454$) | Pass |
| `weak_planted` (`pw=0.15`) | `cond_oracle` | **`35 / 200`** | **`17.5%`** `[12.9, 23.4]%` | `0.3901` | `0.3719` | **FAIL** ($< 160$) |
| `weak_planted` (`pw=0.15`) | `cal_gauss_ar1` | **`56 / 200`** | **`28.0%`** `[22.2, 34.6]%` | `0.3901` | `0.3671` ($\hat{\rho}=0.452$) | **FAIL** ($< 160$; invalid FPR) |

- **Replay:** Step 4 (`16` checks, `200` datasets, `0.000e+00`); Step 4B (`9` checks, `1,200` p-values, `0.000e+00`).
- **Resources (1 CPU, 0 GPU, 0 downloads):** EV-1S `0.0089` CPUh (`1.9 MiB`); EV-2 `0.0050` CPUh (`19 MiB`); Tranche 1 `0.0058` CPUh (`20 MiB`); Step 4 `0.2497` CPUh (`5.6 MiB`); Step 4B `0.2275` CPUh (`3.4 MiB`).
- **Conclusion:** Stop the practical calibrated-correction claim (`NO-GO` at Step 4B). Bilateral shared-ridge residualization induces a `HM^T != 0` design fingerprint in low-$N_{\text{tr}}$ regimes that inflates null MRR to `~0.372`, defeating naive/exchangeable permutations (`100%` / `78.5%` FPR), anti-conservatively biasing finite-sample `cal_gauss_ar1` (`18/200` on matched null), and compressing weak-signal power to `17.5%` even under the exact oracle.
