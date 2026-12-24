# ICME-R13C Final Report — Retrospective Mechanism Attribution, Decision Stability, and Expanded Independent Replay

**Stage:** ICME-R13C (`codex/t0-transfer-r11b`). **Starting HEAD:** `af6a3fe08853795987d96f8b8199bef0aa4f9266`.  
**Scope:** Strictly **retrospective** analysis of existing frozen ICME-R13B caches and outcomes. Zero modification of R13B artifacts, zero new data/preprocessing/representations, zero R12H worktree access.  
**Status:** Complete; **explicit STOP after ICME-R13C**.

---

## 1. Task 1 — Expanded Truly-Independent Replay (`r13c_task1_expanded_replay_receipt.json`)

**Audit of R13B v1/v2 verifiers:** R13B v1 (`6/10 PASS`, preserved unchanged; failed only absolute `1e-10` closure check vs raw BOLD MSE `~3.8e7–1.4e8`) and v2 (`10/10 PASS`, relative closure `<= 2.95e-15`) spot-checked only `u0 d0 N3 F1` using `r13b_common.fit_and_eval_alloc_core` for CV penalty selection.

**R13C expanded replay (`all_pass = true`):** Uses standalone `sklearn.preprocessing.StandardScaler` + `sklearn.linear_model.Ridge(solver="svd", fit_intercept=True)` + independently implemented 3-fold participant-grouped CV selector and 300-step Arm C effective-df bisection — **zero calls to `p6b1_fitting.py` or `r13b_common.fit_and_eval_alloc_core`**:
- **`ds003768 B270` primary (all `10` universes × `12` draws, `F1/C1`, `N3/N9`, Arms `A/C` = `480` outer fits + `1,440` inner-CV folds):**
  - `max_nmse_diff_vs_r13b = 4.44e-16`
  - `max_alpha_norm_diff_vs_r13b = 2.84e-13`
  - `max_df_diff_vs_r13b = 4.44e-15` (Arm C `max_df_rel_err = 3.29e-16`)
  - Exact replay of `D = +0.0017110163510687855`, `t_p = 0.021956492775692733`, `sf_p = 0.0146484375`, and all 6 Holm-adjusted secondary `p`-values (`stats_match_r13b = true`, `holm_match_r13b = true`).
- **`ds002725 B360` & `B180` canonical `N6` deduplication (`20` `N3` subsets + `2` unique canonical `N6` blocks for `F1/C1` Arms `A/C`):** `all_pass = true`.
- **Worst-case closures across ALL replayed fits (raw MSE max `7.54e8`):**
  - `bias² + scale + corr` closure: `max_abs = 1.07e-06`, **`max_rel = 2.03e-15`**
  - R11 `E[pred²]/V - 2E[y·pred]/V` closure: `max_abs = 2.24e-15`, **`max_rel = 7.00e-16`**
- *Note:* An initial R13C replay attempt (`15500469`) flagged an apparent `0.0206` diff caused solely by NumPy mixed slice+fancy-index axis transposition (`[:, [0, 2], :, 0]`) in the verifier slice; fixed to two-step indexing and verified to `4.44e-16` on job `15500497`.

---

## 2. Task 2 — Exact R11 Prediction-Energy vs Alignment Mechanism

Identity: $\mathrm{NMSE}(\hat{y}) - \mathrm{NMSE}(0) = \underbrace{\mathbb{E}[\hat{y}^2]/V}_{E = E_{\text{mean}} + E_{\text{var}}} - \underbrace{2\mathbb{E}[y\hat{y}]/V}_{A = A_{\text{mean}} + A_{\text{cov}}}$, propagated through `G`, `I (F1-C1)`, and `D = I_A - I_C`:

| Dataset / Budget / Condition | `D` (`t_p`) | `E` (`mean + var`) | `A` (`mean + cov`) | Cancel ratio |
|---|---:|---:|---:|---:|
| **`ds003768 B270` `orig`** | **`+0.001711`** (`0.022`) | **`+0.003191`** (`+0.002361 + +0.000830`) | **`+0.001480`** (`-0.000007 + +0.001487`) | `0.37` |
| `ds003768 B270` `eval_shift_k30` | `+0.002704` (`0.00040`) | `+0.003191` (invariant) | `+0.000487` (`-0.000007 + +0.000495`) | `0.74` |
| `ds003768 B270` `eval_shift_k45` | `+0.003381` (`5.25e-5`) | `+0.003191` (invariant) | `-0.000190` (`-0.000007 + -0.000183`) | `1.00` |
| `ds003768 B270` `full_shift_k30` | `+0.002181` (`0.00012`) | `+0.002106` (`+0.001895 + +0.000211`) | `-0.000075` (`-0.000033 + -0.000042`) | `1.00` |
| `ds003768 B270` `full_shift_k45` | `+0.001039` (`0.0199`) | `+0.001201` (`+0.001116 + +0.000084`) | `+0.000162` (`+0.000346 + -0.000185`) | `0.76` |
| `ds003768 B270` `mismatch_derange` | `+0.003170` (`0.00070`) | `+0.003191` (invariant) | `+0.000021` (`+0.000081 + -0.000060`) | `0.99` |
| **`ds003768 B180` `orig`** | **`-0.000607`** (`0.518`) | **`+0.000884`** (`+0.000582 + +0.000302`) | **`+0.001491`** (`-0.000274 + +0.001765`) | `0.26` |
| **`ds002725 B360` `orig`** (`n=5`) | **`-0.005871`** (`0.154`) | **`+0.004294`** (`+0.001532 + +0.002762`) | **`+0.010165`** (`+0.001369 + +0.008796`) | `0.41` |
| **`ds002725 B180` `orig`** (`n=5`) | **`+0.005404`** (`0.331`) | **`+0.002632`** (`+0.002742 + -0.000110`) | **`-0.002772`** (`+0.001418 + -0.004190`) | `1.00` |

**Key mechanistic insight:** Neither pure energy nor pure alignment tells the whole story:
- **Total energy `E` is positive in every unshifted design**, and on `ds003768 B270` **74% of `E` (`+0.002361` of `+0.003191`) comes from mean/intercept energy**, NOT prediction variance (`+0.000830`).
- **Covariance alignment `A_cov` is simultaneously nonzero and positive** in `ds003768 B270` (`+0.001487`), `ds003768 B180` (`+0.001765`), and `ds002725 B360` (`+0.008796`), collapsing toward `0` under shifted/mismatched controls.
- On `ds003768 B270`, `E` (`+0.003191`) overwhelms `A` (`+0.001480`), giving `D = +0.001711`. On `ds003768 B180`, `A` (`+0.001491`) cancels and exceeds `E` (`+0.000884`), yielding `D = -0.000607`. On `ds002725 B360`, `A` (`+0.010165`) strongly exceeds `E` (`+0.004294`), yielding `D = -0.005871`.

---

## 3. Task 3 — Paired Control Contrasts (`D_orig - D_control`) & Universe/Draw Stability

### 3.1 Paired `D_orig - D_control` (Distinct from Testing `D_control` vs `0`)

| Dataset / Budget | Control | `D_ctrl` (`t_p` / `sf_p`) | `D_orig - D_ctrl` | 95% *t*-CI | `t_p` | Holm *p* | `sf_p` |
|---|---|---:|---:|---|---:|---:|---:|
| `ds003768 B270` | `eval_shift_k30` | `+0.002704` (`0.00040`/`0.00049`) | `-0.000993` | `[-0.002186, +0.000201]` | `0.0943` | `0.295` | `0.101` |
| `ds003768 B270` | `eval_shift_k45` | `+0.003381` (`5.25e-5`/`0.00049`) | `-0.001670` | `[-0.003046, -0.000294]` | `0.0218` | `0.109` | `0.0244` |
| `ds003768 B270` | `full_shift_k30` | `+0.002181` (`0.00012`/`0.00049`) | `-0.000470` | `[-0.001967, +0.001027]` | `0.504` | `0.844` | `0.498` |
| `ds003768 B270` | `full_shift_k45` | `+0.001039` (`0.0199`/`0.0244`) | `+0.000672` | `[-0.001101, +0.002445]` | `0.422` | `0.844` | `0.432` |
| `ds003768 B270` | `mismatch_derange` | `+0.003170` (`0.00070`/`0.00098`) | `-0.001459` | `[-0.003083, +0.000166]` | `0.0738` | `0.295` | `0.0723` |
| `ds003768 B180` | `eval_shift_k15` | `+0.001818` (`0.0974`/`0.063`) | `-0.002425` | `[-0.004546, -0.000305]` | `0.0286` | `0.119` | `0.00342` |
| `ds003768 B180` | `full_shift_k15` | `+0.002215` (`0.0055`/`0.0034`) | `-0.002822` | `[-0.005194, -0.000450]` | `0.0239` | `0.119` | `0.00830` |
| `ds002725 B360` | `eval_shift_k30` | `+0.004844` (`0.133`/`0.125`) | **`-0.010716`** | `[-0.014817, -0.006614]` | `0.00192` | **`0.0173`** | `0.0625` |
| `ds002725 B360` | `eval_shift_k60` | `+0.003120` (`0.440`/`0.438`) | `-0.008991` | `[-0.014350, -0.003633]` | `0.00960` | `0.0768` | `0.0625` |
| `ds002725 B360` | `mismatch_derange` | `+0.007133` (`0.0217`/`0.0625`) | `-0.013004` | `[-0.023555, -0.002453]` | `0.0267` | `0.187` | `0.0625` |

*No equivalence claims are made (no justified equivalence margin).* On `ds003768 B270`, **none** of the 5 `D_orig - D_ctrl` differences survive Holm adjustment (`Holm p = 0.109–0.844`), and the point estimates for 4/5 controls are *larger* than `D_orig`.

### 3.2 `ds003768` Universe & Draw Stability (Dependent Diagnostics)
- **`B270`:** `9/10` LOO universes positive (`min = -0.000294`, `max = +0.005495`, `SD = 0.001554`); `71/120` draws positive (`mean = +0.001711`, `SD = 0.004934`, range `[-0.010030, +0.020975]`).
- **`B180`:** `3/10` positive / `7/10` negative (`min = -0.003446`, `max = +0.003223`, `SD = 0.001935`); `51/120` draws positive (`mean = -0.000607`, `SD = 0.007783`).

---

## 4. Task 4 — Practical Acquisition Consequences (`A, H, C, R100`)

- **Allocation preference & cross-protocol regret:** **`0` sign disagreements** across all 4 readouts and all 4 designs (`G < 0` everywhere → every readout favors **`N3`**, more time per participant over more participants, under fixed budget). Consequently, cross-protocol allocation regret is identically **`0.000000`**.
- **Representation *rankings* by `G` DO flip sharply across readouts:**
  - `ds003768 B270`: `A/H`: `C1 > C2 > F2 > R1 > R2 > F1`; `C`: `C2 > C1 > R1 > R2 > F1 > F2`; `R100`: `C1 > R2 > R1 > F2 > C2 > F1`.
  - `ds002725 B360`: `A/H`: **`F1` #1** (`F1 > F2 > R2 > C1 > C2 > R1`); `C`: **`F1` #6** (`C1 > R1 > R2 > C2 > F2 > F1`); `R100`: **`F1` #6** (`R1 > C1 > R2 > F2 > C2 > F1`).
- **Indifference-threshold sensitivity (`prefer_N3 / indifferent / prefer_N_high` out of 6 reps):**
  - `th = 0.001`: all readouts `6/0/0` across all 4 designs.
  - `th = 0.005` (`ds003768 B270`): `A/H` `4/2/0`, `C` `6/0/0`, `R100` `1/5/0`.
  - `th = 0.005` (`ds002725 B360`): `A/H` `2/4/0`, `C` `0/6/0`, `R100` `0/6/0`.

*Neither readout is ground truth. All R13C findings are retrospective and keep both cohorts strictly separate.*
