# PB-B3A Report — Physical Predictive Evidence Identification

**Classification:** `RETROSPECTIVE_DEVELOPMENT_ON_EXPOSED_WORKERS` (OpenPack v1.0.0, DOI `10.5281/zenodo.8145223`, commit `0485a97c508c74018320dfc3eb90a1b6bc2d7d54`).  
**Freeze commit:** `8c9089e0d9da5fedef6fc8dfc52774a9ebc85fce` (before any scoring). All prior stages (PB-B2C `984f1766...`, PB-B2B, R2 V3, Direction A `ARCHIVED_PAUSED`) preserved untouched.  
**Errata:** [CMJ_PBB3A_B2C_ERRATA.json](CMJ_PBB3A_B2C_ERRATA.json) (`ERR-B3A-01` nested cross-fitting leakage, `ERR-B3A-02` `700→700` null separation, `ERR-B3A-03` raw `op1hz` slot overlap audit).  
**Access boundary:** ONLY S1 visual (`U0101/0102/0104`) and exposed U02 (`U0206/0208/0209`). Zero target-label fitting, anchors, IMU-only, sealed workers, downloads, installations, or neural training.

---

## 1. Explicit Mechanism Verdicts

| Axis | Verdict | Core Evidence |
|---|---|---|
| **`EVENT_SPECIFIC_VISUAL_EVIDENCE`** | **`WEAK_TINY_LL_ONLY_NO_TOP1`** | `regC` inf shuffle (`5×1000`, `98.9%` movable): `LL 1.5329 vs 1.5336 (p=0.0060)`, **`Top-1 0.8503 vs 0.8503 (p=1.0000)`**; `regB` inf shuffle `LL p=0.2138` n.s. |
| **`INTERCEPT_OR_CALIBRATION_EXPLANATION`** | **`PARTIALLY_EXPLAINS_NO_HISTORY_GAIN`** | `prior_hist_resid` (**zero visual**) hits `Top-1=0.8498` and **beats** `MRR=0.8884` vs `visual_residual_F0` `0.8767`. `prior_vis_no_int` ≡ `prior_vis_with_int` (`0.8503`). |
| **`TIE_DEPENDENCE`** | **`COMPLETE_100PCT_TIE_DEPENDENT`** | **`50/50` corrected predictions are on `prior_top_tie` (`n=67`)**; `prior_unique_max` (`n=1850`) is **`+0 / -0` (`dT1=0.0000`)**. |
| **`WORKER_DEPENDENCE`** | **`COMPLETE_100PCT_U0209_DEPENDENT`** | **`50/50` corrected predictions are in `U0209`**; `U0206` `+0/-0`, `U0208` `+0/-1`, **`drop_U0209` `+0/-1` (`dT1=-0.0011`)**. |
| **`LEARNED_REPRESENTATION_READINESS`** | **`INCONCLUSIVE_NOT_YET_SUPPORTED_BY_LINEAR_RESIDUAL`** | Linear `F0` residual yields only `0.0007`-nat event-specific LL signal on `regC` (n.s. on `regB`), with **zero** event-specific Top-1 gain. |

---

## 2. Nested Cross-Fitting Correction & B2C Qualifications

- **Held-out label-mutation invariance test (`U0101` mutated):** `max_diff_X=0.0`, `max_diff_off_tr=0.0`, `max_diff_W=0.0`, `max_diff_b=0.0` (`passed=True`).
- **`700→700` raw `op1hz` qualification (`ERR-B3A-02`):** **16/16 (`100%`)** S1 `700→700` transitions are **`null_separated`** (`genuine_contiguous=0`, gaps `1000–10000 ms`). PB-B2C thinning is strictly single-edge off-target sensitivity.
- **`B-exclusive` raw `op1hz` slot overlap (`ERR-B3A-03`):** Across `591` raw windows (`1,773` 1s slots): `immediately_preceding_op = 63.96%` (`1134`), `current_op = 33.78%` (`599`), `other_op_or_box = 2.03%` (`36`), `missing = 0.17%` (`3`), `null = 0.06%` (`1`).

---

## 3. Eight-Arm Residual Mechanism Comparison (`regC_matched_s1 + cur_h1 + F0`, nested LOWO)

| Arm | `α` | `C` | `T` | Cal LL | Brier | Tie-Exp Top-1 | Tie-Exp MRR | `p_true` | KKT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `prior_only` | `0.01` | — | `1.000` | `1.4774` | `0.3116` | `0.8276` | `0.8638` | `0.8207` | ✓ |
| `prior_temp` | `0.01` | — | `1.023` | `1.4473` | `0.3114` | `0.8276` | `0.8638` | `0.8199` | ✓ |
| `prior_intercept` | `0.01` | `0.01` | `0.950` | `1.5485` | `0.3120` | `0.8252` | `0.8517` | `0.8221` | ✓ |
| **`prior_hist_resid`** | `0.01` | `0.01` | `0.971` | `1.5207` | `0.3117` | `0.8498` | **`0.8884`** | `0.8216` | ✓ |
| `prior_vis_no_int` | `0.01` | `0.01` | `0.964` | `1.5327` | `0.3108` | `0.8503` | `0.8768` | `0.8234` | ✓ |
| `prior_vis_with_int` | `0.01` | `0.01` | `0.964` | `1.5329` | `0.3108` | **`0.8503`** | `0.8767` | `0.8233` | ✓ |
| `conv_hist_vis` | — | `1.00` | `0.972` | **`1.3196`** | **`0.3097`** | `0.8305` | `0.8656` | `0.8233` | ✓ |
| `prior_noise_with_int` | `0.01` | `0.01` | `0.949` | `1.5510` | `0.3121` | `0.8289` | `0.8609` | `0.8220` | ✓ |

- On `regB_matched_s1 + cur_h1 + F0`, all residual arms collapse to `Top-1 = 0.8321–0.8325` (`prior_only = 0.8323`), and `prior_only` achieves the best calibrated LL (`1.0872`).
- On `regC + cur_h1 + F2`, `prior_vis_with_int` (`Top-1 = 0.8242`, `Cal LL = 1.5925`) underperforms `prior_only` (`0.8276`, `1.4774`).

---

## 4. Conditional Whole-Observation Shuffles (`worker, scenario, cur, h1`)

- **`regC` inference shuffle (`5×1000`, `1896/1917 = 98.9%` movable):** `obs_LL=1.5329` vs `shuf_LL=1.5336` (`p=0.0060`); **`obs_Top-1=0.8503` vs `shuf_Top-1=0.8503` (`p=1.0000`)**; `Brier p=0.0989`, `p_true p=0.0989`.
- **`regB` inference shuffle (`5×1000`, `2458/2484 = 99.0%` movable):** `obs_LL=1.1383` vs `shuf_LL=1.1389` (`p=0.2138`); `obs_Top-1=0.8325` vs `shuf_Top-1=0.8325` (`p=1.0000`).
- **`regC` training shuffle (`5` seeds, `2000/2006` movable):** `mean_LL=1.5431`, `mean_Top-1=0.8310`, `mean_MRR=0.8627`.

---

## 5. Attribution Decomposition (`regC_h3_F0`: `prior_vis_with_int` − `prior_only` / `prior_intercept`)

| Slice | `n` | `dT1` vs prior | `dMRR` vs prior | `dLL` vs prior | `+corr / -dmg` | `dT1` vs int | `dLL` vs int |
|---|---:|---:|---:|---:|---:|---:|---:|
| `overall` | 1917 | `+0.0227` | `+0.0129` | `+0.0555` | `+50 / -1` | `+0.0250` | `-0.0156` |
| **`prior_top_tie`** | **67** | **`+0.6493`** | **`+0.5136`** | **`-0.1989`** | **`+50 / -1`** | **`+0.7164`** | **`-0.1997`** |
| `prior_unique_max` | 1850 | `0.0000` | `-0.0052` | `+0.0647` | `+0 / -0` | `0.0000` | `-0.0089` |
| `support_unseen_0` | 322 | `+0.1351` | `+0.0769` | `+0.3326` | `+50 / -0` | `+0.1491` | `-0.0872` |
| `U0206` | 635 | `-0.0014` | `-0.0036` | `+0.0313` | `+0 / -0` | `-0.0016` | `-0.0093` |
| `U0208` | 608 | `-0.0008` | `-0.0072` | `+0.0524` | `+0 / -1` | `0.0000` | `-0.0188` |
| **`U0209`** | **674** | **`+0.0666`** | **`+0.0466`** | `+0.0811` | **`+50 / -0`** | **`+0.0727`** | `-0.0185` |
| **`drop_U0209`** | 1243 | **`-0.0011`** | `-0.0054` | `+0.0416` | **`+0 / -1`** | `-0.0008` | `-0.0140` |
| `B-exclusive` | 567 | `+0.0009` | `+0.0165` | `-0.0050` | `+0 / -0` | `0.0000` | `-0.0380` |

---

## 6. Verification & Resources

- **Slurm job `15572792`:** `COMPLETED` (`0:0`), `00:03:04` wall, `02:45.280` CPU (`0.046` core-h), MaxRSS `0.87 GiB`, GPU `0`.
- **Standalone zero-import verifier (`pbb3a_standalone_verify.py`):** **`7/7 PASSED`** ([CMJ_PBB3A_FINAL_VERIFICATION_RECEIPT.json](CMJ_PBB3A_FINAL_VERIFICATION_RECEIPT.json)).
- **Budget:** CPU `~0.11 / 20.0` core-h; RAM `0.87 / 32.0` GiB; GPU `0`; new private `<1 MiB / 1.0 GiB`; downloads/installs `0`.

**STOP after PB-B3A.**
