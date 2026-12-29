# A3-11B4-R Report — Implementation Correction & Calibration Attribution

**Date:** 2026-12-29 · **Status:** `A3_11B4_R_COMPLETE` / `A3_11B4_R_VERIFY_VERIFIED`  
**Starting HEAD:** `02025bcd72b2250710166279f2d07d83ab4ce355` (`codex/acmmm-audit`)  
**Scope:** Cached B4 features only (`6` fit / `3` dev speakers; `10` eval sealed), `5` seeds `[42,1027,3407,67,666]`, historical B0–B4 preserved unmodified.  
**Historical B4 erratum recorded (without modifying B4):** B4 report printed `FAIL (2/3)` for `B60/B120 cmd_mismatch` under Schedule A; exact count is **`FAIL (1/3)`** because `AUROC < 0.80` (`0.6949/0.7441`) and `U < 0` (`-0.8152/-0.6158`).

## 1. B3 vs B4 Preprocessing Discrepancy Attribution (`B60`, `20` Updates, Identical Init/Batches)
- `raw_pca` PC standard deviations span **`[2.208, 3.258, 12.376]`**. B3's `run_suite` standardized PCA scores **a second time (`post_pca_std`)**, suppressing dominant top PCs and inflating tail PCs.
- **Exact isolated effect (`B60`, `20` full-batch updates):**
  - `cmd_mismatch`: `raw_pca = 0.7074 (U=+0.0652, g=0.2045)` vs `post_pca_std = 0.6848 (U=+0.0513, g=0.1990)` (`-0.0226` AUROC).
  - `col_mismatch`: `raw_pca = 0.8462 (U=+0.1925, g=0.2241)` vs `post_pca_std = 0.7310 (U=+0.0798, g=0.2052)` (**`-0.1152` AUROC**!).

## 2. Batch-Sampling Audit & Complete-Block Balanced Sampler
- **Historical B4 `row_shuffle` imbalance (`160` upd, `seed=42`):** per-update speaker counts drifted `[279,361]` (`B120`), `[276,365]` (`B240`), **`[269,363]` (`B480`)** vs exact `320`; state counts drifted **`[423,537]` (`B480`)** vs exact `480`; **`mean_partial_block_fraction = 1.000`** across all 3 budgets.
- **New `complete_block` sampler:** exact `60` blocks/update (`10`/fit speaker, all `32` directed rows/block = **`1,920` rows/update**), exact `320` rows/spk, exact `480` rows/state, `0` partial blocks, uniform visits (`B60:160, B120:80, B240:40, B480:20`).

## 3. `2×2` Factorial Scaling (`160` Updates, Fixed `B60` `PCA128` Basis)
Primary correction arm: **`raw_pca__complete_block`**.

| Budget | Config | `cmd` `FUSE2` AUROC / `U` / `d` / Raw Gate | `col` `FUSE2` AUROC / `U` / `d` / Raw Gate |
|---|---|---|---|
| `B60` | `raw_pca__row_shuffle` | `0.6949` / `-0.8152` / `+0.1930` / FAIL (1/3) | `0.8313` / `-0.3005` / `+0.3340` / FAIL (2/3) |
| `B60` | **`raw_pca__complete_block`** | `0.6949` / `-0.8152` / `+0.1930` / FAIL (1/3) | `0.8313` / `-0.3005` / `+0.3340` / FAIL (2/3) |
| `B60` | `post_pca_std__complete_block` | `0.7036` / `-0.7505` / `+0.2037` / FAIL (1/3) | `0.7611` / `-0.5592` / `+0.2616` / FAIL (1/3) |
| `B120` | **`raw_pca__complete_block`** | `0.7447` / `-0.6054` / `+0.2467` / FAIL (1/3) | `0.8939` / `+0.0129` / `+0.3972` / **PASS (3/3)** |
| `B120` | `post_pca_std__complete_block` | `0.7425` / `-0.6518` / `+0.2422` / FAIL (1/3) | `0.8597` / `-0.1779` / `+0.3611` / FAIL (2/3) |
| `B240` | **`raw_pca__complete_block`** | `0.8142` / `-0.3570` / `+0.3135` / FAIL (2/3) | `0.9182` / `+0.1249` / `+0.4187` / **PASS (3/3)** |
| `B240` | `post_pca_std__complete_block` | `0.8089` / `-0.3582` / `+0.3091` / FAIL (2/3) | `0.9166` / `+0.1215` / `+0.4149` / **PASS (3/3)** |
| **`B480`** | `raw_pca__row_shuffle` | `0.8592` / `-0.1797` / `+0.3589` / FAIL (2/3) | `0.9186` / `+0.1049` / `+0.4175` / **PASS (3/3)** |
| **`B480`** | **`raw_pca__complete_block` *(PRIMARY)*** | **`0.8616`** / **`-0.1159`** / **`+0.3605`** / **FAIL (2/3)** | **`0.9202`** / **`+0.1142`** / **`+0.4207`** / **`PASS (3/3)`** |
| **`B480`** | `post_pca_std__complete_block` | `0.8474` / `-0.1004` / `+0.3473` / FAIL (2/3) | `0.9236` / `+0.1458` / `+0.4208` / **PASS (3/3)** |

## 4. `B480` Learning Trajectory (`raw_pca__complete_block`, `FUSE2`, No Dev Selection)
| Upd | `cmd` tr / dv AUROC / `U` / Brier / `|z|` / `ece10` / `conf_e` | `col` tr / dv AUROC / `U` / Brier / `|z|` / `ece10` / `conf_e` |
|---:|---|---|
| `10` | `0.735` / `0.645` / `+0.020` / `0.240` / `0.16` / `0.069` / `0.534` | `0.877` / `0.811` / `+0.073` / `0.214` / `0.26` / `0.180` / `0.541` |
| `20` | `0.822` / `0.738` / `+0.083` / `0.211` / `0.51` / `0.059` / `0.591` | `0.946` / `0.893` / `+0.221` / `0.150` / `0.86` / `0.122` / `0.614` |
| `40` | `0.926` / `0.853` / **`+0.220`** / `0.156` / `1.46` / **`0.049`** / `0.676` | `0.986` / **`0.931`** / **`+0.377`** / **`0.097`** / `2.56` / **`0.033`** / `0.757` |
| `80` | `0.985` / **`0.882`** / `+0.211` / **`0.146`** / `3.01` / `0.085` / `0.788` | `0.999` / `0.925` / `+0.269` / `0.111` / `4.61` / `0.094` / `0.850` |
| `120` | `0.998` / `0.870` / `+0.056` / `0.167` / `4.14` / `0.133` / `0.850` | `1.000` / `0.922` / `+0.184` / `0.119` / `5.63` / `0.110` / `0.880` |
| `160` | `1.000` / `0.862` / **`-0.116`** / `0.181` / **`5.14`** / **`0.157`** / **`0.882`** | `1.000` / `0.920` / `+0.114` / `0.123` / **`6.33`** / `0.115` / **`0.902`** |

## 5. Strictly Fold-Local 6-Fit-Speaker LOSO OOF Scalar Temperature (Secondary Only)
ALL preprocessing (audio std, PCA128, video std) refit inside each LOSO fold; zero dev access during temperature fit:
- **`cmd_mismatch`:** `T_mean = 3.558` (`[3.516, 3.630, 3.680, 3.515, 3.450]`) → **`raw_U = -0.1159 → cal_U = +0.2219` (`+0.3378`)**, `NLL: 0.809 → 0.471`, `Brier: 0.181 → 0.153`, **`ECE-10: 0.157 → 0.036`**, exact AUROC parity **`0.8616`**.
- **`col_mismatch`:** `T_mean = 2.402` (`[2.296, 2.452, 2.489, 2.386, 2.384]`) → **`raw_U = +0.1142 → cal_U = +0.3503` (`+0.2361`)**, `NLL: 0.579 → 0.343`, `Brier: 0.123 → 0.105`, **`ECE-10: 0.115 → 0.049`**, exact AUROC parity **`0.9202`**.
- **Error concentration by state:** `cmd` `00/01: 0.247` vs `10/11: 0.185/0.179`; `col` `00/10: 0.168/0.165` vs `01/11: 0.111/0.124` (higher error on match states than mismatch states).
- **Evidence verdict on `cmd` `raw U < 0`:** trajectory (`|z|: 1.46→5.14`, `conf_e: 0.676→0.882`, `ece: 0.049→0.157`) **AND** fit-only LOSO OOF scalar temperature (`T=3.558`, `cal_U=+0.2219`, `ece=0.036`) jointly confirm severe logit-scale **overconfidence** as the primary driver of the `upd=160` negative raw `U` (with residual `~24.7%` match-state errors).

## 6. Independent Verification, Replay & Resources
- **`A3_11B4_R_VERIFY_VERIFIED`:** zero production imports, raw `alignments.zip` dev labels, **`max_metric_err = 0.0`**, **`max_temp_err = 0.0`** (re-solved from saved OOF logits), `seed=42` replay **`0.0`** (`66` arrays), **`7/7` exact-reason corruption injections rejected**.
- **Resources:** `1 × A6000` (`458.8 s`, `<< 5 GPU-h`), CPU `< 0.2 core-h` (`<< 30`), additional private storage **`2.1 MiB`** (`<< 5 GiB`).

## 7. Remaining Blockers
1. Raw `cmd_mismatch` `U = -0.1159` at fixed `upd=160` (strict raw gate `FAIL 2/3`, though fit-only LOSO calibrated `U=+0.2219` and `upd=40/80` raw `U=+0.220/+0.211`).
2. Zenodo `3625687` speaker-label permutation audit across all `20 fit + 3 dev` speakers and `auto_avsr` LRS3 weight terms remain open from B0.

**STOP after A3-11B4-R.** No full-cohort expansion, downloads, extraction, or confirmatory evaluation.
