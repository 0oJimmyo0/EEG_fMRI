# PB-B4A Report — Shared Predictive Subspace Feasibility

**Classification:** `RETROSPECTIVE_DEVELOPMENT_NO_U02_NO_SEALED` (CPU-only identification pilot, OpenPack v1.0.0 non-RGB, DOI `10.5281/zenodo.8145223`).  
**Scope:** Visual source `U0101/U0102/U0104` (`9,889` rows), unpaired IMU `U0106` (`3,434` rows, **IMU-only — zero visual access**), paired anchors `U0109/U0111` (`3,684` + `3,629` = `7,313` rows, **100% feasible** across all pairing controls). **Zero U02 evaluation, zero sealed workers, zero GPU.**  
**Freeze commit:** `df1dde72543315316624c6e97ea8097386d2c3d6` (protocol [CMJ_PBB4A_PROTOCOL_FROZEN.json](CMJ_PBB4A_PROTOCOL_FROZEN.json)).  
**Bugfix commit:** `394f3e0` (`np.eye(d, dtype=np.float64)` keyword fix; failed job `15584017` logs preserved).  
**External provenance preserved:** `ISS-05` (PoseWarper stage-2 external temporal receptive-field provenance unavailable).  
**Stack (source-driven-development):** NumPy `2.4.2` (`eigh`, `svd`), SciPy `1.17.0` (`linear_sum_assignment` native `np.inf` forbidden edges), scikit-learn `1.8.0`.

---

## 1. Task 1 — Frozen Unimodal Predictive Representations (`float64`)

Both unimodal predictive maps are genuinely predictive **in-domain** before any anchor exposure:

- **`X1` (`U0106` IMU-only, 5-session LOSO, Ridge `X0 -> next 3s 48D acc/gyro mean/std`):** selected `α = 1000.0`, OOF MSE **`149.5738`** (vs `α=inf` baseline `193.2068`), **multivariate R² = `+0.2184`**, per-coord R² mean `+0.2821`, per-coord Pearson mean **`+0.5195`**.
- **Visual source (`U0101/0102/0104`, LOWO, masked 12D future displacement; `V1` valid-mask-aware train-fold mean imputation, invalid frac `0.0055` src / `0.0036` anc):**
  - Mean baseline wMSE: `0.229736`
  - `V0_pred` (`α=1000.0`): wMSE `0.194097` (`wR² = +0.1551`)
  - `V2` from `V1` (`α=10000.0`): wMSE **`0.166845` (`wR² = +0.2738`)**
  - **`V3 = V2 - V0_pred` incremental contribution:** **`ΔwMSE = -0.027252` (`ΔwR² = +0.1186`)**, mean Pearson with residual `d3 - V0_pred` = **`+0.4527`**.

---

## 2. Tasks 2 & 3 — Cross-Worker Shared Signal & Pairing Specificity (Pooled `U0109 ↔ U0111`)

Strict two outer folds (`U0109 -> U0111`, `U0111 -> U0109`), session-disjoint inner LOSO strictly inside outer training worker. Equal candidate grids across all controls. Pairing controls enforce `|dt| >= 6s` (`>= 30s` for `circ_shift`), within `(worker, session)`, zero self/duplicate/fallback, `100%` common feasible (`3,684/3,684`, `3,629/3,629`).

| Pair | Control | `2A` `mv R²` | `2C` `CCA MSE` | `2C` `Direct X MSE` | `2C` `PCA MSE` |
|---|---|---:|---:|---:|---:|
| **`X0/V3` (primary)** | `correct` | **`-0.07679`** | **`0.29309`** | `0.29425` | `0.29118` |
| `X0/V3` | `pose_wrong` | **`-0.04695`** | **`0.29196`** | `0.29425` | `0.29118` |
| `X0/V3` | `rand_wrong` (5s) | `-0.00034` | `0.29101` | `0.29425` | `0.29052` |
| `X0/V3` | `circ_shift` | `-0.00023` | `0.29122` | `0.29425` | `0.29071` |
| `X1/V3` | `correct` / `pose_wrong` | `-0.07435` / `-0.03557` | `0.29142` / `0.29108` | `0.30110` | `0.29149` |
| `X0/V2` | `correct` / `pose_wrong` | `-0.06285` / `-0.03818` | `0.29146` / `0.29096` | `0.29425` | `0.29118` |
| `X1/V2` | `correct` / `pose_wrong` | `-0.10026` / `-0.06936` | `0.29147` / `0.29155` | `0.30110` | `0.29149` |
| `X0/V0` (static) | `correct` / `pose_wrong` | `+0.00248` / `-0.00037` | `0.29121` / `0.29147` | `0.29425` | `0.29118` |
| `X0/V1` (history) | `correct` / `pose_wrong` | **`+0.00900`** / `-0.00844` | `0.29128` / `0.29097` | `0.29425` | `0.29118` |

### Primary Predeclared Comparison (`X0/V3`, `correct - pose_wrong`, Paired 30s Block Bootstrap, `B=1000`, `741` blocks)
- **`2A` cross-modal recovery `mv R²`:** **`Δ = -0.029841`**, 95% CI **`[-0.042406, -0.018276]`**, `p_floor = 0.001` (`correct` is **worse** than `pose_wrong`).
- **`2C` downstream masked displacement MSE:** **`Δ = +0.001134`**, 95% CI **`[+0.000602, +0.001619]`**, `p_floor = 0.001` (`correct` is **worse** than `pose_wrong`).

### Per-Direction Breakdown (`correct` / `pose_wrong`, seed 42)

| Pair | Direction | `2A` `α` | `2A` `mv R²` | `2A` Pearson `r` | `2B` `(c,k)` | `2B` `tr/te CC` | `2B` `gap` | `effR` | `2C` `CCA` / `dir` / `PCA` / `rnd` |
|---|---|---|---|---:|---|---:|---:|---:|---|
| `X0/V3` | `U0109->U0111` | `1k`/`1k` | `-0.1364`/`-0.1562` | `+0.1085`/`+0.0666` | `(0.01,1)` | `+0.607`/`+0.199` | `+0.407` | `9.84` | `0.2292`/`0.2219`/`0.2254`/`0.2268` |
| `X0/V3` | `U0111->U0109` | `1k`/`10k` | `-0.0511`/`+0.0001` | `+0.0670`/`+0.0613` | `(0.01,1)` | `+0.746`/`+0.306` | `+0.440` | `9.48` | `0.3560`/`0.3655`/`0.3559`/`0.3558` |
| `X1/V3` | `U0109->U0111` | `100`/`100` | `-0.1495`/`-0.0992` | `+0.0941`/`+0.0803` | `(0.01,1)` | `+0.495`/`+0.482` | `+0.014` | `8.49` | `0.2265`/`0.2320`/`0.2264`/`0.2268` |
| `X1/V3` | `U0111->U0109` | `10`/`100` | `-0.0420`/`-0.0082` | `+0.0788`/`+0.0669` | `(0.01,1)` | `+0.699`/`+0.325` | `+0.374` | `7.50` | `0.3553`/`0.3692`/`0.3557`/`0.3560` |
| `X0/V2` | `U0109->U0111` | `1k`/`1k` | `-0.1377`/`-0.1735` | `+0.1564`/`+0.1278` | `(0.01,1)` | `+0.726`/`+0.533` | `+0.193` | `8.99` | `0.2283`/`0.2219`/`0.2254`/`0.2268` |
| `X0/V2` | `U0111->U0109` | `1k`/`1k` | `-0.0327`/`+0.0163` | `+0.1374`/`+0.1441` | `(0.01,1)` | `+0.797`/`+0.427` | `+0.370` | `8.97` | `0.3537`/`0.3655`/`0.3559`/`0.3558` |
| `X0/V0` | `U0109->U0111` | `1k`/`1k` | `-0.1342`/`-0.1681` | `+0.1656`/`+0.1530` | `(0.01,1)` | `+0.738`/`+0.624` | `+0.114` | `9.07` | `0.2272`/`0.2219`/`0.2254`/`0.2268` |
| `X0/V0` | `U0111->U0109` | `1k`/`1k` | `+0.0527`/`+0.0612` | `+0.2015`/`+0.2059` | `(0.01,1)` | `+0.860`/`+0.531` | `+0.330` | `8.99` | `0.3543`/`0.3655`/`0.3559`/`0.3558` |
| `X0/V1` | `U0109->U0111` | `1k`/`1k` | `-0.0412`/`-0.0985` | `+0.2039`/`+0.1104` | `(1.0,1)` | `+0.759`/`+0.826` | `-0.067` | `27.18` | `0.2273`/`0.2219`/`0.2254`/`0.2268` |
| `X0/V1` | `U0111->U0109` | `1k`/`1k` | `+0.0349`/`+0.0381` | `+0.1960`/`+0.1700` | `(0.1,1)` | `+0.944`/`+0.604` | `+0.341` | `53.43` | `0.3543`/`0.3655`/`0.3559`/`0.3558` |

**Complete-case sensitivity (`X0/V3`, `n_cc = 3,684 / 3,629`, exact RRR vs CCA vs direct X):**
- `U0109->U0111`: RRR `0.22450`, CCA `0.22924`, direct X `0.22194`
- `U0111->U0109`: RRR `0.36341`, CCA `0.35600`, direct X `0.36548`

**Seed sensitivity (`rand_wrong`, 5 seeds `[42,1027,3407,67,666]`):** `X0/V3` `mean_fold_r2` ranges `[-0.00210, 0.0]`, `mean_fold_cca_wmse` ranges `[0.29037, 0.29168]`.

---

## 3. Factual Interpretation & Limitations

- **Unimodal predictive representations (`X1`, `V2`, `V3`) are strongly predictive within modality**, confirming `V3` adds `+0.1186 wR²` beyond static pose `V0` on visual source workers.
- **Cross-worker shared predictive signal is NOT supported on the primary predeclared `X0/V3` comparison:** multivariate `R²` is negative (`-0.0768`), worse than `pose_wrong` (`-0.0469`), `rand_wrong` (`-0.0003`), and `circ_shift` (`-0.0002`); downstream displacement MSE (`0.29309`) is also worse than `pose_wrong` (`0.29196`), `rand_wrong` (`0.29101`), `circ_shift` (`0.29122`), and `PCA` (`0.29118`).
- **Mechanism evident in the raw numbers:** within-worker inner CV picks weaker Ridge shrinkage on `correct` (`α=1k` vs `inf` on several `rand_wrong` seeds), creating variance/mean-shift degradation on the held-out worker. By contrast, **static/history visual pose (`V0`, `V1`)** retains positive cross-worker canonical correlation (`+0.531..+0.826`) and small positive `X0/V1` recovery `mv R²` (`+0.0090` vs `-0.0084` `pose_wrong`, `Δ=+0.0174`, `p_floor=0.001`).
- **Limitations:** Only `2` paired anchor workers (`U0109`, `U0111`) — **no population-level claims**. Retrospective development; no `U02` or sealed evaluation. `ISS-05` preserved.

---

## 4. Verification & Resources

- **Slurm run:** `15584199` (`COMPLETED`, `0:0`, `00:50:37`, `TotalCPU 03:07:35` = `3.13` core-h, `MaxRSS 1.63 GiB`). Failed attempt `15584017` (`np.eye` dtype arg bug) preserved.
- **Independent blind zero-import verifier & 7 real-artifact corruptions (`15585146`, `0:0`, `00:01:48`, `2.91 GiB`):** clean **`8/8 PASSED`** ([CMJ_PBB4A_FINAL_VERIFICATION_RECEIPT.json](CMJ_PBB4A_FINAL_VERIFICATION_RECEIPT.json): `raw=0.0`, `x1=8.53e-14`, `v1=0.0`, `v2=1.60e-14`, `v3=5.33e-14`, `wres=3.21e-14`, `sres=2.57e-16`, `corr=7.22e-16`, `2A/metric=8.88e-16`; synthetics `shared_pred cc=0.991/r2=0.969`, `shared_nuis cc=0.990/r2=-0.008`, `indep cc=0.009/r2=-0.008`); **`7/7` real artifact corruptions rejected (`exit=1`)** ([CMJ_PBB4A_CORRUPTION_RECEIPT.json](CMJ_PBB4A_CORRUPTION_RECEIPT.json)).
- **Resource accounting:** CPU `3.17 / 40.0` core-h, peak RAM `2.91 / 32.0` GiB, private `451 MiB / 8.0 GiB`, public `1.4 MiB / 10.0 MiB`, GPU `0`, downloads `0`, installs `0` ([CMJ_PBB4A_RESOURCE_ACCOUNTING.json](CMJ_PBB4A_RESOURCE_ACCOUNTING.json)).

**STOP after PB-B4A. No B4B, architecture development, or autonomous research redirection.**
