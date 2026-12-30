# PB-B4A-R1 Report — Candidate 1 Failure Identification

**Classification:** `RETROSPECTIVE_DIAGNOSTIC_NO_U02_NO_SEALED_CPU_ONLY` (OpenPack v1.0.0 non-RGB, reusing hash-verified PB-B4A frozen representations; `U0109/U0111` anchors only; **zero U02, zero sealed, zero GPU, zero downloads/installs**).  
**Freeze commit:** `8e8429465be06d0a819f9087a74f2e45c0304f67` ([CMJ_PBB4AR1_PROTOCOL_FROZEN.json](CMJ_PBB4AR1_PROTOCOL_FROZEN.json)).  
**Mask-grouping speedup commit:** `5f213b6` (cancelled slow job `15586382`; identical-mask grouping exact `1.82e-12` parity, completed in `12:21`).  
**B4A manifest SHA-256 verification:** `4/4` exact matches (`anchor_representations.npz`, `pairing_manifests.npz`, `task1_frozen_maps.npz`, `oof_primary_and_secondary.npz`).  
**Persistence zero-displacement baseline wMSE:** **`0.291499`**.

---

## 1. Task 1 — B4A Audit Reproduction & Synthetic Regression Test

- **`16/16` correct B4A configurations selected alignment rank `k = 1`**, and **`16/16` changed `c` in `2C` while keeping `k = 1`**.
- **`X0/V3` held-out CC at forecast-selected `c`:**
  - `U0109->U0111` (`c=1.0`): component-1 = **`0.064711`**, component-2 = **`0.335446`**.
  - `U0111->U0109` (`c=10.0`): component-1 = **`-0.008465`**, component-2 = **`0.244506`**.
- **Documented B4A defects:** PCA inherited alignment rank; `rand_wrong` predictions were ensembled before loss computation; bootstrap sampled globally rather than stratified within `(worker, session)`; incomplete downstream independent replay; positive-alpha RRR truncation in B4A was not exact penalized reduced-rank regression.
- **Synthetic regression test (5 seeds `[42,1027,3407,67,666]`, `n=1600, d=8`, train `0:1000`, holdout `1000:1600`, inner sessions `arange(1000)//200`):**
  - B4A `k=1`: mean MSE = **`1.14803`** *(target `~1.14813`)*
  - Forecast-selected `k ∈ {1,2,4,8}`: mean MSE = **`0.16952`** *(target `~0.16938`; selected `k=[8,2,4,8,8]`)*
  - Direct Ridge: mean MSE = **`0.16870`** *(target `~0.16870`)*

---

## 2. Task 2 — Factorial Selection Repair (`S0/S1/S2/S3`, Loss-Averaged Pooled wMSE)

| Pair | Control | `S0` | `S3` | `Direct X` | `PCA tuned` | `Struct RCCA` | `PCA subsp` / `Rnd subsp` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`X0/V3`** | `correct` | `0.29284` | `0.29365` | `0.29425` | **`0.28984`** | `0.29581` | `0.29985` / `0.29680` |
| `X0/V3` | `pose_wrong` | `0.29181` | `0.29168` | `0.29425` | `0.28984` | `0.29890` | — |
| `X0/V3` | `rand_wrong` (5s) | `0.29160` | `0.29115` | `0.29425` | `0.28984` | `0.29853` | — |
| `X0/V3` | `circ_shift` | `0.29177` | `0.29134` | `0.29425` | `0.28984` | `0.29484` | — |
| `X1/V3` | `correct` / `pose_wrong` | `0.29136`/`0.29107` | `0.29789`/`0.29635` | `0.30110` | `0.29794` | `0.29978`/`0.29916` | `0.29997` / `0.30089` |
| `X0/V2` | `correct` / `pose_wrong` | `0.29141`/`0.29084` | `0.29577`/`0.29190` | `0.29425` | `0.28984` | `0.29697`/`0.29491` | `0.29985` / `0.29680` |
| `X1/V2` | `correct` / `pose_wrong` | `0.29146`/`0.29154` | `0.29966`/`0.30216` | `0.30110` | `0.29794` | — | — |
| `X0/V0` | `correct` / `pose_wrong` | `0.29118`/`0.29144` | `0.29199`/`0.29206` | `0.29425` | `0.28984` | — | — |
| `X0/V1` | `correct` / `pose_wrong` | `0.29174`/`0.29097` | `0.29419`/`0.29446` | `0.29425` | `0.28984` | — | — |

### Primary `X0/V3` Per-Direction Details (`correct`, seed 42)
- **`U0109->U0111`** (`align_best=(k=1, c=0.01), cc=0.4413`):
  - `S0`: `(k=1, c=1.0, α=1k)` → wMSE `0.22882`, held-out CC `[0.065]`
  - `S1`: `(k=1, c=0.01, α=1k)` → wMSE `0.22966`, held-out CC `[0.199]`
  - `S2`: `(k=8, c=0.01, α=1k)` → wMSE `0.23220`, mean CC `0.231`
  - `S3`: `(k=12, c=1.0, α=1k)` → wMSE `0.22848`, mean CC `0.188`
  - Exact RRR complete-case (`max_aug_svd_err = 2.64e-16`): `k=1: 0.22516`, `k=2: 0.22291`, `k=4: 0.22220`, `k=8: 0.23271`, `k=12: 0.22194`
  - `X->V` recovery (`α=1000`): `mv R² = -0.1364`, `raw_mse = 0.0462`, `std_mse = 0.5094`, `var_ratio = 0.2089`, `bias_norm = 0.1535`, `err_cov_fro = 0.3730`, `r = +0.1085`
- **`U0111->U0109`** (`align_best=(k=1, c=0.01), cc=0.6508`):
  - `S0`: `(k=1, c=10.0, α=100)` → wMSE `0.35590`, held-out CC `[-0.008]`
  - `S1`: `(k=1, c=0.01, α=1k)` → wMSE `0.35792`, held-out CC `[0.306]`
  - `S2`: `(k=12, c=0.01, α=1k)` → wMSE `0.36496`, mean CC `0.131`
  - `S3`: `(k=12, c=1.0, α=1k)` → wMSE `0.35785`, mean CC `0.100`
  - Exact RRR complete-case (`max_aug_svd_err = 2.31e-16`): `k=1: 0.36381`, `k=2: 0.36665`, `k=4: 0.36514`, `k=8: 0.36539`, `k=12: 0.36548`
  - `X->V` recovery (`α=1000`): `mv R² = -0.0511`, `raw_mse = 0.0978`, `std_mse = 2.4869`, `var_ratio = 0.0496`, `bias_norm = 0.2041`, `err_cov_fro = 0.7871`, `r = +0.0670`

### `V0 -> V3` Cross-Worker Static-Pose Predictability
- `U0109->U0111` (`α=100.0`): **`mv R² = +0.3556`, Pearson `r = +0.5299`**
- `U0111->U0109` (`α=10.0`): **`mv R² = +0.4822`, Pearson `r = +0.6497`**

---

## 3. Task 3 — Structured Penalized Ridge (Preserving Private IMU Features)

Exact checks passed at machine precision on both folds: projector symmetry `0.00e+00`, idempotence `6.94e-17 / 9.71e-17`, `r=1` parity `0.00e+00`, direct penalized normal equations `2.93e-17 / 3.89e-16`.

- **`X0/V3` fixed-`r` surfaces (inner-selected `(k, c, α)`):**
  - `U0109->U0111`: `r=0.1: 0.22377 (selected)`, `r=0.3: 0.22300`, **`r=1.0: 0.22194`**, `r=3.0: 0.22949`, `r=10.0: 0.22701`.
  - `U0111->U0109`: `r=0.1: 0.36746`, `r=0.3: 0.36677 (selected)`, `r=1.0: 0.36548`, **`r=3.0: 0.36414`**, `r=10.0: 0.36484`.
- **Key finding:** On both folds, inner-session CV prefers **`r < 1` (emphasizing the shared subspace)**, yet cross-worker generalization is best at **`r = 1.0` (`U0109->U0111`) or `r = 3.0` (`U0111->U0109`, suppressing the shared subspace)**. Pooled `struct_rcca = 0.29581` beats `pose_wrong` (`0.29890`, `Δ=-0.003090`, `p_floor=0.001`) and `pca_subspace` (`0.29985`, `Δ=-0.004040`), but loses to `direct_x` (`0.29425`, `Δ=+0.001561`, `p_floor=0.001`), `persistence` (`0.29150`), and `pca_tuned` (`0.28984`).

---

## 4. Task 4 — Stratified Paired 30s Block Bootstrap (`B=1000`, Exact Stratum Counts Asserted)

| Pair | Contrast | `Δ wMSE` | 95% CI | `p_floor` |
|---|---|---:|---|---:|
| `X0/V3` | `S3 - S0` (`correct`) | `+0.000815` | `[-0.000724, +0.002303]` | `0.264` |
| `X0/V3` | `S3 correct - pose_wrong` | **`+0.001972`** | `[+0.001102, +0.002847]` | `0.001` |
| `X0/V3` | `S3 - direct_x` | `-0.000597` | `[-0.001925, +0.000916]` | `0.438` |
| `X0/V3` | `S3 - pca_tuned` | **`+0.003809`** | `[+0.002540, +0.005035]` | `0.001` |
| `X0/V3` | `struct correct - pose_wrong` | `-0.003090` | `[-0.003822, -0.002330]` | `0.001` |
| `X0/V3` | `struct correct - direct_x` | `+0.001561` | `[+0.001200, +0.001942]` | `0.001` |
| `X0/V3` | `struct correct - pca_subspace` | `-0.004040` | `[-0.004788, -0.003283]` | `0.001` |
| `X1/V3` | `S3 - S0` (`correct`) | `+0.006527` | `[+0.004425, +0.008647]` | `0.001` |
| `X0/V2` | `S3 - S0` (`correct`) | `+0.004358` | `[+0.002180, +0.006505]` | `0.001` |

---

## 5. Verification & Resources

- **Slurm pilot:** `15586539` (`COMPLETED 0:0`, `00:12:21`, `TotalCPU 47:24.5` = `0.79` core-h, `MaxRSS 0.36 GiB`). Cancelled slow job `15586382` noted.
- **Blind zero-import verifier & 8 mutations (`15586626`, `0:0`, `00:02:02`, `0.85 GiB`):** clean **`8/8 PASSED`** ([CMJ_PBB4AR1_FINAL_VERIFICATION_RECEIPT.json](CMJ_PBB4AR1_FINAL_VERIFICATION_RECEIPT.json): `wres=4.77e-15`, `sres=1.60e-16`, `s0/s3=7.22e-16`, `pose_wrong=1.83e-15`, `dir=0.0`, `pca=8.99e-15`, `rrr_svd=3.12e-16`, `sym=0.0`, `idem=9.71e-17`, `r1=0.0`, `neq=3.89e-16`, `struct=5.55e-16`, `boot=0.0`, `metric=0.0`); **`8/8` blind mutations rejected (`exit=1`)** ([CMJ_PBB4AR1_CORRUPTION_RECEIPT.json](CMJ_PBB4AR1_CORRUPTION_RECEIPT.json)).
- **Resources ([CMJ_PBB4AR1_RESOURCE_ACCOUNTING.json](CMJ_PBB4AR1_RESOURCE_ACCOUNTING.json)):** CPU `0.85` core-h completed (`~2.02` incl. cancelled `15586382`) / `40.0` core-h, peak RAM `0.85 / 32.0` GiB, private `95 MiB / 8.0 GiB`, public `1.2 MiB / 10.0 MiB`, GPU `0`, downloads `0`, installs `0`.

**Limitations:** Two anchor workers (`U0109`, `U0111`) only — no worker-population claims. Zero U02 or sealed access. **STOP after PB-B4A-R1.**
