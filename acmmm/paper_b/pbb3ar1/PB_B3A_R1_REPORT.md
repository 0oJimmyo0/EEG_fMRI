# PB-B3A-R1 Report — Corrected Mechanism Identification & Procedural-Prior Suppression Audit

**Classification:** `RETROSPECTIVE_DEVELOPMENT_ON_EXPOSED_WORKERS` (OpenPack v1.0.0, DOI `10.5281/zenodo.8145223`, commit `0485a97c508c74018320dfc3eb90a1b6bc2d7d54`).  
**Freeze commit:** `186ba1810cc89c0d91b61a371560452361cd05ce`. All prior stages (PB-B3A `e44483ed...`, PB-B2C, PB-B2B, R2 V3, Direction A `ARCHIVED_PAUSED`) preserved untouched.  
**Errata:** [CMJ_PBB3AR1_B3A_ERRATA.json](CMJ_PBB3AR1_B3A_ERRATA.json) (`ERR-B3AR1-01..05`).  
**Access boundary:** ONLY S1 visual (`U0101/0102/0104`) and exposed U02 (`U0206/0208/0209`). Zero target-label fitting, anchors, IMU-only, sealed workers, downloads, installations, or neural training.

---

## 1. Verification Fixes & B-Exclusive Reconciliation

- **Complete-dataset outer-fold leakage test (`ERR-B3AR1-01`):** Across **all 3 held-out workers** (`U0101`, `U0102`, `U0104`) passed intact into `_build_outer_fold`, `d_sc = d_off_tr = d_Xtr = d_W = d_b = 0.0` exact. **Positive-control leaky injection** (PB-B2C precomputed offsets) produced **`diff = 6.8783` (`leaky_detected = True`)**.
- **`591 → 567` `B-exclusive` reconciliation (`ERR-B3AR1-03`):** **All `24` excluded windows** are `fail_regA_box_start`. On the **`567` eligible windows** (`1,701` 1s slots): `immediately_preceding_op = 66.55%` (`1132`), `current_op = 33.22%` (`565`), `other_op_or_box = 0.18%` (`3`), `null = 0.06%` (`1`).
- **Complete 64-arm suite (`ERR-B3AR1-04`):** `64/64` arms (`2 regimes × 2 priors × 2 features × 8 arms`, including `cur + F2`) satisfied `kkt_ok = True`.

---

## 2. Operation `1000` Audit & Exact Fractional Attribution (`ERR-B3AR1-02`)

- **Why every single flip is on `cur_op == 1000`:** **`S1 regC` contains `0` observations of `cur_op == 1000`!** Consequently, the smoothed procedural prior outputs an exact uniform `1/10` distribution (`margin = 0.0`) on all `65` U02 `regC` `op 1000` rows (`U0209: 51`, `U0206: 9`, `U0208: 5`; scenarios `S3: 32, S2: 19, S4: 14`; actual successors **`800: 50`, `900: 13`, `700: 2`**).

| Slice | `n` | `dT1` vs prior | Frac Gain | Frac Loss | Id Err | Uniq Flips | Argmax Flips |
|---|---:|---:|---:|---:|---:|---:|---:|
| `overall` | 1917 | `+0.0227` | `45.500` | `2.000` | `0.0e+00` | `+0/-0` | `65` |
| `vs_intercept_overall` | 1917 | `+0.0250` | `50.000` | `2.000` | `0.0e+00` | `+50/-2` | `65` |
| **`only_op1000`** | **65** | **`+0.6692`** | **`45.000`** | `1.500` | `0.0e+00` | `+0/-0` | **`65`** |
| **`without_op1000`** | 1852 | **`+0.0000`** | `0.500` | `0.500` | `0.0e+00` | `+0/-0` | **`0`** |
| **`without_U0209`** | 1243 | `-0.0011` | `0.500` | `1.900` | `2.2e-16` | `+0/-0` | `14` |
| **`without_ties`** | 1850 | **`+0.0000`** | `0.000` | `0.000` | `0.0e+00` | `+0/-0` | **`0`** |
| **`only_op1000_U0209_tie`** | **51** | **`+0.8804`** | **`45.000`** | `0.100` | `0.0e+00` | `+0/-0` | **`51`** |

---

## 3. Procedural-Prior Suppression (`regC_h3 F0`, `cur_h1`, `C ∈ {0.001..100}`)

| `λ` | Retrained `vis` `C` | Cal LL | Top-1 | `devR` | Flips | Med Margin | Med Vis Mag | `vis>margin` | `int` LL / T1 | Frozen-`λ=1` Scaled LL / Br / T1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `0.00` | `1.00` | `2.1466` | `0.4210` | `0.0267` | `915` | `0.00` | `9.80` | `1.000` | `2.1617 / 0.1398` | `2.2322 / 0.8851 / 0.2947` |
| `0.25` | `0.10` | `1.7106` | `0.8091` | `0.0178` | `104` | `1.39` | `4.09` | `0.956` | `1.6820 / 0.8242` | `0.9875 / 0.3887 / 0.8503` |
| `0.50` | `0.10` | `1.7115` | `0.8378` | `0.0772` | `65` | `2.78` | `2.41` | `0.409` | `1.5068 / 0.8242` | **`0.8988 / 0.3022 / 0.8503`** |
| `0.75` | `0.10` | `1.5170` | `0.8503` | `0.1484` | `65` | `4.17` | `1.55` | `0.056` | `1.4942 / 0.8242` | `1.1872 / 0.3082 / 0.8503` |
| `1.00` | `0.01` | `1.5329` | `0.8503` | `0.1484` | `65` | `5.55` | `0.27` | `0.035` | `1.5482 / 0.8252` | `1.5329 / 0.3108 / 0.8503` |

- **Two distinct phenomena separated:**
  1. **Suppression by prior margin:** At `λ=1.0`, the procedural prior margin (`5.55` nats median) overwhelms the residual visual magnitude (`0.27` nats median); visual can override the prior on only `3.5%` of rows (the exact `op 1000` ties + `2` other ties). When `λ=0.0` (no prior), visual **beats intercept-only by `+28.1 pp` Top-1 (`0.4210` vs `0.1398`)** — proving visual features carry genuine non-trivial cue information when the prior is absent.
  2. **Overconfident prior scale:** Simply scaling the frozen `λ=1.0` procedural prior down to `λ=0.5` cuts calibrated LL from **`1.5329 → 0.8988` (`-0.6341` nats)** and Brier **`0.3108 → 0.3022`** while keeping `Top-1 = 0.8503` and `devR = 0.1484`!

---

## 4. Event-Specific Diagnostics & Group Informativeness

- **Group informativeness:** In `U02 regC`, `1,896/1,917` rows are nominally movable (`82` groups), but **only `635` rows (`33.1%`, `23` groups) are informative multi-successor groups** (`S1 regC`: `643/2006`, `9` groups; `U02 regB`: `1015/2484`, `35` groups).
- **100 paired training shuffles (`regC_h3 F0`):** `obs_LL=1.5329` vs `shuf_LL=1.5298 ± 0.0007` (**`p=1.0000`**); `obs_Top-1=0.8503` vs `shuf_Top-1=0.8293 ± 0.0089` (**`p=0.0693` n.s.**).
- **Visual variance beyond `(op, worker, h1)` means:** `58.05%` of total `F0` variance remains within `(op, worker, h1)`.

---

## 5. Verification & Resources

- **Slurm job `15573044`:** `COMPLETED` (`0:0`), `00:09:24` wall, `09:01.122` CPU (`0.150` core-h), MaxRSS `0.87 GiB`, GPU `0`.
- **Fail-closed standalone zero-import verifier (`pbb3ar1_standalone_verify.py`):** **`9/9 PASSED`** ([CMJ_PBB3AR1_FINAL_VERIFICATION_RECEIPT.json](CMJ_PBB3AR1_FINAL_VERIFICATION_RECEIPT.json)) — complete-dataset mutation invariance (`0.0` × 3 workers), leaky positive control (`diff=6.8783`), `64/64` KKT OK, `591→567` `B-exclusive` reconciliation, exact fractional attribution (`err<=7.1e-15`), `op 1000` raw audit, `100` training shuffles, raw `regC_h3 F0` replay LL parity, and deliberate corruption tests caught.
- **Budget:** CPU `~0.35 / 30.0` core-h; RAM `0.87 / 32.0` GiB; GPU `0`; new private `<1 MiB / 1.0 GiB`; downloads/installs `0`.

**STOP after PB-B3A-R1.**
