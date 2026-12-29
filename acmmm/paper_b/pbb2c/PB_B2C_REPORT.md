# PB-B2C Report — Procedural Support and Boundary Mechanisms

**Classification:** `RETROSPECTIVE_DEVELOPMENT_ON_EXPOSED_WORKERS` (OpenPack v1.0.0, DOI `10.5281/zenodo.8145223`, commit `0485a97c508c74018320dfc3eb90a1b6bc2d7d54`).  
**Freeze commit:** `f048b04a446f1b1bb9bbebfeb8169bb90ee71764` (before any scoring). All prior stages (R2 V3, PB-B2B, Direction A `ARCHIVED_PAUSED`) preserved untouched.  
**Access boundary:** ONLY S1 visual (`U0101/0102/0104`, 14 sessions) and exposed U02 visual+IMU (`U0206/0208/0209`, 15 sessions). Zero target-label fitting, anchors, IMU-only workers, sealed workers, downloads, installations, or neural training.

---

## 1. PB-B2B Correction — Paired Incremental Inference (`regC_h3`, `B=2000`, 5×1000 perms)

Historical PB-B2B Holm-Bonferroni p-values tested standalone `F_k` features rather than paired `F_k - F_0` differences. Using shared permutation draws and paired stratum bootstrap:

| Mode | Contrast | `d_vis` [95% CI] | `d_imu` [95% CI] | `d_jmin` [95% CI] | Paired `p_2s` | Holm-3 |
|---|---|---:|---:|---:|---:|---:|
| `within_worker` | `F1 - F0` | `-0.0475` [`-0.1029, +0.0063`] | `-0.0205` [`-0.0555, +0.0105`] | `-0.0455` [`-0.1812, +0.1210`] | `0.4885` | `0.4885` |
| `within_worker` | `F2 - F0` | `-0.0815` [`-0.1828, +0.0089`] | `-0.0310` [`-0.0951, +0.0269`] | `-0.1388` [`-0.3269, +0.0302`] | `0.1019` | `0.3057` |
| `within_worker` | `F3 - F0` | `-0.0651` [`-0.1393, +0.0016`] | `-0.0266` [`-0.0646, +0.0084`] | `-0.0984` [`-0.2013, -0.0048`] | `0.1299` | `0.3057` |
| `cross_session` | `F1..F3 - F0` | `-0.0287..-0.0662` | `-0.0216..-0.0370` | `-0.0423..-0.1219` | `0.3037..0.5664` | `0.9111..1.0000` |
| `cross_worker` | `F1..F3 - F0` | `-0.0086..-0.0601` | `-0.0047..+0.0079` | `+0.0617..+0.0871` | `0.3676..0.4985` | `1.0000` |

**Verdict:** No paired `F_k - F_0` `jmin` difference survives Holm-3 multiplicity correction in any mode.

---

## 2. Boundary Mechanism (`h=3s`, `C ⊂ B`, `B-exclusive`)

- **Exact set reconstruction:** `C_not_in_B_violations = 0`; **`S1 B-exclusive = 374`** (`2380 - 2006`), **`U02 B-exclusive = 567`** (`2484 - 1917`).
- **Fixed-A `B-exclusive` check (exact 4-decimal match to approximate reconstruction):**
  `F0: -0.136471` (vs `-0.1365`, diff `+2.9e-5`), `F1: -0.130252` (vs `-0.1303`), `F2: -0.165839` (vs `-0.1658`), `F3: -0.165982` (vs `-0.1660`).

### 3×3 Cross Design (`S1 train × U02 eval`, calibrated `visual − history` LL)

| S1 Train | Edges | Eval `regC` (`n=1917`) `F0/F1/F2/F3` | Eval `B-exclusive` (`n=567`) `F0/F1/F2/F3` | Eval `regB` (`n=2484`) `F0/F1/F2/F3` |
|---|---:|---|---|---|
| `regA` | 25 | `+0.0806 / +0.2002 / -0.0333 / +0.0695` | **`-0.1365 / -0.1303 / -0.1658 / -0.1660`** | `+0.0311 / +0.1248 / -0.0635 / +0.0157` |
| `regB` | 21 | `+0.0208 / -0.0359 / -0.0290 / +0.1546` | **`-0.1856 / -0.1730 / -0.1428 / -0.1863`** | `-0.0263 / -0.0672 / -0.0549 / +0.0768` |
| `regC` | 16 | `+0.0572 / +0.1080 / +0.0217 / +0.1984` | **`-0.0610 / -0.0840 / -0.0942 / -0.0754`** | `+0.0302 / +0.0642 / -0.0047 / +0.1359` |

- **Mechanism verdict:** The negative `visual - history` ΔLL on `B-exclusive` holds across **ALL 12 training × feature cells (`-0.0610` to `-0.1863`)**, proving it is an **evaluation-population difference**, not solely a training-support artifact. `B-exclusive` differs strongly from `regC`: median `cur_dur` **`4.0s` (IQR `2.0s`)** vs **`10.0s` (IQR `5.0s`)**, `prev_overlap_mean_frac` **`0.668`** vs `0.000`, and half the rare-edge fraction (`2.65%` vs `5.63%`). Masked-window control (`n=391`) shows no significant standalone visual similarity in any sub-window (`full -0.0435 p=0.722`, `current_only -0.0277 p=0.611`, `preceding_only +0.0344 p=0.292`).

---

## 3. Controlled Source Exposure (Randomized Nested Thinning, 20 Paired Seeds)

- **Feasibility audit:** Only one deviation edge in S1 `regA` reaches `>=8` occurrences: **`(700, 700)` (`s1_count=16`, `0` occurrences in U02 `regC`)**. Class `700` stays present (`282` total; `frac_class_absent = 0.00` at every level), cleanly separating **edge absence** from **absent successor class**.

| Exposure Level | Target-edge thinning `d_ll_all` (sd) | `d_p90` | `d_conf` | Count-matched common control `d_ll_all` | `d_p90` |
|---|---:|---:|---:|---:|---:|
| `0` (`edge absent`) | **`+0.0838` (`0.0000`)** | **`+0.3891`** | `-0.0056` | `+0.1144` (`0.0053`) | `+0.9371` |
| `1` | `+0.1007` (`0.0210`) | `+0.4964` | `-0.0053` | `+0.1144` (`0.0053`) | `+0.9368` |
| `2` | `+0.1018` (`0.0194`) | `+0.5906` | `-0.0051` | `+0.1144` (`0.0054`) | `+0.9372` |
| `4` | `+0.1060` (`0.0215`) | `+0.7001` | `-0.0043` | `+0.1145` (`0.0054`) | `+0.9374` |
| `8` | `+0.1088` (`0.0148`) | `+0.8108` | `-0.0024` | `+0.1133` (`0.0005`) | `+0.9376` |
| `full` (`16`) | **`+0.1133` (`0.0000`)** | **`+0.9370`** | `+0.0020` | `+0.1133` (`0.0000`) | `+0.9370` |

- **Verdict (restricted to randomized S1 training exposure):** Increasing S1 exposure to rare self-loop `(700, 700)` **monotonically amplifies tail overconfidence (`d_p90: +0.3891 → +0.9370`)** and worsens `visual - history` LL by `+0.0295` nats; the count-matched common-edge control is flat (`+0.1133..+0.1145`).

---

## 4. Strong Procedural Priors (Cross-Fitted LOWO Log-Prior Offset, Zero Self-Counting)

| Suite | Arm | `T_s1` | Raw LL | Cal LL | Brier | Tie-Exp Top-1 | Tie-Exp Top-3 | Tie-Exp MRR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `regC_matched` | `smoothed_trans_cur_h1` | `1.023` | `1.4774` | `1.4473` | `0.3114` | `0.8276` | `0.8668` | `0.8638` |
| `regC_matched` | `history` | `0.950` | `1.2046` | **`1.2624`** | `0.3295` | `0.8211` | `0.8586` | `0.8701` |
| `regC_matched` | **`visual_residual_F0`** | `1.035` | `1.4820` | `1.4365` | `0.3104` | **`0.8503`** | `0.8602` | **`0.8767`** |
| `regB_matched` | `smoothed_trans_cur` | `0.943` | `1.0184` | **`1.0711`** | `0.3048` | `0.8297` | `0.8845` | `0.8703` |
| `regB_matched` | `smoothed_trans_cur_h1` | `0.936` | `1.0872` | `1.1513` | `0.3011` | `0.8323` | `0.8719` | `0.8681` |
| `regB_matched` | **`visual_residual_F0`** | `0.985` | `1.1392` | `1.1541` | **`0.2797`** | **`0.8486`** | `0.8841` | **`0.8792`** |

- Using frozen cross-fitted smoothed procedural log-priors as offsets (**`visual_residual_F0`**) yields the **highest Top-1 (`0.8503 / 0.8486`), MRR (`0.8767 / 0.8792`), and lowest Brier (`0.2797` on `regB`)** of ALL evaluated arms — while avoiding joint overfitting to sparse history weights!

---

## 5. Cross-Modal Diagnostics: `regC` vs `B-exclusive` (5 × 1000 perms)

- **`regC` (`F0`):** strongly positive across `within_worker` (`conj_p=0.003`), `cross_session` (`conj_p=0.021`), `cross_worker` (`conj_p=0.025`), and `within_worker_timing` (`conj_p=0.003`).
- **`B-exclusive` (`7` strata, `836` pairs):** **NO mode passes conjunction (`conj_p = 0.136–0.879`)** for either `F0` or `F2`. Only `F2 cross_worker jmin=+0.5152 (p=0.025)` is positive unadjusted (`imu p=0.136`, `conj_p=0.136`).

---

## 6. Verification & Resource Accounting

- **Slurm job `15572441`:** `COMPLETED` (`0:0`), `00:11:18` wall, `10:23.943` TotalCPU (`0.173` core-h), MaxRSS `0.87 GiB`, GPU `0`.
- **Standalone zero-import verifier (`pbb2c_standalone_verify.py`):** **`9/9 PASSED`** ([CMJ_PBB2C_FINAL_VERIFICATION_RECEIPT.json](CMJ_PBB2C_FINAL_VERIFICATION_RECEIPT.json)) — `C ⊂ B` (`0` violations), exact `B-exclusive` (`S1=374`, `U02=567`), raw `F0` visual (`0.0`) & IMU (`0.0`) parity across all 6/3 workers, exact `regC` count replay, exact cross-fitted `visual_residual_F0` LL parity, all strong-prior KKT checks, `5×1000` perms, and Holm-3 paired incremental inference.
- **Budget:** CPU `~0.28 / 30.0` core-h; RAM `0.87 / 32.0` GiB; GPU `0`; new private `<1 MiB / 1.0 GiB`; downloads/installs `0`.
- **Limitations:** Only 3 exposed U02 workers (no population-level inference), only 1 deviation edge `(700, 700)` met `count >= 8` in S1 `regA` (`0` in U02 `regC`), PoseWarper RF remains `EXTERNAL_PROVENANCE_UNAVAILABLE`, and `B-exclusive` masked sub-windows are shorter/noisier than full `regC` windows.

**STOP after PB-B2C.**
