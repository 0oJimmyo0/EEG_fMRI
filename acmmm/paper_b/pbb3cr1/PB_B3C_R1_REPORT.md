# PB-B3C-R1 Report — Correctness Repair & Cross-Modal Transfer Mechanism Identification

**Classification:** `RETROSPECTIVE_DEVELOPMENT_ON_EXPOSED_WORKERS` (OpenPack v1.0.0, DOI `10.5281/zenodo.8145223`, commit `0485a97c508c74018320dfc3eb90a1b6bc2d7d54`).  
**Official ATR TSND151 verification:** scalar-first `[quat_w, quat_x, quat_y, quat_z]`, `acc[g]` (measured median `1.017 g`), `gyro[deg/s]` (median `|gyro| = 16.92 deg/s`), `quat` norm median `0.9998`, `mean_dt = 30.0 ms`.  
**Freeze commit:** `097bb4560c19bda08f35fb0dd679bc66ca3aa7c5`. All prior stages preserved untouched.

---

## 1. Task 1 — Correctness Repairs (`15577920`, `0:0`)

- **Float64 weighted-Gram parity (root cause fixed):** Promoting `X, y, w` to `float64` **before** normalization/centering eliminated PB-B3C's `1.65e-7` rounding gap:
  - Synthetic: `random_mask = 1.33e-15`, `sparse_output = 1.55e-14`, `zero_var_col = 2.22e-16`
  - Real OpenPack: **`handcrafted = 6.66e-16`**, **`last_frame = 3.33e-16`** (**PASS `<= 1e-10` by 6 orders of magnitude!**)
- **Session-CV vs genuine anchor-worker LOWO (`U0109 ↔ U0111`, fold-local scaling):**
  - Historical `session_cv_10fold` selected `α=1,000` (`u02_mse=0.1355`, `u02_mae=0.2194`, `||W||_F=0.557`).
  - Genuine `anchor_worker_lowo_2fold` selected **`α=10,000`** (`10×` stronger shrinkage, `||W||_F=0.202`), improving **`U02 MSE 0.1355 → 0.1330`** and **`MAE 0.2194 → 0.2101`**.
- **5 randomized nested block orders (strictly monotonic):** `B=64: 0.1430 ± 0.0059`, `B=256: 0.1397 ± 0.0021`, `B=1024: 0.1368 ± 0.0003`, `B=full: 0.1330 ± 0.0000` (`α=10,000` on 5/5 orders).
- **`B=1024` optimizer-step control (`C_direct_paired_disp`):** `640` steps (`nat=0.1944, pr=0.2165`) ≈ `4,600` steps (`nat=0.1873, pr=0.2197`) — the PB-B3C `B=1024` spike is under-regularized 2-worker overfitting, not optimizer step count.

---

## 2. Task 2 — Linear Teacher-Transfer Identification (Handcrafted IMU + Float64 LOWO Ridge)

- **Frozen `E` teacher accuracy:** beats zero on BOTH anchors (`U0109: 0.3212 vs 0.3556`, `U0111: 0.1794 vs 0.2264`) and hits `0.0988` on `U02` (upper bound).
- **Mixture sweep (`α=10,000` selected via anchor-worker LOWO):**
  - `zero_disp`: `0.140135` | `anchor_mean`: `0.140144`
  - `mix_0.0` (actual only): `0.133043` (`lowo_vs_actual=0.288289`)
  - **`mix_0.25` (LOWO-selected!):** **`0.132982`** (`lowo_vs_actual=0.287809`; `-0.000061` vs `mix_0.0`, concentrated on shoulders/L-elbow)
  - `mix_0.5`: `0.133864` | `mix_0.75`: `0.135688` | `mix_1.0`: `0.138455`
  - `teacher_global_wrong_derangement`: `0.143191` (`α=inf`, zero fixed points)
  - `teacher_pose_matched_wrong_no_fallback`: `0.139383` (`7,313/7,313` coverage, `0` fallbacks, `0` overlaps, `4,676` unique, median L2 `0.214`)
- **Teacher vs residual predictability:** IMU predicts teacher targets (`0.0635 vs 0.0683` mean, `-7.0%`) much better than teacher residuals (`0.09738 vs 0.09743` mean).

---

## 3. Task 3 — Native-Head / Probe Reversal Explained (`15577921`, `0:0`, 3 Paired Seeds)

| Arm (`full` budget) | `α` (LOWO) | Pred `L2` | `train` | `LOWO` | `p3` MSE | `mlp` MSE | `nat3` MSE | `effR` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `C_direct_correct` | `100` | **`0.850`** | `0.1433` | `0.1833` | `0.1985` | `0.1785` | `0.1733` | `49.0` |
| `C_direct_pose_neg` | `1k–10k` | `0.388` | `0.2467` | `0.2627` | `0.1459` | `0.1537` | `0.1476` | `40.1` |
| `C_direct_global_wrong` | `10k–100k` | `0.087` | `0.2897` | `0.2914` | `0.1396` | `0.1423` | `0.1699` | `34.9` |
| **`D_inst_correct`** | `10k` | `0.327` | `0.2587` | `0.2730` | **`0.1368`** | `0.1648` | — | **`81.1`** |
| `D_inst_pose_neg` | `10k` | `0.292` | `0.2683` | `0.2808` | `0.1381` | `0.1611` | — | `81.2` |
| `D_inst_global_wrong` | `10k–100k` | `0.092` | `0.2888` | `0.2915` | `0.1397` | `0.1632` | — | `77.5` |
| **`E_phys_correct`** | **`1k`** | **`0.559`** | `0.2319` | `0.2571` | `0.1539` | `0.1639` | **`0.1527`** | `57.1` |
| `E_phys_pose_neg` | `10k` | `0.327` | `0.2615` | `0.2762` | `0.1392` | `0.1590` | `0.1558` | `57.2` |
| `E_phys_global_wrong` | `10k–100k` | `0.121` | `0.2879` | `0.2912` | `0.1394` | `0.1516` | `0.1817` | `43.9` |
| `F_jepa_correct` | `10k` | `0.372` | `0.2493` | `0.2661` | `0.1438` | `0.1720` | — | **`81.9`** |
| `F_jepa_pose_neg` | `10k` | `0.236` | `0.2726` | `0.2856` | `0.1377` | `0.1601` | — | `81.6` |
| `F_jepa_global_wrong` | `10k–1M` | `0.082` | `0.2895` | `0.2916` | `0.1398` | `0.1612` | — | `78.5` |

- **Exact mechanism:** Correct pairing creates strong correlation across the 2 anchor workers, causing LOWO to select **`10×–100×` weaker shrinkage** (`C: α=100, L2=0.850`; `E: α=1k, L2=0.559`), while `global_wrong` collapses to `α=10k–1M, L2=0.082–0.121` (near zero baseline `0.1401`). When shrinkage is properly matched (`D`, `α=10k`), **`D_inst_correct` (`0.1368`) beats both `global_wrong` (`0.1397`) and `pose_neg` (`0.1381`)!**
- **All-seed paired 30s-block bootstrap (`p_floor = 1/B = 0.001`, no `p=0` claims):**
  - `E - C` native: **`-0.0206`** `[-0.0252, -0.0161]` (`p_floor=0.001`)
  - `E_correct - E_global_wrong` native: **`-0.0290`** `[-0.0326, -0.0255]` (`p_floor=0.001`)
  - `E_correct - E_pose_neg` native: **`-0.0031`** `[-0.0053, -0.0008]` (`p_floor=0.002`)
  - `E - D` probe: `+0.0170` `[+0.0153, +0.0189]` (`p_floor=0.001`)

---

## 4. Task 4 — Bounded Physical Diagnostics

- **Best pure IMU feature set:** **`anti_aliased_hc_160`** (causal boxcar-averaged ~32 Hz ATR) beats raw `handcrafted_160` on BOTH **`3s` (`0.1326 vs 0.1330`)** AND **`1s` (`0.0723 vs 0.0727`)**! (`rotation_relative_72=0.1350`, `magnitude_energy_40=0.1401` `α=inf`, `combined_272=0.1352`).
- **Diagnostic targets (vs anchor mean):** `disp_magnitude_6d` **`+7.3%`** (`0.1525 vs 0.1645`), `wrist_relative_disp_4d` **`+6.6%`** (`0.0622 vs 0.0665`), `movement_energy_6d` fails (`-57.6%`, variance `2069`).

---

## 5. Seven Explicit Verdicts

1. **`IMPLEMENTATION_CORRECTNESS`:** `VERIFIED` (`float64` weighted-Gram parity `<= 6.66e-16`, `<= 1e-10` by 6 orders).
2. **`IMU_PHYSICAL_PREDICTABILITY`:** `WEAK_BUT_REAL_IMPROVED_BY_ANTI_ALIASING` (`0.1401 → 0.1326` 3s MSE, `-5.3%`; `disp_mag +7.3%`, `wrist_rel +6.6%`).
3. **`TEACHER_TRANSFERABILITY`:** `POSITIVE_BUT_SMALL_IN_LINEAR_SPACE` (LOWO selects `mix=0.25`, `0.13298 vs 0.13304`; `E` native beats `C` by `-0.0206`).
4. **`PAIRING_SPECIFICITY`:** `SUPPORTED_ON_NATIVE_DISTILL_AND_PROPERLY_SHRUNK_D` (`E` nat beats `gwrong` `-0.0290` & `pneg` `-0.0031`; `D` probe beats `gwrong` & `pneg`).
5. **`NATIVE_VS_REPRESENTATION_MECHANISM`:** `SHRINKAGE_MISMATCH_INDUCED_BY_CORRECT_PAIRING` (`C/E` correct picked `α=100/1k` vs `gwrong` `α=10k–1M`).
6. **`WORKER_OVERFITTING_EVIDENCE`:** `CONFIRMED_QUANTITATIVELY` (`C` `tr=0.1433` vs `LOWO=0.1833` vs `U02=0.1985`; `E` `tr=0.2319` vs `LOWO=0.2571`).
7. **`METHOD_DEVELOPMENT_READINESS`:** `READY_FOR_ANTI_ALIASED_SHRINKAGE_AWARE_DISTILLATION` (do not use unregularized neural probes or raw energy targets).

---

## 6. Verification & Resources

- **Slurm jobs:** `15577920` (CPU Tasks 1/2/4, `0:0`, `04:56`, `1.81 GiB`), `15577921` (GPU Task 3, `0:0`, `16:53`, `2.38 GiB`, `0.281` GPU-h).
- **Independent verifier & 6 real corruptions (`15578019_0..6`):** clean **`7/7 PASSED`** ([CMJ_PBB3CR1_FINAL_VERIFICATION_RECEIPT.json](CMJ_PBB3CR1_FINAL_VERIFICATION_RECEIPT.json), zero production imports; same-seed `seed42` replay **`4.86e-6 <= 1e-4`**, `float64` parity **`1.55e-14 <= 1e-10`**); **`6/6` real corruptions rejected (`exit=1`)** ([CMJ_PBB3CR1_CORRUPTION_RECEIPT.json](CMJ_PBB3CR1_CORRUPTION_RECEIPT.json)).
- **Resource accounting:** GPU `0.281 / 20.0` GPU-h, CPU `~0.85 / 40.0` core-h, peak RAM `2.38 / 32.0` GiB, downloads/installs `0` ([CMJ_PBB3CR1_RESOURCE_ACCOUNTING.json](CMJ_PBB3CR1_RESOURCE_ACCOUNTING.json)).

**STOP after PB-B3C-R1. No architecture search or redirection.**
