# PB-B3C-R2 Report — Verification Repair & Paired Teacher-Value Identification

**Classification:** `RETROSPECTIVE_DEVELOPMENT_ON_EXPOSED_WORKERS` (OpenPack v1.0.0, DOI `10.5281/zenodo.8145223`, commit `0485a97c508c74018320dfc3eb90a1b6bc2d7d54`).  
**Official matching reference:** `scipy.optimize.linear_sum_assignment` (SciPy `1.17.0`, native `np.inf` forbidden edges per SciPy `>=1.4.0` docs).  
**Freeze commit:** `434c138c38306e4064fe7c938618f6363fb555eb`. All prior artifacts preserved untouched.  
**R1 errata:** [CMJ_PBB3CR2_R1_ERRATA.json](CMJ_PBB3CR2_R1_ERRATA.json) (`ERR-B3CR2-01..05`).

---

## 1. Tasks 2–3 — Matched Linear Transfer & Teacher Correction Decomposition (`15579830`, `0:0`)

- **Strict one-to-one nonoverlapping bijections (`full`, seed 42):** `7,313 / 7,313` (`100%` feasible, `0` infeasible strata, **`0` duplicate / `0` self / `0` overlap** violations for both random derangement and min-cost pose derangement).
- **Matched `(α, λ)` selected via two-anchor-worker LOWO (`U0109 ↔ U0111`) against ACTUAL displacement:**

| Feature Set | `(α*, λ*)` | `A_correct` | `C_pose_wrong` | `E_actual_mean` | `B_rand_wrong` | `D_teacher_mean` | `max quad err` |
|---|---|---:|---:|---:|---:|---:|---:|
| `raw_hc160` | `(10000, 0.25)` | **`0.132982`** | `0.133286` | `0.133502` | `0.133844` | `0.133862` | **`6.55e-17`** |
| **`aa_hc160`** | `(10000, 0.25)` | **`0.132572`** | `0.132845` | `0.133137` | `0.133456` | `0.133485` | **`9.06e-17`** |

- **Exact quadratic teacher decomposition (`R(λ) - R(0) = 2λA + λ²B`):** max error **`6.55e-17` / `9.06e-17`** (`<= 1e-10` by 6–7 orders of magnitude).
  - `raw_hc160`: anchor OOF `A=-0.001899, B=0.007518, cos=-0.0408, λ*_opt=0.2526` (`U02` oracle descriptive: `cos=-0.0336, λ*_opt=0.1411`).
  - `aa_hc160`: anchor OOF `A=-0.002038, B=0.007649, cos=-0.0434, λ*_opt=0.2665` (`U02` oracle descriptive: `cos=-0.0325, λ*_opt=0.1410`).
- **Paired 30s session-block pooled-MSE bootstrap (`B=1000`, recomputing pooled numerator/denominator each replicate, `p_floor=0.001`):**
  - `aa_hc160`:
    - `A_correct - B_rand_wrong`: **`-0.000884`**, CI `[-0.001180, -0.000583]`, `p_floor=0.001`
    - `A_correct - C_pose_wrong`: **`-0.000273`**, CI `[-0.000402, -0.000159]`, `p_floor=0.001`
    - `A_correct - E_actual_mean`: **`-0.000565`**, CI `[-0.000880, -0.000243]`, `p_floor=0.001`
    - `A_correct - actual_only`: **`-0.000056`**, CI `[-0.000256, +0.000123]`, `p_floor=0.526` *(indistinguishable from 0 at current sample size)*
  - `raw_hc160`: identical pattern (`-0.000862 / -0.000304 / -0.000519`, all `p_floor=0.001`; vs `actual_only -0.000061, p_floor=0.494`).

---

## 2. Task 4 — Strict Fold-Isolated Neural Probe Reversal (`15579831`, `0:0`, 5 Paired Seeds)

Normalization, target stats, one-to-one pairings, encoder, and probe were fitted **exclusively inside each LOWO fold** (`U0109`-only / `U0111`-only), then refitted on full anchors after selection.

| Arm (`full`, 5 seeds) | `sel α` (LOWO) | `α=10k` MSE | **`edf=10` MSE** | `native` MSE | `effR` |
|---|---:|---:|---:|---:|---:|
| `C_direct_correct` | `100,000` | `0.1687` | `0.1528` | `0.1718` | `46.2` |
| `C_direct_pose_wrong` | `100,000` | `0.1447` | `0.1408` | `0.1560` | `40.7` |
| `C_direct_random_wrong` | `100,000` | `0.1395` | `0.1396` | `0.1562` | `35.9` |
| **`D_inst_correct`** | `100,000` | **`0.1358`** | **`0.1354`** | — | **`79.3`** |
| `D_inst_pose_wrong` | `100,000` | `0.1381` | `0.1374` | — | `79.1` |
| `D_inst_random_wrong` | `100,000` | `0.1394` | `0.1399` | — | `72.8` |
| **`E_phys_correct`** | `100,000` | `0.1409` | **`0.1349`** | **`0.1502`** | **`54.7`** |
| `E_phys_pose_wrong` | `100,000` | `0.1402` | `0.1375` | `0.1539` | `51.6` |
| `E_phys_random_wrong` | `100,000` | `0.1395` | `0.1395` | `0.1605` | `44.4` |

- **Key resolution:** Once fold-isolated, **every single arm (`9/9`) selects `sel α = 100,000`** (eliminating R1's pre-LOWO `α=100` / `α=1,000` artifact).
- **At common feasible `effective_df = 10.0` (numerical `α` inversion):** **`E_phys_correct` (`0.1349`) beats `D_correct` (`0.1354`), `E_pose_wrong` (`0.1375`), `E_random_wrong` (`0.1395`), AND `C_correct` (`0.1528`)!** On native heads, `E_phys_correct` (`0.1502`) also beats `E_pose_wrong` (`0.1539`), `E_random_wrong` (`0.1605`), and `C_correct` (`0.1718`).

---

## 3. Limitations & Scope

- Retrospective development on already-exposed workers (`U0206/0208/0209`); zero population-level worker claims and zero sealed evaluation.
- Only `2` paired anchor workers (`U0109`, `U0111`); gain of `A_correct` over `actual_only` in linear space is small (`-0.000056`, CI spans `0`).
- PoseWarper stage-2 external temporal provenance limitation preserved (`ISS-05`).
- Common `edf=10` comparison is evaluated on seed 42; selection association vs causal mechanism remains bounded by 2 anchor workers.

---

## 4. Verification & Resources

- **Slurm jobs:** `15579830` (CPU Tasks 2–3, `0:0`, `07:05`, `1.98 GiB`), `15579831` (GPU Task 4, `0:0`, `16:37`, `2.34 GiB`, `0.277` GPU-h).
- **Blind zero-import verifier & 8 real artifact corruptions (`15579978_0..8`):** clean **`9/9 PASSED`** ([CMJ_PBB3CR2_FINAL_VERIFICATION_RECEIPT.json](CMJ_PBB3CR2_FINAL_VERIFICATION_RECEIPT.json), zero production imports, blind to corruption identity; `raw_targets=0.0`, `decomp_err=9.06e-17`, `aa_hc160_mix=2.90e-9`, `same_seed42_ckpts=6.65e-6 <= 1e-4`); **`8/8` real artifact corruptions rejected (`exit=1`)** ([CMJ_PBB3CR2_CORRUPTION_RECEIPT.json](CMJ_PBB3CR2_CORRUPTION_RECEIPT.json)).
- **Resource accounting:** GPU `0.277 / 20.0` GPU-h, CPU `~1.15 / 40.0` core-h, peak RAM `2.34 / 32.0` GiB, downloads/installs `0` ([CMJ_PBB3CR2_RESOURCE_ACCOUNTING.json](CMJ_PBB3CR2_RESOURCE_ACCOUNTING.json)).

**STOP after PB-B3C-R2. No architecture search or autonomous research decisions.**
