# PB-S1B Report — Stale Visual Interference and Transition Headroom

- **Classification:** Retrospective development audit, descriptive only (`WEAR sbj_1..17`, zero `sbj_0`/sealed access, zero retraining).
- **Freeze commit:** `edcdbcc143dfa2f0e2e64790879039d9094da0e3` (fix commits: `c5aa8cb`, `9b53b51`, `25fe890`, `088c8c3`).
- **Reused checkpoints:** `100` S1A `A–E` (`4 rots × 5 seeds × 5 arms`) + `20` historical `pbasy/checkpoints/method1_*.pt` (`IMU-only`).

## 1. S1A Verification Repair (`CMJ_PBS1B_S1A_AUDIT_RECEIPT.json`)

- **PASSED (`all_passed: true`)**:
  - `140/140` training schedule totals reconstructed: **`0` mismatches**.
  - `140/140` split memberships audited: **`0` mismatches** (`sbj_0` excluded, train/eval disjoint).
  - Aggregate & 10,000-draw paired participant bootstrap replay: **`max_err = 0.0`**.
  - Real WEAR inference replay (`A–E`, `seed 42`, `4` rotations, `fixed0/fixed4/iid_uniform_0_8`, **`255` sequences**): **`max_f1_err = 0.0`**.
  - Blind mutations caught: **`5/5`** (`metrics`, `schedules`, `checkpoint_params`, `split_membership`, `ci_endpoints`).

## 2. Primary `fixed4` Results (2s visual delay; `10,000` paired participant bootstrap, `n=17`)

Transition counts across `sbj_1..17`: **`pooled = 1,093`** (`fg_to_bg = 546`, `bg_to_fg = 544`, `fg_to_fg = 3`).

| Arm / Mode | Macro-F1 (19) | FG-F1 (18) | Acc | CE | `pc03_acc` (0–3 rows) | Seg F1@50 (no-bg) | Edit (no-bg) | False chg / 1k stable | Delay d1 (cap 12) | Miss m1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `IMU` | 0.5765 | 0.5692 | 0.6666 | 1.7419 | **0.4186** | 0.0973 | 0.1266 | 58.52 | 4.80 | 0.259 |
| `A_N` | **0.6679** | 0.6622 | 0.7421 | 1.3427 | **0.2103** | 0.1036 | 0.1314 | 62.16 | 5.67 | 0.184 |
| `A_Z` (shift) | 0.3711 | 0.3568 | 0.5312 | 2.3963 | **0.4158** | 0.0320 | 0.0690 | 82.80 | 5.35 | 0.350 |
| `A_M` (shift) | 0.3829 | 0.3698 | 0.5253 | 2.3517 | **0.4006** | 0.0325 | 0.0640 | 89.74 | 5.41 | 0.346 |
| `A_S` (priv) | 0.6994 | 0.6935 | 0.7734 | 1.1190 | 0.5120 | 0.1236 | 0.1415 | 56.46 | 3.46 | 0.148 |
| `B_N` | 0.6316 | 0.6251 | 0.7201 | 1.3294 | 0.3475 | 0.1043 | 0.1391 | 55.49 | 4.97 | 0.215 |
| `C_N` | 0.6596 | 0.6541 | 0.7396 | **1.2165** | 0.3000 | **0.1110** | **0.1444** | 56.39 | 5.15 | 0.196 |
| `D_N` | 0.6389 | 0.6329 | 0.7241 | 1.2630 | 0.3698 | 0.0927 | 0.1244 | 64.81 | 4.72 | 0.202 |
| `E_N` | 0.6528 | 0.6471 | 0.7322 | 1.1920 | 0.3420 | 0.0960 | 0.1256 | 63.58 | 4.83 | 0.192 |

Note: `Z` (zero projected visual embeddings, keeping count & delay metadata) and `M` (remove all visual arrivals & metadata) are distribution-shift interventions, not deployable models.

### Primary `fixed4` Paired Contrasts (`macro_f1_19`, `10,000` draws, W/T/L)

- `D_N - A_N = -0.028913` (`[-0.0545, -0.0054]`, `5/0/12`)
- `C_N - A_N = -0.008215` (`[-0.0281, +0.0105]`, `5/0/12`)
- `D_N - C_N = -0.020698` (`[-0.0346, -0.0064]`, `4/0/13`)
- `A_N - IMU = +0.091340` (`[+0.0449, +0.1425]`, `13/0/4`)
- `C_N - IMU = +0.083124` (`[+0.0407, +0.1274]`, `14/0/3`)
- `D_N - IMU = +0.062426` (`[+0.0239, +0.1025]`, `13/0/4`)
- `A_N - A_Z = +0.296809` (`[+0.2596, +0.3321]`, `17/0/0`)
- `A_N - A_M = +0.285007` (`[+0.2474, +0.3203]`, `17/0/0`)
- `C_N - C_Z = +0.216237` (`[+0.1789, +0.2510]`, `17/0/0`)
- `C_N - C_M = +0.199801` (`[+0.1619, +0.2341]`, `17/0/0`)
- `D_N - D_Z = +0.211307` (`[+0.1755, +0.2452]`, `17/0/0`)
- `D_N - D_M = +0.189506` (`[+0.1540, +0.2226]`, `17/0/0`)

## 3. Simple Baselines & Headroom at `fixed4`

- **Fixed probability mixtures (`(1-w)·IMU + w·MM`):**
  - `A`: `w=0.0: 0.5765`, `0.25: 0.6005`, **`0.5: 0.6818`**, `0.75: 0.6767`, `1.0: 0.6679`
  - `C`: `w=0.0: 0.5765`, `0.25: 0.5990`, `0.5: 0.6611`, **`0.75: 0.6667`**, `1.0: 0.6596`
  - `D`: `w=0.0: 0.5765`, `0.25: 0.5960`, `0.5: 0.6443`, **`0.75: 0.6468`**, `1.0: 0.6389`
- **Fixed causal EMA (`γ·p_t + (1-γ)·ema_{t-1}`):** `A g0.5=0.6686 / g0.8=0.6684`, `C 0.6593 / 0.6604`, `D 0.6397 / 0.6392`.
- **Diagnostic label-informed per-row IMU/MM oracle (descriptive only):** `A=0.7885`, `C=0.7634`, `D=0.7457`.

## 4. Independent Verification (`CMJ_PBS1B_VERIFY_RECEIPT.json`)

- Standalone zero-production-import verifier **`7/7 PASSED`**, **`6/6` blind mutations caught**:
  - `reversed_cis = 0`
  - `98` contrasts replayed (10k boot): `max_boot_err = 0.0`
  - `transition_counts_exact = true` (`1093 / 546 / 544 / 3`)
  - `future_leak_n_before_cutoff = 0.0`, `z_visual_invariance_err = 0.0`, `m_visual_invariance_err = 0.0`, `s_equals_fixed0_err = 0.0`
  - `z_diff_from_n = 14.15`, `m_diff_from_z = 1.33`

## 5. Resources & Limitations

- Total GPU-h (incl. 3 failed + 1 cancelled): **`0.631 / 8.0 GPU-h`** (`completed only: 0.259 GPU-h`).
- Peak RSS: **`1.49 / 32.0 GiB`**. Private: **`516 KiB / 5.0 GiB`**. Public: **`1.8 MiB / 10.0 MB`**. Zero downloads/installs.
- Complete numerical tables: `CMJ_PBS1B_RESULTS.json` and `CMJ_PBS1B_COMPARISON_TABLE.csv`.
- Limitations: retrospective development cohort (`n=17`), `fg_to_fg` has only `3` transitions across `sbj_1..17`; `Z`/`M` are out-of-distribution interventions; oracle is strictly non-deployable diagnostic headroom.
