# PB-B2A-R1V — Complete Repairs & Genuine Independent Verification Report

- **Stage:** PB-B2A-R1V (**STOP after PB-B2A-R1V**)
- **Final Classification:** **`VERIFIED_WITH_EXPLICIT_EXTERNAL_LIMITATIONS`** (ready for full PB-B2A-R2 retry; Direction A `ARCHIVED_PAUSED`; historical PB-B2A `PAUSE` preserved)
- **Freeze commit:** `1b0e7cb70f2fb67d5ef3650caaca488a32fbf24c`
- **Standalone zero-import raw-data verifier:** **`11/11 PASSED`** ([`CMJ_PBB2AR1V_FINAL_VERIFICATION_RECEIPT.json`](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion/acmmm/paper_b/pbb2ar1v/CMJ_PBB2AR1V_FINAL_VERIFICATION_RECEIPT.json))
- **Finalized R2 protocol:** [`CMJ_PBB2AR2_FINAL_PROTOCOL.json`](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion/acmmm/paper_b/pbb2ar1v/CMJ_PBB2AR2_FINAL_PROTOCOL.json) (`READY_NOT_EXECUTED`)

## 1. Raw-Data Fidelity & Regime Eligibility (Task 1)
- **Timestamp fidelity (`29` kpt sessions, `15` ATR sessions):** `atr_non_mono=0`, `atr_dup=0`, `atr_max_gap_ms=30.0`; `kpt_non_mono=0`, `kpt_dup=0`, `kpt_max_gap_ms=2602.0` (single 2.6 s keypoint gap documented for R2).
- **Eligibility counts (`h=3 s`):** boundary `A=4,973`, `B=4,890`, `C=3,949`; sensor-valid `A=4,973`, `B=4,890`, `C=3,949` (`0` attrition from sensor gaps at `h=3 s`).
- **Independent raw feature reconstruction (`U0206/S0100`, box `1`, `100->200`):** `raw_vis_feat_26d max_err = 0.0`, `raw_imu_feat_56d max_err = 0.0` (tol `1e-10`).

## 2. Solver & Synthetic Resolution (Task 2)
- **Historical vs stable log-softmax solver (`h=3 s, C=1.0`, zero prob clipping):**
  - Historical (`ftol=1e-11`): `LL_h=1.174178`, `LL_hv=1.312610`, `delta=+0.138432`
  - Stable (`ftol=1e-14, gtol=1e-9`): `LL_h=1.170647`, `LL_hv=1.307379`, `delta=+0.136732` (`grad_inf=9.55e-9 / 5.43e-9`, `max_fd_err=1.13e-11`)
  - Max per-event prob diff: `0.0379` (`h`), **`0.1433`** (`hv`) — confirming strict KKT tolerances are essential.
- **Worker-centered synthetic Simpson's check:** **`vis_obs = +0.7621, imu_obs = +0.6692 (p=0.0033)`** (original uncentered failure `+0.0454, p=0.0033` preserved in R1).

## 3. Statistical Correctness, Per-Worker & LOWO (Task 3, strict `Regime C`)
- **Exact exhaustive enumeration (`n=6`, `720` perms):** `exact_p = 0.100000`, `null_mean = 0.000000` (independent match `<= 1e-6`).
- **Null calibration (`20` synthetic nulls):** `FPR = 0.100`, `mean_p = 0.453`.
- **Per-worker & LOWO `Regime C` (`n_perm=1000`, node-level permutations):**

| Subset | Strata / Pairs | `ctx_bal` Visual (`p`) | `ctx_bal` IMU (`p`) | Cross-Modal `r` (`null`, `p`) |
|---|---|---|---|---|
| `U0206` | `10 / 4,667` | `+0.0840 (0.044)` | `+0.0472 (0.194)` | `+0.4662 (+0.058, 0.001)` |
| `U0208` | `4 / 2,291` | `+0.0724 (0.160)` | `+0.2350 (0.001)` | `+0.6750 (+0.283, 0.001)` |
| `U0209` | `8 / 3,435` | `+0.1468 (0.014)` | `+0.1775 (0.005)` | `+0.6018 (+0.315, 0.001)` |
| `drop_U0206` | `12 / 5,726` | `+0.1467 (0.005)` | `+0.1670 (0.003)` | `+0.6072 (+0.306, 0.001)` |
| `drop_U0208` | `18 / 8,102` | `+0.1096 (0.002)` | `+0.1045 (0.006)` | `+0.5059 (+0.167, 0.001)` |
| `drop_U0209` | `14 / 6,958` | `+0.0695 (0.053)` | `+0.1515 (0.001)` | `+0.4635 (+0.116, 0.001)` |

Every single worker and every single LOWO subset stays **positive** across visual, IMU, and cross-modal correspondence!

## 4. Joint 2×3 Rare-Edge Overconfidence Table (Task 4, `h=3 s, C=1.0`, `n=2,568`)
| Cell | `n` | `dLL` (`%`) | `conf` `h→hv` | `H` (bits) `h→hv` | `p(y)` `h→hv` | `acc` `h→hv` | `Brier` `h→hv` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `canonical × common` | `2,117` | `+0.0081 (5.9%)` | `.982→.978` | `.127→.138` | `.981→.976` | `.995→.993` | `.006→.011` |
| `canonical × rare` | `1` | `+0.0000 (0.0%)` | `.778→.758` | `1.34→1.33` | `.778→.758` | `1.00→1.00` | `.061→.077` |
| `deviation × common` | `2` | `-0.0007 (-0.5%)` | `.979→.960` | `.173→.260` | `.015→.038` | `.000→.000` | `1.93→1.85` |
| **`deviation × rare (1–4)`** | **`127`** | **`+0.0989 (72.3%)`** | **`.906→.931` ↑** | **`.476→.299` ↓** | **`.074→.058` ↓** | **`.102→.079` ↓** | **`1.69→1.79` ↑** |
| **`deviation × unseen (0)`** | **`321`** | `+0.0305 (22.3%)` | `.839→.796` ↓ | `.725→.744` ↑ | **`.034→.112` ↑** | **`.009→.143` ↑** | **`1.70→1.52` ↓** |

This directly confirms **overconfidence** (`conf` up, `entropy` sharply down, `p_true` down) on `deviation × rare (1–4)` (`72.3%` of total `dLL`), while visual features **actually improved** `p_true` (`3.3×`), `acc` (`15×`), and Brier on `deviation × unseen (0)`!

## 5. External Limits & Resources
- **Preserved external limitations:** `ISS-05` (PoseWarper temporal RF), `ISS-06` (`U0107 S0400` doc mismatch), `ISS-12` (box-start elapsed time for streaming deployment).
- **Resources:** CPU `~0.04/10.0` core-h (`120.87s`), GPU `0`, new private `0 B` (`22.39/25.0 GiB` cumulative), downloads/installs `0`, anchors/IMU-only/sealed untouched.

**STOP after PB-B2A-R1V.**
