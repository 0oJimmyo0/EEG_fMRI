# PB-B3C Report — First Cross-Modal Predictive Transfer Pilot

**Classification:** `RETROSPECTIVE_DEVELOPMENT_ON_EXPOSED_WORKERS` (OpenPack v1.0.0, DOI `10.5281/zenodo.8145223`, commit `0485a97c508c74018320dfc3eb90a1b6bc2d7d54`).  
**Official sensor/method references:** OpenPack ATR-TSND151 (`atr01`=R wrist, `atr02`=L wrist, `atr03`=R upper arm, `atr04`=L upper arm; `~30.3–32.5 Hz`, `acc[g]`, `gyro[deg/s]`, `quat`), I-JEPA/V-JEPA (`github.com/facebookresearch/ijepa`, `github.com/facebookresearch/jepa`).  
**Freeze commit:** `3cd018fc9f6b49e8fe2894e8c2dfe08e1293de43`. All prior artifacts preserved untouched.  
**Role isolation:** Visual teachers frozen from `U0101/0102/0104` (PB-B3B-R2 seed-42 checkpoints; zero anchor exposure). Unlabeled IMU-only SSL on `U0106` (`3,439` windows). Unlabeled paired anchors on `U0109/0111` (`7,313/0` strictly disjoint). Exposed eval ONLY on `U0206/0208/0209` (`8,469/0` strictly disjoint, IMU-only inference, zero target fitting/norm/tuning). Zero labels on `U0106/0109/0111`; zero sealed access. PoseWarper provenance limitation preserved (`ISS-05`).

---

## 1. Task 1 — Bounded PB-B3B-R2 Corrections (`15576491`, `0:0`)

- **Exact per-output weighted-Gram masked Ridge vs explicit valid-row slicing:** `max_diff = 1.654e-7` (`explicit_valid_row_parity_ok: false` against `1e-10` threshold — preserved verbatim, zero tolerance relaxation; floating-point conditioning rounding at `α=1000`).
- **Corrected 3s replay:** `last_frame=0.1185` (was `0.1183`), `last3_ar=0.1101`, `full_context=0.1081` (was `0.1077`).
- **Common-cutoff `3s` vs `6s` (`n_S1=4,942`, `n_U02=4,295`):** `3s=0.09953` vs `6s=0.09356` (**`Δ = -0.00597` MSE**, `MAE: 0.1965 → 0.1942`) — confirming the `6s` gain is NOT a cutoff-population artifact.
- **Pose-matched negative reuse audit:** `6,277 / 9,841` unique targets (`reuse_ratio=0.6378`, `max=6`, `q50/q90/q99=[1, 3, 4]`), L2 match distance `q10/q50/q90/q99 = [0.109, 0.211, 0.508, 2.857]`.

---

## 2. Synchronization, Leakage & Budgets

- **Raw post-cutoff mutation leakage test (BOTH modalities):** `imu_ctx_diff = 0.0`, `vis_fut_diff = 6.113` (`passed = True`).
- **Disjointness:** `anchors 7,313 / 0`, `eval_U02 8,469 / 0` (`max(imu_ctx_raw_ts) < t_hi <= min(vis_fut_raw_ts)`).
- **Nested balanced block sampling:** `64 ⊂ 256 ⊂ 1024 ⊂ 7,313` interleaved across all `10` `(U0109/U0111 × S0100..S0500)` strata.

---

## 3. Cross-Modal Pilot Results (`full` Budget, 3s Masked Displacement, S1→U02)

| Model / Arm | `p3` MSE | `p3` MAE | `p1` MSE | `nat3` MSE | `rev` / `frame` / `lfp` |
|---|---:|---:|---:|---:|---|
| *`persistence_zero_disp`* | `0.1401` | `0.2119` | — | — | — |
| *`anchor_mean_disp`* | `0.1401` | `0.2132` | — | — | — |
| `A_static_quat_only_ridge` | `0.1404` | `0.2142` | `0.0763` | — | — |
| `A_last_frame_imu_ridge` | `0.1372` | `0.2155` | **`0.0734`** | — | — |
| **`A_handcrafted_imu_ridge`** | **`0.1355`** | `0.2194` | `0.0746` | — | — |
| `A_full_context_imu_ridge` | `0.1600` | `0.2535` | `0.0932` | — | — |
| `B_rand_imu` | `0.1390` | `0.2172` | `0.0765` | — | — |
| `B_imu_ssl_mtr` (`U0106`) | `0.1402` | `0.2165` | `0.0767` | — | — |
| `C_direct_paired_disp` | `0.2031` | `0.3025` | `0.1094` | `0.1705` | `0.2106 / 0.2065 / 0.2057` |
| `D_inst_vis_align` | `0.1410` | `0.2290` | `0.0766` | — | `0.1484 / 0.1452 / 0.1442` |
| **`E_vis_phys_future_distill`** | `0.1505` | `0.2411` | `0.0819` | **`0.1525`** | `0.1575 / 0.1546 / 0.1537` |
| `F_vis_jepa_future_latent` | `0.1533` | `0.2456` | `0.0795` | — | `0.1586 / 0.1567 / 0.1552` |
| `D_global_wrong` / `D_pose_neg` | `0.1416 / 0.1429` | — | `0.0772 / 0.0773` | — | — |
| **`E_global_wrong` / `E_pose_neg`** | `0.1405 / 0.1464` | — | `0.0765 / 0.0800` | **`0.1713 / 0.1675`** | — |
| `F_global_wrong` / `F_pose_neg` | `0.1407 / 0.1418` | — | `0.0770 / 0.0769` | — | — |

### Paired Budget Trajectory (`probe_3s_disp_mse` / `native_3s_disp_mse`)
- **`B=64`:** `B_rand=0.1436`, `B_ssl=0.1954`, `D=0.2022`, `E=0.2040 (nat 0.2116)`, `C=0.2223 (nat 0.2313)`, `F=0.2339`.
- **`B=256`:** `B_ssl=0.1435`, `B_rand=0.1441`, `D=0.1452`, `E=0.1485 (nat 0.1904 vs gwrong 0.2553 / pneg 0.1926)`, `F=0.1523`, `C=0.2391 (nat 0.2212)`.
- **`B=1024`:** `B_rand=0.1470`, `B_ssl=0.1475`, `D=0.1605`, `F=0.1626`, `E=0.1686 (nat 0.1842)`, `C=0.3810 (nat 0.3123)`.

### Key Paired Session-Block Bootstrap Contrasts (`full`, seed 42, `B=1000`)
- `E_vis_phys - C_direct`: **`-0.0577`**, CI `[-0.0629, -0.0529]`, `p=0.0`
- `F_vis_jepa - C_direct`: **`-0.0573`**, CI `[-0.0630, -0.0524]`, `p=0.0`
- `E_vis_phys - D_inst`: `+0.0088`, CI `[+0.0068, +0.0109]`, `p=0.0`
- `F_vis_jepa - D_inst`: `+0.0092`, CI `[+0.0075, +0.0110]`, `p=0.0`
- `F_vis_jepa - A_full_context_imu`: `-0.0115`, CI `[-0.0142, -0.0088]`, `p=0.0`

**Secondary semantic evaluation:** `SKIPPED_UNDER_FROZEN_ROLES` (new training workers `U0106/0109/0111` are strictly unlabeled).

---

## 4. Verdicts

- **IMU predictability:** `WEAK_BUT_REAL` (`A_handcrafted_imu_ridge=0.1355` vs `persistence=0.1401`, `-3.3%` MSE; `A_full_context=0.1600` overfits).
- **Visual transfer:** `BEATS_DIRECT_PAIRED_NN_BUT_NOT_HANDCRAFTED_OR_RANDOM_PROBE` (`E/F` crush `C` by `-0.057 MSE`, but 2-anchor neural overfitting leaves probes behind `A_handcrafted=0.1355` and `B_rand=0.1390`).
- **Predictive-vs-instantaneous advantage:** `NOT_SUPPORTED_ON_LINEAR_PROBES` (`D_inst=0.1410` beats `E=0.1505` and `F=0.1533`).
- **Pairing specificity:** `SUPPORTED_ON_NATIVE_DISTILL_HEAD_NOT_ON_PROBES` (`E` native **`0.1525`** beats `C=0.1705`, `E_global_wrong=0.1713`, AND `E_pose_matched_neg=0.1675`).
- **Static shortcut dependence:** `LOW_STATIC_QUAT_SHORTCUT_MILD_TEMPORAL_SENSITIVITY` (`A_static_quat=0.1404` fails to beat persistence; trained arms show `+0.003..+0.008` MSE drop under reversal/shuffles).
- **Method-development readiness:** `READY_FOR_REGULARIZED_CROSS_WORKER_METHOD_DESIGN` (target the clear bottleneck: **2-anchor-worker overfitting** via strong regularization, anchor diversity, or linear-anchored residual distillation).

---

## 5. Verification & Resources

- **Slurm GPU job `15576509`:** `COMPLETED (0:0)`, `01:05:19` wall, `02:20:15` CPU, `3.16 GiB` peak RSS, `1× RTX A6000` (`1.089` GPU-h).
- **Task 1 CPU job `15576491`:** `COMPLETED (0:0)`, `00:08:18` wall, `1.93 GiB` peak RSS.
- **Standalone verifier & corruptions (`15577073_0..5`):** clean **`7/7 PASSED`** ([CMJ_PBB3C_FINAL_VERIFICATION_RECEIPT.json](CMJ_PBB3C_FINAL_VERIFICATION_RECEIPT.json), zero production imports); **`5/5` real corruptions rejected (`exit=1`)** ([CMJ_PBB3C_CORRUPTION_RECEIPT.json](CMJ_PBB3C_CORRUPTION_RECEIPT.json)).
- **Coverage matrix:** **`10/10 COMPLETE`** ([CMJ_PBB3C_COVERAGE_MATRIX.json](CMJ_PBB3C_COVERAGE_MATRIX.json)).
- **Resource accounting:** GPU `1.089 / 20.0` GPU-h, CPU `~2.95 / 40.0` core-h, peak RAM `3.16 / 32.0` GiB, downloads/installs `0` ([CMJ_PBB3C_RESOURCE_ACCOUNTING.json](CMJ_PBB3C_RESOURCE_ACCOUNTING.json)).

**STOP after PB-B3C. No sealed evaluation or architecture search.**
