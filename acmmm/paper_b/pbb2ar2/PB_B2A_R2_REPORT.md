# PB-B2A-R2 V3 Report — Full Corrected Qualification

**Classification:** `RETROSPECTIVE_DEVELOPMENT_ON_EXPOSED_WORKERS` (OpenPack v1.0.0, DOI `10.5281/zenodo.8145223`, commit `0485a97c508c74018320dfc3eb90a1b6bc2d7d54`).  
**Prior exposure:** `U0206/0208/0209` were exposed during PB-B1, PB-B2A, PB-B2A-R1, and PB-B2A-R1V. All findings are retrospective development on exposed workers, NOT sealed confirmation.  
**Preserved history:** Frozen V2 protocol/code (`8d4b5f8f...`), PB-B2A `PAUSE`, PB-B2A-R1, PB-B2A-R1V, and Direction A `ARCHIVED_PAUSED` are preserved untouched.  
**V3 freeze & solver fix:** Protocol V3 frozen at `24aa4d124d8eba2f7a55e421a4cb0e7508b39797` before scoring; V3.1 solver patch (`b[-1]=0` bias gauge + BFGS fallback + unrounded tiny grad/error norms) committed at `d0c56adeb2d45b5472a31ef61bf671c2ced43465`.  
**Access boundary:** ONLY S1 visual (`U0101/0102/0104`, 14 sessions) and exposed U02 visual+IMU (`U0206/0208/0209`, 15 sessions). Zero anchors, IMU-only workers, sealed workers, target-label fitting, downloads, installations, or neural training.

---

## 1. Temporal Fidelity & Attrition

- **Pre-sort raw timestamp audits:**
  - `openpack-operations-1hz` (29 sessions, `55,245` rows): `non_mono=0`, `dup=0`, `max_raw_gap_ms=1000.0`.
  - `kinect/2d-kpt` (29 sessions, `834,550` annotations): `n_invalid_geom=0`, `non_mono=0`, `dup=0`, `max_raw_gap_ms=2602.0`.
  - `atr01–04` (15 sessions, 60 files): `non_mono=0`, `dup=0`, `max_raw_gap_ms=30.0`.
- **Operation interval semantics & null/gap breaks:** `op1hz` slots represent `[cur_ts, cur_te + 1000)` ms. Null IDs `{8100: 132, 8200: 66}` break runs (`end_terminal_events_excluded=564`, `null_intervened_same_box_transitions=32`, `non_contiguous_same_box_transitions=32`).
- **Internal + endpoint coverage enforced** (`max_kpt_gap_ms=500`, `max_atr_gap_ms=200`, `min_kpt=10`, `min_atr=30/sensor`):
  - `h=1s`: `regA valid=4989`, `regB valid=4958`, `regC valid=4635` (kpt internal `3`, left endpoint `2`).
  - `h=3s` (primary): `regA valid=4965`, `regB valid=4864`, `regC valid=3923` (kpt internal `6`, left endpoint `2`).
  - `h=5s`: `regA valid=4843`, `regB valid=4182`, `regC valid=2907` (kpt internal `3–5`, endpoint `1–2`).
- **External limitation:** PoseWarper 2D keypoint temporal receptive field remains `EXTERNAL_PROVENANCE_UNAVAILABLE`; all visual findings are paired with raw ATR IMU. `U0107 S0400` doc mismatch (`ISS-06`) preserved verbatim.

---

## 2. Structured Null & Power Validation (6 × 500 synthetic repetitions, 200 perms each)

| Suite | Metric | Value | Interpretation |
|---|---|---:|---|
| `iid_gaussian_null` | FPR@0.05 | `0.054` | Nominal |
| `multi_stratum_imbalanced_null` | FPR@0.05 | `0.062` | Nominal |
| `dependent_worker_mean_shift_null` | FPR@0.05 | `0.054` | Controls Simpson's confounding |
| `sparse_stratum_null` | FPR@0.05 | `0.040` | Nominal (degenerate strata skipped) |
| `shared_nuisance_only_cm_null` | `cm_unrest` rej / `cm_joint_min` FPR | `1.000` / `0.036` | `cm_spearman=+0.821` from nuisance `Z`; `joint_min` controls FPR |
| `shared_predictive_cm_power` | `cm_joint_min` power@0.05 | `1.000` | High power (`mean_p=0.00498`) |

---

## 3. Inference & Successor-Specific Correspondence (`h=3s`, 1000 perms × 5 seeds)

Symmetric `0.5 / 0.5` worker attribution fixes V2's first-worker bug. Pair eligibility is explicitly separated from permutation exchangeability.

| Regime | Mode | Strata | Pairs | `ctx_vis` (`p_max`) | `ctx_imu` (`p_max`) | `wb_vis` / `wb_imu` | `cm_spearman` (`ws_null`) | `cm_joint_min` (`p_max`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **regC** | `within_worker` | 22 | 10,215 | `+0.1094` (`0.002`) | `+0.1368` (`0.002`) | `+0.1061` / `+0.1533` | `+0.5077` (`+0.2057`) | **`+0.4165` (`0.002`)** |
| **regC** | `within_session` | 22 | 5,326 | `+0.1137` (`0.003`) | `+0.1373` (`0.002`) | `+0.1132` / `+0.1533` | `+0.4952` (`+0.2008`) | **`+0.3769` (`0.002`)** |
| **regC** | `cross_session` | 17 | 4,889 | `+0.0901` (`0.025`) | `+0.1934` (`0.001`) | `+0.0964` / `+0.2020` | `+0.5217` (`+0.2199`) | **`+0.5064` (`0.003`)** |
| **regC** | `cross_worker` | 14 | 32,809 | `+0.0704` (`0.015`) | `+0.0412` (`0.022`) | `+0.0597` / `+0.0315` | `+0.4407` (`+0.1938`) | `+0.0522` (`0.187`) |
| **regC** | `within_worker_timing` | 26 | 6,586 | `+0.1160` (`0.005`) | `+0.1406` (`0.002`) | `+0.1094` / `+0.1628` | `+0.4368` (`+0.1061`) | **`+0.3949` (`0.002`)** |
| **regB** | `within_worker` | 33 | 17,626 | `+0.0981` (`0.009`) | `+0.1486` (`0.001`) | `+0.0846` / `+0.1432` | `+0.5091` (`+0.1525`) | **`+0.4235` (`0.001`)** |
| **regB** | `cross_session` | 23 | 8,286 | `+0.0901` (`0.018`) | `+0.1394` (`0.004`) | `+0.0863` / `+0.1364` | `+0.5250` (`+0.1650`) | **`+0.4831` (`0.002`)** |
| **regB** | `cross_worker` | 21 | 55,470 | `+0.0226` (`0.292`) | `+0.0802` (`0.004`) | `+0.0144` / `+0.0637` | `+0.4102` (`+0.1569`) | `+0.1315` (`0.061`) |
| **regA** | `within_worker` | 35 | 18,144 | `+0.1270` (`0.003`) | `+0.1995` (`0.001`) | `+0.1167` / `+0.1893` | `+0.5110` (`+0.1529`) | **`+0.4784` (`0.001`)** |
| **regA** | `cross_worker` | 26 | 57,144 | `+0.0251` (`0.413`) | `+0.0166` (`0.270`) | `+0.0099` / `+0.0015` | `+0.4149` (`+0.1600`) | `+0.1077` (`0.168`) |

- **Per-worker & LOWO (`regC_h3`):** Every worker (`U0206/0208/0209`) and every LOWO drop is positive across `vis`, `imu`, `cm`, and `jmin` (`drop_U0206 jmin=+0.5246 p=0.005`, `drop_U0208 jmin=+0.4206 p=0.004`, `drop_U0209 jmin=+0.3185 p=0.012`).
- **What each CM diagnostic identifies:**
  - `cm_spearman_unrest`: general shared cross-modal structure (predictive OR nuisance).
  - `cm_spearman_within_succ`: residual shared structure beyond discrete successor label (nuisance/sub-state/timing); **alone cannot prove successor-discriminative shared structure**.
  - `cm_joint_min_delta` (paired-label perm preserving `(Xv, Xi)` alignment): successor-discriminative signal in the aligned joint representation under `H0: y ⊥ (Xv, Xi)` — strongly positive within-worker, cross-session, and timing-controlled (`p <= 0.003`), **but weak/non-significant cross-worker at `h=3s` (`regC +0.0522 p=0.187`, `regB +0.1315 p=0.061`, `regA +0.1077 p=0.168`)**.
  - `cm_same_minus_diff_corr`: null everywhere (`regC` within-worker `+0.0126, p=0.8901`).

---

## 4. Source-Only Prediction (`h=3s`, matched S1 vs fixed-A sensitivity)

All **20 L2 arms** (240 inner LOWO folds + 20 final fits) satisfied strict KKT `grad_inf <= 6.55e-8` (target `<= 1e-6`). All 2×3 LL decomposition errors are `<= 4.44e-16` (target `<= 1e-10`).

| Regime / S1 training | S1 edges | Arm | `T_s1` | Raw LL | Cal LL | Brier | Top-1 | Top-3 | MRR |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `regC_matched_s1` | 16 | `smoothed_trans_cur_h1` | `1.023` | `1.4774` | `1.4473` | `0.3114` | `0.8242` | `0.9984` | `0.9194` |
| `regC_matched_s1` | 16 | `history` | `0.954` | `1.2865` | `1.3440` | `0.3266` | `0.8242` | `0.8581` | `0.8571` |
| `regC_matched_s1` | 16 | `history_visual` | `0.975` | `1.3569` | `1.3885` | `0.3111` | `0.8294` | `0.8597` | `0.8623` |
| `regC_fixedA_sens` | 25 | `history` | `1.043` | `1.2853` | `1.2387` | `0.3198` | `0.8206` | `0.8581` | `0.8559` |
| `regC_fixedA_sens` | 25 | `history_visual` | `1.067` | `1.4755` | `1.3914` | `0.3147` | `0.8268` | `0.8592` | `0.8583` |
| `regB_matched_s1` | 21 | `smoothed_trans_cur_h1` | `0.936` | `1.0872` | `1.1513` | `0.3011` | `0.8321` | `0.9980` | `0.9080` |
| `regB_matched_s1` | 21 | `history` | `1.153` | `1.4120` | `1.2375` | `0.3100` | `0.8297` | `0.8768` | `0.8661` |
| `regB_matched_s1` | 21 | `history_visual` | `1.068` | **`1.1912`** | **`1.1247`** | **`0.2813`** | **`0.8454`** | `0.8784` | `0.8764` |
| `regA_matched_s1` | 25 | `smoothed_trans_cur` | `0.958` | `1.0512` | `1.0894` | `0.3113` | `0.8242` | `0.9949` | `0.9017` |

- **Key regime-matching discovery:** Under `regC_fixedA_sensitivity` (`25` edges), `dev × rare` drives `66.6%` of `hv - h` deterioration (`raw_dLL=+0.19015`), reproducing R1V. Under `regC_matched_s1` (`16` edges), **`dev × rare` disappears (`-3.2%`) and `dev × unseen` drives `96.2%`** (`+0.0677 / +0.0704`). Under `regB_matched_s1` (`21` edges), adding visual **improves** raw LL (`-0.22076`), cal LL (`-0.11280`), Brier (`0.3100→0.2813`), and top-1 (`0.8297→0.8454`).
- **Smoothed transition baselines** dominate Top-3 (`0.995–0.998`) and MRR (`0.901–0.919`), outperforming L2 probes on ranking across all regimes.
- **Flat bias-ray sensitivity (zero-count S1 classes):** Independent refit (`regC_matched_s1`, `history_visual`) matched the training objective (`0.029502` vs `0.02950219`, `diff ~2e-7`) and KKT (`g < 1e-8`) while out-of-sample U02 `rawLL` drifted by `0.0063–0.0105` nats because unregularized biases `b_k -> -inf` for zero-count S1 classes are strictly non-identifiable.

---

## 5. Verification & Resource Accounting

- **Slurm job `15570479`:** `COMPLETED` (`0:0`), `00:47:55` wall, `47:26.277` TotalCPU (`0.791` core-h), MaxRSS `894,984K` (`0.85 GiB`), GPU `0`.
- **Standalone zero-import verifier (`pbb2ar2_v3_standalone_verify.py`):** **`16/16 PASSED`** (`CMJ_PBB2AR2_V3_FINAL_VERIFICATION_RECEIPT.json`). Preserved Attempt 1 (`14/15`) and Attempt 2 (`14/15`) receipts documenting the flat zero-count bias ray (`b_k -> -inf`). Verifies exact raw feature parity (`0.0`), raw `regC_h3` eligibility across all 6 workers, KKT across all 20 L2 arms (`max_g=6.55e-8`), objective parity (`<= 1e-6`), 2×3 LL decomposition (`4.44e-16`), 5×1000 perms, symmetric worker attribution, and all 6×500 synthetic suites.
- **Budget check:** CPU `~0.95 / 20.0` core-h (incl. fast-check, diagnostics & verifiers); RAM `0.85 / 32.0` GiB; GPU `0`; new private `~0.0001 / 1.0` GiB (logs only); downloads/installs `0`.

**STOP after PB-B2A-R2.**
