# PB-B2B Report — Predictive Capability and Underestimation Audit

**Classification:** `RETROSPECTIVE_DEVELOPMENT_ON_EXPOSED_WORKERS` (OpenPack v1.0.0, DOI `10.5281/zenodo.8145223`, commit `0485a97c508c74018320dfc3eb90a1b6bc2d7d54`).  
**Prior exposure & preserved history:** `U0206/0208/0209` were previously exposed (PB-B1 through PB-B2A-R2 V3). R2 V3 (`9df2941f...`), failed receipts, and Direction A `ARCHIVED_PAUSED` are preserved untouched.  
**Freeze commit:** `534c63880e51712cfc9179ba4f7009e66aa5a6d8` (before any PB-B2B scoring).  
**Errata:** [CMJ_PBB2B_R2_ERRATA.json](CMJ_PBB2B_R2_ERRATA.json) (`ERR-01` optimistic ranking ties, `ERR-02` unregularized zero-count class bias rays, `ERR-03` tie-aware Spearman ranks).  
**Access boundary:** ONLY S1 visual (`U0101/0102/0104`, 14 sessions) and exposed U02 visual+IMU (`U0206/0208/0209`, 15 sessions). Zero target-label fitting, anchors, IMU-only workers, sealed workers, downloads, installations, or neural training.

---

## 1. R2 Corrections & Errata Impact

1. **Optimistic ranking tie inflation (`ERR-01`):** Exact uniform tie-expected Top-k/MRR exposes massive inflation in R2 V3's smoothed transition baselines (`324` tied rows in `regC_matched_s1`):
   - `smoothed_trans_cur_h1` (`regC_matched_s1`): optimistic `Top-3=0.9984` vs tie-expected **`0.8668`** (**`+0.1317` inflation**); MRR inflation **`+0.0557`**. Across all 4 suites, inflation is **`+0.1115..+0.1339` Top-3** and **`+0.0348..+0.0557` MRR**. After correction, smoothed baselines tie rather than dominate L2 probes on ranking.
2. **Elimination of zero-count class bias rays (`ERR-02`):** Strictly convex L2 penalty on **both** `W` and `b` guarantees a unique finite global minimum `(W*, b*)` with symmetric `sum(b)=0`. Across all **28 L2 arms** (336 inner LOWO folds + 28 final fits): `max_g <= 1.58e-8`, `|sum(b)| <= 7.4e-14`, `max_decomp_err <= 5.55e-17`.
3. **Tie-aware Spearman (`ERR-03`):** `scipy.stats.rankdata(method="average")` used unconditionally.

---

## 2. Synthetic Identification Validation (500 reps × 200 perms, actual code paths)

| Condition | `within_worker` (`vis`/`imu`/`conj`/`jmin`) | `cross_session` (`vis`/`imu`/`conj`/`jmin`) | `cross_worker` (`vis`/`imu`/`conj`/`jmin`) |
|---|---|---|---|
| `null_with_nuisance_and_shifts` | `.034/.036/.016/.032` | `.040/.056/.022/.038` | `.060/.052/.032/.056` |
| **`visual_only_predictive`** | `.992/.052/`**`.052`**`/`**`.944`** | `.992/.048/`**`.048`**`/`**`.842`** | `.996/.054/`**`.054`**`/`**`.936`** |
| **`imu_only_predictive`** | `.050/.994/`**`.050`**`/`**`.954`** | `.058/.988/`**`.058`**`/`**`.872`** | `.052/.998/`**`.052`**`/`**`.940`** |
| `shared_predictive` | `.996/.998/.994/1.000` | `.988/.992/.982/.998` | `.996/.996/.992/1.000` |
| `complementary_predictive` | `.996/.968/.966/1.000` | `.984/.932/.920/.996` | `.994/.960/.954/.994` |

**Identification limits demonstrated quantitatively:**
- `cm_joint_min_delta` (`jmin`) **falsely triggers 84.2%–95.4%** on single-modality-only data (`visual_only` / `imu_only`), so it tests *joint* predictive association, **not** shared both-modality predictive information.
- **Conjunction test `p_conj = max(p_vis, p_imu)`** (Berger's intersection-union test) controls FPR strictly at **`0.048–0.058`** on single-modality-only data and achieves **`0.920–0.994`** power when both modalities are predictive — **but cannot distinguish shared vs complementary mechanisms**.

---

## 3. Feature Ladder & Controlled Evaluation (`regC_h3`, 5 × 1000 perms)

Compact causal ladder: **`F0`** (recovered R2: 26-d kpt, 56-d IMU), **`F1`** (body-relative torso-normalized geometry 26-d; orientation-robust IMU motion + inter-sensor corr 54-d), **`F2`** (ordered 3-bin temporal pyramids & dynamics: 30-d visual, 44-d IMU), **`F3`** (`F1+F2`: 56-d visual, 98-d IMU). Common events across `h=1,3,5`: `n=1454` (`regC`), `n=2020` (`regB`).

| Feature | Mode | `ctx_vis` (`p_max`) | `ctx_imu` (`p_max`) | `conj_p` | `jmin` (`p_max`) | `cm_spearman` |
|---|---|---:|---:|---:|---:|---:|
| **F0** | `within_worker` | **`+0.1094` (`0.003`)** | **`+0.1368` (`0.002`)** | **`0.003`** | **`+0.4165` (`0.002`)** | `+0.5077` |
| **F0** | `cross_session` | `+0.0901` (`0.021`) | `+0.1934` (`0.001`) | **`0.021`** | `+0.5064` (`0.002`) | `+0.5217` |
| **F0** | `cross_worker` | `+0.0704` (`0.018`) | `+0.0412` (`0.025`) | **`0.025`** | `+0.0522` (`0.181`) | `+0.4407` |
| **F1** | `within_worker` | `+0.0619` (`0.049`) | `+0.1163` (`0.002`) | `0.049` | `+0.3709` (`0.003`) | `+0.2852` |
| **F1** | `cross_worker` | `+0.0619` (`0.071`) | `+0.0491` (`0.011`) | `0.071` | `+0.1140` (`0.099`) | `+0.2721` |
| **F2** | `within_worker` | `+0.0279` (`0.133`) | `+0.1058` (`0.002`) | `0.133` | `+0.2777` (`0.003`) | `+0.4383` |
| **F2** | `cross_worker` | `+0.0103` (`0.247`) | `+0.0365` (`0.088`) | `0.247` | `+0.1227` (`0.067`) | `+0.3672` |
| **F3** | `within_worker` | `+0.0443` (`0.055`) | `+0.1102` (`0.002`) | `0.055` | `+0.3181` (`0.004`) | `+0.4140` |
| **F3** | `cross_worker` | `+0.0312` (`0.095`) | `+0.0406` (`0.031`) | `0.095` | `+0.1393` (`0.047`, **Holm `0.141`**) | `+0.3629` |

- **Negative incremental effects within-worker:** Every engineered feature (`F1/F2/F3`) **decreased** within-worker and cross-session similarity relative to `F0` (`Δvis = -0.0475..-0.0815`, `Δimu = -0.0205..-0.0310`, `Δjmin = -0.0455..-0.1388`).
- **Modest cross-worker `jmin` lift does NOT survive multiplicity or conjunction:** `F3` raised cross-worker `jmin` (`+0.0522 → +0.1393`, unadjusted `p=0.047`, Holm-3 `p=0.141`; causal past-only norm `+0.1777 p=0.030`), but `conj_p=0.095` and **`U0206_U0209` remains weak/null across ALL features** (`conj_p=0.566–0.582`). By contrast, `U0208_U0209` is strong on `F0` (`vis=+0.1515, imu=+0.1861, conj_p=0.009`).
- **Common events (`n=1454`)** confirm the same ordering across `h=1,3,5s` (`F0 > F3` within-worker everywhere).

---

## 4. Source-Only Prediction (`h=3s`, strictly convex `L2(W,b)`)

| Suite | Edges | Arm | Raw LL | Cal LL | Brier | Top-1 | Tie-Exp Top-3 | Opt Top-3 (+infl) | Tie-Exp MRR (+infl) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `regC_matched` | 16 | `smoothed_trans_cur_h1` | `1.4774` | `1.4473` | `0.3114` | `0.8276` | `0.8668` | `0.9984` (`+0.1317`) | `0.8638` (`+0.0557`) |
| `regC_matched` | 16 | `history` | `1.2046` | **`1.2624`** | `0.3295` | `0.8211` | `0.8586` | `0.8586` (`0.0000`) | `0.8701` (`0.0000`) |
| `regC_matched` | 16 | `history_visual_F0` | `1.2855` | `1.3196` | **`0.3097`** | **`0.8305`** | `0.8654` | `0.8654` (`0.0000`) | `0.8656` (`0.0000`) |
| `regC_matched` | 16 | `history_visual_F3` | `1.4346` | `1.4607` | `0.3522` | `0.8138` | `0.8472` | `0.8472` (`0.0000`) | `0.8516` (`0.0000`) |
| `regB_matched` | 21 | `smoothed_trans_cur` | `1.0184` | **`1.0711`** | `0.3048` | `0.8297` | `0.8845` | `0.9960` (`+0.1115`) | `0.8703` (`+0.0352`) |
| `regB_matched` | 21 | `history_visual_F1` | **`0.9811`** | `1.1846` | `0.3236` | `0.8277` | `0.8824` | `0.8824` (`0.0000`) | `0.8674` (`0.0000`) |
| `regB_matched` | 21 | `history_visual_F2` | `0.9957` | `1.1968` | `0.3306` | `0.8269` | `0.8792` | `0.8792` (`0.0000`) | `0.8665` (`0.0000`) |

- On `regB_matched_s1`, `F1`/`F2` improve calibrated LL over `history` (`-0.0672 / -0.0550`) and `F0` (`-0.0409 / -0.0287`), whereas on `regC_matched_s1`, **all visual arms worsen calibrated LL relative to `history`** (`+0.0218` to `+0.1984`).

---

## 5. Verification, Resources & Remaining Limitations

- **Slurm job `15570905`:** `COMPLETED` (`0:0`), `00:50:41` wall, `50:08.882` CPU (`0.836` core-h), MaxRSS `1.01 GiB`, GPU `0`.
- **Standalone zero-import verifier (`pbb2b_standalone_verify.py`):** **`8/8 PASSED`** ([CMJ_PBB2B_FINAL_VERIFICATION_RECEIPT.json](CMJ_PBB2B_FINAL_VERIFICATION_RECEIPT.json)), including exact raw `F0`/`F1` parity, analytical tie-expected MRR, strict convexity KKT & `sum(b)=0` across all 28 L2 arms, **exact LL parity with NO flat ray**, 2×3 LL decomposition (`<=5.55e-17`), synthetic identification calibration, and `5×1000` perms.
- **Budget:** CPU `~0.98 / 30.0` core-h; RAM `1.01 / 32.0` GiB; GPU `0`; new private `<1 MiB / 1.0 GiB`; downloads/installs `0`.
- **Limitations:** Only 3 exposed U02 workers (`U0206_U0209` pair weak across all features), PoseWarper temporal RF `EXTERNAL_PROVENANCE_UNAVAILABLE`, `conj` cannot distinguish shared vs complementary mechanisms, and hand-crafted kinematics do not exhaust fine-grained visual/IMU manipulation cues.

**STOP after PB-B2B. No redirection decision.**
