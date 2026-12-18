# TIL-1-V Execution Report — Interaction Validity and Transfer Observability Audit

**Date:** 2026-12-18  
**Starting Commit:** `6ebfb2a1a2c1f78436a15764b9da6f3d368cf933` (`codex/acmmm-mm11`)  
**Recommendation:** **`CURRENT TIL FORMULATION REQUIRES RESEARCHER REVISION` (`D-088`)**  
**Preserved Decisions:** `D-071`–`D-087` preserved; all historical `til1-results/` outputs remain unmodified; `mosi.pkl['valid']`, `mosi.pkl['test']`, `mosi_raw['test']`, `sims.pkl['train']`, `sims.pkl['valid']`, `ds006040 sub-010..029`, and HAC videos remain sealed/unacquired.

---

## 1. Task A — Implementation Fidelity Audit

Completed in [TIL_1V_A_IMPLEMENTATION_FIDELITY_AUDIT.md](TIL_1V_A_IMPLEMENTATION_FIDELITY_AUDIT.md). Key classifications:
- **CONFIRMED DEFECT:** (i) `metrics.py :: EPS = 1e-7` NLL clipping caps extreme target NLL at `16.1181` (distorting `HUST_LODO_30HZ` and `MMSA` target losses); (ii) `TIL_1B_ACQUISITION_AND_GATE_B.md` documented `30/11/11` MOSI train videos while `mmsa_adapter.py` used `32/10/10`.
- **PROTOCOL DEVIATION:** `hust_adapter.py` evaluated `target_assess` on `[136, 160)` (`5.44s–6.40s`) instead of `source_assess` positions `[111, 135)` (`4.44s–5.40s`).
- **DESIGN LIMITATION:** (i) `add_cap` (`h=60`) was weaker than `add_indep` on HUST; (ii) HUST `source_assess` evaluates held-out blocks of the **same 18 physical recordings** as `source_train` (`group_id = f"{rec_id}__{role}"`); (iii) `MROAdaptedClassifier` omits MRO's residual loss/multi-stage optimization; (iv) `pickle.load` in `mmsa_adapter.py` deserializes full dicts into RAM before slicing `["train"]`/`["test"]` (logical isolation only); (v) `til1_replay.py` counted HUST LODO configs rather than unique dataset families.

---

## 2. Task B — Strong Additive & Unimodal Comparator Audit (5 Seeds, Group-Macro NLL)

Exact seeded refitting (`til1v_runner.py`) reproduced all historical `sa` and `ta` logits with **`max_abs_diff = 0.00e+00`** across all 5 configs × 5 seeds × 8 models.

| Config | `add_cap` vs `int_erm` (Clipped / Unclipped $G_{\text{src}}$) | `add_selected` vs `int_erm` (Unclipped $G_{\text{src}}$ \| $G_{\text{tgt}}$ \| Wins) | `uni_selected` vs `int_erm` (Unclipped $G_{\text{src}}$ \| $G_{\text{tgt}}$ \| Wins) | `add_selected` Temp-Scaled ($G_{\text{src}}$ \| $G_{\text{tgt}}$) | `add_cap` vs `frozen_res` ($G_{\text{src}}$) |
|---|---|---|---|---|---|
| **`HUST_LODO_5HZ`** (`add_indep` 5/5) | `-0.0010` / `-0.0010` | **`-0.0163 ± 0.0066`** (`0/5`) \| `+0.4730 ± 0.3034` | `+0.0342 ± 0.0151` (`5/5`) \| `-0.1462` | `-0.0022` \| `-30.8845` | `+0.0277 ± 0.0035` (`5/5`) |
| **`HUST_LODO_10HZ`** (`add_indep` 4/5, `add_joint` 1/5) | `+0.0809` / `+0.0809` | **`-0.0059 ± 0.0323`** (`1/5`) \| `-0.1921 ± 0.1444` | `+0.0906 ± 0.1088` (`5/5`) \| `+0.1526` | `+1.0728` \| `+1.6007` | `+0.0691 ± 0.0089` (`5/5`) |
| **`HUST_LODO_20HZ`** (`add_indep` 4/5, `add_joint` 1/5) | `+0.0680` / `+0.0680` | **`-0.0185 ± 0.0239`** (`1/5`) \| `+0.1009 ± 0.3498` | `+0.0622 ± 0.0218` (`5/5`) \| `+0.1887` | `+0.0963` \| `+1.2858` | `+0.0772 ± 0.0151` (`5/5`) |
| **`HUST_LODO_30HZ`** (`add_indep` 5/5) | `+0.0201` / `+0.0201` (`ta`: `-0.0974` / `-0.1912`) | **`-0.0690 ± 0.0168`** (`0/5`) \| `-0.3581 ± 1.2719` | `-0.0195 ± 0.0249` (`1/5`) \| `+1.3509` | `+0.4128` \| `+19.7283` | `+0.0329 ± 0.0100` (`5/5`) |
| **`MMSA_MOSI_TO_SIMS`** (`add_cap` 3/5, `add_joint` 2/5) | `+0.0075` / `+0.0075` (`ta`: `+1.8974` / **`+14.1161`**) | **`+0.0103 ± 0.0174`** (`3/5`) \| `+7.6767 ± 8.0095` | `+0.0099 ± 0.0156` (`3/5`) \| `-8.7044` | `+0.0086` \| `+6.1360` | `+0.0005 ± 0.0015` (`1/5`) |

**Key Finding:** On HUST Motor, multimodal fusion beats the best unimodal model (`G_uni > 0` on `5HZ`, `10HZ`, `20HZ`), **but `int_erm` never beats `add_selected` (`add_indep`/`add_joint`) on `source_assess` (`G_add_sel` is negative on all 4 LODO folds)**! Thus HUST's positive `G_source` was an artifact of comparing against capacity-bottlenecked `add_cap`. Source-select temperature scaling is unstable (`T -> exp(-3)`) on near-ceiling `source_select` splits.

---

## 3. Task C — HUST Temporal & Recording-Level Audit

- **Recording Identity:** All source roles use chronological blocks from the **same 18 physical recordings** (`6.40s` each); `source_assess` is a held-out temporal block (`[111, 135)`), not an independent source recording.
- **Time-Matched `[111, 135)` vs Historical `[136, 160)` Target Blocks (Unclipped NLL | bAcc):**
  - `5HZ`: `add_indep` `3.2956` (`0.336`) vs `3.3178` (`0.340`); `int_erm` `2.6204` (`0.333`) vs `2.8449` (`0.333`).
  - `10HZ`: `add_indep` `0.5746` (`0.764`) vs `0.5410` (`0.782`); `int_erm` `0.7949` (`0.794`) vs `0.7576` (`0.807`).
  - `20HZ`: `add_indep` `0.6504` (`0.779`) vs `0.5966` (`0.785`); `int_erm` `0.6455` (`0.815`) vs `0.5073` (`0.828`).
  - `30HZ`: `add_indep` `2.6588` (`0.675`) vs `2.8955` (`0.668`); `int_erm` `3.0859` (`0.625`) vs `3.2536` (`0.651`).
  - `cc` and `gc` re-pairing on `[111, 135)` preserved `unimodal_a` strictly (`0.0` shift) and changed `int_erm` NLL by `< 0.025`.

---

## 4. Task D — MMSA Feature Provenance & Observability Audit

**Gate D Decision: `FEATURE PROVENANCE UNRESOLVED`** (`til1v_mmsa_audit.json`):
- **Language / Text Mismatch:** `mosi.pkl['train']` is **English** (`"A LOT OF SAD PARTS"`), whereas `sims.pkl['test']` is **Mandarin Chinese** (`"这事结婚前咱俩不是说好了？"`). After `source_train` standardization, `text_768d` has `z_sa_abs_max = 4.85` (`0.0%` `|z| > 10`) on MOSI vs `z_ta_abs_max = 81.75` (`z_ta_per_dim_abs_mean_max = 69.08`) on SIMS.
- **Audio Feature & Scale Mismatch:** `mosi` `audio_25d` has `tr_raw_mean_range = [-86.08, 2734.15]` and `tr_raw_std_range = [0.0074, 120.18]`, whereas `sims` `audio_25d` is per-utterance zero-centered (`ta_raw_mean_range = [-5.40e-6, +3.65e-5]`, `ta_raw_std_range = [0.0458, 73.09]`). After `source_train` standardization, **`38.64%` of SIMS `audio_25d` entries exceed `|z| > 10`** (`z_ta_q99 = 691.67`, `z_ta_abs_max = 2,522.55`), explaining the catastrophic `unimodal_b` target NLL (`7.3562` clipped) and `int_erm` unclipped target loss (`14.12` diff vs `add_cap`).

---

## 5. Task E — Complete Independent Replay & Negative Tests

- **Independent Replay (`acmmm/til/verification/til1v_replay.py`):** Verified **`18,400`** metric checks across all historical `til1d` and new `til1v` splits/models/temperatures/interventions with **`max_abs_diff = 1.42e-14`** and `max_unimodal_a_shift = 0.0`.
- **Unique Dataset Family Gates:** `unique_dataset_families = ["HUST", "MMSA"]`; `criterion_1_three_families = False`; `criterion_2..5 = ["HUST"]` (`1/2` datasets).
- **Negative Tests (`acmmm/til/tests/test_til1v.py`):** **`5/5` pass** — confirms fail-closed `ValueError` on corrupted gain, corrupted comparator selection, split group leakage, and invalid/cross-class donor permutations.

---

## 6. Task F — HAC Technical Preflight

Completed in [TIL_1H_HAC_EXECUTION_PROPOSAL.md](TIL_1H_HAC_EXECUTION_PROPOSAL.md) (`0` B downloaded, `0` GPUh). Requires an isolated Python `3.10.19` + `torch 2.0.1+cu118` + `mmcv-full 1.2.7` + `mmaction2 0.13.0` + `soundfile 0.11.0` + `imageio` environment (`~19–26 GB` RGB+Audio transfer, `~2–4` A6000 GPUh, optical flow excluded).

---

## 7. Task G — Cross-Dataset Evidence Matrix & Final Recommendation

| Dimension | HUST Motor (`4` LODO configs) | MMSA (`MOSI -> CH-SIMS`) | Audit Classification |
|---|---|---|---|
| 1. Apparent $G_{\text{src}}$ vs `add_cap` | `+0.0201` to `+0.0809` (`10,20,30HZ`) | `+0.0075 ± 0.0120` | **COMPARATOR-SENSITIVE** (HUST) / **NOT SUPPORTED** (MMSA) |
| 2. $G_{\text{src}}$ vs `add_selected` | **`-0.0690` to `-0.0059`** (`0/4` positive) | `+0.0103 ± 0.0174` | **NOT SUPPORTED** |
| 3. Fusion vs `uni_selected` ($G_{\text{uni}}$) | `+0.0342` to `+0.0906` (`5,10,20HZ`) | `+0.0099 ± 0.0156` | **ROBUST TO AUDIT** (HUST additive fusion) |
| 4. Transport loss of useful interaction | N/A (`G_add_sel <= 0` on source) | N/A (`G_src < 0.02`) | **NOT SUPPORTED** |
| 5. Marginal modality degradation | Severe on `5HZ`/`30HZ` (`unimodal_a` `2.70`/`4.60`) | Severe on `audio` (`38.64%` `|z|>10`) | **ROBUST TO AUDIT** (HUST) / **FEATURE-PROVENANCE LIMITED** (MMSA) |
| 6. Calibration sensitivity | Temp-scaling unstable on near-ceiling `source_select` | Clipped vs unclipped `G_tgt`: `1.90` vs `14.12` | **CALIBRATION-SENSITIVE** |
| 7. EMAP non-additivity | `+0.0537` to `+0.2568` on `source_assess` | `-0.0011 ± 0.0012` | **ROBUST TO AUDIT** (non-additive readout, but no gain over `add_indep`) |
| 8. Dependence interventions (`cc`/`gc`) | `< 0.025` NLL change (stationary spectral prototypes) | Audio near-chance (`bAcc=0.482`) | **DESIGN LIMITED** |
| 9. Recording / grouping / provenance | Same 18 physical recordings across source roles | English vs Mandarin; incompatible audio | **DESIGN LIMITED** (HUST) / **FEATURE-PROVENANCE LIMITED** (MMSA) |

**Final Recommendation:** **`CURRENT TIL FORMULATION REQUIRES RESEARCHER REVISION`** (`D-088`). Neither dataset demonstrates verified source interaction gain over a strong source-selected additive comparator (`add_indep`/`add_joint`), and `MMSA` suffers unresolved cross-lingual/cross-scale feature provenance mismatch. Do not proceed to `TIL-1-H` or `TIL-2` without researcher revision of the benchmark selection, additive comparator contract (`add_indep` vs `add_cap`), and calibration/clipping metric contract.

---

## 8. Resource Accounting (TIL-1-V)
- **GPU-hours:** `0.0` (`<= 0`).
- **CPU-core-hours:** `~0.22` (`365.4s` `til1v_runner` + `21s` MMSA audit + `11s` replay/tests on 2 cores; `<= 8`).
- **New transfer:** `0` B (`<= 0` B).
- **Additional persistent storage:** `4,208,984` B (`4.01 MiB` under `acmmm-data/til1v-results/`; `<= 500 MB`).
