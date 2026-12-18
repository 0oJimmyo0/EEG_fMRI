# TIL-1 Final Report — Multi-Dataset Characterization of Multimodal Interaction Transportability

**Branch:** `codex/acmmm-mm11`  
**Decision:** **`PARTIAL SUPPORT — RESEARCHER REVIEW REQUIRED` (`D-087`)**  
**Preserved Decisions:** `D-071`–`D-086` preserved; `NeuroPlatonic`, `NC-0R`, `GT-2` remain closed; `mosi.pkl['valid']`, `mosi.pkl['test']`, `mosi_raw['test']`, and `ds006040 sub-010..029` remain sealed and untouched.

---

## 1. Benchmark Qualification Summary (Gates A & B)

| Benchmark Family | Status | Source Environment(s) | Target Environment | Modalities & Features | Sample / Group Counts |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **HUST Motor** (`MMDG_Benchmark` raw `.txt`) | **QUALIFIED** | 3 of `{5HZ, 10HZ, 20HZ, 30HZ}` (LODO) | Held-out speed condition | Triaxial vibration (`512-D` FFT) + Acoustic (`512-D` FFT) via `HUST_preprocess.py` & `data_loader_1d.py` | `1,584` train / `378` select / `432` source_assess (`18` groups) / `144` target_assess (`6` groups), `6` classes; chronological blocks with `1`-window (`1,024`-sample) margins |
| **MMSA (`MOSI -> CH-SIMS`)** (`casp_dataset.zip`) | **QUALIFIED** | `MOSI` (`mosi.pkl['train']` only, `52` videos) | `CH-SIMS` (`sims.pkl['test']`, `59` videos) | Non-zero mean-pooled Text (`768-D`) + Audio (`25-D`) | `736` train (`32` vids) / `215` select (`10` vids) / `323` source_assess (`10` vids) / `457` target_assess (`59` vids), `2` classes (`reg > 0`) |
| **HAC (Human-Animal-Cartoon)** | **BLOCKED** | — | — | `mmaction` import fails (`ModuleNotFoundError: No module named 'mmcv'`); `soundfile` & `imageio` missing in `venv-nifti` | `0` B downloaded; no silent encoder substitution performed |

---

## 2. Gate C — Official & Adapted Baseline Qualification (`seed=0`)

Verified in `acmmm/til/diagnostics/til1c_gate_c.py` (`til1c_gate_c.json`):
- **`HUST_LODO_30HZ`:** Official `MMDG_Benchmark/HUSTmotor/models/ERM_Model.py` 1D CNN positive control achieved `source_assess` group-macro NLL `0.1059` (`bAcc=0.9699`) and `target_assess` NLL `2.7368` (`bAcc=0.5069`). Capacity-matched `add_cap` (`69,606` params vs `int_erm` `70,150` params, `0.78% <= 5%` tolerance) achieved `source_assess` NLL `0.2194` (`bAcc=0.9606`) vs `int_erm` `0.2084` (`bAcc=0.9606`).
- **`MMSA_MOSI_TO_SIMS`:** `add_cap` (`55,262` params vs `int_erm` `55,106` params, `0.28% <= 5%` tolerance) achieved `source_assess` NLL `0.4816` (`bAcc=0.7614`) vs `int_erm` `0.4792` (`bAcc=0.7662`).

---

## 3. TIL-1D Multi-Dataset Results (5 Seeds: `0..4`, Group-Macro NLL)

### 3.1 Interaction Gain $G_e = \text{NLL}(f_{\text{add\_cap}}) - \text{NLL}(f_{\text{int\_erm}})$, Transport Loss, and EMAP Diagnostic

| Config | $G_{\text{source\_assess}}$ (Mean ± SD) | $G_{\text{target\_assess}}$ (Mean ± SD) | Transport Loss $G_{\text{src}} - G_{\text{tgt}}$ | EMAP $\Delta_{\text{src}}$ ($\text{EMAP}(f_{\text{int}}) - f_{\text{int}}$) | EMAP $\Delta_{\text{tgt}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`HUST_LODO_5HZ`** | `-0.0010 ± 0.0052` | `-0.2233 ± 0.3492` | `+0.2223 ± 0.3480` | `+0.0537 ± 0.0062` | `+0.0687 ± 0.0142` |
| **`HUST_LODO_10HZ`** | **`+0.0809 ± 0.0229`** | **`+0.1336 ± 0.0985`** | `-0.0527 ± 0.0773` | `+0.1583 ± 0.0725` | `-0.0143 ± 0.0137` |
| **`HUST_LODO_20HZ`** | **`+0.0680 ± 0.0101`** | **`+0.3985 ± 0.2247`** | `-0.3305 ± 0.2295` | `+0.2568 ± 0.1296` | `+0.0157 ± 0.0601` |
| **`HUST_LODO_30HZ`** | **`+0.0201 ± 0.0184`** | `-0.0974 ± 0.8317` | `+0.1175 ± 0.8451` | `+0.0720 ± 0.0599` | `+0.0547 ± 0.0824` |
| **`MMSA_MOSI_TO_SIMS`** | `+0.0075 ± 0.0120` | `+1.8974 ± 0.4047` | `-1.8899 ± 0.3987` | `-0.0011 ± 0.0012` | `+0.0066 ± 0.0132` |

### 3.2 All 8 Model Families (5-Seed Mean Group-Macro NLL | bAcc)

| Config | `unimodal_a` (`sa` / `ta`) | `unimodal_b` (`sa` / `ta`) | `add_indep` (`sa` / `ta`) | `add_joint` (`sa` / `ta`) | `add_cap` (`sa` / `ta`) | `int_erm` (`sa` / `ta`) | `mro_adapted` (`sa` / `ta`) | `frozen_add_plus_res` (`sa` / `ta`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`HUST_LODO_5HZ`** | `0.0718`/`2.6986` (`0.999`/`0.340`) | `0.1167`/`2.8006` (`0.983`/`0.279`) | `0.0213`/`3.3178` (`0.999`/`0.340`) | `0.0342`/`2.4985` (`1.000`/`0.315`) | `0.0366`/`2.6216` (`0.999`/`0.322`) | `0.0376`/`2.8449` (`0.999`/`0.333`) | `0.7724`/`2.4590` (`0.627`/`0.292`) | `0.0088`/`2.5344` (`1.000`/`0.339`) |
| **`HUST_LODO_10HZ`** | `0.2701`/`0.8174` (`0.946`/`0.776`) | `0.4489`/`1.0393` (`0.926`/`0.671`) | `0.2197`/`0.5410` (`0.963`/`0.782`) | `0.2826`/`0.8269` (`0.958`/`0.786`) | `0.3174`/`0.8913` (`0.953`/`0.765`) | `0.2365`/`0.7576` (`0.961`/`0.807`) | `0.8677`/`1.2640` (`0.611`/`0.500`) | `0.2484`/`0.7163` (`0.956`/`0.817`) |
| **`HUST_LODO_20HZ`** | `0.2344`/`0.6959` (`0.958`/`0.803`) | `0.4741`/`0.8155` (`0.895`/`0.637`) | `0.1502`/`0.5966` (`0.962`/`0.785`) | `0.2085`/`0.7753` (`0.957`/`0.717`) | `0.2403`/`0.9058` (`0.950`/`0.728`) | `0.1722`/`0.5073` (`0.961`/`0.828`) | `0.9080`/`1.3307` (`0.593`/`0.443`) | `0.1630`/`0.7488` (`0.958`/`0.788`) |
| **`HUST_LODO_30HZ`** | `0.1602`/`3.9410` (`0.975`/`0.485`) | `0.3011`/`1.4682` (`0.944`/`0.657`) | `0.1107`/`2.5962` (`0.974`/`0.668`) | `0.1963`/`2.7991` (`0.967`/`0.601`) | `0.1998`/`2.9437` (`0.966`/`0.585`) | `0.1797`/`3.0411` (`0.963`/`0.651`) | `0.9462`/`4.0533` (`0.603`/`0.356`) | `0.1669`/`2.8271` (`0.967`/`0.610`) |
| **`MMSA_MOSI_TO_SIMS`** | `0.4885`/`1.1887` (`0.758`/`0.481`) | `0.8015`/`7.3562` (`0.482`/`0.535`) | `0.5669`/`7.3789` (`0.716`/`0.534`) | `0.4895`/`5.5598` (`0.754`/`0.521`) | `0.4861`/`7.4753` (`0.763`/`0.546`) | `0.4786`/`5.5779` (`0.761`/`0.538`) | `0.8653`/`8.9314` (`0.703`/`0.501`) | `0.4856`/`7.4753` (`0.762`/`0.546`) |

### 3.3 Controlled Dependence Interventions (`cc` = class-conditional, `gc` = group-conditioned re-pairing)

- On **HUST Motor**, `549/576` (`cc`) and `552/576` (`gc`) observations changed pairing (`0` singleton strata). `unimodal_a` NLL was strictly invariant (`0.000` shift). However, `int_erm` NLL changed minimally under re-pairing (`sa` -> `sa_cc`: `0.2365` -> `0.2369` on `10HZ`, `0.1722` -> `0.1722` on `20HZ`), because HUST's stationary spectral signatures are homogeneous within `(health, speed)` blocks.
- On **MMSA**, `775/780` (`cc`, `0` singletons) and `657/780` (`gc`, `23` singletons) changed pairing; `unimodal_a` was strictly invariant (`0.000` shift), while `unimodal_b` (`audio`) was near-chance (`0.8015`, `bAcc=0.482`) on source and suffered severe marginal scale shift on target (`CH-SIMS` `ta=7.3562`).

---

## 4. Independent Numerical Replay & Progression Gate Audit

- **Independent Replay (`acmmm/til/verification/til1_replay.py`):** Replayed **6,500** metric checks across all 5 configs × 5 seeds × 8 models × 6 splits + EMAP subsets directly from `til1d_preds_private.npz` without importing `models_v2`, `metrics_v2`, or `til1d_runner`. **Max absolute difference: `2.66e-15`** (`status: VERIFIED`); `max_unimodal_a_repairing_shift: 0.0`.
- **Progression Criteria Assessment:**
  1. `>= 3` external benchmark families qualified: **NOT MET (`2/3`)** — `HAC` is `BLOCKED` by missing `mmcv`, `soundfile`, `imageio`.
  2. `G_source_assess >= 0.02` in `>= 2` real datasets: **NOT MET (`1/2`)** — Met on `HUST` (`10HZ +0.0809`, `20HZ +0.0680`, `30HZ +0.0201`), not met on `MMSA` (`+0.0075 ± 0.0120`).
  3. `>= 2` configs with transport loss `>= 0.02` spanning `>= 2` datasets: **NOT MET (`1/2` datasets)** — Only `HUST` (`5HZ +0.2223`, `30HZ +0.1175`), both with high cross-seed SD (`0.3480`, `0.8451`).
  4. Non-additive model behavior (EMAP or re-pairing): **MET** on `HUST` (`emap_sa_diff` `+0.0537` to `+0.2568`).
  5. `>= 1` stable-interaction positive control (`G_src >= 0.02` surviving on target): **MET** on `HUST` (`10HZ` `G_tgt=+0.1336`; `20HZ` `G_tgt=+0.3985`).

**Conclusion:** **`PARTIAL SUPPORT — RESEARCHER REVIEW REQUIRED` (`D-087`)**. Do not advance to `TIL-2` without researcher review of (i) adding `mmcv`/`soundfile`/`imageio` or an alternative 3rd multimedia benchmark family, and (ii) whether `MMSA`'s unaligned `MOSI`/`SIMS` audio scale mismatch requires per-domain feature standardization or a stronger bimodal benchmark.

---

## 5. Resource Accounting

- **Transfer:** `2.89 GiB` (`3,107,857,173` B: `234.4 MB` HUST + `2.87 GB` `casp_dataset.zip`; `<= 50 GB`).
- **Storage:** `4.18 GiB` (`4,492,795,776` B across `til1-hust`, `til1-mmsa`, `til1-results`; `<= 100 GB` additional / `<= 150 GB` peak).
- **Compute:** `0.0` A6000 GPU-hours (`<= 16`), `~0.42` CPU-core-hours (`408.1s` `til1d_runner` + `316s` `til1c_gate_c` + `27s` tests on 2 cores; `<= 40` CPU-core-hours).
