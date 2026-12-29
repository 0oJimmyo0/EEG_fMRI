# PB-B3B Report — Learned Temporal Predictive Representation Feasibility

**Classification:** `RETROSPECTIVE_DEVELOPMENT_ON_EXPOSED_WORKERS` (OpenPack v1.0.0, DOI `10.5281/zenodo.8145223`, commit `0485a97c508c74018320dfc3eb90a1b6bc2d7d54`).  
**JEPA official references:** `github.com/facebookresearch/ijepa`, `github.com/facebookresearch/jepa` (`torch.no_grad()` + `.detach()` stop-gradient target encoder, cosine EMA `m ∈ [0.996, 1.0]`).  
**Freeze commit:** `597e7b2bbfa1cc58e82bd82de3ece057739567ee` (before scoring). All prior stages preserved untouched.  
**Access boundary:** Trained ONLY on authorized S1 visual (`U0101/0102/0104`). `U0206/0208/0209` exposed diagnostic evaluation ONLY. Zero downloads, pretrained weights, target fitting, anchors, IMU-only, or sealed workers.

---

## 1. Explicit Verdicts

| Axis | Verdict | Evidence |
|---|---|---|
| **`PHYSICAL_PREDICTABILITY`** | **`NOT_SUPPORTED_BELOW_SIMPLE_BASELINES`** | `persistence` (`2.0647` / `3.9494`) and `source_mean` (`2.1661` / `3.4328`) beat ALL learned probes (`4.03–5.48` at `1s`, `6.77–10.25` at `3s`). |
| **`TEMPORAL_LEARNING`** | **`MODEST_ORDER_SIGNAL_IN_JEPA_AND_E`** | `F_jepa_ema` gains `+2.92 pp` vs temporally shuffled input (`0.4488 vs 0.4196`); `E_future_phys` `+3.02 pp` (`0.3547 vs 0.3245`); `C_sup` (`+0.63 pp`), `B_rand` (`+0.03 pp`), `D_mtr` (`-0.02 pp`) are mostly static-pose. |
| **`JEPA_INCREMENTAL_UTILITY`** | **`POSITIVE_AT_LAM0_NONE_AT_LAM1`** | Highest `effR=73.6`, best non-sup `lam0_t1=0.4488` (`+3.9 pp` vs `B_rand`, `+1.95 pp` vs `F0`), **but no gain under `λ=1` prior (`0.8246` vs `F0 0.8503`, `LL 1.4891 vs 1.4820`)**. |
| **`SEMANTIC_ANTICIPATION`** | **`NOT_SUPPORTED_UNDER_PROCEDURAL_PRIOR`** | No learned encoder beats `A_F0_linear` on `regC` `λ=1` Top-1 (`0.8246–0.8322 vs 0.8503`) or LL (`1.4891–1.4989 vs 1.4820`). |
| **`CROSS_MODAL_PILOT_READINESS`** | **`NOT_READY_FOR_CROSS_MODAL_PILOT`** | Visual temporal encoders do not yet clear persistence/mean on future motion OR `F0` under the procedural prior. |

---

## 2. R1 Follow-Up Corrections & Temporal Feasibility

- **R1 `100` paired training shuffles:**
  - `regC_h3 F0`: `obs_LL=1.5329` vs `shuf_LL=1.5299 (p=0.9901)`, `obs_T1=0.8503` vs `shuf_T1=0.8302 (p=0.0891)`.
  - `regB_h3 F0`: `obs_LL=1.1383` vs `shuf_LL=1.1381 (p=0.6040)`, `obs_T1=0.8325` vs `shuf_T1=0.8325 (p=1.0000)`.
- **Directed true-successor visual correction vs prior margin:** median positive overall (`+0.0415` `regC`, `+0.0501` `regB`), **negative on deviations** (`-0.0122` `regC`, `-0.1161` `regB`), vs prior margin `5.55` / `5.45` nats.
- **Temporal feasibility:** `29/29` fine-action `1Hz` files present; `cont_S1=8866`, `cont_U02=6512` continuous causal 3s-context windows (`1s` & `3s` future); `sem_S1(B/C)=2380/2006`, `sem_U02(B/C)=2484/1917`; zero future leakage (`diff=0.0`).

---

## 3. Matched-Backbone Pilot (`156,576` trainable params, 3 seeds `[42,1027,3407]`, 40 epochs, 1 RTX A6000)

| Arm | `phys_1s` MSE | `phys_3s` MSE | `effR` | `std_min` | `λ=0` T1 (shuf) | `λ=0` LL | `λ=1` T1 | `λ=1` LL | `no1000` | `noU0209` |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| *`source_mean`* | `2.1661` | **`3.4328`** | — | — | — | — | — | — | — | — |
| *`persistence`* | **`2.0647`** | `3.9494` | — | — | — | — | — | — | — | — |
| `A_F0_linear` | `3.9975` | `6.6485` | — | — | `0.4293` (—) | **`1.9881`** | **`0.8503`** | **`1.4820`** | — | — |
| `B_rand_frozen` | `4.0306` | `6.7734` | `30.9` | `0.1703` | `0.4098` (`0.4095`) | `2.4255` | `0.8312` | `1.4867` | `0.8526` | `0.8737` |
| `C_sup_successor` | `4.2235` | `6.8878` | `42.7` | `0.5634` | **`0.5109`** (`0.5046`) | `2.5693` | `0.8322` | `1.4989` | `0.8530` | `0.8742` |
| `D_masked_recon` | `4.8437` | `7.6197` | `32.6` | `0.0911` | `0.3919` (`0.3921`) | `2.7142` | `0.8247` | `1.4897` | `0.8530` | `0.8742` |
| `E_future_phys` | `5.4821` | `10.2543` | `14.3` | `0.1350` | `0.3547` (`0.3245`) | `2.2837` | `0.8273` | `1.4962` | `0.8528` | `0.8740` |
| **`F_jepa_ema`** | `4.1015` | `6.8418` | **`73.6`** | `0.5470` | `0.4488` (`0.4196`) | `2.3706` | `0.8246` | `1.4891` | `0.8531` | `0.8750` |

---

## 4. Verification & Resource Accounting

- **Slurm GPU job `15574280`:** `COMPLETED` (`0:0`), `00:06:47` wall on 1 RTX A6000 (`0.113 / 12.0` GPU-h), `0.116 / 30.0` core-h CPU, MaxRSS `2.52 / 32.0 GiB`.
- **Fail-closed zero-import verifier (`pbb3b_standalone_verify.py`):** **`8/8 PASSED`** ([CMJ_PBB3B_FINAL_VERIFICATION_RECEIPT.json](CMJ_PBB3B_FINAL_VERIFICATION_RECEIPT.json)) — `zero_future_leak_diff=0.0`, `n_params=156,576 <= 1M`, JEPA grad flow & EMA step0 update verified, `effR > 1`, `regB/regC` `100` training shuffles, finite physical baselines, and deliberate corruption caught.
- **Total budget:** `~0.113 / 12.0` GPU-h; `~0.30 / 30.0` CPU core-h (incl. fast-check/verify); RAM `2.52 / 32.0` GiB; new private `<1 MiB / 5.0 GiB`; public `<1 MB / 10.0 MB`; downloads/installs `0`.

**STOP after PB-B3B. No cross-modal training or redirection.**
