# A2-S8A Real-World Multimedia Validation and Benchmark Qualification Report

**Status:** `A2_S8A_COMPLETE_VERIFIED_STOP_AFTER_A2S8A`  
**Branch / Starting HEAD:** `codex/acmmm-audit` / `72ce69272f0accc6710e4e8b1a910f8d62b65a26`  
**Target Venue:** ACM MM 2027 Main Track  
**Execution Scope:** **Zero model training, zero fresh predictive outcomes, zero GPU hours, zero dataset payload downloads, zero terms accepted.**

---

## 1. Gate 0 — Preserved Corrected S7F-R Scientific Evidence (`A2S8A_GATE0_S7FR_RECONSTRUCTION_RECEIPT.json`)

Independent pure-stdlib reconstruction of all **24 H3 contrasts** from published per-seed values in `A2S7FR_SCIENTIFIC_RESULTS_RECEIPT.json` using exact analytical Student-`t` (`df=9`) critical values (`t_M24 = 4.269013`, `t_M138 = 5.537275`):

- **Exact parity:** `max_mean_err = 1.39e-17`, `max_ci24_err = 1.53e-16`, `max_ci138_err = 6.11e-15`.
- **Budget-interaction contrasts `Δ(4096 → 8192)`:** **`12 / 12` `stat_pos = True`** under **both `M=24` and `M=138`**, with **`10 / 10` seeds positive** on every single contrast (`+0.0493` to `+0.0751` nats).
- **Endpoint superiority `δ(8192)`:**
  - `MIF_ENS3` vs both `EXT_SUM_CVX` and `MEAN_FULL_CVX`: **`6 / 6` `stat_pos = True`** under both `M=24` and `M=138` (`9–10/10` seeds positive).
  - `MIF_SINGLE` vs `MEAN_FULL_CVX`: `ORIG (+0.0226)` and `TEMP (+0.0316)` stay `True` under `M=138`; `SHRINK (+0.0266)` is `True` under `M=24` and `False` under `M=138`.
  - `MIF_SINGLE` vs `EXT_SUM_CVX`: `TEMP (+0.0240)` stays `True` under `M=138`; `ORIG (+0.0142)` and `SHRINK (+0.0182)` are **inconclusive** under both `M=24` and `M=138` (`9/10` seeds positive).
- **Honest verification coverage note:** Gate 0 reconstructs published receipt statistics, *not* raw checkpoint predictions. In S7F-R Gate 4, CVX outer refits were independently reproduced for `B ∈ {512, 4096, 8192}` seed `42` and `SHRINK` calibration was verified on saved OOF logits for all 60 cases, whereas full nested `3×2` grid search, MIF training inside the zero-import script, `TEMP`/`LOGISTIC` independent replay, and a matched **`NL_ADD_ENS3`** control remain outstanding for **A2-S8B**.

---

## 2. Gate 1 — Audit of Existing Authorized Development Assets (`A2S8A_GATE1_EXISTING_REAL_DATA_AUDIT_RECEIPT.json`)

Audited `paper_a-a2s5/prepared/` (**official test and reserve sets completely untouched**):

- **Enrico (`screenshot + wireframe`, 20 classes):** `1,174` dev screens / `950` app+visual-disjoint groups (`237/191` sealed reserve, unextracted). ResNet-18 `512+512`. `49` issue screens excluded. Zero outer/inner group overlap. Caveats: rare classes (`calculator=5, camera=5`) constrain strict low-budget nested folds; pilot archive exposure uncertainty retained.
- **UCI HAR (`accelerometer + gyroscope`, 6 classes):** `7,352` dev windows / `21` participants (`2,947/9` official test sealed). Raw-signal blocks `144+72`. Zero outer/inner participant overlap. Caveat: small group count (`G=21`) produces wide paired t-intervals.
- **CMU-MOSI (`L+V` and `L+A`, binary sentiment):** `1,497` dev segments / `61` source videos (`686/31` official test sealed). GloVe `300`, FACET `35` (`35` NaN cells, fold-train median imputed), COVAREP `74`. Zero outer/inner video overlap. Caveat: speaker IDs unavailable; historically additive/language-dominated (`0/4` supported cells in S5) — retained as an essential **negative control**.

---

## 3. Gate 2 — Real-World Benchmark Qualification (`A2S8A_BENCHMARK_QUALIFICATION_LEDGER.json`)

| Benchmark | Modalities | Scale / Groups | Status | Role / Barrier |
|---|---|---|---|---|
| **Enrico** | Screenshot + Wireframe | `1,174` / `950` groups | **`QUALIFIED`** | Primary existing dev (strong interaction signal; rare classes) |
| **UCI HAR** | Accel + Gyro | `7,352` / `21` subjects | **`QUALIFIED`** | Primary existing dev (physical coupling; small `G=21`) |
| **CMU-MOSI** | L+V, L+A | `1,497` / `61` videos | **`QUALIFIED`** | Negative/additive-dominant existing control |
| **CMU-MOSEI** | L+V, L+A | `~23,453` / `1,000+` speakers | **`CONDITIONAL`** | **Best external scale-up**; verify processed feature size (`<4 GiB`) & split |
| **UR-FUNNY** | L+V+A (humor) | `16,514` / `1,741` talks | **`CONDITIONAL`** | Balanced binary ideal for calibration & budget curves; pin commit/license |
| **CREMA-D** | Audio + Video | `7,442` / `91` actors | **`CONDITIONAL`** | `ODbL v1.0`; `91` actors vs HAR `21`; needs `~8 GiB` + backbone extraction |
| **AVE** | Video + Audio | `4,143` clips (`41,430` segs) | **`CONDITIONAL`** | No formal OSS LICENSE file; `~5.7–7.7 GB` features |
| **Hateful Memes** | Image + Text | `10,000+` | **`BLOCKED`** | Gated DrivenData DLA not accepted; `img_clean`/group IDs unresolved (A2-H) |
| **MUStARD** | V+A+T (sarcasm) | `690` | **`BLOCKED`** | Missing episode IDs; official 5 folds leak all shows & speakers (A2-M) |
| **NLVR2** | 2 Photos + Text | `107,292` | **`UNSUITABLE`** | Unlicensed third-party image URLs (link rot); VLM task mismatch |

**Recommended shortlist for A2-S8B:**
- **Tier 1 (zero new downloads):** `Enrico`, `UCI HAR`, `CMU-MOSI` (`L+V`, `L+A` negative control).
- **Tier 2 (optional, after separate transfer approval):** `CMU-MOSEI` and `UR-FUNNY`.

---

## 4. Gate 3 — Proposed A2-S8B Protocol (`A2S8B_PROPOSED_PROTOCOL.json`)

Status: **`PROPOSED_NOT_EXECUTED_REQUIRES_SEPARATE_APPROVAL`**.
- **Primary estimand:** `delta(B) = NLL(CVX, B) - NLL(MIF, B)` and budget-interaction contrast `Delta(B_low -> B_high) = delta(B_high) - delta(B_low)`.
- **Matched controls:** `PREV`, `U1/U2`, `MEAN_LIN_ADD`, **`NL_ADD_SINGLE` AND `NL_ADD_ENS3`** (fixing S7F-R's missing nonlinear ensemble control!), converged `EXT_SUM_CVX` + `MEAN_FULL_CVX`, `MIF_SINGLE` + `MIF_ENS3`, optional `CONCAT`/`LRTF`.
- **Strict nesting:** `3×2` group-disjoint nested calibration (`ORIG/TEMP/SHRINK/LOGISTIC`) with matched single-init and `ENS3` estimands and explicit `FALLBACK_NESTED_INFEASIBLE` reporting.
- **No forced crossover:** Explicitly preserves null and opposite-direction results.
- **Estimated compute:** Tier 1 `~10 CPU core-h`, `~3.5 A6000 GPU-h`, `~1 GiB` storage, `0 MB` transfer; Tier 2 adds `~10 CPU core-h`, `~2.5 GPU-h`, `~5 GiB` storage, `~4 GB` transfer.

---

## 5. Gate 4 — Independent Verification & Closeout

- Receipt: [A2S8A_INDEPENDENT_VERIFICATION_RECEIPT.json](receipts/A2S8A_INDEPENDENT_VERIFICATION_RECEIPT.json)
- Resources: `CPU << 6 core-h`, **`GPU = 0 h`**, `storage << 500 MiB`, `transfer = 0 MB`, `0` installs.
- **Stop boundary:** **STOP after A2-S8A.** No model training, fresh predictive outcomes, dataset payload downloads, sealed evaluation, new algorithm, ICME execution, manuscript preparation, or A2-S8B.
