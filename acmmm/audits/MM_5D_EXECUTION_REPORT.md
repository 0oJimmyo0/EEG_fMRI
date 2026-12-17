# MM-5D Execution Report — Prospective Task-Conditioned Correspondence Qualification (`ds006040` `sub-010..sub-017`)

**Date:** 2026-12-17  
**Branch / Worktree:** `codex/acmmm-mm11` (`/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11`)  
**Pre-acquisition Frozen Protocol Commit:** `5dc114188030c80c48c4a2019899caa4bd1d92ba` ([MM_5D_PROSPECTIVE_PROTOCOL_FREEZE.md](file:///panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11/acmmm/audits/MM_5D_PROSPECTIVE_PROTOCOL_FREEZE.md))  
**Final Decision (`D-081`):** **`NEGATIVE`** (all four prespecified prospective progression gates failed on `sub-010..sub-017`; `sub-018..sub-029` remain sealed; independent replay passed with `max_abs_diff = 0.000e+00`)

---

## 1. Executive Summary

Following Task A (`5dc11418`), which froze the 8-participant development training/tuning protocol (`sub-001, sub-002, sub-004..sub-009`), 3-seed architecture-matched random CBraMod controls (`20261215`, `20261216`, `20261217`), 445-ROI common support, and four numerical progression gates (`149` unit tests passing), we acquired and processed the `352`-object manifest for `8` previously untouched `ds006040` v1.0.2 qualification participants (`sub-010..sub-017`), keeping `sub-018..sub-029` sealed.

On frozen zero-shot prospective transfer from the 8 development participants to `sub-010..sub-017`, the exploratory `GRAD` `N1_y_only` `CB_pre_enc -> ROI_clean` advantage did **not** generalize:

- **Gate 1 (`CB_pre_enc` vs 3-seed `CB_rand_enc` on `GRAD` `N1_y_only`):** `CB_pre_enc = 0.2052` vs 3-seed `CB_rand_enc` mean `0.2111` (`20261215 = 0.2126`, `20261216 = 0.2058`, `20261217 = 0.2149`), paired diff **`-0.0059 ± 0.0119` SE** (`SD = 0.0337`, `5/8` wins) — **FAIL** (required `>= +0.0300` and `>= 6/8` wins).
- **Gate 2 (`CB_pre_enc` vs participant-macro chance):** `0.2052` vs `0.2092` chance (`-0.0040`) — **FAIL** (required `> chance + 0.0300 = 0.2392`).
- **Gate 3 (`CB_pre_enc` vs controls on `GRAD` `N1_y_only`):**
  - vs `Timing_2D` (`0.2235`): **`-0.0183 ± 0.0236` SE** (`3/8` wins) — **FAIL**.
  - vs `EEG_bp_cov` (`0.2074`): **`-0.0023 ± 0.0148` SE** (`5/8` wins) — **FAIL**.
  - vs `N1_tech_25D` (`0.1169`): `+0.0883 ± 0.0167` SE (`8/8` wins).
- **Gate 4 (Matched-gallery `GRAD–IMGRAD` interaction):** `GRAD` (`pre=0.2052`, `rand3=0.2111`), `IMGRAD` (`pre=0.2049`, `rand3=0.2174`), interaction **`+0.0065 ± 0.0245` SE** (`SD = 0.0692`, `4/8` wins) — **FAIL** (required `>= +0.0200`).

**Scientific conclusion:** The development-cohort `GRAD`-only `CB_pre_enc -> ROI_clean` advantage (`0.2934` in `MM-5C-Q`/`MM-5D-P`) failed prospective replication on 8 independent participants (`0.2052`, indistinguishable from chance `0.2092` and 3-seed random CBraMod `0.2111`). Combined with `D-071` / `D-078` (pooled NeuroPlatonic `NO-GO`), `D-072` (`EV Step 4B` `NO-GO`), and `D-074` / `D-076` (`NC-0` / `NC-0R` `NEGATIVE`), no EEG–fMRI correspondence pathway on `ds006040` passes prospective qualification.

---

## 2. Qualification Cohort QA & Implementation Fidelity

- **Acquisition (`mm5d_manifest.py`):** `352/352` allowlisted objects acquired for `sub-010..sub-017` (`19,284,683,415` bytes = `17.96 GiB`, within `22 GB` ceiling). Receipt: `ds006040-mm5bo/receipts/mm5d_acquisition_receipt_private.json`. `sub-018..sub-029` remain unacquired/sealed.
- **Technical QA anomaly (`sub-014 GRAD run-1`):** `sub-014 GRAD run-1` had `n_tp = 188` BOLD volumes vs `190` EEG `TR` markers (`n_tp != 190`, with no `non_steady_state` confound column). Per run-level technical eligibility in `mm5d_cpu_prep.py`, `sub-014 GRAD run-1` was excluded at the run level (`{"excluded": true, "reason": "n_tp=188 != 190"}`), retaining `sub-014 GRAD run-2` (`9` windows) and `IMGRAD run-1/2` (`18` windows). All other 31 qualification runs had `9` retained windows each (`279` total qualification windows; `GRAD K_per_subject = [18, 18, 18, 18, 9, 18, 18, 18]`, `IMGRAD K_per_subject = [18]*8`).
- **GPU Extraction (`mm5d_gpu_extract.py`):**
  - Pinned CBraMod source verified at commit `b9e961003214326972c567eff390e75b0287e32a` (`/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/CBraMod`).
  - Pretrained checkpoint SHA-256 verified (`0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178`), model state digest `09323348607a669e4456ac3a7b975c171f7c2bce1541273ed8c260921257f140`.
  - Three random CBraMod state digests verified identically across dev and qual:
    - `20261215`: `f358b1b76f113c24308de1e5c4ecd817b0c80d185d96bec55c30f15126492b3f` (dev parity against `mm5c_gpu_native_tokens_private.npz` passed `< 1e-4`).
    - `20261216`: `7d6d6ac7d60effc07485a2802f2227021f260b5efb7b1b5f225bcd4c3b749b56`.
    - `20261217`: `19f6c8661e2d6d63e8dbc5106ecd472fc3c7eec9dcc614d720c8534122371aac`.
  - Note on debugging (`$systematic-debugging`): Two initial A6000 Slurm runs failed closed before completing inference — `15419459` (`32s`, wrong default CBraMod source revision at `49c39094`) and `15419480` (`8s`, `TypeError` passing `device=` instead of row-by-row `torch_module=torch` to `extract_cbramod_both_readouts`). Fixing `mm5d_gpu_extract.py` to match `run_mm5c_gpu_extract.py` succeeded in Slurm job `15419485` (`21.3s` Python runtime, `26s` Slurm elapsed).

---

## 3. Complete Prospective Evaluation Matrix (`sub-010..sub-017`)

All ridge penalties (`chosen_alpha`) were selected **exclusively** on the 8 development participants (`sub-001..sub-009` excl. `003`), then applied frozen zero-shot to `sub-010..sub-017` (`mm5d_runner.py`).

### 3.1 `GRAD` Condition (`K = [18, 18, 18, 18, 9, 18, 18, 18]`, `chance = 0.2092`)

| Regime | Model | Dev `alpha` | Bidir MRR | `e2f` MRR | `f2e` MRR |
|---|---|---|---|---|---|
| `N0` | `EEG_bp_cov` | `10000.0` | `0.2205` | `0.2110` | `0.2300` |
| `N0` | `CB_pre_enc` | `1000.0` | `0.2093` | `0.2240` | `0.1946` |
| `N0` | `CB_pre_proj` | `10000.0` | `0.2138` | `0.2293` | `0.1982` |
| `N0` | `N1_tech_25D` | `10000.0` | `0.2143` | `0.2198` | `0.2088` |
| `N0` | `Timing_2D` | `1000.0` | `0.2180` | `0.2124` | `0.2236` |
| `N0` | `CB_rand_seed20261215` | `1000.0` | `0.2056` | `0.2070` | `0.2042` |
| `N0` | `CB_rand_seed20261216` | `10.0` | `0.2190` | `0.2204` | `0.2176` |
| `N0` | `CB_rand_seed20261217` | `100.0` | `0.2139` | `0.2338` | `0.1941` |
| **`N1_y_only`** | `EEG_bp_cov` | `1000.0` | `0.2074` | `0.2041` | `0.2108` |
| **`N1_y_only`** | **`CB_pre_enc`** | `1000.0` | **`0.2052`** | `0.2045` | `0.2058` |
| **`N1_y_only`** | `CB_pre_proj` | `100.0` | `0.2057` | `0.2017` | `0.2097` |
| **`N1_y_only`** | `N1_tech_25D` | `1.0` | `0.1169` | `0.1546` | `0.0792` |
| **`N1_y_only`** | `Timing_2D` | `10000.0` | `0.2235` | `0.2480` | `0.1990` |
| **`N1_y_only`** | `CB_rand_seed20261215` | `100.0` | `0.2126` | `0.2094` | `0.2157` |
| **`N1_y_only`** | `CB_rand_seed20261216` | `10.0` | `0.2058` | `0.2353` | `0.1762` |
| **`N1_y_only`** | `CB_rand_seed20261217` | `1000.0` | `0.2149` | `0.2374` | `0.1924` |

### 3.2 `IMGRAD` Condition (`K = [18]*8`, `chance = 0.1942`)

| Regime | Model | Dev `alpha` | Bidir MRR | `e2f` MRR | `f2e` MRR |
|---|---|---|---|---|---|
| `N0` | `EEG_bp_cov` | `1000.0` | `0.1961` | `0.2012` | `0.1910` |
| `N0` | `CB_pre_enc` | `10000.0` | `0.1798` | `0.1859` | `0.1736` |
| `N0` | `CB_pre_proj` | `10.0` | `0.1870` | `0.1960` | `0.1780` |
| `N0` | `N1_tech_25D` | `100.0` | `0.2016` | `0.1899` | `0.2134` |
| `N0` | `Timing_2D` | `100.0` | `0.2126` | `0.2138` | `0.2115` |
| `N0` | `CB_rand_seed20261215` | `10000.0` | `0.2153` | `0.2189` | `0.2117` |
| `N0` | `CB_rand_seed20261216` | `10000.0` | `0.1815` | `0.1857` | `0.1772` |
| `N0` | `CB_rand_seed20261217` | `10000.0` | `0.1911` | `0.1911` | `0.1911` |
| **`N1_y_only`** | `EEG_bp_cov` | `10000.0` | `0.1924` | `0.1878` | `0.1969` |
| **`N1_y_only`** | **`CB_pre_enc`** | `10000.0` | **`0.2149`** | `0.2071` | `0.2227` |
| **`N1_y_only`** | `CB_pre_proj` | `1000.0` | `0.1819` | `0.1768` | `0.1871` |
| **`N1_y_only`** | `N1_tech_25D` | `10000.0` | `0.0989` | `0.1110` | `0.0868` |
| **`N1_y_only`** | `Timing_2D` | `10.0` | `0.1829` | `0.1773` | `0.1886` |
| **`N1_y_only`** | `CB_rand_seed20261215` | `1.0` | `0.2159` | `0.2157` | `0.2161` |
| **`N1_y_only`** | `CB_rand_seed20261216` | `10000.0` | `0.1821` | `0.1689` | `0.1953` |
| **`N1_y_only`** | `CB_rand_seed20261217` | `10000.0` | `0.2022` | `0.1968` | `0.2076` |

### 3.3 Participant-Level Primary Paired Differences (`GRAD` `N1_y_only`) & Interaction

Order: `sub-010, sub-011, sub-012, sub-013, sub-014 (K=9), sub-015, sub-016, sub-017`:

- `CB_pre_enc − CB_rand3_enc` (`mean = -0.0059`, `5/8` wins): `[+0.0082, +0.0012, -0.0137, -0.0012, +0.0143, +0.0099, -0.0854, +0.0196]`
- `CB_pre_enc − EEG_bp_cov` (`mean = -0.0023`, `5/8` wins): `[+0.0207, +0.0338, +0.0099, -0.0106, +0.0120, -0.0970, -0.0142, +0.0273]`
- `CB_pre_enc − Timing_2D` (`mean = -0.0183`, `3/8` wins): `[+0.0246, -0.0902, -0.0828, -0.0060, +0.0907, -0.0393, -0.0830, +0.0395]`
- `CB_pre_enc − N1_tech_25D` (`mean = +0.0883`, `8/8` wins): `[+0.1220, +0.0902, +0.0849, +0.0708, +0.1093, +0.0664, +0.0003, +0.1621]`
- Matched-gallery `GRAD–IMGRAD` interaction (`mean = +0.0065`, `4/8` wins): `[-0.0037, -0.0094, +0.0147, +0.0586, -0.0394, +0.1048, -0.1229, +0.0496]`

---

## 4. Verification & Resource Accounting

- **Independent Replay (`python -m acmmm.qa.mm5d_independent_replay`):** `MM5D_INDEPENDENT_REPLAY_PASS max_abs_diff=0.000e+00`.
- **Unit & Integration Tests:** `venv-nifti/bin/python -m unittest discover -s acmmm/tests` (verified after final edit).
- **Transfer:** `19,284,683,415` bytes (`17.96 GiB`, `352/352` objects) `<= 22 GB` ceiling.
- **Additional Persistent Storage:** `17.96 GiB` raw + `1.2 GiB` (`mm5d_cb_tokens_private.npz`) + `154 MiB` (`mm5d_qual_cpu_features_private.npz`) + `~0.4 MiB` (`mm5d_results_private.json`, receipts, logs) = **`~19.31 GiB` (`~20.7 GB`)** `<= 45 GB` ceiling.
- **CPU Compute:** `mm5d_cpu_prep` (`22m27s` = `0.3742` CPUh) + `mm5d_runner` (`39s` = `0.0108` CPUh) + `mm5d_independent_replay` (`15s` = `0.0042` CPUh) + `mm5d_gpu_extract` 2-CPU Slurm (`66s * 2` = `0.0367` CPUh) = **`0.4259` CPU-core-hours** `<= 8` CPUh ceiling.
- **GPU Compute (including failed runs):** Slurm `15419459` (`32s`, `FAILED`) + `15419480` (`8s`, `FAILED`) + `15419485` (`26s`, `COMPLETED`) = `66s` = **`0.0183` A6000 GPU-hours** `<= 0.5` GPUh ceiling.
- **Checkpoints / Sealed Cohort:** `0` new checkpoints; `sub-018..sub-029` untouched and sealed.
