# MM-5C-Q Execution Report: Task-Conditioned Correspondence Qualification

- **Date:** 2026-12-16
- **Branch:** `codex/acmmm-mm11`
- **Protocol Freeze:** [MM_5CQ_PRE_SCORE_PROTOCOL_FREEZE.md](MM_5CQ_PRE_SCORE_PROTOCOL_FREEZE.md)
- **Implementation:** `acmmm/qa/mm5cq_eval.py`, `acmmm/qa/mm5cq_independent_replay.py`
- **Tests:** `acmmm/tests/test_mm5cq.py` (`143` total tests in `acmmm/tests` passing before scoring)
- **Decision:** **`SUPPORTED FOR FURTHER QUALIFICATION`** (exploratory `GRAD`-only correspondence on `N=8` development cohort; `D-071` and `D-078` preserved for pooled NeuroPlatonic).

## 1. Pre-Score Verification, Cache Lineage & Replay

- **Cache Lineage:** Verified `mm5c_cpu_features_private.npz` (`124,303,302` B, `sha256_16=6d2badd82da33ddd`), `mm5c_gpu_native_tokens_private.npz` (`546,511,931` B, `sha256_16=d8e6ed9d98f6753a`), and `mm5cr_roi_psc_detrended_v1_private.npz` (`965,426` B, `sha256_16=7e22ef69b7148b0f`). Matched counts: `GRAD = 127` (`18, 18, 18, 18, 16, 6, 15, 18`), `IMGRAD = 142` (`18, 18, 18, 18, 18, 16, 18, 18`). Pretrained vs random CBraMod token correlation `[-0.0116, +0.0063]`.
- **Pre-Score Gate:** `143` tests in `acmmm/tests` passed (`41.652s`), verifying fold-local inner-CV nuisance residualization, run-boundary-preserving circular shifts, and average-rank tie handling.
- **Synthetic `AR(1)` Null Qualification (`rho=0.7`, `40` replicates × `39` shifts):** `0/40` rejections (`fpr = 0.0`, conservative). Reported alongside observed metrics as a qualified descriptive/conservative null reference.
- **Genuinely Independent Replay (`mm5cq_independent_replay.py`, zero shared imports):** Replayed all `24` `(condition, nuisance, predictor)` rows, selected alphas, directional scores, and aggregate MRRs from raw caches with **`max_abs_diff = 3.600e-13`**.

## 2. Narrow Condition-Specific Comparison (`GRAD` vs `IMGRAD` -> `ROI_clean`)

### `GRAD`-Only (`127` Windows, `K_eval = [18, 18, 18, 18, 16, 6, 15, 18]`, Mean Chance `0.2265`)

| Nuisance | Predictor | Bidir MRR | `X->Y` MRR | `Y->X` MRR | Circular-Shift Null (`99` shifts) |
|---|---|---:|---:|---:|---|
| `N0` | `EEG_bp_cov` (`285`-D) | `0.2556` | `0.2381` | `0.2730` | `0.2251 ± 0.0160` (`p95=0.2505`, `p=0.05`) |
| `N0` | `CB_pre_enc` (`200`-D) | **`0.2729`** | `0.2662` | `0.2797` | `0.2324 ± 0.0183` (`p95=0.2609`, `p=0.03`) |
| `N0` | `CB_pre_proj` (`200`-D) | `0.2711` | `0.2809` | `0.2614` | — |
| `N0` | `CB_rand_enc` (`200`-D) | `0.2201` | `0.1933` | `0.2469` | — |
| `N0` | `N1_tech_25D` (`25`-D) | `0.2108` | `0.2126` | `0.2090` | — |
| `N0` | `Timing_2D` (`2`-D) | `0.2352` | `0.2351` | `0.2352` | — |
| `N1_y_only` | `EEG_bp_cov` (`285`-D) | `0.2417` | `0.2337` | `0.2498` | `0.2242 ± 0.0152` (`p95=0.2453`, `p=0.17`) |
| `N1_y_only` | `CB_pre_enc` (`200`-D) | **`0.2934`** | `0.2815` | `0.3054` | `0.2322 ± 0.0172` (`p95=0.2614`, **`p=0.01`**) |
| `N1_y_only` | `CB_pre_proj` (`200`-D) | `0.2502` | `0.2416` | `0.2588` | — |
| `N1_y_only` | `CB_rand_enc` (`200`-D) | `0.2303` | `0.2205` | `0.2401` | — |
| `N1_y_only` | `N1_tech_25D` (`25`-D) | `0.1142` | `0.1396` | `0.0888` | — |
| `N1_y_only` | `Timing_2D` (`2`-D) | `0.2309` | `0.2412` | `0.2206` | — |

### `IMGRAD`-Only (`142` Windows, `K_eval = [18, 18, 18, 18, 18, 16, 18, 18]`, Mean Chance `0.1963`)

- **`N0`:** `EEG_bp_cov = 0.2026`, `CB_pre_enc = 0.1841` (`null 0.1957 ± 0.0140`, `p=0.77`), `CB_pre_proj = 0.2301`, `CB_rand_enc = 0.1877`, `N1_tech_25D = 0.2504`, `Timing_2D = 0.2260`.
- **`N1_y_only`:** `EEG_bp_cov = 0.1972` (`p=0.54`), `CB_pre_enc = 0.1953` (`null 0.1971 ± 0.0138`, `p=0.57`), `CB_pre_proj = 0.1991`, `CB_rand_enc = 0.1791`, `N1_tech_25D = 0.0971`, `Timing_2D = 0.2103`.

### Participant-Level Paired Differences (`GRAD`, `N1_y_only`)

- `CB_pre_enc - CB_rand_enc`: mean `+0.0631 ± 0.0189` SE, **`8/8` wins** (`[+0.036, +0.090, +0.041, +0.041, +0.049, +0.186, +0.023, +0.038]`).
- `CB_pre_enc - N1_tech_25D`: mean `+0.1793 ± 0.0339` SE, **`8/8` wins**.
- `CB_pre_enc - Timing_2D`: mean `+0.0626 ± 0.0317` SE, **`7/8` wins**.
- `CB_pre_enc - EEG_bp_cov`: mean `+0.0517 ± 0.0300` SE, **`5/8` wins** (`[-0.013, +0.066, +0.054, +0.067, -0.001, +0.240, +0.033, -0.032]`).
- *Fold-influence note:* `sub-007` (`K=6`, `CB_pre_enc = 0.6458`) has the largest single-fold margin, but excluding `sub-007` still leaves `7/7` wins over `CB_rand_enc` and `6/7` wins over `Timing_2D`.

## 3. Methodological Notes & Decision (`Task C`)

- **Run-level ROI normalization:** Removing run-level mean/DCT/motion removes run-level differences without proving the removed signal was exclusively artifact.
- **Decision (`SUPPORTED FOR FURTHER QUALIFICATION`):** `GRAD`-only `CB_pre_enc -> ROI_clean` (`0.2934`, `p=0.01` vs circular-shift null) survives inner-CV nuisance residualization and nested alpha tuning, exceeds matched random (`8/8` wins), nuisance (`8/8` wins), timing (`7/8` wins), and conventional EEG (`5/8` wins) references, and dissociates sharply from `IMGRAD` (`0.1953`, `p=0.57`). All `8` participants remain development data; no confirmatory population claim is made.
- **Resources:** `0` B new transfer, `0` GPUh, `1.05 MB` new storage (`mm5cq_results_private.json` `59 KB`, `mm5cq_scores_private.npz` `990 KB`), `~40` min single-core CPU (`38m52s` eval+null + `1m7s` replay).
