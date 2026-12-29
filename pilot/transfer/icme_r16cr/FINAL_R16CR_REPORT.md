# ICME-R16C-R Final Report — Historical Allocation-Protocol Fidelity Repair & Temporal-Null Generalization

**Date:** 2026-12-25  
**Branch:** `codex/t0-transfer` | **Parent Commit:** `dae97e7fc85432e13fbc65a6e5f4582b22a9c6e8`  
**External Immutable Reference:** `codex/t0-transfer-r11b@47f8bbe467dbe1e321363976159354eef9cc1f6d`  
**Master Seeds:** `[42, 1024, 3407]` (historical reference seed `20261222` preserved separately)

## 1. Task 1 & 2 — Protocol Discrepancy Audit & Faithful Reproduction (`360/360`)

- **Confirmed discrepancy between R9B and R16C-S:**
  - Historical R9B (`icme_r9b/r9b_cohort_finalize.py`) shares a single normalized temporal coordinate `q = uint64(SHA256("r9b-start|{seed}|{u}|{d}|{pid}")[:8]) / 2^64` across `N6` and `N9` (`off = floor(q * (120 - L + 1))`), giving `corr(off_N6, off_N9) = +0.9998`, **`100.0%` nesting of N9 inside N6**, and **`100.0%` N9 frame overlap in N6**.
  - R16C-S (`icme_r16cs/r16cs_design_robustness.py`) sampled separate offsets per arm via `rng.integers`, yielding `corr = +0.0141 to +0.0629`, `23.8%–27.9%` nesting, and `62.5%–65.6%` overlap. R16C-S also ordered vertical AG(2,3) lines first and used `rng.permutation(9)`.
  - **Preservation & reclassification:** All R16C-S outputs remain unchanged and are accurately classified as an **independent-window sensitivity**.
- **Exact R9B reproduction gate:** Our faithful generator reproduces the original private `R9B_ALLOCATION_MANIFEST_PRIVATE.json` B360 manifest at seed `20261222` **`360/360` identically**. All three faithful seeded manifests (`42, 1024, 3407`) hit `corr = +0.9998`, `nested = 1.0000`, `ov = 1.0000`, and `ag23_all_pairs_freq_1 = True`.
- **Note on `r16cs_verify.py`:** R16C-R's standalone verifier (`r16cr_independent_verify.py`) contains **zero** hardcoded scientific classifications or rationale strings.

## 2. Task 3 — Cross-Design Comparison (`ds007216 B360`, Primary `F1`/`C1`)

| Design Mode | `F1 A - C` `G` Diff (3-seed participant avg) | 95% CI (`p_t` / `p_sf`) | `D(F1 vs C1, A vs C)` | `D` 95% CI (`p_t` / `p_sf`) | `F1` Prefs (`A/C` or `A/C/CV_1SE`) |
|---|---|---|---|---|---|
| `original_R9B_20261222` (1 seed) | **`+0.004332`** | — | **`+0.008403`** | `[+0.005530, +0.011275]` (`3.54e-5`) | `N9/N3/N6` |
| `cv_only_R16CS` (3 seeds) | `+0.002332` | `[+0.001331, +0.003332]` (`2.71e-4`) | `+0.006175` | `[+0.003516, +0.008835]` (`2.80e-4`) | `N6/N3`, `N6/N3`, `N6/N3` |
| `alloc_only_indep_window_R16CS` | `-0.000718` | `[-0.001300, -0.000136]` (`0.0198`) | `+0.001683` | `[-0.000614, +0.003979]` (`0.136`) | `N3/N3`, `N6/N3`, `N3/N3` |
| `joint_indep_window_R16CS` | `-0.000884` | `[-0.001517, -0.000252]` (`0.0102`) | `+0.001484` | `[-0.000842, +0.003810]` (`0.190`) | `N3/N3`, `N6/N3`, `N6/N3` |
| **`alloc_only_historical_R16CR`** | **`-0.001240`** | `[-0.002023, -0.000458]` (`0.0048` / `0.0012`) | **`+0.000168`** | `[-0.002238, +0.002575]` (`0.881` / `0.882`) | `42: N6/N3/N3`, `1024: N3/N3/N3`, `3407: N3/N3/N6` |
| **`joint_historical_R16CR`** | **`+0.000124`** | `[-0.000328, +0.000576]` (`0.561` / `0.560`) | **`+0.001537`** | `[-0.000710, +0.003784]` (`0.162` / `0.160`) | `42: N6/N3/N3`, `1024: N3/N3/N3`, `3407: N3/N3/N6` |

### Key Finding
Restoring exact historical R9B nested temporal coupling does **not** restore the original single-seed `20261222` headline (`F1 A-C = +0.004332`, `D = +0.008403`, `N9/N3/N6`). Across both faithful seeded conditions, `D` shrinks by **5.5× to 50×** (`+0.001537` and `+0.000168`, both n.s.) and `N9` is **never** preferred by any readout on any seed. The original single-seed `20261222` realization lies in the upper tail of the design distribution conditional on the fixed `10` training-core / `13` evaluation participants.

## 3. Task 4 — Temporal-Null Generalization (`R16CR_TEMPORAL_NULL_TABLE.csv`)

- **Historical R16C anchors reproduced exactly:**
  - `F1 A-C`: orig `+0.004332`, full circular `+0.005096`, restricted `k=9..111` `+0.005138`.
  - `D`: orig `+0.008403`, full circular `+0.009971`, restricted `k=9..111` `+0.010049`.
- **Generalization across all 6 corrected seed × condition runs:**
  - Preferred labels (`F1_A / F1_C / F1_CV1SE`) are **`100%` unchanged** (6/6) between `orig_k0`, `full_circ`, and `restricted_9_111`.
  - **`D(F1 vs C1, A vs C)` increases on `6/6`** corrected seed × condition runs when temporal covariance is removed (even while temporal Pearson `r` collapses from `~+0.019` to `~0.000`).
  - Interpretation: The non-temporal prediction-energy/offset **mechanism** generalizes cleanly across designs, whereas the **sign and magnitude** of any single-seed `ds007216 B360` contrast are highly design-sensitive.

## 4. Updated Manuscript Claim Ledger & Limitations

- **Supported claims:** (1) On `ds007216 B360`, readout-dependent differences in `G` and `D` persist and increase when EEG–fMRI temporal covariance is removed (`6/6` faithful seeded runs + historical `20261222`). (2) Single-seed allocation/CV designs exhibit substantial sensitivity even under exact AG(2,3) balance and `100%` N6/N9 nesting. (3) Complete predictive usefulness remains `0/90` on original `ds007216 B360`.
- **Unsupported / retracted claims:** Do **not** claim that `ds007216 B360` robustly yields `F1 A=N9` vs `C=N3` or `D = +0.0084` across alternative valid AG(2,3) allocation draws. Do **not** attribute the R16C-S sensitivity exclusively to independent-window sampling.
- **Explicit limitation:** All seeded analyses remain conditional on the same `10` training-core and `13` evaluation participants (`n=13`). No best-seed selection performed.
