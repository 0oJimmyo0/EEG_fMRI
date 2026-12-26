# A3-2R Versioned Erratum — A3-2 Sampling Bias, Self-Pairs & Terminology

**Status:** `A3_2R_ERRATUM_VERIFIED`  
**Date:** 2026-12-26  
**Preserved Historical Artifacts (Unmodified):** `A3_2_FROZEN_PROTOCOL.json`, `A3_2_SCIENTIFIC_REPORT.md`, `a3_2_run.py`, `a3_2_verify.py`, `receipts/A3_2_*.json`.

## 1. Lexicographical `sorted()` Prefix Bias in `a3_2_run.py`
In `a3_2_run.py`, pairs inside each `3×3` cell were stored via `sorted(seen)` before taking prefix slices `c_idx[:114]` (`B1026`) and `c_idx[:455]` (`B4095`). This severely restricted modality-1 (`texture`) unique-image coverage:

| Budget | A3-2 `u1_frac` / `u2_frac` | A3-2R `u1_frac` / `u2_frac` | A3-2 `mean_same_img` | A3-2R `max_same_img` |
|---|---:|---:|---:|---:|
| `B1026` | **`0.132 / 0.506`** (`3.8×` skew) | **`0.504 / 0.506`** | `0.5` | **`0`** |
| `B4095` | **`0.511 / 0.940`** (`1.8×` skew) | **`0.939 / 0.940`** | `2.7` | **`0`** |
| `B8190` | `0.996 / 0.995` | **`0.996 / 0.996`** | `5.9` | **`0`** |
| `val` / `eval` | — | — | `2.6` / `11.2` (`0.62%` eval) | **`0`** / **`0`** |

**Scientific impact:** A3-2's apparent flat `B1026` selectivity (`D = +0.0128`) was an artifact of the `13.2%` modality-1 coverage skew! Once corrected (`perm_no_self`), `B1026` shows strong selectivity (`D = +0.1439 [+0.1118, +0.1759]` across all `10` seeds), and the direct paired budget contrast `D(B8190) − D(B1026)` is **`+0.0663 [+0.0251, +0.1075]`** (`CI excludes 0`).

## 2. Terminology & Parameter Counts
The historical `MIF` architecture in `a3_2_run.py` is a **custom** `[z1, z2, z1 * z2]` MLP — renamed **`MIF_CUSTOM`** in A3-2R to distinguish it from the official MultiBench `MultiplicativeInteractions2Modal` module. Exact parameter counts: `U1/U2: 37,187`, `NL_ADD: 74,374`, `CONCAT: 82,435`, `MIF_CUSTOM: 86,531`, `LIN_ADD: 3,075`.
