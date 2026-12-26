# ICME-R16C-S Final Report — Three-Seed Design Robustness

**Date:** 2026-12-25  
**Branch:** `codex/t0-transfer` | **Parent Gate B Commit:** `8cda4919f0362e3982389503af7b7e5e5fff2222`  
**Master Seeds:** `[42, 1024, 3407]` (strictly; historical R1/R2 5 init seeds `[11, 23, 47, 89, 137]` and bootstrap seed `20261225` preserved separately)  
**Design Robustness Classification:** **`SENSITIVE`**

## 1. Executive Summary

The original `ds007216 B360` headline comparison (`F1 A` preferred `N9`, `C_rho0.01` preferred `N3`, `A - C` `G` difference `+0.004332`, interaction `D = +0.008403`) is **highly sensitive to experimental design choices** (both inner-CV fold partitioning and AG(2,3) allocation draws/frame slices):

| Design Mode | `F1 A - C` `G` Diff (3-seed participant avg) | 95% CI | `p_t` / `p_signflip` | `F1` Prefs (`42 / 1024 / 3407`) | `D(F1 vs C1, A vs C)` | `D` `p_t` |
|---|---|---|---|---|---|---|
| **Original** (`R15B`/`R16A`) | `+0.004332` | — | — | `N9 / N3` (single design) | `+0.008403` | `3.54e-5` |
| **Task 11: `cv_only`** (fixed allocs, seeded inner CV) | **`+0.002332`** | `[+0.001331, +0.003332]` | `2.71e-4` / `2.44e-4` | `N6/N3`, `N6/N3`, `N6/N3` | **`+0.006175`** | `2.80e-4` |
| **Task 12: `alloc_only`** (3 new AG(2,3) manifests, orig CV) | **`-0.000718`** | `[-0.001300, -0.000136]` | `0.0198` / `0.0176` | `N3/N3`, `N6/N3`, `N3/N3` | **`+0.001683`** | `0.136` (n.s.) |
| **Task 13: `joint`** (paired manifest + seeded inner CV) | **`-0.000884`** | `[-0.001517, -0.000252]` | `0.0102` / `0.0046` | `N3/N3`, `N6/N3`, `N6/N3` | **`+0.001484`** | `0.190` (n.s.) |

### Individual Seed Values (`F1 A - C` `G` Diff / `D`)

- **`cv_only`:** `42`: `+0.000812` / `+0.004484` | `1024`: `+0.002780` / `+0.006729` | `3407`: `+0.003404` / `+0.007313` (between-seed SD `0.001353` / `0.001493`).
- **`alloc_only`:** `42`: `+0.000891` / `+0.001385` | `1024`: `-0.000742` / `+0.002863` | `3407`: `-0.002302` / `+0.000799` (between-seed SD `0.001597` / `0.001064`).
- **`joint`:** `42`: `+0.001521` / `+0.001952` | `1024`: `-0.000900` / `+0.003105` | `3407`: `-0.003274` / `-0.000605` (between-seed SD `0.002398` / `0.001899`).

## 2. Task 10 — Original Training-Design Joint Bootstrap (`10,000` resamples, seed `20261225`)

- Marginals (exact historical match): `P(A=N9) = 0.9128`, `P(C=N3) = 0.7279`, `P(CV_1SE=N6) = 0.5896`
- Joint events:
  - `P(A=N9 AND C=N3) = 0.7169`
  - `P(A != C) = 0.9235`
  - `P(A=N9 AND C=N3 AND CV_1SE=N6) = 0.3205`
  - `P(any disagreement across 3 arms) = 0.9235`
  - `P(any disagreement across 5 arms) = 0.9610`

Per-universe and LOO-universe diagnostics are saved in `R16CS_TASK10_UNIVERSE_STABILITY.csv`.

## 3. Verification & Invariance (`R16CS_VERIFICATION_RECEIPT.json`)

- `cv_only` invariance of `C_rho0.01` and `fixed_norm100`: **`0.00e+00`** across all 3 seeds × 4 reps.
- Frame-set Jaccard overlap of the 3 new balanced AG(2,3) manifests vs original R9B manifest: `N3 = 1.000`, `N6 = 0.886–0.894`, `N9 = 0.898–0.908` (all 1,080 new allocations pass strict `issubset`, disjointness, and AG(2,3) pair balance `= 1`).
- No Cartesian product, no CV-curve averaging, no best-seed selection; primary inference averages within each of the `n=13` evaluation participants across the 3 matched seeds first.
- All outputs are aggregate public-safe receipts; zero participant identifiers, raw signals, or private paths committed.
- **Explicit limitation:** Three master seeds characterize design sensitivity conditional on the same `10` training-core and `13` evaluation participants; they do **not** establish population-level replication or universal readout optimality.
