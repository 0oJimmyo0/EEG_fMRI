# ICME-R16C-AUDIT Final Report — Gate A

**Date:** 2026-12-25  
**Branch:** `codex/t0-transfer` | **Starting HEAD:** `2b720fcb236c514de41f723c04f7b511b6ce861e`  
**External Reference (immutable read-only):** `codex/t0-transfer-r11b@47f8bbe467dbe1e321363976159354eef9cc1f6d`  
**Gate A Verdict:** **`AUDIT_PASS_WITH_NONMATERIAL_ERRATA`**

## 1. Nonmaterial Historical Errata (Hardened Additively; Zero Impact on Historical Results)

1. **`pilot/transfer/icme_r10/r10_readout_lib.py:113`** — strict superset check `set(pids) > set(universe_pids)` misses partial out-of-universe sets (e.g., one out-of-universe participant replacing one valid participant).
   - **Historical impact:** **NONE** — exhaustive `issubset` replay across all 360 original B360 allocations passes 100%.
   - **Hardening:** `r16c_hardened.py:validate_allocation_membership` uses fail-closed `issubset` plus duplicate, complement, coverage, and train/eval disjointness checks.
2. **`pilot/transfer/icme_r15b/r15b_engine.py:173,181`** — unchecked division `/ var_in` without finiteness or `<= 1e-12` floor guard.
   - **Historical impact:** **NONE** — all 1,080 inner folds × 64 ROIs = **69,120** `var_in` values are finite and strictly positive (`min = 6.421e8`, `max = 6.837e10`).
   - **Hardening:** `r16c_hardened.py:check_positive_finite_variance` fails closed on nonfinite or `<= 1e-12` denominators.
3. **`pilot/transfer/icme_r10/r10_readout_lib.py:92`** — historical inner-fold generator `r10-inner3|20261222|{universe}|{pids}` is invariant to global RNG seeds.
   - **Hardening:** `r16c_hardened.py:inner_folds_seeded` preserves historical reproduction when `master_seed=None` and propagates explicit SHA-256-derived seeds (`[42, 1024, 3407]`) for Stage 3.
4. **Environment note:** `statsmodels` is not installed in `p4-external`; Holm-Bonferroni is implemented directly in `r16c_hardened.py:holm_bonferroni`.

## 2. Manifest, Support Continuity, and Variance Audit (`R16C_AUDIT_MANIFEST_AND_TESTS.json`)

- **Negative & positive unit tests:** **25/25 PASS** (all injected defects caught, including partial out-of-universe, train/eval overlap, duplicate participants, wrong N6 complement, mismatched frame indices, temporal discontinuities, zero/nonfinite ROI variance, empty CV/verification/Holm groups, duplicate seeds/partitions, checkpoint/resume mismatch, rank-deficient Ridge parity `3.55e-15`, 4-term closure `4.44e-16`, and SHA-256 RNG determinism).
- **B360 manifest:** 10 training-core / 13 disjoint evaluation participants; 10 universes; **360 allocations** (`120` each for `N3/N6/N9`); AG(2,3) pair balance **exactly 1** for all 36 pairs in all 10 universes.
- **Temporal support continuity:** **23/23 participants** (including **13/13 evaluation participants**) have **100% contiguous** 120-frame supports (`0` gaps, `1` run of length `120`). All `2,160` allocated segments across the `360` allocations are contiguous.
- **Reference & inner-fold variances:** 10/10 universe common-reference variances (`min = 2.103e9`, `max = 2.619e10`) and 69,120/69,120 inner-fold ROI variances finite and strictly positive.

## 3. Historical Reproduction & Independent `sklearn` Replay (`R16C_AUDIT_REPLAY_RECEIPT.json`)

- **All 25,200 `alpha_records`** verified finite and strictly positive (`14 reps × 5 arms × 3 labels × 120 allocs`).
- **Exhaustive primary CV + penalty replay (`F1`, `C1`):** 720 alloc-rep pairs × 5 arms = **3,600 entries**, **0 mismatches**, `max_alpha_rel_diff = 0.0`.
- **Stratified standalone `sklearn.preprocessing.StandardScaler` + `Ridge(solver='svd', fit_intercept=True)` replay:** **14/14 representations**, 42 alloc-rep pairs × 5 arms = **210 fits**, **0/210 failures**, `max_alpha_rel_diff = 8.88e-16`, `max_pred_rel_diff = 2.34e-16`, `max_nmse_abs_diff = 3.33e-16`.
- **Historical anchors reproduced exactly:**
  - `F1` preferred labels: `A = N9`, `C_rho0.01 = N3`, `CV_1SE = N6`
  - `F1 A - C` `G` difference: `+0.004332` (`+0.0043319581537534495`)
  - `ds007216 D (F1 vs C1, A vs C)`: `+0.008403` (`+0.008402688312834784`)
  - `CV_1SE F1` mean achieved feature df: `0.007998` (median `0.007998`)
  - Complete usefulness cells: **`0/90`**; beats zero at point estimate: **`1/90`**
  - Joint bootstrap marginals (10,000 resamples, seed `20261225`): `A = 0.9128`, `C_rho0.01 = 0.7279`, `CV_1SE = 0.5896`

## 4. Gate A Decision

**`AUDIT_PASS_WITH_NONMATERIAL_ERRATA`**. No unresolved material implementation issue, no missing mandatory check, and no silent exclusion. Stage 2 (`ICME-R16C`) is cleared to proceed after committing and pushing Gate A.
