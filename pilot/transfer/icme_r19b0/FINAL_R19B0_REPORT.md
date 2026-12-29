# FINAL REPORT — ICME-R19B-0 (Reviewer-Driven Evidence Audit)

- **Branch:** `codex/t0-transfer` (PR #3); **HEAD:** `51da290b13a6530cf0c0b9dacdde37264635f1e6`
- **Scope:** Strictly read-only audit of existing cached checkpoints and public-safe artifacts. **Zero** new fitting, predictions, datasets, GPU, installs, or manuscript edits.

## 1. Temporal Controls & Cached 103-Shift Distribution (`0.0` core-h replay cost)
- **Availability:** All 103 individual restricted shifts (`k = 9..111`) are already cached in `R16CR` private checkpoints (`nmse_shift`, `r_shift` shape `(5, 3, 13, 120)` across all 6 `alloc_only`/`joint` × seed runs for `F1`/`C1`).
- **Pearson aggregation order:** ROI-level FFT circular `r` averaged over `64` ROIs per participant/shift → `120` allocations → `13` eval participants → `103` restricted shifts.
- **Individual-shift distribution (`k = 9..111`, 618 shift×run observations):**
  - **NMSE `D_k > D_0`:** **`607 / 618` (`98.2%`)** (`alloc_only`: `103/103`, `103/103`, `103/103`; `joint`: `102/103`, `101/103`, `95/103`).
  - **`F1 A = N9`:** **`0 / 618`** (`0/103` on every run).
  - **Pearson `D_k^(r)`:** mean **`−0.000084` to `+0.000081`**, **SD = `0.00110–0.00131`** (range `[−0.00408, +0.00356]`), **~25×** larger than the shift-averaged expectation `0.000050`. Confirms shift-averaging suppresses temporal correlation while individual shifts remain noisy.

## 2. Real Cohorts (`ds007216` & Prospective `ds003768 B270`)
- **`ds003768 B270` (read-only immutable ref `47f8bbe`, `n = 12`):** `F1 A` = `0.92766 / 0.92805 / 0.93188` (`N3/N6/N9`), `F1 C` = `0.92489 / 0.92653 / 0.93035`, `C1 A` = `0.92768 / 0.93025 / 0.93384`, `C1 C` = `0.92600 / 0.92833 / 0.93170` — all prefer `N3`; `F1 N3` `r ≈ 0.091`, **`R² < 0`** (`−0.01763` `A`, `−0.01214` `C`).
- **`ds007216` (`R16CR_PER_SEED_METRICS.csv`):** `F1` best-runner-up margins span `0.00004` (`CV-1SE s3407`) to `0.00336` (`A joint s1024`).
- **Missing/incomparable:** `ds003768` zero-predictor baseline not stored inside `r13d_tasks1_2_mean_and_centering.json`; `VU Resting` is aggregate-only (no shift arrays).

## 3. Grouped CV, Invariance & Boundary Selection
- **Distinct balanced 3-fold partitions:** **`N3 = 1`**, **`N6 = 15`**, **`N9 = 280`**.
- **Exact `N3` CV-only invariance:** `max|alloc_only − joint|` on `N3` = **`0.00e+00`** across all 6 `F1/C1 × seed` pairs (vs. up to `4.97e-03` for `N6` and `9.51e-03` for `N9`).
- **Upper-boundary saturation (`alpha_norm = 1e5`):** `Arm A` hits `1e5` in **`165–167/360`** (`45.8–46.4%`, `F1`) and **`170–197/360`** (`47.2–54.7%`, `C1`), **`0/360` at `1e-7`**; `CV-1SE` hits `1e5` in **`360/360` (`100%`)** on all 6 runs. Mean `df_A`: **`F1 = 2.03–3.03`** vs. **`C1 = 0.47–0.94`**.
- **Exhaustive balanced partition replay cost:** `35,520` inner-CV evals per rep×seed (`98.7×` current `360` allocs; outer SVD reusable across all 280 `N9` partitions). Not required for `R19B-1`.

## 4. Minimal Frozen `R19B-1` Proposal (`0.0` core-h)
No new fitting or experiments needed. In `R19B-1` prose polish (fitting cleanly inside the `0.269` full-page equiv. remaining on page 6):
1. Add the cached 103-shift distribution (`NMSE D_k > D_0`: `607/618`; `F1 A=N9`: `0/618`; Pearson `D_k^(r)` `SD ≈ 0.0012`).
2. Note `Arm A` upper-boundary saturation (`45.8–54.7%` at `1e5`) alongside `CV-1SE` (`100%`).
3. Note exact `N3` CV-only invariance (`0.00e+00`; `1` balanced partition vs. `15`/`280`).
4. Polish abstract/intro/discussion prose and keep `main.tex` strictly `<= 6` pages with `0` raster images.

**Explicit STOP after ICME-R19B-0.**
