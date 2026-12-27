# FINAL REPORT — ICME-R19B-1 (Evidence Integration & Scientific Polishing)

- **Branch:** `codex/t0-transfer` (PR #3); **Baseline HEAD:** `ad43208456eef855fec2846f6e83997f8cfa879c`
- **Scope:** Gate 1 cached replay verification (`R19B1_GATE1_REPLAY.json`) + Gate 2 scientific prose polish integrating cached 103-shift distributions, `Arm A` upper-boundary saturation, exact `N3` CV-only invariance, `ds003768 B270` margins/negative `R²`, and actionable abstention guidance. **Zero** new fitting, predictions, datasets, GPU, or installs; visuals unchanged (`pdfimages = 0` raster images).

## Gate 1 Verified Additions (`pilot/transfer/icme_r19b0/R19B1_GATE1_REPLAY.json`)
- **Individual 103-shift distributions (`k=9..111`, 618 shift×run obs.):** NMSE `D_k > D_0` **`607/618` (`98.2%`)**; `F1 A = N9` **`0/618`**; exact winner persistence **`583/618` (`A`)**, **`464/618` (`C_df`)**, **`618/618` (`CV-1SE`)**.
- **Pearson cancellation:** `avg(|mean_k D_k^(r)|) = 0.000050` (`-98.94%` vs. `0.004668`) vs. **`avg(mean_k |D_k^(r)|) = 0.00094`** (~`19×` larger); `|D_0^(r)|` exceeds **`99.0%–100.0%`** of individual shifted `|D_k^(r)|`.
- **Grouped CV & boundaries:** `N3/N6/N9 = 1/15/280` distinct balanced 3-fold partitions; exact `N3` CV-only invariance (`0.00e+00`); `Arm A` hits `α_norm = 1e5` in **`45.8–46.4%` (`F1`)** and **`47.2–54.7%` (`C1`)** (`0/360` at `1e-7`), `CV-1SE` in **`360/360` (`100%`)**.
- **`ds003768 B270` (`47f8bbe`):** unanimous `N3` preference (margins `0.00038` `F1 A` to `0.00257` `C1 A`), negative `F1 N3` `R²` (`−0.0176` `A`, `−0.0121` `C`).

## Gate 2 Build & Compliance (`paper/icme2027/`)
- **`main_anonymous_icme2027.pdf`:** **6 pages** (US Letter, `410K`), **150-word abstract** (`<= 150`), **`0` raster images (`pdfimages`)**, **`0` overfull hboxes**, **`0` undefined refs**, **`0` Type 3 fonts**, `1` cosmetic `lineno` notice.
- **`supplement_anonymous_icme2027.pdf`:** **5 pages** (`233K`, **`ZERO_WARNINGS`**, includes new **Section S10 / Table S9**).
- **Packages:** `overleaf_icme2027_r19b1.zip` (`179K`), `supplement_anonymous_icme2027.zip` (`956K`, `<= 20 MB`).

**Explicit STOP after ICME-R19B-1.**
