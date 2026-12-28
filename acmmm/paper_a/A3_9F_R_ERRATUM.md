# A3-9F-R Versioned Erratum: Halved Per-Seed and Per-Assignment Contrasts
**Date:** 2026-12-28  
**Status:** `A3_9F_R_CORRECTED_ANALYSIS_VERIFIED`  
**Supersedes:** only the per-seed/per-assignment contrasting values/ranges and copied downstream claims in A3-9F; original A3-9F artifacts and frozen protocol remain byte-identical.

## Defect
- In `a3_9f_analyze.py` (`contrasts_for_subset`, lines 329-345 as committed) and duplicated in `a3_9f_verify.py` (`contrast_subset`, lines 405-420), the stack already contained both directions (`for d in DIRECTIONS`), so `sub.mean(axis=0)` already averaged directions. The extra `0.5 * sub.mean(axis=0)` halved H1/H2/H3 per-seed and per-assignment estimates. The target average `0.5*(color+texture)` was legitimate and remains. Because the verifier contained the same extra factor, it compared halved values to halved values and passed.
- Root cause confirmed numerically: historical per-seed and per-assignment values equal exactly half the corrected values (`max |old - 0.5*corrected| <= 1.2e-12`); means of corrected per-seed and per-assignment estimates equal the corresponding primary estimate within `1e-10`.

## Corrected ranges
- **H1:** seed range `[+0.393080, +0.445476]` (historical halved range `[+0.196540, +0.222738]`); assignment range `[+0.422578, +0.424052]` (historical `[+0.211289, +0.212026]`).
- **H2:** seed range `[+0.154431, +0.183868]` (historical halved range `[+0.077216, +0.091934]`); assignment range `[+0.166455, +0.175562]` (historical `[+0.083228, +0.087781]`).
- **H3:** seed range `[-0.136680, +0.014830]` (historical halved range `[-0.068340, +0.007415]`); assignment range `[-0.089750, -0.080514]` (historical `[-0.044875, -0.040257]`).

## Unchanged results
- Primary H1/H2/H3 estimates, 95% CIs, t statistics, raw p, Holm-3 p, exact sign-flip p, LOSO summaries, shape vectors, M(k), target curves, normalized trapezoidal AUCs, threshold crossings, coverage tables and reverse-endpoint ordinary/swapped baselines are independently rechecked unchanged (max numeric differences `<=1.2e-12`; endpoint swapped `<=1e-10`). All three primary Holm decisions remain REJECT. No new training, outcomes, downloads, tuning, literature review, publication verdict, redesign, ICME or Paper B.
