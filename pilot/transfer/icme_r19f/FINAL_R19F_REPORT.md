# FINAL REPORT — ICME-R19F (Zero-Experiment Self-Containment Polish & Fig. 2 Micro-Fix)

- **Branch:** `codex/t0-transfer` (PR #3); **Baseline HEAD:** `7b4fbc95bee5c2ba14716db5eafd97ccb4cb3157`
- **Scope:** zero-experiment editorial self-containment polish and Fig. 2 micro-fix. **0.0 core-h**, no experiments/fitting/private-cache reads/GPU/installs/Overleaf sync/conference submission.

## Edits completed
1. **Six representations in Sec. 5.1 / Sec. S3:** restored explicit `120`-row denominator; added historical Adaptive CV preferences, `N3` Pearson `r` and all-negative `R²`, CV-1SE `100.0%` saturation and training-mean interception (`G=-0.001719`, `N6`; `F1` excess `+0.000001`, `p_t=0.481`); added compact six-row historical comparator table (Table S10) in Supplement S3.
2. **Four cohorts quantified:** `ds002725` B360 `F1 N3` `R²=-0.0020/-0.0016`, `r=0.0654/0.0666` in main Table 1 footnote and Sec. 5.2; negative `R²` across all three computable cohorts; Supplement S1 records VU Resting aggregate anchors `C1 A N3=1.0004, N9=0.9866; F1 A N3=0.9934`.
3. **Table 2 / Table 3 punchlines:** explicit collapse of `ds007216` `D` under reseeding (`+0.0084` → `+0.0002`/`+0.0015`, p non-significant); explicit highlight that four of five `ds003768` negative controls exceed primary `D`, including identity mismatch (`+0.00317, p_sf=.0010, 11/12`).
4. **Top-k ROI defense:** main Sec. 5.4 now carries `183/768` point-estimate improvements, `0/768` CI-supported/useful, max `R²=-0.0018` top-7 / `-0.0058` top-16.
5. **Readability:** Contribution (2) rewritten without undefined symbols/fractions; Sec. 5.3 metric disagreement pair labels explicit (`NMSE vs. r 41/120`, `NMSE vs. R² 41/120`, `r vs. R² 82/120`).
6. **Fig. 2 micro-fix:** seed circles in Panel B shifted clear of the mean diamond; Fig. 2C label `CV-only (3×)`; true vector rectangle matrix maintained (0 raster images). Only `fig2_stability_vs_design.{pdf,svg,png}` regenerated; figs 1/3/4 byte-identical.

## Verification and build
- `main_anonymous_icme2027.pdf`: **6 pages**, US Letter, title/135-word abstract preserved, 16 references, 0 overfull/undefined/warnings, 0 raster images, 0 Type 3 fonts, anonymous metadata.
- `supplement_anonymous_icme2027.pdf`: **5 pages**, clean; Table S10 resolves and existing Tables S1–S9 numbering preserved.
- `overleaf_icme2027_r19f.zip`: clean source archive; extracted and clean-compiled in fresh directory (6 + 5 pages); supplement ZIP updated.
- Independent verification: **260/260 PASS** (`pilot/transfer/icme_r19f/verify_r19f.py` → `R19F_INDEPENDENT_VERIFICATION.json`), including byte-identity of figs 1/3/4, Fig. 2 zero raster images and geometric seed-marker separation check, all newly promoted `R15BV`/`R18XV` numbers, captions, references, and preservation checks.
- All 11 pages rendered and visually inspected; Fig. 2 Panel B crop checked for seed visibility and no overlap.

**Explicit STOP after ICME-R19F.** No Overleaf sync performed.
