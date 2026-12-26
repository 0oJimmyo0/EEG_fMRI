# ICME-R17C Independent Verification Summary

- **Reproducible clean build:** Extracted tracked `template/IEEE_Signal_Processing_Society_Conference___Workshop_Template.zip` into fresh `build_sps/`, copied `main.tex`, `references.bib`, and `figures/`, ran `pdflatex → bibtex → pdflatex → pdflatex` with `set -euo pipefail`. Zero dependency on untracked directories.
- **PDF checks:** `5` pages, US Letter (`612 × 792 pts`), `Author: Author names withheld for review`, `139`-word abstract, `ZERO TYPE 3 FONTS!`, `0` undefined references, `0` `\resizebox`.
- **Verified synthetic denominators (`pilot/transfer/icme_r12i_v/R12I_V_SUMMARY.json`):** Original `120 → 9 useful → 6 reversals` (3 settings; 5 involve `F1`-planted; 2 offset-dependent, 4 survive both centering interventions); offset removed `120 → 20 useful → 11 reversals`; prediction centered `120 → 27 useful → 16 reversals, 17 disagreements`.
- **Verified exact two-sided minimum `p_sf`:** `2/8192` ($n=13$), `2/4096` ($n=12$), `2/32 = 0.0625` ($n=5$).
- **Verified Table 2 per-seed preferences:** `s42: N6/N3/N3; 1024: N3/N3/N3; 3407: N3/N3/N6` for both `alloc_only` and `joint` nested conditions.
