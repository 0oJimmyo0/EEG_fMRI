# ICME-R16B Final Report — Publication Figures, Tables & Source-Label Corrections

**Target:** IEEE ICME 2027 Main Track (6 pages).  
**Branch / Starting HEAD:** `codex/t0-transfer` @ `6e4f2f9910a4063c2dc3766b111adcb6c79ba087` (PR #3).  
**Read-only external ref:** `codex/t0-transfer-r11b@47f8bbe467dbe1e321363976159354eef9cc1f6d` (immutable `git show` only).  
**Verification:** **`PASS 6/6`** ([R16B_SOURCE_TO_RENDER_RECEIPT.json](R16B_SOURCE_TO_RENDER_RECEIPT.json), zero mismatches, `max_err <= 4.15e-16`).  
**Status:** Complete; **STOP after ICME-R16B** (no full manuscript drafting, R17A, or new experiments).

---

## 1. Deliverables (`pilot/transfer/icme_r16b/`)

- **Contract & Erratum:** [R16B_PUBLICATION_CONTRACT.json](R16B_PUBLICATION_CONTRACT.json), [R16B_SOURCE_LABEL_ERRATUM.md](R16B_SOURCE_LABEL_ERRATUM.md), [R16B_DS003768_B270_D_GAMMA.csv](R16B_DS003768_B270_D_GAMMA.csv).
- **Corrected Tables (CSV + booktabs LaTeX):**
  - [TABLE1_COHORT_DESIGN_CORRECTED.csv](TABLE1_COHORT_DESIGN_CORRECTED.csv) & [TABLE1_COHORT_DESIGN.tex](TABLE1_COHORT_DESIGN.tex)
  - [TABLE2_CROSS_DATASET_FINDINGS_CORRECTED.csv](TABLE2_CROSS_DATASET_FINDINGS_CORRECTED.csv) & [TABLE2_CROSS_DATASET_FINDINGS.tex](TABLE2_CROSS_DATASET_FINDINGS.tex)
  - [TABLE_COMBINED_COMPACT.tex](TABLE_COMBINED_COMPACT.tex) (compact 6-page alternative)
- **Publication Figures (vector PDF w/ embedded CID TrueType, zero Type 3, 300-DPI PNG, LaTeX snippets):**
  - [FIG1_SAME_SUPERVISION_DIFFERENT_CONCLUSIONS.pdf](FIG1_SAME_SUPERVISION_DIFFERENT_CONCLUSIONS.pdf) / [.png](FIG1_SAME_SUPERVISION_DIFFERENT_CONCLUSIONS.png)
  - [FIG2_MECHANISMS_DF_DECOMP_DGAMMA.pdf](FIG2_MECHANISMS_DF_DECOMP_DGAMMA.pdf) / [.png](FIG2_MECHANISMS_DF_DECOMP_DGAMMA.png)
  - [FIG3_SYNTHETIC_USEFUL_REVERSALS_REGRET.pdf](FIG3_SYNTHETIC_USEFUL_REVERSALS_REGRET.pdf) / [.png](FIG3_SYNTHETIC_USEFUL_REVERSALS_REGRET.png)
  - [R16B_VISUAL_REVIEW_SHEET.png](R16B_VISUAL_REVIEW_SHEET.png) & [R16B_FIGURES_LATEX.tex](R16B_FIGURES_LATEX.tex)
- **Verification & Resources:** [r16b_verify.py](r16b_verify.py), [R16B_SOURCE_TO_RENDER_RECEIPT.json](R16B_SOURCE_TO_RENDER_RECEIPT.json), [R16B_RESOURCE_LEDGER.json](R16B_RESOURCE_LEDGER.json).

## 2. Source-Label Corrections (Additive Erratum to R16A)

1. Corrected external `D` estimand label from `F1 vs C1 Arm A` to **`D = [G_A(F1) - G_A(C1)] - [G_C(F1) - G_C(C1)]`**.
2. Preserved `ds003768 B270` **prospective primary** status from `R13B` (distinct from retrospective `R13D`/`R14B`/`R14B3` and overlapping `B180`).
3. Restored `NeuroBOLT B360` (`I_A = -0.011639`, failed directional replication vs `ds007216`), `ds007216` `R11` `D = +0.008403`, `ds003768 B180` (`D = -0.000607, p_t = 0.5178`), and `ds002725 B180` (`D = +0.005404, p_t = 0.3314`).
4. Preserved exact `ds002725 B360` sign-flip **`p = 0.0625`** (`2^-4` floor for `n=5`).
5. Completed `TABLE1` with historical vs `R15B` readout coverage, exposure status, overlapping designs, and missing `N9` on `ds002725`.

## 3. Visual, Font & Numerical Verification

- **Numerical (`r16b_verify.py`):** **PASS `6/6`** (`D(gamma)` vs R14B JSON `6/6` `0.00e+00`, Fig 1 series + `G` sign `15/15` `1.83e-16`, Fig 2B 4-term + mean closure `6/6` `4.15e-16`, Fig 3 counts + 3 settings `6/6` `0.00e+00`, Table 2 labels + exact `p=0.0625` `10/10` `0.00e+00`, deliverables `11/11`).
- **Vector PDF / Font Integrity (`pdfinfo` / `pdffonts`):** All 3 PDFs are 1-page vector graphics with embedded subsetted CID TrueType `DejaVuSans` (**zero Type 3 fonts**).
- **Visual Inspection:** Inspected all 3 rendered PNGs at high resolution; fixed minor legend/tick/axis spacing overlaps and clipped trailing bracket on Fig 3 Panel (b) x-label.
- **Unverified check disclosed:** Full LaTeX compilation (`pdflatex`/`latexmk` with `IEEEtran` class) was not executed because no manuscript draft exists yet (tables/snippets are booktabs-compatible).

## 4. Limitations & Resources

- All R16A exclusions remain in force (`0/90` real-data usefulness, no pooling of `68` participants, `R13D` zero regret scoped to `ds003768`/`ds002725` only, sampled `12/12` vs exhaustive `25,200` CV refit, `6` synthetic reversals from `3` distinct settings, `CV_1SE` nonsignificance ≠ equivalence).
- Resources: CPU `0.01 / 3.0` core-h, workers `1/4`, RAM `~0.4 / 8.0 GB`, GPU `0`, incremental storage `~2.5 / 300 MB`, downloads `0`, installs `0`.
