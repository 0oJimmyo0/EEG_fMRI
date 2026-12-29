# ICME-R22 Submission Checklist

**Stage:** ICME-R22 — final bounded corrections and submission freeze.  
**Status:** **PASS / FROZEN** (not submitted to the conference, per instruction).  
**Verification receipt:** `pilot/transfer/icme_r22/R22_INDEPENDENT_VERIFICATION.json` — **45/45 PASS, 0 FAIL**.  
**Claim ledger:** `pilot/transfer/icme_r22/R22_CLAIM_EVIDENCE_LEDGER.csv` — 45 PASS rows.

## A. Final deliverables
- [x] Main PDF (anonymous, 6 pages): `paper/icme2027/main_anonymous_icme2027.pdf`
  - SHA-256 `918407acd9b170f7f620bdd7bf95cf66360b7d9fb1c23ec5a1783fd2b9a05432`
- [x] Supplement PDF (anonymous, 9 pages): `paper/icme2027/supplement_anonymous_icme2027.pdf`
  - SHA-256 `1d59a015daea3e44719408cdcefe6eb4dccbd05071c6cb83af4e847efd9ff3ff`
- [x] Overleaf-ready ZIP: `paper/icme2027/overleaf_icme2027_r22.zip`
  - SHA-256 `626fe418c20ae13e4834f2024c63ef50ef7f5032879a62bba5b7a53880186dbe`
  - Contains `main.tex`, `supplement.tex`, `references.bib`, `IEEEtran.bst`, `IEEEtran.cls`, official extracted `ieeeconf.cls`, and the four vector figure PDFs.
- [x] Current sources: `paper/icme2027/main.tex` (SHA-256 `870d126c…ffee0b`), `supplement.tex` (`c757304c…512c24`), `references.bib` (`f73bbf70…a325`).
- [x] Source data/manuscript figure assets unchanged: Figures 1–4, SVG/PNG previews, renderer, and R21C figure data are frozen relative to HEAD; Fig. 1 remains byte-identical (`1408a244…795f1`).

## B. R22 bounded corrections verified
- [x] **Joint three-seed estimates vs six-run direction:** main RQ2 reports joint three-seed `delta-D=+0.001402` (CI `[-0.000371,+0.003176]`), `delta-F1=+0.000154`, `delta-C1=-0.001248`, with 89.0% descriptive C1 share; these are independently recomputed from the three joint-run rows and the R16D receipt. Separately, six-run directional counts (`D` up 6/6, `delta-C1` down 6/6, signed and absolute `delta-F1` each up 4/6) are distinguished in main and supplement S4; no conflation remains.
- [x] **RQ3 omission counts:** counts are labelled as interaction contrasts `Delta-G39` and `Delta-G69` — B1440 focus `0/48` and `0/16` (`Delta-G39`) versus `0/48` and `1/16` (`Delta-G69`); B720 `0/60` and `0/20` for `Delta-G39`. Supplement S12/S14 text and table footnotes identify the same contrasts.
- [x] **0/120 nested vs 5/30 CV-only:** main explicitly qualifies `0/120` as dependent nested-protocol arm comparisons and reports the separate 30-seed inner-CV audit (`0/25/5` prefs; `5/30` N9; `25/30` above retrospective 95% support). Supplement S3 states the distinction and preserves the original nested `0/9` and independent-window `0/15` counts.
- [x] **Fig. 2 caption:** production commentary and operational jargon removed ("Annotations are placed…", "frozen CBraMod", "Aligned winner", "CV-only", "winner"); caption now uses `pretrained CBraMod`, `$B=360$`, `inner-CV seeds`, and `selected allocation`. Figure designs remain frozen.
- [x] **Abstract:** 143 words (<150), accessible, no internal dataset/arm/budget notation.
- [x] **Transitions/conclusion:** Results lead-in and finding-first RQ1→RQ2→RQ3→synthetic transitions present; conclusion gives actionable evaluation guidance without audit-log/formulaic clutter.

## C. Independent scientific verification
- [x] **Equations:** Eq. (1) denominator/leakage scope verified; Eq. (2) full-shift energy identity verified by a 120-frame independent cyclic-shift fixture (`|LHS-RHS| = 2.2e-16`); Eq. (3) general covariance identity verified analytically/Monte Carlo, i.i.d. null corollary verified (`|diff| = 3.6e-15`), and an explicit unpenalized-intercept SVD Ridge operator verified (`|diff| = 2.2e-16`). Fixed-design/`V`, target-independent-penalty, and non-plug-in caveats retained; no "shrinkage raises" claim.
- [x] **Shift invariance vs alignment:** abstract, RQ2, and Discussion consistently distinguish shift-invariant prediction energy from alignment-driven `delta-D`.
- [x] **Denominators:** reconciled from sources — 556 discovery rows (`432+96+28`), 540 unique (`556-16`), 241/556 useful (`228/540` unique), strata/budget/endpoint sums, 30-seed means/SDs and support counts, 120 nested rows (`79/41/0` NMSE preferences), 90 historical cells (`1/90` point-estimate; `0/90` complete-useful), 360 seeded cells (`0/360`), B1440 8-pair family, B720 24-pair/19-all-useful/9-strict/5-useful-strict counts, 40 seed comparisons/8 macro blocks, and synthetic 120 candidates/6 reversals/offset classes/5.75% max regret.
- [x] **Citations:** 15 unique bibliography entries; all 15 cited; no uncited entries; all cite keys resolve; no duplicate keys; BibTeX/LaTeX clean; `[1]`–`[15]` present in rendered main PDF.
- [x] **Supplement references:** all `\ref` targets resolve; supplement has 13 sections and tables S1–S17 present sequentially; main S-refs checked against intended targets (`Supplement~S1` for Arm-A/Arm interaction and cohorts, `S2` readouts, `S3` design variants/independent windows, `S4` energy, `S5` synthetic/offset sensitivity, `S7--S9` controls, `S10` shift/CV boundary, `S12` discovery, `Supplement~S12 and Table~S17` denominator reconciliation, `Table S2/S5/S12/S14` as cited). No "??" references in either PDF.
- [x] **Prior receipts:** R21C 35/35, R21B 71/71, R12B 35/35, R12F_B 30/30, R20C PASS, R16D PASS.

## D. Official ICME template / formatting rules
Template inspected: IEEE SPS Conference/Workshop Template v1.1 (2026/11/02), official `ieeeconf.cls` SHA-256 `77950d4bb10945d218da497a94db5c880545ee5f0d9358f1cf0fbeac2d74ddc8`, matching workspace `IEEEtran.cls`/`IEEEtran.bst` and the ZIP's official class.
- [x] Both documents use `\documentclass[10pt,doubleanonymous]{ieeeconf}`; no template geometry, spacing, pagination, or font-size manipulation; no `geometry`/`vspace`/`linespread`/page-style overrides.
- [x] Main **6 pages** (≤6-page requirement), supplement **9 pages** separately; clean build with official extracted class produces zero overfull/undefined citation/LaTeX errors and identical PDF text to delivered files.
- [x] US Letter (`612 × 792 pts`), two-column template layout, embedded Type 1 fonts, **0 Type 3 fonts**, **0 raster images**; text boxes within page bounds.
- [x] Double-anonymous compliance: metadata author `Author names withheld for review`; PDF text says `Anonymous submission` / `Author names and affiliations withheld for review`; no author/affiliation, internal codes (`Rxx`, `P6-*`), paths, or identifying strings in PDF text.
- [x] Automatic review line numbers present (456 main / 534 supplement standalone line-number tokens); no page numbers inserted.
- [x] Generative AI Use Disclosure present in main; no acknowledgments/funding in the anonymous submission.

## E. Layout / visual inspection
- [x] Clean-build main PDF page 5 contains complete Discussion and Limitations ending "scanner cost."; page 6 contains Fig. 4, disclosure, and references only (no orphaned conclusion/limitations).
- [x] All 6 main pages and all 9 supplement pages rendered and visually inspected at reading size after the final build: no clipping, overlap, broken floats, or missing table captions.
- [x] Table 1 shortened with ragged-right columns; Table 2 retained with verified external-control values.
- [x] Supplement S5 contains the explicit feature-offset-removal endpoint sensitivity (`(-0.0059,-0.0061)`, `(-0.0059,-0.0075)`); Fig. 4 caption points there; main figure itself is frozen.

## F. Integrity, scope, and closeout
- [x] ZIP independently unzipped and rebuilt from scratch: main 6 pages, supplement 9 pages, zero warnings, text matches delivered PDFs.
- [x] Pre-existing unstaged user edit in `paper/icme2027/render_r19a_figures.py` preserved untouched and not committed.
- [x] No experiments, fitting, scoring, downloads, private-data access, GPU runs, scope expansion, or conference submission performed.
- [x] Records updated (`CURRENT_STAGE.md`, `MEMORY.md`); scoped changes committed and pushed to GitHub `codex/t0-transfer`; remote HEAD verified; Overleaf project sources synced and parity verified (see final closeout message/records for commit hashes).
- [x] Final action: **STOP after ICME-R22. Do not submit to conference.**

## G. Known reviewer concerns retained (not R22 blockers)
- NeuroBOLT discovery is retrospective/outcome-informed with overlapping 9-fit/3-held folds and no untouched external validation.
- B720/B1440 random controls lack N6/B360; PCA rows are single-arm; two-endpoint results are not comparable to three-allocation evidence.
- ds007216 inference conditions on fixed participants (n=13); 30 seeds measure inner-CV design sensitivity, not population variation.
- Circular-shift averages do not exclude slow drift or single-shift variance; the fixed-reference energy identity assumes fixed designs/V and target-independent penalties; no temporal decoder or calibrated predictor was evaluated.
- Synthetic results are controlled existence evidence dependent on planted teachers; top-k ROI subsetting is not supervision-budget-matched; fixed paired budgets differ from scanner cost.
- Supplement has expected float-induced whitespace on late pages (including Table S17 on page 9); no content is missing.
