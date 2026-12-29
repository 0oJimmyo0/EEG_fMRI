# FINAL REPORT — ICME-R22 Final Corrections and Submission Freeze

**Stage:** ICME-R22. **Starting HEAD:** `8ab4086842103e9bae587d504e40e0732a9f8dfc` (R21C).  
**Target:** ICME 2027 Main Track. **Branch:** `codex/t0-transfer`.  
**Scope:** bounded manuscript/caption/reference corrections, independent verification, and submission freeze. **No** new experiments, fitting, scoring, downloads, GPU use, private-data access, scope expansion, figure redesign, or conference submission.

## 1. Bounded corrections applied
1. **Joint three-seed estimates vs six-run direction.** Main RQ2 now presents `delta-D=+0.001402`, `delta-F1=+0.000154`, `delta-C1=-0.001248`, and the descriptive 89.0% C1 attribution as **joint three-seed** estimates, while separating them from six-run directional counts (D rises 6/6, delta-C1 falls 6/6, signed/absolute delta-F1 each rises 4/6). Supplement S4 adds the explicit statement that the 6/6 and 4/6 counts are directional consistency across six nested runs and that pooled estimates/shares above are joint three-seed averages. Removed any risk of reading `delta-D=+0.001402` or 89.0% as six-run summaries.
2. **Omission counts identified by contrast.** Main RQ3 now states that omission sign reversals concern the interaction contrasts `Delta-G39` and `Delta-G69` (`0/48`, `0/16` vs `0/48`, `1/16` for B1440 focus pairs) and labels the B720 two-endpoint counts as `Delta-G39` (`0/60`, `0/20`). Supplement S12/S14 prose and table footnotes already carry the contrast labels; verified unchanged wording remains clear.
3. **Qualified 0/120 vs 5/30.** Main RQ1 now calls `0/120` **dependent nested-protocol arm comparisons** (`0/360` seeded cells beat zero) and reports the separate 30-seed inner-CV audit (`0/25/5`; N9 preferred in `5/30`; `25/30` above retrospective 95% support). Supplement S3 explicitly states the nested `0/120` count is distinct from the expanded 30-seed CV-only `5/30` audit, and preserves original nested `0/9` and earlier independent-window `0/6` (`0/15`) counts.
4. **Fig. 2 caption cleanup.** Removed production commentary and operational jargon from the caption ("Annotations are placed outside the plotting area", "frozen CBraMod", "Aligned winner", "CV-only", "winner"). Caption now uses `pretrained CBraMod`, `$B=360$`, `30 inner-CV seeds`, `selected allocation`, and `Conditional bootstrap support for each seed's selected allocation`. Main body uses `pretrained CBraMod`; supplement S4 uses `we use` rather than `production uses`; supplement Table S2 caption uses `pretrained CBraMod`.
5. **Abstract, transitions, conclusion.** Abstract remains 143 words (<150), accessible, and free of internal dataset/arm/budget notation. Results lead-in, finding-first RQ1/RQ2/RQ3 openings, synthetic transition, and actionable conclusion guidance remain intact after trims. Limitations were compacted without dropping any material limitation; page 5 now contains the complete Discussion and Limitations, and page 6 contains Fig. 4, the disclosure, and references only.
6. **Citation hygiene.** Removed the one uncited bibliography entry (`holm1979simple`); all 15 remaining entries are cited and resolve. Fixed supplement cross-references: Arm-A/Arm interaction now points to Supplement S1 (not S3); discovery denominator details point to `Supplement~S12 and Table~S17`; removed the ambiguous "Supplement Tables S12 and S17" phrasing.
7. **Figure freeze.** All figure assets (Figs. 1–4 PDF/SVG/PNG, renderer, R21C figure data, review sheet) are byte-identical to R21C/HEAD. Fig. 1 SHA-256 remains `1408a2448b8d87f6370212239e61e82aba85536476ecfe929443a81e762795f1`.

## 2. Independent verification
- **Verifier:** `pilot/transfer/icme_r22/r22_verify.py` → **45/45 PASS, 0 FAIL** in `R22_INDEPENDENT_VERIFICATION.json`, with 45-row `R22_CLAIM_EVIDENCE_LEDGER.csv`.
- **New R22 checks:** joint three-seed recomputation from the three joint rows and R16D receipt; six-run directional counts; contrast-labelled omission counts independently summed from R20C pair CSVs; 120 nested rows and 30-seed audit independently recomputed; 0/9 and 0/15 design counts parsed from R16CR; Fig. 2 caption cleanliness; frozen figure tree.
- **Mathematical checks:** Eq. (1) denominators; Eq. (2) full-shift identity via independent 120-frame cyclic-shift fixture (`|diff|=2.2e-16`); Eq. (3) general covariance identity via analytic + 20,000-draw Monte Carlo fixture, i.i.d. null corollary (`|diff|=3.6e-15`), and explicit unpenalized-intercept SVD Ridge operator (`|diff|=2.2e-16`); fixed-V/penalty caveats and removal of "shrinkage raises" verified.
- **Denominator reconciliation:** 556 discovery rows=`432+96+28`; 540 unique=`556-16`; 241/556 and 228/540 useful; stratum/budget/endpoint sums; 90 historical cells (`1/90` point-estimate, `0/90` complete-useful); 360 seeded cells; 120 nested arm rows (`79/41/0`); 30-seed means/SDs/support counts; B1440 8-pair family and omission counts; B720 24 pairs/19 all-useful/9 strict/5 useful-strict; 40 seed comparisons/8 macro blocks; synthetic 120 candidates/6 reversals/2 offset-dependent/4 persistent/5.75% max regret.
- **Citations/supplement refs:** 15/15 entries cited and resolved; no duplicate/unused entries; `[1]`–`[15]` in PDF; supplement has 13 sections and tables S1–S17; all `\ref` targets resolve; no `??`; specific S-ref targets verified.
- **Official ICME rules:** IEEE SPS Conference Template v1.1 official `ieeeconf.cls` SHA-256 matched; both files use `10pt,doubleanonymous`; no template geometry/spacing/page-number changes; US Letter; embedded Type 1 fonts; zero Type 3/raster; automatic review line numbers; anonymous metadata/text; no internal codes/paths. Main **6 pages**, supplement **9 pages**; clean build has zero overfull/undefined/citation warnings and identical text to delivered PDFs.
- **ZIP parity:** `overleaf_icme2027_r22.zip` independently unzipped and clean-rebuilt to matching 6-page main and 9-page supplement PDFs.
- **Visual inspection:** all 6 main and 9 supplement pages rendered and inspected at reading size; no clipping, overlap, or orphaned conclusion/limitations.

## 3. Deliverables (R22)
- `paper/icme2027/main_anonymous_icme2027.pdf` — **6 pages**, SHA-256 `918407acd9b170f7f620bdd7bf95cf66360b7d9fb1c23ec5a1783fd2b9a05432`
- `paper/icme2027/supplement_anonymous_icme2027.pdf` — **9 pages**, SHA-256 `1d59a015daea3e44719408cdcefe6eb4dccbd05071c6cb83af4e847efd9ff3ff`
- `paper/icme2027/overleaf_icme2027_r22.zip` — SHA-256 `626fe418c20ae13e4834f2024c63ef50ef7f5032879a62bba5b7a53880186dbe`
- `pilot/transfer/icme_r22/r22_verify.py`
- `pilot/transfer/icme_r22/R22_INDEPENDENT_VERIFICATION.json`
- `pilot/transfer/icme_r22/R22_CLAIM_EVIDENCE_LEDGER.csv`
- `pilot/transfer/icme_r22/R22_SUBMISSION_CHECKLIST.md`
- `pilot/transfer/icme_r22/R22_FINAL_REPORT.md`
- Updated sources: `paper/icme2027/{main.tex,supplement.tex,references.bib}`; updated records `CURRENT_STAGE.md`, `MEMORY.md`.

## 4. Remaining reviewer concerns (unchanged, disclosed)
- NeuroBOLT discovery is retrospective/outcome-informed with overlapping 9-fit/3-held folds and no untouched external validation.
- B720/B1440 random controls lack N6/B360; PCA rows are single-arm; two-endpoint evidence is not comparable to three-allocation evidence.
- ds007216 inference conditions on fixed participants (n=13); 30 seeds measure inner-CV design sensitivity, not population variation.
- Circular-shift averages do not exclude slow drift or single-shift variance; restricted shifts retain small residual covariance; fixed-reference energy identity requires fixed designs/V and target-independent penalties; no temporal decoder or calibrated predictor was evaluated; 89% C1 attribution is descriptive, not causal.
- Synthetic results are controlled existence evidence dependent on planted teachers; C1 per-ROI replay omitted at cap; top-k ROI subsetting is not supervision-budget-matched; fixed paired budgets differ from scanner cost.
- Supplement has expected float-induced whitespace on late pages; no content missing.

## 5. Preservation and closeout
- Pre-existing user edits in `paper/icme2027/render_r19a_figures.py` remain preserved unstaged and uncommitted.
- Scoped R22 changes committed/pushed to GitHub `codex/t0-transfer`; remote HEAD verified; Overleaf sources synced and parity verified.
- **STOP after ICME-R22. Conference submission was not performed.**
