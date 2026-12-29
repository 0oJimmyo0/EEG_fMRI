# FINAL REPORT — ICME-R23A Main Manuscript Clarity and Narrative Restructuring

**Stage:** ICME-R23A. **Starting HEAD:** `d990de67de873add20e4d2ebece8ab0ee43ecb92` (R22).  
**Target:** ICME 2027 Main Track. **Branch:** `codex/t0-transfer`.  
**Scope:** clarity/narrative restructuring of `main.tex` and one evidence-preserving supplement sentence; **no new experiments, data access, changed calculations, fabricated claims, or citations**. Figure assets and title preserved/frozen. **Not submitted to the conference.**

## 1. Central narrative and restructuring
- **Central question:** *Can linear probes reliably guide paired-data allocation?* stated in the abstract, introduction, and conclusion.
- **Introduction:** opens with 360 paired observations; defines paired observation, EEG/fMRI, `B`, `N_k`, the `B/k` relation, frozen linear probes, and the participant-breadth versus within-participant-duration tradeoff. States the gap and chains RQ1 (stability) → RQ2 (temporal specificity) → RQ3 (usefulness).
- **Evaluation Framework:** representations and Ridge regularization are introduced before `G_39/G_69`, `ΔG`, and `D`. Plain-language definitions are added for common-reference NMSE, why the zero predictor differs from the arbitrary `NMSE=1` reference (0.9734 here), Pearson `r`, evaluation `R^2`, four usefulness criteria, descriptive paired-t/sign-flip values, allocation strategy vs realized training draw vs inner-CV variation vs evaluation bootstrap, matched-df, preference disagreement, strict reversal, useful disagreement, `ΔG`/`D` signs, and directional relative regret. Body prose uses descriptive model names (CBraMod, LaBraM, band-power, random encoders); internal identifiers remain only in captions mapping frozen figure labels (e.g., “labeled F1”).
- **Simplification/moved detail:** the full conditional fixed-reference null-energy derivation moved to existing Supplement S4. Main retains assumptions (fixed designs/reference variances, target-independent penalty; estimated `V` and outcome-adaptive CV do not admit plug-in formulas) and the takeaway (null-target prediction energy is nonzero; shrinkage reduces the cross-map term but neither creates alignment nor removes the intercept contribution). Exact seeds, AG(2,3) mechanics, duplicate accounting, omission counts, per-ROI/top-k/offset secondary controls, and historical readout-specific endpoint gaps are in the supplement (S2–S5, S7–S12, S14, S17); S3 gains the historical gap sentence (+0.00219/−0.00215/−0.00172) moved out of main.
- **Results:** each subsection leads with its finding and includes evidence, interpretation, limitations/qualifications, and transitions. RQ1 foregrounds conflicting high-support winners (20 `N_6` vs 5 `N_9` above the retrospective 95% cutoff across 30 designs) while separating historical 91.3%, original 0/9, and failed usefulness. RQ2 keeps persistent energy vs shift-induced alignment, joint three-seed estimates/CIs, Pearson attenuation/cancellation, and external ds003768 negative controls with uncertainty. RQ3 prioritizes N9/N6 useful disagreement with both probes passing all gate checks, primary `G_69`/`G_39` CI directions, 0.773% maximum regret, retrospective selection, and no external confirmation; random/synthetic results remain concise with scope qualifications.
- **Writing:** abstract 142 words (within 100–150), accessible, no internal notation; Related Work and conclusion aligned with the central question; internal audit/timeline language removed; repetitive caveats reduced without weakening negative findings or limitations; abbreviations expanded at first use (EEG, fMRI, ROI, NMSE, CV, AR(1), SNR, PCA, p_t/p_sf).

## 2. Verification
- **Verifier:** `pilot/transfer/icme_r23a/r23a_verify.py` → **26/26 PASS, 0 FAIL** in `R23A_INDEPENDENT_VERIFICATION.json`; 26-row `R23A_CLAIM_EVIDENCE_LEDGER.csv`.
- **Claims checked against R22/frozen sources:** all retained numeric/reworded claims in abstract, framework, Results, and supplement S3: historical 91.3%, readout disagreement, 1/90 & 0/90, 0/9, D reduction and p_t, 30-seed prefs 0/25/5, high-support split 20/5, support range 77.5–92.7%, N3 invariance; decomposition terms, shift persistence, joint δ estimates/CIs, 89.0% descriptive share, Pearson attenuation/cancellation, directional counts; Table 2 ds003768 B270/B180, 4/5 negative-control exceedance, ds002725 p_sf=0.0625; RQ3 discovery denominators, focus N9/N6 disagreement, G69/G39 CIs, 0.773% regret, random 5/19/0.553% and macro 7/8/35/40; synthetic 6/120, 3 settings, 2/4 offset classes, 5.75%; supplement historical gaps.
- **Math checks:** Eq.(1) NMSE formula/ddof/leakage; Eq.(2) regret formula sign/zero-at-agreement; Eq.(3) full-shift MSE identity independently verified numerically; null-energy assumptions/takeaway retained in main; full derivation verified in S4 (no "shrinkage raises" claim). First-use definitions and conceptual order checked.
- **Cross-references/citations:** 15/15 bibliography entries cited and resolved, no duplicates/unused entries; 13 supplement sections and tables S1–S17 present; all `\ref` targets resolve; main S-refs map to intended sections/tables including S5/S7–S9 pointer; no `??`.
- **Official template/PDFs:** official SPS `ieeeconf.cls` v1.1 matched; `10pt,doubleanonymous`; no geometry/spacing/page-number manipulation; US Letter; embedded Type 1 fonts; 0 Type3/raster; automatic line numbers; anonymous metadata/text; no internal codes/paths. Main **6 pages**, supplement **9 pages**; clean build zero overfull/undefined/citation warnings; delivered PDFs match clean build text. Page 5 contains complete Discussion and Limitations ending "scanner cost."; page 6 contains Fig. 4, disclosure, and references only (no orphaned limitations).
- **ZIP:** `overleaf_icme2027_r23a.zip` independently unzipped and clean-built to matching 6-page main and 9-page supplement PDFs.
- **Visual inspection:** all 6 main pages and all 9 supplement pages rendered and inspected at reading size after the final build; no clipping, overlap, broken floats, or missing captions.
- **Preservation:** title unchanged; all figure assets, SVG/PNG previews, renderer, and R21C figure data byte-identical to R22/HEAD; Fig. 1 hash unchanged (`1408a244…795f1`); legacy `render_r19a_figures.py` user edit remains unstaged.

## 3. Deliverables
- `paper/icme2027/main_anonymous_icme2027.pdf` — **6 pages**, SHA-256 `5607654dd44145bd87ff095662b9380d42f628ddde671c66cde54996d4f0d2ce`
- `paper/icme2027/supplement_anonymous_icme2027.pdf` — **9 pages**, SHA-256 `7d0be93b24e43bd96c4bccc889ce843ac6090d1ae771d56b880dc1c42ed86476`
- `paper/icme2027/overleaf_icme2027_r23a.zip` — SHA-256 `af232c83ed6071a8c1a6630186de309a79860fb2c5edf5439b1914a6b3663ec2`
- Updated sources: `paper/icme2027/{main.tex,supplement.tex}` (references.bib unchanged)
- `pilot/transfer/icme_r23a/r23a_verify.py`
- `pilot/transfer/icme_r23a/R23A_INDEPENDENT_VERIFICATION.json`
- `pilot/transfer/icme_r23a/R23A_CLAIM_EVIDENCE_LEDGER.csv`
- `pilot/transfer/icme_r23a/R23A_BEFORE_AFTER_CLARITY_AUDIT.md`
- `pilot/transfer/icme_r23a/R23A_FINAL_REPORT.md`
- Updated records: `CURRENT_STAGE.md`, `MEMORY.md`

## 4. Remaining issues (retained, not R23A blockers)
- NeuroBOLT discovery remains retrospective/outcome-informed with overlapping 9-fit/3-held folds and no untouched external validation. B720/B1440 random controls lack N6/B360; PCA rows are single-arm; two-endpoint evidence is not comparable to three-allocation evidence.
- ds007216 inference conditions on fixed participants (n=13); 30 seeds measure inner-CV design sensitivity, not population variation. The four variation sources are now explicitly distinguished in main, but the underlying data cannot supply population-level allocation uncertainty.
- Circular-shift averages do not exclude slow drift or single-shift variance; restricted shifts retain residual covariance; the energy identity assumes fixed designs/V and target-independent penalties; no temporal decoder or calibrated predictor was evaluated; 89.0% C1 attribution is descriptive, not causal.
- Synthetic results are controlled existence evidence dependent on planted teachers; C1 per-ROI replay omitted at cap; top-k ROI subsetting is not supervision-budget-matched; paired budgets differ from scanner cost.
- Supplement retains expected float-induced whitespace on late pages (including Table S17 on page 9); no content missing.
- Main is exactly six pages with little slack; further additions require moving equivalent content to the supplement to preserve the page limit and page-5/page-6 layout.
- Working tree retains only the pre-existing legacy `paper/icme2027/render_r19a_figures.py` unstaged user edit after R23A scoped commit/push; it is intentionally preserved and not part of R23A.

**STOP after ICME-R23A. Not submitted to the conference.**
