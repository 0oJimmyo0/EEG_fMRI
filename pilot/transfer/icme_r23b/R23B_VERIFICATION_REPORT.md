# ICME-R23B Verification Report

**Stage:** ICME-R23B — visual communication and residual clarity corrections.  
**Base HEAD:** `9b62a844b4c78d1f878b64dd4a8ae56e0edce745` (`codex/t0-transfer`).  
**Scope:** visualization/text/caption/table corrections only; no new experiments, data access, refitting, or outcome selection.

## Verification result
- `pilot/transfer/icme_r23b/r23b_verify.py` — **24/24 PASS, 0 FAIL**.
- Receipt: `R23B_INDEPENDENT_VERIFICATION.json`.
- Claim/evidence ledger: `R23B_CLAIM_EVIDENCE_LEDGER.csv` (24 rows).
- All plotted values in `R23B_FIGURE_DATA.json` were independently recomputed from the original public-safe evidence under `pilot/transfer/`:
  - Fig. 1: allocation arithmetic, preference counts, 20 N6 vs. 5 N9 high-support split, 91.3% historical bootstrap, historical D anchors, real max regret 0.773%, energy terms.
  - Fig. 2: historical curves, all 30 sorted inner-CV seeds and supports, preference counts, zero predictor, historical reference seed/D.
  - Fig. 3: four-term energy decomposition, six original/restricted D pairs, historical D anchors, joint three-seed delta estimates/CIs, Pearson interaction attenuation/cancellation.
  - Fig. 4: real-data G69 estimates/CIs and regrets across four focus comparisons; six synthetic pairs, SEs, endpoint gains, and directional regrets; real max 0.773% vs. synthetic max 5.75%.
  - Supplement Fig. S1: joint three-seed delta-D/F1/C1 estimates and CIs, descriptive 89.0% share.
- Scientific semantics checked:
  - `+0.004487` is the R10 F1−C1 Arm-A B360 N3−N9 common-reference interaction; the manuscript now states it as the Adaptive-CV CBraMod-minus-band-power allocation-gain interaction, distinct from `ΔG` and `D`.
  - Training-window redraws, inner-CV variation, and evaluation bootstrap are separately defined.
  - `D^(r)` is described as a Pearson interaction contrast, not a raw correlation.
  - Retrospective discovery scope, overlapping folds, lack of external validation, and real-vs-synthetic non-comparability are preserved.
- Terminology replacement checked in rendered PDFs: no residual `ordered`, `bridge`, `complete-useful`, `read-only`, `Arm A`, `9-fit/3-held`, `training-core`, `single-arm`, `teacher`, or `unqualified` project jargon.
- Captions, table values (Table 1 order/roles; Table 2 seven numeric rows and negative-control definitions), citations (15/15), supplement cross-references, and `Supplement Fig. S1` resolve with no `??`.
- Clean official-template build from workspace sources gives **main 6 pages / supplement 9 pages**, US Letter, embedded fonts, zero Type 3/raster images, anonymous metadata/text, no hard LaTeX warnings, overfull boxes, or undefined references.
- `overleaf_icme2027_r23b.zip` contains the 11 expected files (sources, official class/bst files, five R23B figure PDFs) and independently clean-compiles to matching 6/9-page text.
- Preservation: old R22/R23A evidence and old figure assets are unchanged from base HEAD; the pre-existing `paper/icme2027/render_r19a_figures.py` user modification remains unstaged and is not part of R23B.

## Deliverables
- `paper/icme2027/main_anonymous_icme2027.pdf` — SHA-256 `35f6a1b05c59b3cb355c17be2f967a393ff28900833251dd1f7fd642db6c88df`
- `paper/icme2027/supplement_anonymous_icme2027.pdf` — SHA-256 `ed03167a184a7e18c65cb240f987aa7e4559586f8d186606d1e8ca07b263b99e`
- `paper/icme2027/overleaf_icme2027_r23b.zip` — SHA-256 `9a724353216c86e4a98d3d73fab410987b0cf72052e0e8436a34e8ca572862d7`
- `paper/icme2027/R23B_BEFORE_AFTER_CONTACT_SHEET.png`
- `pilot/transfer/icme_r23b/R23B_GRAYSCALE_CHECK.png`
- `pilot/transfer/icme_r23b/R23B_FIGURE_DATA.json`
- `pilot/transfer/icme_r23b/r23b_verify.py`
- `pilot/transfer/icme_r23b/R23B_INDEPENDENT_VERIFICATION.json`
- `pilot/transfer/icme_r23b/R23B_CLAIM_EVIDENCE_LEDGER.csv`
- `pilot/transfer/icme_r23b/R23B_VERIFICATION_REPORT.md`
- `pilot/transfer/icme_r23b/R23B_REMAINING_READABILITY_ISSUES.md`

**STOP after ICME-R23B. Not submitted to the conference.**
