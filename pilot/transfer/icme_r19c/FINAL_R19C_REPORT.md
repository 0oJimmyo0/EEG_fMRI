# FINAL REPORT — ICME-R19C (Scientific Rewrite and Consistency Correction)

- **Branch:** `codex/t0-transfer` (PR #3); **Baseline HEAD:** `0512afe5ae0890fe474a38ab2723ddbb6504fa6c`
- **Scope:** consistency corrections, abstract/introduction/discussion rewrite, verified related work, results fluency, bibliography update, clean build/ZIP, independent verification. **Zero** new experiments, fitting, datasets, GPU, downloads, or installs; visuals frozen byte-identically.

## Key corrections
- **Table S9 provenance:** allocation-only `A@10^5` cells set to `---`; column explicitly `Joint A@10^5`; joint counts retained from `R19B0_EVIDENCE_AUDIT.json`.
- **CV partitions:** separated combinatorial possible balanced partitions (`1/15/280`) from evaluated participant-labeled partitions (`74–79/117–120/10`) and slot-level partitions (`1/15/9–10`), with exhaustive N9 replay not run (estimated `35,520` inner-CV evaluations per rep×seed).
- **Definitions:** explicit NMSE/Pearson/evaluation-R² aggregation, negative-R² semantics, inner-CV loss over folds/ROIs divided by inner-training variance, and CV-1SE fold-SE (`ddof=1`/√3, largest grid ≤ min+SE).
- **Temporal reference:** temporal claims now reference Tables S3/S9; Table 4 is used only for metric-dependent preferences.
- **Pearson:** separately reports original `0.004668`, individual-shift mean `0.000943` (~80% attenuation), and signed shift-averaged `0.000050` (98.9% below original; ~19× below individual-shift mean), plus tie-respecting `99.0–100.0%` percentiles (`102/103` once, `103/103` five times).
- **Prose:** abstract (145 words) opens with the 360-observation decision; `91.3%` conditional bootstrap vs `0/9` design count explicitly non-equivalent; removed unsupported frozen-Ridge adoption claim; three-part audit with usefulness as the only gate; practical abstention implications; finding-oriented results headings; diagnostic-extension inventory compressed to a supplement pointer.
- **Related work:** added verified Bouthillier et al. (MLSys 2021), Hewitt & Liang (EMNLP-IJCNLP 2019), and Gauran, Ombao & Yu (arXiv:2408.03138, 2024/v2 2025); explained distinct allocation-decision contribution.

## Build & verification
- `main_anonymous_icme2027.pdf`: **6 pages**, US Letter, **145-word abstract**, 16 references, **0** raster images, **0** Type 3 fonts, **0** overfull/undefined/actual warnings, anonymous metadata.
- `supplement_anonymous_icme2027.pdf`: **5 pages**, US Letter, same font/raster cleanliness.
- `overleaf_icme2027_r19c.zip`: clean source/class/bst/figure archive; extracted and clean-compiled in a fresh directory (6 + 5 pages).
- `overleaf_icme2027_r19c.zip` SHA-256 and PDF hashes recorded in `pilot/transfer/icme_r19c/R19C_INDEPENDENT_VERIFICATION.json`.
- Independent verification script: **102/102 PASS** (`pilot/transfer/icme_r19c/verify_r19c.py`).
- All 11 rendered pages visually checked (contact sheets) for clipping/overlap/blank pages.

**Explicit STOP after ICME-R19C. No Overleaf sync performed.**
