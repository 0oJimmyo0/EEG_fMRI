# Fresh Independent Peer Review Pass — ICME-R17A-R

**Role:** Independent critical reviewer (`peer-review` skill activated).  
**Overall Assessment:** Substantially stronger and more rigorous than `R17A`. Adding exact quantitative `ds003768 B270`/`B180` primary and five-control results, separating `p_t` and `p_sf` throughout, removing `\resizebox`, tightening the abstract, and explicitly disclosing the SPS `ieeeconf.cls` access blocker all meaningfully improve scientific precision and transparency.

## Remaining Major Items (Before Final Submission)
1. **Authentic SPS `ieeeconf.cls` template (formatting blocker):** Must be downloaded interactively from `https://www.overleaf.com/latex/templates/ieee-signal-processing-society-conference-and-workshop-template/xdqvgfmfghwj`, placed in `paper/icme2027/`, and recompiled with `\documentclass[10pt,doubleanonymous]{ieeeconf}` (confirming automatic line numbering and page budget `<= 6` pages).
2. **Only 3 design seeds on `ds007216`:** Sufficient to demonstrate instability relative to the historical single seed, not to estimate precise design-distribution quantiles.
3. **Conditional inference on fixed `ds007216` cohorts (`n=13`):** Generalization across unseen training cohorts remains open.
4. **Weak real-data usefulness (`0/90`, `0/360`):** Properly framed as motivating the controlled synthetic existence proof.

## Minor Items
1. Wrap proper nouns/acronyms (`{CBraMod}`, `{EEG}`, `{fMRI}`, `{BCI}`, `{LaBraM}`) in `references.bib` titles to preserve capitalization under `IEEEtran.bst`.
2. Re-check line wrapping and float placement once migrated onto official SPS `ieeeconf.cls`.
