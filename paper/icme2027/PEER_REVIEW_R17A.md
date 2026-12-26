# Independent Critical Peer Review Pass — ICME-R17A First Anonymous Draft

**Role:** Critical reviewer (`peer-review` skill activated).  
**Target:** *When Readouts Disagree: Auditing Supervision Allocation in EEG-to-fMRI Prediction* (`main_anonymous_icme2027.pdf`, 5 pages, US Letter, anonymous).

## Overall Assessment
**Strong methodological audit with exceptional honesty and numerical traceability.** The manuscript directly confronts negative findings (failed original directional replication, `0/90` and `0/360` complete predictive usefulness, collapse of single-seed contrasts under faithful nested re-draws, and asymmetric $\delta D$ behavior dominated descriptively by $C_1$) rather than cherry-picking favorable settings.

## Major Objections (Unresolved — Future Revision Only; Do Not Change Methodology)
1. **Limited number of training-design seeds (`n=3`):** Three master seeds (`42, 1024, 3407`) reveal sensitivity relative to the historical single seed (`20261222`), but three realizations yield coarse estimates of between-seed variance. A camera-ready or follow-up revision should explain clearly why three seeds suffice as a sensitivity demonstration without claiming precise design-distribution quantiles.
2. **Conditional inference on fixed `ds007216` cohorts (`10` core / `13` eval):** All seeded runs share the same training-core and evaluation participants. Generalization to unseen training cohorts or larger sample sizes remains open.
3. **Asymmetric real-data evidence depth across cohorts:** `ds003768 B270` (prospective primary external) is cited from immutable external verification without a full companion table of its `B270`/`B180` primary CIs inside the main text. Adding one compact row/column of exact verified `ds003768` estimates (from the frozen ledger) in a revision will strengthen cross-cohort completeness.
4. **Weak real-data predictive usefulness (`0/90`, `0/360`):** Readers may ask whether readout disagreement in real EEG--fMRI matters if models underperform zero. The paper appropriately turns to the controlled synthetic benchmark as existence evidence, though it should continue emphasizing that real-data utility remains limited.

## Minor Objections & Editorial Notes
1. **Page budget headroom (~1.2 pages available):** Current draft is 5 full pages (under the 6-page ICME limit), leaving clean room to expand the `ds003768` prospective table, `ds002725` exploratory summary, and exact `delta_D` CI table without compressing margins.
2. **Bibliographic polish:** BibTeX lower-cased `"CBraMod"`, `"EEG"`, `"fMRI"`, `"BCI"` in `references.bib` titles; wrap proper nouns/acronyms in `{...}` in a future revision pass.
3. **No internal leaks verified:** Zero internal stage codes, zero author/institution identifiers, zero private paths, zero Type 3 fonts, zero undefined references, zero overfull hboxes.
