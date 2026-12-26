# Independent Adversarial Peer Review — ICME-R17E

**Manuscript:** *When Readouts Disagree: Auditing Supervision Allocation in EEG-to-fMRI Prediction*
**Supplement:** *Supplementary Material* (3 pages, official SPS `ieeeconf.cls` V1.1, `doubleanonymous`)
**Venue:** IEEE ICME 2027 Main Track

## Summary
The manuscript audits whether empirical EEG-to-fMRI supervision-allocation rankings ($N_3$ vs. $N_6$ vs. $N_9$) remain reliable across linear readout protocols, training-design realizations, temporal circular shifts, and four non-pooled real cohorts, supplemented by a controlled synthetic reversal benchmark. All R17D defects (literal Markdown `**`, abbreviated Ooi et al. 2025 entry, missing synthetic teacher equations, missing `2×10×6=120` derivation, and missing anonymous supplement) are resolved.

## Strengths
1. **Transparency & Rigor:** Strict non-pooling across four cohorts; explicit separation of interaction ($D$), preference disagreement, strict reversal ($G_a G_b < 0$ and $N_a^* \neq N_b^*$), and complete predictive usefulness.
2. **Full Reproducibility Package:** Companion 3-page anonymous supplement and 719 KB public-safe ZIP containing verified aggregate tables, exact $\mathrm{AG}(2,3)$ / shared-coordinate $q$ equations, per-seed restricted-shift decomposition, all 6 synthetic reversals, and independent verification receipts (`21,600/21,600` penalties, `4,680/4,680` NMSE cells, `120/120` synthetic replay).
3. **Publication Quality:** Unmodified official SPS `ieeeconf.cls` V1.1 (`doubleanonymous`), 5 pages main (≤6 limit), 139-word abstract (100–150 limit), 0 LaTeX/BibTeX warnings, 0 overfull hboxes, 0 Type 3 fonts, 0 unembedded fonts, and 0 literal `**` in extracted PDF text.

## Remaining Limitations (Honestly Disclosed)
1. **Conditional Inference & Three Seeds:** All ds007216 inference is conditional on fixed 10 training-core and 13 evaluation participants; 3 design seeds characterize sensitivity rather than precise variance quantiles.
2. **Weak Real-Data Usefulness:** `0/90` historical and `0/360` seeded ds007216 cells pass complete predictive usefulness; no real-data allocation reversal is claimed on ds003768 or ds002725.
3. **SPS Anonymity Wording:** The unmodified official SPS `ieeeconf.cls` V1.1 automatically prints `"Anonymous submission / Author names and affiliations withheld for review"` rather than `"Anonymous ICME Submission"` when `doubleanonymous` is enabled (preserves full double-anonymous compliance without modifying class internals).
4. **Synthetic Teacher Dependence:** All 6 original useful reversals involve $F_1$, shared mappings, and correlated residuals (5 use $F_1$-planted teachers); they are existence demonstrations, not population estimates.

## Overall Recommendation
**Weak Accept / Accept (Submission-Ready)** — High confidence. Ready for author final verification and submission; no further experiments or formatting edits required.
