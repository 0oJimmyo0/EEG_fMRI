# ICME-R23A Before/After Clarity Audit

**Scope:** main manuscript clarity and narrative restructuring only; no new experiments, data access, changed calculations, fabricated claims, or citations. **R22 evidence and qualifications preserved.**  
**Verification:** `R23A_INDEPENDENT_VERIFICATION.json` — **26/26 PASS, 0 FAIL**.  
**Metrics source:** computed from `git show HEAD:paper/icme2027/main.tex` (R22) and current `main.tex`.

## Quantitative before/after

| Metric | R22 before | R23A after | Change |
|---|---:|---:|---|
| Main pages | 6 | 6 | unchanged |
| Supplement pages | 9 | 9 | unchanged |
| Main word count (source tokens) | 3307 | 3283 | −24 despite added definitions/explanations |
| Abstract words | 143 | 142 | within 100–150 target (~125–145) |
| Internal model/arm identifiers in main | 23 | 4 | only caption mappings for frozen figure labels (e.g., “labeled F1”) |
| Exact seed tokens in main (20261222, 5001, 42/1024/3407) | 3 | 0 | moved to supplement S2/S11 |
| AG(2,3) mechanics mentions in main | 1 | 0 | moved to supplement S2 |
| Omission-count tokens in main (0/48, 0/16, 1/16, 0/60, 0/20) | 6 | 0 | moved to supplement S12/S14 |
| Main equations | 3 | 3 | reorganized: NMSE, regret, shift identity; full null-energy identity moved to S4 |
| Citations | 15/15 | 15/15 | unchanged |
| Figure assets | frozen | frozen | Fig.1 byte-identical; all figure files/renderer unchanged |

## Narrative and clarity changes

### R22 before
- **Opening:** began with general simultaneous EEG–fMRI motivation; the 360-observation allocation example, `B`, `N_k`, paired-observation definition, and participant–duration tradeoff were not established in the opening.
- **Framework:** began with common-reference NMSE and formulas; model/representation and Ridge-probe concepts arrived later, and `G_{39}/G_{69}`, `ΔG`, `D`, and regret were densely packed. The full conditional null-energy identity and derivation were in the main text.
- **Main body:** used internal identifiers (`F_1/F_2/C_1/C_2/R_1/R_2`, `A/C_df`), exact seeds, AG(2,3) mechanics, duplicate accounting, omission counts, and secondary-control details; several paragraphs mixed implementation details with scientific findings.
- **Results:** findings were present but RQ1 did not foreground that 20 `N_6` and 5 `N_9` winners both exceeded the retrospective 95% cutoff; transitions between RQs were implicit; secondary controls appeared in the main text.
- **Conclusion:** stated conclusions but did not consistently return to a single central question.

### R23A after
1. **One central question throughout.** Abstract, introduction, and conclusion now ask and answer: *Can linear probes reliably guide paired-data allocation?* The abstract reports 142 words, is accessible, and contains no internal dataset/arm/budget notation.
2. **Introduction opens with the decision.** It starts with 360 paired observations, defines a paired observation, expands EEG/fMRI, defines `B`, `N_3/N_6/N_9` and the `B/k` rule, defines frozen linear probes, explains the participant-breadth vs within-participant-duration tradeoff, and chains RQ1 stability → RQ2 temporal specificity → RQ3 usefulness. The research gap is stated explicitly.
3. **Concepts introduced before formulas.** Representations (pretrained CBraMod, LaBraM, band-power, random controls), Ridge regularization, penalty-selection rules (Adaptive CV, matched-df, Fixed-100, CV-1SE, Historical CV), and four distinct sources of variation (allocation strategy, realized training draw, inner-CV variation, evaluation bootstrap) now precede `G_{39}/G_{69}`, `ΔG`, and `D`.
4. **Statistics explained in plain language.** The framework now explains common-reference NMSE, why `NMSE=1` is the training-reference variance scale while the zero predictor need not equal one (0.9734 here), Pearson `r`, evaluation `R^2` (can be negative), the four usefulness criteria, descriptive `p_t/p_sf`, strict reversal, useful disagreement (both readouts pass every available allocation gate), the signs of `ΔG` and `D`, and directional relative regret (fractional penalty to the wrong probe).
5. **Simplification and supplement ownership.** The full conditional fixed-reference null-energy derivation moved to Supplement S4; main retains the assumptions (fixed designs/reference variances, target-independent penalty; no plug-in for estimated `V` or outcome-adaptive CV) and the takeaway (null-target prediction energy is nonzero; shrinkage reduces the cross-map term but neither creates alignment nor removes the intercept contribution). Exact seeds, AG(2,3) mechanics, duplicate accounting, omission counts, per-ROI/top-k/offset secondary-control details, and historical readout-specific endpoint gaps live in the supplement (S2–S5, S7–S12, S14, S17; historical gaps added to S3). Main retains correct cross-references.
6. **Finding-first Results.**
   - **RQ1** leads with high conditional support not identifying a stable allocation; highlights the conflicting high-support winners (20 `N_6` vs 5 `N_9` above the retrospective 95% cutoff across 30 designs), while keeping historical 91.3%, original 0/9, and failed usefulness (1/90 point estimate; 0/90 complete-useful) distinct.
   - **RQ2** leads with persistent energy and no temporal requirement; retains the four-term decomposition, shift persistence, joint three-seed estimates with CIs crossing zero, descriptive 89.0% share (not causal), Pearson attenuation/cancellation, and external ds003768 negative controls with uncertainty.
   - **RQ3** leads with useful but small retrospective disagreement; prioritizes both probes passing all three allocation gates while choosing N9/N6, primary G69/G39 CI directions, 0.773% maximum regret, and no external confirmation; random and synthetic results remain concise with correct scope qualifications.
7. **Transitions and conclusion.** RQ1→RQ2 and RQ2→RQ3 transitions are explicit; the conclusion returns to the central question, summarizes RQ1–RQ3, and gives actionable evaluation guidance and preserved limitations. No internal audit-log language, no timeline commentary, and no unexplained abbreviations remain in main.

## Verification and preservation checks
- Every retained/reworded numeric and qualitative claim was checked against R22 receipts and original frozen sources (R15B, R16A, R16CR, R16D, R19B0, R20C, R13B, R12E); 26/26 verification checks passed.
- First-use definitions, mathematical signs, cohort scope, supplement cross-references, citations (15/15), anonymous compliance, official template constraints, figure/title freeze, clean main 6-page/supplement 9-page builds, and independent R23A ZIP rebuild all passed.
- All final main pages and supplement pages were rendered and visually inspected at reading size; Discussion and Limitations finish on page 5, and page 6 contains Fig. 4, disclosure, and references only.
