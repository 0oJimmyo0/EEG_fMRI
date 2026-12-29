# FINAL REPORT — ICME-R21B Comprehensive Manuscript, Figure, and Table Revision

**Stage:** ICME-R21B. **Target:** ICME 2027 Main Track. **Branch:** `codex/t0-transfer`.
**Starting HEAD:** `3a0988e18be50e82fd3493fa74749f2db539f70b`.
**Scope:** manuscript/figure/table revision and independent verification only. **Zero** new experiments, fitting, scoring, downloads, GPU, or private-data access. Pre-existing legacy renderer user edits preserved untouched.

## 1. Scientific corrections and claim audit
- **Corrected multi-arm denominator enumeration:** the 146/432 aggregate is now reported as primary ordered 64/162, global 1/90, separate historical 26-channel bridge 46/72, and single-arm PCA 35/108 (sums: 146/432; 64+1+46+35=146; 162+90+72+108=432). Random controls 77/80; duplicated pretrained-reused rows 13/16; non-deployable interventions 5/28; total 241/556 useful and 228/540 unique. Main and Supplement S12/Table S17 now agree without double-counting.
- **Corrected omission counts:** for the four focus B1440 A–Cdf pairs, ΔG39 LOO/LOFO = 0/48 and 0/16; ΔG69 LOO/LOFO = 0/48 and 1/16 (one ordered F1 fold). Table S12 footnote and supplement text corrected.
- **Corrected G39 wording:** all four focus ΔG39 means are positive; 95% t-CIs exclude zero in three of four (bridge F1/F2 and ordered F2), while ordered F1 crosses zero. Replaced the erroneous “positive in three of four” phrasing.
- **Reconciled all remaining claims against source artifacts:** expanded 30-seed headline (0/25/5; 25/30 ≥95% retrospective support: 20 N6, 5 N9; support range 77.54–92.67%), historical 91.3% and 0/9 separation, baseline usefulness counts (1/90 point beat, 0/90 complete, 0/360 seeded), N3 invariance (3.33×10⁻¹⁶ historical mean diff; zero alpha/df ranges), temporal 607/618 counts and δD CIs (all three cross zero; 89.0% descriptive C1 share), external ds003768 table values (primary and five negative controls from immutable R13B summaries), two-endpoint five-reversal scope, matched macro controls, synthetic existence counts, and failure of original directional replication (+0.004487).
- **Preserved qualifications:** retrospective/outcome-informed discovery; dependent/overlapping folds (6/9 training overlap); no confirmatory/FWER/external/pretraining-specific/causal claim; weak usefulness outside retrospective discovery; no temporal decoder or calibrated predictor; restricted shifts only approximately zero covariance; fixed-V and target-independent-λ assumptions for the energy identity; synthetic dependence on planted teachers and per-ROI C1 omission.

## 2. Narrative, figures, tables, and layout
- **Narrative reorganized around RQ1–RQ3:** (1) conditional stability vs design sensitivity; (2) temporal specificity and energy-driven squared-error contrasts; (3) useful allocation disagreement. Abstract rewritten to **130 detex words** (<150); title, official `ieeeconf` `10pt,doubleanonymous` template, anonymity, references, and Generative AI Use Disclosure preserved. Internal stage labels (`P6-*`, `R*`) omitted from manuscript/supplement text.
- **Figures 2–4 redesigned from source data** with new renderer `paper/icme2027/render_r21b_figures.py`:
  - Fig. 2: historical curves, sorted 30-seed G69 contrasts, aligned retrospective ≥95% conditional support, highlighted 25 N6/5 N9 winners (20/5 above cutoff), separate historical reference.
  - Fig. 3: ΔG energy/alignment decomposition, shifted D across six runs, δD comparator attribution with participant CIs, and Pearson |D^(r)| individual attenuation vs signed cancellation.
  - Fig. 4: real B1440 G69 A/Cdf estimates with participant CIs (19ch primary and 26ch sensitivity separated) plus controlled synthetic strict reversals and regret; three-allocation real evidence kept distinct from two-endpoint B720 and synthetic evidence.
  - **Figure 1 preserved byte-identically** (SHA-256 `1408a2448b8d87f6370212239e61e82aba85536476ecfe929443a81e762795f1`).
  - Figures are displayed at full text width (`\textwidth`) with native 7–8 pt figure typography; no blanket scaling or template manipulation.
- **Main tables redesigned:** compact cohort table (Table 1) and compact external-control/negative-control table (Table 2); redundant design-variant table moved to Supplement Table S2; secondary inventories moved to supplement.
- **Supplement cleaned:** removed manual table-counter hacks; tables now sequential **S1–S17** with all cross-references resolving.
- **Build:** main **6 pages** (strict cap), supplement **9 pages**; clean build from official extracted `ieeeconf.cls`; no overfull/undefined/error warnings; US Letter; embedded fonts; zero Type 3 fonts; zero raster images; anonymous metadata; no internal codes/paths.
- **Visual inspection:** rendered and inspected all 6 main pages and all 9 supplement pages plus final Figures 2–4 at reading size. No clipping/overflow in main or figures. Minor residual float-induced whitespace remains on supplement pages 7 and 9 (content complete; tables S1–S17 sequential and readable).

## 3. Independent verification
- **Script:** `pilot/transfer/icme_r21b/r21b_verify.py`.
- **Receipt:** `R21B_INDEPENDENT_VERIFICATION.json` — **71/71 PASS, 0 FAIL**.
- **Claim ledger:** `R21B_CLAIM_EVIDENCE_LEDGER.csv` — 71 source-bound rows with artifact, verified value, location, status.
- **Checks include:** independent headline recomputation from `R20C_DS007216_PER_SEED.csv`; source-artifact checks for strata/denominators/omission counts/CIs/tables; external Table 2 values from immutable R13B summaries via committed git objects; independent recomputation of every plotted Fig. 2–4 value and comparison against `R21B_FIGURE_DATA.json`; figure/data hashes; clean rebuild text match; PDF page/fonts/anonymity/vector checks; supplement S1–S17 sequence; main cross-references; ZIP manifest/equality; legacy-renderer preservation.
- **Figure data record:** `R21B_FIGURE_DATA.json` (independently recomputed and matched exactly to source artifacts; max synthetic regret 5.7488% displayed as 5.75%).

## 4. Deliverables
- Main PDF: `paper/icme2027/main_anonymous_icme2027.pdf` (6 pages)
- Supplement PDF: `paper/icme2027/supplement_anonymous_icme2027.pdf` (9 pages)
- Overleaf-ready ZIP: `paper/icme2027/overleaf_icme2027_r21b.zip` (sources, bib, official `ieeeconf.cls`, four vector figure PDFs; clean-built to 6/9 pages)
- Figure assets and previews:
  - `paper/icme2027/figures/fig2_stability_vs_design.{pdf,svg,png}`
  - `paper/icme2027/figures/fig3_temporal_and_delta_d.{pdf,svg,png}`
  - `paper/icme2027/figures/fig4_synthetic_reversals.{pdf,svg,png}`
  - `paper/icme2027/R21B_VISUAL_REVIEW_SHEET.png`
  - Preserved: `paper/icme2027/figures/fig1_mechanism.pdf`
- Renderer: `paper/icme2027/render_r21b_figures.py`
- Verification/report artifacts: `pilot/transfer/icme_r21b/{r21b_verify.py,R21B_INDEPENDENT_VERIFICATION.json,R21B_CLAIM_EVIDENCE_LEDGER.csv,R21B_FIGURE_DATA.json,R21B_FINAL_REPORT.md}`

## 5. Preserved user edits
- Legacy `paper/icme2027/render_r19a_figures.py` pre-existing unstaged user edits (proper math notation for |D^(r)| and arrow-label placement) were left untouched and unstaged. The new R21B renderer was added alongside it and reconciles the intended typography/direction-label fixes within the redesigned Figs. 2–4. The two pre-existing figure assets edited in the working tree (fig3/fig4) were superseded by the verified redesign and committed as R21B deliverables; no unrelated user work was modified.

## 6. Remaining reviewer concerns / limitations
1. **Retrospective discovery only:** NeuroBOLT B1440/B720 useful disagreements are retrospective, outcome-informed, model/readout-selected, and discovery-cohort-only (12 participants/15 scans; no untouched external validation; locked-test participants exposed/unavailable).
2. **Dependent design:** outer folds train on nine participants and overlap 6/9 pairwise; leave-one-participant/fold sensitivity is descriptive, not independent replication. Random seeds are initialization controls, not participants.
3. **N6/B360 gaps:** B720/B1440 random controls and P6-C two-endpoint reversals lack N6 and B360; they are not comparable to three-allocation B1440 evidence. PCA rows are single-arm.
4. **Fixed participants and design seeds:** ds007216 inference conditions on 10 training-core/13 evaluation participants; the 30 CV-only seeds share allocations/participants and leave N3 invariant, measuring inner-CV design sensitivity rather than population variation; ds007216 B720 remains unqualified.
5. **Mechanism scope:** restricted circular-shift averages suppress correlation and do not exclude single-shift variance/slow drift; covariance is only approximately zero under restriction; the analytic energy identity assumes fixed designs/V and target-independent penalties; no temporal decoder or calibrated predictor was evaluated; 89% C1 attribution is descriptive, not causal.
6. **Synthetic scope:** six stringent reversals arise across three dependent teacher–SNR settings; C1 per-ROI replay omitted at compute cap; only 1/12 global arms useful; results are existence evidence, not prevalence.
7. **ROI subsetting:** top-k ROI selection is evaluation-leakage-free (0/5,760 leaks) but not supervision-budget-matched (ranking uses all nine training-core participants); no CI-supported/useful cells.
8. **Layout note:** main is at the 6-page limit with minimal headroom; future additions require moving/condensing content; supplement pages 7/9 retain float-induced whitespace.

## 7. Closeout
Records `CURRENT_STAGE.md` and `MEMORY.md` updated. Scoped public-safe changes committed/pushed to `origin/codex/t0-transfer`; remote HEAD verified equal; legacy renderer edits left unstaged/unmodified. **STOP after ICME-R21B.**
