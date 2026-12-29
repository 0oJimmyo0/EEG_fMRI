## Current Stage: ICME-R23C COMPLETE — Final Editorial and Scientific Consistency Pass (2026-12-29)
- **Status:** `FINAL_EDITORIAL_CONSISTENCY_VERIFIED` (**Explicit STOP after ICME-R23C; NOT submitted; no new experiments/data/fitting**)
- **Starting HEAD:** `eb2b906d087c27f9691ae2289da022f15b059af2` (R23B).
- **Text/definitions:** Section 3.3 explicitly defines Pearson gain `G_{39}^{(r)}(m,a)=r(m,a,N_9)-r(m,a,N_3)`, clarifies NMSE minimization vs correlation maximization, and defines `D^{(r)}` as an interaction contrast; Supplement S2 aligned. Temporal claims qualified (full-shift averaging vs restricted shifts; attenuation vs complete removal; raw correlation vs Pearson interaction); RQ2 heading changed to “Squared-error contrasts persist under temporal misalignment.” Added intuitive candidate training pool/shared reference variance/prediction energy definitions, Adaptive CV vs matched-df explanation, and within-model ΔG → interaction D transition.
- **Prose/limitations:** Abstract 125 words retains 20 N6 vs 5 N9 high-support split and retrospective 95% threshold; removed prevalence/widespread-acquisition claims; Related Work differentiates NeuroBOLT, UnEBOLT, NeuroSync-Bench, NEST with verified citations. Limitations rewritten scientifically; duplicate/PCA/omission/secondary eligibility details moved to Supplement S13/Table S17; actionable practitioner guidance ends the manuscript.
- **Visual:** Fig. 1B redrawn as original/shifted target comparisons on a shared time axis with identical fixed predictions; repeated annotations and “alignment removed” wording removed. Fig. 4 synthetic labels enlarged; individual-gain CIs/SEs explicitly distinguished from interaction CIs. Fig. 2/3/Supplement Fig. S1 preserved byte-identically; all plotted values unchanged.
- **Verification/build:** `pilot/transfer/icme_r23c/r23c_verify.py` **18/18 PASS** with receipt/claim ledger/changelog/report; independent R10/R16A/R20C/R16CR evidence checks; clean official-template build **main 6 pages / supplement 9 pages**, US Letter, embedded fonts, zero Type 3/raster/overfull/undefined; all pages and updated figures inspected; ZIP independently clean-built to matching 6/9 pages.
- **Deliverables:** `paper/icme2027/{main.tex,supplement.tex,main_anonymous_icme2027.pdf,supplement_anonymous_icme2027.pdf,overleaf_icme2027_r23c.zip,render_r23c_figures.py,figures/fig1_questions_r23c.*,figures/fig4_useful_disagreement_r23c.*}`; `pilot/transfer/icme_r23c/*`; updated records. Legacy `render_r19a_figures.py` edit preserved unstaged. Scoped files committed/pushed `codex/t0-transfer`; remote HEAD verified; Overleaf synced after intervening-edit check and fresh-clone build verified. **STOP after ICME-R23C.**

---

## Current Stage: ICME-R23B COMPLETE — Visual Communication and Residual Clarity Corrections (2026-12-29)
- **Status:** `VISUAL_CLARITY_CORRECTIONS_VERIFIED` (**Explicit STOP after ICME-R23B; NOT submitted; no new experiments/fitting/scoring/downloads/GPU/private-data access**)
- **Starting HEAD:** `9b62a844b4c78d1f878b64dd4a8ae56e0edce745` (R23A).
- **Figures:** new versioned `render_r23b_figures.py` produced Fig. 1–4 and Supplement Fig. S1: intuitive three-question overview with separate cohorts; fixed-allocation 30-seed conflict (20 N6 vs 5 N9) and separate 91.3% historical bootstrap; CBraMod curves/all 30 sorted seeds with direct high-support annotation; energy decomposition, shift-induced D rise, and Pearson interaction attenuation; enlarged real-data panel with 19/26-channel labels and separate 0.773% real vs 5.75% synthetic regret. Comparator attribution moved to Supplement Fig. S1. Figure labels enlarged, clipping/overlap repaired, grayscale/contact sheets generated.
- **Text/tables:** `+0.004487` corrected as Adaptive-CV CBraMod-minus-band-power N3−N9 allocation-gain interaction distinct from ΔG and D; training-window redraws distinguished from inner-CV variation; `D^(r)` clarified as Pearson interaction contrast; project jargon removed; abstract 125 words; Table 1 reordered/simplified; Table 2 negative controls and takeaway clarified with values preserved; captions rewritten self-contained.
- **Verification/build:** `pilot/transfer/icme_r23b/r23b_verify.py` **24/24 PASS** (receipt + 24-row claim ledger); independent recomputation of all plotted values against R10/R16A/R16C/R16D/R19B0/R20C sources; main **6 pages**, supplement **9 pages**, official template, US Letter, embedded fonts, zero Type 3/raster/overfull/undefined; all 15 pages inspected; ZIP independently clean-built to matching 6/9 pages.
- **Deliverables:** `paper/icme2027/{main.tex,supplement.tex,main_anonymous_icme2027.pdf,supplement_anonymous_icme2027.pdf,overleaf_icme2027_r23b.zip,R23B_BEFORE_AFTER_CONTACT_SHEET.png,render_r23b_figures.py,figures/fig{1_questions,2_allocation_evidence,3_energy_alignment,4_useful_disagreement,S1_delta_d_comparator}_r23b.*}`; `pilot/transfer/icme_r23b/{R23B_INDEPENDENT_VERIFICATION.json,R23B_CLAIM_EVIDENCE_LEDGER.csv,R23B_VERIFICATION_REPORT.md,R23B_REMAINING_READABILITY_ISSUES.md,R23B_FIGURE_DATA.json,R23B_GRAYSCALE_CHECK.png}`; legacy `render_r19a_figures.py` user edit preserved unstaged. Scoped files committed/pushed `codex/t0-transfer`; remote HEAD verified; authorized Overleaf project synced and fresh-clone build verified. **STOP after ICME-R23B.**

---

## Current Stage: ICME-R23A COMPLETE — Main Manuscript Clarity and Narrative Restructuring (2026-12-29)
- **Status:** `CLARITY_NARRATIVE_RESTRUCTURED_VERIFIED` (**Explicit STOP after ICME-R23A; NOT submitted; no new experiments/fitting/scoring/downloads/GPU/private-data access**)
- **Starting HEAD:** `d990de67de873add20e4d2ebece8ab0ee43ecb92` (R22).
- **Central question/narrative:** main now asks and answers *Can linear probes reliably guide paired-data allocation?* across abstract/introduction/conclusion. Introduction opens with 360 paired observations and defines paired observation, EEG/fMRI, `B`, `N_k`, frozen linear probes, and participant-duration tradeoff; RQ1→RQ2→RQ3 chain explicit.
- **Framework clarity:** representations/Ridge/penalty rules and four variation sources (allocation strategy, realized training draw, inner-CV variation, evaluation bootstrap) precede `G39/G69`, `ΔG`, `D`. Plain-language definitions added for common-reference NMSE, zero-vs-one reference (0.9734), `r`, `R²`, usefulness criteria, `p_t/p_sf`, matched-df, strict reversal, useful disagreement, signs, and directional regret. Main body uses descriptive model names; internal identifiers only in caption label mappings.
- **Simplification:** full fixed-reference null-energy derivation moved to Supplement S4 (assumptions + takeaway kept in main); exact seeds, AG(2,3), duplicate accounting, omission counts, secondary controls, and historical readout gaps moved/retained in supplement (S2–S5, S7–S12, S14, S17; S3 adds historical gaps +0.00219/−0.00215/−0.00172). Results lead with findings, keep RQ1 high-support conflict 20 `N6`/5 `N9`, RQ2 persistent energy vs alignment with external controls, RQ3 N9/N6 disagreement/0.773% regret/retrospective scope, and concise random/synthetic qualifications. Abstract 142 words (100–150), no internal notation; title/figures frozen.
- **Verification/build:** `pilot/transfer/icme_r23a/r23a_verify.py` **26/26 PASS** (`R23A_INDEPENDENT_VERIFICATION.json`, 26-row claim ledger); claims checked against R22/frozen sources; 15/15 citations, all supplement refs S1–S17 resolve; official template checks; main **6 pages**, supplement **9 pages**, zero warnings; page 5 contains complete Discussion/Limitations; page 6 Fig.4/disclosure/references; all 6+9 pages visually inspected; R23A ZIP independently clean-built to matching 6/9 pages.
- **Deliverables:** `paper/icme2027/{main.tex,supplement.tex,main_anonymous_icme2027.pdf,supplement_anonymous_icme2027.pdf,overleaf_icme2027_r23a.zip}`; `pilot/transfer/icme_r23a/{r23a_verify.py,R23A_INDEPENDENT_VERIFICATION.json,R23A_CLAIM_EVIDENCE_LEDGER.csv,R23A_BEFORE_AFTER_CLARITY_AUDIT.md,R23A_FINAL_REPORT.md}`; updated records; legacy `render_r19a_figures.py` user edit preserved unstaged. Scoped changes committed/pushed `codex/t0-transfer`; remote HEAD verified. **STOP after ICME-R23A.**

---

## Current Stage: ICME-R22 COMPLETE — Final Corrections and Submission Freeze (2026-12-29)
- **Status:** `FINAL_CORRECTIONS_FREEZE_VERIFIED` (**Explicit STOP after ICME-R22; NOT submitted to conference; no new experiments/fitting/scoring/downloads/GPU/private-data access**)
- **Starting HEAD:** `8ab4086842103e9bae587d504e40e0732a9f8dfc` (R21C).
- **R22 bounded corrections:** joint three-seed `delta-D=+0.001402`/`delta-F1=+0.000154`/`delta-C1=-0.001248` and descriptive 89.0% C1 share explicitly separated from six-run directional counts (D 6/6, delta-C1 6/6, signed/absolute delta-F1 4/6) in main and Supplement S4; RQ3 omission counts labelled as interaction contrasts `Delta-G39`/`Delta-G69` (B1440 `0/48`,`0/16` vs `0/48`,`1/16`; B720 `Delta-G39` `0/60`,`0/20`); `0/120` qualified as dependent nested-protocol arm comparisons and kept distinct from 30-seed inner-CV `5/30` (original `0/9`, independent `0/6`, total `0/15` preserved); Fig.2 caption production commentary/operational jargon removed (`pretrained CBraMod`, `$B=360$`, `30 inner-CV seeds`, `selected allocation`); Fig.1–4 assets/renderer frozen byte-identically; supplement Table S2 caption `pretrained CBraMod`, S4 `we use`; fixed supplement S-refs (Arm-A→S1; discovery→`Supplement~S12 and Table~S17`); removed uncited `holm1979simple` bib entry (15/15 cited/resolved).
- **Writing/layout:** abstract 143 words (<150; no internal notation); finalized transitions/conclusion/guidance; Discussion + complete Limitations end on page 5 (`scanner cost.`), page 6 = Fig.4 + disclosure + references; Table 1 ragged-right, Table 2 retained; Supplement S5 retains offset-removal endpoint detail.
- **Build/verification:** main **6 pages**, supplement **9 pages**; clean official-template build zero warnings/overfull/undefined/citations; US Letter, embedded Type1 fonts, 0 Type3/raster, anonymous metadata, automatic line numbers, no internal codes; all 6+9 pages rendered and visually inspected. `pilot/transfer/icme_r22/r22_verify.py` **45/45 PASS** (`R22_INDEPENDENT_VERIFICATION.json`, 45-row `R22_CLAIM_EVIDENCE_LEDGER.csv`); independent Eq.(1)/(2)/(3) fixtures, denominator reconciliation, citation/supplement-ref checks, official template/rule checks, clean rebuilds from workspace and R22 ZIP (`6+9` pages, matching text).
- **Deliverables:** `paper/icme2027/{main_anonymous_icme2027.pdf,supplement_anonymous_icme2027.pdf,overleaf_icme2027_r22.zip,main.tex,supplement.tex,references.bib}`; `pilot/transfer/icme_r22/{r22_verify.py,R22_INDEPENDENT_VERIFICATION.json,R22_CLAIM_EVIDENCE_LEDGER.csv,R22_SUBMISSION_CHECKLIST.md,R22_FINAL_REPORT.md}`; legacy `render_r19a_figures.py` user edits preserved unstaged. Scoped changes committed/pushed to GitHub `codex/t0-transfer`; remote HEAD and Overleaf parity verified. **STOP after ICME-R22.**

---

## Current Stage: ICME-R21C COMPLETE (2026-12-29)
- **Status:** `TECHNICAL_CORRECTIONS_FINAL_POLISH_VERIFIED` (**Explicit STOP after ICME-R21C; no new experiments/fitting/scoring/GPU/downloads/private-data access**)
- **Starting HEAD:** `f4028a26bb0cb7be8e3595c10a84043d6bbb0e73`.
- **P0 corrections:** Eq.(3) verified against R12B/S4, definitions of m/q/L_lambda/M_lambda added, incorrect "shrinkage raises null energy" removed and replaced by nonzero design-/penalty-dependent null-energy explanation with fixed-V/target-independent-lambda caveats (plus independent numeric matrix fixture); abstract/RQ2/Discussion distinguish shift-invariant prediction energy from alignment-driven delta-D; 0/9 qualified as original nine designs and expanded 5/30 N9 kept separate; useful disagreement defined as distinct preferences AND all available allocation gates passed; Fig.2B-C/Fig.3B references corrected to actual designs.
- **Writing/visual:** abstract 138 words with no internal dataset/arm/budget notation; intro/related gap strengthened; RQ1-RQ3 lead with findings; RQ3/Discussion simplified with inventories/duplicates/PCA/seed IDs moved to supplement; synthetic construction briefly explained in main; Fig.1 byte-identical; Fig.2C 0-1 axis with outside annotations; Fig.3 simplified; Fig.4 encoder names/direction labels/simplified legends with offset-removal sensitivity moved to Supplement S5; Table1 shortened with ragged-right columns, Table2 retained; Discussion/Limitations complete on page5 (no orphaned text on page6).
- **Build/verification:** main **6 pages**, supplement **9 pages**; clean official-template build zero warnings/overfull/undefined; US Letter, embedded fonts, 0 Type3/raster, anonymous; all pages/figures inspected; `pilot/transfer/icme_r21c/r21c_verify.py` **35/35 PASS** (`R21C_INDEPENDENT_VERIFICATION.json`, 35-row ledger); ZIP clean-built 6+9.
- **Deliverables:** `paper/icme2027/{main.tex,supplement.tex,main_anonymous_icme2027.pdf,supplement_anonymous_icme2027.pdf,overleaf_icme2027_r21c.zip,R21C_VISUAL_REVIEW_SHEET.png,render_r21b_figures.py,figures/fig{2,3,4}*}`; `pilot/transfer/icme_r21c/*`; legacy `render_r19a_figures.py` user edits preserved unstaged. Scoped changes committed/pushed `codex/t0-transfer`; remote HEAD verified. **STOP after ICME-R21C.**

---

## Current Stage: ICME-R21B COMPLETE (2026-12-29)
- **Status:** `MANUSCRIPT_FIGURES_TABLES_REVISED_BUILT_VERIFIED` (**Explicit STOP after ICME-R21B; no new experiments/fitting/scoring/GPU/downloads/private-data access**)
- **Starting HEAD:** `3a0988e18be50e82fd3493fa74749f2db539f70b`.
- **Scientific corrections:** P6-B1/multi-arm 146/432 enumeration corrected as primary 64/162 + global 1/90 + bridge26 46/72 + PCA 35/108; ΔG39 LOO/LOFO 0/48, 0/16; ΔG69 0/48, 1/16; G39 wording corrected (all four focus means positive; 3/4 CIs exclude zero; ordered F1 crosses zero); all denominators/uncertainty/comparability audited.
- **Narrative/figures/tables:** main reorganized around RQ1–RQ3; abstract 130 words; title/template/anonymity/disclosure/references preserved; Figs. 2–4 redesigned from verified sources (30-seed sorted G69/support; ΔG/D/δD + attenuation/cancellation; real B1440 G69 separated 19ch/26ch + synthetic strict reversals); Fig. 1 preserved byte-identically (hash `1408a244…`); main tables compacted to cohort + external-control; supplement tables sequential S1–S17; new `render_r21b_figures.py`.
- **Build/visual:** main **6 pages**, supplement **9 pages**; clean official `ieeeconf.cls` build zero overfull/undefined/error warnings; US Letter, embedded fonts, 0 Type 3, 0 raster, anonymous metadata; all 6+9 pages and final Figs. 2–4 visually inspected at reading size. Supplement pages 7/9 retain minor float-induced whitespace.
- **Verification:** `pilot/transfer/icme_r21b/{r21b_verify.py,R21B_INDEPENDENT_VERIFICATION.json,R21B_CLAIM_EVIDENCE_LEDGER.csv,R21B_FIGURE_DATA.json,R21B_FINAL_REPORT.md}`; **71/71 PASS, 0 FAIL** (headline, source claims, tables, independent figure data, clean build, PDF/zip checks, legacy-renderer preservation).
- **Deliverables:** `paper/icme2027/{main.tex,supplement.tex,main_anonymous_icme2027.pdf,supplement_anonymous_icme2027.pdf,overleaf_icme2027_r21b.zip}`, `paper/icme2027/figures/fig{2,3,4}*` + `R21B_VISUAL_REVIEW_SHEET.png`, `render_r21b_figures.py`; legacy `render_r19a_figures.py` user edits preserved unstaged. Scoped public-safe changes committed/pushed `codex/t0-transfer`; remote HEAD verified. **STOP after ICME-R21B.**

---

## Current Stage: ICME-R21A COMPLETE (2026-12-29)
- **Status:** `MANUSCRIPT_R20ABC_INTEGRATED_BUILT_VERIFIED` (**Explicit STOP after ICME-R21A; no new experiments/fitting/scoring/GPU/downloads/private-data access/manuscript-unrelated changes**)
- **Starting HEAD:** `b51042a033011d383fc430eae1024bf9707b5b26`.
- **Headline independently verified from R20C per-seed CSV:** 30 predeclared CV-only designs have preferences **N3/N6/N9 = 0/25/5**; **25/30** have ≥95% conditional bootstrap support for their winner (**20 N6, 5 N9**); 95% cutoff explicitly retrospective; five remaining N6 winners support 77.54–92.67%; historical 91.3%, original 0/9, existing 3, cumulative 33, and expanded 30 kept on separate denominators.
- **Main revision:** abstract rewritten (145 words <150); introduction/related work/framework/results/discussion/limitations rewritten around design sensitivity, temporal specificity (fixed-reference energy derivation with fixed-V/target-independent-λ assumptions and caveats), and useful disagreement; 30-seed audit; NeuroBOLT B1440 A–C disagreements ($G_{69}$ vs $G_{39}$, bridge26 separate, bootstrap disagreement 0.657–0.874, regret 0.773%, LOO/LOFO 0/48 & 0/16, fold overlap 6/9, retrospective selection, no pretraining claim); five random-feature B720 endpoint reversals ($N_3/N_9$ only) + matched controls; synthetic existence-only exact counts; all R20A corrections applied (4-fold discovery cohort roles, baseline wording, N3 invariance qualifier, restricted shifts approximate zero, all three δD CIs cross zero, ROI supervision-budget disclosure, external baseline nuance, no temporal/calibrated predictor, C1 per-ROI cap). Title/template/anonymity/GenAI disclosure preserved.
- **Build:** main **6 pages** (≤6 cap), supplement **9 pages**; clean build from official extracted `ieeeconf.cls`; zero overfull/undefined/package warnings; US Letter; zero Type3/raster; embedded fonts; anonymous metadata; visually inspected all 6+9 pages. Main figure widths reduced to 0.63\textwidth to fit; existing figure assets + pre-existing dirty figure/render edits preserved untouched (hashes recorded).
- **Verification:** `pilot/transfer/icme_r21a/{r21a_verify.py,R21A_INDEPENDENT_VERIFICATION.json,R21A_CLAIM_EVIDENCE_LEDGER.csv,R21A_FINAL_REPORT.md}`; **88/88 PASS, 0 FAIL** (headline recomputation + all added/changed source claims + R20A corrections + clean rebuild + figure preservation + PDF checks).
- **Remaining figure/space needs (R21B):** Fig. 2 still historical+3-seed only (needs 30-seed evidence); NeuroBOLT useful-disagreement figure/panel absent (~0.3–0.4 page needed); Fig. 4 optional annotations; main has **no spare headroom** (pages1–6 filled to y≈718–719/792), supplement pages7–9 partial.
- **Deliverables/closeout:** updated `paper/icme2027/{main.tex,supplement.tex,main_anonymous_icme2027.pdf,supplement_anonymous_icme2027.pdf}`, `pilot/transfer/icme_r21a/*`, `CURRENT_STAGE.md`, `MEMORY.md`; scoped public-safe changes committed/pushed `codex/t0-transfer`; remote HEAD verified equal; pre-existing figure/render edits remain unstaged. **STOP after ICME-R21A.**

---

## Current Stage: ICME-R20C COMPLETE (2026-12-28)
- **Status:** `USEFUL_REAL_DATA_ALLOCATION_DISAGREEMENT_AUDIT_COMPLETE` (**Explicit STOP after ICME-R20C; retrospective outcome-informed; zero new fitting/scoring, GPU, downloads, dev/locked-test access or manuscript changes**)
- **Protocol/freeze:** `R20C_PROTOCOL_V1.md`/config/original script/freeze manifest committed/pushed **before new calculations** at `1bbf771b985e07c537d36b07f1b5476b11a4dbf2`; frozen originals preserved byte-identically. Versioned repairs v2-v5 are recorded in `R20C_IMPLEMENTATION_REPAIR.json` (v5 fixed bootstrap preference denominator; all public outputs regenerated by v5; v1-v4 preserved).
- **Audit:** P6-B1/C/D shared 12 participants/15 training-role scans/4 disjoint folds (9 fit/3 held; pairwise training overlap 6/9), same manifests/split/target scope/training-only flags; common-reference denominator and standardization/readout/gate comparability verified; PCA 108 conditions/36 trajectories/4 all-useful/12 conditions/0 pairs; P6-C 16 duplicate rows/8 trajectories exact 0.0 diff; denominators 556/540, useful 241/228, P6-C two-endpoint (N6 unavailable) and P6-D non-deployable excluded.
- **P6-B1 (8 eligible all-allocation-useful readout pairs / 4 base configs):** focus B1440 A-C pairs all A prefers N9 / C prefers N6; DeltaG(A-C) means +0.010171..+0.016796; 3/4 t-CIs positive (ordered F1 crosses zero), p_sf 0.0015–0.2524, bootstrap disagreement 0.657–0.874, max regret 0.261–0.773%; all LOO/LOFO DeltaG sign reversals 0; N6-vs-N9 interactions bridge positive CIs, ordered F1/F2 cross zero; A-H primary F1/F2 arrays identical (nested sensitivity).
- **P6-C:** 40 matched random/pretrained seed comparisons + 8 seed-averaged macro blocks (two-endpoint only). Macro J range −0.004272..+0.002960; 7/8 negative; only 1/8 CI excludes zero (negative F1 C B720 J=−0.002740 CI [−0.004942,−0.000538]); no consistent pretraining advantage. 24 arm-pair audit: 19 all-useful, 9 strict reversals, **5 useful strict B720 random A-C reversals** (F1_seed11; F2_seed11/47/89/137); 2/5 DeltaG CIs positive, bootstrap disagreement 0.557–0.999, max regret 0.318–0.553%, LOO/LOFO sign reversals 0; N6 unavailable/outcome-selected.
- **ds007216 30 CV-only seeds:** full prefs N3/N6/N9 **0/25/5** (N9 seeds 5014,5016,5019,5024,5027); pairwise N6-vs-N9 winners 25/5; N3-vs-N6 winners 1/29; d69 mean **−0.001549** SD .001839 (25 neg/5 pos); d36 mean **+0.001811** SD .001132 (29 pos/1 neg); margins full .001607 mean, N6-N9 .002002, N3-N6 .001873; conditional bootstrap per fixed seed: d69 CI pos4/neg21/cross5 (median support 0.0), d36 pos22/neg0/cross8 (median support .99935), G39 pos11/neg5/cross14; historical N9 d69 +.000900, d36 +.001286, boot N9 support .9128; 5/30 new seeds conditional N9 support ≥.9128 but only 5/30 select N9; existing 3 N6 separate; cumulative 33 descriptive N6/N9 28/5; nested 0/9 separate.
- **Verification/resources:** `r20c_independent_verify.py` **30/30 PASS, 0 FAIL** (fresh recomputation of all pairs/contrasts/CV/macro/claims); resource upper bound **≤0.0116 core-h /3.0**, max 1 worker, 0 GPU/downloads; failed attempts counted; public-safety scan 0 hits; protected dirty manuscript/figure files preserved.
- **Deliverables:** `pilot/transfer/icme_r20c/{R20C_FINAL_REPORT.md,R20C_PROTOCOL_V1.md,R20C_FROZEN_CONFIG.json,R20C_PROTOCOL_FREEZE_MANIFEST.json,R20C_IMPLEMENTATION_REPAIR.json,R20C_RESULTS.json,R20C_P6B1_PAIR_AUDIT.csv,R20C_P6B1_CONTRASTS.csv,R20C_P6C_ENDPOINT_COMPARISONS.csv,R20C_P6C_MACRO_COMPARISONS.csv,R20C_P6C_PAIR_AUDIT.csv,R20C_P6C_PAIR_CONTRASTS.csv,R20C_P6C_FIVE_USEFUL_REVERSALS.csv,R20C_DS007216_PER_SEED.csv,R20C_DS007216_SUMMARY.json,R20C_ELIGIBILITY_AUDIT.json,R20C_CLAIM_MATRIX.csv,R20C_MANUSCRIPT_TABLES.md,R20C_RESOURCE_LEDGER.json,R20C_INDEPENDENT_VERIFICATION_RECEIPT.json,...}`.
- **GitHub:** public-safe results/records committed/pushed `codex/t0-transfer`; remote HEAD verified equal at closeout; **STOP after ICME-R20C.**

---

## Current Stage: ICME-R20B COMPLETE (2026-12-28)
- **Status:** `EXPANDED_CV_AND_NEUROBOLT_RESCORE_COMPLETE` (**Explicit STOP after ICME-R20B; no manuscript changes, no refitting, zero GPU/downloads/dev/test access**)
- **Protocol:** `R20B_PROTOCOL_V1.md`/config/freeze manifest + frozen scripts committed/pushed **before scoring** at `57fb8e94fd78b38ebeca2975421b241ebca47411`; frozen files preserved byte-identically.
- **Task A:** 30 predeclared F1 Adaptive CV-only seeds `[5001–5030]` on fixed historical ds007216 B360 allocations: prefs **N6 25/30, N9 5/30, N3 0/30**; G mean `+0.000262` (SD `0.001271`, range `[-.002626,+.002514]`), margin mean `+0.001607` (range `.000268–.003462`); participant grand-mean G 95% CI `[-.001067,+.001592]`, `p_t=.675`, per-seed CI crosses zero 23/30; N3 invariance exact `0.0` participant/alpha/df ranges (`3.33e-16` vs historical); historical N9 `+.002185`, existing CV-only 3 N6 kept separate; `0/9` nested unchanged. Penalties mostly 1e5 boundary (~44–46%) and selected alpha 100/1000; df mean ~2.7–2.9, median ~0.78. Additive V2 summary repair fixes v1 pooled-allocation N3 statistic (no rescoring; v1 preserved).
- **Task B:** all P6-B1/C/D existing predictions re-scored (84+40+24+192 shards; 556 condition rows = 432/96/28; 540 unique nonduplicate; no refit; parity vs stored arrays max abs `0.0` for NMSE/r/R²; 4-fold 9 fit/3 held / 12 participants / 15 training-role scans verified). **241/556 (43.3%) conditions pass four-criterion gate; 228/540 unique (42.2%)**; beats zero CI 241, beats train-mean CI 302, r>0 556, R²>0 415. By stratum: P6-B1 primary 64/162, global 1/90, bridge26 46/72, PCA 35/108 (P6-B1 total 146/432); P6-C random 77/80, reused duplicate 13/16; P6-D transductive 4/24, UBM 1/4. By budget: B360 17/144, B720 100/206, B1440 124/206. Random controls match/exceed pretrained; all 5 useful strict reversals are P6-C random B720 A vs C; 34/105 strict reversals, max regret all pairs 2.122%, strict 0.941%.
- **Verification/resources:** `r20b_independent_verify.py` **93/93 PASS, 0 FAIL**; consolidated resource ledger ~**1.25/4.0 CPU core-h**, max 8 workers, 0 GPU/downloads; versioned B implementation repairs v2/v3 preserve v1 and scoring semantics (transductive completeness-check indexing + CSV helper only).
- **Deliverables:** `pilot/transfer/icme_r20b/{R20B_FINAL_REPORT.md,R20B_CV_RESULTS_V2.json,R20B_CV_PER_SEED_METRICS.csv,R20B_CV_PENALTY_DF_PER_SEED.csv,R20B_P6_RESCORE_RESULTS.json,R20B_P6_USEFULNESS_CONDITIONS.csv,R20B_P6_PREFERENCES.csv,R20B_P6_REVERSALS_REGRET.csv,R20B_RESOURCE_LEDGER.json,R20B_INDEPENDENT_VERIFICATION_RECEIPT.json,...}` plus preserved v1 results and repair records.
- **GitHub:** results/records committed/pushed `codex/t0-transfer`; pre-existing unstaged manuscript/figure edits preserved untouched; remote HEAD verified equal at closeout.

---

## Current Stage: ICME-R20A COMPLETE (2026-12-28)
- **Status:** `READ_ONLY_CONCERN_EVIDENCE_AUDIT_COMPLETE` (**Explicit STOP after ICME-R20A; no manuscript edits, no new fitting/downloads/outcome-driven searches**)
- **Scope:** read-only historical audit of current `main.tex`/`supplement.tex` and public-safe artifacts resolving reviewer concerns on real-data usefulness, design sensitivity, mechanism, synthetic robustness, and scientific inconsistencies; all frozen protocols/exclusions preserved.
- **Deliverables:** `pilot/transfer/icme_r20a/{FINAL_R20A_REPORT.md,R20A_CONCERN_MATRIX.csv,R20A_EVIDENCE_AUDIT.json,r20a_read_only_verify.py,R20A_VERIFICATION_RECEIPT.json}`.
- **Verification:** `r20a_read_only_verify.py` **137/137 PASS, 0 FAIL**; zero fitting/downloads/GPU/private-cache access; current manuscript left unmodified.
- **Key findings:** no genuinely comparable useful real-data configuration under four-criterion gate (`0/90` historical + `0/360` seeded ds007216; per-ROI `0/48`; top-k `0/768` CI/useful; external deployable R² negative); NeuroBOLT discovery B720/B1440 positive R²/r (`P6-B1` F1 B1440 R² `+.0300/+.0420`) is discovery-only/non-comparable and lacks baseline-CI gate; `0/9` nested + `0/6` independent-window = `0/15` N9 selections; 20–30 extra F1 Adaptive CV-only seeds feasible at ~`0.55–0.88` CPU core-h (~`4–6.5 min` wall @8 workers; 0 GPU); mechanism/607-618/delta-D verified (`607/618`, all three delta CIs include zero); six P0/P1 corrections proposed (cohort 4-fold/12 participants/15 scans not 12 LOO/10 held-out/aggregate-only; baseline wording; N3 inner-CV qualifier; top-k supervision budget; matched-Pearson/per-ROI counts; δC1 CI + external baseline nuance); ranked minimal experiments documented, none executed.
- **GitHub:** committed/pushed public-safe audit report + records on `codex/t0-transfer`; remote HEAD verified equal to local HEAD at closeout; pre-existing manuscript/figures working-tree changes left unstaged/unmodified.

---

## Current Stage: ICME-R19F COMPLETE (2026-12-27)
- **Status:** `SUBMISSION_CANDIDATE_SELF_CONTAINED_POLISHED` (**Explicit STOP after ICME-R19F; no Overleaf sync**)
- **Scope:** zero-experiment self-containment polish + Fig. 2 micro-fix; 0.0 core-h; title, 135-word abstract, `references.bib` (16 refs), SPS `ieeeconf.cls` V1.1, figs 1/3/4 preserved byte-identical.
- **Edits:** six-representation denominator + two historical comparator sentences + Supplement Table S10; `ds002725` `R²`/`r` quantification and VU Resting anchors; Table 2/Table 3 punchline spotlights; top-k `183/768`/`0/768` counts; Contribution (2) readability + explicit metric-pair mapping; Fig. 2B seed-marker de-occlusion and Fig. 2C `CV-only (3×)` label (only fig2 PDF/SVG/PNG regenerated, 0 raster).
- **Verification:** `pilot/transfer/icme_r19f/{verify_r19f.py,R19F_INDEPENDENT_VERIFICATION.json,FINAL_R19F_REPORT.md}`; **260/260 PASS**; main **6 pages** (16 refs, 0 overfull/Type3/raster, anonymous), supplement **5 pages**; clean `overleaf_icme2027_r19f.zip` build (6+5 pages); all 11 pages rendered/inspected; supplement ZIP updated.
- **GitHub:** committed/pushed `codex/t0-transfer`; remote HEAD verified equal to local HEAD at closeout.

---

## Current Stage: ICME-R19E COMPLETE (2026-12-27)
- **Status:** `SUBMISSION_CANDIDATE_ABSTRACT_VERIFIED_OVERLEAF_SYNCED` (**Explicit STOP after ICME-R19E**)
- **Scope:** abstract replaced verbatim (135 words, <150) and all claims verified; no other manuscript/supplement/bibliography/figures content changed; PDFs/ZIP rebuilt; rendered 6 main + 5 supplement pages; 16 refs; 0 raster/Type3/overfull; anonymous. Zero experiments/installs/conference submission.
- **Verification:** `pilot/transfer/icme_r19e/{verify_r19e.py,R19E_INDEPENDENT_VERIFICATION.json,OVERLEAF_SYNC_RECEIPT.json,FINAL_R19E_REPORT.md}`; **191/191 checks PASS**; `paper/icme2027/{main_anonymous_icme2027.pdf,supplement_anonymous_icme2027.pdf,overleaf_icme2027_r19e.zip,R19E_VERIFICATION_LEDGER.md}`; supplement ZIP updated.
- **Remotes:** GitHub source commit `989f57c38be6fccb9a05579d9cd1956e91b1fc4f` + records commit (final HEAD verified equal to `origin/codex/t0-transfer`); Overleaf pre-sync HEAD `ae764b0c05ba2bb5eed579e6f4eba1991728cdfc` checked with no concurrent edits, verified sources synced via normal fast-forward push to **Overleaf HEAD `ae72e5913c5f04f747ef672a368c82c8ce421507`**; all 7 synced files SHA-256 parity and clean Overleaf-tree compile 6+5 pages; existing extra Overleaf files preserved; no force-push.

---

## Current Stage: ICME-R19D COMPLETE (2026-12-27)
- **Status:** `SUBMISSION_CANDIDATE_EDITORIAL_FINAL` (**Explicit STOP after ICME-R19D; no Overleaf sync**)
- **Scope:** shortened exact title; 145-word accessible abstract; simplified Results with verified original Adaptive N9 advantage over N6 (`0.00090`) and excess error over zero (`0.00493`), secondary bootstrap/partition/boundary statistics moved to Supplement S3/S10; Section 5.3 renamed `Allocation Contrasts Under Temporal Shifts` with individual attenuation/signed cancellation/descriptive comparator attribution separated and SD verified as signed `D_k^(r)`; concrete CBraMod abstention example replacing checklist discussion; main mitigation history removed, limitations preserved; supplement compressed ~250 words (isolated S9 remains due double-column float placement, documented); zero new experiments/fitting/data/GPU/installs; figures byte-identical.
- **Deliverables:** `pilot/transfer/icme_r19d/{verify_r19d.py,R19D_INDEPENDENT_VERIFICATION.json,FINAL_R19D_REPORT.md}`, `paper/icme2027/{main_anonymous_icme2027.pdf,supplement_anonymous_icme2027.pdf,overleaf_icme2027_r19d.zip,supplement_anonymous_icme2027.zip,R19D_VERIFICATION_LEDGER.md}`.
- **Verification:** `201/201` independent checks PASS; main **6 pages** (145-word abstract, 16 refs, 0 raster, 0 overfull, 0 Type 3), supplement **5 pages**, clean ZIP build (6 + 5 pages); all 11 pages rendered and visually checked.

---

## Current Stage: ICME-R19C COMPLETE (2026-12-27)
- **Status:** `SUBMISSION_READY_SCIENTIFIC_REWRITE_CONSISTENCY_CORRECTED` (**Explicit STOP after ICME-R19C; no Overleaf sync**)
- **Scope:** scientific consistency corrections (S9 joint-only boundary provenance, possible vs evaluated CV partitions, R²/CV-loss/1SE/aggregation definitions, Table S3/S9 temporal reference, Pearson attenuation vs signed cancellation with tie-respecting percentiles), abstract/intro/discussion rewrite, verified related work (Bouthillier MLSys 2021, Hewitt & Liang EMNLP-IJCNLP 2019, Gauran et al. arXiv:2408.03138), finding-oriented results, clean PDFs/ZIP. Zero new experiments/fitting/data/GPU/installs; visuals byte-identical.
- **Deliverables:** `pilot/transfer/icme_r19c/{verify_r19c.py,R19C_INDEPENDENT_VERIFICATION.json,FINAL_R19C_REPORT.md}`, `paper/icme2027/{main_anonymous_icme2027.pdf,supplement_anonymous_icme2027.pdf,overleaf_icme2027_r19c.zip,supplement_anonymous_icme2027.zip,R19C_VERIFICATION_LEDGER.md,CITATION_VERIFICATION_LEDGER.md}`.
- **Verification:** `102/102` independent checks PASS; main **6 pages** (145-word abstract, `0` raster, `0` overfull, `0` Type 3, 16 refs), supplement **5 pages**, clean ZIP build (6 + 5 pages); all 11 pages rendered and visually checked; `607/618` shifts, `94.3%` Adaptive persistence, Pearson `0.004668→0.000943→0.000050`, `0/9` design count vs `91.3%`.

---

## Current Stage: ICME-R19B-1 COMPLETE (2026-12-27)
- **Status:** `SUBMISSION_READY_FINAL_POLISHED` (**Explicit STOP after ICME-R19B-1**)
- **Deliverables:** `pilot/transfer/icme_r19b0/R19B1_GATE1_REPLAY.json`, `paper/icme2027/{FINAL_R19B1_REPORT.md,main_anonymous_icme2027.pdf,supplement_anonymous_icme2027.pdf,overleaf_icme2027_r19b1.zip,supplement_anonymous_icme2027.zip}`.
- **Verification:** `6` main pages (150-word abstract, `0` raster images, `0` overfull, `0` Type 3), `5` supp pages (`ZERO_WARNINGS`, Table S9); `607/618` shifts `D_k>D_0`, `0/618` `N9`, winner persistence `583/464/618`.

---

## Current Stage: ICME-R19B-0 COMPLETE (2026-12-27)
- **Status:** `READ_ONLY_AUDIT_COMPLETE_PROPOSAL_READY_FOR_R19B1` (**Explicit STOP after ICME-R19B-0**)
- **Deliverables:** `pilot/transfer/icme_r19b0/{R19B0_EVIDENCE_AUDIT.json,FINAL_R19B0_REPORT.md}`.
- **Key catches:** All 103 individual shifts cached (`NMSE D_k>D_0`: `607/618`, `F1 A=N9`: `0/618`, Pearson `D_k^(r)` `SD=0.00110-0.00131`); exact `N3` CV-only invariance (`0.00e+00`); `Arm A` hits `1e5` in `45.8-54.7%` of allocs (`CV-1SE` `100%`). Minimal `R19B-1` requires `0.0` core-h.

---

## Current Stage: ICME-R19A-R COMPLETE (2026-12-27)
- **Status:** `ALL_VECTOR_VISUALS_VERIFIED_READY_FOR_R19B` (**Explicit STOP after ICME-R19A-R**)
- **Verification:** `pdfimages -list main_anonymous_icme2027.pdf` = **`0` raster images** (Fig. 2C converted from `imshow` to vector `Rectangle`); `fig1_mechanism.pdf` unchanged; `0` overfull hboxes; `0` Type 3 fonts; `6` main pages (**`0.269` full-page equiv. remaining** on p.6); Fig. 4 endpoint definition fixed (`G = NMSE_N3 - NMSE_N9`, `"favors N9 ->"`, grouped headings, `dagger`); Table 2 consistent `91.3%` / `Adap. N_9`.

---

## Current Stage: ICME-R19A COMPLETE (2026-12-27)
- **Status:** `VISUALS_FINALIZED_READY_FOR_R19B_PROSE` (**Explicit STOP after ICME-R19A**)
- **Deliverables:** `paper/icme2027/{render_r19a_figures.py,R19A_VISUAL_REVIEW_SHEET.png,R19A_VERIFICATION_LEDGER.md,FINAL_R19A_REPORT.md,overleaf_icme2027_r19a.zip,main_anonymous_icme2027.pdf,supplement_anonymous_icme2027.pdf}` and `figures/fig{2_stability_vs_design,3_temporal_and_delta_d,4_synthetic_reversals}.{pdf,svg,png}`.
- **Verification:** `fig1_mechanism.pdf` unchanged on page 2 top; `0` Type 3 fonts, `100%` embedded, `0` overfull hboxes, `6` main pages (~0.5p remaining), `4` supp pages (`ZERO_WARNINGS`), `186K` Overleaf ZIP.

---

## Current Stage: ICME-R18Y COMPLETE (2026-12-26)
- **Status:** `SUBMISSION_READY_WITH_DISCLOSED_LIMITATIONS` (**Explicit STOP after ICME-R18Y**)
- **Deliverables:** `paper/icme2027/{main_anonymous_icme2027.pdf,supplement_anonymous_icme2027.pdf,supplement_anonymous_icme2027.zip,overleaf_icme2027_r18y.zip,R18Y_VERIFICATION_LEDGER.md,FINAL_R18Y_REPORT.md}`.
- **Compliance:** Unmodified official SPS `ieeeconf.cls` V1.1 (`77950d4b…`, `doubleanonymous`); **6 main pages** (<=6 incl. refs), **4 supp pages**, **142-word abstract**, `0` Type 3 fonts, `100%` embedded, `946K` supp ZIP, `138K` Overleaf ZIP. All `P1–P7` denominators independently verified; `P8–P11` excluded.

---

## Current Stage: ICME-R18X-V COMPLETE (2026-12-26)
- **Status:** `PASS_WITH_DISCLOSED_C1_BUDGET_CAP` (**Explicit STOP after ICME-R18X-V**)
- **Deliverables:** `pilot/transfer/icme_r18xv/{R18XV_SYNTHETIC_PARITY_LEDGER,R18XV_EXP2_GLOBAL_PARITY,R18XV_REAL_DATA_AUDIT,R18XV_RESOURCE_LEDGER,R18XV_INDEPENDENT_VERIFICATION_RECEIPT}.json`, `{R18XV_SYNTHETIC_METRIC_MATCHED,R18XV_PER_ROI_SYNTHETIC_MATCHED_F1,R18XV_TOPK_FULL_EXPORT,R18XV_PROMOTION_MATRIX}.csv`, `{R18XV_DISCREPANCY_LEDGER,FINAL_R18XV_REPORT}.md`, `{r18xv_exp2_matched,r18xv_exp2_fast,r18xv_topk_full_export}.py`.
- **Verification:** Exp 1 vs `R12I-V` `0.000e+00`; Exp 2 smoke vs `r12h_engine` `4.441e-16`; `roi_only=True` vs `all6` `0.0`; `F1` global parity `2.23e-10..5.81e-10`; real `41/41/82` (`0` `N9`), `0.004668->0.000050`, `topk` `4.441e-16` (`pt=183/768`, `ci95=0/768`). Cumulative CPU **`94.79 / 100.00` core-h**, `0` GPU. `paper/icme2027/main.tex` untouched.

---

## Current Stage: ICME-R18X-R COMPLETE (2026-12-26)
- **Status:** `COMPLETE_WITH_DISCLOSED_R12IV_RESIDUAL_7.945e-04` (**Explicit STOP after ICME-R18X-R**)
- **Deliverables:** repaired `pilot/transfer/icme_r18x/{R18X_PER_ROI_DS007216,R18X_SYNTHETIC_PEARSON_R_CHECK,R18X_PER_ROI_SYNTHETIC}.csv`, `r18x_exp1_p3_full500.py`, `r18x_exp2_p2_full200.py`, `R18X_INDEPENDENT_VERIFICATION_RECEIPT.json`, `R18X_RESOURCE_LEDGER.json`, `FINAL_R18X_REPORT.md`.
- **Verification:** real-data `F1/C1` SVD rel `6.27e-15`/`2.61e-14`, Gram rel `2.55e-13`/`7.87e-12` (`PASS`); `c1_pm_zero_fix` `16/16` `0.973361` (`PASS`); `delta_D_ROI` `2.17e-19` (`PASS`); top-k leakage `0/5760` (`PASS`); safety `0` hits (`PASS`); `r12iv_synthetic_parity` `7.945e-04` (`FAIL_DIFF_7.945e-04`, honestly disclosed; `overall_status: CHECK_REQUIRED`; all `6/6` original NMSE reversals reproduced in sign/preference). `paper/icme2027/main.tex` untouched.
- **Slurm jobs (all exit `0:0`, 0 GPU):** `15531678` (Task 2, `D_PRIMARY=500`, `00:31:52`, `MaxRSS 7.48 GB`), `15531322` (Task 3, `D_REFERENCE=200`, `00:57:10`, `MaxRSS 6.98 GB`).

---

## Current Stage: ICME-R18X COMPLETE (2026-12-25)
- **Status:** `COMPLETE — AWAITING_RESEARCHER_APPROVAL_TO_PROMOTE_TO_PAPER` (**Explicit STOP after ICME-R18X**)
- **Deliverables:** `pilot/transfer/icme_r18x/{R18X_CROSS_COHORT_AND_REP_SUMMARY,R18X_NESTED_METRIC_SENSITIVITY,R18X_NESTED_SHIFT_R_CHECK,R18X_SYNTHETIC_PEARSON_R_CHECK,R18X_PER_ROI_DS007216,R18X_PER_ROI_DS007216_INTERACTION,R18X_PER_ROI_SYNTHETIC,R18X_TOPK_ROI_USEFULNESS}.csv`, `R18X_TOPK_LEAKAGE_AUDIT.json`, `R18X_INDEPENDENT_VERIFICATION_RECEIPT.json`, `R18X_RESOURCE_LEDGER.json`, `FINAL_R18X_REPORT.md`.
- **Verification:** `sklearn` parity `1.38e-14` (`64/64`), `delta_D_ROI` identity `2.17e-19` (`4/4`), top-k leakage `0/5760`, safety scan `0` hits. `paper/icme2027/main.tex` untouched.

---

## Current Stage: ICME-R18 COMPLETE (2026-12-25)
- **Status:** `COMPLETE — READY_FOR_REVIEW_BEFORE_WORKFLOW_FIG1` (**Explicit STOP after ICME-R18**)
- **Deliverables:** `paper/icme2027/render_r18_figures.py`, redesigned `figures/fig{1,2,3}*.{pdf,png}`, `R18_VISUAL_REVIEW_SHEET.png`, `main_anonymous_icme2027.pdf` (5p, 139w abstract), `supplement_anonymous_icme2027.pdf` (3p), `supplement_anonymous_icme2027.zip` (888K), `R18_VERIFICATION_LEDGER.md`, `FINAL_R18_REPORT.md`.
- **Verification:** Unmodified official SPS `ieeeconf.cls` V1.1 (`77950d4b...`); 0 warnings/errors/overfull; 0 Type 3 fonts; 0 unembedded fonts; 0 hygiene hits.

---

## Current Stage: ICME-R17E COMPLETE (2026-12-25)
- **Status:** `COMPLETE — SUBMISSION_READY_WITH_DISCLOSED_LIMITATIONS` (**Explicit STOP after ICME-R17E**)
- **Deliverables:** `paper/icme2027/main_anonymous_icme2027.pdf` (5p, 139-word abstract), `paper/icme2027/supplement_anonymous_icme2027.pdf` (3p), `paper/icme2027/supplement_anonymous_icme2027.zip` (719K), `PEER_REVIEW_R17E.md`, `R17E_VERIFICATION_LEDGER.md`, `FINAL_R17E_REPORT.md`.
- **Verification:** Unmodified official SPS `ieeeconf.cls` V1.1 (`77950d4b...`); 0 warnings/errors/overfull; 0 Type 3 fonts; 0 unembedded fonts; 0 literal `**`; `Table S4` cross-ref verified.

---

# ICME-R17D COMPLETE — Literature Repair (13 Verified Refs), Scientific Precision & SPS Layout Refinement (STOP after ICME-R17D)

**Completion record (2026-12-25):** executed `ICME-R17D` on `codex/t0-transfer` (PR #3; parent `e56aee0`).
- **Literature repaired (`R17D_LITERATURE_AUDIT.md`):** 8 → **13 primary-source-verified entries** (10 peer-reviewed + 3 arXiv preprints; Bomatter & Gouk fixed to **NeurIPS 2025**; added **UnEBOLT**, **NeuroSync-Bench**, **NEST**, **DiFuMo**, **EEG scaling laws**; NeuroBOLT ROI-specific 7-region scope corrected).
- **Scientific precision & layout (`R17D_SCIENTIFIC_CORRECTIONS.md`, `R17D_LAYOUT_VERIFICATION.md`):** strict reversal `G_a G_b < 0` & `N_a* != N_b*`; realistic AI-use disclosure; redundant Table 2 strings removed (cross-ref Fig. 1C); `31/36` & `23/36` moved to supplement; RQ1 leads with `91.3%` bootstrap vs `0/3` CV-only / `0/3` alloc-only / `0/3` joint; figures placed near Results.
- **Official SPS build:** `paper/icme2027/main_anonymous_icme2027.pdf` (**5 pages**, US Letter, **139-word abstract**, line numbers, `Author: Author names withheld for review`, **0 warnings, 0 Type 3 fonts**).
- **Fresh peer review (`PEER_REVIEW_R17D.md`):** **Weak Accept / Accept (Submission-Ready).**
- **STOP after ICME-R17D.** No R17E execution or experimental expansion.

---

# ICME-R17C COMPLETE — Official SPS `ieeeconf.cls` V1.1 Migration & All R17B Revisions (STOP after ICME-R17C)

**Completion record (2026-12-25):** executed `ICME-R17C` on `codex/t0-transfer` (PR #3; parent `f1eaa59`).
- **Official SPS template:** migrated cleanly to unmodified `\documentclass[10pt,doubleanonymous]{ieeeconf}` (`ieeeconf.cls` V1.1 `77950d4b…` from tracked ZIP `76058c01…`). **ZERO warnings, ZERO Type 3 fonts, 5 pages, US Letter, 139-word abstract, automatic line numbers, `Author: Author names withheld for review`.**
- **All R17B P0/P1/P2 items resolved (`R17C_REVISION_LEDGER.md`):** `V_{u,r}` cohort scope (`9` vs `6`), explicit decision-metric distinctions, exact two-sided min `p_sf` (`2/8192`, `2/4096`, `2/32`), expanded synthetic benchmark (`120→9/20/27→6/11/16`, max regret `5.75%`), Table 2 explicit per-seed prefs (`s42: N6/N3/N3; 1024: N3/N3/N3; 3407: N3/N3/N6`), Table 3 unadjusted diagnostic note, circular-shift confound caveat, `CV-1SE` saturation, protected BibTeX acronyms.
- **Fresh peer review (`PEER_REVIEW_R17C.md`):** **Weak Accept / Ready for Author Final Check.**
- **STOP after ICME-R17C.** No R17D, new experiments, or conference submission.

---

# ICME-R17B COMPLETE — Independent Adversarial Scientific Review & Official SPS Template Verified (STOP after ICME-R17B)

**Completion record (2026-12-25):** executed review-only `ICME-R17B` on `codex/t0-transfer` (PR #3; FF to `04d2932e763f316b631d29b94c509c77849a5220`, external immutable `codex/t0-transfer-r11b@47f8bbe467dbe1e321363976159354eef9cc1f6d`).
- **Official SPS template archive verified:** `paper/icme2027/template/IEEE_Signal_Processing_Society_Conference___Workshop_Template.zip` (`SHA-256: 76058c01…`); unpacked `ieeeconf.cls` V1.1 verified in `paper/icme2027/template_unpacked/` (`77950d4b…`). Previous template blocker is now **RESOLVED** for R17C.
- **Deliverables (`paper/icme2027/review_r17b/`):** 4 adversarial reviews (`R1: Weak Reject/Borderline`, `R2: Borderline Accept`, `R3: Weak Accept`, `AC: Borderline / R&R ready`), `CLAIM_DISCREPANCY_LEDGER.md` (10/10 audited), `NOVELTY_AND_CITATION_AUDIT.md`, `PRIORITIZED_REVISION_PLAN.md` (P0: `V_{u,r}` 9-vs-6 scope + SPS migration; P1: Table 2 per-seed prefs + synthetic benchmark paragraph + `0/30`/`0/120` denom + unadjusted Table 3 note; P2: BibTeX casing & definitions).
- **Zero manuscript or experimental modifications.** **STOP after ICME-R17B.**

---

# ICME-R17A-R COMPLETE — Statistical Audit, External Evidence & SPS Template Access Blocker Documented (STOP after ICME-R17A-R)

**Completion record (2026-12-25):** executed `ICME-R17A-R` on `codex/t0-transfer` (PR #3; parent `20d52af`, external immutable `codex/t0-transfer-r11b@47f8bbe467dbe1e321363976159354eef9cc1f6d`).
- **Official SPS `ieeeconf.cls` blocker (`R17AR_TEMPLATE_COMPLIANCE.md`):** `https://bit.ly/SPSpapertemplate` → Overleaf `xdqvgfmfghwj` requires interactive browser `.zip` download (`/download` HTTP 404). **NOT** claimed as SPS compliant; `IEEEtran.cls` marked strictly as interim build harness. Updated `icme-scientific-writing` skill to prevent future silent substitution.
- **Statistical audit (`R17AR_STATISTICAL_REPORTING_AUDIT.md`):** fixed `p_t` vs `p_sf` mismatch; both paired-$t$ and exact sign-flip $p$-values reported everywhere.
- **External evidence:** added quantitative `ds003768 B270` primary (`D=+0.001711`, CI `[+0.000298,+0.003124]`, `p_t=0.02196`, `p_sf=0.01465`, `9/12` pos, no reversal), `B180` sensitivity (`D=-0.000607`), and all 5 frozen controls (`Table 3`).
- **Build:** **5 pages**, US Letter, **139-word abstract**, **0 `\resizebox`**, **0 Type 3 fonts**, **0 warnings**. Fresh peer review in `PEER_REVIEW_R17AR.md`.
- **STOP after ICME-R17A-R.**

---

# ICME-R17A COMPLETE — Writing Skills, Evidence-Grounded Manuscript & First Anonymous Draft (STOP after ICME-R17A)

**Completion record (2026-12-25):** executed `ICME-R17A` on `codex/t0-transfer` (PR #3; parent `976aa00`, external immutable `codex/t0-transfer-r11b@47f8bbe467dbe1e321363976159354eef9cc1f6d`).
- **Skills installed (Markdown-only, MIT, SHA-256 recorded in `paper/icme2027/SKILL_PROVENANCE.json`):** `ml-paper-writing`, `scientific-writing`, `peer-review`, plus custom `icme-scientific-writing`.
- **Manuscript built:** `paper/icme2027/main_anonymous_icme2027.pdf` (**5 pages**, US Letter, 10-pt main text, `Anonymous ICME Submission`, **0 warnings, 0 overfull hboxes, 0 undefined refs, 0 Type 3 fonts**, abstract 158 words). Official `IEEEtran.cls`/`IEEEtran.bst` from CTAN.
- **Refined figures (Gate 4):** `fig1_stability_vs_design`, `fig2_temporal_and_delta_d`, `fig3_synthetic_reversals` (vector PDFs, CID TrueType embedded, zero Type 3, `CV-1SE` label bug fixed, percentage regret, categorical preferred-allocation matrix).
- **Peer review pass (Gate 6):** `paper/icme2027/PEER_REVIEW_R17A.md` (4 major, 3 minor notes; zero methodology changes).
- **STOP after ICME-R17A.** No R17B, new experiments, external upload, or submission.

---

# ICME-R16D COMPLETE — Final Evidence Verification, Claim Correction & Publication Consolidation (`MANUSCRIPT_READY_WITH_EXCLUSIONS`; STOP after ICME-R16D)

**Completion record (2026-12-25):** executed `ICME-R16D` on `codex/t0-transfer` (PR #3; parent `1d173e9`, external immutable `codex/t0-transfer-r11b@47f8bbe467dbe1e321363976159354eef9cc1f6d`).
- **Exhaustive verification (`R16D_INDEPENDENT_VERIFICATION_RECEIPT.json`):** standalone `StandardScaler` + `scipy.linalg.svd` reference (`0` production helper imports): **`21,600/21,600` `F1/C1` penalty entries (`0` mismatches)**, **`4,680/4,680` participant-level NMSE cells across all 24 checkpoints (`max_abs_diff = 0.00e+00`)**, `1,080/1,080` reconstructed allocations, exact `delta_D = delta_F1 - delta_C1` identity (`<= 1e-13`).
- **Claim erratum & exact counts (`R16D_CLAIM_ERRATUM.md`):** `D` increases `6/6`; signed `DeltaG_F1` increases `4/6` (not `6/6`); `|DeltaG_F1|` increases `4/6`; `DeltaG_C1` decreases `6/6`; original expected-loss preferred labels persist `6/6`. Joint 3-seed average: `delta_D = +0.001402`, `delta_F1 = +0.000154`, `delta_C1 = -0.001248` (descriptive signed `C1` share `89.0%`). Seeded usefulness: **`0/360`** beats zero, **`0/360`** complete (historical: `1/90`, `0/90`).
- **Publication assets (`pilot/transfer/icme_r16d/`):** 3 IEEE double-column vector PDFs (`515.52 x 169.2 pts`, CID TrueType embedded, zero Type 3, zero internal stage codes) + 300-DPI PNGs + `R16D_VISUAL_REVIEW_SHEET.png` + booktabs LaTeX tables (`TABLE1`, `TABLE2`, `TABLE_COMBINED_COMPACT`) + `R16D_FIGURES_LATEX.tex` + `R16D_CLAIM_TO_EVIDENCE_LEDGER.json`.
- **STOP after ICME-R16D.** No manuscript drafting or additional scientific experiments.

---

# ICME-R16C-R COMPLETE — Historical Allocation-Protocol Fidelity Repair & Temporal-Null Generalization (STOP after ICME-R16C-R)

**Completion record (2026-12-25):** executed `ICME-R16C-AUDIT` (`a825302`), `ICME-R16C` (`8cda491`), `ICME-R16C-S` (`dae97e7`), and `ICME-R16C-R` on `codex/t0-transfer` (PR #3; immutable external ref `codex/t0-transfer-r11b@47f8bbe467dbe1e321363976159354eef9cc1f6d`). All historical R9B–R16C-S artifacts preserved unchanged.
- **R16C-AUDIT (Gate A: `AUDIT_PASS_WITH_NONMATERIAL_ERRATA`):** 25/25 unit tests; 360/360 allocs valid (AG(2,3) balance = 1, 23/23 contiguous 120-frame supports); 69,120/69,120 `var_in` finite/positive; 3,600/3,600 primary F1/C1 alpha entries exact (0.0); 210/210 standalone `sklearn` PASS (`<= 8.88e-16`); hardened `issubset` and `var_in` guards added in `r16c_hardened.py`.
- **R16C (Gate B: `PASS`):** exact FFT circular-shift identities (`<= 5.77e-15`), historical arithmetic `31/36`, `23/36`, `6/6`. On original `20261222`, `D` increases under temporal destruction (`+0.008403` → `+0.009971` full circular → `+0.010049` restricted `k=9..111`).
- **R16C-S (preserved as independent-window sensitivity):** joint bootstrap `P(A=N9 & C=N3)=0.7169`, `P(A!=C)=0.9235`, `P(A=N9 & C=N3 & CV_1SE=N6)=0.3205`. `cv_only`: `A-C=+0.002332` (`N6/N3` 3/3), `D=+0.006175`. `alloc_only`/`joint` independent-window (`corr=0.01–0.06`, `nested=0.24–0.28`): `A-C=-0.000718`/`-0.000884`, `D=+0.001683`/`+0.001484` (n.s.).
- **R16C-R (faithful R9B nested replay, `hist_repro=360/360`, `corr=+0.9998`, `nested=1.0000`):** standalone verifier **PASS** (`1,080/1,080` allocs, `24/24` sklearn, `sum_err=0.00e+00`, `fft_err=5.55e-16`). `alloc_only_historical`: `A-C=-0.001240` (`p_t=0.0048`), `D=+0.000168` (`p_t=0.881`, n.s.). `joint_historical`: `A-C=+0.000124` (`p_t=0.561`, n.s.), `D=+0.001537` (`p_t=0.162`, n.s.). Prefs: `N6/N3/N3`, `N3/N3/N3`, `N3/N3/N6` (`N9` never preferred). **Temporal-null generalization:** preferred labels 100% unchanged (6/6) and `D` **increases on 6/6** corrected seed × condition runs under full circular and restricted `k=9..111` shifts while Pearson `r` collapses to `~0.000`.
- **STOP after ICME-R16C-R.** No additional experiments, R16D, or manuscript drafting.

---

# ICME-R16B COMPLETE — Publication Figures, Booktabs Tables & Source-Label Corrections (STOP after R16B)

**Completion record (2026-12-24):** executed ICME-R16B on `codex/t0-transfer` (PR #3) from `6e4f2f9910a4063c2dc3766b111adcb6c79ba087` (read-only external `codex/t0-transfer-r11b@47f8bbe467dbe1e321363976159354eef9cc1f6d`). All historical R10–R16A artifacts preserved byte-identically. **Deliverables (`pilot/transfer/icme_r16b/`):** `R16B_PUBLICATION_CONTRACT.json`, `R16B_SOURCE_LABEL_ERRATUM.md`, `R16B_DS003768_B270_D_GAMMA.csv`, corrected `TABLE1`/`TABLE2` CSVs + booktabs LaTeX (`TABLE1_COHORT_DESIGN.tex`, `TABLE2_CROSS_DATASET_FINDINGS.tex`, `TABLE_COMBINED_COMPACT.tex`), 3 IEEE double-column vector PDFs (embedded CID TrueType, zero Type 3) + 300-DPI PNGs (`FIG1`, `FIG2`, `FIG3`), `R16B_VISUAL_REVIEW_SHEET.png`, `R16B_FIGURES_LATEX.tex`, `R16B_SOURCE_TO_RENDER_RECEIPT.json` (**PASS `6/6`, `max_err <= 4.15e-16`**), `R16B_RESOURCE_LEDGER.json`, `FINAL_R16B_REPORT.md`. Resources: CPU `0.01/3.0` core-h, workers `1/4`, RAM `~0.4/8 GB`, GPU `0`, storage `~2.5/300 MB`, downloads `0`. **STOP after ICME-R16B.**

---

# ICME-R16A COMPLETE — Reproducibility Closeout & Manuscript Evidence Freeze (`MANUSCRIPT_EVIDENCE_READY_WITH_EXCLUSIONS`; STOP after R16A)

**Completion record (2026-12-24):** executed ICME-R16A on `codex/t0-transfer` (PR #3) from `ded5743c3a5ca839b1875820fc289f2ab81c4203` (read-only external `codex/t0-transfer-r11b@47f8bbe467dbe1e321363976159354eef9cc1f6d`). All historical R10–R15B-V artifacts preserved byte-identically. **Deliverables (`pilot/transfer/icme_r16a/`):** `R16A_VERIFICATION_CONTRACT.json`, `R16A_REPLAY_RECEIPT.json` (**PASS `9/9`, `693/693` rows, `0` mismatches, `max_abs <= 6.11e-16` vs R15B/B-V, `5.56e-12` vs R10**), `R16A_SHRINKAGE_DF_SUMMARY.json` (`25,200` entries, indep linalg `df` **PASS `54/54`, `max_rel=9.13e-16`**, intercept eq `2.22e-16`, cancel `60/60` `0.00e+00`, **`CV_1SE` `alpha_norm=1e5` in `100.0%` of all 14 reps × 3 labels, `max_df=0.011394`**), `R16A_CLAIM_TO_EVIDENCE_LEDGER.{json,md}` (`245`-row audit: `209` unique, `36` exact dups, `54` conceptual overlaps, `0` blanks), tidy CSVs (`FIG1`, `FIG2`, `FIG2B`, `FIG3`, `TABLE1`, `TABLE2`), `R16A_FIGURE_SPEC_AND_EXCLUSIONS.md`, `R16A_RESOURCE_LEDGER.json`, `R16A_FINAL_RECEIPT.json`, `FINAL_R16A_REPORT.md`. Resources: CPU `0.13/15.0` core-h, workers `1/4`, RAM `~0.5/8 GB`, GPU `0`, storage `0/2 GB`, downloads `0`. **STOP after ICME-R16A.**

---

# ICME-R15B-V COMPLETE — Inventory Repair, Independent alpha_records Verification, and CV_1SE Intercept Attribution (STOP after R15B-V)

**Completion record (2026-12-24):** executed ICME-R15B-V on `codex/t0-transfer` (PR #3) from `e44a977b812bcbe5e28fb662bc54e115561ede61`. All historical R10–R15B files preserved byte-identically; additive erratum (`pilot/transfer/icme_r15b_v/R15BV_ERRATUM.md`). **Repaired inventory:** 245 rows, 0 blanks, all 4 datasets nonempty (`ds007216=234, ds003768=4, ds002725=4, NeuroBOLT=3`). **Independent `sklearn` verify vs actual saved `alpha_records`:** **PASS 12/12**, `max_rel_diff=6.28e-16`. **Key discovery:** **`CV_1SE` selects `alpha_norm=1e5` in `100.0%` of allocations across ALL 6 representations** (`F1 CV_1SE G=-0.001718` vs `G_alloc_trainmean=-0.001719`, `G_excess=+0.000001, p=0.481`, `pref=N6/N9`), explaining its `N6` preference across every representation. Resources: CPU ~0.03/15 core-h, workers 1/4, RAM <2/8 GB, GPU 0, storage 0/2 GB, downloads 0 B. **STOP after ICME-R15B-V.**

---

# ICME-R15B COMPLETE — Real-Data ds007216 Allocation Decision Audit, Readout Robustness, and Participant-Offset Sensitivity (STOP after R15B)

**Completion record (2026-12-24):** executed ICME-R15B on `codex/t0-transfer` (PR #3) from `3b34b5b77b5bc3933f569467364637ef2ce94763` using authorized cached `ds007216` B360 features/targets (14 reps × 360 allocs × 5 arms in exact float64) and read-only `codex/t0-transfer-r11b@47f8bbe`. All historical R10–R15A artifacts preserved byte-identically; additive erratum (`pilot/transfer/icme_r15b/R15B_R15A_ERRATUM.md`) reconstructs 147 inventory rows and corrects zero-regret scope (`ds003768`/`ds002725` only; `ds007216 A/C`: `C1 N3/N6, C2 N3/N6, F1 N9/N3, F2 N3/N3, R1 N6/N6, R2 N6/N6`). **Key results (`FINAL_R15B_REPORT.md`):** (1) Usefulness: **`0/90`** across all 3 modes (`orig`, `P_offset`, `P_c`); (2) `F1 A vs C_rho0.01` (`+0.00433`, `p=5.80e-5`, `N9/N3`) and `F1 A vs CV_1SE` (`+0.00390`, `p=1.22e-5`, `N9/N6`) persist under `P_offset` (`+0.00300`/`+0.00233`), while `C1`/`C2` converge to `N3`; (3) Metric sensitivity (`orig`, 30 cells): all 3 agree `6/30`, `NMSE vs r` disagree `20/30`, `NMSE vs R2` disagree `4/30`; (4) Standalone `sklearn` verify **PASS 12/12** (`nmse_diff=0.00e+00`, `max g0_rel=8.51e-17`). Resources: CPU ~0.50/40 core-h, workers 1/6, RAM <2/16 GB, GPU 0, storage <0.01/4 GB, downloads 0 B. **STOP after ICME-R15B.**

---

# ICME-R15A COMPLETE — Publication Evidence Consolidation, Claim Verification, and Six-Page Feasibility (STOP after R15A)

**Completion record (2026-12-24):** executed ICME-R15A on `codex/t0-transfer` (PR #3) from `7210eac12dd880afbc5846a43cc972481a172a84` with read-only immutable git objects from `codex/t0-transfer-r11b@47f8bbe467dbe1e321363976159354eef9cc1f6d`. No external worktree entry, no merge, no private caches, no new experiments. **Deliverables (`pilot/transfer/icme_r15a/`):** `FOUR_DATASET_EVIDENCE_MATRIX.csv`, `CLAIM_EVIDENCE_MATRIX.md`, `REAL_DATA_USEFULNESS_INVENTORY.csv`, `HEADLINE_RESULTS.csv`, `FIGURE_TABLE_PLAN.md`, `REVIEWER_RISK_REGISTER.md`, `r15a_verify.py`, `R15A_VERIFICATION_RECEIPT.json` (**PASS 11/11**), `FINAL_R15A_REPORT.md`. **Key findings:** (1) `68` = `12+23+22+11` active-design participants (`78` total project cohort, never pooled); (2) **0** real-data configurations support demonstrably useful deployable prediction; (3) feasible as a 6-page IEEE ICME 2027 methodological warning paper (3 tables + 3 figures + 3.15 pp text = 6.00 pp); (4) new experiment essential only if claiming real-world optimal allocation (`R1`). Resources: CPU <0.02/5 core-h, workers 1/2, RAM <0.5/4 GB, GPU 0, storage <0.01/1 GB, downloads 0 B. **STOP after ICME-R15A.**

---

# ICME-R12I-V COMPLETE — Independent Verification, Stringent Usefulness, and Practical Decision Qualification (STOP after R12I-V)

**Completion record (2026-12-24):** executed ICME-R12I-V on `codex/t0-transfer` (PR #3) from verified HEAD `284223fb2e91c9557a8640db3e4e178ff00916fe`. All historical artifacts preserved unmodified. Additive erratum (`pilot/transfer/icme_r12i_v/R12I_V_VERIFICATION_ERRATUM.md`) closes cross-rep shift cancellation gap. **Standalone `sklearn` verify:** **PASS 16/16** (`cross_arm` 4 groups `0.00e+00`, `cross_rep` 5 matched C1/F1 pairs `0.00e+00`, `gamma=0` `3.33e-15`, `gamma=1` `0.00e+00`, `pred_prod_diff` `3.55e-15`, `f32_nmse_diff` `5.56e-08`). **Independent 120-cell replay:** `mismatches=0, max_diff=0.00e+00, shared_boot_flips=0`. **Stringent usefulness (exact match):** `orig 9/6/6`, `P_offset 20/11/11`, `P_c 27/16/17`. Original 6 stringent reversals (3 distinct settings): 2 `feature_offset_dependent`, 4 `temporal_persistence`; `F1 common_balanced strong C_rho0.01` fails `r2_pass` at `N9` (`-0.00095 [-0.00118, -0.00073]`). `D_int` `8+/2-`, `feat_offset_sq` `6+/4-`. Resources: CPU ~0.04/20 core-h, workers 1/4, RAM <2/16 GB, GPU 0, storage 0/2 GB, downloads 0 B. **STOP after ICME-R12I-V.**

---

# ICME-R12I COMPLETE — Feature-Offset Intervention Fidelity Correction and Allocation-Specific Consequences (STOP after R12I)

**Completion record (2026-12-24):** explicit researcher authorization executed ICME-R12I Tasks 0–4 on `codex/t0-transfer` (PR #3) from verified HEAD `54dacd8d6acb7d308dfb12ebdca4a4ccb2a6be51` (0B + Task 0 correction commit `2c295f7d053ef45922c193e4fca9425987c618ae`). Existing 0B audit outputs (`pilot/transfer/icme_r12i_audit/`) and all R10–R12H-R artifacts preserved unmodified; additive erratum distinguishes 0B prediction centering (`Pc = P - P1`) from the approved intercept-preserving feature-offset intervention (`P_offset = P - P1 + Ybar_train`, allocation-specific training-target mean). **Standalone `sklearn` verification (`R12I_STANDALONE_VERIFICATION_RECEIPT.json`):** **PASS 15/15** (`gamma=0` vs `P_offset` max diff `3.55e-15`, `gamma=1` vs `P` `0.00e+00`, shift identity diff `3.16e-16`, cross-arm/cross-rep shift cancellation `0.00e+00`, mean-energy/alignment sub-closures `6.94e-18`/`2.71e-19`). **Key results (`pilot/transfer/icme_r12i/FINAL_R12I_REPORT.md`):** (1) Usefulness (`D=500` test): `orig` pooled 21 (`both_ep=15, all3=15`), `P_offset` pooled 29 (`both_ep=27, all3=27`), `P_c` pooled 32 (`both_ep=31, all3=31`); all 14 newly useful `P_c` pairs transitioned exclusively via `r2_pass: 0->1`. (2) Across 120 reference pair cells (`D=200`): expected endpoint reversals `orig=46`, `P_offset=24`, `P_c=38`; 3-label disagreements `orig=51`, `P_offset=28`, `P_c=43`; useful expected reversals (pooled) `orig=11`, `P_offset=13`, `P_c=18`. (3) Original 11 useful reversals: **2/11 `feature_offset_dependent`** (`F1 | F1_planted strong` `A vs C_rho0.01`, `A vs fixed_norm100` — both endpoint reversal and 3-label disagreement disappear under `P_offset`, finite rate `1.000->0.076`), **9/11 `survives_offset_and_prediction_centering`** (including both `F1 | common_balanced strong` cells). (4) Cumulative resources including 0B: CPU **0.997/60 core-h**, max workers 2/8, RAM ~2/48 GB, GPU 0, private storage ~0.12/8 GB, downloads 0 B. **STOP after ICME-R12I.**

---

# ICME-R12H-R COMPLETE — Repair of Frozen R12H Indexing Defect and Completion of Readout-Dependent Allocation Investigation (STOP after R12H-R)

**Completion record (2026-12-24):** explicit researcher authorization executed ICME-R12H-R repair and completion of the existing frozen R12H investigation; starting verified HEAD `67df88057db83ab56236402409a565d902c0b23f` on `codex/t0-transfer` (PR #3). Original R12H protocol/config/core hashes preserved; confirmed correlated-sensitivity indexing defect reproduced by sentinel tensors/direct evaluation (`R12H_R_DEFECT_AUDIT.json` **PASS 15/15**, `R12H_R_CONDITION_MAPPING_AUDIT.csv` 116 grid-rep-condition rows/18 affected), original 245 C1 task files and all frozen/original outputs untouched/quarantined, repair v1 manifest `R12H_R_REPAIR_MANIFEST.json` and parity-verified v2 performance-only executor `R12H_R_REPAIR_V2_MANIFEST.json`/`R12H_R_V2_PARITY_TEST.json` (**PASS**, full heavy task max metric diff `2.98e-8`, alpha diff `0`) frozen before full completion; 1,440 repaired tasks complete with 0 errors and closure ≤6.7e-16. All frozen R12H teachers/grids/seeds/thresholds/classification rules unchanged; Tasks 1–4 completed and additive interpretation audit delivered under `pilot/transfer/icme_r12h/`: `FINAL_R12H_REPORT.md`, `R12H_SCIENTIFIC_DECISION.json`, `R12H_ANALYSIS_SUMMARY.json`, `R12H_TECHNICAL_NOTES.md`, aggregate CSVs (`R12H_METRICS_SUMMARY.csv`, `R12H_USEFULNESS.csv`, `R12H_ALLOCATION_GAINS.csv`, `R12H_EXPECTED_RISK_LABELS.csv`, `R12H_READOUT_CONTRASTS.csv`, `R12H_REVERSALS_PREFS.csv`, `R12H_REPRESENTATION_INTERACTIONS.csv`, `R12H_R_INTERACTION_AUDIT.csv/.json`), repair protocol/audit/manifests/parity, 3 figures, `R12H_RESOURCE_LEDGER.md/.json`, scripts, `R12H_INDEPENDENT_VERIFICATION_RECEIPT.json` (**PASS 47/47, 0 failures**). **Key results:** frozen classification **`REVERSALS_PERSIST_UNDER_USEFUL_PREDICTION`** / final decision `R12H_REVERSALS_PERSIST_UNDER_USEFUL_PREDICTION`; 21/100 primary condition×rep×arm cells demonstrably useful (A/H/C/fixed 5 each, CV_1SE 1; strong 18, moderate 3; null/weak 0); 46 expected-risk reversals on independent reference draws (11 jointly useful, 35 non-useful/weak), with primary pair A vs C 12 expected reversals and mean finite sign reversal rate 0.4898; all 11 useful reversals include F1 common_balanced strong A vs C (finite rate 0.996)/A vs fixed_norm100 (0.930) plus planted C1/F1 cells, satisfying frozen persistence rule. Additive interpretation audit separately reconstructs `D_interaction=(G_F1,A−G_C1,A)−(G_F1,C−G_C1,C)` (distinct from frozen `D_{a,b}`): primary mean `−0.002887` (energy `−0.005361`, alignment `+0.002474`, 10/10 condition CIs exclude 0, 1/10 joint-useful); reference mean `−0.002922` (10/10 CIs exclude 0). All prior R12/R12F/R12G findings/frozen artifacts preserved unchanged. Resources: conservative CPU **14.999 core-h** (≤150; includes prior attempts), max 8 workers, single-worker max RSS 1.383 GB (<48; 8-worker sum ~11 GB), incremental private storage **3.288 GB** (<12), GPU 0, downloads/new data/checkpoints 0. **STOP after ICME-R12H-R**; no R13/R14 execution, manuscript drafting, new mitigation search, NeuroBOLT/R11G/dataset-branch access or new participant data.

---

# ICME-R12G COMPLETE — Final Statistical Calibration and Covariance-Aware Diagnostic Qualification (STOP after R12G)

**Completion record (2026-12-23):** explicit researcher authorization executed R12G Tasks 1–4; starting verified HEAD `9f5045be1da3481dc4f3bee420976c4720f21239` on `codex/t0-transfer` (PR #3); pre-outcome freeze commit `e8d3629` (`R12G_PROTOCOL.md`, `R12G_FROZEN_CONFIG.json`, `R12G_PROTOCOL_FREEZE_MANIFEST.json`, 21 frozen code/doc files, 7 dependency hashes). All prior R12/R12F classifications/findings/frozen artifacts/exposures preserved: failed NEC `NOT_SUPPORTED`, failed i.i.d. proxy `RETRO_DIAGNOSTIC_NOT_SUPPORTED`, `SURROGATE_NULL_MISCALIBRATED`, `SHARED_MANIFEST_SENSITIVE`, exploratory Arm A-only retrospective exceedance preserved unchanged. Public-safe deliverables under `pilot/transfer/icme_r12g/`: `R12G_TASK1_STATISTICAL_AUDIT.md`, `R12G_TASK1_AUDIT.json`, 19-source literature matrix, `R12G_TASK1_ESTIMAND_DECOMPOSITION.csv`, `R12G_DERIVATION_VERIFICATION.json` (**PASS 39/39**), `R12G_TASK3_STRUCTURAL_CHECKS.json` (**PASS 48/48**), `R12G_PRECISION_RUNTIME_PROJECTION.json`, Task2 summaries/CSVs (`R12G_T2A_SUMMARY.json`, `R12G_T2A_FIXED_ARM_METRICS.csv`, `R12G_T2A_STRICT_CV_METRICS.csv`, `R12G_T2B_SUMMARY.json`, `R12G_T2B_SURROGATE_METRICS.csv`, `R12G_T2C_SUMMARY.json`, `R12G_T2C_KNOWN_METRICS.csv`), Task3 summary/CSV (`R12G_T3_SUMMARY.json`, `R12G_T3_METRICS.csv`), `R12G_DIAGNOSTIC_CONTRACT_V1.md/.json` (`R12G-DIAGNOSTIC-CONTRACT-V1`), `r12g_reference_diagnostic.py`, `R12G_DETERMINISTIC_FIXTURES.json`, `R12G_REFERENCE_TESTS.json` (**PASS 6/6**), `R12G_SCIENTIFIC_DECISION.json`, `FINAL_R12G_REPORT.md`, 5 figures, `R12G_TECHNICAL_NOTES.md`, `R12G_RESOURCE_LEDGER.md/.json`, scripts, `R12G_INDEPENDENT_VERIFICATION_RECEIPT.json` (**PASS 57/57, 0 failures**). **Key results:** Task1 audit independently reconstructed R12F variance ratios (energy 0.0716, alignment 0.8983, total 0.2028; pooled-mixture 0.7993/0.8984/0.8238; conditional/residual 0.6696/0.8960/0.8299), showing both estimand/criterion mismatch (E_X[Var|X] vs Var(I) including 91.1% energy / 75.5% total between-stratum mean variance) and residual surrogate variance under-dispersion; R12F decision preserved. Task2-A 600 reps/DGP: fixed-arm oracle fixed-V Gaussian moments **valid**, but train-estimated AR1/tapered covariance and strict train-only CV **not valid in-domain** across the full synthetic suite (heterogeneity/MA2/shift failures), i.i.d. baseline invalid; unlabeled-eval-geometry conditional validity only for oracle fixed-V fixed arms. Task2-B nested 150 designs×H=4×S=99: phase surrogate passes all frozen criteria for fixed arms across all 5 DGPs and both V modes but fails adaptive Arm A matched variance ratio (14 failure cells across fixed/random V); parametric fails 41/90 cells incl fixed arms under heterogeneity/shift; both `SURROGATE_NOT_QUALIFIED`, adaptive surrogate not valid; random denominators valid only for phase fixed arms, not adaptive. Task2-C known-signal: no-benefit control and direction accuracy pass, but moderate SNR=1.0 power fails frozen ≥0.80 gate (parametric fixed_df0.01 positive ~0.72; phase lower), so `KNOWN_SIGNAL_DISCRIMINATION_NOT_VALID` (no threshold change). Task3 synthetic transfer: B270 fixed arms pass but adaptive Arm A variance ratio .48–.64 fails; B360-small energy coverage/variance and Arm A alignment/bias fail; B270-B180 primary passes while B360-B180 adaptive variance ratio ~1.87–1.92 fails; B180 not uniformly reliable; `SMALL_COHORT_B270_B360_NOT_RELIABLE`. **Task4/final decision:** contract/reference/fixtures delivered; primary prospective diagnostic **`NO_QUALIFIED_PRIMARY_PROSPECTIVE_DIAGNOSTIC`**; final decision **`R12G_NO_QUALIFIED_PRIMARY_PROSPECTIVE_DIAGNOSTIC`**. Resources: conservative CPU **17.502 core-h** (≤120), max 8 workers, GPU 0, incremental private storage **0.063 GB** (≤12), new participant data/checkpoints/R11G/dataset-branch access 0. **STOP after ICME-R12G**; no R13 execution, manuscript, new mitigation search, further data access or methodological search.

---

# Historical R12F completion record (preserved)

# ICME-R12F COMPLETE — Paired Allocation-Interaction Uncertainty and Covariance-Aware Null Diagnostics (STOP after R12F)

**Completion record (2026-12-23):** explicit researcher authorization executed sequentially R12F-A–R12F-D; starting verified HEAD `7d09139a4ccd0ca93ece903775523ddc0bb82e23`; pre-outcome freeze commit `ecd09ada6031a3e0ac39ea795ff2a3e2192b0aa8` (`R12F_PROTOCOL.md`, `R12F_FROZEN_CONFIG.json`, `R12F_PROTOCOL_FREEZE_MANIFEST.json`, analytical verification, pre-execution tests). Public-safe deliverables under `pilot/transfer/icme_r12f/`: `R12F_A_STATISTICAL_REVIEW_AND_AUDIT.md`, `R12F_A_LITERATURE_MATRIX.csv/.json`, `R12F_A_SHARED_MANIFEST_RESULTS.md`, `R12F_A_SHARED_SUMMARY.json`, `R12F_A_SHARED_INTERACTIONS.csv`, `R12F_A_SHARED_G.csv`, `R12F_A_SHARED_REVERSALS.csv`, `R12F_B_ANALYTICAL_PAIRED.md`, `R12F_B_DERIVATION_VERIFICATION.json` (**PASS 30/30**), `R12F_PREEXECUTION_TESTS.json` (**PASS 11/11**), `R12F_C_NULL_ANALYSIS.json`, `R12F_C_DIAGNOSTIC_METHODS.csv`, `R12F_C_STRICT_TRAINONLY_CV.csv`, `R12F_C_PARTICIPANT_T_COVERAGE.csv`, `R12F_C_SIGN_ACCURACY.csv`, `R12F_C_REVERSAL_PREDICTION.csv`, `R12F_C_SURROGATE_ANALYSIS.json`, `R12F_C_SURROGATE_CALIBRATION.csv`, `R12F_C_KNOWN_ANALYSIS.json`, `R12F_C_KNOWN_OBSERVED.csv`, `R12F_C_KNOWN_ORACLE_TESTS.csv`, `R12F_C_KNOWN_SURROGATE.csv`, `R12F_D_RETRO_SUMMARY.json`, `R12F_D_RETRO_OBSERVED.csv`, `R12F_D_RETRO_SURROGATE_NULL.csv`, `R12F_D_RETRO_CLASSIFICATION.csv`, `R12F_SCIENTIFIC_DECISION.json`, `FINAL_R12F_REPORT.md`, `R12F_TECHNICAL_NOTES.md`, `R12F_FIG_*.png` (4), `R12F_RESOURCE_LEDGER.md/.json`, scripts, `R12F_INDEPENDENT_VERIFICATION_RECEIPT.json` (**PASS 62/62 checks, 0 failures**). **Key results:** R12F-A audited R12 coverage estimand (fixed-design training-target energy; not fixed-model/cohort/joint population) and scenario-specific allocation seeds; shared-manifest 600-rep/8-scenario sensitivity yields `SHARED_MANIFEST_SENSITIVE` (mean per-rep sign agreement 0.536; fixed-arm centered correct-null rejection mostly ~4–9% shared vs ~12–27% original; rejecting I=0 under nonzero null distinguished). R12F-B exact paired Gaussian quadratic/bilinear interaction moment derivations independently verified 30/30; fixed-V exactness not claimed for estimated/random denominators. R12F-C primary null 600 reps: `ORACLE_COV_VALID`; `TRAIN_ONLY_COV_VALID` (AR(1)/tapered empirical MAE vs iid ~23x/6x reduction, coverage ~0.93–0.96, Spearman ~0.99/0.98); `STRICT_TRAINONLY_CV_VALID`; i.i.d. proxy miscalibrated; `PARTICIPANT_T_MISCALIBRATED` (energy coverage 0.556, total 0.942); full-pipeline nested surrogate `SURROGATE_NULL_MISCALIBRATED` (rejection/coverage/bias pass; variance ratio energy 0.072/total 0.203 fail, alignment 0.898; pooled-mixture sensitivity energy 0.799/total 0.824/alignment 0.898); `KNOWN_SIGNAL_DISCRIMINATION_SUPPORTED` (SNR 8 known_ar fixed-arm signal shifts large/negative, CIs exclude 0; method-5 total power 0.992–1.000; matched-null false rejection 0.055); `REVERSAL_PREDICTION_SUPPORTED` with zero fixed-arm true reversals caveat. R12F-D frozen ds007216 B360 phase-surrogate null (S=199, 4 reps×2 variants, 80 tasks, parity max abs 2.58e-15): exploratory Arm A F1−C1 total +0.004487 exceeds surrogate null (primary p=0.030, centered p=0.020) and energy +0.004634 exceeds (p=0.020 both); fixed_df0.01 (total −0.003916 p=0.93) and fixed_norm_100 (total −0.004014 p=0.51) total/energy no exceedance; label `RETRO_OBSERVED_EXCEEDS_SURROGATE_NULL_ARM_A_TOTAL_ENERGY_ONLY_FIXED_ARMS_NO_EXCEEDANCE`. Final decision **`COVARIANCE_AWARE_NULL_DIAGNOSTICS_SUPPORTED_IN_NULL_VALIDATION_SURROGATE_MISCALIBRATED`**. Resources: conservative CPU **18.059 core-h** (≤120), max 8 workers, RAM bound <48 GB, GPU 0, incremental private storage **0.184 GB** (≤15), payload/downloads/checkpoints/new NeuroBOLT/third-dataset/R11G/ACM MM access 0. All R12 and earlier frozen artifacts/findings/negative decisions/exposures preserved; no R12 or prior public experiment file modified. **STOP after ICME-R12F; no manuscript drafting, no new mitigation search, no R13 or subsequent stage.**

---

# Historical R12 completion record (preserved)

# ICME-R12 COMPLETE — Prediction-Energy Theory and Methodological Validation (STOP after R12)

**Completion record (2026-12-23):** explicit researcher authorization executed sequentially R12A–R12E; starting verified HEAD `3d1088a704a80b3541849a98db60aa3e4d6af1e6`; pre-execution freeze commit `6c5e321e93d93a57dc153e176d2fc2032774b625` (`pilot/transfer/icme_r12/R12_PROTOCOL.md`, `R12_FROZEN_CONFIG.json`, `R12_PROTOCOL_FREEZE_MANIFEST.json`). Public-safe deliverables under `pilot/transfer/icme_r12/`: `R12A_NOVELTY_REVIEW.md`, `R12A_LITERATURE_MATRIX.csv/.json`, `R12B_ANALYTICAL_DERIVATIONS.md`, `R12B_DERIVATION_VERIFICATION.json` (**PASS 35/35**), `R12_PRE_FREEZE_SYNTHETIC_TESTS.json` (**PASS 56/56**), `R12_FREEZE_AMENDMENT_V1.md/.json` (pre-R12E privacy path hygiene; original manifest preserved), `R12C_SYNTHETIC_SUMMARY.json`, `R12C_NULL_ENERGY.csv`, `R12C_NULL_INTERACTIONS.csv`, `R12C_NULL_G.csv`, `R12C_KNOWN_SIGNAL.csv`, `R12C_COVERAGE_FIXTURE.json`, `R12E_RETROSPECTIVE_SUMMARY.json`, `R12E_ANALYTIC_VALIDATION.csv`, `R12E_N3_N9_GAP_VALIDATION.csv`, `R12E_REAL_PRIMARY_INTERACTIONS.csv`, `R12E_REAL_ABSOLUTE.csv`, `R12E_REAL_G_ALL_REPS.csv`, `R12E_REAL_DIAGNOSTICS.csv`, `R12_SCIENTIFIC_DECISION.json`, `FINAL_R12_REPORT.md`, `R12_TECHNICAL_NOTES.md`, `R12_RESOURCE_LEDGER.md/.json`, `R12_FIG_*.png` (4), `TASK_PROGRESS.json`, scripts, `R12_INDEPENDENT_VERIFICATION_RECEIPT.json` (**PASS 75/75 checks, 0 failures**). **Key results:** finite-sample conditional null prediction-energy formula, i.i.d.-null validation 84/84 synthetic cells, matched-effective-df counterexamples (+30.7% random-X energy gap; 19.6× eval-alignment ratio), AR(1) temporal inflation median 4.47×; predeclared synthetic label **NOT_SUPPORTED** (pooled train-only rank Spearman 0.740 <0.80; NEC_0.05 null-reduction criteria failed vs tuned Ridge/fixed-df; known-signal retention 0.13–0.22 failing ≥0.75; coverage mean 12.3%); retrospective i.i.d.-proxy label **RETRO_DIAGNOSTIC_NOT_SUPPORTED** (Spearman 0.292/0.171; gap Pearson 0.640/0.420; real replay parity ≤2.7e-10); real NEC_0.05 F1−C1 interaction −0.004114 vs Arm A +0.004487 (sign reversal, `REAL_INTERACTION_SIMILAR`); final decision **`PREDICTION_ENERGY_THEORY_ESTABLISHED_CONTROL_AND_RETROSPECTIVE_IID_PROXY_NOT_SUPPORTED`**. Resources conservative CPU 4.247 core-h (≤180), max 8 workers, max RSS 0.219 GB, GPU 0, incremental private storage 0.084 GB (≤20), payload/downloads/checkpoints 0; timed-out attempt-001 and analysis-condition repair disclosed in `R12_TECHNICAL_NOTES.md`. All prior R11 and earlier frozen artifacts/exposures/blockers preserved; no R10/R11/p6 public file modified. **STOP after ICME-R12; no manuscript drafting, no third-dataset execution, no R13/exploratory expansion.**

---

# Historical R12 authorization record (preserved)

**Authorization (explicit researcher prompt, 2026-12-23):** ICME-R12 was authorized to execute sequentially through R12A–R12E with STOP after R12. Starting verified HEAD `3d1088a704a80b3541849a98db60aa3e4d6af1e6` on `codex/t0-transfer` (PR #3). Scope: focused novelty review; analytical out-of-sample Ridge prediction-energy derivation with numerical fixtures; predeclared synthetic mechanism validation (≥500 independent null repetitions for key contrasts); principled train-only prediction-energy diagnostic/complexity-control evaluation; frozen retrospective diagnostics on permitted ds007216 caches (public NeuroBOLT historical aggregates only; no third-dataset worktree/outcomes; no new participant data/checkpoints). Resource caps: CPU ≤180 core-hours, ≤8 workers, RAM ≤48 GB, GPU ≤4 A6000-hours if justified, incremental private storage ≤20 GB. No manuscript drafting or third-dataset execution. All prior R11 and earlier frozen artifacts/exposures/blockers are preserved; no R11 artifact is modified. Historical R11 completion record follows.

---

Last updated for **ICME-R11 COMPLETE — Allocation Validity and Readout Mechanism Audit executed and independently verified (final verifier **PASS 746/746 checks, 0 failures**, `pilot/transfer/icme_r11/R11_INDEPENDENT_VERIFICATION_RECEIPT.json`; STOP after ICME-R11; all prior frozen artifacts/exposures/blockers preserved).** Starting verified HEAD `2dc07b088c270f14a543bfa918c0cc53ed22fe08` on `codex/t0-transfer` (PR #3); pre-diagnostic freeze commit `42ea1460a30ffb351b6bb4f637d91935c0e8a56f` before new R11 diagnostics. Public-safe deliverables under `pilot/transfer/icme_r11/`: protocol/config/freeze manifest/synthetic receipt/Task1 audit+correction, sweep/control CSVs+summaries, `R11_SCIENTIFIC_DECISION.json`, `FINAL_R11_REPORT.md`, figures, `R11_RESOURCE_LEDGER.md/.json`, `R11_TECHNICAL_NOTES.md`, `TASK_PROGRESS.json`, scripts, independent receipt. Task1 corrected G/I/J semantics; historical NeuroBOLT I_F1 −0.011639 vs R10 +0.004487; paired A−C difference +0.008403 (95% t CI [0.005530,0.011275], p=3.54e-5, sign-flip 2.44e-4, 13/13 positive). Task2 fixed-df rho sweep all negative F1−C1 interactions (rho .01 −0.003916, matches R10 Arm C 8.9e-16) → `READOUT_DEPENDENCE_SUPPORTED`; absolute validity `INCONCLUSIVE`; pretraining corrected F1 J_G +0.003990 supported positive / F2 −0.003411 contradictory, overall `CONTRADICTORY`. Task3 controls: synthetic null observed outside 95% range, but eval-only shifts preserve/strengthen positive significant association → `ESTIMATION_VARIANCE_OR_NONSPECIFIC`; exact decomposition closure ~1e-15, energy-dominated alignment non-significant → `ESTIMATION_VARIANCE_DOMINATED_OR_INCONCLUSIVE`; final **`VIABLE_METHODOLOGICAL_WARNING_PAPER`**. R11 resources private 8.449 GB (<15), conservative CPU 22.782 core-h (<100), max workers 8, GPU 0, payload/downloads 0. Disclosed technical caveats in `R11_TECHNICAL_NOTES.md`; R10 frozen files byte-preserved. **STOP after ICME-R11; no R12, manuscript drafting or outcome-driven changes.**

---

## Historical state (ICME-R10 complete; preserved)

Last updated for **ICME-R10 COMPLETE — Prospective External Scientific Replication on ds007216 executed and independently verified (final verifier **PASS 100/100 checks, 0 failures**, `pilot/transfer/icme_r10/ICME_R10_INDEPENDENT_VERIFICATION_RECEIPT.json`; STOP after ICME-R10; all prior frozen artifacts/exposures/blockers preserved).** Stage starting verified HEAD `12559abefedff85a364c05bf10e3a18ac554478b` (resume checkpoint HEAD `168fb8edad33afd6e9383396147d912bba546a4d`; PR #3). Public-safe deliverables under `pilot/transfer/icme_r10/`: `R9B_MANIFEST_AUDIT.md/.json`, `R10_EXTERNAL_PROTOCOL_V1.md`, `R10_FROZEN_CONFIG.json`, `R10_PROTOCOL_FREEZE_MANIFEST.json`, `PREOUTCOME_VERIFICATION_RECEIPT.json`, `R10_NUMERICAL_CLOSURE_ADDENDUM_V1.md`, `R10_ANALYSIS_SUMMARY.json`, `R10_ABSOLUTE_PERFORMANCE.csv`, `R10_INTERACTION_SUMMARY.csv`, `R10_PAIRWISE_CONTRASTS.csv`, `R10_DECOMPOSITION_CALIBRATION.csv`, `R10_LOO_STABILITY.csv`, `R10_TEMPORAL_SHIFT_CONTROLS.csv`, `R10_NULL_PREDICTORS.csv`, `R10_SCIENTIFIC_DECISION.json`, `FINAL_R10_REPORT.md`, `RESOURCE_LEDGER.md`, `TASK_PROGRESS.json`, scripts and independent verifier receipt. Pre-outcome freeze committed/pushed before sealed evaluation access (`168fb8e…`). R9B manifests audited (23 eligible = 10 training-core + 13 untouched evaluation; pilots in training-core, outside evaluation; one R9B final-report wording discrepancy documented without rewriting R9B). Synthetic checks CPU 26/26, GPU 25/25; training-core smokes PASS; all 322 features for 14 representations (C1,C2,F1,F2,R1/R2 five seeds) verified; independent feature reconstruction exact (0.0 max diff), 42-case readout/prediction replay max diff 3e-8. Production: 420 shards / 25,200 records (main 140/15,120; shift30 140/5,040; shift60 140/5,040), all complete/finite/verified. Frozen n=13 participant-level inference (paired t + bootstrap seed 20261222 + exact 2^13 sign-flip + Holm over 6 secondary): primary F1-vs-C1 Arm A B360 N3−N9 common-reference NMSE interaction **+0.004487** (95% CI [+0.002819,+0.006155], p=7.72e-5, sign-flip p=2.44e-4, 13/13 positive) — **CONTRADICTORY_OPPOSITE_DIRECTION** vs historical negative NeuroBOLT sign. Absolute validity **INCONCLUSIVE** (Arm A NMSE ~0.975–0.981, r ~0.01–0.064, R² negative; CIs include >1; does not beat zero/training-mean nulls). C1-baseline **REFERENCE_INCONCLUSIVE** under frozen rule (both C1 and C2 references positive significant). Pretraining attribution: F1 primary **CONTRADICTORY_OPPOSITE_DIRECTION** (J_G +0.003990, 95% CI [+0.002692,+0.005289], Holm p=0.000132); F2 secondary **SUPPORTED_PRETRAINING_SPECIFIC_ALLOCATION_GAIN** (J_G −0.003411, 95% CI [−0.005367,−0.001454], Holm p=0.010165), overall follows primary F1. Temporal-shift nulls: shift30 CI includes 0; shift60 negative significant (non-clean null disclosed); nuisance-only residualized NMSE 1.374, raw in-sample nuisance R² 0.568, residual R² ~7e-17; ES composition disclosed. Cross-dataset B360 comparison descriptive only (historical vs R10 kept separate). Numerical closure scale clarification addendum: max abs 1.37e-4 / max rel 2.5e-15 at BOLD target variance ~8e9; original 1e-8 absolute preserved, scale-aware rule PASS; no method change. Resources: payload 0 B; R10 private storage ~10.364 GB (<30 GB); GPU logged events 0.0513 GPU-h plus smoke/debug/verifier jobs <0.20 GPU-h (<12); CPU conservative ~2.7 CPU-h (<150); RAM <3 GB recorded (<64); max 8 workers; 5 preserved attempts (including versioned bootstrap-indexing repair 005); 0 new installs/checkpoints. **STOP after ICME-R10; no R11, exploratory experiments, additional datasets, manuscripts or post-outcome methodology changes.**

---


---

## Historical state (ICME-R9B complete; preserved)

Last updated for **ICME-R9B COMPLETE — Public External Dataset Qualification and Conditional Cohort Preparation executed and independently verified (final verifier **51 checks / 0 failures**, `pilot/transfer/icme_r9b/ICME_R9B_INDEPENDENT_VERIFICATION_RECEIPT.json`; STOP after ICME-R9B; all prior frozen artifacts/exposures/blockers preserved).** Starting verified HEAD `48a102613f086f98454b09527da31feb70041171` on `codex/t0-transfer` (PR #3). Public-safe additive deliverables under `pilot/transfer/icme_r9b/`: `DS007216_SOURCE_AUDIT.md/.json`, `EXTERNAL_EXPERIMENT_PROTOCOL_V1.md`, `R9B_EXTERNAL_PROTOCOL_FROZEN.json`, `R9B_PROTOCOL_FREEZE_MANIFEST.json`, `PROTOCOL_AMENDMENT_V1.md`, `PROTOCOL_AMENDMENT_V2.md`, `PROTOCOL_AMENDMENT_V3.md`, `PILOT_TECHNICAL_VERIFICATION.md`, `R9B_PILOT_ACQUISITION_RECEIPT.json`, `R9B_COHORT_ACQUISITION_RECEIPT.json`, `R9B_FALLBACK_ACQUISITION_RECEIPT.json`, `R9B_COHORT_PREPARATION_SUMMARY.json`, `FINAL_R9B_REPORT.md`, `R9B_SCIENTIFIC_DECISION.json`, `RESOURCE_LEDGER.md`, `TASK_PROGRESS.json`, scripts/pilot results/receipts. Dataset **ds007216 v1.2.0 CC0** (commit b39a218f…), 24 participants/47 sessions, ExperienceSampling cross-condition extension (NOT uninterrupted resting-state; GradCPT excluded); source audit resolved P7-A0 run-level anomalies; selective cohort 17.43 GB (<20 GB). Two deterministic pilots PASS all technical checks independently (derivative/raw pairing, triggers ≤0.8 ms, markers ≤0.5 sample, ref common, gradient 0.027/0.022, cardiac 0.127/0.104, motion/registration/ROI LS, support 300/308 frames B360+B720; S1 fixation-only 25/24 limitation). Conditional cohort preparation executed on all 24 (2 selected-run failures recovered by predeclared same-participant first fallback runs; 1 participant remained ineligible after fallback due cardiac residual >0.30; final attrition 1/24): **B360 eligible 23 (train 10, untouched eval 13, qualified=True); B720 eligible 17 (train 8, eval 9, qualified=False)**; duplicate fingerprints 0; private eligibility/sealed-eval/allocation manifests frozen; public aggregates only. Task5 classification **READY_FOR_EXTERNAL_EXPERIMENTS**; Task5 bounded dataset fallback not triggered; recommended minimal R10 B360 C2-vs-CBraMod/random on untouched eval only, B720 secondary not qualified/not to be run; no R9B model fitting/extraction/prediction/outcomes/checkpoint/GPU/manuscript. Resources payload 19,302,040,170 B, private 25,208,008,370 B, failed attempts 12, GPU 0, 0 new installs. Public-safe only; STOP after R9B.

---

## Historical state (ICME-R9 complete; preserved)

Last updated for **ICME-R9 COMPLETE — External Cohort Qualification and Preparation executed and independently verified (final verifier **37 checks / 0 failures**, `pilot/transfer/icme_r9/ICME_R9_INDEPENDENT_VERIFICATION_RECEIPT.json`; STOP after ICME-R9; all prior frozen artifacts/exposures/blockers preserved).** Starting verified HEAD `9c8f6b99a324fd8220f5c4f00444862ee5783387` on `codex/t0-transfer` (PR #3). Public-safe additive deliverables under `pilot/transfer/icme_r9/`: `R9_FROZEN_TECHNICAL_SPEC.json`, `MULTI_CLARID_SYNCHRONIZATION_AUDIT.md`, `MULTI_CLARID_AUTHOR_CLARIFICATION_REQUEST.md` (`PREPARED_NOT_SENT`), `MULTI_CLARID_SYNCHRONIZATION_QUALIFICATION_PROTOCOL_V1.md`, `P7A2R_FIXED_PROJECTOR_AUDIT.md`, `DS003768_SPATIAL_RECOVERY_AUDIT.md`, `DS003768_RECOVERY_AUDIT.md`, `R9_DATASET_DECISIONS.csv`, `RESOURCE_LEDGER.md`, `TASK_PROGRESS.json`, scripts/configs/summaries and independent verification receipt. Task1 MULTI-CLARID (ds005795 v1.0.0) sync gate **FAILED/indefensible**: events TSV byte-identical across modalities/all pilots, identical vmrk scanner positions, BOLD duration 613.893 s vs 600 s (+13.893 s), zeroed scans timestamps, no dummy/discard/offset docs, physio provenance anomaly; Task2/3 **SKIPPED**, no expansion, author clarification unsent; actual eligible untouched eval 0 (3 exposed pilots, 31 remaining not acquired/prepared). Task4 ds003768 existing 3 pilots only: fieldmap single EchoNumber-2 magnitude-like, no Units/phase/B0 → SDC unusable/not executed; R8-style spatial recovery motion/registration/DiFuMo-64 ROI **3/3 PASS** (ROI 286×64 finite, 0 zero-var; independent LS rel 3.66e-6–4.39e-6; coord 0.0); resolves spatial blocker but not SDC; prior hard failures preserved (BCG ratios 0.5086/0.5801/0.6478 >0.30; pilot_B required-19 flatline; support longest 115/0/238,total 228/0/256 fail all). B360 support-only pilot_C N3 T/pilot_A N6-N9 T/pilot_B none; no eligible participant; B360 not authorized. Fixed-projector BCG defect confirmed (separate P_A/P_M adaptation term); fresh synthetic seeds 9101–9104 verified 8/8 structural checks PASS (max equivalence 3.11e-14 µV; old adaptation/neural ratio 0.0033–0.0375; overlap adverse persists); no real-pilot application; prior P7-A2-P/R decisions/frozen thresholds preserved. Task5: both datasets **NO_GO**, predictive experiments cannot proceed; failed attempts 3 preserved; payload 0 B; private ~2.117 GB (<60 GB); CPU ~1.32 CPU-h (<150); GPU 0; no new installs. Public aliases only; raw data/IDs/private paths/caches outside Git; STOP after ICME-R9.

---

## Historical state (ICME-R8 complete; preserved)

Last updated for **ICME-R8 COMPLETE — External Dataset Technical Recovery and Pilot Implementation executed and independently verified (final verifier **81 checks / 0 failures**, `ICME_R8_INDEPENDENT_VERIFICATION_RECEIPT.json`; STOP after ICME-R8) (STOP after ICME-R8; all prior frozen artifacts/exposures/blockers preserved).** Starting verified HEAD `ad272d56bdac3f2cf32b4e9fc33ffc8bb5edc9de` on `codex/t0-transfer` (PR #3). Public-safe additive deliverables under `pilot/transfer/icme_r8/`: required ten files (`FROZEN_R8_SPEC.json`, `DATASET_IDENTITY_AUDIT.md`, `EEG_DUPLICATION_AUDIT.md`, `EEG_CHANNEL_AND_TIMING_QC.csv` 96 rows, `SPATIAL_REGISTRATION_AUDIT.md`, `ROI_EXTRACTION_VERIFICATION.md`, `EXTERNAL_DATASET_READINESS.csv`, `FULL_COHORT_RESOURCE_ESTIMATES.md`, `TASK_PROGRESS.json`, `RESOURCE_LEDGER.md`), `MULTI_CLARID_REFERENCE_AND_TIMING.md`, summaries and independent verification receipt. Task1/2: ds002739 complete 6 EEG+T1map payload 4,775,772,471 B (<6 GB), two independent MAT parsers, **complete decoded EEG duplication of pilot_B/C both runs proven and quarantined**; pilot_A unique; channel labels not embedded (ELP candidate only; exact binding unresolved; units/reference undocumented); full-record candidate-19 support heterogeneous. Task3: task-local SimpleITK 2.5.7; synthetic 12/0; ds002739 6/6 runs rigid+affine+B-spline registration PASS; ROI extraction 771×64×6 finite; MULTI-CLARID 3/3 motion+EPI→T1+T1→MNI registration PASS; ROI 300×64×3 finite; susceptibility distortion no-fieldmap limitation declared; independent ROI recomputation 9/9 verified rel 1.1e-5. Task4: CAR mathematically exact for shared additive reference/rank C−1 synthetic; prospective 63-scalp CAR track qualified; author-preprocessed track partial; dummy-volume timing remains documentation-silent **UNRESOLVED**, 300-trigger count consistency not physical synchronization. Readiness: NeuroBOLT existing primary TECHNICALLY_QUALIFIED only; ds002739 PARTIALLY_QUALIFIED (21 nominal untouched/0 qualified); MULTI-CLARID PARTIALLY_QUALIFIED (31 nominal untouched/0 qualified); no pooling; no full-cohort acquisition authorized. Failed attempts 25 preserved/counted; private 14.62 GB (<30 GB), software 0.33 GB (<5 GB), GPU 0. **STOP after ICME-R8.**

---

## Historical state (preceding ICME-R7 record below)

Last updated for **ICME-R7 COMPLETE — Three-Dataset Expansion and Technical Qualification executed and independently verified (STOP after ICME-R7; preserve all prior frozen artifacts/exposures/blockers).** Starting verified HEAD `544d0742aa86a2171c9ce3636b3491ae1b8b6845` on `codex/t0-transfer` (PR #3). Public-safe additive deliverables under `pilot/transfer/icme_r7/`: `FROZEN_TECHNICAL_SPEC.json`, `SOURCE_MANIFEST.json`, `DS002739_ACQUISITION_RECEIPT.json`, `DS002739_TECHNICAL_QC.csv` (93 rows), `EVENT_ALIGNMENT_AUDIT.md`, `ROI_EXTRACTION_AUDIT.md`, `MULTICLARID_RECOVERY.md`, `THREE_DATASET_COMPATIBILITY.csv`, `RESOURCE_ESTIMATES.md`, `TASK_PROGRESS.json`, `R7_SYNTHETIC_TEST_REPORT.json` (43/0), `R7_DS002739_ANALYSIS.json`, scripts and independent verification receipt (**66 checks / 0 failures**, `ICME_R7_INDEPENDENT_VERIFICATION_RECEIPT.json`, decision `ICME_R7_COMPLETE_INDEPENDENTLY_VERIFIED`). ds002739 OpenNeuro 1.0.0 committed snapshot f71dbc40… verified (24×2 sessions, CC0; one subject 2 T1maps); three pilot aliases permanently excluded. Selective payload 1,221,822,402 B (<2 GB): full BOLD/events/electrode + bounded 32 MiB prefix +4 MiB suffix ranges of 6 EEG_data MAT files (no full EEG file); all checksums/ETags verified. Synthetic tests 43/0; event alignment PASS (stimulus/response counts match; per-run offset −50.503 to −30.078 s; residual ≤55.4 ms consistent with 0.1 s BOLD rounding; held-out ≤53.9 ms; confidence tconf unusable pilot_A/B, valid pilot_C ≤54.4 ms); BOLD headers 771 volumes TR 2.0 s PASS; **spatial gate FAIL** (released BOLD xform codes 1/1 native oblique 70×70×32×771 anisotropic 3×3×3.3 mm, not MNI/DiFuMo-64 104×123×104 2 mm grid) → ROI extraction NOT executed, no association/model scoring. EEG exact 19-row mapping/full-record artifact QC blocked by bounded acquisition; duplicate decompressed prefix anomaly between pilots B/C; classification **ds002739 PARTIALLY_QUALIFIED**. MULTI-CLARID recovery BLOCKED (R2A verdicts preserved: pilot_A NO_GO, B/C BLOCKED; dummy docs silent, reference Unknown/CAR not exact recovery, author-preprocessed EEG partial track only, no preprocessed BOLD derivatives, no local fMRI pipeline/fieldmaps/install authorization). NeuroBOLT existing primary `TECHNICALLY_QUALIFIED` only (no accessible untouched pool). Compatibility matrix covers all required dimensions; external nominal untouched 52 (21+31; pilots excluded) but 0 external qualified. Failed attempts 8 preserved privately/counted; original frozen artifacts preserved. **STOP after ICME-R7.**

---

## Historical state (preserved; preceding ICME-R6 record below)

Last updated for **ICME-R6 COMPLETE — reference sensitivity, attribution, cross-contract robustness and E4 matched-random extension executed and independently verified (final verifier `pilot/transfer/icme_r6/ICME_R6_INDEPENDENT_VERIFICATION_RECEIPT.json` **105 checks / 0 failures**; STOP after ICME-R6; all frozen originals and external technical blockers preserved).** Starting verified HEAD `e1f991258b8abcd5335c81493b05450167948ef6` on `codex/t0-transfer` (PR #3). Public-safe additive deliverables under `pilot/transfer/icme_r6/`: `FROZEN_R6_SPEC.json`, R6.6 manifest (1440 states) + frozen config + repair record; R6.1 `ALTERNATIVE_REFERENCE_RESULTS.csv` (306 rows; all paired contrasts vs C1/C2 across P6-B1 arms A/H/C budgets B360/B720/B1440 and E4 matched-block B−C Arms A/C; explicitly F1−C2/F2−C2/M1−C2/M2−C2/C2−C1; E4 expected tuned-Ridge checks computed: F1−C2 -0.000350525, F2−C2 -0.005477825, CIs include zero); R6.2 `PAIRWISE_INTERACTION_MATRIX.csv` (441 rows; 15 unique pairs×9 P6-B1 readouts×3 metrics + 6 pairs×2 E4 arms×3 metrics; antisymmetry/zero diagonal/contrast identities/public agreement verified; NMSE/r/R² benefit orientations separate); R6.3 `REFERENCE_INDEPENDENT_HETEROGENEITY.csv` (846 rows; full/without-C1/restricted-C2F1F2 dispersion and symmetric exclusion for every rep; C1 not labeled outlier; participant paired CIs); R6.4 `HEADROOM_DIAGNOSTICS.csv` (120 rows; descriptive coupling G=N3−N9, mean-vs-difference, prediction variance/shrinkage/effective rank/df associations; no causal/post-hoc/significance claims); R6.5 `CROSS_CONTRACT_ROBUSTNESS.csv` (512 rows; 26ch bridge/global/PCA64-128/arms A-H-C/existing P6-C random controls; 6 explicit missing-cell rows); R6.6 `E4_RANDOM_CONTROL_RESULTS.csv` (480 rows; all 10 existing P6-C random encoders 5 seeds each, exact frozen E4 B720 allocations/conditions/Arms A/C; synthetic 25/0, qualification 164/0, production 1440 states/2880 arm configs, independent replay 1971/0; every seed retained, seeds averaged within participant first for seed-mean/J, initialization variability reported; J near zero/variable, random-vs-C1 negative, random-vs-C2 mostly CI includes zero, no equivalence inference); `CLAIM_BOUNDARIES.md`, `TASK_PROGRESS.json`, `RESOURCE_LEDGER.md`, vector PDF/SVG heatmaps/figures, independent verifier/receipt. Pre-production/pre-replay repairs preserved privately and counted (no allocation/threshold/methodology change; R6 manifest hash 8603ad18… unchanged). Resources <1 CPU-h (<32), RAM <1 GB (<32), private ~1.29 GB (<5), GPU/downloads/new feature extraction/new random init 0. Preserve all prior decisions, exposures and external technical blockers. **STOP after ICME-R6; no further stage authorized.**

---

## Historical state (preserved; prior ICME-R5 complete record below)

Last updated for **ICME-R5 COMPLETE — final adversarial methodological audit and reporting repair independently verified (final verifier `pilot/transfer/icme_r5/ICME_R5_INDEPENDENT_VERIFICATION_RECEIPT.json` 93 checks / 0 failures; decision `ICME_R5_COMPLETE_INDEPENDENTLY_VERIFIED`) — STOP after ICME-R5; all external technical blockers preserved.** Starting verified HEAD `f2c9de9af0e930956052dd37d0db055ff63ccea5` on `codex/t0-transfer` (PR #3). Additive public-safe deliverables under `pilot/transfer/icme_r5/` (frozen `pilot/transfer/icme_internal/` originals preserved unchanged): Task 1 reporting corrections (`REPORTING_CORRECTIONS.md`, `METRIC_AGREEMENT_CORRECTED.csv`, 9/0) — E6 unique-context pairwise agreement corrected (all primary arms N3→N6 NMSE/R² 53/54, NMSE/r 37/54; N6→N9 54/54, 30/54; Arm A both transitions 18/18 and 12/18; 0 exact ties; three-way all-agree/mixed reported separately; single NMSE/R² disagreement retained); E2 closure claim corrected from erroneous 0.0 to true scan/ROI max abs 5.329070518200751e-15 (aggregated CSV ≤1.11e-15; tolerance 1e-8). Task 2 primary-interaction robustness (`PRIMARY_INTERACTION_ROBUSTNESS.csv`, 63/0): all 15 primary Arm A interactions across B360/B720/B1440 have zero LOO participant sign reversals, separate from broader 79/480 E3 sensitive effects (zero overlap); sign conventions/effective n=12/shared training cores/draw-seed-multiplicity audited, exploratory diagnostics not converted to confirmatory inference. Task 3 E4 adversarial audit (`E4_ADVERSARIAL_AUDIT.md`, 125/0): manifest/participants/scans/blocks/history/720 obs/leakage/nested validation/training-only scaling/alpha/effective-df/common-reference isolation verified; replay independence and shared design limitations documented; all six B−C interactions independently reproduced (5 negative CI-exclusive, 0 positive, 1 inconclusive: F1 Arm A CI includes zero); no scientific implementation defect found, inner-fold participant-composition/design limitations documented. Task 4 error-decomposition audit (`ERROR_DECOMPOSITION_AUDIT.md`, 390/0): closure independently verified over 9024 records/33840 scans/2,165,760 scan-ROI values; correlation term 2·sd_y·sd_pred·(1−r) depends on sd_pred and is not a pure correlation/causal quantity; zero-variance handling/aggregation/common-reference normalization verified. Task 5 (`FINAL_VERIFIED_RESULTS.csv` 151 verified rows, `FINAL_CLAIM_EVIDENCE_MATRIX.md`, `UNRESOLVED_REVIEWER_CONCERNS.md`, corrected vector figures/LaTeX tables, `ICME_R5_RESOURCE_LEDGER.md`, `TASK_PROGRESS.json`). Resource caps respected (<0.1 CPU-h conservative, <1 GB RAM, <<2 GB storage, GPU 0, downloads 0, no new fitting/extraction). Frozen `icme_internal` originals and all prior decisions/exposures/blockers preserved; corrected R5 artifacts supersede affected R2B–R4 reporting statements. **STOP after ICME-R5; no further stage authorized.**

---

## Historical state (preserved; prior ICME-R2B-R4 complete record below)

Last updated for **ICME-R2B-R4 COMPLETE — E1–E7 all executed and independently verified (final verifier `ICME_R2B_R4_FINAL_VERIFICATION_RECEIPT.json` 137 checks / 0 failures; decision `ICME_R2B_R4_COMPLETE_INDEPENDENTLY_VERIFIED`) — STOP after E1–E7 or genuinely blocked; all external technical blockers preserved.** Starting HEAD `aeeb2e766e05f65a35a1e7976021d4f282fb30ff` on `codex/t0-transfer` (PR #3). Public-safe deliverables under `pilot/transfer/icme_internal/`: Task 0 frozen master spec/progress/E4 manifest+config/repair record; E1 `CONSOLIDATED_RESULTS.csv` (1117/0; 1593 rows; explicit missing cells), E2 `ERROR_DECOMPOSITION.csv`+`METRIC_AGREEMENT.csv` (853/0; 375 rows; scan/ROI closure max abs 0; signed bias²/scale/correlation components; descriptive only), E3 `PARTICIPANT_ROBUSTNESS.csv` (856/0; 480 rows; 79 LOO sign-reversal rows; P6-B1 10-primary exact sign-flip/Holm and P5 exact sign-flip reproduced; bootstrap seed 20261222/10,000 descriptive), E4 `TEMPORAL_BLOCK_RESULTS.csv`+`ICME_R2B_R4_E4_RESULTS.json` (frozen manifest SHA-256 17184cc7…; synthetic 49/0; qualification 178/0 PASS; production complete 576 outer states/1152 arm configurations/4320 held-scan predictions; independent complete replay **16739 checks/0 failures PASS**; max held prediction abs diff 2.15e-7; all 3 conditions exact 720 observations; B histories disjoint; Arm A/C disagreements retained), E5 `READOUT_ROBUSTNESS.csv` (75/0; 977 rows; effective rank/df/alpha boundary/PCA/pooling/bridge/random controls; E4 Arm A vs C agreement), E6 `ALLOCATION_EFFICIENCY.csv` (467/0; 556 rows; complete observed grids 432/96/28; observed marginals only; participant-level uncertainty for P6-B1), E7 6 vector PDF+SVG figures, 6 LaTeX tables, `REVIEWER_CHECKLIST_UPDATED.md`, `CLAIM_EVIDENCE_MATRIX.md`, `RESOURCE_LEDGER.md`, independent verifier/receipt. Failed pre-analysis/pre-production attempts preserved privately and counted (including ~1.18 CPU-h thread-oversubscription attempt, failed production serialization attempt ~0.12 CPU-h, all repaired without methodology/threshold change). Resource caps respected (<2 CPU-h counted, RAM <1 GB measured, private ~1.0 GB <10 GB, GPU 0, downloads 0). Preserve development CLOSED, former locked test EXPOSED/unavailable (P5 public-safe aggregates only), ICME-R2A MULTI-CLARID technical blockers (pilot_A B720 support NO_GO; pilot_B/C TECHNICAL_BLOCKED provenance; no fieldmaps/fMRIPrep/license; physio inconsistency), P4/P7 decisions, F3/F4 blockers, ACM MM isolation. **STOP after E1–E7; no further stage authorized.**

---

## Historical state (preserved; prior ICME-R2B-R4 in-progress record below)

Last updated for **ICME-R2B-R4 IN PROGRESS (E1-E7 authorized sequentially; Task 0 frozen; E4 qualification PASS; E4 production/replay in progress; E1/E2/E3/E6 verified; E5 pending E4 replay; E7 pending)** — starting verified HEAD `aeeb2e766e05f65a35a1e7976021d4f282fb30ff` on `codex/t0-transfer` (PR #3). Explicit researcher authorization for ICME-R2B-R4 Tasks E1–E7 was accepted after ICME-R2A complete; all ICME-R2A technical blockers and all historical decisions/frozen artifacts/exposure restrictions preserved. Public-safe frozen spec/progress/config/manifest and Task-0–E6 deliverables are under `pilot/transfer/icme_internal/`: `MASTER_FROZEN_SPEC.json`, `TASK_PROGRESS.json`, `ICME_R2B_R4_E4_FROZEN_CONFIG.json`, `ICME_R2B_R4_E4_ALLOCATIONS.json`, `ICME_R2B_R4_FREEZE_RECEIPT.json`, `ICME_R2B_R4_REPAIR_RECORD.md`, E4 synthetic report (49/0) and qualification receipt (**178/0 PASS**), E1 consolidated results (1117/0 checks; 1593 rows), E2 error decomposition (853/0 checks; 375 rows; scan/ROI closure max abs 0.0), E3 participant robustness (856/0 checks; 480 rows), E6 allocation efficiency (467/0 checks; 556 rows). Scope: new E4 CPU Ridge fitting using existing verified discovery feature caches only; existing training-role data only; development CLOSED; former locked test EXPOSED/unavailable (P5 public-safe aggregates only); no external data/new features/neural training/GPU/containers/checkpoints/downloads. E4 frozen design: B720 conditions A (3×1×240), B (3×3×80 separated early/mid/late; 16-s histories disjoint), C (9×1×80 balanced rotation) for C1/C2/F1/F2 Arms A nested-alpha and C fixed-effective-DF rho=0.01, 576 outer fit states / 1152 arm configurations; frozen implementation/allocations must not change silently. Failed pre-analysis/pre-production repair attempts preserved privately and counted (including ~1.18 CPU-h thread-oversubscription attempt). **STOP after E1–E7 complete or genuinely blocked; preserve all external technical blockers.**

---

## Historical state (preserved; prior ICME-R2A record below)

Last updated for **ICME-R2A COMPLETE (bounded MULTI-CLARID three-participant acquisition and technical qualification only) — decision `ICME_R2A_TECHNICAL_QUALIFICATION_COMPLETE_PILOTS_NOT_COHORT_QUALIFIED`; STOP after ICME-R2A.** Starting verified base HEAD `7d054f9ee8f9c8b30a44d6f30e5c73b38551dad2` (ICME-R0 commit) on `codex/t0-transfer` (PR #3), clean worktree; ICME-R0 accepted complete/independently verified. Authorized scope was ICME-R2A only: freeze before acquisition (official OpenNeuro ds005795 1.0.0 snapshot/license/manifest/resting availability/preprocessing provenance/exposure; deterministic metadata-only selection of exactly 3 participants; frozen thresholds/allowlist/private root; synthetic tests before acquisition), bounded acquisition (60 objects / 387,783,761 B; PILOT_A/B/C anonymized, technical-pilot exposed permanently ineligible untouched evaluation), technical qualification (distributed author-preprocessed BrainVision only; exact P6 19-ch contract; 500→200 Hz event-preserving resampling; 16-s pretrigger/4 ordered 4-s bins; B720≥240/B360≥120 support; no raw AAS/BCG reprocessing; no BOLD signal/ROI/EEG–BOLD work; no GPU/container/model/fitting/scoring/outcomes; no shared-env edits), and independent verification. Deliverables under `pilot/transfer/icme_r2a/`: frozen config/preaccess receipt (pre-access freeze passed; synthetic tests 43/0), versioned library/repair regression report (12/0), acquisition implementation/public-safe receipt (**60/60 verified, 387,783,761 B, PASS**), qualification script/results, anonymized technical QC table, B360/B720 support table, fMRI prerequisite report, repair record, resource ledger, technical status, reviewer checklist update, independent verifier/receipt (**106 checks, 0 failures**). Results: **pilot_A `TECHNICAL_NO_GO`** (hard fail `support_B720`: 2 direct frame-RMS outliers → 12 HRF-contaminated frames; total valid 264, longest contiguous 159 frames [8,166]; B360 PASS); **pilot_B/pilot_C `TECHNICAL_BLOCKED`** (no hard fail; 292/292 contiguous [8,299], B720/B360 PASS). All three PASS acquisition integrity, channel identity/units/QC, 300-trigger/vmrk/MNE-annotation sync (0 jitter/0 drift, exact positions, H0 1:1 300 BOLD volumes TR2.0 residual 0 ms), resampling/window construction, BOLD/anatomical headers. All three BLOCKED on provenance: `EEGReference="Unknown"` with empty BrainVision channel refs; documentation-silent dummy-volume provenance (count-consistent H0 mapping used for diagnostics only); distributed author BrainVision Analyzer 2.3 preprocessing steps documented but exact artifact-correction parameters/rank/order undocumented. fMRI prerequisites **BLOCKED/not executed**: BOLD 80×80×37×300, 37 valid SliceTiming, TR2.0, T1w/PDw headers present, **no fieldmaps (0/670)**, no fMRIPrep/FSL/ANTs/FreeSurfer/license/container, no BOLD signal/ROI work. Physio TSV structurally inconsistent all pilots (embedded headers, multiple segments, duplicate segment, ~99.2 Hz vs 496 Hz sidecar) reported fail-closed/not repaired; ECG/CWL/gradient diagnostics descriptive only with explicit limits. Implementation defects (Unicode micro units, headerless/embedded-header physio parsing) repaired in versioned lib v2/v3; frozen pre-access artifacts preserved byte-identical; failed attempts preserved privately and counted; no thresholds/methodology changed. Resources: payload 387,783,761 B ≤2 GB; private apparent 388,804,121 B (470 MB block) ≤8 GB; public metadata ~0.6 MB ≤500 MB; CPU ~47.6 script CPU-s (<0.5 CPU-h conservative) ≤12 CPU-h; 1 core, RAM ≤~1.10 GB ≤32 GB; GPU/containers/checkpoints/fitting/scoring/outcomes 0. Three pilots do not establish cohort-wide eligibility; no external validation result. **Historic decisions/frozen artifacts/exposure restrictions preserved (P7-A2-R combined BCG defect, P7-A2-E NOT READY/NOT AUTHORIZED, P4/P5/P6 decisions, locked-test EXPOSED, development CLOSED, ds003768 pilots exposed, NATVIEW/ds006040 restrictions, F3/F4 blocked, ACM MM isolated). STOP after ICME-R2A; no cohort expansion/fMRI preprocessing/replication/model work without separate explicit authorization.**

---

## Historical state (preserved; prior ICME-R0 record below)

Last updated for **ICME-R0 COMPLETE (reviewer-concern and multi-dataset readiness audit only) — decision `ICME_R0_AUDIT_COMPLETE_STOP`; STOP after ICME-R0.** Starting verified base HEAD `d27ff9d96bec94ab5c5f134a6ad65284c7218012` on `codex/t0-transfer` (PR #3), clean worktree; local/remote/PR #3 HEAD matched. Authorized scope was ICME-R0 only: read-only asset inventory; reviewer checklist/precision/denominator/montage/uncertainty reconstruction from committed public-safe P3/P5/P6 artifacts; multi-dataset feasibility arithmetic under actual correction windows; public-safe deliverables and independent verification. No neural payload acquisition/inspection, private outcome access, preprocessing execution, GPU jobs, containers, checkpoints, model fitting/scoring, literature review, manuscript drafting, new NeuroBOLT experiments or ACM MM modifications occurred. Deliverables under `pilot/transfer/icme_r0/`: `ASSET_INVENTORY.md`, `REVIEWER_CHECKLIST.md`, `VERIFIED_EVIDENCE_TABLE.csv`, `DATASET_FEASIBILITY_MATRIX.csv`, `BUDGET_SUPPORT_ARITHMETIC.md`, `RESOURCE_ESTIMATES.md`, `MULTICLARID_TECHNICAL_PREREQUISITES.md`, `icme_r0_verify.py`, `ICME_R0_VERIFICATION_RECEIPT.json` (**205 checks, 0 failures**). Key findings: all 13 reviewer concerns mapped to exact existing evidence/gaps with independent reconstruction of P3 (32 cells negative; I range -0.072832..-0.026640), P5-B1 (primary -0.02318298; 5/5 negative; exact sign-flip 1/32 one-sided, 2/32 two-sided; 26-ch; locked-test EXPOSED), P6-B1 (10 primary contrasts; C2/F1/F2/M1/M2 amended A1 `DISCOVERY_COHORT_SUPPORTED_EXPLORATORY`; 19-ch primary vs separate bridge26/global/PCA; 432 groups; common-reference denominator structure and Holm/sign-flip diagnostics reproduced), P6-C (8 cells, |J|<0.01, 1/8 positive/7/8 negative, seeds not participants, no pretraining-specific benefit), P6-D-A (metric orientation 30/30 primary + 40/40 random, one genuine `M1|C|B720` Pearson disagreement; transductive/UBM sensitivities descriptive). Feasibility recomputed with Protocol V2 AAS `(32,32)` edge=64 (raw EEG), distributed preprocessed MULTI-CLARID edge=0, historical `(4,4)` edge=8 reference only: Charité V661/TR1.94 max **588** minV574 slack87 (S=501 fits; S_dm560 minV633 slack28); MULTI-CLARID V300/TR2.0 preprocessed max **292** minV509 (B1440 N3 FAIL, B720 N3 FIT slack52, B360 FIT, S501 FAIL) and raw+AAS max **228** (B1440 N6/B720 N3 FAIL short12); ds003768 V286/TR2.1 AAS max **214** (B1440 N6/B720 N3 fail short26; pilot realized 115/0/238; TECHNICAL_NO_GO preserved); ATR Prisma V694/TR0.8 AAS max **610** minV585 slack109 (all budgets/S501 fit; duration-matched 1008 s needs 1260 frames FAIL); ATR Verio V222/TR2.5 AAS max **151** (B1440 N9 now FAIL short9; historical 207); ds006040 V190/TR2.0 AAS max **118** (B1440 N9/B720 N6/B360 N3 now FAIL; NO-GO/16-of-28 ACM MM exposure preserved); NATVIEW excluded 0/22. Asset inventory records physically present NeuroBOLT shared release 28 GB (22/29 total; 12/15 training usable; dev CLOSED; locked-test EXPOSED), ds003768 pilot 1.3 GB, NATVIEW 4.6 GB, LEMON 991 MB EEG-only, `.work/runs` ~72 GB, `.work/env` ~13 GB; checkpoints present CBraMod/LaBraM/UBM/Brain-OF, F3/F4 blocked; fMRIPrep container/FSL/ANTs/FreeSurfer absent and FreeSurfer license ABSENT/UNREADABLE (contents not printed). MULTI-CLARID is metadata-feasible reduced-budget/reduced-support distributed-preprocessed track only; real-data eligibility **UNVERIFIED**; Charité access/DUA pending; ATR application/noncommercial pending; no external validation result exists. Resources: CPU-only, verifier ~0.5 CPU-s/~90 MB RSS, conservative session <1 CPU-h (cap ≤8), 0 GPU, 0 downloads/payload/outcomes/fitting/checkpoints, new storage <1 MB (cap ≤2 GB). **Historic decisions/frozen artifacts/exposure restrictions preserved; combined AAS+`ssp_rank2` BCG fixed-projector defect remains unresolved; P7-A2-E and all further work NOT AUTHORIZED. STOP after ICME-R0.**

---

## Historical state (preserved; prior P7-A2-R record below)

Last updated for **P7-A2-R COMPLETE (verification/closeout) — revised decision `P7A2R_METHODOLOGY_PARTIALLY_QUALIFIED_COMBINED_BCG_INSUFFICIENT_EVIDENCE_TECHNICAL_PILOT_NOT_READY`; STOP after P7-A2-R.** Starting base HEAD `8889d442a5636c0a02ce8e193f5b3aba2221bcb6` on `codex/t0-transfer` (PR #3). Starting worktree clean. Resumed unfinished P7-A2-R worktree only for verification/documentation/governance/closeout; no new experiments, no held-out rerun, no fixture generation, no frozen code/config/result changes. All frozen P7-A2-R hashes verified against `P7A2R_FREEZE_MANIFEST.json`; historical P7-A2-P (21 deliverables), P7-R0 (10), P7-A1a (10 frozen) unchanged. **Methodology:** gradient-only Protocol V2 AAS `(32,32)` **A. METHODOLOGY_SYNTHETICALLY_QUALIFIED** (MNE 1.13.2 AAS formula/template/linearity verified; dev selected 32x32; full neural-preservation suite 7/7 standard held-out fixtures + native subset 1/1 + fresh frequency check PASS; historical `(4,4)` fails 9/10 gating held-out records). **Independent substantive defect:** combined AAS+`ssp_rank2` BCG qualification runs artifact-only and mixture conditions separately, re-estimating SSP projectors (`compute_proj_ecg`) per condition; paired difference `O_M−O_A=P_M G N+(P_M−P_A)G A` is full-pipeline incremental effect confounded by projector adaptation/artifact leakage, not fixed-projector isolated neural transfer; no projector matrices/fixed-projector control stored. Combined neural-preservation/overlap neural metrics are **D. INSUFFICIENT_EVIDENCE** and require repair/reanalysis; combined artifact/QRS/BCG suppression gates remain valid and pass (nonoverlap matched 0.0150, INPS 274.3; overlap matched 0.0172, INPS 283.6). **10/10 frozen gate records are not 10/10 full neural preservation:** 7/7 full neural-suite standard + 1/1 native partial subset (frequency/bandpower/transient gates excluded by native mode) + 1/1 combined nonoverlap artifact/partial-confounded neural + 1/1 combined overlap artifact-only/no neural gates (α power 0.5803, slope 0.7621; V2 frozen report-only adverse flag uses narrowband power ratio `<0.75`, flag true; historical P7-A2-P amplitude-slope `<0.75` was 0.754/false). **Limitations preserved:** exact TR-harmonic null space (16/TR=8.2474 Hz carrier α NB power 0.0313, slope 0.0371, covariance error 0.9665); severe nonstationarity stress temporal residual 0.2285>0.20 though template residual 0.0044; neural/BCG spatial overlap attenuation risk; synthetic-to-real generalization unresolved/not claimed; EBRAINS restricted access/account/DUA/CC BY-SA/license, exposure confirmation, FreeSurfer license, fMRIPrep/SDC/slice-timing/dummy metadata and revised resource caps remain independently blocked/unverified; P7-A2-E NOT READY/NOT AUTHORIZED. **Support arithmetic:** `(32,32)` 64-TR edge loss, history ceil(16/1.94)=9; V661 max support 588, min V for S=501 **574**, slack 87; first/last valid 41/628; duration-matched S_dm=560 min V=633 (slack 28); historical `(4,4)` max 644/min V 518. **Independent verification:** `p7a2r_verify.py` / `P7A2R_VERIFICATION_RECEIPT.json`; 697 checks, 1 substantive failure (combined projector isolation), independence/arithmetic checks passed true (`artifact_integrity_and_recomputation_passed=true`), `verification_passed=false` due preserved substantive defect; all held-out decisions recomputed from stored numerical metrics; public-safety clean; freeze ordering evidence hashes+script pre-generation check+observed mtimes (freeze 15:01 before held-out results 15:02; not cryptographic). **STOP after P7-A2-R closeout; P7-A2-E remains unauthorized.**

---

## Historical state (preserved; prior P7-A2-P record below)

Last updated for **P7-A2-P COMPLETE — decision `P7A2P_NOT_READY_FOR_PILOT_REVIEW_ACCESS_METHODOLOGY_RESOURCE_BLOCKERS`; Charité EBRAINS access/independence audit, source/implementation audit, prospective preprocessing protocol and synthetic fixtures, synthetic qualification, statistical design/operating-characteristic simulations, frozen proposed pilot config, resource/acquisition plan and independently verified closeout completed; STOP after P7-A2-P; P7-A2-E, external acquisition/replication, fallback datasets and new NeuroBOLT experiments remain NOT AUTHORIZED.** P7-R0 is accepted as complete; starting verified HEAD `b98b2d03cd1c953f1fcbe4be7838a8cb2037b670` on `codex/t0-transfer` (PR #3), clean worktree. P7-A2-P used public metadata, publications, official docs/source, EBRAINS terms/DUA docs and synthetic fixtures only; zero neural payloads, private historical data, container downloads, credentials, checkpoints, GPU, model fitting/scoring, shared-environment or ACM MM modifications. Readiness gates: **access FAILED/BLOCKED_ON_RESEARCHER_ACTION** (EBRAINS instance `restricted access`; account + Terms/Access Policy/DUA v1.0 + restricted-access approval required; no existing authorized access; selective 3-participant download unverified; if only full dataset ~50–70+GB inferred exceeds 8GB cap → STOP; license CC BY-SA 4.0; exposure/pretraining formal confirmation pending; CBraMod TUEG-only and LaBraM ~20-dataset disclosures show no documented Charité mention; UBM unknown). **methodology FAILED/BLOCKED** (frozen v1 gradient AAS window=(4,4) at TR1.94 passes residual ≤0.10 [0.0049–0.0338] but fails symmetric neural preservation: combined neural retention 1.151–1.175, alpha component 1.185–1.194 vs 0.95–1.05; development-only AAS window (8,8) yields alpha 1.029/residual 0.0158 suggesting prospective remedy requiring versioned Protocol v2 + fresh independent held-out fixtures + adjusted edge support `V−16−ceil(16/TR)`→636 max/526 min; no post-held-out tuning). BCG comparison: only `ssp_rank2` passes all 7 held-out non-overlap synthetic hard gates (worst matched residual 0.282, worst INPS 5.59, non-overlap neural ≥0.963) with overlap fixture alpha retention 0.754 (24.6% attenuation risk); OBS ranks1/2/4, SSP rank1/3, ICA top1/top2 fail artifact or neural criteria; no CWL channels; synthetic pass is not real-data validity and no method selected solely on synthetic pass. **implementation PASS (synthetic harness)** (alignment/five-dummy/sync 9/9, resampling, EOG, channel QC, QRS/refractory, contamination/support TR1.94 all pass; gradient failure is method not code; independent verifier PASS 252 checks/0 failures). **statistics PASS_WITH_DOCUMENTED_LIMITATIONS** (Design A preserved B1440 N3/N6/N9=480/240/160 S=501 C1/C2/CBraMod/LaBraM G/I/common-ref NMSE/shared manifests/participant-disjoint; observation-count primary vs duration-matched sensitivity B_dm=1566 frames 522/261/174 S_dm=560 minV577; P7-R0 exact MDD verified, exact-t Holm m=3 multiplier ~1.079 vs P7-R0 ~1.06 normal-approx inconsistency corrected; complete rule simulated incl |I|≥0.01/≥75% negative/95%CI/Holm p≤0.05 m=3: global-null FWER~0.045, low power at 0.01 [n12 sd.0375 per-contrast .096/family .25; n20 .099/.265], at .03 n12 .651/.941; hierarchical core-SD coverage 0.864/0.687/0.529 for core SD .01/.02/.03 at n12 → claims conditional on frozen training core only; attrition N47 p=.4 P(≥20)=.414, p=.5=.879, pilot 3/3 lower bound only .368/.292; deterministic pilot/role/reserve/exclusion rules and matched-random-encoder claim rules frozen; thresholds not weakened). **resources FAILED/BLOCKED/UNVERIFIED** (fMRIPrep 23.0.1 commit `cb0a0e097831cd4ba45408307235fd863507340f`, container digest `sha256:88c8f2d8cb388b6062249b8834b2300883c14b94d8065e015bcdeabdf0d8f9a2`, registry size 3,680,911,050B, not downloaded; FreeSurfer license required; original 40GB/150 CPU-h not assumed sufficient; revised proposed caps payload ≤8GB, source/container ≤15GB, storage ≤100GB, CPU ≤300 CPU-h, RAM ≤30GB, GPU 0, checkpoints 0; SDC/slice-timing/dummy decisions unresolved pending payload metadata). Deliverables under `pilot/transfer/p7/p7a2p/`: `P7A2P_ACCESS_INDEPENDENCE_AUDIT.md`, `P7A2P_SOURCE_IMPLEMENTATION_AUDIT.md`, `P7A2P_PREPROCESSING_PROTOCOL.md`, `P7A2P_SYNTHETIC_FIXTURES_SPEC.md`, `P7A2P_SYNTHETIC_QUALIFICATION_REPORT.md`, `P7A2P_STATISTICAL_DESIGN_AND_OC.md`, `P7A2P_FROZEN_PILOT_CONFIG.json`, `P7A2P_RESOURCE_AND_ACQUISITION_PLAN.md`, `P7A2P_SOURCE_MANIFEST.json`, `P7A2P_SCIENTIFIC_DECISION.md`, `P7A2P_NEXT_STAGE_PROPOSAL.md`, `P7A2P_VERIFICATION_RECEIPT.json`, results JSONs, scripts. Preserve P7-R0, P7-A1a `TECHNICAL_NO_GO`, P4/P6 decisions, exposure restrictions, frozen artifacts, development CLOSED, former locked-test EXPOSED/unavailable, ACM MM isolation, F3/F4 blockers. **STOP after P7-A2-P; P7-A2-E remains NOT AUTHORIZED; researcher must resolve access/DUA/selective download, versioned methodology remediation, and resource/FreeSurfer/license/caps before separately authorizing P7-A2-E.**

Prior record preserved (P7-R0 complete): **P7-R0 COMPLETE — decision `P7R0_COMPLETE_DIFFERENT_DATASET_QUALIFICATION_RECOMMENDED`; external replication feasibility recovery, source-driven forensic audit of P7-A1a failures, refreshed external dataset search, replication-design/statistical feasibility assessment and separately authorizable next-stage protocol completed; STOP after P7-R0; P7-A2/P7-A1b/external acquisition/replication remain NOT AUTHORIZED.** P6-D-A is accepted as complete and independently verified with its bounded descriptive-only claim boundaries preserved. Starting verified HEAD `f9c0bbe968837a76087ec8e63500b41039236ed5` on `codex/t0-transfer` (PR #3); local/remote/PR state matched and worktree clean at task start. P7-R0 used public metadata, publications, documentation, official MNE-Python 1.13.2 source code, public-safe historical records and synthetic fixtures only; zero neural payload downloads, private payload access, GPU jobs, checkpoints, model extraction/fitting/scoring, shared-environment edits or ACM MM modifications. Deliverables under `pilot/transfer/p7/p7r0/`: `P7R0_TECHNICAL_AUDIT.md`, `P7R0_SOURCE_MANIFEST.json`, `P7R0_DATASET_MATRIX.csv`, `P7R0_REPLICATION_DESIGN.md`, `P7R0_STATISTICAL_FEASIBILITY.md`, `P7R0_VERIFICATION_RECEIPT.json`, `P7R0_SCIENTIFIC_DECISION.md`, `P7R0_NEXT_STAGE_PROPOSAL.md`, `P7R0_SYNTHETIC_AUDIT_RESULTS.json`, `p7r0_synthetic_audit.py`, `p7r0_verify.py`; independent verifier PASS (166 checks/0 failures) confirming implementation/arithmetic/hash/synthetic/report/public-safety consistency only. Audit preserves P7-A1a `TECHNICAL_NO_GO` and historical thresholds/decisions; confirms cardiac metric/estimator domain mismatch (broadband [-0.4,0.6] s vs 1–35 Hz [-0.2,0.4] s), rank-1 SSP structural requirement explained variance ≥0.91, INPS non-equivalence to template-RMS ratio, PCA-OBS genuine narrowband neural-loss risk, required-19 flatline class-4/5, contiguous-support arithmetic correction (`V−8−ceil(16/TR)` → ds003768 max 270 frames, not 278/283–286) and 14-frame exclusion per isolated outlier, QRS boundary/refractory limitation, unexecuted fMRIPrep/SDC target feasibility, and synthetic-fixture realism limits; independent MNE 1.13.2 synthetic probes preserved. Refreshed search ranked metadata-level candidates: (1) EBRAINS Charité 50-subject simultaneous resting EEG-fMRI (`10.25493/rsfp-ps6`; 50 participants, 22-min rest, TR 1.94 s, 666→661 volumes, raw 61-ch EEG+ECG/EOG 5 kHz, fits 501-support and B1440/N3 exact/duration-matched; access/DUA CC BY-SA gate), (2) ATR CWL 39 (`atr-EfP-2025`; Prisma 697 vol TR0.8 s fits 501-support/exact observation-count B1440/N3, duration-matched fails; application/noncommercial gate), (3) MULTI-CLARID `ds005795` (34 participants, CC0 direct, 300 vol TR2.0 s, max 284 frames; B720/B360 only, preprocessed 500 Hz track), (4) `ds003768` (33, max 270, pilot technical NO-GO; remediation only if separately authorized), (5) `ds007216` conditional quasi-rest; excludes Gallego/NIMH/7T/NATVIEW/ds006040/OSF dvmrb etc. with explicit reasons. Recommended exactly one primary next action: **Option 2 — Proceed to a different dataset's technical qualification**, proposed as separately authorizable P7-A2 bounded access/metadata/payload technical qualification for EBRAINS Charité 50 (Gate 0 access/license/exposure/pretraining-overlap clearance before payload; 3 deterministic metadata-selected technical-pilot participants; payload ≤8 GB, source/container ≤15 GB, storage ≤40 GB, CPU ≤150 core-hours, GPU 0, checkpoints 0; synthetic realistic multi-rank/neural-preservation qualification before real processing; S=501 contiguous support gate; task-local pinned fMRIPrep feasibility; strict STOP conditions; fallback ATR/MULTI-CLARID/ds003768/task routes require separate authorization and never start automatically). Preserve P4-B1 blocked/P4-R NATVIEW infeasible/P4-S0 NO-GO, P7-A0, P7-A1a `TECHNICAL_NO_GO`, P6-B1/C/D-A claim boundaries, development CLOSED, former locked-test EXPOSED/unavailable, ACM MM isolation, F3/F4 blockers, UBM/Brain-OF limitations and all historical frozen artifacts; STOP after P7-R0; do not begin P7-A2/P7-A1b, external acquisition, real-data qualification, replication execution or additional NeuroBOLT experiments without separate researcher authorization.

Prior record preserved (P6-D-A complete): **P6-D-A COMPLETE — decision `P6DA_FULL_COMPLETE_INDEPENDENTLY_VERIFIED`; amended P6-D mechanistic/normalization-sensitivity investigation executed under Option A amendments A1–A3, independently replayed PASS, synthesized and closed out; STOP after P6-D; P7 remains NOT AUTHORIZED.** Starting commit `501adece87235b2cb7142eccfbb0ffb8ee192c66`; frozen config SHA-256 `ffae21913da637da48822d0f45faf3dc9c1819b22f17b94f7e6f492c9247706b`; pre-access freeze SHA-256 `c6773f6c89345dce568c6c4963aa4e7023e28ff31ec45afb06c7260a4d482a63`. Synthetic verification PASS 27/0 and real-data CPU/GPU smoke qualification PASS 18/0; the original frozen historical-cache UBM tolerance (`atol=1e-4`, `rtol=1e-3`) was retained without relaxation, with exact `0.0` manual-vs-cached, fresh-official-vs-cached and manual-vs-fresh-official parity after using official Processor positions and official-domain float64 filtered bases. Task-1 diagnostics v3 + independent replay PASS (`TASK1_INDEPENDENT_REPLAY_PASS`, 307,477 numeric checks/0 failures): 16 representations; interior excludes all four boundary values; arm-specific denominators reconciled (primary 432/arm × A/H/C = 1,296; random 192/arm × A/C = 384); complete fit-geometry, standardization, cross-participant covariance/subspace, decomposition/universe-draw, prediction-target covariance and autocorrelation/ESS diagnostics. Task-2 production: `4,320` scan-specific `transductive_full501` Ridge models (24 condition groups; held-scan-only 501-frame feature scaling, no held-target access, non-deployable retrospective diagnostic) + `192` allocation-specific UBM alternative-scaler outer models (4 groups; official per-channel RobustScaler on exact per-source-scan deduplicated allocated-training-window sample unions; official preprocessing/positions/clip±20/two 8-s halves/checkpoint/bf16/batch_frames=8 preserved; non-primary/non-deployable training-only scaler sensitivity) = `4,512` outer models / `28` condition groups; scoring decomposition closure max abs `1.33e-15`. Independent complete-matrix replay PASS (`INDEPENDENT_REPLAY_PASS`): all 4,512 records independently re-fit with own loaders/fitter/scorer/analysis; transductive prediction abs `1.49e-8`/rel `6.41e-7`, coef `2.04e-16`, intercept `3.55e-15`; UBM refit/scaler provenance exact `0.0`; 28-group scoring metric/diagnostic parity exact `0.0`; analysis max abs `3.33e-16`; Task-1 recomputation 307,477 checks. Descriptive-only findings (no confirmatory/FWER/causal/external claim): primary/random interaction patterns preserved and reported jointly with absolute performance/decomposition/α-df/boundary/ESS/covariance/weak-prediction diagnostics; metric-orientation audit finds oriented R² agreement 30/30 primary and 40/40 random, oriented Pearson agreement 29/30 primary (single genuine oriented disagreement `M1|C|B720`) and 40/40 random, not a false LaBraM F2 metric-disagreement claim; transductive NMSE changes are heterogeneous (1/24 negative; mean `+0.00792`; C1 reference itself shifts with |ΔG_ref_C1| up to `0.01036`), so no uniform improvement or reference-free causal claim; UBM alternative NMSE changes are small positive across four groups (mean `+0.000732`), with mixed-sign M1 interaction delta by budget (`+0.000564` B1440, `-0.000563` B720) and official full-record preprocessing unchanged; F1 CBraMod pretraining-specific benefit remains not established, no M1/M2 pretraining-specific claim, and all negative/contradictory/random-seed results are reported without rescue. Final closeout PASS (`P6DA_FINAL_EXECUTION_RECEIPT.json`: 47 checks/0 failures, fresh contract tests 5/5, 17 deliverables verified, public-safety scan 58 files clean); cumulative resources CPU `5.475769`/24 core-h, A6000 GPU `1.484734`/3 GPU-h (max one concurrent; max GPU job `1,286.1 s` ≤30 min), private storage `8,026,677,721`/20,000,000,000 B; 45 ledger events including 9 failed attempts/cancellations; zero downloads/new checkpoints/neural training/shared-env edits/ACM MM modifications. Versioned repairs 001–009 preserved freeze-bound originals byte-identically (`P6DA_REPAIR_RECORD.md`); private arrays/predictions/targets/identifiers/logs remain outside Git. Preserve P6-B1/P6-C/historical artifacts byte-identically, development CLOSED, former locked-test EXPOSED/unavailable, ACM MM isolation, F3/F4 blockers, UBM/Brain-OF limitations, P7-A1a `TECHNICAL_NO_GO`; external-replication proposal issued only as NOT AUTHORIZED/NOT EXECUTED; **STOP after P6-D; P7 remains NOT AUTHORIZED.**

Prior record preserved (P6-D-A amendment A1–A3 authorization): Last updated for **P6-D-A VERSIONED AMENDMENT A1–A3 AUTHORIZED AND EXECUTION RESOLVED — Option A accepted after `P6D_BLOCKED_FEASIBILITY_BEFORE_REAL_DATA_EXECUTION`; complete mechanistic P6-D investigation authorized under explicit methodological clarifications and revised cumulative caps.** Amendment A1: scan-specific transductive_full501 normalization (each 4,320 scan-specific outer models estimates per-feature mean/scale independently from that held scan's 501 support frames, transforms allocated training features and that scan with the same scaler, refits Ridge at original frozen Arm A alpha, predicts only that scan, preserves scan/participant/draw aggregation, no held-target access during scaling/fitting, explicitly non-deployable/transductive). Amendment A2: 192 allocation-specific UBM alternative-scaler outer models; official per-channel RobustScaler fit on the deduplicated union of post-filtering/post-resampling sample indices covered by allocated training windows separately per source scan, counting each physical sample once with no overlap duplication/unallocated gaps/held/unallocated samples; preserves official preprocessing, median/IQR/zero-scale, clip ±20, two 8-s halves, channel/position contracts, checkpoint, batch_frames=8 and bf16 precision; applied to allocated training and held evaluation windows; readout/scoring contract preserved; training-only scaler access distinguished from full-record preprocessing. Amendment A3: recalculated exact counts/resources accounting for 568,080 UBM support frames, 1,136,160 half-window encodes, 3,490,283,520 B raw allocation-specific feature storage, all prior profiling/failed attempts/verification and peak storage. Revised cumulative caps: CPU ≤24 allocated core-hours; A6000 GPU ≤3 GPU-hours; maximum one concurrent GPU, each GPU job ≤30 minutes; peak new P6-D private storage ≤20,000,000,000 B; zero new downloads, checkpoints, neural training or shared-environment edits; all failed/cancelled attempts and verification counted. Fresh versioned P6-D-A config/amendment/preaccess freeze/source-and-implementation audit/feasibility verification before real-data access; synthetic contract tests and representative real-data smoke qualification before scaling; complete Task 1 diagnostics, amended Task 2 interventions with independent complete-matrix replay, Task 3 synthesis, external-replication proposal, public-safe closeout/governance/commit/push. Preserve P6-B1/P6-C/historical freezes byte-identically; development CLOSED, former locked-test EXPOSED/unavailable, ACM MM isolated, F3/F4 blockers, UBM/Brain-OF limitations, P7-A1a `TECHNICAL_NO_GO`; private arrays/predictions/targets/identifiers/logs outside Git. **STOP after P6-D; P7 remains NOT AUTHORIZED.** Prior blocker record preserved below.

Prior record preserved (P6-D Task-0 feasibility blocked): Last updated for **P6-D TASK 0 FEASIBILITY BLOCKED BEFORE REAL-DATA EXECUTION — decision `P6D_BLOCKED_FEASIBILITY_BEFORE_REAL_DATA_EXECUTION`; explicit researcher P6-D authorization accepted `P6C_FULL_COMPLETE_INDEPENDENTLY_VERIFIED` and restored the original amended P6-B0/P6-B0-A mechanistic scope (latest analysis-only P6-C proposal rejected as insufficient), but mandatory pre-real-data feasibility verification found the literal recovered protocol cannot fit the authorized P6-D A6000 GPU ≤1 GPU-hour cap and has unresolved implementation contracts.** Task 0 recovered scope, official UBM normalization/implementation audit, synthetic throughput profiling, frozen recovered-scope resource/verification requirements and blocker reports are under `pilot/transfer/p6/p6d/`; synthetic-only P6-D usage CPU `0.048611`/12 core-h, A6000 GPU `0.028611`/1 GPU-h, private storage `~10 KB`/10 GB; zero real-data P6-D extraction/target decode/fitting/scoring/intervention execution, zero pre-access freeze, zero downloads/checkpoints/neural training/shared-environment edits/ACM MM modifications. Blockers: (1) literal 192-allocation `UBM_fullrecord_vs_training_scaler` extraction requires 568,080 support frames / 1,136,160 official UBM 8-s half-window encodes; synthetic official A6000 benchmark 136.2–143.1 frames/s gives forward-only 66.2–69.5 min (1.10–1.16 GPU-hours) before model load/preprocessing/scaler/IO, exceeding 1 GPU-hour cap; (2) literal per-allocation feature storage for independent replay is 3,490,283,520 B vs frozen 46,172,160 B planning line; (3) transductive_full501 multi-scan pooling contract unresolved (per-scan scaler implies 4,320 refits/models vs frozen 1,152; one model per allocation requires unspecified aggregation of 4/4/4/3 outer-held scans); (4) exact UBM allocated-segment sample definition unresolved. No methodology was silently changed; **stop before real-data access pending explicit researcher decision on protocol clarification/reduced scope and/or increased GPU/storage caps; P7 remains NOT AUTHORIZED.** Preserve P6-B1/P6-C and historical artifacts byte-identically, development CLOSED, former locked-test EXPOSED/unavailable, ACM MM isolation, F3/F4 blockers, UBM/Brain-OF limitations, P7-A1a `TECHNICAL_NO_GO`.

Prior record preserved (P6-D restored-scope authorization): Last updated for **P6-D RESTORED AMENDED MECHANISTIC AND NORMALIZATION-SENSITIVITY INVESTIGATION AUTHORIZED (Tasks 0–3) — explicit researcher authorization after accepting `P6C_FULL_COMPLETE_INDEPENDENTLY_VERIFIED`; the latest P6-C P6-D proposal (analysis/documentation only) is insufficient and the original amended P6-B0/P6-B0-A mechanistic scope is restored: Task 0 scope recovery/frozen implementation-estimands-diagnostics-resource ledger-independent verification contract before real-data access; Task 1 prespecified representation-geometry/readout diagnostics on verified P6-B1/P6-C caches/artifacts comparing conventional, pretrained and available architecture-matched random representations; Task 2 frozen normalization interventions exactly 1,152 `transductive_full501` non-deployable fixed-α outer refits + 192 qualified `UBM_fullrecord_vs_training_scaler` outer refits = 1,344 outer fits total (calib64_disjoint removed entirely, no 52-frame substitute), with synthetic verification, representative real-data smoke qualification and independent complete-matrix replay; Task 3 descriptive scientific synthesis addressing geometry/shift/redundancy/readout/normalization without confirmatory/causal/external/post-hoc rescue.** Separate cumulative P6-D caps: CPU ≤12 allocated core-hours; A6000 GPU ≤1 GPU-hour (max one concurrent GPU); peak new P6-D private storage ≤10,000,000,000 B; zero new payload/checkpoint/source/dependency downloads; zero neural training/fine-tuning; zero shared-environment edits; zero ACM MM modifications; all failed/cancelled attempts and verification counted. **STOP after P6-D; P7 remains unauthorized.** Fresh P6-D config/protocol/implementation/source-and-normalization audit/resource ledger/verification requirements and pre-access freeze must be created before real-data access; feasibility and official UBM normalization/training-only alternative implementation must be verified before real-data execution; stop if recovered frozen methodology requires substantive changes, unresolved implementation contracts or increased resources. Preserve all P6-B1/P6-C and historical artifacts byte-identically; development CLOSED, former locked-test EXPOSED/unavailable, ACM MM isolation, F3/F4 blockers, UBM/Brain-OF limitations, P7-A1a `TECHNICAL_NO_GO`; private arrays/predictions/targets/identifiers/logs outside Git. Deliver public-safe artifacts under `pilot/transfer/p6/p6d/`: frozen config, source/implementation audit, geometry results, intervention results, independent verification, resource ledger, scientific decision and external-replication proposal; update governance/registries; commit/push verified public-safe artifacts, verify local/remote/PR #3 head and clean worktree; **STOP after P6-D; do not execute P7.**

Prior record preserved (P6-C completion): Last updated for **P6-C BOUNDED ARCHITECTURE-MATCHED PRETRAINING CONTROLS COMPLETE (Tasks 0–4) — decision `P6C_FULL_COMPLETE_INDEPENDENTLY_VERIFIED`; explicit researcher P6-C authorization executed within separate cumulative caps CPU `5.316056`/12 allocated core-hours, A6000 GPU `0.180510`/4 GPU-hours (max one concurrent, every GPU job ≤30 min), peak new P6-C private storage `3,755,947,039`/10,000,000,000 B, zero new payload/checkpoint/source/dependency downloads, zero new checkpoints, zero neural training/fine-tuning, zero shared-environment edits and zero ACM MM modifications; all failed/cancelled attempts and verification included (22 resource events).** Fresh P6-C config (`8b756135…`) and pre-access freeze (`3e5f8d7d…`, created before real-data access) bound all P6-C code, source/seed/initialization/role/resource/tolerance contracts, Task-1 synthetic qualification PASS (90 checks/0 failures; independent verification PASS 328 checks/0 failures after post-repair refresh), 150 target-free random feature caches (10 encoders ×15 training-role scans, 241,160,700 B; independent cache verification PASS 1,787 checks/0 failures; repeats 0; fresh raw geometry target-free), representative readout pilot PASS 40/40 exact alphas across 4 representative allocations / 10 encoders / Arms A,C (80 outer configurations / 120 inner fold partitions / 1,640 solves-or-equivalent; sklearn/prediction/metric parity PASS), exact frozen random matrix executed **3,840 outer fits / 5,760 inner partitions / 78,720 Ridge solves-or-equivalent** (artifacts 1,647,329,280 B; predictions 1,846,886,400 B), reused P6-B1 F1_ordered/F2_ordered pretrained results read-only only after P6-B1 hash/identity/denominator/rescoring checks (16 condition groups; 768 pretrained subset predictions independently re-scored), production scoring of all 96 condition groups (80 random +16 reused) with evaluator-only common-reference denominators and required metrics/decomposition/alpha/df/constant-weak diagnostics, independent complete-matrix replay PASS **`INDEPENDENT_REPLAY_PASS`** (3,840 records re-fit with own loaders/fitter/scorer/analysis; exact 0 record/scoring/analysis parity maxima; Arm C target rel `6.17e-16`; 1,920/1,920 Arm A selected alphas exact; reused P6-B1 subset metrics/diagnostics parity 0), and final closeout PASS 61 checks/0 failures / fresh contract tests 5/5 (`P6C_FULL_COMPLETE_INDEPENDENTLY_VERIFIED`). Scientific results are bounded descriptive F1/F2 discovery-cohort fully-random-downstream pretraining controls: across 8 architecture×budget×arm cells J mean was positive in 1/8 and negative in 7/8, all |J mean| < 0.01, participant values mixed-sign 8/8, per-seed J_seed means not uniformly same-sign in 6/8; all seeds, null and contradictory findings reported without rescue in `pilot/transfer/p6/p6c/P6C_SCIENTIFIC_RESULTS.json` and `P6C_SCIENTIFIC_DECISION.md`. Preserve all P6-B1 and historical artifacts byte-identically; development CLOSED, former locked-test EXPOSED/unavailable, ACM MM isolated, F3/F4 blockers, UBM/Brain-OF limitations, P7-A1a `TECHNICAL_NO_GO`; private arrays/predictions/targets/identifiers/logs outside Git. **STOP after P6-C; P6-D/P7 remain NOT AUTHORIZED (bounded P6-D proposal recorded, not executed).**

Prior record preserved (P6-C bounded execution authorization): Last updated for **P6-C BOUNDED ARCHITECTURE-MATCHED PRETRAINING CONTROLS AUTHORIZED (Tasks 0–4) — explicit researcher authorization accepted after verified P6-B1 full completion (`P6B1_FULL_COMPLETE_INDEPENDENTLY_VERIFIED`); scope strictly limited to F1 CBraMod and F2 LaBraM x five seeds [11,23,47,89,137] fully random downstream encoders on the existing 12-participant/15-training-scan NeuroBOLT discovery cohort; fixed matrix B1440/B720, N3/N9, 4 outer folds ×12 draws, Arm A extended grid + Arm C fixed df rho=0.01, 10 random encoders, exact 3,840 outer fits / 5,760 inner partitions / 78,720 Ridge solves or equivalent; separate cumulative P6-C caps CPU ≤12 allocated core-hours, A6000 GPU ≤4 GPU-hours (max one concurrent, jobs ≤30 min), peak new P6-C private storage ≤10,000,000,000 B, zero new payload/checkpoint/source/dependency downloads, zero neural training/fine-tuning or shared-environment edits; all failed attempts and independent verification counted; STOP after P6-C; P6-D/P7 remain NOT AUTHORIZED.** Fresh P6-C config/source-initialization-role-protocol freeze and preaccess freeze must be created before real-data access; P6-C must pass synthetic/initialization/independent verification before accessing real data, independently verify complete random caches before fitting, reuse verified P6-B1 pretrained caches/results only after exact identity/allocation checks, run representative extraction/readout qualification before scaling, execute the exact frozen matrix, independently replay the complete matrix before scientific interpretation, report all seeds/null/contradictory findings without seed selection or n-inflation, and produce bounded decision plus P6-D proposal (not executed). Preserve all P6-B1 and historical artifacts byte-identically; development CLOSED, former locked-test EXPOSED/unavailable, ACM MM isolation, F3/F4 blockers, UBM/Brain-OF limitations, P7-A1a `TECHNICAL_NO_GO`; private arrays/predictions/targets/identifiers/logs outside Git. **STOP after P6-C; do not execute P6-D/P7.**

Prior record preserved (P6-B1 full completion): Last updated for **P6-B1 FULL SCIENTIFIC EXECUTION COMPLETE (Tasks 0–4) —
decision `P6B1_FULL_COMPLETE_INDEPENDENTLY_VERIFIED`; full amended frozen
scientific matrix 20,736 outer fit configurations / 34,992 inner fit partitions
/ 475,632 Ridge solves-or-equivalent over unchanged 432 allocations and 100
inner partitions independently replayed PASS (`INDEPENDENT_REPLAY_PASS`; 19
check categories / 0 failures; exact `0` production-vs-independent-replay
maxima for scaler, coefficients, intercepts, selection curves, predictors,
PCA components/explained variance, metrics, ROI metrics and aggregation; Arm C
fixed-df target relative error max `6.17e-16`); full cache verification PASS
(`FULL_CACHE_VERIFICATION_PASS`, 1830 checks / 0 failures; 60 files /
316,064,280 B; repeats `0`; independent historical 26ch parity zero failing
elements); representative larger-budget/N6/N9 pilot PASS
(`FULL_PILOT_VERIFICATION_PASS`, 108/108 exact selected alphas, 192 outer
configurations, 324 inner fold partitions, 0 failures); amended A1 exploratory
per-representation labels `DISCOVERY_COHORT_SUPPORTED_EXPLORATORY` for C2, F1,
F2, M1, M2 with explicit limitations (M1 Arm C fixed effective df does not meet
criteria: I(1440) -0.00562, 7/12 negative, fold mean +0.0119; M1 and M2
substantial upper-alpha-boundary saturation; global/native Arm A pooling
attenuates interactions toward zero; M2 absolute NMSE exceeds 1 in every
primary Arm A condition; bundled representation-family pipelines only, no
confirmatory/FWER/causal/external/pretraining-specific claim); all 10 primary
contrasts, all supporting/control results and negative findings reported
without rescue; sign-flip/Holm retained only as assumption-conditional
exploratory diagnostics. Cumulative resource usage including prior smoke,
failed scoring attempt 1 and all verification/closeout events: CPU
`16.183989` / 24 allocated core-hours, A6000 GPU `0.285485` / 6 GPU-hours
(max one concurrent, each GPU job ≤30 min), private full storage
`20,014,859,469` B plus preserved smoke storage `125,149,372` B (total
≈20.14 GB ≤40,000,000,000 B cap); zero downloads/new checkpoints/neural
training/shared-env edits/ACM MM changes. Versioned repairs: original
freeze-bound `p6b1_full_score.py` and `p6b1_full_replay.py` preserved
byte-identically; repaired `p6b1_full_score_v2.py` (moved artifact byte-
coverage completeness check outside per-record loop after failed scoring
attempt 1; no outputs written; 58 s / 0.016111 core-h counted) and
`p6b1_full_replay_v2.py` (preflight hash-key lookup fixed before replay
submission; no job/resource consumed) passed regression 11/0 plus fresh
contract 13/13 and synthetic 190/0 tests; `P6B1_FULL_REPAIR_RECEIPT.json`
records scope unchanged. Public-safe config/freeze/reports/receipts/results/
proposal under `pilot/transfer/p6/p6b1/`; starting verified commit
`bee91aeaa7e256851127a02051bd0956c0e09bf9` on `codex/t0-transfer` (PR #3).
Preserve all historical artifacts, development CLOSED, former locked-test
EXPOSED/unavailable, ACM MM isolation, F3/F4 blockers, P7-A1a
`TECHNICAL_NO_GO`, and private arrays/predictions/targets/identifiers/logs
outside Git. **STOP after full P6-B1; P6-C/P6-D/P7 and all subsequent stages
NOT AUTHORIZED.**

Prior record preserved (full P6-B1 authorization recorded before full real-data access): Last updated for **P6-B1 FULL SCIENTIFIC EXECUTION AUTHORIZED (Tasks 0–4) —
researcher explicit authorization accepted after verified `SMOKE_GATE_PASS`
(662 checks / 0 failures), implementation PASS (56/0; tests 13/13), capped at
cumulative CPU ≤24 allocated core-hours, A6000 GPU ≤6 GPU-hours (max one
concurrent, ≤30 min/GPU job), peak private storage ≤40,000,000,000 B, zero
downloads/checkpoints/neural training/shared-env edits/ACM MM changes; all prior
smoke/failed/replay usage counted; STOP after full P6-B1; P6-C/P6-D/P7 remain
NOT AUTHORIZED.** This transition was recorded in this authoritative file
before any full real-data extraction/fitting/scoring. Full P6-B1 scope: fresh
full-run pre-access freeze; complete 15-training-role-scan caches for six 19ch
primary families, supporting global/native variants and separate historical
26ch bridge C1/C2/F1/F2 (extraction target-free, independently verified before
fitting); exact amended frozen matrix of 20,736 outer fits / 34,992 inner
partitions / 475,632 Ridge solves or equivalent over unchanged 432 allocations
and 100 inner partitions with Arms A/H/C, PCA64/128 on six primary families,
global Arm A/C, bridge Arm A/C, train-only transformations, participant-
disjoint outer/inner splits, evaluator-only common-reference variance and
pre-score prediction/partition verification; complete independent replay
before scientific interpretation; all 10 primary contrasts, all supporting/
control results, absolute performance/G/I/variability/alpha/df/PCA/pooling/
bridge/diagnostics, amended A1 per-representation exploratory classifications
(with sign-flip/Holm only assumption-conditional exploratory diagnostics),
bundled-pipeline/pretraining claim boundaries, negative findings without
rescue, bounded scientific decision, proposed P6-C scope (not executed),
governance/registry updates and verified public-safe commit/push. Preserve all
historical artifacts, development CLOSED, former locked-test EXPOSED/
unavailable, ACM MM isolation, F3/F4 blockers, P7-A1a `TECHNICAL_NO_GO`, and
private arrays/predictions/targets/identifiers/logs outside Git. **STOP after
full P6-B1; do not execute P6-C/P6-D/P7.**

Prior record preserved: **P6-B1 Tasks 0–2 COMPLETE — Task 1 production implementation
synthetic/independent verification PASS (`IMPLEMENTATION_READY_FOR_REAL_DATA_SMOKE`,
56 checks / 0 failures; production tests 13/13 PASS); Task 2 mandatory
predeclared real-data extraction/readout smoke gate COMPLETE — decision
`SMOKE_GATE_PASS`; fresh independent smoke verification PASS (`662 checks / 0
failures`); STOP after Task 2 for researcher review; full scientific P6-B1
execution NOT AUTHORIZED; P6-C/P6-D/P7 and all subsequent stages NOT
AUTHORIZED.** Starting from verified base commit
`2e20af3bb4ab69158841a812d0dc7db28e311770` on `codex/t0-transfer` (PR #3).
Tasks 0–2 executed only within cumulative P6-B1 ceilings: measured recorded
events ≈0.2207 CPU-core-h / ≈0.0966 A6000 GPU-h plus conservative uncounted/
interactive/pre-smoke/verifier estimate still <0.40 CPU-core-h; private task
namespace storage ≈125 MB apparent; zero payload/checkpoint/source/dependency
downloads; zero neural training/fine-tuning/shared-env edits; max one concurrent
A6000; all jobs ≤30 min; all failed attempts preserved and counted. Public-safe
P6-B1 stack, frozen config (`5877eff7…`), pre-access freeze, implementation
verification report/receipt, smoke results, smoke gate report/receipt,
resource ledger and next-stage proposal under `pilot/transfer/p6/p6b1/`.
Pre-access freeze bound P6-B0-A config SHA-256 `94118b57…`, P6-B0-A resource
ledger `58280533…`, unchanged allocation manifest `692ff8d1…`, source/
checkpoint/environment identities, private training-role guard/predeclaration
(recorded privately outside Git) and smoke allocation `u1-d00-B360-N3` with
three predeclared training-role scan aliases before real access. Task 2 smoke
verified extraction target-free all six 19ch primary+supporting variants and
historical 26ch bridge C1/C2/F1/F2 on predeclared scans, official loaded-state/
precision/checkpoint/source identities, deterministic repeats `0.0`, historical
26ch parity independently within tolerances, target QA on 11 outer-fit
training-role scans only (checksum before decode, ROI/frame alignment, no target
persistence, no outer-held/dev/exposed-test access), SVD-reuse vs sklearn
parity across all 13 alphas, Arm H reuse, Arm C fixed-df, PCA64/128 on frozen
six primary families, common-reference denominator isolation/inverse scaling,
role/guard fail-closed mutations and matrix accounting 20,736/34,992/475,632.
Conservative full-run projection ≈10.01 CPU-core-h ≤24, ≈1.36 A6000 GPU-h ≤6,
≈25.26 GB ≤40,000,000,000 B cap; full run still requires separate explicit
researcher authorization. P6-B0/P6-B0-R/P6-B0-A artifacts preserved
byte-identically. Preserve development CLOSED, former locked-test
EXPOSED/unavailable, ACM MM isolation, F3/F4 blockers, P7-A1a
`TECHNICAL_NO_GO`/P7 deferrals and all historical artifacts. **STOP after Task
2; full P6-B1 execution and P6-C/P6-D/P7 NOT AUTHORIZED.**

Prior record preserved: **P6-A1 official foundation model implementation, temporal
harmonization and runtime qualification COMPLETE — technical source/
implementation/runtime qualification only; independent verification PASS
(`797 checks / 0 failures`); STOP after P6-A1; P6-A1b/P6-B0/P6-B1/P6-C/P6-D/P7
and all subsequent stages NOT AUTHORIZED.** Starting from verified base commit
`aa0d960e126005bbb8da8d03b8b1a413f91666d2` on `codex/t0-transfer` (draft PR
#3). P5-B1 remains COMPLETE — frozen classification
`INTERNAL_HELD_OUT_DIRECTIONAL_CONFIRMATION_BOUNDED`; P6-A0 source/planning
evidence and all P1–P5/P6-A0 historical files remain preserved/byte-identical;
P4-S0 remains accepted NO-GO; NATVIEW remains
`INFEASIBLE_UNDER_FROZEN_ELIGIBILITY`; ACM MM isolation remains preserved.
**The five locked-test participants/eight scans remain EXPOSED by prior P5-B1
target access and unavailable for new model selection, feature extraction,
random controls or scientific evaluation; development payloads/outcomes remain
closed and were not accessed. P6-A1 executed zero BOLD target decoding, zero
scientific Ridge fitting/scoring, zero neural training/fine-tuning, zero
full-cohort extraction, zero five-seed random-control execution, zero
development/exposed-test access, zero external neural dataset payload
acquisition, zero ACM MM modification, zero shared-environment modification
and zero automatic stage progression. P6-A1 frozen config v4 SHA-256
`983b5ca0fce678d03a3434d10bcb127eeb890d224efc2e6841be35e5a1cc403b` and
protocol v4 SHA-256
`cb92ebf6aa3573ea35dbcbf01f14b9f7c05187f795313ce79dd4ab57da460bcd` were
not modified during closeout. Qualified/independently verified representations:
C1, C2, F1 CBraMod, F2 LaBraM, M1 UBM (Track A) and M2 Brain-OF (native
256-d). Blocked conditional models: F3 EEGPT `CONDITIONAL_TECHNICAL_GATE_FAILED`
(unresolved official Figshare checkpoint provenance/license); F4 REVE
`CONDITIONAL_TECHNICAL_GATE_FAILED` with `BLOCKED_PENDING_LICENSE_ACCEPTANCE`
(no license acceptance, download or env; optional P6-A1b addendum proposed only,
NOT AUTHORIZED). Public-safe P6-A1 deliverables are under
`pilot/transfer/p6/p6a1/`; final independent verification receipts bind the
final public artifacts (`P6A1_VERIFICATION_RECEIPT.json`,
`P6A1_INDEPENDENT_VERIFICATION_RECEIPT.json`). STOP after P6-A1; do not begin
P6-A1b/P6-B0/P6-B1/P6-C/P6-D/P7 automatically.**

- **P6-C BOUNDED ARCHITECTURE-MATCHED PRETRAINING CONTROLS — AUTHORIZED
  Tasks 0–4; separate caps CPU ≤12 core-h / A6000 GPU ≤4 GPU-h max1 concurrent
  ≤30 min/job / new P6-C private storage ≤10,000,000,000 B / zero downloads,
  new checkpoints, neural training, shared-env edits or ACM MM changes; STOP
  after P6-C; P6-D/P7 NOT AUTHORIZED.** Scope F1 CBraMod and F2 LaBraM only ×
  seeds [11,23,47,89,137] fully random downstream 19ch ordered encoders;
  unchanged 12-participant/15-training-scan discovery cohort, original
  432-allocation/100-inner-partition manifest (P6-C subset B1440/B720,
  N3/N9, 4 folds ×12 draws), Arm A extended + Arm C fixed df rho0.01; exact
  3,840/5,760/78,720 matrix; pretrained P6-B1 caches/results reused only after
  exact identity/allocation checks; synthetic/initialization/independent
  verification before real data; independent complete-matrix replay before
  interpretation; all seeds/null/contradictory findings reported, seeds not
  biological replicates, no confirmatory/FWER/causal claim; bounded decision
  and proposed P6-D scope (not executed). Preserve all P6-B1/historical
  artifacts, role/exposure/ACM MM blockers, F3/F4, UBM/Brain-OF limitations
  and P7-A1a TECHNICAL_NO_GO.

- **P6-B1 FULL SCIENTIFIC EXECUTION COMPLETE — TASKS 0–4; DECISION
  `P6B1_FULL_COMPLETE_INDEPENDENTLY_VERIFIED`; FULL AMENDED FROZEN MATRIX
  20,736/34,992/475,632 EXECUTED AND INDEPENDENTLY REPLAYED PASS; STOP AFTER
  FULL P6-B1; P6-C/P6-D/P7 NOT AUTHORIZED.** Fresh full pre-access freeze bound
  original config/code/manifest/roles/source-checkpoint-environment identities
  and cumulative smoke baseline before full access. Complete target-free
  caches for all 15 training-role scans / 15 variants independently verified
  before fitting (`FULL_CACHE_VERIFICATION_PASS`, 1830 checks/0 failures;
  repeats 0; historical 26ch parity zero failing elements). Representative
  larger-budget/N6/N9 pilot PASS before scaling (`FULL_PILOT_VERIFICATION_PASS`,
  108/108 exact alphas). Exact full matrix executed across 84 shards with
  pre-score validation of all 20,736 records/hashes/predictions/partition
  identities before outer-held scoring and all 432 condition groups / 207
  contrasts / 13 metrics computed; independent complete-matrix replay PASS
  (`INDEPENDENT_REPLAY_PASS`, 19 check categories/0 failures, exact 0 maxima
  for artifacts/predictions/curves/metrics/aggregation; Arm C target rel
  `6.17e-16`). Amended A1 exploratory labels all five non-reference families
  C2/F1/F2/M1/M2 `DISCOVERY_COHORT_SUPPORTED_EXPLORATORY` with explicit
  limitations: M1 Arm C fixed-df fails criteria, M1/M2 substantial
  upper-alpha-boundary saturation, global/native Arm A pooling attenuation, M2
  absolute NMSE >1 in every primary Arm A condition; bundled-pipeline only,
  no confirmatory/FWER/causal/external/pretraining-specific claim; all
  prespecified, supporting/control and negative findings reported without
  rescue; sign-flip/Holm exploratory diagnostics only. Versioned repairs
  preserved original bound files: failed scoring attempt1 (58 s / 0.016111
  core-h counted; no outputs) fixed in `p6b1_full_score_v2.py`; replay
  preflight hash-key bug fixed in `p6b1_full_replay_v2.py` before submission
  (no job/resource consumed); regression 11/0, fresh tests 13/13 and synthetic
  190/0 PASS; `P6B1_FULL_REPAIR_RECEIPT.json`. Cumulative resources incl
  smoke/failed/verification/closeout: CPU `16.183989`/24 core-h, A6000 GPU
  `0.285485`/6 h (max one concurrent, ≤30 min/GPU job), private full storage
  `20,014,859,469` B plus smoke `125,149,372` B (≈20.14 GB total ≤40 GB),
  zero downloads/checkpoints/neural training/shared-env edits/ACM MM changes.
  Public-safe config/freeze/reports/receipts/results/decision/P6-C proposal
  (not executed) under `pilot/transfer/p6/p6b1/`; final execution receipt
  `P6B1_FULL_EXECUTION_RECEIPT.json` (166 checks/0 failures). Preserve all
  role/exposure/ACM MM/F3-F4/P7-A1a/historical-artifact boundaries. **STOP
  after full P6-B1; P6-C/P6-D/P7 NOT AUTHORIZED.**
- **P6-B1 TASKS 0–2 COMPLETE — PRODUCTION IMPLEMENTATION AND REAL-DATA SMOKE
  GATE; DECISION `SMOKE_GATE_PASS`; INDEPENDENT SMOKE VERIFICATION PASS (`662
  checks / 0 failures`); IMPLEMENTATION VERIFICATION PASS (56/0; tests 13/13);
  STOP AFTER TASK 2; FULL SCIENTIFIC P6-B1 RUN AND P6-C/P6-D/P7 NOT
  AUTHORIZED.** Public-safe production stack (`p6b1_common.py`,
  `p6b1_data.py`, `p6b1_targets.py`, `p6b1_fitting.py`, `p6b1_extract.py`,
  `p6b1_extract_smoke.py`, `p6b1_readout_smoke.py`), tests, frozen config,
  pre-access freeze, implementation verification report/receipt, production
  smoke results, smoke gate report/receipt, resource ledger and next-stage
  proposal under `pilot/transfer/p6/p6b1/`. Task 1 synthetic/independent
  verification PASS before real access (13/13 tests; 56/0 independent checks).
  Predeclared allocation `u1-d00-B360-N3` (universe1/draw0/B360/N3 slots
  [3,6,8]; inner `u1:3-6-8`), three predeclared training-role extraction scan
  aliases and 11 outer-fit training-role target scans were bound by private
  predeclaration/role guard and public pre-access freeze before first real
  access. Task 2 smoke: extraction target-free all six 19ch primary+supporting
  variants and 26ch bridge C1/C2/F1/F2; official source/checkpoint/loaded-state
  checks pass (CBraMod `077f9978…`, LaBraM `f5e9baef…`/f02 match, UBM
  `d61dcf17…`, Brain-OF `a44e89e9…`); repeats observed `0.0` within
  tolerances; independent historical 26ch parity max abs diffs C1 `9.54e-07`,
  C2 cov `0.0`, F1 `0.0`, F2 `2.38e-06` within tolerances. Readout smoke on
  15 feature sets ×13 α: worst production parity pred abs `4.76e-08`, coef
  `3.47e-18`, intercept/selection curve/scaler `0.0`, achieved df `2.84e-14`,
  Arm C target rel `3.70e-16`, α norm rel `8.57e-16`, PCA explained ratio
  `1.67e-16`, PCA pred `1.41e-09`, common-reference inverse scaling error
  `2.22e-16` with fit change `0.0`; 11 authorized targets checksum-before-
  decode/ROI/frame QA, no persistence, no outer-held/dev/test access;
  independent sklearn selection matches 15/15 Arm A/H and 6/6 each PCA rank,
  curve max diff `0.0`, Arm C outer α/df parity, outer parity 15/15, tests
  fresh PASS. Matrix execution identity verified 20,736/34,992/475,632; full
  matrix NOT executed. Actual recorded smoke events ≈0.2207 CPU-core-h /
  ≈0.0966 GPU-h (plus conservative uncounted/interactive estimate <0.40 CPU-h),
  storage ≈125 MB; conservative full-run projection ≈10.01 CPU-h, ≈1.36 GPU-h,
  ≈25.26 GB, within cumulative caps but NOT authorization. Failed/superseded
  attempts preserved privately and counted. Preserve development CLOSED,
  former locked-test EXPOSED/unavailable, ACM MM isolation, F3/F4 blockers,
  P7-A1a `TECHNICAL_NO_GO` and all historical artifacts. **STOP after Task 2;
  do not scale to full scientific execution until separately authorized.**

- **P6-B0-A COMPLETE — APPROVED VERSIONED PROTOCOL AMENDMENT A1–A4;
  FINAL DECISION `READY_FOR_P6_B1_AUTHORIZATION` (AMENDMENT READINESS ONLY);
  INDEPENDENT VERIFICATION PASS (`298 checks / 0 failures`); SYNTHETIC TESTS
  22/22 PASS; STOP AFTER P6-B0-A.** Versioned amended deliverables/scripts/
  tests/verifier/receipt under `pilot/transfer/p6/p6b0-amendment/`; P6-B0 and
  P6-B0-R preserved byte-identically; allocation manifest unchanged/reused
  byte-identically; primary methodology unchanged. A1 p/FWER gates removed,
  `DISCOVERY_COHORT_SUPPORTED_EXPLORATORY` per-representation boundary rules
  applied, all10 contrasts/controls and labeled sign-flip/Holm diagnostics
  retained; A2 calibration64 removed entirely no52 substitute, transductive+
  UBM retained, P6-D recalculated1,344 fits/refined raw1,371,128,832 B; A3
  bridge-inclusive20,736/34,992/475,632 bound, refined raw20,109,934,944 B
  vs stated20,054,369,376 B net+55,565,568 B, smoke gate/tolerances frozen
  (not executed), caps proposed only; A4 bundled-pipeline/F1-F2-only P6-C
  pretraining claims and preserved limitations. Zero real feature extraction/
  target decoding/fitting/scoring/GPU/payload/checkpoints/shared-env edits;
  P6-B1/C/D/P7 NOT AUTHORIZED pending separate authorization and mandatory
  smoke-gate PASS/readiness receipts.

- **P6-B0-R COMPLETE — TARGETED STATISTICAL, TEMPORAL-SUPPORT AND
  EXECUTION-READINESS AUDIT; DECISION `AMENDMENT_REQUIRED`; INDEPENDENT
  VERIFICATION PASS (`102 checks / 0 failures`); STOP AFTER P6-B0-R.**
  P6-B0 preserved byte-identically; public-safe review deliverables under
  `pilot/transfer/p6/p6b0-review/`: statistical validity audit, calibration-
  support audit, implementation/resource audit, scientific claim audit,
  source references, proposed protocol amendments A1–A4 (NOT APPLIED;
  researcher approval required), synthetic audit core/results/tests,
  independent verifier/receipt, next-stage proposal. Key verified findings:
  exact2^12 sign-flip/Holm FWER claim not valid under shared fold/overlap
  dependence (rho0.8 single0.173/Holm0.482; rho0.95 0.199/0.601);
  `calib64_disjoint` has 13/64 overlapping raw-window frames and full-record/
  UBM scaler dependence, max raw-window-disjoint52; bridge-inclusive matrix
  20,736/34,992/475,632, bridge fit artifact underestimate308,219,904 B,
  refined raw20,109,934,944 B; SVD-reuse/sklearn parity0.0, fixed-df max rel
  error3.7e-16, profile fit CPU≈2.56h. P6-B1/C/D/P7 NOT AUTHORIZED until
  researcher-approved versioned amendments + fresh smoke/readiness receipts.

- **P6-B0 COMPLETE — SCIENTIFIC PROTOCOL FREEZE AND EXECUTION READINESS;
  DECISION `READY_FOR_P6_B1` (PLANNING READINESS ONLY); INDEPENDENT
  VERIFICATION PASS (`130 checks / 0 failures`); STOP AFTER P6-B0.**
  Public-safe deliverables/config/contracts/432-allocation anonymized manifest/
  utilities/tests/verifier/receipt/resource erratum/P6-B1 proposal under
  `pilot/transfer/p6/p6b0/`; frozen config SHA-256
  `3ef118584accb3e46152afc2d6a12351edb150bb0a41ce3a47529c476f3bab92`,
  manifest SHA-256 `692ff8d12b58274d1e4c2ac905ab1c0bd8f951e79edae36676e0f6f7ae44215b`.
  Exact budgets/allocation/balance/temporal nesting/inner partitions/estimand
  signs/aggregation/uncertainty/Holm+exact-sign-flip/Ridge-df/PCA/reference/
  failure semantics and P6-A1/P5/P3/P4B/P7-A1a preservation verified; P6-B1
  matrix recalculated with resource caps proposed (not authorized); erratum
  recorded. Zero real feature extraction, inference, target decoding,
  scientific fitting/scoring, GPU, payload, checkpoints or shared-env edits.
  P6-B1/P6-C/P6-D NOT AUTHORIZED; stop after P6-B0.

- **P7-A1a COMPLETE — BOUNDED THREE-PARTICIPANT ds003768 TECHNICAL PILOT;
  TECHNICAL_NO_GO; INDEPENDENT VERIFICATION PASS; STOP AFTER P7-A1a.**
  Public-safe deliverables/receipt under `pilot/transfer/p7/p7a1a/`. Hard
  immutable failures: BCG evoked-template RMS ratio 0.5086/0.5801/0.6478
  (>0.30 all runs); pilot_B required-19 channel flatline (no interpolation);
  support longest contiguous 115/0/238 (<240 all runs; total 228/0/256), so
  B720 N3=240 fails all runs and B360 not uniformly supported; B1440/N3
  metadata-infeasible. Acquisition (31 objects/836,738,141 B), sync gate
  (286 R128=286 volumes, TR 2.1 s, max residual 2.4 ms) and gradient AAS
  (1.28e-4/1.41e-4/6.72e-4) PASS; synthetic 7/7 PASS under documented V2
  while frozen v1 synthetic BCG failed neural retention as recorded. Full real
  fMRI preprocessing not executed within caps (PARTIAL); actual NIfTI
  geometry/fieldmap and synthetic spatial/DiFuMo-64 semantics complete.
  Post-payload V1/V2 amendments documented without fresh researcher
  authorization; NO_GO holds under frozen v1 and V2. Resources ≤caps
  (conservative CPU 1.20/24 core-h; GPU 0; checkpoints 0). P7-A1b proposed only,
  NOT AUTHORIZED; do not begin any later stage automatically.

- **P7-A0 COMPLETE — METADATA-ONLY EXTERNAL EEG-fMRI DATASET QUALIFICATION AND
  REPLICATION FEASIBILITY; INDEPENDENT VERIFICATION PASS; STOP AFTER P7-A0.**
  Starting from verified base commit
  `cfde4fbd4d779242319b8f79c6d383609a11f2ce` on `codex/t0-transfer` (draft PR
  #3). Public-safe deliverables under `pilot/transfer/p7/p7a0/` include
  `P7A0_SOURCE_MANIFEST.json`, `P7A0_LITERATURE_AND_DATASET_DISCOVERY.md`,
  `P7A0_DATASET_QUALIFICATION_MATRIX.json`, `P7A0_METADATA_AUDIT.md`,
  `P7A0_EXPOSURE_AND_OVERLAP_AUDIT.md`, `P7A0_ALLOCATION_FEASIBILITY.md`,
  `P7A0_PREPROCESSING_AND_MODEL_COMPATIBILITY.md`,
  `P7A0_PROPOSED_EXTERNAL_REPLICATION_PROTOCOL.md`,
  `P7A0_MINIMAL_ACQUISITION_PLAN.md`, `P7A0_RESOURCE_PLAN.md`,
  `P7A0_SCIENTIFIC_DECISION.md`, `P7A0_VERIFICATION_REPORT.md`,
  `P7A0_VERIFICATION_RECEIPT.json`, `P7A0_NEXT_STAGE_PROPOSAL.md` and static
  verifier `p7a0_verify.py`. Required statuses assigned exactly as recorded in
  the matrix: `ds003768` `METADATA_QUALIFIED_FOR_PAYLOAD_GATE` (reduced-budget
  B720/B360 + N6/N9 sensitivity only; exact B1440/N3 arithmetically impossible);
  `ds007216` `CONDITIONAL_METADATA_QUALIFICATION` (fragmented ES extension
  only); Gallego-Rudolf `INSUFFICIENT_METADATA`; NIMH ME-REST, 7T Zenodo,
  NATVIEW, ds002739, ds002725, ds002158 `INFEASIBLE_UNDER_PROPOSED_PROTOCOL`;
  ds006040 `RESTRICTED_BY_EXPOSURE_OR_AUTHORIZATION`. P7-A0 executed zero
  participant-level neural/imaging/event payload acquisition, zero checkpoint
  download, zero GPU/Slurm job, zero scientific fitting/scoring/extraction, zero
  BOLD target decode, zero shared-environment modification, zero ACM MM
  modification and zero automatic progression; private metadata stayed within
  caps and public artifacts exclude participant identifiers/private paths/hashes.
  P7-A0 fresh ACCRE read-only audit: home 52.7 GiB used / 186.3 GiB soft /
  232.8 GiB hard (298,589 files), group `/data/neurogroup` 24.2 TiB used /
  25.5 TiB quota / 25.9 TiB limit last reported 2026-12-19 19:43:06, global
  df 4.0/5.8 PiB (69%), no active jobs, zero payload/GPU/checkpoints, proposed
  P7-A1 payload/timing gate (ds003768 minimal rest allowlist 436 objects /
  18,292,039,434 B) NOT AUTHORIZED. **STOP after P7-A0; do not begin P7-A1,
  P7-B, P6-A1b, P6-B0, P6-B1, P6-C or P6-D automatically.**

- **P6-A1 COMPLETE — OFFICIAL FOUNDATION MODEL IMPLEMENTATION, TEMPORAL
  HARMONIZATION AND RUNTIME QUALIFICATION; TECHNICAL ONLY; INDEPENDENT
  VERIFICATION PASS; STOP AFTER P6-A1.** Starting verified base commit
  `aa0d960e126005bbb8da8d03b8b1a413f91666d2`; frozen config v4 SHA-256
  `983b5ca0fce678d03a3434d10bcb127eeb890d224efc2e6841be35e5a1cc403b`
  and protocol v4 SHA-256
  `cb92ebf6aa3573ea35dbcbf01f14b9f7c05187f795313ce79dd4ab57da460bcd`
  (v1–v4 technical amendment history preserved privately; final receipts under
  v4). Independent verifier `pilot/transfer/p6/p6a1/p6a1_independent_verify.py`
  executed final PASS **797 checks / 0 failures**, including separate
  loop/formula references, direct official-source model/checkpoint loading,
  targeted A6000 UBM precision-path capture/reconciliation, Brain-OF router
  diagnostic-buffer/inference-invariance tests, historical support/alignment,
  private receipt integrity, authorized-role boundaries, structured statuses,
  resource caps and public-safety scan. Runtime-qualified and independently
  accepted representations: C1 `C1_ORDERED4_19CH` 380-d/global 95-d; C2
  `C2_ORDERED4_19CH` 1140-d/global 285-d; F1 CBraMod
  `CBRA_MOD_ORDERED4_800` 800-d/global 200-d; F2 LaBraM
  `LABRAM_ORDERED4_800` 800-d/global 200-d; M1 UBM
  `UBM_ORDERED2_1536` 1536-d/global 768-d (Track A official Processor; Track-B
  smoke only); M2 Brain-OF native `BRAINOF_NATIVE_256` 256-d only (no
  temporal-bin output). F3 EEGPT `CONDITIONAL_TECHNICAL_GATE_FAILED` due to
  unresolved official Figshare checkpoint provenance/license; F4 REVE
  `CONDITIONAL_TECHNICAL_GATE_FAILED` with `BLOCKED_PENDING_LICENSE_ACCEPTANCE`
  (exact responsible-use license requirement/source link recorded; no license
  accepted, checkpoint downloaded or env created; optional P6-A1b addendum
  proposed only and NOT AUTHORIZED). Neither blocked model is a negative
  scientific result. Resource caps satisfied: new checkpoint/source transfer
  `730,585,865 B` ≤2.0 GB; measured SLURM CPU `0.301389 core-h` + conservative
  interactive estimate `1.00 core-h` ≤12.0; measured A6000 GPU `0.150833 h`
  including failed/debug/independent job ≤6.0; max concurrent A6000 `1`;
  current private storage ~`5.03 GB` apparent (~`8.8 GB` du block usage) ≤30 GB
  (historical peak not monitored/not claimed); zero new neural payload.
  `ds003768` `NO_DOCUMENTED_ACM_MM_EXPOSURE` preserved separately from
  `ds006040` prior exposure restrictions. Public-safe deliverables under
  `pilot/transfer/p6/p6a1/` include all 17 required reports/JSONs,
  adapters/fixtures/tests, independent verifier and public-safe receipts.
  `P6A1_NEXT_STAGE_PROPOSAL.md` proposes optional P6-A1b REVE addendum and
  P7-A0/P6-B0 scope only; all subsequent stages remain **NOT AUTHORIZED**.
  **STOP after P6-A1.**

- **P6-A0 COMPLETE — FOUNDATION MODEL SOURCE QUALIFICATION AND RESEARCH
  EXPANSION PLANNING; SOURCE/METADATA/PLANNING ONLY; STOP AFTER P6-A0.**
  Starting verified HEAD `c225517189b3901b3d6e78391f6ccfcc714c32ad` and live
  remote/PR #3 head matched at audit start; historical P5/P4/P3/P2/P1 files
  preserved unchanged. Public-safe deliverables under `pilot/transfer/p6/`:
  `P6A0_EXTERNAL_FEEDBACK_AUDIT.md`, `P6A0_LITERATURE_REVIEW.md`,
  `P6A0_MODEL_SOURCE_MATRIX.md`, `P6A0_PRETRAINING_OVERLAP_AUDIT.md`,
  `P6A0_HARMONIZATION_SPEC.md`, `P6A0_CONVENTIONAL_BASELINE_SPEC.md`,
  `P6A0_RANDOM_CONTROL_SPEC.md`, `P6A0_READOUT_PROTOCOL_PROPOSAL.md`,
  `P6A0_MECHANISTIC_ANALYSIS_PLAN.md`, `P6A0_RESOURCE_PLAN.md`,
  `P6A0_NEXT_STAGE_PROPOSAL.md`, `P6A0_VERIFICATION_REPORT.md`,
  machine-readable `P6A0_SOURCE_MANIFEST.json`,
  `P6A0_MODEL_QUALIFICATION_MATRIX.json`, static verifier
  `p6a0_verify.py` and verification receipt
  `P6A0_VERIFICATION_RECEIPT.json`. All ten external observations were
  independently reconciled against committed source/results: primary
  interaction `-0.02318298013940363` (5/5 negative; exact sign-flip one-sided
  `1/32=0.03125`/two-sided `2/32=0.0625`), no primary aggregate ranking
  reversal (nuance: C-fixed B720 control shows one), BP higher Pearson r with
  worse common-reference NMSE, exact per-universe values, `BP_N3` upper-alpha
  boundary hits `16/48` B1440 and `22/48` B720 (no lower hits), C-fixed
  interactions larger than Arm A (5.559×/1.600×), P4-B0 B360 C-fixed
  attenuation verified with fixed-df caveat, and historical Ridge tie-break
  wording error documented prospectively with 0 exact ties in accepted 384
  outer/1,152 inner curves (no numerical consequence; historical files
  untouched). Fresh literature/source audit verifies core primary sources and
  separates preprints (arXiv 2501.15322, arXiv 2612.10634, unrefreshed
  NeuroBOLT/UnEBOLT extensions etc.); no universal novelty claim. Source-level
  model matrix: essential minimum package = band power, band power +
  log-covariance (log-Euclidean LedoitWolf with fold-local rules; not
  Riemannian tangent), CBraMod, LaBraM Base; conditional expanded candidates =
  REVE Base, EEGPT, Brain-OF Base (smallest supplied EEG-capable variant),
  Universal Brain Model Base; all new models require P6-A1 runtime
  qualification. No `CONFIRMED_OVERLAP` found; CBraMod/LaBraM/EEGPT/REVE/
  Brain-OF have `NO_DOCUMENTED_OVERLAP` (not proof of absence) and UBM is
  `UNKNOWN_INSUFFICIENT_DISCLOSURE` pending released-subset/study resolution.
  EEGPT official checkpoint bytes/SHA-256/license unresolved (third-party
  mirror not accepted); REVE custom responsible-use license; UBM/Brain-OF
  CC BY-NC 4.0 weights and isolated Python ≥3.12 / Python 3.14 environments;
  UBM coordinate/two-8-s rule and Brain-OF dataset-count discrepancy recorded.
  19-channel harmonization proposal preserves historical 16-s pre-trigger
  centered-support contract, specifies UBM two contiguous 8-s halves, EEGPT
  256 Hz/16-s path and predeclared fallback, REVE 4D coordinates, LaBraM
  standard_1020 mapping, CBraMod 16×1-s, Brain-OF 19×3200→950 tokens; no
  development/exposed-test extraction; historical 26-ch P5-B1 preserved.
  Random controls: seeds `[11,23,47,89,137]`, fully random matched
  architecture/preprocessing/pooling/readout with learned-component and
  LaBraM VQ-NSP caveats; two-architecture 1–2 A6000 GPU-h planning / 240.5 MB
  pooled cache and four-architecture 3–8 GPU-h / 625.3 MB planning estimates.
  Readout proposal extends one-decade grid to `1e-7…1e5` (13 points), preserves
  historical points, corrects tie wording, specifies boundary reporting,
  grouped inner validation, training-only standardization, numerical checks
  and fold-local train-only PCA controls; P5-B1 not retrospectively modified.
  Mechanistic plan defines exact common-reference-normalized MSE
  decomposition, spectra/effective rank/condition diagnostics, achieved df/
  boundary rates, covariance/subspace similarity (no unmatched CKA),
  autocorrelation/ESS assumptions, universe variability, three normalization
  intervention access regimes (training-only, EEG-only calibration,
  transductive full-record labeled), zero-variance handling and no arbitrary
  70% threshold/causal claims. ACCRE read-only refresh recorded home
  `49.0/186.3 GiB`, project group `24.2/25.5 TiB` quota (~`1.3 TiB` headroom at
  report time), existing Python 3.11.5/torch 2.12.1/CUDA 13.2 envs, no active
  jobs/login GPU, `batch_gpu` TRES 120 A6000; no env/checkpoint/GPU/data
  changes. Verification: `p6a0_verify.py` static checks PASS (`checks=609,
  failures=0`), arithmetic/decomposition/source/scope/privacy checks PASS;
  P6-A1 proposed authorization scope/caps in `P6A0_NEXT_STAGE_PROPOSAL.md`
  remain **proposed, not authorized**. **STOP after P6-A0; P4-S0 NO-GO, ACM
  MM isolation, exposed locked-test status and development closure remain
  preserved.**


- **P5-B1 COMPLETE — BOUNDED ONE-SHOT LOCKED-TEST INTERNAL CONFIRMATION;
  EXECUTED ONCE, INDEPENDENTLY VERIFIED; LOCKED-TEST PARTITION EXPOSED; STOP
  AFTER P5-B1.** All pre-access readiness checks and both reviewer observations
  passed before locked-test payload access: executable guard binds superseding
  `P5B0Q_EVALUATION_CONFIG.json` SHA-256
  `20a6c884b87fbdcc78f96d84eb754d17021dd5f5291456a81377ac20110010b8`
  (evaluation code/config unchanged, original P5-B0/P5-B0-R/P5-B0-Q hashes
  preserved; residual textual P5B0R mentions non-executable only); training-role
  target precision check across 15 training scans/544,320 selected elements
  confirmed publisher ROI columns float32, fresh production float64 decode equal
  historical float32 promoted to float64 (max abs `0.0`, zero differing
  elements, cast-back bitwise equal), no precision/method change. Immutable
  split verified (SHA-256 `be6d8f1f…f359`, fingerprint `606675d3…e33d`; train
  12p/15s, dev 5p/6s, locked test 5p/8s; disjoint) and exact sorted locked-test
  allowlist derived only after pre-access PASS (5 participants/8 scans;
  development payloads untouched). Private v2 authorization/readiness/allowlist
  chain created and superseded as needed with prior copies/hashes preserved;
  authorized release metadata derived as exact 24-row source-object subset
  copied verbatim from unmodified original metadata (parent SHA-256
  `ae3a83c3…b14b`; subset SHA-256 `782b58d0…543d0`). Preserved failed
  pre-payload Stage C attempts: SLURM `15452683` (12 s, metadata non-LFS
  non-source doc rows; failure receipt `048d919e…3d7`) and `15452690` (6 s,
  private driver metadata-path bug; failure receipt `cdb1cdcb…c72`) opened no
  payload; successful Stage C attempt 3 SLURM `15452693` (COMPLETED 58 s, 1
  NVIDIA RTX A6000, historical CUDA-autocast fp16 batch-16) produced EEG-only
  features for all 8 scans/5 participants (567 frames, support 33–533/501,
  locked 26-channel order digest `0a805ee4…66d`, real EEGLAB parser, checksums
  before decode; feature archive SHA-256
  `064db743afd33b7ea4985585c41b16bd9224e84bf17843240582ddf711ae6f27`,
  33,469,982 B; receipt SHA-256 `172987d4…c8c8a`; target source never opened).
  Stage D generated/froze all 768 accepted-run_04 configurations ×8 scans
  predictions (1,578,146,304 B prediction files; manifest SHA-256
  `1f6d48f838bbc2ef8229c273a38d46015f91c0b80e1fc0368b3a029eddbbaacf`;
  target-free) and independent memory-bounded pre-E prediction recomputation
  checked all 6,144 scan arrays with max abs/rel diff `0.0`; manifest SHA bound
  into private authorization/readiness before Stage E. Stage E executed
  exactly once under exclusive one-shot state (state consumed
  `SCORING_COMPLETE`; no rerun/reset/second scoring run): prediction freeze
  verified before token; target source checksums verified before decode; exact
  target QA (global-column drop/ordered DiFuMo-64 digest
  `4dfb892b…a443`/row/trigger/frame alignment/finite `(567,64)`→support 501);
  frozen common-reference and budget-local archives consumed unchanged; P5-A
  SAP unchanged. Primary Arm A B1440 interaction `I_confirm =
  -0.02318298013940363`, 5/5 participant interactions negative, exact one-sided
  sign-flip `1/32=0.03125` (minimum attainable), two-sided `2/32=0.0625`,
  bootstrap 95% interval `[-0.0340825722, -0.0119041190]` (descriptive,
  seed 20261221/10000 resamples/126 multisets), classification
  **INTERNAL_HELD_OUT_DIRECTIONAL_CONFIRMATION_BOUNDED**. Supporting/control
  interactions: Arm A B720 `-0.0501193702` (4/5 negative, one-sided p=.0625,
  classification `DIRECTIONAL_UNDERPOWERED_OR_DESCRIPTIVE`); C-fixed rho=.01
  B1440 `-0.1288772172` (5/5, one-sided p=.03125); C-fixed B720
  `-0.0801692915` (5/5, one-sided p=.03125); controls reported separately and
  not used to replace/rescue primary. Absolute N3→N9 benefits primary:
  band power `0.0316311397`, pretrained CBraMod `0.0084481596`; all
  prespecified secondary/descriptive/per-universe/per-draw/ranking/alpha/
  effective-df results in public results files. Separate read-only independent
  final verification (no Stage E call/second scoring run/state change)
  independently reconstructed coverage, metrics, aggregations, interactions,
  exact 32-pattern rational sign-flip, bootstrap/descriptives/classification
  with **0 errors** within pre-outcome-frozen 1e-12 tolerance and exact
  counts/labels; verified outputs unchanged. Deliverables under
  `pilot/transfer/p5/`: `P5B1_PRE_ACCESS_READINESS.md`,
  `P5B1_EXECUTION_REPORT.md`, `P5B1_TECHNICAL_QA_REPORT.md`,
  `P5B1_PREDICTION_FREEZE_RECEIPT.json`, `P5B1_RESULTS.md`,
  `P5B1_RESULTS.json`, `P5B1_INDEPENDENT_VERIFICATION_REPORT.md`,
  `P5B1_RESOURCE_LEDGER.md`, `P5B1_SCIENTIFIC_DECISION.md`,
  `P5B1_EXPOSURE_AND_CLOSEOUT_RECORD.md`, plus aggregate
  `P5B1_VERIFICATION_RECEIPT.json`. Resource caps satisfied as recorded above;
  zero development-role/external/ACM MM access; zero refits/new checkpoints/
  neural training; P4-S0 NO-GO and ACM MM isolation preserved. Evidence is
  bounded internal held-out confirmation on five participants—not independent
  external cohort, adequate-power or causal pretraining-specific-advantage
  proof. STOP after P5-B1; no external validation, rescue, additional
  locked-test analyses or manuscript-driven model changes.

## Current verified state

- **P1–P3 COMPLETE** — same-cohort discovery evidence on existing verified
  NeuroBOLT training-role caches; public artifacts under
  `pilot/transfer/p1/`, `pilot/transfer/p2/`, `pilot/transfer/p3/`.
- **P4-B0 COMPLETE** — B360 discovery-cohort bridge on existing verified
  training-role caches; public artifacts under `pilot/transfer/p4/`.
- **P4-B1 BLOCKED** — original `BLOCKED_ELIGIBILITY_GATE` preserved;
  NATVIEW acquisition/qualification evidence under `pilot/transfer/p4/`.
- **P4-R COMPLETE** — independent CPU-only audit found NATVIEW infeasible under
  tested gates (`INFEASIBLE_UNDER_FROZEN_ELIGIBILITY`); original NATVIEW NO-GO
  preserved and must not be rerun. Reviewer qualifications recorded in
  `pilot/transfer/p4/alternative/` (boundary residual not proof of physical
  EEG–BOLD misalignment; 3.358 s margin not independent proof of complete
  resampling-edge safety; whole-recording vs block-local grids may differ;
  montage infeasibility applies only to the three tested candidates; changed
  montage requires matched discovery bridge even with contiguous support).
- **R0 COMPLETE & ACCEPTED** — repository scope/navigation/instruction
  consolidation; see `docs/R0_VERIFICATION_REPORT.md`.
- **P4-S0 COMPLETE — METADATA/SOURCE QUALIFICATION ONLY; DECISION `NO-GO`.**
  Public-safe deliverables under `pilot/transfer/p4/alternative/`. Findings:
  ds006040 v1.0.2 nominal 28 participants with paired EO/EC rest and fMRIPrep
  BOLD, but actual technical eligibility is `UNKNOWN` from metadata alone
  (montage, rest trigger/volume parity, dummy provenance, strict timing/edges,
  ≥120 contiguous support, target geometry all unverified); exact B1440/N3
  is `FAILED` arithmetically; read-only ACM MM committed docs establish prior
  exposure of 16/28 participants (8 development + 8 prospective qualification)
  and record 12 sealed/unavailable participants, so the ≥20 eligible / ≥10
  untouched evaluation gate is not met under current authorization. Minimal
  acquisition plan (Q0/Q1) is proposal-only; **no dataset files were acquired,
  no GPU/features/fits/roles/outcomes executed and no new checkpoints made.**
  `P4S0_SCIENTIFIC_DECISION.md` recommends NO-GO and stop. P4-R reviewer
  qualifications are recorded without changing P4-R/P4-B1 receipts or NATVIEW
  verdict. **P4-S0 NO-GO is accepted under current authorization.**
- **P5-A COMPLETE — CONFIRMATORY VALIDATION STRATEGY AND PROTOCOL AUDIT ONLY;
  PREPARATION/READ-ONLY AUDIT.** Public-safe deliverables under
  `pilot/transfer/p5/`:
  `P5A_VALIDATION_STRATEGY.md`, `P5A_LOCKED_TEST_EXPOSURE_AUDIT.md`,
  `P5A_PROPOSED_INTERNAL_PROTOCOL.md`, `P5A_STATISTICAL_ANALYSIS_PLAN.md`,
  `P5A_EXTERNAL_ROLE_FEASIBILITY.md`, `P5A_RESOURCE_PLAN.md`,
  `P5A_VERIFICATION_REPORT.md`, `P5A_SCIENTIFIC_DECISION.md`, plus static
  verifier `p5a_verify.py`. Findings: NeuroBOLT roles are immutable/disjoint
  (12 training/15 scans; 5 exposed development/6 scans; 5 locked-test/8 scans);
  no authorized/recorded prior experiment accessed locked-test outcomes
  (documentation-only negative limitation recorded); feature/target contracts
  reproducible with pinned official sources/checkpoints and fresh receipts;
  five-participant internal protocol proposed (B=1440 primary, B=720 supporting,
  Arm A selected-alpha, Arm C-fixed rho=.01, 768 outer/1,152 Arm-A inner fits)
  but n=5 exact sign-flip min one-sided p=.03125/two-sided p=.0625, bootstrap
  only 126 distinct resamples, low power, no external-cohort/adequate-power
  claim. ds006040 conditional role audit: 16/28 exposed vs 12 sealed,
  deterministic/nonrandom selection, no committed continuing ACM MM scientific
  need established but release/policy authorization not granted; P4-S0 verifier
  limitation documented. Recommendation: separate authorization for bounded
  one-shot P5-B locked-test internal confirmation (caps ≤1 GB transfer, ≤5 GiB
  storage, ≤8 CPU-core-h, ≤0.5 A6000 GPU-h, 0 new checkpoints/training), or
  discovery-only fallback; no P5-B execution authorized. P5-A used zero dataset
  payload/access, GPU/Slurm, extraction, role release, fitting/scoring/new
  checkpoints; P4-S0 NO-GO and all prior receipts preserved.
- **P5-B0 COMPLETE — CONFIRMATORY IMPLEMENTATION, SYNTHETIC/REGRESSION
  VERIFICATION, TRAINING-ONLY FITTING AND INDEPENDENT REFITTING VERIFICATION;
  STOP AFTER P5-B0.** Public-safe deliverables under `pilot/transfer/p5/`:
  `P5B0_CONFIG.json`, `P5B0_EVALUATION_CONFIG.json`,
  `P5B0_SOURCE_AUDIT.md`, `P5B0_FROZEN_PROTOCOL.md`, `p5b0_config.py`,
  `p5b0_guard.py`, `p5b0_common.py`, `p5b0_sampling.py`, `p5b0_fitting.py`,
  `p5b0_statistics.py`, separated stage modules
  `p5b0_stage_a_training.py`, `p5b0_stage_b_independent_verify.py`,
  `p5b0_stage_c_test_qualification.py`, `p5b0_stage_d_prediction.py`,
  `p5b0_stage_e_scoring.py`, `p5b0_verify.py`, `test_p5b0.py`,
  `P5B0_TRAINING_EXECUTION_RECEIPT.json`,
  `P5B0_IMPLEMENTATION_VERIFICATION.md`, `P5B0_INDEPENDENT_REFIT_REPORT.md`,
  `P5B0_RESOURCE_LEDGER.md`, `P5B0_EVALUATION_FREEZE.md`,
  `P5B0_SCIENTIFIC_DECISION.md`. Verified P5-A protocol/SAP unchanged:
  primary B1440 N=3/9 band-power vs frozen pretrained CBraMod, four discovery
  training universes, 12 BIBD draws, full-support placement, Arm A matched
  participant-grouped selected alpha, common-reference NMSE; supporting B720
  and Arm C-fixed rho=0.01 controls preserved. Fresh final readiness receipt
  `67a88193…03c57d`; Stage A training-only fit `run_04` completed exact 768
  outer configurations / 1,152 Arm-A inner partitions on only the verified
  12-participant/15-scan training role, archived private artifacts and emitted
  public aggregate receipt (SHA-256 `8ffde696…da0b9b0`, 768 artifacts,
  `272,956,416` artifact bytes, private fit manifest SHA-256
  `ec83c7dc…667e6d`). Independent Stage B `run_04` PASS with 0 failures across
  768 outer sklearn Ridge refits/1,152 inner partitions/384 curves (all
  differences far below predeclared tolerances; report SHA-256
  `450cc92a…a74acbf7`); earlier failed precision attempt `run_03` and all
  superseded fit attempts preserved in private root and repair ledger; no
  tolerance/protocol change. CPU-only caps satisfied (conservative ≤1.45
  allocated-equivalent core-h ≤8; final retained private storage
  `829,421,413` B ≤5,000,000,000 B across preserved attempts); zero GPU,
  transfer, new checkpoints or neural training. Future Stage C/D/E implemented
  and synthetic-fixture-tested only, failing closed without valid future
  P5-B1 authorization/readiness/private allowlist; no production P5-B1
  authorization files installed. No locked-test/development NeuroBOLT payload
  or private test manifest accessed; no scientific test outcome exists.
  (At that stage's close P5-B1 was not yet authorized/executed; historical
  status superseded by completed P5-B1 and P6-A0 — see current status at top.)
  P5-A accepted in principle and P4-S0 NO-GO remain preserved.
- **P5-B0-R COMPLETE — BOUNDED EVALUATION IMPLEMENTATION FIDELITY AUDIT,
  REPAIR AND SYNTHETIC/ADVERSARIAL VERIFICATION; STOP AFTER P5-B0-R.** Starting
  from P5-B0 commit `af16587…`; provisionally accepted P5-B0 training-only
  fitting/independent refitting and all successful/failed attempts, original
  receipts, frozen scientific design and private artifacts were preserved (no
  768-fit rerun). All four reviewer findings were independently confirmed:
  original Stage C decoded/packaged targets before Stage D; Stage C depended
  on external `data_loader` with incomplete production extraction; Stage D
  defaulted to stale `run_01` rather than accepted `run_04`; guard trusted
  declared hash agreement/PASS flags without underlying provenance. Repaired
  under `pilot/transfer/p5/` with new superseding
  `P5B0R_EVALUATION_CONFIG.json`, `p5b0r_provenance.py`,
  `p5b1_production_loader.py`, updated `p5b0_guard.py`, `p5b0_statistics.py`,
  `p5b0_stage_c_test_qualification.py`, `p5b0_stage_d_prediction.py`,
  `p5b0_stage_e_scoring.py`, `test_p5b0.py`, new `test_p5b0r.py`, six
  `P5B0R_*.md` deliverables and `P5B0R_EVALUATION_CODE_HASHES.json`
  (`P5B0R_EVALUATION_CONFIG.json` SHA-256 `055adc75…c7698`). Stage C is
  EEG-only and never reads/decodes/archives targets; production loader verifies
  pinned release/CBraMod source revisions, object checksums, 26 channels, units,
  R149 event-preserving 250→200 Hz resampling, 0.5-Hz high-pass,
  inclusive-endpoint 3201-sample centering, Welch bands/flattening, official
  CBraMod checkpoint/CPU eval/inference-mode `/100` scaling/800-d pooling,
  567-frame indices/501 support and release-direct target ROI order/QA
  (production EEGLAB format path tested with synthetic checksum-bound fixtures
  and MNE parser boundary mock; synthetic raw fixture adapter restricted to
  synthetic temp fixtures). Stage D resolves accepted `run_04` only through
  verified accepted receipt/fit-manifest/independent-report/reference-variance/
  artifact hashes and exact target-free feature schema; Stage E verifies the
  complete prediction manifest/file/hash/coverage freeze before issuing a
  `PredictionFreezeToken`; target loader verifies source-object checksum before
  decoding target values and target QA, consumes exclusive private one-shot
  state blocking repeated scoring across output directories, records trace-
  derived actual order/exposure flags, stops without substitution/outcome
  exclusions on technical failure; complete SAP secondary metrics/rankings/
  descriptive/CI fields implemented without changing primary endpoint/
  classification. Final verification: 9 `py_compile` PASS; **23/23 synthetic/
  adversarial tests PASS** (8 preserved P5-B0 training tests + 15 new P5-B0-R
  tests) in `59.718 s`; read-only real run_04 provenance verification PASS
  (768/768 accepted artifact hashes/sizes exact; accepted public training
  receipt `8ffde696…da0b9b0`, fit manifest `ec83c7dc…667e6d`, independent
  report `450cc92a…a74acbf7`, reference variances `41c7d4b3…2991`, allocations
  `abde39d6…89`, original readiness `67a88193…03c57d` preserved);
  original P5-B0 evaluation config unchanged at `400edf6f…d08ee3` and
  superseding code/config hashes recorded separately. CPU-only repair/
  verification conservatively <0.15 additional allocated CPU-core-hours
  (≤2 cap); retained private storage `829,421,413` B unchanged (≤5,000,000,000
  B); zero GPU/transfer/checkpoints/neural training; no real locked-test/
  development source/feature/target/private test manifest opened; no real
  scientific outcome scored; production P5-B1 authorization/readiness/
  allowlist not created. Remaining blockers: separate explicit P5-B1
  authorization/readiness/private allowlist given v2 schemas and immutable-
  split reconciliation; authorized real production source/release-metadata
  paths; real EEGLAB parser/GPU-autocast parity proposal if required (no GPU
  job executed); explicit review of production budget-local training-role
  reference read path; one-shot governance/no-retuning. P5-A accepted in
  principle and P4-S0 NO-GO preserved.
- **P5-B0-Q COMPLETE — FINAL REAL-DATA PRODUCTION FIDELITY QUALIFICATION
  (bounded; training-role only); QUALIFICATION PASS; recommendation GO for
  separate P5-B1 authorization review; STOP AFTER P5-B0-Q.** Deliverables under
  `pilot/transfer/p5/`: `P5B0Q_HISTORICAL_FEATURE_AUDIT.md/.json`,
  `P5B0Q_PRE_EXECUTION_FREEZE.md`, `P5B0Q_REAL_PARSER_VERIFICATION.md`,
  `P5B0Q_FEATURE_PARITY_REPORT.md`, `P5B0Q_PREDICTION_PARITY_REPORT.md`,
  `P5B0Q_TARGET_AND_REFERENCE_VERIFICATION.md`, `P5B0Q_RESOURCE_LEDGER.md`,
  `P5B0Q_FINAL_READINESS_DECISION.md`, `P5B0Q_CONFIG.json`,
  `P5B0Q_EVALUATION_CONFIG.json` (SHA-256
  `20a6c884b87fbdcc78f96d84eb754d17021dd5f5291456a81377ac20110010b8`),
  `P5B0Q_VERIFICATION_RECEIPT.json`,
  `P5B0Q_FEATURE_PARITY_PER_DIMENSION.json`,
  `P5B0Q_EVALUATION_CODE_HASHES.json`, new public-safe
  `p5b0q_qualification.py`, `p5b0q_parity.py`,
  `p5b0q_gpu_extract.sbatch`, updated loader/guard/stage-E/provenance and
  tests. Independently audited actual historical P0/P3 extraction source/cache/
  environment and official CBraMod contract; froze metadata-only 3-scan/3-
  participant selection (both available recording lengths; private selection
  SHA-256 `35fb66f9…3171f2`), historical CUDA-autocast fp16 batch-16 inference
  settings, tolerances/criteria and resource caps before fresh extraction.
  Real MNE EEGLAB `.set/.fdt` parsing after source checksum verification and
  historical reference comparison on the 3 selected training scans matched
  exactly (locked 26 channels, 250→200 Hz event-preserving resampling, R149
  triggers 575/567 frames/support 33–533, discrete metadata, filtered centered
  waves and band-power max abs diff `0.0`). Fresh features regenerated on one
  isolated NVIDIA RTX A6000 job (`15449326`, elapsed 66 s; verified historical
  Python 3.11.5/torch 2.12.1+computecanada/CUDA 13.2/NumPy 2.4.2/SciPy 1.17.0/
  pandas 2.3.3/MNE 1.12.1, `torch.autocast("cuda")` default fp16, batch 16,
  checkpoint `0792cb80…157178`, state `077f9978…aefe438` before/after) achieved
  exact feature parity vs accepted historical caches over all 567 frames and
  501 support frames for both band-power (520-d) and pretrained CBraMod
  (800-d): shape/dtype float32 exact, max abs/mean abs/RMSE/relative RMSE/
  training-standardized discrepancies all `0.0`, all 520+800 per-dimension
  checks pass, cosine `≈0.9999999999999` (floating rounding), 0 tolerance
  failures; fresh feature archive SHA-256
  `43d6bc9a49dd173a4f4f6344109a03313e979f5b65d38ec953fa41f74e946140`.
  All 768 accepted `run_04` frozen configurations (384 each family/budget/arm)
  verified numerically prediction-identical on the 3 training scans over all
  567 frames and 501 support frames: max abs/RMSE/relative RMSE/relative
  elementwise diffs all `0.0`, 0/768 failures; numerical parity only with no
  targets/outcomes/accuracy/NMSE/scientific comparisons or refit, and all 768
  artifacts byte-identical. Real release-direct target parser/QA verified on all
  15 training-role targets (target checksum before decode trace order, exactly
  two global columns + ordered 64-ROI digest, row count 575/selected 567×64
  finite, production float64 cast float32 bitwise equal historical accepted
  targets, max abs diff `0.0`) with no production prediction token created.
  Frozen budget-local reference archive (192 allocations ×64 ROI population
  means/variances, support 33–533) computed from accepted allocations +
  verified training targets and independently reconstructed with max abs/rel
  diff `0.0`/`0.0`; private immutable archive SHA-256
  `14ce89d546e03e9561c8b2f50010de9b817acdd72282f0d431d41db97ce283f3`
  (`212,732` B) + metadata SHA-256
  `ff14423e3051df9da79cc73167f88d9518122ce0baf04906fe1c278e914bfb7f`
  (`1,396` B) bound into superseding config; secondary budget-local NMSE
  denominator only, never fitting/model-selection/primary common-reference
  endpoint; Stage E consumes verified frozen archive instead of reconstructing
  training caches after target exposure. Superseding production config binds
  historical CUDA-autocast environment/inference settings, frozen archive/
  metadata/allocation correspondence, accepted training provenance, frozen
  common-reference variances, superseding evaluation code hashes, immutable
  split provenance, prediction-before-target isolation and exclusive one-shot
  scoring; loader preserves original CPU implementation (`encode_cbramod_features`)
  for history/synthetic tests and refuses CPU fallback in production. Final
  verification: 9 compile checks PASS; **27/27 synthetic/adversarial tests PASS
  in 61.829 s** (8 P5-B0 + 15 P5-B0-R + 4 new P5-B0-Q) including complete C/D/E
  and read-only real 768-artifact/archive checks; all 768 accepted artifacts
  byte-identical. Resource caps: 3 fresh training scans; GPU actual `0.01861`
  / requested upper bound `0.16697` GPU-hours including transparent failed
  launcher attempt (≤0.25); known CPU process ~0.032 core-h, conservative bound
  ≤0.25 core-h (≤2.0); private storage `839,722,454` B (≤5,000,000,000 B);
  zero transfer/checkpoints/neural training/refits/scientific scoring. All
  historical receipts/original configs preserved; no locked-test/development
  access; no production P5-B1 authorization/readiness/allowlist or token
  created. (At that stage's close P5-B1 was not yet authorized/executed;
  historical status superseded by completed P5-B1 and P6-A0 — see top current
  status.) P5-A accepted in principle and P4-S0 NO-GO remain preserved.
- **P5-A COMPLETE & ACCEPTED IN PRINCIPLE** — confirmatory validation strategy
  and protocol audit only; deliverables under `pilot/transfer/p5/`; no
  execution was authorized by P5-A itself.
- **No independent external validation result exists.**
- **No new locked-test or development NeuroBOLT data access is authorized.**
  The five development participants/six scans remain closed; the five
  locked-test participants/eight scans are **EXPOSED** by completed P5-B1 and
  unavailable for new model selection, feature extraction, random controls or
  scientific evaluation. Do not open signals, features, targets, predictions,
  outcomes or private manifests for new work. P5-B1 was authorized/executed
  exactly once and is complete; do not rerun/extend it or reset its consumed
  one-shot state. Any future work requires separate explicit reviewer
  authorization and a fresh governance/protocol chain.
- **P6-A1 COMPLETE — technical runtime qualification only; independent
  verification PASS; STOP after P6-A1.** All 17 required P6-A1 deliverables
  and independent verifier/receipts under `pilot/transfer/p6/p6a1/`; C1/C2/F1/
  F2/M1/M2 accepted as technical runtime-qualified representations under v4
  contracts; F3/F4 `CONDITIONAL_TECHNICAL_GATE_FAILED` as above; P6-A1b/P6-B0/
  P6-B1/P6-C/P6-D/P7 **NOT AUTHORIZED**; no scientific BOLD-prediction,
  training, fitting/scoring, full-cohort extraction, exposed/development access,
  external neural payload, ACM MM modification or automatic progression.
- **P6-A0 COMPLETE — STOP after P6-A0 (historical stage; preserved).** Source inspection, metadata
  retrieval, lightweight local verification and planning only; no dataset
  payload acquisition, checkpoint download, GPU job, scientific fitting/
  scoring, development/exposed-test access, shared-env change or ACM MM change.
  P6-A1 is proposed only (scope/caps in
  `pilot/transfer/p6/P6A0_NEXT_STAGE_PROPOSAL.md`) and is **NOT AUTHORIZED**;
  do not automatically proceed to P6-A1 or later stages.
- **ACM MM is a separate branch/worktree/research scope** (`codex/acmmm-mm11`,
  `.work/acmmm-mm11`, read-only from this branch); do not modify ACM MM files,
  branches, shared environments, active jobs, private caches/outcomes or
  sealed manifests.

## P5-B0 authorization completed (no new experiment authorized now)

The bounded P5-B0 training-only scope below was completed and is now closed;
it is preserved as the scope record, not an active authorization for further
experiment execution. P5-B0-R bounded evaluation audit/repair/verification,
P5-B0-Q bounded training-only real-data production fidelity qualification and
P5-B1 bounded one-shot locked-test internal confirmation/independent
verification are also complete and closed. The locked-test partition has been
exposed by P5-B1 target access. No further locked-test or development access,
P5-B1 rerun/additional locked-test analysis, external validation or further
experiment is authorized now.

- Read-only source-level implementation audit of actual P0/P3 source paths,
  feature/target contracts, Ridge primitives, allocation algorithms, seed
  serialization, scoring and independent replay code; record discrepancies
  and stop if resolution would change the scientific protocol.
- Implement dedicated P5-B0 code/config/tests/docs under `pilot/transfer/p5/`
  with separated stages: A training-only readiness/fitting; B independent
  training-only verification; C future locked-test technical qualification/
  feature extraction (synthetic-only, fail-closed); D future prediction
  generation using frozen fitted artifacts (synthetic-only, fail-closed);
  E future one-shot target decoding/scoring/statistics (synthetic-only,
  fail-closed); dedicated stage-specific role guard and private run directory.
- Synthetic/regression verification including deliberately invalid fail-closed
  fixtures; independently refit all 768 outer configurations using a separate
  reference implementation; reconstruct allocations/inner partitions/selection
  curves/scalers/coefficients/effective df/predictions with predeclared
  tolerances; training-only execution using only existing verified training-
  role caches (12 participants/15 scans) after cache/feature/target/role/
  source hash checks; archive required private artifacts and hashes.
- Prepare exact future P5-B1 evaluation protocol/config/authorization
  requirements; update MEMORY/CURRENT_STAGE/TRANSFER_PROGRESS and registries;
  public-safe aggregate receipts/docs only; commit/push on `codex/t0-transfer`
  only. CPU-only ≤8 allocated CPU-core-hours, peak private storage
  ≤5,000,000,000 B.

## Not authorized now (and unchanged historical prohibitions)

- Any further locked-test or development NeuroBOLT signal/feature/target/
  prediction/outcome/private-manifest access, P5-B1 rerun/additional locked-test
  analysis, role release or outcome scoring/extraction/publication without a
  separate explicit reviewer authorization and fresh readiness/allowlist chain;
  the five locked-test participants/eight scans are now EXPOSED, not untouched;
  no unlocking existing historical guards.
- Any ds006040 or ds003768 acquisition/transfer/access, release/inspection of
  the 12 sealed ds006040 participants or private ACM MM data/caches/outcomes/
  sealed manifests; no provider payload acquisition.
- GPU/Slurm jobs (the bounded P5-B0-Q, P5-B1 and P6-A1 scheduler-compliant
  isolated A6000 jobs are complete and closed; no further GPU job is authorized now),
  new data transfer, new checkpoints, neural training/fine-tuning, additional
  representations/architectures/budgets/hypotheses or adaptive analyses; no
  modification to historical guards to globally permit test access; no
  modification to existing private run directories/caches/checkpoints/raw
  data.
- Rerunning NATVIEW or any P4-B2/P4-B3/revised external experiment or matched
  bridge; modifying ACM MM artifacts, `main`, other branches, shared
  environments, active jobs or historical experiment artifacts.
- Deleting/relocating historical executable scripts/configs/tests/results/
  receipts, rewriting history, force-pushing, destructive cleanup or branch
  deletion.
- Treating an untested central hypothesis as scientifically rejected, or
  treating technical dataset incompatibility as scientific falsification.

## Active scripts/dependencies and evidence

Use [docs/SCRIPT_REGISTRY.md](docs/SCRIPT_REGISTRY.md) and
[docs/EVIDENCE_REGISTRY.md](docs/EVIDENCE_REGISTRY.md). Active primary
evidence is P1–P3 and P4-B0; P5-B0/P5-B0-R/P5-B0-Q are completed
training-only/real-training-qualification implementation phases, and P5-B1 is
a completed bounded one-shot locked-test internal confirmation with independent
read-only verification (frozen classification
`INTERNAL_HELD_OUT_DIRECTIONAL_CONFIRMATION_BOUNDED`; locked-test partition
EXPOSED; P5-B0-Q superseding config/code ledger preserved; P5-B1 public
results/verification receipts under `pilot/transfer/p5/P5B1_*`). Shared
verified dependencies are the P0/P3/T1
common feature/target/role contracts and existing verified caches/checkpoints
documented there. Historical scripts/launchers are indexed in
[docs/LEGACY_INDEX.md](docs/LEGACY_INDEX.md) and must not be launched without
new authorization. Mandatory source-fidelity, verification, privacy and
evaluation-isolation rules remain in [AGENTS.md](AGENTS.md),
[pilot/SELF_AUDIT_PROTOCOL.md](pilot/SELF_AUDIT_PROTOCOL.md),
[pilot/BASELINE_FIDELITY_GATE.md](pilot/BASELINE_FIDELITY_GATE.md), and
[docs/CROSS_PROJECT_BOUNDARY.md](docs/CROSS_PROJECT_BOUNDARY.md).

## Historical exact next action (P6-A1 — superseded by P7-R0; preserved)

**P6-A1 COMPLETE — STOP after P6-A1. P6-A1b, P6-B0, P6-B1, P6-C, P6-D, P7
and all subsequent stages are NOT AUTHORIZED.** Commit/push verified
public-safe P6-A1 deliverables and permitted state/registry updates to
`codex/t0-transfer` (draft PR #3), verify live remote HEAD and PR head, and
preserve all P1–P5/P6-A0 historical artifacts, P5-B1 frozen classification and
exposed locked-test status, consumed one-shot state (`SCORING_COMPLETE`),
accepted `run_04` artifacts, P4-S0 NO-GO, NATVIEW infeasibility, ACM MM
isolation and all private receipts/failed attempts. P6-A1 performed only
bounded technical source/implementation/runtime qualification with three
authorized training-role scans/EEG inputs/timing; no BOLD target decode, no
scientific fitting/scoring, neural training, full-cohort extraction, five-seed
random-control execution, development/exposed-test access, new neural payload
acquisition, shared-environment change or ACM MM modification. See
`pilot/transfer/p6/p6a1/P6A1_QUALIFICATION_MATRIX.json`,
`P6A1_VERIFICATION_RECEIPT.json`, `P6A1_INDEPENDENT_VERIFICATION_REPORT.md`,
`P6A1_MODEL_FIDELITY_REPORT.md`, `P6A1_HARMONIZATION_VERIFICATION.md`,
`P6A1_TEMPORAL_POOLING_VERIFICATION.md`, `P6A1_SOURCE_CHECKPOINT_LEDGER.json`,
`P6A1_RESOURCE_LEDGER.md`, `P6A1_QUALIFICATION_CONFIG.json` (v4),
`P6A1_QUALIFICATION_PROTOCOL.md` (v4) and `P6A1_NEXT_STAGE_PROPOSAL.md`.
Do not automatically proceed to optional P6-A1b REVE qualification (license
acceptance not provided; NOT AUTHORIZED), P6-B0/P6-B1/P6-C/P6-D/P7, external
validation, rescue, exposed/development payload access, additional data
acquisition, new checkpoints/training/fitting/scoring or ACM MM changes. Any
future work requires separate explicit researcher authorization and a fresh
governance/protocol chain; preserve all historical receipts and constraints.


## Historical exact next action (P7-R0 — superseded by P7-A2-P; preserved)

**P7-R0 COMPLETE — decision `P7R0_COMPLETE_DIFFERENT_DATASET_QUALIFICATION_RECOMMENDED`; STOP after P7-R0. P7-A2, P7-A1b, external acquisition, real-data qualification, replication execution, model extraction/fitting/scoring, GPU jobs and all subsequent stages are NOT AUTHORIZED without separate explicit researcher authorization.** Commit/push verified public-safe P7-R0 deliverables and permitted governance/registry updates to `codex/t0-transfer`, verify local/remote PR #3 head and clean worktree, preserve all historical decisions/exposure restrictions/frozen artifacts. Recommended next action (proposal only): Option 2 — separate P7-A2 bounded technical qualification for EBRAINS Charité 50 (`10.25493/rsfp-ps6`) after Gate 0 access/DUA/license/exposure/pretraining-overlap clearance; no fallback or acquisition starts automatically.


## Exact next action (P7-A2-P)

**P7-A2-P COMPLETE — decision `P7A2P_NOT_READY_FOR_PILOT_REVIEW_ACCESS_METHODOLOGY_RESOURCE_BLOCKERS`; STOP after P7-A2-P. P7-A2-E, external acquisition, replication, fallback datasets, model extraction/fitting/scoring, GPU and all subsequent stages are NOT AUTHORIZED without separate explicit researcher authorization.** Commit/push verified public-safe P7-A2-P deliverables and permitted governance/registry updates to `codex/t0-transfer`; verify local/remote PR #3 head and clean worktree; preserve all historical decisions/exposure restrictions/frozen artifacts. Before any new P7-A2-E authorization researcher must (1) complete EBRAINS account/DUA/restricted-access request and confirm selective 3-participant download/exposure/license, (2) authorize a versioned prospective methodology remediation addressing gradient AAS `(4,4)` narrowband distortion on fresh independent held-out synthetic fixtures and real-data BCG/overlap gates, (3) obtain FreeSurfer license and approve revised conservative resource caps or measured staging. No fallback or acquisition starts automatically.


## Exact next action (P7-A2-R closeout)

**STOP after P7-A2-R.** Commit/push verified public-safe P7-A2-R deliverables and governance updates; verify local/remote/PR #3 HEAD and clean worktree. P7-A2-E, external acquisition/replication, fallback execution, container download, GPU, checkpoints, model extraction/fitting/scoring and new NeuroBOLT experiments remain NOT AUTHORIZED. Before any future stage: preserve gradient-only synthetic qualification A but repair/reanalyze combined AAS+BCG counterfactual with fixed projector/common projector control; resolve EBRAINS access/DUA/license/selective download/exposure confirmation, FreeSurfer license, resource caps and payload metadata/SDC/slice-timing/dummy decisions; fresh explicit researcher authorization required. Do not rerun historical plans or modify frozen/historical artifacts.


## Exact next action (ICME-R0 closeout)

**STOP after ICME-R0.** Commit/push verified public-safe ICME-R0 deliverables and permitted governance/registry updates to `codex/t0-transfer`; verify local/remote/PR #3 HEAD and clean worktree. Preserve all historical decisions, frozen artifacts, P7-A2-R combined AAS+BCG INSUFFICIENT_EVIDENCE defect, P7-A2-E NOT READY/NOT AUTHORIZED, P4/P5/P6 decisions, locked-test EXPOSED/unavailable one-shot state, development CLOSED, ds003768 pilots exposed, NATVIEW/ds006040 restrictions, ACM MM isolation and F3/F4 blockers. No payload acquisition/preprocessing/container/GPU/checkpoints/model fitting/scoring/external replication or automatic progression is authorized by ICME-R0. Any future stage requires explicit researcher authorization and fresh access/license/resource/protocol freeze and independent verification.


## Exact next action (ICME-R2A closeout)

**STOP after ICME-R2A.** Commit/push verified public-safe ICME-R2A deliverables and permitted governance/registry updates to `codex/t0-transfer`; verify local/remote/PR #3 HEAD and clean worktree. Preserve all historical decisions, frozen artifacts, P7-A2-R combined AAS+BCG INSUFFICIENT_EVIDENCE defect, P7-A2-E NOT READY/NOT AUTHORIZED, P4/P5/P6 decisions, ICME-R0 deliverables/receipt, locked-test EXPOSED/unavailable one-shot state, development CLOSED, ds003768 pilots exposed, NATVIEW/ds006040 restrictions, ACM MM isolation and F3/F4 blockers. ICME-R2A pilots are technical-pilot exposed and permanently ineligible for untouched evaluation; no cohort-wide eligibility or external validation claim. No cohort expansion, fMRI preprocessing/fMRIPrep execution, replication, other datasets, model extraction/fitting/scoring, GPU/containers/checkpoints, raw AAS/BCG reprocessing, outcome access, literature review or manuscript work is authorized. Any future stage requires explicit researcher authorization and fresh access/license/resource/protocol/provenance freeze and independent verification.