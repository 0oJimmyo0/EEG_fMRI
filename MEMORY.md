## Latest: ICME-R23C COMPLETE — Final Editorial and Scientific Consistency Pass (2026-12-29)
- Branch `codex/t0-transfer`; starting HEAD `eb2b906d087c27f9691ae2289da022f15b059af2`. No new experiments/data/fitting; legacy `render_r19a_figures.py` edit preserved unstaged.
- **Definitions/semantics:** explicit `G_{39}^{(r)}(m,a)=r(m,a,N_9)-r(m,a,N_3)`, minimization/maximization and `D^{(r)}` clarified; Supplement S2 aligned; temporal claims qualified (raw correlation vs Pearson interaction; full-shift averaging vs restricted shifts; attenuation vs removal); RQ2 heading updated. Intuitive candidate training pool, shared reference variance, prediction energy, Adaptive CV vs matched-df, and ΔG → D transition added.
- **Editorial:** 125-word abstract retains 20 N6 vs 5 N9 split and retrospective threshold; removed prevalence/widespread-practice claims; related work differentiates recent benchmarks; Limitations scientific with implementation details moved to Supplement S13/Table S17; practitioner guidance ends manuscript.
- **Visual:** Fig. 1B shared-time original/shifted schematic with identical fixed predictions; Fig. 4 synthetic label readability and individual-gain vs interaction CI clarification; Fig. 2/3/Fig. S1 unchanged byte-identically; all data unchanged.
- **Verification/deliverables:** `pilot/transfer/icme_r23c/r23c_verify.py` **18/18 PASS**; main 6 / supplement 9 pages clean official build; `overleaf_icme2027_r23c.zip` clean-build parity; changelog + report + ledger + receipt; `render_r23c_figures.py` and R23C Figs. 1/4; scoped commit/push, remote HEAD verified, Overleaf synced/fresh-clone build verified. **STOP after ICME-R23C; do not submit.**

---

## Latest: ICME-R23B COMPLETE — Visual Communication and Residual Clarity Corrections (2026-12-29)
- Branch `codex/t0-transfer`; starting HEAD `9b62a844b4c78d1f878b64dd4a8ae56e0edce745`. Zero new experiments/fitting/scoring/downloads/GPU/private-data access; legacy `render_r19a_figures.py` edit preserved unstaged.
- **Figures:** new `render_r23b_figures.py` generated vector PDF/SVG/PNG Fig. 1–4 + Supplement Fig. S1 and updated before/after contact sheet + grayscale check; intuitive cohort-separated schematics, 30-seed fixed-allocation conflict and separate historical bootstrap, CBraMod baseline curves, energy/alignment/Pearson panels, large real-data panel with 19/26-channel labels and separate real 0.773% vs synthetic 5.75% regret. Comparator attribution moved to Supplement Fig. S1.
- **Text/tables:** `+0.004487` estimand corrected and clarified distinct from ΔG/D; redraws vs inner-CV variation distinguished; D^(r) clarified; project jargon replaced; 125-word abstract; Table 1 reordered/simplified; Table 2 controls/takeaway clarified; self-contained captions; Supplement S1 corrected and Fig. S1 added.
- **Verification:** `pilot/transfer/icme_r23b/r23b_verify.py` **24/24 PASS** with independent plotted-data recomputation, semantic/caption/reference checks, clean official-template build (main 6 / supplement 9 pages), PDF font/anonymity checks, ZIP parity build, and preservation checks; all pages/figures/grayscale inspected. Report + remaining readability issues documented.
- **Deliverables:** `paper/icme2027/{main.tex,supplement.tex,main_anonymous_icme2027.pdf,supplement_anonymous_icme2027.pdf,overleaf_icme2027_r23b.zip,R23B_BEFORE_AFTER_CONTACT_SHEET.png,render_r23b_figures.py,figures/fig*_r23b.*}`; `pilot/transfer/icme_r23b/*`; updated records. Scoped changes committed/pushed `codex/t0-transfer`, remote HEAD verified; Overleaf project `6b2ec2cd1bdca6126f77ce9e` synced and fresh-clone build verified. **STOP after ICME-R23B; do not submit.**

---

## Latest: ICME-R23A COMPLETE — Main Manuscript Clarity and Narrative Restructuring (2026-12-29)
- Branch `codex/t0-transfer`; starting HEAD `d990de67de873add20e4d2ebece8ab0ee43ecb92`. Zero new experiments/fitting/scoring/downloads/private-data access; title/figure assets frozen; legacy renderer edit preserved unstaged.
- **Narrative:** central question *Can linear probes reliably guide paired-data allocation?* throughout abstract/introduction/conclusion; intro opens with 360-paired-observation example and defines paired observation, EEG/fMRI, B, N_k, frozen probes, participant-duration tradeoff, gap, and RQ1 stability→RQ2 temporal specificity→RQ3 usefulness.
- **Clarity/simplification:** representations/Ridge/penalty rules and allocation strategy vs realized training draw vs inner-CV variation vs evaluation bootstrap precede G39/G69, ΔG, D; plain-language NMSE/zero-vs-one/r/R²/usefulness/matched-df/reversal/useful-disagreement/signs/regret definitions; descriptive model names in body; full conditional null-energy derivation moved to S4; exact seeds/AG(2,3)/duplicates/omission counts/secondary controls/historical readout gaps in supplement (S3 gains historical gaps). Results finding-first with explicit transitions; RQ1 20 N6 vs 5 N9 high-support conflict; RQ2 persistent energy/shift alignment/external controls; RQ3 N9/N6 useful disagreement/0.773% regret/retrospective scope + concise random/synthetic qualifiers.
- **Metrics/verification:** words 3307→3283; abstract 143→142; internal identifiers 23→4 (caption mappings only); seed tokens 3→0; AG mentions 1→0; omission tokens 6→0; 15/15 citations; 13 supplement sections/tables S1–S17; main **6 pages**, supplement **9 pages**, zero warnings; `pilot/transfer/icme_r23a/r23a_verify.py` **26/26 PASS** with receipt/claim ledger/clarity audit/final report; all 15 pages visually inspected; R23A ZIP clean-built to 6/9.
- **Deliverables/closeout:** `paper/icme2027/{main.tex,supplement.tex,main_anonymous_icme2027.pdf,supplement_anonymous_icme2027.pdf,overleaf_icme2027_r23a.zip}`; `pilot/transfer/icme_r23a/*`; updated `CURRENT_STAGE.md`/`MEMORY.md`; scoped changes committed/pushed `codex/t0-transfer`; remote HEAD verified. **STOP after ICME-R23A; do not submit.**

---

## Latest: ICME-R22 COMPLETE — Final Corrections and Submission Freeze (2026-12-29)
- Branch `codex/t0-transfer`; starting HEAD `8ab4086842103e9bae587d504e40e0732a9f8dfc`. **No new experiments/fitting/scoring/downloads/GPU/private-data access; not submitted to conference; figure designs frozen; legacy renderer edits preserved unstaged.**
- **Bounded fixes:** joint three-seed δD=+0.001402/δF1=+0.000154/δC1=−0.001248 and 89.0% attribution separated from six-run directional counts (6/6, 6/6, 4/6); omission counts identified as ΔG39/ΔG69; 0/120 nested-protocol comparisons qualified vs 5/30 CV-only (0/9 and 0/15 preserved); Fig.2 caption production commentary/operational jargon removed while figures remain byte-identical; supplement refs corrected; uncited bib entry removed.
- **Writing/visual:** 143-word accessible abstract; polished transitions/conclusion; Discussion + Limitations finish on page 5 (page 6 Fig.4/disclosure/references only); Table 1 ragged-right, Table 2 retained; Supplement S5 keeps offset-removal endpoint detail.
- **Verification:** main **6 pages**, supplement **9 pages**; clean official template build zero warnings; `pilot/transfer/icme_r22/r22_verify.py` **45/45 PASS** with `R22_INDEPENDENT_VERIFICATION.json`, `R22_CLAIM_EVIDENCE_LEDGER.csv`, `R22_SUBMISSION_CHECKLIST.md`, `R22_FINAL_REPORT.md`; independent Eq.(1)–(3) fixtures, denominators, citations, supplement refs, official rules, clean workspace and R22-ZIP rebuilds; all 15 pages visually inspected.
- **Deliverables:** `paper/icme2027/{main_anonymous_icme2027.pdf,supplement_anonymous_icme2027.pdf,overleaf_icme2027_r22.zip,main.tex,supplement.tex,references.bib}`; `pilot/transfer/icme_r22/*`; updated records; scoped changes committed/pushed `codex/t0-transfer`, remote HEAD and Overleaf parity verified. **STOP after ICME-R22; do not submit.**

---

## Latest: ICME-R21C COMPLETE — Technical Corrections and Final Academic Polish (2026-12-29)
- Branch `codex/t0-transfer`; starting HEAD `f4028a26bb0cb7be8e3595c10a84043d6bbb0e73`. No new experiments/fitting/scoring/downloads/GPU/private-data access; legacy renderer edits preserved unstaged.
- **P0 fixes:** Eq.(3) checked against R12B/S4 with m/q/L_lambda definitions; removed "shrinkage raises null energy"; explained nonzero design-/penalty-dependent null energy with fixed-V/target-independent-λ caveats (independent numeric fixture added); abstract/RQ2/Discussion distinguish shift-invariant prediction energy from alignment-driven δD; original 0/9 qualified vs expanded 5/30 N9; useful disagreement requires distinct preferences AND both probes passing all available allocation gates; Fig.2B-C/Fig.3B reference actual designs.
- **Writing/visual:** 138-word accessible abstract without internal notation; strengthened gap/transitions/finding-led results; RQ3/Discussion simplified with inventories/duplicates/PCA/seed IDs moved to supplement; brief synthetic construction in main; Fig.1 preserved byte-identically; Fig.2C axis 0–1/outside annotations; Fig.3 simplified; Fig.4 encoder names/N6-N9 directions/simplified legends/offset sensitivity in S5; Table1 short ragged-right; Table2 retained; no orphaned conclusion/limitations on page6.
- **Verification:** main **6 pages**, supplement **9 pages**; clean template build zero warnings; `pilot/transfer/icme_r21c/r21c_verify.py` **35/35 PASS**, `R21C_INDEPENDENT_VERIFICATION.json` + claim ledger; independent Fig.2–4 data audit; ZIP clean-built 6+9; all pages/figures inspected.
- **Deliverables:** `paper/icme2027/{main.tex,supplement.tex,main_anonymous_icme2027.pdf,supplement_anonymous_icme2027.pdf,overleaf_icme2027_r21c.zip,R21C_VISUAL_REVIEW_SHEET.png,render_r21b_figures.py,figures/fig{2,3,4}*}`; `pilot/transfer/icme_r21c/*`; updated `CURRENT_STAGE.md`/`MEMORY.md`; commit/push scoped changes, remote HEAD verified. **STOP after ICME-R21C.**

---

## Latest: ICME-R21B COMPLETE — Comprehensive Manuscript, Figure, and Table Revision (2026-12-29)
- Branch `codex/t0-transfer`; starting HEAD `3a0988e18be50e82fd3493fa74749f2db539f70b`. Zero new experiments/fitting/scoring/GPU/downloads/private-data access; legacy user renderer edits preserved.
- **Corrected claims:** multi-arm 146/432 = primary 64/162 + global 1/90 + bridge26 46/72 + PCA 35/108 (sums verified); ΔG39 LOO/LOFO 0/48, 0/16; ΔG69 0/48, 1/16; G39 wording corrected (all four focus means positive; 3/4 CIs exclude zero; ordered F1 crosses zero); all external/table/uncertainty/comparability claims audited.
- **Revision:** main reorganized RQ1–RQ3, abstract 130 words; Figs. 2–4 redesigned from source data at full width (Fig.1 preserved byte-identically); main compact cohort + external-control tables; supplement tables sequential S1–S17; new `render_r21b_figures.py`; title/template/anonymity/disclosure/references preserved.
- **Build/verification:** main **6 pages**, supplement **9 pages**; clean official-template build zero overfull/undefined/error warnings; visually inspected all 15 pages + final figures; `R21B_INDEPENDENT_VERIFICATION.json` **71/71 PASS** with claim ledger and independent figure-data audit; ZIP clean-built 6/9 pages.
- **Deliverables/records:** updated `paper/icme2027/{main.tex,supplement.tex,main_anonymous_icme2027.pdf,supplement_anonymous_icme2027.pdf,overleaf_icme2027_r21b.zip}`, redesigned `figures/fig{2,3,4}*` + `R21B_VISUAL_REVIEW_SHEET.png`, `render_r21b_figures.py`; `pilot/transfer/icme_r21b/*`; `CURRENT_STAGE.md`/`MEMORY.md`; commit/push scoped public-safe changes, remote HEAD verified; legacy `render_r19a_figures.py` edits left unstaged. **STOP after ICME-R21B.**

---

## Latest: ICME-R21A COMPLETE — Integrate R20A/B/C into ICME 2027 Manuscript (2026-12-29)
- Branch `codex/t0-transfer`; starting HEAD `b51042a033011d383fc430eae1024bf9707b5b26`. Manuscript integration only; no new experiments/fitting/scoring/GPU/downloads/private-data access; pre-existing unstaged figure/render edits preserved.
- **Verified headline (R20C per-seed CSV):** 30 predeclared CV-only designs preferences N3/N6/N9 **0/25/5**; winner conditional-bootstrap support ≥95% **25/30 (20 N6, 5 N9)**, cutoff explicitly retrospective; remaining five N6 supports 77.54–92.67%; historical 91.3%, original 0/9, existing 3 (all N6), cumulative 33 (N6 28/N9 5) and expanded 30 kept separate.
- **Manuscript edits:** abstract rewritten 145 words (<150); title/template/anonymity/GenAI disclosure preserved; intro/results/discussion/limitations rewritten around design sensitivity, temporal specificity, useful disagreement; expanded-30 contrasts/uncertainty integrated; NeuroBOLT B1440 A-C disagreements with $G_{69}$ vs $G_{39}$, bridge26 separate, bootstrap disagreement 0.657–0.874, max regret 0.773%, LOO/LOFO 0/48 & 0/16, fold overlap 6/9, retrospective selection/no pretraining claim; P6-C five useful random B720 N3/N9-only reversals + matched controls (40/8; macro J negative 7/8; no pretraining advantage); synthetic existence-only exact counts; R20A corrections all applied (4-fold discovery cohort, baseline wording, N3 invariance qualifier, restricted shifts approximate zero, all three δD CIs cross zero, ROI supervision-budget disclosure, external baseline nuance, no temporal/calibrated predictor); fixed-reference analytical energy formula/assumptions added.
- **Build/verification:** main **6 pages** (exact cap), supplement **9 pages**; clean official-template build zero warnings/overfull/Type3/raster, anonymous; visually inspected all 15 pages; main figure widths reduced to 0.63\textwidth; figure assets untouched; `r21a_verify.py` **88/88 PASS** with claim ledger. Main has no spare headroom; pending R21B: expanded-30 figure update, NeuroBOLT disagreement panel (~0.3–0.4 page), optional Fig4 annotations.
- **Deliverables/records:** updated `paper/icme2027/{main.tex,supplement.tex,main_anonymous_icme2027.pdf,supplement_anonymous_icme2027.pdf}`, `pilot/transfer/icme_r21a/{r21a_verify.py,R21A_CLAIM_EVIDENCE_LEDGER.csv,R21A_INDEPENDENT_VERIFICATION.json,R21A_FINAL_REPORT.md}`, `CURRENT_STAGE.md`, `MEMORY.md`; scoped public-safe changes committed/pushed; remote HEAD verified; figure/render dirty edits left unstaged. **STOP after ICME-R21A.**

---

## Latest: ICME-R20C COMPLETE — Useful Real-Data Allocation Disagreement Audit (2026-12-28)
- Branch `codex/t0-transfer`; starting HEAD `cd430dc2d871a18dedddf5a1490299e5c408191f`; protocol/config/original script freeze committed/pushed **before new calculations** at `1bbf771b985e07c537d36b07f1b5476b11a4dbf2`; frozen files preserved byte-identically. Versioned repair record `R20C_IMPLEMENTATION_REPAIR.json` v1-v5; v5 fixed bootstrap preference denominator; all public outputs regenerated by v5. Explicitly retrospective/outcome-informed; no fitting/scoring/GPU/downloads/dev-test/manuscript changes; pre-existing unstaged manuscript/figures untouched.
- **Eligibility/comparability audit (all checks PASS):** P6-B1/C/D share 12 participants/15 scans/4 disjoint folds (9 fit/3 held; pairwise training overlap 6/9), training manifest/split/allocation bindings/training-only flags; common-reference variance matched; feature standardization train-only ddof=0 zero-var scale1 float64; readout A 13-grid/H historical 11-grid nested/C fixed df rho=.01; same four-criterion gate all 556 rows. PCA 108 conditions/36 trajectories/ranks 64,128/arm A only/4 all-useful trajectories (12 conditions)/0 pairs. Duplicates P6-C pretrained_reused 16 rows/8 trajectories exact max abs diff 0.0 (NMSE/r/R²), unique 540; denominators 556=432/96/28, useful 241 (unique 228), P6-C two-endpoint only (N3/N9, N6 unavailable, no B360), P6-D 28 non-deployable excluded.
- **P6-B1 8 eligible all-allocation-useful pairs (4 base configs, 4 focus A-C B1440):** focus A-C all A prefers N9 / C prefers N6; DeltaG(A-C) means `+0.010171..+0.016796`; 3/4 t-CIs positive (ordered F1 crosses zero), p_sf `.0015–.2524`, bootstrap disagreement `.657–.874`, max regret `.261–.773%`, LOO/LOFO DeltaG sign reversals all 0; N6-vs-N9 `Delta69` means `+.003468..+.007819` (bridge positive CIs; ordered F1/F2 cross zero); all G39 positive so no strict sign reversals; A-H primary F1/F2 arrays exactly identical (max abs 0, nested sensitivity).
- **P6-C (two-endpoint scope N3/N9):** 40 random/pretrained seed-matched comparisons + 8 seed-averaged macro blocks; macro J range `−.004272..+.002960`, 7/8 negative, only 1/8 t-CI excludes zero (F1 C B720 `J=−.002740` CI `[-.004942,-.000538]`, p_sf `.0210`), 0/8 positive; 40 seed J mean 29/40 negative, t-CI pos1/neg5/cross34; endpoint D3 CI pos10/neg3/cross27, D9 pos8/neg3/cross29; no consistent pretraining advantage. Full 24 A/C pairs: 19 all-useful, 9 strict, **5 useful strict B720 random reversals** (F1_seed11; F2_seed11,47,89,137); DeltaG means `+.003489..+.007947`; 2/5 t-CIs positive; bootstrap disagreement `.557–.999`; max regret `.318–.553%`; LOO/LOFO sign reversals 0; N6 unavailable/outcome-selected.
- **ds007216 30 CV-only seeds (5001-5030):** full prefs **N3/N6/N9=0/25/5** (N9 seeds 5014,5016,5019,5024,5027); pairwise N6-vs-N9 25/5; N3-vs-N6 1/29; seed-level d69 (N6-N9) mean `−.00154897` SD `.00183941` range `[-.004996,+.003143]` (25 neg/5 pos); d36 (N3-N6) mean `+.00181140` SD `.00113203` range `[-.000925,+.003522]` (29 pos/1 neg); full preference margin mean `.00160662` SD `.00084727`; pairwise margins N6-N9 mean `.00200198`, N3-N6 mean `.00187306`; identity d69+d36=G max error 0.0. Conditional bootstrap per fixed seed (10k, seed 20261222, shared): d69 CI pos4/neg21/cross5, median support 0; d36 CI pos22/neg0/cross8, median support .99935; G39 pos11/neg5/cross14; t-CI d69 pos1/neg18/cross11; historical seed 20261222 N9, d69 `+.00089982`, d36 `+.00128567`, margin `.00089982`, conditional N9 support `.9128`; 5/30 new seeds N9-pref (conditional N9 support .964–1.0) vs 5/30 ≥ historical; existing 3 N6 separate; cumulative 33 N6/N9 28/5; nested 0/9 separate unchanged.
- **Verification/resources:** `R20C_INDEPENDENT_VERIFICATION_RECEIPT.json` **30/30 PASS, 0 FAIL**; upper-bound campaign CPU **≤0.0116 /3.0 core-h** (analysis v5 .000591 + verifier .000605 + failed v1-v4 upper .010), max 1 worker, 0 GPU/downloads; public safety 0 hits; protected dirty manuscript/figure files preserved.
- **Deliverables/records:** `pilot/transfer/icme_r20c/{R20C_FINAL_REPORT.md,R20C_PROTOCOL_V1.md,R20C_FROZEN_CONFIG.json,R20C_PROTOCOL_FREEZE_MANIFEST.json,R20C_IMPLEMENTATION_REPAIR.json,R20C_RESULTS.json,R20C_P6B1_PAIR_AUDIT.csv,R20C_P6B1_CONTRASTS.csv,R20C_P6C_ENDPOINT_COMPARISONS.csv,R20C_P6C_MACRO_COMPARISONS.csv,R20C_P6C_PAIR_AUDIT.csv,R20C_P6C_PAIR_CONTRASTS.csv,R20C_P6C_FIVE_USEFUL_REVERSALS.csv,R20C_DS007216_PER_SEED.csv,R20C_DS007216_SUMMARY.json,R20C_ELIGIBILITY_AUDIT.json,R20C_CLAIM_MATRIX.csv,R20C_MANUSCRIPT_TABLES.md,R20C_RESOURCE_LEDGER.json,R20C_INDEPENDENT_VERIFICATION_RECEIPT.json,...}`; updated `CURRENT_STAGE.md`/`MEMORY.md`; commit/push public-safe results & records, remote HEAD verified; **STOP after ICME-R20C.**

---

## Latest: ICME-R20B COMPLETE — Expanded CV Sensitivity & NeuroBOLT Usefulness (2026-12-28)
- Branch `codex/t0-transfer`; baseline HEAD `266aacaf90907d44c1520dc017bdb993dd3cff48`. Protocol/config/frozen scripts committed/pushed before scoring at `57fb8e94fd78b38ebeca2975421b241ebca47411`; frozen hashes unchanged. Zero refitting/downloads/GPU/dev/test access/manuscript changes; pre-existing unstaged manuscript/figure edits preserved.
- **Task A (30 new F1 Adaptive CV-only seeds 5001–5030, fixed historical ds007216 B360 allocations):** prefs **N6 25/30 (83.3%), N9 5/30 (16.7%), N3 0/30**; G=N3−N9 mean `+0.000262` SD `.001271` median `+.000263` range `[-.002626,+.002514]`; margin mean `+.001607` SD `.000847` range `[.000268,+.003462]`; participant grand-mean G 95% CI `[-.001067,+.001592]`, `p_t=.675`, `p_sf=.673`; per-seed G CI crosses 0 23/30, low>0 5, high<0 2. Historical `20261222` G `+.002185` N9 margin `.000900`; existing CV-only 3 all N6; cumulative 33 descriptive N6 28/N9 5; existing nested `0/9` kept separate. N3 invariance exact after summary repair: participant/alpha/df per-allocation seed ranges `0.0`, mean diff `3.33e-16` vs historical (v1 pooled-range statistic repaired additively; v1 preserved). Penalty grid N3/N6/N9 counts: 10 `90/44/59`, 100 `990/1133/1201`, 1000 `810/744/644`, 1e4 `60/95/118`, 1e5 `1650/1584/1578` (44–46% boundary); df means `2.907/2.668/2.928`, medians `.776/.776/.777`, max ~36.5–37.5.
- **Task B (P6-B1/C/D existing predictions, no refit; 556 conditions=432/96/28, 540 unique; parity max abs `0.0` for NMSE/r/R²; folds 4×9fit/3held, 12 participants/15 training scans):** four-criterion gate **241/556 useful (43.3%), 228/540 unique (42.2%)**; criteria beats zero CI 241, beats training-mean CI 302, beats zero point 430, beats TM point 470, r>0 556, R²>0 415. By stratum: P6-B1 primary 64/162, global 1/90, bridge26 46/72, PCA 35/108 (P6-B1 146/432); P6-C random 77/80, reused duplicate 13/16; P6-D transductive 4/24, UBM 1/4. By budget: B360 17/144, B720 100/206, B1440 124/206; by N: N3 78/206, N6 62/144, N9 101/206. P6-B1 primary useful: B1440 A/C/H 10/10/10 of 18, B720 7/11/7, B360 1/7/1. Preferences: primary N3/N6/N9 `11/17/26` (54), random `12/0/28` (40); etc. Reversals: 34/105 strict; **5 useful strict**, all P6-C random B720 A vs C (F1_seed11; F2_seed11,47,89,137; N9 vs N3); max rel regret all pairs `2.122%`, strict `.941%`. All retrospective discovery only; random controls not worse than pretrained; no pretrained-specific/external claim.
- **Verification/resources:** `R20B_INDEPENDENT_VERIFICATION_RECEIPT.json` **93/93 PASS**; conservative total CPU **~1.25/4.0 core-h** (A attempts `0.5358` partial + `0.6602` full + B attempts ≤`0.05` + verify `.0016`), max 8 workers, 0 GPU/downloads. Versioned repairs: A `R20B_CV_RESULTS_V2.json`/N3 repair; B v2/v3 implementation repairs preserve frozen v1 and scoring semantics.
- **Deliverables/records:** `pilot/transfer/icme_r20b/{R20B_FINAL_REPORT.md,R20B_CV_RESULTS_V2.json,R20B_CV_PER_SEED_METRICS.csv,R20B_CV_PENALTY_DF_PER_SEED.csv,R20B_P6_RESCORE_RESULTS.json,R20B_P6_USEFULNESS_CONDITIONS.csv,R20B_P6_PREFERENCES.csv,R20B_P6_REVERSALS_REGRET.csv,R20B_RESOURCE_LEDGER.json,R20B_INDEPENDENT_VERIFICATION_RECEIPT.json,...}`; updated `CURRENT_STAGE.md`/`MEMORY.md`; commit/push results, remote HEAD verified; **STOP after ICME-R20B.**

---

## Latest: ICME-R20A COMPLETE — Reviewer Concern Resolution & Read-Only Evidence Audit (2026-12-28)
- Branch `codex/t0-transfer`; baseline HEAD `ad41e515ef01060a64b524192e07189153533a5e`. **Read-only historical analysis**: zero new fitting/downloads/GPU/private-cache access/manuscript edits/outcome-driven searches; frozen protocols/exclusions preserved.
- **Deliverables:** `pilot/transfer/icme_r20a/{FINAL_R20A_REPORT.md,R20A_CONCERN_MATRIX.csv,R20A_EVIDENCE_AUDIT.json,r20a_read_only_verify.py,R20A_VERIFICATION_RECEIPT.json}`; **137/137 PASS**.
- **Concern/evidence verdicts:** (1) Real-data usefulness: no genuinely comparable useful configuration; ds007216 `0/90` historical complete (`1/90` point beats zero), `0/360` seeded (`0/360` point), per-ROI `0/48`, top-k `183/768` point but `0/768` CI/useful; external deployable R² negative; positive controls synthetic only (`R11` planted; `R12G` known-signal NOT VALID; no temporal decoder found; calibration slopes heavily shrunk). NeuroBOLT/VU discovery is full **12 participants/15 training-role scans, 4 folds (9 fit/3 held), B360/720/1440**, NOT 12 LOO/aggregate-only; P6-B1 F1 B1440 R² `+.0300/+.0420`, r `.254/.266` (B720 E4 R² CI `[+.0016,+.0413]`) but discovery-only/no baseline-CI gate/random controls similar → disclose non-comparable; ds007216 B720 unqualified (17 eligible/9 eval). (2) Design: `0/9` nested + `0/6` independent-window = `0/15` N9; 20–30 extra F1 Adaptive CV-only seeds feasible ~`0.55–0.88` CPU core-h (`~4–6.5 min` wall @8 workers, 0 GPU/downloads) using existing caches + predeclared seeds. (3) Mechanism: four-term decomposition exact (`+.00433196=+.00137862+.00376064−.00004359−.00076371`), full/restricted D `+.008403→+.009971/ +.010049`, `607/618` by `103,103,103,102,101,95`, F1 A=N9 `0/618`, persistence `583/464/618`; note `618` dependent (6×103), describe not iid; joint deltaD `+.001402` CI `[-.000371,+.003176]`, deltaF1 `+.000154` CI `[-.000282,+.000590]`, deltaC1 `−.001248` CI `[-.002820,+.000323]` — **all three CIs cross zero**, 89.0% descriptive; R12B/R12F-B derivations recovered. (4) Synthetic: original 6 strict reversals/3 settings/5 F1-planted/2 offset-dep/4 persist/max regret 5.75%; offset 20/11/11, center 27/16/17; matched Pearson 6/18 strict, useful 3/8 strict+4/8 boot, orig6 2/6 strict+3/6 boot; per-ROI F1 7/8/12 of 15 across modes; C1 per-ROI omitted at cap; keep existence-only. (5) Corrections proposed: cohort table/text (4-fold/12/15 not LOO/held-out/aggregate-only); baseline contradiction (`no model beats zero` vs `1/90` point); N3 invariance qualifier (inner-CV-dependent Adaptive/H; C_df/F100 all-label seed invariant); all-three δ CI wording; top-k supervision-budget disclosure (all-9 ROI ranking); matched-Pearson/per-ROI counts; external baseline/feature-shift nuance; no temporal/calibration scope; analytical null-energy link.
- **Records/closeout:** updated `CURRENT_STAGE.md`, `MEMORY.md`; committed/pushed public-safe report/records only; pre-existing manuscript/figures working-tree changes left unstaged/unmodified; remote HEAD verified; **STOP after ICME-R20A.**

---

## Latest: ICME-R19F COMPLETE — Zero-Experiment Self-Containment Polish & Fig. 2 Micro-Fix (2026-12-27)
- Branch `codex/t0-transfer` (PR #3); parent `7b4fbc9`. **0.0 core-h**, zero experiments/fitting/private reads/GPU/installs/Overleaf sync/conference submission. Title, 135-word abstract, 16-ref bibliography, SPS V1.1 and figs 1/3/4 preserved byte-identical.
- **Edits:** restored six-representation 120-row denominator + historical comparator sentences (prefs, N3 `r`/all-negative `R²`, CV-1SE `100.0%` saturation, `G=-0.001719`, `F1` excess `+0.000001`, `p_t=.481`) + Supplement Table S10; `ds002725` `R²=-.0020/-.0016`, `r=.0654/.0666` + VU Resting anchors; Table 2/3 spotlight sentences; top-k `183/768`, `0/768`, max `R²=-.0018/-.0058`; Contribution (2) readability; explicit metric-pair disagreements; Fig. 2B seed markers de-occluded (left offsets, geometric separation min 8.845px > 6.45px radii sum) and Fig. 2C `CV-only (3×)` (only fig2 PDF/SVG/PNG regenerated).
- **Build/verify:** `verify_r19f.py` **260/260 PASS**; main 6 pages, supplement 5 pages, clean zip build 6+5, all 11 pages rendered/inspected; `pilot/transfer/icme_r19f/{FINAL_R19F_REPORT.md,R19F_INDEPENDENT_VERIFICATION.json}`, `paper/icme2027/R19F_VERIFICATION_LEDGER.md`; commit/push GitHub, remote HEAD verified; **STOP after ICME-R19F.**

---

## Latest: ICME-R19E COMPLETE — Final Abstract Correction & Overleaf Sync (2026-12-27)
- Branch `codex/t0-transfer` (PR #3); parent `e2ebcc6`. Abstract replaced **verbatim** (135 words, <150); only abstract changed in sources; figures byte-identical; zero experiments/installs/conference submission.
- **Verification:** `verify_r19e.py` **191/191 PASS**; main **6 pages** (16 refs, 0 raster/Type3/overfull, anonymous), supplement **5 pages**; ZIP clean build 6+5; all pages rendered/checked; `R19E_INDEPENDENT_VERIFICATION.json`.
- **Remotes:** GitHub source commit `989f57c38be6fccb9a05579d9cd1956e91b1fc4f` pushed + records commit (final `origin/codex/t0-transfer` verified equal to local HEAD); Overleaf pre-sync `ae764b0c05ba2bb5eed579e6f4eba1991728cdfc` matched expected/no concurrent edits; synced 7 verified sources (preserved existing extra Overleaf files) via non-force fast-forward to **Overleaf HEAD `ae72e5913c5f04f747ef672a368c82c8ce421507`**; source parity SHA-256 PASS and clean compile from Overleaf tree 6+5 pages. **STOP after ICME-R19E.**

---

## Latest: ICME-R19D COMPLETE — Final Editorial Polish & Submission-Candidate Build (2026-12-27)
- Branch `codex/t0-transfer` (PR #3); parent `176666e`. Zero new fitting/GPU/data/installs; figures byte-identical; no Overleaf sync.
- **Editorial:** title shortened to `When Linear Probes Disagree: Auditing Data Allocation in EEG-to-fMRI Translation`; abstract 145 words accessible (no p-values/undefined notation/secondary denominators); Results simplified and now include verified historical Adaptive N9 advantage over N6 `0.00090` and excess over zero `0.00493`; bootstrap probabilities/partition inventories/boundary details moved to Supplement S3/S10; Section 5.3 renamed `Allocation Contrasts Under Temporal Shifts` with attenuation/cancellation/descriptive comparator separated; SD `0.00110–0.00131` verified signed `D_k^(r)`; concrete CBraMod abstention example replaces checklist discussion; main mitigation history removed, limitations preserved; supplement trimmed ~250 words (isolated S9 remains, documented not feasible to eliminate).
- **Build:** `main_anonymous_icme2027.pdf` **6 pages** (145-word abstract, 16 refs, 0 raster, 0 overfull, 0 Type 3) + `supplement_anonymous_icme2027.pdf` **5 pages** + `overleaf_icme2027_r19d.zip`; clean ZIP compile 6+5 pages; **201/201 independent checks PASS**; **STOP after ICME-R19D.**

---

## Latest: ICME-R19C COMPLETE — Scientific Rewrite & Consistency Correction (2026-12-27)
- Branch `codex/t0-transfer` (PR #3); parent `0512afe`. Zero new fitting, GPU, data access or installs; visuals byte-identical; no Overleaf sync.
- **Consistency:** Table S9 allocation-only `A@10^5` cells replaced with `---` (joint-only provenance `167/170`, `165/197`, `165/188`); possible balanced partitions `1/15/280` separated from evaluated participant-labeled `74–79/117–120/10` and slot-level `1/15/9–10`; explicit R²/eval-R², inner-CV loss, CV-1SE (`ddof=1`/√3) and aggregation definitions; temporal refs corrected to Tables S3/S9; Pearson `0.004668→0.000943` (individual attenuation) `→0.000050` (signed cancellation); percentiles `99.0–100.0%` with ties counted (`102/103` once, `103/103` five).
- **Rewrite:** 145-word abstract opens with 360-observation `9×40` vs `3×120` decision; `91.3%` conditional bootstrap vs `0/9` design count explicitly non-equivalent; removed unsupported frozen-Ridge adoption claim; three-part audit with usefulness as sole gate; practical abstention implications; verified related work Bouthillier (MLSys 2021), Hewitt & Liang (EMNLP-IJCNLP 2019), Gauran et al. (arXiv:2408.03138); finding-oriented results; compressed diagnostics to supplement pointer.
- **Deliverables:** `pilot/transfer/icme_r19c/{verify_r19c.py,R19C_INDEPENDENT_VERIFICATION.json,FINAL_R19C_REPORT.md}`, `paper/icme2027/{main_anonymous_icme2027.pdf,supplement_anonymous_icme2027.pdf,overleaf_icme2027_r19c.zip,supplement_anonymous_icme2027.zip,R19C_VERIFICATION_LEDGER.md,CITATION_VERIFICATION_LEDGER.md}`. **102/102 checks PASS**; main 6 pages, supplement 5 pages, clean ZIP compile; **STOP after ICME-R19C.**

---

## Latest: ICME-R19B-1 COMPLETE — Evidence Integration & Scientific Polishing (2026-12-27)
- Branch `codex/t0-transfer` (PR #3); parent `ad43208`. Zero new fitting, GPU, or installs; visuals unchanged (`0` raster images).
- **Gate 1 verified (`R19B1_GATE1_REPLAY.json`):** `607/618` NMSE `D_k > D_0`, `0/618` `F1 A=N9`, winner persistence `A=583/618, C_df=464/618, 1SE=618/618`; Pearson `avg(mean|D_k^(r)|)=0.00094` vs `avg(|mean D_k^(r)|)=0.000050`, `|D_0^(r)|` at `99-100%` pct; `ds003768 B270` margins `0.00038-0.00257`, `F1 N3 R^2=-0.0176/-0.0121`.
- **Gate 2 build:** `main_anonymous_icme2027.pdf` (**6 pages**, **150-word abstract**, `0` raster images, `0` overfull, `0` Type 3) + `supplement_anonymous_icme2027.pdf` (**5 pages**, `ZERO_WARNINGS`, **Table S9**) + `overleaf_icme2027_r19b1.zip` (`179K`) + `supplement_anonymous_icme2027.zip` (`956K`). **STOP after ICME-R19B-1.**

---

## Latest: ICME-R19B-0 COMPLETE — Reviewer-Driven Read-Only Evidence Audit (2026-12-27)
- Branch `codex/t0-transfer` (PR #3); parent `51da290`. Zero fitting, zero GPU, zero manuscript edits.
- **Cached 103-shift distribution (`0.0` core-h):** `nmse_shift`/`r_shift` already cached in `R16CR` private ckpts; NMSE `D_k > D_0` = **`607/618` (`98.2%`)**, `F1 A=N9` = **`0/618`**; Pearson `D_k^(r)` mean `-0.000084..+0.000081`, **`SD = 0.00110-0.00131`** (~25x avg `0.000050`).
- **Grouped CV & boundary:** balanced partitions `N3/N6/N9 = 1/15/280`; exact `N3` CV-only invariance (`0.00e+00`); **`Arm A` hits `1e5` in `165-167/360` (`F1`) & `170-197/360` (`C1`)**, `CV-1SE` `360/360`; `df_A` `F1=2.03-3.03` vs `C1=0.47-0.94`. Exhaustive CV replay = `98.7x` (`35,520` evals/rep×seed).
- **`ds003768 B270` (`47f8bbe`):** all `F1/C1 × A/C` prefer `N3`; `F1 N3 R^2 = -0.01763 (A), -0.01214 (C)`. Proposal for `R19B-1`: `0.0` core-h prose polish only. **STOP after ICME-R19B-0.**

---

## Latest: ICME-R19A-R COMPLETE — Final Vector & Annotation Corrections (2026-12-27)
- Branch `codex/t0-transfer` (PR #3); parent `a9d679d`. `fig1_mechanism.pdf` unchanged byte-identically on page 2 top.
- **Fig. 2C:** replaced `imshow` with true vector `Rectangle` cells (`pdfimages -list main_anonymous_icme2027.pdf` = **`0` raster images**). **Fig. 3:** shortened annotations (`|D^(r)|: -98.9%`, `6/6 rise`), moved 89.0% descriptive share to caption. **Fig. 4:** verified `G = NMSE_N3 - NMSE_N9`, corrected `"favors N9 ->"`, renamed Panel A `"Endpoint gains"`, dedicated left teacher-group column (no repeated labels), marked offset-dependent pairs with `dagger`. **Table 2:** consistent `91.3%` and `Adap. N_9` (`0` overfull).
- **Build:** `main_anonymous_icme2027.pdf` (**6 pages**, **`0.269` full-page equiv. remaining on p.6**, `0` raster images, `0` overfull, `0` Type 3) + `overleaf_icme2027_r19a.zip`. **STOP after ICME-R19A-R.**

---

## Latest: ICME-R19A COMPLETE — Finalized Manuscript Visuals & Tables (2026-12-27)
- Branch `codex/t0-transfer` (PR #3); parent `5575b54`.
- Integrated `figures/fig1_mechanism.pdf` **unchanged** full-width at **top of page 2**; redesigned Figs. 2–4 (`render_r19a_figures.py`, PDF/SVG/PNG, `Liberation Sans` + muted slate/stone grayscale-safe palette matching Fig. 1, `width=\textwidth`, `0` Type 3, `100%` embedded) + `R19A_VISUAL_REVIEW_SHEET.png`.
- Refined Tables 1–4 (no new tables): simplified T1, added `N_9` column to T2, separated prospective vs negative controls in T3, focused T4 on metric-dependent preferences.
- Clean official SPS `ieeeconf.cls` V1.1 build: `main_anonymous_icme2027.pdf` (**6 pages**, `0` overfull, ~0.5p left on p.6) + `supplement_anonymous_icme2027.pdf` (**4 pages**, `ZERO_WARNINGS`) + `overleaf_icme2027_r19a.zip` (**186K**). **STOP after ICME-R19A** (prose polish deferred to R19B).

---

## Latest: ICME-R18Y COMPLETE — Final Evidence Integration & SPS Manuscript Refinement (2026-12-26)
- Branch `codex/t0-transfer` (PR #3); parent `8fd5d6b`.
- **Promoted `P1–P3` to `main.tex`** (`Table 4`: NMSE `79/41/0`, Pearson `r` `120/0/0`, `R^2` `38/82/0`; disagreements `41/41/82`; `0` `N9` prefs; Pearson `|D^(r)|` `0.004668 -> 0.000050`, `-98.94%`, with shift-expectation math & caveat) and **`P4–P7` to `supplement.tex` (`S7–S9`, `Tables S5–S8`)** with concise main pointers; excluded `P8–P11`.
- **Clean official SPS `ieeeconf.cls` V1.1 (`77950d4b…`, `doubleanonymous`) build:** `main_anonymous_icme2027.pdf` (**6 pages**, US Letter, **142-word abstract**, 0 Type 3, 100% embedded) + `supplement_anonymous_icme2027.pdf` (**4 pages**, `ZERO_WARNINGS`, 0 Type 3, 100% embedded) + `supplement_anonymous_icme2027.zip` (**946K**) + `overleaf_icme2027_r18y.zip` (**138K**).
- **Visual QA & ledger:** `R18Y_VERIFICATION_LEDGER.md`, `FINAL_R18Y_REPORT.md`. **Explicit STOP after ICME-R18Y.**

---

## Latest: ICME-R18X-V COMPLETE — Synthetic Parity Resolved & Extensions Verified (2026-12-26)
- Branch `codex/t0-transfer` (PR #3); parent `742288f`. `paper/icme2027/main.tex` untouched.
- **Parity root causes resolved:** Exp 1 `7.945e-04 -> 0.000e+00` (`500 test` vs `200 ref` mismatch fixed; `0.000e+00` vs `R12I-V`); Exp 2 `F1` `A_global 2.02e-03 -> 2.49e-10`, `CV_1SE_global 1.05e-02 -> 2.23e-10` (`V_ch -> yvar_fit` + exact `<=` 1-SE + `float64` SVD; smoke vs `r12h_engine` `4.441e-16`; `roi_only=True` exact `0.0` vs `all6`); `R12I` `~1e-10` floor explained by `repaired_v2` `float32` (`1.34e-07` closure).
- **Verified matched extensions:** `F1` Pearson-`r` `6/18` strict, `4/8` useful pass `boot2000` (`3/6` orig `R12I-V`, `2/6` `pref!=pref`, max `1.95%`); `F1` per-ROI `orig 7/7 boot (4.52%)`, `offset 8/8 (2.40%)`, `pc 12/12 (2.74%)`. `C1` per-ROI budget-capped cleanly (`1/12` useful global arms, `0` pairs).
- **Real-data verified:** `41/120`, `41/120`, `82/120`, `0` `N9` prefs (`0.000e+00` vs `R16CR`); Pearson `|D^(r)|` restricted-shift expectation `0.004668 -> 0.000050` (`98.94%`); per-ROI `ds007216` `0/48`, `F1 A_ROI=N3 4/4`; top-`k` `4.441e-16` vs `R18X`, `pt=183/768`, **`ci95=0/768`**, `complete_useful=0/768` (discloses 9-participant universe-level ranking).
- **Resources:** **`94.79 / 100.00` CPU core-h** (incl. `15532190 TIMEOUT` `58.54h` + `15534242` budget stop `35.09h`), `0` GPU, `0` downloads. Status: **`PASS_WITH_DISCLOSED_C1_BUDGET_CAP`**.
- **Explicit STOP after ICME-R18X-V.**

---

## Latest: ICME-R18X-R COMPLETE — Repaired Full-Draw Parity, C1 `pm_zero` Fix & Dual-Gram Verification (2026-12-26)
- Branch `codex/t0-transfer` (PR #3); parent `bcf3cb7`. `paper/icme2027/main.tex` untouched pending researcher approval.
- **Task 1 (`C1` `pm_zero` fix):** `16/16` rows in `R18X_PER_ROI_DS007216.csv` have `zero_nmse_N3 == 0.973361`; `beats_zero=0/48`, `complete_useful=0/48`.
- **Task 2 (Exact `D_PRIMARY=500` draws, Slurm `15531678`, `31:52`, 20 CPUs, 0 GPU):** exact SVD + `yvar_fit` inner-CV denom; `11/18` NMSE strict reversals (`6/6` orig `R12I-V` reproduced) vs `5/18` Pearson-`r` strict reversals (`1/6` orig `R12I-V`: `F1_planted/moderate A` vs `F100`, `N6/N3`, regret `0.84%/1.65%`; max `r` regret `1.99%`).
- **Task 3 (Exact `D_REFERENCE=200` disjoint draws, Slurm `15531322`, `57:10`, 20 CPUs, 0 GPU):** exact SVD + `t.ppf(0.975, df=199)`; `orig` `13` (`7` ROI-`alpha`, max `4.52%`), `offset` `11` (`7`, max `2.40%`), `pc` `35` (`21`, max `2.74%`).
- **Verify (`R18X_INDEPENDENT_VERIFICATION_RECEIPT.json`):** `overall_status: CHECK_REQUIRED` — real-data `F1/C1` SVD rel `6.27e-15`/`2.61e-14`, Gram rel `2.55e-13`/`7.87e-12` (**PASS**), `c1_pm_zero_fix` (**PASS**), `delta_D_ROI` `2.17e-19` (**PASS**), top-k leakage `0/5760` (**PASS**), safety `0` hits (**PASS**); `r12iv_synthetic_parity` `max_abs_diff=7.945e-04` (`FAIL_DIFF_7.945e-04`, down 15x from `0.0116`, **honestly disclosed**; single-draw vs `r12h_engine` is `0.0`).
- **Explicit STOP after ICME-R18X-R.**

---

## Latest: ICME-R18X COMPLETE — Reviewer-Driven Diagnostic Ablations (2026-12-25)
- Branch `codex/t0-transfer` (PR #3); parent `0539dcd`. `paper/icme2027/main.tex` untouched pending researcher approval.
- **Exp 1 (Metric sensitivity):** 3-seed nested `NMSE vs r = 41/120`; restricted shifts collapse `D^(r)` by **98.9%** (`0.004668 -> 0.000050`), yet synthetic useful reversals persist under `r` (`4/18` pairs, `1/6` original `R12I-V`, 25 exact draws).
- **Exp 2 (Per-ROI `alpha_r`):** Real `ds007216` `F1 A_ROI` prefers `N3` in `4/4` designs (`0/48` useful); `D_ROI` still rises in `4/4` shifted designs (`delta_C1_ROI < 0` in `4/4`, `delta_F1_ROI < 0` in `3/4`). Synthetic useful reversals persist (`7` orig max `4.58%`, `7` offset, `19` pc; 25 ref draws).
- **Exp 3 (Leakage-free top-7/16 ROIs):** `5,760` allocs, `0` leakage violations; `beats_zero=183/768`, **`complete_useful=0/768`** (all `R^2 < 0`).
- **Verify:** `sklearn` per-ROI parity `1.38e-14`, `delta_D_ROI` identity `2.17e-19`, safety scan `0` hits.
- **STOP after ICME-R18X.**

---

## Latest: ICME-R18 COMPLETE — Manuscript Rewrite & Data-Figure Redesign (2026-12-25)
- Branch `codex/t0-transfer` (PR #3); parent `e7a74bd`.
- Redesigned `fig1`, `fig2`, `fig3` via `render_r18_figures.py` (`render_r17a_figures.py` preserved): shaded unuseful regime, dot-and-mean strip plot, ordered N3/N6/N9 matrix, 4-term energy breakdown + shifted `r` badge, shaded `D>0` slopegraph, shared-y signed diverging dumbbell plot.
- Rewrote title/abstract (`139`w)/intro with three-gate audit framing, added Pearson `r` unanimity (`N3>N6>N9`) & 4-term energy link, renamed `C_{rho=0.01}` -> `C_df`, cleaned Tables 1-2.
- Clean-built **5-page main PDF** (`349K`, 1 full page headroom for future workflow Fig. 1) + **3-page supplement PDF** (`206K`) + **888K ZIP**: **0 warnings/errors/overfull, 0 Type 3, 0 hygiene hits**.
- **STOP after ICME-R18.**

---

## Latest: ICME-R17E COMPLETE — Final Polish & Anonymous Supplement (2026-12-25)
- Branch `codex/t0-transfer` (PR #3); parent `4ea1af4`.
- Fixed literal `**` in `main.tex` (line 109), updated Ooi et al. (2025) (`Nature` 644(8077):731-740, DOI `10.1038/s41586-025-09250-1`), added synthetic teacher equation & `2x10x6=120` derivation, fixed `Table S5` -> `Table S4`.
- Built **5-page main PDF** (`308K`, 139-word abstract) + **3-page anonymous supplement PDF** (`206K`) + **719K public-safe ZIP** on unmodified official SPS `ieeeconf.cls` V1.1 (`doubleanonymous`): **0 warnings/errors/overfull, 0 Type 3, 0 literal `**`**.
- **STOP after ICME-R17E.**

---

## Latest: ICME-R17D COMPLETE — Final Submission-Ready SPS Draft (2026-12-25)
- Branch `codex/t0-transfer` (PR #3); parent `e56aee0`.
- **13 verified primary bibliography entries** (Bomatter & Gouk **NeurIPS 2025**, **UnEBOLT**, **NeuroSync-Bench**, **NEST**, **DiFuMo**, **EEG scaling laws**).
- Official unmodified SPS `ieeeconf.cls` V1.1 (`doubleanonymous`, line numbers): **5 pages, US Letter, 139-word abstract, 0 warnings, 0 Type 3 fonts**. Fresh peer review **Weak Accept / Accept (Submission-Ready)**.
- **STOP after ICME-R17D.**

---

## Latest: ICME-R17C COMPLETE — Official SPS Anonymous Draft Ready (2026-12-25)
- Branch `codex/t0-transfer` (PR #3); parent `f1eaa59`.
- Built `paper/icme2027/main_anonymous_icme2027.pdf` on **official unmodified SPS `ieeeconf.cls` V1.1** (`doubleanonymous`, line numbers): **5 pages, US Letter, 139-word abstract, 0 warnings, 0 Type 3 fonts**.
- All R17B P0/P1/P2 fixes applied (`R17C_REVISION_LEDGER.md`); fresh peer review **Weak Accept / Ready for Author Final Check** (`PEER_REVIEW_R17C.md`).
- **STOP after ICME-R17C.**

---

## Latest: ICME-R17B COMPLETE — Adversarial Review & SPS Template Verified (2026-12-25)
- Branch `codex/t0-transfer` (PR #3); verified official SPS `ieeeconf.cls` V1.1 archive at `04d2932` (`76058c01…` / `77950d4b…`).
- 4 reviews + 10-item claim audit + P0/P1/P2 revision plan under `paper/icme2027/review_r17b/`. Key catches: **P0-1** `V_{u,r}` "9 participants" excludes `ds002725` (`6`); **P0-2** migrate to official `ieeeconf.cls`; **P1-1** Table 2 per-seed prefs; **confirmed** `0/120` rows across all 4 reps × 5 arms prefer `N9`.
- **STOP after ICME-R17B.**

---

## Latest: ICME-R17A-R COMPLETE (2026-12-25)
- Branch `codex/t0-transfer` (PR #3); parent `20d52af`.
- **Official SPS `ieeeconf.cls` blocker:** Overleaf `xdqvgfmfghwj` requires interactive browser download (`/download` 404); `IEEEtran.cls` used solely as interim harness (NOT SPS compliant).
- Fixed `p_t`/`p_sf` mismatch; added `ds003768 B270` (`D=+0.001711`, `p_t=0.02196`, `p_sf=0.01465`, `9/12` pos) + `B180` (`-0.000607`) + 5 controls; removed all `\resizebox`; **139-word abstract, 5 pages, 0 Type 3**.
- **STOP after ICME-R17A-R.**

---

## Latest: ICME-R17A COMPLETE — First Anonymous IEEE ICME 2027 Draft (2026-12-25)
- Branch `codex/t0-transfer` (PR #3); parent `976aa00`.
- Installed pinned Markdown-only skills (`ml-paper-writing`, `scientific-writing`, `peer-review`) + custom `icme-scientific-writing`.
- Built `paper/icme2027/main_anonymous_icme2027.pdf`: **5 pages**, US Letter, anonymous, **0 warnings, 0 Type 3 fonts**, 8 verified BibTeX refs, 3 refined vector PDF figures. Independent critical review in `PEER_REVIEW_R17A.md`.
- **STOP after ICME-R17A.**

---

## Latest: ICME-R16D COMPLETE (`MANUSCRIPT_READY_WITH_EXCLUSIONS`, 2026-12-25)
- Branch `codex/t0-transfer` (PR #3); Gate A `a825302`, Gate B `8cda491`, R16C-S `dae97e7`, R16C-R `1d173e9`.
- Exhaustive independent verification: **`21,600/21,600` `F1/C1` penalties (`0` mm)**, **`4,680/4,680` participant NMSE (`0.00e+00`)**. Exact counts: `D` up `6/6`, signed `F1` up `4/6`, `|F1|` up `4/6`, `C1` down `6/6`, prefs persist `6/6`; joint `delta_D=+0.001402`, `delta_F1=+0.000154`, `delta_C1=-0.001248` (`89.0%` descriptive `C1` share). Usefulness `0/360` seeded (`0/90` hist.).
- Publication PDFs/tables/ledger under `pilot/transfer/icme_r16d/`. **STOP after ICME-R16D.**

---

## Latest Verified Campaign: ICME-R16C-AUDIT → R16C → R16C-S → R16C-R (2026-12-25)
- Branch `codex/t0-transfer` (PR #3); Gate A `a825302`, Gate B `8cda491`, R16C-S `dae97e7`, R16C-R final closeout commit follows.
- **Key verified conclusion:** The non-temporal prediction-energy/offset **mechanism** (`D` persists/increases and preferred labels remain identical when temporal covariance is removed) generalizes across **6/6** historically faithful nested R9B seeded runs (`k=0 → full_circ → k=9..111`). However, the **magnitude and sign** of the original single-seed `20261222` `ds007216 B360` contrast (`F1 A-C = +0.004332`, `D = +0.008403`, `N9/N3/N6`) are **NOT robust** to valid AG(2,3) allocation re-draws (`alloc_only_historical`: `A-C = -0.001240`, `D = +0.000168` n.s.; `joint_historical`: `A-C = +0.000124` n.s., `D = +0.001537` n.s.).
- **Independent verification:** `1,080/1,080` faithful seeded allocations, `24/24` standalone `sklearn` fits, `sum_err = 0.00e+00`, `fft_err = 5.55e-16`.
- **STOP after ICME-R16C-R.**

---

# MEMORY.md — EEG-fMRI Transfer Track (`codex/t0-transfer`)

Concise working memory. Authoritative: [CURRENT_STAGE.md](CURRENT_STAGE.md); registries: [docs/EVIDENCE_REGISTRY.md](docs/EVIDENCE_REGISTRY.md), [docs/SCRIPT_REGISTRY.md](docs/SCRIPT_REGISTRY.md), [docs/RESEARCH_HISTORY.md](docs/RESEARCH_HISTORY.md), [PROJECT_SCOPE.md](PROJECT_SCOPE.md), [AGENTS.md](AGENTS.md). Every session/compaction read CURRENT_STAGE.md and activate `source-driven-development`, `verification-before-completion`, `systematic-debugging` (plus `execution-efficiency` as applicable).

## 1. Current stage — ICME-R16B COMPLETE (publication figures, booktabs tables & source-label erratum; STOP after R16B)

- Repo `https://github.com/0oJimmyo0/EEG_FMRI`, branch `codex/t0-transfer`, PR #3. Starting verified HEAD `6e4f2f9910a4063c2dc3766b111adcb6c79ba087`. Read-only external ref `codex/t0-transfer-r11b@47f8bbe467dbe1e321363976159354eef9cc1f6d`. All R10–R16A artifacts preserved byte-identically.
- **Additive erratum (`pilot/transfer/icme_r16b/R16B_SOURCE_LABEL_ERRATUM.md`):** corrected R16A `TABLE2` external `D` estimand to `[G_A(F1)-G_A(C1)]-[G_C(F1)-G_C(C1)]`, preserved `ds003768 B270` prospective primary status (`R13B`), restored `NeuroBOLT B360` / `R11` / `B180` rows, preserved exact `ds002725 B360` sign-flip `p=0.0625`, completed `TABLE1` readout/exposure columns, extracted verbatim `R16B_DS003768_B270_D_GAMMA.csv`.
- **Publication assets (`pilot/transfer/icme_r16b/`):** 3 IEEE double-column vector PDFs (`DejaVuSans` CID TrueType embedded, zero Type 3) + 300-DPI PNGs + `R16B_VISUAL_REVIEW_SHEET.png` + `R16B_FIGURES_LATEX.tex` + booktabs LaTeX tables (`TABLE1`, `TABLE2`, `TABLE_COMBINED_COMPACT`). **Source-to-render verify (`R16B_SOURCE_TO_RENDER_RECEIPT.json`): PASS `6/6` (`max_err <= 4.15e-16`).** Resources: CPU `0.01/3.0` core-h, RAM `~0.4/8 GB`, GPU `0`, storage `~2.5/300 MB`, downloads `0`. **STOP after ICME-R16B.**

### Historical R16A completion (preserved)

- Repo `https://github.com/0oJimmyo0/EEG_FMRI`, branch `codex/t0-transfer`, PR #3. Starting verified HEAD `ded5743c3a5ca839b1875820fc289f2ab81c4203`. Read-only external ref `codex/t0-transfer-r11b@47f8bbe467dbe1e321363976159354eef9cc1f6d`. All historical R10–R15B-V files preserved byte-identically.
- **Exhaustive replay (`pilot/transfer/icme_r16a/R16A_REPLAY_RECEIPT.json`):** **PASS `9/9`, `693/693` rows, `0` mismatches** (`max_abs <= 6.11e-16` vs R15B/R15B-V, `5.56e-12` vs historical R10 CSV; standalone Holm step-down since `statsmodels` not installed). Preserved R15B-V sampled penalty-selection verify (`12/12 PASS`, NOT claimed exhaustive `25,200` CV refit).
- **Complete shrinkage & effective `df` (`R16A_SHRINKAGE_DF_SUMMARY.json`):** `25,200` entries (`14 reps × 5 arms × 3 labels × 120 allocs`), independent direct linear-algebra `df` check **PASS `54/54` (`max_rel=9.13e-16`)**, intercept equality `2.22e-16`, common-baseline cancellation `60/60` (`0.00e+00`). **`CV_1SE` hits `alpha_norm=1e5` in `100.0%` of allocations across ALL 14 reps × 3 labels (`max_df=0.011394`)**; `F1` mean `df`: `A={2.907,2.830,2.348}`, `C={3.600,3.600,3.600}`, `CV_1SE={0.00800,0.00800,0.00800}`.
- **Evidence freeze & tidy CSVs:** `R16A_CLAIM_TO_EVIDENCE_LEDGER.{json,md}` (`7` claim areas + `245`-row audit: `209` unique keys, `36` exact duplicates, `54` conceptual R10/R15B overlaps, `0` blanks), `FIG1_F1_ALLOC_CURVES.csv`, `FIG2_OFFSET_AND_SHRINKAGE.csv`, `FIG2B_F1_4TERM_DECOMP.csv`, `FIG3_SYNTHETIC_REVERSALS_REGRET.csv`, `TABLE1_COHORT_DESIGN.csv`, `TABLE2_CROSS_DATASET_FINDINGS.csv`, `R16A_FIGURE_SPEC_AND_EXCLUSIONS.md`, `R16A_FINAL_RECEIPT.json`. Resources: CPU `0.13/15.0` core-h, workers `1/4`, RAM `~0.5/8 GB`, GPU `0`, storage `0/2 GB`, downloads `0`. **STOP after ICME-R16A.**

### Historical R15B-V completion (preserved)

- Repo `https://github.com/0oJimmyo0/EEG_FMRI`, branch `codex/t0-transfer`, PR #3. Starting verified HEAD `e44a977b812bcbe5e28fb662bc54e115561ede61`. All historical R10–R15B files preserved byte-identically; additive erratum `pilot/transfer/icme_r15b_v/R15BV_ERRATUM.md`.
- **Repaired 4-dataset inventory (`R15BV_REPAIRED_COMPLETE_INVENTORY.csv`):** fixed `"train_mean"` key (`0.9734006330177846`) and `R13D` nested JSON path (`results[ds][budget]["orig_intercept"]["F1_N3_{A,C}_abs"]`): **245 rows, 0 blanks** (`ds007216=234`, `ds003768=4`, `ds002725=4`, `NeuroBOLT=3`).
- **Independent verification (`R15BV_VERIFICATION_RECEIPT.json`):** standalone `sklearn` CV selection vs **actual saved production `alpha_records`**: **PASS 12/12, `max_rel_diff=6.28e-16`**. Reconfirmed `F1` prefs `A=N9, C_rho0.01=N3, CV_1SE=N6`; metric sens (`orig`, 30 cells) `all3=6/30, NMSE vs r=20/30, NMSE vs R2=4/30`; positive point means (`of 90`): `orig (1,0)`, `offset (8,0)`, `pc (71,0)`.
- **`CV_1SE` intercept/shrinkage smoking gun (`R15BV_F1_READOUT_TABLE.csv`):** **`CV_1SE` selects `alpha_norm=1e5` in `100.0%` of allocations across ALL 6 representations** (`F1 CV_1SE G=-0.001718` vs `G_alloc_trainmean=-0.001719`, `G_excess=+0.000001, p=0.481`, `pref=N6/N9`). `G_alloc_trainmean` cancels identically (`0.00e+00`) across readouts. Resources: CPU `~0.03/15 core-h`, workers `1/4`, RAM `<2/8 GB`, GPU `0`, storage `0/2 GB`, downloads `0`. **STOP after ICME-R15B-V.**

### Historical R15B completion (preserved)

- Repo `https://github.com/0oJimmyo0/EEG_FMRI`, branch `codex/t0-transfer`, PR #3. Starting verified HEAD `3b34b5b77b5bc3933f569467364637ef2ce94763`. Read-only external ref `codex/t0-transfer-r11b@47f8bbe467dbe1e321363976159354eef9cc1f6d`. All historical R10–R15A files preserved byte-identically.
- **R15A Errata (`pilot/transfer/icme_r15b/R15B_R15A_ERRATUM.md`):** reconstructed **147** rows (`R15B_COMPLETE_REAL_DATA_INVENTORY.csv`: all `54` R10 model cells + `90` R11 sweep cells + `3` NeuroBOLT rows). Zero regret (`R13D`) covers `ds003768`/`ds002725` ONLY; `ds007216` `A/C` preferences are `C1 N3/N6, C2 N3/N6, F1 N9/N3, F2 N3/N3, R1 N6/N6, R2 N6/N6`.
- **Key `ds007216` findings (`FINAL_R15B_REPORT.md`, 14 cached reps × 360 B360 allocs × 5 arms in exact float64):**
  - R10 reproduction: `max_abs_nmse_diff = 5.56e-12`, `primary_F1_vs_C1_diff = 7.35e-12`, `max_closure = 2.66e-15`, `max_r_invar = 9.30e-16`.
  - **Usefulness (`0/90` across all 3 modes):** `orig=0/90`, `P_offset=0/90`, `P_c=0/90`.
  - **`F1 A vs C_rho0.01`:** `orig` `diff=+0.00433` (`p=5.80e-5`, `N9/N3`, `tempE=+0.00376`, `meanE=+0.00138`); `P_offset` `diff=+0.00300` (`p=7.16e-4`, `N9/N3` persists, `A` stability `0.91->0.46`); `P_c` `diff=+0.00300` (`N9/N3`).
  - **`F1 A vs CV_1SE`:** `orig` `diff=+0.00390` (`p=1.22e-5`, `N9/N6`); `P_offset` `diff=+0.00233` (`p=7.57e-4`, `N9/N6` persists); `P_c` `diff=+0.00233` (`N9/N3`). Under `P_offset`, `C1`/`C2` converge across `A/H/C/fixed100` to `N3`.
  - **Metric sensitivity (`orig`, 30 cells):** all 3 agree `6/30`; `NMSE vs r` disagree `20/30`; `NMSE vs R2` disagree `4/30`.
- **Verification (`R15B_VERIFICATION_RECEIPT.json`):** standalone `sklearn` **PASS 12/12** (`nmse_diff=0.00e+00`, `max g0_rel=8.51e-17`, `max pred_rel=2.34e-16`; scale-aware rel tol `<=1e-12` disclosed for raw-BOLD scale `~1e5`). Resources: CPU `~0.50/40 core-h`, workers `1/6`, RAM `<2/16 GB`, GPU `0`, storage `<0.01/4 GB`, downloads `0`. **STOP after ICME-R15B.**

### Historical R15A completion (preserved)

- Repo `https://github.com/0oJimmyo0/EEG_FMRI`, branch `codex/t0-transfer`, PR #3. Pinned sources: `codex/t0-transfer@7210eac12dd880afbc5846a43cc972481a172a84` + read-only immutable git objects from `codex/t0-transfer-r11b@47f8bbe467dbe1e321363976159354eef9cc1f6d`. No external worktree entry, no merge, no private caches, no new experiments.
- **68-participant qualifier (`FOUR_DATASET_EVIDENCE_MATRIX.csv`):** `12` (`NeuroBOLT B360 LOO`, `+10` closed dev/test = `22`) + `23` (`ds007216`: `10+13`) + `22` (`ds003768`: `10+12`, overlapping `B270`/`B180`) + `11` (`ds002725`: `6+5`, overlapping `B360`/`B180`, `N3/N6` only) = **`68`** active-design participants (`78` total project cohort; `30` untouched external eval). **Never pooled.** Synthetic `R12H/R12I/R12I-V` reuses `ds007216` geometry only (`+0` participants).
- **Real-data usefulness (`REAL_DATA_USEFULNESS_INVENTORY.csv`):** **0** existing real-data configurations support demonstrably useful deployable prediction across competing readouts and allocations.
- **Verification (`R15A_VERIFICATION_RECEIPT.json`):** independent aggregate-only checker **PASS 11/11** directly against immutable git CSV/JSON objects.
- **Six-page feasibility (`FIGURE_TABLE_PLAN.md`, `REVIEWER_RISK_REGISTER.md`):** **VIABLE as a 6-page methodological warning paper** (`3` tables + `3` figures + `3.15` pp text = `6.00` pp). New experiment essential **only** if claiming real-world optimal allocation (`R1`). Resources: CPU `<0.02/5 core-h`, workers `1/2`, RAM `<0.5/4 GB`, GPU `0`, storage `<0.01/1 GB`, downloads `0`. **STOP after ICME-R15A.**

### Historical R12I-V completion (preserved)

- Repo `https://github.com/0oJimmyo0/EEG_FMRI`, branch `codex/t0-transfer`, PR #3. Starting verified HEAD `284223fb2e91c9557a8640db3e4e178ff00916fe`. Historical R10–R12I artifacts preserved unmodified.
- **Verification erratum (`pilot/transfer/icme_r12i_v/R12I_V_VERIFICATION_ERRATUM.md`):** `r12i_gamma_verify.py` grouped shifts by `(rep, alloc_index, condition, draw)` (cross-arm only). Fixed in `r12i_v_verify.py` (`R12I_V_STANDALONE_VERIFICATION_RECEIPT.json`): **PASS 16/16** (`cross_arm` `4` groups `0.00e+00`, explicit matched `C1/F1` `cross_rep` `5` pairs `0.00e+00`, `gamma=0` vs `P_offset` `3.33e-15`, `gamma=1` vs `P` `0.00e+00`, `pred_prod_diff` `3.55e-15`, `f32_nmse_diff` `5.56e-08`).
- **Independent 120-cell replay (`R12I_V_SUMMARY.json`):** `rows=120, mismatches=0, max_diff=0.00e+00`, shared identical-index bootstrap sensitivity **`0` flips**.
- **Stringent usefulness (exact match):** `orig` **9 pairs / 6 reversals / 6 disagreements**; `P_offset` **20 / 11 / 11**; `P_c` **27 / 16 / 17**. Original 6 stringent reversals arise from **3 distinct `teacher×rep×SNR` settings**: `2` `feature_offset_dependent` (`F1 | F1_planted strong` `A vs C`, `A vs fixed`), `4` `temporal_persistence` (including `F1 | common_balanced strong A vs fixed_norm100`, `pref=N9/N3`, `fixed` margin `0.00008`, `rel_min` regret `0.0016/0.0170`). `F1 | common_balanced strong C_rho0.01` fails `r2_pass` at `N9` specifically (`-0.00095 [-0.00118, -0.00073]`).
- **`D_interaction` / curvature heterogeneity:** `D_int` `8+ / 2−` (`C1_planted mod/str` negative); `feat_offset_sq` `6+ / 4−`. Resources: CPU `~0.04/20 core-h`, workers `1/4`, RAM `<2/16 GB`, GPU `0`, storage `0/2 GB`, downloads `0`. **STOP after ICME-R12I-V.**

### Historical R12I completion (preserved)

- Repo `https://github.com/0oJimmyo0/EEG_FMRI`, branch `codex/t0-transfer`, PR #3. Starting verified HEAD `54dacd8d6acb7d308dfb12ebdca4a4ccb2a6be51`; 0B + Task 0 correction commit `2c295f7d053ef45922c193e4fca9425987c618ae`. Historical R12H/R12H-R and 0B audit outputs preserved unmodified; additive erratum `pilot/transfer/icme_r12i_audit/R12I_0B_INTERVENTION_ERRATUM.md` distinguishes 0B prediction centering (`Pc = P - P1`) from the approved intercept-preserving intervention (`P_offset = P - P1 + Ybar_train`, allocation-specific training-target mean).
- **Task 0/4 standalone `sklearn` verification (`R12I_STANDALONE_VERIFICATION_RECEIPT.json`):** **PASS 15/15** (`planned=15, executed=15, independently_compared=15, skipped=0, failed=0`); direct feature-space `gamma=0` vs `P_offset` max diff `3.55e-15`; `gamma=1` vs `P` `0.00e+00`; shift identity diff `3.16e-16`; cross-arm/cross-rep shift cancellation `0.00e+00`; mean-energy/alignment sub-closures `6.94e-18`/`2.71e-19`.
- **Task 1–3 key results (`FINAL_R12I_REPORT.md`):**
  - Allocation-specific usefulness (primary test draws `D=500`, frozen thresholds/baselines): `orig` pooled `21` (`N3=17,N6=21,N9=19`, `both_ep=15`, `all3=15`, pairs `16/9/9`); `P_offset` pooled `29` (`N3=29,N6=29,N9=27`, `both_ep=27`, `all3=27`, pairs `25/20/20`); `P_c` pooled `32` (`N3=31,N6=32,N9=32`, `both_ep=31`, `all3=31`, pairs `30/27/27`). All **14** newly useful `P_c` pairs changed exclusively via `r2_pass: 0->1` (`9` also useful under `P_offset`).
  - Across **120** primary reference pair cells (`D=200`): expected endpoint reversals `orig=46`, `P_offset=24` (`persists=20, disappears=26, emerges=4, absent=70`), `P_c=38`; 3-label disagreements `orig=51`, `P_offset=28`, `P_c=43`; jointly useful expected reversals (pooled) `orig=11`, `P_offset=13`, `P_c=18`.
  - **Original 11 useful expected-risk reversals:** **`feature_offset_dependent` (2/11)** — `F1 | F1_planted strong` `A vs C_rho0.01` and `A vs fixed_norm100` (under `P_offset`, `A` flips `N6->N3`, eliminating both endpoint reversal and 3-label disagreement; finite reversal rate `1.000->0.076`); **`survives_offset_and_prediction_centering` (9/11)** — including both `F1 | common_balanced strong` cells (`A vs C_rho0.01`, `A vs fixed_norm100`, `N9 vs N3`, finite rate `1.000`).
  - Sensitivity grids (456 rows, `D=100` test-only) reported descriptively with no independent-reference claims.
- **Resources (cumulative including 0B):** CPU **0.997/60 core-h**, max workers **2/8**, RAM **~2/48 GB**, GPU **0**, private storage **~0.12/8 GB**, downloads **0 B**.
- **STOP after ICME-R12I.** No real fMRI outcomes, NeuroBOLT, R13/R14 branch access, new teachers, datasets, mitigation search, architectures or manuscript drafting.

### Historical R12H-R completion (preserved)

- Repo `https://github.com/0oJimmyo0/EEG_FMRI`, branch `codex/t0-transfer`, PR #3. Starting verified HEAD for R12H-R `67df88057db83ab56236402409a565d902c0b23f`; original R12H freeze commit `67df880`; repair audit/v1 freeze commit `bcfafd7`; v2 executor commit `e64a6c7`. Public-safe deliverables under `pilot/transfer/icme_r12h/`; original frozen R12H files/hashes and original 245 C1 `sim_tasks` outputs preserved untouched/quarantined.
- **Confirmed defect/repair:** frozen `r12h_sim.py::_run_task` copied shared primary rows 1–9 into correlated participant-varying sensitivity destination rows 1–9 instead of source rows 10–18; sentinel/direct audit `R12H_R_DEFECT_AUDIT.json` **PASS 15/15**, mapping audit 116 grid-rep-condition rows/18 affected. Repair v1 explicit source/destination rows (`R12H_R_REPAIR_MANIFEST.json`), partial 321 verified tasks preserved; v2 exact-equivalent algebraic metric executor (`R12H_R_REPAIR_V2_MANIFEST.json`, `R12H_R_V2_PARITY_TEST.json` **PASS**: full heavy task max metric diff `2.98e-8`, alpha diff `0`, closure `4.44e-16`) hard-linked verified v1 tasks and completed all 1,440 repaired tasks (0 errors, closure ≤6.7e-16). Original frozen protocol/code/hashes unchanged; no seeds/teachers/grids/thresholds/classification rules changed.
- **Task 1–4 results:** Task1 teacher audit **PASS 98/98**; deterministic tests **PASS 25/25**. Frozen grids completed (primary C1/F1 D=500; sensitivity reps C2/F2 D=100; sensitivity mechanisms C1/F1 D=100; reference expected-risk C1/F1 D=200). Frozen classification/final decision **`REVERSALS_PERSIST_UNDER_USEFUL_PREDICTION`** (`R12H_SCIENTIFIC_DECISION.json`): 21/100 primary condition×rep×arm useful cells (A/H/C/fixed 5 each, CV_1SE 1; strong 18, moderate 3; null/weak 0); 16 jointly useful readout-pair cells; 46 expected reversals on independent reference draws (11 jointly useful, 35 non-useful/weak); primary pair A vs C 12 expected reversals, mean finite sign reversal rate 0.4898; useful reversals include F1 common_balanced strong A vs C (finite 0.996) and A vs fixed_norm100 (0.930), satisfying frozen persistence rule. Primary A−C frozen readout contrast pooled mean `−0.013643` (energy `+0.019614`, alignment `−0.033256`). Mean regret over reference cells a→b `0.002021`/b→a `0.004290`; 51/120 preferred-label mismatches.
- **Additive interpretation audit (separate from frozen classification):** real-study `D_interaction=(G_F1,A−G_C1,A)−(G_F1,C_rho0.01−G_C1,C_rho0.01)` (distinct from frozen `D_{a,b}=NMSE_a−NMSE_b`); primary mean `−0.002887` (energy `−0.005361`, alignment `+0.002474`; 10/10 condition 95% CIs exclude 0, 8/10 positive, 1/10 joint-useful all four cells); reference mean `−0.002922` (10/10 CIs exclude 0, 1/10 joint-useful). All six prespecified classification pairs, teacher construction vs equal recoverability, and conditional MC vs participant generalization explicitly distinguished (`R12H_R_INTERACTION_AUDIT.csv/.json`).
- **Verification/resources:** independent verifier **PASS 47/47, 0 failures** (`R12H_INDEPENDENT_VERIFICATION_RECEIPT.json`); 10 direct production-path replays max metric diff `5.75e-8`, alpha diff `4.84e-6`; all 1,440 task structural/count/label/alpha checks, frozen/repair hashes, aggregate/classification recomputation, privacy/public-safety passed. Conservative CPU **14.999/150 core-h** (repaired worker 4.932 + prior attempt bounds 8.565 + prep/analysis allowance 1.5), max workers 8, single-worker max RSS 1.383 GB (<48; 8-worker sum ~11 GB), private storage **3.288/12 GB** (includes quarantined originals/hardlink conservative double-count), GPU 0, downloads/new data/checkpoints 0.
- **STOP after ICME-R12H-R.** No R13/R14 execution, manuscript drafting, new mitigation search, NeuroBOLT/R11G/dataset-branch access or new participant data.

### Historical R12G completion (preserved)

- R12G final decision **`R12G_NO_QUALIFIED_PRIMARY_PROSPECTIVE_DIAGNOSTIC`**; Task1 audit clarified R12F variance-ratio criterion mismatch (E_X[Var|X] vs pooled Var(I)) plus residual surrogate under-dispersion; Task2 oracle fixed-V fixed-arm analytical moments valid, train-estimated covariance/strict train-only CV/parametric+phase surrogates not qualified in-domain; Task2-C moderate-SNR known-signal power failed; Task3 B270/B360-small not reliable; contract/reference/fixtures delivered; independent verification PASS 57/57; CPU 17.502 core-h, storage 0.063 GB. All R12/R12F negative labels preserved: `SURROGATE_NULL_MISCALIBRATED`, R12 NEC `NOT_SUPPORTED`, i.i.d. proxy `RETRO_DIAGNOSTIC_NOT_SUPPORTED`, `SHARED_MANIFEST_SENSITIVE`.

## 2. Historical R10–R12F and earlier (preserved; read CURRENT_STAGE for full detail)

- **R12F:** `COVARIANCE_AWARE_NULL_DIAGNOSTICS_SUPPORTED_IN_NULL_VALIDATION_SURROGATE_MISCALIBRATED`; shared-manifest sensitive; oracle/trained covariance/participant-t diagnostics; exploratory Arm A-only retrospective exceedance; verifier PASS 62/62.
- **R12:** prediction-energy theory/counterexamples and synthetic tests; NEC control/i.i.d. proxy not supported; retrospective ds007216 Arm A F1−C1 +0.004487 vs fixed-df −0.003916/fixed-norm −0.004014; final `PREDICTION_ENERGY_THEORY_ESTABLISHED_CONTROL_AND_RETROSPECTIVE_IID_PROXY_NOT_SUPPORTED`; verifier PASS 75/75.
- **R11:** retrospective allocation/readout audit; paired A−C +0.008403 supported; absolute validity inconclusive; energy-dominated; final `VIABLE_METHODOLOGICAL_WARNING_PAPER`; verifier PASS 746/746.
- **R10:** prospective ds007216 replication; Arm A F1−C1 +0.004487 contradictory vs NeuroBOLT negative, absolute validity inconclusive, verifier PASS 100/100; **earlier P1–P9/R0–R9B** decisions/exposures/blockers preserved (locked test EXPOSED/closed, development CLOSED, ds003768/NATVIEW restrictions, ACM MM isolation, no new data/checkpoints).

## 3. Guardrails

Never commit raw/private data, participant identifiers, individual predictions, credentials, private paths/hashes/caches or checkpoints; public aggregates/docs/code/receipts only; preserve frozen artifacts and negative chronological findings; count all attempts/resources; no cross-worktree modification, force-push, history rewrite or automatic progression; new stages require explicit researcher authorization and fresh freeze/verification; **STOP after ICME-R12H-R**.
