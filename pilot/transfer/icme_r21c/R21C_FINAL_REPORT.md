# FINAL REPORT — ICME-R21C Technical Corrections and Final Academic Polish

**Stage:** ICME-R21C. **Target:** ICME 2027 Main Track. **Branch:** `codex/t0-transfer`.
**Starting HEAD:** `f4028a26bb0cb7be8e3595c10a84043d6bbb0e73`.
**Scope:** manuscript/figure/table corrections and polish only; **zero** new experiments, fitting, scoring, downloads, GPU, or private-data access. Existing scientific scope preserved.

## 1. P0 technical corrections
1. **Eq.(3) and null prediction energy:** independently checked against R12B Proposition 1 and fixed-V/fixed-penalty assumptions. Main now defines $m$, $q$, training/evaluation designs, target matrix $Y\in\mathbb{R}^{n\times q}$, linear prediction map $L_\lambda$ (including unpenalized intercept), and centered cross-map $M_\lambda$. Removed the incorrect “shrinkage raises null energy” statement. Main and Supplement S4 now state that null prediction energy is generally nonzero and design-/penalty-dependent via the $1/n$ intercept term and $\|M_\lambda\|_F^2$; stronger shrinkage reduces the cross-map term but does not create alignment or remove the intercept contribution. Retained fixed-design/$V$ and target-independent-$\lambda$ caveats and non-plug-in status for estimated $V$ and outcome-adaptive CV. Added independent deterministic matrix fixture of the i.i.d. corollary to the verifier (`max|LHS-RHS| < 1e-11`).
2. **Shift-invariant energy vs alignment-driven $\delta D$:** abstract, RQ2, and Discussion now distinguish the shift-invariant prediction-energy level of squared-error contrasts from the shift-induced change $\delta D$, which must arise from changed alignment (cross-covariance) because target shifts leave predictions unchanged. Removed causal-overstatement phrasing; retained descriptive 89.0% $C_1$ comparator share and all three $\delta D$ CIs crossing zero.
3. **Original 0/9 vs expanded 5/30; useful disagreement; figure references:** main now explicitly qualifies `0/9` as the nine **original** nested alternative designs, and separately reports `5/30` $N_9$ preferences in the expanded 30-seed CV-only audit. Useful disagreement is defined as distinct preferred allocations **and** both readouts passing the gate at every available allocation. Fig. 2B–C caption identifies its 30 CV-only seeds on fixed historical allocations and explicitly says they are not the nine original nested designs; Fig. 3B caption identifies the six runs as three allocation-only and three joint nested seeds, with historical $D$ separate.

## 2. Academic writing and organization
- Abstract rewritten to **138 detex words** (<150), accessible language, and free of internal dataset/arm/budget notation.
- Introduction and Related Work sharpen the research gap: prior scaling/benchmark work does not jointly test fixed-budget allocation rankings across inner-CV designs, separate prediction energy from temporal alignment, or test useful-probe disagreement.
- Results subsections lead with their scientific findings; transitions connect RQ1→RQ2→RQ3→synthetic tests.
- Sec. 5.3 simplified substantially: condition-stratum inventory, duplicates, PCA details, seed IDs, and secondary diagnostics moved to Supplement S11/S12/S17; quantitative uncertainty, small regret, retrospective scope, and qualifications retained.
- Synthetic construction briefly explained in main Experimental Design (four demeaned features per representation, shared random ROI maps, AR(1)/equicorrelated Gaussian residuals and SNR mixtures) with full specification in Supplement S5.
- Discussion simplified around the practical warning and actionable evaluation guidance; removed audit-log language and repeated qualifications.
- Main now provides explicit reporting recommendations: ranking stability across allocation draws and inner-CV seeds, energy-versus-alignment diagnostics under temporal nulls, absolute usefulness and regret for every probe passing the gate, and abstention where external usefulness is absent.

## 3. Visual and table polish
- **Figure 1 preserved byte-identically** (SHA-256 `1408a2448b8d87f6370212239e61e82aba85536476ecfe929443a81e762795f1`).
- **Fig. 2C:** probability axis fixed at 0–1; retrospective cutoff/count and historical-reference annotations moved outside the plotting area; sorted seed alignment preserved.
- **Fig. 3:** design retained; labels and caption simplified; y-label collision removed.
- **Fig. 4:** uses CBraMod/LaBraM encoder names, explicit $N_6$/$N_9$ direction labels, simpler probe legends, and original endpoint gains only; feature-offset sensitivity moved to Supplement S5 (with endpoint-change details added there).
- **Table 1:** shortened and set with ragged-right columns (`array` + `\hyphenpenalty=10000`) to eliminate awkward hyphenation/spacing. **Table 2 retained** with verified external-control values.
- **Orphan prevention:** Discussion and Limitations complete on page 5; page 6 contains Fig. 4, Generative AI Use Disclosure, and References only. Results section includes a short lead-in sentence so its heading is not orphaned at the bottom of page 3.

## 4. Verification and build
- **Verifier:** `pilot/transfer/icme_r21c/r21c_verify.py` → `R21C_INDEPENDENT_VERIFICATION.json`: **35/35 PASS, 0 FAIL**; `R21C_CLAIM_EVIDENCE_LEDGER.csv` has 35 source-bound entries.
- Verifier includes: Eq.(3) definitions/formula and independent matrix fixture; ternary energy/alignment wording checks; 0/9 vs 5/30; useful-disagreement definition; Fig. 2–4 independent source recomputation against `R21C_FIGURE_DATA.json`; renderer/caption polish assertions; Fig. 1 hash; source receipt checks (R21B 71/71, R20C, R12B 35/35, R12F_B 30/30); Table 1/2 checks; abstract and writing checks; clean rebuild from official extracted `ieeeconf.cls`; PDF/vector/font/anonymity checks; orphan-layout page checks; supplement S1–S17 sequence; ZIP parity.
- **Build:** main **6 pages**, supplement **9 pages**; clean official-template build with zero overfull/undefined/error warnings; US Letter; all fonts embedded; zero Type 3 fonts; zero raster images; anonymous metadata; no internal codes.
- **Visual inspection:** all final main/supplement pages and updated figures inspected at reading size after final build.
- **Resource use:** local verification only; no fitting/scoring/GPU/downloads/private-data access.

## 5. Deliverables
- `paper/icme2027/main_anonymous_icme2027.pdf` (6 pages)
- `paper/icme2027/supplement_anonymous_icme2027.pdf` (9 pages)
- `paper/icme2027/overleaf_icme2027_r21c.zip` (clean-build verified: 6 + 9 pages)
- Updated figure assets/previews: `paper/icme2027/figures/fig{2,3,4}_*.{pdf,svg,png}` and `paper/icme2027/R21C_VISUAL_REVIEW_SHEET.png`
- Updated renderer: `paper/icme2027/render_r21b_figures.py` (generates R21C figure data in `pilot/transfer/icme_r21c/R21C_FIGURE_DATA.json`)
- Verification/report: `pilot/transfer/icme_r21c/{r21c_verify.py,R21C_INDEPENDENT_VERIFICATION.json,R21C_CLAIM_EVIDENCE_LEDGER.csv,R21C_FIGURE_DATA.json,R21C_FINAL_REPORT.md}`

## 6. Remaining reviewer concerns / limitations
1. NeuroBOLT discovery remains retrospective, outcome-informed, discovery-cohort-only (12 participants/15 scans), with overlapping 9-fit/3-held folds (6/9 training overlap) and no untouched external validation.
2. B720/B1440 random controls lack N6/B360; PCA rows are single-arm; two-endpoint results are not comparable to three-allocation evidence.
3. ds007216 inference conditions on fixed participants (n=13); 30 CV-only seeds share allocations/participants and leave N3 invariant (inner-CV design sensitivity, not population variation); ds007216 B720 is unqualified.
4. Circular-shift averages suppress correlation; restricted residual covariance is small but nonzero; averages do not rule out slow drift or single-shift variance; fixed-reference energy identity requires fixed designs/V and target-independent penalties; no temporal decoder or calibrated predictor was evaluated; 89% C1 attribution remains descriptive, not causal.
5. Synthetic results are controlled existence evidence across dependent teacher–SNR settings; C1 per-ROI replay omitted at compute cap; 1/12 global arms useful.
6. Top-k ROI subsetting is leakage-free but not supervision-budget-matched; fixed paired budgets differ from scanner cost.
7. Main is exactly six pages with little spare room; supplement retains minor float-induced whitespace on late pages.

## 7. Preservation and closeout
- Pre-existing legacy `paper/icme2027/render_r19a_figures.py` unstaged user edits preserved untouched. Scoped R21C public-safe changes committed/pushed; remote HEAD verified. **STOP after ICME-R21C.**
