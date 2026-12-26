# FINAL REPORT — ICME-R18 (Manuscript Rewrite & Data-Figure Redesign)

- **Branch / PR:** `codex/t0-transfer` (PR #3)
- **Parent HEAD:** `e7a74bdf41c1557558577b821753aed0f4de5eda`
- **Scope:** Public-safe manuscript rewrite, notation cleanup (`C_df`), and redesign of the three existing data figures ONLY. No workflow diagram yet; **1 full page of headroom** preserved inside the 6-page ICME 2027 limit.
- **New experiments / GPU / private-cache reads:** None (`0`).

## Deliverables
- `paper/icme2027/render_r18_figures.py` — top-conference Okabe-Ito redesign (`render_r17a_figures.py` preserved unchanged).
- `paper/icme2027/figures/{fig1_stability_vs_design,fig2_temporal_and_delta_d,fig3_synthetic_reversals}.{pdf,png}` — TrueType CID Type 42 PDFs (`0` Type 3) + 300-DPI PNGs.
- `paper/icme2027/R18_VISUAL_REVIEW_SHEET.png` — combined QA review sheet.
- `paper/icme2027/main_anonymous_icme2027.pdf` — **5 pages**, US Letter (`612×792 pts`), `139`-word abstract, unmodified official SPS `ieeeconf.cls` V1.1 (`doubleanonymous`), `0` warnings/errors/overfull, `0` Type 3 fonts, `0` literal `**`.
- `paper/icme2027/supplement_anonymous_icme2027.pdf` (3p) & `supplement_anonymous_icme2027.zip` (**888K**).
- `paper/icme2027/R18_VERIFICATION_LEDGER.md`.

## Key R18 Upgrades
1. **Fig. 1:** Shaded unuseful regime above `0.9734` (`P ≡ 0`), dot-and-mean strip plot separating single reference from 3-seed audits, and ordered sequential Preferred Allocation Matrix (`N3` sand, `N6` teal, `N9` navy; `0/9` alt. = `N9`).
2. **Fig. 2:** Replaced duplicate correlation bars with 4-term historical `CBraMod` energy breakdown (`+0.00138` mean energy, `+0.00376` temporal variance, `-0.00004` mean align., `-0.00076` temporal align.) + shifted `r` callout badge (`0.019 → 0.0004`), shaded `D > 0` slopegraph (`6/6` rise), and `δD` attribution with 95% CIs (`89.0%` descriptive `C1` share).
3. **Fig. 3:** Shared y-axis across both panels, signed diverging dumbbell plot across `G = 0` showing `[offset-dep.]` collapse, and directional relative regret bars highlighting `5.75%`.
4. **Prose & Notation:** New ICME cross-modal EEG-to-fMRI title, constructive three-gate audit framing, zero-compute Pearson `r` agreement (`N3 > N6 > N9` across all 5 readouts), `C_df` notation replacing `C_{ρ=0.01}`, and cleaned Table 1–2 formatting.

## Stop Condition
**Explicit STOP after ICME-R18.** Ready for researcher review before any future Fig. 1 workflow diagram or Overleaf re-sync.
