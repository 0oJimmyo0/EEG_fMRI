# ICME-R19A Verification Ledger

- **Baseline HEAD:** `5575b54784f6fce7b59a709b4753aa71dc617c2a` (`codex/t0-transfer`)
- **Template:** Unmodified official IEEE SPS `ieeeconf.cls` V1.1 (`SHA-256: 77950d4bb10945d218da497a94db5c880545ee5f0d9358f1cf0fbeac2d74ddc8`, `doubleanonymous`).

## 1. Visual Assets & Vector Integrity
| Asset | Width / Placement | Fonts / Format | Status |
|---|---|---|---|
| `figures/fig1_mechanism.pdf` | `\textwidth` (page 2 top) | **Unchanged** byte-identically from `5575b54`; TrueType/CID, `0` Type 3 | **PASS** |
| `figures/fig2_stability_vs_design.{pdf,svg,png}` | `\textwidth` (page 4 top) | `Liberation Sans` + `DejaVu Sans` CID Type 42, `0` Type 3, SVG + 300-DPI PNG | **PASS** |
| `figures/fig3_temporal_and_delta_d.{pdf,svg,png}` | `\textwidth` (page 5 top) | `Liberation Sans` + `DejaVu Sans` CID Type 42, `0` Type 3, SVG + 300-DPI PNG | **PASS** |
| `figures/fig4_synthetic_reversals.{pdf,svg,png}` | `\textwidth` (page 5) | `Liberation Sans` + `DejaVu Sans` CID Type 42, `0` Type 3, SVG + 300-DPI PNG | **PASS** |
| `R19A_VISUAL_REVIEW_SHEET.png` | Combined 4-figure QA sheet | Visually inspected; legend/badge spacing fixed (`Fig. 2B` & `Fig. 3A`) | **PASS** |

## 2. Table Refinements (No New Tables)
- **Table 1 (`tab:cohorts`):** Simplified to crisp 5-column overview (`Cohort`, `Role`, `Split (Tr/Ev)`, `Budget (Arms)`, `Primary Outcome`).
- **Table 2 (`tab:robustness`):** Added `N_9` outcome column (`91%*` bootstrap vs. `0/3`, `0/3`, `0/3`); fixed spacing (`0` overfull).
- **Table 3 (`tab:external_controls`):** Separated prospective evidence (`Primary B270`, `B180 sens.`) from five unadjusted negative controls with `\midrule`.
- **Table 4 (`tab:metric_sens`):** Focused cleanly on metric-dependent preferences (`NMSE 79/41/0`, `Pearson r 120/0/0`, `Eval. R² 38/82/0`, disagreements `41/120`, `41/120`, `82/120`, `0/120` `N9`).

## 3. Build, Font, Format & Anonymity Verification
- **`main_anonymous_icme2027.pdf`:** **6 pages** (`<= 6` incl. refs), US Letter (`612×792 pts`), **~0.5 page remaining on page 6**, **`0` overfull hboxes**, **`0` undefined refs**, **`0` Type 3 fonts**, `100%` embedded, anonymous author block, 1 cosmetic `lineno` ref notice from `ieeeconf.cls`.
- **`supplement_anonymous_icme2027.pdf`:** **4 pages**, **`ZERO_WARNINGS`**, `0` Type 3 fonts, `100%` embedded.
- **`overleaf_icme2027_r19a.zip`:** **`186K`** self-contained import ZIP (`main.tex`, `supplement.tex`, `references.bib`, `IEEEtran.bst`, `ieeeconf.cls`, `figures/fig{1..4}*.pdf`).
- **Data fidelity:** All figures read strictly from frozen verified CSV/JSON artifacts under `pilot/transfer/icme_r16{a,cr,cs,d}/` and `pilot/transfer/icme_r18xv/`. Zero new experiments, zero edits to scientific claims or `supplement.tex` data.
