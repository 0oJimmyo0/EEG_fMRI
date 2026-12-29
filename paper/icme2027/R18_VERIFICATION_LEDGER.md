# ICME-R18 Verification Ledger

| Check | Target / Source | Verified Result | Status |
|---|---|---|---|
| Starting HEAD | `codex/t0-transfer` | `e7a74bdf41c1557558577b821753aed0f4de5eda` | PASS |
| Official SPS template | `ieeeconf.cls` V1.1 | `77950d4bb10945d218da497a94db5c880545ee5f0d9358f1cf0fbeac2d74ddc8` | PASS |
| `render_r18_figures.py` | Strictly `pilot/transfer/icme_r16{a,cr,cs,d}/` | Generated 3 PDFs (TrueType Type 42, 0 Type 3), 3 PNGs (300 DPI), review sheet | PASS |
| Visual figure audit | `fig1`, `fig2`, `fig3` + `R18_VISUAL_REVIEW_SHEET.png` | Fixed Fig. 1B/1C title/tick spacing, Fig. 2A badge, Fig. 3A legend; zero overlap/clipping | PASS |
| Title & framing | `main.tex` & `supplement.tex` | *When Linear Probes Disagree: Auditing Data-Allocation Reliability in Cross-Modal EEG-to-fMRI Translation* | PASS |
| Abstract word count | `main.tex` | `139` words (strict `100–150` range) | PASS |
| Zero-compute mechanisms | `FIG1_F1_ALLOC_CURVES.csv`, `FIG2B_F1_4TERM_DECOMP.csv` | Pearson `r`: all 5 readouts agree `N3>N6>N9`; 4-term: `+0.00138 + 0.00376 - 0.00004 - 0.00076 = +0.00433` | PASS |
| Notation & hygiene | `main.tex` & `supplement.tex` | `0` hits for `C_{\rho=0.01}`, `**`, `\resizebox`, or internal stage codes | PASS |
| Main PDF compliance | `main_anonymous_icme2027.pdf` | **5 pages** (1 full page headroom for future Fig. 1 workflow), US Letter, `0` warnings/errors/overfull, `0` Type 3 | PASS |
| Supplement PDF & ZIP | `supplement_anonymous_icme2027.{pdf,zip}` | 3 pages, `0` warnings/overfull/Type 3; ZIP `888K` (`<= 20 MB`), public-safe | PASS |
| Historical artifacts | `pilot/transfer/icme_r16*`, `render_r17a_figures.py` | Untouched | PASS |
