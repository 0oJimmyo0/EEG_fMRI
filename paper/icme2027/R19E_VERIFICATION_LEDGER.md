# ICME-R19E Verification Ledger — Final Abstract Correction and Overleaf Sync

- **Branch / base:** `codex/t0-transfer`, baseline `e2ebcc6f42089d2543ec33a31a1875269d1b8c28`.
- **Scope:** replace abstract verbatim, verify claims/length/rendering/anonymity/references/six-page compliance, rebuild PDFs/ZIP, sync verified sources to Overleaf, preserve concurrent edits, update records. **Zero** experiments, installs, or conference submission; figures byte-identical.
- **Independent receipt:** `pilot/transfer/icme_r19e/R19E_INDEPENDENT_VERIFICATION.json` (**191/191 PASS**; script `verify_r19e.py`).

## 1. Abstract replacement and claim verification

| Check | Result |
|---|---|
| Verbatim replacement | Main abstract normalized-whitespace text matches the user-supplied abstract exactly (`abstract_verbatim_exact: PASS`). No other main/supplement/references/figures content was changed except rebuilt PDF outputs and records. |
| Length | **135 words** (`<150`, target 125–145). |
| Four separately analyzed cohorts | Table 1 / non-pooling language preserved; no cohort pooling claim added. |
| 91.3% evaluation bootstrap | Historical fixed-design evaluation-participant bootstrap 91.3% (10,000 replicates). |
| None of nine alternative training designs | `0/9` across three seeds × CV-only, allocation-only nested, joint nested designs. |
| Preferred predictor worse than zero baseline | Historical Adaptive $N_9$ NMSE `0.97828796 > 0.97336081` zero baseline; excess `+0.00493` verified from `R15BV_F1_READOUT_TABLE.csv`. |
| Circularly shifting fMRI targets | NMSE interaction $D_k>D_0$ in `607/618` individual restricted shifts (98.2%); Pearson magnitude weakened from `0.004668` original to `0.000943` individual-shift mean and `0.000050` signed shift average. |
| External cohort all four configurations favored three participants | `ds003768` B270 `F1/C1 × A/Cdf` all prefer `N3`; significant interaction `D=+0.001711` (`p_t=0.02196`, `p_sf=0.01465`). |
| Controlled simulations | Six stringent useful reversals from `9` useful pairs across three settings, max relative regret `5.75%`. |
| Conclusion | Stable benchmark rankings alone insufficient for data-collection recommendations; supported by design sensitivity (`0/9`), usefulness failure (`0/90` historical; `0/360` seeded), and temporal contrast. |

## 2. Build, rendering, anonymity, references, six-page compliance

- `main_anonymous_icme2027.pdf`: **6 pages**, US Letter, 145→**135-word abstract**, **16 references**, 0 raster images, 0 Type 3 fonts, 0 overfull/undefined/actual warnings, anonymous metadata (`Author names withheld for review`), title metadata matches shortened title.
- `supplement_anonymous_icme2027.pdf`: **5 pages**, US Letter, same font/raster cleanliness.
- `overleaf_icme2027_r19e.zip`: clean source/class/bst/figure archive; extracted and clean-compiled in fresh directory (6 + 5 pages).
- All 11 pages rendered at 110 dpi and visually inspected; no clipping/overlap.
- Claims/captions/cross-references/numerics verified by `verify_r19e.py` (**191/191 PASS**).
- Figures unchanged from baseline `e2ebcc6`.

## 3. Overleaf sync and source parity

- **Pre-sync remote HEAD:** `ae764b0c05ba2bb5eed579e6f4eba1991728cdfc` (expected matched); checked before syncing and found no concurrent edits beyond the previously synced R19A state.
- **Synced sources (7):** `main.tex`, `supplement.tex`, `references.bib`, `figures/fig1_mechanism.pdf`, `figures/fig2_stability_vs_design.pdf`, `figures/fig3_temporal_and_delta_d.pdf`, `figures/fig4_synthetic_reversals.pdf`.
- **Preserved existing Overleaf files:** `fig1.pdf`, `ieeeconf.tex`, `refs.bib`, `ieeeconf.cls`, `IEEEtran.cls`, `IEEEtran.bst`, legacy figure files — left untouched.
- **Post-sync Overleaf HEAD:** `ae72e5913c5f04f747ef672a368c82c8ce421507` (normal fast-forward push `ae764b0..ae72e59`; **no force-push**).
- **Parity:** all seven synced files in Overleaf HEAD match local SHA-256 byte-for-byte; clean compile directly from Overleaf tree yields 6 + 5 pages; see `pilot/transfer/icme_r19e/OVERLEAF_SYNC_RECEIPT.json`.
- **GitHub remote:** source commit `989f57c38be6fccb9a05579d9cd1956e91b1fc4f` pushed; final records commit pushed after this ledger; remote HEAD verified equal to local at closeout (see final report/current stage).

## 4. Records and closure

- Updated `CURRENT_STAGE.md`, `MEMORY.md`, `pilot/transfer/icme_r19e/FINAL_R19E_REPORT.md`, `pilot/transfer/icme_r19e/OVERLEAF_SYNC_RECEIPT.json`, `supplement_anonymous_icme2027.zip`.
- **STOP after ICME-R19E.** No conference submission performed.
