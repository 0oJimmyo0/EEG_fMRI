# ICME-R17E Verification Ledger

| Check | Target / Source | Verified Result | Status |
|---|---|---|---|
| Starting HEAD / remote | `codex/t0-transfer` (PR #3) | `4ea1af4b0595754f1a6cf56db1b5fd8b0f50dc9e` | PASS |
| Official SPS template archive | `ieeeconf.cls` V1.1 | `77950d4bb10945d218da497a94db5c880545ee5f0d9358f1cf0fbeac2d74ddc8` | PASS |
| Literal Markdown `**` | `main.tex` & extracted PDFs | Fixed line 109 → `\textbf{...}`; `0` hits in main & supp PDFs | PASS |
| Ooi et al. (2025) citation | `Nature` 644(8077):731–740 | Full verified author order + DOI `10.1038/s41586-025-09250-1` | PASS |
| Synthetic teacher & SNR | `r12h_common.py`, `r12h_generator.py` | $Y = c_s S + c_e E$, $k=4$, $\phi=0.6$, $\rho=0.4$, $\mathrm{SNR}\in\{0,0.1,0.5,2.0\}$ | PASS |
| 120 candidate pairs | `R12I_V_120_CELL_REPLAY.csv` | `2` reps (`C1,F1`) × `10` primary conds × `6` readout pairs = `120` | PASS |
| 6 original reversals | `R12I_V_ORIGINAL_6_STRINGENT_REVERSALS.csv` | All 6 `F1`/shared/correlated; 5 `F1_planted`; 2 offset-dep., 4 survive | PASS |
| Main↔Supplement cross-ref | Visual inspection of `main-4.png` | Fixed `Table~S5` → `Table~S4` matching `\label{tab:supp_reversals}` | PASS |
| Main PDF compliance | `main_anonymous_icme2027.pdf` | 5 pages, US Letter, 139-word abstract, 0 warnings, 0 Type 3, embedded | PASS |
| Supplement PDF compliance | `supplement_anonymous_icme2027.pdf` | 3 pages, US Letter, 0 warnings, 0 overfull, 0 Type 3, embedded | PASS |
| Supplement ZIP | `supplement_anonymous_icme2027.zip` | `719 KB` (`<= 20 MB`), 18 public-safe files | PASS |
| AI disclosure | `main.tex` | Included (`\section*{Generative AI Use Disclosure}`) | PASS |
