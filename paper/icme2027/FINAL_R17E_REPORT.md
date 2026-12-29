# FINAL REPORT — ICME-R17E (Final Manuscript Polish & Anonymous Supplement)

- **Branch / PR:** `codex/t0-transfer` (PR #3)
- **Parent HEAD:** `4ea1af4b0595754f1a6cf56db1b5fd8b0f50dc9e`
- **External immutable evidence:** `codex/t0-transfer-r11b@47f8bbe467dbe1e321363976159354eef9cc1f6d` (read-only)
- **New experiments / GPU / private-cache reads:** None (`0`)

## Deliverables
- `paper/icme2027/main_anonymous_icme2027.pdf` — **5 pages**, US Letter (`612 × 792 pts`), `139`-word abstract, official unmodified SPS `ieeeconf.cls` V1.1 (`doubleanonymous`), `0` warnings/errors/overfull, `0` Type 3 fonts, `0` literal `**`.
- `paper/icme2027/supplement_anonymous_icme2027.pdf` — **3 pages**, US Letter, official unmodified SPS `ieeeconf.cls` V1.1 (`doubleanonymous`), `0` warnings/errors/overfull, `0` Type 3 fonts, `0` literal `**`.
- `paper/icme2027/supplement_anonymous_icme2027.zip` — **719 KB** (`<= 20 MB`), containing both PDFs/TeX sources, `references.bib`, vector/PNG figures, and 6 verified public-safe aggregate CSV/JSON tables.
- `paper/icme2027/PEER_REVIEW_R17E.md` & `paper/icme2027/R17E_VERIFICATION_LEDGER.md`.

## Key R17E Improvements
1. Replaced literal Markdown `**` in `main.tex` line 109 with `\textbf{...}`.
2. Updated `ooi2025longer` in `references.bib` with full verified author order, *Nature* **644**(8077):731–740, and DOI `10.1038/s41586-025-09250-1`.
3. Added exact source-backed synthetic teacher equation ($Y = c_s S + c_e E$), SNR strata, covariance parameters, and exact derivation of the `120` candidate pairs (`2 × 10 × 6 = 120`).
4. Clarified that all `6` original reversals involve `F1`, shared mappings, and correlated residuals (`5` use `F1`-planted teachers; `2` offset-dependent, `4` survive both centering interventions), and strengthened the mechanistic discussion.
5. Created and cross-referenced the complete 3-page anonymous supplement (catching and fixing `Table~S5` → `Table~S4` during visual inspection).

## Stop Condition
**Explicit STOP after ICME-R17E.** No external conference submission, new experiments, or private-cache reads performed.
