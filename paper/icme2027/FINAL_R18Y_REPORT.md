# FINAL REPORT — ICME-R18Y (Final Evidence Integration & Manuscript Refinement)

- **Branch:** `codex/t0-transfer` (PR #3); **Baseline HEAD:** `8fd5d6bf779ea1c07116efdee3a7d6546ea74e64`
- **Scope:** Manuscript/supplement integration of verified `ICME-R18X-V` evidence (`P1–P7`), strict exclusion of `P8–P11`, clean official SPS rebuild, visual QA, and packaging. **Zero** new experiments, **zero** GPU hours, **zero** private-cache access, **zero** historical overwrites.

## Deliverables (`paper/icme2027/`)
- `main_anonymous_icme2027.pdf` — **6 pages**, US Letter, **142-word abstract**, unmodified SPS `ieeeconf.cls` V1.1 (`doubleanonymous`), `0` Type 3 fonts, `100%` embedded.
- `supplement_anonymous_icme2027.pdf` — **4 pages**, **`ZERO_WARNINGS`**, `0` Type 3 fonts, `100%` embedded.
- `supplement_anonymous_icme2027.zip` — **`946K`** (`<= 20 MB`, anonymous PDF + source + public-safe `R18XV` CSV/JSON data).
- `overleaf_icme2027_r18y.zip` — **`138K`** self-contained Overleaf import ZIP (`main.tex`, `supplement.tex`, `references.bib`, `IEEEtran.bst`, `ieeeconf.cls`, `figures/*.pdf`).
- `R18Y_VERIFICATION_LEDGER.md` — full denominator audit, build/font checks, and fresh skeptical reviewer assessment.

## Summary of Integrated Changes
- **Main paper (`main.tex`):**
  - Integrated **`P1–P3`** into Abstract and RQ2 (`Table 4` metric sensitivity: NMSE `79/41/0`, Pearson `r` `120/0/0`, `R²` `38/82/0`; disagreements `41/120`, `41/120`, `82/120`; `0` `N9` prefs; Pearson `|D^(r)|`: `0.004668 → 0.000050`, `-98.94%`).
  - Added mathematical expectation equation explaining why averaging across lagged circular shifts suppresses temporal correlation while preserving MSE energy; cautioned against single-shift/causal over-interpretation.
  - Added concise pointer paragraph to **Supplement S7–S9 (`P4–P7`)** and updated Limitations to disclose weak usefulness, 9-participant universe-level top-`k` ranking, and the compute-capped `C1` per-ROI omission.
- **Supplement (`supplement.tex`):**
  - Updated **Section S6** with `ICME-R18X-V` matched-protocol parity receipts.
  - Added **Section S7 / Table S5** (matched synthetic Pearson-`r` reversals: `6/18` strict, `3/8` useful strict, `4/8` boot-EP, `2/6` orig useful strict).
  - Added **Section S8 / Tables S6–S7** (matched `F1` per-ROI $\alpha_r$: `15/9/7`, `15/10/8`, `15/15/12`; real `ds007216` per-ROI: `0/48`, `F1 A_ROI=N3` `4/4`, `D_ROI` rises `4/4`).
  - Added **Section S9 / Table S8** (top-`k` ROI subsets: `183/768` point-est, `0/768` 95% CI, `0/768` useful, all `R² < 0`, disclosing 9-participant universe-level ranking).

## Remaining Honest Issues
- Core real-data usefulness remains weak (`0/90`, `0/360`, `0/768` CI-supported).
- `C1` matched per-ROI synthetic check remains omitted (budget-capped at `94.79/100.0` core-h in `R18X-V`; `1/12` useful global arms).
- Minor cosmetic `lineno` warning from `ieeeconf.cls` `doubleanonymous` mode (does not affect rendering or compliance).

**Explicit STOP after ICME-R18Y.** No external submission performed.
