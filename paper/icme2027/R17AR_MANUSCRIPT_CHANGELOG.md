# ICME-R17A-R Manuscript Changelog (vs. `20d52af`)

1. **Abstract rewritten** (`158` → `~142` words): avoids equating paired observations with financial/scanner-time costs; adds prospective external interaction (`D=+0.00171`, `p_t=0.022`, `p_sf=0.015`) and exact `5.75%` synthetic directional relative regret.
2. **Statistical reporting mismatch fixed (`R17AR_STATISTICAL_REPORTING_AUDIT.md`):** both paired-$t$ (`p_t`) and exact sign-flip (`p_sf`) $p$-values are now reported explicitly everywhere in Methods, Results, and Tables 1–3.
3. **Prospective external evidence strengthened:** added dedicated Subsection V-B and **Table 3** (`tab:external_controls`) reporting `ds003768 B270` (`D=+0.001711`, 95% CI `[+0.000298,+0.003124]`, `p_t=0.02196`, `p_sf=0.01465`, `9/12` positive, no reversal), `B180` sensitivity (`D=-0.000607`), and all five temporal/mismatch controls from immutable `R13B` records.
4. **Native table typography restored:** removed ALL `\resizebox` text-shrinking from Tables 1 and 2; promoted Table 2 to full-width `table*` with `\footnotesize` native font size.
5. **Engineering jargon trimmed:** removed inline SHA-256 hashing formulas and checkpoint-count lists from the main body (deferred to supplement outline).
6. **Template compliance honestly documented (`R17AR_TEMPLATE_COMPLIANCE.md`):** official SPS `ieeeconf.cls` requires interactive Overleaf download; `IEEEtran.cls` is strictly marked as an interim build harness, NOT SPS compliance.
