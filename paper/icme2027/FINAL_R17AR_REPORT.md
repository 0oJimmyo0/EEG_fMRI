# ICME-R17A-R Final Report — Statistical Correction, External Evidence & Template Audit

**Date:** 2026-12-25  
**Branch:** `codex/t0-transfer` (PR #3) | **Parent HEAD:** `20d52af5ddd83d09cdbd70bfe970d00e316fb3a1`  
**External Immutable Reference:** `codex/t0-transfer-r11b@47f8bbe467dbe1e321363976159354eef9cc1f6d`

## Summary of Changes & Verification
- **Gate 1 (Official SPS Template):** `https://bit.ly/SPSpapertemplate` resolves to Overleaf `xdqvgfmfghwj` (HTTP 200), but unauthenticated `.zip` download is unavailable (`/download` returns HTTP 404). Documented as an explicit **UNRESOLVED access blocker** in `R17AR_TEMPLATE_COMPLIANCE.md`; `IEEEtran.cls` (`da751920…`) is used strictly as an interim build harness, NOT claimed as SPS compliance. Updated `icme-scientific-writing` skill to prevent future silent substitution.
- **Gate 2 (Statistical Reporting Audit):** Confirmed and fixed `p_t` vs `p_sf` mismatch (`R17AR_STATISTICAL_REPORTING_AUDIT.md`). Both paired-$t$ and exact sign-flip $p$-values are now reported explicitly for every contrast.
- **Gate 3 (Scientific Argument & Abstract):** Rewritten abstract (`~142` words), avoided equating paired observations with scanner-time/financial costs, removed inline SHA-256 and checkpoint counts from the main body.
- **Gate 4 (External Evidence):** Added quantitative `ds003768 B270` primary (`D=+0.001711`, 95% CI `[+0.000298,+0.003124]`, `p_t=0.02196`, `p_sf=0.01465`, `9/12` positive, no reversal), `B180` sensitivity (`D=-0.000607`), and all **5 frozen controls** (`Table 3`).
- **Gate 5 (Native Typography):** Removed ALL `\resizebox` text-shrinking across Tables 1–3; all 3 refined vector PDF figures preserved with CID TrueType embedded fonts and zero Type 3 fonts.
- **Gate 6 (Peer Review & Clean Build):** Fresh critical review recorded in `PEER_REVIEW_R17AR.md`; clean `pdflatex`/`bibtex` build verified with **0 Type 3 fonts, 0 undefined references, ≤ 6 pages, US Letter, anonymous visible/metadata fields**.

## Resources
- CPU `< 0.1 / 15` core-h, GPU `0`, RAM `< 2 / 16` GB, new storage `< 1 MB / 2 GB`, `0` experiments/private-cache reads/external uploads.

**Explicit STOP after `ICME-R17A-R`.** No R17B, new experiments, external uploads, or submission.
