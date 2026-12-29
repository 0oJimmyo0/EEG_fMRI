# ICME-R15B Additive Erratum to ICME-R15A

**Date:** 2026-12-24  
**Status:** Additive erratum. All original files under `pilot/transfer/icme_r15a/` remain preserved byte-identically.

1. **Real-data usefulness inventory completeness:** `pilot/transfer/icme_r15a/REAL_DATA_USEFULNESS_INVENTORY.csv` contained only **17 rows**, omitting rows already tracked in `pilot/transfer/icme_r10/R10_ABSOLUTE_PERFORMANCE.csv` (**54 model cells** = `162` rows across `A/H/C × 6 representations × N3/N6/N9`). Reconstructed completely in `R15B_COMPLETE_REAL_DATA_INVENTORY.csv`, separating `UNAVAILABLE` evidence from `FAIL` qualification.
2. **Scope of zero allocation regret:** `R13D`'s reported `max_cross_protocol_regret_nmse = 0.000000` covers the **4 designs on `ds003768` and `ds002725` ONLY** — **NOT `ds007216`**. Independently reconstructed from `R10_ABSOLUTE_PERFORMANCE.csv` (full precision, verified in `r15b_engine_and_analyze.py`), `ds007216` `A / C` preferred labels are:
   - `C1`: `N3 / N6` (disagreement!)
   - `C2`: `N3 / N6` (disagreement!)
   - `F1`: `N9 / N3` (endpoint reversal & disagreement!)
   - `F2`: `N3 / N3`
   - `R1`: `N6 / N6`
   - `R2`: `N6 / N6`
3. **Machine-readable verification:** `r15a_verify.py` used report-string presence checks for `R11`, `R13D`, and `R14B3`. `r15b_verify.py` replaces these with direct source-key and numerical comparisons wherever machine-readable JSON/CSV sources exist.
