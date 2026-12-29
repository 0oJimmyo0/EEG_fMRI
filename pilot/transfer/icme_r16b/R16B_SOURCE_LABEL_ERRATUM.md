# ICME-R16B Additive Erratum — Source-Label & Provenance Corrections to R16A

*All R16A and earlier artifacts are preserved byte-identically. These corrections apply additively in `pilot/transfer/icme_r16b/`.*

1. **External `D` estimand label (R16A `TABLE2_CROSS_DATASET_FINDINGS.csv`):** R16A labeled the `ds003768 B270` (`+0.001711`) and `ds002725 B360` (`-0.005871`) rows as `F1 vs C1 Arm A`. **Corrected:** these values are the readout-by-representation interaction **`D = [G_A(F1) - G_A(C1)] - [G_C(F1) - G_C(C1)]`**, not `I_A(F1 - C1)` alone.
2. **Prospective primary status (`ds003768 B270`):** Preserved as **prospective primary** from `ICME-R13B` (`R13B_FINAL_REPORT.md`, pre-outcome freeze `3bf8b2347f6fe49b82335025016abe02d307c1ad`), distinct from retrospective `R13D`/`R14B`/`R14B3` mechanistic analyses and overlapping secondary `B180`.
3. **Secondary budgets & negative findings restored:** `TABLE2_CROSS_DATASET_FINDINGS_CORRECTED.csv` restores `NeuroBOLT B360` (`I_A = -0.011639`, directional replication failure vs `ds007216`), `ds007216` `R11` `D = +0.008403`, `ds003768 B180` (`D = -0.000607, p_t = 0.5178`), and `ds002725 B180` (`D = +0.005404, p_t = 0.3314`).
4. **Exact `ds002725 B360` sign-flip *p*-value:** Preserved exactly as **`p = 0.0625`** (`2^-4`, exact small-$n$ floor for $n=5$; not rounded to `0.063`).
5. **Protocol completeness (`TABLE1_COHORT_DESIGN_CORRECTED.csv`):** Explicitly separates historical vs `R15B` readout coverage, exposure status, overlapping budgets, and `ds002725` missing `N9`.
6. **R14B `D(gamma)` source provenance:** Extracted all 6 exact points (`gamma in {0.0, 0.25, 0.5, 1.0, 1.5, 2.0}`) verbatim from immutable `47f8bbe:pilot/transfer/icme_r14b/results/r14b_feature_shift_summary.json` into `R16B_DS003768_B270_D_GAMMA.csv`.
