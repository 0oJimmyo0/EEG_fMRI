# FINAL REPORT — ICME-R19D (Final Editorial Polish & Submission-Candidate Build)

- **Branch:** `codex/t0-transfer` (PR #3); **Baseline HEAD:** `176666e69e369687f56fcf9cb98ea7f71960c8e1`
- **Scope:** final editorial polish only. **Zero** new experiments, fitting, data access, GPU, downloads, or installs; figures byte-identical.

## Editorial changes
- **Title:** `When Linear Probes Disagree: Auditing Data Allocation in EEG-to-fMRI Translation` (main, supplement, PDF metadata).
- **Abstract:** 145 words, accessible; retains 360-observation allocation decision, 91.3% fixed-design bootstrap vs no alternative design, restricted-shift contrast, real-data usefulness failure/abstention, external replication without reversal, and synthetic reversals; removed p-values, secondary denominators, undefined notation, and internal labels.
- **Results:** simplified; moved joint bootstrap probabilities, partition inventories, and detailed boundary statistics to Supplement S3/S10; added verified original Adaptive N9 advantage over N6 (`0.00090`) and excess error over zero (`0.00493`) from `R15BV_F1_READOUT_TABLE.csv`.
- **Section 5.3:** renamed `Allocation Contrasts Under Temporal Shifts`; explicit separation of individual-shift attenuation, signed averaging cancellation, and descriptive comparator attribution (89.0% C1 share, not causal).
- **SD qualification:** verified `SD=0.00110–0.00131` is SD of signed `D_k^(r)` (signed mean range `[-8.4e-5,+8.1e-5]`, min–max `[-0.00408,+0.00356]`), not absolute magnitude; wording corrected in main/supplement.
- **Discussion:** concrete CBraMod allocation/abstention example replaces checklist prose; removed unexplained prior covariance-aware mitigation clause from main Limitations; other limitations preserved.
- **Supplement:** trimmed ~250 words while preserving all tables/numbers; 4 text pages + final Table S9 (isolated S9 could not be eliminated due double-column float placement; documented as not feasible).

## Build & verification
- `main_anonymous_icme2027.pdf`: **6 pages**, US Letter, **145-word abstract**, 16 references, **0** raster images, **0** Type 3 fonts, **0** overfull/undefined/actual warnings, anonymous metadata.
- `supplement_anonymous_icme2027.pdf`: **5 pages**, US Letter, same font/raster cleanliness.
- `overleaf_icme2027_r19d.zip`: clean source/class/bst/figure archive; extracted and clean-compiled in a fresh directory (6 + 5 pages).
- Independent verification: **201/201 PASS** (`pilot/transfer/icme_r19d/verify_r19d.py` → `R19D_INDEPENDENT_VERIFICATION.json`).
- All 11 pages rendered at 110 dpi and visually inspected.

**Explicit STOP after ICME-R19D. No Overleaf sync performed.**
