# A3-10B-R Versioned Erratum — Corrected Primary Metrics & Source-Level Audit

**Date:** 2026-12-28  
**Correction Protocol SHA-256:** `643a7ee8cbcb8a594ea8cef3a93aa95fd49a5e510d8207a3a37f7ba0f480acf4`  
**Historical A3-10B artifacts:** preserved byte-identical unmodified.  
**Supersedes:** primary/secondary contrasts, factorial tables, epoch tables, transfer diagnostics, and verifier claims from A3-10B.

## Confirmed Defects (Root Causes)
1. **D1 (`a3_10b_analyze.py:228`):** Parsed `int(b.split(':')[0])` as `shape` instead of loading authoritative `block_id -> shape` from `comm_fixed_blocks_private_v1.json`. Because `block_id` encodes `block_index:0`, `170/171` blocks (`5,440/5,472` rows) received the wrong shape, and `shape_masks = 0..9` dropped `161/171` blocks (`5,152/5,472` rows = `94.15%` of the evaluation set), retaining only 10 single blocks (all actually shape 0).
2. **D2 (`a3_10b_analyze.py:301-308`):** Omitted distinguishing-state masks (`up`: `01/10`, `down`: `00/11`; `2,736` rows each, exact `0.05` weight/shape), reporting overall 4-state accuracy instead of distinguishing accuracy.
3. **D3 (`a3_10b_analyze.py:356`):** Mixed overall 4-state evaluation accuracy/NLL with distinguishing selected/unselected1530 populations in transfer diagnostics.
4. **D4 (`a3_10b_verify.py`):** Reconstructed primary statistics from derived `A3_10B_ACCURACY_BY_SHAPE.csv` instead of raw logits and authoritative manifests, inheriting D1/D2 silently.
5. **Scope check across historical stages:** grepped `split(':')` across `a3_9*.py` and `a3_10*.py`; only `a3_10b_analyze.py:228` used the prefix as `shape` (all prior uses were tuple sort keys).

## Historical vs Corrected Primary Effects (FUSE2 Distinguishing Accuracy, df=9, Holm-3)

| H | Historical (D1+D2) | Corrected (Source-level) | Δ (new − old) | Hist Reject | Corrected Reject |
|---|---:|---:|---:|---|---|
| **H1** | +0.09979 | **+0.18507** | +0.08528 | True | **True** |
| **H2** | +0.07948 | **+0.18482** | +0.10534 | True | **True** |
| **H3** | -0.00542 | **-0.04201** | -0.03660 | False | **True** |

**Major decision change:** **H3 flipped from `FAIL TO REJECT` (`-0.00542`, `p_Holm=0.6542`) to `REJECT` (`-0.04201`, `p_Holm=1.106e-04`, `10/10` LOSO reject)** — a negative sub-additive interaction between support diversity `k` and loss mass `alpha`.

## Mandatory Source-Level Verification Rule
Future verifiers MUST reconstruct metrics directly from raw saved logits and authoritative private manifests without importing production code or reading derived metric CSVs, and MUST include explicit rejection sentinels for shape-mapping, row-dropping, mask-omission, mask-reversal, target-shift, and normalization errors.
