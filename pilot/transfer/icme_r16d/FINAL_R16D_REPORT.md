# ICME-R16D Final Report — Exhaustive Verification, Claim Correction & Publication Consolidation

**Date:** 2026-12-25  
**Branch:** `codex/t0-transfer` | **Parent Commit:** `1d173e9743635ff49660c28134314668aafc9419`  
**External Immutable Reference:** `codex/t0-transfer-r11b@47f8bbe467dbe1e321363976159354eef9cc1f6d`  
**Final Classification:** **`MANUSCRIPT_READY_WITH_EXCLUSIONS`**

## 1. Exhaustive Independent Verification (`R16D_INDEPENDENT_VERIFICATION_RECEIPT.json`)

Using a completely independent `StandardScaler` + `scipy.linalg.svd` Ridge reference (no imports from `r16c_hardened`, `r12h_engine`, or `r16cr_*`), with independently reconstructed SHA-256 faithful manifests and inner CV folds:

- **Exhaustive `F1`/`C1` penalty selection (`2 conds × 3 seeds × 2 reps × 360 allocs × 5 arms`):** **`21,600 / 21,600` PASS (`0` mismatches)**.
- **Participant-level NMSE across ALL 24 checkpoints (`2 conds × 3 seeds × 4 reps × 5 arms × 3 labels × 13 eval`):** **`4,680 / 4,680` PASS (`max_abs_diff = 0.00e+00`)**.
- **Manifest reconstruction:** `1,080 / 1,080` exact matches (`0` mismatches).
- **Exact `delta_D = delta_F1 - delta_C1` algebraic identity:** verified to machine precision (`<= 1e-13`) across all 6 corrected design-seed runs.

## 2. Claim Corrections & Exact `delta_D` Decomposition (`R16D_CLAIM_ERRATUM.md`)

- **Corrected temporal-shift counts (restricted `k=9..111` vs original `k=0`):**
  - `D = DeltaG_F1 - DeltaG_C1` increases in **`6/6`** corrected design-seed runs.
  - Signed `DeltaG_F1` increases in **`4/6`** runs (NOT 6/6).
  - Absolute `|DeltaG_F1|` increases in **`4/6`** runs.
  - `DeltaG_C1` decreases in **`6/6`** runs.
  - Original expected-loss preferred labels persist in **`6/6`** runs; individual-shift preference frequencies remain variable.
- **Joint 3-seed participant-averaged `delta_D = delta_F1 - delta_C1`:**
  - `delta_D = +0.001402`, `delta_F1 = +0.000154`, `delta_C1 = -0.001248`.
  - Descriptive signed `C1` contribution: **`89.0%`** (strictly descriptive, not causal).
- **Seeded usefulness coverage (`R16D_SEEDED_USEFULNESS.csv`):**
  - Faithful 3-seed (`360` cells): **`0/360`** beat zero at point estimate, **`0/360`** complete usefulness.
  - Historical single-seed (`90` cells): **`1/90`** beats zero at point estimate, **`0/90`** complete usefulness.

## 3. Final Publication Assets (`pilot/transfer/icme_r16d/`)

- **Figures (vector PDF, `515.52 × 169.2 pts` IEEE double-column width, `DejaVuSans` CID TrueType embedded, zero Type 3, zero internal stage codes):**
  - `FIG1_STABILITY_VS_DESIGN_SENSITIVITY.{pdf,png}`
  - `FIG2_TEMPORAL_CORRESPONDENCE_AND_DELTA_D.{pdf,png}`
  - `FIG3_SYNTHETIC_USEFUL_REVERSALS.{pdf,png}`
  - Combined review sheet: `R16D_VISUAL_REVIEW_SHEET.png`
- **Tables & LaTeX snippets:** `TABLE1_COHORT_DESIGN.tex`, `TABLE2_DESIGN_ROBUSTNESS.tex`, `TABLE_COMBINED_COMPACT.tex`, `R16D_FIGURES_LATEX.tex`.
- **Frozen evidence ledger:** `R16D_CLAIM_TO_EVIDENCE_LEDGER.json`.

## 4. Outstanding Exclusions & Limitations

- Four heterogeneous real cohorts are never pooled; `ds003768 B270` remains the prospective primary external validation; `ds002725` remains exploratory (minimum exact sign-flip `p=0.0625`).
- `ds007216` inference is conditional on the fixed `10` training-core / `13` evaluation participants (`n=13`).
- `R12G` mitigation qualification remains negative (`NO_QUALIFIED_PRIMARY_PROSPECTIVE_DIAGNOSTIC`).
- No universal acquisition or pretraining advantage is claimed.

## 5. Resource Usage (Slurm `neurogroup/batch`)

- `r16d_t12` (`15514104`, 16 CPUs, 145.4s wall, ~0.65 CPU core-h) + rendering (~0.02 core-h), `0` GPU, `0` downloads — well within the 150 core-h / 96 GB / 25 GB ceilings.

**Explicit STOP after `ICME-R16D`.** No manuscript drafting or additional scientific experiments.
