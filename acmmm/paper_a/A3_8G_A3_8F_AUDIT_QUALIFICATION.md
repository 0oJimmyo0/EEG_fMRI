# A3-8G Audit and Qualification of A3-8F

**Receipt:** `receipts/A3_8G_AUDIT_RECEIPT.json` — `A3_8G_AUDIT_VERIFIED`  
**Scope:** historical A3-8F artifacts preserved unchanged; cached CoMM content cache only; no training/scoring in this audit step.

## 1. Findings

- **A3-8F shared task-agnostic model:** A3-8F trained one feature-only binary classifier per seed/arm. Static audit of `a3_8f_train.py` shows `load_data` references only `slot1_feature_index`, `slot2_feature_index`, `y_bin`, and `weight_shape_equal`; the model receives two 512-D feature vectors and no task ID, filename, shape, color, or texture metadata. There is no separate color vs texture classifier in A3-8F.
- **Conjunction solves both A3-8F task supports exactly:** Across all 102,944 rows of all four A3-8F manifests (fit/selection/calibration/evaluation × color_mismatch/texture_mismatch), recomputing `pred = (color_diff AND texture_diff)` from the content-cache image attributes gives **0 label errors**.
  - `color_mismatch` support contains only states `01` (color same, texture differs) with label 0 and `11` (both differ) with label 1.
  - `texture_mismatch` support contains only states `10` (color differs, texture same) with label 0 and `11` with label 1.
  - Both supports are two-state projections of the same conjunction label rule `y = color_diff ∧ texture_diff`; state `00` is absent from both A3-8F supports.
- **Shortcut availability vs learned exploitation:** The certificate proves that the conjunction rule is *available* and suffices for both supports; it does not by itself prove that a trained model exploits it causally. Historical A3-8F evaluation confirms the frozen shared FUSE2 achieved high performance on those supports (raw U 0.31894 color / 0.29915 texture; preserved). Separately, evaluation of frozen A3-8F checkpoints on A3-8G fully crossed blocks (see A3-8G scientific report) shows mean accuracy 0.7254 (≤0.75 shared ceiling) and a conjunction-like score profile (high on state 11, low elsewhere), whereas target-specific A3-8G classifiers exceed the shared ceiling. No causal shortcut-exploitation claim is made from performance alone.

## 2. Claim qualification

- Historical A3-8F results remain valid as **shared task-agnostic interaction/conjunction utility on two two-state task supports**. They do **not** establish two distinct target-specific interactions (color-specific vs texture-specific); A3-8F cannot distinguish the conjunction shortcut from a task-specific interaction because the supports share the same conjunction decision rule.
- Historical A3-8F files, manifests, checkpoints, and receipts were not modified; hash/status links and historical verification were checked.
- A3-8G separate classifiers on fully crossed four-state blocks are required to distinguish generic/shared utility from target-specific utility; those results are in `A3_8G_SCIENTIFIC_REPORT.md`.
