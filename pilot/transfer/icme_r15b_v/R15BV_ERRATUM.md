# ICME-R15B-V Additive Erratum to ICME-R15B

**Date:** 2026-12-24  
**Status:** Additive erratum. All original files under `pilot/transfer/icme_r15b/` remain preserved byte-identically.

1. **`R15B_COMPLETE_REAL_DATA_INVENTORY.csv` defects repaired in `R15BV_REPAIRED_COMPLETE_INVENTORY.csv`:**
   - **Defect A:** `R10_NULL_PREDICTORS.csv` uses key `"train_mean"` (`0.9734006330177846`), not `"trainmean"`/`"training_mean"`; original lookup produced `144` blank entries.
   - **Defect B:** `47f8bbe:pilot/transfer/icme_r13d/results/r13d_tasks1_2_mean_and_centering.json` nests at `results[dataset][budget]["orig_intercept"]["F1_N3_{A,C}_abs"]`, not `task2_centering`/`task2`; original lookup silently extracted `0` `ds003768`/`ds002725` records.
   - Repaired inventory has **245 rows, 0 blank fields, all 4 datasets nonempty**: `ds007216=234` (`54` R10 + `90` R11 + `90` R15B), `ds003768=4`, `ds002725=4`, `NeuroBOLT=3`.
2. **`r15b_verify.py` penalty-selection gap closed in `r15bv_independent_verify.py`:**
   - Original `r15b_verify.py` set `alpha_prod = alpha_ref` for non-matched-df arms, checking solver parity conditional on the supplied penalty rather than production CV selection.
   - `r15bv_independent_verify.py` independently reconstructs grouped 3-fold CV curves, `A`/`H`/`CV_1SE` selection, `fixed_norm100`, and `C_rho0.01` bisection and compares directly against **actual saved production `alpha_records`** (exact allocation-index-to-label-slot mapping): **PASS 12/12, `max_rel_diff = 6.28e-16`**.
3. **Historical R10 aggregate vs allocation-specific R15B training-mean baseline:**
   - Historical `R10_NULL_PREDICTORS.csv` reports the pooled `train_mean` baseline (`0.9734006330177846`).
   - `R15B` reports allocation-specific fitted-target means per ROI (`N3/N6/N9` differ; `F1 G_alloc_trainmean = -0.00171946`, preferring `N6`), which cancels identically (`0.00e+00`) across readouts in `G_a - G_b`.
