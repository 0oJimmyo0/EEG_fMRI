# ICME-R14B3-V Final Report — Independent Production-Model Replay & Verification Closeout

**Stage:** ICME-R14B3-V (`codex/t0-transfer-r11b`). **Starting HEAD:** `430825d04e9ac7af970150aaf483d0820b24210b`.  
**Verification:** **`5/5 PASS`** (`results/r14b3v_independent_replay_receipt.json`, `wall_s = 56.37`, zero stderr).  
**Status:** Complete; **explicit STOP after R14B3-V**. Zero R12H / NeuroBOLT / R14C / new datasets / architectures / manuscript drafting.

---

## 1. Documented Limitation in R14B3 Task 4 (Additive)

The original `r14b3_analysis_and_verify.py` Task 4 check compared two translated `sklearn` training fits at a hardcoded penalty; it did **not** independently replay production predictions, `gamma = 0`, actual CV penalty selection, matched-df bisection, or actual `gamma = 0` SVD fallback cases. All original R14B3 artifacts remain byte-identically preserved.

## 2. Independent Production Replay (`96` Cells, Zero Production Helpers in Reference Path)

Using standalone `sklearn.preprocessing.StandardScaler`, `sklearn.linear_model.Ridge(solver="svd", fit_intercept=True)`, `scipy.linalg.svd(..., lapack_driver="gesvd")`, and independent CV selection + 300-step matched-df bisection across **all 4 designs × `F1/C1` × `N3/Nhi` × `A/C` × `gamma={0,1,2}` × modes `A/B/C`**:
- **`max_pred_diff = 5.46e-12`**
- **`max_nmse_diff = 4.44e-16`**
- **`max_alpha_diff = 3.41e-13`**
- **`max_df_diff = 2.66e-15`**

## 3. Centering Origins, Real `gamma=0` SVD Fallback & Aggregate Closures

- **Outer-origin vs inner-training-origin centering parity (`ds003768 B270 F1 N3`, `gamma=0`):** `max_val_pred_diff = 1.76e-12`.
- **Actual recorded `gamma=0` SVD fallback case reproduced & verified (`C1`, `u=2`, `d=1`, `N9`, `fold=0`):** `scipy.linalg.svd(..., lapack_driver="gesvd")` vs direct normal equations `(Z^T Z + αI)β = Z^T Y_c` yields **`diff = 1.78e-13`**.
- **Closures & R14B parity:** `max_8cell_cl = 1.30e-18`, `max_rep_id = 4.34e-19`, `max_3way_cl = 3.25e-19`, `max_r14b_par = 2.22e-16`.
- **Public-safety scan:** `0` hits.

## 4. Reporting Clarifications & Remaining Limitations

- Fixed-penalty refitting (**Mode B**) changes both feature standardization scaling and design geometry under shifted training rows (not solely `β` in a fixed coordinate frame).
- Quoted percentages (`69%`, `79%`, `82%`, `94%`) are **descriptive contrast ratios**, not causal attribution claims.
- All original Holm families are preserved unchanged.
- **Unresolved limitation:** Full-universe independent `sklearn` refits of `C2/F2/R1/R2` across all `gamma` values were not re-executed here (representative deterministic allocations replayed for all 4 designs × 3 modes × `F1/C1` × `N3/Nhi` × `A/C`).

## 5. Resources Used

| Resource | Limit | Actual Used | Status |
|---|---|---|---|
| CPU core-hours | `<= 15.0` | `~0.016` core-h (Job `15501362`: `00:03` + Job `15501370`: `00:57`) | **PASS** (`0.1%`) |
| Workers | `<= 4` | `1` | **PASS** |
| Peak RAM | `<= 8 GB` | `~0.29 GB` (`MaxRSS = 292,788 K`) | **PASS** (`3.6%`) |
| GPU | `0` | `0` | **PASS** |
| Incremental storage | `<= 1 GB` | `< 5 KB` | **PASS** |
| Downloads | `0` | `0` | **PASS** |
