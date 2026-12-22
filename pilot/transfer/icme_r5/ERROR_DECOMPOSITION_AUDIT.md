# ICME-R5 Task 4 — Independent Audit of Prediction-Error Decomposition

Status: independent recomputation completed over 9024 prediction records (33840 scan predictions; 2165760 scan/ROI values). No production analytical routine imported.

## 1. Numerical closure

- **Scan/ROI closure max abs:** `5.3290705182007514e-15`; max rel: `4.8188698598164251e-15` (tolerance 1e-8). Matches E2 receipt exactly; the claim `closure max abs 0.0` in some summaries is a floating-point reporting error, not a scientific failure.
- **Aggregated condition component closure max abs:** `7.772e-16`; **effect component closure max abs:** `9.784e-16`.
- Independent recomputation vs `ERROR_DECOMPOSITION.csv` condition rows (188): max total diff `0.000e+00`, max component diff `0.000e+00`.
- Identity checked: `MSE = bias² + scale_mismatch + correlation` with population moments ddof=0; covariance and explicit `2*sd_y*sd_pred*(1-r)` forms agree to `2.220e-16` when prediction variance >0.

## 2. Zero-variance handling and aggregation order

- Constant/zero-variance prediction ROIs in E2 scope: 0 (vp≤1e-24) / 0 (vp=0). The covariance form `2*(sd_y*sd_p-cov)` is used continuously; `r=0` flag is defined for vp≤1e-24 but not triggered in these data.
- Decomposition is computed per scan/ROI first; each component is divided by the evaluator-only common-reference `Var_{fold,r}`; components are then averaged over 64 ROIs, scans within participant, 12 draws within participant, and 12 participants. Since all aggregations are linear averages, total and component sums commute with averaging and linear differences (G/I/J) preserve closure. Common-reference normalization cannot enter fitting/selection because it is evaluator-only.

## 3. Signed components, cancellation and scale dependence

- For each condition, bias²/sd-scale/correlation components are non-negative, but **differences** (G, I, J) can have signed contributions; cancellation index is reported in `ERROR_DECOMPOSITION.csv` and can be high when scale-mismatch and correlation changes oppose each other.
- **Important interpretation correction:** `2*sd_y*sd_pred*(1-r)` depends on `sd_pred` as well as `r`. It equals `2*(sd_y*sd_pred - cov(y,pred))`, the covariance/non-scale term, not a pure correlation effect. Therefore scale mismatch and correlation components are not orthogonal mechanisms: changing prediction variance changes both terms. Across 188 condition groups, mean `sd_pred` correlation with mean correlation component is `{pearson_sd_corr:.3f}`; condition Pearson-r mean range `{float(r_vals.min()):.3f}`..`{float(r_vals.max()):.3f}`, prediction variance ratio range `{float(var_ratios.min()):.3f}`..`{float(var_ratios.max()):.3f}`.
- **Do not interpret this algebraic decomposition as causal attribution, mediation, or independent variance shares.** It is an exact descriptive accounting identity.

## 4. Verdict

- Independent checks: **390**, failures: **0**. Numerical closure, zero-variance handling, aggregation order, common-reference normalization and covariance/formula equivalence verified. The only defect is the reporting statement of `0.0` closure instead of the true floating-point residual (~5.33e-15); corrected in `REPORTING_CORRECTIONS.md` and `FINAL_CLAIM_EVIDENCE_MATRIX.md`.

