# ICME-R10 Numerical Closure Tolerance Addendum V1

**Status:** additive, post-outcome numerical verification clarification; original frozen protocol/config/freeze manifest remain byte-unchanged. No estimand, metric definition, preprocessing, allocation, readout, threshold or classification was changed.

## Finding

The original frozen protocol §5 stated `NMSE decomposition closure tolerance 1e-8 per scan/ROI` following the historical R5 convention. In R10 ds007216, the frozen R9B residualized DiFuMo-64 targets retain raw BOLD numerical scale: ROI variance is approximately `6.4e8–3.45e10` (mean target variance ~`8.24e9`). Evaluating the exact algebraic identity
`MSE = (mu_y-mu_p)^2 + (sd_y-sd_p)^2 + 2(sd_y*sd_p-cov)`
in IEEE float64 therefore accumulates absolute rounding residuals of order `1e-4` even though the identity is exact to floating-point precision.

## Observed values (all 15,120 main records, 13 evaluation participants, 64 ROIs)

- Maximum absolute closure residual: **`1.373291015625e-4`**.
- Maximum relative closure residual (`|bias+scale+corr-mse| / max(mse,1e-12)`): **`2.50190227981212e-15`**.
- Independent verifier and production analysis agree on the absolute residual.

## Rule clarification (verification only)

For R10, numerical decomposition closure is judged by scale-invariant relative precision **`<=1e-10`** (observed `2.5e-15`) together with absolute residual **`<=1e-2`** (observed `1.37e-4`). The original absolute `<=1e-8` wording is retained in the frozen protocol and reported as **not applicable to raw-BOLD-scale targets** without changing any numerical estimates, predictions or analysis. This clarification was made during independent verification before final reporting; no outcome-dependent choices were introduced.

**Frozen original files preserved:** `R10_EXTERNAL_PROTOCOL_V1.md`, `R10_FROZEN_CONFIG.json`, `R10_PROTOCOL_FREEZE_MANIFEST.json`.
