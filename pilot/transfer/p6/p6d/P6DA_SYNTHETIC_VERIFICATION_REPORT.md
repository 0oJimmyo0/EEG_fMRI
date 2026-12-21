# P6-D-A — Synthetic Contract Verification Report

Status: **PASS** (27 checks / 0 failures). Created `2026-12-21T02:19:49Z`. Config SHA-256 `ffae21913da637da48822d0f45faf3dc9c1819b22f17b94f7e6f492c9247706b`. No real participant EEG/target data was accessed.

- **Decomposition/scoring fixtures:** independent formulas matched production `B²/A²/U` and `B²/S²/R` closure; constant-prediction degenerate fixture and zero-variance target fail-closed test passed.

- **Autocorrelation/ESS fixtures:** exact agreement across K=5/10/20 for centered autocorrelation, Bartlett/Newey-West taper, raw/clamped tau, ESS, ROI quantiles, constant-series null and initial-positive-sequence secondary estimator.

- **Geometry fixtures:** rank-deficient/zero-variance scan spectrum, participation ratio, entropy effective rank, canonical subspace identity/orthogonality and undefined rank-deficient k cases passed.

- **Transductive fixture:** independent sklearn StandardScaler + Ridge(svd, fit_intercept=True) parity passed with zero-variance feature scale 1 and counterfactual held-target permutation leaving predictions/coefficients unchanged while changing only evaluation metric.

- **UBM synthetic normalization/union fixtures:** deduplicated sample union, overlap duplicate removal, gap exclusion, unallocated/held-sample sentinel invariance, RobustScaler median/IQR parity, two 8-s half window slicing and ±20 clipping all passed.

- **Official UBM Processor synthetic parity:** executed=True; filtered/resampled base shape `[19, 24000]` at `200.0` Hz; official full-record RobustScaler+clamp windows vs manual filtered-base+RobustScaler+clip max abs `2.384185791015625e-07` / max rel `6.866422336315736e-05` within `1e-4/1e-3`; direct montage positions max abs diff `7.450580596923828e-09`.

- **Gate:** synthetic contract verification must PASS before P6-D-A pre-access freeze and real-data access; no methodology/role/leakage changes. STOP after P6-D; P7 not authorized.
