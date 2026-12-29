# P6-D-A — Independent Replay Report

Status: **PASS — decision `INDEPENDENT_REPLAY_PASS`**. Independent complete replay of all 4,320 scan-specific transductive models + 192 UBM alternative-scaler outer models (4,512 total) and independent recomputation of Task-2 scoring/analysis and Task-1 diagnostics. Created `2026-12-21T06:08:56Z`. Config SHA-256 `ffae21913da637da48822d0f45faf3dc9c1819b22f17b94f7e6f492c9247706b`; freeze SHA-256 `c6773f6c89345dce568c6c4963aa4e7023e28ff31ec45abf06c7260a4d482a63`.

- **Task-2 independent refits:** 4,320/4,320 transductive records re-fit with own loaders/fitter (max scaler mean `0.000e+00`, scaler scale `0.000e+00`, singular values `3.638e-12`, coefficients `2.043e-16`, intercept `3.553e-15`, prediction abs `1.490e-08` / rel `6.414e-07`); 192/192 UBM alternative records re-fit after independent deduplicated-union scaler provenance checks (input scaler center `0.000e+00` / scale `0.000e+00`, coef `0.000e+00`, pred abs `0.000e+00`); all within frozen tolerances.

- **Task-2 independent scoring/analysis:** 28 condition groups / 2 independent scoring paths reproduced production arrays (metric max abs `0.000e+00` / rel `0.000e+00` across 52,416 metric elements; diagnostic max abs `0.000e+00` across 20,160); independent intervention analysis compared 13,262 numeric fields (max abs `3.331e-16` / rel `3.386e-16`); common-reference denominator hashes matched P6-B1 for all four universes.

- **Task-1 independent diagnostics recomputation:** 4512 fit-geometry records, 23232 alpha/df records, 304 standardization-sensitivity fits, primary/random decomposition + universe/draw checks, prediction-target covariance (5,760 scan-prediction contributions), and temporal autocorrelation/ESS (11,520 scan series) independently recomputed and compared (307,477 numeric checks; max abs `1.337e+14` / rel `1.826e-02`).

- **Failures:** 0. Runtime wall `1415.302` s with 4 workers (allocated CPU `1.572558` core-h, GPU 0). Scientific interpretation/reporting may proceed only after this PASS; no methodology changes. STOP after P6-D; P7 NOT AUTHORIZED.
