# P6-D-A — Representative Real-Data Smoke Qualification Report

Status: **PASS — decision `SMOKE_QUALIFICATION_PASS`** (18 checks / 0 failures). Created `2026-12-21T03:37:22Z`. Config SHA-256 `ffae21913da637da48822d0f45faf3dc9c1819b22f17b94f7e6f492c9247706b`; pre-access freeze SHA-256 `c6773f6c89345dce568c6c4963aa4e7023e28ff31ec45abf06c7260a4d482a63`.

- **Transductive CPU smoke:** 4 predeclared representative allocations (covering all four outer universes and both budgets/N) × 6 primary representations × held scans = **90 scan-specific outer models**; independent `StandardScaler` + `Ridge(solver="svd", fit_intercept=True)` parity maximum differences: scaler mean `0.000e+00`, scaler scale `0.000e+00`, coef `0.000e+00`, intercept `0.000e+00`, prediction abs `1.109e-07` / rel `5.957e-08`. All 90 counterfactual held-target permutation checks left predictions identical while changing evaluation metrics for the permuted target; the production fit function takes no held evaluation-target argument.

- **UBM GPU smoke:** official full-record RobustScaler baseline features on predeclared training-role scan matched verified P6-B1 cached `M1_ordered` features within tolerance (max abs `0.0`, max rel `0.0`). Predeclared allocation `u1-d00-B1440-N3` deduplicated union scaler independently reproduced: 3 source scans, 1440 allocated frames, 4608000 raw half-window samples → **613140 unique physical samples** (3994860 overlap duplicates removed); independent mask union, sample digest, and official sklearn `RobustScaler` center/scale matched exactly within 1e-12; no held scan entered scaler source samples.

- **Independent extraction parity:** production `encode_frames` matched an independent direct two-half window + official encoder forward/pooling path on 8 allocated-training and 8 outer-held frames within frozen tolerance; same-batch repeat determinism passed; UBM encoder state fingerprint unchanged; extraction was target-free.

- **Gate outcome:** smoke qualification PASS before scaling; no calibration-frame substitute or methodology change; P6-D-A Task-2 production scaling may proceed within amended caps. STOP after P6-D; P7 remains NOT AUTHORIZED.
