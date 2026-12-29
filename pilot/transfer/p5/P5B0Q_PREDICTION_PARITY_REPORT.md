# P5-B0-Q — Frozen-Configuration Prediction Parity Report (All 768 Accepted run_04 Configurations)

Status: **PASS — exact numerical prediction parity across all 768 accepted
frozen configurations, both families, both budgets and both arms; zero
tolerance failures.** Scope is numerical parity only: no targets were opened or
scored, no accuracy/NMSE-interaction/outcome/scientific comparison was
computed, no frozen model was refit or modified, and no scientific claim is
made. Machine-readable aggregate receipt:
[P5B0Q_VERIFICATION_RECEIPT.json](P5B0Q_VERIFICATION_RECEIPT.json).

## 1. Scope, inputs and accepted-artifact preservation

- Accepted training provenance chain resolved read-only from
  `P5B0Q_EVALUATION_CONFIG.json` / accepted `run_04` hashes:
  - public training execution receipt SHA-256
    `8ffde69661f037847a7682d70a887d0eced4909e77bcf86e6847500cdda0b9b0`
  - private execution receipt SHA-256
    `67d1b3686438aa0cb2c63f9181f2150bd974e12fff1d6e2f088be9c42abf7bb2`
  - fit manifest SHA-256
    `ec83c7dca039f23ce0a3fae14d330f1a45274574b013e347d1016809ec667e6d`
  - independent Stage B PASS report SHA-256
    `450cc92a6fd506a3888bcdb5c5ff317b9dc95526482d85dd1bbbfcd4a74acbf7`
  - reference variances SHA-256
    `41c7d4b3709061f55ade131a86a574b61710fdb034988ac03bd57961ab772991`
  - allocations SHA-256
    `abde39d6f78d2b73fbb3a46c952b8246de13709d5c98bb555caf0a7fbdfaaa89`
  - original readiness receipt SHA-256
    `67a8819347d710eb31ff5e635f742301e5abff05d960b6b13f87a7481b03c57d`
- All **768/768** fit artifact file SHA-256 hashes and byte sizes were
  verified against the accepted fit manifest (total artifact bytes
  `272,956,416`); accepted artifacts were not modified/refit and remain
  byte-identical. Persistent real `run_04` training artifacts and failed/
  superseded attempts remain preserved untouched.
- Selected inputs are the same 3 metadata-frozen training scans (3 distinct
  participants; anonymized index hashes `6de89c2d0ec6`, `f19c6e30496a`,
  `90452816af9b`): historical accepted features were verified against sealed
  P0/Stage-D manifests, and fresh features were verified against the fresh
  feature archive SHA-256
  `43d6bc9a49dd173a4f4f6344109a03313e979f5b65d38ec953fa41f74e946140`
  (P5-B0-Q feature parity PASS, exact zero differences).
- All prediction parity was computed only from accepted frozen artifact arrays
  (`feature_mean`, `feature_scale`, `coef`, `intercept`) and feature inputs
  using the identical Stage D float64 formula:
  `pred = ((x - feature_mean) / feature_scale) @ coef + intercept`.
  No target arrays or target-derived quantities were loaded or computed; flags
  `target_access=false`, `scientific_scoring=false`,
  `accuracy_or_nmse_computed=false`, `refit_performed=false`.

## 2. Coverage

| Dimension | Count |
|---|---:|
| Accepted frozen configurations verified | **768** |
| Families | band_power **384**, pretrained_cbramod **384** |
| Budgets | B=720 **384**, B=1440 **384** |
| Arms | A_selected_alpha **384**, C_fixed_complexity **384** |
| Selected training scans per configuration | 3 |
| Frame sets compared | all 567 frames per scan; support 501 frames (33–533 inclusive) per scan |
| Tolerance failure records | **0** |

## 3. Frozen tolerances and observed parity

Tolerances were predeclared in `P5B0Q_CONFIG.json` /
`P5B0Q_PRE_EXECUTION_FREEZE.md` from accepted P5-B0 predeclared
`prediction_max_abs=1e-5` / `prediction_max_rel=1e-5` before feature comparison
or fresh prediction computation; none were loosened based on observations.
Pass criteria: per-artifact/scan max absolute prediction difference
`≤ 1e-5`; max relative elementwise difference
`max(|fresh_pred - historical_pred| / max(1, |historical_pred|)) ≤ 1e-5`;
relative RMSE `||fresh - historical||_2 / max(||historical||_2,1e-12) ≤ 1e-5`;
failure count `0`.

| Frame set | Max abs diff | Max RMSE | Max relative RMSE | Max relative elementwise | Tolerance failures | Pass |
|---|---:|---:|---:|---:|---:|---|
| All 567 frames (3 scans ×768 configs) | 0.0 | 0.0 | 0.0 | 0.0 | 0 / 768 | PASS |
| Support 501 frames (3 scans ×768 configs) | 0.0 | 0.0 | 0.0 | 0.0 | 0 / 768 | PASS |

Every one of the 768 artifacts passed all criteria with exact zero differences
for both frame sets; detailed per-artifact private metrics are stored owner-only
under `.work/runs/p5b0-confirmatory/p5b0q/prediction_parity_receipt_private.json`
(public reports contain only aggregate numbers/hashes).

## 4. Conclusion

Frozen `run_04` predictions are numerically invariant between accepted
historical features and P5-B0-Q fresh features under the verified historical
CUDA-autocast feature pipeline. P5-B0-Q prediction parity is **PASS** with zero
failures, and no accuracy, NMSE interaction, target or scientific-outcome
comparison was performed.
