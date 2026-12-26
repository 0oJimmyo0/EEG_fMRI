# P5-B0 — Independent Training-Only Refit Report

Status: **PASS — 768/768 outer configurations and 1,152/1,152 Arm-A inner
partitions independently reconstructed and verified within predeclared
tolerances (0 failures).** Scope is training-only verification on existing
verified 12-participant/15-scan caches; no locked-test or development data,
outcome scoring or P5-B1 execution occurred. Starting commit:
`cd5684a846a9b398dfa64b26b62e82c152bb8228`.

## 1. Independent reference implementation

Stage B (`pilot/transfer/p5/p5b0_stage_b_independent_verify.py`) is a separate
reference implementation that does not import P5-B0 fitting/sampling/common
helpers and does not replay archived metrics as reference predictions. It:

1. independently validates the P0 role/source manifest and feature-identity/
   baseline/seal/Stage-D/CBraMod provenance hashes and decodes only the 15
   training-role scans / 12 discovery participants from existing verified
   caches (role counts/seals rechecked; no development/locked-test payload or
   private test manifest accessed);
2. independently reconstructs the four participant-grouped folds, all 192
   canonical allocations, AG(2,3) BIBD blocks, full-support quantile segments,
   exact frame budgets and all 1,152 matched Arm-A inner partitions;
3. independently verifies training-only reference variances (four universes ×
   ROI mean/variance on support frames 33–533) directly from fit-participant
   target arrays;
4. reconstructs all 384 Arm-A selection curves (3 inner folds × 11 alpha points)
   with a standalone numerically stable SVD inner solver and reconstructs all
   selected normalized alphas; independently reconstructs fixed-complexity
   `rho=0.01` target effective df and 300-step bisection on outer singular
   values;
5. refits all 768 outer configurations (192 allocations × 2 families × 2 arms)
   independently with scikit-learn `StandardScaler` + `Ridge(solver="svd")`;
   compares archived scaler means/scales, coefficients, intercepts, achieved
   effective df, alpha conventions, predeclared target/complexity tolerances and
   predictions on authorized allocated outer training-only feature inputs;
6. verifies readiness/code/protocol/config/freeze/artifact/reference-variance
   hashes, public execution receipt binding, exact configuration map and no
   unexpected/missing fit artifact files.

Final private report:
`.work/runs/p5b0-confirmatory/run_04/independent_refit_private.json`, SHA-256
`450cc92a6fd506a3888bcdb5c5ff317b9dc95526482d85dd1bbbfcd4a74acbf7`
(contains private per-task records; public aggregate summary only appears
here).

## 2. Counts and tolerances

Verified counts: training participants 12; training scans 15; universes 4;
draws 12; canonical allocations reconstructed 192; dataset-family tasks 384;
outer configurations refitted 768; Arm-A inner partitions reconstructed 1,152;
Arm-A selection curves reconstructed 384; inner-fold partition mismatches 0;
selected-alpha exact matches all 384; failure count 0.

| Quantity | Predeclared tolerance | Observed maximum difference | Result |
|---|---:|---:|---|
| Scaler mean/scale max abs | `1e-10` | `0.0` | PASS |
| Coefficient max abs | `1e-6` | `1.1189e-16` | PASS |
| Intercept max abs | `1e-8` | `8.9338e-17` | PASS |
| Prediction max abs | `1e-5` | `9.7700e-15` | PASS |
| Prediction max rel | `1e-5` | `8.3822e-15` | PASS |
| Selection curve max abs | `1e-6` | `0.0` | PASS |
| Selected normalized alpha | exact | 384/384 exact | PASS |
| Effective df max abs | `1e-8` | `1.4211e-14` | PASS |
| Complexity target rel | `1e-6` | `0.0` | PASS |
| Alpha-normalized max rel | `1e-7` | `1.1635e-15` | PASS |
| Reference variance max abs / rel | `1e-10` / `1e-10` | `0.0` / `0.0` | PASS |
| Artifact SHA-256 hashes | exact | exact | PASS |

The final private report binds config SHA-256 `21cb2b42…f1063d`, readiness
receipt SHA-256 `67a8819347d710eb31ff5e635f742301e5abff05d960b6b13f87a7481b03c57d`,
fit manifest SHA-256 `ec83c7dca039f23ce0a3fae14d330f1a45274574b013e347d1016809ec667e6d`,
public training execution receipt SHA-256
`8ffde69661f037847a7682d70a887d0eced4909e77bcf86e6847500cdda0b9b0`
and private execution receipt SHA-256
`67d1b3686438aa0cb2c63f9181f2150bd974e12fff1d6e2f088be9c42abf7bb2`.
The public Stage A receipt retains its original
`independent_refit_status=REQUIRES_SEPARATE_STAGE_B` field; Stage B's PASS is
recorded separately here/private report to preserve the execution-receipt hash
chain.

## 3. Preserved failed independent attempt and repair

An earlier independent attempt (`run_03`) failed 53 precision checks across 32
B720 `band_power` tasks: 12 selection-curve and 41 inner-fold curve tolerance
violations, max selection-curve difference `1.2731e-5` versus predeclared
`1e-6`. Outer refit differences in that attempt were still ~1e-14–1e-16,
and selected alphas/inner partitions matched exactly. Root-cause diagnosis
identified the independent inner solver's covariance-eigendecomposition normal
equations (`X^T X`) losing precision when applied to the nearly rank-deficient
low-rank band-power design at inner alpha `1e-7*480`. The rejected
implementation differed from a stable synthetic reference by `6.013e-4` on a
low-rank fixture, while SVD-based solving avoids squaring the condition number.

The independent inner solver was repaired to a standalone stable SVD solver;
**no predeclared tolerance, protocol, SAP, allocation, selection rule or fit
was changed**, and a synthetic regression test was added to `test_p5b0.py`.
The failed report is preserved at
`.work/runs/p5b0-confirmatory/run_03/independent_refit_private.json` (verdict
FAIL, 53 failures). After fresh readiness verification and fresh Stage A/B
`run_04`, all 384 tasks/768 outer refits/1,152 inner partitions pass with 0
failures and `selection_curve_max_abs=0.0`.

## 4. Interpretation and limitations

PASS establishes computational, provenance and training-only reproducibility
of the frozen P5-B0 fitted artifacts and independent reference predictions at
the predeclared numerical tolerances. It does **not** establish any locked-test
scientific outcome or confirmatory result; P5-B1 remains unexecuted and
unauthorized. No participant identifiers, coefficients, predictions, targets,
cache manifests or private per-task records are included in this public report.
