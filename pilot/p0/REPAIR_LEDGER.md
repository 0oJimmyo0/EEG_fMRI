# P0 verification and repair ledger

Failures below preceded final development scoring; no choice was made from development outcomes. Private error excerpts, summaries and the failed Slurm log are retained under `.work/runs/primary-cohort-p0/`.

## QA launcher environment — attempt 1

- Failure: metadata-manifest preparation stopped with `KeyError: 'NEUROBOLT_DATA'`.
- Cause: local-shell preparation sourced private assignments but did not export the data-root variable into the Python process. No EEG/BOLD arrays were opened and no manifest was written by the failed attempt.
- Correction: exported `NEUROBOLT_DATA` at the launch boundary; kept the program fail-closed when the variable is absent.
- Verification: the metadata-only preparation completed, checksum-sealed all 21 permitted scans, and created the private manifest before signal decoding. P0 tests passed.
- Impact: none; no scans, features or results were produced by the failed attempt.

## Synthetic participant-guard fixture — attempt 1

- Failure: the fixture did not match the authorized 15/6/8 scan counts. A second scan was assigned to a development participant twice, then a negative assertion mistakenly labeled a valid development scan as wrong-role.
- Cause: test-fixture membership error, not the role guard.
- Correction: corrected the synthetic role counts and changed the wrong-role case to request a training scan under the development role. Added the locked eight-scan count check.
- Verification: all three participant/fold guard tests pass; no signal-reading function is invoked by these tests.
- Impact: none; metadata-only test failure.

## Independent metric edge correlation — attempt 1

- Failure: the first synthetic complete-scan metric test raised `TypeError` converting the one-element FC-correlation array to a scalar; NumPy also warned on undefined correlations for a deliberately constant ROI.
- Cause: the independent scorer did not explicitly define its constant-ROI/FC-edge behavior and returned a vector-valued scalar.
- Regression test: the synthetic metric suite includes exact prediction, one constant target ROI, and participant-weighted scan aggregation.
- Correction: calculate full-scan correlation matrices from centered cross-products, set undefined constant-series correlations to zero, and compute the edge correlation as an explicit scalar. Record constant target and prediction ROI counts.
- Verification: all three synthetic metric tests pass. The subsequent five-model historical replay matches registered participant-macro Pearson values within `3.1e-5`; this confirmed the correction does not perturb nonconstant historical results beyond published rounding.
- Impact: no new model fit occurred before this fix. Historical replay was run after the tests passed.

## CBraMod feature extraction API — attempt 1

- Failure: the first A6000 job stopped before saving any feature arrays, with `ValueError: Unexpected channel/time/embedding axes` on the CBraMod representation output. Slurm accounting shows 9 seconds and one A6000, approximately 0.0025 GPU-hours.
- Cause: the P0 extractor passed the CBraMod `Regressor` wrapper to the shared token encoder. That wrapper's `forward` returns a 64-ROI head prediction; the encoder's pooling path requires raw `(batch, 26, 16, 200)` tokens. The previously verified extraction path uses the official raw `CBraMod` backbone.
- Regression test: `test_feature_encoder.py` rejects the regressor wrapper and accepts a raw token encoder.
- Correction: load the official CBraMod backbone directly, strictly load the published checkpoint, replace only its output projection with identity as in the prior verified extractor, and use the same seeded raw initialization for the random encoder. Retry output is isolated in a new private directory; the failed run directory is preserved.
- Verification: all 11 P0 unit tests pass in the pinned NeuroBOLT environment. No model fitting or development-based choice occurred.
- Impact: no usable cache or results were produced by attempt 1. Count its measured GPU time against the 0.5 GPU-hour cap.

## Training-mean baseline dispatch — attempt 1

- Failure: the first CPU grouped-readout attempt raised `KeyError` while retrieving training features for the training-mean baseline.
- Cause: shared fold code concatenated EEG features before entering the baseline's feature-free branch. The failure occurred in fold 1 before any development targets were read or score artifacts were written.
- Regression test: the synthetic readout suite now calls the training-mean fold with an empty feature mapping and verifies the exact training target mean.
- Correction: compute calibration targets and their mean first; only ridge models access features.
- Verification: all 14 P0 unit tests pass in the pinned environment.
- Impact: no scores from the failed CPU attempt are retained. No GPU time was used.

## Final prediction registry — attempt 1

- Failure: grouped CV completed all four folds, then final development prediction generation raised `KeyError` for the first ridge model because the prediction dictionary had been initialized only for the training-mean baseline.
- Cause: final refit assumed prediction slots already existed for each registered feature model.
- Regression test: `test_readout.py` checks that the prediction registry contains every declared model; the training-mean dispatch test remains in the suite.
- Correction: initialize an explicit empty prediction slot for each of the four ridge models before the refit loop.
- Verification: all P0 tests are rerun before the next fit; no development targets had yet been loaded and no result artifact was committed.
- Impact: all 16 fold readout fits completed on CPU, but this attempt produced no scored results and used no GPU time.

## Remaining P0 failures

No unresolved failures. Do not interpret a later model's low score as an implementation defect without a reproducible correctness check.
