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

## F0 corrected random-CBraMod feature identity — attempt 1

- Finding: independent source review showed that the v1 random-CBraMod readout used pretrained features on the ten overlapping historical scans and random features on eleven newly extracted training scans.
- Root cause: the cache loader matched scan membership before dispatching on the requested encoder family. Valid shapes and checksums did not establish model identity.
- Regression coverage: model-first feature resolution tests reject overlapping, duplicated, missing, wrong-hash, unregistered and unauthorized cache rows. The actual loader was also checked on all 15 training and six development scans.
- Correction: `feature_registry.py` selects by model family first, requires a unique cache candidate and checks its source and file hashes. All corrections use the new correction-v2 namespace; v1 output remains unchanged and invalid for the random row.
- Verification: both official CBraMod encoders were strictly instantiated from the same official source; the pretrained checkpoint SHA-256 is `0792cb...57178`; pretrained and random state fingerprints differ. Historical and newly extracted features match official encoder replay exactly across all 21 scans and 11,907 windows per encoder (zero maximum absolute and relative-L2 error). Feature identity verification read no development BOLD and no locked data.
- Impact: all v1 random-CBraMod validation choices, predictions, metrics and ranking are invalid. Corrected results are independently recomputed and stored in `primary-cohort-corrected-v2.json`. Other P0 model rows reproduce within floating-point tolerance.

## P0 test import path — attempts 1–3

- Failure: test discovery first could not resolve `pilot/extract.py`, then `pilot/icme/extract_frozen.py`, and then resolved a legacy top-level `audit` import to the new package rather than `pilot/stage_c/audit.py`.
- Root cause: the P0 test suite depends on several isolated project paths and import precedence matters because of the legacy module name.
- Correction: the audit runner constructs the complete ordered path, placing `pilot/stage_c` before `pilot`, and includes the official CBraMod checkout and repository root.
- Verification: the final runner passes all 27 P0 tests and four audit-gate tests; its complete static run compiled 337 Python files and checked 83 shell/Slurm files with no syntax failures.
- Impact: failed invocations opened no data and wrote no results.

## Independent scikit-learn grouped ridge replay — attempt 1

- Failure: the first verifier run raised `KeyError: 'mse'` before writing verification output.
- Root cause: the independently computed fold aggregate returns nested scan/participant summaries; the new reference read the metric at the wrong level.
- Regression test: synthetic two-scan/one-participant plus one-scan/second-participant metrics assert participant-macro weighting and exercise the helper used by the independent selection.
- Correction: select from `participant_average.mse` through a named helper. No fit or selection rule changed.
- Verification: independent scikit-learn grouped alpha selection matched α=10; predictions matched to `3.55e-15`, and complete-scan metrics matched to `1.67e-16`.
- Impact: the earlier completed corrected fit and predictions were retained; the failed verifier wrote no result. The final verification was rerun after the repair.

## Public control aggregation — correction

- Finding: a first local corrected JSON draft stored scan names under the new timing and static-connectivity controls.
- Correction: the public writer now emits only scan- and participant-averaged control summaries; the scan-keyed draft was copied to a private `.work/audit` file. The seal generator reads the checkpoint path from the local environment rather than embedding an internal absolute path.
- Regression test: the control aggregation test verifies the expected scan and participant means and confirms the returned schema contains no scan-result map. A final output scan-key check passes.
- Verification: the final corrected JSON contains cohort aggregates only; independent full-scan verification passed. Test and intermediate logs remain private.

## Seal-generator drafts — v5 through v8

- The v5–v8 seal-generator drafts are preserved in the local checkout and were superseded by the published v9 implementation.
- The older drafts contain private workspace file references, fixed scan labels and a local checkpoint path. They are not published. The v9 generator reads the checkpoint location from the local environment.
- No additional model fitting or scan access is attributable to publishing or reviewing these drafts. The final correction-v2 results, tests and aggregate evidence are linked from [the primary-cohort report](../PRIMARY_COHORT_BASELINE_REPORT.md).
