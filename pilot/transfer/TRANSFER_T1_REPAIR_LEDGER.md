# T1-P repair ledger

Only synthetic tests and source inspections were performed. The entries below preserve both resolved software defects and test-harness mistakes; they do not represent experimental result corrections.

| ID | Observed failure | Root cause | Minimal correction | Regression evidence | Affected real results |
|---|---|---|---|---|---|
| R1 | Himalaya banded candidate wrapper raised while unpacking solver output | At `fit_intercept=True`, pinned official `solve_banded_ridge_random_search` returns four values `(deltas, weights, scores, intercept)`, not three | Consume the four-value return and retain the third value as validation scores | `test_solver_intercept_return_contract_is_consumed`; full suite rerun | None; no real-data run existed |
| R2 | Initial runner integration raised `NameError` for a missing imported dependency | The synthetic integration path used a symbol not imported by the runner | Add the explicit import and keep the grouped selection source unchanged | Full synthetic runner integration exercises F1–F8 and all four Q conditions | None |
| R3 | Three synthetic assertions failed on output shapes/DID arithmetic | Expected values in tests did not match multi-output sklearn shape and written DID formula | Correct test expectations only; no model code or protocol altered | Full suite reruns | None |
| R4 | Identity parity test raised on dict equality | Test compared a NumPy vector by scalar dictionary equality | Compare scalar entries directly and per-ROI MSE with `assert_allclose(atol=0, rtol=0)` | Full suite rerun | None |
| R5 | Review of metric contract showed native-fit-then-filter pathway normalized `Q(prediction)` error by native-Y variance | The pathway compared against QY but reused native-target scaling, violating within-Q normalization | Transform outer-training targets by the same Q, estimate Q-specific mean/variance, and score the filtered prediction on common support | `test_native_then_filter_normalizes_against_transformed_training_targets`; `test_identity_prediction_path_is_exactly_native_scoring`; full suite | No real run; prior synthetic integration metrics superseded and are not scientific results |

The runtime also emitted an ACCRE Lmod startup warning (`StdEnvACCRE/2023.lua` referenced unavailable `check_vm`). Commands nevertheless launched the specified Python executable and completed. No system/shared environment was edited; cluster support should resolve/disposition this warning before real execution.
