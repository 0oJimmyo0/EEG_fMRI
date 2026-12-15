# S1 repair ledger

All failed outputs and logs remain under `.work`. No development or locked-test arrays were read. The final run used a fresh covariance cache and evaluation namespace after the affected run inputs changed. Earlier outputs are not used in the reported result.

| Attempt | Failure and root cause | Minimal correction and regression evidence | Preserved/invalidation record |
|---|---|---|---|
| 1 | `extract_frozen.py` imported flat `audit`; `pilot/audit` shadowed the intended Stage C `audit.py`. Failure occurred before signal arrays were loaded. | Added an explicit Stage C/Stage D/ICME/pilot import order and an origin guard. Added `test_production_pipeline_resolves_stage_c_audit_module`; then reran the full S1 tests. | Empty smoke directory and Slurm log preserved; no signal arrays or features read in this failed attempt. |
| 2 | Full extraction refused to proceed because the smoke validator requested `config_sha256`; the manifest field is `configuration_sha256`. | Corrected the manifest key and added `test_smoke_manifest_requires_the_sealed_configuration_field`. | One-scan smoke from this attempt is preserved; full extraction did not start. |
| 3 | Smoke validation still expected `feature_shape`; the production manifest field is `feature_shape_per_scan`. | Corrected the field and fixture to match the actual manifest schema; reran the complete suite before proceeding. | One-scan smoke is preserved; the next full extraction and nested CV completed, but its result was invalidated when independent verification failed. |
| 4 | Independent verification required exact equality of metric keys, but it omitted edge-connectivity and constant-ROI fields returned by the project `complete_scan` metric. | Added independent NumPy correlation/connectivity calculations and `test_independent_metrics_match_the_complete_project_metric_contract`. It passes against the entire project metric record. | The extracted features and OOF predictions are preserved but excluded from the final report because independent verification failed. Slurm accounting for this attempt is 454 seconds; the sealed configuration's history records 451 seconds, a three-second transcription discrepancy. |
| 5 | A corrected run stopped before model fitting because the runner correctly refused to overwrite the preserved `evaluation-v1` artifacts; the evaluation destination was hardcoded. | Added a config-declared, fail-closed evaluation namespace and `test_evaluation_namespace_stays_under_versioned_private_root`. | Attempt outputs and the earlier `evaluation-v1` result remain preserved. This run's 15-scan extraction did not produce a new accepted evaluation. |
| Final | Fresh `repair5` covariance namespace and `evaluation-v2`; all stages completed. | 28 S1 synthetic/regression tests passed; independent verification passed 40 aggregate metric checks and 90 scikit-learn prediction checks. Four separate report-export/privacy tests also passed. | Only this final run is represented in `S1_RESULTS_SUMMARY.json`; OOF predictions and per-scan data remain private. |

## Compute accounting

Authoritative Slurm `sacct` elapsed values for the five failed attempts and final run are 113, 109, 165, 454, 224, and 514 seconds, respectively: **1,579 seconds total (26 minutes 19 seconds)** with eight CPUs allocated per job. This remained below the approved four-hour total. The final job used zero GPU-hours. All S1 private outputs and preserved attempts occupy 254,763,851 bytes, below the 2-GiB output limit.

## Scientific invalidation

The attempts whose smoke schemas, independent metric verifier, or artifact destination failed are not used to report model performance. The final run was repeated with the corrected verifier and a new sealed configuration/output namespace; no model, feature, target, split, regularization grid, selection rule, or scientific threshold was changed. The public report uses only the final independently verified OOF predictions.

### Post-run publication audit

A final cross-artifact check found that the report text cited a stale configuration digest (`f56512…72339`). The immutable config sidecar, S1 audit receipt, execution receipt, covariance provenance, and result summary all identify the executed config as `2889ac7f078c19a583ebbd1db733f27d013f1d1e8fcb00682df2966e39e3cc4c`. The report was corrected to that value; no config, prediction, metric, or experiment artifact changed. Verification includes direct SHA-256 recomputation and agreement across all five provenance records.

A publication-bundle scan initially matched synthetic scan-key strings embedded in `test_s1_public_summary.py`, where they are negative test fixtures for the identifier rejection function. This did not indicate participant data exposure. The privacy scan was scoped to report, configuration/result/provenance JSON, and test logs; the source test remains included and hashed in the public bundle.
