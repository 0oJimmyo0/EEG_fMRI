# P5-B0-R — Evaluation Implementation Audit

Status: **completed before repair verification (2026-12-18)**. Scope: read-only
inspection of committed P5-B0 evaluation code at
`af16587e8f70dc742478d01e3abf821f17e0bfba` (`pilot/transfer/p5/`), approved
P5-A protocol/SAP, P5-B0 frozen protocol/evaluation requirements, and synthetic
tests. No locked-test or development source object, feature, target,
prediction, outcome or private test manifest was opened; no scientific outcome
was scored. Starting point: P5-B0 provisionally accepted.

## 1. Reviewer findings — independent verification against actual code

| Reviewer finding | Verdict | Direct code evidence at `af16587…` |
|---|---|---|
| 1. Stage C decodes target arrays and writes a target archive before Stage D prediction freeze | **Confirmed** | `p5b0_stage_c_test_qualification.py::validate_records` read `rec["target"]`, validated `(frame_count,64)` and returned it in `scan_rows`; `run_stage_c` built `target_arrays` and wrote `qualified_test_targets_private.npz` together with the feature archive before Stage D ran. Stage D's manifest therefore could not certify that targets did not exist before prediction freeze; the old `target_read_after_prediction_freeze=True` result flag was a statement about Stage E loading time, not an enforced Stage C/Stage D isolation property. |
| 2. Stage C depends on externally supplied `data_loader`; production NeuroBOLT extraction incomplete | **Confirmed** | `run_stage_c(..., data_loader=None, ...)` required a caller-supplied `data_loader`; with `None` it raised `PermissionError("no locked-test data loader available in P5-B0; ...")`. No production source-object decoder, pinned official CBraMod loader, resampling/filter/centering implementation, or release metadata/source checksum path existed in P5-B0 evaluation code. |
| 3. Stage D defaults to `run_01` while accepted artifacts are `run_04` | **Confirmed** | `p5b0_stage_d_prediction.py::run_stage_d` set `fit_manifest_path = allowed_root / "run_01" / "fit_manifest_private.json"` when omitted. The provisionally accepted, independently verified artifacts are `run_04` (`fit_manifest_private.json` SHA-256 `ec83c7dca039f23ce0a3fae14d330f1a45274574b013e347d1016809ec667e6d`). Old Stage D also accepted a fit entry with missing `artifact_sha256` (`if meta.get("artifact_sha256") is not None`) instead of requiring it. |
| 4. Guard checks declaration agreement/PASS flags without sufficiently establishing underlying receipt provenance | **Confirmed** | `p5b0_guard.py::require_future_authorization` verified schemas/flags and equality of declared `training_execution_receipt_sha256`, `frozen_fit_manifest_sha256`, `allowlist_sha256` fields between authorization/readiness, but never opened or verified the accepted training execution receipt, private execution receipt, original readiness receipt, fit manifest, independent refit report, reference variances, allocations, fit artifacts, or immutable split. A synthetic fixture could pass `"b"*64` declarations plus `independent_verification_verdict="PASS"` without checking an underlying artifact. |

No reviewer finding was disputed; all four were confirmed with the evidence
above. The original P5-B0 evaluation configuration (`P5B0_EVALUATION_CONFIG.json`,
SHA-256 `400edf6f6e5d9775a34bebf787560433b1837a35ddd241ed533ee45539d08ee3`) is
preserved unchanged as historical/public record; the repair is frozen in a
new superseding `P5B0R_EVALUATION_CONFIG.json` (SHA-256
`055adc75dabf7f5ece58106a8c030530feaaaaa46f217e12b65c9985fa4c7698`).

## 2. Additional evaluation-implementation defects identified

The audit also found these defects in the old evaluation path, all repaired
without changing P5-A methodology, SAP, training artifacts or accepted
training hashes:

1. **Missing accepted-reference-variance path in real run_04 manifest:** old
   Stage E looked up `fit_manifest["reference_variances_file"]`, but the real
   `run_04/fit_manifest_private.json` has only
   `reference_variances_sha256` (no file field). Production Stage E would have
   failed to locate reference variances even with valid authorization. Repair
   resolves the accepted relative path from the new evaluation config and
   verifies its content hash.
2. **Missing SAP secondary metrics and decision descriptives:** old Stage E
   reported only condition common-reference NMSE means, interactions,
   absolute N3-minus-N9 benefits, exact sign-flip, bootstrap and
   classification. Missing from implementation were raw MSE, budget-local
   NMSE, Pearson r, prediction variance, bias, evaluation/training R²,
   representation ranking at N=3/N=9, ranking-reversal counts, achieved
   alpha/effective-df summaries, per-universe and per-draw descriptive values,
   participant mean/median/SD/range/leave-one-participant-out range and the
   non-confirmatory paired-t 95% CI (df=4). Repair implements all explicitly
   without altering the primary endpoint, criteria or classification.
3. **No explicit one-shot scoring state:** old Stage E only required a fresh
   output directory. A second scientific scoring run in a different directory
   was not blocked. Repair adds exclusive private one-shot state creation
   before first target exposure; failures after exposure also remain consumed
   and blocked, while independent read-only verification remains separate.
4. **Hardcoded target-isolation/order claims:** old Stage E result asserted
   `target_read_after_prediction_freeze=True` and manifest status strings
   without an execution trace or freeze token. Repair uses a
   prediction-freeze token issued only after complete manifest/file/hash/
   coverage verification and records an ordered execution trace; target
   checksum verification is separately distinguished from target-value
   decoding and both are derived from actual trace events.
5. **Memory-unbounded prediction loading in Stage E:** old Stage E loaded all
   768 prediction archives into memory before scoring (about 1.5 GiB of float64
   arrays for production-shaped support). Repair verifies all files/hashes/
   coverage first one file at a time, then scores streaming one artifact at a
   time while re-verifying each file hash.
6. **Weak private path/config containment:** old guard allowed arbitrary
   explicit eval configs; repair allows only the frozen public production config
   for non-fixture execution, requires synthetic fixture configs to live under
   a temporary non-production private root, rejects symlink/traversal paths, and
   verifies every accepted/provenance/fit artifact path by core hash.
7. **Reference-to-SAP scoring details audited:** scan-to-participant
   averaging, equal participant weighting (not scan-count weighted),
   ROI-macro common-reference NMSE, universe/draw grid completeness, exact
   32-pattern sign-flip rational comparison, participant-cluster bootstrap
   multiplicities and frozen classification rules were checked against
   `P5A_STATISTICAL_ANALYSIS_PLAN.md`. Existing primary formulas were retained
   unchanged; repair adds independent-reference test coverage and all missing
   secondary/descriptive outputs listed above. Controls (B=720 and Arm
   C-fixed `rho=0.01`) remain separately reported and cannot rescue the
   primary classification.

## 3. Audit conclusion

All reviewer findings are valid and are addressed by the repair ledger and
tests documented in `P5B0R_REPAIR_LEDGER.md`,
`P5B0R_PRODUCTION_SOURCE_MAP.md`, `P5B0R_ISOLATION_VERIFICATION.md`,
`P5B0R_REGRESSION_REPORT.md` and `P5B0R_READINESS_DECISION.md`. No material
training implementation defect was found; accepted `run_04` artifacts remain
byte-identical and were not regenerated. No real locked-test or development
data was accessed.
