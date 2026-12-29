# P5-B0-R — Prediction-Before-Target Isolation Verification

Status: **isolation repaired and verified on synthetic fixtures; P5-B1 not
authorized; no locked-test/development payload accessed.** Production path is
enforced in code and tested adversarially, not merely asserted in strings.

## 1. Enforced execution order

### Stage C — EEG-only qualification/feature packaging

- Guard (`p5b0_guard.require_future_authorization("C")`) verifies the future
  v2 authorization/readiness/allowlist/immutable-split derivation and the
  actual accepted training provenance chain before any source access.
- `p5b1_production_loader.extract_eeg_records` verifies release metadata bytes
  against the bound readiness/authorization SHA-256, verifies release revision,
  and verifies authorized EEG `.set`/`.fdt` source-object SHA-256 before
  decoding. It resolves only EEG paths (`include_target=False`); target source
  paths are never opened. It runs the verified preprocessing/features path and
  returns EEG records with no target arrays.
- `validate_records` explicitly rejects any record carrying
  `target`/`bold`/`outcome` fields and generates only
  `qualified_test_eeg_features_private.npz` plus
  `qualification_receipt_private.json`.
- Qualification receipt records `target_source_opened=false`,
  `target_values_decoded=false`, `target_archive_present=false` and
  `target_members=[]`. Failure receipt records the same target-false flags and
  `no_silent_rerun_or_replacement=true`, with no target archive.
- Tests: `test_02` runs Stage C after physically removing target source files
  and checks success, exact output file set, no target keys and no target
  archive; `test_10`/`test_15` check failure path and production-format path;
  `test_05` checks direct target decode without freeze token fails.

### Stage D — target-free frozen prediction generation

- Guard resolves the accepted `run_04` fit manifest/fit artifacts through
  explicit accepted hashes/config; no `run_01` default or caller-selected path
  outside the accepted manifest is accepted.
- Stage D validates the Stage C EEG-only qualification receipt (schema/status/
  config/allowlist/code-freeze/source-metadata bindings and target-false
  certification), resolves the feature archive relative to that receipt under
  private root, verifies its SHA-256/size, and enforces an exact EEG-only key
  schema. Any target/bold/outcome key or unknown key is rejected before values
  are consumed.
- Every fit artifact `artifact_sha256`/`artifact_bytes` is mandatory and
  re-verified; exact 768-entry manifest coverage and metadata identity are
  checked. Stage D generates all prediction files, re-verifies every prediction
  file SHA-256/size, then writes the frozen manifest with
  `target_source_opened=false`, `target_values_decoded=false`,
  `target_archive_created=false`, `target_source_checksum_verified=false`.
- Tests: `test_06` proves target-bearing feature archive rejection;
  `test_07` proves altered/missing fit artifact hash failure; `test_12` proves
  incomplete manifest/prediction coverage failure before target access.

### Stage E — verify complete freeze, then target source decode/QA and one-shot scoring

1. Guard verifies provenance chain, current superseding evaluation code freeze,
   authorization/readiness/allowlist and Stage E `prediction_manifest_sha256`
   binding.
2. `_verify_complete_prediction_freeze` verifies actual prediction manifest
   SHA-256 equals both authorization and readiness declarations, validates
   manifest schema/status/immutable accepted-training bindings, target-false
   Stage D flags, prediction counts/dtype, exact entries equality with fit
   manifest metadata, exact prediction-directory file coverage, and loops all
   768 prediction files checking mandatory SHA-256, byte size, exact scan/array
   key coverage, `float64` dtype, shape and finiteness. It verifies Stage C
   qualification receipt/feature archive hashes before target access.
3. Reference variances and budget-local training-only reference (or synthetic
   frozen fixture archive) are loaded/validated before target access.
4. One-shot state is checked and exclusively created; output directory is fresh
   and contained under private root; only then is a `PredictionFreezeToken`
   issued with exact config/allowlist/prediction-manifest/scan bindings.
5. `load_and_decode_targets` first verifies the token (direct call without an
   issued token raises `PermissionError`), verifies release metadata hash, and
   for each scan traces `target_source_read_started` → verifies target pickle
   SHA-256 → `target_source_checksum_verified` → `target_values_decode_started`
   → `pandas.read_pickle` → `target_values_decode_completed` → target QA
   (two global columns + 64 ordered ROI columns digest, row count vs Stage C
   `source_trigger_count`, Stage C frames contiguous/in-bounds, triggers
   ordered/420±2, selected support shape/finite). No target archive is created.
6. Target QA/checksum failure or any post-state failure updates the one-shot
   state to `TECHNICAL_FAILURE_AFTER_TARGET_EXPOSURE`, writes
   `scoring_failed_private.json` classified `TECHNICAL_INVALID_OR_BLOCKED` with
   actual trace-derived exposure flags (`target_source_object_read_started`,
   `target_source_checksum_verified`, `target_values_decode_attempted`,
   `target_values_decoded`, `target_archive_created`, prediction-freeze-before-
   loader order), no scoring summary, no participant substitution/outcome
   exclusions, and re-raises `StageETechnicalQAError`.
7. Successful scoring writes private summary only, sets trace-derived flags:
   `prediction_freeze_verified_before_first_target_access`,
   `target_source_checksum_verified_before_target_value_decode`,
   `target_values_decoded_after_prediction_freeze_verified`,
   `target_values_decoded`, `target_archive_created=false`, then updates
   one-shot state to `SCORING_COMPLETE`.

Tests: complete sequence `test_03`; freeze-token/order `test_05`; altered
prediction hash before target decode `test_11`; incomplete coverage `test_12`;
target checksum failure before value decoding `test_13`; target ROI QA failure
with consumed state/no summary/blocked retry `test_10`; repeated scoring blocked
across output dirs `test_04`.

## 2. One-shot evaluation state

- Path: allowed private root / `stage_e_one_shot_state_private.json` (schema
  `p5b1-one-shot-evaluation-state-v1`), created with exclusive
  `O_WRONLY|O_CREAT|O_EXCL` owner-only file mode before target loader invocation.
- States: `TARGET_DECODE_STARTED`, `SCORING_COMPLETE`,
  `TECHNICAL_FAILURE_AFTER_TARGET_EXPOSURE`; records immutable binding hashes,
  output directory relative path, order/exposure flags and private summary hash
  on completion (no participant IDs, raw targets/predictions or coefficients).
- Repeated Stage E scoring in the same or a different output directory fails
  closed once state exists; state is never deleted/overwritten by Stage E.
  Independent read-only replay of frozen predictions/metrics under a future
  approved verification protocol is separate and does not invoke scientific
  scoring; Stage E state is for one-shot scientific scoring only.
- Tested by `test_04` (success then different-directory call rejected, state
  unchanged) and `test_10` (failure consumes state; retry rejected).

## 3. Private-root containment, provenance and privacy

- Guard/provenance enforces containment of auth/readiness/allowlist/provenance
  files, fit manifest, reference variances, allocations, fit artifacts,
  Stage C/D/E outputs and accepted config fixtures under the allowed private
  root; safe child resolution rejects absolute/traversing/symlinked components.
- Non-fixture production execution accepts only the frozen public
  `P5B0R_EVALUATION_CONFIG.json`; synthetic fixture configs are allowed only
  under a temporary non-production private root and are rejected under the
  real P5 private root. Production config forces EEGLAB release format;
  synthetic raw fixture format cannot be used in production envelope.
- Accepted hashes/counts are verified against actual underlying files (768 fit
  artifacts, fit manifest, public/private training receipts, independent Stage
  B report, reference variances, allocations, original readiness internal
  digest); fabricated/agreeing declarations do not pass (`test_08`), and
  unauthorized role/split membership fails (`test_09`).
- No production P5-B1 authorization/readiness/private allowlist exists; default
  Stage C/D/E calls fail closed (`test_14`). No real locked-test/development
  source/feature/target/prediction/outcome/private test manifest was opened; no
  public output contains private IDs/predictions/targets/coefficients.
