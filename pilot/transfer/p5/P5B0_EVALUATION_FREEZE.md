# P5-B0 — Frozen P5-B1 Evaluation and Authorization Requirements

Status: **FROZEN PROPOSAL ONLY — P5-B1 NOT AUTHORIZED, NOT EXECUTED, NO
LOCKED-TEST ACCESS.** Frozen machine-readable configuration:
`pilot/transfer/p5/P5B0_EVALUATION_CONFIG.json` (SHA-256
`400edf6f6e5d9775a34bebf787560433b1837a35ddd241ed533ee45539d08ee3`,
status `PROPOSED_NOT_AUTHORIZED_LOCKED_TEST_ACCESS_PROHIBITED`). This document
inherits the approved P5-A protocol/SAP and P5-B0 frozen training-only
artifacts; it does not authorize access or execution. Starting commit:
`cd5684a846a9b398dfa64b26b62e82c152bb8228`.

## 1. Frozen fitted-artifact and training-state prerequisites

Before any future locked-test access, P5-B1 authorization/readiness must verify:

- Current P5-B0 code/protocol/config/evaluation-config hashes match the final
  frozen P5-B0 readiness receipt chain (final P5-B0 private fit manifest SHA-256
  `ec83c7dca039f23ce0a3fae14d330f1a45274574b013e347d1016809ec667e6d`;
  public training execution receipt SHA-256
  `8ffde69661f037847a7682d70a887d0eced4909e77bcf86e6847500cdda0b9b0`;
  independent refit PASS; 768 frozen artifacts, 192 allocations, 1,152 Arm-A
  inner partitions; artifact hashes/sizes exact).
- All 768 frozen fitted `.npz` artifacts remain byte-identical/hash-verified
  before prediction/test access; no refitting, re-selection, retuning, new
  representations, architectures, budgets, conditions, alternate primary
  endpoint or rescue analysis is permitted after test outcomes or exposure.
- Any change to executable P5-B0/P5-B1 code, config, dependency, data/feature
  manifest, source revision or evaluation rule invalidates the affected receipt
  and requires fresh authorization/re-verification before access.
- P4-S0 NO-GO remains accepted/preserved; no development-role access or
  ds006040/ds003768/ACM MM private data substitution is permitted.

## 2. Authorization, readiness and private allowlist chain

Production Stage C/D/E calls fail closed during P5-B0 because no authorization,
readiness or allowlist files exist. Any future P5-B1 authorization requires
fresh explicit reviewer authority and private files under
`.work/runs/p5b0-confirmatory/` (owner-only; never committed):

1. `P5B1` authorization JSON (`schema=p5b1-authorization-v1`, `stage=P5-B1`,
   `locked_test_access_authorized=true`, non-empty `authorization_id`,
   `role_scope=locked_test_only`, `approved_stages` containing the stage,
   `protocol_config_sha256` matching the frozen evaluation config,
   `training_execution_receipt_sha256` matching the frozen P5-B0 public
   receipt, `frozen_fit_manifest_sha256` matching the frozen private fit
   manifest, and `allowlist_sha256` matching the private allowlist).
2. P5-B1 readiness receipt JSON (`schema=p5b1-readiness-receipt-v1`,
   `stage=P5-B1`, `readiness_verdict=PASS`,
   `locked_test_access_authorized=true`, matching protocol config/training
   receipt/frozen fit manifest/allowlist hashes,
   `independent_verification_verdict=PASS`, and current SHA-256 hashes of all
   future-stage modules `FUTURE_STAGE_CODE_FILES`: guard, Stage C, Stage D,
   Stage E and statistics).
3. Exact private locked-test allowlist JSON
   (`schema=p5b1-locked-test-allowlist-v1`, `role=locked_test`,
   `scope=locked-test-only`, exactly 8 unique locked-test scans belonging to
   exactly 5 unique participants, `scan_count=8`, `participant_count=5`).
   The allowlist must exist only under future authorization/private root and
   its hash must be bound by both authorization and readiness; no partial,
   substituted, development-role or extra-scan allowlist is accepted.
4. For Stage E, both authorization and readiness must additionally bind
   `prediction_manifest_sha256` to the frozen Stage D prediction manifest
   **before target archive decoding**; Stage D and Stage E outputs must use
   fresh empty private output directories (no silent overwrite/rerun).

## 3. Separated future stages and frozen technical QA

- **Stage C — locked-test technical qualification/extraction
  (`p5b0_stage_c_test_qualification.py`).** Implemented and tested on synthetic
  fixtures only in P5-B0. Requires exact private allowlist/role
  `locked_test` for all 8 scans; verifies frame/trigger ordering and spacing
  (420 ± 2 samples), support indices inside 567 frames, feature shapes
  (`band_power` 520-d, `pretrained_cbramod` 800-d) and finiteness, and
  target shape `(567, 64)` finiteness/ordered DiFuMo-64. All 8 scans must pass
  frozen technical QA; no partial pass, no outcome-dependent exclusions, no
  participant/scan substitution. Technical failures record exposure/failure
  status (including loader-invoked/no-silent-rerun flags) and stop for
  reviewer review; no silent rerun/replacement. Writes separate feature and
  target archives with SHA-256/size metadata; no participant IDs or private
  payloads enter public Git.
- **Stage D — future frozen prediction generation
  (`p5b0_stage_d_prediction.py`).** Consumes only frozen fitted artifacts and
  the Stage C feature-only archive; explicitly rejects target/outcome-bearing
  feature keys and never reads the target archive or scores outcomes. Verifies
  frozen fit manifest/artifact hashes, config/allowlist/qualification bindings
  and feature-archive hash; predicts all locked-test support frames for every
  one of the 768 frozen configuration artifacts in float64; writes hash-bound
  prediction archives plus private prediction manifest certifying
  `target_read=false`, `target_archive_read=false`, and
  `one_shot_ready=true`. Production fails closed without valid future
  authorization/readiness/allowlist.
- **Stage E — future one-shot target decoding/scoring
  (`p5b0_stage_e_scoring.py`).** Requires future authorization/readiness binding
  the Stage D prediction-manifest hash before reading targets; validates all
  prediction-file hashes/metadata/coverage and frozen fit bindings before
  decoding the Stage C target archive. Decodes targets only after prediction
  freeze, computes participant-macro/ROI-macro common-reference NMSE using the
  four training-only universe reference variances, and applies the unchanged
  P5-A SAP: primary interaction
  `I_confirm=[NMSE_BP(9)-NMSE_PT(9)]-[NMSE_BP(3)-NMSE_PT(3)]` at B=1440,
  supporting B=720 and Arm C-fixed `rho=0.01` controls reported separately
  (never promoted to rescue primary), exact enumeration of all 2^5=32
  participant sign-flip patterns (one-sided p=`count(mean<=obs)/32`, minimum
  0.03125 only 5/5 negative; two-sided p=`count(|mean|>=|obs|)/32`, minimum
  0.0625), participant-cluster bootstrap 10,000 resamples seed `20261221`
  (descriptive only; ≤126 distinct multisets for n=5), and frozen classification
  labels:
  `INTERNAL_HELD_OUT_DIRECTIONAL_CONFIRMATION_BOUNDED` only if
  `I_confirm<0`, `|I_confirm|>=0.01`, all 5/5 participant interactions
  negative and one-sided exact `p=0.03125`;
  `DIRECTIONAL_UNDERPOWERED_OR_DESCRIPTIVE` if negative and `|I|>=0.01`
  with 4/5 negative but bounded confirmation not met;
  `NON_REPLICATION_OR_FAILURE` if `I_confirm>=0`, `|I|<0.01`, or ≤3/5
  negative; `TECHNICAL_INVALID_OR_BLOCKED` for predeclared QA/readiness/
  isolation/replay failure. No retuning/rescue/alternate endpoint/conditional
  claims after outcomes; no external-cohort or adequate-power claim.

## 4. One-shot failure, exposure and privacy policy

- One-shot execution only: no post-test condition change, no additional
  hypotheses/tests, no selective reporting of favorable controls, no use of
  outcomes to modify feature/role/exclusion rules, and no silent rerun or
  participant/scan replacement after technical failure following test access.
- Any technical failure after any test exposure must be recorded with exact
  stage, code/config/hash chain, exposure status and preserved artifacts; stop
  and seek reviewer direction rather than retrying silently.
- Evaluation isolation: locked-test/development roles, private allowlists,
  manifests, raw signals, features/targets, predictions, participant-level
  values and outcome tables remain private/out of Git; public outputs may only
  contain aggregate counts/hashes and the predeclared bounded aggregate result
  wording.
- P5-B1 not executed in P5-B0: no production authorization files installed; no
  locked-test/development payload or private test manifest opened; no GPU/
  transfer/new checkpoints/neural training. Stop after P5-B0 and await separate
  explicit reviewer authorization for any future locked-test or P5-B1 action.
