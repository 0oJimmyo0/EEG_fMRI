# P5-B1 — Execution Report

Status: **COMPLETE — bounded one-shot locked-test internal confirmation executed
once under verified authorization/readiness/allowlist chain; all technical,
prediction-freeze, target-QA and independent-verification gates passed. STOP
after P5-B1.** Starting base commit:
`90dcb833b2994491475ef156a80fc87e8d169219`; authorization record committed in
`88fc683c7e2fb99465034731421334e1ee0f8d41` before protected execution. No
development-role payload/outcome, ds006040/ds003768 payload, external cohort or
ACM MM material was accessed; no refit, new checkpoint, neural training or
rescue/alternate-endpoint analysis occurred.

Public-safe aggregate results: [P5B1_RESULTS.json](P5B1_RESULTS.json) and
[P5B1_RESULTS.md](P5B1_RESULTS.md); verification receipt:
[P5B1_VERIFICATION_RECEIPT.json](P5B1_VERIFICATION_RECEIPT.json); prediction
freeze receipt:
[P5B1_PREDICTION_FREEZE_RECEIPT.json](P5B1_PREDICTION_FREEZE_RECEIPT.json).
Private receipts/targets remain under `.work/runs/p5b0-confirmatory/` and are
not committed.

## 1. Pre-access gate and authorization chain

- All pre-access readiness checks passed before any locked-test payload was
  opened; documented in [P5B1_PRE_ACCESS_READINESS.md](P5B1_PRE_ACCESS_READINESS.md).
  Both reviewer observations were resolved without changing frozen evaluation
  configuration/code: (1) executable guard binds
  `P5B0Q_EVALUATION_CONFIG.json` SHA-256
  `20a6c884b87fbdcc78f96d84eb754d17021dd5f5291456a81377ac20110010b8`
  (residual stale P5B0R textual mentions only; code/config hashes unchanged);
  (2) training-role target precision check across 15 training targets/544,320
  selected elements found publisher ROI columns already float32, fresh
  production float64 decode equal to historical float32 promoted to float64
  with max abs diff `0.0`, 0 differing elements and bitwise equal
  fresh-float64→float32 cast; no precision/method change.
- Accepted `run_04` all 768 artifacts (272,956,416 B), receipts, independent
  refit report, reference variances, frozen budget-local archive/metadata
  (SHA-256 `14ce89d5…283f3` / `ff14423e…bfb7f`), official NeuroBOLT release
  revision `dcec0d2c…7ea4`, official CBraMod revision/checkpoint/state
  (`b9e96100…e32a` / `0792cb80…157178` / `077f9978…aefe438`) and historical
  environment/device contract verified.
- Only after pre-access PASS was the immutable original split read, for the
  sole purpose of deriving the exact sorted locked-test allowlist. Split
  SHA-256 `be6d8f1f6a51ea6dc1b5c65ec081ddd1750fc490f9a73b78c086ed24efe9f359`,
  fingerprint
  `606675d33a92936de7dad8a3d37747253e075b1b434314e66be706337ae1e33d`;
  role counts and participant disjointness verified (train 12p/15s, dev
  5p/6s, locked test 5p/8s). Private allowlist SHA-256
  `56e32f1463158aef770dee8d04e306fc72e1551f853fd8c039de47b56c7bf54f`
  (8 scans/5 participants; no development payload opened). All 24 authorized
  release source objects were already present locally: expected/local total
  `374,440,632` B, **new dataset transfer 0 B** (cap 1,000,000,000 B).
- Initial private v2 authorization/readiness chain created (authorization
  `9d7f8024…1de`, readiness `260d7e3d…e08`) binding source root, original
  release metadata path/hash, accepted training artifacts, superseding
  config/code hashes and allowlist; guard Stages C/D passed and Stage E failed
  closed before `prediction_manifest_sha256` binding.

## 2. Stage C — EEG-only production extraction (including preserved failed attempts)

The production Stage C implementation (`p5b0_stage_c_test_qualification.py`,
`p5b1_production_loader.py`) and frozen evaluation config/code hashes were not
modified. Three scheduler-compliant isolated one-A6000 attempts were made; the
first two failed closed **before any locked-test source payload was read** and
their failure receipts/artifacts are preserved. No participant/scan
substitution, exclusion, CPU fallback or methodological adaptation occurred.

1. **Attempt 1 — SLURM job `15452683` (FAILED, 12 s, exit `1:0`).** Failed in
   `verify_release_metadata` before source loop/model load: the original
   HuggingFace release metadata has 87 LFS source rows plus two non-LFS
   non-source documentation rows (`.gitattributes`, `README.md`), while the
   frozen production verifier requires `lfs.sha256` on every sibling. Failure
   receipt `.work/runs/p5b0-confirmatory/stage_c_qualification_output/qualification_failed_private.json`
   SHA-256 `048d919e…3d7`; trace empty; no source/target opened.
   **Resolution without evaluation code/config change:** original metadata
   left untouched; private authorized release metadata subset containing
   exactly the 24 locked-test source-object rows copied verbatim from original
   metadata (`sha` same release revision, all valid LFS SHA/sizes; parent
   original metadata SHA-256 `ae3a83c3…0b14b` bound) created at private
   `.work/runs/p5b0-confirmatory/p5b1_private/locked_test_release_metadata_private.json`
   (SHA-256 `782b58d0e47b352811bb83902046d3eeef27746de478758d21be7935db0543d0`,
   7,588 B; derivation receipt SHA-256
   `09d793394eb40b134171b00e3c7423a845ee7f6350307a7a91b9df1cca5ee751`).
   Private authorization/readiness were superseded to bind this exact
   metadata subset (authorization `562d819f…e7f30`, readiness
   `005c0735…78b218`; prior copies preserved in private failed-attempt
   history). Full synthetic/adversarial regression suite rerun after
   conformance: **27/27 PASS in 64.732 s** with active private auth files
   temporarily held aside so historical authorization-absent fail-closed tests
   execute, then restored byte-identical.
2. **Attempt 2 — SLURM job `15452690` (FAILED, 6 s, exit `1:0`).** Private
   driver still passed the original release metadata path to Stage C while
   guard expected the newly bound derived metadata hash; failed in
   `verify_release_metadata` before source loop/model load. Failure receipt
   `.work/runs/p5b0-confirmatory/stage_c_qualification_output_run2/qualification_failed_private.json`
   SHA-256 `cdb1cdcb…c72`; trace empty; no source/target opened. **Resolution:**
   private driver corrected to pass the bound derived metadata path and both
   bound metadata and source-path preflight were verified before retry; no
   evaluation code/config or authorization/readiness change.
3. **Attempt 3 — SLURM job `15452693` (COMPLETED, 58 s, exit `0:0`, node
   `gpu0300`, one NVIDIA RTX A6000, 1 allocated CPU, 16 GB request, walltime
   limit 00:20:00).** Wrapper attempt 3 wall 54.98 s, process CPU 25.86 s,
   CUDA max allocated 81,406,464 B, MaxRSS 2,697,088 KB. Stage C receipt
   `.work/runs/p5b0-confirmatory/stage_c_qualification_output_run3/qualification_receipt_private.json`
   SHA-256 `172987d4d9b4a712327814e2cb6fdd35276ce127780a433ae83e7eac4cce8c8a`;
   feature archive `qualified_test_eeg_features_private.npz` SHA-256
   `064db743afd33b7ea4985585c41b16bd9224e84bf17843240582ddf711ae6f27` (`33,469,982`
   B). Verified real historical CUDA-autocast fp16 batch-16 inference
   (`torch.get_autocast_dtype("cuda") == torch.float16`; official CBraMod
   revision/checkpoint/state; runtime package versions) and EEG-only technical
   QA: 8 locked-test scans/5 participants, 567 frames/scan, support 33–533
   (501), locked 26-channel order digest `0a805ee4…66d`, `.set/.fdt` source
   checksums before parse, real EEGLAB parser/preprocessing/triggers/frame
   indices, finite band-power 520-d and pretrained CBraMod 800-d features;
   `target_source_opened=false`, `target_values_decoded=false`,
   `target_archive_present=false`. Stage C trace contains release metadata
   verification followed by 8 checksum→feature-complete pairs and no target
   access.

## 3. Stage D — Frozen prediction generation and pre-Stage-E verification

- Executed target-free Stage D using accepted `run_04` fitted artifacts only
  plus verified Stage C features: **all 768 prespecified configurations × 8
  locked-test scans**, 501 support frames × 64 ROIs, float64. Private Stage D
  output `stage_d_prediction_output/prediction_manifest_private.json` SHA-256
  `1f6d48f838bbc2ef8229c273a38d46015f91c0b80e1fc0368b3a029eddbbaacf`
  (`493,130` B); **768 prediction files**, total `1,578,146,304` B; family
  counts 384 band-power/384 pretrained CBraMod; budget counts 384/384; arm
  counts 384/384; target-source-opened/decoded/archive flags all false. Stage D
  wrapper wall 61.34 s, CPU 29.71 s, MaxRSS 114,580 KB; no target access.
- **Independent memory-bounded prediction verification before Stage E**
  (`verify_predictions_independent.py` SHA-256
  `ed405a9762787d1b00c246f97f1b254d3ffe1bdefe1fdf60e6b40c52b9a1f7a6`, private
  report SHA-256 `2949278b…4191a`): checked all 768 file hashes/sizes, fit
  artifact hashes/sizes, exact metadata/scan/frame/ROI coverage and
  recomputed all **6,144 scan prediction arrays** from frozen scalers,
  coefficients and intercepts; **max abs diff 0.0, max rel diff 0.0, 0 nonzero
  arrays** within frozen 1e-12 pre-outcome tolerance; target access false.
- Verified prediction manifest SHA-256
  `1f6d48f838bbc2ef8229c273a38d46015f91c0b80e1fc0368b3a029eddbbaacf` was
  bound into both private authorization (new SHA-256
  `d36fb2e2cc4f7c4e8b31bb44efb965889e402ce7bf43147701f87aceb6e56ca4`) and
  readiness (new SHA-256
  `f5423c745f40d31088dbea0bf9b9eb1e0ab855d8206ad1b81dc5da33011c8f65`) before
  Stage E; pre-binding copies preserved. Public prediction freeze receipt
  [P5B1_PREDICTION_FREEZE_RECEIPT.json](P5B1_PREDICTION_FREEZE_RECEIPT.json)
  SHA-256
  `9edf1135f85f4280cd6bfa4e9aabb69fa5fead86b1b7ddb46229ee4437a51202`.
  Guard Stage E passed; one-shot state and output were absent at freeze.

## 4. Stage E — One-shot target QA and scoring (executed exactly once)

- Executed Stage E exactly once (`stage_e_driver.py`; wall 21.43 s, CPU
  21.17 s, MaxRSS 197,012 KB; output dir fresh). One-shot state existed absent
  before run; created exclusively during run and consumed to
  `SCORING_COMPLETE`; no second Stage E invocation, output-dir retry or state
  reset occurred.
- Ordering/trace verified: `prediction_freeze_complete_verified` preceded
  `one_shot_state_consumed` and `target_loader_invoked_after_prediction_freeze`;
  for each authorized target, `target_source_checksum_verified` preceded
  `target_values_decode_started`; `target_decode_and_qa_complete` recorded.
  Flags `prediction_freeze_verified_before_first_target_access=true`,
  `target_source_checksum_verified_before_target_value_decode=true`,
  `target_values_decoded_after_prediction_freeze_verified=true`,
  `target_values_decoded=true`, `target_archive_created=false`.
- Target QA: release metadata subset/checksum verified; 8 locked-test target
  source pickles checksum-verified before decode; exact two global columns +
  ordered 64-ROI digest `4dfb892b…ea443`; row counts/trigger/frame alignment;
  selected finite `(567,64)` targets/subset support 501 consumed in memory
  only; complete 8-scan coverage; no target archive created.
- Frozen common-reference variances (accepted `run_04`) and frozen budget-local
  archive/metadata were consumed unchanged; primary endpoint, decision rules,
  exact sign-flip, bootstrap and reporting scope were unchanged.
- Stage E private scoring summary
  `stage_e_output/scoring_summary_private.json` SHA-256
  `c69fb939512aa2c3ebdf6ee6891e2fb501f0fabdb4a28bea907185fce527447a`
  (`191,233` B); classification
  `INTERNAL_HELD_OUT_DIRECTIONAL_CONFIRMATION_BOUNDED`; primary Arm A B1440
  interaction `-0.02318298013940363`. Public results:
  [P5B1_RESULTS.json](P5B1_RESULTS.json) SHA-256
  `84de14a59e140e3094f6ac7a1fdef358670bbfefa45138399502f56dd4497488`.
  All detailed primary/supporting/interaction/statistical values are in
  [P5B1_RESULTS.md](P5B1_RESULTS.md) and the sanitized JSON.

## 5. Independent final verification and closeout

- A separate read-only verifier (`independent_final_verify.py` SHA-256
  `c89402dc7dbe232064e82aa3e414b76da98cfd24b2599edea0bcef25296856d7`)
  replayed frozen predictions, independently checksum-verified/decoded locked
  targets and reference statistics; it did **not** invoke Stage E, did not
  create a second scoring run/summary/state and did not modify state or
  predictions/targets. It independently reconstructed prediction coverage,
  6,144 scan metric arrays, participant-macro/ROI-macro common-reference NMSE,
  universe/draw aggregations, all primary/supporting interactions, exact
  32-pattern rational sign-flip, deterministic participant bootstrap,
  descriptives, rankings/reversals, achieved alpha/df and classification; all
  reported fields matched within pre-outcome-frozen `1e-12` tolerance with
  exact counts/labels and **0 errors**; report status
  `INDEPENDENT_FINAL_VERIFICATION_PASS` (private report SHA-256
  `f0bff40f…013e6d`; wall 15.70 s, CPU 15.59 s). See
  [P5B1_INDEPENDENT_VERIFICATION_REPORT.md](P5B1_INDEPENDENT_VERIFICATION_REPORT.md).
- Public verification receipt: [P5B1_VERIFICATION_RECEIPT.json](P5B1_VERIFICATION_RECEIPT.json)
  SHA-256 `c6b2be4ff06bb952533c6c574ed35b1d639f75207b76915f70b4414fde6767e7`.
- **Exposure:** locked-test EEG source objects were opened in successful Stage
  C attempt 3, and locked-test target objects were opened once in Stage E;
  the five locked-test participants/eight scans are now **EXPOSED** and must
  never be described as untouched/pristine. Development-role payloads and
  outcomes were not accessed. See
  [P5B1_EXPOSURE_AND_CLOSEOUT_RECORD.md](P5B1_EXPOSURE_AND_CLOSEOUT_RECORD.md).

## 6. Stop

STOP after P5-B1 and its independent verification. Preserve all private
receipts, failed-attempt artifacts, one-shot state, predictions and results;
do not reset/re-run Stage E, launch external validation/rescue experiments,
add locked-test analyses, change models/manuscript-driven analyses or expand
resources automatically. P4-S0 NO-GO and ACM MM project isolation remain
preserved.
