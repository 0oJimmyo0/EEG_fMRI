# P5-B1 — Exposure and Closeout Record

Status: **P5-B1 bounded one-shot locked-test internal confirmation complete;
locked-test partition now EXPOSED; STOP after P5-B1 and independent
verification.** This record preserves exact exposure/order/governance facts and
the required stop state.

## 1. Role exposure status (authoritative post-execution record)

- **Discovery training role:** previously existing 12 participants/15 scans;
  used as accepted `run_04` fit provenance/reference/qualification only; no new
  training fits/refits occurred in P5-B1.
- **Development role:** **NOT ACCESSED / NOT EXPOSED** in P5-B1. No
  development-role signal, feature, target, prediction or outcome was opened;
  only role metadata/allowlist derivation from the immutable split was used to
  enforce disjointness and derive locked-test scan IDs.
- **Locked-test role (5 participants / 8 scans):** **EXPOSED.** Pre-access
  readiness passed before any locked-test payload read; the immutable split
  was read solely to derive the exact sorted allowlist and create the private
  v2 authorization/readiness/allowlist chain. Failed Stage C attempts 1/2
  opened no payload (failure receipts/trace preserved). Successful Stage C
  attempt 3 read the eight locked-test `.set/.fdt` EEG source objects after
  source checksums and packaged EEG-only features. Stage E read the eight
  locked-test target pickles exactly once after prediction-freeze verification,
  verifying target source checksums before decode; no target archive was
  created. Independent final verification read locked-test predictions,
  targets (checksum-verified before independent decode) and reference
  statistics read-only without invoking Stage E or creating a second scoring
  summary/state.
- **Future descriptions:** because target access occurred in P5-B1, the five
  locked-test participants/eight scans must henceforth be described as
  **exposed/used**; they are no longer untouched, pristine, blinded or
  independent held-out evaluation data for any future claim without a new
  otherwise-untouched cohort/authorization. In particular, P5-B1 results are
  bounded internal held-out confirmation, not external validation.
- **Other data/projects:** no ds006040/ds003768 payload/acquisition, no external
  cohort acquisition, no NATVIEW-revised run, no ACM MM file/artifact access or
  modification, and P4-S0 NO-GO remains preserved.

## 2. Execution order, one-shot consumption and preservation

- Order enforced: pre-access readiness PASS + both reviewer observations
  resolved → immutable split read/allowlist derived/private authorization-
  readiness-allowlist installed → Stage C EEG-only extraction → Stage D
  target-free prediction freeze all 768 configurations ×8 scans → independent
  memory-bounded prediction verification → prediction manifest SHA-256
  `1f6d48f838bbc2ef8229c273a38d46015f91c0b80e1fc0368b3a029eddbbaacf` bound
  into private authorization/readiness (`d36fb2e2…56ca4`/`f5423c74…8f65`) →
  Stage E executed **exactly once** under exclusive one-shot state (prediction
  freeze verified before token; checksum before target decode; target QA;
  scoring) → one-shot state consumed `SCORING_COMPLETE` → separate read-only
  independent final verification (no Stage E invocation/second scientific
  scoring run/state change).
- One-shot state remains present and consumed; do not reset, delete, bypass or
  rerun Stage E. Stage E private scoring summary
  `c69fb939…c527447a` (`191,233` B) and all private prediction/target-verification/
  receipt/artifact directories remain preserved owner-only outside Git.
  Prediction manifest/files (768 files, `1,578,146,304` B), Stage C receipt
  `172987d4…c8c8a` + feature archive `064db743…6f27`, accepted `run_04`
  artifacts (768 byte-identical) and historical prior receipts remain intact.
- Failed pre-payload Stage C attempts 1/2 preserved: output directories
  `stage_c_qualification_output/` and `stage_c_qualification_output_run2/` with
  their failure receipts (`048d919e…3d7`, `cdb1cdcb…c72`) and private
  failed-attempt copies/wrappers; superseded private authorization/readiness
  copies preserved in private history; no historical/public receipts were
  rewritten/deleted. The original release metadata file was left untouched;
  the derived private locked-test release metadata subset is bound by SHA-256
  with original parent metadata SHA-256 `ae3a83c3…0b14b` preserved.
- No post-exposure implementation defect was found; independent final
  verification passed 0 errors within pre-outcome-frozen `1e-12` tolerance and
  exact categorical/count/sign-flip/classification checks. If any material
  post-exposure defect had been found, reviewer adjudication would have been
  required rather than silent repair/rerun; none occurred.

## 3. Public/private boundary and closeout

- Committed public artifacts under `pilot/transfer/p5/` for P5-B1:
  `P5B1_PRE_ACCESS_READINESS.md`, `P5B1_EXECUTION_REPORT.md`,
  `P5B1_TECHNICAL_QA_REPORT.md`, `P5B1_PREDICTION_FREEZE_RECEIPT.json`,
  `P5B1_RESULTS.md`, `P5B1_RESULTS.json`,
  `P5B1_INDEPENDENT_VERIFICATION_REPORT.md`, `P5B1_RESOURCE_LEDGER.md`,
  `P5B1_SCIENTIFIC_DECISION.md`, `P5B1_EXPOSURE_AND_CLOSEOUT_RECORD.md`, plus
  `P5B1_VERIFICATION_RECEIPT.json` and updated
  `CURRENT_STAGE.md`/`MEMORY.md`/`pilot/transfer/TRANSFER_PROGRESS.md`/relevant
  registries. Public results contain only aggregate/anonymized values, counts,
  hashes and public-safe implementation evidence; no participant/scan
  identifiers, raw signals, targets, individual predictions, coefficients,
  credentials, checkpoints or private manifests are committed.
- Resource caps satisfied with failed attempts included; see
  [P5B1_RESOURCE_LEDGER.md](P5B1_RESOURCE_LEDGER.md).
- **STOP after P5-B1 and its independent verification.** Do not launch external
  validation, rescue experiments, additional locked-test analyses, new
  models/refits or manuscript-driven changes; preserve one-shot state, all
  private receipts and exposed-partition status; await separate explicit
  reviewer direction for any future work.
