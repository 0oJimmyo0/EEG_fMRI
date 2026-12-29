# P5-B0-R — Readiness Decision and Stop Record

Status: **P5-B0-R evaluation audit and repair COMPLETE; verification PASS;
STOP after P5-B0-R. Production P5-B1 remains NOT AUTHORIZED and NOT EXECUTED.
No locked-test/development source data or scientific outcome scoring occurred.**
Starting commit: `af16587e8f70dc742478d01e3abf821f17e0bfba` on
`codex/t0-transfer` (draft PR #3).

## 1. Decision

1. **Accept the reviewer findings and repair:** all four reviewer findings were
   independently confirmed against `af16587…` code and repaired in the
   superseding evaluation implementation. Stage C is EEG-only, uses the
   dedicated production loader, and never writes/decodes targets; Stage D
   resolves accepted `run_04` only through verified receipt/provenance bindings
   and mandatory content hashes; the guard verifies actual underlying accepted
   receipts/fit artifacts/reference variances/independent PASS report/code/
   source/allowlist provenance instead of trusting declaration agreement; and
   Stage E enforces complete prediction-freeze verification before first target
   source checksum/decode/QA/scoring with a private one-shot state.
2. **Preserve provisionally accepted P5-B0 training artifacts:** no 768-fit
   rerun occurred and no frozen allocation/seed/budget/family/readout/
   complexity/scientific decision rule changed. Read-only provenance
   verification PASSed all 768 artifact hashes/sizes and accepted hashes
   (`8ffde696…da0b9b0`, `ec83c7dc…667e6d`, `450cc92a…a74acbf7`,
   `41c7d4b3…2991`, `abde39d6…a89`, original readiness `67a88193…03c57d`).
   Original P5-B0 receipts, failed/superseded attempts, configs and public
   docs remain preserved; original evaluation config remains unchanged at
   SHA-256 `400edf6f…d08ee3`; superseding evaluation code/config hashes are
   recorded separately in `P5B0R_EVALUATION_CODE_HASHES.json`.
3. **Accept repaired verification:** 9 compile checks PASS; final
   synthetic/adversarial regression run 23/23 tests PASS (8 preserved P5-B0
   training tests + 15 new P5-B0-R tests) in 59.718 s; complete
   production-oriented synthetic C/D/E sequence, all listed adversarial
   isolation/fail-closed cases and independent metric/exact-test reference
   comparisons PASS. Resource use was CPU-only and conservatively <0.15
   additional allocated CPU-core-hours (cap ≤2), zero GPU/transfer/new
   checkpoints/neural training, private storage unchanged at 829,421,413 B
   (cap 5,000,000,000 B).
4. **Do not create production P5-B1 material:** production status remains
   `PROPOSED_NOT_AUTHORIZED_LOCKED_TEST_ACCESS_PROHIBITED`; no
   `p5b1_authorization_private.json`, `p5b1_readiness_receipt_private.json` or
   private locked-test allowlist was created/installed. No real immutable split
   was opened/processed during P5-B0-R; no real allowlist was derived; P5-B1
   source/target extraction/scoring was not executed.

## 2. Remaining production-readiness blockers / conditions for separate review

P5-B0-R repairs the bounded evaluation implementation, but **does not itself
authorize or complete P5-B1**. Before any future P5-B1 execution, separate
explicit reviewer authorization and fresh readiness must address at least:

1. **Production authorization/readiness/allowlist chain:** issue
   authorization/readiness/private allowlist under v2 schemas binding the new
   `P5B0R_EVALUATION_CONFIG.json` hash, current evaluation-code freeze digest,
   exact accepted P5-B0 hashes, `release_metadata_sha256`, source/CBraMod
   revisions/checkpoint hash, exact allowlist derivation from the immutable
   original NeuroBOLT split, and `prediction_manifest_sha256` for Stage E.
   Guard is fail-closed without these files; they must not be fabricated.
2. **Authorized real production source/checkpoint paths:** the real locked-test
   release metadata/source root were not opened or configured during P5-B0-R.
   Future authorization must bind the approved source-root/release-metadata
   path/hash and confirm official NeuroBOLT release objects/checksums. Actual
   EEGLAB binary parser execution on real release files and official CBraMod
   behavior on real source data were not run here (synthetic fixtures and a
   production-format parser-boundary mock were used); real extraction would
   produce fresh feature/target hashes under future governance.
3. **GPU/autocast parity proposal if required:** official CBraMod is implemented
   and synthetic-tested on CPU in eval/inference mode with exact scaling/
   pooling/checkpoint/revision verification. If reviewer requires numerical
   parity to historical P0/P3 features extracted with CUDA autocast, propose a
   separate bounded GPU parity verification before P5-B1; no GPU job was run in
   this repair. Production loader enforces CPU device and does not silently use
   GPU.
4. **Production budget-local reference mode:** production Stage E
   `verified_training_role_from_allocations` secondary NMSE requires reading
   accepted allocations plus verified training-role targets (training-only,
   no fitting/prediction changes). This real-cache path was not executed during
   P5-B0-R; its allocation/target computation helper is synthetic-tested and
   synthetic complete Stage E uses a frozen fixture local archive. Future P5-B1
   authorization should explicitly permit/verify that training-only reference
   read, or supply a separately approved frozen archive bound in readiness.
5. **One-shot operational governance:** independent read-only verification of
   frozen predictions/metrics remains permitted under a future approved
   verification protocol, but any scientific scoring must use Stage E once;
   state/artifacts must be preserved; technical failure after target exposure
   requires reviewer stop and must not be silently rerun/replaced. Any code/
   config/source/dependency/artifact change invalidates affected receipts and
   requires fresh review/verification.
6. **No scientific claim yet:** P5-B0-R produced no locked-test or independent
   scientific result; P5-A's bounded n=5 limitations (min exact sign-flip
   one-sided p=0.03125/two-sided p=0.0625, 126 bootstrap multisets, no
   external-cohort/adequate-power claim) remain unchanged. P4-S0 NO-GO remains
   accepted/preserved; no ds006040/ds003768 or ACM MM data access is authorized.

## 3. Stop

**STOP after P5-B0-R.** Commit/push verified public-safe changes, verify live
remote HEAD and PR #3, and await separate explicit reviewer authorization for
any future locked-test access or P5-B1 execution. Do not accumulate training
fits, open locked-test/development data, create production P5-B1 authorization/
allowlist files or score scientific outcomes automatically.
