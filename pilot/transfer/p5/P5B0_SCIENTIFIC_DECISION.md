# P5-B0 — Scientific Decision and Stop Record

Status: **P5-B0 COMPLETE — training-only implementation, synthetic/regression
verification and independent refit verification PASS; STOP after P5-B0. No
locked-test scientific outcome exists; P5-B1 is NOT AUTHORIZED and NOT
EXECUTED.** Starting verified commit:
`cd5684a846a9b398dfa64b26b62e82c152bb8228` on `codex/t0-transfer`
(draft PR #3).

## Decision

1. **Accept P5-B0 training-only implementation and freeze as verified**
   within the approved P5-A protocol/SAP, predeclared tolerances and resource
   caps: 9/9 synthetic/regression tests, 13/13 compiled modules, frozen
   config/design checks (192 allocations / 768 outer configurations / 1,152
   Arm-A inner partitions), training-only Stage A fit `run_04` complete with 768
   hash-verified artifacts and 1,152 inner partitions, and independent Stage B
   refit `run_04` PASS (768 outer refits/1,152 inner partitions/384 curves,
   0 failures; all differences far below predeclared tolerances).
2. **Preserve failures and repair history:** the earlier Stage B `run_03`
   precision failure (53 failures in 32 B720 band-power tasks caused by an
   ill-conditioned covariance-eigendecomposition inner solver; maximum curve
   difference `1.273e-5` vs tolerance `1e-6`) is preserved in its private
   receipt and documented in `P5B0_IMPLEMENTATION_VERIFICATION.md` and
   `P5B0_INDEPENDENT_REFIT_REPORT.md`. It was resolved by replacing only the
   standalone inner reference solver with a numerically stable SVD solver; no
   tolerance, protocol, SAP, selection rule or fit was altered. Superseded
   completed fit attempts (`run_02`, `run_03`) and their readiness receipts are
   preserved untouched and included in the resource ledger.
3. **Freeze future P5-B1 evaluation/authorization requirements** in
   `P5B0_EVALUATION_CONFIG.json` and `P5B0_EVALUATION_FREEZE.md`: frozen fit
   artifacts and hash chain verified before any test access; exact private
   5-participant/8-scan locked-test allowlist only under separate explicit
   authorization; frozen technical QA with no outcome-dependent exclusions;
   target-free prediction archive hashes fixed before target decoding; unchanged
   P5-A one-shot SAP and bounded classification; no retuning/rescue/alternate
   endpoints; technical failures/exposure documented without silent rerun or
   replacement; no external-cohort or adequate-power claim.
4. **Stop after P5-B0.** No locked-test or development NeuroBOLT payload,
   feature, target, prediction, outcome or private test manifest was accessed;
   no P5-B1 stage was executed; no production P5-B1 authorization/allowlist is
   installed. No GPU/Slurm job, new data transfer, new checkpoint or neural
   training occurred. P4-S0 NO-GO remains accepted and preserved; P1–P4-B0 and
   P5-A artifacts remain unchanged.

## Readiness recommendation for separate review

The frozen P5-B0 training-only artifacts, independent verification and
evaluation freeze are technically ready for separate explicit reviewer
consideration of a future bounded one-shot P5-B1 internal locked-test
confirmation. This is a readiness recommendation only, **not an authorization
and not a scientific confirmation**. Any future P5-B1 execution requires fresh
explicit authorization, fresh readiness/authorization/private-allowlist hash
chain, and strict adherence to `P5B0_EVALUATION_FREEZE.md`.

## Scope limitations that must not be overstated

- No locked-test or independent-cohort result exists in P5-B0; central
  confirmatory hypotheses remain untested on locked-test outcomes and are not
  claimed confirmed or rejected.
- Any future P5-B1 internal result is bounded to the same NeuroBOLT cohort and
  n=5 participants: exact sign-flip minimum one-sided p=0.03125 (only 5/5
  negative) and two-sided p=0.0625; bootstrap is descriptive with at most 126
  distinct participant multisets; discovery-informed condition selection; no
  adequate-power, population-level or external-cohort claim.
- P4-S0 remains NO-GO under current authorization; no ds006040/ds003768
  acquisition or sealed-participant release is authorized or implied.

## Authoritative pointers

`CURRENT_STAGE.md`, `PROJECT_SCOPE.md`, `docs/CROSS_PROJECT_BOUNDARY.md`,
`pilot/transfer/p5/P5B0_FROZEN_PROTOCOL.md`,
`pilot/transfer/p5/P5B0_CONFIG.json`,
`pilot/transfer/p5/P5B0_EVALUATION_CONFIG.json`,
`pilot/transfer/p5/P5B0_IMPLEMENTATION_VERIFICATION.md`,
`pilot/transfer/p5/P5B0_INDEPENDENT_REFIT_REPORT.md`,
`pilot/transfer/p5/P5B0_RESOURCE_LEDGER.md`,
`pilot/transfer/p5/P5B0_EVALUATION_FREEZE.md`,
`pilot/transfer/p5/P5B0_TRAINING_EXECUTION_RECEIPT.json`,
`docs/EVIDENCE_REGISTRY.md`, `docs/RESEARCH_HISTORY.md`,
`docs/SCRIPT_REGISTRY.md`, `MEMORY.md`,
`pilot/transfer/TRANSFER_PROGRESS.md`.
