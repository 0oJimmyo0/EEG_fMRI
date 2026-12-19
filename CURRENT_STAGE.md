# Current Stage and Authorization Record

Status: **single authoritative stage/authorization record** for `codex/t0-transfer`.
It is intentionally conservative: if this file, an older prompt, a historical
document, or a script conflicts about authorization, **stop and report the
conflict**; do not infer permission from an old file, script or implicit
interpretation. **An explicit researcher-authorized stage transition may update
this file before execution** (as recorded below for P4-S0); ambiguous,
historical or implicit instructions never authorize a transition.

Last updated for **P5-B0-R evaluation implementation fidelity repair COMPLETE
— bounded audit/repair/verification done; STOP after P5-B0-R** starting from
verified commit `af16587e8f70dc742478d01e3abf821f17e0bfba` on
`codex/t0-transfer` (draft PR #3), after provisionally accepted P5-B0. P5-A is
accepted in principle; P4-S0 remains accepted NO-GO under current
authorization; all previous qualification decisions, receipts, R0
documentation safeguards and historical artifacts remain preserved. **Locked-
test and development access remain prohibited; P5-B1 is not authorized or
executed, production P5-B1 authorization/allowlist files are not installed, and
no scientific outcome scoring is authorized.**

## Current verified state

- **P1–P3 COMPLETE** — same-cohort discovery evidence on existing verified
  NeuroBOLT training-role caches; public artifacts under
  `pilot/transfer/p1/`, `pilot/transfer/p2/`, `pilot/transfer/p3/`.
- **P4-B0 COMPLETE** — B360 discovery-cohort bridge on existing verified
  training-role caches; public artifacts under `pilot/transfer/p4/`.
- **P4-B1 BLOCKED** — original `BLOCKED_ELIGIBILITY_GATE` preserved;
  NATVIEW acquisition/qualification evidence under `pilot/transfer/p4/`.
- **P4-R COMPLETE** — independent CPU-only audit found NATVIEW infeasible under
  tested gates (`INFEASIBLE_UNDER_FROZEN_ELIGIBILITY`); original NATVIEW NO-GO
  preserved and must not be rerun. Reviewer qualifications recorded in
  `pilot/transfer/p4/alternative/` (boundary residual not proof of physical
  EEG–BOLD misalignment; 3.358 s margin not independent proof of complete
  resampling-edge safety; whole-recording vs block-local grids may differ;
  montage infeasibility applies only to the three tested candidates; changed
  montage requires matched discovery bridge even with contiguous support).
- **R0 COMPLETE & ACCEPTED** — repository scope/navigation/instruction
  consolidation; see `docs/R0_VERIFICATION_REPORT.md`.
- **P4-S0 COMPLETE — METADATA/SOURCE QUALIFICATION ONLY; DECISION `NO-GO`.**
  Public-safe deliverables under `pilot/transfer/p4/alternative/`. Findings:
  ds006040 v1.0.2 nominal 28 participants with paired EO/EC rest and fMRIPrep
  BOLD, but actual technical eligibility is `UNKNOWN` from metadata alone
  (montage, rest trigger/volume parity, dummy provenance, strict timing/edges,
  ≥120 contiguous support, target geometry all unverified); exact B1440/N3
  is `FAILED` arithmetically; read-only ACM MM committed docs establish prior
  exposure of 16/28 participants (8 development + 8 prospective qualification)
  and record 12 sealed/unavailable participants, so the ≥20 eligible / ≥10
  untouched evaluation gate is not met under current authorization. Minimal
  acquisition plan (Q0/Q1) is proposal-only; **no dataset files were acquired,
  no GPU/features/fits/roles/outcomes executed and no new checkpoints made.**
  `P4S0_SCIENTIFIC_DECISION.md` recommends NO-GO and stop. P4-R reviewer
  qualifications are recorded without changing P4-R/P4-B1 receipts or NATVIEW
  verdict. **P4-S0 NO-GO is accepted under current authorization.**
- **P5-A COMPLETE — CONFIRMATORY VALIDATION STRATEGY AND PROTOCOL AUDIT ONLY;
  PREPARATION/READ-ONLY AUDIT.** Public-safe deliverables under
  `pilot/transfer/p5/`:
  `P5A_VALIDATION_STRATEGY.md`, `P5A_LOCKED_TEST_EXPOSURE_AUDIT.md`,
  `P5A_PROPOSED_INTERNAL_PROTOCOL.md`, `P5A_STATISTICAL_ANALYSIS_PLAN.md`,
  `P5A_EXTERNAL_ROLE_FEASIBILITY.md`, `P5A_RESOURCE_PLAN.md`,
  `P5A_VERIFICATION_REPORT.md`, `P5A_SCIENTIFIC_DECISION.md`, plus static
  verifier `p5a_verify.py`. Findings: NeuroBOLT roles are immutable/disjoint
  (12 training/15 scans; 5 exposed development/6 scans; 5 locked-test/8 scans);
  no authorized/recorded prior experiment accessed locked-test outcomes
  (documentation-only negative limitation recorded); feature/target contracts
  reproducible with pinned official sources/checkpoints and fresh receipts;
  five-participant internal protocol proposed (B=1440 primary, B=720 supporting,
  Arm A selected-alpha, Arm C-fixed rho=.01, 768 outer/1,152 Arm-A inner fits)
  but n=5 exact sign-flip min one-sided p=.03125/two-sided p=.0625, bootstrap
  only 126 distinct resamples, low power, no external-cohort/adequate-power
  claim. ds006040 conditional role audit: 16/28 exposed vs 12 sealed,
  deterministic/nonrandom selection, no committed continuing ACM MM scientific
  need established but release/policy authorization not granted; P4-S0 verifier
  limitation documented. Recommendation: separate authorization for bounded
  one-shot P5-B locked-test internal confirmation (caps ≤1 GB transfer, ≤5 GiB
  storage, ≤8 CPU-core-h, ≤0.5 A6000 GPU-h, 0 new checkpoints/training), or
  discovery-only fallback; no P5-B execution authorized. P5-A used zero dataset
  payload/access, GPU/Slurm, extraction, role release, fitting/scoring/new
  checkpoints; P4-S0 NO-GO and all prior receipts preserved.
- **P5-B0 COMPLETE — CONFIRMATORY IMPLEMENTATION, SYNTHETIC/REGRESSION
  VERIFICATION, TRAINING-ONLY FITTING AND INDEPENDENT REFITTING VERIFICATION;
  STOP AFTER P5-B0.** Public-safe deliverables under `pilot/transfer/p5/`:
  `P5B0_CONFIG.json`, `P5B0_EVALUATION_CONFIG.json`,
  `P5B0_SOURCE_AUDIT.md`, `P5B0_FROZEN_PROTOCOL.md`, `p5b0_config.py`,
  `p5b0_guard.py`, `p5b0_common.py`, `p5b0_sampling.py`, `p5b0_fitting.py`,
  `p5b0_statistics.py`, separated stage modules
  `p5b0_stage_a_training.py`, `p5b0_stage_b_independent_verify.py`,
  `p5b0_stage_c_test_qualification.py`, `p5b0_stage_d_prediction.py`,
  `p5b0_stage_e_scoring.py`, `p5b0_verify.py`, `test_p5b0.py`,
  `P5B0_TRAINING_EXECUTION_RECEIPT.json`,
  `P5B0_IMPLEMENTATION_VERIFICATION.md`, `P5B0_INDEPENDENT_REFIT_REPORT.md`,
  `P5B0_RESOURCE_LEDGER.md`, `P5B0_EVALUATION_FREEZE.md`,
  `P5B0_SCIENTIFIC_DECISION.md`. Verified P5-A protocol/SAP unchanged:
  primary B1440 N=3/9 band-power vs frozen pretrained CBraMod, four discovery
  training universes, 12 BIBD draws, full-support placement, Arm A matched
  participant-grouped selected alpha, common-reference NMSE; supporting B720
  and Arm C-fixed rho=0.01 controls preserved. Fresh final readiness receipt
  `67a88193…03c57d`; Stage A training-only fit `run_04` completed exact 768
  outer configurations / 1,152 Arm-A inner partitions on only the verified
  12-participant/15-scan training role, archived private artifacts and emitted
  public aggregate receipt (SHA-256 `8ffde696…da0b9b0`, 768 artifacts,
  `272,956,416` artifact bytes, private fit manifest SHA-256
  `ec83c7dc…667e6d`). Independent Stage B `run_04` PASS with 0 failures across
  768 outer sklearn Ridge refits/1,152 inner partitions/384 curves (all
  differences far below predeclared tolerances; report SHA-256
  `450cc92a…a74acbf7`); earlier failed precision attempt `run_03` and all
  superseded fit attempts preserved in private root and repair ledger; no
  tolerance/protocol change. CPU-only caps satisfied (conservative ≤1.45
  allocated-equivalent core-h ≤8; final retained private storage
  `829,421,413` B ≤5,000,000,000 B across preserved attempts); zero GPU,
  transfer, new checkpoints or neural training. Future Stage C/D/E implemented
  and synthetic-fixture-tested only, failing closed without valid future
  P5-B1 authorization/readiness/private allowlist; no production P5-B1
  authorization files installed. No locked-test/development NeuroBOLT payload
  or private test manifest accessed; no scientific test outcome exists;
  P5-B1 remains NOT AUTHORIZED/NOT EXECUTED. P5-A accepted in principle and
  P4-S0 NO-GO remain preserved.
- **P5-B0-R COMPLETE — BOUNDED EVALUATION IMPLEMENTATION FIDELITY AUDIT,
  REPAIR AND SYNTHETIC/ADVERSARIAL VERIFICATION; STOP AFTER P5-B0-R.** Starting
  from P5-B0 commit `af16587…`; provisionally accepted P5-B0 training-only
  fitting/independent refitting and all successful/failed attempts, original
  receipts, frozen scientific design and private artifacts were preserved (no
  768-fit rerun). All four reviewer findings were independently confirmed:
  original Stage C decoded/packaged targets before Stage D; Stage C depended
  on external `data_loader` with incomplete production extraction; Stage D
  defaulted to stale `run_01` rather than accepted `run_04`; guard trusted
  declared hash agreement/PASS flags without underlying provenance. Repaired
  under `pilot/transfer/p5/` with new superseding
  `P5B0R_EVALUATION_CONFIG.json`, `p5b0r_provenance.py`,
  `p5b1_production_loader.py`, updated `p5b0_guard.py`, `p5b0_statistics.py`,
  `p5b0_stage_c_test_qualification.py`, `p5b0_stage_d_prediction.py`,
  `p5b0_stage_e_scoring.py`, `test_p5b0.py`, new `test_p5b0r.py`, six
  `P5B0R_*.md` deliverables and `P5B0R_EVALUATION_CODE_HASHES.json`
  (`P5B0R_EVALUATION_CONFIG.json` SHA-256 `055adc75…c7698`). Stage C is
  EEG-only and never reads/decodes/archives targets; production loader verifies
  pinned release/CBraMod source revisions, object checksums, 26 channels, units,
  R149 event-preserving 250→200 Hz resampling, 0.5-Hz high-pass,
  inclusive-endpoint 3201-sample centering, Welch bands/flattening, official
  CBraMod checkpoint/CPU eval/inference-mode `/100` scaling/800-d pooling,
  567-frame indices/501 support and release-direct target ROI order/QA
  (production EEGLAB format path tested with synthetic checksum-bound fixtures
  and MNE parser boundary mock; synthetic raw fixture adapter restricted to
  synthetic temp fixtures). Stage D resolves accepted `run_04` only through
  verified accepted receipt/fit-manifest/independent-report/reference-variance/
  artifact hashes and exact target-free feature schema; Stage E verifies the
  complete prediction manifest/file/hash/coverage freeze before issuing a
  `PredictionFreezeToken`; target loader verifies source-object checksum before
  decoding target values and target QA, consumes exclusive private one-shot
  state blocking repeated scoring across output directories, records trace-
  derived actual order/exposure flags, stops without substitution/outcome
  exclusions on technical failure; complete SAP secondary metrics/rankings/
  descriptive/CI fields implemented without changing primary endpoint/
  classification. Final verification: 9 `py_compile` PASS; **23/23 synthetic/
  adversarial tests PASS** (8 preserved P5-B0 training tests + 15 new P5-B0-R
  tests) in `59.718 s`; read-only real run_04 provenance verification PASS
  (768/768 accepted artifact hashes/sizes exact; accepted public training
  receipt `8ffde696…da0b9b0`, fit manifest `ec83c7dc…667e6d`, independent
  report `450cc92a…a74acbf7`, reference variances `41c7d4b3…2991`, allocations
  `abde39d6…89`, original readiness `67a88193…03c57d` preserved);
  original P5-B0 evaluation config unchanged at `400edf6f…d08ee3` and
  superseding code/config hashes recorded separately. CPU-only repair/
  verification conservatively <0.15 additional allocated CPU-core-hours
  (≤2 cap); retained private storage `829,421,413` B unchanged (≤5,000,000,000
  B); zero GPU/transfer/checkpoints/neural training; no real locked-test/
  development source/feature/target/private test manifest opened; no real
  scientific outcome scored; production P5-B1 authorization/readiness/
  allowlist not created. Remaining blockers: separate explicit P5-B1
  authorization/readiness/private allowlist given v2 schemas and immutable-
  split reconciliation; authorized real production source/release-metadata
  paths; real EEGLAB parser/GPU-autocast parity proposal if required (no GPU
  job executed); explicit review of production budget-local training-role
  reference read path; one-shot governance/no-retuning. P5-A accepted in
  principle and P4-S0 NO-GO preserved.
- **P5-A COMPLETE & ACCEPTED IN PRINCIPLE** — confirmatory validation strategy
  and protocol audit only; deliverables under `pilot/transfer/p5/`; no
  execution was authorized by P5-A itself.
- **No independent external validation result exists.**
- **No locked/development NeuroBOLT data access is authorized.** Five
  development participants and five locked NeuroBOLT test participants/eight
  scans remain protected; do not open their signals, features, targets,
  predictions, outcomes or private manifests. Locked-test access remains
  prohibited; P5-B1 is not authorized or executed and requires a separate
  explicit reviewer authorization and fresh P5-B1 readiness/allowlist chain.
- **ACM MM is a separate branch/worktree/research scope** (`codex/acmmm-mm11`,
  `.work/acmmm-mm11`, read-only from this branch); do not modify ACM MM files,
  branches, shared environments, active jobs, private caches/outcomes or
  sealed manifests.

## P5-B0 authorization completed (no new experiment authorized now)

The bounded P5-B0 training-only scope below was completed and is now closed;
it is preserved as the scope record, not an active authorization for further
experiment execution. P5-B0-R bounded evaluation audit/repair/verification is
also complete and closed. The final authorized P5-B0-R action was verification,
public-safe documentation and commit/push of deliverables. No locked-test or
development access, P5-B1 execution or further experiment is authorized now.

- Read-only source-level implementation audit of actual P0/P3 source paths,
  feature/target contracts, Ridge primitives, allocation algorithms, seed
  serialization, scoring and independent replay code; record discrepancies
  and stop if resolution would change the scientific protocol.
- Implement dedicated P5-B0 code/config/tests/docs under `pilot/transfer/p5/`
  with separated stages: A training-only readiness/fitting; B independent
  training-only verification; C future locked-test technical qualification/
  feature extraction (synthetic-only, fail-closed); D future prediction
  generation using frozen fitted artifacts (synthetic-only, fail-closed);
  E future one-shot target decoding/scoring/statistics (synthetic-only,
  fail-closed); dedicated stage-specific role guard and private run directory.
- Synthetic/regression verification including deliberately invalid fail-closed
  fixtures; independently refit all 768 outer configurations using a separate
  reference implementation; reconstruct allocations/inner partitions/selection
  curves/scalers/coefficients/effective df/predictions with predeclared
  tolerances; training-only execution using only existing verified training-
  role caches (12 participants/15 scans) after cache/feature/target/role/
  source hash checks; archive required private artifacts and hashes.
- Prepare exact future P5-B1 evaluation protocol/config/authorization
  requirements; update MEMORY/CURRENT_STAGE/TRANSFER_PROGRESS and registries;
  public-safe aggregate receipts/docs only; commit/push on `codex/t0-transfer`
  only. CPU-only ≤8 allocated CPU-core-hours, peak private storage
  ≤5,000,000,000 B.

## Not authorized now (and unchanged historical prohibitions)

- Any locked or development NeuroBOLT signal/feature/target/prediction/outcome/
  private-manifest access; no role release, locked-test access, P5-B1 execution
  or locked-test outcome scoring/extraction/publication without a separate
  explicit reviewer authorization and fresh readiness/allowlist chain; no
  unlocking existing historical guards.
- Any ds006040 or ds003768 acquisition/transfer/access, release/inspection of
  the 12 sealed ds006040 participants or private ACM MM data/caches/outcomes/
  sealed manifests; no provider payload acquisition.
- GPU/Slurm jobs, new data transfer, new checkpoints, neural training/
  fine-tuning, additional representations/architectures/budgets/hypotheses or
  adaptive analyses; no modification to historical guards to globally permit
  test access; no modification to existing private run directories/caches/
  checkpoints/raw data.
- Rerunning NATVIEW or any P4-B2/P4-B3/revised external experiment or matched
  bridge; modifying ACM MM artifacts, `main`, other branches, shared
  environments, active jobs or historical experiment artifacts.
- Deleting/relocating historical executable scripts/configs/tests/results/
  receipts, rewriting history, force-pushing, destructive cleanup or branch
  deletion.
- Treating an untested central hypothesis as scientifically rejected, or
  treating technical dataset incompatibility as scientific falsification.

## Active scripts/dependencies and evidence

Use [docs/SCRIPT_REGISTRY.md](docs/SCRIPT_REGISTRY.md) and
[docs/EVIDENCE_REGISTRY.md](docs/EVIDENCE_REGISTRY.md). Active primary
evidence is P1–P3 and P4-B0; P5-B0 is a completed training-only
implementation/freeze with no locked-test outcome and P5-B1 remains proposed/
not authorized. Shared verified dependencies are the P0/P3/T1
common feature/target/role contracts and existing verified caches/checkpoints
documented there. Historical scripts/launchers are indexed in
[docs/LEGACY_INDEX.md](docs/LEGACY_INDEX.md) and must not be launched without
new authorization. Mandatory source-fidelity, verification, privacy and
evaluation-isolation rules remain in [AGENTS.md](AGENTS.md),
[pilot/SELF_AUDIT_PROTOCOL.md](pilot/SELF_AUDIT_PROTOCOL.md),
[pilot/BASELINE_FIDELITY_GATE.md](pilot/BASELINE_FIDELITY_GATE.md), and
[docs/CROSS_PROJECT_BOUNDARY.md](docs/CROSS_PROJECT_BOUNDARY.md).

## Exact next action

**STOP after P5-B0-R.** P5-B0-R evaluation audit/repair, synthetic/adversarial
verification, accepted-artifact preservation checks and public-safe
deliverable finalization are complete; read
[`pilot/transfer/p5/P5B0R_READINESS_DECISION.md`](pilot/transfer/p5/P5B0R_READINESS_DECISION.md)
and the linked P5B0R reports/code-hash ledger. Locked-test/development access
and scientific outcome scoring remain prohibited; do not create production
P5-B1 authorization/readiness/private allowlist files, execute P5-B1, release
roles, acquire ds006040/ds003768 payloads, run GPU/neural training/external
experiments or silently rerun/replace after target exposure. Await separate
explicit reviewer authorization for any future locked-test access or P5-B1,
addressing the remaining production-readiness blockers in
`P5B0R_READINESS_DECISION.md`.
