# Current Stage and Authorization Record

Status: **single authoritative stage/authorization record** for `codex/t0-transfer`.
It is intentionally conservative: if this file, an older prompt, a historical
document, or a script conflicts about authorization, **stop and report the
conflict**; do not infer permission from an old file, script or implicit
interpretation. **An explicit researcher-authorized stage transition may update
this file before execution** (as recorded below for P4-S0); ambiguous,
historical or implicit instructions never authorize a transition.

Last updated after **P5-A confirmatory validation strategy and protocol audit
only** starting from verified commit
`6caa52f7842ea94cab95b9e2896034e0ed773e93` on `codex/t0-transfer` (draft PR
#3). P4-S0 is accepted as a NO-GO under current authorization; all previous
qualification decisions, receipts, R0 documentation safeguards and historical
artifacts remain preserved.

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
- **No independent external validation result exists.**
- **No locked/development NeuroBOLT data access is authorized.** Five
  development participants and five locked NeuroBOLT test participants/eight
  scans remain protected; do not open their signals, features, targets,
  predictions, outcomes or private manifests.
- **ACM MM is a separate branch/worktree/research scope** (`codex/acmmm-mm11`,
  `.work/acmmm-mm11`, read-only from this branch); do not modify ACM MM files,
  branches, shared environments, active jobs, private caches/outcomes or
  sealed manifests.

## What is authorized now

**P5-A is complete and stops here. No acquisition or experiment is authorized
now.** Only reviewed public-safe documentation/commit maintenance and explicit
response to a new reviewer authorization are permitted. Do not execute P5-B
internal locked-test confirmation, release locked/development roles, access
ds006040/ds003768 payloads or sealed participants, run extraction/fitting/
scoring/GPU/Slurm jobs, or modify ACM MM/main/shared environments/private runs
without a new explicit scoped authorization. The P5-A stage authorized only the
completed read-only preparation/audit summarized above.

## Not authorized (unchanged; includes P5-A/P5-B prohibitions)

- Any locked or development NeuroBOLT signal/feature/target/prediction/outcome/
  private-manifest access; no role release, test-set access or outcome scoring.
- Any ds006040 or ds003768 acquisition/transfer, release/access/inspection of
  the 12 sealed ds006040 participants or private ACM MM data/caches/outcomes/
  sealed manifests; no provider payload acquisition.
- Feature/target extraction, model training/fine-tuning, new checkpoints,
  fitting, outcome scoring, GPU/Slurm jobs, role assignment or expensive
  regression suites; no execution of internal confirmation, external
  validation or matched bridge.
- Rerunning NATVIEW or any P4-B2/P4-B3/revised external experiment; modifying
  ACM MM artifacts, `main`, other branches, shared environments, active jobs,
  existing private run directories, caches, checkpoints or raw data.
- Deleting/relocating historical executable scripts/configs/tests/results/
  receipts, rewriting history, force-pushing, destructive cleanup or branch
  deletion.
- Treating an untested central hypothesis as scientifically rejected, or
  treating technical dataset incompatibility as scientific falsification.

## Active scripts/dependencies and evidence

Use [docs/SCRIPT_REGISTRY.md](docs/SCRIPT_REGISTRY.md) and
[docs/EVIDENCE_REGISTRY.md](docs/EVIDENCE_REGISTRY.md). Active primary
evidence is P1–P3 and P4-B0; shared verified dependencies are the P0/P3/T1
common feature/target/role contracts and existing verified caches/checkpoints
documented there. Historical scripts/launchers are indexed in
[docs/LEGACY_INDEX.md](docs/LEGACY_INDEX.md) and must not be launched without
new authorization. Mandatory source-fidelity, verification, privacy and
evaluation-isolation rules remain in [AGENTS.md](AGENTS.md),
[pilot/SELF_AUDIT_PROTOCOL.md](pilot/SELF_AUDIT_PROTOCOL.md),
[pilot/BASELINE_FIDELITY_GATE.md](pilot/BASELINE_FIDELITY_GATE.md), and
[docs/CROSS_PROJECT_BOUNDARY.md](docs/CROSS_PROJECT_BOUNDARY.md).

## Exact next action

P5-A is complete and its verified public-safe artifacts are committed/pushed
on `codex/t0-transfer`; **STOP after P5-A**. Await separate explicit reviewer
authorization for the proposed bounded one-shot P5-B locked-test internal
confirmation (5 locked-test participants/8 scans only; caps in
`pilot/transfer/p5/P5A_VALIDATION_STRATEGY.md` / `P5A_RESOURCE_PLAN.md`;
no development access, no ds006040/ds003768 payloads/sealed participants, no
ACM MM changes, no new checkpoints/training) or another specified protocol.
Do not execute internal confirmation, external validation or any experiment
automatically.
