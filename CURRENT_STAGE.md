# Current Stage and Authorization Record

Status: **single authoritative stage/authorization record** for `codex/t0-transfer`.
It is intentionally conservative: if this file, an older prompt, a historical
document, or a script conflicts about authorization, **stop and report the
conflict**; do not infer permission from an old file, script or implicit
interpretation. **An explicit researcher-authorized stage transition may update
this file before execution** (as recorded below for P4-S0); ambiguous,
historical or implicit instructions never authorize a transition.

Last updated after **P4-S0 metadata/source qualification only** on verified
starting commit `a0faa51a2303009bf512be8d457e079b0d68ecbd` (R0 accepted).
R0 documentation safeguards and all historical artifacts remain preserved.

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
  verdict.
- **No independent external validation result exists.**
- **No locked/development NeuroBOLT data access is authorized.** Five
  NeuroBOLT test participants/eight scans remain locked.
- **ACM MM is a separate branch/worktree/research scope** (`codex/acmmm-mm11`,
  `.work/acmmm-mm11`, read-only from this branch); do not modify ACM MM files,
  branches, shared environments, active jobs, private caches/outcomes or
  sealed manifests.

## What is authorized now

**P4-S0 is complete and stops here. No acquisition or experiment is authorized
now.** Only reviewed public-safe documentation/commit maintenance and explicit
response to a new reviewer authorization are permitted. Do not acquire ds006040
or ds003768 files, open sealed/exposed ACM MM participants as an ICME pool,
execute features/targets/roles/fits/outcomes, or begin a matched bridge/revised
external test without a new explicit scoped authorization. The P4-S0 Stage
authorized only the metadata/source inspection already completed:

- Read official publication/source documentation, pinned BIDS metadata and
  provider file manifests/object HEAD-style availability, source/preprocessing
  code, derivative documentation; bounded metadata-only comparison against
  ds003768.
- Inspect ACM MM **public-safe committed documentation only** read-only for
  prior ds006040 exposure/reserved roles; do not open private ACM MM data,
  caches, outcomes or sealed manifests.
- Write public-safe P4-S0 deliverables, update scoped documentation/registries,
  run lightweight CPU-only static verification, and commit/push on
  `codex/t0-transfer` only.

## Not authorized (unchanged; includes P4-S0 prohibitions)

- Any dataset acquisition/transfer, raw/signal/BOLD/derivative file download,
  or opening actual participant data; acquisition plan is proposal-only.
- GPU/Slurm jobs, feature or target extraction, model training/fine-tuning,
  new checkpoints, role assignment, fitting, outcome scoring or expensive
  regression suites; no new cohort execution.
- Rerunning NATVIEW or any P4-B2/P4-B3/revised external experiment.
- Accessing NeuroBOLT development/locked signals or private ACM MM data/
  caches/outcomes/sealed manifests; modifying ACM MM artifacts, `main`, other
  branches, shared environments, active jobs, existing private run
  directories, caches, checkpoints or raw data.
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

P4-S0 is complete and its verified public-safe artifacts are committed/pushed
on `codex/t0-transfer`; **STOP after P4-S0**. Do not begin ds006040/ds003768
acquisition, feature/target extraction, role assignment, fitting, outcome
scoring, a matched NeuroBOLT bridge or any revised external experiment. Await
separate explicit reviewer authorization addressing cross-project
exposure/independence, bounded Q0/Q1 qualification resources, and all fresh
gates described in
`pilot/transfer/p4/alternative/P4S0_SCIENTIFIC_DECISION.md`.
