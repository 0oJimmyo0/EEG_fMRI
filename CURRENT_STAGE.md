# Current Stage and Authorization Record

Status: **single authoritative stage/authorization record** for `codex/t0-transfer`.
It is intentionally conservative: if this file, an older prompt, a historical
document, or a script conflicts about authorization, **stop and report the
conflict**; do not infer permission from an old file or script.

Last consolidated by R0 from verified remote HEAD
`f68abd2242d7d19ff0915477fd9bcff1cf015cc1`. R0 is documentation-only and does
not expand any research permission.

## Current verified state

- **P1–P3 COMPLETE** — same-cohort discovery evidence on existing verified
  NeuroBOLT training-role caches; public artifacts under
  `pilot/transfer/p1/`, `pilot/transfer/p2/`, `pilot/transfer/p3/`.
- **P4-B0 COMPLETE** — B360 discovery-cohort bridge on existing verified
  training-role caches; public artifacts under `pilot/transfer/p4/`.
- **P4-B1 BLOCKED** — original `BLOCKED_ELIGIBILITY_GATE` preserved;
  NATVIEW acquisition/qualification evidence under `pilot/transfer/p4/`
  (`P4B_B1_QUALIFICATION_RECEIPT.json`, `P4B_TECHNICAL_QUALIFICATION_REPORT.md`).
- **P4-R COMPLETE** — independent CPU-only audit and feasibility recovery;
  NATVIEW infeasible under tested gates (`INFEASIBLE_UNDER_FROZEN_ELIGIBILITY`;
  standard 10–20 19-channel single-run participants 12/22, strict timing
  3/22, joint 1/22; contiguous 120-frame joint 0/22; minimum 20 eligible /
  10 evaluation not met). Public artifacts under `pilot/transfer/p4/recovery/`.
- **P4-S0 PROPOSED, NOT AUTHORIZED** — separately authorized alternative-cohort
  pre-outcome qualification is a proposal only (`P4R_PROPOSED_PROTOCOL.md`,
  `P4R_SCIENTIFIC_DECISION.md`); do not begin, acquire data, or substitute a
  cohort.
- **No independent external validation result exists.**
- **No locked/development NeuroBOLT data access is authorized.** Five
  NeuroBOLT test participants/eight scans remain locked; development/test
  access remains closed unless a future prompt explicitly grants a scoped,
  audited permission. ACM MM reserved/sealed data remain closed here.
- **ACM MM is a separate branch/worktree/research scope** (`codex/acmmm-mm11`,
  `.work/acmmm-mm11`, read-only from this branch); see
  [docs/CROSS_PROJECT_BOUNDARY.md](docs/CROSS_PROJECT_BOUNDARY.md). Do not
  modify ACM MM files, branches, shared environments, active jobs or its data.

## What is authorized now

For R0: documentation, indexing, instruction cleanup, lightweight CPU-only
static/reference/hash checks, and public-safe commits/pushes on
`codex/t0-transfer` only. No experiment execution is authorized during R0.
After R0: stop and await a new explicit researcher authorization for any next
stage (including P4-S0 or another protocol). No automatic progression.

## Not authorized

- Executing P4-S0, any alternative-cohort qualification, NATVIEW re-acquisition
  or revised external experiment, P4-B2/P4-B3 fitting or outcome scoring.
- New data transfers/acquisition, cohort substitution, GPU/Slurm jobs, feature
  or target extraction, model training/fine-tuning, new checkpoints, locked
  evaluation, or expensive regression suites.
- Accessing NeuroBOLT development/locked signals or ACM MM sealed/reserved
  data; modifying ACM MM artifacts; modifying `main`, other branches, shared
  environments, active jobs, existing private run directories, caches,
  checkpoints or raw data.
- Deleting/relocating historical executable scripts/configs/tests/results/
  receipts, rewriting history, force-pushing, destructive cleanup or branch
  deletion. Physical relocation requires a separately approved migration
  proposal (see `docs/LEGACY_INDEX.md`).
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

Stop after R0. Await explicit reviewer authorization for the proposed P4-S0
alternative-cohort pre-outcome qualification or another separately specified
protocol. Do not begin P4-S0 or any experiment automatically.
