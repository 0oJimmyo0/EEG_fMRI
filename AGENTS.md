# EEG-fMRI repository execution rules

## Mandatory skill activation

Use $source-driven-development throughout implementation and
$verification-before-completion after every implementation task. Use
$systematic-debugging whenever a verification check fails or experimental
results deviate from expectations.

Every implementation must be verified against the approved research plan and
official reference implementation. Do not silently modify experimental
methodology or proceed to subsequent tasks until the relevant verification
checks pass.

Never equate successful execution with methodological correctness.

Include these instructions explicitly in every future implementation and
experiment prompt. Read the corresponding installed skill instructions before
applying them; if a required skill is unavailable, report the blocker rather
than claiming it was used. Existing research permissions and audit gates
remain unchanged.

## Tiered startup reading and authorization conflict rule

Use tiered startup reading to avoid repeatedly loading the entire historical
archive:

1. **Every session (core current-state documents):**
   [CURRENT_STAGE.md](CURRENT_STAGE.md) — the single authoritative
   stage/authorization record — plus [PROJECT_SCOPE.md](PROJECT_SCOPE.md),
   [docs/CROSS_PROJECT_BOUNDARY.md](docs/CROSS_PROJECT_BOUNDARY.md) and the
   current task prompt. **An explicit researcher-authorized stage transition
   may update CURRENT_STAGE.md before execution**; ambiguous, historical or
   implicit instructions never authorize a transition. If CURRENT_STAGE.md,
   a prompt, historical document or script conflicts, **stop and report the
   conflict**; do not infer permission or choose the more permissive reading.
2. **For implementation/experiment/verification work (mandatory
   audit/skill/protocol documents):** read the installed skills under
   `.agents/skills/`, [pilot/SELF_AUDIT_PROTOCOL.md](pilot/SELF_AUDIT_PROTOCOL.md)
   and [pilot/BASELINE_FIDELITY_GATE.md](pilot/BASELINE_FIDELITY_GATE.md);
   their source-fidelity, fresh-receipt, verification, privacy and
   evaluation-isolation requirements remain mandatory (historical stage-status
   lines in them do not expand authorization beyond CURRENT_STAGE.md).
3. **On demand (relevant sections only):** [README.md](README.md),
   [MEMORY.md](MEMORY.md), [docs/SCRIPT_REGISTRY.md](docs/SCRIPT_REGISTRY.md),
   [docs/LEGACY_INDEX.md](docs/LEGACY_INDEX.md),
   [docs/EVIDENCE_REGISTRY.md](docs/EVIDENCE_REGISTRY.md),
   [docs/RESEARCH_HISTORY.md](docs/RESEARCH_HISTORY.md) and active protocol/
   verification reports for the task. `FAST_TRACK.md`, `PROJECT_PLAN.md`,
   `pilot/ICME_*`, `pilot/ACMMM_*` and other pre-R0 plans are **historical
   instruction documents** (see their labels/LEGACY_INDEX); do not launch
   commands or acquire data from them without new explicit authorization.

## Core execution rules

- **Official README-first:** pin original paper-linked code, follow original
  setup, preprocessing, weights, training and inference as closely as
  authorized. Preserve clean upstream; document each necessary deviation;
  never silently replace official code. Keep exact official reproduction vs
  released-code/partial bridge vs project-matched adaptation labels distinct.
- **Fresh scoped audit receipts:** every change to executable code, config,
  dependency, checkpoint, data/feature manifest, source revision or evaluation
  rule invalidates affected prior receipts/results until re-verified. No
  training or acceptance with stale/missing receipts. Do not weaken guards to
  reproduce a split or bypass access restrictions.
- **Verify real values and leakage controls:** actual loaded tensor values,
  feature/model identity, source/target alignment, native parity, training
  steps, independent metrics, complete-scan evaluation and leakage controls.
  Regression-test each confirmed bug before fixing; preserve historical
  artifacts, failures, original receipts and repair ledgers; never fabricate
  PASS or coverage.
- **Authorization boundaries:** work only in the authorized worktree/branch
  and scope stated in CURRENT_STAGE.md and the task. Do not modify ACM MM,
  `main`, other branches, shared environments, active jobs, existing private
  run directories, caches, checkpoints or raw data. Do not delete/relocate
  historical scripts/configs/tests/results/receipts without separate explicit
  approval; no force-push, destructive reset, `git clean`, branch deletion or
  history rewriting.
- **Evaluation isolation and privacy:** keep locked NeuroBOLT test
  participants/eight scans and all development/locked data closed unless a
  future explicit scoped authorization permits access. Keep ACM MM sealed/
  reserved data and its artifacts isolated. Shared datasets, utilities and
  foundation models do not transfer research claims or evaluation permission
  across projects. Never commit participant identifiers, raw signals,
  individual predictions, private manifests/hashes, credentials, private
  storage paths or checkpoints; sync only public-safe verified artifacts.
- **Stop and report:** report blockers, exact deviations, audit coverage,
  resource usage, test outcomes and conflicts; stop at the stage boundary and
  do not begin the next stage automatically.
