# Optional Physical Cleanup Proposal (Not Approved, Not Executed)

Status: **PROPOSAL ONLY** for separate reviewer approval. R0 does not delete or
relocate any historical executable script, config, test, result, receipt or
launcher. **Recommended default: execute no physical relocation**; keep all
preserved files at their current paths and use the R0 indexes for navigation.
This file satisfies the requirement for an exact migration proposal if future
documentation-only cleanup is desired.

## 1. Hard exclusions (must never be relocated under this proposal)

- Any executable script, config, test, `.sbatch`, patch, result JSON, receipt,
  checkpoint/private path, evidence log/PNG or sealed contract file.
- Contract-critical historical paths dynamically imported/imported by active
  workflows or receipts: `pilot/protocol.py`, `pilot/transfer/t1/{core,data,
  archive}.py`, `pilot/p0/{config.json,feature_registry.py,guard.py,metrics.py,
  run_baselines.py,verify_results.py,seal_correction_v9.py}`,
  `pilot/extract.py`, `pilot/stage_c/{audit,features}.py`,
  `pilot/stage_d/tokens.py`, `pilot/icme/extract_frozen.py`,
  `pilot/cbramod/model.py`, `pilot/transfer/d1/{common,cache,classical}.py`,
  and all `pilot/transfer/p1,p2,p3,p4/**` scripts/configs/receipts.
- Mandatory active instructions/protocols: `AGENTS.md`,
  `PROJECT_SCOPE.md`, `CURRENT_STAGE.md`, `README.md`, `MEMORY.md`,
  `pilot/SELF_AUDIT_PROTOCOL.md`, `pilot/BASELINE_FIDELITY_GATE.md`.

## 2. Optional documentation-only archive move (requires separate approval)

If the reviewer explicitly wants physical separation of old planning/prompt
instructions from active protocols, the safe candidate set is **Markdown
instruction/prompt files only**, with deterministic path mapping
`<source> -> docs/history/legacy_instructions/<source>`:

- `PROJECT_PLAN.md`
- `FAST_TRACK.md`
- `pilot/BASELINE_FIRST_WORKFLOW.md`
- `pilot/BASELINE_REPLICATION_PROMPT.md`
- `pilot/CBRAMOD_BASELINE_PLAN.md`
- `pilot/NEUROBOLT_SCALING_PLAN.md`
- `pilot/STAGE_E_PLAN.md`
- `pilot/UNEBOLT_PILOT_PROMPT.md`
- `pilot/ICME_EXECUTION_SPEC.md`
- `pilot/ICME_EXPERIMENT_PLAN.md`
- `pilot/ICME_INNOVATION_CANDIDATES.md`
- `pilot/ICME_PAPER_READINESS_GATE.md`
- `pilot/ICME_PILOT_PROMPT.md`
- `pilot/ICME_POSITIONING.md`
- `pilot/ICME_POST_PILOT_PLAN.md`
- `pilot/ICME_PRIMARY_COHORT_PLAN.md`
- `pilot/ICME_VERIFIED_EXECUTION_PROMPT.md`
- `pilot/ICML_PRIVILEGED_FMRI_EXECUTION_PLAN.md`
- `pilot/ICML_RESEARCH_POSITIONING.md`
- `pilot/ICML_RESEARCH_QUESTIONS.md`
- `pilot/ICML_S1_DIAGNOSTIC_PLAN.md`
- `pilot/ACMMM_POSITIONING.md`
- `pilot/PUBLICATION_ROADMAP.md`

Exclude historical evidence reports (e.g. `ROUND*.md`, `BASELINE_*_REPORT.md`,
`F0_*`, `F1_*`, P1–P4 reports/receipts) and all mandatory/current files from
this move. No scripts/results move even if old. The R0 historical snapshots
under `docs/history/*_PRE_R0.md` stay in place.

## 3. Dependency and reference updates required before such a move

1. Rewrite Markdown links in every tracked file referencing each moved source
   path (including historical docs and new R0 docs); use `git grep -n` against
   both path and basename before/after. Do not rewrite relative links blindly
   to an incorrect depth (`../` depth changes from `pilot/` to
   `docs/history/legacy_instructions/pilot/`).
2. Update `docs/SCRIPT_REGISTRY.md`, `docs/LEGACY_INDEX.md`,
   `docs/RESEARCH_HISTORY.md`, `docs/EVIDENCE_REGISTRY.md`,
   `docs/CROSS_PROJECT_BOUNDARY.md`, `README.md`, `MEMORY.md`,
   `CURRENT_STAGE.md`, `pilot/transfer/TRANSFER_PROGRESS.md` and
   `pilot/EXPERIMENT_ARTIFACT_INDEX.md` references.
3. Verify no Python/shell/config/receipt/seal references any moved filename
   (current grep indicates only Markdown references, but prove before moving).
   Any accidental code/receipt reference cancels the move for that file.

## 4. Reproduction and receipt implications

- Expected: **zero** executable/receipt implications if hard-excluded files are
  untouched; Git history preserves original commits; moved historical docs
  keep content byte-identical apart from path/link metadata only if approved.
- Historical reproduction commands inside moved docs still reference original
  script paths; scripts stay at original locations, so commands remain
  historically accurate; add a header note that moved docs are non-authoritative.
- No experimental result, receipt, hash manifest or private data is rewritten;
  retain before/after hashes for all 463 original tracked files and verify only
  approved moved docs show path renames.

## 5. Verification requirements for a future approved move

- `git diff --name-status` contains only approved Markdown renames/edits; all
  hard-excluded scripts/configs/receipts/results have identical blob hashes to
  R0-start/current.
- Bounded link checker resolves all Markdown links in `README.md`,
  `CURRENT_STAGE.md`, `PROJECT_SCOPE.md`, `docs/**`, and moved docs (relative
  links exist at new depth).
- `git grep` proves no executable/config/receipt references moved paths;
  current P1–P4/P4-R public artifact hashes and private run trees untouched.
- No private data/IDs/credentials/secrets introduced; commit/push only on
  `codex/t0-transfer`; verify remote/PR #3. No experiment execution required.

## 6. Rollback procedure

- Prior to push: `git restore --staged --worktree <paths>` only for the
  uncommitted move; or simplest `git reset --hard <pre-move-commit>` is
  **not** allowed by repository policy—instead manually reverse the approved
  Markdown moves/reference edits by `git checkout <pre-move-commit> -- <paths>`
  and remove only newly created archive dirs via non-destructive targeted
  `rmdir` after verifying empty; never `git clean`/force reset.
- After push: create a new forward revert commit restoring the exact moved
  Markdown paths and reference edits (`git revert <move-commit>` or checkout
  original blobs into place then commit); no history rewrite/force-push.
- Rollback must re-run the same verification checks and preserve all
  historical scripts/configs/receipts byte-identically.

## 7. Recommendation

Do **not** execute physical relocation during R0 or before P4-S0 reviewer
decision. The current in-place labeling/indexing already fixes navigation and
conflicting-instruction risk without any receipt/reference churn.
