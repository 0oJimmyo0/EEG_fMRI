# MM-1.0 recovery ledger

Date: 2026-12-13. Recovery was performed in the nested repository `eeg-fmri`, not the outer `EEGxPlore` workspace.

## Repository and worktree findings

- Repository root: `.../EEGxPlore/eeg-fmri` (remote URL is the public `0oJimmyo0/EEG_fMRI` repository).
- Main checkout: branch `main`, HEAD `253c8b349db27c80a8e598f292acf5ce0581cd1d`; it was dirty with pre-existing ICME files. No changes were made there.
- ACM MM worktree: `.work/acmmm-mm11`, branch `codex/acmmm-mm11`, HEAD/base `1b7f4653ca6fad117757b3a4f809affd3dfac753`.
- Remote main observed locally: `1023ebc5d2b58084c743725fa345293e25d35bcf`, matching the supplied historical reference. It contains no ACM MM documents at that revision.
- ACM MM branch had no new commit (`git reflog` shows branch creation/reset at the base); `acmmm/` was present as untracked work.
- Existing worktrees were listed and preserved: `acmmm-mm11`, `f0-1`, `f0-2`, `f1a`, `git-sync-f0`, and nested `project-skills`. No worktree was removed or modified.

## Paths inspected

- Repository roots and current Git state: outer workspace and nested `eeg-fmri` root.
- Existing ACM MM documentation: all files under `.work/acmmm-mm11/acmmm/`, including original MM-1.1 qualification and revised MM-1.1R audits/registries.
- Required project files: `AGENTS.md`, `README.md`, `PROJECT_PLAN.md`, `FAST_TRACK.md`, the requested `pilot/` positioning/workflow/audit reports, and F0.1 evidence. All requested paths existed in the worktree.
- Skills and pin file: `.agents/skills/{source-driven-development,verification-before-completion,systematic-debugging}/SKILL.md`, `skills-lock.json`.
- Git metadata: branches, worktrees, log, remotes and reflog.

## Recovered vs reconstructed

- **Recovered:** the entire untracked `acmmm/` tree already present in the isolated worktree: `README.md` and MM-1.1/MM-1.1R qualification, dataset/model matrices, source audits, direction comparison and verification reports. These were not committed and were not remotely backed up.
- **Reconstructed/created for persistent handoff:** master plan, progress tracker, handoff, decision log, recovery ledger, first reproduction proposal, baseline registry, resource budget and stage audit reports. These documents summarize the prompt plus recovered artifacts and freshly checked public sources; they are explicitly not described as files recovered from a prior commit.
- **Missing in recovered tree before this task:** `MASTER_RESEARCH_PLAN.md`, `PROGRESS_TRACKER.md`, `HANDOFF.md`, `DECISION_LOG.md`, `RECOVERY_LEDGER.md`, `BASELINE_REGISTRY.md`, `FIRST_REPRODUCTION_PROPOSAL.md`, `RESOURCE_BUDGET.md`, and the three `audits/` reports.
- **Differences:** MM-1.1R supersedes the prior NeuroSync-driven shortlist but preserves it as historical. The exact official benchmark protocol is still PARTIAL; no numerical result is newly asserted.

## Uncertainty and boundaries

Recovery establishes local file existence, not completeness of another agent's prior research. Some commit hashes and source details in the recovered source audits were inherited from that prior audit; fresh web verification in this session independently confirmed selected claims, not every row in every registry. The ACM MM files remain uncommitted. No private research data or checkpoints were inspected during recovery.

## MM-2T continuation (2026-12-14)

The nested `.work/acmmm-mm11` branch was rechecked at `3d401cad`; it was clean before the additive MM-2T scope commit `4875817`. The worktree contained the later MM-2G audit/results, so no stage was reconstructed or rerun. A fresh private receipt then matched the existing 17-file NATVIEW package and private timeline identities. The full audit and metadata-only cohort inventory are recorded in `../audits/MM_2T_VERIFICATION_REPORT.md`; the private acquisition inventory and exact future MM-3A manifest remain outside Git.

The timing answer is decision B: the source-supported no-drop and five-volume-drop conventions remain unresolved for the exact run. The result is a frozen sensitivity protocol, not paired-time PASS. The proposed MM-3A allowlist has 85 objects/636,217,505 bytes and is not authorized. Public S3 metadata checks transferred no object bodies. The repository remains separate from ICML/ICME execution; no locked data, model jobs, or changes to those tracks occurred.
