# S0 scoped verification record

- Base: `origin/main` at `d29516db0deb8881d85c62ca22e1a8ce3f07c1c7`.
- Branch/worktree: `codex/icml-s0`, isolated at `.work/icml-s0`.
- Scope: public-safe research planning, literature synthesis, metadata and documentation only.
- No signal files, dataset payloads, locked participants, model initialization, weights, package installation, GPU allocation, or training were accessed.
- P0 registry and prior ICME/M0 results were read as documentary evidence; no previous result was recalculated or modified.
- Historical GCPRA results remain untouched; M0 PR #1 remains an open draft (`codex/icml-m0`) based on old main `1687315fa0915e1af2b63407634fe545f874b111`; it is not merged.

## Checks actually run

| Check | Result | Evidence / limits |
|---|---|---|
| Latest main synchronization | PASS | `git fetch origin main`; isolated worktree HEAD equals `d29516db0deb8881d85c62ca22e1a8ce3f07c1c7`; GitHub API main ref independently reported the same SHA. |
| Scope boundaries | PASS | New files confined to `pilot/icml_privileged/` plus an additive ICML section in `FAST_TRACK.md`. No scripts, dataset, model, cache, or previous result files modified. |
| Diff whitespace check | PASS | `git diff --check` clean after the final edit. |
| Machine-readable registries/config | PASS | `python -m json.tool` parsed `SOURCE_REGISTRY.json`, `DATASET_MODEL_COMPATIBILITY.json`, and `PROPOSED_CONFIGURATION.json`. |
| Skill instructions and lock | PARTIAL | All three local SKILL.md files and lock entries inspected; applied manually. Local content hashes do not match lock-computed hashes; exact values and upstream pins appear in the main report/lock. |
| Literature/provenance | PARTIAL | Primary pages and official READMEs were identified and cited. Several exact method/code revisions and data licenses remain unverified, explicitly recorded as blockers. |
| Data/model compatibility | PARTIAL | Existing registry and filesystem metadata only; no arrays/weights loaded. CBraMod checkpoint absent. |
| Unit/integration/model tests | NOT APPLICABLE | Documentation/configuration-only S0; no runnable implementation was added. Do not interpret this as a model verification pass. |
| Locked-test access | PASS | No test participant data or labels opened. |

One validation invocation initially used paths relative to the wrong parent directory and could not locate the worktree files. Root cause was a working-directory mismatch; no artifact was modified. The corrected invocation from `.work/icml-s0` passed the whitespace and JSON checks above.

The first GitHub API upload used shell command output that included ACCRE's startup diagnostic before file content. A post-publish comparison detected it in the remote tree. The local files were unaffected. The remote branch was repaired by replacing the affected blobs and adding a corrective commit; the final remote files must be checked against local contents before considering sync complete.

## Source/control notes

- GitHub reported main at `d29516db0deb8881d85c62ca22e1a8ce3f07c1c7` and draft PR #1 open/unmerged against old main.
- The official CBraMod checkpoint SHA is a planned expectation, not a locally recomputed digest; the expected file is missing locally.
- The local LaBraM checkpoint SHA was checked against the pinned expected hash, but tensors were not loaded or verified.
- Global filesystem free space is not a personal quota; user/project quota remains unknown.

## Fresh verification requirement

Any subsequent edit to this branch invalidates this record's scope statement. Re-run the scoped checks and update this record before treating the S0 package as complete. A later stage requires a new review and fresh stage-specific audit evidence.


## S0R correction and fresh scoped verification — 2026-12-14

This addendum preserves the original S0 history above. Its statement that individual skill file hashes did not match `computedHash` is superseded: that comparison was invalid because `computedHash` represents the skill directory. S0R compared the installed files in both the repository-root copy and the isolated latest-main worktree with the committed entries. Each inventory contained exactly eight tracked files; no extra/missing/modified files or symlinks were found. See `SKILL_VERIFICATION.json`. The lock and installed skills were not changed. Skill guidance was applied manually.

- Latest-main worktree: `26ea851fef9041fdd3e70e033ad4db5ee4b30905`; S0R worktree `.work/icml-s0r`; only public-safe documents/registries and ignored local configuration were touched.
- CBraMod checkpoint: file SHA-256 `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178`, size `19,775,842`; sourced `CBRAMOD_CHECKPOINT` resolves to the file. No tensor loading occurred.
- P0 metadata manifests: checksums, family scan counts and file-presence summaries are in `S0R_RESOURCE_INVENTORY.json`. No arrays, labels, predictions, or development targets were read. Existing manifests are historical evidence, not a fresh model/cache replay.
- ISRUC inventory was corrected: the dataset directory has only derived `seq/` and `labels/` trees in this inventory; no source/split manifest was found. A separate generic metadata CSV was not treated as ISRUC provenance.
- Lee2019 loader metadata was reviewed; no local raw copy was found. License/size discrepancy remains unresolved.
- Latest ACM MM handoff/positioning at `feabb11d94665df8903b36aebc08f31af36dd19a` was reviewed read-only.
- No signal or label array access, model loading, GPU, installation, dataset download, development-target analysis or locked-test access.

**Fresh checks required before completion:** parse all edited JSON; verify every changed file with `git diff --check`; validate the checkpoint path/hash and skill inventories; check links/claims and ensure no private absolute paths or binary artifacts are staged; inspect the exact staged diff. Documentation-only/model tests are not applicable, not passed model verification.


The first fresh checkpoint environment check used a path relative to the isolated worktree and failed to source the run-local file; a follow-up check used incorrect shell quoting and failed before assertions; a third check compared `/data` and `/panfs` path strings even though they resolve to the same file. No source/configuration was changed by these checks. Root cause was test-command construction plus mount-path aliasing. The corrected fail-fast check sourced the absolute run-local file, compared canonical `readlink -f` paths, checked file size, and separately verified SHA-256; it exited 0.

The first combined final-check script also exposed two working-directory mistakes: `git rev-parse --show-toplevel` inside a linked worktree returns the isolated worktree (not the shared project root containing `.work/weights`), and the link checker incorrectly resolved an isolated-worktree Markdown link against the main checkout. A later `git check-ignore` invocation passed a main-checkout file as an outside path to the linked-worktree index. Corrected checks resolve the project root from the known `.work/icml-s0r` worktree, resolve document links against that worktree, and query the main checkout for its `.work` ignore rule. These were verification-command defects; no implementation or research artifact changed. The checkpoint resolves correctly through the `/data` mount alias, and `.work/` is ignored by the project `.gitignore`.

The first staged `git diff --cached --check` found trailing Markdown hard-break spaces in the new S0R report and extra blank lines at EOF in two reports. Those whitespace-only artifacts were removed, and the staged whitespace check was rerun successfully. No content or protocol changed in this repair.

The staged metadata assertion initially used `cache_availability.feature_families`; the registry schema uses `cache_availability.families`. Inspection confirmed the existing schema and its four 21-scan counts. The assertion was corrected; all staged JSON, scope, skill-evidence, and local-link checks passed. No registry change was made for this check mismatch.

The final GitHub sync had three non-impacting command issues: the first blob API target used the wrong repository name and returned 404; a login shell's ACCRE Lmod diagnostic contaminated file output; and a final checkpoint check looked for the ignored runtime config relative to the isolated worktree instead of the main project root. Root causes were confirmed from the Git remote, shell output, and config location. No wrong-repository writes or local content changes occurred. The corrected non-login reads produced blobs whose Git object SHAs matched all 12 local files; the remote tree SHA matched the local commit tree; all 12 remote file SHAs then matched; PR #2 remained open, draft, and unmerged. The checkpoint recheck sourced the absolute project-local config and confirmed the configured path, exact byte count, and SHA-256. JSON parsing, commit whitespace, clean-worktree, and binary-exclusion checks exited 0.
