# MM-2A preflight verification

**Status: PARTIAL. Date: 2026-12-13.** This verifies source and public-metadata review only; it does not verify any recording or model input.

## Scope and governing authorization

The active worktree is `codex/acmmm-mm11`, rooted at the nested `eeg-fmri` repository. The current `AGENTS.md:18` limits scope to F0/P0 and prohibits new cohort processing. `pilot/SELF_AUDIT_PROTOCOL.md:13` says current batch is F0 only; `pilot/BASELINE_FIDELITY_GATE.md:2` states no new compute or dataset access. The MM-2A user prompt itself directs stopping before signals if its conditional acquisition allowance conflicts with repository-wide guards. We therefore stopped before signal payloads, archive members, or signal headers. No guard was edited or bypassed.

The task skills were read from repository-local files and applied manually: `.agents/skills/source-driven-development/SKILL.md`, `.agents/skills/verification-before-completion/SKILL.md`, `.agents/skills/systematic-debugging/SKILL.md`, and `skills-lock.json`. Automatic skill activation is not claimed.

## Source/public metadata work verified

- Source-only, filtered/no-checkout clones were made under `/tmp/neuroplatonic-mm2a-source`; eight current public repository revisions are recorded in `SOURCE_REGISTRY.md` and the dataset/model contracts. No model weights, Git LFS blobs, or neural data were checked out.
- CineBrain HF provider tree and paper/project/model code were inspected at the source revisions recorded in `CINEBRAIN_PRODUCT_AUDIT.md`. Public metadata gives 11,952,926,720 bytes EEG and 4,119,562,240 bytes preprocessed fMRI per example participant; their archive members and extracted footprint remain unknown.
- NATVIEW/NEMAR catalog metadata and official preprocessing source were inspected. The public catalog exposes subset filters but reports null license and inconsistent availability fields; no exact paired run manifest is approved.
- Native encoder source contracts were inspected, but no forward inference was run.

## Acceptance checklist

| Check | Result | Evidence/limitation |
|---|---|---|
| Correct repository/worktree | PASS | Nested repository, branch and HEAD recorded in final audit. |
| Source revisions recorded | PASS | Public source refs recorded; clones are outside Git worktree. |
| Dataset/source access and licensing | PARTIAL | CineBrain card has Apache-2.0 tag; individual release/CIFTI terms and NATVIEW license are not fully established. |
| Signal acquisition preceded by approved receipt | NOT SATISFIED | No receipt signed; repository guard conflict stopped data access. |
| Download/storage caps | NOT APPLICABLE | No payload transferred; project quota remains unknown. |
| Actual EEG/fMRI metadata | NOT PERFORMED | No signal files opened. |
| Native model input | UNVERIFIED | Source-level route only; no inference. |
| No weights/inference/GPU/Slurm | PASS | Action record: none performed. |
| ICME/ICML and locked tests preserved | PASS | Only ACM MM planning/audit docs edited. |

## Conclusion

MM-2A.1 is **PARTIAL**: source-level feasibility was bounded, but license, run-level manifest, CIFTI and quota gates are unresolved. MM-2A.2 is **BLOCKED before acquisition** by the active repository guard and unresolved product details. This is not a native-input verification result. See the asset, recording and final audits.
