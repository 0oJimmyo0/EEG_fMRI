# ACM MM handoff — NeuroPlatonic v2

Updated 2026-12-13. Read this before resuming. This project stops at MM-0/MM-1 planning; future stages require separate approval.

## Objective and direction

Investigate independently pretrained EEG/fMRI foundation representations under physiological temporal observability and encoder effective-support mismatch, with limited simultaneous paired supervision. Four questions: RQ1 geometry, RQ2 lag/support, RQ3 pair-efficient predictive temporal views, RQ4 generalization/function. See `RESEARCH_QUESTIONS.md`.

Primary dataset candidate is simultaneous CineBrain; NATVIEW is conditional independent confirmation. BrainFLORA/THINGS is a distinct shared-stimulus semantic benchmark and its MM-1.1F preflight remains preserved. Physiological direction depends on native-compatible continuous signals and verified synchronization. No architecture or novelty claim is approved. Generic PVS/JEPA, contrastive projection, temporal positives, calibrated geometry, partial observability, shared/private factors and EEG-to-fMRI translation have direct precedents.

## Repository state and commits

- Root: `eeg-fmri`, nested under the outer EEGxPlore workspace.
- Active worktree: `eeg-fmri/.work/acmmm-mm11`; branch `codex/acmmm-mm11`.
- Starting HEAD for this MM-0/MM-1 update: `2d06b51be8126da558a4d99b5cea35f3d9e3c8b5`.
- Earlier local commits: F0 recovery `559201cea08b5d3ee702a57b6a096a22ee384770`; BrainFLORA F1 `9619a2844e2eef5645f62121b85f464d9e5fc53a`; follow-ups `4b24801a85c65f33fe3b5b69b23351ed901bfd57`, `2d06b51be8126da558a4d99b5cea35f3d9e3c8b5`.
- All listed commits are local/unpushed. MM-0/MM-1 documentation is locally committed in `6f372ea0fcffccb864a49d954b19a206ad5d8a4d` (`Record NeuroPlatonic MM-0 and MM-1 source review`); this handoff-pointer update is the following commit. No push.
- Other worktrees, main and ICME/ICML plans remain untouched. `origin/main` last observed at `1687315fa0915e1af2b63407634fe545f874b111`; no merge/rebase/update was done.

## Completed and preserved work

- MM-1.0: PASS; recovered docs and manually read required repository-local skills.
- MM-1.1 original: PARTIAL, historical and preserved. NeuroSync-led ranking is superseded; findings are not erased.
- MM-1.1R: PARTIAL; benchmark replacement/direction qualification retained.
- MM-1.1F/F1: PARTIAL; exact BrainFLORA source/retrieval/split/asset/environment preflight committed locally; no data/weight downloads or evaluator. F2a/F2b are paused, unexecuted proposals.
- Current MM-0 v2 and MM-1 source/novelty docs passed the checks recorded in the audit reports and are in the local documentation commit above.

## Files to read first

1. `MASTER_RESEARCH_PLAN.md`; `RESEARCH_POSITIONING_V2.md`; `RESEARCH_QUESTIONS.md`.
2. `PUBLICATION_SCOPE_MATRIX.md`; `LITERATURE_REGISTRY.md`; `LITERATURE_NOVELTY_MATRIX.md`.
3. `DIAGNOSTIC_EXPERIMENT_PLAN.md`; `REVISED_DATASET_PORTFOLIO.md`; `BASELINE_REGISTRY.md`.
4. `PROGRESS_TRACKER.md`, `DECISION_LOG.md`, `MM_0_REPOSITIONING_VERIFICATION.md`, `MM_1_LITERATURE_VERIFICATION.md`.
5. BrainFLORA preflight contracts and earlier audits for history only.

## Permissions and restrictions

Current task authorizes documentation, official public paper/source inspection and public metadata checks only. No participant signals, checkpoint downloads, installs, preprocessing, inference, training, GPU/Slurm, locked test access, ICME/ICML edits, architecture implementation or remote push. Five NeuroBOLT test participants and related artifacts remain inaccessible. Do not use ICME/ICML outcomes for ACM MM method selection.

## Historical implementation risks

- Random-CBraMod cache dispatch defect invalidated historical -0.0300; corrected P0 development is 0.2599.
- LaBraM source parity on the tested path did not prove historical cache parity; contextual replay exceeded tolerance (max abs 0.0302734, RMSE 0.00590273).
- Historical structured masking/LeJEPA did not beat simple spectral/fusion controls. These concern prediction/probes, not direct cross-modal FM alignment.
- BrainFLORA scoring/lineage and paper differences remain in F1 audit; beta vectors are not native continuous fMRI foundation inputs.

## Exact next task and stop point

MM-0 repositioning documentation is VERIFIED within scope. MM-1 is PARTIAL: the bounded literature/code audit and diagnostic proposal are recorded, but novelty, ICML overlap and native model/data feasibility remain unresolved. The next work package is researcher review of the source/novelty matrix and approval or rejection of the proposed MM-2 native-input feasibility audit. Do not start MM-2, execute BrainFLORA, or acquire data before that approval. If no native fMRI path exists, revise the claim rather than substituting non-native vectors.

Required skills: `.agents/skills/source-driven-development/SKILL.md`, `.agents/skills/verification-before-completion/SKILL.md`, `.agents/skills/systematic-debugging/SKILL.md`, and `skills-lock.json`. Applied manually; automatic skill activation is not claimed.
