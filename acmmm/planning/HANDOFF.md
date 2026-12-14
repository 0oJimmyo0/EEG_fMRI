# ACM MM 2027 handoff

Updated 2026-12-13. This file is the resumption record; do not rely on chat history.

## Objective and current direction

Research question under qualification: can independently pretrained EEG and fMRI representations acquire compatible, functionally useful geometry under limited shared supervision? The provisional primary direction is semantic/stimulus-aligned transfer using BrainFLORA's THINGS retrieval protocol. These THINGS modality cohorts share stimuli but are not simultaneous recordings of one brain state. The scientific claim is not frozen, and no method architecture is approved.

Conditional secondary: simultaneous physiological alignment on CineBrain after run-level synchronization and model-input checks. Participant-level nonsimultaneous transfer is a supporting fallback only if it supports a substantive representation question.

## Portfolio and comparators

- Candidate task parent: BrainFLORA ACM MM 2025, current author repo revision recorded in `SOURCE_REGISTRY.md`; official `eval/reproduce_retrieval.py`. It evaluates single or unified checkpoints, modality-by-modality, on a sampled k-way visual retrieval task. This is not independent EEG/fMRI foundation model alignment and current code is not yet mapped exactly to the proceedings recipe.
- Core semantic data: THINGS-EEG2, THINGS-fMRI, THINGS-Images. Optional THINGS-MEG/EEG1 are not required.
- Conditional physiological dataset: CineBrain. Six participants; paper/task concerns video generation; no standalone paper-native retrieval evaluator identified.
- Conditional frozen models: Brain-OF Base and Universal Brain Model. Native inference, licensing/exposure details and dataset compatibility require a future contract and approved smoke test.
- Brain-JEPA, LaBraM, CBraMod, LeJEPA, Platonic Reasoning, CBrain, NATVIEW and historical OpenNeuro cohorts: deferred or related-work references; see registries.
- NeuroSync-Bench: related work only; removed from mandatory experiment pipeline. Its reported findings remain relevant and are not declared invalid.

## Completed and verified scope

- MM-1.0 recovery: the exact local worktree/branch `codex/acmmm-mm11` exists at `1b7f4653ca6fad117757b3a4f809affd3dfac753`; ACM MM docs were untracked there, not in a commit or remote backup.
- Three repository-local skill instructions were read manually; pinned entries exist in `skills-lock.json`. Automatic activation is not claimed.
- MM-1.1 source notes preserved as historical PARTIAL.
- MM-1.1R source qualification retained as PARTIAL. A fresh source pass confirmed BrainFLORA evaluator flags and sampled-candidate logic, and official source entry points for CineBrain and Brain-OF.
- No participant-level signals, model weights, locked data or checkpoints were downloaded/read; no inference, preprocessing, training or Slurm jobs ran; no ICME artifacts were changed in this worktree.

## Repository state

- Last verified repository revision: `1b7f4653ca6fad117757b3a4f809affd3dfac753` (branch base).
- Worktree: `.work/acmmm-mm11`; branch: `codex/acmmm-mm11`.
- ACM MM documentation currently exists as untracked files; it is uncommitted and not remotely backed up.
- Main worktree was inspected and has numerous pre-existing modified/untracked ICME artifacts. Do not clean, stash, reset, merge or edit them as part of ACM MM work.
- No commit or push was made.

## Permissions and restrictions

Current permission covers MM-1.0 and MM-1.1R planning only: public paper/source inspection, public metadata, local documentation and lightweight consistency checks. No participant-level data acquisition, checkpoint acquisition, large environment installation, model execution, GPU/Slurm work, new architecture, locked evaluation, repository guard changes or publication actions.

The five locked ICME test participants and all associated signals/targets/embeddings/predictions/artifacts remain inaccessible. Do not reproduce an upstream split by weakening that lock or reuse ICME test outcomes for ACM MM selection.

## Historical defects to retain

- A random-CBraMod dispatch/cache bug mixed pretrained and random features; historical −0.0300 result invalid, corrected P0 value reported as 0.2599. Do not revive invalid cache.
- LaBraM official/fork source parity passed for tested frozen path, but historical contextual cache replay exceeded declared tolerance (max abs 0.0302734; RMSE 0.00590273); old cache source/checkpoint provenance remains incomplete.
- P0 is project-matched development, not exact native paper reproduction or independent test evidence.
- Prior structured masking/LeJEPA gains did not beat simpler spectral/fusion controls; do not assume predictive learning wins.

## Open verification issues

1. Pin exact BrainFLORA proceedings-era config/checkpoint/split to current code and evaluator.
2. Confirm THINGS-EEG2 product/manifest, required files and license; current BrainFLORA bundle does not include EEG neural signals.
3. Confirm data/checkpoint file-level license and exact split/gallery provenance for the chosen one-modality reproduction.
4. Identify what fMRI foundation representation can natively consume the selected product; BrainFLORA's 1,280-voxel input is not UBM-native.
5. Audit Brain-OF/UBM checkpoint-specific pretraining exposure and native transforms before any generalization claim.
6. For CineBrain, verify continuous source products, trigger/timebase, lag, CIFTI grayordinate template/order and participant/episode split.
7. Resolve candidate-pool sampling (k=2,4,10,50,100,200) against the target paper table before interpreting metrics.

## Exact next proposed task

Review and approve a **BrainFLORA retrieval acquisition/reproduction plan**, not a run: select one paper version and one modality; map exact table/config/checkpoint; inspect metadata manifests and licenses; specify the minimum required source files; reconcile sampled-k candidates and splits; size storage from manifests; write fail-closed access and evaluation checks. If approved later, a bounded official checkpoint evaluation can be considered. Do not execute this proposal now.

## Stop point

Stop at MM-1.0 and MM-1.1R. Do not advance to MM-1.2 or run the proposal. No implementation or data downloads.

## Required skills

Read and apply `.agents/skills/source-driven-development/SKILL.md` during source-backed implementation; apply `.agents/skills/verification-before-completion/SKILL.md` after each implementation and before claims; apply `.agents/skills/systematic-debugging/SKILL.md` whenever a verification fails or results deviate. These were manually read for this stage; do not claim automatic activation.
