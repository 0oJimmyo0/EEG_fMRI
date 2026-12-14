# ACM MM 2027 handoff

Updated 2026-12-13 after MM-1.1F preflight. This document is the resumption record; do not depend on chat history.

## Objective and direction

Research objective under qualification: test whether independently pretrained EEG and fMRI representations can acquire compatible, useful geometry with limited shared supervision. The provisional direction is semantic/stimulus-aligned representation learning on THINGS, with BrainFLORA as a task-native retrieval parent. THINGS EEG/fMRI share stimuli across separate datasets and are not simultaneous observations of one neural state. No NeuroPlatonic architecture or final novelty claim is approved.

Conditional secondary direction: simultaneous physiology on CineBrain, after timing, native fMRI input and split checks. Participant-level nonsimultaneous transfer remains supporting only.

## Dataset and model portfolio

- BrainFLORA fMRI retrieval: source `531a97f0f761452596e93fc3bf6650b4cc706098`; HF metadata `697e09930aaa1bfdcda995b8079f72dfe0be743c`; BF-NATIVE paper-compatible split only for the released fMRI checkpoint. Required product manifest: `brainflora_fmri_acquisition_manifest.json`.
- BrainFLORA is not an independent EEG/fMRI foundation-model alignment test. Its fMRI response products are averaged selected-visual-ROI beta vectors, not continuous fMRI sequences or native CIFTI/ROI-series inputs.
- THINGS-EEG2 and THINGS-fMRI are complementary semantic cohorts, not participant-paired or simultaneous. THINGS images are research-use-only; do not redistribute.
- Conditional simultaneous cohort: CineBrain/CineSync. Its participant count, timing, data products and independent task compatibility remain in the source audits.
- Conditional common-backbone comparators: Brain-OF Base and Universal Brain Model. Independent candidates: LaBraM, CBraMod, Brain-JEPA. Source contracts and exact current commits are in `SOURCE_REGISTRY.md`; no weights were acquired.
- NeuroSync-Bench is related work only. Do not reconstruct or execute its benchmark.

## Completed stages and verified state

- F0/MM-1.0: PASS. Recovered local ACM MM worktree and preserved all scoped docs in local commit `559201cea08b5d3ee702a57b6a096a22ee384770` (`Preserve ACM MM research recovery and benchmark qualification`). No remote push.
- MM-1.1: historical PARTIAL; original findings retained without changing their rationale.
- MM-1.1R: PARTIAL; replacement benchmark direction documentation retained.
- F1/MM-1.1F: PARTIAL. Pinned BrainFLORA source, exact evaluator, sampled metrics, splits, available file metadata, environment imports and foundation-model mismatch have been documented. No numerical reproduction has been executed.
- F1 source-audit/documentation commit: `9619a2844e2eef5645f62121b85f464d9e5fc53a` (`Pin BrainFLORA retrieval reproduction contract and acquisition plan`). Local only; no remote push. The small follow-up commit containing this exact handoff pointer is the current branch HEAD; verify its identifier with `git log -1` because a commit cannot contain its own hash.

## Repository state

- Root: `eeg-fmri` nested in the outer `EEGxPlore` workspace.
- Active worktree: `eeg-fmri/.work/acmmm-mm11`; branch `codex/acmmm-mm11`.
- F0 documentation commit: `559201cea08b5d3ee702a57b6a096a22ee384770`.
- F1 source-audit documentation commit: `9619a2844e2eef5645f62121b85f464d9e5fc53a`.
- Current branch HEAD is the follow-up handoff-pointer commit immediately after the F1 commit; see `git log -1` for its identifier.
- F0 commit is local-only and not remotely backed up. Do not push.
- Other registered worktrees and the main worktree were preserved. Do not reset, clean, stash, rebase, merge or edit unrelated changes.

## F1 findings and open blockers

1. The published fMRI BrainFLORA-uni values are 91.33 / 79.00 / 63.00 / 26.33 / 57.33 percent for 2-way, 4-way, 10-way, 100-way top-1 and 100-way top-5. Current code maps them as reference values. Current reproduction notes report 24.67/53.33 for the released fMRI checkpoint.
2. Paper v3 describes cosine retrieval; pinned evaluator ranks with scaled raw dot products and performs no explicit L2 normalization. Checkpoint-to-paper lineage and scoring implementation are not sufficient for an exact numerical reproduction claim.
3. BF-NATIVE includes held-out test images whose concepts occur in training. The newer `fmri_unseen` split removes 100 test concepts; the global `clean` split is a third protocol. No clean fMRI retrieval checkpoint is listed.
4. Source splitter groups 12 responses per test image and loader averages the 12-response axis to 100 query rows/subject against a 100-class gallery. Payload shape/order and label alignment remain unverified until F2 assets are authorized and acquired.
5. Exact F2a assets: 550,426,623 bytes including checkpoint; F2b all three subjects total 657,774,151 bytes. See JSON metadata manifest for paths, sizes and provider hashes. Image use is research-only; no redistribution.
6. Current shell lacks required imports and CUDA is unavailable. Do not modify it; an isolated, pinned environment is required.
7. Native foundation bridge is unresolved: BrainFLORA beta response vectors are not LaBraM/CBraMod continuous EEG or Brain-JEPA/Brain-OF/UBM native fMRI time series. Original THINGS acquisition and a source-verified conversion remain a project feasibility gate.

## Permissions and restrictions

Completed authorization covered repository/source inspection, code-only official clones, public paper/source/metadata review, documentation, a public-safe F0 local commit, and an F1 local documentation commit after review. It did not authorize participant signal or model-weight downloads, preprocessing, large environment installation, evaluator execution, inference/training, GPU or Slurm, locked data, ICME modifications, or remote pushes.

The five locked ICME test participants and all associated signals, targets, embeddings, predictions and artifacts remain inaccessible. Keep repository guards unchanged and do not use ICME test outcomes for ACM MM selection.

## Historical implementation defects to retain

- A random-CBraMod dispatch/cache bug mixed pretrained and random features; the old −0.0300 result is invalid. Corrected P0 result is reported as 0.2599.
- LaBraM official/fork source parity passed for the tested frozen path, but the historical contextual cache replay exceeded declared tolerance (max abs 0.0302734; RMSE 0.00590273); its checkpoint/source provenance remains incomplete.
- P0 is project-matched development, not exact paper reproduction or independent test evidence.
- Earlier structured masking/LeJEPA changes did not beat simpler spectral/fusion controls.

## Skills

Read and apply the repository-local `.agents/skills/source-driven-development/SKILL.md` throughout implementation, `.agents/skills/verification-before-completion/SKILL.md` after each implementation, and `.agents/skills/systematic-debugging/SKILL.md` if a verification fails or a result deviates. All were manually read for F0/F1; automatic activation is not claimed.

## Exact next proposed task and stopping point

Prepare for **F2a only**: after explicit approval, stage only the manifest-listed one-subject assets, create a disposable isolated environment, verify file hashes and rights/path isolation, then run the exact one-subject command in `FIRST_REPRODUCTION_PROPOSAL.md` under a proposed 2 aggregate A6000-hour cap for F2a+F2b combined. Review F2a technical evidence before asking for or proceeding to F2b. No command is authorized now.

Stop at MM-1.1F. Do not download assets, install packages, run code, launch jobs, begin MM-1.2, implement foundation encoders or NeuroPlatonic, touch ICME, access locked data, or push remotely.
