# ACM MM handoff — NeuroPlatonic v2

Updated 2026-12-14 after MM-2R. **Current:** MM-2A.1 remains PARTIAL; MM-2A.2 remains BLOCKED and was NOT RUN. A narrow authorization amendment is drafted but not implemented. NATVIEW is the preferred technical acquisition candidate (not the final paper dataset); an exact 10-object/128,150,648-byte core metadata allowlist is held privately. No signal body/header, checkpoint, native inference or experiment has been accessed/run.

## Objective and direction

Investigate independently pretrained EEG/fMRI foundation representations under physiological temporal observability and encoder effective-support mismatch, with limited simultaneous paired supervision. Four questions: RQ1 geometry, RQ2 lag/support, RQ3 pair-efficient predictive temporal views, RQ4 generalization/function. See `RESEARCH_QUESTIONS.md`.

The research direction remains simultaneous physiological temporal observability; the paper's final dataset is unresolved. NATVIEW is first for bounded technical acquisition because its original provider supports row-selected individual objects (about 128 MB core); CineBrain remains a major subsequent multimedia candidate with its own unresolved archive/CIFTI/timing gates. BrainFLORA/THINGS remains a separate semantic benchmark and its F1 preflight is preserved. Brain-JEPA is the preferred conditional fMRI anchor because its source time step (~2.205 s) is near NATVIEW TR 2.1 s, but NATVIEW's listed products lack the full Tian-S3+Schaefer 450 ROI tensor and a 600-s run allows only one nonoverlapping full context. BrainLM is not a drop-in alternative. No architecture or novelty claim is approved.

## Repository state and commits

- Root: `eeg-fmri`, nested under the outer EEGxPlore workspace.
- Active worktree: `eeg-fmri/.work/acmmm-mm11`; branch `codex/acmmm-mm11`.
- Starting HEAD for this MM-0/MM-1 update: `2d06b51be8126da558a4d99b5cea35f3d9e3c8b5`.
- Earlier local commits: F0 recovery `559201cea08b5d3ee702a57b6a096a22ee384770`; BrainFLORA F1 `9619a2844e2eef5645f62121b85f464d9e5fc53a`; follow-ups `4b24801a85c65f33fe3b5b69b23351ed901bfd57`, `2d06b51be8126da558a4d99b5cea35f3d9e3c8b5`.
- All listed commits are local/unpushed. MM-0/MM-1 documentation is locally committed in `6f372ea0fcffccb864a49d954b19a206ad5d8a4d` (`Record NeuroPlatonic MM-0 and MM-1 source review`); this handoff-pointer update is the following commit. No push.
- Other worktrees, main and ICME/ICML plans remain untouched. `origin/main` last observed at `1687315fa0915e1af2b63407634fe545f874b111`; no merge/rebase/update was done.
- MM-2A documentation checkpoint: `52d93ee6d98ad8b3fec6b1c6d527c4417b02d141` (`Qualify simultaneous EEG-fMRI acquisition feasibility`), local and unpushed. This is the substantive MM-2A content commit; any later pointer-only handoff commit is recorded in Git history.
- MM-2R scoped documentation commit: `6c1e876b5f7dbfb6332ba1f8bfa97207ecf0206d` (`Prepare scoped NATVIEW acquisition authorization contract`), local only and unpushed. It contains only public-safe policy, source and metadata records; the participant-level candidate/allowlist remains in a mode-700 private folder outside the worktree.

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

Current authorization permits policy review/proposal, public dataset/file metadata, official source inspection and read-only ACCRE feasibility checks only. It does not implement the amendment or authorize signals, headers, archives, checkpoint downloads, environment installation, inference, training, GPU/Slurm, locked data, ICME/ICML edits or remote push. Five NeuroBOLT test participants and associated artifacts remain inaccessible. Do not use ICME/ICML outcomes for ACM MM method selection.

## Historical implementation risks

- Random-CBraMod cache dispatch defect invalidated historical -0.0300; corrected P0 development is 0.2599.
- LaBraM source parity on the tested path did not prove historical cache parity; contextual replay exceeded tolerance (max abs 0.0302734, RMSE 0.00590273).
- Historical structured masking/LeJEPA did not beat simple spectral/fusion controls. These concern prediction/probes, not direct cross-modal FM alignment.
- BrainFLORA scoring/lineage and paper differences remain in F1 audit; beta vectors are not native continuous fMRI foundation inputs.

## MM-2A outcome and current permissions

Official source-only clones are recorded in `SOURCE_REGISTRY.md`. Original NATVIEW provider metadata supports individual file selection and a deterministic Inscapes candidate: 10 core objects 128,150,648 bytes, or 17 with optional QC 129,120,194 bytes. The selected identifier and keys are private; no signal object/body/header was touched. Dataset page says CC BY 4.0/open-science consent; central FCP/INDI requires NITRC registration and states noncommercial use. Registration/use basis remains to confirm. The gateway `gw01.vm.accre.vu` has public metadata connectivity and writable ACM MM docs storage, but no `aws`, no approved transfer-node confirmation, and no user/project quota result. No data preflight receipt is signed.

The active repository guard explicitly blocks new cohort data access (`AGENTS.md:18`, `pilot/SELF_AUDIT_PROTOCOL.md:13`, `pilot/BASELINE_FIDELITY_GATE.md:2`). The task instructed stopping if that guard conflicts. No signals, headers, archive members, weights or locked artifacts were accessed. GPU/Slurm use was zero; data bytes downloaded were zero. No ICME/ICML files or guards were modified. No push occurred.

## Exact next task and stop point

MM-0 is PASS; MM-1 remains PARTIAL; MM-2A.1 remains PARTIAL; MM-2A.2 remains BLOCKED/NOT RUN; MM-2R is PARTIAL pending approval. **Exact next task:** the researcher reviews the proposed text in `MM_2R_PROPOSED_SCOPE_AMENDMENT.md`; repository owner/research supervisor must also approve the scope expansion because current AGENTS/self-audit/fidelity policy names no automatic exception. Only after the policy addition is formally approved/implemented, user registration/use terms are confirmed, approved transfer host and quota are verified, and a fresh exact allowlist receipt passes may a new MM-2A.2 task acquire the 10 core objects and CPU-inspect one matched run. Do not acquire now. MM-2B remains separately unauthorized. Do not access locked evaluation data or resume BrainFLORA F2.

Required skills: `.agents/skills/source-driven-development/SKILL.md`, `.agents/skills/verification-before-completion/SKILL.md`, `.agents/skills/systematic-debugging/SKILL.md`, and `skills-lock.json`. Applied manually; automatic skill activation is not claimed.
