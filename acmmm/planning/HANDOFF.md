# ACM MM handoff — NeuroPlatonic v2

Updated 2026-12-14 after the MM-2A.2 authorization review. **Current:** MM-2A.1 remains PARTIAL; MM-2A.2 is authorized at repository scope but BLOCKED pending external access requirements and a fresh receipt. The approved additive exception is in root `AGENTS.md`; no executable guard changed. The researcher and repository owner approvals are recorded. NATVIEW is the technical acquisition candidate (not the final paper dataset); its exact 17-object/129,120,194-byte allowlist is held privately. No signal body/header, checkpoint, inference or experiment has been accessed/run.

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
- Current MM-2A.2 approval/preflight commit: `92198a5e8bc10a7c33f03cc029e51b092887b38d` (`Authorize bounded ACM MM NATVIEW feasibility scope`), local only and unpushed. It adds the narrow ACM MM exception and verification/status records; no signal files, private manifests, credentials, participant identifiers, or executable guards are included.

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

The approved repository scope permits only the exact NATVIEW allowlist for one selected development run, after NITRC/INDI registration and use basis, applicable institutional HRPP/IRB determination, approved ACCRE host/destination, current metadata and a fresh scope-specific audit receipt are confirmed. No other participants/files, checkpoints, inference, training, alignment, GPU/Slurm, or locked data are permitted. Five NeuroBOLT test participants and associated artifacts remain inaccessible. No ICME/ICML permissions changed. ACCRE read-only checks confirmed a writable group PanFS project directory and group quota 25.5/25.9 TiB; the current gateway has curl/wget and external HTTPS access. `aws` is not on PATH; the available module is coupled to an R bundle whose load fails under the current Lmod `check_vm` error. No transfer was attempted.

## Historical implementation risks

- Random-CBraMod cache dispatch defect invalidated historical -0.0300; corrected P0 development is 0.2599.
- LaBraM source parity on the tested path did not prove historical cache parity; contextual replay exceeded tolerance (max abs 0.0302734, RMSE 0.00590273).
- Historical structured masking/LeJEPA did not beat simple spectral/fusion controls. These concern prediction/probes, not direct cross-modal FM alignment.
- BrainFLORA scoring/lineage and paper differences remain in F1 audit; beta vectors are not native continuous fMRI foundation inputs.

## MM-2A outcome and current permissions

Official source-only clones are recorded in `SOURCE_REGISTRY.md`. Original NATVIEW provider metadata supports individual file selection and a deterministic Inscapes candidate: 10 core objects 128,150,648 bytes, or 17 with optional QC 129,120,194 bytes. The selected identifier and keys are private; no signal object/body/header was touched. Dataset page says CC BY 4.0/open-science consent; central FCP/INDI requires NITRC registration and states noncommercial use. Registration/use basis remains to confirm. ACCRE gateway connectivity, writable group PanFS destination and group quota are verified. AWS is not available directly; exact-object HTTPS transfer remains to be preflighted after registration. No data preflight receipt is signed.

The repository scope conflict is resolved additively for ACM MM MM-2A.2 only. The researcher states there is no IRB concern; no separate supervisory approval is specified by repository policy. The only confirmed external access requirement still needing researcher confirmation is active NITRC/INDI registration and noncommercial use. Official Vanderbilt guidance describes HRPP/IRB determination pathways when applicable; this agent does not make that institutional determination. No account or legal agreement was created or accepted. No signals, headers, archive members, weights or locked artifacts were accessed; GPU/Slurm use and transferred bytes were zero. No ICME/ICML files or executable guards were modified. No push occurred.

## Exact next task and stop point

MM-0 is PASS; MM-1 remains PARTIAL; MM-2A.1 remains PARTIAL; MM-2A.2 remains BLOCKED/NOT RUN; MM-2R is PARTIAL. The researcher and repository owner approved the exception and it is recorded in `AGENTS.md`. The researcher states there is no IRB concern; no additional institutional approval is presumed without an applicable policy requirement. **Exact next action:** confirm active NITRC/INDI registration and noncommercial use. The current amendment remains limited to the existing one-run NATVIEW allowlist; the later “all proposed datasets” request needs exact bounds and a new amendment before it can be acted on. Then run the fresh exact-allowlist/provider-metadata receipt and preflight the exact-object HTTPS route. Do not transfer until these steps pass. MM-2B remains separately unauthorized. Do not access locked evaluation data or resume BrainFLORA F2.

Required skills: `.agents/skills/source-driven-development/SKILL.md`, `.agents/skills/verification-before-completion/SKILL.md`, `.agents/skills/systematic-debugging/SKILL.md`, and `skills-lock.json`. Applied manually; automatic skill activation is not claimed.
