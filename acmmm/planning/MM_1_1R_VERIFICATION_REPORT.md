# MM-1.1R verification report

**Final qualification: PARTIAL.** Source-based replacement work is complete for review, but unresolved dataset/checkpoint protocol details prevent a PASS for reproducibility. No experiment was run.

## Independent verification method

After drafting, official source trees were queried again for expected paths and metadata, independently of the summaries above. Revisions: BrainFLORA `531a97f0f761452596e93fc3bf6650b4cc706098`, CineBrain `f8b8ab2f210d30caacaab6c77518a52ffa6977a9`, Brain-OF `4b6f4e11f928ea9659c66d0b77871d8c2f0e624c`, UBM `8bb91c7dfe6336eb3839436aee4568d4b9bad0ed`, CBrain `61b71a4de3f8c237bb8df3e65d37129f2f6221f6`. Rechecked files include BrainFLORA `eval/reproduce_retrieval.py`; CineBrain `sgm/modules/encoders/modules.py`, `train_video_fmri.py`, and generation configs; Brain-OF LEMON configs/data maker/multimodal pairing; CBrain README data and checkpoint-selection statements; UBM README/processors/configs. Public HF cards/API listings were checked for Brain-OF Base/Huge, BrainFLORA, CineBrain and CineSync. Official arXiv v3/v2/v4 HTML papers were reopened and their section headings and table references checked (BrainFLORA §§3.1–3.2, 4.1–4.2, Table 1 and Appendix D; CineBrain §§3.1–3.2, 4.1, 5.1–5.2 and Appendix 8.2; Brain-OF §§3–4, Table 4 and Appendix A.2–A.3). The first draft wrote several new files into the parent workspace because of patch-path resolution; those exact task-created files were moved into this worktree and removed from the parent, and a fresh path check found no remaining copies there. No unrelated parent-workspace files were touched. No arrays or checkpoint contents were fetched.

Repository-local skill instructions were read and pinned `skills-lock.json` entries confirmed. Manual application is recorded; automatic activation is not claimed. No independent reviewer agent was used.

## Claim-by-claim result

| Check | Result | Evidence/qualification |
|---|---|---|
| Recommended papers have traceable official source | VERIFIED | Author-linked repositories and official paper/project pages listed in audit docs. |
| Relevant train/evaluation files exist | VERIFIED at source level | BrainFLORA retrieval/training paths, CineBrain training/config paths, Brain-OF downstream scripts and CBrain train/test scripts located. |
| Dataset/checkpoint availability not overstated | VERIFIED with limits | Metadata only. CBrain training datasets are stated “will be released”; Brain-OF Huge has no weight file; BrainFLORA bundle lacks EEG neural data. |
| Paper vs code revisions distinguished | VERIFIED | BrainFLORA proceedings vs arXiv v3; CineBrain CVPR title vs earlier arXiv title; source SHAs recorded. |
| Simultaneous vs stimulus-aligned distinguished | VERIFIED | THINGS cohorts share stimuli but not synchronized participants; CineBrain reports simultaneous recording. |
| Published tasks supported by code | PARTIAL | BrainFLORA sampled-candidate evaluator exists. CineSync supports generation but no standalone retrieval was located. Brain-OF LEMON is age classification with random same-subject pairing. |
| Storage/resource labels are estimates/metadata | VERIFIED | No measured throughput or local sizes claimed; card sizes labeled source metadata. |
| No unsupported experimental result introduced | VERIFIED | No numerical reproduction claim; paper values are not described as reproduced. |
| No unauthorized signals/checkpoints/locked data access | VERIFIED by action log | Only source clones and metadata/API reads; no signal arrays, model weight files, preprocessing, GPU or Slurm. No locked content accessed. |
| No ICME artifact modified | VERIFIED | Initial worktree status showed only untracked `acmmm/`; all new edits are in `acmmm/`. |
| Rankings/protocol justified | PARTIAL | Qualitative hard-gate decision is source-supported. No unsupported numeric ranking is recycled or fabricated. |

## Remaining discrepancies and blockers

1. BrainFLORA current code is newer than the ACM MM proceedings. Checkpoint-to-paper mapping and feature/split issues must be resolved before numerical replication.
2. BrainFLORA bundle lacks EEG neural signals. Separate THINGS-EEG2 sourcing and file-level provenance are needed.
3. THINGS cohorts are stimulus-aligned, not same-state simultaneous observations. BrainFLORA’s same-subject splits limit independent participant claims.
4. CineBrain simultaneity is paper/dataset-card evidence, not a run-level trigger/clock audit. CIFTI compatibility with UBM 91,282-grayordinate ordering is unresolved.
5. Brain-OF LEMON pretraining overlap is explicit in Base pretraining config; exact released checkpoint exposure is unresolved. LEMON multimodal example is not alignment; active converter defaults select CamCAN.
6. UBM checkpoint-specific pretraining overlap is UNKNOWN. Native fMRI projection may be substantial.
7. CBrain training data route is unavailable in inspected official sources. Its internal test-based checkpoint selection conflicts with our held-out policy.
8. Brain-OF Huge weights were not present in official HF repository metadata; Base and Large were listed.
9. NATVIEW remains deferred pending a fresh independent source audit.

## Final status and next gate

Status: **PARTIAL**. Primary candidate: BrainFLORA semantic retrieval using THINGS-EEG2/THINGS-fMRI/THINGS-Images. CineBrain is conditional secondary. First official baseline reproduction should be BrainFLORA single-modality checkpoint retrieval only after paper-version/split, EEG data route, gallery, candidate construction and checkpoint mapping are fixed. No MM-1.2 or experiment is authorized. The team must review and authorize a separate execution plan before any downloads or compute.

## Final local consistency check

Fresh check on 2026-12-13 found all eight required MM-1.1R documents and all prior MM-1.1 documents in the isolated worktree. A link-check script found no broken relative Markdown links across the 15 required/preserved documents. The status matrix contains all requested status categories and clearly states that experiments were not executed. `git diff --exit-code` passed for tracked files; `git status --untracked-files=all` showed only the `acmmm/` documentation tree. The exact task-created documents were absent from the parent workspace after cleanup.
