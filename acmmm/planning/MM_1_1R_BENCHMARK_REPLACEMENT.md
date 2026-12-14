# MM-1.1R — Reproducible benchmark replacement and research direction qualification

**Status: PARTIAL.** This is source and metadata qualification, not numerical reproduction. No signals, weights, model environments, or locked evaluation data were downloaded or accessed; no preprocessing, inference, training, GPU, or Slurm jobs were run.

## Decision summary

NeuroSync-Bench remains related work and a novelty reference, but is removed from the required implementation registry. Its reported scientific findings are not judged invalid. We will not wait for its code or reconstruct its benchmark. The candidate primary parent is BrainFLORA’s official Brain-to-image retrieval protocol because its current repository includes a checkpoint evaluator, configs, training code, and public source-data routes. The exact released-checkpoint result is not established as a reproduction of the ACM MM paper result; current code documentation records checkpoint, split, and data discrepancies.

Primary direction: semantic/stimulus-aligned representation transfer with independently pretrained encoders and limited shared-stimulus calibration, using THINGS-EEG2 and THINGS-fMRI as distinct cohorts anchored by THINGS-Images. This is **not simultaneous same-brain-state alignment**. BrainFLORA is the protocol parent; the proposed low-pair predictive alignment question remains to be specified after review.

Conditional secondary direction: physiological alignment on CineBrain, only after released derivatives’ timing/representation and an independent-participant evaluation are qualified. CineSync is a video-generation paper with six participants and no paper-native standalone retrieval evaluator in the inspected repository. It is not a ready-made alignment benchmark.

See the [reproducibility matrix](REPRODUCIBILITY_MATRIX.md), [source audits](BRAINFLORA_SOURCE_AUDIT.md), [dataset portfolio](REVISED_DATASET_PORTFOLIO.md), and [verification report](MM_1_1R_VERIFICATION_REPORT.md).

## Skill and execution record

The repository-local skill files exist under `.agents/skills/` and the pinned entries exist in `skills-lock.json`. The previous automatic-discovery failure was a discovery/worktree-scope issue, not missing skill files. The instructions were applied manually; automatic activation is not claimed. Source-driven-development was applied by resolving claims against official source trees, paper versions, dataset cards and model cards. Verification-before-completion is applied through the separate fresh-source pass recorded in the verification report. Systematic-debugging was not activated because no substantive verification check failed; a shell command used the wrong working directory once and was rerun correctly.

Inspected worktree: branch `codex/acmmm-mm11`, HEAD `1b7f4653ca6fad117757b3a4f809affd3dfac753`. Prior MM-1.1 artifacts are retained. The old recommendation is superseded, not erased.

## Candidate qualification

| Candidate | Source/protocol evidence | Reproducibility qualification | Role |
|---|---|---|---|
| BrainFLORA (ACM MM 2025) | Official code has `eval/reproduce_retrieval.py`, configs, data preparation, model/checkpoint routes, and training entry points. | Checkpoint retrieval is separable from diffusion/captioning. However random k-way candidate sampling, current split variants, HF bundle gaps, and README-reported checkpoint/paper discrepancies mean numerical reproduction is not established. | Required semantic retrieval parent, after data/provenance gate. |
| CineBrain/CineSync (CVPR 2026) | Simultaneous EEG-fMRI-ECG naturalistic data, an MFE module and diffusion training/inference. | No standalone paper-native retrieval/alignment entry point found. Published task depends on video reconstruction/generation and CogVideoX. Six participants. | Conditional physiological follow-up, not required baseline. |
| Brain-OF (NeurIPS 2026) | Official Base checkpoint and EEG/fMRI/multimodal downstream code/configs. | LEMON example randomly pairs same-subject modality samples for age classification; LEMON is also in Base pretraining config. No synchronized alignment benchmark. | Frozen encoder comparator, conditional on input/pretraining audit. |
| Universal Brain Model | Official processors, configs and checkpoints; native EEG/fMRI pathways documented. | fMRI expects its surface/grayordinate representation, not arbitrary ROI vectors. CineBrain CIFTI listing alone does not prove native ordering/compatibility. | Conditional encoder comparator after data conversion qualification. |
| CBrain (MICCAI 2025) | Official code, paper and linked HF checkpoint. | Official README says EEGfMRI_VU/NIH data “will be released”; MICCAI metadata says N/A. Internal testing data are used for checkpoint selection. | Optional related work; not a required comparator. |

No second candidate in this bounded top-conference screen has both a verified official runnable alignment evaluator and a stronger fit than BrainFLORA. NATVIEW and prior NeuroSync-selected OpenNeuro cohorts remain deferred, not selected solely from the previous shortlist.

## Fair comparison protocol

First reproduce BrainFLORA’s modality-specific paper retrieval protocol with its named gallery, cohort, subject list, split, candidate count, seed, and checkpoint. Name the paper version and exact config. The released evaluator samples distractors per query; its k-way values cannot silently be compared with all-gallery retrieval or another candidate policy. Checkpoint evaluation and retraining are distinct claims.

For a later independent-foundation-encoder comparison, freeze the same encoders, share the same permitted calibration pairs and candidate gallery, keep test participants/stimuli disjoint according to the claim, and use identical pair budgets. Include stimulus-ID, subject-ID, run/session, timing, and nuisance controls. BrainFLORA is a task/protocol baseline, not a matched independent-pretraining method.

## Novelty and ICME separation

BrainFLORA aligns modality-specific neural encoders to image/text semantic targets and trains a shared projection model; it is not low-pair alignment of independently pretrained neural foundation encoders. CineSync combines paired EEG/fMRI and semantic video/text alignment inside video generation. Brain-OF and UBM jointly/universally pretrain heterogeneous signals rather than studying calibration efficiency between fixed independent encoders. Platonic Reasoning motivates shared structure but is not a neural benchmark. The ACM MM direction focuses stimulus-level semantic retrieval and cross-modal transfer; ICME remains continuous EEG-to-BOLD prediction and EEG representation transfer. This distinction is plausible, not finalized.

## Resources and blockers

BrainFLORA’s four relevant checkpoint files have metadata sizes about 1.30 GB combined (not downloaded); the whole HF bundle advertises 102 GB, not a retrieval-only subset. THINGS-EEG2 NEMAR lists 241 GB for the full release. CineBrain’s HF card lists 141 GB. These are source metadata, not measured local storage. Exact retrieval subset/cache sizes require an authorized manifest plan; no exact local estimate is asserted.

Brain-OF Base is the preferred initial frozen encoder (about 204 MB checkpoint metadata); its weights are CC BY-NC 4.0 and its code Apache-2.0. UBM checkpoint sizes and inference timing were not established. CineSync reports MFE training on one H100 and diffusion stage on four H100; two A6000s/240 aggregate hours do not establish faithful reproduction feasibility. No GPU hours were used or authorized.

Resource gaps disclosed before documentation: CBrain training data are not released through its official route; Brain-OF Huge’s HF card has no weight file despite collection/repository language advertising it; BrainFLORA’s linked bundle omits EEG neural signals, requiring separate THINGS-EEG2 sourcing. These block those assumptions, not source qualification of BrainFLORA.

## Stop point

MM-1.1R ends at qualification. No architecture, preprocessing implementation, or experiment launch is authorized. Proposed next stage, only after review: a narrowly scoped BrainFLORA checkpoint retrieval plan with exact manifest and split gate.
