# First proposed official baseline reproduction

**Proposal only. Not authorized or executed.** This bounded task is intended to verify BrainFLORA's task-native retrieval pathway; it does not test the final NeuroPlatonic hypothesis.

## Candidate procedure

- **Paper:** BrainFLORA, “Uncovering Brain Concept Representation via Multimodal Neural Embeddings,” ACM MM 2025 proceedings; separately preserve arXiv v1 (2025-07-13) and v3 (2026-11-30) claims. In the v1 Table 1, the fMRI 100-way row reports BrainFLORA-uni top-1/top-5 26.33%/57.33% and BrainFLORA-multi 28.33%/63.33%. These are candidate reference values only; do not compare until current checkpoint names/metric implementation are mapped to those rows.
- **Official source:** `https://github.com/ncclab-sustech/BrainFLORA`; source revision recorded by recovered audit: `531a97f0f761452596e93fc3bf6650b4cc706098` (current main at audit time, not necessarily proceedings-era code). Before execution, compare the target revision with proceedings release and pin exact Git tree.
- **Relevant files:** `eval/reproduce_retrieval.py`; `docs/REPRODUCTION.md`; the matching paper-era config and fMRI data loader; `paper_fixed.yaml` only if confirmed to represent the selected paper table. Current README documents checkpoint evaluation and separate training scripts; retrieval does not invoke diffusion generation or captioning.
- **Smallest task candidate:** fMRI-only, single-modality checkpoint evaluation. Current official script supports `--models single --modalities fmri`; do not pass all modalities merely because README's combined example does. Use `--batch-size 128` only after matching the paper's current documented command/config; retain default seed and all declared k-values unless exact paper recipe specifies otherwise.

## Inputs and target metric

- **Data products:** exact official THINGS-fMRI preprocessed neural input and matching THINGS-Images gallery/features required by the selected evaluator/config. The BrainFLORA HF bundle is the first metadata source; file manifest must establish the exact paths and checksums. Do not fetch raw or unrelated modalities.
- **Checkpoint:** current evaluator's fMRI single-modality checkpoint and, only if its paper mapping is established, the unified checkpoint. Recovered metadata lists the former as 482,197,094 bytes; the evaluator parser also names `--fmri-checkpoint`, `--unified-checkpoint` and `--unified-depth`. The README training example names `fmri_01-18_01-35_150.pth` for a training encoder, but do not assume this is the right evaluation checkpoint. Exact checkpoint-to-proceedings mapping and per-file license remain unresolved; no weight is selected yet.
- **Expected input:** use official loader outputs as specified by the pinned code/config (paper/recovered audit reports 1,280 selected voxels; re-check data order, normalization, temporal/repetition aggregation and exact shape against source before approval). The code's expected interface, not a guessed array shape, is authoritative.
- **Target:** per-subject visual retrieval top-1 accuracy at the official candidate counts (current evaluator defaults k=2,4,10,50,100,200; it samples k−1 distractors and includes the true label). For the proceedings-era fMRI target, map its 100-way top-1/top-5 metric to BrainFLORA-uni 26.33%/57.33% and BrainFLORA-multi 28.33%/63.33% in arXiv v1 Table 1, while confirming the proceedings version values. The current evaluator defaults do not include k=100 in its parser defaults; therefore an authorized run must explicitly set `--k-values ... 100` after confirming the official intended candidates and table mapping. Do not compare to all-gallery retrieval or another candidate policy.

## Required preflight and verification

1. Freeze proceedings PDF/version, exact table, code revision, config, checkpoint filename/hash/license, dataset release, gallery and split manifest.
2. Read the pinned README, reproduction notes, evaluator, data-loader/preprocessing code, relevant configs, paper/supplement and data/checkpoint cards.
3. Independently compare source split, labels, query/gallery identity, subject count, candidate policy and aggregation against paper. Resolve current v3 vs proceedings discrepancies.
4. Verify all expected paths/shapes, finite values, channel/voxel/image ordering, normalization and loaded checkpoint state from an authorized tiny sample once data access is separately approved.
5. Declare numerical tolerances and exact reproduction classification before metric comparison. Independently recompute retrieval from saved features/logits and report participant-level scores and exact candidate sampling seed.
6. If the chosen file manifest cannot provide exact required inputs, if checkpoint correspondence/licensing is unclear, or if the official evaluator's candidate semantics cannot match the table, stop as BLOCKED/PARTIAL without substituting a hand-built evaluator silently.

## Resource estimate and stop conditions

- **GPU:** 0 in current scope. For a future approved run, propose a hard cap of 2 aggregate A6000 GPU-hours for the first fMRI-only evaluation smoke; runtime and peak memory are UNKNOWN and must be measured. Stop at the cap or any source/data/provenance mismatch.
- **Storage:** current metadata advertises about 102 GB for the complete HF bundle and about 482 MB for an fMRI checkpoint. These are source metadata only. Do not download the bundle by default. First enumerate exact fMRI subset/gallery/checkpoint sizes and calculate temporary/cache requirements; if subset bytes cannot be separated, return for a revised approval.
- **Other:** no training, diffusion, image generation, LoRA, unified-model training, MEG/EEG execution, full-gallery expansion or Slurm. If official table requires training or all modalities, this proposal no longer applies; request a new protocol decision.

## Scientific interpretation boundary

This first task would reproduce or partially reproduce an existing neural-to-image semantic retrieval result. It would qualify a benchmark parent and data path. It does not establish EEG–fMRI paired alignment, independent foundation-model compatibility, participant generalization beyond the paper split, or novelty of predictive view learning.
