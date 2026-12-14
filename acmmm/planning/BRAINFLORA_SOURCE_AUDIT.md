# BrainFLORA source audit

Sources: [ACM MM DOI](https://doi.org/10.1145/3746027.3754996), [arXiv versions](https://arxiv.org/abs/2507.09747), [official repository](https://github.com/ncclab-sustech/BrainFLORA), [reproduction guide](https://github.com/ncclab-sustech/BrainFLORA/blob/main/docs/REPRODUCTION.md), [retrieval evaluator](https://github.com/ncclab-sustech/BrainFLORA/blob/main/eval/reproduce_retrieval.py), [HF bundle](https://huggingface.co/datasets/LidongYang/BrainFLORA).

Inspected revision: `531a97f0f761452596e93fc3bf6650b4cc706098` (main, 2026-11-30). The code repository declares MIT for source code; the linked HF bundle’s terms for each checkpoint/data product require file-level review and are not assumed from code licensing. ACM MM 2025 is the proceedings publication; arXiv v1 is July 2025 and current v3 is dated 2026-11-30, with updated analyses/splits. The inspected README announces updates for that version. Do not attribute every current split/config detail to the proceedings without mapping the corresponding version/appendix.

## Source inventory and protocol

Relevant files exist: `eval/reproduce_retrieval.py`; `docs/REPRODUCTION.md`; `config.yaml`, `paper_fixed.yaml`, `clean.yaml`, `fmri_unseen.yaml`; `train/train_unified_encoder.py`; modality model/data modules and preprocessing utilities. The evaluator loads released single/unified checkpoints, builds modality datasets and image galleries, forwards neural examples, computes contrastive loss, and writes subject/mean CSV/JSON plus paper comparison JSON. This is checkpoint evaluation, not full training reproduction.

For each query, the evaluator samples k−1 distractors from other gallery labels and appends the true label. It reports top-1/top-5 at candidate counts, with a seeded Python/NumPy/Torch setup. These values are not equivalent to all-gallery retrieval or a different candidate protocol. Defaults include 10 EEG, 4 MEG and 3 fMRI participants. The script was not run.

Modality-specific encoders align neural representations to CLIP image/text semantics. The unified model adds shared multi-tower projection over modality encoders and uses common semantic targets across modality batches. This is not time-paired EEG-fMRI training. It is a semantic retrieval parent, not the proposed pair-efficient independent-foundation method.

Official config specifies EEG 63 channels, one second at 250 Hz; fMRI selects 1,280 voxels. MEG config distinguishes 271 raw sensors from model dimension 222 after data processing; exact derivative mapping must be checked before reproduction. Cohorts are separate: THINGS-EEG2 (10 participants), THINGS-MEG (4), THINGS-fMRI (3), sharing stimulus concepts/images, not participants or simultaneous acquisition. Paper locations: §3.1 (architecture), §3.2 (objective), §4.1.1 (datasets), §4.1.2 (implementation), §4.2 and Table 1 (retrieval), Appendix D (evaluation details), Appendix B.3 (unseen-concept fMRI). The paper’s original EEG/MEG split uses 1,654 train concepts and 200 test concepts; fMRI has 720 train concepts and 100 test images, with possible train/test concept overlap in the original setting. Current repository also has validation/clean/unseen variants; name the exact config.

## Checkpoints and data

HF metadata lists EEG, MEG, fMRI single checkpoints and one unified checkpoint. Listed file sizes are 79,718,708; 71,605,492; 482,197,094; and 662,960,041 bytes (about 1.30 GB combined; metadata only). The full HF bundle advertises about 102 GB. It contains fMRI/MEG products and cached CLIP retrieval features, but no EEG neural signal directory. EEG evaluation requires separate THINGS-EEG2 data and compatible preprocessing; the linked bundle is not a complete three-modality reproduction package.

Current official reproduction documentation reports released-checkpoint/paper-value differences, fMRI feature-order issues, a 17-concept MEG mismatch, and that the released unified checkpoint is not the paper’s `BrainFLORA-multi` checkpoint. These are author-reported caveats, not independently reproduced findings.

## Retrieval-only dependencies

The evaluator does not call diffusion, SDXL, image generation, or captioning. It needs neural inputs, target features, encoder code and weights. Generic data modules import `diffusers.utils`, so the Python diffusers package may be needed even though a diffusion model/weights are not. Captioning-specific Shikra is outside the retrieval evaluator. Minimum environment is unverified; none was installed.

## Qualification

Official source and evaluator existence: VERIFIED. Execution/metric reproduction: NOT PERFORMED. Paper-to-current-code equivalence: PARTIAL. EEG full data in linked HF bundle: absent; separate public THINGS-EEG2 route exists. Original same-subject train/test does not establish independent-participant generalization. Integrating independently pretrained encoders is a new method and cannot be called BrainFLORA reproduction.
