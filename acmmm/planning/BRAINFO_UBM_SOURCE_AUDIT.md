# Brain-OF and Universal Brain Model source audit

Sources: [Brain-OF paper](https://arxiv.org/abs/2602.23410), [official Brain-OF repo](https://github.com/HanningGuo/BrainOF), [checkpoint collection](https://huggingface.co/collections/han-ning/brain-of), [Base card](https://huggingface.co/han-ning/Brain-OF-Base), [Huge card](https://huggingface.co/han-ning/Brain-OF-Huge); [official UBM repo](https://github.com/facebookresearch/universal-brain), [UBM Base weights](https://huggingface.co/facebook/universal-brain-base).

Inspected revisions: Brain-OF `4b6f4e11f928ea9659c66d0b77871d8c2f0e624c` (main, 2026-12-03); UBM `8bb91c7dfe6336eb3839436aee4568d4b9bad0ed` (main, 2026-12-09). No weights were downloaded.

## Brain-OF

Official repository advertises Base/Large/Huge and supports EEG, fMRI, MEG and multimodal tasks. Paper locations: Brain-OF §3.1–3.2 (architecture/pretraining), §4.1–4.2 (datasets/setup), §4.5/Table 4 (multimodal tasks), Appendix A.2 (pretraining data) and A.3 (downstream tasks). Base HF card lists a 204,450,919-byte weight file, 47.5M total / 21.5M active parameters, 12 layers, 256-dimensional representation and 64-point patches; model card states CC BY-NC 4.0. Code license is Apache-2.0. Large weights are listed. The Huge HF repository has metadata/license/logo but no checkpoint file: Huge weights are not verified available. The authors’ pretraining summary reports 37 datasets, 5.87M samples and 32,278 participants; exact inclusion for an individual released checkpoint is not fully established.

Native processing is code-driven: EEG examples are channel-by-time signals passed through transforms and 64-point patch tokenization; fMRI is processed as ROI/channel time series, not arbitrary latent vectors. Base maximum sequence is 2,048 tokens. Dataset-specific channel selection, filtering, resampling, normalization and segmentation are in `dataset_maker/` and transform code. Exact compatibility must follow those functions, not just matching shape.

The official `configs/BrainOF_Base_LEMON_multimodal.yaml` and `dataset_maker/make_LEMON.py` describe a same-subject LEMON age-classification example. LEMON EEG and fMRI are independently acquired; `transform2multimodal.py` randomly selects a matching subject’s modality window. It is not same-time pairing or cross-modal retrieval. `configs/BrainOF_Base_Pretraining.yaml` includes `LEMON_EEG` and `LEMON_fMRI`, so LEMON is not a clean unseen foundation-model evaluation. The file also defaults to CamCAN in active `unimodal_datasets`/`multimodal_datasets` while LEMON alternatives are commented; exact task data construction must be resolved before reproducing the advertised LEMON example.

## Universal Brain Model

Official processors/configs provide distinct EEG and fMRI pathways. EEG uses 200 Hz, channel positions in MNI305 coordinates, filtering/scaling and an 8-second context with channel/time patches. fMRI pathway expects standardized volumetric-to-fs_LR projection and 91,282 grayordinates in a fixed cortical/subcortical ordering, 1 Hz time series, 16-second context and a 5-second hemodynamic shift; parcel/patch tokens derive from Glasser regions. Arbitrary ROI vectors are not native UBM fMRI inputs.

Released model sizes (xtiny/tiny/small/base) are distinct from the flagship paper model. Code license is MIT; weights are CC BY-NC 4.0 per model cards. Config/source study lists include THINGS datasets, but exact released-checkpoint exposure and subset membership remain UNKNOWN PRETRAINING OVERLAP for held-out claims. CineBrain’s listed CIFTI product is not verified to match the UBM template/order. BrainFLORA’s 1,280-voxel derived input is not native UBM input; original BOLD plus projection workflow would be required.

## Qualification

Brain-OF Base and UBM are conditional frozen encoders, not direct alignment baselines. Native inference compatibility is documentation-level only; no successful inference is claimed. Core comparator use requires source-matched preprocessing, checkpoint-specific pretraining overlap audit, license confirmation, and later authorized smoke tests. LEMON multimodal age classification is not accepted as a synchronized alignment benchmark.
