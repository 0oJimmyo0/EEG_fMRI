# CineBrain / CineSync source audit

Sources: [CVPR/CineBrain project](https://jianxgao.github.io/CineBrain/), [arXiv paper/version history](https://arxiv.org/abs/2503.06940), [official code](https://github.com/yanweifu-sii/CineBrain), [dataset card](https://huggingface.co/datasets/Fudan-fMRI/CineBrain), [CineSync weights](https://huggingface.co/Fudan-fMRI/CineSync).

Inspected code revision: `f8b8ab2f210d30caacaab6c77518a52ffa6977a9` (GitHub main, late November 2026). The GitHub source tree has no clear repository license file and the CineSync model-card license metadata was not established; both remain UNKNOWN pending confirmation. The CVPR 2026 paper title is “CineBrain: A Large-Scale Multi-Modal Audiovisual Brain Dataset for Brain-Conditioned Video Generation.” The arXiv record’s earlier title/version must not be conflated with proceedings metadata.

## Data and temporal structure

The paper describes six participants, 20 runs/episodes per participant, around 18 minutes each, with simultaneous MRI-compatible 64-channel EEG, fMRI and ECG during audiovisual viewing. EEG is sampled at 1 kHz, fMRI TR is 0.8 s; paper reports trigger-based synchronization. The study uses a 4-second lag convention for BOLD. These are paper-reported timing facts, not an independent audit of every released run’s clock, discarded samples or interruptions. EEG preprocessing is described as 0.1–30 Hz bandpass, 50 Hz notch, QRS/ECG artifact treatment and ICA; fMRI derivatives use fMRIPrep. Six participants limit independent-participant statistics.

Paper split descriptions use common episode subsets across participants but participant-specific episode sets for the remaining episodes; test clips derive from held-out episode portions. This supports stimulus/run generalization questions only when identities and participant leakage are explicitly audited. It does not provide an independent confirmation cohort.

The HF card lists 141 GB total, preprocessed EEG and fMRI products, video products and six-subject model artifacts; raw fMRI is not listed uniformly for all participants. A CIFTI derivative is linked through an external ModelScope route, but exact fsLR 91k layout, ordering and compatibility were not verified. No arrays were downloaded.

## MFE implementation and benchmark boundary

The official repo’s `sgm/modules/encoders/modules.py`, class `BrainmbedderCLIP`, combines custom EEG/fMRI encoders. Training code computes paired EEG–fMRI contrastive loss and each modality’s image/text semantic losses; embeddings are fused for the conditional video-generation model. `configs/cogvideox_5b_lora_brain_va.yaml`, `configs/sft_5b_brain_va_clip.yaml`, `train_video_fmri.py`, `finetune_multi_gpus.sh`, and `inference.sh` are present.

This is real model/training source, but no standalone paper-native retrieval evaluator was found. Reported comparisons are embedded in video reconstruction/generation tasks that rely on CogVideoX-5B and associated VAE/T5/SigLIP components. A retrieval score from a newly built evaluator would be a new task, not reproduction of the published CineSync metric. MFE checkpoint-only encoding may be technically possible, but the source does not establish a paper-native independent metric. The paper reports Stage 1 MFE training on one H100 and Stage 2 full model training on four H100s; this does not prove those jobs fit two A6000s/240 GPU-hours.

## Foundation-model compatibility

UBM EEG preprocessing (200 Hz, channel positions and its required temporal window) may be possible from the continuous release after source-compatible channel mapping. UBM fMRI requires its native surface/grayordinate construction; an external CIFTI link is insufficient proof of exact template/order. Brain-OF accepts processed channel/ROI sequences but needs its own documented transformations; arbitrary released features are not automatically compatible. Both remain conditional pending later source manifest and smoke testing.

## Qualification

Simultaneous acquisition: VERIFIED as reported by paper and dataset documentation; run-level timing audit: PARTIAL. Dataset/checkpoint route: PARTIAL (public metadata, no downloads; checkpoint use license unclear). Standalone paper-native retrieval: not located. Full video pipeline training feasibility on available hardware: BLOCKED/unverified. CineBrain is therefore a conditional physiological direction, not the mandatory primary baseline.
