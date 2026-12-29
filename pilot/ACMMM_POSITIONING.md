# ACM MM 2027 — distinct research direction (deferred until ICME decision)

> **R0 historical label (2026-12-18):** Superseded historical ACM MM planning
> text. Actual read-only ACM MM scope is on `codex/acmmm-mm11` and summarized in
> `../docs/CROSS_PROJECT_BOUNDARY.md`; current ICME scope is
> `../PROJECT_SCOPE.md`; authorization is `../CURRENT_STAGE.md`.

**Priority:** ICME first. No implementation or new datasets on the ACM MM track until the December ICME gate, unless explicitly approved. April 2027 is a planning window, not a verified submission deadline; official 2027 dates and policies must be rechecked.

**Baseline-first requirement:** [BASELINE_FIRST_WORKFLOW.md](BASELINE_FIRST_WORKFLOW.md) defines the deferred comparator registry and sequential reproduction gates. Establish the native retrieval/anchor/reference method before proposing physiological view learning or a new alignment architecture. Freeze the matched protocol and introduce one change at a time.

## Positioning

Working title: **Pair-Efficient Alignment of Neural Foundation Representations under Modality-Specific Observability**.

Central question: can independently pretrained EEG and fMRI encoders acquire a compatible, functionally useful shared geometry with limited synchronized data while preserving modality-specific information? EEG and fMRI are complementary physical sensors, not interchangeable views; unpaired pretraining alone cannot establish complete correspondence. This is a multimodal representation-learning problem, not another EEG-to-ROI regression study.

Why multimedia researchers care: scarce paired observations, heterogeneous sensor representations, missing-modality inference and representation transfer across independently trained encoders. If using naturalistic audiovisual recordings, establish real stimulus-related retrieval or transfer utility with stimulus-only and within-stimulus controls, not merely add a media dataset to a neuroscience paper. No claim of thought decoding or full fMRI recovery.

## Scientific novelty gate

Review [Platonic Reasoning](https://arxiv.org/abs/2611.41696), [UBM](https://github.com/facebookresearch/universal-brain), [NeuroSync-Bench](https://arxiv.org/abs/2612.10634), [BrainFLORA](https://arxiv.org/abs/2507.09747), [Brain-OF](https://arxiv.org/abs/2602.23410), [semi-supervised EEG–fMRI connectivity translation](https://papers.miccai.org/miccai-2026/0130-Paper0924.html), and other direct competitors. None of shared backbone, fusion, contrastive alignment, HRF correction, or independent-view training is a standalone novelty claim. UBM already reports cross-device prediction and fusion; NeuroSync-Bench already studies retrieval; Platonic Reasoning already uses held-out alignment for view selection.

Candidate contribution: an empirically justified physiology-aware view selection mechanism that preserves accessible spectral/temporal information and improves pair efficiency for actual EEG/fMRI latent alignment. Method is provisional. Compare matched generic view learning, nonlearned augmentation, PCA/CCA/reduced rank, paired contrastive and supervised mapping; count paired data used in selection as well as calibration. If learning does not exceed strong controls or yield a substantive generalizable insight, do not force a method paper.

## Reuse without duplicate publication

- ICME owns continuous EEG-to-BOLD prediction, preprocessing × pretraining, paired supervision trade-off, and any validated prediction robustness readout.
- ACM MM owns a new latent alignment question, actual EEG and fMRI pretrained anchors, independently learned transferable geometry, pair-budget-aware view selection, retrieval and functional cross-modal transfer.
- Share loaders, verified preprocessing, calibration/evaluation code and baselines with attribution. Do not reuse primary figures/tables or present ICME results as a new contribution. A new backbone or extra dataset alone is not a second paper.
- If ICME is rejected, consider a single integrated manuscript only after review ends; if accepted, cite/disclose as required and establish substantive novelty. Do not submit substantially overlapping work simultaneously. Recheck conference policies.

## Conditional milestones

January: audit UBM/independent fMRI anchor compatibility (one CineBrain participant), independent EEG provenance, NATVIEW and naturalistic paired recordings; define fixed targets and native processors. February: preprocessing-matched LeJEPA and unpaired data scale only if warranted, then one novel information-preserving alignment mechanism; compare reference-style maps and actual PVS candidate selection with counted pairs. March: independent-cohort and cross-backbone tests, paired efficiency, both-direction same-run retrieval and functional transfer with nuisance/time/stimulus controls; freeze and write by late March. See PUBLICATION_ROADMAP.md for dates and budget.

Do not reuse ICME test outcomes for ACM MM method selection and then claim the same cohort is independent. Use separate development and confirmation data for the new question. All results to date concern fixed ROI prediction or exploratory latent probes, not validated two-foundation-model alignment. No new experiment completed here.
