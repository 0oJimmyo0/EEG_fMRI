# Research direction comparison

> **Historical MM-1.1R record.** The semantic-first recommendation in this file is retained with its original evidence and rationale. V2 revises the future primary candidate to simultaneous physiological alignment, conditional on native input and synchronization gates; see `RESEARCH_POSITIONING_V2.md` and `REVISED_DATASET_PORTFOLIO.md`.

| Dimension | A — semantic Platonic alignment | B — physiological Platonic alignment | C — participant-level multimodal transfer |
|---|---|---|---|
| Main data | THINGS-EEG2, THINGS-fMRI, THINGS-Images; separate participants/acquisitions | CineBrain simultaneous EEG/fMRI/ECG, audiovisual naturalistic viewing | LEMON EEG/fMRI from the same people but separate recordings |
| Parent paper | BrainFLORA ACM MM 2025 | CineBrain/CineSync CVPR 2026 (scientific parent, not ready standalone retrieval baseline) | Brain-OF multimodal LEMON age-group example (not an alignment task) |
| Supported starting task | Brain-to-image retrieval from released checkpoint evaluator | Published video reconstruction/generation; direct pair-efficient retrieval would be a new evaluation | Participant-level classification with nonsimultaneous modality samples |
| Scientific question | Can independent neural encoders acquire compatible stimulus semantics from few shared stimulus labels/pairs? | Can fixed modality encoders align same-run neural dynamics with few synchronized pairs? | Can independent features improve participant-level transfer with limited labels? |
| Strength | Traceable retrieval code, public stimuli and multiple unimodal neural cohorts | True simultaneous neural recording, audiovisual tasks, ECG and timing relevance | Potentially lower timing burden and an existing joint-modality training example |
| Limitation | Stimulus-aligned across separate subjects is not same-state physiology; BrainFLORA split/checkpoint caveats; native independent fMRI foundation-model path unresolved | Only six participants, larger generation stack, no standalone paper-native retrieval metric | Does not test time-specific correspondence; Brain-OF pretraining includes LEMON; incremental classifier risk and weaker multimedia/Platonic fit |
| Recommendation | **One provisional primary direction** | **One conditional secondary direction** | **Not a primary direction; retain only as supporting work if a specific transfer hypothesis survives review** |

## Primary direction details

Use BrainFLORA as the main experimental parent and reproduce its single-modality retrieval checkpoint protocol first. Mandatory data are THINGS-EEG2, THINGS-fMRI and the exact THINGS-Images gallery needed by the protocol. MEG is optional. Use frozen independent EEG/fMRI encoders only after their native preprocessing and pretraining overlap are established. The novelty question is calibration efficiency and predictive/shared representation under limited shared-stimulus supervision, with unseen stimulus and cross-subject claims separated. Do not call this synchronized physiology.

## Secondary direction details

Use CineBrain only if a future run manifest confirms continuous modality products and exact synchronization, and if a pre-registered evaluation can hold out people and stimulus segments without leakage. Distinguish any new retrieval score from published CineSync video reconstruction. A no-generation frozen-encoder benchmark might lower compute but is not a released paper-native task. Because n=6, treat participant-level statistics as exploratory unless powered/replicated elsewhere.

## Models and first comparison

First reproduce BrainFLORA’s official single-modality checkpoint retrieval with exact paper-version/split mapping. Then, subject to approval, compare Brain-OF Base and UBM encoders as frozen anchors under a matched gallery, participant/stimulus split, and calibration-pair budget. BrainFLORA task-specific encoders should remain a protocol baseline, not be mislabeled as independent foundation encoders. UBM requires native fMRI surface conversion; Brain-OF requires its documented signal transforms. LaBraM/CBraMod can be added only after exact channel/window compatibility and checkpoint provenance are re-audited; they are not required to qualify the initial direction.

Fairness requires identical train/validation/test stimulus identities, candidate sets, participant boundaries, pair budgets, target modalities, and nuisance controls. Report the task-specific BrainFLORA checkpoint separately from frozen foundation encoders. Include random/stimulus-ID/subject-ID controls and avoid making same-run retrieval a neural-specificity claim without controlling stimulus and run identity.

## Novelty and relation to ICME

Relative to BrainFLORA, the potential contribution is not another semantic neural-to-image model: it is whether independently pretrained heterogeneous neural representations can be calibrated with few shared observations, and whether predictive view learning improves transfer. Relative to CineSync, the goal is representation alignment rather than conditioned video generation. Relative to Brain-OF/UBM, the question is low-pair compatibility between independently pretrained anchors rather than joint foundation-model pretraining. Platonic Reasoning is motivation, not direct empirical validation. Separation from ICME is maintained if ACM MM focuses stimulus-level semantic retrieval/transfer rather than continuous EEG-to-BOLD prediction.

## Resource outlook and unresolved issues

Metadata gives 241 GB for THINGS-EEG2 full release; BrainFLORA HF bundle 102 GB; CineBrain 141 GB. Retrieval-only subsets are unknown. BrainFLORA retrieval inference plausibly fits a single 48 GB A6000 but is unmeasured; Brain-OF Base/UBM extraction also unmeasured. Full CineSync training was reported on one H100 for MFE and four H100s for full video model, so it is not selected for the provisional 240-hour budget. No resource estimate authorizes execution.

Unresolved: exact paper/checkpoint correspondence; separate EEG data product/provenance; model-pretraining overlaps; image rights; candidate protocol choice; CineBrain run-level timing and CIFTI ordering; Brain-OF Huge missing weights; CBrain missing data. Research direction remains provisional until team review.
