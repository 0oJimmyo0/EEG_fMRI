# ICME 2027 — positioning and scientific contribution (active decision gate)

> **R0 historical label (2026-12-18):** Early exploratory pilot positioning,
> not current ICME/ICML working scope. Current scope is `../PROJECT_SCOPE.md`;
> current authorization is `../CURRENT_STAGE.md`; see
> `../docs/LEGACY_INDEX.md`. Do not execute commands from this historical file.

**Updated December 11, 2026.** Read this before allocating experiments. This document defines the question, intended audience, novelty and evidence required. [ICME_EXPERIMENT_PLAN.md](ICME_EXPERIMENT_PLAN.md) is the execution specification; [BASELINE_FIDELITY.md](BASELINE_FIDELITY.md) defines comparator fidelity; [PUBLICATION_ROADMAP.md](PUBLICATION_ROADMAP.md) defines dates and separation from ACM MM. All results remain exploratory; no test access or expanded calibration is authorized here.

## Paper in one sentence

**Do unimodally pretrained EEG representations reduce the paired supervision required for cross-modal BOLD prediction, and how does input compatibility condition that advantage?**

Working title: **Do EEG Foundation Models Transfer Across Modalities? A Data-Efficient Study of EEG-to-fMRI Prediction.** If a robustness readout is validated, consider a method-centered title; do not claim improvement before evidence.

## Motivation: why the audience should care

1. Multimodal sensing often has abundant unimodal data but scarce synchronized observations. EEG and fMRI are a concrete high-value instance: simultaneous scans are expensive, and the signals differ in temporal resolution and physical observability.
2. Large unimodal pretrained encoders might reduce the need to collect paired training examples. But downstream unimodal performance is not proof of cross-modal usefulness, and expensive full fine-tuning may not be justified when paired samples are scarce.
3. Acquisition and preprocessing differences can alter a representation and thereby change the apparent benefit of pretraining. A fair benchmark must distinguish representation quality from input compatibility and calibration effects.
4. If frozen representations can be adapted with inexpensive readouts at small paired budgets, that would support accessible neural multimodal research and missing-modality feature estimation. This is a research use case, not clinical deployment, diagnosis, recovery of unobservable neural information, or replacement of MRI.

Venue fit: multimodal signal processing, representation reuse and transfer between heterogeneous sensors; ICME's [2027 call](https://2027.ieeeicme.org/authors/call-for-papers) includes ML-based multimedia, multimodal media computing and emerging applications. EEG–fMRI alone is not a guarantee of fit. Make the general paired-scarcity / input-compatibility problem clear without inventing a video or BCI application.

## Introduction logic (draft, conditional)

Paragraph 1: Multi-sensor models require synchronized data, often expensive. Reusing large unimodal encoders could lower this burden. EEG–fMRI provides a demanding example because electrical and hemodynamic measurements have different observable content and timescales.

Paragraph 2: Task-specific EEG-to-fMRI translation exists; general EEG foundation models are trained for other tasks, and recent cross-modal benchmarks find modest transferable signals. The actionable question is not whether any correspondence exists, but whether pretraining reliably improves continuous prediction relative to physiological features, random features and supervised models at matched paired budgets. Input processing may change this conclusion.

Paragraph 3: We design a matched-subject protocol separating preprocessing, pretrained initialization, backbone, temporal readout and calibration budget. Our exploratory pilot found that centered 1–45 Hz input changed frozen LaBraM correlation from 0.190 to 0.267 on the same development group, whereas band-power correlation remained about 0.258. This motivates a factorial replication, not a claim of generality or a causal explanation. Quantify uncertainty and compare with faithful task-specific models.

Paragraph 4: State actual contributions after results are frozen. Candidate contributions: (i) controlled evidence on the preprocessing-by-pretraining interaction in continuous cross-modal prediction, (ii) paired-data efficiency and compute/accuracy comparisons against strong supervised and nonlearned controls, (iii) explanation of temporal/spectral complementarity and, only if validated, a simple preprocessing-consistency readout. Independent replication and held-out results establish scope. No placeholder positive conclusions in final abstract.

## Novelty boundary and literature decision

| Work | Overlap / already established | Required distinction |
|---|---|---|
| [NeuroBOLT, NeurIPS 2024](https://arxiv.org/abs/2410.05341) | Spectral and spatiotemporal learned translation | Quantify actual pretraining benefit and calibration efficiency with continuous targets |
| [UnEBOLT, MIDL 2026](https://proceedings.mlr.press/v315/li26g.html) | Unified multi-region translation and functional connectivity reconstruction | Do not claim first multi-ROI or efficient whole-brain model; audit availability and matched-budget feasibility as strong comparator |
| [MARBLE, MICCAI 2026](https://papers.miccai.org/miccai-2026/0612-Paper4437.html) | Lightweight ROI-conditioned BOLD decoding | Not another decoder architecture; clarify LaBraM adaptation and show independent generalization, explicit concerns in published reviews |
| [NeuroSync-Bench, Dec 2026](https://arxiv.org/html/2612.10634v1) | Eight-dataset leakage-aware retrieval, frozen FM comparisons, context mismatch, HRF/ridge, nuisance and lag controls | Strongest novelty threat. Continuous regression, paired calibration curves and factorial preprocessing/pretraining contrasts. Appendix G leaves retrained synthesis models to future work. Not first general benchmark or first evidence of limited FM transfer. |
| [Banded ridge](https://pmc.ncbi.nlm.nih.gov/articles/PMC9807218/) and standard augmentation/consistency regularization | Feature-group weighting and robustness | Optional readout is an application, not novel optimization math; compare to existing variants |
| [Platonic Reasoning](https://arxiv.org/abs/2611.41696) | View-induced alignment and linear calibration | Reserve actual independently learned cross-modal representation geometry for ACM MM; not a claim of this paper |

Before code expansion, inspect exact methods and evaluation settings of these papers and recent related work (especially EEG–fMRI semi-supervised/low-pair prediction). Record source revision, task, train/validation/test, calibration budgets, preprocessing and overlap with our claims. The current overlap audit is preliminary, not proof that the topic is novel. If a prior paper already answers our central question under similar controls, sharpen or drop that claim. Check availability of official UnEBOLT and MARBLE code/weights; if feasible prioritize at least one modern joint-output comparator alongside official NeuroBOLT; otherwise explicitly state unavailability or why comparison is incompatible. Do not substitute speculative implementation or quote unmatched numbers as results.

## Claim-to-evidence contract (prioritize these, not experiment count)

| Claim candidate | Decisive evidence | Falsifying result / fallback |
|---|---|---|
| Pretraining advantage depends on input compatibility | Factorial centering × filtering, matched pretrained/random architecture, both backbones, participant-level difference-in-differences under calibration-only model selection, held-out and independent replication | If only one encoder responds, report encoder-specific sensitivity; no universal claim |
| Frozen pretraining reduces paired data requirements | Matched 2/4/8/12 curves if approved; same subjects/minutes, same target; pretrained vs random, spectral, supervised and task-specific references; report compute and error calibration | If curves cross, report regime-specific trade-off; if no benefit, a carefully replicated negative finding may be useful but not claim efficiency |
| Temporal representation carries transferable signal | Matched ordered/shuffled/global pooling, fixed support, timing controls, optional layer probes after harmonization | If shift or nuisance controls explain score, no neural-specific claim |
| Context complements spectra | Simple and banded fusion, leave-one-space-out held-out squared-error improvement; matched dimensions, calibration and metrics | If fusion only improves r at expense of R²/variance, report trade-off rather than superiority |
| Optional readout improves robustness | Same features and pair budget vs standard ridge, view averaging, stacked augmentation and banded ridge; reference / alternate / worst-view and independent replication | If no reproducible gain, omit method; do not add arbitrary modules |

Primary endpoint participant-macro ROI Pearson r; both R² references, RMSE, prediction variance and bias mandatory. State all units/selection objectives. Consider functional connectivity as secondary only if justified by exact target and comparator protocol; do not claim FC reconstruction novelty (UnEBOLT). Report actual paired exposure including historical and selection data. Repeated draws are not independent participants. Controls for temporal autocorrelation and nuisance where available, no causal forecasting with offline FIR. Five dev participants repeatedly consulted; final held-out evaluation once only after explicit approval. Do not infer neural specificity without nuisance controls.

## Paper-quality gates

- **Dec 13 positioning gate:** one-sentence contribution, explicit nearest-work gap, falsifiable claim/evidence map, comparator code feasibility, and independent-data access plan. No more exploratory architecture work until this is coherent.
- **Dec 17 feasibility gate:** fair supervised comparator smoke, second backbone and key factorial cells, replication pipeline QA; if modern comparator or external cohort blocked, narrow claims and seek PI review.
- **Dec 21 submission gate:** meaningful and consistent effects across backbones, budget sensitivity if approved, evidence under grouped selection, independent-cohort replication for broad claims, clear contribution beyond filtering/fusion. If optional readout fails, submit only if empirical contribution is itself strong. If findings are too small, unstable, unreplicated or already known, defer; do not force novelty to meet a deadline.
- **Dec 22–24:** freeze before any authorized locked-test run; no outcome-dependent protocol changes.
- **Dec 25–29:** manuscript, figures, coauthor review, anonymous supplement and internal submission deadline. Official conference date Dec 30; verify exact time in CMT (official website and CFP timezone wording differ), do not rely on the later interpretation.

A useful paper can report negative results when they materially change how the community evaluates or deploys pretrained representations. More tables without a central insight are not sufficient.

## Main paper structure (6 pages including references)

Use one main story, not a chronological record of failed experiments. Introduction and related work: scarcity, transfer question and closest gap. Methods: factorial design, subject-wise evaluation, frozen readouts, comparator fidelity, optional robustness method. Results: main table, preprocessing/pretraining interaction, learning curves with compute, independent replication. Mechanistic pooling/depth or robustness analysis as space allows. Limitations: small cohorts, historical dev tuning, offline target and nuisance constraints. Essential evidence must appear in main paper. Anonymous supplementary ZIP only if current author instructions permit, with no identifiable GitHub links.

## Status and next command for Codex

Read this file, ICME_EXPERIMENT_PLAN.md, BASELINE_FIDELITY.md and ROUND4.md. Start by producing a concise public-safe novelty matrix and protocol manifest; then E0/factorial, faithful comparators and independent data QA. Work in parallel on CPU and single-GPU jobs where possible. Keep existing four-participant budget and locked-test guard until explicit authorization. Commit public-safe scripts, tests and aggregate reports after each completed milestone; do not publish individual-level data or private paths. Report blockers and revise the claim map before expanding work. No LeJEPA tuning, UBM-fMRI or new alignment learning on ICME critical path.

No new experiment has been run under this specification.
