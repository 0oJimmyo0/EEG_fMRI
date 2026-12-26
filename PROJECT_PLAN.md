# Project plan and tracker

> **R0 historical label (2026-12-18):** Original early project/ACM MM roadmap,
> not current scope or authorization. See `CURRENT_STAGE.md`,
> `PROJECT_SCOPE.md`, `docs/CROSS_PROJECT_BOUNDARY.md` and
> `docs/LEGACY_INDEX.md`; do not execute checklist steps or downloads from this
> historical plan.

**Version:** 0.3 — 2026-12-10  
**Target:** ACM MM 2027 main track (provisional; verify official CFP)  
**Resources:** 2 × RTX A6000; initial compute cap 300 aggregate GPU-hours, subject to pilot throughput.  
**Status convention:** Check a box only when its deliverable is reviewed; unverified tasks remain unchecked.

## Immediate execution priority

Use [FAST_TRACK.md](FAST_TRACK.md) as the only active pilot checklist: target 3–5 working days and 15–30 aggregate GPU-hours, one preprocessed paired dataset, one frozen EEG encoder, fixed ROI targets and one controlled view-learning comparison. Complete the pilot decision before undertaking the full roadmap below. All subsequent phases and the 300 GPU-hour publication-scale budget are conditional; their calendar is superseded until the pilot is reviewed.

## Research hypotheses and success criteria

- H1: pretrained representations contain time-specific cross-modal information beyond spectral/ROI features, recording identity and nuisance controls.
- H2 (primary): physiology-aware unpaired view learning improves held-out cross-modal retrieval at matched total paired-data and parameter budgets.
- H3: improved alignment transfers to a fixed, meaningful fMRI-derived feature or common label on held-out participants.
- H4 (optional): selection of a predictable anchor layer/subspace improves transfer beyond ordinary CCA or reduced-rank regression.

H1 is a prerequisite for investing in H2. H2 must be compared with direct paired training and generic unpaired views. H3 is needed to claim practical utility; H4 is not required for the first paper.

## Phase 0 — Audit existing local data and literature (Dec 10–23)

- [ ] Run the existing `audit_paired_npz.py` locally with `--root <approved-root> --check-values`; retain aggregate reports only in approved storage.
- [ ] Confirm cohort access, research permissions, data dictionaries and whether publication/external evaluation is allowed.
- [ ] Record counts of unique participants, sessions, runs, conditions, overlapping participants and export versions.
- [ ] Verify scan ID parsing against the authoritative manifest; do not assume filenames uniquely identify participants across cohorts or conditions.
- [ ] Determine whether EEG exports contain raw/cleaned channel time series, band envelopes, or derived indices only; obtain sampling rate, montage, units, references and timestamps.
- [ ] Determine fMRI representation (voxel, CIFTI, ROI or connectivity), atlas and ordering, TR, confounds and preprocessing history.
- [ ] Establish how EEG and fMRI are synchronized; verify scanner triggers, discarded volumes, duration, smoothing and any lag already applied.
- [ ] Determine meaning and provenance of derived EEG indices/labels; check whether smoothing uses future samples or overlapping windows.
- [ ] Review UBM Appendix B.5, Platonic Reasoning view-search protocol, NeuroSync-Bench, BrainFLORA, MARBLE, UnEBOLT and MICCAI semi-supervised alignment; produce a novelty matrix of objectives, inputs, pair budgets and evaluation.
- [ ] Confirm official conference submission rules and dates when released.

**Deliverable:** private data inventory + public-safe schema description and related-work matrix.  
**Gate A:** At least one authorized cohort with independently verified subject/run identity, timing and interpretable paired features. If derived indices are the only EEG input, use them as features/labels, not as pretrained raw-EEG inputs; seek cleaned channel data or use a public dataset.

## Phase 1 — Data selection and model compatibility (Dec 24–Jan 10)

Prefer existing authorized local data if suitable; use a public independent cohort for validation. Do not download every dataset in advance.

| Candidate | Access / role | Main unresolved dependency |
|---|---|---|
| Existing paired exports | Local; first choice for feasibility | Audit schema, provenance, timing, permissions and native signal access |
| [OpenNeuro ds002739](https://openneuro.org/datasets/ds002739) | [Dataset README](https://github.com/OpenNeuroDatasets/ds002739); pilot with processed files | Verify actual EEG signal units, fMRI format and temporal correspondence |
| [NATVIEW](https://www.nature.com/articles/s41597-023-02458-8) | [Preprocessing repo](https://github.com/NathanKlineInstitute/NATVIEW_EEGFMRI); preprocessed downloads via [data portal](https://fcon_1000.projects.nitrc.org/indi/retro/nat_view.html) | File-level availability, timing, nuisance variables and compatible derivative space |
| [CineBrain](https://huggingface.co/datasets/Fudan-fMRI/CineBrain) | EEG archive; [CIFTI fMRI](https://www.modelscope.cn/datasets/Jianxionggao/CineBrain_fMRI_CIFTI); UBM smoke test | Grayordinate order, access, timing; small independent subject count |
| [OpenNeuro ds003768](https://openneuro.org/datasets/ds003768) | Sleep/rest candidate | Artifact-removal burden, annotation availability and usable synchronized runs |
| [NeuroSync-Bench](https://arxiv.org/abs/2612.10634) | Protocol and public dataset list | Confirm released pipeline/timing tables; do not block on release |

- [ ] Select primary and external dataset based on Gate A, independent participant count, task labels, confounds and access.
- [ ] Download only 1–3 test participants from one public candidate using its official manifest; log version/license/checksum and storage needs.
- [ ] Install UBM in isolated Python 3.12+ environment; run official EEG/fMRI tutorials with Tiny, pin model/package versions.
- [ ] Validate one native EEG input: gradient and cardiac artifact correction provenance; montage/coordinates; model-specific bandpass, reference, normalization and resampling. UBM uses 200 Hz and 8-s windows; verify LaBraM preprocessing separately.
- [ ] Validate one fMRI input: UBM needs fs_LR 91,282 grayordinates in standard order at 1 Hz and 16-s native windows. Check CIFTI axes, template, TR, confounds and spatial coverage. Follow [Meta volumetric tutorial](https://github.com/facebookresearch/universal-brain/blob/main/tutorials/fmri_volumetric.ipynb) only for compatible MNI volumes.
- [ ] If only ROI series exist, start with standardized ROI/network targets and an ROI baseline; test an ROI-based foundation model only if native atlas, ordering and context length match. Never relabel arbitrary ROI data as UBM input.
- [ ] Audit released checkpoint pretraining overlap with evaluation datasets/recordings; log known overlap and unknowns. UBM public v0.1 weights are not the report's full-scale runs (Table S6).
- [ ] Estimate CPU RAM, scratch, disk bandwidth and GPU peak VRAM from a pilot; record throughput and allocate storage.
- [ ] Build versioned manifest of participant groups, run boundaries, time indices, inclusion/exclusion and provenance. Keep identifying data local.

**Deliverable:** repeatable preprocessing smoke test and paired manifest.  
**Gate B:** At least three usable participants with aligned timestamps and finite embeddings/features from both modalities. If UBM-fMRI conversion blocks progress, use fixed ROI targets; do not delay baseline science.

## Phase 2 — Leakage-aware frozen baselines (Jan 11–31)

- [ ] Freeze subject-grouped train/development/test splits before fitting normalizers, PCA, projections or choosing views. Group repeated sessions and conditions by participant, including cross-cohort overlaps.
- [ ] Define physically matched evaluation windows (e.g. 32 s with non-overlapping candidates); extract native 8-s EEG and 16-s fMRI subwindows, aggregate within the same physical interval, and document lag-adjusted support.
- [ ] Verify timing using triggers/events separately from model retrieval; compare zero lag, canonical lag and HRF aggregation. Avoid overlapping raw support and censor contaminated windows.
- [ ] Extract and cache UBM-Tiny/Small EEG and compatible fMRI features, then Base if useful. Add LaBraM as independent EEG baseline; keep CBraMod optional. Cache temporal tokens or spatially pooled temporal sequences plus pooled vectors, not all raw patch tokens by default.
- [ ] Compare raw spectral features, ROI/network features, direct cosine (only meaningful for shared coordinates), PCA/ridge, Procrustes, regularized CCA, reduced-rank regression, MLP and attentive pooling.
- [ ] Add paired contrastive alignment with matched capacity and training/calibration subjects; report parameter counts.
- [ ] Measure both EEG→fMRI and fMRI→EEG same-run retrieval with fixed candidate counts (Recall@1/5, MRR, AUROC where appropriate).
- [ ] Run time-shuffle, far-lag, random encoder, motion/physiology-only (where available), within-state, and stimulus-only controls (naturalistic data).
- [ ] Evaluate held-out subject performance; summarize variability and failure cases, not just window-level averages.

**Deliverable:** baseline table, timing diagnostics, preprocessing tests and frozen experiment configs.  
**Gate C:** Cross-modal results must exceed shuffled and applicable nuisance controls on held-out participants with meaningful uncertainty estimates. If not, investigate timing, artifacts, signal quality, receptive fields and target observability before new architecture. A negative pilot is not evidence that convergence is universally absent.

## Phase 3 — Main method: physiology-aware view learning (Feb 1–21)

Freeze target fMRI representation initially. Train an EEG-side latent adapter/predictor on unpaired EEG; use only designated training data and separately budgeted paired development subjects to choose views.

- [ ] Reuse authorized unpaired EEG corpus; exclude evaluation participants and recordings; document overlap with pretrained models.
- [ ] Implement identical adapter capacity, objective, optimizer and steps for identity/direct baseline and candidate views: generic masking, phase/spectral-envelope-preserving views, multi-timescale aggregation, HRF-scale aggregation.
- [ ] Distinguish cached-embedding operations from raw-signal transformations requiring new inference. Validate that views preserve intended information and do not import fMRI, labels or test-derived statistics.
- [ ] Implement a small predictive embedding objective with frozen or EMA target and anti-collapse variance/covariance checks; compare a simple non-JEPA view-consistency baseline.
- [ ] Select views using paired development retrieval/prediction only. Include all paired selection, tuning and calibration participants/minutes in the pair budget.
- [ ] Fit a regularized linear/low-rank map on paired calibration subjects; compare direct frozen, generic-view and fully paired baselines.
- [ ] Screen anchor layers and pooling only within the development split. Optional: compare a constrained shared subspace against CCA/reduced-rank regression; use fixed external targets so low variance/collapse cannot inflate scores.
- [ ] Preserve original unimodal features via concatenation or residual branch; do not claim disentanglement without tests.
- [ ] Log seeds, hyperparameters, resource use, checkpoint versions and failure modes.

**Deliverable:** method implementation, matched ablations and preliminary paired-efficiency curves.  
**Gate D:** The physiological view method improves a prespecified metric at matched total pair budget over both direct alignment and generic views, with subject-level uncertainty and no shortcut explanation. If not, simplify to a controlled study of alignment limits or revise the hypothesis; avoid stacking modules to chase gains.

## Phase 4 — Final evaluation (Feb 22–Mar 20)

- [ ] Fix method, protocol, test splits, primary metric and comparison set before final testing.
- [ ] Evaluate nested paired-data budgets (e.g. 1/2/4/8/all eligible training participants where feasible); keep validation/test fixed and explicitly count selection overhead. Report subjects, minutes and windows; do not treat windows as independent people.
- [ ] Repeat calibration subsets/seeds and report participant-clustered paired bootstrap CIs; report per-subject performance and negative findings.
- [ ] Run fixed-target EEG→fMRI feature prediction (held-out correlation/R² against conventional feature baselines), or shared-label cross-device classifier transfer if suitable labels exist.
- [ ] Compare EEG-only, fMRI-only and simple fusion only if a common downstream target is available; evaluate whether original unimodal performance is retained.
- [ ] Evaluate independent cohort using frozen hyperparameters, with zero-shot and explicitly labeled recalibration settings separately.
- [ ] Report runtime, trainable parameters, peak VRAM, data consumption and throughput.
- [ ] Optional only after main result: EEG–fNIRS or EEG–MEG validation; no extra modality is required for the core hypothesis.

**Deliverable:** main results and ablations, paired-efficiency figure, external evaluation, and reproducibility manifest.  
**Gate E:** A credible method paper requires an interpretable gain and independent validation, not merely training-set alignment. If data/compute prevent external validation, narrow scope and publication claims.

## Phase 5 — Manuscript and release (Mar 21–submission)

- [ ] Finalize claims against the closest related work and update citations.
- [ ] Prepare problem formulation, method, protocol, sample-efficiency curves, ablation table, failure analysis and limitations.
- [ ] Include dataset/checkpoint provenance, leakage audit, licensing and ethics/data availability statement.
- [ ] Release public-safe code/configs and synthetic smoke-test fixtures; never commit restricted data, paths, IDs or individual results.
- [ ] Confirm ACM MM 2027 CFP, scope, anonymity and dual-submission policy; choose another venue only if results or timing warrant.
- [ ] Internal review and reproducibility run before submission.

## Engineering conventions

Suggested future layout (not yet implemented): `configs/`, `src/data/`, `src/encoders/`, `src/alignment/`, `src/evaluation/`, `scripts/`, `tests/`. Keep the current audit script intact. Add gitignore for data, caches, outputs and secrets before creating these folders. Use separate environments for UBM and existing EEG encoders. Run independent jobs on the two GPUs, not distributed training by default. Record split hash, data version, model revision, config, seed and metrics for every run.

| Budget | GPU-hours (planning estimate) |
|---|---:|
| Feature extraction and compatibility | 60 |
| Baselines | 30 |
| View search | 70 |
| Final ablations and validation | 90 |
| Contingency | 50 |
| Total | 300 |

GPU time excludes CPU preprocessing. Start with a small adapter (<5M trainable parameters) and revise the budget using measured throughput.

## Risk and decision log

| Risk | Mitigation / fallback |
|---|---|
| Only engineered EEG indices or ROI-only fMRI | Use feature-level pilot and fixed ROI targets; seek native signals before foundation-model claims |
| Missing triggers, scanner/BCG artifacts | Require provenance and timing QC; exclude unreliable runs |
| No compatible UBM-fMRI | Use ROI features or compatible ROI encoder; demonstrate backbone-agnostic method |
| Participant scarcity or pretraining overlap | Independent cohorts, strict grouping, report contamination uncertainty |
| Novelty overlap with semi-supervised alignment | Matched unpaired view learning, counted calibration, same-run controls, fixed targets |
| Poor genuine cross-modal signal | Stop model expansion; investigate observable subspaces and limitations |
| GPU/storage constraints | Cache compressed features, pilot throughput, limit views/models and defer third modality |
| No suitable downstream labels | Fixed continuous fMRI target; no clinical inference claims |
| Deadline slips | Prioritize complete evidence over venue; no overlapping submissions |

**Open decisions:** local-data suitability, first external cohort, fMRI anchor representation, primary target metric and pair-budget convention, exact view transformations, conference deadline. No task is marked complete solely because it was discussed.

Update this tracker after every milestone: date, aggregate findings, decision, next blocker.