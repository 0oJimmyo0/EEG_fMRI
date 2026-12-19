# A0 — Benchmark Qualification Checklist for Future Paper A Candidates

**Date:** 2026-12-19  
**Branch:** `codex/acmmm-audit`  
**Status:** Planning checklist only. **Hateful Memes, FakeAVCeleb, and MUStARD are candidates, not approved acquisitions and not established positive controls.** No literature review, dataset download, access request, or qualification scoring was performed in A0. All properties below are items to verify from researcher-supplied protocols/repositories, not assertions about the datasets.

## 1. Universal Pre-Acquisition Gate (applies to every candidate)

- [ ] Researcher explicitly approves the exact dataset/version/release, task, participants/samples, modalities, access route, license/DUA terms, and acquisition budget.
- [ ] Official source/accession, revision/version, provider metadata, checksum/ETag policy, and exact allowlist are recorded privately; public docs contain no private URLs, credentials, or participant IDs.
- [ ] Legal/license/commercial-use/redistribution terms reviewed; data-use agreement or institutional/IRB/HRPP determination resolved where required.
- [ ] ACCRE host/destination/quota/preconditions verified; fresh scope/storage/compute receipts created before any transfer or signal read.
- [ ] Resource ceilings set (transfer bytes, working storage, CPU/GPU hours, concurrent GPUs, number of jobs including failures); no download/training/scoring starts without approval.
- [ ] No sealed/locked partitions accessed; role/split locks are tested fail-closed.
- [ ] Provenance: source code revision(s), preprocessing scripts/configs, feature/models/checkpoints, tokenizers/encoders, and environment versions pinned with hashes.
- [ ] Public-safe docs separate verified properties, assumptions, and unresolved unknowns.

## 2. Task and Measurement Qualification

- [ ] Explicit task definition and label semantics (what positive/negative means, label source, annotation protocol, ambiguity/noise rate, class balance, missing labels).
- [ ] Modality inventory verified from actual files: exact modalities, channels/fields, units, sampling rates, segment duration, sampling grid, synchronization metadata, missing-modality rate, modalities available at train/select/assess/target roles.
- [ ] Pairing semantics verified: are modalities paired at sample, segment, event, video, speaker, or clip level? Are pair identities stable across roles? Is any modality derived from another (e.g., transcript from audio, text from metadata) creating leakage or shortcut risk?
- [ ] Preprocessing fidelity: compare official/released preprocessing with any project adaptation; document every deviation (resampling, filtering, normalization, tokenization, feature extraction, cropping) and verify deterministic parity/hashes.
- [ ] Feature provenance: source model/checkpoint identity, extraction layer/pooling, feature dimensions, finite/nonconstant checks, units/scales, cross-domain scale compatibility, and no hidden resampling/alignment. Test feature row mapping on overlapping IDs.
- [ ] Temporal/measurement support: true temporal offsets, sampling jitter, lag/HRF/token support, window overlap, effective sample count, and any cross-modal bin correspondence. Do not equate nominal timestamps with verified synchronization; record sensitivity conditions separately if needed.

## 3. Split, Group, and Leakage Qualification

- [ ] Frozen split manifest with disjoint train/select/assess/target/sealed roles; roles never overlap.
- [ ] Independent group keys verified: participants, speakers, source videos, templates, meme images, audio sources, sessions, shows, or stimulus families as appropriate to the candidate. Group leakage audit performed and reported; no group split across roles if claiming generalizable interaction.
- [ ] Duplicate/near-duplicate/exact-match audit across splits (image/video/audio/text/template/phrase/speaker/source ID); mixed-label and derived duplicates documented.
- [ ] Shortcut/null controls: metadata/length/timing/speaker/template/compression/class-prior baselines; label permutation and dependence interventions can detect spurious structure.
- [ ] Positive/negative control status is explicit: a dataset is not called a positive control until a frozen audited protocol demonstrates interaction utility beyond additive, calibration, shortcut, and nuisance controls. "Candidate" means unknown/unqualified.
- [ ] Target/held-out role is only used for one-time evaluation after model/comparator/protocol freeze; no target-informed selection or tuning.

## 4. Statistical and Diagnostic Design Qualification

- [ ] Sample-size accounting: total samples by role/class/group, minimum group size, singleton groups, class coverage per role split, effective sample size after temporal/group dependence. Identify whether the planned interaction contrast has adequate power.
- [ ] Seed plan and variance decomposition: report per-seed and per-group distributions separately; do not treat correlated windows as independent participants.
- [ ] Comparator contract: source-selected strongest unimodal and additive comparators (`UNI_POOL`, `ADD_POOL`), with exact selection role and metric; include `add_cap` matched capacity and `int_erm`, plus any interaction alternatives.
- [ ] Capacity and optimization: parameter counts/trainable vs frozen components, hidden widths/ranks, feature dimensions, optimizer/epochs/lr/weight decay/batch size, checkpoint rule, seeds; train budget matched and capacity tolerance declared.
- [ ] Calibration: source_select-only scalar temperature (bounds/flags) and raw vs scaled metrics; clipped vs unclipped NLL sensitivity; calibration-invariant metrics (bAcc/F1) alongside NLL/Brier.
- [ ] Intervention suite: EMAP diagnostic, CC/GC donor re-pairing with role-closed donor verification, temporal/feature ablation or nuisance controls, synthetic oracle fixtures, and negative tests. Record descriptive vs gate status before scoring.
- [ ] Metric contract: stable unclipped group-macro NLL primary; defined micro/group/class-balanced NLL, Brier, bAcc, macro-F1; exact decomposition `M=U+I`; predeclared screening/decision thresholds and precedence; no post-hoc threshold changes.

## 5. Compute, Privacy, and Delivery Qualification

- [ ] Storage/quota plan covers raw, derived caches, model states/predictions (private), logs, and receipts; no private cache in Git.
- [ ] Compute profile on a bounded smoke subset before scaling; ceilings and accounting include failed/cancelled jobs; enforce max concurrent GPUs/CPU budget.
- [ ] Independent replay and fail-closed negative tests planned from the start; receipts bind code/manifest/feature/state hashes.
- [ ] Public deliverables include aggregate results, deviations, limitations, resource actuals, and exact decision; private identities/predictions stay outside Git.
- [ ] Stop/rollback rule: if access, license, provenance, split, capacity, or resource preconditions fail, stop and report — do not substitute silently.

## 6. Candidate-Specific Verification Prompts

Use these as **open questions to verify**, not assumed facts.

### 6.1 Hateful Memes (candidate only)

- [ ] Verify released version/access route/license, exact split files, label definitions and label noise/ambiguity.
- [ ] Verify actual modalities and pairing: image, text, metadata fields; whether OCR/captions/derived text are permitted; image-text duplication/template near-duplicates; protected/sensitive content handling and ethical review.
- [ ] Verify group structure: shared meme templates/images, source pages, text phrases, near-duplicates; define group ID and test leakage across groups.
- [ ] Check shortcut controls: meme template frequency, text-only/image-only strong baselines, label prevalence, image resolution/compression artifacts.
- [ ] Define interaction task: does the candidate permit paired concept/interaction annotation or a defensible non-additive prediction estimand beyond image + text main effects? Test on synthetic/small smoke only after approval.
- [ ] Verify sample size, class balance, language coverage, and whether a multimodal interaction effect is plausible within the approved budget.
- [ ] Do not call it a positive control or acquire/download until explicitly approved and qualified.

### 6.2 FakeAVCeleb (candidate only)

- [ ] Verify provider/version/license/privacy terms and exact participant/speaker/media scope; do not acquire identifiable media without approved terms.
- [ ] Verify modality inventory (video/audio), labels/conditions/manipulation metadata, class balance, and whether labels concern real/fake, manipulation type, or identity—exact task must be frozen.
- [ ] Audit speaker/identity/source-video groups and duplicates across splits; avoid speaker or source leakage; quantify clip duration/synchronization and A/V offset controls.
- [ ] Check shortcut/artifact controls: compression, codec, resolution, audio noise, generation artifacts, background, face/voice identity; test modality-only and metadata-only predictors.
- [ ] Verify temporal alignment between audio/video streams, sampling rates, frame drops, missing modalities, and whether interaction is defined at clip/event level.
- [ ] Assess storage/compute cost and privacy/ethics restrictions; require fresh approval and budget if proceeding.
- [ ] Do not call it a positive control or acquire/download until explicitly approved and qualified.

### 6.3 MUStARD (candidate only)

- [ ] Verify exact release/access/license, reported splits, label definition (target phenomenon/task labels), annotation reliability, and any script/subtitle availability.
- [ ] Verify actual modalities and their pairing: video/audio/text/transcript; whether transcript/subtitles are human-authored or ASR-derived; segment boundaries and speaker/show identity.
- [ ] Audit leakage/duplicates: show/episode/speaker/source-video groups, repeated clips, transcript overlap, and cross-show generalization; report group independence status.
- [ ] Check shortcuts: speaker identity, prosody/energy, text keywords, show/subtitle style, class balance; include modality-only, metadata-only, and permutation/null controls.
- [ ] Verify temporal support/alignment across modalities and missing-modality handling; define the unit of interaction and whether event-level grouping is available.
- [ ] Verify sample size/group counts and power for source/target decomposition; plan sample-size and calibration sensitivity before scoring.
- [ ] Do not treat it as a positive control or acquire/download until explicitly approved and qualified.

## 7. Qualification Outcome Labels (Proposed, Not Yet Automated)

A candidate may be classified only after a frozen evidence check:

- `NOT QUALIFIED / BLOCKED` — access/license/provenance/split/resource precondition fails or unknown.
- `QUALIFIED FOR SYNTHETIC OR DEVELOPMENT PROBE` — technical contract passes bounded smoke/diagnostics; no interaction or positive-control claim.
- `QUALIFIED FOR FROZEN EVALUATION` — full audited protocol, role/leakage checks, synthetic qualification, capacity/calibration/intervention contract pass before scoring.
- `POSITIVE CONTROL ESTABLISHED` — only after frozen evaluation demonstrates useful interaction beyond strongest additive, calibration, shortcut, and nuisance controls with independent replay/prospective replication as authorized. None of the three named candidates has this status from A0.

**Stop boundary:** A0 ends here. No benchmark acquisition, qualification scoring, or experimental evaluation is initiated without explicit researcher approval and the separate frozen protocols/literature supplied by the researcher.
