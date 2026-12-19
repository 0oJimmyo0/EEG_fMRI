# A1-P Benchmark Adapter Specification

**Date:** 2026-12-19  
**Branch:** `codex/acmmm-audit`  
**Status:** Specification only. **Hateful Memes and FakeAVCeleb are candidate adapters; MUStARD is backup. None is an approved acquisition or established positive control.** No datasets, checkpoints, or official repos were downloaded or inspected in A1-P. The researcher will supply official repositories, exact versions, task definitions, licenses/access terms, and acquisition authorization.

## 1. Purpose and Boundary

The reusable diagnostic core is benchmark-independent (`acmmm/paper_a/adapter.py` + `A1P_DIAGNOSTIC_CONTRACT.md`). A future benchmark adapter may only translate an authorized dataset into a validated `PaperABundle` and provenance record; it must not alter the diagnostic contract, choose comparators on assessment outcomes, or add a learning architecture. Every adapter must pass the frozen adapter/replay tests and benchmark-qualification checklist before any real-data fitting or scoring.

## 2. Common Dataset Adapter Interface

A benchmark adapter must expose a pure, deterministic conversion:

```text
DatasetAdapter(
  manifest -> PaperABundle,
  role_manifest -> PaperABundle split_role assignment,
  feature_extractors -> modality_a/modality_b arrays + provenance receipts
)
```

### 2.1 Required output contract (`PaperABundle`)

- `sample_id`: globally unique, stable rows; no duplicates; no raw private identifiers in public reports.
- `group_id`: physical/prompt/source/speaker/template group identity used for strict cross-role disjointness.
- `environment_id`: source/target/domain/environment label used by interventions and metric strata.
- `modality_a [N,d_a]`, `modality_b [N,d_b]`: finite numeric paired features; arbitrary dimensions supported; no missing/NaN rows silently dropped (missingness/exclusions documented before freeze).
- `target`: integer labels in `[0,C-1]`; `n_classes>=2`; binary and multiclass supported.
- `split_role`: one of `source_train`, `source_select`, `source_assess`, `development_assess`, `confirmation_assess`; required role semantics exactly per contract. `confirmation_assess` is frozen/locked until explicit authorization after model/comparator/calibration/protocol freeze.
- `observation_provenance`: non-empty description of source version, preprocessing, feature extraction, and preprocessing hashes; private detailed receipts remain outside Git.
- All compared feature interfaces share identical row support; any excluded/unsupported row/feature must be documented and reconciled in the manifest.

### 2.2 Mandatory adapter qualification checks (fail closed)

1. **Access/license/identity:** exact official source, version/commit, checksum/allowlist, license/DUA basis, ACCRE destination/quota, fresh private scope receipt; no download without explicit approval.
2. **Task/label audit:** label definition, annotation source, ambiguity/missingness, class balance, per-role class coverage; no target-informed selection.
3. **Pairing/source audit:** pairing unit, derived-modality leakage (OCR/captions/transcripts/metadata), duplicate/near-duplicate/source/template/speaker/video groups, group-disjoint splits; reject any group overlap across roles.
4. **Feature provenance:** pinned official preprocessing/encoders/tokenizers; exact units, sampling grids, temporal support, normalization, feature row mapping/hashes; finite/no-zero/nonconstant diagnostics; feature scale comparability across domains; no hidden time-warp/interpolation.
5. **Shortcut/nuisance controls:** metadata/length/timing/speaker/template/compression/class-prior baselines; predeclared null/permutation controls; no claim of useful interaction before controls.
6. **Manifest freeze:** hash-bound private role/feature manifest; public aggregate metadata only; protocol/contract hash frozen before real-data scoring.
7. **Synthetic fixture qualification:** run adapter on frozen synthetic fixtures covering additive-only, interaction-positive, interaction-destroying compression, readout-underfit, calibration, ineffective re-pairing, and fail-closed negatives; no real scoring until all gates pass.
8. **Replay readiness:** persist states/normalization/metadata needed for independent replay of all folds/seeds, including independent EMAP projection; never commit private predictions/states.

### 2.3 Adapter config and outputs

- Configuration bundle: dataset/version/source hash, adapter code hash, feature manifest hash, role manifest hash, group/split rules, preprocessing parameters, fit config (capacity tolerance, epochs, lr, weight decay, residual rank, seeds), calibration bounds, EMAP `max_n`, intervention modes/seeds, confirmation authorization flag, resource ceilings.
- Output: `PaperABundle` + public-safe qualification summary; private matrices/receipts outside Git. Adapter must fail closed on unsupported version, missing modality files, changed row order, group leakage, nonfinite features, missing classes, or missing labels.
- Candidate status labels: `NOT QUALIFIED / BLOCKED`, `QUALIFIED FOR SYNTHETIC OR DEVELOPMENT PROBE`, `QUALIFIED FOR FROZEN EVALUATION`, `POSITIVE CONTROL ESTABLISHED` only after prospective frozen evidence; no automatic promotion.

## 3. Candidate Adapter Requirements

### 3.1 Hateful Memes (candidate; not approved)

- Verify official release/version/access/license and exact split files; no downloads until approved.
- Modalities: paired image and text fields; verify whether OCR/captions/metadata are permitted; define preprocessing/source models and dimensions; audit image/text/template near-duplicates and derived-text leakage.
- Task/labels: freeze label semantics, ambiguity/noise, class balance, binary vs multiclass mapping; define interaction estimand beyond image + text main effects (e.g., predeclared concept/contrast pairs or model-based U/I/M—not assumed to exist).
- Groups: shared meme templates/images, source pages, text phrases/near-duplicates; ensure group-disjoint roles.
- Shortcut controls: template frequency, text-only/image-only strong baselines, image resolution/compression, label prevalence, protected/sensitive content ethics.
- Adapter checks: arbitrary vision/text feature dims; no caption/OCR leak from test into train; group/duplicate audit; sample-size/power; candidate status until frozen evaluation.

### 3.2 FakeAVCeleb (candidate; not approved)

- Verify provider/version/license/privacy terms, participant/speaker scope, and approved storage; do not acquire identifiable media without approval.
- Modalities: paired video and audio; define preprocessing/feature extraction from official source or approved frozen encoders; temporal alignment, codec/frame/audio sampling metadata; missing/corrupt media handling.
- Task/labels: exact label space (real/fake and any manipulation metadata) frozen by researcher; class balance; speaker/identity group keys; avoid speaker/source leakage across splits; duplicate/source-video audit.
- Shortcut/nuisance controls: compression/resolution, codec/audio noise, generation artifacts, face/voice identity, background, duration; modality-only and metadata-only baselines; A/V offset sensitivity.
- Adapter checks: group-disjoint speaker/video roles; temporal/support contract; storage/compute ceiling for media preprocessing without downloads; privacy-safe public reporting.
- Expected hard problems (to verify, not assume): large media storage, speaker leakage, codec shortcuts, task-label ambiguity; preliminary adapter must be tested on synthetic placeholder features before authorized media feature extraction.

### 3.3 MUStARD (backup candidate; not approved)

- Verify official release/version/license/access, exact splits and task labels (target phenomenon/task definition supplied by researcher), annotation reliability.
- Modalities: video/audio/text/transcript; verify whether transcripts/subtitles are human-authored vs ASR-derived and whether derived text creates leakage; segment boundaries, temporal support, missing modalities.
- Groups/leakage: show/episode/speaker/source-video/transcript overlap, repeated clips, cross-show generalization; strict group-disjoint roles.
- Shortcut controls: speaker identity, prosody/energy, text keywords, show/subtitle style, label prevalence; modality-only/metadata-only and permutation controls.
- Adapter checks: event/segment interaction unit, sample-size/group counts, power, calibration/sample-size grids; backup only unless researcher prioritizes MUStARD after Hateful Memes/FakeAVCeleb.

## 4. Minimal Implementation Sequence (Future, Not Authorized Now)

1. Researcher supplies official repository/version, license/access basis, exact task/label definition, split/group policy, feature/preprocessing contract, and acquisition authorization.
2. Implement a thin adapter that only maps files/features to `PaperABundle`; freeze manifest/scope receipt; run static/identity/sample-support tests on synthetic stand-ins and authorized metadata only.
3. Run full `acmmm/paper_a/tests` plus adapter-specific fail-closed tests (wrong version, missing file, swapped rows, group leakage, nonfinite/missing labels, unsupported modality).
4. Freeze a Paper A pre-score protocol for the candidate including comparator pools, capacity config, calibration/EMAP/interventions, sample-size grid, decision gates, resource ceilings, and confirmation lock.
5. Obtain fresh explicit approval before any data transfer/feature extraction/fitting/scoring; keep confirmation locked until after development freeze; independently replay all outputs.

## 5. Stop Boundary

**No benchmark acquisition, feature extraction, qualification scoring, or experimental evaluation is authorized by A1-P.** Hateful Memes, FakeAVCeleb, and MUStARD remain candidates only. Stop after A1-P; A1-Q/A1-E require explicit researcher approval and supplied official sources/protocols.
