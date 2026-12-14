# Revised dataset portfolio

## Primary semantic/stimulus-aligned portfolio

### Eligibility and provisional weighted ranking

Hard gates are applied before scores: research access and suitable source provenance; valid shared-stimulus or simultaneous pairing; enough information for the stated task; a traceable evaluation; a credible native-model path or an explicitly bounded compatibility test; and feasible scale. A ranking score cannot override a failed gate.

For the eligible *candidate direction* comparison below, scores are provisional 0–5 evidence ratings (5 strongest). Weights follow the project plan: direct reproducible comparison 30%, native model compatibility 25%, access/readiness 15%, statistical/generalization adequacy 15%, multimedia relevance 15%. “Native compatibility” here includes only a documented path to the task-native parent; it does not mean native fMRI foundation inference is already verified.

| Candidate portfolio | Direct comparison (30) | Native path (25) | Access/readiness (15) | Statistical adequacy (15) | Multimedia relevance (15) | Weighted / 5 | Hard-gate result |
|---|---:|---:|---:|---:|---:|---:|---|
| THINGS-EEG2 + THINGS-fMRI + THINGS-Images / BrainFLORA retrieval | 5 | 3 | 3 | 2 | 5 | **3.80** | Candidate eligible for a bounded qualification/reproduction proposal. Actual independent fMRI-FM input path remains unresolved; no method study until it passes. |
| CineBrain simultaneous EEG/fMRI | 2 | 2 | 2 | 1 | 5 | **2.30** | Conditional secondary only; run-level timing, CIFTI order, standalone metric and N=6 limit block primary confirmation. |
| LEMON EEG/fMRI | 2 | 2 | 3 | 3 | 2 | **2.30** | Not eligible for physiological alignment; nonsimultaneous participant-level task only. Brain-OF pretraining overlap makes it unsuitable as clean Brain-OF held-out test. |

Sensitivity checks: raising direct-comparison/native-compatibility weights to 35% each and reducing the other three to 10% each leaves THINGS in front (3.70 vs 2.30 for CineBrain). Raising statistical adequacy to 30% and lowering direct comparison to 15% (native 25%, access 10%, multimedia 20%) yields THINGS 3.50 and CineBrain 2.05. The ordering is not a substitute for the fMRI encoder compatibility gate; if that gate fails, THINGS cannot support the claimed two-foundation-model experiment.

| Role | Dataset | Basis and limitation |
|---|---|---|
| First proposed checkpoint reproduction (F2) | THINGS-fMRI + BrainFLORA fMRI retrieval protocol | This is the bounded fMRI-only preflight candidate. BrainFLORA uses the public OpenNeuro cohort (ds004192; three participants) and shared THINGS stimulus set. Its 1,280 selected voxels are BrainFLORA-specific, not native UBM inputs. Small N and same-subject split limit generalization. |
| Semantic EEG complement | THINGS-EEG2 + BrainFLORA EEG retrieval protocol | BrainFLORA’s official evaluator and paper use THINGS-EEG2. NEMAR currently lists 10 participants, 63-channel EEG, four sessions, CC-BY 4.0 and a 241 GB full release. The official BrainFLORA HF bundle omits EEG signals, so obtain from the separate official NEMAR/OSF/OpenNeuro source after approval. Not simultaneous with fMRI. |
| Shared stimulus anchor | THINGS-Images | Common image stimulus collection; licensing/use terms for derived images/features must be checked for the intended redistribution/evaluation. |
| Optional third modality | THINGS-MEG | BrainFLORA includes it, but only four participants and it is not needed to answer the initial EEG–fMRI question. Include only if reproducing the full three-modality table. |
| Independent EEG encoder comparison | Brain-OF Base / UBM EEG, conditional | THINGS EEG2 may be usable after native processing, but Brain-OF/UBM pretraining overlap is possible/unknown at checkpoint granularity. It cannot serve as a clean unseen-data test without exposure audit. |

THINGS-EEG1 is an optional broader subject-generalization dataset; it differs in acquisition/task quality and is not the BrainFLORA main EEG2 benchmark. THINGS-MEG/fMRI/EEG cohorts share stimulus concepts, not participants. No claim of synchronized neural states is permitted.

## Conditional physiological portfolio

CineBrain is the best justified candidate in this pass for same-run simultaneous EEG–fMRI and audiovisual temporal alignment. It has six participants, public metadata/products, and real synchronized acquisition as reported. Keep it secondary until continuous EEG/BOLD timing, CIFTI layout, exact held-out episode/participant identities, and a no-generation evaluation protocol are checked. The published CineSync task is video generation, not the proposed direct foundation-encoder retrieval.

NATVIEW remains optional fallback only if a later source audit establishes a stronger release manifest, run-level timing and direct paper/code support. The earlier OpenNeuro simultaneous cohorts selected because of NeuroSync are deferred; no dataset is mandatory merely because NeuroSync used it. ds006040, ds007216 and ds003768 are not promoted without independent reasons and source qualification.

## Previous proposal reassessment

- **ds002739:** defer; not selected as a primary alignment benchmark absent a stronger official reproducible parent.
- **CineBrain:** retain conditionally for a physiological question, not as first reproduction.
- **ds002725:** defer; music/affect value does not override unresolved timing and benchmark reproducibility.
- **NATVIEW:** retain as a possible later fallback, not mandatory.

The prior four-dataset portfolio is not justified for this research stage. The coherent minimum is THINGS-EEG2, THINGS-fMRI and THINGS-Images for semantic retrieval; CineBrain is a conditional independent physiological confirmation only after separate qualification.

## Access, storage and process estimates

Official metadata sizes: THINGS-EEG2 241 GB, CineBrain 141 GB, BrainFLORA HF bundle 102 GB. These are full-release/card figures, not measured subset sizes. BrainFLORA checkpoint metadata total about 1.30 GB for three single checkpoints plus unified. Exact cached feature size depends on retained queries/gallery and encoder outputs and cannot be computed faithfully without selecting number of windows, token count, embedding dimension, precision, layers and models. We therefore do not invent a cache/storage estimate. No signal/checkpoint bytes were downloaded.

Preprocessing burden: THINGS-EEG2 requires conversion/resampling and BrainFLORA’s expected trial/window construction; THINGS-fMRI needs the official voxel/feature provenance and ordering; both require split/participant provenance audit. CineBrain’s released preprocessed products reduce processing, but temporal alignment and BOLD lag provenance still need source-level manifests. UBM fMRI may require volumetric-to-surface 91k projection; this is substantial and cannot be replaced with arbitrary ROI vectors. CPU RAM and one-A6000 inference fit are UNVERIFIED pending smoke testing.

## Gates before any full-data work

1. Pin the target BrainFLORA paper version and exact config/table.
2. Inventory official file manifests/checksums and confirm license/use for each planned product.
3. Verify participant/stimulus split and model-pretraining overlap.
4. Reconcile evaluator candidate sampling with intended metric.
5. Confirm model-native input shape/order through source and a separately authorized tiny smoke test.
6. Obtain resource approval before any signal/weight download or compute.

### Fallback portfolio

If an independently pretrained fMRI model cannot consume the THINGS-fMRI product through its native documented path, retain BrainFLORA only as a semantic retrieval benchmark and do not claim independent EEG–fMRI foundation alignment. The conditional fallback is to qualify CineBrain plus a native fMRI processor (including UBM) as a new physiological direction, but it remains blocked until CIFTI ordering, synchronized timing, per-file access terms, split identity and a low-cost published or explicitly new evaluation are resolved. LEMON is a participant-level transfer alternative, not a substitute for either semantic stimulus alignment or simultaneous physiology.
