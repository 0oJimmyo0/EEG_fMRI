# ACM Multimedia 2027 — NeuroPlatonic master plan v2

**Updated:** 2026-12-14. **Latest completed authorization:** MM-2A.2; its one-run scope expired at stage completion. One NATVIEW development Inscapes run was acquired and CPU-inspected under the exact 17-object allowlist. Acquisition verification passed; recording/timing/native-fMRI qualification is PARTIAL. No checkpoint acquisition, model inference, training, GPU/Slurm jobs, additional dataset access or locked-data access is authorized. See `MM_2A_ACQUISITION_VERIFICATION.md` and `MM_2A_RECORDING_VERIFICATION.md`.

## Scientific objective

Study whether independently pretrained EEG and fMRI foundation representations can support useful cross-modal retrieval under limited paired supervision when the modalities observe neural processes through different temporal measurement operators and the encoders use different temporal contexts. The provisional focus is **simultaneous physiological representation alignment**. Shared-stimulus semantic alignment (BrainFLORA/THINGS) is a complementary task and does not imply simultaneous neural-state correspondence.

The working title is *NeuroPlatonic: Pair-Efficient Alignment of Neural Foundation Representations under Temporal Observability Mismatch*. It is not a novelty claim or approved architecture. The leading method hypothesis is a calibration-budgeted predictive view selection mechanism whose positive views are motivated by the EEG/fMRI temporal observability relationship. It may be rejected if conventional lag, context, pooling, or smoothing controls explain the measurable effect.

## Research questions

1. **RQ1 — Representation geometry:** Do independently pretrained EEG and fMRI encoders contain transferable cross-modal geometry after scale-aware calibration and temporal/nuisance controls? Compare with shared-backbone encoders, but do not assume shared parameters imply aligned coordinates.
2. **RQ2 — Temporal observability:** How much alignment depends on physiological lag, encoder input/effective support, layer, locality, and pooling? A fixed lag is a baseline, not a universal hemodynamic model.
3. **RQ3 — Pair-efficient predictive views:** Do physiology-motivated unimodal predictive views improve held-out simultaneous retrieval over generic JEPA/PVS, ordinary paired alignment, nonlearned temporal aggregation, and matched smoothing at equal paired exposure, capacity, unpaired data, and compute?
4. **RQ4 — Generalization and utility:** Does any verified benefit transfer to held-out participants/runs, an independent cohort, a different encoder, or a functional task without post-hoc target-cohort tuning?

Each question and falsifier is specified in `RESEARCH_QUESTIONS.md` and linked to evidence in `CLAIM_EVIDENCE_MATRIX.md`.

## Revised positioning and evidence boundary

The project separates three mismatch sources: (A) stimulus-sequence mismatch across datasets, which can be avoided by choosing a simultaneous cohort; (B) physiological temporal observability, which remains in synchronized acquisitions; and (C) encoder-specific nominal and effective temporal support. These are analyzed separately. No shared neural latent is claimed identifiable without assumptions, and a latent temporal weighting is an empirical inductive bias unless independently justified.

Prior project EEG-to-BOLD prediction results motivate caution but are not direct evidence of representation alignment. Historical P0 development values and cache defects remain in ICME reports; they are not ACM MM results. ICME owns continuous BOLD prediction and pretraining/preprocessing effects. Proposed ICML work owns generic group-cross-fitted predictive reliability/partial-observability claims. ACM MM can own simultaneous neural temporal observability and retrieval only if the claim/evidence remains distinct; otherwise recommend consolidation or deferral before experiments.

## Dataset and model candidates

- **Development candidate:** CineBrain simultaneous naturalistic EEG/fMRI. Six independent participants are too few for broad population claims; exact release timing, continuous EEG, CIFTI axes/order, lag application, and valid participant split remain gates.
- **First technical acquisition:** NATVIEW Inscapes, one development participant/run. Its processed EEG is 60 channels at 250 Hz with boundary annotations; its BOLD product has 288 volumes at TR 2.1 s. Exact per-volume timing and standardized spatial-coordinate semantics remain unresolved. The inspected participant is permanently designated technical-development and cannot be called untouched confirmation. CineBrain remains a major simultaneous multimedia candidate; cohort/acquisition differences prevent interpreting a CineBrain–NATVIEW contrast as a causal TR effect.
- **Complementary semantic benchmark:** BrainFLORA/THINGS, kept as a distinct semantic/stimulus task. The completed BrainFLORA preflight is preserved in the existing contracts. Its selected beta-response vectors are not native continuous inputs for independent fMRI foundation models.
- **Primary independent encoder pair candidate:** LaBraM or CBraMod EEG plus Brain-JEPA fMRI, only after exact native source/checkpoint/input contracts pass.
- **Shared-backbone comparator:** Brain-OF Base or a released UBM variant, conditional on native input compatibility, checkpoint provenance and pretraining overlap.
- LEMON participant-level nonsimultaneous tasks are not a physiological alignment substitute; known Brain-OF exposure further limits its role as an external test.

Dataset hard gates precede ranking. A dataset must have permitted access, continuous/suitable products, verified pairing, native EEG and fMRI paths, defensible splits, feasible preprocessing, and documented overlap status. If no simultaneous cohort supports native representation extraction from both modalities, pause and revise the scientific claim rather than substitute arbitrary ROI/beta vectors.

## Novelty boundary

Prior work already covers: view selection and limited-pair calibration (Platonic Reasoning); conditional JEPA representation convergence from same-world positive views; pairwise contrastive projection of independently pretrained time-series/vision/language encoders (TVL); calibrated representation geometry (Aristotelian View); temporal granularity and local/global alignment (CAV-MAE Sync); soft temporal positives (SoftCLT); shared/private multimodal time-series factors (FOCAL); partial-observation causal representation learning; and EEG-to-fMRI translation/dynamic reconstruction (CineSync, NeuroBOLT, MARBLE, UnEBOLT and CVPR 2026 Neural Frames). Do not claim any of those mechanisms as new in isolation.

The only candidate gap is an empirical, narrowly scoped one: whether calibration-budgeted predictive view construction for **independently pretrained simultaneous neural representations** improves subject/run-held-out retrieval beyond native-context, lag, smoothing, fixed-pooling, generic predictive-view and conventional paired-alignment controls. This gap is provisional and may not survive full MM-1 novelty review or MM-2 feasibility.

## Sequential roadmap and gates

| Stage | Scope and exit condition | Status |
|---|---|---|
| MM-0 recovery/repositioning | Preserve prior documents, verify policy/skills, separate ICME/ICML/MM claims, document revised question and permissions | VERIFIED for bounded documentation; publication overlap review remains open |
| MM-1 literature and novelty | Source-verified papers/code, mechanism-level novelty matrix, falsifiable claims, bounded diagnostic proposal | PARTIAL; bounded review complete, novelty/native feasibility unresolved |
| MM-2 dataset/native model feasibility | Verify one approved NATVIEW recording; establish data, timing and native-input contracts; acquire only an approved minimal matched sample | PARTIAL; acquisition complete, timing and native fMRI path unresolved |
| MM-3 data/evaluation infrastructure | Pinned environments, timing, splits, cache provenance, leakage audit | NOT STARTED |
| MM-4 official/matched baselines | One at a time: task parent, conventional controls, independent/shared encoders, paired methods, temporal controls; freeze | NOT STARTED |
| MM-5 diagnosis | RQ1 geometry and RQ2 lag/context/smoothing/null investigation; require residual limitation | NOT STARTED |
| MM-6 method development | Formal method, official generic reference, one view intervention, correctness checks and bounded pilot | NOT STARTED |
| MM-7 publication experiments | Paired/unpaired efficiency, cross-backbone/cohort, functional task, ablations/statistics, locked evaluation only with explicit approval | NOT STARTED |
| MM-8 manuscript/release | Independent audit, claim-evidence, overlap review, reproducibility package and current venue policy | NOT STARTED |

### Future phase work packages (not authorized)

**MM-2 — dataset/native feasibility:** (2.1) verify source/license products; (2.2) verify continuous EEG, marker/clock synchronization and whether any lag was applied; (2.3) inspect fMRI spatial/time axes, TR, normalization and run boundaries; (2.4) define native model input contracts; (2.5) verify checkpoint identity/license when separately authorized; (2.6) qualify one independent pair and only then propose an inference smoke; (2.7) select primary/confirmation portfolio. The NATVIEW smoke identified marker-count, physio-sidecar and NIfTI coordinate-code discrepancies. G1 still requires native embeddings from a verified simultaneous interval with correct spatial identity.

**MM-3 — data/evaluation infrastructure:** (3.1) isolate pinned environments; (3.2) implement only official/verified preprocessing; (3.3) construct physical-time alignment without double lag shifts or run-boundary filtering; (3.4) freeze participant/run/episode/stimulus splits; (3.5) define temporal exclusion and candidate sets; (3.6) add shortcut/nuisance controls; (3.7) generate provenance-complete caches; (3.8) independently audit sample identity, loaded states and metric calculations. G2-A requires a verified data-to-feature-to-evaluation pipeline.

**MM-4 — baselines:** reproduce or adapt one comparator at a time: task-native published parent where feasible; conventional spectral/native fMRI, ridge, PCA/CCA/RRR/Procrustes; independent frozen LaBraM/CBraMod + Brain-JEPA; conditional shared Brain-OF/UBM; paired contrastive mapping; generic Platonic View Search/JEPA; standard temporal lag/pooling/smoothing and soft-positive controls. Label paper-native, project-matched, partial, blocked and unverified outcomes distinctly. Freeze the protocol, candidates, split, paired budget and strong baselines before MM-5.

**MM-5 — diagnosis:** (5.1) assess direct cross-modal geometry with calibrated measures; (5.2) compare zero, source-motivated fixed and calibration-only lag; (5.3) quantify nominal and effective encoder temporal support; (5.4) compare intermediate/final/local/pooled features where native APIs support them; (5.5) compare uniform, physiology-inspired and smoothness-matched aggregation; (5.6) test temporal/nuisance/stimulus nulls that preserve dependence; (5.7) assess paired calibration exposure; (5.8) identify a reproducible residual beyond conventional controls. G3 must fail if simple support/lag/smoothing explains the limitation.

**MM-6 — method:** (6.1) write mathematical method, assumptions, falsifier and pair accounting; (6.2) verify generic official predictive-learning behavior; (6.3) implement at most one domain-informed view intervention; (6.4) verify gradient flow, frozen states, representation variance/effective rank and temporal boundaries; (6.5) run a bounded pilot; (6.6) matched compare against generic predictive views, nonlearned aggregation and best conventional control; (6.7) stop or scale only after review. Do not combine soft alignment/shared-private modules without separate evidence.

**MM-7 — confirmatory experiments:** frozen main matched comparison; nested participant and paired-duration budgets; unpaired-data budget only if supported; cross-backbone; frozen independent cohort confirmation; one approved functional task; relevant ablations; nuisance/shortcut controls; computation and clustered uncertainty. Freeze method and analysis before any locked final evaluation. G5 requires credible independent confirmation.

**MM-8 — publication:** independent audit; regenerate tables from immutable artifacts; claim-to-evidence verification; disclose limitations and pretraining overlap; compare ICME/ICML/ACM MM overlap; verify current ACM deadline/policies; prepare public-safe reproduction material; researcher/coauthor review. G6 is publication readiness, not a guarantee of acceptance.

Gates: G0 source/dataset feasibility; G1 native inputs and loaded states; G2 frozen baselines/protocol; G3 reproducible residual limitation; G4 matched method value; G5 independent confirmation; G6 publication and overlap readiness. A failure can end or narrow the project.

## Evaluation and resource principles

Freeze one primary metric, bidirectional retrieval definition, candidate construction, temporal exclusion, split and aggregation before method experiments. Use calibrated global/local geometry only when representations are comparable. Treat participants, runs, stimuli and overlapping windows at their real dependency level. Use block/time-shifted and nuisance controls appropriate to autocorrelation; do not rely on IID window shuffles. Fit lag/view/layer/mapping selection on calibration data and count every paired observation used.

The provisional aggregate envelope remains 240 A6000 GPU-hours (MM-0/1: 0; MM-2: up to 10; MM-4: 35; MM-5: 25; MM-6: 50; MM-7: 80; contingency: 40). This is a planning envelope, not a permanent publication-scope ceiling or an allocation. Reassess it after each verified milestone. A promising, verified result may justify more participants, datasets, backbones, calibration draws or functional tasks when each expansion addresses a named scientific claim or reviewer concern; estimate cost and request bounded stage-specific authorization. Current MM-2A.2 consumption is 129,120,194 transferred bytes, approximately 129 MB persistent data, CPU inspection only, and 0 GPU-hours/Slurm jobs. No checkpoint was acquired and no model job ran.

### Publication-quality and evidence-driven expansion principle

Keep early development resource-efficient: one qualified dataset, one independent EEG/fMRI pair, frozen representations, strong conventional controls and lightweight predictive learning. These choices reduce iteration cost and do not cap the final ACM MM evidence. Distinguish smoke tests from publication-grade studies. Before submission, require a differentiated contribution, multimedia relevance, strong matched comparators, necessary ablations, paired-data efficiency, independent generalization suitable to the claims, participant-level statistics, reproducibility and publication-overlap review. When verified results are promising, expand only where the additional evidence answers a specific scientific or reviewer question; do not reject necessary scale solely because it exceeds a provisional budget. All expanded data and compute still require their own authorization. The current one-run NATVIEW approval is unchanged.

## Current stopping point

MM-0 is PASS; MM-1 remains PARTIAL. MM-2R's narrow scope is implemented; researcher-confirmed NITRC registration/noncommercial use cleared the provider access condition. MM-2A.2 acquisition is complete and its CPU inspection is PARTIAL: EEG/FMRI products are readable, but exact clock mapping and fMRI standard-space identity remain unresolved. Do not acquire another dataset or participant, download checkpoints, install model environments, run inference/training, use GPU/Slurm, access locked data, modify ICME/ICML artifacts, or push. The next proposed work is limited to resolving the recorded spatial-coordinate and timing provenance blockers, then preparing a separate MM-2B request. The one-run scope expires at completion and does not authorize MM-2B.
