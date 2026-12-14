# ACM MM 2027 — master research plan

**Status (2026-12-13):** MM-1.0 recovered; MM-1.1 preserved as PARTIAL; MM-1.1R PARTIAL. This is a planning record, not authorization to run experiments.

## Scientific objective

Test whether independently pretrained EEG and fMRI representations can acquire compatible, functionally useful geometry from limited shared supervision. The eventual claim must be narrower and falsifiable. The current candidate is **semantic/stimulus-aligned transfer**: EEG and fMRI from separate THINGS cohorts share image stimuli, but are not simultaneous neural states. Pair-efficient predictive view learning is a hypothesis, not an approved architecture or novelty claim.

## Current qualification decision

- **Primary candidate:** BrainFLORA's single-modality visual retrieval protocol, with THINGS-EEG2, THINGS-fMRI and the exact THINGS-Images gallery. This is an experimental parent and retrieval protocol, not an independent foundation-model alignment baseline.
- **Conditional secondary:** CineBrain/CineSync for simultaneous physiological alignment, only after a run-level synchronization and derivative-layout audit. Its published task is brain-conditioned video generation; no paper-native standalone retrieval evaluator was located.
- **Foundation encoders:** Brain-OF Base and Universal Brain Model are conditional frozen encoders. Native inference and checkpoint-specific pretraining overlap remain unverified in this project. Brain-JEPA, LaBraM and CBraMod are deferred pending exact input and cohort compatibility.
- **NeuroSync-Bench:** related work only; excluded from mandatory implementation. Its reported findings are preserved and are not judged invalid.
- **ICME separation:** ICME owns continuous EEG-to-BOLD prediction and preprocessing/pretraining effects. ACM MM must center semantic or latent cross-modal representation alignment, retrieval/transfer and new validation, with separate claims and tables.

## Pairing regimes

1. **Simultaneous physiological pairing:** same participant and time period, as reported for CineBrain. It can support temporal correspondence if the run-level clocks and lag are verified.
2. **Shared-stimulus semantic pairing:** separate recordings share image/stimulus identities, as in THINGS modalities. It supports stimulus-semantic geometry, not instantaneous neural-state equivalence.
3. **Nonsimultaneous participant pairing:** same person, separate acquisition sessions, such as LEMON EEG/fMRI. It can support participant-level transfer, not time-specific correspondence.

All protocols and claims must name the regime explicitly.

## Complete roadmap

| Phase | Stages | Status and exit condition |
|---|---|---|
| 1. Research qualification | MM-1.0 recovery; MM-1.1 historical dataset qualification; MM-1.1R benchmark replacement; MM-1.2 novelty matrix; MM-1.3 native model contracts; MM-1.4 research question freeze; MM-1.5 master experiment specification | MM-1.0 recovered. MM-1.1 remains historical PARTIAL. MM-1.1R PARTIAL. MM-1.2 through MM-1.5 NOT STARTED. No architecture before review. |
| 2. Data and infrastructure | MM-2.1 pinned environment; MM-2.2 bounded approved acquisition; MM-2.3 EEG input audit; MM-2.4 fMRI input audit; MM-2.5 pairing/synchronization; MM-2.6 split freeze; MM-2.7 independent data audit; MM-2.8 conditional dataset integration | NOT STARTED. Require a separately approved protocol and successful provenance/input gates. |
| 3. Official baseline reproduction | MM-3.1 task-native parent; MM-3.2 conventional controls; MM-3.3 LaBraM; MM-3.4 CBraMod; MM-3.5 fMRI foundation encoder; MM-3.6 Brain-OF; MM-3.7 UBM; MM-3.8 matched learned baselines; MM-3.9 Platonic Reasoning; MM-3.10 LeJEPA; MM-3.11 justified comparators; MM-3.12 baseline freeze/audit | NOT STARTED. One baseline at a time; paper-native, project-matched, partial and blocked outcomes remain distinct. |
| 4. Scientific diagnosis | Representation locality, depth, preprocessing, observability, pair efficiency, shortcut sensitivity, collapse/effective rank and functional transfer | NOT STARTED. Establish a reproducible limitation before proposing a method. |
| 5. Method development | Mathematical specification; generic reference; domain-informed views; pair-budget accounting; one intervention; numerical verification; bounded pilot; matched comparison; go/no-go | NOT STARTED. NeuroPlatonic is a working name only; no architecture is approved. |
| 6. Publication-grade experiments | Matched baselines, paired/unpaired data efficiency, cross-backbone/participant/stimulus/dataset tests as relevant, controls, ablations, statistics, locked final evaluation | NOT STARTED. Only after G0–G4 gates and explicit access authorization. |
| 7. Publication/reproducibility | Independent audit, claim-to-evidence, results freeze, manuscript, ICME overlap review, release package, policy/deadline verification and submission preparation | NOT STARTED. March 31, 2027 is an internal target only, not a verified ACM deadline. |

## Gates and scientific standards

- **G0:** reproducible reference and dataset/model pathways qualified.
- **G1:** native preprocessing, model state, inputs and cache provenance verified.
- **G2:** frozen conventional and published baselines under a matched protocol.
- **G3:** a repeatable alignment limitation remains after shortcut controls.
- **G4:** one method change improves over the strongest matched control or yields a clear new finding.
- **G5:** generalization is demonstrated at the participant/stimulus/cohort/backbone unit relevant to the claim.
- **G6:** publication evidence and overlap review pass.

Use one declared primary metric and comparison per approved protocol. Respect participant/stimulus/run dependencies, count all paired data used for selection and tuning, preserve negative results, and do not optimize on locked outcomes.

## Resource envelope (planning only)

The provisional ceiling is 240 aggregate A6000 GPU-hours: compatibility 10; baseline reproduction 35; diagnosis 25; method development 50; final experiments 80; contingency 40; research qualification 0. It is not authorization. Measure throughput only after a future approved smoke test. The present task used zero GPU-hours and did not acquire participant data or model weights.

## Current stop boundary

Only MM-1.0 recovery and MM-1.1R public-source qualification are in scope. Do not proceed to MM-1.2, implementation, data/checkpoint download, preprocessing, inference, training, Slurm, architecture design, locked-data access or publication actions without approval of the relevant stage.
