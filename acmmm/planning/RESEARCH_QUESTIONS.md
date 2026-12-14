# Research questions and falsifiers

All questions remain provisional until MM-1 review and MM-2 input qualification. No experiment is authorized here.

## RQ1 — Cross-modal representation geometry

**Question:** Do independently pretrained EEG and fMRI foundation models contain transferable cross-modal geometry on simultaneous recordings after scale/depth calibration and temporal/nuisance controls?

**Hypothesis:** Some shared local or predictive information may exist, while raw global similarity or shared-backbone membership can overstate functional compatibility.

**Evidence:** calibrated representation similarity, mutual neighborhood overlap, bidirectional retrieval, and directed held-out embedding prediction. Compare independent frozen encoders, shared Brain-OF/UBM where native-compatible, random features, and conventional signal features. Raw cosine across incompatible coordinate systems is not an adequate measure.

**Falsifier:** apparent geometry vanishes under valid autocorrelation-aware nulls or fails to predict held-out cross-modal retrieval/utility.

## RQ2 — Physiological and encoder temporal support

**Question:** What is the contribution of acquisition lag, temporal integration and encoder context/locality/depth to representation alignment?

**Hypothesis:** Retrieval depends on effective support, not timestamp equality alone; fixed lag may help but will not necessarily explain all alignment variation.

**Evidence:** zero/fixed/calibration-selected lag; native context; layer and local/pooled outputs; uniform pooling; HRF-inspired weighting versus smoothness-matched generic filtering. Keep eligible pairs, candidate sets, effective support and splits fixed.

**Falsifier:** one conventional lag/support/pooling recipe explains the reproducible limitation across controls, leaving no residual that merits predictive views.

## RQ3 — Pair-efficient predictive views

**Question:** Do physiology-motivated unimodal predictive views improve cross-modal retrieval under limited paired supervision?

**Hypothesis:** After RQ2 diagnosis, a specific view family may preserve information transferable to a frozen fMRI anchor more efficiently than generic masking/views.

**Evidence:** frozen direct baseline, ridge/CCA/RRR/Procrustes, paired contrastive mapping, generic Platonic View Search/JEPA, nonlearned matched aggregation, fixed physiology weighting and smoothness control. Match pairs, unpaired data, trainable parameters, optimization, views, tuning and compute.

**Falsifier:** gain is explained by increased receptive field, generic smoothing, preprocessing, extra paired exposure, capacity or model selection; or there is no downstream retrieval/functional benefit.

## RQ4 — Generalization and utility

**Question:** Does any benefit transfer across held-out participants/runs, independent acquisition cohort, encoder backbone, or a meaningful neural/multimedia task?

**Hypothesis:** A valid temporal-observability mechanism should persist beyond one development cohort/checkpoint and yield functional value, possibly with explicitly counted target-cohort calibration.

**Evidence:** participant/run/stimulus-aware holdout, a frozen NATVIEW confirmation if qualified, alternative native-compatible backbone, and one supported downstream task. Report no-target-pair transfer separately from recalibration.

**Falsifier:** gain is confined to one cohort/checkpoint or only improves representation similarity without retrieval or functional transfer.
