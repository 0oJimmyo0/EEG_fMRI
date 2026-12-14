# Research positioning v2 — temporal observability mismatch

**Status:** approved scientific direction for MM-0/MM-1 planning; not an approved method or experiment.

EEG and fMRI are complementary measurements of related neural processes. EEG samples electrical activity at high temporal resolution and limited spatial localization; fMRI measures delayed, temporally integrated hemodynamic responses with complementary spatial information. Independently pretrained encoders add different windows, tokenization, context mixing, pooling, and training objectives. Thus matching timestamps or nominal window lengths may not align the representations' effective support.

We distinguish (1) dataset-induced stimulus-sequence mismatch, (2) physiological temporal observability mismatch that persists during synchronized measurement, and (3) encoder-specific nominal/effective receptive support. THINGS/BrainFLORA addresses shared-stimulus semantics across different cohorts, not synchronized neural states; it cannot resolve (2) by itself. CineBrain is the leading simultaneous candidate, but has six independent people and unresolved release-level native-input/timing details. NATVIEW is a conditional external cohort, not a controlled TR-only experiment.

The scientific target is functional transfer under limited, explicitly counted simultaneous paired supervision. The provisional method direction is temporal-observability-aware predictive view construction for an independent EEG encoder aligned to a frozen native fMRI representation. Existing Platonic view search, JEPA, contrastive projection, soft temporal positives, temporal alignment and EEG-to-fMRI translation sharply constrain novelty. This hypothesis proceeds only if MM-5 shows a repeatable limitation beyond conventional alignment and smoothing.

The conceptual observation equations `x_E(t)=M_E[s](t)+ε_E(t)` and `x_F(t)=M_F[h*s](t)+ε_F(t)` are motivating abstractions, not validated universal neural generative models. A fixed HRF, latent convolution, shared-state identifiability, causal interpretation, universal alignment, clinical utility, and improved performance are not assumed.

The complete scope boundaries and stopping rules are in `PUBLICATION_SCOPE_MATRIX.md`, `RESEARCH_QUESTIONS.md`, and the master plan. Earlier BrainFLORA semantic-first planning remains preserved in `RESEARCH_DIRECTION_COMPARISON.md` and source audits as historical/conditional; the new direction supersedes it for future investigation, not its findings.
