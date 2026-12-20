# Project Scope — ICME/ICML Working Direction

Status: **authoritative research-scope definition** for the ICME/ICML working
track on `codex/t0-transfer`. R0 documentation-only consolidation; this file
does not authorize any experiment. For current execution/authorization state,
read [CURRENT_STAGE.md](CURRENT_STAGE.md). For the read-only ACM MM boundary,
read [docs/CROSS_PROJECT_BOUNDARY.md](docs/CROSS_PROJECT_BOUNDARY.md).

## Working title

**More Subjects or More Samples? Representation-Dependent Supervision Allocation for EEG-to-fMRI Prediction**

## Primary research question

At a fixed total paired-supervision budget, how does distributing supervision
across more participants versus more observations per participant change the
relative predictive utility of conventional EEG features and pretrained EEG
foundation-model representations?

## Primary contribution

- Representation-dependent supervision allocation.
- Participant diversity versus within-participant supervision.
- Interaction with downstream readout regularization and effective complexity.
- Controlled independent-cohort validation, if technically feasible.

## Primary evidence and evaluation

- **Primary evidence:** P1, P2, P3, and the P4-B0 B360 discovery-cohort bridge
  (verified public artifacts under `pilot/transfer/p1/`, `p2/`, `p3/`, `p4/`;
  see [docs/EVIDENCE_REGISTRY.md](docs/EVIDENCE_REGISTRY.md)).
- **Primary evaluation:** common-reference normalized MSE (participant-macro
  and ROI-macro NMSE on held-out participants) and the prespecified
  representation-by-allocation interaction
  `I = [NMSE_BP(N=9) − NMSE_PT(N=9)] − [NMSE_BP(N=3) − NMSE_PT(N=3)]`
  (with its frozen practical/confirmation criteria where applicable). P2/P3
  robustness and decomposition endpoints remain supporting/secondary
  diagnostics, not replacement primary outcomes.

## Explicit limitations

- Same-cohort discovery evidence is not independent confirmation.
- The B360 fixed-complexity screen failed (`I_bridge = -0.00516`, 8/12
  negative; C-fixed absolute effective df changes from 14.4 at B1440 to 3.6
  at B360; the bridge does not isolate a causal supervision-budget effect).
- Pretraining-specific causal advantage is not established.
- NATVIEW qualification failure is technical, not scientific falsification.
- No external validation result exists.

## Explicitly excluded as primary ICME contributions

The following are **not** primary ICME/ICML contributions of this track and
must not be used as its central claim: Platonic representation alignment,
modality complementarity, cross-modal dependence intervention, multimodal
fusion architecture, and multimodal domain generalization. Those directions
belong to historical exploration or to the separate ACM MM multimodal
interaction track as described in
[docs/CROSS_PROJECT_BOUNDARY.md](docs/CROSS_PROJECT_BOUNDARY.md). Shared
datasets, feature utilities, foundation encoders, and verification
infrastructure do not make the scientific contributions identical.

## Current scope boundary

The supported empirical evidence is the same-cohort representation-dependent
supervision-allocation finding from P1–P3 (with the P2 sampling sensitivity and
P4-B0 B360 fixed-complexity caveat preserved), now extended by the completed
full P6-B1 amended frozen discovery-cohort matrix (E25; 20,736 outer fits /
34,992 inner partitions / 475,632 Ridge solves-or-equivalent; independent
replay PASS). All five non-reference representations C2/F1/F2/M1/M2 received
the amended A1 exploratory label `DISCOVERY_COHORT_SUPPORTED_EXPLORATORY`, and
the discovery cohort may be described only as showing representation-family-
dependent allocation interactions under bundled frozen pipelines within the
12-participant NeuroBOLT discovery cohort, with explicit limitations: M1 Arm C
fixed-df does not meet criteria and M1/M2 show upper-alpha-boundary saturation;
global/native Arm A pooling attenuates interactions; M2 absolute NMSE exceeds
1; historical 26ch bridge is separate; sign-flip/Holm diagnostics are
exploratory only; no confirmatory/FWER/causal/pretraining-specific claim is
made. The completed P6-C bounded architecture-matched **fully random downstream**
pretraining controls for F1 CBraMod and F2 LaBraM Base (five seeds each;
3,840 outer fits / 5,760 inner partitions / 78,720 solves-or-equivalent;
independent replay PASS; decision `P6C_FULL_COMPLETE_INDEPENDENTLY_VERIFIED`)
add descriptive F1/F2 discovery-cohort evidence only: J mean positive in 1/8
and negative in 7/8 architecture×budget×arm cells, all |J mean| <0.01,
participant values mixed-sign 8/8, per-seed inconsistency 6/8; absolute NMSE/r/
R² and all metrics/diagnostics reported for every seed without seed selection
or n=60 inflation; no confirmatory/FWER/causal/external/pretraining-overclaim,
no M1/M2 pretraining-specific claim, no four-architecture random-control claim
(F3/F4 blocked), and LaBraM released forward does not instantiate/load VQ-NSP
tokenizer (tokenizer-only control deferred/not primary). The external
validation protocol is **not executed**: P4-B1 is blocked, P4-R found NATVIEW
infeasible under tested eligibility gates, P4-S0 is proposed only, and P6-D/P7
remain **NOT AUTHORIZED** (bounded P6-D proposal only, not executed). No
independent-cohort confirmation, no locked/development-data claim, and no
publication-readiness claim is made. P6-D (restored amended mechanistic/normalization-sensitivity scope: Task 1 geometry/readout diagnostics, 1,152 transductive_full501 + 192 UBM alternative-scaler outer fits =1,344, Task 3 synthesis) is **BLOCKED before real-data execution** (`P6D_BLOCKED_FEASIBILITY_BEFORE_REAL_DATA_EXECUTION`): literal per-allocation UBM alternative extraction requires ~1.10–1.16 forward-only GPU-hours (plus overhead) against a 1 GPU-hour cap, per-allocation replay features (~3.49 GB) conflict with the frozen 46 MB planning cache, and transductive multi-scan pooling/UBM allocated-segment contracts remain unresolved; no P6-D preaccess freeze, real-data execution, scientific results, or external-replication proposal issued; P7 remains NOT AUTHORIZED. See [CURRENT_STAGE.md](CURRENT_STAGE.md).
