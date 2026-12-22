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
tokenizer (tokenizer-only control deferred/not primary). The completed P6-D-A amended mechanistic/normalization-sensitivity investigation (Option A A1–A3; 4,320 scan-specific `transductive_full501` non-deployable Ridge models + 192 non-primary/non-deployable training-only UBM alternative-scaler outer models = 4,512 outer models; Task-1 complete geometry/readout diagnostics independently replayed; final decision `P6DA_FULL_COMPLETE_INDEPENDENTLY_VERIFIED`) adds only bounded same-cohort descriptive findings: Task-1 diagnostics/α-df-boundary reconciliation and metric-orientation audit (oriented R² agrees 30/30 primary and 40/40 random, oriented Pearson 29/30 primary with single `M1|C|B720` genuine oriented disagreement and 40/40 random; no false LaBraM F2 metric-disagreement claim); transductive normalization changes are heterogeneous (1/24 negative; C1 reference itself shifts, |ΔG_ref_C1| up to 0.01036), with no uniform improvement or causal claim; UBM alternative-scaler changes are small positive (mean +0.000732 NMSE change across four groups) with mixed-sign M1 interaction delta by budget and do not replace official full-record preprocessing; no confirmatory/FWER/causal/external/deployability/pretraining-specific claim is made; F1 CBraMod pretraining-specific benefit remains not established and no M1/M2 pretraining claim is made. The external validation protocol is **not executed**: P4-B1 is blocked, P4-R found NATVIEW infeasible under tested eligibility gates, P4-S0 is proposed only, and **P7 remains NOT AUTHORIZED** (the P6-D-A external replication proposal is NOT AUTHORIZED/NOT EXECUTED). No independent-cohort confirmation, no locked/development-data claim and no publication-readiness claim is made. The earlier P6-D Task-0 feasibility-blocker record is historical and superseded by the explicitly authorized P6-D-A A1–A3 amendments; STOP after P6-D, P7 remains NOT AUTHORIZED. See [CURRENT_STAGE.md](CURRENT_STAGE.md).


## P7-R0 scope update (2026-12-21; audit/search only; no execution)

P7-R0 completed a source-driven technical audit of the P7-A1a ds003768 `TECHNICAL_NO_GO`, refreshed the systematic external dataset search, compared exact B1440 / reduced-budget / cross-domain replication designs, recomputed statistical and support feasibility, and prepared a separately authorizable next-stage protocol; see `pilot/transfer/p7/p7r0/` and `CURRENT_STAGE.md`. No external replication, payload acquisition, real-data qualification, model extraction/fitting/scoring, GPU execution or NeuroBOLT experiment was performed. P6-D-A remains accepted complete/independently verified with its bounded descriptive claim boundaries. Historical decisions remain preserved: P4-B1 blocked, P4-R NATVIEW infeasible, P4-S0 ds006040 NO-GO, P7-A0 metadata decisions, P7-A1a ds003768 `TECHNICAL_NO_GO`; no external validation exists. Recommended primary next action is Option 2 — a different dataset's technical qualification (proposed P7-A2 EBRAINS Charite 50, NOT AUTHORIZED). **P7-A2, P7-A1b, external acquisition/replication and all subsequent stages remain NOT AUTHORIZED; STOP after P7-R0.**


## P7-A2-P scope update (2026-12-21; preparation only; NOT READY for pilot review; no execution)

P7-A2-P completed Charité EBRAINS (`10.25493/rsfp-ps6`) access/independence audit, source/implementation audit, prospective preprocessing protocol and realistic synthetic fixtures, synthetic qualification, statistical design/operating-characteristic simulations, frozen proposed pilot configuration, resource/acquisition plan and independent verification (PASS 252 checks/0 failures); see `pilot/transfer/p7/p7a2p/` and `CURRENT_STAGE.md`. No neural payload, private historical data, container download, GPU, checkpoint, model fitting/scoring, shared-environment or ACM MM modification occurred; P7-R0 accepted complete; P7-A1a `TECHNICAL_NO_GO` and all historical decisions/claim boundaries preserved. Readiness: **access FAILED/BLOCKED_ON_RESEARCHER_ACTION** (EBRAINS restricted access/DUA/request/selective download/exposure), **methodology FAILED/BLOCKED** (gradient AAS `(4,4)` TR1.94 narrowband alpha amplification 1.15–1.21 vs 0.95–1.05; dev-only `(8,8)` remedy requires versioned Protocol v2 + fresh held-out qualification; only `ssp_rank2` passes synthetic BCG non-overlap gates with overlap alpha 0.754 risk; no CWL), **implementation PASS synthetic harness**, **statistics PASS_WITH_DOCUMENTED_LIMITATIONS** (Design A B1440/N3-N6-N9/S=501 preserved; observation-count vs duration-matched sensitivity B_dm=1566/S_dm=560; exact-t Holm audit; complete-rule OC; conditional-on-training-core limits; attrition N47; deterministic roles; matched random encoder requirement), **resources FAILED/BLOCKED/UNVERIFIED** (fMRIPrep 23.0.1 metadata verified only; original 40 GB/150 CPU-h not assumed sufficient; revised caps need approval; FreeSurfer license/SDC/STC/dummy unresolved). Decision `P7A2P_NOT_READY_FOR_PILOT_REVIEW_ACCESS_METHODOLOGY_RESOURCE_BLOCKERS`. **P7-A2-E, external acquisition/replication, fallback datasets and subsequent stages remain NOT AUTHORIZED; STOP after P7-A2-P.**


## P7-A2-R scope/readiness update (2026-12-21; verification/closeout; STOP)

P7-A2-R completed analytical/implementation audit, source comparison, prospective qualification methodology, development selection, frozen Protocol V2 (`(32,32)`) and one pre-registered fresh held-out synthetic qualification run, then resumed closeout verification/documentation only. Gradient-only Protocol V2 AAS `(32,32)` synthetic qualification **A** (full neural-preservation standard held-out 7/7 + native partial 1/1 + fresh frequency check); historical `(4,4)` fails 9/10 gating held-out records. Independent verification found combined AAS+`ssp_rank2` BCG paired counterfactual re-estimates data-dependent SSP projectors separately per condition, so paired neural metrics are confounded full-pipeline incremental effects, not fixed-projector isolated transfer; combined neural-preservation classification **D/INSUFFICIENT_EVIDENCE** and requires repair/reanalysis; combined artifact/QRS/BCG suppression gates remain valid. Headline 10/10 frozen gate records is not 10/10 full neural preservation (7 full + 1 native subset + 1 combined partial-confounded + 1 combined artifact-only). Intrinsic limitations preserved: TR-harmonic null space, severe nonstationarity temporal residual, BCG overlap attenuation, synthetic-to-real generalization unresolved. Revised decision `P7A2R_METHODOLOGY_PARTIALLY_QUALIFIED_COMBINED_BCG_INSUFFICIENT_EVIDENCE_TECHNICAL_PILOT_NOT_READY`; EBRAINS access/DUA/license/exposure, FreeSurfer, resources and payload metadata/SDC/slice-timing/dummy blockers unchanged; P7-A2-E NOT READY/NOT AUTHORIZED. Updated support: `(32,32)` edge loss 64 TRs, history 9, V661 max support 588, min V S=501=574, slack 87; duration-matched S_dm=560 min V=633/slack28. Independent verifier receipt 697 checks with 1 substantive projector-isolation failure (integrity/arithmetic passed); resources within cap; no payload/container/GPU/checkpoint/model/shared-env/ACM MM changes. STOP after P7-A2-R.


## ICME-R0 scope/readiness update (2026-12-21; reviewer-concern and multi-dataset readiness audit only; STOP)

ICME-R0 completed the reviewer-concern and multi-dataset readiness audit under `pilot/transfer/icme_r0/` (`ASSET_INVENTORY.md`, `REVIEWER_CHECKLIST.md`, `VERIFIED_EVIDENCE_TABLE.csv`, `DATASET_FEASIBILITY_MATRIX.csv`, `BUDGET_SUPPORT_ARITHMETIC.md`, `RESOURCE_ESTIMATES.md`, `MULTICLARID_TECHNICAL_PREREQUISITES.md`, `icme_r0_verify.py`, `ICME_R0_VERIFICATION_RECEIPT.json`; independent verifier 205 checks/0 failures). All 13 reviewer concerns were mapped to exact existing evidence/gaps; P3/P5/P6 headline metrics were independently reconstructed from committed public-safe artifacts (signs, participant counts, aggregation, denominator structure, montage separation, uncertainty). Support feasibility was recomputed using actual correction windows (Protocol V2 AAS `(32,32)` edge=64 for raw EEG; authoritative distributed-preprocessed edge=0 for MULTI-CLARID; historical `(4,4)` reference only): Charité metadata max588/minV574/slack87; MULTI-CLARID preprocessed max292/minV509 (B720 N3 fit, B360 fit, B1440 N3/S501 fail) and raw+AAS max228; ds003768 AAS max214 (B1440 N6/B720 N3 now fail; P7-A1a TECHNICAL_NO_GO preserved); ATR Prisma max610 (all/S501 fit; duration-matched 1008 s fails), Verio max151 (B1440 N9 now fail); ds006040 max118 (B1440 N9/B720 N6/B360 N3 now fail; NO-GO/16-of-28 ACM MM exposure preserved); NATVIEW excluded 0/22. MULTI-CLARID is metadata-feasible reduced-budget/reduced-support distributed-preprocessed-EEG candidate only and real-data eligibility UNVERIFIED; Charité access/DUA pending; ATR application/noncommercial pending; no external validation result exists. Scope executed read-only/CPU-only with no payload acquisition/inspection, private outcomes, preprocessing, containers, GPU, checkpoints, fitting/scoring, literature review or manuscript drafting; resource use within caps (conservative <1 CPU-h, 0 GPU/downloads/payload/fitting/checkpoints, new storage <1 MB). Preserve all historical decisions/claim boundaries/exposure restrictions/frozen artifacts (P7-A2-R combined BCG defect, P7-A2-E NOT READY/NOT AUTHORIZED, P1–P6 same-cohort discovery only, F3/F4 blocked, ACM MM isolated). **STOP after ICME-R0; no further work is authorized.**


## ICME-R2A scope/readiness update (2026-12-22; bounded MULTI-CLARID 3-participant technical qualification; STOP)

ICME-R2A completed the bounded acquisition and technical qualification of three deterministic metadata-only selected MULTI-CLARID (`ds005795` 1.0.0, snapshot `a225eb46…`, CC0) resting-state participants, under `pilot/transfer/icme_r2a/` (frozen config/pre-access receipt, synthetic tests 43/0, acquisition 60/60 objects/387,783,761 B PASS, qualification results/QC table/support table, fMRI prerequisite report, repair record, resource ledger, technical status, reviewer checklist update, independent verifier receipt **106 checks/0 failures**). Distributed author-preprocessed BrainVision only (BrainVision Analyzer 2.3: MR correction, 0.3–125 Hz, 500 Hz, CWL correction; raw request-only not acquired); exact historical P6 19-ch contract; official MNE 1.13.2 500→200 Hz event-preserving resampling; 16-s pretrigger 3200 samples with inclusive 3201-sample centering and four ordered 4-s bins; B720≥240 contiguous/total and B360≥120; no interpolation/concatenation/outcome exclusion/signal-based offset optimization; unresolved provenance BLOCKED never automatic PASS. Results: `pilot_A` `TECHNICAL_NO_GO` (hard fail `support_B720`: 2 direct frame-RMS outliers → 12 HRF-contaminated frames; total valid 264, longest contiguous 159 [8,166]; B360 PASS); `pilot_B`/`pilot_C` `TECHNICAL_BLOCKED` (no hard fail; 292/292 contiguous [8,299], B720/B360 PASS) because EEG reference (`Unknown`, empty BrainVision channel refs), dummy-volume provenance (documentation-silent; count-consistent H0 only for diagnostics) and distributed author preprocessing exact artifact-correction parameters/rank/order are unresolved. Acquisition integrity, channel identity/units/QC, 300-trigger/vmrk/MNE-annotation sync (0 jitter/0 drift, exact positions), H0 1:1 alignment (300 volumes TR2.0 residual 0 ms), resampling/window construction, BOLD/anatomical headers PASS all three. fMRI prerequisites BLOCKED/not executed: BOLD 80×80×37×300, 37 valid SliceTiming, TR2.0, T1w/PDw present, no fieldmaps (0/670), no fMRIPrep/FSL/ANTs/FreeSurfer license/container, no BOLD signal/ROI work; physio TSV structurally inconsistent (embedded headers/multiple segments/duplicate segment/~99.2 Hz vs 496 Hz sidecar) fail-closed; ECG/CWL/gradient diagnostics descriptive only with explicit limits. Three pilots are technical-pilot exposed permanently ineligible for untouched evaluation; three pilots do not establish cohort-wide eligibility; no external validation result; no scientific model evaluation. Implementation repairs versioned (Unicode micro units, headerless/embedded-header physio parsing); frozen pre-access artifacts preserved; failed attempts preserved privately and counted; no thresholds/methodology changed. Resources within caps (payload 387,783,761 B ≤2 GB; private apparent 388,804,121 B/470 MB block ≤8 GB; CPU ~47.6 script CPU-s/<0.5 CPU-h conservative ≤12 CPU-h; 1 core; RAM ~1.10 GB ≤32 GB; GPU/containers/checkpoints/fitting/scoring/outcomes 0). Preserve all historical decisions/frozen artifacts/exposure restrictions (P7-A2-R combined BCG defect, P7-A2-E NOT READY/NOT AUTHORIZED, P4/P5/P6 decisions, ICME-R0, locked-test EXPOSED, development CLOSED, ds003768 pilots exposed, NATVIEW/ds006040 restrictions, F3/F4 blocked, ACM MM isolated). **STOP after ICME-R2A; no cohort expansion, fMRI preprocessing, replication, other datasets or model/GPU/checkpoint/outcome work is authorized.**


## ICME-R2B-R4 scope update (2026-12-21; E1-E7 sequential internal evidence package; in progress)

Explicit researcher authorization accepted for ICME-R2B-R4 Tasks E1-E7 after ICME-R2A complete. Authorized: consolidate P2–P6 discovery evidence (E1), prediction-error decomposition using compatible existing discovery predictions (E2), participant-level statistical robustness (E3), new matched-temporal-block CPU Ridge experiment using existing verified discovery feature caches only (E4), readout/dimensionality robustness consolidation (E5), allocation-efficiency analysis using observed full-budget matrices (E6), and public-safe deliverables/figures/tables/independent verification (E7). Resource caps: CPU ≤16 cores, RAM ≤64 GB, cumulative ≤64 CPU-hours, incremental private storage ≤10 GB including temp, GPU 0, downloads 0. Preserve development CLOSED, former locked test EXPOSED/unavailable (P5 public-safe aggregates only), ICME-R2A technical blockers (EEG reference/dummy-volume/preprocessing provenance, no fieldmaps/fMRIPrep/license, physio inconsistency), all historical artifacts/decisions and ACM MM isolation. No external datasets, new feature extraction, neural training, containers, checkpoints, shared-env modifications or manuscript/literature work. Frozen deliverables under `pilot/transfer/icme_internal/`; public-safe only.

## ICME-R2B-R4 completion update (2026-12-21; E1-E7 complete and independently verified; STOP)

E1–E7 executed under explicit researcher authorization and frozen Task 0 spec/E4 manifest/config: E1 consolidated P2–P6 evidence (1117/0), E2 scan/ROI error decomposition (853/0; closure 0), E3 participant robustness (856/0; sign-flip/Holm and P5 sign-flip reproduced), E4 matched-temporal-block experiment (synthetic 49/0, qualification 178/0, 576-state production complete, independent replay 16739/0), E5 readout robustness (75/0), E6 allocation efficiency (467/0), E7 figures/tables/reports and final independent verification (137/0, `ICME_R2B_R4_COMPLETE_INDEPENDENTLY_VERIFIED`). All public-safe deliverables under `pilot/transfer/icme_internal/`. Failed attempts preserved/counted, no methodology/threshold change. All historical decisions/exposures/external blockers preserved. STOP after E1–E7; no further stage authorized.


## ICME-R5 scope/audit update (2026-12-21; adversarial methodological audit and reporting repair complete; STOP)

ICME-R5 additive public-safe deliverables under `pilot/transfer/icme_r5/` (frozen `icme_internal/` originals preserved unchanged) completed and independently verified (93 checks/0 failures): reporting corrections for E6 metric agreement (unique-context pairwise counts; all primary arms N3→N6 NMSE/R² 53/54, NMSE/r 37/54; N6→N9 54/54, 30/54; Arm A both 18/18, 12/18; zero ties; three-way reported separately) and E2 closure (true scan/ROI max abs 5.329070518200751e-15, not 0.0); primary Arm A interaction robustness (15/15 zero LOO sign reversals, separate from 79/480 broader sensitive effects); adversarial E4 audit (125/0; six B−C interactions: 5 negative, 0 positive, 1 inconclusive; design/replay limitations documented); error-decomposition interpretation audit (390/0; correlation term depends on prediction scale, not causal attribution); final verified results/claims/unresolved concerns/corrected figures/tables. No new scientific fitting, feature extraction, external data, GPU, containers or restricted outcome access; resource caps respected. All external technical blockers and prior decisions/exposures preserved. STOP after ICME-R5.


## ICME-R6 completion update (2026-12-21; reference sensitivity, attribution and matched-random E4 extension; STOP)

ICME-R6 executed and independently verified under `pilot/transfer/icme_r6/` (frozen `icme_internal`/`icme_r5` preserved): alternative-reference contrasts vs C1/C2 across P6-B1 and E4; complete 15-pair six-family and 6-pair E4 pairwise matrices with antisymmetry/identity verified; reference-independent heterogeneity with symmetric exclusion (no C1 outlier label); descriptive initial-performance/headroom diagnostics with explicit mathematical coupling G=N3−N9 and no causal/post-hoc/significance claims; cross-contract robustness incl. historical 26ch bridge, global pooling, PCA64/128, arms A/H/C and existing P6-C random controls with explicit missing cells; R6.6 E4 matched-random extension on existing P6-C random F1/F2 five-seed caches (1440 states/2880 arm configs; synthetic 25/0, qualification 164/0, production complete, independent replay 1971/0; all seeds retained; J near zero/variable; no equivalence claim). All R6 analyses exploratory; external datasets/features/random init/GPU/checkpoints/restricted outcomes not used. Prior historical decisions/exposures/blockers preserved. STOP after ICME-R6.


## ICME-R7 completion update (2026-12-21; three-dataset technical qualification; STOP)

Evaluated authorized three-dataset expansion without new research directions/model comparisons: NeuroBOLT existing verified primary cohort preserved (`TECHNICALLY_QUALIFIED` existing only; development CLOSED, locked test EXPOSED/unavailable; no accessible untouched pool); OpenNeuro ds002739 three deterministic technical pilots acquired selectively within 2 GB cap and technically inspected (event alignment pass; BOLD 771 volumes/TR2 pass; released BOLD not MNI-space, native oblique xform_code 1; DiFuMo extraction not executed; 19-channel mapping/full EEG QC unresolved; duplicate decompressed prefix anomaly pilots B/C) classified `PARTIALLY_QUALIFIED`; MULTI-CLARID ds005795 recovered from existing R2A assets only, remains `BLOCKED`. `THREE_DATASET_COMPATIBILITY.csv` covers support budgets, allocations, standard-19, C1/C2/covariance/CBraMod/LaBraM, DiFuMo-64, participant-disjoint design, observation-vs-duration, rest-vs-task, nuisance/temporal-shift controls and attrition. Technical pilots remain permanently excluded; nominal untouched 52 but 0 external qualified; ≥20 eligible/≥10 untouched target not currently met. All prior decisions/exposures/blockers and frozen originals preserved. STOP after ICME-R7.


## ICME-R8 completion update (2026-12-21; external technical recovery and pilot implementation; STOP)

Recovered existing assets and bounded technical processing only; no scientific model fitting/EEG–BOLD outcomes. ds002739 source-level duplication established: pilot_B/C complete decoded EEG signals identical across both runs (headers differ only timestamp; quarantined); pilot_A unique; channel names not embedded, ELP order candidate only, exact mapping/units/reference unresolved; full-record candidate-19 support heterogeneous. Task-local SimpleITK 2.5.7 registration passed 6/6 ds002739 runs and 3/3 MULTI-CLARID pilots (motion+EPI→T1+T1→MNI), synthetic 12/0; DiFuMo-64 targets 771×64 ds and 300×64 MULTI finite, independent decoder verified 9/9 rel~1.1e-5; no fieldmaps for MULTI (distortion limitation). Prospective CAR track qualified mathematically separate; dummy-volume timing remains UNRESOLVED documentation-silent. Classifications: NeuroBOLT existing primary TECHNICALLY_QUALIFIED only; ds002739 PARTIALLY_QUALIFIED (21 nominal untouched, 0 qualified); MULTI-CLARID PARTIALLY_QUALIFIED (31 nominal untouched, 0 qualified); eligibility not pooled; no full-cohort acquisition authorized. Resources: payload 4.78 GB, private 14.62 GB, software 0.33 GB, GPU 0, failed attempts 25; final independent verifier 81/0. All prior decisions/exposures/blockers and frozen originals preserved. STOP after ICME-R8.


## ICME-R9 completion update (2026-12-22; external cohort qualification and preparation; STOP)

Authorized R9 executed under `pilot/transfer/icme_r9/` with no new payload and no predictive fitting/scoring/checkpoint/outcome access. Task1 MULTI-CLARID (ds005795 v1.0.0) synchronization audit failed: func/eeg events TSVs byte-identical across modalities and all pilots, identical vmrk scanner positions, BOLD sidecar duration 613.893 s vs 300×TR2=600 s (+13.893 s), zeroed `acq_time`, no dummy/discard/offset documentation, physio repeated headers/3 blocks/496 Hz anomaly; fatal limitations identified, versioned synchronization qualification protocol v1 recorded (not a Task2 freeze), author clarification prepared unsent, Task2/3 skipped, expansion stopped; classification NO_GO as released, actual eligible untouched eval 0 (3 exposed pilots; up to 31 remaining not acquired). Task4 ds003768 existing three pilots only: fieldmap audit single EchoNumber-2 magnitude/intensity-like image with no Units or phase/B0 → SDC unusable/not executed; R8-style motion/registration/DiFuMo-64 ROI 3/3 PASS (motion max rot ≤1.69°/trans ≤3.07 mm; registration NMI final 0.251–0.262, Dice 0.929–0.940, max disp ≤18.31 mm, J min ≥0.850, coverage ≥0.9997; targets 286×64 finite, 0 zero-var, independent LS rel 3.66e-6–4.39e-6, coord equivalence 0.0) resolves spatial preprocessing/ROI blocker but not SDC; prior P7-A1a `TECHNICAL_NO_GO`, exposure and hard failures preserved (BCG ratios 0.5086/0.5801/0.6478, pilot_B required-19 flatline, support longest 115/0/238 and total 228/0/256 fail all). B360 prioritization: support-only pilot_C N3 T, pilot_A N6/N9 T, pilot_B none; no eligible participant; B360 not authorized. P7-A2-R combined-condition fixed-projector defect confirmed and corrected estimator verified on fresh synthetic seeds 9101–9104 (8/8 structural checks PASS; equivalence residual ≤3.11e-14 µV; old adaptation/neural RMS 0.0033–0.0375; overlap adverse limitation remains); no real-pilot application; prior P7-A2-P/R decisions preserved. Classifications: MULTI-CLARID NO_GO; ds003768 NO_GO; overall R9 NO_GO; predictive experiments cannot proceed. Resources: payload 0 B; private ~2.117 GB (<60 GB); CPU conservative ~1.32 CPU-h (<150); GPU 0; failed attempts 3; final independent verifier 37/0 PASS. All prior frozen artifacts/blockers/exposures preserved. STOP after ICME-R9.

## ICME-R9B completion update (2026-12-22; public external dataset qualification and conditional cohort preparation; STOP)

Authorized R9B executed under `pilot/transfer/icme_r9b/` with no model fitting/foundation-model extraction/prediction/outcome inspection/checkpoint/GPU/manuscript work. Task1 pinned ds007216 v1.2.0 CC0 (no newer release), audited 24 participants/47 sessions/140 ExperienceSampling runs, resolved P7-A0 run-level marker/report anomalies, verified standard-19 channels/µV, 5000 Hz raw + 250 Hz CWreg derivative, BOLD 96×96×81 TR2.0/81 slices, ses-001 T1w 0.8 mm and dual-echo fieldmaps, full release 123.45 GB and selective 24-run cohort 17.43 GB (<20 GB). Task2 froze versioned protocol before signal payload: standard 19, 16-s histories at 200 Hz, DiFuMo-64 targets, B360 primary N3/N6/N9=120/60/40, B720 secondary=240/120/80, common pool per budget, deterministic participant-disjoint roles, target ≥20 incl ≥10 untouched eval, ES probe/response/transition/fixation period definitions, target-side nuisance residualization, artifact/QC/registration/motion/fallback rules; Amendments V1–V3 transparently repaired invalid raw-vs-derivative neural gate, trigger double rounding and noisy-ECG QRS detection (original negative/pre-repair preserved). Task3 two pilots passed independent verification (pairing/triggers/derivative markers, units/reference, gradient 0.0274/0.0219, cardiac 0.1265/0.1038, motion/registration/ROI LS, primary support 300/308 frames; S1 fixation-only 25/24 limitation), permanently outside eval. Task4 conditional cohort processed all 24 with memory-bounded R8-style pipeline; 2 selected-run failures recovered by predeclared same-participant first fallback runs, 1 participant remained ineligible after fallback (cardiac residual >0.30; final attrition 1/24): B360 eligible 23 (training 10, untouched eval 13, qualified); B720 eligible 17 (training 8, eval 9, not qualified); duplicate fingerprints 0; private eligibility/sealed-eval/allocation manifests. Task5 classification **READY_FOR_EXTERNAL_EXPERIMENTS**; Task5 bounded dataset fallback not triggered; no author contact. Recommended minimal R10: B360 N3-vs-N9 C2 vs frozen CBraMod + matched random on 10 LOO training-core universes/12 pair-balanced draws and sealed untouched eval; B720 secondary not qualified/not to be run; separate authorization required. Payload 19,302,040,170 B; private 25,208,008,370 B; failed attempts 12; final independent verifier 51/51 PASS; prior frozen artifacts/exposures/blockers preserved. STOP after ICME-R9B.
