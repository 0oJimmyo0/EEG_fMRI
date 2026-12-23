# Transfer Project Progress & Recovery Log

> **Authoritative current stage/authorization is `CURRENT_STAGE.md`; current
> scope is `PROJECT_SCOPE.md`; cross-project boundary is
> `docs/CROSS_PROJECT_BOUNDARY.md`.** This file is the chronological recovery
> log; historical entries below are preserved evidence/context, not current
> authorization.

## ICME-R13A2 COMPLETE (2026-12-23; explicit STOP after R13A2)

- Outcome-blind proposed R13B contract V2 complete (`22/22 PASS`, `pilot/transfer/icme_r13a2/R13A2_VERIFICATION_REPORT.md`); zero real target access/R12G edits/R13B execution.
- Resolved `B180 k=60` identity shift (`ds003768 B270`: 30/45, `B180`: 15/30; `ds002725 B360`: 30/60, `B180`: 15/30); documented `ds002725` pseudo-randomized trial order (`67.573 s` diff, 0-frame `B360` overlap → cross-participant stimulus-aligned infeasible); proposed primary **`D = I_A(F1 vs C1) - I_C(F1 vs C1)`**; quantified allocation overlap (`ds003768` `N3` `1.000`, `N6` `0.780`, `N9` `0.493`); `R12GDiagnosticInterface` unbound. **Explicit STOP after ICME-R13A2.**

## ICME-R13A COMPLETE (2026-12-23; explicit STOP after R13A)

- Outcome-blind study preparation complete (`17/17 PASS`, `pilot/transfer/icme_r13a/R13A_READINESS_REPORT.md`); zero fMRI target access, fitting on real targets, scoring, R12G edits, downloads, or R13B execution.
- Locked roles (zero cross-budget crossing; R11G manifests preserved): `ds003768` `B270`/`B180` 10/12 (360 `AG(2,3)` allocs/budget); `ds002725` `B360`/`B180` 6/5 (20 `N3` subsets + 2 deduplicated disjoint `N6` blocks, `p_min=0.0625`).
- `462/462` EEG-only feature caches (`C1,C2,F1,F2,R1×5,R2×5` × 33, `repeat=0.0`, FP32 `b1 vs b8` `max_rel <= 6.63e-7`); Task 4 synthetic controls `13/13 PASS`; storage `0.156 GB`, GPU `~0.046 A6000-h`. **Explicit STOP after ICME-R13A.**

## ICME-R11G COMPLETE (2026-12-23; explicit STOP after R11G)

- Partial-coverage qualification completed under unchanged technical/artifact/spatial/exposure gates (`40/40 PASS`, `pilot/transfer/icme_r11g/R11G_FINAL_REPORT.md`); all R11B–R11F decisions preserved unchanged.
- `ds003768` run-2 (`SSP2+ICA` only): **Tier A** at `B270`/`B180` (`K=22`: `train=10, eval=12`, 10 LOO univ, `N3/N6/N9`), **Tier B** at `B360` (`K=17`: `train=9, eval=8`, 1 univ, `N3/N6/N9`).
- `ds002725` ClassicalMusic: **Tier C** at `B360`/`B270`/`B180` (`K=11`: `train=6` incl Pilot A, `eval=5`, nested `N3⊂N6`, `N9` infeasible, `p_min=0.0625`, shared-stimulus controls required).
- Resources: payload `11.99 GB` / 25 GB; private `18.66 GB` / 50 GB; CPU ~4.78 alloc core-h / 150; max 8 workers; RAM 44 GB / 48; GPU 0. Zero predictive modeling or outcome access. **Explicit STOP after ICME-R11G.**

## Current Research Objective (R0 consolidated, 2026-12-18)

**More Subjects or More Samples? Representation-Dependent Supervision
Allocation for EEG-to-fMRI Prediction** — at fixed total paired-supervision
budget, how does distributing supervision across more participants vs more
observations per participant change relative predictive utility of
conventional EEG features and pretrained EEG foundation-model representations?
Primary evidence: verified P1, P2, P3 and P4-B0 same-cohort discovery results
(common-reference NMSE and representation-by-allocation interaction). See
`PROJECT_SCOPE.md` and `docs/EVIDENCE_REGISTRY.md`.

## Current Stage & Status (P6-D-A complete — decision P6DA_FULL_COMPLETE_INDEPENDENTLY_VERIFIED; STOP after P6-D; P7 unauthorized, 2026-12-21)

- **P6-D-A COMPLETE — `P6DA_FULL_COMPLETE_INDEPENDENTLY_VERIFIED`; STOP after P6-D; P7 NOT AUTHORIZED.** Explicit Option A amendments A1–A3 under revised caps (CPU ≤24 core-h, A6000 GPU ≤3 GPU-h max one concurrent/all jobs ≤30 min, peak new private storage ≤20,000,000,000 B; all prior profiling/failed/verification attempts counted). Starting commit `501adece87235b2cb7142eccfbb0ffb8ee192c66`; frozen config `ffae2191…`; pre-access freeze `c6773f6c…` created before real data; synthetic PASS 27/0; real-data CPU/GPU smoke qualification PASS 18/0 retaining the original historical-cache UBM tolerance (root cause: official Processor positions and official-domain float64 filtered bases; exact 0.0 manual/fresh-official/cached parity). Task-1 diagnostics v3 + independent replay PASS (`TASK1_INDEPENDENT_REPLAY_PASS`, 307,477 checks/0 failures): 16 representations, corrected interior excludes all four boundaries, arm-specific denominators reconciled (primary 432/arm × A/H/C =1,296; random 192/arm × A/C =384), complete geometry/standardization/cross-subspace/decomposition/ESS diagnostics; metric-orientation audit finds oriented R² agreement 30/30 primary and 40/40 random, oriented Pearson 29/30 primary (single genuine oriented disagreement `M1|C|B720`) and 40/40 random, correcting a false F2 metric-disagreement reading. Task-2 production 4,320 scan-specific `transductive_full501` non-deployable Ridge models + 192 allocation-specific non-primary/non-deployable UBM alternative-scaler outer models using official per-channel RobustScaler on exact deduplicated per-source-scan allocated-training sample unions with official preprocessing/positions/clip/two halves/checkpoint/bf16 preserved = 4,512 outer models / 28 condition groups; decomposition closure max abs `1.33e-15`. Independent complete-matrix replay PASS (`INDEPENDENT_REPLAY_PASS`): all 4,512 records independently re-fit/scored/analyzed, UBM scaler provenance exact 0.0, scoring metric/diagnostic parity exact 0.0, analysis max abs `3.33e-16`, Task-1 307,477 checks. Descriptive-only findings: transductive NMSE change heterogeneous (1/24 negative; mean `+0.00792`; C1 reference shifts, `|ΔG_ref_C1|` up to `0.01036`), no uniform improvement/causal claim; UBM alternative NMSE small positive (mean `+0.000732` across 4 groups), M1 interaction delta mixed by budget (`+0.000564` B1440, `-0.000563` B720), official full-record preprocessing unchanged; weak Pearson ROI average `9.18/64`, constant-prediction ROI count `0`; F1 pretraining-specific benefit not established and no M1/M2 pretraining claim; all negative/contradictory/random-seed findings reported without rescue; external replication proposal NOT AUTHORIZED/NOT EXECUTED. Final closeout PASS (`P6DA_FINAL_EXECUTION_RECEIPT.json`: 47 checks/0 failures, fresh contract tests 5/5, 17 deliverables verified, public-safety scan 58 files clean); final resources CPU `5.475769`/24 core-h, A6000 GPU `1.484734`/3 GPU-h (max one concurrent; max job `1,286.1 s` ≤30 min), private storage `8,026,677,721`/20,000,000,000 B; 45 ledger events including 9 failed attempts; versioned repairs 001–009 preserved freeze-bound originals (`P6DA_REPAIR_RECORD.md`); zero downloads/new checkpoints/neural training/shared-env edits/ACM MM changes. Preserve P6-B1/P6-C/historical artifacts byte-identically, development CLOSED, former locked-test EXPOSED/unavailable, ACM MM isolation, F3/F4 blockers, UBM/Brain-OF limitations, P7-A1a `TECHNICAL_NO_GO`; **STOP after P6-D; P7 NOT AUTHORIZED.**

## Prior Stage & Status (P6-D Task 0 feasibility blocked before real-data execution — decision P6D_BLOCKED_FEASIBILITY_BEFORE_REAL_DATA_EXECUTION; STOP; P7 unauthorized, 2026-12-20)

- **P6-D TASK 0 FEASIBILITY BLOCKED — `P6D_BLOCKED_FEASIBILITY_BEFORE_REAL_DATA_EXECUTION`.** Explicit researcher prompt accepted `P6C_FULL_COMPLETE_INDEPENDENTLY_VERIFIED`, rejected the latest analysis/documentation-only P6-C P6-D proposal as insufficient, and restored original amended P6-B0/P6-B0-A mechanistic P6-D scope: Task 1 geometry/readout diagnostics; Task 2 exactly 1,152 transductive_full501 non-deployable fixed-α outer refits + 192 UBM_fullrecord_vs_training_scaler outer refits = 1,344 outer fits (calib64_disjoint removed/no 52-frame substitute); Task 3 descriptive synthesis; separate caps CPU≤12 core-h, A6000 GPU≤1 GPU-h max1 concurrent, new private storage≤10 GB, zero downloads/checkpoints/neural training/shared-env/ACM MM edits. Task 0 recovered scope and froze recovered-scope requirements in `pilot/transfer/p6/p6d/P6D_FROZEN_CONFIG.json`; audited official UBM Processor/EegExtractor normalization path (notch[50,60]→FIR0.1–75→200 Hz→full-record sklearn RobustScaler→window/clamp±20→float32; synthetic official baseline vs manual parity max abs 4.77e-7/rel 1.46e-7). Mandatory feasibility verification before real-data access found literal recovered protocol infeasible within caps and with unresolved contracts: literal per-allocation UBM alternative scaler requires 568,080 support frames =1,136,160 8-s half-window encodes across 192 allocations; synthetic official A6000 benchmark throughput 135.8–143.1 frames/s (batch8 frozen contract 136.2 frames/s) implies forward-only 66.2–69.5 min (1.10–1.16 GPU-h) before model load (~28–30 s/job), preprocessing, per-allocation scaler estimation, window construction/IO, exceeding 1 GPU-h cap; two synthetic profile jobs already used 103 s=0.0286 GPU-h; literal per-allocation features for independent replay require 3,490,283,520 B vs frozen 46,172,160 B single-cache line; transductive_full501 multi-scan aggregation unresolved (outer folds hold 4/4/4/3 scans; per-scan scaler implies 4,320 refits vs frozen 1,152; one model per allocation requires unspecified aggregation); exact UBM allocated-segment sample definition unresolved. No silent methodology change; no P6-D preaccess freeze, real-data extraction/target decode/fitting/scoring/intervention execution or scientific result. Synthetic-only usage CPU 0.048611/12 core-h, A6000 GPU 0.028611/1 GPU-h, private storage ~10 KB/10 GB, within caps. Public-safe Task-0 artifacts under `pilot/transfer/p6/p6d/`: `P6D_FROZEN_CONFIG.json`, `P6D_SOURCE_IMPLEMENTATION_AUDIT.md`, `P6D_FEASIBILITY_BLOCKER_REPORT.md`, `P6D_FEASIBILITY_RECEIPT.json`, `P6D_FULL_RESOURCE_LEDGER.md`, `P6D_EXTERNAL_REPLICATION_PROPOSAL.md` (not issued), `P6D_TASK0_STATUS_RECEIPT.json`. Required explicit researcher decision: clarify/authorize versioned methodology reduction (transductive pooling, UBM segment definition, reduced/deferred UBM scope) and/or increased GPU/storage caps; then fresh preaccess freeze/synthetic/smoke/replay gates. Preserve P6-B1/P6-C/historical artifacts byte-identically, development CLOSED, former locked-test EXPOSED/unavailable, ACM MM isolation, F3/F4 blockers, UBM/Brain-OF limitations, P7-A1a `TECHNICAL_NO_GO`; **STOP; P7 NOT AUTHORIZED.**

## Prior Stage & Status (P6-C complete — Tasks 0–4; decision P6C_FULL_COMPLETE_INDEPENDENTLY_VERIFIED; STOP after P6-C, 2026-12-20)

- **P6-C BOUNDED ARCHITECTURE-MATCHED PRETRAINING CONTROLS COMPLETE —
  DECISION `P6C_FULL_COMPLETE_INDEPENDENTLY_VERIFIED`; STOP AFTER P6-C;
  P6-D/P7 NOT AUTHORIZED.** Explicit researcher P6-C authorization recorded in
  `CURRENT_STAGE.md` before real access; cumulative caps CPU ≤12 core-h, A6000
  GPU ≤4 GPU-h (max one concurrent, ≤30 min/job), peak new P6-C private storage
  ≤10,000,000,000 B, zero downloads/new checkpoints/neural training/shared-env
  edits/ACM MM changes; all failed/cancelled attempts counted. Fresh config
  `8b756135…` and pre-access freeze `3e5f8d7d…` bound code/source/seeds/
  initialization/role/resource/tolerance contracts before real data. Task-1:
  F1 CBraMod and F2 LaBraM Base × seeds `[11,23,47,89,137]` fully random
  downstream encoders constructed from official pinned sources with zero
  checkpoint/tokenizer loads; synthetic qualification PASS 90/0; independent
  verification PASS 328/0 (post-repair refresh). Extraction: 10 encoders ×15
  training-role scans =150 target-free 19ch ordered 800-d caches
  (241,160,700 B; repeats 0; model states unchanged; cache verification PASS
  1,787 checks/0 failures with fresh target-free raw geometry for all 15
  scans). Representative readout pilot PASS 40/40 exact alphas across 4
  allocations ×10 encoders ×Arms A/C (80 outer configs / 120 inner fold
  partitions / 1,640 solves-or-equivalent; sklearn/prediction/metric parity
  PASS). Exact frozen matrix: **3,840 outer fits / 5,760 inner partitions /
  78,720 Ridge solves-or-equivalent** (40 shards; 96 records/shard; artifacts
  1,647,329,280 B; predictions 1,846,886,400 B). Reused P6-B1 F1_ordered/
  F2_ordered pretrained artifacts read-only after full identity/denominator
  checks and 768 subset prediction re-scores (16 reused condition groups; no
  pretrained refit); scoring produced 96 condition groups (80 random +16
  reused), all 13 metrics, decomposition closure, alpha/df and constant/weak
  diagnostics, participant/fold/draw consistency. Independent complete-matrix
  replay PASS `INDEPENDENT_REPLAY_PASS`: 3,840 records re-fit with own
  loaders/fitter/scorer/analysis; exact 0 record/array/analysis parity maxima;
  Arm C target rel `6.17e-16`; 1,920/1,920 Arm A selected alphas exact;
  reused P6-B1 metrics/diagnostics parity 0; 40/40 units zero failures. Final
  closeout PASS 61 checks/0 failures / fresh contract tests 5/5; decision
  `P6C_FULL_COMPLETE_INDEPENDENTLY_VERIFIED`. Scientific bounded descriptive
  findings: J mean positive in 1/8 architecture×budget×arm cells and negative
  in 7/8; all |J mean| <0.01; participant values mixed-sign 8/8; per-seed
  J_seed not uniformly same-sign 6/8; absolute NMSE/r/R² and all 13 metrics/
  decomposition/alpha/df/constant-weak diagnostics reported for every seed
  without seed selection or n=60 inflation; no confirmatory/FWER/causal/
  external/pretraining-overclaim (F1/F2 discovery fully-random-downstream
  only; LaBraM VQ-NSP tokenizer not instantiated/loaded; F3/F4 blocked).
  Versioned repairs 001–006 preserved freeze-bound scripts byte-identically
  (`P6C_REPAIR_RECEIPT.json`/`P6C_REPAIR_RECORD_ADDENDUM.md`). Final resources:
  CPU `5.316056`/12 core-h, A6000 GPU `0.180510`/4 GPU-h, private P6-C storage
  `3,755,947,039` B /10 GB; zero downloads/new checkpoints/neural training/
  shared-env edits/ACM MM changes. Public-safe artifacts under
  `pilot/transfer/p6/p6c/` including `P6C_FINAL_EXECUTION_RECEIPT.json`,
  `P6C_SCIENTIFIC_RESULTS.json`, `P6C_SCIENTIFIC_DECISION.md`,
  `P6C_FULL_RESOURCE_LEDGER.md`, `P6C_P6D_SCOPE_PROPOSAL.md`. Preserve
  development CLOSED, former locked-test EXPOSED/unavailable, ACM MM isolated,
  F3/F4 blockers, UBM/Brain-OF limitations, P7-A1a `TECHNICAL_NO_GO`; **STOP
  after P6-C; P6-D/P7 NOT AUTHORIZED.**

## Prior Stage & Status (P6-B1 full scientific execution complete — Tasks 0–4; decision P6B1_FULL_COMPLETE_INDEPENDENTLY_VERIFIED; STOP after P6-B1, 2026-12-20)

- **P6-B1 FULL SCIENTIFIC EXECUTION COMPLETE — TASKS 0–4; DECISION
  `P6B1_FULL_COMPLETE_INDEPENDENTLY_VERIFIED`; STOP AFTER FULL P6-B1; P6-C/
  P6-D/P7 NOT AUTHORIZED.** Started from verified base commit
  `bee91aeaa7e256851127a02051bd0956c0e09bf9`; prior P6-B0/P6-B0-R/P6-B0-A and
  P6-B1 smoke artifacts preserved byte-identically; unchanged 432-allocation/
  100-inner-partition manifest `692ff8d1…` reused; explicit researcher full
  authorization recorded in `CURRENT_STAGE.md` before full real access. Fresh
  full pre-access freeze (`9db8403e…`) bound original config (`dac7aff7…`) and
  code hashes, role guards/predeclaration (15 training-role scans/12
  participants), source/checkpoint/environment identities and cumulative smoke
  baseline. Complete target-free caches for all 15 training-role scans across
  15 frozen variants (60 files / 316,064,280 B) independently verified before
  fitting: `FULL_CACHE_VERIFICATION_PASS`, 1830 checks/0 failures, repeats
  `0`, historical 26ch parity zero failing elements. Representative
  larger-budget/N6/N9 pilot PASS: `FULL_PILOT_VERIFICATION_PASS`, 108/108 exact
  selected alphas, 192 outer configurations, 324 inner fold partitions, 0
  failures. Exact full matrix production across 84 shards: **20,736 outer fit
  configurations / 34,992 inner fit partitions / 475,632 Ridge
  solves-or-equivalent**, 432 condition groups / 207 contrasts / 13 metrics;
  pre-score validation verified all 20,736 record/partition/held-scan/fit-scan/
  prediction/artifact identities/hashes before target loading and outer-held
  scoring; 9,610,099,200 B artifacts and 9,973,186,560 B predictions in private
  namespace. Production scoring all prespecified metrics/decomposition/ROI
  diagnostics/common-reference denominators/sign-flip-Holm diagnostics.
  Independent complete-matrix replay PASS: `INDEPENDENT_REPLAY_PASS`, 19 check
  categories/0 failures, exact `0` maxima for artifacts, predictions, selection
  curves, scikit-parity comparisons, metric arrays, ROI metrics and
  aggregation; Arm C fixed-df target rel max `6.17e-16`; 14,256 non-Arm-C
  selected alphas exact; common-reference denominators hash-matched and fit
  isolation verified. Amended A1 exploratory labels C2/F1/F2/M1/M2 =
  `DISCOVERY_COHORT_SUPPORTED_EXPLORATORY` (I(B1440) -0.0391/-0.0475/-0.0419/
  -0.0419/-0.0605; I(B720) -0.0245/-0.0321/-0.0291/-0.0166/-0.0309; B1440
  negative participants 10/12,12/12,11/12,10/12,12/12; all four B1440 fold
  means negative) with explicit limitations: M1 Arm C fixed effective df does
  not meet criteria (I(B1440) -0.00562, 7/12 negative, fold mean +0.0119);
  M1/M2 substantial upper-alpha-boundary saturation (Arm A boundary hits
  M1 574/104/162, M2 239/72/612 of 1,296; Arm H M1 277/432, M2 308/432 at
  1e3); global/native Arm A pooling attenuates interactions toward zero; M2
  absolute NMSE exceeds 1 in every primary Arm A condition; historical 26ch
  bridge Arm A preserves F1/F2/C2 negative directions; Arm H nearly identical
  and PCA64/128 preserve patterns. All 10 primary contrasts and all
  supporting/control/negative results reported without rescue in
  `pilot/transfer/p6/p6b1/P6B1_SCIENTIFIC_RESULTS.json` and
  `P6B1_SCIENTIFIC_DECISION.md`; sign-flip/Holm assumption-conditional
  exploratory only, not gates; no confirmatory/FWER/causal/external/
  pretraining-specific overclaim. Versioned repairs: original freeze-bound
  `p6b1_full_score.py` and `p6b1_full_replay.py` preserved; failed scoring
  attempt 1 (58 s / 0.016111 core-h counted, no outputs) fixed in
  `p6b1_full_score_v2.py`; replay preflight hash-key defect fixed in
  `p6b1_full_replay_v2.py` before submission with no job/resource consumed;
  regression 11/0 plus fresh tests 13/13 and synthetic 190/0 PASS;
  `P6B1_FULL_REPAIR_RECEIPT.json`. Cumulative resources including prior smoke,
  failed attempt and verification/closeout: CPU `16.183989`/24 core-h, A6000
  GPU `0.285485`/6 h (max one concurrent, all GPU jobs ≤30 min), private full
  storage `20,014,859,469` B plus smoke `125,149,372` B (≈20.14 GB ≤40 GB),
  zero downloads/new checkpoints/neural training/shared-env edits/ACM MM
  changes. Final public-safe receipt `P6B1_FULL_EXECUTION_RECEIPT.json` (166
  checks/0 failures); proposed P6-C scope documented only (NOT executed/NOT
  authorized). Preserve development CLOSED, former locked-test EXPOSED/
  unavailable, ACM MM isolation, F3/F4 blockers, P7-A1a TECHNICAL_NO_GO and
  all historical artifacts. **STOP after full P6-B1; P6-C/P6-D/P7 NOT
  AUTHORIZED.**

## Historical Stage Record (P6-B1 Tasks 0–2 complete — production implementation and real-data smoke gate; decision SMOKE_GATE_PASS; independent verification PASS; STOP after Task 2, 2026-12-20; superseded by full P6-B1 completion above)

- **P6-B1 TASKS 0–2 COMPLETE — PRODUCTION IMPLEMENTATION AND REAL-DATA SMOKE
  GATE; DECISION `SMOKE_GATE_PASS`; FRESH INDEPENDENT SMOKE VERIFICATION PASS
  (`662 checks / 0 failures`); IMPLEMENTATION VERIFICATION PASS (56/0; 13/13
  tests); STOP AFTER TASK 2; FULL SCIENTIFIC P6-B1 RUN AND P6-C/P6-D/P7 NOT
  AUTHORIZED.** Started from verified base commit
  `2e20af3bb4ab69158841a812d0dc7db28e311770`; local HEAD/remote/PR #3 matched;
  P6-B0/P6-B0-R/P6-B0-A artifacts preserved byte-identically; unchanged
  432-allocation/100-inner-partition manifest `692ff8d1…` reused. Public-safe
  production stack/config/tests/pre-access freeze/implementation verification
  report+receipt/production smoke results/smoke gate report+receipt/resource
  ledger/next-stage proposal under `pilot/transfer/p6/p6b1/`. Pre-access freeze
  bound P6-B0-A config `94118b57…`/ledger `58280533…`/manifest, source-
  checkpoint-environment identities, private training-role predeclaration and
  smoke allocation `u1-d00-B360-N3` before real access; predeclared three
  training-role extraction scan aliases and 11 outer-fit training-role target
  scans; extraction target-free; targets only for readout smoke QA/inference,
  checksum before decode, ROI/frame aligned, no persistence, no outer-held/dev/
  exposed-test access. Extraction smoke verified official loader identities
  (CBraMod/LaBraM/UBM/Brain-OF), precision/synthetic checks, repeats observed
  `0.0`, historical 26ch parity independently within tolerances (max abs C1
  `9.54e-07`, C2 cov `0.0`, F1 `0.0`, F2 `2.38e-06`). Readout smoke 15 feature
  sets ×13 α verified SVD-reuse vs sklearn parity (worst pred abs `4.76e-08`,
  coef `3.47e-18`, intercept/selection curve/scaler `0.0`, achieved df
  `2.84e-14`, Arm C target rel `3.70e-16`, α norm rel `8.57e-16`), Arm H reuse,
  Arm C fixed-df, PCA64/128 on frozen six primary families (explained ratio
  `1.67e-16`, pred `1.41e-09`), common-reference isolation/inverse scaling
  (error `2.22e-16`, fit change `0.0`), role/guard fail-closed mutations and
  matrix accounting 20,736/34,992/475,632 (full matrix NOT executed).
  Independent actual-data verification confirmed 15/15 Arm A/H selection matches,
  6/6 each PCA rank matches, curve max diff `0.0`, Arm C outer parity, outer
  parity 15/15, fresh tests PASS. Recorded smoke events ≈0.2207 CPU-h / ≈0.0966
  GPU-h (+conservative uncounted/interactive <0.40 CPU-h), private storage
  ≈125 MB; conservative full-run projection ≈10.01 CPU-h ≤24, ≈1.36 GPU-h ≤6,
  ≈25.26 GB ≤40 GB; full run NOT AUTHORIZED pending separate researcher
  authorization and fresh full-run pre-access freeze. Failed/superseded
  attempts preserved privately and counted. Preserve development CLOSED, former
  locked-test EXPOSED/unavailable, ACM MM isolation, F3/F4 blockers, P7-A1a
  `TECHNICAL_NO_GO` and all historical artifacts. **STOP after Task 2; do not
  scale to full scientific execution until separately authorized.**

## Current Stage & Status (P6-B0-A complete — approved versioned amendment A1–A4; READY_FOR_P6_B1_AUTHORIZATION amendment readiness only; independent verification PASS; STOP after P6-B0-A, 2026-12-20)

- **P6-B0-A COMPLETE — APPROVED VERSIONED PROTOCOL AMENDMENT A1–A4; FINAL
  DECISION `READY_FOR_P6_B1_AUTHORIZATION` (AMENDMENT READINESS ONLY);
  INDEPENDENT VERIFICATION PASS (`298 checks / 0 failures`); SYNTHETIC TESTS
  22/22 PASS; STOP AFTER P6-B0-A.** Starting from verified base commit
  `a0300e5e0d12ad8361e6fadbc20fecd522948782`; tested local HEAD, remote branch
  and PR #3 matched. Versioned amended config (`p6b0a-frozen-config-v1`,
  SHA-256 `94118b5733d1aa03c431898f80f2f19630c9e77dbc62718316bf26e98a95cb75`),
  SAP, research plan, mechanistic plan, reconciled resource ledger JSON/MD
  (SHA-256 `582805335c0c55e5f56f682aa9569a84604bff7bb3a3384795420cf0b04484f0`),
  P6-B1 execution proposal, amendment record, reference/tests/verifier and
  verification report/receipt under `pilot/transfer/p6/p6b0-amendment/`.
  P6-B0 and P6-B0-R preserved byte-identically; unchanged P6-B0 allocation
  manifest (432 allocations/100 inner partitions, SHA-256
  `692ff8d12b58274d1e4c2ac905ab1c0bd8f951e79edae36676e0f6f7ae44215b`) reused
  byte-identically with no copied manifest; preserved primary-methodology
  config sections match P6-B0 exactly. Binding amendments applied: **A1**
  formal significance/FWER gates removed; `DISCOVERY_COHORT_SUPPORTED_EXPLORATORY`
  per representation iff `I_r(1440)≤−0.01` inclusive, `I_r(720)<0` strict,
  ≥9/12 strictly negative B1440 participant interactions, all4 B1440 outer-fold
  means strictly negative, and no technical invalidation; all10 primary
  contrasts/controls retained; exact2^12 sign-flip/Holm diagnostics retained
  only as explicitly labeled assumption-conditional exploratory diagnostics
  (not gates); no confirmatory/FWER/post-hoc rescue. **A2** removed infeasible
  64-frame off-support calibration intervention entirely with no52 substitute;
  retained non-deployable transductive_full501 and qualified UBM normalization
  sensitivity; P6-D recalculated to1,152 transductive+192 UBM=1,344 outer fits,
  refined raw `1,371,128,832 B`, removed calibration bytes`1,105,446,912 B`.
  **A3** bound bridge-inclusive **20,736 outer fits/34,992 inner partitions/
  475,632 Ridge solves or equivalent**; independently reconciled storage:
  refined bridge-inclusive raw `20,109,934,944 B` vs P6-B0 stated
  `20,054,369,376 B`, net `+55,565,568 B` = bridge fit correction
  `+308,219,904 B` − base fit refinement `−252,654,336 B` (documented
  `6,912 B` rounded-average anchor), P6-C label discrepancy`37,847,040 B`/
  refined raw`3,840,895,680 B`; headroom under proposed40GB cap
  `19,890,065,056 B`; froze mandatory extraction/readout smoke gate and exact
  numeric tolerances (SVD reuse+sklearn parity, PCA train-only, common-reference
  counterfactual invariance, exact manifest/guard checks) not executed;
  proposed P6-B1 caps CPU≤24/GPU≤6 h/storage≤40,000,000,000 B/max1 concurrent
  GPU remain `PROPOSED_NOT_AUTHORIZED`. **A4** clarified bundled
  representation-family pipelines; future pretraining-specific comparisons
  restricted to F1 CBraMod/F2 LaBraM architecture-matched P6-C only subject to
  technical qualification; preserved UBM overlap/Track B/Brain-OF dataset-count
  discrepancy/CC BY-NC/preprocessing/external limits/F3/F4 blockers/P7-A1a
  `TECHNICAL_NO_GO`. Zero real feature extraction, target decoding, scientific
  fitting/scoring, GPU, new payload, checkpoint downloads or shared-environment
  edits; private review root~33.5 KB (<0.1 MB of500 MB cap), conservative CPU
  <0.25 of4.0 core-h, GPU0; failed attempts preserved privately. P6-B1/C/D/P7
  NOT AUTHORIZED; P6-B1 requires separate explicit authorization/approved caps/
  production implementation/fresh readiness receipts/mandatory smoke PASS.
  Preserve development CLOSED, former locked-test EXPOSED/unavailable, ACM MM
  isolation, P4-S0/NATVIEW/ds006040/F3/F4/P7 blockers. **STOP after P6-B0-A.**

## Current Stage & Status (P6-B0-R complete — targeted audit; AMENDMENT_REQUIRED; independent verification PASS; STOP after P6-B0-R, 2026-12-20)

- **P6-B0-R COMPLETE — TARGETED STATISTICAL, TEMPORAL-SUPPORT AND
  EXECUTION-READINESS AUDIT; DECISION `AMENDMENT_REQUIRED`; INDEPENDENT
  VERIFICATION PASS (`102 checks / 0 failures`); STOP AFTER P6-B0-R.**
  P6-B0 preserved byte-identically; public-safe deliverables under
  `pilot/transfer/p6/p6b0-review/` include statistical validity audit,
  calibration-support audit, implementation/resource audit, scientific claim
  audit, source references, proposed protocol amendments A1–A4 (NOT APPLIED;
  researcher approval required), synthetic audit core/results/tests, independent
  verifier/receipt and next-stage proposal. Verified defects/evidence: exact
  2^12 sign-flip+Holm FWER claim not valid under shared-fold/overlapping-
  universe dependence (rho0.8 single0.173/Holm0.482; rho0.95 0.199/0.601);
  `calib64_disjoint` has13/64 raw-window-overlap frames (34..39,542..548) and
  full-record/UBM RobustScaler dependence, max raw-window-disjoint52
  (8..33,549..574); bridge-inclusive matrix20,736/34,992/475,632 verified,
  bridge fit artifact underestimate308,219,904 B, refined raw storage
  20,109,934,944 B; SVD-reuse/sklearn parity0.0, fixed-df max rel error
  3.70e-16, PCA parity8.67e-19, profile fit CPU≈2.56h; no substantive
  amendments applied; primary P6-B1 design unaffected, P6-D calibration64
  amendment required. P6-B1/C/D/P7 NOT AUTHORIZED; researcher must
  approve/revise/reject A1–A4 through versioned P6-B0-A amendment then fresh
  P6-B1 smoke/caps/readiness. Private review root~16.5KB, conservative
  CPU<0.25 of4.0 core-h, GPU0/payload0/checkpoints0; failed attempts preserved.

## Current Stage & Status (P6-B0 complete — scientific protocol freeze/readiness; READY_FOR_P6_B1 planning only; independent verification PASS; STOP after P6-B0, 2026-12-20)

- **P6-B0 COMPLETE — SCIENTIFIC PROTOCOL FREEZE AND EXECUTION READINESS;
  DECISION `READY_FOR_P6_B1` (PLANNING READINESS ONLY); INDEPENDENT
  VERIFICATION PASS (`130 checks / 0 failures`); STOP AFTER P6-B0.** Public-safe
  deliverables under `pilot/transfer/p6/p6b0/` include literature/novelty audit,
  research plan, SAP, frozen config, representation contracts, anonymized
  432-allocation manifest, mechanistic plan, recalculated resource plan,
  resource-report erratum, verification report/receipt, next-stage proposal,
  protocol/reference utilities, synthetic test suite and independent verifier.
  Frozen config SHA-256
  `3ef118584accb3e46152afc2d6a12351edb150bb0a41ce3a47529c476f3bab92`;
  allocation manifest SHA-256
  `692ff8d12b58274d1e4c2ac905ab1c0bd8f951e79edae36676e0f6f7ae44215b`.
  Design freezes only the existing 12-participant/15-training-scan NeuroBOLT
  discovery cohort, all six P6-A1-qualified families (C1,C2,F1,F2,M1,M2),
  19ch primary comparison + separate 26ch bridge C1/C2/F1/F2, B1440/B720
  primary + B360 supporting, N3/N9 primary + N6 supporting, balanced
  BIBD/complement/full-support allocations with matched contiguous windows and
  identical manifests across representations, participant-disjoint 3-fold
  nested validation, extended/historical α grids, Arm C fixed-df and
  training-only PCA controls, common-reference participant/ROI-macro NMSE,
  preserved P5 G/I sign convention, Holm10+exact2^12 sign-flip primary family,
  F1/F2 five-seed random-control plan and mechanistic/normalization/UBM
  RobustScaler plan. EEGPT/REVE blocked; development CLOSED, former locked-test
  EXPOSED; no independent/causal claims. 29/29 synthetic tests and independent
  verifier 130/130 PASS; exact budgets/allocation/balance/nesting/inner/
  estimand/aggregation/uncertainty/multiplicity/Ridge-df/PCA/failure/historical
  preservation checks pass. P6-B0 private root 18,873 B apparent, conservative
  CPU <0.25 of 4.0 core-h, GPU0/payload0/checkpoints0/shared-env0. P6-B1/C/D
  NOT AUTHORIZED; recalculated proposed caps and erratum recorded; stop after
  P6-B0.

## Current Stage & Status (P7-A1a complete — bounded ds003768 technical pilot; TECHNICAL_NO_GO; independent verification PASS; STOP after P7-A1a, 2026-12-20)

- **P7-A1a COMPLETE — BOUNDED THREE-PARTICIPANT ds003768 TECHNICAL PILOT;
  FINAL DECISION `TECHNICAL_NO_GO`; INDEPENDENT VERIFICATION PASS; STOP AFTER
  P7-A1a.** Public-safe deliverables under `pilot/transfer/p7/p7a1a/` include
  frozen protocol/config/source audit, amendment V1/V2 records, acquisition/
  EEG/synchronization/support/fMRI/resource/decision/independent-verification
  reports, source manifest, public summary, synthetic summary, verification
  receipt, next-stage proposal, acquisition/processing/synthetic/verifier
  scripts. Hard immutable failures: cardiac/BCG evoked-template RMS ratio
  0.5086/0.5801/0.6478 all >0.30; pilot_B required-19 flatline channel;
  contiguous valid support longest 115/0/238 frames (<240 all runs) and total
  valid 228/0/256. Acquisition PASS 31/31 objects / 836,738,141 B; sync gate
  PASS all 3 (286 R128 = 286 BOLD volumes, TR 2.1 s, max residual 2.4 ms);
  gradient AAS PASS (1.28e-4/1.41e-4/6.72e-4); synthetic 7/7 PASS under
  documented V2 with frozen v1 BCG retention failure preserved. Full real
  fMRIPrep preprocessing not executed within caps (PARTIAL); NIfTI geometry/
  fieldmap and synthetic spatial/DiFuMo-64 checks complete. Post-payload V1/V2
  amendments documented without fresh researcher authorization; NO_GO robust
  under v1 and V2. Resources respected: payload 836,738,141 B; source/deps
  ~460.4 MB apparent; storage ~1.34 GB apparent / 2.3 GiB block; CPU
  conservative 1.20 core-h ≤24 including failed attempts; GPU 0; checkpoints
  0; no scientific fitting/model extraction/real DiMo target/outcome access.
  All failed attempts/receipts preserved privately; P1–P7-A0 artifacts
  preserved byte-identically. P7-A1b proposal NOT AUTHORIZED; no later stage
  authorized. **STOP after P7-A1a; do not begin P7-A1b/P7-B/P6-A1b/P6-B0/
  P6-B1/P6-C/P6-D automatically.**

## Current Stage & Status (P7-A0 complete — metadata-only external qualification; independent verification PASS; STOP after P7-A0; locked-test partition EXPOSED, 2026-12-20)

- **P7-A0 COMPLETE — METADATA-ONLY EXTERNAL EEG-fMRI DATASET QUALIFICATION AND
  REPLICATION FEASIBILITY; INDEPENDENT VERIFICATION PASS; STOP AFTER P7-A0.**
  Started from verified base commit
  `cfde4fbd4d779242319b8f79c6d383609a11f2ce` on `codex/t0-transfer` (draft PR
  #3). Public-safe deliverables/verifier/receipt under
  `pilot/transfer/p7/p7a0/`: source manifest, literature/discovery, dataset
  qualification matrix, metadata audit, exposure/overlap audit, allocation
  feasibility, preprocessing/model compatibility, proposed external
  replication protocol, minimal acquisition plan, resource plan, scientific
  decision, verification report, verification receipt, next-stage proposal
  and `p7a0_verify.py`. P7-A0 executed zero participant-level
  neural/imaging/event payload acquisition, zero checkpoint download, zero
  GPU/Slurm job, zero scientific fitting/scoring/extraction, zero BOLD target
  decode, zero shared-environment change and zero ACM MM modification.
  Required statuses: ds003768 `METADATA_QUALIFIED_FOR_PAYLOAD_GATE` (reduced-
  budget B720/B360 + N6/N9 sensitivity payload gate only; exact B1440/N3
  arithmetically infeasible: 286 R128 rest triggers < 480 frames); ds007216
  `CONDITIONAL_METADATA_QUALIFICATION` (fragmented/quasi-rest ES extension
  only); Gallego-Rudolf/Mendeley `INSUFFICIENT_METADATA`; NIMH ME-REST, 7T
  Zenodo, NATVIEW, ds002739, ds002725, ds002158
  `INFEASIBLE_UNDER_PROPOSED_PROTOCOL`; ds006040
  `RESTRICTED_BY_EXPOSURE_OR_AUTHORIZATION`. Preserve P4-S0 NO-GO, NATVIEW
  `INFEASIBLE_UNDER_FROZEN_ELIGIBILITY`, NeuroBOLT development CLOSED/former
  locked-test EXPOSED, ACM MM isolation, F3/F4 blocked statuses and all
  historical P1–P6 artifacts. Fresh read-only ACCRE snapshot: home
  52.7/186.3 GiB soft / 232.8 GiB hard (298,589 files; 3M/3.5M), group
  `/data/neurogroup` 24.2/25.5 TiB quota / 25.9 TiB limit last reported
  2026-12-19 19:43:06, global df 4.0/5.8 PiB (69%), no active jobs, zero
  payload/GPU/checkpoints, conservative interactive CPU accounting 1.0 core-h
  (≤4 cap), private metadata scratch 218M (≤500 MB cap). Proposed P7-A1
  ds003768 payload/timing gate (minimal rest allowlist 436 objects /
  18,292,039,434 B; transfer cap ≤20 GB decimal proposed only) is NOT
  AUTHORIZED. **STOP after P7-A0; do not begin P7-A1, P7-B, P6-A1b, P6-B0,
  P6-B1, P6-C or P6-D automatically.**

## Prior Stage & Status (P6-A1 complete — technical runtime qualification only; independent verification PASS; STOP after P6-A1; locked-test partition EXPOSED, 2026-12-20)

- **P1–P3 COMPLETE; P4-B0 COMPLETE; P4-B1 BLOCKED; P4-R COMPLETE
  (NATVIEW infeasible under tested gates); P4-S0 COMPLETE — accepted `NO-GO`
  under current authorization; P5-A COMPLETE/ACCEPTED IN PRINCIPLE; P5-B0
  COMPLETE/PROVISIONALLY ACCEPTED (training artifacts/receipts preserved);
  P5-B0-R COMPLETE — bounded evaluation implementation fidelity audit/repair
  and adversarial synthetic verification; P5-B0-Q COMPLETE — bounded real
  training-only production fidelity qualification PASS; **P5-B1 COMPLETE —
  bounded one-shot locked-test internal confirmation executed exactly once and
  independently verified, frozen classification
  `INTERNAL_HELD_OUT_DIRECTIONAL_CONFIRMATION_BOUNDED`, locked-test partition
  EXPOSED, STOP after P5-B1.** No further locked-test/development payload
  access, P5-B1 rerun/additional locked-test analysis, external validation,
  rescue, new checkpoints/refits or manuscript-driven model change is authorized
  now; the five locked-test participants/eight scans are EXPOSED, not
  untouched/pristine or independent external data.**
- **P6-A1 COMPLETE — official foundation model implementation, temporal
  harmonization and runtime qualification; technical only; independent
  verification PASS (`797 checks / 0 failures`); STOP after P6-A1.** Frozen
  config v4 SHA-256
  `983b5ca0fce678d03a3434d10bcb127eeb890d224efc2e6841be35e5a1cc403b`
  and protocol v4 SHA-256
  `cb92ebf6aa3573ea35dbcbf01f14b9f7c05187f795313ce79dd4ab57da460bcd`;
  public-safe deliverables under `pilot/transfer/p6/p6a1/` include all 17
  required reports/JSONs, adapters, fixtures/tests, independent verifier and
  receipts. Runtime-qualified and independently accepted: C1, C2, F1 CBraMod,
  F2 LaBraM, M1 UBM (Track A) and M2 Brain-OF (native 256-d only). Blocked:
  F3 EEGPT `CONDITIONAL_TECHNICAL_GATE_FAILED` (unresolved official Figshare
  checkpoint provenance/license); F4 REVE `CONDITIONAL_TECHNICAL_GATE_FAILED`
  with `BLOCKED_PENDING_LICENSE_ACCEPTANCE` (exact responsible-use license
  terms recorded; no acceptance/download/env; optional P6-A1b addendum proposed
  only and NOT AUTHORIZED); neither is a negative scientific result. Technical
  amendment history v2/v3/v4 and M2 `router.counts`/`mne==1.13.2` repairs
  documented; targeted independent A6000 UBM precision job `15454683`
  quantitatively reconciled bf16 varlen-attention discrepancy; resources
  satisfied (transfer `730,585,865 B`; measured SLURM CPU `0.301389 core-h` +
  conservative interactive estimate `1.00 h`; measured A6000 GPU `0.150833 h`;
  max concurrent A6000 `1`; current private storage ~`5.03 GB` apparent /
  ~`8.8 GB` du; zero new neural payload; historical peak storage not
  monitored/not claimed). `ds003768` `NO_DOCUMENTED_ACM_MM_EXPOSURE` preserved
  separately from `ds006040`; locked-test EXPOSED, development closed, P4-S0
  NO-GO, NATVIEW infeasible and ACM MM isolation preserved. Zero BOLD target
  decoding, scientific fitting/scoring, neural training, full-cohort
  extraction, five-seed execution, development/exposed-test access, new neural
  payload acquisition, ACM MM modification or automatic progression. P6-A1b/
  P6-B0/P6-B1/P6-C/P6-D/P7 remain **NOT AUTHORIZED**; STOP after P6-A1.

- **P6-A0 COMPLETE — foundation model source qualification and research
  expansion planning; source/metadata/planning only; STOP after P6-A0.**
  Verified starting commit `c225517189b3901b3d6e78391f6ccfcc714c32ad`, branch
  `codex/t0-transfer`, draft PR #3; live remote branch/PR head matched at
  audit start and historical P5/P4/P3/P2/P1 files were preserved unchanged.
  Public-safe deliverables under `pilot/transfer/p6/` (12 `P6A0_*.md reports,
  `P6A0_SOURCE_MANIFEST.json`, `P6A0_MODEL_QUALIFICATION_MATRIX.json`,
  `p6a0_verify.py`, `P6A0_VERIFICATION_RECEIPT.json`). All ten external
  observations independently reconciled; historical Ridge tie-break wording
  correction recorded prospectively with 0 exact ties in accepted 384 outer/
  1,152 inner curves and no numerical consequence. Fresh source-driven
  literature/model audit separates peer-reviewed primary sources from
  preprints with URLs/revisions/license/status; no universal novelty claim.
  Recommended inventory: essential minimum = band power, band power +
  log-covariance, CBraMod, LaBraM Base; conditional expanded = REVE Base,
  EEGPT, Brain-OF Base, Universal Brain Model Base pending P6-A1
  license/checkpoint/environment/coordinate/preprocessing/runtime gates. No
  `CONFIRMED_OVERLAP`; CBraMod/LaBraM/EEGPT/REVE/Brain-OF targets
  `NO_DOCUMENTED_OVERLAP` (not proof of absence), UBM
  `UNKNOWN_INSUFFICIENT_DISCLOSURE`. 19-channel harmonization, conventional
  log-Euclidean covariance specification, fully random control design (seeds
  `[11,23,47,89,137]`), extended Ridge grid/readout proposal (`1e-7…1e5`
  13-point), mechanistic P6-D plan, ACCRE read-only audit/resource estimates
  and P6-A1/P6-B0/P6-B1/P6-C/P6-D/P7 roadmap all recorded under
  `pilot/transfer/p6/`. P6-A0 executed zero dataset payload acquisition,
  checkpoint downloads, GPU/Slurm jobs, scientific fitting/scoring,
  development/exposed-test access, shared-environment changes or ACM MM
  changes; P6-A1 proposed scope/caps remain **not authorized**. Verification
  `p6a0_verify.py` PASS (`checks=609, failures=0`); P4-S0 NO-GO, ACM MM
  isolation and exposed locked-test status preserved. **STOP after P6-A0.**
- **P5-B0-R summary:** bounded evaluation audit/repair completed under
  `pilot/transfer/p5/` with six deliverables
  (`P5B0R_IMPLEMENTATION_AUDIT.md`, `P5B0R_REPAIR_LEDGER.md`,
  `P5B0R_PRODUCTION_SOURCE_MAP.md`, `P5B0R_ISOLATION_VERIFICATION.md`,
  `P5B0R_REGRESSION_REPORT.md`, `P5B0R_READINESS_DECISION.md`),
  `P5B0R_EVALUATION_CONFIG.json` (SHA-256 `055adc75…c7698`),
  `P5B0R_EVALUATION_CODE_HASHES.json`, new `p5b0r_provenance.py`,
  `p5b1_production_loader.py`, updated evaluation modules/tests and new
  `test_p5b0r.py`. All four reviewer findings confirmed and repaired: Stage C
  is EEG-only with dedicated production loader and never reads/decodes/archives
  targets; Stage D resolves accepted `run_04` only via actual verified
  accepted receipt/fit-manifest/independent-report/reference-variance/artifact
  hashes and exact target-free feature schema; guard verifies actual underlying
  provenance, v2 code/config/source/checkpoint/immutable-split allowlist
  membership and private containment; Stage E verifies complete prediction
  freeze before prediction-freeze token/target source checksum/decode/QA and
  implements exclusive private one-shot state blocking repeated scoring across
  output directories with trace-derived order/exposure flags. All P5-A SAP
  secondary metrics/descriptives/rankings/per-universe/draw fields added
  without changing primary endpoint/classification. Verification: 9 compile
  PASS; 23/23 synthetic/adversarial tests PASS (8 preserved P5-B0 training +
  15 new; 59.718 s, measured user+sys CPU 25.15 s); read-only real run_04
  provenance PASS 768/768 artifact hashes/sizes exact with all accepted hashes
  preserved; original P5-B0 eval config unchanged `400edf6f…d08ee3`;
  superseding code/config hashes separately recorded. CPU-only repair <0.15
  additional allocated CPU-core-h (≤2 cap); private tree unchanged
  `829,421,413` B (≤5,000,000,000 B); zero GPU/transfer/new checkpoints/neural
  training; no real locked-test/development source/private manifest opened;
  no scientific outcome scored; no production P5-B1 authorization/allowlist
  created. Remaining production-readiness blockers recorded in
  `P5B0R_READINESS_DECISION.md`: separate v2 P5-B1 auth/readiness/allowlist,
  authorized real release metadata/source paths, real EEGLAB parser/GPU-
  autocast parity proposal if required, explicit production budget-local
  training-role reference read review, one-shot governance. P4-S0 NO-GO
  preserved.
- **P5-B0 summary:** public-safe deliverables under `pilot/transfer/p5/`
  (`P5B0_CONFIG.json`, `P5B0_EVALUATION_CONFIG.json`,
  `P5B0_SOURCE_AUDIT.md`, `P5B0_FROZEN_PROTOCOL.md`, separated Stage A/B/C/D/E
  and shared modules, `p5b0_verify.py`, `test_p5b0.py`,
  `P5B0_TRAINING_EXECUTION_RECEIPT.json`,
  `P5B0_IMPLEMENTATION_VERIFICATION.md`,
  `P5B0_INDEPENDENT_REFIT_REPORT.md`, `P5B0_RESOURCE_LEDGER.md`,
  `P5B0_EVALUATION_FREEZE.md`, `P5B0_SCIENTIFIC_DECISION.md`). 9/9
  synthetic/regression tests, 13/13 compile checks, frozen design 192
  allocations/768 outer configs/1,152 Arm-A inner partitions. Fresh readiness
  receipt `67a88193…03c57d`; Stage A training-only fit `run_04` completed all
  768 outer configs / 1,152 inner partitions on only verified
  12-participant/15-scan caches and archived 768 private artifacts
  (`272,956,416` artifact bytes) with public aggregate execution receipt
  `8ffde696…da0b9b0`; independent Stage B `run_04` PASS 0 failures over 768
  sklearn Ridge outer refits / 1,152 inner partitions / 384 curves within
  predeclared tolerances. Earlier failed Stage B precision attempt `run_03`
  (covariance-eigen inner solver vs low-rank band-power tiny-alpha precision)
  and superseded fit attempts preserved in private root/repair ledger; repair
  to standalone stable SVD inner solver with no protocol/tolerance change.
  CPU-only caps satisfied (conservative ≤1.45 allocated-equivalent core-h;
  retained private storage `829,421,413` B ≤5,000,000,000 B across preserved
  attempts); zero GPU/transfer/new checkpoints/neural training. Future Stage
  C/D/E synthetic-fixture-tested and fail-closed without valid P5-B1
  authorization/readiness/private allowlist; no production P5-B1 authorization
  installed; no locked-test/development payload or private test manifest
  accessed and no scientific test outcome exists. P5-B1 remains not authorized;
  P4-S0 NO-GO preserved.
- **P5-A summary:** read-only role/exposure/contract/strategy audit completed
  under `pilot/transfer/p5/` (`P5A_VALIDATION_STRATEGY.md`,
  `P5A_LOCKED_TEST_EXPOSURE_AUDIT.md`, `P5A_PROPOSED_INTERNAL_PROTOCOL.md`,
  `P5A_STATISTICAL_ANALYSIS_PLAN.md`, `P5A_EXTERNAL_ROLE_FEASIBILITY.md`,
  `P5A_RESOURCE_PLAN.md`, `P5A_VERIFICATION_REPORT.md`,
  `P5A_SCIENTIFIC_DECISION.md`, `p5a_verify.py`). Findings: immutable
  NeuroBOLT roles 12 training/15 scans, 5 exposed development/6 scans, 5
  locked-test/8 scans; no authorized/recorded prior experiment accessed
  locked-test outcomes (documentation-only negative limitation recorded);
  P0/P3 feature/target contracts reproducible with pinned official sources/
  checkpoints and fresh receipts. Proposed P5-B bounded one-shot locked-test
  internal confirmation: B=1440 primary/B=720 supporting, Arm A selected-alpha
  primary/Arm C-fixed rho=.01 control, 4 discovery universes (9 fit each from
  12 participants), 768 outer fits/1,152 Arm-A inner partitions, training-only
  common-reference NMSE; n=5 exact sign-flip min one-sided p=.03125/two-sided
  p=.0625, 126 bootstrap resamples, low power, no external-cohort/adequate-
  power claim. Strategy A recommended as next executable stage with exact
  caps (≤1 GB transfer, ≤5 GiB storage, ≤8 CPU-core-h, ≤0.5 A6000 GPU-h,
  0 new checkpoints/training); Strategy B ds006040 conditional only (16/28
  exposed vs 12 sealed; deterministic/nonrandom selection; no committed
  continuing ACM MM scientific need established but no release/authorization;
  P4-S0 NO-GO preserved); Strategy C discovery-only fallback. No data access,
  acquisition, extraction, roles, fits, outcomes, GPU/Slurm or new checkpoints
  in P5-A.
- **P4-S0 summary (preserved):** OpenNeuro ds006040 v1.0.2 metadata/source
  qualification only, decision `NO-GO`; no dataset payload acquired; Q0/Q1
  proposal only; P4-S0 verifier checks documentation consistency/links/hardcoded
  arithmetic/stop records, not independent manifest truth or technical
  eligibility.
- **P4-S0 summary:** OpenNeuro ds006040 v1.0.2 (commit `70db5b1…`, CC0, 28
  released participants; bounded metadata-only comparison vs ds003768 v1.0.13)
  inspected from official publication/source/provider manifests and read-only
  committed ACM MM docs. Technical eligibility from metadata alone is `UNKNOWN`
  (rest standard-19 montage, rest trigger/volume parity, dummy provenance,
  strict timing/edges, ≥120 contiguous support, BOLD/target geometry
  unverified); exact B1440/N3 is `FAILED` arithmetically. Committed ACM MM docs
  show **16/28 participants previously exposed** (8 development + 8 prospective
  qualification) and **12 sealed/unavailable**, so ≥20 eligible / ≥10 untouched
  evaluation gate fails under current authorization. Conditional minimal
  acquisition Q0 (644 objects, 466,843,377 B) / Q1 (224 objects,
  16,190,249,905 B) and proposed 19-channel protocol with mandatory matched
  NeuroBOLT discovery bridge are proposals only. No dataset payload acquired, no
  GPU/Slurm/features/targets/roles/fits/outcomes/new checkpoints; P4-B1/P4-R
  receipts/verdicts and P4-R reviewer qualifications preserved.
- **No independent external validation result exists.** No locked/development
  NeuroBOLT data access is authorized. ACM MM (`codex/acmmm-mm11`) is a separate
  read-only scope. Stop after P5-B0 and await separate explicit reviewer
  authorization for any future locked-test access or P5-B1; do not begin
  P5-B1, acquisition or any revised experiment automatically.
- **R0 documentation/indexing/instruction cleanup complete:** root
  `PROJECT_SCOPE.md`, `CURRENT_STAGE.md`, updated `README.md`, `AGENTS.md`,
  concise `MEMORY.md`, and `docs/{CROSS_PROJECT_BOUNDARY,RESEARCH_HISTORY,
  EVIDENCE_REGISTRY,SCRIPT_REGISTRY,LEGACY_INDEX,R0_VERIFICATION_REPORT,
  R0_PRESERVED_ARTIFACT_HASHES,R0_PHYSICAL_CLEANUP_PROPOSAL}.md/json`; pre-R0
  snapshots under `docs/history/`. No historical script/config/test/result/
  receipt deleted, relocated or modified.
- **Historical note:** earlier entries below (D0/D1/T1/P1/P2/P3/P4-A/P4-B0/
  P4-B1/P4-R) preserve the chronological recovery record; D1-B queue lines
  below are historical, not current authorized work. Detailed history has also
  been consolidated in `docs/RESEARCH_HISTORY.md`; full pre-R0 `MEMORY.md` is
  preserved at `docs/history/MEMORY_PRE_R0.md`.

## P6-A1 Official Foundation Model Implementation, Temporal Harmonization and Runtime Qualification (2026-12-19/20)

- **Status:** COMPLETE — bounded technical source/implementation/runtime
  qualification only; independent verification PASS (`p6a1_independent_verify.py`
  final `797 checks / 0 failures`); **STOP after P6-A1; P6-A1b/P6-B0/P6-B1/
  P6-C/P6-D/P7 NOT AUTHORIZED.** Base commit
  `aa0d960e126005bbb8da8d03b8b1a413f91666d2` on `codex/t0-transfer` (draft PR
  #3); frozen config v4
  `983b5ca0fce678d03a3434d10bcb127eeb890d224efc2e6841be35e5a1cc403b`
  and protocol v4
  `cb92ebf6aa3573ea35dbcbf01f14b9f7c05187f795313ce79dd4ab57da460bcd`
  preserved; v1–v4 technical amendment history documented in
  `P6A1_EXTERNAL_AUDIT_AMENDMENTS.md` (no v5).
- **Deliverables & contracts:** 17 required reports/JSONs,
  `p6a1_common.py`, `p6a1_data.py`, conventional/pooling/support/model
  adapters, qualification drivers, `test_p6a1.py` (13/13 synthetic/contract
  tests PASS), `p6a1_independent_verify.py`, `P6A1_INDEPENDENT_VERIFICATION_RECEIPT.json`
  and `P6A1_VERIFICATION_RECEIPT.json` under `pilot/transfer/p6/p6a1/`.
  Qualified and independently accepted: C1 (`C1_ORDERED4_19CH` 380-d /
  `C1_GLOBAL_MEAN_19CH` 95-d; historical 26ch parity 520-d); C2
  (`C2_ORDERED4_19CH` 1140-d / `C2_GLOBAL_MEAN_19CH` 285-d; 26ch parity
  1924-d); F1 CBraMod (`CBRA_MOD_ORDERED4_800` 800-d /
  `CBRA_MOD_GLOBAL_200` 200-d; official rev
  `b9e96100…e32a`, checkpoint 19,775,842 B); F2 LaBraM
  (`LABRAM_ORDERED4_800` 800-d / `LABRAM_GLOBAL_200` 200-d; official rev
  `c431221e…0548`, checkpoint 96,612,769 B); M1 UBM (`UBM_ORDERED2_1536`
  1536-d / `UBM_GLOBAL_768` 768-d; official rev `8bb91c7d…bad0ed`, checkpoint
  521,567,528 B + config 56,728 B; Track A official Processor; Track-B smoke
  only; overlap `UNKNOWN_INSUFFICIENT_DISCLOSURE`); M2 Brain-OF native
  (`BRAINOF_NATIVE_256` 256-d only, no explicit temporal bins; official rev
  `4b6f4e11…624c`, checkpoint 204,450,919 B; dataset-count discrepancy
  unresolved). F3 EEGPT `CONDITIONAL_TECHNICAL_GATE_FAILED` (unresolved
  official Figshare checkpoint provenance/license; no checkpoint/env/runtime;
  not a negative scientific result); F4 REVE `CONDITIONAL_TECHNICAL_GATE_FAILED`
  with `BLOCKED_PENDING_LICENSE_ACCEPTANCE` (exact responsible-use license
  terms/source link recorded; no acceptance/download/env; not a negative
  scientific result; optional P6-A1b addendum proposed only and NOT
  AUTHORIZED).
- **Verification/fidelity/amendments:** config/protocol v1–v4 hashes, official
  source revisions/model source hashes, checkpoint SHA-256/bytes, checkpoint
  loading coverage, historical 16-s pre-trigger support/501 rows/alignment,
  C1/C2 independent references exact, temporal pooling independent references
  exact, historical 26ch cache parity zero failing elements, private receipt
  integrity, authorized training-role boundaries, public-safety scan and
  structured statuses all PASS. UBM amendment v4 root cause independently
  confirmed by targeted A6000 job `15454683` (A6000 cc8.6; 24 varlen calls q/k/v
  dtype `torch.bfloat16`; normal GPU b2-vs-b1 max abs `0.0090666`, normal
  GPU-vs-CPU `0.010486`, forced non-varlen fp32 SDPA b2-vs-b1 `4.649e-6`,
  reconciliation to official Ampere bf16 attention path). Brain-OF
  `router.counts` diagnostic buffers verified mutable during forward (16
  buffers) while all named parameters/`probs_correction_bias` bitwise unchanged,
  manual counts perturbation output delta `0.0`, intervening-repeat `0.0`,
  batch/order differences within tolerance; `update_bias` only invoked in
  official training engine loops; `mne==1.13.2` isolated-venv repair and failed
  jobs `15454034`/`15454045` documented. F2 v3 fp16 amendment preserved
  separately.
- **Resources & failed attempts:** all 25 `p6a1*` SLURM jobs recorded including
  failed/cancelled/debug/independent verification attempts in
  `P6A1_RESOURCE_LEDGER.md`; new checkpoint/source transfer `730,585,865 B`
  ≤2.0 GB; measured SLURM CPU `0.301389 core-h` + conservative interactive
  estimate `1.00 h` (cap 12); measured A6000 GPU `0.150833 h` (cap 6); max
  concurrent A6000 `1`; current private storage ~`5.03 GB` apparent / ~`8.8 GB`
  du (cap 30 GB; historical peak storage not monitored/not claimed); conditional
  CPU conservative total `0.838056 core-h` (M1 `0.612222`, M2 `0.225833`; caps
  2.5 each/7.5 total); final verification/closeout `0.266667 core-h` ≤1.5;
  dependency download estimate `125,719,863 B` separate; zero new neural
  payload.
- **Boundaries/proposals:** only 3 authorized training-role scans/EEG
  inputs/timing read; BOLD targets never opened/decoded; development closed;
  locked-test EXPOSED; P4-S0 NO-GO, NATVIEW
  `INFEASIBLE_UNDER_FROZEN_ELIGIBILITY`, ACM MM isolation and all P1–P5/P6-A0
  historical files preserved. `ds003768` `NO_DOCUMENTED_ACM_MM_EXPOSURE`
  preserved separately from `ds006040` restrictions. `P6A1_NEXT_STAGE_PROPOSAL.md`
  proposes P7-A0 metadata-only ds003768 prioritization, P6-B0 protocol freeze
  using independently qualified representations, pooling/readout/random/
  mechanistic controls, revised projections and optional P6-A1b REVE
  addendum; all subsequent stages remain **NOT AUTHORIZED** and must not execute
  automatically. **STOP after P6-A1.**

## P6-A0 Foundation Model Source Qualification and Research Expansion Planning (2026-12-19)

- **Status:** COMPLETE — source inspection, metadata retrieval, lightweight
  local verification and planning only; **STOP after P6-A0; P6-A1 and later
  stages NOT AUTHORIZED.** Starting verified HEAD
  `c225517189b3901b3d6e78391f6ccfcc714c32ad` on `codex/t0-transfer`; remote
  branch and PR #3 head verified; worktree clean at audit start.
- **Public-safe deliverables under `pilot/transfer/p6/`:**
  `P6A0_EXTERNAL_FEEDBACK_AUDIT.md`, `P6A0_LITERATURE_REVIEW.md`,
  `P6A0_MODEL_SOURCE_MATRIX.md`, `P6A0_PRETRAINING_OVERLAP_AUDIT.md`,
  `P6A0_HARMONIZATION_SPEC.md`, `P6A0_CONVENTIONAL_BASELINE_SPEC.md`,
  `P6A0_RANDOM_CONTROL_SPEC.md`, `P6A0_READOUT_PROTOCOL_PROPOSAL.md`,
  `P6A0_MECHANISTIC_ANALYSIS_PLAN.md`, `P6A0_RESOURCE_PLAN.md`,
  `P6A0_NEXT_STAGE_PROPOSAL.md`, `P6A0_VERIFICATION_REPORT.md`,
  `P6A0_SOURCE_MANIFEST.json`, `P6A0_MODEL_QUALIFICATION_MATRIX.json`,
  `p6a0_verify.py`, `P6A0_VERIFICATION_RECEIPT.json`.
- **External feedback audit:** primary interaction `-0.02318298013940363`,
  5/5 participant interactions negative, exact sign-flip one-sided
  `1/32=0.03125`/two-sided `2/32=0.0625`; primary aggregate ranking reversal
  absent (C-fixed B720 has one aggregate reversal; participant strict
  reversals `1/5`, universe-draw `20/48`); BP higher Pearson r with worse
  common-reference NMSE in all four primary cells; per-universe interactions
  `-0.041815480632820874`, `-0.0014162343697038818`,
  `-0.0498125689365885`, `+0.00031236338149850387`; BP_N3 upper-alpha
  boundary hits `16/48` B1440 and `22/48` B720 (0 lower hits); C-fixed vs Arm
  A interaction magnitudes 5.559× B1440, 1.600× B720; P4-B0 B360 C-fixed
  attenuation `-0.005155327536705047` vs Arm A `-0.03874953708458547`
  verified with fixed-df 3.6 vs 14.4 caveat; historical tie-break wording
  error (`lower alpha = stronger regularization`) documented prospectively,
  exact ties `0/384` outer and `0/1,152` inner curves, zero numerical
  consequence, historical files untouched.
- **Source/model/literature audit:** fresh primary-source verification of
  Scaling laws for decoding images from brain activity (arXiv 2501.15322
  preprint, no verified official code), NeuroSync-Bench (arXiv 2612.10634
  preprint, code promised/not released), REVE (NeurIPS 2025; code
  `06a7059a…`, HF base revision `33841986…` custom responsible-use weight
  license), EEGPT (NeurIPS 2024; code `ea7282f6…`; official Figshare
  checkpoint checksum/license unresolved, third-party mirror not accepted),
  Brain-OF (NeurIPS 2026; code `4b6f4e11…`, Base checkpoint 204,450,919 B,
  CC BY-NC 4.0 weights; README 37 vs arXiv ~40 vs YAML 51 dataset entries),
  UBM (technical report 2026-12-09; code `8bb91c7d…`, Base checkpoint
  521,567,528 B/130,386,368 params, CC BY-NC 4.0 weights, Python≥3.12
  neuroai stack), and recent NeuroBOLT/UnEBOLT extensions (MARBLE MICCAI 2026
  code `28ae2ab1…`; UniEFS ICML 2026 project-page-only; NVCode/NEST/MEL
  preprints no verified code). No universal novelty claim.
- **Model/overlap decisions:** essential minimum package = band power, band
  power + log-covariance (log-Euclidean LedoitWolf with fold-local rules; not
  Riemannian tangent), CBraMod, LaBraM Base; conditional expanded = REVE
  Base, EEGPT, Brain-OF Base, UBM Base pending P6-A1 gates. No
  `CONFIRMED_OVERLAP`; CBraMod/LaBraM/EEGPT/REVE/Brain-OF
  `NO_DOCUMENTED_OVERLAP` (not proof of absence); UBM all three
  `UNKNOWN_INSUFFICIENT_DISCLOSURE`.
- **Protocol proposals:** 19-channel harmonization preserves historical 16-s
  pre-trigger centered support/26ch P5-B1; UBM two contiguous 8-s halves,
  EEGPT 256Hz resample with source-supported 16-s path/predeclared fallback,
  REVE 4D positions, LaBraM standard_1020 mapping, CBraMod 16×1s, Brain-OF
  19×3200→950 tokens; conventional baseline clarifies log-Euclidean covariance
  and block/local-reference rules; random controls seeds
  `[11,23,47,89,137]`, fully random matched architecture/preprocessing with
  LaBraM VQ-NSP caveat and participant-level seed aggregation; readout extends
  one-decade grid to 13 points `1e-7…1e5`, corrects tie wording, boundary
  reporting, grouped inner validation, training-only scaling, numerical
  checks and fold-local train-only PCA; mechanistic plan defines exact
  common-reference MSE decomposition, spectra/effective rank/condition,
  achieved df/boundary, covariance/subspace diagnostics (no unmatched CKA),
  autocorrelation/ESS, universe variability, three normalization-access
  intervention arms (training-only/EEG-only calibration/transductive labeled),
  zero-variance handling, no arbitrary 70% threshold/causal claims.
- **Resource/environment audit:** read-only ACCRE refresh: home `49.0/186.3
  GiB`, project group `24.2/25.5 TiB` quota (~`1.3 TiB` headroom at report
  time), existing verified Python 3.11.5/torch 2.12.1+computecanada/CUDA 13.2
  envs, no active jobs/login GPU, `batch_gpu` TRES 120 A6000 GPUs; isolated
  envs required/recommended for UBM/Brain-OF/REVE/EEGPT, no shared env
  changes. Planning estimates: minimum extraction 0.2–0.5 GPU-h, preferred
  single-seed expanded 2–4 GPU-h plus qualification margin, two-arch random
  controls 1–2 GPU-h/240.5 MB pooled cache, four-arch 3–8 GPU-h/625.3 MB,
  19ch all-8 pooled caches ~190 MB; checkpoint transfer cap proposed ≤2.0 GB;
  all new models remain source-level/pending P6-A1 runtime qualification.
- **Verification/stop:** `python3 pilot/transfer/p6/p6a0_verify.py` static
  checks PASS (`checks=609, failures=0`), fresh decomposition/arithmetic/
  public-safety/scope checks PASS; only P6-A0 files and permitted state/
  registry docs changed; no P5/P4/P3/P2/P1 modifications. Proposed exact
  P6-A1 scope/caps recorded in `P6A0_NEXT_STAGE_PROPOSAL.md` (not
  authorized): bounded qualification of essential+conditional candidates,
  ≤2.0 GB new checkpoint transfer, ≤3 training-role scans smoke, zero
  dev/exposed-test/new dataset payload, ≤12 CPU-core-h, ≤6 A6000 GPU-h,
  ≤30 GB new storage, zero training/fitting/scoring, stop after P6-A1.

## P5-B0-Q Bounded Real Training-Only Production Fidelity Qualification (2026-12-19)

- **Status:** COMPLETE — qualification PASS; **GO recommendation for separate
  P5-B1 authorization review; STOP after P5-B0-Q**. Locked-test/development
  access, scientific outcome scoring, training refits, new checkpoints/data
  transfer/neural training and production P5-B1 authorization/allowlist creation
  did not occur. Starting commit
  `e52686d8b0469f519d9de9591957ea0d7d777f35`; all historical receipts, accepted
  `run_04` artifacts and frozen scientific protocol preserved.
- **Public-safe deliverables under `pilot/transfer/p5/`:**
  `P5B0Q_HISTORICAL_FEATURE_AUDIT.md/.json`,
  `P5B0Q_PRE_EXECUTION_FREEZE.md`, `P5B0Q_REAL_PARSER_VERIFICATION.md`,
  `P5B0Q_FEATURE_PARITY_REPORT.md`, `P5B0Q_PREDICTION_PARITY_REPORT.md`,
  `P5B0Q_TARGET_AND_REFERENCE_VERIFICATION.md`, `P5B0Q_RESOURCE_LEDGER.md`,
  `P5B0Q_FINAL_READINESS_DECISION.md`, `P5B0Q_CONFIG.json`,
  `P5B0Q_EVALUATION_CONFIG.json`, `P5B0Q_VERIFICATION_RECEIPT.json`,
  `P5B0Q_FEATURE_PARITY_PER_DIMENSION.json`,
  `P5B0Q_EVALUATION_CODE_HASHES.json`, public-safe
  `p5b0q_qualification.py`, `p5b0q_parity.py`,
  `p5b0q_gpu_extract.sbatch`, updated loader/guard/stage-E/provenance and
  tests `test_p5b0q.py` (plus updated `test_p5b0r.py`).
- **Audit/freeze:** independently audited sealed historical P0/Stage-D
  extraction code, cache provenance and environments (Python 3.11.5,
  torch 2.12.1/`2.12.1+computecanada` CUDA 13.2, NumPy 2.4.2, SciPy 1.17.0,
  pandas 2.3.3, MNE 1.12.1), official CBraMod revision/checkpoint
  (`b9e96100…e32a`, `0792cb80…157178`) and current production loader; identified
  prior CPU-vs-historical-CUDA-autocast gap and missing real parser/GPU/frozen
  archive execution. Froze deterministic metadata-only selection of 3 training
  scans from 3 distinct participants covering both available recording lengths
  (`301874/301875` samples; private selection SHA-256 `35fb66f9…3171f2`),
  historical CUDA-autocast fp16 batch-16 inference settings, tolerances and
  resource caps before fresh extraction (`P5B0Q_CONFIG.json` SHA-256
  `1ada13fa…56afa8`).
- **Real parser/reference extraction:** real MNE EEGLAB `.set/.fdt` parse after
  source-object checksum verification on the 3 selected training-role scans;
  locked 26-channel order, 250→200 Hz event-preserving resampling, R149 triggers
  (575 source events; 567 selected frames 420±2; support 33–533) and discrete
  metadata matched historical reference exactly; centered waves and band-power
  from waves matched historical sealed code with max abs diff `0.0` (exact).
- **Feature parity:** one scheduler-compliant isolated NVIDIA RTX A6000 GPU job
  (`15449326`, elapsed 66 s; 1 CPU/1 GPU, requested walltime upper bound
  `0.16667` GPU-h) verified actual historical package/device/autocast defaults
  (`torch.get_autocast_dtype("cuda") == torch.float16`), official CBraMod
  checkpoint/state (`077f9978…aefe438` before/after) and reproduced exact
  historical inference on the 3 frozen training scans. Fresh features SHA-256
  `43d6bc9a49dd173a4f4f6344109a03313e979f5b65d38ec953fa41f74e946140`
  (`9,013,176` B). Against accepted historical caches over all 567 frames and
  501 support frames, both `band_power` (520-d, float32) and
  `pretrained_cbramod` (800-d, float32) had max abs diff `0.0`, mean abs `0.0`,
  RMSE `0.0`, relative RMSE `0.0`, training-standardized max/mean/RMSE `0.0`
  (standardization across all 15 training scans ×501 support = 8,505 rows,
  ddof=0), cosine `≈0.9999999999999` (floating dot/norm rounding on identical
  arrays), all 520+800 per-dimension checks pass, **0 tolerance failures**
  (`P5B0Q_FEATURE_PARITY_PER_DIMENSION.json` SHA-256 `63ec16cd…496ec`).
- **All-768 prediction parity:** verified all 768 accepted `run_04` frozen
  artifacts hashes/sizes exact (384 each family/budget/arm; bytes unchanged
  `272,956,416`), computed predictions from accepted historical vs fresh
  features on the 3 selected training scans over all 567 frames and 501 support
  frames using the identical Stage D float64 formula; max abs diff `0.0`,
  max RMSE `0.0`, max relative RMSE `0.0`, max relative elementwise `0.0`,
  **0/768 tolerance failures** on both frame sets. Numerical parity only; no
  targets/outcomes/accuracy/NMSE interactions/scientific comparisons or refit.
- **Target/reference verification:** real release-direct target parser/QA on all
  15 training-role targets; target source checksum verified before decode,
  trace order exact; DataFrame exactly two global columns + ordered 64-ROI
  digest `4dfb892b…ea443`; row count 575, selected `(567,64)` finite; production
  decoded float64 cast float32 bitwise equal historical accepted targets with
  direct max abs diff `0.0`; no production `PredictionFreezeToken` created.
  Computed all 192 allocation budget-local reference means/variances (64 ROI,
  ddof=0 population, support 33–533) from accepted allocations + verified
  training targets and independently reconstructed with max abs/rel diff
  `0.0`/`0.0` (cap 1e-10); coverage/dimensions/finiteness/allocation
  correspondence/variance-floor all PASS; stored private immutable archive
  SHA-256 `14ce89d546e03e9561c8b2f50010de9b817acdd72282f0d431d41db97ce283f3`
  (`212,732` B) + metadata SHA-256
  `ff14423e3051df9da79cc73167f88d9518122ce0baf04906fe1c278e914bfb7f`
  (`1,396` B), auxiliary secondary budget-local NMSE denominator only.
- **Superseding production config/loader/verification:** new
  `P5B0Q_EVALUATION_CONFIG.json` SHA-256
  `20a6c884b87fbdcc78f96d84eb754d17021dd5f5291456a81377ac20110010b8`
  supersedes P5-B0-R config while preserving original P5-B0/P5-B0-R configs and
  code hashes; binds historical CUDA-autocast environment/settings, frozen
  budget-local archive/metadata/allocation correspondence, accepted training
  receipts/fit artifacts/reference variances, superseding evaluation code
  hashes, immutable split provenance, prediction-before-target isolation and
  exclusive one-shot scoring. Loader dispatches historical CUDA-autocast
  pretrained CBraMod, preserves original CPU implementation
  (`encode_cbramod_features`) for historical/synthetic compatibility, refuses
  CPU fallback in production; guard verifies config/code/archive/isolation
  bindings; Stage E consumes verified frozen archive without training-cache
  reconstruction. Final verification: 9 compile PASS; **27/27
  synthetic/adversarial tests PASS in 61.829 s** (8 P5-B0 + 15 P5-B0-R + 4 new
  P5-B0-Q) including complete C/D/E and read-only real 768-artifact/archive
  checks; all accepted 768 artifacts byte-identical; no production P5-B1
  authorization/readiness/allowlist created.
- **Resources:** 3 fresh training scans (cap 3); GPU actual `0.01861` /
  requested upper bound `0.16697` GPU-hours including transparent failed
  launcher attempt `15449321` (1 s, exit 127, no Python/source access; script
  path relative to worktree corrected, successful job `15449326` 66 s)
  ≤0.25 cap; known CPU process time ≈`0.032` core-h, conservative bound ≤0.25
  core-h ≤2.0 cap; final private storage `839,722,454` B ≤5,000,000,000 B;
  zero dataset transfer/new checkpoints/neural training/refits/scientific
  scoring. All historical receipts/private artifacts preserved; no locked-test/
  development data or private test manifest opened.
- **Next:** STOP after P5-B0-Q. Commit/push public-safe changes on
  `codex/t0-transfer`; verify live remote HEAD and PR #3. Await separate
  explicit reviewer authorization for any future P5-B1 locked-test access/
  execution; GO recommendation for separate authorization review is qualified
  by remaining conditions in `P5B0Q_FINAL_READINESS_DECISION.md` (fresh v2
  authorization/readiness/allowlist chain binding superseding config,
  production source/release-metadata path/hash, one-shot/no-retuning governance
  and unchanged P5-A n=5 limitations). P4-S0 NO-GO remains preserved.

## P5-B1 Bounded One-Shot Locked-Test Internal Confirmation (2026-12-19)

- **Status:** COMPLETE — executed exactly once and independently verified;
  frozen classification **INTERNAL_HELD_OUT_DIRECTIONAL_CONFIRMATION_BOUNDED**;
  **locked-test partition EXPOSED; STOP after P5-B1**. Base commit
  `90dcb833b2994491475ef156a80fc87e8d169219`; authorization record commit
  `88fc683c7e2fb99465034731421334e1ee0f8d41`. P4-S0 NO-GO and ACM MM isolation
  preserved; development-role payloads/outcomes untouched; no external cohort/
  rescue/additional locked-test analysis/new checkpoints/refits/neural training.
- **Pre-access readiness/reviewer observations:** all pre-access checks passed
  before any locked-test payload access (`P5B1_PRE_ACCESS_READINESS.md`).
  (1) Executable guard binds `P5B0Q_EVALUATION_CONFIG.json` SHA-256
  `20a6c884…0010b8`; residual stale P5B0R textual mentions non-executable;
  evaluation code/config hashes unchanged. (2) Training-role target precision
  check on 15 scans/544,320 selected elements confirmed publisher ROI columns
  float32 and production fresh float64 decode equal historical accepted
  float32 promoted to float64 with max abs diff `0.0`, 0 differing elements,
  cast-back bitwise equal; cast sequence documented, no precision change.
- **Allowlist/source objects:** immutable split SHA-256 `be6d8f1f…f359`,
  fingerprint `606675d3…e33d` verified with disjoint roles train 12p/15s, dev
  5p/6s, locked test 5p/8s. Exact sorted locked-test allowlist derived only
  after pre-access PASS (private allowlist SHA-256 `56e32f14…c7bf54f`; 8 scans/
  5 participants). Original release metadata SHA-256 `ae3a83c3…b14b` left
  unmodified; authorized private locked-test release metadata subset copied
  verbatim for exactly the 24 source rows (SHA-256 `782b58d0…543d0`) after two
  preserved pre-payload Stage C attempts failed on non-LFS non-source metadata
  rows/private driver path mismatch (failure receipts `048d919e…3d7` and
  `cdb1cdcb…c72`; no source/target read; regression suite 27/27 PASS rerun
  before retry; frozen evaluation code/config unchanged). Private v2
  authorization/readiness/allowlist chain installed and superseded with prior
  copies/hashes preserved. All 24 authorized release objects already local:
  expected/local `374,440,632` B; **new dataset transfer 0 B**.
- **Stage C (EEG-only production extraction):** successful SLURM job
  `15452693` (COMPLETED 58 s, one NVIDIA RTX A6000, historical CUDA-autocast
  fp16 batch-16, 1 CPU/16 GB request, walltime limit 00:20:00) produced EEG-only
  features for 8 locked-test scans/5 participants: 567 frames/scan, support
  33–533 (501), locked 26-channel order digest `0a805ee4…66d`, real EEGLAB
  parser/checksums-before-decode, finite band-power 520-d and pretrained
  CBraMod 800-d features. Feature archive SHA-256
  `064db743afd33b7ea4985585c41b16bd9224e84bf17843240582ddf711ae6f27`
  (`33,469,982` B); receipt SHA-256 `172987d4…c8c8a`; target source never opened.
- **Stage D (frozen predictions):** all 768 accepted `run_04` configurations ×8
  locked-test scans target-free predictions generated and frozen: prediction
  manifest SHA-256
  `1f6d48f838bbc2ef8229c273a38d46015f91c0b80e1fc0368b3a029eddbbaacf`
  (`493,130` B), 768 prediction files, total `1,578,146,304` B; exactly 384
  each family/budget/arm; all file/artifact hashes/sizes exact. Independent
  memory-bounded pre-E verifier recomputed all 6,144 scan prediction arrays
  from frozen scalers/coefficients/intercepts with max abs/rel diff `0.0`/`0.0`
  (0 nonzero arrays; no target access). Manifest SHA bound into private
  authorization/readiness before Stage E; public freeze receipt
  `P5B1_PREDICTION_FREEZE_RECEIPT.json` SHA-256 `9edf1135…a51202`.
- **Stage E (one-shot target QA/scoring):** executed exactly once under
  exclusive one-shot state consumed `SCORING_COMPLETE`; no rerun/reset/second
  scoring run. Complete prediction freeze verified before token; target source
  checksums verified before decode; exact target QA (two global columns drop,
  ordered DiFuMo-64 digest `4dfb892b…ea443`, row/trigger/frame alignment,
  finite `(567,64)`→support 501, 8-scan/5-participant coverage, no target
  archive); frozen common-reference/budget-local archives consumed unchanged;
  unchanged P5-A SAP. Private scoring summary SHA-256 `c69fb939…27447a`.
  Primary Arm A B1440 interaction **-0.02318298013940363**, all 5/5 participant
  interactions negative, exact sign-flip one-sided `1/32=0.03125` (minimum
  attainable)/two-sided `2/32=0.0625`, bootstrap 95% interval
  `[-0.0340825722, -0.0119041190]` (descriptive; seed 20261221/10000
  resamples/126 multisets), classification
  **INTERNAL_HELD_OUT_DIRECTIONAL_CONFIRMATION_BOUNDED**. Controls: Arm A B720
  `-0.0501193702` (4/5 negative, one-sided p=.0625, classification
  `DIRECTIONAL_UNDERPOWERED_OR_DESCRIPTIVE`); C-fixed rho=.01 B1440
  `-0.1288772172` (5/5, p=.03125); C-fixed B720 `-0.0801692915` (5/5,
  p=.03125), reported separately and not replacing primary. Absolute N3→N9
  benefits primary: BP `0.0316311397`, PT `0.0084481596`; all prespecified
  secondary/descriptive/per-universe/per-draw/ranking/achieved-alpha-df values
  in public results.
- **Independent final verification:** separate read-only verifier did not
  invoke Stage E/create second scoring run/state; independently reconstructed
  prediction coverage (768 files/`1,578,146,304` B), target checksum-before-
  decode decode/QA, 6,144 scan metric arrays, participant/ROI/universe/draw
  aggregations, all interactions, exact 32-pattern rational sign-flip,
  bootstrap/descriptives, rankings/reversals, achieved alpha/df and
  classification; **0 errors** within pre-outcome-frozen 1e-12 tolerance with
  exact counts/labels/classification. Private report SHA-256 `f0bff40f…013e6d`;
  public `P5B1_VERIFICATION_RECEIPT.json` SHA-256 `c6b2be4f…767e7`.
- **Deliverables:** under `pilot/transfer/p5/`: `P5B1_PRE_ACCESS_READINESS.md`,
  `P5B1_EXECUTION_REPORT.md`, `P5B1_TECHNICAL_QA_REPORT.md`,
  `P5B1_PREDICTION_FREEZE_RECEIPT.json`, `P5B1_RESULTS.md`,
  `P5B1_RESULTS.json` (SHA-256 `84de14a5…497488`),
  `P5B1_INDEPENDENT_VERIFICATION_REPORT.md`, `P5B1_RESOURCE_LEDGER.md`,
  `P5B1_SCIENTIFIC_DECISION.md`, `P5B1_EXPOSURE_AND_CLOSEOUT_RECORD.md`, plus
  `P5B1_VERIFICATION_RECEIPT.json`.
- **Resource caps:** exactly 5 locked-test participants/8 scans; new transfer
  `0` B ≤1,000,000,000 B (local authorized source bytes `374,440,632` B); final
  private storage `2,452,556,252` B ≤5,000,000,000 B; known process CPU
  ≈`0.053` core-h, conservative allocated bound ≤0.25 core-h ≤8; one A6000
  actual `0.02111` GPU-hours including preserved failed pre-payload attempts
  `15452683`/`15452690` (`12 s`/`6 s`) plus successful `15452693` (`58 s`)
  ≤0.5; zero new checkpoints/neural training/Ridge refits; one-shot Stage E
  executed exactly once. Private tree/failed attempt receipts consumed one-shot
  state and historical artifacts preserved.
- **Exposure:** locked-test partition (5 participants/8 scans) **EXPOSED** once
  target access occurred; do not describe as untouched/pristine or independent
  external cohort. Development-role payloads/outcomes unaccessed. Bounded
  internal held-out confirmation only—not external generalization, adequate
  power or causal pretraining-specific-advantage proof. P4-S0 NO-GO and ACM MM
  project isolation preserved. STOP after P5-B1.

## P5-B0-R Evaluation Implementation Fidelity Audit and Repair (2026-12-18)

- **Status:** COMPLETE — bounded evaluation implementation audit/repair only;
  all reviewer findings confirmed and repaired; synthetic/adversarial
  verification PASS; **STOP after P5-B0-R**. Starting commit
  `af16587e8f70dc742478d01e3abf821f17e0bfba`; P5-B0 training artifacts/receipts
  and frozen scientific design preserved; no 768-fit rerun; no locked-test or
  development source files/private test manifests opened; no GPU jobs, new
  data transfer, new checkpoints, neural training, production P5-B1
  authorization/allowlist creation or real scientific scoring.
- **Audit findings confirmed:** (1) old Stage C decoded target arrays and wrote
  target archive before prediction freeze; (2) old Stage C required external
  `data_loader` with incomplete production extraction; (3) old Stage D
  defaulted to stale `run_01` instead of accepted verified `run_04` and allowed
  missing artifact hash; (4) old guard trusted declaration agreement/PASS flags
  without verifying actual accepted training receipt/fit manifest/independent
  report/reference variances/artifacts/split provenance. Additional defects
  repaired: old Stage E assumed missing fit-manifest reference-variance path
  field; missing SAP secondary/descriptive/ranking/per-universe/draw/t-CI
  metrics; no explicit one-shot scoring state; hardcoded target-read claim
  without execution order/token; memory-unbounded prediction loading; weak
  private/config containment.
- **Repairs:** new `P5B0R_EVALUATION_CONFIG.json` freezes accepted run_04
  hashes/counts, source revisions/channel/ROI contract, evaluation-code
  binding fields, immutable-split derivation fields, one-shot state and
  secondary metric definitions. `p5b0r_provenance.py` verifies actual accepted
  provenance chain and all 768 artifact hashes/sizes, accepted original
  readiness internal digest, immutable split hash/fingerprint/roles and one-shot
  state; `p5b1_production_loader.py` implements complete dedicated production
  EEG extraction path (pinned release revision/metadata/object checksums, exact
  26 channels, units, R149 event-preserving 250→200 Hz resampling, 0.5-Hz
  high-pass, inclusive 3201-sample centering, Welch bands/flattening, official
  CBraMod source/checkpoint/CPU-eval/inference/`/100` scaling/800-d pooling,
  frame/support, release-direct target QA) plus synthetic raw fixture adapter
  restricted to synthetic temp configs and production EEGLAB format path;
  updated guard/Stage C/D/E/statistics implement EEG-only C, provenance-resolved
  target-free frozen D, freeze-verified tokenized target-source checksum-before-
  decode QA + one-shot scoring E, full SAP secondary/descriptive metrics and
  trace-derived exposure flags. Updated tests `test_p5b0.py` and new
  `test_p5b0r.py` cover complete synthetic production-oriented C/D/E sequence
  and all required adversarial cases.
- **Verification:** 9 `py_compile` PASS; final `unittest discover -p
  'test_p5b0*.py'` 23/23 tests PASS in 59.718 s (`/usr/bin/time`: wall 61.95 s,
  user 22.05 s, sys 3.10 s); read-only `verify_training_provenance` PASS in
  1.009 s verifying 768/768 accepted run_04 artifact hashes/sizes and preserved
  accepted hashes (public training receipt `8ffde696…da0b9b0`, fit manifest
  `ec83c7dc…667e6d`, independent report `450cc92a…a74acbf7`, reference
  variances `41c7d4b3…2991`, allocations `abde39d6…a89`, original readiness
  `67a88193…03c57d`); original P5-B0 eval config/protocol/receipts/training
  code unchanged; superseding evaluation code/config hashes recorded in
  `P5B0R_EVALUATION_CODE_HASHES.json`. CPU-only repair <0.15 additional
  allocated CPU-core-h; private tree unchanged `829,421,413` B.
- **Next:** stop after P5-B0-R; await separate explicit reviewer authorization
  for future P5-B1 addressing v2 auth/readiness/allowlist, real source/release
  metadata paths, proposed separate GPU/autocast parity verification if
  required, production budget-local training-role reference read review and
  one-shot governance. No automatic P5-B1/authorization/test access/scoring.

## P5-B0 Confirmatory Implementation and Training-Only Freeze (2026-12-18)

- **Status:** COMPLETE — training-only implementation, synthetic/regression
  verification, training-only fitting, independent refitting verification and
  future evaluation freeze; **STOP after P5-B0**. Starting verified commit
  `cd5684a846a9b398dfa64b26b62e82c152bb8228`. No locked-test/development
  NeuroBOLT data or private test manifest accessed; no P5-B1 execution, P5-B1
  authorization/allowlist installed, GPU/Slurm job, new data transfer, new
  checkpoint or neural training. P5-A accepted protocol/SAP implemented
  unchanged; P4-S0 NO-GO preserved.
- **Implementation and tests:** dedicated P5 stage guard/loader wrapping
  existing verified training-only caches; separated `pilot/transfer/p5/`
  modules Stage A training/readiness, Stage B independent training-only
  verification, future Stage C technical qualification, Stage D frozen
  prediction generation, Stage E one-shot scoring/statistics (future stages
  synthetic-fixture-tested only and fail-closed without valid future P5-B1
  authorization/readiness/private allowlist). Synthetic/regression suite
  `test_p5b0.py` 9/9 PASS; compile 13/13 PASS; config/tolerance/design/training
  role preflight/storage checks PASS; planned storage upper bound
  `308,880,617` B <5 GB. Public-safe docs: `P5B0_SOURCE_AUDIT.md`,
  `P5B0_FROZEN_PROTOCOL.md`, `P5B0_CONFIG.json`,
  `P5B0_EVALUATION_CONFIG.json`, `P5B0_IMPLEMENTATION_VERIFICATION.md`,
  `P5B0_INDEPENDENT_REFIT_REPORT.md`, `P5B0_RESOURCE_LEDGER.md`,
  `P5B0_EVALUATION_FREEZE.md`, `P5B0_SCIENTIFIC_DECISION.md`.
- **Execution/verification outcome:** fresh readiness receipt
  `67a88193…03c57d`; Stage A `run_04` fitted exact 768 outer configurations and
  1,152 Arm-A inner partitions across 192 allocations/384 dataset-family tasks,
  archived private allocations/selection curves/alphas/scalers/coefs/intercepts/
  achieved df/reference variances/artifact hashes (`272,956,416` artifact
  bytes), emitted public aggregate receipt `8ffde696…da0b9b0` and private fit
  manifest `ec83c7dc…667e6d`. Independent Stage B `run_04` standalone
  loader/allocation/inner/df reconstruction plus sklearn Ridge outer refits
  PASS 0 failures (max coef diff `1.119e-16`, prediction abs `9.770e-15`, curve
  `0.0`, selected alpha exact 384/384, reference variance `0.0`; report
  `450cc92a…a74acbf7`). Failed Stage B precision attempt `run_03` and all
  superseded fit attempts preserved in private root/repair ledger; no
  tolerance/protocol change. Resource ledger: conservative ≤1.45
  allocated-equivalent CPU-core-h ≤8; final retained private storage
  `829,421,413` B ≤5,000,000,000 B; zero GPU/transfer/new checkpoints/neural
  training.
- **Next:** stop after P5-B0; await separate explicit reviewer authorization
  for any future locked-test access or P5-B1. Future P5-B1 requires fresh
  authorization/readiness/private-allowlist hash chain as frozen in
  `P5B0_EVALUATION_FREEZE.md`/`P5B0_EVALUATION_CONFIG.json`; locked-test access
  remains prohibited; no automatic execution.

## P5-A Confirmatory Validation Strategy and Protocol Audit (2026-12-18)

- **Status:** COMPLETE — preparation and read-only audit only; STOP after P5-A,
  await separate explicit P5-B authorization. No locked/development NeuroBOLT
  data, ds006040/ds003768 payload, ACM MM private/sealed data, feature/target
  extraction, role release, fitting, outcome scoring, GPU/Slurm job or new
  checkpoint occurred. Starting verified commit `6caa52f7842ea94cab95b9e2896034e0ed773e93`.
- **Role/exposure audit:** immutable participant-disjoint NeuroBOLT roles
  12 training/15 scans, 5 exposed development/6 scans, 5 locked-test/8 scans;
  P0 role manifest SHA-256 `dc542c4f…9bc120`; development repeatedly exposed in
  committed P0/F0/CBraMod/UnEBOLT/NeuroBOLT/pilot reports; no committed/
  authorized prior experiment accessed locked-test outcomes (residual
  unlogged-private-access limitation stated); feature/target contract
  reproducible with pinned code/checkpoints/sources and fresh readiness.
- **Proposed internal protocol/SAP:** four discovery universes (12 participants,
  9 fit/universe), BIBD N=3 vs N=9, full-support placement, B=1440 primary/B=720
  supporting, Arm A selected-alpha primary/Arm C-fixed rho=.01 controls,
  768 outer/1,152 Arm-A inner fits, training-only common-reference NMSE,
  one-shot evaluation on 5 locked-test participants/8 scans only. n=5 exact
  sign-flip min one-sided p=.03125/two-sided p=.0625; bootstrap 126 distinct
  resamples/coarse; planning-proxy MDD80 ≈.0631 two-sided/.0510 one-sided;
  no independent-cohort or adequate-power claim. Discovery-informed condition
  selection explicitly documented.
- **ds006040 conditional external role audit:** 16/28 exposed (8 dev + 8
  prospective qual) vs 12 sealed; conditional design 10 training-core
  (deterministic metadata-only from exposed 16; attrition tolerance≤6) and ≥10
  untouched evaluation (from 12 sealed; attrition tolerance≤2), evaluation
  isolation; deterministic ID-order/nonrandom selection implies selection-bias
  caveats. Committed ACM MM current TIL-1H scope uses HAC; no committed active
  protocol establishes continuing need for 12 sealed; absence of need is not
  release and sealed policy remains. P4-S0 NO-GO preserved; no release/access.
- **P4-S0 verifier limitation:** `p4s0_verify.py` checks documentation
  consistency/links/hardcoded arithmetic/stop records only—not independent
  provider-manifest truth or actual eligibility; additional source-level/
  empirical verification required before future acquisition (recorded in
  `P5A_VERIFICATION_REPORT.md`).
- **Strategy decision:** recommend **P5-B bounded one-shot NeuroBOLT locked-test
  internal confirmation** as next executable stage for separate explicit
  authorization (5 locked-test participants/8 scans only; transfer ≤1 GB if
  needed estimated 354,483,104 B; storage ≤5 GiB; CPU ≤8 core-h; GPU ≤0.5
  A6000 GPU-h; 0 new checkpoints/training; no development access/external
  dataset/ACM changes; frozen protocol/readiness/evaluation-isolation/one-shot/
  independent replay/stop rules). Strategy B ds006040 conditional only not
  executable now; Strategy C discovery-only transparent fallback.
- **Next:** stop after P5-A; await separate explicit reviewer authorization for
  P5-B or another specified protocol; do not execute automatically.

## P4-S0 Alternative-Cohort Metadata/Source Qualification (2026-12-18)

- **Status:** COMPLETE — metadata/source only; decision **`NO-GO`** under current
  authorization/exposure; stop. No dataset payload/raw signal/BOLD/derivative
  TSV downloaded or opened; no feature/target extraction, roles, fits, outcome
  scoring, GPU/Slurm job or new checkpoints.
- **Deliverables (public-safe):**
  `pilot/transfer/p4/alternative/{P4S0_DATASET_QUALIFICATION,P4S0_SOURCE_MAP,
  P4S0_INDEPENDENCE_AUDIT,P4S0_MINIMAL_ACQUISITION_PLAN,P4S0_PROPOSED_PROTOCOL,
  P4S0_RESOURCE_PLAN,P4S0_VERIFICATION_REPORT,P4S0_SCIENTIFIC_DECISION}.md` and
  static verifier `p4s0_verify.py`. Updated `CURRENT_STAGE.md`, `MEMORY.md`,
  `AGENTS.md` (tiered reading/explicit authorized transition), this file,
  `docs/EVIDENCE_REGISTRY.md`, `docs/SCRIPT_REGISTRY.md`,
  `docs/RESEARCH_HISTORY.md`; preserved R0/P4 historical artifacts,
  `PROJECT_SCOPE.md`, `docs/CROSS_PROJECT_BOUNDARY.md`.
- **Qualification findings:** ds006040 v1.0.2 is pinned/CC0 with 28 released
  participants and paired EO/EC rest + fMRIPrep BOLD derivatives (sidecars
  5000 Hz, 63 EEG+1 ECG, FCz, TR 2.0 s; no rest channels/events/scans TSVs).
  Actual technical eligibility is `UNKNOWN`; exact B1440/N3 `FAILED`
  arithmetically (nominal 360–380 s vs 960 s needed for 480 frames). Source
  inconsistencies recorded (paper 61 vs 63 cortical electrodes; "every 4 s"
  trigger text vs TR 2.0 s; 360 s vs 190 TR=380 s; provider manifest per-file
  sum 729,766,797,903 B vs snapshot-declared 185,217,929,633 B; 13 duplicate
  manifest names; ds003768 README 5000 Hz vs sidecar 250 Hz, no derivatives).
- **Exposure/independence audit:** read-only committed ACM MM docs at HEAD
  `8e389b1…` establish 16/28 participants previously exposed on active-task
  GRAD/IMGRAD studies (8 development + 8 prospective qualification; one run
  excluded `n_tp=188 != 190`) and 12 sealed/unavailable; no private ACM data/
  caches/outcomes/sealed manifests opened; rest exposure beyond committed docs
  `UNKNOWN`; exposed participants not claimed untouched; clean authorized pool
  cannot meet ≥20 eligible / ≥10 untouched evaluation.
- **Conditional proposals only:** Q0 metadata/header screen 644 objects
  466,843,377 B; Q1 minimal eligibility payload 224 objects 16,190,249,905 B
  (28 primary EOON runs ×8 derivative objects; ≤40 GB peak, ≤4 CPUh, zero GPU);
  optional ECON +224/+16,201,233,574 B; proposed 19-channel protocol with fresh
  features and mandatory matched NeuroBOLT discovery bridge before external
  outcome scoring; thresholds unchanged; no acquisition/execution authorized.
  P4-R reviewer qualifications recorded without changing P4-R/P4-B1 receipts or
  NATVIEW NO-GO; no NATVIEW rerun.
- **Next:** stop after P4-S0; await separate explicit reviewer authorization
  addressing cross-project independence/exposure, bounded Q0/Q1 resources and
  fresh qualification/bridge gates. Do not acquire ds006040/ds003768 files,
  open sealed ACM MM participants or begin any experiment automatically.

## P1 Bounded Pilot (2026-12-17)

- **Status:** P1 publication-oriented paired-supervision allocation pilot
  **COMPLETE & VERIFIED** on `codex/t0-transfer` (commit `e01a058`). All 288
  CPU configurations executed; independent replay PASS; public-safe
  docs/results committed under `pilot/transfer/p1/`; private outputs under
  `.work/runs/p1-paired-allocation/`.
- **Artifacts:** `pilot/transfer/p1/P1_FROZEN_PROTOCOL.md`, `P1_CONFIG.json`,
  `P1_SOURCE_MAP.md`, `P1_NOVELTY_AND_HISTORICAL_AUDIT.md`,
  `P1_READINESS_RECEIPT.json`, `P1_REPLAY_REPORT.json`, `P1_RESULTS.json`,
  `P1_RESULTS.md`, `P1_SCIENTIFIC_DECISION.md`, `P1_VERIFICATION_REPORT.md`,
  `P1_REPAIR_LEDGER.md`, implementation/tests/replay/aggregate scripts.
- **Primary result:** pilot practical screen PASS at B=1440 (`I=-0.024388`,
  negative interaction, 10/12 participants directionally consistent, 3/3
  draws negative) and B=720 (`I=-0.035036`, 10/12 negative; 1/3 draws
  positive). Direction: participant-diversity allocation (N=9 vs N=3 at fixed
  total budget) reduced held-out NMSE more for band-power Ridge than frozen
  pooled pretrained-CBraMod Ridge. Secondary: N=9 absolute effect negative for
  all families/budgets; pretrained-vs-random CBraMod interaction positive but
  did not meet 9/12 consistency; LaBraM interaction negative (8/12) did not
  meet consistency.
- **Verification:** readiness receipt fresh/PASS; 9/9 unit/synthetic tests;
  72 allocation checks; 288 nested-segment checks; representative synthetic
  profile 3.50 s wall / 13.18 s CPU / 442 MB RSS; full matrix 557.3 s wall /
  2051.9 s CPU / 127.89 MB archives / peak RSS 442,276 KB; independent replay
  288/288 PASS in 314.36 s (max metric diff 1.57e-7).
- **Decision:** bounded pilot signal only; no significance, universal
  scaling-law, observability-ceiling, or publication-readiness claim. D2–D4,
  new features/cohorts, and locked evaluation remain unauthorized. P1 audit
  of D1 caveats is recorded in `P1_NOVELTY_AND_HISTORICAL_AUDIT.md`.

## P2 Bounded Robustness Pilot (2026-12-17)

- **Status:** P2 selection-controlled robustness of paired-supervision
  allocation **COMPLETE & VERIFIED** on `codex/t0-transfer`. P1 unchanged.
  Public-safe code/config/results/decision/verification/repair artifacts under
  `pilot/transfer/p2/`; private outputs under
  `.work/runs/p2-allocation-robustness/`.
- **P2-A independent audit of P1 (`P2_AUDIT.json`): PASS.** 288/288 P1
  archives hash/allocation verified; independent SVD refits max abs diff
  `2.37e-7`, metrics diff `8.9e-16`; primary interactions reproduced
  (B1440 `-0.024388`, B720 `-0.035036`, diff <= `9e-17`); coverage semantics
  documented (`unique_eeg_frames` = target-frame budget; nominal waveform
  coverage `16+(L-1)*2.1 s`; 2/15 scans have one 419-sample step); P1 fitting
  source files all predate matrix log, only aggregate/verify_gates changed
  later.
- **P2-B matched 3-fold inner selection (288 configs):** screen PASS both
  budgets. B1440 `I=-0.03449`, 10/12 negative, all folds/draws negative;
  B720 `I=-0.03192`, 10/12 negative. Fixed-alpha sensitivity at 1/10/100:
  B1440 none negative `|I|>=0.01` (alpha=10 `-0.00767`, 6/12); B720 alpha=10
  `-0.02104`, 9/12.
- **P2-C balanced full-support sampling + matched selection (864 configs):**
  B720 `I=-0.02320`, 11/12 negative (screen PASS); **primary B1440
  `I=-0.01749`, 8/12 negative (screen FAIL on consistency, one short of
  9/12)**; all folds negative, draws `+0.0203..-0.0524`.
- **Decision (`P2_SCIENTIFIC_DECISION.md`):** selection-robust but
  sampling-sensitive; primary-budget screen not fully met. P1 finding narrows
  to band-power vs pretrained feature families, with magnitude/consistency at
  primary budget depending on sampling/placement and per-config alpha
  selection. Recommended smallest P3: 2×2 temporal-placement ×
  participant-allocation decomposition on existing training caches.
- **Verification:** fresh readiness receipt PASS (10/10 tests, 9 compiled
  files, 72 P2-B + 216 P2-C allocations, 36 nested draws, 2916 nesting checks,
  replay self-test, synthetic profile 1.62 s wall / 598 MB RSS); 1440 configs
  / 639.50 MB private archives; postverify 1440/1440 PASS (max abs
  `5.44e-7`, selection replay 1152/1152 alpha match, curve diff `0.0`).

## P3 Allocation, Sampling and Readout-Complexity Decomposition (2026-12-17)

- **Status:** P3 explanatory decomposition **COMPLETE & VERIFIED** on
  `codex/t0-transfer`; P1/P2 and active D1 jobs untouched. Public-safe
  code/config/audit/protocol/results/decision/verification/repair/receipts
  under `pilot/transfer/p3/`; private outputs under
  `.work/runs/p3-allocation-mechanism/`.
- **Pre-fit audit (`P3_AUDIT.json`, `P3_P2_SAMPLING_AUDIT.md`):** 864/864
  P2-C allocations replayed and archive hashes verified. P2-C N=3 had only
  **3 unique unordered triples repeated 3×/fold** (each participant 3× but only
  9/36 pairs co-occur, 27 never); N=6 3 subsets repeated 3×; N=9 all 9 each
  draw. P2-C temporal starts never reached final valid slot (per-fold union
  coverage 96.7–99.7%). Selected alpha 10/100/1000 = 249/562/53 (53 upper
  boundary); effective df mean 14.15, median 6.73; 53 boundary selections
  effective df mean 0.65 (near-mean readout, not interior optimum; same
  normalized alpha imposes different actual penalty by budget/family).
  Preserved P1/P2 finding as design limitation, not automatic invalidation.
- **Frozen design:** seed `20261219`; 4 outer folds; B=720/1440; N=3/9;
  primary families band power and pretrained pooled CBraMod; 2×2 temporal
  placement (`anchor` centered vs `fullsup` uniform over all valid starts,
  common quantile, temporally nested, identical at L=480) × allocation policy
  (12 distinct seeded random triples vs 12-block affine-plane BIBD `AG(2,3)`:
  each participant 4×, every unordered pair exactly 1×); 12 draws/fold/policy;
  N=9 includes all 9 outer-fit participants; 1,536 labels deduplicate to
  **960 unique fit units** (240/fold; N=9 policy pairs share 384 units; B1440
  N3 anchor/fullsup share 192 units). Arms: A matched 3-fold selected alpha
  (11-point grid), B fixed alpha=10, C matched 3-fold effective-DF-selected
  complexity (rho grid `0.001..0.05`, target `kappa=rho*n_fit`, train-only SVD
  bisection), Cf fixed rho=0.01. Inner partitions depend only on sorted
  allocated participant set (`p3-inner3|20261219|` + pipe-joined sorted IDs).
- **Results (`P3_RESULTS.json`/`P3_RESULTS.md`):** negative `I` in **32/32
  cells** (`-0.07283..-0.02664`), 9–12/12 negative participants, all 128
  cell-folds negative, 98.96% of cell-draws negative. B1440 selected alpha A:
  anchor random `-0.04431` / bibd `-0.04386`, fullsup random `-0.05581` /
  bibd `-0.05535`; B fixed alpha `-0.0514..-0.0573`; C selected complexity
  `-0.0439..-0.0514`; Cf fixed complexity `-0.0618..-0.0675`; B720 all
  negative `-0.0266..-0.0728`. Allocation policy effect at B1440 ≤0.0038
  (≤0.0001 for A/C); placement effect `-0.01150..+0.00324` (magnitude mod,
  no sign reversal); B1440 placement×allocation on I structurally 0. Absolute
  N=9 benefit B1440 positive all cells: BP mean +0.07266, PT +0.01854; B720
  BP +0.05951 all positive, PT +0.01227 with four C-fixed cells marginally
  negative. Arm A alpha 10/100/1000 = 365/470/125 (125 upper boundary); arm C
  rho counts 54/80/96/264/380/86; achieved df mean A 12.52, B 27.44, C 17.00,
  Cf 10.08; max target rel err `4.93e-16`.
- **Decision (`P3_SCIENTIFIC_DECISION.md`):** supported claim =
  **representation-dependent allocation robust to sampling policy and readout
  complexity** (same-cohort, not causal proof; magnitude sensitive to
  placement/readout; no cell promoted into replacement primary result).
  Absolute N=9 benefit exists for both representations at B1440; negative
  interaction is a relative difference in returns to participant coverage.
  Proposed title/claim, remaining evidence requirements and smallest
  independent validation design (new independent cohort, ≥12 participants
  matching 4×9-fit/3-held geometry, one preregistered primary test with B1440
  arm A + C-fixed control, participant-level uncertainty) are in the decision
  file. No extra same-cohort sweeps.
- **Verification:** fresh readiness receipt PASS (12/12 tests, 9 compiled,
  1,536 labels/960 units design checks, BIBD 12 blocks/4 appearances/36
  pairs×1, 5,184 nesting checks, 2,880 inner-budget checks, parity Ridge diff
  `1.95e-14`, target rel err `2.96e-16`, synthetic profile 1.246 s / 545 MB
  RSS); full refit after repair R5 (tuple-stringified inner seed payload
  caught by postverify 384 N=9 failures; fixed to pipe-joined seed, regression
  test added, fresh receipt, stale private units deleted/refit): 960 units,
  0 resumed, 1,703.6 MB private archives, 332.4 s wall; independent postverify
  **960/960 PASS** (max abs pred `2.38e-7`, rel `5.90e-8`, metric/curve/DF/
  alpha-map diff `0.0`, target rel err `4.93e-16`). R1–R5 in
  `P3_REPAIR_LEDGER.md`. Stop after P3 commit/push and remote/PR verification.

## P4-A Independent Validation Qualification and Protocol Freeze (2026-12-17)

- **Status:** P4-A **COMPLETE (preparation only)** on `codex/t0-transfer` from
  base `64ac489568fe40ee58287077c9ac0e78bfb64454`. No acquisition, downloads,
  feature extraction, model execution or fitting; no ACM MM modifications or
  locked NeuroBOLT access. Public-safe artifacts under `pilot/transfer/p4/`.
- **P3 closeout audit (`P4_P3_CLOSEOUT_AUDIT.md`):** read-only audit of final
  P3 fitting/sampling/aggregation/receipt enforcement/postverify: **no
  material implementation defect**, no P3 rerun. Verified repaired
  `p3-inner3|20261219|` pipe-joined inner seed, 960 unique units/1,536 labels/
  4 arms/32 cells, current readiness receipt binding, 960/960 PASS postverify.
  Reporting-only corrections recorded separately without changing P3
  outcomes: per-arm placement endpoints (A `-0.01150`, B `+0.00324`,
  C `-0.00746`, Cf `+0.00195`), B1440 allocation bound ≤0.00045 not ≤0.0001,
  C-selected ranges B1440 `-0.04388..-0.05144`/B720 `-0.03805..-0.05155`,
  placement-dependent fixed-alpha comparison and B720 max selected-vs-fixed
  `+0.02562`, and softened non-causal P2-C wording. Clarified arm C matched
  selection grid vs C-fixed direct DF matching, BP-vs-pretrained-CBraMod-only
  scope, non-independent cells/folds/draws/ROIs.
- **Dataset qualification (`P4_DATASET_QUALIFICATION.md`):** NATVIEW selected
  as sole independent cohort: 22 adults, two sessions, 10-min eyes-open rest
  per session, TR 2.1 s, 64-ch raw/60-ch processed EEG 250 Hz, MNI152 3-mm
  BOLD, CC BY 4.0 data and NITRC noncommercial registration gate; core
  provider objects ≈128 MB/run. Inspected provider example (read-only ACM MM
  docs) has 288 R128 markers/286 retained, 10 boundaries removing 18.12 s,
  longest continuous 358.168 s; per-run dummy-volume provenance remains a
  P4-B gate. Screened alternatives: ds003768 (33 participants, raw-only
  32-ch, 10-min rest/15-min sleep, TR 2.1, no processed fMRI/ROI) and
  ds006040 (28 participants, TR 2.0, ~190 vols, 5000 Hz 63-ch FCz, processed
  fMRIPrep BOLD; fallback only). B1440/N3 needs 480 contiguous frames=1008 s
  and is infeasible in all three without concatenation.
- **Frozen proposal (`P4_PROPOSED_PROTOCOL.md`, `P4_PROPOSED_CONFIG.json`,
  `P4_STATISTICAL_ANALYSIS_PLAN.md`, `P4_SOURCE_MAP.md`,
  `P4_RESOURCE_AND_ACQUISITION_PLAN.md`):** one primary test on NATVIEW with
  duration-scaled `B_ext=360` (N3 120 frames/252 s, N9 40/84 s; ratio3:1;
  centered 120-frame boundary-free support; full-support temporal placement;
  12-block AG(2,3) BIBD over 12 draws; arm A matched 3-fold selected alpha +
  C-fixed rho=0.01 direct DF target; 22 participants target →10 training-core
  +12 untouched evaluation, min20 eligible/10 eval, 10 leave-one-core-out
  training universes; 4 families=BP & pretrained CBraMod primary + random
  CBraMod & pretrained LaBraM secondary; 960 unique units; no P3 32-cell
  sweep). Single primary endpoint `I_ext` with unchanged `|I_ext|≥0.01`
  threshold, negative direction, ≥75% negative evaluation participants and
  95% conditional participant bootstrap CI upper<0; training-pool sensitivity
  via leave-one-core-out universes/hierarchical bootstrap; nominal MDD80
  ~0.030 (n12)/0.033 (n10) from P3 median SD 0.03752 (threshold 0.01 power
  ~15%, point estimate alone not confirmatory); pre-registered failure
  categories. Estimand changes to duration-scaled external transport; not
  exact B1440 replication. Proposed P4-B caps: ≤6.5 GB transfer, ≤25 GB peak
  storage, ≤24 CPU-core-h, ≤0.5 A6000 GPU-h, 0 new checkpoints; nilearn
  absent in verified P3 env requires pinned separate approval; isolated
  private root `.work/runs/p4-external-validation/`.
- **Verification (`P4_PREPARATION_VERIFICATION.md`):** `p4_verify_prep.py`
  synthetic-only compile + execution PASS (config consistency, synthetic BIBD
  12 blocks/4 appearances/36 pairs×1, 108 quantile checks, P3 closeout
  evidence, public-safety scan); P1/P2/P3 untouched.
- **Decision:** recommend NATVIEW as sole independent cohort with bounded
  P4-B authorization request; exact remaining blockers and design in
  `P4_SCIENTIFIC_DECISION.md`. P4-B not started.

## P4-B0 Protocol Amendment, Source Audit and B360 Bridge (2026-12-17)

- **Status:** **COMPLETE & VERIFIED** before external outcome access. P4-A
  docs preserved unchanged; additive `P4B_PROTOCOL_AMENDMENT_V1.md`,
  `P4B_SOURCE_AUDIT.md`, `P4B_STATISTICAL_AMENDMENT.md`, `P4B_CONFIG.json`.
- **Source audit:** verified exact P0/P3 band-power ordering (`[time_block,
  channel, band]` 520), upstream centered waveform formula (3201-sample
  inclusive extended mean), D1 waveform formula equivalence vs D1 token-cache
  non-equivalence (autocast off/float16 unpooled; not reused), official
  CBraMod/LaBraM pooling and checkpoint/source lineage, release-direct target
  definition (`making_difumo.py` masker detrend/standardize/motion confounds;
  no extra P0/P3 target normalization), three separate normalization layers,
  signal access ledger and corrected power/uncertainty wording.
- **B360 bridge (`P4B_BRIDGE_RESULTS.json`/`.md`):** frozen B=360 centered
  120-frame support frames 223–342 (offset190), P3 BIBD/quantiles/inner seed,
  arms A selected alpha + C-fixed rho=0.01, BP/pretrained CBraMod, common
  reference from nine fit-participant 120-frame supports (evaluation-only).
  192/192 unique units; readiness PASS 8 tests/parity/profile; execution
  13.6 s / 0.0146 CPU core-h / 41.1 MB archives; postverify PASS 192/192
  (max pred 2.10e-7, metric/curve/DF/alpha-map diff 0). Arm A
  `I=-0.03875` (10/12 negative, descriptive screen pass; LOO [−0.0441,
  −0.0290]; all folds/draws negative; absolute N benefit BP +0.0517/PT
  +0.0130; mean ranking reversal BP worse N3, better N9); C-fixed
  `I=-0.00516` (8/12 negative, screen magnitude/consistency fail; effective
  df3.6). Selected alpha 10/100/1000 =49/107/36; arm A effective df mean8.54.
  Result is same-cohort budget-transport control only; **external protocol,
  primary endpoint and confirmation criterion unchanged**.
- **Repair R1:** aggregate script missing `json` import after fit/postverify;
  fixed, readiness receipt refreshed, idempotent resume 0 refits, postverify
  rerun PASS; preserved superseded receipts privately.
- **Resource ledger (`P4B_RESOURCE_LEDGER.json`):** cumulative transfer 0 B,
  GPU 0 h, private storage 50.2 MB, CPU conservative ≈0.06 core-h of 24 cap.
- **Next:** P4-B1 bounded NATVIEW acquisition/qualification after fresh
  acquisition readiness receipt; no acquisition yet.

## P4-B1 Isolated Environment, Atlas Pin and Acquisition Readiness (2026-12-18)

- **Infrastructure verification PASS after manual migration:** active DB/WAL/
  SHM on node-local ext4 `/tmp/opencode-safe-948159/instances/default/opencode.db`;
  isolated standalone wrapper → `opencode --standalone` → `serve --stdio
  --port 0` with isolated XDG dirs; instance lock PID1653300 alive; periodic
  snapshot observed at 06:38:41 UTC (snapshot log + latest.json); persistent
  snapshot/backup integrity ok; read-only local DB integrity ok/fk0; snapshot
  launch counts 3 sessions/878 messages/1983 parts mirror original backup,
  credential integration `opencode` active, current session model
  `deepseek-v4.1-flash` provider `opencode-go`; context-mode MCP connected
  (9 tools), TPS plugin loaded (`opencode-tps-meter` 0.4.3); Slurm 15424151
  still RUNNING on cn1390. Root cause/fix for migrate `--stop-service`
  failure: old regex matched context-mode child `--agent opencode`, making
  `service_only` false so it aborted before `opencode service stop`; fixed
  classification/descendant cleanup in `~/.local/bin/oc-safe-migrate`
  (backup `.bak-20261218-0633`) and verified with synthetic process scenarios.
- **Isolated P4 environment/atlas pins (`P4B_B1_ENVIRONMENT_ATLAS_PIN.md`):**
  `.work/env/p4-external` overlay pinned nilearn==0.12.1 (0.14.1 rejected:
  removed `nilearn.input_data` used by official making_difumo.py), nibabel5.5.0,
  lxml6.1.1, requests2.34.2; P3 verified env untouched/no nilearn; synthetic
  NiftiMapsMasker smoke PASS. DiFuMo-64 2mm maps/labels fetched via official
  OSF pqu9r (same as NeuroBOLT fetcher), label digest matches release ROI
  order `4dfb892...`, maps shape 104×123×104×64 2mm; assets hashes pinned.
  CBraMod/LaBraM source revisions and checkpoint SHA-256 verified unchanged;
  NeuroBOLT source revision verified. Atlas assets total 3,975,620 bytes.
- **Acquisition readiness (`P4B_ACQUISITION_READINESS_RECEIPT.json`):** PASS;
  fresh provider HEAD revalidation 436/436 objects unchanged,
  4,808,204,848 bytes, 40 rest sessions/22 participants, projected transfer
  4,812,185,468 bytes ≤6.5GB; private pins/HEAD details under
  `.work/runs/p4-external-validation/acquisition/`; no NATVIEW body objects
  downloaded yet; code/config/allowlist/atlas/checkpoint/reused hashes bound.
- **Next (pre-acquisition):** approved NATVIEW bounded acquisition/qualification under this
  receipt (staged raw objects → verify sizes/local SHA-256 → timing/channel/
  atlas/feature qualification); no GPU job yet.

## P4-B1 Bounded NATVIEW Acquisition and Qualification — BLOCKED (2026-12-18)

- **Status:** acquisition complete; pre-outcome qualification
  **BLOCKED_ELIGIBILITY_GATE — STOP REQUIRED**. No GPU job, target/feature
  extraction, role assignment/fitting, prediction or external outcome score.
- **Acquisition:** readiness receipt PASS (SHA `2ad9fbe…`) bound allowlist/
  environment/atlas/checkpoints/scripts; fetched 436/436 allowlisted NATVIEW
  objects (40 rest sessions/22 participants) = 4,808,204,848 decimal bytes in
  33.3 s wall, 0 failed/extra/missing; private local SHA-256 manifest;
  public-safe `P4B_ACQUISITION_RECEIPT.json`. Projected transfer incl. atlas
  assets 4,812,185,468 bytes (<6.5 GB; remaining 1,687,814,532). Private root
  4,868,410,807 bytes (<25 GB). No checkpoints/GPU.
- **Qualification (`p4b_qualify.py`, `P4B_B1_QUALIFICATION_RECEIPT.json`):**
  - 26-channel mapping: **0/40 sessions complete; 0/22 participants eligible**.
    FT9/FT10 absent in all 40 preprocessed sessions (official BrainCap montage
    has no FT9/FT10); additional bad-channel omissions in 25/40 sessions;
    processed channels 45–61. Missing-required count histogram: 2 (15),
    3 (10), 4 (7), 5 (3), 6 (2), 9 (1), 10 (2).
  - Provider metadata: 40/40 channels.tsv units `uV` and 250 Hz,
    `eeg.json` 250 Hz, `.set` srate 250.0; durations 414.7–860.4 s. 250→200
    Hz resampling / feature extraction not executed due to stop.
  - Timing/BOLD/motion: 40/40 BOLD `(61,73,61,288)`, zooms `(3,3,3,2.1)`,
    identical expected MNI 3mm affine; 40/40 motion 288×6 finite; 39/40
    sessions have trigger sidecars (paired identical hashes; 39/39 have 288
    scanner-trigger clusters), 37/40 timing valid. Failures: 1 missing
    sidecars, 1 session with 550 R128 urevent markers/288 unique latencies,
    1 raw-trigger clock residual 0.488 s >0.05 s tolerance. C0 retained
    (288 BOLD volumes = 288 triggers = 288 R128 where valid); C5 extra drop
    not reconcilable and not applied; residual C0/C5 provenance ambiguity
    recorded. Not selected by outcomes.
  - Contiguous frames: max boundary-free 16-s-history run histogram 6–216;
    only 3/40 sessions ≥120 frames (122,124,216), only 2/37 timing-valid
    sessions ≥120 (122,124); 216-frame run is duplicate-marker timing-invalid.
  - Atlas/masker/BOLD/motion: pinned DiFuMo-64 2mm labels/order digest match
    release ROI order; synthetic `NiftiMapsMasker` smoke PASS; BOLD/motion
    checks pass 40/40; target extraction not executed.
  - **Gate:** 0 eligible participants < minimum 20 (≥10 eval) → stop without
    channel substitution/imputation/threshold lowering/concatenation/cohort
    fallback. Public report `P4B_TECHNICAL_QUALIFICATION_REPORT.md`; resource
    ledger updated (CPU conservative 0.166 core-h of 24, GPU 0 h, transfer
    remaining 1,687,814,532 B).
- **Next:** stop and await reviewer decision on a separate protocol
  amendment; do not start P4-B2/P4-B3 or substitute datasets.

## P4-R Independent Qualification Audit and External Feasibility Recovery (2026-12-18)

- **Status:** COMPLETE (CPU-only metadata/header/event/boundary/trigger/hash
  audit; no new transfer, GPU, target/feature extraction, role assignment,
  fitting or outcome scoring). Original P4-B1 `BLOCKED_ELIGIBILITY_GATE`
  code/receipt preserved unchanged. Public artifacts under
  `pilot/transfer/p4/recovery/`; private diagnostics/source copies/logs under
  `.work/runs/p4-external-validation/recovery/`.
- **Independent verification:** 11/11 synthetic regression tests PASS
  (boundary restoration/crop, inconsistent duration, half-sample geometry,
  missing/duplicate trigger, invalid boundary durations, trigger offset/
  tolerance/clusters, inclusive endpoint/edges, fragmented allocation/nesting/
  AR(1), channel order fixture, manifest tamper). Production audit exit 0,
  wall 16.37 s, CPU 15.97 s, RSS 747,896 KB; final production log/time private;
  public JSON script SHA `462d4991…`. Independent raw SHA-256 436/436 match,
  total 4,808,204,848 B; `.set`/TSV order 40/40, units uV/250 Hz 40/40; BOLD/
  motion metadata 40/40.
- **Material P4-B1 findings:** boundary residual recorded only/not enforced
  and official EEGLAB shift condition differs from `b<t` -> old-logic
  reproduced37/40 but corrected strict timing **3/40 sessions (3/22
  participants)**; residual range median1,345.5 samples/max20,055. C0
  count-consistent38/40 all-count sessions but **not established**; fail-open
  boundary duration skip (actual only 18 New Segment NaN at start; 0 other
  invalid; 1,377 removal boundaries); endpoint/resampling/preprocessing-edge
  omission; no raw content SHA check; TSV-only channel check; session-vs-
  participant check label. Original B1 verdict unaffected/still blocked.
- **Montage feasibility:** official cap61 EEG positions has no FT9/FT10;
  frozen26 0/40 sessions/0/22 participants. Standard10–20 19-channel: 15/40
  sessions, **12/22 participants any complete single run** (15/22 union-only
  across sessions; lex-first ses1=10,ses2=2); 19+Oz same 12/22; missing session
  counts Cz10,T8 9,Fz6,O2 5,... Official CBraMod no channel-identity embedding
  (CrissCross + channel-axis positional conv(200,1,19,7)), variable channel
  count mechanically accepted; LaBraM pos_embed(1,129,200), standard_1020
  len136, candidate indices max83≤128, input_chans identity/order semantics;
  reduced montage requires fresh feature extraction, cannot convert pooled
  26ch features.
- **Temporal support (exact16s inclusive3201@200Hz via MNE mapping):**
  required preprocessing-edge margin=3.3s FIR half-length+0.05s timing+
  0.008s rounding=3.358s. All40 conditioned on boundary cuts: base total≥120
  30/40, longest≥120 3/40; preproc total≥120 20/40, longest≥120 2/40. Strict
  timing3: base valid_total [186,205,254], longest [37,59,122] (1/3≥120);
  preproc valid_total [159,174,243], longest [34,55,118] (**0/3 contiguous
  ≥120**). Design B deterministic outcome-blind Hamilton/centered support120
  + nested40 quantile slice specified/tested; diagnostic fragmentation support
  spans mean9.43 blocks/base(7.45 preproc), adjacent fraction0.929/0.946,
  max gap mean32.5/38.3, illustrative AR(1) n_eff mean68.1/34.7 vs120 at
  ρ0.3/0.6 (not empirical; no target read); equal frames not equal independent
  information. Joint: montage19+strict timing1/22; +fragmented120 1/22 all
  margins; +contiguous120 0/22; verdict **INFEASIBLE_UNDER_FROZEN_ELIGIBILITY**;
  min20 eligible/10 eval not met.
- **B360 bridge preserved:** armA I=-0.03875 10/12 neg; C-fixed I=-0.00516
  8/12 neg; mean ranking reversal selected-alpha only; 36/192 upper-boundary
  alpha; no new Ridge sweep. C-fixed absolute df 14.4@B1440 vs3.6@B360, so
  bridge does not isolate causal supervision-budget effect. Recommendation:
  no revised NATVIEW execution; only separately authorized alternative-cohort
  P4-S0 pre-outcome qualification (candidate ds006040; new caps/access/version
  pin; not started; no automatic substitution). P4-R CPU conservative <0.05
  core-h of 2 additional (cumulative P4 conservative≈0.216/24); GPU0/
  transfer0/checkpoints0.
- **Next:** stop after P4-R; await reviewer decision on P4-S0 or other
  separately specified protocol; do not execute revised experiments or data
  substitution.

## D1 Current State (2026-12-15)
- **Frozen protocol/config:** `pilot/transfer/d1/D1_FROZEN_PROTOCOL.md`, `D1_CONFIG.json`, `D1_SOURCE_MAP.md`, `D1_TRAINING_RECIPE_AUDIT.md`, `D1_REPAIR_LEDGER.md`, `D1_RESOURCE_PROFILE.md`.
- **Arms:** B0 band power Ridge; B1 frozen pooled pretrained CBraMod Ridge; B2 frozen pooled random12345 CBraMod Ridge; U1 official-source UnEBOLT joint-64; C1/C2 frozen native-token pretrained/random CBraMod + matched linear head; C3/C4 full fine-tune / architecture-matched scratch CBraMod.
- **Frozen folds/support:** training-only 12 participants/15 scans; 4 participant-grouped outer folds; deterministic 3 participant-grouped inner folds per outer fit; support frames 33–533 inclusive (501 frames × 64 ROIs); targets release-direct; no development/locked-test access. Seed policy: inner selection 12345; outer seeds 12345 and 23456; C2 uses `random12345` for seed12345 and `random23456` for seed23456; C1 always pretrained; C4 random init follows outer seed.
- **Private namespace:** `.work/runs/d1-supervised-diagnosis/` (waveform cache, token caches for 3 models, fidelity partials, logs, results, future checkpoints).
- **Classical B0/B1/B2:** complete and independently replayed (3/3 archive checks passed after R12 replay fix). OOF participant-macro NMSE: B0 `0.9297152687`, B1 `0.9296060585`, B2 `0.9578044251`; B1 vs B2 relative G `+0.02944` (10/12 participants, strong-positive screen true; historical T1-consistent).
- **D1-A fidelity:** job `15401380` COMPLETED exit 0 (68 s, 8 CPU/32G/1 A6000, MaxRSS 2.78 GiB); all checks pass. Readiness receipt binds 16 code/config/sbatch files, cache manifests, checkpoint hashes, folds, and dependency versions. Code/config changes invalidate the receipt.
- **Token extraction:** job `15401353` COMPLETED (197 s, 3 models × 15 scans × 501 × 26×16×200).
- **Current queue/scientific status:** D1-B jobs submitted 2026-12-15T23:01:54 (cluster time) and pending GPU priority: `15401391` C3, `15401392` C4, `15401393` C1, `15401394` C2, `15401395` U1. Cluster audit at ~23:50 showed 120 configured A6000 GPUs, 4 unavailable on drained `gpu0077`, 115/116 usable allocated, 1 nominal free on `gpu0063`, and 81 pending `batch_gpu` jobs with higher-priority jobs ahead of ours (priority 36348 vs 40991/36869). Our QOS allows max 2 A6000 and currently has 0 running; wait is resource/priority contention, not QOS rejection. Logs are under `.work/runs/d1-supervised-diagnosis/logs/` with names `neural-<ARM>-<jobid>.log` / `u1-<jobid>.log`. Do not cancel unrelated jobs `15399117`/`15400913`.

## Completed D0 Tasks & Deliverables
All public-safe deliverables under `pilot/transfer/`:

1. `DIAGNOSIS_ROUND2_LITERATURE_REVIEW.md` — 14/14 candidate references verified as peer-reviewed + official public code (with caveats), 9 additional approved peer-reviewed+code papers, 12 context/novelty-threat entries, themes A–F, novelty implications, verification gaps.
2. `DIAGNOSIS_HISTORICAL_EVIDENCE_MATRIX.md` — chronological experiment matrix, competing failure explanations A–H with 8 required fields each, underfit/overfit/domain-shift distinctions, corrections/invalidations, provenance summary.
3. `DIAGNOSIS_TRAINING_RECIPE_AUDIT.md` — recovered recipes for NeuroBOLT/UnEBOLT/CBraMod/LaBraM, official-vs-actual deviation table, smoke-vs-scientific determination, convergence/gradient evidence, full-12 joint-64 gate = **ABSENT/unstarted**, proposed diagnostic controls.
4. `DIAGNOSIS_T1_REGULARIZATION_AUDIT.md` — exploratory retrospective audit: alpha/gamma selection, feature-space structure, prediction quality, exact F1 vs F5 NMSE-vs-r decomposition.
5. `DIAGNOSIS_RESEARCH_GAP_MATRIX.md` — gap map G1–G9 and assessment/ranking of Directions A–D.
6. `DIAGNOSIS_PROPOSED_RESEARCH_PLAN.md` — refined D1–D4 roadmap, minimal experimental matrix, controls, data/compute, verification gates/stopping criteria, explicit D1 GO recommendation.
7. `DIAGNOSIS_SOURCE_MANIFEST.json` — verified literature metadata/revisions/URLs, repository state, artifact references, D0 implementation/runtime, verification status.
8. `DIAGNOSIS_VERIFICATION_REPORT.md` — fresh verification commands/results, synchronization blocker, limitations.
9. `pilot/transfer/d0_diagnosis/t1_regularization_audit.py`, `verify_d0_diagnostics.py` — standalone diagnostic and invariant-verification code (does not modify `pilot/transfer/t1/`).
10. `TRANSFER_PROGRESS.md` — this recovery log.

Private D0 outputs (not committed): `.work/runs/t1-transfer/diagnosis-round2/t1_{selection,prediction,feature}_diagnostics.json`, `feature_diag.log`, `d0_verification_log.txt`; scratch recovery reports under `.work/runs/t1-transfer/diagnosis-round2/scratch/`.

## T1-E Prior Completed Work (preserved, not rerun)
- T1-E training-partition target-processing sensitivity experiment complete/verified: 4 outer folds, 12 participants, 15 scans, 8 families, 4 operators, 501 common frames × 64 ROIs; independent archive replay PASS (2e-10); 41-test suite and gates passed; `128.67/140.0` CPU-h reserved ledger, actual consumed ~60.15 CPU-h, 0 GPU-h, ~584 MiB private output.
- T1 results: primary DID `+0.012329` (bootstrap `[+0.000659,+0.026101]`) FAIL `.02`; F7 vs F1 Q0 `G=-0.94%` (5/12) and Q0.05 `-1.94%` (3/12) FAIL; direct vs native-then-filter `G=-1.87%` to `-3.97%` all FAIL; timing controls collapse NMSE to `1.03–1.14`. Direction RETIRED.

## Main D0 Findings
- **T1 archives/arithmetic verified:** D0 recomputation matches published `summary.json` NMSE within `4.44e-16` and Pearson r within `1.67e-16`; all 128 selection curves replay exactly; all four fold SHA-256 match.
- **T1 regularization:** selected alphas are interior (`1/10/100`; never `1e-7/1e3`), single-family curves moderately sharp; banded-ridge global `(gamma, alpha)` selection is very flat/unstable (`5–44/704` candidates within 1%; best-to-second gap `≤0.090%`); F3 selected `gamma≈[1,0]` in every fold/operator and reproduces F1 predictions to `1.7e-14`; F7/F8 band power dominates, covariance near zero, pretrained/random block weights unstable across folds; gamma grid has no exact zeros.
- **T1 prediction quality:** heavy shrinkage (prediction variance 2–7% of target; sd ratio .13–.26; calibration slopes >1; held-out R² .0085–.0721); F1/F5 near-identical NMSE but r difference explained exactly by shrinkage/covariance/bias² compensation (`ΔMSE = ΔVar(p) − 2ΔCov + ΔBias²`, identity verified `<1e-16`; F5 lower r in 63/64 ROIs at Q0 but lower per-ROI bias²).
- **Feature structure:** band power extremely low-rank (PR ~7.3 of 520 dims); all blocks far below nominal rank; pretrained CBraMod raw feature amplitude tiny (~0.183 total variance vs 310 band power), standardized to unit variance; ~18% of pretrained CBraMod feature variance linearly predictable OOF from conventional features; band power/covariance share a strong low-rank subspace.
- **Historical training audit:** full-12 joint-64 supervised reference **never run**; NeuroBOLT/LaBraM ICME supervised runs are 4-epoch/568-update smokes with custom wrappers; NeuroBOLT 4-person bridge (30 ep), UnEBOLT 4-person bridge (20 ep), CBraMod C2–C4 (50 ep) are scientifically trained partial 4-person bridges with documented deviations; NeuroBOLT 12-person scaling is scalar Thalamus only (`.277→.334`, confounded/single-seed); CBraMod C3/C4 overfit after epochs 5/3; historical per-run tensor fingerprints/ctx16 cache/ISRUC raw provenance remain gaps.
- **Literature:** frozen linear EEG-FM probing is widely weak; adaptation/head design/subject calibration/privileged distillation are active but generic claims preempted; no verified peer-reviewed+code study settles EEG→BOLD native-token vs pooled readout, adaptation×paired-data regime, or shared/private BOLD variance decomposition; 2026 preprints/benchmarks (UniEFS, NVCode, NeuroSync-Bench, NEST, Band2Net, FRIST) are moving-fast novelty threats.
- **Recommendation:** Direction A refined primary; ICME 2027 target; ICML 2027 only if a generalizable quantitative regime principle is established and independently validated; D1 GO only after authorization/fidelity gates.

## Verification Evidence
- `py_compile` passed on both D0 scripts.
- `verify_d0_diagnostics.py` fresh run: `D0 verification checks: 174`, `Failures: 0`; `banded best-to-second gap max: 0.0009033399891554903`; replay diffs `normalized_mse 4.44e-16`, `pearson_r 1.67e-16`.
- Manifest JSON valid: 14 primary approved literature entries, 9 additional approved, 12 novelty-threat entries.
- Full details in `DIAGNOSIS_VERIFICATION_REPORT.md`.

## Remaining Uncertainties
- Whether the fixed 12-participant joint-64 task is learnable to materially higher skill by a properly trained supervised model (full reference absent).
- How much of the low R² is irreducible BOLD uncertainty vs readout/training/representation limitation vs preprocessing/scale; justified noise-ceiling/confound analysis not yet possible from existing artifacts alone.
- Whether native-token/nonlinear/limited/LP-FT adaptation beats matched band power/scratch under fair tuning.
- Whether harmonization/scale changes alter full-12 conclusions; whether 4→12 scalar improvement reflects sample size or confound.
- Independent-cohort (e.g., NATVIEW) availability/governance/overlap; exact supervised model priority and environment compatibility approvals.
- Literature repository runtime executability and PDF-only hyperparameter details remain unverified; novelty landscape may change rapidly.

## Current Blockers
- **GitHub push:** resolved; repository-local credential cache now works non-interactively. `git fetch origin`, `git ls-remote origin`, and non-interactive push succeeded; local HEAD equals `origin/codex/t0-transfer` and PR #3 head (`0d8a911...`). `main` is intentionally not advanced; all D0/D1-A artifacts are on PR #3's branch.
- **GPU queue contention:** D1-B jobs wait pending for A6000 resources; account QOS allows at most two concurrent A6000 jobs, so C3/C4 launch first and remaining arms wait for released slots. Cluster is effectively full (115/116 usable A6000 allocated, long-running jobs plus higher-priority pending jobs); no bypass attempted.
- **D1-B not yet executed:** results/execution/scientific-decision reports and final verification are outstanding; do not infer efficacy from D1-A fidelity.
- **Old D0 blocker resolved:** D1 is now authorized; D2–D4 remain unauthorized and must not be executed automatically.
- **P4-B1 eligibility gate BLOCKED (2026-12-18):** NATVIEW acquisition/qualification complete but 0 eligible participants (frozen 26-channel mapping missing FT9/FT10 in all 40 sessions; only 2/37 timing-valid sessions reach 120 contiguous frames) vs required 20 eligible/≥10 evaluation. Stop required; P4-B2/P4-B3 not authorized/started pending reviewer protocol decision.
- **P4-R audit complete (2026-12-18):** independent CPU-only audit preserved B1 original verdict; strict timing3/40 sessions, montage19 12/22 participants, joint≤1; verdict INFEASIBLE_UNDER_FROZEN_ELIGIBILITY; recommended next protocol is separately authorized alternative-cohort P4-S0 qualification only. Stop after P4-R.

## Exact Next Action
1. **P5-B1 complete — STOP after P5-B1 and its independent verification.** Read `CURRENT_STAGE.md`, `PROJECT_SCOPE.md` and `docs/CROSS_PROJECT_BOUNDARY.md` before any future task. P4-S0 accepted NO-GO, P4-B1 original blocked verdict, P4-R `INFEASIBLE_UNDER_FROZEN_ELIGIBILITY`, P5-B0/P5-B0-R/P5-B0-Q completed phases and P5-B1 bounded one-shot confirmation (frozen classification `INTERNAL_HELD_OUT_DIRECTIONAL_CONFIRMATION_BOUNDED`, locked-test partition **EXPOSED**) remain preserved; no further locked-test/development access, P5-B1 rerun/additional locked-test analysis, external validation, rescue, new checkpoints/refits or manuscript-driven model changes are authorized without separate explicit reviewer authorization.
2. **P5-A recommendation:** await separate explicit reviewer authorization for proposed P5-B bounded one-shot locked-test internal confirmation (5 locked-test participants/8 scans only; exact caps/conditions in `pilot/transfer/p5/`), or another specified protocol. Do not acquire ds006040/ds003768 data, open sealed ACM participants, access locked/development NeuroBOLT data, execute features/roles/fits/outcomes, run GPU/Slurm or modify ACM MM/NATVIEW artifacts automatically.
3. Historical D1/D0/T1/ICME/ICML entries below are preserved context only; do not start unrelated historical work automatically. Pass P1–P4-B0/R/P5-A artifacts and verification receipts remain intact.

## Recovery Instructions for a Fresh Agent
- Read `CURRENT_STAGE.md`, `PROJECT_SCOPE.md`, `docs/CROSS_PROJECT_BOUNDARY.md`, `AGENTS.md`, `pilot/SELF_AUDIT_PROTOCOL.md`, `pilot/BASELINE_FIDELITY_GATE.md`, the three installed skills under `.agents/skills/`, `docs/EVIDENCE_REGISTRY.md`, `docs/RESEARCH_HISTORY.md`, `docs/SCRIPT_REGISTRY.md`, `docs/LEGACY_INDEX.md`, `README.md`, `MEMORY.md`, then this file. Treat `FAST_TRACK.md`, `PROJECT_PLAN.md`, `pilot/ICME_*`, `pilot/ICML_*` and old plans as historical instructions, not authority.
- Verify current state with read-only Git commands; do not reset/force-push/discard local commits or modify ACM MM worktree `.work/acmmm-mm11`. No experiment/GPU/data/feature/fit/outcome execution is authorized by R0.
- Historical evidence/private roots referenced below are preserved; do not modify, rerun or delete them. P5-A preparation/read-only audit completed under `pilot/transfer/p5/` (`P5A_SCIENTIFIC_DECISION.md`) with P4-S0 **NO-GO** preserved; stop and await separate P5-B authorization.
- Keep private data/IDs/raw predictions/credentials/checkpoints out of commits; stop on authorization conflicts.


## P7-R0 — External replication feasibility recovery and technical audit (2026-12-21; COMPLETE; STOP)

- Verified starting HEAD `f9c0bbe968837a76087ec8e63500b41039236ed5` on `codex/t0-transfer` (PR #3), clean worktree, local/remote matched. P6-D-A accepted complete/independently verified; P7-A1a `TECHNICAL_NO_GO` preserved.
- Scope executed: source-driven forensic audit (MNE 1.13.2 official source + synthetic probes; no private payload), refreshed dataset search across OpenNeuro/NEMAR/OSF/Zenodo/Figshare/EBRAINS/Mendeley/INDI/primary papers, Design A/B/C feasibility comparison, statistical/power/attrition/ESS recomputation, protocol preparation and independent verification.
- Deliverables: all eight required files + `P7R0_SYNTHETIC_AUDIT_RESULTS.json`, `p7r0_synthetic_audit.py`, `p7r0_verify.py` under `pilot/transfer/p7/p7r0/`; governance/registries updated; independent verifier PASS 166 checks/0 failures.
- Key outcome: historical NO-GO preserved; technical audit explains BCG metric/domain/comparability and support-arithmetic defects and classifies blockers; refreshed candidates rank EBRAINS Charite 50 (10.25493/rsfp-ps6, access/DUA gate) and ATR CWL 39 (atr-EfP-2025, application/noncommercial gate) as metadata exact B1440/N3 candidates, MULTI-CLARID ds005795 (CC0 direct, B720/B360 reduced-budget) and ds003768 (remediation-only) next.
- Recommendation: exactly one primary next action Option 2 — proceed to a different dataset's technical qualification (proposed separately authorizable P7-A2 Charite 50, NOT AUTHORIZED); STOP after P7-R0; no external acquisition/replication/model extraction/fitting/GPU/shared-env/ACM MM changes.


## P7-A2-P — Charité external replication preparation (2026-12-21; COMPLETE; STOP)

- Starting HEAD `b98b2d03cd1c953f1fcbe4be7838a8cb2037b670`; P7-R0 accepted; P7-A2-P completed public-source access/independence audit, source/implementation audit, prospective preprocessing protocol + synthetic fixtures, synthetic qualification, statistical design/OC simulations, frozen proposed pilot config, resource/acquisition plan, independent verification PASS 252 checks/0 failures, decision `P7A2P_NOT_READY_FOR_PILOT_REVIEW_ACCESS_METHODOLOGY_RESOURCE_BLOCKERS`.
- Readiness: access BLOCKED_ON_RESEARCHER_ACTION (EBRAINS restricted access/DUA/request/selective download/exposure/CC BY-SA); methodology BLOCKED (gradient AAS (4,4) TR1.94 alpha amplification 1.15–1.21 vs symmetric 0.95–1.05; dev-only (8,8) remedy requires versioned protocol + fresh held-out; BCG only ssp_rank2 passes 7/7 with overlap retention .754 risk; no CWL); implementation PASS synthetic harness; statistics PASS_WITH_DOCUMENTED_LIMITATIONS (exact-t Holm audit; complete rule; conditional core; attrition 47; observation vs duration matched; thresholds not weakened); resources BLOCKED/UNVERIFIED (fMRIPrep 23.0.1 digest/size public metadata only; no container download; original 40GB/150 CPU-h not assumed sufficient; FreeSurfer license/SDC/STC/dummy unresolved; revised caps need approval).
- Deliverables/scripts under `pilot/transfer/p7/p7a2p/`; no payload/private historical data/container/GPU/checkpoint/model fitting/outcome access; STOP after P7-A2-P; P7-A2-E and external replication remain NOT AUTHORIZED.


## P7-A2-R — Gradient AAS remediation & verification closeout (2026-12-21; COMPLETE; STOP)

- Base HEAD `8889d44`; resumed verification/closeout only; frozen hashes verified; no held-out rerun/new fixtures/results changes.
- Gradient-only Protocol V2 AAS `(32,32)` **A. METHODOLOGY_SYNTHETICALLY_QUALIFIED** (standard full neural suite 7/7 + native subset 1/1 + fresh frequency check; historical `(4,4)` fails 9/10 gating records). Combined AAS+`ssp_rank2` BCG neural preservation **D/INSUFFICIENT_EVIDENCE** due data-dependent projector refitting confounding paired difference; combined artifact/QRS/BCG suppression gates valid/pass. 10/10 frozen records breakdown disclosed (7 full + 1 native subset + 1 combined partial/confounded + 1 combined overlap artifact-only). Stress limits preserved: TR-harmonic null space (α NB .0313), severe nonstationarity temporal .2285>.20, overlap α power .5803/slope .7621 (V2 power adverse flag true, historical slope .75 borderline/false), synthetic-to-real unresolved.
- Support updated: `(32,32)` edge loss 64 TR, history 9, V661 max 588/minV574/slack87; duration-matched S_dm560 minV633/slack28. Independent verifier `P7A2R_VERIFICATION_RECEIPT.json`: 697 checks, 1 substantive projector-isolation failure, integrity/recomputation passed; public-safety clean. Revised decision `P7A2R_METHODOLOGY_PARTIALLY_QUALIFIED_COMBINED_BCG_INSUFFICIENT_EVIDENCE_TECHNICAL_PILOT_NOT_READY`; EBRAINS access/license/exposure/FreeSurfer/resources blockers unchanged; P7-A2-E NOT READY/NOT AUTHORIZED; STOP after P7-A2-R.

## ICME-R0 — Reviewer-concern and multi-dataset readiness audit (2026-12-21; COMPLETE; STOP)

- Starting verified HEAD `d27ff9d96bec94ab5c5f134a6ad65284c7218012` on `codex/t0-transfer` (PR #3), clean worktree, local/remote/PR #3 matched; preserved all historical decisions/exposure/frozen artifacts.
- Scope: read-only asset inventory; 13-item reviewer checklist; independent reconstruction of P3/P5/P6 headline metrics from committed public-safe JSON artifacts (signs, denominators/denominator structure, participant counts, aggregation, 26-ch vs 19-ch montage separation, uncertainty); multi-dataset feasibility arithmetic for NeuroBOLT reference, MULTI-CLARID ds005795, ds003768, Charité EBRAINS 50, ATR CWL 39 plus NATVIEW exclusion and ds006040 exposure constraints under B360/B720/B1440 × N3/N6/N9; resource estimates; MULTI-CLARID technical prerequisites; independent verifier/receipt.
- Deliverables under `pilot/transfer/icme_r0/`: `ASSET_INVENTORY.md`, `REVIEWER_CHECKLIST.md`, `VERIFIED_EVIDENCE_TABLE.csv`, `DATASET_FEASIBILITY_MATRIX.csv`, `BUDGET_SUPPORT_ARITHMETIC.md`, `RESOURCE_ESTIMATES.md`, `MULTICLARID_TECHNICAL_PREREQUISITES.md`, `icme_r0_verify.py`, `ICME_R0_VERIFICATION_RECEIPT.json` (205 checks, 0 failures; independent verifier reconstructs arithmetic/metrics/hashes/public-safety).
- Key results: all 13 reviewer concerns mapped; P3/P5/P6 reconstructions verified (P3 32 cells negative I -0.072832..-0.026640; P5 primary -0.02318298 exact sign-flip 1/32 one-sided/2/32 two-sided; P6-B1 10 primary contrasts and amended A1 labels reproduced, 19-ch primary vs bridge26/global/PCA separate; P6-C 8 cells |J|<0.01; P6-D-A orientation 30/30 primary+40/40 random with one genuine M1|C|B720 Pearson disagreement). Support recomputed with actual correction windows: Protocol V2 AAS `(32,32)` edge=64 for raw EEG, distributed preprocessed MULTI-CLARID edge=0, historical `(4,4)` reference only. Key recomputations: Charité max588/minV574/slack87; MULTI-CLARID preprocessed max292 (B720 N3 fit, B360 fit, B1440 N3/S501 fail), raw+AAS max228 (B1440 N6/B720 N3 fail short12); ds003768 AAS max214 (B1440 N6/B720 N3 fail short26; pilot 115/0/238 NO_GO preserved); ATR Prisma max610 (all/S501 fit, duration-matched 1008 s fail), Verio max151 (B1440 N9 fail short9); ds006040 max118 (B1440 N9/B720 N6/B360 N3 fail; NO-GO/16-of-28 exposed); NATVIEW excluded 0/22.
- Asset/resource findings: NeuroBOLT shared release 28 GB (22/29 total; 12/15 training usable; dev CLOSED, locked-test EXPOSED); ds003768 pilot 1.3 GB exposed; NATVIEW 4.6 GB excluded; LEMON 991 MB EEG-only; `.work/runs` ~72 GB; `.work/env` ~13 GB; checkpoints CBraMod/LaBraM/UBM/Brain-OF present, F3/F4 blocked; fMRIPrep/FSL/ANTs/FreeSurfer absent, FreeSurfer license absent/unreadable; group storage ~95% quota. CPU-only; verifier ~0.5 CPU-s/~90 MB RSS; conservative total <1 CPU-h; 0 GPU/downloads/payload/outcomes/fitting/checkpoints; new storage <1 MB.
- Decision/readiness: `ICME_R0_AUDIT_COMPLETE_STOP`; MULTI-CLARID metadata-feasible reduced-budget/reduced-support distributed-preprocessed candidate only (eligibility UNVERIFIED, no payload); Charité access/DUA pending; ATR application/noncommercial pending; no external validation result. STOP after ICME-R0; no payload/preprocessing/container/GPU/checkpoints/model fitting/scoring/external replication or automatic progression authorized.

## ICME-R2A — MULTI-CLARID three-participant bounded acquisition and technical qualification (2026-12-22; COMPLETE; STOP)

- Starting verified base HEAD `7d054f9ee8f9c8b30a44d6f30e5c73b38551dad2` on `codex/t0-transfer` (PR #3), clean worktree; ICME-R0 accepted complete/verified; historical decisions/exposure/frozen artifacts preserved.
- Task 1 freeze before acquisition: OpenNeuro ds005795 1.0.0 snapshot hexsha `a225eb46…`, CC0, 670-object tree/S3 path match (size discrepancy 6,887,944,978 vs 6,902,188,541 B recorded); 34/34 rest EEG+BOLD metadata available, no fieldmaps (0/670); distributed author BrainVision Analyzer 2.3 preprocessed EEG provenance; metadata-only deterministic selection (`SHA-256('icme-r2a-pilot|20261222|'+participant_id)` first 3 → anonymized pilot_A/B/C; technical-pilot exposed permanently ineligible untouched evaluation); private isolated root label `icme-r2a-multiclarid` outside Git; 60-object allowlist frozen with expected annex/raw checksums; synthetic fixtures/tests passed 43/0 before any payload.
- Task 2 bounded acquisition: `icme_r2a_acquire.py` downloaded only frozen allowlist from official OpenNeuro S3; **60/60 objects, 387,783,761 B**, size/SHA-256/MD5/ETag verified, no extra/missing/learning-task/other-participant/raw-request/fmap objects; public-safe acquisition receipt PASS.
- Task 3 qualification (`icme_r2a_qualify.py` + versioned lib v3): all pilots 500 Hz/600 s/72 ch, exact P6 19-ch mapping, units/QC clean (no nonfinite/flatline/clipping required-19), 300 Scanner events with vmrk+MNE-annotation exact positions, 0 jitter/0 drift, H0 count-consistent 300-volume alignment, 500→200 Hz resampling (mapping residual 0 ms), 292 finite 16-s windows with 4 ordered bins, BOLD/anatomical headers PASS. **pilot_A `TECHNICAL_NO_GO`**: 2 direct frame-RMS outliers → 12 HRF-contaminated frames; total valid 264, longest contiguous 159 [8,166]; B720 FAIL, B360 PASS. **pilot_B/C `TECHNICAL_BLOCKED`**: 292/292 contiguous [8,299], B720/B360 PASS but EEG reference Unknown/empty header refs, documentation-silent dummy-volume provenance, and author preprocessing exact artifact-correction parameters undocumented block automatic PASS. fMRI prerequisites BLOCKED/not executed: BOLD 80×80×37×300, 37 valid SliceTiming, TR2.0, T1w/PDw headers present, no fieldmaps, no fMRIPrep/FSL/ANTs/FreeSurfer/license/container, no BOLD signal/ROI work. Physio TSV structurally inconsistent all pilots (embedded headers/3 segments/duplicate segment/~99.2 Hz vs 496 Hz sidecar) reported fail-closed/not repaired; ECG/CWL/gradient diagnostics descriptive only.
- Implementation repairs: attempts 1–2 failed on Unicode micro-unit glyph/embedded physio header/generic physio parse; versioned lib v2/v3 corrected with preserve of frozen v1/config/synthetic/preaccess; repair regression tests 12/0; failed attempts preserved privately/counted; no threshold/methodology change.
- Task 4 independent verification: `icme_r2a_independent_verify.py` / `ICME_R2A_INDEPENDENT_VERIFICATION_RECEIPT.json` **106 checks, 0 failures**; recomputes integrity/event mapping/resampling/channel QC/windows/support/gates/diagnostics/public-safety/caps. Resources within caps: payload 387,783,761 B ≤2 GB; private apparent 388,804,121 B (470 MB block) ≤8 GB; metadata ~0.6 MB ≤500 MB; CPU ~47.6 script CPU-s (<0.5 CPU-h conservative) ≤12 CPU-h; 1 core; max RSS ~1.10 GB ≤32 GB; GPU/containers/checkpoints/fitting/scoring/outcomes 0. Decision `ICME_R2A_TECHNICAL_QUALIFICATION_COMPLETE_PILOTS_NOT_COHORT_QUALIFIED`; three pilots do not establish cohort-wide eligibility; no external validation; STOP after ICME-R2A; no cohort expansion/fMRI preprocessing/replication/model/GPU/container/checkpoint/outcome work authorized.

## ICME-R2B-R4 progress (2026-12-21; in progress)

Task 0 freeze complete; E4 synthetic 49/0 + qualification 178/0 PASS; E1/E2/E3/E6 verified; E4 production/replay and E5/E7 pending. All prior stage boundaries preserved. Machine-readable progress: `pilot/transfer/icme_internal/TASK_PROGRESS.json`.

## ICME-R2B-R4 final status (2026-12-21)

E1–E7 complete and independently verified (final receipt 137/0); E4 replay 16739/0; E1/E2/E3/E5/E6 verified; figures/tables/reports/ledger/checklist/claim matrix written under `pilot/transfer/icme_internal/`. Failed attempts privately preserved/counted. STOP after E1–E7; all historical external blockers preserved.

## ICME-R5 complete (2026-12-21; STOP)

Adversarial audit/reporting repair complete and independently verified (93/0) under `pilot/transfer/icme_r5/`; frozen `icme_internal/` originals preserved unchanged; E6 metric agreement and E2 closure reporting corrected additively; primary-interaction robustness, E4 adversarial audit (six B−C interactions 5 negative/0 positive/1 inconclusive), error-decomposition audit and final verified claims/results documented; no new fitting/extraction/external access; all prior external blockers preserved. STOP after ICME-R5.

## ICME-R6 complete (2026-12-21; STOP)

R6.1–R6.7 executed/independently verified under `pilot/transfer/icme_r6/`; existing P6-B1/P6-C/P6-D/E4 artifacts and existing P6-C random feature caches only; no external data/new extraction/random init/GPU; frozen originals preserved; repairs/attempts privately preserved/counted. STOP after ICME-R6.

## ICME-R7 complete (2026-12-21; STOP)

Authorized ds002739 OpenNeuro 1.0.0 technical qualification with three aliased pilots under 2 GB selective payload cap: metadata/inventory freeze PASS; synthetic tests 43/0; event alignment PASS (stimulus/response, held-out; tconf anomaly); BOLD 771 volumes/TR2 PASS; released BOLD not MNI-space → ROI extraction blocked/not executed; bounded EEG payload leaves channel mapping/full QC unresolved; duplicate decompressed prefix anomaly; ds002739 PARTIALLY_QUALIFIED. MULTI-CLARID recovery from existing R2A assets remains BLOCKED with original verdicts preserved. NeuroBOLT primary preserved; compatibility matrix complete; failed attempts 5 counted; no new feature extraction/model fitting/BOLD processing/GPU/installs. STOP after ICME-R7.

## ICME-R8 complete (2026-12-21; STOP)

Authorized technical recovery/implementation executed. ds002739 complete exposed-pilot EEG/T1 payload 4.78 GB; full decoded duplicate proof pilot_B/C (quarantine); channel mapping/units unresolved. Task-local SimpleITK 2.5.7 registration 6/6 ds002739, 3/3 MULTI; synthetic 12/0; ROI extraction and independent recompute 9/9 verified. MULTI CAR prospective track qualified; dummy timing unresolved; fieldmap distortion limitation. Readiness per dataset: NeuroBOLT existing only; ds002739 and MULTI-CLARID PARTIALLY_QUALIFIED (0 qualified untouched); no full-cohort acquisition. Failed attempts 25 counted; final independent verifier 81/0 PASS; frozen artifacts preserved. STOP after ICME-R8.


## ICME-R9 complete (2026-12-22; STOP)

Authorized external cohort qualification and preparation executed. Task1 MULTI-CLARID ds005795 v1.0.0 synchronization gate FAILED (byte-identical exported events across modalities/all pilots; identical vmrk scanner positions; BOLD EstimatedAcquisitionDuration 613.893 s vs 600 s; zeroed timestamps; no dummy/discard/offset docs; physio anomaly) → Task2 protocol freeze and Task3 selective cohort preparation SKIPPED; author clarification prepared NOT SENT; expansion stopped; classification NO_GO (0 eligible untouched, 3 exposed pilots, 31 remaining not acquired). Task4 ds003768 existing 3 technical pilots only: fieldmap single EchoNumber-2 magnitude-like no Units/phase/B0 (SDC unusable/not executed); R8-style motion/registration/DiFuMo-64 ROI 3/3 PASS (ROI 286×64 finite, 0 zero-var, independent LS rel 3.66e-6–4.39e-6, coord 0.0); spatial blocker resolved but SDC not; prior BCG ratios 0.5086/0.5801/0.6478, pilot_B required-19 flatline, support 115/0/238 & 228/0/256 failures and TECHNICAL_NO_GO preserved; B360 support-only pilot_C N3/pilot_A N6-N9, pilot_B none, no eligible participant, B360 not authorized; NO_GO. P7-A2-R fixed-projector defect confirmed and corrected estimator fresh-synthetic verified 8/8 (seeds 9101–9104; equivalence ≤3.11e-14 µV; adaptation/neural 0.0033–0.0375; overlap adverse; no real-pilot application). Task5 both datasets NO_GO; predictive experiments cannot proceed; independent verifier 37/0 PASS; failed attempts 3; payload 0 B; private ~2.117 GB; CPU ~1.32 CPU-h; GPU 0; prior frozen artifacts/blockers preserved. STOP after ICME-R9.

## ICME-R9B complete (2026-12-22; STOP)

Authorized ds007216 v1.2.0 CC0 public external qualification/preparation executed. Source audit pinned no newer release, 24 participants/47 sessions, 140 ExperienceSampling runs, exact standard-19/36-channel µV layout, BOLD 96×96×81 TR2/81 slices, T1w/fmap compatibility, P7-A0 anomalies resolved/excluded at run level, selective 17.43 GB cohort (<20 GB). Protocol frozen before signal payload; Amendments V1–V3 repaired raw-comparison neural gate/trigger mapping/QRS detection. Two pilots passed all checks (sync ≤0.8 ms, raw/derivative markers ≤0.5 sample, ref common, gradient 0.027/0.022, cardiac 0.127/0.104, motion/registration/ROI LS, support 300/308 B360+B720; S1 fixation-only 25/24 limitation). Conditional cohort all 24 processed; 2 selected-run failures recovered by predeclared same-participant first fallback runs, 1 participant remained ineligible after fallback (cardiac residual >0.30; final attrition 1/24); B360 eligible 23 (training 10, untouched eval 13, qualified); B720 eligible 17 (training 8, eval 9, not qualified); duplicates0; private eligibility/sealed-eval/allocation manifests. Classification **READY_FOR_EXTERNAL_EXPERIMENTS**; Task5 bounded dataset fallback not triggered; payload 19,302,040,170 B; private 25,208,008,370 B; failed attempts 12; final verifier 51/51 PASS; prior blockers/exposures preserved. STOP after R9B.


## ICME-R10 complete (2026-12-22; STOP)

Prospective external replication on ds007216 executed under `pilot/transfer/icme_r10/` after pre-outcome freeze commit `168fb8e…`. R9B manifest audit PASS (23 eligible = 10 training-core + 13 untouched evaluation; pilots training-core outside eval; B360 only; 10 universes ×12 AG(2,3) draws). Pre-outcome synthetic CPU 26/26 and GPU 25/25 PASS; 322 features for 14 representations verified; independent feature reconstruction exact 0.0; 42-case readout/prediction replay max diff 3e-8; 420 shards/25,200 records (main 15,120; shift30/60 5,040 each). Primary F1-vs-C1 Arm A B360 N3−N9 common-reference NMSE interaction **+0.004487** (95% CI +0.002819..+0.006155, p=7.72e-5, sign-flip p=2.44e-4, 13/13 positive) = **CONTRADICTORY_OPPOSITE_DIRECTION**; absolute validity **INCONCLUSIVE**; C1 baseline **REFERENCE_INCONCLUSIVE** (both references positive significant); F1 pretraining **CONTRADICTORY_OPPOSITE_DIRECTION** (J_G +0.003990, Holm p=0.000132), F2 secondary **SUPPORTED_PRETRAINING_SPECIFIC_ALLOCATION_GAIN** (J_G −0.003411, Holm p=0.010165), overall follows F1 primary. Shift30 null CI includes 0; shift60 negative significant disclosed; nuisance residualized NMSE 1.374; closure relative 2.5e-15 with numerical addendum; independent verifier **PASS 100/100**; payload 0 B; private ~10.364 GB (<30 GB); GPU all jobs <0.20 GPU-h (<12); CPU conservative ~2.7 CPU-h (<150); RAM <3 GB recorded; max 8 workers; 5 preserved attempts including versioned bootstrap-indexing repair 005; 0 new installs/checkpoints. Prior frozen artifacts/exposures/blockers preserved; **STOP after ICME-R10.**
