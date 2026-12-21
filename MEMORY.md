# MEMORY.md — EEG-fMRI Transfer Track (`codex/t0-transfer`)

## 1. Current Objective & Authorization

- **CURRENT STAGE — P6-D-A VERSIONED AMENDMENT A1–A3 AUTHORIZED; Option A accepted after `P6D_BLOCKED_FEASIBILITY_BEFORE_REAL_DATA_EXECUTION`; complete P6-D mechanistic investigation to execute and STOP; P7 unauthorized.** A1 scan-specific transductive_full501 (4,320 scan-specific outer models; each held scan's 501 frames independently fit mean/scale; transform allocated training features and that scan; refit Ridge at frozen Arm A alpha; predict only that scan; preserve scan/participant/draw aggregation; no held-target access in scaling/fitting; transductive/non-deployable). A2 192 allocation-specific UBM alternative-scaler outer models (official per-channel RobustScaler fit on deduplicated union of post-filtering/post-resampling sample indices covered by allocated training windows, separately per source scan, each physical sample once, no overlap duplication/unallocated gaps/held samples; preserve official preprocessing/median-IQR/zero-scale/clip±20/two 8-s halves/channel-position/checkpoint/batch_frames=8/bf16 precision; apply to allocated training and held evaluation windows; preserve readout/scoring contract; distinguish training-only scaler access from full-record preprocessing). A3 recalculated resources: 568,080 UBM support frames, 1,136,160 half-window encodes, 3,490,283,520 B raw allocation-specific feature storage; revised cumulative caps CPU≤24 core-h, A6000 GPU≤3 GPU-h max1 concurrent and jobs≤30 min, new private storage≤20,000,000,000 B, zero downloads/checkpoints/neural training/shared-env edits; all failed attempts/verification counted. Prior P6-D profiling usage CPU 0.048611 core-h/GPU 0.028611 GPU-h counted. Task 0 versioned config/amendment/preaccess freeze/audit/feasibility, synthetic tests, real-data smoke, complete Task 1 diagnostics, amended Task 2 interventions with independent complete-matrix replay, Task 3 synthesis/external proposal/decision/resource ledger/closeout/governance/commit-push; preserve P6-B1/P6-C/historical artifacts, development CLOSED, former locked-test EXPOSED/unavailable, ACM MM isolation, F3/F4 blockers, UBM/Brain-OF limitations, P7-A1a TECHNICAL_NO_GO; STOP after P6-D; P7 NOT AUTHORIZED. Public-safe versioned artifacts under `pilot/transfer/p6/p6d/`.
- **Prior record — P6-D Task 0 feasibility blocked:** (historical; resolved by P6-D-A above) (decision `P6D_BLOCKED_FEASIBILITY_BEFORE_REAL_DATA_EXECUTION`; STOP; P7 unauthorized).** Research prompt accepted `P6C_FULL_COMPLETE_INDEPENDENTLY_VERIFIED` and restored original amended P6-B0/P6-B0-A mechanistic P6-D scope (latest P6-C analysis/documentation-only proposal rejected as insufficient). Task 0 recovered scope/estimands/diagnostics/resource-and-verification requirements and audited official UBM normalization source/preprocessing synthetic parity. Mandatory feasibility verification found: literal 192-allocation UBM alternative per-allocation scaler requires 568,080 support frames =1,136,160 official UBM 8-s half-window encodes; official A6000 synthetic throughput 135.8–143.1 frames/s (batch 8–256; frozen contract batch_frames=8 gives 136.2 frames/s) implies forward-only 66.2–69.5 min (1.10–1.16 GPU-h) before model load/preprocessing/scaler/IO, exceeding authorized A6000 GPU≤1 GPU-h; literal per-allocation feature storage for replay 3,490,283,520 B vs frozen 46,172,160 B single-cache planning line; transductive_full501 multi-scan aggregation contract unresolved (per-scan scaler gives 4,320 refits vs frozen 1,152; one model per allocation requires unspecified aggregation of 4/4/4/3 held scans); UBM allocated-segment sample definition unresolved. Synthetic-only P6-D usage CPU 0.048611/12 core-h, A6000 GPU 0.028611/1 GPU-h, private storage ~10 KB/10 GB; zero real-data P6-D access/preaccess freeze/fits/scoring/intervention execution; no methodology changed. Public-safe Task-0 blocker docs under `pilot/transfer/p6/p6d/` (`P6D_FROZEN_CONFIG.json`, `P6D_SOURCE_IMPLEMENTATION_AUDIT.md`, `P6D_FEASIBILITY_BLOCKER_REPORT.md`, `P6D_FEASIBILITY_RECEIPT.json`, `P6D_FULL_RESOURCE_LEDGER.md`, `P6D_EXTERNAL_REPLICATION_PROPOSAL.md` not issued, `P6D_TASK0_STATUS_RECEIPT.json`). If this blocker is resolved, next requires explicit researcher decision on protocol clarification/reduced UBM/transductive scope and/or increased GPU/storage caps, fresh P6-D preaccess freeze and synthetic/smoke/independent replay gates; until then P6-D execution remains stopped and P7 NOT AUTHORIZED. Preserve P6-B1/P6-C/historical artifacts, development CLOSED, former locked-test EXPOSED/unavailable, ACM MM isolation, F3/F4 blockers, UBM/Brain-OF limitations, P7-A1a TECHNICAL_NO_GO.
- **Prior record — P6-D restored-scope authorization:** (historical; blocked before real-data execution as above) **P6-D RESTORED AMENDED MECHANISTIC INVESTIGATION AUTHORIZED (Tasks 0–3); explicit researcher authorization after accepting `P6C_FULL_COMPLETE_INDEPENDENTLY_VERIFIED`; latest P6-C P6-D proposal (analysis/documentation only) insufficient; original amended P6-B0/P6-B0-A mechanistic scope restored (Task 1 geometry/readout diagnostics on existing caches/artifacts; Task 2 exactly 1,152 transductive_full501 non-deployable fixed-α outer refits + 192 UBM_fullrecord_vs_training_scaler outer refits = 1,344 outer fits; calib64_disjoint removed/no 52-frame substitute; Task 3 descriptive synthesis; separate caps CPU≤12 core-h, A6000 GPU≤1 GPU-h max1 concurrent, new private storage≤10 GB, zero downloads/checkpoints/training/shared-env/ACM MM edits; all failed attempts counted). Fresh P6-D config/pre-access freeze/implementation-and-normalization audit/feasibility verification before real-data access; STOP after P6-D; P7 remains unauthorized; public artifacts under `pilot/transfer/p6/p6d/`; preserve P6-B1/P6-C/historical artifacts, development CLOSED, former locked-test EXPOSED/unavailable, ACM MM isolation, F3/F4 blockers, P7-A1a TECHNICAL_NO_GO.**
- **Prior completed stage — P6-C COMPLETE (Tasks 0–4): decision
  `P6C_FULL_COMPLETE_INDEPENDENTLY_VERIFIED`; STOP after P6-C; P6-D/P7 NOT
  AUTHORIZED.** Bounded architecture-matched **fully random downstream**
  pretraining controls for F1 CBraMod and F2 LaBraM Base × seeds
  `[11,23,47,89,137]` on the existing 12-participant/15-training-scan
  NeuroBOLT discovery cohort: fresh config `8b756135…` / pre-access freeze
  `3e5f8d7d…` before real access; Task-1 synthetic qualification PASS 90/0 and
  independent verification PASS 328/0 (post-repair refresh); 150 target-free
  random 19ch ordered caches (241,160,700 B; 10 encoders ×15 scans; cache
  verification PASS 1,787/0; repeats 0; fresh raw geometry target-free);
  representative readout pilot PASS 40/40 exact alphas (4 allocations ×10
  encoders ×Arm A/C; 80 outer configurations / 120 inner partitions / 1,640
  solves-or-equivalent); exact frozen matrix 3,840 outer fits / 5,760 inner
  partitions / 78,720 Ridge solves-or-equivalent (artifacts 1,647,329,280 B;
  predictions 1,846,886,400 B); P6-B1 pretrained F1_ordered/F2_ordered reused
  read-only only after identity/denominator/rescoring checks (16 condition
  groups; 768 subset predictions re-scored); 96 condition groups scored
  (80 random +16 reused); independent complete-matrix replay PASS
  `INDEPENDENT_REPLAY_PASS` (3,840 records re-fit; exact 0 parity maxima;
  Arm C target rel 6.17e-16; 1,920/1,920 Arm A selected alphas exact; reused
  P6-B1 subset parity 0); closeout PASS 61 checks/0 failures and fresh tests
  5/5; 21 public deliverables under `pilot/transfer/p6/p6c/` (including
  config/freeze/initialization audit/task-1 receipts/extraction/cache/pilot/
  matrix/replay/scientific results/decision/resource ledger/P6-D proposal/
  final receipt/repair record receipts). Bounded descriptive outcome: across
  8 architecture×budget×arm cells J mean positive 1/8 and negative 7/8, all
  |J mean| < 0.01, participant values mixed-sign 8/8, per-seed J_seed not
  uniformly same-sign 6/8; absolute NMSE/r/R², all 13 metrics, decomposition,
  alpha/df and constant/weak diagnostics reported for every seed without
  seed selection or n=60 inflation; no confirmatory/FWER/causal/external/
  pretraining-overclaim (F1/F2 discovery fully-random-downstream only;
  LaBraM VQ-NSP tokenizer not instantiated/loaded; F3/F4 blocked). Versioned
  post-freeze repairs 001–006 preserved original freeze-bound scripts
  byte-identically and counted every failed/cancelled attempt (extraction/
  cache/score summary/key/mask/closeout-check fixes; see
  `P6C_REPAIR_RECEIPT.json`/`P6C_REPAIR_RECORD_ADDENDUM.md`). Final cumulative
  resources: CPU `5.316056`/12 core-h, A6000 GPU `0.180510`/4 GPU-h (max one
  concurrent, GPU jobs ≤30 min), private P6-C storage `3,755,947,039` B /
  10,000,000,000 B; zero downloads/new checkpoints/neural training/shared-env
  edits/ACM MM changes. Preserve development CLOSED, former locked-test
  EXPOSED/unavailable, ACM MM isolation, F3/F4 blockers, UBM/Brain-OF
  limitations, P7-A1a `TECHNICAL_NO_GO`; **STOP after P6-C; P6-D/P7 NOT
  AUTHORIZED.**
- **Prior completed stage — P6-B1:** (historical; P6-C was subsequently
  explicitly authorized and completed as above; P6-D/P7 remain NOT AUTHORIZED)
- **Track/branch/worktree:** ICME/ICML working direction on `codex/t0-transfer`
  at `.work/t0-transfer` (draft PR #3). **P6-B1 FULL SCIENTIFIC EXECUTION
  COMPLETE (Tasks 0–4) — decision `P6B1_FULL_COMPLETE_INDEPENDENTLY_VERIFIED`;
  exact amended frozen matrix 20,736 outer fit configurations / 34,992 inner
  partitions / 475,632 Ridge solves-or-equivalent over unchanged 432
  allocations / 100 inner partitions independently replayed PASS
  (`INDEPENDENT_REPLAY_PASS`, 19 check categories / 0 failures, exact 0
  artifact/prediction/curve/metric/aggregation parity; Arm C target rel
  6.17e-16); full cache verification PASS (1830 checks / 0 failures) and
  representative larger-budget/N6/N9 pilot PASS (108/108 exact alphas);
  amended A1 exploratory labels all five non-reference families C2/F1/F2/M1/M2
  `DISCOVERY_COHORT_SUPPORTED_EXPLORATORY` with explicit limitations (M1 Arm C
  fixed-df fails criteria; M1/M2 upper-alpha-boundary saturation;
  global/native Arm A pooling attenuation; M2 absolute NMSE >1; bundled-
  pipeline only, no pretraining-specific/confirmatory/FWER/causal/external
  claim); all 10 primary contrasts, all supporting/control results and negative
  findings reported without rescue; versioned scoring/replay repairs preserved
  original bound files and failed attempt resources counted; cumulative
  resources CPU 16.183989/24 core-h, A6000 GPU 0.285485/6 h, private full
  storage 20,014,859,469 B plus smoke 125,149,372 B (≈20.14 GB ≤40 GB), zero
  downloads/new checkpoints/neural training/shared-env edits/ACM MM changes.
  STOP after full P6-B1; P6-C/P6-D/P7 and all subsequent stages remain NOT
  AUTHORIZED.** Starting from verified base commit
  `bee91aeaa7e256851127a02051bd0956c0e09bf9`; prior P6-B0/P6-B0-R/P6-B0-A and
  P6-B1 smoke artifacts preserved byte-identically; unchanged allocation
  manifest reused byte-identically. Prior verified stages: P6-B1 Tasks 0–2
  smoke `SMOKE_GATE_PASS` (662/0; implementation 56/0; tests 13/13); P6-B0-A
  amendment `READY_FOR_P6_B1_AUTHORIZATION`; P6-B0-R `AMENDMENT_REQUIRED`;
  P6-B0 complete; P7-A1a `TECHNICAL_NO_GO`; P7-A0 metadata-only complete;
  P6-A1 technical qualification only; P6-A0 complete; P5-B1 complete.
- **Working title:** *More Subjects or More Samples? Representation-Dependent
  Supervision Allocation for EEG-to-fMRI Prediction*.
- **Primary question:** At fixed total paired-supervision budget, how does
  distributing supervision across more participants vs more observations per
  participant change relative predictive utility of conventional EEG features
  and pretrained EEG foundation-model representations?
- **Primary contribution:** representation-dependent supervision allocation;
  participant diversity vs within-participant supervision; interaction with
  downstream readout regularization/effective complexity; controlled
  independent-cohort validation if technically feasible.
- **Primary evidence:** P1–P3 and P4-B0 (same-cohort discovery only). **Primary
  evaluation:** common-reference NMSE and prespecified representation-by-
  allocation interaction.
- **Excluded as primary ICME contributions:** Platonic representation
  alignment, modality complementarity, cross-modal dependence intervention,
  multimodal fusion architecture, multimodal domain generalization. ACM MM
  is a separate branch/scope; see `docs/CROSS_PROJECT_BOUNDARY.md`.
- **CURRENT_STAGE.md is the single authoritative authorization record.** If a
  prompt, historical doc or script conflicts, stop and report; do not infer
  permission. R0 is accepted; P4-S0 acceptance is **NO-GO**; P5-A is accepted
  in principle; P5-B0/P5-B0-R/P5-B0-Q are preserved; **P5-B1 bounded one-shot
  locked-test internal confirmation and independent read-only verification are
  COMPLETE — frozen classification
  `INTERNAL_HELD_OUT_DIRECTIONAL_CONFIRMATION_BOUNDED`, locked-test partition
  EXPOSED; P6-A0 source qualification/planning COMPLETE; P6-A1 official
  foundation model implementation, temporal harmonization and runtime
  qualification COMPLETE — technical only, independent verification PASS
  (`797 checks / 0 failures`), STOP after P6-A1; at that prior-stage closeout
  P6-A1b/P6-B0/P6-B1/P6-C/P6-D/P7 were NOT AUTHORIZED; subsequent
  authorizations/completions are recorded above and in CURRENT_STAGE.md.** P6-A1 executed zero BOLD target decoding, scientific
  fitting/scoring, neural training, full-cohort extraction, five-seed
  random-control execution, development/exposed-test access, external neural
  payload acquisition, ACM MM modification, shared-environment edits or
  automatic progression; source/runtime qualification is not scientific
  BOLD-prediction utility. No further locked-test/development payload access,
  P5-B1 rerun/additional locked-test analysis, external validation, rescue,
  new checkpoints/refits or manuscript-driven model change is authorized now;
  the exposed five locked-test participants/eight scans must not be described
  as untouched/pristine or external data.

## 2. Current Stage

- **P6-B1 FULL SCIENTIFIC EXECUTION COMPLETE — TASKS 0–4; DECISION
  `P6B1_FULL_COMPLETE_INDEPENDENTLY_VERIFIED`; STOP AFTER FULL P6-B1; P6-C/
  P6-D/P7 NOT AUTHORIZED.** Fresh full pre-access freeze bound original
  config/code/manifest/role/source-checkpoint-environment identities and
  cumulative smoke baseline before full access. Complete target-free 15-scan/
  15-variant caches independently verified PASS (`FULL_CACHE_VERIFICATION_PASS`,
  1830/0; 60 files/316,064,280 B; repeats 0; historical 26ch parity zero
  failures). Representative larger-budget/N6/N9 pilot PASS
  (`FULL_PILOT_VERIFICATION_PASS`, 108/108 exact alphas). Exact matrix executed
  over 84 shards with pre-score validation of all 20,736 records/hashes/
  partition/prediction identities before outer-held scoring; all 432 condition
  groups / 207 contrasts / 13 metrics and decomposition/ROI diagnostics
  computed; independent replay PASS (`INDEPENDENT_REPLAY_PASS`, 19/0, exact 0
  maxima for artifact/prediction/curve/metric/aggregation comparison,
  common-reference denominators hash-verified, no reference fitting argument;
  Arm C fixed-df target rel 6.17e-16). Amended A1 exploratory labels C2/F1/F2/
  M1/M2 `DISCOVERY_COHORT_SUPPORTED_EXPLORATORY` with explicit limitations:
  M1 Arm C (I1440 -0.00562, 7/12 negative, fold mean +0.0119) does not meet
  criteria; M1/M2 substantial upper-boundary saturation; global/native Arm A
  interactions attenuated; M2 absolute NMSE >1 in every primary Arm A
  condition; bundled pipelines only; no pretraining-specific/confirmatory/
  FWER/causal/external claim; sign-flip/Holm assumption-conditional
  exploratory only; negative/contradictory results reported without rescue.
  Versioned repairs: original freeze-bound `p6b1_full_score.py` and
  `p6b1_full_replay.py` preserved; failed scoring attempt1 (58 s/0.016111
  core-h counted, no outputs) fixed in `p6b1_full_score_v2.py`; replay
  preflight hash-key defect fixed in `p6b1_full_replay_v2.py` before submission
  with no job/resource consumed; regression 11/0 plus fresh tests 13/13 and
  synthetic 190/0 PASS; `P6B1_FULL_REPAIR_RECEIPT.json`. Public-safe config/
  freeze/reports/receipts/results/decision/P6-C proposal (not executed) under
  `pilot/transfer/p6/p6b1/`; final receipt `P6B1_FULL_EXECUTION_RECEIPT.json`
  (166 checks/0 failures). Resource totals incl smoke/failed/verification/
  closeout: CPU 16.183989/24 core-h, A6000 GPU 0.285485/6 h (max one
  concurrent, ≤30 min/GPU job), private full storage 20,014,859,469 B plus
  smoke 125,149,372 B (≈20.14 GB ≤40 GB), zero downloads/checkpoints/neural
  training/shared-env edits/ACM MM changes. Preserve development CLOSED,
  former locked-test EXPOSED/unavailable, ACM MM isolation, F3/F4 blockers,
  P7-A1a TECHNICAL_NO_GO and all historical artifacts. **STOP after full
  P6-B1; P6-C/P6-D/P7 NOT AUTHORIZED.**

- **P6-B1 TASKS 0–2 COMPLETE (HISTORICAL RECORD SUPERSEDED BY FULL P6-B1
  COMPLETION ABOVE) — PRODUCTION IMPLEMENTATION AND REAL-DATA SMOKE
  GATE; DECISION `SMOKE_GATE_PASS`; INDEPENDENT SMOKE VERIFICATION PASS (`662
  checks / 0 failures`); IMPLEMENTATION VERIFICATION PASS (56/0; tests 13/13);
  STOP AFTER TASK 2; FULL SCIENTIFIC P6-B1 RUN AND P6-C/P6-D/P7 NOT
  AUTHORIZED.** Public-safe production stack/config/tests/pre-access freeze/
  implementation verification report+receipt/production smoke results/smoke
  gate report+receipt/resource ledger/next-stage proposal under
  `pilot/transfer/p6/p6b1/`. Predeclared allocation `u1-d00-B360-N3` (universe
  1 draw0 B360 N3 slots[3,6,8], inner `u1:3-6-8`), three predeclared
  training-role extraction scan aliases and 11 outer-fit training-role target
  scans bound privately + public pre-access freeze before real access. Task 2
  smoke: extraction target-free all six 19ch primary+supporting variants and
  26ch bridge C1/C2/F1/F2; official source/checkpoint/loaded-state identities
  verified; repeats observed0.0 within tolerances; independent historical 26ch
  parity max abs diffs C1 9.54e-7, C2 cov0.0, F1 0.0, F2 2.38e-6 within
  tolerances. Readout smoke 15 feature sets×13 α: worst production parity pred
  abs4.76e-8, coef3.47e-18, intercept/selection curve/scaler0.0, achieved df
  2.84e-14, Arm C target rel3.70e-16, α norm rel8.57e-16, PCA explained ratio
  1.67e-16, PCA pred1.41e-9, common-ref inverse scaling error2.22e-16/fit
  change0.0; 11 authorized targets checksum-before-decode/ROI/frame QA, no
  persistence, no outer-held/dev/exposed-test access; independent sklearn
  selection 15/15 ArmA/H, 6/6 PCA64, 6/6 PCA128, curve max diff0.0, ArmC
  outer parity, outer parity15/15, fresh tests PASS. Matrix identity verified
  20,736/34,992/475,632 (not executed). Recorded smoke events≈0.2207 CPU-h/
  ≈0.0966 GPU-h (+conservative uncounted <0.40 CPU-h), storage≈125MB;
  conservative full-run projection≈10.01 CPU-h, ≈1.36 GPU-h, ≈25.26GB within
  cumulative caps but NOT authorization. Failed/superseded attempts preserved
  privately/counted. Preserve role/exposure/F3-F4/P7-A1a boundaries and all
  historical artifacts. **STOP after Task 2; do not scale to full run.**

- **P6-B0-A COMPLETE — APPROVED VERSIONED PROTOCOL AMENDMENT A1–A4;- **P6-B0-A COMPLETE — APPROVED VERSIONED PROTOCOL AMENDMENT A1–A4;
  FINAL DECISION `READY_FOR_P6_B1_AUTHORIZATION` (AMENDMENT READINESS ONLY);
  INDEPENDENT VERIFICATION PASS (`298 checks / 0 failures`); TESTS 22/22 PASS;
  STOP AFTER P6-B0-A.** Public-safe amended config (schema
  `p6b0a-frozen-config-v1`, SHA-256 `94118b5733d1aa03c431898f80f2f19630c9e77dbc62718316bf26e98a95cb75`),
  SAP, research plan, mechanistic plan, resource ledger JSON/MD (SHA-256
  `582805335c0c55e5f56f682aa9569a84604bff7bb3a3384795420cf0b04484f0`),
  P6-B1 execution proposal, amendment record, reference/tests/verifier and
  verification report/receipt under `pilot/transfer/p6/p6b0-amendment/`.
  P6-B0/P6-B0-R preserved byte-identically; unchanged allocation manifest
  (432 allocations/100 inner partitions, SHA-256
  `692ff8d12b58274d1e4c2ac905ab1c0bd8f951e79edae36676e0f6f7ae44215b`) reused;
  preserved config sections match P6-B0 exactly. Applied A1–A4: A1 formal
  significance/FWER gates removed, `DISCOVERY_COHORT_SUPPORTED_EXPLORATORY`
  per representation iff `I_r(1440)≤−0.01` inclusive, `I_r(720)<0` strict,
  ≥9/12 strictly negative participant interactions B1440, all4 B1440 outer-
  fold means strictly negative, no technical invalidation; all10 contrasts/
  controls retained, exact2^12 sign-flip/Holm diagnostics labeled assumption-
  conditional non-gating only; A2 64-frame calibration intervention removed
  entirely no52 substitute, transductive_full501 + UBM sensitivity retained,
  P6-D recalculated to1,152+192=1,344 outer fits/refined raw `1,371,128,832 B`
  (removed calibration `1,105,446,912 B`); A3 bridge-inclusive matrix
  **20,736/34,992/475,632** bound, refined bridge-inclusive raw
  **`20,109,934,944 B`** vs stated `20,054,369,376 B` net **+55,565,568 B**
  = bridge fit correction +308,219,904 B − base refinement −252,654,336 B
  (+6,912 B rounded-average anchor note), P6-C label discrepancy 37,847,040 B,
  refined P6-C raw3,840,895,680 B, headroom under 40 GB cap19,890,065,056 B,
  smoke gate/exact tolerances frozen not executed, proposed caps
  `PROPOSED_NOT_AUTHORIZED`; A4 bundled representation-family pipelines, F1
  CBraMod/F2 LaBraM-only architecture-matched P6-C pretraining claims subject
  to technical qualification, no M1/M2 pretraining-specific claim, preserved
  UBM/Brain-OF/preprocessing/licensing/overlap/external limits. Zero real
  feature extraction/target decoding/fitting/scoring/GPU/payload/checkpoints/
  shared-env edits; private root~33.5KB, conservative CPU<0.25 of4.0 core-h;
  failed attempts preserved. P6-B1/C/D/P7 NOT AUTHORIZED; P6-B1 requires
  separate authorization/approved caps/production implementation/fresh
  readiness receipts/smoke PASS. **STOP after P6-B0-A.**

- **P6-B0-R COMPLETE — TARGETED STATISTICAL, TEMPORAL-SUPPORT AND- **P6-B0-R COMPLETE — TARGETED STATISTICAL, TEMPORAL-SUPPORT AND
  EXECUTION-READINESS AUDIT; DECISION `AMENDMENT_REQUIRED`; INDEPENDENT
  VERIFICATION PASS (`102 checks / 0 failures`); STOP AFTER P6-B0-R.**
  Public-safe review deliverables/scripts/tests/verifier/receipt under
  `pilot/transfer/p6/p6b0-review/`; P6-B0 artifacts preserved byte-identically.
  Findings: (1) frozen primary exact2^12 sign-flip+Holm FWER0.05 claim not
  statistically justified because 12 participant interactions share four outer
  models/folds and overlapping9-participant universes; exact enumeration only
  arithmetic exact under assumed sign-invariance; correlated-null simulations
  show severe potential inflation (rho0.5 single0.131/Holm0.279; rho0.8
  0.173/0.482; rho0.95 0.199/0.601; rho0 sanity0.049/0.041). Proposed A1
  replaces confirmatory p/FWER gate with assumption-conditional exploratory
  effect-size/consistency criteria (I(1440)≤−0.01, B720 same negative
  direction, ≥9/12 negative, all4 outer-fold mean effects negative; sign-flip/
  Holm only labeled exploratory sensitivity or omitted) and researcher-reviewed
  progression; not applied. (2) P6-D `calib64_disjoint` infeasible: proposed
  labels8..39+542..573 include 13 raw-window-overlapping frames34..39,542..548;
  only51/64 raw-window-disjoint; max raw-window-disjoint subset52 =
  labels8..33+549..574; all off-support frames also have full-record
  resampling/0.5Hz FIR and UBM full-record RobustScaler dependence. Proposed
  A2 removes it (recommended) or optional labeled52 non-independent diagnostic;
  primary P6-B1 unchanged. (3) Bridge-inclusive matrix verified20,736 outer
  fits/34,992 inner partitions/475,632 Ridge solves-or-equivalent; frozen
  machine config records only base17,280/29,808/404,784; bridge fit artifact
  resource-plan estimate understated308,219,904 B; refined bridge-inclusive raw
  storage20,109,934,944 B vs stated20,054,369,376 B; SVD reuse/sklearn parity
  max0.0 (historical style diff~1e-14), fixed-df max rel error3.70e-16,
  PCA parity8.67e-19, profile fit CPU≈2.56h/conservative estimate≈6.84h;
  proposed A3 corrects resource traceability and predeclares mandatory
  real-data extraction/runtime smoke gate/numeric replay tolerances before
  P6-B1. (4) Proposed A4 clarifies bundled representation-family vs
  architecture/pretraining/regularization/preprocessing effects; restricts
  architecture-matched pretraining claims to F1/F2 P6-C only; preserves
  UBM/Brain-OF/F3/F4/Track-B limitations and P7-A1a TECHNICAL_NO_GO/deferrals.
  Synthetic tests12/12 PASS; independent verifier102/102 PASS; bounded audit
  run wall32.05s/CPU31.78s; private review root~16.5KB, conservative CPU<0.25
  of4.0 core-h, GPU0/payload0/checkpoints0. No amendments applied; P6-B1/C/D
  and P7 NOT AUTHORIZED; researcher must approve/revise/reject A1–A4 via
  versioned P6-B0-A amendment, then separate P6-B1 authorization with fresh
  smoke/caps. **STOP after P6-B0-R.**

- **P6-B0 COMPLETE — SCIENTIFIC PROTOCOL FREEZE AND EXECUTION READINESS;- **P6-B0 COMPLETE — SCIENTIFIC PROTOCOL FREEZE AND EXECUTION READINESS;
  FINAL DECISION `READY_FOR_P6_B1` (PLANNING READINESS ONLY); INDEPENDENT
  VERIFICATION PASS (`130 checks / 0 failures`); STOP AFTER P6-B0.** Started
  from verified base commit `61340753c36547be3aedf0f7ce13016765b9663b`.
  Public-safe deliverables/config/contracts/anonymized 432-allocation manifest/
  scripts/tests/independent verifier/receipt/resource erratum/P6-B1 proposal
  under `pilot/transfer/p6/p6b0/`. Frozen config SHA-256
  `3ef118584accb3e46152afc2d6a12351edb150bb0a41ce3a47529c476f3bab92`;
  manifest SHA-256
  `692ff8d12b58274d1e4c2ac905ab1c0bd8f951e79edae36676e0f6f7ae44215b`.
  Design uses only existing 12-participant/15-training-scan NeuroBOLT
  discovery cohort (dev CLOSED, former locked-test EXPOSED), all six
  P6-A1-qualified families (C1,C2,F1,F2,M1,M2), 19ch common primary comparison
  + separate 26ch bridge C1/C2/F1/F2, B1440/B720 primary budgets + B360
  supporting, N3/N9 primary allocation + N6 supporting, 4 participant-disjoint
  outer folds×12 draws balanced BIBD/N6-complement/N9 allocations, matched
  contiguous 501-frame support, identical allocation/inner manifests across
  representations, participant-disjoint 3-fold nested validation, extended
  13-point α grid + historical11 sensitivity + Arm C fixed effective-df
  rho0.01 + training-only PCA ranks64/128, common-reference participant/ROI
  macro NMSE primary, preserved P5 `G_r=NMSE_r(N3)−NMSE_r(N9)` /
  `I_r=G_r−G_C1` sign convention (negative I = smaller diversity benefit vs
  C1, not necessarily better absolute prediction), primary family10 tests with
  Holm FWER0.05 + exact 2^12 sign-flip tests + practical≥0.01 + consistency
  ≥9/12, full uncertainty/training-universe/draw/ROI caveats, P6-C F1/F2
  five-seed random-control plan and P6-D mechanistic/normalization/UBM
  RobustScaler plan. F3 EEGPT/F4 REVE remain blocked; no independent/causal
  claims. Synthetic tests 29/29 PASS, independent verifier 130/130 PASS,
  deterministic manifest PASS; exact budget/allocation/balance/nesting/inner/
  estimand/Ridge-df/PCA/failure/P6-A1-preservation checks pass. Resources:
  P6-B0 private root 18,873 B apparent, conservative CPU <0.25/4.0 core-h,
  GPU0/payload0/checkpoints0/shared-env0. Recalculated P6-B1/C/D resource
  plan and prospective resource-report erratum recorded; proposed P6-B1 caps
  CPU24/GPU6/storage40GB, P6-C CPU12/GPU4/storage10GB, P6-D CPU12/GPU1/
  storage10GB are NOT AUTHORIZED. P7-A1a `TECHNICAL_NO_GO` accepted;
  P7-A1a-R/P7-A1b deferred without permanent ds003768 retirement; preserve
  P4-S0 NO-GO, NATVIEW infeasibility, ds006040 restrictions, NeuroBOLT
  development CLOSED/former locked-test EXPOSED, ACM MM isolation, EEGPT/REVE
  blockers and all historical artifacts. **STOP after P6-B0.**

- **P7-A1a COMPLETE — BOUNDED THREE-PARTICIPANT ds003768 EEG-fMRI TECHNICAL
  PILOT; FINAL DECISION `TECHNICAL_NO_GO`; INDEPENDENT VERIFICATION PASS; STOP
  AFTER P7-A1a.** Started from P7-A0 closeout commit
  `ae8420a6e159756e2340eae64b8f3d4e9d259258` under explicit P7-A1a-only
  authorization (3 metadata-selected exposed technical-pilot participants, one
  rest run each; task-local isolated env; 0 GPU/checkpoints/shared-env edits).
  Public-safe deliverables/reports/synthetic fixtures/scripts/verifier/receipt
  under `pilot/transfer/p7/p7a1a/`. Acquisition PASS 31/31 allowlist objects /
  836,738,141 B pre/post verified; sync PASS all 3 runs (286 R128 = 286 BOLD
  volumes, TR 2.1 s, jitter 0/0/1 sample, mapping residual 0/0/2.4 ms ≤2.5 ms,
  dummy provenance undocumented limitation; no offset invention); gradient AAS
  PASS all 3 (ratios 1.28e-4/1.41e-4/6.72e-4 ≤0.10); synthetic fixtures PASS
  7/7 under documented V2, while frozen v1 synthetic BCG failed neural
  retention (recorded). Hard immutable failures: cardiac/BCG evoked-template
  RMS ratio **0.5086/0.5801/0.6478** all >0.30; pilot_B one required-19
  channel flatline (std=0, RMS=0 µV; no interpolation); contiguous valid
  support longest **115/0/238** frames all <240 and total **228/0/256**
  (A/B total <240), so B720 N3=240 fails all runs and B360 not uniformly
  supported; B1440/N3=480 metadata-infeasible. Full real fMRIPrep
  motion/registration/SDC not executed within caps (**PARTIAL**); actual
  BOLD/T1w/fieldmap geometry/affine/finite checks complete and synthetic
  spatial/DiFuMo-64 semantics pass (no real DiMo target or ROI extraction).
  Post-payload Amendments V1 (implementation repairs + private cleaned staging
  unit µV repair after independent verification) and V2 (post-payload BCG
  diagnostic implementation replacement) are documented; V2 had no fresh
  researcher authorization, no threshold/budget changed, no post-outcome V3
  tuning; NO_GO holds under frozen v1 and V2. Resources respected: payload
  836,738,141 B ≤2 GB; source/dependency ~460.4 MB apparent ≤2 GB; storage
  ~1.34 GB apparent / 2.3 GiB block ≤20 GB; conservative CPU 1.20/24 core-h
  including failed attempts; GPU 0; checkpoints 0; zero scientific
  fitting/scoring/EEG model extraction/real DiMo target/outcome access/cohort
  acquisition. P7-A1b proposal (`P7A1A_NEXT_STAGE_PROPOSAL.md`) is **NOT
  AUTHORIZED**; preserve P4-S0 NO-GO, NATVIEW infeasibility, ds006040
  restrictions, NeuroBOLT dev CLOSED/former locked-test EXPOSED, ACM MM
  isolation, EEGPT/REVE blockers and all P1–P7-A0 artifacts. **STOP after
  P7-A1a.**

- **P7-A0 COMPLETE — METADATA-ONLY EXTERNAL EEG-fMRI DATASET QUALIFICATION
  AND REPLICATION FEASIBILITY; INDEPENDENT VERIFICATION PASS; STOP AFTER
  P7-A0.** Started from verified base commit
  `cfde4fbd4d779242319b8f79c6d383609a11f2ce` on `codex/t0-transfer` (PR #3),
  after P6-A1 closeout. All public-safe deliverables/verifier/receipt are under
  `pilot/transfer/p7/p7a0/`. P7-A0 performed zero participant-level
  neural/imaging/event payload acquisition, zero checkpoint download, zero
  GPU/Slurm job, zero scientific fitting/scoring/extraction, zero BOLD target
  decode, zero shared-environment change and zero ACM MM modification.
  Decision: exact historical B1440/N3 independent resting-state replication is
  metadata-infeasible across all audited candidates; `ds003768` is the sole
  `METADATA_QUALIFIED_FOR_PAYLOAD_GATE` candidate and only for a predeclared
  reduced-budget B720/B360 + N6/N9 sensitivity payload gate (exact B1440/N3
  remains impossible: 286 R128 rest triggers vs 480 frames required);
  `ds007216` is `CONDITIONAL_METADATA_QUALIFICATION` as fragmented/quasi-rest
  ES extension only; Gallego-Rudolf/Mendeley is `INSUFFICIENT_METADATA`; NIMH
  ME-REST, 7T Zenodo, NATVIEW, ds002739, ds002725 and ds002158 are
  `INFEASIBLE_UNDER_PROPOSED_PROTOCOL`; ds006040 remains
  `RESTRICTED_BY_EXPOSURE_OR_AUTHORIZATION`. Preserve P4-S0 NO-GO, NATVIEW
  `INFEASIBLE_UNDER_FROZEN_ELIGIBILITY`, NeuroBOLT development CLOSED/former
  locked-test EXPOSED, ACM MM isolation, F3/F4 blocked statuses, and all
  historical P1–P6 artifacts/receipts. Fresh ACCRE read-only snapshot: home
  52.7/186.3 GiB (298,589 files), group storage 24.2/25.5 TiB (about 94.9%
  of quota; ~1.3 TiB headroom), global df 4.0/5.8 PiB, no active jobs;
  proposed P7-A1 ds003768 payload/timing gate (minimal rest allowlist 436
  objects / 18,292,039,434 B) is NOT AUTHORIZED. **STOP after P7-A0; P7-A1,
  P7-B, P6-A1b, P6-B0, P6-B1, P6-C, P6-D remain NOT AUTHORIZED.**

- **P6-A1 COMPLETE — OFFICIAL FOUNDATION MODEL IMPLEMENTATION, TEMPORAL
  HARMONIZATION AND RUNTIME QUALIFICATION; TECHNICAL ONLY; INDEPENDENT
  VERIFICATION PASS (`797 checks / 0 failures`); STOP AFTER P6-A1.** Frozen
  config v4 SHA-256
  `983b5ca0fce678d03a3434d10bcb127eeb890d224efc2e6841be35e5a1cc403b`
  and protocol v4 SHA-256
  `cb92ebf6aa3573ea35dbcbf01f14b9f7c05187f795313ce79dd4ab57da460bcd`
  preserved; technical amendment history v2 (prospective naming cleanup),
  v3 (F2 fp16 cross-batch tolerance after root-cause debug), v4 (M1 official
  Ampere bf16 varlen-attention tolerance after root-cause debug) documented in
  `pilot/transfer/p6/p6a1/P6A1_EXTERNAL_AUDIT_AMENDMENTS.md`; no v5 created.
  All 17 required public-safe deliverables plus adapters/fixtures/tests,
  independent verifier `p6a1_independent_verify.py` and public-safe receipts
  under `pilot/transfer/p6/p6a1/`. Qualified and independently accepted
  representations: C1 band power (`C1_ORDERED4_19CH` 380-d primary,
  `C1_GLOBAL_MEAN_19CH` 95-d supporting; historical 26ch parity 520-d); C2
  band power + log-Euclidean Ledoit-Wolf covariance
  (`C2_ORDERED4_19CH` 1140-d primary, `C2_GLOBAL_MEAN_19CH` 285-d supporting;
  historical 26ch parity 1924-d); F1 CBraMod (`CBRA_MOD_ORDERED4_800` 800-d /
  `CBRA_MOD_GLOBAL_200` 200-d); F2 LaBraM (`LABRAM_ORDERED4_800` 800-d /
  `LABRAM_GLOBAL_200` 200-d); M1 UBM (`UBM_ORDERED2_1536` 1536-d /
  `UBM_GLOBAL_768` 768-d, Track A official Processor; Track-B smoke only);
  M2 Brain-OF native (`BRAINOF_NATIVE_256` 256-d only; no explicit temporal-bin
  output). F3 EEGPT `CONDITIONAL_TECHNICAL_GATE_FAILED` — unresolved official
  Figshare checkpoint provenance/license, no checkpoint/env/runtime, not a
  negative scientific result, troubleshooting not reopened. F4 REVE
  `CONDITIONAL_TECHNICAL_GATE_FAILED` with `BLOCKED_PENDING_LICENSE_ACCEPTANCE`
  — custom responsible-use license requirement and official link recorded; no
  license accepted, checkpoint downloaded or env created; not a negative
  scientific result; optional P6-A1b REVE addendum proposed only and NOT
  AUTHORIZED. Independent verification includes UBM precision audit: official
  `neuraltrain 0.5.0` `_titan.Attention` Ampere cc≥8 varlen path casts q/k/v to
  `torch.bfloat16`; targeted A6000 job `15454683` captured 24 calls dtype
  `torch.bfloat16`, normal GPU b2-vs-b1 max abs `0.0090666`, normal GPU-vs-CPU
  `0.010486`, forced non-varlen fp32 SDPA b2-vs-b1 `4.649e-6`, reconciliation
  to official bf16 path; Brain-OF state/telemetry verification: 16 mutable
  `.router.counts` diagnostic buffers change during forward while all named
  parameters and `probs_correction_bias` are bitwise unchanged, manual counts
  perturbation changes output `0.0`, intervening-repeat `0.0`, batch/order
  differences small within tolerance; `update_bias` only called in official
  training engines. M2 `mne==1.13.2` repair documented with failed jobs
  `15454034`/`15454045`. Resource reconciliation: new checkpoint/source
  transfer `730,585,865 B` (cap 2.0 GB); measured SLURM CPU `0.301389 core-h`
  + conservative interactive estimate `1.00 h` (cap 12); measured A6000 GPU
  `0.150833 h` (cap 6); max concurrent A6000 `1`; current private storage
  ~`5.03 GB` apparent / ~`8.8 GB` du (cap 30 GB; historical peak not monitored
  and not claimed); conditional models conservative CPU total `0.838056 h`
  (M1 `0.612222 h`, M2 `0.225833 h`, each ≤2.5 and total ≤7.5); final
  verification/closeout `0.266667 h` ≤1.5; dependency download estimate
  `125,719,863 B` separately; zero new neural payload. `ds003768`
  `NO_DOCUMENTED_ACM_MM_EXPOSURE` preserved separately from `ds006040` prior
  exposure restrictions; NATVIEW/P4-S0 NO-GO and ACM MM isolation preserved;
  locked-test EXPOSED and development closed. `P6A1_NEXT_STAGE_PROPOSAL.md`
  proposes P7-A0 metadata-only ds003768 prioritization, P6-B0 protocol freeze
  using independently qualified representations, pooling/readout/random/
  mechanistic controls, revised projections and optional P6-A1b — all
  **NOT AUTHORIZED**. STOP after P6-A1.

- **P6-A0 COMPLETE — FOUNDATION MODEL SOURCE QUALIFICATION AND RESEARCH
  EXPANSION PLANNING; SOURCE/METADATA/PLANNING ONLY; STOP AFTER P6-A0.**
  Deliverables under `pilot/transfer/p6/`: 12 `P6A0_*.md` reports,
  `P6A0_SOURCE_MANIFEST.json`, `P6A0_MODEL_QUALIFICATION_MATRIX.json`,
  `p6a0_verify.py` and `P6A0_VERIFICATION_RECEIPT.json`. Ten external
  observations independently reconciled (primary interaction
  `-0.02318298013940363`; 5/5 negative; exact sign-flip `1/32=0.03125`/
  `2/32=0.0625`; no primary aggregate reversal with C-fixed B720 nuance; BP
  higher r/worse common-reference NMSE; per-universe values; BP_N3 upper-alpha
  boundary 16/48 B1440, 22/48 B720; C-fixed/A interactions 5.559×/1.600×;
  P4-B0 B360 C-fixed attenuation with df caveat; historical tie-break wording
  error documented prospectively with 0 exact ties in accepted 384 outer/
  1,152 inner curves and no historical edits). Fresh literature/source audit
  verifies core primary sources and separates preprints; no universal novelty
  claim. Essential minimum package = band power, band power + log-covariance
  (log-Euclidean LedoitWolf, not Riemannian tangent), CBraMod, LaBraM Base;
  conditional expanded candidates = REVE Base, EEGPT, Brain-OF Base, UBM Base
  pending license/checkpoint/env/coordinates/preprocessing/runtime gates. No
  `CONFIRMED_OVERLAP`; CBraMod/LaBraM/EEGPT/REVE/Brain-OF targets
  `NO_DOCUMENTED_OVERLAP` (not proof of absence), UBM
  `UNKNOWN_INSUFFICIENT_DISCLOSURE`. EEGPT official checkpoint checksum/
  license unresolved; REVE custom responsible-use weight license; UBM/Brain-OF
  CC BY-NC 4.0 weights and isolated Python ≥3.12/Python 3.14 envs; 19-channel
  harmonization proposal preserves historical 16-s support/26-ch P5-B1 and
  specifies UBM two contiguous 8-s halves, EEGPT 256Hz/16-s path, REVE 4D
  positions, LaBraM standard_1020 mapping, CBraMod 16×1-s, Brain-OF 950
  tokens. Random controls seeds `[11,23,47,89,137]` fully random matched with
  LaBraM VQ-NSP caveat; two-/four-arch planning 1–2/3–8 A6000 GPU-h, pooled
  caches 240.5/625.3 MB. Readout proposal extends one-decade grid to
  `1e-7…1e5` (13 points), corrects tie wording, boundary reporting, grouped
  inner validation, training-only standardization, numerical checks,
  fold-local PCA controls; P5-B1 untouched. Mechanistic plan covers exact
  MSE decomposition, spectra/effective rank/condition, achieved df/boundary,
  covariance/subspace diagnostics, autocorrelation/ESS, universe variability,
  three normalization-access intervention arms, zero-variance handling, no
  unmatched CKA/arbitrary 70% threshold/causal claims. ACCRE read-only refresh:
  home `49.0/186.3 GiB`, project group `24.2/25.5 TiB` quota (~1.3 TiB
  headroom at report time), existing Python3.11.5/torch2.12.1/CUDA13.2 envs,
  no active jobs/login GPU, batch_gpu 120 A6000 TRES; no env/checkpoint/GPU/
  data changes. Verification checks PASS (`checks=609, failures=0`).
  `P6A0_NEXT_STAGE_PROPOSAL.md` records proposed P6-A1 scope/caps (not
  authorized); STOP after P6-A0, preserve P5-B1/exposed/closed/P4-S0 NO-GO/ACM
  MM isolation.
- **P1–P3 COMPLETE** (verified same-cohort discovery evidence).
- **P4-B0 COMPLETE** (verified B360 discovery bridge).
- **P4-B1 BLOCKED** (`BLOCKED_ELIGIBILITY_GATE`, original receipt preserved).
- **P4-R COMPLETE**: independent audit confirmed NATVIEW
  `INFEASIBLE_UNDER_FROZEN_ELIGIBILITY`; stop required.
- **P4-S0 COMPLETE — metadata/source qualification only; accepted `NO-GO` under
  current authorization.** Public-safe deliverables under
  `pilot/transfer/p4/alternative/` and `p4s0_verify.py`. Findings: ds006040
  v1.0.2 technical eligibility `UNKNOWN` from metadata alone; exact B1440/N3
  `FAILED` arithmetically; committed ACM MM docs show 16/28 exposed (8 dev + 8
  prospective qualification) and 12 sealed/unavailable, so ≥20 eligible / ≥10
  untouched evaluation gate fails under current authorization. Q0/Q1 minimal
  acquisition proposal (Q1 224 objects/16,190,249,905 B) remains proposal-only;
  no payloads acquired. P4-S0 verifier checks documentation consistency/hardcoded
  arithmetic/stop records only, not independent manifest truth/eligibility.
- **P5-A COMPLETE — preparation and read-only audit only; STOP, await P5-B
  authorization.** Public-safe deliverables under `pilot/transfer/p5/` plus
  `p5a_verify.py`. Findings: NeuroBOLT role split immutable/disjoint (12 train/
  15 scans; 5 exposed development/6 scans; 5 locked-test/8 scans); no
  authorized/recorded prior experiment accessed locked-test outcomes;
  feature/target contracts reproducible with pinned official sources/checkpoints
  and fresh receipts; proposed internal locked-test protocol (B=1440 primary,
  B=720 supporting; Arm A selected-alpha, Arm C-fixed rho=.01; 768 outer/1,152
  Arm-A inner fits) is bounded but n=5 exact sign-flip min one-sided p=.03125/
  two-sided p=.0625, 126 bootstrap resamples, low power, no external-cohort/
  adequate-power claim. Strategy A recommended as next executable P5-B
  (transfer ≤1 GB, storage ≤5 GiB, CPU ≤8 core-h, GPU ≤0.5 A6000-h, 0 new
  checkpoints/training); Strategy B ds006040 conditional only (16 exposed
  training-core from 16, ≥10 eval from 12 sealed, deterministic/nonrandom
  selection; no committed continuing ACM MM need established but no release/
  policy authorization; P4-S0 NO-GO remains); Strategy C fallback. No data
  access/extraction/roles/fits/scoring/GPU/new checkpoints in P5-A.
- **P5-B0 COMPLETE — confirmatory implementation, synthetic/regression
  verification, training-only fitting and independent refitting verification;
  STOP after P5-B0, no locked-test scientific outcome.** Public-safe
  deliverables under `pilot/transfer/p5/`: `P5B0_CONFIG.json`,
  `P5B0_EVALUATION_CONFIG.json`, `P5B0_SOURCE_AUDIT.md`,
  `P5B0_FROZEN_PROTOCOL.md`, `p5b0_{config,guard,common,sampling,fitting,
  statistics,verify}.py`, separated `p5b0_stage_{a_training,
  b_independent_verify,c_test_qualification,d_prediction,e_scoring}.py`,
  `test_p5b0.py`, `P5B0_TRAINING_EXECUTION_RECEIPT.json`,
  `P5B0_IMPLEMENTATION_VERIFICATION.md`, `P5B0_INDEPENDENT_REFIT_REPORT.md`,
  `P5B0_RESOURCE_LEDGER.md`, `P5B0_EVALUATION_FREEZE.md`,
  `P5B0_SCIENTIFIC_DECISION.md`. Fresh readiness receipt
  `67a88193…03c57d`; Stage A training-only fit `run_04` completed exact 768
  outer configurations/1,152 Arm-A inner partitions on only verified
  12-participant/15-scan training-role caches and archived private artifacts
  (768 artifacts, `272,956,416` artifact bytes; public aggregate receipt
  `8ffde696…da0b9b0`). Independent Stage B `run_04` PASS with 0 failures across
  768 sklearn Ridge outer refits/1,152 inner partitions/384 curves within all
  predeclared tolerances; earlier failed eigen-solver precision attempt
  `run_03` and superseded fits preserved with repair ledger (standalone inner
  solver changed to stable SVD; no protocol/tolerance change). CPU-only caps
  satisfied (conservative ≤1.45 allocated-equivalent core-h; retained private
  storage `829,421,413` B across preserved attempts ≤5,000,000,000 B); zero
  GPU/transfer/new checkpoints/neural training. Future Stage C/D/E are
  synthetic-tested and fail closed without P5-B1 authorization/readiness/
  private allowlist; no production P5-B1 authorization installed. P5-B1 not
  authorized/executed; P4-S0 NO-GO preserved.
- **P5-B0-R COMPLETE — bounded evaluation implementation audit/repair and
  adversarial synthetic verification; STOP after P5-B0-R.** Deliverables under
  `pilot/transfer/p5/`: `P5B0R_IMPLEMENTATION_AUDIT.md`,
  `P5B0R_REPAIR_LEDGER.md`, `P5B0R_PRODUCTION_SOURCE_MAP.md`,
  `P5B0R_ISOLATION_VERIFICATION.md`, `P5B0R_REGRESSION_REPORT.md`,
  `P5B0R_READINESS_DECISION.md`, `P5B0R_EVALUATION_CONFIG.json`,
  `P5B0R_EVALUATION_CODE_HASHES.json`, `p5b0r_provenance.py`,
  `p5b1_production_loader.py`, updated `p5b0_guard.py`, `p5b0_statistics.py`,
  `p5b0_stage_c_test_qualification.py`, `p5b0_stage_d_prediction.py`,
  `p5b0_stage_e_scoring.py`, `test_p5b0.py`, new `test_p5b0r.py`. All four
  reviewer findings confirmed: Stage C now EEG-only with dedicated production
  loader and never decodes/archives targets; Stage D resolves accepted `run_04`
  only via actual verified receipt/fit-manifest/independent-report/ref-variance/
  artifact hashes and exact target-free feature schema; guard verifies actual
  provenance/code/config/source/checkpoint/split membership with private
  containment; Stage E enforces complete prediction-freeze verification and
  extraction-order token before target source checksum/decode/QA, implements
  one-shot state blocking repeated scoring across output dirs, trace-derived
  actual exposure flags, and all SAP secondary/descriptive metrics. Final
  verification: 9 compile PASS; 23/23 synthetic/adversarial tests PASS;
  read-only real `run_04` provenance PASS 768/768 artifact hashes/sizes exact
  (accepted receipt `8ffde696…da0b9b0`, fit manifest `ec83c7dc…667e6d`,
  independent report `450cc92a…a74acbf7`, reference variances `41c7d4b3…2991`,
  allocations `abde39d6…a89`, original readiness `67a88193…03c57d` preserved).
  Original P5-B0 eval config unchanged `400edf6f…d08ee3`; superseding eval code/
  config hashes separately recorded (`055adc75…c7698`). CPU-only <0.15
  additional allocated core-h; private storage unchanged `829,421,413` B; zero
  GPU/transfer/new checkpoints/neural training; no locked-test/development
  source/private manifest opened; no scientific outcome scoring; no production
  P5-B1 authorization/allowlist created. Production readiness remaining items:
  separate P5-B1 v2 authorization/readiness/allowlist, authorized real source/
  release metadata paths, real EEGLAB/GPU-autocast parity proposal if required
  (no GPU executed), explicit production budget-local training-role reference
  review, one-shot governance. (At P5-B0-R close P5-B1 was not yet
  authorized/executed; historical status superseded by completed P5-B1/P6-A0.)
  P4-S0 NO-GO preserved.
- **P5-B0-Q COMPLETE — bounded real training-only production fidelity
  qualification PASS; GO recommendation for separate P5-B1 authorization
  review; STOP after P5-B0-Q.** Deliverables under `pilot/transfer/p5/`:
  `P5B0Q_HISTORICAL_FEATURE_AUDIT.md/.json`,
  `P5B0Q_PRE_EXECUTION_FREEZE.md`, `P5B0Q_REAL_PARSER_VERIFICATION.md`,
  `P5B0Q_FEATURE_PARITY_REPORT.md`, `P5B0Q_PREDICTION_PARITY_REPORT.md`,
  `P5B0Q_TARGET_AND_REFERENCE_VERIFICATION.md`, `P5B0Q_RESOURCE_LEDGER.md`,
  `P5B0Q_FINAL_READINESS_DECISION.md`, `P5B0Q_CONFIG.json` (supersession
  freeze SHA-256 `1ada13fa…56afa8`), `P5B0Q_EVALUATION_CONFIG.json`
  (superseding production config SHA-256 `20a6c884…0010b8`),
  `P5B0Q_VERIFICATION_RECEIPT.json`,
  `P5B0Q_FEATURE_PARITY_PER_DIMENSION.json`,
  `P5B0Q_EVALUATION_CODE_HASHES.json`, new training-only
  `p5b0q_qualification.py`, `p5b0q_parity.py`,
  `p5b0q_gpu_extract.sbatch`, updated loader/guard/stage-E/provenance and
  tests. Real MNE EEGLAB `.set/.fdt` parser/reference comparison on 3 frozen
  metadata-only selected training scans matched exactly (locked 26 channels,
  250→200 Hz event-preserving resampling, R149 575 triggers/567 frames/support
  33–533, filtered centered waves/band-power max abs `0.0`). Fresh band-power
  and pretrained CBraMod features regenerated on one isolated NVIDIA RTX A6000
  job (`15449326`, 66 s; Python 3.11.5, torch 2.12.1+computecanada/CUDA 13.2,
  NumPy 2.4.2, SciPy 1.17.0, pandas 2.3.3, MNE 1.12.1, `torch.autocast("cuda")`
  default fp16, batch 16, checkpoint `0792cb80…157178`, state
  `077f9978…aefe438` unchanged) achieved exact parity vs accepted historical
  caches over all 567 frames and 501 support frames: shapes/dtypes float32
  exact, max abs/mean abs/RMSE/relative RMSE/training-standardized
  discrepancies all `0.0`, all 520+800 per-dimension checks pass, cosine
  `≈0.9999999999999` (floating rounding), 0 tolerance failures; fresh features
  SHA-256 `43d6bc9a…946140`. All 768 accepted `run_04` frozen configurations
  prediction-parity PASS with max abs/RMSE/relative RMSE/relative elementwise
  diffs all `0.0` and 0/768 failures (numerical parity only; no targets/
  outcomes/accuracy/NMSE comparisons/refit; 768 artifacts byte-identical).
  Real release-direct target parser/QA verified on all 15 training targets
  (checksum-before-decode, two global + ordered 64-ROI digest, row count 575/
  selected 567×64 finite, float64 cast float32 bitwise equal historical targets,
  max abs `0.0`; no production prediction token created). Frozen 192-allocation
  budget-local reference archive (64-ROI population means/variances, support
  33–533) computed from accepted allocations + verified training targets with
  independent reconstruction max abs/rel `0.0`/`0.0`; private archive SHA-256
  `14ce89d5…283f3` (`212,732` B) + metadata SHA-256 `ff14423e…bfb7f` (`1,396`
  B) bound into superseding config as secondary budget-local NMSE denominator
  only (never fitting/selection/primary common-reference endpoint); Stage E
  consumes verified frozen archive without training-cache reconstruction.
  Superseding loader binds historical CUDA-autocast inference (refuses CPU
  fallback in production), preserves legacy CPU `encode_cbramod_features` and
  original P5-B0/P5-B0-R configs/receipts, and guard verifies code hashes,
  frozen archive/metadata files, isolation contract and historical evidence.
  Final verification: 9 compile PASS; **27/27 synthetic/adversarial tests PASS
  in 61.829 s** (8 P5-B0 + 15 P5-B0-R + 4 new P5-B0-Q) plus read-only real
  768-artifact/archive checks PASS. Resource caps: 3 fresh training scans;
  GPU actual `0.01861` / requested upper bound `0.16694` GPU-hours including
  transparent failed launcher attempt (≤0.25); known CPU process ≈`0.032`
  core-h, conservative bound ≤0.25 core-h (≤2.0); private storage
  `839,722,454` B (≤5,000,000,000 B); zero transfer/checkpoints/neural
  training/refits/scientific scoring/locked-test or development access; no
  production P5-B1 authorization/readiness/allowlist created. P5-B1 remains
  NOT AUTHORIZED/NOT EXECUTED; P5-A accepted in principle and P4-S0 NO-GO
  preserved.
- **P5-B1 COMPLETE — bounded one-shot locked-test internal confirmation;
  executed exactly once, independently verified; locked-test partition EXPOSED;
  STOP after P5-B1.** Deliverables under `pilot/transfer/p5/`:
  `P5B1_PRE_ACCESS_READINESS.md`, `P5B1_EXECUTION_REPORT.md`,
  `P5B1_TECHNICAL_QA_REPORT.md`, `P5B1_PREDICTION_FREEZE_RECEIPT.json`,
  `P5B1_RESULTS.md`, `P5B1_RESULTS.json`,
  `P5B1_INDEPENDENT_VERIFICATION_REPORT.md`, `P5B1_RESOURCE_LEDGER.md`,
  `P5B1_SCIENTIFIC_DECISION.md`, `P5B1_EXPOSURE_AND_CLOSEOUT_RECORD.md`,
  `P5B1_VERIFICATION_RECEIPT.json`. Pre-access readiness passed and both
  reviewer observations resolved before protected access without changing
  frozen config `P5B0Q_EVALUATION_CONFIG.json` SHA-256
  `20a6c884…0010b8` or evaluation code hashes: executable guard binds P5B0Q
  config despite non-executable stale P5B0R textual mentions; training-role
  precision check (15 scans, 544,320 elements) confirmed publisher ROI columns
  are float32 and fresh production float64 decode exactly equals historical
  float32 promoted to float64 (max abs `0.0`, 0 differing elements, cast-back
  bitwise equal), no precision change. Immutable split verified (train
  12p/15s, dev 5p/6s, locked test 5p/8s, disjoint) and exact sorted locked-test
  allowlist derived only after pre-access PASS (5p/8s; development payloads
  untouched). Private v2 authorization/readiness/allowlist chain created with
  prior/superseded copies preserved; original release metadata left unmodified;
  authorized locked-test release metadata derived as exact 24-row source
  object subset copied verbatim from original (parent SHA-256 `ae3a83c3…b14b`;
  subset `782b58d0…543d0`). Preserved pre-payload failed Stage C attempts
  SLURM `15452683` (12 s; original metadata had two non-LFS non-source doc
  rows; failure receipt `048d919e…3d7`) and `15452690` (6 s; private driver
  metadata-path bug; failure receipt `cdb1cdcb…c72`) opened no payload;
  successful Stage C attempt 3 SLURM `15452693` (COMPLETED 58 s, one NVIDIA
  RTX A6000, historical CUDA-autocast fp16 batch-16) produced EEG-only
  features for exactly 8 locked-test scans/5 participants (locked 26-channel
  order digest `0a805ee4…66d`, real EEGLAB parser, `.set/.fdt` checksums
  before parse, 567 frames, support 33–533/501, finite 520-d band-power/800-d
  CBraMod; feature archive SHA-256
  `064db743afd33b7ea4985585c41b16bd9224e84bf17843240582ddf711ae6f27`,
  33,469,982 B; receipt `172987d4…c8c8a`; target source never opened). Stage D
  generated/froze all 768 accepted-run_04 configurations ×8 scans predictions
  (1,578,146,304 B prediction files; manifest SHA-256
  `1f6d48f838bbc2ef8229c273a38d46015f91c0b80e1fc0368b3a029eddbbaacf`;
  target-free; 384 each family/budget/arm); independent memory-bounded pre-E
  prediction recomputation checked all 6,144 scan arrays with max abs/rel diff
  `0.0`; manifest SHA bound into private authorization/readiness before Stage E.
  Stage E executed exactly once under exclusive one-shot state consumed
  `SCORING_COMPLETE` (no rerun/reset/second scoring run): prediction freeze
  verified before token, target source checksums verified before decode, exact
  target QA (global-column drop/ordered DiFuMo-64 digest `4dfb892b…ea443`/
  row/trigger/frame alignment/finite `(567,64)`→support 501), frozen
  common-reference/budget-local archives consumed unchanged, P5-A SAP unchanged.
  Primary Arm A B1440 interaction **-0.02318298013940363**, all 5/5 anonymized
  participant interactions negative, exact sign-flip one-sided `1/32=0.03125`
  (minimum attainable) / two-sided `2/32=0.0625`, bootstrap 95% interval
  `[-0.0340825722, -0.0119041190]` (descriptive, seed 20261221/10000/126
  multisets), classification **INTERNAL_HELD_OUT_DIRECTIONAL_CONFIRMATION_BOUNDED**.
  Controls: Arm A B720 `-0.0501193702` (4/5 neg, one-sided p=.0625,
  `DIRECTIONAL_UNDERPOWERED_OR_DESCRIPTIVE`); C-fixed B1440
  `-0.1288772172` (5/5, p=.03125); C-fixed B720 `-0.0801692915` (5/5,
  p=.03125), reported separately and not replacing primary. Absolute N3→N9
  benefits primary: BP `0.0316311397`, PT `0.0084481596`; all prespecified
  secondary/descriptive/per-universe/per-draw/ranking/alpha/effective-df
  outputs in public results. Separate read-only independent final verification
  did not invoke Stage E or create a second scoring run/state; independently
  reconstructed coverage, metrics, aggregation, interactions, exact rational
  sign-flip, bootstrap/descriptives/classification with **0 errors** within
  pre-outcome-frozen 1e-12 tolerance and exact counts/labels. Resource caps:
  exactly 5 locked-test participants/8 scans; new transfer `0` B (all 24
  authorized release objects already local, `374,440,632` B); final private
  storage `2,452,556,252` B ≤5,000,000,000; known process CPU ≈`0.053`
  core-h, conservative allocated bound ≤0.25 ≤8; one A6000 actual `0.02111`
  GPU-hours including failed pre-payload attempts ≤0.5; zero new checkpoints/
  neural training/Ridge refits/refits; one-shot Stage E exactly once. Locked-test
  partition **EXPOSED**; development untouched; no external/ACM MM access.
  Bounded internal held-out confirmation only—not independent external cohort,
  adequate-power or causal pretraining-specific-advantage proof. P4-S0 NO-GO
  preserved; STOP after P5-B1 and independent verification.
- **No independent external validation result exists.**
- **No further locked/development NeuroBOLT data access is authorized.** The
  P5-B1 locked-test internal confirmation has completed and exposed the five
  locked-test participants/eight scans (now EXPOSED, not untouched); development
  participants (five) remain unaccessed/protected; any future access/analysis
  requires separate explicit reviewer authorization and fresh governance.
  ACM MM sealed/reserved data closed.
- R0 accepted; P4-S0 NO-GO preserved; P5-B1 complete and STOP after P5-B1 and
  independent verification; await separate explicit reviewer direction.
  Preserve P4-B1/P4-R NATVIEW verdicts, receipts and P4-R reviewer
  qualifications.

## 3. Accepted Results (Never Overclaim)

- **P1 (`pilot/transfer/p1/`, commit `e01a058`):** 288 CPU configurations,
  independent replay PASS. Primary B=1440 interaction `I=-0.024388`, 10/12
  participants negative, 3/3 draws negative (practical pilot screen PASS;
  not significance); B=720 `I=-0.035036`, 10/12 negative, one draw positive.
- **P2 (`pilot/transfer/p2/`, commit `5448f1d`):** P2-A audit PASS (288 refits,
  max abs prediction diff 2.37e-7); P2-B matched 3-fold selection PASS both
  budgets; P2-C balanced full-support sampling PASS B=720 (`I=-0.02320`,
  11/12) but **FAIL primary B=1440 consistency** (`I=-0.01749`, 8/12 vs 9/12);
  fixed-alpha sensitivity does not reproduce screened B1440 interaction.
  Conclusion: selection-robust but sampling-sensitive; narrows claim to band
  power vs pretrained feature families.
- **P3 (`pilot/transfer/p3/`, commit `64ac489`):** 960 unique fit units /
  1,536 labels, independent postverify PASS 960/960. All 32 cells negative `I`
  (`-0.07283..-0.02664`), 9–12/12 negative participants, 128/128 cell-folds
  negative, 98.96% cell-draws negative; allocation-policy effect ≤0.0038 at
  B1440; placement changes magnitude not sign; effective-DF/fixed-complexity
  arms remain negative; absolute N=9 benefit positive for both representations
  at B1440. Same-cohort discovery decomposition, not causal proof. Five
  reporting-only markdown corrections in `P4_P3_CLOSEOUT_AUDIT.md`.
- **P4-B0 (`pilot/transfer/p4/`, commit `ea47437`):** 192/192 units,
  postverify PASS. Arm A `I=-0.03875` (10/12 negative, screen pass); C-fixed
  `I=-0.00516` (8/12 negative, screen fail); mean ranking reversal only in
  selected-alpha; 36/192 upper-boundary alpha selections. C-fixed absolute
  effective df changes 14.4 at B1440 → 3.6 at B360; bridge is descriptive
  budget-transport only, not causal supervision-budget isolation; no protocol
  change from bridge outcome.
- **P4-B1/P4-R technical stop:** original P4-B1 acquisition 436/436 objects,
  4,808,204,848 bytes; frozen 26-channel mapping 0/40 sessions (FT9/FT10 absent
  from 61-EEG cap). P4-R independent audit: 436/436 SHA-256 match, 40/40
  chanlocs/TSV/units/BOLD/motion; corrected strict timing 3/40 sessions/3/22
  participants (old logic 37/40); C0 count-consistent only not established;
  standard 10–20 19-channel 12/22 any-run participants (15/22 union-only);
  montage19+strict timing 1/22; fragmented≥120 joint 1/22; contiguous≥120 joint
  0/22 vs min 20/10. Technical incompatibility, **not** scientific
  falsification; no external outcome.
- **P4-S0 source/exposure qualification (2026-12-18):** ds006040 v1.0.2 source
  discrepancies recorded (paper 61 vs sidecar/README 63 cortical channels;
  paper "every 4 s" trigger vs TR 2.0 s; 360 s vs 190 TR=380 s; provider
  manifest sum 729,766,797,903 B vs snapshot declared 185,217,929,633 B;
  ds003768 sidecar 250 Hz vs README 5000 Hz, no derivatives). P4-R reviewer
  qualifications recorded in P4-S0 docs (boundary residual ≠ physical
  misalignment; 3.358 s not universal edge proof; whole-recording vs block-local
  grids may differ; montage infeasibility only three tested candidates; changed
  montage requires matched discovery bridge even with contiguous support).
  Minimal Q0/Q1 acquisition and protocol are conditional proposals only; stop.
- **P5-B0 training-only freeze (2026-12-18):** 9/9 synthetic/regression tests,
  13/13 compile checks, frozen design 192 allocations/768 outer/1,152 Arm-A
  inner partitions, exact training-only fit `run_04` and independent Stage B
  `run_04` PASS 0 failures all within predeclared tolerances (max coefficient
  diff `1.119e-16`, prediction abs diff `9.770e-15`, curve diff `0.0`, selected
  alpha exact 384/384, reference variance diff `0.0`). No locked/development
  access, no outcome scoring; future P5-B1 evaluation requirements frozen.
  (At P5-B0 close P5-B1 was not yet authorized/executed; historical status
  superseded by completed P5-B1/P6-A0.) Earlier Stage B precision failure
  preserved and repaired without tolerance/protocol change. Stop after P5-B0.
- **P5-B0-R evaluation implementation repair (2026-12-18):** all four
  reviewer findings confirmed and repaired (EEG-only Stage C/production loader;
  accepted run_04 provenance resolution/mandatory artifact hashes; actual
  receipt/fit-report/readiness/split provenance guard; Stage E target QA after
  complete prediction freeze with prediction-freeze token, private one-shot
  state, source-checksum-before-decode distinction and trace-derived flags; all
  SAP secondary metrics/descriptive CIs/rankings/per-universe/draw values).
  23/23 synthetic/adversarial tests PASS in ~60 s wall (25.15 s measured
  user+sys CPU), all 768 accepted run_04 artifact hashes/sizes re-verified
  read-only, no 768-fit rerun, original P5-B0 receipts/eval config preserved,
  superseding evaluation code/config hashes recorded separately. No real
  locked/dev access, GPU, transfer, new checkpoints, outcome scoring or
  production P5-B1 authorization/allowlist. Stop after P5-B0-R.
- **P5-B0-Q bounded real training-only production fidelity qualification
  (2026-12-19):** historical audit/freeze, real EEGLAB parser/reference exact
  parity on 3 training scans, single isolated A6000 historical CUDA-autocast
  fp16 batch-16 fresh band-power/CBraMod extraction exact feature parity (all
  metrics 0.0, all 520+800 per-dimension checks pass, 0 failures), all-768
  frozen `run_04` prediction parity exact (max abs/RMSE/relative RMSE 0.0,
  0/768 failures; no targets/outcomes/accuracy/NMSE/refit), all-15 training
  release-direct target parser/QA exact parity without token creation, and
  frozen 192-allocation budget-local reference archive independent verification
  (max abs/rel 0.0/0.0). Superseding `P5B0Q_EVALUATION_CONFIG.json`
  (`20a6c884…0010b8`) binds historical CUDA inference, frozen archive/metadata
  hashes, accepted provenance, code hashes and isolation/one-shot contract;
  legacy CPU path preserved. 27/27 synthetic/adversarial tests PASS in 61.829 s;
  accepted 768 artifacts byte-identical; resource caps satisfied; no locked/
  development access, scientific scoring or production P5-B1 files. GO
  recommendation for separate P5-B1 authorization review; STOP after P5-B0-Q.
- **P5-B1 bounded one-shot locked-test internal confirmation (2026-12-19):**
  pre-access readiness and reviewer observations resolved with frozen config/
  code unchanged; locked-test allowlist derived only after pre-access PASS;
  preserved pre-payload failed Stage C attempts resolved; successful Stage C
  EEG-only extraction 8 scans/5 participants on A6000 historical CUDA-autocast
  fp16 batch-16; Stage D frozen all 768 predictions ×8 scans target-free
  (1,578,146,304 B) + independent prediction recomputation max diff 0.0; Stage
  E executed exactly once under one-shot state consumed `SCORING_COMPLETE`
  with prediction-freeze-before-target, checksum-before-decode, exact target QA
  and frozen common-reference/budget-local archives. Primary Arm A B1440
  interaction `-0.02318298013940363`, 5/5 participant interactions negative,
  exact sign-flip one-sided p=.03125 (min attainable)/two-sided p=.0625,
  bootstrap 95% interval [-0.0340825722,-0.0119041190], classification
  `INTERNAL_HELD_OUT_DIRECTIONAL_CONFIRMATION_BOUNDED`; controls Arm A B720
  -0.0501193702 (4/5, p=.0625, underpowered/descriptive), C-fixed B1440
  -0.1288772172 and B720 -0.0801692915 (both 5/5, one-sided p=.03125).
  Independent read-only final verification 0 errors within pre-frozen 1e-12
  tolerance/exact counts/classification, no Stage E re-invocation/second
  scoring run. Caps satisfied (5p/8s, transfer 0 B, storage 2,452,556,252 B,
  CPU known ≈0.053 core-h/conservative ≤0.25 of 8, GPU actual 0.02111 of 0.5
  including failed pre-payload attempts, 0 refits/checkpoints/training).
  Locked-test partition EXPOSED; development untouched; bounded internal
  held-out confirmation only, no external/adequate-power/causal-pretraining
  claim; P4-S0 NO-GO and ACM MM isolation preserved. STOP after P5-B1.
- **P5-A validation audit (2026-12-18):** development participants repeatedly
  exposed in P0/F0/CBraMod/UnEBOLT/NeuroBOLT/pilot reports; locked test never
  accessed in authorized/recorded history; n=5 exact/power/bootstrap limits
  computed; ds006040 conditional role feasibility (10 exposed training-core +
  ≥10 sealed eval; sealed attrition tolerance ≤2; deterministic ID-order
  nonrandom selection; no committed continuing ACM need but sealed policy/release
  needed) and strategy comparison recorded. No P5-B execution authorized.

## 4. Active Dependencies / Evidence & Priorities

- Active primary/public evidence index: `docs/EVIDENCE_REGISTRY.md`.
  Chronology and failures: `docs/RESEARCH_HISTORY.md`.
- Active runtime/shared contracts: `pilot/protocol.py`,
  `pilot/transfer/t1/{core,data,archive}.py` (P1–P4-B0 dynamically load via
  local common modules), dynamic `pilot/p0/feature_registry.py` imported by
  `t1/data.py` after inserting `pilot/p0` on path; P0 baseline code seal v9 and
  role manifest hash `dc542c4f…` validate private caches. Do not modify these
  without invalidating/refreshing dependent receipts/results.
- Historical scripts still contract-critical: `pilot/extract.py`,
  `pilot/stage_c/{audit,features}.py`, `pilot/stage_d/tokens.py`,
  `pilot/icme/extract_frozen.py`, `pilot/cbramod/model.py`,
  `pilot/transfer/d1/{common,cache,classical}.py`; sealed in P0/F02 contracts/
  source audit. Preserve byte-identical; do not launch historical `.sbatch`.
- Active verification/replay utilities: P1 `replay/verify_gates/test_p1`, P2
  `p2_audit/p2_verify/test_p2`, P3 `p3_audit/p3_verify/test_p3`, P4-B0
  `p4b_bridge_verify/test_p4b_bridge`, P4-R `test_p4r_qualify`; P5-B0
  completed `p5b0_verify.py`, Stage A/B training-only receipts; P5-B0-R
  updated evaluation implementation `p5b0r_provenance.py`,
  `p5b1_production_loader.py`, `p5b0_guard.py`, `p5b0_statistics.py`,
  `p5b0_stage_c/d/e...py`, tests `test_p5b0.py`/`test_p5b0r.py`/
  `test_p5b0q.py`, and P5-B0-Q qualifying production config/loader/guard/
  provenance (`P5B0Q_EVALUATION_CONFIG.json`, `p5b0q_qualification.py`,
  `p5b0q_parity.py`, `p5b0q_gpu_extract.sbatch`) plus P5-B1 completed
  public-safe results/reports/receipts (`P5B1_*` under `pilot/transfer/p5/`) —
  production C/D/E bind verified historical CUDA-autocast inference, frozen
  budget-local archive and superseding code hashes; P5-B1 one-shot state is
  consumed/closed and locked-test partition EXPOSED; do not rerun Stage E or
  production without separate future authorization. P6-A1 completed bounded
  technical qualification under `pilot/transfer/p6/p6a1/`: adapters
  `p6a1_{common,data,conventional,pooling,historical_support,cbramod,labram,ubm,brainof,qualify_*}.py`,
  synthetic/contract suite `test_p6a1.py`, final independent verifier
  `p6a1_independent_verify.py` (PASS 797 checks/0 failures), frozen config/
  protocol v4, public-safe reports/matrix/ledgers/receipts
  `P6A1_*`; runtime drivers not committed; do not launch/rerun without new
  authorization and fresh receipt.
- Private roots (not committed): `.work/runs/p1-paired-allocation/`,
  `p2-allocation-robustness/`, `p3-allocation-mechanism/`,
  `p4-external-validation/` (raw/atlas/bridge/recovery),
  `.work/runs/p5b0-confirmatory/` (P5-B0 readiness/run_02/run_03/run_04
  artifacts/receipts preserved; P5-B0-Q private qualification receipts/fresh
  features/frozen archive preserved under `p5b0q/`; P5-B1 private
  authorization/readiness/allowlist, Stage C/D/E outputs, failed pre-payload
  attempt receipts, consumed one-shot state and verification receipts preserved;
  locked-test partition EXPOSED), plus
  `.work/runs/p6a1-qualification/` (P6-A1 isolated envs, downloaded/pinned
  official sources/checkpoints, frozen private receipts, qualification
  feature archives/logs/failed-attempt evidence, targeted independent A6000
  precision receipt and resource ledger; owner-only, never modify/delete or
  commit IDs/manifests/private hashes), plus historical D1/T1/P0 caches/
  checkpoints. Never modify/delete them or commit IDs/manifests.
- Preserved invalidated/historical: P0 v1 mixed pretrained/random dispatch
  result invalid; corrected v2 valid upstream. T1-E target-processing/banded
  fusion retired. D1/PRIV-fMRI/ICML exploratory or deferred; Platonic/modality
  complementarity/fusion/domain-generalization excluded from primary ICME.
- Unverified / unsupported: independent external transport, causal mechanism,
  pretraining-specific causal advantage, universal scaling, clinical use,
  publication readiness. B360 C-fixed screen failed.

## 5. Exact Next Action & Pointers

- **P6-C COMPLETE — decision `P6C_FULL_COMPLETE_INDEPENDENTLY_VERIFIED`; STOP
  after P6-C; P6-D/P7 NOT AUTHORIZED.** Public artifacts under
  `pilot/transfer/p6/p6c/`; start with `P6C_FINAL_EXECUTION_RECEIPT.json`,
  `P6C_SCIENTIFIC_DECISION.md`, `P6C_SCIENTIFIC_RESULTS.json`,
  `P6C_PREACCESS_FREEZE.json`, `P6C_REPAIR_RECEIPT.json`,
  `P6C_FULL_RESOURCE_LEDGER.md`, `P6C_P6D_SCOPE_PROPOSAL.md`. All P6-B1 and
  historical artifacts preserved byte-identically; private P6-C/P6-B1 roots
  outside Git untouched. Do not execute P6-D/P7 or rerun P6-C without separate
  explicit researcher authorization and fresh governance/protocol chain.
- **Prior completed stage — P6-A1 (historical):** P6-A1 completed bounded
  technical qualification; its authorization is consumed; P6-A1b/P6-B0/P6-B1/
  P6-C/P6-D/P7 and all subsequent stages NOT AUTHORIZED by that stage. Commit/push verified public-safe
  P6-A1 deliverables under `pilot/transfer/p6/p6a1/` and permitted
  state/registry updates on `codex/t0-transfer` (draft PR #3); verify live
  remote HEAD and PR head; preserve all P1–P5/P6-A0 historical artifacts,
  P5-B1 configurations/results/code hashes/private artifacts/frozen
  classifications, exposed locked-test status, consumed one-shot state
  (`SCORING_COMPLETE`), accepted `run_04` artifacts, P4-S0 NO-GO, NATVIEW
  infeasibility and ACM MM isolation. See
  `pilot/transfer/p6/p6a1/P6A1_VERIFICATION_RECEIPT.json`,
  `P6A1_INDEPENDENT_VERIFICATION_REPORT.md`, `P6A1_QUALIFICATION_MATRIX.json`,
  `P6A1_SOURCE_CHECKPOINT_LEDGER.json`, `P6A1_RESOURCE_LEDGER.md`,
  `P6A1_QUALIFICATION_CONFIG.json`/`P6A1_QUALIFICATION_PROTOCOL.md` (v4),
  `P6A1_NEXT_STAGE_PROPOSAL.md` and the remaining P6A1 reports.
- **Do not automatically:** proceed to optional P6-A1b REVE qualification
  (explicit license acceptance not provided; NOT AUTHORIZED), P6-B0/P6-B1/
  P6-C/P6-D/P7 or external validation; acquire dataset payloads or download
  checkpoints/build envs; launch GPU/Slurm jobs; perform scientific fitting/
  scoring or neural training; access development or exposed locked-test
  payloads; modify shared environments, historical artifacts or ACM MM. Do not
  represent P6-A1 runtime qualification as scientific BOLD-prediction utility
  or pretrained-specific advantage; F3 EEGPT and F4 REVE remain blocked
  technical gates, not negative scientific results. Preserve P4-S0 NO-GO and
  all historical receipts including preserved failed/superseded attempts.
- **Do not rerun or extend P5-B1:** its authorization is consumed, one-shot
  state is `SCORING_COMPLETE`, and locked-test partition is EXPOSED. Do not
  launch external validation, rescue experiments, additional locked-test
  analyses, new checkpoints/training/refits or manuscript-driven model changes;
  any future work requires separate explicit reviewer authorization and a fresh
  governance/protocol chain. P5-A n=5 limitations and P4-S0 NO-GO remain
  preserved.
- **Authoritative pointers:** `CURRENT_STAGE.md`, `PROJECT_SCOPE.md`,
  `docs/CROSS_PROJECT_BOUNDARY.md`, `docs/EVIDENCE_REGISTRY.md`,
  `docs/RESEARCH_HISTORY.md`, `docs/SCRIPT_REGISTRY.md`,
  `docs/LEGACY_INDEX.md`, `AGENTS.md`, `pilot/SELF_AUDIT_PROTOCOL.md`,
  `pilot/BASELINE_FIDELITY_GATE.md`, `pilot/transfer/TRANSFER_PROGRESS.md`.
  Pre-R0 full MEMORY snapshot preserved at `docs/history/MEMORY_PRE_R0.md`.
