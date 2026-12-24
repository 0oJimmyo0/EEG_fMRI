# Research History — Chronological Record

Status: historical context and failure-preserving record, not current
authorization. For current scope read [PROJECT_SCOPE.md](../PROJECT_SCOPE.md)
and [CURRENT_STAGE.md](../CURRENT_STAGE.md); for status labels and per-entry
evidence fields see [EVIDENCE_REGISTRY.md](EVIDENCE_REGISTRY.md). Historical
negative results, failed gates, repaired implementation histories and original
receipts are preserved; nothing here should be read as authorizing execution.

## P6-D-A amended mechanistic/normalization sensitivity investigation, independent replay and closeout (2026-12-21)

- **Authorization/scope:** explicit researcher Option A amendments A1–A3 after the P6-D Task-0 feasibility blocker: (A1) 4,320 scan-specific `transductive_full501` non-deployable Ridge models using held-scan-only 501-frame feature mean/scale (`std ddof=0`, zero-variance scale 1), transforming allocated training and held scan, frozen P6-B1 Arm A α per allocation, no held-target access during scaling/fitting/prediction, preserving scan→held-participant→draw→12-participant aggregation; (A2) 192 allocation-specific UBM alternative-scaler outer models with official per-channel `RobustScaler` fit on the deduplicated physical sample union of allocated training 16-s windows per source scan (each sample once; no gaps/held/unallocated samples), preserving official preprocessing/clip±20/two 8-s halves/MNI305 ChannelPositions/checkpoint/batch_frames=8/bf16 and training-only readout; (A3) revised cumulative caps CPU ≤24 core-h, A6000 GPU ≤3 GPU-h (max one concurrent, each job ≤30 min), peak new private storage ≤20,000,000,000 B, zero downloads/new checkpoints/neural training/shared-env edits/ACM MM modifications, all prior profiling/failed/diagnostic/verification attempts counted. Starting commit `501adece87235b2cb7142eccfbb0ffb8ee192c66`; frozen config `ffae2191…`; pre-access freeze `c6773f6c…` created before real-data access.
- **Task 0/pre-data gates:** public synthetic verification PASS 27/0 checks and representative real-data CPU/GPU smoke qualification PASS 18/0; original frozen historical-cluster tolerance retained. Root-cause isolation of an initial historical P6-B1 cached-feature UBM discrepancy showed official Processor `channel_positions` differs from direct montage lookup by `7.45e-9` but under official A6000 bf16 varlen attention changes features beyond tolerance; using official Processor positions reproduced cached features exactly (0.0), and capturing the official-domain float64 filtered/resampled base before the official `MneTimedArray.from_native` float32 cast gave bit-identical official windows (0.0). Fresh official vs cached and manual vs fresh official also matched exactly within the original tolerance; no tolerance was relaxed.
- **Task 1:** versioned `p6da_task1_diagnostics_v3.py` corrected the interior definition to exclude all four boundary values `{1e-7,1e3,1e4,1e5}` and added arm-specific denominators/reconciliation/near-tie definitions; all 16 representations reconciled (primary 1,296 = 432/arm × A/H/C; random 384 = 192/arm × A/C; boundary+interior = n_fits in every cell). Independent Task-1 replay PASS (`TASK1_INDEPENDENT_REPLAY_PASS`, 307,477 numeric checks/0 failures) recomputed fit geometry, standardization sensitivity, cross-participant covariance/subspace, MSE decomposition/closure/contrasts/universe-draw, prediction-target covariance/calibration and temporal autocorrelation/ESS; ill-conditioned condition-number extrema compared with documented `rtol=0.05`/`atol=1e6`, all other checks strict. Metric-specific interaction sign audit: NMSE/raw MSE/decomposition errors lower-is-better and Pearson r/R² higher-is-better (error-oriented interaction `−I`); across 30 primary and 40 random cells, `I_NMSE<0` in 30/30 and 40/40, oriented R² agreement 30/30 and 40/40, oriented Pearson agreement 29/30 primary and 40/40 random, with one genuine oriented disagreement `M1|C|B720` (`I_NMSE=-0.0023405`, `I_r=-0.0016798`); expected opposite raw signs of lower/higher-is-better metrics were not mislabelled as disagreement and the earlier LaBraM F2 metric-disagreement reading was corrected.
- **Task 2:** production extracted target-free filtered bases for 15 training-role scans and four sequential A6000 universe extraction jobs (48 allocations each; 1,114–1,286 s each, all ≤30 min), then 4,320 transductive outer models and 192 UBM alternative-scaler outer models; scoring computed 28 condition groups (24 transductive +4 UBM alternative) with decomposition closure max abs `1.33e-15`, common-reference denominator match all universes, frozen α reuse exact, constant/weak diagnostics and all 13 metrics. Independent complete-matrix replay PASS (`INDEPENDENT_REPLAY_PASS`): 4,512/4,512 records re-fit with own loaders/fitter/scorer/analysis; transductive max scaler mean/scale 0.0, singular values `3.64e-12`, coef `2.04e-16`, intercept `3.55e-15`, prediction abs `1.49e-8`/rel `6.41e-7`; UBM refit and deduplicated-union scaler provenance exact 0.0; 28-group scoring metric/diagnostic parity exact 0.0 (52,416 metric +20,160 diagnostic elements); analysis max abs `3.33e-16`; Task-1 recomputation 307,477 checks.
- **Descriptive synthesis (no confirmatory/FWER/causal/external claim):** decision label `DESCRIPTIVE_MECHANISTIC_AND_SENSITIVITY_SYNTHESIS_ONLY_NO_CONFIRMATORY_CAUSAL_EXTERNAL_CLAIM`. Conservative C1/C2/pretrained/random interaction context preserved with absolute-performance/decomposition/α-df/boundary/ESS/covariance/weak-prediction diagnostics; metric-orientation audit above; transductive NMSE change vs matched P6-B1 Arm A baseline heterogeneous across 24 groups (range `[-6.40e-5, 0.02125]`, mean `+0.00792`, negative 1/24), and C1 reference itself shifts (`|ΔG_ref_C1|` up to `0.01036`), so no uniform improvement/reference-free causal claim; UBM alternative NMSE small positive across 4 groups (range `[0.000326, 0.001138]`, mean `0.000732`), M1 interaction delta mixed by budget (`+0.000564` B1440, `-0.000563` B720), non-primary and not a replacement for official full-record preprocessing; weak Pearson ROI counts average `9.18/64` with constant-prediction ROI count `0`; F1 CBraMod pretraining-specific benefit remains not established and no M1/M2 pretraining claim is made; all negative/contradictory/random-seed findings reported without rescue. External replication proposal issued only as NOT AUTHORIZED/NOT EXECUTED.
- **Closeout/resources/repairs:** versioned repairs 001–009 preserved freeze-bound originals byte-identically and counted all failed/cancelled attempts/verifications (`P6DA_REPAIR_RECORD.md`), including Task-1 `NS` NameError, filtered-base precision/positions repair, boundary/interior correction, condition-number replay tolerance, score final-ledger import failure (attempt-1 outputs preserved and v2 exact-reproducible), report metric-orientation correction, closeout report stop-boundary guard/event reconciliation, and scientific-decision placeholder f-string fix. Final closeout PASS (`P6DA_FINAL_EXECUTION_RECEIPT.json`: 47 checks/0 failures, 17 deliverables verified, fresh contract tests 5/5, public-safety scan 58 files clean); final cumulative resources CPU `5.475769`/24 core-h, A6000 GPU `1.484734`/3 GPU-h (max one concurrent; max job `1,286.1 s` ≤30 min), private storage `8,026,677,721`/20,000,000,000 B; 45 ledger events including 9 failed attempts; zero downloads/new checkpoints/neural training/shared-env edits/ACM MM changes. Preserve P6-B1/P6-C/historical artifacts byte-identically, development CLOSED, former locked-test EXPOSED/unavailable, ACM MM isolation, F3/F4 blockers, UBM/Brain-OF limitations, P7-A1a `TECHNICAL_NO_GO`; **STOP after P6-D; P7 remains NOT AUTHORIZED.**

## P6-D Task-0 scope restoration and feasibility blocker before real-data execution (2026-12-20)

- **Authorization/scope:** explicit researcher prompt accepted `P6C_FULL_COMPLETE_INDEPENDENTLY_VERIFIED`, rejected the latest P6-C P6-D analysis/documentation-only proposal as insufficient, and restored the original amended P6-B0/P6-B0-A mechanistic P6-D scope (Task 1 geometry/readout diagnostics; Task 2 exactly 1,152 transductive_full501 non-deployable fixed-alpha outer refits + 192 qualified UBM_fullrecord_vs_training_scaler outer refits = 1,344 outer fits; calib64_disjoint removed/no 52-frame substitute; Task 3 descriptive synthesis; separate P6-D caps CPU≤12 core-h, A6000 GPU≤1 GPU-h max1 concurrent, private storage≤10 GB, zero downloads/checkpoints/neural training/shared-env/ACM MM edits). Starting commit `74c2a83be082f84d10dd26b9b0e26789cbf7cd09`; P6-B1/P6-C/historical artifacts read-only/preserved.
- **Task 0:** recorded P6-D authorization/transition in `CURRENT_STAGE.md` before work; created `pilot/transfer/p6/p6d/P6D_FROZEN_CONFIG.json` recovering exact P6-D estimands/diagnostics/resource/verification requirements; audited official UBM Processor/EegExtractor normalization pipeline (notch `[50,60]`→FIR0.1–75→200 Hz→full-record RobustScaler→window extraction→clip±20→float32; synthetic official parity vs manual full-record filtered/resampled+RobustScaler+clip max abs `4.77e-7`, rel `1.46e-7`). No real-data P6-D extraction/target decode/fitting/scoring/intervention execution or pre-access freeze occurred.
- **Feasibility verification/blocker:** synthetic official UBM A6000 throughput measured `136.2 frames/s` at frozen batch_frames=8 and `135.8–143.1 frames/s` across batch8–256 (model load ~28–30 s). Literal per-allocation UBM alternative scaler requires 568,080 support frames (1,136,160 8-s half-window encodes) across 192 allocations → forward-only 66.2–69.5 min (1.10–1.16 GPU-hours) before overhead, exceeding the 1 GPU-hour cap; two profile jobs consumed 0.0286 GPU-h. Literal per-allocation replay feature storage `3,490,283,520 B` conflicts with the frozen `46,172,160 B` single-cache line. Also unresolved: transductive_full501 multi-scan pooling (per-scan scaler implies 4,320 refits/models vs frozen 1,152; one model per allocation requires unspecified aggregation of 4/4/4/3 held scans) and exact UBM allocated-segment sample definition. Decision **`P6D_BLOCKED_FEASIBILITY_BEFORE_REAL_DATA_EXECUTION`**; no methodology silently changed; stop before real-data access pending explicit researcher decision on clarified/reduced scope and/or increased GPU/storage caps. Synthetic-only usage CPU `0.048611`/12 core-h, A6000 GPU `0.028611`/1 GPU-h, storage ~10 KB/10 GB; zero downloads/checkpoints/neural training/shared-env/ACM MM edits. Public-safe blocker reports/receipts/ledger under `pilot/transfer/p6/p6d/`; external-replication proposal `NOT ISSUED`; geometry/intervention results/independent replay/scientific decision not generated due to blocker. Preserve P6-B1/P6-C/historical artifacts, development CLOSED, former locked-test EXPOSED/unavailable, ACM MM isolation, F3/F4 blockers, P7-A1a `TECHNICAL_NO_GO`; **STOP; P7 NOT AUTHORIZED.**

## P6-C bounded architecture-matched random pretraining controls, independent replay and closeout (2026-12-20)

- **Scope/authorization:** explicit researcher P6-C Tasks 0–4 authorization after verified `P6B1_FULL_COMPLETE_INDEPENDENTLY_VERIFIED`; recorded in `CURRENT_STAGE.md` before real-data access; starting commit `0fc739906c33c1b6fbd9c73c4d389dcd07d01e54`; F1 CBraMod/F2 LaBraM Base × seeds `[11,23,47,89,137]` fully random downstream; unchanged 192 P6-C allocations subset of frozen manifest; separate cumulative caps CPU ≤12 core-h, A6000 GPU ≤4 GPU-h (max one concurrent, ≤30 min/job), peak new P6-C storage ≤10,000,000,000 B, zero downloads/new checkpoints/neural training/shared-env edits/ACM MM changes; all failed/cancelled attempts counted; STOP after P6-C; P6-D/P7 NOT AUTHORIZED. Prior P6-B1/P6-B0/P6-A1/historical artifacts preserved byte-identically.
- **Task 0/1:** fresh P6-C config (`8b756135…`) and pre-access freeze (`3e5f8d7d…`) before real data bound all code/source/seed/initialization/role/resource/tolerance contracts and P6-B1 reuse hashes. Official-source random construction (CBraMod official `CBraMod()` + `proj_out=Identity` with fixed zero `mask_encoding`; LaBraM official `labram_base_patch200_200(num_classes=0,use_mean_pooling=False,init_values=0.1)` released TemporalConv forward not instantiating VQ-NSP quantizer/tokenizer) under exact RNG seed protocol, zero checkpoint/load_state_dict calls, zero learned tensors equal pretrained; same-seed deterministic/distinct seeds; synthetic qualification PASS 90/0; independent verification PASS 328/0 after post-repair refresh. Pre-real-data repairs recorded in `P6C_REPAIR_RECORD.md`: verifier assertion-only attempt1 failure preserved; setup attempt1 cancelled by static self-test literal scan; setup attempt2 failed on reuse alias check bug in `p6c_common.py`; fixed and Task-1 refreshed with pre-repair receipts preserved.
- **Task 2:** target-free extraction of 10 random 19ch ordered 800-d encoders on all 15 training-role scans =150 caches/241,160,700 B (fresh-decode repeats 0; support geometry/19ch finite/state unchanged; no targets opened; no checkpoint/tokenizer loaded); post-freeze versioned repair 001 added missing `import json` summary print after all F1 outputs; F2 used v2. Independent cache verification PASS `CACHE_VERIFICATION_PASS` 1,787 checks/0 failures (hash/bytes/meta/state/repeat/support, fresh EEG-only raw geometry all 15 scans, role/target-free; repair 002 clean v2 rerun after same print fix). Representative readout pilot PASS `PILOT_VERIFICATION_PASS`: 4 representative allocations spanning B1440/B720/N3/N9 ×10 encoders ×Arms A/C; 40 inner selections/120 inner fold partitions/80 outer configs/1,640 solves-or-equivalent; 40/40 exact selected alphas; sklearn/prediction/metric parity max 0/2.81e-8/0.
- **Task 3:** exact random matrix executed in 40 private shards: **3,840 outer fit configurations / 5,760 inner fold partitions / 78,720 Ridge solves-or-equivalent** over 10 encoders ×192 P6-C allocations ×Arms A/C (artifacts 1,647,329,280 B; predictions 1,846,886,400 B; repair 003 preventive import fix in matrix v2). P6-B1 F1_ordered/F2_ordered pretrained results reused read-only only after exact hash/identity checks, common-reference denominator hash match all universes and independent re-scoring of 768 P6-B1 prediction records (16 reused groups; no refit). Production scoring computed 96 condition groups (80 random +16 reused), all 13 metrics, decomposition, evaluator-only denominators, alpha/df/boundary and constant/weak diagnostics, participant/fold/draw consistency and descriptive G/J analysis; failed scoring attempt due random group-key variant mismatch (repair 004) counted with no outputs, clean v2 PASS 3,840/768 records.
- **Task 4 independent replay:** separate independent implementation re-fit all 3,840 records and scored/analyzed 96 groups without production fitting/scoring oracle: `INDEPENDENT_REPLAY_PASS` (40/40 units zero failures; exact 0 parity maxima for scaler/coefficients/intercepts/singular values/predictions/curves/achieved-df/metrics/diagnostics/analysis; Arm C target rel 6.17e-16; 1,920/1,920 Arm A selected alphas exact; reused 768 records/16 groups parity 0). Failed replay attempt 1 (repair 005) was only a final mask check over all 96 slots before pretrained fill; counted (759.16 s ×8) and v2 PASS (648.54 s ×8). Bounded descriptive scientific outcome: across 8 architecture×budget×arm cells J mean positive 1/8 and negative 7/8; all |J mean| <0.01; participant J mixed-sign 8/8; per-seed J_seed not uniformly same-sign 6/8; F1 random lower r (`~0.16–0.20` vs `~0.24–0.27`) and higher NMSE than pretrained; F2 differences smaller and contradictory in sign across NMSE/r/R²; random alpha boundary hits 27/80 groups; constant/near-constant ROI fractions 0; all metrics/decomposition/alpha/df/prediction variance/weak diagnostics reported for every seed without selection/n=60/FWER/causal/external/pretraining overclaim. Public `P6C_SCIENTIFIC_RESULTS.json` and `P6C_SCIENTIFIC_DECISION.md`.
- **Final closeout/resources:** versioned repair 006 fixed closeout benign runtime aggregate-key check (failed closeout attempt counted; v2 PASS). `P6C_FINAL_EXECUTION_RECEIPT.json` decision **`P6C_FULL_COMPLETE_INDEPENDENTLY_VERIFIED`**, 61 checks/0 failures, fresh contract tests 5/5, 21 deliverables verified, public-safety scan clean, P6-B1 reuse hashes reverified, private/public consistency verified; final cumulative resources CPU `5.316056`/12 core-h, A6000 GPU `0.180510`/4 GPU-h, private P6-C storage `3,755,947,039` B/10 GB; zero downloads/new checkpoints/neural training/shared-env edits/ACM MM changes. Preserve development CLOSED, former locked-test EXPOSED/unavailable, ACM MM isolation, F3/F4 blockers, UBM/Brain-OF limitations, P7-A1a `TECHNICAL_NO_GO`; **STOP after P6-C; P6-D/P7 NOT AUTHORIZED** (P6-C P6-D bounded proposal only, not executed).

## P6-B1 full amended frozen scientific matrix, independent replay and closeout (2026-12-20)

- **Scope/authorization:** explicit researcher full P6-B1 Tasks 0–4 authorization after verified `SMOKE_GATE_PASS`; recorded in `CURRENT_STAGE.md` before full real access; starting verified commit `bee91aeaa7e256851127a02051bd0956c0e09bf9`; cumulative caps CPU ≤24 core-hours, A6000 GPU ≤6 GPU-hours (max one concurrent, ≤30 min/GPU job), peak private storage ≤40,000,000,000 B, zero downloads/new checkpoints/neural training/shared-env edits/ACM MM changes; STOP after full P6-B1; P6-C/P6-D/P7 NOT AUTHORIZED. Prior P6-B0/P6-B0-R/P6-B0-A and P6-B1 smoke artifacts preserved byte-identically; unchanged 432-allocation/100-inner-partition manifest reused.
- **Task 0/1:** fresh full pre-access freeze (`9db8403e…`) bound original config (`dac7aff7…`), code hashes, training-role predeclaration/allowlist (15 training-role scans/12 participants), source/checkpoint/environment identities and cumulative smoke baseline before real access. Complete target-free 15-scan/15-variant caches (60 files/316,064,280 B) independently verified before fitting: `FULL_CACHE_VERIFICATION_PASS`, 1830 checks/0 failures; repeats `0`; historical 26ch parity C1 max `1.91e-6`, C2 cov `0`, F1 `0`, F2 `2.38e-6`, zero failing elements; source/checkpoint/loaded-state/environment identities verified.
- **Task 2 production:** representative larger-budget/N6/N9 pilot PASS (`FULL_PILOT_VERIFICATION_PASS`, 108/108 exact selected alphas, 192 outer fit configurations, 324 inner fold partitions, 0 failures; sklearn coef/pred max `3.36e-17`/`9.89e-09`). Exact full matrix across 84 shards executed with SVD reuse: **20,736 outer fit configurations / 34,992 inner fit partitions / 475,632 Ridge solves-or-equivalent**; 432 condition groups/207 contrasts/13 metrics; 9,610,099,200 B artifacts and 9,973,186,560 B predictions in private namespace. Pre-score validation verified all 20,736 record/partition/held-scan/fit-scan/prediction/artifact identities/hashes before target loading and outer-held scoring. Production scoring computed evaluator-only common-reference denominators, budget-local diagnostics, decomposition closure, ROI summaries, alpha/df diagnostics, sign-flip/Holm diagnostics and provisional amended A1 classifications. Versioned repairs preserved original freeze-bound files: failed scoring attempt 1 (58 s / 0.016111 core-h counted, no outputs) due to misplaced artifact byte-coverage completeness check fixed in `p6b1_full_score_v2.py` (regression 11/0); replay preflight hash-key lookup fixed in `p6b1_full_replay_v2.py` before submission (no job/resource consumed); original scripts preserved byte-identically; `P6B1_FULL_REPAIR_RECEIPT.json`.
- **Task 3 independent replay:** separate independent implementation (`p6b1_full_replay_v2.py`, own target/feature loaders, own StandardScaler/PCA/SVD-Ridge/fixed-df/inner selection/prediction/metrics/aggregation/sign-flip/classification; no production fitting/scoring oracle) replayed all 84 shards/20,736 records and compared against persisted artifacts/predictions/scoring using frozen tolerances. Result **`INDEPENDENT_REPLAY_PASS`**, 19 check categories/0 failures; exact `0` maxima for artifact arrays, predictions, selection curves, metric arrays, ROI metrics and condition/contrast aggregation; Arm C fixed-df target rel max `6.17e-16`; 14,256 non-Arm-C selected alphas exact; common-reference denominators independently rebuilt and hash-matched; zero technical invalidations.
- **Task 4 scientific decision/outcome:** all 10 primary Arm A contrasts retained; amended A1 exploratory labels C2/F1/F2/M1/M2 `DISCOVERY_COHORT_SUPPORTED_EXPLORATORY` (B1440 I -0.0391/-0.0475/-0.0419/-0.0419/-0.0605; B720 I -0.0245/-0.0321/-0.0291/-0.0166/-0.0309; B1440 negative participants 10/12,12/12,11/12,10/12,12/12; all four B1440 fold means negative). Bounded descriptive statement permitted only as representation-family-dependent allocation interactions under bundled frozen pipelines within the 12-participant NeuroBOLT discovery cohort; no confirmatory/FWER/causal/external/population-generalization/pretraining-specific claim. Explicit negative/sensitivity results without rescue: M1 Arm C fixed effective df fails criteria (B1440 I -0.00562, 7/12 negative, fold mean +0.0119); M1/M2 substantial upper-alpha-boundary saturation (Arm A boundary hits 574/104/162 and 239/72/612 of 1,296; Arm H 1e3 hits 277/432 and 308/432); global/native Arm A pooling attenuates interactions toward zero while Arm C global strongly negative; M2 absolute NMSE >1 in every primary Arm A condition (1.0025-1.0121) with near-zero/slightly negative G_M2; historical 26ch bridge Arm A preserves F1/F2/C2 negative directions separately; Arm H nearly identical and PCA64/128 preserve patterns; sign-flip/Holm assumption-conditional exploratory diagnostics only not gates; all prespecified/supporting/control outcomes reported in `P6B1_SCIENTIFIC_RESULTS.json` and `P6B1_SCIENTIFIC_DECISION.md`. Proposed P6-C F1/F2 five-seed architecture-matched random-control scope documented in `P6B1_P6C_SCOPE_PROPOSAL.md` only (NOT executed/NOT authorized).
- **Resources/final closeout:** cumulative including prior smoke, failed scoring attempt 1 and verification/closeout events: CPU `16.183989`/24 core-hours, A6000 GPU `0.285485`/6 GPU-hours (max one concurrent; all GPU jobs ≤30 min), private full storage `20,014,859,469` B plus preserved smoke `125,149,372` B (≈20.14 GB ≤40,000,000,000 B cap); zero downloads/new checkpoints/neural training/shared-env edits/ACM MM changes. Final closeout `P6B1_FULL_EXECUTION_RECEIPT.json`: 166 checks/0 failures, decision `P6B1_FULL_COMPLETE_INDEPENDENTLY_VERIFIED`, fresh contract tests 13/13 and synthetic 190/0 PASS, public safety scan clean; preserve development CLOSED, former locked-test EXPOSED/unavailable, ACM MM isolation, F3/F4 blockers, P7-A1a `TECHNICAL_NO_GO` and all historical artifacts. **STOP after full P6-B1; P6-C/P6-D/P7 NOT AUTHORIZED.**

## P6-B1 Tasks 0–2 production implementation and predeclared real-data smoke gate (2026-12-20)

- **Authorization/scope:** researcher P6-B1 prompt Tasks 0–2 only from verified
  base commit `2e20af3bb4ab69158841a812d0dc7db28e311770`; cumulative caps
  CPU≤24 core-h, A6000 GPU≤6 GPU-h max1 concurrent ≤30 min/job, peak private
  storage≤40,000,000,000 B, zero payload/checkpoint/source/dependency downloads,
  zero neural training/shared-env edits; all failed attempts counted. STOP after
  Task 2; full scientific P6-B1 execution/P6-C/P6-D/P7 NOT AUTHORIZED.
- **Task 1 production implementation:** public-safe P6-B1 config/stack/tests
  under `pilot/transfer/p6/p6b1/`: fail-closed private-root/role/predeclaration
  guards, target-free EEG extraction reusing P6-A1 adapters/preprocessing for
  all six 19ch primary+supporting variants and 26ch bridge C1/C2/F1/F2,
  separate training-role target loader, SVD-reuse/sklearn-compatible
  Ridge/PCA/fixed-df nested-CV fitter and scoring/common-reference/decision-rule/
  matrix utilities. Synthetic tests 13/13 PASS; pre-real-data independent
  implementation verifier PASS 56 checks/0 failures
  (`IMPLEMENTATION_READY_FOR_REAL_DATA_SMOKE`). Pre-access fresh private
  predeclaration/allowlist and public freeze bound P6-B0-A config/ledger/
  manifest, source-checkpoint-environment identities, role guards and smoke
  allocation `u1-d00-B360-N3` before real-data access.
- **Task 2 real-data smoke gate:** extraction smoke on three predeclared
  training-role scan aliases all required variants (target-free structural
  separation); official model/source/checkpoint/loaded-state identities
  verified; deterministic repeats observed `0.0`; independent historical 26ch
  parity max abs diffs C1 `9.54e-07`, C2 cov `0.0`, F1 `0.0`, F2 `2.38e-06`
  within tolerances. Readout smoke on predeclared allocation across 15 feature
  sets ×13 α: worst production parity pred abs `4.76e-08`, coef `3.47e-18`,
  intercept/selection curve/scaler `0.0`, achieved df `2.84e-14`, Arm C target
  rel `3.70e-16`, α norm rel `8.57e-16`, PCA64/128 on frozen six primary
  families explained ratio `1.67e-16`/pred `1.41e-09`, common-reference
  isolation/inverse scaling error `2.22e-16`/fit change `0.0`; 11 authorized
  outer-fit training-role targets checksum-before-decode/ROI/frame QA, no
  persistence, no outer-held/dev/exposed-test access; role/guard mutations fail
  closed; matrix accounting 20,736/34,992/475,632 verified (full matrix not
  executed). Fresh independent smoke verifier PASS 662 checks/0 failures,
  decision **`SMOKE_GATE_PASS`**: 15/15 ArmA/H independent sklearn selected-alpha
  matches, 6/6 PCA64 and 6/6 PCA128 matches, curve max diff `0.0`, ArmC outer
  α/df parity, outer parity 15/15, independent target decode 11, fresh tests
  PASS.
- **Failed attempts/repairs:** extraction attempt1 invalidated by structural
  inspection finding conventional C1 historical parity key mismatch/skipped
  check; archived privately, code repaired, fresh implementation verification
  PASS, all four extraction jobs rerun attempt2. Readout attempt1 failed before
  results on summary-key typo; attempt2 failed after six primary variants on
  PCA scope incorrectly applied outside six primary families; both repaired
  with fresh implementation verification and logs preserved/counted. Verifier
  script path/C2-slice/self-pattern bugs repaired without production/cache/
  result change; one verifier job cancelled immediately for report wording typo
  and counted. No invalidated result used.
- **Resources/stop:** recorded smoke events ≈0.2207 CPU-core-h / ≈0.0966 A6000
  GPU-h (+conservative uncounted/interactive estimate <0.40 CPU-core-h), private
  storage ≈125 MB; conservative full-run projection ≈10.01 CPU-core-h≤24,
  ≈1.36 GPU-h≤6, ≈25.26 GB≤40 GB within caps but NOT authorization. Preserve
  P6-B0/P6-B0-R/P6-B0-A bytes, development CLOSED, former locked-test
  EXPOSED/unavailable, ACM MM isolation, F3/F4 blockers, P7-A1a
  `TECHNICAL_NO_GO`/deferrals and all historical artifacts. **STOP after Task
  2; full P6-B1 and P6-C/P6-D/P7 NOT AUTHORIZED.**

## P6-B0-A approved versioned protocol amendment and final readiness (2026-12-20)

- **Authorization/scope:** approved versioned protocol amendment A1–A4 from
  verified base commit `a0300e5e0d12ad8361e6fadbc20fecd522948782`; planning/
  source/metadata-reuse/synthetic verification only, ≤4 CPU-core-hours,
  ≤500 MB new private storage, zero GPU/real feature extraction/target decode/
  scientific fitting/scoring/payload/checkpoints/shared-env edits; P6-B0 and
  P6-B0-R preserved byte-identically; no substantive amendment outside
  researcher-approved A1–A4; STOP after P6-B0-A.
- **Versioned amendment artifacts:** `P6B0A_FROZEN_CONFIG.json` (schema
  `p6b0a-frozen-config-v1`, SHA-256
  `94118b5733d1aa03c431898f80f2f19630c9e77dbc62718316bf26e98a95cb75`),
  `P6B0A_STATISTICAL_ANALYSIS_PLAN.md`, `P6B0A_RESEARCH_PLAN.md`,
  `P6B0A_MECHANISTIC_ANALYSIS_PLAN.md`, `P6B0A_RESOURCE_LEDGER.json`/`.md`
  (SHA-256 `582805335c0c55e5f56f682aa9569a84604bff7bb3a3384795420cf0b04484f0`),
  `P6B0A_P6B1_EXECUTION_PROPOSAL.md`, `P6B0A_AMENDMENT_RECORD.md`, reference/
  tests/independent verifier and fresh verification report/receipt under
  `pilot/transfer/p6/p6b0-amendment/`. Unchanged P6-B0 allocation manifest
  (432 allocations/100 inner partitions, SHA-256
  `692ff8d12b58274d1e4c2ac905ab1c0bd8f951e79edae36676e0f6f7ae44215b`) reused
  byte-identically with no copied manifest; preserved config sections match
  P6-B0 exactly.
- **Applied amendments:** A1 removed formal significance/FWER gates and defined
  `DISCOVERY_COHORT_SUPPORTED_EXPLORATORY` per representation iff
  `I_r(1440)≤−0.01` inclusive, `I_r(720)<0` strict, ≥9/12 strictly negative
  B1440 participant interactions, all4 B1440 outer-fold means strictly
  negative, and no technical invalidation; all10 primary contrasts/controls
  retained; exact2^12 sign-flip/Holm diagnostics retained only as labeled
  assumption-conditional exploratory non-gating diagnostics; no confirmatory/
  FWER/post-hoc rescue. A2 removed infeasible 64-frame calibration intervention
  entirely with no52 substitute, retained transductive_full501 + qualified UBM
  normalization sensitivity, and recalculated P6-D to1,152+192=1,344 outer
  fits/refined raw `1,371,128,832 B`/removed calibration `1,105,446,912 B`.
  A3 bound bridge-inclusive **20,736 outer fits/34,992 inner partitions/
  475,632 Ridge solves or equivalent**; independently reconciled storage:
  refined bridge-inclusive raw **`20,109,934,944 B`** vs P6-B0 stated
  `20,054,369,376 B` net **+55,565,568 B** = bridge fit correction
  `+308,219,904 B` − base fit refinement `−252,654,336 B` (plus documented
  `6,912 B` rounded-average anchor), P6-C label discrepancy `37,847,040 B`/
  refined raw `3,840,895,680 B`, headroom under proposed40GB cap
  `19,890,065,056 B`; froze mandatory extraction/readout smoke gate and exact
  numeric tolerances (SVD reuse+independent sklearn parity, PCA train-only,
  common-reference counterfactual invariance, exact manifest/guards) not
  executed; proposed P6-B1 caps CPU≤24 core-h/A6000≤6 GPU-h/storage≤
  40,000,000,000 B/max1 concurrent GPU remain `PROPOSED_NOT_AUTHORIZED`.
  A4 clarified bundled representation-family pipelines, restricted future
  pretraining-specific comparisons to F1 CBraMod/F2 LaBraM architecture-matched
  P6-C controls only subject to technical qualification, and preserved UBM/
  Brain-OF/preprocessing/licensing/overlap/external-limitation/F3/F4/P7-A1a
  NO_GO boundaries.
- **Verification/resources/decision:** production synthetic tests 22/22 PASS;
  independent verifier PASS **298 checks / 0 failures** (`P6B0A_VERIFICATION_RECEIPT.json`);
  private review root~33.5 KB (<0.1 MB of 500 MB cap), conservative CPU<0.25
  of4.0 core-h, GPU0/payload0/checkpoints0; failed attempts preserved
  privately. Final decision **`READY_FOR_P6_B1_AUTHORIZATION` (amendment
  readiness only)**; P6-B1/C/D/P7 remain NOT AUTHORIZED. P6-B1 still requires
  separate explicit researcher authorization, approved caps, production
  extraction/cache/nested-CV fitter/independent replay implementation, fresh
  pre-access readiness receipts and mandatory smoke-gate PASS. Preserve
  development CLOSED, former locked-test EXPOSED/unavailable, ACM MM
  isolation, ds006040/NATVIEW/P4-S0 blockers and all historical artifacts.
  **STOP after P6-B0-A.**

## P6-B0-R targeted statistical, temporal-support and execution-readiness audit (2026-12-20)

- **Authorization/scope:** targeted audit from verified base commit
  `82d7e102b787932a010ec5d8ecf5ec9e5b538866`; planning/source/metadata/
  synthetic verification only, ≤4 CPU-core-hours, ≤500 MB new private storage,
  zero GPU/real feature extraction/target decode/scientific fitting/scoring/
  payload/checkpoints/shared-env edits; P6-B0 preserved byte-identically;
  no substantive amendments applied; STOP after P6-B0-R.
- **Statistical finding:** peer-reviewed CV-dependence/paired-inference/
  sign-flip/Holm sources (Bengio & Grandvalet 2004; Nadeau & Bengio 2003;
  Dietterich 1998; Demšar 2006; Holm 1979; Phipson & Smyth 2010; Hemerik &
  Goeman 2017/2018) plus design audit show exact2^12 sign-flip enumeration is
  arithmetically exact only under assumed sign invariance, not statistically
  exact under shared four-fold models/overlapping9-participant universes;
  correlated-null simulation gives nominal0.05 single/Holm rejections
  0.0494/0.0412 at rho0, 0.1310/0.2792 at rho0.5, 0.1733/0.4824 at rho0.8,
  0.1988/0.6012 at rho0.95. Holm FWER premise invalid; primary supported-claim
  and progression rules require proposed amendment A1 (assumption-conditional
  exploratory effect-size/consistency criteria).
- **Calibration-support finding:** synthetic historical index audit + read-only
  aggregate metadata/historical support records confirm proposed P6-D
  `calib64_disjoint` is infeasible: labels34..39 and542..548 (13/64) overlap
  evaluated support raw windows; only51/64 raw-window-disjoint; max off-support
  raw-window-disjoint52 = labels8..33+549..574; all off-support frames also
  coupled through full-record resampling/0.5-Hz FIR and UBM full-record
  RobustScaler. Proposed A2 removes `calib64_disjoint` (recommended) or
  relabels optional52 non-independent diagnostic; primary P6-B1 unchanged.
- **Implementation/resource finding:** bridge-inclusive matrix verified
  20,736 outer fits/34,992 inner partitions/475,632 Ridge solves or equivalent;
  P6-B0 machine config records only base17,280/29,808/404,784; bridge fit
  artifact estimate understated308,219,904 B; refined bridge-inclusive raw
  storage20,109,934,944 B vs stated20,054,369,376 B (<40GB proposed cap);
  SVD-reuse vs sklearn parity max0.0, historical style diff≤1.07e-14,
  fixed-df max rel error3.70e-16, PCA parity8.67e-19, profile fit CPU≈2.56h
  (conservative P6-B1 estimate≈6.84h); proposed A3 corrects resource
  traceability and predeclares mandatory real-data smoke gate/numeric replay
  tolerances. Proposed A4 clarifies bundled representation-family vs
  architecture/pretraining/regularization/preprocessing claims (F1/F2-only
  random controls; UBM/Brain-OF limitations; P7-A1a NO_GO preserved).
- **Verification/resources/decision:** 12/12 synthetic tests PASS; independent
  verifier PASS **102 checks/0 failures**; bounded audit run wall32.05s/
  CPU31.78s; private review root~16.5KB, conservative CPU<0.25 of4.0 core-h,
  GPU0/payload0/checkpoints0. Decision **`AMENDMENT_REQUIRED`**; researcher
  must approve/revise/reject A1–A4 via versioned P6-B0-A amendment before any
  P6-B1 authorization, fresh smoke gate/caps/readiness receipts. P6-B1/C/D/P7
  remain NOT AUTHORIZED. Preserve development CLOSED, former locked-test
  EXPOSED/unavailable, ACM MM isolation, ds006040/NATVIEW/P4-S0 blockers,
  F3/F4 blockers and all historical artifacts. **STOP after P6-B0-R.**

## P6-B0 scientific protocol freeze and execution readiness (2026-12-20)

- **Authorization/scope:** planning, source inspection, metadata-only allocation
  preparation and synthetic implementation verification only from verified
  base commit `61340753c36547be3aedf0f7ce13016765b9663b`; ≤4 CPU-core-hours,
  ≤500 MB new private storage, 0 GPU, 0 neural payload, 0 checkpoints;
  no real feature extraction, model inference, BOLD target decoding,
  scientific fitting/scoring, shared-environment edits or ACM MM changes.
  P7-A1a `TECHNICAL_NO_GO` accepted; P7-A1a-R/P7-A1b deferred without
  permanently retiring ds003768; unresolved causal explanations preserved as
  hypotheses.
- **Frozen design:** existing 12-participant/15-training-scan NeuroBOLT
  discovery cohort only (dev CLOSED; former locked-test EXPOSED/unavailable);
  all six P6-A1-qualified families C1,C2,F1,F2,M1,M2 with EEGPT/REVE blocked;
  common 19-channel primary comparison + separate historical 26-channel bridge
  C1/C2/F1/F2; B1440/B720 primary budgets + B360 supporting; N3 vs N9 primary
  allocation + N6 supporting; four participant-disjoint outer folds×12 draws
  balanced AG(2,3) BIBD N3 / complement N6 / all-nine N9 allocations with
  matched contiguous 501-frame full-support windows and identical manifests
  across representations; participant-disjoint 3-fold nested validation;
  extended 13-point normalized-alpha grid + historical 11-point sensitivity +
  Arm C fixed effective-df rho0.01 + training-only PCA ranks64/128;
  common-reference participant/ROI macro NMSE primary with supporting
  raw MSE/budget-local NMSE/Pearson r/R²/bias/prediction variance; preserved
  P5 sign convention `G_r=NMSE_r(N3)−NMSE_r(N9)`, `I_r=G_r−G_C1` (negative I
  means smaller diversity benefit relative to C1, not necessarily better
  absolute prediction). Primary family 10 tests (5 non-reference
  representations×2 primary budgets) with Holm FWER0.05, exact 2^12 sign-flip
  participant-level tests, practical magnitude |I|≥0.01, participant
  consistency ≥9/12, full participant/training-universe/draw/ROI uncertainty
  reporting; F1/F2 five-seed random-control plan (P6-C); mechanistic/
  normalization/UBM RobustScaler plan (P6-D); no independent-cohort or causal
  claims.
- **Deliverables/verification:** public-safe deliverables under
  `pilot/transfer/p6/p6b0/` include literature/novelty audit, research plan,
  SAP, frozen config (`3ef118584accb3e46152afc2d6a12351edb150bb0a41ce3a47529c476f3bab92`),
  representation contracts, anonymized 432-allocation manifest
  (`692ff8d12b58274d1e4c2ac905ab1c0bd8f951e79edae36676e0f6f7ae44215b`),
  mechanistic plan, resource plan, prospective resource-report erratum,
  verification report/receipt, P6-B1/C/D proposal, protocol/reference utilities,
  synthetic tests and independent verifier. Production tests 29/29 PASS;
  deterministic manifest check PASS; independent verifier PASS **130 checks /
  0 failures** (decision `READY_FOR_P6_B1`, planning readiness only).
- **Resources/governance:** P6-B0 private root 18,873 B apparent, conservative
  CPU <0.25 of 4.0 core-h, GPU0/payload0/checkpoints0/shared-env0; fresh
  read-only quota snapshot recorded; unrelated active job `15455151` untouched.
  Recalculated P6-B1/C/D matrix counts/storage/runtime and proposed caps
  (P6-B1 CPU24/GPU6/storage40GB; P6-C CPU12/GPU4/storage10GB; P6-D
  CPU12/GPU1/storage10GB—all NOT AUTHORIZED) plus prospective erratum for
  prior resource-report discrepancies (P6-A1 pre-correction receipt summary,
  P7-A1a pre-payload vs final source/dependency snapshot, superseded P6-B1/C/D
  projections) recorded without modifying historical artifacts. Proposed P6-B1
  scope is in `P6B0_NEXT_STAGE_PROPOSAL.md` and is **NOT AUTHORIZED**; preserve
  P4-S0 NO-GO, NATVIEW infeasibility, ds006040 restrictions, NeuroBOLT
  development CLOSED/former locked-test EXPOSED, ACM MM isolation, EEGPT/REVE
  blockers and all historical P1–P7-A1a artifacts. **STOP after P6-B0.**

## P7-A1a bounded three-participant ds003768 EEG–fMRI technical pilot (2026-12-20)

- **Authorization/scope:** bounded P7-A1a technical pilot only, starting from
  P7-A0 closeout commit `ae8420a6e159756e2340eae64b8f3d4e9d259258` on
  `codex/t0-transfer`; exactly three metadata-selected technical-pilot exposed
  participants, one rest run each, task-local isolated env, ≤2 GB payload/source,
  ≤20 GB storage, ≤24 CPU-h including failed attempts, 0 GPU/checkpoints.
  No scientific fitting/scoring, EEG foundation-model extraction, real DiMo
  target time series, EEG–BOLD association, evaluation-outcome access or
  full 436-object cohort acquisition. STOP after P7-A1a.
- **Acquisition/source:** pinned OpenNeuro ds003768 v1.0.13 commit
  `a3b1ccbc491ab764618bda8611311eb710ebbe38` DOI
  `10.18112/openneuro.ds003768.v1.0.13`; exact 31-object /
  836,738,141 B allowlist (3×9 + 4 root) verified pre/post by MD5/SHA-256/size
  and exact set; 21.0 s transfer; public-safe artifacts no participant IDs,
  object paths or private hashes. Frozen pre-payload protocol/config/source
  audit hashes preserved; post-payload V1/V2 implementation/BCG amendments
  documented transparently (V2 no fresh researcher authorization recorded).
- **Technical results:** raw 5000 Hz exact 32 channels finite; resampling/unit
  synthetic checks pass; synchronization gate PASS all 3 runs (286 R128 = 286
  BOLD volumes, TR 2.1 s, jitter 0/0/1 sample, mapping residual 0/0/2.4 ms,
  no dummy-volume invention, undocumented dummy provenance limitation);
  gradient AAS PASS all 3 (ratios 1.28e-4/1.41e-4/6.72e-4 ≤0.10); EOG SSP
  synthetic pass and real diagnostics reported; QRS average pulses
  55.4/70.4/88.1 BPM; synthetic fixtures 7/7 PASS under documented V2 while
  frozen v1 synthetic BCG failed neural retention (recorded); actual BOLD/T1w/
  fieldmap geometry/affine/finite checks complete; synthetic spatial centroid
  error 0.000575 voxel and ordered DiFuMo-64 synthetic recovery error
  9.04e-7; no real DiMo target/ROI time series.
- **Hard failures / decision:** **`TECHNICAL_NO_GO`** because (1) cardiac/BCG
  evoked-template RMS ratio 0.5086/0.5801/0.6478 all >0.30 (and frozen v1
  synthetic BCG retention failed); (2) pilot_B required-19 channel flatline
  (`std=0`, RMS=0 µV; no interpolation); (3) contiguous valid support longest
  **115/0/238** frames all <240 and total **228/0/256** (B720 N3=240 fails all;
  B360 N3=120 only pilot_C; B1440/N3=480 metadata-infeasible); full real
  fMRIPrep preprocessing not executed within caps (PARTIAL). Independent
  verifier PASS (implementation/hash/allowlist/synthetic/unit/resampling/sync/
  support arithmetic/fMRI geometry/resource/public-safety/decision consistency;
  see `P7A1A_VERIFICATION_RECEIPT.json` and
  `P7A1A_INDEPENDENT_VERIFICATION_REPORT.md`), not technical GO.
- **Resources/governance:** payload 836,738,141 B ≤2 GB; source/dependency
  ~460.4 MB apparent ≤2 GB; storage ~1.34 GB apparent / 2.3 GiB block ≤20 GB;
  conservative CPU 1.20 core-h ≤24 including failed attempts; GPU 0;
  checkpoints 0; zero shared-env edits. Post-payload V1 implementation repairs
  (including cleaned staging unit µV repair after independent verification)
  and V2 BCG diagnostic replacement documented without fresh authorization; no
  threshold/budget relaxed, no post-outcome V3 tuning. Proposed P7-A1b
  remediation scope in `P7A1A_NEXT_STAGE_PROPOSAL.md` NOT AUTHORIZED; preserve
  P1–P7-A0 bytes and all prior blockers. **STOP after P7-A1a.**

## P7-A0 metadata-only external EEG–fMRI dataset qualification (2026-12-19/20)

- **Authorization/scope:** metadata-only P7-A0 from verified base commit
  `cfde4fbd4d779242319b8f79c6d383609a11f2ce` on `codex/t0-transfer` (draft PR
  #3). Zero participant-level neural/imaging/event payload download/access,
  zero checkpoint download, zero GPU/Slurm job, zero scientific
  fitting/scoring/extraction, zero BOLD target decode, zero shared-environment
  or ACM MM modification; STOP after verified P7-A0.
- **Candidates verified from primary sources:** OpenNeuro ds003768 v1.0.13,
  ds007216 v1.2.0, ds002739 v1.0.0, ds002725 v1.0.0, ds002158 v1.0.2;
  Mendeley Data Gallego-Rudolf v2 (`crhybxpdy6.2`); Zenodo 15781280 (7T,
  8 participants); Figshare 28225415 v3 (NIMH ME-REST/Bolt); NATVIEW prior
  P4/P6 evidence; ds006040 prior P4-S0 evidence; screened ds002336/ds002338/
  ds006033. NeuroSync-Bench preprint treated as discovery pointer only.
- **Arithmetic verified:** B360 = 3×120 = 6×60 = 9×40 = 360; B720 = 3×240 =
  6×120 = 9×80 = 720; B1440 = 3×480 = 6×240 = 9×160 = 1440; historical
  TR 2.1 s durations 252/126/84, 504/252/168, 1008/504/336 s; observation-count
  vs duration-matched vs reduced-budget vs fragmented/task-conditioned classes
  separated; no concatenation.
- **Scientific decision (metadata-level):** exact historical B1440/N3
  independent resting-state external replication is metadata-infeasible across
  all audited candidates with nominal ≥20 participants. `ds003768` is the sole
  `METADATA_QUALIFIED_FOR_PAYLOAD_GATE` candidate and only for a predeclared
  reduced-budget B720/B360 + N6/N9 sensitivity payload gate (33 participants;
  all 66 rest runs have exact standard 19 channels in headers and 286 R128
  triggers spanning 598.5 s, 283–286 realized valid frames after 16-s history;
  exact B1440/N3 480 frames impossible); `ds007216` is
  `CONDITIONAL_METADATA_QUALIFICATION` as a fragmented/quasi-rest ES extension
  (max per-participant valid frames 280–398; marker/report anomalies); Gallego
  is `INSUFFICIENT_METADATA` (generic channel labels, no trigger sidecar, raw
  `.fdt` 15/20, zero attrition); NIMH, 7T, NATVIEW, ds002739, ds002725,
  ds002158 are `INFEASIBLE_UNDER_PROPOSED_PROTOCOL`; ds006040 is
  `RESTRICTED_BY_EXPOSURE_OR_AUTHORIZATION`. All exposure boundaries/blocked
  model statuses preserved.
- **Resources/governance:** fresh read-only `accre_storage`: home 52.7 GiB /
  186.3 GiB soft / 232.8 GiB hard (298,589 files; 3M/3.5M), group
  `/data/neurogroup` 24.2 TiB / 25.5 TiB quota / 25.9 TiB limit last reported
  2026-12-19 19:43:06 (~1.3 TiB headroom; ~94.9% utilization), global df
  4.0/5.8 PiB (69%), no active jobs, existing environments untouched, zero
  payload/GPU/checkpoints, conservative interactive CPU accounting 1.0 core-h
  (cap 4), private metadata scratch 218 MiB (cap ≤500 MB). Proposed P7-A1
  ds003768 reduced-budget payload/timing gate (minimal rest allowlist 436
  objects / 18,292,039,434 B) is NOT AUTHORIZED; STOP after P7-A0.

## 1. Early paired EEG–fMRI work and initial ICME/ICML exploration

- **Audit/plans (`audit_paired_npz.py`, `PROJECT_PLAN.md`, `FAST_TRACK.md`,
  `pilot/ROUND2.md`, `pilot/ROUND3.md`, `pilot/ROUND4.md`)** established
  leakage-aware simultaneous EEG–fMRI loading, the DiFuMo-64 ROI target
  convention, grouped 12-train/5-development/5-locked-test participant
  partition, and timing/orientation controls. Five NeuroBOLT test participants
  / eight scans remain locked. These early plans and checklists are historical;
  several pre-date the final verified datasets and are preserved in
  `docs/history/FAST_TRACK_PRE_R0.md` and root history.
- **Stage C / Stage D / ICME pilot (Dec 11–12):** exploratory four-calibration-
  participant comparisons of LaBraM temporal pooling, view/masking ideas and
  preprocessing/representation variants. The Stage C/D/ICME pilot reported
  exploratory ROI correlations (e.g. frozen CBraMod ~0.275 vs band power ~0.249
  under centered 1–45 Hz) and no consistent cross-backbone
  preprocessing-by-pretraining interaction. These results are historical
  exploratory evidence, not faithful supervised-baseline reproductions, not
  independent confirmation, and their Platonic/view-learning hypotheses are
  **not** current primary ICME contributions and were not exhaustively tested
  as a central scientific rejection. Excluded directions: Platonic
  representation alignment, modality complementarity, cross-modal dependence
  intervention, multimodal fusion architecture, and multimodal domain
  generalization (see `PROJECT_SCOPE.md`).
- **ICML partial-alignment/privileged-fMRI exploration:** proposed
  group-cross-fitted predictive reliability alignment under partial
  observability (`pilot/ICML_RESEARCH_POSITIONING.md`,
  `pilot/ICML_RESEARCH_QUESTIONS.md`) remained a proposal without a validated
  neural method; later S0/S1/S2 resources and privileged-fMRI feasibility
  (S2D-FIT, `pilot/ICML_S2D_FINAL_DECISION.md`) were exploratory, showed
  convergence/feasibility limitations, and the direction was **PAUSED** without
  disproving the downstream supervision hypothesis. It is not active primary
  evidence and receives no new authorization.

## 2. Data/feature/cache provenance and historical baseline bridges

- **P0 cohort baseline and F0/F0.1/F0.2 baseline-fidelity audit:** correction-v2
  fixed a real implementation defect in the original P0 v1 mixed
  pretrained/random CBraMod cache dispatch; the v1 random-CBraMod result is
  preserved only as `INVALIDATED_IMPLEMENTATION` (its random metrics, alpha,
  predictions and FC ranking are invalid). Corrected P0 verified participant
  correlations (on permitted training/development scans only: pretrained
  CBraMod .2991, band power .2816, frozen LaBraM .2763, corrected random
  CBraMod .2599), feature/encoder provenance, the role manifest, and F0.2
  LaBraM replay. This is an active upstream verification dependency for P1–P3,
  not external validation.
- **Historical NeuroBOLT/UnEBOLT/CBraMod/LaBraM bridges and F1a:** four-person
  calibration bridges (NeuroBOLT/UnEBOLT scalar/joint tasks, CBraMod C0–C4
  bridge, frozen LaBraM/ridge checks) are historical exploratory comparisons
  under partial fidelity; exact paper splits/training recipes and environments
  had documented blockers (e.g. F1a README environment gate blocked; LaBraM
  fork source divergence; generic vs task-trained checkpoint provenance). They
  are not primary evidence for the current supervision-allocation question and
  must not be relaunched without separate authorization.
- **T1-E target-processing sensitivity / banded-ridge fusion direction:** tested
  on complete 12-participant/15-scan training caches with verified archive
  replay; all three prespecified screens failed (primary F1-vs-F5 `DID=+0.012329`
  below .02; pretrained fusion `F7` failed at Q0/Q3; target-specific fit failed
  all 8 families). Direction **RETIRED**; no T2 or locked/development test was
  run. Original artifacts remain under `pilot/transfer/TRANSFER_T1_*` and
  `pilot/transfer/t1/` (shared core/data modules remain active dependencies
  for P1–P4).

## 3. D0 diagnosis and D1 supervised diagnosis

- **D0 (Dec 15):** recoverable retrospective regularization diagnostics,
  historical evidence/training-recipe audit, novelty/gap matrix and proposed
  plan (`pilot/transfer/DIAGNOSIS_*`, `pilot/transfer/d0_diagnosis/`). D0 was
  accepted as exploratory diagnosis and motivated D1/P1; it is historical
  exploratory evidence, not a primary result.
- **D1 (Dec 15–17):** supervised diagnosis infrastructure, fidelity gate and
  arm submissions; D1-A fidelity passed, while D1-B scientific execution was
  incomplete/historical and artifacts carry documented audit caveats (not used
  as P1 baseline; preprocessing/token-scale asymmetry, incomplete neural replay/
  decision). The broad supervised-training direction is **INCONCLUSIVE/DEFERRED**
  and is not authorized for continuation.

## 4. P1–P3 current discovery evidence (active primary)

- **P1 paired-supervision allocation pilot (`pilot/transfer/p1/`, commit
  `e01a058`):** first frozen test of the fixed-budget participant-diversity
  interaction on existing verified NeuroBOLT training caches (12 participants,
  15 scans, four grouped outer folds, 288 CPU configurations; band power,
  pretrained/random CBraMod, pretrained LaBraM Ridge families). Primary B=1440
  interaction `I=-0.024388`, 10/12 negative, 3/3 draws negative (practical
  pilot screen PASS; not significance/universal claims); supporting B=720
  `I=-0.035036`, 10/12 negative, one draw positive. P1 independent replay
  passed. It supports the bounded representation-dependent allocation signal;
  it does not support external generalization, causal mechanism or
  pretraining-specific causality.
- **P2 selection-controlled robustness (`pilot/transfer/p2/`, commit
  `5448f1d`):** P2-A independently refit all 288 P1 configurations (PASS:
  max abs prediction diff 2.37e-7, metrics 8.9e-16); P2-B matched three-fold
  selection on P1 allocations passed both budgets; P2-C balanced full-support
  sampling passed B=720 (`I=-0.02320`, 11/12) but **failed** the primary B=1440
  consistency screen (`I=-0.01749`, 8/12 vs 9/12 required), and fixed-alpha
  controls did not reproduce a screened B1440 interaction. Net conclusion:
  selection-robust but sampling-sensitive; narrowed to band-power vs
  pretrained feature families and motivated the P3 mechanism decomposition.
- **P3 allocation/sampling/readout-complexity decomposition
  (`pilot/transfer/p3/`, commit `64ac489`):** 32 prespecified cells
  (budgets × temporal placement × allocation policy × four readout arms),
  960 unique fit units / 1,536 labeled configurations, independent postverify
  PASS 960/960 after repair R5. All 32 cells showed negative `I` (range
  `-0.07283` to `-0.02664`), 9–12/12 negative participants, 128/128 negative
  cell-folds, 98.96% negative cell-draws. Allocation-policy effect ≤0.0038 at
  B1440; temporal placement modulates magnitude without sign reversal;
  effective-DF-matched/fixed-complexity arms remain negative; absolute N=9
  benefit positive for both representations at B1440. Claim is same-cohort
  discovery robustness, not causal proof; draws/participants overlap and are
  not independent replicates. Five reporting-only P3 markdown corrections were
  recorded separately in `pilot/transfer/p4/P4_P3_CLOSEOUT_AUDIT.md` without
  changing outcomes/artifacts.

## 5. P4 external-validation attempt and technical stop

- **P4-A (`pilot/transfer/p4/`, commit `a0a75f5`):** read-only P3 closeout and
  independent-cohort qualification; NATVIEW selected as sole candidate while
  exact B1440/N3 (480 contiguous frames) was shown infeasible without
  concatenation in NATVIEW/ds003768/ds006040; proposed duration-scaled
  `B_ext=360` external protocol. Proposal only; no acquisition/execution.
- **P4-B0 (`P4B_BRIDGE_*`, commit `ea47437`):** additive frozen amendment and
  source/statistical audit; B360 discovery-cohort bridge on existing verified
  training caches. 192/192 unique units, independent postverify PASS 192/192;
  arm A `I=-0.03875` (10/12 negative; screen pass), C-fixed `I=-0.00516`
  (8/12 negative; magnitude/consistency fail), mean ranking reversal only in
  arm A, 36/192 upper-boundary alpha selections. C-fixed absolute effective df
  changes 14.4 at B1440 → 3.6 at B360, so the bridge is descriptive
  budget-transport only, **not** causal supervision-budget isolation; no
  protocol change from bridge outcome.
- **P4-B1 (`P4B_ACQUISITION_*`, `P4B_B1_*`, commit `9006631`):** isolated
  nilearn/atlas/checkpoint pinning and acquisition readiness PASS; bounded
  NATVIEW acquisition 436/436 objects, 4,808,204,848 decimal bytes, 33.3 s,
  0 failed/extra/missing; pre-outcome qualification returned
  **`BLOCKED_ELIGIBILITY_GATE`**: 0/40 sessions complete the frozen 26-channel
  mapping (FT9/FT10 physically absent from the 61-EEG cap; extra bad-channel
  omissions), original timing logic reported 37/40 valid, only 3/40 sessions
  reached ≥120 contiguous frames, 0 eligible participants vs minimum 20/10.
  Target/feature extraction, roles, fitting and outcome scoring were not run.
  This is a **CLOSED_TECHNICAL_QUALIFICATION** and is not scientific
  falsification of P1–P3.
- **P4-R (`pilot/transfer/p4/recovery/`, commit `f68abd2`):** independent
  CPU-only audit preserved P4-B1 code/receipt/verdict, reverified 436/436 raw
  SHA-256 and 40/40 chanlocs/TSV/units/BOLD/motion metadata, and found
  material P4-B1 defects: boundary-restored residual not enforced/official
  ordering mismatch (old logic reproduces 37/40; corrected strict timing
  **3/40 sessions / 3/22 participants**), C0 count-consistent only (not
  established), fail-open boundary-duration skip, endpoint/resampling/preproc
  edge omission, no raw content-SHA check, TSV-only channel check, and
  session-vs-participant label. Official CBraMod/LaBraM channel semantics
  verified; reduced montage requires fresh feature extraction (no pooling
  conversion). Standard 10–20 19-channel single-run participants **12/22**
  (15/22 session-union only); strict timing 3/22; joint **1/22**; fragmented
  ≥120 joint 1/22; contiguous ≥120 joint **0/22** vs min 20/10. Fragmented
  Design B deterministic rule and temporal-autocorrelation/effective-info
  audit recorded; verdict **`INFEASIBLE_UNDER_FROZEN_ELIGIBILITY`**, stop.
- **P4-S0 metadata/source qualification (2026-12-18, after R0):** separately
  authorized CPU-only, metadata/source-only pre-outcome qualification of
  candidate OpenNeuro ds006040 v1.0.2 (bounded metadata comparison vs ds003768)
  completed under `pilot/transfer/p4/alternative/`; **decision `NO-GO`** and
  stop. No dataset payloads acquired, no GPU/features/fits/roles/outcomes/new
  checkpoints. Nominal ds006040 release has 28 participants with paired EO/EC
  rest and fMRIPrep BOLD, but actual technical eligibility is `UNKNOWN` from
  metadata alone (rest common-montage availability, rest trigger/volume parity,
  dummy-volume provenance, strict timing/edges, ≥120 contiguous support, target
  geometry unverified); exact B1440/N3 is `FAILED` arithmetically. Read-only
  committed ACM MM documentation at `8e389b1…` establishes prior exposure of
  16/28 participants (8 development + 8 prospective qualification) and records
  12 sealed/unavailable participants, so the ≥20 eligible / ≥10 untouched
  evaluation gate fails under current authorization. Source inconsistencies
  recorded (61 vs 63 cortical channels; "4 s" trigger text vs TR 2.0 s; 360 s
  vs 190 TR=380 s; provider manifest sum 729,766,797,903 B vs snapshot-declared
  185,217,929,633 B; ds003768 sidecar 250 Hz vs README 5000 Hz and no
  derivatives). Conditional minimal-acquisition proposal Q0 644 objects /
  466,843,377 B, Q1 224 objects / 16,190,249,905 B, optional ECON
  +16,201,233,574 B; no acquisition/execution authorized. P4-B1/P4-R NATVIEW
  verdicts/receipts remain preserved; P4-R reviewer qualifications recorded in
  P4-S0 documents without modifying original receipts. Original P4-S0 proposal
  is superseded historical context; stop after P4-S0 and await explicit
  reviewer authorization.
- **P5-A confirmatory validation strategy and protocol audit (2026-12-18,
  after P4-S0 acceptance):** read-only preparation/audit only; STOP after P5-A
  awaiting separate P5-B authorization. Public-safe deliverables under
  `pilot/transfer/p5/` plus `p5a_verify.py`. Findings: NeuroBOLT roles
  immutable/disjoint (12 training/15 scans; 5 exposed development/6 scans; 5
  locked-test/8 scans; P0 role manifest `dc542c4f…9bc120`); development
  historically exposed; no authorized/recorded prior experiment accessed
  locked-test outcomes (documentation-only residual limitation recorded);
  P0/P3 feature/target contracts reproducible with pinned sources/checkpoints/
  fresh receipts. Proposed P5-B bounded one-shot internal locked-test
  confirmation: B=1440 primary/B=720 supporting, full-support/BIBD over four
  discovery training universes (9 fit each from 12 participants), Arm A
  selected-alpha primary/Arm C-fixed rho=.01 controls, 768 outer/1,152 Arm-A
  inner fits, training-only common-reference NMSE; n=5 exact sign-flip min
  one-sided p=.03125/two-sided p=.0625, bootstrap only 126 distinct resamples,
  planning-proxy MDD80 ≈.0631 two-sided/.0510 one-sided, no external-cohort/
  adequate-power claim. Strategy comparison: A recommended next executable
  P5-B (caps ≤1 GB transfer/est. 354,483,104 B, ≤5 GiB storage, ≤8 CPU-core-h,
  ≤0.5 A6000 GPU-h, 0 new checkpoints/training); B conditional ds006040
  external validation (16/28 exposed training-core candidate pool vs 12 sealed
  evaluation; deterministic ascending-ID/nonrandom selection; sealed
  attrition tolerance≤2; no committed continuing ACM MM scientific need
  established but no release/authorization; P4-S0 NO-GO preserved); C
  discovery-only fallback. P4-S0 verifier limitation recorded: only
  documentation consistency/links/hardcoded arithmetic/stop records, not
  independent provider-manifest truth or actual technical eligibility; no
  locked/development/ds006040/ACM data access, extraction, roles, fits,
  scoring, GPU/Slurm or new checkpoints in P5-A.
- **P5-B0 confirmatory implementation and training-only freeze (2026-12-18,
  after P5-A acceptance in principle; starting commit `cd5684a…`):**
  training-only implementation/freeze under `pilot/transfer/p5/` completed and
  stopped; no locked-test or development payload/private test manifest access,
  no P5-B1 execution, no GPU/Slurm/transfer/new checkpoints/neural training.
  Public-safe deliverables: `P5B0_CONFIG.json`,
  `P5B0_EVALUATION_CONFIG.json`, `P5B0_SOURCE_AUDIT.md`,
  `P5B0_FROZEN_PROTOCOL.md`, separated Stage A/B/C/D/E and shared modules,
  `p5b0_verify.py`, `test_p5b0.py`, `P5B0_TRAINING_EXECUTION_RECEIPT.json`,
  `P5B0_IMPLEMENTATION_VERIFICATION.md`,
  `P5B0_INDEPENDENT_REFIT_REPORT.md`, `P5B0_RESOURCE_LEDGER.md`,
  `P5B0_EVALUATION_FREEZE.md`, `P5B0_SCIENTIFIC_DECISION.md`. 9/9
  synthetic/regression tests and 13/13 compile checks passed; config/design
  verification 192 allocations/768 outer configs/1,152 Arm-A inner partitions;
  fresh readiness receipt `67a88193…03c57d`. Stage A `run_04` fit exactly 768
  outer configs/1,152 inner partitions on only the verified 12-participant/
  15-scan training role and archived 768 private artifacts (`272,956,416`
  artifact bytes; public aggregate receipt `8ffde696…da0b9b0`; private fit
  manifest `ec83c7dc…667e6d`). Independent Stage B `run_04` PASS with 0
  failures over 768 sklearn Ridge outer refits/1,152 inner partitions/384
  curves within predeclared tolerances (max coef `1.119e-16`, prediction abs
  `9.770e-15`, curve `0.0`, selected alpha exact 384/384, reference variance
  `0.0`; report `450cc92a…a74acbf7`). Earlier independent precision attempt
  `run_03` failed 53 checks (normal-equations/eigen inner solver precision on
  low-rank band-power at tiny alpha; max curve diff `1.273e-5` > `1e-6`), was
  preserved, and was repaired by a standalone stable SVD inner solver with no
  tolerance/protocol change; superseded fit attempts preserved. Conservative
  resource ≤1.45 allocated-equivalent CPU-core-h ≤8, retained private storage
  `829,421,413` B ≤5,000,000,000 B; zero GPU/transfer/new checkpoints/neural
  training. Future Stage C/D/E synthetic-tested and fail-closed; P5-B1
  evaluation requirements frozen in `P5B0_EVALUATION_CONFIG.json`/doc but P5-B1
  remains **not authorized and not executed**. Stop after P5-B0; P4-S0 NO-GO
  preserved.
- **P5-B0-R evaluation implementation fidelity audit and repair (2026-12-18,
  after provisionally accepted P5-B0; starting commit `af16587…`):** bounded
  CPU-only evaluation audit/repair only; STOP after P5-B0-R; all four reviewer
  findings independently confirmed and repaired (old Stage C decoded/archived
  targets before freeze; old Stage C external `data_loader`/missing production
  extraction; old Stage D stale `run_01` default/missing mandatory artifact
  hash; old guard trusted declaration agreement/PASS flags without actual
  provenance). Added `P5B0R_EVALUATION_CONFIG.json` (`055adc75…c7698`),
  `p5b0r_provenance.py`, `p5b1_production_loader.py`, updated
  guard/statistics/Stage C/D/E/tests and new `test_p5b0r.py`; Stage C is
  EEG-only production extraction, Stage D resolves accepted `run_04` with
  mandatory artifact hashes and target-free feature schema, Stage E verifies
  complete prediction freeze before prediction-freeze token/target source
  checksum-before-decode target QA + exclusive private one-shot state + full
  P5-A SAP secondary/descriptive metrics, with trace-derived exposure flags and
  no participant substitution/outcome exclusions. New six `P5B0R_*.md`
  deliverables plus `P5B0R_EVALUATION_CODE_HASHES.json`; original P5-B0 eval
  config `400edf6f…d08ee3`, training code, artifacts and all receipts/attempts
  preserved. Verification: 9 compile PASS; 23/23 synthetic/adversarial tests
  PASS (8 preserved P5-B0 + 15 new; ~59.7 s wall, 25.15 s user+sys CPU);
  read-only accepted `run_04` provenance verification PASS 768/768 artifact
  hashes/sizes exact with accepted hashes preserved; CPU-only <0.15 additional
  allocated core-h; private storage unchanged `829,421,413` B; zero
  GPU/transfer/new checkpoints/neural training; no real locked-test/development
  payload/private test manifest opened; no scientific outcome scoring; no
  production P5-B1 authorization/readiness/allowlist created. Remaining
  production-readiness blockers (separate v2 P5-B1 auth/readiness/allowlist,
  authorized real source/release metadata paths, proposed separate GPU/autocast
  parity verification if required, production budget-local training-role
  reference read review, one-shot governance) recorded in
  `P5B0R_READINESS_DECISION.md`; P4-S0 NO-GO preserved.

## P5-B1 locked-test internal confirmation (2026-12-19)

- **Pre-access/allowlist/authorization:** all pre-access readiness checks passed
  before any locked-test payload was opened; executable guard binds
  `P5B0Q_EVALUATION_CONFIG.json` SHA-256 `20a6c884…0010b8` (residual stale
  textual P5B0R mentions non-executable; code/config hashes unchanged); training
  target precision observation confirmed publisher float32 ROI columns and
  exact float64 promotion (max abs diff `0.0`, cast-back bitwise equal), no
  precision/method change. Immutable split hash/fingerprint/roles verified
  (train 12p/15s, dev 5p/6s, locked test 5p/8s disjoint) and exact locked-test
  allowlist derived only after pre-access PASS. Private v2 authorization/
  readiness/allowlist chain installed and superseded with prior copies/hashes
  preserved; authorized locked-test release metadata subset copied verbatim
  from unmodified original metadata (parent SHA-256 `ae3a83c3…b14b`) after two
  preserved pre-payload Stage C failures (SLURM `15452683`, 12 s, original
  metadata non-LFS non-source doc rows; `15452690`, 6 s, private driver
  metadata-path mismatch; no payload read; regression 27/27 PASS rerun before
  retry). All 24 authorized release objects were already local
  (`374,440,632` B; new transfer 0 B).
- **Stage C/D/E:** successful Stage C SLURM `15452693` (58 s, one NVIDIA RTX
  A6000 historical CUDA-autocast fp16 batch-16) produced EEG-only features for
  8 locked-test scans/5 participants (locked 26-channel order, real EEGLAB
  parser/checksums before decode, 567 frames/support 33–533; feature archive
  SHA-256 `064db743…6f27`, 33,469,982 B; target never opened). Stage D froze
  all 768 accepted `run_04` configurations ×8 scans predictions target-free
  (manifest SHA-256 `1f6d48f8…bbacf`, 768 files/`1,578,146,304` B; independent
  pre-E recomputation max abs/rel diff 0.0; manifest SHA bound into private
  authorization/readiness before Stage E). Stage E executed exactly once under
  one-shot state consumed `SCORING_COMPLETE` with prediction-freeze-before-
  target, checksum-before-decode, exact target QA, frozen common-reference/
  budget-local archives and unchanged P5-A SAP.
- **Results/verification:** primary Arm A B1440 interaction
  `-0.02318298013940363`, 5/5 anonymized participant interactions negative,
  exact sign-flip one-sided `1/32=0.03125`/two-sided `2/32=0.0625`, bootstrap
  95% interval `[-0.0340825722, -0.0119041190]`, classification
  `INTERNAL_HELD_OUT_DIRECTIONAL_CONFIRMATION_BOUNDED`; controls Arm A B720
  `-0.0501193702` (4/5, p=.0625, underpowered/descriptive), C-fixed B1440
  `-0.1288772172` and B720 `-0.0801692915` (both 5/5, one-sided p=.03125).
  Read-only independent final verification (no Stage E re-invocation/second
  scoring run/state change) returned 0 errors within pre-outcome-frozen 1e-12
  tolerance with exact counts/sign-flip/classification. Public deliverables
  under `pilot/transfer/p5/P5B1_*`; private receipts/failed attempts/consumed
  state preserved. Resource caps satisfied (5p/8s; transfer 0 B; final private
  storage `2,452,556,252` B; known process CPU ≈`0.053` core-h/conservative
  allocated ≤0.25 of 8; GPU actual `0.02111` of 0.5 including failed attempts;
  0 refits/checkpoints/neural training). **Locked-test partition EXPOSED** by
  target access; development untouched; bounded internal held-out confirmation
  only (n=5, exact tests minimum p=.03125/.0625, ≤126 bootstrap multisets; no
  external-cohort/adequate-power/causal-pretraining-specific-advantage claim).
  P4-S0 NO-GO and ACM MM isolation preserved; STOP after P5-B1.

## P6-A0 foundation-model source qualification and expansion planning (2026-12-19)

- **Status:** COMPLETE — source inspection, metadata retrieval, lightweight
  local verification and planning only; **STOP after P6-A0; P6-A1 NOT
  AUTHORIZED.** Starting verified commit
  `c225517189b3901b3d6e78391f6ccfcc714c32ad` on `codex/t0-transfer` (PR #3);
  historical P5/P4/P3/P2/P1 artifacts preserved unchanged; locked-test
  partition EXPOSED and unavailable for new model selection/feature
  extraction/evaluation; development partition closed; P4-S0 NO-GO and ACM MM
  isolation preserved.
- **Deliverables/verification:** public-safe 12 `P6A0_*.md` reports,
  machine-readable `P6A0_SOURCE_MANIFEST.json` and
  `P6A0_MODEL_QUALIFICATION_MATRIX.json`, static verifier `p6a0_verify.py`
  and `P6A0_VERIFICATION_RECEIPT.json` under `pilot/transfer/p6/`. Static
  verifier PASS (`checks=609, failures=0`); fresh P5-B1/P4-B0 feedback,
  decomposition identity, arithmetic, source-metadata, overlap-label,
  protocol-consistency, public-safety and scope checks passed. No dataset
  payload acquisition, checkpoint downloads, GPU/Slurm jobs, scientific
  fitting/scoring, development/exposed-test access, shared-environment
  modification or ACM MM modification occurred.
- **External feedback audit:** all ten observations verified with exact values
  and source references: primary interaction `-0.02318298013940363`; 5/5
  negative participant interactions; exact sign-flip one-sided
  `1/32=0.03125`/two-sided `2/32=0.0625`; no primary aggregate ranking reversal
  (C-fixed B720 control nuance; participant strict reversal `1/5`, universe-
  draw `20/48`); BP higher Pearson r yet worse common-reference NMSE in all
  four primary cells; per-universe interactions `-0.041815480632820874`,
  `-0.0014162343697038818`, `-0.0498125689365885`,
  `+0.00031236338149850387`; `BP_N3` upper-alpha boundary `16/48` B1440,
  `22/48` B720 (0 lower); C-fixed/A interaction magnitudes `5.559×`/`1.600×`;
  P4-B0 B360 fixed-complexity attenuation `-0.005155327536705047` vs Arm A
  `-0.03874953708458547` with fixed-df caveat; historical tie-break wording
  error documented prospectively with 0 exact ties in accepted `384` outer/
  `1,152` inner curves and no numerical consequence.
- **Source/literature/model decisions:** fresh source verification confirms
  core primary sources and separates preprints; no universal novelty claim.
  Essential minimum package = band power, band power + log-covariance
  (log-Euclidean LedoitWolf; not Riemannian tangent), CBraMod, LaBraM Base.
  Conditional expanded = REVE Base, EEGPT, Brain-OF Base, UBM Base pending
  P6-A1 license/checkpoint/isolated-env/coordinates/preprocessing/runtime
  gates. No `CONFIRMED_OVERLAP`; CBraMod/LaBraM/EEGPT/REVE/Brain-OF
  `NO_DOCUMENTED_OVERLAP` (not proof of absence); UBM
  `UNKNOWN_INSUFFICIENT_DISCLOSURE`. EEGPT official checkpoint checksum/
  license unresolved; REVE custom responsible-use weight license; UBM/Brain-OF
  CC BY-NC 4.0 weights and isolated Python≥3.12/Python3.14 environments.
- **Proposals/resource estimates:** 19-channel harmonization preserves
  historical 16-s pre-trigger centered support/26ch P5-B1; UBM two contiguous
  8-s halves, EEGPT 256Hz/16-s path/fallback, REVE 4D coordinates, LaBraM
  standard_1020 mapping, CBraMod 16×1s, Brain-OF 19×3200→950 tokens.
  Random-control seeds `[11,23,47,89,137]` fully random matched with LaBraM
  VQ-NSP caveat and participant-level seed aggregation; readout extended grid
  `1e-7…1e5` (13 points), corrected tie wording, boundary reporting, grouped
  inner validation, training-only standardization, numerical checks and
  fold-local PCA; mechanistic plan defines exact common-reference MSE
  decomposition, geometry/df/autocorrelation/subspace diagnostics, three
  normalization-access intervention arms, zero-variance handling and no
  arbitrary 70%/causal/unmatched-CKA claims. ACCRE read-only refresh home
  `49.0/186.3 GiB`, project group `24.2/25.5 TiB` quota (~`1.3 TiB` headroom
  at report time), existing Python3.11.5/torch2.12.1/CUDA13.2 envs, no active
  jobs/login GPU, `batch_gpu` 120 A6000 TRES; planning extraction/RAM/cache
  estimates and staged P6-A1/P6-B0/P6-B1/P6-C/P6-D/P7 roadmap recorded.
  Exact proposed P6-A1 scope/caps in `P6A0_NEXT_STAGE_PROPOSAL.md` remain
  **not authorized**; STOP after P6-A0.

## P6-A1 foundation-model implementation, temporal harmonization and runtime qualification (2026-12-19/20)

- **Status:** COMPLETE — bounded technical source/implementation/runtime
  qualification only; independent verification PASS (`p6a1_independent_verify.py`
  final 797 checks / 0 failures); STOP after P6-A1; P6-A1b/P6-B0/P6-B1/P6-C/
  P6-D/P7 NOT AUTHORIZED. Base commit
  `aa0d960e126005bbb8da8d03b8b1a413f91666d2` on `codex/t0-transfer` (draft PR
  #3); preserved locked-test EXPOSED, development closed, P4-S0 NO-GO, NATVIEW
  `INFEASIBLE_UNDER_FROZEN_ELIGIBILITY`, ACM MM isolation and all P1–P5/
  P6-A0 historical artifacts byte-identical.
- **Frozen contracts/deliverables:** config v4 SHA-256
  `983b5ca0fce678d03a3434d10bcb127eeb890d224efc2e6841be35e5a1cc403b`;
  protocol v4 SHA-256
  `cb92ebf6aa3573ea35dbcbf01f14b9f7c05187f795313ce79dd4ab57da460bcd`;
  prospective technical amendment history v1–v4 documented in
  `pilot/transfer/p6/p6a1/P6A1_EXTERNAL_AUDIT_AMENDMENTS.md` (v2 naming
  cleanup; v3 F2 CUDA autocast fp16 cross-batch/matched-map tolerance; v4 M1
  official Ampere bf16 varlen-attention cross-batch/matched-position tolerance;
  no v5). All 17 required public-safe P6-A1 reports/JSONs, adapters/fixtures
  `p6a1_*.py`, synthetic/contract `test_p6a1.py` (13/13 PASS), independent
  verifier and receipts under `pilot/transfer/p6/p6a1/`.
- **Qualified/independently accepted representations:** C1
  `C1_ORDERED4_19CH` 380-d primary / `C1_GLOBAL_MEAN_19CH` 95-d supporting
  (historical 26ch parity 520-d); C2 `C2_ORDERED4_19CH` 1140-d / global 285-d
  (log-Euclidean Ledoit-Wolf covariance; historical 26ch parity 1924-d); F1
  CBraMod `CBRA_MOD_ORDERED4_800` 800-d / `CBRA_MOD_GLOBAL_200` 200-d
  (official source `b9e96100…e32a`, checkpoint 19,775,842 B, 4,883,800
  params after proj_out Identity); F2 LaBraM `LABRAM_ORDERED4_800` 800-d /
  global 200-d (source `c431221e…0548`, checkpoint 96,612,769 B, 5,819,936
  params); M1 UBM `UBM_ORDERED2_1536` 1536-d / `UBM_GLOBAL_768` 768-d
  (source `8bb91c7d…bad0ed`, checkpoint 521,567,528 B + config 56,728 B;
  Track A official Processor; Track-B smoke only; overlap
  `UNKNOWN_INSUFFICIENT_DISCLOSURE`); M2 Brain-OF native
  `BRAINOF_NATIVE_256` 256-d only (no explicit temporal-bin output; source
  `4b6f4e11…624c`, checkpoint 204,450,919 B, 47,539,000 params; dataset-count
  discrepancy unresolved). All runtime passes technically qualified only; no
  scientific BOLD-prediction/scoring/training/full-cohort extraction/five-seed
  random-control execution occurred.
- **Blocked conditional models (not negative scientific results):** F3 EEGPT
  `CONDITIONAL_TECHNICAL_GATE_FAILED` — unresolved official Figshare checkpoint
  provenance/license; no checkpoint/env/runtime; troubleshooting not reopened.
  F4 REVE `CONDITIONAL_TECHNICAL_GATE_FAILED` with
  `BLOCKED_PENDING_LICENSE_ACCEPTANCE` — exact custom responsible-use license
  requirement and official source link recorded; no acceptance/download/env;
  optional standalone P6-A1b addendum proposed only and NOT AUTHORIZED.
- **Independent verification/fidelity:** executed verifier final PASS 797/0
  covering frozen/v1–v4 hashes, official source revisions/model-source hashes,
  checkpoint bytes/SHA-256, direct official-source vs adapter parity, checkpoint
  loading coverage, historical 16-s pre-trigger support/501-row alignment,
  context-dependence fixtures, C1/C2 independent references exact, independent
  temporal pooling references exact, UBM ordered-half/global semantics,
  Brain-OF native semantics/router.counts diagnostic state tests, historical
  CBraMod/LaBraM/conventional 26ch cache parity zero failing elements, private
  receipt integrity, authorized training-role boundaries, structured statuses,
  resource caps and public-safety scan. UBM v4 root cause independently audited
  via official `neuraltrain 0.5.0` `_titan.Attention` source and targeted A6000
  job `15454683`: 24 varlen calls q/k/v dtype `torch.bfloat16`; normal GPU
  b2-vs-b1 max abs `0.0090666` / GPU-vs-CPU `0.010486`; forced non-varlen fp32
  SDPA b2-vs-b1 `4.649e-6`; normal-vs-fp32 `0.010334`; quantitative
  reconciliation to Ampere bf16 attention. Brain-OF `router.counts` 16 mutable
  diagnostic buffers changed during forward while all named parameters and
  `probs_correction_bias` were bitwise unchanged; manual counts perturbation
  output delta `0.0`, intervening-repeat `0.0`, batch/order differences within
  tolerance; `update_bias` only called in official training engine loops; M2
  `mne==1.13.2` isolated-env repair and failed jobs `15454034`/`15454045`
  preserved.
- **Resources:** 25 `p6a1*` SLURM job records including all failed/cancelled/
  debug/independent verification attempts; new checkpoint/source transfer
  `730,585,865 B` ≤2.0 GB; measured SLURM CPU `0.301389 core-h` + conservative
  interactive estimate `1.00 h` (cap 12); measured A6000 GPU `0.150833 h` ≤6.0;
  max concurrent A6000 `1`; current private storage ~`5.03 GB` apparent /
  ~`8.8 GB` du block usage ≤30 GB (historical peak storage not monitored/not
  claimed); conditional CPU conservative total `0.838056 core-h` (M1
  `0.612222`, M2 `0.225833`; caps 2.5 each/7.5 total); final verification/
  closeout `0.266667 core-h` ≤1.5; dependency download estimate `125,719,863 B`
  accounted separately; zero new neural dataset payload.
- **Governance/proposals/stop:** `ds003768` `NO_DOCUMENTED_ACM_MM_EXPOSURE`
  preserved separately from `ds006040` prior cross-project exposure
  restrictions; no absence-of-exposure proof claim. `P6A1_NEXT_STAGE_PROPOSAL.md`
  proposes optional P6-A1b REVE addendum, P7-A0 metadata-only ds003768
  qualification and P6-B0 scientific protocol freeze using independently
  qualified representations with pooling/readout/random-control/mechanistic
  sensitivities and revised projections; all subsequent stages remain
  **NOT AUTHORIZED** and must not execute automatically. **STOP after P6-A1.**

## 6. ACM MM (separate track)

Documents in this branch under `pilot/ACMMM_POSITIONING.md` and old root
README text describe an earlier deferred alignment idea and are historical/
superseded for cross-project navigation. The actual current ACM MM scope is on
`codex/acmmm-mm11`, evolving through NeuroPlatonic/MM studies to the current
TIL (Transportable Interaction Learning) multimodal-interaction/dependence
observability and transport direction (TIL-1H active per D-093); see
[CROSS_PROJECT_BOUNDARY.md](CROSS_PROJECT_BOUNDARY.md). No ICME/ICML results or
data access are transferred to ACM MM or vice versa.


## P7-R0 — External replication feasibility recovery and technical audit (2026-12-21)

- Accepted P6-D-A as complete/independently verified; authorized only P7-R0 source-driven audit/search/feasibility/protocol preparation. Recovered P4-B1/P4-R/P4-S0/P7-A0/P7-A1a/P6-D-A records; preserved all historical decisions/exposure restrictions/frozen artifacts.
- Independent forensic audit of P7-A1a (actual scripts/config/source audit/verification receipts/public-safe diagnostics; official MNE-Python 1.13.2 source; synthetic MNE probes) preserved `TECHNICAL_NO_GO` and classified blockers across confirmed implementation defects (historical repaired V1 only), methodological/evaluation-design limitations, potentially recoverable preprocessing limitations, genuine dataset limitations and insufficient evidence. Key findings: BCG metric/estimator domain mismatch; rank-1 SSP explained-variance requirement ≥0.91; INPS non-equivalence/cross-method incomparability; PCA-OBS narrowband neural-loss risk; pilot_B flatline likely dataset/sensor limitation; support arithmetic correction `V−8−ceil(16/TR)` → ds003768 max 270 frames (P7-A0 overstatement); 14-frame exclusion per isolated outlier; QRS boundary/refractory limitation; unexecuted fMRIPrep/SDC/target feasibility; synthetic-fixture realism/verification adequacy limits.
- Refreshed systematic external dataset search (OpenNeuro metadata sweep plus NEMAR/OSF/Zenodo/Figshare/EBRAINS/Mendeley/INDI/primary literature) produced ranked matrix: Charite EBRAINS 50 (10.25493/rsfp-ps6; exact B1440/N3 metadata candidate, access/DUA gate), ATR CWL 39 (atr-EfP-2025; Prisma exact observation-count, application/noncommercial gate), MULTI-CLARID ds005795 (CC0 direct reduced-budget B720/B360), ds003768 (remediation-only), ds007216 conditional; many exclusions with reasons.
- Compared Design A (exact B1440, P6 501-frame support; requires ≥20 eligible =10 training core+≥10 untouched eval; 12-draw BIBD shared manifest; participant-disjoint nested validation), Design B (B720/B360 reduced-budget/changed estimand/support/preprocessing track) and Design C (cross-domain task/naturalistic transportability only); preserved G/I, common-reference NMSE, absolute metrics; recomputed exact noncentral-t MDD/power, attrition probabilities, Holm multiplicity costs, ESS/temporal dependence and matched-random-encoder attribution requirements. Result: exact B1440/N3 metadata-feasible only on Charite/ATR (pending access/payload). Recommendation: exactly one primary next action, Option 2 — different dataset technical qualification (proposed P7-A2 Charite 50, NOT AUTHORIZED).
- Independent verification PASS 166 checks/0 failures; resources within caps (conservative <1 CPU-h, 0 GPU, <500 MB source/metadata downloads, <2 GB storage, zero neural payload); zero shared-env/ACM MM edits. STOP after P7-R0; P7-A2/P7-A1b/external replication not authorized.


## P7-A2-P — Charité external replication preparation (2026-12-21)

- Accepted P7-R0 complete; recovered state at `b98b2d03cd1c953f1fcbe4be7838a8cb2037b670` on `codex/t0-transfer` (PR #3), clean worktree; preserved historical decisions/exposure/frozen artifacts. Authorized only access verification, methodology/implementation/synthetic qualification and protocol preparation for EBRAINS Charité 50 (`10.25493/rsfp-ps6`); no payload acquisition/execution.
- Access/independence audit verified EBRAINS restricted access, CC BY-SA 4.0, Terms/Access Policy/DUA v1.0 requirements and exact researcher steps; verified dataset publication/acquisition facts (50 healthy 18–80, 22-min rest, TR1.94s, 666→first5 removed, 61 EEG+2 ECG+1 EOG 5kHz FCz, Tim Trio 3T), demographic discrepancy and unresolved file/channel/trigger/dummy/fieldmap/selective-download metadata; inferred per-participant ~1.05–1.30 GB, 3 pilots ~3.2–3.9 GB, full archive ~52–65 GB; exposure/pretraining audit (CBraMod TUEG-only, LaBraM ~20 datasets, no documented Charité mention; formal confirmation pending; UBM unknown).
- Source/implementation audit pinned MNE 1.13.2/nilearn 0.12.1/nibabel 5.5.0/fMRIPrep 23.0.1 commit `cb0a0e09...`/container digest `sha256:88c8f2...`/registry 3,680,911,050 B; documented official behavior and deviations; fMRIPrep container not downloaded; FreeSurfer license required; SDC/slice-timing/dummy decision tree prepared but payload metadata unresolved.
- Implemented task-local preprocessing components and development/held-out realistic synthetic fixtures; qualification: alignment/five-dummy/sync 9/9, resampling, EOG, channel QC, QRS/refractory, contamination/support TR1.94 all pass; gradient AAS `(4,4)` residual passes 0.0049–0.0338 but symmetric neural preservation fails (combined 1.151–1.175; alpha 1.185–1.194 vs 0.95–1.05) → methodology blocked; development-only window `(8,8)` alpha 1.029/residual .0158 remedy signal requiring versioned Protocol v2 + fresh held-out qualification; BCG comparison only `ssp_rank2` passes 7/7 non-overlap hard gates (matched domain ≤0.30+INPS≥4.0+neural bounds) with overlap alpha retention .754 risk; OBS/SSP rank1/3/ICA alternatives fail; no CWL; synthetic success not real-data validity.
- Statistical design preserved Design A (B1440 N3/N6/N9=480/240/160, S=501, C1/C2/CBraMod/LaBraM, G/I/common-reference NMSE/absolute metrics, shared manifests, participant-disjoint validation, 10 core + eval); separated observation-count primary vs duration-matched sensitivity B_dm=1566 frames 522/261/174 S_dm=560 minV577; audited P7-R0 exact MDD (verified) and Holm multipliers (exact-t m3 ~1.07–1.08 vs inconsistent normal-approx 1.06); simulated complete rule (global-null FWER ~.045; low power at .01: n12 SD.0375 per-contrast .096/family .25; at .03 .651/.941; thresholds not weakened); hierarchical simulation showed conditional CI population coverage .864/.687/.529 for core SD .01/.02/.03 at n12 → conditional-on-core claims only; attrition N47 P(≥20)=.414/.879 at p=.4/.5, pilot 3/3 lower bound .368/.292 not cohort evidence; deterministic pilot/reserve/role/exclusion rules and matched-random-encoder claim rules.
- Resource plan verified fMRIPrep 23.0.1 metadata but blocked/unverified actual container/CPU/storage; original 40 GB/150 CPU-h not assumed sufficient; proposed revised caps payload ≤8GB/source ≤15GB/storage ≤100GB/CPU ≤300 CPU-h/RAM ≤30GB/GPU0 requiring approval; cleanup/DUA retention plan; SDC/STC/dummy decisions pending payload metadata.
- Independent verifier PASS 252 checks/0 failures; decision `P7A2P_NOT_READY_FOR_PILOT_REVIEW_ACCESS_METHODOLOGY_RESOURCE_BLOCKERS`; resources within caps; STOP after P7-A2-P; P7-A2-E NOT AUTHORIZED.


## P7-A2-R — Gradient AAS remediation and verification closeout (2026-12-21)

- Resumed unfinished P7-A2-R worktree after previous step limit; base HEAD `8889d44`; no held-out rerun/new experiments. Verified freeze manifest/config/code/result hashes; historical P7-A2-P/P7-R0/P7-A1a unchanged.
- Analytical audit: official MNE 1.13.2 AAS satisfies `H_K(f)=1-(1/K)Σcos(2πfkTR)` (K4 10Hz=1.25, K8=1.02387; template error 0.0; linearity/offset invariance verified); `(8,8)` improvement is frequency-specific; intrinsic TR-harmonic null space and finite-window ripple; P7-A2-P hardcoded window metadata provenance bug; naive mixture neural metrics contaminated by residual artifact; paired counterfactual isolates gradient-only neural transfer.
- Development selected AAS `(32,32)` under frozen rule (eligible K24 .0717, K32 .0468 worst log-power; K4/8/12/16 failed 9/7/1/1 dev fixtures). Frozen Protocol V2 before held-out seeds 7301–7312; single held-out run: 10/10 frozen gate records pass, fresh frequency check pass; gradient full neural suite 7/7 standard + native subset 1/1; historical `(4,4)` fails 9/10 records. Stress reported: severe nonstationarity temporal residual 0.2285>0.20; exact 16/TR harmonic α power 0.0313/slope0.0371; BCG overlap α power0.5803/slope0.7621.
- Independent verification discovered substantive combined AAS+`ssp_rank2` BCG counterfactual defect: projectors re-fitted separately per artifact/mixture condition (`P_A` vs `P_M`), so paired difference includes `(P_M−P_A)G A` projector adaptation/artifact leakage; combined neural preservation/overlap numbers confounded, classification D/insufficient evidence and repair/reanalysis required; artifact/QRS/BCG suppression gates remain valid. Also disclosed 10/10 breakdown (artifact-only/narrower neural gates), corrected overlap adverse-flag wording (V2 power ratio<0.75 vs historical slope<0.75), documented duration-matched support S_dm560 minV633/slack28.
- Decision revised `P7A2R_METHODOLOGY_PARTIALLY_QUALIFIED_COMBINED_BCG_INSUFFICIENT_EVIDENCE_TECHNICAL_PILOT_NOT_READY`; gradient-only Protocol V2 A synthetically qualified; technical pilot not ready/not authorized due combined defect + independent EBRAINS access/DUA/license/exposure, FreeSurfer/resource and metadata blockers; STOP after P7-A2-R.

## ICME-R0 — Reviewer-concern and multi-dataset readiness audit (2026-12-21)

- Authorized only ICME-R0 after verifying base HEAD `d27ff9d96bec94ab5c5f134a6ad65284c7218012` on `codex/t0-transfer` (PR #3), clean worktree; preserved all historical decisions/exposure/frozen artifacts. Scope: read-only asset inventory; 13-item reviewer evidence/gap map; independent reconstruction of committed public-safe P3/P5/P6 headline metrics; multi-dataset feasibility arithmetic under actual correction windows (Protocol V2 AAS `(32,32)` edge=64; distributed preprocessed MULTI-CLARID edge=0; historical `(4,4)` reference only); resource estimates and MULTI-CLARID prerequisites; independent verifier/receipt.
- Key audit findings: P3 32 cells negative (I -0.072832..-0.026640; 9–12/12 negative; 26-ch 520/800-d); P5-B1 primary I -0.02318298 (5/5 negative; exact sign-flip 1/32 one-sided, 2/32 two-sided; locked-test EXPOSED; 26-ch); P6-B1 10 primary contrasts reproduced (C2/F1/F2/M1/M2 amended A1 `DISCOVERY_COHORT_SUPPORTED_EXPLORATORY`; 432 groups/207 contrasts; 19-ch primary vs separate bridge26/global/PCA; common-reference denominator structure/evaluator-only isolation verified; Holm/sign-flip diagnostics reproduced); P6-C 8 cells |J|<0.01, 1/8 positive/7/8 negative, seeds not participants, no pretraining-specific benefit; P6-D-A metric orientation 30/30 primary+40/40 random with one genuine M1|C|B720 Pearson disagreement, transductive/UBM sensitivities heterogeneous/small descriptive only.
- Recomputed support/budget feasibility: Charité V661 TR1.94 AAS32 max588/minV574/slack87 (historical 4,4 max644/slack143; S_dm560 minV633/slack28); MULTI-CLARID V300 TR2.0 preprocessed max292/minV509 (B1440 N3 FAIL, B720 N3 FIT slack52, B360 FIT, S501 FAIL), raw+AAS max228 (B1440 N6/B720 N3 FAIL short12); ds003768 V286 TR2.1 AAS32 max214 (historical 270; B1440 N6/B720 N3 now FAIL short26; realized pilot 115/0/238; TECHNICAL_NO_GO preserved); ATR Prisma V694 TR0.8 AAS32 max610 (all budgets/S501 fit; duration-matched 1008 s needs 1260 frames FAIL), Verio V222 TR2.5 AAS32 max151 (historical 207; B1440 N9 now FAIL short9); ds006040 V190 TR2.0 AAS32 max118 (historical 174; B1440 N9/B720 N6/B360 N3 now FAIL; NO-GO/16-of-28 exposed, 12 sealed preserved); NATVIEW excluded 0/22 (max continuous ~163/124 timing-valid).
- Asset/resource audit: NeuroBOLT shared release 28 GB (22/29 total; 12/15 training usable; dev CLOSED/locked-test EXPOSED); ds003768 pilot 1.3 GB/3 exposed; NATVIEW 4.6 GB excluded; LEMON 991 MB EEG-only; `.work/runs` ~72 GB, `.work/env` ~13 GB; CBraMod/LaBraM/UBM/Brain-OF checkpoints present, F3/F4 blocked; fMRIPrep/FSL/ANTs/FreeSurfer absent, FreeSurfer license ABSENT/UNREADABLE (contents not printed). CPU-only verifier 205 checks/0 failures; conservative <1 CPU-h, 0 GPU/downloads/payload/outcomes/fitting/checkpoints, new storage <1 MB. MULTI-CLARID metadata-feasible reduced-budget/reduced-support distributed-preprocessed track only (eligibility UNVERIFIED, no payload); Charité access/DUA pending; ATR application/noncommercial pending; no external validation result. Decision `ICME_R0_AUDIT_COMPLETE_STOP`; STOP after ICME-R0; no automatic progression.

## ICME-R2A — MULTI-CLARID three-participant bounded acquisition and technical qualification (2026-12-22)

- Accepted ICME-R0 complete/verified; authorized only ICME-R2A. Starting verified base HEAD `7d054f9ee8f9c8b30a44d6f30e5c73b38551dad2` on `codex/t0-transfer` (PR #3), clean worktree; preserved all historical decisions/exposure/frozen artifacts. Freeze before acquisition: verified OpenNeuro ds005795 1.0.0 snapshot `a225eb4608bd72e20a6aa6aa6fdda09692f77a7f`/CC0/670-object tree-S3 path match (size discrepancy 6,887,944,978 vs 6,902,188,541 B recorded), 34/34 rest availability, no fieldmaps (0/670), distributed author-preprocessed BrainVision Analyzer provenance, deterministic metadata-only hash selection of three participants (anonymized pilot_A/B/C; technical-pilot exposed permanently ineligible untouched evaluation), private isolated root label `icme-r2a-multiclarid`, 60-object allowlist with official annex/raw checksums; synthetic fixtures/tests passed 43/0 before payload.
- Acquisition: 60/60 objects / 387,783,761 B downloaded only from frozen allowlist official OpenNeuro S3 paths, size/SHA-256/MD5/ETag verified; no learning-task/other-participant/raw-request/fmap data; public-safe receipt PASS. Qualification (distributed preprocessed track only; exact P6 19-ch contract; MNE 1.13.2 500→200 Hz event-preserving; 16-s pretrigger/3200 samples inclusive 3201 centering/four ordered 4-s bins; B720≥240/B360≥120; no raw AAS/BCG reprocessing/BOLD signal/ROI/EEG–BOLD/model work): all pilots passed acquisition integrity, channel identity/units/QC, 300-trigger/vmrk/MNE-annotation sync (0 jitter/0 drift, exact positions), H0 count-consistent 300-volume alignment TR2.0 residual 0 ms, resampling/windows, BOLD/anatomical headers. `pilot_A` `TECHNICAL_NO_GO` (hard B720 support fail: 2 direct frame-RMS outliers→12 HRF-contaminated frames; total valid 264, longest contiguous 159 [8,166]; B360 PASS); `pilot_B`/`pilot_C` `TECHNICAL_BLOCKED` (no hard fail; 292/292 [8,299], B720/B360 PASS) due unresolved EEG reference (`Unknown`/empty header refs), documentation-silent dummy-volume provenance, and undocumented exact author artifact-correction parameters. fMRI prerequisites BLOCKED/not executed: BOLD 80×80×37×300, 37 valid SliceTiming, TR2.0, T1w/PDw headers present, no fieldmaps, no fMRIPrep/FSL/ANTs/FreeSurfer/license/container, no BOLD signal/ROI work. Physio TSV structurally inconsistent all pilots (embedded headers/3 segments/duplicate/~99.2 Hz vs 496 Hz sidecar) reported fail-closed/not repaired; ECG/CWL/gradient diagnostics descriptive only with explicit limits.
- Implementation defects versioned/repaired (Unicode micro units, headerless/embedded-header physio parsing); frozen v1 lib/config/synthetic report/pre-access receipt preserved byte-identical; failed attempts preserved privately/counted; repair regression tests 12/0; no thresholds/methodology changed. Independent verifier 106 checks/0 failures recomputed integrity/event mapping/resampling/channel QC/windows/support/gates/diagnostics/public-safety/caps. Resources within caps: payload 387,783,761 B ≤2 GB; private apparent 388,804,121 B (470 MB block) ≤8 GB; metadata ~0.6 MB ≤500 MB; CPU ~47.6 script CPU-s (<0.5 CPU-h conservative) ≤12 CPU-h; 1 core; RAM ~1.10 GB ≤32 GB; GPU/containers/checkpoints/fitting/scoring/outcomes 0. Decision `ICME_R2A_TECHNICAL_QUALIFICATION_COMPLETE_PILOTS_NOT_COHORT_QUALIFIED`; three pilots do not establish cohort-wide eligibility; no external validation; STOP after ICME-R2A.

## 2026-12-21 — ICME-R2B-R4 internal evidence package (in progress)

Researcher authorized Tasks E1–E7. Task 0 froze `MASTER_FROZEN_SPEC.json`, `ICME_R2B_R4_E4_FROZEN_CONFIG.json`, `ICME_R2B_R4_E4_ALLOCATIONS.json`, repair record, resource plan and progress. E4 bounded matched-temporal-block experiment (B720; A/B/C; C1/C2/F1/F2; Arms A/C) qualified (178/0) before production fitting. E1/E2/E3/E6 verified and reported; E4 production/independent replay and E5/E7 pending. Preserve all historical blockers and exposure restrictions.

## 2026-12-21 — ICME-R2B-R4 complete (E1–E7)

Internal experimental evidence package completed and independently verified (137/0). E4 matched-temporal-block CPU Ridge experiment qualified (178/0) and independently replayed (16739/0) with frozen manifest unchanged; E1–E3/E5–E7 consolidated/verified; failed attempts preserved/counted; no methodology changes. All external technical blockers from ICME-R2A and prior remain preserved; STOP after E1–E7.

## 2026-12-21 — ICME-R5 adversarial audit and reporting repair complete

Independently audited E6 metric agreement, E2 closure/error-decomposition, primary interaction robustness, and E4 production/replay design; corrected reporting additively under `pilot/transfer/icme_r5/` while preserving frozen `icme_internal/` originals. Corrected E6 pairwise counts (all arms N3→N6 NMSE/R² 53/54, NMSE/r 37/54; N6→N9 54/54, 30/54; Arm A both 18/18, 12/18); E2 closure 5.329070518200751e-15 not 0.0; 15/15 primary Arm A interactions zero LOO reversals separate from 79/480 sensitive; E4 six B−C interactions 5 negative/0 positive/1 inconclusive; no scientific implementation defect found; design limitations/external blockers preserved. Final verifier 93/0. STOP after ICME-R5.

## 2026-12-21 — ICME-R6 complete

Executed reference-sensitivity, pairwise matrix, heterogeneity, headroom and cross-contract robustness analyses plus authorized E4 matched-random extension on existing P6-C random caches. Findings: alt-reference interactions relative to C2 are mixed/small with CIs including zero for most F1/F2/M1 vs C2; M2 vs C2 and C2 vs C1 negative at selected budgets/arms; C1 dispersion effect reported symmetrically without outlier labelling; NMSE/r/R² orientations retained separately; all 5 seeds retained, J near zero/variable, no equivalence or causal/confirmatory claim. Independent replay 1971/0; final verifier pending receipt. All prior blockers/exposures/frozen artifacts preserved.

## 2026-12-21 — ICME-R7 complete

Three-dataset technical expansion executed without new model comparisons. ds002739 release/24×2 inventory and three pilot aliases frozen; selective acquisition within 2 GB; event clock alignment from stimulus events passes validation (offsets vary per run; responses validate; confidence anomaly in pilots A/B); 771 BOLD volumes/TR2 headers pass; released BOLD found native oblique scanner space (xform codes 1/1), so DiFuMo-64 extraction blocked/not executed; EEG 19-channel mapping/full artifact QC limited by bounded compressed-range acquisition and duplicate decompressed prefix anomaly pilots B/C; status PARTIALLY_QUALIFIED. MULTI-CLARID recovery from R2A assets finds unresolved dummy/ref/provenance, no preprocessed BOLD derivatives, no local fMRI pipeline; status BLOCKED. NeuroBOLT preserved as existing qualified primary only; nominal external untouched 52 but 0 currently qualified. STOP after R7.

## 2026-12-21 — ICME-R8 complete

Technical recovery executed. ds002739 complete EEG acquisition for exposed pilots proved decoded EEG signals identical for pilots B/C both sessions (quarantined); pilot_A unique; channel mapping/units unresolved; full-record support heterogeneous. Task-local SimpleITK registration passed 6/6 ds002739 runs and 3/3 MULTI-CLARID pilots; synthetic 12/0; DiFuMo-64 private targets independently verified 9/9 (rel 1.1e-5). MULTI CAR prospective track mathematically validated for shared additive reference; dummy-volume timing remains unresolved; no fieldmaps/distortion correction. Readiness classifications separate: NeuroBOLT existing only; ds002739 PARTIALLY_QUALIFIED; MULTI-CLARID PARTIALLY_QUALIFIED; no full-cohort acquisition authorized. Final independent verifier 81/0 PASS. STOP after R8.


## 2026-12-22 — ICME-R9 complete

External cohort qualification/preparation stage executed with prior artifacts read-only. MULTI-CLARID ds005795 v1.0.0 synchronization audit failed on non-independent identical events/vmrk across modalities and pilots, BOLD estimated duration contradiction (+13.893 s), zeroed acquisition timestamps, missing dummy/discard/offset documentation and physio provenance anomaly; versioned synchronization qualification protocol recorded, author clarification prepared unsent, Task2/3 skipped and expansion stopped (classification NO_GO; 0 eligible untouched eval; 3 exposed pilots, 31 remaining not acquired). ds003768 existing three technical pilots only: fieldmap audit found single EchoNumber-2 magnitude-like image without Units/phase/B0 (SDC unusable, not invented); R8-style motion/registration/DiFuMo-64 ROI passed 3/3 with independent LS verification (286×64 targets, rel 3.66e-6–4.39e-6), resolving spatial blocker but not SDC; prior BCG ratio/channel/support hard failures and P7-A1a TECHNICAL_NO_GO preserved; B360 support-only feasibility limited to pilot_C N3/pilot_A N6-N9 with no eligible participant (NO_GO). P7-A2-R combined-condition data-dependent fixed-projector defect confirmed and prospective fixed-projector estimator verified on fresh synthetic seeds 9101–9104 (8/8 structural checks PASS; equivalence 3.11e-14 µV; adaptation/neural ratio 0.0033–0.0375; overlap adverse persists; no real-pilot application). Final independent verifier 37/0 PASS. STOP after R9.

## 2026-12-22 — ICME-R9B complete

Public external dataset ds007216 v1.2.0 (CC0) selected and qualified as a prospective fragmented/quasi-rest ExperienceSampling cross-condition extension (not uninterrupted resting-state; GradCPT excluded). Source/metadata audit resolved P7-A0 anomalies, verified 24 participants/140 ES runs and 17.43 GB selective cohort. Protocol frozen before signal payload (19 channels, 16-s histories, DiFuMo-64, B360 primary/B720 secondary, deterministic roles/eval, ES nuisance definitions); Amendments V1–V3 repaired raw-comparison neural gate, trigger mapping and noisy-ECG QRS detection preserving original negative/pre-repair values. Two pilots passed all checks including R8/R9 motion/registration/ROI independent LS and 300/308-frame support (fixation-only S1 25/24 limitation). Conditional cohort processed all 24; 2 selected-run failures recovered by predeclared same-participant first fallback runs and 1 participant remained ineligible after fallback (cardiac residual >0.30; final attrition 1/24): B360 eligible 23 (train 10, untouched eval 13, qualified), B720 eligible 17 (train 8, eval 9, not qualified); classification **READY_FOR_EXTERNAL_EXPERIMENTS**; Task5 bounded dataset fallback not triggered. Final verifier 51/51 PASS. STOP after R9B.


## 2026-12-22 — ICME-R10 complete

Prospective external replication on ds007216 (fragmented/quasi-rest ExperienceSampling extension, B360 only, 23 eligible = 10 training-core + 13 untouched evaluation, 10 LOO universes ×12 draws, 14 representations: C1/C2/F1/F2/R1/R2 five seeds, 420 prediction shards/25,200 records) executed after pre-outcome protocol/config/code freeze committed as `168fb8e…`. Independent verifier PASS **100/100** including exact feature reconstruction and 42-case readout replay. Primary F1-vs-C1 Arm A N3−N9 NMSE interaction **+0.004487** (95% CI +0.002819..+0.006155, p=7.72e-5, sign-flip p=2.44e-4, 13/13 positive) = **CONTRADICTORY_OPPOSITE_DIRECTION** (historical NeuroBOLT negative); absolute predictive validity **INCONCLUSIVE** (NMSE ~0.975–0.981, r ~0.01–0.064, negative R², CIs include >1/null comparisons fail); C1-baseline **REFERENCE_INCONCLUSIVE** under frozen rule (both C1/C2 positive significant); F1 pretraining **CONTRADICTORY_OPPOSITE_DIRECTION** (J_G +0.003990, Holm p=0.000132), F2 secondary **SUPPORTED_PRETRAINING_SPECIFIC_ALLOCATION_GAIN** (J_G −0.003411, Holm p=0.010165), overall follows primary F1. Shift30 null CI includes 0; shift60 negative significant disclosed; nuisance-only residualized NMSE 1.374, raw nuisance in-sample R² 0.568, residual R² ~7e-17; calibration/decomposition, period composition and LOO reported. Numerical closure addendum (max rel 2.5e-15, absolute scale caveat). Resources: payload 0 B; private ~10.364 GB (<30 GB); GPU all jobs <0.20 GPU-h (<12); CPU ~2.7 CPU-h (<150); RAM <3 GB; max 8 workers; 5 preserved attempts including versioned bootstrap-indexing repair 005; 0 new installs/checkpoints. STOP after ICME-R10.

## 2026-12-23 — ICME-R11 complete

Retrospective allocation validity and readout mechanism audit on frozen R10 ds007216 B360 caches/allocations (n=13) and public NeuroBOLT aggregates, after pre-diagnostic freeze commit `42ea146…`. Task1 corrected reversed R10 verbal G/I/J semantics additively (frozen R10 artifacts preserved) and confirmed cross-dataset F1−C1 sign reversal (historical −0.011639 vs R10 +0.004487; paired A−C difference +0.008403, 95% CI [0.005530,0.011275], 13/13 positive). Task2 5-rho fixed effective-df sweep found all fixed-df F1−C1 interactions negative (rho .01 −0.003916, exact match to Arm C 8.9e-16) while Arm A adaptive is positive → READOUT_DEPENDENCE_SUPPORTED; absolute performance INCONCLUSIVE (CI uppers >1, does not beat nulls); corrected pretraining F1 J_G +0.003990 supported positive, F2 −0.003411 contradictory. Task3 exact decomposition/control audit: energy component dominates (Arm A +0.004634; alignment −0.000147 non-significant; A−C energy +0.010336 vs alignment −0.001933), synthetic null observed outside 95% interval but eval-only shifts preserve/strengthen positive association, participant-specific offsets near zero; temporal specificity ESTIMATION_VARIANCE_OR_NONSPECIFIC, estimation decomposition ESTIMATION_VARIANCE_DOMINATED_OR_INCONCLUSIVE. Final ICME viability **VIABLE_METHODOLOGICAL_WARNING_PAPER**. Independent verifier PASS 746/746; resources private 8.449 GB, CPU conservative 22.782 core-h, GPU 0, payload 0; caveats (10-draw null add-one floor, signal RMS 2× config vs protocol prose, Task1 bootstrap dtype, additive analysis debugging) disclosed in `R11_TECHNICAL_NOTES.md`. R10 frozen artifacts preserved; STOP after R11, no R12/manuscript.


## 2026-12-23 — ICME-R12 complete

Prediction-energy theory and methodological validation on public literature/repositories, controlled synthetic simulations and frozen ds007216 caches, after freeze commit `6c5e321…` (amendment V1 privacy path hygiene before R12E). R12B exact conditional null prediction-energy derivation (i.i.d. 1/n+||M||²/m and general block-covariance trace) verified 35/35 fixtures; matched-df counterexamples +30.7% random-X energy gap and 19.6x eval-alignment ratio; CV selection energy excess +0.0191. R12C 8 null scenarios ×600 reps + 3 known-signal scenarios ×4 SNR×200 reps: analytic i.i.d. formula 84/84 cells; AR(1) inflation median 4.47x; pooled diagnostic rank 0.740 (<0.80); NEC_0.05 failed predeclared null-reduction (H ratio 2.53 vs tuned A, 1.25 vs fixed-df .01; <50% sig-rate reduction) and known-signal retention (0.13–0.22); coverage 12.3%; label NOT_SUPPORTED. R12E retrospective on 14 reps×10×36 allocations: R10/R11 replay ≤2.7e-10, closure ≤2.7e-15; i.i.d.-proxy validation Spearman 0.292/0.171, gap Pearson 0.640/0.420 → RETRO_DIAGNOSTIC_NOT_SUPPORTED; real F1−C1 Arm A +0.004487 vs fixed-df .01 −0.003916, fixed-norm 100 −0.004014, NEC_0.05 −0.004114 (sign reversal, REAL_INTERACTION_SIMILAR); absolute validity unfavorable/inconclusive. Final `PREDICTION_ENERGY_THEORY_ESTABLISHED_CONTROL_AND_RETROSPECTIVE_IID_PROXY_NOT_SUPPORTED`; independent verifier PASS 75/75; resources private 0.084 GB, CPU 4.247 core-h conservative, RSS 0.219 GB, GPU 0, payload 0. Caveats: freeze amendment V1, timed-out synthetic attempt-001, post-freeze analysis decision-condition repair, additive post-freeze coverage/analysis scripts, no real-feature known-signal control, ds007216 n=13. STOP after R12; no manuscript/third-dataset execution.

## 2026-12-23 — ICME-R12F complete

Paired allocation-interaction uncertainty and covariance-aware null diagnostics on public literature/repositories, controlled synthetic null/known-signal experiments and frozen ds007216 B360 caches, after pre-outcome freeze commit `ecd09ad…` (derivation verification 30/30; pre-execution tests 11/11). R12F-A audited R12 coverage estimand and scenario-specific allocation seeds; shared-manifest 600 reps×8 scenarios yielded `SHARED_MANIFEST_SENSITIVE` (all paired diffs within 3 SE; mean per-rep sign agreement 0.536; fixed-arm centered correct-null rejection mostly ~4–9% shared vs ~12–27% original; rejecting I=0 under nonzero null distinguished). R12F-B exact paired Gaussian quadratic/bilinear interaction moment formulas verified 30/30; fixed-V exactness not claimed for estimated/random denominators. R12F-C primary null 600 reps fixed V=1: `ORACLE_COV_VALID`; `TRAIN_ONLY_COV_VALID` (AR1/empirical train-only ~23×/6× MAE reduction vs iid, coverage ~0.93–0.96, Spearman ~0.99/0.98); `STRICT_TRAINONLY_CV_VALID`; iid proxy miscalibrated; `PARTICIPANT_T_MISCALIBRATED` (energy coverage 0.556/total 0.942); nested full-pipeline surrogate (100 designs×199×6) `SURROGATE_NULL_MISCALIBRATED` (rejection/coverage/bias pass; variance ratio energy 0.072/total 0.203/alignment 0.898; pooled-mixture sensitivity energy 0.799/total 0.824/alignment 0.898); `KNOWN_SIGNAL_DISCRIMINATION_SUPPORTED` (SNR8 known_ar shifts large/negative CIs exclude 0; method-5 total power 0.992–1.000; matched-null false rejection 0.055); `REVERSAL_PREDICTION_SUPPORTED` (zero fixed-arm true reversals caveat). R12F-D exploratory ds007216 phase-surrogate null (S=199, 4 reps×2 variants, 80 universe tasks; parity max abs 2.58e-15): Arm A F1−C1 total +0.004487 exceeds (primary p=0.030, centered p=0.020) and energy +0.004634 exceeds (p=0.020 both); fixed_df.01 total −0.003916 p=0.93 and fixed_norm100 total −0.004014 p=0.51 no exceedance; label `RETRO_OBSERVED_EXCEEDS_SURROGATE_NULL_ARM_A_TOTAL_ENERGY_ONLY_FIXED_ARMS_NO_EXCEEDANCE`; exploratory only. Final decision `COVARIANCE_AWARE_NULL_DIAGNOSTICS_SUPPORTED_IN_NULL_VALIDATION_SURROGATE_MISCALIBRATED`; independent verifier PASS 62/62; resources private 0.184 GB (<15), conservative CPU 18.059 core-h (<120), max 8 workers, GPU 0, payload/downloads/checkpoints/new access 0. Caveats: surrogate variance-ratio definition/sensitivity, zero fixed-arm reversals, known_iid fixed-arm shift CIs include 0, ds007216 n=13 fragmented quasi-rest, exploratory phase edge effects; disclosed in `R12F_TECHNICAL_NOTES.md`. R12/prior frozen artifacts unchanged; STOP after ICME-R12F, no manuscript/new mitigation search/R13/third-dataset access.

## 2026-12-23 — ICME-R12G complete

Final statistical calibration and covariance-aware diagnostic qualification on public literature/R12-R12F receipts and fresh synthetic simulations, after pre-outcome freeze commit `e8d3629` (derivation verification 39/39; Task3 structural checks 48/48; precision/runtime projection). Task1 audit reconstructed R12F variance ratios (energy .0716/alignment .8983/total .2028; pooled-mixture .7993/.8984/.8238; conditional/residual .6696/.8960/.8299), identifying both estimand/criterion mismatch and residual surrogate variance under-dispersion; original `SURROGATE_NULL_MISCALIBRATED` and failed NEC/i.i.d. decisions preserved. Task2 (600 fixed-arm draws/DGP; nested D=150×H=4×S=99 with fixed+random V; known-signal D=60×H=3×S=79): fixed-arm fixed-V oracle Gaussian moments valid across iid/AR/MA2/participant-heterogeneity/shift; train-estimated covariance and strict train-only CV not valid in-domain; phase surrogate passes all frozen criteria on fixed arms across 5 DGPs/both V modes but fails adaptive Arm A matched variance ratio (14 cells, mostly slight under/over-dispersion), parametric fails 41/90 cells; both `SURROGATE_NOT_QUALIFIED`; known-signal moderate SNR=1.0 power fails predeclared ≥0.80 gate (`KNOWN_SIGNAL_DISCRIMINATION_NOT_VALID`). Task3 B270/B360-small/B180 structural PASS but small-cohort reliability fails for B270/B360 (adaptive Arm A variance ratio .48–.64 B270; B360-small energy coverage/variance and A alignment/bias; B180 not uniformly reliable) → `SMALL_COHORT_B270_B360_NOT_RELIABLE`. Task4 versioned contract `R12G-DIAGNOSTIC-CONTRACT-V1`, reference implementation, deterministic fixtures/tests PASS 6/6; final decision **`R12G_NO_QUALIFIED_PRIMARY_PROSPECTIVE_DIAGNOSTIC`** under predeclared full-qualification rule (no threshold tuning). Independent verifier PASS 57/57; resources conservative CPU 17.502 core-h (<120), max 8 workers, GPU 0, private storage 0.063 GB (<12), no participant/checkpoint/R11G/dataset-branch access. Disclosed additive analysis repair (alignment exclusion from fixed-arm criteria, strict-CV duplicate rows) and fixture p-value assertion correction; frozen files unchanged. **STOP after ICME-R12G**, no R13/manuscript/mitigation search/further data access.


## 2026-12-24 — ICME-R12H-R complete (repair + frozen R12H completion)

Confirmed correlated participant-varying sensitivity indexing defect in frozen `r12h_sim.py` via sentinel/direct audit; preserved original frozen files/hashes and 245 original C1 task outputs; additively repaired via explicit source/destination rows (`R12H_R_REPAIR_MANIFEST.json`) and parity-verified exact-equivalent v2 algebraic metric executor (`R12H_R_REPAIR_V2_MANIFEST.json`); 1,440 repaired tasks complete (0 errors, closure ≤6.7e-16), original verified unaffected outputs reused, affected rows recomputed with identical seeds/inputs. Completed frozen Tasks 1–4 and independent verification **PASS 47/47**: Task1 PASS 98/98; frozen classification/final decision `R12H_REVERSALS_PERSIST_UNDER_USEFUL_PREDICTION` (21/100 primary useful cells; 46 expected reversals: 11 jointly useful/35 non-useful; 11 useful reversals include F1 common_balanced strong A vs C finite rate 0.996 and A vs fixed_norm100 0.930). Additive interpretation audit separately reconstructs `D_interaction=(G_F1,A−G_C1,A)−(G_F1,C−G_C1,C)` primary mean −0.002887 (energy −0.005361, alignment +0.002474; 10/10 CIs exclude 0, 1/10 joint-useful) and reference mean −0.002922, distinct from frozen readout `D_{a,b}`. Prior R10–R12G decisions/frozen artifacts preserved; resources conservative CPU 14.999/150 core-h, max 8 workers, RSS 1.383 GB single-worker (<48 GB), private storage 3.288/12 GB, GPU 0, downloads/new data 0. STOP after ICME-R12H-R; no R13/R14/manuscript/mitigation search/NeuroBOLT or new data.
