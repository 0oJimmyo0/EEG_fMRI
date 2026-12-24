# Evidence Registry

Status: R0 index of hypotheses, experiments and findings for the
ICME/ICML working track (`codex/t0-transfer`). Labels follow the nine
categories specified by R0: `ACTIVE_PRIMARY_EVIDENCE`,
`ACTIVE_SUPPORTING_EVIDENCE`, `ACTIVE_UPSTREAM_DEPENDENCY`,
`HISTORICAL_EXPLORATORY`, `RETIRED_TESTED_METHOD`,
`INCONCLUSIVE_OR_DEFERRED`, `INVALIDATED_IMPLEMENTATION`,
`CLOSED_TECHNICAL_QUALIFICATION`, `PROPOSED_NOT_AUTHORIZED`.
Current authorization is in [CURRENT_STAGE.md](../CURRENT_STAGE.md); full
chronology is in [RESEARCH_HISTORY.md](RESEARCH_HISTORY.md). No entry below
authorizes execution. Untested central hypotheses are not labelled
scientifically rejected.

## Active supporting evidence — P6-D-A mechanistic/normalization-sensitivity synthesis (same-cohort discovery; 2026-12-21)

### E28 — P6-D-A amended transductive/UBM-alternative sensitivity and Task-1 mechanistic diagnostics
- **Label:** `ACTIVE_SUPPORTING_EVIDENCE` (bounded same-cohort 12-participant/15-training-role-scan discovery-cohort descriptive mechanistic/normalization-sensitivity synthesis only; not confirmatory/FWER/causal/external/deployability/pretraining-specific evidence; P6-D complete/independently replayed PASS; STOP after P6-D; P7 `PROPOSED_NOT_AUTHORIZED`).
- **Original research question:** Under the explicitly authorized P6-D-A amendments A1–A3, do representation geometry/readout diagnostics and two controlled normalization interventions—scan-specific `transductive_full501` scaling and allocation-specific training-only UBM alternative scaling—clarify representation-dependent supervision-allocation behavior without causal/confirmatory/external claims?
- **Experiment/implementation:** fresh frozen config (`ffae2191…`), amendment A1–A3, source/implementation audit, pre-access freeze (`c6773f6c…`) created before real-data access, synthetic verification PASS 27/0, and representative real-data CPU/GPU smoke qualification PASS 18/0; historical frozen UBM cached-feature tolerance (`atol=1e-4`, `rtol=1e-3`) retained without relaxation after root-cause isolation to official Processor positions plus official-domain float64 pre-window scaling (exact `0.0` manual/fresh-official vs cached parity). Task-1 diagnostics v3 and independent replay PASS (`TASK1_INDEPENDENT_REPLAY_PASS`, 307,477 numeric checks/0 failures) recomputed geometry, standardization, α/df/boundary/near-tie with corrected interior-excludes-all-boundary definition and arm-specific denominators (primary 432/arm × A/H/C =1,296; random 192/arm × A/C =384), cross-participant covariance/subspace, MSE decomposition/closure/contrasts/universe-draw sensitivity, prediction-target covariance/calibration and temporal autocorrelation/ESS across 16 representations (six primary + ten architecture-matched random encoders). Task-2 production executed **4,320 scan-specific `transductive_full501` Ridge models** (24 condition groups; held-scan-only 501-frame feature mean/scale, transform allocated training and held scan, frozen P6-B1 Arm A α, no held-target access during scaling/fitting/prediction, explicitly non-deployable) plus **192 allocation-specific UBM alternative-scaler outer models** (4 condition groups; official per-channel `RobustScaler` on exact per-source-scan deduplicated unions of allocated training-window physical samples, preserving official preprocessing/positions/clip ±20/two 8-s halves/checkpoint/bf16/batch_frames=8; non-primary/non-deployable training-only scaler sensitivity distinguished from official full-record preprocessing), totaling 4,512 outer models / 28 condition groups.
- **Verification status:** independent complete-matrix replay PASS **`INDEPENDENT_REPLAY_PASS`** with own loaders/fitter/scorer/analysis (no production fitting/scoring oracle): all 4,320 transductive + 192 UBM records re-fit; transductive max scaler mean/scale `0.0`, coef `2.04e-16`, intercept `3.55e-15`, pred abs `1.49e-8`/rel `6.41e-7`; UBM refit and deduplicated-union scaler provenance exact `0.0`; 28-group scoring metric/diagnostic parity exact `0.0` across 52,416 metric + 20,160 diagnostic elements; intervention-analysis max abs `3.33e-16`; common-reference denominator hashes matched P6-B1 all universes; Task-1 diagnostics all 307,477 checks reproduced (max comparison detail documented with ill-conditioned condition extrema tolerance). Final closeout PASS (`P6DA_FINAL_EXECUTION_RECEIPT.json`: 47 checks/0 failures, fresh contract tests 5/5, 17 deliverables verified, public-safety scan 58 files clean); versioned repairs 001–009 preserved frozen originals byte-identically and counted all failed/cancelled attempts/verifications (`P6DA_REPAIR_RECORD.md`).
- **Resource/outcome:** final cumulative CPU `5.475769`/24 allocated core-hours, A6000 GPU `1.484734`/3 GPU-hours (max one concurrent; max GPU job `1,286.1 s` ≤30 min), private storage `8,026,677,721`/20,000,000,000 B; 45 ledger events including 9 failed attempts; zero downloads/new checkpoints/neural training/shared-env edits/ACM MM changes. Descriptive outcome only: primary/random interaction patterns from P6-B1/P6-C preserved alongside absolute/decomposition/weak-prediction diagnostics; metric-orientation audit confirms oriented R² agreement 30/30 primary and 40/40 random, oriented Pearson agreement 29/30 primary (single genuine oriented disagreement `M1|C|B720`) and 40/40 random, correcting a premature F2 metric-disagreement reading; transductive NMSE changes heterogeneous (1/24 negative; mean +0.00792; C1 reference shifts, |ΔG_ref_C1| up to 0.01036); UBM alternative NMSE changes small positive (mean +0.000732 across 4 groups) with mixed-sign M1 interaction change by budget (+0.000564 B1440, -0.000563 B720); weak Pearson ROI counts average 9.18/64 and constant-prediction ROI counts 0; F1 pretraining-specific benefit not established and no M1/M2 pretraining claim; all negative/contradictory/random-seed findings reported without rescue. Public-safe artifacts under `pilot/transfer/p6/p6d/` including `P6DA_SCIENTIFIC_DECISION.md`, `P6DA_TASK1_DIAGNOSTICS_REPORT.md`, `P6DA_TASK2_INTERVENTION_REPORT.md`, `P6DA_INDEPENDENT_REPLAY_RECEIPT.json`, `P6DA_FULL_RESOURCE_LEDGER.md`, `P6DA_EXTERNAL_REPLICATION_PROPOSAL.md` (NOT AUTHORIZED/NOT EXECUTED), `P6DA_FINAL_EXECUTION_RECEIPT.json`.
- **Supports / does not support:** supports bounded same-cohort descriptive statements about readout/geometry associations and sensitivity of allocation interactions to scan-specific or training-only alternative scaler access; does not support confirmatory/FWER/causal/external-validation/deployability claims, causal pretraining attribution, M1/M2 pretraining-specific claims, treatment of transductive or UBM-alternative regimes as deployable replacements for frozen pipelines, or authorization of external replication/P7.

## Inconclusive/deferred — P6-D Task-0 feasibility blocker (2026-12-20)

### E27 — P6-D restored amended mechanistic/normalization-sensitivity scope: Task-0 feasibility blocked before real-data execution
- **Label:** `INCONCLUSIVE_OR_DEFERRED` (Task-0 scope recovery, source/implementation audit and synthetic feasibility profiling only; decision `P6D_BLOCKED_FEASIBILITY_BEFORE_REAL_DATA_EXECUTION`; no P6-D pre-access freeze, real-data extraction, target decode, fitting, scoring, intervention execution or scientific result; P7 `PROPOSED_NOT_AUTHORIZED`).
- **Original research question:** As frozen in P6-B0/P6-B0-A, do representation geometry (spectrum/effective rank), cross-participant covariance/subspace variability, temporal autocorrelation/ESS, alpha/eff/df/regularization sensitivity, MSE decomposition/prediction-variance/correlation–NMSE disagreement and controlled normalization interventions explain observed allocation interactions across conventional, pretrained and architecture-matched random representations, with exactly 1,152 non-deployable `transductive_full501` fixed-alpha outer refits + 192 qualified `UBM_fullrecord_vs_training_scaler` outer refits = 1,344 outer fits and no `calib64_disjoint`/52-frame substitute?
- **Experiment/implementation:** explicit researcher prompt accepted `P6C_FULL_COMPLETE_INDEPENDENTLY_VERIFIED`, rejected the latest analysis/documentation-only P6-C P6-D proposal as insufficient and restored the original amended scope. Task-0 recovery under `pilot/transfer/p6/p6d/` produced `P6D_FROZEN_CONFIG.json` (recovered-scope estimands/diagnostics/resource/verification contract; status blocked), `P6D_SOURCE_IMPLEMENTATION_AUDIT.md` and synthetic-only profiling/audit receipt. Official UBM `Processor`/`EegExtractor` path audited: notch `[50,60]`→FIR `0.1–75 Hz`→200 Hz resample→full-record per-channel `sklearn.RobustScaler`→window extraction→clip ±20→float32; synthetic official Processor output matched manual full-record filtered/resampled + official RobustScaler + clip within max abs `4.77e-7` (rel `1.46e-7`). Official-source A6000 synthetic UBM throughput measured `135.8–143.1 frames/s` across batch 8–256 (frozen batch_frames=8: `136.2 frames/s`; model load ~28–30 s).
- **Feasibility/blocker outcome:** literal 192-allocation UBM alternative per-allocation scaler requires 568,080 support frames =1,136,160 8-s half-window encodes; forward-only 66.2–69.5 min (1.10–1.16 GPU-hours) before model load/preprocessing/scaler estimation/window construction/IO, exceeding the authorized A6000 GPU ≤1 GPU-hour cap; two synthetic profile jobs consumed 103 s=0.0286 GPU-h. Literal per-allocation features for independent replay require 3,490,283,520 B versus the frozen 46,172,160 B single-cache planning line item. `transductive_full501` wording conflicts with multi-scan outer-held folds (4/4/4/3 scans): per-evaluation-scan scaler implies 4,320 refits/models versus frozen 1,152, while one model per allocation requires unspecified pooling/aggregation. Exact UBM allocated-segment sample definition also unresolved. No methodology was silently changed; feasibility gate stopped before real-data access/pre-access freeze. Synthetic-only P6-D usage CPU `0.048611`/12 core-h, A6000 GPU `0.028611`/1 GPU-h, private storage ~10 KB/10 GB.
- **Resource/outcome:** public-safe Task-0 artifacts under `pilot/transfer/p6/p6d/`: `P6D_FROZEN_CONFIG.json`, `P6D_SOURCE_IMPLEMENTATION_AUDIT.md`, `P6D_FEASIBILITY_BLOCKER_REPORT.md`, `P6D_FEASIBILITY_RECEIPT.json`, `P6D_FULL_RESOURCE_LEDGER.md`, `P6D_EXTERNAL_REPLICATION_PROPOSAL.md` (not issued), `P6D_TASK0_STATUS_RECEIPT.json`; geometry/intervention results, independent replay, scientific decision and final execution receipt not generated due to blocker. Preserve P6-B1/P6-C/historical artifacts byte-identically, development CLOSED, former locked-test EXPOSED/unavailable, ACM MM isolation, F3/F4 blockers, UBM/Brain-OF limitations and P7-A1a `TECHNICAL_NO_GO`. **STOP; await explicit researcher decision on protocol clarification/reduced scope and/or increased GPU/storage caps; P6-D execution remains blocked; P7 NOT AUTHORIZED.**
- **Supports / does not support:** supports a bounded feasibility/stop decision and transparent accounting of the restored P6-D requirements; does not support any P6-D mechanistic/scientific/normalization claim or external-replication proposal, and does not authorize P7 or silent methodology changes.

## Active primary evidence — P6-C architecture-matched random pretraining controls (same-cohort discovery; 2026-12-20)

### E26 — P6-C bounded architecture-matched fully random downstream pretraining controls for F1 CBraMod and F2 LaBraM Base
- **Label:** `ACTIVE_PRIMARY_EVIDENCE` (bounded same-cohort 12-participant/15-training-scan discovery-cohort descriptive pretraining-control results; fully random downstream encoding only; not confirmatory/FWER/causal/external/generalization evidence and not a tokenizer-only/partially-pretrained or four-architecture/M1/M2 claim; P6-C complete/independently replayed PASS; STOP after P6-C; P6-D/P7 `PROPOSED_NOT_AUTHORIZED`).
- **Original research question:** In the completed P6-B1 discovery-cohort pretrained F1 CBraMod and F2 LaBraM Base representation-family pipelines, do architecture-matched fully random downstream encoders reproduce the pretrained representation-dependent supervision-allocation contrast, and what are the absolute performance and diagnostic differences across five initialization seeds?
- **Experiment/implementation:** fresh P6-C config (`8b756135…`) and pre-access freeze (`3e5f8d7d…`) created before real-data access, binding official pinned sources/revisions, initializations (CPU official constructors after seed protocol; CBraMod `proj_out=Identity`, fixed zero `mask_encoding`; LaBraM `labram_base_patch200_200(num_classes=0,use_mean_pooling=False,init_values=0.1)`, released downstream forward uses TemporalConv and does not instantiate/load VQ-NSP `vqnsp.pth`), seeds `[11,23,47,89,137]`, no checkpoint/tokenizer load in random arm, role guard and resource caps. Task-1 synthetic qualification PASS (90 checks/0 failures; exact pretrained/random key/shape/dtype parity, only CBraMod fixed zero mask_encoding equal pretrained, zero learned tensors equal pretrained, same-seed deterministic, distinct seeds, CUDA autocast parity/repeat/batch/permutation/state immutability) and independent verification PASS (328 checks/0 failures; fresh independent official-source constructions reproduce all 10 state fingerprints, pretrained load/parity and CPU direct-vs-adapter forward parity). Target-free extraction of 10 encoders ×15 training-role scans =150 ordered19ch 800-d float32 caches (support frames 33–533; 241,160,700 B; fresh-decode repeats 0; no targets opened) independently verified PASS (`CACHE_VERIFICATION_PASS`, 1,787 checks/0 failures, fresh EEG-only raw geometry all 15 scans, role/target-free). Representative pre-scaling readout pilot PASS (`PILOT_VERIFICATION_PASS`, 4 representative allocations spanning B1440/B720 and N3/N9 ×10 encoders ×Arms A/C; 40 inner selections/120 inner fold partitions/80 outer configurations/1,640 solves-or-equivalent; 40/40 exact selected alphas; sklearn/prediction/metric parity within frozen tolerances). Exact frozen random matrix executed in 40 private shards: **3,840 outer fit configurations / 5,760 inner fold partitions / 78,720 Ridge solves-or-equivalent** (192 P6-C allocations per encoder = 4 outer folds ×12 draws ×budgets B1440/B720 ×N3/N9; Arms A extended 13-alpha grid and C fixed effective df rho=0.01; artifacts 1,647,329,280 B; predictions 1,846,886,400 B). Pretrained F1_ordered/F2_ordered P6-B1 artifacts reused read-only only after exact config/freeze/receipt/feature-cache/scoring-array/prediction-shard hash identity, evaluator-only common-reference denominator hash match all universes, and independent re-scoring of 768 P6-B1 prediction records against P6-B1 scoring arrays (16 reused condition groups; no pretrained refit). Production scoring computed 96 condition groups (80 random +16 reused), all 13 metrics (common-reference NMSE primary, raw MSE, Pearson r, R², bias, prediction/target variance, budget-local NMSE, MSE decomposition B2/A2/U/S2/R), alpha/df/boundary and constant/weak-prediction diagnostics, and descriptive G/J analysis with participant-level first aggregation.
- **Verification status:** independent complete-matrix replay PASS **`INDEPENDENT_REPLAY_PASS`** (own loaders, numpy Ridge/fixed-df fitter, metrics/diagnostics and analysis; no production fitting/scoring oracle): all 3,840 production records re-fit and compared with exact `0` maxima for scaler, coefficients, intercepts, singular values, predictions, selection curves, achieved-df and analysis; Arm C fixed-df target relative error max `6.17e-16`; 1,920/1,920 Arm A selected alphas exact; independent random scoring matched production across 149,760 metric elements and 34,560 diagnostic elements (max abs `0`); reused P6-B1 16 groups /768 records re-scored matched P6-B1 and P6-C arrays with max abs `0`; common-reference denominators independently matched all 4 universes. Final closeout PASS 61 checks/0 failures, fresh contract tests 5/5, 21 public deliverables, public-safety clean; versioned repairs 001–006 preserved freeze-bound originals byte-identically and counted all failed/cancelled attempts (`P6C_REPAIR_RECEIPT.json`; `P6C_REPAIR_RECORD_ADDENDUM.md`), including initial verification assertion-only miss, cancelled/failed setup attempts, post-output summary-print failures, scoring group-key lookup failure, replay random-array mask failure and closeout benign-key check failure.
- **Scientific/methodological outcome:** descriptive bounded results for F1/F2 discovery cohort only. Across 8 architecture×budget×arm cells, J = G_pretrained − mean_seed(G_random) mean was positive in 1/8 and negative in 7/8 cells (F1 B1440 A −0.00104, C −0.00080; F1 B720 A −0.00427, C −0.00274; F2 B1440 A +0.00296, C −0.00045; F2 B720 A −0.00098, C −0.00080); all |J mean| <0.01; participant J values were mixed-sign in 8/8 cells; per-seed J_seed means were not uniformly same-sign in 6/8 cells; seed SD/range and leave-one-seed-out ranges retained for every cell. Absolute N3/N9 NMSE/r/R² and pretrained-minus-mean-random differences show F1 random encoders lower r (~0.16–0.20 vs pretrained ~0.24–0.27) and higher NMSE (~0.97–0.99 vs ~0.95–0.98; pretrained-minus-random NMSE negative ~ −0.007 to −0.020, r positive ~+0.072 to +0.075), whereas F2 pretrained vs random shows smaller positive NMSE differences (~+0.002 to +0.011), small positive r differences (~+0.002 to +0.014), negative R² differences (~ −0.002 to −0.010) and small/mixed G/J — contradictions retained without rescue. Random alpha boundary hits in 27/80 random condition groups; all per-seed alpha/df/prediction-variance/constant-weak diagnostics reported (constant/near-constant ROI fractions 0 in all conditions; weak |r|<0.05 ROI fractions reported per group). No seed selection, no n=60 inflation, no confirmatory p/FWER gate, no causal/external/generalization/pretraining-specific/overclaim.
- **Resource/outcome:** final cumulative including all failed/cancelled attempts and verification/closeout: CPU `5.316056`/12 allocated core-hours, A6000 GPU `0.180510`/4 GPU-hours (max one concurrent; all GPU jobs ≤30 min), private P6-C storage `3,755,947,039` B /10,000,000,000 B; zero downloads/new checkpoints/neural training/shared-env edits/ACM MM changes. `P6C_FINAL_EXECUTION_RECEIPT.json` decision `P6C_FULL_COMPLETE_INDEPENDENTLY_VERIFIED`; public-safe artifacts under `pilot/transfer/p6/p6c/` including `P6C_SCIENTIFIC_RESULTS.json`, `P6C_SCIENTIFIC_DECISION.md`, `P6C_FULL_RESOURCE_LEDGER.md`, `P6C_P6D_SCOPE_PROPOSAL.md`. Preserve P6-B1/historical artifacts, development CLOSED, former locked-test EXPOSED/unavailable, ACM MM isolation, F3/F4 blockers, UBM/Brain-OF limitations and P7-A1a `TECHNICAL_NO_GO`. **STOP after P6-C; P6-D/P7 NOT AUTHORIZED.**
- **Supports / does not support:** supports a bounded descriptive statement that under architecture-matched fully random downstream initialization on the same F1/F2 discovery pipelines, the pretrained-specific J and absolute performance patterns above were observed with seed/participant inconsistency and all seeds reported; does not support confirmatory/FWER/causal/external/population-generalization claims, tokenizer-only/partially-pretrained attribution, four-architecture random-control claims (F3/F4 blocked), M1/M2 pretraining-specific claims, or authorization of P6-D/P7.

## Active primary evidence — P6-B1 full scientific matrix (same-cohort discovery; 2026-12-20)

### E25 — P6-B1 full amended frozen multi-representation supervision-allocation matrix and independent replay
- **Label:** `ACTIVE_PRIMARY_EVIDENCE` (same-cohort 12-participant/15-training-scan NeuroBOLT discovery-cohort multi-representation results; not independent confirmation, replication, causal evidence, external validation or pretraining-specific attribution; full scientific matrix complete and independently replayed PASS; STOP after P6-B1; P6-C/P6-D/P7 `PROPOSED_NOT_AUTHORIZED`).
- **Original research question:** At fixed paired EEG–fMRI supervision budget, how does distributing supervision across more participants (`N=3/6/9`) versus more contiguous observations per participant relate to predictive utility across six qualified 19-channel representation-family pipelines plus separate historical 26-channel bridge and readout/pooling controls?
- **Experiment/implementation:** fresh full pre-access freeze before full access; complete target-free caches for all 15 authorized training-role scans across 15 variants (60 files/316,064,280 B) independently verified before fitting (`FULL_CACHE_VERIFICATION_PASS`, 1830 checks/0 failures; deterministic repeats 0; historical 26ch parity C1 max 1.91e-6, C2 cov 0, F1 0, F2 2.38e-6, zero failing elements). Representative larger-budget/N6/N9 pilot PASS (`FULL_PILOT_VERIFICATION_PASS`, 108/108 exact selected alphas, 192 outer configurations, 324 inner fold partitions, 0 failures). Exact amended frozen matrix executed with SVD reuse over unchanged 432 allocations/100 inner partitions and 84 task-universe shards: **20,736 outer fit configurations / 34,992 inner fit partitions / 475,632 Ridge solves-or-equivalent** (six 19ch primary ordered/native families Arms A/H/C; five global/native supporting variants Arm A/C; PCA64/128 on six primary families; separate historical 26ch bridge C1/C2/F1/F2 Arm A/C). Pre-score validation verified all 20,736 record/partition/held-scan/fit-scan/allocation/prediction/artifact identities/hashes before target loading and outer-held scoring; production scoring computed all 432 condition groups, 207 contrasts, 13 metrics, evaluator-only common-reference denominators, decomposition closure, ROI summaries, alpha/df diagnostics, sign-flip/Holm diagnostics and provisional amended A1 classifications.
- **Verification status:** independent complete-matrix replay PASS **`INDEPENDENT_REPLAY_PASS`**, 19 check categories/0 failures, exact `0` production-vs-independent-replay maxima for scaler, coefficients, intercepts, selection curves, predictors, PCA components/explained variance, metric arrays, ROI metrics and condition/contrast aggregation; Arm C fixed-df target relative error max `6.17e-16`; 14,256 non-Arm-C selected alphas exact; common-reference denominators independently rebuilt and hash-matched; final closeout receipt `P6B1_FULL_EXECUTION_RECEIPT.json` PASS 166 checks/0 failures; fresh contract tests 13/13 and synthetic suite 190/0 PASS. Versioned repairs preserved original freeze-bound files: failed scoring attempt 1 (58 s / 0.016111 core-h counted; no outputs) caused by misplaced artifact byte-coverage completeness check fixed in `p6b1_full_score_v2.py` (regression 11/0); replay preflight hash-key lookup fixed in `p6b1_full_replay_v2.py` before submission with no job/resource consumed; `P6B1_FULL_REPAIR_RECEIPT.json` records protocol unchanged.
- **Scientific/methodological outcome:** all 10 primary Arm A contrasts are retained. Amended A1 exploratory labels: C2/F1/F2/M1/M2 all `DISCOVERY_COHORT_SUPPORTED_EXPLORATORY` (B1440 I -0.0391/-0.0475/-0.0419/-0.0419/-0.0605; B720 I -0.0245/-0.0321/-0.0291/-0.0166/-0.0309; B1440 negative participants 10/12, 12/12, 11/12, 10/12, 12/12; all four B1440 outer-fold means negative). Bounded descriptive statement permitted by the frozen progression rule: representation-family-dependent allocation interactions under bundled frozen pipelines within the 12-participant NeuroBOLT discovery cohort only. Explicit negative/sensitivity findings: M1 Arm C fixed effective df does not meet criteria (B1440 I -0.00562, 7/12 negative, fold mean +0.0119) so M1 is readout/complexity-sensitive; M1/M2 Arm A show substantial upper-alpha-boundary saturation (1,296-fit boundary hits 574/104/162 and 239/72/612; Arm H 1e3 hits 277/432 and 308/432); global/native Arm A pooling attenuates interactions toward zero while Arm C global is strongly negative; M2 absolute NMSE exceeds 1.0 in every primary Arm A condition (1.0025-1.0121) and its negative I reflects near-zero/slightly negative G_M2 versus positive C1 G; Arm H nearly identical to Arm A and PCA64/128 preserve primary directions/magnitudes; historical 26ch bridge Arm A preserves negative F1/F2 and C2 directions but is reported separately; sign-flip/Holm diagnostics are assumption-conditional exploratory only and not gates. No post-hoc rescue, threshold change, exclusion or selective reporting; no confirmatory/FWER/causal/pretraining-specific/external claim; no M1/M2 pretraining-specific random-control claim; F3/F4 blocked so no four-architecture random-control claim.
- **Resource/outcome:** cumulative including prior smoke/failed/verification/closeout: CPU `16.183989`/24 allocated core-hours, A6000 GPU `0.285485`/6 GPU-hours (max one concurrent, each GPU job ≤30 min), private full storage `20,014,859,469` B plus preserved smoke `125,149,372` B (total ≈20.14 GB ≤40,000,000,000 B cap); zero downloads/new checkpoints/neural training/shared-env edits/ACM MM changes. Public-safe config/freeze/reports/receipts/results/decision and proposed P6-C scope (not executed, not authorized) under `pilot/transfer/p6/p6b1/`; `P6B1_FULL_EXECUTION_RECEIPT.json` decision `P6B1_FULL_COMPLETE_INDEPENDENTLY_VERIFIED`. Preserve development CLOSED, former locked-test EXPOSED/unavailable, ACM MM isolation, F3/F4 blockers, P7-A1a `TECHNICAL_NO_GO`, all historical artifacts and stop boundary: **STOP after full P6-B1; P6-C/P6-D/P7 NOT AUTHORIZED.**
- **Supports / does not support:** supports the bounded same-cohort discovery-cohort statement above and a separate researcher decision on proposed P6-C F1/F2 architecture-matched random controls after technical qualification/authorization; does not support confirmatory/FWER/causal/external/population-generalization claims, pretraining attribution outside separately authorized F1/F2 P6-C controls, M1/M2 pretraining claims, four-architecture random-control claims, or claims that M1/M2 effects are boundary-free/readout-independent; does not authorize P6-C/P6-D/P7.

## Closed technical qualification (P6-B1 Tasks 0–2 production implementation and smoke gate)

### E24 — P6-B1 production implementation and predeclared real-data smoke qualification
- **Label:** `CLOSED_TECHNICAL_QUALIFICATION` (Tasks 0–2 production implementation synthetic/independent verification + bounded predeclared real-data extraction/readout smoke gate only; decision `SMOKE_GATE_PASS`; full scientific P6-B1 execution/P6-C/P6-D/P7 `NOT_AUTHORIZED`; no full 20,736-fit matrix, target decoding beyond authorized smoke QA/readout, neural training, downloads or shared-env edits).
- **Original research question:** Can the amended P6-B1 production extractor, cache validator, nested-CV fitter, scoring pipeline and independent replay verifier be implemented and held to the frozen contracts, and can the mandatory predeclared real-data smoke gate pass within cumulative resource ceilings before any scale-up?
- **Experiment/implementation:** implemented public-safe stack/config/tests/verifier/pre-access freeze/readout smoke/gate receipts under `pilot/transfer/p6/p6b1/`; reused P6-A1 adapters/preprocessing and verified historical implementations; predeclared allocation `u1-d00-B360-N3` and training-role smoke scan/target scope privately + public pre-access freeze before real access; extraction target-free across six 19ch families primary+supporting variants and 26ch bridge C1/C2/F1/F2 on three training-role scan aliases; readout smoke on 15 feature sets ×13 α / Arm H / Arm C / PCA64+128 on frozen six primary families / common-reference isolation across 11 outer-fit training-role target scans; full matrix not executed.
- **Verification status:** pre-real-data production tests 13/13 PASS; implementation independent verifier PASS **56 checks / 0 failures** (`P6B1_IMPLEMENTATION_VERIFICATION_RECEIPT.json`, `IMPLEMENTATION_READY_FOR_REAL_DATA_SMOKE`); real-data smoke gate fresh independent verifier PASS **662 checks / 0 failures** (`P6B1_SMOKE_GATE_RECEIPT.json`, decision **`SMOKE_GATE_PASS`**) covering role/predeclaration/target-free checks, extraction cache integrity/hashes, independent historical 26ch parity (max abs C1 `9.54e-07`, C2 cov `0.0`, F1 `0.0`, F2 `2.38e-06`), repeats (`0.0`), model source/checkpoint/loaded-state identities, independent target decode QA on 11 scans, independent sklearn selection/PCA/Arm C/outer parity on actual data (15/15 ArmA/H matches, 6/6 each PCA rank, curve max diff `0.0`, Arm C outer α/df parity, outer parity 15/15), common-reference isolation/inverse scaling, role guard fail-closed mutations, matrix accounting and public safety.
- **Resource/outcome:** recorded smoke events ≈0.2207 CPU-core-h / ≈0.0966 A6000 GPU-h (+conservative estimate for uncounted pre-smoke/interactive/failed scripted attempts still <0.40 CPU-core-h), private storage ≈125 MB apparent; conservative full-run projection ≈10.01 CPU-core-h (cap24), ≈1.36 GPU-h (cap6), ≈25.26 GB (cap40 GB) within ceilings but not authorization. All failed/superseded attempts preserved privately and counted; no scientific outcome claim from smoke.
- **Supports / does not support:** supports a separate researcher decision on full P6-B1 execution authorization and the frozen full-run scope counts 20,736/34,992/475,632; does not authorize full run, P6-C/P6-D/P7, or confirmatory/FWER/causal/external/pretraining-overclaim results. Preserve P6-B0/P6-B0-R/P6-B0-A artifacts, unchanged allocation manifest, development CLOSED, former locked-test EXPOSED/unavailable, ACM MM isolation, F3/F4 blockers, P7-A1a `TECHNICAL_NO_GO`/deferrals.

## Closed technical qualification (P6-B0-A approved versioned protocol amendment)

### E22 — P6-B0-A approved versioned protocol amendment A1–A4 and final readiness verification
- **Label:** `CLOSED_TECHNICAL_QUALIFICATION` (approved versioned protocol amendment + planning/source/metadata-reuse/synthetic verification only; decision `READY_FOR_P6_B1_AUTHORIZATION` is amendment readiness only, not execution authorization; P6-B1/C/D/P7 `PROPOSED_NOT_AUTHORIZED`; zero real feature extraction, target decode, scientific fitting/scoring, GPU, payload or checkpoints).
- **Original research question:** Can the researcher-approved A1–A4 amendments to statistical inference, P6-D calibration scope, bridge-inclusive resource traceability/execution smoke gate and claim boundaries be applied reproducibly as a versioned protocol amendment while preserving P6-B0/P6-B0-R artifacts, unchanged allocation manifest/primary methodology and all role/exposure blockers?
- **Experiment/implementation:** created versioned `P6B0A_FROZEN_CONFIG.json` (`p6b0a-frozen-config-v1`, SHA-256 `94118b5733d1aa03c431898f80f2f19630c9e77dbc62718316bf26e98a95cb75`), amended SAP, research plan, mechanistic plan, reconciled resource ledger JSON/MD (SHA-256 `582805335c0c55e5f56f682aa9569a84604bff7bb3a3384795420cf0b04484f0`), P6-B1 execution proposal, amendment record, public-safe reference utility, tests and independent verifier under `pilot/transfer/p6/p6b0-amendment/`; reused unchanged P6-B0 allocation manifest (432 allocations/100 inner partitions, SHA-256 `692ff8d12b58274d1e4c2ac905ab1c0bd8f951e79edae36676e0f6f7ae44215b`); no P6-B0/P6-B0-R artifact modified.
- **Verification status:** production synthetic tests 22/22 PASS; independent verifier PASS **298 checks / 0 failures** (`P6B0A_VERIFICATION_RECEIPT.json`) covering exact decision-rule boundary cases via independent oracle and production classifier, no-p/FWER-gate config, P6-B0/P6-B0-R byte preservation and unchanged config sections/manifest reuse, calibration-token removal and P6-D resource recalculation, bridge-inclusive matrix/storage reconciliation, frozen smoke-gate exact tolerances, role/claim guards, cross-document consistency, public safety and fresh test execution. Bounded synthetic runs CPU <0.25 of 4.0 core-h, private review root~33.5 KB (<0.1 MB of 500 MB cap), GPU0/payload0/checkpoints0; failed attempts preserved privately.
- **Scientific/methodological outcome:** applied binding A1–A4: (A1) removed formal significance/FWER gates and defined `DISCOVERY_COHORT_SUPPORTED_EXPLORATORY` per representation via `I_r(1440)≤−0.01` inclusive, `I_r(720)<0` strict, ≥9/12 strictly negative B1440 participant interactions, all4 B1440 outer-fold means strictly negative, no technical invalidation; retained all10 contrasts/controls and labeled assumption-conditional sign-flip/Holm diagnostics as non-gating only; no confirmatory/FWER/post-hoc rescue; (A2) removed infeasible 64-frame calibration intervention entirely with no52 substitute, retained transductive_full501 + qualified UBM sensitivity, P6-D recalculated to1,152+192=1,344 fits/refined raw `1,371,128,832 B`/removed `1,105,446,912 B`; (A3) bound bridge-inclusive **20,736/34,992/475,632**, refined bridge-inclusive raw **`20,109,934,944 B`** vs stated `20,054,369,376 B` net **+55,565,568 B** = bridge fit correction `+308,219,904 B` − base refinement `−252,654,336 B` (plus `6,912 B` rounded-average anchor note), P6-C label discrepancy `37,847,040 B`/refined raw `3,840,895,680 B`, headroom `19,890,065,056 B` under proposed40GB cap, froze mandatory extraction/readout smoke gate and exact tolerances not executed, proposed caps `PROPOSED_NOT_AUTHORIZED`; (A4) bundled representation-family pipeline claims, F1 CBraMod/F2 LaBraM-only architecture-matched P6-C pretraining-specific claims subject to technical qualification, no M1/M2 pretraining-specific claim, preserved UBM/Brain-OF/preprocessing/licensing/overlap/external limits/F3/F4 blockers/P7-A1a NO_GO.
- **Supports / does not support:** supports a separate researcher decision on P6-B1 authorization after fresh readiness receipts/approved caps/production implementation/mandatory smoke-gate PASS; does not authorize P6-B1/C/D/P7 execution or support confirmatory/FWER/causal/independent/pretraining-overclaim results. Preserve P6-B0/P6-B0-R bytes, unchanged allocation manifest, primary methodology and all governance/role/exposure blockers.

## Closed technical qualification (P6-B0-R targeted audit)

### E21 — P6-B0-R statistical, calibration-support, implementation/resource and claim audit
- **Label:** `CLOSED_TECHNICAL_QUALIFICATION` (targeted read-only/source/synthetic audit only; decision `AMENDMENT_REQUIRED`; P6-B1/C/D/P7 `PROPOSED_NOT_AUTHORIZED`; zero real feature extraction, target decode, scientific fitting/scoring, GPU, payload or checkpoints).
- **Original research question:** Are the frozen P6-B0 statistical inference, P6-D calibration-support arithmetic, implementation/resource projections and scientific claim boundaries sufficiently valid and transparent to support a future P6-B1 authorization request?
- **Experiment/implementation:** reviewed peer-reviewed CV/dependence/sign-flip/Holm literature; audited P6-B0 config/SAP/mechanistic/resource/utilities and historical P5 readout/support implementations; ran deterministic synthetic correlated-null simulations, calibration index-overlap fixtures, SVD-reuse/sklearn/PCA/fixed-df profiling and bridge-inclusive storage arithmetic under `pilot/transfer/p6/p6b0-review/`; no substantive amendments applied; P6-B0 preserved byte-identically.
- **Verification status:** production tests 12/12 PASS; independent verifier PASS **102 checks / 0 failures** (`P6B0R_VERIFICATION_RECEIPT.json`), including P6-B0 byte preservation, independent sign-flip/calibration/count/storage/readout/PCA/common-reference arithmetic, report/amendment/public-safety checks and fresh test execution. Bounded audit run wall32.05s/CPU31.78s; private root~16.5KB; conservative CPU<0.25/4.0 core-h.
- **Scientific/methodological outcome:** **`AMENDMENT_REQUIRED`** before P6-B1 authorization: (1) exact 2^12 sign-flip+Holm FWER0.05 primary rule not justified under shared outer-model/overlapping-universe dependence (simulated rho0.8 single0.173/Holm0.482; rho0.95 0.199/0.601); proposed A1 assumption-conditional exploratory effect-size/consistency criteria; (2) P6-D `calib64_disjoint` infeasible (13/64 raw-window overlap; all frames full-record/UBM dependent; max raw-window-disjoint52); proposed A2 removal/optional labeled52 non-independent diagnostic, primary P6-B1 unchanged; (3) bridge-inclusive matrix20,736/34,992/475,632 verified, config base-only projection/bridge fit artifact underestimate308,219,904 B corrected prospectively via proposed A3 plus mandatory predeclared smoke gate; (4) proposed A4 claim-boundary clarifications (bundled representation-family vs architecture/pretraining/regularization/preprocessing; F1/F2-only random controls; UBM/Brain-OF limitations; P7-A1a NO_GO preserved).
- **Supports / does not support:** supports a researcher amendment decision before any P6-B1 authorization; does not authorize P6-B1/C/D/P7 execution or support confirmatory/FWER/causal/independent claims. P6-B0 preserved; P4-S0 NO-GO, NATVIEW infeasibility, ds006040 restrictions, NeuroBOLT development CLOSED/former locked-test EXPOSED, ACM MM isolation, EEGPT/REVE blockers preserved.

## Closed technical qualification (P6-B0 protocol freeze and execution readiness)

### E20 — P6-B0 scientific protocol freeze, allocation manifest and readiness verification
- **Label:** `CLOSED_TECHNICAL_QUALIFICATION` (planning/source/metadata-allocation/synthetic readiness only; decision `READY_FOR_P6_B1` is not authorization; P6-B1/P6-C/P6-D `PROPOSED_NOT_AUTHORIZED`; zero real feature extraction, inference, target decode, scientific fitting/scoring, GPU, payload or checkpoints).
- **Original research question:** Can the fixed-total paired EEG–fMRI supervision-allocation scientific design be frozen reproducibly and synthetically verified on the existing 12-participant/15-training-scan NeuroBOLT discovery cohort across all six P6-A1-qualified representation families before any scientific execution?
- **Experiment/implementation:** frozen `P6B0_FROZEN_CONFIG.json`, `P6B0_ALLOCATION_MANIFEST.json` (432 anonymized allocations, 100 inner partition sets), representation contracts, research plan, SAP, mechanistic plan, recalculated resource plan, prospective resource-report erratum, P6-B1/C/D proposal, protocol/reference utilities (`p6b0_protocol.py`, `p6b0_reference.py`), synthetic test suite (`test_p6b0.py`) and independent verifier (`p6b0_independent_verify.py`) under `pilot/transfer/p6/p6b0/`. P6-A1 families C1,C2,F1,F2,M1,M2; EEGPT/REVE blocked; 19ch primary + separate 26ch bridge; B1440/B720 primary + B360 supporting; N3/N9 primary + N6 supporting; extended13/historical11 α grids; Arm C rho0.01; PCA ranks64/128; common-reference participant/ROI macro NMSE; P5 G/I sign convention; Holm10 exact2^12 sign-flip primary family; F1/F2 five-seed random-control plan; full mechanistic/normalization/UBM RobustScaler plan.
- **Verification status:** production synthetic suite 29/29 PASS; deterministic manifest check PASS; independent verifier PASS **130 checks / 0 failures** (`P6B0_VERIFICATION_RECEIPT.json`) covering independently reconstructed allocations/balance/nesting/inner partitions, P6-A1/P5/P3/P4B/P7-A1a contract preservation, synthetic positive/negative/null/failure cases, exact sign-flip/Holm/aggregation, Ridge/df/PCA semantics, resource arithmetic and public safety.
- **Scientific outcome:** decision **`READY_FOR_P6_B1`** (planning readiness only); recommended P6-B1 execution caps CPU24/GPU6/storage40GB, P6-C CPU12/GPU4/storage10GB, P6-D CPU12/GPU1/storage10GB and exact matrix/storage/runtime recalculations; earlier incomplete resource projections superseded prospectively via erratum. No scientific result or BOLD utility claim; discovery cohort only, not independent confirmation or causal evidence.
- **Supports / does not support:** supports a separately authorized P6-B1 execution request and transparent readiness/resource accounting; does not authorize execution or support external-cohort/causal/universal claims. P7-A1a TECHNICAL_NO_GO accepted; P7-A1a-R/P7-A1b deferred without permanent ds003768 retirement; P4-S0 NO-GO, NATVIEW infeasibility, ds006040 restrictions, NeuroBOLT development CLOSED/former locked-test EXPOSED, ACM MM isolation and F3/F4 blockers preserved.

## Closed technical qualification (P7-A1a bounded three-participant ds003768 pilot)

### E19 — P7-A1a bounded ds003768 EEG-fMRI technical pilot (TECHNICAL_NO_GO)
- **Label:** `CLOSED_TECHNICAL_QUALIFICATION` (bounded technical pilot only;
  final decision `TECHNICAL_NO_GO`; no scientific fitting/scoring, EEG
  foundation-model extraction, real DiMo target time series, EEG–BOLD
  association, evaluation-outcome access or cohort acquisition; P7-A1b/
  P7-B/P6-B etc. `PROPOSED_NOT_AUTHORIZED`).
- **Original research question:** Under Option B reduced-budget independent
  resting-state replication on ds003768, can a bounded three-participant
  technical pilot qualify EEG artifact correction, EEG–fMRI synchronization,
  fMRI preprocessing feasibility and realized contiguous support for B720 N3=240
  (plus B360/N6/N9 sensitivity; B1440/N3 infeasible)?
- **Experiment/implementation:** frozen pre-payload protocol/config/source
  audit; exact 31-object / 836,738,141 B allowlist acquisition (technical-pilot
  exposed participants; no IDs in public artifacts); MNE-Python 1.13.2 official
  gradient AAS, 5000→200 Hz resampling, QRS detection, EOG SSP, bad-channel/
  bad-interval QC; documented post-payload V1 implementation repairs and V2
  BCG diagnostic replacement; synchronization/support arithmetic; actual
  BOLD/T1w/fieldmap geometry and synthetic spatial/DiFuMo-64 fixtures; resource
  ledger; independent verifier. Deliverables under `pilot/transfer/p7/p7a1a/`
  including `P7A1A_SOURCE_MANIFEST.json`, `P7A1A_SCIENTIFIC_DECISION.md`,
  `P7A1A_VERIFICATION_RECEIPT.json`, `P7A1A_INDEPENDENT_VERIFICATION_REPORT.md`,
  `p7a1a_independent_verify.py`.
- **Verification status:** independent verifier PASS over frozen hashes,
  acquisition allowlist/checksum recomputation, role/public-safety boundaries,
  synthetic thresholds, units/resampling, synchronization and support
  arithmetic recomputation, channel QC recomputation, fMRI geometry, resource
  caps and decision-rule consistency; receipt public-safe. Independent
  verification PASS does **not** mean technical GO.
- **Scientific outcome:** final **`TECHNICAL_NO_GO`** due hard immutable
  failures: cardiac/BCG evoked-template RMS ratio 0.5086/0.5801/0.6478 all
  >0.30; one required-19 channel flatline in pilot_B (no interpolation);
  contiguous valid support longest 115/0/238 frames (<240 all runs) and total
  valid 228/0/256; frozen v1 synthetic BCG neural retention failure preserved
  and V2 real cardiac failure observed. Acquisition, synchronization (286
  R128 = 286 volumes, TR 2.1 s, max mapping residual 2.4 ms) and gradient AAS
  (1.28e-4/1.41e-4/6.72e-4) passed; full real fMRI preprocessing not executed
  within caps (PARTIAL; geometry/fieldmap/synthetic semantics complete);
  resources ≤caps (conservative CPU 1.20/24 core-h; GPU 0; checkpoints 0).
  No threshold, budget or exclusion rule was relaxed; no concatenation.
- **Supports / does not support:** supports transparent technical NO-GO,
  measured blockers and resource/futility bounds for ds003768 under the frozen
  protocol; does not support scientific BOLD prediction utility or external-
  cohort replication and does not establish cohort eligibility.
- **Current relevance/dependency:** P7-A1a closed technical evidence; P7-A1b
  remediation proposal NOT AUTHORIZED; preserve P4-S0 NO-GO, NATVIEW
  infeasibility, ds006040 restrictions, NeuroBOLT development CLOSED/former
  locked-test EXPOSED, ACM MM isolation, EEGPT/REVE blockers and all P1–P7-A0
  artifacts.

## Closed technical qualification (P7-A0 metadata-only external qualification)

### E18 — P7-A0 metadata-only external EEG–fMRI dataset qualification and replication feasibility
- **Label:** `CLOSED_TECHNICAL_QUALIFICATION` (metadata/source/arithmetic
  planning only; no payload acquisition, no checkpoint download, no GPU/Slurm
  job, no feature extraction/model execution/Ridge fitting/scoring, no BOLD
  target decode; P7-A1/P7-B/P6-B etc. `PROPOSED_NOT_AUTHORIZED`).
- **Original research question:** Is there an independent acquisition cohort
  that can support the fixed-budget representation-dependent supervision-
  allocation replication (19-channel common montage, 16-s pre-trigger support,
  participant-grouped validation, N3 vs N9 with B360/B720/B1440 and N6
  sensitivity) without reopening exposed/closed partitions?
- **Experiment/implementation:** pinned OpenNeuro/Mendeley/Zenodo/Figshare
  metadata, small text/JSON/TSV/header sidecars and primary publications only;
  deliverables under `pilot/transfer/p7/p7a0/` including
  `P7A0_SOURCE_MANIFEST.json`, `P7A0_DATASET_QUALIFICATION_MATRIX.json`,
  `P7A0_SCIENTIFIC_DECISION.md`, `p7a0_verify.py` and verification receipt.
- **Verification status:** independent static verifier PASS (see
  `P7A0_VERIFICATION_RECEIPT.json` / `P7A0_VERIFICATION_REPORT.md`); public
  safety scan clean; no private payload/path/participant identifiers.
- **Scientific outcome:** exact historical B1440/N3 independent resting-state
  external replication is `INFEASIBLE_UNDER_PROPOSED_PROTOCOL` across all
  audited candidates (max ds003768 286 rest frames vs 480; other cohorts fail
  frame/sample/exposure/frozen gates). `ds003768` is
  `METADATA_QUALIFIED_FOR_PAYLOAD_GATE` for a predeclared reduced-budget
  B720/B360 + N6/N9 sensitivity payload gate only; `ds007216` is
  `CONDITIONAL_METADATA_QUALIFICATION` (fragmented/quasi-rest ES extension);
  Gallego-Rudolf `INSUFFICIENT_METADATA`; NIMH/7T/NATVIEW/ds002739/ds002725/
  ds002158 `INFEASIBLE_UNDER_PROPOSED_PROTOCOL`; ds006040
  `RESTRICTED_BY_EXPOSURE_OR_AUTHORIZATION`. No new scientific BOLD utility
  claim is made and no exact-replication substitute is silently declared.
- **Supports / does not support:** supports transparency of external-cohort
  feasibility, arithmetic verification of B360/B720/B1440 N3/N6/N9, and a
  bounded P7-A1 payload/timing gate proposal if separately authorized; does not
  support claiming exact B1440/N3 external replication or making new
  BOLD-prediction/model-generalization claims.
- **Current relevance/dependency:** P7-A0 closed metadata-only evidence;
  P4-S0 NO-GO, NATVIEW frozen eligibility, ds006040 exposure restrictions,
  NeuroBOLT development CLOSED/former locked-test EXPOSED, ACM MM isolation,
  F3/F4 blocked statuses and all P1–P6 artifacts/receipts preserved; no stage
  after P7-A0 authorized.

## Closed technical qualification (P6-A0 source/metadata/planning)

### E17 — P6-A0 foundation-model source qualification and research expansion planning
- **Label:** `CLOSED_TECHNICAL_QUALIFICATION` (source/metadata/planning only;
  no new model runtime qualification, no new scientific result; P6-A1
  `PROPOSED_NOT_AUTHORIZED`).
- **Original research question:** Which conventional and EEG/multimodal
  brain-foundation representation candidates can be source-qualified for a
  future bounded 19-channel multi-representation supervision-allocation study,
  what literature/overlap/readout/mechanistic/resource evidence and gates are
  needed, and what exact next-stage scope should be proposed?
- **Experiment/implementation:** read-only source/literature/Hub/GitHub/ACCRE
  metadata and lightweight local verification; no feature extraction,
  inference, training, Ridge fitting/scoring, dataset payload acquisition,
  checkpoint download, GPU/Slurm job, development/exposed-test access,
  shared-environment change or ACM MM change; deliverables under
  `pilot/transfer/p6/` (12 `P6A0_*.md` reports, source manifest, model
  qualification matrix, static verifier, verification receipt).
- **Source/commit references:** starting commit
  `c225517189b3901b3d6e78391f6ccfcc714c32ad`; deliverables in
  `P6A0_EXTERNAL_FEEDBACK_AUDIT.md`, `P6A0_LITERATURE_REVIEW.md`,
  `P6A0_MODEL_SOURCE_MATRIX.md`, `P6A0_PRETRAINING_OVERLAP_AUDIT.md`,
  `P6A0_HARMONIZATION_SPEC.md`, `P6A0_CONVENTIONAL_BASELINE_SPEC.md`,
  `P6A0_RANDOM_CONTROL_SPEC.md`, `P6A0_READOUT_PROTOCOL_PROPOSAL.md`,
  `P6A0_MECHANISTIC_ANALYSIS_PLAN.md`, `P6A0_RESOURCE_PLAN.md`,
  `P6A0_NEXT_STAGE_PROPOSAL.md`, `P6A0_VERIFICATION_REPORT.md`,
  `P6A0_SOURCE_MANIFEST.json`, `P6A0_MODEL_QUALIFICATION_MATRIX.json`,
  `p6a0_verify.py`, `P6A0_VERIFICATION_RECEIPT.json`.
- **Verification status:** static/public-safe consistency verifier PASS
  (`checks=609, failures=0`); fresh external-feedback/P5-B1/P4-B0 arithmetic,
  decomposition identity, model/cache/resource arithmetic, overlap label and
  scope/privacy checks PASS; historical P5/P4/P3/P2/P1 files preserved
  unchanged. Verifier is documentation consistency checker, not runtime/source
  truth oracle; source status metadata time-sensitive as of 2026-12-19.
- **Scientific/planning outcome:** all ten external observations reconciled
  (including P5-B1 primary interaction/5-of-5 negative/exact sign-flip/no
  primary aggregate reversal/BP r-vs-NMSE/per-universe/BP_N3 boundary/
  fixed-complexity magnitude/P4-B0 attenuation verified; historical tie-break
  wording correction with 0 exact ties in accepted curves and no numerical
  consequence). Essential minimum package: band power, band power +
  log-covariance (log-Euclidean LedoitWolf, not Riemannian tangent), CBraMod,
  LaBraM Base; conditional expanded: REVE Base, EEGPT, Brain-OF Base, UBM
  Base pending P6-A1 gates. No `CONFIRMED_OVERLAP`; UBM
  `UNKNOWN_INSUFFICIENT_DISCLOSURE` for three target cohorts; others
  `NO_DOCUMENTED_OVERLAP` (not proof of absence). Proposed P6-A1 scope/caps
  recorded but not authorized.
- **Supports / does not support:** supports source-level/published-metadata
  planning and exact reconciliation of historical observations; does not
  establish runtime qualification of new models, new empirical results,
  universal novelty/sealing laws, external replication or causal mechanism.
- **Current relevance/dependency:** closed P6-A0 planning evidence; P6-A1 is
  proposed only and requires separate explicit authorization. P4-S0 NO-GO,
  P5-B1 exposed locked-test status/closed development partition and ACM MM
  isolation preserved.

## Closed technical qualification (P6-A1 official foundation model implementation/runtime)

### E23 — P6-A1 official foundation model implementation, temporal harmonization and runtime qualification
- **Label:** `CLOSED_TECHNICAL_QUALIFICATION` (bounded technical source/
  implementation/runtime qualification only; independent verification PASS
  797 checks / 0 failures; no scientific BOLD-prediction result; P6-A1b/P6-B0/
  P6-B1/P6-C/P6-D/P7 `PROPOSED_NOT_AUTHORIZED`).
- **Original research question:** Can the approved conventional baselines and
  source-supported EEG foundation-model candidates be implemented with
  official-source/checkpoint fidelity, exact 19-channel temporal support and
  harmonized preprocessing/pooling, and independently qualified runtime
  behavior on the authorized three training-role scans before any scientific
  fitting/scoring?
- **Experiment/implementation:** frozen config v4 SHA-256
  `983b5ca0fce678d03a3434d10bcb127eeb890d224efc2e6841be35e5a1cc403b`
  and protocol v4 SHA-256
  `cb92ebf6aa3573ea35dbcbf01f14b9f7c05187f795313ce79dd4ab57da460bcd`
  (technical amendment history v1–v4 documented prospectively; no v5);
  public-safe deliverables under `pilot/transfer/p6/p6a1/P6A1_*`,
  adapter/support/pooling/conventional modules, synthetic/contract
  `test_p6a1.py`, independent `p6a1_independent_verify.py` and receipts.
  Runtime qualification jobs `15454031` (C1/C2 CPU), `15454032` (F1/F2
  A6000), `15454033` (M1 UBM A6000), `15454122` (M2 Brain-OF A6000) and
  targeted independent A6000 precision job `15454683`; all failed/superseded/
  debug attempts preserved and counted. Only three frozen private-allowlist
  training-role scans (EEG inputs/timing metadata) read; BOLD targets never
  opened/decoded; no scientific Ridge fitting/scoring, neural training,
  full-cohort extraction, five-seed random-control execution, development/
  exposed-test access, external neural payload acquisition, ACM MM
  modification, shared-environment edit or automatic stage progression.
- **Source/commit references:** base commit
  `aa0d960e126005bbb8da8d03b8b1a413f91666d2`; official pinned sources:
  CBraMod `b9e96100…e32a` (checkpoint 19,775,842 B), LaBraM
  `c431221e…0548` (checkpoint 96,612,769 B), UBM `8bb91c7d…bad0ed`
  (checkpoint 521,567,528 B + config 56,728 B), Brain-OF `4b6f4e11…624c`
  (checkpoint 204,450,919 B), EEGPT `ea7282f6…1144c` (preflight only),
  REVE `06a7059a…be1c7` (preflight only). Full ledger
  `P6A1_SOURCE_CHECKPOINT_LEDGER.json`; frozen reports under
  `pilot/transfer/p6/p6a1/`.
- **Qualified feature contracts & verification status:** C1
  `C1_ORDERED4_19CH` 380-d primary/`C1_GLOBAL_MEAN_19CH` 95-d supporting
  (historical 26ch parity 520-d); C2 `C2_ORDERED4_19CH` 1140-d/global 285-d
  (log-Euclidean Ledoit-Wolf; historical 26ch parity 1924-d); F1 CBraMod
  `CBRA_MOD_ORDERED4_800` 800-d/global 200-d; F2 LaBraM
  `LABRAM_ORDERED4_800` 800-d/global 200-d; M1 UBM `UBM_ORDERED2_1536`
  1536-d/global 768-d (Track A official Processor; Track-B smoke only;
  overlap `UNKNOWN_INSUFFICIENT_DISCLOSURE`); M2 Brain-OF native
  `BRAINOF_NATIVE_256` 256-d only (no explicit temporal-bin output;
  dataset-count discrepancy unresolved). Independent verifier PASS 797/797:
  frozen/v1–v4 hashes, source revisions/checkpoint identities/loading coverage,
  historical support/alignment/context fixtures, C1/C2 independent references
  exact, independent temporal pooling references exact, UBM ordered/global
  half semantics, Brain-OF native semantics/router diagnostic state tests,
  historical CBraMod/LaBraM/conventional 26ch cache parity, direct
  official-vs-adapter parity, private receipt integrity, authorized-role
  boundaries, structured statuses, resource caps and public-safety scan.
  UBM official `neuraltrain 0.5.0` Ampere varlen attention bf16 q/k/v path
  verified by source and A6000 runtime capture/reconciliation (normal GPU
  b2-vs-b1 max abs `0.0090666`, forced fp32 SDPA `4.649e-6`; normal
  GPU-vs-CPU `0.010486` explained by normal-vs-fp32 `0.010334`; bf16
  reference epsilon `0.00390625`); Brain-OF router.counts buffers 16 mutable
  diagnostic buffers, parameters/`probs_correction_bias` bitwise unchanged,
  manual counts perturbation output delta `0.0`, intervening-repeat `0.0`;
  M2 `mne==1.13.2` repair documented with failed jobs `15454034`/`15454045`.
- **Blocked conditional models (not negative scientific results):** F3 EEGPT
  `CONDITIONAL_TECHNICAL_GATE_FAILED` — unresolved official Figshare
  checkpoint provenance/license; no checkpoint/env/runtime; troubleshooting not
  reopened. F4 REVE `CONDITIONAL_TECHNICAL_GATE_FAILED` —
  `BLOCKED_PENDING_LICENSE_ACCEPTANCE`; exact custom responsible-use license
  requirement and official source link recorded; no acceptance/download/env;
  optional P6-A1b addendum proposed only and NOT AUTHORIZED.
- **Scientific outcome:** none — technical qualification only; no BOLD target
  outcome, scientific model selection, pretraining-specific advantage, causal
  mechanism or external generalization evidence produced.
- **Resources:** new checkpoint/source transfer `730,585,865 B` (cap 2.0 GB);
  measured SLURM CPU `0.301389 core-h` + conservative interactive estimate
  `1.00 h` (cap 12); measured A6000 GPU `0.150833 h` (cap 6); max concurrent
  A6000 `1`; current private storage ~`5.03 GB` apparent / ~`8.8 GB` du block
  usage (cap 30 GB; historical peak storage not monitored/not claimed);
  conservative conditional CPU total `0.838056 h` (M1 `0.612222`, M2
  `0.225833`; caps 2.5 each/7.5 total); final verification/closeout
  `0.266667 h` ≤1.5; dependency download estimate `125,719,863 B` separate;
  zero new neural payload.
- **Preserved boundaries / next proposal:** locked-test EXPOSED; development
  closed; P4-S0 NO-GO; NATVIEW `INFEASIBLE_UNDER_FROZEN_ELIGIBILITY`; ACM MM
  isolation; P1–P5/P6-A0 historical files preserved byte-identical;
  `ds003768` `NO_DOCUMENTED_ACM_MM_EXPOSURE` preserved separately from
  `ds006040` restrictions. `P6A1_NEXT_STAGE_PROPOSAL.md` proposes optional
  P6-A1b REVE addendum, P7-A0 metadata-only ds003768 qualification and P6-B0
  scientific protocol freeze using independently qualified representations,
  pooling/readout/random/mechanistic controls and revised projections; all
  subsequent stages **NOT AUTHORIZED**. **STOP after P6-A1.**
- **Supports / does not support:** supports technical readiness of the
  accepted representations for separately authorized future protocol design;
  does not support scientific BOLD prediction utility, pretrained-specific
  advantage, causal mechanism or external validation.
- **Current relevance/dependency:** closed technical qualification evidence;
  do not rerun/launch without new explicit authorization and fresh receipts.

## Active primary evidence

### E1 — P1 paired-supervision allocation pilot
- **Label:** `ACTIVE_PRIMARY_EVIDENCE` (primary discovery pilot; same-cohort,
  not independent confirmation).
- **Original research question:** At fixed total paired-supervision budget,
  does allocating N=3 long vs N=9 short participant observations change
  band-power vs pretrained CBraMod EEG-to-fMRI prediction differently?
- **Experiment/implementation:** frozen 4 outer participant-grouped folds,
  3 draws, budgets B=720/1440, N=3/6/9, four Ridge families; 288 CPU
  configurations, learned selection/train-only scaling/common-reference NMSE;
  `pilot/transfer/p1/`.
- **Source/commit references:** `P1_FROZEN_PROTOCOL.md`, `P1_CONFIG.json`,
  `sampling.py`, `fitting.py`, `matrix_runner.py`, `replay.py`,
  `aggregate.py`, `P1_READINESS_RECEIPT.json`, `P1_REPLAY_REPORT.json`,
  `P1_RESULTS.json/.md`, `P1_SCIENTIFIC_DECISION.md`; commit `e01a058`.
- **Verification status:** verified; all 288 configurations complete,
  independent replay PASS, fresh readiness receipt, public/private boundaries
  preserved.
- **Scientific outcome:** primary B=1440 `I=-0.024388`, 10/12 negative,
  3/3 draws negative (pilot practical screen PASS); B=720 `I=-0.035036`,
  10/12 negative, one draw positive. Negative interaction means N=9 improves
  band-power Ridge more than frozen pooled pretrained CBraMod Ridge.
- **Supports / does not support:** supports bounded representation-dependent
  supervision-allocation signal; does not support significance, universality,
  causal mechanism, pretraining causality or external generalization.
- **Current relevance/dependency:** active primary discovery evidence for the
  current working title; source of the frozen interaction estimand; its caches
  and contracts are reused by P2/P3/P4-B0; no further same-cohort sweep
  authorized.

### E2 — P2 selection-controlled robustness
- **Label:** `ACTIVE_PRIMARY_EVIDENCE` (verification/robustness arm of P1–P3;
  mixed screen result preserved).
- **Original research question:** Is P1's interaction an artifact of
  leave-one-participant-out alpha selection or a particular allocation sample?
- **Experiment/implementation:** P2-A independent refit/audit of all 288 P1
  configs; P2-B matched 3-fold inner selection on frozen P1 allocations;
  P2-C 9 balanced full-support draws + fixed-alpha sensitivity; CPU only;
  `pilot/transfer/p2/`.
- **Source/commit references:** `P2_FROZEN_PROTOCOL.md`, `P2_CONFIG.json`,
  `p2_audit.py`, `p2_runner.py`, `p2_sampling.py`, `p2_fitting.py`,
  `P2_AUDIT.json`, `P2_READINESS_RECEIPT.json`, `P2_POSTVERIFY.json`,
  `P2_RESULTS.json/.md`, `P2_SCIENTIFIC_DECISION.md`; commit `5448f1d`.
- **Verification status:** P2-A PASS (288 refits, max prediction diff
  2.37e-7, metric diff 8.9e-16); P2-B PASS both budgets; P2-C PASS B=720,
  FAIL primary B=1440 consistency (8/12 vs 9/12); independent postverify.
- **Scientific outcome:** selection-robust but sampling-sensitive. B1440
  P2-C `I=-0.01749` (8/12); fixed-alpha controls do not reproduce a screened
  B1440 interaction; narrower claim is band power vs pretrained feature
  families.
- **Supports / does not support:** supports selection robustness but limits
  effect-size/consistency claims and motivates P3; does not establish a
  universal or sample-invariant effect.
- **Current relevance/dependency:** active primary evidence and limit on the
  headline claim; P3 uses its frozen design/audit artifacts.

### E3 — P3 allocation, sampling and readout-complexity decomposition
- **Label:** `ACTIVE_PRIMARY_EVIDENCE` (strongest current same-cohort
  decomposition).
- **Original research question:** Which of participant-allocation policy,
  temporal placement, or readout regularization/effective complexity explains
  the P1/P2 interaction?
- **Experiment/implementation:** frozen 32-cell decomposition
  (2 budgets × 2 placements × 2 allocation policies × 4 readout arms),
  960 unique fit units / 1,536 labeled configs; BIBD vs random triples,
  full-support quantiles, matched 3-fold selection, alpha/effective-DF
  controls; CPU on verified training caches; `pilot/transfer/p3/`.
- **Source/commit references:** `P3_FROZEN_PROTOCOL.md`, `P3_CONFIG.json`,
  `p3_sampling.py`, `p3_fitting.py`, `p3_runner.py`, `p3_audit.py`,
  `p3_aggregate.py`, `p3_verify.py`, `P3_READINESS_RECEIPT.json`,
  `P3_AUDIT.json`, `P3_POSTVERIFY.json`, `P3_RESULTS.json/.md`,
  `P3_SCIENTIFIC_DECISION.md`, `P3_REPAIR_LEDGER.md`; commit `64ac489`.
- **Verification status:** readiness PASS; independent postverify PASS
  960/960; repair R5 preserved/receipt refreshed; five reporting-only markdown
  corrections recorded in `pilot/transfer/p4/P4_P3_CLOSEOUT_AUDIT.md` without
  changing results.
- **Scientific outcome:** negative interaction in all 32 cells (`I` range
  `-0.07283..-0.02664`), 9–12/12 negative participants, all 128 cell-folds
  negative, 98.96% negative cell-draws; allocation policy effect ≤0.0038 at
  B1440; placement magnitude changes without sign reversal; effective-DF/
  fixed-complexity arms remain negative; absolute N=9 benefit positive for
  both representations at B1440.
- **Supports / does not support:** supports robustness of direction to
  sampling policy and readout complexity in the training-role Ridge setting;
  does not prove causality, universality, external generalization, or replace
  P1/P2 primary endpoint.
- **Current relevance/dependency:** active primary evidence; same-cohort
  discovery basis; no new P3-like sweep authorized; core P3/T1 contracts are
  reused by P4-B0.

### E4 — P4-B0 B360 discovery-cohort budget-transport bridge
- **Label:** `ACTIVE_PRIMARY_EVIDENCE` (primary-evidence bridge control as
  specified by the current scope; descriptive same-cohort only).
- **Original research question:** Does the discovery-cohort allocation contrast
  transport to a frozen shorter `B=360` budget before external data access?
- **Experiment/implementation:** amended frozen protocol; centered 120-frame
  support, N=3=120 / N=9=40 frames, P3 BIBD/quantiles/inner selection, arms A
  selected alpha and C-fixed rho=0.01, BP vs pretrained CBraMod; 192 unique
  units; existing training caches only; `pilot/transfer/p4/`.
- **Source/commit references:** `P4B_CONFIG.json`,
  `P4B_PROTOCOL_AMENDMENT_V1.md`, `P4B_SOURCE_AUDIT.md`,
  `P4B_STATISTICAL_AMENDMENT.md`, `p4b_bridge_*.py`, `test_p4b_bridge.py`,
  `P4B_BRIDGE_READINESS_RECEIPT.json`,
  `P4B_BRIDGE_EXECUTION_RECEIPT.json`, `P4B_BRIDGE_POSTVERIFY.json`,
  `P4B_BRIDGE_RESULTS.json/.md`; commit `ea47437`.
- **Verification status:** readiness PASS (8 tests/parity/profile), execution
  192 units 13.6 s/0.0146 CPU-h/41.1 MB archives, independent postverify PASS
  192/192; no external outcome access.
- **Scientific outcome:** arm A `I=-0.03875` (10/12 negative; screen pass);
  C-fixed `I=-0.00516` (8/12 negative; screen fail); mean ranking reversal
  only in selected-alpha; 36/192 upper-boundary alpha selections; C-fixed
  absolute effective df 14.4 at B1440 vs 3.6 at B360.
- **Supports / does not support:** descriptive budget-transport control on same
  discovery cohort; does **not** isolate causal supervision-budget effect,
  confirm external transport, or change external protocol after bridge result.
- **Current relevance/dependency:** active primary evidence with explicit
  fixed-complexity-failure limitation; bridge artifacts remain frozen; no new
  Ridge sweep authorized.

## Active upstream dependencies and supporting provenance

### E5 — Verified P0 correction-v2 baseline, role manifest and feature registry
- **Label:** `ACTIVE_UPSTREAM_DEPENDENCY`.
- **Original research question:** Establish faithful, leakage-safe P0
  pretrained/random/conventional EEG baselines and frozen data/role contracts
  for continuous EEG-to-BOLD ROI prediction.
- **Experiment/implementation:** P0 correction-v2 preparation/baselines,
  feature registry and guard; `pilot/p0/`; corrected baseline report
  `pilot/PRIMARY_COHORT_BASELINE_REPORT.md`.
- **Source/commit references:** `pilot/p0/config.json`,
  `feature_registry.py`, `metrics.py`, `guard.py`, `prepare.py`,
  `run_baselines.py`, `pilot/p0/results/primary-cohort-corrected-v2.json`,
  `verified-baseline-registry.json`, `pilot/P0_CODE_REVIEW.md`; historical
  F0.1/P0 repair commits documented in `pilot/audit/`.
- **Verification status:** F0/F0.1 corrected audit accepted; independent
  sklearn replay and fail-closed guards; P0 role manifest hash
  `dc542c4f…` and verified baseline registry are consumed by active
  P1–P4 scripts.
- **Scientific outcome:** corrected P0 train/development participant
  correlation baselines (pretrained CBraMod .2991, band power .2816, frozen
  LaBraM .2763, random CBraMod .2599) under permitted scans; v1 random-CBraMod
  invalidation preserved separately (E15).
- **Supports / does not support:** supports provenance/feasibility of frozen
  feature/target/role caches used by P1–P3; does not support external
  validation or independent replication.
- **Current relevance/dependency:** active upstream dependency; do not rerun
  P0/training; frozen role/feature contract must remain intact.

### E6 — F0/F0.1/F0.2 baseline-fidelity audit and LaBraM cache replay
- **Label:** `ACTIVE_SUPPORTING_EVIDENCE`.
- **Original research question:** Audit official-source fidelity, checkpoint/
  feature identity, caches and leakage controls before relying on baselines.
- **Experiment/implementation:** F0 script/audit inventory, model contracts,
  A6000 replay diagnostics, F0.2 exact LaBraM cache verification; `pilot/audit/`,
  `pilot/stage_d/f02_labram_replay.py`, `pilot/F0_2_LABRAM_CACHE_REPORT.md`.
- **Source/commit references:** `pilot/BASELINE_FIDELITY_AUDIT_REPORT.md`,
  `pilot/F0_2_LABRAM_CACHE_REPORT.md`, `pilot/audit/SCRIPT_AUDIT_INVENTORY.md`,
  `pilot/audit/model_contracts.json`, `pilot/audit/evidence/*`,
  `pilot/p0/results/verified-baseline-registry.json`.
- **Verification status:** F0/F0.1 audit suite passed (25 tests at closeout),
  F0.2 21-scan frozen LaBraM replay max feature error 0, independent P0 scorer
  diff ≤1.67e-16, sklearn random-ridge diff ≤3.55e-15; documented paper/code
  fidelity gaps remain partial/blocked (exact paper split, environment,
  checkpoint membership).
- **Scientific outcome:** supports cache/checkpoint identity of the verified
  P0/P1–P3 features; does not establish exact published-paper reproduction.
- **Current relevance/dependency:** active supporting provenance for P1–P3;
  historical audit scripts remain preserved, not to be rerun without separate
  authorization.

### E7 — Shared P0/P3/T1 feature, target and role contracts
- **Label:** `ACTIVE_UPSTREAM_DEPENDENCY`.
- **Original research question:** Define exact, reproducible EEG feature/target
  and participant-role contracts reused across D1/T1/P1–P4-B0.
- **Experiment/implementation:** verified `pilot/protocol.py`,
  `pilot/transfer/t1/{core,data,archive}.py`, and P1/P2/P3 common/config/
  sampling modules; verified private caches and P0 role manifest; exact
  200 Hz/0.5 Hz high-pass/centered 3200-sample upstream epoch, DiFuMo-64
  release-direct targets, common-reference NMSE/effective-DF definitions.
- **Source/commit references:** `pilot/transfer/t1/core.py`,
  `pilot/transfer/t1/data.py`, `pilot/transfer/t1/archive.py`,
  `pilot/transfer/p1/p1_common.py`, `pilot/transfer/p2/p2_common.py`,
  `pilot/transfer/p3/p3_common.py`, `pilot/transfer/p4/p4b_common.py`,
  `pilot/transfer/p1/P1_SOURCE_MAP.md` and P2/P3 source maps;
  commits `64ac489`/`ea47437` lineage.
- **Verification status:** used by verified P1–P4-B0 readiness/postverify
  receipts; P4-B0 source audit reconciled exact contracts and document
  normalization/signal-access layers.
- **Scientific outcome:** infrastructure/contract evidence, not a separate
  scientific result.
- **Current relevance/dependency:** active runtime dependency of P1–P3/P4-B0
  verifiers and any future approved analysis; changing these invalidates
  affected receipts/results.

## Closed technical qualification (P4 external-validation attempt)

### E8 — P4-A independent validation qualification and proposed protocol
- **Label:** `PROPOSED_NOT_AUTHORIZED` (frozen proposal; no execution).
- **Original research question:** Is any independent cohort protocol feasible
  for duration-scaled external validation of the P1–P3 allocation effect?
- **Experiment/implementation:** read-only P3 closeout audit, dataset
  qualification of NATVIEW/ds003768/ds006040, proposed B_ext=360 protocol and
  statistical analysis plan; no acquisition/fitting.
- **Source/commit references:** `pilot/transfer/p4/P4_DATASET_QUALIFICATION.md`,
  `P4_PROPOSED_PROTOCOL.md`, `P4_PROPOSED_CONFIG.json`,
  `P4_STATISTICAL_ANALYSIS_PLAN.md`, `P4_RESOURCE_AND_ACQUISITION_PLAN.md`,
  `P4_SCIENTIFIC_DECISION.md`, `P4_P3_CLOSEOUT_AUDIT.md`,
  `P4_PREPARATION_VERIFICATION.md`; commit `a0a75f5`.
- **Verification status:** P4-A preparation verification passed (synthetic/
  config/closeout/public-safety checks); later additive P4-B0 amendment
  reconciled feature/target/normalization/statistical wording without editing
  P4-A docs.
- **Scientific outcome:** established B1440/N3 infeasibility in candidates
  without concatenation; proposed duration-scaled B_ext=360; no external
  result.
- **Supports / does not support:** motivates later P4-B0/P4-B1; does not
  support external confirmation; original proposal is superseded only in
  status by later technical qualification/stop, historical docs preserved.
- **Current relevance/dependency:** proposal/historical planning; current
  viable next protocol is P4-S0 proposal (E12), not automatic execution.

### E9 — P4-B1 NATVIEW acquisition and pre-outcome qualification
- **Label:** `CLOSED_TECHNICAL_QUALIFICATION` (original
  `BLOCKED_ELIGIBILITY_GATE` preserved).
- **Original research question:** Can acquired NATVIEW rest runs satisfy the
  frozen eligibility/feature/target/timing gates for external validation?
- **Experiment/implementation:** isolated nilearn/atlas/checkpoint pinning,
  strict allowlist/HEAD readiness, bounded 436-object acquisition, pre-outcome
  channel/event/boundary/trigger/BOLD/motion/atlas qualification; no feature/
  target extraction/roles/fitting/outcomes.
- **Source/commit references:** `P4B_B1_ENVIRONMENT_ATLAS_PIN.md`,
  `p4b_b1_verify.py`, `p4b_acquire.py`, `p4b_qualify.py`,
  `P4B_ACQUISITION_READINESS_RECEIPT.json`, `P4B_ACQUISITION_RECEIPT.json`,
  `P4B_B1_QUALIFICATION_RECEIPT.json`,
  `P4B_TECHNICAL_QUALIFICATION_REPORT.md`, `P4B_VERIFICATION_REPORT.md`,
  `P4B_RESOURCE_LEDGER.json`, `P4B_REPAIR_LEDGER.md`; commit `9006631`.
- **Verification status:** readiness PASS; 436/436 objects acquired
  4,808,204,848 bytes; qualification fresh run returned exit 2 by design
  `BLOCKED_ELIGIBILITY_GATE`, `stop_required=true`; original receipts/hashes
  preserved in P4-R audit.
- **Scientific outcome:** frozen 26-channel contract failed 0/40 sessions
  (FT9/FT10 absent from physical cap; additional bad-channel omissions); only
  3/40 reached ≥120 contiguous frames under original logic; 0 eligible
  participants vs min 20/10. Technical qualification failure, not scientific
  falsification; no external outcome.
- **Supports / does not support:** supports stopping external test; does not
  support claims about the scientific effect being true/false externally.
- **Current relevance/dependency:** closed technical qualification; its P4-R
  audit found defects (E10); private acquired tree preserved; do not rerun
  acquisition/qualify scripts without new authorization.

### E10 — P4-R independent qualification audit and feasibility recovery
- **Label:** `CLOSED_TECHNICAL_QUALIFICATION` (audit complete; stop required).
- **Original research question:** Was P4-B1 qualification scientifically
  correct, and can acquired NATVIEW support a defensible harmonized fixed-
  montage/fragmented protocol?
- **Experiment/implementation:** CPU-only independent audit code + 11 synthetic
  regression tests; full raw SHA-256 verification, official EEGLAB/NATVIEW/MNE
  semantics, CBraMod/LaBraM channel semantics, standard 19/20/+Oz montage
  feasibility, exact 16-s inclusive endpoint/preprocessing-edge support, Design
  B deterministic fragmented-support rule and autocorrelation/effective-info
  structural audit; no feature/target/roles/fits/outcomes/GPU.
- **Source/commit references:** `pilot/transfer/p4/recovery/p4r_qualify.py`,
  `test_p4r_qualify.py`, `P4R_IMPLEMENTATION_AUDIT.md`, `P4R_SOURCE_MAP.md`,
  `P4R_MONTAGE_FEASIBILITY.md`, `P4R_TEMPORAL_SUPPORT_FEASIBILITY.md`,
  `P4R_JOINT_ELIGIBILITY.json`, `P4R_VERIFICATION_REPORT.md`,
  `P4R_REPAIR_LEDGER.md`, `P4R_SCIENTIFIC_DECISION.md`,
  `P4R_PROPOSED_PROTOCOL.md`; commit `f68abd2`.
- **Verification status:** 11/11 synthetic tests PASS; production audit exit 0,
  436/436 SHA-256 matches, 40/40 chanlocs/TSV/unit/BOLD/motion; original P4-B1
  verdict/code/receipt unchanged; public-safe cross-checks pass.
- **Scientific outcome:** material P4-B1 defects (residual unenforced/ordering;
  C0 only count-consistent; fail-open duration; endpoint/preproc edges missing;
  no content SHA; TSV-only channel check; session/participant label);
  corrected strict timing 3/40 sessions, standard19 12/22 any-run participants,
  joint 1/22 (fragmented≥120 1/22; contiguous≥120 0/22); verdict
  `INFEASIBLE_UNDER_FROZEN_ELIGIBILITY`.
- **Supports / does not support:** supports technical stop/limitations and
  corrected eligibility evidence; does not support scientific falsification,
  external validation failure or cohort substitution.
- **Current relevance/dependency:** closed qualification/audit evidence; its
  Design B rule and border/margin definitions are proposal inputs only; no
  revised experiment authorized.

## Proposed not authorized

### E11 — P4-S0 alternative-cohort pre-outcome qualification proposal
- **Label:** `PROPOSED_NOT_AUTHORIZED` (recommended next protocol, not begun).
- **Original research question:** Can a separately authorized independent
  cohort (candidate ds006040) pass fresh pre-outcome fixed-montage/timing/
  support qualification for the central representation-by-allocation question
  with ≥20 eligible / ≥10 untouched evaluation participants?
- **Experiment/implementation:** proposal only in `P4R_PROPOSED_PROTOCOL.md` and
  `P4R_SCIENTIFIC_DECISION.md`; no access, acquisition, extraction, roles,
  fitting or scoring; fresh exposure/overlap audit required (see
  `docs/CROSS_PROJECT_BOUNDARY.md`).
- **Source/commit references:** `pilot/transfer/p4/recovery/P4R_PROPOSED_PROTOCOL.md`,
  `P4R_SCIENTIFIC_DECISION.md`; commit `f68abd2`.
- **Verification status:** N/A — untested proposal; P4-R exact NATVIEW
  eligibility evidence motivates it.
- **Scientific outcome:** none yet.
- **Supports / does not support:** motivates reviewer decision; does not
  establish feasibility, external transport, or permission.
- **Current relevance/dependency:** historical proposal now superseded by
  completed P4-S0 metadata/source qualification (E17); still no execution or
  acquisition authorized; stop until separately authorized.

### E17 — P4-S0 alternative-cohort metadata/source qualification (closed; NO-GO)
- **Label:** `CLOSED_TECHNICAL_QUALIFICATION` — metadata/source inspection only;
  no dataset payload acquired; scientific decision **NO-GO** under current
  authorization/exposure.
- **Original research question:** Could OpenNeuro ds006040 v1.0.2 (bounded
  metadata comparison vs ds003768) meet fresh pre-outcome fixed-montage/timing/
  support qualification for the central representation-by-allocation question
  with ≥20 eligible / ≥10 untouched evaluation participants?
- **Experiment/implementation:** P4-S0 metadata/source qualification only under
  `pilot/transfer/p4/alternative/`: `P4S0_DATASET_QUALIFICATION.md`,
  `P4S0_SOURCE_MAP.md`, `P4S0_INDEPENDENCE_AUDIT.md`,
  `P4S0_MINIMAL_ACQUISITION_PLAN.md`, `P4S0_PROPOSED_PROTOCOL.md`,
  `P4S0_RESOURCE_PLAN.md`, `P4S0_VERIFICATION_REPORT.md`,
  `P4S0_SCIENTIFIC_DECISION.md`, plus public-safe static verifier
  `p4s0_verify.py`. No acquisition, features/targets, roles, fitting or
  outcomes.
- **Source/commit references:** pinned ds006040 snapshot v1.0.2 commit
  `70db5b19189043462a46772e814d70d252e8844d` / DOI
  `10.18112/openneuro.ds006040.v1.0.2`; official paper DOI
  `10.1038/s41597-026-06616-6` (PMC13066628); preprocessing repo commit
  `1f751e0d1a0154bf64a5951156a49a78453028d6`; bounded ds003768 v1.0.13 commit
  `a3b1ccbc491ab764618bda8611311eb710ebbe38`; read-only ACM MM committed HEAD
  `8e389b131a54d1b996174d75cfb52b0702a81b1f`; started from R0 commit
  `a0faa51a2303009bf512be8d457e079b0d68ecbd`.
- **Verification status:** static/public-safe verification PASS (links,
  allowlist/manifest arithmetic, source hashes, privacy, authorization stop);
  no dataset acquisition or experiment. Exact provider manifest accounting:
  24,942 records / 24,929 unique names, per-file sum 729,766,797,903 B vs
  snapshot-declared 185,217,929,633 B (unreconciled); Q0 proposal 644 objects /
  466,843,377 B; Q1 proposal 224 objects / 16,190,249,905 B; optional ECON
  +224/+16,201,233,574 B.
- **Scientific outcome:** no external outcome/result. Metadata/source
  qualification found nominal 28-participant ds006040 v1.0.2 with paired EO/EC
  rest but actual technical eligibility `UNKNOWN` (common 19-channel rest
  montage, rest triggers/volume parity, dummy provenance, strict timing/edges,
  contiguous ≥120 support, BOLD/target geometry all unverified); exact B1440/N3
  `FAILED` arithmetically; committed ACM MM documentation establishes 16/28
  participants prior exposed (8 development + 8 prospective qualification) and
  12 sealed/unavailable, so ≥20 eligible / ≥10 untouched evaluation gate fails
  under current authorization. Source inconsistencies recorded (61 vs 63
  cortical channels; "4 s" trigger text vs TR 2.0 s; 360 s vs 190 TR=380 s;
  ds003768 250 vs 5000 Hz sidecar/README conflict, no derivatives).
- **Supports / does not support:** supports a justified NO-GO/stop under
  current authorization and a conditional minimal-acquisition/protocol proposal;
  does not establish ds006040 feasibility, external transport, scientific
  falsification, or permission to open ACM MM sealed/private data.
- **Current relevance/dependency:** closed technical qualification immediately
  after R0; preserve P4-B1/P4-R NATVIEW verdicts/receipts and P4-R reviewer
  qualifications; stop and await separate reviewer authorization. **P5-A
  clarification:** `p4s0_verify.py` only checks documentation consistency/links/
  hardcoded arithmetic/stop records, not independent provider-manifest truth or
  actual technical eligibility; additional source-level/empirical verification
  required before any future acquisition (see E18 / `P5A_VERIFICATION_REPORT.md`).

### E18 — P5-A confirmatory validation strategy and protocol audit (complete; P5-B proposed)
- **Label:** `CLOSED_TECHNICAL_QUALIFICATION` — P5-A preparation/read-only audit
  complete; no locked/development/external data access or execution; proposed
  P5-B internal locked-test confirmation is `PROPOSED_NOT_AUTHORIZED`.
- **Original research question:** Can the central representation-by-allocation
  interaction be prospectively confirmed on held-out participants using
  existing NeuroBOLT roles/contracts, or via a conditional ds006040 external
  design, or should submission remain discovery-only with transparent limits?
- **Experiment/implementation:** P5-A read-only audit only under
  `pilot/transfer/p5/`: `P5A_VALIDATION_STRATEGY.md`,
  `P5A_LOCKED_TEST_EXPOSURE_AUDIT.md`, `P5A_PROPOSED_INTERNAL_PROTOCOL.md`,
  `P5A_STATISTICAL_ANALYSIS_PLAN.md`, `P5A_EXTERNAL_ROLE_FEASIBILITY.md`,
  `P5A_RESOURCE_PLAN.md`, `P5A_VERIFICATION_REPORT.md`,
  `P5A_SCIENTIFIC_DECISION.md`, plus static verifier `p5a_verify.py`. No
  locked/development data, ds006040 payload, extraction, roles, fitting or
  scoring; P4-S0 NO-GO preserved.
- **Source/commit references:** started at commit
  `6caa52f7842ea94cab95b9e2896034e0ed773e93`; NeuroBOLT release
  `dcec0d2c7fb2e8902b54f5b0245e847667937ea4`, official code
  `b51b966516a9b0c0a87e6ee6a7b997101a443394`, P0 role manifest
  `dc542c4fd490ddb9304e3060a8611cabe709d2770369dbe9fcfdd4e1dc9bc120`;
  read-only ACM MM committed HEAD `8e389b131a54d1b996174d75cfb52b0702a81b1f`.
- **Verification status:** static/public-safe verification PASS (deliverables,
  links, exact-test/resource arithmetic, privacy, stop record); no dataset
  access/execution. Exact-test resolution: n=5 sign patterns32, one-sided min
  p=.03125, two-sided min p=.0625, bootstrap 126 distinct resamples; planning
  proxy MDD80≈.0631 two-sided/.0510 one-sided; no adequate-power claim.
- **Scientific outcome:** no external outcome/result. Role audit: 12 training/
  15 scans, 5 exposed development/6 scans, 5 locked-test/8 scans; no
  authorized/recorded prior locked-test access (documentation-only limitation);
  feature/target contracts reproducible with pinned sources/checkpoints/fresh
  receipts. Proposed P5-B internal condition: B=1440 primary/B=720 supporting,
  fullsup/BIBD/4 discovery universes, Arm A selected-alpha/Arm C-fixed rho=.01,
  768 outer/1,152 Arm-A inner fits, training-only common-reference NMSE, n=5
  exact-test/SAP bounds; caps ≤1 GB transfer (est. 354,483,104 B), ≤5 GiB
  storage, ≤8 CPU-core-h, ≤0.5 A6000 GPU-h, 0 new checkpoints/training.
  ds006040 conditional design: 16/28 exposed training pool (deterministic
  metadata selection of 10; attrition tolerance≤6) vs 12 sealed evaluation
  (≥10 required; attrition tolerance≤2), nonrandom deterministic ID-order
  selection bias, no committed continuing ACM MM need established but sealed
  policy/release authorization needed; P4-S0 NO-GO preserved.
- **Supports / does not support:** supports Strategy A (bounded internal
  locked-test P5-B) as next executable stage with exact authorization; does not
  authorize execution, release locked/development data or sealed ds006040
  participants, establish external validation or adequate statistical power;
  Strategy C discovery-only fallback; Strategy B conditional only.
- **Current relevance/dependency:** P5-A closed preparation/audit immediately
  before P5-B decision; stop and await separate explicit reviewer authorization.

### E20 — P5-B0-R evaluation implementation audit/repair (complete; production P5-B1 not authorized)
- **Label:** `CLOSED_TECHNICAL_QUALIFICATION` — bounded evaluation
  implementation audit/repair complete; synthetic/adversarial verification PASS;
  no locked-test/development access, no real scientific scoring; production
  P5-B1 remains `PROPOSED_NOT_AUTHORIZED`.
- **Original research question:** Do the frozen P5-B0 future stages C/D/E
  enforce prediction-before-target isolation, implement the complete production
  source/extraction path, resolve accepted `run_04` provenance and one-shot
  controls, and implement the full P5-A SAP without changing scientific
  methodology?
- **Experiment/implementation:** under `pilot/transfer/p5/`: new
  `P5B0R_EVALUATION_CONFIG.json` (SHA-256 `055adc75…c7698`),
  `p5b0r_provenance.py`, `p5b1_production_loader.py`, updated
  `p5b0_guard.py`, `p5b0_statistics.py`, `p5b0_stage_c_test_qualification.py`,
  `p5b0_stage_d_prediction.py`, `p5b0_stage_e_scoring.py`, `test_p5b0.py`, new
  `test_p5b0r.py`, six `P5B0R_*.md` deliverables and
  `P5B0R_EVALUATION_CODE_HASHES.json`. All four reviewer findings confirmed
  (old Stage C target decode/archive before freeze; incomplete external
  `data_loader`; stale Stage D `run_01` default; weak guard provenance) and
  repaired: Stage C EEG-only production extraction (pinned source/release
  metadata/object checksums, 26-channel order, units/resampling/R149,
  high-pass/inclusive centering, band-power, official CBraMod CPU
  checkpoint/eval/inference/scaling/pooling, 567/501 contract); Stage D
  verifies accepted run_04 receipt/fit-manifest/independent-report/ref-variance/
  all 768 artifact hashes and exact target-free feature schema; guard enforces
  actual provenance, v2 code/config/source/checkpoint/immutable-split allowlist
  membership/private containment; Stage E verifies complete prediction freeze
  before tokenized target source checksum-before-decode target QA and one-shot
  exclusive private state blocking repeated scoring across output dirs;
  trace-derived exposure flags replace hardcoded claims; all SAP secondary
  metrics/descriptives/rankings/per-universe/per-draw/t-CI outputs implemented
  without changing primary endpoint/classification.
- **Source/commit references:** started at P5-B0 commit
  `af16587e8f70dc742478d01e3abf821f17e0bfba`; original P5-B0 eval config
  preserved at `P5B0_EVALUATION_CONFIG.json` SHA-256 `400edf6f…d08ee3`;
  superseding evaluation code/config hashes in
  `P5B0R_EVALUATION_CODE_HASHES.json`; original accepted P5-B0 receipts/
  artifacts/failed attempts preserved.
- **Verification status:** PASS — 9 compile checks; **23/23 synthetic/
  adversarial tests PASS** (8 preserved P5-B0 training + 15 new P5-B0-R tests;
  59.718 s wall, measured user+sys CPU 25.15 s); read-only real `run_04`
  provenance PASS verifying 768/768 artifact hashes/sizes and accepted hashes
  (public training receipt `8ffde696…da0b9b0`, fit manifest
  `ec83c7dc…667e6d`, independent report `450cc92a…a74acbf7`, reference
  variances `41c7d4b3…2991`, allocations `abde39d6…a89`, original readiness
  `67a88193…03c57d`). CPU-only repair conservatively <0.15 additional
  allocated CPU-core-h (cap ≤2), private tree unchanged `829,421,413` B
  (cap 5,000,000,000 B); zero GPU/transfer/new checkpoints/neural training.
- **Scientific outcome:** no real locked-test/development data access and no
  scientific outcome scored. Synthetic fixture C/D/E sequence, independent
  metric/exact-test reference comparisons and adversarial fail-closed cases
  pass; technical/implementation readiness improved only, not scientific
  confirmation.
- **Supports / does not support:** supports the repaired evaluation implementation
  and provenance/isolation controls for separate review; does not authorize
  P5-B1, access locked/development data, create production P5-B1 auth/allowlist,
  establish external-cohort/adequate-power claims or alter P4-S0 NO-GO.
- **Current relevance/dependency:** P5-B0-R complete/closed immediately before
  stop; remaining production-readiness blockers (v2 P5-B1 authorization/
  readiness/allowlist, authorized real source/release metadata paths, proposed
  separate GPU/autocast parity verification if required, production budget-
  local training-role reference read review, one-shot governance) recorded in
  `P5B0R_READINESS_DECISION.md`. Preserve original P5-B0 receipts and
  superseding code-hash ledger; do not execute P5-B1 automatically.

### E21 — P5-B0-Q bounded real training-only production fidelity qualification (complete; qualification PASS; production P5-B1 not authorized)
- **Label:** `CLOSED_TECHNICAL_QUALIFICATION` / supporting production-readiness
  evidence; no locked-test/development access, no scientific outcome scored;
  production P5-B1 remains `PROPOSED_NOT_AUTHORIZED`.
- **Original research question:** Can the production Stage C/D/E implementation
  be qualified against actual historical training-role source/feature/target
  contracts — real EEGLAB parsing, historical CUDA-autocast CBraMod inference,
  all-768 frozen prediction parity, real release-direct target parser/QA and a
  frozen budget-local reference archive — without using locked-test/development
  data, changing the frozen scientific protocol or silently substituting CPU?
- **Experiment/implementation:** under `pilot/transfer/p5/`: historical audit/
  pre-execution freeze (`P5B0Q_HISTORICAL_FEATURE_AUDIT.md/.json`,
  `P5B0Q_PRE_EXECUTION_FREEZE.md`, `P5B0Q_CONFIG.json` SHA-256
  `1ada13fa…56afa8`), separate training-only entry point
  `p5b0q_qualification.py`/`p5b0q_parity.py`/`p5b0q_gpu_extract.sbatch`,
  real parser/reference verification, exact historical CUDA-autocast fp16
  batch-16 feature parity on 3 metadata-frozen training scans (3 distinct
  participants, both recording lengths), all-768 frozen `run_04` prediction
  parity (numerical only), training-only 15-target release-direct parser/QA
  without prediction-token creation, frozen 192-allocation budget-local
  reference archive (private immutable archive SHA-256 `14ce89d5…283f3`,
  metadata `ff14423e…bfb7f`), superseding production config
  `P5B0Q_EVALUATION_CONFIG.json` (SHA-256 `20a6c884…0010b8`) binding
  historical CUDA-autocast settings/environment, archive/metadata/allocation
  correspondence, accepted training provenance, code hashes, immutable split
  provenance and isolation/one-shot contract; loader/guard/Stage E updated
  while preserving legacy CPU `encode_cbramod_features` and original
  P5-B0/P5-B0-R configs/receipts; tests `test_p5b0q.py` + updated
  `test_p5b0r.py`.
- **Source/commit references:** started at P5-B0-R commit
  `e52686d8b0469f519d9de9591957ea0d7d777f35`; preserved original P5-B0 eval
  config `400edf6f…d08ee3` and P5-B0-R config `055adc75…c7698`; superseding
  P5-B0-Q code/config hashes in `P5B0Q_EVALUATION_CODE_HASHES.json`;
  deliverables `P5B0Q_*.md` and machine-readable receipts
  `P5B0Q_VERIFICATION_RECEIPT.json`,
  `P5B0Q_FEATURE_PARITY_PER_DIMENSION.json`.
- **Verification status:** PASS — 9 compile checks; **27/27 synthetic/
  adversarial tests PASS in 61.829 s** (8 P5-B0 + 15 P5-B0-R + 4 new P5-B0-Q);
  read-only real provenance/768 artifact hashes/sizes exact and byte-identical;
  real EEGLAB parser/historical reference comparison exact (`0.0` max abs diff
  for centered waves and band-power on 3 training scans); historical
  GPU-autocast fresh feature parity exact for both band-power (520-d) and
  pretrained CBraMod (800-d) over all 567 frames and 501 support frames
  (max abs/mean abs/RMSE/relative RMSE/training-standardized 0.0; all 520+800
  per-dimension checks pass; cosine `≈0.9999999999999` floating rounding;
  0 failures); all 768 frozen-config predictions exact (max abs/RMSE/relative
  RMSE/relative elementwise 0.0; 0/768 failures; no targets/outcomes/
  accuracy/NMSE comparisons/refit); 15 training target parser/QA exact with
  checksum-before-decode and no token created; 192-allocation budget-local
  reference archive independently reconstructed max abs/rel `0.0`/`0.0`.
  Resource caps satisfied: 3 fresh training scans; GPU actual `0.01861` /
  requested upper bound `0.16697` GPU-hours including transparent failed
  launcher attempt `15449321` (1 s, no Python/source access) ≤0.25; known CPU
  process ≈`0.032` core-h, conservative bound ≤0.25 core-h ≤2.0; private
  storage `839,722,454` B ≤5,000,000,000 B; zero transfer/checkpoints/neural
  training/refits/scientific scoring/locked-test or development access; no
  production P5-B1 authorization/readiness/allowlist created.
- **Scientific outcome:** no locked-test or independent-cohort scientific
  outcome; no accuracy/NMSE interaction or scientific comparison computed in
  prediction parity; bounded n=5 limitations and P4-S0 NO-GO remain unchanged.
  Technical production-fidelity readiness improved only, not scientific
  confirmation.
- **Supports / does not support:** supports the superseding production config/
  loader and a **GO recommendation for separate P5-B1 authorization review**;
  does not authorize P5-B1, locked-test/development access, production P5-B1
  auth/allowlist creation, external-cohort/adequate-power claims or release of
  P4-S0 NO-GO; remaining conditions documented in
  `P5B0Q_FINAL_READINESS_DECISION.md`.
- **Current relevance/dependency:** P5-B0-Q complete/closed immediately before
  stop; production C/D/E bind historical CUDA-autocast inference and frozen
  budget-local archive but remain fail-closed without fresh explicit P5-B1
  authorization/readiness/private allowlist. Preserve P5-B0/P5-B0-R receipts/
  configs/artifacts and P5-B0-Q private archive; do not execute P5-B1
  automatically.

### E22 — P5-B1 bounded one-shot locked-test internal confirmation and independent verification (complete; locked-test partition EXPOSED)
- **Label:** `CONFIRMATORY_INTERNAL_HELD_OUT_BOUNDED` — bounded one-shot
  internal confirmation executed exactly once and independently verified;
  frozen classification `INTERNAL_HELD_OUT_DIRECTIONAL_CONFIRMATION_BOUNDED`;
  locked-test partition (5 participants/8 scans) **EXPOSED** by target access;
  not an independent external cohort or adequate-power/causal-pretraining claim.
- **Original research question:** Under the approved P5-A protocol/SAP, does the
  B1440 N=3 vs N=9 supervision-allocation interaction differ between band-power
  Ridge and frozen pretrained CBraMod Ridge (Arm A selected-alpha,
  participant-macro ROI-macro common-reference NMSE, four training universes ×
  twelve BIBD draws/full-support), while preserving B720 and fixed-complexity
  controls and all frozen thresholds/statistics/secondary reporting?
- **Experiment/implementation:** pre-access readiness and both reviewer
  observations passed before protected access without changing frozen
  `P5B0Q_EVALUATION_CONFIG.json` (SHA-256 `20a6c884…0010b8`) or evaluation
  code hashes; executable guard binds P5B0Q config despite residual stale
  textual P5B0R mentions; training-role target precision check over 15
  training scans/544,320 elements confirmed publisher ROI columns float32 and
  fresh production float64 decode exact historical float32 promoted to float64
  (max abs `0.0`, cast-back bitwise equal). Immutable split verified (SHA-256
  `be6d8f1f…f359`, fingerprint `606675d3…e33d`; train 12p/15s, dev 5p/6s,
  locked test 5p/8s, disjoint); exact sorted locked-test allowlist derived
  only after pre-access PASS (allowlist SHA-256 `56e32f14…c7bf54f`).
  Authorized private v2 authorization/readiness/allowlist chain installed and
  superseded with prior copies preserved; authorized locked-test release
  metadata derived as exact 24-row source-object subset copied verbatim from
  unmodified original metadata (parent SHA-256 `ae3a83c3…b14b`, subset
  `782b58d0…543d0`). Preserved failed pre-payload Stage C attempts SLURM
  `15452683` (12 s, failure receipt `048d919e…3d7`) and `15452690` (6 s,
  failure receipt `cdb1cdcb…c72`) opened no source/target payload; successful
  Stage C attempt 3 SLURM `15452693` (COMPLETED 58 s, one NVIDIA RTX A6000,
  historical CUDA-autocast fp16 batch-16) produced EEG-only features for
  exactly 8 scans/5 participants (567 frames/scan, support 33–533/501, locked
  26-channel digest `0a805ee4…66d`, real EEGLAB parser, checksums before
  decode; feature archive SHA-256
  `064db743afd33b7ea4985585c41b16bd9224e84bf17843240582ddf711ae6f27`,
  33,469,982 B; receipt `172987d4…c8c8a`; no target access). Stage D
  generated/froze all 768 accepted `run_04` configurations ×8 scans predictions
  target-free (manifest SHA-256
  `1f6d48f838bbc2ef8229c273a38d46015f91c0b80e1fc0368b3a029eddbbaacf`,
  493,130 B; 768 files/`1,578,146,304` B; 384 each family/budget/arm);
  independent memory-bounded pre-E verifier recomputed all 6,144 scan arrays
  with max abs/rel diff `0.0`; manifest SHA bound into private
  authorization/readiness before Stage E. Stage E executed exactly once under
  exclusive one-shot state consumed `SCORING_COMPLETE` (no rerun/reset/second
  scoring run): complete prediction freeze verified before token, target
  source checksums verified before decode, exact target QA (two global columns
  drop, ordered DiFuMo-64 digest `4dfb892b…ea443`, row/trigger/frame alignment,
  finite `(567,64)`→support 501, 8-scan/5-participant coverage, no target
  archive), frozen accepted common-reference variances `41c7d4b3…772991` and
  frozen budget-local archive `14ce89d5…7f283f3`/metadata
  `ff14423e…bfb7f` consumed unchanged, unchanged P5-A SAP. Primary Arm A
  B1440 interaction **-0.02318298013940363**, all 5/5 anonymized participant
  interactions negative, exact sign-flip one-sided `1/32=0.03125` (minimum
  attainable)/two-sided `2/32=0.0625`, bootstrap 95% interval
  `[-0.0340825722, -0.0119041190]` (descriptive; seed 20261221/10000/126
  multisets), frozen classification
  **INTERNAL_HELD_OUT_DIRECTIONAL_CONFIRMATION_BOUNDED**. Controls: Arm A
  B720 `-0.0501193702` (4/5 negative, one-sided p=.0625, classification
  `DIRECTIONAL_UNDERPOWERED_OR_DESCRIPTIVE`); C-fixed B1440
  `-0.1288772172` (5/5, p=.03125); C-fixed B720 `-0.0801692915` (5/5,
  p=.03125); controls cannot replace/rescue primary. Absolute N3→N9 benefits
  primary: BP `0.0316311397`, PT `0.0084481596`; all secondary/descriptive/
  per-universe/per-draw/ranking/achieved-alpha-df results in
  `P5B1_RESULTS.md/.json`. Separate read-only independent final verification
  (no Stage E call/second scoring run/state change) reconstructed coverage,
  metrics, aggregations, interactions, exact 32-pattern rational sign-flip,
  bootstrap/descriptives and classification with **0 errors** within
  pre-outcome-frozen 1e-12 tolerance and exact counts/labels. Deliverables
  under `pilot/transfer/p5/`: `P5B1_PRE_ACCESS_READINESS.md`,
  `P5B1_EXECUTION_REPORT.md`, `P5B1_TECHNICAL_QA_REPORT.md`,
  `P5B1_PREDICTION_FREEZE_RECEIPT.json`, `P5B1_RESULTS.md`,
  `P5B1_RESULTS.json`, `P5B1_INDEPENDENT_VERIFICATION_REPORT.md`,
  `P5B1_RESOURCE_LEDGER.md`, `P5B1_SCIENTIFIC_DECISION.md`,
  `P5B1_EXPOSURE_AND_CLOSEOUT_RECORD.md`, `P5B1_VERIFICATION_RECEIPT.json`.
- **Source/commit references:** base commit
  `90dcb833b2994491475ef156a80fc87e8d169219`; authorization record commit
  `88fc683c7e2fb99465034731421334e1ee0f8d41`; preserved P5-B0/P5-B0-R/P5-B0-Q
  configs/code hashes/receipts; public results SHA-256 `84de14a5…497488`;
  prediction freeze receipt `9edf1135…a51202`; verification receipt
  `c6b2be4f…767e7`; public-safe verifier private hashes recorded in execution/
  verification reports (private receipts/history preserved owner-only).
- **Verification status:** PASS — pre-access checks & 27-test regression suite
  PASS before production execution; Stage C EEG-only QA PASS; Stage D
  target-free prediction freeze + independent pre-E recomputation PASS (max
  diff 0.0); Stage E exactly-once one-shot scoring PASS with order/checksum/
  target-QA flags true and no target archive; independent final read-only
  verification PASS 0 errors within pre-frozen 1e-12 tolerance/exact counts/
  classification. Resource caps satisfied: exactly 5 locked-test participants/
  8 scans; new dataset transfer 0 B (all 24 authorized release objects local,
  374,440,632 B); final private storage `2,452,556,252` B ≤5,000,000,000 B;
  known process CPU ≈`0.053` core-h/conservative allocated bound ≤0.25 ≤8;
  one A6000 actual `0.02111` GPU-hours including failed pre-payload attempts
  ≤0.5; zero new checkpoints/neural training/Ridge refits; one Stage E
  invocation. Preserved failed attempts 1/2 with receipts; no development-
  role payload/outcome, external dataset or ACM MM access; P4-S0 NO-GO
  preserved.
- **Scientific outcome:** bounded internal held-out directional confirmation
  of the frozen primary representation-by-allocation interaction (negative in
  5/5 held-out participants; exact one-sided p=.03125 minimum attainable;
  two-sided p=.0625; bootstrap interval wholly negative), with supporting B720
  Arm A directional/underpowered (4/5, one-sided p=.0625) and C-fixed controls
  also negative. Five held-out participants/eight scans are from the same
  NeuroBOLT release and are now **EXPOSED**, not an independent external cohort;
  no adequate-power, external-generalization or causal pretraining-specific-
  advantage claim. No rescue/alternate endpoint/additional analysis.
- **Supports / does not support:** supports bounded internal confirmation
  wording and a technical/statistical result for the ICME paper subject to
  explicit limitations; does not support external generalization, adequate
  power, causal pretraining-specific advantage, treating the locked-test
  partition as untouched/reusable, P4-S0 NO-GO reversal or ACM MM modification.
- **Current relevance/dependency:** P5-B1 complete/closed immediately before
  stop; one-shot state consumed `SCORING_COMPLETE`; preserve private receipts,
  failed pre-payload attempts, predictions, targets-in-memory prohibition,
  historical artifacts and accepted `run_04`; do not rerun/Stage E or extend
  automatically; any future work requires separate explicit reviewer
  authorization and fresh governance/protocol chain.

### E19 — P5-B0 confirmatory implementation and training-only freeze (complete; P5-B1 proposed not authorized)
- **Label:** `ACTIVE_SUPPORTING_EVIDENCE` (completed training-only
  implementation/freeze and independent refit verification; no locked-test or
  development access; no scientific confirmatory outcome; P5-B1 proposed
  `PROPOSED_NOT_AUTHORIZED`).
- **Original research question:** Implement and freeze the approved P5-A
  internal protocol/SAP for a future bounded one-shot P5-B1 locked-test
  confirmation without accessing locked-test/development outcomes, and verify
  exact training-only artifacts under predeclared tolerances and resource caps.
- **Experiment/implementation:** separated CPU-only stages under
  `pilot/transfer/p5/`: Stage A training-only readiness/fitting; Stage B
  independent training-only refit verification; future Stage C locked-test
  technical qualification, Stage D target-free frozen prediction generation and
  Stage E one-shot scoring/statistics (synthetic-fixture-tested only,
  fail-closed without valid future P5-B1 authorization/readiness/private
  allowlist). Frozen config/evaluation proposal:
  `P5B0_CONFIG.json` (SHA-256 `21cb2b42…f1063d`) and
  `P5B0_EVALUATION_CONFIG.json` (SHA-256 `400edf6f…d08ee3`, status
  `PROPOSED_NOT_AUTHORIZED_LOCKED_TEST_ACCESS_PROHIBITED`); protocol-bound
  docs `P5B0_FROZEN_PROTOCOL.md`, `P5B0_SOURCE_AUDIT.md`; shared modules
  `p5b0_{config,guard,common,sampling,fitting,statistics,verify}.py`; tests
  `test_p5b0.py`; private root `.work/runs/p5b0-confirmatory/` (not
  committed).
- **Source/commit references:** started at verified commit
  `cd5684a846a9b398dfa64b26b62e82c152bb8228`; public-safe deliverables and
  verification reports in `pilot/transfer/p5/`:
  `P5B0_TRAINING_EXECUTION_RECEIPT.json`, `P5B0_IMPLEMENTATION_VERIFICATION.md`,
  `P5B0_INDEPENDENT_REFIT_REPORT.md`, `P5B0_RESOURCE_LEDGER.md`,
  `P5B0_EVALUATION_FREEZE.md`, `P5B0_SCIENTIFIC_DECISION.md`; public execution
  receipt SHA-256 `8ffde696…da0b9b0`; independent refit PASS report SHA-256
  `450cc92a…a74acbf7`. P4-S0 NO-GO/P5-A preserved.
- **Verification status:** PASS — 9/9 synthetic/regression tests; 13/13 code
  compile checks; config/tolerance/design checks (192 allocations, 768 outer
  configurations, 1,152 Arm-A inner partitions); training-role preflight
  rechecked only 12 training participants/15 scans with source/cache/feature/
  target/role hashes; fresh readiness receipt SHA-256
  `67a8819347d710eb31ff5e635f742301e5abff05d960b6b13f87a7481b03c57d`;
  Stage A `run_04` archived 768 hash-verified artifacts (`272,956,416` bytes;
  private fit manifest `ec83c7dc…667e6d`); independent Stage B `run_04` PASS
  0 failures over 768 sklearn Ridge outer refits/1,152 inner partitions/384
  curves with all differences far below predeclared tolerances (max coef
  `1.119e-16`, prediction abs `9.770e-15`, curve `0.0`, selected alpha exact
  384/384, reference variance `0.0`). Earlier failed Stage B precision attempt
  `run_03` (eigen-solver low-rank band-power precision; 53 failures; curve
  diff `1.273e-5` > `1e-6`) and superseded fits preserved and repaired via
  standalone stable SVD inner solver with no protocol/tolerance change.
  Resource caps satisfied: conservative ≤1.45 allocated-equivalent CPU-core-h
  ≤8; retained private storage `829,421,413` B ≤5,000,000,000 B across all
  preserved attempts; zero GPU/transfer/new checkpoints/neural training.
- **Scientific outcome:** no locked-test or independent-cohort scientific
  outcome; central confirmatory hypothesis remains untested on held-out roles
  and is not claimed confirmed/rejected. Deterministic frozen design,
  predeclared tolerances, training-only reference variances and independent
  numerical parity establish computational/provenance readiness only.
- **Supports / does not support:** supports technical readiness for separately
  authorized bounded one-shot P5-B1 internal confirmation as frozen in
  `P5B0_EVALUATION_FREEZE.md`; does not authorize P5-B1, locked-test/
  development access, external-cohort/generalization claims, adequate-power
  claims or release of P4-S0 NO-GO restrictions.
- **Current relevance/dependency:** completed P5-B0 training-only freeze
  immediately before stop; all future C/D/E production calls fail closed
  without separate explicit P5-B1 authorization/readiness/private allowlist.
  Preserve `run_02`/`run_03`/`run_04` private receipts and public repair
  evidence; do not execute P5-B1 automatically.

### E12 — ICML partial-alignment / privileged-fMRI exploratory direction
- **Label:** `INCONCLUSIVE_OR_DEFERRED` (paused; proposal not validated;
  downstream hypothesis not disproved).
- **Original research question:** Can group-cross-fitted predictive reliability
  or privileged fMRI alignment improve transfer under partial observability?
- **Experiment/implementation:** ICML research positioning/proposals and
  S0/S1/S2/S2D-FIT exploratory feasibility runs; no validated neural method;
  S2D-FIT convergence limitations and direction PAUSED
  (`pilot/ICML_S2D_FINAL_DECISION.md`).
- **Source/commit references:** `pilot/ICML_*`, `pilot/transfer/d1/` (D1-B
  supervised diagnosis incomplete/historical; not P1 baseline); historical
  branches/commits in docs.
- **Verification status:** accepted as exploratory validation evidence with
  convergence/coverage limitations; no S3/new remediation authorized.
- **Scientific outcome:** no compelling basis to invest further now; no claim
  downstream supervision hypothesis disproved; no primary ICME/ICML claim.
- **Supports / does not support:** historical context only; does not support
  active primary evidence or new D2–D4/privileged experiments.
- **Current relevance/dependency:** preserved historical/deferred; do not
  revive without separate authorization.

## Historical exploratory / retired / invalidated

### E13 — Stage C/D, historical bridges, D0 diagnosis and early pilots
- **Label:** `HISTORICAL_EXPLORATORY`.
- **Original research question:** Early preprocessing/readout/view-learning and
  task-specific EEG–fMRI baseline questions (`pilot/ICME_*`, `pilot/ROUND*`,
  `pilot/STAGE_E_PLAN`, CBraMod/NeuroBOLT/UnEBOLT bridges, `pilot/transfer/d0_diagnosis`).
- **Experiment/implementation:** four-participant Stage C/D/ICME pilot and
  historical baseline bridges, D0 regularization audit/evidence matrices;
  artifacts under `pilot/` and `pilot/transfer/DIAGNOSIS_*`.
- **Source/commit references:** `pilot/ICME_PILOT_REPORT.md`,
  `pilot/ICME_POSITIONING.md`, `pilot/BASELINE_*_REPORT.md`,
  `pilot/transfer/DIAGNOSIS_*`, `pilot/transfer/d0_diagnosis/*`; historical
  commits in `git log`.
- **Verification status:** exploratory, partial fidelity; not primary
  evidence; exact paper baseline/split blockers documented. F0/F0.2 verified
  supporting replay (E6) distinct.
- **Scientific outcome:** exploratory signals/negative or inconclusive views,
  no faithful paper reproduction or independent confirmation; Platonic/
  modality-complementarity/fusion/domain-generalization ideas excluded from
  primary ICME scope and **not** classified as scientifically rejected central
  hypotheses.
- **Supports / does not support:** historical motivation/context only; does not
  support current primary claim; scripts are historical, not active launch
  candidates.
- **Current relevance/dependency:** preserve reports/scripts/configs; see
  `docs/LEGACY_INDEX.md`; no auto-execution.

### E14 — T1-E target-processing sensitivity / banded-ridge fusion
- **Label:** `RETIRED_TESTED_METHOD`.
- **Original research question:** Does target low-pass preprocessing or
  primitive banded-ridge fusion improve pretrained/random EEG-to-BOLD
  prediction?
- **Experiment/implementation:** frozen T1-E grid, four outer folds,
  12 participants/15 scans, eight families/four operators, 501 common frames;
  `pilot/transfer/t1/`, `pilot/transfer/TRANSFER_T1_*`.
- **Source/commit references:** `TRANSFER_T1_FROZEN_PROTOCOL.md`,
  `TRANSFER_T1_CONFIG.json`, `TRANSFER_T1_READINESS_RECEIPT.json`,
  `TRANSFER_T1_READINESS_RECEIPT_NOGO_T1R.json`,
  `TRANSFER_T1_EXECUTION_RECEIPT.json`, `TRANSFER_T1_EXECUTION_REPORT.md`,
  `TRANSFER_T1_INDEPENDENT_REPLAY_REPORT.md`,
  `TRANSFER_T1_SCIENTIFIC_DECISION.md`, `pilot/transfer/t1/*`; commit
  `6b40860` and predecessors.
- **Verification status:** independent archive replay PASS; 41-test suite/
  gates passed; full frozen matrix executed under prior authorization
  (CPU ≈60.15 core-h); exact baseline coverage audit preserved.
- **Scientific outcome:** all three primary screens FAIL (DID +0.012329 below
  .02; F7 fusion -0.94% Q0 / -1.94% Q3; direct target-specific fit -1.87% to
  -3.97%). Direction remains retired; no T2/development/locked test.
- **Supports / does not support:** supports retiring that target-processing/
  banded-fusion direction; does not test or reject current supervision-
  allocation central hypothesis.
- **Current relevance/dependency:** retired tested method; `t1/core.py`,
  `t1/data.py`, `t1/archive.py` remain active upstream dependencies for
  P1–P4-B0 contracts; all T1-E launchers are historical and must not be
  relaunched without separate authorization.

### E15 — Original P0 v1 mixed pretrained/random cache dispatch
- **Label:** `INVALIDATED_IMPLEMENTATION`.
- **Original research question:** Original P0 baseline dispatch/feature
  identity check for random vs pretrained CBraMod features.
- **Experiment/implementation:** v1 P0 result/script path later found to
  dispatch mixed pretrained/random CBraMod features; retained historical v1
  result file and `pilot/P0_CODE_REVIEW.md`.
- **Source/commit references:** `pilot/P0_CODE_REVIEW.md`,
  `pilot/p0/results/primary-cohort.json` (historical v1 artifact),
  `pilot/p0/REPAIR_LEDGER.md`; corrected v2 in E5.
- **Verification status:** invalidated defect confirmed and fixed in
  correction-v2 with independent replay; v1 result not accepted.
- **Scientific outcome:** original random-CBraMod r=-.0300/alpha/predictions/FC
  ranking invalid; corrected random-CBraMod .2599; nonrandom P0 results
  reproduce. Preserve failure history, never reuse v1 as evidence.
- **Supports / does not support:** supports audit history and corrected
  upstream contract only; does not support any current scientific result.
- **Current relevance/dependency:** historical invalidated artifact marked
  not-for-use; corrected v2 is active upstream dependency (E5).

### E16 — F1a NeuroBOLT anchor README environment gate
- **Label:** `INCONCLUSIVE_OR_DEFERRED` (blocked technical/anchor reproduction).
- **Original research question:** Can an official NeuroBOLT README-faithful
  anchor be established as a faithful supervised baseline?
- **Experiment/implementation:** F1a environment recovery checks; blocked at
  README environment gate (ACCRE `_manylinux.py` rejects required Matplotlib
  3.7.5 wheel; no wheelhouse/MNE 1.4.2); no signal load/GPU/training;
  `pilot/F1_NEUROBOLT_ANCHOR_REPORT.md`, `pilot/F1_ENVIRONMENT_RECOVERY_PLAN.md`.
- **Source/commit references:** `pilot/F1_NEUROBOLT_ANCHOR_REPORT.md`,
  `pilot/BASELINE_NEUROBOLT_REPORT.md`, `pilot/BASELINE_FIDELITY_AUDIT_REPORT.md`,
  `pilot/f1a/*`.
- **Verification status:** BLOCKED; environment/deviation documented, no
  fabricated reproduction claim.
- **Scientific outcome:** no anchor result; existing NeuroBOLT/UnEBOLT bridges
  are historical exploratory, not exact reproductions.
- **Supports / does not support:** supports fidelity limitations and why
  baseline reproduction is partial; does not reject current supervision-
  allocation question.
- **Current relevance/dependency:** deferred/historical; no continuation
  authorized.

## Cross-branch ACM MM note

ACM MM experiments/results (NeuroPlatonic/MM studies, TIL-1/TIL-1H, HAC/
ds006040 etc.) live on `codex/acmmm-mm11` and are **not** ICME/ICML evidence.
See [CROSS_PROJECT_BOUNDARY.md](CROSS_PROJECT_BOUNDARY.md). Historical ACM MM
planning text in this branch (`pilot/ACMMM_POSITIONING.md`) is superseded for
navigation and is not an active ICME scope authority.


## P7-R0 — External replication feasibility recovery and technical audit (2026-12-21)

- **Decision/status:** `P7R0_COMPLETE_DIFFERENT_DATASET_QUALIFICATION_RECOMMENDED`; P7-R0 complete only; P6-D-A accepted complete/independently verified; historical P7-A1a `TECHNICAL_NO_GO` preserved; STOP after P7-R0; P7-A2/P7-A1b/external replication NOT AUTHORIZED.
- **Evidence/implementation:** public metadata only (OpenNeuro/NEMAR/OSF/Zenodo/Figshare/EBRAINS/Mendeley/INDI), primary publications, official MNE-Python 1.13.2 source/docs, public-safe historical records, and independent synthetic probes (`pilot/transfer/p7/p7r0/p7r0_synthetic_audit.py`, `P7R0_SYNTHETIC_AUDIT_RESULTS.json`). No neural payload, private payload, GPU, checkpoint, model extraction/fitting/scoring, shared-environment or ACM MM modification.
- **Deliverables:** `pilot/transfer/p7/p7r0/P7R0_TECHNICAL_AUDIT.md`, `P7R0_SOURCE_MANIFEST.json`, `P7R0_DATASET_MATRIX.csv`, `P7R0_REPLICATION_DESIGN.md`, `P7R0_STATISTICAL_FEASIBILITY.md`, `P7R0_VERIFICATION_RECEIPT.json`, `P7R0_SCIENTIFIC_DECISION.md`, `P7R0_NEXT_STAGE_PROPOSAL.md`, `p7r0_verify.py`.
- **Source/audit references:** MNE-Python v1.13.2 `ssp.py`/`ecg.py`/`_pca_obs.py`/`_fmri_gradient.py`/`proj.py`; Allen 2000; Niazy 2005; Liu 2012 PMC3254729 (INPS); Kraljic 2022 PMC10406266; P7-A0/P7-A1a/P4/P6 public-safe records.
- **Verification status:** independent verifier PASS (166 checks/0 failures) confirming public-safe implementation/arithmetic/hash/synthetic/report consistency only; not a scientific validation or stage authorization.
- **Scientific findings:** audit classifications and synthetic evidence retain P7-A1a NO-GO; refreshed search ranks EBRAINS Charite 50 (DOI 10.25493/rsfp-ps6, access/DUA gate), ATR CWL 39 (atr-EfP-2025, application/noncommercial gate), MULTI-CLARID ds005795 (CC0 direct, reduced-budget B720/B360 only), ds003768 (remediation/reduced-budget only), ds007216 conditional; exclusions documented in matrix. Recommended one primary next action: Option 2 — different dataset technical qualification (proposed P7-A2, not authorized).
- **Does not support:** no external validation, replication, pretraining-specific, causal, confirmatory/FWER or publication-readiness claim; no reversal/relaxation of historical thresholds or NO-GO decisions.


## P7-A2-P — Charité external replication preparation (2026-12-21)

- **Decision/status:** `P7A2P_NOT_READY_FOR_PILOT_REVIEW_ACCESS_METHODOLOGY_RESOURCE_BLOCKERS`; P7-R0 accepted as complete; P7-A2-P complete only; STOP after P7-A2-P; P7-A2-E/payload acquisition/container download/replication/fallback/models NOT AUTHORIZED.
- **Evidence/implementation:** public-source access/terms/DUA/license audit; official MNE 1.13.2/nilearn 0.12.1/fMRIPrep 23.0.1 source/docs/registry metadata; public-safe historical P7-R0/P7-A1a/P6 records; task-local synthetic preprocessing components and deterministic development/held-out fixtures, synthetic qualification, statistical operating-characteristic simulations; no real participant/private payload/container/GPU/checkpoint/model fitting/outcome scoring.
- **Deliverables:** `pilot/transfer/p7/p7a2p/` — `P7A2P_ACCESS_INDEPENDENCE_AUDIT.md`, `P7A2P_SOURCE_IMPLEMENTATION_AUDIT.md`, `P7A2P_PREPROCESSING_PROTOCOL.md`, `P7A2P_SYNTHETIC_FIXTURES_SPEC.md`, `P7A2P_SYNTHETIC_QUALIFICATION_REPORT.md`, `P7A2P_STATISTICAL_DESIGN_AND_OC.md`, `P7A2P_FROZEN_PILOT_CONFIG.json`, `P7A2P_RESOURCE_AND_ACQUISITION_PLAN.md`, `P7A2P_SOURCE_MANIFEST.json`, `P7A2P_SCIENTIFIC_DECISION.md`, `P7A2P_NEXT_STAGE_PROPOSAL.md`, `P7A2P_VERIFICATION_RECEIPT.json`, `P7A2P_SYNTHETIC_QUALIFICATION_RESULTS.json`, `P7A2P_STATISTICAL_OC_RESULTS.json`, `P7A2P_DEV_DIAGNOSTICS.json`, `P7A2P_REPAIR_RECORD.md`, scripts.
- **Source/audit references:** EBRAINS instance/DataCite/OpenAIRE, EBRAINS Terms/Access Policy/DUA v1.0 PDFs, bioRxiv `10.1101/2024.04.17.589718`, MNE 1.13.2 source hashes, fMRIPrep commit `cb0a0e097831cd4ba45408307235fd863507340f` / Docker digest `sha256:88c8f2d8...` / registry 3,680,911,050 B, CBraMod/LaBraM papers/repos.
- **Verification status:** independent verifier PASS 252 checks/0 failures confirming public-safe deliverables/arithmetic/config/synthetic/statistical/source/public-safety consistency only; not real-data validity or cohort feasibility.
- **Readiness findings:** access blocked on EBRAINS restricted access/DUA/request/selective download/exposure; methodology blocked on gradient AAS `(4,4)` TR1.94 narrowband alpha amplification 1.15–1.21 vs symmetric 0.95–1.05 (development window `(8,8)` alpha 1.029/residual .0158 remedy signal requires versioned Protocol v2 + fresh held-out qualification); only `ssp_rank2` passes 7/7 held-out non-overlap BCG gates with overlap alpha 0.754 risk; implementation harness pass; statistics pass with documented low power/conditional-core limits and exact-t Holm audit; resources blocked/unverified (fMRIPrep 23.0.1 digest/size verified public registry; container not downloaded; original 40 GB/150 CPU-h not assumed sufficient; FreeSurfer license/SDC/slice-timing/dummy unresolved; revised proposed caps payload ≤8 GB/source ≤15 GB/storage ≤100 GB/CPU ≤300 CPU-h/RAM ≤30 GB/GPU 0 requiring approval).
- **Does not support:** no real-data validity, external replication, cohort eligibility/attrition guarantee, pretraining-specific/causal/confirmatory/FWER/publication claim; no reversal of P7-A1a `TECHNICAL_NO_GO` or historical decisions.


## P7-A2-R — Gradient AAS remediation, Protocol V2 and closeout verification (2026-12-21)

- **Decision/status:** `P7A2R_METHODOLOGY_PARTIALLY_QUALIFIED_COMBINED_BCG_INSUFFICIENT_EVIDENCE_TECHNICAL_PILOT_NOT_READY`; gradient-only Protocol V2 AAS `(32,32)` A synthetically qualified (standard full neural suite 7/7, native subset 1/1, fresh frequency check pass); combined AAS+`ssp_rank2` BCG neural preservation D/INSUFFICIENT_EVIDENCE due data-dependent projector refitting; combined artifact/QRS/BCG suppression gates valid/pass; technical pilot NOT READY/NOT AUTHORIZED; STOP after P7-A2-R.
- **Deliverables:** `pilot/transfer/p7/p7a2r/` — `P7A2R_SOURCE_MANIFEST.json`, `P7A2R_ANALYTICAL_AUDIT_RESULTS.json`, `P7A2R_ANALYTICAL_IMPLEMENTATION_AUDIT.md`, `P7A2R_SOURCE_COMPARISON.md`, `P7A2R_QUALIFICATION_METHODOLOGY.md`, `P7A2R_DEVELOPMENT_SPEC.json`, `P7A2R_DEVELOPMENT_RESULTS.json`, `P7A2R_DEVELOPMENT_DIAGNOSTICS.md`, `P7A2R_FROZEN_CONFIG_V2.json`, `P7A2R_FREEZE_MANIFEST.json`, `P7A2R_HELDOUT_QUALIFICATION_RESULTS.json`, `P7A2R_HELDOUT_QUALIFICATION_REPORT.md`, `P7A2R_PROTOCOL_V2.md`, `P7A2R_SUPPORT_AND_RESOURCE_ARITHMETIC.md`, `P7A2R_REPAIR_RECORD.md`, `P7A2R_SCIENTIFIC_DECISION.md`, `P7A2R_NEXT_STAGE_PROPOSAL.md`, `P7A2R_VERIFICATION_RECEIPT.json`, scripts.
- **Key evidence:** MNE 1.13.2 official AAS formula/template/linearity verified; frozen hashes unchanged; held-out decisions independently recomputed from stored numerical metrics; historical P7-A2-P/P7-R0/P7-A1a integrity unchanged; 10/10 frozen gate records breakdown (7 full neural standard + 1 native subset + 1 combined partial-confounded + 1 combined overlap artifact-only) explicitly disclosed; stress failures severe nonstationarity temporal 0.2285>0.20 and TR-harmonic carrier power 0.0313/slope 0.0371 reported; overlap α power 0.5803/slope 0.7621 (V2 power-ratio adverse flag true; historical slope 0.75 borderline/false); support `(32,32)` max 588/minV574/slack87, duration-matched S_dm560 minV633/slack28.
- **Verification:** `p7a2r_verify.py` receipt 697 checks, 1 substantive failure (`combined_counterfactual_fixed_projector_isolates_neural_transfer`), `artifact_integrity_and_recomputation_passed=true`, `verification_passed=false` due preserved defect; public-safety scan clean; freeze ordering evidence hashes+script check+observed mtimes (not cryptographic). Resources within original P7-A2-R caps; no new experiments/held-out rerun/payload/container/GPU/checkpoint/model/shared-env/ACM MM changes.
- **Does not support:** combined BCG neural preservation/pure isolation, real-data validity, TR-harmonic pointwise fidelity, severe-nonstationarity robustness, pretraining/causal/confirmatory/replication claims, or P7-A2-E authorization. Preserves P7-A1a `TECHNICAL_NO_GO` and all historical decisions.

## ICME-R0 — Reviewer-concern and multi-dataset readiness audit (2026-12-21; audit/consolidation only; STOP)

- **Decision/status:** `ICME_R0_AUDIT_COMPLETE_STOP`; audit/consolidation only; no new experimental evidence, no external validation, no payload/preprocessing/GPU/checkpoint/model execution; STOP after ICME-R0; historical decisions/exposure/frozen artifacts preserved.
- **Deliverables:** `pilot/transfer/icme_r0/` — `ASSET_INVENTORY.md`, `REVIEWER_CHECKLIST.md`, `VERIFIED_EVIDENCE_TABLE.csv`, `DATASET_FEASIBILITY_MATRIX.csv`, `BUDGET_SUPPORT_ARITHMETIC.md`, `RESOURCE_ESTIMATES.md`, `MULTICLARID_TECHNICAL_PREREQUISITES.md`, `icme_r0_verify.py`, `ICME_R0_VERIFICATION_RECEIPT.json`.
- **Evidence/implementation:** read-only metadata inventory; 13 reviewer concerns mapped to existing evidence/gaps/missing quantities; independent reconstruction from committed public-safe P3/P5/P6 artifacts (P3 32 cells, P5-B1 primary/controls, P6-B1 10 contrasts + amended A1 + denominator structure + montage namespaces + Holm/sign-flip, P6-C 8 cells, P6-D-A orientation/transductive/UBM/geometry). Feasibility arithmetic recomputed with actual correction windows: Protocol V2 AAS `(32,32)` edge=64 for raw EEG; distributed preprocessed MULTI-CLARID edge=0; historical `(4,4)` edge=8 reference only. Key outcomes: Charité max588/minV574/slack87; MULTI-CLARID preprocessed max292/minV509 (B720 N3/B360 fit; B1440 N3/S501 fail), raw+AAS max228 (B1440 N6/B720 N3 fail short12); ds003768 AAS max214 (B1440 N6/B720 N3 now fail; pilot 115/0/238 NO_GO); ATR Prisma max610 (duration-matched 1008 s fail), Verio max151 (B1440 N9 now fail); ds006040 max118 (NO-GO/16-of-28 exposure preserved); NATVIEW excluded 0/22. Asset inventory records 28 GB NeuroBOLT shared release (12/15 training usable, dev CLOSED, locked-test EXPOSED), ds003768 pilot 1.3 GB, NATVIEW 4.6 GB, LEMON 991 MB EEG-only, `.work/runs` ~72 GB, `.work/env` ~13 GB; checkpoints CBraMod/LaBraM/UBM/Brain-OF present, F3/F4 blocked; fMRIPrep/FSL/ANTs/FreeSurfer absent, FreeSurfer license absent/unreadable (contents not printed).
- **Verification:** `icme_r0_verify.py` / `ICME_R0_VERIFICATION_RECEIPT.json`: **205 checks, 0 failures**; public-safety clean; historical artifact hashes preserved (P7-A2-R/P7-A2-P/P7-R0/P5-B1); git changes limited to ICME-R0/governance; resources CPU-only, verifier ~0.5 CPU-s/~90 MB RSS, conservative <1 CPU-h, 0 GPU/downloads/payload/outcomes/fitting/checkpoints, new storage <1 MB.
- **Does not support:** no external validation/external eligibility claim; MULTI-CLARID metadata-feasible reduced-budget/reduced-support distributed-preprocessed track only (real-data eligibility UNVERIFIED); Charité access/DUA pending; ATR application/noncommercial pending; no change to P3/P5/P6 same-cohort discovery claim boundaries, P7-A2-R combined BCG defect, P7-A2-E NOT READY/NOT AUTHORIZED, P4/P5/P6 decisions, exposure restrictions or ACM MM isolation.

## ICME-R2A — MULTI-CLARID three-participant bounded acquisition and technical qualification (2026-12-22; technical qualification only; STOP)

- **Decision/status:** `ICME_R2A_TECHNICAL_QUALIFICATION_COMPLETE_PILOTS_NOT_COHORT_QUALIFIED`; `pilot_A` `TECHNICAL_NO_GO` (hard B720 support fail), `pilot_B`/`pilot_C` `TECHNICAL_BLOCKED` (no hard fail; provenance blocked); three technical-pilot exposed participants permanently ineligible untouched evaluation; three pilots do not establish cohort-wide eligibility; STOP after ICME-R2A; no external validation/scientific model evaluation.
- **Deliverables:** `pilot/transfer/icme_r2a/` — `ICME_R2A_FROZEN_CONFIG.json`, `ICME_R2A_PREACCESS_RECEIPT.json`, `icme_r2a_lib.py` (frozen v1), `icme_r2a_lib_v2.py`, `icme_r2a_lib_v3.py`, `icme_r2a_synthetic_tests.py`, `ICME_R2A_SYNTHETIC_TEST_REPORT.json` (43/0), `icme_r2a_acquire.py`, `ICME_R2A_ACQUISITION_RECEIPT.json` (60/60 objects, 387,783,761 B, PASS), `icme_r2a_qualify.py`, `ICME_R2A_QUALIFICATION_RESULTS.json`, `ICME_R2A_TECHNICAL_QC_TABLE.csv`, `ICME_R2A_SUPPORT_ELIGIBILITY.csv`, `ICME_R2A_FMRI_PREREQUISITES.md`, `ICME_R2A_REPAIR_RECORD.md`, `icme_r2a_repair_regression_tests.py`/`ICME_R2A_REPAIR_REGRESSION_REPORT.json` (12/0), `ICME_R2A_RESOURCE_LEDGER.md`, `ICME_R2A_TECHNICAL_STATUS.md`, `ICME_R2A_REVIEWER_CHECKLIST_UPDATE.md`, `icme_r2a_independent_verify.py`/`ICME_R2A_INDEPENDENT_VERIFICATION_RECEIPT.json` (106 checks/0 failures).
- **Evidence/implementation:** OpenNeuro ds005795 1.0.0 snapshot `a225eb46…` CC0; 34/34 rest availability; distributed author-preprocessed BrainVision 500 Hz only (BrainVision Analyzer 2.3; no raw AAS/BCG reprocessing); exact P6 19-ch order; MNE 1.13.2 500→200 Hz event-preserving resampling; 16-s pretrigger/3200 samples inclusive 3201 centering/four ordered 4-s bins; B720≥240/B360≥120; metadata-only deterministic 3-participant selection; 60-object allowlist; acquisition integrity verified; pilot_A 2 direct outliers→12 HRF-contaminated frames total 264/longest 159 [8,166] B720 FAIL/B360 PASS; pilot_B/C 292/292 [8,299] B720/B360 PASS; all sync (300 events, vmrk/annotations exact, 0 jitter/drift, H0 300 volumes TR2.0 residual 0 ms), channel/units/QC, resampling/windows, BOLD/anatomical headers PASS. Provenance BLOCKED: EEGReference Unknown+empty header refs; documentation-silent dummy provenance; author preprocessing exact parameters undocumented. fMRI prerequisites BLOCKED/not executed: no fieldmaps (0/670), no fMRIPrep/FSL/ANTs/FreeSurfer/license/container, no BOLD signal/ROI work; physio TSV structurally inconsistent (embedded headers/multiple segments/duplicate/~99.2 Hz vs 496 Hz) fail-closed; ECG/CWL/gradient diagnostics descriptive only.
- **Verification:** `icme_r2a_independent_verify.py` / receipt 106 checks/0 failures; shape/arithmetic/gates recomputed independently; public safety clean; allowed-git changes only; resources within caps (payload 387,783,761 B ≤2 GB; private apparent 388,804,121 B ≤8 GB; CPU ~47.6 script CPU-s/<0.5 CPU-h conservative ≤12 CPU-h; 1 core; RAM ~1.10 GB ≤32 GB; GPU/containers/checkpoints/fitting/scoring/outcomes 0).
- **Does not support:** no cohort-wide eligibility, external validation, fMRIPrep/fMRI preprocessing readiness/execution, BOLD signal/ROI/EEG–BOLD/model scoring, pretraining-specific/causal/confirmatory claim; no change to historical P4/P5/P6/P7 decisions, frozen artifacts or ACM MM isolation; no authorization after ICME-R2A.

## ICME-R2B-R4 (2026-12-21; in progress)

- Public-safe frozen master spec/progress/E4 manifest/config and Task 0–E6 artifacts under `pilot/transfer/icme_internal/`. E1 consolidated P2–P6 evidence (1117 checks/0 failures; 1593 rows; missing/incompatible cells explicit), E2 scan/ROI prediction-error decomposition (853/0; 375 rows; closure max abs 0), E3 participant robustness (856/0; 480 rows; P6-B1 Holm/sign-flip and P5 sign-flip reproduced), E4 synthetic 49/0 and qualification 178/0 PASS (production/replay in progress), E6 allocation efficiency (467/0; 556 rows). All prior frozen artifacts/decisions preserved. See `MASTER_FROZEN_SPEC.json` and `TASK_PROGRESS.json`.

## ICME-R2B-R4 COMPLETE (2026-12-21; E1–E7 independently verified)

Final verifier `ICME_R2B_R4_FINAL_VERIFICATION_RECEIPT.json` 137 checks/0 failures; E1 1117/0 (1593 rows), E2 853/0 (375 rows; closure 0), E3 856/0 (480 rows), E4 synthetic 49/0 + qualification 178/0 + production 576 states/1152 arms + replay 16739/0, E5 75/0 (977 rows), E6 467/0 (556 rows); 6 vector PDF+SVG figures, 6 LaTeX tables, reviewer checklist, claim-evidence matrix, resource ledger. All under `pilot/transfer/icme_internal/`. STOP after E1–E7; preserve all historical/external blockers.

## ICME-R5 COMPLETE (2026-12-21; adversarial audit/reporting repair independently verified)

Additive artifacts under `pilot/transfer/icme_r5/` (frozen `icme_internal/` preserved): `REPORTING_CORRECTIONS.md` (E6 unique-context pairwise counts corrected; E2 closure true 5.329070518200751e-15, not 0.0), `METRIC_AGREEMENT_CORRECTED.csv`, `PRIMARY_INTERACTION_ROBUSTNESS.csv` (15/15 primary Arm A zero LOO reversals vs broader 79/480), `E4_ADVERSARIAL_AUDIT.md` (125/0; six B−C interactions 5 negative/0 positive/1 inconclusive; no implementation defect, design limitations documented), `ERROR_DECOMPOSITION_AUDIT.md` (390/0; correlation term depends on sd_pred; non-causal), `FINAL_VERIFIED_RESULTS.csv` (151 verified rows), `FINAL_CLAIM_EVIDENCE_MATRIX.md`, `UNRESOLVED_REVIEWER_CONCERNS.md`, corrected figures/tables, `ICME_R5_INDEPENDENT_VERIFICATION_RECEIPT.json` (93/0). Resource ledger <0.1 CPU-h, <<2 GB, GPU/downloads/fitting 0. STOP after ICME-R5.

## ICME-R6 COMPLETE (2026-12-21; reference sensitivity and representation attribution independently verified)

Additive artifacts under `pilot/transfer/icme_r6/` (frozen icme_internal/r5 preserved): `ALTERNATIVE_REFERENCE_RESULTS.csv` (306 rows; alt refs vs C1/C2; E4 F1−C2 -0.000350525, F2−C2 -0.005477825 CIs include0), `PAIRWISE_INTERACTION_MATRIX.csv` (441 rows; identities/antisymmetry/public agreement verified), `REFERENCE_INDEPENDENT_HETEROGENEITY.csv` (846 rows; symmetric exclusion, C1 not outlier-labelled), `HEADROOM_DIAGNOSTICS.csv` (120 rows; descriptive coupling/mean-vs-difference), `CROSS_CONTRACT_ROBUSTNESS.csv` (512 rows; 6 missing-cell rows), `E4_RANDOM_CONTROL_RESULTS.csv` (480 rows; 10 random encoders×5 seeds, 1440 states, synthetic 25/0, qualification 164/0, replay 1971/0, J near zero/variable), `CLAIM_BOUNDARIES.md`, `TASK_PROGRESS.json`, `RESOURCE_LEDGER.md`, `R6_REPAIR_RECORD.md`, vector PDF/SVG figures, final verifier receipt.

## ICME-R7 COMPLETE (2026-12-21; three-dataset technical qualification and recovery; independent receipt in `pilot/transfer/icme_r7/`)

Additive artifacts under `pilot/transfer/icme_r7/`: `FROZEN_TECHNICAL_SPEC.json`, `SOURCE_MANIFEST.json` (ds002739 OpenNeuro 1.0.0, commit f71dbc40…, CC0, 24×2 inventory), `DS002739_ACQUISITION_RECEIPT.json` (1,221,822,402 B <2 GB; 19 full files +12 bounded EEG range chunks; all hashes/ETags PASS), `DS002739_TECHNICAL_QC.csv` (93 rows), `EVENT_ALIGNMENT_AUDIT.md` (per-run offsets −50.503 to −30.078 s; residuals ≤55.4 ms vs 0.1 s BOLD rounding; held-out ≤53.9 ms; tconf anomaly pilots A/B), `ROI_EXTRACTION_AUDIT.md` (spatial MNI gate FAIL; released BOLD xform 1/1 native oblique 70×70×32×771 3×3×3.3 mm vs DiFuMo-64 104×123×104 2 mm; extraction NOT executed), `MULTICLARID_RECOVERY.md` (R2A verdicts preserved; 5 recovery questions; still BLOCKED), `THREE_DATASET_COMPATIBILITY.csv`, `RESOURCE_ESTIMATES.md`, `TASK_PROGRESS.json`, synthetic report 43/0, `R7_DS002739_ANALYSIS.json`, verification scripts/receipt. Classifications: NeuroBOLT existing primary TECHNICALLY_QUALIFIED only; ds002739 PARTIALLY_QUALIFIED; MULTI-CLARID BLOCKED. Failed attempts 8 preserved/counted; prior frozen artifacts unchanged.

## ICME-R8 COMPLETE (2026-12-21; external technical recovery and pilot implementation; receipt in `pilot/transfer/icme_r8/`)

Additive under `pilot/transfer/icme_r8/`: `FROZEN_R8_SPEC.json`, `SOURCE_MANIFEST_R8.json`, `DATASET_IDENTITY_AUDIT.md`, `EEG_DUPLICATION_AUDIT.md` (complete decoded pilot_B/C duplicates both runs; quarantined), `EEG_CHANNEL_AND_TIMING_QC.csv` (96 rows), `SPATIAL_REGISTRATION_AUDIT.md` (SimpleITK 2.5.7; synthetic 12/0; ds002739 6/6, MULTI 3/3 registration pass), `ROI_EXTRACTION_VERIFICATION.md` (independent 9/9 rel~1.1e-5; 771×64/300×64 private targets), `EXTERNAL_DATASET_READINESS.csv`, `FULL_COHORT_RESOURCE_ESTIMATES.md`, `MULTI_CLARID_REFERENCE_AND_TIMING.md` (CAR shared additive exact/rank C−1; dummy timing unresolved), `TASK_PROGRESS.json`, `RESOURCE_LEDGER.md`, independent verifier receipt. Classifications: NeuroBOLT existing primary TECHNICALLY_QUALIFIED only; ds002739 PARTIALLY_QUALIFIED; MULTI-CLARID PARTIALLY_QUALIFIED (simultaneous timing blocked). Payload 4,775,772,471 B; private 14.62 GB; failed attempts 25 counted; final independent verifier 81/0 PASS; frozen prior artifacts unchanged.


## ICME-R9 COMPLETE (2026-12-22; external cohort qualification and preparation; receipt in `pilot/transfer/icme_r9/`)

Additive under `pilot/transfer/icme_r9/`: `R9_FROZEN_TECHNICAL_SPEC.json`, `MULTI_CLARID_SYNCHRONIZATION_AUDIT.md` (events/vmrk identity, BOLD duration +13.893 s contradiction, zeroed timestamps, physio anomaly; fatal/remediable/acceptable classification), `MULTI_CLARID_AUTHOR_CLARIFICATION_REQUEST.md` (`PREPARED_NOT_SENT`), `MULTI_CLARID_SYNCHRONIZATION_QUALIFICATION_PROTOCOL_V1.md` (evidence contract, not Task2 freeze), `P7A2R_FIXED_PROJECTOR_AUDIT.md` (separate P_A/P_M adaptation defect; fresh seeds 9101–9104 8/8 checks PASS, max equivalence 3.11e-14 µV, old adaptation/neural 0.0033–0.0375; no real-pilot application), `DS003768_SPATIAL_RECOVERY_AUDIT.md` (fieldmap SDC unusable; R8-style motion/registration/ROI 3/3 PASS; targets 286×64 finite, independent LS verified), `DS003768_RECOVERY_AUDIT.md` (prior hard failures preserved; B360 support-only pilot_C N3/pilot_A N6-N9; no eligible participant), `R9_DATASET_DECISIONS.csv`, `RESOURCE_LEDGER.md`, `TASK_PROGRESS.json`, scripts/configs/summaries and independent verifier receipt (**37 checks / 0 failures PASS**). Task1 gate failed → Task2/3 skipped/MULTI expansion stopped; both datasets classified **NO_GO**; actual eligible untouched eval 0 each; no predictive experiments authorized. Failed attempts 3; payload 0 B; private ~2.117 GB; CPU ~1.32 CPU-h; GPU 0. Prior R8/R7/R2A/P7 frozen artifacts/decisions/exposures unchanged.

## ICME-R9B COMPLETE (2026-12-22; public external dataset qualification and conditional cohort preparation; receipt in `pilot/transfer/icme_r9b/`)

Additive under `pilot/transfer/icme_r9b/`: `DS007216_SOURCE_AUDIT.md/.json`, `EXTERNAL_EXPERIMENT_PROTOCOL_V1.md`, `R9B_EXTERNAL_PROTOCOL_FROZEN.json`, `R9B_PROTOCOL_FREEZE_MANIFEST.json`, `PROTOCOL_AMENDMENT_V1.md`, `PROTOCOL_AMENDMENT_V2.md`, `PROTOCOL_AMENDMENT_V3.md`, `PILOT_TECHNICAL_VERIFICATION.md`, pilot/cohort/fallback acquisition receipts, `R9B_COHORT_PREPARATION_SUMMARY.json`, `FINAL_R9B_REPORT.md`, `R9B_SCIENTIFIC_DECISION.json`, `RESOURCE_LEDGER.md`, `TASK_PROGRESS.json`, scripts/pilot results/private-cache receipts and independent verifier receipt (**51/51 PASS, 0 failures**). Dataset ds007216 v1.2.0 CC0, ExperienceSampling cross-condition extension (not uninterrupted rest; GradCPT excluded). Two pilots PASS all technical gates; conditional cohort B360 eligible 23 incl 13 untouched eval; B720 eligible 17 incl 9 untouched eval (not qualified); classification **READY_FOR_EXTERNAL_EXPERIMENTS**. S1 fixation-only longest 25/24 frames limitation; exact Bergen/CWreg provenance, no SDC/slice-timing, fragmented probes disclosed. Payload 19,302,040,170 B; private 25,208,008,370 B; failed attempts 12; 2 predeclared same-participant run fallbacks used (1 participant unresolved after fallback; final B360 attrition 1/24); Task5 bounded dataset fallback not triggered; no R10 execution.


## ICME-R10 COMPLETE (2026-12-22; prospective external replication on ds007216; receipt in `pilot/transfer/icme_r10/`)

Additive under `pilot/transfer/icme_r10/`: `R9B_MANIFEST_AUDIT.md/.json`, `R10_EXTERNAL_PROTOCOL_V1.md`, `R10_FROZEN_CONFIG.json`, `R10_PROTOCOL_FREEZE_MANIFEST.json`, `PREOUTCOME_VERIFICATION_RECEIPT.json`, `R10_NUMERICAL_CLOSURE_ADDENDUM_V1.md`, `R10_ANALYSIS_SUMMARY.json`, absolute/interaction/pairwise/decomposition/LOO/shift/null CSVs, `R10_SCIENTIFIC_DECISION.json`, `FINAL_R10_REPORT.md`, `RESOURCE_LEDGER.md`, `TASK_PROGRESS.json`, scripts and `ICME_R10_INDEPENDENT_VERIFICATION_RECEIPT.json` (**PASS 100/100, 0 failures**). Pre-outcome freeze commit `168fb8e…` preceded sealed evaluation access. Primary F1-vs-C1 B360 Arm A N3−N9 NMSE interaction **+0.004487** (95% CI +0.002819..+0.006155, p=7.72e-5, sign-flip p=2.44e-4, 13/13 positive) = **CONTRADICTORY_OPPOSITE_DIRECTION**; absolute validity **INCONCLUSIVE**; C1 baseline **REFERENCE_INCONCLUSIVE** (both references positive significant); F1 pretraining **CONTRADICTORY_OPPOSITE_DIRECTION**; F2 secondary **SUPPORTED_PRETRAINING_SPECIFIC_ALLOCATION_GAIN**; overall follows F1 primary. Shift30 null CI includes 0; shift60 negative significant disclosed; nuisance residualized NMSE 1.374; closure relative 2.5e-15 (scale addendum). Resources payload 0 B; private ~10.364 GB (<30 GB); GPU all jobs <0.20 GPU-h (<12); CPU conservative ~2.7 CPU-h (<150); RAM <3 GB recorded; 5 preserved attempts including versioned bootstrap-indexing repair 005; 0 new installs/checkpoints. No R11/manuscripts/methodology changes; STOP after R10.

## ICME-R11 COMPLETE (2026-12-23; allocation validity and readout mechanism audit; receipt in `pilot/transfer/icme_r11/`)

Retrospective exploratory audit after pre-diagnostic freeze commit `42ea146…` on frozen R10 ds007216 B360 caches/allocations (n=13) and public NeuroBOLT aggregates only. Public-safe additive artifacts: `R11_PROTOCOL.md`, `R11_FROZEN_CONFIG.json`, `R11_PROTOCOL_FREEZE_MANIFEST.json`, `R11_SYNTHETIC_TESTS_RECEIPT.json`, `R11_TASK1_AUDIT.json`, `R11_R10_INTERPRETATION_CORRECTION.md`, `R11_SWEEP_ANALYSIS_SUMMARY.json`, `R11_SWEEP_ABSOLUTE_PERFORMANCE.csv`, `R11_SWEEP_INTERACTIONS.csv`, `R11_SWEEP_DIAGNOSTICS.csv`, `R11_CONTROLS_ANALYSIS_SUMMARY.json`, `R11_EVAL_SHIFT_CURVES.csv`, `R11_TRAIN_EVAL_SHIFT_CURVES.csv`, `R11_PARTICIPANT_SHIFT_CONTROLS.csv`, `R11_SYNTHETIC_NULL_CONTROLS.csv`, `R11_KNOWN_SIGNAL_CONTROLS.csv`, `R11_READOUT_DIFFERENCE_DECOMPOSITION.csv`, `R11_SCIENTIFIC_DECISION.json`, `FINAL_R11_REPORT.md`, `R11_FIG_*.png`, `R11_RESOURCE_LEDGER.md/.json`, `R11_TECHNICAL_NOTES.md`, `TASK_PROGRESS.json`, scripts and `R11_INDEPENDENT_VERIFICATION_RECEIPT.json` (**PASS 746/746, 0 failures**). Key verified results: Task1 corrected semantics + paired A−C F1−C1 interaction difference +0.008403 (CI [0.005530,0.011275], sign-flip p=2.44e-4, 13/13 positive); fixed-df rho sweep negative interactions, rho .01 matches Arm C; readout dependence supported; absolute validity INCONCLUSIVE; eval-only shifts preserve positive association, synthetic null add-one p floor/raw p disclosed, temporal specificity ESTIMATION_VARIANCE_OR_NONSPECIFIC; decomposition energy-dominated, alignment non-significant; corrected pretraining F1 positive-supported/F2 contradictory; final **VIABLE_METHODOLOGICAL_WARNING_PAPER**; R10 frozen artifacts unchanged.


## ICME-R12 COMPLETE (2026-12-23; prediction-energy theory and methodological validation; receipt in `pilot/transfer/icme_r12/`)

Focused novelty review (`R12A_NOVELTY_REVIEW.md`, 13 primary sources/official implementations) identifies bounded methodological novelty: exact finite-sample conditional null prediction-energy formula for frozen standardized intercept-inclusive Ridge, matched-effective-df non-identifiability counterexamples, allocation/representation G/I/Arm A−C energy decomposition and adaptive-CV selection mechanism, predeclared ≥600-repetition synthetic validation and train-only null-energy-budget control. `R12B_DERIVATION_VERIFICATION.json` PASS 35/35; pre-freeze tests PASS 56/56; freeze commit `6c5e321…`; amendment V1 only removed literal path strings from retrospective script before execution (original manifest preserved). Synthetic i.i.d. analytic cells 84/84 within tolerance; AR(1) temporal inflation median 4.47x; pooled fixed-arm train-only rank Spearman 0.740 (<0.80); NEC_0.05 failed null-reduction vs tuned A/fixed-df .01 (H ratios 2.53/1.25; <50% significant-rate reduction) and failed known-signal retention (0.13–0.22; negative in shift+correlated scenario at SNR .5/2); coverage mean 12.3%; synthetic label `NOT_SUPPORTED`. Retrospective ds007216 replay parity ≤2.7e-10, closure ≤2.7e-15; i.i.d.-proxy diagnostic Spearman 0.292/0.171 and gap Pearson 0.640/0.420 → `RETRO_DIAGNOSTIC_NOT_SUPPORTED`; real primary F1−C1 Arm A +0.004487 vs fixed-df .01 −0.003916, fixed-norm 100 −0.004014, NEC_0.05 −0.004114 (sign reversal, energy-dominated, `REAL_INTERACTION_SIMILAR`); absolute validity unfavorable/inconclusive. Final decision `PREDICTION_ENERGY_THEORY_ESTABLISHED_CONTROL_AND_RETROSPECTIVE_IID_PROXY_NOT_SUPPORTED`; independent verifier PASS 75/75; resources private 0.084 GB, conservative CPU 4.247 core-h, max RSS 0.219 GB, GPU 0, payload 0; caveats/timeout/analysis repair disclosed in `R12_TECHNICAL_NOTES.md`; R10/R11/p6 artifacts unchanged; STOP after R12, no manuscript/third-dataset execution.

## ICME-R12F COMPLETE (2026-12-23; paired allocation-interaction uncertainty and covariance-aware null diagnostics; receipt in `pilot/transfer/icme_r12f/`)

Pre-outcome freeze commit `ecd09ad…`: `R12F_PROTOCOL.md`, `R12F_FROZEN_CONFIG.json`, `R12F_PROTOCOL_FREEZE_MANIFEST.json`, `R12F_B_DERIVATION_VERIFICATION.json` **PASS 30/30**, `R12F_PREEXECUTION_TESTS.json` **PASS 11/11**. Public-safe additive deliverables: `R12F_A_STATISTICAL_REVIEW_AND_AUDIT.md`, literature matrix (14 rows), shared-manifest results/summary/interactions/G/reversals CSVs, `R12F_B_ANALYTICAL_PAIRED.md`, `R12F_C_NULL_ANALYSIS.json` + diagnostic/strict-CV/participant-t/sign/reversal CSVs, `R12F_C_SURROGATE_ANALYSIS.json` + calibration CSV, `R12F_C_KNOWN_ANALYSIS.json` + observed/oracle/surrogate CSVs, `R12F_D_RETRO_SUMMARY.json` + observed/surrogate/classification CSVs, `R12F_SCIENTIFIC_DECISION.json`, `FINAL_R12F_REPORT.md`, `R12F_TECHNICAL_NOTES.md`, 4 figures, `R12F_RESOURCE_LEDGER.md/.json`, scripts, `R12F_INDEPENDENT_VERIFICATION_RECEIPT.json` (**PASS 62/62, 0 failures**). R12F-A: coverage estimand audit + scenario-specific allocation seed audit; shared-manifest 600 reps/8 scenarios `SHARED_MANIFEST_SENSITIVE` (all paired diffs within 3 SE; mean per-rep sign agreement 0.536; fixed-arm centered correct-null rejection mostly ~4–9% shared vs ~12–27% original; rejecting I=0 under nonzero null distinguished). R12F-B: paired Gaussian quadratic/bilinear interaction moments verified 30/30; estimated/random denominators not exact. R12F-C primary null: `ORACLE_COV_VALID`; `TRAIN_ONLY_COV_VALID` (AR1/empirical train-only ~23×/6× MAE reduction vs iid, coverage ~0.93–0.96); `STRICT_TRAINONLY_CV_VALID`; iid proxy miscalibrated; `PARTICIPANT_T_MISCALIBRATED` (energy coverage 0.556/total 0.942); nested surrogate `SURROGATE_NULL_MISCALIBRATED` (rejection/coverage/bias pass; variance ratio energy 0.072/total 0.203/alignment 0.898; pooled-mixture sensitivity energy 0.799/total 0.824/alignment 0.898); `KNOWN_SIGNAL_DISCRIMINATION_SUPPORTED` (SNR8 known_ar shifts nonzero large; method-5 total power 0.992–1.000; matched-null false rejection 0.055); `REVERSAL_PREDICTION_SUPPORTED` (zero fixed-arm true reversals caveat). R12F-D exploratory ds007216 phase-surrogate null (S=199, 4 reps×2 variants, 80 universe tasks; parity max abs 2.58e-15): Arm A F1−C1 total +0.004487 (p=0.030 primary/0.020 centered) and energy +0.004634 exceed; fixed_df.01 (−0.003916, p=0.93) and fixed_norm100 (−0.004014, p=0.51) total/energy no exceedance; label `RETRO_OBSERVED_EXCEEDS_SURROGATE_NULL_ARM_A_TOTAL_ENERGY_ONLY_FIXED_ARMS_NO_EXCEEDANCE`; exploratory only. Final decision `COVARIANCE_AWARE_NULL_DIAGNOSTICS_SUPPORTED_IN_NULL_VALIDATION_SURROGATE_MISCALIBRATED`; resources conservative CPU 18.059 core-h (<120), max 8 workers, GPU 0, private storage 0.184 GB (<15), payload/downloads/checkpoints/new access 0; R12/prior frozen artifacts unchanged; STOP after ICME-R12F, no manuscript/new mitigation search/R13/third-dataset access.

## ICME-R12G COMPLETE (2026-12-23; final statistical calibration and covariance-aware diagnostic qualification; receipt in `pilot/transfer/icme_r12g/`)

Pre-outcome freeze commit `e8d3629`: protocol/config/freeze manifest, derivation verification **PASS 39/39**, Task3 structural checks **PASS 48/48**, precision/runtime projection. Public-safe deliverables: Task1 statistical audit + 19-source matrix + estimand decomposition; Task2 fixed-arm/strict-CV/surrogate/known-signal summaries+CSVs; Task3 summary/CSV; versioned contract `R12G-DIAGNOSTIC-CONTRACT-V1`; reference implementation; deterministic fixtures and reference tests **PASS 6/6**; decision, report, technical notes, 5 figures, resource ledger, scripts, `R12G_INDEPENDENT_VERIFICATION_RECEIPT.json` (**PASS 57/57, 0 failures**). Task1 independently reconstructed R12F variance ratios (energy .0716/alignment .8983/total .2028; pooled-mixture .7993/.8984/.8238; conditional/residual .6696/.8960/.8299), showing both criterion/estimand mismatch and residual surrogate variance under-dispersion; original decision preserved. Task2: fixed-arm fixed-V oracle Gaussian moments valid across 5 DGPs; train-estimated covariance and strict train-only CV not valid in-domain; phase surrogate passes fixed arms all DGPs/V modes but fails adaptive Arm A matched variance ratio (14 failure cells), parametric fails 41/90 cells, both `SURROGATE_NOT_QUALIFIED`; known-signal moderate-SNR power fails predeclared gate (`KNOWN_SIGNAL_DISCRIMINATION_NOT_VALID`). Task3 synthetic B270/B360-small/B180 structural checks PASS but B270/B360-small not small-cohort reliable (`SMALL_COHORT_B270_B360_NOT_RELIABLE`). Final decision **`R12G_NO_QUALIFIED_PRIMARY_PROSPECTIVE_DIAGNOSTIC`**; contract/reference/fixtures provided for future separately authorized work without endorsing an unqualified primary diagnostic. Resources conservative CPU 17.502 core-h (<120), max 8 workers, GPU 0, private storage 0.063 GB (<12), no payload/checkpoints/R11G/dataset-branch access; R12/R12F/prior artifacts unchanged; **STOP after ICME-R12G**, no R13/manuscript/mitigation search/further data access.


## ICME-R12H-R COMPLETE (2026-12-24; repair of frozen R12H indexing defect and completion of readout/allocation synthetic investigation)

- **Label:** `ACTIVE_SUPPORTING_EVIDENCE` (bounded synthetic-target methodological investigation using frozen ds007216 feature geometry/allocation manifests only; no real fMRI target outcomes; no confirmatory/neural/causal/manuscript claim; all prior R12/R12F/R12G negative findings preserved).
- **Stage/repair:** starting verified HEAD `67df88057db83ab56236402409a565d902c0b23f`; frozen R12H protocol/core hashes unchanged; confirmed indexing defect reproduced (`R12H_R_DEFECT_AUDIT.json` PASS 15/15; 116-row mapping audit) and additively repaired with preserved original 245 C1 task files, v1 repair manifest, parity-verified v2 fast metric executor (`R12H_R_V2_PARITY_TEST.json` PASS), 1,440 repaired tasks with zero errors/closure ≤6.7e-16.
- **Results:** independent verifier **PASS 47/47** (`R12H_INDEPENDENT_VERIFICATION_RECEIPT.json`; 10 direct production-path replays max metric diff `5.75e-8`, alpha diff `4.84e-6`). Task 1 teacher audit PASS 98/98; frozen classification `REVERSALS_PERSIST_UNDER_USEFUL_PREDICTION` (21/100 primary useful cells; 46 primary reference expected reversals: 11 jointly useful, 35 non-useful/weak; primary pair A vs C 12 expected reversals/mean finite sign rate 0.4898; common_balanced F1 strong useful reversals satisfy frozen rule). Additive interpretation audit `R12H_R_INTERACTION_AUDIT.csv/.json`: `D_interaction=(G_F1,A−G_C1,A)−(G_F1,C−G_C1,C)` primary mean `−0.002887` (energy `−0.005361`, alignment `+0.002474`, 10/10 CIs exclude 0, 1/10 joint-useful), reference mean `−0.002922`.
- **Resources/preservation:** conservative CPU `14.999`/150 core-h (including prior attempt bounds), max 8 workers, single-worker max RSS 1.383 GB (<48; 8-worker sum ~11 GB), private storage `3.288`/12 GB, GPU 0, downloads/new data/checkpoints 0; prior R10–R12G artifacts/decisions preserved; **STOP after R12H-R**.
