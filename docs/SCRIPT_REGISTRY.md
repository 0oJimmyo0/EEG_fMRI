# Script, Config, Test and Experiment-Documentation Registry

Status: R0 read-only inventory of tracked repository artifacts at starting
verified HEAD `f68abd2242d7d19ff0915477fd9bcff1cf015cc1`. Nothing in this file
authorizes executing any script. No tracked script/config/test/result/receipt
was deleted, moved, or modified by R0; before/after SHA-256 evidence is in
`docs/R0_PRESERVED_ARTIFACT_HASHES.json` and
[R0_VERIFICATION_REPORT.md](R0_VERIFICATION_REPORT.md).

## P6-D-A amended mechanistic/normalization-sensitivity artifacts (COMPLETE; independently replayed PASS; STOP after P6-D; P7 NOT AUTHORIZED)

- `pilot/transfer/p6/p6d/P6DA_FROZEN_CONFIG.json` — frozen amendment A1–A3 config (SHA-256 `ffae21913da637da48822d0f45faf3dc9c1819b22f17b94f7e6f492c9247706b`), task definitions/verification tolerances, resource caps and deliverables.
- `pilot/transfer/p6/p6d/P6DA_AMENDMENT_A1_A2_A3.md`, `P6DA_SOURCE_IMPLEMENTATION_AUDIT.md`, `P6DA_PREACCESS_FREEZE.json` (SHA-256 `c6773f6c89345dce568c6c4963aa4e7023e28ff31ec45afb06c7260a4d482a63`, created before real-data access) — approved versioned amendments, official source/implementation audit, and public pre-access freeze binding frozen code/reuse/role/resource contracts.
- Pre-data qualification receipts/reports: `P6DA_SYNTHETIC_VERIFICATION_RECEIPT.json`/`_REPORT.md` (PASS 27/0), `P6DA_SMOKE_QUALIFICATION_RECEIPT.json`/`_REPORT.md` (PASS 18/0; real-data CPU transductive and A6000 UBM smoke including original historical-cache tolerance retained).
- Mechanism/production scripts: `p6da_common.py`, `p6da_setup.py`, `p6da_synthetic_verify.py`, `test_p6da.py`, `p6da_smoke_cpu.py`, `p6da_smoke_verify.py`, `p6da_transductive_run.py`, `p6da_task1_diagnostics{,_v2,_v3}.py`, `p6da_task1_independent_replay.py`, `p6da_independent_replay{,_v2,_v3}.py`, `p6da_ubm_preprocess{,_v2}.py`, `p6da_ubm_extract{,_v2,_v3}.py`, `p6da_ubm_fit_run.py`, `p6da_score_interventions{,_v2}.py`, `p6da_reports_build{,_v2,_v3,_v4}.py`, `p6da_closeout_verify.py`, and superseded/failed-attempt variant scripts (`p6da_smoke_gpu{,_v2,_v3,_v4}.py`) preserved/versioned; freeze-bound originals remain byte-identical.
- Public results/reports/receipts: `P6DA_GEOMETRY_RESULTS.json` (Task-1 diagnostics with corrected boundary/interior reconciliation and arm denominators), `P6DA_INTERVENTION_RESULTS.json` (28 condition groups; all 13 metrics/decompositions/diagnostics), `P6DA_TASK1_DIAGNOSTICS_REPORT.md`, `P6DA_TASK1_INDEPENDENT_REPLAY_RECEIPT.json`/`_REPORT.md` (`TASK1_INDEPENDENT_REPLAY_PASS`, 307,477 checks/0 failures), `P6DA_TASK2_INTERVENTION_REPORT.md`, `P6DA_INDEPENDENT_REPLAY_RECEIPT.json`/`_REPORT.md` (`INDEPENDENT_REPLAY_PASS`, all 4,512 outer models refit, 28 groups re-scored/analyzed), `P6DA_SCIENTIFIC_DECISION.md` (descriptive-only synthesis, no confirmatory/causal/external claim), `P6DA_FULL_RESOURCE_LEDGER.md`, `P6DA_EXTERNAL_REPLICATION_PROPOSAL.md` (NOT AUTHORIZED/NOT EXECUTED), `P6DA_REPAIR_RECORD.md` (versioned repairs 001–009 and failed-attempt accounting), and `P6DA_FINAL_EXECUTION_RECEIPT.json` (decision `P6DA_FULL_COMPLETE_INDEPENDENTLY_VERIFIED`, 47 checks/0 failures, fresh tests 5/5, 17 deliverables verified, public-safety clean). Final cumulative resources CPU `5.475769`/24 core-h, A6000 GPU `1.484734`/3 GPU-h (max one concurrent; max job `1,286.1 s` ≤30 min), private storage `8,026,677,721`/20,000,000,000 B; zero downloads/new checkpoints/neural training/shared-env edits/ACM MM changes; private arrays/predictions/targets/identifiers/logs outside Git.
- Historical P6-D Task-0 feasibility-blocker artifacts (`P6D_*`) remain preserved read-only below; they are superseded by the explicitly authorized P6-D-A amendments and do not authorize execution. Preserve P6-B1/P6-C/historical artifacts, development CLOSED, former locked-test EXPOSED/unavailable, ACM MM isolation, F3/F4 blockers, UBM/Brain-OF limitations, P7-A1a `TECHNICAL_NO_GO`; **STOP after P6-D; P7 NOT AUTHORIZED.**

## P6-D Task-0 feasibility-blocked artifacts (BLOCKED before real-data execution; STOP; P7 NOT AUTHORIZED)

- `pilot/transfer/p6/p6d/P6D_FROZEN_CONFIG.json` — recovered authentic P6-B0/P6-B0-A P6-D scope/estimands/diagnostics/resource-and-verification requirements and feasibility blockers (schema `p6d-recovered-frozen-scope-v1`; status `RECOVERED_FROZEN_SCOPE_BLOCKED_FEASIBILITY_UNRESOLVED_CONTRACTS_NO_REAL_DATA_EXECUTION`; no pre-access freeze).
- `pilot/transfer/p6/p6d/P6D_SOURCE_IMPLEMENTATION_AUDIT.md` — official UBM normalization/preprocessing source audit, synthetic official-Processor parity (`4.77e-7` max abs), synthetic A6000 throughput benchmark and implementation-contract issues.
- `pilot/transfer/p6/p6d/P6D_FEASIBILITY_BLOCKER_REPORT.md` — scope-discrepancy explanation (latest P6-C P6-D analysis/documentation proposal vs restored amended P6-B0/P6-B0-A scope), exact frame/GPU/storage feasibility arithmetic, transductive multi-scan and UBM segment-contract blockers, and required researcher decisions.
- `pilot/transfer/p6/p6d/P6D_FEASIBILITY_RECEIPT.json`, `P6D_FULL_RESOURCE_LEDGER.md`, `P6D_TASK0_STATUS_RECEIPT.json` — machine-readable feasibility stop decision, synthetic-only resource accounting (CPU `0.048611`/12 core-h, A6000 GPU `0.028611`/1 GPU-h, storage ~10 KB/10 GB) and missing-due-to-blocker deliverables.
- `pilot/transfer/p6/p6d/P6D_EXTERNAL_REPLICATION_PROPOSAL.md` — `NOT ISSUED`; documents why no external protocol can be proposed before resolved P6-D feasibility/execution/replay.
- No P6-D executable production scripts, pre-access freeze, real-data caches/predictions, geometry/intervention results, independent replay receipt, scientific decision or final execution receipt were created; P6-D execution stopped before real-data access. Preserve P6-B1/P6-C/historical artifacts, development CLOSED, former locked-test EXPOSED/unavailable, ACM MM isolation, F3/F4 blockers, P7-A1a `TECHNICAL_NO_GO`; P7 NOT AUTHORIZED.

## P6-C architecture-matched random pretraining-control artifacts (COMPLETE; independently replayed PASS; STOP after P6-C)

- `pilot/transfer/p6/p6c/P6C_FROZEN_CONFIG.json` — frozen P6-C config
  (SHA-256 `8b756135af0822361abe73dd50dd14c26ed57bc33cdfa0da1755c4820c8e77b8`)
  binding P6-B0/P6-B0-A/B1 artifacts, P6-A1/P6-B1 public receipts, F1/F2
  x seeds [11,23,47,89,137] fully random downstream contract, exact
  3,840/5,760/78,720 matrix scope, separate caps, tolerances and deliverables.
- `pilot/transfer/p6/p6c/P6C_PREACCESS_FREEZE.json` — public pre-access freeze
  (SHA-256 `3e5f8d7d…`, created before real-data access) binding all P6-C code,
  Task-1 qualification/independent verification receipts, P6-B1 reuse identity
  hashes, role/exposure guards, source/seed/initialization/resource/tolerance
  contracts and cumulative pre-freeze resource baseline.
- Core public-safe modules/scripts: `p6c_common.py`, `p6c_random.py`,
  `p6c_analysis.py`, `p6c_store.py`, `p6c_setup.py`, `p6c_extract.py`,
  `p6c_cache_verify.py`, `p6c_readout_pilot.py`, `p6c_matrix_run.py`,
  `p6c_score.py`, `p6c_independent_replay.py`, `p6c_reports_build.py`,
  `p6c_closeout_verify.py`, `test_p6c.py`, `p6c_synth_qualify.py`,
  `p6c_task1_independent_verify_v1.py`/`_v2.py`.
- Versioned post-freeze repairs (original freeze-bound scripts preserved
  byte-identically; no methodology change): `p6c_extract_v2.py` (adds missing
  `import json` for summary print after all F1 outputs written),
  `p6c_cache_verify_v2.py` (same import fix; clean rerun),
  `p6c_matrix_run_v2.py` (same import fix preventively before matrix run),
  `p6c_score_v2.py` (random group-key lookup uses encoder_id variant; failed
  attempt counted), `p6c_independent_replay_v2.py` (restrict random-array
  parity check to 80 random indices; failed attempt counted),
  `p6c_closeout_verify_v2.py` (allow benign aggregate-count runtime storage
  key; failed attempt counted). Detailed in `P6C_REPAIR_RECEIPT.json`,
  `P6C_REPAIR_RECORD_ADDENDUM.md`; original Task-0/Task-1 attempt history in
  `P6C_REPAIR_RECORD.md`, `pre_repair_task1/`, `pre_repair_cache_verify/`,
  `P6C_TASK1_INDEPENDENT_VERIFICATION_ATTEMPT1_FAILED_*`,
  `P6C_INDEPENDENT_REPLAY_ATTEMPT1_FAILED_RECEIPT.json`.
- Public-safe receipts/reports/results: `P6C_INITIALIZATION_SOURCE_AUDIT.md`,
  `P6C_TASK1_QUALIFICATION_REPORT.md`/`_RECEIPT.json` (PASS 90/0),
  `P6C_TASK1_INDEPENDENT_VERIFICATION_REPORT.md`/`_RECEIPT.json` (PASS
  328/0), `P6C_EXTRACTION_REPORT.md`/`_RECEIPT.json` (10 encoders ×15 scans
  =150 caches/241,160,700 B; repeats 0), `P6C_CACHE_VERIFICATION_REPORT.md`/
  `_RECEIPT.json` (`CACHE_VERIFICATION_PASS`, 1,787/0),
  `P6C_PILOT_VERIFICATION_REPORT.md`/`_RECEIPT.json`
  (`PILOT_VERIFICATION_PASS`, 40/40 exact alphas, 80 outer/120 folds/1,640
  solves-equivalent), `P6C_MATRIX_EXECUTION_REPORT.md`/`_RECEIPT.json`
  (3,840/5,760/78,720; artifacts 1,647,329,280 B; predictions 1,846,886,400 B),
  `P6C_INDEPENDENT_REPLAY_REPORT.md`/`_RECEIPT.json`
  (`INDEPENDENT_REPLAY_PASS`, 40/40 units zero failures, 0 parity maxima,
  Arm C target rel 6.17e-16, reused 768 records/16 groups parity 0),
  `P6C_SCIENTIFIC_RESULTS.json`, `P6C_SCIENTIFIC_DECISION.md`,
  `P6C_FULL_RESOURCE_LEDGER.md`, `P6C_P6D_SCOPE_PROPOSAL.md` (NOT AUTHORIZED/
  NOT EXECUTED), `P6C_FINAL_EXECUTION_RECEIPT.json` (decision
  `P6C_FULL_COMPLETE_INDEPENDENTLY_VERIFIED`, 61 checks/0 failures, tests 5/5,
  21 deliverables, final CPU 5.316056/12 core-h, GPU 0.180510/4 GPU-h,
  storage 3,755,947,039/10 GB). Private caches/artifacts/predictions/scoring/
  replay logs remain outside Git; STOP after P6-C; P6-D/P7 NOT AUTHORIZED.

## P6-B1 full scientific execution artifacts (COMPLETE; independently replayed PASS; STOP after P6-B1)

- `pilot/transfer/p6/p6b1/P6B1_FULL_CONFIG.json` — full amended-protocol config
  (schema `p6b1-full-config-v1`, SHA-256
  `dac7aff7f8cedd6f83179c22afea812b41244ee72402c37817695ea522c25859`) binding
  P6-B0-A config/ledger/manifest, full 20,736/34,992/475,632 matrix scope,
  cumulative caps, verification tolerances and deliverables; full run complete,
  P6-C/P6-D/P7 NOT AUTHORIZED.
- `pilot/transfer/p6/p6b1/P6B1_FULL_PREACCESS_FREEZE.json` — public pre-access
  freeze (SHA-256 `9db8403e…`) binding original config/code hashes, role guard,
  source/checkpoint/environment identities and cumulative smoke baseline before
  full real access; original freeze-bound scripts preserved byte-identically.
- Full-run scripts under `pilot/transfer/p6/p6b1/`: `p6b1_full_common.py`
  (config/freeze/role/cache/resource helpers), `p6b1_full_store.py` (private
  binary shard store), `p6b1_extract_full.py` (target-free 15-scan extraction),
  `p6b1_full_run.py` (SVD-reuse production matrix driver),
  `p6b1_full_score.py` (original bound scoring script; failure attempt 1
  preserved), `p6b1_full_replay.py` (original bound replay script; preflight
  hash-key bug caught before submission and repaired in v2),
  `p6b1_full_cache_verify.py` (independent cache verification),
  `p6b1_full_pilot_verify.py` (representative larger-budget/N6/N9 verification),
  `p6b1_full_setup.py` (fresh private predeclaration/allowlist/public freeze),
  `p6b1_full_synthetic_verify.py` (190 synthetic checks),
  `p6b1_full_results_build.py` (post-replay public results JSON builder),
  `p6b1_full_reports_build.py`/`p6b1_full_reports_build_v2.py` (post-replay
  report builders), `p6b1_full_closeout_verify.py` (final closeout verifier and
  public execution receipt builder).
- Versioned implementation repairs (protocol/method unchanged; original
  freeze-bound files preserved): `p6b1_full_score_v2.py` fixes misplaced
  artifact byte-coverage completeness check after failed scoring attempt 1
  (58 s / 0.016111 core-h counted; no outputs); `p6b1_full_replay_v2.py` fixes
  replay preflight shard-receipt hash-key lookup before replay submission (no
  job/resource consumed); `p6b1_full_repair_regression_test.py` PASS 11/0;
  public `P6B1_FULL_REPAIR_RECEIPT.json` records scope unchanged.
- Public-safe outputs: `P6B1_FULL_CACHE_VERIFICATION_REPORT.md`/`_RECEIPT.json`
  (`FULL_CACHE_VERIFICATION_PASS`, 1830/0),
  `P6B1_FULL_PILOT_VERIFICATION_REPORT.md`/`_RECEIPT.json`
  (`FULL_PILOT_VERIFICATION_PASS`, 108/108 exact alphas),
  `P6B1_INDEPENDENT_REPLAY_REPORT.md`/`_RECEIPT.json`
  (`INDEPENDENT_REPLAY_PASS`, 19 check categories/0 failures),
  `P6B1_SCIENTIFIC_RESULTS.json`, `P6B1_SCIENTIFIC_DECISION.md`,
  `P6B1_FULL_EXECUTION_REPORT.md`, `P6B1_FULL_RESOURCE_LEDGER.md`,
  `P6B1_P6C_SCOPE_PROPOSAL.md` (proposal only, NOT executed),
  `P6B1_FULL_EXECUTION_RECEIPT.json` (166 checks/0 failures; decision
  `P6B1_FULL_COMPLETE_INDEPENDENTLY_VERIFIED`). Private caches/artifacts/
  predictions/targets/logs remain outside Git; public safety scan clean.

## P6-B1 production implementation, smoke gate utilities and independent verifiers

- `pilot/transfer/p6/p6b1/P6B1_FROZEN_CONFIG.json` — Tasks 0–2 smoke-only frozen
  config binding P6-B0-A config/ledger/manifest, cumulative caps, role guards,
  predeclared allocation `u1-d00-B360-N3`, aliases `smoke_1..3` and exact
  P6-B0-A smoke tolerances; full P6-B1/P6-C/P6-D/P7 NOT AUTHORIZED.
- `pilot/transfer/p6/p6b1/{p6b1_common,p6b1_data,p6b1_targets,p6b1_fitting,p6b1_extract,p6b1_extract_smoke,p6b1_readout_smoke}.py`
  — production fail-closed role/private-root guards, EEG loader reusing exact
  P6-A1 preprocessing, separate training-role target loader (never imported by
  extraction), SVD-reuse/sklearn-compatible Ridge/PCA/fixed-df nested-CV fitter
  and scoring/common-reference/decision-rule/matrix utilities, extraction and
  readout smoke job entry points; no full scientific matrix driver/launch.
- `pilot/transfer/p6/p6b1/test_p6b1.py` — 13 synthetic/contract tests PASS
  (frozen bindings, matrix counts, Ridge/SVD/PCA/fixed-df, nested selection,
  common-reference isolation, role/cache guards, amended decision boundaries,
  non-gating diagnostics).
- `pilot/transfer/p6/p6b1/p6b1_impl_independent_verify.py` — separate
  pre-real-data implementation verifier; PASS 56 checks/0 failures; writes
  `P6B1_IMPLEMENTATION_VERIFICATION_RECEIPT.json`.
- `pilot/transfer/p6/p6b1/p6b1_smoke_independent_verify.py` — separate
  real-data smoke gate verifier; independently recomputes historical parity,
  target QA, sklearn selection/PCA/Arm C/outer parity, common-reference checks,
  role guards, matrix accounting and resource projection; final PASS 662
  checks/0 failures decision `SMOKE_GATE_PASS`; writes
  `P6B1_SMOKE_GATE_RECEIPT.json` and private detailed evidence receipt.
- Public-safe P6-B1 documentation/receipts: `P6B1_PREACCESS_FREEZE.json`,
  `P6B1_SMOKE_RESULTS.json`, `P6B1_SMOKE_GATE_REPORT.md`,
  `P6B1_IMPLEMENTATION_VERIFICATION_REPORT.md`, `P6B1_RESOURCE_LEDGER.md`,
  `P6B1_NEXT_STAGE_PROPOSAL.md`; full scientific execution/P6-C/D/P7 not
  authorized; STOP after Task 2.

## P6-B0-A amendment artifacts, reference utilities, tests and independent verifier

- `pilot/transfer/p6/p6b0-amendment/P6B0A_FROZEN_CONFIG.json` — versioned
  amended config (`p6b0a-frozen-config-v1`) binding A1 decision rule, A2
  calibration removal/recalculated P6-D, A3 bridge-inclusive counts/refined
  storage/mandatory smoke gate/tolerances, A4 claim boundaries and preserved
  exact P6-B0 primary-methodology sections; unchanged P6-B0 allocation
  manifest referenced/reused byte-identically.
- `pilot/transfer/p6/p6b0-amendment/P6B0A_STATISTICAL_ANALYSIS_PLAN.md`,
  `P6B0A_RESEARCH_PLAN.md`, `P6B0A_MECHANISTIC_ANALYSIS_PLAN.md`,
  `P6B0A_RESOURCE_LEDGER.json`/`.md`, `P6B0A_P6B1_EXECUTION_PROPOSAL.md`,
  `P6B0A_AMENDMENT_RECORD.md` — versioned amended planning documents; P6-B1/
  P6-C/P6-D/P7 NOT AUTHORIZED; no execution scripts/targets created.
- `pilot/transfer/p6/p6b0-amendment/p6b0a_reference.py` — public-safe
  reference/protocol utility implementing A1 classification and labeled
  non-gating sign-flip/Holm diagnostics plus reproducible A3 resource
  arithmetic; synthetic/protocol checks only.
- `pilot/transfer/p6/p6b0-amendment/test_p6b0a.py` — 22 synthetic/contract
  tests PASS (boundary cases, preservation, calibration removal/resources,
  smoke gate, roles/claims/cross-document consistency).
- `pilot/transfer/p6/p6b0-amendment/p6b0a_independent_verify.py` — separate
  independent verifier (independent resource/boundary oracle, P6-B0/P6-B0-R
  preservation, unchanged manifest/config sections, smoke tolerances, role/
  claim/public-safety checks, fresh production tests); final PASS
  **298 checks / 0 failures**, decision `READY_FOR_P6_B1_AUTHORIZATION`
  (amendment readiness only); writes `P6B0A_VERIFICATION_RECEIPT.json`.

## P6-B0-R audit utilities, synthetic tests and independent verifier

- `pilot/transfer/p6/p6b0-review/p6b0r_audit_core.py` — public-safe synthetic-
  only audit core: correlated-null sign-flip/Holm simulations, historical
  calibration-frame overlap index fixtures, SVD-reuse/sklearn/PCA/fixed-df
  profiling/parity, bridge-inclusive matrix/resource arithmetic; no real
  signals/targets/feature extraction/fits. Outputs
  `P6B0R_SYNTHETIC_AUDIT_RESULTS.json`.
- `pilot/transfer/p6/p6b0-review/test_p6b0r.py` — 12 synthetic/contract tests;
  PASS.
- `pilot/transfer/p6/p6b0-review/p6b0r_independent_verify.py` — separate
  independent verifier (P6-B0 byte preservation, independent enumeration/
  calibration/count/storage/readout/PCA/common-reference checks, decision/
  amendments/claim/public-safety checks, fresh production tests); final PASS
  102 checks/0 failures; writes `P6B0R_VERIFICATION_RECEIPT.json`.
- P6-B0-R decision `AMENDMENT_REQUIRED`; proposed amendments A1–A4 are NOT
  APPLIED and require researcher approval. P6-B1/C/D/P7 execution scripts/
  targets are not authorized or launched.

## P6-B0 protocol, allocation and synthetic verifier utilities

- `pilot/transfer/p6/p6b0/p6b0_protocol.py` — public-safe deterministic
  protocol/allocation manifest generator for P6-B0 (AG(2,3) BIBD N3,
  complement N6, all-nine N9, full-support common-quantile contiguous segments,
  participant-disjoint 3-fold inner partitions, NumPy PCG64
  `default_rng`); `--check` verifies deterministic manifest; metadata-only,
  no real participant identifiers or payload.
- `pilot/transfer/p6/p6b0/p6b0_reference.py` — synthetic-only reference math
  for training-only StandardScaler/Ridge SVD/effective df/bisection/PCA,
  common-reference metrics, G/I sign conventions, exact sign-flip, Holm and
  bootstrap/paired-t diagnostics; no real data/fits.
- `pilot/transfer/p6/p6b0/test_p6b0.py` — 29 synthetic/contract tests
  (positive/negative/null/failure, allocation/balance/nesting/inner,
  sign-flip/Holm, Ridge/df/PCA, historical contract preservation); PASS.
- `pilot/transfer/p6/p6b0/p6b0_independent_verify.py` — independent public-safe
  verifier with separately written allocation/manifest reconstruction,
  P6-A1/P5/P3/P4B/P7-A1a hash/status preservation checks, synthetic
  metric/estimand/uncertainty/Ridge-df/PCA/failure tests, resource arithmetic,
  public-safety scan and fresh production test/manifest execution; final PASS
  130 checks/0 failures, writes `P6B0_VERIFICATION_RECEIPT.json`.
- P6-B0 is planning/readiness only (decision `READY_FOR_P6_B1`); no real
  feature extraction, fitting/scoring, GPU, payload or stage progression is
  authorized. P6-B1/C/D execution scripts/targets are not created/launched
  here.

## P7-A1a scripts and verifier note

- `pilot/transfer/p7/p7a1a/p7a1a_fetch_payload.py` — bounded allowlist-only
  OpenNeuro HTTPS downloader/checksum verifier (public-safe, reads private
  allowlist argument; no private IDs/hashes hardcoded). Executed once for
  P7-A1a acquisition PASS; do not rerun for new cohort without fresh
  authorization.
- `pilot/transfer/p7/p7a1a/p7a1a_process_pilot.py` — P7-A1a task-local MNE/
  nibabel/nilearn processor for three pilot runs (gradient AAS, resampling,
  QRS, BCG, EOG SSP, channel/bad-interval QC, sync/support, NIfTI geometry,
  private cleaned 200-Hz µV arrays, public-safe aggregate summary). Final run
  includes documented V1/V2 implementation amendments; no scientific fitting,
  model extraction or real DiMo target generation. Do not relaunch without
  fresh authorization/private payload.
- `pilot/transfer/p7/p7a1a/p7a1a_synthetic_tests.py` — deterministic
  synthetic-only fixtures for all preprocessing/spatial/DiFuMo-64 operations
  (`P7A1A_SYNTHETIC_SUMMARY.json`, 7/7 PASS under V2; synthetic only, no
  participant data).
- `pilot/transfer/p7/p7a1a/p7a1a_independent_verify.py` — independent
  public-safe verifier with optional private-root deep checks (fresh allowlist
  checksum recomputation, cleaned-array channel QC, support-mask arithmetic,
  sync/geometry/resource/decision consistency, public-safety scan); executed
  final PASS and wrote public-safe `P7A1A_VERIFICATION_RECEIPT.json`. P7-A1a
  delivered `TECHNICAL_NO_GO`; these scripts are not an authorization for
  P7-A1b or later stages.

## P7-A0 static verifier note

- `pilot/transfer/p7/p7a0/p7a0_verify.py` is a standalone public-safe static
  verifier for P7-A0 deliverables (arithmetic, required statuses, pinned
  metadata consistency, public-safety scan, artifact digests and verification
  receipt generation). It uses only committed public-safe files and performs no
  network access, payload read, model execution, fitting/scoring or GPU/Slurm
  launch. P7-A0 has no execution launcher; `P7A0_SOURCE_MANIFEST.json` and
  `P7A0_DATASET_QUALIFICATION_MATRIX.json` are planning/evidence records only,
  not authorizations.

## 1. Inventory scope and method

- Tracked-file snapshot at R0 start: **463 files** total (`5984681` bytes),
  including **196 `.py`**, **46 `.sbatch`**, **53 `.json`**, **8 `.txt`**,
  **1 project-relevant `.sh`** (inside `.agents/skills/systematic-debugging/`,
  a skill helper, not an experiment launcher), **150 `.md`**, no tracked
  `.ipynb` notebooks, plus skill/license/source/image/patch files.
- Inventory covers every tracked Python script, shell/Slurm launcher, config,
  test, JSON result/receipt, experiment documentation file and skill
  instruction. There are **no tracked notebooks**; historical visual outputs
  (`pilot/neurobolt/*.png`) are static result images only.
- Dependency tracing included Python imports (including dynamic `sys.path`
  insertion and runtime `from ... import`), subprocess/shell invocations,
  `.sbatch` body references, hardcoded/dynamic `.work/...` path prefixes,
  config/receipt bindings, seal/contract lists and historical reproduction
  commands in Markdown docs. No file is labelled unused merely because it has
  no direct Python import.
- Status terms used here: **ACTIVE** (current verified P1–P4-B0 implementation,
  shared contract, or independent verification utility); **CONTRACT-CRITICAL
  HISTORICAL** (historical script/quasi-config still sealed/referenced by
  active caches/provenance; modify/relaunch only under new authorization);
  **CLOSED TECH** (P4-B1/P4-R closed technical qualification; do not relaunch);
  **RETIRED** (tested direction retired); **HISTORICAL** (exploratory evidence/
  launcher; no current execution authorization); **INVALID** (known defective
  historical output, preserved not-for-use as evidence); **PROPOSED** (not
  authorized); **INSTRUCTION** (active or historical guidance).

## 2. Active P1–P4 scripts and shared contracts

| Area / status | Tracked files | Role and traced dependencies | Configs / receipts / results | Disposition |
|---|---|---|---|---|
| **P1 active primary** | `pilot/transfer/p1/{p1_config,p1_common,sampling,fitting,matrix_runner,verify_gates,test_p1,replay,aggregate}.py` | `p1_common` dynamically loads `pilot/transfer/t1/{core,data}.py`; `sampling`/`matrix_runner`/`replay`/`verify_gates` import local config/common; `aggregate` reads private prediction archives and `P1_RESULTS.json`; `test_p1` unittest/synthetic. No Slurm launcher (CPU). | `P1_CONFIG.json`, `P1_FROZEN_PROTOCOL.md`, `P1_SOURCE_MAP.md`, `P1_NOVELTY_AND_HISTORICAL_AUDIT.md`, `P1_READINESS_RECEIPT.json`, `P1_REPLAY_REPORT.json`, `P1_RESULTS.json/.md`, `P1_SCIENTIFIC_DECISION.md`, `P1_VERIFICATION_REPORT.md`, `P1_REPAIR_LEDGER.md` | Preserve unchanged; active primary evidence; any rerun/new fitting requires separate authorization; no modification without receipt invalidation. |
| **P2 active primary** | `pilot/transfer/p2/{p2_config,p2_common,p2_sampling,p2_fitting,p2_runner,p2_audit,p2_aggregate,p2_verify,test_p2}.py` | `p2_common` loads T1 core/data and P1 modules dynamically; audit/verify import P1 config/sampling and local modules; `p2_runner` multiprocessing CPU; no `.sbatch`. | `P2_CONFIG.json`, `P2_FROZEN_PROTOCOL.md`, `P2_SOURCE_MAP.md`, `P2_READINESS_RECEIPT.json`, `P2_AUDIT.json`, `P2_POSTVERIFY.json`, `P2_RESULTS.json/.md`, `P2_SCIENTIFIC_DECISION.md`, `P2_VERIFICATION_REPORT.md`, `P2_REPAIR_LEDGER.md` | Preserve unchanged; active primary evidence with mixed screen result; separate authorization for rerun. |
| **P3 active primary** | `pilot/transfer/p3/{p3_config,p3_common,p3_sampling,p3_fitting,p3_runner,p3_audit,p3_aggregate,p3_verify,test_p3}.py` | `p3_common` dynamically loads T1 core/data + P2 config/sampling; runner/audit CPU multiprocessing; verify compiles files with subprocess/py_compile; no `.sbatch`. | `P3_CONFIG.json`, `P3_FROZEN_PROTOCOL.md`, `P3_SOURCE_MAP.md`, `P3_P2_SAMPLING_AUDIT.md`, `P3_READINESS_RECEIPT.json`, `P3_AUDIT.json`, `P3_POSTVERIFY.json`, `P3_RESULTS.json/.md`, `P3_SCIENTIFIC_DECISION.md`, `P3_VERIFICATION_REPORT.md`, `P3_REPAIR_LEDGER.md` | Preserve unchanged; active primary evidence; no same-cohort sweep authorized. |
| **P4-B0 active primary bridge** | `pilot/transfer/p4/{p4b_common,p4b_bridge_sampling,p4b_bridge_fitting,p4b_bridge_runner,p4b_bridge_verify,p4b_bridge_aggregate,test_p4b_bridge}.py` | `p4b_common` dynamically loads `p3_common`/`p3_config` (and through them T1/P0 contract); runner/verify import P3 sampling/fitting; `test_p4b_bridge` imports `pilot/protocol.py`; CPU only, no `.sbatch`. Readiness receipt binds code/config/reused hashes including `pilot/protocol.py`. | `P4B_CONFIG.json`, `P4B_PROTOCOL_AMENDMENT_V1.md`, `P4B_SOURCE_AUDIT.md`, `P4B_STATISTICAL_AMENDMENT.md`, `P4B_BRIDGE_READINESS_RECEIPT.json`, `P4B_BRIDGE_EXECUTION_RECEIPT.json`, `P4B_BRIDGE_POSTVERIFY.json`, `P4B_BRIDGE_RESULTS.json/.md`, `P4B_VERIFICATION_REPORT.md`, `P4B_REPAIR_LEDGER.md`, `P4B_RESOURCE_LEDGER.json` | Preserve unchanged; active primary bridge evidence; no new Ridge sweep/execution authorized. |
| **P4-A proposed/historical prep** | `pilot/transfer/p4/p4_verify_prep.py` | Synthetic-only P4-A preparation verifier; reads P4-A proposed config/docs/closeout evidence; no active runtime dependency. | `P4_DATASET_QUALIFICATION.md`, `P4_SOURCE_MAP.md`, `P4_PROPOSED_PROTOCOL.md`, `P4_PROPOSED_CONFIG.json`, `P4_STATISTICAL_ANALYSIS_PLAN.md`, `P4_RESOURCE_AND_ACQUISITION_PLAN.md`, `P4_PREPARATION_VERIFICATION.md`, `P4_SCIENTIFIC_DECISION.md`, `P4_P3_CLOSEOUT_AUDIT.md` | Historical proposal verification; preserve; P4-A proposal docs not authority for new execution. |
| **P4-B1 closed technical qualification** | `pilot/transfer/p4/{p4b_b1_verify,p4b_acquire,p4b_qualify}.py` | `p4b_b1_verify` reads private allowlist/HEAD revalidation/isolated env/atlas/checkpoints and writes readiness receipt; `p4b_acquire` network downloader (would transfer NATVIEW objects); `p4b_qualify` reads private raw metadata/events and writes receipt. None imported by active P1–P4-B0 runtime. | `P4B_B1_ENVIRONMENT_ATLAS_PIN.md`, `P4B_ACQUISITION_READINESS_RECEIPT.json`, `P4B_ACQUISITION_RECEIPT.json`, `P4B_B1_QUALIFICATION_RECEIPT.json`, `P4B_TECHNICAL_QUALIFICATION_REPORT.md` | **CLOSED TECH; do not relaunch**, especially `p4b_acquire.py`/`p4b_b1_verify.py`; preserve original receipts and private data. |
| **P4-R closed independent audit** | `pilot/transfer/p4/recovery/{p4r_qualify,test_p4r_qualify}.py` | Independent CPU metadata/header/event/hash audit; reads private manifest/raw headers only, writes private diagnostics/public aggregate; 11 synthetic unittest fixtures; no network/GPU/feature extraction. | `P4R_IMPLEMENTATION_AUDIT.md`, `P4R_SOURCE_MAP.md`, `P4R_MONTAGE_FEASIBILITY.md`, `P4R_TEMPORAL_SUPPORT_FEASIBILITY.md`, `P4R_JOINT_ELIGIBILITY.json`, `P4R_VERIFICATION_REPORT.md`, `P4R_REPAIR_LEDGER.md`, `P4R_PROPOSED_PROTOCOL.md`, `P4R_SCIENTIFIC_DECISION.md` | **CLOSED TECH; preserve**; lightweight synthetic reference utility only; no revised execution. |
| **P4-S0 closed metadata/source qualification** | `pilot/transfer/p4/alternative/p4s0_verify.py` | Standard-library static verifier for P4-S0 deliverables (required files, internal links, allowlist arithmetic constants, privacy/signed-URL scan, authorization stop record); no network, dataset access, extraction/fitting/scoring. Ad hoc metadata inspection was read-only; no acquisition script created. | `P4S0_DATASET_QUALIFICATION.md`, `P4S0_SOURCE_MAP.md`, `P4S0_INDEPENDENCE_AUDIT.md`, `P4S0_MINIMAL_ACQUISITION_PLAN.md`, `P4S0_PROPOSED_PROTOCOL.md`, `P4S0_RESOURCE_PLAN.md`, `P4S0_VERIFICATION_REPORT.md`, `P4S0_SCIENTIFIC_DECISION.md` | **CLOSED TECH; NO-GO; preserve**; lightweight static verification only; no acquisition/execution. P5-A records verifier limitation (documentation consistency/hardcoded arithmetic only). |
| **P5-A closed confirmatory strategy/read-only audit** | `pilot/transfer/p5/p5a_verify.py` | Standard-library static verifier for P5-A deliverables (required files, internal links, exact-test/resource arithmetic constants, privacy/signed-URL scan, P5-A complete/stop and P4-S0 NO-GO preservation); no network, locked/development data access, extraction/fitting/scoring. No execution script created. | `P5A_VALIDATION_STRATEGY.md`, `P5A_LOCKED_TEST_EXPOSURE_AUDIT.md`, `P5A_PROPOSED_INTERNAL_PROTOCOL.md`, `P5A_STATISTICAL_ANALYSIS_PLAN.md`, `P5A_EXTERNAL_ROLE_FEASIBILITY.md`, `P5A_RESOURCE_PLAN.md`, `P5A_VERIFICATION_REPORT.md`, `P5A_SCIENTIFIC_DECISION.md` | **CLOSED PREP; STOP after P5-A; P5-B proposed not authorized**; static verification only; no execution. |
| **P5-B0 completed training-only implementation/freeze** | `pilot/transfer/p5/{p5b0_config,p5b0_guard,p5b0_common,p5b0_sampling,p5b0_fitting,p5b0_statistics,p5b0_verify,p5b0_stage_a_training,p5b0_stage_b_independent_verify,p5b0_stage_c_test_qualification,p5b0_stage_d_prediction,p5b0_stage_e_scoring}.py`, `test_p5b0.py` | Dedicated P5 role guard/loader wraps verified `t1/data.py` for training-only caches; Stage A uses frozen config/sampling/fitting and writes private artifacts/public aggregate receipt; Stage B is a standalone independent loader/allocation/inner/df + sklearn Ridge verifier; future Stage C/D/E are synthetic-fixture-tested only and fail closed without valid P5-B1 authorization/readiness/private allowlist; no locked-test/development access, GPU, transfer, checkpoints or neural training. Protocol binding config/eval-proposal docs; current readiness hash `67a88193…`; final private run `run_04` only under `.work/runs/p5b0-confirmatory/`. Evaluation files superseded/updated by P5-B0-R; original receipts preserved. | `P5B0_CONFIG.json`, `P5B0_EVALUATION_CONFIG.json`, `P5B0_SOURCE_AUDIT.md`, `P5B0_FROZEN_PROTOCOL.md`, `P5B0_TRAINING_EXECUTION_RECEIPT.json`, `P5B0_IMPLEMENTATION_VERIFICATION.md`, `P5B0_INDEPENDENT_REFIT_REPORT.md`, `P5B0_RESOURCE_LEDGER.md`, `P5B0_EVALUATION_FREEZE.md`, `P5B0_SCIENTIFIC_DECISION.md` | **COMPLETE; STOP after P5-B0**; future C/D/E production fail-closed; P5-B1 not authorized/executed; preserve failed/superseded private attempts and all prior receipts. |
| **P5-B0-R completed evaluation implementation audit/repair** | `pilot/transfer/p5/{p5b0_guard,p5b0_statistics,p5b0_stage_c_test_qualification,p5b0_stage_d_prediction,p5b0_stage_e_scoring,p5b0r_provenance,p5b1_production_loader}.py`, `test_p5b0.py`, `test_p5b0r.py` | Bounded evaluation repair only; accepted P5-B0 training code/artifacts unchanged; dedicated production loader/checksum/pinned-source path (EEG-only Stage C), accepted `run_04` actual provenance resolver/mandatory artifact hashes (target-free Stage D), prediction-freeze token/trace + target source checksum-before-decode target QA + exclusive private one-shot state + full SAP secondary/descriptive metrics (Stage E); original code/config hashes preserved separately; no real locked/development access, GPU, transfer/checkpoints/training or scientific outcome scoring. | `P5B0R_EVALUATION_CONFIG.json`, `P5B0R_EVALUATION_CODE_HASHES.json`, `P5B0R_IMPLEMENTATION_AUDIT.md`, `P5B0R_REPAIR_LEDGER.md`, `P5B0R_PRODUCTION_SOURCE_MAP.md`, `P5B0R_ISOLATION_VERIFICATION.md`, `P5B0R_REGRESSION_REPORT.md`, `P5B0R_READINESS_DECISION.md` | **COMPLETE; STOP after P5-B0-R**; production P5-B1 fail-closed/not authorized; preserve original receipts/artifacts; remaining blockers in readiness decision. |
| **P5-B0-Q completed bounded real training-only production fidelity qualification** | `pilot/transfer/p5/{p5b0q_qualification,p5b0q_parity,p5b0_guard,p5b0r_provenance,p5b1_production_loader,p5b0_stage_e_scoring}.py`, `p5b0q_gpu_extract.sbatch`, `test_p5b0q.py`, `test_p5b0r.py` | Separate training-only qualification entry point reusing production extraction/target primitives; real EEGLAB parser/reference comparison on 3 frozen metadata-only selected training scans; one isolated A6000 historical CUDA-autocast fp16 batch-16 extraction; exact feature/per-dim prediction parity (768 frozen configs, numerical only), training-only 15-target parser/QA without token creation and 192-allocation frozen budget-local reference archive; superseding production config/loader/guard preserve legacy CPU path and refuse production CPU fallback; no locked-test/development access, scientific scoring, transfer/checkpoints/training or production P5-B1 files. | `P5B0Q_HISTORICAL_FEATURE_AUDIT.md/.json`, `P5B0Q_PRE_EXECUTION_FREEZE.md`, `P5B0Q_REAL_PARSER_VERIFICATION.md`, `P5B0Q_FEATURE_PARITY_REPORT.md`, `P5B0Q_PREDICTION_PARITY_REPORT.md`, `P5B0Q_TARGET_AND_REFERENCE_VERIFICATION.md`, `P5B0Q_RESOURCE_LEDGER.md`, `P5B0Q_FINAL_READINESS_DECISION.md`, `P5B0Q_CONFIG.json`, `P5B0Q_EVALUATION_CONFIG.json`, `P5B0Q_VERIFICATION_RECEIPT.json`, `P5B0Q_FEATURE_PARITY_PER_DIMENSION.json`, `P5B0Q_EVALUATION_CODE_HASHES.json` | **COMPLETE; STOP after P5-B0-Q**; qualification PASS/GO recommendation for separate P5-B1 authorization review; production P5-B1 fail-closed/not authorized; preserve historical P5-B0/P5-B0-R configs/receipts/artifacts; do not rerun automatically. |
| **P5-B1 completed bounded one-shot locked-test internal confirmation + independent verification** | `pilot/transfer/p5/{p5b0_guard,p5b0r_provenance,p5b1_production_loader,p5b0_stage_c_test_qualification,p5b0_stage_d_prediction,p5b0_stage_e_scoring,p5b0_statistics}.py` + private execution/verifier drivers (owner-only, not committed) | Frozen production evaluation config/thresholds/statistical functions executed stages C/D/E under verified private v2 authorization/readiness/allowlist chain and one-shot state; locked-test partition EXPOSED once target access occurred; pre-access readiness and both reviewer observations resolved without changing frozen config/code; independent read-only prediction and final verification replay checked coverage/metrics/aggregations/interactions/exact sign-flip/bootstrap/classification with 0 errors within pre-frozen 1e-12 tolerance; no external/rescue/additional locked-test analysis/new checkpoints/refits/neural training/development payload access. | `P5B1_PRE_ACCESS_READINESS.md`, `P5B1_EXECUTION_REPORT.md`, `P5B1_TECHNICAL_QA_REPORT.md`, `P5B1_PREDICTION_FREEZE_RECEIPT.json`, `P5B1_RESULTS.md`, `P5B1_RESULTS.json`, `P5B1_INDEPENDENT_VERIFICATION_REPORT.md`, `P5B1_RESOURCE_LEDGER.md`, `P5B1_SCIENTIFIC_DECISION.md`, `P5B1_EXPOSURE_AND_CLOSEOUT_RECORD.md`, `P5B1_VERIFICATION_RECEIPT.json` | **COMPLETE; STOP after P5-B1**; frozen classification `INTERNAL_HELD_OUT_DIRECTIONAL_CONFIRMATION_BOUNDED`; locked-test partition EXPOSED/not untouched; one-shot state consumed; preserve private receipts/failed attempts/state; do not rerun/extend automatically. |

| **P6-A0 completed source qualification and research expansion planning** | `pilot/transfer/p6/p6a0_verify.py` (standard-library static verifier); no execution/extraction/adapter/launcher script created | Read-only source/literature/Hub/GitHub/ACCRE metadata and lightweight local verification for P6-A0; all ten external observations reconciled against P5-B1/P4-B0 results and accepted training-only aggregate fit-manifest counts; literature and model source matrix incl. revisions/checkpoint metadata/license/overlap classifications; harmonization, conventional baseline, random control, readout, mechanistic, resource and next-stage proposals under `pilot/transfer/p6/`. Zero dataset payload, checkpoint downloads, GPU/Slurm jobs, scientific fitting/scoring, development/exposed-test access, shared-environment changes or ACM MM changes; static verifier is documentation consistency checker, not runtime/source truth oracle. | `pilot/transfer/p6/P6A0_*.md` (12 reports), `P6A0_SOURCE_MANIFEST.json`, `P6A0_MODEL_QUALIFICATION_MATRIX.json`, `P6A0_VERIFICATION_REPORT.md`, `P6A0_VERIFICATION_RECEIPT.json`, `p6a0_verify.py` | **COMPLETE; STOP after P6-A0**; source-level feasibility only (no new runtime qualification); P6-A1 proposed scope/caps **not authorized**; preserve historical P5/P4/P3/P2/P1 files and exposed/closed boundaries. |
| **P6-A1 completed bounded foundation-model runtime qualification (technical only)** | `pilot/transfer/p6/p6a1/p6a1_{common,data,conventional,pooling,historical_support,cbramod,labram,ubm,brainof,qualify_conventional,qualify_essential_gpu,qualify_ubm,qualify_brainof,independent_verify}.py`, `test_p6a1.py`; private Slurm drivers under task-private P6-A1 root (not committed) | Frozen config v4/protocol v4 bound; conventional C1/C2 CPU qualification, official-source/checkpoint F1 CBraMod/F2 LaBraM/M1 UBM/M2 Brain-OF runtime qualification on 3 authorized training-role scans/EEG-only; independent verifier executes direct official-source model/checkpoint parity, UBM precision amendment audit/source/A6000 reconciliation, Brain-OF router diagnostic-buffer/inference-invariance tests, historical support/conventional/pooling references, receipt integrity, authorized-role boundaries, resources and public safety; no BOLD target decode, scientific fitting/scoring, neural training, full-cohort extraction, five-seed execution, development/exposed-test access, new payload, ACM MM change or shared-env edit. | `pilot/transfer/p6/p6a1/P6A1_*` (17 required deliverables + independent/public receipts), `P6A1_SOURCE_CHECKPOINT_LEDGER.json`, `P6A1_QUALIFICATION_MATRIX.json`, `P6A1_RESOURCE_LEDGER.md`, `P6A1_VERIFICATION_RECEIPT.json`, `P6A1_INDEPENDENT_VERIFICATION_RECEIPT.json` | **COMPLETE; technical qualification only; independent verification PASS 797/0; STOP after P6-A1**; C1/C2/F1/F2/M1/M2 independently accepted; F3 EEGPT `CONDITIONAL_TECHNICAL_GATE_FAILED` (Figshare provenance/license), F4 REVE `CONDITIONAL_TECHNICAL_GATE_FAILED` (`BLOCKED_PENDING_LICENSE_ACCEPTANCE`); P6-A1b/P6-B0/B1/C/D/P7 **not authorized**; private envs/checkpoints/receipts/features not committed/not to be modified. |

## 3. Shared contracts / historical scripts still required by active experiments

| Tracked files | Status | Why still required / traced dependency | Disposition |
|---|---|---|---|
| `pilot/transfer/t1/core.py`, `pilot/transfer/t1/data.py`, `pilot/transfer/t1/archive.py` | **ACTIVE shared runtime dependency** (T1-E evidence itself RETIRED) | P1/P2/P3/P4-B0 dynamically load `t1/core.py` + `t1/data.py` via `p1_common`/`p2_common`/`p3_common`/`p4b_common` for common NMSE/Ridge/DF/role/cache contracts. `data.py` inserts `pilot/p0` on `sys.path`, dynamically imports `pilot/p0/feature_registry.py`, validates sealed P0 manifest/seal and feature hashes under private `.work/runs/`. | Preserve byte-identical; changes invalidate active receipts/results. T1-E execute scripts are retired. |
| `pilot/protocol.py` | **ACTIVE shared contract** | Defines sealed allowed-scan windows/frame indices/`windows()`; imported by `test_p4b_bridge.py`, P0/F0 historical extractors and scale seals; `pilot/protocol.py` hash is bound in `P4B_BRIDGE_READINESS_RECEIPT.json`. | Preserve byte-identical; no edits without fresh receipt. |
| `pilot/p0/config.json`, `guard.py`, `metrics.py`, `feature_registry.py`, `run_baselines.py`, `verify_results.py`, `seal_correction_v9.py`, `extract_cbramod_missing.py`, `dataset_qa.py`, `test_*.py` | **CONTRACT-CRITICAL HISTORICAL / partially active dynamic dependency** | `p0_contract.py` seals this closure; `t1/data.py` dynamically imports `feature_registry.resolve_cbramod_feature`; `data.py` validates baseline-code-seal-v9 and manifest/source/cache hashes; historical commands use these scripts but full P0 refit is not an active task. | Preserve byte-identical; do not modify/relaunch P0 fitting without separate authorization and fresh receipts. |
| `pilot/extract.py`, `pilot/stage_c/audit.py`, `pilot/stage_c/features.py`, `pilot/stage_d/tokens.py`, `pilot/stage_d/*replay/test*`, `pilot/icme/extract_frozen.py`, `pilot/cbramod/model.py`, `pilot/transfer/d1/{common,cache,classical}.py` | **CONTRACT-CRITICAL HISTORICAL** | Define exact verified P0/P3 feature/target/resampling/centering/channel/pooling contracts referenced in `P4B_SOURCE_AUDIT.md`; `pilot/p0/feature_registry.py` and P0/F0 audit contracts/seals bind `pilot/extract.py`, `pilot/icme/extract_frozen.py`, `pilot/stage_d` and `pilot/cbramod/model.py`; P0 role manifest / cache loader requires matching contract semantics. Not imported by P1–P3 except `pilot/protocol.py` via test. | Preserve byte-identical; these are contract references, **not** launchable baselines without new authorization; historical orchestration scripts remain historical. |
| `pilot/transfer/t1/{execute_real,runner,profile_resources,verify_archive,test_core,test_t1r}.py`, `pilot/transfer/t1/*.sbatch` | **RETIRED method / historical launcher** (shared core/data/archive remain active) | T1-E retired direction; `t1_execute.sbatch` references private authorization `.work/authorizations/t1-e.json`, config/readiness receipt and `execute_real.py`; `env_probe.sbatch` CPU environment probe. No active authorization to run T1-E. | Preserve; do not launch; T1-E artifacts retained as retired evidence. |

## 4. Independent verification, replay and test utilities

| Group | Tracked files | Status / dependency | Disposition |
|---|---|---|---|
| Active P1/P2/P3/P4-B0 verification | `pilot/transfer/p1/{replay,verify_gates,test_p1}.py`; `pilot/transfer/p2/{p2_audit,p2_verify,test_p2}.py`; `pilot/transfer/p3/{p3_audit,p3_verify,test_p3}.py`; `pilot/transfer/p4/{p4b_bridge_verify,test_p4b_bridge}.py` | Active independent replay/postverify/test utilities; depend on local config/sampling/fitting and verified caches; no new fitting beyond replay/refit verification. | Preserve unchanged; expensive suites not authorized during R0; future verification needs appropriate scope/receipts. |
| P4-R synthetic regression | `pilot/transfer/p4/recovery/test_p4r_qualify.py` (+ `p4r_qualify.py`) | Closed technical audit; pure synthetic CPU fixtures plus audit implementation; public-safe; 11 tests verified in P4-R. | Preserve; lightweight static inspection allowed; no new experiment. |
| P6-A1 independent verifier / synthetic suite | `pilot/transfer/p6/p6a1/{p6a1_independent_verify.py,test_p6a1.py}` | Closed technical qualification; independent verifier (separate references, direct official-source model/checkpoint loading in isolated envs, targeted A6000 UBM precision evidence audit, Brain-OF state/telemetry tests, private receipt/resource/role/public-safety checks) executed PASS 797 checks / 0 failures; `test_p6a1.py` 13/13 synthetic/contract tests PASS; no production launcher/extraction/fitting/scoring; writes public-safe receipts only after checks pass. | Preserve and do not rerun without new authorization; independent verifier is technical qualification gate, not scientific BOLD utility oracle; P6-B0/P6-B1/P6-C/P6-D/P7 not authorized. |
| Historical P0/F0 audit/replay | `pilot/audit/{core,inventory,execute_f0_audit,p0_contract,f02_contract,create_p0_receipt,prepare_f02_receipt,labram_parity,test_core,test_f02_contract,test_labram_parity}.py`, `pilot/audit/evidence/*`, `pilot/p0/{verify_*,replay_history,replay_cbramod_consistency,test_*}.py`, `pilot/stage_d/f02_labram_replay.py` + tests, `pilot/transfer/d0_diagnosis/{t1_regularization_audit,verify_d0_diagnostics}.py` | Historical verification/provenance utilities tied to F0/P0/D0 results and seals; `pilot/audit/` imported by contract scripts, not by active P1–P4-B0 fitting; `p4_verify_prep.py` reads P4-A evidence only. | Preserve; historical evidence only; do not launch GPU/refit/replay jobs without authorization. |

## 5. Launchers (all 47 tracked `.sbatch` files)

All tracked Slurm launchers are historical/closed; none belongs to active
P1–P4-B0/P4-R execution (those stages were CPU-only or historical local runs).
Each references private `.work/env/local.sh` or `.work/runs/...` paths and/or
specific scripts/configs; per R0 they must not be launched without separate
authorization. P6-A1 used task-private scheduler-compliant drivers under the
owner-only P6-A1 qualification root (not committed/tracked); all are closed,
no further GPU/Slurm job is authorized, and they must not be launched without
separate new authorization and fresh receipts.

| Directory | Files | Traced references / status / disposition |
|---|---|---|
| `pilot/` (4) | `extract.sbatch`, `evaluate.sbatch`, `views.sbatch`, `round2.sbatch` | Early Stage C/D extraction/evaluation/views/round2 scripts via `.work/env/local.sh`; **HISTORICAL obsolete launchers**, preserve only. |
| `pilot/icme/` (1) | `job.sbatch` | References `.work/env/local.sh`, `.work/runs/icme-pilot-v1/local.sh`, historical task; **HISTORICAL**, do not launch. |
| `pilot/stage_c/` (1) | `job.sbatch` | References `.work/env/local.sh` and historical task; **HISTORICAL**, do not launch. |
| `pilot/stage_d/` (2) | `job.sbatch`, `f02_labram_replay.sbatch` | Historical Stage D/replay via `.work/env/local.sh` / source root paths; **HISTORICAL**, preserve. |
| `pilot/transfer/p5/` (1) | `p5b0q_gpu_extract.sbatch` | Bounded P5-B0-Q training-only extraction launcher used once for successful isolated NVIDIA RTX A6000 job `15449326` (66 s, 1 CPU/1 GPU, walltime limit 00:10:00) on the 3 frozen training scans; **CLOSED/P5-B0-Q COMPLETE**, preserve; do not rerun without separate authorization. |
| `pilot/cbramod/` (10) | `extract_random.sbatch`, `extract_random_dev.sbatch`, `integration.sbatch`, `invariance.sbatch`, `preflight.sbatch`, `random_overfit.sbatch`, `score_random.sbatch`, `select_random.sbatch`, `supervised.sbatch`, `train.sbatch` | Historical CBraMod C0–C4/bridge scripts reference `.work/env/local.sh`, `.work/runs/icme-pilot-v1/local.sh`, local `pilot/cbramod/*.py`; **HISTORICAL**, do not launch. |
| `pilot/neurobolt/` (10) | `evaluate.sbatch`, `evaluate_scaling.sbatch`, `preflight.sbatch`, `select.sbatch`, `select_scaling.sbatch`, `train.sbatch`, `train_scaling.sbatch`, `verify.sbatch`, `verify_scaling.sbatch`, `verify_scaling_features.sbatch` | Historical NeuroBOLT bridge/scaling F1/F0 scripts reference `.work/env/local.sh`, `.work/working/NeuroBOLT/main.py`, launch_gate, private manifests; **HISTORICAL/BLOCKED**, do not launch. |
| `pilot/unebolt/` (9) | `batch_preflight.sbatch`, `calibration_overfit.sbatch`, `evaluate_native.sbatch`, `extract_cbramod.sbatch`, `preflight.sbatch`, `refit.sbatch`, `select.sbatch`, `train.sbatch`, `verify_data.sbatch` | Historical UnEBOLT bridge/scaling scripts reference `.work/env/local.sh`, `.work/working/UnEBOLT/main.py`, private manifests/checkpoints; **HISTORICAL**, do not launch. |
| `pilot/p0/` (2) | `extract_cbramod_missing.sbatch`, `replay_cbramod_consistency.sbatch` | Historical P0 cache/replay scripts via `.work/env/local.sh`, `.work/runs/icme-pilot-v1/local.sh`; P0 outputs sealed/corrected; **CONTRACT-CRITICAL HISTORICAL**, do not launch absent new authorization. |
| `pilot/audit/` (1) | `labram_parity_cuda.sbatch` | Historical F0.1 A6000 parity diagnostic referencing private root/split/extractor; **HISTORICAL**, preserve. |
| `pilot/transfer/d1/` (4) | `run_fidelity.sbatch`, `run_neural_arm.sbatch`, `run_tokens.sbatch`, `run_u1.sbatch` | Historical D1 supervised diagnosis jobs referencing `ROOT/.work/env/local.sh`, `WT/pilot/transfer/d1/*.py`; D1 exploratory/incomplete; **HISTORICAL/DEFERRED**, do not launch. |
| `pilot/transfer/t1/` (2) | `t1_execute.sbatch`, `env_probe.sbatch` | T1-E retired execution launcher references `.work/authorizations/t1-e.json`, `TRANSFER_T1_CONFIG.json`, `TRANSFER_T1_READINESS_RECEIPT.json`, `execute_real.py`; `env_probe.sbatch` environment probe. **RETIRED**, do not launch. |

## 6. Configs, receipts, results and tests inventory

| Registry group | Tracked paths | Status / role | Disposition |
|---|---|---|---|
| P1 active configs/receipts/results | `pilot/transfer/p1/{P1_CONFIG.json,P1_READINESS_RECEIPT.json,P1_REPLAY_REPORT.json,P1_RESULTS.json}` | Active primary evidence | Preserve byte-identical; verify/replay provenance. |
| P2 active configs/receipts/results | `pilot/transfer/p2/{P2_CONFIG.json,P2_READINESS_RECEIPT.json,P2_AUDIT.json,P2_POSTVERIFY.json,P2_RESULTS.json}` | Active primary evidence (mixed result) | Preserve byte-identical. |
| P3 active configs/receipts/results | `pilot/transfer/p3/{P3_CONFIG.json,P3_READINESS_RECEIPT.json,P3_AUDIT.json,P3_POSTVERIFY.json,P3_RESULTS.json}` | Active primary evidence | Preserve byte-identical. |
| P4-B0 active bridge configs/receipts/results | `pilot/transfer/p4/{P4B_CONFIG.json,P4B_BRIDGE_READINESS_RECEIPT.json,P4B_BRIDGE_EXECUTION_RECEIPT.json,P4B_BRIDGE_POSTVERIFY.json,P4B_BRIDGE_RESULTS.json,P4B_RESOURCE_LEDGER.json}` | Active primary bridge evidence; ledger also records P4-B1/P4-R resources | Preserve historical fields; any future update additive/verified. |
| P4-A/P4-B1/P4-R closed receipts/configs | `pilot/transfer/p4/{P4_PROPOSED_CONFIG.json,P4B_ACQUISITION_READINESS_RECEIPT.json,P4B_ACQUISITION_RECEIPT.json,P4B_B1_QUALIFICATION_RECEIPT.json}`, `pilot/transfer/p4/recovery/P4R_JOINT_ELIGIBILITY.json` | P4-A proposed; P4-B1 blocked; P4-R audit aggregate | Preserve byte-identical; public aggregate only; no relaunch. |
| P4-S0 closed metadata/source documentation | `pilot/transfer/p4/alternative/P4S0_*.md`, `p4s0_verify.py` | Metadata/source qualification only; decision `NO-GO`; no acquisition/execution | Preserve; static verification only; do not infer acquisition/execution authorization. |
| P5-A closed strategy/audit documentation | `pilot/transfer/p5/P5A_*.md`, `p5a_verify.py` | Confirmatory validation strategy/protocol audit only; P5-B proposed not authorized; no data access/execution | Preserve; static verification only; stop after P5-A awaiting separate P5-B authorization. |
| P5-B0-R/P5-B0-Q/P5-B1 completed evaluation/qualification/confirmation configs/receipts | `pilot/transfer/p5/P5B0R_*.md/.json`, `pilot/transfer/p5/P5B0Q_*`, `pilot/transfer/p5/P5B1_*` documents/results/receipts | P5-B0-R evaluation repair; P5-B0-Q bounded training-only qualification PASS with superseding `P5B0Q_EVALUATION_CONFIG.json` (SHA-256 `20a6c884…0010b8`); P5-B1 bounded one-shot locked-test internal confirmation executed once and independently verified (`INTERNAL_HELD_OUT_DIRECTIONAL_CONFIRMATION_BOUNDED`; locked-test partition EXPOSED) | Preserve verified public-safe configs/receipts/docs/results; one-shot state consumed; do not rerun P5-B1/Stage E or extend analyses; locked-test partition is EXPOSED, not untouched. |
| P6-A1 closed technical qualification configs/receipts/reports | `pilot/transfer/p6/p6a1/P6A1_*.md`, `P6A1_QUALIFICATION_CONFIG.json` (v4), `P6A1_QUALIFICATION_PROTOCOL.md` (v4), `P6A1_SOURCE_CHECKPOINT_LEDGER.json`, `P6A1_QUALIFICATION_MATRIX.json`, `P6A1_VERIFICATION_RECEIPT.json`, `P6A1_INDEPENDENT_VERIFICATION_RECEIPT.json`, adapters/tests/verifier `.py` | Bounded technical source/implementation/runtime qualification only; frozen v4 hashes; independent verifier PASS 797/0; runtime-qualified C1/C2/F1/F2/M1/M2; F3/F4 conditional technical gate failures (not negative scientific results); no scientific BOLD outcome | Preserve public-safe artifacts and receipts; no private participant/scan IDs/feature hashes/checkpoints/raw data; do not alter frozen v4 config/protocol or rerun accepted jobs without new authorization/fresh receipts; STOP after P6-A1. |
| T1-E retired configs/receipts | `pilot/transfer/{TRANSFER_T1_CONFIG.json,TRANSFER_T1_READINESS_RECEIPT.json,TRANSFER_T1_READINESS_RECEIPT_NOGO_T1R.json,TRANSFER_T1_SYNTHETIC_RECEIPT.json,TRANSFER_T1_EXECUTION_RECEIPT.json}`, `pilot/transfer/TRANSFER_SOURCE_MANIFEST.json` | Retired tested method evidence | Preserve; historical scripts/reproduction commands must not execute. |
| D1/D0 historical configs/manifests | `pilot/transfer/d1/{D1_CONFIG.json,D1_READINESS_RECEIPT.json,D1_*md}`, `pilot/transfer/DIAGNOSIS_SOURCE_MANIFEST.json` | Historical exploratory/inconclusive | Preserve; no D1/D2 continuation. |
| P0/F0/F1a historical configs/results | `pilot/p0/config.json`, `pilot/p0/results/*.json`, `pilot/audit/model_contracts.json`, `pilot/audit/evidence/*`, `pilot/cbramod/results/*.json`, `pilot/f1a/*`, `skills-lock.json`, `.agents/licenses/*`, `.agents/README.md` | P0/F0 supporting provenance; historical bridge/blocked outputs; skills licenses | Preserve; `pilot/p0/results/primary-cohort.json` is invalidated v1 (not evidence); corrected v2 active dependency. |
| Test/static verification files | All `test_*.py` under `pilot/audit`, `pilot/cbramod`, `pilot/icme`, `pilot/neurobolt`, `pilot/p0`, `pilot/stage_c`, `pilot/stage_d`, `pilot/unebolt`, `pilot/transfer/{d1,p1,p2,p3,p4,t1}`, `pilot/transfer/p4/recovery`, `pilot/transfer/d0_diagnosis/verify_*`; plus P4-S0 static verifier `pilot/transfer/p4/alternative/p4s0_verify.py`, P5-A static verifier `pilot/transfer/p5/p5a_verify.py`, P5-B0 verifier/tests `pilot/transfer/p5/{p5b0_verify.py,test_p5b0.py}`, P5-B0-R tests `pilot/transfer/p5/test_p5b0r.py`, and P5-B0-Q tests `pilot/transfer/p5/test_p5b0q.py` | Mixed: P1/P2/P3/P4-B0 active verification; P5-B0 completed synthetic/training-only readiness verifier; P5-B0-R completed synthetic-only adversarial C/D/E tests; P5-B0-Q completed 27-test combined suite (8 P5-B0 + 15 P5-B0-R + 4 new P5-B0-Q, 61.829 s PASS) including fail-closed production config/archive/code-hash checks, legacy CPU preservation and read-only real 768-artifact/archive verification; no real locked/development access or scientific scoring; P4-R closed audit fixtures; P4-S0/P5-A closed static verifiers; others historical; no pytest config/unittest discovery file tracked; tests import local modules via sys.path | Preserve; no expensive suite authorized routinely; P5-B0-Q production C/D/E synthetic fail-closed without separate P5-B1 authorization/readiness/allowlist; individual tests/static verifiers are not launchers and do not authorize P5-B1. |
| Historical data/requirements text | `pilot/neurobolt/environment-freeze.txt`, `pilot/f1a/environment-recovery-constraints.txt`, `pilot/f1a/environment-prefix-provenance.json`, `pilot/icme/supervised-requirements.txt`, `pilot/unebolt/requirements*.txt`, `pilot/audit/F0_TEST_LOG.txt` | Historical dependency/evidence records | Preserve as provenance; not current environment instructions. |

## 7. Experiment documentation and conflicting/obsolete instructions

- **Active authoritative navigation (R0):** `README.md`, `PROJECT_SCOPE.md`,
  `CURRENT_STAGE.md`, `AGENTS.md`, `MEMORY.md`, `docs/CROSS_PROJECT_BOUNDARY.md`,
  `docs/RESEARCH_HISTORY.md`, `docs/EVIDENCE_REGISTRY.md`,
  `docs/SCRIPT_REGISTRY.md`, `docs/LEGACY_INDEX.md`,
  `docs/R0_VERIFICATION_REPORT.md`, `pilot/SELF_AUDIT_PROTOCOL.md` (mandatory
  audit/skill contract), `pilot/BASELINE_FIDELITY_GATE.md` (mandatory
  source-fidelity/evaluation-isolation gate; historical stage status lines in
  it must be read together with `CURRENT_STAGE.md`), `pilot/transfer/
  TRANSFER_PROGRESS.md` (chronological recovery log), and active P1–P4
  verified reports/receipts linked in EVIDENCE_REGISTRY.
- **Historical instruction documents labelled/superseded:** `FAST_TRACK.md`
  (old Platonic pilot checklist; historical banner added, original preserved
  in `docs/history/FAST_TRACK_PRE_R0.md`), `PROJECT_PLAN.md` (old ACM MM main-
  track roadmap), `pilot/BASELINE_FIRST_WORKFLOW.md` (earlier "NeuroBOLT only
  next batch" agenda), `pilot/ICME_POSITIONING.md`,
  `pilot/ICME_EXPERIMENT_PLAN.md`, `pilot/ICME_EXECUTION_SPEC.md`,
  `pilot/ICME_PILOT_PROMPT.md`, `pilot/ICME_VERIFIED_EXECUTION_PROMPT.md`,
  `pilot/ICME_POST_PILOT_PLAN.md`, `pilot/PUBLICATION_ROADMAP.md`,
  `pilot/README.md` (NeuroBOLT Gate 1 pilot), `pilot/ACMMM_POSITIONING.md`
  (superseded ACM MM description; actual scope in CROSS_PROJECT_BOUNDARY),
  `pilot/BASELINE_REPLICATION_PROMPT.md`, `pilot/F1_*`,
  `pilot/NEUROBOLT_SCALING_PLAN.md`, `pilot/CBRAMOD_BASELINE_PLAN.md`,
  `pilot/STAGE_E_PLAN.md`, `pilot/HANDOFF` equivalents, etc. They retain
  original scientific evidence but do not authorize execution.
- **Original pre-R0 snapshots:** `docs/history/README_PRE_R0.md`,
  `docs/history/MEMORY_PRE_R0.md`, `docs/history/AGENTS_PRE_R0.md`,
  `docs/history/FAST_TRACK_PRE_R0.md` preserve exact text before R0 cleanup.
- **Duplicated/conflicting instruction findings:** (i) root README/AGENTS
  claimed active baseline-first/NeuroBOLT-only/F0-P0 stage after P1–P4 existed;
  corrected by R0 rewrite and CURRENT_STAGE; (ii) root README/ACMMM_POSITIONING
  described ACM MM as deferred Platonic alignment while actual ACM MM branch is
  TIL multimodal-interaction; corrected by CROSS_PROJECT_BOUNDARY; (iii)
  FAST_TRACK/PROJECT_PLAN/BASELINE_FIRST_WORKFLOW present old download/launch
  checklists; labelled historical and indexed; (iv) `pilot/SELF_AUDIT_PROTOCOL`
  line 13 and `BASELINE_FIDELITY_GATE` historical stage statements ("F0 only",
  "P1/P2/P3 blocked") remain as historical protocol text—current
  CURRENT_STAGE.md governs authorization and explicitly prevents conflict;
  (v) MEMORY contained 450 lines of mixed current/chronological state; moved
  full snapshot to docs/history and rewritten concisely.

## 8. Script/config dependency-graph summary

- **P6-A1 dependency/contract notes:** `pilot/transfer/p6/p6a1/` modules are
  standalone technical qualification code (not imported by active P1–P4/P5
  runtime); adapters import pinned official sources/checkpoints from
  task-private P6-A1 locations and guard frozen config/protocol hashes; the
  independent verifier spawns isolated environment subprocesses for direct
  official-source parity and reads task-private receipts only for integrity/
  resource/role checks; public receipts omit private IDs/paths/feature hashes.
  Frozen v4 config/protocol are not modified; F3/F4 blocked and P6-A1b/P6-B0/
  B1/C/D/P7 not authorized/have no execution entry point in this tree.
- **Dynamic Python path chains:** active P1/P2/P3/P4-B0 expand `sys.path` to
  `pilot/transfer/{p1,p2,p3,t1}` and import local modules; `p1_common`,
  `p2_common`, `p3_common`, `p4b_common` import `T1_DIR` core/data; `t1/data`
  dynamically inserts `pilot/p0` and imports `feature_registry`; verifier
  scripts compile with `subprocess`/`py_compile` and hash code/configs into
  receipts.
- **Config/receipt chains:** P1/P2/P3/P4-B0 configs define dimensions,
  budgets, folds/seed payloads, arms, paths; readiness receipts bind code/
  config/reused hashes; execution receipts bind readiness; postverify
  independently replays predictions/metrics. Do not hand-edit receipts/configs.
- **Shell/Slurm chains:** all `.sbatch` files reference obsolete private
  `.work/env/local.sh` or `.work/runs/...` paths and historical script entry
  points; none is an active R0/P4-S0 launch path. `pilot/transfer/t1/
  execute_real.py` additionally checks `/.work/authorizations/t1-e.json`.
- **Non-imported historical files:** many baseline reports/images/configs/
  evidence JSONs are not imported by Python but are part of preserved evidence/
  receipts (`pilot/audit/evidence`, `pilot/cbramod/results`, `pilot/p0/results`,
  `pilot/f1a`, `pilot/neurobolt/*.png`, historical docs); they are retained
  and indexed, not treated as unused or launchable.

## 9. Completeness note

The full tracked-file list at R0 start (463 files) was hashed and compared
before/after in `docs/R0_PRESERVED_ARTIFACT_HASHES.json`. Only the R0
authorized documentation/instruction files were changed or added; all
executable scripts, configs, tests, launchers, JSON results/receipts, images,
patches and historical evidence listed above remain byte-identical. For the
per-path legacy disposition table see [LEGACY_INDEX.md](LEGACY_INDEX.md).


P6-A1 closeout preserved all historical P1–P5 and P6-A0 public artifacts
byte-identical and added only the public-safe P6-A1 deliverables/code/receipts
under `pilot/transfer/p6/p6a1/` plus required governance/current-state updates.
It created no tracked P6-A1 launcher and made no scientific BOLD-prediction,
training or full-cohort extraction artifacts. STOP after P6-A1.


## P7-R0 public-safe audit/verification scripts

- `pilot/transfer/p7/p7r0/p7r0_synthetic_audit.py` — independent synthetic forensic probes using MNE-Python 1.13.2 (multi-rank BCG/band-window mismatch, PCA-OBS neural retention, QRS boundary probe, threshold algebra); synthetic data only; deterministic JSON mirrored in `P7R0_SYNTHETIC_AUDIT_RESULTS.json`; no private paths/payload/model fitting.
- `pilot/transfer/p7/p7r0/p7r0_verify.py` — independent public-safe verifier for P7-R0 deliverables; recomputes support/budget/BIBD/attrition/MDD/ESS/threshold/synthetic assertions, manifest/frozen hashes, required-content and public-safety scan; writes `P7R0_VERIFICATION_RECEIPT.json`. Run without network/private data; PASS 166 checks/0 failures at closeout.
- Neither script is a launcher for external acquisition, preprocessing, extraction, fitting or scoring; both are documentation/verification-only under P7-R0. No new P7-A2/P7-A1b experimental script is authorized.


## P7-A2-P public-safe preparation/synthetic scripts (no real payload/launchers)

- `pilot/transfer/p7/p7a2p/p7a2p_preprocessing.py` — task-local official MNE 1.13.2/nilearn 0.12.1 wrappers and QA components: trigger validation/five-dummy alignment resolver, AAS gradient crop, resampling, EOG SSP, QRS/refractory dedup, SSP/OBS/ICA BCG comparators, independent metrics, channel QC, SPM-HRF contamination/support arithmetic.
- `p7a2p_synthetic_fixtures.py` — deterministic synthetic fixtures (multichannel multi-rank nonstationary BCG, QRS errors/jitter, gradient 200 Hz/native 5000 Hz, narrowband/broadband/transient/overlap neural, EOG, alignment cases, channel QC).
- `p7a2p_synthetic_qualify.py` — runs development/held-out synthetic qualification; writes `P7A2P_SYNTHETIC_QUALIFICATION_RESULTS.json`.
- `p7a2p_dev_diagnostics.py` — development-only AAS window/component diagnostics; writes `P7A2P_DEV_DIAGNOSTICS.json` (not held-out tuning).
- `p7a2p_stats_sim.py` — P7-R0 power/multiplicity audit, complete-rule Monte Carlo operating characteristics, hierarchical core-uncertainty, attrition and support observation/duration calculations; writes `P7A2P_STATISTICAL_OC_RESULTS.json`.
- `p7a2p_verify.py` — independent public-safe verification of P7-A2-P deliverables/config/synthetic/statistical/source/public-safety and fresh small synthetic checks; writes `P7A2P_VERIFICATION_RECEIPT.json`; PASS 252 checks/0 failures at closeout.
- None of these scripts authorizes/executes payload acquisition, container download, real-data preprocessing, model extraction/fitting/scoring or scientific replication. P7-A2-E scripts are NOT AUTHORIZED.


## P7-A2-R scripts (synthetic/verification only; frozen core unchanged after freeze)

- `pilot/transfer/p7/p7a2r/p7a2r_preprocessing.py` — task-local official MNE 1.13.2 AAS (`GradientRemover`/`remove_fmri_gradient_artifact`), dynamic window metadata, template/temporal residual metrics, support/formula/alignment helpers, paired-counterfactual transfer metrics, ECG/QRS/SSP rank2 wrappers and BCG metrics.
- `p7a2r_fixtures.py` — deterministic synthetic gradient/neural/BCG fixtures (stochastic 1/f, alpha, bursts/transients, drift/jitter, native 5000 Hz, combined BCG overlap).
- `p7a2r_qualify_lib.py` — development/held-out evaluator and gate logic. **Known substantive evaluation defect:** combined AAS+BCG path fits SSP projectors separately per condition and treats output difference as paired neural transfer; requires fixed-projector repair/reanalysis.
- `p7a2r_development.py` — development-only candidate evaluation and selection rule; `p7a2r_analytical_audit.py` — analytical/MNE/template/support/contamination audit; `p7a2r_heldout_qualify.py` — one frozen held-out run after hash verification.
- `p7a2r_verify.py` — independent closeout verifier: frozen/historical hashes, seed/spec separation, MNE unit checks, independent gate recomputation, support/duration-matched arithmetic, source provenance, report/public-safety checks, and substantive combined-projector assessment; writes `P7A2R_VERIFICATION_RECEIPT.json` (697 checks, 1 substantive failure; integrity/recomputation passed, overall verification_passed=false). Does not rerun held-out or modify frozen artifacts.

## ICME-R0 public-safe audit/verification script

- `pilot/transfer/icme_r0/icme_r0_verify.py` — independent CPU-only public-safe verifier for ICME-R0: checks 8 deliverable files/content, evidence CSV consistency, dataset feasibility matrix arithmetic under Protocol V2 AAS `(32,32)` vs distributed-preprocessed edge=0 vs historical `(4,4)` reference, recomputes P1/P2/P3/P4-B0/P5-B1/P6-B1/P6-C/P6-D-A headline metrics from committed public-safe JSON artifacts, verifies historical artifact hashes/git-allowed changes/public-safety/resource accounting; writes `ICME_R0_VERIFICATION_RECEIPT.json` (205 checks, 0 failures at closeout). Reads no private payload/outcomes, performs no network/model/fitting/GPU/preprocessing action, and authorizes no stage beyond ICME-R0.

## ICME-R2A public-safe acquisition/qualification/verification scripts

- `pilot/transfer/icme_r2a/icme_r2a_lib.py` (frozen v1 preserved), `icme_r2a_lib_v2.py`/`icme_r2a_lib_v3.py` (versioned implementation repairs: Unicode micro units, headerless/embedded-header BIDS physio structured fail-closed diagnostics; no threshold/methodology change) — public-safe helper functions for triggers/alignment/resampling/channel QC/windows/contamination/descriptive artifact diagnostics/header-only NIfTI checks.
- `icme_r2a_synthetic_tests.py` + `icme_r2a_repair_regression_tests.py` — pre-acquisition synthetic fixtures (43/0) and repair regression tests (12/0); no real participant data.
- `icme_r2a_acquire.py` — reads private allowlist under `--private-root`, requires frozen preaccess/synthetic pass, downloads only allowlisted official OpenNeuro S3 objects, verifies size/SHA-256/MD5/ETag, writes private detailed receipt and public-safe `ICME_R2A_ACQUISITION_RECEIPT.json`.
- `icme_r2a_qualify.py` — imports `icme_r2a_lib_v3.py`; reads only private allowlisted pilot files; writes public-safe qualification results/QC table/support table and private detailed results; no BOLD signal analysis/ROI/model/fitting/scoring/outcomes/raw reprocessing.
- `icme_r2a_independent_verify.py` — independent recomputation of integrity, event/vmrk/alignment mapping, resampling, channel eligibility/QC, windows, contamination/support arithmetic, B360/B720 eligibility, headers, diagnostics, gate decisions, frozen hashes, allowed git changes, public safety and caps; writes `ICME_R2A_INDEPENDENT_VERIFICATION_RECEIPT.json` (106 checks/0 failures). None of these scripts authorizes any stage beyond ICME-R2A.

## ICME-R2B-R4 scripts (2026-12-21)

- `pilot/transfer/icme_internal/icme_r2b_r4_freeze.py` — Task 0 freeze.
- `e4_temporal_block.py`, `e4_synthetic_tests.py`, `e4_qualification.py`, `e4_run.py`, `e4_independent_replay.py` — E4 frozen implementation, tests, qualification, production, replay.
- `icme_r2b_r4_e1_consolidate.py`, `icme_r2b_r4_e2_error_decomp.py`, `icme_r2b_r4_e3_robustness.py`, `icme_r2b_r4_e5_readout.py`, `icme_r2b_r4_e6_efficiency.py` — E1/E2/E3/E5/E6.

## ICME-R2B-R4 final scripts (2026-12-21)

- `icme_r2b_r4_e7_figures_tables.py`, `icme_r2b_r4_e7_reports.py`, `icme_r2b_r4_independent_verify.py` — E7 outputs and final verification (137/0).

## ICME-R5 audit scripts (2026-12-21)

- `pilot/transfer/icme_r5/icme_r5_task1_metric_reporting.py`, `icme_r5_task2_primary_interactions.py`, `icme_r5_task3_e4_audit.py`, `icme_r5_task4_error_decomp_audit.py`, `icme_r5_task5_submission_artifacts.py`, `icme_r5_verify_all.py` — additive audits/corrections/verification (final receipt 93/0).

## ICME-R6 scripts (2026-12-21)

- `pilot/transfer/icme_r6/r6_freeze.py`, `r6_e4_random_common.py`, `r6_e4_random_synthetic_tests.py`, `r6_e4_random_qualification.py`, `r6_e4_random_run.py`, `r6_e4_random_replay.py`, `r6_e4_random_replay_v2.py`, `r6_existing_analyses.py`, `r6_figures_reports.py`, `icme_r6_verify_all.py` — additive R6 specification, analysis, authorized matched-random extension and independent verification.

## ICME-R7 scripts (2026-12-21)

- `pilot/transfer/icme_r7/r7_freeze.py`, `r7_synthetic_tests.py`, `r7_acquire_ds002739.py`, `r7_ds002739_analysis.py`, `r7_reports.py`, `icme_r7_independent_verify.py` — frozen source/allowlist, synthetic tests (43/0), selective bounded acquisition, independent ds002739 event/header/EEG-prefix analysis, reports/compatibility/resources and independent verification. No model fitting, ROI extraction or MULTI-CLARID BOLD processing.

## ICME-R8 scripts (2026-12-21)

- `pilot/transfer/icme_r8/r8_freeze.py`, `r8_task1_source_audit.py`, `r8_acquire.py`, `r8_eeg_full_qc.py`, `r8_multiclarid_reference_timing.py`, `r8_registration_common.py`, `r8_registration_synthetic_tests.py`, `r8_ds002739_registration.py`, `r8_finish_ds_resampling.py`, `r8_multiclarid_registration.py`, `r8_roi_independent_recompute.py`, `r8_reports.py`, `icme_r8_independent_verify.py` — technical recovery, MAT v5 independent parser, bounded acquisition, task-local SimpleITK registration/ROI extraction, CAR fixtures, readiness/resources and verification. No scientific model fitting/EEG-BOLD prediction.


## ICME-R9 scripts (2026-12-22)

- `pilot/transfer/icme_r9/r9_multi_timing_audit.py` — MULTI-CLARID existing-metadata synchronization audit (events/vmrk/BOLD/scans/physio evidence; no new payload/prediction).
- `pilot/transfer/icme_r9/r9_fixed_projector_verify.py`, `R9_FIXED_PROJECTOR_SYNTHETIC_PROTOCOL.md`, `R9_FIXED_PROJECTOR_FROZEN_CONFIG.json`, `R9_FIXED_PROJECTOR_FREEZE_MANIFEST.json` — fresh synthetic fixed-projector BCG verification (seeds 9101–9104; stored P_A/P_M; no real data).
- `pilot/transfer/icme_r9/r9_ds003768_fieldmap_audit.py` — existing ds003768 fieldmap/geometry audit (no SDC invention).
- `pilot/transfer/icme_r9/r9_ds003768_spatial_recovery.py` — existing 3 ds003768 pilots R8-style motion/registration/DiFuMo-64 ROI + independent LS recompute (SimpleITK 2.5.7 read-only task-local reuse; private outputs only).
- `pilot/transfer/icme_r9/r9_reports.py` — generates public-safe reports/decisions CSV/resource ledger/task progress from verified JSON outputs.
- `pilot/transfer/icme_r9/icme_r9_independent_verify.py` — independent R9 verifier (37/0 PASS): frozen hashes, recomputed MULTI timing evidence, fieldmap/spatial outputs and independent LS, B360 support recomputation, public-safety scan, resource caps. No scientific model fitting/prediction/outcomes.

## ICME-R9B scripts (2026-12-22)

- `pilot/transfer/icme_r9b/r9b_task1_source_audit.py`, `r9b_task1_summary.py` — metadata-only ds007216 inventory/run/timing audit and deterministic private selection/public source audit.
- `pilot/transfer/icme_r9b/r9b_acquire.py`, `r9b_acquire_fallbacks.py` — selective public S3 acquisition with size/MD5-ETag/SHA-256 verification (pilots, remaining selected, and predeclared same-participant first fallback runs; private detailed receipts).
- `pilot/transfer/icme_r9b/r9b_eeg_stage.py` — MNE 1.13.2 derivative/raw verification, trigger/derivative marker correspondence, 250→200 Hz resampling, artifact/neural metrics, task period/frame labels.
- `pilot/transfer/icme_r9b/r9b_spatial_stage.py`, `r9b_update_support.py` — memory-bounded R8-style rigid motion correction, direct EPI→MNI registration, DiFuMo-64 ROI extraction + independent LS, contamination/support QC, nuisance residualization, support-mask/public pilot refresh, private analysis-ready caches.
- `pilot/transfer/icme_r9b/r9b_cohort_finalize.py` — cohort attrition/eligibility, deterministic roles, sealed eval partition, pair-balanced nested allocation manifest and public aggregate summary + historical-only precision.
- `pilot/transfer/icme_r9b/r9b_pilot_report.py`, `r9b_finalize_reports.py` — pilot verification report regeneration; final public-safe report, scientific decision, resource ledger and task progress.
- `pilot/transfer/icme_r9b/r9b_independent_verify.py` — independent verifier (raw/derivative primitives, trigger mapping, cached EEG/support/nuisance/ROI LS recomputation, cohort manifests, public-safety and resources). No model fitting/extraction/prediction in R9B.


## ICME-R10 scripts (2026-12-22)

- `pilot/transfer/icme_r10/r10_task1_audit.py` — audits R9B freeze/amendment hashes, roles, allocations, BICD/manifest rules, support centering and caches; records documentation discrepancy without rewriting R9B.
- `pilot/transfer/icme_r10/r10_common.py` — shared constants/helpers; model identities/checkpoint hashes/random-seed state fingerprints; environment/path resolution; no participant identifiers in public files.
- `pilot/transfer/icme_r10/r10_extract.py` — R9B-cache Track-A high-pass + 16-s centered-wave feature extraction for C1/C2/F1/F2/R1/R2, deterministic repeat checks, metadata/shape/finite guards.
- `pilot/transfer/icme_r10/r10_readout_lib.py` — production B360 allocation/segment builder, P6-B1 Ridge/SVD/alpha-selection/Arm C primitives adapter, common-reference metrics and decomposition.
- `pilot/transfer/icme_r10/r10_run_matrix.py` — immutable private prediction-shard runner for main and temporal-shift conditions; validates freeze, allocation identities, closure, finite/shape and record grid.
- `pilot/transfer/icme_r10/r10_stats.py` — frozen participant-level paired-t/bootstrap/sign-flip/Holm inference and classification rules.
- `pilot/transfer/icme_r10/r10_analyze.py` — full scoring/analysis, absolute/G/I/J/N6/reference/random/LOO/shift/nuisance/period/cross-dataset aggregates and public-safe summaries.
- `pilot/transfer/icme_r10/r10_synthetic_tests.py` — synthetic CPU/GPU fixtures for math, Ridge parity, metrics, isolation, model identities and deterministic feature shapes.
- `pilot/transfer/icme_r10/r10_freeze.py` — pre-outcome protocol/config/script/dependency freeze manifest and preaccess receipt.
- `pilot/transfer/icme_r10/r10_independent_verify.py` — independent verifier (no production metric/stat imports): frozen hashes/exposure chronology, 322 feature cache/reconstruction, 42-case readout/prediction replay, full 25,200-record recomputation, public aggregate/classification/control/public-safety/resource checks.
- `pilot/transfer/icme_r10/r10_reports.py` — public-safe final report/decision/CSV/resource-ledger/task-progress generator.

- `pilot/transfer/icme_r10/r10_stats_v2.py`, `r10_analyze_v2.py`, `R10_REPAIR_RECORD.md` — versioned repair 005 fixing bootstrap percentile indexing (`x[boot_idx].mean`) while preserving frozen originals, point estimates, t/sign-flip/Holm tests and classifications.

## ICME-R11 scripts (2026-12-23)

- Frozen pre-diagnostic: `pilot/transfer/icme_r11/r11_common.py`, `r11_task1_audit.py`, `r11_engine.py`, `r11_sweep.py`, `r11_controls.py`, `r11_synthetic_tests.py`, `r11_freeze.py` (manifest-locked before new diagnostics; `R11_PROTOCOL.md`, `R11_FROZEN_CONFIG.json`, audit/synthetic receipt).
- Additive post-freeze analysis/verification/reporting: `r11_analyze.py` (sweep summaries/CSVs/closure), `r11_controls_analyze.py` (controls/decomposition/J attribution), `r11_independent_verify.py` (fresh independent replay/statistics/public safety/resources; PASS 746/746), `r11_decide.py` (frozen classification application), `r11_figures.py`, `r11_reports.py`, `R11_TECHNICAL_NOTES.md`, `R11_RESOURCE_LEDGER.md`. All public-safe; no private payload/IDs/paths/hashes.


## ICME-R12 scripts (2026-12-23)

- Frozen pre-execution: `pilot/transfer/icme_r12/r12_common.py`, `r12_engine.py`, `r12_derive_verify.py`, `r12_synthetic.py`, `r12_synthetic_tests.py`, `r12_retrospective.py` (amended V1 path-relative resolution before R12E; original manifest preserved), `r12_freeze.py`; docs/config/freeze manifest `R12_PROTOCOL.md`, `R12_FROZEN_CONFIG.json`, `R12_PROTOCOL_FREEZE_MANIFEST.json`, `R12_FREEZE_AMENDMENT_V1.md/.json`.
- Additive post-freeze analysis/verification/reporting: `r12_synthetic_analyze.py` (synthetic aggregation/decision inputs), `r12_coverage.py` (predeclared fixed-design coverage fixture), `r12_retrospective_analyze.py` (frozen-cache validation/real inference), `r12_decide.py`, `r12_figures.py`, `r12_resource_ledger.py`, `r12_independent_verify.py` (fresh independent derivation/replay/summary/safety/resource verification; PASS 75/75), `R12_TECHNICAL_NOTES.md`, `R12_RESOURCE_LEDGER.md`; all public-safe, no private payload/IDs/paths/hashes.

## ICME-R12F scripts (2026-12-23)

- Frozen pre-execution (freeze commit `ecd09ad…`): `pilot/transfer/icme_r12f/r12f_common.py`, `r12f_analytical.py`, `r12f_diag_engine.py`, `r12f_shared_manifest.py`, `r12f_diag_null.py`, `r12f_surrogate.py`, `r12f_known.py`, `r12f_known_surrogate.py`, `r12f_retro_phase.py`, `r12f_derive_verify.py`, `r12f_prefreeze_tests.py`, `r12f_freeze.py`; frozen protocol/config/docs/verification/freeze manifest `R12F_PROTOCOL.md`, `R12F_FROZEN_CONFIG.json`, `R12F_PROTOCOL_FREEZE_MANIFEST.json`, `R12F_A_*`, `R12F_B_*`, `R12F_PREEXECUTION_TESTS.json`.
- Additive post-freeze analysis/verification/reporting: `r12f_shared_analyze.py`, `r12f_diag_analyze.py`, `r12f_known_analyze.py`, `r12f_retro_analyze.py`, `r12f_decide.py`, `r12f_figures.py`, `r12f_resource_ledger.py`, `r12f_report.py`, `r12f_independent_verify.py` (independent checks/replay/phase property/summary/p-value/classification/safety/resources; PASS 62/62), `R12F_TECHNICAL_NOTES.md`, `R12F_RESOURCE_LEDGER.md`; all public-safe, no private payload/IDs/paths/hashes.

## ICME-R12G scripts (2026-12-23)

- Frozen pre-execution (freeze commit `e8d3629`): `pilot/transfer/icme_r12g/r12g_common.py`, `r12g_engine.py`, `r12g_dgp.py`, `r12g_surrogate_core.py`, `r12g_task1_audit.py`, `r12g_derive_verify.py`, `r12g_t2_analytic.py`, `r12g_t2_surrogate.py`, `r12g_t2_known.py`, `r12g_task3_structural.py`, `r12g_task3_sim.py`, `r12g_precision_projection.py`, `r12g_freeze.py`; frozen protocol/config/freeze manifest, Task1 audit/matrix/JSON, derivation receipt, Task3 structural receipt, precision projection.
- Additive post-freeze: `r12g_t2_analyze.py`, `r12g_task3_analyze.py`, `r12g_decide.py`, `r12g_report.py`, `r12g_figures.py`, `r12g_resource_ledger.py`, `r12g_reference_diagnostic.py`, `r12g_reference_tests.py`, `r12g_independent_verify.py` (independent audit/replay/summary/label/resource verification; PASS 57/57), `R12G_TECHNICAL_NOTES.md`, `R12G_DIAGNOSTIC_CONTRACT_V1.md/.json`, `R12G_DETERMINISTIC_FIXTURES.json`; all public-safe, no private payload/IDs/paths/hashes.


## ICME-R12H / R12H-R scripts (2026-12-24)

- Frozen R12H core/protocol/manifests: `r12h_common.py`, `r12h_generator.py`, `r12h_engine.py`, `r12h_sim.py`, `r12h_task1_audit.py`, `r12h_deterministic_tests.py`, `r12h_precision_projection.py`, `r12h_freeze.py`, `R12H_PROTOCOL.md`, `R12H_FROZEN_CONFIG.json`, `R12H_PROTOCOL_FREEZE_MANIFEST.json`, Task1 audit/deterministic/precision receipts.
- Repair audit/execution (additive, preserves originals): `r12h_repair_audit.py`, `R12H_R_DEFECT_AUDIT.json/.md`, `R12H_R_CONDITION_MAPPING_AUDIT.csv`, `R12H_R_REPAIR_PROTOCOL.md`, `r12h_sim_repair_v1.py`, `r12h_repair_manifest.py`, `R12H_R_REPAIR_MANIFEST.json`; `r12h_engine_fast.py`, `r12h_sim_repair_v2.py`, `r12h_repair_v2_parity.py`, `R12H_R_V2_PARITY_TEST.json`, `R12H_R_REPAIR_V2_ADDENDUM.md`, `r12h_repair_v2_manifest.py`, `R12H_R_REPAIR_V2_MANIFEST.json`.
- Post-repair analysis/verification/reporting: `r12h_analyze.py`, `r12h_decide.py`, `r12h_figures.py`, `r12h_resource_ledger.py`, `r12h_independent_verify.py`; public aggregates/reports under `pilot/transfer/icme_r12h/` (`R12H_*` CSVs/JSONs, `FINAL_R12H_REPORT.md`, `R12H_TECHNICAL_NOTES.md`, `R12H_R_INTERACTION_AUDIT.*`, figures, ledger, verification receipt). Original frozen R12H files remain byte-unchanged; all private task arrays/receipts/logs remain outside Git.
