# MEMORY.md — EEG-fMRI Transfer Track (`codex/t0-transfer`)

## 1. Current Objective & Authorization

- **Track/branch/worktree:** ICME/ICML working direction on `codex/t0-transfer`
  at `.work/t0-transfer` (draft PR #3). Latest verified starting HEAD before R0:
  `f68abd2242d7d19ff0915477fd9bcff1cf015cc1`.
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
  in principle; P5-B0 training-only implementation/freeze and P5-B0-R evaluation
  repair are provisionally accepted and preserved; **P5-B0-Q bounded real-data
  production fidelity qualification is complete — PASS, GO recommendation for
  separate P5-B1 authorization review, STOP after P5-B0-Q**. No new experiment,
  locked-test/P5-B1 execution, production P5-B1 authorization/allowlist creation
  or scientific outcome scoring is authorized now; any future P5-B1 requires
  separate explicit reviewer authorization and the fresh v2 readiness/allowlist
  chain binding superseding `P5B0Q_EVALUATION_CONFIG.json`.

## 2. Current Stage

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
  review, one-shot governance. P5-B1 not authorized/executed; P4-S0 NO-GO
  preserved.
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
- **No independent external validation result exists.**
- **No locked/development NeuroBOLT data access is authorized.** Five
  development participants and five locked-test participants/eight scans stay
  protected; ACM MM sealed/reserved data closed. P5-B1 is proposed only.
- R0 accepted; P4-S0 NO-GO preserved; stop after P5-B0-R and await separate
  explicit P5-B1 authorization. Preserve P4-B1/P4-R NATVIEW verdicts, receipts
  and P4-R reviewer qualifications.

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
  access, no outcome scoring; future P5-B1 evaluation requirements frozen;
  P5-B1 not authorized/executed. Earlier Stage B precision failure preserved
  and repaired without tolerance/protocol change. Stop after P5-B0.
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
  `p5b0q_parity.py`, `p5b0q_gpu_extract.sbatch`) under `pilot/transfer/p5/`
  (production C/D/E bind verified historical CUDA-autocast inference, frozen
  budget-local archive and superseding code hashes, but stay fail-closed
  without fresh v2 P5-B1 authorization/readiness/allowlist; do not run
  production without future authorization).
- Private roots (not committed): `.work/runs/p1-paired-allocation/`,
  `p2-allocation-robustness/`, `p3-allocation-mechanism/`,
  `p4-external-validation/` (raw/atlas/bridge/recovery),
  `.work/runs/p5b0-confirmatory/` (P5-B0 readiness/run_02/run_03/run_04
  artifacts/receipts preserved; P5-B0-Q private qualification receipts/fresh
  features/frozen archive preserved under `p5b0q/`; no production P5-B1
  auth/allowlist), plus
  historical D1/T1/P0 caches/checkpoints. Never modify/delete them or commit
  IDs/manifests.
- Preserved invalidated/historical: P0 v1 mixed pretrained/random dispatch
  result invalid; corrected v2 valid upstream. T1-E target-processing/banded
  fusion retired. D1/PRIV-fMRI/ICML exploratory or deferred; Platonic/modality
  complementarity/fusion/domain-generalization excluded from primary ICME.
- Unverified / unsupported: independent external transport, causal mechanism,
  pretraining-specific causal advantage, universal scaling, clinical use,
  publication readiness. B360 C-fixed screen failed.

## 5. Exact Next Action & Pointers

- **P5-B0-Q COMPLETE — STOP after P5-B0-Q.** Commit/push verified public-safe
  P5-B0-Q deliverables on `codex/t0-transfer` (draft PR #3), verify live remote
  HEAD and PR head, then await separate explicit reviewer authorization for any
  future locked-test access or P5-B1. All P5-B0/P5-B0-R training/repair
  artifacts and receipts are preserved; P5-B0-Q historical audit/freeze, real
  parser/reference verification, fresh 3-scan CUDA-autocast feature parity,
  all-768 frozen prediction parity, training-only target parser/QA, frozen
  192-allocation budget-local reference archive, superseding config/code hashes
  and 27/27 synthetic/adversarial tests (including read-only 768-artifact/
  archive checks) are complete. Recommendation: **GO for separate P5-B1
  authorization review**, subject to remaining conditions in
  `pilot/transfer/p5/P5B0Q_FINAL_READINESS_DECISION.md` (fresh explicit
  authorization/readiness/allowlist chain binding `P5B0Q_EVALUATION_CONFIG.json`,
  production locked-test source/release-metadata paths/hash, one-shot/no-
  retuning governance and no scientific claim drift). See
  `P5B0Q_FINAL_READINESS_DECISION.md`, `P5B0Q_RESOURCE_LEDGER.md`,
  `P5B0Q_EVALUATION_CONFIG.json` and `P5B0Q_EVALUATION_CODE_HASHES.json`.
- **Do not automatically:** access locked/development NeuroBOLT data or
  private test manifests, acquire/open ds006040/ds003768 payloads or sealed
  participants, execute P5-B1/confirmation/extraction/roles/outcomes/GPU/new
  checkpoints, create production P5-B1 authorization/readiness/allowlist files,
  modify ACM MM/NATVIEW or shared environments. Preserve P4-S0 NO-GO and all
  historical receipts including preserved failed/superseded P5-B0 attempts.
- **If P5-B1 is separately authorized:** require fresh v2 authorization/
  readiness/private-allowlist chain binding `P5B0Q_EVALUATION_CONFIG.json`,
  current evaluation code freeze, immutable split derivation, accepted run_04
  provenance, frozen budget-local archive and release metadata/source paths;
  run separated Stage C EEG-only production extraction with historical
  CUDA-autocast CBraMod inference, Stage D target-free frozen predictions, and
  Stage E prediction-freeze-verified target-source checksum/decode/QA + one-shot
  unchanged SAP scoring with fail-closed guards and no retuning/rescue/silent
  rerun; report bounded internal wording only (n=5, exact tests, no external-
  cohort/adequate-power claim) and stop. See
  `pilot/transfer/p5/P5B0Q_FINAL_READINESS_DECISION.md`,
  `P5B0Q_EVALUATION_CONFIG.json`, `P5B0Q_VERIFICATION_RECEIPT.json` and
  `P5B0Q_EVALUATION_CODE_HASHES.json`.
- **Authoritative pointers:** `CURRENT_STAGE.md`, `PROJECT_SCOPE.md`,
  `docs/CROSS_PROJECT_BOUNDARY.md`, `docs/EVIDENCE_REGISTRY.md`,
  `docs/RESEARCH_HISTORY.md`, `docs/SCRIPT_REGISTRY.md`,
  `docs/LEGACY_INDEX.md`, `AGENTS.md`, `pilot/SELF_AUDIT_PROTOCOL.md`,
  `pilot/BASELINE_FIDELITY_GATE.md`, `pilot/transfer/TRANSFER_PROGRESS.md`.
  Pre-R0 full MEMORY snapshot preserved at `docs/history/MEMORY_PRE_R0.md`.
