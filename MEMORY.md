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
  in principle; **P5-B0 training-only implementation/freeze is complete and
  STOP after P5-B0**. No new experiment or locked-test/P5-B1 execution is
  authorized now; any future P5-B1 requires separate explicit reviewer
  authorization and fresh readiness/allowlist chain.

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
- **No independent external validation result exists.**
- **No locked/development NeuroBOLT data access is authorized.** Five
  development participants and five locked-test participants/eight scans stay
  protected; ACM MM sealed/reserved data closed. P5-B1 is proposed only.
- R0 accepted; P4-S0 NO-GO preserved; stop after P5-B0 and await separate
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
  completed `p5b0_verify.py`, `test_p5b0.py`, Stage A/B training-only receipts
  under `pilot/transfer/p5/` (future C/D/E synthetic-only fail-closed; do not
  run production without future authorization).
- Private roots (not committed): `.work/runs/p1-paired-allocation/`,
  `p2-allocation-robustness/`, `p3-allocation-mechanism/`,
  `p4-external-validation/` (raw/atlas/bridge/recovery),
  `.work/runs/p5b0-confirmatory/` (P5-B0 readiness/run_02/run_03/run_04
  artifacts/receipts preserved), plus historical D1/T1/P0 caches/checkpoints.
  Never modify/delete them or commit IDs/manifests.
- Preserved invalidated/historical: P0 v1 mixed pretrained/random dispatch
  result invalid; corrected v2 valid upstream. T1-E target-processing/banded
  fusion retired. D1/PRIV-fMRI/ICML exploratory or deferred; Platonic/modality
  complementarity/fusion/domain-generalization excluded from primary ICME.
- Unverified / unsupported: independent external transport, causal mechanism,
  pretraining-specific causal advantage, universal scaling, clinical use,
  publication readiness. B360 C-fixed screen failed.

## 5. Exact Next Action & Pointers

- **P5-B0 COMPLETE — STOP.** Commit/push verified public-safe P5-B0
  deliverables on `codex/t0-transfer` (draft PR #3), verify live remote HEAD
  and PR head, then await separate explicit reviewer authorization for any
  future locked-test access or P5-B1. P5-B0 training-only implementation,
  Stage A fitting (`run_04`), independent Stage B verification (`run_04` PASS),
  evaluation freeze and resource accounting are complete. See
  `pilot/transfer/p5/P5B0_SCIENTIFIC_DECISION.md`.
- **Do not automatically:** access locked/development NeuroBOLT data, acquire/
  open ds006040/ds003768 payloads or sealed participants, execute P5-B1/
  confirmation/extraction/roles/outcomes/GPU/new checkpoints, modify ACM MM/
  NATVIEW or shared environments. Preserve P4-S0 NO-GO and all historical
  receipts including preserved failed/superseded P5-B0 attempts.
- **If P5-B1 is separately authorized:** require fresh authorization/readiness/
  private-allowlist hash chain binding the frozen P5-B0 fit artifacts; run
  separated Stage C technical QA, Stage D target-free frozen predictions, and
  Stage E one-shot unchanged SAP scoring with fail-closed guards and no
  retuning/rescue/silent rerun; report bounded internal wording only (n=5,
  exact tests, no external-cohort/adequate-power claim) and stop. See
  `pilot/transfer/p5/P5B0_EVALUATION_FREEZE.md` and
  `P5B0_EVALUATION_CONFIG.json`.
- **Authoritative pointers:** `CURRENT_STAGE.md`, `PROJECT_SCOPE.md`,
  `docs/CROSS_PROJECT_BOUNDARY.md`, `docs/EVIDENCE_REGISTRY.md`,
  `docs/RESEARCH_HISTORY.md`, `docs/SCRIPT_REGISTRY.md`,
  `docs/LEGACY_INDEX.md`, `AGENTS.md`, `pilot/SELF_AUDIT_PROTOCOL.md`,
  `pilot/BASELINE_FIDELITY_GATE.md`, `pilot/transfer/TRANSFER_PROGRESS.md`.
  Pre-R0 full MEMORY snapshot preserved at `docs/history/MEMORY_PRE_R0.md`.
