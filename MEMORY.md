# MEMORY.md — EEG-fMRI Transfer Track (`codex/t0-transfer`)

## 1. Current Objective & Status

- **Active Branch / Worktree:** `codex/t0-transfer` at
  `.work/t0-transfer/` (draft PR #3). `main` intentionally untouched. P1
  closeout commit: `e01a058` (on top of `40b72e6`).
- **Completed P1 Pilot (2026-12-17):** Publication-Oriented
  Paired-Supervision Allocation Pilot **COMPLETE & VERIFIED**. All 288 CPU
  configurations executed on existing verified training-role caches; 288
  immutable private prediction archives under
  `.work/runs/p1-paired-allocation/`; independent replay PASS; public-safe
  artifacts under `pilot/transfer/p1/`.
- **P1 Scientific Decision:** practical pilot screen **PASS** at primary
  budget B=1440 (`I = -0.024388`, 10/12 participants directionally consistent
  negative, all 3 draws negative) and supporting B=720 (`I = -0.035036`,
  10/12 negative; 1/3 draws positive). Direction: increasing participant
  diversity from N=3 to N=9 at fixed total supervision reduced NMSE more for
  band-power Ridge than frozen pooled pretrained-CBraMod Ridge.
- **Completed P2 Robustness Pilot (2026-12-17):** Selection-Controlled
  Robustness of Paired-Supervision Allocation **COMPLETE & VERIFIED**. P2-A
  independent audit of P1 PASS; P2-B matched 3-fold selection 288 configs
  PASS screen both budgets; P2-C balanced full-support sampling 864 configs
  PASS at B=720 but primary B=1440 screen FAIL on consistency (8/12 negative
  vs 9/12 required, `I=-0.01749`); fixed-alpha sensitivity at B1440 not
  negative `|I|>=0.01`. Decision: selection-robust but sampling-sensitive;
  P1 finding narrowed to band-power vs pretrained feature families.
  Artifacts under `pilot/transfer/p2/`; private outputs under
  `.work/runs/p2-allocation-robustness/`; recommended smallest P3 is a 2×2
  temporal-placement × participant-allocation decomposition on existing
  training caches.
- **Completed P3 Mechanism Decomposition (2026-12-17):** Allocation, Sampling
  and Readout-Complexity Decomposition **COMPLETE & VERIFIED** (fresh
  readiness `PASS`, 960 unique units / 1,536 labels refit after repair R5,
  independent postverify `960/960 PASS`). Pre-fit audit of P2-C confirmed only
  3 unique N=3 triples repeated 3×/fold, 9/36 pairs co-occurring, final
  temporal boundary unreachable, 53 alpha=1000 boundary selections with
  near-mean effective df (~0.65); P1/P2 preserved as design-limited findings.
  P3 result: negative `I` in **32/32 cells** (`-0.07283..-0.02664`), negative
  per-fold interactions, negative in 98.96% cell-draws; allocation policy
  effect ≤0.0038 at B1440, placement effect `-0.0115..+0.0032` at B1440 (no
  sign reversal), effective-DF-matched arms still negative (`C` B1440
  `-0.0439..-0.0514`, `C-fixed` `-0.0618..-0.0675`), absolute N=9 benefit
  positive for both representations at B1440 (BP mean +0.0727, PT +0.0185).
  **Decision:** representation-dependent allocation robust to sampling policy
  and readout complexity (not causal proof; magnitude sensitive to placement/
  readout; same-cohort discovery). Public artifacts under `pilot/transfer/p3/`;
  private outputs under `.work/runs/p3-allocation-mechanism/`.
- **D1 Historical State:** D1 artifacts remain exploratory with audit caveats
  documented in `pilot/transfer/p1/P1_NOVELTY_AND_HISTORICAL_AUDIT.md`
  (preprocessing wording drift, token-scale asymmetry, flattened native head,
  no runtime readiness enforcement, incomplete neural replay/decision). D1
  results are not used as P1 baseline. D1-B queue status is separate/historical;
  no D1 artifacts were modified during P1.
- **Authorization Boundary:** D2–D4, new feature extraction, new cohorts,
  development/locked-test access, and locked evaluation are **not
  authorized**. P1 makes no universal scaling-law, observability-ceiling, or
  publication-readiness claim.

## 2. P1 Key Results & Verification

- **Frozen design:** 12 training participants, 15 scans, 4 participant-grouped
  outer folds (9/3 split), 3 prespecified draws, budgets B=720/1440, N=3/6/9,
  frames/person 240/120/80 (B=720) and 480/240/160 (B=1440), support frames
  33–533 inclusive (501), release-direct DiFuMo-64 targets, common
  outer-training reference variance primary NMSE, budget-local NMSE reported
  separately, no participant-self normalization.
- **Families:** `band_power` Ridge (520-d), `pretrained_cbramod` pooled Ridge
  (800-d), `random_cbramod` pooled Ridge (800-d), `pretrained_labram` pooled
  Ridge (800-d). Only one verified pooled random seed (`random12345`);
  pooled `random23456` unavailable/not regenerated.
- **All-condition primary common NMSE range:** 0.9167–0.9909. N=9 vs N=3
  absolute deltas negative for all families/budgets; B=1440 vs B=720 effect
  negative for all 12 family/N combinations (-0.0087 to -0.0242).
- **Secondary:** pretrained-vs-random CBraMod interaction positive
  (+0.0069 B=1440, +0.0227 B=720) but failed pilot screen consistency;
  LaBraM interaction vs band power negative (-0.0216, -0.0422), 8/12
  consistent, screen not met.
- **Pre-execution gates:** 9/9 unit/synthetic tests, compile-all, 72 allocation
  contract checks, 288 nested segment checks, representative synthetic profile
  (3.50 s wall, 13.18 s CPU, 442 MB RSS), independent replay self-test PASS.
- **Execution:** original matrix 557.3 s wall / 2051.9 s CPU, 127.89 MB
  archives, peak RSS 442,276 KB; independent replay 288/288 PASS in 314.36 s
  (max metric diff 1.57e-7, max alpha-curve diff 1.04e-12).
- **Readiness/execution receipts:** `pilot/transfer/p1/P1_READINESS_RECEIPT.json`
  (`PASS`, fresh binding verified via
  `matrix_runner.py --verify-receipt-only`); private execution receipt under
  `.work/runs/p1-paired-allocation/execution_receipt.json`.

## 2b. P2 Key Results & Verification (2026-12-17)

- **Frozen additions:** new seed `20261218`; P2-B reuses exact P1 allocations/
  outer folds/features/targets with deterministic participant-grouped 3-fold
  inner selection (`2B/3` inner-train : `B/3` inner-val frames per split at
  every N); prespecified fixed alpha 1/10/100 sensitivity; P2-C 9 balanced
  nested draws per fold (N=3 3 appearances, N=6 6 appearances, N=3⊂N=6⊂N=9),
  lexicographically first outer-fit scan metadata choice, full-support
  start-quantile segments with common quantile across lengths (temporal
  nesting).
- **P2-A audit (`P2_AUDIT.json`, PASS):** 288/288 P1 archives hash+allocation
  verified; independent SVD refits max abs `2.37e-7` / rel `5.92e-8`, metrics
  diff `8.88e-16`; interactions reproduced (B1440 `-0.024388` diff `2.8e-16`;
  B720 `-0.035036` diff `9.0e-17`); coverage: `unique_eeg_frames` is target
  frame budget (0 mismatches), nominal waveform `3200+(L-1)*420` samples =
  `16+(L-1)*2.1 s` per participant, 2/15 scans have one 419-sample trigger
  step; P1 matrix log mtime `1797491300.2`; fitting files predate it, only
  `aggregate.py`/`verify_gates.py` changed later; execution receipt matches
  current P1 readiness receipt.
- **P2-B selected-alpha (288):** B1440 `I=-0.03449` (10/12 neg, screen PASS;
  draws -0.0341/-0.0367/-0.0328; folds -0.0206/-0.0440/-0.0593/-0.0141; LOO
  range 0.0120); B720 `I=-0.03192` (10/12 neg, screen PASS). P2-B minus P1
  LOPO: B1440 `-0.01011`, B720 `+0.00312`; change driven by PT N=9 NMSE
  increasing 0.9414→0.9544.
- **P2-B fixed-alpha:** B1440 a1 `+0.01652`, a10 `-0.00767` (6/12), a100
  `+0.00199`; B720 a1 `+0.04742`, a10 `-0.02104` (9/12), a100 `+0.00175`.
- **P2-C selected-alpha (864):** B1440 `I=-0.01749` (8/12 neg, screen FAIL
  consistency; all folds negative; draws `+0.0203..-0.0524`); B720
  `I=-0.02320` (11/12 neg, screen PASS; folds all negative). Conditions B1440:
  BP9 0.9456, PT9 0.9586, BP3 0.9794, PT3 0.9749. Secondary BP vs LaBraM
  negative both arms/budgets (`-0.01875`/`-0.02585` P2-C); PT vs random CBraMod
  and PT vs LaBraM near zero/inconsistent.
- **Alpha behavior:** P2-B selects 10/100/1000 = 128/142/18 (18 upper boundary);
  P2-C = 249/562/53; no lower-boundary selections; inner-fold best-alpha
  agreement 61.1%/58.4%.
- **Gates/resources:** 10/10 tests, 9 files compiled, 72 P2-B + 216 P2-C
  allocations, 36 nested-draw + 2916 temporal-nesting checks, replay selftest
  parity `4.88e-15`, synthetic profile 1.62 s wall / 1.61 s CPU / 598 MB RSS;
  matrix 1440 configs (288 p2b / 288 fixed / 864 p2c), 639,498,038 bytes
  private archives, summed config wall 7990.3 s / CPU 2668.3 s over 12 fork
  workers (first invocation interrupted at 1264 configs by 600-s harness
  timeout, idempotent resume 176 configs/85.8 s; later idempotent rerun 0.6 s
  0 refits to refresh receipt hash after verification-only script fix);
  postverify 1440/1440 PASS (max abs `5.44e-7`, rel `5.92e-8`, metric
  `4.0e-15`; 1152/1152 selection replay alpha match, max curve diff `0.0`).

## 2c. P3 Mechanism Decomposition Results & Verification (2026-12-17)

- **Question/decision:** explain P2 representation-dependent allocation
  effect, not recover a positive screen. Supported claim:
  **representation-dependent allocation robust to sampling policy and readout
  complexity** within same-cohort CPU Ridge setting; not causal proof. See
  `pilot/transfer/p3/P3_SCIENTIFIC_DECISION.md`.
- **Pre-fit P2-C audit (`P3_AUDIT.json`):** 864/864 allocations replayed, 864
  archive hashes verified; N=3 only 3 unique triples repeated 3× per fold
  (each participant 3×; 9/36 pairs co-occur, 27 never), N=6 3 subsets repeated
  3×, N=9 all 9 each draw; P2-C `floor(q*(501-L))` never reaches final valid
  start (coverage 96.7–99.7% per fold); selected alpha 10/100/1000 =
  249/562/53 (53 upper boundary), effective df mean 14.15 median 6.73, 53
  boundary selections effective df mean 0.65 (near-mean readout). P1/P2
  preserved; sampling-design limitation documented.
- **Frozen P3 design:** seed `20261219`; 4 outer folds; B=720/1440; N=3/9;
  primary families band power + pretrained pooled CBraMod; 2×2 `anchor` vs
  `fullsup` temporally nested common quantile × 12 distinct random triples vs
  12-block affine-plane BIBD (`AG(2,3)`: each participant 4×, every pair 1×);
  12 draws/fold/policy; N=9 all fit participants under both policies; 1,536
  labeled configs → **960 unique fit units** (240/fold; N=9 policy pairs share
  384 units; B1440 N3 anchor/fullsup share 192 units); arms A matched 3-fold
  selected alpha (11-point grid), B fixed normalized alpha=10, C matched
  3-fold effective-DF complexity selection (rho grid 0.001..0.05, target
  kappa=rho·n_fit, 300-step train-only SVD bisection), C-fixed rho=0.01;
  inner partitions depend only on sorted allocated participant set (payload
  `p3-inner3|20261219|` + pipe-joined sorted participants).
- **Primary results (all 32 cells):** `I` negative in 32/32 (`-0.07283` to
  `-0.02664`), negative participants 9–12/12, all 128 cell-folds negative,
  98.96% of 384 cell-draws negative. B1440 selected alpha A: anchor random
  `-0.04431` / bibd `-0.04386`, fullsup random `-0.05581` / bibd `-0.05535`;
  fixed alpha B `-0.0514..-0.0573`; selected complexity C
  `-0.0439..-0.0514`; fixed complexity Cf `-0.0618..-0.0675`. B720 range
  `-0.0266..-0.0728`. Allocation-policy effect at B1440 ≤0.0038 (≤0.0001 for
  A/C); placement effect B1440 `-0.01150..+0.00324` (modifies magnitude, no
  sign reversal; B1440 placement×allocation on I structurally 0 because L=480
  N3 placement coincides and N9 policy includes all participants). Absolute
  N improvement B1440 all cells positive: BP mean +0.07266 (range
  +0.06565..+0.08718), PT mean +0.01854 (+0.00487..+0.03048); B720 BP +0.05951
  all positive, PT +0.01227 with four fixed-complexity cells marginally
  negative (`-0.00295..-0.00039`).
- **Diagnostics (960 units):** arm A selected alpha 10/100/1000 =
  365/470/125 (125 upper boundary, no lower; inner agreement 65.0%); arm C
  selected rho counts 54/80/96/264/380/86 for 0.001..0.05, boundary 54/86;
  achieved effective df mean: A 12.52, B 27.44, C-selected 17.00, C-fixed
  10.08; max target rel error `4.93e-16`.
- **Gates/verification:** 12/12 synthetic tests; 9/9 compiled; design checks
  1,536 labels/960 units, BIBD 12 blocks/4 appearances/36 pairs×1, 5,184
  nesting checks, 2,880 inner budget checks, parity Ridge diff `1.95e-14`,
  target rel err `2.96e-16`; synthetic profile 1.246 s wall / 545 MB RSS;
  fresh readiness receipt PASS bound all code/config/audit/reused sources;
  full refit after repair R5: 960 units, 0 resumed, 1,703.6 MB private
  archives, 332.4 s wall; independent postverify **960/960 PASS** (max abs
  pred `2.38e-7`, rel `5.90e-8`, metric diff `0.0`, curve diff `0.0`, DF diff
  `0.0`, alpha-map diff `0.0`, target rel err `4.93e-16`). R5 failure (first
  postverify FAIL 384 N=9 units due to tuple-stringified inner seed payload)
  is preserved in `P3_REPAIR_LEDGER.md`; fixed, regression-tested, invalidated
  and refit. P1/P2 untouched.

## 3. P1 Artifacts

Public (`pilot/transfer/p1/`): `p1_config.py`, `p1_common.py`, `sampling.py`,
`fitting.py`, `matrix_runner.py`, `verify_gates.py`, `test_p1.py`, `replay.py`,
`aggregate.py`, `P1_CONFIG.json`, `P1_FROZEN_PROTOCOL.md`, `P1_SOURCE_MAP.md`,
`P1_NOVELTY_AND_HISTORICAL_AUDIT.md`, `P1_READINESS_RECEIPT.json`,
`P1_REPLAY_REPORT.json`, `P1_RESULTS.json`, `P1_RESULTS.md`,
`P1_SCIENTIFIC_DECISION.md`, `P1_VERIFICATION_REPORT.md`,
`P1_REPAIR_LEDGER.md`.

Private (not committed): `.work/runs/p1-paired-allocation/` containing
`predictions/*.npz` (288 mode-0400 archives), `results_private/*.json`,
`analysis/replay.json`, `analysis/aggregate_private.json`, `logs/`, and
`execution_receipt.json`.

## 3b. P2 Artifacts

Public (`pilot/transfer/p2/`): `p2_config.py`, `p2_common.py`, `p2_sampling.py`,
`p2_fitting.py`, `p2_runner.py`, `p2_audit.py`, `p2_aggregate.py`,
`p2_verify.py`, `test_p2.py`, `P2_CONFIG.json`, `P2_FROZEN_PROTOCOL.md`,
`P2_SOURCE_MAP.md`, `P2_READINESS_RECEIPT.json`, `P2_AUDIT.json`,
`P2_POSTVERIFY.json`, `P2_RESULTS.json`, `P2_RESULTS.md`,
`P2_SCIENTIFIC_DECISION.md`, `P2_VERIFICATION_REPORT.md`,
`P2_REPAIR_LEDGER.md`.

Private (not committed): `.work/runs/p2-allocation-robustness/` containing
`predictions/*.npz` (1440 mode-0400 archives, 639.50 MB),
`results_private/*.json`, `analysis/p2a_audit_private.json`,
`analysis/p2_aggregate_private.json`, `analysis/p2_postverify_private.json`,
`logs/`, and `execution_receipt.json`.

## 3c. P3 Artifacts

Public (`pilot/transfer/p3/`): `p3_config.py`, `p3_common.py`, `p3_sampling.py`,
`p3_fitting.py`, `p3_runner.py`, `p3_audit.py`, `p3_aggregate.py`,
`p3_verify.py`, `test_p3.py`, `P3_CONFIG.json`, `P3_FROZEN_PROTOCOL.md`,
`P3_SOURCE_MAP.md`, `P3_AUDIT.json`, `P3_P2_SAMPLING_AUDIT.md`,
`P3_READINESS_RECEIPT.json`, `P3_POSTVERIFY.json`, `P3_RESULTS.json`,
`P3_RESULTS.md`, `P3_SCIENTIFIC_DECISION.md`, `P3_VERIFICATION_REPORT.md`,
`P3_REPAIR_LEDGER.md`.

Private (not committed): `.work/runs/p3-allocation-mechanism/` containing
`predictions/*.npz` (960 mode-0400 archives, 1,703.61 MB),
`results_private/*.json`, `analysis/p2c_sampling_audit_private.json`,
`analysis/p3_aggregate_private.json`, `analysis/p3_postverify_private.json`,
superseded failed-verification evidence, `logs/`, `execution_receipt.json`.

## 4. Constraints & Next Action

- Keep verified interpreter lexical path
  `.work/env/neurobolt-replication/bin/python`; do not realpath it.
- Preserve PR #3 as draft; no force-push/merge; keep participant/scan IDs,
  private manifests, raw arrays/predictions, checkpoints and credentials out
  of commits. Advanced D1/E/F and P1 follow-up work require new authorization.
- **Next action:** researcher review of P3 verified results/decision; stop
  after P3 commit/push and remote/PR verification. No automatic same-cohort
  exploratory sweeps, independent-cohort acquisition, D2–D4, new feature
  extraction, or locked evaluation.
