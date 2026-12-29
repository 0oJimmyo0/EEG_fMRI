# P5-B0 — Implementation and Training-Only Verification Report

Status: **PASS — training-only implementation, synthetic/regression
verification, 768-configuration fitting and independent 768-configuration
refit verification complete; STOP after P5-B0.** No locked-test or development
NeuroBOLT payload/manifest was accessed; P5-B1 was not executed; P4-S0 NO-GO
remains accepted/preserved. Starting verified commit:
`cd5684a846a9b398dfa64b26b62e82c152bb8228` on `codex/t0-transfer` (draft PR#3).

## 1. Frozen identity and verification chain

- Frozen training config: `pilot/transfer/p5/P5B0_CONFIG.json`, SHA-256
  `21cb2b42eea3189db97af3ccf2d8428e220ce9965d9d3863fe4f86e3afd1063d`.
- Frozen future evaluation proposal/config: `P5B0_EVALUATION_CONFIG.json`,
  SHA-256
  `400edf6f6e5d9775a34bebf787560433b1837a35ddd241ed533ee45539d08ee3`
  (status `PROPOSED_NOT_AUTHORIZED_LOCKED_TEST_ACCESS_PROHIBITED`; not an
  authorization).
- Protocol-bound files: `P5B0_CONFIG.json`, `P5B0_FROZEN_PROTOCOL.md`,
  `P5B0_SOURCE_AUDIT.md`, `P5B0_EVALUATION_CONFIG.json`; readiness also binds
  current hashes of all 13 files in `TRAINING_CODE_FILES` (implementation,
  verifier, Stage A/B and future synthetic-only Stage C/D/E modules plus
  `test_p5b0.py`).
- Fresh final readiness receipt (private):
  `.work/runs/p5b0-confirmatory/readiness/readiness_dc68260a1690.json`,
  SHA-256
  `67a8819347d710eb31ff5e635f742301e5abff05d960b6b13f87a7481b03c57d`,
  freeze digest
  `dc68260a1690c27e76d486a4e9f28d2ab1317acaddb510281def0eb6c7785050`.
  Receipt records `training_only=true`, `locked_test_access=false`,
  `development_access=false`, `scientific_outcomes_examined_for_gate=false`,
  design 192/768/1152 and planned storage upper bound `308,880,617` bytes.
- Final training-only fit manifest (private run_04): SHA-256
  `ec83c7dca039f23ce0a3fae14d330f1a45274574b013e347d1016809ec667e6d`;
  public training execution receipt: SHA-256
  `8ffde69661f037847a7682d70a887d0eced4909e77bcf86e6847500cdda0b9b0`.
- Final independent refit private report: SHA-256
  `450cc92a6fd506a3888bcdb5c5ff317b9dc95526482d85dd1bbbfcd4a74acbf7`
  (verdict PASS, 0 failures).

## 2. Fresh verification gates

| Gate | Result | Evidence summary |
|---|---|---|
| Unit/synthetic regression suite | **PASS** | `test_p5b0.py` — 9/9 test methods pass under `python -B -m unittest discover -s pilot/transfer/p5 -p test_p5b0.py -v`; synthetic fixtures only; no real private payload in unit tests |
| Compile all frozen code files | **PASS** | `py_compile` 13/13 P5-B0 code/test files; readiness receipt records checked file list/count |
| Frozen config/tolerance invariants | **PASS** | Seed `20261221`, fold seed `42`, support 33–533 (501), B720/B1440, N=3/9, four universes × 12 draws, families BP/PT, arms A/C-fixed, 192 allocations/768 outer/1152 Arm-A inner partitions, fixed rho `.01`, caps 8 CPU-core-h/5,000,000,000 B, all predeclared tolerances exact |
| Design verification | **PASS** | P5-B0 guard verifies 15 training scans/12 participants; four participant-grouped universes (9 fit/3 held); BIBD 12 blocks per universe (each point 4×, every pair once); full-support bounds/nesting 192 allocations; budgets and matched inner frame budgets; 192 unique canonical allocation keys; 1,152 Arm-A inner partitions |
| Training-role preflight | **PASS** | Verified training-only loader wrapped by dedicated P5 guard; P0 role manifest SHA-256 `dc542c4fd490ddb9304e3060a8611cabe709d2770369dbe9fcfdd4e1dc9bc120`; access flags development/locked_test false; source/cache/feature/target hashes rechecked by loader; preflight manifest private-only |
| Storage estimate/cap | **PASS** | Exact expected storage estimate `308,880,617` B < `5,000,000,000` B before execution; final retained private tree `829,421,413` B across preserved attempts < cap (see `P5B0_RESOURCE_LEDGER.md`) |
| P5-B1 default authorization absence | **PASS** | No production `p5b1_authorization_private.json`, readiness receipt or locked-test allowlist under private root; default Stage C/D/E production calls raise `PermissionError`; future C/D/E synthetic tests pass with temporary fixture auth only |
| CPU-only / zero prohibited resources | **PASS** | CPU only; GPU-hours 0; new data transfer 0; new checkpoints 0; neural training false; no Slurm job |

## 3. Required regression coverage in `test_p5b0.py`

All tests are synthetic/regression or fail-closed fixture checks. Covered:
role enforcement and training-only guard; BIBD counts/balance,
bounds/nesting/budget constraints; seed serialization reproducibility; BIBD
draw uniqueness; train-only scaling and sklearn Ridge parity; coefficient
reconstruction, effective-df trace/complexity inversion accuracy and inner
alpha-selection curve/selected-alpha reconstruction; multi-scan
participant-macro averaging (equal scan weight within participant, equal
participant weight); common-reference denominator invariance and prediction
parameter invariance; exact sign-flip 32-pattern enumeration, bootstrap
participant-cluster resampling/multiplicity (126 theoretical multisets), frozen
classification categories; Stage B stable-SVD inner-solver regression on an
ill-conditioned low-rank synthetic design; missing/stale/auth/config/code-hash/
allowlist/outside-root/hash/role/unexpected-file fail-closed cases; synthetic
Stage C/D/E fixture including prediction/target separation, target-bearing
feature rejection, unbound/changed prediction manifest rejection, target-hash
mismatch rejection, technical-failure exposure recording, and final production
default authorization absence. The future C/D/E stages never access real
locked-test/development data in P5-B0.

## 4. Stage A training-only fit verification

Fresh Stage A execution `run_04` completed under readiness `67a88193…`:

- Exact 768 outer fit artifacts (384 Arm A + 384 Arm C-fixed; 384 BP + 384 PT;
  96 per budget × N × family cell); 192 allocations; 1,152 Arm-A inner
  partitions; 384 dataset-family tasks completed; artifact file coverage/hashes
  and sizes rechecked after workers returned.
- Archive schema private-only: per-config float64 arrays (`feature_mean`,
  `feature_scale`, `coef`, `intercept`, `outer_singular_values`), private
  allocation manifest, private reference variances (4 universes × mean/variance
  over support 33–533 from all outer-fit training scans only), private fit
  manifest containing inner selection curves/fold partitions, selected
  normalized/actual alphas, achieved df, complexity mappings, artifact hashes
  and sizes.
- Artifact bytes total `272,956,416` B; public receipt records aggregate counts
  only plus hashes, with no participant identifiers, coefficients, predictions,
  targets or cache manifests. Aggregate Arm-A selected-alpha counts
  (`10`: 96, `100`: 237, `1000`: 51) and fixed-complexity target df counts
  (`7.2`: 192, `14.4`: 192) are in the public execution receipt; no discovery
  held-out outcome scoring was performed.
- Resources recorded by Stage A: measured CPU `0.1061` h / allocated-equivalent
  `0.2289` h; wall `103.007` s with 8 workers; parent max RSS `459,644` KB;
  private tree after fit `829,121,482` B; CPU and storage cap checks both pass.

## 5. Stage B independent refit verification

Scratch reference implementation (standalone, no imports from P5-B0
fitting/sampling/common helpers) independently loaded training-role caches and
revalidated source/feature/target/role seals, reconstructed all 192 allocations
and 1,152 Arm-A inner partitions, rederived effective-df inversion, used a
standalone stable SVD solver for Arm-A inner curves, and refit all 768 outer
configurations with scikit-learn `StandardScaler` + `Ridge(solver="svd")`.
No archived metric replay was used to generate reference predictions; no
discovery held-out outcome, locked-test or development data was read.

Final Stage B `run_04` verdict: **PASS** (0 failures across 384 tasks/768 outer
refits/1,152 inner partitions). Max observed differences (predeclared tolerance
in parentheses): scaler `0.0` (`1e-10`); coef `1.119e-16` (`1e-6`); intercept
`8.934e-17` (`1e-8`); prediction abs `9.770e-15` / rel `8.382e-15`
(`1e-5`/`1e-5`); selection curve `0.0` (`1e-6`); selected alpha exact for all
384 Arm-A configs; effective df `1.421e-14` (`1e-8`); complexity target rel
`0.0` (`1e-6`); alpha-normalized rel `1.164e-15` (`1e-7`); reference variance
abs/rel `0.0` (`1e-10`/`1e-10`); artifact hashes exact; inner-fold mismatches 0.

## 6. Repair ledger and preserved failures

Failures/repairs encountered during implementation/verification were recorded
rather than hidden; no historical private attempt or receipt was deleted.

| Event | Root cause and action | Resolution / evidence |
|---|---|---|
| Initial Stage A attempt `run_01` failed before loading data | Script compared readiness storage estimate (includes preflight sizes) for exact equality with the frozen formula estimate; fixed to require readiness upper bound ≥ frozen calculation and use the bound; empty `run_01` directory preserved | Subsequent Stage A runs fit normally; cap checks remain enforced; preserved attempt counted in resource ledger |
| Stage B independent loader channel/ROI registry hash mismatch | Independent broadcast JSON hash used `ensure_ascii=True` while the authoritative registry hash used UTF-8/ensure_ascii=False serialization; fixed independent loader serialization only | Loader then validated all training only seals; data/features unchanged |
| Stage B `run_03` failed precision check (53 failures) | Covariance-eigendecomposition/normal-equations inner solver squared the condition number of low-rank band-power design; at tiny inner alpha `1e-7*480`, 32 B720 band_power tasks showed selection-curve differences up to `1.273e-5` > predeclared `1e-6` (12 curve + 41 inner-fold tolerance failures); all outer refit/scaler/coef/intercept/df/prediction differences were ~1e-14–1e-16 and selected alpha matched. Root cause was the independent reference solver's numerical method, not a fit/data/protocol discrepancy | Replaced only the standalone Stage B inner solver with a numerically stable SVD solver; **no tolerance or protocol change**; added a synthetic low-rank regression test where the rejected eigensolver differs by `6.013e-4` while the repaired stable solver passes `<1e-6`; preserved failed `run_03` report; fresh readiness `67a88193…`, fresh Stage A `run_04`, and Stage B `run_04` PASS with `selection_curve_max_abs=0.0` |
| Synthetic-test code fixes | Early synthetic tests exposed call-path metadata fallback missing `allocation_id`/`allocation_key` on raw generated allocations, a rounded-mean guard in classification, and P0 fold-record list/dict compatibility in verify/Stage A | Fixed in final code; all 9 tests pass; frozen protocol/SAP/tolerances unchanged |
| Superseded completed fit attempts | `run_02` and `run_03` were valid Stage A fits under prior readiness states; later code/readiness refreshes required fresh receipts under the scoped audit rule | Preserved untouched in private root; final public receipts/pointers reference `run_04` only; all attempts counted in resource ledger |

## 7. Final verification verdict

P5-B0 implementation and training-only freeze **PASS** within predeclared
protocol, tolerances and caps. No locked-test or development access occurred;
no scientific test outcome was produced; P5-B1 remains **not authorized and not
executed**. The single remaining action for any future locked-test stage is a
separate explicit reviewer authorization and fresh P5-B1 readiness receipt
chain, as frozen in `P5B0_EVALUATION_FREEZE.md` and
`P5B0_EVALUATION_CONFIG.json`.
