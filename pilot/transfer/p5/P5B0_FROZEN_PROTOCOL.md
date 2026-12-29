# P5-B0 — Frozen Confirmatory Implementation and Training-Only Protocol

Status: **FROZEN BEFORE EXECUTION — training-only implementation and freeze
authorized by the P5-B0 prompt; locked-test access, development data access,
P5-B1 execution, GPU/neural training, new data transfer and new checkpoints are
prohibited.** Machine-readable freeze: [P5B0_CONFIG.json](P5B0_CONFIG.json).
This protocol implements the approved P5-A proposed internal protocol and SAP
without changing the scientific design; source audit is
[P5B0_SOURCE_AUDIT.md](P5B0_SOURCE_AUDIT.md); future evaluation configuration is
[P5B0_EVALUATION_CONFIG.json](P5B0_EVALUATION_CONFIG.json).

## 1. Scope, starting state and preserved decisions

- **Starting verified commit:** `cd5684a846a9b398dfa64b26b62e82c152bb8228`
  on `codex/t0-transfer` (draft PR #3), after accepted P5-A.
- **Data allowed in P5-B0:** only the existing verified training-role caches
  for the 12 discovery participants/15 scans (`NEUROBOLT` release
  `dcec0d2c7fb2e8902b54f5b0245e847667937ea4`, official code
  `b51b966516a9b0c0a87e6ee6a7b997101a443394`, P0 role manifest SHA-256
  `dc542c4fd490ddb9304e3060a8611cabe709d2770369dbe9fcfdd4e1dc9bc120`), loaded
  through the dedicated P5 stage guard wrapping the verified training-only
  loader. **No development or locked-test signal/feature/target/prediction/
  outcome/private test manifest is accessed.** P4-S0 NO-GO remains preserved;
  all historical artifacts/receipts remain unchanged.
- **CPU-only caps:** at most **8 allocated CPU-core-hours** including
  implementation verification, fitting and independent refitting; peak private
  storage **≤5,000,000,000 bytes**; zero GPU, zero new data transfer, zero new
  checkpoints, no neural training/fine-tuning.
- **Private root:** `.work/runs/p5b0-confirmatory/` (owner-only, outside Git).
  Public receipts contain aggregate counts and hashes only: no participant
  identifiers, coefficients, predictions, targets or cache manifests.

## 2. Frozen scientific condition (unchanged from P5-A)

- **Primary condition:** `B=1440`, `N=3` (`L=480` frames/participant) versus
  `N=9` (`L=160`), full-support temporal placement, affine-plane BIBD
  allocation, Arm A matched participant-grouped selected-alpha Ridge,
  `band_power` (520-d) versus frozen pretrained `pretrained_cbramod` (800-d),
  common-reference NMSE interaction
  `I_confirm = [NMSE_BP(9) − NMSE_PT(9)] − [NMSE_BP(3) − NMSE_PT(3)]` on the
  five future locked-test participants, averaged over four discovery
  training universes and twelve draws.
- **Prespecified controls/supporting:** Arm C-fixed effective-df complexity
  `rho=0.01` at both budgets (outer target df 14.4 at B=1440, 7.2 at B=720);
  supporting budget `B=720` (`N=3` 240 frames, `N=9` 80 frames) for Arm A and
  Arm C-fixed with identical placement/policy/families. No other arms/placements/
  policies/representations/budgets/hypotheses/adaptive analyses are added.
- **Known design structure:** four discovery universes come from the frozen
  four participant-grouped folds (seed 42; 9 fit participants per universe);
  each universe uses the 12-block AG(2,3) BIBD mapped via P5 seeded order for
  N=3 and all 9 participants for N=9; all segments use common quantile
  `floor(q*(501−L+1))`; one meta-selected scan per participant (lexicographically
  first among universe scans); exact budget `sum(L)=B`.
- **Data/feature/target contract:** verified P0/P3 26-channel/200-Hz/16-s
  upstream 0.5-Hz high-pass/centered inclusive endpoint, support frames
  33–533, TR 2.1 s; 520-d band power flatten `[time_block,channel,band]`;
  800-d official CBraMod revision/checkpoint/pooling; release-direct ordered
  DiFuMo-64 target 567×64 per scan, no extra filter/normalization.
- **Training-only reference variances:** per universe, per-ROI mean/variance
  of all scans belonging to the 9 outer-fit discovery participants on support
  33–533; evaluator-only and never used in fitting/selection.

## 3. Frozen seeds, counts and numerical tolerances

- **Seed:** `20261221`; fold seed `42`; exact payloads:
  `p5-fold-order|20261221|universe`,
  `p5-start|20261221|universe|draw|participant`,
  `p5-inner3|20261221|`+pipe-joined sorted allocated participants; UTF-8
  SHA-256 first 8 bytes big-endian uint64; `np.random.default_rng(seed)`
  permutation/quantile semantics; tie lowest alpha.
- **Expected counts:** 192 unique canonical allocations
  (4×12×2 budgets×2 N), 384 dataset-family combinations, **768** outer fit
  configurations, 384 Arm A / 384 Arm C-fixed, **1,152** Arm-A inner fit
  partitions (384×3), 192 allocations ×3 inner partitions ×2 families.
- **Predeclared verification tolerances (frozen in config):**
  scaler max abs `1e-10`; coefficient max abs `1e-6`; intercept max abs `1e-8`;
  prediction max abs `1e-5` and rel `1e-5`; selection curve max abs `1e-6`;
  selected alpha exact; effective df max abs `1e-8`; complexity target max rel
  `1e-6`; alpha normalized max rel `1e-7`; reference variance max abs/rel
  `1e-10`; artifact SHA-256 hashes exact.
- **Frozen private archive schema:** Stage A archives 192 exact allocations
  (private JSON), four-universe reference means/variances (`reference_variances_
  private.npz` + summary), and 768 individual fit artifacts (`fit_artifacts/
  <artifact_id>.npz`: float64 `feature_mean`, `feature_scale`, `coef` `(d,64)`,
  `intercept` `(64,)`, outer singular values) plus a private fit manifest with
  selected normalized/actual alphas, inner selection curves (3 folds ×11
  alpha scores + mean curve + selected alpha + partitions/frames),
  fixed-complexity mappings/targets/achieved df, artifact SHA-256/size/hashes.
  No coefficients/predictions/targets/IDs appear in public receipts.

## 4. Separated executable stages and fail-closed guards

- **A. Training-only readiness and fitting** — `p5b0_stage_a_training.py`
  plus `p5b0_fitting.py`, `p5b0_sampling.py`, `p5b0_common.py`,
  `p5b0_config.py`. Requires a fresh PASS `p5b0-readiness-receipt-v1` matching
  current code/protocol hashes and training manifest records hash; loads only
  training role through the dedicated P5 guard; checks storage estimate/cap
  before writing; fits exactly 768 outer configs / 1,152 Arm-A inner
  partitions; archives private artifacts and emits a public-safe aggregate
  receipt.
- **B. Independent training-only verification** —
  `p5b0_stage_b_independent_verify.py`: separate loader/allocation/inner/
  effective-df reference implementation with standalone numerically stable
  SVD-based inner-selection solver plus scikit-learn `StandardScaler` +
  `Ridge(solver="svd")` outer refits of all 768
  configurations; reconstructs all Arm-A curves/selected alphas; compares
  scalers/coefficients/intercepts/effective df/predictions on authorized outer
  training-only inputs; verifies artifact/reference hashes and counts; no
  shared P5 fitting/sampling helpers and no archived metric replay; writes
  private verification report with predeclared tolerances.
- **C. Future locked-test technical qualification and feature extraction** —
  `p5b0_stage_c_test_qualification.py`: implemented/tested on synthetic
  fixtures only in P5-B0; production fails closed without valid future P5-B1
  authorization/readiness/allowlist; requires all 8 allowed locked-test scans
  to pass frozen QA with no outcome-dependent exclusions; writes separate
  feature and target archives with hashes.
- **D. Future prediction generation** — `p5b0_stage_d_prediction.py`:
  independent future stage consuming frozen fitted artifacts + feature-only
  Stage C archive; never reads target archive or scores outcomes; writes
  hash-bound prediction archives/manifest before target decoding; production
  fails closed without future authorization/readiness/allowlist.
- **E. Future one-shot scoring/statistics** — `p5b0_stage_e_scoring.py`:
  requires future authorization/readiness binding the hash of Stage D
  prediction manifest before target decoding; validates prediction file hashes
  before reading targets; computes common-reference NMSE, primary interaction,
  exact sign-flip enumeration (2^5=32), participant-cluster bootstrap
  (descriptive, 10,000 resamples seed 20261221, 126 max distinct multisets),
  and unchanged P5-A classification; writes private summary; production fails
  closed without future authorization/readiness/allowlist.
- **Dedicated private root/guard:** `.work/runs/p5b0-confirmatory/`; P5 guard
  does not modify historical guards; future production authorization files are
  absent in P5-B0 and checked absent by readiness.

## 5. Execution sequence and stop rule

1. Run synthetic/regression suite + compile/config/design/storage checks +
   training-role preflight hash verification (`p5b0_verify.py`) to produce a
   fresh private PASS readiness receipt bound to current code/protocol hashes.
2. Run Stage A into a fresh private run directory (no overwrite; failed attempts
   preserved) under the 8 CPU-core-hour and 5,000,000,000-byte caps; record
   public-safe aggregate execution receipt.
3. Run Stage B independent refit on the frozen Stage A artifacts; require
   PASS within predeclared tolerances; preserve any failure receipt and
   invalidate/review affected artifacts before any correction.
4. Record resource ledger, independent refit report, implementation
   verification, evaluation freeze and readiness decision; update
   `CURRENT_STAGE.md`, `MEMORY.md`, `TRANSFER_PROGRESS.md` and relevant
   evidence/script registries; commit/push public-safe deliverables; verify
   live remote HEAD and PR #3; **STOP after P5-B0**.
5. Do not open locked-test partition, release roles, execute P5-B1, access
   ds006040/ds003768 payloads or run GPU/neural training/external experiments.
   Report exact remaining blockers and justified readiness recommendation for
   separate reviewer approval.
