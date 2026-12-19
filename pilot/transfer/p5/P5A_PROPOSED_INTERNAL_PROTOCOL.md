# P5-A — Proposed NeuroBOLT Locked-Test Internal Confirmation Protocol

Status: **PROPOSED ONLY — NOT AUTHORIZED, NOT EXECUTED.** This protocol is
prepared from committed documentation and authorized training-role contracts
only. No locked-test or development signal/feature/target/prediction/outcome/
private manifests were opened; no feature/target extraction, role release,
fitting, scoring, GPU/Slurm job or checkpoint creation occurred. It must be
frozen before any future test access; P5-A stops before execution. Even when
authorized, this is an **internal held-out confirmation within the same
NeuroBOLT cohort**, not an independent external cohort.

## 1. Scientific question and preserved scope

- **Question:** At a fixed total paired-supervision budget, does allocating
  supervision to more participants (`N=9`) versus longer per-participant
  segments (`N=3`) improve held-out participant EEG-to-fMRI prediction more
  for conventional band-power Ridge than for frozen pretrained pooled CBraMod
  representations, measured by the representation-by-allocation interaction on
  common-reference normalized MSE?
- **Preserved scope:** follow [PROJECT_SCOPE.md](../../../PROJECT_SCOPE.md) and
  [docs/CROSS_PROJECT_BOUNDARY.md](../../../docs/CROSS_PROJECT_BOUNDARY.md);
  no ACM MM interaction-learning methodology, no fusion architectures, no
  new historical hypotheses. P4-S0 remains accepted NO-GO; no ds006040 or
  other external cohort access is authorized by this proposal.

## 2. One primary confirmatory condition and discovery-informed selection

**Primary confirmatory condition (frozen before test access):**

- **Cohort/roles:** NeuroBOLT release revision
  `dcec0d2c7fb2e8902b54f5b0245e847667937ea4`, official code commit
  `b51b966516a9b0c0a87e6ee6a7b997101a443394`; existing immutable split
  12 discovery participants/15 scans for fitting and 5 locked-test
  participants/8 scans for one-shot evaluation only. The 5 exposed development
  participants/6 scans are excluded from fitting, selection, QA gating and
  evaluation. P0 role manifest SHA-256:
  `dc542c4fd490ddb9304e3060a8611cabe709d2770369dbe9fcfdd4e1dc9bc120`.
- **Training universes:** four fixed participant-grouped P0/P3 folds
  (`fold_seed=42`) partition the 12 discovery participants into four groups of
  three; for each universe `u=0..3`, the **9 discovery participants outside**
  the held-out group form the fitting universe. All four universes are used;
  no discovery participant is ever used from the locked-test or development
  roles.
- **Primary budget/families/arm:** `B=1440` target frames per condition;
  primary feature families `band_power` (520-d) and `pretrained_cbramod`
  (800-d frozen pooled); primary readout **Arm A matched selected-alpha**.
- **Primary allocation/placement:** **BIBD** participant allocation with
  **full-support** common-quantile temporal placement; 12 draws per universe;
  `N=3` uses 480 frames/participant and one BIBD block of 3 participants;
  `N=9` uses 160 frames/participant and all 9 universe participants
  (`3×480 = 9×160 = 1440`).
- **Primary endpoint:** participant-macro, ROI-macro common-reference NMSE on
  the five locked-test participants; primary interaction
  `I_confirm = [NMSE_BP(9) − NMSE_PT(9)] − [NMSE_BP(3) − NMSE_PT(3)]`,
  averaged over the four training universes and 12 draws within each test
  participant, then averaged equally across the five test participants.
- **Prespecified control/supporting conditions (same protocol, not rescue
  alternatives):**
  1. **Arm C-fixed complexity control `rho=0.01`** at `B=1440` (same primary
     universes/draws/placement/BIBD/families; no inner alpha selection;
     target effective df `kappa=rho*n_fit` = 14.4 outer at B=1440, mapped by
     training-only bisection; no alpha grid).
  2. **Supporting budget `B=720`** with the same placement/BIBD/families and
     both **Arm A selected-alpha** and **Arm C-fixed `rho=0.01`** controls
     (`L=240` at N=3, `L=80` at N=9; C-fixed target df = 7.2 outer).
  3. All other P3 exploratory cells (anchor placement, random-triples policy,
     fixed-alpha-10, C-selected complexity, 32-cell sweep) are **not** repeated
     as confirmatory conditions. Secondary metrics/descriptive diagnostics
     are reported only as prespecified secondary quantities and cannot replace
     the primary test.

**Explicit discovery-informed selection (do not hide):** the primary condition
is chosen after P1–P3 discovery evidence, so the locked test is a prospective
held-out **internal** check of a discovery-informed hypothesis, not a
pre-discovery preregistered external confirmation. Specifically: `B=1440` was
prespecified primary in P1/P3 (B=720 supporting); BP vs pretrained CBraMod was
the primary family contrast in P1–P3; full-support placement, BIBD pair-balance
and Arm A/C-fixed controls were selected/recommended based on P3 robustness
and P3's minimal-design recommendation. Other P3 cells had similarly negative
interactions, but no post-hoc selection of the locked-test target or locked
test performance is allowed; the chosen condition is fixed in P5-A before any
test access. The five-participant test cannot repair discovery selection bias
or establish population-level generalizability.

## 3. Exact data, feature and target contract (reproduce P0/P3 exactly)

- **EEG source/preprocessing:** pinned NeuroBOLT release `.set`/`.fdt`; exact
  26-channel locked order; `R149` scanner triggers; event-preserving 250→200 Hz
  resampling; full-scan zero-phase FIR 0.5-Hz high-pass; centered inclusive
  16-s window (`ends+1`, 3201-sample extended mean, retained samples
  `end-3200..end-1` = 3200 samples at 200 Hz); µV units with `/100` once for
  encoders; TR 2.1 s; 567 aligned frames/scan; common support frames
  **33–533 inclusive (501 frames)**. Exact formulas and order are frozen by
  [P4B_SOURCE_AUDIT.md](../p4/P4B_SOURCE_AUDIT.md) and the verified
  P0/P3/T1 code; no new filter/centering/resampling choices are allowed.
- **Features:** `band_power` = 520-d, five bands
  `(0.5–4,4–8,8–13,13–30,30–45 Hz)`, 4 ordered 4-s Welch blocks
  (`nperseg=400`, log max density `1e-12`), 26 channels, transpose/order
  `[time_block, channel, band]`; `pretrained_cbramod` = 800-d from official
  CBraMod revision `b9e961003214326972c567eff390e75b0287e32a` checkpoint
  `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178`,
  `proj_out=nn.Identity()`, `/100` scaling, channel mean then 4 ordered 4-s
  time-bin mean flatten. Existing verified training-role feature caches may be
  reused for the 12 discovery participants only after fresh hash checks; test
  features are not read/extracted until separately authorized and must be
  produced by the frozen same extractor with state/source hashes recorded.
- **Targets:** release-direct ordered DiFuMo-64 BOLD pickle columns (drop two
  global-signal columns, retain 64 ROI columns), 567×64 per scan, no
  additional target filter or normalization. No paper-native 0.15-Hz /
  per-run scaling path is mixed into this confirmatory protocol.
- **No new training/checkpoints:** frozen linear Ridge readouts only;
  zero new checkpoints, zero fine-tuning/neural training, and no re-extraction
  of training caches absent a failed hash/readiness gate.

## 4. Balanced N=3 versus N=9 allocation construction from the 12 discovery participants

- **Frozen universes:** use the existing four P0/P3 participant-grouped folds
  over the 12 discovery participants (`pilot/p0/guard.py::folds`, seed 42):
  sorted participant keys permuted with `numpy.random.default_rng(42)`, split
  into four consecutive groups of three validation participants; each
  universe `u` has the remaining **9 outer-fit discovery participants**. All
  scans of each universe participant remain in that role; scan choice is
  metadata-only.
- **Scan selection:** for each selected participant in universe `u`, use the
  lexicographically first scan ID among that participant's universe scans
  (metadata only, identical across families/budgets/N); one scan per selected
  participant per allocation. No outcome- or target-based scan selection.
- **N=3 balanced blocks:** freeze new metadata seed `20261221`. For each
  universe `u`, map the 12 blocks of the affine-plane 2-(9,3,1) design
  `AG(2,3)` (nine lines `y=mx+b` plus three vertical lines `x=c`) to the nine
  sorted universe participants using `numpy.random.default_rng(uint64(sha256(
  'p5-fold-order|20261221|u')[:8])).permutation(sorted_universe_participants)`.
  Each block has exactly 3 participants; across the 12 draws (`d=0..11`),
  every participant appears in 4 blocks and every unordered pair co-occurs
  exactly once. Draw `d` uses BIBD block `d` for N=3.
- **N=9 allocation:** for every draw `d`, N=9 uses all nine universe
  participants (every participant appears in all 12 draws); temporal
  placement varies by draw. Policy/allocation is identical across families and
  arms for a given draw/dataset (shared data configuration).
- **Full-support temporal placement:** length `L` per participant is 480
  (N=3, B=1440), 160 (N=9, B=1440), 240 (N=3, B=720), or 80 (N=9, B=720).
  Frozen common quantile
  `q = uint64(sha256('p5-start|20261221|u|d|participant')[:8]) / 2^64`;
  local support start `floor(q * (501 - L + 1))` (all valid starts inclusive).
  Segments are contiguous within 501 support frames, temporally nested across
  lengths for the same quantile, and never cross scan boundaries. Exact
  fitted frame budget checks `sum(L)=B`, distinct participant/scan counts,
  disjointness from locked test/development, and no target leak are mandatory
  before fitting.
- **Universe/draw count:** 4 universes × 12 draws × 2 N × 2 budgets = 192
  canonical allocated training configurations; with 2 families and 2 arms
  (A and C-fixed), **768 prespecified outer fit configurations** (384
  dataset-family combinations; Arm A additionally has three inner folds per
  dataset-family = 1,152 inner fit partitions). No adaptive extra draws.

## 5. Matched participant-grouped readout selection

- **Shared fitting primitive:** verified P1/P3/T1 Ridge convention only:
  train-only `StandardScaler` (unit population std, zero-variance columns
  scale 1), multi-output 64-ROI `Ridge(solver="svd", fit_intercept=True)`;
  actual penalty `alpha_actual = alpha_normalized * n_fit`; no target
  normalization fitted on evaluation/test data; predictions archived, then
  scored.
- **Arm A selected alpha:** on each allocated dataset (`u,d,budget,N`), sort
  the allocated participant set and form three contiguous validation chunks
  using `uint64(sha256('p5-inner3|20261221|' + '|'.join(sorted_allocated_participants))[:8])`
  with `numpy.random.default_rng(...).permutation(sorted_allocated_participants)`
  (N=3: 1 validation participant / 2 fit participants; N=9: 3 validation / 6
  fit). Each inner split fits scaler and target mean/variance only on the
  `2B/3` inner-fit allocated frames and scores the `B/3` allocated validation
  frames using inner-fit target variance, participant-macro ROI-macro;
  candidate normalized-alpha grid `numpy.logspace(-7,3,11)`; select minimum
  mean inner validation NMSE, tie lowest alpha; refit all `B` allocated frames
  at selected alpha on outer universe. Inner partitions depend only on the
  sorted allocated participant set (shared across families/budgets where
  participant sets match). Test/development targets are never loaded in any
  inner or outer fit/selection.
- **Arm C-fixed complexity (`rho=0.01`):** no inner selection. For standardized
  training features on the full `B`-frame outer fit partition, effective df
  `df(alpha_actual)=Σ_i s_i²/(s_i²+alpha_actual)` using that partition's
  singular values; target `kappa = 0.01 × n_fit` = **14.4 at B=1440** (outer
  n_fit=1440) and **7.2 at B=720** (outer n_fit=720); invert monotonically by
  300-step bisection on the fitting partition only, map
  `alpha_norm=t/n_fit`, refit all `B` frames; report achieved absolute df.
  No target/validation/test information enters mapping. (Inner frames are not
  used for C-fixed because it is a fixed-complexity control, not selected.)
- **Matched selection preservation:** identical allocated segments, scaling
  scope, 3-fold partitions, alpha/complexity formulas and common-reference
  metric are used for both feature families and both N conditions within each
  universe/draw; test targets never influence fit, scaling, alpha/complexity
  selection, target variance reference, feature extraction choices or QA
  exclusions.

## 6. Training-only common-reference NMSE and endpoint aggregation

- **Common reference (evaluator-only):** for each universe `u`, compute per-ROI
  reference variance `Var_{u,r}` from the full 501-frame support targets of
  **all scans belonging to the 9 outer-fit discovery participants** in that
  universe (training-role targets only; no locked-test, development or
  outer-held discovery target). This same training-only reference is used for
  every feature family, N, budget, arm and draw within `u`; it is never used
  in SVD/alpha/complexity selection or fitting. Perturbing/checking it must not
  change predictions/selected parameters.
- **Per-test-participant condition score:** for locked-test participant `t`
  (all their locked-test scans), representation `f∈{BP,PT}`, condition
  `N∈{3,9}`, universe `u`, draw `d`:
  `s(t,f,N,u,d) = mean_{scans of t}( mean_r[ MSE_{t,f,N,u,d,r} / Var_{u,r} ] )`;
  average over `u=0..3` and `d=0..11` to get `s(t,f,N)`; test participant
  interactions
  `I_t = [s(t,BP,9) − s(t,PT,9)] − [s(t,BP,3) − s(t,PT,3)]`;
  primary `I_confirm = mean_{t=1..5} I_t`. Each of the five test participants
  receives equal weight regardless of one versus two scans. Report raw MSE,
  budget-local NMSE, Pearson r, prediction variance, bias, R² and absolute
  `NMSE(N=3)−NMSE(N=9)` separately as secondary metrics.
- **Supporting/control summaries:** B=720 and Arm C-fixed values are computed
  under the identical endpoint aggregation; they are reported separately and
  cannot replace the primary condition or trigger a second confirmatory test.

## 7. Eligibility, evaluation isolation and one-shot stopping rules

1. **Pre-outcome freeze before any test access:** create a fresh versioned
   P5-B config/protocol freeze and readiness receipt binding code/config
   hashes, source release revision, P0 role-manifest hash, exact private
   locked-test allowlist (5 participants/8 scans), feature/target contract
   hashes, seeds, and authorization scope. No test signal/target/feature may be
   opened before PASS receipt.
2. **Technical QA without outcome peeking:** verify locked-test source
   checksums, 26-channel/ROI order, finite shapes, trigger/frame alignment,
   567 frames/scan and 501 support frames using predeclared technical checks
   only; do not exclude a test participant/scan based on prediction or target
   outcome. If predeclared technical validity fails, report and stop/review;
   never replace with development participants or alter thresholds.
3. **Evaluation isolation:** training universes use only 12 discovery
   participants/15 scans; test features/targets are isolated in a fail-closed
   private namespace and never enter any fit, scaling, inner/outer selection,
   complexity mapping, common-reference variance, feature/hyperparameter choice
   or QA decision. Development role is never loaded. Only frozen fit artifacts
   may be scored once; predictions/targets remain private; public outputs only
   anonymized aggregates.
4. **One-shot:** after the first locked-test scoring, no post-test tuning,
   feature swap, condition/draw/budget/arm switch, extra sweeps, participant
   exclusion or protocol change. Independent post-verification replay must
   pass before reporting; if it fails, stop and repair with preserved receipts
   and no outcome-based retuning. Stop after P5-B decision/report.

## 8. Authorization status

P5-A does not authorize execution. Any P5-B stage requires **separate explicit
reviewer authorization** for locked-test access (only 5 test participants/8
scans), frozen test feature/target extraction, bounded CPU/GPU/storage caps
and one-shot scoring; no development access, no external dataset acquisition,
no training/new checkpoints, no ACM MM modification. Until then, stop.
