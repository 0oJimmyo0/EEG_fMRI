# P3 Frozen Protocol — Allocation, Sampling and Readout-Complexity Decomposition

Status: **frozen before P3 scientific fitting** (2026-12-17). P1 and P2 code,
configs, receipts, archives and results remain unchanged. Machine-readable
settings are in `P3_CONFIG.json`; the required pre-fit audit of P2-C is in
`P3_AUDIT.json`. Any later change requires a new versioned protocol and fresh
readiness/verification receipts.

## 1. Question and scope

P2 found a negative representation-dependent allocation interaction at fixed
target-frame budget `B`: increasing participant count `N` from 3 to 9 reduced
NMSE more for band-power Ridge than for pretrained pooled CBraMod Ridge. P2
showed the finding survived matched three-fold alpha selection but was sensitive
to sampling design. P3 is an **explanatory decomposition**, not a screen-recovery
optimization. It asks whether the P2 representation-dependent allocation effect
reflects (i) participant-composition sampling, (ii) temporal placement of the
allocated segments, (iii) fitted readout complexity, or remains an unresolved
representation difference.

Scope limits: CPU-only; only the existing verified 12 training participants /
15 training scans and cached band-power (520-d) and pretrained pooled CBraMod
(800-d) features; 4 outer folds; `B=720/1440`; `N=3/9`; identical outer-held
evaluation support. No new neural training, encoder extraction, feature
regeneration, dataset download, development/locked-test access, or ACM MM
changes.

## 2. Pre-fit critical self-audit of P2-C (`P3_AUDIT.json`)

Before P3 fitting, all 864 P2-C private results were replayed and audited
without altering them:

- **Allocation replay:** 864/864 P2-C allocations reconstructed exactly and
  864/864 archive hashes verified.
- **Combination diversity:** P2-C N=3 positions `d, d+3, d+6 (mod 9)` produce
  only **3 distinct unordered triples per fold, each repeated 3 times**.
  Marginal appearance is balanced (each participant 3 times), but only **9 of
  36 unordered participant pairs** ever co-occurred (each participant met only
  2 of the other 8; observed pairs co-occur 3 times, 27 pairs never co-occur).
  N=6 similarly had 3 distinct 6-subsets repeated 3 times; pair co-occurrence
  was 3 for 27 pairs and 6 for 9 pairs rather than uniform. N=9 included all
  9 participants on every one of 9 draws (one set).
- **Temporal coverage:** P2-C varied start quantiles by draw for selected
  participants (3 distinct quantiles per participant at N=3), but
  `floor(q * (501 - L))` never reaches the final valid start slot
  (`observed max start = 500 - L`, one below the valid inclusive maximum).
  Mean union frame coverage per fold was 96.7–99.7% depending on budget/N
  (all-fold union 99.6–99.8%).
- **Selected alpha:** P2-C selected only 10/100/1000 (249/562/53 of 864), with
  **53 upper-boundary (`alpha=1000`) selections**. Inner-fold best agreed with
  the selected alpha on 58.4% of folds.
- **Effective Ridge complexity:** using
  `df(alpha_norm) = sum_i s_i^2 / (s_i^2 + alpha_norm * n_fit)`, selected
  effective df averaged 14.15 (median 6.73; fraction mean 1.33%). Effective df
  at the same normalized alpha differed strongly by family (e.g. at
  `alpha_norm=10`: band power df fraction 0.0156 vs pretrained CBraMod 0.0329;
  at `alpha_norm=100`: 0.0036 vs 0.0072) and by budget because actual penalty
  is `alpha_norm * n_fit` (twice as large at B=1440 as at B=720). The 53
  upper-boundary selections had effective df 0.45–0.78 (fraction ≤0.0011):
  they are near-mean readouts, not evidence that the largest grid point is an
  interior optimal complexity.

Interpretation: P2-C participant *marginal* balance was not combination
diversity. This is recorded as a **sampling-design limitation**, not an
automatic invalidation of P1/P2; P1/P2 findings and verifier receipts are
preserved.

## 3. Frozen P3 sampling 2×2 design

New seed `20261219`; outer folds unchanged (`fold_seed=42`); scan choice for a
selected participant is the lexicographically first outer-fit training scan
(metadata only); all policies use the same metadata-only scan choice.

- **Temporal placement** (`anchor` vs `fullsup`) uses the same common quantile
  per fold/draw/participant:
  `q = uint64(sha256('p3-start|20261219|fold|draw|participant')[:8]) / 2^64`.
  - `anchor` (centered-anchor): `start = floor(q*22) + (480 - L)//2`.
  - `fullsup` (full-support): `start = floor(q*(501 - L + 1))`, uniform over
    all valid start slots including the final boundary position.
  Both rules are temporally nested across `L in {80,160,240,480}` for the same
  quantile and coincide exactly at `L=480` (B=1440, N=3). Temporal nesting is
  verified exhaustively before fitting.
- **Participant allocation** (12 draws per fold per policy, metadata-only):
  - `random`: 12 distinct unordered triples sampled without replacement from
    the 84 3-subsets of the nine sorted outer-fit participants using
    `numpy.random.default_rng(uint64(sha256('p3-random-triples|20261219|fold')[:8])).choice(84, 12, replace=False)`.
  - `bibd`: the affine-plane 2-(9,3,1) design (nine lines `y=mx+b` and three
    vertical lines `x=c`, 12 blocks of size 3) mapped to sorted outer-fit
    participants by a fold-specific seeded permutation
    (`'p3-fold-order|20261219|fold'`). Every participant appears in 4 blocks;
    every unordered participant pair co-occurs in exactly 1 block.
  - `N=9` always includes all nine outer-fit participants under both policies
    and every draw.
- **Exact budgets:** `B=720`: 240 frames at N=3, 80 at N=9; `B=1440`: 480 and
  160. Every allocation has exactly `B` fitted frames, `N` distinct
  participants and `N` distinct scans, disjoint from outer-held participants.
- **Data-configuration deduplication:** labels differing only in sampling
  provenance but with identical canonical allocated data (fold, budget, N,
  frames, sorted participant/scan/segment bounds) share one fit unit, inner
  partitions and prediction archive. Frozen matrix: **1,536 labeled configs
  → 960 unique units** (240 per fold): N=9 random/BIBD policy pairs share 384
  units (768 labels), and B=1440/N=3 anchor/fullsup share 192 units (384
  labels). All deduplication identities are verified before fitting.

## 4. Frozen readout-complexity decomposition

All four arms use the same allocated segments, train-only scaling, 3-fold inner
participant partitions and outer refit frames within a unit.

- **Matched inner partitions:** sorted allocated participants are permuted by
  `uint64(sha256('p3-inner3|20261219|' + '|'.join(sorted_allocated_participants))[:8])`
  and split into 3 contiguous validation chunks (`N/3` participants,
  `B/3` frames); the remaining `2N/3` participants (`2B/3` frames) fit. The
  partition depends **only on the allocated participant set**, so identical
  participant sets across placement, budget, allocation policy or family use
  identical inner participant partitions. Inner scaling uses only inner-fit
  allocated frames; validation NMSE is normalized by inner-fit target
  variance.
- **Arm A — matched selected alpha:** existing 11-point normalized-alpha grid
  `logspace(-7, 3, 11)`; inner curve averaged over 3 folds; select minimum
  (tie: lowest alpha); refit all `B` allocated frames at selected alpha.
- **Arm B — fixed alpha:** normalized `alpha=10` with no outer-alpha choice.
- **Arm C — effective-DF-matched complexity:** define the penalized feature
  effective degrees of freedom under the existing P0/S1 convention
  `alpha_actual = alpha_norm * n_fit` for train-only standardized features
  `X` with singular values `s_i`:
  `df(alpha_actual) = sum_i s_i^2 / (s_i^2 + alpha_actual)`
  (unpenalized intercept excluded). Frozen complexity grid
  `rho in {0.001, 0.0025, 0.005, 0.01, 0.025, 0.05}` with target
  `kappa = rho * n_fit` (identical absolute target across families for a
  shared fitting partition; all targets strictly below training rank). For
  each fitting partition, invert the monotone df curve by 300-step bisection
  on that partition's singular values only (no validation or outer-held-out
  information) and map each target to normalized alpha `t / n_fit`. Inner
  selection uses the same 3-fold matched partitions and selects the minimum
  mean validation NMSE fraction (tie: lowest fraction). Outer refit maps the
  selected target on the full `B`-frame fit partition and refits all frames.
- **Arm C fixed `rho=0.01`:** prespecified fixed complexity target with no
  inner selection, mapped on the outer fit partition only. Fixed-complexity
  and selected-complexity performance are reported separately. No favorable
  outer-scored setting is selected or substituted.

## 5. Endpoints and aggregation

Primary metric: participant-macro, ROI-macro common-reference normalized MSE
(`mean_roi(MSE_roi / common_outer_fit_variance_roi)`), averaged over scans
within participant and then across the 12 outer-held participants (4 folds).
Raw MSE, budget-local NMSE, Pearson r, prediction variance, bias, evaluation/
training R², residual variance and residual spectral summaries are reported
separately.

- Primary interaction per cell (budget × placement × allocation policy × arm):
  `I = [NMSE_BP(N=9)-NMSE_PT(N=9)] - [NMSE_BP(N=3)-NMSE_PT(N=3)]`.
  `B=1440` is primary; `B=720` supporting.
- Decomposition endpoints: temporal-placement effect `I_fullsup - I_anchor`;
  allocation-policy effect `I_bibd - I_random`; placement × allocation
  interaction on `I`; selected-vs-fixed-alpha sensitivity `I_A - I_B`;
  complexity-matched interaction `I_C`; fixed-complexity interaction `I_Cf`;
  absolute N improvement `NMSE(N=3) - NMSE(N=9)` separately for band power and
  pretrained CBraMod (positive means N=9 lowers NMSE).
- Per-cell outputs include per-participant (anonymized sorted publicly),
  per-draw and per-fold interactions, leave-one-participant-out range, per-
  participant absolute N improvements, alpha-selection/complexity fractions,
  achieved effective df and boundary counts.
- The historical practical screen (negative `I`, `|I| >= 0.01`, at least 9/12
  participants negative) is reported for every cell **descriptively only**.
  No favorable P3 cell is promoted into a replacement primary result.
- P1/P2 verified values are reported as historical anchors. Draws, segments
  and outer folds are not independent subjects; all uncertainty is descriptive.

## 6. Scientific decision framework

After execution and independent post-verification, classify the evidence among
prespecified outcomes: (1) representation-dependent allocation robust to
sampling policy and readout complexity; (2) allocation effect explained by
readout regularization/complexity; (3) effect dependent on participant
composition or temporal placement; (4) inconclusive interaction but
reproducible absolute allocation effect for a representation; (5) unresolved.
Sampling sensitivity is not causal proof. Independent-cohort confirmation is
recommended only for a clearly specified interpretable finding, with the
smallest validation design stated. Any interpretation states remaining
evidence requirements and exact limitations.

## 7. Verification, privacy and stop rule

Before P3 fitting, fresh gates require: synthetic unit/regression tests,
compile-all, exhaustive allocation/design checks (exact budgets, distinct
participant/scan sets, BIBD pair balance, random triple distinctness, common
quantiles, temporal nesting, matched inner-fold budgets, deduplication),
independent numerical effective-DF/Ridge parity checks, replays of the P2-C
triple-repetition audit property, and a representative synthetic unit profile.
A fresh `P3_READINESS_RECEIPT.json` binds every P3 code/config hash, the
`P3_AUDIT.json` hash and reused T1/P2 source hashes; the runner refuses to fit
without a matching PASS receipt. After fitting, an independent replay refits
predictions at stored alpha/complexity parameters, re-derives inner selection
curves and effective df, replays allocations, metrics and unit deduplication,
and verifies archive hashes. Only public-safe verified artifacts are committed;
private predictions, results, participant/scan identities and analysis stay
under `.work/runs/p3-allocation-mechanism/`. Stop after P3 commit/push and
remote verification.
