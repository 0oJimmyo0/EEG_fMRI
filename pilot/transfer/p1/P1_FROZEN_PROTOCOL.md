# P1 Frozen Protocol — Publication-Oriented Paired-Supervision Allocation Pilot

Status: **frozen before scientific execution** (2026-12-17). Any change to code,
configuration, folds, allocation rules, metrics, or data contracts requires a
new versioned protocol and fresh readiness/verification receipts. The frozen
machine-readable configuration is `P1_CONFIG.json`.

## 1. Question and bounded scope

Under a fixed total number of paired EEG–fMRI target frames, does allocating
that supervision across participant diversity (N=3/6/9 participants with
longer/shorter per-participant contiguous segments) versus per-participant
recording duration change out-of-participant prediction risk differently across
four prespecified model families:

1. `band_power` (520-d) + Ridge;
2. `pretrained_cbramod` (800-d frozen pooled) + Ridge;
3. `random_cbramod` (800-d frozen pooled) + Ridge;
4. `pretrained_labram` (800-d frozen pooled) + Ridge.

P1 is a bounded historical training-role pilot. It is not a universal scaling
law, observability-ceiling estimate, clinical claim, or publication-readiness
certification. P1 makes no significance-threshold claim; the practical screen
below is a prespecified pilot interpretation aid only.

## 2. Data contract and access controls

- Dataset: NeuroBOLT release revision
  `dcec0d2c7fb2e8902b54f5b0245e847667937ea4`; P0 role manifest SHA-256
  `dc542c4fd490ddb9304e3060a8611cabe709d2770369dbe9fcfdd4e1dc9bc120`.
- Only the existing 12 training participants / 15 training scans are loaded
  through the verified T1 role/cache loader. Development and locked-test data
  are never read or mentioned to any model. No new target filtering, feature
  extraction, encoder inference, or feature regeneration is performed.
- Targets: release-direct DiFuMo-64 BOLD, frames **33–533 inclusive**
  (501 frames per scan). TR = 2.1 s. Feature arrays align to the same support.
- Fixed outer folds: four participant-grouped folds from the verified
  training manifest (`outer_folds(scan_ids, seed=42)`), each with 9 outer-fit
  participants and 3 outer-held-out participants. Outer-held-out participants
  are strictly disjoint from outer-fit participants and partition all 12
  participants. All outer-held-out scans for a held participant are evaluated
  on the full 501-frame support.

## 3. Frozen allocation design

Total fitted target-frame budgets: **B=720** and **B=1440**. Prespecified
`(N, frames_per_participant)` table:

| Total budget | N=3 | N=6 | N=9 |
|---|---:|---:|---:|
| 720 | 240 | 120 | 80 |
| 1440 | 480 | 240 | 160 |

There are **3 prespecified draws** per outer fold. For each fold and draw:

1. Sort the 9 outer-fit participant IDs.
2. Permute them deterministically with
   `numpy.random.default_rng([20261217, fold, draw]).permutation(sorted_people)`.
   The nested participant subsets for N=3/6/9 are the first 3, 6 and 9 entries
   of this single permutation.
3. For each selected participant, choose exactly one outer-fit scan by the
   fixed metadata-only rule: the lexicographically first `scan_id` among that
   participant's outer-fit scans. No feature/target value is used in selection.
4. For each selected participant, compute a deterministic integer anchor
   `s in [0, 21]` of a maximal 480-frame window inside the 501-frame support:
   `int.from_bytes(sha256("p1-anchor|20261217|fold|draw|participant")[:8], "big") % 22`.
5. For segment length `L` (240/120/80 for B=720 and 480/240/160 for B=1440
   depending on N), place the segment centered inside the 480-frame anchor:
   local support start `s + (480 - L)//2`, end `start + L` in local support
   positions `0..500` (absolute frames 33..533). For L=480 the segment is the
   whole maximal window.
6. Verify exact fitted target-frame equality: `sum(participant lengths) = B`,
   exactly N distinct participants and N distinct scans, all segments inside
   support, one scan per participant, and zero overlap with outer-held-out
   participants. Shorter segments are temporally contained in longer segments
   for the same participant and anchor across budgets/N where the participant
   is selected.

Unique EEG coverage, target duration (`total frames × 2.1 s`), scan count
(=N) and participant count (=N) are recorded for every configuration.

## 4. Model fitting and selection

- Feature family arrays are read from verified existing caches; no additional
  neural or feature processing is introduced.
- For each outer fold, draw, budget, N and model family:
  - Fit every outer model using only the allocated segments for that
    configuration (exact budget frames).
  - Hyperparameter selection is participant-grouped leave-one-participant-out
    over the allocated N participants (N=3 has only 2 inner-training
    participants per inner fold; this instability is reported). Each inner
    validation uses only the held participant's allocated segment.
  - Candidate normalized-alpha grid: frozen T1 grid
    `np.logspace(-7, 3, 11)`.
  - For each inner fold: fit StandardScaler and target mean/variance using
    inner-training allocated segments only; fit Ridge with solver `svd`,
    intercept, `alpha = normalized_alpha * n_fit_rows`; predict the inner
    validation allocated segment; compute scan normalized MSE using the
    inner-training allocated-segment variance; aggregate participant-macro
    across LOO folds. Select the alpha minimizing mean inner validation
    participant-macro normalized MSE, tie-breaking by lowest alpha.
  - Refit scaler and Ridge on all allocated segments using the selected alpha;
    predict all outer-held-out scans on full 501-frame support.
- No scaler, mean, variance, coefficient, alpha, recipe or epoch is fitted or
  selected using outer-held-out targets or any frames outside the allocated
  fitting budget. Selection never uses the outer common reference variance.

## 5. Metrics and endpoints

- Primary normalization variance: **common outer-training reference variance**
  computed once per outer fold from the full 501-frame support targets of all
  outer-training scans (evaluator-only; never used for fitting or selection).
- Primary endpoint: participant-macro, ROI-macro normalized MSE
  (`mean_roi(MSE_roi / common_outer_train_variance_roi)` averaged within
  participant over scans if any, then equally across the 12 participants,
  averaged over the 3 prespecified draws for aggregate summaries). Every
  evaluated participant is normalized by the common outer-training variance,
  never by their own evaluation BOLD variance.
- Separately report raw MSE and budget-local normalized NMSE using only the
  variance of the allocated fit segments. Also report Pearson r, R²
  (evaluation-mean and training-mean denominators), bias, prediction variance,
  target/residual variance, and residual spectral energy bands.
- Primary interaction at B=1440:
  `I = [NMSE_BP(N=9) - NMSE_PT(N=9)] - [NMSE_BP(N=3) - NMSE_PT(N=3)]`
  where BP = `band_power` Ridge and PT = frozen pooled `pretrained_cbramod`
  Ridge, using draw-averaged participant-macro primary NMSE. B=720 is the
  supporting budget with the same formula.
- Prespecified practical screen: `|I| >= 0.01` **and** directionally
  consistent participant-level interaction in at least 9 of 12 participants
  after averaging draws (participant interaction computed from each
  participant's draw-averaged primary NMSE for the four conditions). This is
  a pilot practical screen, not a significance test or publication threshold;
  all endpoints, draws and participant distributions are reported regardless
  of screen outcome.
- Secondary endpoints: absolute allocation effect per model (N=9 vs N=3) at
  each budget; pretrained-vs-random CBraMod interaction
  `[NMSE_random(9)-NMSE_PT(9)] - [NMSE_random(3)-NMSE_PT(3)]`; recording-budget
  effect at fixed N (B=1440 vs B=720); LaBraM sensitivity; all metric fields;
  per-draw outcomes; participant-level averages (full IDs private only,
  anonymized distribution/summary public).

## 6. Verification gates before real fitting

1. Synthetic known-mapping recovery with planted linear mapping.
2. Exact participant/scan/frame budget equality and coverage records.
3. Deterministic sampling and nested-subset/nested-segment checks.
4. Participant-disjoint outer folds and inner LOO folds; no fitting or
   selection outside allocated segments.
5. Ridge feature scaling and alpha-grid parity with the verified T1 code.
6. Common-evaluation-normalization correctness and anti-self-normalization
   test; budget-local variance separately verified.
7. Independent metric and selected-alpha replay implementation, including
   pre-execution synthetic self-test and post-execution full-matrix replay.
8. Endpoint completeness and finite outputs.
9. Training-role access enforcement and non-train rejection.
10. Intentionally invalid participant/scan/frame sampler rejection tests.
11. Representative-config resource profile on CPU.
12. Fresh readiness receipt binding code/config/data/dependency hashes;
    `matrix_runner.py` refuses real fitting without a valid fresh PASS receipt.

## 7. Resources and reporting

CPU-only; no GPU training, no Slurm jobs, no new data. Track wall seconds,
CPU seconds, peak RSS and private archive bytes. Preserve all failures and
fixes in `P1_REPAIR_LEDGER.md`. Public artifacts must contain no participant
identifiers, scan identifiers, private manifest paths/contents, raw arrays,
predictions, checkpoints or credentials. Private immutable prediction archives
and detailed results live under `.work/runs/p1-paired-allocation/`.
