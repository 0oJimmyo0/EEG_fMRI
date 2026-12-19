# P4 — Statistical Analysis Plan (Proposed, Pre-Outcome Freeze)

Status: **PROPOSED — NOT AUTHORIZED FOR EXECUTION**. Frozen before any
external outcome access for the primary test in `P4_PROPOSED_PROTOCOL.md`.
Single primary endpoint, criterion, uncertainty procedure, secondary controls
and failure interpretation are fixed here; no adaptive threshold, budget,
condition or outcome-based selection is permitted.

## 1. Unit of analysis and primary endpoint

- **Participants** are the independent analysis unit. Draws, temporal windows,
  ROIs (64), training universes and cells are repeated/correlated
  measurements, not independent subjects.
- **Participant-level condition score:** for evaluation participant `i`,
  representation `f ∈ {BP, pretrained_cbramod}`, allocation `N ∈ {3,9}`,
  training universe `u=0..9`, draw `d=0..11`:

  `s(i,f,N,u,d) = (1/64) Σ_{r=1..64} MSE_{i,f,N,u,d,r} / Var_{u,r}`

  on the participant's fixed 120-frame evaluation support, where `Var_{u,r}`
  is the ROI `r` target variance computed from the 9 training-universe
  participants' full 120-frame supports (training-only common reference).
  Average over `u` and `d`: `s(i,f,N) = mean_{u,d} s(i,f,N,u,d)`.
- **Participant interaction:** `I_i = [s(i,BP,9) − s(i,PT,9)] −
  [s(i,BP,3) − s(i,PT,3)]`.
- **Primary estimand / test:** `I_ext = mean_{i=1..N_eval} I_i` over untouched
  evaluation participants (`N_eval = 12` if all 22 NATVIEW participants
  qualify; 10–11 if 20–21 qualify; stop/review if <20 total or <10 eval).
- **Single confirmatory criterion (frozen, not lowered):**
  1. `I_ext < 0`;
  2. `|I_ext| ≥ 0.01`;
  3. ≥75% of evaluation participants have `I_i < 0` (≥9/12 for 12 eval;
     `ceil(0.75 N_eval)` in general);
  4. conditional evaluation 95% CI for `I_ext` has upper bound `< 0`.
  Criteria 1–3 alone are the **descriptive practical screen**; criterion 4 is
  required to label the result **confirmed external transport**. Failure of
  criterion 4 with 1–3 satisfied is reported as directional/underpowered, not
  confirmed.

## 2. Sampling units, averaging and missing data

- All draws (12 BIBD blocks) are averaged within participant/universe before
  participant inference; draw-level values are descriptive sensitivity only.
- All 64 ROIs are averaged into the ROI-macro metric before participant
  inference; ROI-specific values are descriptive.
- No per-draw or per-window significance test is treated as an independent
  replication. No p-hacking over budget, placement, arm, family or subsets is
  permitted; only the pre-registered primary contrast is confirmatory.
- Eligibility is decided before outcome access using metadata/QC only
  (boundary-free ≥120 contiguous aligned frames, 26 channels, finite values,
  resolved triggers/dummy volumes). Excluded participants are reported with
  reasons before outcomes; no replacement or outcome-dependent exclusion is
  permitted. If eligibility yields <20 participants or <10 evaluation
  participants, stop and request reviewer decision; do not alter the protocol.

## 3. Confidence intervals and uncertainty (two components)

### 3.1 Conditional evaluation uncertainty (primary inference)

Evaluation participants are independent of training and untouched. Conditional
on the frozen fits/ensembles (all 10 training universes, 12 draws per
condition), compute 10,000 paired bootstrap resamples of the `N_eval`
evaluation participants (`I_i` resampled with replacement using fixed seed
`p4-bootstrap-eval|20261220`), recomputing `mean(I_i)` per resample; report
the 2.5th and 97.5th percentiles as the 95% CI. Also report
leave-one-evaluation-participant-out range, per-participant table (anonymized
sorted values publicly), number negative, and paired sign-flip/permutation
p-value descriptively. This interval quantifies held-participant variability
given the fits; it does not capture training-pool refitting uncertainty.

### 3.2 Training-pool uncertainty (descriptive sensitivity)

- The 10 training universes are leave-one-training-core-participant-out
  variants (overlapping, sharing 9 of 10 core participants). Report `I_u` for
  each universe (averaged over draws and evaluation participants), the range
  across universes, and leave-one-universe-out mean range. Do not treat
  universes as independent subjects.
- A hierarchical sensitivity bootstrap resamples evaluation participants and
  training universes jointly (10,000 resamples; `p4-bootstrap-hier|20261220`)
  and reports the combined percentile interval as a **descriptive sensitivity
  interval**, explicitly distinguished from the conditional evaluation CI.
- Training-core composition is limited to 10 participants; uncertainty about
  a broader training population cannot be reduced by draws or windows. Report
  this limitation with every claim.
- All 12 draws are condition replicates nested within participant/universe;
  they are not bootstrap units and do not inflate effective sample size.

## 4. Participant-level precision / power assessment

Using the 32 P3 cells' participant-level interaction distributions as a
same-cohort planning proxy (not an external estimate; no guarantee of
transport), the median participant-level SD across cells is **0.03752**
(mean 0.04081, range 0.02231–0.06379) with negative cell means
`-0.07283..-0.02664`. Under a two-sided alpha=0.05 paired normal/t
approximation with independent evaluation participants (conditional, ignoring
training-pool uncertainty and assuming similar SD):

| Evaluation n | 80% power MDD in `|I|` | Power at 0.01 | 0.02 | 0.03 | 0.04 | 0.05 |
|---:|---:|---:|---:|---:|---:|---:|
| 12 | **0.0303** | 0.15 | 0.46 | 0.79 | 0.96 | 1.00 |
| 10 | **0.0332** | 0.14 | 0.39 | 0.72 | 0.92 | 0.99 |

Implications:
- The design is powered to detect a P3-sized effect (~0.04) with high nominal
  probability, but only ~46% at 0.02 and ~15% at the historical practical
  threshold 0.01 for n=12. The threshold is **not lowered** and a point
  estimate ≥0.01 without an excluding-zero CI is not confirmatory.
- The duration-scaled external effect may be smaller than P3's effect; this is
  a precision limitation of the independent cohort, not a reason to change the
  threshold or add exploratory conditions. Report the CI and both confirmed/
  non-confirmed interpretations honestly.
- Training-pool uncertainty may widen intervals; the leave-one-core-out
  sensitivity is mandatory.

## 5. Secondary endpoints and controls

- **All four feature families** (primary BP, pretrained CBraMod; secondary
  random CBraMod, pretrained LaBraM) report the same normalized MSE, raw MSE,
  Pearson r (`mean_r` across ROI/time), prediction variance, bias, absolute
  allocation benefit `Δ_N(f)=mean_i[s(i,f,3)−s(i,f,9)]` (positive means N=9
  better), and ranking of representations at N=3 vs N=9.
- **Ranking reversal:** compare BP vs PT at N=3 and N=9 per participant/universe;
  descriptive indicator that the ordering flips between N=3 and N=9 (positive/
  negative sign change), reported with counts; not a separate confirmatory test.
- **Secondary control interactions** (arm A, descriptive): BP vs random
  CBraMod, pretrained CBraMod vs random CBraMod, BP vs pretrained LaBraM;
  arm C-fixed robustness for primary BP vs pretrained CBraMod. They are not
  multiplicity-adjusted confirmatory tests and cannot rescue a failed primary
  test. If random CBraMod mimics pretrained CBraMod, do not claim a
  pretraining-specific effect; if LaBraM differs, discuss cross-backbone
  heterogeneity.

## 6. Failure interpretation (pre-registered)

After the primary test, classify exactly one of:
1. **Confirmed external transport** — criteria 1–4 pass and training-pool
   sensitivity (universe range/leave-one-universe-out) does not show a sign
   reversal or materially contradictory pattern; claim is limited to
   BP vs pretrained pooled CBraMod at B_ext=360, full-support, BIBD, arm A.
2. **Directional but not confirmed** — criteria 1–3 pass but criterion 4
   fails; report as suggestive/underpowered, no confirmatory claim; do not
   rerun or lower threshold.
3. **Inconclusive interaction with absolute allocation benefit** — primary
   interaction not confirmed, but absolute benefit `Δ_N` is positive and
   consistent for at least one representation (report exact counts/CIs; no
   post-hoc promotion of a representation as primary); narrow the
   representation-dependent allocation claim.
4. **Non-replication / failure** — `I_ext ≥ 0`, or `|I_ext| < 0.01`, or
   <75% negative participants, or CI includes 0 with wrong direction; report
   failure and narrow/withdraw the external transport claim. Do not initiate
   further same-cohort sweeps or substitute a new cohort without separate
   approval.

Secondary controls/ranking reversal may inform interpretation but do not
change the primary classification. Any deviation (e.g., <20 eligible, missing
triggers, atlas/checkpoint parity failure) is a stop/blocker requiring
reviewer action before outcome access.

## 7. Reporting and reproducibility requirements

- Freeze `P4_PROPOSED_CONFIG.json` (updated only with versioned approval),
  source hashes, checkpoints, role manifest, exact provider allowlist, seeds,
  code/config readiness receipt, and independent post-verification replay.
- Report all participants (ineligible reasons before outcomes), all condition
  metrics, per-participant anonymized values, per-universe/draw descriptive
  summaries, conditional and hierarchical sensitivity intervals, and exact
  tolerances. Public artifacts must exclude participant/scan identifiers, raw
  signals, predictions, private manifests, credentials and checkpoints.
- Independent post-verification must re-derive target/feature caches, replay
  predictions from archived parameters/SVDs, re-run effective-DF bisection and
  inner selections, check archive hashes, and verify no evaluation target
  leaked into scaling/selection. Only then may any result be marked verified.
