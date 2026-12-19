# P4 — Proposed Independent Validation Protocol (P4-A Freeze)

Status: **PROPOSED / NOT AUTHORIZED FOR EXECUTION**. Drafted in P4-A from base
commit `64ac489568fe40ee58287077c9ac0e78bfb64454`. No acquisition, preprocessing,
feature extraction, model execution or fitting was performed. P4-B requires a
separate bounded authorization and fresh readiness receipts. This document,
`P4_PROPOSED_CONFIG.json` and `P4_STATISTICAL_ANALYSIS_PLAN.md` are the
pre-outcome freeze for the single primary external test. Do not modify after
external outcome access without a versioned protocol and reviewer approval.

## 1. Why exact P3 replication is infeasible

P3's primary condition B=1440 with N=3 requires **480 contiguous target frames
per participant** (`480 × 2.1 s = 1008 s = 16.8 min`). NATVIEW's resting run
is 10 min (TR 2.1 s, ≈286 TR slots), and the inspected NATVIEW recording has
10 boundary removals with a longest continuous EEG span of 358.168 s. Both
screened alternatives (ds003768, ds006040) also have <480 frames per run at
their TRs. Therefore exact B1440/N3 replication is impossible under the
no-concatenation rule. The primary budget is **not silently changed**;
instead P4 evaluates one pre-registered **duration-scaled external protocol**
and explicitly changes the estimand to the same representation × allocation
contrast at a shorter, feasible total target budget.

## 2. Cohort, roles and independence

- **Cohort:** NATVIEW resting-state (eyes-open) EEG–fMRI, original provider
  release (NITRC/FCP-INDI), task-rest, author-preprocessed derivatives; one
  deterministic rest run per participant (lexicographically first eligible
  session/run, metadata only, no outcome inspection).
- **Eligibility (pre-outcome, metadata/QC only):** author-preprocessed rest
  run with complete mapping to the frozen 26 standard EEG channels, finite
  EEG/target values after documented unit conversion, resolved boundary-aware
  R128 trigger ↔ BOLD volume mapping including dummy-volume policy, and one
  boundary-free aligned segment containing at least **120 contiguous valid
  target frames** after 16-s EEG history and edges. No imputation; no
  concatenation across gaps, runs or sessions. If >1 run qualifies, choose
  the lexicographically first run; no outcome-based choice.
- **Target size:** 22 participants; require at least 20 eligible participants
  (10 training-core + ≥10 untouched evaluation). If fewer than 20 qualify,
  **stop and request protocol review**—do not shrink the design or substitute
  another cohort after seeing outcomes.
- **Participant roles (metadata-only seed `20261220`):** sort eligible
  participant IDs; permute with deterministic seed
  `p4-role-split|20261220`; first **10 = training core**, remaining **12 =
  untouched evaluation group** (if 20–21 eligible, training core remains 10
  and evaluation has 10–11; never move a participant between roles). Role
  assignment is frozen before external outcome access. Training-core and
  evaluation participants are disjoint; evaluation targets are never used in
  normalization, alpha selection, complexity mapping or fitting.
- **Training universes:** 10 leave-one-core-participant-out universes, each
  containing exactly 9 training-core participants (`u=0..9`). This preserves
  the nine-participant allocation universe required for N=9 vs N=3 and the
  12-block pair-balanced design, while capturing training-composition
  sensitivity across all 10 core participants. Every training universe
  predicts the same untouched evaluation group.
- **Independence and overlap:** NATVIEW is an independent NKI cohort; no
  documented participant overlap with NeuroBOLT/VU discovery or with
  CBraMod/LaBraM pretraining corpus accessions (TUEG/TUAB/TUEV lineage).
  Exact pretraining sample-manifest overlap is not publicly provable and must
  be documented/confirmed in P4-B; the primary claim is BP vs pretrained
  pooled CBraMod, not a causal pretraining effect.

## 3. Feature/target contract (carried from verified P3/P0 sources)

- **Primary feature families:** `band_power` (520-d) and
  `pretrained_cbramod` (800-d pooled frozen). **Secondary controls:**
  `random_cbramod` (800-d pooled, architecture-matched random initialization
  frozen at seed `12345`, initialized state hash recorded) and
  `pretrained_labram` (800-d pooled frozen) to distinguish
  pretraining/architecture and cross-backbone effects.
- **EEG path:** read author-preprocessed 250-Hz EEGLAB `.set`; convert MNE's
  SI volts to µV **once** (BIDS sidecar says µV); match the exact 26-channel
  order of `pilot/transfer/d1/common.py`; resample 250→200 Hz; use
  R128 trigger-anchored 16-s windows (3200 samples at 200 Hz, inclusive
  endpoint convention) with 0.5–45 Hz band power bands
  `(0.5–4, 4–8, 8–13, 13–30, 30–45)` in 4×4-s Welch blocks (`nperseg=400`,
  log of max density 1e-12) and frozen CBraMod/LaBraM feature extraction
  exactly matching the verified P0/P1/P3 feature definitions. No additional
  data-dependent filtering or normalization. NATVIEW preprocessing (official
  pipeline 0.3–50 Hz, ASR/ICA) differs from the original NeuroBOLT release
  preprocessing; this is a documented external-cohort deviation, not a claim
  of preprocessing-identical replication.
- **Target path:** extract ordered **DiFuMo-64** ROI series from NATVIEW
  author-preprocessed MNI152 3-mm BOLD using the pinned official NeuroBOLT
  `making_difumo.py` procedure (nilearn `fetch_difumo(dimension=64,
  resolution_mm=2)`, `NiftiMapsMasker` detrend/standardize with motion
  confounds from the provider motion `.1D` file, drop global-signal columns;
  verify label order digest, spatial resampling/affine and finite values).
  TR=2.1 s; BOLD/EEG alignment via boundary-restored R128 event map after
  resolving per-run dummy-volume provenance. No extra target filter or
  evaluation-run normalization. Target scaling reference for each training
  universe is computed only from that universe's 9 training participants'
  full 120-frame support (never evaluation participants).

## 4. Frozen allocation, support and budget

- **TR = 2.1 s** (same as discovery). **Primary duration-scaled budget
  `B_ext = 360` target frames** per condition (quarter of B1440; total
  allocated target time 756 s = 12.6 min vs 3024 s for B1440):
  - **N=3:** `L_3 = 120` contiguous frames per participant = **252 s**;
  - **N=9:** `L_9 = 40` contiguous frames per participant = **84 s**;
  - ratio `L_3 : L_9 = 3:1` and exact budgets `3×120 = 9×40 = 360`
    preserved.
- **Participant support and placement:** for each participant choose the
  longest contiguous valid aligned target run (boundary-free, no missing
  triggers/targets); require length ≥120 frames. The frozen analysis support
  is the **centered 120-frame sub-block** of that run (ties: earliest start).
  This support is chosen before outcomes and defines both the training
  allocation support and the evaluation support (120 frames per evaluation
  participant). For draw `d=0..11`, participant `p` in universe `u`, common
  full-support quantile
  `q = uint64(sha256('p4-start|20261220|u|d|p')[:8]) / 2^64`,
  start `floor(q * (120 - L + 1))`: for L=120 start=0 (N=3 uses the full
  support); for L=40 start ∈ 0..80 (N=9 full-support temporal placement).
  The N=9 segment is therefore temporally nested inside the same participant's
  120-frame support/N=3 interval; no anchor arm, no concatenation.
- **Pair-balanced participant allocation:** on each 9-participant training
  universe randomize point-to-design-position mapping with deterministic
  metadata seed `p4-fold-order|20261220|u`; use the 12-block affine-plane
  `AG(2,3)` 2-(9,3,1) design (nine lines `y=mx+b` plus three vertical
  `x=c`). Each participant appears in 4 blocks; every unordered pair appears
  exactly once. **12 prespecified draws** per universe: draw d uses BIBD
  block d for N=3; N=9 always uses all nine universe participants. No
  outcome-based combination or temporal-location selection.
- **Data deduplication:** identical canonical data configurations (same
  universe, budget/N, frames and sorted participant/scan/segment bounds)
  share fits, inner partitions, SVDs and archives across feature families,
  arms and any duplicate draws; target expected unique units
  `10 universes × 4 families × 2 N × 12 draws = 960` fit units (exact
  deduplication count frozen in P4-B design receipt; no P3 32-cell sweep).

## 5. Readout arms (smallest design)

Within every unique unit, all arms use the same allocated segments, train-only
standardization and outer SVD.

- **Arm A — primary: matched three-fold participant-grouped alpha selection.**
  For the allocated participant set, sort IDs and determine inner partitions
  with deterministic metadata payload
  `p4-inner3|20261220|` + pipe-joined sorted allocated participants
  (`uint64(sha256(...)[:8])`), split into 3 contiguous validation chunks of
  `N/3` participants. Inner frame budgets are exact and matched:
  N=3 → fit 2×120=240 frames, validation 1×120=120 frames per fold;
  N=9 → fit 6×40=240 frames, validation 3×40=120 frames per fold. Select
  normalized alpha on the existing 11-point grid `logspace(-7,3,11)` by mean
  inner validation NMSE (inner-fit target variance; tie: lowest alpha).
  Refit on all `B_ext=360` allocated frames at selected alpha; outer alpha
  penalty convention is `alpha_actual = alpha_normalized * 360`.
- **Arm C-fixed — prespecified robustness control: fixed effective
  complexity `rho=0.01`.** No inner complexity selection. For standardized
  training features `X` with singular values `s_i`, effective df is
  `df(t)=Σ s_i²/(s_i²+t)` with actual penalty `t = alpha_norm * n_fit`;
  target `kappa = rho * n_fit` (`3.6` outer for n_fit=360; `2.4` inner for
  n_fit=240) solved by 300-step bisection on that fitting partition's
  singular values only; map to `alpha_norm = t / n_fit` and refit all 360
  allocated frames. No validation/outer-held-out information in mapping.
  Report fixed complexity separately from selected alpha. No favorable
  outer-scored setting is selected.
- Both arms are computed for all four feature families; primary inference is
  restricted to arm A / BP vs pretrained CBraMod. No P3 anchor/random-triples
  placement factors, no P3 full 32-cell sweep, no additional arms.

## 6. Endpoints and practical criterion

Primary metric: participant-macro, ROI-macro common-reference normalized MSE
on each evaluation participant's 120-frame evaluation support, using each
training universe's 9-participant training target variance per ROI. For
evaluation participant `i`, condition `c`, average normalized MSE over the 10
training universes and 12 draws; primary interaction:

`I_ext = [NMSE_BP(9) − NMSE_PT(9)] − [NMSE_BP(3) − NMSE_PT(3)]`

averaged over the evaluation participants. Negative `I_ext` has the same
direction as P3: N=9 relative to N=3 improves BP more than pretrained CBraMod.

**Frozen practical/confirmatory criterion (not lowered from P3):**
1. `I_ext < 0`;
2. `|I_ext| ≥ 0.01` (same historical magnitude threshold);
3. at least **75%** of evaluation participants have negative paired `I_i`
   (equivalent to ≥9/12 when 12 evaluation participants; rounded up for
   10–11); and
4. two-sided 95% participant-level paired bootstrap CI for `I_ext` has upper
   bound `< 0` (conditional evaluation bootstrap; see SAP).

All four are required for "confirmed external transport." Criteria 1–3 alone
are the descriptive historical screen; if the CI includes 0 the result is
reported as directional/descriptive, not confirmed. Report per-participant,
per-universe and per-draw results; raw MSE, normalized MSE, Pearson r,
prediction variance, bias; absolute allocation benefit
`NMSE(N=3)−NMSE(N=9)` per representation; representation ranking at N=3 and
N=9 and whether ranking reverses. Secondary controls (random CBraMod,
pretrained LaBraM) are reported separately as controls, not used to replace
the primary test.

## 7. Estimand change and interpretation

The external estimand is **not** `I` at B=1440 with 480/160-frame per-participant
windows. It is `I_ext` at `B_ext=360` with 120/40-frame windows (quarter-scale
total supervision, same 3:1 participant-vs-duration trade-off, same
pair-balanced allocation, full-support placement, matched inner selection
and fixed-DF control). It tests transportability of the sign/representation
ordering of the paired-supervision allocation contrast under shorter contiguous
windows; absolute NMSE levels and effect magnitudes are not directly
comparable to P3. Success confirms external transport at this duration-scaled
estimand, not exact P3 budget replication. Failure does not erase P3; it
limits generalization. No causal pretraining claim is licensed because P3
did not include random CBraMod/LaBraM controls and P4 secondary controls are
observational architecture/checkpoint comparisons.

## 8. Authorization boundary for P4-B

This protocol is frozen as a proposal only. P4-B must not begin until the
researcher approves a bounded acquisition/preprocessing/feature/primary-test
request with: fresh scoped audit receipt (`G0–G5`), exact provider allowlist
and byte cap, NITRC/institutional access confirmation, per-run timing/boundary/
dummy-volume qualification, channel/unit/atlas/checkpoint parity checks,
isolated private paths, CPU/GPU caps, and independent post-verification plan.
No new raw-data downloads, feature extraction, fitting, checkout/execution of
held-out data, changes to ACM MM artifacts, or access to locked NeuroBOLT
test signals occurred in P4-A.
