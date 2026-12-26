# P2 Frozen Protocol — Selection-Controlled Robustness of Paired-Supervision Allocation

Status: **frozen before P2 scientific fitting** (2026-12-17). The P1 protocol
and artifacts remain unchanged. This version adds only the prespecified audits
and sensitivity arms below; any later change requires a new versioned protocol
and fresh readiness/verification receipts. Machine-readable settings are in
`P2_CONFIG.json`.

## 1. Question and scope

P1 reported a negative interaction between participant diversity N and model
family for paired EEG-to-fMRI supervision: with fixed target-frame budget B,
increasing N from 3 to 9 benefited band-power Ridge more than pretrained
CBraMod Ridge. P2 asks whether that finding is (A) reproducible under an
independent refit/accounting audit, (B) robust to matched three-fold inner
selection and fixed normalized-alpha sensitivity, and (C) robust to a new
balanced allocation draw with segments spanning the full eligible support.

P2 is a bounded historical training-role sensitivity study. It does not add
datasets, encoders, feature extraction, target preprocessing, model expansion,
or locked-test access. It makes no significance claim; all participant-level
summaries are descriptive because overlapping outer fits share participants
and draws are not independent subjects.

## 2. Frozen data and reuse contract

- Dataset release `dcec0d2c7fb2e8902b54f5b0245e847667937ea4`; P0 training-role
  manifest SHA-256 `dc542c4fd490ddb9304e3060a8611cabe709d2770369dbe9fcfdd4e1dc9bc120`.
- Only the verified 12 training participants / 15 training scans through the
  existing T1 loader and feature caches. Development and locked-test roles are
  never loaded.
- Support frames 33–533 inclusive (501 frames), TR 2.1 s, 64 release-direct
  DiFuMo targets. Four P0 participant-grouped outer folds (seed 42; 9 outer-fit
  and 3 outer-held participants each).
- Feature families and dimensions are frozen from P1: band power (520),
  pretrained CBraMod pooled (800), random CBraMod pooled (800), pretrained
  LaBraM pooled (800). No neural fitting or feature regeneration occurs.
- P2 does not modify any P1 code, config, receipt, archive, or result. P2-A
  reads P1 private outputs; P2-B reuses P1 allocations exactly.

## 3. P2-A — independent audit of P1

All 288 P1 configurations are audited without overwriting them.

1. **Independent final refit.** Reconstruct every P1 allocation from frozen
   metadata and verify exact equality to the stored allocation and archive
   SHA-256. Using raw allocated feature/target segments, an independent numpy
   ridge implementation (train-only standard scaling, centered target, SVD
   solve, normalized `alpha = normalized_alpha * n_fit`) refits the final
   outer model at the stored selected alpha and predicts every outer-held scan.
   Freeze tolerances before comparison: maximum absolute prediction difference
   `<= 1e-5` and maximum relative difference `<= 1e-5` (archives are float32;
   independent float64 refit is expected far below storage precision).
2. **Coverage accounting.** Recompute the actual EEG waveform coverage from
   the official 200-Hz, 16-s window (`tmin=-16`, `tmax=0`, crop 3200) and the
   verified trigger spacing of 420 samples. Distinguish target-frame budget
   `B`, unique target frames, waveform union `3200+(L-1)*420` samples =
   `16+(L-1)*2.1` s per participant, preprocessing support, and BOLD
   acquisition duration `L*2.1` s. P1 `unique_eeg_frames` is audited as a
   target-frame count, not raw EEG samples.
3. **Endpoint reproduction.** Independently recompute raw MSE, common-reference
   normalized MSE and participant aggregates from archived predictions and
   raw targets. Reproduce both primary interactions (B=1440 and B=720) to
   `1e-6`; report raw-MSE interaction and per-draw values as well.
4. **Selection diagnostics.** Summarize selected-alpha distributions by
   family/budget/N, boundary selections, inner curve best/second-best gaps,
   per-fold selected-alpha variability, and fold/draw interaction variability.
5. **Source identity.** Compare current P1 code hashes to the readiness receipt
   and record which files changed after the original matrix log. The original
   complete matrix log and the post-aggregation idempotent resume are separated
   so receipt regeneration is not confused with execution-time source identity.

If a material audit defect invalidates a P1 primary result, P2 stops and
reports it rather than proceeding to scientific progression.

## 4. P2-B — matched three-fold inner selection

Exact P1 allocations, outer folds, features, targets and outer evaluation
support are reused (4 folds × 3 draws × 2 budgets × N=3,6,9 × 4 families;
288 configs).

- Inner selection uses exactly **three** participant-grouped folds of the N
  allocated participants: the sorted allocated participants are permuted by
  `numpy.random.default_rng(uint64(sha256("p2b-inner3|20261218|fold|draw|budget|N")[:8]))`
  and split into three equal contiguous chunks of `N/3` validation
  participants (`2N/3` inner-training participants).
- Every inner split therefore trains on exactly `2B/3` allocated target
  frames and validates on exactly `B/3` frames regardless of N.
- Scaling (feature mean/std and target mean/variance) is fitted only on the
  inner-training allocated segments. For each alpha on the frozen 11-point
  grid, predict inner-validation allocated segments and compute
  participant-macro common normalized MSE using the inner-training target
  variance. The curve is averaged over the three inner folds; select the
  minimum (tie: lowest alpha).
- Refit scaling and Ridge on all B allocated frames at the selected alpha and
  evaluate outer-held scans exactly as P1. No outer-held target or non-allocated
  frame enters selection.

**Prespecified fixed-alpha sensitivity.** For band power and pretrained
CBraMod at N=3 and N=9, both budgets, all folds and draws, outer models are
refit at normalized alpha `1`, `10`, and `100` with no outer-alpha choice.
Every setting is reported; no favorable alpha is selected post hoc.

P1 leave-one-participant-out results are reused (not refitted) as the original
selection baseline. P2-B primary comparisons report both selection regimes.

## 5. P2-C — balanced full-support allocation sampling

New frozen sampling is run for the same 4 outer folds, budgets 720/1440,
N=3/6/9, and all four families: 9 balanced draws per fold (864 configs).

- **Participant balance and nesting.** For each fold, sort the 9 outer-fit
  participants and apply
  `rng(uint64(sha256("p2c-order|20261218|fold")[:8])).permutation(...)`. For
  draw `d=0..8`,
  N=3 uses positions `d, d+3, d+6` (mod 9); N=6 uses the N=3 positions plus
  `d+1, d+4, d+7`; N=9 uses all nine. Every outer-fit participant appears in
  exactly 3 draws at N=3 and 6 draws at N=6, and subsets are nested
  N=3 ⊂ N=6 ⊂ N=9. This is verified across all folds/draws.
- **Scan choice.** Exactly one outer-fit scan per selected participant using
  the lexicographically first `scan_id`; metadata only, identical across all
  families.
- **Full-support temporal segments.** For participant, fold, draw, the common
  deterministic start quantile is
  `q = uint64(sha256("p2c-start|20261218|fold|draw|participant")[:8]) / 2^64`.
  For segment length L (budget/N), `start = floor(q*(501-L))`,
  `end = start+L` in the 501-frame support. This uses the full eligible support
  rather than centering segments inside a 480-frame anchor. The same q is used
  at every L, so segments are temporally nested when a participant is selected
  at multiple N/budgets.
- Exact fitted-frame equality (`sum L = B`), N distinct participants/scans,
  no overlap with outer-held participants, nested temporal containment and
  role enforcement are verified before/during fitting.
- Matched P2-B three-fold inner selection is used for all P2-C configs.

## 6. Endpoints and interpretation

- Primary endpoint: participant-macro, ROI-macro common-reference normalized
  MSE (`mean_roi(MSE_roi / common_outer_train_variance_roi)`, averaged within
  participant over scans, then across the 12 participants). Raw MSE and
  budget-local NMSE are reported separately; they are not substituted for the
  primary endpoint.
- Primary interaction formula:
  `I = [NMSE_BP(N=9)-NMSE_PT(N=9)] - [NMSE_BP(N=3)-NMSE_PT(N=3)]`,
  where BP=band power Ridge and PT=pretrained CBraMod Ridge. Primary budget
  B=1440; supporting B=720.
- P2 robustness screen: negative interaction, `|I| >= 0.01`, and at least 9 of
  12 held participants directionally consistent (negative), under balanced
  sampling and matched three-fold selection. This is a prespecified pilot
  screen, not a significance threshold; no threshold is lowered or optimized.
- Report all conditions, per-fold and per-draw interactions, per-participant
  values (anonymized/sorted publicly), leave-one-participant-out influence,
  raw MSE, Pearson correlation, prediction variance, selected-alpha behavior,
  P2-B vs P1 selection differences, fixed-alpha matrix, and secondary controls
  (pretrained LaBraM and random CBraMod).
- Interpret uncertainty descriptively only. Draws/windows are not independent
  subjects and outer folds share a discovery cohort. If the interaction is
  robust, recommend one focused P3 mechanism experiment; if it weakens,
  diagnose whether selection, sampling, or both explain the change.

## 7. Verification and privacy

Before P2 fitting, fresh gates require: unit/regression tests, compile-all,
all P2-B/P2-C allocation checks (exact budgets, balance, nesting, metadata-only,
role enforcement), independent ridge parity and known-mapping replay self-test,
and a representative synthetic profile. A fresh `P2_READINESS_RECEIPT.json`
binds every P2 code/config source hash and P1 reused-source hash. The runner
refuses to fit without a matching PASS receipt. After fitting, independent
prediction-refit parity and archive hashes are checked. Public artifacts contain
no participant/scan identifiers, raw arrays, predictions, checkpoints, or
credentials; private outputs remain under the P2 private run directory.
