# P5-B1 — Independent Final Verification Report

Status: **PASS — separate read-only independent replay returned 0 errors; all
reported results matched independently reconstructed values within
pre-outcome-frozen `1e-12` tolerances with exact counts and exact frozen
classification.** No Stage E invocation, no second scientific scoring run,
no one-shot state modification and no post-exposure repair/rerun occurred.

## 1. Separation and read-only guarantees

- Independent verifier private script:
  `.work/runs/p5b0-confirmatory/p5b1_private/independent_final_verify.py`,
  SHA-256 `c89402dc7dbe232064e82aa3e414b76da98cfd24b2599edea0bcef25296856d7`.
  It does not import or call production P5-B0-R/P5-B1 scoring/statistics
  modules; it independently verifies target source checksums, decodes targets
  read-only, loads frozen predictions/references, recomputes metrics and exact
  tests/classification, and writes only its own private verification receipt.
- It did **not** invoke Stage E, did not alter one-shot state, did not create a
  second scoring summary/state/output run, and did not modify prediction files,
  target files, references or private results. One-shot state remained
  `SCORING_COMPLETE` as written by the single Stage E execution.
- Private verification receipt:
  `.work/runs/p5b0-confirmatory/p5b1_private/independent_final_verification_private.json`
  SHA-256 `f0bff40f9e44c64b0da455ee96e71673634edef24e3f43d90f75859dd0013e6d`;
  status `INDEPENDENT_FINAL_VERIFICATION_PASS`; wall 15.70 s, CPU 15.59 s.
- Pre-outcome-frozen tolerances (fixed in
  [P5B1_PRE_ACCESS_READINESS.md](P5B1_PRE_ACCESS_READINESS.md) before any
  outcome access): metric/aggregation/interaction absolute & relative
  tolerance `1e-12`; prediction coverage exact; exact sign-flip pattern counts
  `32` and one-/two-sided counts/p-values exact; bootstrap seed `20261221`,
  `10,000` resamples, theoretical `126` unique multisets and statistic
  agreement within `1e-12`; classification exact label; no second Stage E run.

## 2. Independently verified inputs and coverage

- Bound evaluation config SHA-256
  `20a6c884b87fbdcc78f96d84eb754d17021dd5f5291456a81377ac20110010b8` and
  private allowlist SHA-256 `56e32f14…c7bf54f` verified.
- Stage E private scoring summary SHA-256
  `c69fb939512aa2c3ebdf6ee6891e2fb501f0fabdb4a28bea907185fce527447a`
  (`191,233` B), one-shot state and execution ordering verified read-only:
  complete prediction freeze before target loader; checksum verification
  before each target decode; target decode/QA complete; no target archive.
- Prediction coverage independently verified: **768/768** prediction files
  hash/size exact, total **1,578,146,304 B**; 384 band-power/384 pretrained
  CBraMod; 384 B720/384 B1440; 384 Arm A/384 Arm C-fixed; each file exact
  keys/scan IDs/`501×64` float64 finite arrays; all 768 accepted fit artifact
  hashes/sizes exact; exact grid metadata matches fit manifest.
- Target QA independently verified on all 8 locked-test scans/5 participants:
  target `.pkl` source SHA-256 verified against bound release metadata before
  decode; DataFrame global-column drop; ordered DiFuMo-64 digest
  `4dfb892b…ea443`; row count/trigger/frame alignment; finite selected targets
  `(567,64)` → support `(501,64)`; complete 8-scan coverage; no target archive.
- Feature timing from Stage C verified for all 8 scans: 567 contiguous frames,
  trigger spacing 420±2; Stage C feature archive SHA-256
  `064db743…6f27` matches summary/receipt; accepted reference variance arrays
  (`41c7d4b3…772991`) and frozen budget-local archive/metadata
  (`14ce89d5…7f283f3`/`ff14423e…bfb7f`) hashes/coverage/shape/finiteness
  independently verified; allocations SHA-256 `abde39d6…faaa89` verified.

## 3. Independent reconstruction and cross-check

The verifier independently computed per-scan metrics from frozen predictions,
independently decoded targets and accepted reference/budget variances:
`mse`, `rmse`, `normalized_mse` (ROI-macro common-reference NMSE),
`budget_local_nmse`, `pearson_r`, `prediction_variance`, `bias`,
`r2_evaluation_mean`, `r2_training_mean`, `target_variance`,
`residual_variance`. It independently aggregated scans within participant then
participants equally (participant-macro), reconstructed all four conditions
`BP_N3`/`BP_N9`/`PT_N3`/`PT_N9` for each arm/budget, all universe/draw unit
metrics, all interactions, absolute N3→N9 benefits, representation rankings
and strict reversal counts, achieved alpha/effective-df summaries, exact
32-pattern rational sign-flip (one-/two-sided counts/p-values), deterministic
participant-cluster bootstrap (whole participant histories; seed `20261221`,
`10000` resamples, `126` theoretical multisets, multiplicity retained),
descriptive summaries/non-confirmatory t-CI/LOO means and frozen
classification rule.

Cross-check against reported Stage E fields resulted in **0 errors**:
every reported numeric field matched within frozen `1e-12` absolute/relative
tolerance, categorical/count fields matched exactly, and classification
matched exactly. Independent primary result: interaction
`-0.02318298013940363`, classification
`INTERNAL_HELD_OUT_DIRECTIONAL_CONFIRMATION_BOUNDED`. Independent controls:
Arm A B720 `-0.050119370154905196`; C-fixed B1440 `-0.12887721719797268`;
C-fixed B720 `-0.08016929150074018`, matching reported values. No discrepancy
was observed; no material post-exposure defect required adjudication.

## 4. Scope/limitations

Independent verification confirms computational and statistical fidelity to
the frozen P5-A SAP for a bounded internal confirmation with five held-out
participants/eight scans from the same NeuroBOLT release. It does not
establish an independent external cohort, adequate statistical power, external
generalization or causal pretraining-specific advantage; exact sign-flip
assumes symmetry of participant interaction distribution around zero and
bootstrap has at most 126 distinct multisets (descriptive only). No
development payload/outcome, external dataset or ACM MM material was touched.
