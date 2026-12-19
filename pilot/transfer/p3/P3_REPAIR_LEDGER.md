# P3 Repair Ledger

Failures encountered during P3 implementation/verification are preserved here
with root cause, fix and re-verification. P1/P2 artifacts were never altered.
Private superseded evidence stays under
`.work/runs/p3-allocation-mechanism/archive_superseded_v1_small/` and
`analysis/`.

## R1 — Audit script family universe mismatch (implementation, pre-fit)

- **Symptom:** First `p3_audit.py` run rejected 432 of 864 P2-C results as
  "unexpected" and found only 432 results.
- **Cause:** Audit script expected only the 2 P3 primary families; P2-C has 4
  families (band_power, pretrained_cbramod, random_cbramod, pretrained_labram).
- **Fix:** Added `P2C_FAMILIES` with all four P2 families for the audit
  enumeration; expected count 4×9×2×3×4 = 864.
- **Verification:** Second run found/replayed 864/864 allocations, 864/864
  archive hashes, 0 mismatches. P2 artifacts untouched.

## R2 — Audit inner-fold field name (implementation, pre-fit)

- **Symptom:** Second audit run raised `KeyError: 'alpha_curve_by_string'` on
  stored P2-C `selection.inner_folds`.
- **Cause:** Verified P2-C stores per-inner-fold curves under
  `inner_val_normalized_mse` (not `alpha_curve_by_string`).
- **Fix:** Audit reads `inner_val_normalized_mse`; no modification of P2 data.
- **Verification:** Audit completed; selected-alpha inner agreement 58.4%
  reproduced from stored curves; `P3_AUDIT.json` written and later bound into
  the readiness receipt.

## R3 — Audit interpretation note pair count (documentation, pre-fit)

- **Symptom:** Initial audit prose draft said 6/36 unordered pairs ever
  co-occurred.
- **Cause:** Miscount; deterministic structure `d,d+3,d+6` gives three
  disjoint triples per fold, i.e. 3×3 = 9 observed pairs out of 36 (27 never),
  and 9 pairs repeated 3×.
- **Fix:** Audit script/data already computed 9/36; corrected findings text
  and `P3_P2_SAMPLING_AUDIT.md` / protocol. Re-ran audit so
  `P3_AUDIT.json` findings match computed structure; readiness receipt binds
  the corrected hash.

## R4 — Config JSON / aggregate test failures (implementation, pre-execution)

- **Symptom (a):** `test_config_json_matches_python` failed comparing JSON
  string keys `{"3":240}` with int-key representation, and expected top-level
  counts that live under `matrix`.
- **Fix (a):** Test compares string-key mapping and `matrix.labeled_config_count`
  / `matrix.unique_unit_count`; no config semantic change.
- **Symptom (b):** First `p3_aggregate.py` run after initial execution raised
  `expected 12 participants, got 3` in per-fold interaction construction.
- **Cause (b):** Each outer fold holds 3 participants; per-fold interaction is
  a descriptive 3-participant mean, while `_person_values` required all 12.
- **Fix (b):** `_person_values` accepts `expected_count=None` for per-fold
  rows and enforces identical participant sets across the four N/family terms
  in every fold. Fresh readiness receipt generated and runner resumed to
  regenerate a receipt-bound execution; aggregation PASSed 32/32 cells.
- **Verification:** 12/12 unit tests PASS; aggregate output used for analysis.

## R5 — Inner-partition seed payload mismatch (scientific replay failure; fixed and refit)

- **Symptom:** First independent postverify after initial execution returned
  **FAIL: 384/960 units** (every N=9 unit; 192 per family), 151 selected-alpha
  mismatches, max selection-curve abs diff **28.92** (tolerance 1e-6); all other
  checks passed (max abs prediction diff 2.38e-07, metric diff 0.0, DF diff
  0.0, alpha-norm rel diff 0.0, complexity target rel err 4.93e-16).
- **Cause:** `p3_fitting.inner_fold_partitions` called
  `deterministic_seed("p3-inner3", SEED, tuple(ordered))`, which stringifies
  the Python tuple (`"('sub..', ...)"`), whereas the frozen protocol/verifier
  payload is pipe-joined participant keys (`p3-inner3|20261219|sub..|sub..`).
  N=3 curves were unaffected by partition order (all 3 singleton-validation
  splits are averaged), but N=9 3-participant groupings differed. Predictions
  used stored selected parameters so predictions/metrics matched, while
  independent selection replay differed.
- **Fix:** Changed fitting seed call to
  `deterministic_seed("p3-inner3", SEED, *ordered)`; exact payload stringified
  in `P3_CONFIG.json` and `P3_FROZEN_PROTOCOL.md`; added regression test
  `test_inner_partitions_identical_for_same_participants` asserting explicit
  SHA-256 pipe-joined expected partition.
- **Invalidation/re-execution:** Archived superseded readiness receipt,
  execution receipt, failed postverify and first aggregate under private
  `analysis/`/`archive_superseded_v1_small/`; per AGENTS/fresh-audit rules
  deleted stale P3 private unit archives/results, regenerated the readiness
  receipt (new hashes; 12/12 tests, parity/profile/design PASS), refit all
  960 units from scratch under the new receipt (332.4 s wall, 0 resumed), and
  reran aggregation + independent postverify.
- **Verification:** Final postverify **PASS: 960/960 units**, 960/960 selection
  alpha/rho matches, max curve diff **0.0**, max pred diff 2.38e-07, max metric
  diff 0.0, max DF diff 0.0, target rel err 4.93e-16. Final results are those
  from the refit; no P1/P2 artifacts changed.
