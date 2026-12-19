# TIL-1P P4 — Independent Verification and Negative-Test Report

**Date:** 2026-12-18
**Branch / Worktree:** `codex/acmmm-mm11` / `.work/acmmm-mm11`
**Scope:** Independent replay and fail-closed verification of the frozen P3 HAC factorial assessment (`acmmm/til/TIL_1P_PRE_SCORE_PROTOCOL_FREEZE.md`, SHA-256 `c7324bbaff0b1858973ffb900cef691c549b2ece1f9725f40472ca39c61a7d06`).
**Verified Outcome:** **`VERIFIED`** — replay decision **`MIXED OR INCONCLUSIVE EVIDENCE`**, `representation_screen=false`, `readout_screen=false`.

## 1. Replay Implementation and Independence

- Replay module: `acmmm/til/verification/til1p_hac_replay.py` (SHA-256 `09f941df02b47a81ab56c7eea5e579412ca148341ef36f8b699a1ffc9ed4b61b`).
- Replay avoids importing production model, metric, selection, or runner modules (verified by AST negative test `test_22_no_production_imports_in_replay`); only NumPy, SciPy, and standard-library loading/parsing code are used.
- Inputs checked against hashes and receipts:
  - `til1p_hac_assessment_private_v1.json` SHA-256 `38707de260eecf609aa6e347aece9f9230acc6bad69a45e363a43f58d98a969a` (15,122,402 B).
  - `til1p_hac_predictions_private_v1.npz` SHA-256 `0949142959e3702e7080a704f2cb596f184f1c6e1d2a916eecaa17e5dbb24fd6` (28,629,770 B), manifest SHA-256 `89f9663a5a3aeb7e6fc30d795fcf5b057087dac4cbfd5fa824c08a01c5f52833`.
  - `til1p_hac_assessment_public_v1.json` SHA-256 `2b93c827c5e244f178bacb5d96b13c70dc8c4a3bf266bb141540412284359e7b` (3,734,270 B).
  - Feature interface manifest SHA-256 `2bdb201090e6fb83a3658b878714d26de2da312e6acd6e3333857102342c9e79`; feature catalog SHA-256 `12e152861b7058419eaa38637c9cb5182bcc75a133de0c04e1700de64ec5b854`.
  - Approved readout source `models_v3p.py` SHA-256 `54a01e47f2f184785db0fc80ebe557f2f5238ceb9d395100dac7e5e34e0df1aa`.
- Independent float64 recomputation covers:
  - all 10 metric keys per role/model/fold (unclipped/clipped micro/group/class-balanced NLL, Brier micro/group, balanced accuracy, macro-F1) from stored logits and labels;
  - source-select-only comparator selection (`selected_uni`, `selected_add`) and decomposition identities (`U`, `I`, `M`, `I_temp`, `I_lowrank`, `I_residual`);
  - source-select temperature calibration (`logT ∈ [-3,3]`) and frozen boundary/near-flat behavior;
  - EMAP gaps from persisted subset/projected logits, CC donor verification and shifts, group-paired vectors/aggregates, all factorial contrasts, screening criteria, partial-signal rows, final decision, and public/private summary consistency;
  - role/sample/group identity leakage checks, donor role-closure checks, feature/task/timing contract checks, feature hashes, model-state file hashes, and non-finite checks before tolerance comparisons.
- Representative provenance verification (seed `0`, all 3 configs × 4 interfaces × 8 approved models × 5 prediction roles = 480 forward predictions; 12 saved-state folds) reloads each saved PyTorch state file, recomputes source_train-only normalization statistics, re-runs the forward graph, and compares against stored private predictions (tolerance `1e-4`).

## 2. Replay Results

Final replay receipt: `acmmm-data/til1p-results/assessment_v1/til1p_hac_replay_receipt_v1.json` (SHA-256 `5ff8cfa9fc41a4cf8d206c34de1260fd6aba348c90df3a5b7cd40587594b146b`).

| Check block | Checks | Max absolute difference | Tolerance | Status |
|---|---:|---:|---:|---|
| Core numerical/gate replay | `96,239` | `0.0` | `1e-6` | PASS |
| Representative forward provenance | `528` | `7.62939453125e-06` | `1e-4` | PASS |
| Total value checks | `96,767` | `7.62939453125e-06` | within respective tolerances | PASS |
| Gate checks | `61` | — | exact | PASS |

- `status: VERIFIED`; `all_within_tolerance: true`; replay decision `MIXED OR INCONCLUSIVE EVIDENCE` matches the stored P3 decision; `representation_screen=false` and `readout_screen=false` match.
- Provenance verified `12` seed-0 state files and `480` forward prediction arrays; normalization statistics were independently recomputed source_train-only for all 12 folds and matched stored hashes.
- Slurm jobs: initial final-code replay job `15448649` (`4` CPUs, `00:02:43`, exit `0:0`) completed with the same data; after receipt-accounting refinement (`n_core_value_checks`/`n_provenance_value_checks`/`max_abs_diff_core` fields only) the final provenance job `15448657` (`4` CPUs, `00:02:04`, exit `0:0`) produced the receipt above. No replay check criterion or tolerance was changed between the two successful jobs.

## 3. Fail-Closed Negative Tests

Command: `PYTHONPATH=. OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m unittest discover -s acmmm/til/tests -v` (full suite; P4 module subset verified in that log).

- P4 module `acmmm/til/tests/test_til1p_hac_replay.py` (SHA-256 `60b4695d1db0c7681fad9f2b99e55e0d498111547d7ece01d0c8e993eaa91e2e`) contains `23` tests: `22` fail-closed negative cases plus clean replay, and no-production-import AST audit. All `23/23` passed in the final full-suite run.
- Covered categories (all raise `ValueError` fail-closed as expected):
  1. metadata/sample identity mismatch;
  2. group identity leakage;
  3. invalid timing/interpolation protocol;
  4. CC donor role leakage;
  5. wrong comparator selection;
  6. missing configuration;
  7. missing interface;
  8. non-finite learned logits;
  9. non-finite stored metric;
  10. temperature outside frozen bounds;
  11. EMAP gap corruption;
  12. CC shift corruption;
  13. group-paired vector corruption;
  14. group aggregate corruption;
  15. aggregate corruption;
  16. factorial contrast corruption;
  17. screening gate alteration;
  18. final decision alteration;
  19. corrupted NPZ artifact-manifest hash;
  20. corrupted model-state hash;
  21. missing required prediction key;
  22. production-module import ban in replay source.
- Test development corrections (after initial failures, before final passing suite):
  - test 5 originally mutated `selected_add`, which correctly triggered the more specific `Frozen residual base mismatch` before reaching comparator-selection validation; it was changed to mutate `selected_uni` so the targeted `Comparator selection mismatch` message is exercised (the original mutation still fail-closes).
  - test 21 originally failed at the NPZ manifest checksum because the helper altered the NPZ without updating the synthetic test manifest; the test now updates the test-local expected manifest hash so the missing-key branch is specifically exercised. No production data or verification rule was relaxed.
  - replay development additionally fixed expected source-select NLL keys (the runner stores the seven fitted models; `frozen_selected_add_plus_res` is not trained/selected in source-select NLL storage) and an early missing-interface validation path.

## 4. Complete Test Suites

| Suite / environment | Command / environment | Result | Time |
|---|---|---|---|
| `acmmm/til/tests` (system Python 3.11 with torch/numpy/scipy) | `PYTHONPATH=. OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m unittest discover -s acmmm/til/tests -v` | `Ran 99 tests ... OK` (exit `0`), including all `23` P4 tests | `246.007s` |
| `acmmm/tests` (documented `venv-nifti` Python) | `PYTHONPATH=. OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 /.../mm2f-work/venv-nifti/bin/python -m unittest discover -s acmmm/tests -v` | `Ran 164 tests ... OK` (exit `0`) | `17.502s` |

No test failures remain in the final runs.

## 5. Preserved Deviations and Post-Run Aggregation Fix

- During P3 post-processing, the persisted private/public JSONs contained `32` non-finite `sd` fields for class-conditional group-macro shift aggregates where a selected additive comparator was present in only one seed (`len(per_seed)==1`): `_sd` used sample SD with `ddof=1`. Pre-fix JSONs were preserved unchanged under `acmmm-data/til1p-results/assessment_v1/pre_sd_fix/` (private pre-fix SHA-256 `1e1db7c86efce7f5f098cb32f336aa0792f05bcac39685e64d6e5fade9bde085`; public pre-fix SHA-256 `afc5afdb837015ddfea13ba2d9097d160a822a72d5e21c106e49588e6e99bf70`).
- The aggregation helper `_sd` was patched to return `0.0` for `len(vals) <= 1`, and only the affected `sd` fields in the private/public JSONs were set to `0.0` after asserting the single-entry list. No mean, logit, prediction, metric, contrast, screening criterion, or decision was changed; the replay independently verified every stored value and the decision (`96,239` core checks exact `0.0`). The post-patch P3 runner SHA-256 is `047d37ff21e737a1a6b0213eccc345df83cb02dfef05246e6cc46ba019751362`.
- No historical P1/P2 artifacts were modified. No P3 scoring rerun was needed for this aggregation-only fix; both pre-fix and post-fix JSONs are retained privately and the pre-fix deviation is recorded here.

## 6. Limitations and Scope

- Verification establishes numerical/artifact consistency, frozen-contract adherence, source-only provenance, and representative forward-state reproducibility; it does not turn the development screen into confirmatory inference or resolve HAC physical group independence/timing limitations.
- TIL-2 remains blocked; no TIL-2 work was started.
