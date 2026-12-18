# TIL-1H Independent Verification Report (H5)

**Date:** 2026-12-18
**Branch / Worktree:** `codex/acmmm-mm11` / `.work/acmmm-mm11`
**Scope:** Independent replay of frozen-feature HAC H3/H4 artifacts, independent model-state forward provenance, fail-closed negative tests, complete repository test suites, and versioned receipts.
**Verdict:** **VERIFIED (implemented results and gates independently reproduced; mandatory verification passed).** This report verifies the implementation and negative empirical outcome; it does not convert the negative H3 interaction result into a positive qualification.

## 1. Independence and Fail-Closed Design

- Replay module: `acmmm/til/verification/til1h_hac_replay.py`.
- **No production metric/model-selection imports:** replay imports only Python standard-library modules, `numpy`, `scipy.optimize.minimize_scalar`, and runtime-local `torch`; it does **not** import `acmmm`, `models_v2`, `til1v_runner`, `til1h_hac_runner`, or the production EMAP wrapper. Official EMAP source (`emap.py` from the pinned reference checkout) is loaded directly by file path for independent functional non-additivity replay, and only after the saved-state forward path passes. `test_20_replay_has_no_production_metric_or_model_imports` parses the replay AST and fails if any forbidden production import is added.
- **Float64 computations:** logits and metric recomputation are cast to `float64`; softmax/NLL, clipping, group-macro aggregation, temperature fitting, Brier, bacc, macro-F1, ECE, EMAP comparison, group paired vectors, and decomposition gates are independently recomputed from stored artifact arrays. The primary NLL is recomputed before any tolerance comparison.
- **Reject non-finite before tolerance:** raw prediction logits are checked with `np.all(np.isfinite(...))` before metric computation; stored metric values are checked finite before computing absolute differences; stored temperatures are checked finite and positive before bounds; derived gates/descriptives reject non-finite arrays. This closes the failure mode where `NaN` comparisons against a tolerance could otherwise pass silently.
- **Binding to frozen inputs:** replay verifies actual SHA-256 of the frozen partition manifest, feature catalog, RGB feature array, audio feature array, partition audit, pre-score receipt, H2 baseline receipt, private predictions NPZ, private results JSON, and all 15 per-fit model-state files. Expected artifact identities are hard-coded/recomputed independently rather than trusted from the stored JSON alone.
- **Versioned receipts:** replay emits receipt `schema_version="til1h_hac_h5_independent_replay_receipt_v1"`, explicit `replay_mode`, `receipt_tag`, inputs hashes, gate summary, and verified value-check counts. Two tagged receipts are persisted (public-safe aggregate + private copy):
  - Metric/gate replay: `acmmm-data/til1h-results/hac_h5_replay_receipt_metric_gate_v1.json`, SHA-256 `e2b1440b9a05d09684e21be7884618e3f2f079908dca2214d7a19d837188bd2b`; private `acmmm-data/til1h-hac/results/h5_replay_receipt_metric_gate_v1.json`.
  - Provenance replay: `acmmm-data/til1h-results/hac_h5_replay_receipt_provenance_v1.json`, SHA-256 `0b6a656eed0ef1e5959d9509896b0f5445624809a6bfb30efc4efe63298780f4`; private `acmmm-data/til1h-hac/results/h5_replay_receipt_provenance_v1.json`.

## 2. Independent Replay Results

### 2.1 Metric/gate replay (clean, no provenance forward pass)

Command (worktree root `.work/acmmm-mm11`):

```bash
PYTHONPATH=. python -m acmmm.til.verification.til1h_hac_replay --receipt-tag metric_gate
```

- **Exit `0`; status `VERIFIED`; `31,563` independently recomputed value checks; `max_abs_diff = 6.986022704214001e-07`** (tolerance-derived checks use frozen `1e-6` value tolerance; temperature-objective/validation checks use their predeclared looser tolerances).
- Independently reproduced all 3 configurations × 5 seeds × 7 approved model families across `source_select`, `source_assess`, `target_assess`, CC/GC intervention roles, temperature fits and bounds, temperature-scaled decompositions/metrics, ECE, per-class metrics, EMAP subset identity/metrics/δ-gap, donor permutation/stratum/marginal-preservation receipts, group-paired difference vectors, group/seed descriptive statistics, decompositions (`U/I/M/L_I`), H3/H4 gate decisions, and dataset-family count/family identity (`1`, `["HAC"]`).
- Confirmed config gate summary matches the recorded negative outcomes: Gate 1 PASS in all configs; Gates 2/3/5/6 match saved outcomes; Gate 4 status `UNRESOLVED_PHYSICAL_GROUP_INDEPENDENCE` with `qualified=false`; source-qualified/material-loss/stable-control all false; mean values match stored public/private results within tolerance.

### 2.2 Independent saved-state forward provenance replay (Slurm job `15439684`)

Command: `sbatch h5_replay_provenance.sbatch` (4 CPUs, no GPU, `00:00:33`, exit `0:0`), invoking:

```bash
python -u -m acmmm.til.verification.til1h_hac_replay --verify-provenance --emap-replay-seeds 0
```

- **Exit `0`; status `VERIFIED`; `32,307` value checks; `max_abs_diff = 3.814697265625e-06`; all `15/15` model-state files verified by independent state-dict forward replay.**
- All stored non-EMAP role/intervention predictions across all 15 config-seed fits were forward-reproduced from persisted model states using independent manually implemented layer arithmetic (no production model class imports), including the frozen-additive-plus-residual LayerNorm/rank-16 residual branch. Maximum forward-replay discrepancy `3.815e-06`, within the declared `1e-4` floating-serialization provenance tolerance.
- EMAP projections were independently forward-replayed for bounded deterministic seed `0` across all configs (source `int_erm`, target `int_erm`, source `add_cap`; `9` projection matrices total), with maximum discrepancy `3.815e-06`. The receipt explicitly scopes full-grid EMAP replay to a bounded deterministic seed set and records that all other seeds rely on subset identity, metric, and original-subset identity checks; no unstated full-grid claim is made.
- Inputs bound in receipt: partition manifest `4972aa5e...`, feature catalog `db8f7852...`, RGB features `61f334ef...`, audio features `51c3a4d6...`, partition audit `8fdd23c2...`, results JSON `0345c8a9...`, predictions NPZ `e6d0d8d2...`, pre-score receipt `1608b545...`, H2 baseline receipt `c674f669...`.

### 2.3 Replay defects found and corrected during H5 (systematic debugging record)

The independent/provenance replay initially failed; failures were preserved and root-caused before fixes:
1. Saved-state forward helper for `frozen_add_plus_res` contained dead erroneous `Linear` calls on LayerNorm keys (`u_a.1`/`u_b.1`) before the correct explicit LayerNorm path, causing a tensor shape error; removed dead lines and verified independent forward parity. The provenance job failure `15439615` (`00:00:08`) and earlier failure `15439584` (`00:00:07`) are recorded resource jobs.
2. Torch checkpoint load needed `weights_only=False` for the persisted dict payload; corrected and reran.
3. A corrupted-prediction negative test exposed a tolerance/check-order issue for near-tied predictions; hardened stored metric finite validation before differences and strengthened the corruption test so it meaningfully changes primary NLL. Negative tests now all pass.
No production results, predictions, gates, thresholds, splits, or seeds were altered by these replay fixes; post-fix replay receipts are the tagged `v1` receipts above.

## 3. Fail-Closed Negative Tests (H5.4)

File: `acmmm/til/tests/test_til1h_hac_replay.py` (21 tests total: 1 clean-pass replay, 1 zero-production-import AST audit, 19 targeted fail-closed negative cases). Command:

```bash
PYTHONPATH=. python -m unittest acmmm.til.tests.test_til1h_hac_replay -v
```

Result in H5 test run: **21/21 passed (`21.177s`)**; full TIL suite final result below includes these tests.

| Required failure category | Test(s) | Fail-closed behavior verified |
|---|---|---|
| Corrupted predictions/artifact | `test_1`, `test_14`, `test_17` | Corrupted logits, corrupted paired aggregate, and predictions NPZ SHA mismatch raise explicit `ValueError` rather than passing tolerance. |
| Missing config/seed/prediction key | `test_2`, `test_3`, `test_19` | Missing configuration, missing seed, and missing NPZ prediction key fail closed. |
| Wrong identity/selection | `test_4`, `test_5`, `test_10`, `test_11` | Duplicate seed, wrong comparator selection, altered group identity, and feature-to-label mismatch fail closed. |
| Non-finite before tolerance | `test_6`, `test_7` | `NaN` logits and `NaN` stored metric both rejected explicitly before tolerance. |
| Out-of-bound values | `test_18` | Target label set to out-of-range class `99` fails closed via label identity validation. |
| EMAP contract | `test_12` | Altered EMAP subset JSON fails closed; subset identity/determinism and bounds are independently checked. |
| Donor/permutation contract | `test_13` | Donor array not a permutation fails closed; role-closure/strata/marginal checks independently enforced. |
| Paired aggregate corruption | `test_14` | Corrupted group-paired descriptive mean fails explicit mismatch. |
| Gate decision alteration | `test_15` | Flipped H3 gate decision bit fails gate-decision mismatch. |
| Dataset-family count error | `test_16` | Incorrect family count (`3` instead of `1`) fails closed. |
| Temperature bounds/positivity | `test_8`, `test_9` | Non-positive temperature and temperature outside frozen bounds both fail closed. |
| Clean path + import independence | `test_clean_replay_passes`, `test_20` | Clean artifact replay passes and replay source has no forbidden production imports. |

## 4. Complete Test-Suite Verification

- **Full TIL suite (final code state):**
  - Command: `PYTHONPATH=. OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m unittest discover -s acmmm/til/tests -v` (worktree `.work/acmmm-mm11`).
  - Result: **exit `0`; Ran 54 tests in `66.863s`; OK.**
- **Full repository `acmmm/tests` suite:**
  - Environment note: initial invocation with system Python (`/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/bin/python`) hit `ModuleNotFoundError: No module named 'nibabel'` in unrelated neuroimaging tests (`test_mm2f_nifti`, `test_mm5cr`, `test_mm5cq`, `test_mm5dp`, `test_nc0_complementarity`), producing `147` run / `7` errors. Per project handoff, the documented NIfTI environment is `acmmm-data/natview-mm2a2/mm2f-work/venv-nifti/bin/python` (Python 3.11.4, nibabel 5.3.2, NumPy 2.4.2, SciPy 1.17.0, torch 2.12.1).
  - Correct-env command: `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 /panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/natview-mm2a2/mm2f-work/venv-nifti/bin/python -m unittest discover -s acmmm/tests -v`.
  - Result: **exit `0`; Ran 164 tests in `17.696s`; OK.** No code changes were made to resolve the default-environment nibabel absence; the documented env contains the same project stack plus nibabel and the full suite passes.

## 5. Independent Verification Conclusion

- All mandatory H5 verification elements passed: zero-production-import float64 replay, non-finite-before-tolerance fail-closed behavior, full metric/gate recomputation (`31,563` checks, max diff `6.986e-07`), all-15 saved-state forward provenance replay (`32,307` checks, max diff `3.815e-06`, bounded deterministic seed-0 EMAP forward replay), 21/21 H5 tests including all required negative categories, and complete `acmmm/til/tests` (`54/54`) and `acmmm/tests` (`164/164`) suites.
- The independently reproduced H3/H4 outcomes are negative for interaction qualification: `HAC INTERACTION NOT ESTABLISHED`. Physical group independence remains unresolved as an independent limitation, and TIL-2 remains blocked.
