# OOG-0D Independent Verification — Replay, Fail-Closed Tests, and Historical Regression

**Date:** 2026-12-19
**Branch / Worktree:** `codex/acmmm-robust-fusion` / `.work/acmmm-robust-fusion`
**Verified frozen protocol:** `acmmm/paper_b/oog/OOG_0_PROTOCOL_FREEZE.md` SHA-256 `ae15c7c8e57c6ce879426f10c33a815110673dce3e240679c27e91613edfb44a` (freeze receipt `073166bc...`, protocol commit `7986e721...`)
**Final clean execution commit:** `c1dd5594c81e07b5cbfedb61c431cb0e83061d80` (OOG-0C final clean root artifacts; replay receipt SHA-256 `4a0f335d...`). Final replay/provenance fix and reports committed in the OOG-0 closeout milestone (remote HEAD verified at push).
**Status:** **INDEPENDENT REPLAY `VERIFIED`; FAIL-CLOSED TESTS PASS; HISTORICAL REGRESSION TESTS PASS; ALL TECHNICAL GATES T1–T4 PASS; ALL SCIENTIFIC GATES S1–S4 PASS.** No GPU, no real datasets/checkpoints, no sealed access, no OOG-1.

---

## 1. Independent Replay Method (`acmmm/oog/oog0_replay.py`)

The replay script **does not import production training/scoring modules** (`acmmm.oog.oog0_core`, `oog0_runner`, or package `acmmm.oog`); AST test `test_replay_script_has_no_production_imports` enforces this. It independently re-derives the frozen protocol constants/formulas from `OOG_0_PROTOCOL_FREEZE.md`:

1. Rebuilds all operator matrices/M from explicit block patterns/DCT formulas and verifies `oog0_operators_v1.npz` entries (16 arrays) to tolerance.
2. Regenerates deterministic base splits for seeds `0..4` and roles train/validation/assessment from frozen RNG stream codes; verifies saved assessment x/z/oracle arrays and group-disjoint split IDs.
3. Rebuilds coarse observations from true/mismatch operator slots and y/ε streams; independently verifies config budgets (`32N` repeated / `8N` independent) and supervision equality.
4. Recomputes exact aggregate normal operators `H=Σ_k(X_k⊗A_k^T A_k)`, `rhs=vec(C)`, independently re-solves all selected non-oracle candidates across the full λ grid with its own eigen-range and SciPy range-reduced SPD code, re-selects λ by source-only validation coarse MSE, and compares selected λ/parameters against persisted results/W arrays. Independent oracle privileged ridge is also recomputed from `z_train/z_val`.
5. Recomputes all assessment metrics independently from regenerated assessment data and compared them against persisted metrics for all 540 configs ×6 methods ×all metric fields, including lists/slots, nullspace recovery, held-out probes, excess risks, and design metadata.
6. Recomputes scientific gates S1–S4 from replayed metrics and compares outcomes/seed-win counts to runner results.
7. Verifies expected failures under non-identifiability (single/redundant left-nullspace zero, partial null recovery ~0 vs oracle contrast, metadata mismatch means worse) and performs an independent representative nullspace-perturbation check at `correct|noisy|complementary_partial|repeated|N512|s0`.
8. Writes private receipt `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/oog0/oog0_replay_receipt_v1.json` with artifact hashes/check counts/tolerances/gate outcomes.

**Command (single-thread CPU):** `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python -m acmmm.oog.oog0_replay` (log private `oog0_replay_v1.log`) → exit `0`, status **`VERIFIED`**; wall `99.04 s`, CPU user `95.86 s` + sys `1.52 s` = `97.38 s` (~`0.02705` CPU-core-hours), peak RSS `195 MB`, 0 GPU.

---

## 2. Independent Replay Receipt Evidence

| Check | Result / value |
|---|---|
| Status | **`VERIFIED`** |
| Configs replayed | `540` (360 main correct + 180 noisy metadata-mismatch) |
| Operator arrays independently regenerated/checked | `16/16`, max abs diff `5.55e-17` |
| Saved assessment x/z/oracle array parity | max abs diff ≤ tolerance (all pass; generated from same RNG) |
| Metric value checks | **`110,700`** passed, max abs diff **`2.84e-14`** (tolerance `1e-6`) |
| Selected parameter checks | **`3,240`** passed, max abs diff **`1.53e-15`**, max relative Frobenius **`2.87e-15`** (tolerance `1e-6`) |
| Selected λ mismatches | **`0`** (`max_selected_lambda_mismatch=0`) |
| Normal-equation relative residual (aggregate/obs-consistent) | max **`9.01e-15`** (tolerance `1e-8`) |
| Aggregate vs observation-consistent selected W equivalence | max abs diff **`1.16e-14`**, max relative diff **`1.30e-14`** |
| Aggregate vs observation-consistent all-λ equivalence | max abs `3.79e-14`, max relative `2.26e-14` |
| Saved primary aggregate assessment predictions parity | max abs diff **`0.0`** (float32 artifact matches replayed predictor cast) |
| Gate checks | **`13`** checks; stored vs replayed S1/S2/S3/S4/overall all match (`true`), seed-win counts exact |
| Replayed scientific gates | S1 `true`; S2 `true`; S3 `true`; S4 `true`; `scientific_qualification_pass=true` |
| Expected non-identifiability failures | `single_redundant_nullspace_not_recovered=true`; `partial_heldout_nullspace_not_recovered=true`; `heldout_outside_partial_not_fully_recovered=true`; `metadata_mismatch_means_worse=true`; `noiseless_vs_noisy_mean_sanity=true` |
| Representative nullspace-perturbation check | train coarse diff `8.88e-16`; identifiable diff `5.55e-16`; held-out inside diff `8.88e-16`; nullspace prediction change `1.2904` |
| Group-disjoint checks | passed for all seeds |
| Artifact hash bindings | protocol SHA `ae15c7c8...`; operators `b014b526...`; predictions `a8582c57...`; results JSON `66a00d1a...` |
| Replay tolerance config | metric abs `1e-6`; parameter relative `1e-6`; normal residual relative `1e-8`; equivalence abs `1e-8`; equivalence relative `1e-5` |

### 2.1 Scientific gate replay summary

- **S1 pass:** repeated N512 5/5 seeds ≥10% (`0.3678 vs 0.6899`), repeated N2048 5/5 (`0.3429 vs 0.6875`), independent N512 5/5 (`0.4726 vs 0.6918`), independent N2048 5/5 (`0.3817 vs 0.6879`).
- **S2 pass:** held-out inside NMSE lower than matched single in 5/5 seeds at both N and both modes: repeated N512 `0.2428 vs 0.5686`; N2048 `0.2321 vs 0.5651`; independent N512 `0.2856 vs 0.5702`; N2048 `0.2423 vs 0.5665`.
- **S3 pass:** nullspace recovery fraction range `[-2.22e-16, 1.11e-16]` across 40 cells, far below 0.05; no recovery claimed/mislabeled; oracle contrast positive.
- **S4 pass:** 12/12 budget checks; selected equivalence 540/540 λ equal, max rel `1.30e-14`, metric max diff `2.13e-13`; `conventional_aggregate_explains_entire_benefit=true`.

**Conclusion of replay:** Independent regeneration and numerical verification confirms the final clean OOG-0C results, closed-form solutions, tolerances, leakage/budget controls, expected failures, and progression gates. Failed replay attempts during development were due to implementation script bugs (leaked `best[m]` index fixed to `best[method]`; wrong oracle method key fixed to `ORACLE_METHOD`) and were fixed before the `VERIFIED` receipt; prior production failed runs are separately preserved as documented in `OOG_0_SYNTHETIC_RESULTS.md`/`DECISION_LOG.md`.

---

## 3. Technical Qualification Gates (T1–T4)

| Technical gate | Status | Evidence |
|---|---|---|
| **T1 Analytical/control correctness** | **PASS** | Operator/rank/probe identities verified (`≤1e-12`); analytical population oracle/risk formulas verified in unit tests and replay; noiseless/noisy/mismatch/nullspace controls behaved as predicted; all outputs finite; design spectra/ranks match frozen table |
| **T2 Independent numerical verification** | **PASS** | Replay `VERIFIED`: 110,700 metric checks max diff `2.84e-14`; 3,240 parameter checks max rel `2.87e-15`; normal residual max `9.01e-15`; gate checks 13/13 match; operator hash checks pass; no production imports |
| **T3 No leakage or supervision-budget violations** | **PASS** | Group-disjoint IDs verified all seeds; non-oracle guard/perturbation tests pass; fine-target leakage signature tests pass; 12/12 budget checks; fail-closed tests for incorrect operators/target leakage/rank misclassification/unequal budgets pass; observation-consistent vs aggregate equivalence verified |
| **T4 Fail-closed tests and historical regression tests** | **PASS** | OOG tests 13/13; relevant historical tests 34/34 additional across TIL/GT suites (total 47/47 selected tests), exact outcomes below |

---

## 4. Fail-Closed Tests and Historical Regression Tests

### 4.1 OOG-0 fail-closed/unit tests (`acmmm/tests/test_oog0.py`, 13 tests)

Command: `python -m unittest acmmm.tests.test_oog0 -v` → **13/13 passed** (`1.59 s`; CPU `1.78 s`). Coverage: frozen operator ranks/rowspaces/M; group-disjoint split IDs; matched budgets and unequal-budget rejection; incorrect operators/rank misclassification rejection in direct guard and production fit path; mismatched-metadata explicit-control validation; target-leakage guard and non-oracle signature/no-fine-z invariance; aggregate/obs-consistent augmented least-squares parity `≤1e-8`; selected equivalence; oracle ridge independent solve parity; oracle population metrics/nullspace recovery; nullspace perturbation invariance and full-rank non-applicability; individual latent reconstruction diagnostic distinctness; replay no-production-imports AST check.

### 4.2 Relevant historical regression tests (executed single-thread CPU, 0 GPU)

Private log: `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/oog0/oog0_historical_regression_tests_v1.log`. Exact command loop ran `python -m unittest -v <module>` for each module below; all exited `0`.

| Historical test module | Tests | Result | Time (wall) |
|---|---:|---|---:|
| `acmmm.tests.test_oog0` (new OOG) | 13 | **OK** | 1.82 s |
| `acmmm.til.tests.test_til1p_synthetic_replay` | 17 | **OK** | 8.82 s |
| `acmmm.til.tests.test_til1p_baselines` | 5 | **OK** | 5.66 s |
| `acmmm.tests.test_gt0` | 4 | **OK** | 6.24 s |
| `acmmm.tests.test_gt1` | 5 | **OK** | 5.51 s |
| `acmmm.tests.test_gt2v` | 3 | **OK** | 4.51 s |
| **Total selected/historical** | **47** | **47/47 OK** | ~32.6 s |

Historical artifacts/worktrees/data were read-only/untouched; tests are regression verification only, not new historical claims. No historical regression test failed or was skipped in this selection.

---

## 5. Resource and Artifact Verification

- **Final clean OOG-0C execution:** 0 GPU; CPU `92.594 s` = `0.02572` CPU-core-hours; wall `93.26 s`; peak RSS `286 MB`; 6 methods ×540 configs =3,240 linear fits (no neural architecture).
- **OOG-0D replay:** CPU `97.38 s` = `0.02705` CPU-core-hours; wall `99.04 s`; peak RSS `195 MB`; no GPU.
- **Selected tests:** CPU ~`31.2 s` = `~0.00867` CPU-core-hours; wall ~`32.6 s`.
- **Documented compute total (execution+replay+tests):** CPU ~`0.0614` CPU-core-hours (plus unlogged interactive development/debugging commands, all short single-thread commands; conservatively far below the 4 CPU-core-hour cap). **0 GPU-hours.**
- **Storage:** private root total `192,111,152 B` (~`183.2 MiB`) including reference copies (`refs/` `4,102,551 B`; PDFs `3,930,228 B`; MOI shallow clone `78,764 B` files), preserved failed/pre-fix runs (`initial_run_v1/` `65,914,319 B`; `run_v2_before_metric_fix/` `61,042,788 B`), and final clean artifacts (`predictions` `53,677,624 B`, `results` `7,317,227 B`, logs/receipts ~`0.2 MB`). Well below `500 MB` storage cap; reference transfer ~`5.8 MB` (including clone/git metadata) below `50 MB` cap. Public-safe code/docs/tests in Git are small and exclude all private artifacts.
- **Leakage/boundary:** no raw/private data, private predictions, checkpoints, credentials, or caches committed; replay/production/private paths documented; historical worktrees untouched; no OOG-1; `TIL-2` still blocked.

**Verification disposition:** OOG-0 technical qualification (T1–T4) and scientific qualification (S1–S4) pass; independent replay `VERIFIED`. Final report records the exact frozen decision (`OOG PHENOMENON QUALIFIED — METHODOLOGICAL GAP UNRESOLVED`) and limitations, then stops for researcher review.
