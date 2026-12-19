# A1-P Synthetic Verification Report

**Date:** 2026-12-19  
**Branch / Worktree:** `codex/acmmm-audit` / `.work/acmmm-audit`  
**Frozen Contract:** `A1P_DIAGNOSTIC_CONTRACT.md` SHA-256 `0db41d36939380b22bb1e24fa319d3ba95436ab9d062873fdaa57156b9e7edc4` (freeze commit `46fc8e9870b732efedc121ba70085e090b0e2fde`)  
**Status:** **PASS** — all frozen synthetic acceptance criteria S1–S8 pass, independent replay `VERIFIED`, A1-P test suite `16/16` pass. No real data, downloads, checkpoints, packages, training, or rescoring.

## 1. Frozen Setup and Fixtures

- Reused corrected fixtures unchanged from base commit:
  - TIL-1P `til1p_synthetic_qual._generate_regime_data`: `additive_only_control`, `stable_interaction_positive_control`, `unimodal_sufficient_interaction_destroying_compression`, `full_information`.
  - TIL-1H `til1h_synthetic_qual._build_regime("2_additive", 0)` and analytic `_pure_label_shift_fixture`.
- Fixture source hashes are bound in both private results and public receipts: TIL-1H `50766d0a...`, TIL-1P `f48b7c3a...`, models_v3p `54a01e47...`, official EMAP `7596430f...`.
- Seeds `(0,1)` for TIL-1P controls; seed `0` for the TIL-1H additive/calibration record.
- Roles: `source_train`, `source_select`, `source_assess` unchanged from fixtures; each fixture's `target_assess` groups sorted and split by parity into disjoint `development_assess` (even group index; 260 rows for TIL-1P, 160 for TIL-1H) and `confirmation_assess` (odd group index; 240/140 rows). All roles are group-disjoint and confirmed by adapter/replay validation.
- Standard fit config: `hidden_dim=64, epochs=80, lr=1e-3, weight_decay=1e-3, capacity_tol=0.05, residual_rank=16, record_history=True, return_model_states=True`; readout-underfit config: `epochs=1, lr=1e-4, weight_decay=0.0` on `full_information`; CPU single-thread (`OMP/MKL/OPENBLAS/TORCH_NUM_THREADS=1`).
- Total fitted records: `11` (additive, positive, compression, standard full, underfit full ×2 seeds; TIL-1H additive ×1 seed). `source_assess`/development/confirmation roles, all eight approved families, CC intervention predictions for each eval role, and EMAP projections are persisted privately under external `acmmm-data/paper_a-a1p/synthetic_v1/`.

## 2. Frozen Acceptance Criteria Results (S1–S8)

From public-safe aggregate `acmmm/paper_a/receipts/A1P_SYNTHETIC_RECEIPT.json` (SHA-256 `dc5dcd7713bd9354a695cb453d0a4e5946c3ba8926c24b5ed12f48ec9c202a13`):

| ID | Criterion | Result | Measured values |
|---|---|---|---|
| **S1** | Structural/metric/capacity integrity | **PASS** | All `11` records finite and structurally valid; identities `<=1e-12`; capacity rel diffs `0.003905–0.019318` (`add_cap`) and `0.000411–0.001302` (`lowrank_bilinear`) all `<=0.05`; residual bases match `selected_add` and frozen; approved families only; binary and multiclass adapter smoke tests pass. |
| **S2** | Additive-only control | **PASS** | Mean `U_dev=+0.081537`, `U_conf=+0.076835`; mean `|I_dev|=0.014030`, mean `|I_conf|=0.008404` (thresholds `U>=0.05`, `|I|<=0.03`). Per-seed `I_dev=[-0.022619,-0.005441]`, `I_conf=[-0.006600,-0.010208]`. |
| **S3** | TIL-1H additive fixture | **PASS** | Seed 0: `U_dev=+0.258481` (`>=0.05`), `|I_dev|=0.005109` (`<=0.05`); calibration gates S7 pass. |
| **S4** | Interaction-positive control | **PASS** | Mean `I_dev=+0.288415`, `I_conf=+0.246584` (`>=0.05`); per-seed positive both roles (`I_dev=[+0.244718,+0.332112]`, `I_conf=[+0.231062,+0.262107]`). |
| **S5** | Interaction-destroying compression | **PASS** | Fixture oracle max `|I|=1.110e-16` (`<=1e-8`), oracle `U` vs full max diff `1.147e-12` (`<=1e-8`); learned mean `|I_dev|=0.010444`, `|I_conf|=0.010519` (`<=0.03`), mean `U_dev=+0.058220`, `U_conf=+0.053165` (`>=0.02`). |
| **S6** | Readout-underfit control | **PASS** | Full-information oracle `I_dev=0.119328` (`>=0.10`); underfit mean `|I_dev|=0.011621`, `|I_conf|=0.018194` (`<=0.03`); standard full mean `I_dev=+0.151354` (`>=0.05`); standard−underfit mean `I_dev=+0.147491` (`>=0.05`). Standard per-seed `I_dev=[+0.140877,+0.161832]`, `I_conf=[+0.105299,+0.137257]`. |
| **S7** | Calibration sensitivity | **PASS** | TIL-1H `_pure_label_shift_fixture()["all_passed"]=True` with all 7 analytic gates true; `32/32` adapter calibration gates true across both standard full records and predictors `selected_add`/`int_erm`: finite positive bounded temperatures, optimum objective <= raw, 5× scaling preserves argmax/bAcc/F1 exactly and increases unclipped group-macro NLL and Brier; raw/calibrated `U/I/M` finite with identities. |
| **S8** | Ineffective re-pairing control | **PASS** | Singleton-strata fixture: `n_total=8`, `n_strata=8`, `n_singleton_strata=8`, `effective_strata=0`, `n_eligible_samples=0`, `changed_pair_count=0`, `changed_pair_fraction=0.0`, `effective=False`, `status="ineffective_control"`, `reason="no_eligible_strata"`, `modality_b_max_abs_diff=0.0`, `unimodal_a_max_abs_logit_diff=0.0`, max prediction diff across all models `0.0`. |

**EMAP diagnostic values (not a gate, descriptive):** interaction-positive EMAP gaps are positive (`source_assess` `+0.2478/+0.3660`; development `+0.2545/+0.3419`; confirmation `+0.2243/+0.2527`), whereas additive-only, compression, underfit, and TIL-1H additive gaps are small/mixed near zero (e.g., compression source `-0.0088/+0.0011`; underfit source `-0.0032/+0.0012`). All EMAP projected logits were reproduced by independent projection replay from saved weights/raw features within tolerance.

## 3. Independent Replay Verification

Command: `PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1 python -m acmmm.paper_a.independent_replay --private-root acmmm-data/paper_a-a1p/synthetic_v1 --public-receipt acmmm/paper_a/receipts/A1P_REPLAY_RECEIPT.json`

- Replay module imports no production adapter/model/metric/evaluation code (`test_no_production_imports_in_replay` AST check).
- Result: **`VERIFIED`**, `n_records=11`
  - Core metric/selection/temperature/decomposition/donor-shift/EMAP-metric/gate values: **`14,398` checks**, `max_abs_diff_core=0.0` (tolerance `1e-6`).
  - Provenance checks: **`693` checks**, `max_abs_diff_provenance=9.5367431640625e-07` (tolerance `1e-4`); includes source_train-only normalization recomputation (`44` stat checks), independent forward verification of all `8` approved models across all prediction roles and all `11` records (source_select/source_assess/development/confirmation/CC roles; `616` forward arrays), and independent EMAP projection from saved `int_erm` state/raw features/official EMAP grid (`33` role projections).
  - Gate checks: `208`; `all_gates_passed=True`.
- Receipt: `acmmm/paper_a/receipts/A1P_REPLAY_RECEIPT.json` SHA-256 `2f54869186d9f37ab6da85c34e4aa84b9b8968b61a8bcb4bbf5215df13607f57`; private results SHA-256 `d3f8556d...`, private predictions NPZ SHA-256 `f17791bd...`.

## 4. Fail-Closed Adapter/Replay Tests

Command: `PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1 python -m unittest discover -s acmmm/paper_a/tests -v`

- Final result: **`Ran 16 tests in 9.734s — OK`**, exit `0`. Suite includes:
  - adapter core: exact stable binary/multiclass NLL + nonfinite rejection; arbitrary `(d_a,d_b)` and binary/multiclass runs; role/group leakage and duplicate/nonfinite manifest rejection; donor invalid permutation/identity-only rejection + all-singleton ineffective control; source-only assessment isolation (assessment feature/label mutation leaves normalization/selection/source predictions unchanged, changes only assessment predictions); sample-size helper fixed evaluation support; capacity config sensitivity; exact sample-only invariance.
  - replay fail-closed categories required by contract: incorrect NLL metric; role/group leakage; assessment-informed comparator selection; invalid donor permutations; identity-only interventions; nonfinite logits; incorrect EMAP subset identity; incorrect comparator selection (`selected_uni`/`selected_add`); corrupted replay receipts (NPZ manifest, contract hash, source file hash, model-state hash); clean replay; no-production-imports AST.
- **Initial test-run failure record:** first execution had `4` failures + `1` error (test-side only). Root causes and fixes: wrong target assignment in an inline hard-logit NLL expectation; an infeasible tiny `hidden_dim=8,d_a=d_b=2` unit-smoke capacity target (`146` vs `130` params, 12.3%), fixed by using feasible smoke widths (`hidden_dim=16/32`) while production controls retain `64`; two comparator-selection tests mutated result selection without matching in-memory state copy so state-identity fail-closed fired first, fixed by overriding in-memory state copy for the targeted branch (forged mismatch tests only); identity-only replay test mutated donor without refreshing stored donor hash so hash check fired first, fixed to refresh test-local donor hash. No production adapter/replay/fixture/threshold change followed the successful synthetic run; the failed test raw log was overwritten by rerun (`tests_run.log` now passing), and exact failure summaries are preserved in `A1P_IMPLEMENTATION_REPORT.md` here.
- No changes were made to historical `acmmm/til/` modules; base hashes match receipt bindings.

## 5. Resource Accounting and Scope Compliance

- **CPU:** measured single-thread process time: synthetic verification `25.50s user + 0.81s sys = 26.31 CPU-s`; independent replay `6.87+0.44 = 7.31 CPU-s`; passing tests `11.12+0.75 = 11.87 CPU-s`; initial failed test run `10.17+0.76 = 10.93 CPU-s`; total measured `56.42 CPU-s = 0.01567 CPU-core-hours`, conservative upper `<=0.03` CPU-core-hours of `2.0` ceiling including development sanity/compilation overhead.
- **GPU:** `0` hours.
- **Additional persistent storage:** private synthetic namespace `acmmm-data/paper_a-a1p/synthetic_v1/` = `16,540,432` B (`15.774 MiB`, 17 files: 11 model states, predictions NPZ, results JSON, logs/receipts); public `acmmm/paper_a` worktree additions at receipt time `326,256` B (before final reports/MEMORY/planning; still well under `200 MB` total). No historical artifacts deleted.
- **Downloads/forbidden actions:** `0` dataset bytes downloaded, `0` checkpoint downloads, `0` package installs, `0` real-data training, `0` real-data assessment rescoring, `0` sealed-partition reads, `0` literature review, `0` TIL-2/A1-Q/A1-E work.
- **Public/private boundary:** only aggregate public-safe receipts committed (`A1P_SYNTHETIC_RECEIPT.json`, `A1P_REPLAY_RECEIPT.json`, `A1P_FINAL_VERIFICATION_RECEIPT.json`); synthetic raw arrays/predictions/states/logs remain under external private root; no raw/private real data, credentials, or predictions in Git.

## 6. Limitations and Unresolved Issues

- Synthetic controls establish adapter correctness and fail-closed behavior; they do not establish any real benchmark positive interaction result. Candidate datasets remain unacquired and unqualified.
- The official EMAP implementation is an external hash-pinned reference file; future packaging must preserve its exact identity or explicitly freeze a new hash in a revised contract.
- The frozen contract's split of fixture `target_assess` groups into development/confirmation changes evaluation subset sizes relative to original TIL-1P P1; all thresholds still pass, and this is the intended verification-only demonstration of separate prospective confirmation roles.
- Capacity matching is exact-contract-specific for each feature dimension/class count; extremely tiny `hidden_dim`/feature configurations may have mathematically infeasible 5% discrete targets (as encountered only in a unit-smoke test). Production synthetic config uses frozen `hidden_dim=64` and passes all folds.
- No real-data adapter code, acquisition, or benchmark scoring was implemented; next stage requires researcher-supplied official repositories, versions, task definitions, authorization, and A1-Q/A1-E gates.
