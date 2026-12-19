# A1-P Implementation Report — Reusable Paper A Diagnostic Adapter

**Date:** 2026-12-19  
**Branch / Worktree:** `codex/acmmm-audit` / `.work/acmmm-audit`  
**Base HEAD at start:** `b49317d9fe384911a5b49afcc2709d398ed4f705`  
**Frozen Contract:** `acmmm/paper_a/A1P_DIAGNOSTIC_CONTRACT.md` SHA-256 `0db41d36939380b22bb1e24fa319d3ba95436ab9d062873fdaa57156b9e7edc4` (freeze commit `46fc8e9870b732efedc121ba70085e090b0e2fde`)  
**Status:** **IMPLEMENTED AND VERIFIED ON SYNTHETIC CONTROLS — PASS; STOP AFTER A1-P.** No real data, downloads, training, rescoring, sealed access, TIL-2, A1-Q, or A1-E.

## 1. Source Provenance and Reuse

No new learning architecture was introduced. The adapter imports and orchestrates the verified base-commit TIL components (exact hashes are also bound in the private synthetic results and public replay receipt):

| Reused component | Path | SHA-256 |
|---|---|---|
| Approved-only readout implementation | `acmmm/til/baselines/models_v3p.py` | `54a01e47f2f184785db0fc80ebe557f2f5238ceb9d395100dac7e5e34e0df1aa` |
| Deterministic EMAP subset selector | `acmmm/til/baselines/models_v2.py` | `976d1f852ac203dff5f59b8ec5be129709e97695adb04782f3c4f2452f52a346` |
| Interaction model + official EMAP projection loader | `acmmm/til/baselines/models.py` | `00cb74021c9d02844553f35ad201204d174c4fd1741a5113d14a7fe810a78494` |
| Donor interventions (CC/GC + donors/receipts) | `acmmm/til/diagnostics/interventions.py` | `e436e84104c22e59150e91316c1f57786309deec33d8028c231d87c37ac8a786` |
| Verified donor/intervention checker | `acmmm/til/diagnostics/til1h_hac_runner.py` | `c46e7742e7951b39714fde2ce479761ddea464d0efa515c07764c5aa629bd5a3` |
| Corrected TIL-1H synthetic fixtures | `acmmm/til/diagnostics/til1h_synthetic_qual.py` | `50766d0aa0181dfee3f4c3aa31075ea7cf86b3d42bfffe2148d99386457d2496` |
| Corrected TIL-1P synthetic fixtures | `acmmm/til/diagnostics/til1p_synthetic_qual.py` | `f48b7c3ac7c6e2369097ffa4973c692e521ff31a8cd3ce5ce6088b4c11c9bd3e` |
| Official EMAP reference file | `acmmm-data/til-refs/EMAP_EMNLP2020/emap.py` | `7596430f0e66883bde53310c8c85ca15809abfdaa5e2f99db638248ebc82014e` |

New public-safe implementation files under `acmmm/paper_a/`:

- `adapter.py` — SHA-256 `125dcfd521b78ad55911dbb465aaa34b1c4a2b8c75d26ba4e1412882584c3b35`, 44,889 B.
- `independent_replay.py` — SHA-256 `18d3cf474752018977fe107f378adfd36e9919368a84df0b6194f05b950ea859`, 50,638 B (no production `acmmm` imports; AST test enforces).
- `synthetic_verification.py` — SHA-256 `e966f7ecc55b26b4a226ff423daa757867d71f2fc2ce3b3b14846328bb498e23`, 30,824 B.
- `tests/test_a1p_diagnostic.py` — SHA-256 `501e29524974ce9442d20c43c6a17b681b76ca6448d409fd7e1d99c666aa9c60`, 21,764 B.
- `A1P_DIAGNOSTIC_CONTRACT.md` — SHA-256 `0db41d36939380b22bb1e24fa319d3ba95436ab9d062873fdaa57156b9e7edc4`.

## 2. Implemented Interface

### 2.1 `PaperABundle` and roles

- Dataclass with unique `sample_id`, `group_id`, `environment_id`, paired finite 2-D `modality_a [N,d_a]`/`modality_b [N,d_b]` (arbitrary dimensions), integer `target`, `split_role`, `n_classes >= 2`, and non-empty provenance.
- Roles: `source_train`, `source_select`, `source_assess`, `development_assess`, `confirmation_assess`. Required roles for a full run are the first four; confirmation is optional and locked unless `DiagnosticConfig.confirmation_authorized=True`.
- Fail-closed validation rejects duplicate sample IDs, empty IDs, non-finite/1-D features, invalid labels/classes, invalid roles, and any group overlap across roles (`Role/group leakage`). `run_diagnostic` validates required fit roles before fitting.
- `source_train` is used for fitting/normalization; `source_select` for checkpoint/comparator selection and temperature calibration; `source_assess`, `development_assess`, and authorized `confirmation_assess` are evaluation-only. Confirmation never enters fitting, normalization, selection, or calibration.

### 2.2 Exact metric and decomposition layer

- `unclipped_nll_obs`: float64 stable `logsumexp(z) - z_true` with explicit finite/shape/label checks before any tolerance.
- `compute_metrics`: 10 metrics — unclipped micro/group-macro/class-balanced NLL, clipped (`eps=1e-7`) micro/group/class-balanced NLL as sensitivity only, Brier micro/group, bAcc, macro-F1 — supports arbitrary `C >= 2` (binary and multiclass tested).
- `decomposition_from_metrics`: exact `U`, `I`, `M` with identity `M = U + I` checked `<=1e-12`; raw and calibrated decomposition blocks are reported separately; alternative low-rank/residual readouts are computed against the same `selected_add`.

### 2.3 Source-only fitting, selection, and calibration

- Reuses `models_v3p.fit_and_predict_arrays_v3p`: source_train-only normalization (std floor 1e-6), approved-only families, all eight approved models, deterministic capacity matching for `add_cap`/`lowrank_bilinear` (`<=0.05`), source-selected-additive frozen residual base and invariance checks.
- Recomputes source_select group-macro NLL and asserts fitter-selected `selected_uni in UNI_POOL` and `selected_add in ADD_POOL`; interaction models are never selected by assessment outcomes.
- `fit_temperature_source_only`: bounded scalar `T=exp(logT)` (`logT in [-3,3]`) minimizing source_select micro unclipped NLL, per model; records optimum/raw/bounds objectives, boundary (`|logT|>=2.99`) and near-flat flags; produces calibrated metrics and decompositions.

### 2.4 EMAP diagnostic

- Uses deterministic `select_group_stratified_subset` via `models_v2`, `max_n` configurable `<=300`, per-seed.
- Persists subset indices/hash/size, original `int_erm` subset logits, projected logits, raw/calibrated projected/original metrics and gaps on identical subset rows.
- Projection reconstructs `InteractionMLP` from saved `int_erm` state and calls official `emap_project_model`/`emap.py` on normalized subset features. Adapter records `emap_finite` gate.

### 2.5 Donor interventions

- Supports CC (`environment × class`) and GC (`environment × group × class`); uses existing `apply_*_with_donors` and `_verify_donor_and_intervention`.
- `validate_donor_diagnostic` checks global permutation, role closure, identity outside role, class/environment/(group) invariance, empirical modality-B marginal multiset preservation, repaired assignment, donor hash, and receipt counts (`n_total`, `n_changed`, `n_fixed_points`, changed fraction, `n_strata`, singleton strata, `n_eligible_samples`, `effective_strata`).
- Identity-only donor on non-singleton strata raises `Identity-only donor intervention`. All-singleton strata (`n_eligible_samples=0`) are explicitly classified `effective=False`, `status="ineffective_control"`, `reason="no_eligible_strata"` with zero changed fraction.
- Computes per-model CC/GC NLL shifts and verifies `unimodal_a` exact zero logit difference under modality-B-only interventions. Donor interventions are passed into `fit_and_predict_arrays_v3p` via additional eval sets so predictions/provenance cover repaired roles too.

### 2.6 Sensitivity helpers and persistence

- `make_sample_size_subsets`: deterministic group-round-robin source_train/source_select subsampling; assessment/development/confirmation rows untouched; role/group validation enforced.
- `run_capacity_sensitivity`: runs identical data/roles across a predeclared list of `DiagnosticConfig` capacities (hidden dims/optimizer configs only; no new architecture) and returns configs/results/arrays.
- `run_diagnostic` returns JSON-serializable aggregate results plus array artifacts; optional `state_path` saves model states, normalization stats, capacity metadata and hashes via `torch.save`. Private artifacts are caller-managed outside Git.

## 3. Independent Replay Implementation

`independent_replay.py` imports no `acmmm`/adapter/model/metric/intervention modules. It independently reimplements:

- stable unclipped NLL and 10 metrics for arbitrary class counts; nonfinite-before-tolerance checks;
- role/group/sample isolation and manifest identity hashes; required roles and prediction-role contract;
- source_select comparator selection and stored selection verification;
- source-only temperature optimization (SciPy bounded scalar) and calibrated metrics/decompositions/readouts;
- donor validity/effectiveness, counts, changed-pair fraction, native strata accounting, shifts, and `unimodal_a` invariance;
- independent state forward for all eight approved architectures from saved state dicts, arbitrary feature dims/classes, including source_train-only normalization recomputation and CC/GC donor-permuted forward provenance;
- independent EMAP subset selection and projection from saved `int_erm` weights/raw features using the hash-verified official `emap.py` grid operator, then EMAP metric/gap replay;
- structural gate replay and collapse of any corrupted receipt/hash/state mismatch to `ValueError`.

Replay receipt is public-safe aggregate only; exact private raw arrays/predictions/states stay under external `acmmm-data/paper_a-a1p/synthetic_v1/`.

## 4. Verification and Deviations

- Frozen synthetic verification (`S1–S8`) passed (`A1P_SYNTHETIC_RECEIPT.json`), independent replay `VERIFIED` (`A1P_REPLAY_RECEIPT.json`: `14,398` core checks max `0.0`, `693` provenance checks max `9.5367e-07`, `208` gate checks), and `acmmm/paper_a/tests` `16/16` passed in `9.734s` exit `0`.
- **Initial test-run failures (test-side, resolved without production changes):** first test run had 4 failures + 1 error: (i) a unit-test NLL expectation accidentally assigned a huge-margin logit to the wrong class; (ii) a tiny `hidden_dim=8`, `d_a=d_b=2` unit config made the frozen `models_v3p` 5% capacity target mathematically infeasible (no integer hidden width in 5%; error `add_cap=146` vs `int_erm=130`, 12.3%), fixed by using feasible unit-smoke widths (`hidden_dim=16/32`) while production/synthetic controls retain `hidden_dim=64` and pass 5%; (iii) two replay comparator-selection tests mutated result selection without matching the in-memory state copy, so the earlier state-identity check fired; (iv) the identity-only replay test mutated donor without updating its stored donor hash, so hash check fired first. Tests were corrected to isolate the intended failure branches; no production adapter/replay/fixture/threshold change was made after the frozen contract or after the passing synthetic run. The initial failed raw test log path was reused by the passing rerun; exact failure summaries are retained here as the honest failure record.
- **Known limitations inherited/preserved:** `I` is model-dependent finite-sample predictive interaction utility over the selected additive comparator, not information-theoretic synergy; residual total capacity is intentionally non-parity (frozen base+residual); official EMAP is an external hash-pinned reference under `acmmm-data/til-refs`; public code uses the approved external private namespace constant without committing private data; no real dataset adapter is implemented yet (spec only).

## 5. Source-Driven-Development Notes

No new framework-specific API was guessed or introduced. New code uses existing pinned NumPy/PyTorch/SciPy APIs and verified project components already validated in the TIL-1H/TIL-1P stages. Official EMAP loading reuses the pinned official `emap.py` file with SHA-256 verification; the existing project loader pattern (`models.py::emap_project_model` and `models_v2.select_group_stratified_subset`) is reused unchanged. Any future benchmark preprocessing will require its official repository/version/README and source-fidelity audit before implementation, so no unverified external claims are made here.
