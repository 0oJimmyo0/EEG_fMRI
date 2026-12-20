# A1-E1C Independent Verification Report

**Date:** 2026-12-20  
**Branch / Worktree:** `codex/acmmm-audit` / `.work/acmmm-audit`  
**Base HEAD:** `acaf116df11f904b7211ff14ed2ae184316fc9c6`  
**Final Valid Pre-Score Freeze Receipt SHA-256:** `be73ff22deb09ade11197739426a08aa031ddf6c1d9823820aee1a49307bbd47`  
**Independent Replay Public Receipt:** `acmmm/paper_a/receipts/A1E1C_INDEPENDENT_REPLAY_RECEIPT.json` SHA-256 `a3a6ae3c99ef591e9e7a7d60d3cb9a7b772490e17c16b35cc09adc3244211fdd`  
**Replay Status:** **`VERIFIED`** — zero production `acmmm` imports (AST-verified), all stages passed, all fail-closed negative checks passed.

## 1. Provenance and Independent Replay Evidence

The independent replay verifier (`a1e1c_independent_replay.py`; AST contains no `acmmm` imports) read only frozen external/private artifacts and public receipts and independently replayed all E1C numerical results, matched-support calculations, oracle fits, actual estimator outputs, convergence receipts, and provenance hashes:

- Provenance checks: `53` (freeze/audit/scope private hash links, frozen E1B receipt hashes, historical Gate I `NOT_MET` preservation, Protocol R manifest hash, official PID/LSMI source hashes, frozen A1E1A feature hashes, E1C private-result hash links, E0 LSMI reference hash), max diff `0.0`.
- C1 matched-support disagreement: `3,413` checks, max diff `0.0`. Replayed E/I/D raw/micro/group-macro, `<=1e-12` identities (`max identity error = 0.0`), E1B gap consistency, subset selector/hash identity, full extended metrics, group descriptive paired effects, CC/GC paired risk changes full-role/matched-subset, donor permutation/closure/outside identity/changed pair counts, `unimodal_a` invariance, aggregate seed summaries, and subset pairwise Jaccard.
- C2 construction oracle: `3,600` checks, max diff `0.0`. Replayed privileged input exclusion/only-two-emotion inputs, role cell counts/deterministic map/occupancy, smoothed unimodal/additive/saturated grid fits and source_select selection, all raw and calibrated metrics including per-class/SAR, decompositions/identities, temperature objectives, empirical entropy and additive empirical oracle optimization, and empirical-oracle identities.
- C3 discretization: `401` checks, max diff `0.0`. Independently recomputed source_train-only distributions/KMeans grids/seeds (`labels` exact, centers/inertia/label hashes/counts/determinism match), no target-label/assessment-fitting flags.
- C3 official PID: `1,481` checks, max diff `1.61e-15`. Independently recomputed official objective, constraints (sum/marginals/nonnegativity), `R/U0/U1/S/I_P` components and nat↔bit conversions from saved `Q/P`; verified all `5` controls, `4` construction, and `60` representation runs, solver status/acceptance policy, ECOS/CLARABEL crosscheck agreement, never-SCS flag, occupancy counts, C2-count and discretization-label-derived `P_active` identities, and stored E0R/A1Q controls.
- C3 official LSMI: `1,216` checks, max abs diff `4.35e-4` (saved-state forward subset on native torch `<=1e-3` tolerance; RUS/identity recomputations much tighter). Independently replayed source_train-only standardization stats and private standardized features, all pointwise arrays -> RUS -> means/identities/negative components, per-seed convergences/state-immutability/gates, worker artifact hashes, saved state dict pre/post hashes, saved-state subset forward checks for `I_X1Y/I_X2Y/I_X12Y/H_X1/H_X2`, aggregate summaries, all 30 controls vs E0 reference, units/RUS probes, and held-out semantics.
- C4 Gate D: `1,606` checks, max diff `1.39e-17`. Independently recomputed role family values/means/std/range/sign counts/flip flags, all 13-family seed matrices, pairwise sign counts/concordance/Spearman correlations, construction deterministic values, resolution means/flip flags, cross-role signs, mechanism rubric statuses M1–M5, representation-limitation numeric links, and descriptive model-selection facts; verified Gate D scientific flag remains `false` and Gate I `NOT_MET` preserved.
- Fail-closed negative checks: `10/10` passed (nonfinite logits, out-of-range/invalid float targets, group-length mismatch, PID sum/negative/identity violations, subset determinism, RUS sum preservation, zero-production-import self-check).
- Total: `11,780` checks (`11,717` numeric/replay + `53` provenance + `10` fail-closed), all stages passed; replay itself did no new scoring/fitting and no confirmation access.

**Verifier-only revision disclosure:** pre-formal verifier testing found two implementation issues (saturated helper `NameError`; near-zero signed-zero LSMI count tolerance) and the first formal replay attempt failed only a verifier local E1B freeze-hash constant typo after all numerical checks passed. Pre-fix verifier sources/failed logs/failed formal receipt are preserved under `preserved_replay_verifier_v1/`, `preserved_replay_verifier_v2/`, `preserved_failed_replay_formal_v1/`, and external `logs_v1/`; corrected replay rerun is `VERIFIED` (log `e1c_independent_replay_formal_run__v0002.log`). No production script/config/protocol/result was changed; final receipt records the replay verifier hash difference from freeze explicitly.

## 2. Regression Test Evidence

- **Existing Paper A pre-sanity suite:** `58/58` passed in `46.304 s` (native environment, log `logs_v1/e1c_existing_paper_a_tests_presanity__v0001.log`).
- **Complete Paper A suite (including new A1-E1C tests):** ``67/67` passed in `11.802 s` (native environment, log `logs_v1/e1c_paper_a_tests_closeout__v0002.log`; first run after test-only assertion fix; 66/67 failed log v0001 preserved)`.
- **Legacy `acmmm/tests`:** `164/164` passed in `32.134 s` (existing `venv-nifti` Python, log `logs_v1/e1c_acmmm_legacy_tests_venv_nifti__v0002.log`; initial command-path error log `...__v0001.log` preserved, no test failure).
- **Legacy TIL tests:** `99/99` passed in `410.329 s` (existing `venv-nifti` Python, log `logs_v1/e1c_til_legacy_tests_venv_nifti__v0001.log`).
- Public-safe scrub: all `A1E1C_*_RECEIPT.json` receipts checked for clip-like identifiers/private field leakage by the A1-E1C qualification tests; zero leaks found.

## 3. Resource Accounting and Failure/Revision Preservation

Public receipt `acmmm/paper_a/receipts/A1E1C_RESOURCE_ACCOUNTING_RECEIPT.json` SHA-256 `f3ab8ea57899680c01a1520331d66af1d59cea6dc089f2a2b7a3c409951675d9`, status **`WITHIN_A1E1C_CEILINGS`**:

- `21` counted attempts, `6` failed/interrupted (all counted; superseded completed attempts also included): CPU **`2.6187 / 24`** core-hours (`9,427.32 s` self+children including conservative failed/self-test estimates and killed LSMI timeout estimate); GPU **`0 / 2`** A6000-hours (CPU-only); max concurrent GPUs `0`; stage apparent storage at accounting **`104,469,129 B` (~99.6 MiB) `/ 3 GiB`**.
- Zero new dataset downloads, zero new checkpoint downloads, zero backbone training, zero confirmation access bytes, zero new package installs. Authorized E1C counts verified: official PID controls `5`, construction `4`, representation `60`; official LSMI controls `30`, real seeds `5`; SCS never invoked.
- **Preserved failures/revisions (external):** `preserved_superseded_freeze_v1/`, `preserved_superseded_freeze_v2/` (superseded receipts/private outputs/partial counts with `SHA256SUMS.txt`); `preserved_failed_lsmi_formal_v1_timeout/` (deterministic standardized-features partial only, killed 600s tool-timeout attempt); `preserved_replay_verifier_v1/`, `preserved_replay_verifier_v2/`, `preserved_failed_replay_formal_v1/` (verifier-only revisions and failed first formal replay); versioned failed logs for PID self-test, C0 audit static-check attempt, C2 serialization attempt, discretization mean keyword attempt, LSMI timeout, replay verifier/preformal/formal-hash failure, and legacy test command retry. No failed partial output was used in final results.

## 4. Verification Boundaries

- Historical E1B results, receipts, and Gate I outcome `GATE_I_DESCRIPTIVE_SCREENING_NOT_MET` remain preserved unchanged. E1C does not declare Gate I or Gate D scientifically established; C4 `gate_d_scientifically_established=false`, pending researcher review.
- Development role is secondary; confirmation remains sealed/unacquired. No independent-speaker significance claims; no positive-control/statistical-confirmation claim; no TIL-2 initiation; no new downloads/checkpoints/backbone training/packages.
- All production E1C scripts match final valid freeze v3 code hashes; only the independent replay verifier and the test file have documented verifier-only/test-only post-freeze fixes with preserved pre-fix sources/logs and no production/protocol/result change (`preserved_replay_verifier_v1/`, `preserved_replay_verifier_v2/`, `preserved_failed_replay_formal_v1/`, `preserved_tests_postfreeze_assertion_fix_v1/`).
