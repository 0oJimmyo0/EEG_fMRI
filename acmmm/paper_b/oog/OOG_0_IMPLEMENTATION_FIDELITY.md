# OOG-0B Implementation Fidelity — Analytical Objectives, Solvers, Provenance, and Tests

**Date:** 2026-12-19
**Branch / Worktree:** `codex/acmmm-robust-fusion` / `.work/acmmm-robust-fusion`
**Protocol freeze:** `acmmm/paper_b/oog/OOG_0_PROTOCOL_FREEZE.md` (committed before scoring; references Pre-Score Errata 1 and 2 below)
**Status:** OOG-0B implementation and independent numerical/fail-closed unit verification complete. No frozen-seed assessment scoring was performed in OOG-0B; OOG-0C execution follows OOG-0B commit.

---

## 1. Scope and Provenance Classification

OOG-0B implements an independently derived analytical linear suite for the frozen synthetic design: no neural architecture, no official model reproduction, no GPU, no real dataset/checkpoint acquisition. All implementation files are public-safe code/tests under `acmmm/oog/` and `acmmm/tests/test_oog0.py`; no private arrays/predictions are committed.

### 1.1 Reference formulations and official-code provenance

| Reference | Version/hash inspected | Relevant formulation | Official implementation provenance | Relationship to our implementation |
|---|---|---|---|---|
| **Learning from Aggregate Observations**, NeurIPS 2020, `https://proceedings.neurips.cc/paper/2020/file/5b0fa0e4c041548bb6289e15d865a696-Paper.pdf` | Official PDF private copy SHA-256 `f46da07ba2fe2343790c074a8890c7a28f915f0e02984dc45bddb7861a47497a` (454,932 B) | Aggregate-observation assumption §2.2, MLE `E[log p(Y|X_{1:K};W)]` Eq. (3–4), Gaussian mean-observation loss Eq. (9–11), direct mean-label baseline §6.2 | **No paper-linked official implementation located** in targeted source verification (paper text has no code link; reproducibility-index record reports no explicit source-code release). We did not claim an official code reproduction. | Our linear shared-predictor aggregate objective `Σ_r ||A_r W x_r - y_r||² + λ||W||_F²` is an **independently derived analytical adaptation** of aggregate/observation-consistency supervision, not an official implementation or reproduction. |
| **Unsupervised Learning From Incomplete Measurements for Inverse Problems**, NeurIPS 2022, `https://papers.neurips.cc/paper_files/paper/2022/file/203e651b448deba5de5f45430c45ea04-Paper-Conference.pdf` | Official PDF private copy SHA-256 `5aa7f2fa7134dfda0732209d863a2b8eeb7024ab2711845fbd98f70dbb1cfdef` (3,475,296 B) | Measurement model `y=Ax+ε`, multi-operator rank necessary conditions Prop. 4.1/Thm. 4.2, MOI loss Eq. (19): measurement consistency `||y-A_g f(y,A_g)||²` + stochastic cross-operator consistency | Official repository `https://github.com/edongdongchen/MOI` verified at commit `b90c219d81ea5181d74a40bf1006fbdd51781b47` (shallow read-only private reference clone; `moi/moi.py` inspected: `loss_mc = MSE(y1,y0)`, `loss_coc = MSE(x2,x1)`). | Our **observation-consistent shared linear** baseline independently derives only the measurement-consistency term for a shared `W x` predictor; no deep MOI network/architecture or official training recipe is reproduced. Cross-operator network consistency is not applicable without a separate per-operator reconstruction network. |

Reference transfers were private read-only and well below the 50 MB cap; no official code was imported into Git.

### 1.2 Pre-score protocol errata (before any assessment scoring)

1. **Pre-Score Erratum 1 (normalization typo):** corrected pooled per-operator slot weights from the typographical `n_k/N` denominator to normalized `w_k = n_k / Σ_j n_j` (sum = 1; four equal slots → 1/4; independent single slot → 1), and clarified that metadata-mismatch identifiability metrics use the true physical design. No operators/data/splits/seeds/grids/metrics/gates changed.
2. **Pre-Score Erratum 2 (aggregate normal-operator factorization):** first freeze text erroneously wrote a factored normal equation `S W X + λW=C` with separate sums `S=Σ A^T A`, `X=Σ x x^T`. Objective `J_agg(W;λ)=Σ_r ||A_r W x_r - y_r||² + λ||W||_F²` was and remains unchanged; the exact normal operator is `H=Σ_r (x_r x_r^T ⊗ A_r^T A_r)=Σ_slots (X_k ⊗ A_k^T A_k)`, with `(H+λI_512)vec(W)=vec(C)`. The invalid factorization was detected by the independent augmented-least-squares test; no assessment scoring had occurred before correction. Both errata are recorded in `OOG_0_PROTOCOL_FREEZE.md` and `DECISION_LOG.md` (PB-D-016/PB-D-017).

---

## 2. Analytical Objective Derivations

Notation: `W ∈ R^{32×16}`, `x_r ∈ R^16`, `A_r ∈ R^{8×32}`, `y_r ∈ R^8`, `vec(W)` column-major (Fortran order), `λ` positive ridge scalar. `A_r^+` is the standard Moore–Penrose pseudoinverse (`32×8`). In our frozen orthonormal-row operators `A_r A_r^T=I_8` and `A_r^+ = A_r^T`, but code uses `np.linalg.pinv` in objectives so derivations are general.

### 2.1 Joint aggregate-supervision ridge (`aggregate_ridge`)

`J_agg(W;λ) = Σ_r ||A_r W x_r - y_r||_2^2 + λ||W||_F^2`.

Gradient:
`∂J/∂W = 2 [ Σ_r A_r^T A_r W x_r x_r^T + λ W - Σ_r A_r^T y_r x_r^T ]`.

Let `C = Σ_r A_r^T y_r x_r^T ∈ R^{32×16}`, `rhs=vec(C)`. Since `vec(A^T A W x x^T) = (x x^T ⊗ A^T A) vec(W)` and `vec(A^T y x^T)=...`, the exact normal system is

`(H + λ I_512) vec(W) = rhs,   H = Σ_r (x_r x_r^T ⊗ A_r^T A_r) = Σ_slots (X_k ⊗ A_k^T A_k),   X_k = Σ_{i∈slot k} x_i x_i^T`.

`H` is symmetric PSD; for λ>0 the system is SPD. **It does not generally factor as `(Σ x x^T)⊗(Σ A^T A)`** because the operator `A_r` and source sample `x_r` covary by observation pair (Erratum 2). Production `solve_aggregate_ridge_eig` computes the symmetric eigendecomposition of `H` once per fit and solves each λ in the eigenbasis; independent SciPy/NumPy verification tests compare against explicit augmented least squares `[D; √λ I]` where `D` is the flattened scalar observation design matrix, with `max_abs_diff ≤1e-8`.

### 2.2 Observation-consistent shared linear predictor (`obs_consistent_ridge`)

Objective `min_W Σ_r ||y_r - A_r W x_r||_2^2 + λ||W||_F^2` is algebraically identical to `J_agg(W;λ)` (the residual is the negative of the aggregate residual). Implementation uses a separate solver route: explicit SciPy SPD solve of the same normal system `(H+λI)vec(W)=rhs`. In OOG-0C this is tested across every frozen config/λ and reported as **equivalence**, never as a new method. Any numerical conditioning differences at tiny λ are reported explicitly.

### 2.3 Direct coarse-target ridge (`direct_coarse_ridge`)

Using standard pseudoinverse reconstruction of each coarse observation target, `t_r = A_r^+ y_r ∈ R^{32}`, solve

`min_W Σ_r ||W x_r - t_r||_2^2 + λ||W||_F^2`.

Gradient: `W (Σ_r x_r x_r^T) + λ W = Σ_r t_r x_r^T`. With `X_total=Σ_r x_r x_r^T` and `T_X=Σ_r t_r x_r^T`, solve `(X_total + λI_16) W^T = T_X^T` (implemented via `_solve_right_ridge`). This is a direct target-space baseline: it regresses pseudoinverse coarse targets without the operator-weighted consistency normalization of `J_agg`.

### 2.4 Operator-conditioned fine pseudo-target regression (`operator_conditioned_ridge`)

For each training slot/operator `k` with observations `r∈group k`, fit

`W_k(λ)=argmin_W Σ_{r∈group k} ||W x_r - A_k^+ y_r||_2^2 + λ||W||_F^2`,
normal equation `W_k X_k + λ W_k = T_X,k` (`X_k=Σ_r x_r x_r^T`, `T_X,k=Σ_r t_r x_r^T`), solved as `(X_k+λI)W_k^T=T_X,k^T`.

Shared fine predictor for x-only metrics is the normalized slot average `W_cond = Σ_k w_k W_k`, frozen `w_k=n_k/Σ_j n_j` (Erratum 1). Validation coarse loss uses per-slot `A_k W_k x` (no fine-target leakage).

### 2.5 Per-operator coarse prediction + standard pseudoinverse (`per_operator_pred_pinv`)

For each slot `k`, fit coarse ridge `B_k(λ)=argmin_B Σ_{r∈group k} ||B x_r - y_r||_2^2 + λ||B||_F^2`; normal equation `B_k X_k + λB_k = Σ_r y_r x_r^T`, solved similarly. Reconstruct per-slot fine predictor `W_k = A_k^+ B_k` and shared fine predictor `W_pinv = Σ_k w_k W_k` with the same normalized weights. Validation coarse loss uses `B_k x`. Under orthonormal rows and matched λ, per-slot `W_k` is analytically equivalent to fitting pseudo-target ridge in z-space on the same slot; this relationship is reported transparently (both methods implemented/verified, not mislabeled as distinct novel mechanisms).

### 2.6 Privileged fine-resolution supervised ridge oracle

`W_oracle(λ)=argmin_W Σ_i ||W x_i - z_i||_2^2 + λ||W||_F^2` using source_train fine targets `z`; normal equation `(X_train+λI)W^T=Z^T X_train`; λ selected on validation fine MSE using `z_val`. Explicitly privileged; never passed to non-oracle methods or scientific gate comparisons. Analytical conditional mean `M` is the exact population oracle (error floor `32 σ_η²=8`).

---

## 3. Implementation Modules and Safeguards

| File | Role |
|---|---|
| `acmmm/oog/__init__.py` | Package marker |
| `acmmm/oog/oog0_core.py` | Frozen constants, exact operator/M construction, deterministic RNG/base splits, group IDs, `NonOracleObservations` dataclass, analytical solvers, validation selection, assessment metrics, analytical oracle risks, nullspace-perturbation/control helpers, fail-closed guards |
| `acmmm/oog/oog0_runner.py` | OOG-0C orchestration: freeze receipt, private operators/results/predictions/resource artifacts, 540 configs, controls/gates summaries |
| `acmmm/oog/oog0_replay.py` | OOG-0D independent replay (no production imports), independent formulas/solvers/metrics/gates, private replay receipt |
| `acmmm/tests/test_oog0.py` | Self-contained unit/fail-closed tests (13 tests at OOG-0B) |

**Fail-closed guards verified by tests:**

- `validate_operator` rejects wrong shape, non-finite or non-row-full-rank operators.
- `validate_fit_slots` rejects incorrect operator matrices/order and metadata-mode misuse; `validate_regime_design` / `validate_design_rank` reject rank misclassification (e.g., partial design submitted as full).
- `validate_budget_values` / `validate_budget_pair` reject unequal scalar supervision budgets; frozen matched budget values verified for repeated (32N) vs independent (8N).
- `guard_non_oracle_payload` rejects forbidden fine-target fields (`z`, `fine_target`, `latent`, etc.); `NonOracleObservations` has no `z`/`eta` fields; `fit_selected_non_oracle_methods` signature accepts only `(train_obs, val_obs, lambda_grid)`; fine `z` is used only in oracle/assessment/control paths.
- Split groups verified disjoint and complete (`validate_split_groups` for seeds 0–4).
- `oog0_replay.py` AST test confirms no production `acmmm.oog`/core/runner imports.

---

## 4. OOG-0B Numerical Verification Results (Unit/Fail-Closed Fixtures)

Command run (single-threaded, CPU only): `python -m unittest acmmm.tests.test_oog0 -v` → **13/13 tests passed** in ~0.8s (fixture run; see private receipt/log for exact timestamp). Key verified facts:

- Frozen `M` has `M^T M=I_16` to `≤1e-12`; all seven core/probe operators and four redundant operators have rank 8 with orthonormal rows; redundant rowspace/projector equals `A_avg`; design ranks `single/redundant=8`, `full=32`, `partial=24`; partial `A_held_in` projection residual `≤1e-12`, `A_held_out` residual `0.5` per-row squared norm.
- Matched scalar budgets: repeated `32N`, independent `8N`; equal across compared single/redundant/full/partial regimes; fail-closed unequal-budget checks raise.
- Independent augmented least-squares parity: production eigen solver and SciPy SPD/Kronecker-style normal solver match explicit flattened augmented least-squares `W_ref` to `≤1e-8` in fixture; normal-equation residual `≤1e-10`.
- Observation-consistent vs aggregate: selected solutions match to `≤1e-8` abs and `≤1e-8` relative Frobenius in fixture; selected λ identical; all-λ relative differences reported (bounded by ill-conditioned tiny λ; see synthetic results for actual global max).
- Oracle fine ridge matches independent SciPy ridge solve to `≤1e-9`.
- Non-oracle target-leakage guard passes; changing a separate fine `z` array does not change non-oracle fitted `W`.
- Nullspace perturbation control: training/validation/identifiable/held-in predictions invariant to `≤1e-10`; nullspace/fine predictions change `>1e-8`; full-rank design has no null perturbation.
- Analytical population oracle: `oracle_fine_nmse_pop=1/3`, `excess_fine_pop(M)=0`; partial oracle nullspace recovery fraction `>0.2`; non-oracle partial W has `P_N W≈0` and nullspace recovery fraction `≈0`; individual latent reconstruction diagnostic noiseless `MSE≈0` vs conditional-mean oracle MSE `8` (distinct quantities).

No frozen-seed assessment scoring was performed in OOG-0B. Resource usage so far is negligible relative to caps (0 GPU; small single-core unit-test/reference inspection). OOG-0C execution uses the committed protocol/freeze receipt and records full resource/storage accounting privately.

## 6. Post-Initial-Execution Numerical Stabilization (Preserved Initial Run)

The first OOG-0C execution (commit `7986e72`) completed 540 configs but failed technical prechecks and was preserved under private `initial_run_v1/` with `SHA256SUMS.txt` rather than accepted. Systematic debugging identified two implementation issues, with no change to objective, operators, data/splits/seeds, grids, metrics, or scientific gates:
1. **Ill-conditioned normal nullspace leakage at λ=`1e-8`:** full-space normal solves `(H+λI)w=rhs` amplified rounding in numerical zero modes by `1/λ`, causing aggregate vs obs-consistent W differences up to `4.31e-4` (relative `6.15e-4`) even though both solve the same objective and `rhs` lies mathematically in `range(H)`. Both solvers were stabilized by restricting to the numerical range of symmetric PSD `H` (non-zero eigenmodes above relative tolerance `1e-10`; exact solution in null modes is zero). Eigen-range and separate SciPy range-reduced SPD solver routes now agree to machine precision; independent explicit augmented least-squares test remains passing (`≤1e-8`).
2. **Control-summary aggregation bug:** held-out `A_held_in` predictions are invariant under nullspace perturbations only when rows of `A_held_in` lie in `U_train` (partial/heldout regimes); in single/redundant regimes `A_held_in` is outside the rank-8 block-mean subspace and is expected to change. Runner now reports/checks partial-design invariance separately from single/redundant expected non-invariance; per-config controls themselves were already correctly invariant on `U_train` and sensitive in nullspace.

Initial-run artifacts are preserved privately and not edited; clean OOG-0C rerun and OOG-0D independent replay are required before any final claim.
