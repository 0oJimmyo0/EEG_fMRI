# OOG-0 Protocol Freeze — Synthetic Problem Qualification

**Date:** 2026-12-19
**Branch / Worktree:** `codex/acmmm-robust-fusion` / `.work/acmmm-robust-fusion`
**Starting HEAD:** `e0888ebd3b183e2124159753059134249cc3cfe4` (B1A closeout)
**Stage:** OOG-0A protocol freeze. **This document is committed before any frozen-seed assessment scoring.**
**Status:** Researcher-approved redirection recorded. The previous robust complementary fusion formulation is retired; all B0/B1A findings/decisions are preserved. Paper B now investigates **Observation-Operator Generalization (OOG)**: cross-modal prediction from heterogeneous coarse observations. Novelty remains provisional. `TIL-2` remains blocked. No real-dataset/checkpoint acquisition, no new neural architecture, no OOG-1 launch.

---

## 1. Scope, Resource Caps, and Source-Driven Context

### 1.1 OOG-0 scope

OOG-0 uses controlled linear algebra and synthetic linear-Gaussian data only:

- source dimension `p = 16`, fine target dimension `q = 32`;
- known linear conditional-mean mapping `E[z|x] = M x`, independent source samples, controlled latent residual noise;
- known linear observation operators `A` (averaging, subsampling, filtering) with `y_A = A z + ε`;
- separate repeated-measurement and independently sampled operator regimes;
- group-disjoint train/validation/assessment splits;
- training sample sizes `N_train ∈ {128, 512, 2048}`; seeds `0,1,2,3,4`;
- six controlled regimes, matched total scalar supervision budgets, noiseless/noisy observation arms, metadata-mismatch control, nullspace-invariance control, and analytical/oracle references.

**Hard caps:** 0 GPU-hours; ≤4 CPU-core-hours; ≤500 MB additional persistent storage; ≤50 MB reference source-code transfer; no real-dataset/checkpoint acquisition; no sealed-partition access; no new neural architecture; no changes to Paper A, ICME, main, or historical ACM MM worktrees; do not initiate OOG-1.

### 1.2 Source formulations inspected (provenance distinctions)

These references motivate terminology and baseline formulas only; **none is claimed as an exact official reproduction or new method**:

1. **Learning from Aggregate Observations**, NeurIPS 2020, official PDF `https://proceedings.neurips.cc/paper/2020/file/5b0fa0e4c041548bb6289e15d865a696-Paper.pdf` (downloaded private read-only copy SHA-256 `f46da07ba2fe2343790c074a8890c7a28f915f0e02984dc45bddb7861a47497a`; 454,932 B). Inspected aggregate-observation assumptions (§2.2), MLE objective `E[log p(Y|X_{1:K};W)]` (Eq. 3–4), regression-via-mean Gaussian likelihood/loss (Eq. 9–11), and the direct-mean-label baseline (§6.2). **No official paper-linked implementation repository was located in targeted source verification.** Our linear shared-predictor aggregate objective below is an independently derived linear adaptation, not an official reproduction.
2. **Unsupervised Learning From Incomplete Measurements for Inverse Problems**, NeurIPS 2022, official PDF `https://papers.neurips.cc/paper_files/paper/2022/file/203e651b448deba5de5f45430c45ea04-Paper-Conference.pdf` (SHA-256 `5aa7f2fa7134dfda0732209d863a2b8eeb7024ab2711845fbd98f70dbb1cfdef`; 3,475,296 B). Inspected measurement model `y = Ax + ε`, multiple-operator necessary rank condition (Proposition 4.1/Theorem 4.2), and MOI loss Eq. (19): measurement consistency `||y - A_g f(y,A_g)||²` plus random cross-operator consistency `||x̂ - f(A_s x̂, A_s)||²`. Official repository `https://github.com/edongdongchen/MOI` verified at commit `b90c219d81ea5181d74a40bf1006fbdd51781b47` (shallow read-only private reference copy; `moi/moi.py` inspected: `loss_mc = MSE(y1,y0)`, `loss_coc = MSE(x2,x1)`). Our shared linear observation-consistent predictor is an independently derived analytical baseline using only the measurement-consistency term; it is not the official deep MOI implementation.
3. Reference transfers total ~`5.8 MB`, below the 50 MB cap; exact private sizes/hashes are recorded in `DATA_STORAGE_LEDGER.md`.

---

## 2. Frozen Generative Model

### 2.1 Dimensions and conditional-mean mapping

- `p = 16`, `q = 32`, latent block structure `L = 4` coordinates per block and `B = 8` blocks (`B L = 32`).
- For each independent sample `i`: `x_i ~ N(0, I_16)`; `η_i ~ N(0, σ_η² I_32)` independent of `x_i`.
- Fixed latent residual noise **`σ_η = 0.5`** (`σ_η² = 0.25`).
- `z_i = M x_i + η_i`, so known analytical conditional mean `E[z_i | x_i] = M x_i`; `η_i` is individually unpredictable from `x_i` (irreducible population residual trace `q σ_η² = 8`).
- **Frozen `M` (32×16)**: orthonormal DCT-II columns `k = 0..15` for coordinate `j = 0..31`:
  - `M[j,0] = 1/sqrt(32)`
  - `M[j,k] = sqrt(2/32) * cos(π * (j + 0.5) * k / 32)` for `k = 1..15`.
  - `M^T M = I_16`; `trace(M M^T) = 16`; total target energy `E||z||² = 16 + 8 = 24`; analytical oracle conditional-mean fine NMSE `8/24 = 1/3`.

### 2.2 Observation model and noise arms

For each observation of latent `z_i` under known operator `A ∈ R^{8×32}`:
`y_A = A z_i + ε`, `ε ~ N(0, σ_obs² I_8)` independent of `x_i`, `η_i`, and other observations. All frozen operators have `m = 8` scalar rows and are full row rank (`rank = 8`).

- **Noisy arm (primary scientific gate arm): `σ_obs = 0.5`.**
- **Noiseless arm (control): `σ_obs = 0.0`** (same generative code, noise multiplied by zero; no other changes).
- Observation-target evaluation metrics use **noiseless target functionals `A z`** unless explicitly labeled otherwise; training/validation fit and source-only λ selection use the available observations `y` (noisy or noiseless according to arm). Observation-noise floor is reported separately.

---

## 3. Frozen Operators

All operators are constructed blockwise: for each block `b = 0..7`, row `b` is nonzero only on coordinates `4b, 4b+1, 4b+2, 4b+3`, with one of the following 4-coordinate patterns (all rows norm 1 and orthogonal within an operator, giving operator singular values all 1.0, rank 8):

| Operator | Pattern on each block | Family | Rank | Singular values |
|---|---|---:|---:|---|
| `A_avg` | `[0.5, 0.5, 0.5, 0.5]` | block averaging | 8 | eight `1.0` |
| `A_sub` | `[1, 0, 0, 0]` | coordinate subsampling | 8 | eight `1.0` |
| `A_filt1` | `[0.5, 0.5, -0.5, -0.5]` | two-half filtering contrast | 8 | eight `1.0` |
| `A_filt2` | `[0.5, -0.5, 0.5, -0.5]` | alternating high-frequency filtering | 8 | eight `1.0` |
| `A_sub2` | `[0, 1, 0, 0]` | alternate coordinate subsampling | 8 | eight `1.0` |
| `A_held_in` | `[0, 0, 1/sqrt(2), 1/sqrt(2)]` | held-out last-two average | 8 | eight `1.0` |
| `A_held_out` | `[0, 0, 1, 0]` | held-out coordinate subsampling containing unidentified components | 8 | eight `1.0` |

### 3.1 Redundant operator family (unchanged observable subspace)

Define orthogonal 8×8 matrices:

- `C8[j,k] = sqrt(1/8)` if `k = 0`, else `sqrt(2/8) * cos(π * (j + 0.5) * k / 8)` (`j,k = 0..7`; orthonormal DCT-II);
- `P8[j,k] = 1` iff `k = (j - 1) mod 8`, else `0` (cyclic permutation, equivalent to `np.roll(np.eye(8), 1, axis=0)`);
- `S8 = diag(1, -1, 1, -1, 1, -1, 1, -1)`;
- `Q0 = I8`, `Q1 = C8`, `Q2 = P8`, `Q3 = S8 @ C8`.

Twelve redundant operators are `A_red_k = Q_k @ A_avg` for `k = 0..3`. Each has rank 8, singular values eight `1.0`, and **identical rowspace** to `A_avg` (block-mean subspace). The redundant design uses all four `A_red_0..A_red_3`; it does not enlarge the observable subspace.

### 3.2 Frozen regime designs and matched scalar budgets

For each regime, training/validation/assessment operator slots are frozen as follows. Repeated-measurement mode applies all slots to each sample (same latent `z_i`); independent mode assigns exactly one slot per sample using deterministic balanced assignment `slot = sample_index mod K`.

| ID | Regime | Repeated slots (`K = 4`, all per sample) | Independent slots (`K`, one per sample) | Unique operator count | Joint design rank |
|---:|---|---|---|---:|---:|
| 1 | `single_rank_deficient` | `[A_avg, A_avg, A_avg, A_avg]` (four repeated noisy/clean copies of one operator) | `[A_avg]` (`K=1`) | 1 | 8 |
| 2 | `redundant_operators` | `[A_red_0, A_red_1, A_red_2, A_red_3]` | `[A_red_0, A_red_1, A_red_2, A_red_3]` (`K=4`) | 4 | 8 |
| 3 | `complementary_full` | `[A_avg, A_sub, A_filt1, A_filt2]` | same (`K=4`) | 4 | 32 |
| 4 | `complementary_partial` | `[A_avg, A_sub, A_filt1, A_sub2]` | same (`K=4`) | 4 | 24 |
| 5 | `heldout_inside_identifiable` | `[A_avg, A_sub, A_filt1, A_sub2]` (same partial training design as regime 4) | same (`K=4`) | 4 | 24 |
| 6 | `heldout_with_unidentified` | `[A_avg, A_sub, A_filt1, A_sub2]` (same partial training design as regime 4) | same (`K=4`) | 4 | 24 |

**Regimes 4–6 share the identical partial training design/data support** so that differences in held-out operator behavior isolate identifiable vs unidentified functional components. Regime 4 primary view uses training-design/nullspace metrics; regime 5 primary view uses `A_held_in`; regime 6 primary view uses `A_held_out`.

**Matched total scalar supervision budgets (per training seed/regime):**

| Sampling mode | Rows/sample | Total scalar supervision | Matched comparisons |
|---|---:|---:|---|
| Repeated-measurement | 4 slots × 8 = **32** | **32 × N_train** | single (four repeats) vs redundant vs full complementary; partial used consistently across 4–6 |
| Independently sampled | 1 slot × 8 = **8** | **8 × N_train** | single (`K=1`, all samples) vs redundant/full/partial (`K=4`, balanced `N/4` each); all have same `8 × N_train` scalar labels |
| Fine-target oracle (privileged) | 1 fine target/sample | N_train × 32 fine scalars | Explicitly privileged; never budget-matched to non-oracle methods and never used for scientific gate comparisons |

Sample/measurement/operator counts are reported separately from design rank, singular values, and conditioning.

### 3.3 Identifiability definitions

For a given regime/mode/seed/N, let `S_train = Σ_r A_{fit,r}^T A_{fit,r}` (sum over all training observation entries; positive semidefinite 32×32). Define:

- `U_train = range(S_train)` with orthogonal projector `P_U`; `U_train^⊥ = null(S_train)` with projector `P_N = I - P_U`.
- **Population shared-predictor identifiability:** for squared aggregate loss with independent `x` having positive-definite covariance, population normal equation is `S_train (W - M) Σ_x = 0`; hence identifiable functionals are `a^T z` for `a ∈ U_train` (`P_U(W-M)=0` for consistent population solutions), while predictions in `U_train^⊥` are not constrained by training observations. Under both sampling modes, rank/observable subspace is governed by the **joint measurement design** `S_train` (equivalently the span of all training operator rows), not by assuming that stacking operators applied to different samples identifies individual latent vectors.
- **Repeated vs independent distinction:** in repeated mode one sample supplies all `K` operators for the same `z_i`, so a full-rank stacked operator can also reconstruct an individual `z_i` from `y_stack` if both the operator stack and noise allow (diagnostic only; not used for non-oracle training). In independent mode each sample supplies one operator and latent `η_i`; the shared conditional-mean predictor is still governed by the joint design over the population, but individual latent reconstruction is not implied. Both modes are executed and reported separately.
- **Frozen analytical design facts:** `rank(S)=8` for regimes 1–2, `32` for regime 3, `24` for regimes 4–6. `A_held_in` rows lie in `U_train(partial)` (projection residual `≤1e-12`), while `A_held_out` has nonzero component in `U_train(partial)^⊥` (per-row squared residual norm `0.5` (nonzero component in the partial nullspace); exact frozen matrix in code/private operators artifact); `A_held_in` is **not** in the rank-8 block-mean subspace of regimes 1–2, and `A_held_out` contains partial-nullspace component. Full design `U_train = R^32`.

---

## 4. Frozen Data Generation, Splits, Seeds, and Sample Sizes

### 4.1 Deterministic RNG streams

Base entropy constant `BASE_SEED = 20261219`. For each seed `s ∈ {0,1,2,3,4}` and role code `r ∈ {train:1, validation:2, assessment:3}`, streams use NumPy `default_rng([BASE_SEED, s, r, stream_code])`:

- `stream_code=1`: `x` standard normal draws shape `(max_n_role, 16)`.
- `stream_code=2`: `η_std` standard normal shape `(max_n_role, 32)`; `z = x @ M.T + 0.5 * η_std`.
- `stream_code=3`: `ε_std` standard normal shape `(max_n_role, 32)`; observations use `ε_std` slices scaled by `σ_obs` (`0.5` noisy; `0.0` noiseless):
  - repeated mode (K=4 slots): observation for slot `k` uses columns `[8k : 8(k+1)]`;
  - independent mode: each sample's single observation uses columns `[0:8]`.
- `stream_code=4`: `null_perturbation` standard normal coefficients (control only).

Max sample pools: train `2048`, validation `256`, assessment `1024`. For `N_train = 128` or `512`, training uses the first `128`/`512` rows of the same max train pool (nested support for sample-size sensitivity). Every method in a regime/mode/noise/sample-size/seed cell uses the identical `x, z, η_std, ε_std`, operators, and split; no method-specific resampling.

### 4.2 Group-disjoint splits

Group size = `16` independent samples per administrative group; groups never cross roles. For each seed:

- train group IDs `seed*1_000_000 + 0 .. N_train/16 - 1` (`8/32/128` groups for N=128/512/2048);
- validation group IDs `seed*1_000_000 + 10000 .. 10015` (`16` groups, 256 samples);
- assessment group IDs `seed*1_000_000 + 20000 .. 20063` (`64` groups, 1024 samples).

Train/validation/assessment group ID sets are pairwise disjoint; source samples are iid within/between roles (no group-shared latent state). Validation is the **source-only model-selection role**; assessment is used only for offline evaluation of frozen predictors/metrics. Fine targets `z` are never passed to non-oracle training, validation selection, normalization, hyperparameter selection, or early stopping.

---

## 5. Frozen Baselines and Analytical Objectives

All linear methods below are **independently derived analytical baselines** (no official neural architecture; no official reproduction claimed). For an observation pair r (sample i, slot k), write `x_r ∈ R^16`, operator `A_r ∈ R^{8×32}` (fit operator metadata; correct by default), `y_r ∈ R^8`, and standard Moore-Penrose pseudoinverse `A_r^+`.

### 5.1 Methods

1. **`direct_coarse_ridge`** — Direct coarse-target ridge regression using standard pseudoinverse targets with uniform per-observation weighting:
   `W_direct(λ) = argmin_W Σ_r || W x_r - A_r^+ y_r ||_2^2 + λ ||W||_F^2`.
   For repeated samples, r runs over all sample-slot observation pairs (identical x repeated for each slot); for independent mode one pair per sample.
2. **`operator_conditioned_ridge`** — Operator-conditioned fine pseudo-target regression: for each slot/operator `k` with training observations `r ∈ group k` (`n_k` observation pairs in slot k; repeated `n_k=N` per slot; independent `n_k=N/K` per slot), fit
   `W_k(λ) = argmin_W Σ_{r∈group k} || W x_r - A_{fit,k}^+ y_r ||_2^2 + λ ||W||_F^2`.
   Shared fine predictor for x-only/fine/held-out metrics is the normalized per-slot average `W_cond = Σ_k w_k W_k` with frozen weights `w_k = n_k / Σ_j n_j` (sum of weights = 1; e.g., four equal slots give `w_k = 1/4`; independent single slot gives `w_0 = 1`). Coarse validation predictions use per-slot `A_{fit,k} W_k x`; λ selected by validation coarse loss.
3. **`per_operator_pred_pinv`** — Per-operator coarse prediction followed by standard pseudoinverse reconstruction: for each slot/operator `k`, fit coarse ridge
   `B_k(λ) = argmin_B Σ_{r∈group k} || B x_r - y_r ||_2^2 + λ ||B||_F^2` (`B ∈ R^{8×16}`); reconstruct per-slot fine map `W_k = A_{fit,k}^+ B_k`; shared fine predictor `W_pinv = Σ_k w_k W_k` with the same frozen normalized slot weights `w_k = n_k / Σ_j n_j` (sum weights = 1). Coarse validation prediction uses `B_k x`; λ selected by validation coarse loss. (Under orthonormal row operators and matched λ, per-slot `W_k` is analytically related to pseudo-target ridge; any exact equality found is reported, not hidden.)
4. **`aggregate_ridge`** — Joint aggregate-supervision least squares/ridge:
   `W_agg(λ) = argmin_W J_agg(W;λ)`, where
   `J_agg(W;λ) = Σ_r || A_r W x_r - y_r ||_2^2 + λ ||W||_F^2`.
   Exact analytical normal system in column-major `vec(W) ∈ R^512`: let `C = Σ_r A_r^T y_r x_r^T` (32×16) and `rhs = vec(C)`; the exact normal operator is
   `H = Σ_r (x_r x_r^T ⊗ (A_r^T A_r)) = Σ_slots (X_k ⊗ (A_k^T A_k))` (512×512, where `X_k = Σ_{i in slot k} x_i x_i^T`), and
   `(H + λ I_512) vec(W) = rhs`.
   **Heterogeneous-pair products do not generally factor as `(Σ x x^T) ⊗ (Σ A^T A)`**; only special identical-X repeated cases factor accordingly. Production `aggregate_ridge` precomputes the symmetric eigendecomposition of `H` once per fit, then solves each λ in the eigenbasis; `obs_consistent_ridge` solves the same normal system with a separate SciPy SPD solve route. Positive ridge grid avoids zero denominator; unpenalized least-squares limit `λ→0` is verified analytically/independently by pseudoinverse/least-squares (`λ=0` reference in implementation fidelity), while selected non-oracle ridge uses the frozen positive grid below.
5. **`obs_consistent_ridge`** — Shared observation-consistent linear predictor: minimize measurement-consistency violation of the shared conditional predictor `W x` against coarse observations, `min_W Σ_r || y_r - A_r W x_r ||_2^2 + λ ||W||_F^2`. **Protocol predeclaration:** this is expected to be algebraically identical to `aggregate_ridge` with the same λ; the implementation uses a separate solver route (explicit Kronecker normal-equation solve) and numerical checks to determine equivalence. If equivalent, OOG-0 reports equivalence (parameters/predictions/metrics max difference within tolerance) rather than claiming a new method. Any observed numerical or algebraic difference will be documented as a result, not hidden.
6. **`fine_ridge_oracle_privileged`** — Fine-resolution supervised ridge oracle, explicitly privileged: uses fine targets `z_train` and fine-target validation `z_val` to fit `W_oracle(λ)=argmin_W Σ_i ||W x_i - z_i||_2^2 + λ||W||_F^2` on source_train samples and select λ on validation fine MSE. Never used by any non-oracle method or gate comparison as if non-privileged.

**Analytical oracle references (not learned baselines):** exact conditional mean predictor `W = M` (population conditional mean `E[z|x]=M x`) and exact population risk formulas below; `oracle_fine_nmse_pop = 1/3`, `oracle_fine_mse_pop = 8`.

### 5.2 Frozen hyperparameter grid, source-only selection, and no-early-stopping

`LAMBDA_GRID = (1e-8, 1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0)` (ascending). No feature or target normalization is used; no early stopping; all linear fits are closed-form per λ.

- **Non-oracle model selection (`direct_coarse_ridge`, `operator_conditioned_ridge`, `per_operator_pred_pinv`, `aggregate_ridge`, `obs_consistent_ridge`):** evaluate unpenalized validation coarse-target MSE `MSE_val(W; fit_slots) = mean over all validation scalar observation residuals (A_{fit} W_slot x_val - y_val)^2` for each λ; select λ minimizing `MSE_val`, tie-break smaller λ (ascending grid, update only on strict `<`). Validation uses only `x_val, y_val, operators` and never fine `z_val`.
- **Privileged oracle:** select λ by validation fine-target MSE `mean ||W x_val - z_val||²`; tie-break smaller λ. This is permitted only for the explicitly privileged oracle and not used to select any non-oracle model.
- **Target isolation:** non-oracle fit/predict functions accept only source observations `(x, y, operator slots)`; fine `z` is used only for offline assessment metrics, oracle baselines, and diagnostic controls after predictors are frozen. Flipping/perturbing fine `z` while holding `x,y` fixed must leave non-oracle fitted `W`, selected λ, and predictions unchanged.

---

## 6. Frozen Metrics, Oracle Risks, and Controls

### 6.1 Assessment metrics (1024 assessment samples per seed/cell)

Let `P_U = U_train` projector and `P_N = I - P_U` for the regime/mode/seed/N design; `z = M x + η` on assessment; `W` is a frozen fine predictor (32×16). For operator `A`, define observed-target NMSE against noiseless functional `A z`:

- **Fine-target conditional-mean MSE/NMSE:** `MSE_fine(W)=mean_i ||W x_i - z_i||²`; `NMSE_fine(W)=MSE_fine(W)/mean_i ||z_i||²`. This evaluates the conditional-mean predictor against realized fine targets (including irreducible `η`); it is **not** individual latent reconstruction.
- **Observed-target NMSE (design mean):** average over unique training operator slots of `mean_i ||A W x_i - A z_i||² / mean_i ||A z_i||²`; per-operator values also persisted privately.
- **Identifiable-subspace prediction error:** `MSE_ident(W)=mean_i ||P_U(W x_i - z_i)||²`; `NMSE_ident(W)=MSE_ident(W)/mean_i ||P_U z_i||²`; plus empirical excess `MSE_ident(W)-MSE_ident(M)`.
- **Nullspace prediction error:** when `dim(U_train^⊥)>0`, `MSE_null(W)=mean_i ||P_N(W x_i - z_i)||²`; `NMSE_null(W)=MSE_null(W)/mean_i ||P_N z_i||²`; `nullspace_recovery_fraction(W)=1 - MSE_null(W)/MSE_null(W=0)` (zero-predictor baseline; oracle value reported; `None`/not applicable when nullspace dimension 0). Non-identifiable components are not reported as recovered if their recovery fraction is not materially above zero; exact gate below.
- **Held-out operator NMSE:** evaluate both frozen probes `A_held_in` and `A_held_out` on all assessment samples: `NMSE_held(W,A_h)=mean_i ||A_h W x_i - A_h z_i||² / mean_i ||A_h z_i||²`. Regime 5 primary held-out metric is `A_held_in`; regime 6 primary is `A_held_out`; both probe metrics are reported for every W/regime to make contrasts explicit.
- **Excess risk vs oracle:** report both empirical fine excess over finite-sample analytical oracle `M`: `MSE_fine(W)-MSE_fine(M)`, and exact population excess `||W-M||_F²` (`Σ_x=I_16`), plus analytical population risks below.
- **Analytical population risks/oracle formulas (known):**
  - `R_fine_pop(W) = ||W-M||_F² + q σ_η² = ||W-M||_F² + 8`; `Excess_fine_pop(W)=||W-M||_F²`; `R_fine_pop(M)=8`; `NMSE_fine_pop(M)=1/3`.
  - `R_observed_pop(W,A) = ||A(W-M)||_F² + σ_η² ||A||_F²` (noiseless functional `A z`); oracle `R_observed_pop(M,A)=σ_η²||A||_F²`.
  - `R_ident_pop(W;U)=tr(P_U(W-M)(W-M)^T P_U) + σ_η² rank(P_U)`; `R_null_pop(W;N)=tr(P_N(W-M)(W-M)^T P_N) + σ_η² rank(P_N)`; normalized by target-subspace energy `tr(P_U M M^T)+σ_η² rank(P_U)` etc.
- **Validation/oracle decomposition checks:** `M_fine`, `U/I/M` decomposition not applicable here; exact analytical identities `P_U+P_N=I`, `rank(P_U)=rank(S)`, `P_U P_N=0`, `M^T M=I` verified to tolerances.

### 6.2 Additional diagnostics/controls (not gates unless stated)

1. **Individual latent reconstruction diagnostic (separate from conditional-mean prediction):** In repeated-measurement mode, form the stacked operator for the training slots and solve `ẑ_i = A_stack^{-1} y_stack` when full-rank (noiseless full design); report individual recovery MSE and noise amplification under noisy observations. In independent mode, individual latent reconstruction is underdetermined per sample and not used as a predictor. This diagnostic uses repeated coarse measurements and is explicitly **not** fed to any non-oracle training/selection or used to claim conditional-mean performance.
2. **Equal-budget redundant vs complementary:** matched total scalar budgets per §3.2; identical x/z/noise support and seeds; report exact budget equality and predictions.
3. **Noiseless vs noisy observations:** both arms run all regimes/modes/N/seeds; primary scientific gates evaluated on noisy arm; noiseless reported separately and expected to show no observation-noise floor worsening (mean noisy error ≥ mean noiseless where appropriate, reported not hidden).
4. **Correct vs deliberately mismatched operator metadata:** define mismatch control at `σ_obs=0.5` for all regimes/modes/N/seeds:
   - For `single_rank_deficient`: replace every true `A_avg` fit slot by `A_filt2` (same slot count).
   - For all other regimes: `mismatch_slots[k] = true_slots[(k+1) mod 4]`; for independent samples assigned true slot `i mod K`, fit with the corresponding shifted mismatch slot.
   - `y_train`/`y_val` are generated from true operators; training/validation fit and λ selection use mismatched operator matrices. Assessment metrics compare frozen `W_mismatch` to true fine target `z` and true held-out probes (no fine-target leakage). Report correct-vs-mismatched metrics; technical check: mean fine NMSE of mismatched `aggregate_ridge` exceeds correct on the noisy primary at N=512 and N=2048 (report otherwise as a finding, never tune metadata maps to force a preferred result).
5. **Full-rank vs rank-deficient joint design:** analytical/EVD rank and spectrum checks; report per-regime joint design singular values (of normalized stacked unique slots), condition number of nonzero design, nullspace dimension, and differences in identifiable/nullspace/held-out metrics. Expected: full rank 32; redundant/single rank 8; partial rank 24; heldout inside/out probe projections as frozen.
6. **Invariance to observationally equivalent nullspace perturbations:** for a trained `W` in any design with nonempty `null(S_train)` (single, redundant, partial/heldout regimes), construct orthonormal basis `N ∈ R^{32×d_null}` of `null(S_train)` and a deterministic perturbation `Δ = N C` where `C ∈ R^{d_null×16}` has columns from the seed's `null_perturbation` stream scaled to unit Frobenius norm. Verify:
   - all training/validation coarse predictions and residuals are invariant: `max_r ||A_r (W+Δ)x_r - A_r W x_r|| ≤ 1e-10`;
   - identifiable functional predictions `P_U(W+Δ)x = P_U W x` invariant to `≤1e-10`;
   - held-out inside probe predictions invariant (since rows in `U_train`); held-out outside probe predictions **can change** (contains null component);
   - nullspace predictions/fine-target error change materially (`||Δ x|| > 0`; report max/min effect), demonstrating observational equivalence is not fine-target recovery.
   For full-rank design `d_null=0`; report not applicable.
7. **Expected failures under non-identifiable regimes:** single/redundant designs cannot recover functionals outside block-mean `U`; partial/heldout-unidentified cannot recover `P_N`; these expected failures are checked analytically and reported rather than hidden or labeled success.

---

## 7. Frozen Technical and Scientific Progression Gates

### 7.1 Technical qualification gates (all must pass; else `IMPLEMENTATION OR PROTOCOL BLOCKED`)

- **T1 Analytical/control correctness:** all frozen operator/matrix/rank/projection identities verified to tolerance (`≤1e-10` for algebraic identities; exact ranks); analytical population oracle/risk formulas match independent replay formulas; noiseless/noisy/mismatch/nullspace controls behave as expected; no non-finite/out-of-bound values.
- **T2 Independent numerical verification:** independent replay script (no import of production training/scoring functions) checks all artifacts/operators/splits/budgets/closed-form solutions/metrics/gates to predeclared tolerances (`max_abs_diff ≤ 1e-6` for regenerated metric arrays relative to persisted/public reports; closed-form normal-equation residual and equivalence checks `≤1e-8`/`1e-10` as specified); independent replay status must be `VERIFIED`.
- **T3 No leakage or supervision-budget violations:** group-disjoint role sets verified; target-label/fine-target absence from non-oracle fitting/selection verified by code path and perturbation tests (fine `z` flip changes only oracle outputs); total scalar budgets exactly matched per comparison table; fail-closed tests for incorrect operators, target leakage, rank misclassification, unequal supervision budgets pass; observation-consistent vs aggregate equivalence checked.
- **T4 Fail-closed tests and historical regression tests:** new OOG fail-closed/unit tests pass; relevant historical regression tests run and results documented (passed/failed/skipped with reasons; no claim of coverage beyond actual tests).

### 7.2 Scientific qualification gates (evaluated primarily on noisy arm, seeds `0..4`, with all sample sizes and both sampling modes reported)

**Gate S1 — Complementary vs matched-budget redundant (at least 10% improvement in identifiable-functional NMSE in ≥4/5 seeds at two sample sizes):** Using frozen `aggregate_ridge` (and verifying identical/equivalent `obs_consistent_ridge`) at `N=512` and `N=2048`, evaluate `identifiable_functional_NMSE` on the complementary design's full identifiable subspace `U_comp = R^32` (equivalently `NMSE_fine` on fine target `z`, because `P_Ucomp = I`), comparing `complementary_full` (regime 3) against matched-budget `redundant_operators` (regime 2). Gate passes if in each of N=512 and N=2048:
  `NMSE_comp(seed) ≤ 0.90 × NMSE_redundant(seed)` in **at least 4/5 seeds**. (Per-regime own-subspace `NMSE_ident` and nullspace metrics are reported separately; this common-subspace definition prevents an unfair comparison on different identifiable subspaces. Noiseless arm and N=128 are reported as controls/sensitivity.)
**Gate S2 — Held-out identifiable operators outperform matched-budget single-operator supervision:** At noisy primary, N=512 and N=2048, compare evolved fixed `aggregate_ridge`/`obs_consistent` predictor from `heldout_inside_identifiable` (regime 5) vs matched-budget `single_rank_deficient` (regime 1) on the same held-out identifiable operator `A_held_in`: gate passes if mean `NMSE_held_in` is strictly lower for regime 5 than regime 1 at both N=512 and N=2048, and lower in at least 4/5 seeds at each of those two sample sizes.
**Gate S3 — Non-identifiable components are not incorrectly reported as recovered:** For `complementary_partial` (regime 4) and `heldout_with_unidentified` (regime 6), at noisy primary, N=512 and N=2048, `aggregate_ridge`/`obs_consistent` `nullspace_recovery_fraction` must be `≤0.05` in every seed (expected exactly ~0 due ridge normal equations; oracle recovery fraction reported for contrast). Also report held-out `A_held_out` NMSE vs oracle/noise floor; do not label nullspace recovery as positive. Gate passes if the non-recovery threshold holds at all seeds for both sample sizes in both regimes (regimes share partial design; metric verified in both).
**Gate S4 — Improvements are not explained by additional scalar measurements or privileged supervision; conventional aggregate-supervision regression equivalence reported:** Verify exact budget equality for Gate S1 and S2 comparisons (32N repeated, 8N independent), non-oracle no-fine-target constraints (T3), and that the complete scientific benefit of complementary operators is obtained by conventional `aggregate_ridge` and its mathematically equivalent `obs_consistent_ridge` (same predictor/gate outcomes; no separate new method claim). Report whether conventional aggregate-supervision regression explains the entire benefit (yes iff equivalence holds and no residual difference between methods beyond tolerance). Gate passes if budgets/controls are valid and equivalence/reporting requirements are met.

**Scientific qualification outcome:** `OOG PHENOMENON QUALIFIED — METHODOLOGICAL GAP UNRESOLVED` iff T1–T4 and S1–S4 all pass; otherwise if T1–T4 pass but any scientific gate fails, `OOG PHENOMENON NOT QUALIFIED`; if technical/protocol/resource/leakage verification blocks execution, `IMPLEMENTATION OR PROTOCOL BLOCKED`. If S1–S4 pass and conventional aggregate regression explains the entire benefit, the phenomenon is qualified but **no new methodological contribution is established**; this is reported explicitly. No post-hoc gate, threshold, operator, seed, metric, or selection changes are permitted after scoring; any change would require a new protocol/version and stop for researcher approval.

---

## 8. Verification, Persistence, and Stop Conditions

- **Freeze binding:** this protocol file is committed before OOG-0C assessment scoring; after commit, the runner records its SHA-256 and current commit SHA in a private freeze receipt under `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/oog0/`. Private artifacts preserved: configs, seeds, operator matrices, oracle outputs, selected λs, weights, primary assessment predictions, metrics, replay receipts. No raw/private predictions/checkpoints/credentials committed to Git; only public-safe code/tests/docs/aggregates.
- **Verification script:** independent replay `acmmm/oog/oog0_replay.py` must not import production training/scoring modules; it regenerates data/operators/metrics/gates independently from frozen formulas/seeds, verifies hashes/splits/budgets/solutions/leakage/gates, and writes private replay receipt. Use `$systematic-debugging` on any verification failure before fixes; preserve failed artifacts; use `$verification-before-completion` for all completion claims. Never equate execution with correctness.
- **Fail-closed tests:** unit tests cover incorrect operators, fine-target leakage guard, rank misclassification, unequal supervision budgets, objective/solver parity, nullspace invariance, and independent replay provenance; run relevant historical regression tests and record exact outcomes.
- **Stop:** OOG-0 stops after final report and researcher review. Do not initiate OOG-1, real-data acquisition, new architecture, or alter `TIL-2`; await explicit researcher approval for any amendment or next stage.

---

## Pre-Score Erratum 1 (2026-12-19, before any frozen-seed assessment scoring)

During OOG-0B implementation, a typographical normalization inconsistency was identified in the first freeze text for pooled per-operator predictors (`operator_conditioned_ridge`, `per_operator_pred_pinv`): the denominator of the slot averaging weight was written as `N` rather than the sum of slot observation counts `Σ_j n_j`. This erratum fixes the normalization to the intended weighted average `w_k = n_k / Σ_j n_j` (sum of weights 1; four equal slots → 1/4 each; independent single slot → 1). Also clarified: for the deliberately mismatched-operator metadata control, identifiable/nullspace metrics are evaluated relative to the true physical regime design; all other operators, noise levels, splits, seeds, grids, metrics, controls, gates, and decision rules are unchanged. No assessment scoring had occurred when this erratum was committed. Protocol file hash binding for OOG-0C uses this corrected file commit (see private freeze receipt and `OOG_0_IMPLEMENTATION_FIDELITY.md`).

## Pre-Score Erratum 2 (2026-12-19, before any frozen-seed assessment scoring)

During OOG-0B implementation and independent NumPy/SciPy objective verification, the first freeze text's closed-form normal equation was found to contain an invalid factorization for heterogeneous per-observation operators (`S W X + λW=C` with separate sums `S,X`). The **objective** `J_agg(W;λ)=Σ_r ||A_r W x_r - y_r||² + λ||W||_F²` is unchanged; the exact normal operator is `H=Σ_r (x_r x_r^T ⊗ A_r^T A_r)=Σ_slots (X_k ⊗ A_k^T A_k)` with `(H+λI_512)vec(W)=vec(C)`. This erratum corrects the analytical derivation/implementation route; no operators, data/noise, splits/seeds, sample sizes, grids, metrics, controls, gates, or decision rules changed. No frozen-seed assessment scoring had occurred before this correction; independent augmented least-squares verification confirmed the corrected exact normal system.
