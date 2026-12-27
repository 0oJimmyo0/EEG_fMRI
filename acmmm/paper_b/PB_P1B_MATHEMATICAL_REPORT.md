# PB-P1B Mathematical Qualification Report

**Scope:** ACM MM 2027 Paper B, PB-P1B only — *Direct-Horizon Predictive Identification under Partial Observation*. Executor-only CPU-only synthetic mathematics; no methodology redesign, no publication/novelty claim, no PB-P1C/PB-P2, no real data/GPUs/installations/checkpoints/JEPA training.

- Frozen protocol: `acmmm/paper_b/pbp1b/CMJ_PBP1B_PROTOCOL_FROZEN.json`
- Protocol SHA-256: `dc8dd664bb9066242fb10dcdbe235fb88f5858a2540894214297bfc615f47bdf`
- Mathematical results artifact: `acmmm/paper_b/pbp1b/CMJ_PBP1B_MATH_RESULTS.json`
- Independent checker: `acmmm/paper_b/pbp1b/independent_verify_pbp1b.py` (no production imports)
- Tolerances: population identities `atol=1e-9`; solver `atol=1e-8, rtol=1e-6`; gradient relative error `<=1e-5`; default checker `atol=1e-8, rtol=1e-6` unless documented iterative nonuniqueness in `CMJ_PBP1B_NUMERICAL_CONVENTION_ADDENDUM.md` (fixed before full scoring; no tolerance relaxation after scoring).

## 1. Telescoping commutator identity

Let `A_x ∈ R^{d_x×d_x}`, `A_y ∈ R^{d_y×d_y}`, `W ∈ R^{d_y×d_x}`, and define the one-step defect `C = A_y W - W A_x`. For any integer `h >= 1`:

```
A_y^h W - W A_x^h = Σ_{j=0}^{h-1} A_y^{h-1-j} (A_y W - W A_x) A_x^j .
```

**Proof.** For `h=1` both sides equal `C`. Inductively, if the identity holds for `h`,

```
A_y^{h+1} W - W A_x^{h+1}
 = A_y (A_y^h W - W A_x^h) + (A_y W - W A_x) A_x^h
 = Σ_{j=0}^{h} A_y^{h-j} C A_x^j . ∎
```

**Numerical qualification.** Random matrices and `W` across dimensions `L∈{2,3,4}` and `H={1,2,4,8}`: maximum absolute residual `2.50e-16` (threshold `<=1e-9`). Independent checker reproduces the same bound.

## 2. Exact commutator nullspace when `1 ∈ H`

Let `H` be a horizon set containing `1`, and define
`N_H = {W : A_y^h W - W A_x^h = 0 for all h ∈ H}`.

- If `W ∈ N_H`, then for `h=1`, `A_y W - W A_x = 0`; by the telescoping identity all higher horizon defects vanish, so `W ∈ N_{ {1} }`.
- Conversely, if `W ∈ N_{ {1} }`, telescoping gives `A_y^h W - W A_x^h = 0` for every `h>=1`, hence `W ∈ N_H`.

Therefore `N_H = N_{ {1} }` **exactly**, with equal nullity and equal nullspace projectors; one-step commutator constraints imply all powered-horizon constraints.

**Numerical qualification (solver-style SVD threshold `max(shape) * eps64 * s_max`).**

| Case | `L` | rank(H={1}) | rank(H={1,2,4,8}) | nullity(H={1}) | nullity(H) | min singular H={1} | min singular H | projector distance |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| generic random | 4 | 16 | 16 | 0 | 0 | 1.72e-2 | 2.22e-2 | 0.0 |
| identity pair | 4 | 0 | 0 | 16 | 16 | 0.0 | 0.0 | 0.0 |
| repeated eigenvalues `diag(1,1,2)` | 3 | 4 | 4 | 5 | 5 | 9.65e-2 | 9.65e-2 | 0.0 |
| generic random | 3 | 9 | 9 | 0 | 0 | 2.31e-2 | 3.11e-2 | 0.0 |
| generic random | 3 | 9 | 9 | 0 | 0 | 1.61e-1 | 1.87e-1 | 0.0 |
| generic random | 3 | 9 | 9 | 0 | 0 | 1.32e-1 | 2.27e-1 | 0.0 |

Exact equality is confirmed; the row-wise minimum singular values differ between the stacked systems because scaling/stacking changes the matrix, while ranks/nullities/projectors coincide (projector max distance `0.0`).

## 3. Direct horizon `A_h` vs powered `A_1^h` under partial observation

For a latent stationary process with transition `B_h` at lag `h` and observation `z_t = C_o s_t` (noiseless linear observation), the direct-horizon regression operator is

`A_h = Cov(z_{t+h}, z_t) Cov(z_t)^{-1} = C_o B_h C_o^T (C_o C_o^T)^{-1} = C_o B^h C_o^T (C_o C_o^T)^{-1}`,

whereas the powered one-step operator is
`A_1^h = [C_o B C_o^T (C_o C_o^T)^{-1}]^h`.
In general `C_o` does not commute with powers/projections, so `A_h != A_1^h` when observation is partial (rank-deficient `C_o` or non-orthogonal observation). With observation noise `η` of variance `σ²`, additional attenuation/projection effects arise (`A_h` is attenuated by `1/(1+σ²)` in the isotropic-orthogonal case and standardization introduces scale conjugation).

**Explicit numerical example (noiseless, rank-2 observation of 3 latent states):**

- `A = [[0.9,0.2,0.0],[-0.2,0.85,0.1],[0.0,-0.1,0.7]]`
- `C_o = [[1.0,0.3,0.2],[0.1,0.9,-0.4]]`
- `max |A_2^direct - (A_1^direct)^2| = 0.0251738503` (`>1e-3`, nonzero).

This is the structural reason direct-horizon identification is distinct from powering a one-step operator under partial observation.

## 4. AR-mixture direct-horizon identity

For each independent latent component `i`, let `u_i,t` and `v_i,t` be independent unit-stationary Gaussian AR(1) processes with coefficients `a_i=r+δ_i` and `b_i=r-δ_i`, and observe `s_i,t=(u_i,t+v_i,t)/√2`.

For `u`: `Cov(u_t,u_{t-1})=a_i` and stationary variance `1`, so
`Cov(u_{t+h},u_t)=a_i^h`; likewise `v` has lag covariance `b_i^h`; `u,v` independent and across `i` independent. Therefore

`Cov(s_{t+h}, s_t)_i = (1/2)(a_i^h + b_i^h) = ((r+δ_i)^h + (r-δ_i)^h)/2 =: λ_h(δ_i)`,

and with `r=0.5`, `δ_i = linspace(0.02, 0.45, 16)`:

```
A_h = diag(λ_h(δ_i)),   A_1 = r I = 0.5 I,
A_2 = diag(r^2 + δ_i^2)   (since (r+δ)^2+(r-δ)^2 = 2(r^2+δ^2)).
```

Numerical verification: `A_1` equals `r I` to `0.0`; `A_2` equals `r²+δ_i²` to `1.11e-16`; the horizon formula identity max error is `0.0` (threshold `<=1e-9`).

For observed data `x=O_x s+η_x`, `y=O_y s+η_y` with orthogonal `O_m` and i.i.d. observation noise variance `σ²`, the per-feature unpaired-only standardization scale is (in population, for square orthogonal observation) `s_m = sqrt(1+σ²)`, and the frozen population direct operator is

```
A_h^{pop,m} = (1/(1+σ²)) D_m O_m B_h^m O_m^T D_m^{-1},  D_m = diag(1/s_m),
```

using frozen sample-derived per-feature unpaired scales in finite-sample diagnostics and excluding the estimation ridge. This formula is used consistently for all methods and is independently recomputed by the checker.

## 5. Population recovery from direct `A_2` plus one generic anchor

In the noiseless square-orthogonal case (`B_h=diag(λ_h(δ_i))`, `η=0`), observed direct operators are

`A_2^x = O_x diag(λ_2) O_x^T`, `A_2^y = O_y diag(λ_2) O_y^T`, `λ_2,i = r²+δ_i²`.

If the `δ_i²` are distinct, the eigenvalues `λ_2,i` are distinct and the eigenspaces are one-dimensional. Spectral alignment pairs eigenvectors by sorted eigenvalue; for a generic paired anchor `(x_a,y_a)=(O_x s, O_y s)` with all projections `(U_x^T x_a)_i != 0`, the sign of each eigenvector pair is determined by `sign((U_x^T x_a)_i (U_y^T y_a)_i)`, yielding `W = O_y O_x^T` exactly up to signs/orientation. Equivalently, the single horizon-2 commutator constraints `A_2^y W - W A_2^x = 0` reduce `W` to a diagonal matrix in the paired eigenbases (dimension `L`, since generic spectrum), and one generic anchor determines the `L` diagonal entries. The linear system has `L²` unknowns and rank `L²` for a generic anchor.

**Numerical qualification (`L=16`, encoded run).**

- Spectral alignment error vs true `W`: `2.04e-14` (`<=1e-9`, population identity).
- Direct-`A_2` commutator solve error vs true `W`: `1.47e-9`, within solver tolerance `atol=1e-8, rtol=1e-6` (the independent checker's L=16 `lstsq` replay gives `9.73e-14`).
- Unregularized normal matrix `K_0`: rank `256` (full `L²`), nullity `0`, smallest singular value `1.0757e-7`, condition number `1.7171e8`, SVD threshold `1.04996e-12`, not singular.
- Minimum eigenvalue gap of `λ_2`: `1.9684e-3`; minimum anchor projection magnitude `0.04898` (generic nonzero).

**Counterexamples (exact algebra / independent checker).**

1. **Repeated modes.** `L=4`, all `δ_i=0.25` (or `A_2=λI`): commutator constraint permits any `W` (`rank K_0=4`, `nullity=12`), so one anchor cannot select the orthogonal rotation/scale ambiguity; a nullspace witness satisfies the anchor equation to `9.37e-17`. In the AR identity check with repeated modes, spectrum matching degenerates.
2. **Rank-deficient direct `A_2`.** `L=4`, `λ_2=diag(0.31,0.45,0,0)`: `K_0` has rank `14`, nullity `2`, smallest singular `1.69e-17`, SVD threshold `1.08e-14`; null modes cannot be identified from one anchor.
3. **Private modes.** `L=4` with 2 shared + 2 private coordinates, distinct eigenvalues `diag(0.31,0.45,0.27,0.52)`, independent private states in anchors/evaluation: exact commutant has dimension `4` (diagonal matrices); solving the exact commutant-constrained anchor LS leaves minimum anchor MSE `0.963129` (`>1e-3`) with constrained operator residual `0.0`; no exact commuting orthogonal alignment can fit independent private coordinates even with several anchors. In the independent checker replay the same phenomenon gives constrained anchor MSE `0.834856` (different seeded private sample) and constrained operator residual `0.0`.

## 6. Solver and gradient checks

The alignment objective for `W` (column-major vectorization) is

```
J(W) = (1/m) ||W X - Y||_F^2
       + (λ/|H|) Σ_{h∈H} ||A_y^h W - W A_x^h||_F^2
       + γ ||W||_F^2 .
```

Gradients were checked against central finite differences (`ε=1e-6`) on three cases with `L=16`, `H={1,2,4,8}`, `λ∈{0,1,3}`, `γ∈{1e-3,0,0.1}`; the solver was compared to an independent dense least-squares design built only with `np.kron` and `np.linalg.lstsq`:

| Case | λ | γ | solver vs independent max abs | gradient relative error | gradient inf norm at solution |
|---|---:|---:|---:|---:|---:|
| 0 | 0 | 1e-3 | 3.16e-13 | 3.02e-9 | 1.20e-15 |
| 1 | 1 | 0 | 4.37e-13 | 4.09e-9 | 2.21e-15 |
| 2 | 3 | 0.1 | 5.08e-15 | 3.30e-9 | 2.59e-15 |

All solver differences satisfy `atol=1e-8, rtol=1e-6`; gradient relative errors are far below `1e-5`. Independent checker repeats solver/gradient checks and passes (`max_gradient_relative_error=2.15e-9`, `max_solution_gradient_inf=6.02e-15`).

## 7. DSA-style analytic gradient numerical qualification

The Cayley parameterization `Q = B_det (I+K)(I-K)^{-1}`, `K=P-P^T`, with `B_det = I` or `diag(-1,1,...,1)` gives `det Q=+1` or `-1` respectively, because `(I+K)^{-1}(I-K)` is orthogonal and has determinant `+1` (Cayley transform of a skew-symmetric matrix is in `SO(L)`). The anchor+commutator DSA-style objective gradient with respect to `P` was checked by central finite differences at a random `P`; max absolute difference was `5.55e-10` and relative error `1.34e-10` (`<=1e-5`). Independent verifier replay of the DSA-style controls confirms the same selected objectives/orthogonality to numerical precision (`<1e-12` objective difference in representative replay).

## 8. Relationship summary (no invented equivalence)

- **Koopman eigenfunctions:** AR-mixture direct operators have diagonal eigenvalues `λ_h(δ_i)`; distinct `δ_i²` make `A_2` eigenspaces one-dimensional, linking spectral alignment to mode matching; repeated eigenvalues remove that identifiability.
- **SOBI:** second-order joint diagonalization of lag covariances is the basis of method L; our L is a frozen SOBI-style adaptation with whitening, symmetric lag matrices, deterministic Jacobi, minimum-cost signature assignment and one-anchor signs — not full official SOBI.
- **Delay embeddings:** lag-2 delay-block predictors are related to delay-coordinate/data-fusion representations; top-left blocks of powers give direct-horizon blocks under exact linear dynamics, finite-sample ridge adaptation only.
- **DSA/functional-map commutativity:** telescoping commutator proof shows one-step constraints imply all powers exactly; direct-horizon operators under partial observation violate powered identities in general; DSA-style anchor+commutator objectives test this empirically with determinant±1 coverage.
- **Sources/pins and counterexamples:** see `acmmm/paper_b/pbp1b/CMJ_PBP1B_SOURCE_COMPARISON.md` and independent receipt `acmmm/paper_b/pbp1b/CMJ_PBP1B_INDEPENDENT_VERIFICATION_RECEIPT.json`.
