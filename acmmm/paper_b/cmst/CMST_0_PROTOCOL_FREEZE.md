# CMST-0 Protocol Freeze — Counterfactual Representation Ranking under Partial Supervision

**Date:** 2026-12-19
**Branch / Worktree:** `codex/acmmm-robust-fusion` / `.work/acmmm-robust-fusion`
**Starting HEAD:** `3d5fc51ca66af2a0c1390373bf7bc182fee2d796` (verified synchronized with origin; OOG-0 preserved)
**Stage:** CMST-0A mathematical contract, CMST-0B analytical verification specification, and CMST-0C frozen synthetic screen specification. **This protocol is committed before executing the 30-seed screen.**
**Scope:** bounded synthetic mathematical-fidelity and practical-informativeness qualification only. No literature review, no research-direction expansion, no new neural architecture, no real-data scoring/CMST-1; OOG-1 and `TIL-2` remain blocked.
**Hard caps:** CPU only; ≤2 CPU-core-hours; ≤500 MB additional private storage; 0 GPU-hours; zero new dataset/checkpoint downloads; work only in this worktree and designated private directory `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmst0/`.

---

## 0. Source/Provenance Note (Inspection Only; Not Literal Reproduction)

Two official reference repositories were inspected narrowly for terminology/implementation provenance where relevant; neither method is forced into the quadratic regression contract:

- `https://github.com/felipemaiapolo/wsbounds` at commit `0f540b7fbd4fc6276df12dde9279d2fe64d2b094` (README and `wsbounds/bound_expectation.py` inspected; partial-identification performance bounds via Fréchet/weak-supervision optimization; different quantity and classifier-metric setting). Shallow read-only private copy ~`9.7 MB` on disk under `refs/wsbounds`.
- `https://github.com/thuml/LogME` at commit `56551ca94a3295bcc37e6a01b1291911af985f07` (README and `LogME.py` head inspected; Bayesian evidence/transferability ranking for linear/classification models; not the fixed-split quadratic risk-contrast counterfactual contract). Shallow read-only private copy ~`1.3 MB` under `refs/LogME`.

All CMST-0 mathematics and implementations below are independently derived analytical linear algebra/trust-region code (NumPy/SciPy float64); no official classifier/evidence method is modified or forced into the contract, and no official reproduction or novelty claim is made.

---

## 1. CMST-0A — Frozen Mathematical Contract

### 1.1 Frozen representations, splits, train-only preprocessing, and linear readout H_j

- Finite cohort with fixed train/test observation split. Training observations `n_train`, test observations `n_test`; targets may be scalar (`T=1`) or vector-valued (`T≥1`) with shape `Y ∈ R^{n×T}`; observations in temporal/row order, targets within each observation ordered consistently.
- For each representation `j∈{1,2}`, features on all observations `X_j ∈ R^{n×d_j}`. Feature dimension may differ across representations (`d1,d2` arbitrary); the 30-seed screen uses equal dimensions `d1=d2=12` in non-nested view spaces.
- **Train-only preprocessing:** compute per-feature mean `μ_j` and population std `σ_j` on training features only; replace any `σ_j < 1e-12` by `1.0`; transform train and test features by `(X_j - μ_j)/σ_j`. No test feature statistics, no target statistics, and no label-dependent preprocessing/normalization are used anywhere.
- **Fixed affine ridge readout (unpenalized intercept):** for target column `y` (length `n`), solve
  `min_{w,b} Σ_{i∈train} (y_i - w^T φ_j(x_i) - b)^2 + λ ||w||_2^2`,
  with frozen positive `λ` (`λ=1.0` in the screen). Let `A` be centered training feature matrix and `B` centered test feature matrix; the optimal intercept is `b = mean(y_train) - w^T mean(φ_train)`, and predictions are linear in the training labels:
  `ŷ_test = H_j y_train`,
  `H_j = (1/n_train) 1_test 1_train^T + B (A^T A + λ I_{d_j})^{-1} A^T (I_{n_train} - (1/n_train) 1_train 1_train^T)`.
  `H_j ∈ R^{n_test×n_train}` is fixed by features/λ and **does not depend on target values**. For vector-valued targets each of the `T` target columns is predicted by the same `H_j`.
- **Target stacking, transformation, and loss normalization:** vectorize targets observation-major/target-fastest:
  `y = [vec_row(Y_train); vec_row(Y_test)] ∈ R^{(n_train+n_test)T}` (each observation contributes its `T` target entries contiguously). Define
  `L_{j,obs} = [-H_j, I_{n_test}] ∈ R^{n_test×(n_train+n_test)}`,
  `L_j = I_T ⊗ L_{j,obs} ∈ R^{n_test T×(n_train+n_test)T}`.
  Then `L_j y` stacks the test prediction residual `(Y_test - H_j Y_train)` flattened row-major. Define per-representation risk and counterfactual contrast:
  `R_j(y) = y^T L_j^T L_j y / (n_test T) = (1/(n_test T)) ||Y_test - H_j Y_train||_F^2`,
  `Δ(y) = R_1(y) - R_2(y) = y^T (L_1^T L_1 - L_2^T L_2) y / (n_test T)`.
  For scalar `T=1`, `Δ(y)=y^T(L_1^T L_1-L_2^T L_2)y/n_test` exactly as stated; vector targets add explicit observation-major transformation and consistent `n_test*T` loss normalization. **Positive Δ favors representation 2** (lower test risk for 2); negative favors representation 1. No target normalization or hidden-label-dependent tuning is permitted.
- **Test–test cancellation identity:** with `D = H_2 - H_1` and `S = H_1 + H_2`, for each target column `t`,
  `(n_test Δ(y))_t = (D y_train,t)^T (2 y_test,t - S y_train,t)`.
  Summing over `t`, `n_test T Δ(y) = Σ_t (D y_train,t)^T (2 y_test,t - S y_train,t)`. Equivalently the test–test block of `L_gap = L_1^T L_1 - L_2^T L_2` is zero and the symmetric gap operator per target is
  `L_gap,obs = [[ -½(D^T S + S^T D), D^T ], [ D, 0 ]]`.
  This identity is the basis of the exact low-rank/test-test-cancellation coefficient computation; it is mathematically the same quadratic form as the dense `L_j` construction.

### 1.2 Exact partial measurements and identifiability parameterization

- Exact partial measurements on the full stacked label vector: `A z = c`, with `A ∈ R^{m×(n_train+n_test)T}`, `c ∈ R^m`. `A` may have heterogeneous row scales/operators and may be rank-deficient/singular; rows are arbitrary exact linear functionals of label entries.
- Compute SVD of `A` with fixed float64 tolerance `rcond=1e-10` (relative to largest singular value), rank `r=rank(A)`, pseudo-inverse `A^+`; define minimum-norm completion `a = A^+ c` and orthonormal nullspace basis `N ∈ R^{d×(n_labels-d)}` (`d=n_labels-r`, columns orthonormal, `A N=0`, `N^T a=0`). Every exact completion is `z = a + N w`, `w ∈ R^d`.
- **Inconsistent-measurement rejection (fail-closed):** compute `resid = ||A a - c||_2`; require `resid ≤ 1e-9 * max(1, ||c||_2)` and `||A N||_∞ ≤ 1e-9`; otherwise raise `InconsistentMeasurementsError` (or equivalence) and never project/accept silently. If `A` is empty/all-zero with `c=0`, `a=0`, `N=I`; if `c≠0`, reject. Fully observed point identification corresponds to `rank(A)=n_labels` (`d=0`, empty `N`), handled without special-case silent fallback.

### 1.3 Quadratic risk contrast coefficients

With `denom = n_test T`:
`Δ(a + N w) = c0 + 2 b^T w + w^T M w`,
where
`c0 = a^T L_gap a / denom`, `b = N^T L_gap a / denom`, `M = N^T L_gap N / denom`, and `L_gap = L_1^T L_1 - L_2^T L_2` (symmetrized numerically). `M` is symmetric (indefinite allowed); `b,c0` float64.

### 1.4 Exact energy-ball extrema, trust-region reference, and witnesses

- For uncertainty radius `r ≥ 0`, exact energy-ball extrema are
  `L_ball = c0 + min_{||w||_2 ≤ r} (2 b^T w + w^T M w)`,
  `U_ball = c0 + max_{||w||_2 ≤ r} (2 b^T w + w^T M w)`.
  For `r=0`, `L_ball=U_ball=c0`, witness `w=0`. For max, apply the minimization solver to `(-M,-b)` and negate the minimized value.
- **Exact trust-region solver:** diagonalize symmetric `A = Q diag(ν) Q^T`, rotate `h=Q^T g`; solve `min_{||x||≤r} 2 h^T x + x^T diag(ν) x`. Handle: (i) unconstrained positive-definite interior solution when feasible; (ii) boundary secular solution `ν_i+μ>0`, `x_i=-h_i/(ν_i+μ)`, norm equation `Σ h_i²/(ν_i+μ)²=r²`, `μ≥max(0,-ν_min)` with bracketed bisection/Newton; (iii) hard case when `ν_min<0`, `h` has no component on the minimal eigenspace, and the boundary solution at `μ=-ν_min` leaves slack filled in that eigenspace; (iv) zero curvature/linear/duplicate-extreme-eigenvalue cases; (v) zero-dimensional/`r=0` cases. Return witness `w`, objective value, and optimality certificate: primal feasibility `||w||_2 ≤ r + COUN_TOL`; stationarity `||(M_shift+μ I)w + b||_∞ ≤ KKT_TOL`; dual feasibility `min_eig(M_shift+μ I) ≥ -KKT_TOL`; complementarity `|μ(r-||w||_2)| ≤ KKT_TOL` (or normalized equivalent); independent small-dim/mesh/brute-force verification tolerances frozen in §2.
- **Conventional dense joint trust-region reference:** explicitly form `L_{1,ext}, L_{2,ext}` (or equivalent dense `L_gap`), compute `c0,b,M` by dense matrix products, and solve exact trust-region extrema above. This is the conventional exact dense reference.
- **Exact low-rank/test-test-cancellation joint formulation:** compute `c0,b,M` from `D=H_2-H_1`, `S=H_1+H_2` using the test-test cancellation identity and the split blocks `(a_train,a_test)`, `(N_train,N_test)` without forming the full `((n_train+n_test)T)^2` gap matrix; solve the same exact trust-region subproblem. It is mathematically equivalent to the dense formulation; **no claim is made that low-rank achieves better identification accuracy than exact dense**; parity and runtime/memory are reported only.

### 1.5 Exact uncertainty radius from observed block means and [0,1] support

For block-average supervision with block size `b` (number of contiguous target entries per observed block) and exact observed mean `m = c_block ∈ [0,1]` from the observed measurement vector (never from hidden labels):
- Minimum-norm completion `a` assigns every coordinate in the observed block the constant value `m`; the nullspace of that block is the zero-sum subspace within the block.
- For any bounded support vector in `[0,1]^b` with sum `b m`, the maximum squared deviation from the constant `m1` is achieved at an extreme point of the box intersection:
  `ρ_block² = max_{z∈[0,1]^b, Σ z_i = bm} ||z - m 1||² = k + f² - b m²`,
  where `s = b m`, `k = floor(s)` clipped to `[0,b]`, and `f = s - k` (for binary-derived integer `s=bm`, this simplifies to `b m(1-m)`).
- For a collection of disjoint observed blocks (including exact-entry block size1 constraints, where `m∈{0,1}` gives `ρ_block²=0`), global radius is
  `r = sqrt(Σ_blocks ρ_block²)`.
  Because observed block constraints are disjoint and `a` is blockwise constant, `||w||_2 = ||z-a||_2`; every bounded `[0,1]`/binary completion consistent with `Az=c` lies in the energy ball `||w||_2 ≤ r`. Thus exact energy-ball extrema are deterministic outer bounds for all bounded/binary feasible completions. (For binary observed means, every binary completion attains each block's maximum deviation norm; the support set lies on the sphere `||w||=r` but energy-ball includes additional non-support points.)
- All radii are computed **exclusively** from observed block means `c`, measured block sizes/indices, and known `[0,1]` support; hidden labels are never used.

### 1.6 Explicit categories and interpretational boundaries

1. **Exact energy-ball extrema:** global min/max of the quadratic contrast over `||w||_2 ≤ r`, exact up to float64/trust-region tolerances with witnesses/KKT certificates (dense and low-rank same interval).
2. **Outer bounds for bounded or binary targets:** (a) conservative direct contrast bound `[c0 - (2||b||_2 r + ||M||_2 r²), c0 + (...)]` where `||M||_2=max_i|eig_i(M)|`; (b) separately sharp individual energy-ball risk bounds: for each `j`, solve exact min/max of `R_j(a+Nw)=cj0+2bj^T w+w^TMj w` over `||w||≤r`, then form `[min_R1 - max_R2, max_R1 - min_R2]`. These are deterministic outer bounds valid for all bounded/binary completions satisfying observed measurements. Exact energy-ball extrema are also outer bounds for the support set when `r` is the support-derived radius.
3. **Actual sharp support-constrained extrema:** exact min/max of `Δ` over feasible **binary** completions consistent with `Az=c` (enumerated exhaustively only on small cases); not generally equal to energy-ball extrema. We do not claim sharp support-constrained extrema on large screen instances unless exhaustively enumerated.
4. **Deterministic finite-cohort certificates vs population inference:** an interval excluding zero exhaustively/deterministically certifies the sign of the finite-cohort counterfactual contrast `Δ` for every feasible completion consistent with observed measurements, conditionally on frozen representations/split/observed measurements. This is **not** a confidence interval, does not account for sampling uncertainty across cohorts, and does not support population-level ranking claims.
5. **Minimum-norm completion ranking:** point ranking by `sign(Δ(a))=sign(c0)`; it is not a valid deterministic certificate by itself and is reported separately as a point-ranking baseline (ranking accuracy/errors vs hidden full-label completion).

---

## 2. CMST-0B — Frozen Analytical/Implementation Verification Fixtures and Tolerances

All arithmetic float64; independent implementations (production dense/low-rank vs independent test/replay formulas); explicit tolerances frozen here:
`ALG_TOL=1e-10` for algebraic identities/operator constraints; `PARITY_TOL=1e-7` for dense-vs-lowrank coefficient/extrema/witness-objective parity; `CONSTRAINT_TOL=1e-9` for primal feasibility/residuals; `KKT_TOL=1e-7`; `ENUM_TOL=1e-9` for interval containment; `CERT_EPS=1e-9` numerical certificate margin; `SIGN_EPS=1e-12` for point/true-sign reporting where needed. Any failed fixture is preserved and root-caused via `$systematic-debugging` before repair; no security/leakage failure may be weakened.

Required fixture suite (must all pass before screen scoring):

1. **Fully observed point-identification control:** full-rank `A` (identity/invertible/heterogeneous invertible) with exact `c` gives `d=0`, `a` unique completion, `L=U=Δ(a)`, witness empty, dense/lowrank/separate/direct all agree; hidden full-label Δ matches exactly; support radius 0.
2. **Identical-predictor zero-contrast control:** `H_1=H_2` gives `L_gap=0`, `c0=b=0,M=0`, exact interval `[0,0]`, witnesses zero, dense/lowrank/separate/direct all zero; no certificate sign; support completion intervals contain zero.
3. **Non-nested positive ranking fixture (exact target interval):** nullspace coordinates `w∈R²`, radius `r=0.5`; symmetric quadratic matrix `M = diag(0.6, -0.6)` (eigenvalues `±0.6`, unit positive eigenvector `e_1` with positive-eigenvector identifiable projection coefficient `0.6`), `b = 0.6 e_1`, `c0=0.6`. Objective `0.6 + 2(0.6 e_1)^T w + w^T M w` over `||w||≤0.5` has exact extrema **`[0.15, 1.35]`** with witnesses `w_min=(-0.5,0)`, `w_max=(0.5,0)`. Test both `min/max`, dense/low-rank parity (built from an explicit `A,H1,H2` fixture as well as direct coefficient fixture), KKT/witness values, and positive ranking certificate at `CERT_EPS`.
4. **Genuine ranking-reversal and ambiguous-ranking fixtures:** (a) reversal fixture `c0=0.05`, `M=diag(0.6,-0.6)`, `b=0`, `r=0.5` → exact interval `[-0.10, 0.20]`, min-norm completion says positive (`+0.05`) while witness completion says negative (`-0.10`), both signs genuinely feasible; also end-to-end small `A,H1,H2` binary-completion fixture with opposite-sign completions. (b) ambiguous fixture `c0=0`, `M=diag(0.4,-0.4)`, `b=0`, `r=0.5` → exact interval `[-0.10, 0.10]` containing zero; no certificate; min-norm tie/ambiguous.
5. **Singular operators, heterogeneous operators, and inconsistent-measurement rejection:** rank-deficient/duplicate/zero rows accepted with valid SVD minimum-norm `a`, orthonormal `N`, `A a=c`, `A N≈0`; heterogeneous row scalings/operators accepted and dense/low-rank parity holds; dependent rows with conflicting `c` raise `InconsistentMeasurementsError`; tolerance edge just inside/outside consistency threshold behaves fail-closed; no silent least-squares projection of inconsistent data.
6. **Dense vs low-rank extrema and witness parity:** for deterministic random `H1,H2,A,c` fixtures (including singular/heterogeneous and vector-valued `T>1` targets) compare dense and low-rank `c0,b,M`, `L_ball,U_ball`, witness objective values, primal/KKT certificates to frozen tolerances; also verify test–test cancellation identity on random labels and witness objectives; no superiority claim.
7. **Trust-region hard-case and boundary handling:** fixtures covering SPD interior solution inside ball, boundary SPD solution, negative-curvature boundary, **hard case** (`ν_min<0`, `b` orthogonal to minimal eigenspace, boundary solution fills minimal eigenspace with required norm), linear/zero-quadratic case, duplicate extreme eigenvalues, `r=0`, high-dim nullspace; each returns exact min/max (verified by independent small-dim brute-force/grid/analytic reference), primal feasibility `≤r+tol`, stationarity/dual-feasibility/complementarity certificates, and witness objective within tolerance.
8. **Exhaustive enumeration of small binary-label completions:** small fixtures with block-average exact measurements (including `T>1`) enumerate all feasible binary completions consistent with `Az=c`; compute true support min/max exactly; verify dense/low-rank intervals contain support extrema and every feasible completion, witnesses match values; compare direct/separate energy-ball widths and support-relaxation gaps; verify margins/ties handled.
9. **Observed-label-derived bounds never exclude feasible binary completions:** across all exhaustive fixtures and isolated hidden-reference checks, verify each outer interval (`direct`, `separate`, dense/low-rank joint energy-ball, point support if applicable) contains **every** feasible binary completion and the true hidden completion; no certificate sign is contradicted by any feasible completion; zero exclusions.
10. **Hidden-label isolation tests:** certificate/solver APIs accept only features/H matrices, `A,c`, support/block metadata and radius; never hidden full targets. Tests inspect signatures/AST and mutate hidden labels while holding observed `A,c` fixed (e.g., swap labels within observed blocks), verifying all intervals/certificates unchanged; hidden full labels are kept only in isolated generator/reference-verification paths and never passed to certificate calculations or committed.

---

## 3. CMST-0C — Frozen Practical-Informativeness Screen

### 3.1 Frozen cohort/generative parameters (all fixed before screen execution)

- **Fresh seeds:** 30 seeds `CMST_SEEDS = (30000, 30001, ..., 30029)`. Base RNG seed **`CMST_BASE_SEED = 20261221`**; parameter seed **`CMST_PARAM_SEED = 20261222`**.
- **Dimensions:** latent factor dimension `r=6`; target temporal length **`T=8`**; both representation views **`d_1=d_2=d=12`** equally sized non-nested feature spaces.
- **Fixed loading matrices** generated once from `rng_param = np.random.default_rng(CMST_PARAM_SEED)` in exact order:
  1. `raw_L1 = rng_param.standard_normal((12,6))`; QR: `L1 = Q1[:, :6]` from `np.linalg.qr(raw_L1)`.
  2. `raw_L2 = rng_param.standard_normal((12,6))`; QR: `L2 = Q2[:, :6]`.
  3. `raw_B = rng_param.standard_normal((8,6))`; task loading `B = raw_B / ||raw_B_row||_2` (each row unit norm).
  4. `bias = 0.2 * rng_param.standard_normal(8)`.
  Frozen hashes (SHA-256 of contiguous float64 arrays): `L1` `1de214ff97a6c3f3e173a94699bae051845e3ecccb45428a7ec75fdd52f8c67e`; `L2` `3253889666dfd3d2e9e42889373e008fa08688c45d0272e2fe751cdb955a34df`; `B` `82edff2c3eaaa3644087d0fa712b14f1db67f11b06a2005093b42df7f0d5ee47`; `bias` `9fdda94498e9b49c6bbeec11acce5d56a497f6303b172cc676122c87f054af7a`. The concatenated `[L1,L2]` has rank `12` (column subspaces disjoint/non-nested; generic principal cosines <1; equal view dimension 12).
- **Grouped cohort:** 24 groups × 4 observations/group = 96 observations. Groups `0..15` = training (16 groups, 64 observations); groups `16..23` = test (8 groups, 32 observations). Group IDs and train/test sets are fixed and disjoint; observation `i` belongs to group `i // 4`.
- **Per-seed latent/view arrays** (for seed `s`, stream code `c` uses `np.random.default_rng([CMST_BASE_SEED, s, c])`):
  - stream 10: group effects `U_g ∈ R^{24×6}` iid `N(0,1)`;
  - stream 11: observation errors `E_obs ∈ R^{96×6}` iid `N(0,1)`;
  - stream 12: target uniforms `U_y ∈ (0,1)^{96×8}` iid Uniform;
  - stream 13: view1 standard-normal noise `E_v1 ∈ R^{96×12}`;
  - stream 14: view2 standard-normal noise `E_v2 ∈ R^{96×12}`.
  Shared latent features: `G_i = 0.7 * U_g[group(i)] + 0.7 * E_obs[i]` (`G ∈ R^{96×6}`).
- **Scenarios (three frozen scenarios per seed):**
  1. `informative_view1_better`: view noise `(σ1,σ2)=(0.30,1.50)`; target probabilities `p_{i,t} = sigmoid(1.5 * (G B^T)_{i,t} + bias_t)`; binary labels `Y_{i,t} = 1[U_y_{i,t} < p_{i,t}]` (float64 0/1).
  2. `reversed_view2_better`: view noise `(σ1,σ2)=(1.50,0.30)`; same probabilities/labels as scenario 1 (same latent/target draw).
  3. `no_signal`: view noise `(σ1,σ2)=(0.90,0.90)`; labels `Y_{i,t} = 1[U_y_{i,t} < 0.5]` independent of latent factors (no task signal); otherwise same cohort/feature pipeline.
  For each scenario: view features `X_1 = G L_1^T + σ1 E_v1`, `X_2 = G L_2^T + σ2 E_v2` (96×12 each). Train-only standardization per feature; fixed ridge **`λ=1.0`**; compute `H_1,H_2 ∈ R^{32×64}` in float64 from the frozen formula. (No hidden labels enter preprocessing or `H_j`.)
- **Screen supervision cells:** block sizes **`b ∈ {1,2,4,8}`** (partition each length-8 target vector into contiguous blocks of `b`; block mean exact). Two supervision conditions:
  - `full_train_partial_test`: all 64×8 training target entries observed exactly (identity/A rows for each training coordinate) + block-average measurements for every test observation/block (32×8/b rows).
  - `partial_train_partial_test`: block-average measurements for every training and every test observation/block (96×8/b rows).
  Exact measurement matrices `A` and observed vectors `c = A z_hidden` are constructed per condition/block size. Radii are derived exclusively from observed block means/support formula §1.5 (training exact entries contribute zero radius).
- **Full-label isolation:** hidden full binary tensors `Y_hidden` exist only inside the isolated generator/reference-verification path to compute `c=A z_hidden`, exact hidden counterfactual `Δ_hidden`, and correctness checks; **they are never passed to certificate/solver functions, never influence radii/certificates/H_j, and are not persisted as full tensors in public or private result artifacts**. Certificates see only features/`H_j`, `A,c`, support/block metadata.

### 3.2 Frozen methods compared

For each cell `(seed, scenario, condition, block size)` compute:
1. **`minimum_norm_completion_ranking`:** point ranking by `sign(c0)=sign(Δ(a))` (width 0; not a valid deterministic certificate; report point-ranking accuracy/errors separately).
2. **`conservative_direct_contrast_bound`:** interval `[c0 ± (2||b||_2 r + ||M||_2 r²)]` from joint contrast coefficients; valid outer bound.
3. **`separate_individual_energy_ball_bounds`:** exact min/max of each representation's test risk `R_j` over the same energy ball `||w||≤r` (trust-region per `j`), combined as `[min R_1 - max R_2, max R_1 - min R_2]`; valid outer bound.
4. **`dense_joint_trust_region`:** conventional exact dense formation of `L_gap` / `L_{j,ext}` and exact joint trust-region extrema over `||w||≤r`; deterministic outer bound.
5. **`lowrank_joint_trust_region`:** exact test-test-cancellation low-rank formation of the same quadratic coefficients and exact joint trust-region extrema; mathematically equivalent to dense; no superiority in identification claim.
6. **`exhaustive_support_constrained_reference`:** exact min/max over all binary completions satisfying observed block means, evaluated on dedicated small cases (§3.3); never claimed as a scalable method.

### 3.3 Frozen dedicated small exhaustive cases

Eight dedicated small cases `SMALL_SEEDS=(31000,...,31007)`, target length `T=8`, `n_train_obs=2`, `n_test_obs=1` (3 observations, scalar prediction matrices `H_1,H_2∈R^{1×2}` constructed as valid row-stochastic affine smoothers):
- For each small seed `s`: `rng_h=default_rng([CMST_BASE_SEED,s,98])`; draw `δ1=Uniform(-0.4,0.4)`, `δ2=Uniform(-0.4,0.4)`; if `|δ1-δ2|<0.15`, set `δ2=clip(δ2 + 0.3*(-1 if δ2>δ1 else 1), -0.45, 0.45)`; set `H1=[[0.5+δ1, 0.5-δ1]]`, `H2=[[0.5+δ2, 0.5-δ2]]`.
- Hidden binary labels `Y_hidden ∈ {0,1}^{3×8}` from `rng_y=default_rng([CMST_BASE_SEED,s,99])`, Bernoulli(0.5) iid.
- Evaluate both supervision conditions (`full_train_partial_test`, `partial_train_partial_test`) and block sizes `b∈{2,4}` (tractable exhaustive enumeration; max feasible completions ≤ `C(4,2)^{2*3}` etc.); enumerate all binary completions consistent with `Az=c`; compute exact support min/max `Δ` and support-relaxation gaps vs direct/separate/dense/lowrank energy-ball intervals and containment of every feasible completion.

### 3.4 Frozen screen metrics and aggregations

For every `(scenario, condition, block size)` and every deterministic interval method (`conservative_direct`, `separate_individual`, `dense_joint`, `lowrank_joint`) across 30 seeds:
- **Certificate:** interval `[L,U]` yields sign `+1` if `L > CERT_EPS` (favors rep2), sign `-1` if `U < -CERT_EPS` (favors rep1), else abstain (`0`, includes intervals containing/near zero); `certificate_rate = (#nonzero sign)/30`; `abstention_rate = 1 - certificate_rate`.
- **Incorrect deterministic certificate count:** number of seeds with sign `+1` and `Δ_hidden ≤ 0` or sign `-1` and `Δ_hidden ≥ 0`. Must be **zero** for every cell/method; also verify hidden `Δ_hidden` lies within `[L - 1e-7, U + 1e-7]` for all deterministic intervals (any violation is a verification failure).
- **Minimum-norm point ranking:** report nonzero point-sign rate, point-ranking accuracy vs sign(Δ_hidden) (ties/no-sign excluded or counted as abstain separately), and point-ranking error count; explicitly labeled non-certificate.
- **Interval width:** mean `U-L` over all 30 seeds (also report median/certified-only as secondary; primary `mean_width_all`); `width_improvement_over_separate = mean_width_separate - mean_width_joint` and relative ratio, plus `certification_rate_improvement_pp = 100*(rate_joint - rate_separate)`; dense/lowrank widths identical within tolerance.
- **Support-relaxation gaps (small cases):** for each outer interval method and small cell, `lower_gap = support_min - L`, `upper_gap = U - support_max`, `width_gap = (U-L) - (support_max-support_min)`; all must be `≥ -ENUM_TOL` (outer intervals contain true support extrema); report mean/max width/endpoint gaps and containment pass counts; also verify every feasible binary completion lies in every outer interval.
- **Runtime/memory:** accumulate per-method wall time and CPU time (single-thread process; `time.perf_counter` and `resource.getrusage`), report total/mean per call; report memory via theoretical dense/low-rank array bytes and `tracemalloc` peak per method (documented measurement method); 0 GPU.
- **Hidden isolation checks:** each cell's certificate outputs recomputed with hidden labels mutated to another feasible completion while holding `A,c` fixed must be identical (bitwise/tolerance `ALG_TOL`), and API/AST guards ensure no hidden-label argument.

---

## 4. CMST-0D — Frozen Verification Requirements, Practical Gates, and Decision Mapping

### 4.1 Required verification

- All CMST-0B analytical fixtures pass with zero failures; independent implementation/replay (no production scoring imports) reproduces operators/H matrices/data/observed measurements/coeffs/intervals/witnesses/certificates/small exhaustive support gaps/gates to explicit tolerances; dense vs low-rank extrema/witness parity within `PARITY_TOL`; all KKT/primal certificates pass; zero incorrect deterministic certificates on feasible completions; hidden-label isolation tests pass; public-safe code/tests/docs only; private artifacts under designated private directory; resource caps respected.
- **Zero incorrect deterministic certificates** across every screen cell and small exhaustive case is mandatory and cannot be waived; any violation or fixture failure blocks acceptance (`IMPLEMENTATION OR VERIFICATION BLOCKED`) pending root-cause repair/reverification.

### 4.2 Frozen primary practical gates (30 fresh seeds, no threshold changes after scoring)

Primary condition: **`scenario=informative_view1_better`, `block_size=2`, `condition=partial_train_partial_test`**. Evaluate the joint exact energy-ball interval (dense and low-rank are mathematically equivalent; both reported; gate uses their identical joint interval; if any numerical mismatch beyond tolerance, blocked). Let `R_joint = (#seeds with nonzero-sign certificate)/30`; `R_sep = (#seeds with nonzero-sign certificate under separately sharp individual energy-ball risk bounds)/30`.

1. **Gate G1 — nonzero-sign certification rate:** `R_joint ≥ 0.20` (at least 20% of 30 fresh-seed comparisons produce nonzero-sign certificates).
2. **Gate G2 — improvement over separate sharp individual intervals:** `100*(R_joint - R_sep) ≥ 10.0` percentage points.
3. **Gate G3 — zero incorrect deterministic certificates:** incorrect deterministic certificate count = `0` across all cells/methods (including primary; also zero containment violations); if nonzero, verification fails -> blocked.
4. Thresholds are frozen now; no post-hoc alteration. These are engineering feasibility gates for practical informativeness under the synthetic screen, **not evidence of methodological novelty**.

### 4.3 Exact final decision mapping (one of three)

- **`IMPLEMENTATION OR VERIFICATION BLOCKED`** if any CMST-0B fixture, dense/low-rank parity, KKT/witness check, hidden-label isolation, exhaustive containment, independent replay, zero-incorrect-certificate requirement, or resource/leakage gate fails or cannot be completed within caps.
- Else, if technical verification passes and primary gates G1 and G2 both pass (with G3 zero incorrect): **`TECHNICALLY VERIFIED AND PRACTICALLY INFORMATIVE`**.
- Else (technical verification passes, zero incorrect certificates, but G1 or G2 fails): **`TECHNICALLY VERIFIED BUT PRACTICALLY UNINFORMATIVE`**.

No claim that the low-rank solver outperforms the mathematically equivalent exact dense solution in identification accuracy; no CMST-1, real-data scoring, dataset acquisition, architecture development, or further pivot; stop after CMST-0 for researcher review.

---

## 5. Persistence, Implementation, Resource Caps, and Stop State

- Public-safe deliverables under `acmmm/paper_b/cmst/`: `CMST_0_PROTOCOL_FREEZE.md` (this file), `CMST_0_IMPLEMENTATION_AUDIT.md`, `CMST_0_SYNTHETIC_RESULTS.md`, `CMST_0_INDEPENDENT_REPLAY.md`, `CMST_0_FINAL_REPORT.md`; versioned implementation/tests in corresponding modules under `acmmm/cmst/` and `acmmm/tests/test_cmst0.py`; branch planning/memory updates.
- Private artifacts under `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmst0/`: reference copies (commits `0f540b7f...`, `56551ca9...`; ~11 MB); freeze receipt; private screen results/configs/observed measurements/interval/witness summaries; replay receipt; resource receipt; failure logs; **full hidden label tensors are not persisted or committed**; no raw datasets/checkpoints/credentials committed.
- Caps: 0 GPU-hours; ≤2 CPU-core-hours; ≤500 MB additional private storage; zero dataset/checkpoint downloads; no changes to historical B0/B1A/OOG artifacts/worktrees; OOG-1/TIL-2 remain blocked.
- Commit/push each verified milestone to `origin/codex/acmmm-robust-fusion` and verify remote HEAD; never commit private caches, hidden labels, credentials, or restricted artifacts; stop after CMST-0 for researcher review.
