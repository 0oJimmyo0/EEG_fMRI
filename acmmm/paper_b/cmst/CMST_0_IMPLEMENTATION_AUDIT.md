# CMST-0B Implementation Audit — Analytical Contract, Fixtures, and Provenance

**Date:** 2026-12-19
**Branch / Worktree:** `codex/acmmm-robust-fusion` / `.work/acmmm-robust-fusion`
**Start / OOG-0 Closeout HEAD:** `3d5fc51ca66af2a0c1390373bf7bc182fee2d796`
**Frozen protocol:** `acmmm/paper_b/cmst/CMST_0_PROTOCOL_FREEZE.md` (committed `fcd20dfa043cb356eb1cd2efae2422656ab50b7a` before screen execution)
**Status:** CMST-0B implementation and analytical fixtures **COMPLETE — 17/17 tests pass**, no 30-seed screen executed yet. CPU-only, 0 GPU, 0 new dataset/checkpoint downloads. Hidden labels never enter certificate calculations or persistent artifacts. OOG-1/TIL-2 remain blocked.

---

## 1. Source/Reference Provenance (Narrow Inspection Only)

| Reference | Commit / local private copy | What was inspected | Relation to CMST-0 |
|---|---|---|---|
| `felipemaiapolo/wsbounds` | `0f540b7fbd4fc6276df12dde9279d2fe64d2b094`; shallow read-only `cmst0/refs/wsbounds` (~9.7 MB) | `README.md`, `wsbounds/bound_expectation.py` | Partial-identification performance bounds via Fréchet/weak-supervision optimization for classifier metrics; different statistical target/estimator. Inspected for provenance only; **not** used as implementation/classifier method or forced into quadratic regression contract. |
| `thuml/LogME` | `56551ca94a3295bcc37e6a01b1291911af985f07`; shallow read-only `cmst0/refs/LogME` (~1.3 MB) | `README.md`, `LogME.py` head | Bayesian evidence/transferability ranking of pre-trained features; not fixed-split affine ridge counterfactual risk contrast/partial-measurement trust-region; inspected for provenance only; **not** forced into contract. |

All CMST-0 code is independently derived analytical linear algebra/trust-region logic in NumPy/SciPy float64. No literature review/research-direction work was performed.

---

## 2. Implemented Mathematical Object

### 2.1 Fixed affine ridge readout `H_j` (train-only preprocessing, unpenalized intercept)

`acmmm/cmst/cmst0_core.py::ridge_prediction_operator`:

- Input feature matrices are float64; train-only mean/population std standardization with `std < 1e-12 → 1.0`; test features transformed using training `μ,σ` only. No test statistics, no target statistics, no hidden labels.
- Centered training feature matrix `A` and centered test feature matrix `B`; ridge weights on centered features solve `(A^T A + λI) w = A^T (y_train - ȳ_train)`. Because the intercept is unpenalized, test predictions are linear in training labels:
  `H_j = (1/n_train) 1_test 1_train^T + B G A^T P`, with `G=(A^T A+λI)^{-1}`, `P=I-(1/n_train)1 1^T`.
- The implementation uses `B @ G @ P` where `G` already includes `A^T`. Verified row-sum invariant `H_j 1 = 1` (constant target → constant prediction) to `≤1e-10` and parity against independent centered ridge for random vector targets (`≤1e-9`).
- **Preserved debugging repair (pre-screen):** initial test run exposed a matrix multiplication order bug in `H_j` (`B @ G @ A.T @ P` double-counted `A^T`); root-caused via failing independent-ridge/row-sum checks, fixed to `B @ G @ P`, rerun all tests. No screen results existed before repair. Also adjusted one parity test fixture so block size divides target dimension and fixed an all-zero-A test input shape; all reruns pass. We record this openly as implementation fidelity debugging, not silent correction.

### 2.2 Target transformation, loss normalization, contrast

- Targets `Y ∈ R^{n×T}` flatten observation-major/target-fastest: `y = Y.reshape(-1)`; `L_{j,obs}=[-H_j,I_{n_test}]`, `L_j=I_T⊗L_{j,obs}`; risk `R_j(y)=y^T L_j^T L_j y/(n_test T)`; contrast `Δ=R_1-R_2` positive favors representation2. Scalar `T=1` recovers `/n_test`.
- `full_label_contrast` computes exact reference contrast from full labels (generator/reference verification only) for vector targets.
- Test–test cancellation identity verified for random `H1,H2`, `T∈{1,2,3}`: literal extended dense `L_1^T L_1 - L_2^T L_2` equals `kron(L_gap,obs,I_T)` to `≤1e-12`; per-target formula matches full-label `Δ` to `≤1e-10`.

### 2.3 Partial measurements `Az=c`

- `prepare_measurement_system(A)` caches SVD (`rcond=1e-10`), pseudoinverse `A^+`, rank, nullspace orthonormal basis `N` (`A N≈0`), reusable across `c` for fixed `A`. `partial_measurement_parameters` returns minimum-norm `a=A^+c`, `N` orthonormal, and enforces `||Aa-c||_2 ≤ 1e-9 max(1,||c||_2)`; inconsistent/dependent conflicting rows raise `InconsistentMeasurementsError`; all-zero A with nonzero c rejected; empty zero rows consistent handled; singular/duplicate/heterogeneous row operators accepted. `a` explicitly orthogonalized against `N`.
- Tested singular duplicate rows (rank2/null2), heterogeneous scaled rows, empty consistent/inconsistent, tiny inconsistency outside tolerance rejected, consistent within tolerance accepted.

### 2.4 Quadratic coefficients: dense and exact low-rank

- `dense_contrast_coefficients`: explicit full dense observation gap `L_gap,obs`, extended explicit dense `Gap_ext=Gap_obs⊗I_T` 768×768 in screen, then `c0=a^TGap_ext a/(n_test T)`, `b=N^TGap_ext a/(n_test T)`, `M=N^TGap_ext N/(n_test T)` symmetric.
- `lowrank_contrast_coefficients`: uses `D=H2-H1`, `S=H1+H2`, test–test cancellation blocks `L_trtr=-0.5(D^TS+S^TD)`, top-right `D^T`, bottom-left `D`, zero test–test; splits `a,N` into train/test observation/target blocks and computes `c0,b,M` with tensor contractions; never forms full `(n_labels)^2` gap matrix.
- Tests compare dense vs low-rank `c0,b,M`, extrema, witness objectives, certificates for random `T=1,2,3`, singular/block-average partial measurements: all ≤`PARITY_TOL=1e-7` (actual errors at machine precision). No claim low-rank has better identification accuracy; it is exact equivalent math with lower coefficient-construction memory.

### 2.5 Exact trust-region solver, witnesses, and KKT certificates

`trust_region_min(A,g,r)` solves exact global `min_{||x||≤r} 2g^Tx+x^TAx` via symmetric eigendecomposition + shifted secular equation:

- Handles SPD interior (unconstrained solution within ball), boundary secular root, indefinite negative-curvature boundary, **hard case** (`h` orthogonal to minimal eigenspace, boundary fill in minimal eigenspace), linear/zero-curvature, repeated extreme eigenvalues, `r=0`, zero-dimensional nullspace.
- Witness objective computed directly from original `M,b`; returns interval `[min,max]`, both witnesses, primal feasibility, stationarity residual `||(A+μI)w+g||_∞`, dual feasibility (`min eig(A+μI)≥-tol`), complementarity `|μ(r-||w||)|`, interior/hard-case flags.
- Tests cover all cases, check KKT fields/primal optimality against brute-force random ball samples, and positive fixture exact extrema. `secular_tau` uses bracketing + monotone bisection + Newton polish.

### 2.6 Support-derived radius, block-average supervision, and method wrappers

- `block_radius_squared_from_mean(b,m)=k+f²-bm²` (s=bm=k+f; integer binary simplification `bm(1-m)`), exact worst-case `[0,1]` block deviation from constant mean. `support_radius_from_observed_blocks` sums disjoint blocks and takes sqrt.
- `block_average_measurement_matrix` builds exact normalized rows: `full_train_partial_test` = identity constraints for every training observation/target entry + block-average rows for test blocks; `partial_train_partial_test` = block-average rows for both train/test blocks. `block_sizes=(1,2,4,8)`.
- `make_observed_block_supervision_for_split` takes hidden labels **only to compute observed `c=A z`**, returns `ObservedBlockSupervision` storing only `A,c,block_sizes,radius,metadata,measurement_system`; no hidden tensor field. `solution_from_observed` accepts only `ObservedBlockSupervision`, computes SVD parameterization once, and returns dense/lowrank/direct/separate bounds/min-norm c0.
- `conservative_direct_contrast_bound` returns `c0±(2||b||₂r+||M||₂r²)`; `separate_individual_energy_ball_bounds` solves exact loss-specific quadratic min/max and combines `[minR1−maxR2,maxR1−minR2]`.
- `certificate_from_interval(L,U,CERT_EPS)` returns +1 if `L>CERT_EPS`, -1 if `U<-CERT_EPS`, else 0 (abstain); validates `U≥L-tol`.
- Exhaustive binary enumeration (`enumerate_feasible_binary_completions`) validates disjoint normalized block rows, integer-compatible sums, cap, and verifies `Az=c`/binary values; `exhaustive_support_reference` computes exact support min/max and all values. `contrast_from_labels` vectorized over completions.

---

## 3. CMST-0B Fixture Verification Results (Fresh Run)

Command (single-thread CPU): `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest acmmm.tests.test_cmst0 -v` → **17/17 tests pass** (~1.17s wall). Frozen tolerances: `ALG_TOL=1e-10`, `PARITY_TOL=1e-7`, `CONSTRAINT_TOL=1e-9`, `KKT_TOL=1e-7`, `ENUM_TOL=1e-9`, `CERT_EPS=1e-9`, `SIGN_EPS=1e-12`.

| Required fixture | Status | Evidence |
|---|---|---|
| 1. Fully observed point-identification control | **PASS** | Invertible heterogeneous mixing/row-scaled A gives null_dim0; dense/lowrank/direct/separate all equal true Δ to ≤1e-9; empty witnesses; point control verified for vector targets |
| 2. Identical-predictor zero-contrast control | **PASS** | H1=H2 gives c0≈0,b≈0,M≈0, interval [0,0], abstain; dense/lowrank agree |
| 3. Non-nested positive fixture eigenvalues ±0.6, unit positive eigenvector signal, r=.5 | **PASS** | `M=diag(0.6,-0.6)`, `b=0.6e1`, `c0=0.6`; min `0.1500000000` at `(-.5,0)`, max `1.3500000000` at `(.5,0)`; KKT stationarity pass; positive certificate |
| 4. Ranking-reversal and ambiguous fixtures | **PASS** | Reversal `c0=.05,M=diag(.6,-.6),b=0,r=.5` → exact `[-.10,.20]`, min-norm positive, witness negative; ambiguous `c0=0,M=diag(.4,-.4),b=0,r=.5` → `[-.10,.10]`, abstain |
| 5. Singular/heterogeneous operators and inconsistent rejection | **PASS** | Duplicate/zero/singular rows rank2/null2 orthonormal N, Aa=c, AN≈0; heterogeneous rows accepted; inconsistent conflicting/dependent/zero-A nonzero c raise `InconsistentMeasurementsError`; tolerances fail closed |
| 6. Dense vs low-rank extrema and witness parity | **PASS** | Literal extended dense product = Kronecker formula ≤1e-12; dense/lowrank c0,b,M,min,max,witness objective parity ≤1e-7 for T=1,2,3; cancellation identity matches full-label Δ ≤1e-10; certificate parity |
| 7. Trust-region hard-case/boundary + assumptions/KKT | **PASS** | SPD interior, SPD boundary, negative-curvature hard case (fill eigenvector, norm=r), indefinite non-hard boundary, linear/zero curvature, duplicate extreme eigenvalues, r=0, dim0; primal feasibility/stationarity/dual/complementarity pass; brute-force sample check no lower value; analytic values match |
| 8. Exhaustive binary-label completion enumeration | **PASS** | All 8 frozen small cases (`SMALL_SEEDS=31000..31007`) × both conditions × block sizes2/4 enumerated (`86,414` total completions across cells; max single cell `31,104`), all `Az=c`/binary verified; exact support min/max computed |
| 9. Bounds never exclude feasible completions | **PASS** | For all `86,414` completions in all small cells, dense/lowrank/direct/separate intervals contain exact support min/max and every completion; true hidden completion lies in every outer interval; no certificate contradiction; support-relaxation gaps nonnegative |
| 10. Hidden-label isolation tests | **PASS** | API signatures of solver/bound/certificate functions contain no hidden/full label args; `ObservedBlockSupervision` has no hidden target field; swapping hidden labels within observed block preserves `c` and leaves intervals/certificates unchanged ≤1e-12; AST guard confirms certificate paths do not reference hidden-label helpers; generator/screen tests confirm splits/params/hashes |

Additional implementation checks: frozen parameter hashes match protocol (`L1 1de214ff...`, `L2 32538896...`, `B 82edff2c...`, `bias 9fdda944...`); `[L1,L2]` rank12 (non-nested equal view spaces); group-shared latent formula exact; ridge H row-sum1; train-only preprocessing unaffected by test feature rescaling; no hidden labels in H_j.

---

## 4. Code/Test Inventory and Resource Accounting

Public-safe files (CMST-0A/0B so far):

- `acmmm/paper_b/cmst/CMST_0_PROTOCOL_FREEZE.md` (`32,075 B`, committed freeze).
- `acmmm/cmst/__init__.py`, `acmmm/cmst/cmst0_core.py` (implementation).
- `acmmm/tests/test_cmst0.py` (17 tests).
- `acmmm/paper_b/cmst/CMST_0_IMPLEMENTATION_AUDIT.md` (this report).
- Root `MEMORY.md`, branch `HANDOFF.md`, `DECISION_LOG.md` (PB-D-023..), `PROGRESS_TRACKER.md`, `DATA_STORAGE_LEDGER.md`.

References private read-only under `cmst0/refs/` (~11.05 MB). **Actuals so far:** 0 GPU; CPU small (reference inspection + unit test run ~1.2s; far below 2 coreh cap); private storage refs ~11.05 MB + public docs/tests <0.2 MB; 0 dataset/checkpoint downloads; screen not yet executed; no private screen artifacts yet. Next: commit/push CMST-0B milestone (remote HEAD verified), then execute frozen 30-seed screen with fresh freeze receipt, private artifacts under `cmst0/` (no full hidden labels persisted/committed), independent replay, reports and final exact decision; stop after CMST-0.

---

## 5. CMST-0C/0D Implementation Addendum (Post-CMST-0B)

- **Pre-screen runner/replay implementation (`0a86eac`):** added `acmmm/cmst/cmst0_runner.py` (frozen 30-seed screen orchestration, private artifact writer, observed-c hash/raw storage policy excluding `b=1` to avoid persisting full hidden tensors, H1/H2 operator storage, KKT/primal/witness summaries, representative hidden-mutation check) and `acmmm/cmst/cmst0_replay.py` (independent no-production-import replay), plus replay import/self-check/small-parity tests in `acmmm/tests/test_cmst0.py` (19/19 tests pass). Runner was committed/pushed with remote HEAD verified at `0a86eac2dac6efdda3787c9ef9c6be42cd384f67` before the private freeze receipt/screen run; receipt binds protocol commit `fcd20dfa043cb356eb1cd2efae2422656ab50b7a` and pre-screen HEAD `0a86eac...`.
- **Pre-screen self-check repair:** replay analytical hard-case fixture initially expected the wrong closed-form value in the self-check (`-2.13869...`); the solver's value was correct. Re-derived objective `-2 + 6x1^2 + 2x1` at `x1=-1/6` gives exact minimum `-13/6 = -2.1666666666666665`; self-check corrected before screen execution. No frozen-seed screen scoring was affected.
- **Replay-only implementation repairs after screen (screen artifacts unchanged):** first replay attempt failed closed on key-name mismatch (`M_fro` replay key vs production `coeff_norms` key `M_fro_norm`); second completed all 720 cell comparisons with zero failures before aggregate parser `int("b1")` raised `ValueError`. Both failed receipts preserved privately under `failed_runs/`; fixes applied in commit `d14a1e289ee7fe5331928b715038e5e100deb474`; third replay status `VERIFIED`, `failure_count: 0`. No math/data/interval/tolerance/gate/private-screen artifact changed.
- **Final verification:** independent replay covered 720 cells, 24 aggregates, 32 small records, 86,414 completions, 345,656 completion-method containment checks, 540 hidden-mutation cells (0 failures, 180 unique skipped), zero incorrect deterministic certificates/containment violations, production-import guard pass, self-checks pass, max replay-vs-production differences `≤1.02e-14` for intervals and `≤9.77e-15` for witness objectives; max KKT stationarity `1.66e-16`, complementarity `2.97e-16`.
