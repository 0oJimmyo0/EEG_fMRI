# PB-P1B Source Comparison and Relationship Notes

This note documents the pinned source conventions and conceptual relationships for PB-P1B: **Direct-Horizon Predictive Identification under Partial Observation**. It is descriptive and does not claim equivalence between our synthetic controls and any full published method.

## Pinned code/source references (unchanged from or added before the freeze)

| Tag | Repository / source | Commit or identifier | Use in PB-P1B |
|---|---|---|---|
| Platonic | `galilai-group/platonic-reasoning` | `214d2d8e9025b4cea17d89783381f972a8bfdb9d` | Official Platonic linear-map convention (`g=0.001`, trace-normalized ridge, affine centering/intercept) for arm A. |
| DSA | `mitchellostrow/DSA` | `9cb5d770f42d8a8d6b0905c5f8feb59a6d7bd451` | Context for orthogonal Procrustes/Cayley operator alignment; PB-P1B uses anchor-constrained DSA-style objectives and determinant±1 branches, not official full DSA. |
| fastDSA | `CMC-unit/fastDSA` (arXiv:2511.22828) | `9e58de27a8866b8970c6ef8c62b0c34930dd8331` | Inspected `README.md`, `src/fastDSA/fastDSA.py`, `RiemannianManifold.py`, `simdist.py` for orthogonal alignment conventions; not executed/imported. |
| lfmap | `marc0git/lfmap` | `9371aa3e92859c690869d48a1a5a75ae96c17f9e` | Reused pinned reference; not used as a production method here. |
| unpaired-rosetta | `dominik-schnaus/unpaired-rosetta` | `fdfad84ea488f29702a61a455be71622c4ff5d49` | Reused pinned reference for unpaired alignment context; PB-P1B evaluates protocol-frozen baselines. |
| lejepa | `galilai-group/lejepa` | `c293d291ca87cd4fddee9d3fffe4e914c7272052` | Reused pinned reference; no JEPA training or checkpoint use. |
| SOBI paper | Belouchrani, Abed-Meraim, Cardoso, Moulines, *A blind source separation technique using second-order statistics*, IEEE TSP 45(2):434-444, 1997 | DOI `10.1109/78.554307` | Mathematical basis for second-order joint-diagonalization control L; no official code pin was used. |
| Data fusion/delay variables | Williams, Kevrekidis, Rowley, *Data Fusion via Intrinsic Dynamic Variables*, arXiv:1411.5424 (2014) | `arXiv:1411.5424` | Context for lagged/delay-coordinate predictors and intrinsic dynamic variables; no official code used. |

Public-safe note: the pinned source checkouts live in the private workspace (`paper-b/pbp0p1/references/` and `paper-b/pbp1b/references/fastDSA/`), total `18,658,939` bytes, below the `100 MB` reference-source cap. PB-P1B imports no model/SOTA training code and performs no JEPA training.

## Relationships to adjacent frameworks

### Koopman/eigenfunction matching

For a linear latent system with transition `B_h` at horizon `h` and full observation `z`, invariant coordinate functions are Koopman eigenfunctions with multipliers `μ_i`, giving horizon values `μ_i^h`. In the AR-mixture construction with independent components of multiplier pair `(r+δ_i, r-δ_i)` observed as `s_i=(u_i+v_i)/sqrt(2)`, the direct horizon covariance operator is diagonal with entries

`λ_h(δ_i) = ((r+δ_i)^h + (r-δ_i)^h)/2`, so `A_1=rI` and `A_2=r^2+δ_i^2`.

With distinct `δ_i^2`, the sorted eigenvalues of direct `A_2` match Koopman/product modes across the two observer bases. This is **not** a claim that arbitrary Koopman learning is equivalent to our finite-dimensional construction: it is a quadratic-observable/mode algebraic identity in a controlled partial-observation model. Repeated `δ_i^2` create eigenspace rotations invisible to `A_2` (see repeated-mode counterexample); rank-deficient `A_2` leaves null modes; private modes not shared by anchors cannot be identified.

### SOBI-style second-order joint diagonalization

SOBI identifies a linear mixture using joint diagonalization of several lagged covariance matrices. Method L is a **SOBI-style adaptation** prescribed by the frozen protocol: unpaired-only per-feature standardized, centered rows; symmetric whitening `P=C_0^{-1/2}` via eigendecomposition clipped at `1e-12`; symmetrized lag covariances `S_h=(R_h+R_h^T)/2` for `h∈{1,2,4,8}`; `B_h=P S_h P`; deterministic Jacobi joint diagonalization (at most 100 sweeps; relative off-diagonal change or `max|sin 4θ| <1e-12`); minimum-cost assignment of diagonal signatures via `scipy.optimize.linear_sum_assignment`; one-anchor sign resolution. It is not the full SOBI algorithm or a claim of official SOBI fidelity: it uses the frozen horizon bank, finite unpaired samples, and an anchor sign budget, and its outputs are reported among all methods including negative controls.

### Delay embeddings and lag-2 block baseline

A lag-2 delay embedding forms state `w_t=[x_t; x_{t-1}]` and predicts `[x_{t+1}; x_t]` by a normalized-loss ridge operator `D_m` (dimension `2L×2L`, `ρ=0.001`). Under exact linear dynamics, the top-left `L×L` block of `D_m^h` is a direct-horizon predictor `A_m^{delay,h}`; with finite unpaired data and ridge, it is a delay-block estimate, not an exact identity. The evaluator applies the same single-frame anchor budget and orthogonal anchor-constrained DSA-style objective to these delay-block operators. It is explicitly labeled a **delay-block adaptation**, not full DSA/fastDSA. This connects conceptually to intrinsic dynamic-variable/data-fusion delay coordinates (Williams et al.) and linear observability/delay embedding theory, without claiming equivalence.

### DSA and functional-map commutativity

Functional maps align observables via linear operators; when two observed systems are related by a map `W`, commuting with dynamics requires `A_y^h W = W A_x^h`. On the one-step pair `(A_x,A_y)`, the telescoping identity

`A_y^h W - W A_x^h = Σ_{j=0}^{h-1} A_y^{h-1-j}(A_y W - W A_x) A_x^j`

shows that if `1∈H`, the exact commutator nullspace over all `h∈H` equals the one-step commutator nullspace. Under **partial observation**, however, direct horizon regression `A_h = Cov(z_{t+h},z_t) Cov(z_t)^{-1}` generally differs from `A_1^h` because projection through observations/noise and different cross-covariances do not commute with matrix powers. The explicit 3D latent/rank-2 observation example in the mathematical report demonstrates this difference (`max_abs ≈ 2.52e-2`).

DSA/fastDSA use orthogonal Procrustes/Cayley parameterizations to optimize alignment objectives. PB-P1B's anchor-constrained DSA-style controls compare objectives built from powered one-step operators versus independently estimated direct-horizon operators, with full `det=+1` and `det=-1` determinant branches and restarts. These are frozen diagnostic controls, not full DSA/fastDSA and not a claim of superior optimization; all convergence records, selected determinants and negative outcomes are preserved.

### Private modes and generic-anchor recovery

With noiseless square orthogonal observers and distinct `δ_i^2`, direct `A_2` plus one generic paired anchor determines eigenvalue pairing and signs, recovering the exact orthogonal conjugacy in population; the direct `A_2` commutator solve with one anchor also recovers `W` within the documented solver tolerance. Repeated modes leave a non-zero commutant/nullspace dimension; rank-deficient direct operators leave null directions; private modes shared by neither anchors nor evaluation cannot be aligned (constrained anchor residual remains non-zero even under exact commutativity). These counterexamples are proved/reported in `PB_P1B_MATHEMATICAL_REPORT.md` and independently rechecked.
