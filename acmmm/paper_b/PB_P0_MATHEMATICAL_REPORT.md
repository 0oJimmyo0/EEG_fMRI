# PB-P0 Mathematical Qualification Report

**Campaign:** ACM MM 2027 Paper B — PB-P0–PB-P1 Aligning What Happens Next: Predictive Cross-Modal Alignment  
**Protocol (frozen before scoring):** `acmmm/paper_b/pbp0p1/CMJ_PBP0P1_PROTOCOL_FROZEN.json`, SHA-256 `2659684b5d568ce8502bcb1e3a974bdc1e3eb499f20a73406c96fcaa4ce069d3`; base synchronized HEAD `f61d8203062960ef35239c5efe484d8760f19c46`; freeze commit `b4e5e42`. Executor-only; descriptive/mathematical qualification only; **no novelty claim**.

## 1. Objective and normal equations

For paired anchor matrices $X_a\in\mathbb{R}^{d_x\times m}$ and $Y_a\in\mathbb{R}^{d_y\times m}$, independently fitted modality predictive operators $A_x^h\in\mathbb{R}^{d_x\times d_x}$ and $A_y^h\in\mathbb{R}^{d_y\times d_y}$ for finite horizon set $H=\{1,2,4,8\}$ (powers $A^h$ of a one-step operator), and mapping $W\in\mathbb{R}^{d_y\times d_x}$:

$$
L(W)=\frac{1}{m}\|WX_a-Y_a\|_F^2+\lambda\,\frac{1}{|H|}\sum_{h\in H}\|A_y^h W-WA_x^h\|_F^2+\gamma\|W\|_F^2.
$$

Gradient (derived by expanding the Frobenius norms/square and using $\nabla_W\|AW-WB\|_F^2=2A^T(AW-WB)-2(AW-WB)B^T$):

$$
\nabla L(W)=\frac{2}{m}(WX_a-Y_a)X_a^T
+\frac{2\lambda}{|H|}\sum_{h\in H}\left[(A_y^h)^TA_y^hW+WA_x^h(A_x^h)^T-(A_y^h)^TWA_x^h-A_y^hW(A_x^h)^T\right]+2\gamma W.
$$

Setting the gradient to zero, with column-major vectorization $\operatorname{vec}_F$ and Kronecker identity $\operatorname{vec}_F(AWB)=(B^T\otimes A)\operatorname{vec}_F(W)$:

$$
K\,\operatorname{vec}_F(W)=b,
$$

where with $I_{d_y},I_{d_x}$ identities,

$$
K=\left(\frac{X_aX_a^T}{m}\right)\otimes I_{d_y}+\frac{\lambda}{|H|}\sum_{h\in H}
\left[
I_{d_x}\otimes (A_y^h)^TA_y^h
+(A_x^h(A_x^h)^T)\otimes I_{d_y}
-(A_x^h)^T\otimes(A_y^h)^T
-A_x^h\otimes A_y^h
\right]+\gamma I_{d_xd_y},
$$

$$
b=\frac{1}{m}\operatorname{vec}_F(Y_aX_a^T)=\frac{1}{m}(X_a\otimes I_{d_y})\operatorname{vec}_F(Y_a).
$$

Vectorized solver: solve $K\,v=b$ in float64, reshape $W=\operatorname{reshape}(v,(d_y,d_x))$ in Fortran (column-major) order. Every summand of $K$ without $\gamma I$ is symmetric positive semidefinite (each is the Gram matrix of a linear residual map).

## 2. Uniqueness and exact identification

- **$\gamma>0$:** $K$ is symmetric positive definite because the anchor and operator blocks are PSD and $\gamma I\succ0$. The minimizer is unique and the normal equations have a unique solution.
- **$\gamma=0$:** $K=K_0\succeq0$ is singular iff there exists a nonzero $W$ in the joint nullspace
  $$W X_a=0,\qquad A_y^h W-WA_x^h=0\ \ \forall h\in H.$$
  Exact identifiability holds iff $\operatorname{rank}(K_0)=d_xd_y$ (nullity $0$). Numerical rank uses the SVD tolerance $\max(\operatorname{shape}(K_0))\,\epsilon_{64}\,\sigma_{\max}(K_0)$; condition number $\sigma_{\max}/\sigma_{\min}$ is finite only when full rank.
- **Exact ridge reduction ($\lambda=0$):** with $\gamma>0$, $K=((X_aX_a^T)/m)\otimes I_{d_y}+\gamma I$ yields
  $$W=(Y_aX_a^T/m)\left(X_aX_a^T/m+\gamma I_{d_x}\right)^{-1}.$$
- **Official Platonic ridge convention (`platonic-reasoning` @ `214d2d8e9025b4cea17d89783381f972a8bfdb9d`, `platonic/platonic/maps.py`):** centers anchor/training features by means $\mu_x,\mu_y$, forms $G=X_c^TX_c$, and solves $(G+g\,\operatorname{tr}(G)/d\,I)W_{\text{row}}=X_c^TY_c$, predicting $(x-\mu_x)W_{\text{row}}+\mu_y$. This is exactly the normalized-loss ridge with effective penalty $\gamma_{\text{eff}}=g\,\operatorname{tr}(G)/(d\,m)$ after centering, plus the intercept. Our PB-P1 arm A uses this official relative-trace shrinkage convention; the equivalence was verified numerically (25 cases, max abs $2.73\times10^{-14}$).

## 3. Krylov anchor-span recovery

Under exact orthogonal conjugacy $A_y=QA_xQ^T$ with $Q\in O(d)$ and anchors generated from a cyclic vector $x_0$ and its Krylov sequence $x_k=A_x^kx_0$ (so $y_k=Qx_k$), any orthogonal-conjugacy solution satisfies $U=Q^TW$ commuting with $A_x$. A single exact anchor $Wx_0=Qx_0$ gives $Ux_0=x_0$; with a cyclic vector/simple spectrum, commuting $U$ diagonalizes in the same eigenbasis, so all eigenvalues of $U$ equal $1$, hence $W=Q$. Equivalently $W$ is determined on the full Krylov span and propagates to all vectors. With $L=8$, the Krylov matrix condition number was $2128.84$; one Krylov anchor plus exact operators recovered $Q$ with max abs error $3.64\times10^{-15}$ and Krylov mapping error $6.22\times10^{-15}$, whereas anchor-only recovery had max abs error $0.7898$ (nullity $56$ of the anchor-only operator). Full $m=L$ Krylov anchors with anchors alone recovered $Q$ within $8.71\times10^{-11}$. Under repeated/isotropic spectrum the one-anchor recovery error remained $0.7898$, confirming the role of a simple/cyclic spectrum.

## 4. Counterexamples and finite-sample vs population distinction

All values are from `acmmm/paper_b/pbp0p1/CMJ_PBP0_RESULTS.json` (protocol SHA `2659684b...`), with float64 tolerances `atol=1e-8, rtol=1e-6` and gradient relative error threshold `1e-5`.

- **Solver vs independent numerical optimization:** six random dimension/operator cases; BFGS with analytic gradient; max $W$ abs difference $9.79\times10^{-9}$ with $0$ tolerance violations; finite-difference gradient max relative error $5.77\times10^{-10}\le10^{-5}$; objective matches.
- **Identity dynamics ($A_x=A_y=I$):** operator terms vanish identically for every $W$ (since $IW-WI=0$). With rank-deficient anchors ($L=4,m=2$), $K_0$ rank $8$, nullity $8$, explicit nullspace witness has $\|N X_a\|_{\max}=0$ and objective invariance $L(W^*)=L(W^*+N)=0$. With full-rank anchors ($m=4$), anchor constraints alone uniquely identify $W$ (nullity $0$, recovery error $1.39\times10^{-16}$).
- **Repeated eigenvalues / isotropic dynamics ($A=0.9I$):** commutator vanishes for all $W$; with $m=2$ anchors, nullity $8$, nullspace witness verifies $N X_a=0$ and zero operator commutator; nonidentifiable.
- **Rank-deficient anchors resolved by operators:** $L=4$, rank-1 anchors ($m=3$) give anchor-only rank $4$, nullity $12$; adding H={1,2,4,8} operators with generic distinct block dynamics gives joint rank $16$, nullity $0$, condition number $7.65$; any $\gamma>0$ gives strictly positive minimum eigenvalue.
- **Private dynamics:** with a shared channel and private channel having equal private dynamics eigenvalue, the private block is unconstrained by anchors and operators (nullity $1$; adding $0.7$ to the free private entry leaves objective unchanged $0$). With mismatched private eigenvalues, the private map is forced to zero ($W_{22}=0$), but private variation in the other modality remains unpredictable; private dynamics cannot be aligned from shared anchors alone and can make observed-space operator matching inconsistent.
- **Mismatched operators:** $A_x=\operatorname{diag}(0.9,0.5)$, $A_y=\operatorname{diag}(0.8,0.6)$, anchors $X=Y=I$; $K_0$ full rank (nullity $0$) but no $W$ can simultaneously satisfy anchor and operator constraints: minimized anchor residual $3.11\times10^{-3}$ and operator residual $4.24\times10^{-2}$ (total $4.55\times10^{-2}>0$). Full rank = unique least-squares compromise, not zero-residual recovery.
- **Population vs finite sample (PB-P1 distinction):** population noiseless true-operator alignment with $\gamma=0$ recovers the orthogonal observation conjugacy to $1.72\times10^{-15}$; with $\gamma=10^{-3}$, ridge bias is $8.11\times10^{-3}$ even at population. Finite-sample PB-P1 results use estimated operators and noisy anchors, so nonzero errors and retrieval failures are expected and are reported separately from these exact population checks.

## 5. Equivalences and differences versus ridge, DSA, and functional-map operator matching (no novelty claim)

- **Ridge:** PB-P0 reduces exactly to paired ridge when $\lambda=0$; arm A uses the official Platonic relative-trace shrinkage convention and affine centering. The proposed objective differs by adding predictive-operator commutator residuals; it is not claimed novel as a generic regularization family.
- **DSA (`mitchellostrow/DSA` @ `9cb5d770f42d8a8d6b0905c5f8feb59a6d7bd451`, `DSA/simdist.py`):** official DSA optimizes an orthogonal $C$ via Cayley parameterization and Adam (defaults 200 iterations, lr 0.01) to make one-step dynamics similar ($\|A-CBC^T\|_F^2$ or angular/eigenvalue score). Our PB-P1 arm H adapts the Cayley/Adam orthogonal optimization to an anchor-constrained objective $\|QX_a-Y_a\|_F^2/m+\lambda\,\mathrm{mean}_h\|A_y^hQ-QA_x^h\|_F^2$ over multiple horizons; it is a task adaptation, not official DSA reproduction, and includes convergence records.
- **Functional-map operator matching (`marc0git/lfmap` @ `9371aa3e92859c690869d48a1a5a75ae96c17f9e`, `src/utils/fmap.py`):** `rfm` fits a functional map with descriptor preservation, Laplacian eigenvalue-difference commutation, and descriptor-operator commutation via L-BFGS; our commutator uses data-driven predictive operators from unpaired sequences and a closed-form linear system (or constrained orthogonal solve), not Laplacian eigenbasis operator matching. It shares the algebraic commutator principle and is not claimed as a new operator-matching idea.
- **Other inspected official references:** `unpaired-rosetta` @ `fdfad84ea488f29702a61a455be71622c4ff5d49` centers/normalizes and fits orthogonal/polar or Wasserstein-Procrustes maps on sets/known pairs; our B is paired orthogonal Procrustes, not unpaired Sinkhorn/Wasserstein OT. `lejepa` @ `c293d291ca87cd4fddee9d3fffe4e914c7272052` motivates predictive/isotropic representation context; no JEPA code was imported or trained.

## 6. Deliverables and verification

- Machine-readable math results: `acmmm/paper_b/pbp0p1/CMJ_PBP0_RESULTS.json` (all four qualification checks passed; max solver-vs-numeric $W$ error `9.79e-09`, gradient relative error `5.77e-10`).
- Source correspondence matrix: `acmmm/paper_b/pbp0p1/CMJ_PBP0P1_SOURCE_CORRESPONDENCE_MATRIX.md`.
- Independent no-production-import verifier re-derives stacked least-squares constraints, gradient/solver checks, generator covariance/orthogonality/split isolation, exact noiseless population recovery versus finite-sample results, representative metrics for every experimental condition, and public/CSV aggregation; receipt `acmmm/paper_b/pbp0p1/CMJ_PBP0P1_INDEPENDENT_VERIFICATION_RECEIPT.json`.
- **Stop after PB-P1:** no PB-P2, real-data access, JEPA training, literature review, methodology redesign or subsequent experiments.
