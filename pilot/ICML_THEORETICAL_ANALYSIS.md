# ICML M0 theoretical analysis

## 1. Geometry is not conditional predictability

Let an environment be indexed by (e), with source representation (X_e) and target representation (Y_e). A geometry score is a functional of within-modality pairwise relations or of a joint embedding geometry. A directed predictor instead depends on the conditional law (P_e(Y\mid X)). Equality of within-environment Gram matrices, covariance spectra, or CKA values does not identify this conditional law, nor does it imply that the conditional law is invariant across environments.

For squared error, write (m_e(x)=\mathbb E[Y\mid X=x,e]). For any measurable predictor (f) with finite second moment,

\[
R_e(f)=\mathbb E_e\|Y-f(X)\|_2^2
=\mathbb E_e\,\mathrm{tr}\{\mathrm{Var}(Y\mid X,e)\}
+\mathbb E_e\|m_e(X)-f(X)\|_2^2.
\]

This follows by substituting (Y-f=(Y-m_e)+(m_e-f)), expanding, and conditioning the cross term on (X,e); its conditional expectation is zero. The first term is irreducible conditional variance. The second is the predictor's environment-specific approximation error. Similar geometry may coexist with different (m_e), and a shared (m_e) may coexist with poor geometry metrics. This identity is a standard conditional-mean decomposition, not a new theorem.

## 2. Shared and private information under partial observation

Let latent state (S) be shared, (U_X) source-private, and (U_Y) target-private. Suppose (X=h_X(S,U_X)), (Y=h_Y(S,U_Y)), and (U_Y\perp X\mid S). The source can at most support the target conditional mean

\[
\mathbb E[Y\mid X]=\mathbb E[\mathbb E[Y\mid S]\mid X].
\]

Any target component whose conditional expectation is not determined by the information about (S) retained in (X) remains unpredictable; if it is zero-mean private variation, it contributes to (\mathrm{Var}(Y\mid X)). Alignment cannot recover information absent from the source observation. If either view is non-injective, partial observability can make shared variables non-identifiable without additional assumptions, as studied by Yao et al. ([ICLR 2024 paper](https://openreview.net/forum?id=OGtnhKQJms), [official code](https://github.com/CausalLearningAI/multiview-crl)).

The JEPA alignment theorem is explicitly an idealized result: it assumes a finite world, injective modality renderings, the same positive-pair distribution over world states, and uniqueness of population optima up to rotation. Those assumptions are not a guarantee for lossy measurements, different positives, finite paired supervision, or environment-varying conditional laws ([paper](https://arxiv.org/abs/2610.39302), [author code and numerical checks](https://github.com/galilai-group/prh-proof)).

## 3. Exact risk-reduction identity for a diagonal gate

Fix an environment (e), (n_e) observations, training-only target mean (\mu\), parent predictions (P\in\mathbb R^{n_e\times d}), and targets (Z\in\mathbb R^{n_e\times d}). Set (X=P-\mathbf1\mu^\top), (Y=Z-\mathbf1\mu^\top). Let (V\in\mathbb R^{d\times r}) have orthonormal columns, and (A=\mathrm{diag}(a_1,\ldots,a_r)). Compare the baseline predictor (\mathbf1\mu^\top) with the gated predictor (\mathbf1\mu^\top+XVA V^\top). Then

\[
\begin{aligned}
G_e(A)
&=\frac{\|Y\|_F^2-\|Y-XVA V^\top\|_F^2}{n_e}\\
&=2\,\mathrm{tr}\!\left(A\frac{V^\top X^\top YV}{n_e}\right)
-\mathrm{tr}\!\left(A\frac{V^\top X^\top XV}{n_e}A\right).
\end{aligned}
\]

With diagonal (A), this is

\[
G_e(A)=\sum_{j=1}^r(2a_jc_{ej}-a_j^2q_{ej}),\quad
c_{ej}=\frac{(Xv_j)^\top(Yv_j)}{n_e},\quad
q_{ej}=\frac{\|Xv_j\|_2^2}{n_e}.
\]

The derivation is expansion of squared Frobenius norms and (V^\top V=I). The formula is exact only for the stated common centering, baseline, orthonormal fixed basis, diagonal gate, and complete-sample squared-error normalization. If (V) is not orthonormal, (V^\top V) enters the quadratic term. A full matrix gate has cross-coordinate terms. If the baseline is the parent predictor instead of the training-mean predictor, the cross term changes. Using a held-out group's mean to center predictions would leak its target distribution.

For one pooled direction, minimizing validation squared error with (a\in[0,1]) gives (a^*=\mathrm{clip}(c/q,0,1)) for (q>0); when (q=0), the prediction is identically zero in that direction and (a=0) is a harmless convention. This is ordinary scalar shrinkage.

### A necessary objective correction

For group (e), let (L_e(A)=B_e-G_e(A)), where (B_e=\|Y_e\|_F^2/n_e) is the group's mean-predictor risk. The convex group-risk objective used in M0 is

\[
\min_{A\in[0,1]^{r\times r}\;\mathrm{diagonal}}
\frac1G\sum_e L_e(A)+\lambda\max_e L_e(A).
\]

It is convex because each (L_e) is a convex quadratic in the gate and the maximum of convex functions is convex. It is **not generally equivalent** to maximizing mean gain minus a worst-group penalty on negative gains: (B_e) differs across groups, and the maximum does not commute with subtracting group-specific constants. Therefore M0 optimizes absolute held-out group MSE. Any future proposal should use the explicit risk objective and not claim a risk-reduction identity for the selected gate beyond the per-group algebra above.

The gate fit uses leave-one-training-group-out parent predictions, fixed native output coordinates, and a mean-plus-worst-group objective. This is cross-fitted calibration plus a group-risk criterion; it does not make cross-validation folds independent. Any finite-sample bound would need assumptions on independent environments, bounded losses or tails, the dependence induced by shared training folds, and the fact that the parent and gate are estimated. No Hoeffding-style claim for the individual OOF rows is made here.

## 4. Counterexamples

### 4.1 Perfect within-group linear CKA, no shared directed map

Let (X\sim\mathcal N(0,I_d)) within group (e), and let (Y=Q_eX) for an orthogonal matrix (Q_e). The within-group linear CKA between paired (X,Y) equals one: their covariance matrices are identity and the cross-covariance is orthogonal, so the normalized squared Frobenius cross-covariance equals one. But if (Q_e) is independently drawn for each environment, a map fitted in one group has no reason to predict a new group's target; with independent Haar rotations, the population pooled cross-covariance tends to zero. Geometry is preserved within each group while the directed map changes across groups. The unit test uses an exact finite orthogonal example.

### 4.2 Aligned shared signal with target-private variation

Let (X=(S,U_X)), (Y=(S,U_Y)), with independent zero-mean (U_Y\perp X). A geometry measure dominated by (S) can be perfect while the target-private coordinates remain unpredictable, with irreducible MSE (\mathbb E\|U_Y\|^2). More paired samples cannot remove this information limit.

### 4.3 Nuisance correlation reverses across environments

Let source feature (X_1=N), and target include (Y_1=+cN+\epsilon) for training environments but (Y_1=-cN+\epsilon) in a new environment. The modalities can share a strong nuisance and show high paired alignment in training. A predictor exploiting (N) reverses its sign out of environment. Only training groups that expose the reversal or a justified invariance assumption can warn the learner; cross-fitting within environments that all share the same nuisance law cannot.

## 5. Connections and non-claims

- Direct ridge estimates a shared linear map; reduced-rank regression adds spectral rank restriction. Neither is new here.
- *When to Align, When to Predict* already derives CCA-like alignment and truncated-RRR-like prediction recovery under shared cross-modal nuisance, including partial signal recovery, direction asymmetry, and a labeled-sample diagnostic ([paper](https://arxiv.org/abs/2606.11190), [author code](https://github.com/IlayMalinyak/mm_align_vs_pred)). That work concerns pooled sample-level subspace recovery in a spiked model. The narrower possible distinction here is independent group-level transfer risk and the allocation of a fixed number of pairs across versus within groups; it is not established by this analysis or by our synthetic results.
- CCA maximizes cross-view correlation under linear projections; Procrustes preserves isometry. Multi-Way Representation Alignment already studies GPA, CCA/GCCA, and a post-hoc directional correction (GCPA) for retrieval ([paper](https://proceedings.mlr.press/v306/achara26a.html), [code](https://github.com/acharaakshit/multiway-alignment)).
- Explicitly choosing alignment strength to balance shared redundancy against private information is also studied in [To Align or Not to Align](https://arxiv.org/abs/2511.12121); cross-modal selection/perturbation bias and invariant information are studied in [On the Value of Cross-Modal Misalignment](https://proceedings.neurips.cc/paper_files/paper/2025/hash/d6c06b4cab132aaade78d4d4d930b9c8-Abstract-Conference.html).
- Group DRO/maximin methods already target worst-group or robust prediction risk ([Group DRO paper/code](https://arxiv.org/abs/1911.08731), [code](https://github.com/kohpangwei/group_DRO); [maximin effects](https://arxiv.org/abs/1406.0596)).
- Cross-fitted predictions and risk-minimizing combinations are standard stacking/Super Learner ideas ([van der Laan, Polley & Hubbard (2007)](https://doi.org/10.2202/1544-6115.1309)).
- Consequently, the per-coordinate squared-error identity and use of OOF predictions are not novelty candidates. The only potentially differentiating question is whether group-held-out *directional predictive reliability* contains useful information beyond direct group-robust prediction and established alignment correction.
