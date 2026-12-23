# ACM MM 2027 Paper A — A2-S7A Mathematical Appendix

**Starting commit:** `c729d1bccb979b62d05e856f87cb82afaafefc95` (`codex/acmmm-audit`). **Frozen retrospective analysis config SHA-256:** `01be9d6ecaecdd0e112808da070ac81b58bb369f3c8827b030a09b55c58715ba`. **Scope:** mathematical qualification and retrospective mechanism audit of frozen A2-S6A/A2-S6B development artifacts only; all empirical analyses are retrospective and exploratory. No sealed evaluation, reserve access, new datasets, new supervised training, or historical protocol modification.

## 0. Notation, gauge, and scope

Let \(Z_1\in\mathbb R^d\) and \(Z_2\in\mathbb R^d\) be the two modality feature vectors supplied to the frozen predictors. Feature preprocessing is fitted on outer-training rows only. Let \(m_1,m_2\) be the outer-training feature means and define centered features \(X_1=Z_1-m_1\), \(X_2=Z_2-m_2\), stacked as \(X=[X_1;X_2]\in\mathbb R^{2d}\). In these coordinates the training means are numerically zero (max absolute mean \(\le 4.2\times10^{-16}\) across the frozen representation checks), and the empirical covariance on training rows is \(\Sigma=\frac1n\sum_i X_iX_i^\top\).

For \(K\)-class logits, a bilinear function with centered class gauge is

\[
f_k(z_1,z_2)=b_k+a_{1,k}^\top z_1+a_{2,k}^\top z_2+\sum_{i,j}W_{i,j,k}\,z_{1,i}z_{2,j},
\qquad k=1,\dots,K,
\]

where the vectors \(b\), \(a_{1,k}\), \(a_{2,k}\) and \(W_{:,:,k}\) are centered across classes (their class sum is zero), so adding a class-constant function leaves softmax probabilities unchanged. For binary \(K=2\), the zero-sum two-vector logits are equivalent to a scalar logit difference; the historical A2-S6A binary predictor is represented as one scalar logit in the derivations below. All projections are **restricted additive/product-marginal projections in the supplied PCA feature space**, not unrestricted functional ANOVA decompositions (Lengerich et al., AISTATS 2020) and not a general projection-predictive inference procedure (Catalina et al., AISTATS 2022).

## 1. Effective function classes of historical B, LRTF, and MIF

### 1.1 Historical A2-S6A B

A2-S6A's historical B is a logistic regression on the additive design \([Z_1,Z_2]\) augmented by all pairwise products \(Z_1\otimes Z_2\). Recovered frozen coefficients give exactly

\[
\eta_B(z_1,z_2)=b+a_1^\top z_1+a_2^\top z_2+z_1^\top Wz_2
\]

in the scalar binary case or with per-class \(b_k,a_{1,k},a_{2,k},W_{:,:,k}\) in the multiclass case. It is therefore a full bilinear logistic predictor: linear in each modality block and linear in the tensor product features, with no nonlinear activation. It is nested with the additive logistic model \(a_1^\top z_1+a_2^\top z_2+b\).

### 1.2 A2-S6B official MultiBench LRTF adapter

The frozen LRTF state consists of factors \(F_1,F_2\in\mathbb R^{r\times(d+1)\times H}\), fusion weights \(w^{f}\in\mathbb R^r\), fusion bias \(b^{f}\in\mathbb R^H\), and a linear head \(W^{h}\in\mathbb R^{K\times H}\), \(b^{h}\in\mathbb R^K\). With augmented inputs \(\tilde z_\ell=[1;z_\ell]\), the official forward pass computes

\[
u_{\ell}(z_\ell)=\sum_{p=0}^{d}\tilde z_{\ell,p}F_\ell[r,p,h],
\qquad
\phi_h(z_1,z_2)=\sum_{r=1}^{R} w^f_r\,u_{1,r,h}(z_1)\,u_{2,r,h}(z_2)+b^f_h,
\]

followed by a linear head. Hence its logits are exactly affine plus bilinear:

\[
b_k=b^h_k+\sum_{h=1}^{H}W^h_{k,h}b^f_h
+\sum_{r,h}W^h_{k,h}w^f_r F_1[r,0,h]F_2[r,0,h],
\]

\[
a^{(1)}_{i,k}=\sum_{r,h}W^h_{k,h}w^f_r F_1[r,i+1,h]F_2[r,0,h],
\quad
a^{(2)}_{j,k}=\sum_{r,h}W^h_{k,h}w^f_r F_1[r,0,h]F_2[r,j+1,h],
\]

\[
W_{i,j,k}=\sum_{r,h}W^h_{k,h}w^f_r F_1[r,i+1,h]F_2[r,j+1,h].
\]

The factorized form does not create a nonlinear activation: the factor outputs are multiplied within each \((r,h)\) term, and the head is linear. It is a **factorized bilinear** function class, not a general nonlinear interaction model. Its interaction tensor is represented by \(rH\) factorized rank-one terms per class before class centering; this is a structured/shrunk subset of full bilinear functions of the PCA features.

### 1.3 A2-S6B official MultiBench MIF adapter

The official matrix-mode MIF state consists of \(W\in\mathbb R^{d\times d\times H}\), \(U\in\mathbb R^{d\times H}\), \(V\in\mathbb R^{d\times H}\), \(b\in\mathbb R^H\), followed by a linear head. Its forward feature map is

\[
\phi_h(z_1,z_2)=\sum_{i,j}z_{1,i}z_{2,j}W_{i,j,h}
+\sum_i z_{1,i}U_{i,h}+\sum_j z_{2,j}V_{j,h}+b_h,
\]

and the resulting logits are again affine plus bilinear:

\[
W_{i,j,k}=\sum_{h}W^h_{k,h}W_{i,j,h},\quad
a^{(1)}_{i,k}=\sum_h W^h_{k,h}U_{i,h},\quad
a^{(2)}_{j,k}=\sum_h W^h_{k,h}V_{j,h},
\quad
b_k=b^h_k+\sum_h W^h_{k,h}b_h.
\]

Thus MIF is also exactly bilinear in the supplied PCA features. Its interaction tensor slices lie in the span of the \(H\) learned matrix slices and the linear head, but there is no hidden nonlinearity. Both LRTF and MIF differ fundamentally from ADD (nonlinear additive ReLU MLP branches) and CONCAT (nonlinear ReLU MLP on concatenated features). ADD can represent nonlinear main effects but no cross-modal interaction; CONCAT can represent non-additive nonlinear interactions; LRTF/MIF are restricted affine+bilinear classes.

### 1.4 Qualification verification

Across all 240 eligible A2-S6B bilinear frozen predictors (4 dataset-tasks × 2 dimensions × 5 outer folds × 3 initialization seeds × {LRTF, MIF}), effective-coefficient evaluation reproduces the stored centered original logits with maximum absolute error \(1.77\times10^{-5}\) and maximum per-case RMS error \(7.99\times10^{-7}\) (float32 storage rounding; tolerance \(5\times10^{-4}\) absolute, \(5\times10^{-5}\) RMS). Independent extraction with explicit factor/matrix loops reproduces the effective coefficients to numerical precision, and independent refits reproduce D2 and D3 logits to \(<10^{-12}\) relative to the computed affine forms; parity against stored D2/D3 float32 arrays is \(3.41\times10^{-6}\) and \(2.24\times10^{-6}\), respectively. The 40 historical A2-S6A fold models reproduce stored historical B logits with maximum absolute error \(1.02\times10^{-5}\) (the historical recovery tolerance), D2 parity \(1.21\times10^{-14}\), and D3 parity \(1.95\times10^{-13}\).

## 2. Joint additive projection versus product-marginal projection

### 2.1 Statement

Let \(X=[X_1;X_2]\) have mean zero, empirical covariance \(\Sigma=\mathbb E[XX^\top]\), and interaction component \(h_k(X)=X_1^\top W_{:,:,k}X_2\). Consider

\[
f_k(X)=c_k+A_kX+h_k(X),
\]

where \(c_k+A_kX\) is the additive part and the product-marginal projection at zero reference means is \(P_{\mathrm{product}}(f_k)(X)=c_k+A_kX\) (because independent centered marginal copies kill the bilinear term). Let \(P_{\mathrm{joint}}(f_k)\) be the least-squares additive projection onto \(\mathrm{span}\{1,X_1,\ldots,X_{2d}\}\). Then, per output component,

\[
\boxed{\;P_{\mathrm{joint}}(f_k)(X)-P_{\mathrm{product}}(f_k)(X)
=\mathbb E[h_k]+X^\top\Sigma^{\dagger}\mathbb E[Xh_k].\;}
\]

### 2.2 Proof

Write the joint projection as \(\alpha_k+\gamma_k^\top X\). Minimizing \(\mathbb E[(f_k-\alpha_k-\gamma_k^\top X)^2]\) gives the normal equations

\[
\alpha_k=\mathbb E[f_k]=c_k+\mathbb E[h_k],\qquad
\mathbb E[XX^\top]\gamma_k=\mathbb E[X(f_k-c_k-\mathbb E[h_k])]
=\Sigma A_k^\top+\mathbb E[Xh_k].
\]

For centered \(X\), \(\mathbb E[\gamma_k^\top X]\) etc. give the slope difference \(\gamma_k-A_k\). Because \(v^\top\Sigma v=0\) implies \(v^\top X=0\) almost surely, every null vector of \(\Sigma\) is orthogonal to \(\mathbb E[Xh_k]\); the normal equations are consistent. The minimum-norm slope correction is therefore \(\Sigma^\dagger\mathbb E[Xh_k]\), with \(\Sigma^\dagger\) the Moore-Penrose pseudoinverse. The intercept shift is \(\mathbb E[h_k]\) and the prediction slope correction is \(\Sigma^\dagger\mathbb E[Xh_k]\), yielding the boxed identity.

### 2.3 Assumptions, rank deficiency, and gauge

- \(X\) has finite mean and second moments; in the empirical audit all expectations are training-sample averages.
- \(\Sigma\) may be rank deficient. The proof only uses \(\mathbb E[Xh]\in\mathrm{range}(\Sigma)\); Moore-Penrose inversion gives the minimum-norm solution, and terms in \(\ker(\Sigma)\) are constant on the support and do not affect predictions. The audit verifies the identity on duplicated/rank-deficient synthetic designs.
- Multiclass logits are handled componentwise. Class centering is a linear projection \(C=I-\mathbf 1\mathbf 1^\top/K\) applied to all coefficients and outputs; it commutes with the normal equations. For binary scalar logits the formula is identical.
- The identity concerns the **training joint distribution** and its product-marginal coupling. It does not say that product-marginal EMAP equals the joint projection when reference means differ or when \(X\) is not centered; shifting coordinates transforms intercepts and slopes as stated in the D2 definition.
- If the modalities are independent and centered, \(\mathbb E[X_1h]=\mathbb E[X_1X_1^\top W X_2]=\mathbb E[X_1X_1^\top]W\mathbb E[X_2]=0\) and similarly for \(X_2\), and \(\mathbb E[h]=\operatorname{tr}(W\mathbb E[X_2X_1^\top])=0\). Then \(D3=D2\) for a bilinear function. Dependence plus higher mixed moments produce nonzero corrections.

### 2.4 Intercept and slope components in the retrospective projection definitions

Using outer-training centered coordinates, write

\[
D2(X)=b_c+a_{1,c}^\top X_1+a_{2,c}^\top X_2,
\]
\[
D3(X)=c_3+A_1^\top X_1+A_2^\top X_2.
\]

The frozen retrospective decomposition is

\[
D2\text{-}I(X)=c_3+a_{1,c}^\top X_1+a_{2,c}^\top X_2
\quad\text{(joint intercept only)},
\]

\[
D2\text{-}S(X)=b_c+A_1^\top X_1+A_2^\top X_2
\quad\text{(joint slope only)},
\]

and exactly

\[
D3=D2\text{-}I+D2\text{-}S-D2.
\]

For successive-order loss differences,

\[
\Delta_{12}=\ell(D2\text{-}I)-\ell(D2),\quad
\Delta_{23}=\ell(D3)-\ell(D2\text{-}I),
\]

\[
\Delta_{14}=\ell(D2\text{-}S)-\ell(D2),\quad
\Delta_{43}=\ell(D3)-\ell(D2\text{-}S),
\]

the symmetric two-component attribution used in the audit is

\[
C_{\mathrm{intercept}}=\tfrac12(\Delta_{12}+\Delta_{43}),\qquad
C_{\mathrm{slope}}=\tfrac12(\Delta_{14}+\Delta_{23}),
\]

with \(C_{\mathrm{intercept}}+C_{\mathrm{slope}}=\ell(D3)-\ell(D2)\) per group. The numerical checks give maximum identity error \(7.11\times10^{-15}\) for the projection identity and \(8.67\times10^{-13}\) for the moment formula across all eligible model cases; symmetric attribution sums agree to \(4.44\times10^{-16}\).

### 2.5 Analytic example: interaction hidden on the observed support

For balanced binary \(X_1=X_2\in\{-1,+1\}\), \(h=cX_1X_2=c\) is constant on the support. Centering gives \(\mathbb E[h]=c\) and \(\mathbb E[Xh]=c\mathbb E[X]=0\), so the joint-product difference is the pure intercept \(c\): the product-marginal projection removes a constant interaction that is perfectly representable by an intercept on the observed support. This is the mathematical source of the counterexample below.

## 3. Interaction-diagnostic counterexample and full-support extension

### 3.1 Exact shared-support counterexample

Let \(X_1=X_2\in\{-1,+1\}\) with equal probabilities, and let \(Y\in\{-1,+1\}\) be balanced and independent of \(X\). Suppose the predictor has scalar logit

\[
f(X)=t+c(X_1X_2-1),\qquad t\in\mathbb R,\ c\in\mathbb R.
\]

On the actual support \(X_1X_2=1\), so \(f\equiv t\) and its NLL is fixed at the balanced-label value

\[
\ell(t)=\frac12\log(1+e^{-t})+\frac12\log(1+e^{t})=\log\!\left(2\cosh\frac t2\right).
\]

Under the independent product of the two uniform balanced marginals, the four sign pairs are equally likely. The product-marginal EMAP projection of \(f\) is constant:

\[
P_{\mathrm{product}}(f)(x_1,x_2)=t-c .
\]

(The row mean conditional on \(x_1\) is \(t-c\), because \(X_2'\) is balanced; similarly the second term is \(t-c\); the double mean is \(t-c\).) Therefore the population reliance is

\[
L(c,t)=\mathrm{NLL}(P_{\mathrm{product}}f)-\mathrm{NLL}(f)
=\ell(t-c)-\ell(t).
\]

Since \(\ell(s)=\log(2\cosh(s/2))=|s|/2+O(e^{-|s|})\) as \(|s|\to\infty\),

\[
L(c,t)\longrightarrow +\infty \quad\text{linearly in } |c| \quad (|c|\to\infty)
\]

for every fixed \(t\). Meanwhile the observed-support prediction \(t\) is unchanged. The balanced independent label distribution has constant Bayes predictor \(\logit(1/2)=0\), with NLL \(\log 2\). Thus any fixed \(t\neq0\) gives

\[
U=\mathrm{NLL}(A)-\mathrm{NLL}(f)=\log2-\ell(t)<0
\]

fixed in \(c\), while \(L(c,t)\) exceeds the practical margin \(0.005\) and grows without bound. For \(t=0\), \(f\) itself is Bayes-optimal on the support and \(U=0\), so the strict simultaneous rule \(U<0\) is not met; the unbounded reliance phenomenon still occurs. This demonstrates that product-marginal reliance can be arbitrarily large with fixed observed-support predictions and fixed predictive utility, driven solely by off-support independent coupling mass.

### 3.2 Full-support rare-mismatch extension

Let \(p\in[0,1]\) and set \(X_1\in\{-1,+1\}\) uniformly, \(X_2=X_1\) with probability \(1-p\), and \(X_2=-X_1\) with probability \(p\). Both marginals remain balanced uniform, so the product-marginal projection remains \(P_{\mathrm{product}}(f)=t-c\) for every \(p\). On the actual distribution, \(f=t\) on diagonal pairs (probability \(1-p\)) and \(f=t-2c\) on mismatched pairs (probability \(p\)). Exact population quantities are

\[
L_p(c,t)=(1-p)\big[\ell(t-c)-\ell(t)\big]
+p\big[\ell(t-c)-\ell(t-2c)\big],
\]

\[
U_p(c,t)=\log2-\big[(1-p)\ell(t)+p\ell(t-2c)\big].
\]

As \(c\to+\infty\) with fixed \(t,p\neq\tfrac12\), using \(\ell(s)=s/2+O(e^{-s})\) for negative \(s\),

\[
L_p(c,t)=\frac{1-2p}{2}\,c-(1-p)\!\left(\frac t2+\ell(t)\right)+o(1).
\]

As \(c\to-\infty\), with \(a=-c\),

\[
L_p(c,t)=\frac{1-2p}{2}\,|c|+(1-p)\!\left(\frac t2-\ell(t)\right)+o(1).
\]

Hence:

- **\(0\le p<\tfrac12\):** \(L_p(c,t)\to+\infty\) as \(|c|\to\infty\), with asymptotic slope \((1-2p)/2>0\).
- **\(p>\tfrac12\):** \(L_p(c,t)\to-\infty\): the sign reverses and positive divergence fails.
- **\(p=\tfrac12\) (independent modalities):** the linear divergence cancels; for \(c\to+\infty\),
  \[
  L_{1/2}(c,t)\to-\frac t4-\frac12\ell(t),
  \]
  a finite limit (and for \(c\to-\infty\), the finite limit \(\frac t4-\frac12\ell(t)\)).
- **Predictive utility:** with fixed \(p>0\), \(NLL(f)=(1-p)\ell(t)+p\ell(t-2c)\sim p|c|\to\infty\), so \(U_p(c,t)\to-\infty\). The utility is not fixed once mismatches carry positive mass and \(|c|\to\infty\).
- **Joint rare-mismatch regime:** if \(p=p(c)\to0\), then
  \[
  NLL(f)\to\ell(t)+p(c)c+o(1),\qquad
  L_{p(c)}(c,t)=\frac{c}{2}+o(c)
  \]
  (for \(c\to+\infty\)). Keeping utility finite with \(U\to\log2-\ell(t)-\lambda\) requires \(p(c)c\to\lambda\in[0,\infty)\). Unbounded positive reliance with bounded utility requires \(p(c)<\tfrac12\) eventually and \(c(1-2p(c))\to+\infty\); if \(p(c)c\to\infty\), reliance can still diverge while utility diverges negatively; if \(p(c)\) does not remain below \(\tfrac12\), positive divergence fails.

### 3.3 Verification and limitations

Numerically, with \(t=0.2\), \(p=0\), \(L(c)\) at \(c=0.5,2,10,100,1000\) is \(0.0062,0.3548,4.2019,49.2019,499.2019\), while \(U=-0.0049917\) is fixed. For \(p=0.4,0.5,0.6\) at \(c=1000\), \(L=99.52,-0.3991,-100.32\), matching the asymptotic formulas within \(10^{-13}\); the Monte Carlo check with 200,000 draws at \(p=0.4,c=20\) agrees within sampling error. The extension is a population diagnostic, not an empirical claim about the real development tasks; finite samples, noisy labels, and restricted model classes can smooth the singularity. The full-support extension does not give a free lunch: unbounded positive reliance with fixed utility requires one-tuning the mismatch probability against \(c\), and fixed positive \(p\) necessarily worsens the predictor's own NLL.

## 4. Forward-KL projection of a logistic teacher onto a nested additive student

### 4.1 Setup and first-order conditions

Let the teacher be a multinomial logistic model with features \(\phi(x)\), logits \(f_k(x)=\phi(x)^\top w_{:,k}+b_k\), and probabilities \(p^f(k|x)=\mathrm{softmax}(f(x))_k\). Let the additive student use a nested feature map \(\psi(x)\) (for example additive columns \(1,z_1,z_2\) inside a teacher containing those plus interaction columns) with logits \(g_k(x)=\psi(x)^\top v_{:,k}+c_k\) and probabilities \(p^v(k|x)\). Suppose both are fitted on the same dataset \(i=1,\dots,n\). Use the repository convention of per-feature ridge penalty with unpenalized intercept gauge (or class-centered logits; the equations below are projected onto the centered gauge). Define the teacher objective

\[
\mathcal L_T(w)=\sum_i -\log p^f(y_i|x_i)+\frac12\sum_j \lambda^T_j\|w_{j,:}\|^2,
\]

the forward-KL (cross-entropy to soft teacher targets) student objective

\[
\mathcal L_{\mathrm{KL}}(v)=\sum_i -\sum_k p^f_k(x_i)\log p^v_k(x_i)
+\frac12\sum_j \lambda^K_j\|v_{j,:}\|^2,
\]

and supervised additive retraining

\[
\mathcal L_{\mathrm{sup}}(v)=\sum_i -\log p^v(y_i|x_i)
+\frac12\sum_j \lambda^S_j\|v_{j,:}\|^2.
\]

The teacher first-order condition on the nested student features \(\psi\) is

\[
\underbrace{\sum_i\big(p^f_{ik}(x_i)-y_{ik}\big)\psi_j(x_i)}_{=:S^T_{j,k}}
+\lambda^T_j w^T_{j,k}=0,
\]

so \(S^T_{j,k}=-\lambda^T_j w^T_{j,k}\). The KL and supervised student conditions are

\[
\sum_i\big(p^v_{ik}-p^f_{ik}\big)\psi_j(x_i)+\lambda^K_j v_{j,k}=0,
\qquad
\sum_i\big(p^v_{ik}-y_{ik}\big)\psi_j(x_i)+\lambda^S_j v_{j,k}=0.
\]

Subtracting and using the teacher identity gives the exact coincidence condition

\[
\boxed{\;\lambda^T_j w^T_{j,k}+(\lambda^S_j-\lambda^K_j)v_{j,k}=0
\quad\text{for all nested features }j\text{ and classes }k.\;}
\]

### 4.2 Consequences

1. **Unpenalized teacher on the nested block, same student ridge.** If \(\lambda^T_j=0\) for the nested additive features (penalties on extra teacher interaction columns are allowed) and \(\lambda^S_j=\lambda^K_j\) for all student features, the two stationarity systems are identical. Under strict convexity/identifiability of the student objective (modulo the softmax class-shift gauge), the unique finite-sample forward-KL projection and supervised additive retraining coincide exactly, even when the teacher is misspecified or the sample is finite. This is a score-matching result, not a claim that the teacher is the true conditional distribution.
2. **Ridge-regularized score correction.** If the teacher uses ridge penalty \(\lambda^T_j\neq0\) on nested features, then \(S^T_{j,k}=-\lambda^T_j w^T_{j,k}\neq0\) is a nonzero soft-target score residual. With equal student penalties \(\lambda^S=\lambda^K=\lambda\), comparing the two objectives term by term shows
   \[
   \mathcal L_{\mathrm{sup}}(v)=\mathcal L_{\mathrm{KL}}(v)
   -\sum_{j,k}\lambda^T_j w^T_{j,k}v_{j,k}+\text{constant},
   \]
   because \(\sum_i(p^f-y)\psi=S^T=-\lambda^T w^T\). Equivalently, adding the linear score correction
   \[
   \mathcal L^{\mathrm{corr}}(v)=\mathcal L_{\mathrm{KL}}(v)
   +\sum_{j,k} S^T_{j,k}v_{j,k}
   \]
   restores the supervised optimizer exactly when student penalties match. For different student penalties, the same condition includes the quadratic difference \((\lambda^S_j-\lambda^K_j)v_{j,k}\); the linear score correction must be paired with the penalty difference.
3. **Synthetic verification.** On a finite synthetic sample with a nested linear-logistic teacher, the unpenalized-teacher KL and supervised student parameter differences were below \(10^{-9}\); with a nested teacher ridge, the uncorrected KL and supervised fits differ by \(O(10^{-2})\) and the linear score correction reduces the difference to \(\approx3\times10^{-9}\). The mixed-penalty stationary condition was independently verified.

### 4.3 Why the result does not generally extend

- **Nonlinear students.** A nonlinear additive MLP has logits \(g_\theta(x)\) nonlinear in parameters; its gradients \(\nabla_\theta g_\theta(x)\) depend on the fitted parameter state and are not the fixed nested features \(\psi(x)\) of a linear-logistic exponential family. Teacher score orthogonality on a parent logistic feature map does not imply \(\sum_i(p^f-y)\nabla_\theta g=0\). Synthetic nonlinear additive student fits under KL and supervised objectives differ materially (independent verification control).
- **Nonstationary teachers.** If the teacher was fitted on another sample/distribution, or drifts/updates over time, or is temperature-calibrated independently, then the score identity \(\sum_i(p^f-y)\psi=0\) fails on the current training sample. Forward-KL projection to the stale teacher and supervised retraining to current labels then target different conditional distributions, so the optimizers differ. A synthetic split-sample teacher verification confirms a nonzero current-sample score and different fitted probabilities.
- **Different losses.** Logit-MSE distillation (the historical D4 nonlinear additive logit fit) minimizes \(\sum_i\|g_\theta(x_i)-f(x_i)\|^2\); linear logit least-squares D3 similarly uses squared logit residuals. Neither has the softmax probabilities \(p^v,p^f\) multiplying residuals, and neither equals the forward-KL objective. Synthetic and real data show D3/D4 differ from supervised additive retraining even when additive and teacher spaces are nested.
- **Optimization and finite-sample caveats.** Nonconvex student optimization has initialization dependence and multiple local minima; the exact score coincidence is a property of the population/empirical KKT system in the convex nested logistic case. Model misspecification of the teacher relative to the truth does not break the finite-sample score cancellation when the teacher is the same-sample logistic MLE on a feature map containing the student's features, but it does mean the common solution is a projection onto the additive class, not necessarily the true conditional model.

## 5. Scope, references, and assumptions summary

- **Function classes:** A2-S6A historical B and A2-S6B LRTF/MIF are affine-plus-bilinear in the supplied PCA features; ADD is nonlinear additive; CONCAT is a nonlinear MLP. LRTF/MIF are factorized/bottlenecked bilinear models, not general nonlinear interaction architectures.
- **Projection geometry:** joint additive least-squares differs from product-marginal EMAP exactly by an intercept shift \(\mathbb E[h]\) plus a covariance-weighted mixed-moment slope correction \(\Sigma^\dagger\mathbb E[Xh]\). Rank deficiency is handled by the Moore-Penrose inverse; multiclass class-centering commutes with the identity.
- **Counterexample scope:** the shared-support counterexample demonstrates unbounded product-marginal reliance with fixed observed predictions and utility; full support restores finite predictive utility only under tuned rare-mismatch scaling, and positive divergence fails at the independent boundary \(p=1/2\) or above it.
- **KL/ridge scope:** exact forward-KL/supervised coincidence requires nested logistic features, same-sample teacher stationarity, and explicit score/ridge corrections; it does not establish equivalence for nonlinear students, nonstationary teachers, or logit-MSE distillation.
- **Official/reference anchors:** Hessel & Lee EMAP implementation at commit `b14bed3dbb4b2bba417fa4974f113506e596483c` (`emap.py` SHA-256 `7596430f0e66883bde53310c8c85ca15809abfdaa5e2f99db638248ebc82014e`); MultiBench fusion reference at commit `49f9be224f342de005b7f001281f33df4301eb22` (`common_fusions.py` SHA-256 `f2ac6316a519cb8d2de98db5d3af0180e3899a6480fb948272f08b126ffcd1fb`); Lengerich et al., AISTATS 2020 (PMLR 108:2402–2412); Catalina et al., AISTATS 2022 (PMLR 151:4446–4461).
- **Failed conjectures preserved:** (i) product-marginal EMAP equals joint additive projection for arbitrary dependent modalities — false; (ii) unbounded counterexample reliance persists for all full-support mismatch probabilities with fixed utility — false at/above \(p=1/2\) and unless \(p(c)c\) is controlled; (iii) rank deficiency invalidates the joint-product formula — false under Moore-Penrose inversion; (iv) nested logistic KL equivalence survives teacher ridge without correction, nonlinear students, nonstationarity, or logit-MSE losses — false in general.

All numerical claims in this appendix are verified by the A2-S7A mathematical verification and independent verification receipts.
