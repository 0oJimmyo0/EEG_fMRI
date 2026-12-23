# ACM MM 2027 Paper A — A2-S7B Mathematical Appendix

**Starting commit:** `fef4a64c1cf198f3e583415f1ddefa0ada0eb904` (`codex/acmmm-audit`). **Scope:** synthetic-only controlled mechanism validation of the A2-S7A mixed-moment projection mechanism; CPU only; no real-data experiments, neural training, sealed access, new datasets, installations, or historical modifications.

## 0. Notation and three distinct estimand classes

Let \(X\in\{-1,0,1\}\) and \(Z\in\{-1,+1\}\). For a scalar teacher logit \(f(x,z)\), define binary negative log-likelihood under a true conditional probability \(p(y=1\mid x,z)=\sigma(g(x,z))\) by

\[
\mathrm{NLL}_{P}(f;g)=\mathbb E_{(X,Z)\sim P}\!\left[
p(y=1\mid X,Z)\log(1+e^{-f(X,Z)})
+(1-p(y=1\mid X,Z))\log(1+e^{f(X,Z)})\right].
\]

The appendix keeps three estimand settings separate throughout:

1. **Fixed teacher:** \(f_{\alpha,\beta}(x,z)=\alpha x+\beta xz\) is held fixed; projections \(D2,D2\text{-}I,D2\text{-}S,D3\) are deterministic functions of \(f_{\alpha,\beta}\) and the feature distribution. Utility \(U=\mathrm{NLL}(A^*)-\mathrm{NLL}(f_{\alpha,\beta})\) compares the fixed teacher to the population-optimal additive logistic predictor \(A^*\) for the chosen ground-truth conditional.
2. **Population-optimal predictors:** \(A^*\) is the population logistic MLE on design \([1,X,Z]\); \(B^*\) is the population bilinear logistic MLE on \([1,X,Z,XZ]\). For the ground-truth logits considered here (all in the four-dimensional span), \(B^*\) equals the true ground-truth logit exactly (verified numerically with gradient norm \(\le10^{-13}\)).
3. **Finite-sample fitted learners:** \(\hat A\) and \(\hat B\) are fitted on an i.i.d. training draw using the frozen ridge-logistic objective and train-only CV; projections \(\hat D2,\hat D2\text{-}I,\hat D2\text{-}S,\hat D3\) are estimated from training rows only and then evaluated by exact population risk. Their estimands are not identical to fixed-teacher or population-optimal estimands and are never pooled with them.

## 1. Proposed construction: distribution and moments

For \(|\theta|<1.5\),

\[
P_\theta(x,z)=\frac{1+\theta\left(x^2-\frac23\right)z}{6},\qquad x\in\{-1,0,1\},\ z\in\{-1,+1\}.
\]

### 1.1 Normalization, full support, and fixed marginals

- Six cells each have probability \(P_\theta(x,z)\); summing the perturbation over \(z=\pm1\) gives zero for each \(x\), so \(\sum_{x,z}P_\theta=1\) and \(P(X=x)=1/3\) uniformly.
- Summing \(\sum_x(x^2-\frac23)=1-\frac23+0-\frac23+1-\frac23=0\) gives \(P(Z=z)=1/2\) uniformly.
- For \(x=\pm1\), \(x^2-\frac23=\frac13\), so minimum cell probability is \(\frac{1-|\theta|/3}{6}>0\) for \(|\theta|<1.5\).
- For \(x=0\), \(x^2-\frac23=-\frac23\), so minimum cell probability is \(\frac{1-\frac23|\theta|}{6}>0\) exactly when \(|\theta|<1.5\). At \(|\theta|=1.5\) one cell has probability zero (boundary); for \(|\theta|>1.5\) some cell is negative and the construction is invalid.

Thus for \(|\theta|<1.5\) both marginals are fixed uniform and the joint support is full. In the proposed check \(\theta=1.35\), the minimum cell probability is \((1-\frac23\cdot1.35)/6=0.016666\ldots>0\).

### 1.2 Moments

Using \(X\) symmetric and \(Z\) symmetric:

\[
\mathbb E[XZ]=\frac16\sum_{x,z}xz\left[1+\theta\left(x^2-\frac23\right)z\right]
=\frac{\theta}{18}\sum_{x,z}x\left(x^2-\frac23\right)=0,
\]

\[
\mathbb E[X^2Z]=\frac16\sum_{x,z}x^2 z\left[1+\theta\left(x^2-\frac23\right)z\right]
=\frac{\theta}{6}\sum_{x,z}x^2\left(x^2-\frac23\right)=\frac{2\theta}{9}.
\]

Also \(\mathbb E[X]=\mathbb E[Z]=0\), \(\mathrm{Var}(X)=2/3\), \(\mathrm{Var}(Z)=1\), and \(\mathrm{Cov}(X,Z)=\mathbb E[XZ]=0\). Hence linear correlation is zero while the mixed third moment \(\mathbb E[X^2Z]\) is nonzero.

### 1.3 Product-marginal EMAP and joint additive projection

For \(f=\beta XZ\), the product-marginal EMAP at uniform marginals is

\[
P_{\mathrm{product}}(f)(x,z)
=\mathbb E_{Z'}[f(x,Z')]+\mathbb E_{X'}[f(X',z)]-\mathbb E_{X',Z'\sim\text{product}}[f(X',Z')]=0
\]

because \(\mathbb E X=\mathbb E Z=0\). Hence \(D2\equiv0\). The population least-squares projection onto the additive span \([1,X,Z]\) solves

\[
\begin{bmatrix}1&0&0\\0&2/3&0\\0&0&1\end{bmatrix}
\begin{bmatrix}c_0\\c_X\\c_Z\end{bmatrix}
=
\begin{bmatrix}\mathbb E[f]\\ \mathbb E[Xf]\\ \mathbb E[Zf]\end{bmatrix}
=
\begin{bmatrix}0\\ \beta\mathbb E[X^2Z]\\ \beta\mathbb E[XZ^2]\end{bmatrix}
=
\begin{bmatrix}0\\ \frac{2\beta\theta}{9}\\0\end{bmatrix},
\]

so

\[
D3(x,z)=\frac{\beta\theta}{3}x,\qquad D2\text{-}I=0,\qquad D2\text{-}S=D3,
\]

and \(D3=D2\text{-}I+D2\text{-}S-D2\) unpacks to \(D3=0+D3-0\). This is exactly the A2-S7A identity \(P_{\mathrm{joint}}-P_{\mathrm{product}}=\mathbb E[h]+X^\top\Sigma^\dagger\mathbb E[Xh]\), with \(X,Z\) independent in covariance (\(\Sigma\) diagonal), nonzero mixed third moment, and pure slope correction.

## 2. Exact population NLL, L, U, and G

Let \(A^*=\gamma X\) be the population-optimal additive logistic predictor when ground truth is \(P(Y=1\mid X,Z)=\sigma(\gamma X)\). (We verify the population additive MLE gives intercept \(0\), \(X\) coefficient \(\gamma\), \(Z\) coefficient \(0\); see Section 6 and Task 2 computations.)

Define the binary cross-entropy between \(\sigma(a)\) and logit \(b\):

\[
C(a,b)=\log(1+e^b)-\sigma(a)b.
\]

For a constant logit \(0\), \(\mathrm{NLL}(0)=\log2\). For any \(aX\):

\[
\mathrm{NLL}(aX)=\frac13\log2+\frac23 C(\gamma,a),
\]

because \(X=0\) occurs with probability \(1/3\) and \(X=\pm1\) symmetrically with probability \(2/3\). Hence

\[
\mathrm{NLL}(D3)=\mathrm{NLL}\!\left(\frac{\beta\theta}{3}X\right)
=\frac13\log2+\frac23 C\!\left(\gamma,\frac{\beta\theta}{3}\right),
\qquad
\mathrm{NLL}(A^*)=\frac13\log2+\frac23 C(\gamma,\gamma).
\]

For the fixed teacher \(f=\beta XZ\), the six-cell enumeration gives

\[
\mathrm{NLL}(f)=\frac13\log2
+\frac{3+\theta}{9}C(\gamma,\beta)
+\frac{3-\theta}{9}C(\gamma,-\beta).
\]

Using \(C(\gamma,\beta)+C(\gamma,-\beta)=2\log(2\cosh(\beta/2))\) and
\(C(\gamma,\beta)-C(\gamma,-\beta)=-\beta\tanh(\gamma/2)\), an equivalent form is

\[
\mathrm{NLL}(f)=\frac13\log2+\frac23\log\!\left(2\cosh\frac{\beta}{2}\right)
-\frac{\beta\theta}{9}\tanh\frac{\gamma}{2}.
\]

Therefore, with \(L_P=\mathrm{NLL}(P f)-\mathrm{NLL}(f)\), \(U=\mathrm{NLL}(A^*)-\mathrm{NLL}(f)\), \(G_P=L_P-U=\mathrm{NLL}(P f)-\mathrm{NLL}(A^*)\):

\[
L_{D2}=\log2-\mathrm{NLL}(f)
=-\frac23\log\cosh\frac{\beta}{2}+\frac{\beta\theta}{9}\tanh\frac{\gamma}{2},
\]

\[
L_{D3}=\frac23\left[C\!\left(\gamma,\frac{\beta\theta}{3}\right)
-\log\!\left(2\cosh\frac{\beta}{2}\right)\right]
+\frac{\beta\theta}{9}\tanh\frac{\gamma}{2},
\]

\[
U=\frac23\left[C(\gamma,\gamma)-\log\!\left(2\cosh\frac{\beta}{2}\right)\right]
+\frac{\beta\theta}{9}\tanh\frac{\gamma}{2},
\]

\[
G_{D2}=L_{D2}-U=\frac23\left[\log2-C(\gamma,\gamma)\right],
\qquad
G_{D3}=\frac23\left[C\!\left(\gamma,\frac{\beta\theta}{3}\right)-C(\gamma,\gamma)\right],
\]

\[
\mathrm{NLL}(D3)-\mathrm{NLL}(D2)=\frac23\left[C\!\left(\gamma,\frac{\beta\theta}{3}\right)-\log2\right].
\]

All formulas were checked against exact six-cell enumeration over \(\beta\in\{\pm0.5,\pm1,\pm1.5,\pm2.5\}\), \(\theta\in\{\pm0.5,\pm1,\pm1.35,\pm1.4,0\}\), \(\gamma\in\{0,\pm0.5,\pm1.5,\pm2.5\}\) with max absolute error \(<10^{-12}\); the denominator \(3\) and \(9\) weights reflect the exact cell probabilities \(P(X=\pm1,Z=\pm1)=(3\pm\theta)/9\) and \(P(X=0)=1/3\).

### 2.1 Check at \(\beta=1,\theta=1.35,\gamma=1.5\)

| Quantity | Exact value |
|---|---|
| \(\mathbb E[XZ]\) | \(0\) |
| \(\mathbb E[X^2Z]\) | \(0.3000000000\) |
| D2 logit | \(0\) |
| D3 logit | \(0.45X\) (intercept 0, slope X 0.45, slope Z 0) |
| \(\mathrm{NLL}(f)\) | \(0.6779511757\) |
| \(\mathrm{NLL}(D2)=\log2\) | \(0.6931471806\) |
| \(\mathrm{NLL}(D3)\) | \(0.6146093480\) |
| \(\mathrm{NLL}(A^*)\) | \(0.5477501026\) |
| \(L_{D2}\) | \(+0.0151960049\) |
| \(L_{D3}\) | \(-0.0633418277\) |
| \(U\) | \(-0.1302010730\) |
| \(G_{D2}\) | \(+0.1453970779\) |
| \(G_{D3}\) | \(+0.0668592453\) |
| D3 minus D2 risk | \(-0.0785378326\) |

Thus at the proposed point the fixed teacher \(f=XZ\) is worse than chance (\(L_{D2}>0\)), while its joint additive slope projection \(D3=0.45X\) is better than \(f\) (\(L_{D3}<0\)) and better than D2 (\(D3-D2<0\)). The teacher is also worse than the oracle additive predictor \(A^*\) (\(U<0\)); both projections are worse than \(A^*\) (\(G>0\)). This is a **fixed-teacher** diagnostic sign reversal under full support and zero linear correlation.

## 3. Parameter regions, boundaries, and failed conjectures

### 3.1 Analytic conditions

For \(\beta,\gamma\neq0\), using \(L_{D2}=- \frac23\log\cosh(\beta/2)+\frac{\beta\theta}{9}\tanh(\gamma/2)\):

\[
L_{D2}>0
\iff \frac{\beta\theta}{9}\tanh\frac{\gamma}{2}>\frac23\log\cosh\frac{\beta}{2}.
\]

For \(\beta>0,\gamma>0\), this is the threshold

\[
\theta>\theta_{D2}(\beta,\gamma)
=\frac{6\log\cosh(\beta/2)}{\beta\tanh(\gamma/2)}.
\]

For \(\beta\theta<0\) the sign reverses; \(\theta=0\) gives \(L_{D2}\le0\) (strict negative for \(\beta\neq0\)). The condition \(L_{D3}<0\) is exactly

\[
C\!\left(\gamma,\frac{\beta\theta}{3}\right)
<
\frac32\log\!\left(2\cosh\frac{\beta}{2}\right)
-\frac{\beta\theta}{6}\tanh\frac{\gamma}{2}.
\]

Both quantities depend on \((\beta,\gamma)\) and the product \(\beta\theta\); flipping the signs of both \(\beta\) and \(\theta\) leaves \(L_{D2},L_{D3}\) unchanged. A numerical scan over \(\beta\in[-3,3]\) (61 points), \(\theta\in(-1.5,1.5)\) (75 points), \(\gamma\in[-3,3]\) (37 points) gave 169,275 combinations: 15,552 strict \(L_{D2}>0,L_{D3}<0\) reversals, of which 9,332 met the \(\pm0.005\)-nat practical threshold; zero combinations showed the opposite direction \(L_{D2}<0,L_{D3}>0\). This scan is descriptive parameter characterization, not an inferential test.

### 3.2 Boundary cases

- \(\theta=0\): \(f=\beta XZ\) is independent of the truth \(\gamma X\) and has risk worse than \(0\) for \(\beta\neq0\); \(D3=0=D2\), so no reversal.
- \(\beta=0\): \(f\equiv0=D2=D3\); \(L=0\), no reversal.
- \(\gamma=0\): labels are balanced independent of features; \(L_{D2}=-2/3\log\cosh(\beta/2)<0\) for \(\beta\neq0\); \(D3\) can be worse or equal, no positive \(L_{D2}\) reversal.
- \(\theta<0\): at \(|\theta|<1.5\), \(L_{D2}\) may be negative even when \(|\theta|\) is large; sign reversal requires \(\beta\theta>0\) (or appropriate \(\gamma\) sign) and sufficient magnitude.
- \(|\theta|\to1.5\): a cell probability approaches zero; at \(|\theta|>1.5\) probabilities become negative, so the construction ceases to be a valid full-support distribution. The boundary itself is not included in the frozen full-support protocol.

### 3.3 Failed conjectures

1. **Zero covariance implies no projection discrepancy or sign reversal.** False: \(\mathbb E[XZ]=0\) and fixed marginals/full support still allow \(\mathbb E[X^2Z]\neq0\), giving nonzero joint slope and the sign reversal above.
2. **The mixed-moment construction reverses diagnostics for all parameter choices.** False: reversal depends on \(\beta\theta\) sign, magnitude threshold, and \(\gamma\); independent, intercept-only covariance, \(\theta=0\), \(\beta=0\), negative-\(\theta\), and many finite-parameter cases fail.
3. **Joint linear projection \(D3\) equals supervised additive retraining \(A^*\), or dominates both \(f\) and \(D2\).** False: \(D3\) is logistic-logit least-squares, not NLL minimization; at the proposed point \(\mathrm{NLL}(D3)=0.6146>\mathrm{NLL}(A^*)=0.5478\), and regions exist where \(L_{D3}>0\) (D3 worse than the fixed teacher) or worse than D2.
4. **Zero correlation and full support make population-optimal bilinear learners inherit the fixed-teacher reversal.** False in our Task 2 exact grid: \(B^*\) equals the true logit in the four-dimensional basis; no reversal occurs for any of the 96 population-optimal distribution×truth combinations. The reversal arises for a misspecified fixed teacher, not for an oracle bilinear learner; finite-sample fitted learners are distinct again (Section 6).

## 4. Generalized distribution family for controlled population experiments

The Task 2 grid generalizes the construction to

\[
P_{a,b}(x,z)=\frac{1+z\left(a x+b(x^2-\frac23)\right)}{6},
\]

with fixed uniform marginals and full support when \(|a|+|b|/3<1\) and \(|2b/3|<1\). Then

\[
\mathbb E[XZ]=\frac{2a}{3},\qquad \mathbb E[X^2Z]=\frac{2b}{9},\qquad
\Sigma=\begin{bmatrix}2/3&2a/3\\2a/3&1\end{bmatrix}.
\]

The 16-point population grid uses \(a\in\{-0.5,0,0.5\}\), \(b\in\{-1.2,-0.6,0,0.6,1.2\}\), plus the proposed \((0,1.35)\), yielding independent (\(a=b=0\)), intercept-only/covariance-only (\(b=0,a\neq0\)), slope-only/mixed-third-moment (\(a=0,b\neq0\)), and combined categories. For the fixed teacher \(f_{\alpha,\beta}=\alpha X+\beta XZ\), product-marginal \(D2=\alpha X\) (the \(XZ\) term averages to zero under uniform independent marginals), while joint \(D3\) is the weighted least-squares projection onto \([1,X,Z]\) under \(P_{a,b}\). This separates covariance (\(a\)) from mixed-third-moment (\(b\)) effects and separates intercept shifts from slope corrections exactly.

Ground-truth logits in the population grid are additive (\(g=\gamma X\) with \(\gamma\in\{0,0.75,1.5\}\)), pure interaction (\(g=1.0XZ\)), or mixed (\(g=1.5X\pm0.8XZ\)). Fixed teachers use \(\alpha\in\{0,0.75,1.5\}\), \(\beta\in\{-1,-0.5,0,0.5,1\}\). In this basis all ground-truth logits lie in the bilinear span; hence \(B^*=g^*\) exactly, and the population-optimal additive \(A^*\) is a distinct comparator. Exact enumeration over all six cells and exact weighted least squares avoid Monte Carlo error in Task 2.

## 5. Population experiment outcomes and distinctions

Task 2 fixed-teacher grid (16 distributions × 6 truths × 15 teachers = 1,440 rows):
- 68 strict reversals (\(L_{D2}>0,L_{D3}<0\)) and 43 practical reversals. All occurred for negative teacher utility \(U<0\) (\(68/1,262\) negative-utility rows), additive ground truth (\(68/720\)), and misspecified teachers (\(68/1,376\)); 0 occurred for neutral or positive fixed-teacher utility, for interaction/mixed ground truth, for correctly specified teachers, for independent distributions, or for intercept-only/covariance-only distributions.
- By distribution category: independent 0/90; intercept-only/covariance-only 0/180; slope-only/mixed-third-moment 28/450; combined 40/720.
- Population-optimal \(B^*\) rows (96): 0 strict or practical reversals; additive truth gives exact neutral \(L=0,U=0\), while interaction/mixed truth gives positive oracle interaction utility \(U=\mathrm{NLL}(A^*)-\mathrm{NLL}(B^*)>0\), and D3 differs only slightly in risk from D2 with no sign reversal under the frozen rule.
- For fixed teacher \(\alpha=0,\beta=1\) with additive truth \(\gamma=1.5\), moving across \((a,b)\) shows reversal appearing only once \(b\) is sufficiently positive (with \(a\) not rescuing negative \(b\)); negative \(b\) yields negative \(L_{D2}\). This confirms the mixed-third-moment slope mechanism rather than linear covariance alone.

## 6. Finite-sample estimands and method

Task 3 freezes 12 conditions: 4 feature distributions (`indep` (0,0), `cov` (0.5,0), `mixed` (0,1.35), `combined` (0.5,1.2)) × 3 ground truths (`add_g1.5`, pure interaction `int_pure_g1.0`, mixed `mixed_g1.5_d0.8`), sample sizes \(n\in\{32,128,512,2048\}\), and 500 independent draws per condition×n (frozen after blind timing pilot projected 0.674 CPU-hours for 500 draws; pilot computed no outcome metrics). For each draw:

1. Generate \(n\) i.i.d. \((X,Z)\sim P_{a,b}\), then \(Y\sim\mathrm{Bernoulli}(\sigma(g_{\text{true}}(X,Z)))\), with deterministic seed `default_rng([20261223, condition_index, n, draw_index])`.
2. Fit additive logistic on \([1,X,Z]\) and bilinear logistic on \([1,X,Z,XZ]\) with the repository ridge objective
   \[
   \sum_i\left[\log(1+e^{\eta_i})-y_i\eta_i\right]+\frac{\lambda}{2}\sum_{j\ge1}\theta_j^2
   \]
   (intercept unpenalized), lambda grid \(\{0.01,0.1,1,10\}\), 3-fold train-only CV with deterministic folds \(i\bmod3\), selected by minimum mean validation NLL, ties to smaller lambda, then refit on all \(n\) rows. A deterministic damped Newton solver reaches gradient tolerance \(10^{-9}\) (an initial failed solver run exposed a float64 objective plateaus at gradient \(\sim10^{-6}\), root-caused and corrected by accepting full Newton steps only when gradient strictly decreases at negligible objective change; all final gradients \(\le1.0\times10^{-9}\)).
3. Estimate training-only projections of the fitted bilinear logits:
   \[
   \hat D2(x,z)=\hat b_c+\hat a_{X,c}(x-\bar x)+\hat a_{Z,c}(z-\bar z),
   \]
   with \(\hat b_c=\hat b+\hat a_X\bar x+\hat a_Z\bar z+\hat W\bar x\bar z\), \(\hat a_{X,c}=\hat a_X+\hat W\bar z\), \(\hat a_{Z,c}=\hat a_Z+\hat W\bar x\); \(\hat D3\) is OLS on \([1,x-\bar x,z-\bar z]\); \(\hat D2\text{-}I/\hat D2\text{-}S\) replace intercept/slope blocks exactly as in A2-S7A.
4. Evaluate exact population risk of each fitted/projected logit under \(P_{a,b}\) and true \(g_{\text{true}}\); define \(\hat L_{D2}=R(\hat D2)-R(\hat B)\), \(\hat L_{D3}=R(\hat D3)-R(\hat B)\), \(\hat U=R(\hat A)-R(\hat B)\), \(\hat G_P=\hat L_P-\hat U\), and \(\hat\Delta_{3,2}=R(\hat D3)-R(\hat D2)\). Strict reversal indicator is \(\hat L_{D2}>0,\hat L_{D3}<0\); practical reversal additionally requires \(\hat L_{D2}\ge0.005,\hat L_{D3}\le-0.005\).
5. Training-only moment features for out-of-sample prediction: \(\hat E[h]=\overline{\hat W XZ}\), components of \(\hat\Sigma^\dagger\widehat{\mathbb E[[X,Z]h]}\), \(\hat{\mathrm{Cov}}(X,Z)\), \(\widehat{\mathbb E}[X^2Z]\), and training logit RMS \(\sqrt{\overline{(\hat D3-\hat D2)^2}}\). Deterministic half-split of the 500 draws fits OLS on the first 250 and evaluates \(R^2\), MAE, Pearson/Spearman on the remaining 250 for targets \(\hat\Delta_{3,2}\) (risk discrepancy) and population logit RMS of \(\hat D3-\hat D2\) (logit discrepancy).
6. Multiplicity: primary family of 6 endpoints ×12 conditions×4 n =288 paired t intervals with Bonferroni-adjusted 95% CIs; strict and practical reversal frequencies each use 48 exact Clopper-Pearson intervals with Bonferroni adjustment; fixed-teacher auxiliary family uses 5 endpoints ×2 conditions×4 n=40 paired t intervals. Secondary metrics are descriptive with unadjusted intervals.

An auxiliary **fixed-teacher** track reuses the generated training features for the proposed distribution/truth and independent control, holds \(f=XZ\) fixed, uses the same training-only projection estimators, and compares to the fixed population-optimal additive \(A^*\); it is explicitly not pooled with the fitted-learner track.

## 7. Interpretation boundaries and references

- The construction establishes only a **synthetic, full-support, fixed-marginal, zero-linear-correlation mechanism** by which a mixed third moment induces a joint additive slope that can reverse diagnostic reliance signs relative to product-marginal EMAP. It does not assert that real modalities satisfy this discrete construction, nor that product-marginal EMAP, joint LS logit projection, or logistic supervised retraining are interchangeable.
- In Task 2, fixed-teacher reversals require teacher misspecification and negative utility; population-optimal \(B^*\) shows none. In Task 3, finite-sample fitted learners show near-zero mean reliance differences at large \(n\) in the proposed learner condition, persistent strict-sign reversal frequency around 0.30 due to projection-estimation noise (practical reversal vanishes at n≥512), whereas the fixed-teacher auxiliary track increasingly recovers the population reversal (practical frequency 0.556 at n=32 to 0.988 at n=2048). Logit-discrepancy prediction by moment features is near-perfect out of sample (\(R^2\approx0.98\)-1.00), while predictive-risk-discrepancy prediction is poor/unstable, confirming that logit geometry and risk geometry must be distinguished.
- References: Hessel & Lee, EMAP_EMNLP2020, commit `b14bed3dbb4b2bba417fa4974f113506e596483c` (`emap.py` SHA-256 `7596430f0e66883bde53310c8c85ca15809abfdaa5e2f99db638248ebc82014e`); Lengerich et al., AISTATS 2020, PMLR 108:2402–2412 (`https://proceedings.mlr.press/v108/lengerich20a.html`); A2-S7A mathematical appendix and report for the joint/product projection identity. No claim of unverified novelty is made.
