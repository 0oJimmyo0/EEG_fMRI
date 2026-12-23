# ICME-R12B — Analytical Mechanism: Conditional Out-of-Sample Ridge Prediction Energy

**Stage:** ICME-R12B (analytical derivation and independent numerical fixtures).
**Date:** 2026-12-23. **Scope:** exact finite-sample algebra for the frozen standardized, intercept-inclusive Ridge readout; no participant data accessed for derivations. Numerical verification: `r12_derive_verify.py` → `R12B_DERIVATION_VERIFICATION.json` (**PASS, 35/35 checks, 0 failures**).

## 1. Frozen readout and notation

Let $X\in\mathbb{R}^{n\times p}$ be the allocated training design (rows are allocated frames from the selected training participants; $n=360$ for all B360 outer allocations and $n=240$ for inner folds in the frozen 3-fold design). Let $Y\in\mathbb{R}^{n\times q}$ be training targets ($q=64$ ROIs in the project). The production readout performs, using only training data:

1. **Column standardization** (ddof $=0$): $\hat\mu_j=n^{-1}\sum_i X_{ij}$, $\hat s_j=(n^{-1}\sum_i(X_{ij}-\hat\mu_j)^2)^{1/2}$ (zero-variance columns set $\hat s_j=1$), and $Z_{ij}=(X_{ij}-\hat\mu_j)/\hat s_j$.
2. **Intercept-inclusive centering:** $\bar z=n^{-1}\sum_i Z_i$; $Z_c=Z-\mathbf 1_n\bar z^T$; $\bar y=n^{-1}\sum_i Y_i$; $Y_c=Y-\mathbf 1_n\bar y^T$.
3. **SVD of centered standardized design:** $Z_c=U S V^T$, singular values $s_i\ge 0$. The rank is $r=\#\{i:s_i>0\}$.
4. **Ridge fit:** objective penalty is on the standardized-centered coefficients with $\lambda=\alpha_{\text{actual}}=\alpha_{\text{norm}}n$ (production `alpha_actual = alpha_normalized * n_fit`). With intercept left unpenalized,
   $$\hat W_\lambda=(Z_c^TZ_c+\lambda I_p)^{-1}Z_c^TY_c=V\,\operatorname{diag}\!\left(\frac{s_i}{s_i^2+\lambda}\right)U^TY_c,\qquad \hat b_\lambda=\bar y-\bar z^T\hat W_\lambda .$$
5. **Evaluation prediction:** for evaluation features $X^{(e)}\in\mathbb{R}^{m\times p}$, standardize with **training** $\hat\mu,\hat s$, center by the **training** design mean $\bar z$, and predict
   $$\tilde Z^{(e)}=\frac{X^{(e)}-\mathbf 1_m\hat\mu^T}{\hat s^T}-\mathbf 1_m\bar z^T,\qquad \hat P=\mathbf 1_m\bar y^T+\tilde Z^{(e)}\hat W_\lambda .$$

Define the training smoother/hat matrix and the cross-map:
$$H_\lambda=Z_c\,(Z_c^TZ_c+\lambda I_p)^{-1}Z_c^T,\qquad d_{\mathrm{eff}}(\lambda)=\operatorname{tr}(H_\lambda)=\sum_i\frac{s_i^2}{s_i^2+\lambda},$$
$$M_\lambda=\tilde Z^{(e)}(Z_c^TZ_c+\lambda I_p)^{-1}Z_c^T,\qquad
L_\lambda=\mathbf 1_m w^T+M_\lambda,\quad w=\frac1n\mathbf 1_n .$$

Because $Z_c^T\mathbf 1_n=0$, $M_\lambda\mathbf 1_n=0$ and $M_\lambda w=0$; and $L_\lambda\mathbf 1_n=\mathbf 1_m$. Thus
$$\hat P=L_\lambda Y.$$
Equivalently, with $T_e=\tilde Z^{(e)}V$ ($m\times r$),
$$M_\lambda=T_e\operatorname{diag}\!\left(\frac{s_i}{s_i^2+\lambda}\right)U^T,\qquad
\|M_\lambda\|_F^2=\sum_{i=1}^r \|T_e(:,i)\|^2\frac{s_i^2}{(s_i^2+\lambda)^2}.$$

## 2. Conditional null prediction energy

Let the target matrix have training-row covariance $\Sigma_r=\operatorname{Cov}(Y_{:,r})$ for ROI $r$ and constant training mean $\mathbb E[Y_{:,r}]=\mu_r\mathbf 1_n$. (The evaluation data may be generated independently from the same or a different target distribution; the prediction depends only on training $Y$.) Let $V_r>0$ be the fixed ROI common-reference variance used by the project metric, and define the weighted prediction-energy statistic
$$\mathcal E(\hat P)=\frac{1}{mq}\sum_{j=1}^m\sum_{r=1}^q\frac{\hat P_{jr}^2}{V_r}.$$

**Proposition 1 (general conditional null energy).** For fixed training/evaluation designs $X,X^{(e)}$ and fixed penalty $\lambda$ (or any target-independent choice of $\lambda$),
$$\mathbb E_{Y}\!\left[\mathcal E(\hat P)\mid X,X^{(e)},\lambda\right]
=\frac{1}{q}\sum_{r=1}^q\frac{1}{V_r}\left[\mu_r^2+\frac{1}{m}\operatorname{tr}\!\left(L_\lambda\Sigma_r L_\lambda^T\right)\right].$$
In particular the expected prediction is $\mathbb E[\hat P_{:,r}]=\mu_r\mathbf 1_m$ (intercept recovers the training mean), and the centered prediction covariance is $L_\lambda\Sigma_r L_\lambda^T$.

*Proof.* $\hat P_{:,r}=L_\lambda Y_{:,r}$; $\mathbb E[Y_{:,r}]=\mu_r\mathbf1_n$ and $L_\lambda\mathbf1_n=\mathbf1_m$, so $\mathbb E[\hat P_{:,r}]=\mu_r\mathbf1_m$. Hence $\mathbb E[\hat P_{:,r}\hat P_{:,r}^T]=\mu_r^2\mathbf1_m\mathbf1_m^T+L_\lambda\Sigma_rL_\lambda^T$. Averaging diagonal entries over $m$ and ROIs with weights $1/V_r$ gives the result. ∎

**Corollary (independent rows / i.i.d. null).** If rows are uncorrelated with per-ROI variance $\sigma_r^2$ ($\Sigma_r=\sigma_r^2I_n$) and $\mu_r=0$, then
$$\mathbb E[\mathcal E\mid X,X^{(e)},\lambda]
=\frac{1}{q}\sum_{r=1}^q\frac{\sigma_r^2}{V_r}\left[\frac1n+\frac{1}{m}\|M_\lambda\|_F^2\right]
=\frac{1}{q}\sum_{r=1}^q\frac{\sigma_r^2}{V_r}\left[\frac1n+\frac1m\sum_i\|T_e(:,i)\|^2\frac{s_i^2}{(s_i^2+\lambda)^2}\right].$$
The first term $1/n$ is the unavoidable target-mean/intercept contribution; it is absent from the centered design only if the intercept is omitted or target mean known to be zero. If $\sigma_r^2=V_r$ (null targets calibrated to the common-reference variance), the weights cancel and
$$\mathbb E[\mathcal E]=\frac1n+\frac1m\|M_\lambda\|_F^2.$$

**Corollary (random-X matched spectrum).** If evaluation features are drawn independently from the same population covariance and the empirical covariance equals the training population covariance ($\mathbb E[Z^{(e)T}_c Z^{(e)}_c]/m\approx Z_c^TZ_c/n$), then
$$\mathbb E_{Y,X^{(e)}}[\mathcal E]\approx\sigma^2\left[\frac1n+\frac{d_2(\lambda)}{n}\right],\quad
d_2(\lambda)=\sum_i\left(\frac{s_i^2}{s_i^2+\lambda}\right)^2 .$$
Thus in the idealized random-X matched-spectrum case, energy is controlled by **$d_2$** (squared ridge shrinkages), not by $d_{\mathrm{eff}}=\sum_i s_i^2/(s_i^2+\lambda)$ alone.

**Corollary (temporally correlated null targets).** Let training rows be partitioned into participant blocks of lengths $b_1,\dots,b_B$ (for example N3: three blocks of 120 frames; N9: nine blocks of 40 frames), with block-diagonal ROI covariance $\Sigma_r=\sigma_r^2\operatorname{blockdiag}(R_r^{(1)},\dots,R_r^{(B)})$. Then
$$\mathbb E[\mathcal E\mid X,X^{(e)},\lambda]
=\frac{1}{q}\sum_{r=1}^q\frac{\sigma_r^2}{V_r\,m}\sum_{b=1}^B\operatorname{tr}\!\left(L_{\lambda,b}R_r^{(b)}L_{\lambda,b}^T\right),$$
where $L_{\lambda,b}$ is the $m\times b_b$ column block of $L_\lambda$. For stationary AR(1) within blocks, $R_{tt'}=\phi^{|t-t'|}$; the ratio to the i.i.d. formula is **not a universal constant**: it depends on the alignment of the prediction operator with the correlated block directions, and is generally larger for low-frequency/smooth predictions and can be smaller for alternating predictions. Temporal correlation also changes $Z_c^TZ_c$ when features themselves are autocorrelated, and changes the validation variance/effective sample size of inner folds.

**Intercept/normalization note.** Under production standardization, $Z_c$ columns have unit sample standard deviation by construction, so eigenvalues of $Z_c^TZ_c$ are not the raw physical variances. A fixed **normalized** penalty $\alpha_{\text{norm}}$ sets $\lambda=\alpha_{\text{norm}}n$; since feature standardization and dimension determine the singular spectrum, the same $\alpha_{\text{norm}}$ yields different $(d_{\mathrm{eff}},d_2)$ across representations/dimensions. A fixed-$\lambda$ physical penalty and a fixed-normalized penalty are distinct; both are target-independent once features are fixed. The intercept adds exactly $1/n$ to the i.i.d. null energy per unit target variance and does not remove the spectrum dependence.

## 3. Null alignment and the observed G/I/Arm contrasts

For the project metric,
$$\operatorname{NMSE}_r=\operatorname{ZeroNMSE}+\mathcal E_r+\mathcal A_r,\qquad
\mathcal A_r=-\frac{2}{mq}\sum_{j=1}^m\sum_{r'=1}^q\frac{Y^{(e)}_{jr'}\hat P_{jr'}}{V_{r'}},$$
with exact algebraic closure $\operatorname{NMSE}_r=\operatorname{ZeroNMSE}+\mathcal E_r+\mathcal A_r$. Conditional on the fitted model $L_\lambda$ and evaluation targets with conditional means $\mu^{(e)}_{jr'}$ (independent of training if evaluation participants are disjoint),
$$\mathbb E[\mathcal A_r\mid X,X^{(e)},Y_{\text{train}},\lambda]
=-\frac{2}{mq}\sum_{j,r'}\frac{\mu^{(e)}_{jr'}\hat P_{jr'}}{V_{r'}} .$$
If evaluation targets are zero-mean and independent of training, $\mathbb E[\mathcal A_r]=0$; if evaluation means are constant and nonzero, alignment includes a deterministic intercept-mean term. If training and evaluation share rows/participants with correlated targets, an additional cross-covariance term $\operatorname{Cov}(Y^{(e)},\hat P)$ enters; in R10/R11 outer evaluation participants are disjoint, so this term vanishes there, while inner CV uses participant-disjoint folds.

Let $N3$ and $N9$ denote the two allocations (same evaluation participants/targets and $V$). Then for representation $r$:
$$G_r=\operatorname{NMSE}_r(N3)-\operatorname{NMSE}_r(N9)
=\underbrace{\mathcal E_r(N3)-\mathcal E_r(N9)}_{\Delta\mathcal E_r\ \text{(null energy gain)}}
+\underbrace{\mathcal A_r(N3)-\mathcal A_r(N9)}_{\Delta\mathcal A_r\ \text{(target alignment)}} .$$
Under a null target with zero-mean independent evaluation noise,
$$\mathbb E[G_r]=\mathbb E[\Delta\mathcal E_r]\quad(\text{for both fixed and adaptive readouts, with adaptive expectation over }\hat\lambda(Y)).$$
For a reference representation ref,
$$I_{r,\text{ref}}=G_r-G_{\text{ref}}
=\big[\Delta\mathcal E_r-\Delta\mathcal E_{\text{ref}}\big]
+\big[\Delta\mathcal A_r-\Delta\mathcal A_{\text{ref}}\big].$$
Consequently, even with **no target signal**, a representation-dependent allocation interaction $I\ne0$ arises whenever the readout produces allocation-dependent prediction energy differences that differ across feature geometries. The Arm A−C difference at the same allocation is
$$\operatorname{NMSE}_{r,a}(A)-\operatorname{NMSE}_{r,a}(C)
=\big[\mathcal E_{r,a}(A)-\mathcal E_{r,a}(C)\big]
+\big[\mathcal A_{r,a}(A)-\mathcal A_{r,a}(C)\big];$$
for zero-mean independent targets its expectation is the readout-induced energy difference. R11's observed decomposition (Arm A interaction energy-dominated; Arm A−C energy +0.01034) is therefore the empirical footprint this derivation predicts.

## 4. Fixed penalties versus data-dependent CV selection

- **Fixed normalized penalty:** $\lambda=\alpha_{\text{norm}}n$, chosen without $Y$. Given $X,X^{(e)}$, the null energy is given by Proposition 1; $d_{\mathrm{eff}}$ and $d_2$ vary with the representation spectrum and standardization.
- **Matched effective df (Arm C):** $\lambda$ is chosen by bisection on the fitting-partition singular values so that $d_{\mathrm{eff}}(\lambda)=\rho n$. This is still target-independent given $X$, but it constrains only one scalar. It does **not** constrain $d_2$, the train/eval cross-map $M_\lambda$, the feature-shift covariance, or temporal covariance alignment.
- **Adaptive CV Ridge (Arm A):** $\hat\lambda=\arg\min_{\lambda\in\Lambda}\bar S_{\text{CV}}(\lambda;Y)$ with inner participant-grouped 3-fold validation. Under a null, for a validation fold $f$ with fit state and validation target $Y_f^{val}$,
  $$\mathbb E_{Y^{val}}\!\left[S_f(\lambda)\mid Y_{\text{fit}},X\right]
  =\text{scaled zero-target error}+\text{prediction energy}+O(\text{fold/var-in terms}),$$
  where the production inner score also divides by the fit-fold target variance $\operatorname{var}_{\text{in}}$, itself random. The empirical curve satisfies $\bar S_{\text{CV}}(\lambda)=\mathbb E[\bar S_{\text{CV}}(\lambda)\mid X]+\epsilon_\lambda(Y)$ with selection noise $\epsilon_\lambda$ correlated across $\lambda$. Minimizing the noisy curve generally yields
  $$\mathbb E\!\left[\mathcal E(\hat\lambda)\right]\ne \mathcal E(\lambda^\star),\qquad
  \lambda^\star\in\arg\min_\lambda \mathbb E[\mathcal E(\lambda)],$$
  because selection favors weak positive alignments with validation noise (winner's curse). The selection distribution depends on fold clustering: N3 has 3 participants per allocation, so each inner validation fold contains 1 participant $\times$ 120 frames; N9 has 9 participants, so each validation fold contains 3 participants $\times$ 40 frames. Under temporal target correlation the effective number of independent validation units and the noise cross-correlation across $\lambda$ differ between N3 and N9 and across feature spectra. Therefore adaptive selection creates representation- and allocation-dependent energy even when the target has no signal, and its expectation is not obtained by plugging $\mathbb E[\hat\lambda]$ into the fixed-$\lambda$ formula.

Numerical fixture (R12B verification): with a small participant-grouped design and i.i.d. null targets, CV-selected mean energy was **0.0643** (MC SE 0.0014) versus the best fixed-alpha energy **0.0452**—a positive selection-energy excess of **+0.0191**, with selection counts spread across alphas (`{0.01:1, 0.1:15, 1.0:492, 10.0:3492}`). This is a finite-sample counterexample to "selecting the CV-best penalty attains the best fixed-penalty energy".

## 5. Exact matched-effective-df counterexamples

**Counterexample 1 (same df, different energy).** Let $\lambda=1$ and consider two centered standardized design spectra (singular-value squared sets) with equal $d_{\mathrm{eff}}$:
$$S_A^2=(1,1):\quad x_A=(0.5,0.5),\quad d_{\mathrm{eff}}=1,\quad d_2=0.5,$$
$$S_B^2=(49,\,19/981,\,1/999):\quad x_B=(0.98,0.019,0.001),\quad d_{\mathrm{eff}}=1,\quad d_2\approx0.96076 .$$
Under the matched random-X formula with $n=100$, the total null energy per unit variance is $K_A=0.01+0.5/100=0.015$ versus $K_B=0.01+0.96076/100=0.019608$, a **+30.7%** energy difference at identical $d_{\mathrm{eff}}=1$. The verification fixture confirms the exact arithmetic (`R12B_DERIVATION_VERIFICATION.json`, `matched_df_counterexample`).

**Counterexample 2 (same train spectrum and df, different eval covariance).** Keep spectrum $S_B^2$ and $\lambda=1$, but let evaluation feature covariance be concentrated on the first vs the third train singular direction. The centered energy coefficient is $s_i^2/(s_i^2+\lambda)^2$ times the evaluation variance along direction $i$: $0.0196$ for direction 1 versus $0.000999$ for direction 3, a **19.6×** difference with identical $d_{\mathrm{eff}}$, identical training $X$, and identical penalty. Participant-specific feature shifts or allocation-dependent participant composition change exactly this eval/train covariance alignment.

**Counterexample 3 (fixed normalized penalty across dimensions).** For standardized isotropic features with $n=50$, a fixed normalized penalty $\alpha_{\text{norm}}=1$ gives different achieved df at $p=60$ vs $p=200$ (fixture values in JSON), whereas fixed-df bisection gives the same target df (within $10^{-7}$) at both dimensions while its realized null energy (through $d_2$, eval covariance and temporal correlation) still differs. Thus neither fixed normalized penalty nor matched $d_{\mathrm{eff}}$ alone guarantees matched prediction energy.

## 6. Implications for a principled train-only diagnostic and complexity control

The derivation identifies the target quantity to monitor: for a candidate penalty $\lambda$ and a fixed design, the **conditional null prediction energy** factor
$$K(\lambda)=\frac1n+\frac1m\|M_\lambda\|_F^2 \quad(\text{i.i.d. unit-variance target proxy}),$$
or its ROI/temporal-covariance-weighted generalization. A train-only implementation can estimate the cross-participant transfer term using inner participant-disjoint folds (held-out training participants' features only; no evaluation targets, no evaluation features required):
$$\widehat G_{\text{train}}(\alpha_{\text{norm}})
=\frac13\sum_{f=1}^3\frac{1}{n_{val,f}}\|T_{val,f}\operatorname{diag}\!\left(\frac{s_f}{s_f^2+\alpha_{\text{norm}}n_{fit,f}}\right)U_f^T\|_F^2,$$
and $\widehat K_{\text{train}}(\alpha_{\text{norm}})=1/n_{\text{outer}}+\widehat G_{\text{train}}(\alpha_{\text{norm}})$. Because $s_f^2/(s_f^2+\lambda)^2$ decreases monotonically in $\lambda$ for each direction, $\widehat G_{\text{train}}$ is monotone decreasing in $\alpha_{\text{norm}}$ and a unique calibration root exists. The **null-energy-calibrated Ridge control** chooses $\alpha_{\text{norm}}$ so that
$$\widehat G_{\text{train}}(\alpha_{\text{norm}})=G_0(\rho_0):=\rho_0^2\frac{n_{\text{outer}}}{n_{\text{outer}}-1},$$
the isotropic-design centered energy at nominal effective df $\rho_0 n_{\text{outer}}$ (primary $\rho_0=0.05$, sensitivity grid $\{0.01,0.05,0.10,0.25\}$ frozen before execution). This matches predicted null energy across representations/allocations by construction while keeping a strictly positive energy budget (unless $G_0=0$, which is excluded; no trivial zero predictor). It is distinct from matched effective df (which fixes $d_{\mathrm{eff}}$, not energy) and from fixed normalized penalty (which fixes $\alpha_{\text{norm}}$ regardless of geometry). Its expected tradeoff is explicit: matching null energy can increase bias for representations whose signal lies in directions that are heavily penalized; known-signal preservation must therefore be tested across SNR and spectra, and failures reported rather than hidden.

## 7. Numerical verification summary

`R12B_DERIVATION_VERIFICATION.json`: **PASS, 35/35 checks, 0 failures**. Verified:
- direct Ridge solve vs SVD/engine prediction parity (max abs diff $\le 10^{-10}$, incl. rank-deficient $p>n$ and zero-variance columns);
- exact linear-map identity $L_\lambda$, $L_\lambda\mathbf1_n=\mathbf1_m$;
- i.i.d. energy formula vs direct trace and 12,000-draw MC (within MC error);
- general per-ROI covariance with unequal $V_r$ and nonzero means vs direct trace and MC;
- AR(1) block covariance exact formula vs direct trace and 8,000-draw MC;
- null alignment expectation zero (or mean term) within MC error;
- fixed-df bisection achieved df error $<10^{-7}$; fixed normalized penalty dimension dependence;
- exact matched-df counterexamples ($d_{\mathrm{eff}}$ equal, $d_2$ and energy differ; eval-alignment 19.6×);
- CV selection energy excess over best fixed penalty (small-design MC);
- intercept term exactly $1/n$;
- production `p6b1_fitting` parity ($<10^{-10}$).
