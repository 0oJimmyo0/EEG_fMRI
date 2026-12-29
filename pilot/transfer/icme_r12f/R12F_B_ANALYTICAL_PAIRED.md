# ICME-R12F-B — Paired Analytical Interaction Characterization

**Stage:** ICME-R12F-B. **Starting HEAD:** `7d09139a4ccd0ca93ece903775523ddc0bb82e23`. **Verification:** `r12f_derive_verify.py` → `R12F_B_DERIVATION_VERIFICATION.json` (**PASS 30/30 checks, 0 failures**). All statements below are conditional on fixed feature design/allocation and fixed or feature-only selected penalties, with fixed normalization weights unless explicitly noted.

## 1. Shared underlying coordinates and embedded Ridge operators

Let a shared training pool contain $N_0$ target frames per participant over $P$ participants; for a common shared N3/N9 manifest the union coordinates have $N=3\cdot120+6\cdot40=600$ rows (N3 uses 3 participants ×120 frames; N9 uses all 9 participants ×40 frames; the three N3 participants' full 120-frame blocks contain their N9 40-frame segments). For representation $r$, allocation $a\in\{N3,N9\}$ and arm with penalty $\lambda_{r,a}$, R12B gives the local linear prediction map from allocated training targets $Y^{(a)}\in\mathbb R^{n\times q}$ ($n=360$) to evaluation predictions $P\in\mathbb R^{m\times q}$ ($m=13\cdot120=1560$):
$$P=L_{r,a}^{local}Y^{(a)},\qquad
L_{r,a}^{local}=\mathbf 1_m w_n^T+\tilde Z^{(e)}_a A_{r,a} Z_{c,a}^T,\quad w_n=\frac1n\mathbf1_n .$$
Here standardization/centering/intercept and SVD/Ridge are exactly those of R12B; $L$ includes the unpenalized intercept term. Embedding local rows into union coordinates with zero-padding gives $L_{r,a}\in\mathbb R^{m\times N}$ (columns outside the allocation rows zero):
$$L_{r,a}Y^{(full)}=L_{r,a}^{local}Y^{(a)} .$$
For participant-average ROI prediction energy with aggregate ROI count $q$, weights $1/V_\ell$ per ROI $\ell$ (frozen common-reference normalization) and full target per-ROI vector $y_\ell\in\mathbb R^N$,
$$\mathcal E_M=\frac1{q}\sum_{\ell=1}^q\frac1{V_\ell}\,y_\ell^T Q_M y_\ell,\qquad Q_M=\frac1m(L_M^T L_M),$$
where $M$ denotes one model (representation $r$, allocation $a$, arm). For an allocation gain $G_r=\mathrm{NMSE}_{r,N3}-\mathrm{NMSE}_{r,N9}$ or paired interaction $I_{r,\mathrm{ref}}=G_r-G_{\mathrm{ref}}$, the energy contrast operator is the corresponding signed combination
$$C=\sum_{M\in\mathcal M} s_M Q_M,\qquad \mathcal E_I=\sum_{\ell=1}^q w_\ell\, y_\ell^T C y_\ell,\quad w_\ell=\frac1{q V_\ell}.$$
ZeroNMSE cancels identically in $G_r$ and $I$ because it is common to all representations/allocations for the same evaluation targets and V.

## 2. Energy interaction moments (zero-mean Gaussian targets, fixed V)

Let $y_\ell\sim N(0,\Sigma_\ell)$ independently across ROIs (or use the stacked Gaussian formula with cross-ROI covariance below). Then
$$\mathbb E[\mathcal E_I]=\sum_{\ell=1}^q w_\ell\,\operatorname{tr}(C\Sigma_\ell),$$
$$\operatorname{Var}(\mathcal E_I)=2\sum_{\ell=1}^q w_\ell^2\,\operatorname{tr}(C\Sigma_\ell C\Sigma_\ell),$$
and for two contrasts $C_1,C_2$ (possibly different pairs/arms/readouts):
$$\operatorname{Cov}(\mathcal E_{I_1},\mathcal E_{I_2})
=2\sum_{\ell=1}^q w_{1,\ell}w_{2,\ell}\,\operatorname{tr}(C_1\Sigma_\ell C_2\Sigma_\ell).$$
These follow from $\mathbb E[y^TCy]=\operatorname{tr}(C\Sigma)$ and the Gaussian Wick/Isserlis identity $\operatorname{Cov}(y^TC_1y,y^TC_2y)=2\operatorname{tr}(C_1\Sigma C_2\Sigma)$. With a common temporal covariance $\Sigma$ across $q$ independent ROIs and $V_\ell=1$, $w_\ell=1/q$ and the variance has the $(2/q)$ factor; equal weights matter.

**Nonzero target mean $\mu_\ell$** (known-signal controls):
$$\mathbb E[y_\ell^TCy_\ell]=\mu_\ell^TC\mu_\ell+\operatorname{tr}(C\Sigma_\ell),$$
$$\operatorname{Var}(y_\ell^TCy_\ell)=4\mu_\ell^TC\Sigma_\ell C\mu_\ell+2\operatorname{tr}(C\Sigma_\ell C\Sigma_\ell),$$
$$\operatorname{Cov}(y^TC_1y,y^TC_2y)=2\operatorname{tr}(C_1\Sigma C_2\Sigma)+4\mu^TC_1\Sigma C_2\mu .$$
For stacked targets across ROIs with covariance $\mathcal B_{rs}=\operatorname{Cov}(y_r,y_s)$ and block weights $A_r=C/(qV_r)$, the general formulas are $\mathbb E=\sum_r\operatorname{tr}(A_r\mathcal B_{rr})$ and $\operatorname{Cov}=2\sum_{r,s}\operatorname{tr}(A_r\mathcal B_{rs}A_s\mathcal B_{sr})$ (cross-ROI dependence included). Our primary synthetic validation uses independent ROIs with identical temporal covariance; real ROI cross-dependence is handled by phase surrogates in R12F-D.

**What is captured:** intercepts/centering are in $L_M$ so $C$ includes all mean-target and centered components; shared training samples and overlapping temporal observations across N3/N9 and across representations are captured by embedding all operators in the same union coordinates and using the joint covariance $\Sigma$ of those coordinates (participant blocks with temporal correlations, off-diagonals across overlapping frames of the same participant); participant blocks are the block-diagonal structure of $\Sigma$; different basis/representation geometry enters through $L_M$ and $C$; multi-target aggregation is the sum over $\ell$ with $V_\ell$ weights. No independence between models' errors is assumed.

## 3. Evaluation alignment and full NMSE interaction

For model $M$, alignment is
$$\mathcal A_M=-\frac{2}{mq}\sum_{\ell=1}^q\frac1{V_\ell}\,e_\ell^T L_M y_\ell,$$
so a signed contrast $L_I=\sum_M s_M L_M$ gives
$$\mathcal A_I=\sum_{\ell=1}^q \alpha_\ell\, e_\ell^T L_I y_\ell,\qquad \alpha_\ell=-\frac{2}{m q V_\ell}.$$
Let $e_\ell\sim N(\mu_{e,\ell},\Sigma_{e,\ell})$ independent of training $y_\ell\sim N(\mu_{y,\ell},\Sigma_{y,\ell})$ (disjoint evaluation participants). For $x_\ell=L_I y_\ell$ with mean $m_{x,\ell}=L_I\mu_{y,\ell}$ and covariance $\Sigma_{x,\ell}=L_I\Sigma_{y,\ell}L_I^T$:
$$\mathbb E[\mathcal A_I]=\sum_\ell \alpha_\ell\,\mu_{e,\ell}^T L_I \mu_{y,\ell},$$
and, because $\operatorname{Var}(e^T x)=\mu_e^T\Sigma_x\mu_e+\mu_x^T\Sigma_e\mu_x+\operatorname{tr}(\Sigma_e\Sigma_x)$ for independent $e,x$,
$$\operatorname{Var}(\mathcal A_I)=\sum_\ell\alpha_\ell^2\left[
\mu_{e,\ell}^T\Sigma_{x,\ell}\mu_{e,\ell}
+(L_I\mu_{y,\ell})^T\Sigma_{e,\ell}(L_I\mu_{y,\ell})
+\operatorname{tr}(\Sigma_{e,\ell}L_I\Sigma_{y,\ell}L_I^T)\right].$$
For zero-mean train/eval targets the last term alone remains. Cross-alignments for two contrasts $L_{I_1},L_{I_2}$ have the zero-mean formula
$$\operatorname{Cov}(\mathcal A_{I_1},\mathcal A_{I_2})
=\sum_\ell \alpha_{1,\ell}\alpha_{2,\ell}\operatorname{tr}\!\big(L_{I_1}^T\Sigma_{e,\ell}L_{I_2}\Sigma_{y,\ell}\big).$$
For zero-mean independent $e$ and $y$, $\operatorname{Cov}(\mathcal E_I,\mathcal A_I)=0$ because $\mathbb E[\mathcal A_I\mid y]=0$. With nonzero means or training/evaluation target cross-covariance (e.g. overlapping same-participant frames), the covariance is nonzero; for independent rows and nonzero means:
$$\operatorname{Cov}(\mathcal E_I,\mathcal A_{I'})=\sum_\ell w_\ell\alpha'_\ell\;2\,(L_{I'}^T\mu_{e,\ell})^T\Sigma_{y,\ell}C\mu_{y,\ell}.$$
This includes the nonzero-mean signal alignment/energy coupling. If evaluation and training share correlated rows, $e$ and $y$ are jointly Gaussian; their cross-covariance must be substituted into the joint bilinear/quadratic covariance (not zero); R10/R11 outer evaluation participants are disjoint, so that term is zero in the project primary evaluation; inner CV folds are also participant-disjoint.

**Full NMSE interaction:** $\mathrm{NMSE}_I=\mathrm{ZeroNMSE}+\mathcal E_I+\mathcal A_I$ and ZeroNMSE cancels between allocations/representations, so
$$\mathbb E[\mathrm{NMSE}_I]=\mathbb E[\mathcal E_I]+\mathbb E[\mathcal A_I],\qquad
\operatorname{Var}(\mathrm{NMSE}_I)=\operatorname{Var}(\mathcal E_I)+\operatorname{Var}(\mathcal A_I)+2\operatorname{Cov}(\mathcal E_I,\mathcal A_I).$$
All identities were verified against direct trace calculation and Monte-Carlo draws in `R12F_B_DERIVATION_VERIFICATION.json` (including nonzero means, alignment/energy cross-covariance, independent q-ROI factor, and embedded production operators vs direct `np.linalg.solve`; max prediction parity $<10^{-8}$).

## 4. Estimated/random common-reference normalization denominators

The formulas above condition on fixed $V_\ell$. In the project, if $V_\ell$ is estimated from the **same training target rows** used in predictions (e.g., common-reference sample variance), then
$$\mathrm{Energy}_I=\sum_\ell \frac{1}{qV_\ell(y)}\,y_\ell^TCy_\ell$$
is a ratio of quadratic forms per ROI. Conditional on $V(y)$ the fixed-V formula holds, but averaging over $y$ cannot be obtained by substituting $\mathbb E[V]$ or by dividing fixed-V moments by realized $V$; $\mathbb E[Y/V(Y)]$ depends on the joint distribution of numerator and denominator (Gaussian ratio; e.g. Imhof/characteristic-function or MC; delta method approximate). Even if $V$ is independent of $y$, $\mathbb E[Q(y)/V]=\mathbb E[Q(y)]\mathbb E[1/V]\ne \mathbb E[Q]/\mathbb E[V]$ by Jensen. Fixture 5 confirms a large variance discrepancy (and Jensen mean discrepancy) between fixed-V identities and random-denominator Monte Carlo. **Frozen consequence:** R12F-C primary validation uses fixed known $V=1$ for exact comparisons; estimated-$V$ results are sensitivity/descriptive only, and no fixed-denominator exactness is claimed for R12F-D's estimated/common-reference normalization (surrogate refitting is used there).

## 5. Fixed penalties versus feature-only selection versus outcome-adaptive CV

- **Fixed penalty / fixed-feature penalty:** $L_M$ and $C$ are fixed conditional on features; the quadratic-form moments above are exact conditional-on-design results. If features are random, they are conditional moments; population moments additionally average over feature/operator randomness and are not given by these formulas.
- **Feature-only selected penalty:** e.g. fixed-df bisection, fixed normalized penalty, or feature-only energy control: $\lambda=\lambda(X)$ depends only on training features, not on targets. Conditional on $X$, $L_M$ and $C$ are again fixed; all formulas are exact conditional on $X$/design.
- **Outcome-adaptive CV penalty (Arm A):** $\hat\lambda=\hat\lambda(Y)$ depends on training targets (and inner validation targets). The energy interaction is piecewise quadratic $y^TC_{\hat\lambda(y)}y$; expectation/variance are not given by plugging $\hat\lambda$ into a single fixed-$Q$ formula, nor by treating the selected penalty as independent of $Y$. Selection regions involve nonlinear inequalities (var_in scaling and CV scores). Conditional-on-selected-penalty plug-in formulas are outcome-dependent and approximate; exact null calibration requires full-pipeline surrogate refitting (or region-conditioned integration). Fixture 6 confirms plug-in fixed-operator mean mismatch against Monte Carlo CV-selected energy.

## 6. Verification summary (30/30 PASS)

Verified independently in `r12f_derive_verify.py`:
- Gaussian quadratic-form mean/variance/cross-covariance zero/nonzero mean vs direct traces and 120,000-draw MC;
- union embedding values/symmetry, $q$-ROI variance factor, paired energy cross-covariance vs MC;
- alignment mean/variance/cross-covariance, energy-alignment covariance with nonzero means, full NMSE total moments vs direct and 30,000-draw MC;
- exact production operator parity against direct solve and intercept identity, embedded operator prediction parity;
- random/estimated denominator variance/Jensen discrepancy vs fixed-V formula;
- adaptive CV plug-in mismatch vs MC selected energy;
- all checks passed with 0 failures.
