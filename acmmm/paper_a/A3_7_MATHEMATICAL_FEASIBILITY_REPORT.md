# A3-7 Mathematical Feasibility Report — Representation-Conditioned Additive Excess Risk

**Status:** `A3_7_MATH_FEASIBILITY_VERIFIED` (7/7 checks; [receipt](receipts/A3_7_MATH_FEASIBILITY_RECEIPT.json))  
**Scope:** proofs and explicit counterexamples for Gate 2; synthetic outcomes are Gate 3 and are kept separate.

---

## 1. Definitions and scope

### Latent, discrete-probe, continuous-representation, finite-learner quantities

- **Latent task:** $p_0(x_1,x_2,y)=\frac19\mathbf{1}[y=f(x_1,x_2)]$ on $x_1,x_2\in\{0,1,2\}$ (A3-6 orbits). Latent $A_{\mathrm{add}}(f)$ is the clean identity case below.
- **Discrete probe / confusion channel:** finite representation alphabets $\mathcal R_1,\mathcal R_2$ and a channel
  $$K(r_1,r_2\mid x_1,x_2) \quad(\text{or }K_m(r_m\mid x_m)\text{ independently, or }K_m(r_m\mid x_m,y)\text{ class-dependent}).$$
  Induced distribution $p_K(r_1,r_2,y)=\sum_{x_1,x_2}p_0(x_1,x_2,y)K(r_1,r_2\mid x_1,x_2)$. The marginal confusion matrices are $C_m(r_m\mid x_m)=\sum_{x_{-m},r_{-m}}p_0(x_{-m}\mid x_m)K(r_1,r_2\mid x_1,x_2)$ (or the given channel marginals).
- **Discrete-probe additive excess risk:**
  $$B(p_K)=H_{p_K}(Y\mid R_1,R_2),\qquad
  M(p_K)=\inf_{a\in\mathcal A_{\mathrm{disc}}}\mathbb E_{p_K}[-\log q_a(Y\mid R_1,R_2)],$$
  $$q_a(y\mid r_1,r_2)=\frac{\exp(u_y(r_1)+v_y(r_2))}{\sum_{k}\exp(u_k(r_1)+v_k(r_2))},\qquad
  A_{\mathrm{repr}}(p_K)=M(p_K)-B(p_K)\ge 0.$$
  The infimum is over finite additive logits (closure allowed, boundary at $\pm\infty$).
- **Continuous-representation quantity:** replace finite alphabets and finite-parameter additive logits by measurable functions $u_y(r_1),v_y(r_2)$ of continuous representations $R_m$; define $A_{\mathrm{repr}}^{\mathrm{cont}}$ identically. It is not equal to a fixed finite probe's $A_{\mathrm{repr}}$ in general (Section 2.5).
- **Finite-learner fusion utility:** for finite hypothesis classes $\mathcal H_A$ (additive) and $\mathcal H_F$ (joint/fusion), trained learned risks $R(\hat h_A),R(\hat h_F)$:
  $$U_{\mathrm{finite}}=R(\hat h_A)-R(\hat h_F).$$
  This is **not** a population quantity and is not equal to $A_{\mathrm{repr}}$ without assumptions (Section 2.6).

---

## 2. Proven statements and explicit counterexamples

### 2.1 Basic projection identity and zero conditions (proved)

**Proposition 1.** For finite $p_K$ with $p_R(r_1,r_2)>0$ where needed,
$$A_{\mathrm{repr}}(p_K)=\inf_{q\in\overline{\mathcal E}_{\mathrm{add}}}\mathbb E_{p_R}\!\left[D_{\mathrm{KL}}\big(p_{Y\mid R}\,\|\,q\big)\right]\ge 0,$$
with $q$ additive-logit conditionals on the support. Hence $A_{\mathrm{repr}}=0$ iff $p_{Y\mid R}$ is in the closure of additive-logit conditionals on the support. The objective is convex in $(u,v)$ and invariant to the gauge $(u_y+c_y,\ v_y-c_y)$ and to adding any state-only function to all class logits.

*Proof.* $B=H_{p}(Y|R)=\inf_q \mathbb E_p[-\log q(Y|R)]$ over all conditionals by Gibbs' inequality; subtracting gives the KL expression; nonnegativity and convexity follow from convexity of softmax cross-entropy and linearity in the additive logits. $\square$

**Special case (clean identity / maximum-entropy link).** If $R_m=X_m$, $p_0$ is uniform deterministic on $3\times3$, then $p_R$ is uniform on the 9 cells and $A_{\mathrm{repr}}=A_{\mathrm{add}}=D(p_0\|E^{(2)})=\max_{q\in\Delta_{p_0}^{(2)}}H(q)-H(p_0)$ (Olbrich 2015; A3-6). Gate 4 verified independently for all nine A3-6 mixed-stratum orbits: additive optimizer matches table $A_{\mathrm{add}}$ with max error `4.88e-13`; fitted maximum-entropy distribution matches all pairwise marginals within `1.13e-9`; entropy gap error `1.42e-11`; $A_{\mathrm{add}}\le S_{\mathrm{BROJA}}$ on `9/9`. For $p_K$ with non-uniform $p_R$, the identity with *uniform* $S^{(2)}$ does not hold in general; the valid object is the conditional KL projection above.

### 2.2 Monotonicity under local stochastic degradation (refuted in general)

Define a **local stochastic degradation** of modality $m$ as replacing $R_m$ by $R'_m$ through a row-stochastic kernel $T(r'_m\mid r_m)$ independent of the other representation and label given $R_m$; deterministic coarsening is the special case $T\in\{0,1\}$. Let $p'$ be the induced distribution after degradation.

**Proved monotone parts.**
1. **Joint Bayes NLL / MI (data processing):** $B(p')\ge B(p)$ and $I_{p'}(R'_1,R'_2;Y)\le I_p(R_1,R_2;Y)$. Bayes accuracy of $Y$ is nonincreasing under garbling.
2. **Deterministic coarsening:** the pulled-back additive class is a subset of the original additive class, so $M(p')\ge M(p)$.
3. **$A_{\mathrm{repr}}=M-B$ is NOT monotone**, because $M$ and $B$ can change at different rates and stochastic degradation does not preserve additive-logit structure under pullback.

**Explicit Gate-2 counterexample (verified).** Binary latent task $f(x_1,x_2)=\mathbf 1[(x_1,x_2)=(0,0)]$ on uniform $\{0,1\}^2$; modality 2 fixed at BSC($\epsilon_2=0.1$), modality 1 identity before degradation and BSC($\epsilon_1=0.1$) after (a local stochastic degradation of modality 1 only).

| state | $A_{\mathrm{repr}}$ | $B=H(Y|R)$ | $M$ | $I(R_1,R_2;Y)$ | Bayes acc |
|---|---:|---:|---:|---:|---:|
| before (e1=0, e2=0.1) | `6.08e-11` (0) | 0.162541 | 0.162541 | 0.399794 | 0.950 |
| after (e1=0.1, e2=0.1) | **0.001556** | 0.286825 | 0.288381 | **0.275510** | 0.905 |

$A_{\mathrm{repr}}$ **increases** while both joint predictive information and accuracy **decrease**. Conceptually, with clean $X_1$ the posterior is additive; adding uncertainty in $X_1$ couples the two modalities and creates non-additive posterior structure.

**Gate 3 corroboration (3-class orbits).** Along Blackwell-ordered chains, `B` never decreased, but there were **28 material violations** (all at transition level 0→1 from LP-feasible clean tasks): e.g. `SYM_CHAIN` orbit 26 has $A_{\mathrm{repr}}=[0,0.0412,0.0113,0.0008,0]$ over $\epsilon\in\{0,1/6,1/3,1/2,2/3\}$ while $B$ increases monotonically; `LOCAL2_CHAIN` orbit 70 goes `0→0.1064` at epsilon 0→1/6 while $B$ goes `0→0.4163`. Thus monotonicity does not hold even for symmetric/Blackwell-ordered degradation of all nine mixed-stratum orbits.

### 2.3 Can degradation increase $A_{\mathrm{repr}}$ while decreasing joint predictive information? (Yes)

The same explicit binary counterexample answers **yes**: $A_{\mathrm{repr}}:0\to0.001556$ while joint MI drops `0.399794→0.275510` and Bayes accuracy drops `0.95→0.905`. Gate 3 shows the same direction on 3-class tasks (`28` violations at first degradation step; max single-step increase `0.10642 nats` in LOCAL chains; `0.07012` in SYM; `0.04123` in MIXED).

**Converse also possible:** correlated errors can increase $A_{\mathrm{repr}}$ and joint information together. XOR with $\epsilon=0.3$: independent errors $A=0.012855$, $I(R;Y)=0.012855$; perfectly correlated errors $A=S^{(2)}=0.693147$, $I(R;Y)=0.693147$ (Bayes NLL `0`). Hence $A_{\mathrm{repr}}$ is neither a monotone proxy for joint predictive information nor for degradation severity.

### 2.4 Identifiability from marginal confusion matrices (not identifiable)

**Proposition 2.** The marginal confusion matrices $C_1(r_1\mid x_1),C_2(r_2\mid x_2)$ do not determine $A_{\mathrm{repr}}$ without a coupling assumption on $K(r_1,r_2\mid x_1,x_2)$.

*Explicit counterexamples (verified):* binary inputs, symmetric BSC($\epsilon$) marginals for both modalities, with error correlation $c$: with probability $c$ both modalities receive the same flip, otherwise independent flips. Marginals are identical for all $c$.

| Task | $\epsilon$ | $c$ | $A_{\mathrm{repr}}$ | $B$ | $M$ | Joint Bayes acc | Joint MI |
|---|---:|---:|---:|---:|---:|---:|---:|
| XOR | 0.3 | 0 | 0.012855 | 0.680292 | 0.693147 | 0.580 | 0.012855 |
| XOR | 0.3 | 1 | **0.693147** | 0.000000 | 0.693147 | 1.000 | 0.693147 |
| AND | 0.2 | 0 | 0.001311 | 0.425176 | 0.426486 | 0.820 | 0.137160 |
| AND | 0.2 | 1 | **0.176285** | 0.250201 | 0.426486 | 0.900 | 0.312134 |

For AND, even the **additive NLL $M$ is identical** (`0.426486`) while $A_{\mathrm{repr}}$ differs by `0.174974` because $B$ differs. Gate 3's 36 CORR task/$\epsilon$ groups confirm this across all nine orbits and both orientations: identical marginal probe accuracy/MI to `2.78e-16`, yet $A_{\mathrm{repr}}$ range up to `0.327011 nats` (`36/36` groups range $>10^{-3}$). If one *assumes* conditional independence of modality errors, the marginals do determine $p_K$; that is an additional untested assumption, not identification from the marginals alone.

### 2.5 Dependence on correlated errors, support and probe choice

**(a) Correlated errors.** The counterexample above and Gate 3 CORR family show strong dependence on error coupling. For `eps=0.5`, $A_{\mathrm{repr}}$ ranges from `0.000927` (c=0) to `0.327938` (c=1) on orbit 59; for `eps=0.25`, max range `0.31135`. Joint Bayes accuracy and joint MI also change; thus marginal-only diagnostics miss the mechanism.

**(b) Support.** Let $\Omega\subseteq \mathcal R_1\times\mathcal R_2$ be the support graph of $(R_1,R_2)$. Additive logits on $\Omega$ are functions in the cut/row-column space of the bipartite incidence matrix. **If $\Omega$ is a forest (no alternating cycle), every conditional logit pattern on $\Omega$ is additive**, so $A_{\mathrm{repr}}(p_K)=0$ for every label distribution supported on a forest (the stochastic generalisation of A2-S9C's support theorem). Adding edges/cycles can create positive $A_{\mathrm{repr}}$.

*Explicit counterexample (verified):* XOR on full $2\times2$ support has $A_{\mathrm{repr}}=\ln2=0.693147$; deleting one representation cell (leaving 3 support cells, a forest) and renormalising yields $A_{\mathrm{repr}}\approx0$ (`<1e-10`), even though the label distribution remains deterministic. Thus zero-probability probe states, discretisation bins, or finite empirical support can collapse $A_{\mathrm{repr}}$ to zero; off-support extrapolations (EMAP) also change (A2-S9C retrospective). In Gate 3 all non-identity channels had full support, so support collapse is demonstrated in the mathematical counterexample and remains a real risk for empirical probes.

**(c) Probe choice.** A probe is any measurable map/quantisation of a representation; different probes induce different confusion channels. Two binary probes with **identical per-modality accuracy 0.90**:

| Task | Probe | acc1/acc2 | $A_{\mathrm{repr}}$ | $B$ | Joint Bayes acc |
|---|---|---:|---:|---:|---:|
| XOR | symmetric BSC(0.1)/BSC(0.1) | 0.90/0.90 | 0.221754 | 0.471393 | 0.820 |
| XOR | asymmetric $K=[[1,.2],[0,.8]]$ both | 0.90/0.90 | **0.264175** | 0.428973 | 0.820 |
| AND | symmetric | 0.90/0.90 | 0.001556 | 0.286825 | 0.905 |
| AND | asymmetric | 0.90/0.90 | **0.022558** | 0.261964 | 0.910 |

Accuracy alone fails to determine $A_{\mathrm{repr}}$; asymmetry changes the confusion structure even at fixed accuracy.

**(d) Continuous vs discrete-probe quantities.** For a deterministic probe $\phi=(\phi_1,\phi_2)$ of continuous representations $R=(R_1,R_2)$ (so $R^{\mathrm{probe}}$ is a garbling of $R$), the discrete additive class is contained in the continuous additive class, so $M_{\mathrm{probe}}\ge M_{\mathrm{cont}}$ and $B_{\mathrm{probe}}\ge B_{\mathrm{cont}}$ (data processing). **Differences of these quantities are not ordered in general**: $A_{\mathrm{probe}}=M_{\mathrm{probe}}-B_{\mathrm{probe}}$ and $A_{\mathrm{cont}}=M_{\mathrm{cont}}-B_{\mathrm{cont}}$ can differ in either direction. Example: if continuous $R_m$ encodes $X_m$ injectively (no information loss), $A_{\mathrm{cont}}=A_{\mathrm{add}}$ and a fine probe recovers it; the same continuous representation quantised to a constant probe has $A_{\mathrm{probe}}=0$ while $A_{\mathrm{cont}}>0$. No finite coarse probe is equivalent to the continuous supremum; conversely a noisy continuous channel need not be captured by any chosen finite partition. All Gate-3 numbers are discrete-probe quantities at alphabet size 3×3 and are not asserted for continuous encoders.

### 2.6 Conditions connecting $A_{\mathrm{repr}}$ to finite-learner fusion utility (conditional identities)

Let $\mathcal A_{\mathrm{add}}$ be the additive class (closure), $\mathcal H_A\subseteq\mathcal A_{\mathrm{add}}$ a finite additive learner class, and $\mathcal H_F$ a finite fusion/joint learner class (not assumed to contain $\mathcal H_A$). Define population Bayes risk $R^*=B(p_K)$, unconstrained additive infimum $R_A^{\mathrm{add}}=R^*+A_{\mathrm{repr}}$, and for any learned predictor $\hat h_A,\hat h_F$:
$$R(\hat h_A)=R_A^{\mathrm{add}}+\varepsilon_A\quad(\varepsilon_A=\text{excess over additive infimum incl. approximation/estimation/optimisation}),$$
$$R(\hat h_F)=R^*+\varepsilon_F\quad(\varepsilon_F=\text{excess over Bayes}).$$
Then **exactly**
$$U_{\mathrm{finite}}=R(\hat h_A)-R(\hat h_F)=A_{\mathrm{repr}}+\varepsilon_A-\varepsilon_F.$$
This arithmetic identity is verified in Gate 2 (`max_err<=1e-14`).

Consequences:
1. **Oracle equality:** $A_{\mathrm{repr}}=U_{\mathrm{finite}}$ iff $\varepsilon_A=\varepsilon_F$; in particular if both classes attain their population infima exactly, $U_{\mathrm{finite}}=A_{\mathrm{repr}}$.
2. **Population sufficient/necessary condition:** $A_{\mathrm{repr}}>0$ is necessary for a strict population advantage of the unconstrained Bayes joint predictor over the unconstrained additive infimum, but **not sufficient** for $U_{\mathrm{finite}}>0$. $U_{\mathrm{finite}}>0$ iff $\varepsilon_F<\varepsilon_A+A_{\mathrm{repr}}$; e.g., if joint optimization has $\varepsilon_F>A_{\mathrm{repr}}+\varepsilon_A$, realized fusion utility is negative even when $A_{\mathrm{repr}}>0$. (A3-6R's MSCR underutilization/optimization degradation is a retrospective illustration only, not fitted.)
3. **Containment/consistent conditions:** If $\mathcal H_F\supseteq\mathcal H_A$ and both ERM optima are exact, $R(\hat h_F)\le R(\hat h_A)\Rightarrow U_{\mathrm{finite}}\ge0$; if additionally both classes are universal/consistent for their limits and $\varepsilon_A,\varepsilon_F\to0$, then $U_{\mathrm{finite}}\to A_{\mathrm{repr}}$. Finite-sample or optimization gaps larger than $A_{\mathrm{repr}}$ can erase or reverse the sign.
4. **Restricted-class caveat:** If the finite fusion class is misspecified/restricted, its own population gap relative to Bayes can exceed $A_{\mathrm{repr}}$, so $A_{\mathrm{repr}}$ is not the right finite-architecture utility unless matched-capacity/realizability assumptions hold. This is the exact `S2` misspecification warning from A2-S9B transferred to finite learners.
5. **Estimation caveat:** $A_{\mathrm{repr}}$ estimated on the same finite probe/label sample used for validation is optimistic; need held-out/cross-fitted estimates and support/probe specification.

### 2.7 Observed diagnostics do not determine $A_{\mathrm{repr}}$ (Gate 3 evidence)

Across 702 Gate-3 evaluations (all nine mixed orbits × two orientation orders × 39 channel settings):
- Spearman rank correlations with $A_{\mathrm{repr}}$ are low: `joint_bayes_acc 0.432`, `MI_R1R2_Y 0.368`, `latent_A_add 0.264`, `MI_R2_Y 0.264`, `MI_R1_Y 0.127`, `probe_acc2 0.168`, `probe_acc1 0.069`, `latent_S_BROJA -0.205`.
- Frozen matched diagnostic pairs (`tol=0.005`): `451` pairs within tolerance; `122` with $|\Delta A_{\mathrm{repr}}|\ge0.01$ (max `0.3081`) in the unique-channel pool (`576` unique channels; `0` same-task pairs). A post-hoc stronger matching vector additionally including latent $A_{\mathrm{add}}$ and $S_{\mathrm{BROJA}}$ leaves `4` matched pairs at `tol=0.005` (max $|\Delta A|=0.0519$) — exploratory, not used in the frozen decision.
- Gate 2 already proves the stronger exact statement: marginal confusion matrices alone allow arbitrary correlated couplings with vastly different $A_{\mathrm{repr}}$ (`XOR 0.0129→0.6931`, `AND 0.0013→0.1763`).

---

## 3. Answers to the five Gate-2 questions

| Question | Answer | Evidence |
|---|---|---|
| 1. Monotonicity under local stochastic degradation | **False in general**; data-processing holds for $B$/MI/accuracy, not for $A_{\mathrm{repr}}=M-B$ | Binary counterexample (`A 0→0.001556`, MI decreases); Gate 3 `28` material violations on 3-class orbits |
| 2. Can degradation increase $A_{\mathrm{repr}}$ while decreasing joint predictive information? | **Yes** | Same binary counterexample and Gate 3 Blackwell chains; converse also possible via correlated errors (XOR) |
| 3. Identifiability from marginal confusion matrices | **Not identified** without joint coupling/conditional-independence assumptions | XOR/AND identical-marginal pairs; Gate 3 CORR `36/36` groups, range up to `0.327` |
| 4. Dependence on correlated errors, support, probe choice | **Strong dependence on all three** | Correlated errors above; forest-support collapse (`ln2→0`); same-accuracy probe differences (`0.2218 vs 0.2642` XOR; `0.00156 vs 0.02256` AND); continuous vs discrete containment only |
| 5. Conditions connecting $A_{\mathrm{repr}}$ to finite-learner utility | **Exact decomposition** $U_{\mathrm{finite}}=A_{\mathrm{repr}}+\varepsilon_A-\varepsilon_F$; equality only under matching excess gaps/oracle; positivity requires $\varepsilon_F<\varepsilon_A+A_{\mathrm{repr}}$; asymptotic equality under universal consistency | Gate 2 identity verification `<=1e-14`; A3-6R retrospective caution |

**Bottom line:** $A_{\mathrm{repr}}$ is a well-defined conditional additive excess risk and a clean generalization of established $A_{\mathrm{add}}/S^{(2)}$, but it is **not identifiable** from marginal confusion matrices, probe accuracy, MI or joint Bayes accuracy; degradation can increase it while decreasing joint information; support and probe choice can collapse or inflate it; and its connection to finite-learner fusion utility is conditional, not automatic. These findings motivate the frozen Gate-3 synthetic audit and the final `INSUFFICIENT_IDENTIFIABILITY` classification.
