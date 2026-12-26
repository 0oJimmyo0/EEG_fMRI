# A2-S9A — Interaction Utility Identification and Novelty Qualification Report

**Status:** `A2_S9A_COMPLETE_VERIFIED_STOP_AFTER_A2S9A`  
**Classification:** **`PROMISING_WITH_UNRESOLVED_GAPS`**  
**Branch / Starting HEAD:** `codex/acmmm-audit` / `40396cd208db07be6e64df34b28a043b40374605`  
**Frozen Assumptions:** [A2S9A_FROZEN_ASSUMPTIONS.json](A2S9A_FROZEN_ASSUMPTIONS.json)  
**Synthetic Verifier & Receipt:** [a2s9a_verify.py](a2s9a_verify.py) / [A2S9A_SYNTHETIC_VERIFICATION_RECEIPT.json](receipts/A2S9A_SYNTHETIC_VERIFICATION_RECEIPT.json) (`9/9` checks passed; zero private data access, `0` GPU-hours).

---

## 1. Gate 1 — Adversarial Literature & Novelty Audit

Candidate estimand for expected NLL $R(g)$, fixed logits $f$, and linear additive space $\mathcal{A}$:
$$T(f;\mathcal{A}) \;=\; \inf_{a\in\mathcal{A}} R(a) \;-\; \inf_{a\in\mathcal{A}} R(f + a).$$

| Prior Work / Method | Primary Source | Exact Definition / Mechanism | Overlap with $T(f;\mathcal{A})$ | Remaining Gap / Novelty |
|---|---|---|---|---|
| **GLM Offset Deviance / LRT** | McCullagh & Nelder (1989) | Half deviance reduction when adding fixed offset $f$ to linear predictor $a\in\mathcal{A}$ | **Exact mathematical equivalence** for linear $\mathcal{A}$ | Classical tool; not framed as post-hoc excess-risk decomposition of fitted multimodal models vs `EMAP` reliance |
| **Csiszár I-Projection** | Csiszár (1975); Della Pietra et al. (1997) | KL projection $q_0 = \arg\min_{q\in\mathcal{Q}_{\mathcal{A}}} \mathrm{KL}(p\|q)$ and Pythagorean identity | **Directly yields** $T = \mathbb{E}\langle p-q_0,f\rangle - \mathbb{E}[\mathrm{KL}(q_0\|q_f)]$ | Established information geometry; must NOT be claimed as a novel theorem |
| **EMAP** | Hessel & Lee (EMNLP 2020), pinned `b14bed3d...` | $L = R(Pf) - R(f)$ via product-marginal averaging without additive refitting | Measures *reliance* on cross-modal interaction | Conflates interaction benefit with additive misfit $E_f$ & projection misfit $E_{Pf}$; does not identify $T$ |
| **MRO** | Wörtwein et al. (Findings EMNLP 2022) | Residual training: fit unimodal first, then higher-order residuals | Separates additive vs interaction during *training* | Training recipe, not post-hoc identification of $T$ for an arbitrary fitted $f$ |
| **PID** | Liang et al. (NeurIPS 2023) | Data-level $I(X,Z;Y) = R + U_1 + U_2 + S$ | Measures *data* synergy $S$ | Data-level information decomposition, not model-level additive-refitted NLL gain $T(f;\mathcal{A})$ |
| **Functional ANOVA Purification** | Hooker (2007); Lengerich et al. (AISTATS 2020) | Canonical orthogonalization of $f$ into main + pure interaction terms | Shifts additive mass into main effects | Orthogonality under input distribution (L2), not cross-entropy offset refitting under target $Y$ |
| **iLOCO** | Little, Zheng & Allen (TMLR 2026) | Leave-one-covariate-out predictive interaction importance | Distribution-free inference on feature interactions | Measures prediction perturbation under retraining/masking, not $U = T + E_{\mathcal{A}} - E_f$ |
| **Ensemble KL Ambiguity** | JMLR 24 (2023), `23-0041` | $J = \mathbb{E}_s \mathrm{CE}(z_s,y) - \mathrm{CE}(\bar z,y) = \mathbb{E}_s \mathrm{KL}(\bar p \| p_s)$ | Explains $U_{\text{ENS}} - U_{\text{SINGLE}} = J_{\text{MIF}} - J_{\text{ADD}}$ | Established theory (used in A2-S8C, not claimed novel) |

*Note on unverified terms:* Specific multimodal papers under the exact acronyms `DIP` (beyond dual-incongruity perception / pipeline scheduling) and `"hierarchical channel synergy"` were not located in authoritative primary venues via web search and are flagged as **UNVERIFIED**.

---

## 2. Gate 2 — Mathematical Derivations, Assumptions & Failure Cases

Let $R(g) = \mathbb{E}[\psi(g) - \langle p, g\rangle]$ be expected binary/multiclass cross-entropy, $\mathcal{A}$ a **linear subspace** of additive functions, $a_0^* \in \arg\min_{a\in\mathcal{A}} R(a)$ ($q_0 = \sigma(a_0^*)$), and $a_f^* \in \arg\min_{a\in\mathcal{A}} R(f+a)$ ($q_f = \sigma(f+a_f^*)$), assuming finite minimizers exist.

1. **Shift invariance — TRUE (for unregularized linear $\mathcal{A}$):**  
   For any $a_0 \in \mathcal{A}$, $\{f + a_0 + a : a\in\mathcal{A}\} = \{f + a' : a'\in\mathcal{A}\}$, so $T(f + a_0; \mathcal{A}) = T(f; \mathcal{A})$.  
   *Failure case:* **Breaks under fixed L2 regularization** $\lambda > 0$ on $a$ (verified: $\lambda = 0.5$ violates shift invariance!).
2. **Exact excess-risk decompositions — TRUE:**  
   Define $E_{\mathcal{A}} = R(A) - R(a_0^*) \ge 0$, $E_{Pf} = R(Pf) - R(a_0^*) \ge 0$, and $E_f = R(f) - R(f + a_f^*) \ge 0$. Then:
   $$U = R(A) - R(f) = T(f;\mathcal{A}) + E_{\mathcal{A}} - E_f, \qquad L = R(Pf) - R(f) = T(f;\mathcal{A}) + E_{Pf} - E_f.$$
   Even against an **oracle** additive comparator ($A = a_0^*$, $E_{\mathcal{A}} = 0$), $U_{\text{oracle}} = T - E_f$ can be **strictly negative while $T > 0$** whenever $E_f > T > 0$.
3. **Exact forward-KL identity — TRUE (under unregularized optimality):**  
   First-order optimality over linear $\mathcal{A}$ gives $\mathbb{E}\langle p - q_0, a\rangle = 0$ and $\mathbb{E}\langle p - q_f, a\rangle = 0$ for all $a \in \mathcal{A}$. Substituting $a = a_0^* - a_f^*$ yields:
   $$T(f;\mathcal{A}) = \mathbb{E}\langle p - q_0, f\rangle - \mathbb{E}[\mathrm{KL}(q_0 \| q_f)].$$
   *Failure case:* Breaks under regularization ($\lambda > 0$) or boundary/non-existent MLEs (separation / absent rare class).
4. **Scale curve $T(\alpha) = \inf_{a\in\mathcal{A}} R(a) - \inf_{a\in\mathcal{A}} R(a + \alpha f)$ — TRUE:**  
   $g(\alpha) = \inf_{a\in\mathcal{A}} R(a + \alpha f)$ is the partial infimum of a jointly convex function, hence convex; thus $T(\alpha) = g(0) - g(\alpha)$ is **concave** with $T(0) = 0$. By the envelope theorem, $T'(\alpha) = \mathbb{E}\langle p - q_{\alpha f}, f\rangle$ and $T'(0) = \mathbb{E}\langle p - q_0, f\rangle$. Thus $T'(0) \le 0 \implies T(\alpha) \le 0\;\forall\alpha \ge 0$, whereas $T'(0) > 0$ guarantees a positive local scale $\alpha > 0$.
5. **Non-identifiability of $T$ from $(L, U, G, V)$ — PROVED:**  
   The system has more unknowns ($T, E_{\mathcal{A}}, E_{Pf}, E_f$) than equations. Against an oracle comparator ($E_{\mathcal{A}}=0$), $U$ provides only the lower bound $T \ge U$. Against a fitted comparator $A$, $U$ is neither an upper nor a lower bound on $T$.

---

## 3. Gate 3 — Independent Numerical Verification & Counterexamples

Two independent float64 solvers (SciPy `L-BFGS-B` + pure NumPy damped Newton-Raphson; objective parity `<= 2.22e-16`!) plus exact 4-state enumeration over $(X, Z) \in \{\pm 1\}^2$, with $P(Y=1|X,Z)=0.5+0.17X+aZ+0.095XZ$, $f=2X+XZ$, $Pf=2X$, $A=\log(0.67/0.33)X$, $\mathcal{A}=\mathrm{span}\{1,X,Z\}$:

| Quantity | Prompt Approx. | Exact Computed ($a=0$) | Exact Computed ($a=0.23$) | Oracle Comp. ($a=0.23, A=a_0^*$) |
|---|---:|---:|---:|---:|
| $T(f;\mathcal{A})$ | `-0.009696` / `+0.040238` | **`-0.009696`** | **`+0.040238`** | **`+0.040238`** |
| $L = R(Pf) - R(f)$ | `+0.015492` | `+0.041003`\* | `+0.041003` | `+0.041003` |
| $U = R(A) - R(f)$ | `-0.032747` | `-0.111746`\* | `-0.111746` | **`-0.240418`** |
| $V = R(0) - R(f)$ | `+0.026221` | `-0.052777`\* | `-0.052777` | `-0.052777` |
| $E_f = R(f) - R(f+a_f^*)$ | — | `0.151018` | `0.280656` | `0.280656` |
| $E_{\mathcal{A}} = R(A) - R(a_0^*)$ | — | `0.048969` | `0.0` (`a=0` ref) | **`0.000000`** |

\* **Discrepancy documented transparently:** $T(a=0)=-0.009696$, $T(a=0.23)=+0.040238$, and $V - U = R(0) - R(A) = +0.058969$ ALL match the prompt to **6 decimal places**. Only the unshifted $R(f)$ differs (`0.745925` for exact $f=2X+XZ$), indicating the prompt's approximate `L/U/V` likely corresponded to a different additive offset (which leaves $T$ invariant!) or draft value.

**Key synthetic verifications (`9/9` passed):**
- **Oracle counterexample:** $A = a_0^*$ ($E_{\mathcal{A}}=0$) still yields **`T = +0.040238 > 0`** with **`U_oracle = -0.240418 < 0`** ($E_f = 0.280656$).
- **Non-identifiability witness:** A purely additive miscalibrated predictor $f_{\text{add}} = a_0^* + s^* X$ matches the exact same `(U, V)` as $f$, yet has **`T = 0.0`** vs **`T = +0.040238`**.
- **Regularization failure witness ($\lambda=0.5$):** Shift invariance fails (`shift_violation > 1e-3`) and KL identity carries a nonzero residual.
- **Scale curve $T(\alpha)$:** Concave across $[-0.5, 1.5]$ (`max_second_diff <= 1e-11`), envelope derivative $T'(0) = \mathbb{E}\langle p - q_0, f\rangle$ matches finite differences to `<= 1e-7`.

---

## 4. Gate 4 — Finite-Sample Estimation Design (Zero Leakage)

To estimate $T(f;\mathcal{A})$ for an already-fitted predictor $f$ using **only** authorized development folds (no private data accessed in A2-S9A):
1. **Cross-fitted nuisance estimation:** Within each outer evaluation fold (strictly held out from training $f$), use group-disjoint $K$-fold cross-fitting to fit $\hat a_0^{(-k)} \in \mathcal{A}$ and $\hat a_f^{(-k)} \in \mathcal{A}$ (with offset $f$), scoring out-of-fold NLL differences: $\hat T_i = \ell(\hat a_0^{(-k(i))}(x_i), y_i) - \ell(f(x_i) + \hat a_f^{(-k(i))}(x_i), y_i)$.
2. **Additive capacity & regularization:** Match $\mathcal{A}$ capacity across the null and offset fits (e.g., `LIN_ADD` with nested CV $\lambda$). Explicitly report regularization-induced shift-invariance violations rather than assuming exact equality.
3. **Fixed vs optimized scale $\alpha$:** Estimate $\hat T(\alpha=1)$ (diagnostic for *as-fitted* $f$) separately from $\hat T(\hat\alpha^*)$ (cross-fitted $\alpha$ inside inner folds to avoid optimistic bias; report as *potential* interaction direction).
4. **Paired group-level inference:** Average $\hat T_i$ within independent source groups before computing paired Bonferroni CIs.
5. **What is estimable with existing A2-S8B/C saved logits:** Because `runs_neural_v1/*.npz` save evaluation logits $f(x_i)$ and `g_eval`, `y_eval`, post-hoc cross-fitted $\hat T(f;\mathcal{A}_{\text{lin}})$ on saved `MIF`/`NL_ADD` predictions **IS** directly estimable **without** retraining neural models (requiring only the corresponding outer-eval PCA features `Z1, Z2`).

---

## 5. Verdict, Strongest Reviewer Objections & Recommended Direction

- **Classification:** **`PROMISING_WITH_UNRESOLVED_GAPS`**
- **Strongest reviewer objections:**
  1. *"$T(f;\mathcal{A})$ is just GLM offset deviance / likelihood ratio testing."* — **True.** Never pitch $T$ or the KL identity as new mathematics.
  2. *"Real-world data may have $T \le 0$ anyway (as A2-S8C suggested with `lam_int=+inf` selected 60–100% of the time)."* — **Valid.** We have not yet evaluated $\hat T(f;\mathcal{A})$ on real-world `MIF` predictions; it may confirm negative/null interaction utility (which is still a clean diagnostic finding!).
- **Recommended direction:** Frame Paper A as a **principled diagnostic & empirical audit** grounded in established GLM/information-geometry tools — combining (i) the excess-risk decomposition $U = T + E_{\mathcal{A}} - E_f$ vs $L$, (ii) ensemble dispersion $J$ (JMLR 2023), and (iii) strict supervision/calibration/regularization controls across synthetic CoMM and real-world Enrico/HAR/MOSI tasks.

**Explicit STOP after A2-S9A.** No real-data scoring, sealed evaluation, new architectures, manuscript preparation, ICME, or Paper B work executed.
