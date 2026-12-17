# TIL-0C: Mathematical and Evaluation Contract

**Date:** 2026-12-17  
**Branch / Worktree:** `codex/acmmm-mm11`  
**Status:** Frozen prior to any `TIL-0D..0G` implementation or scoring (`Gate C`).

---

## 1. Model Families (Logit-Space Formulation)

For two modalities $A \in \mathbb{R}^{d_A}$ and $B \in \mathbb{R}^{d_B}$ and $C$-class target $y \in \{0, \dots, C-1\}$:

1. **Unimodal A:** $f_A(A) = h_A(A) \in \mathbb{R}^C$.
2. **Unimodal B:** $f_B(B) = h_B(B) \in \mathbb{R}^C$.
3. **Independently Fitted Additive Fusion (`add_indep`):** $f_{\text{add}}^{\text{indep}}(A, B) = \hat{f}_A(A) + \hat{f}_B(B)$ (or logit-sum / convex-weighted logits fitted on source validation, with frozen $\hat{f}_A, \hat{f}_B$).
4. **Jointly Optimized Additive Fusion (`add_joint`):**
   $$f_{\text{add}}^{\text{joint}}(A, B) = g_A(A) + g_B(B) + b, \quad b \in \mathbb{R}^C$$
   where $g_A, g_B$ are trained jointly under cross-entropy without cross-modal interaction terms.
5. **Capacity-Controlled Additive Fusion (`add_cap`):** Same additive form $g_A(A) + g_B(B) + b$, with hidden width scaled so total trainable parameter count matches `f_int` within $\le 5\%$, preventing marginal capacity differences from masquerading as interaction gain.
6. **Interaction-Capable ERM (`int_erm`):** Joint MLP $f_{\text{int}}(A, B) = W_2 \, \sigma(W_1 [A; B] + b_1) + b_2$ allowing genuine non-additive dependence between $A$ and $B$.
7. **Adapted MRO (`mro_adapted`):** Reuses `MultimodalResidualOptimization/routing.py :: MMRouting` (`937c9ca6...`, BSD 3-Clause) over unimodal $(A), (B)$ and joint $(A,B)$ branches. Explicitly labeled as an adapted MRO classifier.
8. **EMAP Diagnostic (`emap`):** Reuses `EMAP_EMNLP2020/emap.py :: emap` (`b14bed3d...`) to project any trained joint predictor $f_{\text{int}}(A, B)$ onto its exact additive approximation $\hat{f}_{\text{EMAP}}(A, B)$ on held-out evaluation grids ($N \le 300$).

---

## 2. Operational Risk, Interaction Gain, and Transport Loss

| Metric | Mathematical Definition | Loss / Better Direction | Evaluation Unit & Aggregation | Independent Reference |
|---|---|---|---|---|
| **Primary Risk ($R_e$)** | $R_e(f) = \frac{1}{|I_e|} \sum_{i \in I_e} -\log \text{clip}(p_i[y_i], \epsilon, 1-\epsilon)$, $\epsilon = 10^{-7}$, $p_i = \text{softmax}(f(A_i, B_i))$ | **Lower is better** (`[0, \infty)`) | Per-observation NLL; reported as overall mean and per-group (`group_id`) macro mean per environment $e$ | `scipy`/`numpy` log-sum-exp without calling PyTorch `F.cross_entropy` |
| **Operational Interaction Gain ($G_e$)** | $G_e = R_e(f_{\text{add}}) - R_e(f_{\text{int}})$ (using `add_cap` as primary capacity-controlled additive reference, plus `add_joint` and `add_indep`) | **Positive ($G_e > 0$) = lower risk for interaction model** | Paired per-observation $\Delta_i = r_i(f_{\text{add}}) - r_i(f_{\text{int}})$ and paired per-group $\Delta_g$; mean $\pm$ SE across groups | Independent NumPy difference of per-observation NLL arrays |
| **Transport Loss ($\Delta G$)** | $\Delta G = G_{\text{source\_val}} - G_{\text{target}}$ (same frozen predictors on source-held-out vs target-held-out; **never** training-set risk) | **Near $0$ or $\le 0$ = interaction transports; $\Delta G > 0$ = interaction utility drops on target** | Environment-level difference of held-out $G_e$ | Direct subtraction of independently verified $G_{\text{source\_val}}$ and $G_{\text{target}}$ |
| **Balanced Accuracy (`bAcc`)** | $\frac{1}{C} \sum_{c=0}^{C-1} \text{TPR}_c$ | **Higher is better** (`[0, 1]`) | Computed per environment $e$ (and per group where $N_g$ permits) | `sklearn.metrics.balanced_accuracy_score` |
| **Macro-F1** | $\frac{1}{C} \sum_{c=0}^{C-1} \frac{2\text{TP}_c}{2\text{TP}_c + \text{FP}_c + \text{FN}_c}$ | **Higher is better** (`[0, 1]`) | Computed per environment $e$ | `sklearn.metrics.f1_score(..., average='macro')` |

---

## 3. Disambiguation & Generalization Rules

1. **Strict Concept Separation:** Operational interaction gain $G_e$ measures predictive risk reduction of $f_{\text{int}}$ over $f_{\text{add}}$ under a fixed hypothesis class and optimization budget. It is **not** equated with information-theoretic PID synergy, statistical dependence, cross-modal representation alignment, or causal biological mechanisms.
2. **Source-Only Fitting & Selection:** All feature standardization, model weights, hyperparameter selection, and early stopping use **source training / source validation** only. Held-out target labels are accessed **solely** by the final evaluator. Zero test-time adaptation or target-label calibration is permitted.
3. **Gate C Verification:** Every metric above has an explicit formula, direction, evaluation unit, aggregation rule, split boundary, and independent reference -> **GATE C PASS**.
