# ICME-R14B Frozen Protocol V1 — Controlled Participant Feature-Shift Intervention

**Status:** `RETROSPECTIVE_FROZEN` (authorized R14A committed & pushed at `b0cbf146ff447d73b996825a308b6ebe416e10ea`).  
**Prohibitions:** Zero evaluation targets used for fitting/intervention/selection; zero R12H access; zero new datasets/architectures/downloads; zero manuscript drafting.

## 1. Intervention Definition (Unlabeled Transductive Diagnostic on Eval)

For each participant $p$ with allocated feature matrix $X_p$ and participant mean $\mu_p = \overline{X}_p$, and training-only mean $\mu_{\text{train}}$ computed exclusively over allocated training rows:
$$X_p(\gamma) = X_p - \mu_p + \gamma(\mu_p - \mu_{\text{train}}) + \mu_{\text{train}}, \qquad \gamma \in \{0.0, 0.25, 0.5, 1.0, 1.5, 2.0\}$$

Properties:
- $\gamma = 1.0$ reproduces the original R13B data **identically**.
- $\gamma = 0.0$ removes participant-mean offsets while preserving exact within-participant temporal deviations $X_p - \mu_p$.
- Within-participant temporal deviations are invariant for every $\gamma$.

## 2. Two Modes & Exact Fixed-Model Analytical Theory

1. **`fixed_eval_only`:** Fit original model on unperturbed training rows ($\gamma = 1$). Evaluate on $X_e(\gamma)$. Writing $b_e = \mathrm{diag}(s_{\text{train}})^{-1}(\mu_e - \mu_{\text{train}})^\top \beta$:
   $$\overline{P}_e(\gamma) = \overline{Y}_{\text{train}} + \gamma\,b_e$$
   $$\mathrm{NMSE}(\gamma) = \mathrm{NMSE}(0) + \gamma\,\mathbb{E}\!\left[\frac{2\,b_e(\overline{Y}_{\text{train}} - \overline{Y}_e)}{V}\right] + \gamma^2\,\mathbb{E}\!\left[\frac{b_e^2}{V}\right]$$
   Centered prediction variance, covariance alignment, and Pearson $r$ are **100% invariant** across $\gamma$.
2. **`full_refit`:** Apply $X_p(\gamma)$ to both allocated training rows (using training-only $\mu_{\text{train}}$) and evaluation rows, with complete train-only standardization and inner-CV refitting at every $\gamma$. Full refits need **not** obey fixed-model quadratic theory.
3. **Negative control (`reassigned_offset_eval_only`):** Keep $X_e - \mu_e$ intact and reassign $\delta_e = \mu_e - \mu_{\text{train}}$ via deterministic derangement $e' = (e+1) \bmod N_{\text{eval}}$ (`fixed_eval_only` at $\gamma=1$).

## 3. Scope, Contrasts & Resources

- **Primary:** `ds003768 B270`, `F1/C1`, readouts `A/C` (plus `H/R100` from the same SVD state).
- **Secondary:** `ds003768 B180` and `ds002725 B360/B180`, `F1/C1`, readouts `A/H/C/R100`.
- **Direct paired contrast:** $D(\gamma = 1) - D(\gamma = 0)$ with participant-level 95% *t*-CI, two-sided *t*-*p*, and exact sign-flip *p*.
- **Resources:** CPU `<= 150` core-h, max `8` workers, RAM `<= 48` GB, GPU `0`, incremental private storage `<= 12` GB, `0` downloads.
