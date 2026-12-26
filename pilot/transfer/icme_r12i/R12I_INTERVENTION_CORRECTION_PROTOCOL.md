# ICME-R12I Additive Intervention Correction Protocol & 0B Erratum

**Stage:** ICME-R12I (Tasks 0–4).  
**Starting verified HEAD:** `54dacd8d6acb7d308dfb12ebdca4a4ccb2a6be51` on `codex/t0-transfer` (PR #3).  
**Authorization:** Explicit researcher authorization to resume ICME-R12I, preserve existing 0B audit outputs untouched, apply the intercept-preserving feature-offset intervention correction, complete Tasks 1–4 through verified completion, commit/push public-safe milestones, and **STOP** after R12I.

## 1. Erratum to 0B Audit Offset-Removal Terminology

In `pilot/transfer/icme_r12i_audit/`, the existing 0B artifacts (`R12I_OFFSET_REMOVAL_ALL_120_CELLS.csv`, `R12I_OFFSET_REMOVAL_SUMMARY.json`, `R12I_0B_FIDELITY_AUDIT_REPORT.md`) are **preserved unmodified** as historical audit evidence.

**Clarification / Erratum:** the 0B script evaluated **prediction centering** $P_c = P - \bar{P}$ (where $\bar{P} = \operatorname{mean}_t(P)$ is the evaluation participant×ROI temporal mean prediction), **NOT** the approved intercept-preserving feature-offset removal intervention.

## 2. Three Distinct Frozen Scoring Conditions

For every evaluation participant $p$, ROI $r$, allocation $a$, condition, representation, readout arm, and draw:

1. **Original predictions:** $P$ (unmodified Ridge prediction).
2. **Intercept-preserving feature-offset removal (approved primary intervention):**
   $$P_{\text{offset}} = P - \bar{P} + \bar{Y}_{\text{train}}$$
   where $\bar{Y}_{\text{train}}$ is the **allocation-specific** fitted training-target mean per ROI (not the universe-core mean and not the evaluation mean).
   - Equivalent direct feature-space intervention ($\gamma = 0$):
     $$X_{\text{eval}}(\gamma=0) = X_{\text{eval}, p} - \bar{X}_{\text{eval}, p} + \bar{X}_{\text{train}}$$
     gives $\hat{Y}(X_{\text{eval}}(0)) = P_{\text{offset}}$ identically by the affine intercept condition of Ridge ($\hat{Y}(\bar{X}_{\text{train}}) = \bar{Y}_{\text{train}}$). At $\gamma=1$, $X_{\text{eval}}(1) = X_{\text{eval},p}$ recovers $P$ identically.
3. **Prediction centering (separate diagnostic, preserved from 0B):**
   $$P_c = P - \bar{P}.$$
   Double-centered scoring $(Y - \bar{Y}_{\text{eval}},\, P - \bar{P})$ is retained separately as a target-only cancellation diagnostic.

## 3. Exact Analytical Shift & Mean-Energy Decomposition

Because $\operatorname{mean}_t(P_c) = 0$:
$$\operatorname{NMSE}(P_{\text{offset}}) - \operatorname{NMSE}(P_c) = \operatorname{mean}_{\text{roi}}\!\left[\frac{\bar{Y}_{\text{train}}^2 - 2\,\bar{Y}_{\text{train}}\,\bar{Y}_{\text{eval}}}{V}\right].$$
This shift is **representation-independent and readout-independent** (cancels identically in matched readout contrasts $D$ and representation interactions $I$ and $D_{\text{interaction}}$), while **depending on the allocation** via $\bar{Y}_{\text{train}}$ (so individual $G$, preferred labels, usefulness, reversal flags, and regret can differ between $P_{\text{offset}}$ and $P_c$).

Further exact decomposition of original mean prediction energy using $\delta_{\bar{P}} = \bar{P} - \bar{Y}_{\text{train}}$ (the projected feature offset):
$$\frac{\bar{P}^2}{V} = \underbrace{\frac{\bar{Y}_{\text{train}}^2}{V}}_{\text{ybar\_train\_sq}} + \underbrace{\frac{\delta_{\bar{P}}^2}{V}}_{\text{feat\_offset\_sq}} + \underbrace{\frac{2\,\bar{Y}_{\text{train}}\,\delta_{\bar{P}}}{V}}_{\text{ybar\_feat\_offset\_cross}}.$$
And original mean alignment:
$$\frac{-2\,\bar{Y}_{\text{eval}}\,\bar{P}}{V} = \underbrace{\frac{-2\,\bar{Y}_{\text{eval}}\,\bar{Y}_{\text{train}}}{V}}_{\text{mean\_align\_ybar}} + \underbrace{\frac{-2\,\bar{Y}_{\text{eval}}\,\delta_{\bar{P}}}{V}}_{\text{mean\_align\_feat\_offset}}.$$
All terms are reported signed with float64 closure checks ($\le 10^{-10}$ for pure float64 identities; legacy float32 baseline comparison disclosed separately). No causal percentage claims are made.

## 4. Frozen Thresholds, Draw Separation, and Resource Caps

- **Frozen R12H usefulness rule:** `improvement_zero` 95% CI lower bound `> 0`, `improvement_trainmean` 95% CI lower bound `> 0`, mean `pearson_r > 0`, mean `r2_eval > 0` (using original scoring baselines `zero_nmse` and `trainmean_nmse`!). Evaluated separately for `N3`, `N6`, `N9`, pooled labels, both endpoint allocations (`N3 & N9`), and all three allocations (`N3 & N6 & N9`).
- **Strict draw separation:** primary test draws (`D=500`) exclusively for usefulness and finite-draw reversal rates; independent reference draws (`D=200`) exclusively for expected-risk reversals, preferred labels, margins, bootstrap stability (`2,000` resamples, frozen seed `20261225`), and regret. Sensitivity grids (`C2/F2`, `participant_varying`, `iid`, `D=100` test draws) reported descriptively only — no independent-reference claims.
- **Cumulative caps (including 0B):** CPU ≤60 core-hours, ≤8 workers, RAM ≤48 GB, GPU 0, incremental private storage ≤8 GB, downloads 0 B.
- **Scope boundary:** STOP after ICME-R12I completion. No real fMRI outcomes, NeuroBOLT, R13/R14 branch access, new teachers, datasets, mitigation search, architectures, or manuscript drafting.
