# Alignment Evaluation Validity & Residualization Hazard

**Date:** 2026-12-15  
**Scope:** Methodological record of confound-adjustment hazards discovered during MM-4B (`ds002725`) and verified synthetic evaluation rules for cross-modal alignment.

---

## 1. The MM-4B Symmetric Residualization (`xy_both`) Failure Case

During MM-4B, we tested symmetric train-only confound residualization (`xy_both`), where a nuisance design matrix $Z$ (`N3_all`, 40-D: `Motion` 18-D + `ECG` 7-D + `TrialTiming` 3-D + `FEELTRACE` 12-D) was regressed out of **both** modalities ($X$ and $Y$) using coefficients $\hat{B}_X, \hat{B}_Y$ estimated strictly on training folds (`residualize_train_fit`, $\alpha = 1.0$) and applied to held-out evaluation rows:
$$X_{\text{ev}}^{\text{res}} = (X_{\text{ev}} - \bar{X}_{\text{tr}}) - \tilde{Z}_{\text{ev}} \hat{B}_X + \bar{X}_{\text{tr}}, \qquad Y_{\text{ev}}^{\text{res}} = (Y_{\text{ev}} - \bar{Y}_{\text{tr}}) - \tilde{Z}_{\text{ev}} \hat{B}_Y + \bar{Y}_{\text{tr}}.$$

When audited against **pure independent Gaussian noise** ($X_{\text{ev}}, Y_{\text{ev}} \sim \mathcal{N}(0, I)$, zero true correspondence) paired with real `ds002725` `N3_all` nuisance matrices, `xy_both` produced extreme spurious retrieval:

| Residualization mode | Pure-noise LOSO (`K = 44`, chance `0.0994`) | Pure-noise `within_22` (`K = 22`, chance `0.1678`) |
|---|---|---|
| `xy_both` (rejected) | **0.6558** | **0.9558** |
| `y_only` (retained) | **0.1139** | **0.1635** |

## 2. Exact Mathematical Mechanism

Even with strictly train-only parameter estimation ($\hat{B}_X, \hat{B}_Y$ independent of $X_{\text{ev}}, Y_{\text{ev}}$):

1. **Dependence induced by shared transformations:** Subtracting $\tilde{Z}_{\text{ev}} \hat{B}_X$ from $X_{\text{ev}}$ and $\tilde{Z}_{\text{ev}} \hat{B}_Y$ from $Y_{\text{ev}}$ injects a **common $Z_{\text{ev}}$-indexed deterministic term** into both held-out evaluation arrays at the exact same sample index $i$.
2. **Finite-sample & distribution-shift amplification:** In high-dimensional nuisance spaces (`40-D` vs `N_train = 88` or `20`) and across participant/block shifts ($\tilde{Z}_{\text{ev}}$ standardized by training statistics), $\hat{B}_X$ and $\hat{B}_Y$ carry finite-sample projections of $X_{\text{tr}}, Y_{\text{tr}}$ onto $Z_{\text{tr}}$ (and with $\alpha > 0$, $X_{\text{tr}}^{\text{res}}$ is not even orthogonal to $Z_{\text{tr}}$). A ridge/cosine map trained on $(X_{\text{tr}}^{\text{res}}, Y_{\text{tr}}^{\text{res}})$ aligns $-\tilde{Z}_{\text{ev}} \hat{B}_X$ with $-\tilde{Z}_{\text{ev}} \hat{B}_Y$, matching query $i$ to gallery item $i$ via $Z_{\text{ev}}[i]$ even when $X$ and $Y$ are pure independent noise.

## 3. Distinction of Confound-Control Regimes

- **Train–test leakage:** Evaluation observations influence fitted parameters (e.g., whole-dataset residualization or PCA before splitting). *Absent in MM-4A/4B*, yet `xy_both` still failed.
- **Dependence induced by shared transformations (`xy_both`):** Even with zero train–test leakage, transforming **both** $X_{\text{ev}}$ and $Y_{\text{ev}}$ as functions of the same $Z_{\text{ev}}$ creates shared evaluation-time indexable structure.
- **Finite-sample regression artifacts:** Under-regularized or over-regularized confound fits leave residual $Z$ variance (`alpha = 1.0` at `N = 25` leaves ~4% shrinkage residual) or inject estimation noise proportional to $p_Z / N_{\text{train}}$.
- **Conditioning on shared biological/behavioral variation:** Regressing out stimulus timing or continuous affect (`N2`) removes genuine stimulus-locked or affect-related neural responses alongside motor shortcuts; technical artifacts (`N1`: motion, ECG) must always be reported separately from stimulus/behavioral conditioning (`N2`).

## 4. Standing Methodological Rules

1. **Do not claim all symmetric residualization is invalid** (e.g., exact orthogonal projection when $Z_{\text{ev}}$ has zero variance or when evaluating non-paired marginal metrics), **and do not assume `y_only` is universally unbiased** (if $X$ retains $Z$, $X \to Y^{\text{res}}$ can lose power or suffer collider/suppression effects if $Z$ is downstream of neural state).
2. **Mandatory null audit:** Any residualization or preprocessing pipeline used for cross-modal retrieval **must** pass a full-pipeline pure-noise + real-nuisance check (repeating fitting, nuisance adjustment, and scoring) confirming retrieval stays near uniform chance (`0.0994` at `K = 44`, `0.1678` at `K = 22`).
3. **Preserve `xy_both` (`0.6558` / `0.9558`)** as a documented negative methodological control in `acmmm/tests/test_mm4b_diagnostics.py` and `acmmm/tests/test_mm4c_diagnostics.py`.

---

## 5. Synthetic Mechanism & Calibration Follow-Up (EV-1S through Step 4B, 2026-12-16)

A bounded synthetic investigation (`acmmm/audits/EV_SYNTHETIC_CALIBRATION_AUDIT_REPORT.md`) tested bilateral shared-design ridge residualization (`lambda = 1.0`, `alpha = 1.0`) under stationary AR(1) + group-intercept $Z$ across `20`-seed mechanism screens and `200`-seed calibration screens (`within_20_22`, `q = 8`):
- **Mechanism (`EV-2` & `Tranche 1`):** Holding the `44`-candidate LOSO gallery fixed, reducing fitting rows from `88` to `20` increased null $\Delta\text{MRR}$ by `+0.37097 ± 0.00617` (`20/20` seeds) alongside `~15×` higher leverage (`34.28/58.85` vs `2.28/4.07`). At `q = 8` `within_20_22`, ridge ($\lambda = 1.0$, `||HM^T|| = 1.039`) produced `+0.22199 ± 0.00588` null excess whereas unsaturated SVD-OLS ($\lambda = 0$, `||HM^T|| = 1.25e-14`) gave `+0.00432 ± 0.00344`. Decoupling only the evaluation-side nuisance fit eliminated the ridge excess (`-0.22283 ± 0.00626`, `20/20` negative) while leaving pre- and post-scaling paired row-Gram geometry invariant (`+0.495 -> +0.500` pre, `+0.465 -> +0.464` post), isolating a training-linked design fingerprint (`HM^T != 0`).
- **Calibration (`Step 4` & `Step 4B`):** Under grouped/serial $Z$ dependence (`matched_null`), naive post-fit shuffles (`200/200` = `100.0%`), pre-transform global permutations (`157/200` = `78.5%`), and a practical `6`-group calibration-fitted Gaussian AR(1) resampler (`18/200` = `9.0%`, failing the `<= 15/200` gate) all failed nominal FPR control; even the exact scenario-specific oracle (`12/200` = `6.0%` matched null, `8/200` = `4.0%` stress null) achieved only `35/200` (`17.5%`) power on a weak planted signal (`pw = 0.15`) due to the elevated `~0.372` null floor. Practical calibrated correction is therefore **`NO-GO`**.
