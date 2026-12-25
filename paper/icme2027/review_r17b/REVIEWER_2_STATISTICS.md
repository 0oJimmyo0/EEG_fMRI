# Reviewer 2 — Statistical Methodology Reviewer

**Role:** Independent adversarial reviewer (Biostatistics / Experimental Design).

## Concise Summary
Evaluates fixed-budget allocation contrasts ($G = \mathrm{NMSE}_{N_3}-\mathrm{NMSE}_{N_9}$), readout contrasts ($\Delta G_{A-C}$), and interaction ($D = \Delta G_{F_1}-\Delta G_{C_1}$) using paired-$t$ CIs, exact sign-flip tests, participant-level bootstrap resampling, and three-seed training-design perturbations.

## Strengths
1. **Correct unit of inference:** Properly averages across matched seeds *within* each evaluation participant before running paired-$t$ and exact sign-flip tests (`n=13` ds007216, `n=12` ds003768), preventing pseudo-replication from allocations or seeds.
2. **Transparent dual reporting:** Fixing the `R17A` mismatch so both $p_t$ and $p_{\mathrm{sf}}$ are reported explicitly is exemplary statistical hygiene.
3. **Appropriate descriptive framing of $\delta D$:** Correctly avoids causal attribution claims for the `89.0%` signed $C_1$ share in $\delta D = \delta F_1 - \delta C_1$.

## Major Weaknesses
1. **Generalization error in normalization definition (Section III-A):** The text states $V_{u,r}$ is defined over "each training universe $u$ of **nine** eligible training participants." This holds for `ds007216` (`B360`) and `ds003768` (`B270`), but **cannot** hold for `ds002725` (only **six** training participants total).
2. **Unadjusted secondary/control $p$-values in Table 3:** Five temporal/mismatch controls are shown with raw $p_t / p_{\mathrm{sf}}$ without explicitly stating they are unadjusted negative-control diagnostics.
3. **Small number of training-design seeds (`n=3`):** Three realizations suffice to reject the notion that the historical seed `20261222` is typical, but provide highly imprecise estimates of between-seed SD (`df=2`).
4. **Historical `p_sf` missing in Table 2:** Table 2 shows `---` for historical `p_sf` ($D$) even though exact sign-flip $p$-values can be computed directly from the 13-participant vector.
5. **Dependence across overlapping universes and controls:** The 10 LOO training universes share 8/9 participants each, and the 6 corrected `design × seed` runs in Figure 2B share the same 13 evaluation participants and 3 faithful manifests. This dependence must be stated prominently near Figure 2B.

## Minor Weaknesses
1. Table 2's `Prefs (A / C / CV-1SE)` column compresses two distinct seeds (`s42: N6/N3/N3`, `s3407: N3/N3/N6`) into `N3 / N3 / N3--N6 (2/3)`.
2. Explicit definition of the exact `1/90` historical cell that beats zero (at point estimate) is missing.
3. State clearly that exact `p_sf` has a discrete resolution floor (`1/4096 = 0.00024` for `n=12`, `1/8192 = 0.00012` for `n=13`, and `0.0625` for `n=5` on `ds002725`).

## Questions for Authors
1. How is $V_{u,r}$ computed for `ds002725` (6 training participants) and for `ds003768 B180`?
2. Are the five `ds003768 B270` control tests in Table 3 unadjusted, and how do paired `D_orig - D_control` contrasts behave?
3. Why was `CV-1SE` identical across `alloc_only_historical` and `joint_historical` on all 3 seeds (`-0.00170`, `-0.00256`, `-0.00168`)? (Presumably boundary saturation at $\alpha_{\mathrm{norm}}=10^5$—state explicitly!)

## Recommendation & Confidence
- **Recommendation:** **Borderline Accept (subject to P0/P1 clarifications)**.
- **Confidence:** 5/5.
- **What would raise my score:** Fixing the `V_{u,r}` scope wording, listing explicit per-seed preferences in Table 2, labeling Table 3 controls as unadjusted, and adding the historical `p_sf` value.
