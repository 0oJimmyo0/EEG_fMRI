# ICME-R14B3 Frozen Protocol V1 — Curvature Source, Specificity & Full-Refit Attribution

**Status:** `RETROSPECTIVE_FROZEN` (starting HEAD `21fc8a327235eb3e7716f996a543deec524b834b`).  
**Scope:** Existing exposed `ds003768 B270/B180` and `ds002725 B360/B180` caches and original allocations only. Zero R12H / NeuroBOLT access. Zero new datasets, architectures, mitigation search, or manuscript drafting.

## 1. Curvature Source Decomposition
For every cell `(r, n, a)` in `{F1, C1} × {N3, N_hi} × {A, C}`:
$$c_i(r, n, a) = \mathbb{E}\!\left[\frac{(\Delta_i^\top \beta_{r,n,a})^2}{V}\right]$$
Decompose `c_D = [G_c(F1,A) - G_c(C1,A)] - [G_c(F1,C) - G_c(C1,C)]`. Verify exact reconstruction against R14B2 addendum `quad_c` (`<= 1e-13`). Report sign counts, 95% *t*-CI, exact sign-flip *p*, LOO-eval-participant range/same-sign, and Holm sensitivity across the 4 original curvature tests.

## 2. Representation Specificity (Predeclared Family)
Repeat squared-offset curvature decomposition for `C2` and `R1` (all 5 seeds: `11, 23, 47, 89, 137`, averaged within participant first).
- **Predeclared specificity contrasts:** `F1 − C2` and `F1 − mean(R1)` (Holm-adjusted across 2).
- **Supporting contrasts:** `F1 − C1`, `mean(R1) − C1`, `C2 − C1` (also Holm across all 5).
- Include leave-one-random-seed-out sensitivity for `F1 − mean(R1)`.

## 3. Full-Refit Attribution (`γ ∈ {0, 1, 2}`, `F1/C1 × N3/N_hi × A/C`)
Compare three approaches:
- **A (`fixed_eval_only`):** Original `γ=1` model evaluated on `X_e(γ)`.
- **B (`fixed_penalty_refit`):** Shift train & eval by `γ`, refit with the original `γ=1` allocation-specific numerical penalty `alpha_actual` (no reselection).
- **C (`full_refit_reselect`):** Shift train & eval by `γ`, refit with original adaptive CV (Arm A) or matched-df (Arm C) penalty recomputation at each `γ`.
Report direct participant-paired differences in `D(1)−D(0)` and `D(2)−D(1)` for `A−B`, `B−C`, and `A−C`, plus `alpha_norm`/`df` across all 8 cells.

## 4. Verification & Resource Plan
- Independent `sklearn` SVD Ridge replay on real-data `ds003768 B270 u0 d0 F1 N3 A` (`γ=0, 1`), translation-origin equivalence check, public-safety scan (`0` hits).
- Caps: CPU `<= 50` core-h, `<= 8` workers, RAM `<= 8` GB, GPU `0`, storage `<= 3` GB, downloads `0`.
