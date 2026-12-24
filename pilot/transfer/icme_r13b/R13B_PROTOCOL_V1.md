# ICME-R13B Frozen Pre-Outcome Analysis Protocol V1

**Status:** `PRE_OUTCOME_FROZEN` (committed and pushed to `codex/t0-transfer-r11b` **before** any real `difumo64_targets_*` file is opened, including training targets).  
**Base contract adopted verbatim:** `pilot/transfer/icme_r13a2/R13A2_PROPOSED_R13B_CONTRACT_V2.md` (with all R13A/R13A2 role locks, features, temporal supports, allocation identities, inner folds, and R13A2 nonzero cyclic shift offsets preserved unchanged).  
**Read-only R12G reference:** Scientific branch commit `f2b946698dbbae72943090e103f6dae51f090f07` — final decision **`NO_QUALIFIED_PRIMARY_PROSPECTIVE_DIAGNOSTIC`**. `R12GDiagnosticInterface` remains deliberately **unbound**. No covariance-aware correction, NEC, surrogate significance testing, new diagnostic development, or mitigation search is executed.

## 1. Explicit Interpretation Clarifications (Binding)

1. **`D` measures readout-protocol dependence:** `D = I_A(F1 vs C1) - I_C(F1 vs C1)` quantifies the shift in the `F1 − C1` allocation interaction between adaptive extended-grid Ridge selection (Arm A) and fixed matched-complexity Ridge (Arm C, `rho = 0.01`). It **cannot** isolate adaptive selection per se from achieved regularization complexity.
2. **Evaluation-only cyclic shifts vs full train+eval refits:** Evaluation-only cyclic permutations mathematically preserve prediction energy (and marginal prediction variance); full train+evaluation refits need **not** preserve prediction energy. Preserved marginal energy is a mathematical invariance, **not** independent evidence of temporal specificity.
3. **Conditional participant-level inference:** Participant-level inference (`n = 12` for `ds003768`; `n = 5` exploratory for `ds002725`) is **conditional on the observed training cohort and frozen allocation design**. Universes, draws, subsets, blocks, frames, ROIs, and random seeds are averaged within evaluation participant first and never inflate `n`.
4. **`B180` sensitivity & partial allocation overlap:** `ds003768 B180` is a sensitivity analysis on strictly nested `60`-frame supports (`overlap = 1.000`) with **partially overlapping** `N6`/`N9` allocations relative to `B270` (`N3`: `360/360` strict, mean `1.000`; `N6`: `276/720` strict, mean `0.780`; `N9`: `226/1080` strict, mean `0.493`). No `ds003768 B360` scientific expansion is executed.
5. **`ds002725` exploratory status:** `ds002725` (`n_eval = 5`, minimum exact two-sided sign-flip `p = 2/32 = 0.0625`) is **strictly exploratory**. Because trial order is pseudo-randomized without released piece IDs (`code 768` max diff `67.573 s`, `0`-frame `B360` common support), it **cannot** establish stimulus-specific cross-participant neural alignment. No leave-one-complete-trial analysis is performed.

## 2. Locked Primary Study — `ds003768` Resting Run-2 (`B270`)

- **Roles (unchanged from R13A):** `10` training-core participants (including `4` R11F dev-only participants) and `12` untouched evaluation participants. Zero cross-budget role crossing (`B180` uses identical roles).
- **Design:** `10` LOO 9-participant universes × `12` `AG(2,3)` pair-balanced draws × `3` arms (`N3=90`, `N6=45`, `N9=30` frames/participant; `360` allocations/budget; total `B = 270`).
- **Common-reference normalization:** Evaluator-only `Var_{u,ROI}` computed with `ddof=0` over the `9` universe training-core participants × `90` primary support frames (`270` → `810` rows/universe). Never passed to fitting or inner CV.
- **Primary endpoint (two-sided, `α = 0.05`):**
  - `G_r^(arm) = NMSE_r^(arm)(N3) - NMSE_r^(arm)(N9)`
  - `I_arm(F1 vs C1) = G_F1^(arm) - G_C1^(arm)`
  - **`D = I_A(F1 vs C1) - I_C(F1 vs C1)`**
- **Primary inference:** Two-sided paired *t*-test (`df = 11`, 95% *t* CI) on the `12` participant-level values `D_i`. Reported alongside: percentile bootstrap 95% CI (`10,000` replicates, seed `20261223`), exact two-sided sign-flip test (`2^12 = 4,096` assignments, `p_min = 0.00048828125`), and evaluation-participant LOO sign stability.
- **Secondary Holm-Bonferroni family (6 contrasts, two-sided paired *t*):**
  1. `I_A(F1 vs C1)`
  2. `I_C(F1 vs C1)`
  3. `I_A(F2 vs C1)`
  4. `I_A(F1 vs C2)`
  5. `J_F1_G = I_A(F1) - mean_s I_A(R1_s)` (seed-averaged within participant first)
  6. `J_F2_G = I_A(F2) - mean_s I_A(R2_s)` (seed-averaged within participant first)
- **Additional descriptive/unadjusted readouts:** `Arm H` (11-pt historical grid), `R100` (fixed normalized Ridge `alpha = 100.0`), `zero` and `train_mean` null predictors, `C2 vs C1`, `F2 vs C2`, seed-specific `R1_s`/`R2_s` values, absolute NMSE / Pearson *r* / evaluation *R*², paired diffs vs `zero` and `train_mean`, exact prediction-energy & target-alignment decomposition (`bias² + scale + corr = MSE`), calibration slope/intercept, selected penalties, achieved effective df, prediction variance, participant-direction consistency, and readout sign reversals.
- **Controls (`ds003768`):**
  - `B270` (`S = 90`, `189.0 s`): nonzero cyclic shifts `k = 30` (`63.0 s`) and `k = 45` (`94.5 s`, self-inverse), executed as both **evaluation-only shifts** and **full train+evaluation refits** on core representations (`C1, C2, F1, F2`).
  - `B180` (`S = 60`, `126.0 s`): nonzero cyclic shifts `k = 15` (`31.5 s`) and `k = 30` (`63.0 s`, self-inverse), executed as both **evaluation-only shifts** and **full train+evaluation refits** on core representations (`C1, C2, F1, F2`).
  - **Participant-mismatch derangement control** (`e_i -> e_{(i+1) mod 12}`): core representations (`C1, C2, F1, F2`) on `B270` and `B180`.
  - **B180 sensitivity:** Full `14`-representation, all-readout matrix (`C1, C2, F1, F2, R1×5, R2×5`; `A, H, C, R100, zero, train_mean`).

## 3. Locked Exploratory Extension — `ds002725` ClassicalMusic (`B360` & `B180`)

- **Roles (unchanged from R13A):** `6` training-core participants (including Pilot A) and `5` untouched evaluation participants. Zero cross-budget role crossing; never pooled with `ds003768`.
- **Design:** All `C(6,3) = 20` `N3` subsets paired with `2` disjoint deduplicated canonical `N6` temporal blocks (`block0`, `block1`). Each canonical `N6` fit is computed **once per block** and averaged (weight `0.5` each) within participant before computing `G_r = mean_20(NMSE_N3) - mean_2(NMSE_N6)`. `N9` is infeasible.
- **Common-reference normalization:** Evaluator-only `Var_{ROI}` computed with `ddof=0` over the `6` training-core participants × primary support frames (`120` in `B360`, `60` in `B180`).
- **Representations & readouts:** Same `14` representations (`C1, C2, F1, F2, R1×5, R2×5`) and `6` readouts/nulls (`A, H, C, R100, zero, train_mean`).
- **Inference:** Strictly exploratory. Two-sided paired *t*, percentile bootstrap (`10,000`, seed `20261223`), exact two-sided sign-flip (`2^5 = 32`, **`p_min = 0.0625`**), and LOO sign stability.
- **Controls (`ds002725`, core reps `C1, C2, F1, F2`):**
  - `B360` (`S = 120`, `240.0 s`): cyclic shifts `k = 30` (`60.0 s`) and `k = 60` (`120.0 s`, self-inverse), eval-only and full refit; participant-mismatch derangement (`e_i -> e_{(i+1) mod 5}`, identity-mismatch only, **not** stimulus-matched); **leave-one-segment sensitivity** (`4 × 30` frames).
  - `B180` (`S = 60`, `120.0 s`): cyclic shifts `k = 15` (`30.0 s`) and `k = 30` (`60.0 s`, self-inverse), eval-only and full refit; participant-mismatch derangement; **leave-one-segment sensitivity** (`2 × 30` frames).
- **Task nuisance:** Historical `55`-column (observed rank `53`) trial HRF+TD + FEELTRACE + motion + trend regression preserved verbatim from R11B/R11G cached targets.

## 4. Numerical Tolerances, Seeds, Missingness & Resources

- **Ridge/readout parity vs `sklearn.linear_model.Ridge(solver="svd", fit_intercept=True)`:** max abs prediction diff `<= 1e-10`.
- **Energy decomposition closure (`max|bias² + scale + corr - MSE|`):** `<= 1e-10`.
- **Arm C effective-df relative error:** `<= 1e-6` (`300`-step bisection, `rho = 0.01`).
- **Deterministic seeds:** Bootstrap `20261223` (`10,000` replicates); random encoder seeds `[11, 23, 47, 89, 137]` (cached from R13A).
- **Missingness/failure handling:** Fail-closed. Any non-finite target/feature/prediction, rank failure, shape mismatch, or missing cache halts execution. No silent dropping.
- **Resource caps:** CPU `<= 180 core-hours`, max `8` concurrent workers, RAM `<= 48 GB`, GPU `0`, incremental private storage `<= 25 GB`, `0` new downloads.
- **First-access receipt:** Append-only private JSONL log records exact UTC timestamp, script name, freeze commit hash, and participant alias before any real `difumo64_targets_*` array is loaded.
