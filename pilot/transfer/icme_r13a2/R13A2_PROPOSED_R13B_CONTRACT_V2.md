# Proposed Frozen Scientific Analysis Contract V2 for ICME-R13B (ADDITIVE; REQUIRES SEPARATE AUTHORIZATION)

**Status:** `PROPOSED_NOT_AUTHORIZED` (ICME-R13A2 refinement; preserves R13A V1 byte-identically).
**Authorization requirement:** Do **NOT** execute R13B or read any real `difumo64_targets_*` evaluation arrays without separate explicit researcher authorization and a committed pre-outcome freeze.

## 1. Primary Methodological Contrast (`ds003768` Resting Run-2, `B270`)

- **Independent unit:** Untouched evaluation participant (**`n = 12`**). Universes (`10`), draws (`12`), frames, ROIs (`64`), and random seeds (`5`) are averaged within evaluation participant first and **never** inflate `n`.
- **Definitions (common-reference variance `Var_{u,ROI}` computed with `ddof=0` over the `9` universe training-core participants × `90` primary support frames; evaluator-only):**
  - `G_r^(arm) = NMSE_N3(r, arm) - NMSE_N9(r, arm)` (negative = more participants beats more frames per participant).
  - `I_arm(F1 vs C1) = G_F1^(arm) - G_C1^(arm)`.
  - **Primary estimand:** **`D = I_A(F1 vs C1) - I_C(F1 vs C1)`**, isolating the allocation-interaction shift attributable to **adaptive Ridge hyperparameter selection (Arm A, 13-point extended grid)** versus **fixed matched-complexity Ridge (Arm C, effective df `rho = 0.01`, `target_df = 2.7`)**.
- **Primary inference (two-sided, predeclared before outcome access):**
  - Two-sided paired *t*-test on the `12` participant-level values `D_i` (`H0: E[D] = 0`, `α = 0.05`, 95% *t* CI).
  - Complementary non-parametric diagnostics (reported alongside, never cherry-picked): participant percentile bootstrap 95% CI (`10,000` replicates, seed `20261223`), exact two-sided sign-flip test (`2^12 = 4,096` assignments, `p_min = 0.000488`), and evaluation-participant LOO sign-stability count.
- **Interpretation boundaries:** Sign of `D` tests whether adaptive tuning (`Arm A`) alters the `F1 − C1` allocation interaction relative to fixed effective complexity (`Arm C`). It does **not** establish absolute predictive validity or causal representation superiority.

## 2. Secondary & Exploratory Analyses (Clearly Organized)

### A. Historical & Readout-Mechanism Family (`ds003768` `B270`, Holm-Bonferroni across 6 primary-family secondaries)
1. `I_A(F1 vs C1)` (historical R10 primary endpoint).
2. `I_C(F1 vs C1)` (fixed effective-df `rho = 0.01` endpoint).
3. `I_A(F2 vs C1)` and `I_A(F1 vs C2)` (alternative representation & reference).
4. `J_F1_G = I_A(F1) - mean_s I_A(R1_s)` and `J_F2_G = I_A(F2) - mean_s I_A(R2_s)` (pretraining-specific attribution; all 5 seeds reported, seed-averaged within participant first, LOO-seed stability reported).
- Additional descriptive/unadjusted readouts: fixed normalized Ridge `alpha = 100.0` (`I_R100`), historical `Arm H` (11-point grid), `C2 vs C1`, `F2 vs C2`, zero & training-mean null predictors, absolute NMSE / Pearson *r* / *R*², and exact **prediction-energy / alignment decomposition** (`bias² + scale + corr = MSE`, shrinkage slope/intercept, variance ratio).

### B. `ds003768` Budget Sensitivities (Locked `10/12` Roles; Zero Role Crossing)
- **`B180` (`S = 60`, `N3/N6/N9 = 60/30/20`):** Uses identical `10` train / `12` eval participants and strictly nested `60`-frame support windows (`overlap = 1.000`). **Note on allocation nesting:** `N3` segments are strictly nested (`360/360`, overlap `1.000`), whereas R13A `N6`/`N9` draws used budget-specific offset hashes (`N6` mean overlap `0.780`, range `0–1`, `276/720` strictly nested; `N9` mean overlap `0.493`, range `0–1`, `226/1080` strictly nested). `PCA128` infeasible at `B180`.
- **`B360` secondary coverage check:** Only the locked subset satisfying `longest >= 120` (`train=7`, `eval=10`; `N9` infeasible inside `train=7`, so `N3/N6` descriptive only).

### C. `ds002725` ClassicalMusic — Exploratory Shared-Stimulus Track (`train=6, eval=5`)
- **Role:** **Exploratory only** (`n_eval = 5`, minimum exact two-sided sign-flip `p = 2/32 = 0.0625`, cannot reach `α = 0.05`). **`N9` infeasible.**
- **Design:** All `C(6,3) = 20` `N3` subsets paired with **2 canonical disjoint `N6` temporal blocks** (`block0`: early half, `block1`: late half). **Canonical deduplication:** each unique `N6` fit is computed/evaluated **once per block** and averaged (weight `0.5` each) within participant before comparison to the equally weighted average (`1/20` each) over all `20` `N3` subsets; repeated references never inflate `n_eff`.
- **`B180` nesting:** Strictly nested supports (`11/11`, overlap `1.000`) **and** strictly nested allocations (`N3`: `60/60`, `N6 block0`: `6/6`, `N6 block1`: `6/6`, all overlap `1.000`).
- **Task nuisance:** Historical 55-column (rank 53) trial HRF+TD + FEELTRACE + motion + trend regression preserved verbatim.

## 3. Support-Compatible Temporal & Stimulus Controls (Refined in R13A2)

Cyclic `60`-frame shift on `60`-frame `B180` support is **EXACT IDENTITY** (`60 mod 60 = 0`) and is **prohibited**. Similarly, `k = 60` on `S = 90` equals `-30 mod 90` (exact inverse of `k = 30`). Frozen support-compatible nonzero shifts (bijection, non-identity, non-inverse-duplicated, marginal energy preserved):

| Dataset | Budget | Support `S` (dur) | Shift 1 (dur, fraction) | Shift 2 (dur, fraction) | Forbidden / Inverse-Dup |
|---|---|---:|---|---|---|
| `ds003768` | `B270` | `90` (`189.0 s`) | `30` (`63.0 s`, 1/3 cycle) | `45` (`94.5 s`, 1/2 cycle self-inv) | `60 ≡ −30 mod 90` |
| `ds003768` | `B180` | `60` (`126.0 s`) | `15` (`31.5 s`, 1/4 cycle) | `30` (`63.0 s`, 1/2 cycle self-inv) | `60 ≡ 0` (IDENTITY); `45 ≡ −15` |
| `ds002725` | `B360` | `120` (`240.0 s`) | `30` (`60.0 s`, 1/4 cycle) | `60` (`120.0 s`, 1/2 cycle self-inv) | `90 ≡ −30 mod 120` |
| `ds002725` | `B180` | `60` (`120.0 s`) | `15` (`30.0 s`, 1/4 cycle) | `30` (`60.0 s`, 1/2 cycle self-inv) | `60 ≡ 0` (IDENTITY); `45 ≡ −15` |

- **Evaluation-only shift vs full train+eval refit:**
  - *Evaluation-only shift* holds the trained Ridge model fixed and shifts evaluation EEG features only (fast diagnostic testing trained model's reliance on exact eval timing).
  - *Full train+eval refit* applies the cyclic shift inside both training and evaluation supports before fitting (breaks true EEG–fMRI lag everywhere while keeping marginal covariance/energy intact).
  - **Disclosure:** Preserved marginal energy under cyclic shift is a **mathematical invariance**, NOT independent evidence of temporal specificity.
- **`ds002725` shared-stimulus control feasibility (verified outcome-blind from metadata + `ds725_paper.xml`):**
  - Provider publication confirms **pseudo-randomized trial order** across participants; `events.tsv` releases only generic `code 768` (`Trial start`) without piece IDs; measured `code 768` timestamps differ by up to **`67.573 s`** across the 11 locked participants; and `ALL 11 B360-support` global scan-time intersection is **`0` frames**.
  - **Cross-participant stimulus-aligned control:** **`INFEASIBLE_WITHOUT_UNRELEASED_STIMULUS_ORDER_LABELS`**.
  - **Leave-one-complete-trial control inside `120`-frame support:** **`INFEASIBLE_INSIDE_120_FRAME_WINDOW`** (each trial lasts `~132–168 s` = `66–84` frames).
  - **Feasible controls:** Within-participant nonzero cyclic shifts, **leave-one-segment** (`4 × 30` frames in `B360`; `2 × 30` frames in `B180`), preserved 55-col/rank-53 task nuisance, and **participant-mismatch derangement** (strictly negative identity-mismatch control, NOT stimulus-matched).

## 4. Missingness, Failure Handling & Unbound R12G Interface

- **Fail-closed:** No silent dropping of evaluation participants, universes, draws, representations, or seeds. Any non-finite target/prediction, rank failure, or cache mismatch halts the affected cell and triggers systematic root-cause verification before any re-run.
- **Unbound R12G diagnostic:** `R12GDiagnosticInterface` remains deliberately abstract/unbound pending independent finalization, verification, and separate authorization of R12G.
