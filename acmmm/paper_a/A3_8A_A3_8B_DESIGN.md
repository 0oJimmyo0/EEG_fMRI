# A3-8B Prospective Validation Design — Label Coarsening, Supervision/Aggregation, and Matched Strata

**Status:** design only (not executed in A3-8A; no training or new data access here)  
**Basis:** A3-8A certified decisions, A3-6R task-specific noise reconstruction, A3-7 CORR invariance, and cached-CREMAD/four-strata feasibility.  
**Label:** prospective, pre-registered validation; A3-4R/A3-6R/A3-5 architecture outcomes are not used for fitting or tuning.

---

## 1. Objectives and hypotheses

1. **H1 — Label coarsening is not expressivity-monotone at identical examples.** On cached CREMA-D identical rows/splits, a 7-class additive model (`NL_ADD`, 7 outputs) can be feasible while direct binary mismatch (`direct_binary`, 2 outputs) is infeasible at population LP; nonlinear collapse of 7-class additive logits (`argmax`/`logsumexp`/`max`) recovers the binary decision while linear logit collapse cannot.
2. **H2 — Supervision matters independently of features.** 7-class CE supervision yields nonzero interaction-capable representational structure that direct binary supervision cannot express with the same additive capacity; test whether this translates to finite-learner held-out risk.
3. **H3 — Nonlinear aggregation recovers coarse decisions.** On identical examples and architecture budget, nonlinear collapse of 7-class logits outperforms direct binary additive supervision and linear collapse on binary mismatch metrics.
4. **H4 — Four matched strata support selective interaction-necessity tests.** On cached CREMA-D grouped into 3 modalities groups with balanced cell weighting, feasible vs infeasible orbit tasks matched on inputs/prevalence/unimodal Bayes profiles differ only in additive-logit feasibility; synergy-oriented methods (`SynIB`, `MSCR`) should show selective improvement on infeasible tasks over matched additive control, not on feasible twins.

**Primary question is falsification of H1–H4, not confirmation by flexible post-hoc analysis.**

---

## 2. Data, splits, and task construction (all cached)

- **Cached CREMA-D assets:** existing 512-D frozen audio/video features and role manifest (`4,920` rows; `2,753/628/661/878` rows in `source_train/source_select/source_assess/development_assess`; 43/10/10/14 speaker-disjoint roles). No new features, datasets, or downloads.
- **Identical-example taxonomy (H1–H3):**
  - `T7`: seven-class labels, diagonal emotion class $0..5$, multi-modal mismatch class $6$;
  - `TB`: direct binary, same rows, diagonal `0` / mismatch `1`;
  - `TB-collapse`: evaluate 7-class model logits with `argmax`, `logsumexp_probability`, `max_margin`, `mean_probability`, and `linear_logit` collapse operators on the identical rows;
  - **Support variants:** primary `CACHED19` (neutral-inclusive actual official construction support), sensitivity `A3P14` (neutral-base cells removed) and `CARTESIAN36` (all cells) to quantify neutral-donor discrepancy impact.
- **Four matched strata (H4):** all four A3-6 mixed matched strata (`mixed_26_41`, `mixed_45_59`, `mixed_60_63_70`, `mixed_67_74`; 9 orbits total: `26,41,45,59,60,63,70,67,74`) on the **same grouped CREMA-D examples**. Use pre-registered best balanced `6→3` grouping from A3-8A feasibility: `video [0,0,1,1,2,2]`, `audio [0,0,1,2,2,1]` (selection purely from cell-count coverage, not outcomes); sensitivity across top-K covering balanced maps.
  - Because raw CELL counts are unequal and no balanced map gives equal counts, primary evaluation uses **uniform cell weighting** (and secondary balanced subsampling: max `162` examples per assessment role; `522` train / `198` development); report both.
  - Rows/inputs/splits identical across all orbits within a stratum; labels assigned from orbit matrices.
- **Splits:** `source_train` fit only; `source_select` early stopping/calibration/selection only; `source_assess` primary; `development_assess` secondary. Never evaluate on `source_train` for selection. Speaker/role isolation verified; report per-speaker and seed-clustered uncertainty.

---

## 3. Models, controls, and experiments

### Experiment A — Label-coarsening/supervision/nonlinear aggregation on identical CREMA-D examples
- **Models (matched budget/initialization):**
  - `ADD7`: unimodal additive architecture with 7-class output (`NL_ADD`-style: per-modality encoders + additive class logits);
  - `BIN2`: identical encoder/additive head with direct binary output;
  - `FUSE7` / `FUSE2`: matched nonlinear fusion (`CONCAT`-style trunk+GELU/MLP) with identical capacity, optimizer, batches and epochs for controls.
- **Runs:** seeds exactly `[42,1027,3407,67,666]`; architectures `ADD`,`FUSE`; labels `T7`,`TB`; Plus collapsed evaluation from `T7` checkpoints (no extra fitting). Report raw/calibrated NLL, accuracy, macro-F1, binary AUC/Brier, ECE, margins, selected epoch/lr; calibrate only on `source_select`.
- **Controls:** same rows/features/splits, parameter counts, optimizer/weight decay/batch/early stopping, label-permuted negative controls, cell-weighted vs balanced-subsample, neutral-inclusive `CACHED19` vs `A3P14` vs `CARTESIAN36` support sensitivity, and **no training on selection/evaluation roles**.

### Experiment B — Four matched strata selective-interaction validation
- **Tasks:** all 9 orbits with 4 matched families; for each stratum, feasible vs infeasible orbit pairs (5 feasible–infeasible pairs).
- **Methods:** matched additive baseline `NL_ADD`, nonlinear `CONCAT` fusion, and (if approved) `SynIB` and `MSCR` objectives using their preserved implementations; identical inputs/support/prevalence/unimodal profiles/cell weights and budgets. Control objectives: `VANILLA`, logit-L2 (`INTACT_L2`/matched baseline), random-mask/label-permutation controls.
- **Endpoints:** raw/calibrated NLL, accuracy, macro-F1; primary selective contrast `Δ_method = [R(NL_ADD)-R(method)]_{infeasible} − [R(NL_ADD)-R(method)]_{feasible}` per stratum, pooled across pairs; architecture contrast `Δ_arch = [R(NL_ADD)-R(CONCAT)]_{infeasible} − [R(NL_ADD)-R(CONCAT)]_{feasible}`.
- **Inference:** speaker/seed paired cluster bootstrap on identical examples; pre-registered Bonferroni over 4 strata × methods; no independent-speaker claim beyond role design; report exact cell-weighted and balanced-subsample sensitivity.

---

## 4. Compute estimate and resource plan (proposed A3-8B)

- **Fits:** Experiment A ~`2 labels × 2 architectures × 5 seeds = 20` (plus 2 sensitivity supports/cell-weight variants = up to 40); Experiment B ~`9 orbits × 2 architectures × 5 seeds = 90` (+ optional SynIB/MSCR 9×2×5×2=180 if approved). Small models on ≤2,753 training rows, 512-D inputs, frozen features.
- **Estimate (conservative, CPU-only):** `~4 CPU core-hours` for core 110 fits, `~10 CPU core-hours` including sensitivity and optional methods; **0 GPU-hours required**, `≤100 MiB` private/public storage, `0` downloads/datasets/installs/sealed access. If GPU is used or optional synergy methods included, cap separately at `≤12 CPU core-h` / `≤2 GiB` / `≤0.5 A6000 GPU-h`; no new data.
- **Seeding:** exactly `[42,1027,3407,67,666]` for model initialization/splits/bootstrap where random.

---

## 5. Pre-registered falsification criteria (A3-8B)

All criteria evaluated on `source_assess` (primary) and `development_assess` (secondary) with paired speaker/seed uncertainty and Bonferroni correction over predeclared families; no post-hoc threshold changes.

1. **F1 (label-coarsening expressivity reversal fails):** if `TB-collapse{argmax,logsumexp}` from `ADD7` does **not** achieve lower held-out binary log-loss than `BIN2` by at least `0.02 nats` (paired 95% CI excluding `0`, raw or calibrated) on `source_assess` **and** does not exceed `ADD7-linear-collapse` by the same margin, H1/H3 are falsified at finite-learner level. (Population LP certificate alone is not sufficient.)
2. **F2 (supervision/nonlinear collapse fails):** if nonlinear collapse of 7-class supervision is not at least as good as direct binary supervision or if linear collapse matches nonlinear collapse within predeclared margin, reject H2/H3.
3. **F3 (support/neutral-donor sensitivity):** if the F1/F2 direction disappears when adding/removing the five neutral-base cells (`CACHED19` vs `A3P14`) or flips under balanced subsampling, flag as support-fragile; do not promote an unconditional claim.
4. **F4 (matched-strata selective necessity fails):** for Experiment B, if `Δ_arch` or any `Δ_method` pooled selective contrast on raw and calibrated NLL is `≤0` or its paired CI includes `0` after multiplicity correction, reject selective interaction-necessity utility for these strata; if effects are positive on feasible twins as well as infeasible tasks, reject interaction-specific attribution (generic regularizer).
5. **F5 (finite-learner link failure):** if population certified advantages (`T7` feasible/binary infeasible) do not appear under any matched-capacity learner across all seeds, report optimization/capacity/feature-extraction failure and attribute to finite-learner gap rather than theorem; do not claim diagnostic utility.
6. **F6 (control/leakage failure):** any use of `source_select`/`source_assess`/`development_assess` labels for fitting/hyperparameter selection, speaker leakage across roles, or reuse of historical A3-4R/A3-6R outcomes in tuning → invalidate run and redirect.
7. **F7 (statistical adequacy/support failure):** if effective balanced per-cell evaluation sample (`162` per assessment role maximum under best grouping) yields unstable or underpowered contrasts (predeclared power/cell-count threshold), or cell weighting dominates/unstable, report infeasibility and do not relax design without new approval.

**Decision rule:** if F1/F2/F3/F4/F5 any fail → A3-8B does not support label-coarsening/supervision or matched-strata selective claims; retain only certified population statements and consider redirection. Only if primary endpoints pass with support/sensitivity controls and no leakage do H1–H4 advance; A3-8B will not claim a new general theorem (see A3-8A novelty verdict).
