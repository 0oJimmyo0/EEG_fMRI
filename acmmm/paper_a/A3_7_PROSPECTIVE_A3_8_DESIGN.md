# A3-7 Prospective A3-8 Design — Prospective Test of Representation-Conditioned Additive Excess Risk as a Pre-Training Fusion-Utility Diagnostic

**Status:** prospective proposal only (not executed in A3-7)  
**Motivation:** Gate 3/4 classified A3-7 as `INSUFFICIENT_IDENTIFIABILITY`: $A_{\mathrm{repr}}$ is mathematically well-defined and equals established additive excess risk when the full joint representation-label distribution is observed, but marginal confusion matrices, probe accuracy, MI and joint Bayes accuracy do not identify it, and its link to finite-learner fusion utility is conditional. A3-8 must therefore test the *full-joint* diagnostic against competitive cheap baselines prospectively, not refit historical outcomes.

## 1. Non-negotiable separation from A3-7/A3-4R/A3-6R

- **No fitting, tuning, or model selection against A3-4R/A3-6R architecture outcomes**; those remain retrospective motivation only.
- **Held-out synthetic task/channel families** (none of the A3-6 nine mixed-stratum orbit instances or A3-7 channel grid points may be used for fitting/selecting A3-8 predictors). Freeze all task/channel generators, splits, baselines, metrics and thresholds before any finite-learner outcomes.
- **Seeds exactly** `[42,1027,3407,67,666]` for synthetic train/test subsampling and learner initialization.
- **Resources proposed:** CPU only, `≤30` core-hours, `≤2 GiB` new storage, `≤30 MiB` primary-source/reference downloads, no new datasets, no installs, no sealed access; small fixed-capacity convex/linear learners only unless a separate approval explicitly authorizes neural training. No manuscript/ICME/Paper B work.

## 2. Held-out task and channel families (pre-registered)

- **Tasks:** new synthetic latent families not in A3-7: e.g., (i) fresh 3×3 deterministic maps with predeclared nondegenerate/balanced/mixed strata sampled disjointly from A3-6 orbit IDs; (ii) 4×4, 4-class or structured factor tasks generated from a predeclared family; (iii) optional held-out real frozen-probe tasks only if a future approved dataset exists (not accessed here).
- **Channels/probes:** unseen channel families and parameters, including:
  1. non-symmetric correlated couplings (negative/anti-correlated errors and non-shift couplings),
  2. support-vignetting (structured missing probe states, zero-probability representation pairs),
  3. continuous-to-discrete probe quantisations with multiple bin widths/partitions,
  4. class-dependent mixtures with new profiles and unseen label loudness configurations,
  5. unseen Blackwell/non-Blackwell degradation chains and interpolation levels between A3-7 grid points.
- **Split discipline:** split by latent task family and channel family (group-wise), with calibration/dev tasks/channels disjoint from final test tasks/channels; evaluate every method double-blind to final test labels/tasks; freeze predictor coefficients/decision rule before final test.

## 3. Target: finite-learner fusion utility

For each held-out task/channel pair, generate `n_train`/`n_val`/`n_test` synthetic samples from the induced $p_K(r_1,r_2,y)$ and train **matched-capacity** learners under the same optimizer/budget/seed set:

- **Additive learner:** multinomial logistic over additive features $u_y(r_1)+v_y(r_2)$ (or matched-capacity additive network if separately approved);
- **Fusion/joint learner:** joint learner containing additive functions plus explicit interaction capacity (quadratic/product features or matched two-layer fusion model) with same parameter budget/tuning protocol;
- Define realized finite utility $U_{\mathrm{finite}}=R_{\mathrm{test}}(\hat h_A)-R_{\mathrm{test}}(\hat h_F)$ and population oracle utility $A_{\mathrm{repr}}$ on the full induced distribution; also report class-specific population gaps and optimization variance across the five seeds.
- **Zero-leakage rule:** the candidate predictor and all baselines see only design-time/representation-channel statistics and labels from a calibration sample independent of the final test learners; no architecture outcome enters predictor fitting.

## 4. Candidate and competitive cheap baselines

**Candidate family (full-joint representation-conditioned):**
- $A_{\mathrm{repr}}$ estimated from held-out joint probe-label distribution $p_K(R_1,R_2,Y)$ with cross-fitting/shrinkage; plus ablations: separate $M_{\mathrm{add}}$ and $B$, support-aware forest/cycle diagnostic, bootstrap uncertainty.

**Competitive cheap baselines (must be compared head-to-head):**
1. Chance/constant and latent prevalence.
2. Latent-only $A_{\mathrm{add}}$ and $S_{\mathrm{BROJA}}$ (task-level, no confusion channel).
3. Unimodal probe accuracy (`acc1`, `acc2`, mean/min/max/product) and marginal confusion matrices only.
4. Marginal MI $I(R_m;Y)$ and joint MI $I(R_1,R_2;Y)$.
5. Joint Bayes accuracy and joint Bayes NLL $B$.
6. $M_{\mathrm{add}}$ alone (no Bayes subtraction), and $\hat T$ residualized offset variants where feasible.
7. EMAP-style on-support/off-support L2 reliance with explicit support caveat.
8. Best cheap multivariate predictor (e.g., logistic/linear regression on all cheap baselines above, tuned only on dev; no secret use of test).
9. Oracle $A_{\mathrm{repr}}$ from true full channel distribution as an upper-reference ceiling.

## 5. Endpoints and pre-registered analysis

- **Primary endpoints (test set only):**
  - Rank correlation (Spearman/Kendall) between predicted diagnostic and $U_{\mathrm{finite}}$ / population $A_{\mathrm{repr}}$.
  - Sign accuracy / AUROC for $U_{\mathrm{finite}}>0$ (and for population $A_{\mathrm{repr}}>0$).
  - Magnitude error (MAE/RMSE) for $U_{\mathrm{finite}}$.
- **Comparisons:** paired bootstrap/permutation over held-out task-channel blocks, paired across the same blocks and seeds; report 95% CIs; Bonferroni over predeclared endpoint×baseline family (`alpha=0.05`).
- **Secondary:** calibration slope/intercept, decision-curve utility at threshold 0, sensitivity to support/positivity truncation, seed variance, computation (CPU seconds/estimator).
- **No significance-as-equivalence:** equivalence only with predeclared TOST margin.

## 6. Explicit falsification criteria (any triggers failure -> do not promote diagnostic)

1. **Estimator recovery failure:** independent estimator of $A_{\mathrm{repr}}$ from full joint representation-label data fails to recover known population value within tolerance `1e-3 nats` on held-out fixtures (e.g., >5% of cases or max error >5e-2).
2. **Incremental predictive failure:** candidate does **not** beat the best cheap baseline(s) on the primary combined endpoint by predeclared margin — e.g., requires **ΔSpearman ≥0.20** or **≥20% relative MAE reduction** or **sign accuracy ≥0.80**, with Bonferroni-adjusted paired 95% CI excluding 0, and must remain incremental in a combined candidate+cheap-baselines model (candidate coefficient/partial contribution significant at Bonferroni α). If not, fail.
3. **Sign/decision failure:** sign agreement between predicted $A_{\mathrm{repr}}$ and $U_{\mathrm{finite}}$ below `0.75` or AUROC below `0.75` on held-out test blocks.
4. **Matched-control failure:** within held-out matched blocks with statistically indistinguishable cheap baselines (predeclared tolerance), candidate fails to separate positive vs non-positive utility in fewer than a predeclared fraction (e.g., <70% of matched pairs/blocks).
5. **Support/probe instability failure:** support-vignetting or probe-quantisation shifts cause >25% sign reversals not predicted/flagged by candidate uncertainty or support diagnostics.
6. **Finite-learner link failure:** if population $A_{\mathrm{repr}}>0$ but realized $U_{\mathrm{finite}}$ sign disagrees in >25% of blocks under matched-capacity optimized learners across all five seeds (robustness/link failure), do not promote; report optimization excess decomposition $\varepsilon_A-\varepsilon_F$.
7. **Circularity/data discipline failure:** any use of A3-4R/A3-6R outcomes or test tasks/channels in predictor fitting invalidates the run (redirection/repeat required).

## 7. Decision after A3-8

- If all primary recovery/incremental/sign criteria pass with held-out blocks and matched controls → candidate becomes a **validated full-joint representation-conditioned diagnostic** (still an application of established additive excess risk, not new theorem).
- If only marginal/cheap summaries fail but full-joint $A_{\mathrm{repr}}$ passes → document required data (joint probe-label distributions), not marginal confusion matrices.
- If candidate fails or matched-control/optimization conditions dominate → remain **`INSUFFICIENT_IDENTIFIABILITY`** / redirect to matched-capacity empirical study; do **not** claim pre-training fusion prediction.
