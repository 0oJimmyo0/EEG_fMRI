# ICME-R13D Frozen Retrospective Analysis Protocol V1

**Status:** `RETROSPECTIVE_FROZEN` (uses existing authorized R13B/R13C caches only; preserves all historical artifacts, freeze records, exposures, and failed attempts byte-identically).  
**Starting HEAD:** `01a84db847342d69bd4cbf58961dfdd6ad20beeb` (`codex/t0-transfer-r11b`).  
**Prohibitions:** Zero R12H access, zero new datasets, zero architecture/mitigation search, zero outcome-based method selection, zero manuscript drafting.

## Task 1 — Prediction-Mean Attribution
For every dataset/budget (`ds003768 B270/B180`, `ds002725 B360/B180`), reconstruct unrounded:
- `D = D_mean_error + D_centered`, where `D_centered = D_var_energy - D_cov_align`.
- Expected anchors: `ds003768 B270: -0.000657`, `ds003768 B180: -0.001463`, `ds002725 B360: -0.006034`, `ds002725 B180: +0.004080`.
- Exact linear prediction-mean identity (verified numerically):
  $$\overline{P}_{\text{eval}} = \overline{Y}_{\text{train}} + \overline{Z}_{\text{eval}} \beta$$
  where $Z_{\text{eval}}$ is standardized using training-only `StandardScaler`.
- Decompose squared prediction-mean energy over common-reference `V`:
  - `train_y_mean_sq = E[Y_train_mean^2 / V]`
  - `feat_shift_beta_sq = E[(Z_eval_mean @ beta)^2 / V]`
  - `cross_term = E[2 * Y_train_mean * (Z_eval_mean @ beta) / V]`
- Explicitly separate evaluation-centered scoring (retrospective diagnostic only; never used for fitting/calibration) from deployable prediction.

## Task 2 — Controlled Centering Sensitivity (4 Non-Redundant Variants)
1. `orig_intercept`: Standard R13B `StandardScaler` + `Ridge(solver="svd", fit_intercept=True)`.
2. `eval_centered_scoring`: Same fitted model as (1), scored after subtracting `mean(P_eval)` and `mean(Y_eval)` per ROI within each evaluation participant (retrospective diagnostic only — non-deployable).
3. `train_centered_zero_intercept`: Training-only `StandardScaler` + `Ridge(fit_intercept=False)` on original uncentered targets `Y` (tests removing the `Y_train` intercept offset).
4. `part_centered_transductive`: Participant-wise EEG feature centering within each participant's own support prior to training-only `StandardScaler` + `Ridge(fit_intercept=True)` (explicitly labeled **unlabeled transductive diagnostic** because evaluation participant's own unlabeled feature mean is removed).
*Excluded redundant variant:* `StandardScaler(with_mean=True)` + `Ridge(fit_intercept=True)` on centered `Y_train` is algebraically identical to (1) up to target-mean offset and is excluded.

## Task 3 — Representation-Ranking Reliability
For frozen `A/H/C/R100` readouts across `C1, C2, F1, F2, R1_mean, R2_mean` (seeds averaged within participant first):
- Diversity-gain (`G`) rankings vs absolute predictive quality (`NMSE`, `Pearson r`) rankings.
- Kendall $\tau_b$, Spearman $\rho$, pairwise ranking reversals, top-rank stability, bootstrap (`10,000`, seed `20261223`) ranking uncertainty, LOO rank stability.
- Without-`C1` sensitivity (`C2, F1, F2, R1_mean, R2_mean`) and predeclared threshold sensitivities (`0.0005, 0.001, 0.002, 0.005` NMSE).

## Task 4 — Complete Allocation Regret
Extend `ds003768` endpoint-only regret to all `N3 / N6 / N9` allocations (`ds002725`: `N3 / N6`). Report absolute NMSE differences, allocation preferences, cross-protocol regret across all 4 readouts (`A, H, C, R100`), participant-level 95% *t*-CIs, and explicit separation of point-estimate oracle comparisons from deployable policies. Neither readout is ground truth.

## Task 5 — Independent Verification & Synthetic Replay
Independently replay decompositions, intercept identities, ranking statistics, decision regret, and synthetic planted fixtures (pure offset, pure variance, pure covariance). Verify zero public-safety hits and byte-identical preservation of R13B/R13C.
