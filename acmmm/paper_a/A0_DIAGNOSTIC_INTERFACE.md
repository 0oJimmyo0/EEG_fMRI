# A0 — Reusable Diagnostic Interface Specification

**Date:** 2026-12-19  
**Branch:** `codex/acmmm-audit`  
**Status:** Specification/preparation only; not an implemented experiment or authorization to run one. No literature review, downloads, training, rescoring, or TIL-2 work.

## 1. Design Goals

The interface makes multimodal interaction diagnostics **comparable, auditable, and falsifiable** across datasets and benchmark candidates. It must separate:

1. additive/multimodal predictive utility (`U`);
2. non-additive interaction gain over the strongest source-selected additive comparator (`I`);
3. total multimodal utility (`M = U + I`);
4. calibration/logit-scale sensitivity;
5. representation/measurement limits versus estimation/readout limitations;
6. controlled dependence interventions and their failure modes.

All outputs must be reproducible, role-isolated, fail-closed, public/private-safe, and independently replayable.

## 2. Required Input Contract

A diagnostic run binds a frozen manifest with:

- **Dataset/version/source identity:** exact dataset release, task/label definition, modality fields, preprocessing version, source revisions, checksums, and license/access receipts.
- **Roles:** disjoint `source_train`, `source_select`, `source_assess`, `target_assess` (and any locked/sealed roles, which must fail closed if accessed). `source_train` fits; `source_select` selects checkpoints/comparators/calibration; `source_assess` supports source-side diagnostics and screening; `target_assess` is prediction-only evaluation unless a separate frozen transfer protocol says otherwise.
- **Identity/group keys:** sample ID, environment/domain ID, group/recording/speaker source ID, class label. No group should be split across roles when group independence is claimed; if not achievable, record the limitation explicitly.
- **Feature/modality contract:** modality A/B (or more), feature source/model identity, feature dimensions, row mapping/hashes, temporal support, missing-modality handling, and exact sample support across compared interfaces.
- **Models/readouts:** specified model families, initialization seeds, optimization budget, capacity tolerance, normalization source, checkpoint-selection metric, calibration source, and all fail-closed assertions.
- **Freeze receipt:** hash of protocol, code, manifests, feature files, and intended outputs before any scoring. Any change invalidates downstream receipts.

Public reports must contain only public-safe aggregates; raw features, per-sample predictions/logits, private manifests, checkpoints, and credentials remain outside Git.

## 3. Core Metric and U/I/M Decomposition Contract

For outcome role `r` and model family `m`, compute float64 metrics from saved finite logits and labels:

- **Primary:** stable unclipped group-macro NLL:
  `R_primary(m,r) = mean_{groups g in r} mean_{i in g} [-log softmax(z_i)_y_i + logsumexp(z_i) - max(z_i) ...]`
  using log-sum-exp stabilization; never clip probabilities in the primary NLL.
- **Secondary/sensitivities:** unclipped micro NLL, class-balanced NLL, clipped NLL (`eps=1e-7` as a separate diagnostic, never silently primary), Brier micro/group, balanced accuracy, macro-F1, per-class recall/NLL; calibration metrics where defined.
- **Comparators:**
  - `selected_uni = argmin_{m in UNI_POOL} R_primary(m, source_select)` (selection-only on `source_select`).
  - `selected_add = argmin_{m in ADD_POOL} R_primary(m, source_select)`.
  - Interaction model(s) `int_erm` and optional predeclared alternatives.
- **Decomposition on each role (raw and calibration-scaled):**
  - `U = R(selected_uni) - R(selected_add)`
  - `I = R(selected_add) - R(int_erm)`
  - `M = R(selected_uni) - R(int_erm)`
  - Assert `|M - (U + I)| <= 1e-12`.
  - Report `I_lowrank`, `I_residual`, etc. for alternatives using the same `selected_add`.
- **Positive sign convention:** positive `I` means the interaction predictor has lower (better) NLL than the selected additive comparator. Sign conventions must be printed in every table.
- **Group/seed variability:** report per-seed values, seed mean/SD/SE/positive fraction, and group-level paired vectors/differentials (`mean/SD/median/positive fraction`) separately; do not use seed SD as if it were participant/group uncertainty. Group independence status must be explicit.

## 4. EMAP Diagnostic Interface

- **Purpose:** assess whether a trained interaction predictor's advantage is sensitive to an additive/grid structural projection (official EMAP reference from the pinned repository version), while retaining subset identity and provenance.
- **Subset selection:** deterministic group-stratified subset `select_group_stratified_subset(group_id, max_n, seed)`; record `max_n`, `seed`, selected indices, subset size, and hashes; report differences in subset size across roles/configs. Keep subset fixed across compared models/seeds/roles where possible.
- **Projection and scoring:** apply official EMAP to the interaction logits on the identical subset; persist original and projected logits; compute metrics on both and the gap `EMAP_gap = NLL_primary(projected) - NLL_primary(original_subset)`.
- **Replay requirement:** independently regenerate the projection from saved model state and normalized features (or reproduce the official operator exactly), not only re-metric stored projected arrays. Assert nonfinite checks, shape, subset identity, and tolerance; fail closed.
- **Interpretation:** EMAP gap is a diagnostic, not a gate unless a frozen protocol explicitly sets a threshold. Report per seed/role/config and both raw and calibrated variants; do not treat `max_n=300` subsets across unequal role sizes as directly equivalent.

## 5. Sample-Size Sensitivity Interface

- **Purpose:** distinguish sample-size/estimation limitations from representation/interaction absence.
- **Fixed evaluation support:** keep `source_assess`/`target_assess` support fixed across all sample-size points; do not tune sample size on assessment/target outcomes.
- **Training/selection curves:** define a frozen grid of `(N_source_train, N_source_select)` or grouped proportions; subselect from source roles respecting group structure and class coverage; use identical seeds/subsets across all compared models. Record exact per-group/class counts and fail closed if a required class/group disappears.
- **Calibration-size sensitivity:** fit temperatures on the same source_select subset grid; report source_select calibration objective and assessment calibration transfer separately.
- **Reporting:** paired per-seed/model differences, saturation/plateau diagnostics, confidence intervals at group level where possible, minimum detectable effect/power notes, and resource cost. Do not extrapolate to population claims from one small development cohort.
- **Reusable API concept:** `sample_size_grid: list[SampleBudget] -> list[RunReceipt]` with `same_eval_everywhere=true` and `selection_source_only=true`.

## 6. Calibration Sensitivity Interface

- **Fit contract:** source_select-only scalar temperature `T=exp(logT)` with `logT ∈ [-3,3]` minimizing the predeclared source_select NLL objective (record whether micro or group-macro; default frozen TIL convention is micro unclipped NLL). No target/assessment tuning.
- **Report at least:** raw and temperature-scaled metrics/decompositions; `T`, `logT`, optimum objective, objective at `T=1`, bounds objectives; boundary flag (`|logT|>=2.99`), near-flat objective flag; identity/argmax invariance checks (temperature leaves bAcc/macro-F1 unchanged while changing NLL/Brier).
- **Metric clipping sensitivity:** always pair unclipped primary NLL with clipped `eps=1e-7` sensitivity; report when extreme target losses invalidate clipped conclusions.
- **Model-specific calibration:** fit one temperature per model/fold; never share a temperature across models unless declared; report whether interaction conclusions survive calibration. Optional future class-wise/vector/temperature schedules must be frozen as a separate protocol and cannot replace the primary raw result.
- **Interpretation:** NLL-based `I` can shift under temperature scaling if model logit scales differ; bAcc/F1/Brier and calibration diagnostics help separate discrimination from calibration. Calibration sensitivity is not a substitute for interaction evidence.

## 7. Representation Complexity Interface

- **Model complexity:** record all of:
  - trainable parameters and total parameters per family/model;
  - hidden widths, rank, frozen vs trainable components (especially residual-on-frozen-base models);
  - feature dimension per modality, temporal bins/support, pooling/alignment metadata;
  - optimization budget (epochs/steps, optimizer, lr, weight decay, batch size, checkpoint rule, seeds).
- **Capacity matching:** for joint/additive/interaction MLPs, match parameter count to `int_erm` within a frozen tolerance (default `0.05`) where feasible; if impossible or intentionally unmatched (e.g., frozen residual), record exact trainable/total counts and rationale. Match optimizer/training budget, not only parameters.
- **Representation complexity diagnostics:** report dimensional spectrum/effective rank or PCA variance, temporal support/bin counts, cross-modal temporal correspondence status, and compression/ablation ladder. Do not equate raw feature dimension with usable representational complexity.
- **Cross-interface caution:** when dimensionality/parameter count changes massively across representation interfaces (e.g., global vs native temporal), mark capacity-dependent effects and do not claim a pure information mechanism without matched scaling/ladder controls.

## 8. Controlled Dependence Intervention Interface

- **EMAP:** additive/grid projection gap as in Section 4.
- **Class-conditional (CC) and group-conditioned (GC) re-pairing:** generate donor permutations independently per evaluation role with frozen seed(s); donors must be permutations of the role, role-closed, preserve class/environment/group strata, preserve empirical modality-B marginal multiset, and never use target/assessment labels for fitting. Verify with receipt and hash; recompute all model predictions with repaired modality B; report `repair_NLL - original_NLL` per model/role/seed. A unimodal-B-dependent model may change; modality-A-only models must be exactly invariant. Descriptive unless predeclared as a gate.
- **Permutation/temporal/support interventions:** label permutation, temporal shift/block shuffle, modality ablation/compression, and nuisance-residualization controls must preserve role/group integrity and be predeclared. For nuisance regression, fit only on training folds and apply one-sided target residualization (`y_only`) unless symmetric `xy_both` is explicitly evaluated with a synthetic null (MM-4B showed symmetric evaluation-fold residualization injects shared structure and must not be used as a clean control).
- **Synthetic qualification fixtures:** before applying to a new benchmark, run analytic finite-state oracles for full information, interaction-destroying unimodal-sufficient compression, interaction-preserving compression, matched-dimensionality random compression, temporal averaging, additive-only, stable-interaction positive, unimodal-loss, and readout-underfit controls; assert known identities/gaps and fail-closed replay.
- **Causal boundary:** intervention/re-pairing gaps indicate dependence/measurement sensitivity, not proof of a causal generative mechanism or absence/presence of interaction information in nature.

## 9. Persistence, Replay, and Fail-Closed Verification Contract

- Persist public-safe aggregate JSON and private-only artifacts separately; never commit private logits/predictions/manifests/features/checkpoints.
- Bind protocol/freeze, model implementation, feature files, manifests, model states, and aggregate outputs by SHA-256. Persist per-fold state/normalization/history where authorized so representative forward checks are possible.
- Independent replay must:
  1. import no production model/metric/runner code (AST check);
  2. recompute metrics/decompositions/selection/temperature/EMAP/CC/group/contrasts/screening/decision in float64 from persisted artifacts;
  3. verify metadata identity, role/group leakage, timing/feature/model hashes, finite-before-tolerance, donors, counts, and public/private consistency;
  4. forward-verify saved model states and source_train-only normalization across all folds/seeds or a predeclared randomized audit sample, including EMAP projection;
  5. run fail-closed negative tests for identity mismatch, timing/feature invalidity, role/group leakage, donor leakage, wrong comparator, missing config/interface/key, nonfinite values, invalid temperature, EMAP/CC/group/aggregate/contrast manipulation, screening/decision tampering, and corrupted receipts.
- Report resource accounting including failed/cancelled jobs, storage, and any deviations/superseded artifacts; preserve pre-fix evidence and failures.

## 10. Minimum Aggregate Output Schema

Each run should emit, per `config × interface × seed × role × model`:

- `selection` (`selected_uni`, `selected_add`, selected checkpoints/epochs);
- `metrics` (10+ standard metrics raw and calibrated);
- `decomposition` (`U`, `I`, `M`, `U_temp`, `I_temp`, `M_temp`, alternatives);
- `temperatures` (value, bounds, flags, objective values);
- `capacity` (trainable/total params, hidden/rank, relative diffs);
- `emap` (subset size/hash, original/projected metrics, gap);
- `cc` (donor hash/receipt, shifts);
- `group_paired` vectors/summaries and seed-level summaries;
- `training_summary` (epoch, train/selection NLL, history availability);
- `receipts` (hashes, replay status, test counts, resource use).

Aggregate summaries must keep source and target roles separate, include all seeds/configs/interfaces, and report any partial-signal definition and decision precedence verbatim from the frozen protocol.
