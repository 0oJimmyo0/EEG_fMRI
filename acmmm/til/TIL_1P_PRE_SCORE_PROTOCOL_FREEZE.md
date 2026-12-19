# TIL-1P P3 — Pre-Score Protocol Freeze (HAC Factorial Representation Assessment)

**Date:** 2026-12-18
**Status:** **FROZEN BEFORE ANY P3 ASSESSMENT SCORING**
**Base Verified Code Commit:** `797607a654cef14bd2043936ea093a290e6f36c9` (P2 complete; clean P1/P2 gates passed)
**Scope:** TIL-1P P3 assessment only. Historical TIL-1H decision `HAC INTERACTION NOT ESTABLISHED` is preserved; TIL-2 remains blocked.

## 1. Frozen Inputs and Representation Interfaces

All models/statistics use the P2 private feature artifact directory `acmmm-data/til1p-results/features_v1/` (`interface_manifest_v1.json` SHA-256 `2bdb201090e6fb83a3658b878714d26de2da312e6acd6e3333857102342c9e79`, full provenance/fidelity report `TIL_1P_FEATURE_FIDELITY_REPORT.md`). Exact same 3,357-row sample support and frozen TIL-1H manifest roles/groups/labels are used for every interface; no exclusions are introduced in P3.

| Interface | Timing | Pooling | RGB feature (dim) | Audio feature (dim) |
|---|---|---|---|---|
| **R00** | Official 24-fps `frame_inds/24.0` | Historical global | `rgb_global` `[3357,2304]` SHA `61f334ef...` | `audio_global_official` `[3357,256]` SHA `51c3a4d6...` |
| **R10** | Official 24-fps | Native temporal flattened (no interpolation) | `rgb_temporal` `[3357,24576]` SHA `fcc98573...` | `audio_temporal_official` `[3357,16128]` SHA `5ada0f80...` |
| **R01** | Corrected physical decoded PTS/audio metadata | Historical global | `rgb_global` `[3357,2304]` SHA `61f334ef...` | `audio_global_corrected` `[3357,256]` SHA `f319068b...` |
| **R11** | Corrected physical timing | Native temporal flattened (no interpolation) | `rgb_temporal` `[3357,24576]` SHA `fcc98573...` | `audio_temporal_corrected` `[3357,16128]` SHA `337d4554...` |

Native temporal layout (frozen): RGB `concat([mean_HW(x_slow)[2048×8] flattened C×T, mean_HW(x_fast)[256×32] flattened C×T])` `24576-D`; audio `mean_freq(feature_map[256×17×63]).flatten(C×T)` `16128-D`. No cross-modal bin-level alignment is claimed because audio time bins span a tiled/truncated fixed 10-s spectrogram while SlowFast bins cover selected video frames; all P3 interpretations must retain this limitation.

## 2. Frozen Model Contract, Selection, and Fitting

- Three LODO configurations from frozen manifests: `HAC_LODO_AC_TO_HUMAN`, `HAC_LODO_HC_TO_ANIMAL`, `HAC_LODO_HA_TO_CARTOON`; roles `source_train`, `source_select`, `source_assess`, `target_assess` exactly as frozen in P0/P1/P2.
- Seeds `0..4`.
- Implementation: `acmmm/til/baselines/models_v3p.py` (SHA `54a01e47f2f184785db0fc80ebe557f2f5238ceb9d395100dac7e5e34e0df1aa`), approved families only: `unimodal_a`, `unimodal_b`, `add_indep`, `add_joint`, `add_cap`, `int_erm`, `lowrank_bilinear`, `frozen_selected_add_plus_res`; **no MRO model** is instantiated or trained.
- Five reported compared model entities: (1) strongest source_select-selected unimodal predictor (`selected_uni` from `{unimodal_a,unimodal_b}`), (2) strongest source_select-selected additive predictor (`selected_add` from `{add_indep,add_joint,add_cap}`), (3) capacity-matched interaction MLP (`int_erm`), (4) low-rank bilinear interaction predictor (`lowrank_bilinear`, end-to-end), (5) frozen selected additive predictor plus low-rank bilinear residual (`frozen_selected_add_plus_res`, base = actual `selected_add` among all three additive candidates, base frozen with state-invariance check, residual head zero-init).
- Frozen fitter settings for every config/interface/seed: `hidden_dim=64`, `epochs=80`, `lr=1e-3`, `weight_decay=1e-3`, `capacity_tol=0.05`, `residual_rank=16`, `record_history=True`, `return_model_states=True`, Adam full-batch CE, per-epoch checkpoint choice by minimum source_select micro unclipped NLL, seeded initializations; no scheduler/dropout/augmentation. Source_train-only standardization; no target/assessment labels enter fitting, normalization, comparator selection, or temperature calibration.
- Comparator selection: source_select-only by stable unclipped group-macro NLL from frozen pools `UNI_POOL={unimodal_a,unimodal_b}`, `ADD_POOL={add_indep,add_joint,add_cap}`. Interaction models are never selected using assessment outcomes; all three interaction readouts are reported.
- Capacity matching: `add_cap` hidden dimension and `lowrank_bilinear` hidden/rank are deterministically chosen to match `int_erm` parameter count within 5% where feasible; exact counts/relative differences recorded per fold. `frozen_selected_add_plus_res` intentionally has fewer trainable residual parameters atop a frozen selected base; total and trainable counts and base identity are recorded; unavoidable difference documented.
- Every fold's train/selection/source assessment/target assessment metrics are computed with float64 NumPy from stored logits; source-only temperature scaling fits one finite scalar `T=exp(logT), logT∈[-3,3]` per model/fold by minimizing source_select micro unclipped NLL, then applies the fixed source-selected temperature to source_assess and target_assess without target tuning; boundary/near-flat flags recorded.

## 3. Frozen Metrics, Utilities, Contrasts, and Diagnostics

### 3.1 Primary and secondary metrics

- Primary: stable **unclipped group-macro NLL** (`nll_unclipped_group_macro`, lower/better). Secondary/sensitivities: unclipped micro NLL, balanced accuracy (`bacc`), macro F1, Brier score group-macro and micro, clipped NLL variants, per-class recall/NLL/ECE where computed, and source-selected temperature-scaled metrics/decompositions; all 10 standard TIL metric keys plus temperature diagnostics are persisted for both `source_assess` and `target_assess`.
- Per config/interface/seed/role: `R_uni=R(selected_uni)`, `R_add=R(selected_add)`, `R_int=R(int_erm)`, `R_lowrank=R(lowrank_bilinear)`, `R_residual=R(frozen_selected_add_plus_res)`; `U=R_uni-R_add`, `I_primary=R_add-R_int`, `M_primary=R_uni-R_int` with identity `M=U+I`; `I_lowrank=R_add-R_lowrank`, `I_residual=R_add-R_residual`. Temperature-scaled versions use scaled metrics (`U_temp`, `I_primary_temp`, `M_primary_temp`, `I_lowrank_temp`, `I_residual_temp`).

### 3.2 Factorial representation contrasts (all configs/domains and both roles; screening on source_assess)

For every contrast and interaction predictor `p` (primary `int_erm`; descriptive alternatives `lowrank_bilinear` and `frozen_selected_add_plus_res`), per config/seed/role:
- `pooling_official = X_p(R10) - X_p(R00)` (effect of native temporal features under official timing)
- `timing_global = X_p(R01) - X_p(R00)` (effect of corrected timing under global pooling)
- `combined_native_corrected = X_p(R11) - X_p(R00)` (full representation enrichment)
- `pooling_corrected = X_p(R11) - X_p(R01)`
- `timing_native = X_p(R11) - X_p(R10)`
- `factorial_interaction = X_p(R11) - X_p(R10) - X_p(R01) + X_p(R00)` (difference of pooling effects across timing, and of timing effects across pooling)

Here `X_p` includes `I_p`, `I_p_temp`; analogous contrasts for `U`, `M_primary`, and model NLLs are persisted descriptively. `pooling_official`, `timing_global`, and `combined_native_corrected` are the three predeclared **representation-enrichment contrasts** used for screening; all six are reported for all three interaction predictors and both roles.

### 3.3 EMAP and class-conditional re-pairing diagnostics (required, descriptive)

- **EMAP gap:** For each config/interface/seed, deterministic group-stratified subsets (`select_group_stratified_subset(group_id, max_n=300, seed=seed)`, frozen historical selector) on `source_assess` and `target_assess`; official EMAP reference `emap.py` applied to the `int_erm` logits grid on the exact identical subset; persist projected logits and original subset logits. EMAP gap = `NLL_group_macro(projected) - NLL_group_macro(original_subset_logits)` for each role; report mean and per-seed/per-domain values. No EMAP threshold is added post hoc.
- **Class-conditional re-pairing:** Frozen `apply_class_conditional_repairing_with_donors(bundle, seed=3000+seed, roles=(role,))` for `source_assess` and `target_assess` independently, with exact donors persisted and verified for permutation/role-closure/stratum/empirical-B-marginal preservation. Evaluate all models with repaired modality-B on repaired assessment roles; persist logits and compute CC shift `NLL_group_macro(repaired)-NLL_group_macro(original)` for selected models/int_erm/lowrank/residual; report means/ranges; diagnostic only, not a gate.
- **Group-level paired effects and seed variability:** for each config/interface/seed/role and comparisons `add_selected_vs_int_erm`, `uni_selected_vs_int_erm`, `add_selected_vs_lowrank_bilinear`, `add_selected_vs_frozen_selected_add_plus_res`, `uni_selected_vs_add_selected`, compute per-observation unclipped NLL differences and group means per group ID (vectors persisted privately); report seed-averaged per-group mean/sd/se/min/max/median/positive fraction and separate seed-level descriptive statistics (mean/sd/min/max/positive fraction), with unresolved physical group independence limitation preserved. No population/causal claims.

## 4. Frozen Practical Screening Criteria and Decision Rules

Screening is a **development qualification screen, not confirmatory inference**. All criteria are evaluated per configuration on `source_assess` (held-out source-domain assessment role used for source qualification); all corresponding `target_assess` values/contrasts are reported descriptively and do not alter the qualification decision. Means/counts use seeds `0..4`.

### 4.1 Representation-enrichment screen (primary interaction model `int_erm`)

For each contrast `C ∈ {pooling_official (R10-R00), timing_global (R01-R00), combined_native_corrected (R11-R00)}` and config, define per-seed `ΔI_s = I_primary(R_new,s)-I_primary(R_ref,s)`, `ΔI_temp_s = I_primary_temp(R_new,s)-I_primary_temp(R_ref,s)`, `ΔU_s = U(R_new,s)-U(R_ref,s)`, `ΔM_s = M_primary(R_new,s)-M_primary(R_ref,s)`. The config satisfies contrast C iff **all four**:
1. `mean_s ΔI_s >= 0.02` **and** `mean_s I_primary(R_new,s) >= 0.02`;
2. positive `ΔI_s` in `>= 4/5` seeds (`count(ΔI_s > 0) >= 4`);
3. `mean_s ΔI_temp_s > 0.0` (positive after source-only temperature calibration);
4. `mean_s ΔM_s >= 0.02` **and** `mean_s ΔI_s >= mean_s ΔU_s` (improvement is not explained solely by better unimodal or additive utility: total multimodal utility increases and interaction-specific gain is at least as large as the U-component change).

`representation_screen` is TRUE iff at least one of the three predeclared contrasts satisfies all criteria in **at least 2 of 3 configurations**.

### 4.2 Readout-accessibility screen under R00 (alternative interaction predictors)

For each alternative `alt ∈ {lowrank_bilinear, frozen_selected_add_plus_res}` under R00, per config/seeds on source_assess define `ΔI_s = I_alt(R00,s)-I_primary(R00,s) = R(int_erm)-R(alt)`, `ΔI_temp_s = I_alt_temp(R00,s)-I_primary_temp(R00,s)`, `ΔU_s=0`, `ΔM_s=ΔI_s`. The config satisfies alt iff **all four**:
1. `mean_s ΔI_s >= 0.02` **and** `mean_s I_alt(R00,s) >= 0.02`;
2. positive `ΔI_s` in `>= 4/5` seeds;
3. `mean_s ΔI_temp_s > 0.0`;
4. `mean_s ΔM_s >= 0.02` and `mean_s ΔI_s >= mean_s ΔU_s` (with same selected additive/unimodal comparators under R00, additive utility change is zero by construction; absolute positivity is required in criterion 1).

`readout_screen` is TRUE iff at least one alternative satisfies all criteria in **at least 2 of 3 configurations**.

### 4.3 Exact final decision precedence

1. If any mandatory implementation/fidelity/provenance/replay/non-negativity/capacity/identity verification fails, or faithful execution exceeds authorized ceilings and cannot complete → **`IMPLEMENTATION OR BENCHMARK BLOCKED`**.
2. Else if `representation_screen` AND `readout_screen` → **`MIXED OR INCONCLUSIVE EVIDENCE`**.
3. Else if `representation_screen` → **`REPRESENTATION-DEPENDENT INTERACTION LOSS SUPPORTED`**.
4. Else if `readout_screen` → **`READOUT-LIMITED INTERACTION ACCESSIBILITY SUPPORTED`**.
5. Else define `partial_signal` as any of: (a) any predeclared representation contrast has positive mean source `ΔI_s > 0` in any configuration; (b) any readout alternative under R00 has positive mean source `ΔI_s > 0` in any configuration; (c) any representation contrast or readout alternative has positive mean target-assess `ΔI_s > 0` in any configuration. If `partial_signal` → **`MIXED OR INCONCLUSIVE EVIDENCE`**.
6. Else → **`INTERACTION PRESERVATION HYPOTHESIS NOT SUPPORTED ON HAC`**.

The last decision means the frozen diagnostic does not support representation/readout interaction-preservation hypotheses on HAC; **it is not a claim that the dataset contains no interaction information** merely because tested models fail. No threshold may be weakened, no subset searched after scoring, and no target-informed tuning is permitted.

## 5. Planned Private Persistence, Verification, and Resource Plan

- Private artifacts under `acmmm-data/til1p-results/assessment_v1/`: per-fold model states/normalization stats/histories (`model_states_v1/`), all role/intervention prediction logits, donor arrays, EMAP projected/original subset logits, group-paired vectors, normalized configuration/capacity/selection/temperature/metrics/contrasts/gates, and public-safe aggregate results. No raw recordings, private manifests, individual predictions, or checkpoints committed.
- P4 independent replay will import no production baseline/metric/runner/selection code, recompute metrics/decompositions/selection/temperature/contrasts/screening/decision/receipt checks in float64, verify representative forward predictions from saved states, and run fail-closed negative tests (identity/timing/leakage/comparator/missing config/non-finite/corrupted receipts); complete TIL and ACM MM test suites.
- Resource ceilings: TIL-1P cumulative `4` A6000 GPU-hours, `16` CPU-core-hours, `10 GiB` additional storage, max 2 concurrent A6000 GPUs, zero new datasets/checkpoints. Used through P2: Slurm CPU `1.5705` core-hours, GPU `0.2953` hours, private storage `~0.78 GiB`. P3/P4 are CPU-only readout fitting/replay; execution will be monitored and stopped/reported if projected to exceed remaining ceilings.
- Freeze binding/hashes: feature interface manifest SHA `2bdb2010...`; model file SHA `54a01e47...`; this document is the frozen P3 contract and must not be changed after assessment scoring begins.
