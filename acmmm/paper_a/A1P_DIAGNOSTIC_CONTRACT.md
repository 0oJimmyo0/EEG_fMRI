# A1-P Diagnostic Contract (Paper A, version 1)

**Date:** 2026-12-19  
**Branch / Worktree:** `codex/acmmm-audit` / `.work/acmmm-audit`  
**Expected/Verified Base HEAD:** `b49317d9fe384911a5b49afcc2709d398ed4f705`  
**Contract ID / Schema:** `paper_a_a1p_diagnostic_v1`  
**Status:** **FROZEN BEFORE SYNTHETIC VERIFICATION EXECUTION.** This versioned contract is additive to and does not overwrite A0 or historical TIL specifications. It authorizes only reusable implementation, synthetic verification, public-safe receipts, and documentation under `acmmm/paper_a/`; it does **not** authorize real-data training, assessment rescoring, dataset/checkpoint acquisition, sealed-partition access, literature review, TIL-2, A1-Q, or A1-E.

## 1. Scope and Provenance

Reuse the verified existing TIL components at the base commit:

| Component | Path | SHA-256 |
|---|---|---|
| Approved-only readout implementation | `acmmm/til/baselines/models_v3p.py` | `54a01e47f2f184785db0fc80ebe557f2f5238ceb9d395100dac7e5e34e0df1aa` |
| Hardened EMAP/subset helpers | `acmmm/til/baselines/models_v2.py` | `976d1f852ac203dff5f59b8ec5be129709e97695adb04782f3c4f2452f52a346` |
| Official-EMAP loader / interaction model | `acmmm/til/baselines/models.py` | `00cb74021c9d02844553f35ad201204d174c4fd1741a5113d14a7fe810a78494` |
| Dependence interventions | `acmmm/til/diagnostics/interventions.py` | `e436e84104c22e59150e91316c1f57786309deec33d8028c231d87c37ac8a786` |
| Verified donor/intervention checker | `acmmm/til/diagnostics/til1h_hac_runner.py` | `c46e7742e7951b39714fde2ce479761ddea464d0efa515c07764c5aa629bd5a3` |
| TIL-1H corrected synthetic fixtures | `acmmm/til/diagnostics/til1h_synthetic_qual.py` | `50766d0aa0181dfee3f4c3aa31075ea7cf86b3d42bfffe2148d99386457d2496` |
| TIL-1P corrected synthetic fixtures | `acmmm/til/diagnostics/til1p_synthetic_qual.py` | `f48b7c3ac7c6e2369097ffa4973c692e521ff31a8cd3ce5ce6088b4c11c9bd3e` |
| TIL-1H independent synthetic replay reference | `acmmm/til/verification/til1h_synthetic_replay.py` | `9b64856a354f346b681ad59481546940d76cf0d2dae34ea8bb3c43e89669bb38` |
| TIL-1P independent synthetic replay reference | `acmmm/til/verification/til1p_synthetic_replay.py` | `dcca7dce2a3e49476bfb20e0f1b9f56d0de1513ff20bbec6bb2a3da62e6f8cdf` |
| TIL-1P independent HAC replay reference | `acmmm/til/verification/til1p_hac_replay.py` | `09f941df02b47a81ab56c7eea5e579412ca148341ef36f8b699a1ffc9ed4b61b` |
| Four-role bundle schema | `acmmm/til/protocols/schema_v2.py` | `325d980e75049b391ec0493d0906e6d80f9270583db8f9ba983e0671a2e0fb75` |
| Official EMAP reference file | `acmmm-data/til-refs/EMAP_EMNLP2020/emap.py` | `7596430f0e66883bde53310c8c85ca15809abfdaa5e2f99db638248ebc82014e` |

No new learning architecture is introduced. `acmmm/paper_a/adapter.py` is a thin benchmark-independent orchestration layer around these verified components.

## 2. Contract Definitions

### 2.1 Roles, manifests, and isolation

A diagnostic bundle contains rows with: `sample_id` (unique), `group_id`, `environment_id`, paired finite 2-D features `modality_a [N,d_a]` and `modality_b [N,d_b]` (`d_a,d_b >= 1`; arbitrary dimensions), integer class `target` in `[0, C-1]` (`C >= 2`, binary and multiclass supported), `split_role`, `n_classes=C`, and non-empty provenance.

Allowed roles:

1. `source_train` — model fitting and normalization statistics only.
2. `source_select` — checkpoint/comparator selection and scalar temperature calibration only.
3. `source_assess` — source-side diagnostic evaluation only.
4. `development_assess` — development evaluation only (not used for fitting/selection/calibration).
5. `confirmation_assess` — prospective confirmation evaluation only, locked by default; evaluated only with explicit `confirmation_authorized=True` after model/comparator/calibration freeze. It never enters fitting, normalization, comparator selection, or calibration.

Validation is fail-closed:

- Required for a full diagnostic run: non-empty `source_train`, `source_select`, `source_assess`, `development_assess`; `confirmation_assess` may be omitted or present; if present it stays locked unless explicitly authorized.
- Role group sets must be pairwise disjoint; any group shared across roles raises `Role/group leakage`.
- Duplicate `sample_id`s, non-finite features, invalid labels, invalid roles, shape/length mismatch, or non-2-D features raise before fitting.
- `n_classes=2` and `n_classes>2` must both work without hard-coded class counts in metrics/forward/replay.
- All compared models/interfaces use exactly the same role rows/sample support.

### 2.2 Exact stable group-macro NLL and metrics

For finite logits `z_i in R^C` in float64 and target `y_i`:

```
m_i = max_c z_{i,c}
logsumexp(z_i) = m_i + log(sum_c exp(z_{i,c} - m_i))
ell_i = logsumexp(z_i) - z_{i,y_i}          # unclipped, exact stable NLL
micro NLL = mean_i ell_i
group-macro NLL = mean_{g in unique(groups)} mean_{i: g_i=g} ell_i
class-balanced NLL = mean_{c present} mean_{i: y_i=c} ell_i
```

Primary metric is **unclipped group-macro NLL**. Clipped NLL (`p_true` clipped to `[1e-7, 1-1e-7]`) is a separate sensitivity only. Persist micro/group/class-balanced unclipped and clipped NLL, Brier micro/group, balanced accuracy (`bAcc`), and macro-F1; all computed in float64 from finite logits. Any non-finite logit/metric or invalid shape/label raises before tolerance checks. Decomposition identity must hold to `<=1e-12`:

```
U = R(selected_uni) - R(selected_add)
I = R(selected_add) - R(int_erm)
M = R(selected_uni) - R(int_erm) = U + I
```

Positive `I` means the interaction model has lower (better) NLL than the source-selected additive comparator. Report raw and calibrated (`U_temp`, `I_temp`, `M_temp`) decompositions separately; also report alternative interaction readouts (`I_lowrank`, `I_residual` and calibrated variants) using the same `selected_add`.

### 2.3 Source-only selection, normalization, and calibration

- **Normalization:** per-feature mean/std computed from `source_train` only, floor `std >= 1e-6`; no assessment/select/confirmation values enter.
- **Model fitting/checkpoint:** all approved families fit on `source_train`; epoch checkpoint chosen by minimum `source_select` micro unclipped NLL; no assessment/confirmation labels used.
- **Comparator pools:** `UNI_POOL = {unimodal_a, unimodal_b}`; `ADD_POOL = {add_indep, add_joint, add_cap}`. `selected_uni = argmin UNI_POOL` and `selected_add = argmin ADD_POOL` on `source_select` group-macro unclipped NLL only. Interaction models are never selected by assessment outcomes.
- **Calibration:** per model, fit one scalar temperature `T=exp(logT)` on `source_select` only with `logT in [-3,3]` minimizing source_select micro unclipped NLL. Persist `temperature`, `log_temperature`, optimum/raw/bounds objectives, boundary flag (`|logT| >= 2.99`), near-flat flag, and raw/scaled metrics. No development/confirmation calibration. Temperature is fit for all approved models including selected comparators and interaction models. Temperature leaves bAcc/F1 invariant but changes NLL/Brier; report both raw and calibrated decompositions.
- **Capacity contract:** reuse `models_v3p` parameter matching; `add_cap` and `lowrank_bilinear` within frozen `capacity_tol=0.05` of `int_erm` on every fold; residual predictor freezes the actual `selected_add` base, zero-initializes residual head, and verifies state invariance/base hash. Record trainable/total params, hidden widths, rank, relative parameter differences, feature dims, and fit config. Residual total/trainable counts are intentionally distinct and documented.

### 2.4 EMAP diagnostic contract and matched sample support

- Deterministic group-stratified subset selector from `models_v2.select_group_stratified_subset(group_id, max_n=300, seed=seed)`; persist `max_n`, `seed`, subset indices, subset size, and role/group metadata.
- EMAP contrasts use **identical subset rows** for original and projected logits within a role/seed; persist `original_int_erm_subset` and `projected_int_erm` on that exact subset.
- `EMAP_gap = NLL_group_macro(projected_int_erm) - NLL_group_macro(original_int_erm_subset)` on the same subset. Report subset size/hash, metrics, gap, raw and calibrated variants where applicable.
- **Independent projection replay:** replay must independently (a) recompute deterministic subset indices, (b) reconstruct the interaction MLP forward from saved model state and source_train-only normalization statistics on the subset raw features, (c) apply the hash-verified official `emap.py` reference to the independently formed grid, and (d) compare persisted projected logits and all EMAP metrics/gaps within tolerance. It must not trust stored projected logits without projection replay. Adapter and replay both use official `emap.py`, not a replacement operator.

### 2.5 Donor permutation and dependence intervention contract

Reuse `apply_class_conditional_repairing_with_donors` (CC: strata = environment × class) and `apply_group_conditioned_repairing_with_donors` (GC: strata = environment × group × class) from `acmmm/til/diagnostics/interventions.py` with separate seed per role/mode and `_verify_donor_and_intervention` from `til1h_hac_runner.py`.

For each role/mode, donor array `d` is a global length-`N` permutation and must satisfy:

- role closure: for role indices `R`, `d[i] in R` for all `i in R`;
- identity outside role: `d[i] == i` for `i not in R`;
- label/class invariance: `target[d] == target`;
- environment invariance: `environment_id[d] == environment_id`;
- group invariance for GC: `group_id[d] == group_id`;
- empirical modality-B marginal multiset preservation within role (row hashes equal);
- repaired modality B equals original modality B indexed by `d` on role;
- receipt counts consistent with donor: `n_total=|R|`, `n_changed = count(d[i] != i within R)`, `n_fixed_points = |R| - n_changed`, `changed_pair_fraction = n_changed / |R|`, `n_strata` = number of strata present in role, `n_eligible = sum(stratum sizes >= 2)`, `n_singleton_strata = sum(stratum sizes == 1)`, `effective_strata = number of strata with size >= 2`.

Validity/effectiveness rules (fail-closed):

- Any permutation/role-closure/class/environment/(group)/marginal violation raises `Invalid donor permutation`.
- If `n_eligible > 0` and `n_changed == 0`, raise `Identity-only donor intervention` (the intervention is a no-op on non-singleton eligible strata and cannot be used as an intervention).
- If `n_eligible == 0` (all strata singleton), identity donor is mathematically unavoidable: mark `status="ineffective_control"`, `effective=False`, `reason="no_eligible_strata"`, report `changed_pair_count=0`, `changed_pair_fraction=0.0`, `n_eligible=0`, `n_singleton_strata=n_strata`, and do not claim any intervention effect (predictions/shift must be exactly zero/identity).
- Otherwise `effective=True`, `status="effective"`, report changed-pair fraction and eligible/singleton strata; evaluate all models with repaired modality B and report `repair_NLL - original_NLL` per model/role/seed.

Donor diagnostics are descriptive unless a separately frozen protocol declares them a gate.

### 2.6 Development vs prospective confirmation, and interaction utility vs information-theoretic synergy

- `development_assess` may be inspected during development diagnostics, but `confirmation_assess` remains locked until explicit authorization after model/comparator/calibration/protocol freeze. Adapter outputs report both roles separately and record `confirmation_locked`/`confirmation_authorized`; no fitting/selection/calibration ever reads confirmation labels/features. Verification tests mutate development/confirmation rows and confirm fitted states, normalization, comparator selection, and calibration are unchanged.
- **Interpretation boundary:** `I` is **model-dependent predictive interaction utility** on a specified finite sample/split: improvement of a specified interaction-capable model family over the specified source-selected additive comparator under the chosen feature/preprocessing/optimizer/calibration/metric. It is **not** Shannon mutual information, information-theoretic synergy/PID, co-information, a causal interaction effect, or an intrinsic dataset property. `M=U+I` is an exact algebraic decomposition of the selected NLL risks, not a decomposition of information in nature. Failed model utility never proves absence of interaction information.

## 3. Adapter API Requirements

Thin adapter under `acmmm/paper_a/` must expose:

1. `PaperABundle` (group-aware manifest validation + role isolation) and `DiagnosticConfig`.
2. `run_diagnostic(bundle, config)` → fitted model predictions, source-only normalization/calibration, raw/calibrated U/I/M + alternatives, capacity/parameter metadata, EMAP subset/projection/gap, donor-verified CC/GC diagnostics, per-seed/per-group summaries, structural gates, model states and receipts.
3. Arbitrary paired feature dims and binary/multiclass support.
4. Sample-size sensitivity helper (fixed assessment support, source-only group-stratified subsampling with class/group coverage checks) and model-capacity sensitivity helper (configurable hidden dims/capacity metadata, same evaluation rows), without new architectures.
5. `independent_replay.py`: no imports of production adapter/model/metric/evaluation modules (`acmmm.til`, `acmmm.paper_a.adapter`); independently recompute metrics, selection, temperatures/scaled metrics, decompositions, EMAP subset/projection/gap, donor validity/effectiveness/shifts, structural gates, and forward provenance from saved states/features; bind hashes of protocol code/fixtures/artifacts.
6. Public-safe aggregate receipts under `acmmm/paper_a/receipts/`; private synthetic predictions/states under external `acmmm-data/paper_a-a1p/` only. Never commit raw/private data, predictions, states, or credentials.

## 4. Frozen Synthetic Verification Settings

**Fixtures (reuse existing corrected TIL-1H/TIL-1P generators unchanged):**

- TIL-1P `til1p_synthetic_qual._generate_regime_data(regime, seed)` for:
  - `additive_only_control`
  - `stable_interaction_positive_control`
  - `unimodal_sufficient_interaction_destroying_compression`
  - `full_information` (standard and readout-underfit)
- TIL-1H `til1h_synthetic_qual._build_regime("2_additive", seed)` for TIL-1H additive/calibration fixture and `_pure_label_shift_fixture()` analytic calibration fixture.
- Roles for TIL-1P data: `source_train`, `source_select`, `source_assess` unchanged; fixture `target_assess` groups sorted and split deterministically by group-index parity into disjoint `development_assess` (even indices) and `confirmation_assess` (odd indices), preserving exact rows/features/labels/groups within each role. This enforces separate development and prospective confirmation roles with group-disjoint support. TIL-1H bundles use the same group-parity split for its `target_assess`; `development_assess` and `confirmation_assess` are reported separately.
- Ineffective re-pairing control: derived deterministic singleton-strata bundle from TIL-1H `2_additive` seed 0 rows with unique environment IDs per sample within roles, so every `(environment, class)` stratum is singleton (`n_eligible=0`), used only for donor intervention diagnostics, not model fitting.
- Seeds for main controls: `(0, 1)`.
- Standard fit config: `hidden_dim=64, epochs=80, lr=1e-3, weight_decay=1e-3, capacity_tol=0.05, residual_rank=16, record_history=True, return_model_states=True`; `n_classes=2`; `temperature_log_bounds=(-3,3)`; EMAP `max_n=300`, subset seed=`seed`; CC intervention seed=`3000+seed` (and GC smoke test seed=`4000+seed` separately if exercised); torch CPU deterministic/seeded as in `models_v3p`; single-thread `OMP/MKL/OPENBLAS/TORCH_NUM_THREADS=1` for CPU accounting.
- Readout-underfit config: `hidden_dim=64, epochs=1, lr=1e-4, weight_decay=0.0, capacity_tol=0.05, residual_rank=16, record_history=True, return_model_states=True` on `full_information` data (same fixture as standard full-information baseline).

## 5. Frozen Acceptance Criteria (checked by synthetic verification/replay)

The verification script must emit a public-safe receipt reporting each criterion; any failed criterion blocks completion. Criteria are evaluated using development and confirmation roles separately where applicable and seed means over `(0,1)`.

| ID | Criterion | Exact threshold |
|---|---|---|
| **S1** | Structural/metric/capacity integrity | All outputs finite; role/group/sample isolation passes; decomposition identities `<=1e-12`; `add_cap` and `lowrank_bilinear` relative param diffs `<=0.05` each fold; residual base equals `selected_add` and frozen invariant; approved-only families; binary and multiclass adapter smoke tests pass. |
| **S2** | Additive-only control (TIL-1P `additive_only_control`) | Mean learned `U_dev >= 0.05` and `U_conf >= 0.05` (or if confirmation mean <0.05, both dev/conf positive? No weakening: require both `>=0.05`); mean learned `|I_dev| <= 0.03` and `|I_conf| <= 0.03`. |
| **S3** | TIL-1H additive fixture (`2_additive` seed 0) | Learned `U_dev >= 0.05` and `|I_dev| <= 0.05`; calibration gates (S7) pass. |
| **S4** | Interaction-positive control (TIL-1P `stable_interaction_positive_control`) | Mean learned `I_dev >= 0.05` and `I_conf >= 0.05`; both seeds have `I_dev > 0` and `I_conf > 0`; no oracle requirement needed because learned control is primary. |
| **S5** | Interaction-destroying compression (TIL-1P `unimodal_sufficient_interaction_destroying_compression`) | Fixture oracle `|I|=0` (`<=1e-8`) and oracle `U` equals `full_information` oracle `U` within `1e-8` (fixture sanity); learned mean `|I_dev| <= 0.03`, `|I_conf| <= 0.03`, `U_dev >= 0.02`, `U_conf >= 0.02`. |
| **S6** | Readout-underfit control (TIL-1P `full_information` underfit vs standard) | Fixture full-information oracle `I_dev >= 0.10`; underfit learned mean `|I_dev| <= 0.03` and `|I_conf| <= 0.03`; standard full-information learned mean `I_dev >= 0.05`; standard-minus-underfit learned mean `I_dev >= 0.05`. |
| **S7** | Calibration sensitivity (TIL-1H analytic pure-label-shift fixture + adapter predictions) | TIL-1H `_pure_label_shift_fixture()["all_passed"] == True`; for adapter standard full-information selected_add and `int_erm`: temperature finite/positive, `logT in [-3,3]`, `objective_opt <= objective_at_T_1 + 1e-12`; 5× logit scaling preserves argmax exactly, `bacc` diff `==0`, `macro_f1` diff `==0`, increases unclipped group-macro NLL and Brier; raw/calibrated `U/I/M` finite with identity `<=1e-12`. |
| **S8** | Ineffective re-pairing control | All strata singleton; `n_eligible == 0`; `n_singleton_strata == n_strata`; `changed_pair_count == 0`; `changed_pair_fraction == 0.0`; `effective == False`; `status == "ineffective_control"`; `reason == "no_eligible_strata"`; repaired modality B and unimodal-A predictions exactly unchanged (`max abs diff == 0.0`). |
| **S9** | Independent replay, provenance, and fail-closed tests | Independent replay (no production adapter/model/metric imports; AST test) returns `status=="VERIFIED"`, core metric/selection/calibration/decomposition/EMAP-wave/gate value checks `>0`, `max_abs_diff_core <= 1e-6`; provenance forward/EMAP projection checks `>0`, `max_abs_diff_provenance <= 1e-4`; receipt SHA-256 recorded. All required negative tests pass: incorrect NLL, role/group leakage, assessment-informed fitting or selection, invalid donor permutations, identity-only interventions, nonfinite logits, incorrect EMAP subset identity, incorrect comparator selection, corrupted replay receipts (plus clean replay + no-production-import AST). Full `acmmm/paper_a/tests` suite passes exit 0. |
| **S10** | Public-safe delivery and resource bounds | No raw/private data, predictions, states, or credentials committed; public receipt contains aggregate results/hashes only; private synthetic artifacts under external `acmmm-data/paper_a-a1p/`; total A1-P CPU `<=2` CPU-core-hours (measured), GPU `0`, additional storage `<=200 MB`, zero downloads/checkpoints/packages, zero real-data training/rescoring. |

## 6. Resource and Stop Policy

- Ceilings: `<=2` CPU-core-hours measured across synthetic implementation verification, tests, and replay; `0` GPU-hours; `<=200 MB` additional storage; zero dataset/checkpoint/package downloads; no real-data training or assessment rescoring.
- If any acceptance criterion fails, stop and use `$systematic-debugging` to identify root cause; do not weaken frozen thresholds or silently change fixtures. Preserve failure logs/artifacts.
- Stop after A1-P. Do not start A1-Q or A1-E without explicit researcher approval. Candidate benchmarks (Hateful Memes, FakeAVCeleb, MUStARD backup) remain candidates only; no acquisition or positive-control claim is authorized.
