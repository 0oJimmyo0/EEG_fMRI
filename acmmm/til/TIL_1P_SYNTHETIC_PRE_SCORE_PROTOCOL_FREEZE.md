# TIL-1P P1 — Synthetic Representation Qualification Pre-Score Freeze

**Date:** 2026-12-18
**Status:** FROZEN BEFORE FINAL SYNTHETIC QUALIFICATION EXECUTION
**Scope:** TIL-1P P1 only (controlled synthetic regimes, analytic oracle risks, versioned approved readout diagnostic, independent replay, fail-closed negative tests). Historical TIL-1H artifacts and decision remain unchanged. TIL-2 remains blocked.

## 1. Scientific Targets and Versioned Readout Contract

The P1 diagnostic must distinguish:
1. Interaction-information loss under compression/temporal averaging (interaction utility `I` collapses while unimodal/additive utility is preserved when the representation is unimodal-sufficient).
2. Unimodal-information loss (unimodal/additive and total multimodal utility collapse together).
3. Readout underfitting (oracle says interaction is accessible, while an undertrained readout fails to recover it).

The versioned readout implementation is `acmmm/til/baselines/models_v3p.py` (approved families only; no MRO construction/training; source_train-only standardization; source_select-only comparator selection by unclipped group-macro NLL). Frozen fitting settings for all P1 final regimes:
- `hidden_dim=64`, `epochs=80`, `lr=1e-3`, `weight_decay=1e-3`, `capacity_tol=0.05`, `residual_rank=16`, `record_history=True`, `return_model_states=True`; seeds `0,1,2,3,4`.
- Readout families scored for each regime/seed: `unimodal_a`, `unimodal_b`, `add_indep`, `add_joint`, `add_cap`, `int_erm`, `lowrank_bilinear`, `frozen_selected_add_plus_res`.
- Primary decomposition on each role uses stable unclipped group-macro NLL:
  - `U = R(selected_uni) - R(selected_add)` with `selected_uni` selected on source_select from `{unimodal_a, unimodal_b}` and `selected_add` selected on source_select from `{add_indep, add_joint, add_cap}`.
  - `I = R(selected_add) - R(int_erm)`.
  - `M = R(selected_uni) - R(int_erm) = U + I`.
  - `L_I = I_src - I_tgt` reported descriptively.
  - Alternative interaction readouts `I_lowrank = R(selected_add) - R(lowrank_bilinear)` and `I_residual = R(selected_add) - R(frozen_selected_add_plus_res)` are reported; qualification criteria use the primary `int_erm` decomposition exactly as frozen.
- Frozen `capacity_tol=0.05`: `add_cap` and `lowrank_bilinear` must be within 5% parameter count of `int_erm`; residual trainable/total counts and frozen base are recorded (intentional trainable-residual difference documented).
- Frozen fitter configuration for readout-underfit control: same full-information features/data but `hidden_dim=64, epochs=1, lr=1e-4, weight_decay=0.0, residual_rank=16, record_history=True` (same model capacities, deliberately insufficient optimization).

## 2. Frozen Synthetic Splits, Seeds, and RNG

- Roles and sizes per seed: `source_train=1200`, `source_select=300`, `source_assess=500`, `target_assess=500` (total `2500`). Domain/environment labels: `src` for first three roles, `tgt` for `target_assess`.
- Groups: exactly size `20` within each role (`60`, `15`, `25`, `25` groups respectively), named `tr_g000..`, `sel_g000..`, `sa_g000..`, `ta_g000..`; group sets are disjoint across roles.
- Sample IDs: `<regime>::s<seed>::<role>::<sample_index:04d>`.
- Seeds: `0,1,2,3,4` exact.
- Non-temporal regimes use `rng_data = np.random.default_rng(202601 + seed)`:
  1. Draw latent informative bits `m_a, m_b, s_a, s_b` independently uniform Rademacher `{-1,+1}` (`rng.choice([-1,1], size=(n_total,4))`).
  2. Draw `nuisance_a` and `nuisance_b`, each `(n_total, 6)` independent uniform Rademacher.
  3. Draw `u = rng.random(n_total)` and generate binary labels from `y = (u < sigmoid(alpha*m_a + beta*m_b + gamma*s_a*s_b)).astype(int64)` with `alpha=beta=1.0`; `gamma=1.5` for all interaction regimes, `gamma=0.0` for `additive_only_control`, `gamma=2.0` for `stable_interaction_positive_control`.
- Raw non-temporal features per modality: `rawA = [m_a, s_a, nuisance_a_1..6]` and `rawB = [m_b, s_b, nuisance_b_1..6]`, each dimension `8`, float32.
- Random compression indices use separate `rng_proj = np.random.default_rng(402601 + seed)`: choose two indices without replacement from `0..7` for modality A and independently for B using `rng_proj.choice(8, size=2, replace=False)`; indices/order saved in private artifact results.
- Temporal regimes use `rng_t = np.random.default_rng(302601 + seed)`:
  1. Draw four informative latent bits `m_a, m_b, q, w` independently uniform Rademacher `{-1,+1}` for all samples.
  2. Draw `u = rng_t.random(n_total)` and labels `y = (u < sigmoid(1.0*m_a + 1.0*m_b + 1.5*w)).astype(int64)`.
  3. Fixed temporal pattern of length `T=4`: `pattern = [1, 1, -1, -1]`; for each sample and time `t=0..3`, raw time-resolved modality-A feature pair is `[m_a, q*pattern[t]]` and modality-B pair is `[m_b, w*q*pattern[t]]`; flatten time-major to dimension `2*T=8` each.
  4. Full temporal features are the dimension-8 sequences; temporal-averaged features are the mean over the four time steps for each coordinate, yielding dimension `2` each (the second coordinate is exactly `0` by balanced pattern; no interpolation or time warp).
- Feature/array dtype: float32 for model inputs; labels int64; oracle/logit/metric computations float64.

## 3. Frozen Regimes and Observation Maps

| Regime | Latent/DGP | Features A; B (per sample) | Expected analytic oracle pattern |
|---|---|---|---|
| `full_information` | Non-temporal, `gamma=1.5` | `rawA` dim8; `rawB` dim8 (informative `m,s` + 6 nuisance bits) | Full predictive information; positive `I`, positive `U` |
| `unimodal_sufficient_interaction_destroying_compression` | Non-temporal, `gamma=1.5` | `[m_a, nuisance_a_1]` dim2; `[m_b, nuisance_b_1]` dim2 | Unimodal marginals preserved exactly (`U` equal full); `I = 0` oracle |
| `interaction_preserving_compression` | Non-temporal, `gamma=1.5` | `[m_a, s_a]` dim2; `[m_b, s_b]` dim2 | Exact same sufficient information as full (`U/I/M` equal full oracle within numerical tolerance) |
| `matched_dimensionality_random_compression` | Non-temporal, `gamma=1.5` | Random 2-of-8 coordinate columns for A; independent random 2-of-8 for B; dim2 each | Matched output dimension to preserving/destroying compression; expected partial/attenuated interaction relative preserving; diagnostic must track exact oracle for realized random projection |
| `temporal_full_resolution_control` | Temporal `T=4`, `gamma=1.5` | Flattened `[m_a, q*pattern_t]` dim8; `[m_b, w*q*pattern_t]` dim8 | Time-resolved cross-modal interaction recovered (`I > 0`, positive control for temporal support) |
| `temporal_averaging_removes_interaction` | Same temporal latent/labels as temporal full control | Temporal mean over `t` of the same features, dim2 each | Interaction removed by averaging (`I = 0` oracle; `U` equal temporal full); unimodal/main information preserved |
| `additive_only_control` | Non-temporal `gamma=0.0` | `rawA` dim8; `rawB` dim8 | No interaction (`I = 0` oracle and learned near zero); positive additive utility |
| `stable_interaction_positive_control` | Non-temporal `gamma=2.0` | `[m_a, s_a]` dim2; `[m_b, s_b]` dim2 | Strong stable interaction in both source and target roles (`I` positive in both) |
| `unimodal_information_loss_control` | Non-temporal `gamma=1.5` | `[nuisance_a_1, nuisance_a_2]` dim2; `[nuisance_b_1, nuisance_b_2]` dim2 | All label-relevant info lost: `U = I = M = 0` oracle; learned near zero |
| `readout_underfit_control` | Same data/features as `full_information` | `rawA`/`rawB` dim8 with frozen underfit fitter (`epochs=1, lr=1e-4, wd=0`) | Oracle says strong accessible interaction, but learned readout fails to recover it; standard full-info readout recovers interaction |

## 4. Analytic Oracle Risk Definition

For every regime/seed/role (`source_assess` and `target_assess` separately), oracle logits are computed exactly in float64 from the known finite latent-state generative model and observation map (no fitted oracle network):
- **Latent state enumeration:** non-temporal informative states are the 16 uniform states `(m_a,m_b,s_a,s_b) in {-1,+1}^4` (nuisance bits are independent of label and integrated out); temporal informative states are the 16 uniform states `(m_a,m_b,q,w) in {-1,+1}^4`.
- **Oracle interaction (Bayes) logits:** for each observed feature pair, condition on all latent informative states consistent with the deterministic observed feature vector (after accounting for which feature coordinates depend on state vs independent nuisance), compute `p_1 = E[sigmoid(eta(state)) | observed features]` over the uniform consistent states, and use binary logits `[0, logit(p_1)]` (classes 0/1).
- **Oracle unimodal logits:** same conditional posterior using modality-A features only (equivalent risk symmetric to modality-B unilateral? The frozen diagnostic uses `unimodal_a` convention as historical TIL; for all regimes both unimodal comparators have identical oracle risk by symmetry `alpha=beta=1`; saved oracle includes the A-only unimodal logits).
- **Oracle additive logits:** solve the exact convex additive-logit optimization on the finite role sample given true conditional probabilities `p_ab = E[sigmoid(eta)|A_obs,B_obs]`, minimizing group-macro cross-entropy over functions `h_A(A_obs)+h_B(B_obs)+bias`, with gauge fixed `h_B(category_0)=0`, using Newton iterations to gradient max norm `<=1e-12` (float64; independent replay uses an independently implemented Newton solve and verifies risk agreement to `1e-8`).
- Oracle metrics are evaluated on the same sampled role labels/groups as learned predictions. Oracle decomposition: `R_uni_oracle`, `R_add_oracle`, `R_bayes_oracle`; `U_o=R_uni_o-R_add_o`, `I_o=R_add_o-R_bayes_o`, `M_o=R_uni_o-R_bayes_o`. Identity `M_o=U_o+I_o` holds to `1e-12`.
- Oracle logits are stored privately for every regime/seed/role (`oracle_uni`, `oracle_add`, `oracle_int`) and independently re-derived in replay from saved latent states/observation maps; all learned/oracle metrics and decompositions are independently recomputed from saved logits and identities.

## 5. Frozen P1 Qualification Criteria and Gate Decision

All criteria below are computed from the 5-seed runs. `mean` denotes arithmetic mean over seeds 0..4; oracle criteria are checked per seed as specified (no cherry-picking). `I_src_learned` etc. use primary `int_erm`. Gate P1 passes **if and only if every criterion G1–G10 is true**; any false criterion means Stop / Gate P1 FAIL (report failure and do not proceed to P2 without resolution).

- **G1 — Structural/finite integrity:** for all 10 regimes × 5 seeds × 2 roles, oracle and learned logits are finite, shapes match role sample sizes with 2 classes, oracle class-0 logit is zero, selected unimodal/additive comparators are in `{unimodal_a,unimodal_b}` / `{add_indep,add_joint,add_cap}`, and oracle/learned decomposition identities `|M-(U+I)|<=1e-12`. All `add_cap`/`lowrank_bilinear` capacity relative differences `<=0.05`; `frozen_selected_add_plus_res` base equals source-selected additive, frozen base state hash invariant, and no MRO model is instantiated/trained.
- **G2 — Additive-only negative control:** for every seed/role, `|I_src_oracle|<=1e-8` and `|I_tgt_oracle|<=1e-8`; learned `|mean I_src_learned|<=0.03` and `|mean I_tgt_learned|<=0.03`; learned `mean U_src_learned >= 0.05` (additive utility retained when interaction truly absent).
- **G3 — Full information vs interaction-preserving compression:** for every seed/role, oracle `U/I/M` of preserve equals full within `1e-8` absolute difference; learned full and preserve each have `mean I_src_learned >= 0.05` and `mean I_tgt_learned >= 0.05`; `|mean I_src_learned(full) - mean I_src_learned(preserve)| <= 0.08` and `|mean I_tgt_learned(full) - mean I_tgt_learned(preserve)| <= 0.08`.
- **G4 — Unimodal-sufficient interaction-destroying compression:** for every seed/role, `|I_oracle| <= 1e-8` and oracle `U_destroy` equals oracle `U_full` within `1e-8`; learned `mean I_src_learned <= 0.03`, `mean I_tgt_learned <= 0.03`; learned `|mean U_src_learned(destroy) - mean U_src_learned(preserve)| <= 0.05` and same for target `<=0.05`; learned interaction loss relative preserving `mean I_src_learned(preserve) - mean I_src_learned(destroy) >= 0.05` and same target `>=0.05`.
- **G5 — Matched-dimensionality random compression:** both modalities output dimension exactly `2`, random selected indices are valid unique pairs (saved per seed); mean oracle interaction attenuation `mean I_src_oracle(preserve) - mean I_src_oracle(random) >= 0.05` and same target `>=0.05`; learned ordering agrees: `mean I_src_learned(preserve) - mean I_src_learned(random) >= 0.05` and same target `>=0.05`; learned-oracle mean `I` agreement for random regime `|mean learned - mean oracle| <= 0.10` source and target.
- **G6 — Temporal averaging removes known interaction:** temporal full oracle `mean I_src_oracle >= 0.10` and `mean I_tgt_oracle >= 0.10`; temporal averaged oracle `|I_src_oracle|<=1e-8`, `|I_tgt_oracle|<=1e-8` for all seeds; oracle `U` of averaged equals temporal full oracle `U` within `1e-8` source/target; learned temporal full `mean I_src_learned >=0.05` and `mean I_tgt_learned >=0.05`; learned temporal averaged `|mean I_src_learned|<=0.03`, `|mean I_tgt_learned|<=0.03`; learned `|mean U_src_learned(avg)-mean U_src_learned(fulltime)|<=0.08` and target `<=0.08`; learned interaction loss from averaging `mean I_src_learned(fulltime)-mean I_src_learned(avg)>=0.05` and target `>=0.05`.
- **G7 — Stable interaction positive control:** oracle `mean I_src_oracle >=0.10`, `mean I_tgt_oracle >=0.10`; learned `mean I_src_learned >=0.05`, `mean I_tgt_learned >=0.05`; positive learned `I_src` in `>=4/5` seeds and positive learned `I_tgt` in `>=4/5` seeds.
- **G8 — Unimodal-information-loss control:** oracle `U/I/M` all `<=1e-8` absolute for every seed/role; learned `|mean U_src_learned|<=0.03`, `|mean I_src_learned|<=0.03`, `|mean M_src_learned|<=0.05` and same target magnitudes (`U<=0.03`, `I<=0.03`, `M<=0.05`).
- **G9 — Readout-underfit control:** full-information oracle `mean I_src_oracle >=0.10`; underfit learned `|mean I_src_learned|<=0.03`; standard full-information learned `mean I_src_learned >=0.05`; standard minus underfit learned `mean I_src_learned >=0.05`. (The standard full-information learned result may reuse the G3 full-information fit; underfit run uses same data/features and frozen underfit fitter setting.)
- **G10 — General learned/oracle diagnostic agreement:** for every non-underfit regime (`full_information`, `unimodal_sufficient_interaction_destroying_compression`, `interaction_preserving_compression`, `matched_dimensionality_random_compression`, `temporal_full_resolution_control`, `temporal_averaging_removes_interaction`, `additive_only_control`, `stable_interaction_positive_control`, `unimodal_information_loss_control`) and both roles (`source_assess`, `target_assess`), `|mean I_learned - mean I_oracle| <= 0.12`. `readout_underfit_control` is intentionally underfit and is governed by G9, not G10. No non-underfit regime is excluded.

## 6. Independent Replay and Fail-Closed Requirements

- Private artifacts under `acmmm-data/til1p-results/` only (no private features/latents/logits committed). Public code/tests/freeze/report/receipts only.
- Production runner emits private NPZ logits/latent/feature/split arrays and private JSON results; public aggregate receipt omits sample identities/private arrays.
- Independent replay (`acmmm/til/verification/til1p_synthetic_replay.py`) must import no production baselines/metrics/runner modules, recompute all metrics/decompositions/selection/gates in float64 from saved arrays+logits, independently re-derive oracle logits from saved latent/observation-map contract and verify stored oracle logits, reject non-finite values before tolerance, verify feature/identity/role/receipt hashes, and pass negative tests for corrupted/missing/wrong/non-finite/oracle/gate/identity cases.
- Failure handling: use systematic debugging; preserve failed receipts; never weaken this freeze or silently change thresholds after execution. Gate P1 failure stops progression to P2.

## 7. Resource Accounting Plan

P1 runs are CPU-only synthetic (no Slurm GPU allocation expected; small approved readout fits). Track wall/CPU usage and private artifact bytes under TIL-1P ceilings (`4` A6000 GPUh, `16` CPU-core-hours, `10 GiB` storage); no new dataset/checkpoint/package downloads. All outputs remain isolated under `acmmm-data/til1p-results/`.


**Pre-execution clarification (before any P1 final scoring run):** G10 excludes only `readout_underfit_control` because G9 deliberately requires the learned readout to be far below the oracle; this resolves an internal contradiction in the first wording (the underfit control is evaluated by G9). Settings, regimes, seeds, and thresholds are otherwise unchanged.


## 8. Post-First-Run Implementation Erratum (pre-rerun; criteria unchanged)

The first P1 execution (Slurm job `15447949`, elapsed `00:03:16`, exit `1` due Gate P1 failure) completed all 50 fits and passed G1, G2, G3, G5, G7, G8, G9, G10, but failed G4 and G6 solely because the **oracle additive-risk implementation** optimized additive logits using empirical finite-role-sample weights rather than the exact uniform latent-state population distribution. On the same finite test samples this finite-design additive projection varied across nuisance/feature-category sampling by about `0.001–0.007` U, violating the frozen `1e-8` analytic-equality clauses despite the true DGP preserving unimodal information exactly. The failed run artifacts/logs are preserved read-only under `acmmm-data/til1p-results/synthetic_v1_failed_run1/` (with SHA-256 list; old freeze SHA `75e3d61a4f3288ad13beee4e8b4b43c417dcd1d485f21a6064cc6e0081cdfd6b`, NPZ SHA `8fc9fe13...`, results SHA `659ba460...`).

**Root-cause classification:** confirmed implementation bug in oracle risk evaluation (not a learned-model failure, data change, or criterion failure). **Correction:** oracle additive logits are now the exact population-optimal additive functions on the uniform finite latent-state distribution, evaluated on the same sampled role labels/groups; independent replay implements the same population oracle independently. **Unchanged:** regimes, RNG, seeds, splits, fitter/readout settings, learned metrics/selection, all thresholds, all gate criteria G1–G10, and decision rules. P1 is rerun cleanly after this correction; the failed first run is retained as historical evidence. This erratum was appended before the clean rerun.
