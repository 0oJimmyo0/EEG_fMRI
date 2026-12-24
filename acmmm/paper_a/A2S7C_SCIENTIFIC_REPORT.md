# ACM MM 2027 Paper A — A2-S7C Matched Nonlinear Fusion and Teacher-Quality Validation: Scientific Report

**Status:** `A2_S7C_COMPLETE_VERIFIED_STOP_AFTER_A2S7C`. **Starting HEAD:** `01634a8aca5cb04c590392a5b5c1e50e30bd708a` (`codex/acmmm-audit`). **Frozen config SHA-256:** `d824c2351c24b1b0a41c778bcd71efaa7b57508098f827b42e6fac18cbadd78e`. **Protocol freeze SHA-256:** `0670c6f87cbf55c3085d8b7fb61621fbcd932f83b5c07146633eeab3a4e06c78`.

**Scope:** matched nonlinear modality encoders (two-layer GELU encoders of width 11) across U1/U2/ADD/CONCAT/RES/Deep-LRTF/Deep-MIF on six qualified development dataset-tasks (CoMM share/synergy with 10 independent generation seeds; A2-S5 MOSI L+V, MOSI L+A, Enrico, UCI HAR with 5 grouped outer folds), d=32, full budget, three initialization seeds, training-only nested tuning. No sealed evaluation, new datasets, new feature extraction, backbone training, historical modification, package installs, A2-S7D or manuscript preparation.

## 1. Executive summary

- **Primary simultaneous reliance–utility disagreement (L>0 and U<0):** among **96** primary cells (6 tasks × 4 interaction architectures × 4 projections), **12** met strict adjusted-CI support and **12** met practical-both support (L>0, U<0 with both means beyond 0.005 nats in the required directions). Opposite-direction supported cells: **0**. All negative/inconclusive cells are retained in Section 5 and the aggregate tables.
- **Projection-retraining gap G=L−U (NLL(Pf)−NLL(ADD)):** practical positive G in **47/96** primary cells, practical negative G in **0/96**; remaining inconclusive. G=L−U max absolute numerical identity error `8.88e-16`.
- **KL distortion vs teacher-error alignment:** identity max error `1.54e-14`. Across primary cells, KL distortion mean is positive in 96/96 cells and teacher-error alignment is negative in 74/96 cells; the two components are reported separately in Section 5.3 so positive predictive distortion is not confused with teacher-error alignment.
- **D4 nonlinear ADD distillation contrasts:** among 72 primary contrasts (D4 vs D1/D2/D3), practical gap reduction in **7**, practical gap increase in **3**, remainder inconclusive.
- **Teacher-quality stratification:** training-only inner-CV validation defines competitive/noncompetitive and stable/unstable teachers; all units remain in primary analysis. Strata results are exploratory (M=384) and summarized in Section 5.5. Convergence: 840 outer models trained across 280 selection records; all final losses finite. Initialization seed mean-L SD across primary cells: mean 0.0206, max 0.2418 nats.

## 2. Data, matched nonlinear architectures, training and projections

- **Tasks and independent units:** CoMM `comm_share` (K=10) and `comm_synergy` (K=2) reuse A2-S4 cached features/metadata, 10 generation seeds as independent paired units, all allowed unbiased ordered test pairs, source-combo-disjoint historical inner folds; A2-S5 `mosi_lv`, `mosi_la` (K=2), `enrico_sw` (K=20), `har_ag` (K=6) reuse frozen splits, 5 grouped outer folds and development groups as independent units. Folds and initialization seeds are never treated as independent subjects.
- **Preprocessing:** A2-S5 uses the frozen training-only median-imputation/full-SVD PCA/score-standardization pipeline; CoMM uses exact A2-S4 training-prefix PCA on unique source images. D3/D4 use training features and frozen teacher logits only; no evaluation labels.
- **Architectures:** U1/U2 = single matched nonlinear encoder; ADD = two matched encoders with separate linear heads; CONCAT = two encoders + nonlinear fusion MLP; RES = ADD logits + nonlinear interaction residual with zero-initialized last layer giving exact zero-residual additive fallback; Deep LRTF and Deep MIF = matched nonlinear encoders feeding official MultiBench LowRankTensorFusion and MultiplicativeInteractions2Modal plus linear head. All architectures share identical encoder width 11; capacity matching relative deviations and parameter counts are in Table 1.

| K | ADD target | U1/U2 | CONCAT (rel dev) | RES (rel dev) | LRTF (rel dev) | MIF (rel dev) |
|---:|---:|---:|---|---|---|---|
| 2 | 1038 | 519 | 1042 (+0.004) | 1140 (+0.098) | 1045 (+0.007) | 1138 (+0.096) |
| 6 | 1134 | 567 | 1141 (+0.006) | 1227 (+0.082) | 1128 (-0.005) | 1146 (+0.011) |
| 10 | 1230 | 615 | 1231 (+0.001) | 1339 (+0.089) | 1238 (+0.007) | 1154 (-0.062) |
| 20 | 1470 | 735 | 1483 (+0.009) | 1576 (+0.072) | 1478 (+0.005) | 1502 (+0.022) |

- **Training:** AdamW full-batch, 4-point (learning_rate, weight_decay) grid, max 240 epochs, patience 30, inner 3-fold training-only early stopping/selection with fixed inner seed; outer refit with initialization seeds 42/1042/2042. D4 distills frozen centered teacher logits with the same ADD class and nested training-only selection.
- **Projections:** D1 evaluation-reference product-marginal EMAP; D2 training-reference product-marginal EMAP; both exact weighted-unique averaging with no sampling (verified equal to full-row and official formulas). D3 training-joint linear additive OLS; D4 training-joint nonlinear ADD-class logit distillation.

## 3. Task 1 mathematical verification

The appendix records the standard oracle additive bound (if Pf lies in C_add then L_P >= U_oracle), its finite-sample caveat for fitted ADD_hat, and the decomposition R(g)-R(f)=E[KL(p_f||p_g)]+E[(p_f-q)^T(g-f)] with an unbiased one-hot group-level estimator of the alignment term. No novel theorem is claimed. Math verifier checks: oracle_additive_bound_verified=True, finite_sample_caveat_detected=True, finite_sample_sample_oracle_bound_verified=True, kl_decomposition_identity_verified=True, kl_nonnegative_and_identity_residual=True, group_identity_verified=True, onehot_group_estimator_unbiased=True, emap_additive_projection_in_class=True, official_emap_source_hash_verified=True, official_emap_parity_verified=True. Finite-sample example draws where fitted ADD produced L<U_hat are preserved as evidence of why U_oracle differs from U_hat.

## 4. Task 2 architecture controls and outcome-blind pilot

Architecture controls passed all checks: matched_encoder_capacity_and_total_within_10pct=True, parameter_registration_all_archs=True, optimizer_coverage_all_archs_Ks=True, forward_manual_parity_all_archs=True, gradient_parity_all_archs=True, unimodal_feature_isolation=True, fused_models_use_both_modalities=True, exact_zero_residual_additive_fallback=True, interaction_archs_structurally_non_additive=True, additive_and_unimodal_zero_mixed_interaction=True, synthetic_xor_interaction_learned_by_interaction_archs=True, synthetic_xor_additive_control_cannot_fit=True, training_and_early_stopping_deterministic=True, early_stopping_state_restoration=True. Max manual-forward error 2.22e-16; max finite-difference gradient relative error 2.07e-10; residual fallback exact zero for K=2/6/10/20; synthetic XOR multi-start success counts per interaction architecture recorded in receipt (CONCAT/RES/LRTF/MIF each achieved NLL<0.15 on at least one start; ADD/U1/U2 could not fit, consistent with additive limitation).

Outcome-blind synthetic runtime/profile pilot ran on `cuda:0` before freezing: projected worst-case GPU **1.3851/12 h**, CPU **3.2702/24 core-h**, private storage **0.3580/4 GiB**. Projections used only synthetic random arrays; no real labels or outcomes were evaluated before freeze.

## 5. Task 3 evaluation results

### 5.1 Primary reliance–utility cells and projection reversals

| Task | Primary cells | strict L>0 & U<0 | practical-both | positive G | negative G |
|---|---:|---:|---:|---:|---:|
| comm_share | 16 | 5 | 5 | 12 | 0 |
| comm_synergy | 16 | 0 | 0 | 6 | 0 |
| mosi_lv | 16 | 0 | 0 | 4 | 0 |
| mosi_la | 16 | 0 | 0 | 4 | 0 |
| enrico_sw | 16 | 2 | 2 | 12 | 0 |
| har_ag | 16 | 5 | 5 | 9 | 0 |

Cell-level means and adjusted intervals for all 96 primary cells and all control cells are in `A2S7C_AGGREGATE_TABLES.md`. No cell is excluded; strict and practical counts above use the pre-specified primary family M=192 for L/U and M=96 for G with the 0.005-nat practical margin.

### 5.2 Projection-retraining gap and D4 nonlinear distillation contrasts

Primary D4 contrast counts: D4_PRACTICAL_GAP_INCREASE=3, D4_PRACTICAL_GAP_REDUCTION=7, INCONCLUSIVE=62. Full per-cell contrast rows are in the aggregate tables.

### 5.3 KL distortion versus teacher-error alignment

Across 96 primary cells mean KL distortion ranges [0.0000, 0.9194] nats (mean 0.0741); teacher-error alignment ranges [-0.1689, 0.1795] nats. KL is nonnegative and label-free; alignment carries the label-dependent term and is estimated unbiasedly from held-out one-hot labels per group. Sum-minus-L identity maximum error across all cells is `1.54e-14`.

### 5.4 Task metrics, calibration, convergence and initialization stability

Task metrics by architecture/condition (NLL, accuracy, balanced accuracy, Brier, 10-bin ECE) are in the aggregate tables. Convergence: selected epochs mean 91.8, median 71.0, max 240; fraction at/near cap 0.093; outer final train loss finite=True; fraction decreased from first epoch=0.996. Initialization stability across primary cells: mean within-unit seed SD of L 0.0899 nats, mean seed-mean L SD 0.0206 nats.

### 5.5 Teacher-quality validation and prospective stratification

Competitive = teacher mean inner-CV validation NLL <= matched ADD inner-CV validation NLL; unstable = inner-fold validation NLL range > 0.01 nats or any inner-fold selected best epoch >= 239. Rules use training-only validation; no held-out outcome influences strata or excludes any unit. Summary of teacher-quality metrics is in the aggregate tables; stratum counts of primary strict/practical cells:

| Stratum | Cells reported | strict supported | practical-both |
|---|---:|---:|---:|
| competitive | 96 | 0 | 0 |
| noncompetitive | 96 | 11 | 11 |
| stable | 96 | 0 | 0 |
| unstable | 96 | 11 | 11 |

Stratified contrasts are exploratory (M=384) and unstable/coarse when a stratum contains few units; the all-teacher primary analysis remains the main inference.

### 5.6 Negative and inconclusive results

Negative, near-zero and inconclusive cells are retained throughout the aggregate tables. Failure to reject is not equivalence; no outcome-based exclusion or protocol change was made.

## 6. Task 4 verification, resources and stop boundary

- Independent zero-production-import verifier: status `A2S7C_INDEPENDENT_VERIFICATION_VERIFIED`, **19/19** checks passed (`A2S7C_INDEPENDENT_VERIFICATION_RECEIPT.json` SHA-256 `5aa03cc3acef8754603de1110628f83bb107ca914fa46a768bac989a58e7bf0e`).
- Resource ledger: CPU 4.2056/24 core-h, GPU 1.7144/12 A6000 GPU-h, max GPUs 1/2, new network transfer 0 bytes, new storage 0.3065/4 GiB, package installs 0, failed attempts preserved 11. Receipt SHA-256 `c80b52f4ca6e5e19de1df623c606a0b3e551d1c1400cfef18c5d1fad227ca707`.
- Final verification is recorded in `A2S7C_FINAL_VERIFICATION_RECEIPT.json`, generated after this report; artifact hashes of this report, appendix, tables and provenance are pinned in `A2S7C_REPORT_GENERATION_RECEIPT.json`.
- Official provenance and pinned reference hashes are in `A2S7C_OFFICIAL_SOURCE_PROVENANCE.md`; three vector PDF figures are in `acmmm/paper_a/figures/A2S7C_fig*.pdf`.

## 7. Limitations and stop boundary

Development-only exploratory evaluation on existing qualified data; CoMM is a synthetic controlled benchmark, A2-S5 tasks are development domains; no sealed evaluation or causal claims. Neural training uses finite grids/early stopping/3 initialization seeds; D3/D4 are fitted projections and D4 is approximate; teacher quality strata use inner-CV validation only and can be noisy. Established algebra (oracle bound, KL decomposition) is applied, not claimed as new theory. **STOP after A2-S7C:** no A2-S7D, sealed/reserve access, new datasets, backbone training, package installation, historical modification, or manuscript preparation without separate explicit approval.
