# ICME-R12H Frozen Protocol — Readout-Dependent Allocation Conclusions Under Demonstrably Useful Synthetic Prediction

**Stage:** ICME-R12H. **Starting verified HEAD:** `f2b946698dbbae72943090e103f6dae51f090f07` on `codex/t0-transfer` (PR #3).
**Authorization:** explicit researcher authorization to execute only ICME-R12H Tasks 1–4 and STOP; preserve all prior R12/R12F/R12G decisions and frozen artifacts; no new diagnostic/mitigation search, no NeuroBOLT/R13 access, no manuscript drafting, no downloads, no new participant data, GPU 0.

## 0. Scope, allowed inputs and freeze rule

Allowed inputs are the existing authorized frozen R10 ds007216 EEG feature caches (`C1`, `C2`, `F1`, `F2`; read-only) and frozen R10 B360 participant-role and allocation manifests (10 LOO universes; 12 draws × N3/N6/N9 = 360 allocations; 120/60/40 frames per participant; 360 total frames; 13 disjoint evaluation participants; common-reference V from the nine training-core participants in each universe). **No real fMRI target values or target arrays are loaded for simulation design, generation, tuning or evaluation.** All simulation targets are synthetic and continuous.

This protocol, `R12H_FROZEN_CONFIG.json`, the core execution code and dependency hashes are frozen by `R12H_PROTOCOL_FREEZE_MANIFEST.json` **before** any full simulation grid is run. Pre-freeze deterministic fixtures/tests, the Task 1 audit and the precision/runtime projection are deterministic/preparatory and do not execute the full grids. Post-freeze analysis/report/verification code is additive and must not alter frozen definitions, thresholds or simulations. Any post-freeze bug repair is additive from identical private arrays and disclosed.

## 1. Frozen synthetic target generator

All arrays use 23 participants (10 training-core, 13 evaluation), 120 frames, 64 ROIs, and participant order fixed internally; no participant identifiers are written publicly.

### 1.1 Teacher signals
For each representation `r ∈ {C1,C2,F1,F2}`:
- Deterministic column sets of size K=4 are drawn with SHA-256-derived seeds `r12h-teacher-cols|{family}|{r}` for `family ∈ {planted,common}`.
- Feature-only latent `L`: raw selected feature columns are standardized using all 23 participants × 120 rows (ddof=0; zero-variance scale=1), then each participant's latent columns are temporally demeaned over 120 frames. No target data enter.
- Loading matrices B_r,family (4×64) and participant-varying loadings Bvar_{r,family,i} (4×64) are standard normal with frozen seeds `r12h-teacher-B|{family}|{r}` and `r12h-teacher-Bvar|{family}|{r}|{i}`.
- For mapping `shared`, B_{i}=B_r,family. For `participant_varying`, B_i = sqrt(1-η²) B_r,family + η Bvar_i with η=0.5.
- Component signal for rep r, family, mapping is L_i @ B_i (shape 23×120×64).
- `C1_planted` uses the C1 planted component; `F1_planted` uses the F1 planted component. `common_balanced` is the equal-weight mean of the four unit-RMS representation components (one per C1/C2/F1/F2), then normalized.
- Each teacher signal is normalized to global RMS = 1 over all 23 participants × 120 frames × 64 ROIs. Teacher signals are fixed across target draws and shared across all representations, arms and allocations.

Teacher-favoritism disclosure: `C1_planted` favors C1 by construction and `F1_planted` favors F1; they are symmetric planted-positive controls. `common_balanced` is representation-independent in construction (equal unit-RMS contribution across all four representations) and is the primary non-favoritism teacher.

### 1.2 Residual draws and SNR definition
- Correlated residual: separable Gaussian temporal AR(1) with φ=0.6 (120×120 Toeplitz correlation) and ROI exchangeable correlation ρ=0.4 (diagonal 1, off-diagonal 0.4). Each draw multiplies i.i.d. standard normal `Z` by Cholesky factors (time and ROI), then normalizes global RMS = 1. i.i.d. residual draws are standard normal normalized global RMS = 1.
- Frozen draw seed namespaces: `r12h-resid|test|{residual_type}|{d}` and disjoint `r12h-resid|reference|{residual_type}|{d}`. All representations, arms and allocations share the same target draw for a given condition/namespace.
- Continuous target for a condition: `Y_d = c_s S_teacher + c_e E_d`, with nominal SNR = signal-to-noise coefficient-squared ratio: `c_s = sqrt(SNR/(1+SNR))`, `c_e = 1/sqrt(1+SNR)` for SNR strata `null=0`, `weak=0.1`, `moderate=0.5`, `strong=2.0`. Because S and E are each unit global RMS, SNR is a nominal coefficient ratio; realized per-draw cross term is not orthogonalized. Null conditions have `c_s=0, c_e=1`.
- Conditions: 10 primary conditions = correlated/shared null + 3 teachers × 3 SNR strata (weak/moderate/strong), all with correlated residual and shared mapping. 28 sensitivity conditions = correlated/iid × shared/participant_varying × 3 teachers × 3 SNR strata excluding the 9 primary teacher cells, plus iid null. All 38 conditions are frozen in `R12H_FROZEN_CONFIG.json`.

## 2. Frozen readouts and metrics

Production readout math follows R10/P6-B1: training-only StandardScaler (ddof=0, zero-variance scale=1), centered-design SVD, intercept-inclusive Ridge on standardized features, `alpha_actual = alpha_normalized * n_fit`; evaluation features transformed with training statistics and centered by training design mean. Inner folds are exact R10 participant-grouped 3-fold partitions (`r10-inner3|20261222|universe|sorted allocated pids`). Inner validation score per fold/alpha is the mean over ROIs of validation MSE divided by inner-fit per-ROI target variance (R10/P6-B1 `scaled_nmse_roi_macro`).

Frozen five readout arms:
1. **A**: adaptive 13-point extended grid `{1e-7,1e-6,1e-5,1e-4,1e-3,1e-2,0.1,1,10,100,1000,1e4,1e5}` normalized alpha, 3-fold inner mean loss minimum (lowest alpha exact-tie rule), outer refit.
2. **H**: reuse Arm A inner fold curves restricted to historical first 11 grid points `{1e-7..1000}`, minimum mean loss, outer refit.
3. **C_rho0.01**: fixed effective df ρ·n_train with ρ=0.01 via bisection (300 iterations, relative tolerance 1e-6) on outer singular values.
4. **fixed_norm100**: fixed normalized penalty alpha_norm=100.0 (target-independent; fixed alpha_actual=100·n_train), not matched effective df across heterogeneous spectra.
5. **CV_1SE**: participant-grouped 3-fold CV over the same 13-point grid; fold loss per alpha as above; `best = argmin mean_loss`; `SE_best = sample SD (ddof=1) of the 3 fold losses at best / sqrt(3)`; eligible alphas have `mean_loss(alpha) <= mean_loss(best) + SE_best`; select the largest alpha in the grid (most regularized) among eligible. No new folds or data-dependent modification.

Metrics per evaluation participant (average over 13 disjoint evaluation participants for allocation metrics; V is the common-reference per-ROI variance from the nine training-core participants of the allocation's universe):
- `nmse` = common-reference NMSE `mean_roi(mean_t((Y-P)^2)/V)`.
- `raw_mse` = unweighted mean squared error; `pearson_r` = mean over ROIs of temporal Pearson correlation; `r2_eval` = mean over ROIs of `1 - SSE/SST`; both averaged over evaluation participants.
- `energy_nmse = mean_roi(mean_t(P^2)/V)`, `alignment_nmse = mean_roi(mean_t(-2YP)/V)`, `zero_nmse = mean_roi(mean_t(Y^2)/V)`, `delta_nmse = energy_nmse + alignment_nmse`; exact identity `nmse = zero_nmse + energy_nmse + alignment_nmse` (closure checked ≤1e-8).
- `trainmean_nmse` = NMSE of predicting the training-segment global per-ROI mean `ybar_train`; `improvement_zero = zero_nmse - nmse`; `improvement_trainmean = trainmean_nmse - nmse`; positive means better than baseline.

### 2.1 G, I, D definitions with exact decomposition
At each condition × representation × draw × arm, first average participant metrics over the 13 evaluation participants and over the 120 allocation manifests of each allocation label (`N3`=3 participants×120 frames, `N6`=6×60, `N9`=9×40).
- **G (allocation gain):** `G = NMSE_N3 - NMSE_N9` (primary allocation contrast; positive means N9 improves over N3). Secondary label contrasts vs N6 reported. Because labels have equal universe composition, the target-only zero NMSE cancels; `G = G_energy + G_alignment`.
- **I (representation interaction):** primary `I_{F1-C1} = G_F1 - G_C1`; zero NMSE cancels identically; `I = I_energy + I_alignment`. Sensitivity interactions use C2/F2 against primary references and are reported descriptively.
- **D (readout contrast):** at matched condition/representation/label/draw, `D_{a,b} = NMSE_a - NMSE_b`; zero NMSE cancels; `D = D_energy + D_alignment`. Primary readout pair is A vs C_rho0.01; all six arm pairs are reported.

## 3. Frozen grids, draws and expected-risk reference

| Grid | Reps | Conditions | Draws | Residual seed namespace |
|---|---|---|---:|---|
| primary | C1, F1 | 10 primary | 500 | test |
| sensitivity_rep | C2, F2 | 10 primary | 100 | test |
| sensitivity_mechanism | C1, F1 | 28 sensitivity | 100 | test |
| reference | C1, F1 | 10 primary | 200 | reference (disjoint from test) |

Primary grids use ≥500 independent target realizations per primary condition as required. Sensitivity grids use D=100 and reference grids D=200; this lower sensitivity precision is predeclared and justified in the precision/runtime projection within resource limits. The reference grid uses independent residual draws solely to estimate expected-risk allocation preferences; test draws are used for finite-draw reversals and MC uncertainty. No outcome-dependent realization selection or favorable-draw filtering is allowed.

MC uncertainty: sample mean/SD/SE over independent draws and normal 95% confidence intervals; paired differences across arms use paired per-draw differences; expected-risk paired differences across arms use paired bootstrap over reference draws (2,000 resamples, seed 20261225). Reversal rates reported with normal MC SE/CI over draws. All per-condition/per-SNR strata predeclared and reported without selective pooling.

## 4. Analysis estimands and frozen Task 4 classification rules

### 4.1 Usefulness
A condition × representation × arm cell is **demonstrably useful under test draws** iff, averaging equally over the three allocation labels (equal 120 manifests each) and over the primary test draws:
1. mean `improvement_zero > 0` with 95% MC CI lower bound >0;
2. mean `improvement_trainmean > 0` with 95% MC CI lower bound >0;
3. mean `pearson_r > 0` and mean `r2_eval > 0`.
A readout-pair cell requires both arms in the pair to satisfy usefulness for that condition×representation. No readout or teacher is excluded post hoc.

### 4.2 Expected-risk readout-dependent allocation reversal (reference draws)
For each condition × representation × readout pair `(a,b)` on reference draws (D=200), let `G_a`, `G_b` be mean allocation gains over reference draws. An expected-risk allocation reversal occurs iff `sign(G_a) != sign(G_b)` AND the paired bootstrap 95% CI for mean per-draw `(G_a - G_b)` excludes 0. Preferred labels `argmin_L mean_NMSE_L` and cross-protocol regret are also reported; this G-based rule is the frozen classification criterion.

### 4.3 Finite-draw reversal, decision disagreement and regret
On test draws, per-draw `G_a(d)` is computed from per-draw label means. Finite-draw reversal rate for a pair/condition/rep is the fraction of test draws with `sign(G_a(d)) != sign(G_b(d))`; finite-draw label-choice disagreement is the fraction of draws where `argmin_L NMSE_a` differs from `argmin_L NMSE_b`. Cross-protocol expected regret: for reference-draw expected risks `μ_{a,L}`, choosing arm a's preferred label under arm b yields `Regret(a→b)=μ_{b,P_a}-min_L μ_{b,L}`; report mean over conditions/reps/pairs and worst cells. Finite-draw near-zero noise reversals are distinguished from expected-risk reversals; classification uses expected-risk reversal cells (reference draws) plus finite-draw rates as below.

### 4.4 Frozen classification labels
Using the primary grid (C1/F1 × 10 primary conditions), all six readout pairs, expected-risk reversals on reference draws, usefulness under test draws, and finite-draw reversal rates on primary test draws:
1. If no readout-pair cell is demonstrably useful (both arms useful) in the primary grid: `INCONCLUSIVE_NO_DEMONSTRABLY_USEFUL_CELLS`.
2. Else let `R_useful` = expected-risk reversal cells with both arms useful, and `R_nonuseful` = expected-risk reversal cells not both useful.
   - If `R_useful` is empty: if `R_nonuseful` nonempty -> `REVERSALS_WEAK_SIGNAL_RESTRICTED`; else `INCONCLUSIVE_NO_EXPECTED_READOUT_REVERSALS`.
   - If every cell in `R_useful` has a planted teacher (`C1_planted` or `F1_planted`) and none has `common_balanced`: `REVERSALS_TEACHER_DEPENDENT`.
   - Else if `|R_useful| >= 2` AND at least one `R_useful` cell with `common_balanced` teacher has finite-draw reversal rate ≥ 0.10 on its primary test draws: `REVERSALS_PERSIST_UNDER_USEFUL_PREDICTION`.
   - Else `INCONCLUSIVE_MIXED_OR_LOW_PERSISTENCE`.
These labels distinguish persistence under useful prediction, weak-signal restriction, teacher dependence and inconclusive evidence; no post-outcome threshold changes. All counts/rates supporting the label are emitted.

## 5. Task 1 and independent verification

Task 1 audit (`r12h_task1_audit.py`) verifies synthetic teacher unit RMS, temporal demeaning, signal rank, feature-latent recoverability (global shared-span and participant-varying participant-specific span; union spans), residual covariance definitions, and population known-risk oracle references without allocation preference. Pre-freeze deterministic tests verify allocation contract, generator determinism, R10/P6-B1 prediction parity for A/H/C/fixed100, inner curve/selection parity, CV_1SE rule, p6b1/R11 metric parity and exact decomposition closure.

Post-freeze analysis, figures, report and an independent verifier are additive. The verifier must independently reconstruct public aggregates from private arrays, regenerate selected target draws from frozen seeds, directly refit selected readout cases through the R10/P6-B1 production path, verify G/I/D decomposition and reversal/classification rules, check privacy/public safety and resource caps, and confirm frozen hashes/prior artifacts unchanged. Public artifacts contain only aggregates/docs/figures/receipts; no participant identifiers, private paths/hashes, raw targets, predictions or caches.

## 6. Resource caps, preservation and STOP

Caps: CPU ≤150 core-hours, ≤8 concurrent CPU workers, RAM ≤48 GB, GPU 0, incremental private storage ≤12 GB, downloads 0 B, new participant data 0 B. All attempts/repairs disclosed. Preserve all R10–R12G artifacts, prior negative classifications (`SURROGATE_NULL_MISCALIBRATED`, `R12G_NO_QUALIFIED_PRIMARY_PROSPECTIVE_DIAGNOSTIC`, etc.) and private restrictions. **STOP after ICME-R12H**; no R13 execution, manuscript drafting, new mitigation search, NeuroBOLT access or dataset branch access.
