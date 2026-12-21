# A2-S2 — Efficient Predictive Interaction Screening

**Date:** 2026-12-20  
**Branch / Worktree / Starting HEAD:** `codex/acmmm-audit` / `.work/acmmm-audit` / `9d6c3e254d1071ff1d7c67625edb0b81c76560fc`  
**Final recommendation:** **`SCREENING_DOES_NOT_PROGRESS`** (scientifically negative progression under the predeclared rules; technical feasibility succeeded). Proposed one-step screening improved on always-additive/random/agreement/score/BIC, was close to CV/AIC, but failed progression criteria 1 and 4 because always-interaction had lower aggregate expected regret.  
**Scope:** synthetic only; zero real datasets, checkpoints, packages, training, GPU work, LSMI optimization/refit, confirmation access, historical-protocol modification/execution, or A2-S3.

## 1. Official References, Fidelity and Preserved Context

- Reused verified A2-S1 generators, centered logistic families (`z1=2x1-1,z2=2x2-1`; A features `[1,z1,z2]`, B `[1,z1,z2,z1*z2]`), summed training NLL + `(λ/2)||nonintercept slopes||²`, primary `λ=1`, population risk evaluation and verification infrastructure.
- Official references pinned/recorded: PID commit `a4d9eef88a389da8ac75bd6376c76404988332d0`, `synthetic/rus.py` SHA-256 `03dc6782…d622d9`; SciPy 1.15.2 (`https://github.com/scipy/scipy`) used for nonlinear/optimization and independent parity checks; Perrone & Ay reference recorded; Statsmodels was **not installed** in existing environments and no packages were installed—recorded as a documented adaptation (SciPy established optimizer used instead of Statsmodels).
- Preserved unchanged: Gate I `GATE_I_DESCRIPTIVE_SCREENING_NOT_MET`, Gate D `gate_d_scientifically_established=false`, A2-L `NOT_QUALIFIED`/no LSMI refit, A2-M `PARTIALLY_READY`, A2-H `PARTIALLY_READY`, A2-S1 final status `A2_S1_COMPLETE_VERIFIED_STOP_AFTER_A2S1` and progression `POPULATION_NONIDENTIFIABILITY_AND_SYMMETRY_REVERSAL_AND_PRACTICAL_REVERSAL_ESTABLISHED`, TIL-2 blocked. Historical A2-P prospective protocol was neither modified nor executed.

## 2. Task 1 — Screening Methods: Derivation and Verification

### 2.1 Penalized one-step screening derivation

For training counts `n_{x,y}` on four centered cells, define the A2-S1 penalized objective for θ=(θ_A,β12), where θ_A=(β0,β1,β2), β12 is the interaction coefficient, and λ=1:

`J_λ(θ_A,β12) = Σ_x [n_{x,0} softplus(η_x) + n_{x,1} softplus(-η_x)] + (λ/2)(β1²+β2²+β12²), η_x=φ_B(x)^T θ`,

with intercept unpenalized. Let `θ_B0=(θ_A*,0)` at the fitted additive penalized optimum. The additive-block gradient is zero (verified max `1.03e-10`), so the interaction-direction gradient `g = ∂J/∂β12` at `θ_B0` is the only nonzero first-order term. Partition the penalized Hessian at `θ_B0` into `H_AA` (3×3, includes penalty on additive slopes), `H_AB` (3×1), `H_BA=H_AB^T`, `H_BB` (scalar, includes penalty on β12). The Schur/complement effective curvature is

`H_eff = H_BB - H_BA H_AA^{-1} H_AB`.

A full second-order step in the interaction direction has quadratic objective decrease

`0.5 g^T H_eff^{-1} g = 0.5 g² / H_eff`.

The prospective **complexity-adjusted experimental heuristic** selects B iff the fit is nonfallback, `H_AA` finite/PD/condition ≤1e12, `H_eff` finite and `>1e-10`, and `0.5 g²/H_eff > 1.0` summed NLL unit; otherwise it falls back to additive A and records a reason. This fixed one-parameter penalty is treated only as an experimental heuristic, not a novelty or statistical guarantee.

### 2.2 Classical unpenalized efficient score test

A separate comparator fits the unpenalized additive null MLE (damped Newton, intercept+two slopes), then computes unpenalized interaction score `U` and unpenalized B-design Hessian Schur information `I_eff = H_BB - H_BA H_AA^{-1} H_AB` at the null. Under H0, `T=U²/I_eff ~ χ²_1` asymptotically; choose B iff `p=chi2.sf(T,1)<0.05`. Explicit separation/singular handling: single-class, rank-deficient design, singular Hessian, line-search/Newton failure, nonconvergence, large coefficients/eta or probability boundary, or nonpositive/nonfinite efficient information are flagged and fall back to additive A with reason preserved; no draw is dropped. No methodological novelty or statistical guarantee is claimed for the classical formula.

### 2.3 Numerical verification (before prospective scoring)

Receipt `A2S2_MATH_VERIFICATION_RECEIPT.json` SHA-256 `45e3620a54488fca8d46589ad023ee47328e7451959d8d53e036dbd909cf1aef` status `A2S2_TASK1_SCREENING_METHODS_VERIFIED`, all checks pass:

- Finite-difference gradients/Hessians: max abs errors `5.26e-8` / `3.37e-9` (tolerances `1e-5` / `1e-4`); batch-vs-single parity obj/grad/Hess `≤1e-12/1e-10/1e-10`.
- Schur identity and quadratic-form identity max relative differences `1.88e-16` / `1.98e-16`; reparameterization scaling (consistent penalty rescaling) `1.39e-17`; objective scaling equivariance `0.0`; `H_eff` range `4.169–85.387` positive finite; max `H_AA` condition `4.709`.
- Vectorized fitter parity vs verified A2-S1 `fit_draw`: θ diff `2.22e-16`, objective diff `5.68e-14`, risk diff `1.11e-16`; SciPy parity (10 fits): obj diff `1.14e-13`, θ diff `3.03e-11`.
- Unpenalized score parity vs SciPy on valid draws: θ diff `3.47e-12`, score-stat diff `4.37e-12`.
- Explicit fallback controls: single-class → `SINGLE_CLASS` invalid/select A; rank-deficient → `RANK_DEFICIENT_DESIGN`; complete X1 separation → invalid/select A (singular null Hessian on path).
- Score-test controls (1,000 draws each, α=.05): null `rho=0,beta=0,gamma=0,n=32` rejection `0.070` (2 fallback); additive null `rho=.5,beta=1,gamma=0,n=32` rejection `0.050` (179 fallback due discrete-design separation/singularity); interaction positive control `rho=.5,beta=0,gamma=2,n=32` rejection `0.952` (37 fallback). Predicted-vs-actual penalized improvement on verification sample: Pearson `0.999966`, actual improvements nonnegative; descriptive sanity only.

## 3. Task 2 — Frozen Design Before Prospective Scoring

Config `A2S2_FROZEN_EXPERIMENT_CONFIG.json` SHA-256 `bb9048152b9d12b3a322a5e1595f1f21a058ab27b5dbee88d25561c1bbeec3c9`, canonical `e0ff15c245e53e3acef20d146f9c6ecfd120cc3eddeddc0c0acd349b4f0c9372`; freeze receipt `A2S2_PROTOCOL_FREEZE_RECEIPT.json` SHA `52d6a739…e5405`, created after Task 1 verification and before any Task 3 scoring (16/16 config validation checks pass).

- **A2-S1 family:** all 16 A2-S1 matched pairs `t∈{0.52,0.53,0.54,0.55}`, `u∈{0.65,0.67,0.69,0.71}`; each contributes symmetric entropy-matched `P` and original `Q(t,u)` (32 distributions). **Independent generator family:** `X1,X2∈{±1}` balanced marginals, correlation `rho∈{0,0.5}`, conditional logit `beta*(X1+X2)+gamma*X1*X2` with `beta∈{0,1}`, `gamma∈{0,0.5,1,2}` (16 distributions; includes additive `gamma=0`, pure interaction `beta=0,gamma>0`, mixed and null `beta=0,gamma=0`; identical input dependence across gamma for each rho).
- **Sample sizes/draws:** `n∈{32,128,512}`, 500 independent paired training draws per condition (144 conditions = 96 A2-S1 + 48 generator; 72,000 training draws total). Fresh seeds independent of A2-S1: draw `DRAW_SEED_BASE=2026122100`, fold `2027122100`, random selector `2028122100`, each `+1000*condition_index`; all 432 seeds unique and disjoint from A2-S1 seed values. Counts generated by PCG64 multinomial; per-condition draw hashes recorded.
- **Weights:** families equal total weight 0.5 each, then equal weight within family: A2-S1 cell weight `0.5/(32*3)=0.0052083333`, independent-generator cell weight `0.5/(16*3)=0.0104166667`; weights sum 1. n equally weighted within distribution. Per-family/per-n/generator-cell/additive-control aggregations use normalized weights on matching subsets.
- **Selectors/estimators:** always-additive, always-interaction, random 50/50 (deterministic fair coin seed), modality-agreement heuristic (`A_hat = fraction training X1==X2`, interaction iff `A_hat > 0.65`, diagnostic only), classical unpenalized efficient score test α=.05, explicit AIC/BIC (primary-λ fits; `AIC=2*NLL_train+2k`, `BIC=2*NLL_train+k ln n`, k=3/4, unpenalized NLL at regularized estimates; tie → additive), five-fold stratified CV NLL (primary λ=1 fits, tie → additive), proposed complexity-adjusted one-step screening. All selectors receive training observations only; final selected candidate refit on identical full draw with primary λ=1; exact population NLL evaluated; oracle risks used only retrospectively.
- **Uncertainty/runtime:** paired 95% CI `mean ± 1.959963984540054 * SE` where `SE = sqrt(Σ_c w_c² Var_i(D_c)/500)` across independent conditions; simulation uncertainty reported separately from unweighted between-condition mean range/SD/quantiles. Runtime measured CPU (`process_time_ns`) and wall (`perf_counter_ns`), diagnostic vs final refit separated; shared data generation reported separately.
- **Frozen progression rules:** (1) primary aggregate expected regret lower than both fixed policies; (2) paired excess NLL vs CV 95% CI upper endpoint ≤0.005 nats; (3) end-to-end CPU and wall speedup vs CV ≥2.0×; (4) independent generator family aggregate regret lower than both fixed policies; (5) Task 1/independent mathematical, implementation and numerical verification checks pass. Thresholds unchanged after outcomes.

## 4. Task 3 — Prospective Selection Results

Prospective receipt `A2S2_PROSPECTIVE_SELECTION_RECEIPT.json` SHA `0bdd8176…c60b`, status `A2S2_PROSPECTIVE_SELECTION_COMPLETED_PENDING_INDEPENDENT_REPLAY` then independently verified (Section 5). All 144 conditions × 500 draws completed with zero solver failures; final-refit risks matched reference risks to max `1.11e-16 ≤ 1e-10`; single-class fallbacks `0` for every selector/fold/diagnostic; proposed valid `72,000/72,000`; score test valid `67,420/72,000`, fallback `4,580` (`SEPARATION_SUSPECTED` 3,406, `SINGULAR_NULL_HESSIAN` 1,074, `NONPOSITIVE_EFFICIENT_INFO` 99, `RANK_DEFICIENT_DESIGN` 1), all fallback choices additive.

### 4.1 Aggregate comparison (primary equal-family weighting; nats except frequency/time)

| Selector | Expected regret [95% CI] | Expected population NLL [95% CI] | Select-B freq | Diagnostic CPU s | Refit CPU s | End-to-end CPU s | Speedup vs CV (CPU / wall) |
|---|---|---:|---:|---:|---:|---:|---:|
| Always additive | 0.061615 [0.061505, 0.061726] | 0.553554 [0.553363, 0.553745] | 0.0000 | 0.00024 | 0.70997 | 0.71021 | 18.20× / 18.17× |
| Always interaction | **0.002472** [0.002404, 0.002541] | **0.494411** [0.494216, 0.494607] | 1.0000 | 0.00056 | 0.85407 | 0.85463 | 15.12× / 15.11× |
| Random 50/50 | 0.031849 [0.031392, 0.032307] | 0.523788 [0.523300, 0.524277] | 0.5004 | 0.00962 | 0.91844 | 0.92805 | 13.93× / 13.91× |
| Agreement >0.65 | 0.027021 [0.026851, 0.027191] | 0.518960 [0.518719, 0.519202] | 0.4961 | 0.00373 | 0.86694 | 0.87067 | 14.85× / 14.83× |
| Classical score α=.05 | 0.004689 [0.004552, 0.004825] | 0.496628 [0.496385, 0.496871] | 0.5381 | 30.5725 | 0.91410 | 31.4866 | 0.41× / 0.41× |
| AIC | 0.003511 [0.003397, 0.003624] | 0.495450 [0.495222, 0.495678] | 0.6081 | 1.55336 | 0.91342 | 2.46677 | 5.24× / 5.24× |
| BIC | 0.004893 [0.004755, 0.005032] | 0.496833 [0.496588, 0.497077] | 0.5227 | 1.55010 | 0.89600 | 2.44611 | 5.28× / 5.28× |
| Five-fold stratified CV | 0.003531 [0.003429, 0.003632] | 0.495470 [0.495255, 0.495684] | 0.6444 | 11.9891 | 0.93643 | 12.9255 | 1.00× / 1.00× |
| Proposed one-step | 0.003640 [0.003532, 0.003749] | 0.495579 [0.495357, 0.495802] | 0.5893 | 2.41029 | 0.91237 | 3.32266 | **3.89× / 3.89×** |

Shared data-generation cost: CPU `0.05693 s`, wall `0.05738 s`. Paired NLL differences vs CV (nats): proposed `+0.000110 [1.30e-5, 2.07e-4]` (upper CI `2.07e-4 ≤ 0.005`); AIC `−1.98e-5 [−1.21e-4, 8.15e-5]`; BIC `+0.001363 [0.001232, 0.001494]`; score `+0.001158 [0.001029, 0.001288]`; agreement `+0.023491`; random `+0.028319`; always additive `+0.058085`; always interaction `−0.001058 [−0.001145, −0.000971]`. Proposed NLL differences vs always interaction `+0.001168`, vs always additive `−0.057975`; regret differences vs always additive `−0.057975`, vs always interaction `+0.001168`.

### 4.2 Per-family performance and additive-control false positives

| Selector | A2-S1 family regret | A2-S1 sel-B / P / Q | Generator family regret | Generator sel-B | Gen additive FP (β=1,γ=0) | Gen null FP (β=0,γ=0) |
|---|---:|---:|---:|---:|---:|---:|
| Always additive | 0.035051 | 0.000 / 0.000 / 0.000 | 0.088180 | 0.000 | 0.000 | 0.000 |
| Always interaction | **0.002622** | 1.000 / 1.000 / 1.000 | **0.002322** | 1.000 | 1.000 | 1.000 |
| Random 50/50 | 0.018889 | 0.499 / 0.498 / 0.499 | 0.044809 | 0.502 | 0.497 | 0.509 |
| Agreement >0.65 | 0.003678 | 0.498 / 0.094 / 0.902 | 0.050364 | 0.494 | 0.491 | 0.495 |
| Classical score α=.05 | 0.004516 | 0.441 / 0.042 / 0.840 | 0.004862 | 0.635 | 0.053 | 0.053 |
| AIC | 0.003309 | 0.514 / 0.130 / 0.898 | 0.003712 | 0.703 | 0.159 | 0.168 |
| BIC | 0.004642 | 0.426 / 0.020 / 0.832 | 0.005145 | 0.620 | 0.034 | 0.034 |
| Five-fold CV | 0.003401 | 0.570 / 0.233 / 0.907 | 0.003660 | 0.719 | 0.225 | 0.213 |
| Proposed one-step | 0.003629 | 0.490 / 0.101 / 0.879 | 0.003652 | 0.689 | 0.132 | 0.147 |

Generator `gamma=0` additive/null conditions favor any fixed policy toward additive, while `gamma>0` (12/16 generator configurations) and A2-S1 `Q` (half of matched distributions) strongly favor interaction; this design gives always-interaction its low aggregate regret. Per-family×n regret (A2-S1 / generator, n=32/128/512): proposed `0.00982 / 0.00961`, `0.00080 / 0.00121`, `0.00026 / 0.00014`; CV `0.00870 / 0.00937`, `0.00121 / 0.00145`, `0.00029 / 0.00015`; always-interaction `0.00597 / 0.00561`, `0.00142 / 0.00111`, `0.00047 / 0.00025`; always-additive `0.03345 / 0.08697`, `0.03535 / 0.08808`, `0.03635 / 0.08950`. Full 16-cell generator breakdown is in the public receipt.

Selection frequencies show the proposed score is conservative on null/additive generator cells (0.12–0.16 FP) but less so than CV (0.21–0.23) or AIC (0.16–0.17), while retaining 0.97–1.00 detection on strong `gamma=2`. On A2-S1 P (additive matched profiles) proposed selects B 0.101 vs CV 0.233, AIC 0.130, score 0.042, BIC 0.020, agreement 0.094; on A2-S1 Q (interaction) proposed selects B 0.879 vs CV 0.907, always-interaction 1.000.

## 5. Task 4 — Progression, Independent Verification, Resources and Limitations

### 5.1 Progression criteria (fixed before outcomes)

| Criterion | Outcome | Values |
|---|---|---|
| 1. Lower aggregate expected regret than both fixed policies | **FAIL** | proposed `0.003640` < always-additive `0.061615`, but **> always-interaction `0.002472`** |
| 2. Paired excess NLL vs CV upper 95% CI ≤0.005 | **PASS** | mean `+0.000110`, 95% CI `[+1.30e-5, +2.07e-4]` |
| 3. End-to-end ≥2× speedup vs CV | **PASS** | CPU `3.890×`, wall `3.889×` (including final refitting) |
| 4. Independent generator improvement over both fixed policies | **FAIL** | generator proposed `0.003652` < always-additive `0.088180`, but **> always-interaction `0.002322`** |
| 5. Independent mathematical/implementation/numerical verification | **PASS** | Task1 verified; replay `VERIFIED`; 5,228 checks, 34 fail-closed |

**Final recommendation: `SCREENING_DOES_NOT_PROGRESS`.** This is a scientifically negative progression result, not a technical feasibility blocker: the frozen design executed completely within caps, controls passed and all diagnostics/refits converged. Proposed screening is a useful low-cost approximation (3.89× faster than CV, slight NLL cost within 0.005 nats) but under the frozen synthetic condition mixture it does not beat the always-interaction fixed policy, so it cannot progress under the predeclared rule.

### 5.2 Independent replay and tests

- `A2S2_INDEPENDENT_REPLAY_RECEIPT.json` SHA `0c5e014936189fd1bdaeae16f196ec9a454aee2ec3213bfaeaa1c67caee1e1ad` status **`VERIFIED`**, zero production imports, **5,228 checks** = `4,368` provenance + `826` numeric + `34` fail-closed tamper rejections. Independently reconstructed all 144 distributions/order/weights and regenerated all 72,000 training draws matching recorded hashes; independently refit penalized models, reproduced all selector choices/risks/regret arrays (max risk diff `≤1e-8`; score stats `≤1e-5`), verified every public aggregate/CI/paired difference/timing/progression value, recomputed Task1 formulas/controls, and rejected mutated scope/config/math/prospective receipts.
- Tests: additive `acmmm/paper_a/tests/test_a2s2_qualification.py` 5 tests passed; complete Paper A suite **109/109 passed** (`12.245 s`, including 5 additive A2-S2 tests), legacy `acmmm/tests` **164/164 passed** (`14.801 s`), legacy `acmmm/til/tests` **99/99 passed** (`248.784 s`, via `venv-nifti` NumPy 2.4.2); final closeout rerun performed after final receipt creation.
- Preserved failures/corrections: math verification v1 failed scaling test (verifier omitted consistent interaction-penalty rescaling; corrected before formal); prospective selection v1 failed aggregation generator key lookup (`rho` vs `input_rho`) after loops before outputs; replay v1 failed overly strict exact fixed-frequency validator (`1.0000000000000002`), replay v2 failed einsum shape/index in verifier; failed logs preserved and counted. No thresholds/design changed after freeze; no production output from failed attempts used.

### 5.3 Resource accounting

`A2S2_RESOURCE_ACCOUNTING_RECEIPT.json` SHA `4a522eb7…4b29` status **`WITHIN_A2S2_CEILINGS`**: 9 attempts including 4 failed/non-completed -> CPU **`0.132102635 / 8.0` core-hours**, GPU `0.0/0.0`, reference transfer `0 / 50,000,000 B` (existing local references reused), stage storage `7,943,538 B < 1 GiB`, zero real data/checkpoints/packages/training/LSMI optimization/confirmation/historical-protocol/A2-S3 access. Shared simulation timing separated from selector diagnostic/refit timing; conservative 300 s allocation for tests/reports/closeout included.

### 5.4 Limitations

- Synthetic-only and deterministic finite design; 500 draws/condition Monte Carlo uncertainty is reported with paired CIs, while between-condition variability is descriptive and not a sample of real tasks. No real-benchmark generalization claim is made.
- The independent-generator grid deliberately includes 12/16 `gamma>0` configurations and A2-S1 family includes half interaction-matched `Q` distributions, so always-interaction is a strong fixed policy; this drove the negative progression result. The result does not imply always-interaction is generally optimal on real tasks or on additive-heavy mixtures.
- Modality-agreement heuristic was frozen as training input agreement `fraction(X1==X2) > 0.65` (A2-S1-informed diagnostic); alternative agreement definitions were not explored. AIC/BIC convention uses regularized primary-λ fits with unpenalized training NLL; classical score test showed 6.36% fallback at small n due discrete-design separation/singularity.
- One-step predicted improvement is an experimental heuristic and not a statistical test or guarantee; predicted-vs-actual verification was descriptive (high correlation on synthetic draws). Statsmodels was unavailable; SciPy parity and independent replay used instead. Historical A2-P EMAP sign and dataset-level PID ranking correction requirements remain recorded and untouched.

**Deliverables:** frozen config `A2S2_FROZEN_EXPERIMENT_CONFIG.json`; code `a2s2_{common,math_verification,protocol_freeze,prospective_selection,independent_replay,resource_accounting}.py`; tests `tests/test_a2s2_qualification.py`; public receipts `A2S2_{MATH_VERIFICATION,PROTOCOL_FREEZE,PROSPECTIVE_SELECTION,INDEPENDENT_REPLAY,RESOURCE_ACCOUNTING,FINAL_VERIFICATION}_RECEIPT.json`; external private artifacts `acmmm-data/paper_a-a2s2/` never committed. **STOP after A2-S2.**
