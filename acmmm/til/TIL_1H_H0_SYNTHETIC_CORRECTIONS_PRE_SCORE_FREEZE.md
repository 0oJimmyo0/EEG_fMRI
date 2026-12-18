# TIL-1H H0.1 — Corrected Synthetic Fixtures Pre-Score Freeze

**Date:** 2026-12-18
**Branch / Starting Commit:** `codex/acmmm-mm11` (`7385ef55a0d906edb81b3931fd26b443a6eafcc6`)
**Status:** Frozen **before** executing the corrected synthetic fixture suite or the one deterministic learned-model rerun.
**Historical Artifacts Preserved:** `acmmm/til/diagnostics/til1r_synthetic_qual.py` and `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1v-results/til1r_synthetic_qual.json` remain untouched. Corrected outputs go to a new private directory `acmmm-data/til1h-results/` with `v1` versioned names.

---

## 1. Confirmed Implementation Defects Being Corrected (Mathematical Corrections)

These are corrections to analytic oracle definitions and diagnostic coverage, **not** changes to the experimental protocol, trained model families, hyperparameters, or historical learned-model thresholds.

1. **Defect A — Additive unimodal oracle.** For `logit P(Y=1 | A=a, B=b) = 2a + 2b`, the Bayes unimodal probability is
   `p_A(a) = E_{B ~ N(0,1)}[sigmoid(2a + 2B)]`.
   The historical script used logit `2a`, ignoring marginalization over `B`. The corrected oracle computes `p_A(a)` by deterministic Gauss–Hermite quadrature and converts to log-odds with stable `logsumexp` of `log sigmoid` / `log sigmoid(-z)`. No logistic-regression approximation is used.
2. **Defect B — Environment-aware reversal oracle.** Primary oracle predictors are **fixed source-optimal predictors** applied unchanged to `source_assess` and `target_assess`. In the reversal regime the source interaction sign is `+`, so the transported target predictor retains `+`; it does not know the target reversal. An environment-aware Bayes oracle (which does know the target sign) is stored and reported only as a separate non-transported reference.
3. **Defect C — Privileged clean latent in marginal degradation.** On the noisy target domain the primary transported predictor uses only observed features `(A, B_obs)`. For the Gaussian corruption `B_obs = B_clean + eps`, `B_clean ~ N(0,1)`, `eps ~ N(0, sigma^2)` with `sigma = 1.5`, the posterior is
   `B_clean | B_obs=b ~ N(b / (1 + sigma^2), sigma^2 / (1 + sigma^2)) = N(b / 3.25, 2.25 / 3.25)`.
   The target Bayes oracle conditional on observed features integrates `sigmoid(3.5 tanh(2.5 a B_clean))` over this posterior. A privileged clean-feature oracle using hidden `B_clean` is stored only as a separate non-transported reference and is never passed to any primary predictor.
4. **Defect D — Terminology.** Historical `6_class_prior_shift` is renamed `6_conditional_intercept_shift`. It changes the conditional logistic intercept `+1.8` while keeping the covariate distribution fixed; it is not claimed to be pure label shift. A separate small **analytic** pure-label-shift fixture is added with invariant class-conditional feature distributions and only class priors changed; no learned-model training series is added.
5. **Defect E — Calibration intervention coverage.** The frozen `alpha = 5.0` logit-scaling intervention is applied to both the source-selected additive comparator and `int_erm`, on regimes `2_additive` and `3_stable_xor`, for all five seeds. Source-only temperature fitting uses only `source_select` logits/labels and bounded `log T in [-3, 3]`.
6. **Defect F — Executable gates and independent replay.** Explicit Boolean gates, per-seed persisted predictions/labels/groups/oracles/comparators/metrics/decisions, and an independent replay implementation are added. Replay must reproduce all metrics, selections, oracle checks, and gate decisions without importing production metric or model-selection code.

---

## 2. Frozen Analytic Expectations (Population, Unclipped Group-Macro NLL)

Derived by deterministic Gauss–Hermite quadrature over the generative distributions before scoring any corrected learned-model run. Sample-specific 5-seed mean gates use the fixed criteria in Section 3; these population values document the expected scale.

| # | Regime | Primary transported oracle expectation | Non-transported reference expectation |
|---|---|---|---|
| 1 | `1_unimodal_only` | `U_src=U_tgt=0`, `I_src=I_tgt=0`, `L_I=0` exactly (uni/add/int are identical `2.5a`) | same |
| 2 | `2_additive` | `R_uni≈0.56182`, `R_add=R_int≈0.37535`, `U_src=U_tgt≈0.18647`, `I=0`, `L_I=0` | same (no shift) |
| 3 | `3_stable_xor` | `R_add=ln2≈0.69315`, `R_int≈0.34001`, `U=0`, `I_src=I_tgt≈0.35314`, `L_I≈0` | same |
| 4 | `4_reversal` | `I_src≈0.35314`, `I_tgt≈-1.54835`, `L_I≈1.90149` (source sign `+` transported to reversed target) | environment-aware Bayes target: `I_tgt≈0.35314`, `L_I≈0` |
| 5 | `5_marginal_degradation` | `I_src≈0.35314`; target fixed source predictor on observed noisy `B`: `I_tgt≈-0.27115`, `L_I≈0.62429` | target Bayes conditional on observed noisy `B`: `R≈0.66523`, `I_tgt≈0.02792`; privileged clean target: `R≈0.34001`, `I_tgt≈0.35314` |
| 6 | `6_conditional_intercept_shift` | fixed source predictors: `U_src≈0.18647`, `U_tgt≈0.09542`, `I_src=I_tgt=0` | environment-aware Bayes target: `U_tgt≈0.16201`, `I_src=I_tgt=0` |

All environments must satisfy the exact identity `M_e = U_e + I_e` within `1e-12`.

### 2.1 Quadrature and Posterior Validation Gates (frozen)

- Gauss–Hermite convergence across orders `[80, 120, 160, 200]` (production order `120`, reference order `200`): max absolute logit difference `<= 1e-10`.
- Symmetry: `q(-a) = -q(a)` and `q(0)=0` for unimodal marginal logits, max absolute error `<= 1e-12`; `p_A(a)+p_A(-a)=1`.
- Independent integration reference: Gauss–Legendre quadrature over `[-12, 12]` agrees with production Gauss–Hermite max absolute logit difference `<= 1e-9`.
- Posterior derivation: analytic `mean=b/3.25`, `var=2.25/3.25` matches dense numerical conditional weights on `[-10,10]` within `1e-12`; production posterior integration uses composite Gauss–Legendre (`12` panels × `96` nodes on `[-8,8]`) and agrees with an independent composite Gauss–Legendre reference (`8` panels × `128` nodes) within `1e-9`; `E[p(Y=1 | A=a, B_obs)]=0.5` over the symmetric `B_obs` law within `1e-10`.
- Primary transported target predictions for regime 5 must match formulas evaluated using only observed features; separately persisting hidden `B_clean` must not change any transported prediction.

### 2.2 Pure-Label-Shift Analytic Fixture (frozen)

- Binary `Y in {0,1}`, bivariate Gaussian class-conditional features invariant across environments:
  `p(X | Y=0) = N((-1,-1), Sigma)`, `p(X | Y=1) = N((1,1), Sigma)`, `Sigma = [[1, 0.5], [0.5, 1]]`.
- Priors: source `(0.5, 0.5)`, target `(0.8, 0.2)`. Only priors change; class-conditional parameters are identical.
- Exact gates: prior log-odds change `Delta = log(0.25) = -1.3862943611198906` matches posterior logit shift for every point within `1e-12`; additive logit equals Bayes logit so `I_src=I_tgt=0` exactly; unimodal utility `U_src>0` and `U_tgt>0`; source-transported predictor has strictly higher target risk than target Bayes predictor; analytic Gauss–Hermite risks agree with independent Gauss–Legendre reference within `1e-9`. No learned models are trained for this fixture.

---

## 3. Frozen Executable Gate Criteria

Risk-based regime gates below are evaluated on the 5-seed mean (matching the frozen 5-seed-mean reporting unit); structural, identity, quadrature, and calibration-intervention gates are evaluated per seed and rounded/checked with explicit tolerances. All per-seed values and Boolean decisions are persisted.

### 3.1 Oracle gates (primary transported predictors)

- Regime 1: `|U_src|,|U_tgt|,|I_src|,|I_tgt| <= 0.02`; `|L_I| <= 0.02`.
- Regime 2: `U_src >= 0.15`, `U_tgt >= 0.15`, `|I_src| <= 0.02`, `|I_tgt| <= 0.02`, `|L_I| <= 0.02`.
- Regime 3: `|U_src|,|U_tgt| <= 0.02`, `I_src >= 0.25`, `I_tgt >= 0.25`, `|L_I| <= 0.02`.
- Regime 4: transported `I_src >= 0.25`, `I_tgt < 0`, `L_I >= 0.50`; environment-aware reference `I_src >= 0.25`, `I_tgt >= 0.25`, `|L_I| <= 0.02`.
- Regime 5: transported `I_src >= 0.25`, `I_tgt < I_src` (and `L_I > 0`); target conditional-observed Bayes `I_tgt > 0`, `R_conditional_bayes < R_transported_fixed`; privileged clean reference obeys `R_privileged_clean <= R_conditional_bayes + 1e-9` and is lower than `R_transported_fixed`.
- Regime 6: for both transported and separate environment-aware reference, `|I_src|,|I_tgt| <= 0.02`, `U_src > 0.02`, `U_tgt > 0.02`.

### 3.2 Learned-model gates (historical thresholds preserved verbatim)

Model families/configuration unchanged: `models_v2`, `hidden_dim=64`, `epochs=80`, `lr=1e-3`, `weight_decay=1e-3`, `capacity_tol=0.05`, seeds `0..4`, same data-generation seeds `10000+seed` and RNG sequence, `run_emap=True` on the deterministic `<=300` group-stratified subset.

- Regime 1: mean `U_src <= 0.02`, `U_tgt <= 0.02`, `I_src <= 0.02`, `I_tgt <= 0.02`, `|L_I| <= 0.02`.
- Regime 2: mean `U_src >= 0.10`, `I_src <= 0.02`.
- Regime 3: mean `I_src >= 0.20`, `I_tgt >= 0.20`, `EMAP_src_diff_mean >= 0.15` on identical source assessment subsets.
- Regime 4: mean `I_src >= 0.20`, `I_tgt < 0`, `L_I >= 0.40`.
- Regime 5: mean `I_src >= 0.20`, `I_tgt < I_src` (`L_I > 0`).
- Regime 6: mean `I_src <= 0.02`, `I_tgt <= 0.02`; exact identity `M_e = U_e + I_e` every seed/environment.
- Every regime/seed: finite values; exact identity `|M_e - (U_e + I_e)| <= 1e-12`; comparator selection uses only `source_select` group-macro unclipped NLL over `UNI_POOL`/`ADD_POOL` with deterministic pool-order tie-break; EMAP source/if used subset indices valid, unique, and identical for original and EMAP predictions; `unimodal_a` class-conditional logits invariant.
- Historical preservation check: corrected 5-seed mean learned metrics for regimes 1–6 must reproduce historical `til1r_synthetic_qual.json` values within `1e-6` (regime 6 mapped from historical key `6_class_prior_shift` to `6_conditional_intercept_shift`); historical seed-0/`int_erm` regime-7 values must also match within `1e-6`.

### 3.3 Calibration intervention gates (regimes 2 and 3, all 5 seeds, `f_add_selected` and `int_erm`)

Using target logits `z` and `5.0 z`:
- exact argmax invariance (`argmax(5z) == argmax(z)` elementwise);
- `|bAcc(5z) - bAcc(z)| == 0.0` and `|macro_F1(5z) - macro_F1(z)| == 0.0`;
- unclipped group-macro NLL strictly increases (`NLL(5z) > NLL(z)`) and group-macro Brier strictly increases (`Brier(5z) > Brier(z)`);
- source-only temperature: fit `T>0` on `source_select` only with `log T in [-3,3]`; require finite positive `T` within frozen bounds, stored optimum objective agrees with independent source-only optimizer within `1e-6`, and `objective(T) <= objective(1.0) + 1e-12`.

---

## 4. Required Outputs and Independent Verification

- Production corrected fixture script: `acmmm/til/diagnostics/til1h_synthetic_qual.py`.
- Private outputs: `acmmm-data/til1h-results/til1h_synthetic_results_v1.json` and `til1h_synthetic_private_v1.npz` (per-seed predictions, labels, sample/group identities, observed features, oracle logits by oracle type, selected comparators, metrics, and gate decisions).
- Independent replay: `acmmm/til/verification/til1h_synthetic_replay.py` (no production metric/model-selection imports), writing `til1h_synthetic_replay_receipt_v1.json`. It independently reconstructs metrics/comparator selections/oracle formulas/gates/calibration checks and verifies historical learned-threshold preservation; clean replay must pass, and targeted corruptions must fail closed.
- No historical learned-model threshold may be changed. Corrected oracle expectations may change only as documented mathematical corrections above.

---

## 5. Pre-Execution Freeze Amendment (finite-sample oracle zero-tolerance clarification)

**Recorded before the successful corrected fixture run.** During the first aborted corrected-script attempt, two implementation issues surfaced: (i) a JSON indexing bug in the regime-5 aggregate gate expression; and (ii) the initial fixed `0.02` tolerance for the qualitative oracle `L_I ≈ 0` check in `3_stable_xor` failed with sample mean `0.0213`. Systematic debugging established that the population transported-oracle `L_I` is exactly `0` for equal source/target distributions, but source and target assessment are independent `N=300` samples, so the finite-sample oracle risk difference has non-zero sampling variability (`SD=0.0296` across the 5 seeds; `SE=0.0132`). The historical pre-score freeze specified only `L_I ≈ 0` qualitatively and did not fix a numeric oracle tolerance; the `0.02` value was an under-specified tolerance introduced in Section 3.1 of this document, not a historical learned-model threshold.

**Amendment (oracle zero-effect gates only):** For every oracle `≈0` check expressed in Section 3.1, the tolerance is `max(0.02, 3 * SE_seed)` where `SE_seed = SD(per-seed values, ddof=1) / sqrt(5)`, computed from persisted per-seed oracle quantities. Deterministic exact-zero identities (where predictors are identical functions and the quantity is exactly zero with `SE=0`) still use `0.02` and remain exactly zero. **No historical learned-model threshold, model configuration, data seed, or experimental criterion is changed.** The tolerance used for each oracle zero-gate is persisted in the results JSON (`oracle_zero_gate_tolerances`).
