# OOG-0C Synthetic Results — Observation-Operator Generalization

**Date:** 2026-12-19
**Branch / Worktree:** `codex/acmmm-robust-fusion` / `.work/acmmm-robust-fusion`
**Protocol freeze:** `acmmm/paper_b/oog/OOG_0_PROTOCOL_FREEZE.md` (SHA-256 `ae15c7c8e57c6ce879426f10c33a815110673dce3e240679c27e91613edfb44a`; Pre-Score Errata 1–2 applied before any scoring)
**Final clean OOG-0C execution:** commit `c1dd5594c81e07b5cbfedb61c431cb0e83061d80` (code fix `c1dd559`; earlier failed/pre-fix runs preserved privately under `initial_run_v1/` and `run_v2_before_metric_fix/`). Execution finished with exit `0`; **0 GPU-hours, `92.594 s` CPU (`0.02572` CPU-core-hours), wall `93.26 s`, peak RSS `286 MB`.**
**Assessment evidence status:** final clean run artifacts under `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/oog0/`; independent replay receipt separately `VERIFIED`. **All four scientific gates pass; conventional aggregate-supervision regression is mathematically equivalent to the shared observation-consistent linear predictor and explains the entire benefit; no new method is claimed.** Stop after OOG-0 for researcher review; OOG-1 not initiated.

---

## 1. Frozen Design Summary (Separate Sample Count, Measurement Count, Rank, Singular Values, Conditioning)

- Dimensions `p=16`, `q=32`; known DCT-II conditional-mean mapping `M` (`M^T M=I_16`); latent noise `σ_η=0.5`; noisy arm `σ_obs=0.5`, noiseless arm `σ_obs=0.0`; seeds `0..4`; `N_train ∈ {128,512,2048}`; validation `256`; assessment `1024`; group size `16` (train groups `8/32/128`; validation `16`; assessment `64`).
- **Every individual operator** (`A_avg`, `A_sub`, `A_filt1`, `A_filt2`, `A_sub2`, `A_held_in`, `A_held_out`, `A_red_0..3`) has shape `8×32`, **rank `8`**, and eight singular values all equal to **`1.0`**.
- **Matched scalar supervision budgets:** repeated-measurement mode `4` slots × `8` rows = **32 scalar labels/sample** → `4,096 / 16,384 / 65,536` labels for `N=128/512/2048`; independently sampled mode one slot ×8 rows = **8 scalar labels/sample** → `1,024 / 4,096 / 16,384` labels. Validation/assessment same per-sample budgets. All compared single/redundant/full/partial pairs matched exactly (12/12 budget checks passed).

| Regime | Mode | Unique operators | Joint design rank / null dim | Nonzero singular values of stacked unique slots | Nonzero condition no. | Rows/sample | Notes |
|---|---|---:|---:|---|---:|---:|---|
| `single_rank_deficient` | repeated | 1 (`A_avg` repeated 4 slots) | 8 / 24 | eight `1.0` | 1.0 | 32 | single rank-deficient baseline |
| `single_rank_deficient` | independent | 1 | 8 / 24 | eight `1.0` | 1.0 | 8 | all samples use `A_avg`; K=1 |
| `redundant_operators` | repeated | 4 (`A_red_0..3`) | 8 / 24 | eight `2.0` | 1.0 | 32 | same block-mean rowspace as `A_avg` |
| `redundant_operators` | independent | 4 | 8 / 24 | eight `2.0` | 1.0 | 8 | unchanged observable subspace |
| `complementary_full` | repeated | 4 (avg, sub, filt1, filt2) | 32 / 0 | 8 × `1.366025`, 16 × `1.0`, 8 × `0.366025` | 3.732 | 32 | full joint identifiability |
| `complementary_full` | independent | 4 | 32 / 0 | same | 3.732 | 8 | full joint identifiability; one op/sample |
| `complementary_partial` | repeated/independent | 4 (avg, sub, filt1, sub2) | 24 / 8 | 8 × `1.414214`, 16 × `1.0` | 1.414 | 32/8 | partial identifiability |
| `heldout_inside_identifiable` | repeated/independent | 4 (same partial design) | 24 / 8 | same | 1.414 | 32/8 | primary held-out probe `A_held_in` (rows in `U_train`; residual `≤1e-16`) |
| `heldout_with_unidentified` | repeated/independent | 4 (same partial design) | 24 / 8 | same | 1.414 | 32/8 | primary held-out probe `A_held_out` (per-row squared residual `0.5` outside `U_train`) |

**Analytical population oracle references:** `E[z|x]=Mx`; target energy `E||z||²=24`; conditional-mean oracle fine MSE `32 σ_η²=8`; oracle fine NMSE `8/24=1/3`; for full rank `U_train=R^32`; for partial rank-24 design the oracle conditional-mean nullspace recovery fraction is ~`0.378` at `N=512` and ~`0.393` at `N=2048` (finite-sample assessment split; population projection signal/residual depends on split) while non-oracle shared linear predictors have ~`0` recovery.

---

## 2. Observation-Consistent vs Joint Aggregate-Supervision Regression: Equivalence

**Result: mathematically equivalent; reported as equivalence, not a new method.** Both methods minimize the same frozen objective

`J(W;λ) = Σ_r ||A_r W x_r - y_r||_2^2 + λ||W||_F^2`

with identical operators, observations, λ grid, and source-only validation selection. Exact normal system: `(H+λI_512)vec(W)=vec(C)`, `H=Σ_r(x_r x_r^T⊗A_r^T A_r)=Σ_slots(X_k⊗A_k^T A_k)`, `C=Σ_r A_r^T y_r x_r^T`.

Across all **540 configs** and all λ values:
- selected λ identical in **540/540** configs;
- selected parameter max abs difference **`1.17e-14`**, max relative Frobenius difference **`1.30e-14`**;
- selected metric max abs difference across all reported assessment metrics **`2.13e-13`**;
- all-λ max abs W difference **`3.79e-14`**, max relative Frobenius difference **`2.26e-14`**;
- independent replay normal-equation relative residual max **`9.01e-15`**.

The two implementation routes (symmetric eigen range vs separate SciPy range-reduced SPD solve) agree to machine precision after the range-restriction stabilization. **Conventional aggregate-supervision regression explains the entire benefit.** (Additionally, `operator_conditioned_ridge` and `per_operator_pred_pinv` metric max difference is `4.44e-16` under frozen orthonormal-row operators; their per-slot relation is reported transparently.)

---

## 3. Main Results: Aggregate-Supervision Ridge (Noisy Primary Arm, 5-Seed Means)

Metrics are defined in the frozen protocol; lower is better. `Fine NMSE` evaluates the conditional-mean predictor against realized fine `z` (includes irreducible noise floor ~`0.333`); `Obs NMSE` averages noiseless observed-functional `A z` NMSE over unique training operators; `Ident NMSE` / `Null NMSE` use the regime's true `P_U/P_N` (for full rank `null` is empty → `0.000` displayed; `None` in JSON); `HeldIn/HeldOut` are probes `A_held_in`/`A_held_out` on all assessment samples; `ExcessEmp` is empirical fine MSE minus assessment analytical-oracle `M` MSE; `ExcessPop` is exact population `||W-M||_F²`.

| N | Mode | Regime | Fine NMSE | Obs NMSE | Ident NMSE | Null NMSE | HeldIn NMSE | HeldOut NMSE | ExcessEmp | ExcessPop |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | repeated | `single_rank_deficient` | 0.690 | 0.219 | 0.219 | 1.000 | 0.569 | 0.549 | 8.526 | 8.616 |
| 512 | repeated | `redundant_operators` | 0.690 | 0.218 | 0.218 | 1.000 | 0.569 | 0.549 | 8.522 | 8.614 |
| 512 | repeated | `complementary_full` | 0.368 | 0.407 | 0.368 | 0.000 | 0.243 | 0.383 | 0.814 | 0.831 |
| 512 | repeated | `complementary_partial` | 0.403 | 0.300 | 0.307 | 1.000 | 0.243 | 0.464 | 1.658 | 1.670 |
| 512 | repeated | `heldout_inside_identifiable` | 0.403 | 0.300 | 0.307 | 1.000 | 0.243 | 0.464 | 1.658 | 1.670 |
| 512 | repeated | `heldout_with_unidentified` | 0.403 | 0.300 | 0.307 | 1.000 | 0.243 | 0.464 | 1.658 | 1.670 |
| 512 | independent | `single_rank_deficient` | 0.691 | 0.222 | 0.222 | 1.000 | 0.570 | 0.552 | 8.560 | 8.657 |
| 512 | independent | `redundant_operators` | 0.692 | 0.223 | 0.223 | 1.000 | 0.570 | 0.550 | 8.567 | 8.656 |
| 512 | independent | `complementary_full` | 0.473 | 0.472 | 0.473 | 0.000 | 0.286 | 0.510 | 3.322 | 3.292 |
| 512 | independent | `complementary_partial` | 0.441 | 0.338 | 0.351 | 1.000 | 0.286 | 0.487 | 2.573 | 2.590 |
| 512 | independent | `heldout_inside_identifiable` | 0.441 | 0.338 | 0.351 | 1.000 | 0.286 | 0.487 | 2.573 | 2.590 |
| 512 | independent | `heldout_with_unidentified` | 0.441 | 0.338 | 0.351 | 1.000 | 0.286 | 0.487 | 2.573 | 2.590 |
| 2048 | repeated | `single_rank_deficient` | 0.687 | 0.212 | 0.212 | 1.000 | 0.565 | 0.546 | 8.464 | 8.552 |
| 2048 | repeated | `redundant_operators` | 0.687 | 0.212 | 0.212 | 1.000 | 0.566 | 0.546 | 8.465 | 8.552 |
| 2048 | repeated | `complementary_full` | 0.343 | 0.391 | 0.343 | 0.000 | 0.232 | 0.352 | 0.219 | 0.217 |
| 2048 | repeated | `complementary_partial` | 0.393 | 0.289 | 0.295 | 1.000 | 0.232 | 0.457 | 1.413 | 1.418 |
| 2048 | repeated | `heldout_inside_identifiable` | 0.393 | 0.289 | 0.295 | 1.000 | 0.232 | 0.457 | 1.413 | 1.418 |
| 2048 | repeated | `heldout_with_unidentified` | 0.393 | 0.289 | 0.295 | 1.000 | 0.232 | 0.457 | 1.413 | 1.418 |
| 2048 | independent | `single_rank_deficient` | 0.688 | 0.213 | 0.213 | 1.000 | 0.566 | 0.546 | 8.475 | 8.563 |
| 2048 | independent | `redundant_operators` | 0.688 | 0.213 | 0.213 | 1.000 | 0.567 | 0.546 | 8.474 | 8.563 |
| 2048 | independent | `complementary_full` | 0.382 | 0.410 | 0.382 | 0.000 | 0.242 | 0.401 | 1.147 | 1.133 |
| 2048 | independent | `complementary_partial` | 0.402 | 0.298 | 0.306 | 1.000 | 0.242 | 0.464 | 1.631 | 1.646 |
| 2048 | independent | `heldout_inside_identifiable` | 0.402 | 0.298 | 0.306 | 1.000 | 0.242 | 0.464 | 1.631 | 1.646 |
| 2048 | independent | `heldout_with_unidentified` | 0.402 | 0.298 | 0.306 | 1.000 | 0.242 | 0.464 | 1.631 | 1.646 |

Seed variability is small for key contrasts: at noisy N=512 repeated full-design fine NMSE `0.3678 ± 0.0066` (seed SD) vs redundant `0.6899 ± 0.0027`; independent full `0.4726 ± 0.0181` vs redundant `0.6918 ± 0.0029`. Regimes 4–6 intentionally share the partial training design/data support, so their training-design metrics match; they differ in the primary held-out probe interpretation (`A_held_in` vs `A_held_out`).

### 3.1 Sample-size sensitivity (fine-target NMSE, noisy aggregate ridge)

| Mode | Regime | N=128 | N=512 | N=2048 | Δ(2048−512) |
|---|---|---:|---:|---:|---:|
| repeated | `single_rank_deficient` | 0.701 | 0.690 | 0.687 | -0.003 |
| repeated | `redundant_operators` | 0.700 | 0.690 | 0.687 | -0.002 |
| repeated | `complementary_full` | 0.442 | 0.368 | 0.343 | -0.025 |
| repeated | `complementary_partial` | 0.447 | 0.403 | 0.393 | -0.010 |
| repeated | `heldout_inside_identifiable` | 0.447 | 0.403 | 0.393 | -0.010 |
| repeated | `heldout_with_unidentified` | 0.447 | 0.403 | 0.393 | -0.010 |
| independent | `single_rank_deficient` | 0.706 | 0.691 | 0.688 | -0.004 |
| independent | `redundant_operators` | 0.706 | 0.692 | 0.688 | -0.004 |
| independent | `complementary_full` | 0.627 | 0.473 | 0.382 | -0.091 |
| independent | `complementary_partial` | 0.565 | 0.441 | 0.402 | -0.039 |
| independent | `heldout_inside_identifiable` | 0.565 | 0.441 | 0.402 | -0.039 |
| independent | `heldout_with_unidentified` | 0.565 | 0.441 | 0.402 | -0.039 |

Complementary operators approach the irreducible analytic oracle floor `0.333` as N grows, especially in repeated mode; rank-deficient/redundant designs remain near their structural limit (~`0.69` fine NMSE, nullspace NMSE `1.0`) because unobserved functionals cannot be learned. Operator conditioning (full stacked condition `3.732`, partial `1.414`, redundant/single `1.0` nonzero-spectrum) is reported separately above.

---

## 4. Baseline Suite Comparison (Noisy N=512, 5-Seed Means)

Columns: `FullFM` = fine NMSE on `complementary_full`; `RedFM` = fine NMSE on `redundant_operators`; `PartIdent` = identifiable NMSE on `complementary_partial`; `PartNull` = nullspace NMSE partial; `HeldIn` = held-out `A_held_in` NMSE in regime 5; `HeldOut` = held-out `A_held_out` NMSE in regime 6.

| Mode | Method | FullFM | RedFM | PartIdent | PartNull | HeldIn | HeldOut |
|---|---|---:|---:|---:|---:|---:|---:|
| repeated | `direct_coarse_ridge` | 0.692 | 0.690 | 0.592 | 1.000 | 0.664 | 0.757 |
| repeated | `operator_conditioned_ridge` | 0.695 | 0.690 | 0.596 | 1.000 | 0.668 | 0.760 |
| repeated | `per_operator_pred_pinv` | 0.695 | 0.690 | 0.596 | 1.000 | 0.668 | 0.760 |
| repeated | `aggregate_ridge` | **0.368** | 0.690 | **0.307** | 1.000 | **0.243** | **0.464** |
| repeated | `obs_consistent_ridge` | **0.368** | 0.690 | **0.307** | 1.000 | **0.243** | **0.464** |
| repeated | `fine_ridge_oracle_privileged` | 0.345 | 0.345 | 0.300 | 0.622 | 0.236 | 0.354 |
| independent | `direct_coarse_ridge` | 0.701 | 0.692 | 0.602 | 1.000 | 0.672 | 0.763 |
| independent | `operator_conditioned_ridge` | 0.715 | 0.693 | 0.622 | 1.000 | 0.691 | 0.774 |
| independent | `per_operator_pred_pinv` | 0.715 | 0.693 | 0.622 | 1.000 | 0.691 | 0.774 |
| independent | `aggregate_ridge` | **0.473** | 0.692 | **0.351** | 1.000 | **0.286** | **0.487** |
| independent | `obs_consistent_ridge` | **0.473** | 0.692 | **0.351** | 1.000 | **0.286** | **0.487** |
| independent | `fine_ridge_oracle_privileged` | 0.345 | 0.345 | 0.300 | 0.622 | 0.236 | 0.354 |

Interpretation: on rank-deficient single/redundant designs all methods behave similarly near the structural limit; on complementary-full/partial designs the joint aggregate/observation-consistent shared linear predictor achieves the identifiable-functional benefit, while naive direct/operator-conditioned/pinv baselines do not exploit the joint measurement design. The privileged fine-target ridge oracle reaches the low fine error floor (and, because it sees fine targets, also recovers conditional-mean components in the partial nullspace where coarse supervision cannot identify them; it is explicitly privileged and not compared as a deployable/method claim). Analytical conditional-mean `M` gives population fine MSE `8`/NMSE `1/3`; `ExcessPop` in §3 is relative to `M`.

---

## 5. Required Controls

### 5.1 Equal-budget redundant vs complementary

All paired budgets matched exactly; no method gains from more scalar labels. At N=512 noisy, repeated full complementary fine NMSE `0.368` vs redundant `0.690` (mean reduction `46.7%`, 5/5 seeds ≥10%); independent `0.473` vs `0.692` (`31.7%`, 5/5). At N=2048 noisy: repeated `0.343` vs `0.687` (`50.1%`, 5/5); independent `0.382` vs `0.688` (`44.5%`, 5/5). Total scalar labels are 32N (repeated) and 8N (independent) for both regimes.

### 5.2 Noiseless vs noisy observations (fine NMSE, aggregate ridge, N=512, 5-seed means)

| Mode | Regime | Noiseless | Noisy | Noisy−Noiseless |
|---|---|---:|---:|---:|
| repeated | `single_rank_deficient` | 0.689 | 0.690 | +0.001 |
| repeated | `redundant_operators` | 0.689 | 0.690 | +0.000 |
| repeated | `complementary_full` | 0.346 | 0.368 | +0.022 |
| repeated | `complementary_partial` | 0.397 | 0.403 | +0.006 |
| independent | `single_rank_deficient` | 0.689 | 0.691 | +0.002 |
| independent | `redundant_operators` | 0.689 | 0.692 | +0.002 |
| independent | `complementary_full` | 0.413 | 0.473 | +0.059 |
| independent | `complementary_partial` | 0.417 | 0.441 | +0.024 |

Across all 72 N∈{512,2048} × regime × mode mean comparisons, noisy mean fine NMSE ≥ noiseless mean (`all_mean_noisy_ge_noiseless=true`); differences shrink with N and are largest for full independent supervision where observation noise limits finite-sample recovery. Noiseless full repeated approaches oracle `0.333`.

### 5.3 Correct vs deliberately mismatched operator metadata (noisy, aggregate ridge, fine NMSE, 5-seed means)

| Mode | Regime | Correct | Mismatched | Mismatched−Correct |
|---|---|---:|---:|---:|
| repeated | `single_rank_deficient` | 0.690 | 1.312 | +1.312 |
| repeated | `redundant_operators` | 0.690 | 1.048 | +1.048 |
| repeated | `complementary_full` | 0.368 | 3.053 | +3.053 |
| repeated | `complementary_partial` | 0.403 | 1.064 | +1.064 |
| independent | `single_rank_deficient` | 0.691 | 1.309 | +1.309 |
| independent | `redundant_operators` | 0.692 | 1.055 | +1.055 |
| independent | `complementary_full` | 0.473 | 3.025 | +3.025 |
| independent | `complementary_partial` | 0.441 | 1.056 | +1.056 |

All 24 cells at N=512/2048 across modes/regimes show mismatched mean fine NMSE > correct mean (`all_mismatched_worse_than_correct=true`); correct metadata/operator fidelity is essential. No fine-target leakage is involved: mismatch only corrupts fit operator metadata; y remains from true operators and metrics compare to true fine/held-out probes.

### 5.4 Full-rank vs rank-deficient joint design and expected non-identifiability failures

- Full complementary design rank `32/null_dim=0`: full conditional-mean identifiable subspace; fine NMSE approaches oracle floor (~`0.343` repeated N=2048 noisy, `0.333` population).
- Single/redundant designs rank `8/null_dim=24`: nullspace NMSE `1.000` and nullspace recovery fraction `~0` in all seeds/regimes; `A_held_in` is not in their block-mean subspace (probe projection residual `0.354`), so its held-out NMSE ~`0.57`; `A_held_out` ~`0.55`. No spurious recovery.
- Partial designs rank `24/null_dim=8`: non-oracle shared W recovers identifiable conditional mean (`Ident NMSE` ~`0.295–0.351`) but nullspace NMSE remains `1.000` and nullspace recovery fraction is `0` (range `[-2.22e-16, 1.11e-16]` across the 40 Gate-S3 cells) vs privileged fine-oracle nullspace recovery ~`0.38–0.39`. `A_held_out` (containing partial-nullspace component) heldout NMSE ~`0.457–0.464`, worse than `A_held_in` ~`0.232–0.243`; non-identifiable components are **not** reported as recovered.

### 5.5 Invariance to observationally equivalent nullspace perturbations

Across `300` correct configs with nonempty `null(S_train)`:
- max training coarse-prediction perturbation difference `4.32e-16`; max validation `3.70e-16`; max identifiable prediction difference `1.90e-16`; max partial-design held-out `A_held_in` prediction difference `0.0` (rows in `U_train`);
- single/redundant expected non-invariance for `A_held_in` (outside their rank-8 subspace) max `0.701`;
- held-out `A_held_out` perturbation difference min `0.639` / max `1.402`; nullspace prediction change min `0.839` / max `1.402`; fine prediction change min `0.839` / max `1.402`;
- control pass `true` (observationally equivalent perturbations leave training coarse and identifiable predictions invariant while changing nullspace/fine predictions and outside-subspace held-out predictions). Full-rank design has empty nullspace (`null_dim=0`), not applicable.

### 5.6 Individual latent reconstruction diagnostic (separate from conditional-mean prediction)

Repeated `complementary_full` stacked operator condition number `3.732`; solving `A_stack ẑ = y_stack` per sample:
- **noiseless:** individual latent reconstruction MSE mean `4.33e-31` (exact recovery including residual η), while analytical conditional-mean oracle `M x` MSE is `8.0` (cannot predict individual η);
- **noisy:** individual latent reconstruction MSE mean `19.995` ≈ expected noise-only amplification `σ_obs²||A_stack^{-1}||_F²=20.0`; conditional-mean oracle remains `8.0`.

This confirms the required distinction: repeated full-rank measurements can in principle reconstruct an individual latent vector (with noise amplification), whereas conditional-mean prediction `W x` targets `E[z|x]=M x` and neither identifies/predicts individual latent residual without repeated measurements nor should be conflated with individual reconstruction. This diagnostic was never used for non-oracle training/selection.

---

## 6. Frozen Progression Gates (Final Clean Run; Independent Replay Verified)

Technical prechecks in runner all passed: configs 540/540, finite outputs, design/rank/probe checks, budget checks, metadata mismatch control, noiseless/noisy sanity, nullspace invariance, target-leakage guard architecture; final independent verification T1–T4 reported in `OOG_0_INDEPENDENT_VERIFICATION.md`.

| Gate | Frozen criterion | Result | Numerical evidence |
|---|---|---|---|
| **S1** | Noisy primary: complementary full identifiable-functional NMSE (`NMSE_fine` on `U_comp=R^32`) ≤`0.90×` matched-budget redundant in ≥4/5 seeds at N=512 and N=2048 (both sampling modes reported) | **PASS** | repeated N512: comp `0.3678` vs red `0.6899` (46.7% improvement, 5/5 seeds); repeated N2048: `0.3429` vs `0.6875` (50.1%, 5/5); independent N512: `0.4726` vs `0.6918` (31.7%, 5/5); independent N2048: `0.3817` vs `0.6879` (44.5%, 5/5) |
| **S2** | Noisy N=512 and N=2048: heldout-inside (`A_held_in`) NMSE for regime 5 lower than matched-budget single-operator regime 1 at both N and in ≥4/5 seeds each | **PASS** | repeated N512 `0.2428` vs `0.5686` (5/5); N2048 `0.2321` vs `0.5651` (5/5); independent N512 `0.2856` vs `0.5702` (5/5); N2048 `0.2423` vs `0.5665` (5/5) |
| **S3** | Partial/heldout-unidentified: non-oracle nullspace recovery fraction ≤0.05 all seeds at N=512/2048 | **PASS** | max `1.11e-16`, min `-2.22e-16` over 40 cells; nullspace NMSE `1.000`; oracle recovery contrast ~`0.38–0.39`; no non-identifiability recovery mislabeled |
| **S4** | Budget parity, no privileged supervision, conventional aggregate equivalence reported | **PASS** | 12/12 budget checks; selected equivalence max abs `1.17e-14`/rel `1.30e-14`; metric max diff `2.13e-13`; selected λ equal 540/540; `conventional_aggregate_explains_entire_benefit=true`; non-oracle no-target-leakage controls pass |

**Scientific qualification outcome:** **all S1–S4 pass** on the frozen clean run and are independently replayed. Because observation-consistent shared linear prediction is mathematically equivalent to joint aggregate-supervision regression and the conventional aggregate baseline explains the entire benefit, the **phenomenon is qualified but no new methodological contribution is established**. Final stage decision per frozen mapping and final report: **`OOG PHENOMENON QUALIFIED — METHODOLOGICAL GAP UNRESOLVED`**.

---

## 7. Artifacts, Run History, and Evidence Limitations

**Final clean private artifacts** under `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/oog0/` (not committed to Git): `oog0_freeze_receipt_v1.json`, `oog0_operators_v1.npz` (`5,893 B`, SHA `b014b526...`), `oog0_predictions_v1.npz` (`53,677,624 B`, SHA `a8582c57...`; `W_all` all methods/configs `float64`, primary aggregate assessment predictions `float32`, x/z assess/oracle outputs), `oog0_private_results_v1.json` (`7,317,227 B`, SHA `66a00d1a...`), `oog0_public_summary_v1.json`, `oog0_resource_receipt_v1.json`, execution/replay logs, `oog0_replay_receipt_v1.json` (SHA `4a0f335d...`), plus preserved failed/pre-fix runs `initial_run_v1/` (`65,914,319 B`) and `run_v2_before_metric_fix/` (`61,042,788 B`) each with `SHA256SUMS.txt`. Total private OOG-0 root `192,111,152 B` including reference copies (~`4.10 MB` local files; transfer ~`5.8 MB` referenced downloads) — well under `500 MB` storage and `50 MB` reference-transfer caps. No raw/private data, predictions, checkpoints, credentials, or private caches committed to Git.

**Limitations:** This is a controlled synthetic linear-Gaussian qualification only (no real data, no neural networks, no OOG-1). Results establish behavior of the frozen identifiability/aggregate-supervision design under the declared operators/noise/splits; they do not prove novelty or real-world method performance. Pre-score errata and initial failed runs (solver numerical leakage and control-summary/metric bugs) are documented and preserved; the final clean run used unchanged frozen objective/data/operators/gates after implementation-only corrections. Novelty remains provisional; conventional aggregate-supervision regression explains the entire phenomenon, so methodological contribution is unresolved.
