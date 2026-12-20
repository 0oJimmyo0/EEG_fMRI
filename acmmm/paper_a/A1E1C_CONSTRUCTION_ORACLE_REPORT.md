# A1-E1C C2 Construction-Level Privileged Emotion Oracle Report

**Date:** 2026-12-20  
**Base HEAD:** `acaf116df11f904b7211ff14ed2ae184316fc9c6`  
**Final Valid Pre-Score Freeze Receipt SHA-256:** `be73ff22deb09ade11197739426a08aa031ddf6c1d9823820aee1a49307bbd47`  
**C2 Public Receipt:** `acmmm/paper_a/receipts/A1E1C_CONSTRUCTION_ORACLE_RECEIPT.json` SHA-256 `55ea6613224183792d909c96670fe294c6aa538b8cbe508a71989596bbfaa673`  
**Construction-Level Official PID Source:** `acmmm/paper_a/receipts/A1E1C_PID_INFORMATION_RECEIPT.json` SHA-256 `006964f730a024be51163859085bb94cee1195ece26f0922d0bfe088969ca162` (C3 official PID; C2 exported private role joint counts)  
**Status:** **`CONSTRUCTION_ORACLE_COMPLETED`**.

## 1. Privileged Inputs and Source-Only Rules

Only **original video emotion** and **donor audio emotion** were used as privileged categorical inputs. The irony flag, target label as input, speaker identities, and direct swap indicators were excluded; target labels were used only as fitting/evaluation loss and construction-count summaries. All predictors were fitted on `source_train` only; selection (group-macro unclipped NLL) and scalar temperature calibration were on `source_select` only; assessment roles were never used for fitting/selection/calibration. No stochastic readout seeds were sampled (deterministic categorical fits).

Frozen model families/grids: smoothed unimodal categorical lookups (`alpha in {0.001,0.01,0.1,1.0,10.0}`), additive-logit `b_y + U[x1,y] + V[x2,y]` with L2 penalty on `U,V` excluding intercept, saturated joint logit `b_y + W[x1,x2,y]` with L2 penalty on `W` excluding intercept (`lambda in {0.001,0.01,0.1,1.0,10.0}`), L-BFGS-B `gtol=1e-8, ftol=1e-12, maxiter=5000, maxfun=50000`. Selected settings: `selected_unimodal = audio_donor_emotion_unimodal` (`alpha=0.001`; source_select NLL `0.381850` vs video `0.456428`), `selected_additive_lambda = 0.001` (source_select NLL `0.063794`), `selected_saturated_lambda = 0.001` (source_select NLL `0.044624`). All grid optimizers converged (`success` or `max|grad| <= 1e-5`).

Every role contained all 7 classes and all 6 original/donor emotion levels; the deterministic construction map (`label = original_emotion` when equal, else `SAR=6`) had **0 violations** in all roles.

## 2. Cell Coverage and Occupancy (Finite Role Frequencies)

| Role | Rows | Occupied `(x1,x2)` cells | Empty cells (of 36) | Occupied triples (of 252) | Min/max occupied cell count | Class coverage |
|---|---:|---:|---:|---:|---|---|
| `source_train` | 2,753 | 19 | 17 | 19 | 8 / 488 | 0–6 complete |
| `source_select` | 628 | 19 | 17 | 19 | 2 / 109 | 0–6 complete |
| `source_assess` | 661 | 19 | 17 | 19 | 3 / 116 | 0–6 complete |
| `development_assess` | 878 | 19 | 17 | 19 | 3 / 155 | 0–6 complete |

All four roles have exactly 19 occupied cells (6 diagonal `(a,a)` cells + 13 off-diagonal cells) and 17 empty cells; occupied triples equal occupied cells because each cell carries a single observed label in these finite role samples. These are finite-sample support facts, not a claim about true population probabilities.

## 3. Predictive Performance, Decomposition, and Irony Metrics

Raw group-macro unclipped NLL (nats) and calibrated sensitivity (source_select-only model-specific temperatures; `micro` primary, `group_macro` sensitivity):

| Role | Model | Raw NLL (gm) | Raw acc | Raw macro-F1 | Raw SAR recall / F1 | Micro-cal NLL (gm) | Group-macro-cal NLL (gm) |
|---|---|---:|---:|---:|---:|---:|---:|
| `source_assess` | video emotion unimodal | 0.446591 | 0.8336 | 0.7790 | 0.0 / 0.0 | 0.446667 | 0.446722 |
| `source_assess` | audio donor emotion unimodal | 0.372562 | 0.8336 | 0.7931 | 0.0 / 0.0 | 0.372232 | 0.372292 |
| `source_assess` | additive logit | 0.063276 | 1.0000 | 1.0000 | 1.0 / 1.0 | 0.0 (lower-bound temp) | 0.0 (lower-bound temp) |
| `source_assess` | saturated joint logit | 0.043814 | 1.0000 | 1.0000 | 1.0 / 1.0 | 0.0 (boundary-near temp) | 0.0 (boundary-near temp) |
| `development_assess` | video emotion unimodal | 0.456477 | 0.8337 | 0.7801 | 0.0 / 0.0 | 0.456422 | 0.456419 |
| `development_assess` | audio donor emotion unimodal | 0.382723 | 0.8337 | 0.7934 | 0.0 / 0.0 | 0.381817 | 0.381790 |
| `development_assess` | additive logit | 0.065202 | 1.0000 | 1.0000 | 1.0 / 1.0 | 0.0 (lower-bound temp) | 0.0 (lower-bound temp) |
| `development_assess` | saturated joint logit | 0.044259 | 1.0000 | 1.0000 | 1.0 / 1.0 | 0.0 (boundary-near temp) | 0.0 (boundary-near temp) |

Unimodal predictors capture the 5 diagonal emotions but predict **zero SAR recall/F1** because off-diagonal contradiction cells map to SAR while unimodal emotion marginals are dominated by diagonal labels. Additive and saturated categorical logits both attain perfect role accuracy/macro-F1/SAR recall/F1 in these finite role samples.

**Calibration boundary result (negative/sensitivity finding preserved):** source_select raw performance of additive/saturated models is perfect accuracy; temperature optimization under micro and group-macro objectives drives additive temperatures to the lower bound `logT ≈ -2.99999` (`T ≈ 0.04979`, boundary flag true), while saturated `T ≈ 0.08398` (`logT ≈ -2.477`). Consequently, calibrated additive/saturated NLLs collapse to numerical zero and calibrated predictive `I` becomes `~1e-13`, unlike raw values. This is a calibration/saturation degeneracy on these privileged categorical predictors, reported explicitly and not interpreted as genuine strong interaction.

**Raw and calibrated `U/I/M` decomposition (group-macro NLL, nats):**

| Role | Objective | `R_uni` | `R_add` | `R_sat` | `U` | `I` | `M` | Identity error |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `source_assess` | raw | 0.372562 | 0.063276 | 0.043814 | 0.309287 | 0.019461 | 0.328748 | 0.0 |
| `source_assess` | micro-cal | 0.372232 | 0.0 | 0.0 | 0.372232 | 0.0 | 0.372232 | 0.0 |
| `source_assess` | group-macro-cal | 0.372292 | 0.0 | 0.0 | 0.372292 | 0.0 | 0.372292 | 0.0 |
| `development_assess` | raw | 0.382723 | 0.065202 | 0.044259 | 0.317522 | 0.020943 | 0.338464 | 0.0 |
| `development_assess` | micro-cal | 0.381817 | 0.0 | 0.0 | 0.381817 | 0.0 | 0.381817 | 0.0 |
| `development_assess` | group-macro-cal | 0.381790 | 0.0 | 0.0 | 0.381790 | 0.0 | 0.381790 | 0.0 |

All `U/I/M` identities hold to `<=1e-12`. Extended per-class precision/recall/F1/support/NLL and SAR metrics for all models/roles/objectives are in the public receipt.

## 4. Descriptive Empirical Plug-in Population-Oracle Quantities (Not True Population Risks)

Computed from each role’s finite empirical cell frequencies; explicitly descriptive plug-in quantities, not true population probabilities or population Bayes risks. Empirical saturated conditional entropy is exactly 0 because the observed finite role counts obey the deterministic map; this does **not** prove true population conditional entropy is zero.

| Role | `H_emp(Y|X1)` | `H_emp(Y|X2)` | `H_emp(Y|X1,X2)` | `R_uni` | `R_add` (unpenalized additive min CE) | `R_joint` | `U` | `I_emp = R_add - R_joint` | `M` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `source_train` | 0.449104 | 0.362349 | 0.0 | 0.362349 | 6.4009e-08 | 0.0 | 0.362349 | 6.4009e-08 | 0.362349 |
| `source_select` | 0.448632 | 0.377237 | 0.0 | 0.377237 | 3.0481e-08 | 0.0 | 0.377237 | 3.0481e-08 | 0.377237 |
| `source_assess` | 0.444460 | 0.369621 | 0.0 | 0.369621 | 5.8050e-08 | 0.0 | 0.369621 | 5.8050e-08 | 0.369621 |
| `development_assess` | 0.445597 | 0.372162 | 0.0 | 0.372162 | 4.4394e-08 | 0.0 | 0.372162 | 4.4394e-08 | 0.372162 |

All empirical oracle identities hold to `<=1e-12`; additive-oracle optimizer converged in every role. In these finite role frequencies the unpenalized additive empirical oracle reaches essentially zero risk (`I_emp ~ 3e-08–6.4e-08` nats), whereas the regularized source-fitted raw additive predictor has raw `I ≈ 0.0195–0.0209` nats and calibrated `I ≈ 0` due to the boundary temperature. Thus the construction-level empirical interaction requirement is effectively zero (below the frozen `0.005` nats rubric magnitude), while construction-level official PID synergy is positive (below). These are distinct estimands and are not equated.

## 5. Construction-Level Official PID (Computed in C3; Finite Empirical Frequencies)

Official mutual-information-minimization PID on the C2 empirical `(6 x 6 x 7)` role joint count distributions (nats; bits = nats/ln2; all identities `<=4.44e-16`; ECOS returned `optimal_inaccurate` on the `6x6x7` problems while CLARABEL returned optimal and was accepted via frozen fallback, with all solver statuses/residuals recorded; SCS never invoked):

| Role | `R` | `U_cond0` (`UI(0)`) | `U_cond1` (`UI(1)`) | `S` nats | `S` bits | `I_P(X1,X2;Y)` |
|---|---:|---:|---:|---:|---:|---:|
| `source_train` | 1.374934 | 0.198761 | 0.112005 | 0.250344 | 0.361170 | 1.936043 |
| `source_select` | 1.386291 | 0.173524 | 0.102128 | 0.275109 | 0.396898 | 1.937052 |
| `source_assess` | 1.387193 | 0.178215 | 0.103376 | 0.266245 | 0.384111 | 1.935030 |
| `development_assess` | 1.397650 | 0.165239 | 0.091803 | 0.280359 | 0.404473 | 1.935051 |

**Interpretation boundary:** construction-level PID synergy (`S ≈ 0.266–0.280` nats on assessment roles) is positive and distinct from empirical predictive interaction `I_emp ≈ 0` and from source-fitted/calibrated predictive `I` (`0.0195` raw / `0` calibrated on `source_assess`). Construction-level privileged emotion requirements differ from interaction accessible through frozen 512-D representations; no PID value is substituted for predictive `I`, EMAP, or LSMI. All counts are finite role frequencies with empty cells and no true-population probability claim.
