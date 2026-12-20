# A1-E1C C3 Official PID and LSMI Information-Estimator Report

**Date:** 2026-12-20  
**Base HEAD:** `acaf116df11f904b7211ff14ed2ae184316fc9c6`  
**Final Valid Pre-Score Freeze Receipt SHA-256:** `be73ff22deb09ade11197739426a08aa031ddf6c1d9823820aee1a49307bbd47`  
**Official PID Public Receipt:** `acmmm/paper_a/receipts/A1E1C_PID_INFORMATION_RECEIPT.json` SHA-256 `006964f730a024be51163859085bb94cee1195ece26f0922d0bfe088969ca162`  
**Official LSMI Public Receipt:** `acmmm/paper_a/receipts/A1E1C_LSMI_INFORMATION_RECEIPT.json` SHA-256 `8b9d7b989b91a45e05ff9f46b8feca488c4270cd2e167bdc5a74f774b913778e`  
**Status:** **`OFFICIAL_PID_INFORMATION_EVALUATION_COMPLETED`**; **`OFFICIAL_LSMI_INFORMATION_EVALUATION_COMPLETED`**. Official PID, official LSMI, predictive risk interaction `I`, EMAP gap, construction oracle, and historical product-conditional coupling are kept strictly distinct and are not equated.

## 1. Official PID (`pliang279/PID`, `pid_cvxpy` Environment; Never SCS)

Pinned official source hashes were verified (`synthetic/rus.py` SHA-256 `03dc6782…622d9`). The exact mutual-information-minimization problem (`sum_y rel_entr(Q_y, mean_y Q_y)` subject to sum-to-one, nonnegativity, and `P(X1,Y)`/`P(X2,Y)` marginals) was solved with explicit **ECOS primary** (`max_iters=10000`) and **CLARABEL crosscheck/fallback**; **SCS was never invoked** (`scs_invoked=false`; explicitly guarded solver paths). Components use official `rus.py` functions: `R=CoI(Q)`, `U_cond_id_0=UI(Q,0)` (unique X2 given X1), `U_cond_id_1=UI(Q,1)` (unique X1 given X2), `S=CI(P,Q)`, `I_P=I_P(X1,X2;Y)`; identity `R+U0+U1+S=I_P` holds to `<=1e-5` nats in all runs; natural-log nats with explicit `bits=nats/ln2`. Negative components, had any occurred, would be retained without clipping (no clipping applied).

### 1.1 Solver Status, Residuals, and Controls

- **Solver acceptance and crosscheck:** all `69` runs (`5` controls + `4` construction + `60` representation) had at least one optimal solver with constraints within tolerances. `65/69` accepted `ECOS` (status `optimal`, cross-solver max external objective/component disagreement `1.052e-07` nats `<=1e-4` over all both-optimal runs). On all `4` `6x6x7` construction-level problems, ECOS returned `optimal_inaccurate` while CLARABEL returned `optimal`; the frozen fallback accepted CLARABEL, all statuses/residuals recorded, no SCS invoked. All CLARABEL statuses `optimal`; all accepted solutions satisfy constraint residuals and `identity <=1e-5`. No negative component entries occurred in representation PID; preservation rule remains explicit.
- **Synthetic controls (existing A1-Q positive/negative fixtures):** all five official solutions matched stored official E0R components/objective to max abs diff **`5.55e-17` nats** (`OR`, `AND`, `XOR`, `NOISY_XOR_0P1`, `ADDITIVE_LOGIT_SYNERGY_BETA4`). Official PID differs from the preserved A1-Q product-conditional coupling (max difference `0.22957` bits on OR/AND) as expected; both definitions are reported and never interchanged. On the additive-logit fixture, official PID synergy is `0.180380` nats (`0.260234` bits) while exact A1-Q oracle non-additive predictive advantage is `|I| ≈ 1.1e-16` nats, demonstrating estimand separation.

### 1.2 Construction-Level Official PID (C2 Finite Role Counts)

Official mutual-information-minimization PID on the empirical `(6 original video emotion × 6 donor audio emotion × 7 labels)` distributions (nats; bits = nats/ln2; all identities `<=4.44e-16`; occupancy `19/36` joint cells and `19` occupied triples in all roles; ECOS `optimal_inaccurate`/CLARABEL `optimal` fallback on all four):

| Role | `R` | `U_cond_id_0` | `U_cond_id_1` | `S` nats | `S` bits | `I_P(X1,X2;Y)` |
|---|---:|---:|---:|---:|---:|---:|
| `source_train` | 1.374934 | 0.198761 | 0.112005 | 0.250344 | 0.361170 | 1.936043 |
| `source_select` | 1.386291 | 0.173524 | 0.102128 | 0.275109 | 0.396898 | 1.937052 |
| `source_assess` | 1.387193 | 0.178215 | 0.103376 | 0.266245 | 0.384111 | 1.935030 |
| `development_assess` | 1.397650 | 0.165239 | 0.091803 | 0.280359 | 0.404473 | 1.935051 |

### 1.3 Representation-Level Official PID (Source_train-Only Discretization)

Discretization source/predeclared grid: source_train-only per-modality z-score (`mean/std ddof=0`, floor `1e-6`) and KMeans (`k-means++`, `n_init=1`, `max_iter=300`, `tol=1e-4`, `lloyd`) at resolutions `(2,2),(3,3),(4,4)` and seeds `0..4`, applied without refit to all roles. Discretization determinism repeat (seed 0, K=2) matched exactly; target labels were not used for fitting; all clusters were occupied in all roles.

Representation PID was run on all four roles; primary `source_assess` and secondary `development_assess` summaries (per-seed means across seeds; all per-seed/per-resolution values are in the public receipt):

| Role | Resolution | `S` seed-mean nats | `S` range nats | Occupied joint cells | Occupied triples range | ECOS crosscheck max diff |
|---|---|---:|---|---|---:|---:|
| `source_assess` | 2×2 | 0.038635 | 0.02315–0.05011 | 4/4 | 26–28 | 1.43e-09 |
| `source_assess` | 3×3 | 0.089324 | 0.08354–0.09505 | 9/9 | 46–49 | 1.27e-08 |
| `source_assess` | 4×4 | 0.137538 | 0.13302–0.15422 | 16/16 | 79–82 | 9.36e-09 |
| `development_assess` | 2×2 | 0.029936 | 0.01809–0.03846 | 4/4 | 26–27 | 1.15e-09 |
| `development_assess` | 3×3 | 0.070768 | 0.06706–0.07612 | 9/9 | 52–56 | 2.93e-08 |
| `development_assess` | 4×4 | 0.113015 | 0.10852–0.11582 | 16/16 | 87–92 | 1.81e-08 |

`source_train` means are `0.045877`, `0.092056`, `0.121976` and `source_select` `0.012189`, `0.058154`, `0.110014` for 2×2/3×3/4×4. Representation PID synergy increases with resolution and is positive in every observed seed/resolution, but is finite-sample/representation-dependent and remains distinct from the construction-level `S` (`~0.266–0.280` nats) and from predictive `I`; occupied triples and cell counts are reported with each run to make finite-sample support explicit.

## 2. Official LSMI (`GeWu-Lab/LSMI_Estimator`, `lsmi_hydra` Environment)

Pinned official source hashes were verified and the official functions were called unchanged in the isolated `lsmi_hydra` environment (`torch 2.12.1`, `numpy 2.4.2`, real `hydra 1.3.2`, CPU single-thread, float32, `shuffle=False`, `num_workers=0`; no import stub, no code modification, no package installs). Official `get_mutual_info` uses natural-log `log(K) + log softmax(out)[y]` (uniform-prior log-score semantics; not exact MI); official entropy uses the `MargKernel` Gaussian-mixture density; official `RUS_adjustment` is preserved without clipping. Units are natural-log nats; bits = nats/ln2.

### 2.1 Units, RUS, and Synthetic Controls

- **Units probe:** official `get_mutual_info` on a deterministic perfect 2-class `Y=X1` probe returned mean `0.6931471824645996` nats (`ln2 = 0.6931471805599453`; abs diff `1.90e-09`; abs diff from numeric `1.0` bit `0.30685`), confirming natural-log nats rather than bits.
- **RUS direct probe:** official `RUS_adjustment` matched an independent implementation on all probe cases (`max diff <=1e-6`) and preserved total sum, `R+U1`, and `R+U2` identities.
- **Synthetic controls:** all `30` frozen A1-Q fixture controls (five regimes × sizes 64/256 × seeds 0–2, 30/30 epochs) passed finiteness, identity/independent recompute (`<=1e-5`), training convergence, entropy-loss convergence, determinism repeat (`<=1e-6`), state-unchanged evaluation, and replicated the stored E0 official qualification reference with max abs difference **`0.0`** (`controls_reference_comparison.all_control_reference_checks_ok=true`). Controls are positive/negative synthetic checks only; they are not equated with discrete PID or real-data results.

### 2.2 Real-Data Configuration and Held-Out Semantics

Frozen features were standardized source_train-only per modality (`mean/std ddof=0`, std floor `1e-6`, float32) and saved privately; modality 1 = video frozen 512-D features, modality 2 = audio donor-source frozen 512-D features. Official discriminators and entropy estimators were fitted on `source_train` only (`5` seeds, `30` discriminator + `30` entropy epochs, embed size `64`, 7 classes, batch `32`). After fitting, official `LSMI_estimation`/`get_mutual_info`/`get_entropy` were evaluated on exactly the same frozen models across all four roles: `source_train` (in-sample descriptive only), `source_select` (validation reporting only; no checkpoint/epoch/hyperparameter selection), `source_assess` (primary held-out), and `development_assess` (secondary held-out). Model parameter state hashes before/after all held-out role evaluations were identical in every seed (`state_unchanged_across_all_role_evaluations=true`), all official evaluation functions ran unchanged with `model.eval()`/`torch.no_grad()` semantics, no refit occurred, and held-out scoring was supported without material code changes (`blocker=None`).

Convergence receipts (all 5 seeds): discriminator source_train joint CE decreased from `1.937–1.996` to `0.0031–0.0042` nats and unimodal mean CE also decreased; entropy training losses were finite and decreased across logged epochs (e.g., seed 0: `59,381.8 → 9,902.2`); all seed gates passed. **Important held-out negative result:** source_select discriminator joint CE was much worse (`4.794–5.115` nats vs initial train CE `~1.94–2.00`) despite excellent source_train fit, showing severe overfitting/representation-generalization failure under held-out scoring; this was recorded, not tuned or hidden (no selection was performed on source_select or assessment roles).

### 2.3 Held-Out Official LSMI Components (nats; bits = nats/ln2)

Aggregate across seeds 0–4 (mean ± readout-seed SD; full per-seed nats/bits in receipt). Negative components appear with negative signs and are retained without clipping; tiny zero-valued synergy is RUS-adjusted output, not forced clipping.

| Role | `R` mean nats (bits) | `U1` mean nats (bits) | `U2` mean nats (bits) | `S` mean nats (bits) | Positive/negative seeds (`S`) |
|---|---:|---:|---:|---:|---|
| `source_train` (in-sample) | 1.3782 (1.9883) ±0.0033 | -0.0000 (-0.0000) ±0.0000 | 0.2269 (0.3273) ±0.0046 | 0.3372 (0.4864) ±0.0013 | 5/0 |
| `source_select` (validation) | 1.1844 (1.7087) ±0.0927 | -1.5626 (-2.2543) ±0.0921 | -2.6583 (-3.8351) ±0.1133 | -0.0000 (-0.0000) ±0.0000 | 4/1 |
| `source_assess` (primary held-out) | 1.0055 (1.4507) ±0.2105 | -1.4840 (-2.1410) ±0.2433 | -2.9752 (-4.2923) ±0.1957 | -0.0000 (-0.0000) ±0.0000 | 4/1 |
| `development_assess` (secondary held-out) | 0.3077 (0.4439) ±0.1123 | -1.5653 (-2.2582) ±0.1160 | -1.3663 (-1.9712) ±0.1265 | -0.0000 (-0.0000) ±0.0000 | 2/3 |

Per-seed returned means matched independent RUS recomputation from saved pointwise arrays with max abs diff `<=8.88e-16` and component-sum identity error `<=8.88e-16 <=1e-5`; all pointwise arrays were finite; negative component counts per seed/role were preserved and independently replayed. On held-out roles, `U1` and `U2` are negative in all 5 seeds (large negative values, not rounding noise), `R` is positive in all 5 seeds but drops from in-sample `1.378` to `1.006` (`source_assess`) and `0.308` (`development_assess`), while synergy `S` is numerically zero (`~±1e-16`, mixed signed-zero) under official RUS adjustment. This strong in-sample vs held-out discrepancy and negative unique components are reported as negative/instability evidence, not interpreted as positive synergy or equated with PID/EMAP/predictive `I`.

**Overall C3 interpretation boundary:** official PID synergy on construction/representation discretizations and official LSMI on held-out 512-D representations are distinct estimands with different support/assumptions; official PID/ECOS-CLARABEL controls passed, official LSMI controls/held-out semantics passed, and both preserve their disagreements/negative components. Neither estimator is substituted for predictive risk interaction `I`, EMAP gap, or one another.
