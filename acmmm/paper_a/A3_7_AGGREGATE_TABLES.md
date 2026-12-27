# A3-7 Aggregate Tables — Representation-Conditioned Interaction Utility Feasibility

## 1. Gate 2 mathematical checks and counterexample values

| Check | Result |
|---|---|
| `blackwell_symmetric_chain_factorization` | YES |
| `clean_identity_fixtures_match_A3_6` | YES |
| `degradation_increases_A_repr_while_decreasing_MI` | YES |
| `finite_learner_decomposition_identity` | YES |
| `marginal_confusion_matrices_nonidentify_A_repr` | YES |
| `probe_choice_same_accuracy_diff_A_repr` | YES |
| `support_forest_zeroes_A_repr` | YES |

### Degradation counterexample (binary single-cell task, modality-1 BSC degradation)

| State | A_repr | Bayes NLL B | Additive NLL M | Joint MI I(R1,R2;Y) | Joint Bayes acc |
|---|---:|---:|---:|---:|---:|
| before (e2=0.1, e1=0) | 0.00000000 | 0.1625 | 0.1625 | 0.3998 | 0.9500 |
| after (e2=0.1, e1=0.1) | 0.00155621 | 0.2868 | 0.2884 | 0.2755 | 0.9050 |

- A_repr increase `0.001556206` while joint MI decreases `0.124283550` (local stochastic degradation of modality 1 only).

### Identifiability counterexamples (identical marginal confusion matrices; correlated errors)

| Task | eps | corr c | A_repr | Bayes NLL B | Additive NLL M | Joint Bayes acc | Joint MI |
|---|---:|---:|---:|---:|---:|---:|---:|
| XOR | 0.3 | 0.0 | 0.0129 | 0.6803 | 0.6931 | 0.5800 | 0.0129 |
| XOR | 0.3 | 1.0 | 0.6931 | -0.0000 | 0.6931 | 1.0000 | 0.6931 |
| AND | 0.2 | 0.0 | 0.0013 | 0.4252 | 0.4265 | 0.8200 | 0.1372 |
| AND | 0.2 | 1.0 | 0.1763 | 0.2502 | 0.4265 | 0.9000 | 0.3121 |

- XOR A_repr difference `0.680292`; AND A_repr difference `0.174974` with **identical additive NLL** M (`0.426486`).

### Probe-choice counterexample (identical per-modality accuracy 0.90)

| Task | Probe pair | Acc1/Acc2 | A_repr | Bayes NLL | Joint Bayes acc |
|---|---|---:|---:|---:|---:|
| XOR | sym_sym | 0.90/0.90 | 0.2218 | 0.4714 | 0.8200 |
| XOR | asym_asym | 0.90/0.90 | 0.2642 | 0.4290 | 0.8200 |
| AND | sym_sym | 0.90/0.90 | 0.0016 | 0.2868 | 0.9050 |
| AND | asym_asym | 0.90/0.90 | 0.0226 | 0.2620 | 0.9100 |

- Support: XOR full 2×2 support A_repr `0.693147`; after removing one cell (forest support) A_repr `2.49e-11`.
- Finite-learner decomposition identity max error `2.220e-16`.

## 2. Nine A3-6 mixed-stratum orbit fixtures

| Orbit | Size | Matrix (row-major) | LP feasible | Latent A_add | S_BROJA | acc1/acc2 | I1/I2 (nats) |
|---:|---:|---|---:|---:|---:|---|---|
| 26 | 216 | `221110000` | True | 0.000000 | 0.424343 | 0.778/0.444 | 0.637/0.116 |
| 41 | 216 | `121211000` | False | 0.308065 | 0.308065 | 0.778/0.444 | 0.637/0.116 |
| 45 | 54 | `211100100` | True | 0.000000 | 0.636514 | 0.667/0.667 | 0.328/0.328 |
| 59 | 108 | `112010100` | False | 0.308065 | 0.308065 | 0.667/0.667 | 0.328/0.328 |
| 60 | 432 | `212010100` | False | 0.308065 | 0.403959 | 0.667/0.556 | 0.424/0.270 |
| 63 | 432 | `221110100` | True | 0.000000 | 0.547331 | 0.667/0.556 | 0.424/0.270 |
| 67 | 108 | `221210100` | True | 0.000000 | 0.790547 | 0.556/0.556 | 0.308/0.308 |
| 70 | 432 | `202210100` | True | 0.000000 | 0.547331 | 0.556/0.667 | 0.270/0.424 |
| 74 | 432 | `122210100` | False | 0.308065 | 0.520237 | 0.556/0.556 | 0.308/0.308 |

## 3. Gate 3 grid summary (702 evaluations: 9 orbits × 2 orientations × 39 channels)

| Channel family | n | mean A_repr | median A_repr | max A_repr | frac A_repr>0.01 | mean B | mean joint Bayes acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| SYM_CHAIN | 90 | 0.0436 | 0.0017 | 0.3081 | 0.4444 | 0.7194 | 0.6566 |
| LOCAL1_CHAIN | 90 | 0.0592 | 0.0150 | 0.3081 | 0.5667 | 0.4639 | 0.7802 |
| LOCAL2_CHAIN | 90 | 0.0592 | 0.0150 | 0.3081 | 0.5667 | 0.4639 | 0.7802 |
| MIXED_CHAIN | 90 | 0.0407 | 0.0204 | 0.1915 | 0.6000 | 0.7095 | 0.6985 |
| ASYM_GRID | 108 | 0.0145 | 0.0083 | 0.0523 | 0.4259 | 0.8688 | 0.6005 |
| CLASS_DEP | 54 | 0.0373 | 0.0309 | 0.1081 | 0.9259 | 0.7537 | 0.6870 |
| CORR | 180 | 0.1049 | 0.0700 | 0.3681 | 0.8667 | 0.8156 | 0.6395 |

- Overall A_repr range `[0.000000, 0.368144]`, median `0.022537`; positive `>1e-4`: `579/702`.
- Orientation differences for asymmetric families (ASYM_GRID + CLASS_DEP): n=81 paired channel settings, mean `|ΔA|` = `0.001502`, max `0.010724`, count `>0.01`: `3`.

## 4. Blackwell-ordered degradation chains

| Chain | sequences | numeric violations (>1e-6) | material violations (>1e-4) | max increase | max B decrease |
|---|---:|---:|---:|---:|---:|
| SYM_CHAIN | 18 | 10 | 10 | 0.070115 | 0.00000000 |
| LOCAL1_CHAIN | 18 | 7 | 7 | 0.106421 | 0.00000000 |
| LOCAL2_CHAIN | 18 | 7 | 7 | 0.106421 | 0.00000000 |
| MIXED_CHAIN | 18 | 4 | 4 | 0.041232 | 0.00000000 |

- All `28` material violations occur at transition level 0→1 (identity/LP-feasible A_repr=0 → positive A_repr after one degradation step); B (`H(Y|R1,R2)`) is nondecreasing along every chain (max B decrease `0.0`).

| Chain | Orbit | Orient | Level | A_from | A_to | delta A | B_from | B_to |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| SYM_CHAIN | 26 | 0 | 0→1 | 0.0000 | 0.0412 | 0.0412 | 0.0000 | 0.6246 |
| SYM_CHAIN | 26 | 1 | 0→1 | 0.0000 | 0.0412 | 0.0412 | 0.0000 | 0.6246 |
| LOCAL1_CHAIN | 26 | 0 | 0→1 | 0.0000 | 0.0725 | 0.0725 | 0.0000 | 0.4912 |
| LOCAL1_CHAIN | 63 | 0 | 0→1 | 0.0000 | 0.0513 | 0.0513 | 0.0000 | 0.4163 |
| LOCAL2_CHAIN | 26 | 1 | 0→1 | 0.0000 | 0.0725 | 0.0725 | 0.0000 | 0.4912 |
| LOCAL2_CHAIN | 63 | 0 | 0→1 | 0.0000 | 0.0282 | 0.0282 | 0.0000 | 0.3414 |
| MIXED_CHAIN | 26 | 1 | 0→1 | 0.0000 | 0.0412 | 0.0412 | 0.2276 | 0.6246 |
| MIXED_CHAIN | 45 | 0 | 0→1 | 0.0000 | 0.0090 | 0.0090 | 0.3414 | 0.5834 |

Example full SYM sequence for orbit 26 orientation 0 (eps levels 0, 1/6, 1/3, 1/2, 2/3): A_repr = `[0.0000, 0.0412, 0.0113, 0.0008, 0.0000]`, B = `[0.0000, 0.6246, 0.8937, 1.0224, 1.0609]`.

## 5. Correlated-error matched marginal controls (CORR family)

- 36 task/eps groups; max absolute difference in marginal probe accuracy/MI across `corr c` = `2.78e-16`; all groups have A_repr range >1e-3 (`36/36`), max range `0.327011` nats.

| Orbit | Orient | eps | A(c=0) | A(c=1) | range | joint acc(c=0) | joint acc(c=1) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 59 | 0 | 0.50 | 0.00093 | 0.32794 | 0.32701 | 0.514 | 0.667 |
| 59 | 1 | 0.50 | 0.00093 | 0.32794 | 0.32701 | 0.514 | 0.667 |
| 45 | 0 | 0.50 | 0.00048 | 0.32742 | 0.32694 | 0.528 | 0.667 |
| 45 | 1 | 0.50 | 0.00048 | 0.32742 | 0.32694 | 0.528 | 0.667 |
| 74 | 0 | 0.50 | 0.00169 | 0.31990 | 0.31821 | 0.431 | 0.611 |
| 74 | 1 | 0.50 | 0.00169 | 0.31990 | 0.31821 | 0.431 | 0.611 |
| 74 | 0 | 0.25 | 0.05679 | 0.36814 | 0.31135 | 0.663 | 0.806 |
| 74 | 1 | 0.25 | 0.05679 | 0.36814 | 0.31135 | 0.663 | 0.806 |

## 6. Matched diagnostic controls

| Analysis | tolerance | pairs within tol | pairs sep ≥0.01 | same-task sep pairs | max |ΔA_repr| |
|---|---:|---:|---:|---:|---:|
| frozen primary (primary_0.005) | 0.005 | 451 | 122 | 0 | 0.30807 |
| frozen primary (sensitivity_0.001) | 0.001 | 419 | 114 | 0 | 0.30807 |
| post-hoc sensitivity incl. latent A/BROJA (0.005) | 0.005 | 148 | 4 | NA | 0.05190 |
| post-hoc sensitivity incl. latent A/BROJA (0.01) | 0.01 | 162 | 4 | NA | 0.05190 |
| post-hoc sensitivity incl. latent A/BROJA (0.02) | 0.02 | 204 | 20 | NA | 0.05508 |

Matched pairs include different channels/tasks matched within tolerance on all listed observed diagnostics; matching is independent of A_repr (A_repr separation only summarized after matching).

## 7. Spearman rank correlations with A_repr (all 702 evaluations)

| Diagnostic | Spearman rho |
|---|---:|
| MI_R1R2_Y | 0.3679 |
| MI_R1_Y | 0.1272 |
| MI_R2_Y | 0.2643 |
| joint_bayes_acc | 0.4318 |
| latent_A_add | 0.2645 |
| latent_I1_Y | -0.0319 |
| latent_I2_Y | -0.0359 |
| latent_S_BROJA | -0.2051 |
| latent_acc1 | -0.0581 |
| latent_acc2 | -0.0460 |
| probe_acc1 | 0.0691 |
| probe_acc2 | 0.1678 |

## 8. Gate 2/3/4 verification summary

- Gate 2 math: `A3_7_MATH_FEASIBILITY_VERIFIED` (7/7 checks).
- Gate 3 synthetic: `A3_7_GATE3_SYNTHETIC_VERIFIED` (11/11 checks); classification `INSUFFICIENT_IDENTIFIABILITY`.
- Gate 4 independent verifier: `A3_7_GATE4_VERIFIED` (12/12 checks); 702 rows independently recomputed max error `3.70e-11`, metric max error `0.00e+00`; max-entropy identity errors A `4.88e-13`, marginal `1.13e-09`, entropy gap `1.42e-11`; tamper rejection `True`.
- Final classification: **`INSUFFICIENT_IDENTIFIABILITY`**.
