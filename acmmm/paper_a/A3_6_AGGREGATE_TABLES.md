# A3-6 Aggregate Tables — Exhaustive 3×3/3-class Enumeration

**Status:** `A3_6_COMPLETE_VERIFIED` · Protocol freeze `6b6b20bf…` · Full per-orbit table: [A3_6_ORBIT_TABLE.csv](A3_6_ORBIT_TABLE.csv) · Machine-readable aggregate: [A3_6_AGGREGATE_TABLES.csv](A3_6_AGGREGATE_TABLES.csv) · Receipt: [A3_6_GATE3_RESULTS_RECEIPT.json](receipts/A3_6_GATE3_RESULTS_RECEIPT.json)

## 1. Symmetry layers, denominators, LP feasibility, additive gap

| Layer | Orbits | Labeled funcs | Labeled frac (of 19,683) | LP-feasible orbits | LP-infeasible orbits | Feasible labeled frac | Feasible orbit frac | A_add mean (labeled) | A_add mean (orbit-wt) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `all` | 84 | 19683 | 1.0000 | 44 | 40 | 0.5056 | 0.5238 | 0.2144 | 0.2233 |
| `balanced_historical_subset` | 10 | 1680 | 0.0854 | 5 | 5 | 0.5000 | 0.5000 | 0.2433 | 0.3258 |
| `balanced_multimodal` | 9 | 1668 | 0.0847 | 4 | 5 | 0.4964 | 0.4444 | 0.2450 | 0.3620 |
| `full3` | 71 | 18150 | 0.9221 | 37 | 34 | 0.5104 | 0.5211 | 0.2121 | 0.2243 |
| `multimodal_dependent` | 81 | 19632 | 0.9974 | 41 | 40 | 0.5043 | 0.5062 | 0.2150 | 0.2316 |
| `nonconstant` | 83 | 19680 | 0.9998 | 43 | 40 | 0.5055 | 0.5181 | 0.2145 | 0.2260 |
| `nondegenerate_primary` | 70 | 18138 | 0.9215 | 36 | 34 | 0.5101 | 0.5143 | 0.2123 | 0.2275 |
| `row_or_col_only` | 3 | 51 | 0.0026 | 3 | 0 | 1.0000 | 1.0000 | 0.0000 | 0.0000 |

Orbit-size distribution (order-432 group): `{'108': 13, '12': 2, '216': 34, '3': 1, '36': 2, '432': 24, '54': 6, '72': 2}`; Burnside = `84.0` = 84 orbits; confirmed by Gate 4 independent enumeration.

## 2. Primary nondegenerate universe: additive-gap distribution (nats)

**labeled** (denominator 18,138 labeled functions; mean `0.2123`, sd `0.2422`, min `0.0000`, max `1.0986`):

| Quantile | 0% | 25% | 50% | 75% | 90% | 95% | 99% | 100% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A_add | 0.0000 | 0.0000 | 0.0000 | 0.3081 | 0.5580 | 0.6687 | 0.8125 | 1.0986 |

Histogram (fixed bins): exact 0 `0.5101`, (0,0.05] `0.0000` (all bins below 0.2 are zero), (0.2,0.4] `0.2412`, (0.4,∞) `0.2488`.

**orbit-weighted** (denominator 70 orbits; mean `0.2275`, sd `0.2703`, min `0.0000`, max `1.0986`):

| Quantile | 0% | 25% | 50% | 75% | 90% | 95% | 99% | 100% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A_add | 0.0000 | 0.0000 | 0.0000 | 0.4243 | 0.5671 | 0.7905 | 1.0986 | 1.0986 |

Histogram (fixed bins): exact 0 `0.5143`, (0,0.05] `0.0000` (all bins below 0.2 are zero), (0.2,0.4] `0.2143`, (0.4,∞) `0.2714`.

## 3. Exact matched families (primary nondegenerate universe)

- Exact matched strata (`match_key` = sorted global counts + canonical pair of row/column profile multisets): **53** (denominator 70 primary orbits / 18,138 labeled functions).
- Mixed matched families spanning additive (LP-feasible) and non-additive (LP-infeasible) tasks: **4**.
- All-function/balanced layers: all `66` strata / `4` mixed; historical balanced `(3,3,3)` `9` strata / `1` mixed; balanced+multimodal `8` / `1`.

| Mixed stratum key | Orbits | Labeled funcs | Feasible / infeasible orbits | Feasible / infeasible labeled | Orbit IDs | A_add range | S_BROJA range |
|---|---:|---:|---:|---:|---|---:|---:|
| `[[2,3,4],[[[0,0,3],[0,1,2],[0,1,2]],[[0,1,2],[1,1,1],[1,1,1]]]]` | 2 | 432 | 1 / 1 | 216 / 216 | `[26, 41]` | [0.0000, 0.3081] | [0.3081, 0.4243] |
| `[[1,4,4],[[[0,1,2],[0,1,2],[0,1,2]],[[0,1,2],[0,1,2],[0,1,2]]]]` | 2 | 162 | 1 / 1 | 54 / 108 | `[45, 59]` | [0.0000, 0.3081] | [0.3081, 0.6365] |
| `[[2,3,4],[[[0,1,2],[0,1,2],[0,1,2]],[[0,1,2],[0,1,2],[1,1,1]]]]` | 3 | 1296 | 2 / 1 | 864 / 432 | `[60, 63, 70]` | [0.0000, 0.3081] | [0.4040, 0.5473] |
| `[[3,3,3],[[[0,1,2],[0,1,2],[1,1,1]],[[0,1,2],[0,1,2],[1,1,1]]]]` | 2 | 540 | 1 / 1 | 108 / 432 | `[67, 74]` | [0.0000, 0.3081] | [0.5202, 0.7905] |

### Orbit details of mixed strata

| Orbit ID | Size | Matrix (row-major) | LP feasible | A_add | S_BROJA | Acc1/Acc2 |
|---:|---:|---|---:|---:|---:|---:|
| 26 | 216 | `221110000` | True | 0.000000 | 0.424343 | 0.778/0.444 |
| 41 | 216 | `121211000` | False | 0.308065 | 0.308065 | 0.778/0.444 |
| 45 | 54 | `211100100` | True | 0.000000 | 0.636514 | 0.667/0.667 |
| 59 | 108 | `112010100` | False | 0.308065 | 0.308065 | 0.667/0.667 |
| 60 | 432 | `212010100` | False | 0.308065 | 0.403959 | 0.667/0.556 |
| 63 | 432 | `221110100` | True | 0.000000 | 0.547331 | 0.667/0.556 |
| 70 | 432 | `202210100` | True | 0.000000 | 0.547331 | 0.556/0.667 |
| 67 | 108 | `221210100` | True | 0.000000 | 0.790547 | 0.556/0.556 |
| 74 | 432 | `122210100` | False | 0.308065 | 0.520237 | 0.556/0.556 |

## 4. Synergy–necessity reversals and ties (mixed strata)

| Statistic | Orbit-weighted count | Labeled-pair count | Denominator |
|---|---:|---:|---|
| Total unordered orbit pairs | 6 | 659016 | mixed-strata pairs |
| Strict reversals `(ΔS)(ΔA)<0` | 5 (0.833) | 472392 (0.717) | strict reversal |
| Feasible–infeasible reversals (higher-S task LP-feasible) | 5 | 472392 | all feasible–infeasible pairs = 5 orbit / 472,392 labeled |
| Synergy tie `|ΔS|≤1e-8` | 1 | 186624 | mixed pairs |
| Additive tie `|ΔA|≤1e-8` | 1 | 186624 | mixed pairs |
| Both ties | 1 | 186624 | mixed pairs |

*All 5 feasible–infeasible orbit pairs are strict reversals (100%); the sole tie is between the two feasible orbits in the 3-orbit stratum (identical A=0 and S within 1e-8).*

## 5. Existing A/B pair representativeness

- Task A (orbit 67, size 108): LP feasible=`True`, `A_add=0.000000`, `S_BROJA=0.790547`.
- Task B (orbit 74, size 432): LP feasible=`False`, `A_add=0.308065`, `S_BROJA=0.520237`.
- Same exact `match_key` = `True`; A-vs-B synergy–necessity reversal = `True`.
- Their matched stratum contains exactly 2 orbits / 540 labeled functions (1 feasible orbit / 108 functions; 1 infeasible orbit / 432 functions). It is **1 of 4** mixed primary strata (**1 of 5** feasible–infeasible orbit pairs).
- Primary-nondegenerate percentiles: Task A `A` pct orbit `0.514` / labeled `0.510`, `S` pct orbit `0.943` / labeled `0.970`; Task B `A` pct orbit `0.643` / labeled `0.665`, `S` pct orbit `0.486` / labeled `0.509`.
- *Interpretation:* A/B is representative of the **direction** of every feasible–infeasible reversal (5/5 orbit pairs), but is only one of 4 mixed families and covers 540/18,138 (3.0%) of primary nondegenerate labeled functions; it is not a generic template for a large family pool.

## 6. Reusable outcome-blind suite feasibility (frozen criteria)

- Mixed strata: **4** (threshold ≥10); total feasible–infeasible orbit pairs: **5** (threshold ≥20); strata with ≥2 feasible and ≥2 infeasible orbits: **0** (threshold ≥5).
- **Classification: `SUITE_LIMITED`** — systematic expansion of this 3×3/3-class exact-matched suite is **not justified** under the frozen criteria; no adaptive relaxation or larger alphabet was attempted.

## 7. Numerical validation

- LP certificates verified on all 84 orbits (`primal_unverified=0`, `farkas_unverified=0`); additive NLL optimization max gradient `1.57e-09`; min positive infeasible `A_add = 0.308065`; BROJA marginal equality error `3.55e-15`, PID sum error `2.22e-16`; all 84 orbits converged.
- Gate 4 independent reconstruction: max additive NLL `4.41e-12`; BROJA `0.0`; max-entropy gap vs additive NLL `1.67e-10` across all 84 orbits; AND/XOR and historical A/B validated; 5 tamper injections rejected.
