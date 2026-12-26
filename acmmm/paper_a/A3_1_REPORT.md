# A3-1 Report — Matched Interaction-Necessity Benchmark Construction

**Status:** `A3_1_COMPLETE_VERIFIED_STOP_AFTER_A3_1`  
**Classification:** **`MATCHED_CONSTRUCTION_ONLY`**  
**Branch / Starting HEAD:** `codex/acmmm-audit` / `62aa9afaedd7e09a1b16de815da5e3ccfab08d5b`  
**Frozen Protocol:** [A3_1_FROZEN_PROTOCOL.json](A3_1_FROZEN_PROTOCOL.json)  
**Versioned A3-P Erratum:** [A3_1_A3P_ERRATUM.md](A3_1_A3P_ERRATUM.md)  
**Standalone Zero-Import Verifier:** [a3_1_verify.py](a3_1_verify.py)  
**Verification Receipt:** [A3_1_VERIFICATION_RECEIPT.json](receipts/A3_1_VERIFICATION_RECEIPT.json) (`8.78 s` CPU, `0` GPU, `0` private data, `0` installs).

---

## 1. Gate 1 — A3-P Numerical Audit

- Fixed IEEE-754 cancellation in scaled multiclass NLL via `log1p(sum_{k != y} exp(l_k - l_y))`, cross-checked against 80-digit `mpmath`: `CREMA-D irony` closed-form `t=50` NLL is **`6.200126626701394e-45`** (vs A3-P's cancellation-corrupted `6.156e-196`).
- Re-verified all 6 historical A3-P LP/Farkas certificates. Historical A3-P files preserved untouched.

---

## 2. Gate 2 — Certified Matched Pair (`Task A` vs `Task B`, Uniform `3×3`, `K=3`)

```
Task A (LP-FEASIBLE)      Task B (LP-INFEASIBLE, embedded XOR at [1:3, 1:3])
[[2, 2, 1],               [[2, 2, 1],
 [2, 1, 0],                [2, 1, 0],
 [1, 0, 0]]                [0, 0, 1]]
```

| Property | `Task A` (Additive) | `Task B` (Non-Additive) | Verification / Certificate |
|---|---:|---:|---|
| Class prevalence (`0, 1, 2`) | `(1/3, 1/3, 1/3)` | `(1/3, 1/3, 1/3)` | Exact |
| Input support | Uniform `3×3` | Uniform `3×3` | Exact |
| Unimodal Bayes acc `(X1, X2)` | **`(5/9, 5/9)`** | **`(5/9, 5/9)`** | Exact |
| `H(Y|X1) = H(Y|X2)` (nats) | **`0.790547`** | **`0.790547`** | Exact (`diff = 0.0`) |
| `I(X1;Y) = I(X2;Y)` (nats) | **`0.308065`** | **`0.308065`** | Exact (`diff = 0.0`) |
| Joint Bayes acc / `H(Y|X1,X2)` | `1.0` / `0.0` | `1.0` / `0.0` | Exact |
| **LP Additive-Logit Feasibility** | **FEASIBLE** | **INFEASIBLE** | `A`: `min_margin=1.0`; `B`: Farkas `‖Aᵀμ‖∞=0.0` |
| **Max Additive Accuracy** | **`9/9` (100%)** | **`8/9` (88.9%)** | Exact subset LP enumeration |
| **Min Additive NLL (nats)** | **`0.000000`** | **`0.308065`** | Unpenalized convex `L-BFGS-B` (`gtol=1e-12`) |
| **BROJA Redundancy `R` (nats)** | **`0.308065`** | **`0.037755`** | Frank-Wolfe + HiGHS (`eq_err<=2.8e-16`) |
| **BROJA Unique `U1 = U2` (nats)** | **`0.000000`** | **`0.270310`** | Exact |
| **BROJA Synergy `S` (nats)** | **`0.790547`** | **`0.520237`** | **`A` has `+0.2703` nats HIGHER `S`!** |

**Headline scientific discovery:** `Task A` (strictly additive, `0.0` additive NLL, `9/9` additive accuracy) has **`+0.2703` nats higher BROJA synergy `S`** than `Task B` (LP-infeasible, embedded XOR, `0.3081` additive NLL, `8/9` max additive accuracy). Why? In `Task A`, the identical marginal distributions `P(X1,Y)` and `P(X2,Y)` permit a maximal-redundancy coupling (`R = I(X1;Y), U1=U2=0`), pushing all residual entropy into `S`; in `Task B`, mismatched label-to-marginal permutations force `U1 = U2 = 0.2703 > 0`, shrinking `S`!

---

## 3. Gate 3 — Exhaustive `3×3` Balanced Enumeration & Robustness

Enumerating **all `1,680` balanced `3×3` three-class maps** under $S_3^{\text{row}} \times S_3^{\text{col}} \times S_3^{\text{label}} \times \mathbb{Z}_2^{\text{transpose}}$ (order `432`):
- Exactly **`10` inequivalent equivalence classes**: **`5` LP-feasible** and **`5` LP-infeasible** (full catalog in [A3_1_VERIFICATION_RECEIPT.json](receipts/A3_1_VERIFICATION_RECEIPT.json)).
- **Uniqueness theorem:** **EXACTLY `1`** `(bayes_acc_pair, H_y_given_xi_pair)` profile contains both a feasible and an infeasible class — **uniquely the `(Task A, Task B)` pair** (`acc=(5/9, 5/9), H=(0.790547, 0.790547)`, orbit sizes `108` feasible / `432` infeasible).
- **Imbalance robustness (`class 0 weight = 0.5`):** `Task A` stays `0.0000` vs `Task B = 0.2164` nats.
- **Unimodal observation noise (`eps` independent label flip on `X1` and `X2`):**

| Noise `ε` | `H(Y\|X1',X2')` (`A` / `B`) | `excess_add_A` | `excess_add_B` | Gap `B − A` |
|---:|---|---:|---:|---:|
| `0.00` | `0.0000` / `0.0000` | `0.0000` | `0.3081` | **`+0.3081`** |
| `0.05` | `0.3109` / `0.3113` | `0.0866` | `0.2447` | **`+0.1581`** |
| `0.15` | `0.6481` / `0.6484` | `0.0764` | `0.1284` | **`+0.0520`** |
| `0.30` | `0.9185` / `0.9184` | `0.0257` | `0.0349` | **`+0.0093`** |

*Confounding note:* Even mild unimodal encoder noise (`ε = 0.05`) makes `Task A` non-additive (`0.0866` nats) and cuts the `B − A` gap nearly in half (`+0.3081 -> +0.1581`).

---

## 4. Gate 4 — Multimedia Feasibility Matrix (Design Only — No Real-Data Runs)

| Asset | Relabeling Mapping | Identical Pairs? | Group Isolation | Semantic Naturalness | Main Risk |
|---|---|---|---|---|---|
| **`CoMM Trifeatures`** (`10×10` bimodal images) | Group 10 shapes/colors/textures into 3 balanced bins → apply `Task A` vs `Task B` | Yes | Source-image disjoint folds | **Controlled synthetic relabeling** (not naturally occurring) | Cleanest testbed for selective `SynIB` vs `NL_ADD` evaluation |
| **`CREMA-D`** (audio-video clips) | Subset/group 6 emotions into 3 balanced bins → apply `Task A` vs `Task B` | Yes | Official 5-fold speaker-disjoint splits | **Controlled synthetic relabeling** | Encoder noise `ε` narrows `B − A` gap; pairing leakage must stay role-local |

**Decisive future experiment (NOT executed here):** On identical paired `CoMM` (and/or `CREMA-D`) samples with matched supervision and group-disjoint splits, compare `SynIB` (`3f3d3b86...`) vs matched additive (`NL_ADD`) and standard fusion baselines across `(Task A, Task B)`. Because `Task A` has **higher `S_PID` (`0.791 vs 0.520`) yet ZERO additive excess risk (`0.0 vs 0.308`)**, a synergy method that tracks **interaction necessity** must selectively improve **`Task B` over `Task A`**, whereas a method that tracks **PID `S` or unimodal-masking regularization** could spuriously boost `Task A`!

---

## 5. Verdict & Strongest Reviewer Objections

- **Verdict:** **`MATCHED_CONSTRUCTION_ONLY`**
- **Strongest reviewer objections:**
  1. Applying `Task A` / `Task B` to grouped `CREMA-D` emotions or `CoMM` attributes is *controlled synthetic relabeling*, not a naturally occurring multimedia task.
  2. Under unimodal observation noise (`ε = 0.05–0.15`), `Task A` is no longer strictly additive, blurring the sharp discrete boundary.
  3. Real-data neural performance has not yet been tested under this exact `(Task A, Task B)` protocol.

**Explicit STOP after A3-1.** No real-data access, sealed evaluation, neural training, S10A, manuscript, ICME, or Paper B work executed.
