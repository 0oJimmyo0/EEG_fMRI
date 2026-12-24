# ICME-R14B2 Final Report — Offset Identity, Analytical Invariance, and Independent Intervention Verification

**Stage:** ICME-R14B2 (`codex/t0-transfer-r11b`). **Starting HEAD:** `3416a2281bb2444a7f63547d7c6bb006a0411d58`.  
**Verification:** **`15/15 PASS`** (`r14b2_offset_identity_and_audit.json`, `wall_s = 231.43`, zero stderr).  
**Status:** Complete; **explicit STOP after R14B2**. No new datasets, methodology search, R14C, or manuscript drafting.

---

## 1. Tasks 1 & 2 — Analytical Invariance & Permutation Sensitivity

Under equal-weight participant offset reassignment $\pi \in S_N$ ($P_e(\pi) = P_e(0) + b_{\pi(e)}$):
$$D(\pi) = D_{\text{centered}} + \underbrace{E_{\text{offset,inv}}}_{\text{EXACT invariant }\forall\pi\in S_N} + \frac{1}{N}\sum_{e=1}^N M_{e,\pi(e)}$$

| Dataset / Budget | `D_id` = `D_cent` + `E_inv` + `cross_id` | R14B cyclic | Perm all mean (`anal diff`) | `[q05, q95]` | `id − mean` (`p_ge` / `p_le`) | Derang mean (`anal diff`) |
|---|---|---:|---:|---|---:|---:|
| **`ds003768 B270`** (`10k` MC) | `+0.001711` = `-0.000657` + `+0.002322` + `+0.000046` | `+0.001623` | `+0.001833` (`2.63e-6`) | `[+0.001304, +0.002376]` | `-0.000122` (`0.642`/`0.358`) | `+0.001844` (`2.59e-6`) |
| **`ds003768 B180`** (`10k` MC) | `-0.000607` = `-0.001463` + `+0.001736` + `-0.000880` | `-0.001838` | `-0.001031` (`5.06e-6`) | `[-0.002381, -0.000186]` | `+0.000425` (`0.259`/`0.741`) | `-0.001076` (`3.85e-7`) |
| **`ds002725 B360`** (exact `120`/`44`) | `-0.005871` = `-0.006034` + `+0.002112` + `-0.001950` | `-0.004854` | `-0.005229` (`0.00e+00`) | `[-0.006104, -0.004273]` | `-0.000642` (`0.833`/`0.175`) | `-0.005068` (`8.67e-19`) |
| **`ds002725 B180`** (exact `120`/`44`) | `+0.005404` = `+0.004080` + `+0.000624` + `+0.000700` | `+0.003565` | `+0.005309` (`0.00e+00`) | `[+0.003486, +0.007346]` | `+0.000095` (`0.467`/`0.542`) | `+0.005285` (`8.67e-19`) |

- **Exact algebraic identity:** R14B `D(1) - D(0)` ≡ R13D `D_mean_error` across all 4 designs (`diff <= 1e-13`). They are **NOT** independent confirmations.
- **Exact R14B reproduction:** Both `D_identity` and `D_cyclic_r14b` match R14B (`diff <= 1e-13`).
- **Descriptive permutation caveat:** Exchangeability across heterogeneous participants is not asserted as a formal null; permutation distributions are descriptive sensitivities, and no equivalence claim is made from non-significance.

---

## 2. Task 3 — Full-Refit Regularization Shrinkage & Inner-CV Audit

Selected penalty (`alpha_norm` median) and achieved effective `df` mean on `F1 N3 Arm A` under `full_refit`:

| Dataset / Budget | `γ = 0.0` (`alpha_med` / `df`) | `γ = 1.0` (`alpha_med` / `df`) | `γ = 2.0` (`alpha_med` / `df`) |
|---|---:|---:|---:|
| `ds003768 B270` | `100.0` / `6.30` | `1000.0` / `2.33` | `1000.0` / `0.69` |
| `ds003768 B180` | `100.0` / `6.20` | `1000.0` / `1.73` | `1000.0` / `0.76` |
| `ds002725 B360` | `100.0` / `5.18` | `100.0` / `4.34` | `1000.0` / `1.39` |
| `ds002725 B180` | `1000.0` / `2.82` | `1000.0` / `2.03` | `10000.0` / `0.98` |

When participant-mean offsets are amplified, `full_refit` increases regularization sharply (collapsing effective `df` from `6.30` to `0.69` on `ds003768 B270`), explaining why `full_refit` diverges from fixed-model quadratic growth.

**Inner-CV centering leakage audit:** Participant centering `X_p - mu_p` uses **strictly each participant's own allocated support rows** — zero validation-participant information enters inner-training standardization or SVD. `gesvd` fallback matches `sklearn.linear_model.Ridge(solver="svd")` on a rank-deficient centered fixture (`diff <= 1e-12`).

---

## 3. Task 4 — Explicit Classifications

1. **Aggregate offset-energy invariance:** **Mathematically EXACT** under equal-weight reassignment across all permutations $\pi \in S_N$ (`E_offset_invariant` verified on synthetic `N=4` fixture to `<= 1e-14`).
2. **Identity-specific offset contribution:** **Descriptive / unremarkable across all 4 designs.** Identity `D` lies squarely inside every permutation and derangement distribution (`p_ge = 0.259–0.833`; `ds003768 B270`: `id - mean = -0.000122`, `p_ge = 0.642`). No equivalence claim.
3. **Fixed-model mechanism:** **EXACT quadratic/linear algebra** confirmed (`anal_minus_emp = 0.00e+00` on exact enumerations, within MC SE on `10,000` draws).
4. **Full-refit sensitivity:** **Driven by regularization/df collapse** (`df`: `6.30 -> 0.69` on `ds003768 B270`).
5. **Cross-design consistency:** `D_id` consistently sits near the permutation center (`|id - perm_mean| <= 0.000642` across all 4 designs).
6. **Independence of R13D/R14B evidence:** **NOT independent** — R14B `fixed_eval_only D(1) - D(0)` is algebraically identical to R13D `D_mean_error` (additive interpretation correction).
7. **Remaining limitations:** Retrospective only; `ds002725` exploratory (`n = 5`); participant-offset centering is an unlabeled transductive diagnostic; zero causal neurological claims.
