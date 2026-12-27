# A3-7 Gate 3 Synthetic Evidence Report

**Status:** `A3_7_GATE3_SYNTHETIC_VERIFIED` (11/11 checks)  
**Protocol (frozen before outcomes):** `A3_7_FROZEN_PROTOCOL.json`, SHA-256 `06b0a015a601ead219062353a5e19bd2186a5cb9d9836f6de9f5fcd1b20bd49e`  
**Receipt:** [A3_7_GATE3_SYNTHETIC_RECEIPT.json](receipts/A3_7_GATE3_SYNTHETIC_RECEIPT.json)  
**Evidence table:** [A3_7_SYNTHETIC_EVIDENCE.csv](A3_7_SYNTHETIC_EVIDENCE.csv) (`702` rows: 9 orbits × 2 orientations × 39 channels)  
**Aggregates:** [A3_7_AGGREGATE_TABLES.md](A3_7_AGGREGATE_TABLES.md)  
**Label:** deterministic bounded synthetic feasibility audit; no neural training, no fitting against historical A3-4R/A3-6R architecture outcomes; A3-4R/A3-6R retrospective only.

---

## 1. Frozen design

- **Orbits:** all nine A3-6 mixed-stratum orbits (`26,41,45,59,60,63,67,70,74`) in both ordered modality orientations (`rows=X1, cols=X2` and transpose) → **18 ordered tasks**. Latent fixtures reproduce A3-6 `A_add`, `S_BROJA`, unimodal accuracies and MIs.
- **Representations/probes:** discrete alphabet $R_1,R_2\in\{0,1,2\}$; induced $p_K(r_1,r_2,y)$; $A_{\mathrm{repr}}=M(p_K)-H_p(Y|R_1,R_2)$.
- **Channel families (39 evaluations/task = 702 rows):**
  1. `SYM_CHAIN`: symmetric 3-ary channels both modalities, $\epsilon\in\{0,\frac16,\frac13,\frac12,\frac23\}$ (5).
  2. `LOCAL1_CHAIN`: modality 1 degradation $\epsilon_1$ on the same grid, modality 2 identity (5).
  3. `LOCAL2_CHAIN`: modality 2 degradation on the grid, modality 1 identity (5).
  4. `MIXED_CHAIN`: modality 1 fixed $\epsilon_1=\frac16$, modality 2 degradation on the grid (5).
  5. `ASYM_GRID`: six asymmetric pairs $(1/6,1/3),(1/3,1/6),(1/6,1/2),(1/2,1/6),(1/3,1/2),(1/2,1/3)$ (6).
  6. `CLASS_DEP`: three class/label-dependent confusion profiles `CD_A`, `CD_B`, `CD_C` (3).
  7. `CORR`: correlated shift errors at $\epsilon\in\{1/4,1/2\}$ × correlation $c\in\{0,1/4,1/2,3/4,1\}$ with identical marginal confusion matrices across $c$ (10).
- **Blackwell-ordered chains:** each consecutive symmetric step verified by explicit stochastic $T$ with $T K(\epsilon_{\mathrm{prev}})=K(\epsilon_{\mathrm{next}})$ (`max_err = 1.11e-16`); $H(Y|R_1,R_2)$ never decreased along any chain.
- **Numerical method:** convex additive-logit NLL optimization; identity fixture values from A3-6 table; all `702`/`702` rows accepted (`0` nonconverged; max identity fixture discrepancy `6.76e-9`).

## 2. Monotonicity under Blackwell-ordered degradation

| Chain | Sequences | Numeric violations (>1e-6) | Material violations (>1e-4) | Max increase in $A_{\mathrm{repr}}$ | Max $B$ decrease |
|---|---:|---:|---:|---:|---:|
| `SYM_CHAIN` | 18 | 10 | **10** | +0.07012 | 0 |
| `LOCAL1_CHAIN` | 18 | 7 | **7** | +0.10642 | 0 |
| `LOCAL2_CHAIN` | 18 | 7 | **7** | +0.10642 | 0 |
| `MIXED_CHAIN` | 18 | 4 | **4** | +0.04123 | 0 |
| **Total** | 72 | **28** | **28** | — | 0 |

- All `28` material violations occur at level `0→1` (first degradation step), exclusively on the five LP-feasible orbits `26,45,63,67,70` where clean $A_{\mathrm{repr}}=0$.
- Examples: `LOCAL2_CHAIN` orbit 70 → $A:0\to0.10642$, $B:0\to0.41630$; `SYM_CHAIN` orbit 26 full sequence $A=[0,0.04123,0.01126,0.00080,0]$, $B=[0,0.6246,0.8937,1.0224,1.0609]$.
- **Interpretation:** degradation can *create* positive additive excess risk even as joint uncertainty increases; $A_{\mathrm{repr}}$ is non-monotone under local/global Blackwell degradation.

## 3. Matched controls and conventional diagnostics

### 3.1 Exact marginal-confusion controls (`CORR`)

- `36` ordered-task × $\epsilon$ groups; across $c\in\{0,\dots,1\}$ the marginal probe accuracy and marginal MI are **identical** (`max marginal probe difference = 2.78e-16`).
- Yet `36/36` groups have $A_{\mathrm{repr}}$ range $>10^{-3}$; maximum range **`0.327011 nats`** (e.g., orbit 59, $\epsilon=0.5$: $A(c=0)=0.000927 \to A(c=1)=0.327938$; orbit 45 similar `0.3274`; orbit 74 $\epsilon=0.25$ max `0.3681`).
- Joint Bayes accuracy and joint MI also vary; thus marginal confusion/marginal probe diagnostics cannot identify $A_{\mathrm{repr}}$.

### 3.2 Stronger matched diagnostic pairs (frozen primary)

Across `576` unique channel signatures per task/evaluation (deduplicated by exact conditional channel tensor from `702` rows), matching on the six-diagnostic vector `(probe_acc1, probe_acc2, MI_R1_Y, MI_R2_Y, joint_bayes_acc, MI_R1R2_Y)`:

| Matching tolerance | Pairs within tolerance | Pairs with $|\Delta A_{\mathrm{repr}}|\ge0.01$ | Same-task separation pairs | Max $|\Delta A_{\mathrm{repr}}|$ |
|---:|---:|---:|---:|---:|
| `0.005` (primary) | 451 | **122** | 0 | **0.308065** |
| `0.001` (sensitivity) | 419 | **114** | 0 | 0.308065 |

Representative matched pair: order-63/74 or 26/41 etc. — e.g., identical six observed diagnostics at `tol 0.005` but $A_{\mathrm{repr}}=0$ vs `0.3081` (example: orbits 26 vs 41, identical `LOCAL2` channel level 0; both deterministic full3, same probe acc/MI/joint Bayes acc/MI, different $A_{\mathrm{repr}}$).

**Post-hoc exploratory stronger matching** (not used in the frozen decision): adding `latent_A_add` and `latent_S_BROJA` to the matching vector leaves `4` pairs at `tol=0.005` with $|\Delta A_{\mathrm{repr}}|\ge0.01$ (max `0.0519`, e.g., orbit 63 orientation 0 vs orbit 70 orientation 1 under same `LOCAL2` channel); at `tol=0.02`, `20` pairs (max `0.0551`). Receipt: `receipts/A3_7_SYNTHETIC_SENSITIVITY_RECEIPT.json`.

### 3.3 Spearman rank correlations with $A_{\mathrm{repr}}$ (all 702 rows)

| Diagnostic | $\rho_s$ |
|---|---:|
| `joint_bayes_acc` | +0.432 |
| `MI_R1R2_Y` | +0.368 |
| `latent_A_add` | +0.264 |
| `MI_R2_Y` | +0.264 |
| `probe_acc2` | +0.168 |
| `probe_acc1` | +0.069 |
| `latent_A_add`/latent unimodal I's | −0.03 to +0.26 |
| `latent_S_BROJA` | −0.205 |
| `MI_R1_Y` | +0.127 |
| `latent_acc1/2` | −0.058/−0.046 |

No single conventional diagnostic or joint combination identifies $A_{\mathrm{repr}}$; orientation effects in asymmetric families are modest on average (`n=81` paired channel settings, mean $|\Delta A|=0.0015$, max `0.0107`, 3/81 >0.01), confirming orientation matters for class/asymmetric channels but is not the dominant driver.

## 4. Synthetic verdict

- `A3_7_GATE3_SYNTHETIC_VERIFIED`; frozen decision inputs: `core_established_equivalence=true`, `distinct_novel_theory=false`, `marginal_identifiable=false`, `monotonicity_violation_exists=true`, `matched_conventional_pairs_exist=true`, `gate3_verification_pass=true`.
- Frozen classification rule → **`INSUFFICIENT_IDENTIFIABILITY`**.
- Gate 4 independently recomputed all 702 rows (`max A err = 3.70e-11`, metric errors `0.0`), all summaries, correlations, matched counts, classification and tamper rejection (`A3_7_GATE4_VERIFIED`, 12/12).
