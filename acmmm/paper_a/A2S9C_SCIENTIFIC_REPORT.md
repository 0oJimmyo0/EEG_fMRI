# A2-S9C Scientific Report — S9B Correction and Support-Aware Identification

**Status:** `A2_S9C_COMPLETE_VERIFIED_STOP_AFTER_A2S9C`  
**Feasibility Verdict:** **`ESTABLISHED_THEORY_WITH_MULTIMODAL_APPLICATION`**  
**Branch / Starting HEAD:** `codex/acmmm-audit` / `1beecd012833acc62b924bf82880834fe59dae57`  
**Frozen Protocol:** [A2S9C_FROZEN_PROTOCOL.json](A2S9C_FROZEN_PROTOCOL.json)  
**Versioned S9B Erratum:** [A2S9C_S9B_CORRECTION_ERRATUM.md](A2S9C_S9B_CORRECTION_ERRATUM.md)  
**Standalone Zero-Import Verifier:** [a2s9c_verify.py](a2s9c_verify.py)  
**Receipts:** [Gate 1](receipts/A2S9C_GATE1_S9B_CORRECTION_RECEIPT.json) (`9/9`) · [Gate 2](receipts/A2S9C_GATE2_SUPPORT_THEORY_RECEIPT.json) (`6/6`) · [Gate 4](receipts/A2S9C_GATE4_FALSIFICATION_RECEIPT.json) (`6/6`) — **`21/21` checks passed** (`25.13 s` CPU, `0` GPU, `0` private data, `0` installs).

---

## 1. Gate 0 & Gate 1 — Preflight and S9B Independent Correction

Worktree clean and local/remote HEAD matched `1beecd012833acc62b924bf82880834fe59dae57`. Official pinned references retained from `A2S9B_FROZEN_PROTOCOL.json`: MultiBench `49f9be22...`, EMAP `b14bed3d...`, CoMM `f1fc87f8...`. Historical S9B files preserved byte-identically.

Key verified corrections (full tables in [A2S9C_S9B_CORRECTION_ERRATUM.md](A2S9C_S9B_CORRECTION_ERRATUM.md)):
1. **`S9` EMAP bug fixed:** Since $\mathbb{E}[X]=\mathbb{E}[Z]=1/3$, corrected population EMAP is $Pf(X,Z)=1.5X+0.2Z+0.8[(X+Z)/3-1/9]$, yielding exact population **`L = +0.048459`** (vs S9B's coefficient-deletion value **`+0.057265`**; 50-rep means: pop `+0.050453`, emp `+0.051162`, coef-del `+0.059690` matching S9B exactly).
2. **Paired RMSE uncertainty:** Across `50` paired reps, `T_RES_REG` beats `T_ORD_REG` with 95% paired bootstrap CIs excluding zero **only** in **`S1`** (`-0.00367 [-0.00477, -0.00258]`) and **`S9`** (`-0.00615 [-0.00881, -0.00373]`). Differences in **`S3, S4, S5, S7, S8`** include zero; in **`S6`**, `T_ORD_REG` beats `T_RES_REG` (`+0.00161 [+0.00011, +0.00354]`).
3. **Positive sign vs statistical FP rate:** Under `S1`/`S9`, `T_RES_REG` raw `P(est > 0)` is `0.18`/`0.28` (`±1e-11` float64 noise), while `P(est > 1e-6)` is **`0.00`** in both (vs `T_ORD_REG` `0.66`/`0.46` and `L_EMAP_POP` `1.00` in `S9`).
4. **Restricted vs unrestricted oracle:** `S2` has `T_lin = +0.062610` (200k MC) vs exact **`T_add = 0.0`**, `L_pop = 0.0`; `S9` has both **`T_lin = T_add = 0.0`**.
5. **Optimizer audit:** `9,450/9,450` grid fits finite and converged (`0` non-converged, max `|grad|_inf = 3.56e-8`).

---

## 2. Gate 2 — Support-Aware Identification Theory (Verified by 3 Independent Methods)

Model discrete joint support $\Omega \subseteq \mathcal{X} \times \mathcal{Z}$ as bipartite graph $G=(V,E)$ with $V = \mathcal{X}\sqcup\mathcal{Z}$, edges $E=\Omega$, and vertex-edge incidence matrix $B\in\mathbb{R}^{|E|\times |V|}$. Additive logits satisfy $f = B\theta$ ($f_{ij}=a_i+b_j$).

1. **Cycle characterization:** $f|_\Omega \in \mathcal{A}(G) \iff$ every alternating cycle contrast $\sum_{t=0}^{2k-1}(-1)^t f(e_t) = 0$ on a fundamental cycle basis. Verified across all `7` graph topologies (`f_add_max_cycle_contrast <= 2.22e-16`).
2. **Interaction-space dimension:** $\mathrm{rank}(B) = |V| - c(G)$, so $\dim(\mathcal{I}(G)) = |E| - |V| + c(G) = \beta_1(G)$ (cyclomatic number). Exact match between BFS spanning-forest cycle count and `numpy.linalg.matrix_rank` across all `7` topologies.
3. **Forest corollary:** If $G$ is a forest ($\beta_1(G)=0$), then $\mathcal{A}(G) = \mathbb{R}^{|E|}$ — **every** observed logit vector is additive on-support (e.g., `S9` missing corner, disconnected matchings, `3×3` trees).
4. **Weighted on-support projection:** $P_W f = B(B^\top W B)^\dagger B^\top W f$ with residual $h = f - P_W f$ satisfying $B^\top W h = 0$ (verified `orth_err <= 4.13e-16`).
5. **Zero profiled utility $T(f;\mathcal{A}(G))=0$:** Sufficiently holds when (i) $f|_\Omega \in \mathcal{A}(G)$ (in particular, any forest support), or (ii) $p = q_0^*$ (additive truth). More generally, by the KL identity $T(1)=\mathbb{E}_\Omega[(p-q_0^*)f] - \mathbb{E}_\Omega[\mathrm{KL}(q_0^*\|q_f^*)]$, exact cancellation can also yield $T=0$ for nonzero $h$.
6. **Off-support extensions & sharp bounded-logit bounds:** For missing cells $(i,j)\notin E$, any choice $f_{ij}\in[-M,M]$ leaves $f|_\Omega, R(f), U, V, T_{\text{lin}}, T_{\text{add}}$ **strictly invariant**, while shifting product-marginal EMAP on observed $(x,z)\in E$ linearly:
   $$P_{\text{prod}} f(x,z) = P_{\text{prod}}^{\text{on}} f(x,z) + \sum_{(i,j)\notin E} c_{ij}(x,z) f_{ij}, \quad c_{ij}(x,z)=w_Z(j)\mathbf{1}[i=x]+w_X(i)\mathbf{1}[j=z]-w_X(i)w_Z(j).$$
   Because $L(\mathbf{f}_{\text{off}})=R(P_{\text{prod}} f)-R(f)$ is convex in $\mathbf{f}_{\text{off}}$, $L_{\max}(M)$ is attained at a hypercube vertex $\{-M,+M\}^{|E^c|}$ and $L_{\min}(M)$ is a convex box-constrained program. Sign change is possible iff $L_{\min}(M) < 0 < L_{\max}(M)$.
   - **Exact `S9` sharp bounds** (`T_add = 0.0` invariant):
     - $M=1$: $[+0.046033, +0.105856]$ (always positive)
     - $M=3$: $[+0.009898, +0.189625]$ (always positive)
     - $M=6$: **`[-0.002956, +0.360077]`** (**SIGN FLIP!** `arg_min=-5.1202`, `arg_max=+6.0`)
7. **Four-way conceptual separation:** *Functional interaction* ($h_G \neq 0$, cycle contrast) $\neq$ *statistical dependence* ($P_{XZ}\neq P_X P_Z$) $\neq$ *population necessity* ($p\notin\sigma(\mathcal{A}(G))$) $\neq$ *predictive utility* ($T>0$ vs $U>0$).

---

## 3. Gate 3 — Adversarial Novelty Audit and Continuous-Feature Obstacle

| Area / Prior Work | Primary Source | Exact Equivalence / Overlap | What Remains for Paper A |
|---|---|---|---|
| **Incomplete contingency tables & quasi-independence** | Fienberg (1970); Haberman (1974); Bishop, Fienberg & Holland (1975) | Exact bipartite graph representation of structural zeros & additive log-linear identifiability | Applied to *post-hoc auditing* of neural multimodal logits vs EMAP |
| **Algebraic statistics / Markov bases** | Diaconis & Sturmfels (1998) | Cycle-space moves preserving margins under structural zeros | Diagnostic connection only; not claimed novel |
| **Bipartite fixed-effects connectedness** | Abowd, Kramarz & Margolis (1999) | Identifiability of $a_i + b_j$ within connected components of bipartite graph | Same algebraic rank theorem (`|V|-c(G)`) |
| **Weighted functional ANOVA purification** | Hooker (2007); Lengerich et al. (AISTATS 2020); Hiabu et al. (AISTATS 2023); Bordt & von Luxburg (AISTATS 2023) | Orthogonal on-support additive decomposition $f = P_W f + h$ under dependent features | Combining with post-hoc offset deviance $T$ and EMAP off-support bounds |
| **Off-manifold explanations & EMAP** | Hessel & Lee (EMNLP 2020); Kumar et al. (ICML 2020); Frye et al. (ICLR 2021); Chen et al. (2020) | Critique that marginal/product interventions evaluate off-manifold pairs | Explicit sharp bounded-logit sensitivity bounds $[L_{\min}(M), L_{\max}(M)]$ for multimodal EMAP |

**The continuous-feature obstacle (critical limitation):** When continuous multimedia embeddings $(z_1, z_2)$ have unique observations per sample, the empirical bipartite graph is a **perfect matching** ($|E|=n, |V|=2n, c(G)=n \implies \beta_1(G)=0$). Unconstrained graph additivity holds **vacuously** for every function ($h_G \equiv 0$, verified in Gate 4 Regime 6).
- **Rejected as identification solutions:** arbitrary discretization/binning or unsupported neighborhood smoothing (both create artificial cycles whose contrasts reflect bin/bandwidth choices rather than identified support!).
- **Assumptions that DO yield nontrivial, interpretable, estimable diagnostics on continuous embeddings:** (i) **Explicit parametric/RKHS/smooth additive function class $\mathcal{A}$** (e.g., matched-capacity `NL_ADD` negative control alongside `MIF` — directly auditing `S2`-type misspecification!), (ii) **cross-fitted out-of-sample offset utility $\hat T(f;\mathcal{A})$** with paired group-level inference, and (iii) **reporting `L_EMAP` only with explicit off-support caveats**.

---

## 4. Gate 4 — Controlled Falsification Across All 6 Regimes

| Regime | $\beta_1$ | `L_EMAP_pop` | `T_lin` | `T_add` | `||h_G||` | Verdict |
|---|---:|---:|---:|---:|---:|---|
| 1. Full Cartesian `2×2` | `1` | `+0.071083` | `+0.065915` | `+0.065915` | `0.8000` | Identified; all agree |
| 2. Missing corner / forest (`S9`) | `0` | `+0.048459` | **`0.000000`** | **`0.000000`** | `5.7e-16` | EMAP false positive on forest |
| 3. Sparse `3×3` minus corner | `3` | `+0.027846`\* | `+0.022886` | `+0.016716` | `0.4209` | Cycles identify $T_{\text{add}}$; $L\in[+0.0184,+0.1025]$ ($M=4$) |
| 4. Correlated full `2×2` | `1` | `+0.062329` | `+0.026274` | `+0.026274` | `0.4800` | Dependence inflates $L$ vs $T$ |
| 5. Distinct off-support (`S9`, $M=6$) | `0` | **`[-0.002956, +0.360077]`** | **`0.000000`** | **`0.000000`** | `5.7e-16` | Same model, opposite EMAP signs |
| 6. Continuous unique (`S2`, $n=40$) | **`0`** | **`0.000000`** | **`+0.025621`** | **`0.000000`** | `5.6e-16` | Graph vacuous; linear $T$ false pos |

\*Zero-filled off-support cell $(0,0)$.

---

## 5. Feasibility Verdict, Strongest Reviewer Objections & Recommendation

- **Explicit Verdict:** **`ESTABLISHED_THEORY_WITH_MULTIMODAL_APPLICATION`**
- **Strongest reviewer objections:**
  1. Bipartite cycle-space additivity, connected-component rank (`|V|-c`), and quasi-independence are textbook theorems (1970–1999) — **do not** pitch them as new mathematics.
  2. On continuous multimedia embeddings, unique observations make the empirical bipartite graph acyclic ($\beta_1=0$), so discrete support theory serves primarily as a **negative/boundary result** rather than a drop-in real-data estimator.
  3. Residualized `T_RES_REG` only separates `T_ORD_REG` with paired CI significance in the exact-null scenarios (`S1`, `S9`), and still requires matched-capacity additive controls (`NL_ADD`) to avoid `S2` misspecification.
- **Recommendation:** **Stop pure theory expansion and proceed directly to a scoped, pre-registered real-data auditing / empirical synthesis phase** (using already-verified Enrico/HAR/MOSI/CoMM development artifacts, matched-capacity `NL_ADD` controls, `U = T + E_A - E_f` vs `L_EMAP`, and exact `J/KL` ensemble ambiguity). Position Paper A honestly as a **rigorous diagnostic & empirical discovery study** rather than a new mathematical theorem.

**Explicit STOP after A2-S9C.** No real-data access, sealed evaluation, neural training, manuscript preparation, ICME, or Paper B work executed.
