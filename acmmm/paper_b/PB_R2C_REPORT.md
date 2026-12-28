# PB-R2C Report — Moment Incompatibility Certificates and Feasibility Geometry

> **Status:** `COMPLETE_VERIFIED` (`12/12` independent checks passed without production scoring imports; [`CMJ_PBR2C_FINAL_VERIFICATION_RECEIPT.json`](CMJ_PBR2C_FINAL_VERIFICATION_RECEIPT.json)). **Exploratory diagnostic stage** (PB-R2B outcomes already exposed). **STOP after PB-R2C.**
> **Target:** ACM MM 2027 Paper B. **Base HEAD:** `67c78ae90daed8051c67962e6a93f85ce16400a9`. **Frozen protocol v2:** `0e680af4068061a74901d45bb21da03ed6194a619fbdc281e2c8057623f5f883` (v1 preserved, freeze commit `b37d92e`, remote verified before audit).

## 1. Task 1 — Independent Derivation & Synthetic Verification of Feasibility Certificates

For weighted feature support $\{(u_j, a_j)\}_{j=1}^m$ ($a_j \ge 0$, $\sum_j a_j = 1$) and target moments $(M, m_q)$, primal feasibility asks for $r_j \in \Delta^{K-1}$ with $\sum_j a_j r_j = m_q$ and $\sum_j a_j r_j u_j^\top = M$.

- **Dual separating certificate:** For any $(W, b)$ with $z_j = W u_j + b$,
  $$D(W, b) = \langle W, M \rangle + b^\top m_q - \sum_j a_j \max_k z_{jk}.$$
  If feasible $\{r_j\}$ exist, then $\langle W, M \rangle + b^\top m_q = \sum_j a_j r_j^\top z_j \le \sum_j a_j \max_k z_{jk}$, so $D(W,b) \le 0$. Thus **$D(W,b) > 0$ proves moment incompatibility**; $D(W,b) \le 0$ is inconclusive.
- **Exact regularized-optimum identity:** At any $(W, b)$ with gradients $g_W = \lambda W + \sum_j a_j p_j u_j^\top - M$ and $g_b = \sum_j a_j p_j - m_q$ ($p_j = \operatorname{softmax}(z_j)$),
  $$D(W, b) = \lambda \|W\|_F^2 - \sum_j a_j \bigl(\max_k z_{jk} - p_j^\top z_j\bigr) - \langle W, g_W \rangle - b^\top g_b.$$
- **Universal softmax gap bounds $G(z) = \max_k z_k - \operatorname{softmax}(z)^\top z$:**
  - *Weak bound:* $G(z) \le H(\operatorname{softmax}(z)) \le \log K$. For $K=19$, $\log 19 = 2.944439$; threshold $\sqrt{\log 19 / \lambda} = 42.0317$.
  - *Sharp bound:* By symmetry at the stationary point $z_0 = 0$, $z_k = -(1 + W_0((K-1)/e))$ ($k \ge 1$), $\max_z G(z) = W_0((K-1)/e)$. For $K=19$, $W_0(18/e) = 1.4909549423$; sharp stationary threshold $\sqrt{W_0(18/e) / \lambda} = \mathbf{29.9094126555}$.
- **Synthetic validation ([`CMJ_PBR2C_TASK1_SYNTHETIC.json`](pbr2c/CMJ_PBR2C_TASK1_SYNTHETIC.json)):** `all_passed = true` across `K ∈ {2, 3, 5, 19, 50}`, exact LP cross-checks (feasible constructed, incompatible `15×S`, convex mixture, near-boundary feasible/infeasible, non-uniform Dirichlet weights), label permutation (`D_abs_diff = 0.0`), and intercept gauge invariance (`D_abs_diff = 0.0`). Attempt 1 preserved in [`CMJ_PBR2C_TASK1_ATTEMPT1_PRESERVED.json`](pbr2c/CMJ_PBR2C_TASK1_ATTEMPT1_PRESERVED.json) (non-uniform Dirichlet weights passed to uniform-weight solver; fixed in v2).

---

## 2. Task 2 — Audit of All 1,360 Existing PB-R2B Fits

Full table: [`CMJ_PBR2C_CERTIFICATES_TABLE.csv`](CMJ_PBR2C_CERTIFICATES_TABLE.csv) and [`CMJ_PBR2C_TASK2_AUDIT.json`](CMJ_PBR2C_TASK2_AUDIT.json).

- **Integrity:** `1,360 / 1,360` fits audited; **`0` witness failures**, **`0` contradictions**, max gradient-identity error **`4.62e-14`**. Explicit primal witnesses verified for `P` ($r_j = q_j$), `SHUFFLE` ($r_j = q_{\pi(j)}$), and `SHRINK` ($r_j = 0.5 q_j + 0.5 m_q$).

### 2.1 Incompatible Certificate Counts by Arm

| Arm | `n_fits` | Direct `D > 0` | Sharp LambertW | Weak `log(K)` | `D` range | `||W||_F` max | Max NLL floor diff |
|---|---:|---:|---:|---:|---|---:|---:|
| **P** | 136 | 0 | 0 | 0 | `[-0.9948, -0.3289]` | 12.32 | 0.0008 |
| **SHRINK** | 136 | 0 | 0 | 0 | `[-1.3048, -0.6687]` | 4.18 | 0.0000 |
| **SHUFFLE** | 680 | 0 | 0 | 0 | `[-1.4249, -0.5222]` | 8.55 | 0.0001 |
| **SS** | 136 | **53** | **40** | **25** | `[-0.9095, +29.6361]` | **133.68** | **15.4951** |
| **MIX** | 136 | **16** | **1** | **1** | `[-0.9789, +2.6769]` | **42.51** | **2.3212** |
| **RANK** | 136 | **11** | **0** | **0** | `[-1.0438, +0.6981]` | **29.08** | **0.8219** |

- **Budget breakdown of direct incompatibility (`D > 0`):**
  - **`SS`:** `3m` **17/17** (`native`), **17/17** (`pca16_std`); `10m` **6/17** (`native`), **4/17** (`pca16_std`); `30m` **3/17** (`native`), **3/17** (`pca16_std`); `all_pair` **2/17** (`native`), **1/17** (`pca16_std`).
  - **`MIX`:** `3m` **11/17** (`native`), **5/17** (`pca16_std`); `0/17` at `10m`/`30m`/`all_pair`.
  - **`RANK`:** `3m` **8/17** (`native`), **3/17** (`pca16_std`); `0/17` at `10m`/`30m`/`all_pair` (even rank-3 truncation on the *same* paired support $X$ breaks moment realizability at small budgets).
- **Historical `1e-12` probability-floor masking (historical metrics preserved untouched):** At `3m` `SS`, unclipped NLL averages `10.160` (`native`) and `9.264` (`pca16_std`) vs clipped `7.700` and `6.577` (max rotation-level floor diff `15.50`, max participant-level diff `18.85`). At `10m` `native` `SS`, unclipped NLL is `3.665` vs clipped `3.500`.
- **Descriptive associations (non-causal):** Across `SS` (`n=136`), `D` correlates strongly with `||W||_F` (Pearson `+0.942`, Spearman `+0.980`), unclipped NLL (`+0.953`, `+0.766`), Brier (`+0.645`, `+0.707`), and negatively with pairwise AUROC (`-0.610`, `-0.482`).

---

## 3. Task 3 — Adaptive Borrowing Feasibility (No Model Training)

Full table: [`CMJ_PBR2C_BORROWING_BOUNDS_TABLE.csv`](CMJ_PBR2C_BORROWING_BOUNDS_TABLE.csv) and [`CMJ_PBR2C_TASK3_BORROWING.json`](CMJ_PBR2C_TASK3_BORROWING.json).

Because $D_{W,b}(\alpha) = (1-\alpha) D_P(W,b) + \alpha D_{SS}(W,b)$ is affine in $\alpha$ and $D_P \le 0$, any fitted $(W,b)$ with $D_{SS} > 0$ gives an exact zero-training upper bound $\alpha_{\max} \le \frac{-D_P}{D_{SS} - D_P} < 1$.

| Budget | Teacher | `α_ub` mean | `α_ub` median | `[min, max]` | `< 1.0` | `< 0.5` |
|---|---|---:|---:|---|---:|---:|
| `3m_uniform` | `native` | 0.4660 | 0.4423 | `[0.2565, 0.7555]` | **17/17** | **11/17** |
| `3m_uniform` | `pca16_std` | 0.6072 | 0.6193 | `[0.3449, 0.9559]` | **17/17** | **5/17** |
| `10m_uniform` | `native` | 0.9187 | 1.0000 | `[0.4988, 1.0000]` | 6/17 | 1/17 |
| `10m_uniform` | `pca16_std` | 0.9464 | 1.0000 | `[0.5895, 1.0000]` | 4/17 | 0/17 |
| `30m_uniform` | `native` | 0.9524 | 1.0000 | `[0.6303, 1.0000]` | 3/17 | 0/17 |
| `30m_uniform` | `pca16_std` | 0.9735 | 1.0000 | `[0.7306, 1.0000]` | 3/17 | 0/17 |
| `all_pair` | `native` | 0.9895 | 1.0000 | `[0.8392, 1.0000]` | 2/17 | 0/17 |
| `all_pair` | `pca16_std` | 0.9975 | 1.0000 | `[0.9579, 1.0000]` | 1/17 | 0/17 |

- **Synthetic primal/dual LP validation:** Optimal `α_max = 0.9780`, primal residual `2.22e-16`, strong duality exact (`dual_obj = -0.9780`), dual bound valid.
- **Exact sparse LP pilot (`rot0`, `native`, `10m_uniform`):**
  - `α=0` witness verified directly (`max_resid = 3.89e-16`).
  - Scaling probe `N_u=300` (`17,101` vars, `1,222` eqs, `308,104` nnz): solved to exact optimality in `34.96s` (`α_max = 0.2479`, `resid = 1.92e-14`).
  - Scaling probe `N_u=600` (`22,801` vars, `410,704` nnz): hit 60s probe limit.
  - Full `N_u=15,851` (`312,570` vars, `16,773` eqs, `5,626,546` nnz): hit 600s HiGHS limit (`Status 13`). **No approximate feasibility substituted as exact.** Exact affine dual upper bound for `rot0 native 10m_uniform`: **`0.6229`**.

---

## 4. Independent Verification, Errata, and Resource Accounting

- **Independent verification (zero production scoring imports):** [`CMJ_PBR2C_FINAL_VERIFICATION_RECEIPT.json`](CMJ_PBR2C_FINAL_VERIFICATION_RECEIPT.json) — **`VERIFIED`, `12/12` passed, `0` failed** (`D_indep` on `rot0 native 10m SS = +1.7449515935397226`, `abs_diff = 4.44e-15`; Lambert W threshold exact).
- **Preserved verifier attempt 1 erratum:** Slurm job `15563436` failed with `KeyError: 'selections'` in the standalone verifier's manifest reader (correct key: `conditions[...][selected_blocks]`). Documented in [`CMJ_PBR2C_VERIFIER_ERRATUM_V1.json`](pbr2c/CMJ_PBR2C_VERIFIER_ERRATUM_V1.json); frozen v2 protocol and all Task 1–3 outputs untouched.
- **Resources ([`CMJ_PBR2C_RESOURCE_ACCOUNTING.json`](CMJ_PBR2C_RESOURCE_ACCOUNTING.json)):** CPU Slurm `0.293` / `20.0` core-hours, peak RSS `3.32 GiB` / `32 GiB`, GPU `0`, private `pbr2c` `2.25 MiB` / `3 GiB`, public `pbr2c` `<0.2 MiB` / `8 MB`, downloads/installs `0`, sealed/`sbj_0` untouched.

**STOP after PB-R2C.**
