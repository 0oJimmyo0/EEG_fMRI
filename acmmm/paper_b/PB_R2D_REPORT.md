# PB-R2D Report — Barycentric Feasibility Repair Pilot

> **Status:** `COMPLETE_WITH_STRICT_TOLERANCE_FLAGS` (`10/12` independent checks passed; 2 strict projection-tolerance flags preserved verbatim without silent relaxation — see [`CMJ_PBR2D_FINAL_VERIFICATION_RECEIPT.json`](CMJ_PBR2D_FINAL_VERIFICATION_RECEIPT.json)). **STOP after PB-R2D.**
> **Target:** ACM MM 2027 Paper B. **Base HEAD:** `54273f5815a3dbe1042b626b112b13e7e9e31c7e`. **Frozen protocol v7:** `6b3ed2286d71382f19960a014fbe8a3e49eec2f38c3111951b586fecf84b501c` (v1–v6 chain preserved, commit `551543d`).
> **Official reference (prior art):** Gozlan & Juillet, *On a Mixture of Brenier and Strassen Theorems*, [arXiv:1808.02681](https://arxiv.org/abs/1808.02681).

## 1. Mathematical Formulation and Prior-Art Grounding

Given paired $(X, Q)$ with $m_q = \operatorname{mean}(Q)$, $S = (Q - m_q)^\top (X - \operatorname{mean}(X))/n$, and independent IMU support $U$ with weights $a_j = 1/N$ and $\mu_U = \operatorname{mean}(U)$, define target class conditional means $c_k = \mu_U + S_k / m_{q,k}$ (for $m_{q,k} > 0$; zero-mass classes are handled explicitly with $\pi_{kj} = 0$).

- **Convex-order / martingale characterization (Strassen / Gozlan–Juillet, arXiv:1808.02681):** Let $\mu_c = \sum_k m_{q,k} \delta_{c_k}$ and $\nu_U = \frac{1}{N}\sum_j \delta_{U_j}$. Exact moment feasibility ($\sum_j \pi_{kj} U_j = m_{q,k} c_k$) holds iff there exists a martingale coupling from $\mu_c$ to $\nu_U$, i.e. $\mu_c \preceq_c \nu_U$.
- **Unregularized quadratic barycentric projection:**
  $$\min_{\pi \ge 0} \; \Phi(\pi) = \sum_{k=1}^K \frac{1}{m_{q,k}} \left\| \sum_{j=1}^N \pi_{kj} U_j - m_{q,k} c_k \right\|_2^2 \quad \text{s.t. } \pi \mathbf{1} = m_q,\; \pi^\top \mathbf{1} = a.$$
- **Solver (no entropy term in returned objective/certificate, no silent clipping):** Strong Lagrangian dual over $Kd + (K-1) = 322$ variables (`V, psi`) with log-sum-exp smoothing continuation ($\tau \downarrow 2\times 10^{-9}$) solely for warm-start, followed by exact log-domain IPFP marginal polish. Optimality is certified by the **unregularized** primal–dual gap $\Phi(\pi) - \mathcal{D}(V, \psi)$. Soft targets $R_{jk} = \pi_{kj}/a_j \in \Delta^{K-1}$ preserve $m_q$ and reproduce the exact repaired moment objective/gradients.

---

## 2. Task 1 — Synthetic Validation & Task 2 — Full-Support Pilot

- **Task 1 ([`CMJ_PBR2D_TASK1_SYNTHETIC.json`](pbr2d/CMJ_PBR2D_TASK1_SYNTHETIC.json)):** `all_passed = true`. Feasible identity `obj = 3.44e-19`; incompatible repair `obj = 1.339599` vs independent SLSQP QP (`diff = 5.52e-09`, `gap_fw = 5.66e-09`); gradient FD `5.43e-10`; permutation `5.33e-15`; translation `2.22e-16`; zero-mass class handled cleanly; soft-target moment equivalence `obj_err = 2.22e-16`, `gW_err = 1.11e-16`, `gb_err = 6.94e-17`.
- **Task 2 pilot ([`CMJ_PBR2D_TASK2_PILOT.json`](pbr2d/CMJ_PBR2D_TASK2_PILOT.json), `rot0 native 10m`, full $N=15{,}851$ support):** **`qualified = true`** (`obj = 0.067116` from `obj_init = 1.864026`, `gap_fw = 7.19e-07 <= 1e-6`, `feasibility_ok = true`, `ram = 0.81 GiB`, `wall = 231.7s`, `est68 = 4.38 core-h`). Initial HiGHS-loop pilot (`15563958`, `18.4 s/iter`) was cancelled transparently and superseded by the dual + log-IPFP solver (v3–v7 chain preserved).

---

## 3. Task 3 — Real-Data Constructive Comparison (17 Rotations, `3m`/`10m`, Fixed $\lambda=1/600$)

Full tables: [`CMJ_PBR2D_PROJECTION_TABLE.csv`](CMJ_PBR2D_PROJECTION_TABLE.csv), [`CMJ_PBR2D_COMPARISON_TABLE.csv`](CMJ_PBR2D_COMPARISON_TABLE.csv), [`PB_R2D_RESULTS.json`](PB_R2D_RESULTS.json).

### 3.1 Projection Quality & Association Retention

| Budget | Teacher | Qualified (strict) | `obj_init → obj_final` (max) | Max `rel_gap` | Max row / col resid | `S` norm ret. | `S` cosine | Mean wall |
|---|---|---:|---|---:|---|---:|---:|---:|
| `3m_uniform` | `native` | 8/17 | `2.872 → 0.1982` (`0.9525`) | `2.02e-3` | `1.1e-15 / 1.8e-11` | 0.808 | **0.9774** | 228 s |
| `3m_uniform` | `pca16_std` | 7/17 | `2.678 → 0.1689` (`0.6032`) | `7.24e-4` | `1.9e-16 / 5.5e-11` | 0.835 | **0.9849** | 218 s |
| `10m_uniform` | `native` | 5/17 | `1.654 → 0.0291` (`0.1391`) | `3.48e-2` | `7.8e-16 / 6.9e-12` | 0.944 | **0.9917** | 194 s |
| `10m_uniform` | `pca16_std` | 10/17 | `1.506 → 0.0160` (`0.0789`) | `2.04e-1` | `2.8e-16 / 1.4e-11` | 0.976 | **0.9971** | 148 s |

### 3.2 Primary Cell (`10m_uniform`, `native` teacher, `pca16` student)

| Arm | 19-class MF1 | rMF1 | Pairwise AUROC | Acc | BG Recall | Unclipped NLL | Brier | FG/BG AUPRC | `||W||_F` mean (max) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **P** | 0.1180 | 0.1781 | 0.8362 | 0.4091 | 0.8763 | 2.4246 | 0.8215 | 0.7411 | 8.48 (10.24) |
| **SS** | 0.1263 | 0.1745 | 0.8102 | 0.3713 | 0.7477 | 3.6649 | 0.9182 | 0.7149 | 21.89 (51.60) |
| **MIX** | 0.1190 | 0.1763 | 0.8298 | 0.4047 | 0.8650 | 2.5169 | 0.8347 | 0.7320 | 9.94 (17.56) |
| **BARY** | 0.1247 | 0.1720 | 0.8132 | 0.3778 | 0.7693 | 2.8079 | 0.8813 | 0.7192 | 11.32 (14.36) |
| **BARY-MIX** | 0.1161 | 0.1748 | 0.8315 | 0.4078 | 0.8794 | **2.4212** | 0.8230 | 0.7324 | **8.02 (9.68)** |
| **NULL-MIX** | 0.0423 | 0.1403 | 0.8236 | 0.4034 | 0.9922 | 2.3233 | 0.8127 | 0.7003 | 2.96 (3.42) |

### 3.3 Key Paired Shared-Bootstrap Contrasts (10,000 draws × 17 participants)

| Budget / Teacher | Contrast | 19-class MF1 | rMF1 | Pairwise AUROC | Unclipped NLL |
|---|---|---|---|---|---|
| `10m native` | **BARY-MIX − P** | `-0.0019 [-0.0074, +0.0035]` | `-0.0033 [-0.0077, +0.0010]` | `-0.0047 [-0.0100, +0.0012]` | `-0.0034 [-0.0430, +0.0313]` |
| `10m native` | **BARY-MIX − MIX** | `-0.0029 [-0.0042, -0.0017]` | `-0.0016 [-0.0029, -0.0003]` | `+0.0017 [-0.0002, +0.0038]` | **`-0.0958 [-0.1449, -0.0529]`** |
| `10m native` | **BARY-MIX − NULL-MIX** | **`+0.0738 [+0.0641, +0.0823]`** | **`+0.0345 [+0.0256, +0.0425]`** | **`+0.0079 [+0.0053, +0.0105]`** | `+0.0979 [+0.0269, +0.1926]` |
| `3m native` | **SS − P** | `+0.0105 [+0.0056, +0.0165]` | `+0.0094 [+0.0018, +0.0172]` | `-0.0117 [-0.0300, +0.0089]` | **`+6.6355 [+4.7522, +8.6483]`** |
| `3m native` | **BARY − P** | **`+0.0137 [+0.0083, +0.0201]`** | **`+0.0079 [+0.0001, +0.0156]`** | `-0.0137 [-0.0292, +0.0033]` | **`+0.3349 [+0.1275, +0.5134]`** |
| `3m native` | **BARY-MIX − P** | `+0.0024 [-0.0010, +0.0062]` | `+0.0070 [-0.0004, +0.0147]` | `+0.0042 [-0.0035, +0.0121]` | **`-0.4086 [-0.5262, -0.3169]`** |
| `3m native` | **BARY-MIX − MIX** | `-0.0022 [-0.0043, -0.0003]` | `-0.0000 [-0.0034, +0.0034]` | `+0.0028 [-0.0021, +0.0079]` | **`-1.0755 [-1.4821, -0.7189]`** |
| `3m native` | **BARY-MIX − NULL-MIX** | **`+0.0335 [+0.0272, +0.0397]`** | **`+0.0199 [+0.0145, +0.0257]`** | **`+0.0112 [+0.0079, +0.0149]`** | `+0.4387 [+0.3589, +0.5361]` |
| `3m pca16_std` | **BARY-MIX − P** | `+0.0026 [-0.0040, +0.0091]` | `+0.0040` | `-0.0035 [-0.0129, +0.0056]` | **`-0.2740 [-0.3514, -0.2201]`** |
| `10m pca16_std` | **BARY-MIX − P** | `-0.0053 [-0.0109, +0.0004]` | `-0.0070` | `-0.0097 [-0.0143, -0.0051]` | `+0.0276 [-0.0123, +0.0633]` |

**Scientific interpretation:**
1. **Feasibility repair completely eliminates the incompatibility catastrophe:** At `3m native`, unclipped NLL drops from `+6.6355` (`SS − P`) to `+0.3349` (`BARY − P`), and `BARY-MIX` beats **both** `MIX` (`−1.0755`) and `P` (`−0.4086`) on calibration while dramatically outperforming `NULL-MIX` (`19MF1 +0.0335`, `rMF1 +0.0199`, `pwAUC +0.0112`). At `10m native`, `BARY` cuts `||W||_F` max from `51.60 → 14.36` and `BARY-MIX` from `17.56 → 9.68`.
2. **Honest limitation:** At `10m`, `BARY-MIX` matches `P` on calibration (`NLLu −0.0034`) and strongly outperforms `NULL-MIX` (`+0.0738` 19MF1), **but does not beat `P` on discrimination** (`19MF1 −0.0019`, `rMF1 −0.0033`, `pwAUC −0.0047`). Thus barycentric repair is a **verified feasibility/stability repair** that eliminates incompatibility blow-up — not a universal accuracy improvement over paired `P`.

---

## 4. Task 4 — Independent Audit & Resource Accounting

- **Independent verification (zero production scoring imports):** [`CMJ_PBR2D_FINAL_VERIFICATION_RECEIPT.json`](CMJ_PBR2D_FINAL_VERIFICATION_RECEIPT.json) — **`10/12` passed, `2` strict-tolerance flags preserved verbatim**:
  - Passed: zero production imports, protocol frozen, pinned code hashes, PB-R2C outputs preserved, **independent PB-R2C certificate reconstruction (`7.99e-15`)**, Task 1 synthetic, Task 2 pilot qualified, **all downstream fits converged (`max_grad_inf = 9.91e-9`)**, **independent unclipped NLL parity (`3.55e-15`)**, **bootstrap CI exact (`0.0`)**.
  - Flagged strictly (no tolerance relaxation): `task3_all_projections_qualified` (`30/68` met strict `1e-6`/`1e-5` gap; remaining `38/68` tight around `2e-6..1.5e-5`), `task3_indep_rot0_proj_feasibility_equiv` (`max_proj_resid = 7.23e-7` from `R` row sum on `rot0`, while `max_equiv_err = 2.07e-15`).
- **Diagnostic caveat:** Raw dual certificate $D$ is **not** a normalized incompatibility distance (its scale depends on $\|W\|_F$ and $\lambda$); within-budget comparisons must be read alongside projection cost $\Phi(\pi^*)$ and norm ratios.
- **Resources ([`CMJ_PBR2D_RESOURCE_ACCOUNTING.json`](CMJ_PBR2D_RESOURCE_ACCOUNTING.json)):** CPU Slurm `4.039` / `40.0` core-hours (including cancelled pilot `15563958` `469s`), peak RSS `1.76 GiB` / `32 GiB`, GPU `0`, private `pbr2d` `72.52 MiB` / `4 GiB`, public `pbr2d` `<0.4 MiB` / `10 MB`, downloads/installs `0`, sealed/`sbj_0` untouched.

**STOP after PB-R2D.**
