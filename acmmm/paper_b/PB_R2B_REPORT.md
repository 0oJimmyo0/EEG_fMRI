# PB-R2B Report — Unpaired Information and Cross-Modal Association Feasibility

> **Status:** `COMPLETE_VERIFIED` (`17/17` independent checks passed without production scoring imports; `CMJ_PBR2B_FINAL_VERIFICATION_RECEIPT.json`). **STOP after PB-R2B.**
> **Target:** ACM MM 2027 Paper B. **Base HEAD:** `17884f75ba78deb2bd82f0ffd6fe6ed78028213c`. **Frozen scoring protocol:** v2 (`555bb22fe1121da725d96657f51bef3f5949b8216cb02b3e0198784cfbb19732`, commit `c4dadb9`, remote verified before scoring).

## 1. Prior-Art Correspondence and Scope

This stage evaluates an established semi-supervised ERM baseline adapted to soft multiclass teacher targets (`K = 19`), following:

- **Yuval & Rosset (2020), *Semi-Supervised Empirical Risk Minimization: Using unlabeled data to improve prediction*, [arXiv:2009.00606](https://arxiv.org/abs/2009.00606), Eq. 2** — replaces the supervised normalizer $\mathbb{E}_X[A(\theta^\top X)]$ with an unlabeled covariate normalizer $\mathbb{E}_U[A(\theta^\top U)]$ while retaining the supervised cross-moment term.
- **Yuval & Rosset (2023), *Mixed Semi-Supervised Generalized-Linear-Regression with Applications to Deep-Learning and Interpolators*, [arXiv:2302.09526](https://arxiv.org/abs/2302.09526)** — considers convex mixtures of supervised and semi-supervised GLM normalizers (`MIX` arm) and moment-based risk behavior.

**Exact correspondence and differences:**
1. *Same principle:* Replacing the paired log-partition normalizer $\frac{1}{n}\sum_i \operatorname{LSE}(X_i W^\top + b)$ with the independent IMU-only normalizer $\frac{1}{n_u}\sum_j \operatorname{LSE}(U_j W^\top + b)$ and updating the mean-coupled linear term from $\mu_q \mu_x^\top$ to $\mu_q \mu_u^\top$ while keeping the centered cross-moment $S = \frac{1}{n}(Q - \mu_q)^\top (X - \mu_x)$ fixed.
2. *Adaptation:* Multiclass ($K=19$) softmax cross-entropy with **soft** uncorrected teacher targets $Q \in \Delta^{18}$, fixed ridge penalty $\frac{\lambda}{2}\|W\|_F^2$ ($\lambda = 1/600$) added exactly once per arm, and softmax-invariant intercept gauge $b_{18}=0$.
3. *No novelty claims or autonomous redesign:* Treated strictly as an established baseline diagnostic. No background intervention, no target-label selection, no sealed data, no `sbj_0`.

**Scope:** WEAR development (`sbj_1..sbj_17`), original uncorrected `native` and `pca16_standardized` teachers, `pca16` IMU student, 17 rotations, uniform `3m`/`10m`/`30m`/`all_pair` budgets, fixed $\lambda = 1/600$, inherited seeds `[42, 1027, 3407, 67, 666]` (`SHUFFLE_RNG_BASE = 2028`). Primary cell: `native` teacher / `pca16` student / `10m_uniform`.

---

## 2. Task 1 — Synthetic Estimator Validation

Receipt: [`CMJ_PBR2B_TASK1_SYNTHETIC.json`](pbr2b/CMJ_PBR2B_TASK1_SYNTHETIC.json) (`all_core_passed = true`).

- **Analytic gradients vs central FD ($\varepsilon = 10^{-6}$):** Passed across all 6 arms (`P`, `SS`, `MIX`, `SHRINK`, `RANK`, `SHUFFLE`) within $10^{-7}$.
- **Convexity:** Strictly positive minimum Hessian eigenvalue and non-negative Jensen midpoint slack for all 6 arms.
- **Identity $U = X$:** `SS` and `MIX` match `P` exactly (`obj`, `W`, `b` max abs diff `0.0`).
- **Historical `P` parity:** $M_P = S + \mu_q \mu_x^\top$ matches $Q^\top X / n$ to `2.43e-17`; objective matches ordinary soft-CE to `0.0`; solver matches `pbr1br_solver_v2` to `obj_diff = 4.44e-16`, `W_max = 8.23e-9`, `b_max = 1.23e-8`.
- **Intercept gauge invariance ($b \to b + 3.7\cdot\mathbf{1}$):** `obj_diff = 4.44e-16`, `gradW_diff = 2.78e-17`, `gradb_diff = 1.39e-17`; $b_{18}=0$ at all optima.
- **Shuffled control:** Preserves $\mu_q$ to `3.47e-17`, changes $S$ (`||S_shuf - S||_F = 0.1043`), converges strictly.
- **Edge/pathology stress tests (no silent clipping/projection):**
  - *Incompatible moments ($20\times S$ against independent $U$):* Coercivity from $\frac{\lambda}{2}\|W\|_F^2$ keeps $W$ finite; converged to `grad_inf = 3.51e-13` with extreme norms (`||W||_F = 622.29`, `||b||_inf = 404.04`).
  - *Near-zero teacher class mass:* $10^{-6} \to b_3 = -39.38$; $10^{-10} \to b_3 = -48.61$.
  - *Exact zero teacher class mass:* $b_3 = -24.65$ (stopped once finite-precision gradient dropped below $10^{-8}$ while theoretically diverging to $-\infty$).
  - *Large mean shift ($U + 10$):* Centered shift absorbed by $b$, `grad_inf = 8.88e-16`, `W` invariant (`1.37e-8`).

---

## 3. Task 2 — Real-Data Feasibility (Negative Result for `SS` & `MIX`)

All **1,360 / 1,360** fits across 17 rotations converged (`max_grad_inf = 9.98e-9`; reused R2A `P` objective parity max error `1.40e-14`, grad error `7.22e-12`). `U` strictly contains only the 5 `imu_only` participants per rotation (disjoint from `paired_anchor` and `eval`).

### 3.1 Primary cell (`10m_uniform`, `native` teacher, `pca16` student)

**Arm absolute means (17 participants, 68 eval units):**

| Arm | 19-class MF1 | rMF1 | Pairwise AUROC | Bal. Acc | Acc | BG Recall | NLL | Brier | FG/BG AUPRC | `||W||_F` mean (max) | `||b||_inf` max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **P** | 0.1180 | 0.1781 | 0.8362 | 0.1377 | 0.4091 | 0.8763 | 2.4246 | 0.8215 | 0.7411 | 8.48 (10.24) | 6.62 |
| **SS** | 0.1263 | 0.1745 | 0.8102 | 0.1547 | 0.3713 | 0.7477 | 3.5000 | 0.9182 | 0.7149 | 21.89 (51.60) | 42.09 |
| **MIX** | 0.1190 | 0.1763 | 0.8298 | 0.1400 | 0.4047 | 0.8650 | 2.5162 | 0.8347 | 0.7320 | 9.94 (17.56) | 7.88 |
| **SHRINK** | 0.0444 | 0.1499 | 0.8247 | 0.0633 | 0.4028 | 0.9895 | 2.3144 | 0.8105 | 0.7046 | 3.18 (3.87) | 6.44 |
| **RANK** | 0.0813 | 0.1024 | 0.8097 | 0.1051 | 0.3937 | 0.8851 | 2.5345 | 0.8527 | 0.7179 | 9.78 (14.51) | 32.56 |
| **SHUFFLE** | 0.0358 | 0.0343 | 0.5006 | 0.0561 | 0.3982 | 0.9894 | 2.8284 | 0.8467 | 0.7268 | 3.90 (4.88) | 6.75 |

**Paired shared-draw contrasts vs `P` (10,000 draws × 17 participants):**

| Contrast | 19-class MF1 | rMF1 | Pairwise AUROC | NLL | Brier | BG Recall | FG/BG AUPRC |
|---|---|---|---|---|---|---|---|
| **SS − P** | `+0.0082 [-0.0008, +0.0178]` (8/17 neg) | `-0.0035 [-0.0129, +0.0057]` (10/17 neg) | `-0.0260 [-0.0401, -0.0121]` (14/17 neg) | `+1.0754 [+0.6964, +1.4932]` (0/17 neg) | `+0.0967 [+0.0609, +0.1350]` (0/17 neg) | `-0.1286 [-0.1718, -0.0877]` (17/17 neg) | `-0.0262 [-0.0419, -0.0116]` (12/17 neg) |
| **MIX − P** | `+0.0010 [-0.0048, +0.0068]` (6/17 neg) | `-0.0018 [-0.0067, +0.0031]` (10/17 neg) | `-0.0064 [-0.0133, +0.0008]` (12/17 neg) | `+0.0916 [+0.0270, +0.1601]` (6/17 neg) | `+0.0131 [+0.0037, +0.0233]` (6/17 neg) | `-0.0113 [-0.0321, +0.0090]` (9/17 neg) | `-0.0090 [-0.0204, +0.0012]` (11/17 neg) |
| **SHRINK − P** | `-0.0737 [-0.0860, -0.0623]` (17/17 neg) | `-0.0282 [-0.0372, -0.0186]` (16/17 neg) | `-0.0115 [-0.0151, -0.0078]` (15/17 neg) | `-0.1102 [-0.2217, -0.0294]` (13/17 neg) | `-0.0111 [-0.0253, +0.0015]` (10/17 neg) | `+0.1133 [+0.0846, +0.1457]` (0/17 neg) | `-0.0365 [-0.0438, -0.0293]` (17/17 neg) |
| **RANK − P** | `-0.0367 [-0.0491, -0.0259]` (17/17 neg) | `-0.0756 [-0.0909, -0.0603]` (17/17 neg) | `-0.0265 [-0.0372, -0.0153]` (14/17 neg) | `+0.1099 [+0.0583, +0.1628]` (3/17 neg) | `+0.0311 [+0.0213, +0.0419]` (1/17 neg) | `+0.0089 [-0.0079, +0.0274]` (6/17 neg) | `-0.0231 [-0.0314, -0.0155]` (16/17 neg) |
| **SHUFFLE − P** | `-0.0823 [-0.0969, -0.0693]` (17/17 neg) | `-0.1438 [-0.1641, -0.1230]` (17/17 neg) | `-0.3357 [-0.3574, -0.3094]` (17/17 neg) | `+0.4038 [+0.2663, +0.5292]` (1/17 neg) | `+0.0251 [+0.0077, +0.0444]` | `+0.1131 [+0.0856, +0.1428]` (0/17 neg) | — |

**Key findings & adverse effects:**
1. **`SS` suffers severe norm explosion and calibration degradation** relative to `P`: `||W||_F` increases 2.6× on average (up to `51.60` vs `10.24`), `||b||_inf` reaches `42.09`, NLL worsens on **17/17** participants (`+1.0754`), Brier worsens on **17/17** (`+0.0967`), BG recall drops on **17/17** (`-0.1286`), and pairwise AUROC drops (`-0.0260`, 14/17 neg). This mirrors the Task 1 incompatible-moment mechanism: combining $S$ estimated from 3 anchor participants with $U$ from 5 disjoint `imu_only` participants breaks moment realizability.
2. **`MIX` damps the instability** (`||W||_F` mean `9.94`, max `17.56`), yet still slightly degrades NLL (`+0.0916`) and Brier (`+0.0131`) with near-null discrimination shifts.
3. **`pca16_standardized` teacher (`10m_uniform`):** Both `SS` (`19MF1 -0.0148 [-0.0269, -0.0027]`, `pwAUC -0.0359`) and `MIX` (`19MF1 -0.0062 [-0.0121, -0.0001]`, `pwAUC -0.0107`) degrade relative to `P`. Full budget sweep and contrasts vs both `P` and `MIX` are in [`CMJ_PBR2B_COMPARISON_TABLE.csv`](CMJ_PBR2B_COMPARISON_TABLE.csv) and [`CMJ_PBR2B_ARM_MEANS_TABLE.csv`](CMJ_PBR2B_ARM_MEANS_TABLE.csv).
4. **Control diagnostics:** `SHRINK` collapses macro-F1 (`-0.0737`) while raising BG recall (`0.9895`). `RANK` (rank-3 SVD of $S$) induces large intercepts (`max ||b||_inf = 32.56`) and harms both 19MF1 (`-0.0367`) and rMF1 (`-0.0756`). `SHUFFLE` collapses pairwise AUROC to chance (`0.5006`), verifying that genuine cross-modal association $S$ drives foreground discrimination.

---

## 4. Task 3 — Cross-Modal Association Reliability

Full table: [`CMJ_PBR2B_ASSOCIATION_TABLE.csv`](CMJ_PBR2B_ASSOCIATION_TABLE.csv) and [`PB_R2B_RESULTS.json`](PB_R2B_RESULTS.json).

| Budget | Teacher | `||S||_F` | Energy ER | Entropy ER | H1–H2 Align (Null) | Within Frac | Between Frac | BG Pool Frac | FG Orth Frac | H1–H2 BG | H1–H2 FG Orth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `3m` | `native` | 0.4285 | 2.94 | 8.22 | 0.056 (-0.025) | 0.894 | 0.075 | 0.303 | 0.697 | 0.011 | 0.068 |
| `3m` | `pca16_std` | 0.4167 | 3.08 | 8.61 | 0.107 (-0.032) | 0.894 | 0.067 | 0.041 | 0.959 | 0.087 | 0.109 |
| `10m` | `native` | 0.2794 | 3.44 | 8.86 | 0.173 (0.003) | 0.945 | 0.056 | 0.267 | 0.733 | 0.050 | 0.218 |
| `10m` | `pca16_std` | 0.2857 | 3.36 | 8.74 | 0.262 (-0.019) | 0.958 | 0.038 | 0.061 | 0.939 | 0.207 | 0.272 |
| `30m` | `native` | 0.2414 | 3.16 | 8.42 | 0.312 (0.015) | 0.937 | 0.045 | 0.254 | 0.746 | 0.192 | 0.356 |
| `30m` | `pca16_std` | 0.2478 | 3.16 | 8.21 | 0.385 (0.022) | 0.961 | 0.038 | 0.046 | 0.954 | 0.197 | 0.398 |
| `all_pair` | `native` | 0.2131 | 3.06 | 7.71 | 0.273 (0.151) | 0.941 | 0.048 | 0.226 | 0.774 | -0.053 | 0.396 |
| `all_pair` | `pca16_std` | 0.2320 | 3.02 | 7.34 | 0.401 (0.110) | 0.961 | 0.033 | 0.043 | 0.957 | 0.109 | 0.420 |

1. **Within- vs between-participant:** Pooled $S$ is **89.4%–96.1% within-participant** and only **3.3%–7.5% between-participant** (exact identity max error `2.56e-16`).
2. **Half-split reliability:** Real H1–H2 Frobenius alignment exceeds the 5-seed within-participant block-permutation null at every budget/teacher, rising from `0.056` (`3m`) to `0.312` (`30m`) for `native` and `0.107` to `0.401` for `pca16_standardized`.
3. **BG vs orthogonal FG contrast:** Orthogonality error `6.38e-17`, Pythagorean error `2.22e-16`. Under `native`, the centered BG direction absorbs **22.6%–30.3%** of pooled energy but is far less reliable (`h12_BG = -0.053..0.192`) than the orthogonal FG contrast subspace (`h12_FG = 0.068..0.396`). Under `pca16_standardized`, BG is only **4.1%–6.1%** of energy (`93.9%–95.9%` FG contrast).
4. **Effective rank discrepancy:** Energy effective rank (`2.94–3.44`) is much smaller than entropy effective rank (`7.34–8.86`), indicating a few strong leading modes over a diffuse tail (explaining why hard rank-3 truncation in `RANK` loses substantial FG discrimination).

---

## 5. Task 4 — Independent Teacher Marginal Readiness

Completed as documentation-only audit in [`PB_R2B_TASK4_TEACHER_MARGINAL_READINESS.md`](PB_R2B_TASK4_TEACHER_MARGINAL_READINESS.md). No new teacher fitting or real teacher-marginal substitution was performed.

---

## 6. Independent Verification, Preserved Erratum, and Resource Accounting

- **Independent verification (zero production scoring imports):** [`CMJ_PBR2B_FINAL_VERIFICATION_RECEIPT.json`](CMJ_PBR2B_FINAL_VERIFICATION_RECEIPT.json) — **`VERIFIED`, `17/17` passed, `0` failed**. Key tolerances: `task2_indep_metric_parity_rot0_rot8 = 2.13e-14`, `agg_shared_bootstrap_ci_exact = 0.0`, `task2_intercept_gauge_b18_zero = 0.0`, `task3_within_between_identity = 2.56e-16`, `task3_bg_fg_orthogonality_pythagorean = 6.38e-17 / 2.22e-16`.
- **Preserved failed verifier attempt:** Attempt 1 failed `16/17` (`max_abs_err = 6.48`) because the standalone verifier's `_fit_pre_imu` omitted the deterministic eigenvector sign flip and used `sqrt(N-1)` / `std_floor=1e-8` instead of `ddof=0` / `std_floor=1e-12`. Preserved verbatim in [`CMJ_PBR2B_VERIFY_ATTEMPT1_FAILED_RECEIPT.json`](pbr2b/CMJ_PBR2B_VERIFY_ATTEMPT1_FAILED_RECEIPT.json) and documented in [`CMJ_PBR2B_VERIFIER_ERRATUM_V1.json`](pbr2b/CMJ_PBR2B_VERIFIER_ERRATUM_V1.json). No scoring code, scoring outputs, or frozen v2 protocol hashes were modified.
- **Resources ([`CMJ_PBR2B_RESOURCE_ACCOUNTING.json`](CMJ_PBR2B_RESOURCE_ACCOUNTING.json)):** CPU Slurm `0.502` / `30.0` core-hours (`15563263` real 17/17 `0:0`, `15563264` assoc 17/17 `0:0`, `15563265` agg ok / verify attempt 1 fail; local verify rerun exit `0`), GPU `0`, private `pbr2b` `17.47 MiB` / `4 GiB`, public `pbr2b` `< 1.0 MiB` / `12 MB`, downloads/installs `0`, sealed/`sbj_0` untouched.

**STOP after PB-R2B.**
