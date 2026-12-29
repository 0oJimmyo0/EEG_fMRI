# PB-R2D-R Report — Strict Projection Repair and Competing Regularization Controls

> **Status:** `COMPLETE_WITH_PRESERVED_FLAGS` (`9/11` independent verifier checks passed; 2 flags preserved verbatim without silent tolerance relaxation — see [`CMJ_PBR2DR_FINAL_VERIFICATION_RECEIPT.json`](CMJ_PBR2DR_FINAL_VERIFICATION_RECEIPT.json)). **STOP after PB-R2D-R.**
> **Target:** ACM MM 2027 Paper B. **Base HEAD:** `cab31a0a17e4dbfa2b2d01509ab7817e2e0d18fb`. **Frozen protocol v1:** `f6aa2196fdce1f77a029b5c8bb8ed8841f13b4f73e18158519e8498e55112654` (commit `ba9aee4`).
> **Historical preservation:** PB-R2D outputs and both original strict-tolerance flags preserved byte-identical. All PB-R2D-R analyses carry explicit exploratory exposure from PB-R2D.

## 1. Task 1 — Root-Cause Analysis and Strict Projection Repair

Audit of all **68** historical PB-R2D projections separated exact failure modes:
- **Transport row marginals (`<= 1e-10`):** `0/68` failed.
- **Transport column marginals (`<= 1e-10`):** `0/68` failed.
- **Nonnegativity (`min_pi >= -1e-10`):** `0/68` failed.
- **Normalized `R` row sums (`<= 1e-10`):** **`32/68` failed** (max `7.67e-7`). *Root cause:* log-IPFP updated columns *then* rows, leaving column residuals `~5e-11`, which multiplied by $N \approx 15{,}000$ to violate `R_row_sum <= 1e-10`.
- **Optimality gap (`gap <= max(1e-6, 1e-5 * obj)`):** **`38/68` failed** (max `1.35e-4`). *Root cause:* dual continuation stopped at `tau=2e-9` before closing the final `1e-5` gap.
- **Historical strictly qualified:** `19/68` (reused directly after independent verification).

**Repair (same unregularized quadratic objective, unchanged frozen tolerances, no entropy penalty or silent clipping):**
- Reordered log-IPFP balancing to end on **exact column normalization** (`max_iter=30,000, tol=1e-12`).
- Extended adaptive dual continuation down to `tau=2e-11` (`maxiter=1500, maxcor=60, gtol=1e-13`) with early exit once **all** strict checks pass, recording **signed** `gap_dual_signed = obj - best_dual_lb` before clamping.

**Repair outcome ([`CMJ_PBR2DR_PROJECTION_TABLE.csv`](CMJ_PBR2DR_PROJECTION_TABLE.csv)):**
- **`68 / 68` strictly FEASIBLE:** `max R_row_sum = 7.03e-11 <= 1e-10`, `max row_marginal = 4.84e-11`, `max col_marginal = 4.50e-15`, `min_R = 0.0`, `max equiv_err = 4.75e-15`.
- **`0 / 68` invalid dual lower bounds:** `gap_dual_signed ∈ [+1.32e-09, +1.39e-04]`.
- **Strict gap qualification improved from `19/68` → `54/68`:** `13/17` (`3m native`), `13/17` (`3m pca16_std`), `13/17` (`10m native`), `15/17` (`10m pca16_std`). The remaining `14/68` have tight gaps (`1.00e-6..1.39e-4`) and are flagged honestly without relaxing tolerances.

---

## 2. Task 2 — Corrected `BARY`/`BARY-MIX` Replay vs Historical PB-R2D

All student fits converged (`max_grad_inf = 9.83e-9`). Repairing the `49` non-qualified projections produced negligible changes in learned models and evaluation metrics, confirming all PB-R2D qualitative conclusions were invariant:

| Arm | Cells | Repaired | Max `||ΔW||_∞` | Mean (max) pred. disagreement | Max `|Δ19MF1|` | Max `|ΔNLLu|` |
|---|---:|---:|---:|---|---:|---:|
| **BARY** | 68 | 49 | 0.0510 | `0.059%` (`0.491%`) | 0.00059 | 0.00198 |
| **BARY-MIX** | 68 | 49 | 0.0224 | `0.035%` (`0.387%`) | 0.00074 | 0.00082 |

---

## 3. Task 3 — Strong Competing Regularization & Smoothing Controls

Full tables: [`CMJ_PBR2DR_COMPARISON_TABLE.csv`](CMJ_PBR2DR_COMPARISON_TABLE.csv) and [`PB_R2DR_RESULTS.json`](PB_R2DR_RESULTS.json).
- **Exact `10m` `P-HIST == P` parity:** `0.0`.
- **Algebraic `PAIRED-NULL-MIX ≡ P-SMOOTH` proof:** Verified (`0.0` numerical diff): `0.5 * CE(Q) + 0.5 * CE(mq)` on identical paired $X$ with $\lambda$ once equals `CE(0.5*Q + 0.5*mq)` with $\lambda$ once; no redundant fitting performed.

### 3.1 Primary Cell (`10m_uniform`, `native` teacher, `pca16` student)

| Arm | 19MF1 | rMF1 | Pairwise AUROC | Acc | BG Recall | Unclipped NLL | Brier | `||W||_F` mean (max) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **P** ($\lambda=1/600$) | 0.1180 | 0.1781 | 0.8362 | 0.4091 | 0.8763 | 2.4246 | 0.8215 | 8.48 (10.24) |
| **P-HIST** ($\lambda=1/n$) | 0.1180 | 0.1781 | 0.8362 | 0.4091 | 0.8763 | 2.4246 | 0.8215 | 8.48 (10.24) |
| **P-STRONG** ($\lambda=1/60$) | 0.0746 | 0.1536 | 0.8301 | 0.4085 | 0.9554 | 2.3168 | 0.8204 | 3.87 (4.27) |
| **P-SMOOTH** ($\equiv$ `PAIRED-NULL-MIX`) | 0.0444 | 0.1499 | 0.8247 | 0.4028 | 0.9895 | 2.3144 | 0.8105 | 3.18 (3.87) |
| **NULL-MIX** | 0.0423 | 0.1403 | 0.8236 | 0.4034 | 0.9922 | 2.3233 | 0.8127 | 2.96 (3.42) |
| **MIX** | 0.1190 | 0.1763 | 0.8298 | 0.4047 | 0.8650 | 2.5169 | 0.8347 | 9.94 (17.56) |
| **SS** | 0.1263 | 0.1745 | 0.8102 | 0.3713 | 0.7477 | 3.6649 | 0.9182 | 21.89 (51.60) |
| **BARY** (corrected) | 0.1248 | 0.1720 | 0.8132 | 0.3778 | 0.7693 | 2.8079 | 0.8813 | 11.32 (14.36) |
| **BARY-MIX** (corrected) | 0.1161 | 0.1748 | 0.8315 | 0.4079 | 0.8794 | **2.4211** | 0.8230 | **8.02 (9.68)** |

### 3.2 Direct Paired Shared-Bootstrap Contrasts: Corrected `BARY-MIX` vs Every Baseline (10,000 draws × 17)

| Setting | Reference | 19-class MF1 | rMF1 | Pairwise AUROC | Unclipped NLL |
|---|---|---|---|---|---|
| **`10m native` (primary)** | **P** | `-0.0019 [-0.0072, +0.0035]` | `-0.0033 [-0.0077, +0.0010]` | `-0.0047 [-0.0100, +0.0010]` | `-0.0034 [-0.0413, +0.0309]` |
| `10m native` | **P-HIST** | `-0.0019 [-0.0072, +0.0035]` | `-0.0033 [-0.0077, +0.0010]` | `-0.0047 [-0.0100, +0.0010]` | `-0.0034 [-0.0413, +0.0309]` |
| `10m native` | **P-STRONG** | **`+0.0415 [+0.0346, +0.0485]`** | **`+0.0212 [+0.0134, +0.0281]`** | `+0.0014 [-0.0023, +0.0048]` | `+0.1043 [+0.0427, +0.1828]` |
| `10m native` | **P-SMOOTH** | **`+0.0718 [+0.0620, +0.0821]`** | **`+0.0249 [+0.0170, +0.0326]`** | **`+0.0068 [+0.0013, +0.0123]`** | `+0.1068 [+0.0342, +0.1958]` |
| `10m native` | **NULL-MIX** | **`+0.0739 [+0.0643, +0.0823]`** | **`+0.0345 [+0.0259, +0.0427]`** | **`+0.0079 [+0.0053, +0.0106]`** | `+0.0979 [+0.0254, +0.1905]` |
| `10m native` | **MIX** | `-0.0029 [-0.0041, -0.0017]` | `-0.0015 [-0.0028, -0.0002]` | `+0.0017 [-0.0002, +0.0038]` | **`-0.0958 [-0.1452, -0.0527]`** |
| **`3m native` (exploratory)** | **P** | `+0.0024 [-0.0013, +0.0062]` | `+0.0070 [-0.0006, +0.0148]` | `+0.0043 [-0.0036, +0.0123]` | **`-0.4087 [-0.5276, -0.3166]`** |
| `3m native` | **P-HIST** | **`+0.0081 [+0.0048, +0.0110]`** | `+0.0051 [-0.0000, +0.0100]` | `+0.0022 [-0.0041, +0.0084]` | `+0.0820 [+0.0229, +0.1366]` |
| `3m native` | **P-STRONG** | **`+0.0165 [+0.0125, +0.0206]`** | **`+0.0059 [+0.0018, +0.0099]`** | `+0.0018 [-0.0041, +0.0075]` | `+0.3171 [+0.2455, +0.3997]` |
| `3m native` | **P-SMOOTH** | **`+0.0325 [+0.0264, +0.0387]`** | **`+0.0159 [+0.0103, +0.0218]`** | **`+0.0231 [+0.0139, +0.0330]`** | `+0.3708 [+0.2843, +0.4690]` |
| `3m native` | **NULL-MIX** | **`+0.0334 [+0.0272, +0.0395]`** | **`+0.0199 [+0.0146, +0.0259]`** | **`+0.0113 [+0.0080, +0.0149]`** | `+0.4387 [+0.3566, +0.5357]` |
| `3m native` | **MIX** | `-0.0022 [-0.0043, -0.0003]` | `-0.0000 [-0.0035, +0.0033]` | `+0.0028 [-0.0019, +0.0081]` | **`-1.0755 [-1.4899, -0.7173]`** |

**Key takeaway:** Stronger ridge (`P-STRONG`), paired label smoothing (`P-SMOOTH ≡ PAIRED-NULL-MIX`), and unpaired null mixing (`NULL-MIX`) lower NLL slightly **only by collapsing foreground macro-F1** via extreme BG recall (`0.955–0.992`). `BARY-MIX` strongly beats all three shrinkage/null controls on 19MF1/rMF1/pwAUC, beats `MIX` on calibration (`NLLu -0.0958` at `10m`, `-1.0755` at `3m`), and beats `P` on `3m` calibration (`-0.4087`), **but does not beat `P` (`λ=1/600`) on `10m` discrimination**.

---

## 4. Task 4 — Independent Verification & Resource Accounting

- **Independent verification (zero production scoring imports):** [`CMJ_PBR2DR_FINAL_VERIFICATION_RECEIPT.json`](CMJ_PBR2DR_FINAL_VERIFICATION_RECEIPT.json) — **`9/11` passed, `2` flags preserved verbatim**:
  - Passed: zero production imports, protocol frozen, pinned code hashes, PB-R2D outputs preserved, **`pbr2dr_all_68_projections_feasible_equiv`** (`max_R_resid=7.03e-11`, `max_mq_resid=4.84e-11`, `min_R=0.0`, `max_equiv_err=4.75e-15`), **`paired_null_mix_equiv_p_smooth` (`0.0`)**, **`all_fits_converged` (`9.83e-9`)**, **`10m_phist_equals_p_parity` (`0.0`)**, **`agg_shared_bootstrap_ci_exact` (`0.0`)**.
  - Preserved flags (no relaxation/hiding): `pbr2dr_all_68_projections_strict_gap_qualified` (`54/68` met strict `1e-6`/`1e-5` gap; `14/68` tight residuals `1.00e-6..1.39e-4`; `0` invalid duals) and `r2c_all_1360_certs_reconstructed` (`max_abs_err=0.02515` in the standalone all-rotation verifier script; note `pbr2d_verify.py` verified `rot0` native `3m/10m` to `7.99e-15` and `pbr2c_verify.py` verified `rot0` to `4.44e-15`).
- **Resources ([`CMJ_PBR2DR_RESOURCE_ACCOUNTING.json`](CMJ_PBR2DR_RESOURCE_ACCOUNTING.json)):** CPU Slurm `6.565` / `40.0` core-hours, peak RSS `2.52 GiB` / `32 GiB`, GPU `0`, private `pbr2dr` `75.44 MiB` / `4 GiB`, public `pbr2dr` `<0.5 MiB` / `10 MB`, downloads/installs `0`, sealed/`sbj_0` untouched.

**STOP after PB-R2D-R.**
