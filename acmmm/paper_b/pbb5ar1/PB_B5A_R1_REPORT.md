# PB-B5A-R1 Report — Candidate 2 Failure Identification & Predictive Motion-Prior Feasibility

**Classification:** `RETROSPECTIVE_DIAGNOSTIC_NO_U02_NO_SEALED_CPU_ONLY` (OpenPack v1.0.0 non-RGB; hash-verified B4A/B5A manifests; visual source `U0101/0102/0104`, anchors `U0109/U0111`; **zero U02, zero sealed, zero GPU, zero downloads/installs**).  
**Freeze commit:** `f0e48354749cf6e322cae0171fe63ada17cd1b8b` ([CMJ_PBB5AR1_PROTOCOL_FROZEN.json](CMJ_PBB5AR1_PROTOCOL_FROZEN.json)).  
**Primary endpoint (preserved):** `3s` masked 12D displacement (`persistence = 0.291499`).

---

## 1. B5A Reproduction, `F_anchor_cov` Repair, PCA Grids & `1024 seed 666` Audit

- **Exact B5A reproduction (`|Δ| <= 3.64e-7` across all 4 budgets):** `64: -3.6e-7 / +2.4e-7`, `256: -1.8e-7 / -2.6e-7`, `1024: +9.7e-8 / +1.5e-7`, `full: +1.4e-7 / +1.4e-7` (`A_direct` / `D_total`).
- **`F_anchor_cov` repaired (covariance fitted strictly inside each inner training fold):** `64: 0.29658` (B5A `0.29664`), `256: 0.29391` (B5A `0.29470`), `1024: 0.29411` (matches), `full: 0.29425` (matches).
- **Historical vs expanded PCA grids:**
  - `1024`: **`B_pca_hist (k∈{1..12}) = 0.29099`** vs `B_pca_exp (k∈{1..160}) = 0.29621` (**`Δ = +0.005222`**, CI `[+0.004115, +0.006367]`, `p_floor = 0.001`).
  - `full`: **`B_pca_hist = 0.28984`** vs `B_pca_exp = 0.29425` (**`Δ = +0.004406`**, CI `[+0.002580, +0.006281]`, `p_floor = 0.001`).
- **Smoking gun on `1024 seed 666` (`U0109->U0111`):**
  - `A_direct`: `inner=0.308587`, `(τ=0.0, α=1k)` → **`outer=0.246028`**.
  - `D_total`: `inner=0.308366` (`-0.000221`), flips to **`(τ=0.25, α=10k)`** → `outer=0.227851`.
  - **`G_rot_total` (random rotation!):** `inner=0.308518`, flips to **`(τ=0.25, α=10k)`** → **`outer=0.226522` (beats `D_total`)**.
  - **`I_disrupted`:** `inner=0.308340`, flips to **`(τ=0.25, α=10k)`** → `outer=0.228039`.
  - *Conclusion:* The `1024 seed 666` drop is an **`α=1k→10k` shrinkage-level jump**, not a source-covariance direction effect.

---

## 2. Tasks 2 & 3 — Full Comparison & Predictive Motion Priors (5-Seed Loss-Averaged wMSE)

**Nested source-only OOF predictive priors (`3s`, `U0101/0102/0104`, `n_cc=9,881`):**
- `oof_r2_pose = -0.0512` (`α_pose = inf/100/10`), `oof_r2_hist = +0.2820` (`α_hist = 10k` all 3 folds).
- Effective ranks: `S_total=4.564`, `S_pred=2.865`, `S_pose=5.861`, `S_dynamic=3.105`, `S_error=5.721`.
- Cosine similarity to `S_total`: **`S_pred=0.9724`**, `S_dynamic=0.9284`, `S_error=0.9589`, `S_pose=0.8790`.

| Arm | `64` | `256` | `1024` | `full` | `full` common oracle (desc.) |
|---|---:|---:|---:|---:|---|
| `A_direct` (`τ=0`) | `0.29692` | `0.29350` | `0.29697` | `0.29425` | — |
| **`B_pca_hist` (`k≤12`)** | `0.29711` | `0.29399` | **`0.29099`** | **`0.28984`** | — |
| `B_pca_exp` (`k≤160`) | `0.29892` | `0.29353` | `0.29621` | `0.29425` | — |
| `D_total` | `0.29651` | `0.29374` | `0.29517` | `0.29425` | `(0.0, 10k) → 0.28821` |
| `E_diag` | `0.29672` | `0.29343` | `0.29702` | `0.29413` | `(0.99, 10k) → 0.28791` |
| `F_anchor_repaired` | `0.29658` | `0.29391` | `0.29411` | `0.29425` | `(0.0, 10k) → 0.28821` |
| `G_rot_total` (5s) | `0.29688` | `0.29388` | `0.29459` | `0.29670` | — |
| `H_arm` | `0.29758` | `0.29384` | `0.29538` | `0.29425` | `(0.0, 10k) → 0.28821` |
| `I_disrupted` | **`0.29551`** | `0.29448` | `0.29518` | `0.29425` | `(0.0, 10k) → 0.28821` |
| `P_pred` | `0.29646` | `0.29458` | `0.29524` | `0.29425` | `(0.0, 10k) → 0.28821` |
| `P_pred_diag` | `0.29673` | `0.29346` | `0.29700` | `0.29423` | `(0.99, 10k) → 0.28792` |
| `G_rot_pred` (5s) | `0.29691` | `0.29388` | `0.29464` | `0.29746` | — |
| `P_pose` | `0.29751` | `0.29423` | `0.29550` | `0.29425` | `(0.0, 10k) → 0.28821` |
| `P_dynamic` | `0.29967` | `0.29460` | `0.29524` | `0.29425` | `(0.0, 10k) → 0.28821` |
| `P_dynamic_diag` | `0.29650` | **`0.29340`** | `0.29675` | `0.29429` | `(0.99, 10k) → 0.28807` |
| `G_rot_dynamic` (5s) | `0.29681` | `0.29368` | `0.29416` | `0.29636` | — |
| `P_error` | `0.29644` | `0.29368` | `0.29467` | `0.29425` | `(0.0, 10k) → 0.28821` |

- **Fixed-parameter headroom insight:** At `full` budget, **even the common fixed oracle selects `τ = 0.0` (isotropic Ridge, `α = 10,000.0`)** for `D_total`, `P_pred`, `P_pose`, `P_dynamic`, `P_error`, and `F_anchor_repaired` (**`0.28821`** vs train-selected **`0.29425`** — **`-0.00604` gap is purely `α` selection!**). Diagonal priors (`E_diag`, `P_pred_diag`) gain only `-0.00029..-0.00030` in oracle mode (`0.28791/0.28792`).

---

## 3. Task 4 — `1s` vs `3s` Predictability Diagnostic (Matched Eval Sessions & Training Counts)

| Horizon | Worker | `n_train` | `persistence` | `within_direct` | `within_S_total` | `cross_matched_n_direct` | `cross_full_direct` | `cross_full_pca_hist` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`1s`** | `U0109` | `2947.2` | `0.26295` | **`0.26101`** | `0.26101` | `0.26806` | `0.26752` | `0.26352` |
| **`1s`** | `U0111` | `2903.2` | `0.13551` | **`0.12941`** | `0.12945` | `0.13526` | `0.13443` | `0.13509` |
| **`3s`** | `U0109` | `2947.2` | `0.35564` | **`0.34768`** | `0.34792` | `0.36409` | `0.36548` | `0.35551` |
| **`3s`** | `U0111` | `2903.2` | `0.22638` | **`0.20599`** | `0.20599` | `0.22245` | `0.22194` | `0.22318` |

- **Predictive signal IS genuinely present within-worker** at both horizons (`-9.0%` MSE on `U0111 3s`!).
- **Cross-worker domain shift & regularization dominate:** `within→cross` gap is **`+0.0164`** on `U0109 3s` and **`+0.0165`** on `U0111 3s`, while horizon-specific `S_total`/`S_pred`/`S_dynamic` all select `τ=0.0` at full cross-worker budget!

---

## 4. Verification & Resources

- **Slurm pilot:** `15591895` (`COMPLETED 0:0`, `00:09:26`, `TotalCPU 32:52.8` = `0.55` core-h, `MaxRSS 1.21 GiB`).
- **Blind zero-import verifier & 7 mutations (`15592032`, `0:0`, `00:01:29`, `1.97 GiB`):** clean **`6/6 PASSED`** ([CMJ_PBB5AR1_FINAL_VERIFICATION_RECEIPT.json](CMJ_PBB5AR1_FINAL_VERIFICATION_RECEIPT.json): `source_oof=1.85e-15`, `inner_resel_and_1024_s666=3.72e-15`, `h1_raw=0.0`, `spec_vs_coupled=3.61e-16`, `boot=0.0`, `metric=0.0`, `orders_unique=10/10`); **`7/7` blind mutations rejected (`exit=1`)** ([CMJ_PBB5AR1_CORRUPTION_RECEIPT.json](CMJ_PBB5AR1_CORRUPTION_RECEIPT.json)).
- **Resources ([CMJ_PBB5AR1_RESOURCE_ACCOUNTING.json](CMJ_PBB5AR1_RESOURCE_ACCOUNTING.json)):** CPU `0.57 / 40.0` core-h, peak RAM `1.97 / 32.0` GiB, private `236 MiB / 8.0 GiB`, public `656 KiB / 10.0 MiB`, GPU `0`, downloads `0`, installs `0`.

**Limitations:** Two anchor workers (`U0109`, `U0111`) only — no worker-population claims; conditional CIs only; zero U02 or sealed access. **STOP after PB-B5A-R1.**
