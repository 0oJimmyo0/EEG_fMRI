# PB-B5A Report — Candidate 2: Cross-Modal Motion-Prior Transfer Feasibility

**Classification:** `RETROSPECTIVE_DEVELOPMENT_NO_U02_NO_SEALED_CPU_ONLY` (OpenPack v1.0.0 non-RGB; hash-verified PB-B4A manifests; visual source `U0101/0102/0104`, anchors `U0109/U0111`; **zero U02, zero sealed, zero GPU, zero downloads/installs**).  
**Freeze commit:** `48f892cc37af4f6e71f125ab5d671a305cec3050` ([CMJ_PBB5A_PROTOCOL_FROZEN.json](CMJ_PBB5A_PROTOCOL_FROZEN.json)).  
**Candidate 1 status:** Archived as **`FEASIBILITY_SCREEN_FAILED`**.  
**R1 errata recorded:** (1) B4A `c` changed between `2B` and `2C` in **`15/16`** correct configs (`X1/V2 U0109->U0111` kept `c=0.01` in both); (2) projected-feature standardization in B4A `2C` differs from R1 `S0` un-restandardized `Z_x` Ridge.  
**Persistence zero-displacement baseline wMSE:** **`0.291499`**.

---

## 1. Task 1 — Motion Structure Audit (`U0101/0102/0104`, Complete Cases)

- **Coverage:** `9,881 / 9,889` complete valid source rows (`missing_frac = 0.000236`); disrupted covariance (`|dt|>=6s` within-session incorrect futures): `9,881` complete rows.
- **`S_src` (pooled):** `eff_rank = 4.5638`, top-`k` explained variance: `k=1: 55.0%`, `k=2: 71.4%`, `k=3: 79.1%`, `k=4: 85.8%`, `k=6: 94.3%`, `k=8: 97.6%`.
- **`S_src_wc` (within-worker-centered):** `eff_rank = 4.5657`, **`cos_sim(S_src, S_src_wc) = 1.0000`** (virtually identical).
- **Control covariance cosine similarities with `S_src`:** `S_diag = 0.5194`, `S_arm_block = 0.8012`, `S_disrupted = 0.9211`.
- **Source-to-source worker cosine similarity:** `U0101–U0102 = 0.7310`, `U0101–U0104 = 0.8099`, `U0102–U0104 = 0.7302`.
- **Source-to-anchor descriptive similarity (NOT used in priors):**
  - `U0109` (`n_cc=3,684`, `effR=4.37`): `cos_src = 0.9253`, `var_k4 = 82.15%`, principal angles `[5.10°, 8.20°, 13.82°, 47.15°]`.
  - `U0111` (`n_cc=3,629`, `effR=3.75`): `cos_src = 0.9516`, `var_k4 = 85.32%`, principal angles `[4.59°, 9.10°, 17.04°, 43.94°]`.
- **Solver parity checks:** `spec_vs_coupled = 5.759e-16`, `tau0_vs_ridge = 3.964e-16` (`<= 1e-10`).

---

## 2. Tasks 2 & 3 — Honest Limited-Pair Sample-Efficiency Curves (5-Seed Loss-Averaged wMSE)

All hyperparameters `(τ, α)` selected strictly by session-disjoint inner CV **inside each budget**.

| Arm | `64` (std) | `256` (std) | `1024` (std) | `full` (std) | `full` `09→11` `(τ,α)` | `full` `11→09` `(τ,α)` |
|---|---:|---:|---:|---:|---|---|
| `A_direct_ridge` (`τ=0`) | `0.29692` (`.0050`) | `0.29350` (`.0035`) | `0.29697` (`.0040`) | `0.29425` (`.0000`) | `0.22194` `(0.0, 10k)` | `0.36548` `(0.0, 1k)` |
| `B_pca_tuned` | `0.29892` (`.0052`) | `0.29353` (`.0035`) | `0.29621` (`.0032`) | `0.29425` (`.0000`) | `0.22194` `(-, 10k)` | `0.36548` `(-, 1k)` |
| `C_rrr_cc` | `0.29691` (`.0046`) | `0.29350` (`.0035`) | `0.29697` (`.0040`) | `0.29960` (`.0000`) | `0.23271` `(-, 1k)` | `0.36548` `(-, 1k)` |
| **`D_src_full`** | `0.29651` (`.0054`) | `0.29374` (`.0035`) | `0.29517` (`.0030`) | `0.29425` (`.0000`) | `0.22194` `(0.0, 10k)` | `0.36548` `(0.0, 1k)` |
| `D_wc_src_centered` | `0.29651` (`.0054`) | `0.29374` (`.0035`) | `0.29517` (`.0030`) | `0.29425` (`.0000`) | `0.22194` `(0.0, 10k)` | `0.36548` `(0.0, 1k)` |
| `E_src_diag` | `0.29672` (`.0050`) | `0.29343` (`.0035`) | `0.29702` (`.0040`) | **`0.29413`** (`.0000`) | `0.22170` `(0.75, 10k)` | `0.36548` `(0.0, 1k)` |
| `F_anchor_cov` | `0.29664` (`.0045`) | `0.29470` (`.0050`) | **`0.29411`** (`.0029`) | `0.29425` (`.0000`) | `0.22194` `(0.0, 10k)` | `0.36548` `(0.0, 1k)` |
| `G_rand_rot` (5s) | `0.29688` (`.0050`) | `0.29388` (`.0035`) | `0.29459` (`.0026`) | `0.29670` (`.0020`) | `0.22194` `(0.0, 10k)` | `0.36548` `(0.0, 1k)` |
| `H_arm_block` | `0.29758` (`.0052`) | `0.29384` (`.0040`) | `0.29538` (`.0047`) | `0.29425` (`.0000`) | `0.22194` `(0.0, 10k)` | `0.36548` `(0.0, 1k)` |
| `I_src_disrupted` | **`0.29551`** (`.0034`) | `0.29448` (`.0048`) | `0.29518` (`.0030`) | `0.29425` (`.0000`) | `0.22194` `(0.0, 10k)` | `0.36548` `(0.0, 1k)` |

---

## 3. Task 4 — Stratified Paired 30s Block Bootstrap (`B=1000`, `D_src_full` vs Controls, Seed 42)

*(Note: when inner CV picks `τ = 0.0` for both arms on both folds, predictions are identical and `Δ = 0.0`; raw two-sided `2*min(p<=0,p>=0)=2.0` is reported unclipped in JSON as an exact-tie indicator.)*

| Budget | `D_src - A_direct` | `D_src - E_diag` | `D_src - F_anchor` | `D_src - B_pca_tuned` |
|---|---|---|---|---|
| `64` | `0.000000` (identical) | `-0.000179 [-.000235,-.000122]` (`p=.001`) | `-0.000261 [-.000562,+.000045]` (`p=.098`) | `-0.001501 [-.002134,-.000919]` (`p=.001`) |
| `256` | `+0.000265 [+.000042,+.000493]` (`p=.022`) | `+0.000392 [+.000174,+.000614]` (`p=.001`) | `-0.000161 [-.000252,-.000070]` (`p=.001`) | `-0.001363 [-.002125,-.000556]` (`p=.001`) |
| `1024` | `0.000000` (identical) | `-0.000039 [-.000105,+.000026]` (`p=.222`) | `+0.003792 [+.003165,+.004379]` (`p=.001`) | `0.000000` (identical) |
| `full` | `0.000000` (identical) | `+0.000121 [+.000066,+.000179]` (`p=.001`) | `0.000000` (identical) | `0.000000` (identical) |

---

## 4. Numerical Findings & Limitations

- **High marginal target structure, zero reliable predictive transfer:** Although `S_src` is strongly low-rank (`effR = 4.56`, top-4 = `85.8%`) and conserved across workers (`cos = 0.925–0.952` with anchors; `cos = 1.000` with `S_src_wc`), **anisotropic `K(τ)` shrinkage toward `S_src` provides NO reliable cross-worker forecasting gain over isotropic Ridge (`τ=0`)** across any budget (`64/256/1024/full`).
- **Inner CV defaults to `τ = 0.0`**, and at `64`, `1024`, and `full`, `D_src_full` never beats the strongest simple control (`I_disrupted = 0.29551` at `64`; `E_diag = 0.29343` at `256`; `F_anchor = 0.29411` and `G_rand_rot = 0.29459` at `1024`; `E_diag = 0.29413` at `full`). **All arms remain above zero persistence (`0.291499`).**
- **Disrupted covariance retains high similarity** (`cos = 0.9211` with `S_src`), indicating that the target covariance largely reflects anatomical/workspace displacement range rather than temporally specific dynamics.
- **Limitations:** Two anchor workers (`U0109`, `U0111`) only — no worker-population claims. Zero U02 or sealed access.

---

## 5. Verification & Resources

- **Slurm pilot:** `15586777` (`COMPLETED 0:0`, `00:04:15`, `TotalCPU 12:25.0` = `0.21` core-h, `MaxRSS 0.85 GiB`).
- **Blind zero-import verifier & 6 mutations (`15586812`, `0:0`, `00:00:18`, `0.29 GiB`):** clean **`6/6 PASSED`** ([CMJ_PBB5A_FINAL_VERIFICATION_RECEIPT.json](CMJ_PBB5A_FINAL_VERIFICATION_RECEIPT.json): `cov=0.0`, `wc=0.0`, `min_eig_k=0.02882`, `rot_eig=1.33e-15`, `spec_vs_coupled=2.50e-16`, `tau0=1.53e-16`, `missing_kkt=6.39e-14`, `syn 22.92 vs 37.88`, `b64=4.16e-17`, `full=3.61e-16`, `boot=0.0`, `metric=0.0`); **`6/6` blind mutations rejected (`exit=1`)** ([CMJ_PBB5A_CORRUPTION_RECEIPT.json](CMJ_PBB5A_CORRUPTION_RECEIPT.json)).
- **Resources ([CMJ_PBB5A_RESOURCE_ACCOUNTING.json](CMJ_PBB5A_RESOURCE_ACCOUNTING.json)):** CPU `0.21 / 40.0` core-h, peak RAM `0.85 / 32.0` GiB, private `35 MiB / 8.0 GiB`, public `440 KiB / 10.0 MiB`, GPU `0`, downloads `0`, installs `0`.

**STOP after PB-B5A. No B5B, neural methods, or additional datasets.**
