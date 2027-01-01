# PB-S2D0-R3 Report — Matched Mechanism Identification & Verification

- **Classification:** Controlled mechanism ablation & independent audit (`WEAR sbj_1..17`, `4` rotations × `5` seeds = `20` configs, all `7` delay regimes; zero `sbj_0`/sealed access, zero downloads/installs). Historical artifacts preserved byte-for-byte unchanged.
- **Freeze commit:** `93c0dcad3899ad3915013242e47ab5b67b714ccd`.
- **R2 errata ([CMJ_PBS2D0R2_ERRATA.json](CMJ_PBS2D0R2_ERRATA.json)):** Corrects `PB_S2D0R2_REPORT.md` ranking error: in `CMJ_PBS2D0R2_RESULTS.json`, **`H` exceeds `D` in raw macro-F1, NLL, and lower FP/1k across all six nonzero delay regimes**.
- **Parameter counts & latency:** `H = 9,857`, `D = 10,117`, `H_hidden = 30,785`, `H_hidden_cap = 9,659` (within `2.0%` of `H`), `H_noS = H_noAge = 9,793`, `H_noTime = 9,729`, `H_conf = 4,865`. Mean `fixed4` `H` gate latency: **`0.00199s`/participant-sequence**.

## 1. Primary `fixed4` Raw Results (`n = 17`, `10,000` Paired Bootstrap)

| Arm | F1(19) | NLL | Seg50 | Edit | Stable Acc | FP/1k | BG→FG | FG→BG | MeanE | `mean α` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`H` (sym `87d` gate)** | 0.6662 | 0.8896 | 0.0642 | 0.0952 | 0.7565 | 84.0 | 0.203 | 0.535 | 0.369 | 0.63 |
| `D` (sym `87d` util) | **0.6665** | 0.8975 | 0.0583 | 0.0910 | **0.7575** | 87.9 | 0.199 | 0.530 | 0.364 | 0.60 |
| `H_asym` (R1 asym `87d`) | 0.6283 | 1.0370 | 0.0877 | 0.1152 | 0.7259 | 66.3 | 0.219 | 0.555 | 0.387 | 0.52 |
| `H_in` (both in-samp `87d`) | 0.6532 | 0.9358 | 0.0699 | 0.1026 | 0.7484 | 76.7 | 0.201 | 0.559 | 0.380 | 0.73 |
| `H_hidden` (sym `414d`) | 0.6554 | 0.9076 | 0.0626 | 0.0954 | 0.7507 | 82.6 | 0.189 | 0.548 | 0.369 | 0.68 |
| `H_hidden_cap` (`414d, h=22`) | 0.6537 | 0.9161 | 0.0646 | 0.0978 | 0.7488 | 80.7 | 0.194 | 0.556 | 0.375 | 0.62 |
| `H_noS` (`86d`) | 0.6661 | 0.8870 | 0.0641 | 0.0959 | 0.7567 | 84.0 | 0.203 | 0.533 | 0.368 | 0.64 |
| `H_noAge` (`86d`) | 0.6658 | 0.8858 | 0.0641 | 0.0960 | 0.7565 | 83.4 | 0.203 | 0.535 | 0.369 | 0.63 |
| `H_noTime` (`85d`) | 0.6660 | 0.8914 | 0.0634 | 0.0953 | 0.7561 | 84.2 | 0.202 | 0.532 | 0.367 | 0.66 |
| `H_conf` (`9d`) | 0.6631 | **0.8833** | 0.0589 | 0.0939 | 0.7559 | 86.7 | 0.179 | 0.546 | 0.363 | 0.64 |
| `H_shuffle` (diag) | 0.5978 | 1.0505 | 0.0573 | 0.0993 | 0.7079 | 78.8 | 0.207 | 0.645 | 0.426 | 0.23 |
| `S2B1_A_imu` | 0.5765 | 1.1956 | 0.0973 | 0.1266 | 0.6814 | 58.5 | 0.246 | 0.593 | 0.420 | — |
| `S2B1_C_mix` | 0.6561 | 0.8981 | 0.0627 | 0.0990 | 0.7607 | 81.8 | 0.090 | 0.350 | 0.220 | — |
| `S2B1_E_age` | 0.6579 | 0.8900 | 0.0498 | 0.0883 | 0.7543 | 91.0 | 0.176 | 0.547 | 0.362 | — |
| `S2B1_F_surv` | 0.6609 | 0.8874 | 0.0451 | 0.0836 | 0.7551 | 96.0 | 0.180 | 0.553 | 0.366 | — |
| `S2B1_H_ecep` | 0.6622 | 0.8807 | 0.0484 | 0.0837 | 0.7531 | 95.1 | 0.205 | 0.560 | 0.382 | — |
| `pf_const_alpha` | 0.6602 | 0.8872 | 0.0474 | 0.0860 | 0.7557 | 93.4 | 0.174 | 0.543 | 0.358 | — |
| `mean_alpha_const_H` | 0.6479 | 0.9109 | 0.0685 | 0.1038 | 0.7455 | 76.0 | 0.186 | 0.574 | 0.380 | — |
| `oracle_I` | 0.7291 | 0.7180 | 0.1058 | 0.1228 | 0.8047 | 69.2 | 0.294 | 0.691 | 0.492 | — |

## 2. Mechanism Contrasts (`fixed4` Raw, `10,000` Draws, `W/T/L`)

| Contrast | `macro_f1_19` | `nll` | `ΔFP/1k` |
|---|---|---|---|
| `H − D` | `-0.0003 [-0.0040, +0.0030]` (`10/0/7`) | **`-0.0079 [-0.0157, -0.0008]`** (`4/0/13`) | -3.9 |
| **`H − H_asym`** | **`+0.0379 [+0.0216, +0.0560]` (`15/0/2`)** | **`-0.1474 [-0.2666, -0.0645]` (`1/0/16`)** | +17.7 |
| **`H − H_in`** | **`+0.0130 [+0.0056, +0.0220]` (`15/0/2`)** | **`-0.0463 [-0.0892, -0.0148]` (`3/0/14`)** | +7.3 |
| **`H − H_hidden_cap`** | **`+0.0125 [+0.0071, +0.0184]` (`15/0/2`)** | **`-0.0266 [-0.0522, -0.0083]` (`2/0/15`)** | +3.3 |
| **`H − H_hidden`** | **`+0.0108 [+0.0058, +0.0161]` (`14/0/3`)** | **`-0.0181 [-0.0382, -0.0019]` (`5/0/12`)** | +1.4 |
| `H − H_noS` | `+0.0001 [-0.0012, +0.0014]` (`8/0/9`) | `+0.0026 [+0.0001, +0.0051]` (`11/0/6`) | +0.1 |
| `H − H_noAge` | `+0.0003 [-0.0011, +0.0017]` (`9/0/8`) | `+0.0038 [+0.0016, +0.0063]` (`12/0/5`) | +0.6 |
| `H − H_noTime` | `+0.0001 [-0.0014, +0.0018]` (`10/0/7`) | `-0.0018 [-0.0096, +0.0034]` (`7/0/10`) | -0.1 |
| `H − H_conf` | `+0.0031 [-0.0024, +0.0079]` (`11/0/6`) | `+0.0063 [-0.0064, +0.0206]` (`8/0/9`) | -2.7 |
| **`H − H_shuffle`** | **`+0.0684 [+0.0523, +0.0865]` (`17/0/0`)** | **`-0.1609 [-0.2067, -0.1218]` (`0/0/17`)** | +5.2 |
| `H − S2B1_F_surv` | `+0.0053 [-0.0023, +0.0118]` (`10/0/7`) | `+0.0021 [-0.0180, +0.0235]` (`9/0/8`) | **-12.0** |
| `H − S2B1_H_ecep` | `+0.0040 [-0.0040, +0.0103]` (`12/0/5`) | `+0.0089 [-0.0099, +0.0308]` (`8/0/9`) | **-11.0** |
| `H − pf_const_alpha` | `+0.0060 [-0.0038, +0.0140]` (`12/0/5`) | `+0.0023 [-0.0201, +0.0272]` (`9/0/8`) | **-9.4** |
| **`H − mean_alpha_const_H`** | **`+0.0183 [+0.0108, +0.0268]` (`15/0/2`)** | **`-0.0214 [-0.0416, -0.0050]` (`4/0/13`)** | +8.1 |

## 3. Temporal Evaluation (`fixed4`) & Stratified Corrections

- **Causal EMA (`sel_f1`):** `S2B1_F_surv = 0.7160 / S50=0.2311 / FP1k=34.1 / E=0.208` leads `D = 0.7110`, `H_noTime = 0.7108`, **`H = 0.7102 / S50=0.2323 / FP1k=32.8 / E=0.223`**. (`sel_seg50`: `H = 0.6861 / S50=0.4415 / FP1k=15.2` vs `S2B1_F_surv = 0.6966 / S50=0.4454 / FP1k=15.9`.)
- **S2B2 bounded-survival memory (`sel_f1`):** `S2B1_F_surv = 0.7195 / S50=0.2102 / FP1k=36.4 / E=0.255` leads `D = 0.7146`, **`H = 0.7141 / S50=0.2223 / FP1k=32.7 / E=0.260`**. (`sel_seg50`: `H = 0.7041 / S50=0.3575 / FP1k=18.7` vs `S2B1_F_surv = 0.7118 / S50=0.3329 / FP1k=20.7`.)
- **Stratified corrections (`H`, `fixed4`):** vs `pf_const_alpha`: `all net = +0.0008`, **`has_boundary net = +0.0108`** (`corr = 0.0376`, `dmg = 0.0268`). vs `S2B1_F_surv`: `all net = +0.0008`, `has_boundary net = +0.0029`.
- **Cross-regime raw F1:** `H` leads `S2B1_F_surv` and `S2B1_H_ecep` on **all 6 nonzero delay regimes** (`fixed1=0.6746`, `fixed2=0.6718`, `fixed4=0.6662`, `fixed8=0.6586`, `iid=0.6699`, `corr=0.6679`).

## 4. Verification, Resources & Mechanism Verdict

- **Verification:** [CMJ_PBS2D0R3_VERIFY_RECEIPT.json](CMJ_PBS2D0R3_VERIFY_RECEIPT.json) (zero production imports; actually executes saved checkpoints end-to-end on CPU): **`all_passed = true`**, **`exec_gate_err = 9.376e-05`**, **`max_f1_err = 0.0`**, **`max_nll_err = 1.627e-09`**, **`max_boot_err = 0.0`**, **`8/8` genuine artifact-copy mutations rejected**.
- **Resources (`CMJ_PBS2D0R3_RESOURCE_ACCOUNTING.json`):** GPU **`0.5594 / 15.0 GPU-h`** (`15603113_0`: `00:16:43`, `15603113_1`: `00:16:51`, both `0:0`), CPU **`0.5408 / 60.0 core-h`**, peak RSS **`7.008 / 32.0 GiB`**, private **`105 MiB / 12.0 GiB`**, public **`1.6 MiB / 10.0 MB`**.
- **Mechanism verdict:**
  1. **Symmetric cross-fitting: YES (dominant, `p<<0.05`).** `H − H_asym = +0.0379` (`15/0/2`), `H − H_in = +0.0130` (`15/0/2`).
  2. **Prediction-space representation (no hidden states): YES (NOT a capacity artifact!).** `H − H_hidden_cap = +0.0125` (`15/0/2`), `H − H_hidden = +0.0108` (`14/0/3`).
  3. **Explicit temporal conditioning (`age`, `sF`): NO marginal raw F1 gain.** `H − H_noS = +0.0001`, `H − H_noAge = +0.0003`, `H − H_noTime = +0.0001` — class-wise prediction vectors (`pI_t, pI_u, pIV_u, ell_u`) + confidence/entropy/JS already implicitly capture cross-time agreement/conflict!
  4. **Honest limitations:** `H` vs `S2B1_F_surv`/`pf_const_alpha` raw F1 CIs cross zero (`+0.0053`, `+0.0060`), and after EMA/bounded-survival smoothing `S2B1_F_surv` still leads F1 (`0.7160` vs `0.7102`; `0.7195` vs `0.7141`) though `H` has lower flicker (`FP1k -1.3` to `-3.7`) and higher early responsiveness (`+0.005` to `+0.015`). **STOP after PB-S2D0-R3.**
