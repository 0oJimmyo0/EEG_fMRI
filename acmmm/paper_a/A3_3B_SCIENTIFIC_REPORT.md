# A3-3B Scientific Report — Does Masking Add Value Beyond Regularization?

**Status:** `A3_3B_COMPLETE_VERIFIED_STOP_AFTER_A3_3B`  
**Verdict:** **`GENERIC_REGULARIZATION_SUFFICIENT`** *(with secondary calibration note: raw `B1026 Task_A` gap collapses from `-0.0206` to `-0.0011` after temperature scaling)*  
**Branch / Starting HEAD / Freeze:** `codex/acmmm-audit` / `7ab42ff08adb7186801a46a0fa8b75dd4b520775` / `41de94f18bd5e0a004f06b2f23e7536e75fa5c47`  
**Mandatory Seed Policy:** `SEEDS = [42, 1027, 3407, 67, 666]` (`n = 5` paired runs, mapped 1-to-1 to distinct cached A2-S4 CoMM pools `[seed42, seed1042, seed2042, seed3042, seed4042]`; zero dataset reuse across runs; historical seeds preserved untouched).  
**Official References:** `kkontras/SynIB` `3f3d3b86b7487a51175fe362e3b911ddd4c06e16` (`arXiv:2606.09853`, MIT); `Duplums/CoMM` `f1fc87f889892ac6d61ee31659e0f1c46c249d58`.  
**Frozen Protocol:** [A3_3B_FROZEN_PROTOCOL.json](A3_3B_FROZEN_PROTOCOL.json)  
**Receipts:** [Gate 1 Fidelity](receipts/A3_3B_GATE1_FIDELITY_RECEIPT.json) (`4/4`, `0.0` err) · [Gate 2 Results](receipts/A3_3B_GATE2_RESULTS_RECEIPT.json) · [Gate 3 Independent Verifier](receipts/A3_3B_GATE3_VERIFY_RECEIPT.json) (`5/5`, `360/360` `.npz`, `max_raw_metric_err = 2.22e-16`, `max_cal_saved_err = 2.12e-16`, `max_temp_err = 1.26e-11`, `max_ci_err = 3.28e-13`, `max_tost_err = 2.85e-12`, tamper rejected).  
**Compute & Storage:** `2` A6000 Slurm shards (`15532587`: `00:49:10`, `15532588`: `00:32:15`, both `ExitCode 0:0`; total **`1.357 / 12.0` A6000 GPU-h**, max `2` concurrent); private stage storage **`77 MiB / 6.0 GiB`**; `0` downloads, `0` installs, `0` backbone training.

---

## 1. Gate 0 — Historical A3-3A Reconstruction (`CTRL_CONF_PEN − SYNIB_RAND_GAUSS`)

Reconstructing the unnormalized paired contrast $M_t = \mathrm{NLL}(\text{CTRL\_CONF\_PEN})_t - \mathrm{NLL}(\text{SYNIB\_RAND\_GAUSS})_t$ (positive favors masked) from saved A3-3A outputs:
- **`B1026`:** `M_A = +0.01181 [-0.01846, +0.04208]`, `M_B = +0.00883 [-0.00031, +0.01796]`, `D_mask = -0.00298 [-0.03718, +0.03123]`
- **`B4095`:** `M_A = -0.01068 [-0.01878, -0.00258]`, `M_B = -0.00938 [-0.01673, -0.00204]`, `D_mask = +0.00130 [-0.00917, +0.01176]` (`ECE`: `-0.0122 / -0.0113` favoring intact)
- **`B8190`:** `M_A = -0.01252 [-0.01935, -0.00568]`, `M_B = -0.01750 [-0.02799, -0.00700]`, `D_mask = -0.00498 [-0.01587, +0.00591]` (`ECE`: `-0.0123 / -0.0124` favoring intact)

In A3-3A, `SYNIB_RAND_GAUSS` applied `pen_w * (kl1 + kl2)` (2× the effective weight of `CTRL_CONF_PEN`'s `pen_w * kl`). A3-3B normalizes the masked penalty to `0.5 * pen_w * (kl1 + kl2)`, adds variance-head-free logit-L2 and label-smoothing controls, isolates RNG streams for minibatch order vs masking, and separates `val_sel` (`70/cell = 630`) from `val_cal` (`30/cell = 270`, temperature scaling only).

---

## 2. Gate 1 — Mechanism Control Fidelity (`4/4` Exact)

- `zero_penalty_vanilla_parity`: `true` (`max_diff = 0.0` across all 5 regularized methods vs `VANILLA`).
- `gaussian_kl_decomposition_exact`: `true` (`KL(N(μ, diag(exp(lv))) ‖ N(0, I)) = 0.5‖μ‖² + 0.5 Σ(exp(lv) − 1 − lv)`, `err = 0.0`).
- `branch_weight_normalization_exact`: `true` (`p_destroy = 0.0` gives `MASKED_L2 == INTACT_L2` with `err = 0.0`).
- `independent_rng_streams`: `true` (masking leaves minibatch `torch.Generator` state untouched).

---

## 3. Gate 2 — Mechanism Comparison Table (`5` Paired Runs, `360` Fits)

Mean `raw_nll / cal_nll / raw_acc / raw_ece / logit_norm / T` across `SEEDS = [42, 1027, 3407, 67, 666]` (averaging `M0_contig` and `M1_strided` within seed):

| Budget | Task | `VANILLA` | `MASKED_GKL` | `INTACT_GKL` | `INTACT_L2` | `MASKED_L2` | `LABEL_SMOOTH` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`B1026`** | `Task_A` | `.6149/.5108` (`79.8%`, `.081`, `‖l‖=6.53`, `T=1.82`) | `.3583/.3409` (`88.3%`, `.058`, `2.62`, `0.90`) | **`.3378/.3398`** (`88.2%`, `.029`, `3.01`, `1.03`) | `.3415/.3362` (`88.3%`, `.040`, `2.88`, `0.99`) | `.3473/.3414` (`88.2%`, `.045`, `2.88`, `0.99`) | `.3495/.3481` (`87.9%`, `.041`, `2.91`, `0.98`) |
| **`B1026`** | `Task_B` | `.5218/.4285` (`84.1%`, `.081`, `‖l‖=6.52`, `T=1.70`) | `.3095/.3108` (`89.3%`, `.030`, `3.13`, `0.99`) | **`.3056/.3071`** (`89.0%`, `.029`, `3.05`, `0.97`) | `.3079/.3095` (`89.0%`, `.028`, `3.07`, `0.98`) | `.3073/.3082` (`89.6%`, `.028`, `3.13`, `1.00`) | `.3198/.3213` (`88.8%`, `.030`, `3.19`, `0.97`) |
| `B4095` | `Task_A` | `.3156/.2317` (`92.9%`, `.046`, `11.31`, `1.64`) | `.1627/.1645` (`95.2%`, `.022`, `3.36`, `0.80`) | **`.1532/.1528`** (`95.4%`, `.024`, `3.29`, `0.81`) | `.1563/.1576` (`95.4%`, `.024`, `3.29`, `0.79`) | `.1624/.1641` (`95.2%`, `.022`, `3.37`, `0.80`) | `.1598/.1640` (`95.2%`, `.018`, `3.97`, `0.93`) |
| `B4095` | `Task_B` | `.2544/.2161` (`93.4%`, `.038`, `7.82`, `1.37`) | `.1703/.1754` (`95.1%`, `.027`, `3.38`, `0.76`) | `.1698/.1779` (`95.0%`, `.026`, `3.29`, `0.76`) | `.1688/.1769` (`95.1%`, `.026`, `3.30`, `0.76`) | `.1743/.1835` (`95.1%`, `.024`, `3.40`, `0.77`) | **`.1580/.1646`** (`95.1%`, `.021`, `4.03`, `0.88`) |
| `B8190` | `Task_A` | `.2818/.2015` (`94.6%`, `.040`, `12.17`, `1.67`) | **`.1434/.1513`** (`95.7%`, `.026`, `3.44`, `0.73`) | `.1467/.1547` (`95.7%`, `.029`, `3.32`, `0.73`) | `.1478/.1615` (`95.6%`, `.029`, `3.32`, `0.71`) | `.1472/.1564` (`95.4%`, `.026`, `3.44`, `0.73`) | `.1470/.1581` (`95.4%`, `.019`, `4.07`, `0.83`) |
| `B8190` | `Task_B` | `.2450/.1956` (`93.9%`, `.044`, `8.37`, `1.46`) | `.1525/.1615` (`95.4%`, `.027`, `3.39`, `0.69`) | **`.1520/.1594`** (`95.2%`, `.031`, `3.32`, `0.73`) | `.1525/.1598` (`95.2%`, `.031`, `3.32`, `0.73`) | `.1545/.1621` (`95.2%`, `.028`, `3.37`, `0.70`) | `.1527/.1606` (`95.0%`, `.022`, `4.07`, `0.85`) |

---

## 4. Gate 3 — Paired Inference & TOST Equivalence at `±0.01` nats (`n = 5, df = 4`)

$$M_t = \mathrm{NLL}(\text{INTACT})_t - \mathrm{NLL}(\text{MASKED})_t, \qquad D_{\text{mask}} = M_B - M_A \quad (\text{positive favors MASKED}).$$

| Budget | Contrast | `M_A` `[CI]` (`TOST p`) | `M_B` `[CI]` (`TOST p`) | `D_mask` `[CI]` (`TOST p`) |
|---|---|---|---|---|
| **`B1026`** *(primary, Bonf `M=3`)* | `GKL raw_nll` | `-0.0206 [-0.0707, +0.0296]` (`0.775`) | **`-0.0039 [-0.0127, +0.0050]`** (**`0.0257`** ✓) | `+0.0167 [-0.0402, +0.0737]` (`0.668`) |
| **`B1026`** *(temp-cal)* | `GKL cal_nll` | `-0.0011 [-0.0221, +0.0198]` (`0.153`) | **`-0.0037 [-0.0095, +0.0021]`** (**`0.0196`** ✓) | `-0.0026 [-0.0240, +0.0189]` (`0.196`) |
| `B1026` | `L2 raw_nll` | `-0.0058 [-0.0357, +0.0241]` (`0.359`) | `+0.0006 [-0.0120, +0.0133]` (`0.054`) | `+0.0065 [-0.0321, +0.0450]` (`0.406`) |
| `B4095` | `GKL raw_nll` | `-0.0096 [-0.0317, +0.0126]` (`0.481`) | `-0.0005 [-0.0256, +0.0247]` (`0.176`) | `+0.0091 [-0.0339, +0.0522]` (`0.479`) |
| `B4095` | `GKL cal_nll` | `-0.0118 [-0.0433, +0.0198]` (`0.559`) | `+0.0025 [-0.0330, +0.0381]` (`0.295`) | `+0.0143 [-0.0492, +0.0778]` (`0.570`) |
| `B8190` | `GKL raw_nll` | `+0.0034 [-0.0079, +0.0146]` (`0.088`) | **`-0.0005 [-0.0125, +0.0116]`** (**`0.0465`** ✓) | **`-0.0038 [-0.0099, +0.0022]`** (**`0.0233`** ✓) |
| `B8190` | `GKL cal_nll` | `+0.0035 [-0.0103, +0.0172]` (`0.129`) | `-0.0021 [-0.0240, +0.0198]` (`0.188`) | `-0.0056 [-0.0168, +0.0056]` (`0.169`) |
| `B8190` | `L2 raw_nll` | **`+0.0006 [-0.0091, +0.0103]`** (**`0.0272`** ✓) | `-0.0020 [-0.0125, +0.0085]` (`0.051`) | `-0.0026 [-0.0156, +0.0105]` (`0.094`) |

✓ = **Statistically equivalent within `±0.01` nats (TOST `α = 0.05`).**

---

## 5. Verdict & Strongest Reviewer Objections

**Verdict: `GENERIC_REGULARIZATION_SUFFICIENT`.**
1. **No masking-specific gain over intact Gaussian KL:** On the LP-infeasible interaction task (`Task_B`), `INTACT_GKL` and `MASKED_GKL` are **statistically equivalent within `±0.01` nats** at both `B1026` (`raw M_B = -0.0039`, `p = 0.0257`; `cal M_B = -0.0037`, `p = 0.0196`) and `B8190` (`raw M_B = -0.0005`, `p = 0.0465`). At `B8190`, interaction selectivity `D_mask` is also TOST-equivalent within `±0.01` nats (`-0.0038`, `p = 0.0233`).
2. **Simple logit shrinkage explains the entire gain:** Removing the variance head (`INTACT_L2`, `MASKED_L2`) or using ordinary `LABEL_SMOOTH` achieves virtually identical NLL and accuracy to `MASKED_GKL` across all three budgets (`LABEL_SMOOTH` even **wins** `B4095 Task_B` raw NLL at `0.1580` vs `0.1698–0.1743`). Every regularizer compresses `VANILLA`'s exploding logit norm (`6.52–12.17`) down to `2.62–4.07`.
3. **Strongest reviewer objections:**
   - **Sample size (`n = 5, df = 4`):** Several `Task_A` and `D_mask` contrasts at `B1026/B4095` are too wide to declare TOST equivalence at `±0.01` nats (though note the historical 10-seed A3-3A reconstruction already corroborated the same null/intact-favoring direction).
   - **Frozen-feature scope:** Only frozen ResNet-18 CoMM embeddings with the random-mask variant (`p_destroy = 0.20`, batch-perm fill) were tested; learned-mask and end-to-end backbone fine-tuning regimes are outside this controlled mechanism audit.
   - **Resampling vs independent datasets:** While the 5 seeds map 1-to-1 to 5 distinct CoMM dataset-generation pools (`seed42..seed4042`), all derive from the same Trifeatures synthetic rendering family.

**Explicit STOP after A3-3B.** No MSCR, CREMA-D, sealed evaluation, new datasets, downloads, installs, backbone training, manuscript preparation, ICME, or Paper B work executed.
