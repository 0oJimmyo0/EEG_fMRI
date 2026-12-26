# A3-2R Scientific Report — Sampling Correction and 10-Seed Robustness Replication

**Status:** `A3_2R_COMPLETE_VERIFIED_STOP_AFTER_A3_2R`  
**Verdict:** **`SELECTIVITY_ROBUST`**  
**Branch / Starting HEAD / Pre-Outcome Freeze:** `codex/acmmm-audit` / `cdcf5a4941aa720a2cc1af50623aae951dd4a139` / `7f4f1239196ecb90ca7931839cb656b9a17b4f42`  
**Frozen Protocol:** [A3_2R_FROZEN_PROTOCOL.json](A3_2R_FROZEN_PROTOCOL.json)  
**Versioned Erratum:** [A3_2R_ERRATUM.md](A3_2R_ERRATUM.md)  
**Receipts:** [Gate 1/2 Prep](receipts/A3_2R_GATE1_2_PREP_RECEIPT.json) · [Gate 2 Results](receipts/A3_2R_GATE2_RESULTS_RECEIPT.json) · [Gate 3 Independent Verifier](receipts/A3_2R_GATE3_INDEPENDENT_VERIFICATION_RECEIPT.json) (**`5/5`**, `20/20` manifests, `1,650/1,650` `.npz` files, `max_metric_err = 2.22e-16`, `max_ci_err = 5.55e-17`, tamper rejected).  
**Compute:** `2` A6000 Slurm shards (`15526015`: `26:19`, `15526016`: `39:40`; total **`1.100 / 6.0` A6000 GPU-h**, max `2` concurrent; `0` downloads, `0` installs, `0` backbone training).

---

## 1. Cohort Replication Summary (`B8190`, `perm_no_self`)

| Cohort | Fusion | `U_A` Mean `[95% CI]` | `U_B` Mean `[95% CI]` | `D = U_B − U_A` Mean `[95% CI]` | Seeds `D>0` |
|---|---|---:|---:|---:|:---:|
| **`original_5` (`42..4042`, `df=4`)** | `MIF_CUSTOM` | `+0.032` (see receipt) | — | **`+0.2001 [+0.1365, +0.2637]`** | **`5/5`** |
| **`replication_5` (`5042..9042`, `df=4`)** | `MIF_CUSTOM` | — | — | **`+0.2202 [+0.1727, +0.2677]`** | **`5/5`** |
| **`all_10` (`42..9042`, `df=9`)** | **`MIF_CUSTOM`** | `+0.0308 [+0.0043, +0.0572]` | **`+0.2409 [+0.1962, +0.2855]`** | **`+0.2101 [+0.1787, +0.2415]`** | **`10/10`** |
| **`all_10` (`42..9042`, `df=9`)** | **`CONCAT`** | `+0.0290 [-0.0053, +0.0633]` | **`+0.2579 [+0.2125, +0.3034]`** | **`+0.2290 [+0.1874, +0.2705]`** | **`10/10`** |
| `all_10` (`M0_contig` only) | `MIF_CUSTOM` | `+0.0057 [-0.0365, +0.0479]` | `+0.2093 [+0.1609, +0.2578]` | **`+0.2037 [+0.1595, +0.2478]`** | **`10/10`** |
| `all_10` (`M1_strided` only) | `MIF_CUSTOM` | — | — | **`+0.2166 [+0.1519, +0.2813]`** | **`10/10`** |

## 2. Aggregate Metrics (`all_10` Seeds, `perm_no_self`)

| Budget | Task | `U1` NLL (Acc) | `U2` NLL (Acc) | `LIN_ADD` NLL (Acc) | `NL_ADD` NLL (Acc) | `CONCAT` NLL (Acc) | `MIF_CUSTOM` NLL (Acc) |
|---|---|---:|---:|---:|---:|---:|---:|
| `B1026` | `Task_A` | `0.9446` (`50.0%`) | `0.9643` (`49.2%`) | `0.7041` (`66.7%`) | `0.5874` (`76.0%`) | `0.6098` (`75.4%`) | `0.6035` (`77.0%`) |
| `B1026` | `Task_B` | `0.9430` (`49.9%`) | `0.9597` (`49.3%`) | `0.7962` (`62.9%`) | `0.7487` (`64.7%`) | `0.6533` (`74.5%`) | `0.6209` (`77.6%`) |
| `B4095` | `Task_A` | `0.8693` (`53.5%`) | `0.8715` (`53.3%`) | `0.5834` (`74.3%`) | `0.3675` (`89.0%`) | `0.3707` (`92.6%`) | `0.3593` (`93.1%`) |
| `B4095` | `Task_B` | `0.8699` (`53.4%`) | `0.8632` (`53.3%`) | `0.6766` (`66.7%`) | `0.5594` (`71.2%`) | `0.3229` (`92.9%`) | `0.3389` (`92.9%`) |
| **`B8190`** | **`Task_A`** | `0.8557` (`53.5%`) | `0.8447` (`54.1%`) | `0.5233` (`76.5%`) | **`0.3248` (`92.1%`)** | `0.2958` (`94.2%`) | **`0.2940` (`94.3%`)** |
| **`B8190`** | **`Task_B`** | `0.8549` (`53.8%`) | `0.8394` (`54.4%`) | `0.6637` (`67.4%`) | **`0.5162` (`73.1%`)** | `0.2583` (`94.6%`) | **`0.2753` (`94.2%`)** |

## 3. Direct Paired Budget Contrasts (`all_10` Seeds, `MIF_CUSTOM`)

- **`B1026`:** `D = +0.1439 [+0.1118, +0.1759]` (`U_A = -0.0161`, `U_B = +0.1277`)
- **`B4095`:** `D = +0.2123 [+0.1676, +0.2570]` (`U_A = +0.0082`, `U_B = +0.2205`)
- **`B8190`:** `D = +0.2101 [+0.1787, +0.2415]` (`U_A = +0.0308`, `U_B = +0.2409`)
- **Direct paired `D(B8190) − D(B1026)`:** **`+0.0663 [+0.0251, +0.1075]`** (CI excludes `0`!)
- **`perm_only` sensitivity (`orig_5`, `M0_contig`):** `B1026 D = +0.1250`, `B4095 D = +0.2107`, `B8190 D = +0.1222` (`perm_only` had 1 negative outlier seed `-0.1083` at `B8190`; `perm_no_self` is cleaner and more consistent across all 10 seeds).

## 4. Verdict & Next Step

- **Verdict:** **`SELECTIVITY_ROBUST`** — Confirmed independently on fresh replication seeds (`5/5`, `D=+0.2202`), original seeds (`5/5`, `D=+0.2001`), both mappings (`M0 +0.2037, M1 +0.2166`), and both fusion architectures (`MIF_CUSTOM +0.2101`, `CONCAT +0.2290`).
- **Historical CoMM exposure note:** `paper_a-a2s4` official 200-image test splits were previously used as dev eval in S4/S7C-R2/S7D; no sealed real-world test or reserve split was accessed.
- **Recommended next step (NOT executed here):** Run **`SynIB` (`3f3d3b86...`)** and **`MSCR` (`arXiv:2610.24395`)** on this exact corrected `perm_no_self` `(Task A, Task B)` protocol to test selective improvement on LP-infeasible `Task B` vs higher-PID-synergy LP-feasible `Task A`.

**Explicit STOP after A3-2R.**
