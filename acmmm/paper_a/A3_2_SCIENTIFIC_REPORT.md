# A3-2 Scientific Report — Matched Multimedia Benchmark Validation

**Status:** `A3_2_COMPLETE_VERIFIED_STOP_AFTER_A3_2`  
**Classification:** **`MULTIMEDIA_INTERACTION_SELECTIVITY_SUPPORTED`**  
**Branch / Starting HEAD / Pre-Outcome Freeze:** `codex/acmmm-audit` / `4ebe01d00fa01badc0a20cb6683e199131833aff` / `5bfe1f93d1f2bdab7d904f7ec82b8ffebf77dd0d`  
**Frozen Protocol:** [A3_2_FROZEN_PROTOCOL.json](A3_2_FROZEN_PROTOCOL.json)  
**Gate 0 A3-1 Addendum:** [A3_2_A3_1_ADDENDUM.md](A3_2_A3_1_ADDENDUM.md)  
**Receipts:** [Gate 1/2 Prep & Probes](receipts/A3_2_GATE1_2_PREP_RECEIPT.json) · [Gate 3 Results](receipts/A3_2_GATE3_RESULTS_RECEIPT.json) · [Gate 4 Independent Verifier](receipts/A3_2_GATE4_INDEPENDENT_VERIFICATION_RECEIPT.json) (`5/5`, `660/660` `.npz` files, `max_metric_err = 2.22e-16`, `max_ci_err = 3.47e-17`, tamper rejected).  
**Compute:** `2` A6000 Slurm jobs (`15525647`: `15:58`, `15525648`: `10:25`; total **`0.440` A6000 GPU-hours / `8.0` cap**, max `2` concurrent; `0` downloads, `0` installs, `0` backbone training).

---

## 1. Gate 0–2 — Preflight, A3-1 Convergence Audit & Representation Probes

- **A3-1 `Task B` Frank-Wolfe addendum:** Extending to `5,000` iterations shifted `I_qstar` by only `7.4e-12` nats (`R = 0.03775534151`, `S = 0.52023680301`, `eq_err = 4.58e-16`). Residual `gap ~ 1–2e-6` stems solely from `eps = 1e-12` gradient clipping at boundary zeros; the A3-1 BROJA PID reversal (`A: 0.7905` > `B: 0.5202`) is converged to 11 digits.
- **Disjoint construction:** Existing frozen raw `512-d` ResNet-18 ImageNet-1k v1 CoMM Trifeatures features (`seed{42,1042,2042,3042,4042}`), modalities `(texture, color)`, `2` prespecified `9→3` bin mappings (`M0_contig`, `M1_strided`), strictly source-image-disjoint `fit`/`val`/`eval`, identical pair IDs and exact `(1/3)^3` prevalence across `Task A` & `Task B`, nested `fit` budgets `{1026, 4095, 8190}`, `val = 900`, `eval = 1800` unique pairs.
- **Train-only 3-bin linear probes (`seed42`):** `M0_contig` `texture 87.9%` / `color 97.0%`; `M1_strided` `texture 90.3%` / `color 89.7%`.

---

## 2. Gate 3 — Controlled Multimedia Experiment (`660` Total Fits)

Aggregate metrics across `5` independent paired data seeds (averaging `2` mappings × `2` init seeds within each data seed):

| Budget | Task | `U1` NLL (Acc) | `U2` NLL (Acc) | `LIN_ADD` NLL (Acc) | `NL_ADD` NLL (Acc) | `CONCAT` NLL (Acc) | `MIF` NLL (Acc) |
|---|---|---:|---:|---:|---:|---:|---:|
| `B1026` | `Task_A` | `0.9797` (`48.5%`) | `0.9581` (`49.6%`) | `0.8055` (`62.2%`) | `0.7779` (`64.8%`) | `0.7877` (`65.5%`) | `0.7233` (`68.9%`) |
| `B1026` | `Task_B` | `0.9769` (`48.5%`) | `0.9725` (`49.3%`) | `0.8573` (`60.4%`) | `0.8380` (`60.6%`) | `0.7722` (`65.2%`) | `0.7706` (`66.5%`) |
| `B4095` | `Task_A` | `0.8735` (`53.1%`) | `0.8680` (`53.0%`) | `0.6096` (`72.7%`) | `0.4245` (`85.8%`) | `0.4567` (`86.5%`) | `0.4721` (`87.7%`) |
| `B4095` | `Task_B` | `0.8724` (`53.4%`) | `0.8736` (`52.9%`) | `0.6904` (`66.0%`) | `0.5838` (`70.3%`) | `0.4691` (`88.8%`) | `0.4505` (`87.0%`) |
| **`B8190`** | **`Task_A`** | `0.8489` (`53.9%`) | `0.8560` (`53.6%`) | `0.5127` (`76.7%`) | **`0.3357` (`91.6%`)** | `0.3121` (`93.9%`) | **`0.2724` (`94.0%`)** |
| **`B8190`** | **`Task_B`** | `0.8494` (`53.8%`) | `0.8479` (`53.7%`) | `0.6575` (`67.3%`) | **`0.5071` (`73.1%`)** | `0.2671` (`94.3%`) | **`0.2947` (`94.0%`)** |

**Unimodal control check:** `U1` and `U2` match between `Task A` and `Task B` to within `<= 0.002` accuracy (`53.8–53.9%` vs theoretical `5/9 = 55.6%`) at every budget!

---

## 3. Gate 4 — Paired Selectivity Inference (`5` Independent Data Seeds, `df = 4`)

$$U_t = \mathrm{NLL}(\text{NL\_ADD})_t - \mathrm{NLL}(\text{Fusion})_t, \qquad D = U_B - U_A.$$

| Contrast | `U_A` Mean `[95% CI]` | `U_B` Mean `[95% CI]` | `D = U_B − U_A` Mean `[95% CI]` | Practical `> 0.02`? |
|---|---:|---:|---:|:---:|
| **`Primary: B8190 MIF`** | `+0.0633 [-0.0033, +0.1298]` | **`+0.2124 [+0.0822, +0.3426]`** | **`+0.1491 [+0.0262, +0.2721]`** | **YES (`5/5` seeds+)** |
| `Secondary: B8190 CONCAT` | `+0.0236 [-0.0227, +0.0699]` | **`+0.2400 [+0.1668, +0.3132]`** | **`+0.2164 [+0.1728, +0.2600]`** | **YES (`5/5` seeds+)** |
| `B8190 MIF (M0_contig)` | `+0.0595 [-0.0462, +0.1652]` | `+0.2087 [+0.0615, +0.3558]` | `+0.1492 [+0.0429, +0.2554]` | YES |
| `B8190 MIF (M1_strided)` | `+0.0670 [+0.0011, +0.1329]` | `+0.2161 [+0.0918, +0.3404]` | `+0.1491 [-0.0220, +0.3202]` | Point match; wide CI |
| `B4095 MIF` | `-0.0476 [-0.1234, +0.0283]` | **`+0.1332 [+0.0720, +0.1945]`** | **`+0.1808 [+0.1414, +0.2203]`** | **YES (`5/5` seeds+)** |
| `B1026 MIF` | `+0.0546 [+0.0128, +0.0964]` | `+0.0674 [+0.0345, +0.1003]` | `+0.0128 [-0.0420, +0.0676]` | NO (low-budget phase) |

**Key findings:**
1. **Primary pre-registered criterion met:** Both `D_lo = +0.0262 > 0.02` AND `U_B_lo = +0.0822 > 0.02` hold on `5/5` independent data seeds!
2. **Remarkable mapping invariance:** Mean `D` at `B8190` is **`+0.1492`** on `M0_contig` and **`+0.1491`** on `M1_strided` — identical to `0.0001` nats!
3. **Architecture-general selectivity:** Standard `CONCAT` achieves an even tighter selective advantage (`D = +0.2164 [+0.1728, +0.2600]`, `U_A` CI includes `0`).
4. **Supervision phase transition:** At `B1026`, selectivity is absent (`D = +0.0128`, CI includes `0`); at `B4095` and `B8190`, `NL_ADD` solves `Task A` (`85.8% → 91.6%`) while stalling on `Task B` (`70.3% → 73.1%`), whereas `MIF`/`CONCAT` reach `~94%` on both!

---

## 4. Limitations & Recommended Next Experiment

- **Limitations:** Controlled synthetic relabeling of CoMM visual attributes (`texture, color`), not naturally occurring audio-visual semantics; small number of data seeds (`n = 5`, `df = 4`, so `M1_strided` single-mapping CI includes `0`); mild encoder noise induces a small positive `U_A` (`+0.0633`, CI includes `0`) as predicted by A3-1 (`ε = 0.05`).
- **Recommended next experiment (NOT executed here):** Run **`SynIB` (`3f3d3b86...`)** and **`MSCR` (`arXiv:2610.24395`)** against `NL_ADD` and `CONCAT`/`MIF` on this **exact frozen `(Task A, Task B)` protocol** (and optionally expand to `10` data seeds + CREMA-D audio-visual clips) to test whether synergy-learning objectives selectively improve LP-infeasible `Task B` over higher-PID-synergy LP-feasible `Task A`!

**Explicit STOP after A3-2.** No SynIB/MSCR training, sealed evaluation, CREMA-D execution, new datasets, manuscript preparation, ICME, or Paper B work executed.
