# A3-8A Reconstruction and Prospective Feasibility Report

**Status:** `A3_8A_RECONSTRUCTION_FEASIBILITY_VERIFIED` (4/4 checks)  
**Receipt:** [A3_8A_RECONSTRUCTION_FEASIBILITY_RECEIPT.json](receipts/A3_8A_RECONSTRUCTION_FEASIBILITY_RECEIPT.json)  
**Scope:** CPU-only reconstruction of A3-6R task-specific noise gains, A3-7 CORR invariance check, and feasibility of cached CREMA-D plus the four A3-6 mixed matched strata for prospective validation.

---

## 1. A3-6R task-specific noise gains (paired seed-level uncertainty)

All `560` raw files reconstructed (200 historical `HIST`; 360 new `OCC_SHARED/IMG_SHARED/STDVAR`; 5 seeds × 2 mappings × tasks/models). `sigma=0` gains equal HIST exactly (`max diff=0.0`). Reconstructed `D_arch` means match the A3-6R receipt to `5.55e-17`. Positive architecture gain $G_t=\mathrm{NLL}(\mathrm{NL\_ADD})-\mathrm{NLL}(\mathrm{CONCAT})$ means CONCAT lower NLL (better).

Definitions (frozen): seed-level units `[42,1027,3407,67,666]`, mappings averaged within seed, df=4 paired t, families `m_bonf=12`.

**Clean task-specific architecture gains:** Task_A `G=-0.0534`, Task_B `G=+0.2423` (D_arch `+0.295649`).

**Task-specific noise gains vs clean** $N_t(C,\sigma)=G_t(C,\sigma)-G_t(C,0)$:

| Condition | Task | σ | mean | 95% CI | p_bonf |
|---|---|---:|---:|---|---:|
| OCC_SHARED | Task_A | 1 | +0.1317 | [+0.0291,+0.2342] | 0.282 |
| OCC_SHARED | Task_B | 1 | +0.0060 | [−0.0893,+0.1013] | 1.000 |
| OCC_SHARED | Task_A | 2 | +0.0635 | [−0.0207,+0.1478] | 1.000 |
| OCC_SHARED | Task_B | 2 | −0.1838 | [−0.2863,−0.0813] | 0.091 |
| IMG_SHARED | Task_A | 1 | +0.0048 | [−0.0751,+0.0847] | 1.000 |
| IMG_SHARED | Task_B | 1 | −0.1018 | [−0.2184,+0.0148] | 0.869 |
| IMG_SHARED | Task_A | 2 | +0.0563 | [−0.0413,+0.1540] | 1.000 |
| **IMG_SHARED** | **Task_B** | **2** | **−0.2424** | **[−0.3477,−0.1372]** | **0.0368** |
| STDVAR | Task_A | 1 | +0.1276 | [+0.0391,+0.2161] | 0.193 |
| STDVAR | Task_B | 1 | +0.0190 | [−0.0460,+0.0840] | 1.000 |
| STDVAR | Task_A | 2 | +0.0850 | [−0.0006,+0.1705] | 0.612 |
| STDVAR | Task_B | 2 | −0.1658 | [−0.2636,−0.0680] | 0.111 |

**Condition vs HIST task-specific gains** $\delta G_t(C\text{ vs HIST},\sigma)$: no contrast survives Bonferroni `m=12`; smallest nominal are `IMG_SHARED Task_A σ1 −0.1207 [−0.1832,−0.0582]` (p_bonf `0.0701`) and `IMG_SHARED Task_B σ1 −0.1011 [−0.1635,−0.0387]` (p_bonf `0.1301`); `OCC/STDVAR` contrasts all p_bonf ≥0.67.

**Historical 5-σ descriptive task gains vs clean:** Task_A rises `+0.0497 (0.5) → +0.1255 (1.0) → +0.1486 (1.5) → +0.0738 (2.0)`; Task_B `+0.0040 → −0.0007 → −0.0613 → −0.1911`. Thus the reported `D_arch` attenuation mixes **opposite task-specific noise responses**: noise increases CONCAT's relative gain on Task_A (where CONCAT is worse clean) while eroding CONCAT's Task_B advantage at high σ; Task_B σ2 is the only Bonferroni-significant individual noise-gain contrast (`IMG_SHARED`).

## 2. A3-7 CORR invariance verification

On the 36 `CORR` groups (180 rows) from `A3_7_SYNTHETIC_EVIDENCE.csv`, fixing orbit/orientation/eps and varying correlation `c`:
- `max |M − M0| = 4.44e-16` (additive NLL invariant across correlated-error couplings);
- `max |ΔA_repr − ΔMI_R1R2_Y| = 4.44e-16`;
- `max |ΔA_repr + ΔB| = 4.44e-16`;
- `max |MI_R1R2_Y − (H_y − B)| = 2.22e-16`.

This confirms the algebra: fixed marginal confusion matrices leave `M` and `H_y` invariant, so `A_repr = M − B` shifts exactly as `joint_MI = H_y − B` when `c` changes. All checks verified.

## 3. Cached CREMA-D feasibility

Cached roles (`source_train/source_select/source_assess/development_assess`) all pass structural checks:
- Rows match feature arrays exactly: `2753/628/661/878`; audio/video shapes `(n,512)`, finite, unique video clips `=n`, repeated donor audio features identical (`max diff=0`).
- Speaker-disjoint across all 4 roles for both video and audio-source speakers: counts `43/10/10/14`; all pairwise overlaps `0`.
- Identical 19-cell support in all roles; counts match A1-E1C construction NPZ exactly; every role contains all 7 labels and all 6 original emotions.
- **Feasibility verdict:** structurally feasible for identical-example seven-class, direct binary, and collapsed seven-class tasks; **sparsity caveat:** per-cell minimum counts are `source_train 8`, `source_select 2`, `source_assess 3`, `development_assess 3` (max `488/109/116/155`), so cell-weighted evaluation or balanced subsampling and per-cell uncertainty are required; neutral-base cells contribute only `73/21/18/23` rows per role and must be retained to match the official construction.

## 4. Four matched strata feasibility

Structural audit from A3-6 orbit table:

| Stratum | Orbits | Sizes (labeled functions) | Feasible / infeasible orbits | Feasible / infeasible labeled | S_BROJA range | Reversals |
|---|---|---|---:|---:|---|---:|
| `mixed_26_41` | 26,41 | 216 / 216 | 1 / 1 | 216 / 216 | 0.3081–0.4243 | 1/1 |
| `mixed_45_59` | 45,59 | 54 / 108 | 1 / 1 | 54 / 108 | 0.3081–0.6365 | 1/1 |
| `mixed_60_63_70` | 60,63,70 | 432 / 432 / 432 | 2 / 1 | 864 / 432 | 0.4040–0.5473 | 2/2 |
| `mixed_67_74` | 67,74 | 108 / 432 | 1 / 1 | 108 / 432 | 0.5202–0.7905 | 1/1 |

All four strata have matching `match_key` across member orbits, both feasible and infeasible orbits, and all feasible–infeasible pairs are strict reversals. **Cached CREMA-D realization:** enumerating all `90` balanced ordered maps `6→3` (each group size 2) per modality (`8,100` pairs): **`2,808` pairs cover all 9 grouped cells in all four roles**; **`0` pairs have equal raw cell counts** in all roles. Best map pair (`video [0,0,1,1,2,2]`, `audio [0,0,1,2,2,1]`) has minimum per-cell counts `source_train 58`, `source_select 18`, `source_assess 18`, `development_assess 22` → max balanced subsample **`162` examples per role** (9 cells × 18). Therefore all four strata are **structurally and empirically instantiable** on cached CREMA-D using that balanced grouping, but exact raw-count matching requires cell weighting or balanced subsampling (`162` eval examples primary; `522/198` train/development), and rare cells constrain power.

## 5. Implications for prospective validation

- Cached CREMA-D supports identical-example certification tasks and four matched strata with speaker-role isolation, but only with **cell weighting/balanced subsampling** and explicit reporting of the 19-cell neutral-inclusive support; A3-P 14-cell omission must not be reused silently.
- A3-6R noise gains are **task-specific and heterogeneous**: Task_A and Task_B respond oppositely, and only `IMG_SHARED Task_B σ2` is Bonferroni-significant individually; any noise-attenuation claim must report task-specific gains rather than only the difference `D_arch`.
- A3-7 CORR invariance is exact to machine precision and supports using marginal-confusion controls in A3-8B; it does **not** identify `A_repr` from marginals when `M`/marginals change across conditions, only when marginals are fixed.
